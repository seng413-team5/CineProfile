"""Fit and store sparse genre and TF-IDF tag vectors for each training snapshot."""

import argparse
import hashlib
import json
import math
import re
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from io import BytesIO
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import duckdb
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.preprocessing import MultiLabelBinarizer, normalize

from cineprofile.dataset import DATA_DIR, NO_GENRES, DatasetError, IntegrityError, open_database
from cineprofile.preprocessing import (
    PROCESSED,
    TRAINING_PARTS,
    TrainingSnapshot,
    prepare_dataset,
    register_training_snapshot,
    sha256_file,
)

TOKEN_REGEX = re.compile(r"[^\W_]+(?:[-'’‐‑][^\W_]+)*")
MIN_DF = 2
MAX_FEATURES = 20_000
FEATURES = PROCESSED / "features"


@dataclass(frozen=True)
class MovieFeatures:
    movie_ids: np.ndarray
    genre: sparse.csr_matrix
    tag: sparse.csr_matrix
    genre_terms: tuple[str, ...]
    tag_terms: tuple[str, ...]

    @property
    def candidate_mask(self) -> np.ndarray:
        # A Combined row is nonzero exactly when at least one of its blocks is nonzero.
        return (np.diff(self.genre.indptr) > 0) | (np.diff(self.tag.indptr) > 0)

    def row_for_movie(self, movie_id: int) -> int | None:
        row = int(np.searchsorted(self.movie_ids, movie_id))
        return row if row < len(self.movie_ids) and self.movie_ids[row] == movie_id else None


def lexical_terms(tag: str) -> Iterator[str]:
    """Yield unigrams and adjacent bigrams for one normalized tag event."""
    words = TOKEN_REGEX.findall(tag)
    yield from words
    yield from (f"{left} {right}" for left, right in zip(words, words[1:], strict=False))


def document_terms(tags: Iterable[str]) -> Iterator[str]:
    for tag in tags:
        yield from lexical_terms(tag)


def _unit_rows(matrix: sparse.csr_matrix) -> sparse.csr_matrix:
    if matrix.nnz:
        matrix = normalize(matrix, norm="l2", copy=False)
    matrix.sort_indices()
    return matrix


def genre_features(
    genres: Sequence[Iterable[str | None] | None],
) -> tuple[sparse.csr_matrix, tuple[str, ...]]:
    """Encode each distinct genre as one, then normalize each movie row."""
    encoder = MultiLabelBinarizer(sparse_output=True)
    labels = [{token for token in (row or ()) if token and token != NO_GENRES} for row in genres]
    matrix = encoder.fit_transform(labels).astype(np.float32)
    return _unit_rows(matrix), tuple(encoder.classes_.tolist())


def tag_features(
    documents: Iterable[Iterable[str]],
    rows: int,
    *,
    min_df: int = MIN_DF,
    max_features: int = MAX_FEATURES,
) -> tuple[sparse.csr_matrix, tuple[str, ...]]:
    """Select terms by document and corpus frequency before fitting TF-IDF."""
    empty = sparse.csr_matrix((rows, 0), dtype=np.float32)
    vectorizer = CountVectorizer(analyzer=document_terms, dtype=np.int32)
    try:
        all_counts = vectorizer.fit_transform(documents)
    except ValueError as exc:
        if "empty vocabulary" not in str(exc):
            raise
        return empty, ()
    if all_counts.shape[0] != rows:
        raise ValueError("Each historical movie must supply one tag document.")

    names = vectorizer.get_feature_names_out()
    document_frequency = np.bincount(all_counts.indices, minlength=names.size)
    term_frequency = np.zeros(names.size, dtype=np.int64)
    np.add.at(term_frequency, all_counts.indices, all_counts.data)
    candidates = np.flatnonzero(document_frequency >= min_df)
    if not candidates.size:
        return empty, ()

    # Use lexical order both for ties at the vocabulary limit and for the final columns.
    ranked = sorted(candidates, key=lambda col: (-int(term_frequency[col]), names[col]))
    kept = sorted(ranked[:max_features], key=names.__getitem__)
    counts = all_counts[:, kept].astype(np.float32)
    tfidf = TfidfTransformer(norm="l2", smooth_idf=True, sublinear_tf=True)
    matrix = tfidf.fit_transform(counts)
    matrix.sort_indices()
    return matrix, tuple(names[kept].tolist())


def combine_features(
    genre: sparse.csr_matrix, tag: sparse.csr_matrix, alpha: float
) -> sparse.csr_matrix:
    """Stack sqrt(alpha) G and sqrt(1-alpha) T WITHOUT renormalizing the rows.

    Genre and tag rows are already unit length. With a profile built as
    [sqrt(alpha) pg, sqrt(1-alpha) pt] (see Recommender), one dot product with this matrix equals
    the late-fusion score alpha * cos(pg, g) + (1 - alpha) * cos(pt, t).
    A movie missing one modality simply scores zero on that block instead of
    being rescaled to full weight on the other, so genre-only movies no longer
    crowd out movies that have tags.
    """
    if not 0 < alpha < 1 or genre.shape[0] != tag.shape[0]:
        raise ValueError("Use 0 < alpha < 1 and the same movie rows in both matrices.")
    combined = sparse.hstack(
        (genre * math.sqrt(alpha), tag * math.sqrt(1 - alpha)), format="csr", dtype=np.float32
    )
    combined.eliminate_zeros()
    combined.sort_indices()
    return combined


def tag_documents(db: duckdb.DuckDBPyConnection, movie_ids: np.ndarray) -> Iterator[Iterable[str]]:
    """Stream one document per historical movie. Each document retains its tag events."""

    def events():
        cursor = db.execute(
            "SELECT movie_id, tag_normalized FROM training_tags WHERE is_usable_content ORDER BY movie_id"
        )
        while batch := cursor.fetchmany(8192):
            yield from batch

    groups = groupby(events(), key=lambda row: row[0])
    current = next(groups, None)
    for movie_id in movie_ids:
        if current is not None and current[0] == movie_id:
            yield (tag for _, tag in current[1])
            current = next(groups, None)
        else:
            yield ()
    if current is not None:
        raise IntegrityError("Usable tags exist for a movie outside the historical catalog.")


def build_features(data_dir: Path, snapshot: str) -> dict:
    """Fit the two component matrices on one verified historical catalog."""
    root = data_dir / FEATURES / snapshot
    with open_database(data_dir, write_budget=64 * 1024**2) as db:
        training = register_training_snapshot(db, data_dir / PROCESSED, snapshot=snapshot)
        rows = db.sql(
            "SELECT movie_id, genres_clean FROM training_catalog ORDER BY movie_id"
        ).fetchall()
        movie_ids = np.asarray([movie_id for movie_id, _ in rows], dtype=np.int32)
        if np.any(movie_ids <= 0) or np.any(np.diff(movie_ids) <= 0):
            raise IntegrityError("Historical movie IDs must be unique and ascending.")
        genre, genre_terms = genre_features([tokens for _, tokens in rows])
        tag, tag_terms = tag_features(tag_documents(db, movie_ids), len(movie_ids))

    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root, prefix=".features-") as work:
        stage = Path(work)
        metadata = {"snapshot_id": training.snapshot_id, "movie_ids": movie_ids.tolist()}
        for name, matrix, terms in (("genre", genre, genre_terms), ("tag", tag, tag_terms)):
            path = stage / f"{name}.npz"
            sparse.save_npz(path, matrix)
            metadata[name] = {"terms": terms, "sha256": sha256_file(path)}
        (stage / "features.json").write_text(json.dumps(metadata) + "\n", encoding="utf-8")
        for name in ("genre.npz", "tag.npz", "features.json"):
            (stage / name).replace(root / name)
    return {
        "cutoff": training.cutoff,
        "snapshot_id": training.snapshot_id,
        "movies": len(movie_ids),
        "genre_dimensions": len(genre_terms),
        "tag_dimensions": len(tag_terms),
    }


def validate_matrix(matrix: sparse.csr_matrix, shape: tuple[int, int], name: str) -> None:
    if not sparse.isspmatrix_csr(matrix) or matrix.shape != shape or matrix.dtype != np.float32:
        raise IntegrityError(f"{name}: expected float32 CSR with shape {shape}.")
    matrix.check_format(full_check=True)
    if not matrix.has_canonical_format or not np.all(np.isfinite(matrix.data) & (matrix.data > 0)):
        raise IntegrityError(
            f"{name}: expected unique sorted coordinates and positive finite weights."
        )
    squared_norms = np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel()
    nonzero = np.diff(matrix.indptr) > 0
    if not np.allclose(np.sqrt(squared_norms), nonzero, atol=1e-5, rtol=0):
        raise IntegrityError(f"{name}: expected unit L2 norm for each nonempty movie row.")


def load_training_features(
    db: duckdb.DuckDBPyConnection, data_dir: Path, snapshot: str
) -> tuple[TrainingSnapshot, MovieFeatures]:
    """Check the saved row and column mappings once before recommendation or evaluation."""
    training = register_training_snapshot(db, data_dir / PROCESSED, snapshot=snapshot)
    root = data_dir / FEATURES / snapshot
    try:
        info = json.loads((root / "features.json").read_text(encoding="utf-8"))
        if info["snapshot_id"] != training.snapshot_id:
            raise IntegrityError("Features belong to a different training snapshot.")
        rows = db.sql("SELECT movie_id FROM training_catalog ORDER BY movie_id").fetchnumpy()
        movie_ids = rows["movie_id"]
        if (
            movie_ids.tolist() != info["movie_ids"]
            or np.any(movie_ids <= 0)
            or np.any(np.diff(movie_ids) <= 0)
        ):
            raise IntegrityError("Feature movie IDs do not match the historical catalog.")

        matrices, vocabularies = [], []
        for name in ("genre", "tag"):
            terms = info[name]["terms"]
            if not all(isinstance(term, str) and term for term in terms) or terms != sorted(
                set(terms)
            ):
                raise IntegrityError(f"{name}: expected unique lexical feature columns.")
            payload = (root / f"{name}.npz").read_bytes()
            if hashlib.sha256(payload).hexdigest() != info[name]["sha256"]:
                raise IntegrityError(f"SHA-256 mismatch for {name} features.")
            matrix = sparse.load_npz(BytesIO(payload))
            validate_matrix(matrix, (len(movie_ids), len(terms)), name)
            matrices.append(matrix)
            vocabularies.append(tuple(terms))
    except (OSError, KeyError, TypeError, ValueError, BadZipFile) as exc:
        raise IntegrityError(
            f"Missing or invalid features at {root}. Run cineprofile-prepare."
        ) from exc
    return training, MovieFeatures(movie_ids, *matrices, *vocabularies)


def main() -> None:
    argparse.ArgumentParser(
        description="Prepare MovieLens 32M and fit both feature sets."
    ).parse_args()
    try:
        summary = prepare_dataset()
        summary["features"] = {name: build_features(DATA_DIR, name) for name in TRAINING_PARTS}
    except (DatasetError, OSError) as exc:
        raise SystemExit(str(exc)) from exc
    print(json.dumps(summary, indent=2))
