"""Build rating-weighted profiles and rank unseen movies by cosine similarity."""

import math
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from enum import StrEnum
from numbers import Integral
from pathlib import Path

import duckdb
import numpy as np
from scipy import sparse

from cineprofile.dataset import DATA_DIR, IntegrityError, open_database
from cineprofile.features import MovieFeatures, combine_features, load_training_features

POSITIVE_RATING = 4.0
TOP_K = 5
COMBINED_ALPHAS = (0.05, 0.10, 0.25, 0.50, 0.75)
MAX_USER_ID = 2**31 - 1


class RecommendationStatus(StrEnum):
    OK = "ok"
    INVALID_USER_ID = "invalid_user_id"
    UNKNOWN_USER = "unknown_historical_user"
    NO_POSITIVE_RATINGS = "no_positive_ratings"
    NO_USABLE_POSITIVE_FEATURES = "no_usable_positive_features"
    INSUFFICIENT_CANDIDATES = "insufficient_candidates"


@dataclass(frozen=True)
class FeatureContribution:
    kind: str
    name: str
    contribution: float


@dataclass(frozen=True)
class Recommendation:
    rank: int
    movie_id: int
    title: str | None
    genres: tuple[str, ...]
    score: float
    shared_features: tuple[FeatureContribution, ...]


@dataclass(frozen=True)
class RecommendationResult:
    user_id: int | None
    status: RecommendationStatus
    positive_rating_count: int = 0
    usable_positive_movie_count: int = 0
    recommendations: tuple[Recommendation, ...] = ()


def parse_user_id(value: object) -> int | None:
    """Accept MovieLens integer IDs and ASCII digit strings from the interface."""
    if isinstance(value, str):
        text = value.strip()
        if not text.isascii() or not text.isdecimal():
            return None
        digits = text.lstrip("0")
        if not digits or len(digits) > 10:
            return None
        value = int(digits)
    if not isinstance(value, Integral) or isinstance(value, bool) or not 1 <= value <= MAX_USER_ID:
        return None
    return int(value)


class Recommender:
    """Reuse the selected snapshot and matrix for any number of sequential requests."""

    def __init__(
        self,
        db: duckdb.DuckDBPyConnection,
        features: MovieFeatures,
        *,
        model: str = "combined",
        alpha: float | None = None,
        weighting: str = "rating",
    ):
        if model not in ("genre", "tag", "combined"):
            raise ValueError("Choose genre, tag, or combined.")
        if weighting not in ("rating", "uniform"):
            raise ValueError("Choose rating or uniform weighting.")
        if alpha is not None and (model != "combined" or alpha not in COMBINED_ALPHAS):
            raise ValueError(f"Combined alpha must be one of {COMBINED_ALPHAS}.")

        self._db = db
        self.features = features
        self.model = model
        self.weighting = weighting
        self.alpha = alpha or 0.50
        if model == "combined":
            self._matrix = combine_features(features.genre, features.tag, self.alpha)
        else:
            self._matrix = features.genre if model == "genre" else features.tag
        self._has_vector = np.diff(self._matrix.indptr) > 0
        self._score_matrix = self._matrix.astype(np.float64)

    @classmethod
    @contextmanager
    def open(
        cls,
        data_dir: Path = DATA_DIR,
        *,
        snapshot: str = "final",
        model: str = "combined",
        alpha: float | None = None,
        weighting: str = "rating",
    ) -> Iterator["Recommender"]:
        with open_database(data_dir) as db:
            _, features = load_training_features(db, data_dir, snapshot)
            yield cls(db, features, model=model, alpha=alpha, weighting=weighting)

    def historical_ratings(self, user_id: int) -> list[tuple[int, float]]:
        return self._db.execute(
            "SELECT movie_id, rating FROM training_ratings WHERE user_id = ? ORDER BY movie_id",
            [user_id],
        ).fetchall()

    def previously_interacted_movies(self, user_id: int) -> list[int]:
        rows = self._db.execute(
            "SELECT movie_id FROM known_interactions WHERE user_id = ?", [user_id]
        ).fetchall()
        return [movie_id for (movie_id,) in rows]

    def build_profile(
        self, ratings: Sequence[tuple[int, float]]
    ) -> tuple[sparse.csr_matrix | None, int]:
        """Return the normalized sparse preference row and its usable positive count."""
        rows, values = [], []
        for movie_id, rating in ratings:
            if rating >= POSITIVE_RATING:
                row = self.features.row_for_movie(movie_id)
                if row is not None:
                    rows.append(row)
                    values.append(rating)
        return self.profile_from_rows(np.asarray(rows, dtype=np.intp), np.asarray(values))

    def profile_from_rows(
        self, rows: np.ndarray, ratings: np.ndarray
    ) -> tuple[sparse.csr_matrix | None, int]:
        """Build a profile directly from aligned training rows and ratings."""
        used = (ratings >= POSITIVE_RATING) & self._has_vector[rows]
        rows = rows[used]
        if not rows.size:
            return None, 0

        weights = ratings[used].astype(np.float64) - 3.0
        if self.weighting == "uniform":
            weights.fill(1.0)
        if self.model == "combined":
            return self._fused_profile(rows, weights), len(rows)
        # A sparse row of normalized rating weights forms the weighted mean of movie vectors.
        weight_row = sparse.csr_matrix((weights / weights.sum()).reshape(1, -1))
        profile = weight_row @ self._matrix[rows]
        norm = math.sqrt(float(np.sum(profile.data**2)))
        if norm == 0:
            return None, len(rows)
        profile.data /= norm
        profile.sort_indices()
        return profile, len(rows)

    def _fused_profile(self, rows: np.ndarray, weights: np.ndarray) -> sparse.csr_matrix | None:
        """Late fusion: one unit profile per block, scaled by sqrt(alpha) and sqrt(1-alpha).

        Each block averages only the liked movies that have a vector in that block, so a liked
        movie without tags does not dilute the tag profile (and the reverse for genres).
        """
        blocks = []
        for block, scale in (
            (self.features.genre, math.sqrt(self.alpha)),
            (self.features.tag, math.sqrt(1 - self.alpha)),
        ):
            vectors = block[rows]
            block_weights = weights * (np.diff(vectors.indptr) > 0)
            if block_weights.sum() <= 0:
                blocks.append(sparse.csr_matrix((1, block.shape[1])))
                continue
            mean = sparse.csr_matrix((block_weights / block_weights.sum()).reshape(1, -1)) @ vectors
            mean.data *= scale / math.sqrt(float(np.sum(mean.data**2)))
            blocks.append(mean)
        profile = sparse.hstack(blocks, format="csr")
        profile.eliminate_zeros()
        if not profile.nnz:
            return None
        profile.sort_indices()
        return profile

    def _scores(self, profile: sparse.csr_matrix) -> np.ndarray:
        # Keep the item matrix sparse. Densify only one user's feature vector for CSR matvec.
        features = np.zeros(self._matrix.shape[1], dtype=np.float64)
        features[profile.indices] = profile.data
        scores = self._score_matrix @ features
        if not np.all(np.isfinite(scores)):
            raise IntegrityError("Recommendation scores contain nonfinite values.")
        return scores

    def rank_rows(
        self, profile: sparse.csr_matrix, candidates: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Rank eligible rows (ascending movie ID) and return top rows and their scores."""
        scores = self._scores(profile)[candidates]
        positions = np.arange(len(candidates))
        if len(candidates) > TOP_K:
            threshold = np.partition(scores, -TOP_K)[-TOP_K]
            better = np.flatnonzero(scores > threshold)
            tied = np.flatnonzero(scores == threshold)[: TOP_K - len(better)]
            positions = np.concatenate((better, tied))
        order = np.lexsort((candidates[positions], -scores[positions]))
        top = positions[order]
        return candidates[top], scores[top]

    def _shared_features(
        self, profile: sparse.csr_matrix, row: int
    ) -> tuple[FeatureContribution, ...]:
        shared = profile.multiply(self._matrix[row]).tocsr()
        positive = [
            (int(col), float(value))
            for col, value in zip(shared.indices, shared.data, strict=True)
            if value > 0
        ]
        contributions = []
        for column, value in sorted(positive, key=lambda item: (-item[1], item[0]))[:3]:
            genre_count = len(self.features.genre_terms)
            if self.model == "genre" or (self.model == "combined" and column < genre_count):
                contributions.append(
                    FeatureContribution("genre", self.features.genre_terms[column], value)
                )
            else:
                tag_column = column - genre_count if self.model == "combined" else column
                contributions.append(
                    FeatureContribution("tag", self.features.tag_terms[tag_column], value)
                )
        return tuple(contributions)

    def recommend(self, requested_user_id: object) -> RecommendationResult:
        user_id = parse_user_id(requested_user_id)
        positive_count, usable_count = 0, 0

        def result(
            status: RecommendationStatus, recommendations: tuple[Recommendation, ...] = ()
        ) -> RecommendationResult:
            return RecommendationResult(
                user_id,
                status,
                positive_count,
                usable_count,
                recommendations,
            )

        if user_id is None:
            return result(RecommendationStatus.INVALID_USER_ID)
        ratings = self.historical_ratings(user_id)
        if not ratings and not self.previously_interacted_movies(user_id):
            return result(RecommendationStatus.UNKNOWN_USER)
        positive_count = sum(rating >= POSITIVE_RATING for _, rating in ratings)
        if not positive_count:
            return result(RecommendationStatus.NO_POSITIVE_RATINGS)
        profile, usable_count = self.build_profile(ratings)
        if profile is None:
            return result(RecommendationStatus.NO_USABLE_POSITIVE_FEATURES)

        eligible = self.features.candidate_mask
        for movie_id in self.previously_interacted_movies(user_id):
            row = self.features.row_for_movie(movie_id)
            if row is not None:
                eligible[row] = False
        candidates = np.flatnonzero(eligible)
        if not candidates.size:
            return result(RecommendationStatus.INSUFFICIENT_CANDIDATES)

        top, scores = self.rank_rows(profile, candidates)
        movie_ids = self.features.movie_ids[top].tolist()
        metadata = self._db.execute(
            "SELECT movie_id, title, genres_clean FROM training_catalog WHERE movie_id = ANY(?)",
            [movie_ids],
        ).fetchall()
        movie_details = {movie_id: (title, tuple(genres)) for movie_id, title, genres in metadata}
        if set(movie_details) != set(movie_ids):
            raise IntegrityError(
                "Recommended movie metadata is missing from the historical catalog."
            )

        recommendations = tuple(
            Recommendation(
                rank,
                movie_id,
                *movie_details[movie_id],
                float(score),
                self._shared_features(profile, int(row)),
            )
            for rank, (row, movie_id, score) in enumerate(
                zip(top, movie_ids, scores, strict=True), start=1
            )
        )
        status = (
            RecommendationStatus.OK
            if len(recommendations) == TOP_K
            else RecommendationStatus.INSUFFICIENT_CANDIDATES
        )
        return result(status, recommendations)
