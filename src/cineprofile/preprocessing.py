"""Clean and split MovieLens events, then expose cutoff-limited training views."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

from cineprofile.dataset import (
    DATA_DIR,
    NO_GENRES,
    RAW_DATASET,
    SOURCE_COUNTS,
    IntegrityError,
    acquire_dataset,
    dataset_statistics,
    load_csvs,
    open_database,
    trimmed,
    validate_source,
)

PROCESSED = Path("processed/academic")
PARTITIONS = ("inner_train", "validation", "final_test")
RATING_FILES = {part: f"ratings/{part}.parquet" for part in PARTITIONS}
TAG_FILES = {
    "inner_train": "tags/inner_train.parquet",
    "validation": "tags/validation.parquet",
    "final_test": "tags/after_outer_cutoff.parquet",
}
TRAINING_PARTS = {"validation": ("inner_train",), "final": ("inner_train", "validation")}
MOVIES = "catalog/movies.parquet"
LINKS = "catalog/links.parquet"


@dataclass(frozen=True)
class TrainingSnapshot:
    name: str
    cutoff: int
    snapshot_id: str


def derive_split(db: duckdb.DuckDBPyConnection) -> dict:
    """Find the closest feasible 80% boundary twice, keeping timestamp groups whole."""
    population = db.sql("SELECT count(*) FROM ratings").fetchone()[0]
    db.execute(
        """
        CREATE OR REPLACE TEMP TABLE timestamp_groups AS
        SELECT timestamp, sum(count(*)) OVER (ORDER BY timestamp) AS cumulative
        FROM ratings GROUP BY timestamp
        """
    )

    def boundary(size: int) -> tuple[int, int]:
        # Multiplying by five compares exact distances to 80%. Earlier timestamps win ties.
        result = db.execute(
            """
            SELECT timestamp, cumulative FROM timestamp_groups
            WHERE cumulative < ?
            ORDER BY abs(5 * cumulative - 4 * ?::HUGEINT), timestamp
            LIMIT 1
            """,
            [size, size],
        ).fetchone()
        if result is None:
            raise IntegrityError("No feasible boundary between complete rating timestamp groups.")
        return result

    try:
        outer_cutoff, outer_count = boundary(population)
        inner_cutoff, inner_count = boundary(outer_count)
    finally:
        db.execute("DROP TABLE timestamp_groups")
    return {
        "inner_cutoff": inner_cutoff,
        "outer_cutoff": outer_cutoff,
        "rating_counts": {
            "inner_train": inner_count,
            "validation": outer_count - inner_count,
            "final_test": population - outer_count,
        },
    }


def scan_parquet(root: Path, names: list[str]) -> str:
    """Quote the paths for DuckDB view definitions."""
    paths = ["'" + str((root / name).resolve()).replace("'", "''") + "'" for name in names]
    return f"read_parquet([{', '.join(paths)}], hive_partitioning = false)"


def sha256_file(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def export_partitions(
    db: duckdb.DuckDBPyConnection, root: Path, split: dict, checksums: dict
) -> None:
    """Write typed partitions and a small record of their cutoffs and SHA-256 digests."""
    db.execute(
        rf"""
        CREATE TEMP VIEW clean_movies AS
        SELECT movieId AS movie_id, title, genres AS genres_raw,
            list_sort(list_distinct(list_filter(
                list_transform(string_split(coalesce(genres, ''), '|'), lambda token: {trimmed("token")}),
                lambda token: token <> '' AND token <> '{NO_GENRES}'
            ))) AS genres_clean,
            nullif(try_cast(regexp_extract({trimmed("title")}, '\(([0-9]{{4}})\)$', 1)
                         AS SMALLINT), 0) AS release_year
        FROM movies;
        CREATE TEMP VIEW clean_ratings AS
        SELECT userId AS user_id, movieId AS movie_id, rating::FLOAT AS rating, timestamp
        FROM ratings;
        CREATE TEMP VIEW clean_tags AS
        SELECT userId AS user_id, movieId AS movie_id, tag AS tag_raw,
            nullif(nfc_normalize(lower({trimmed("nfc_normalize(tag)")})), '') AS tag_normalized,
            timestamp
        FROM tags;
        """
    )
    inner, outer = split["inner_cutoff"], split["outer_cutoff"]
    windows = (
        f"timestamp <= {inner}",
        f"timestamp > {inner} AND timestamp <= {outer}",
        f"timestamp > {outer}",
    )

    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root, prefix=".prepare-") as work:
        stage = Path(work)
        digests = {}

        def export(name: str, query: str) -> None:
            path = stage / name
            path.parent.mkdir(parents=True, exist_ok=True)
            db.execute(
                f"COPY ({query}) TO ? (FORMAT parquet, COMPRESSION zstd, ROW_GROUP_SIZE 65536)",
                [str(path)],
            )
            digests[name] = sha256_file(path)

        # Sorted row groups let the GUI retrieve one user's history selectively.
        db.execute("SET preserve_insertion_order = true")
        export(
            MOVIES,
            "SELECT *, len(genres_clean) > 0 AS has_usable_genre FROM clean_movies ORDER BY movie_id",
        )
        export(
            LINKS,
            "SELECT movieId AS movie_id, imdbId AS imdb_id, tmdbId AS tmdb_id FROM links ORDER BY movie_id",
        )
        for part, window in zip(PARTITIONS, windows, strict=True):
            export(
                RATING_FILES[part],
                f"SELECT * FROM clean_ratings WHERE {window} ORDER BY user_id, movie_id",
            )
            export(
                TAG_FILES[part],
                f"""
                SELECT *, tag_normalized IS NOT NULL AS is_usable_content
                FROM clean_tags WHERE {window} ORDER BY user_id, movie_id, timestamp, tag_raw
                """,
            )

        for snapshot, parts in TRAINING_PARTS.items():
            ratings = scan_parquet(stage, [RATING_FILES[p] for p in parts])
            tags = scan_parquet(stage, [TAG_FILES[p] for p in parts])
            export(
                f"catalog/{snapshot}.parquet",
                f"""
                WITH rated AS (
                    SELECT movie_id, min(timestamp) AS first_rating FROM {ratings} GROUP BY movie_id
                ), tagged AS (
                    SELECT movie_id, min(timestamp) AS first_tag, count(*) AS usable_tag_count
                    FROM {tags} WHERE is_usable_content GROUP BY movie_id
                )
                SELECT movie_id, least(first_rating, first_tag) AS first_observed_timestamp,
                    coalesce(usable_tag_count, 0) AS usable_tag_count
                FROM rated FULL JOIN tagged USING (movie_id) ORDER BY movie_id
                """,
            )

        record = {"source_md5": checksums, "split": split, "sha256": digests}
        (stage / "release.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        for name in digests:
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            (stage / name).replace(target)
        (stage / "release.json").replace(root / "release.json")


def read_release(root: Path) -> dict:
    """Read the cutoffs and partition digests recorded by preparation."""
    try:
        release = json.loads((root / "release.json").read_text(encoding="utf-8"))
        split = release["split"]
        inner, outer = split["inner_cutoff"], split["outer_cutoff"]
        counts = split["rating_counts"]
        if not (type(inner) is type(outer) is int and 0 <= inner < outer):
            raise ValueError("invalid cutoffs")
        if any(type(counts[part]) is not int or counts[part] <= 0 for part in PARTITIONS):
            raise ValueError("invalid partition counts")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise IntegrityError(
            f"Missing or invalid prepared release at {root}. Run cineprofile-prepare."
        ) from exc
    return release


def checked_parquet(root: Path, release: dict, names: list[str]) -> str:
    """Verify only the Parquet files about to be read."""
    for name in names:
        try:
            if sha256_file(root / name) == release["sha256"][name]:
                continue
        except (OSError, KeyError, TypeError) as exc:
            raise IntegrityError(
                f"Missing or invalid prepared file {name}. Run cineprofile-prepare."
            ) from exc
        raise IntegrityError(f"SHA-256 mismatch for {name}. Run cineprofile-prepare.")
    return scan_parquet(root, names)


def register_training_snapshot(
    db: duckdb.DuckDBPyConnection, root: Path, *, snapshot: str
) -> TrainingSnapshot:
    """Expose only the historical catalog, ratings and tags for one named snapshot."""
    parts = TRAINING_PARTS[snapshot]
    release = read_release(root)
    cutoff = release["split"]["inner_cutoff" if snapshot == "validation" else "outer_cutoff"]
    rating_names = [RATING_FILES[part] for part in parts]
    tag_names = [TAG_FILES[part] for part in parts]
    catalog_name = f"catalog/{snapshot}.parquet"
    ratings = checked_parquet(root, release, rating_names)
    tags = checked_parquet(root, release, tag_names)
    catalog = checked_parquet(root, release, [catalog_name])
    movies = checked_parquet(root, release, [MOVIES])
    db.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW training_ratings AS SELECT * FROM {ratings} WHERE timestamp <= {cutoff};
        CREATE OR REPLACE TEMP VIEW training_tags AS SELECT * FROM {tags} WHERE timestamp <= {cutoff};
        CREATE OR REPLACE TEMP VIEW training_catalog AS
            SELECT m.*, c.* EXCLUDE (movie_id), c.usable_tag_count > 0 AS has_usable_tag
            FROM {catalog} c JOIN {movies} m USING (movie_id)
            WHERE c.first_observed_timestamp <= {cutoff};
        CREATE OR REPLACE TEMP VIEW known_interactions AS
            SELECT user_id, movie_id FROM training_ratings
            UNION
            SELECT user_id, movie_id FROM training_tags;
        """
    )
    # Features are tied to the cutoff and the files used to construct them.
    names = [MOVIES, catalog_name, *rating_names, *tag_names]
    identity = json.dumps([snapshot, cutoff, [release["sha256"][name] for name in names]])
    return TrainingSnapshot(snapshot, cutoff, hashlib.sha256(identity.encode()).hexdigest())


def prepare_dataset(data_dir: Path = DATA_DIR) -> dict:
    raw = data_dir / RAW_DATASET
    checksums = acquire_dataset(raw)
    # Reserve space for Parquet output and the temporary files written during preparation.
    with open_database(
        data_dir, write_budget=3 * sum((raw / file).stat().st_size for file in checksums)
    ) as db:
        load_csvs(db, raw)
        validate_source(db)
        stats = dataset_statistics(db)
        if any(stats[name] != count for name, count in SOURCE_COUNTS.items()):
            raise IntegrityError(
                "Parsed dataset counts differ from the official MovieLens 32M release."
            )
        if db.sql("SELECT count(*) FROM links").fetchone()[0] != stats["movies"]:
            raise IntegrityError("The dataset must contain one external link row per movie.")
        split = derive_split(db)
        export_partitions(db, data_dir / PROCESSED, split, checksums)
    return {"dataset": stats, "split": split}
