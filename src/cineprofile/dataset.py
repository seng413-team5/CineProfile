"""Acquire the official MovieLens 32M files and inspect them in DuckDB."""

import csv
import hashlib
import shutil
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import URLError
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

import duckdb

DATA_DIR = Path("data")
RAW_DATASET = Path("raw/ml-32m")
ARCHIVE_URL = "https://files.grouplens.org/datasets/movielens/ml-32m.zip"
SOURCE_MD5 = {
    "movies.csv": "0df90835c19151f9d819d0822e190797",
    "ratings.csv": "cf12b74f9ad4b94a011f079e26d4270a",
    "tags.csv": "963bf4fa4de6b8901868fddd3eb54567",
    "links.csv": "8f033867bcb4e6be8792b21468b4fa6e",
}
SOURCE_COUNTS = {"movies": 87_585, "ratings": 32_000_204, "users": 200_948, "tags": 2_000_072}
CSV_SCHEMAS = {
    "movies": {"movieId": "INTEGER", "title": "VARCHAR", "genres": "VARCHAR"},
    "ratings": {
        "userId": "INTEGER",
        "movieId": "INTEGER",
        "rating": "DOUBLE",
        "timestamp": "BIGINT",
    },
    "tags": {"userId": "INTEGER", "movieId": "INTEGER", "tag": "VARCHAR", "timestamp": "BIGINT"},
    "links": {"movieId": "INTEGER", "imdbId": "VARCHAR", "tmdbId": "BIGINT"},
}

GIB = 1024**3
MIN_FREE_BYTES = 10 * GIB
NO_GENRES = "(no genres listed)"
WHITESPACE = r"[\s\p{Z}\x{000B}\x{0085}]"


class DatasetError(Exception):
    """A local data or acquisition problem with an actionable message."""


class IntegrityError(DatasetError):
    """The source or a prepared artifact failed an integrity check."""


class ResourceError(DatasetError):
    """The operation cannot fit within the available disk, memory or spill limits."""


def require_free_space(directory: Path, write_budget: int = 0) -> int:
    free = shutil.disk_usage(directory).free
    if free < MIN_FREE_BYTES + write_budget:
        raise ResourceError(
            f"{directory}: {free / GIB:.2f} GiB free, "
            f"{(MIN_FREE_BYTES + write_budget) / GIB:.2f} GiB required including the reserve."
        )
    return free


@contextmanager
def open_database(data_dir: Path = DATA_DIR, *, write_budget: int = 0):
    """Use project-local spill space and reserve room for any expected output."""
    scratch = data_dir / "temporary"
    scratch.mkdir(parents=True, exist_ok=True)
    spill = min(8 * GIB, require_free_space(scratch, write_budget) - MIN_FREE_BYTES - write_budget)
    try:
        with (
            TemporaryDirectory(dir=scratch, prefix="duckdb-") as work,
            duckdb.connect(
                config={
                    "threads": "2",
                    "memory_limit": "4GiB",
                    "temp_directory": work,
                    "max_temp_directory_size": f"{spill}B",
                    "TimeZone": "UTC",
                    "preserve_insertion_order": "false",
                }
            ) as db,
        ):
            yield db
    except duckdb.OutOfMemoryException as exc:
        raise ResourceError(f"DuckDB reached its memory or spill limit. {exc}") from exc
    except duckdb.Error as exc:
        raise DatasetError(f"DuckDB could not read or process the data. {exc}") from exc


def verify_dataset(root: Path) -> dict[str, str]:
    """Compare every original CSV with the MD5 published by GroupLens."""
    for name, expected in SOURCE_MD5.items():
        path = root / name
        if not path.is_file():
            raise IntegrityError(f"Missing {path}. Use a complete MovieLens 32M directory.")
        with path.open("rb") as source:
            digest = hashlib.file_digest(source, lambda: hashlib.md5(usedforsecurity=False))
        if digest.hexdigest() != expected:
            raise IntegrityError(f"MD5 mismatch for {path}. Restore the official CSV.")
    return SOURCE_MD5.copy()


def acquire_dataset(root: Path) -> dict[str, str]:
    """Verify an existing download or fetch and verify the official archive."""
    if root.exists() or root.is_symlink():
        return verify_dataset(root)

    root.parent.mkdir(parents=True, exist_ok=True)
    require_free_space(root.parent, 3 * GIB)
    try:
        with TemporaryDirectory(dir=root.parent, prefix=".movielens-") as work:
            archive_path = Path(work) / "ml-32m.zip"
            extracted = Path(work) / "ml-32m"
            extracted.mkdir()
            with urlopen(ARCHIVE_URL, timeout=90) as response, archive_path.open("wb") as output:
                if not response.geturl().startswith("https://"):
                    raise IntegrityError("The MovieLens download must use HTTPS.")
                while chunk := response.read(1024**2):
                    if output.tell() + len(chunk) > 512 * 1024**2:
                        raise IntegrityError("The MovieLens ZIP exceeds the expected size.")
                    output.write(chunk)
            with ZipFile(archive_path) as archive:
                files = [archive.getinfo(f"ml-32m/{name}") for name in SOURCE_MD5]
                expanded_bytes = sum(member.file_size for member in files)
                if expanded_bytes > 2 * GIB:
                    raise IntegrityError("The MovieLens CSVs exceed the expected size.")
                require_free_space(root.parent, expanded_bytes)
                # Write only the four known local filenames, independent of ZIP member paths.
                for name, member in zip(SOURCE_MD5, files, strict=True):
                    with archive.open(member) as source, (extracted / name).open("wb") as output:
                        shutil.copyfileobj(source, output)
            checksums = verify_dataset(extracted)
            extracted.rename(root)
            return checksums
    except (BadZipFile, KeyError) as exc:
        raise IntegrityError(
            f"The download is missing or contains an invalid CSV member. {exc}"
        ) from exc
    except (URLError, TimeoutError) as exc:
        raise DatasetError(
            f"Could not download MovieLens 32M. Retry when the connection is available. {exc}"
        ) from exc


def trimmed(column: str) -> str:
    return rf"regexp_replace({column}, '^{WHITESPACE}+|{WHITESPACE}+$', '', 'g')"


def load_csvs(db: duckdb.DuckDBPyConnection, root: Path) -> None:
    """Load UTF-8 CSVs with explicit headers and types, preserving quoted text."""
    for table, schema in CSV_SCHEMAS.items():
        path = root / f"{table}.csv"
        with path.open(encoding="utf-8", newline="") as source:
            header = next(csv.reader(source, strict=True), [])
        if header != list(schema):
            raise IntegrityError(f"{path.name}: expected header {list(schema)}, got {header}.")

        # DuckDB can round decimal text when casting to integers. Check those tokens first.
        columns = dict(schema)
        fields = []
        for name, dtype in schema.items():
            if dtype in ("INTEGER", "BIGINT"):
                columns[name] = "VARCHAR"
                value = f"nullif({trimmed(name)}, '')" if name == "tmdbId" else name
                fields.append(
                    f"""CASE WHEN {value} IS NULL THEN NULL
                         WHEN regexp_full_match({name}, '[+-]?[0-9]+') THEN {name}::{dtype}
                         ELSE error('Invalid integer token in {table}.{name}') END AS {name}"""
                )
            else:
                fields.append(name)
        db.execute(
            f"""
            CREATE TEMP TABLE {table} AS
            SELECT {", ".join(fields)}
            FROM read_csv(?, columns = ?, auto_detect = false, header = true,
                          delim = ',', quote = '"', escape = '"', encoding = 'utf-8',
                          nullstr = '', allow_quoted_nulls = false, strict_mode = true,
                          ignore_errors = false, hive_partitioning = false)
            """,
            [str(path), columns],
        )


def validate_source(db: duckdb.DuckDBPyConnection) -> None:
    """Check identifier relationships, valid rating values and whole UTC epoch seconds."""
    for table in ("movies", "links"):
        count, valid_keys = db.sql(
            f"SELECT count(*), count(DISTINCT movieId) FILTER (WHERE movieId > 0) FROM {table}"
        ).fetchone()
        if count != valid_keys:
            raise IntegrityError(f"{table}: movie IDs must be positive and unique.")
    for table in ("ratings", "tags", "links"):
        if db.sql(f"SELECT 1 FROM {table} ANTI JOIN movies USING (movieId) LIMIT 1").fetchone():
            raise IntegrityError(f"{table}: found a movie ID absent from the catalog.")
    for table in ("ratings", "tags"):
        if db.sql(
            f"""
            SELECT 1 FROM {table}
            WHERE userId IS NULL OR userId <= 0 OR timestamp IS NULL
               OR timestamp NOT BETWEEN 0 AND 253402300799
            LIMIT 1
            """
        ).fetchone():
            raise IntegrityError(f"{table}: found an invalid user ID or UTC timestamp.")
    if db.sql(
        """
        SELECT 1 FROM ratings
        WHERE rating IS NULL OR rating NOT BETWEEN 0.5 AND 5 OR rating * 2 <> floor(rating * 2)
        LIMIT 1
        """
    ).fetchone():
        raise IntegrityError("Ratings must be half-star steps between 0.5 and 5.")
    if db.sql(
        "SELECT 1 FROM ratings GROUP BY userId, movieId HAVING count(*) > 1 LIMIT 1"
    ).fetchone():
        raise IntegrityError("Ratings contain duplicate user/movie pairs.")
    if db.sql(
        "SELECT 1 FROM tags ANTI JOIN (SELECT DISTINCT userId FROM ratings) USING (userId) LIMIT 1"
    ).fetchone():
        raise IntegrityError("Tags contain a user ID absent from ratings.")
    if db.sql(
        """
        SELECT 1 FROM links
        WHERE imdbId IS NULL OR NOT regexp_full_match(imdbId, '[0-9]+') OR tmdbId <= 0
        LIMIT 1
        """
    ).fetchone():
        raise IntegrityError("Links contain invalid external identifiers.")


def dataset_statistics(db: duckdb.DuckDBPyConnection) -> dict:
    """Return the core dataset counts, missing-content counts and rating distribution."""
    ratings, users, first, last = db.sql(
        "SELECT count(*), count(DISTINCT userId), min(timestamp), max(timestamp) FROM ratings"
    ).fetchone()
    movies, no_genres = db.sql(
        f"""
        SELECT count(*), count(*) FILTER (WHERE coalesce({trimmed("genres")}, '') IN ('', '{NO_GENRES}'))
        FROM movies
        """
    ).fetchone()
    tags, blank_tags = db.sql(
        f"SELECT count(*), count(*) FILTER (WHERE coalesce({trimmed('tag')}, '') = '') FROM tags"
    ).fetchone()
    return {
        "movies": movies,
        "users": users,
        "ratings": ratings,
        "tags": tags,
        "movies_without_genres": no_genres,
        "blank_tags": blank_tags,
        "first_rating_timestamp": first,
        "last_rating_timestamp": last,
        "rating_distribution": dict(
            db.sql(
                "SELECT rating, count(*) FROM ratings GROUP BY rating ORDER BY rating"
            ).fetchall()
        ),
    }
