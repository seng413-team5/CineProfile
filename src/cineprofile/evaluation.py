"""Evaluate top-five movie rankings on chronological validation and final-test data."""

import argparse
import csv
import json
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from time import perf_counter

import duckdb
import numpy as np
from threadpoolctl import threadpool_limits

from cineprofile.dataset import DATA_DIR, DatasetError, IntegrityError, open_database
from cineprofile.features import MovieFeatures, load_training_features
from cineprofile.preprocessing import (
    PROCESSED,
    RATING_FILES,
    TrainingSnapshot,
    checked_parquet,
    read_release,
)
from cineprofile.recommender import COMBINED_ALPHAS, POSITIVE_RATING, TOP_K, Recommender

BASE_MODELS = (("popularity", None), ("genre", None), ("tag", None))
VALIDATION_MODELS = (*BASE_MODELS, *(("combined", alpha) for alpha in COMBINED_ALPHAS))
FROZEN_ALPHA = 0.25
ITEM_OUTCOMES = ("historically_unavailable", "no_combined_vector", "prior_interaction", "eligible")
USER_OUTCOMES = (
    "no_historical_positive_preferences",
    "positive_history_without_combined_profile",
    "usable_profile_without_eligible_relevance",
    "primary_cohort",
)
BATCH_SIZE = 256


def ranking_metrics(recommendations, relevant: set[int]) -> tuple[float, float, float]:
    """Count hits and sum precision at each hit rank to obtain P@5, R@5 and AP@5."""
    top = tuple(islice(recommendations, TOP_K))
    if len(set(top)) != len(top):
        raise ValueError("Duplicate movie IDs in the top five.")
    if not relevant:
        return 0.0, 0.0, 0.0

    hits, precision_at_hits = 0, 0.0
    for rank, movie in enumerate(top, 1):
        if movie in relevant:
            hits += 1
            precision_at_hits += hits / rank
    return hits / TOP_K, hits / len(relevant), precision_at_hits / min(TOP_K, len(relevant))


@dataclass
class ModelTotals:
    users: int = 0
    precision: float = 0.0
    recall: float = 0.0
    average_precision: float = 0.0
    users_with_hit: int = 0
    users_with_profile: int = 0
    recommendations: int = 0
    elapsed_seconds: float = 0.0

    def add(self, recommendations, relevant: set[int], has_profile: bool) -> None:
        precision, recall, average_precision = ranking_metrics(recommendations, relevant)
        self.users += 1
        self.precision += precision
        self.recall += recall
        self.average_precision += average_precision
        self.users_with_hit += precision > 0
        self.users_with_profile += has_profile
        self.recommendations += len(recommendations)

    def result(self, model: str, alpha: float | None, cohort: int) -> dict:
        return {
            "model": model,
            "alpha": alpha,
            "cohort_users": cohort,
            "evaluated_users": self.users,
            "precision_at_5": self.precision / self.users,
            "recall_at_5": self.recall / self.users,
            "map_at_5": self.average_precision / self.users,
            "users_with_hit": self.users_with_hit,
            "users_with_profile": self.users_with_profile if model != "popularity" else None,
            "profile_coverage": self.users_with_profile / self.users
            if model != "popularity"
            else None,
            "mean_list_length": self.recommendations / self.users,
            "ranking_seconds": self.elapsed_seconds,
        }


def select_alpha(validation_maps: dict[float, float]) -> float:
    return max(COMBINED_ALPHAS, key=lambda alpha: (validation_maps[alpha], alpha == 0.50, -alpha))


def prepare_cohort(db: duckdb.DuckDBPyConnection, features: MovieFeatures) -> dict:
    """Count disjoint item losses and form a single cohort for every model."""
    db.register(
        "movie_rows",
        {
            "movie_id": features.movie_ids,
            "matrix_row": np.arange(len(features.movie_ids), dtype=np.int32),
            "eligible": features.candidate_mask,
        },
    )
    db.execute("CREATE TEMP TABLE heldout_users AS SELECT DISTINCT user_id FROM evaluation_ratings")
    db.execute(
        """
        CREATE TEMP TABLE positive_labels AS
        SELECT DISTINCT user_id, movie_id
        FROM evaluation_ratings WHERE rating >= ?
        """,
        [POSITIVE_RATING],
    )
    db.execute(
        """
        CREATE TEMP TABLE classified_labels AS
        SELECT p.user_id, p.movie_id,
            CASE WHEN m.movie_id IS NULL THEN 'historically_unavailable'
                 WHEN NOT m.eligible THEN 'no_combined_vector'
                 WHEN EXISTS (
                    SELECT 1 FROM known_interactions i
                    WHERE i.user_id = p.user_id AND i.movie_id = p.movie_id
                 ) THEN 'prior_interaction'
                 ELSE 'eligible'
            END AS outcome
        FROM positive_labels p LEFT JOIN movie_rows m USING (movie_id)
        """
    )
    db.execute(
        """
        CREATE TEMP TABLE eligible_labels AS
        SELECT user_id, list(movie_id ORDER BY movie_id) AS relevant
        FROM classified_labels WHERE outcome = 'eligible' GROUP BY user_id
        """
    )
    db.execute(
        """
        CREATE TEMP TABLE classified_users AS
        WITH positive_history AS (
            SELECT r.user_id, bool_or(coalesce(m.eligible, false)) AS usable
            FROM training_ratings r JOIN heldout_users USING (user_id)
            LEFT JOIN movie_rows m USING (movie_id)
            WHERE r.rating >= ?
            GROUP BY r.user_id
        )
        SELECT h.user_id,
            CASE WHEN p.user_id IS NULL THEN 'no_historical_positive_preferences'
                 WHEN NOT p.usable THEN 'positive_history_without_combined_profile'
                 WHEN e.user_id IS NULL THEN 'usable_profile_without_eligible_relevance'
                 ELSE 'primary_cohort'
            END AS outcome
        FROM heldout_users h LEFT JOIN positive_history p USING (user_id)
        LEFT JOIN eligible_labels e USING (user_id)
        """,
        [POSITIVE_RATING],
    )
    coverage = {}
    for label, table, outcomes in (
        ("positive_items", "classified_labels", ITEM_OUTCOMES),
        ("users", "classified_users", USER_OUTCOMES),
    ):
        counts = dict(
            db.execute(f"SELECT outcome, count(*) FROM {table} GROUP BY outcome").fetchall()
        )
        coverage[label] = {"total": sum(counts.values()), **dict.fromkeys(outcomes, 0), **counts}
    coverage["historical_movies"] = len(features.movie_ids)
    coverage["common_candidate_movies"] = int(features.candidate_mask.sum())
    coverage["users_without_eligible_relevance"] = db.execute(
        "SELECT count(*) FROM heldout_users ANTI JOIN eligible_labels USING (user_id)"
    ).fetchone()[0]
    coverage["users_without_combined_profile"] = (
        coverage["users"]["no_historical_positive_preferences"]
        + coverage["users"]["positive_history_without_combined_profile"]
    )
    return coverage


def prepare_histories(db: duckdb.DuckDBPyConnection) -> None:
    """Collect each cohort user's prior interactions, positive ratings and relevant items."""
    db.execute(
        """
        CREATE TEMP TABLE evaluated_histories AS
        WITH cohort AS (
            SELECT user_id FROM classified_users WHERE outcome = 'primary_cohort'
        ), seen AS (
            SELECT i.user_id, list(m.matrix_row ORDER BY m.matrix_row) AS seen_rows
            FROM known_interactions i JOIN cohort USING (user_id)
            JOIN movie_rows m USING (movie_id)
            GROUP BY i.user_id
        ), positives AS (
            SELECT r.user_id,
                list(m.matrix_row ORDER BY m.matrix_row) AS positive_rows,
                list(r.rating ORDER BY m.matrix_row) AS ratings
            FROM training_ratings r JOIN cohort USING (user_id)
            JOIN movie_rows m USING (movie_id)
            WHERE r.rating >= ?
            GROUP BY r.user_id
        )
        SELECT user_id, seen_rows, positive_rows, ratings, relevant
        FROM cohort JOIN seen USING (user_id) JOIN positives USING (user_id)
        JOIN eligible_labels USING (user_id)
        """,
        [POSITIVE_RATING],
    )


def popularity_order(db: duckdb.DuckDBPyConnection) -> list[int]:
    rows = db.execute(
        """
        WITH counts AS (SELECT movie_id, count(*) AS events FROM training_ratings GROUP BY movie_id)
        SELECT matrix_row FROM movie_rows LEFT JOIN counts USING (movie_id)
        WHERE eligible ORDER BY coalesce(events, 0) DESC, movie_id
        """
    ).fetchall()
    return [row for (row,) in rows]


def evaluate_models(
    db: duckdb.DuckDBPyConnection,
    features: MovieFeatures,
    models: tuple,
    cohort_size: int,
) -> list[dict]:
    popular = popularity_order(db)
    shared_mask = features.candidate_mask
    totals = [ModelTotals() for _ in models]
    # The scoring instances have no access to the evaluator's temporary label views.
    with db.cursor() as scoring_db:
        engines = [
            None
            if model == "popularity"
            else Recommender(scoring_db, features, model=model, alpha=alpha)
            for model, alpha in models
        ]
        stream = db.execute(
            "SELECT seen_rows, positive_rows, ratings, relevant FROM evaluated_histories ORDER BY user_id"
        )
        while batch := stream.fetchmany(BATCH_SIZE):
            for seen_rows, positive_rows, ratings, labels in batch:
                relevant = set(labels)
                unseen = shared_mask.copy()
                unseen[seen_rows] = False
                candidates = np.flatnonzero(unseen)
                positive_rows = np.asarray(positive_rows, dtype=np.intp)
                ratings = np.asarray(ratings)
                for engine, tally in zip(engines, totals, strict=True):
                    start = perf_counter()
                    if engine is None:
                        top = list(islice((row for row in popular if unseen[row]), TOP_K))
                        has_profile = False
                    else:
                        profile, _ = engine.profile_from_rows(positive_rows, ratings)
                        has_profile = profile is not None
                        if engine.model == "combined" and profile is None:
                            raise IntegrityError("A primary cohort user has no combined profile.")
                        top = engine.rank_rows(profile, candidates)[0] if has_profile else []
                    tally.add(features.movie_ids[top], relevant, has_profile)
                    tally.elapsed_seconds += perf_counter() - start
    return [tally.result(*model, cohort_size) for model, tally in zip(models, totals, strict=True)]


def register_evaluation_partition(
    db: duckdb.DuckDBPyConnection, root: Path, training: TrainingSnapshot
) -> None:
    """Open held-out ratings explicitly on the offline evaluation connection."""
    partition = {"validation": "validation", "final": "final_test"}[training.name]
    release = read_release(root)
    ratings = checked_parquet(root, release, [RATING_FILES[partition]])
    db.execute(f"CREATE TEMP VIEW evaluation_ratings AS SELECT * FROM {ratings}")
    count, nonnull, first, last = db.sql(
        "SELECT count(*), count(timestamp), min(timestamp), max(timestamp) FROM evaluation_ratings"
    ).fetchone()
    split = release["split"]
    if (
        count != split["rating_counts"][partition]
        or nonnull != count
        or first <= training.cutoff
        or (partition == "validation" and last > split["outer_cutoff"])
    ):
        raise IntegrityError(
            f"{partition} ratings disagree with the recorded count or time window."
        )


def evaluate_snapshot(data_dir: Path, snapshot: str, models: tuple) -> tuple[list[dict], dict]:
    start = perf_counter()
    # Training views and features are opened before labels. Only this offline connection sees labels.
    with open_database(data_dir) as db, threadpool_limits(1):
        training, features = load_training_features(db, data_dir, snapshot)
        register_evaluation_partition(db, data_dir / PROCESSED, training)
        coverage = prepare_cohort(db, features)
        cohort = coverage["users"]["primary_cohort"]
        if not cohort:
            raise DatasetError(f"{snapshot} has no eligible evaluation users.")
        prepare_histories(db)
        if db.sql("SELECT count(*) FROM evaluated_histories").fetchone()[0] != cohort:
            raise IntegrityError("Prepared histories disagree with the evaluation cohort.")
        results = evaluate_models(db, features, models, cohort)
    coverage.update(
        evaluated_users=cohort,
        cutoff_timestamp=training.cutoff,
        snapshot_id=training.snapshot_id,
        elapsed_seconds=perf_counter() - start,
    )
    return results, coverage


def run_evaluation(data_dir: Path, output: Path) -> dict:
    """Reproduce the validation decision before opening the final test with the frozen weight."""
    validation, validation_coverage = evaluate_snapshot(data_dir, "validation", VALIDATION_MODELS)
    maps = {row["alpha"]: row["map_at_5"] for row in validation if row["model"] == "combined"}
    if select_alpha(maps) != FROZEN_ALPHA:
        raise IntegrityError("Validation did not reproduce the approved Combined alpha of 0.25.")

    final_models = (*BASE_MODELS, ("combined", FROZEN_ALPHA))
    final, final_coverage = evaluate_snapshot(data_dir, "final", final_models)
    coverage = {
        "selected_alpha": FROZEN_ALPHA,
        "validation": validation_coverage,
        "final": final_coverage,
    }
    output.mkdir(parents=True, exist_ok=True)
    for filename, results in (
        ("validation_results.csv", validation),
        ("final_test_results.csv", final),
    ):
        with (output / filename).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(results[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(results)
    (output / "evaluation_coverage.json").write_text(
        json.dumps(coverage, indent=2) + "\n", encoding="utf-8"
    )
    return coverage


def main() -> None:
    argparse.ArgumentParser(description="Reproduce validation and final-test metrics.").parse_args()
    output = Path("results/reproduced")
    try:
        summary = run_evaluation(DATA_DIR, output)
    except (DatasetError, OSError) as exc:
        raise SystemExit(str(exc)) from exc
    print(json.dumps(summary, indent=2))
    print(f"Evaluation CSVs written to {output}.")
