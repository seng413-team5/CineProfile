"""Measure how many top-five slots go to genre-only movies (movies without a tag vector).

Run after cineprofile-prepare, from the project root:
    uv run --locked --no-dev python scripts/measure_slot_share.py
The result is printed and written to results/reproduced/slot_share.json.
"""

import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from cineprofile.dataset import DATA_DIR, open_database
from cineprofile.evaluation import (
    prepare_cohort,
    prepare_histories,
    register_evaluation_partition,
)
from cineprofile.features import load_training_features
from cineprofile.preprocessing import PROCESSED
from cineprofile.recommender import Recommender

MODELS = (("tag", None), ("combined", 0.05), ("combined", 0.25), ("combined", 0.50))


def genre_only_slots(engine, features, users) -> tuple[int, int]:
    """Return (all top-five slots, slots given to movies that have genres but no tag vector)."""
    tagless = np.diff(features.tag.indptr) == 0
    shared = features.candidate_mask
    slots = tagless_slots = 0
    for seen_rows, positive_rows, ratings in users:
        unseen = shared.copy()
        unseen[seen_rows] = False
        profile, _ = engine.profile_from_rows(
            np.asarray(positive_rows, dtype=np.intp), np.asarray(ratings)
        )
        if profile is None:
            continue
        top = engine.rank_rows(profile, np.flatnonzero(unseen))[0]
        slots += len(top)
        tagless_slots += int(tagless[top].sum())
    return slots, tagless_slots


def main() -> None:
    with open_database(DATA_DIR) as db, threadpool_limits(1):
        training, features = load_training_features(db, DATA_DIR, "final")
        register_evaluation_partition(db, DATA_DIR / PROCESSED, training)
        prepare_cohort(db, features)
        prepare_histories(db)
        users = db.execute(
            "SELECT seen_rows, positive_rows, ratings FROM evaluated_histories ORDER BY user_id"
        ).fetchall()

        shared = features.candidate_mask
        tagless = np.diff(features.tag.indptr) == 0
        report = {
            "evaluated_users": len(users),
            "candidate_movies": int(shared.sum()),
            "genre_only_candidates": int((shared & tagless).sum()),
            "genre_only_candidate_share": float((shared & tagless).sum() / shared.sum()),
            "models": {},
        }
        with db.cursor() as scoring_db:
            for model, alpha in MODELS:
                engine = Recommender(scoring_db, features, model=model, alpha=alpha)
                slots, tagless_slots = genre_only_slots(engine, features, users)
                name = model if alpha is None else f"combined_alpha_{alpha}"
                report["models"][name] = {
                    "slots": slots,
                    "genre_only_slots": tagless_slots,
                    "genre_only_share": tagless_slots / slots,
                }
    output = Path("results/reproduced/slot_share.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
