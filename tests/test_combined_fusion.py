"""Synthetic checks for the late-fusion Combined model (no MovieLens download needed)."""

import math

import numpy as np
import pytest
from scipy import sparse

from cineprofile.features import MovieFeatures
from cineprofile.recommender import Recommender


def _unit(dense: np.ndarray) -> sparse.csr_matrix:
    norms = np.linalg.norm(dense, axis=1, keepdims=True)
    return sparse.csr_matrix(
        np.divide(dense, norms, out=np.zeros_like(dense), where=norms > 0)
    ).astype(np.float32)


def _features(genre: np.ndarray, tag: np.ndarray) -> MovieFeatures:
    return MovieFeatures(
        movie_ids=np.arange(1, len(genre) + 1, dtype=np.int32),
        genre=_unit(genre.astype(np.float64)),
        tag=_unit(tag.astype(np.float64)),
        genre_terms=tuple(f"g{i}" for i in range(genre.shape[1])),
        tag_terms=tuple(f"t{i}" for i in range(tag.shape[1])),
    )


@pytest.mark.parametrize("alpha", [0.05, 0.25, 0.75])
def test_score_equals_weighted_sum_of_block_cosines(alpha):
    rng = np.random.default_rng(0)
    genre = (rng.random((40, 6)) < 0.4).astype(float)
    tag = (rng.random((40, 15)) < 0.2).astype(float) * rng.random((40, 15))
    feats = _features(genre, tag)
    engine = Recommender(None, feats, model="combined", alpha=alpha)

    liked = np.array([0, 3, 7, 12])
    ratings = np.array([4.0, 5.0, 4.5, 4.0])
    profile, used = engine.profile_from_rows(liked, ratings)
    assert profile is not None and used == len(liked)

    weights = ratings - 3.0
    expected = np.zeros(40)
    for block, scale in ((feats.genre.toarray(), alpha), (feats.tag.toarray(), 1 - alpha)):
        has = np.linalg.norm(block[liked], axis=1) > 0
        w = weights * has
        if w.sum() == 0:
            continue
        mean = (w / w.sum()) @ block[liked]
        mean /= np.linalg.norm(mean)
        expected += scale * (block @ mean)
    np.testing.assert_allclose(engine._scores(profile), expected, atol=1e-5)


def test_genre_only_movie_no_longer_beats_movie_with_matching_tags():
    # Liked movie: genre g0 + tag t0. Candidate 1 has only g0. Candidate 2 has g0 AND t0.
    genre = np.array([[1, 0], [1, 0], [1, 0]], dtype=float)
    tag = np.array([[1, 0], [0, 0], [1, 0]], dtype=float)
    engine = Recommender(None, _features(genre, tag), model="combined", alpha=0.25)
    profile, _ = engine.profile_from_rows(np.array([0]), np.array([5.0]))
    scores = engine._scores(profile)
    assert math.isclose(scores[1], 0.25, abs_tol=1e-6)  # genre-only: alpha * 1
    assert math.isclose(scores[2], 1.0, abs_tol=1e-6)  # both blocks match
    assert scores[2] > scores[1]


def test_untagged_liked_movie_does_not_dilute_tag_profile():
    genre = np.array([[1, 0], [0, 1], [1, 0]], dtype=float)
    tag = np.array([[1, 0], [0, 0], [1, 0]], dtype=float)  # movie 1 has no tags
    engine = Recommender(None, _features(genre, tag), model="combined", alpha=0.5)
    profile, used = engine.profile_from_rows(np.array([0, 1]), np.array([4.0, 4.0]))
    assert used == 2
    # Tag block still points fully at t0: candidate 2 matches it with cosine 1 on the tag side.
    assert engine._scores(profile)[2] > 0.5


def test_profile_without_any_vector_is_rejected():
    genre = np.zeros((2, 2))
    tag = np.zeros((2, 2))
    engine = Recommender(None, _features(genre, tag), model="combined", alpha=0.5)
    assert engine.profile_from_rows(np.array([0]), np.array([5.0])) == (None, 0)
