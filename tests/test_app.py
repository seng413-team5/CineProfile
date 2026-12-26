from base64 import b64decode
from contextlib import contextmanager
from dataclasses import replace
from html import escape
from math import acos, atan2, ceil, degrees, hypot
from pathlib import Path
from re import findall, search
from types import SimpleNamespace
from xml.etree import ElementTree

import pytest
from streamlit.testing.v1 import AppTest

from cineprofile import insights, presentation
from cineprofile.dataset import DatasetError, ResourceError
from cineprofile.recommender import (
    FeatureContribution,
    Recommendation,
    RecommendationResult,
    RecommendationStatus,
    Recommender,
)

APP = Path(__file__).resolve().parents[1] / "app.py"
FINAL_FEATURES = APP.parent / "data/processed/academic/features/final/features.json"
REQUIRES_MOVIELENS = pytest.mark.skipif(
    not FINAL_FEATURES.is_file(), reason="Official prepared MovieLens snapshot is absent"
)


def _app() -> AppTest:
    return AppTest.from_file(str(APP), default_timeout=15).run()


def _submit(app: AppTest, user_id: str) -> AppTest:
    app.text_input(key="movielens_user_id").set_value(user_id)
    return app.button(key="submit_recommendations").click().run()


def _markup(app: AppTest) -> str:
    assert not app.exception
    return "\n".join(element.proto.body for element in app.get("html"))


def _check_angle(markup: str, score: float) -> None:
    match = search(r"data:image/svg\+xml;base64,([A-Za-z0-9+/=]+)", markup)
    assert match
    source = b64decode(match[1]).replace(b' xmlns="http://www.w3.org/2000/svg"', b"", 1)
    svg = ElementTree.fromstring(source)
    expected = degrees(acos(min(1.0, score)))
    label = svg.find(".//text[@class='cp-angle-label']")
    if expected == 0:
        shared = svg.find(".//line[@class='cp-shared-vector']").attrib
        assert float(shared["x2"]) > float(shared["x1"])
        assert shared["y2"] == shared["y1"]
        assert svg.find(".//line[@class='cp-movie-vector']") is None
        assert svg.find(".//path[@class='cp-angle-arc']") is None
        assert label.text == "θ = 0.0°"
        assert svg.find(".//text[@class='cp-shared-label']").text == "u and v · shared direction"
        return

    profile = svg.find(".//line[@class='cp-user-vector']").attrib
    film = svg.find(".//line[@class='cp-movie-vector']").attrib
    x, y = float(profile["x1"]), float(profile["y1"])
    assert (float(film["x1"]), float(film["y1"])) == (x, y)
    ux, uy = float(profile["x2"]) - x, float(profile["y2"]) - y
    vx, vy = float(film["x2"]) - x, float(film["y2"]) - y
    actual = degrees(atan2(abs(ux * vy - uy * vx), ux * vx + uy * vy))
    assert actual == pytest.approx(expected, abs=1e-6)
    assert label.text == f"θ ≈ {expected:.1f}°"
    arc = svg.find(".//path[@class='cp-angle-arc']").attrib["d"]
    start_x, start_y, radius, _, _, _, _, end_x, end_y = map(
        float, findall(r"-?\d+(?:\.\d+)?", arc)
    )
    assert (start_x, start_y) == (x + radius, y)
    assert hypot(end_x - x, end_y - y) == pytest.approx(radius, abs=1e-8)
    assert degrees(atan2(y - end_y, end_x - x)) == pytest.approx(expected, abs=1e-6)


def _bar_widths(markup: str) -> list[float]:
    return [float(width) for width in findall(r'style="width:([0-9.]+)%"', markup)]


def _check_method(app: AppTest, user_id: int, movie: Recommendation) -> None:
    markup = _markup(app)
    assert f'data-movie-id="{movie.movie_id:d}"' in markup
    assert f"User {user_id} · Rank {movie.rank:02d}" in markup
    assert f"MovieLens ID {movie.movie_id:d}" in markup
    assert escape(movie.title, quote=True) in markup
    assert f"{movie.score:.6f}" in markup
    _check_angle(markup, movie.score)
    largest = max(item.contribution for item in movie.shared_features)
    scale = max(0.03, ceil(largest * 100) / 100)
    assert _bar_widths(markup) == pytest.approx(
        [100 * item.contribution / scale for item in movie.shared_features]
    )
    for item in movie.shared_features:
        assert escape(item.name, quote=True) in markup
        assert f"{item.contribution:+.4f}" in markup


def _movie(user_id: int, rank: int) -> Recommendation:
    return Recommendation(
        rank=rank,
        movie_id=user_id * 100 + rank,
        title=f'<Film "{rank}" for {user_id}>',
        genres=("Drama & Crime",),
        score=0.420034,
        shared_features=(FeatureContribution("tag", "<tag>", 0.03),),
    )


@pytest.fixture
def simulated_engine(monkeypatch):
    """Return a request log for a deterministic engine double."""
    calls = []
    opens = []

    def recommend(user_id):
        calls.append(user_id)
        if user_id == 99:
            return RecommendationResult(
                user_id, RecommendationStatus.NO_USABLE_POSITIVE_FEATURES, 3
            )
        count = min(user_id, 5)
        status = (
            RecommendationStatus.OK if count == 5 else RecommendationStatus.INSUFFICIENT_CANDIDATES
        )
        return RecommendationResult(
            user_id, status, 3, 2, tuple(_movie(user_id, rank) for rank in range(1, count + 1))
        )

    @contextmanager
    def open_engine(*, snapshot, model, weighting):
        assert (snapshot, model, weighting) == ("final", "tag", "rating")
        opens.append(snapshot)
        yield SimpleNamespace(recommend=recommend)

    monkeypatch.setattr(Recommender, "open", open_engine)
    return SimpleNamespace(opens=opens, calls=calls)


def test_simulated_navigation_reuses_result_and_new_user_clears(simulated_engine):
    app = _app()
    assert not app.exception
    assert app.text_input[0].value == "42"
    assert simulated_engine.opens == []
    app.button(key="nav_recommendations").click().run()
    assert "Ready for discovery" in _markup(app)
    app.button(key="nav_discover").click().run()

    _submit(app, "42")
    report = _markup(app)
    assert "Historical User 42" in report
    assert "&lt;Film &quot;1&quot; for 42&gt;" in report
    assert "Drama &amp; Crime" in report
    assert "&lt;tag&gt; <b>+0.0300</b>" in report
    assert 'value="0.420034000000"' in report
    app.button(key="nav_discover").click().run()
    assert 'class="cp-film ' not in _markup(app)
    app.button(key="nav_recommendations").click().run()
    assert report == _markup(app)
    assert simulated_engine.calls == [42]
    assert len(simulated_engine.opens) == 1

    app.button(key="new_user").click().run()
    assert app.text_input[0].value == ""
    assert app.session_state.outcome is None
    app.button(key="nav_recommendations").click().run()
    assert "Ready for discovery" in _markup(app)
    assert 'class="cp-film ' not in _markup(app)


@pytest.mark.parametrize(
    ("raw_user_id", "message"),
    [("", "Enter a MovieLens user ID"), ("abc", "Invalid user ID")],
)
def test_simulated_invalid_request_replaces_result(simulated_engine, raw_user_id, message):
    app = _submit(_app(), "42")
    app.button(key="nav_discover").click().run()
    _submit(app, raw_user_id)
    report = _markup(app)
    assert message in report
    assert "Historical User 42" not in report
    assert "usable tag vectors" not in report
    assert 'class="cp-film ' not in report
    app.button(key="nav_recommendations").click().run()
    assert "Ready for discovery" in _markup(app)
    assert simulated_engine.calls == [42]


def test_simulated_profile_without_tag_vectors(simulated_engine):
    app = _submit(_app(), "99")
    assert "No usable tag features" in _markup(app)
    assert 'class="cp-film ' not in _markup(app)


@pytest.mark.parametrize("count", range(5))
def test_simulated_short_result_renders_only_eligible_films(monkeypatch, count):
    @contextmanager
    def open_engine(**_):
        def recommend(user_id):
            return RecommendationResult(
                user_id,
                RecommendationStatus.INSUFFICIENT_CANDIDATES,
                3,
                2,
                tuple(_movie(user_id, rank) for rank in range(1, count + 1)),
            )

        yield SimpleNamespace(recommend=recommend)

    monkeypatch.setattr(Recommender, "open", open_engine)
    app = _submit(_app(), "42")
    report = _markup(app)
    assert report.count('class="cp-film ') == count
    assert "Five films" not in report
    assert ("eligible unseen" if count else "No eligible films") in report
    assert "usable tag vectors" in report


@pytest.mark.parametrize(
    ("error_type", "message"),
    [(DatasetError, "Training data unavailable"), (ResourceError, "Resource limit reached")],
)
def test_simulated_setup_and_resource_errors(monkeypatch, error_type, message):
    def open_engine(**_):
        raise error_type("private diagnostic details")

    monkeypatch.setattr(Recommender, "open", open_engine)
    app = _submit(_app(), "42")
    report = _markup(app)
    assert message in report
    assert "private diagnostic details" not in report
    assert 'class="cp-film ' not in report


def test_simulated_missing_artwork_keeps_form_and_results_usable(
    monkeypatch, tmp_path, simulated_engine
):
    (tmp_path / "immersive.css").write_text(".cp-artwork { aspect-ratio: 676 / 515; }")
    monkeypatch.setattr(presentation, "STATIC_DIR", tmp_path)
    app = _submit(_app(), "42")
    report = _markup(app)
    assert "Five films for your taste." in report
    assert 'class="cp-featured-image"' not in report
    assert "Abstract editorial artwork" not in report
    app.button(key="new_user").click().run()
    _submit(app, "")
    assert "Enter a MovieLens user ID" in _markup(app)


def test_simulated_two_sessions_keep_distinct_outcomes(simulated_engine):
    first = _submit(_app(), "42")
    second = _app()
    second.button(key="nav_recommendations").click().run()
    assert "Ready for discovery" in _markup(second)
    second.button(key="nav_discover").click().run()
    _submit(second, "43")
    assert first.session_state.outcome.user_id == 42
    assert second.session_state.outcome.user_id == 43
    assert simulated_engine.calls == [42, 43]


@REQUIRES_MOVIELENS
@pytest.mark.parametrize(
    ("user_id", "ordered_ids", "scores", "count"),
    [
        (42, [920, 527, 1945, 1372, 926], "0.420034 0.403425 0.402519 0.400203 0.378685", 34),
        (43, [1213, 2959, 1721, 7153, 6870], "0.357662 0.354497 0.348532 0.348057 0.347115", 40),
    ],
)
def test_real_movielens_result_and_display(monkeypatch, user_id, ordered_ids, scores, count):
    original_open = Recommender.open
    calls = []

    def counted_open(**options):
        calls.append(options)
        return original_open(**options)

    monkeypatch.setattr(Recommender, "open", counted_open)
    app = _submit(_app(), str(user_id))
    result = app.session_state.outcome
    assert result.user_id == user_id
    assert result.status == RecommendationStatus.OK
    assert result.positive_rating_count == result.usable_positive_movie_count == count
    assert [movie.movie_id for movie in result.recommendations] == ordered_ids
    assert [f"{movie.score:.6f}" for movie in result.recommendations] == scores.split()
    report = _markup(app)
    assert f"Historical User {user_id}" in report
    previous = -1
    for movie in result.recommendations:
        position = report.index(f'data-movie-id="{movie.movie_id}"')
        assert position > previous
        previous = position
        card = report[position : report.index("</article>", position)]
        assert escape(movie.title, quote=True) in card
        assert escape(" · ".join(movie.genres), quote=True) in card
        assert f"{movie.score:.6f}" in card
        for feature in movie.shared_features:
            assert escape(feature.name, quote=True) in card
            assert f"{feature.contribution:+.4f}" in card
    original = app.session_state.outcome
    app.button(key="explain_featured").click().run()
    _check_method(app, user_id, result.recommendations[0])
    selected = result.recommendations[3]
    app.selectbox(key="method_movie").select(selected.movie_id).run()
    _check_method(app, user_id, selected)
    assert app.session_state.selected_movie_id == selected.movie_id
    if user_id == 42:
        app.button(key="nav_research").click().run()
        assert "Evidence over intuition." in _markup(app)
        app.button(key="nav_recommendations").click().run()
        assert app.session_state.outcome is original
        app.button(key="nav_method").click().run()
        _check_method(app, user_id, selected)
    else:
        app.button(key="method_new_user").click().run()
        _submit(app, "abc")
        app.button(key="nav_method").click().run()
        markup = _markup(app)
        assert "Generate recommendations in Discover" in markup
        assert 'class="cp-vector-plane"' not in markup
        assert str(selected.movie_id) not in markup
        assert app.session_state.selected_movie_id is None
    assert calls == [{"snapshot": "final", "model": "tag", "weighting": "rating"}]


@REQUIRES_MOVIELENS
@pytest.mark.parametrize(
    ("user_id", "status", "message"),
    [
        (2147483647, RecommendationStatus.UNKNOWN_USER, "No historical user found"),
        (3558, RecommendationStatus.NO_POSITIVE_RATINGS, "Not enough historical ratings"),
    ],
)
def test_real_movielens_feedback(user_id, status, message):
    app = _submit(_app(), str(user_id))
    assert app.session_state.outcome.status == status
    assert message in _markup(app)
    assert 'class="cp-film ' not in _markup(app)


@pytest.mark.parametrize(
    ("raw_score", "expected_score"),
    [
        pytest.param(1.0000000048838802, 1.0, id="phase05"),
        pytest.param(1.0 + 2**-23, 1.0, id="float32-ulp"),
        pytest.param(1.0, 1.0, id="one"),
        pytest.param(0.9999999, 0.9999999, id="near-one"),
        pytest.param(0.420034167, 0.420034167, id="ordinary"),
        pytest.param(1e-12, 1e-12, id="tiny"),
        pytest.param(0.0, 0.0, id="zero"),
        pytest.param(1.0 + 2**-22, None, id="two-ulps"),
        pytest.param(1.01, None, id="excessive"),
        pytest.param(-1e-12, None, id="negative"),
        pytest.param(float("nan"), None, id="nan"),
        pytest.param(float("inf"), None, id="positive-infinity"),
        pytest.param(float("-inf"), None, id="negative-infinity"),
    ],
)
def test_cosine_score_display_consistent_in_both_views(monkeypatch, raw_score, expected_score):
    featured = replace(_movie(42, 1), score=raw_score)
    if expected_score is not None and expected_score < 0.03:
        featured = replace(featured, shared_features=())
    second = replace(_movie(42, 2), score=min(1.0, expected_score or 0.0))
    result = RecommendationResult(
        42, RecommendationStatus.INSUFFICIENT_CANDIDATES, 3, 2, (featured, second)
    )

    @contextmanager
    def open_engine(**_):
        yield SimpleNamespace(recommend=lambda _: result)

    monkeypatch.setattr(Recommender, "open", open_engine)
    app = _submit(_app(), "42")
    cards = _markup(app)
    featured_card = cards.split("</article>", 1)[0]
    score_text = "Unavailable" if expected_score is None else f"{expected_score:.6f}"
    assert f"<strong>{score_text}</strong>" in featured_card
    assert findall(r'data-movie-id="(\d+)"', cards) == [
        str(featured.movie_id),
        str(second.movie_id),
    ]
    meter = search(r'<meter class="cp-score-meter" min="0" max="1" value="([^"]+)"', cards)
    if expected_score is None:
        assert meter is None
    else:
        assert meter and float(meter[1]) == pytest.approx(expected_score, rel=0, abs=5e-13)

    app.button(key="explain_featured").click().run()
    method = _markup(app)
    label = "cos θ" if expected_score else "Cosine similarity"
    assert f"<strong>{score_text}</strong><span>{label}</span>" in method
    if expected_score:
        _check_angle(method, expected_score)
    else:
        assert "Angle unavailable" in method
        assert 'class="cp-vector-plane"' not in method
        assert 'class="cp-quantity-track"' not in method
    assert app.session_state.outcome is result
    assert app.session_state.outcome.recommendations[0].score is raw_score


@pytest.mark.parametrize("score", [0.420034167, 0.9999999, 1.0000000001])
def test_conceptual_geometry_computes_actual_bearings_and_arc(score):
    _check_angle(insights._vector_plane(presentation.display_cosine_score(score)), score)


@pytest.mark.parametrize("score", [0.0, float("nan"), float("inf"), -0.2, 1.25])
def test_unavailable_geometry_for_zero_or_invalid_scores(score):
    result = insights._vector_plane(presentation.display_cosine_score(score))
    assert "Angle unavailable" in result
    assert 'class="cp-vector-plane"' not in result


def test_shared_tag_bars_scale_together_and_escape_long_markup():
    movie = _movie(42, 1)
    name = '<tag "&"> ' + "long" * 90
    features = (
        FeatureContribution("tag", name, 0.0437123456),
        FeatureContribution("tag", "second", 0.0123123456),
    )
    markup = insights._contributions(replace(movie, shared_features=features))
    assert escape(name, quote=True) in markup
    assert "+0.0437" in markup
    assert "0–0.05" in markup
    assert _bar_widths(markup) == pytest.approx([87.4246912, 24.6246912])
    assert "No shared tag contributions" in insights._contributions(
        replace(movie, shared_features=())
    )


def test_simulated_zero_score_keeps_score_and_omits_angle(monkeypatch):
    @contextmanager
    def open_engine(**_):
        movie = replace(_movie(42, 1), score=0.0, shared_features=())
        yield SimpleNamespace(
            recommend=lambda user_id: RecommendationResult(
                user_id, RecommendationStatus.INSUFFICIENT_CANDIDATES, 3, 2, (movie,)
            )
        )

    monkeypatch.setattr(Recommender, "open", open_engine)
    app = _submit(_app(), "42")
    app.button(key="explain_featured").click().run()
    markup = _markup(app)
    assert "<strong>0.000000</strong><span>Cosine similarity</span>" in markup
    assert "Angle unavailable" in markup
    assert "zero overlap" in markup
    assert "No shared tag contributions" in markup
    assert 'class="cp-vector-plane"' not in markup


def test_zero_candidate_result_has_no_method_selection(monkeypatch):
    @contextmanager
    def open_engine(**_):
        yield SimpleNamespace(
            recommend=lambda user_id: RecommendationResult(
                user_id, RecommendationStatus.INSUFFICIENT_CANDIDATES, 3, 2
            )
        )

    monkeypatch.setattr(Recommender, "open", open_engine)
    app = _submit(_app(), "42")
    app.button(key="nav_method").click().run()
    assert "no eligible film to explain" in _markup(app)
    assert not app.selectbox


def test_unexpected_engine_failure_is_logged_and_retry_recovers(monkeypatch, caplog):
    attempts = []

    @contextmanager
    def open_engine(**_):
        attempts.append(1)
        if len(attempts) == 1:
            raise RuntimeError("private engine diagnostics")
        yield SimpleNamespace(
            recommend=lambda user_id: RecommendationResult(
                user_id, RecommendationStatus.INSUFFICIENT_CANDIDATES, 3, 2, (_movie(user_id, 1),)
            )
        )

    monkeypatch.setattr(Recommender, "open", open_engine)
    app = _submit(_app(), "42")
    assert app.session_state.pending is None
    assert "could not be completed" in _markup(app)
    assert "private engine diagnostics" not in _markup(app)
    assert any(record.exc_info and record.exc_info[0] is RuntimeError for record in caplog.records)
    _submit(app, "43")
    assert app.session_state.outcome.user_id == 43
    assert app.session_state.pending is None
    assert len(attempts) == 2


def test_research_without_prepared_data(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)

    def unexpected_engine(**_):
        pytest.fail("Research invoked the recommender")

    monkeypatch.setattr(Recommender, "open", unexpected_engine)
    app = _app()
    app.button(key="nav_research").click().run()
    markup = _markup(app)
    assert "7,495 eligible users out of 38,272 held-out users" in markup
    expected = [
        "0.105030 0.018956 0.074081",
        "0.007258 0.000927 0.003593",
        "0.125710 0.025475 0.089716",
        "0.123229 0.025095 0.087358",
    ]
    table = search(r"<tbody>(.+?)</tbody>", markup)[1]
    assert findall(r"<td>([0-9.]+)</td>", table) == " ".join(expected).split()
    assert _bar_widths(markup) == pytest.approx(
        [1000 * float(row.split()[-1]) for row in expected]
        + [100 * n / 32_000_204 for n in (20_480_130, 5_120_033, 6_400_041)]
    )
    for value in ("20,480,130", "5,120,033", "6,400,041", "32,000,204"):
        assert value in markup
    assert "Chronological validation selected Combined α = 0.05" in markup
    assert "after final-test results were available" in markup


@pytest.mark.parametrize("status", presentation.SCENARIOS)
def test_scenario_preview_does_not_mutate_live_result(simulated_engine, status):
    app = _submit(_app(), "42")
    outcome = app.session_state.outcome
    app.button(key="explain_featured").click().run()
    selected = outcome.recommendations[2].movie_id
    app.selectbox(key="method_movie").select(selected).run()
    app.button(key="nav_scenarios").click().run()
    app.button(key=f"scenario_{status}").click().run()
    markup = _markup(app)
    assert "Illustrative preview" in markup
    assert presentation.FEEDBACK[status][2] in markup
    assert not app.text_input
    assert 'role="progressbar"' not in markup
    assert app.session_state.scenario == status
    app.button(key="all_scenarios").click().run()
    assert app.session_state.scenario is None
    app.button(key=f"scenario_{status}").click().run()
    app.button(key="preview_discover").click().run()
    assert app.text_input[0].value == "42"
    app.button(key="nav_recommendations").click().run()
    assert app.session_state.outcome is outcome
    assert app.session_state.selected_movie_id == selected
    assert simulated_engine.calls == [42]


@pytest.mark.parametrize("request_input", ["", "abc"])
def test_scenario_return_preserves_current_request_input(simulated_engine, request_input):
    app = _app()
    if request_input:
        _submit(app, request_input)
    else:
        _submit(app, "43")
        app.button(key="new_user").click().run()
    assert app.text_input[0].value == request_input
    outcome = app.session_state.outcome

    app.button(key="nav_scenarios").click().run()
    app.button(key="scenario_ready").click().run()
    app.button(key="preview_discover").click().run()

    assert app.text_input[0].value == request_input
    assert app.session_state.outcome is outcome
    assert simulated_engine.calls == ([] if request_input else [43])


def _url(app: AppTest) -> str | None:
    return app.query_params.get("view")


def test_simulated_back_and_forward_buttons_walk_through_views(simulated_engine):
    app = _app()
    assert app.session_state.view == "discover"
    assert _url(app) is None

    _submit(app, "42")
    assert app.session_state.view == "recommendations"
    assert _url(app) == "recommendations"
    app.button(key="nav_method").click().run()
    assert app.session_state.view == "method"
    assert _url(app) == "method"
    report = _markup(app)

    # Back button: the browser restores the earlier address and Streamlit reruns the script.
    app.query_params["view"] = "recommendations"
    app.run()
    assert app.session_state.view == "recommendations"
    assert 'class="cp-film ' in _markup(app)
    assert _url(app) == "recommendations"

    del app.query_params["view"]
    app.run()
    assert app.session_state.view == "discover"
    assert app.session_state.outcome is not None
    assert _url(app) is None

    # Forward button returns to the Method view with the same result.
    app.query_params["view"] = "method"
    app.run()
    assert app.session_state.view == "method"
    assert _markup(app) == report
    assert simulated_engine.calls == [42]
    assert len(simulated_engine.opens) == 1


def test_history_ignores_unknown_views_and_bookmarked_urls(simulated_engine):
    app = AppTest.from_file(str(APP), default_timeout=15)
    app.query_params["view"] = "method"
    app.run()
    assert not app.exception
    assert app.session_state.view == "discover"
    assert _url(app) is None

    app.button(key="nav_research").click().run()
    assert _url(app) == "research"
    app.query_params["view"] = "no-such-view"
    app.run()
    assert not app.exception
    assert app.session_state.view == "discover"


def _featured_id(app: AppTest) -> int:
    """Return the film shown large on the left of the Recommendations view."""
    markup = _markup(app)
    return int(search(r'<article class="cp-film cp-featured"\s+data-movie-id="(\d+)"', markup)[1])


def _listed_ids(app: AppTest) -> list[int]:
    markup = _markup(app)
    queue = markup[markup.index('class="cp-remaining-ranks"') :]
    return [int(found) for found in findall(r'data-movie-id="(\d+)"', queue)]


def test_simulated_clicking_a_listed_film_moves_it_into_the_large_panel(simulated_engine):
    app = _submit(_app(), "42")
    assert _featured_id(app) == 4201
    assert _listed_ids(app) == [4202, 4203, 4204, 4205]

    # Slot 2 is the second film in the list, which is rank 3 while rank 1 is featured.
    app.button(key="select_slot_2").click().run()
    assert app.session_state.view == "recommendations"
    assert _featured_id(app) == 4203
    assert _listed_ids(app) == [4201, 4202, 4204, 4205]
    assert "03 / Selected match" in _markup(app)

    # Picking the top film again restores the original layout.
    app.button(key="select_slot_1").click().run()
    assert _featured_id(app) == 4201
    assert _listed_ids(app) == [4202, 4203, 4204, 4205]
    assert "01 / Highest-ranked match" in _markup(app)


@pytest.mark.parametrize("slot", [1, 2, 3, 4])
def test_simulated_why_this_film_explains_the_selected_film(simulated_engine, slot):
    app = _submit(_app(), "42")
    listed = _listed_ids(app)[slot - 1]
    app.button(key=f"select_slot_{slot}").click().run()
    assert _featured_id(app) == listed
    app.button(key="explain_featured").click().run()
    assert app.session_state.view == "method"
    assert app.session_state.selected_movie_id == listed
    _check_method(app, 42, _movie(42, listed - 4200))


def test_simulated_featured_choice_survives_navigation_and_resets_for_new_requests(
    simulated_engine,
):
    app = _submit(_app(), "42")
    app.button(key="select_slot_3").click().run()
    assert _featured_id(app) == 4204
    app.button(key="nav_research").click().run()
    app.button(key="nav_recommendations").click().run()
    assert _featured_id(app) == 4204

    app.button(key="new_user").click().run()
    assert app.session_state.featured_movie_id is None
    _submit(app, "7")
    app = app.run()
    assert _featured_id(app) == 701


def test_simulated_film_chosen_in_method_is_featured_after_going_back(simulated_engine):
    app = _submit(_app(), "42")
    app.button(key="select_slot_1").click().run()
    assert _featured_id(app) == 4202
    app.button(key="explain_featured").click().run()
    assert app.session_state.view == "method"

    # Choosing another film in the Method view changes what Recommendations features.
    app.selectbox(key="method_movie").select(4205).run()
    assert app.session_state.view == "method"
    assert app.session_state.selected_movie_id == 4205
    assert app.session_state.featured_movie_id == 4205

    app.button(key="method_back").click().run()
    assert app.session_state.view == "recommendations"
    assert _featured_id(app) == 4205
    assert "05 / Selected match" in _markup(app)


def test_simulated_browser_back_after_method_choice_shows_the_chosen_film(simulated_engine):
    app = _submit(_app(), "42")
    app.button(key="select_slot_1").click().run()
    app.button(key="explain_featured").click().run()
    app.selectbox(key="method_movie").select(4205).run()

    # The browser's Back button rewrites the address to the earlier Recommendations entry.
    app.query_params["view"] = "recommendations"
    app.run()
    assert app.session_state.view == "recommendations"
    assert _featured_id(app) == 4205

    # The Forward button returns to Method, still explaining the same film.
    app.query_params["view"] = "method"
    app.run()
    assert app.session_state.view == "method"
    assert app.session_state.selected_movie_id == 4205


def test_simulated_short_result_has_buttons_only_for_listed_films(simulated_engine):
    app = _submit(_app(), "3")
    keys = {button.key for button in app.button}
    assert {"explain_featured", "select_slot_1", "select_slot_2"} <= keys
    assert not {"select_slot_3", "select_slot_4"} & keys


@pytest.mark.parametrize("user_id", ["42", "3"])
def test_history_stale_feedback_shows_current_result_without_pushing_history(
    simulated_engine, user_id
):
    app = _submit(_app(), "abc")
    assert app.session_state.view == "feedback"
    assert _url(app) == "feedback"
    _submit(app, user_id)
    assert app.session_state.view == "recommendations"
    assert _url(app) == "recommendations"
    result = app.session_state.outcome

    # An old error URL must not render an error for a newer successful request.
    app.query_params["view"] = "feedback"
    app.run()
    assert app.session_state.view == "recommendations"
    assert app.session_state.outcome is result
    assert f"Historical User {user_id}" in _markup(app)
    assert "Invalid user ID" not in _markup(app)
    # Do not push a new recommendations URL: Back could otherwise loop forever.
    assert _url(app) == "feedback"
    app.run()
    assert _url(app) == "feedback"
    assert app.session_state.view == "recommendations"

    app.query_params.pop("view")
    app.run()
    assert app.session_state.view == "discover"
    assert not app.exception
    app.query_params["view"] = "feedback"
    app.run()
    assert app.session_state.view == "recommendations"
    assert not app.exception
    app.query_params["view"] = "recommendations"
    app.run()
    assert app.session_state.outcome is result
    assert _url(app) == "recommendations"
    assert simulated_engine.calls == [int(user_id)]


def test_history_stale_feedback_after_reset_shows_discover(simulated_engine):
    app = _submit(_app(), "abc")
    app.button(key="feedback_new_user").click().run()
    assert app.session_state.outcome is None
    assert app.session_state.view == "discover"
    app.query_params["view"] = "feedback"
    app.run()
    assert app.session_state.view == "discover"
    assert app.text_input[0].value == ""
    assert _url(app) == "feedback"
    assert not app.exception

    # Navigation from the fallback screen should still update the address normally.
    app.button(key="nav_research").click().run()
    assert _url(app) == "research"
    app.query_params["view"] = "feedback"
    app.run()
    assert app.session_state.view == "discover"
    _submit(app, "42")
    assert _url(app) == "recommendations"
    assert "Historical User 42" in _markup(app)


def test_history_feedback_uses_latest_failure_not_stale_error(simulated_engine):
    app = _submit(_app(), "abc")
    _submit(app, "99")
    assert "No usable tag features" in _markup(app)
    app.button(key="nav_research").click().run()
    app.query_params["view"] = "feedback"
    app.run()
    assert app.session_state.view == "feedback"
    assert "No usable tag features" in _markup(app)
    assert "Invalid user ID" not in _markup(app)
    _submit(app, "42")
    assert "Historical User 42" in _markup(app)
    assert simulated_engine.calls == [99, 42]


def test_featured_choice_is_also_the_film_shown_by_method_navigation(simulated_engine):
    app = _submit(_app(), "42")
    app.button(key="select_slot_2").click().run()
    app.button(key="nav_method").click().run()
    _check_method(app, 42, _movie(42, 3))
    app.button(key="method_back").click().run()
    assert _featured_id(app) == 4203
    assert simulated_engine.calls == [42]
