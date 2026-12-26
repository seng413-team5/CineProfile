"""Local Streamlit interface for the historical Tag-only recommender."""

from _thread import LockType
from dataclasses import dataclass, field
from errno import EDQUOT, ENOMEM, ENOSPC
from logging import getLogger
from threading import Lock
from typing import TypeGuard

import streamlit as st

from cineprofile.dataset import DatasetError, ResourceError
from cineprofile.insights import method, research
from cineprofile.presentation import (
    DESTINATIONS,
    discover,
    discover_statistics,
    feedback,
    footer,
    header,
    recommendations,
    scenarios,
)
from cineprofile.recommender import (
    RecommendationResult,
    RecommendationStatus,
    Recommender,
    parse_user_id,
)

LOGGER = getLogger(__name__)

# Views that may be opened through the browser history (the address bar's ?view=...).
HISTORY_VIEWS = (*DESTINATIONS, "feedback")
DEFAULT_VIEW = "discover"


@dataclass(frozen=True)
class RequestFailure:
    status: str
    user_id: int | None = None


@dataclass
class PendingRequest:
    user_id: int
    outcome: RecommendationResult | RequestFailure | None = None
    lock: LockType = field(default_factory=Lock, repr=False)


def _navigate(view: str) -> None:
    if st.session_state.pending is None:
        st.session_state.scenario = None
        st.session_state.view = view


def _preview(status: str) -> None:
    if st.session_state.pending is None:
        st.session_state.scenario = status


def _explain(movie_id: int) -> None:
    state = st.session_state
    if state.pending is None and _has_results(state.outcome):
        if any(movie.movie_id == movie_id for movie in state.outcome.recommendations):
            state.selected_movie_id = movie_id
            # Going back to Recommendations then shows the film that was just explained.
            state.featured_movie_id = movie_id
            _navigate("method")


def _feature(movie_id: int) -> None:
    state = st.session_state
    if state.pending is None and _has_results(state.outcome):
        if any(movie.movie_id == movie_id for movie in state.outcome.recommendations):
            state.featured_movie_id = movie_id
            state.selected_movie_id = movie_id


def _select_movie() -> None:
    _explain(st.session_state.method_movie)


def _new_user() -> None:
    if st.session_state.pending is None:
        st.session_state.outcome = None
        st.session_state.selected_movie_id = None
        st.session_state.featured_movie_id = None
        st.session_state.scenario = None
        st.session_state.movielens_user_id = ""
        st.session_state.view = "discover"


def _submit() -> None:
    state = st.session_state
    if state.pending is not None or state.view not in ("discover", "feedback"):
        return
    state.outcome = None
    state.selected_movie_id = None
    state.featured_movie_id = None
    state.scenario = None
    raw_user_id = state.movielens_user_id
    user_id = parse_user_id(raw_user_id)
    if user_id is None:
        state.outcome = RequestFailure("invalid_user_id" if raw_user_id.strip() else "blank")
        state.view = "feedback"
        return
    state.pending = PendingRequest(user_id)
    state.view = "recommendations"


def _generate(user_id: int) -> RecommendationResult | RequestFailure:
    try:
        with Recommender.open(snapshot="final", model="tag", weighting="rating") as engine:
            return engine.recommend(user_id)
    except (ResourceError, MemoryError):
        return RequestFailure("resource_limit", user_id)
    except OSError as error:
        status = "resource_limit" if error.errno in (EDQUOT, ENOMEM, ENOSPC) else "missing_data"
        return RequestFailure(status, user_id)
    except DatasetError:
        return RequestFailure("missing_data", user_id)
    except Exception:
        LOGGER.exception("Unexpected failure during a CineProfile recommendation request.")
        return RequestFailure("request_failed", user_id)


def _has_results(
    outcome: RecommendationResult | RequestFailure | None,
) -> TypeGuard[RecommendationResult]:
    return isinstance(outcome, RecommendationResult) and outcome.status in (
        RecommendationStatus.OK,
        RecommendationStatus.INSUFFICIENT_CANDIDATES,
    )


def _finish_request(pending: PendingRequest) -> None:
    # An overlapping Streamlit rerun waits for the same request instead of reopening DuckDB.
    with pending.lock:
        if pending.outcome is None:
            pending.outcome = _generate(pending.user_id)
        outcome = pending.outcome
    if st.session_state.pending is not pending:
        st.rerun()
    st.session_state.outcome = outcome
    st.session_state.view = "recommendations" if _has_results(outcome) else "feedback"
    st.session_state.pending = None
    st.rerun()


def _url_view() -> str:
    raw = st.query_params.get("view", DEFAULT_VIEW)
    return raw if raw in HISTORY_VIEWS else DEFAULT_VIEW


def _sync_view_with_history() -> None:
    """Synchronize navigation without reviving stale request outcomes.

    Writing the query parameter makes Streamlit add a browser-history entry, and the browser's
    Back/Forward buttons rerun the script with the earlier URL, which is adopted here.
    An old feedback entry can refer to a request that has since been replaced or cleared.
    Show the current result (or Discover) in that entry without pushing a new history entry;
    otherwise pressing Back again could send the user straight back to the stale entry.
    """
    state = st.session_state
    url_view = _url_view()
    if "history_view" not in state or "history_screen" not in state:
        # First run of a session: always start on Discover, even from a bookmarked URL.
        state.history_view = url_view
        state.history_screen = url_view
    elif url_view != state.history_view:
        # The URL changed without a click: the Back or Forward button was used.
        state.history_view = url_view
        state.history_screen = url_view
        if state.pending is None:
            state.scenario = None
            if url_view == "feedback":
                if _has_results(state.outcome):
                    state.history_screen = "recommendations"
                elif state.outcome is None:
                    state.history_screen = DEFAULT_VIEW
            state.view = state.history_screen
    # Compare with the displayed screen, not the original URL, so that reruns of
    # a stale feedback entry do not create a new history entry. Explicit navigation
    # still updates the address bar normally.
    if state.view != state.history_screen:
        state.history_view = state.view
        state.history_screen = state.view
        if state.view == DEFAULT_VIEW:
            st.query_params.clear()
        else:
            st.query_params["view"] = state.view


def main() -> None:
    st.set_page_config(page_title="CineProfile — Personalized Movie Recommendations", layout="wide")
    state = st.session_state
    state.setdefault("view", "discover")
    state.setdefault("outcome", None)
    state.setdefault("pending", None)
    state.setdefault("selected_movie_id", None)
    state.setdefault("featured_movie_id", None)
    state.setdefault("scenario", None)
    # Reassign the widget key so Streamlit retains it when the request form is absent.
    state.movielens_user_id = state.get("movielens_user_id", "42")
    _sync_view_with_history()
    view, outcome, pending = state.view, state.outcome, state.pending

    with st.container(key="cineprofile", gap=None):
        header(view, _navigate, busy=pending is not None)
        with st.container(key="cineprofile_view", gap=None):
            if pending is not None:
                feedback("loading", pending.user_id, _submit, _new_user)
                _finish_request(pending)
            elif view == "discover":
                discover(_submit, _navigate)
                discover_statistics()
            elif view == "feedback" and outcome is not None:
                feedback(outcome.status, outcome.user_id, _submit, _new_user)
            elif view == "method":
                method(
                    outcome if _has_results(outcome) else None,
                    state.selected_movie_id,
                    _select_movie,
                    _navigate,
                    _new_user,
                )
            elif view == "research":
                research()
            elif view == "scenarios":
                scenarios(state.scenario, _preview, _navigate)
            elif _has_results(outcome):
                recommendations(outcome, _new_user, _explain, _feature, state.featured_movie_id)
            else:
                feedback("ready", None, _submit, _new_user)
            footer()


if __name__ == "__main__":
    main()
