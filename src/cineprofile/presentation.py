"""Streamlit presentation for Discover, live recommendations and request feedback."""

from collections.abc import Callable
from html import escape
from math import isfinite
from pathlib import Path

import numpy as np
import streamlit as st

from cineprofile.dataset import SOURCE_COUNTS
from cineprofile.recommender import Recommendation, RecommendationResult

STATIC_DIR = Path(__file__).resolve().parents[2] / "static" / "cineprofile"
STATIC_URL = "app/static/cineprofile"
DESTINATIONS = ("discover", "recommendations", "method", "research", "scenarios")
# A float64 unit user profile is scored against L2-normalized float32 feature rows.
# One float32 ULP at 1 covers the stored rows' rounding error in the dot product.
_COSINE_ROUNDING_TOLERANCE = float(np.finfo(np.float32).eps)


def _decorative_image(filename: str, css_class: str) -> str:
    if not (STATIC_DIR / filename).is_file():
        return ""
    return f'<img class="{css_class}" src="{STATIC_URL}/{filename}" alt="">'


def _navigation_buttons(
    view: str, navigate: Callable[[str], None], *, busy: bool, prefix: str = ""
) -> None:
    for destination in DESTINATIONS:
        current = view == destination or (view == "feedback" and destination == "discover")
        st.button(
            destination.title(),
            key=f"{prefix}nav_{destination}",
            type="primary" if current else "tertiary",
            disabled=busy or view == destination,
            on_click=navigate,
            args=(destination,),
        )


def header(view: str, navigate: Callable[[str], None], *, busy: bool) -> None:
    st.html(STATIC_DIR / "immersive.css")
    orbit = _decorative_image("aperture-orbit.svg", "cp-brand-orbit")
    accent = _decorative_image("aperture-accent.svg", "cp-brand-accent")
    symbol = f'<span class="cp-brand-symbol" aria-hidden="true">{orbit}{accent}</span>'
    with st.container(key="cineprofile_header", gap=None):
        st.html(
            f"""
          <div class="cp-brand">
            {symbol if orbit and accent else ""}
            <div>
              <p class="cp-wordmark">CineProfile.</p>
              <p class="cp-brand-descriptor">Cinematic Intelligence</p>
            </div>
          </div>
          """
        )
        with st.container(key="cineprofile_nav", horizontal=True, gap=None):
            _navigation_buttons(view, navigate, busy=busy)
        with (
            st.container(key="mobile_navigation", gap=None),
            st.popover(
                "Menu",
                type="tertiary",
                icon=":material/menu:",
                key=f"mobile_menu_{view}",
                disabled=busy,
            ),
        ):
            _navigation_buttons(view, navigate, busy=busy, prefix="mobile_")
        st.html('<p class="cp-dataset-name">MovieLens 32M</p>')


def _request_form(submit: Callable[[], None], *, busy: bool = False) -> None:
    with st.form("recommendation_request", border=False):
        with st.container(key="discover_controls", horizontal=True, gap=None):
            st.text_input(
                "MovieLens user ID · demo",
                placeholder="e.g. 42",
                autocomplete="off",
                key="movielens_user_id",
                disabled=busy,
            )
            st.form_submit_button(
                "Finding similar movies…" if busy else "Generate recommendations",
                key="submit_recommendations",
                type="primary",
                width="stretch",
                disabled=busy,
                on_click=submit,
            )


def discover(submit: Callable[[], None], navigate: Callable[[str], None]) -> None:
    with st.container(key="discover_hero", gap=None):
        st.html(
            """
            <div class="cp-intro">
              <p class="cp-kicker">Personalized cinema</p>
              <h1 id="discover">Cinema.<br>Curated by you.</h1>
              <p class="cp-description cp-description-wide">
                Discover unseen films that share the features of movies you rated highly.
                A content-based recommendation engine built on MovieLens 32M.
              </p>
              <p class="cp-description cp-description-compact">
                Discover unseen films through your historical MovieLens preferences.
              </p>
            </div>
            """
        )
        artwork = _decorative_image("film-reel.png", "cp-reel-image")
        st.html(f'<div class="cp-artwork">{artwork}</div>')
        with st.container(key="discover_request", gap=None):
            _request_form(submit)
            st.html(
                """
                <div class="cp-request-notes">
                  <p class="cp-cutoff">Historical training through October 3, 2018 (UTC).</p>
                  <p class="cp-method-compact">TF-IDF · Tag-only · Cosine similarity</p>
                </div>
                """
            )
            st.button(
                "Explore demo scenarios",
                key="explore_scenarios",
                on_click=navigate,
                args=("scenarios",),
            )


def discover_statistics() -> None:
    cards = (
        ("Film catalog", "movies", "Movies in the complete dataset"),
        ("Audience", "users", "Users with ratings"),
        ("Interactions", "ratings", "Movie ratings"),
    )
    metrics = "".join(
        f"""
        <div class="cp-metric">
          <dt>{label}</dt>
          <dd class="cp-metric-value">{SOURCE_COUNTS[key]:,}</dd>
          <dd class="cp-metric-caption">{caption}</dd>
        </div>
        """
        for label, key, caption in cards
    )
    st.html(
        f"""
        <section class="cp-statistics" id="dataset-statistics"
                 aria-label="Complete MovieLens 32M dataset statistics">
          <dl class="cp-metrics">{metrics}</dl>
        </section>
        <div class="cp-footer">
          <p class="cp-method-wide">TF-IDF tags / Rating-weighted profile / Cosine similarity</p>
        </div>
        """
    )


def footer() -> None:
    st.html(
        """
        <footer class="cp-shared-footer">
          <p>CineProfile · Immersive edition</p>
          <p>Dataset source · GroupLens MovieLens 32M</p>
        </footer>
        """
    )


def section_heading(label: str, title: str, description: str) -> None:
    st.html(
        f"""
        <div class="cp-insight-heading">
          <p class="cp-kicker">{escape(label, quote=True)}</p>
          <h1>{escape(title, quote=True)}</h1>
          <p>{escape(description, quote=True)}</p>
        </div>
        """
    )


def display_cosine_score(score: float) -> float | None:
    """Bound valid cosine scores for display and reject invalid scores."""
    if not isfinite(score) or not 0 <= score <= 1 + _COSINE_ROUNDING_TOLERANCE:
        return None
    return min(1.0, max(0.0, score))


def _movie_card(movie: Recommendation, *, featured: bool = False) -> str:
    title = escape(movie.title or "Title unavailable", quote=True)
    genres = escape(" · ".join(movie.genres) or "Genres unavailable", quote=True)
    score = display_cosine_score(movie.score)
    score_text = f"{score:.6f}" if score is not None else "Unavailable"
    tags = (
        " · ".join(
            f'<span class="cp-tag">{escape(feature.name, quote=True)} '
            f"<b>{feature.contribution:+.4f}</b></span>"
            for feature in movie.shared_features
        )
        or "No shared tag features"
    )

    editorial = meter = credit = ""
    if featured:
        image = _decorative_image("featured-abstract.png", "cp-featured-image")
        editorial = f"""
          <div class="cp-feature-label">
            <p>{movie.rank:02d} / {"Highest-ranked match" if movie.rank == 1 else "Selected match"}</p>
            <p>MovieLens ID {movie.movie_id:d}</p>
          </div>
          <div class="cp-featured-art">{image}</div>
        """
        if image:
            credit = (
                '<p class="cp-art-credit">Abstract artwork · separate from the film’s poster</p>'
            )
        if score is not None:
            meter = (
                '<meter class="cp-score-meter" min="0" max="1" '
                f'value="{score:.12f}" aria-label="Cosine similarity on a 0 to 1 scale"></meter>'
            )

    return f"""
      <article class="cp-film {"cp-featured" if featured else "cp-compact-film"}"
               data-movie-id="{movie.movie_id:d}" aria-labelledby="cp-film-{movie.rank:d}">
        {editorial}
        <span class="cp-rank-badge" aria-label="Rank {movie.rank:d}">{movie.rank:02d}</span>
        <div class="cp-film-info">
          <h2 id="cp-film-{movie.rank:d}"><span class="cp-inline-rank">{movie.rank:02d} · </span>{title}</h2>
          <p class="cp-film-meta"><span class="cp-inline-id">ID {movie.movie_id:d} · </span>{genres}</p>
        </div>
        <p class="cp-film-score"><span class="cp-score-label">Cosine similarity</span>
          <strong>{score_text}</strong><span class="cp-score-suffix"> cosine similarity</span>
        </p>
        {meter}
        <div class="cp-film-tags">
          <p class="cp-tags-label">Top shared tag contributions</p>
          <p class="cp-tag-values">{tags}</p>
        </div>
        {credit}
      </article>
    """


def recommendations(
    result: RecommendationResult,
    new_user: Callable[[], None],
    explain: Callable[[int], None],
    feature: Callable[[int], None],
    featured_id: int | None = None,
) -> None:
    count = len(result.recommendations)
    headline = (
        "No eligible films"
        if not count
        else f"{('One', 'Two', 'Three', 'Four', 'Five')[count - 1]} "
        f"{'film' if count == 1 else 'films'} for your taste."
    )
    cards = ""
    if count:
        # The film shown large on the left: the one the user picked, else the top-ranked one.
        featured = next(
            (movie for movie in result.recommendations if movie.movie_id == featured_id),
            result.recommendations[0],
        )
        remaining = [movie for movie in result.recommendations if movie is not featured]
        ranks = "".join(_movie_card(movie) for movie in remaining)
        queue = f'<div class="cp-remaining-ranks">{ranks}</div>' if ranks else ""
        cards = f"""
          <div class="cp-ranked-films">
            {_movie_card(featured, featured=True)}
            {queue}
          </div>
        """
    notice = ""
    if count < 5:
        message = (
            f"Showing all {count} eligible unseen {'film' if count == 1 else 'films'}."
            if count
            else "Your historical profile has no eligible unseen films in this snapshot."
        )
        notice = f'<p class="cp-short-list" role="status">{message}</p>'
    with st.container(key="recommendation_panel", gap=None):
        st.html(
            f"""
            <section class="cp-results" aria-labelledby="cp-results-title">
              <div class="cp-results-heading">
                <p class="cp-kicker">Personalized recommendations</p>
                <h1 id="cp-results-title">{headline}</h1>
                <p class="cp-results-byline">Historical User {result.user_id:d} · Tag-only TF-IDF
                  · Ranked by cosine similarity<span class="cp-exclusion-copy">
                  · Previously rated and tagged films excluded</span></p>
              </div>
              {notice}
              {cards}
              <div class="cp-result-summary">
                <section class="cp-profile" aria-label="Historical user profile">
                  <p class="cp-kicker">User {result.user_id:d} / Historical profile</p>
                  <div class="cp-profile-counts">
                    <span><strong>{result.positive_rating_count:,}</strong> ratings ≥ 4.0</span>
                    <span><strong>{result.usable_positive_movie_count:,}</strong> usable tag vectors</span>
                  </div>
                </section>
                <aside class="cp-score-guide">
                  <p class="cp-kicker">Read the scores</p>
                  <p>Cosine similarity measures vector alignment on a 0–1 scale.
                    It carries no probability of liking a movie.</p>
                </aside>
              </div>
            </section>
            """
        )
        if count:
            st.button(
                "Why this film?",
                key="explain_featured",
                on_click=explain,
                args=(featured.movie_id,),
                width="stretch",
            )
            # One button per film in the list; the stylesheet lays it transparently over its
            # card, so a click anywhere on the card moves that film into the large panel.
            for slot, movie in enumerate(remaining, start=1):
                st.button(
                    f"Show film {movie.rank:02d}",
                    key=f"select_slot_{slot:d}",
                    on_click=feature,
                    args=(movie.movie_id,),
                    width="stretch",
                )
        st.button("New user", key="new_user", on_click=new_user, width="stretch")


FEEDBACK = {
    "ready": (
        "violet",
        "Ready",
        "Ready for discovery",
        "Enter a MovieLens user ID in Discover to generate recommendations.",
    ),
    "blank": ("violet", "User ID required", "Enter a MovieLens user ID", "Try 42."),
    "invalid_user_id": (
        "rose",
        "Invalid input",
        "Invalid user ID",
        "Enter a positive whole-number MovieLens user ID, such as 42.",
    ),
    "unknown_historical_user": (
        "amber",
        "Unknown user",
        "No historical user found",
        "MovieLens user {user_id} has no history in this training snapshot. Try 42.",
    ),
    "no_positive_ratings": (
        "amber",
        "No positive ratings",
        "Not enough historical ratings",
        "This user has no historical ratings of 4.0 or higher to build a profile.",
    ),
    "no_usable_positive_features": (
        "amber",
        "No usable features",
        "No usable tag features",
        "This user's positively rated movies have no usable tag features to build a profile.",
    ),
    "missing_data": (
        "rose",
        "Setup required",
        "Training data unavailable",
        "The final training artifacts are missing, unreadable, or invalid. "
        "Follow the README setup commands to prepare the processed data and final features.",
    ),
    "resource_limit": (
        "rose",
        "Resource limit",
        "Resource limit reached",
        "The app reached a memory, temporary storage, or disk space limit. "
        "Close other apps and check that at least 10 GiB of disk space is free, then try again.",
    ),
    "request_failed": (
        "rose",
        "Request interrupted",
        "Recommendations could not be completed",
        "Try again. If the problem continues, check the local app log for details.",
    ),
    "insufficient_candidates": (
        "amber",
        "Insufficient candidates",
        "Fewer than five eligible movies",
        "Live recommendations show only the eligible films returned for the user.",
    ),
    "loading": (
        "cyan",
        "Processing",
        "Finding similar movies…",
        "Building the historical tag profile and ranking eligible unseen films.",
    ),
}

SCENARIOS = (
    "invalid_user_id",
    "unknown_historical_user",
    "no_positive_ratings",
    "no_usable_positive_features",
    "insufficient_candidates",
    "missing_data",
    "resource_limit",
    "loading",
    "ready",
)


def _feedback_notice(status: str, message: str, *, processing: bool = False) -> None:
    tone, label, title, _ = FEEDBACK[status]
    indicator = (
        '<div class="cp-loading-indicator" role="progressbar" '
        'aria-label="Finding similar movies"></div>'
        if processing
        else ""
    )
    role = "alert" if tone == "rose" else "status"
    st.html(
        f"""
        <div class="cp-feedback cp-feedback-{tone}" role="{role}">
          <p class="cp-kicker">{label}</p>
          <h2>{title}</h2>
          <p>{escape(message, quote=True)}</p>
          {indicator}
        </div>
        """
    )


def feedback(
    status: str,
    user_id: int | None,
    submit: Callable[[], None],
    new_user: Callable[[], None],
) -> None:
    message = FEEDBACK[status][3]
    busy = status == "loading"
    with st.container(key="request_feedback", gap=None):
        st.html(
            """
            <div class="cp-feedback-heading">
              <p class="cp-kicker">Historical Tag-only model</p>
              <h1>Recommendations</h1>
              <p>MovieLens 32M · Training through October 3, 2018 (UTC)</p>
            </div>
            """
        )
        if status != "ready":
            with st.container(key="feedback_form", gap=None):
                _request_form(submit, busy=busy)
        with st.container(key="feedback_banner", gap=None):
            _feedback_notice(status, message.format(user_id=user_id), processing=busy)
            if not busy:
                st.button(
                    "Go to Discover" if status == "ready" else "New user",
                    key="feedback_new_user",
                    on_click=new_user,
                )


def scenarios(
    selected: str | None, preview: Callable[[str], None], navigate: Callable[[str], None]
) -> None:
    with st.container(key="scenario_view", gap=None):
        if selected is None:
            section_heading(
                "Application states",
                "Every outcome, considered.",
                "Explore nine illustrative previews of the recommendation interface.",
            )
            with st.container(key="scenario_grid", gap=None):
                for status in SCENARIOS:
                    _, label, title, _ = FEEDBACK[status]
                    with st.container(key=f"scenario_card_{status}", gap=None):
                        st.html(f'<p class="cp-kicker">{label}</p>')
                        st.button(
                            title,
                            key=f"scenario_{status}",
                            type="tertiary",
                            width="stretch",
                            on_click=preview,
                            args=(status,),
                        )
                st.button(
                    "Return to Discover",
                    key="gallery_discover",
                    on_click=navigate,
                    args=("discover",),
                )
            return

        section_heading(
            "Illustrative preview",
            "Discover with confidence.",
            "This fixed interface example leaves the live request and recommendations intact.",
        )
        message = FEEDBACK[selected][3]
        if selected == "unknown_historical_user":
            message = "This scenario shows the message for an ID with no historical activity."
        elif selected == "loading":
            message = (
                "A live request shows an indeterminate indicator while eligible films are ranked."
            )
        with st.container(key="feedback_banner", gap=None):
            _feedback_notice(selected, message)
            with st.container(key="preview_actions", horizontal=True):
                st.button(
                    "All scenarios", key="all_scenarios", on_click=navigate, args=("scenarios",)
                )
                st.button(
                    "Return to Discover",
                    key="preview_discover",
                    on_click=navigate,
                    args=("discover",),
                )
