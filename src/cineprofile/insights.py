"""Method and research presentation for the approved Tag-only recommender."""

from base64 import b64encode
from collections.abc import Callable
from html import escape
from math import acos, ceil, cos, degrees, isfinite, sin
from pathlib import Path

import streamlit as st

from cineprofile.presentation import display_cosine_score, section_heading
from cineprofile.recommender import Recommendation, RecommendationResult

APPROVED_OFFLINE_RESULTS = {
    "Popularity": (0.105030, 0.018956, 0.074081),
    "Genre-only": (0.007258, 0.000927, 0.003593),
    "Tag-only": (0.125710, 0.025475, 0.089716),
    "Combined α 0.05": (0.123229, 0.025095, 0.087358),
}
PARTITION_COUNTS = (
    ("Inner training", 20_480_130),
    ("Validation", 5_120_033),
    ("Final test", 6_400_041),
)
METRICS = (
    ("Precision@5", "Mean fraction of five recommendations that are relevant"),
    ("Recall@5", "Mean fraction of eligible relevant items retrieved"),
    ("MAP@5", "Mean average precision at five"),
)


def _metric_card(label: str, value: str, description: str) -> str:
    return f"""
      <div class="cp-metric">
        <dt>{label}</dt><dd class="cp-metric-value">{value}</dd>
        <dd class="cp-metric-caption">{description}</dd>
      </div>
    """


def _quantity_bar(value: float, maximum: float) -> str:
    # Callers supply finite, bounded values and a positive scale.
    width = 100 * value / maximum
    return f'<div class="cp-quantity-track" aria-hidden="true"><span style="width:{width:.12f}%"></span></div>'


def _vector_plane(score: float | None) -> str:
    """Render the angle for a normalized display score."""
    if score is None or score == 0:
        reason = (
            "A zero score can mean absent movie tag features or zero overlap. "
            "The result cannot distinguish those cases."
            if score == 0
            else "The supplied score is outside the displayable range for this model."
        )
        return f'<p class="cp-vector-unavailable">Angle unavailable. {reason}</p>'

    angle = acos(score)
    bearing = degrees(angle)
    x, y = 110, 245
    label_x = x + 85 * cos(angle / 2)
    label_y = min(y - 17, y - 85 * sin(angle / 2) - 5)
    if score == 1.0:
        profile_class = "cp-shared-vector"
        movie_direction = ""
        direction_labels = (
            '<text class="cp-shared-label" x="225" y="275" fill="#bba7ff">'
            "u and v · shared direction</text>"
        )
        angle_text = "θ = 0.0°"
    else:
        profile_class = "cp-user-vector"
        end_x, end_y = x + 192 * cos(angle), y - 192 * sin(angle)
        radius = 66
        arc_x, arc_y = x + radius * cos(angle), y - radius * sin(angle)
        movie_direction = f"""
          <path class="cp-angle-arc" d="M{x + radius} {y} A{radius} {radius} 0 0 0 {arc_x:.9f} {arc_y:.9f}"
                fill="none" stroke="#f4cd8d" stroke-width="2.5"/>
          <line class="cp-movie-vector" x1="{x}" y1="{y}" x2="{end_x:.9f}" y2="{end_y:.9f}"
                stroke="#7fe6f4" stroke-width="4.5" stroke-linecap="round" marker-end="url(#cp-arrow-movie)"/>
        """
        direction_labels = f"""
          <text x="307" y="275" fill="#bba7ff">u · user profile</text>
          <text x="{end_x + 13:.6f}" y="{end_y - 8:.6f}" fill="#7fe6f4">v · movie tags</text>
        """
        angle_text = f"θ ≈ {bearing:.1f}°"
    svg = f"""
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 570 318" role="img"
             aria-labelledby="cp-vector-title cp-vector-desc">
          <title id="cp-vector-title">Cosine-derived vector angle</title>
          <desc id="cp-vector-desc">The user profile and movie tag directions share an origin
            and form an angle of {bearing:.1f} degrees in the conceptual plane.</desc>
          <defs>
            <style>
              text {{ font: 600 15px Inter, system-ui, sans-serif; }}
              @media (max-width: 400px) {{ text {{ font-size: 21px; }} }}
            </style>
            <linearGradient id="cp-plane-fill" x1="0" y1="1" x2="1" y2="0">
              <stop offset="0%" stop-color="#121a2c"/>
              <stop offset="100%" stop-color="#22233d"/>
            </linearGradient>
            <pattern id="cp-grid" width="50" height="43" patternUnits="userSpaceOnUse">
              <path d="M50 0H0V43" fill="none" stroke="#34415f" stroke-width="1"/>
            </pattern>
            <marker id="cp-arrow-user" viewBox="0 0 14 14" refX="13" refY="7"
                    markerWidth="14" markerHeight="14" markerUnits="userSpaceOnUse" orient="auto">
              <path d="M0 0L14 7L0 14L3 7Z" fill="#bba7ff"/>
            </marker>
            <marker id="cp-arrow-movie" viewBox="0 0 14 14" refX="13" refY="7"
                    markerWidth="14" markerHeight="14" markerUnits="userSpaceOnUse" orient="auto">
              <path d="M0 0L14 7L0 14L3 7Z" fill="#7fe6f4"/>
            </marker>
          </defs>
          <rect x="1" y="1" width="568" height="316" rx="18"
                fill="url(#cp-plane-fill)" stroke="#435575"/>
          <rect x="15" y="16" width="540" height="286" rx="10" fill="url(#cp-grid)"/>
          <path d="M26 {y}H520M{x} 25V288" fill="none" stroke="#536580" stroke-width="1"/>
          <line class="{profile_class}" x1="{x}" y1="{y}" x2="467" y2="{y}"
                stroke="#bba7ff" stroke-width="5" stroke-linecap="round" marker-end="url(#cp-arrow-user)"/>
          {movie_direction}
          <circle cx="{x}" cy="{y}" r="16" fill="none" stroke="#536580"/>
          <circle cx="{x}" cy="{y}" r="7" fill="#f5f5fc"/>
          {direction_labels}
          <text class="cp-angle-label" x="{label_x:.6f}" y="{label_y:.6f}" fill="#f4cd8d">{angle_text}</text>
        </svg>
    """
    # Streamlit's safe HTML profile strips inline SVG. Render the generated vectors as an image.
    image = b64encode(svg.strip().encode("utf-8")).decode("ascii")
    return f"""
      <div class="cp-vector-stage">
        <img class="cp-vector-plane" src="data:image/svg+xml;base64,{image}"
             alt="Conceptual plane. The user profile and movie tag vectors form a {bearing:.1f}-degree angle.">
      </div>
    """


def _contributions(movie: Recommendation) -> str:
    contributions = tuple(
        item
        for item in movie.shared_features
        if isfinite(item.contribution) and 0 < item.contribution <= 1
    )
    if not contributions:
        return '<p class="cp-insight-note">No shared tag contributions are available.</p>'
    largest = max(item.contribution for item in contributions)
    maximum = max(0.03, ceil(largest * 100) / 100)
    rows = "".join(
        f"""
        <div class="cp-contribution">
          <p><span>{escape(item.name, quote=True)}</span><b>{item.contribution:+.4f}</b></p>
          {_quantity_bar(item.contribution, maximum)}
        </div>
        """
        for item in contributions
    )
    return (
        f'{rows}<p class="cp-insight-note">0–{maximum:.2f} contribution scale. '
        "The largest returned tag contributions represent only part of the complete cosine score.</p>"
    )


def method(
    result: RecommendationResult | None,
    selected_id: int | None,
    select_movie: Callable[[], None],
    navigate: Callable[[str], None],
    new_user: Callable[[], None],
) -> None:
    movies = {movie.movie_id: movie for movie in result.recommendations} if result else {}
    with st.container(key="method_view", gap=None):
        with st.container(key="method_heading", gap=None):
            section_heading(
                "Explainable recommendations",
                "The geometry of your taste.",
                "See how a rating-weighted TF-IDF profile aligns with a recommended film.",
            )
            if movies:
                movie = movies.get(selected_id) or next(iter(movies.values()))
                st.session_state.method_movie = movie.movie_id
                st.selectbox(
                    "Film to explain",
                    tuple(movies),
                    key="method_movie",
                    format_func=lambda movie_id: (
                        f"{movies[movie_id].rank:02d} · {movies[movie_id].title or 'Title unavailable'}"
                    ),
                    on_change=select_movie,
                )
        if not movies:
            message = (
                "The current result has no eligible film to explain."
                if result
                else "Generate recommendations in Discover to inspect a film’s score and tags."
            )
            with st.container(key="method_ready", gap=None):
                st.html(f'<p class="cp-insight-note">{message}</p>')
                st.button(
                    "Go to Discover", key="method_discover", on_click=navigate, args=("discover",)
                )
        else:
            score = display_cosine_score(movie.score)
            score_text = f"{score:.6f}" if score is not None else "Unavailable"
            score_label = "cos θ" if score else "Cosine similarity"
            contributions = (
                _contributions(movie)
                if score is not None
                else '<p class="cp-insight-note">Tag contributions are unavailable for this score.</p>'
            )
            with st.container(key="method_panels", gap=None):
                st.html(
                    f"""
                    <section class="cp-plane-panel cp-insight-panel" aria-label="Vector diagram">
                      <p class="cp-kicker">Vector alignment / Conceptual schematic</p>
                      {_vector_plane(score)}
                      <p class="cp-insight-note">This plane illustrates only the cosine-derived angle.
                        The original high-dimensional TF-IDF vectors stay in their feature space;
                        the diagram uses no dimensionality reduction or projection.</p>
                    </section>
                    """
                )
                with st.container(key="method_scorecard", gap=None):
                    st.html(
                        f"""
                        <section class="cp-method-score" data-movie-id="{movie.movie_id:d}"
                                 aria-label="Selected film score and contributing tags">
                          <p class="cp-kicker">User {result.user_id:d} · Rank {movie.rank:02d}
                            · MovieLens ID {movie.movie_id:d}</p>
                          <h2>{escape(movie.title or "Title unavailable", quote=True)}</h2>
                          <p class="cp-cosine-value"><strong>{score_text}</strong><span>{score_label}</span></p>
                          <p class="cp-cosine-equation">cos θ = (u · v) / (‖u‖ ‖v‖)</p>
                          <h3>Largest shared tag contributions</h3>
                          {contributions}
                        </section>
                        """
                    )
                    with st.container(key="method_actions", horizontal=True, gap="small"):
                        st.button(
                            "Back to recommendations",
                            key="method_back",
                            on_click=navigate,
                            args=("recommendations",),
                        )
                        st.button("New user", key="method_new_user", on_click=new_user)
        steps = "".join(
            (
                _metric_card(
                    "01 / Profile",
                    "Ratings ≥ 4",
                    "Usable TF-IDF tag vectors weighted by rating minus 3.0",
                ),
                _metric_card(
                    "02 / Compare",
                    "Cosine",
                    "Compare the normalized profile with eligible movie vectors",
                ),
                _metric_card(
                    "03 / Rank",
                    "Up to 5",
                    "Rank eligible unseen movies after excluding prior ratings and tags",
                ),
            )
        )
        st.html(
            f'<dl class="cp-metrics cp-insight-metrics" aria-label="Recommendation process">{steps}</dl>'
        )


def research() -> None:
    with st.container(key="research_view", gap=None):
        section_heading(
            "Experimental evaluation",
            "Evidence over intuition.",
            "Offline final test · 7,495 eligible users out of 38,272 held-out users.",
        )
        metric_cards = "".join(
            _metric_card(label, f"{value:.6f}", description)
            for (label, description), value in zip(
                METRICS, APPROVED_OFFLINE_RESULTS["Tag-only"], strict=True
            )
        )
        rows, chart = [], []
        for model, (precision, recall, map_at_five) in APPROVED_OFFLINE_RESULTS.items():
            highlight = ' class="cp-tag-only"' if model == "Tag-only" else ""
            rows.append(
                f'<tr{highlight}><th scope="row">{model}</th><td>{precision:.6f}</td>'
                f"<td>{recall:.6f}</td><td>{map_at_five:.6f}</td></tr>"
            )
            chart.append(
                f"<div{highlight}><p><span>{model}</span><span>{map_at_five:.6f}</span></p>"
                f"{_quantity_bar(map_at_five, 0.10)}</div>"
            )
        total = sum(count for _, count in PARTITION_COUNTS)
        segments = "".join(
            f'<span style="width:{count / total * 100:.12f}%"></span>'
            for _, count in PARTITION_COUNTS
        )
        legend = "".join(
            f"<span>{label} <b>{count:,}</b></span>" for label, count in PARTITION_COUNTS
        )
        st.html(
            f"""
            <dl class="cp-metrics cp-insight-metrics" aria-label="Tag-only final-test metrics">{metric_cards}</dl>
            <div class="cp-research-panels">
              <section class="cp-insight-panel">
                <h2 id="cp-comparison-title">Final-test model comparison</h2>
                <table class="cp-model-table" aria-labelledby="cp-comparison-title">
                  <thead><tr><th scope="col">Model</th><th scope="col">Precision@5</th>
                    <th scope="col">Recall@5</th><th scope="col">MAP@5</th></tr></thead>
                  <tbody>{"".join(rows)}</tbody>
                </table>
                <p class="cp-insight-note">The same eligible historical cohort and candidate pool
                  were used across models.</p>
              </section>
              <section class="cp-insight-panel cp-map-chart" aria-label="Mean average precision at five">
                <h2>MAP@5 · 0 to 0.10</h2>
                {"".join(chart)}
                <p class="cp-insight-note">Tag-only led on validation and the final test.</p>
              </section>
            </div>
            <section class="cp-insight-panel cp-timeline" aria-label="Chronological split">
              <div class="cp-timeline-title">
                <h2>Chronological split</h2><span>≈ 64% / 16% / 20%</span>
              </div>
              <div class="cp-split-track" aria-hidden="true">{segments}</div>
              <div class="cp-split-legend">{legend}</div>
              <p class="cp-insight-note">{total:,} ratings in total. Outer training includes inner
                training and validation. Inner cutoff: November 7, 2015, 23:45:03 UTC.
                Final training cutoff: October 3, 2018, 07:21:40 UTC.</p>
              <p class="cp-insight-note">Chronological validation selected Combined α = 0.05.
                The GUI adopted the validation-leading Tag-only model after final-test results were available.</p>
            </section>
            """
        )
        report = Path(__file__).resolve().parents[2] / "CineProfile_Report.pdf"
        st.download_button(
            "Download IEEE report",
            report.read_bytes(),
            file_name=report.name,
            mime="application/pdf",
            key="research_report",
            on_click="ignore",
        )
