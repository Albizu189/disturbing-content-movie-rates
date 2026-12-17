"""Descriptive tables and test-specific analysis frames."""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd


AUDIENCE_LABELS = {
    "all": "All MovieLens users",
    "experienced": "Experienced MovieLens users (top decile by activity)",
}


def genre_columns(columns: Iterable[str]) -> list[str]:
    return sorted(column for column in columns if column.startswith("genre_"))


def select_test_frame(
    movies: pd.DataFrame,
    exposure: str,
    audience: str,
    min_ratings: int,
) -> pd.DataFrame:
    """Select Clear Yes/Clear No films with a defined audience mean."""
    if audience not in AUDIENCE_LABELS:
        raise ValueError(f"Unknown audience: {audience}")
    if min_ratings < 1:
        raise ValueError("min_ratings must be positive.")
    status = f"{exposure}_status"
    count = f"n_ratings_{audience}"
    mean = f"mean_rating_{audience}"
    required = ["work_id", "title", "year", status, count, mean, *genre_columns(movies.columns)]
    frame = movies.loc[
        movies[status].isin(["clear_yes", "clear_no"])
        & movies[count].notna()
        & (movies[count] >= min_ratings)
        & movies[mean].notna(),
        required,
    ].copy()
    frame["exposure"] = (frame[status] == "clear_yes").astype(int)
    frame["rating"] = frame[mean].astype(float)
    frame["audience"] = audience
    frame["exposure_name"] = exposure
    return frame.reset_index(drop=True)


def warning_status_summary(movies: pd.DataFrame, exposures: Iterable[str]) -> pd.DataFrame:
    rows = []
    for exposure in exposures:
        counts = movies[f"{exposure}_status"].value_counts(dropna=False)
        total = int(len(movies))
        for status in ("clear_yes", "clear_no", "unclear", "no_votes", "missing"):
            n = int(counts.get(status, 0))
            rows.append(
                {
                    "exposure": exposure,
                    "status": status,
                    "n_movies": n,
                    "fraction_of_movies": n / total if total else np.nan,
                }
            )
    return pd.DataFrame(rows)


def rating_descriptives(
    movies: pd.DataFrame,
    exposures: Iterable[str],
    audiences: Iterable[str],
    min_ratings: int,
) -> pd.DataFrame:
    rows = []
    for exposure in exposures:
        for audience in audiences:
            frame = select_test_frame(movies, exposure, audience, min_ratings)
            count_col = f"n_ratings_{audience}"
            for status, group in frame.groupby(f"{exposure}_status", sort=True):
                values = group["rating"]
                rows.append(
                    {
                        "exposure": exposure,
                        "audience": audience,
                        "status": status,
                        "n_movies": int(len(group)),
                        "n_underlying_ratings": int(group[count_col].sum()),
                        "mean_of_movie_means": values.mean(),
                        "sd_of_movie_means": values.std(),
                        "median_of_movie_means": values.median(),
                        "q25_of_movie_means": values.quantile(0.25),
                        "q75_of_movie_means": values.quantile(0.75),
                        "median_underlying_ratings_per_movie": group[count_col].median(),
                    }
                )
    return pd.DataFrame(rows)


def test_eligibility(
    movies: pd.DataFrame,
    exposures: Iterable[str],
    audiences: Iterable[str],
    min_ratings: int,
) -> pd.DataFrame:
    rows = []
    for exposure in exposures:
        for audience in audiences:
            frame = select_test_frame(movies, exposure, audience, min_ratings)
            counts = frame[f"{exposure}_status"].value_counts()
            n_yes = int(counts.get("clear_yes", 0))
            n_no = int(counts.get("clear_no", 0))
            rows.append(
                {
                    "exposure": exposure,
                    "audience": audience,
                    "minimum_ratings_per_movie": min_ratings,
                    "n_clear_yes": n_yes,
                    "n_clear_no": n_no,
                    "n_total": n_yes + n_no,
                    "n_missing_year": int(frame["year"].isna().sum()),
                    "n_distinct_release_years": int(frame["year"].nunique()),
                }
            )
    return pd.DataFrame(rows)


def exposure_by_decade(movies: pd.DataFrame, exposures: Iterable[str]) -> pd.DataFrame:
    rows = []
    years = pd.to_numeric(movies["year"], errors="coerce")
    decades = (np.floor(years / 10) * 10).astype("Int64")
    for exposure in exposures:
        status = movies[f"{exposure}_status"]
        resolved = status.isin(["clear_yes", "clear_no"]) & decades.notna()
        for decade, group in movies.loc[resolved].groupby(decades[resolved]):
            group_status = group[f"{exposure}_status"]
            n_yes = int((group_status == "clear_yes").sum())
            rows.append(
                {
                    "exposure": exposure,
                    "decade": int(decade),
                    "n_resolved": int(len(group)),
                    "n_clear_yes": n_yes,
                    "clear_yes_fraction": n_yes / len(group) if len(group) else np.nan,
                }
            )
    return pd.DataFrame(rows)


def data_quality(movies: pd.DataFrame) -> pd.DataFrame:
    experienced_counts = movies["n_ratings_experienced"]
    rows = [
        ("movies", len(movies)),
        ("duplicate_work_ids", int(movies["work_id"].duplicated().sum())),
        ("missing_title", int(movies["title"].isna().sum())),
        ("missing_release_year", int(movies["year"].isna().sum())),
        ("missing_genres", int(movies["genres"].isna().sum())),
        ("without_experienced_rating", int(experienced_counts.isna().sum())),
        ("with_at_least_3_experienced_ratings", int((experienced_counts >= 3).sum())),
    ]
    return pd.DataFrame(rows, columns=["metric", "value"])
