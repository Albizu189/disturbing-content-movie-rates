"""Data acquisition and construction of the ML–DDD analysis frame."""

from __future__ import annotations

import hashlib
import json
import pickle
import re
import shutil
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from huggingface_hub import hf_hub_download


STATUSES = ("clear_yes", "clear_no", "unclear", "no_votes", "missing")


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(url: str, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    with requests.get(url, stream=True, timeout=(30, 180)) as response:
        response.raise_for_status()
        with temporary.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    handle.write(chunk)
    temporary.replace(destination)
    return destination


def download_movielens(url: str, raw_dir: Path) -> Path:
    """Download and extract MovieLens 25M, returning its directory."""
    destination = raw_dir / "ml-25m"
    if (destination / "ratings.csv").exists() and (destination / "movies.csv").exists():
        return destination
    archive = _download(url, raw_dir / "ml-25m.zip")
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zipped:
        root = destination.resolve()
        for member in zipped.infolist():
            target = (destination / member.filename).resolve()
            if root not in target.parents and target != root:
                raise ValueError(f"Unsafe archive member: {member.filename}")
        zipped.extractall(destination)
    nested = destination / "ml-25m"
    if nested.exists():
        for item in nested.iterdir():
            shutil.move(str(item), destination / item.name)
        nested.rmdir()
    return destination


def download_ddd_dictionary(repo_id: str, filename: str, raw_dir: Path) -> Path:
    """Obtain the authors' DDD dictionary without redistributing it."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    local = raw_dir / filename
    if local.exists():
        return local
    try:
        cached = hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset")
    except Exception as exc:
        raise RuntimeError(
            f"Could not download {filename} from {repo_id}. Run in an environment with "
            f"Hugging Face access, or place the authors' file at {local}. Original error: {exc}"
        ) from exc
    shutil.copyfile(cached, local)
    return local


def load_ddd_dictionary(path: Path) -> dict[str, dict[int, dict[str, int]]]:
    """Load only the official pickle obtained by download_ddd_dictionary."""
    with path.open("rb") as handle:
        value = pickle.load(handle)  # noqa: S301 - documented, trusted upstream artifact
    if not isinstance(value, dict):
        raise TypeError("The DDD artifact is not a dictionary.")
    return value


def classify_votes(votes: dict[str, Any] | None) -> str:
    """Reproduce the upstream strict 75% rule."""
    if votes is None:
        return "missing"
    yes = float(votes.get("yesSum", 0) or 0)
    no = float(votes.get("noSum", 0) or 0)
    total = yes + no
    if total == 0:
        return "no_votes"
    if yes > 0.75 * total:
        return "clear_yes"
    if no > 0.75 * total:
        return "clear_no"
    return "unclear"


def build_sensitivity_table(
    ddd: dict[str, dict[int, dict[str, int]]], exposures: dict[str, str]
) -> pd.DataFrame:
    """Construct target warning columns while retaining the full DDD work union."""
    missing = [warning for warning in exposures.values() if warning not in ddd]
    if missing:
        available = sorted(ddd)
        raise KeyError(f"Warnings absent from DDD dictionary: {missing}. Available: {available}")
    work_ids: set[int] = set()
    for work_votes in ddd.values():
        work_ids.update(int(work_id) for work_id in work_votes)
    table = pd.DataFrame({"work_id": sorted(work_ids)})
    for key, warning in exposures.items():
        work_votes = ddd[warning]
        table[f"{key}_status"] = table["work_id"].map(
            lambda work_id: classify_votes(work_votes.get(int(work_id)))
        )
    return table


def filter_mlddd(
    sensitivity: pd.DataFrame, ratings: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Reproduce the three alternating user/work filters in the ML–DDD generator."""
    interactions = ratings.rename(columns={"userId": "user_id", "movieId": "work_id"})[
        ["user_id", "work_id", "rating"]
    ].copy()
    sensitivity = sensitivity.copy()
    flow: list[dict[str, Any]] = [
        {
            "stage": "initial",
            "n_users": int(interactions["user_id"].nunique()),
            "n_movies_in_sensitivity": int(len(sensitivity)),
            "n_interactions": int(len(interactions)),
        }
    ]
    for pass_number in range(1, 4):
        user_counts = interactions["user_id"].value_counts()
        keep_users = user_counts[user_counts >= 3].index
        interactions = interactions[interactions["user_id"].isin(keep_users)]
        work_counts = interactions["work_id"].value_counts()
        keep_works = work_counts[work_counts >= 3].index
        sensitivity = sensitivity[sensitivity["work_id"].isin(keep_works)]
        interactions = interactions[interactions["work_id"].isin(sensitivity["work_id"])]
        flow.append(
            {
                "stage": f"filter_pass_{pass_number}",
                "n_users": int(interactions["user_id"].nunique()),
                "n_movies_in_sensitivity": int(len(sensitivity)),
                "n_interactions": int(len(interactions)),
            }
        )
    return sensitivity.reset_index(drop=True), interactions.reset_index(drop=True), pd.DataFrame(flow)


def parse_release_year(title: pd.Series) -> pd.Series:
    year = title.astype("string").str.extract(r"\((\d{4})\)\s*$", expand=False)
    return pd.to_numeric(year, errors="coerce").astype("Float64")


def _rating_aggregate(interactions: pd.DataFrame, prefix: str) -> pd.DataFrame:
    return (
        interactions.groupby("work_id")["rating"]
        .agg(
            **{
                f"n_ratings_{prefix}": "count",
                f"mean_rating_{prefix}": "mean",
                f"median_rating_{prefix}": "median",
                f"sd_rating_{prefix}": "std",
                f"min_rating_{prefix}": "min",
                f"max_rating_{prefix}": "max",
            }
        )
        .reset_index()
    )


def make_movie_level(
    sensitivity: pd.DataFrame,
    interactions: pd.DataFrame,
    movies: pd.DataFrame,
    experienced_quantile: float,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Aggregate all-user and experienced-user ratings at movie level."""
    if not 0 < experienced_quantile < 1:
        raise ValueError("experienced_quantile must lie strictly between zero and one.")
    user_counts = interactions.groupby("user_id").size().rename("n_ratings").reset_index()
    cutoff = float(user_counts["n_ratings"].quantile(experienced_quantile, interpolation="lower"))
    user_counts["experienced"] = user_counts["n_ratings"] >= cutoff
    experienced_ids = user_counts.loc[user_counts["experienced"], "user_id"]
    experienced_interactions = interactions[interactions["user_id"].isin(experienced_ids)]

    result = sensitivity.merge(_rating_aggregate(interactions, "all"), on="work_id", how="left")
    result = result.merge(
        _rating_aggregate(experienced_interactions, "experienced"), on="work_id", how="left"
    )
    metadata = movies[["movieId", "title", "genres"]].rename(columns={"movieId": "work_id"})
    result = result.merge(metadata, on="work_id", how="left", validate="one_to_one")
    result["year"] = parse_release_year(result["title"])
    genres = result["genres"].fillna("(missing)").astype(str).str.get_dummies(sep="|")
    genres.columns = [
        "genre_" + re.sub(r"[^0-9a-zA-Z]+", "_", column).strip("_").lower()
        for column in genres.columns
    ]
    result = pd.concat([result, genres], axis=1)
    metadata_out = {
        "experienced_quantile": experienced_quantile,
        "experienced_rating_count_cutoff": cutoff,
        "n_users": int(len(user_counts)),
        "n_experienced_users": int(user_counts["experienced"].sum()),
        "experienced_user_fraction": float(user_counts["experienced"].mean()),
        "n_movies": int(len(result)),
        "n_interactions": int(len(interactions)),
        "n_experienced_interactions": int(len(experienced_interactions)),
    }
    return result, user_counts, metadata_out


def save_derived(
    derived_dir: Path,
    movie_level: pd.DataFrame,
    user_counts: pd.DataFrame,
    flow: pd.DataFrame,
    metadata: dict[str, Any],
) -> None:
    derived_dir.mkdir(parents=True, exist_ok=True)
    movie_level.to_parquet(derived_dir / "movie_level.parquet", index=False)
    user_counts.to_csv(derived_dir / "user_experience.csv", index=False)
    flow.to_csv(derived_dir / "dataset_flow.csv", index=False)
    (derived_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
