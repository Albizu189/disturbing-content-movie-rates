#!/usr/bin/env python3
"""Run the complete ML–DDD rating analysis."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mlddd_ratings.data import (
    build_sensitivity_table, download_ddd_dictionary, download_movielens,
    filter_mlddd, load_ddd_dictionary, make_movie_level, save_derived, sha256_file,
)
from mlddd_ratings.descriptive import (
    data_quality, exposure_by_decade, genre_columns, rating_descriptives,
    select_test_frame, test_eligibility, warning_status_summary,
)
from mlddd_ratings.plots import (
    plot_adjusted_effects, plot_exposure_prevalence, plot_permutation_nulls,
    plot_rating_distributions,
)
from mlddd_ratings.reporting import write_latex_tables, write_manifest, write_markdown_summary
from mlddd_ratings.statistics import freedman_lane_test, holm_adjust


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config/analysis.yaml")
    parser.add_argument("--permutations", type=int, help="Override configured permutation count.")
    parser.add_argument("--quick", action="store_true", help="Use 999 permutations for a trial run.")
    parser.add_argument("--reuse-derived", action="store_true", help="Reuse data/derived/movie_level.parquet.")
    parser.add_argument("--skip-plots", action="store_true")
    parser.add_argument("--compile-report", action="store_true", help="Compile report/main.tex with Tectonic.")
    return parser.parse_args()


def build_or_load_data(config: dict, reuse: bool):
    raw_dir = ROOT / config["data"]["raw_dir"]
    derived_dir = ROOT / config["data"]["derived_dir"]
    movie_path = derived_dir / "movie_level.parquet"
    if reuse and movie_path.exists():
        movies = pd.read_parquet(movie_path)
        flow = pd.read_csv(derived_dir / "dataset_flow.csv")
        metadata = json.loads((derived_dir / "metadata.json").read_text(encoding="utf-8"))
        return movies, flow, metadata, {}

    movielens_dir = download_movielens(config["data"]["movielens_url"], raw_dir)
    ddd_path = download_ddd_dictionary(
        config["data"]["huggingface_repo"], config["data"]["ddd_filename"], raw_dir
    )
    ddd = load_ddd_dictionary(ddd_path)
    sensitivity = build_sensitivity_table(ddd, config["exposures"])
    ratings = pd.read_csv(movielens_dir / "ratings.csv")
    sensitivity, interactions, flow = filter_mlddd(sensitivity, ratings)
    del ratings
    movie_metadata = pd.read_csv(movielens_dir / "movies.csv")
    movies, user_counts, metadata = make_movie_level(
        sensitivity, interactions, movie_metadata,
        float(config["audiences"]["experienced_quantile"]),
    )
    save_derived(derived_dir, movies, user_counts, flow, metadata)
    hashes = {
        "ddd_dict.pkl": sha256_file(ddd_path),
        "movielens_ratings.csv": sha256_file(movielens_dir / "ratings.csv"),
        "movielens_movies.csv": sha256_file(movielens_dir / "movies.csv"),
    }
    return movies, flow, metadata, hashes


def main() -> None:
    args = parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    n_permutations = args.permutations or (999 if args.quick else config["inference"]["n_permutations"])
    if n_permutations < 1:
        raise ValueError("The permutation count must be positive.")
    results_dir = ROOT / config["output"]["results_dir"]
    figures_dir = ROOT / config["output"]["figures_dir"]
    generated_dir = ROOT / config["output"]["report_generated_dir"]
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    generated_dir.mkdir(parents=True, exist_ok=True)

    movies, flow, data_metadata, input_hashes = build_or_load_data(config, args.reuse_derived)
    exposures = list(config["exposures"])
    audiences = ["all", "experienced"]
    minimum = int(config["audiences"]["min_ratings_per_movie"])

    flow.to_csv(results_dir / "dataset_flow.csv", index=False)
    warning_status_summary(movies, exposures).to_csv(results_dir / "warning_status.csv", index=False)
    descriptives = rating_descriptives(movies, exposures, audiences, minimum)
    descriptives.to_csv(results_dir / "rating_descriptives.csv", index=False)
    eligibility = test_eligibility(movies, exposures, audiences, minimum)
    prevalence = exposure_by_decade(movies, exposures)
    prevalence.to_csv(results_dir / "exposure_by_decade.csv", index=False)
    data_quality(movies).to_csv(results_dir / "data_quality.csv", index=False)

    rows = []
    null_statistics = {}
    genres = genre_columns(movies.columns)
    test_number = 0
    for exposure in exposures:
        for audience in audiences:
            test_number += 1
            test_id = f"{exposure}_{audience}"
            print(f"Running {test_id} with {n_permutations} permutations", flush=True)
            frame = select_test_frame(movies, exposure, audience, minimum)
            result, null = freedman_lane_test(
                frame,
                genre_columns=genres,
                n_permutations=n_permutations,
                batch_size=int(config["inference"]["permutation_batch_size"]),
                seed=int(config["project"]["seed"]) + test_number - 1,
                spline_df=int(config["inference"]["spline_df"]),
                confidence_level=float(config["inference"]["confidence_level"]),
            )
            result.update({
                "test_number": test_number,
                "test_id": test_id,
                "test_label": f"{exposure.replace('_', ' ').capitalize()}, {'all users' if audience == 'all' else 'experienced users'}",
                "exposure": exposure,
                "audience": audience,
                "experienced_user_cutoff": data_metadata["experienced_rating_count_cutoff"],
                "minimum_ratings_per_movie": minimum,
            })
            rows.append(result)
            null_statistics[test_id] = null

    results = pd.DataFrame(rows).sort_values("test_number").reset_index(drop=True)
    alpha = float(config["inference"]["alpha"])
    results["p_holm_permutation"], results["reject_holm_permutation"] = holm_adjust(
        results["p_permutation_two_sided"].to_numpy(), alpha=alpha
    )
    results["p_holm_hc3"], results["reject_holm_hc3"] = holm_adjust(
        results["p_hc3_two_sided"].to_numpy(), alpha=alpha
    )
    results.to_csv(results_dir / "hypothesis_tests.csv", index=False)
    np.savez_compressed(results_dir / "permutation_nulls.npz", **null_statistics)

    eligibility["test_number"] = eligibility.apply(
        lambda row: 2 * exposures.index(row["exposure"]) + (1 if row["audience"] == "all" else 2), axis=1,
    )
    eligibility = eligibility.sort_values("test_number").reset_index(drop=True)
    eligibility.to_csv(results_dir / "test_eligibility.csv", index=False)

    write_latex_tables(eligibility, results, generated_dir)
    write_markdown_summary(results_dir / "analysis_summary.md", data_metadata, eligibility, results)
    write_manifest(results_dir / "manifest.json", config, data_metadata, input_hashes, n_permutations)

    if not args.skip_plots:
        plot_rating_distributions(movies, exposures, audiences, minimum, figures_dir / "rating_distributions.png")
        plot_adjusted_effects(results, figures_dir / "adjusted_effects.png")
        plot_adjusted_effects(results, figures_dir / "adjusted_effects.pdf")
        plot_permutation_nulls(results, null_statistics, figures_dir / "permutation_nulls.png")
        plot_exposure_prevalence(prevalence, figures_dir / "exposure_by_decade.png")

    if args.compile_report:
        subprocess.run(["tectonic", "main.tex", "-o", "."], cwd=ROOT / "report", check=True)

    print(f"Analysis complete. Results: {results_dir}", flush=True)
    print(results[["test_number", "test_label", "effect", "p_permutation_two_sided", "p_holm_permutation"]].to_string(index=False))


if __name__ == "__main__":
    main()
