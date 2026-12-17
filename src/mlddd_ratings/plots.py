"""Figures for descriptive and inferential output."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .descriptive import select_test_frame


def set_plot_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 10,
            "mathtext.fontset": "stix",
            "axes.spines.top": True,
            "axes.spines.right": True,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "figure.dpi": 140,
            "savefig.dpi": 220,
            "savefig.bbox": "tight",
        }
    )


def plot_rating_distributions(movies, exposures, audiences, min_ratings, destination: Path) -> None:
    exposures = list(exposures)
    audiences = list(audiences)
    set_plot_style()
    fig, axes = plt.subplots(len(exposures), len(audiences), figsize=(11, 7), squeeze=False)
    colors = {"clear_no": "#4477AA", "clear_yes": "#CC6677"}
    for row, exposure in enumerate(exposures):
        for column, audience in enumerate(audiences):
            axis = axes[row, column]
            frame = select_test_frame(movies, exposure, audience, min_ratings)
            for status in ("clear_no", "clear_yes"):
                values = frame.loc[frame[f"{exposure}_status"] == status, "rating"]
                axis.hist(
                    values,
                    bins=np.linspace(0.5, 5.0, 31),
                    density=True,
                    histtype="step",
                    linewidth=1.5,
                    color=colors[status],
                    label=status.replace("_", " ").title(),
                )
            axis.set_xlim(0.5, 5.0)
            axis.set_title(f"({chr(97 + row * len(audiences) + column)}) {exposure}, {audience}")
            axis.set_xlabel("Movie mean rating (stars)")
            axis.set_ylabel("Density")
    axes[0, 0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(destination)
    plt.close(fig)


def plot_adjusted_effects(results: pd.DataFrame, destination: Path) -> None:
    set_plot_style()
    ordered = results.iloc[::-1].reset_index(drop=True)
    fig, axis = plt.subplots(figsize=(8, 4.5))
    y = np.arange(len(ordered))
    errors = np.vstack(
        [ordered["effect"] - ordered["ci_lower"], ordered["ci_upper"] - ordered["effect"]]
    )
    axis.errorbar(
        ordered["effect"], y, xerr=errors, fmt="o", color="#332288", capsize=4, markersize=5
    )
    axis.axvline(0, color="black", linewidth=0.8, linestyle="--")
    axis.set_yticks(y, ordered["test_label"])
    axis.set_xlabel("Adjusted Clear Yes minus Clear No difference (stars)")
    axis.set_title("Adjusted exposure coefficients and HC3 95% confidence intervals")
    fig.tight_layout()
    fig.savefig(destination)
    plt.close(fig)


def plot_permutation_nulls(results, null_statistics, destination: Path) -> None:
    set_plot_style()
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for axis, (_, row) in zip(axes.flat, results.iterrows(), strict=True):
        null = np.asarray(null_statistics[row["test_id"]])
        axis.hist(null, bins=45, density=True, color="#BBBBBB", edgecolor="none")
        axis.axvline(row["effect"], color="#CC6677", linewidth=1.7, label="Observed")
        axis.axvline(-abs(row["effect"]), color="#4477AA", linewidth=1.0, linestyle="--")
        axis.axvline(abs(row["effect"]), color="#4477AA", linewidth=1.0, linestyle="--")
        axis.set_title(f"{row['test_label']}\n$p={row['p_permutation_two_sided']:.4g}$")
        axis.set_xlabel("Permuted exposure coefficient (stars)")
        axis.set_ylabel("Density")
    axes.flat[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(destination)
    plt.close(fig)


def plot_exposure_prevalence(prevalence: pd.DataFrame, destination: Path) -> None:
    set_plot_style()
    fig, axis = plt.subplots(figsize=(8, 4.5))
    for exposure, group in prevalence.groupby("exposure"):
        group = group.sort_values("decade")
        axis.plot(group["decade"], group["clear_yes_fraction"], marker="o", label=exposure)
    axis.set_xlabel("Release decade")
    axis.set_ylabel("Clear Yes fraction among resolved films")
    axis.set_ylim(bottom=0)
    axis.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(destination)
    plt.close(fig)
