"""Machine-readable and LaTeX result exports."""

from __future__ import annotations

import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _number(value: float, digits: int = 4) -> str:
    if pd.isna(value):
        return "NA"
    return f"{value:.{digits}f}"


def _pvalue(value: float) -> str:
    if pd.isna(value):
        return "NA"
    if value < 0.0001:
        return "$<0.0001$"
    return f"{value:.4f}"


def write_latex_tables(eligibility: pd.DataFrame, results: pd.DataFrame, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    eligibility_lines = [
        r"\begin{table}[ht]",
        r"\centering\scriptsize",
        r"\caption{Test-specific eligibility. Clear Yes and Clear No counts refer to films after warning-status and minimum-rating restrictions.}",
        r"\label{tab:eligibility}",
        r"\begin{tabular}{cllrrr}",
        r"\toprule",
        r"Test & Exposure & Audience & Clear Yes & Clear No & Missing year \\",
        r"\midrule",
    ]
    exposure_labels = {"sexual_assault": "Sexual assault", "rape_onscreen": "Rape onscreen"}
    audience_labels = {"all": "All users", "experienced": "Experienced users"}
    for _, row in eligibility.iterrows():
        exposure_label = exposure_labels.get(row["exposure"], row["exposure"].replace("_", " "))
        audience_label = audience_labels.get(row["audience"], row["audience"].replace("_", " "))
        eligibility_lines.append(
            f"{int(row['test_number'])} & {exposure_label} & {audience_label} & "
            f"{int(row['n_clear_yes'])} & {int(row['n_clear_no'])} & {int(row['n_missing_year'])} \\\\"
        )
    eligibility_lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (directory / "eligibility.tex").write_text("\n".join(eligibility_lines), encoding="utf-8")

    result_lines = [
        r"\begin{table}[ht]",
        r"\centering\scriptsize",
        r"\caption{Unadjusted and adjusted rating contrasts. $\Delta$ is the unadjusted Clear Yes minus Clear No difference in film mean ratings. $\widehat\tau$ is the adjusted coefficient from Eq.~\eqref{eq:model}. CI is the HC3 $95\%$ interval. $p$ is the two-sided Freedman--Lane permutation value and $p_{Holm}$ is its four-test Holm adjustment. All differences are in stars.}",
        r"\label{tab:tests}",
        r"\begin{tabular}{crrrrrr}",
        r"\toprule",
        r"Test & $\Delta$ & $\widehat\tau$ & HC3 95\% CI & $p$ & $p_{Holm}$ & Reject \\",
        r"\midrule",
    ]
    for _, row in results.iterrows():
        interval = f"[{_number(row['ci_lower'])}, {_number(row['ci_upper'])}]"
        result_lines.append(
            f"{int(row['test_number'])} & {_number(row['unadjusted_difference'])} & "
            f"{_number(row['effect'])} & {interval} & {_pvalue(row['p_permutation_two_sided'])} & "
            f"{_pvalue(row['p_holm_permutation'])} & {'Yes' if row['reject_holm_permutation'] else 'No'} \\\\"
        )
    result_lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (directory / "hypothesis_tests.tex").write_text("\n".join(result_lines), encoding="utf-8")


def write_markdown_summary(destination, metadata, eligibility, results) -> None:
    columns = [
        "test_number", "test_label", "n_clear_yes", "n_clear_no",
        "unadjusted_difference", "effect", "ci_lower", "ci_upper",
        "p_permutation_two_sided", "p_holm_permutation", "p_permutation_greater",
        "p_hc3_two_sided", "reject_holm_permutation",
    ]
    lines = [
        "# Analysis summary", "", f"Generated: {datetime.now(timezone.utc).isoformat()}",
        "", "## Data", "", "```json", json.dumps(metadata, indent=2), "```",
        "", "## Eligibility", "", eligibility.to_markdown(index=False),
        "", "## Hypothesis tests", "", results[columns].to_markdown(index=False, floatfmt=".6g"),
        "", "Effects are adjusted Clear Yes minus Clear No differences in stars. "
        "Experienced users are an activity-based proxy, not professional critics. "
        "Inference is associational.",
    ]
    destination.write_text("\n".join(lines), encoding="utf-8")


def write_manifest(destination, config, data_metadata, input_hashes, actual_permutations) -> None:
    import matplotlib
    import scipy
    import statsmodels

    payload = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "config": config,
        "data": data_metadata,
        "input_sha256": input_hashes,
        "actual_permutations_per_test": actual_permutations,
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "statsmodels": statsmodels.__version__,
            "matplotlib": matplotlib.__version__,
        },
    }
    destination.write_text(json.dumps(payload, indent=2), encoding="utf-8")
