"""Movie-level observational analysis for exposure-outcome relationships.

This module implements Freedman-Lane residual permutation testing,
HC3-robust OLS inference, and Holm-Bonferroni multiple-testing
correction for movie-level data.

Freedman-Lane provides an empirical null distribution; observational
exchangeability is required. No causal claims are made.
"""

import numpy as np
import pandas as pd
from scipy import stats
import patsy
import statsmodels.api as sm


def _build_design_matrix(df, genre_cols, spline_df=6):
    """Build adjustment matrix X and response vector y.

    Parameters
    ----------
    df : pd.DataFrame
        One row per movie. Must contain columns ``rating``, ``exposure``,
        ``year`` and the genre indicator columns listed in ``genre_cols``.
    genre_cols : list of str
        Multi-label genre indicator column names.
    spline_df : int
        Degrees of freedom for the cubic B-spline basis.

    Returns
    -------
    y : np.ndarray, shape (n,)
        Outcome vector (rating).
    a : np.ndarray, shape (n,)
        Exposure vector.
    X_adjust : np.ndarray, shape (n, p)
        Adjustment matrix (without exposure).
    X_full : np.ndarray, shape (n, p+1)
        Full design matrix with exposure as first column.
    """
    n = len(df)
    y = df["rating"].to_numpy(dtype=float)
    a = df["exposure"].to_numpy(dtype=float)

    if np.unique(a).size < 2:
        raise ValueError("Exposure must have at least two distinct values.")

    year = df["year"].copy()
    missing_year = year.isna().astype(float).to_numpy()
    year_median = year.median()
    year_imputed = year.fillna(year_median).to_numpy(dtype=float)
    year_mean = np.mean(year_imputed)
    year_std = np.std(year_imputed)
    if year_std > 0:
        year_scaled = (year_imputed - year_mean) / year_std
    else:
        year_scaled = np.zeros_like(year_imputed)

    bs_basis = patsy.dmatrix(
        f"0 + bs(year_scaled, df={spline_df}, degree=3, include_intercept=False)",
        {"year_scaled": year_scaled},
        return_type="dataframe",
    )

    X_list = [
        np.ones(n, dtype=float),
        missing_year,
    ]

    for col in bs_basis.columns:
        X_list.append(bs_basis[col].to_numpy(dtype=float))

    for col in genre_cols:
        if col in df.columns:
            X_list.append(df[col].to_numpy(dtype=float))

    X_adjust = np.column_stack(X_list)
    X_full = np.column_stack([a, X_adjust])
    return y, a, X_adjust, X_full


def _freedman_lane_core(y, a, X_adjust, n_permutations=9999, seed=20261217, batch_size=250):
    """Core Freedman-Lane residual permutation test.

    Fits the reduced model (outcome ~ adjustment matrix), permutes the
    reduced-model residuals with a reproducible numpy Generator, and
    computes permutation exposure coefficients efficiently in batches
    using the residualized exposure a_r = M_X a (since a_r'X = 0).

    Two-sided p:   (1 + sum(|T*| >= |Tobs|)) / (B + 1)
    One-sided p:   (1 + sum(T* >= Tobs)) / (B + 1)
    """
    y = np.asarray(y, dtype=float)
    a = np.asarray(a, dtype=float)
    X_adjust = np.asarray(X_adjust, dtype=float)
    n = len(y)

    gamma_hat = np.linalg.lstsq(X_adjust, y, rcond=None)[0]
    resid_reduced = y - X_adjust @ gamma_hat

    a_r = a - X_adjust @ np.linalg.lstsq(X_adjust, a, rcond=None)[0]
    denom = float(a_r @ a_r)

    if denom <= 1e-15:
        raise ValueError("Residualized exposure has zero variance.")

    beta_obs = float((a_r @ y) / denom)
    rng = np.random.default_rng(seed)
    null_stats = []
    n_batches = (n_permutations + batch_size - 1) // batch_size

    for b in range(n_batches):
        current_batch = min(batch_size, n_permutations - b * batch_size)
        perm_resids = np.empty((n, current_batch), dtype=float)
        for i in range(current_batch):
            perm_resids[:, i] = rng.permutation(resid_reduced)
        batch_stats = (a_r @ perm_resids) / denom
        null_stats.extend(batch_stats.tolist())

    null_stats = np.array(null_stats, dtype=float)
    perm_two_sided_p = float(
        (1 + np.sum(np.abs(null_stats) >= np.abs(beta_obs))) / (n_permutations + 1)
    )
    perm_one_sided_greater_p = float(
        (1 + np.sum(null_stats >= beta_obs)) / (n_permutations + 1)
    )

    return {
        "perm_two_sided_p": perm_two_sided_p,
        "perm_one_sided_greater_p": perm_one_sided_greater_p,
        "null_stats": null_stats,
        "beta_obs": beta_obs,
    }


def holm_adjust(p_values, alpha=0.05):
    """Holm-Bonferroni correction supporting exact ties and NaN entries."""
    p_values = np.asarray(p_values, dtype=float)
    n = len(p_values)

    if n == 0:
        return np.array([], dtype=float), np.array([], dtype=bool)

    valid_mask = ~np.isnan(p_values)
    valid_p = p_values[valid_mask]
    m = len(valid_p)

    if m == 0:
        adjusted = np.full(n, np.nan)
        rejected = np.full(n, False)
        return adjusted, rejected

    sorted_idx = np.argsort(valid_p, kind="mergesort")
    sorted_p = valid_p[sorted_idx]
    adjusted_sorted = np.empty(m, dtype=float)
    for i in range(m):
        raw_adj = sorted_p[i] * (m - i)
        if i == 0:
            adjusted_sorted[i] = min(raw_adj, 1.0)
        else:
            adjusted_sorted[i] = min(max(raw_adj, adjusted_sorted[i - 1]), 1.0)

    adjusted_valid = np.empty(m, dtype=float)
    adjusted_valid[sorted_idx] = adjusted_sorted
    rejected_valid = adjusted_valid <= alpha
    adjusted = np.full(n, np.nan)
    rejected = np.full(n, False)
    adjusted[valid_mask] = adjusted_valid
    rejected[valid_mask] = rejected_valid
    return adjusted, rejected


def freedman_lane_test(
    frame,
    genre_columns,
    n_permutations=9999,
    batch_size=250,
    seed=20261217,
    spline_df=6,
    confidence_level=0.95,
):
    """Movie-level observational analysis using Freedman-Lane permutation testing.

    Freedman-Lane provides an empirical null distribution; observational
    exchangeability is required. No causal claims are made.

    Parameters
    ----------
    frame : pd.DataFrame
        One row per movie with ``rating``, ``exposure``, ``year`` and genres.
    genre_columns : list of str
        Names of the multi-label genre indicator columns.
    n_permutations : int
        Number of Freedman-Lane permutations.
    batch_size : int
        Number of permutations processed per matrix batch.
    seed : int or None
        Seed for the reproducible numpy Generator.
    spline_df : int
        Degrees of freedom for the cubic B-spline basis.
    confidence_level : float
        Confidence level for the HC3 interval.

    Returns
    -------
    result : dict
        Effect, HC3 inference, permutation p-values, counts, and raw contrast.
    null_stats : np.ndarray
        Permutation null statistics of shape (n_permutations,).
    """
    y, a, X_adjust, X_full = _build_design_matrix(
        frame, genre_columns, spline_df=spline_df
    )
    n, p = X_full.shape

    model = sm.OLS(y, X_full).fit(cov_type="HC3")
    beta_obs = float(model.params[0])
    se_hc3 = float(model.bse[0])
    t_stat = float(model.tvalues[0])
    df_resid = float(model.df_resid)
    p_hc3_two_sided = float(2 * (1 - stats.t.cdf(np.abs(t_stat), df_resid)))

    tail_prob = (1 - confidence_level) / 2
    t_crit = stats.t.ppf(1 - tail_prob, df_resid)
    ci_lower = float(beta_obs - t_crit * se_hc3)
    ci_upper = float(beta_obs + t_crit * se_hc3)

    perm_results = _freedman_lane_core(
        y, a, X_adjust,
        n_permutations=n_permutations,
        seed=seed,
        batch_size=batch_size,
    )

    n_clear_yes = int(np.sum(a == 1))
    n_clear_no = int(np.sum(a == 0))
    mean_exposed = np.mean(y[a == 1]) if n_clear_yes > 0 else np.nan
    mean_unexposed = np.mean(y[a == 0]) if n_clear_no > 0 else np.nan
    unadjusted_difference = float(mean_exposed - mean_unexposed)

    result = {
        "effect": beta_obs,
        "se_hc3": se_hc3,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "t_hc3": t_stat,
        "df_resid": df_resid,
        "p_hc3_two_sided": p_hc3_two_sided,
        "p_permutation_two_sided": perm_results["perm_two_sided_p"],
        "p_permutation_greater": perm_results["perm_one_sided_greater_p"],
        "n_obs": n,
        "n_clear_yes": n_clear_yes,
        "n_clear_no": n_clear_no,
        "unadjusted_difference": unadjusted_difference,
    }
    return result, perm_results["null_stats"]
