import numpy as np
import pandas as pd
import pytest

from mlddd_ratings.statistics import (
    _build_design_matrix, _freedman_lane_core, freedman_lane_test, holm_adjust,
)


def make_df(n=100, effect=0.0, seed=42, missing=False):
    rng = np.random.default_rng(seed)
    exposure = rng.binomial(1, 0.4, n)
    year = rng.integers(1950, 2020, n).astype(float)
    if missing:
        year[rng.random(n) < 0.1] = np.nan
    genre1 = rng.binomial(1, 0.5, n)
    genre2 = rng.binomial(1, 0.3, n)
    rating = 3 + effect * exposure + 0.3 * genre1 - 0.2 * genre2 + rng.normal(0, 0.6, n)
    return pd.DataFrame({"rating": rating, "exposure": exposure, "year": year,
                         "genre1": genre1, "genre2": genre2})


def run(df, perms=200, seed=42, confidence=0.95):
    return freedman_lane_test(df, ["genre1", "genre2"], n_permutations=perms,
                              seed=seed, confidence_level=confidence)


def test_coefficient_recovery():
    result, nulls = run(make_df(n=250, effect=0.6), perms=300)
    assert abs(result["effect"] - 0.6) < 0.25
    assert result["n_obs"] == 250 and len(nulls) == 300


def test_p_values_bounded():
    result, _ = run(make_df())
    for key in ("p_hc3_two_sided", "p_permutation_two_sided", "p_permutation_greater"):
        assert 0 <= result[key] <= 1


def test_seed_reproducibility():
    df = make_df()
    r1, n1 = run(df, seed=123)
    r2, n2 = run(df, seed=123)
    assert r1["p_permutation_two_sided"] == r2["p_permutation_two_sided"]
    np.testing.assert_array_equal(n1, n2)


def test_strong_effect_reduces_p_value():
    null, _ = run(make_df(effect=0), perms=300)
    alternative, _ = run(make_df(effect=2), perms=300)
    assert alternative["p_permutation_two_sided"] < null["p_permutation_two_sided"]


def test_holm_manual_example():
    adjusted, rejected = holm_adjust(np.array([0.01, 0.04, 0.03, 0.005]))
    np.testing.assert_allclose(adjusted, [0.03, 0.06, 0.06, 0.02])
    np.testing.assert_array_equal(rejected, [True, False, False, True])


def test_holm_exact_ties():
    adjusted, rejected = holm_adjust([0.05] * 4)
    np.testing.assert_allclose(adjusted, [0.2] * 4)
    assert not rejected.any()


def test_holm_nan_handling():
    adjusted, rejected = holm_adjust([0.01, np.nan, 0.03, 0.04])
    assert np.isnan(adjusted[1]) and not rejected[1] and rejected[0]


def test_holm_return_types():
    adjusted, rejected = holm_adjust([0.1, 0.2])
    assert isinstance(adjusted, np.ndarray) and isinstance(rejected, np.ndarray)
    assert adjusted.dtype == float and rejected.dtype == bool


def test_missing_year_handling():
    result, _ = run(make_df(missing=True))
    assert result["n_obs"] == 100 and np.isfinite(result["effect"])


def test_permutation_batching_consistency():
    y, a, x, _ = _build_design_matrix(make_df(), ["genre1", "genre2"])
    small = _freedman_lane_core(y, a, x, 300, seed=42, batch_size=50)
    large = _freedman_lane_core(y, a, x, 300, seed=42, batch_size=300)
    np.testing.assert_allclose(small["null_stats"], large["null_stats"], rtol=1e-12, atol=1e-12)


def test_constant_exposure_raises():
    df = make_df()
    df["exposure"] = 0
    with pytest.raises(ValueError, match="at least two distinct values"):
        run(df, perms=10)


def test_group_counts():
    df = make_df()
    result, _ = run(df)
    assert result["n_clear_yes"] == int((df["exposure"] == 1).sum())
    assert result["n_clear_no"] == int((df["exposure"] == 0).sum())


def test_unadjusted_difference():
    df = make_df(effect=1.2)
    result, _ = run(df)
    expected = df.loc[df.exposure == 1, "rating"].mean() - df.loc[df.exposure == 0, "rating"].mean()
    assert result["unadjusted_difference"] == pytest.approx(expected)


def test_confidence_level_changes_width():
    df = make_df()
    r90, _ = run(df, confidence=0.90)
    r99, _ = run(df, confidence=0.99)
    assert r99["ci_upper"] - r99["ci_lower"] > r90["ci_upper"] - r90["ci_lower"]


def test_design_has_one_intercept_and_full_rank():
    df = make_df(n=150, missing=True)
    _, _, x, _ = _build_design_matrix(df, ["genre1", "genre2"])
    assert np.all(x[:, 0] == 1)
    assert np.linalg.matrix_rank(x) == x.shape[1]


def test_null_statistics_match_naive_full_refits():
    y, a, x, _ = _build_design_matrix(make_df(n=50), ["genre1", "genre2"])
    result = _freedman_lane_core(y, a, x, 25, seed=812, batch_size=7)
    gamma = np.linalg.lstsq(x, y, rcond=None)[0]
    fitted = x @ gamma
    residuals = y - fitted
    design = np.column_stack([a, x])
    rng = np.random.default_rng(812)
    naive = [np.linalg.lstsq(design, fitted + rng.permutation(residuals), rcond=None)[0][0]
             for _ in range(25)]
    np.testing.assert_allclose(result["null_stats"], naive, rtol=1e-9, atol=1e-9)
