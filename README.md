# ML–DDD sexual-content warnings and MovieLens ratings

Reproducible movie-level analysis of two ML–DDD content warnings against MovieLens audience ratings. The repository contains data-import code, descriptive statistics, four confirmatory tests, a LaTeX report, tests, and a Colab notebook. Raw and derived datasets are not committed.

## Test family

| Test | Exposure annotation | Rating population |
|---:|---|---|
| 1 | `Is someone sexually assaulted` | All MovieLens users |
| 2 | `Is someone sexually assaulted` | Experienced-user proxy |
| 3 | `Is someone raped onscreen` | All MovieLens users |
| 4 | `Is someone raped onscreen` | Experienced-user proxy |

The experienced-user proxy is the set of users whose retained ML–DDD rating count is at least the empirical 90th-percentile cutoff. It is an activity-based audience subgroup, **not a professional or specialized critic sample**. Test 4 is implemented as onscreen rape versus this proxy.

Each test compares Clear Yes with Clear No films. Unclear, no-vote, and missing warning states are excluded from that test only. A film must have at least three ratings from the relevant audience. The full ML–DDD frame remains in the descriptive tables.

## Statistical method

For film \(i\), exposure \(A_i\in\{0,1\}\), audience-specific mean rating \(Y_i\), and covariates \(X_i\), the fitted model is

\[
Y_i=X_i^\top\gamma+\tau A_i+\varepsilon_i.
\]

The covariates are a cubic B-spline in release year, a missing-year indicator, and multi-label genre indicators. Each film has equal weight. The four hypotheses are \(H_{0j}:\tau_j=0\) against \(H_{1j}:\tau_j\ne0\).

Primary two-sided p-values use 9,999 Freedman–Lane residual permutations:

\[
p_j=\frac{1+\sum_{b=1}^{B}\mathbf 1\{|\tau_j^{(b)}|\ge|\widehat\tau_j|\}}{B+1}.
\]

Directional permutation p-values are secondary. HC3 robust standard errors, Student-\(t\) p-values, and 95% confidence intervals provide secondary parametric inference. Holm-adjusted p-values control the four-test family at \(\alpha=0.05\). Effects are reported in stars as adjusted Clear Yes minus Clear No differences.

## Google Colab

Open the notebook:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Albizu189/ml-ddd-sexual-violence-ratings/blob/main/notebooks/colab_analysis.ipynb)

1. Select **Runtime → Run all**.
2. Keep `N_PERMUTATIONS = 9999` for the confirmatory run. Use `999` only to test the workflow.
3. The notebook displays dataset flow, eligibility, descriptive statistics, and hypothesis tests. It then saves figures and offers a ZIP of aggregate outputs.
4. To compile the report in Colab, set `COMPILE_REPORT = True` in the optional report cell. This downloads Tectonic through its official prebuilt-binary installer and uses the generated result tables.

The MovieLens ZIP is approximately 250 MB before extraction. Hugging Face supplies `ddd_dict.pkl`. If Hugging Face is unreachable, follow the manual-upload cell or place the official file at `data/raw/ddd_dict.pkl`.

## Local execution

```bash
git clone https://github.com/Albizu189/ml-ddd-sexual-violence-ratings.git
cd ml-ddd-sexual-violence-ratings
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
pytest -q
```

Run a workflow check:

```bash
python scripts/run_analysis.py --quick
```

Run the confirmatory analysis:

```bash
python scripts/run_analysis.py
```

Reuse an existing movie-level table and compile the report:

```bash
python scripts/run_analysis.py --reuse-derived --compile-report
```

Tectonic must be installed for `--compile-report`. The report source is `report/main.tex`.

## Output

| Path | Contents |
|---|---|
| `results/dataset_flow.csv` | Users, films, and interactions after each ML–DDD filter |
| `results/warning_status.csv` | Clear Yes, Clear No, unclear, no-vote, and missing counts |
| `results/rating_descriptives.csv` | Rating summaries by exposure, status, and audience |
| `results/test_eligibility.csv` | Test-specific sample sizes and covariate missingness |
| `results/exposure_by_decade.csv` | Resolved-warning prevalence by release decade |
| `results/data_quality.csv` | Identifier, metadata, and experienced-rating coverage checks |
| `results/hypothesis_tests.csv` | Effects, intervals, permutation and HC3 p-values, Holm decisions |
| `results/permutation_nulls.npz` | Null coefficient arrays for all four tests |
| `results/manifest.json` | Configuration, input hashes, software versions, and seeds |
| `results/analysis_summary.md` | Aggregate numerical summary |
| `figures/` | Rating distributions, adjusted effects, null distributions, and decade coverage |
| `report/generated/` | LaTeX result tables generated from the completed run |

## Repository structure

```text
config/analysis.yaml          Fixed analysis parameters
src/mlddd_ratings/data.py     Official downloads and ML–DDD construction
src/mlddd_ratings/descriptive.py
src/mlddd_ratings/statistics.py
src/mlddd_ratings/plots.py
src/mlddd_ratings/reporting.py
scripts/run_analysis.py      End-to-end command
notebooks/colab_analysis.ipynb
report/main.tex              Didactic protocol with generated results
tests/                       Deterministic statistical and data tests
```

## Interpretation and data terms

The analysis estimates observational associations in the ML–DDD population. It does not identify causal effects or audience approval of sexual violence. The warnings do not identify victim demographics. Experienced-user results cannot be interpreted as professional-critic results.

MovieLens 25M is research data with attribution, redistribution, and commercial-use conditions. The ML–DDD authors report permission to collect DDD vote totals, but the scope of downstream rights is not established by that statement. Review upstream terms before redistributing data or using them beyond this statistical analysis. The MIT license covers repository code only.

## Source citations

- Kovacs, Chee, Kazemian, and Dean, *Datasets for Navigating Sensitive Topics in Recommendation Systems*, WWW 2025, DOI: [10.1145/3701716.3715294](https://doi.org/10.1145/3701716.3715294).
- Harper and Konstan, *The MovieLens Datasets: History and Context*, ACM TiiS 2015, DOI: [10.1145/2827872](https://doi.org/10.1145/2827872).
- [ML–DDD source repository](https://github.com/sdean-group/Navigating-Sensitivity).
- [MovieLens 25M documentation](https://files.grouplens.org/datasets/movielens/ml-25m-README.html).
