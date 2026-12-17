# Data provenance and local files

The analysis downloads data from the original providers. Downloaded and derived files are excluded from version control.

## Original sources

- MovieLens 25M: https://files.grouplens.org/datasets/movielens/ml-25m.zip
- ML–DDD generation code: https://github.com/sdean-group/Navigating-Sensitivity
- DDD vote dictionary: `ddd_dict.pkl` in https://huggingface.co/datasets/sdeangroup/NavigatingSensitivity

`scripts/run_analysis.py` places files under `data/raw/` and writes the movie-level table under `data/derived/`.

## Terms

MovieLens 25M permits research use with attribution and restricts redistribution and commercial use. IMDb data are not used in this repository. The ML–DDD authors report permission to collect DDD vote totals. The scope of downstream rights is not established by that statement. Review the upstream conditions before redistributing data or using them for purposes beyond this statistical analysis.

Do not commit raw data, derived data, DDD vote totals, or MovieLens interactions. Committed output consists of code, configuration, documentation, and aggregate analysis results that you choose to add after reviewing the applicable terms.

## Manual recovery from a Hugging Face connection failure

Place the authors' `ddd_dict.pkl` at:

```text
data/raw/ddd_dict.pkl
```

Then rerun the analysis. Use only the file from the official ML–DDD dataset repository. The pickle is read as a trusted upstream artifact; do not load a pickle obtained from an unidentified source.
