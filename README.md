# CineProfile

CineProfile recommends up to five movies from a historical MovieLens 32M snapshot. It builds a normalized profile from the TF-IDF tag vectors of films the user rated at least 4.0, weighting each vector by its rating minus 3. It ranks eligible movies by cosine similarity and excludes movies the user rated or tagged by the training cutoff on October 3, 2018 (UTC). [IEEE project report](CineProfile_Report.pdf)

## Run the demo

Install `uv` first. Initial setup requires internet access and about 15 GiB of free disk space, including a 10 GiB reserve. Run the following commands from the extracted `CineProfile/` folder or the repository root. [uv installation guide](https://docs.astral.sh/uv/getting-started/installation/)

```bash
uv sync --locked --no-dev --python 3.12
uv run --locked --no-dev cineprofile-prepare
uv run --locked --no-dev streamlit run app.py
```

The preparation command downloads the official MovieLens 32M files or verifies an existing copy in `data/raw/ml-32m/`. It then builds the data partitions and feature matrices.

Open `http://127.0.0.1:8501`. In **Discover**, enter a MovieLens user ID such as **42** or **43** and select **Generate recommendations**. **Recommendations** shows up to five ranked films with their titles, genres, cosine scores, and largest shared tag contributions.

Select **Why this film?** to open **Method** for the first result. Use **Film to explain** to inspect any returned film's score, schematic angle, and tag contributions.

**Research** shows the offline final-test results, chronological split, and IEEE report. **Scenarios** uses nine fixed examples to illustrate request states.

## Reproduce the report results

After completing data preparation, run:

```bash
uv run --locked --no-dev cineprofile-evaluate
```

The evaluator reproduces chronological validation, verifies the selected Combined weight, and evaluates the final test set. It writes full-precision Precision@5, Recall@5, MAP@5, and cohort counts to `results/reproduced/`. This step is not required to run the demo.

## Dataset and citation

MovieLens 32M is provided by GroupLens. Its usage terms apply to the dataset and its transformations. [MovieLens 32M usage terms](https://files.grouplens.org/datasets/movielens/ml-32m-README.html#usage-license) · [Harper and Konstan (2015)](https://doi.org/10.1145/2827872)
