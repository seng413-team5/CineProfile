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

Select any film in the remaining ranked list to feature it in the large panel. Its original rank and score are unchanged. Select **Why this film?** to open **Method** for the featured film. Use **Film to explain** to inspect any returned film's score, schematic angle, and tag contributions; the selected film remains featured when returning to Recommendations.

Use the navigation menu or the browser's Back/Forward buttons to move between views. History navigation uses the current session's latest request rather than restoring old user results; **New user** clears the current result and selection.

**Research** shows the offline final-test results, chronological split, and IEEE report. **Scenarios** uses nine fixed examples to illustrate request states.

## Step-by-step notebook

`CineProfile_Pipeline.ipynb` walks through the whole pipeline in order: dataset overview, preprocessing and chronological split, genre and TF-IDF features, cosine similarity, top-5 recommendations for a user, and the Precision@5, Recall@5 and MAP@5 results. Its sections follow the report and it calls the same package code as the evaluator and the Streamlit app.

1. Prepare the data once: `uv run --locked --no-dev cineprofile-prepare`
2. Add the notebook tools to the project environment: `uv pip install ipykernel ipywidgets`
3. Open the notebook from the project root (the folder with `pyproject.toml`), select the project's `.venv` as the kernel and choose **Run All**.

By default the notebook reads the saved results in `results/reproduced/`. Set `RUN_EVALUATION = True` in section 6 to recompute them, which takes a few minutes on the full data.

## Reproduce the report results

After completing data preparation, run:

```bash
uv run --locked --no-dev cineprofile-evaluate
```

The evaluator reproduces chronological validation, selects the Combined weight (`selected_alpha`, chosen from 0.05, 0.10, 0.25, 0.50 and 0.75 on validation only), and evaluates the final test set. It writes full-precision Precision@5, Recall@5, MAP@5, and cohort counts to `results/reproduced/`. This step is not required to run the demo. The revised fusion design was motivated by inspection of the initial final-test results; the repeated evaluation uses the same held-out period.

To count how many top-5 slots the Combined model gives to movies that have genres but no usable tags, run:

```bash
uv run --locked --no-dev python scripts/measure_slot_share.py
```

It writes `results/reproduced/slot_share.json`.

## Run the tests

```bash
uv run --locked pytest
```

## Dataset and citation

MovieLens 32M is provided by GroupLens. Its usage terms apply to the dataset and its transformations. [MovieLens 32M usage terms](https://files.grouplens.org/datasets/movielens/ml-32m-README.html#usage-license) · [Harper and Konstan (2015)](https://doi.org/10.1145/2827872)
