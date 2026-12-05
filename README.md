# Predicting Forest Cover Type (DSCI 573 – Group 29)

**Team:** Jingnan Huang (jaylonh), Yuvraj Singh Walia (yuvrajw), Luis Mario Flores Campos (itslm), Cesar Figueroa Socarras (cfigue09)

## Problem

We predict the dominant forest cover type (`Cover_Type`, 7 classes) of 30 m × 30 m cells in the Roosevelt National Forest (northern Colorado) using cartographic variables only: elevation, aspect, slope, distances to water, roads and fire points, hillshade, wilderness area and soil type. This is a multiclass classification problem with strong class imbalance, so we use macro F1 as our primary metric. A model like this could help forest managers estimate cover type in areas where field surveys are impractical.

## Environment setup

Requires [uv](https://docs.astral.sh/uv/). From the repository root:

    uv sync
    uv run jupyter lab

## Data

1. Download `covtype.csv` from Kaggle: https://www.kaggle.com/datasets/uciml/forest-cover-type-dataset (the UCI Covertype data with column headers; a free Kaggle account is required).
2. Save it as `data/raw/covtype.csv` (create the `data/raw/` folder if it does not exist).

Running the notebook creates `data/processed/` with:

- `train_full.csv` and `test.csv`: stratified 80/20 train/test split (`RANDOM_STATE = 123`)
- `train_subsample.csv`: stratified 50,000-row subsample of the training set, used for all model development in Milestones 1 and 2

The test set is not used for any evaluation until the end of Milestone 2. Data files are not committed to the repository.

## How to run

1. Complete the environment and data steps above.
2. In JupyterLab, open `notebooks/milestone1.ipynb`.
3. Run **Kernel → Restart Kernel and Run All Cells**.