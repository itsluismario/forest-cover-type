# Predicting Forest Cover Type: A Machine Learning Project (UBC Master of Data Science)

**Team:** Jingnan Huang (`jaylonh`), Yuvraj Singh Walia (`yuvrajw`), Luis Mario Flores Campos (`itslm`), Cesar Figueroa Socarras (`cfigue09`)

## Problem & Final Result Summary

We predict the dominant forest cover type (`Cover_Type`, 7 classes) of 30 m × 30 m cells in the Roosevelt National Forest (northern Colorado) using cartographic variables only: elevation, aspect, slope, distances to water, roads and fire points, hillshade, wilderness area and soil type. Because the dataset is strongly imbalanced (~85% in Classes 1–2, <0.5% in Class 4), we use **Macro F1** (`f1_macro`) with 5-fold `StratifiedKFold` as our primary evaluation metric.

- **Final model:** Optuna-tuned `XGBClassifier` with engineered features (`Aspect_sin`, `Aspect_cos` replacing `Aspect`, `Distance_To_Hydrology`, `Elevation_Of_Water`), refitted on the full 464,809-row training set
- **5-fold CV Macro F1 (50,000-row training subsample):** `0.849 ± 0.008` (Accuracy: `0.908 ± 0.002`)
- **Held-out Test Score (116,203 rows, evaluated once in Section 15):** **Macro F1 = `0.950`**, **Accuracy = `0.973`**

## Environment Setup

Requires [uv](https://docs.astral.sh/uv/) and Python `>=3.14`. All Milestone 1 and Milestone 2 dependencies (`altair`, `jupyterlab`, `matplotlib`, `numpy`, `optuna`, `pandas`, `scikit-learn`, `shap`, `xgboost`) are pinned in `pyproject.toml` and `uv.lock`.

From the repository root:

```bash
uv sync --locked
uv run jupyter lab
```

## Data

1. Download `covtype.csv` from Kaggle: https://www.kaggle.com/datasets/uciml/forest-cover-type-dataset (the UCI Covertype data with column headers; a free Kaggle account is required).
2. Save it as `data/raw/covtype.csv` (create the `data/raw/` folder if it does not exist).

Running the notebooks creates `data/processed/` with:

- `train_full.csv` (464,809 rows) and `test.csv` (116,203 rows): stratified 80/20 train/test split (`RANDOM_STATE = 123`)
- `train_subsample.csv`: stratified 50,000-row subsample of the training set, used for all model development and cross-validation in Milestones 1 and 2

The test set remains locked until Section 15 of `notebooks/milestone2.ipynb`. Raw and processed data files are excluded via `.gitignore` and are not committed to the repository.

## How to Run

1. Complete the environment setup and data steps above.
2. In JupyterLab, open `notebooks/milestone2.ipynb` (or `notebooks/milestone1.ipynb` for Milestone 1 only).
3. Run **Kernel → Restart Kernel and Run All Cells**.

### Approximate Runtimes (`notebooks/milestone2.ipynb`)

- **Sections 1–12 (EDA, Milestone 1 models, feature engineering/selection, default XGBoost):** ~2–3 minutes
- **Section 13 (Optuna hyperparameter tuning on 50,000 rows):** **~26 minutes total** (~3 minutes for the 5-trial initial study + ~23 minutes for the 20-trial refined study)
- **Sections 14–16 (SHAP explanations on 1,000 rows, full-train refit, and test evaluation):** ~1–2 minutes
