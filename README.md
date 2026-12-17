# Random Forest and XGBoost on a Diabetes Screening Dataset

Comparative machine learning project. Project framing: **Clinical decision support**. Two notebooks are provided — one developed with ChatGPT and one developed with Claude — so that the two generative-AI tools can be directly compared on the same workflow.

## Author

- **Name:** Naga Krishna Pokala
- **Student ID:** 25024433
- **Module:** MLNN Individual Assignment, 2026A
- **Repository:** `https://github.com/nagakrishnapokala/MLNN-diabetes-classification`

## Repository contents

| File | Description |
|------|-------------|
| `25024433_Naga_Krishna_Pokala_chatgpt_code.ipynb` | Notebook developed through a ChatGPT session |
| `25024433_Naga_Krishna_Pokala_claude.ipynb` | Notebook developed through a Claude session |
| `data/MLNN_assignment_data_2026A.xlsx` | The dataset shared by both notebooks |
| `report/report_25024433_Naga_Krishna_Pokala.docx` | Final written report (6 pages) |
| `report/report_25024433_Naga_Krishna_Pokala.pdf` | PDF export of the report |
| `requirements.txt` | Python dependencies |
| `README.md` | This document |

## Pipeline summary

Both notebooks follow the same pipeline shape so their outputs can be compared directly:

1. **Load** the Excel file and normalise column names.
2. **Audit** every column for dtype, missing count, unique count and example string values.
3. **Clean** the data: parse unit-tagged strings (`mg/dL`, `mmHg`, `kg/m2`), comma decimals, quoted numerics; map ten outcome-label variants into a single binary target; treat biologically impossible zeros in glucose, blood pressure, skin thickness, insulin and BMI as missing; drop rows only when the outcome label cannot be recovered.
4. **Impute** remaining missing predictor values with **Multiple Imputation by Chained Equations (MICE)** using a Bayesian ridge estimator. **Critically, the imputer lives inside a scikit-learn Pipeline** so that it is refitted on every cross-validation training fold — no test-fold information leaks into the imputation model.
5. **Explore** with three plots: outcome class balance, feature distributions by class, and a pairwise correlation heatmap.
6. **Baseline** Random Forest and XGBoost at two train-test split fractions (**85/15** and **65/35**), stratified on the outcome, with `random_state=41`.
7. **Tune** both models with `RandomizedSearchCV` — **100 iterations**, **5-fold StratifiedKFold**, scored on **macro-averaged F1**. Search spaces cover wide ranges, including log-uniform priors on XGBoost learning rate and L2 regularisation and a `class_weight` axis for Random Forest.
8. **Evaluate** the tuned models on each held-out test fold, reporting accuracy, macro-averaged precision, recall and F1, ROC AUC, balanced accuracy, MCC, sensitivity and specificity.
9. **Diagnose** with confusion matrices (row-wise percentages), ROC curves, learning curves (Random Forest OOB vs trees, XGBoost log-loss vs rounds), permutation feature importance against macro F1 on the held-out test fold, a per-class classification report, and a 2000-replicate **bootstrap 95% confidence interval** around the winner's test macro F1.

## Headline metric

**Macro-averaged F1** is the headline metric because it weights the minority diabetes-positive class equally with the majority diabetes-negative class, which is appropriate for an imbalanced clinical screening task. A majority-only classifier would already score about 65% accuracy, so accuracy alone would be misleading. Sensitivity, specificity and ROC AUC are reported alongside so that the clinical trade-off between missed cases and false alarms is visible.

## Headline results on the primary 85/15 held-out test fold

| Build | Winning model | Macro F1 | 95% bootstrap CI | Sensitivity | Specificity |
|---|---|---|---|---|---|
| ChatGPT | XGBoost | 0.719 | 0.627 – 0.803 | 0.585 | 0.842 |
| Claude  | Random Forest | 0.715 | 0.625 – 0.796 | 0.700 | 0.750 |

The two tools disagree narrowly on macro F1 — both winners fall inside the same bootstrap interval. The clinically preferable winner is **Claude's Random Forest** because its sensitivity is 12.5 percentage points higher than ChatGPT's XGBoost, and in a screening context a missed positive case carries more cost than a false alarm.

## Running the notebooks

### In Google Colab

- **ChatGPT notebook:** `https://colab.research.google.com/github/nagakrishnapokala/MLNN-diabetes-classification/blob/main/25024433_Naga_Krishna_Pokala_chatgpt_code.ipynb`
- **Claude notebook:** `https://colab.research.google.com/github/nagakrishnapokala/MLNN-diabetes-classification/blob/main/25024433_Naga_Krishna_Pokala_claude.ipynb`

Once the notebook is open, upload `data/MLNN_assignment_data_2026A.xlsx` into the Colab session root, or clone the whole repository with `!git clone` and move the file beside the notebook. Each notebook starts with a tiny installer that pulls in any missing packages.

### Locally

Python 3.10 or newer is required.

```bash
git clone https://github.com/nagakrishnapokala/MLNN-diabetes-classification.git
cd MLNN-diabetes-classification
pip install -r requirements.txt
jupyter notebook
```

Place `MLNN_assignment_data_2026A.xlsx` either next to the notebook or inside a `data/` folder; both notebooks probe a short list of candidate paths and will find it in either location.

### On Kaggle

Upload the notebook and the dataset. The install cell and the data-path probing work without edits.

## Reproducibility

The random seed used across the project is **41**. Both notebooks use the same seed. Macro F1 is the chosen headline metric.

## Notes on the two builds

| Aspect | ChatGPT build | Claude build |
|---|---|---|
| Section numbering | Numeric (1, 2, 3, …) | Lettered (A, B, C, …) |
| Cleaning function | Returns a missing-value summary | Returns a detailed log dictionary, removes 8 exact duplicates |
| Search-space definition | Two explicit search blocks | Dict-driven loop with CV standard deviation reporting |
| Winner on 85/15 | XGBoost | Random Forest |
| Clinical sensitivity on winner | 0.585 | 0.700 |

Both builds are leakage-safe, use 100-iteration RandomizedSearchCV with 5-fold stratified CV, and produce the same set of nine evaluation metrics, nine figures and a bootstrap CI.

## Licence

Submitted for academic assessment; dataset belongs to its originators.
