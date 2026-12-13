# Semiconductor Manufacturing Defect Prediction

Predicting which semiconductor wafers will fail final quality testing, using 590
in-line sensor signals from a real chip production line (public SECOM dataset,
see [Data](#data)). The model is tuned for
**business cost**, not accuracy: a missed defect is assumed to cost 25 times more
than an unnecessary inspection.

**Stack:** Python, pandas, scikit-learn, imbalanced-learn, matplotlib

## Results at a glance

On a hold-out test set of 314 wafers that was not used for any modelling decision:

| Policy | Defects caught | False alarms | Total cost | Cost per wafer |
|---|---|---|---|---|
| **Selected model (Extra Trees, threshold 0.06)** | **20 of 21 (95 %)** | 178 | **EUR 40,600** | **EUR 129** |
| Same model, default threshold 0.50 | 1 of 21 | 1 | EUR 100,200 | EUR 319 |
| Random forest baseline (0.50) | 0 of 21 | 0 | EUR 105,000 | EUR 334 |
| Inspect every wafer | 21 of 21 | 293 | EUR 58,600 | EUR 187 |
| Inspect nothing | 0 of 21 | 0 | EUR 105,000 | EUR 334 |

- The tuned model cuts expected cost by **about 60 %** versus the default model setting and by **31 %** versus inspecting everything.
- ROC-AUC on the test set is 0.78 (baseline 0.74); average precision 0.27 (random guess 0.07).
- Honest limitation: to catch almost every defect the model still flags 61 % of good wafers for inspection. The sensor data only weakly separates the classes, which is typical for this dataset.

## Problem

In semiconductor manufacturing, hundreds of sensors monitor each wafer during
production. Only a small share of wafers fail the final functional test, but each
escaped defect is expensive. The goal is to flag likely failures early so they
can be inspected, while keeping unnecessary inspections low.

Data challenges:

- **Strong class imbalance:** 104 failures out of 1,567 wafers (6.6 %).
- **Many missing values:** 506 of 590 sensors have gaps, some above 90 %.
- **High dimensionality and noise:** constant sensors, extreme outliers, and few informative signals.

Assumed costs (per wafer):

| | Predicted pass | Predicted fail |
|---|---|---|
| **Actual pass** | 0 | EUR 200 (unnecessary inspection) |
| **Actual fail** | EUR 5,000 (escaped defect) | 0 |

## Approach

```mermaid
flowchart LR
    A[Raw data<br/>1,567 wafers x 590 sensors] --> B[Stratified split<br/>80 % train / 20 % test]
    B --> C[5-fold CV on training data]
    subgraph P [Pipeline, fitted on each training fold only]
        direction LR
        P1[Drop constant,<br/>duplicate and<br/>&gt;60 % missing sensors] --> P2[Cap outliers<br/>at 3 sigma]
        P2 --> P3[Robust scaling]
        P3 --> P4[KNN imputation]
        P4 --> P5[ANOVA feature<br/>selection k]
        P5 --> P6[Class weights<br/>or SMOTE]
        P6 --> P7[Classifier]
    end
    C --> P
    P --> D[Out-of-fold probabilities<br/>43 configurations]
    D --> E[Pick model and threshold<br/>with lowest total cost]
    E --> F[Refit on full training set<br/>score hold-out test once]
```

Key design decisions:

1. **No data leakage.** Every step that learns from data (sensor filtering, outlier bounds, scaling, imputation, feature selection, oversampling) is fitted inside each cross-validation fold. The test set is used exactly once, at the end.
2. **Scaling before KNN imputation,** so neighbour distances are not dominated by sensors with large units.
3. **Model selection by cost, not accuracy.** A model that predicts "pass" for every wafer is 93 % accurate and useless. Each configuration is scored by the total cost of its errors at its best threshold.
4. **Threshold tuning.** With rare positives, the default 0.50 threshold almost never flags a wafer. The threshold is chosen on out-of-fold training predictions, never on the test set.

Search space (43 configurations): Logistic Regression, Extra Trees, Gradient Boosting and a Random Forest baseline; 15, 30 or 60 selected sensors; no balancing, class weights or SMOTE.

## Exploratory analysis

<p>
<img src="figures/01_class_balance.png" width="48%">
<img src="figures/02_missing_values.png" width="48%">
</p>

The feature-cleaning steps reduce 590 sensors to 450 usable ones, and ANOVA F-test
selection keeps the 60 most informative:

<img src="figures/03_feature_reduction.png" width="65%">

## Model selection (cross-validation on training data)

<img src="figures/05_model_comparison.png" width="70%">

Extra Trees with class weights gave the lowest expected cost. Class weights worked
better than SMOTE oversampling here:

<img src="figures/04_imbalance_strategies.png" width="80%">

The cost curve shows why the threshold matters. Cost is lowest around 0.06 and
rises steeply towards the default 0.50:

<img src="figures/06_threshold_cost.png" width="70%">

## Final evaluation (hold-out test set)

<p>
<img src="figures/07_confusion_matrix_test.png" width="40%">
<img src="figures/09_top_sensors.png" width="50%">
</p>

<img src="figures/08_roc_pr_test.png" width="90%">

Cost per wafer on unseen data (EUR 129) is close to the cross-validation estimate
(EUR 144), so the selection procedure did not overfit.

## How to run

Requires Python 3.10 or newer.

```bash
git clone https://github.com/shaikfareeddev-cmd/ml-semiconductor-defect-prediction.git
cd ml-semiconductor-defect-prediction
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python scripts/download_data.py    # downloads the dataset from UCI into data/
python scripts/train_evaluate.py   # CV search + hold-out test (about 1-2 minutes)
python scripts/make_figures.py     # writes all charts to figures/
```

All random seeds are fixed, so the numbers above are reproducible.

## Project structure

```
├── scripts/
│   ├── download_data.py     # fetch the dataset from UCI
│   ├── train_evaluate.py    # model search, threshold tuning, final test
│   └── make_figures.py      # all charts in this README
├── src/defect_ml/
│   ├── data.py              # loading and train/test split
│   ├── preprocessing.py     # leakage-safe cleaning transformer
│   └── evaluation.py        # cost-based metrics and threshold search
├── results/                 # metrics.json, cv_search.csv, scores.npz
└── figures/
```

## Possible next steps

- Group-aware validation by production time, since the labels carry timestamps and process drift is likely.
- Probability calibration and a two-stage policy (auto-pass, auto-flag, manual review band).
- Gradient-boosted trees with native missing-value handling (for example LightGBM) as a comparison to KNN imputation.

## Data

Data source: SECOM dataset by M. McCann and A. Johnston, UCI Machine Learning Repository,
licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
https://archive.ics.uci.edu/dataset/179/secom. The data is not stored in this
repository; `scripts/download_data.py` fetches it.

Code licensed under MIT.
