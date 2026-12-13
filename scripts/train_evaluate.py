"""Model selection with 5-fold cross-validation, then one final hold-out test.

Steps
1. Stratified 80/20 split. The 20 % test set is locked until the very end.
2. Inside each of 5 training folds: clean, scale, impute and select features
   using that fold's training rows only, so nothing leaks from validation rows.
3. Every candidate (model x number of sensors x imbalance strategy) produces
   out-of-fold defect probabilities for all training wafers.
4. For each candidate, the decision threshold with the lowest total cost is
   found. The cheapest candidate wins.
5. The winner is refit on the whole training set and scored once on the test set.

Outputs go to results/ and are used by make_figures.py.
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.ensemble import (
    ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier,
)
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from defect_ml.data import RANDOM_STATE, load_secom, split  # noqa: E402
from defect_ml.evaluation import best_threshold, defect_scores, evaluate  # noqa: E402
from defect_ml.preprocessing import build_preprocessing  # noqa: E402

RESULTS = ROOT / "results"
K_VALUES = (15, 30, 60)
warnings.filterwarnings("ignore", category=RuntimeWarning)


def candidate_grid() -> dict:
    """name -> (family, estimator, k, balancing); balancing in none/weights/smote."""
    rs = RANDOM_STATE
    grid = {
        "Random forest baseline": (
            "Random forest (baseline)",
            RandomForestClassifier(n_estimators=100, random_state=rs, n_jobs=-1),
            "all", "none",
        )
    }
    for k in K_VALUES:
        for c in (0.03, 0.3, 3.0):
            grid[f"LogReg C={c} k={k} weights"] = (
                "Logistic regression",
                LogisticRegression(C=c, class_weight="balanced", max_iter=3000),
                k, "weights",
            )
            grid[f"LogReg C={c} k={k} SMOTE"] = (
                "Logistic regression",
                LogisticRegression(C=c, max_iter=3000), k, "smote",
            )
        for leaf in (2, 6):
            for balancing in ("none", "weights", "smote"):
                grid[f"ExtraTrees leaf={leaf} k={k} {balancing}"] = (
                    "Extra trees",
                    ExtraTreesClassifier(
                        n_estimators=200, min_samples_leaf=leaf,
                        class_weight="balanced" if balancing == "weights" else None,
                        random_state=rs, n_jobs=-1,
                    ),
                    k, balancing,
                )
        for balancing in ("none", "smote"):
            grid[f"GradBoost k={k} {balancing}"] = (
                "Gradient boosting",
                GradientBoostingClassifier(
                    n_estimators=150, learning_rate=0.05, max_depth=2,
                    random_state=rs,
                ),
                k, balancing,
            )
    return grid


def cross_validated_scores(X_train, y_train, grid, cv) -> dict:
    """Out-of-fold defect probabilities for every candidate.

    Preprocessing and feature selection are fitted once per fold and shared by
    all candidates of that fold, which keeps the search fast and leakage-free.
    """
    oof = {name: np.empty(len(y_train)) for name in grid}
    for fold, (fit_rows, val_rows) in enumerate(cv.split(X_train, y_train), 1):
        print(f"  fold {fold}/5")
        y_fit = y_train.iloc[fit_rows]
        prep = build_preprocessing()
        fit_data = prep.fit_transform(X_train.iloc[fit_rows])
        val_data = prep.transform(X_train.iloc[val_rows])

        cache = {}
        for k in (*K_VALUES, "all"):
            selector = SelectKBest(f_classif, k=k).fit(fit_data, y_fit)
            sel_fit, sel_val = selector.transform(fit_data), selector.transform(val_data)
            cache[k, "none"] = cache[k, "weights"] = (sel_fit, y_fit, sel_val)
            if k != "all":
                bal_fit, bal_y = SMOTE(random_state=RANDOM_STATE).fit_resample(sel_fit, y_fit)
                cache[k, "smote"] = (bal_fit, bal_y, sel_val)

        for name, (_, model, k, balancing) in grid.items():
            data_fit, target, data_val = cache[k, balancing]
            fitted = clone(model).fit(data_fit, target)
            oof[name][val_rows] = defect_scores(fitted, data_val)
    return oof


def final_pipeline(model, k, balancing) -> Pipeline:
    return Pipeline([
        *build_preprocessing().steps,
        ("select", SelectKBest(f_classif, k=k)),
        ("balance", SMOTE(random_state=RANDOM_STATE) if balancing == "smote" else "passthrough"),
        ("model", clone(model)),
    ])


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    X, y = load_secom()
    X_train, X_test, y_train, y_test = split(X, y)
    print(f"Training wafers: {len(y_train)}  |  Hold-out test wafers: {len(y_test)}")

    grid = candidate_grid()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    print(f"Cross-validating {len(grid)} candidate configurations ...")
    with threadpool_limits(limits=2):
        oof = cross_validated_scores(X_train, y_train, grid, cv)

    rows = []
    for name, (family, _, k, balancing) in grid.items():
        best = best_threshold(y_train, oof[name])
        rows.append({
            "candidate": name, "family": family, "k": k, "balancing": balancing,
            "roc_auc": round(roc_auc_score(y_train, oof[name]), 4),
            "pr_auc": round(average_precision_score(y_train, oof[name]), 4),
            **best,
        })
    search = pd.DataFrame(rows).sort_values(["cost_eur", "recall"], ascending=[True, False])
    search.to_csv(RESULTS / "cv_search.csv", index=False)

    winner = search.iloc[0]
    name, threshold = winner["candidate"], float(winner["threshold"])
    print(f"\nSelected on training CV: {name} at threshold {threshold:.2f}")

    _, model, k, balancing = grid[name]
    pipe = final_pipeline(model, k, balancing)
    baseline = final_pipeline(grid["Random forest baseline"][1], "all", "none")
    with threadpool_limits(limits=2):
        pipe.fit(X_train, y_train)
        baseline.fit(X_train, y_train)
    test_scores = defect_scores(pipe, X_test)
    baseline_scores = defect_scores(baseline, X_test)

    test = {
        "Selected model (tuned threshold)": evaluate(y_test, test_scores, threshold),
        "Selected model (threshold 0.50)": evaluate(y_test, test_scores, 0.50),
        "Random forest baseline (0.50)": evaluate(y_test, baseline_scores, 0.50),
        "Always pass (no inspection)": evaluate(y_test, np.zeros(len(y_test)), 0.5),
        "Always flag (inspect everything)": evaluate(y_test, np.ones(len(y_test)), 0.5),
    }
    for key in ("Selected model (tuned threshold)", "Random forest baseline (0.50)"):
        s = test_scores if key.startswith("Selected") else baseline_scores
        test[key]["roc_auc"] = round(roc_auc_score(y_test, s), 4)
        test[key]["pr_auc"] = round(average_precision_score(y_test, s), 4)

    cleaner = pipe.named_steps["secomcleaner"]
    selected_mask = pipe.named_steps["select"].get_support()
    selected = np.array(cleaner.columns_)[selected_mask]
    importances = getattr(pipe.named_steps["model"], "feature_importances_", None)
    if importances is None:
        importances = np.abs(pipe.named_steps["model"].coef_[0])
    top_sensors = (
        pd.Series(importances, index=selected).sort_values(ascending=False).head(15)
    )

    summary = {
        "n_train": int(len(y_train)), "n_test": int(len(y_test)),
        "selected_candidate": name, "family": winner["family"],
        "k": int(k) if k != "all" else k, "balancing": balancing,
        "threshold": threshold,
        "cv_out_of_fold": search.iloc[0].to_dict(),
        "feature_reduction": {
            "raw sensors": cleaner.n_input_,
            "after removing constant sensors": cleaner.n_after_constant_,
            "after removing duplicate sensors": cleaner.n_after_duplicates_,
            "after removing sensors >60% missing": cleaner.n_after_missing_,
            "after ANOVA selection": int(selected_mask.sum()),
        },
        "top_sensors": {s: round(float(v), 4) for s, v in top_sensors.items()},
        "test": test,
    }
    (RESULTS / "metrics.json").write_text(json.dumps(summary, indent=2, default=str))
    np.savez(
        RESULTS / "scores.npz",
        y_train=y_train.to_numpy(), y_test=y_test.to_numpy(),
        oof_selected=oof[name], test_selected=test_scores, test_baseline=baseline_scores,
    )

    print("\nHold-out test results")
    print(pd.DataFrame(test).T[
        ["threshold", "tp", "fn", "fp", "tn", "recall", "specificity", "cost_eur"]
    ].to_string())


if __name__ == "__main__":
    main()
