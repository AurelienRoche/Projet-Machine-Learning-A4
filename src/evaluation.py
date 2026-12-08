"""Shared evaluation protocol: same CV splits, metrics and statistical tests in every notebook."""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (average_precision_score, make_scorer, precision_score,
                             recall_score, f1_score, balanced_accuracy_score)
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate

from src.secom import SEED

# Stratified 5-fold CV repeated 3 times: 15 validation folds, identical for every model
CV = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
SCORING = {
    "AP": "average_precision",
    "Recall": "recall",
    "Precision": make_scorer(precision_score, zero_division=0),
    "F1": "f1",
    "Balanced acc.": "balanced_accuracy",
}


def cv_evaluate(model, X, y):
    """Scores of `model` on the 15 shared CV folds: {metric: array of 15 values}."""
    s = cross_validate(model, X, y, cv=CV, scoring=SCORING)
    return {m: s["test_" + m] for m in SCORING}


def grid_fold_scores(grid, metric="AP"):
    """The 15 fold scores of the best configuration of a GridSearchCV run with cv=CV."""
    i = grid.best_index_
    return {m: np.array([grid.cv_results_[f"split{k}_test_{m}"][i] for k in range(CV.get_n_splits())])
            for m in SCORING}


def summary_row(name, scores, ref=None, n_features=None):
    """One table row: mean ± std of each metric, and a paired test of AP against `ref`."""
    row = {"Model": name}
    row.update({m: f"{v.mean():.3f} ± {v.std():.3f}" for m, v in scores.items()})
    if ref is not None:
        diff, p = corrected_ttest(scores["AP"], ref["AP"])
        row["ΔAP vs ref"] = round(diff, 3)
        row["p (corrected t-test)"] = round(p, 3)
    if n_features is not None:
        row["n_features"] = n_features
    return row


def corrected_ttest(a, b, test_frac=0.2):
    """Nadeau & Bengio (2003) corrected resampled t-test on paired CV scores.

    CV folds share training samples, so the plain paired t-test underestimates
    the variance; the correction adds the term n_test / n_train.
    Returns (mean difference a - b, two-sided p-value).
    """
    d = np.asarray(a) - np.asarray(b)
    k = len(d)
    var = d.var(ddof=1)
    if var == 0:
        return d.mean(), 1.0
    t = d.mean() / np.sqrt((1 / k + test_frac / (1 - test_frac)) * var)
    return d.mean(), 2 * stats.t.sf(abs(t), df=k - 1)


def threshold_for_recall(y, proba, target=0.6):
    """Highest decision threshold whose recall on (y, proba) is at least `target`."""
    for t in np.sort(np.unique(proba))[::-1]:
        if recall_score(y, proba >= t) >= target:
            return t
    return proba.min()


def bootstrap_ci(y, proba, pred, n_boot=2000, seed=SEED):
    """95% bootstrap confidence intervals of test metrics (resampling the test samples)."""
    rng = np.random.RandomState(seed)
    y, proba, pred = np.asarray(y), np.asarray(proba), np.asarray(pred)
    metrics = {"AP": lambda i: average_precision_score(y[i], proba[i]),
               "Recall": lambda i: recall_score(y[i], pred[i]),
               "Precision": lambda i: precision_score(y[i], pred[i], zero_division=0),
               "Balanced acc.": lambda i: balanced_accuracy_score(y[i], pred[i])}
    all_idx = np.arange(len(y))
    boot = {m: [] for m in metrics}
    for _ in range(n_boot):
        i = rng.choice(all_idx, len(y), replace=True)
        if y[i].sum() == 0:
            continue
        for m, f in metrics.items():
            boot[m].append(f(i))
    return pd.DataFrame({m: {"value": f(all_idx), "CI low": np.percentile(boot[m], 2.5),
                             "CI high": np.percentile(boot[m], 97.5)} for m, f in metrics.items()}).T
