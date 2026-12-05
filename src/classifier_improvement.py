"""Step 3 improvement experiments for the repurchase classifier: design, statistics and selection rule.

Everything that decides the outcome is fixed here before the runs:
  * configurations: each method on RFM, on RFM plus one feature group, on all features, and cluster-then-classify
    (one model per K-means segment, RFM features);
  * 10 x 10-fold repeated stratified CV on the train snapshot, the same folds for every configuration;
  * primary metric AUC of the positive class; accuracy and F1 are reported too;
  * paired comparisons with the corrected resampled t-test (Nadeau & Bengio, 2003; the test in Weka's Experimenter),
    Holm-adjusted within each family of comparisons;
  * the improved model is the configuration with the highest mean CV AUC; the later snapshot is a check only.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

IMPROVE = {"folds": 10, "repeats": 10, "seed": 42, "metric": "auc", "alpha": 0.05, "segment_min_instances": 30}

GROUPS = {
    "rfm": ["recency_days", "frequency", "monetary_gbp"],
    "activity": ["tenure_days", "invoices_last_90d", "mean_days_between_invoices"],
    "basket": ["avg_basket_value_gbp", "avg_basket_products", "distinct_products"],
    "country": ["is_uk"],
    "segment": ["segment"],
}
FEATURES = {
    "rfm": GROUPS["rfm"],
    "rfm+activity": GROUPS["rfm"] + GROUPS["activity"],
    "rfm+basket": GROUPS["rfm"] + GROUPS["basket"],
    "rfm+country": GROUPS["rfm"] + GROUPS["country"],
    "rfm+segment": GROUPS["rfm"] + GROUPS["segment"],
    "full": [name for group in GROUPS.values() for name in group],
}
METHODS = ["DECISIONTREE", "NAIVEBAYES", "RANDOMFOREST"]
INITIAL = ("DECISIONTREE", "rfm")  # the Step 2 model


def configurations() -> list[dict]:
    rows = [{"config": "BASELINE|rfm", "method": "BASELINE", "features": "rfm", "family": "baseline"}]
    for method in METHODS:
        for features in FEATURES:
            rows.append({"config": f"{method}|{features}", "method": method, "features": features,
                         "family": "features"})
        rows.append({"config": f"SEGMENTED_{method}|rfm", "method": f"SEGMENTED_{method}", "features": "rfm",
                     "family": "clustering"})
    return rows


def comparisons() -> list[dict]:
    """(candidate, reference, family): candidate - reference is the reported difference."""
    rows = []
    for method in METHODS:
        for features in FEATURES:
            if features != "rfm":
                rows.append({"family": "features", "candidate": f"{method}|{features}", "reference": f"{method}|rfm"})
        rows.append({"family": "clustering", "candidate": f"SEGMENTED_{method}|rfm", "reference": f"{method}|rfm"})
    for features in ["rfm", "full"]:
        for candidate, reference in [("NAIVEBAYES", "DECISIONTREE"), ("RANDOMFOREST", "DECISIONTREE"),
                                     ("RANDOMFOREST", "NAIVEBAYES")]:
            rows.append({"family": "algorithms", "candidate": f"{candidate}|{features}", "reference": f"{reference}|{features}"})
    return rows


# --- Student t distribution without scipy ------------------------------------------------------------------------
def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the regularized incomplete beta (modified Lentz)."""
    tiny = 1e-300
    c, d = 1.0, 1.0 - (a + b) * x / (a + 1.0)
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        for numerator in (m * (b - m) * x / ((a + m2 - 1) * (a + m2)),
                          -(a + m) * (a + b + m) * x / ((a + m2) * (a + m2 + 1))):
            d = 1.0 + numerator * d
            d = 1.0 / (d if abs(d) > tiny else tiny)
            c = 1.0 + numerator / c
            c = c if abs(c) > tiny else tiny
            h *= d * c
        if abs(d * c - 1.0) < 1e-14:
            break
    return h


def betainc(a: float, b: float, x: float) -> float:
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1) / (a + b + 2):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1 - x) / b


def t_two_sided_p(t: float, df: float) -> float:
    return betainc(df / 2, 0.5, df / (df + t * t))


def t_quantile(probability: float, df: float) -> float:
    """Upper quantile: q with P(T <= q) = probability, for probability > 0.5 (bisection)."""
    low, high = 0.0, 1000.0
    for _ in range(200):
        mid = (low + high) / 2
        if 1 - t_two_sided_p(mid, df) / 2 < probability:
            low = mid
        else:
            high = mid
    return (low + high) / 2


# --- corrected resampled t-test --------------------------------------------------------------------------------
def corrected_t(differences: np.ndarray, test_train_ratio: float, alpha: float = 0.05) -> dict:
    """Nadeau & Bengio (2003): variance of the mean difference inflated by (1/k + n_test/n_train) for overlapping
    training sets in repeated CV; df = k - 1."""
    d = np.asarray(differences, dtype=float)
    k = len(d)
    mean = float(d.mean())
    variance = float(d.var(ddof=1))
    scale = math.sqrt((1 / k + test_train_ratio) * variance)
    if scale == 0:
        t, p = (0.0, 1.0) if mean == 0 else (math.copysign(math.inf, mean), 0.0)
    else:
        t = mean / scale
        p = t_two_sided_p(t, k - 1)
    half = t_quantile(1 - alpha / 2, k - 1) * scale
    return {"mean_difference": mean, "t": t, "p": p, "ci_low": mean - half, "ci_high": mean + half, "runs": k}


def holm(p_values) -> np.ndarray:
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(p) - rank) * p[index])
        adjusted[index] = min(1.0, running)
    return adjusted


def summarize(folds: pd.DataFrame, test_train_ratio: float, alpha: float = 0.05) -> pd.DataFrame:
    """Mean per configuration over all repeats and folds, with a corrected 95% interval for mean AUC and accuracy."""
    rows = []
    for config, part in folds.groupby("config", sort=False):
        row = {"config": config, "runs": len(part)}
        for metric in ["accuracy", "precision", "recall", "f1", "auc", "build_ms", "predict_ms"]:
            row[metric] = float(part[metric].mean())
        for metric in ["auc", "accuracy"]:
            interval = corrected_t(part[metric].to_numpy(), test_train_ratio, alpha)
            row[f"{metric}_ci_low"], row[f"{metric}_ci_high"] = interval["ci_low"], interval["ci_high"]
        rows.append(row)
    return pd.DataFrame(rows)


def compare(folds: pd.DataFrame, plan: list[dict], test_train_ratio: float, alpha: float = 0.05) -> pd.DataFrame:
    """Paired by (repeat, fold): every configuration used the same folds."""
    keyed = folds.set_index(["config", "repeat", "fold"])
    rows = []
    for item in plan:
        a = keyed.loc[item["candidate"]].sort_index()
        b = keyed.loc[item["reference"]].sort_index()
        if not a.index.equals(b.index):
            raise ValueError(f"{item['candidate']} and {item['reference']} were not run on the same folds.")
        row = dict(item)
        for metric in ["auc", "accuracy", "f1"]:
            result = corrected_t(a[metric].to_numpy() - b[metric].to_numpy(), test_train_ratio, alpha)
            row.update({f"{metric}_{key}": value for key, value in result.items() if key != "runs"})
        rows.append(row)
    table = pd.DataFrame(rows)
    for metric in ["auc", "accuracy", "f1"]:
        table[f"{metric}_p_holm"] = np.nan
        for family, index in table.groupby("family").groups.items():
            table.loc[index, f"{metric}_p_holm"] = holm(table.loc[index, f"{metric}_p"])
    table["auc_significant"] = table["auc_p_holm"] < alpha
    return table


def select(summary: pd.DataFrame) -> str:
    """Highest mean CV AUC among non-baseline configurations; ties broken by lower build time."""
    candidates = summary.loc[~summary["config"].str.startswith("BASELINE")]
    best = candidates.sort_values(["auc", "build_ms"], ascending=[False, True]).iloc[0]
    return str(best["config"])
