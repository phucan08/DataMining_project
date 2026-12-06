"""RFM distribution and cluster-overview statistics for supplementary analysis (TODO Stage 7).

Read-only with respect to frozen artifacts: recomputes train RFM from data/processed/baskets.csv
with the same make_rfm used in preparation and only reads cluster assignments if present.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.preprocessing import make_rfm

RFM_COLUMNS = ["Recency", "Frequency", "Monetary"]


def load_train_rfm(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (train RFM profiles, all baskets) exactly as the preparation stage defines them."""
    baskets = pd.read_csv(root / "data/processed/baskets.csv", dtype={"InvoiceNo": "string", "CustomerID": "string"},
                          parse_dates=["InvoiceTimestamp"])
    policy = json.loads((root / "configs/cleaning_policy.json").read_text(encoding="utf-8"))
    # recalculate the RFM using make_rfm from preprocessing.py, which is the same function used in prepare_data.py
    rfm, _, _ = make_rfm(baskets, policy)
    return rfm, baskets


def box_stats(values, log1p: bool = True) -> dict:
    """Tukey box-plot statistics (1.5 x IQR whiskers), computed on the display scale.
    Also, IQR = q3 - q1, and outliers are values beyond the whiskers.
    With log1p=True the quartiles and whiskers are computed on log1p(values), which is the scale
    the figure draws; reported *_raw fields convert them back to original units.
    """
    raw = np.asarray(values, dtype=float)
    if raw.size == 0:
        raise ValueError("Cannot summarize an empty group.")
    if (raw < 0).any():
        raise ValueError("RFM values must be nonnegative.")
    #log1p scale is used for boxplots because RFM values are highly skewed, and log1p helps visualize the distribution better.
    scale = np.log1p(raw) if log1p else raw
    q1, median, q3 = np.quantile(scale, [0.25, 0.5, 0.75])
    iqr = q3 - q1
    inside = scale[(scale >= q1 - 1.5 * iqr) & (scale <= q3 + 1.5 * iqr)]
    low, high = float(inside.min()), float(inside.max())
    outliers = scale[(scale < low) | (scale > high)]
    back = np.expm1 if log1p else (lambda v: v)
    return {
        "n": int(raw.size), "scale": "log1p" if log1p else "raw",
        "q1": float(q1), "median": float(median), "q3": float(q3), "whisker_low": low, "whisker_high": high,
        "min": float(scale.min()), "max": float(scale.max()), "n_outliers": int(outliers.size),
        "q1_raw": float(back(q1)), "median_raw": float(back(median)), "q3_raw": float(back(q3)),
        "whisker_low_raw": float(back(low)), "whisker_high_raw": float(back(high)),
        "min_raw": float(raw.min()), "max_raw": float(raw.max()),
        "outliers": outliers,
    }


def attach_segments(rfm: pd.DataFrame, assignments: pd.DataFrame) -> pd.DataFrame:
    """Join frozen cluster labels to RFM profiles; every customer must match exactly once."""
    labels = assignments[["CustomerID", "Segment"]].astype({"CustomerID": "string"})
    if labels["CustomerID"].duplicated().any():
        raise ValueError("Cluster assignments contain duplicate CustomerIDs.")
    merged = rfm.merge(labels, on="CustomerID", how="left", validate="one_to_one")
    missing = int(merged["Segment"].isna().sum())
    extra = len(set(labels["CustomerID"]) - set(rfm["CustomerID"]))
    if missing or extra:
        raise ValueError(f"Assignments do not align with train RFM: {missing} unlabeled, {extra} unknown customers.")
    return merged


def cluster_overview(segmented: pd.DataFrame, baskets: pd.DataFrame) -> pd.DataFrame:
    """One row per segment: size, RFM medians/means, and share of identified train baskets and value."""
    train = baskets.loc[baskets["Split"].eq("train") & baskets["CustomerID"].notna(), ["CustomerID", "PurchaseValueMicroGBP"]]
    train = train.merge(segmented[["CustomerID", "Segment"]], on="CustomerID", how="inner")
    activity = train.groupby("Segment").agg(train_baskets=("CustomerID", "size"),
                                            gross_micro_gbp=("PurchaseValueMicroGBP", "sum"))
    profile = segmented.groupby("Segment").agg(
        customers=("CustomerID", "size"),
        median_recency=("Recency", "median"), median_frequency=("Frequency", "median"),
        median_monetary=("Monetary", "median"),
        mean_recency=("Recency", "mean"), mean_frequency=("Frequency", "mean"), mean_monetary=("Monetary", "mean"),
    ).join(activity)
    profile["customer_share"] = profile["customers"] / profile["customers"].sum()
    profile["train_basket_share"] = profile["train_baskets"] / profile["train_baskets"].sum()
    profile["gross_value_share"] = profile["gross_micro_gbp"] / profile["gross_micro_gbp"].sum()
    profile["gross_value_gbp"] = profile["gross_micro_gbp"] / 1_000_000
    return profile.drop(columns="gross_micro_gbp").reset_index()


def name_segments(rfm: pd.DataFrame, customer_ids, raw_labels) -> pd.DataFrame:
    """Turn arbitrary K-means cluster numbers into stable names.

    Weka numbers clusters arbitrarily, so names follow the project report's convention:
    Segment_1 has the highest median Monetary, Segment_2 the next, and so on.
    customer_ids and raw_labels must be row-aligned (the order of the features file Weka read).
    """
    labels = pd.DataFrame({"CustomerID": pd.array(list(customer_ids), dtype="string"), "raw_cluster": list(raw_labels)})
    if len(labels) != len(rfm) or labels["CustomerID"].duplicated().any():
        raise ValueError("Raw labels must cover every RFM customer exactly once.")
    merged = labels.merge(rfm[["CustomerID", "Monetary"]], on="CustomerID", how="inner", validate="one_to_one")
    if len(merged) != len(rfm):
        raise ValueError("Raw labels reference customers that are not in the train RFM table.")
    order = merged.groupby("raw_cluster")["Monetary"].median().sort_values(ascending=False).index
    names = {raw: f"Segment_{i + 1}" for i, raw in enumerate(order)}
    merged["Segment"] = merged["raw_cluster"].map(names)
    return merged[["CustomerID", "Segment", "raw_cluster"]].sort_values("CustomerID").reset_index(drop=True)


def compare_assignments(official: pd.DataFrame, rebuilt: pd.DataFrame) -> dict:
    """Customer-by-customer agreement between two label files (same names expected)."""
    a = official[["CustomerID", "Segment"]].astype({"CustomerID": "string"})
    b = rebuilt[["CustomerID", "Segment"]].astype({"CustomerID": "string"})
    merged = a.merge(b, on="CustomerID", how="outer", suffixes=("_official", "_rebuilt"), indicator=True)
    both = merged.loc[merged["_merge"].eq("both")]
    differ = both.loc[both["Segment_official"].ne(both["Segment_rebuilt"]), "CustomerID"].tolist()
    return {
        "customers_compared": len(both),
        "only_in_official": int(merged["_merge"].eq("left_only").sum()),
        "only_in_rebuilt": int(merged["_merge"].eq("right_only").sum()),
        "label_differences": len(differ),
        "identical": len(both) == len(merged) and not differ,
        "example_differences": differ[:10],
    }
