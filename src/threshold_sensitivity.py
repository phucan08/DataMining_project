"""Threshold sensitivity of the global rules (TODO Stage 6: "threshold-sensitivity figures").

Post-hoc and descriptive. It shows how the rule count and validation HitRate@5 respond to support, confidence and
rule length around the selected configuration. It never reselects the model, and it never touches test.

The key fact used here: a rule mined at support s is exactly a rule in a lower-support pool whose joint count is at
least ceil(s * N). So one FP-Growth pool at the lowest support gives every higher-support rule set without re-mining.
The script checks this against direct Weka runs at the protocol supports.
"""
from __future__ import annotations

import itertools
import math

import pandas as pd

from src.model_metrics import completion_metrics

SENSITIVITY = {
    # Exploratory floor below the protocol grid (1% / 2% / 5%). At 0.3% unbounded FP-Growth runs out of 4 GB, so the
    # pool is mined bounded at 3 items (same <= 3-item rules). At 0.2% the pool has 2.15M rules and its count floor (23)
    # is almost the protocol's absolute minimum of 20, so 0.3% is the lowest support that still means something.
    "floor_support": 0.003,
    "support_sweep": [0.003, 0.0035, 0.004, 0.0045, 0.005, 0.006, 0.007, 0.008, 0.009, 0.01, 0.0125, 0.015, 0.0175,
                      0.02, 0.025, 0.03, 0.04, 0.05],
    "confidence_sweep": [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9],
    "max_lens": [2, 3],
    # Inner check inside train only: fit on Dec 2010 - May 2011, score on Jun - Jul 2011 (two months, like validation).
    "inner_cutoff": "2011-06-01",
}


def inner_split(baskets: pd.DataFrame, grouped: dict, cutoff: str = SENSITIVITY["inner_cutoff"]) -> dict:
    """Split train baskets by time into inner-train and inner-holdout. Never reads validation or test rows."""
    train = baskets.loc[baskets["Split"].eq("train")].copy()
    stamp = pd.to_datetime(train["InvoiceTimestamp"])
    out = {}
    for name, mask in [("inner_train", stamp < pd.Timestamp(cutoff)), ("inner_holdout", stamp >= pd.Timestamp(cutoff))]:
        ids = train.loc[mask].sort_values("InvoiceNo")["InvoiceNo"].tolist()
        out[name] = {"ids": ids, "transactions": [grouped[invoice] for invoice in ids]}
    return out


def transactions_text(transactions, codes: list[str]) -> str:
    """WekaExperimentBridge input: one basket per line, space-separated indices into product_codes.txt."""
    index = {code: i for i, code in enumerate(codes)}
    return "\n".join(" ".join(str(i) for i in sorted(index[c] for c in items)) for items in transactions) + "\n"


def minimum_count(support: float, n_transactions: int) -> int:
    """Same integer threshold as the Weka bridge and score_experiments.py: ceil(support * N)."""
    return max(1, math.ceil(support * n_transactions - 1e-10))


def rules_at_support(pool: pd.DataFrame, support: float) -> pd.DataFrame:
    """Rules a direct mining run at `support` would return, taken from a lower-support pool.

    The pool must declare the support it was mined at in pool.attrs["mined_support"] (see with_mined_support).
    """
    mined = pool.attrs.get("mined_support")
    if mined is None:
        raise ValueError("Pool has no attrs['mined_support']; set it with with_mined_support().")
    if support < mined - 1e-12:
        raise ValueError(f"Pool was mined at support {mined}; it cannot give the rules for support {support}.")
    return pool.loc[pool["count_ab"].ge(minimum_count(support, int(pool["n_transactions"].iloc[0])))]


def with_mined_support(pool: pd.DataFrame, support: float) -> pd.DataFrame:
    pool.attrs["mined_support"] = support
    return pool


def filter_rules(frame: pd.DataFrame, max_len: int, confidence: float, protocol: dict) -> pd.DataFrame:
    """The protocol filter from score_experiments.select_rules (one consequent item, lift and count floors)."""
    rule = protocol["rules"]
    return frame.loc[(frame["max_len"] <= max_len) & frame["B"].map(len).eq(1)
                     & (frame["confidence"] >= confidence - 1e-12) & (frame["lift"] >= rule["minimum_lift"])
                     & (frame["count_ab"] >= rule["minimum_absolute_count"])]


def score_configs(pool: pd.DataFrame, configs, cases, popular, protocol: dict) -> pd.DataFrame:
    """Validation HitRate@5, coverage and rule count for each (support, max_len, confidence)."""
    k = protocol["rules"]["recommendation_k"]
    n = int(pool["n_transactions"].iloc[0])
    rows = []
    for support, max_len, confidence in configs:
        rules = filter_rules(rules_at_support(pool, support), max_len, confidence, protocol)
        metrics = completion_metrics(cases, rules, popular, k)
        rows.append({"min_support": support, "minimum_count": minimum_count(support, n), "max_len": max_len,
                     "min_confidence": confidence, "rule_count": len(rules), **metrics})
    return pd.DataFrame(rows)


def protocol_grid(pool: pd.DataFrame, cases, popular, protocol: dict) -> pd.DataFrame:
    """The 18 protocol configurations, ranked with the documented tie-break."""
    rule = protocol["rules"]
    configs = itertools.product(rule["requested_min_support_grid"], rule["reported_max_itemset_length_grid"],
                                rule["confidence_grid"])
    scores = score_configs(pool, configs, cases, popular, protocol)
    return scores.sort_values(["hit_rate_at_5", "rule_count", "max_len", "min_support", "min_confidence"],
                              ascending=[False, True, True, False, False]).reset_index(drop=True)


def sweeps(pool: pd.DataFrame, cases, popular, protocol: dict, selected: dict, settings: dict = SENSITIVITY) -> pd.DataFrame:
    """Vary one threshold at a time around the selected configuration, for each rule length."""
    configs = []
    for max_len in settings["max_lens"]:
        configs += [("support", (s, max_len, selected["min_confidence"])) for s in settings["support_sweep"]]
        configs += [("confidence", (selected["min_support"], max_len, c)) for c in settings["confidence_sweep"]]
    scores = score_configs(pool, [config for _, config in configs], cases, popular, protocol)
    scores.insert(0, "varied", [name for name, _ in configs])
    in_grid = (scores["min_support"].isin(protocol["rules"]["requested_min_support_grid"])
               & scores["min_confidence"].isin(protocol["rules"]["confidence_grid"]))
    scores["in_protocol_grid"] = in_grid
    return scores


def plateau(curve: pd.DataFrame, column: str, best_hits: int, tolerance_hits: int) -> tuple[float, float]:
    """Range of `column` whose hits stay within `tolerance_hits` of `best_hits`."""
    near = curve.loc[curve["hits"].ge(best_hits - tolerance_hits), column]
    return float(near.min()), float(near.max())
