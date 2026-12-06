"""Global versus segment rules (TODO Stage 7: "Compare common/group-specific rules and confidence/lift differences
with sufficient evidence").

Descriptive. Uses train and validation only, never test, and changes no model.
The thresholds below are stated before looking at the results.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from src.model_metrics import bitsets, item_count, recommend

COMPARE = {
    "minimum_antecedent_baskets": 30,   # per segment in train; enough for a normal-approximation test of confidence
    "false_discovery_rate": 0.05,       # Benjamini-Hochberg across all rules tested
    "minimum_validation_antecedent": 10,  # per segment, to check the direction of a difference in validation
}
SEGMENTS = ["Segment_1", "Segment_2"]


def membership(rules_by_group: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per distinct rule across groups, with an in_<group> flag per group."""
    keys = {name: set(zip(rules["antecedent"].astype(str), rules["consequent"].astype(str)))
            for name, rules in rules_by_group.items()}
    union = sorted(set().union(*keys.values()))
    table = pd.DataFrame(union, columns=["antecedent", "consequent"])
    for name, members in keys.items():
        table[f"in_{name}"] = [key in members for key in union]
    return table


def overlap_summary(table: pd.DataFrame, groups: list[str]) -> pd.DataFrame:
    """Counts for every combination of groups that selected a rule."""
    flags = table[[f"in_{g}" for g in groups]]
    pattern = flags.apply(lambda row: " + ".join(g for g, on in zip(groups, row) if on), axis=1)
    return pattern.value_counts().rename_axis("selected_in").reset_index(name="rules")


def add_counts(table: pd.DataFrame, transactions: list[set[str]], prefix: str) -> pd.DataFrame:
    """Recount every rule in a basket set: <prefix>_count_a/_count_b/_count_ab/_n, _confidence, _lift."""
    index = bitsets(transactions)
    n = len(transactions)
    a = table["antecedent"].str.split("|")
    b = table["consequent"].str.split("|")
    out = table.copy()
    out[f"{prefix}_count_a"] = [item_count(x, index) for x in a]
    out[f"{prefix}_count_b"] = [item_count(x, index) for x in b]
    out[f"{prefix}_count_ab"] = [item_count(x + y, index) for x, y in zip(a, b)]
    out[f"{prefix}_n"] = n
    out[f"{prefix}_confidence"] = out[f"{prefix}_count_ab"] / out[f"{prefix}_count_a"].replace(0, np.nan)
    out[f"{prefix}_lift"] = out[f"{prefix}_confidence"] / (out[f"{prefix}_count_b"].replace(0, np.nan) / n)
    return out


def two_proportion_p(x1, n1, x2, n2) -> np.ndarray:
    """Two-sided p-value of the pooled two-proportion z test, vectorised."""
    x1, n1, x2, n2 = (np.asarray(v, dtype=float) for v in (x1, n1, x2, n2))
    pooled = (x1 + x2) / (n1 + n2)
    se = np.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(se > 0, (x1 / n1 - x2 / n2) / se, 0.0)
    return np.array([math.erfc(abs(v) / math.sqrt(2)) for v in z])


def bh_adjust(p_values) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (q-values)."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    if m == 0:
        return p
    order = np.argsort(p)
    ranked = p[order] * m / np.arange(1, m + 1)
    adjusted = np.minimum(np.minimum.accumulate(ranked[::-1])[::-1], 1.0)
    out = np.empty(m)
    out[order] = adjusted
    return out


def compare_confidence(table: pd.DataFrame, settings: dict = COMPARE) -> pd.DataFrame:
    """Test Segment_1 vs Segment_2 train confidence where both antecedents are common enough; check direction in validation."""
    s1, s2 = SEGMENTS
    minimum = settings["minimum_antecedent_baskets"]
    out = table.copy()
    out["testable"] = out[f"{s1}_train_count_a"].ge(minimum) & out[f"{s2}_train_count_a"].ge(minimum)
    out["confidence_difference"] = out[f"{s1}_train_confidence"] - out[f"{s2}_train_confidence"]
    out["p_value"] = np.nan
    out["q_value"] = np.nan
    tested = out.loc[out["testable"]]
    p = two_proportion_p(tested[f"{s1}_train_count_ab"], tested[f"{s1}_train_count_a"],
                         tested[f"{s2}_train_count_ab"], tested[f"{s2}_train_count_a"])
    out.loc[out["testable"], "p_value"] = p
    out.loc[out["testable"], "q_value"] = bh_adjust(p)
    out["significant"] = out["q_value"].lt(settings["false_discovery_rate"])
    later = settings["minimum_validation_antecedent"]
    out["validation_checkable"] = (out["significant"] & out[f"{s1}_validation_count_a"].ge(later)
                                   & out[f"{s2}_validation_count_a"].ge(later))
    later_difference = out[f"{s1}_validation_confidence"] - out[f"{s2}_validation_confidence"]
    out["same_direction_in_validation"] = out["validation_checkable"] & (
        np.sign(later_difference) == np.sign(out["confidence_difference"]))
    return out


def why_not_selected(table: pd.DataFrame, group: str, minimum_count: int, protocol: dict, min_confidence: float) -> pd.Series:
    """For rules a group did not select: which selection threshold(s) the rule fails in that group's train baskets."""
    rule = protocol["rules"]
    reasons = []
    for row in table.itertuples(index=False):
        if getattr(row, f"in_{group}"):
            reasons.append("selected")
            continue
        count = getattr(row, f"{group}_train_count_ab")
        confidence = getattr(row, f"{group}_train_confidence")
        lift = getattr(row, f"{group}_train_lift")
        failed = []
        if count < max(minimum_count, rule["minimum_absolute_count"]):
            failed.append("joint count")
        if not confidence >= min_confidence - 1e-12:
            failed.append("confidence")
        if not lift >= rule["minimum_lift"]:
            failed.append("lift")
        reasons.append(" + ".join(failed) if failed else "other")
    return pd.Series(reasons, index=table.index)


def paired_outcomes(cases, segment_of: dict, global_index, segment_indexes: dict, popular, k: int = 5) -> pd.DataFrame:
    """Per validation basket: did the global list hit, did the segment list hit, and are the two lists different?"""
    rows = []
    for invoice, observed, target in cases:
        global_list, global_used = recommend(observed, global_index, popular, k)
        segment_list, segment_used = recommend(observed, segment_indexes[segment_of[invoice]], popular, k)
        rows.append({"InvoiceNo": invoice, "Segment": segment_of[invoice], "global_hit": target in global_list,
                     "segment_hit": target in segment_list, "global_rule_used": global_used,
                     "segment_rule_used": segment_used, "lists_differ": global_list != segment_list})
    return pd.DataFrame(rows)


def exact_mcnemar_p(only_a: int, only_b: int) -> float:
    """Two-sided exact McNemar test (binomial on the discordant baskets)."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(0, min(only_a, only_b) + 1)) / 2 ** n
    return min(1.0, 2 * tail)
