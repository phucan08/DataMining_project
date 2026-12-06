"""Review of selected association rules: redundancy, rare high-lift, and later-period weakness (TODO Stage 6).

Descriptive only. Uses train and validation, never test, and does not change the selected rules.
Thresholds below are review heuristics stated up front, not model-selection criteria.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

REVIEW = {
    "minimum_later_count": 20,        # same as the protocol's minimum_absolute_count
    "minimum_confidence": 0.3,        # the selected rule set's confidence threshold
    "minimum_lift": 1.1,              # the protocol's minimum lift
    "high_lift_quantile": 0.8,        # "high lift" = top fifth of the selected rules
    "code_neighbour_distance": 5,     # numeric StockCodes this close are often one product range (heuristic)
    "negligible_improvement": 0.05,   # 3-item rule adds < 5 confidence points over its best 2-item sub-rule
}


def split_transactions(root: Path = ROOT) -> dict[str, list[set[str]]]:
    """Train and validation baskets as sets of StockCodes, in the same order the project scores them."""
    sys.path.insert(0, str(root / "scripts"))
    from score_experiments import load_inputs  # noqa: E402  (read-only reuse of the project loader)
    baskets, grouped = load_inputs()
    ids = {split: baskets.loc[baskets["Split"].eq(split)].sort_values("InvoiceNo")["InvoiceNo"].tolist()
           for split in ["train", "validation"]}
    return {split: [grouped[invoice] for invoice in values] for split, values in ids.items()}


def selection_config(root: Path = ROOT) -> dict:
    """The documented selected configuration (docs/experiment_report.md section 3)."""
    protocol = json.loads((root / "configs/experiment_protocol.json").read_text(encoding="utf-8"))
    return {"min_support": 0.01, "max_len": 2, "min_confidence": 0.3, "protocol": protocol}


def code_family(code: str) -> str:
    """UCI StockCodes share a 5-digit base across colour/size variants (85099B, 85099C, ...)."""
    match = re.match(r"\d{5}", str(code))
    return match.group(0) if match else str(code)


def code_distance(a: str, b: str) -> int | None:
    a_digits, b_digits = re.fullmatch(r"\d{5}", str(a)), re.fullmatch(r"\d{5}", str(b))
    return abs(int(a) - int(b)) if a_digits and b_digits else None


def add_review_flags(rules: pd.DataFrame, review: dict = REVIEW) -> pd.DataFrame:
    """Add one boolean column per review question. Needs decoded rules with validation_* stability columns."""
    if (rules["antecedent"].str.contains(r"\|") | rules["consequent"].str.contains(r"\|")).any():
        raise ValueError("Review flags are defined for single-item antecedent and consequent rules.")
    frame = rules.copy()
    keys = set(zip(frame["antecedent"], frame["consequent"]))
    frame["pair"] = ["|".join(sorted((a, c))) for a, c in zip(frame["antecedent"], frame["consequent"])]
    frame["has_reverse"] = [(c, a) in keys for a, c in zip(frame["antecedent"], frame["consequent"])]
    frame["same_code_family"] = [code_family(a) == code_family(c) for a, c in zip(frame["antecedent"], frame["consequent"])]
    distance = [code_distance(a, c) for a, c in zip(frame["antecedent"], frame["consequent"])]
    frame["code_neighbour"] = [d is not None and d <= review["code_neighbour_distance"] for d in distance]
    frame["thin_later_evidence"] = frame["validation_count_ab"].lt(review["minimum_later_count"])
    weakened = frame["validation_confidence"].fillna(0).lt(review["minimum_confidence"]) | \
        frame["validation_lift"].fillna(0).lt(review["minimum_lift"])
    frame["weakened_later"] = weakened & ~frame["thin_later_evidence"]
    cutoff = frame["lift"].quantile(review["high_lift_quantile"])
    frame["high_lift"] = frame["lift"].ge(cutoff)
    frame["rare_high_lift"] = frame["high_lift"] & frame["thin_later_evidence"]
    frame["holds_later"] = ~frame["thin_later_evidence"] & ~frame["weakened_later"]
    frame.attrs["high_lift_cutoff"] = float(cutoff)
    return frame


def summarize_flags(flagged: pd.DataFrame) -> pd.DataFrame:
    n = len(flagged)
    rows = [
        ("Selected rules", n, "All rules in the selected set."),
        ("Distinct product pairs", flagged["pair"].nunique(), "A→B and B→A share one pair."),
        ("Rules whose reverse is also selected", int(flagged["has_reverse"].sum()), "Same pair counted twice."),
        ("Same 5-digit code family", int(flagged["same_code_family"].sum()), "Colour/size variants of one product."),
        ("Code neighbours (heuristic)", int(flagged["code_neighbour"].sum()), "Numeric codes within a few of each other."),
        ("High lift (top fifth)", int(flagged["high_lift"].sum()), f"Lift ≥ {flagged.attrs.get('high_lift_cutoff', float('nan')):.1f}."),
        ("Rare high-lift", int(flagged["rare_high_lift"].sum()), "High lift but < 20 joint baskets in validation."),
        ("Thin later evidence", int(flagged["thin_later_evidence"].sum()), "< 20 joint baskets in validation."),
        ("Weakened later", int(flagged["weakened_later"].sum()), "Enough data, but validation confidence < 0.3 or lift < 1.1."),
        ("Holds in validation", int(flagged["holds_later"].sum()), "Neither thin nor weakened."),
    ]
    return pd.DataFrame(rows, columns=["check", "rules", "meaning"]).assign(share=lambda d: d["rules"] / n)


def ranking_comparison(flagged: pd.DataFrame, top: int = 20) -> pd.DataFrame:
    """How the top rules look when ranked by lift versus by joint count (TODO: do not pick only top-lift rows)."""
    rows = []
    for name, column in [("top by lift", "lift"), ("top by joint count", "count_ab")]:
        head = flagged.nlargest(top, column)
        rows.append({"ranking": name, "rules": len(head), "distinct_pairs": head["pair"].nunique(),
                     "median_train_count": float(head["count_ab"].median()), "median_lift": float(head["lift"].median()),
                     "median_validation_count": float(head["validation_count_ab"].median()),
                     "thin_later_evidence": int(head["thin_later_evidence"].sum()),
                     "holds_later": int(head["holds_later"].sum())})
    return pd.DataFrame(rows)


def lift_band_table(flagged: pd.DataFrame, bands: int = 5) -> pd.DataFrame:
    frame = flagged.assign(lift_band=pd.qcut(flagged["lift"], bands, labels=[f"Q{i + 1}" for i in range(bands)]))
    return frame.groupby("lift_band", observed=True).agg(
        rules=("lift", "size"), median_lift=("lift", "median"), median_train_count=("count_ab", "median"),
        median_validation_count=("validation_count_ab", "median"),
        thin_later_share=("thin_later_evidence", "mean"), holds_later_share=("holds_later", "mean"),
    ).reset_index()


def three_item_improvement(pool: pd.DataFrame, review: dict = REVIEW) -> pd.DataFrame:
    """For {A,B}→C rules in the candidate pool: confidence gain over the better of A→C and B→C."""
    two = pool.loc[pool["max_len"].eq(2)]
    confidence = dict(zip(zip(two["antecedent"], two["consequent"]), two["confidence"]))
    three = pool.loc[pool["max_len"].eq(3) & ~pool["consequent"].str.contains(r"\|")].copy()
    best = [max(confidence.get((part, c), 0.0) for part in a.split("|")) for a, c in zip(three["antecedent"], three["consequent"])]
    three["best_sub_rule_confidence"] = best
    three["improvement"] = three["confidence"] - three["best_sub_rule_confidence"]
    three["negligible_improvement"] = three["improvement"].lt(review["negligible_improvement"])
    return three


def shortlist(flagged: pd.DataFrame, top: int = 15) -> pd.DataFrame:
    """Evidence-first list for presentation: holds later, one direction per pair (higher confidence), ranked by count."""
    keep = flagged.loc[flagged["holds_later"]].sort_values(["confidence", "count_ab"], ascending=False)
    keep = keep.drop_duplicates("pair").sort_values(["count_ab", "confidence"], ascending=False)
    return keep.head(top)
