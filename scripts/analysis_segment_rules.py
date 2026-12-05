"""B4: global versus segment rules: shared and group-specific rules, confidence/lift differences, paired outcomes.

Train and validation only (never test). Descriptive: no model is changed.

Usage:
  .venv/bin/python scripts/analysis_segment_rules.py --rebuilt   # local rebuild -> build/rebuilt/ (stamped)
  .venv/bin/python scripts/analysis_segment_rules.py             # official results/tables/models/ -> results/
The --rebuilt inputs come from analysis_rebuild_clusters.py and analysis_rebuild_segment_rules.py.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from analysis_rebuild_segment_rules import GROUPS, cohort, read_rules  # noqa: E402
from analysis_rule_review import scatter_panel  # noqa: E402
from score_experiments import load_inputs  # noqa: E402
from src.model_metrics import decode_rules, masked_cases, popularity, rule_index  # noqa: E402
from src.plotting import PALETTE, bars, figure, note, save  # noqa: E402
from src.rule_review import selection_config  # noqa: E402
from src.segment_rule_comparison import (COMPARE, SEGMENTS, add_counts, compare_confidence, exact_mcnemar_p,  # noqa: E402
                                         membership, overlap_summary, paired_outcomes, why_not_selected)

SHORT = {"global_identified": "Global", "Segment_1": "Seg 1", "Segment_2": "Seg 2"}


def sources(rebuilt: bool) -> dict:
    if rebuilt:
        rules = ROOT / "build/rebuilt/segment_rules"
        return {"rules": rules, "summary": rules / "segment_rule_summary.csv",
                "assignments": ROOT / "build/rebuilt/cluster_assignments_train.csv", "out": ROOT / "build/rebuilt",
                "label": "LOCAL REBUILD (Weka 3.8.6), not the frozen files"}
    models = ROOT / "results/tables/models"
    return {"rules": models, "summary": models / "segment_rule_summary.csv",
            "assignments": models / "cluster_assignments_train.csv", "out": ROOT / "results",
            "label": "Frozen global and segment rules"}


def main(rebuilt: bool = False) -> dict:
    src = sources(rebuilt)
    needed = [src["assignments"], src["summary"], *(src["rules"] / f"{g}_rules.csv" for g in GROUPS)]
    missing = [p for p in needed if not p.exists()]
    if missing:
        hint = ("run analysis_rebuild_clusters.py and analysis_rebuild_segment_rules.py first" if rebuilt
                else "the official results/ files are not in the repository yet; use --rebuilt")
        raise SystemExit(f"Missing {missing[0].relative_to(ROOT)}: {hint}.")
    figures, tables = src["out"] / "figures", src["out"] / "tables/analysis"
    tables.mkdir(parents=True, exist_ok=True)
    config = selection_config()
    protocol = config["protocol"]
    k, seed = protocol["rules"]["recommendation_k"], protocol["rules"]["completion_seed"]

    baskets, grouped = load_inputs()
    groups = cohort(baskets, pd.read_csv(src["assignments"], dtype={"CustomerID": "string"}))
    train, validation = groups["train"], groups["validation"]
    train_sets = {"global_identified": [grouped[i] for i in train["InvoiceNo"]]}
    for s in SEGMENTS:
        train_sets[s] = [grouped[i] for i in train.loc[train["Segment"].eq(s), "InvoiceNo"]]
    rules = {g: decode_rules(read_rules(src["rules"] / f"{g}_rules.csv"), train_sets[g]) for g in GROUPS}  # verifies counts
    summary = pd.read_csv(src["summary"]).set_index("group")

    # 1. Which rules are shared?
    table = membership(rules)
    overlap = overlap_summary(table, GROUPS)
    for s in SEGMENTS:
        for split, frame in [("train", train), ("validation", validation)]:
            table = add_counts(table, [grouped[i] for i in frame.loc[frame["Segment"].eq(s), "InvoiceNo"]], f"{s}_{split}")
    # 2. Why is a rule selected in one segment but not the other?
    for s in SEGMENTS:
        table[f"{s}_status"] = why_not_selected(table, s, int(summary.loc[s, "minimum_count"]), protocol,
                                                config["min_confidence"])
    # 3. Confidence differences with sufficient evidence
    table = compare_confidence(table)

    one_sided = []
    for s, other in [(SEGMENTS[0], SEGMENTS[1]), (SEGMENTS[1], SEGMENTS[0])]:
        only = table.loc[table[f"in_{s}"] & ~table[f"in_{other}"]]
        tested_only = only.loc[only["testable"]]
        rows = [("rules", len(only))]
        rows += [(f"{other} fails: {reason}", int(n)) for reason, n in only[f"{other}_status"].value_counts().items()]
        rows += [("testable", len(tested_only)), ("confidence differs significantly", int(tested_only["significant"].sum()))]
        one_sided += [{"selected_in": s, "not_selected_in": other, "item": item, "rules": n} for item, n in rows]
    one_sided = pd.DataFrame(one_sided)

    tested = table.loc[table["testable"]]
    lift_ratio = tested[f"{SEGMENTS[0]}_train_lift"] / tested[f"{SEGMENTS[1]}_train_lift"]
    basket_size = {s: float(np.mean([len(t) for t in train_sets[s]])) for s in SEGMENTS}
    evidence = pd.DataFrame([
        ("Distinct rules across the three groups", len(table)),
        (f"Testable: antecedent in >= {COMPARE['minimum_antecedent_baskets']} train baskets of each segment", len(tested)),
        ("Median confidence difference (Seg 1 - Seg 2)", round(float(tested["confidence_difference"].median()), 4)),
        ("Seg 1 confidence higher", int(tested["confidence_difference"].gt(0).sum())),
        (f"Significant at BH FDR {COMPARE['false_discovery_rate']}", int(tested["significant"].sum())),
        ("  of which higher in Seg 1", int((tested["significant"] & tested["confidence_difference"].gt(0)).sum())),
        (f"  checkable in validation (antecedent >= {COMPARE['minimum_validation_antecedent']} per segment)",
         int(tested["validation_checkable"].sum())),
        ("  same direction in validation", int(tested["same_direction_in_validation"].sum())),
        ("Correlation of log lift, Seg 1 vs Seg 2", round(float(np.corrcoef(np.log(tested[f"{SEGMENTS[0]}_train_lift"]),
                                                                              np.log(tested[f"{SEGMENTS[1]}_train_lift"]))[0, 1]), 3)),
        ("Median lift ratio (Seg 1 / Seg 2)", round(float(lift_ratio.median()), 3)),
        ("Mean distinct products per train basket, Seg 1", round(basket_size[SEGMENTS[0]], 1)),
        ("Mean distinct products per train basket, Seg 2", round(basket_size[SEGMENTS[1]], 1)),
    ], columns=["item", "value"])

    # 4. Paired outcomes on the same validation baskets
    cases = masked_cases(validation["InvoiceNo"], [grouped[i] for i in validation["InvoiceNo"]], seed)
    popular = popularity(train_sets["global_identified"])
    paired = paired_outcomes(cases, validation.set_index("InvoiceNo")["Segment"].to_dict(),
                             rule_index(rules["global_identified"]), {s: rule_index(rules[s]) for s in SEGMENTS}, popular, k)
    rows = []
    for name, part in [*paired.groupby("Segment"), ("All", paired)]:
        only_global = int((part["global_hit"] & ~part["segment_hit"]).sum())
        only_segment = int((~part["global_hit"] & part["segment_hit"]).sum())
        rows.append({"baskets": name, "eligible": len(part), "global_hits": int(part["global_hit"].sum()),
                     "segment_hits": int(part["segment_hit"].sum()), "both_hit": int((part["global_hit"] & part["segment_hit"]).sum()),
                     "only_global_hit": only_global, "only_segment_hit": only_segment,
                     "neither": int((~part["global_hit"] & ~part["segment_hit"]).sum()),
                     "global_rule_coverage": round(float(part["global_rule_used"].mean()), 4),
                     "segment_rule_coverage": round(float(part["segment_rule_used"].mean()), 4),
                     "lists_differ_share": round(float(part["lists_differ"].mean()), 4),
                     "exact_mcnemar_p": round(exact_mcnemar_p(only_global, only_segment), 4)})
    outcome = pd.DataFrame(rows)

    # Tables
    keep = ["antecedent", "consequent", *[f"in_{g}" for g in GROUPS],
            *[f"{s}_{split}_{m}" for s in SEGMENTS for split in ["train", "validation"] for m in ["count_a", "count_ab", "confidence", "lift"]],
            *[f"{s}_status" for s in SEGMENTS], "testable", "confidence_difference", "p_value", "q_value", "significant",
            "validation_checkable", "same_direction_in_validation"]
    table[keep].sort_values(["significant", "q_value"], ascending=[False, True]).to_csv(tables / "segment_rule_comparison.csv", index=False)
    overlap.to_csv(tables / "segment_rule_overlap.csv", index=False)
    one_sided.to_csv(tables / "segment_rule_one_sided.csv", index=False)
    evidence.to_csv(tables / "segment_rule_evidence.csv", index=False)
    outcome.to_csv(tables / "segment_paired_outcomes.csv", index=False)

    # Figure 26: shared and group-specific rules
    d = figure("Global and segment rules: shared or group-specific?", f"{src['label']}. Same selected settings in each group "
               "(support 1%, 2 items, confidence 0.3, count ≥ 20).")
    shown = overlap.iloc[::-1]
    chart = bars(d, shown["rules"].tolist(), [" + ".join(SHORT[p] for p in s.split(" + ")) for s in shown["selected_in"]],
         200, 110, 330, 400, "Rules by the groups that selected them", horizontal=True)
    chart.valueAxis.valueMax = 50 * (int(shown["rules"].max()) // 50 + 1)
    reasons = ["joint count", "confidence", "joint count + confidence"]
    left = table.loc[table[f"in_{SEGMENTS[0]}"] & ~table[f"in_{SEGMENTS[1]}"], f"{SEGMENTS[1]}_status"].value_counts()
    right = table.loc[table[f"in_{SEGMENTS[1]}"] & ~table[f"in_{SEGMENTS[0]}"], f"{SEGMENTS[0]}_status"].value_counts()
    chart = bars(d, [[int(left.get(r, 0)) for r in reasons], [int(right.get(r, 0)) for r in reasons]],
         ["joint count too low", "confidence < 0.3", "both"], 650, 110, 400, 400,
         "Rules only one segment selected: what the other failed", series_labels=["Seg 1 only (failed in Seg 2)",
                                                                                   "Seg 2 only (failed in Seg 1)"])
    chart.valueAxis.valueMax = 50 * (max(left.max(), right.max()) // 50 + 1)
    counts = one_sided.groupby("item")["rules"].sum()
    note(d, f"Of these one-segment rules, {counts['testable']} have enough baskets to test; "
            f"{counts['confidence differs significantly']} differ significantly in confidence. "
            "Most are threshold effects, not different behaviour.")
    save(d, figures / "26_segment_rule_overlap.svg")

    # Figure 27: confidence Seg 1 vs Seg 2
    d = figure("Do the two segments buy the same pairs with the same confidence?",
               f"{src['label']}. Rules whose antecedent is in ≥ {COMPARE['minimum_antecedent_baskets']} train baskets of each segment.")
    s1c, s2c = f"{SEGMENTS[0]}_train_confidence", f"{SEGMENTS[1]}_train_confidence"
    significant = tested.loc[tested["significant"]]
    rest = tested.loc[~tested["significant"]]
    scatter_panel(d, [("No significant difference", rest[s2c].tolist(), rest[s1c].tolist(), PALETTE[7]),
                      (f"Differs (BH q < {COMPARE['false_discovery_rate']})", significant[s2c].tolist(), significant[s1c].tolist(), PALETTE[4])],
                  110, 110, 900, 400, (0, 1), (0, 1), f"Each dot is one rule ({len(tested)} rules)",
                  "Segment_2 train confidence", "Segment_1 train confidence",
                  xticks=(0, 0.2, 0.4, 0.6, 0.8, 1.0), yticks=(0, 0.2, 0.4, 0.6, 0.8, 1.0),
                  references=[("diagonal", None, "same confidence")])
    note(d, f"Above the diagonal = higher in Segment_1. {int(tested['same_direction_in_validation'].sum())} of "
            f"{int(tested['validation_checkable'].sum())} significant differences keep their direction in validation.")
    save(d, figures / "27_segment_confidence_comparison.svg")

    # Figure 28: paired outcomes
    d = figure("Same validation baskets: where do global and segment rules disagree?",
               f"{src['label']}. Only baskets where exactly one method hits the hidden product are shown.")
    chart = bars(d, [outcome["only_global_hit"].tolist(), outcome["only_segment_hit"].tolist()],
         [f"{b} ({e:,} baskets)" for b, e in zip(outcome["baskets"], outcome["eligible"])], 110, 110, 430, 400,
         "Baskets won by one method only", series_labels=["only global rules hit", "only segment rules hit"])
    chart.valueAxis.valueMax = 10 * (int(outcome[["only_global_hit", "only_segment_hit"]].to_numpy().max()) // 10 + 1)
    chart = bars(d, (outcome["lists_differ_share"] * 100).round(1).tolist(), outcome["baskets"].tolist(), 640, 110, 400, 400,
                 "% of baskets where the top-5 lists differ")
    chart.valueAxis.valueMax = 100
    total = {key: int(value) for key, value in outcome.set_index("baskets").loc["All"].items()
             if key not in ("lists_differ_share", "exact_mcnemar_p", "global_rule_coverage", "segment_rule_coverage")}
    total["exact_mcnemar_p"] = float(outcome.set_index("baskets").loc["All", "exact_mcnemar_p"])
    note(d, f"All: {total['both_hit']} both hit, {total['only_global_hit']} global only, {total['only_segment_hit']} segment only, "
            f"{total['neither']} neither. Exact McNemar p = {total['exact_mcnemar_p']:.2f}.")
    save(d, figures / "28_segment_paired_outcomes.svg")

    print(overlap.to_string(index=False))
    print(one_sided.to_string(index=False))
    print(evidence.to_string(index=False))
    print(outcome.to_string(index=False))
    print(f"Outputs in {src['out'].relative_to(ROOT)}")
    return {"table": table, "overlap": overlap, "one_sided": one_sided, "evidence": evidence, "outcome": outcome}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rebuilt", action="store_true", help="use the local rebuild in build/rebuilt/")
    main(parser.parse_args().rebuilt)
