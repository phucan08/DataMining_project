"""Rebuild the global-identified and per-segment rules locally (B4 stand-in for the frozen files).

Mirrors scripts/segment_experiments.py step by step, but reads the local rebuilds instead of results/:
  segments   build/rebuilt/cluster_assignments_train.csv   (from analysis_rebuild_clusters.py)
  codes      build/weka_inputs/product_codes.txt           (from analysis_weka_inputs.py)
Writes ONLY to build/ (git-ignored):
  build/rebuilt/segment_rules/{global_identified,Segment_1,Segment_2}_rules.csv
  build/rebuilt/segment_rules/segment_rule_summary.csv
  build/rebuilt/segment_rules/segment_vs_global_validation.csv
  build/rebuilt/segment_rules/provenance.json

Usage:
  .venv/bin/python scripts/analysis_rebuild_segment_rules.py             # rebuild and check against the report
  .venv/bin/python scripts/analysis_rebuild_segment_rules.py --compare   # also diff against results/tables/models
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from score_experiments import load_inputs, select_rules  # noqa: E402
from src.model_metrics import (completion_metrics, decode_rules, evaluate_rule_stability, masked_cases,  # noqa: E402
                               popularity, recommend, rule_index)
from src.rule_review import selection_config  # noqa: E402
from src.threshold_sensitivity import transactions_text  # noqa: E402
from src.weka_local import run_bridge  # noqa: E402

ASSIGNMENTS = ROOT / "build/rebuilt/cluster_assignments_train.csv"
CODES = ROOT / "build/weka_inputs/product_codes.txt"
OUTPUT = ROOT / "build/rebuilt/segment_rules"
OFFICIAL = ROOT / "results/tables/models"
GROUPS = ["global_identified", "Segment_1", "Segment_2"]
# docs/experiment_report.md section 5
DOCUMENTED = {"train_baskets": {"global_identified": 10075, "Segment_1": 6955, "Segment_2": 3120},
              "validation_baskets": {"global_identified": 2449, "Segment_1": 1694, "Segment_2": 755},
              "selected_rules": {"global_identified": 455, "Segment_1": 574, "Segment_2": 230},
              "minimum_count": {"global_identified": 101, "Segment_1": 70, "Segment_2": 32},
              "hits": {"popularity": 64, "global_rules_identified": 330, "segment_rules": 320},
              "eligible_baskets": 2274}
KEY = ["antecedent", "consequent", "count_a", "count_b", "count_ab", "n_transactions"]


def read_rules(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"antecedent": "string", "consequent": "string"})


def cohort(baskets: pd.DataFrame, assignments: pd.DataFrame) -> dict:
    """Train and validation baskets of customers with a frozen train profile, labelled with their segment."""
    segment = assignments.astype({"CustomerID": str}).set_index("CustomerID")["Segment"].to_dict()
    frame = baskets.assign(Segment=baskets["CustomerID"].map(segment))
    known = frame.loc[frame["Segment"].notna()].sort_values("InvoiceNo")
    return {split: known.loc[known["Split"].eq(split)] for split in ["train", "validation"]}


def main(compare: bool = False) -> dict:
    for path, how in [(ASSIGNMENTS, "analysis_rebuild_clusters.py"), (CODES, "analysis_weka_inputs.py")]:
        if not path.exists():
            raise SystemExit(f"Missing {path.relative_to(ROOT)}. Run: .venv/bin/python scripts/{how}")
    config = selection_config()
    protocol = config["protocol"]
    baskets, grouped = load_inputs()
    groups = cohort(baskets, pd.read_csv(ASSIGNMENTS, dtype={"CustomerID": "string"}))
    train, validation = groups["train"], groups["validation"]
    codes = CODES.read_text(encoding="utf-8").split()
    OUTPUT.mkdir(parents=True, exist_ok=True)

    rules_by_group, summaries = {}, []
    for name in GROUPS:
        subset = train if name == "global_identified" else train.loc[train["Segment"].eq(name)]
        valid = validation if name == "global_identified" else validation.loc[validation["Segment"].eq(name)]
        transactions = [grouped[i] for i in subset["InvoiceNo"]]
        runs = ROOT / "build/weka_runs/segment_rules" / name
        runs.mkdir(parents=True, exist_ok=True)
        (runs / "transactions.txt").write_text(transactions_text(transactions, codes), encoding="utf-8")
        support = max(config["min_support"], protocol["segment_rules"]["minimum_absolute_count"] / len(transactions))
        run_bridge("rules", CODES, runs / "transactions.txt", runs, support, 1, "fpgrowth_bounded_only",
                   log_path=runs / "console.log")
        pool = decode_rules(read_rules(runs / "fpgrowth_s0_rules.csv"), transactions)  # asserts every count
        selected = select_rules(pool, support, config["max_len"], config["min_confidence"], protocol)
        selected = evaluate_rule_stability(selected, [grouped[i] for i in valid["InvoiceNo"]])
        rules_by_group[name] = selected
        selected.sort_values(["count_ab", "confidence"], ascending=False).drop(columns=["A", "B"]) \
            .to_csv(OUTPUT / f"{name}_rules.csv", index=False)
        summaries.append({"group": name, "train_baskets": len(subset), "validation_baskets": len(valid),
                          "selected_rules": len(selected), "minimum_count": math.ceil(support * len(subset) - 1e-10),
                          "relative_support": support})

    # Same comparison as segment_experiments.py: same masked baskets, same popularity fallback
    seed, k = protocol["rules"]["completion_seed"], protocol["rules"]["recommendation_k"]
    cases = masked_cases(validation["InvoiceNo"], [grouped[i] for i in validation["InvoiceNo"]], seed)
    popular = popularity([grouped[i] for i in train["InvoiceNo"]])
    results = [{"method": name, **completion_metrics(cases, rules, popular, k)}
               for name, rules in [("popularity", rules_by_group["global_identified"].iloc[:0]),
                                   ("global_rules_identified", rules_by_group["global_identified"])]]
    segment_of = validation.set_index("InvoiceNo")["Segment"].to_dict()
    indexes = {name: rule_index(rules_by_group[name]) for name in GROUPS[1:]}
    hits = covered = returned = 0
    for invoice, observed, target in cases:
        ranked, used = recommend(observed, indexes[segment_of[invoice]], popular, k)
        hits += target in ranked
        covered += used
        returned += len(ranked)
    results.append({"method": "segment_rules", "eligible_baskets": len(cases), "hits": hits, "hit_rate_at_5": hits / len(cases),
                    "rule_coverage": covered / len(cases), "baskets_with_rule_recommendation": covered,
                    "returned_recommendations": returned})
    results, summaries = pd.DataFrame(results), pd.DataFrame(summaries)
    results.to_csv(OUTPUT / "segment_vs_global_validation.csv", index=False)
    summaries.to_csv(OUTPUT / "segment_rule_summary.csv", index=False)

    got = {"train_baskets": dict(zip(summaries["group"], summaries["train_baskets"])),
           "validation_baskets": dict(zip(summaries["group"], summaries["validation_baskets"])),
           "selected_rules": dict(zip(summaries["group"], summaries["selected_rules"])),
           "minimum_count": dict(zip(summaries["group"], summaries["minimum_count"])),
           "hits": dict(zip(results["method"], results["hits"])), "eligible_baskets": len(cases)}
    got = json.loads(json.dumps(got, default=int))
    matches = got == DOCUMENTED
    provenance = {"status": "local_rebuild_not_frozen_artifact", "created_utc": datetime.now(timezone.utc).isoformat(),
                  "segments_from": str(ASSIGNMENTS.relative_to(ROOT)), "algorithm": "fpgrowth_bounded_only",
                  "matches_experiment_report": matches, "result": got}
    (OUTPUT / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(summaries.to_string(index=False))
    print(results[["method", "hits", "eligible_baskets", "hit_rate_at_5", "rule_coverage"]].to_string(index=False))
    print("Matches docs/experiment_report.md section 5." if matches else
          f"WARNING: differs from the report; treat B4 as exploratory.\n  got:  {got}\n  docs: {DOCUMENTED}")

    if compare:
        for name in GROUPS:
            official = OFFICIAL / f"{name}_rules.csv"
            if not official.exists():
                print(f"No official {official.relative_to(ROOT)}; nothing to compare.")
                continue
            a = read_rules(official)[KEY].astype(str)
            b = read_rules(OUTPUT / f"{name}_rules.csv")[KEY].astype(str)
            same = a.sort_values(KEY[:2]).reset_index(drop=True).equals(b.sort_values(KEY[:2]).reset_index(drop=True))
            print(f"{name}: {'IDENTICAL' if same else 'DIFFERENT'} ({len(a)} official, {len(b)} rebuilt)")
    return {"rules": rules_by_group, "summary": summaries, "results": results, "matches": matches}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--compare", action="store_true", help="diff against results/tables/models/*_rules.csv")
    main(parser.parse_args().compare)
