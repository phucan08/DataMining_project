"""Rebuild the selected global rules locally with the installed Weka (B2 stand-in for the frozen file).

Writes ONLY to build/ (git-ignored):
  build/rebuilt/fpgrowth_support0.01_pool.csv   all FP-Growth rules (<= 3 items) at 1% support, counts verified
  build/rebuilt/selected_global_rules.csv       the 738-rule selected configuration
  build/rebuilt/rules_provenance.json
Never writes results/, so it cannot collide with the official results/ push or teammates' work.

Usage:
  .venv/bin/python scripts/analysis_rebuild_rules.py             # rebuild
  .venv/bin/python scripts/analysis_rebuild_rules.py --compare   # rebuild, then diff against the official file
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from score_experiments import select_rules  # noqa: E402
from src.model_metrics import decode_rules  # noqa: E402
from src.rule_review import selection_config, split_transactions  # noqa: E402
from src.weka_local import run_bridge  # noqa: E402

OFFICIAL = ROOT / "results/tables/models/selected_global_rules.csv"
DOCUMENTED_RULES = 738
KEY = ["antecedent", "consequent", "count_a", "count_b", "count_ab", "n_transactions"]


def read_rules(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"antecedent": "string", "consequent": "string"})

# atencedent: item A, consequent: item B, count_a: number of transactions containing A, count_b: number of transactions containing B, count_ab: number of transactions containing both A and B, n_transactions: total number of transactions
def compare_rules(official: pd.DataFrame, rebuilt: pd.DataFrame) -> dict:
    a = official[KEY].astype({"antecedent": str, "consequent": str})
    b = rebuilt[KEY].astype({"antecedent": str, "consequent": str})
    merged = a.merge(b, on=["antecedent", "consequent"], how="outer", suffixes=("_official", "_rebuilt"), indicator=True)
    both = merged.loc[merged["_merge"].eq("both")]
    count_diff = sum((both[f"{c}_official"] != both[f"{c}_rebuilt"]).sum() for c in KEY[2:])
    return {"official_rules": len(a), "rebuilt_rules": len(b),
            "only_in_official": int(merged["_merge"].eq("left_only").sum()),
            "only_in_rebuilt": int(merged["_merge"].eq("right_only").sum()),
            "count_mismatches": int(count_diff),
            "identical": len(a) == len(b) == len(both) and count_diff == 0}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--compare", action="store_true", help="diff against results/tables/models/selected_global_rules.csv")
    args = parser.parse_args()

    inputs = ROOT / "build/weka_inputs"
    if not (inputs / "train_transactions.txt").exists():
        raise SystemExit("Missing build/weka_inputs/. Run: .venv/bin/python scripts/analysis_weka_inputs.py")
    config = selection_config()
    runs = ROOT / "build/weka_runs/global_rules_s001"
    # Same call as the original run_weka_fits.py: FP-Growth only, unbounded mining, report rules with <= 3 items.
    jar = run_bridge("rules", inputs / "product_codes.txt", inputs / "train_transactions.txt", runs,
                     config["min_support"], 1, "fpgrowth_only", log_path=runs / "console.log")

    transactions = split_transactions()
    pool = decode_rules(read_rules(runs / "fpgrowth_s0_rules.csv"), transactions["train"])  # asserts every count
    selected = select_rules(pool, config["min_support"], config["max_len"], config["min_confidence"], config["protocol"])

    output = ROOT / "build/rebuilt"
    output.mkdir(parents=True, exist_ok=True)
    pool.drop(columns=["A", "B"]).to_csv(output / "fpgrowth_support0.01_pool.csv", index=False)
    selected = selected.sort_values(["count_ab", "confidence", "lift"], ascending=False)
    selected.drop(columns=["A", "B"]).to_csv(output / "selected_global_rules.csv", index=False)
    provenance = {
        "status": "local_rebuild_not_frozen_artifact", "created_utc": datetime.now(timezone.utc).isoformat(),
        "weka_jar": str(jar), "algorithm": "fpgrowth_only (unbounded mining, report <= 3 items)",
        "selection": {k: v for k, v in config.items() if k != "protocol"},
        "minimum_lift": config["protocol"]["rules"]["minimum_lift"],
        "minimum_absolute_count": config["protocol"]["rules"]["minimum_absolute_count"],
        "pool_rules": len(pool), "selected_rules": len(selected), "documented_selected_rules": DOCUMENTED_RULES,
        "counts_verified_independently": True,
    }
    (output / "rules_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(f"Pool: {len(pool):,} rules. Selected: {len(selected):,} -> build/rebuilt/selected_global_rules.csv")
    if len(selected) != DOCUMENTED_RULES:
        print(f"WARNING: expected {DOCUMENTED_RULES} rules as documented; treat the review as exploratory only.")

    if args.compare:
        if not OFFICIAL.exists():
            print("No official file yet (results/tables/models/selected_global_rules.csv); nothing to compare.")
            return
        report = compare_rules(read_rules(OFFICIAL), selected)
        print(json.dumps(report, indent=2))
        print("IDENTICAL: rerun analysis_rule_review.py without --rules." if report["identical"]
              else "DIFFERENT: use the official file; keep the rebuild out of the report.")


if __name__ == "__main__":
    main()
