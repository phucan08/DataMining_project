"""Sequential pattern mining on customer purchase sequences with Weka GSP, verified in Python, then checked forward.

    .venv/bin/python scripts/run_sequence_mining.py
    .venv/bin/python scripts/run_sequence_mining.py --report-only    # reuse the saved GSP output

Needs Weka's generalizedSequentialPatterns package (see src/weka_local.gsp_jar).
Inputs:  data/processed/baskets.csv, basket_items.csv.gz
Outputs: data/sequences/customer_sequences_train.arff
         results/sequences/gsp_output.txt, GSP.model
         results/tables/sequences/{gsp_patterns,sequential_rules}.csv, summary.json
         results/figures/32_sequential_rules.svg
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.sequence_data import (SEQUENCES, customer_sequences, format_pattern, forward_check, parse_gsp,  # noqa: E402
                               restrict, sequential_rules, support, top_products, write_sequence_arff)
from src.weka_local import compile_java, gsp_jar, java_command  # noqa: E402
from src.plotting import PALETTE, figure, note, save  # noqa: E402
from analysis_rule_review import scatter_panel  # noqa: E402

ARFF = ROOT / "data/sequences/customer_sequences_train.arff"
OUT = ROOT / "results/sequences"
TABLES = ROOT / "results/tables/sequences"
FIGURE = ROOT / "results/figures/32_sequential_rules.svg"


def load():
    baskets = pd.read_csv(ROOT / "data/processed/baskets.csv", dtype={"CustomerID": str, "InvoiceNo": str})
    items = pd.read_csv(ROOT / "data/processed/basket_items.csv.gz", usecols=["InvoiceNo", "StockCode"], dtype=str)
    history = customer_sequences(baskets, items, SEQUENCES["start"], SEQUENCES["train_end"])
    future = customer_sequences(baskets, items, SEQUENCES["train_end"], SEQUENCES["later_end"])
    return history, future


def mine(sequences, vocabulary) -> str:
    write_sequence_arff(sequences, vocabulary, ARFF, "customer_sequences_train", [
        f"One row per invoice of each identified customer before {SEQUENCES['train_end']}, in time order.",
        f"Items: the {len(vocabulary)} products bought by the most of these customers; '?' = not on the invoice.",
        "Built by scripts/run_sequence_mining.py from data/processed (UCI Online Retail, CC BY 4.0)."])
    jar = gsp_jar()
    compile_java("WekaSequenceMiner.java", extra_jars=[jar])
    OUT.mkdir(parents=True, exist_ok=True)
    subprocess.run(java_command("WekaSequenceMiner", "--input", ARFF, "--min-support", SEQUENCES["min_support"],
                                "--out", OUT / "gsp_output.txt", "--model", OUT / "GSP.model", heap="4g",
                                extra_jars=[jar]), check=True, cwd=ROOT)
    return (OUT / "gsp_output.txt").read_text(encoding="utf-8")


def completeness_check(sequences, patterns, min_count) -> dict:
    """Brute force in Python: every frequent 1-item, <{A,B}> and <{A}{B}> pattern must be in Weka's output."""
    weka = {pattern for pattern, _ in patterns}
    singles, same, later = Counter(), Counter(), Counter()
    for sequence in sequences.values():
        seen_same, seen_later = set(), set()
        for i, element in enumerate(sequence):
            ordered = sorted(element)
            seen_same.update((a, b) for x, a in enumerate(ordered) for b in ordered[x + 1:])
            for after in sequence[i + 1:]:
                seen_later.update((a, b) for a in element for b in after)
        singles.update(set().union(*sequence) if sequence else set())
        same.update(seen_same)
        later.update(seen_later)
    expected = {(frozenset([a]),) for a, c in singles.items() if c >= min_count}
    expected |= {(frozenset([a, b]),) for (a, b), c in same.items() if c >= min_count}
    expected |= {(frozenset([a]), frozenset([b])) for (a, b), c in later.items() if c >= min_count}
    small = {p for p in weka if sum(len(e) for e in p) <= 2}
    return {"python_frequent_up_to_2_items": len(expected), "weka_frequent_up_to_2_items": len(small),
            "missing_from_weka": len(expected - small), "extra_in_weka": len(small - expected)}


def draw(rules: pd.DataFrame, min_customers: int = 20) -> None:
    cross = rules.loc[rules["new_rate"].notna() & rules["new_antecedent_customers"].ge(min_customers)]
    repeat = rules.loc[rules["repeat"]]
    drawing = figure("Do purchase sequences before August 2011 predict purchases after it?",
                     f"Weka GSP on 3,145 train customers (support >= 2%). Each dot is one rule, scored on purchases from "
                     f"2011-08-01 to 2011-12-09. Above the diagonal: the rule beats the base rate.")
    scatter_panel(drawing, [("cross-product rules", list(cross["new_base_rate"]), list(cross["new_rate"]), PALETTE[0])],
                  70, 110, 440, 400, (0, 0.12), (0, 0.42), "First purchase of B (customers who never bought B)",
                  "share of all such active customers who buy B (base rate)", "share who buy B, if they bought A earlier",
                  xticks=[0, 0.04, 0.08, 0.12], yticks=[0, 0.1, 0.2, 0.3, 0.4], references=[("diagonal", None, "no information")])
    scatter_panel(drawing, [("repeat rules <{A}{A}>", list(repeat["base_rate"]), list(repeat["forward_rate"]), PALETTE[2])],
                  610, 110, 440, 400, (0, 0.2), (0, 0.8), "Buying A again (customers who bought A before the cutoff)",
                  "share of all active customers who buy A (base rate)", "share who buy A again",
                  xticks=[0, 0.05, 0.1, 0.15, 0.2], yticks=[0, 0.2, 0.4, 0.6, 0.8], references=[("diagonal", None, "no information")])
    note(drawing, f"Left: {len(cross)} rules with at least {min_customers} matching customers; repeat-like rules excluded. "
                  "Active = at least one invoice after the cutoff. Rules were mined on train only.")
    save(drawing, FIGURE)


def main(report_only: bool) -> None:
    history, future = load()
    vocabulary = top_products(history, SEQUENCES["top_products"])
    sequences = restrict(history, vocabulary)
    n = len(sequences)
    text = (OUT / "gsp_output.txt").read_text(encoding="utf-8") if report_only else mine(sequences, vocabulary)
    patterns = parse_gsp(text)
    meta = dict(part.split("=", 1) for line in text.splitlines() if line.startswith("% ")
                for part in line[2:].split() if "=" in part)
    min_count = int(meta["min_count"])

    # 1. Every support count Weka reports must equal an independent count.
    wrong = [(format_pattern(p), c, support(sequences, p)) for p, c in patterns if support(sequences, p) != c]
    if wrong:
        raise SystemExit(f"{len(wrong)} Weka support counts differ from Python, e.g. {wrong[:3]}")
    complete = completeness_check(sequences, patterns, min_count)
    if complete["missing_from_weka"] or complete["extra_in_weka"]:
        raise SystemExit(f"Weka's output is incomplete or has extra patterns: {complete}")

    # 2. Rules, and whether each one predicts purchases after the cutoff.
    rules = sequential_rules(patterns, n)
    parsed = {format_pattern(p): p for p, _ in patterns}
    checks = [forward_check(history, future, parsed[row.pattern][:-1], parsed[row.pattern][-1])
              for row in rules.itertuples()]
    rules = pd.concat([rules, pd.DataFrame(checks)], axis=1)
    # Stricter baseline: customers who simply bought the consequent before the cutoff (heavier buyers too). Does the
    # sequence predict better than "has bought it before"?
    prior = {}
    for consequent in rules["consequent"].unique():
        check = forward_check(history, future, (parsed[consequent][0],), parsed[consequent][0])
        prior[consequent] = (check["antecedent_customers"], check["forward_rate"])
    rules["bought_before_customers"] = rules["consequent"].map(lambda c: prior[c][0])
    rules["bought_before_rate"] = rules["consequent"].map(lambda c: prior[c][1])
    rules["lift_over_bought_before"] = rules["forward_rate"] / rules["bought_before_rate"]
    # Cross-selling case: customers who never bought the consequent. Not defined for repeat rules.
    new = []
    for row in rules.itertuples():
        pattern = parsed[row.pattern]
        if any(pattern[-1] <= element for element in pattern[:-1]):
            new.append({"new_customers": float("nan"), "new_antecedent_customers": float("nan"),
                        "new_hits": float("nan"), "new_rate": float("nan"), "new_base_rate": float("nan"),
                        "new_lift": float("nan")})
            continue
        check = forward_check(history, future, pattern[:-1], pattern[-1], new_only=True)
        new.append({"new_customers": check["active_customers"], "new_antecedent_customers": check["antecedent_customers"],
                    "new_hits": check["forward_hits"], "new_rate": check["forward_rate"],
                    "new_base_rate": check["base_rate"], "new_lift": check["forward_lift"]})
    rules = pd.concat([rules.reset_index(drop=True), pd.DataFrame(new)], axis=1)
    rules = rules.sort_values(["confidence", "support_count"], ascending=False)

    table = pd.DataFrame([{"pattern": format_pattern(p), "elements": len(p), "items": sum(len(e) for e in p),
                           "support_count": c, "support": c / n} for p, c in patterns])
    TABLES.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLES / "gsp_patterns.csv", index=False)
    rules.to_csv(TABLES / "sequential_rules.csv", index=False)
    summary = {"config": SEQUENCES, "sequences": n, "multi_invoice_sequences": sum(len(s) > 1 for s in sequences.values()),
               "items": len(vocabulary), "min_count": min_count, "weka": meta, "patterns": len(patterns),
               "patterns_by_items": table.groupby("items").size().to_dict(),
               "patterns_by_elements": table.groupby("elements").size().to_dict(),
               "rules": len(rules), "repeat_rules": int(rules["repeat"].sum()),
               "verification": {"support_counts_checked": len(patterns), "mismatches": 0, **complete}}
    draw(rules)
    (TABLES / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, default=str))
    view = ["pattern", "support_count", "confidence", "antecedent_customers", "forward_rate", "base_rate", "forward_lift",
            "bought_before_rate", "lift_over_bought_before"]
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(rules[view].head(25).to_string(index=False))
        print(rules.groupby("repeat")[["confidence", "forward_rate", "base_rate", "forward_lift", "bought_before_rate",
                                       "lift_over_bought_before"]].median())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--report-only", action="store_true")
    main(parser.parse_args().report_only)
