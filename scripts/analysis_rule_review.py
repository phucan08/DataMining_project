"""B2 supplementary analysis: review the selected global rules for redundancy, rare high-lift and later weakness.

Default input is the official results/tables/models/selected_global_rules.csv (+ the 1% FP-Growth pool in
results/experiments/global_rules/fpgrowth_s0_rules.csv). Outputs:
  results/tables/analysis/rule_review_*.csv
  results/figures/20_rule_lift_vs_count.svg, 21_rule_train_vs_validation_confidence.svg, 22_rule_review_summary.svg

--rules PATH (and optionally --pool PATH) uses other files, e.g. the local rebuild from
scripts/analysis_rebuild_rules.py. Then every output goes to build/rebuilt/ and figures are stamped "local rebuild".
Uses train and validation only; the test split is never read.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import pandas as pd
from reportlab.graphics.shapes import Circle, Line, String
from reportlab.lib import colors

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from analysis_rfm_clusters import AXIS, GRID, INK, MUTED, tint  # noqa: E402
from src.model_metrics import decode_rules, evaluate_rule_stability  # noqa: E402
from src.plotting import PALETTE, bars, figure, note, save  # noqa: E402
from src.rule_review import (REVIEW, add_review_flags, lift_band_table, ranking_comparison, shortlist,  # noqa: E402
                             split_transactions, summarize_flags, three_item_improvement)

OFFICIAL_RULES = ROOT / "results/tables/models/selected_global_rules.csv"
OFFICIAL_POOL = ROOT / "results/experiments/global_rules/fpgrowth_s0_rules.csv"
CATALOG = ROOT / "data/processed/product_catalog_train.csv"
STATUS = [("Holds in validation", "holds_later", PALETTE[0]),
          ("Weakened in validation", "weakened_later", PALETTE[1]),
          ("Thin validation evidence (<20)", "thin_later_evidence", PALETTE[4])]


def read_rules(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"antecedent": "string", "consequent": "string"})


def scatter_panel(drawing, series, x, y, width, height, xlim, ylim, title, xlabel, ylabel,
                  log_y=False, xticks=(), yticks=(), references=()):
    """Scatter with optional log y axis. series: [(label, xs, ys, color)]; references: [(kind, value_or_None, text)]."""
    fy = (lambda v: math.log10(v)) if log_y else (lambda v: v)
    y0, y1 = fy(ylim[0]), fy(ylim[1])
    px = lambda v: x + width * (v - xlim[0]) / (xlim[1] - xlim[0])  # noqa: E731
    py = lambda v: y + height * (fy(v) - y0) / (y1 - y0)  # noqa: E731
    drawing.add(String(x, y + height + 24, title, fontName="Helvetica-Bold", fontSize=12, fillColor=INK))
    for tick in yticks:
        drawing.add(Line(x, py(tick), x + width, py(tick), strokeColor=GRID, strokeWidth=0.6))
        drawing.add(String(x - 6, py(tick) - 3, f"{tick:g}", fontSize=8, fillColor=MUTED, textAnchor="end"))
    for tick in (t for t in xticks if xlim[0] <= t <= xlim[1]):
        drawing.add(String(px(tick), y - 13, f"{tick:g}", fontSize=8, fillColor=MUTED, textAnchor="middle"))
    drawing.add(Line(x, y, x + width, y, strokeColor=AXIS))
    drawing.add(Line(x, y, x, y + height, strokeColor=AXIS))
    drawing.add(String(x + width / 2, y - 28, xlabel, fontSize=9.5, fillColor=INK, textAnchor="middle"))
    drawing.add(String(x - 34, y + height + 8, ylabel, fontSize=9.5, fillColor=INK))
    for kind, value, text in references:
        if kind == "h":
            drawing.add(Line(x, py(value), x + width, py(value), strokeColor=MUTED, strokeDashArray=[4, 3]))
            drawing.add(String(x + width - 4, py(value) + 4, text, fontSize=8, fillColor=MUTED, textAnchor="end"))
        elif kind == "diagonal":
            low, high = max(xlim[0], ylim[0]), min(xlim[1], ylim[1])
            drawing.add(Line(px(low), py(low), px(high), py(high), strokeColor=MUTED, strokeDashArray=[4, 3]))
            drawing.add(String(px(high) - 4, py(high) - 12, text, fontSize=8, fillColor=MUTED, textAnchor="end"))
    for label, xs, ys, color in series:
        for xv, yv in zip(xs, ys):
            if xlim[0] <= xv <= xlim[1] and ylim[0] <= yv <= ylim[1]:
                drawing.add(Circle(px(xv), py(yv), 2.6, fillColor=tint(color, 0.15), strokeColor=colors.white, strokeWidth=0.4))
    legend_x, legend_width = x + 150, width - 150
    for i, (label, xs, _, color) in enumerate(series):
        lx = legend_x + i * (legend_width / len(series))
        drawing.add(Circle(lx + 4, y + height + 8, 4, fillColor=colors.HexColor(color), strokeColor=None))
        drawing.add(String(lx + 12, y + height + 5, f"{label} ({len(xs)})", fontSize=8.5, fillColor=INK))


def by_status(flagged, x_column, y_column):
    return [(label, flagged.loc[flagged[column], x_column].tolist(), flagged.loc[flagged[column], y_column].tolist(), color)
            for label, column, color in STATUS]


def main(root: Path = ROOT, rules_path: Path | None = None, pool_path: Path | None = None) -> dict:
    is_official = rules_path is None or Path(rules_path).resolve() == OFFICIAL_RULES.resolve()
    rules_path = OFFICIAL_RULES if is_official else Path(rules_path)
    if pool_path is None:
        pool_path = OFFICIAL_POOL if is_official else rules_path.with_name("fpgrowth_support0.01_pool.csv")
    if not rules_path.exists():
        raise SystemExit(f"{rules_path} not found. Wait for the official results/ push, or run "
                         "scripts/analysis_rebuild_rules.py and pass --rules build/rebuilt/selected_global_rules.csv")
    base = root / "results" if is_official else root / "build/rebuilt"
    figures, tables = base / "figures", base / "tables/analysis"
    tables.mkdir(parents=True, exist_ok=True)
    source = "Selected global rules" if is_official else "LOCAL REBUILD of the selected rules, not the frozen file"

    transactions = split_transactions(root)
    rules = decode_rules(read_rules(rules_path), transactions["train"])  # re-verifies every train count
    rules = evaluate_rule_stability(rules, transactions["validation"])
    flagged = add_review_flags(rules)
    cutoff = flagged.attrs["high_lift_cutoff"]
    names = {}
    if CATALOG.exists():
        names = pd.read_csv(CATALOG, dtype={"StockCode": "string"}).set_index("StockCode")["DisplayName"].to_dict()
    for side in ["antecedent", "consequent"]:
        flagged[f"{side}_name"] = flagged[side].map(lambda code: names.get(code, ""))

    summary = summarize_flags(flagged)
    ranking = ranking_comparison(flagged)
    bands = lift_band_table(flagged)
    consequents = flagged["consequent"].value_counts().rename_axis("consequent").reset_index(name="rules").head(10)
    keep_columns = ["antecedent", "consequent", "antecedent_name", "consequent_name", "count_ab", "support", "confidence",
                    "lift", "validation_count_ab", "validation_confidence", "validation_lift", "pair", "has_reverse",
                    "same_code_family", "code_neighbour", "high_lift", "rare_high_lift", "thin_later_evidence",
                    "weakened_later", "holds_later"]
    flagged[keep_columns].sort_values(["count_ab", "confidence"], ascending=False).to_csv(tables / "rule_review_flags.csv", index=False)
    summary.to_csv(tables / "rule_review_summary.csv", index=False)
    ranking.to_csv(tables / "rule_review_ranking_comparison.csv", index=False)
    bands.to_csv(tables / "rule_review_lift_bands.csv", index=False)
    consequents.to_csv(tables / "rule_review_top_consequents.csv", index=False)
    shortlist(flagged)[keep_columns[:11]].to_csv(tables / "rule_review_shortlist.csv", index=False)

    three = None
    if pool_path.exists():
        pool = decode_rules(read_rules(pool_path), transactions["train"])
        three = three_item_improvement(pool)
        three.drop(columns=["A", "B"]).to_csv(tables / "rule_review_three_item_improvement.csv", index=False)
    else:
        print(f"Skipped 3-item redundancy check: {pool_path} not found.")

    # Figure 20: lift vs train count
    d = figure("Selected rules: lift versus evidence", f"{source}. Colour = how the rule held up in validation (Aug–Sep 2011).")
    scatter_panel(d, by_status(flagged, "count_ab", "lift"), 110, 110, 900, 400,
                  (100, max(520, flagged["count_ab"].max() * 1.03)), (2, 100),
                  "Each dot is one rule", "Train baskets containing both products (joint count)", "Lift (log scale)",
                  log_y=True, xticks=range(100, 551, 50), yticks=(2, 3, 5, 10, 20, 30, 50, 100),
                  references=[("h", cutoff, f"top fifth by lift (≥ {cutoff:.1f})")])
    note(d, "High lift often comes from rarely sold product pairs; their validation evidence is thinnest. Train/validation only.")
    save(d, figures / "20_rule_lift_vs_count.svg")

    # Figure 21: train vs validation confidence
    d = figure("Does rule confidence carry over to validation?", f"{source}. Dots on the diagonal keep the same confidence.")
    reliable = flagged.loc[~flagged["thin_later_evidence"]]
    scatter_panel(d, by_status(reliable, "confidence", "validation_confidence")[:2], 110, 110, 900, 400, (0.25, 1.0), (0.0, 1.0),
                  f"Rules with ≥ {REVIEW['minimum_later_count']} joint validation baskets ({len(reliable)} of {len(flagged)})",
                  "Train confidence", "Validation confidence", xticks=(0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
                  yticks=(0, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0),
                  references=[("diagonal", None, "same as train"), ("h", REVIEW["minimum_confidence"], "selection threshold 0.3")])
    note(d, f"{int(flagged['thin_later_evidence'].sum())} rules with < 20 joint validation baskets are omitted here; "
            "their validation confidence is too noisy to read.")
    save(d, figures / "21_rule_train_vs_validation_confidence.svg")

    # Figure 22: summary
    d = figure("Rule review summary", f"{source}. Checks are descriptive; no rule was removed from the model.")
    shown = summary.loc[~summary["check"].isin(["Selected rules", "Distinct product pairs"])].iloc[::-1]
    bars(d, shown["rules"].tolist(), shown["check"].tolist(), 290, 110, 330, 400, "Rules per check", horizontal=True)
    bars(d, (bands["thin_later_share"] * 100).round(1).tolist(), bands["lift_band"].astype(str).tolist(), 720, 110, 330, 400,
         "% with thin validation evidence, by lift quintile")
    note(d, f"Q5 = highest-lift fifth of {len(flagged)} rules. {len(flagged)} rules cover {flagged['pair'].nunique()} distinct product pairs.")
    save(d, figures / "22_rule_review_summary.svg")

    print(summary[["check", "rules"]].to_string(index=False))
    print(ranking.to_string(index=False))
    if three is not None:
        print(f"3-item rules: {len(three)}; negligible improvement (< {REVIEW['negligible_improvement']}): "
              f"{int(three['negligible_improvement'].sum())}; no improvement (<= 0): {int(three['improvement'].le(0).sum())}")
    print(f"Rules: {'official' if is_official else 'local rebuild'}. Outputs in {base.relative_to(root)}")
    return {"flagged": flagged, "summary": summary, "ranking": ranking, "bands": bands, "three": three, "official": is_official}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rules", type=Path, help="selected rules CSV to use instead of the official one")
    parser.add_argument("--pool", type=Path, help="1%% FP-Growth candidate pool CSV (for the 3-item check)")
    arguments = parser.parse_args()
    main(rules_path=arguments.rules, pool_path=arguments.pool)
