"""B3: threshold-sensitivity figures for the global association rules (TODO Stage 6).

Post-hoc and descriptive. The model stays as frozen (1% support, 2 items, confidence 0.3). Test is never read.

Steps:
  1. Mine one FP-Growth pool on train at 0.3% support (bounded at 3 items), verify every count in Python.
  2. Reproduce the 18-configuration protocol grid from that pool and check it against the documented result.
  3. Vary support and confidence one at a time around the selected configuration, scored on validation.
  4. Repeat the support sweep inside train only (fit Dec 2010 - May 2011, score Jun - Jul 2011), so the shape of
     the curve is not just a property of the validation months that were used for selection.

Weka pools go to build/ (git-ignored). Figures 23-25 and tables go to results/ (new files only).

Usage:
  .venv/bin/python scripts/analysis_weka_inputs.py               # once
  .venv/bin/python scripts/analysis_threshold_sensitivity.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pandas as pd
from reportlab.graphics.shapes import Circle, Line, Rect, String
from reportlab.lib import colors

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from analysis_rfm_clusters import AXIS, GRID, INK, MUTED, tint  # noqa: E402
from score_experiments import load_inputs  # noqa: E402
from src.model_metrics import decode_rules, masked_cases, popularity  # noqa: E402
from src.plotting import PALETTE, figure, note, save  # noqa: E402
from src.rule_review import selection_config  # noqa: E402
from src.threshold_sensitivity import (SENSITIVITY, inner_split, plateau, protocol_grid, rules_at_support,  # noqa: E402
                                       score_configs, sweeps, transactions_text, with_mined_support)
from src.weka_local import run_bridge  # noqa: E402

DOCUMENTED = {"rules_at_grid_supports": [3242, 218, 0], "selected_rules": 738, "selected_hits": 405,
              "eligible_baskets": 2944, "popularity_hits": 82}
OFFICIAL_GRID = ROOT / "results/tables/models/association_validation_grid.csv"
LEN_COLOURS = {2: PALETTE[0], 3: PALETTE[1]}


def read_rules(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"antecedent": "string", "consequent": "string"})


def mine_pool(transactions_file: Path, train_transactions, name: str) -> tuple[pd.DataFrame, dict]:
    runs = ROOT / "build/weka_runs" / name
    run_bridge("rules", ROOT / "build/weka_inputs/product_codes.txt", transactions_file, runs,
               SENSITIVITY["floor_support"], 1, "fpgrowth_bounded_only", log_path=runs / "console.log")
    bench = pd.read_csv(runs / "benchmark.csv").iloc[0].to_dict()
    pool = decode_rules(read_rules(runs / "fpgrowth_s0_rules.csv"), train_transactions)  # asserts every count
    return with_mined_support(pool, SENSITIVITY["floor_support"]), bench


def line_panel(drawing, series, x, y, width, height, xlim, ylim, title, xlabel, ylabel, xticks, yticks,
               log_x=False, log_y=False, xfmt="{:g}", yfmt="{:g}", shade=None, references=(), marks=(), legend_gap=175):
    """series: [(label, xs, ys, colour)]; shade: (x0, x1, text); references: [(y, text)]; marks: [(x, y, text)]."""
    fx = math.log10 if log_x else (lambda v: v)
    fy = math.log10 if log_y else (lambda v: v)
    px = lambda v: x + width * (fx(v) - fx(xlim[0])) / (fx(xlim[1]) - fx(xlim[0]))  # noqa: E731
    py = lambda v: y + height * (fy(v) - fy(ylim[0])) / (fy(ylim[1]) - fy(ylim[0]))  # noqa: E731
    drawing.add(String(x, y + height + 30, title, fontName="Helvetica-Bold", fontSize=12, fillColor=INK))
    if shade:
        drawing.add(Rect(px(shade[0]), y, px(shade[1]) - px(shade[0]), height, fillColor=tint("#94a3b8", 0.85), strokeColor=None))
        drawing.add(String((px(shade[0]) + px(shade[1])) / 2, y + height - 12, shade[2], fontSize=8, fillColor=MUTED,
                           textAnchor="middle"))
    for tick in yticks:
        drawing.add(Line(x, py(tick), x + width, py(tick), strokeColor=GRID, strokeWidth=0.6))
        drawing.add(String(x - 6, py(tick) - 3, yfmt.format(tick), fontSize=8, fillColor=MUTED, textAnchor="end"))
    for tick in xticks:
        drawing.add(Line(px(tick), y, px(tick), y - 4, strokeColor=AXIS))
        drawing.add(String(px(tick), y - 14, xfmt.format(tick), fontSize=8, fillColor=MUTED, textAnchor="middle"))
    drawing.add(Line(x, y, x + width, y, strokeColor=AXIS))
    drawing.add(Line(x, y, x, y + height, strokeColor=AXIS))
    drawing.add(String(x + width / 2, y - 30, xlabel, fontSize=9.5, fillColor=INK, textAnchor="middle"))
    drawing.add(String(x - 40, y + height + 10, ylabel, fontSize=9.5, fillColor=INK))
    for value, text in references:
        drawing.add(Line(x, py(value), x + width, py(value), strokeColor=MUTED, strokeDashArray=[4, 3]))
        drawing.add(String(x + 6, py(value) - 11, text, fontSize=8, fillColor=MUTED))
    for label, xs, ys, colour in series:
        points = [(px(a), py(b)) for a, b in zip(xs, ys) if xlim[0] <= a <= xlim[1] and ylim[0] <= b <= ylim[1]]
        for (x0, y0), (x1, y1) in zip(points, points[1:]):
            drawing.add(Line(x0, y0, x1, y1, strokeColor=colors.HexColor(colour), strokeWidth=2))
        for px_, py_ in points:
            drawing.add(Circle(px_, py_, 2.6, fillColor=colors.HexColor(colour), strokeColor=colors.white, strokeWidth=0.5))
    for xv, yv, text, *flag in marks:
        below = bool(flag and flag[0])
        drawing.add(Circle(px(xv), py(yv), 6, fillColor=None, strokeColor=INK, strokeWidth=1.4))
        drawing.add(String(px(xv) + 9, py(yv) - 14 if below else py(yv) + 6, text, fontSize=8.5, fillColor=INK))
    for i, (label, *_, colour) in enumerate(series):
        lx = x + i * legend_gap
        drawing.add(Line(lx, y + height + 12, lx + 16, y + height + 12, strokeColor=colors.HexColor(colour), strokeWidth=2))
        drawing.add(String(lx + 21, y + height + 9, label, fontSize=8.5, fillColor=INK))


def curve(frame, varied, max_len, column):
    part = frame.loc[frame["varied"].eq(varied) & frame["max_len"].eq(max_len)]
    key = "min_support" if varied == "support" else "min_confidence"
    return part[key].tolist(), part[column].tolist()


def by_len(frame, varied, column, scale=1.0, suffix=""):
    return [(f"{length}-item rules{suffix}", xs, [v * scale for v in ys], LEN_COLOURS[length])
            for length in SENSITIVITY["max_lens"] for xs, ys in [curve(frame, varied, length, column)]]


def main(root: Path = ROOT) -> dict:
    inputs = root / "build/weka_inputs"
    if not (inputs / "train_transactions.txt").exists():
        raise SystemExit("Missing build/weka_inputs/. Run: .venv/bin/python scripts/analysis_weka_inputs.py")
    figures, tables = root / "results/figures", root / "results/tables/analysis"
    tables.mkdir(parents=True, exist_ok=True)
    config = selection_config(root)
    protocol, k = config["protocol"], config["protocol"]["rules"]["recommendation_k"]
    seed = protocol["rules"]["completion_seed"]

    baskets, grouped = load_inputs()
    ids = {split: baskets.loc[baskets["Split"].eq(split)].sort_values("InvoiceNo")["InvoiceNo"].tolist()
           for split in ["train", "validation"]}
    train = [grouped[i] for i in ids["train"]]
    cases = masked_cases(ids["validation"], [grouped[i] for i in ids["validation"]], seed)
    popular = popularity(train)

    # 1-2. Full-train pool and the protocol grid
    pool, bench = mine_pool(inputs / "train_transactions.txt", train, "sensitivity_train_s0003")
    grid = protocol_grid(pool, cases, popular, protocol)
    at_grid = [len(rules_at_support(pool, s)) for s in protocol["rules"]["requested_min_support_grid"]]
    top = grid.iloc[0]
    checks = {"rules_at_grid_supports": at_grid, "selected_rules": int(top["rule_count"]), "selected_hits": int(top["hits"]),
              "eligible_baskets": int(top["eligible_baskets"]),
              "popularity_hits": int(score_configs(pool, [(0.05, 2, 0.3)], cases, popular, protocol).iloc[0]["hits"])}
    reproduced = checks == DOCUMENTED and (top["min_support"], top["max_len"], top["min_confidence"]) == (0.01, 2, 0.3)
    if not reproduced:
        raise SystemExit(f"Protocol grid does not reproduce the documented selection: {checks}")
    grid.to_csv(tables / "threshold_protocol_grid.csv", index=False)
    if OFFICIAL_GRID.exists():
        official = pd.read_csv(OFFICIAL_GRID)
        keys = ["min_support", "max_len", "min_confidence"]
        merged = official.merge(grid, on=keys, suffixes=("_official", "_local"))
        same = len(merged) == len(official) == 18 and (merged["hits_official"] == merged["hits_local"]).all() \
            and (merged["rule_count_official"] == merged["rule_count_local"]).all()
        print(f"Official association_validation_grid.csv: {'IDENTICAL' if same else 'DIFFERENT'} hits and rule counts")

    # 3. One-at-a-time sweeps on validation
    sweep = sweeps(pool, cases, popular, protocol, config)
    sweep.insert(0, "scored_on", "validation (Aug-Sep 2011)")

    # 4. Inner check inside train only
    inner = inner_split(baskets, grouped)
    codes = (inputs / "product_codes.txt").read_text(encoding="utf-8").split()
    inner_file = inputs / "inner_train_transactions.txt"
    inner_file.write_text(transactions_text(inner["inner_train"]["transactions"], codes), encoding="utf-8")
    inner_pool, inner_bench = mine_pool(inner_file, inner["inner_train"]["transactions"], "sensitivity_inner_s0003")
    inner_cases = masked_cases(inner["inner_holdout"]["ids"], inner["inner_holdout"]["transactions"], seed)
    inner_popular = popularity(inner["inner_train"]["transactions"])
    inner_sweep = score_configs(inner_pool, [(s, length, config["min_confidence"]) for length in SENSITIVITY["max_lens"]
                                             for s in SENSITIVITY["support_sweep"]], inner_cases, inner_popular, protocol)
    inner_sweep.insert(0, "varied", "support")
    inner_sweep.insert(0, "scored_on", "inner holdout (Jun-Jul 2011, train only)")
    inner_sweep["in_protocol_grid"] = False
    pd.concat([sweep, inner_sweep], ignore_index=True).to_csv(tables / "threshold_sensitivity_sweeps.csv", index=False)

    # Summary numbers
    def row(frame, support, length, confidence):
        hit = frame.loc[frame["min_support"].eq(support) & frame["max_len"].eq(length) & frame["min_confidence"].eq(confidence)]
        return hit.iloc[0]
    selected = row(sweep, 0.01, 2, 0.3)
    support2 = sweep.loc[sweep["varied"].eq("support") & sweep["max_len"].eq(2)]
    conf2 = sweep.loc[sweep["varied"].eq("confidence") & sweep["max_len"].eq(2)]
    best_support, best_conf = support2.loc[support2["hits"].idxmax()], conf2.loc[conf2["hits"].idxmax()]
    tolerance = math.ceil(0.005 * len(cases))  # half a percentage point of HitRate
    inner2 = inner_sweep.loc[inner_sweep["max_len"].eq(2)]
    summary = pd.DataFrame([
        ("Validation baskets scored", len(cases)), ("Popularity baseline hits", checks["popularity_hits"]),
        ("Selected (1%, 2 items, conf 0.3): rules", int(selected["rule_count"])),
        ("Selected: hits", int(selected["hits"])), ("Selected: HitRate@5", round(selected["hit_rate_at_5"], 4)),
        ("Best support in sweep (2 items, conf 0.3)", best_support["min_support"]),
        ("  its rules", int(best_support["rule_count"])), ("  its HitRate@5", round(best_support["hit_rate_at_5"], 4)),
        ("Best confidence in sweep (1%, 2 items)", best_conf["min_confidence"]),
        ("  its HitRate@5", round(best_conf["hit_rate_at_5"], 4)),
        ("Confidence range within 0.5 pt of best", "{:g}-{:g}".format(*plateau(conf2, "min_confidence", int(best_conf["hits"]), tolerance))),
        ("Inner holdout baskets scored", len(inner_cases)),
        ("Inner holdout: HitRate@5 at 1%", round(row(inner_sweep, 0.01, 2, 0.3)["hit_rate_at_5"], 4)),
        ("Inner holdout: best support", inner2.loc[inner2["hits"].idxmax(), "min_support"]),
        ("Inner holdout: its HitRate@5", round(inner2["hit_rate_at_5"].max(), 4)),
        ("Full-train pool at 0.3%: rules (<= 3 items) / Weka ms", f"{int(bench['reported_max3_rules'])} / {bench['fit_and_rule_generation_ms']:.0f}"),
    ], columns=["item", "value"])
    summary.to_csv(tables / "threshold_sensitivity_summary.csv", index=False)

    source = "Validation HitRate@5 (Aug–Sep 2011). Post-hoc: the frozen model is unchanged and test is not used."
    pct = lambda v: f"{v:g}%"  # noqa: E731
    support_ticks = [0.003, 0.005, 0.01, 0.02, 0.03, 0.05]
    to_pct = lambda frame_series: [(label, [x * 100 for x in xs], ys, c) for label, xs, ys, c in frame_series]  # noqa: E731
    base_rate = checks["popularity_hits"] / len(cases) * 100
    sel_rate = selected["hit_rate_at_5"] * 100

    # Figure 23: support
    d = figure("How sensitive is the rule model to minimum support?", source)
    line_panel(d, to_pct(by_len(sweep, "support", "hit_rate_at_5", 100)), 110, 110, 410, 390, (0.3, 5), (0, 20),
               "Validation HitRate@5 (%)", "Minimum support (%, log scale)", "", [t * 100 for t in support_ticks],
               range(0, 21, 5), log_x=True, xfmt="{:g}", shade=(0.3, 1, "below the protocol grid"),
               references=[(base_rate, f"popularity only {base_rate:.2f}%")],
               marks=[(1, sel_rate, f"selected {sel_rate:.2f}%")])
    line_panel(d, to_pct(by_len(sweep, "support", "rule_count")), 640, 110, 410, 390, (0.3, 5), (1, 200000),
               "Number of rules (log scale)", "Minimum support (%, log scale)", "", [t * 100 for t in support_ticks],
               (1, 10, 100, 1000, 10000, 100000), log_x=True, log_y=True, yfmt="{:,.0f}",
               shade=(0.3, 1, "below the protocol grid"), marks=[(1, int(selected["rule_count"]), f"{int(selected['rule_count'])} rules", True)])
    note(d, "Confidence fixed at 0.3, lift ≥ 1.1, joint count ≥ 20. Protocol grid: 1%, 2%, 5%. At 5% no rule passes, "
            "so the model falls back to popularity.")
    save(d, figures / "23_threshold_support_sensitivity.svg")

    # Figure 24: confidence
    d = figure("How sensitive is the rule model to minimum confidence?", source)
    line_panel(d, by_len(sweep, "confidence", "hit_rate_at_5", 100), 110, 110, 410, 390, (0.1, 0.9), (0, 20),
               "Validation HitRate@5 (%)", "Minimum confidence", "", [0.1, 0.3, 0.5, 0.7, 0.9], range(0, 21, 5),
               references=[(base_rate, f"popularity only {base_rate:.2f}%")], marks=[(0.3, sel_rate, f"selected {sel_rate:.2f}%")])
    line_panel(d, by_len(sweep, "confidence", "rule_coverage", 100), 640, 110, 410, 390, (0.1, 0.9), (0, 100),
               "Baskets with at least one rule recommendation (%)", "Minimum confidence", "", [0.1, 0.3, 0.5, 0.7, 0.9],
               range(0, 101, 20), marks=[(0.3, selected["rule_coverage"] * 100, f"{selected['rule_coverage'] * 100:.1f}%")])
    note(d, "Support fixed at 1%. Protocol grid: 0.3, 0.5, 0.7. Below 0.3 HitRate barely changes; above it, "
            "coverage and HitRate fall together.")
    save(d, figures / "24_threshold_confidence_sensitivity.svg")

    # Figure 25: inner check
    d = figure("Is the support curve specific to the validation months?",
               "2-item rules, confidence 0.3. Same procedure, scored on two different later periods. Test is not used.")
    both = [("Fit on train, score validation (Aug–Sep 2011)", [s * 100 for s in support2["min_support"]],
             (support2["hit_rate_at_5"] * 100).tolist(), PALETTE[0]),
            ("Fit Dec–May, score Jun–Jul 2011 (train only)", [s * 100 for s in inner2["min_support"]],
             (inner2["hit_rate_at_5"] * 100).tolist(), PALETTE[2])]
    line_panel(d, both, 110, 110, 900, 390, (0.3, 5), (0, 20), "HitRate@5 (%)", "Minimum support (%, log scale)", "",
               [t * 100 for t in support_ticks], range(0, 21, 5), log_x=True, shade=(0.3, 1, "below the protocol grid"), legend_gap=330)
    note(d, f"Validation: {len(cases):,} baskets. Inner holdout: {len(inner_cases):,} baskets. "
            "Each curve uses its own training period's popularity fallback.")
    save(d, figures / "25_threshold_inner_check.svg")

    print(json.dumps(checks))
    print(summary.to_string(index=False))
    return {"grid": grid, "sweep": sweep, "inner": inner_sweep, "summary": summary, "checks": checks}


if __name__ == "__main__":
    main()
