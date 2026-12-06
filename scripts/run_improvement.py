"""Step 3: improvement experiments for the repurchase classifier (design fixed in src/classifier_improvement.py).

    .venv/bin/python scripts/run_improvement.py               # ~10 min; finished configurations are reused
    .venv/bin/python scripts/run_improvement.py --fresh       # rerun everything
    .venv/bin/python scripts/run_improvement.py --report-only # tables and figure from existing runs

Inputs:  data/classification/repurchase_full_{train,later}.arff (built by scripts/run_classifiers.py if missing)
Outputs: results/classification/improvement/<METHOD>__<features>/  models, reports, per-fold results
         results/tables/classification/improvement_{folds,summary,comparisons,later}.csv, improvement_selection.json
         results/figures/31_classification_improvement.svg
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
from reportlab.graphics.shapes import Circle, Line, Rect, String
from reportlab.lib import colors

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.classifier_improvement import (FEATURES, IMPROVE, INITIAL, comparisons, compare, configurations,  # noqa: E402
                                        select, summarize)
from src.plotting import PALETTE, figure, note, save  # noqa: E402
from src.repurchase_data import CLASSIFICATION  # noqa: E402
from src.weka_local import compile_java, java_command  # noqa: E402

DATA = ROOT / "data/classification"
OUT = ROOT / "results/classification/improvement"
TABLES = ROOT / "results/tables/classification"
FIGURE = ROOT / "results/figures/31_classification_improvement.svg"
NAMES = {"BASELINE": "Baseline (majority)", "DECISIONTREE": "Decision tree", "NAIVEBAYES": "Naive Bayes",
         "RANDOMFOREST": "Random forest"}


def folder(config: dict) -> Path:
    return OUT / f"{config['method']}__{config['features']}"


def run(configs: list[dict], fresh: bool) -> None:
    train, later = DATA / "repurchase_full_train.arff", DATA / "repurchase_full_later.arff"
    if not (train.is_file() and later.is_file()):
        from run_classifiers import build_data
        build_data()
    compile_java("WekaClassifierRunner.java", "SegmentedClassifier.java")
    for i, config in enumerate(configs, 1):
        out = folder(config)
        done = (out / f"{config['method']}_{config['features']}_folds.csv").is_file() and (out / "metrics.csv").is_file()
        if done and not fresh:
            print(f"[{i}/{len(configs)}] {config['config']}: reusing {out.relative_to(ROOT)}")
            continue
        if out.exists():
            shutil.rmtree(out)
        print(f"[{i}/{len(configs)}] {config['config']} ...", flush=True)
        subprocess.run(java_command(
            "WekaClassifierRunner", "--method", config["method"], "--train", train, "--test", later, "--out", out,
            "--keep", ",".join(FEATURES[config["features"]]), "--folds", IMPROVE["folds"], "--repeats", IMPROVE["repeats"],
            "--seed", IMPROVE["seed"], "--positive", CLASSIFICATION["positive_class"], "--label", config["features"]),
            check=True, cwd=ROOT, stdout=subprocess.DEVNULL)


def collect(configs: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    folds, later = [], []
    for config in configs:
        out = folder(config)
        part = pd.read_csv(out / f"{config['method']}_{config['features']}_folds.csv")
        expected = IMPROVE["folds"] * IMPROVE["repeats"]
        if len(part) != expected:
            raise SystemExit(f"{config['config']}: {len(part)} fold rows, expected {expected}. Rerun with --fresh.")
        folds.append(part.assign(config=config["config"], features=config["features"]))
        metrics = pd.read_csv(out / "metrics.csv")
        later.append(metrics.loc[metrics["phase"].eq("test")].assign(config=config["config"]))
    later_table = pd.concat(later, ignore_index=True)[
        ["config", "method", "label", "instances", "accuracy", "precision", "recall", "f1", "auc", "build_ms", "predict_ms"]]
    return pd.concat(folds, ignore_index=True), later_table.rename(columns={"label": "features"})


def display(config: str) -> str:
    method, features = config.split("|")
    if method.startswith("SEGMENTED_"):
        return f"{NAMES[method.removeprefix('SEGMENTED_')]}, one per segment · {features}"
    return f"{NAMES[method]} · {features}" if method != "BASELINE" else NAMES[method]


def draw(summary: pd.DataFrame, later: pd.DataFrame, selected: str) -> None:
    order = [c["config"] for c in configurations()]
    summary = summary.set_index("config").loc[order]
    later = later.set_index("config").loc[order]
    row_h, top = 25, 120
    height = top + row_h * len(order) + 80
    drawing = figure("Repurchase classifiers: which changes improve AUC?",
                     f"10 x 10-fold CV on {int(summary['runs'].iloc[0])} folds each (left, mean with corrected 95% interval) "
                     "and the later snapshot (right, one fit). Filled dot: selected model; ring: Step 2 model.",
                     width=1100, height=height)
    panels = [(400, 330, "Cross-validation AUC (train snapshot)", summary["auc"], summary["auc_ci_low"], summary["auc_ci_high"]),
              (770, 290, "AUC on the later snapshot", later["auc"], None, None)]
    lo, hi = 0.45, 0.82
    method_colour = {"BASELINE": "#64748b", "DECISIONTREE": PALETTE[0], "NAIVEBAYES": PALETTE[1], "RANDOMFOREST": PALETTE[2]}
    y0 = height - top
    for x, width, title, values, low, high in panels:
        px = lambda v: x + width * (v - lo) / (hi - lo)  # noqa: E731
        drawing.add(String(x, y0 + 22, title, fontName="Helvetica-Bold", fontSize=12))
        for tick in [0.5, 0.6, 0.7, 0.8]:
            drawing.add(Line(px(tick), y0 + 8, px(tick), y0 - row_h * len(order), strokeColor=colors.HexColor("#e2e8f0")))
            drawing.add(String(px(tick), y0 - row_h * len(order) - 14, f"{tick:.1f}", fontSize=9, textAnchor="middle"))
        for i, config in enumerate(order):
            y = y0 - row_h * i - row_h / 2
            method = config.split("|")[0].removeprefix("SEGMENTED_")
            colour = colors.HexColor(method_colour[method])
            if low is not None:
                drawing.add(Line(px(low.iloc[i]), y, px(high.iloc[i]), y, strokeColor=colour, strokeWidth=1.6))
            value = values.iloc[i]
            is_selected, is_initial = config == selected, config == "|".join(INITIAL)
            drawing.add(Circle(px(value), y, 4.5, fillColor=colour if not is_initial or is_selected else colors.white,
                               strokeColor=colour, strokeWidth=1.6))
            drawing.add(String(px(value) + 8, y + 4, f"{value:.3f}", fontSize=8, fillColor=colors.HexColor("#334155")))
            if x == panels[0][0]:
                label = display(config) + ("  ◀ selected" if is_selected else "") + ("  ◀ Step 2" if is_initial else "")
                drawing.add(String(36, y - 3, label, fontSize=9.5,
                                   fontName="Helvetica-Bold" if (is_selected or is_initial) else "Helvetica"))
                if i % 2 == 0:
                    drawing.add(Rect(30, y - row_h / 2, 1040, row_h, fillColor=colors.HexColor("#f8fafc"), strokeColor=None))
    # Draw the row bands underneath: move them to the back.
    bands = [item for item in drawing.contents if isinstance(item, Rect) and item.fillColor == colors.HexColor("#f8fafc")]
    others = [item for item in drawing.contents if item not in bands]
    drawing.contents = others[:1] + bands + others[1:]
    note(drawing, "AUC of 'buys again within 90 days'. Baseline always predicts the majority class (AUC 0.5). "
                  "Later snapshot: features at 2011-09-10, label from the next 90 days.")
    save(drawing, FIGURE)


def main(fresh: bool, report_only: bool) -> None:
    configs = configurations()
    if not report_only:
        run(configs, fresh)
    folds, later = collect(configs)
    ratio = 1 / (IMPROVE["folds"] - 1)  # test/train size ratio within one CV
    summary = summarize(folds, ratio, IMPROVE["alpha"])
    table = compare(folds, comparisons(), ratio, IMPROVE["alpha"])
    selected = select(summary)
    initial = "|".join(INITIAL)
    final = compare(folds, [{"family": "selection", "candidate": selected, "reference": initial}], ratio, IMPROVE["alpha"]) \
        if selected != initial else pd.DataFrame()

    TABLES.mkdir(parents=True, exist_ok=True)
    folds.to_csv(TABLES / "improvement_folds.csv", index=False)
    summary.to_csv(TABLES / "improvement_summary.csv", index=False)
    table.to_csv(TABLES / "improvement_comparisons.csv", index=False)
    later.to_csv(TABLES / "improvement_later.csv", index=False)
    selection = {"design": IMPROVE, "initial": initial, "selected": selected,
                 "selected_vs_initial": final.to_dict(orient="records")}
    (TABLES / "improvement_selection.json").write_text(json.dumps(selection, indent=2, default=float) + "\n", encoding="utf-8")
    draw(summary, later, selected)

    with pd.option_context("display.width", 200, "display.float_format", "{:.4f}".format, "display.max_rows", 100):
        print(summary[["config", "accuracy", "f1", "auc", "auc_ci_low", "auc_ci_high", "build_ms", "predict_ms"]]
              .sort_values("auc", ascending=False).to_string(index=False))
        print(table[["family", "candidate", "reference", "auc_mean_difference", "auc_p", "auc_p_holm",
                     "accuracy_mean_difference", "accuracy_p_holm"]].to_string(index=False))
        print(later.sort_values("auc", ascending=False)[["config", "accuracy", "f1", "auc"]].to_string(index=False))
    print(f"Selected: {selected} (initial {initial})")
    if not final.empty:
        print(final[["auc_mean_difference", "auc_ci_low", "auc_ci_high", "auc_p", "accuracy_mean_difference", "accuracy_p"]]
              .to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    arguments = parser.parse_args()
    main(arguments.fresh, arguments.report_only)
