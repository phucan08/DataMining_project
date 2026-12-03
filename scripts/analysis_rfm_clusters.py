"""B1 supplementary analysis: RFM box plots and a cluster overview.

Outputs (new files only; frozen artifacts are never written):
  results/tables/analysis/rfm_boxplot_stats.csv
  results/figures/17_train_rfm_boxplots.svg
and, only when results/tables/models/cluster_assignments_train.csv exists:
  results/tables/analysis/cluster_overview.csv
  results/figures/18_cluster_rfm_boxplots.svg
  results/figures/19_cluster_overview.svg

--assignments PATH uses another label file (e.g. build/rebuilt/cluster_assignments_train.csv from
scripts/analysis_rebuild_clusters.py). Then every output goes to build/rebuilt/ instead of results/,
and the figures are stamped "local rebuild", so unofficial labels never reach results/ or the report.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from reportlab.graphics.shapes import Circle, Line, Rect, String
from reportlab.lib import colors

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.plotting import PALETTE, bars, figure, note, save  # noqa: E402
from src.rfm_analysis import RFM_COLUMNS, attach_segments, box_stats, cluster_overview, load_train_rfm  # noqa: E402

UNITS = {"Recency": "days since last purchase", "Frequency": "invoices", "Monetary": "GBP, gross before returns"}
INK = colors.HexColor("#0f172a")
MUTED = colors.HexColor("#475569")
GRID = colors.HexColor("#e2e8f0")
AXIS = colors.HexColor("#94a3b8")


def tint(hex_color: str, amount: float) -> colors.Color:
    """Blend a color toward white (ReportLab's SVG renderer ignores opacity)."""
    base = colors.HexColor(hex_color)
    return colors.Color(*(channel + (1 - channel) * amount for channel in (base.red, base.green, base.blue)))


def raw_ticks(max_raw: float) -> list[float]:
    """Readable original-unit ticks for a log1p axis: 0, 1, 10, 100, ... up to the data maximum."""
    ticks = [0.0]
    for power in range(0, int(math.log10(max(max_raw, 1))) + 2):
        for lead in (1, 3):
            value = lead * 10 ** power
            if value <= max_raw * 1.05:
                ticks.append(float(value))
    return ticks


def box_panel(drawing, groups, x, y, width, height, title, unit):
    """Draw vertical box plots on a log1p axis. groups: [(label, stats, color)]."""
    top = max(stats["max"] for _, stats, _ in groups)
    top = top * 1.04 if top > 0 else 1.0

    def ypos(value):
        return y + height * value / top

    drawing.add(String(x, y + height + 26, title, fontName="Helvetica-Bold", fontSize=12, fillColor=INK))
    drawing.add(String(x, y + height + 11, f"{unit}; log1p axis", fontSize=9, fillColor=MUTED))
    for tick in raw_ticks(max(stats["max_raw"] for _, stats, _ in groups)):
        ty = ypos(math.log1p(tick))
        drawing.add(Line(x, ty, x + width, ty, strokeColor=GRID, strokeWidth=0.6))
        label = f"{tick:,.0f}"
        drawing.add(String(x - 6, ty - 3, label, fontSize=8, fillColor=MUTED, textAnchor="end"))
    drawing.add(Line(x, y, x, y + height, strokeColor=AXIS))
    slot = width / len(groups)
    box_width = min(70, slot * 0.45)
    for i, (label, stats, color) in enumerate(groups):
        cx = x + slot * (i + 0.5)
        fill = colors.HexColor(color)
        drawing.add(Line(cx, ypos(stats["whisker_low"]), cx, ypos(stats["q1"]), strokeColor=INK, strokeWidth=1))
        drawing.add(Line(cx, ypos(stats["q3"]), cx, ypos(stats["whisker_high"]), strokeColor=INK, strokeWidth=1))
        for end in ("whisker_low", "whisker_high"):
            drawing.add(Line(cx - box_width / 4, ypos(stats[end]), cx + box_width / 4, ypos(stats[end]), strokeColor=INK))
        drawing.add(Rect(cx - box_width / 2, ypos(stats["q1"]), box_width, max(ypos(stats["q3"]) - ypos(stats["q1"]), 0.8),
                         fillColor=tint(color, 0.72), strokeColor=fill, strokeWidth=1.2))
        drawing.add(Line(cx - box_width / 2, ypos(stats["median"]), cx + box_width / 2, ypos(stats["median"]),
                         strokeColor=INK, strokeWidth=2.5))
        for value in stats["outliers"]:
            drawing.add(Circle(cx, ypos(value), 1.8, fillColor=tint(color, 0.35), strokeColor=None))
        drawing.add(String(cx, y - 16, label, fontSize=10, fillColor=INK, textAnchor="middle"))
        drawing.add(String(cx, y - 29, f"median {stats['median_raw']:,.0f} · n={stats['n']:,}", fontSize=8.5,
                           fillColor=MUTED, textAnchor="middle"))


def stats_rows(group_name, frame):
    rows, stats_by_column = [], {}
    for column in RFM_COLUMNS:
        stats = box_stats(frame[column])
        stats_by_column[column] = stats
        rows.append({"group": group_name, "feature": column, **{k: v for k, v in stats.items() if k != "outliers"}})
    return rows, stats_by_column


def main(root: Path = ROOT, assignments: Path | None = None) -> dict:
    official = root / "results/tables/models/cluster_assignments_train.csv"
    is_official = assignments is None or Path(assignments).resolve() == official.resolve()
    assignments_path = official if is_official else Path(assignments)
    base = root / "results" if is_official else root / "build/rebuilt"
    figures = base / "figures"
    tables = base / "tables/analysis"
    tables.mkdir(parents=True, exist_ok=True)
    rfm, baskets = load_train_rfm(root)

    rows, overall = stats_rows("all_train_customers", rfm)
    drawing = figure("Train RFM box plots", f"All {len(rfm):,} train customer profiles at cutoff 2011-08-01; "
                     "boxes = quartiles, whiskers = 1.5 × IQR on the log1p scale, dots = customers beyond the whiskers.")
    for i, column in enumerate(RFM_COLUMNS):
        box_panel(drawing, [("All customers", overall[column], PALETTE[i])], 110 + i * 340, 120, 250, 380, column, UNITS[column])
    note(drawing, "Supplementary to Figure 6. No customers removed; Monetary is gross merchandise purchases before returns.")
    save(drawing, figures / "17_train_rfm_boxplots.svg")
    produced = ["17_train_rfm_boxplots.svg"]

    source = "Frozen train K-means labels" if is_official else f"LOCAL REBUILD labels ({assignments_path.name}), not the frozen model"
    overview = None
    if assignments_path.exists():
        segmented = attach_segments(rfm, pd.read_csv(assignments_path, dtype={"CustomerID": "string"}))
        segments = sorted(segmented["Segment"].unique())
        per_segment = {}
        for name in segments:
            segment_rows, per_segment[name] = stats_rows(name, segmented.loc[segmented["Segment"].eq(name)])
            rows += segment_rows
        drawing = figure("RFM by customer segment (K = 2)", f"{source}; same box-plot rules as Figure 17.")
        for i, column in enumerate(RFM_COLUMNS):
            groups = [(name, per_segment[name][column], PALETTE[j % len(PALETTE)]) for j, name in enumerate(segments)]
            box_panel(drawing, groups, 110 + i * 340, 120, 250, 380, column, UNITS[column])
        note(drawing, "Clusters were fit on log-z RFM features; segment names are labels, not churn or profit classes.")
        save(drawing, figures / "18_cluster_rfm_boxplots.svg")

        overview = cluster_overview(segmented, baskets)
        overview.to_csv(tables / "cluster_overview.csv", index=False)
        drawing = figure("Customer segment overview", f"Share of train customers, identified train baskets and gross purchase value. {source}.")
        shares = [(overview[c] * 100).tolist() for c in ["customer_share", "train_basket_share", "gross_value_share"]]
        transposed = [list(values) for values in zip(*shares)]
        bars(drawing, transposed, ["Customers", "Train baskets", "Gross value"], 110, 130, 880, 360,
             "Share of total (%)", series_labels=segments)
        note(drawing, "Identified, fully attributed train invoices only; guest baskets have no segment.")
        save(drawing, figures / "19_cluster_overview.svg")
        produced += ["18_cluster_rfm_boxplots.svg", "19_cluster_overview.svg"]
    else:
        print(f"Skipped cluster figures: {assignments_path} not found. Wait for the official results/ push, "
              "or use --assignments build/rebuilt/cluster_assignments_train.csv (local rebuild).")

    pd.DataFrame(rows).to_csv(tables / "rfm_boxplot_stats.csv", index=False)
    print(f"Customers: {len(rfm):,}. Labels: {'official' if is_official else 'local rebuild'}. "
          f"Figures in {figures.relative_to(root)}: {', '.join(produced)}")
    return {"customers": len(rfm), "figures": produced, "overview": overview, "official": is_official}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--assignments", type=Path, help="cluster label CSV to use instead of the official one")
    main(assignments=parser.parse_args().assignments)
