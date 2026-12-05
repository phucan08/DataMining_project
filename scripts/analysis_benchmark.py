"""B5: Apriori vs FP-Growth timing and memory, mining timed separately from rule generation.

Runs src/WekaTimingBench.java once per fit (fresh JVM, SerialGC, fixed -Xmx) on:
  matched   the project's 500-invoice train subset at 2% / 5%     (same data as Figure 9)
  full      all 11,044 train invoices at 1% / 2% / 5%
  scale_N   nested random train subsets of N invoices at 2%       (how cost grows with data size)
Train only; validation and test are never read. Measurements are specific to this machine.

Raw runs go to build/benchmark/ (resumable: finished runs are kept). Tables and figures 29-30 go to results/.

Usage:
  .venv/bin/python scripts/analysis_weka_inputs.py        # once
  .venv/bin/python scripts/analysis_benchmark.py          # long: full-train Apriori at 1% can take many minutes
  .venv/bin/python scripts/analysis_benchmark.py --quick  # matched subset + small scaling sizes only
  .venv/bin/python scripts/analysis_benchmark.py --report-only   # redraw from build/benchmark/runs.csv
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from reportlab.graphics.shapes import String

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from analysis_rfm_clusters import INK, MUTED  # noqa: E402
from analysis_threshold_sensitivity import line_panel  # noqa: E402
from src.benchmark_analysis import BENCH, agreement, nested_subsets, plan, speed_ratio, summarize  # noqa: E402
from src.plotting import PALETTE, bars, figure, note, save  # noqa: E402
from src.weka_local import compile_java, java_command, weka_paths  # noqa: E402

INPUTS = ROOT / "build/weka_inputs"
WORK = ROOT / "build/benchmark"
RUNS = WORK / "runs.csv"
COLOURS = {"apriori": PALETTE[1], "fpgrowth": PALETTE[0]}
NAMES = {"apriori": "Apriori", "fpgrowth": "FP-Growth"}


def machine() -> dict:
    cpu = platform.processor()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    memory = None
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        memory = int(meminfo.read_text().split()[1]) // 1024
    java = subprocess.run([weka_paths()[0], "-version"], capture_output=True, text=True).stderr.splitlines()
    return {"os": platform.platform(), "cpu": cpu or "unknown", "logical_cpus": __import__("os").cpu_count(),
            "ram_mb": memory, "java": java[0] if java else "unknown", "jvm_heap": BENCH["jvm_heap"],
            "jvm_options": BENCH["jvm_options"]}


def datasets(quick: bool) -> tuple[list, dict]:
    """Benchmark datasets and the transaction file for each."""
    lines = (INPUTS / "train_transactions.txt").read_text(encoding="utf-8").splitlines()
    files = {"matched": INPUTS / "paired_subset_transactions.txt", "full": INPUTS / "train_transactions.txt"}
    sizes = [s for s in BENCH["scaling_sizes"] if not quick or s <= 2000]
    for size, rows in nested_subsets(len(lines), sizes, BENCH["seed"]).items():
        path = WORK / "inputs" / f"scale_{size}.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines[i] for i in rows) + "\n", encoding="utf-8")
        files[f"scale_{size}"] = path
    both = lambda seconds: {a: seconds for a in ("apriori", "fpgrowth")}  # noqa: E731
    entries = [("matched", s, BENCH["matched_repeats"], both(120)) for s in BENCH["matched_supports"]]
    if not quick:
        entries += [("full", s, BENCH["full_repeats"], BENCH["full_timeout_seconds"]) for s in BENCH["full_supports"]]
    entries += [(f"scale_{n}", BENCH["scaling_support"], BENCH["scaling_repeats"], both(BENCH["scaling_timeout_seconds"]))
                for n in sizes]
    return entries, files


def execute(runs: list[dict], files: dict) -> None:
    done = pd.read_csv(RUNS) if RUNS.exists() else pd.DataFrame(columns=["dataset", "requested_support", "algorithm", "repeat"])
    finished = set(zip(done["dataset"], done["requested_support"].round(6), done["algorithm"], done["repeat"]))
    timed_out = {(d, round(s, 6), a) for d, s, a, st in zip(done.get("dataset", []), done.get("requested_support", []),
                                                             done.get("algorithm", []), done.get("status", []))
                 if st == "timeout"}
    for i, run in enumerate(runs, 1):
        key = (run["dataset"], round(run["support"], 6), run["algorithm"])
        if (*key, run["repeat"]) in finished or key in timed_out:
            continue
        label = f"{run['dataset']}|{run['repeat']}"
        out = WORK / "part.csv"
        out.unlink(missing_ok=True)
        command = java_command("WekaTimingBench", run["algorithm"], INPUTS / "product_codes.txt", files[run["dataset"]],
                               run["support"], -1, out, label, heap=BENCH["jvm_heap"], jvm_options=BENCH["jvm_options"])
        started = time.perf_counter()
        print(f"[{i}/{len(runs)}] {run['algorithm']:8s} {run['dataset']:11s} support={run['support']:<5g} "
              f"repeat={run['repeat']} ...", end=" ", flush=True)
        try:
            subprocess.run(command, check=True, capture_output=True, text=True, timeout=run["timeout_seconds"], cwd=ROOT)
            row = pd.read_csv(out).assign(dataset=run["dataset"], repeat=run["repeat"], status="completed",
                                          wall_seconds=time.perf_counter() - started)
            print(f"{row['total_ms'].iloc[0] / 1000:.2f} s")
        except subprocess.TimeoutExpired:
            row = pd.DataFrame([{"label": label, "algorithm": run["algorithm"], "requested_support": run["support"],
                                 "dataset": run["dataset"], "repeat": run["repeat"], "status": "timeout",
                                 "wall_seconds": run["timeout_seconds"]}])
            timed_out.add(key)
            print(f"timeout after {run['timeout_seconds']} s (remaining repeats skipped)")
        except subprocess.CalledProcessError as error:
            raise SystemExit(f"Benchmark run failed:\n{error.stderr[-2000:]}")
        if RUNS.exists():  # keep the existing column order; timeout rows have fewer fields
            row = row.reindex(columns=pd.read_csv(RUNS, nrows=0).columns)
        row.to_csv(RUNS, mode="a", header=not RUNS.exists(), index=False)


def report(runs: pd.DataFrame, info: dict) -> dict:
    figures, tables = ROOT / "results/figures", ROOT / "results/tables/analysis"
    tables.mkdir(parents=True, exist_ok=True)
    n_by_dataset = runs.dropna(subset=["n_transactions"]).groupby("dataset")["n_transactions"].first()
    runs = runs.assign(n_transactions=runs["dataset"].map(n_by_dataset))
    summary = summarize(runs)
    checks = agreement(runs)
    ratios = speed_ratio(summary)
    runs.to_csv(tables / "benchmark_runs.csv", index=False)
    summary.to_csv(tables / "benchmark_summary.csv", index=False)
    checks.to_csv(tables / "benchmark_agreement.csv", index=False)
    ratios.to_csv(tables / "benchmark_ratios.csv", index=False)
    (tables / "benchmark_environment.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    java_version = runs["java_version"].dropna().iloc[0]
    env = f"{info['cpu']}, Java {java_version}, Weka {runs['weka_version'].dropna().iloc[0]}"

    # Figure 29: where the time and memory go
    main = summary.loc[summary["dataset"].isin(["matched", "full"])].sort_values(["dataset", "requested_support", "algorithm"],
                                                                              ascending=[False, False, True])
    labels = [f"{NAMES[a]} {'500' if d == 'matched' else 'full'} {s:.0%}" for d, s, a in
              zip(main["dataset"], main["requested_support"], main["algorithm"])]
    d = figure("Where the time and memory go: itemset mining versus rule generation",
               f"Median of repeats, one fit per JVM. {env}. Machine-specific.")
    chart = bars(d, [(main["mining_ms_median"] / 1000).round(3).tolist(), (main["generation_ms_median"] / 1000).round(4).tolist()],
                 labels, 250, 110, 330, 400, "Seconds per fit", horizontal=True,
                 series_labels=["itemset mining", "rule generation"])
    chart.categoryAxis.style = "stacked"
    bars(d, [main["peak_heap_mb_median"].round(1).tolist(), main["retained_heap_mb_median"].round(1).tolist()], labels,
         790, 110, 260, 400, "Heap memory (MB)", horizontal=True, series_labels=["peak during fit", "held by model"])
    timeouts = runs.loc[runs["status"].eq("timeout") & runs["dataset"].isin(["matched", "full"])]
    missing = ", ".join(f"{NAMES[a]} full {s:.0%}" for a, s in timeouts[["algorithm", "requested_support"]]
                        .drop_duplicates().itertuples(index=False))
    share = summary["generation_share"].max()
    note(d, f"Rule generation is at most {share:.1%} of any fit. "
            + (f"Timed out (not shown): {missing}." if missing else "Every run completed."))
    save(d, figures / "29_benchmark_mining_vs_generation.svg")

    # Figure 30: scaling
    scale = summary.loc[summary["dataset"].str.startswith("scale_")].sort_values("n_transactions")
    d = figure(f"How cost grows with the number of baskets (support {BENCH['scaling_support']:.0%})",
               f"Nested random train subsets, median of {BENCH['scaling_repeats']} fits. {env}.")
    series_t, series_m = [], []
    for algorithm in ["apriori", "fpgrowth"]:
        part = scale.loc[scale["algorithm"].eq(algorithm)]
        series_t.append((NAMES[algorithm], part["n_transactions"].tolist(), (part["total_ms_median"] / 1000).tolist(),
                         COLOURS[algorithm]))
        series_m.append((NAMES[algorithm], part["n_transactions"].tolist(), part["peak_heap_mb_median"].tolist(),
                         COLOURS[algorithm]))
    sizes = sorted(scale["n_transactions"].unique())
    xlim = (min(sizes) * 0.9, max(sizes) * 1.1)
    line_panel(d, series_t, 110, 110, 410, 390, xlim, (0.05, 200), "Seconds per fit (log scale)", "Train baskets (log scale)",
               "", sizes, (0.1, 1, 10, 100), log_x=True, log_y=True, xfmt="{:,.0f}")
    line_panel(d, series_m, 640, 110, 410, 390, xlim, (10, 1000), "Peak heap MB (log scale)", "Train baskets (log scale)",
               "", sizes, (10, 100, 1000), log_x=True, log_y=True, xfmt="{:,.0f}")
    counts = scale.loc[scale["algorithm"].eq("fpgrowth"), ["n_transactions", "frequent_itemsets"]]
    d.add(String(110, 62, "Frequent itemsets: " + ", ".join(f"{int(n):,} baskets → {int(c):,}" for n, c in counts.itertuples(index=False)),
                 fontSize=8.5, fillColor=INK))
    note(d, "Both algorithms find identical itemsets and rules at every size; only the way they search differs.")
    save(d, figures / "30_benchmark_scaling.svg")

    print(summary[["dataset", "requested_support", "algorithm", "repeats", "timeouts", "total_ms_median", "mining_ms_median",
                   "generation_ms_median", "peak_heap_mb_median", "retained_heap_mb_median", "frequent_itemsets",
                   "rules"]].to_string(index=False))
    print(checks.to_string(index=False))
    print(ratios.round(2).to_string(index=False))
    return {"summary": summary, "agreement": checks, "ratios": ratios}


def main(quick: bool = False, report_only: bool = False) -> dict:
    if not (INPUTS / "paired_subset_transactions.txt").exists():
        raise SystemExit("Missing build/weka_inputs/. Run: .venv/bin/python scripts/analysis_weka_inputs.py")
    WORK.mkdir(parents=True, exist_ok=True)
    info_path = WORK / "environment.json"
    if not report_only:
        compile_java("WekaExperimentBridge.java", "WekaTimingBench.java")
        info = machine() | {"started_utc": datetime.now(timezone.utc).isoformat(), "settings": BENCH}
        info_path.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        entries, files = datasets(quick)
        execute(plan(entries), files)
    if not RUNS.exists():
        raise SystemExit("No runs yet in build/benchmark/runs.csv.")
    return report(pd.read_csv(RUNS), json.loads(info_path.read_text(encoding="utf-8")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="matched subset and scaling up to 2,000 baskets only")
    parser.add_argument("--report-only", action="store_true", help="only redraw from build/benchmark/runs.csv")
    arguments = parser.parse_args()
    main(arguments.quick, arguments.report_only)
