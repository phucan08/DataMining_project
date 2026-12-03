"""Rebuild train cluster assignments locally with the installed Weka (B1 stand-in for the frozen file).

Writes ONLY to build/ (git-ignored):
  build/rebuilt/cluster_assignments_train.csv   CustomerID, Segment, raw_cluster
  build/rebuilt/rebuild_provenance.json
It never writes results/tables/models/, so it cannot collide with the official results/ push
or with anything teammates read from there.

Usage:
  .venv/bin/python scripts/analysis_rebuild_clusters.py                  # rebuild
  .venv/bin/python scripts/analysis_rebuild_clusters.py --compare        # rebuild, then diff against official file
Environment: WEKA_JAR (default ~/weka-3-8-6/weka.jar), JAVA_EXE / JAVAC_EXE (default java / javac on PATH).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.rfm_analysis import compare_assignments, load_train_rfm, name_segments  # noqa: E402

PROTOCOL = json.loads((ROOT / "configs/experiment_protocol.json").read_text(encoding="utf-8"))["clustering"]
SELECTED_K = 2  # chosen in the project's validation stage; see docs/experiment_report.md
OFFICIAL = ROOT / "results/tables/models/cluster_assignments_train.csv"


def weka_paths() -> tuple[str, str, Path]:
    jar = Path(os.environ.get("WEKA_JAR", Path.home() / "weka-3-8-6/weka.jar")).expanduser()
    java = os.environ.get("JAVA_EXE") or shutil.which("java")
    javac = os.environ.get("JAVAC_EXE") or shutil.which("javac")
    if not (java and javac and jar.is_file()):
        raise SystemExit(f"Need java, javac and the Weka jar (looked for {jar}). Set WEKA_JAR / JAVA_EXE / JAVAC_EXE.")
    return java, javac, jar


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--compare", action="store_true", help="diff against results/tables/models/cluster_assignments_train.csv")
    args = parser.parse_args()

    inputs = ROOT / "build/weka_inputs/rfm_train_features.csv"
    if not inputs.exists():
        raise SystemExit("Missing build/weka_inputs/. Run: .venv/bin/python scripts/analysis_weka_inputs.py")
    java, javac, jar = weka_paths()
    classes = ROOT / "build/java"
    classes.mkdir(parents=True, exist_ok=True)
    subprocess.run([javac, "-encoding", "UTF-8", "-cp", str(jar), "-d", str(classes), str(ROOT / "src/WekaExperimentBridge.java")], check=True)

    runs = ROOT / "build/weka_runs/kmeans"
    runs.parent.mkdir(parents=True, exist_ok=True)
    with (runs.parent / "kmeans_console.log").open("w", encoding="utf-8") as log:
        subprocess.run([java, "-Xmx2g", "--add-opens", "java.base/java.lang=ALL-UNNAMED", "-cp", f"{classes}{os.pathsep}{jar}",
                        "WekaExperimentBridge", "clusters", str(inputs), str(runs), str(PROTOCOL["starts_per_seed"])],
                       check=True, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)

    seed = PROTOCOL["frozen_assignment_seed"]
    raw = pd.read_csv(runs / f"k{SELECTED_K}_seed{seed}_labels.csv").sort_values("row_index")
    features = pd.read_csv(inputs, dtype={"CustomerID": "string"})
    if len(raw) != len(features) or raw["row_index"].tolist() != list(range(len(features))):
        raise AssertionError("Weka labels are not row-aligned with the features file.")
    rfm, _ = load_train_rfm(ROOT)
    rebuilt = name_segments(rfm, features["CustomerID"], raw["raw_cluster"])

    output = ROOT / "build/rebuilt"
    output.mkdir(parents=True, exist_ok=True)
    rebuilt.to_csv(output / "cluster_assignments_train.csv", index=False)
    sizes = rebuilt["Segment"].value_counts().sort_index().to_dict()
    weka_version = jar.parent.name if jar.parent.name.startswith("weka") else str(jar)
    provenance = {
        "status": "local_rebuild_not_frozen_artifact", "created_utc": datetime.now(timezone.utc).isoformat(),
        "weka_jar": str(jar), "weka_install": weka_version, "k": SELECTED_K, "seed": seed,
        "starts_per_seed": PROTOCOL["starts_per_seed"], "segment_naming": "Segment_1 = highest median Monetary",
        "segment_sizes": sizes, "documented_sizes": {"Segment_1": 1048, "Segment_2": 2097},
    }
    (output / "rebuild_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(f"Rebuilt {len(rebuilt):,} assignments -> build/rebuilt/cluster_assignments_train.csv  sizes={sizes}")
    if sizes != provenance["documented_sizes"]:
        print("WARNING: sizes differ from the documented frozen model; treat figures as exploratory only.")

    if args.compare:
        if not OFFICIAL.exists():
            print("No official file yet (results/tables/models/cluster_assignments_train.csv); nothing to compare.")
            return
        report = compare_assignments(pd.read_csv(OFFICIAL, dtype={"CustomerID": "string"}), rebuilt)
        print(json.dumps(report, indent=2))
        print("IDENTICAL: rerun analysis_rfm_clusters.py without --assignments." if report["identical"]
              else "DIFFERENT: use the official file; keep the rebuild out of the report.")


if __name__ == "__main__":
    main()
