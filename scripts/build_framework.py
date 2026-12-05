"""Build the runnable framework: framework.jar plus lib/weka.jar and lib/generalizedSequentialPatterns.jar.

    .venv/bin/python scripts/build_framework.py                  # -> build/framework/
    .venv/bin/python scripts/build_framework.py --dist <dir>     # e.g. the submission's code/ folder

Then, from anywhere:
    java -jar <dir>/framework.jar --help
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.weka_local import gsp_jar, weka_paths  # noqa: E402

SOURCES = ["DataMiningFramework.java", "WekaClassifierRunner.java", "SegmentedClassifier.java", "WekaSequenceMiner.java"]
MANIFEST = """Main-Class: DataMiningFramework
Class-Path: lib/weka.jar lib/generalizedSequentialPatterns.jar
Add-Opens: java.base/java.lang
"""


def build(dist: Path) -> Path:
    _, javac, weka = weka_paths()
    gsp = gsp_jar()
    jar_tool = shutil.which("jar") or str(Path(javac).with_name("jar"))
    with tempfile.TemporaryDirectory() as temporary:
        classes = Path(temporary) / "classes"
        classes.mkdir()
        # --release 17: the jar also runs on Java 17-24, not only on the JDK used to build it.
        subprocess.run([javac, "-encoding", "UTF-8", "--release", "17", "-nowarn", "-cp", os.pathsep.join([str(weka), str(gsp)]), "-d", str(classes),
                        *(str(ROOT / "src" / name) for name in SOURCES)], check=True)
        manifest = Path(temporary) / "manifest.txt"
        manifest.write_text(MANIFEST, encoding="utf-8")
        dist.mkdir(parents=True, exist_ok=True)
        jar = dist / "framework.jar"
        subprocess.run([jar_tool, "--create", "--file", str(jar), "--manifest", str(manifest), "-C", str(classes), "."], check=True)
    (dist / "lib").mkdir(exist_ok=True)
    shutil.copy2(weka, dist / "lib/weka.jar")
    shutil.copy2(gsp, dist / "lib/generalizedSequentialPatterns.jar")
    return jar


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dist", type=Path, default=ROOT / "build/framework")
    jar = build(parser.parse_args().dist.resolve())
    print(f"Built {jar} (+ lib/). Run: java -jar {jar} --help")
