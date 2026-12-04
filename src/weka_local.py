"""Locate, compile and run WekaExperimentBridge for local (non-frozen) rebuilds under build/."""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ROOT / "build/java"


def weka_paths() -> tuple[str, str, Path]:
    """Return (java, javac, weka.jar). Override with JAVA_EXE / JAVAC_EXE / WEKA_JAR."""
    jar = Path(os.environ.get("WEKA_JAR", Path.home() / "weka-3-8-6/weka.jar")).expanduser()
    java = os.environ.get("JAVA_EXE") or shutil.which("java")
    javac = os.environ.get("JAVAC_EXE") or shutil.which("javac")
    if not (java and javac and jar.is_file()):
        raise SystemExit(f"Need java, javac and the Weka jar (looked for {jar}). Set WEKA_JAR / JAVA_EXE / JAVAC_EXE.")
    return java, javac, jar


def run_bridge(mode: str, *args, log_path: Path) -> Path:
    """Compile the bridge into build/java, then run one mode with its output sent to log_path. Returns the jar used."""
    java, javac, jar = weka_paths()
    CLASSES.mkdir(parents=True, exist_ok=True)
    subprocess.run([javac, "-encoding", "UTF-8", "-cp", str(jar), "-d", str(CLASSES),
                    str(ROOT / "src/WekaExperimentBridge.java")], check=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        subprocess.run([java, "-Xmx2g", "--add-opens", "java.base/java.lang=ALL-UNNAMED",
                        "-cp", f"{CLASSES}{os.pathsep}{jar}", "WekaExperimentBridge", mode, *map(str, args)],
                       check=True, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
    return jar
