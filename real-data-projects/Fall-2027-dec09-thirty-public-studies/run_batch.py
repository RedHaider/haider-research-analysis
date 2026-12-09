"""Run independent studies in separate processes and retain all run logs."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parent
studies = json.loads((root / "studies.json").read_text(encoding="utf8"))

def run(study):
    folder = root / study["id"]
    folder.mkdir(exist_ok=True)
    metrics = folder / "metrics.json"
    if metrics.exists() and json.loads(metrics.read_text(encoding="utf8"))["study"] == study:
        return True
    with (folder / "training.log").open("w", encoding="utf8") as log:
        result = subprocess.run([sys.executable, "-u", "train.py", study["id"]],
                                cwd=root, stdout=log, stderr=subprocess.STDOUT)
    print(study["id"], "complete" if result.returncode == 0 else "failed", flush=True)
    return result.returncode == 0

with ThreadPoolExecutor(max_workers=3) as pool:
    ok = list(pool.map(run, studies))
raise SystemExit(0 if all(ok) else 1)
