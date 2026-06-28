#!/usr/bin/env python3
"""Per-task evaluation: wrap upstream main_test.py, then add bootstrap CIs.

main_test.py runs the model over the WSI-LLaVA records whose `metadata` matches the
chosen test_type and writes predictions + the benchmark's own metric (exact-match
accuracy for Morphology/Classification; BERTScore for Report/Caption). This wrapper
fills the CLI from config.yaml and, when per-sample scores are present in the output,
reports a 95% bootstrap confidence interval.

Usage:
    python scripts/eval.py --task Morphology   # or Report | Classification | Caption
"""
from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.config import REPO_ROOT, get_settings  # noqa: E402

UPSTREAM = REPO_ROOT / "upstream"
_PER_SAMPLE_KEYS = ("accuracy", "f1", "score")  # per-record metric fields to look for

# NLTK corpora used by the text metrics (METEOR). Cached in the bind-mounted model_cache so
# they download once and persist across container runs.
_NLTK_DIR = REPO_ROOT / "model_cache" / "nltk_data"
_NLTK_RESOURCES = ("wordnet", "omw-1.4", "punkt", "punkt_tab")


def ensure_nltk() -> None:
    """Download wordnet/omw/punkt into model_cache/nltk_data if missing; set NLTK_DATA."""
    _NLTK_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["NLTK_DATA"] = str(_NLTK_DIR)
    try:
        import nltk
    except ImportError:
        return
    if str(_NLTK_DIR) not in nltk.data.path:
        nltk.data.path.insert(0, str(_NLTK_DIR))
    for res in _NLTK_RESOURCES:
        sub = "tokenizers" if res.startswith("punkt") else "corpora"
        try:
            nltk.data.find(f"{sub}/{res}")
        except LookupError:
            print(f"[eval] downloading NLTK '{res}' -> {_NLTK_DIR}")
            nltk.download(res, download_dir=str(_NLTK_DIR), quiet=True)


def run_main_test(s, task: str, out_json: Path) -> None:
    base = s.feature_base
    local_dir = s.abspath(s.model.local_dir)
    model_name = str(local_dir) if (local_dir / "config.json").exists() else s.model.name
    cmd = [sys.executable, str(UPSTREAM / "main_test.py"),
           "--wsi_dir", str(s.abspath(s.dataset.wsi_dir)),
           "--gt_json_path", str(s.abspath(s.dataset.gt_json)),
           "--test_type", task,
           "--wsi_feat_dir", str(base / "wsi"),
           "--region_feat_dir", str(base / "region_4k"),
           "--patch_feat_dir", str(base / "patches_filtered"),
           "--cell_feat_dir", str(base / "cells"),
           "--cell_pt_filename", "encoded_cell_features.pt",
           "--output_json", str(out_json),
           "--model_name", model_name,
           "--device", s.device]
    print("[eval] $ " + " ".join(cmd), flush=True)
    proc = subprocess.Popen(cmd, cwd=str(UPSTREAM), stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        print(line, end="", flush=True)
    proc.wait()
    if proc.returncode != 0:
        raise SystemExit(f"[eval] main_test.py failed (exit {proc.returncode})")


def read_jsonl(path: Path) -> List[dict]:
    """main_test.py writes one JSON record per line."""
    records = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def metric_series(records: List[dict]) -> dict:
    """Collect per-record numeric metrics from each record's `metrics` dict."""
    import collections
    series = collections.defaultdict(list)
    for r in records:
        m = r.get("metrics", {})
        if isinstance(m, dict):
            for k, v in m.items():
                if isinstance(v, (int, float)):
                    series[k].append(float(v))
    return series


def bootstrap_ci(vals: List[float], n: int = 2000, seed: int = 42):
    rng = random.Random(seed)
    m = len(vals)
    means = []
    for _ in range(n):
        sample = [vals[rng.randrange(m)] for _ in range(m)]
        means.append(sum(sample) / m)
    means.sort()
    lo = means[int(0.025 * n)]
    hi = means[int(0.975 * n)]
    return sum(vals) / m, lo, hi


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate MLLM-HWSI per task")
    ap.add_argument("--task", default=None,
                    choices=["Morphology", "Report", "Classification", "Caption"])
    args = ap.parse_args()

    s = get_settings()
    ensure_nltk()
    task = args.task or s.task
    out_dir = REPO_ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    out_json = out_dir / f"{s.dataset.name}_{task.lower()}.json"

    run_main_test(s, task, out_json)

    if not out_json.exists():
        print("[eval] no output json produced.")
        return
    records = read_jsonl(out_json)
    series = metric_series(records)
    print(f"\n[eval] {task}: {len(records)} records  ({out_json})")
    if not series:
        print("[eval] no per-record metrics found.")
        return
    for key, vals in sorted(series.items()):
        mean, lo, hi = bootstrap_ci(vals)
        print(f"  {key:10} mean={mean:.4f}  95% CI [{lo:.4f}, {hi:.4f}]  (n={len(vals)})")
    if task == "Classification":
        print("[eval] NOTE: on imbalanced classes, macro-F1 != micro; inspect per-record labels.")


if __name__ == "__main__":
    main()
