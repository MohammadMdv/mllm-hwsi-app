#!/usr/bin/env python3
"""Acquire the dataset: WSI-Bench (WSI-LLaVA) test JSONL + a TCGA WSI subsample.

Steps:
  1. Fetch WSI-Bench-test.jsonl (raw GitHub) and save it VERBATIM to dataset.gt_json.
     upstream main_test.py reads it as JSONL: one record/line, each with a `metadata`
     field naming the test_type (Morphology/Report/Classification/Caption/...).
  2. Collect unique slide_ids from each record's `image` path stem
     (e.g. "TCGA-BRCA/TCGA-BH-A18U-01Z-00-DX1.<uuid>.pt" -> "TCGA-BH-A18U-...-DX1.<uuid>")
     and deterministically subsample `dataset.n_slides` of them.
  3. Resolve each slide_id to a GDC file UUID (GDC files API, filtered on file_name) and
     download the .svs via the GDC /data endpoint into dataset.wsi_dir as "<slide_id>.svs".
     The slide_id matches both the GDC svs filename and the substring main_test looks for
     inside each record's question_id, so cached features line up with the ground truth.

GDC download is best-effort and bandwidth-heavy (~0.5-2 GB/slide). Use --json-only to fetch
just the annotations, or --manifest to emit a GDC manifest for the official gdc-client.
All network ops fall back to the proxy on failure.

Usage:
    python scripts/download_data.py [--json-only] [--manifest] [--wsi-llava-url URL]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.config import get_settings  # noqa: E402
from app.netutil import with_proxy_fallback  # noqa: E402

GDC_FILES_API = "https://api.gdc.cancer.gov/files"
GDC_DATA_API = "https://api.gdc.cancer.gov/data"

DEFAULT_WSI_LLAVA_URL = (
    "https://raw.githubusercontent.com/XinhengLyu/WSI-LLaVA/main/"
    "WSI-Bench/WSI-Bench-test.jsonl"
)


def _http_get(url: str, *, params=None, stream=False):
    import requests
    r = requests.get(url, params=params, stream=stream, timeout=120)
    r.raise_for_status()
    return r


def fetch_jsonl(s, url: str) -> List[dict]:
    """Download the JSONL verbatim to gt_json and return parsed records."""
    out = s.abspath(s.dataset.gt_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"[data] fetch WSI-Bench JSONL: {url}")
    r = with_proxy_fallback(lambda: _http_get(url),
                            use_proxy=s.network.use_proxy, proxy_url=s.network.proxy_url)
    out.write_bytes(r.content)                     # save verbatim (main_test reads JSONL)
    records = []
    for line in r.text.splitlines():
        line = line.strip()
        if line:
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    print(f"[data] wrote {out} ({len(records)} records)")
    return records


def collect_slide_ids(records: List[dict]) -> List[str]:
    ids = set()
    for rec in records:
        img = rec.get("image")
        if isinstance(img, str) and img:
            ids.add(Path(img).stem)                # "<dir>/<barcode>.<uuid>.pt" -> "<barcode>.<uuid>"
    return sorted(ids)


def subsample(ids: List[str], n: int, seed: int = 42) -> List[str]:
    if n <= 0 or n >= len(ids):
        return ids
    return sorted(random.Random(seed).sample(ids, n))


# Tasks we actually evaluate; "coverage" selection guarantees eval records exist.
TARGET_TASKS = {"Morphology", "Report", "Classification"}


def select_by_coverage(records: List[dict], n: int) -> List[str]:
    """Pick n slides that have ALL target tasks, ranked by total target-task records."""
    import collections
    per = collections.defaultdict(collections.Counter)
    for r in records:
        img = r.get("image")
        if isinstance(img, str) and img:
            per[Path(img).stem][r.get("metadata")] += 1
    full = [(s, c) for s, c in per.items() if TARGET_TASKS <= set(c)]
    full.sort(key=lambda sc: (-sum(sc[1][t] for t in TARGET_TASKS), sc[0]))
    return [s for s, _ in full[:n]] if n > 0 else [s for s, _ in full]


def resolve_gdc_file(s, slide_id: str):
    """Return (file_id, file_size) for the GDC .svs matching the slide barcode, or (None, None)."""
    filt = {
        "op": "and",
        "content": [
            {"op": "in", "content": {"field": "data_format", "value": ["SVS"]}},
            {"op": "in", "content": {"field": "file_name", "value": [f"{slide_id}.svs"]}},
        ],
    }
    params = {"filters": json.dumps(filt), "fields": "file_id,file_name,file_size",
              "size": "1", "format": "JSON"}
    r = with_proxy_fallback(lambda: _http_get(GDC_FILES_API, params=params),
                            use_proxy=s.network.use_proxy, proxy_url=s.network.proxy_url)
    hits = r.json().get("data", {}).get("hits", [])
    if not hits:  # fall back to prefix match if the exact name differs
        filt["content"][1]["content"]["value"] = [f"{slide_id}*"]
        params["filters"] = json.dumps(filt)
        r = with_proxy_fallback(lambda: _http_get(GDC_FILES_API, params=params),
                                use_proxy=s.network.use_proxy, proxy_url=s.network.proxy_url)
        hits = r.json().get("data", {}).get("hits", [])
    if not hits:
        return None, None
    return hits[0]["file_id"], int(hits[0].get("file_size") or 0)


def download_svs(s, file_id: str, dest: Path, expected_size: int = 0) -> None:
    """Stream to a .part file, verify size, then atomically rename — so an interrupted
    download never leaves a truncated .svs that later gets skipped."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    print(f"[data] GDC download {file_id} -> {dest}"
          + (f" ({expected_size/1e9:.2f} GB)" if expected_size else ""))

    def _go():
        from tqdm import tqdm
        r = _http_get(f"{GDC_DATA_API}/{file_id}", stream=True)
        total = expected_size or int(r.headers.get("Content-Length") or 0)
        written = 0
        with open(part, "wb") as fh, tqdm(
            total=total or None, unit="B", unit_scale=True, unit_divisor=1024,
            desc=dest.name[:32], miniters=1,
        ) as bar:
            for chunk in r.iter_content(chunk_size=1 << 20):
                fh.write(chunk)
                written += len(chunk)
                bar.update(len(chunk))
        if expected_size and written != expected_size:
            raise IOError(f"size mismatch for {dest.name}: got {written} bytes, "
                          f"expected {expected_size}")
        part.replace(dest)        # atomic: only a fully-verified file appears as .svs

    with_proxy_fallback(_go, use_proxy=s.network.use_proxy, proxy_url=s.network.proxy_url)


def main() -> None:
    ap = argparse.ArgumentParser(description="Download WSI-Bench JSONL + TCGA slide subsample")
    ap.add_argument("--wsi-llava-url", default=DEFAULT_WSI_LLAVA_URL)
    ap.add_argument("--json-only", action="store_true", help="Fetch annotations only")
    ap.add_argument("--manifest", action="store_true",
                    help="Emit a GDC manifest (file_id<TAB>file_name) instead of downloading")
    ap.add_argument("--strategy", choices=["coverage", "random"], default="coverage",
                    help="coverage: slides with all of Morphology/Report/Classification "
                         "(ensures eval has records); random: seeded random subsample")
    ap.add_argument("--slides", default=None,
                    help="Explicit comma-separated slide_ids (overrides --strategy)")
    args = ap.parse_args()

    s = get_settings()
    records = fetch_jsonl(s, args.wsi_llava_url)
    all_ids = collect_slide_ids(records)
    if args.slides:
        ids = [x.strip() for x in args.slides.split(",") if x.strip()]
    elif args.strategy == "coverage":
        ids = select_by_coverage(records, s.dataset.n_slides)
    else:
        ids = subsample(all_ids, s.dataset.n_slides)
    print(f"[data] {len(ids)} of {len(all_ids)} unique slides selected "
          f"(strategy={'explicit' if args.slides else args.strategy}, "
          f"n_slides={s.dataset.n_slides})")
    for sid in ids:
        print(f"        {sid}")
    if args.json_only:
        return

    wsi_dir = s.abspath(s.dataset.wsi_dir)
    manifest_lines = []
    for sid in ids:
        uuid, fsize = resolve_gdc_file(s, sid)
        if not uuid:
            print(f"[data] WARN: no GDC SVS match for '{sid}' — skipping")
            continue
        if args.manifest:
            manifest_lines.append(f"{uuid}\t{sid}.svs")
            continue
        dest = wsi_dir / f"{sid}.svs"
        if dest.exists() and (not fsize or dest.stat().st_size == fsize):
            print(f"[data] skip existing {dest.name}")
            continue
        if dest.exists():
            print(f"[data] re-downloading {dest.name}: size {dest.stat().st_size} != expected {fsize}")
        download_svs(s, uuid, dest, expected_size=fsize)

    if args.manifest:
        mpath = wsi_dir / "gdc_manifest.txt"
        mpath.parent.mkdir(parents=True, exist_ok=True)
        mpath.write_text("\n".join(manifest_lines))
        print(f"[data] wrote {mpath} ({len(manifest_lines)} entries) — feed to gdc-client")


if __name__ == "__main__":
    main()
