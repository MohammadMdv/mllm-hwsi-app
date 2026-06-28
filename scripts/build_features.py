#!/usr/bin/env python3
"""Offline 'build' phase: WSI -> cached multi-scale tokens.

This is the orchestrator that upstream's main_chat.py expected at run_ext_pipeline.sh
(which is absent from the repo). It chains the three extraction stages SEQUENTIALLY so
each heavy encoder is resident one at a time (fits a single 24 GB GPU):

  1. ext_regions.py            WSI -> CLAM-style 4096 regions (seg/patch/stitch)
  2. ext_feats_conch_hierar    regions -> CONCH patch tokens + HPS filtering
                               + region(HIPT) + WSI tokens  (data_mode=inference)
  3. ext_cell_feat_par.py      CellViT cells -> CCAF-fused cellular token per patch

Outputs land in the namespaced cache  features/<dataset>/{wsi,region_4k,patches_filtered}
/<slide_id>.pt  and  cells/<slide_id>/encoded_cell_features.pt  — exactly what the serve
app and main_test.py consume.

Usage:
    python scripts/build_features.py [--slide <slide_id>]   # one slide, else whole wsi_dir
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.config import REPO_ROOT, get_settings  # noqa: E402

UPSTREAM = REPO_ROOT / "upstream"


# --------------------------------------------------------------------------- #
def _run(cmd: List[str], cwd: Path) -> None:
    print("\n[build] $ " + " ".join(cmd), flush=True)
    proc = subprocess.Popen(cmd, cwd=str(cwd), stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, env=os.environ.copy())
    for line in proc.stdout:
        print(line, end="", flush=True)
    proc.wait()
    if proc.returncode != 0:
        raise SystemExit(f"[build] stage failed (exit {proc.returncode}): {cmd[1]}")


def _single_slide_dir(wsi_dir: Path, slide_id: str) -> Path:
    """Stage a temp dir with a symlink to just one slide (for stages lacking a
    single-slide flag: ext_regions, ext_cell_feat)."""
    matches = [p for p in wsi_dir.iterdir() if p.stem == slide_id]
    if not matches:
        raise SystemExit(f"[build] slide '{slide_id}' not found in {wsi_dir}")
    tmp = Path(tempfile.mkdtemp(prefix=f"slide_{slide_id}_"))
    link = tmp / matches[0].name
    link.symlink_to(matches[0].resolve())
    return tmp


def _artifacts_present(base: Path, slide_id: str) -> bool:
    checks = [
        base / "wsi" / f"{slide_id}.pt",
        base / "region_4k" / f"{slide_id}.pt",
        base / "patches_filtered" / f"{slide_id}.pt",
        base / "cells" / slide_id / "encoded_cell_features.pt",
    ]
    return all(p.exists() for p in checks)


def _slide_ids(wsi_dir: Path) -> List[str]:
    exts = {".svs", ".tif", ".tiff", ".ndpi", ".mrxs", ".scn", ".vms", ".vmu", ".bif"}
    return sorted({p.stem for p in wsi_dir.iterdir() if p.suffix.lower() in exts})


# --------------------------------------------------------------------------- #
def _force_clean(base: Path, sid: str) -> None:
    """Remove a slide's cached CONCH/cell artifacts so it rebuilds (keeps _regions)."""
    import shutil
    for sub in ("wsi", "region_4k", "patches_filtered", "patches",
                "coords_region4096_valid", "metadata"):
        for p in (base / sub).glob(f"{sid}*"):
            p.unlink(missing_ok=True)
    cells = base / "cells" / sid
    if cells.exists():
        shutil.rmtree(cells, ignore_errors=True)


def build(slide: Optional[str] = None, force: bool = False) -> None:
    s = get_settings()
    wsi_dir = s.abspath(s.dataset.wsi_dir)
    base = s.feature_base                      # features/<dataset>
    regions_dir = s.abspath(s.build.regions_dir)
    base.mkdir(parents=True, exist_ok=True)
    regions_dir.mkdir(parents=True, exist_ok=True)

    targets = [slide] if slide else _slide_ids(wsi_dir)
    if not targets:
        raise SystemExit(f"[build] no slides found in {wsi_dir}")

    for sid in targets:
        if force:
            print(f"[build] --force: clearing cached artifacts for '{sid}'")
            _force_clean(base, sid)
        if s.build.skip_existing and not force and _artifacts_present(base, sid):
            print(f"[build] skip '{sid}' — all 4 cache artifacts present")
            continue
        print(f"\n========== building features for slide: {sid} ==========")
        src_dir = _single_slide_dir(wsi_dir, sid)

        # --- Stage 1: regions (whole-dir tool; src_dir holds just this slide) ---
        _run([sys.executable, str(UPSTREAM / "ext_regions.py"),
              "--source", str(src_dir),
              "--save_dir", str(regions_dir),
              "--seg", "--patch", "--stitch",
              "--mag_level", str(s.build.magnification),
              "--patch_size", str(s.build.region_size),
              "--step_size", str(s.build.region_size)], cwd=UPSTREAM)

        # --- Stage 2: CONCH patch + HPS filter + region(HIPT) + WSI tokens ---
        conch_cmd = [sys.executable, str(UPSTREAM / "ext_feats_conch_hierar_par.py"),
                     "--wsi_dir", str(wsi_dir),
                     "--h5_dir_4096", str(regions_dir / "patches"),
                     "--hipt_repo", str(UPSTREAM / "HIPT_4K"),
                     "--checkpoint256", str(s.abspath(s.encoders.hipt_256_ckpt)),
                     "--checkpoint4k", str(s.abspath(s.encoders.hipt_4k_ckpt)),
                     "--trident_repo", str(UPSTREAM / "trident"),
                     "--conch_ckpt_path", str(s.abspath(s.encoders.conch_ckpt)),
                     "--conch_model_cfg", s.encoders.conch_model_cfg,
                     "--encoder_name", s.encoders.encoder_name,
                     "--data_mode", "inference",
                     "--out_dir", str(base),
                     "--device", s.device,
                     "--target_mag", str(s.build.magnification),
                     "--top_k", str(s.build.top_k),
                     "--region_size", str(s.build.region_size),
                     "--patch_size", str(s.build.patch_size),
                     "--process_single_slide", sid,
                     "--extract_patch_features"]
        if s.build.fp16:
            conch_cmd.append("--fp16")
        _run(conch_cmd, cwd=UPSTREAM)

        # --- Stage 3: CellViT cells -> CCAF-fused cellular token per patch ---
        cell_cmd = [sys.executable, str(UPSTREAM / "ext_cell_feat_par.py"),
                    "--wsi_dir", str(src_dir),
                    "--region_coords_dir", str(base / "coords_region4096_valid"),
                    "--selected_indices_dir", str(base / "patches_filtered"),
                    "--checkpoint", str(s.abspath(s.encoders.cellvit_ckpt)),
                    "--output_dir", str(base / "cells"),
                    "--magnification", str(s.build.magnification),
                    "--region_size", str(s.build.region_size),
                    "--patch_size", str(s.build.patch_size)]
        if s.build.fp16:
            cell_cmd.append("--enforce_amp")
        _run(cell_cmd, cwd=UPSTREAM)

        if _artifacts_present(base, sid):
            print(f"[build] ✓ '{sid}' cached under {base}")
        else:
            print(f"[build] ✗ '{sid}' incomplete — inspect logs above")


def main() -> None:
    ap = argparse.ArgumentParser(description="Offline feature extraction -> token cache")
    ap.add_argument("--slide", default=None, help="Single slide_id; default = whole wsi_dir")
    ap.add_argument("--force", action="store_true",
                    help="Rebuild even if cached (clears the slide's CONCH/cell artifacts first)")
    args = ap.parse_args()
    build(args.slide, force=args.force)


if __name__ == "__main__":
    main()
