#!/usr/bin/env python3
"""Diagnose visual grounding + feature-extraction fidelity.

For each slide it prints:
  1. Slide geometry (objective power, mpp, level downsamples/dims) — to settle magnification.
  2. Cached feature shapes (region count, patches/region) — to check density vs the paper (~20x48).
  3. A free-text generation asking for organ + tumor type — the decisive "is the model grounded?"
     probe (a correctly-grounded model names the right organ; an ungrounded one is organ-blind).

Usage:
    python scripts/diagnose.py [slide_id ...]      # default: all cached slides
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "upstream"))

import torch  # noqa: E402
import openslide  # noqa: E402

from app.config import get_settings  # noqa: E402

ORGAN_PROMPT = ("What organ and tumor type are shown in this whole-slide image? "
                "Answer with the organ and the specific diagnosis.")


def slide_geometry(wsi_path: Path) -> str:
    s = openslide.OpenSlide(str(wsi_path))
    p = s.properties
    obj = p.get("openslide.objective-power", "?")
    mpp = p.get("openslide.mpp-x", "?")
    out = (f"    objective-power={obj}  mpp-x={mpp}  levels={s.level_count}\n"
           f"    downsamples={[round(float(d), 2) for d in s.level_downsamples]}\n"
           f"    dims={[tuple(d) for d in s.level_dimensions]}")
    s.close()
    return out


def feature_shapes(base: Path, sid: str) -> str:
    out = []
    for sub, key in (("patches_filtered", "selected_features"), ("region_4k", None),
                     ("wsi", None)):
        fp = base / sub / f"{sid}.pt"
        if fp.exists():
            obj = torch.load(fp, map_location="cpu")
            t = obj.get(key) if (key and isinstance(obj, dict)) else obj
            shp = tuple(t.shape) if hasattr(t, "shape") else type(t).__name__
            out.append(f"{sub}={shp}")
    cell = base / "cells" / sid / "encoded_cell_features.pt"
    if cell.exists():
        t = torch.load(cell, map_location="cpu")
        t = t.get("encoded_cell_features") if isinstance(t, dict) else t
        out.append(f"cells={tuple(t.shape) if hasattr(t,'shape') else '?'}")
    return "    " + "  ".join(out)


def load_model(s):
    from mllm_hwsi import VLProjectorConfig, MLLMHWSI
    cfg = VLProjectorConfig(
        llm_dim=s.model.llm_dim, hidden_dim=s.model.proj_hidden_dim, dropout=s.model.dropout,
        use_layernorm=True, num_query_tokens=s.model.num_slide_tokens,
        projector_type=s.model.projector_type)
    local_dir = s.abspath(s.model.local_dir)
    source = str(local_dir) if (local_dir / "config.json").exists() else s.model.name
    dtype = torch.float16 if s.device.startswith("cuda") else torch.float32
    m = MLLMHWSI.from_pretrained(source=source, projector_cfg=cfg, device=s.device,
                                 dtype=dtype, token=s.hf_token)
    m.eval()
    return m


def main() -> None:
    s = get_settings()
    base = s.feature_base
    wsi_dir = s.abspath(s.dataset.wsi_dir)
    slides = sys.argv[1:] or sorted(p.stem for p in (base / "wsi").glob("*.pt"))
    if not slides:
        raise SystemExit("[diag] no cached slides found.")

    from data_utils import load_slide_feature_quadruplet
    model = load_model(s)

    for sid in slides:
        wsi_path = next((p for p in wsi_dir.iterdir() if p.stem == sid), None)
        print("\n" + "=" * 80 + f"\nSLIDE: {sid}")
        if wsi_path:
            try:
                print(slide_geometry(wsi_path))
            except Exception as exc:  # noqa: BLE001
                print(f"    (geometry failed: {exc})")
        print(feature_shapes(base, sid))
        try:
            wsi, region, patch, cell = load_slide_feature_quadruplet(
                slide_id=sid, wsi_feat_dir=str(base / "wsi"),
                region_feat_dir=str(base / "region_4k"),
                patch_feat_dir=str(base / "patches_filtered"),
                cell_feat_dir=str(base / "cells"),
                cell_pt_filename="encoded_cell_features.pt")
            ans = model.generate_from_features(
                wsi=wsi, region=region, patch=patch, cell=cell, prompt=ORGAN_PROMPT,
                max_new_tokens=96, do_sample=False, num_beams=3)
            print(f"    ORGAN PROBE -> {ans.strip()}")
        except Exception as exc:  # noqa: BLE001
            print(f"    (generation failed: {exc})")


if __name__ == "__main__":
    main()
