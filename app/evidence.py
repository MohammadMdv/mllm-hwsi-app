"""Slide preview + HPS evidence-patch rendering for the serve UI.

Reuses the upstream `save_patch_images` helpers so what we show matches exactly the
patches the offline build selected (vision-based HPS filtering) and the model conditioned
on. Evidence is query-independent: HPS selection is fixed per slide, so it's cached per slide.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "upstream"))

import openslide  # noqa: E402
from PIL import Image  # noqa: E402

from save_patch_images import (  # noqa: E402  (vendored upstream)
    load_region_coords,
    load_selected_patch_indices,
    read_region_image,
    crop_patch_from_region,
)

# OpenSlide level for a target magnification (mirrors save_patch_images.process_single_wsi).
_MAG_TO_LEVEL = {40: 0, 20: 1, 10: 2, 5: 3}


def slide_thumbnail(wsi_path: Path, size: int = 768) -> Optional[Image.Image]:
    """Low-res RGB thumbnail of the whole slide."""
    try:
        slide = openslide.OpenSlide(str(wsi_path))
    except Exception:
        return None
    try:
        return slide.get_thumbnail((size, size)).convert("RGB")
    finally:
        slide.close()


def evidence_patches(
    wsi_path: Path,
    coord_path: Path,
    indices_path: Path,
    region_size: int,
    patch_size: int,
    magnification: int,
    max_regions: int = 4,
    max_patches_per_region: int = 6,
) -> List[Tuple[Image.Image, str]]:
    """Crop the HPS-selected patches from the first few regions.

    Returns a list of (PIL image, caption) for a gradio Gallery. Caption identifies the
    region and patch index so the evidence is traceable back to the slide.
    """
    region_coords = load_region_coords(str(coord_path))
    selected = load_selected_patch_indices(str(indices_path))

    slide = openslide.OpenSlide(str(wsi_path))
    level = min(_MAG_TO_LEVEL.get(magnification, 0), slide.level_count - 1)

    out: List[Tuple[Image.Image, str]] = []
    try:
        shown_regions = 0
        for region in region_coords:
            rid = str(region["region_id"])
            patch_ids = selected.get(rid)
            if not patch_ids:
                continue
            region_img = read_region_image(slide, int(region["x"]), int(region["y"]),
                                           region_size, level)
            for pidx in patch_ids[:max_patches_per_region]:
                try:
                    patch = crop_patch_from_region(region_img, int(pidx), patch_size)
                    out.append((patch, f"region {rid} · patch {pidx}"))
                except Exception:
                    continue
            shown_regions += 1
            if shown_regions >= max_regions:
                break
    finally:
        slide.close()
    return out
