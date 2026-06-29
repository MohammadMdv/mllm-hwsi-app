#!/usr/bin/env python3
"""Decisive probe: are the RELEASED embeddings contrastively aligned (image<->text)?

The paper's zero-shot classification relies on the WSI visual embedding sitting close to
the matching text embedding (CONCH-style). The cleanest, label-free way to test whether
the *released* checkpoint actually has that alignment is image->text retrieval, which is
exactly what the hierarchical contrastive loss optimized during Stage 1:

    For N cached slides, build per-scale visual reps (get_visual_scale_reps) and per-scale
    text reps of each slide's OWN ground-truth report (build_hierarchical_text_reps).
    Form the N x N cosine matrix (summed over scales) and measure top-1 / top-5 accuracy
    of matching slide_i's image to text_i.

Interpretation:
    top-1 >> 1/N  -> embeddings ARE aligned; zero-shot classification is viable -> go to PANDA.
    top-1 ~  1/N  -> released projector is generative-only, NOT contrastively aligned;
                     the paper's zero-shot numbers are not reproducible from public weights.

Usage:
    python scripts/diagnostics/probe_alignment.py --jsonl data/tcga-acc/wsi_bench_test.jsonl \
        --features-base features/tcga-acc [--text-type Report]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import OrderedDict
from pathlib import Path

import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]  # repo root (scripts/diagnostics/<file>)
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "upstream"))

SCALES = ("cell", "patch", "region", "wsi")


def load_model(s):
    from mllm_hwsi import VLProjectorConfig, MLLMHWSI
    cfg = VLProjectorConfig(
        llm_dim=s.model.llm_dim, hidden_dim=s.model.proj_hidden_dim, dropout=s.model.dropout,
        use_layernorm=True, num_query_tokens=s.model.num_slide_tokens,
        projector_type=s.model.projector_type,
    )
    local_dir = s.abspath(s.model.local_dir)
    source = str(local_dir) if (local_dir / "config.json").exists() else s.model.name
    dtype = torch.float16 if s.device.startswith("cuda") else torch.float32
    model = MLLMHWSI.from_pretrained(source=source, projector_cfg=cfg, device=s.device,
                                     dtype=dtype, token=s.hf_token)
    model.eval()
    return model


def topk_acc(sim: torch.Tensor, k: int) -> float:
    """Diagonal-match top-k accuracy for an (N,N) image->text similarity matrix."""
    n = sim.shape[0]
    target = torch.arange(n, device=sim.device)
    topk = sim.topk(min(k, n), dim=1).indices
    return (topk == target.unsqueeze(1)).any(dim=1).float().mean().item()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--features-base", required=True)
    ap.add_argument("--text-type", default="Report",
                    help="metadata test_type whose T-answer is the paired text (Report/Caption/Classification)")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    from app.config import get_settings
    from data_utils import load_slide_feature_quadruplet
    from main_utils import get_visual_scale_reps, build_hierarchical_text_reps

    s = get_settings()
    base = Path(args.features_base).resolve()
    have = {p.stem for p in (base / "wsi").glob("*.pt")}
    if not have:
        raise SystemExit(f"no cached slides under {base}/wsi")

    # Pair each cached slide with its OWN ground-truth text of the requested type.
    paired: "OrderedDict[str,str]" = OrderedDict()
    for line in Path(args.jsonl).read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        if str(r.get("metadata", "")).lower() != args.text_type.lower():
            continue
        sid = next((h for h in have if h in str(r.get("question_id", ""))), None)
        ans = str(r.get("T-answer", "")).strip()
        if sid and ans and sid not in paired:
            paired[sid] = ans
    if args.limit:
        paired = OrderedDict(list(paired.items())[:args.limit])
    if len(paired) < 3:
        raise SystemExit(f"only {len(paired)} slides paired with {args.text_type} text; need >=3.")
    print(f"[probe] {len(paired)} slides paired with their own {args.text_type} text. chance top-1 = {1/len(paired):.3f}")

    model = load_model(s)
    dtype = next(model.vl_projector.parameters()).dtype
    dev = model.device

    # Build per-scale visual reps (N,D) and text reps (N,D).
    vis = {sc: [] for sc in SCALES}
    sids = list(paired.keys())
    with torch.no_grad():
        for sid in sids:
            wsi, region, patch, cell = load_slide_feature_quadruplet(
                slide_id=sid, wsi_feat_dir=str(base / "wsi"),
                region_feat_dir=str(base / "region_4k"),
                patch_feat_dir=str(base / "patches_filtered"),
                cell_feat_dir=str(base / "cells"),
                cell_pt_filename="encoded_cell_features.pt",
            )
            _, vr = get_visual_scale_reps(
                model, wsi.to(dev, dtype), region.to(dev, dtype),
                patch.to(dev, dtype), cell.to(dev, dtype))
            for sc in SCALES:
                vis[sc].append(vr[sc].squeeze(0))
        txt = build_hierarchical_text_reps(model.tokenizer, model.embed_tokens,
                                           [paired[s] for s in sids], dev, dtype)

    print(f"\n{'scale':>8} | top-1   top-5")
    sim_sum = None
    for sc in SCALES:
        V = F.normalize(torch.stack(vis[sc]).float(), dim=-1)   # (N,D)
        T = F.normalize(txt[sc].float(), dim=-1)                # (N,D)
        sim = V @ T.t()
        sim_sum = sim if sim_sum is None else sim_sum + sim
        print(f"{sc:>8} | {topk_acc(sim,1):.3f}   {topk_acc(sim,5):.3f}")
    print(f"{'SUM':>8} | {topk_acc(sim_sum,1):.3f}   {topk_acc(sim_sum,5):.3f}")

    n = len(sids)
    verdict = ("ALIGNED -> zero-shot viable, proceed to PANDA"
               if topk_acc(sim_sum, 1) > 2.0 / n else
               "NOT ALIGNED -> released projector looks generative-only")
    print(f"\n[probe] chance top-1 = {1/n:.3f}.  VERDICT: {verdict}")


if __name__ == "__main__":
    main()
