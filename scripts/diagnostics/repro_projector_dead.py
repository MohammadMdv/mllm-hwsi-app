#!/usr/bin/env python3
"""Self-contained reproduction: the released MLLM-HWSI VL projector ignores its input.

Drop this file into the HWSI-MLLM repo root and run it. It depends ONLY on this repo
(`mllm_hwsi.py`, `data_utils.py`) and the public `Bastech/MLLM-HWSI` weights — no extra packages.

It checks three things on the RELEASED model:
  1. the projector loads cleanly (0 missing / 0 unexpected keys);
  2. for diverse real slides, the projector's 64 output tokens are identical (cosine ~1.0);
  3. random-noise inputs produce the SAME output as real slides (cosine ~1.0) => input ignored.

Usage:
    python repro_projector_dead.py \
        --wsi_feat_dir   <feat>/wsi \
        --region_feat_dir <feat>/region_4k \
        --patch_feat_dir  <feat>/patches_filtered \
        --cell_feat_dir   <feat>/cells \
        --cell_pt_filename encoded_cell_features.pt
"""
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from mllm_hwsi import MLLMHWSI
from data_utils import load_slide_feature_quadruplet


def mean_pairwise_cos(X: torch.Tensor) -> float:
    Xn = F.normalize(X.float(), dim=-1)
    S = Xn @ Xn.t()
    n = S.shape[0]
    return float(S[~torch.eye(n, dtype=torch.bool)].mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name", default="Bastech/MLLM-HWSI")
    ap.add_argument("--wsi_feat_dir", required=True)
    ap.add_argument("--region_feat_dir", required=True)
    ap.add_argument("--patch_feat_dir", required=True)
    ap.add_argument("--cell_feat_dir", required=True)
    ap.add_argument("--cell_pt_filename", default="encoded_cell_features.pt")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--random", type=int, default=8)
    args = ap.parse_args()

    dtype = torch.float16 if args.device.startswith("cuda") else torch.float32
    model, info = MLLMHWSI.from_pretrained(
        source=args.model_name, device=args.device, dtype=dtype,
        load_projector=True, return_loading_info=True,
    )
    model.eval()
    pj = info["vl_projector"] or {}
    print(f"[load]   missing={len(pj.get('missing_keys', []))}  "
          f"unexpected={len(pj.get('unexpected_keys', []))}   (0/0 == clean load)")

    dev = model.device
    enc_dtype = next(model.vl_projector.parameters()).dtype

    def proj(wsi, region, patch, cell) -> torch.Tensor:
        st = model.vl_projector(
            wsi=wsi.to(dev, enc_dtype), region=region.to(dev, enc_dtype),
            patch=patch.to(dev, enc_dtype), cell=cell.to(dev, enc_dtype),
        )                      # (1, 64, D)
        return st.squeeze(0).float().cpu()

    sids = sorted(p.stem for p in Path(args.wsi_feat_dir).glob("*.pt"))
    assert len(sids) >= 3, "need >=3 cached slides"

    raw, flat = [], []
    shapes = scale = None
    with torch.no_grad():
        for sid in sids:
            q = load_slide_feature_quadruplet(
                sid, args.wsi_feat_dir, args.region_feat_dir,
                args.patch_feat_dir, args.cell_feat_dir, args.cell_pt_filename)
            raw.append(q[0].squeeze(0).float().cpu())
            flat.append(proj(*q).reshape(-1))
            if shapes is None:
                shapes = [t.shape for t in q]
                scale = float(q[0].float().std())

    print(f"[input ] {len(sids)} slides | raw WSI features mean pairwise cos = "
          f"{mean_pairwise_cos(torch.stack(raw)):.4f}   (diverse)")
    Fl = torch.stack(flat)
    print(f"[output] projector 64xD tokens mean pairwise cos = "
          f"{mean_pairwise_cos(Fl):.4f}   (1.0 => identical across slides)")

    if args.random:
        rnd = []
        with torch.no_grad():
            for _ in range(args.random):
                t = [torch.randn(s) * scale for s in shapes]
                rnd.append(proj(*t).reshape(-1))
        cross = float(F.cosine_similarity(Fl.mean(0, keepdim=True),
                                          torch.stack(rnd).mean(0, keepdim=True)))
        print(f"[random] real-output vs random-noise-output cosine = "
              f"{cross:.4f}   (1.0 => input ignored)")


if __name__ == "__main__":
    main()
