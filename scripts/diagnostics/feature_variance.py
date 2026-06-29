#!/usr/bin/env python3
"""Is the released projector DEAD (output independent of input)? Rigorous check.

grounding_test.py showed the model's diagnosis doesn't depend on the slide. feature_variance
localizes it to the projector and tests, three ways, whether the projector's output depends on
its input at all:

  1. Across REAL slides, mean pairwise cosine of the projector's 64 slide-tokens, computed BOTH
     mean-pooled (D,) and FULL/unpooled (64*D,) so collapse can't be a pooling artifact.
  2. Output magnitude vs across-slide variation (is the 'variation' negligible vs token scale?).
  3. (--random K) push K random-noise feature sets (matched to real shapes & scale) through the
     projector. If REAL and RANDOM inputs produce the SAME constant tokens, the input pathway is
     provably dead — not a property of these particular slides.

Verdict logic: cos ~1.0 among real AND real-vs-random ~1.0  ->  projector ignores its input.

    python scripts/diagnostics/feature_variance.py --features-base features/tcga-acc --random 8
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]  # repo root (scripts/diagnostics/<file>)
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "upstream"))


def mean_pairwise_cosine(X: torch.Tensor) -> tuple[float, float]:
    Xn = F.normalize(X.float(), dim=-1)
    S = Xn @ Xn.t()
    n = S.shape[0]
    off = S[~torch.eye(n, dtype=torch.bool)]
    return float(off.mean()), float(off.max())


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


def project(model, wsi, region, patch, cell, enc_dtype, dev):
    st = model.vl_projector(
        wsi=wsi.to(dev, enc_dtype), region=region.to(dev, enc_dtype),
        patch=patch.to(dev, enc_dtype), cell=cell.to(dev, enc_dtype),
    )  # (1, 64, D)
    return st.squeeze(0).float().cpu()  # (64, D)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features-base", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--random", type=int, default=0, help="also push K random-noise inputs through")
    args = ap.parse_args()

    from app.config import get_settings
    from data_utils import load_slide_feature_quadruplet

    s = get_settings()
    base = Path(args.features_base).resolve()
    sids = sorted(p.stem for p in (base / "wsi").glob("*.pt"))
    if args.limit:
        sids = sids[:args.limit]
    if len(sids) < 3:
        raise SystemExit(f"only {len(sids)} cached slides; need >=3")
    print(f"[var] {len(sids)} slides" + (f", {args.random} random inputs" if args.random else ""))

    model = load_model(s)
    dev = model.device
    enc_dtype = next(model.vl_projector.parameters()).dtype

    raw_wsi, tok_pool, tok_flat = [], [], []
    shapes = None
    raw_scale = None
    with torch.no_grad():
        for sid in sids:
            q = load_slide_feature_quadruplet(
                slide_id=sid, wsi_feat_dir=str(base / "wsi"),
                region_feat_dir=str(base / "region_4k"),
                patch_feat_dir=str(base / "patches_filtered"),
                cell_feat_dir=str(base / "cells"),
                cell_pt_filename="encoded_cell_features.pt",
            )
            wsi, region, patch, cell = q
            raw_wsi.append(wsi.squeeze(0).float().cpu())
            st = project(model, wsi, region, patch, cell, enc_dtype, dev)
            tok_pool.append(st.mean(dim=0))
            tok_flat.append(st.reshape(-1))
            if shapes is None:
                shapes = [t.shape for t in q]
                raw_scale = float(wsi.float().std())

    raw = torch.stack(raw_wsi)
    P = torch.stack(tok_pool)         # (n, D)
    Fl = torch.stack(tok_flat)        # (n, 64*D)

    raw_m, raw_mx = mean_pairwise_cosine(raw)
    p_m, p_mx = mean_pairwise_cosine(P)
    f_m, f_mx = mean_pairwise_cosine(Fl)
    tok_norm = float(P.norm(dim=-1).mean())
    tok_var = float(P.std(dim=0).mean())

    print("=" * 66)
    print(f"  RAW WSI features  : mean pairwise cos = {raw_m:.4f} (max {raw_mx:.4f})   [diverse if < ~0.9]")
    print(f"  projector tokens  : mean pairwise cos = {p_m:.4f} (pooled)  {f_m:.4f} (full 64xD)")
    print(f"  token scale       : mean |token| = {tok_norm:.3f}   across-slide std = {tok_var:.4f}"
          f"   ({100*tok_var/max(tok_norm,1e-6):.2f}% of magnitude)")

    if args.random:
        with torch.no_grad():
            rnd_flat = []
            ref = None
            for _ in range(args.random):
                wsi = torch.randn(shapes[0]) * raw_scale
                region = torch.randn(shapes[1]) * raw_scale
                patch = torch.randn(shapes[2]) * raw_scale
                cell = torch.randn(shapes[3]) * raw_scale
                st = project(model, wsi, region, patch, cell, enc_dtype, dev)
                rnd_flat.append(st.reshape(-1))
                ref = st.mean(dim=0) if ref is None else ref
            R = torch.stack(rnd_flat)
            r_m, _ = mean_pairwise_cosine(R)
            # cosine between mean-real token and mean-random token (pooled)
            mean_real = P.mean(dim=0)
            mean_rand = ref
            cross = float(F.cosine_similarity(mean_real.unsqueeze(0), mean_rand.unsqueeze(0)))
        print("-" * 66)
        print(f"  RANDOM-noise inputs: tokens mean pairwise cos = {r_m:.4f}")
        print(f"  REAL-output  vs  RANDOM-output  cosine        = {cross:.4f}   [~1.0 => input ignored]")

    print("-" * 66)
    dead = (f_m > 0.98)
    if dead and args.random:
        print("  VERDICT: PROJECTOR IS DEAD — identical output for diverse REAL and RANDOM inputs.\n"
              "           The input pathway contributes ~nothing; output is the constant query bank.")
    elif dead:
        print("  VERDICT: PROJECTOR COLLAPSED — identical tokens across diverse real slides.\n"
              "           Re-run with --random to confirm input-independence definitively.")
    elif raw_m > 0.98:
        print("  VERDICT: RAW FEATURES collapsed -> extraction degenerate (fixable on our side).")
    else:
        print("  VERDICT: tokens vary -> projector is alive; look elsewhere for the grounding loss.")


if __name__ == "__main__":
    main()
