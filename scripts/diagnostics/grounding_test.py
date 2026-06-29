#!/usr/bin/env python3
"""Is the RELEASED generative model actually image-grounded?

The projector loads cleanly but its pooled embeddings don't discriminate (retrieval at chance).
That tested the embedding space. This tests the GENERATIVE path the model actually uses: the
64 slide-tokens injected into the LLM. If the model is grounded, a slide's OWN features should
make its OWN gold label more likely than another slide's features do.

Method (generative analog of probe_alignment.py): with one fixed prompt, build
    M[i][j] = logP( gold_label_i | features_j, prompt )      (per-token mean log-prob)
for all cached slides i, j. The PMI/no-image prior is independent of j, so it cancels when we
take the per-row argmax over j. Grounded  <=>  row i's max is at j=i (the diagonal).

    top-1 diagonal accuracy >> 1/N      -> GROUNDED  -> generative classification pivot is worth it
    top-1 ~ 1/N  (and mean diag ~ off)  -> NOT grounded -> a 'classification number' would just
                                            measure the LLM's text prior; skip the PANDA download.

Usage:
    python scripts/diagnostics/grounding_test.py --spec data/tcga-acc/zeroshot_labels_smoke.json \
        --features-base features/tcga-acc
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]  # repo root (scripts/diagnostics/<file>)
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "upstream"))

QUESTION = "What is the histological classification of this whole-slide image?"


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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True, help="zeroshot spec JSON (slide_id -> gold label)")
    ap.add_argument("--features-base", required=True)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    from app.config import get_settings
    from app.classify import _text_prefix, _visual_prefix, _label_logprob
    from data_utils import load_slide_feature_quadruplet

    s = get_settings()
    spec = json.loads(Path(args.spec).read_text())
    labels: dict[str, str] = spec["labels"]
    desc = spec.get("class_descriptions", {})

    base = Path(args.features_base).resolve()
    have = {p.stem for p in (base / "wsi").glob("*.pt")}
    sids = [sid for sid in labels if sid in have]
    if args.limit:
        sids = sids[:args.limit]
    n = len(sids)
    if n < 3:
        raise SystemExit(f"only {n} labelled+cached slides; need >=3")
    # Human-readable label text per slide (use class description if present, else the raw label).
    gold_text = [desc.get(labels[sid], labels[sid]) for sid in sids]
    print(f"[ground] {n} slides. chance diagonal top-1 = {1/n:.3f}")

    model = load_model(s)
    dev = model.device

    # Load features once per slide.
    feats = {}
    for sid in sids:
        feats[sid] = load_slide_feature_quadruplet(
            slide_id=sid, wsi_feat_dir=str(base / "wsi"),
            region_feat_dir=str(base / "region_4k"),
            patch_feat_dir=str(base / "patches_filtered"),
            cell_feat_dir=str(base / "cells"),
            cell_pt_filename="encoded_cell_features.pt",
        )

    # Pre-tokenize each gold label once.
    ans_ids = [model.tokenizer(" " + t.strip(), return_tensors="pt",
                               add_special_tokens=False).input_ids.to(dev) for t in gold_text]

    text_prefix = _text_prefix(model, QUESTION, " The histological classification is")

    # M[i][j] = logP(label_i | features_j)
    M = torch.full((n, n), float("nan"))
    with torch.no_grad():
        for j, sid in enumerate(sids):
            wsi, region, patch, cell = feats[sid]
            vprefix = _visual_prefix(model, wsi, region, patch, cell, text_prefix)
            for i in range(n):
                if ans_ids[i].shape[1] == 0:
                    continue
                M[i, j] = _label_logprob(model, vprefix, ans_ids[i])
            print(f"  scored column j={j+1}/{n} ({sid[:24]})", end="\r")
    print()

    # Diagonal-as-argmax accuracy over j (which features make label_i most likely?).
    def topk_diag(mat: torch.Tensor, k: int) -> float:
        idx = mat.topk(min(k, mat.shape[1]), dim=1).indices
        tgt = torch.arange(mat.shape[0]).unsqueeze(1)
        return (idx == tgt).any(dim=1).float().mean().item()

    diag = M.diagonal()
    off = M.clone(); off.fill_diagonal_(float("nan"))
    mean_diag = float(torch.nanmean(diag))
    mean_off = float(torch.nanmean(off))
    t1, t5 = topk_diag(M, 1), topk_diag(M, 5)

    # Per-slide: does own-features beat the average other-slide for its own label?
    win = 0
    for i in range(n):
        others = [M[i, j].item() for j in range(n) if j != i]
        if M[i, i].item() > (sum(others) / max(1, len(others))):
            win += 1
    winrate = win / n

    print("=" * 64)
    print(f"[grounding]  n={n}  chance top-1={1/n:.3f}")
    print(f"  diagonal top-1 = {t1:.3f}   top-5 = {t5:.3f}")
    print(f"  mean logP own-features (diag)      = {mean_diag:.4f}")
    print(f"  mean logP other-features (off-diag)= {mean_off:.4f}")
    print(f"  own-beats-average-other win rate   = {winrate:.3f}  (chance 0.5)")
    grounded = (t1 > 2.0 / n) and (mean_diag > mean_off) and (winrate > 0.6)
    print(f"\n  VERDICT: {'GROUNDED -> generative classification pivot is worth it' if grounded else 'NOT grounded -> output is prior-dominated; skip the PANDA download'}")

    out = REPO / "results" / "grounding_test.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({
        "n": n, "chance_top1": 1 / n, "diag_top1": t1, "diag_top5": t5,
        "mean_diag": mean_diag, "mean_offdiag": mean_off, "winrate": winrate,
        "grounded": grounded, "slides": sids,
    }, indent=2))
    print(f"  saved -> {out}")


if __name__ == "__main__":
    main()
