#!/usr/bin/env python3
"""Load-integrity check for the released VL projector.

The probe (probe_alignment.py) found image<->text retrieval at chance, which is ANOMALOUS:
Stage 2 trains the projector with the hierarchical contrastive loss and Stage 3 FREEZES it,
so the released vl_projector.pt should be contrastively aligned. The most likely benign
explanation is a SILENT load failure: from_pretrained uses load_state_dict(strict=False),
so a key/shape mismatch loads nothing and leaves the projector at random init.

This script loads exactly as the app does (cfg from config.yaml) with return_loading_info,
prints missing/unexpected keys, and verifies that loaded params actually equal the checkpoint
tensors (i.e., real trained weights, not random init).

    python scripts/diagnostics/check_projector_load.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]  # repo root (scripts/diagnostics/<file>)
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "upstream"))


def main() -> None:
    from app.config import get_settings
    from mllm_hwsi import VLProjectorConfig, MLLMHWSI, MultiLevelProjectorEncoder

    s = get_settings()
    cfg = VLProjectorConfig(
        llm_dim=s.model.llm_dim, hidden_dim=s.model.proj_hidden_dim, dropout=s.model.dropout,
        use_layernorm=True, num_query_tokens=s.model.num_slide_tokens,
        projector_type=s.model.projector_type,
    )
    local_dir = s.abspath(s.model.local_dir)
    source = str(local_dir) if (local_dir / "config.json").exists() else s.model.name
    print(f"[check] source = {source}")

    model, info = MLLMHWSI.from_pretrained(
        source=source, projector_cfg=cfg, device=s.device,
        dtype=torch.float16 if s.device.startswith("cuda") else torch.float32,
        token=s.hf_token, return_loading_info=True,
    )
    pj = info["vl_projector"] or {}
    missing = pj.get("missing_keys", [])
    unexpected = pj.get("unexpected_keys", [])
    n_params = sum(1 for _ in model.vl_projector.state_dict())
    print(f"[check] projector has {n_params} state-dict tensors")
    print(f"[check] MISSING keys (not found in ckpt, left at init): {len(missing)}")
    for k in missing[:12]:
        print(f"          - {k}")
    print(f"[check] UNEXPECTED keys (in ckpt, not used by model): {len(unexpected)}")
    for k in unexpected[:12]:
        print(f"          - {k}")

    # Load the raw checkpoint and verify at least one shared key actually transferred.
    ckpt_path = local_dir / "vl_projector.pt"
    payload = torch.load(ckpt_path, map_location="cpu")
    raw = payload
    for key in ("vl_projector_state_dict", "pathology_encoder_state_dict", "state_dict"):
        if isinstance(payload, dict) and key in payload:
            raw = payload[key]
            break
    msd = model.vl_projector.state_dict()
    shared = [k for k in raw.keys() if k in msd and raw[k].shape == msd[k].shape]
    print(f"[check] checkpoint tensors: {len(raw)} | shared+shape-match with model: {len(shared)}")

    transferred = 0
    for k in shared:
        if torch.allclose(raw[k].float(), msd[k].float().cpu(), atol=1e-4):
            transferred += 1
    print(f"[check] shared keys whose model weights EQUAL the checkpoint: {transferred}/{len(shared)}")

    frac = transferred / max(1, n_params)
    if not missing and not unexpected and transferred == len(shared) and shared:
        verdict = "CLEAN LOAD — projector is the trained checkpoint. Chance retrieval is a REAL property."
    elif frac < 0.5:
        verdict = ("SILENT MISMATCH — most params did NOT load (random init). "
                   "The probe verdict was an artifact; fix key mapping and re-probe.")
    else:
        verdict = "PARTIAL LOAD — some params transferred, some did not. Investigate key names."
    print(f"\n[check] VERDICT: {verdict}")

    # Show a sample weight's stats (random init ~ small symmetric; trained often differs).
    sample_key = shared[0] if shared else (list(msd)[0] if msd else None)
    if sample_key is not None:
        w = msd[sample_key].float()
        print(f"[check] sample '{sample_key}': mean={w.mean():.5f} std={w.std():.5f} "
              f"shape={tuple(w.shape)}")


if __name__ == "__main__":
    main()
