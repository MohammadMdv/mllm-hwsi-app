#!/usr/bin/env python3
"""Download all weights needed for MLLM-HWSI inference.

1. LLM + projectors: HF snapshot of `model.name` (Bastech/MLLM-HWSI, ungated) ->
   `model.local_dir`. This includes `vl_projector.pt`.
2. Encoders (CellViT, HIPT vit_256/vit_4096, CONCH): the upstream authors' Google
   Drive folders -> `model_cache/encoders/` via `gdown --folder`.

All network operations fall back to the configured proxy on failure
(see app/netutil and config.yaml `network`).

Usage:
    python scripts/download_weights.py [--what all|llm|encoders]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.config import get_settings  # noqa: E402
from app.netutil import with_proxy_fallback  # noqa: E402


def download_llm(s) -> None:
    from huggingface_hub import snapshot_download

    local_dir = s.abspath(s.model.local_dir)
    local_dir.mkdir(parents=True, exist_ok=True)
    print(f"[weights] HF snapshot {s.model.name} -> {local_dir}")

    def _go():
        snapshot_download(
            repo_id=s.model.name,
            local_dir=str(local_dir),
            token=s.hf_token,            # optional; repo is ungated
            ignore_patterns=["*.md", ".gitattributes"],
        )

    with_proxy_fallback(_go, use_proxy=s.network.use_proxy, proxy_url=s.network.proxy_url)
    print(f"[weights] LLM + projectors ready. Expect vl_projector.pt at "
          f"{local_dir / 'vl_projector.pt'}")


def download_encoders(s) -> None:
    import gdown

    enc_dir = s.abspath("model_cache/encoders")
    enc_dir.mkdir(parents=True, exist_ok=True)
    folders = s.encoders.gdrive_folders
    for name, url in folders.items():
        print(f"[weights] gdown folder '{name}' -> {enc_dir}")

        def _go(u=url):
            gdown.download_folder(url=u, output=str(enc_dir), quiet=False,
                                  use_cookies=False, remaining_ok=True)

        with_proxy_fallback(_go, use_proxy=s.network.use_proxy, proxy_url=s.network.proxy_url)

    expected = [s.encoders.cellvit_ckpt, s.encoders.hipt_256_ckpt,
                s.encoders.hipt_4k_ckpt, s.encoders.conch_ckpt]
    print("[weights] Encoder checkpoints expected (move/rename if gdown nested them):")
    for rel in expected:
        p = s.abspath(rel)
        print(f"   {'OK ' if p.exists() else 'MISSING '} {p}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Download MLLM-HWSI inference weights")
    ap.add_argument("--what", choices=["all", "llm", "encoders"], default="all")
    args = ap.parse_args()

    s = get_settings()
    if args.what in ("all", "llm"):
        download_llm(s)
    if args.what in ("all", "encoders"):
        download_encoders(s)


if __name__ == "__main__":
    main()
