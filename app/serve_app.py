#!/usr/bin/env python3
"""Online 'serve' phase — Gradio web app for MLLM-HWSI inference.

Loads ONLY the LLM + multi-scale projectors (~17 GB fp16) and answers questions from the
cached per-slide tokens produced by the offline build phase. Binds 0.0.0.0 so it is
reachable on the host's public IP. Defaults are read from config.yaml; nothing here needs
editing for a normal run.

If a chosen slide has no cached features yet, the app launches
`scripts/build_features.py --slide <id>` in a background thread and streams its log.

Run:  python -m app.serve_app   (or `make serve`)
"""
from __future__ import annotations

import queue
import subprocess
import sys
import io
import threading
from pathlib import Path
from typing import List, Optional, Tuple

import gradio as gr
import openslide
import torch
from openslide.deepzoom import DeepZoomGenerator

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "upstream"))   # vendored upstream modules

from app.config import get_settings  # noqa: E402

S = get_settings()
CELL_PT_FILENAME = "encoded_cell_features.pt"

# Task -> prompt template. Morphology/VQA uses the raw user question; the others wrap it.
TASK_TEMPLATES = {
    "Morphology": "{q}",
    "Report": "Generate a comprehensive pathology report for this whole-slide image.",
    "Classification": ("Based on the whole-slide image, classify the case. "
                       "Answer with a single diagnosis label.{q}"),
    "Caption": "Describe this whole-slide image.",
}


# --------------------------------------------------------------------------- #
def list_slides() -> List[str]:
    wsi_dir = S.abspath(S.dataset.wsi_dir)
    exts = {".svs", ".tif", ".tiff", ".ndpi", ".mrxs", ".scn", ".vms", ".vmu", ".bif"}
    if not wsi_dir.exists():
        return []
    return sorted({p.stem for p in wsi_dir.iterdir() if p.suffix.lower() in exts})


def features_present(slide_id: str) -> bool:
    base = S.feature_base
    checks = [
        base / "wsi" / f"{slide_id}.pt",
        base / "region_4k" / f"{slide_id}.pt",
        base / "patches_filtered" / f"{slide_id}.pt",
        base / "cells" / slide_id / CELL_PT_FILENAME,
    ]
    return all(p.exists() for p in checks)


def wsi_path_for(slide_id: str):
    wsi_dir = S.abspath(S.dataset.wsi_dir)
    for p in wsi_dir.iterdir():
        if p.stem == slide_id:
            return p
    return None


# --------------------------------------------------------------------------- #
# Deep-zoom slide viewer (OpenSlide DeepZoom tiles + OpenSeadragon)
# --------------------------------------------------------------------------- #
_DZ_CACHE: dict = {}          # slide_id -> (OpenSlide, DeepZoomGenerator)
_DZ_TILE_SIZE = 254


def _deepzoom(slide_id: str) -> Optional[DeepZoomGenerator]:
    if slide_id not in _DZ_CACHE:
        wp = wsi_path_for(slide_id)
        if not wp:
            return None
        slide = openslide.OpenSlide(str(wp))
        dz = DeepZoomGenerator(slide, tile_size=_DZ_TILE_SIZE, overlap=1, limit_bounds=True)
        _DZ_CACHE[slide_id] = (slide, dz)
    return _DZ_CACHE[slide_id][1]


def render_preview(slide_id: str) -> str:
    """Embed a pan/zoom OpenSeadragon viewer (via an iframe to /viewer/<slide>)."""
    if not slide_id or not wsi_path_for(slide_id):
        return "<div style='padding:1em;color:#888'>No slide selected.</div>"
    return (
        f"<iframe src='/viewer/{slide_id}' title='slide viewer' "
        f"style='width:100%;height:520px;border:1px solid #ddd;border-radius:8px'></iframe>"
        f"<div style='margin-top:4px'><a href='/viewer/{slide_id}' target='_blank'>"
        f"↗ open full-screen viewer</a></div>"
    )


def render_evidence(slide_id: str):
    """HPS-selected evidence patches the model conditioned on (needs cached features)."""
    from app.evidence import evidence_patches
    wp = wsi_path_for(slide_id) if slide_id else None
    if not wp or not features_present(slide_id):
        return []
    base = S.feature_base
    try:
        return evidence_patches(
            wsi_path=wp,
            coord_path=base / "coords_region4096_valid" / f"{slide_id}.h5",
            indices_path=base / "patches_filtered" / f"{slide_id}.pt",
            region_size=S.build.region_size,
            patch_size=S.build.patch_size,
            magnification=S.build.magnification,
        )
    except Exception as exc:  # noqa: BLE001 — surface in server log, keep UI responsive
        print(f"[serve] evidence rendering failed for {slide_id}: {exc!r}")
        return []


def load_features(slide_id: str) -> Tuple:
    from data_utils import load_slide_feature_quadruplet
    base = S.feature_base
    return load_slide_feature_quadruplet(
        slide_id=slide_id,
        wsi_feat_dir=str(base / "wsi"),
        region_feat_dir=str(base / "region_4k"),
        patch_feat_dir=str(base / "patches_filtered"),
        cell_feat_dir=str(base / "cells"),
        cell_pt_filename=CELL_PT_FILENAME,
    )


_MODEL = None  # loaded once, reused across slides


def load_model():
    global _MODEL
    if _MODEL is not None:
        return _MODEL
    from mllm_hwsi import VLProjectorConfig, MLLMHWSI

    cfg = VLProjectorConfig(
        llm_dim=S.model.llm_dim,
        hidden_dim=S.model.proj_hidden_dim,
        dropout=S.model.dropout,
        use_layernorm=True,
        num_query_tokens=S.model.num_slide_tokens,
        projector_type=S.model.projector_type,
    )
    # Prefer a local snapshot if present, else the HF repo id (auto-download).
    local_dir = S.abspath(S.model.local_dir)
    source = str(local_dir) if (local_dir / "config.json").exists() else S.model.name
    dtype = torch.float16 if S.device.startswith("cuda") else torch.float32

    print(f"[serve] loading model from {source} on {S.device} ({dtype}) ...")
    _MODEL = MLLMHWSI.from_pretrained(
        source=source,
        projector_cfg=cfg,
        device=S.device,
        dtype=dtype,
        token=S.hf_token,
    )
    _MODEL.eval()
    print("[serve] model ready.")
    return _MODEL


def _run_build(slide_id: str, log_q: "queue.Queue") -> None:
    cmd = [sys.executable, str(REPO_ROOT / "scripts" / "build_features.py"),
           "--slide", slide_id]
    log_q.put(f"[build] $ {' '.join(cmd)}\n")
    try:
        proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT), stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True)
        for line in proc.stdout:
            log_q.put(line)
        proc.wait()
        log_q.put(f"[build] finished (exit {proc.returncode}).\n")
    except Exception as exc:  # noqa: BLE001
        log_q.put(f"[build] error: {exc}\n")
    finally:
        log_q.put(None)


# --------------------------------------------------------------------------- #
def build_ui() -> gr.Blocks:
    g = S.serve.generation
    with gr.Blocks(title="MLLM-HWSI WSI Inference") as demo:
        gr.Markdown("# MLLM-HWSI — Whole-Slide Image Inference\n"
                    "Pick a slide, choose a task, and ask. Features are extracted on "
                    "first use and cached.")
        log_q_state = gr.State(None)

        with gr.Row():
            slide_dd = gr.Dropdown(label="Slide", choices=list_slides(),
                                   value=(list_slides() or [None])[0])
            task_dd = gr.Dropdown(label="Task", choices=list(TASK_TEMPLATES),
                                  value=S.task if S.task in TASK_TEMPLATES else "Morphology")
            refresh_btn = gr.Button("↻ Slides")
        load_btn = gr.Button("Load / Prepare slide", variant="primary")
        status = gr.Textbox(label="Status", interactive=False, lines=2)
        gr.Markdown("**Slide preview** — scroll to zoom, drag to pan.")
        preview = gr.HTML(render_preview((list_slides() or [None])[0]))

        with gr.Accordion("📋 Build log", open=False):
            log_box = gr.Textbox(label="Feature-extraction log", lines=16, interactive=False)
            log_refresh = gr.Button("↻ Refresh log")

        chat = gr.Chatbot(label="Answer", height=420)   # gradio 6: messages format is default
        with gr.Row():
            q_box = gr.Textbox(label="Question", scale=8,
                               placeholder="e.g. What is the predominant tissue architecture?")
            send = gr.Button("Send", variant="primary", scale=1)
        clear = gr.Button("Clear")

        with gr.Accordion("🔬 Evidence patches", open=False):
            gr.Markdown("The HPS-selected patches the model conditioned on (vision-based, "
                        "so the same for any question about this slide).")
            evidence_btn = gr.Button("🔍 Show evidence patches")
            evidence_gallery = gr.Gallery(label="HPS-selected patches", columns=6, height=320)

        # ---- callbacks ---------------------------------------------------- #
        def on_refresh():
            return gr.update(choices=list_slides())

        def on_load(slide_id):
            if not slide_id:
                return "⚠️ No slide selected.", None
            if not features_present(slide_id):
                lq = queue.Queue()
                threading.Thread(target=_run_build, args=(slide_id, lq), daemon=True).start()
                return (f"⏳ Extracting features for '{slide_id}' — watch the build log, "
                        "then click Load again."), lq
            try:
                load_model()
            except Exception as exc:  # noqa: BLE001
                return f"❌ Model load failed: {exc}", None
            return f"✅ '{slide_id}' ready ({S.feature_base}). Ask away.", None

        def on_log_refresh(lq):
            if lq is None:
                return "", lq
            lines = []
            try:
                while True:
                    item = lq.get_nowait()
                    if item is None:
                        lines.append("\n[build] done.")
                        return "".join(lines), None
                    lines.append(item)
            except queue.Empty:
                pass
            return "".join(lines), lq

        def on_send(question, task, slide_id, history):
            history = history or []
            if not slide_id or not features_present(slide_id):
                history += [{"role": "user", "content": question or ""},
                            {"role": "assistant",
                             "content": "⚠️ Load/prepare a slide with cached features first."}]
                return history, ""
            prompt = TASK_TEMPLATES.get(task, "{q}").format(q=question or "")
            try:
                model = load_model()
                feats = load_features(slide_id)
                wsi, region, patch, cell = feats
                answer = model.generate_from_features(
                    wsi=wsi, region=region, patch=patch, cell=cell, prompt=prompt,
                    max_new_tokens=g.max_new_tokens, temperature=g.temperature,
                    top_p=g.top_p, do_sample=g.do_sample, num_beams=g.num_beams,
                    repetition_penalty=g.repetition_penalty,
                    length_penalty=g.length_penalty,
                    no_repeat_ngram_size=g.no_repeat_ngram_size,
                )
            except Exception as exc:  # noqa: BLE001
                answer = f"❌ Inference error: {exc}"
            history += [{"role": "user", "content": question or f"[{task}]"},
                        {"role": "assistant", "content": answer}]
            return history, ""

        refresh_btn.click(on_refresh, outputs=[slide_dd])
        slide_dd.change(render_preview, inputs=[slide_dd], outputs=[preview])
        load_btn.click(on_load, inputs=[slide_dd], outputs=[status, log_q_state]).then(
            render_preview, inputs=[slide_dd], outputs=[preview])
        evidence_btn.click(render_evidence, inputs=[slide_dd], outputs=[evidence_gallery])
        log_refresh.click(on_log_refresh, inputs=[log_q_state], outputs=[log_box, log_q_state])
        send.click(on_send, inputs=[q_box, task_dd, slide_dd, chat], outputs=[chat, q_box])
        q_box.submit(on_send, inputs=[q_box, task_dd, slide_dd, chat], outputs=[chat, q_box])
        clear.click(lambda: [], outputs=[chat])
    return demo


def build_fastapi():
    """FastAPI app hosting the DeepZoom tile server + viewer page, with Gradio mounted at /."""
    import uvicorn  # noqa: F401  (imported here so module import stays light)
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import HTMLResponse, Response
    from fastapi.staticfiles import StaticFiles

    api = FastAPI()
    api.mount("/static", StaticFiles(directory=str(REPO_ROOT / "app" / "static")), name="static")

    @api.get("/dzi/{slide_id}.dzi")
    def dzi(slide_id: str):
        dz = _deepzoom(slide_id)
        if dz is None:
            raise HTTPException(404, "slide not found")
        return Response(dz.get_dzi("jpeg"), media_type="application/xml")

    @api.get("/dzi/{slide_id}_files/{level}/{tile}")
    def dzi_tile(slide_id: str, level: int, tile: str):
        dz = _deepzoom(slide_id)
        if dz is None:
            raise HTTPException(404, "slide not found")
        col_row = tile.rsplit(".", 1)[0]
        col, row = (int(v) for v in col_row.split("_"))
        try:
            img = dz.get_tile(level, (col, row))
        except (ValueError, IndexError):
            raise HTTPException(404, "tile out of range")
        buf = io.BytesIO()
        img.save(buf, "jpeg", quality=80)
        return Response(buf.getvalue(), media_type="image/jpeg")

    @api.get("/viewer/{slide_id}", response_class=HTMLResponse)
    def viewer(slide_id: str):
        return f"""<!doctype html><html><head><meta charset='utf-8'>
<style>html,body,#osd{{margin:0;height:100%;width:100%;background:#111}}</style>
<script src='/static/openseadragon/openseadragon.min.js'></script></head>
<body><div id='osd'></div><script>
OpenSeadragon({{id:'osd',prefixUrl:'/static/openseadragon/images/',
  showNavigator:true,tileSources:'/dzi/{slide_id}.dzi'}});
</script></body></html>"""

    return gr.mount_gradio_app(api, build_ui(), path="/")


def main() -> None:
    import uvicorn
    uvicorn.run(build_fastapi(), host=S.serve.host, port=S.serve.port)


if __name__ == "__main__":
    main()
