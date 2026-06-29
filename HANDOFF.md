# HANDOFF — MLLM-HWSI Inference App

> ⚠️ **Outcome update:** later validation showed the released `Bastech/MLLM-HWSI` checkpoint is not
> image-grounded (the VL projector is "dead" — same output for every input, incl. random noise), and
> the paper's zero-shot classification needs unreleased Stage-I encoders. The "runs end-to-end / VQA
> working" notes below describe the *app plumbing*, which is correct, but the generative output is
> driven by the LLM prior, not the slide. See **FINDINGS.md** and `scripts/diagnostics/`.

Full context for the next human/AI session. Kept in sync with README.md.

## Goal
Run **inference only** with MLLM-HWSI (CVPR 2026; hierarchical WSI-level MLLM) on a single 24 GB GPU
(NVIDIA TITAN RTX), packaged in a Dockerized web app mirroring the owner's house style
(Docker + Makefile + config.yaml + offline-build / online-serve split). Training is out of scope
(needs 4×A100). Three target tasks: VQA (Morphology), report generation, zero-shot classification.

## Phase 0 findings (verified against upstream repo + HF API)
- **Weights released & ungated.** HF `Bastech/MLLM-HWSI` (`gated:false`): `model.safetensors` 15.2 GB
  (LoRA-**merged** Qwen2.5-7B, fp16) + `vl_projector.pt` 1.2 GB (multi-scale projectors) +
  `projector_config.json` + tokenizer/config. No separate LoRA adapter — it's pre-merged.
- **Encoders ungated via Google Drive** (gdown): CellViT-256-x40-AMP, HIPT vit_256/vit_4096, CONCH.
  CONCH/SAM-2 *code* installs via pip-git (already in upstream/requirements.txt).
- **Two entrypoints exist upstream:** `main_test.py` (batch eval; test_type ∈ Morphology/Caption/
  Classification/Report; built-in accuracy + BERTScore) and `main_chat.py` (Gradio chatbot).
- **Serve = LLM + projectors only** (~17 GB fp16). Offline encoders run sequentially (time-bound, not
  VRAM-bound). Fits 24 GB with no quantization.
- **No test-time report leakage:** inference uses HPS (vision) patch filtering; DPS (text) is train-only.

## Cache contract (what build produces / serve+eval consume)
`features/<dataset>/` with:
- `wsi/<slide_id>.pt`, `region_4k/<slide_id>.pt`, `patches_filtered/<slide_id>.pt`
- `cells/<slide_id>/encoded_cell_features.pt`
- (intermediates) `coords_region4096_valid/`, plus `features/_regions/` CLAM region h5.

## What this repo adds over upstream
1. House-style scaffold: `config.yaml` + `app/config.py`, Dockerfile, docker-compose, Makefile, uv
   `pyproject.toml`.
2. **`scripts/build_features.py`** — the offline orchestrator upstream referenced as the *missing*
   `run_ext_pipeline.sh`. Chains `ext_regions.py` → `ext_feats_conch_hierar_par.py`
   (`--data_mode inference`, `--process_single_slide`) → `ext_cell_feat_par.py`, sequentially,
   single-slide or whole-dir, skip-existing, namespaced cache.
3. `app/serve_app.py` — leaner Gradio serve using `MLLMHWSIQWEN.from_pretrained(...)` (loads LLM +
   projector together), task selector (Morphology/Report/Classification), background build trigger.
4. `scripts/download_weights.py` / `download_data.py` / `eval.py` with proxy fallback + bootstrap CIs.

## Decisions (owner-confirmed)
- **Serving = Gradio** (not FastAPI) — only requirement was a text Q&A box reachable on the host public
  IP; Gradio already binds 0.0.0.0.
- **Dataset = WSI-LLaVA / TCGA-ACC, subsampled** (`dataset.n_slides`, default 25) — repo-native JSON,
  GT for all three tasks, modest disk (370 GB free on host).
- **Tooling = uv**; **proxy fallback = http://localhost:10809** on any network error (config toggle).

## Build status
- [x] Phase 0 gate — passed.
- [x] Phase 1 spine — scaffold, config, downloads, build orchestrator, Gradio serve, eval, Docker/Make/uv.
- [x] **Runs end-to-end** on the GPU: weights downloaded, 1 slide's features built, Gradio serve answers
      Morphology questions. Fixes applied during bring-up (see "Bring-up fixes" below).
- [x] Phase 2 VQA — working via serve UI.
- [ ] Phase 3 Report / Phase 4 Classification — same generate path; validate via serve + `eval.py`.
- [ ] Honest eval — `eval.py` audited (uses MLLMHWSI + generate_from_features, matching dims). Dataset
      selection is now task-aware (`download_data.py --strategy coverage`) so eval has records.

## Bring-up fixes (already applied)
- Docker daemon + build proxy moved 10808->10809; build uses `network: host` + HTTP(S)_PROXY args.
- Dropped unused conflicting pins from the upstream freeze: `pathopatch` (pydantic<2),
  `wsidicom/wsidicomizer/opentile/dicomweb-client` (numpy<2). Only `openslide` backend is used.
- GPU: snap Docker toolkit set `mode=legacy`; compose uses `runtime: nvidia` (not `gpus: all`).
- CONCH weight downloaded as `pytorch_model.bin` -> config `encoders.conch_ckpt` points there.
- Vendored missing `upstream/utils/file_utils.py` (CLAM `load_pkl/save_pkl`); added `./upstream`
  bind-mount so upstream patches need no rebuild.
- serve_app: removed gradio-6-invalid `Chatbot(type=...)`; fixed class name `MLLMHWSIQWEN`->`MLLMHWSI`
  (upstream main_chat.py referenced a non-existent class).
- Dataset is **WSI-Bench** (JSONL, 527 slides, many TCGA cancers), not TCGA-ACC. gt_json saved verbatim.

## Open risks / things to verify on first real run
- `upstream/requirements.txt` pins are bleeding-edge (torch cu130, transformers 5.5). Confirm the host
  driver supports CUDA 13; else repin torch + change the Dockerfile base tag.
- `build.top_k`: repo default 16 vs paper ~48 — verify which the released projectors expect (affects
  patch token count). Start with 16; compare.
- `download_data.py` GDC resolution maps WSI-LLaVA `slide_id` → GDC file UUID by `file_name` prefix;
  validate the join for TCGA-ACC, or use `--manifest` + the official gdc-client.
- The conch/cell scripts also expose `--all_gpus` (multi-GPU multiprocessing) — intentionally NOT used
  here (single GPU); they run single-process via `--device cuda:0`. Confirm that path works upstream.
- `uv.lock` not yet generated (needs network). Run `make lock` on a connected host.

## Useful commands
```bash
make help
make build && make download-weights && make download-data
make build-features SLIDE=<id>      # one slide end-to-end (offline)
make serve                          # http://<public-ip>:7860
make eval TASK=Morphology
```
