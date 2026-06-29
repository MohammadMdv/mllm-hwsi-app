# Findings — reproducibility study of MLLM-HWSI (CVPR 2026)

This repo began as an inference app for [MLLM-HWSI](https://github.com/BasitAlawode/HWSI-MLLM)
(`Bastech/MLLM-HWSI`). While validating it, we found that **the publicly released checkpoint cannot
reproduce the paper's image-conditional results.** There are two independent problems, neither of
which is a bug in this app. All claims below are backed by the scripts in `scripts/diagnostics/`.

## TL;DR

1. **Zero-shot WSI classification is not reproducible from the public release.** Paper §11.1 states
   zero-shot classification uses *"the vision and text encoders obtained from Stage I (hierarchical
   cross-modal alignment)"* — but Stage-I training is not in the repo (the README defers it to the
   generic HIPT/CONCH/CellViT repos), and the HF release ships only the LLM + projector. The
   fine-tuned Stage-I encoders and the text encoder needed for that protocol are **not released**.

2. **The released VL projector is "dead" — its output does not depend on its input.** It maps every
   slide (and even random noise) to the *same* 64 tokens, so the LLM receives an identical visual
   prefix for every slide. The released model therefore cannot ground on the image at all — which
   affects **every** image-conditional task, not just zero-shot.

## Evidence

### A. The projector ignores its input  (`scripts/diagnostics/`)

| Check | Script | Result |
|---|---|---|
| Projector loads correctly | `check_projector_load.py` | 0 missing / 0 unexpected keys; **45/45** tensors equal the checkpoint (not a random-init fallback) |
| Output vs input | `feature_variance.py --random 8` | raw WSI features **diverse** (mean pairwise cos **0.53**), but projector tokens **identical** (cos **1.0000** pooled *and* full 64×D); across-slide std = **0.01%** of token magnitude |
| Random-noise control | `feature_variance.py --random 8` | real-output vs **random-noise**-output cosine = **1.0000** → input pathway provably dead |
| Behavioral (LLM) | `grounding_test.py` | `logP(label_i | features_j)` invariant to `j` (own −1.4559 vs other −1.4557); diagonal top-1 = **0.000** (chance 0.04) |
| Image→text retrieval | `probe_alignment.py` | top-1 at chance across all scales (cell/patch/region/wsi 0.04–0.08; chance 0.04) |

The forward path (`RegionPatchCellFusion` → `LearnedQueryResampler`) is correct and does route the
features into the module, so this is a property of the released **weights**: the resampler's
cross-attention contributes ~nothing and the output is its constant learned query bank.

### B. Zero-shot needs unreleased Stage-I components

- Paper §11.1 + §4: zero-shot classification/retrieval use the **Stage-I** fine-tuned encoders
  (`ViT_cell-cell, F_CONCH, ViT_r, ViT_WSI`) **and a text encoder**, aligned by the hierarchical
  contrastive loss.
- Upstream README "Stage 1" defers encoder pretraining to the generic HIPT/CONCH/CellViT repos; no
  Stage-1 code or checkpoints are provided.
- `Bastech/MLLM-HWSI` contains only `model.safetensors` (LLM) + `vl_projector.pt` (projector).
- ⇒ the components that produced the paper's zero-shot numbers are absent from the release.

## Reproducing

Self-contained, repo-only reproduction of the projector finding (drop into the HWSI-MLLM repo):

```bash
python scripts/diagnostics/repro_projector_dead.py \
  --wsi_feat_dir <feat>/wsi --region_feat_dir <feat>/region_4k \
  --patch_feat_dir <feat>/patches_filtered --cell_feat_dir <feat>/cells --random 8
```

Expected: clean load (0/0), raw-feature cos ≈ 0.53, projector-token cos = 1.0000, real-vs-random
cos = 1.0000. The other scripts in `scripts/diagnostics/` provide the load-integrity, grounding, and
retrieval corroboration.

## What this means

- **Not a fabrication claim.** We can only observe the released artifact, not the authors' internal
  evaluated model. This is a *reproducibility* failure of the public release.
- **What the release can run:** generative text via `generate_from_features` — but, given the dead
  projector, that output is driven by the LLM's prior, not the slide.
- **What would be needed to reproduce:** the Stage-I aligned vision + text encoders (for zero-shot)
  and a projector that actually depends on its input (for grounded generation). Both are absent.

## Upstream issues filed

See `docs/issue-1-missing-stage1-encoders.md` and `docs/issue-2-projector-dead.md` for the reports
opened against the upstream repository.
