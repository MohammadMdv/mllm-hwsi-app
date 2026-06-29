# Follow-up issue for BasitAlawode/HWSI-MLLM

**Title:** Released `vl_projector.pt` ignores its input (identical output for all slides and for random noise) — can't reproduce image-conditional results

---

## TL;DR

Using the released `Bastech/MLLM-HWSI` weights with the repo's own `MLLMHWSI.from_pretrained(...)`,
the VL projector produces the **same 64 output tokens for every input** — different slides and even
**random-noise** inputs all map to the **same** output (cosine `1.0000`). The projector loads
cleanly (0 missing / 0 unexpected keys, 45/45 tensors), and the forward path is correct, so this is
a property of the released **weights**. Consequently the released model is not image-grounded and we
cannot reproduce the paper's image-conditional results. A minimal, repo-only reproduction script and
full logs are below. **Could you confirm whether this is the checkpoint used for the reported
metrics, and if not, share the one that is?**

---

## Environment

- Weights: `Bastech/MLLM-HWSI` (HF), loaded via the repo's `mllm_hwsi.MLLMHWSI.from_pretrained`.
- Features: WSI/region/patch/cell features for 27 TCGA-ACC slides, extracted with the public
  CONCH/HIPT/CellViT encoders following the README's "Data Preparation" steps.
- `torch` 2.x, CUDA, single GPU (NVIDIA TITAN RTX 24 GB).

---

## Minimal reproduction (depends only on this repo)

Save as `repro_projector_dead.py` in the repo root:

```python
#!/usr/bin/env python3
"""Self-contained: the released MLLM-HWSI VL projector ignores its input.
Depends only on this repo (mllm_hwsi.py, data_utils.py) + the public Bastech/MLLM-HWSI weights."""
import argparse
from pathlib import Path
import torch
import torch.nn.functional as F
from mllm_hwsi import MLLMHWSI
from data_utils import load_slide_feature_quadruplet


def mean_pairwise_cos(X):
    Xn = F.normalize(X.float(), dim=-1)
    S = Xn @ Xn.t()
    n = S.shape[0]
    return float(S[~torch.eye(n, dtype=torch.bool)].mean())


def main():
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
    model, info = MLLMHWSI.from_pretrained(source=args.model_name, device=args.device,
                                           dtype=dtype, load_projector=True,
                                           return_loading_info=True)
    model.eval()
    pj = info["vl_projector"] or {}
    print(f"[load]   missing={len(pj.get('missing_keys', []))}  "
          f"unexpected={len(pj.get('unexpected_keys', []))}   (0/0 == clean load)")

    dev = model.device
    enc_dtype = next(model.vl_projector.parameters()).dtype

    def proj(wsi, region, patch, cell):
        st = model.vl_projector(wsi=wsi.to(dev, enc_dtype), region=region.to(dev, enc_dtype),
                                patch=patch.to(dev, enc_dtype), cell=cell.to(dev, enc_dtype))
        return st.squeeze(0).float().cpu()  # (64, D)

    sids = sorted(p.stem for p in Path(args.wsi_feat_dir).glob("*.pt"))
    assert len(sids) >= 3, "need >=3 cached slides"

    raw, flat = [], []
    shapes = scale = None
    with torch.no_grad():
        for sid in sids:
            q = load_slide_feature_quadruplet(sid, args.wsi_feat_dir, args.region_feat_dir,
                                              args.patch_feat_dir, args.cell_feat_dir,
                                              args.cell_pt_filename)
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
```

Run:

```bash
python repro_projector_dead.py \
  --wsi_feat_dir    <feat>/wsi \
  --region_feat_dir <feat>/region_4k \
  --patch_feat_dir  <feat>/patches_filtered \
  --cell_feat_dir   <feat>/cells \
  --cell_pt_filename encoded_cell_features.pt --random 8
```

Expected (and what we observe):

```
[load]   missing=0  unexpected=0   (0/0 == clean load)
[input ] 27 slides | raw WSI features mean pairwise cos = 0.5347   (diverse)
[output] projector 64xD tokens mean pairwise cos = 1.0000   (1.0 => identical across slides)
[random] real-output vs random-noise-output cosine = 1.0000   (1.0 => input ignored)
```

---

## Full logs from our runs

**1. Projector load integrity** — loads cleanly; every tensor equals the checkpoint (so it is the
trained weights, not a random-init fallback):

```
[check] source = .../model_cache/llm
[check] projector has 45 state-dict tensors
[check] MISSING keys (not found in ckpt, left at init): 0
[check] UNEXPECTED keys (in ckpt, not used by model): 0
[check] checkpoint tensors: 45 | shared+shape-match with model: 45
[check] shared keys whose model weights EQUAL the checkpoint: 45/45
[check] VERDICT: CLEAN LOAD — projector is the trained checkpoint.
[check] sample 'wsi_proj.proj.projector.0.weight': mean=0.99227 std=0.00601 shape=(192,)
```

**2. Projector output vs input** (`--random 8`) — diverse inputs, constant output, random == real:

```
[var] 27 slides, 8 random inputs
  RAW WSI features  : mean pairwise cos = 0.5347 (max 0.9357)   [diverse if < ~0.9]
  projector tokens  : mean pairwise cos = 1.0000 (pooled)  1.0000 (full 64xD)
  token scale       : mean |token| = 1595.709   across-slide std = 0.1217   (0.01% of magnitude)
  RANDOM-noise inputs: tokens mean pairwise cos = 0.9990
  REAL-output  vs  RANDOM-output  cosine        = 1.0000   [~1.0 => input ignored]
  VERDICT: PROJECTOR IS DEAD — identical output for diverse REAL and RANDOM inputs.
```

**3. Behavioral confirmation — label likelihood is invariant to the slide.** Scoring
`logP(gold_label_i | features_j)` over 25 slides, the diagonal (own features) is no better than
off-diagonal (other slides' features); diagonal-as-argmax accuracy is below chance:

```
[grounding]  n=25  chance top-1=0.040
  diagonal top-1 = 0.000   top-5 = 0.120
  mean logP own-features (diag)      = -1.4559
  mean logP other-features (off-diag)= -1.4557
  own-beats-average-other win rate   = 0.480  (chance 0.5)
  VERDICT: NOT grounded -> output is prior-dominated
```

**4. Image→text retrieval at chance** — a slide's features match its own report no better than a
random report, across all four scales:

```
[probe] 25 slides paired with their own Report text. chance top-1 = 0.040
   scale | top-1   top-5
    cell | 0.040   0.200
   patch | 0.040   0.240
  region | 0.080   0.280
     wsi | 0.080   0.320
     SUM | 0.040   0.280
  VERDICT: NOT ALIGNED
```

---

## Interpretation

- The projector is loaded correctly (log 1), and its forward path (`RegionPatchCellFusion` →
  `LearnedQueryResampler`) does route the features into the module — so this is not a loading or
  usage error on our side.
- Yet its output is independent of the input: identical for diverse real slides **and** for random
  noise (logs 2). The `LearnedQueryResampler`'s cross-attention is contributing ~nothing, so the
  output is effectively its constant learned query bank.
- Downstream, the LLM therefore receives the same visual prefix for every slide, which we confirm
  behaviorally: label likelihoods are slide-invariant (log 3) and image↔text retrieval is at chance
  (log 4).

We make **no claim** about your internal training — we can only observe the released artifact. But as
released, it cannot produce image-conditional outputs.

## Request

1. Is the released `vl_projector.pt` the checkpoint used to obtain the paper's image-conditional
   results (zero-shot classification, grounded VQA/report)? If so, could you help us see what we're
   doing differently from your evaluation?
2. If it is **not** that checkpoint, could you upload the projector — and, for the zero-shot
   classification/retrieval results, the **Stage-I aligned vision + text encoders** described in
   §11.1 — actually used for the reported metrics?
3. If we're loading/feeding the model incorrectly, a short note on the intended inference path would
   be very helpful.

Happy to share any additional logs or the other probe scripts. Thank you!
