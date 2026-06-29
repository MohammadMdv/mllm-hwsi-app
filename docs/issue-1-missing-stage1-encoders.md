# Draft GitHub issue for BasitAlawode/HWSI-MLLM

**Title:** Zero-shot WSI classification (Table 14 / §11.1): are the Stage-I aligned vision + text encoders released?

---

Hi, and thank you for releasing the code and the `Bastech/MLLM-HWSI` weights — generative
inference (Morphology / Report / Caption via `main_test.py`) works well for us.

I'm trying to reproduce the **zero-shot WSI classification** results (e.g. PANDA, EBRAINS in
Table 14). Paper §11.1 states these use *"the vision and text encoders obtained from Stage I
(hierarchical cross-modal alignment)"*, with ℓ2-normalized cosine similarity between
hierarchical WSI features and class-prompt text embeddings.

However, I can't locate the components needed for that protocol:

1. The README's **Stage 1** section defers encoder pretraining to the generic HIPT / CONCH /
   CellViT repos, and the repo has no Stage-1 training script — so the **fine-tuned** Stage-I
   encoders (ViT_cell-cell, F_CONCH, ViT_r, ViT_WSI, trained with the hierarchical contrastive
   loss) don't seem to be reproducible from the released code alone.
2. The **text encoder** used to embed class prompts (referred to as the CONCH text encoder in
   §...) doesn't appear to be in the release.
3. The HF repo `Bastech/MLLM-HWSI` contains only `model.safetensors` (the LoRA-merged LLM) and
   `vl_projector.pt` (the Stage-2 projector, which `main_train_LLM_stage3.py` freezes), i.e. the
   **generative** stack. Using these projector features vs. the LLM's `embed_tokens` for
   image→text retrieval gives chance-level top-1 on a 25-slide TCGA check, which matches the
   expectation that this is the wrong (generative) embedding space.

Could you clarify / share:

- The **Stage-I fine-tuned vision encoders** and the **text encoder** checkpoints used for the
  zero-shot classification and WSI-retrieval results, **and**
- The **zero-shot evaluation script** (feature extraction → ℓ2-normalize → cosine vs class
  prompts), including the dataset-specific prompt templates used for PANDA / EBRAINS / BRACS / etc.

If these aren't intended for public release, a note in the README about which results are
reproducible from the released artifacts would be very helpful. Thanks again!
