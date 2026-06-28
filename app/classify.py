"""Zero-shot classification by class-name likelihood scoring (Phase 4).

Score each candidate class label by the model's likelihood of producing it, given the slide's
multi-scale visual tokens + the question, and pick the argmax. To avoid favouring fluent/verbose
candidates, every candidate is placed in an IDENTICAL carrier ("...assistant: <lead> <label>")
and we score ONLY the label tokens (mean log-prob), conditioned on the identical prefix. This
removes the length/filler bias that makes long templated phrases win regardless of the image.
"""
from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn.functional as F

# Carrier sentence the model continues; only the label after this lead is scored.
DEFAULT_LEAD = "The histological classification is"


@torch.no_grad()
def _text_prefix(model, question: str, lead: str):
    """inputs_embeds for [chat(question) + lead] with NO visual tokens (the calibration prior)."""
    llm_dtype = next(model.llm.parameters()).dtype
    dev = model.device
    ids = model.tokenizer(model.format_chat(question) + lead, return_tensors="pt",
                          truncation=True).input_ids.to(dev)
    return model.embed_tokens(ids).to(dtype=llm_dtype)


@torch.no_grad()
def _visual_prefix(model, wsi, region, patch, cell, text_prefix):
    """Prepend the slide's multi-scale visual tokens to a text prefix."""
    llm_dtype = next(model.llm.parameters()).dtype
    enc_dtype = next(model.vl_projector.parameters()).dtype
    dev = model.device
    slide_tokens = model.vl_projector(
        wsi=wsi.to(dev, dtype=enc_dtype), region=region.to(dev, dtype=enc_dtype),
        patch=patch.to(dev, dtype=enc_dtype), cell=cell.to(dev, dtype=enc_dtype),
    ).to(dtype=llm_dtype)
    return torch.cat([slide_tokens, text_prefix], dim=1)


@torch.no_grad()
def _label_logprob(model, prefix, ans_ids) -> float:
    """Mean log-prob of the label tokens (ans_ids) continuing `prefix`."""
    dev = model.device
    llm_dtype = next(model.llm.parameters()).dtype
    a = ans_ids.shape[1]
    ans_embeds = model.embed_tokens(ans_ids).to(dtype=llm_dtype)
    full = torch.cat([prefix, ans_embeds], dim=1)
    attn = torch.ones(full.shape[:2], dtype=torch.long, device=dev)
    logits = model.llm(inputs_embeds=full, attention_mask=attn).logits
    pred = logits[0, prefix.shape[1] - 1: prefix.shape[1] - 1 + a, :]
    logprobs = F.log_softmax(pred.float(), dim=-1)
    return (logprobs[torch.arange(a, device=dev), ans_ids[0]].sum() / a).item()


@torch.no_grad()
def score_candidates(model, wsi, region, patch, cell, question: str,
                     candidates: List[str], lead: str = DEFAULT_LEAD,
                     calibrate: bool = True) -> List[float]:
    """PMI-calibrated label scores: log p(label|image,q) - log p(label|q).

    The image-independent language/subword prior cancels, leaving the visual contribution.
    Set calibrate=False for the raw (prior-dominated) score.
    """
    dev = model.device
    text_prefix = _text_prefix(model, question, lead)
    visual_prefix = _visual_prefix(model, wsi, region, patch, cell, text_prefix)

    scores: List[float] = []
    for cand in candidates:
        ans_ids = model.tokenizer(" " + cand.strip(), return_tensors="pt",
                                  add_special_tokens=False).input_ids.to(dev)
        if ans_ids.shape[1] == 0:
            scores.append(float("-inf"))
            continue
        full = _label_logprob(model, visual_prefix, ans_ids)
        prior = _label_logprob(model, text_prefix, ans_ids) if calibrate else 0.0
        scores.append(full - prior)
    return scores


def predict(model, wsi, region, patch, cell, question: str, candidates: List[str],
            lead: str = DEFAULT_LEAD, calibrate: bool = True) -> Tuple[str, List[float]]:
    """Argmax over PMI-calibrated scores: returns (predicted_label, per-candidate scores)."""
    scores = score_candidates(model, wsi, region, patch, cell, question, candidates, lead, calibrate)
    best = max(range(len(candidates)), key=lambda i: scores[i])
    return candidates[best], scores
