#!/usr/bin/env python3
"""Phase 4 — zero-shot classification by class-name likelihood scoring.

Builds the candidate label set from the Classification records' reference answers, then for
each slide with cached features scores every candidate (app.classify) and picks the argmax.
Reports accuracy + macro/micro F1 with a bootstrap CI on accuracy — the standard closed-set
zero-shot protocol, which (unlike free-text + exact-match) isn't fooled by templated phrasing.

Usage:
    python scripts/eval_classification.py
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "upstream"))

import torch  # noqa: E402

from app.config import REPO_ROOT, get_settings  # noqa: E402
from app.classify import predict  # noqa: E402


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


def norm(label: str) -> str:
    return " ".join(str(label).lower().split()).strip(" .")


# Narrative lead-ins that pollute free-text "labels" — strip to the bare diagnosis so the same
# disease doesn't appear as several variants and verbose phrases can't dominate scoring.
import re  # noqa: E402

_LEAD_INS = re.compile(
    r"^(the (histological )?classification([, ].*?)? (is|corresponds to)|"
    r"the observed features classify the tumou?r as|"
    r"the molecular subtype is|the diagnosis is|"
    r"classified as|consistent with|indicative of|suggestive of|compatible with|"
    r"the tumou?r is|this (slide|tumou?r|is)|slide is)\s+",
    re.IGNORECASE,
)


def canonical_label(text: str) -> str:
    """Reduce a free-text classification answer to a bare canonical diagnosis."""
    s = norm(text)
    prev = None
    while prev != s:                       # strip stacked lead-ins / leading articles
        prev = s
        s = _LEAD_INS.sub("", s)
        s = re.sub(r"^(an?|the)\s+", "", s)
    return s.strip(" .,")


def available_slides(s) -> List[str]:
    d = s.feature_base / "wsi"
    return sorted({p.stem for p in d.glob("*.pt")}) if d.exists() else []


def load_classification_records(s, slides: List[str]) -> List[dict]:
    """Classification records whose question_id contains a cached slide_id."""
    from main_test import extract_classification_label  # reuse upstream label extractor
    slides_by_len = sorted(slides, key=len, reverse=True)
    rows = []
    for line in s.abspath(s.dataset.gt_json).read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if str(r.get("metadata", "")).lower() != "classification":
            continue
        qid = str(r.get("question_id", ""))
        sid = next((x for x in slides_by_len if x in qid), None)
        if not sid or not str(r.get("T-answer", "")).strip():
            continue
        r["_slide_id"] = sid
        r["_ref_label"] = canonical_label(extract_classification_label(r["T-answer"]))
        rows.append(r)
    return rows


def bootstrap_ci(vals: List[float], n: int = 2000, seed: int = 42):
    rng = random.Random(seed)
    m = len(vals)
    means = sorted(sum(vals[rng.randrange(m)] for _ in range(m)) / m for _ in range(n))
    return sum(vals) / m, means[int(0.025 * n)], means[int(0.975 * n)]


def main() -> None:
    s = get_settings()
    slides = available_slides(s)
    if not slides:
        raise SystemExit("[classify] no cached slides; run build-features first.")
    records = load_classification_records(s, slides)
    if not records:
        raise SystemExit("[classify] no Classification records map to cached slides.")

    # Candidate label universe = the distinct reference labels in this split.
    candidates = sorted({r["_ref_label"] for r in records})
    print(f"[classify] {len(records)} records, {len(candidates)} candidate classes:")
    for c in candidates:
        print(f"   - {c}")

    from data_utils import load_slide_feature_quadruplet
    base = s.feature_base
    model = load_model(s)

    outputs, y_true, y_pred, correct = [], [], [], []
    for r in records:
        sid = r["_slide_id"]
        wsi, region, patch, cell = load_slide_feature_quadruplet(
            slide_id=sid, wsi_feat_dir=str(base / "wsi"),
            region_feat_dir=str(base / "region_4k"),
            patch_feat_dir=str(base / "patches_filtered"),
            cell_feat_dir=str(base / "cells"),
            cell_pt_filename="encoded_cell_features.pt",
        )
        pred_label, scores = predict(model, wsi, region, patch, cell, r["question"], candidates)
        hit = float(norm(pred_label) == r["_ref_label"])
        y_true.append(r["_ref_label"]); y_pred.append(norm(pred_label)); correct.append(hit)
        outputs.append({"slide_id": sid, "question": r["question"],
                        "ref_label": r["_ref_label"], "pred_label": norm(pred_label),
                        "correct": hit,
                        "scores": dict(sorted(zip(candidates, [round(x, 3) for x in scores])))})
        print(f"  [{'OK ' if hit else 'XX '}] ref={r['_ref_label']!r}  pred={norm(pred_label)!r}")

    from sklearn.metrics import accuracy_score, f1_score
    acc = accuracy_score(y_true, y_pred)
    macro = f1_score(y_true, y_pred, average="macro", labels=candidates, zero_division=0)
    micro = f1_score(y_true, y_pred, average="micro", labels=candidates, zero_division=0)
    mean, lo, hi = bootstrap_ci(correct)

    out_dir = REPO_ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / f"{s.dataset.name}_classification_scored.json"
    out_path.write_text(json.dumps(
        {"accuracy": acc, "f1_macro": macro, "f1_micro": micro, "n": len(records),
         "candidates": candidates, "records": outputs}, indent=2))

    print("\n" + "=" * 70)
    print(f"[classify] zero-shot class-name scoring  (n={len(records)})")
    print(f"  accuracy = {acc:.4f}   95% CI [{lo:.4f}, {hi:.4f}]")
    print(f"  F1 macro = {macro:.4f}    F1 micro = {micro:.4f}")
    print(f"  saved -> {out_path}")


if __name__ == "__main__":
    main()
