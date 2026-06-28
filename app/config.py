"""Typed configuration for the MLLM-HWSI inference app.

`config.yaml` is the single source of truth; values can be overridden by environment
variables loaded from `.env` (notably HF_TOKEN and PROXY_URL). Load once via
`get_settings()` and pass the resulting object around.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Optional

import yaml
from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = REPO_ROOT / "config.yaml"


# --------------------------------------------------------------------------- #
# Schema (mirrors config.yaml)
# --------------------------------------------------------------------------- #
class DatasetCfg(BaseModel):
    name: str = "tcga-acc"
    n_slides: int = 25
    wsi_dir: str = "data/tcga-acc/wsi"
    gt_json: str = "data/tcga-acc/wsi_llava_test.json"


class ModelCfg(BaseModel):
    name: str = "Bastech/MLLM-HWSI"
    local_dir: str = "model_cache/llm"
    vl_projector_ckpt: str = "model_cache/llm/vl_projector.pt"
    llm_dim: int = 3584
    proj_hidden_dim: int = 1024
    dropout: float = 0.1
    num_slide_tokens: int = 64
    projector_type: str = "mlp"


class EncodersCfg(BaseModel):
    cellvit_ckpt: str
    hipt_256_ckpt: str
    hipt_4k_ckpt: str
    conch_ckpt: str
    conch_model_cfg: str = "conch_ViT-B-16"
    encoder_name: str = "conch_v15"
    gdrive_folders: Dict[str, str] = Field(default_factory=dict)


class BuildCfg(BaseModel):
    features_dir: str = "features"
    regions_dir: str = "features/_regions"
    magnification: int = 20
    region_size: int = 4096
    patch_size: int = 256
    top_k: int = 16
    fp16: bool = True
    skip_existing: bool = True


class GenerationCfg(BaseModel):
    max_new_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.9
    do_sample: bool = False
    num_beams: int = 3
    repetition_penalty: float = 1.15
    length_penalty: float = 1.0
    no_repeat_ngram_size: int = 3


class ServeCfg(BaseModel):
    host: str = "0.0.0.0"
    port: int = 7860
    share: bool = False
    generation: GenerationCfg = Field(default_factory=GenerationCfg)


class NetworkCfg(BaseModel):
    use_proxy: bool = False
    proxy_url: str = "http://localhost:10809"


class Settings(BaseModel):
    task: str = "Morphology"
    device: str = "cuda:0"
    dataset: DatasetCfg = Field(default_factory=DatasetCfg)
    model: ModelCfg = Field(default_factory=ModelCfg)
    encoders: EncodersCfg
    build: BuildCfg = Field(default_factory=BuildCfg)
    serve: ServeCfg = Field(default_factory=ServeCfg)
    network: NetworkCfg = Field(default_factory=NetworkCfg)

    # Secrets pulled from the environment, not config.yaml.
    hf_token: Optional[str] = None

    # ---- convenience ------------------------------------------------------ #
    @property
    def feature_base(self) -> Path:
        """Per-dataset feature cache root: features/<dataset.name>."""
        return (REPO_ROOT / self.build.features_dir / self.dataset.name).resolve()

    def abspath(self, rel: str) -> Path:
        p = Path(rel)
        return p if p.is_absolute() else (REPO_ROOT / p)


# --------------------------------------------------------------------------- #
# Loader
# --------------------------------------------------------------------------- #
def _load_dotenv(path: Path) -> None:
    """Minimal .env loader (no external dependency)."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        os.environ.setdefault(key.strip(), val.strip())


def get_settings(config_path: Optional[Path] = None) -> Settings:
    _load_dotenv(REPO_ROOT / ".env")
    path = Path(config_path) if config_path else DEFAULT_CONFIG
    raw = yaml.safe_load(path.read_text()) or {}

    settings = Settings(**raw)

    # Environment overrides for secrets / proxy.
    settings.hf_token = os.environ.get("HF_TOKEN") or None
    if os.environ.get("PROXY_URL"):
        settings.network.proxy_url = os.environ["PROXY_URL"]
    return settings


if __name__ == "__main__":  # quick sanity check: `python -m app.config`
    s = get_settings()
    print(f"task={s.task} device={s.device} dataset={s.dataset.name} "
          f"feature_base={s.feature_base} proxy={s.network.proxy_url}")
