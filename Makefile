# MLLM-HWSI inference app — offline build / online serve.
# Config-driven: every knob lives in config.yaml. Override at call time, e.g.:
#   make build-features SLIDE=TCGA-OR-A5J1-01Z-00-DX1
#   make eval TASK=Report

COMPOSE ?= docker compose
RUN      = $(COMPOSE) run --rm mllm-hwsi
SLIDE   ?=
TASK    ?=

.PHONY: help build lock download-weights download-data build-features serve eval stop clean help

help:           ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
	  awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

build:          ## Build the Docker image
	$(COMPOSE) build

lock:           ## Generate uv.lock + sync requirements.txt export (run on host with uv)
	uv lock
	uv pip compile pyproject.toml -o requirements.app.txt

download-weights: ## Download LLM+projectors (HF) and encoders (Google Drive)
	$(RUN) python scripts/download_weights.py --what all

download-data:  ## Fetch WSI-LLaVA json + TCGA-ACC subsample (see config dataset.n_slides)
	$(RUN) python scripts/download_data.py

build-features: ## Offline phase: WSI -> cached tokens (SLIDE=<id> one slide; FORCE=1 rebuild)
	$(RUN) python scripts/build_features.py $(if $(SLIDE),--slide $(SLIDE),) $(if $(FORCE),--force,)

serve:          ## Online phase: launch Gradio on 0.0.0.0:7860 (host public IP)
	$(COMPOSE) up mllm-hwsi

eval:           ## Per-task eval with bootstrap CIs (TASK=Morphology|Report|Classification)
	$(RUN) python scripts/eval.py $(if $(TASK),--task $(TASK),)

classify:       ## Zero-shot classification by class-name likelihood scoring (Phase 4)
	$(RUN) python scripts/eval_classification.py

diagnose:       ## Probe grounding: slide geometry + feature shapes + organ-naming (SLIDES="id1 id2")
	$(RUN) python scripts/diagnose.py $(SLIDES)

stop:           ## Stop and remove containers
	$(COMPOSE) down

clean:          ## Remove intermediate region h5 cache (keeps final token cache)
	rm -rf features/_regions
