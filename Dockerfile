# syntax=docker/dockerfile:1
# CUDA 13.x runtime to match the upstream torch cu130 pins. Adjust the tag if your driver
# only supports an older CUDA (then also repin torch in upstream/requirements.txt).
FROM nvidia/cuda:13.0.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/workspace/model_cache/hf

# System libs: python 3.10, OpenSlide (WSI IO), libvips, OpenCV/GL runtime deps.
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.10 python3.10-dev python3-pip \
        openslide-tools libopenslide0 libvips42 \
        libgl1 libglib2.0-0 git curl ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3.10 /usr/bin/python

# uv for fast, reproducible installs.
RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:${PATH}"

WORKDIR /workspace

# Install the heavy upstream ML/WSI stack first (best Docker-layer cache), then app deps.
# We drop a few packages from the upstream pip-freeze that are NOT imported by the inference
# path and that contradict the pinned numpy 2 / pydantic 2 ecosystem:
#   - pathopatch         -> pins pydantic<2 (only used by cellvit/inference/inference_memory.py)
#   - wsidicom/wsidicomizer/opentile/dicomweb-client -> DICOM slide backends; pin numpy<2.
#     Slides are read via openslide (the only WSI backend actually imported).
# The uv cache mount persists git clones + downloaded wheels across rebuilds, so retries are fast.
COPY upstream/requirements.txt /workspace/upstream/requirements.txt
RUN --mount=type=cache,target=/root/.cache/uv \
    grep -ivE '^(pathopatch|wsidicom|wsidicomizer|opentile|dicomweb-client)([=<>!~ ].*)?$' \
        /workspace/upstream/requirements.txt > /tmp/req.txt && \
    uv pip install --system -r /tmp/req.txt

COPY pyproject.toml /workspace/pyproject.toml
COPY app /workspace/app
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --system --no-deps -e .

# upstream code is COPYed for image self-containment; app/ & scripts/ are bind-mounted at
# runtime (see docker-compose.yml) so edits don't require a rebuild.
COPY upstream /workspace/upstream

EXPOSE 7860
CMD ["python", "-m", "app.serve_app"]
