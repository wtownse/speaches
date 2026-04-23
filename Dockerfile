# =============================================================================
# Speaches on AMD ROCm
# =============================================================================
# Supports AMD GPUs via ROCm backend.
#
# Supported GPUs:
# - AMD Radeon RX 8000/7000 series (gfx1151, gfx1100, etc.)
# - AMD Instinct MI200/MI300 series
# =============================================================================

FROM rocm/pytorch:latest

LABEL org.opencontainers.image.source="https://github.com/speaches-ai/speaches"
LABEL org.opencontainers.image.licenses="MIT"

# =============================================================================
# System Dependencies
# =============================================================================

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    curl \
    git \
    wget \
    pkg-config \
    libglvnd0 \
    libgl1 \
    libglx0 \
    libegl1 \
    libgles2 \
    libglvnd-dev \
    libgl1-mesa-dev \
    libegl1-mesa-dev \
    libgles2-mesa-dev \
    libxi6 \
    bash \
    libxkbcommon-x11-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libxrender1 \
    mesa-utils-extra \
    ffmpeg \
    libavcodec-dev \
    libavdevice-dev \
    libavfilter-dev \
    libavformat-dev \
    libavutil-dev \
    libswresample-dev \
    libswscale-dev \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# =============================================================================
# Environment Variables
# =============================================================================

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# ROCm/HIP environment variables (replaces CUDA)
ENV HIP_VISIBLE_DEVICES=0
ENV HSA_OVERRIDE_GFX_VERSION=11.5.1
ENV LD_LIBRARY_PATH=/opt/rocm/lib:/usr/lib64:$LD_LIBRARY_PATH

# Path configuration - use the Python from base image
ENV PATH="/opt/conda/bin:${PATH}"

# =============================================================================
# Speaches Installation
# =============================================================================

WORKDIR /workspace

COPY --from=ghcr.io/astral-sh/uv:0.10 /uv /bin/uv

# Copy project files
COPY . .

# Install av separately (must be done before uv sync since it's a dependency of faster-whisper)
RUN pip install "av==13.1.0" --no-cache-dir || true

# Generate lock file first without av in dependencies (remove av from pyproject.toml temporarily)
# Then install with frozen lock
COPY pyproject.toml pyproject.toml.orig
RUN python3 -c 'import re; f=open("pyproject.toml").read(); open("pyproject.toml","w").write(re.sub(r"    # PyAV.*\n    \"av==13\.1\.0\",\n?", "", f))' && \
    uv lock

# Install dependencies using uv with the generated lock file (av 13.1.0 should be in it)
RUN uv sync --locked

# Create cache directory (running as root, permissions will be 0755)
RUN mkdir -p /root/.cache/huggingface/hub
ENV HF_HUB_CACHE=/root/.cache/huggingface/hub

# =============================================================================
# Final Setup
# =============================================================================

USER root
WORKDIR /workspace

ENV UVICORN_HOST=0.0.0.0
ENV UVICORN_PORT=8000
ENV PATH="/workspace/.venv/bin:${PATH}"

# ROCm-specific environment variables for gfx1151 compatibility
ENV TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
ENV HIP_VISIBLE_DEVICES=0
ENV PYTHONFAULTHANDLER=1
ENV HSA_ENABLE_SDMA=0
ENV MIOPEN_FIND_MODE=3
ENV MIOPEN_USER_DB_PATH=/tmp/miopen_cache
ENV MIOPEN_CUSTOM_CACHE_DIR=/tmp/miopen_cache
ENV MIOPEN_DEBUG_GCN_ASM_KERNELS=0
ENV MIOPEN_DEBUG_FORCE_IMMED_MODE_FALLBACK=1
ENV MIOPEN_DEBUG_CONV_DIRECT=0
ENV PYTORCH_HIP_ALLOC_CONF=backend:native,expandable_segments:True,garbage_collection_threshold:0.9,max_split_size_mb:512

# https://huggingface.co/docs/huggingface_hub/en/package_reference/environment_variables#donottrack
ENV DO_NOT_TRACK=1
ENV GRADIO_ANALYTICS_ENABLED="False"
ENV DISABLE_TELEMETRY=1
ENV HF_HUB_DISABLE_TELEMETRY=1
ENV PYANNOTE_METRICS_ENABLED=0

# Default model to preload on startup (Kokoro TTS - small, fast, good quality)
ENV PRELOAD_MODELS='["speaches-ai/Kokoro-82M-v1.0-ONNX"]'
ENV CHAT_COMPLETION_BASE_URL="http://host.docker.internal:1234/v1"

CMD ["uvicorn", "--factory", "speaches.main:create_app"]
