# =============================================================================
# Makefile for Speaches on AMD ROCm (gfx1151)
# =============================================================================
# Usage:
#   make build-rocm           Build Docker image for ROCm
#   make run-rocm             Run ROCm container with GPU access
#   make stop                 Stop running container
#   make logs                 Follow container logs
#   make shell                Shell into running container
# =============================================================================

IMAGE_NAME ?= speaches-rocm
CUR_VERSION ?= latest
CONTAINER_NAME ?= speaches-rocm
HOST_PORT ?= 8005
# Get the numeric GID for the 'video' group on the host (Docker needs GID, not name)
VIDEO_GID := $(shell getent group video 2>/dev/null | cut -d: -f3)

# ---- gfx1151 environment variables (shared by all run targets) ----
GFX1151_ENV = \
	-e TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 \
	-e HIP_VISIBLE_DEVICES=0 \
	-e PYTHONFAULTHANDLER=1 \
	-e HSA_ENABLE_SDMA=0 \
	-e MIOPEN_FIND_MODE=3 \
	-e MIOPEN_USER_DB_PATH=/tmp/miopen_cache \
	-e MIOPEN_CUSTOM_CACHE_DIR=/tmp/miopen_cache \
	-e MIOPEN_DEBUG_GCN_ASM_KERNELS=0 \
	-e MIOPEN_DEBUG_FORCE_IMMED_MODE_FALLBACK=1 \
	-e MIOPEN_DEBUG_CONV_DIRECT=0 \
	-e PYTORCH_HIP_ALLOC_CONF=backend:native,expandable_segments:True,garbage_collection_threshold:0.9,max_split_size_mb:512

# Chat completion API URL (default points to host.docker.internal:1234 which is LM Studio on host)
CHAT_COMPLETION_URL ?= http://192.168.2.117:1234/v1

# ---- Docker device flags (shared by all run targets) ----
DEVICE_FLAGS = \
	--device=/dev/kfd \
	--device=/dev/dri \
	--group-add video \
	$(if $(VIDEO_GID),--group-add $(VIDEO_GID)) \
	--ipc=host \
	--shm-size=8g \
	--security-opt seccomp=unconfined

# =============================================================================
# Build Targets
# =============================================================================

build-rocm:
	docker build --tag $(IMAGE_NAME):$(CUR_VERSION) -f Dockerfile .

rebuild-rocm:
	docker build --no-cache --tag $(IMAGE_NAME):$(CUR_VERSION) -f Dockerfile .

build: build-rocm

# =============================================================================
# Run Targets
# =============================================================================

run-rocm:
	@docker rm -f $(CONTAINER_NAME) 2>/dev/null || true
	docker run -d \
		--name $(CONTAINER_NAME) \
		--restart unless-stopped \
		-p $(HOST_PORT):8000 \
		$(DEVICE_FLAGS) \
		-e CHAT_COMPLETION_BASE_URL=$(CHAT_COMPLETION_URL) \
		$(GFX1151_ENV) \
		-v hf-hub-cache:/root/.cache/huggingface/hub \
		$(IMAGE_NAME):$(CUR_VERSION)

run: run-rocm

# =============================================================================
# Utility Targets
# =============================================================================

logs:
	docker logs -f $(CONTAINER_NAME)

stop:
	docker stop $(CONTAINER_NAME)

shell:
	docker exec -it $(CONTAINER_NAME) bash

clean:
	docker rm -f $(CONTAINER_NAME) 2>/dev/null || true
	docker image rm $(IMAGE_NAME):$(CUR_VERSION) || true
