# ROCm Migration Analysis

## Current State

The codebase uses **NVIDIA CUDA** through:
- PyTorch (for diarization and speaker embedding)
- ONNX Runtime GPU (`onnxruntime-gpu`)
- faster-whisper with CTranslate2
- NVIDIA Docker base images

## Required Changes for ROCm

### 1. Code Modifications (~3-5 files)

| File | Change |
|------|--------|
| `src/speaches/config.py` | Make provider priority dynamic (detect available providers) |
| `src/speaches/executors/pyannote_diarization.py` | Replace `torch.cuda.is_available()` with ROCm-aware device detection |
| `src/speaches/executors/wespeaker_speaker_embedding.py` | Same as above |

### 2. Dependencies (`pyproject.toml`)

- Replace `onnxruntime-gpu` with `onnxruntime-rocm` or keep dynamic provider detection
- Ensure PyTorch version supports ROCm

### 3. Dockerfile

- Change base image from `nvidia/cuda:*` to `rocm/*`
- Update library path references from NVIDIA paths to ROCm paths

### 4. Documentation

- Add ROCm installation guide

## Key Findings

**Good news**: The codebase is somewhat already device-aware:
- ONNX Runtime uses `get_available_providers()` which will auto-detect ROCm
- PyTorch's CUDA API works the same for ROCm (via HIP)
- Configuration already has `"cuda"` as a device option

**Main issues**:
1. Hardcoded `"CUDAExecutionProvider"` in config
2. Explicit `torch.cuda.is_available()` checks that should be more generic
3. Docker and dependencies tied to NVIDIA

## Recommendation

The easiest path is to:
1. Use PyTorch with ROCm (it uses the same CUDA-like API)
2. Switch ONNX Runtime to ROCm build (`onnxruntime-rocm`)
3. Update Docker base image to ROCm
4. Keep `"cuda"` as the device name since ROCm maintains PyTorch compatibility

## Files to Modify for ROCm Container Build

### High Priority (Docker/Dependencies)
1. `pyproject.toml` - Add ROCm-compatible dependencies with uv overrides
2. `Dockerfile` - Change base image and library paths

### Medium Priority (Code Changes)
3. `src/speaches/config.py` - Dynamic provider detection
4. `src/speaches/executors/pyannote_diarization.py` - Generic device detection
5. `src/speaches/executors/wespeaker_speaker_embedding.py` - Generic device detection
