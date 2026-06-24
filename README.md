# FlashAttention-2 prebuilt wheel for NVIDIA Blackwell (sm_120)

Prebuilt `flash-attn` wheel for **consumer/workstation Blackwell GPUs** — compute capability
**12.0 (sm_120)**: **RTX PRO 6000 Blackwell**, **RTX 5090**, RTX 5080/5070.

The official `pip install flash-attn` wheel does **not** run on these cards (you get
`undefined symbol: _ZN3c104cuda9SetDeviceEab` or `no kernel image is available for execution on
the device`). This wheel is built from source for sm_120 and **verified to execute on an
RTX PRO 6000 Blackwell**.

## ✅ Verified

```
GPU: NVIDIA RTX PRO 6000 Blackwell Server Edition (compute 12.0)
flash_attn 2.8.3.post1 | torch 2.11.0+cu128
flash_attn_func, bf16:
  S=1024  H=16 D=64  : 50 iters  2 ms
  S=2048  H=16 D=128 : 50 iters 11 ms
  S=4096  H=32 D=128 : 50 iters 80 ms
```

## ⚠️ Compatibility matrix — MUST match exactly

This wheel is ABI-locked. It will only import if your environment matches:

| Component | Required |
|---|---|
| flash-attn | 2.8.3.post1 |
| **PyTorch** | **2.11.0+cu128** (must provide `c10::cuda::SetDevice(signed char, bool)`) |
| CUDA | 12.8 |
| Python | **3.11** (cp311) |
| GPU arch | **sm_120** (compute 12.0) only |
| OS | Linux x86_64 |
| C++ ABI | `_GLIBCXX_USE_CXX11_ABI=1` |

A different torch/python will fail with an `undefined symbol` ImportError. If yours differs,
build from source (see below).

## Install

```bash
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install https://github.com/Brahmatej/flash-attn-blackwell-sm120/releases/download/v2.8.3.post1-sm120/flash_attn-2.8.3.post1-cp311-cp311-linux_x86_64.whl
```

Verify:
```python
import torch
from flash_attn import flash_attn_func
q = torch.randn(2, 2048, 16, 128, device="cuda", dtype=torch.bfloat16)
print(flash_attn_func(q, q, q).shape)   # torch.Size([2, 2048, 16, 128])
```

## No FA2? Use sdpa
`torch.nn.functional.scaled_dot_product_attention` runs natively on sm_120 with torch ≥2.7/cu128 —
a fine fallback for inference/embedding workloads (`attn_implementation="sdpa"`).

## Build from source (if your stack differs)
```bash
git clone --recursive https://github.com/Dao-AILab/flash-attention
cd flash-attention
FLASH_ATTENTION_FORCE_BUILD=TRUE \
FLASH_ATTN_CUDA_ARCHS=120 \
MAX_JOBS=16 NVCC_THREADS=4 \
pip wheel . --no-build-isolation --no-deps -w ./wheelhouse
```
Notes from building this wheel:
- flash-attn uses `FLASH_ATTN_CUDA_ARCHS`, **not** `TORCH_CUDA_ARCH_LIST`.
- Use `pip wheel` (ninja, parallel), not `python setup.py build` (serial).
- `FLASH_ATTENTION_FORCE_BUILD=TRUE` avoids a 404 when no prebuilt matches your torch.
- The `hdim256` **backward** kernels need ~8–16 GB RAM each — keep `MAX_JOBS ≈ (container memory limit GB) / 16` or the OOM killer kills the build. Check `/sys/fs/cgroup/memory.max`, not `free` (which shows host RAM).

---
Built on an RTX PRO 6000 Blackwell (RunPod). Not affiliated with Dao-AILab; this just repackages
their source for sm_120. License follows upstream flash-attention (BSD-3-Clause).
