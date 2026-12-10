# Phase 4 ML environment

Windows x64, Ryzen 7 7840HS, 16 GB system RAM and GeForce RTX 4050 Laptop GPU. NVIDIA driver 617.42 advertises CUDA 13.4. The official Windows CPython 3.14 wheel bundles CUDA 12.8. PyTorch detected compute capability 8.9 and 6140 MiB of device memory with Python 3.14.10. CPU smoke verified deterministic repeated forward, backward, Adam update and checkpoint round-trip. GPU tests verify sparse-model forward agreement against CPU at rtol 1e-4 and atol 1e-6. Determinism is scoped to the same device, runtime and operation set. Performance and optimizer trajectories can differ across devices.

The Windows cp314 wheels were checked against the [official installation selector](https://pytorch.org/get-started/locally/) and official pip indices before installation. The following commands used the isolated local interpreter.

```powershell
py -3.14 -m venv .venv-ml
.venv-ml/Scripts/python -m pip index versions torch --index-url https://download.pytorch.org/whl/cpu
.venv-ml/Scripts/python -m pip index versions torch --index-url https://download.pytorch.org/whl/cu128
.venv-ml/Scripts/python -m pip install torch==2.11.0+cpu --index-url https://download.pytorch.org/whl/cpu
.venv-ml/Scripts/python -m pip install numpy pandas scipy matplotlib
# Run the CPU forward/backward/optimizer/serialization smoke test here.
.venv-ml/Scripts/python -m pip install torch==2.11.0+cu128 --index-url https://download.pytorch.org/whl/cu128
$env:PYTHONPATH='python'
$env:CUBLAS_WORKSPACE_CONFIG=':4096:8'
.venv-ml/Scripts/python -m unittest discover -s tests/python
```

Requirements in [environment.txt](../results/phase4/environment.txt) record the resolved package versions. The original environment stays available for earlier phases. The CUDA wheel supplies its own runtime. Models use native PyTorch without graph extensions. A concurrent import during replacement encountered a DLL error and succeeded after pip completed.
