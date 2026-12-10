# Environment audit

Observed on 2026-12-10 in C:/Research/TrackGraph.

| Component | Observed |
|---|---|
| OS | Windows 11 Home 26H2, build 26300.10248 |
| CPU | AMD Ryzen 7 7840HS with Radeon 780M Graphics, 8 cores / 16 threads |
| RAM | 16 GiB installed, 15,927,668 KiB visible |
| Storage | 77,227,204,608 bytes available on C: before acquisition |
| GPU | NVIDIA GeForce RTX 4050 Laptop GPU, 6141 MiB, driver 617.42 |
| CUDA | Driver advertises CUDA UMD 13.4. nvcc was absent from PATH and no CUDA compilation was attempted. |
| WSL | Ubuntu, WSL 2, stopped |
| Git | 2.56.0.windows.4 |
| GitHub CLI | 2.106.1 |
| Compiler | MSVC 19.51.36260.0, x64 |
| SDK / MSBuild | Windows SDK 10.0.28000.0 and MSBuild 18.11.1-1.26513.3+940033be3 |
| Build tools | CMake 4.3.1-msvc1 and Ninja 1.13.2, bundled in Visual Studio Community 18 |
| Python | CPython 3.14.10, pip 26.2.2 |
| Scientific Python | NumPy 2.5.5, pandas 3.1.2, SciPy 1.18.1, Matplotlib 3.11.2 |

The Python launcher is available as py.exe. The default shell initially lacked python, cmake, ninja and cl on PATH. The VS generator discovered the compiler and SDK. CUDA and WSL were excluded from execution.

Executed installation commands:

```powershell
py -3 -m venv .venv
.venv\Scripts\python.exe -m pip install --only-binary=:all: numpy pandas scipy matplotlib
.venv\Scripts\python.exe -m pip freeze
```

The full resolved environment is in requirements.txt. No global settings were changed.
