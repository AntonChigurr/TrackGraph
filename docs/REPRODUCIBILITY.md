# Reproducibility

## Release verification and data boundaries

The final release starts from verified local and remote Phase 9 commit `ed955e81a5cab99a17481191ebf4139a58e921d7`. The release audit ran six CTest cases in each of Debug and Release, 47 Python tests with PyTorch, and the base environment suite with 29 passes and 18 optional-ML skips. Figure and result verification read existing published artifacts. The release replay ran only the already exposed event event000001012, without opening truth or performing model selection. Both the native FASTrack output and the H2-L5 assignment matched recorded digests.

Ten manifests under [results](../results) record the phase protocols and checksums. The audit matched 59 result-file entries, 20 tracked input entries and all three pinned FASTrack asset digests. All 80 published figures parsed as SVG or passed PNG verification. Seventy-two matched the historical figure digests byte for byte. For the eight early gallery SVGs, the original local files matched the manifests and a source-to-gallery Git diff ignoring end-of-line whitespace found no differences. Historical manifests also contain local-only input, binary and assignment digests, whose files are intentionally omitted from the release. Build outputs can vary by toolchain and machine.

The two unused development events and the original validation and locked groups remain closed. Published comparisons can be inspected without a data download. The historical commands below document what was executed and may regenerate tracked results or local fitted artifacts. Use a separate checkout to replay historical phases and respect the frozen event scopes. The final release audit did not retrain or retune.

## Dependencies and platform

The supported configuration is Windows x64, Visual Studio 2026 with MSVC C++20, CMake and CTest from the desktop C++ toolchain, and CPython 3.14. Install NumPy, pandas, SciPy, Matplotlib, Pillow and transitive dependencies from [requirements.txt](../requirements.txt). The core build uses the C++ standard library. The [ML environment record](PHASE4_ML_ENVIRONMENT.md) gives the optional PyTorch 2.11.0 environment, CPU and CUDA wheel variants, deterministic CUDA setting and GPU specifications. Historical FASTrack timing requires WSL Ubuntu x86-64, Python 3, GNU time, timeout, and the glibc, libstdc++ and OpenMP runtime. The measured system had 16 GB RAM. These are the tested platform and resources.

## FASTrack replay on one exposed event

Use the licensed upstream checkout at the exact revision below. If a checkout exists already, verify HEAD and leave its contents untouched. The Phase 9 executable checks the revision and the SHA-256 of libModel.so, geometry.bin and connections.bin against the historical record. [MIT source and license](https://github.com/demelian/fastrack/tree/e12fd3305394a115e321be12ad8562aee8121f1b) · [Pinned asset hashes](../results/phase6/competitor.json)

~~~powershell
git clone https://github.com/demelian/fastrack.git build/external/fastrack
git -C build/external/fastrack checkout --detach e12fd3305394a115e321be12ad8562aee8121f1b
git -C build/external/fastrack rev-parse HEAD
Get-FileHash build/external/fastrack/submission/libModel.so,
    build/external/fastrack/submission/geometry.bin,
    build/external/fastrack/submission/connections.bin
~~~

The Phase 9 standalone driver expects the historical native target paths and local Phase 1 coefficients, staged geometry and frozen Phase 7 state. It verifies the Phase 7 state against the published digest. On a fresh machine use the historical setup in the [Phase 1 instructions](#phase-1), [Phase 2 build](PHASE2_TRACK_REPRESENTATION.md), [Phase 6 report](PHASE6_EXPERIMENT_REPORT.md) and [Phase 7 report](PHASE7_EXPERIMENT_REPORT.md) to understand how those inputs were produced. The release does not distribute frozen weights or claim a fresh-machine numerical replay without rebuilding the local prerequisites.

With those prerequisites already in place, this replay requires authorized hits and cells for the named exposed event. It writes local outputs under build/phase9/standalone and appends to the run log. It does not run the confirmation or calibration stages.

~~~powershell
$env:PYTHONPATH = 'python'
.venv-ml/Scripts/python -m trackgraph.phase9 standalone --event event000001012 --arm H2-L5
~~~

Compare the printed native FASTrack hash and H2-L5 hash with [the Phase 9 manifest](../results/phase9/manifest.json). Timing can change with system load and WSL startup. The release replay verifies assignment identity and does not replace the published timing.

## Licensing and historical acquisition

TrackGraph code is MIT. FASTrack is independently distributed under MIT and is not vendored. TrackML event data remain subject to the competition rules and organizer authorization. The public rules endpoint resolves, but the release audit could not verify the full terms anonymously. Review the source terms through your authorized account before downloading. Geometry from the alternative Zenodo record is separately attributed and identified as CC BY 4.0 in the [geometry provenance](../data/metadata/detector_geometry.json). [TrackML rules](https://www.kaggle.com/competitions/trackml-particle-identification/rules) · [Geometry record](https://doi.org/10.5281/zenodo.4730167)

## Historical commands


Run PowerShell from the repository root. Install the verified wheel set into the project-local environment, then pass the Visual Studio CMake executable explicitly if CMake is absent from PATH.

```powershell
py -3 -m venv .venv
.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements.txt
$cmake = 'C:\Program Files\Microsoft Visual Studio\18\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe'
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/reproduce.ps1 -CMake $cmake
$env:PYTHONPATH = 'python'
.venv\Scripts\python.exe benchmarks/synthetic.py --exe build/Release/trackgraph.exe
```

For the event experiment, sign into [Kaggle](https://www.kaggle.com/competitions/trackml-particle-identification/data), open the challenge, review and accept its rules if prompted, and use the individual file download controls for train_sample.zip and detectors.zip. The optional blacklist_training.zip documents simulator artifacts. Check the displayed lengths before downloading and keep the total under 3 GB. Save the archives under data/raw. Avoid the bulk download button. No Kaggle credential is needed in the repository. If the historical page no longer offers these files, an organizer-authorized copy of the same sample is required.

The verified Zenodo geometry is an alternative to detectors.zip. Fetch it with the command below if neither geometry input is available locally. Staging verifies the SHA-256 in data/metadata/detector_geometry.json.

```powershell
New-Item -ItemType Directory -Force data/raw | Out-Null
curl.exe -fLsS --max-time 30 --max-filesize 10000000 'https://zenodo.org/records/4730167/files/detectors.csv?download=1' -o data/raw/detectors-zenodo.csv
```

Run the reproduction command with -RunData. It stages only the selected development files and detector metadata with a 12 GB extraction ceiling, audits development data and runs the paired benchmark. Timing comprises one warm-up and three fresh Release process samples per backend, with median and median absolute deviation (MAD). The logical worker count is one. CSV loading includes hit and detector files. Geometric preprocessing transforms and groups hits. Index phase builds φ orderings. Enumeration times candidate visits and acceptance including the bounded staging buffer. Edge storage times bulk vector growth and canonical sorting. Export times CSV generation and file close separately. Windows peak working set is the largest per-process peak among timed trials and includes the full CLI process through export. Graph vector payload reports vector storage alone. Truth timing repeats evaluation from the canonical indexed export after one warm-up, with event CSV parsing outside the truth timer. Disk caches are uncontrolled.

Compare the final canonical export hashes for both backends at every cut. A failed CLI, timeout, edge-budget exception or mismatch invalidates that run. Export files are temporary and stay under the ignored processed-data directory. Figures are generated locally as PNG and SVG, and the manifest records all figure hashes. The repository supplies compact numerical summaries and provenance.

On Windows, the CMake Tools extension discovers Visual Studio's bundled CMake and supplies C++20 compiler and include settings to IntelliSense. Select the windows-msvc configure preset. The two TrackGraph build tasks select Debug or Release and the debugger uses the prespecified development hits and detector geometry. VS Code Python uses the workspace .venv and resolves packages in python/ for analysis, unittest discovery and new integrated terminals.

To replay the frozen benchmark without updating published Phase 0 files, use the existing staged development data:

~~~powershell
$env:PYTHONPATH = 'python'
& $cmake --preset windows-msvc
& $cmake --build --preset windows-release
.venv\Scripts\python.exe -m trackgraph.experiment --exe build/vscode/Release/trackgraph.exe --output build/phase02-replay
~~~

## Phase 1

With the existing project-local environment, verified raw sample, staged detector geometry and MSVC CMake preset, execute the two isolated stages from the workspace root. The fitting stage stages only six events, fits all classifiers and writes model weights locally under build/phase1. The evaluation stage verifies the frozen protocol and binary hashes, then stages four internal development events and writes compact results.

~~~powershell
$env:PYTHONPATH = 'python'
& $cmake --preset windows-msvc
& $cmake --build --preset windows-release
.venv\Scripts\python.exe -m trackgraph.phase1 fit --exe build/vscode/Release/trackgraph_phase1.exe
.venv\Scripts\python.exe -m trackgraph.phase1 evaluate --exe build/vscode/Release/trackgraph_phase1.exe
~~~

The evaluation regenerates results/phase1 and local figures. The original Phase 0 and Phase 0.2 results remain separate. See [the frozen protocol](../experiments/phase1/protocol.md).
## Phase 3

Reuse the local Phase 2 binaries and frozen Phase 1 coefficients. Use the coefficient recovery command in [Phase 2 reproduction](PHASE2_TRACK_REPRESENTATION.md) with --models when needed. The stages preserve earlier results and holdout boundaries.

~~~powershell
$env:PYTHONPATH = 'python'
$graph = 'build/phase2-native/Release/trackgraph_phase1.exe'
$assembly = 'build/phase2-native/Release/trackgraph_phase2.exe'
.venv/Scripts/python.exe -m trackgraph.phase3 tune --graph-exe $graph --assembly-exe $assembly
.venv/Scripts/python.exe -m trackgraph.phase3 evaluate --graph-exe $graph --assembly-exe $assembly
.venv/Scripts/python.exe -m trackgraph.phase3 standalone --graph-exe $graph --assembly-exe $assembly
.venv/Scripts/python.exe -m trackgraph.phase3 diagnose --graph-exe $graph --assembly-exe $assembly
~~~

The first command uses only already exposed events. The second verifies the frozen choices before staging fresh development. The last benchmarks B0 and B4 without opening truth and verifies the assignment hashes. The optional exposed-event attribution diagnostics are marked separately. [Protocol](../experiments/phase3/protocol.md)
