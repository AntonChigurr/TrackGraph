# Reproduction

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
