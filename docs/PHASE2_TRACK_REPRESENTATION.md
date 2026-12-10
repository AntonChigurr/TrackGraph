# Phase 2 track representation

A TrackCandidate holds event-local node indices and an additive score. A ReconstructedTrack has a one-based event-local ID, original uint64 hit IDs, ordered layer IDs and a score. Its hit count is the size of the hit list. TrackCollection owns tracks, HitAssignments, and diagnostics for assigned hits, largest size, repeated layers, oversized groups and DP updates. Hit IDs are kept as integers in native code and in the independent Python join.

The sparse assignment CSV has track_id, hit_id, layer, position, track_hits and score. Position is zero-based. An absent hit is unassigned; internal assignment zero is a sentinel and never serialized as a physical track. Component members are ordered by layer rank and then input row index. That ordering is a display convention for components, which may branch and repeat layers. The path outputs are ordered trajectories on the permitted adjacent layer model.

All nontrivial weak components are emitted, regardless of size or inferred quality. One-hit components remain unassigned. Greedy and DP paths contain two, three or four hits, at most one at each rank. A track cannot jump a missing layer. Event-local assignment arrays prevent hit reuse. The inference executable takes measured hits, detector metadata and frozen Phase 1 coefficients and emits assignments without simulation truth. Local files and hashes are retained under build/phase2.

## Reproduce the pipeline

Use the existing local Python environment, verified TrackML sample and staged detector geometry. Build both native executables from the same workspace and use them for tuning and evaluation.

~~~powershell
$env:PYTHONPATH = 'python'
& $cmake -S . -B build/phase2-native -G 'Visual Studio 18 2026' -A x64
& $cmake --build build/phase2-native --config Release
$graph = 'build/phase2-native/Release/trackgraph_phase1.exe'
$assembly = 'build/phase2-native/Release/trackgraph_phase2.exe'
.venv/Scripts/python.exe -m trackgraph.phase2 tune --graph-exe $graph --assembly-exe $assembly
.venv/Scripts/python.exe -m trackgraph.phase2 evaluate --graph-exe $graph --assembly-exe $assembly
.venv/Scripts/python.exe -m trackgraph.phase2 infer --graph-exe $graph --assembly-exe $assembly --hits build/phase2/data/event000001062-hits.csv --output build/phase2/example-inference
~~~

When the ignored Phase 1 coefficient file is unavailable, run the command below and append --models build/phase2/recovered_models.json to each Phase 2 call. It rebuilds exactly A, B and C+ from the original five fitting events and checks the numerical coefficient fingerprint. It skips topology extraction and leaves published Phase 1 artifacts intact.

~~~powershell
.venv/Scripts/python.exe -m trackgraph.phase2_recover --graph-exe $graph
~~~
