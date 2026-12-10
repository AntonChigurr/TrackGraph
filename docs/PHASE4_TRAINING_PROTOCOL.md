# Training and evaluation protocol

[Protocol](../experiments/phase4/protocol.md) and [configuration](../experiments/phase4/config.json) define train, tuning and internal evaluation. All first thirty development IDs in the original split are recorded as exposed across Phases 0–3. Phase 4 trains on six of those and tunes on two other exposed events. The ten subsequent development IDs provide paired internal evaluation. The remaining twenty development events are reserved. Original validation and locked events remain closed.

Run from the repository root using the isolated ML environment.

```powershell
$env:PYTHONPATH='python'
$env:CUBLAS_WORKSPACE_CONFIG=':4096:8'
.venv-ml/Scripts/python -m trackgraph.phase4 replay
.venv-ml/Scripts/python -m trackgraph.phase4 train --device cuda
.venv-ml/Scripts/python -m trackgraph.phase4 evaluate
.venv-ml/Scripts/python -m trackgraph.phase4_figures
```

Use CPU by omitting the device flag. Training uses two fixed seeds and four complete epochs. The tuning metric is mean barrel score with configuration order resolving ties. Model state and provenance are hashed before opening fresh hits or labels. Evaluation replays raw hits, persists track assignments, then loads truth independently. The manifest includes hashes of checkpoint files and individual assignments. Checkpoints and assignments reside under build/phase4.

For independently runnable truth-free inference use `python -m trackgraph.phase4 standalone --event event000001080 --arm M0` or specify a learned arm and seed. It loads only hit CSV data and model state. End-to-end timings include reading raw hit CSV and reconstructing the graph. The native and Python peak working sets are separate process measurements. Python peak records a process lifetime high-water mark.
