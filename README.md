# TrackGraph

Algebraic Topology-Guided Graph Sparsification for Charged Particle Track Reconstruction.

Phase 0 implements a single-threaded C++20 graph constructor for the inner pixel barrel of the simulated TrackML detector. The CLI uses hit measurements and detector metadata. Independent Python tooling inventories the training sample, freezes an event-level split, audits data, evaluates graphs and produces figures.

Phase 0.1 completed real-data validation on the prespecified TrackML development event. Both backends produced identical canonical edges across all three frozen cuts. The reference cut retained 45.72% of eligible truth edges at 3.54% edge purity. The report records full-event verification, timing, topology limits and the exact split.

[Phase 0 report](docs/PHASE0_EXPERIMENT_REPORT.md) · [Reproduction](docs/REPRODUCIBILITY.md) · [Architecture](docs/ARCHITECTURE.md) · [Research rules](AGENTS.md)

Phase 1 reached 95.58–96.13% eligible input-edge recall on four internal development events. Sparse motifs improved average precision over the triplet model, but the equal-width geometry control achieved higher average precision and better path preservation. The original validation and locked groups remain unopened. [Paired ablation](docs/PHASE1_ABLATION_REPORT.md) · [Mathematical bridge](docs/CUT_COMPLEX_MATHEMATICAL_BRIDGE.md) · [Research decision](docs/PHASE1_RESEARCH_DECISION.md)

Phase 2 produces explicit, truth-free hit-to-track assignments. Its frozen geometry model and DAG-DP operating point reached 20.47% macro barrel efficiency and a barrel-weighted score of 0.21229 on ten fresh development events. [Track experiment](docs/PHASE2_EXPERIMENT_REPORT.md) · [Reproduction](docs/PHASE2_TRACK_REPRESENTATION.md) · [Research decision](docs/PHASE2_RESEARCH_DECISION.md)

Phase 3 evaluated physics-scored candidates, local conflict repair and bounded exact solvers. On the next ten development events, physics greedy reached 36.93% macro efficiency and 0.37835 barrel score. Exact and local optimization exposed gaps between mathematical utility and physical quality. [Phase 3 experiment](docs/PHASE3_EXPERIMENT_REPORT.md) · [Research decision](docs/PHASE3_RESEARCH_DECISION.md)

Phase 4 evaluates learned continuation ranking against the Phase 3 physics-greedy baseline under bounded candidate generation. [Phase 4 experiment](docs/PHASE4_EXPERIMENT_REPORT.md) · [Reproduction](docs/PHASE4_TRAINING_PROTOCOL.md) · [Research decision](docs/PHASE4_RESEARCH_DECISION.md)

Phase 5 compares allocation policies under event-specific budgets and measures losses from seeding through track selection. [Phase 5 experiment](docs/PHASE5_EXPERIMENT_REPORT.md) · [Research decision](docs/PHASE5_RESEARCH_DECISION.md) · [Scientific figure gallery](docs/FIGURES.md)

Phase 6 confirms seed recovery, isolates context caching and multi-pass selection, and runs a local FASTrack smoke test. [Phase 6 experiment](docs/PHASE6_EXPERIMENT_REPORT.md) · [Research decision](docs/PHASE6_RESEARCH_DECISION.md)

Phase 7 reconstructs tracks in pixel volumes 7–9 and runs region-matched FASTrack comparisons. TrackGraph reaches 0.42915 pixel score against 0.77850 for FASTrack on four internal development events. [Phase 7 experiment](docs/PHASE7_EXPERIMENT_REPORT.md) · [Research decision](docs/PHASE7_RESEARCH_DECISION.md)

Phase 8 narrows the FASTrack gap with full-prefix physical compatibility, a bounded beam and an equivalent native selector. [Phase 8 experiment](docs/PHASE8_EXPERIMENT_REPORT.md) · [Research decision](docs/PHASE8_RESEARCH_DECISION.md)

Phase 9 closes exploratory work. Append-only residual tracking recovered additional particles from FASTrack's unassigned hits on exposed events. No tested operating point passed both the score and fake-rate gates, so two unused development events remain sealed. [Final experiment](docs/PHASE9_EXPERIMENT_REPORT.md) · [Final research decision](docs/PHASE9_RESEARCH_DECISION.md)

![Phase 5 paired reconstruction quality across measured candidate budgets](results/phase5/figures/recovery_budget.png)

![Phase 4 continuation rank and recall across budgets](results/phase4/figures/continuation_ranks.png)

```text
trackgraph HITS.csv DETECTORS.csv brute|indexed SLOPE Z0 MIN_DR MAX_EDGES EDGES.csv|-
```

The CLI prints JSON metrics and optionally exports canonical edges with original hit IDs and zero-based CSV row indices. Slope is in rad/mm and both distance cuts are in mm. See the frozen sweep in [config.json](experiments/phase0/config.json).

The MIT license covers this software. TrackML data are governed by their source terms.
