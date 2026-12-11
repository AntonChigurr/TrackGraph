# Architecture

TrackGraph stores a sparse candidate graph over event-local hit rows. Detector identifiers and original hit IDs survive the mapping so independent evaluation can join assignments to truth. Candidate formation, assignment and evaluation have separate data interfaces.

| Stage | Implementation | Inputs and outputs |
|---|---|---|
| Barrel graph | [C++ core](../cpp/src/core.cpp), [CLI](../cpp/apps/trackgraph.cpp) | Hit measurements and module geometry to deterministic directed doublets. Brute force provides the reference for indexed enumeration. |
| Graph features and assembly | [Phase 1](../cpp/src/phase1.cpp), [track builders](../cpp/src/tracks.cpp) | Sparse geometric, triplet and motif features, followed by graph-to-track baselines. |
| Physical candidates | [Phase 3](../python/trackgraph/phase3.py) | Bounded path generation, physical scoring, greedy hit ownership and bounded optimization references. |
| Contextual learning | [Models](../python/trackgraph/phase4_models.py), [training protocol](PHASE4_TRAINING_PROTOCOL.md) | Geometry and sparse learned context over continuations. Truth supplies supervision only during fitting and scoring. |
| Pixel path search | [Graph CLI](../cpp/apps/pixel_graph.cpp), [Phase 8 core](../python/trackgraph/phase8_core.py), [selector](../cpp/apps/pixel_select.cpp) | Barrel and endcap transitions, bounded prefix expansion, then deterministic native greedy selection. |
| FASTrack hybrid | [Phase 9 driver](../python/trackgraph/phase9.py) | FASTrack hit/cell adapter, bijective remapping, free-hit graph, physical continuation and checked append-only merge. |
| Evaluation | [Matching contract](PHASE2_TRACK_METRICS.md), [TrackML score](PHASE2_TRACKML_SCORE.md) | Assignment plus simulation truth to weighted score, efficiency, fake rate and diagnostic strata. |

## Runtime and data boundaries

The original barrel representation keeps unsigned 64-bit hit identifiers and unsigned 32-bit event-local edge endpoints. Ranks use a sentinel for out-of-region rows. The graph validator checks endpoint ranges, direction and duplicates and includes isolated hits in degree statistics. Timed CLI runs report stage timings and vector-capacity payload separately from the full process working set.

C++ owns hot enumeration and selection loops. Python coordinates experiments, bounded reference solvers, sparse models and metrics. A separate WSL process calls the original FASTrack shared object. Dense 1-based adapter IDs avoid the sparse-ID failure observed in the smoke test. The adapter checks the returned index domain and interprets the upstream dummy label as unassigned.

Graph caps, continuation limits, timeouts, fixed ordering and checked single ownership make workloads and semantics explicit. Frozen configurations live under [experiments](../experiments). Local binaries, generated assignments, data and weights stay in ignored directories. Compact metrics, decisions and hash manifests live under [results](../results). The [reproduction guide](REPRODUCIBILITY.md) covers platform dependencies and scoped replay.
