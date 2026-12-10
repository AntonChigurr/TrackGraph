# Track building algorithms

## Prior art

Ju et al. report embedding, graph filtering, edge classification and track building as separate steps. The CPU labeling used sparse precomputed distances with DBSCAN and the GPU labeling used weak components. The Exa.TrkX inference paper explains the direct connected-component equivalence of its sparse clustering setup. ATLAS GNN4ITk also studies walkthrough and junction removal with connected components; its walkthrough extracts easy chains and uses directed graph ordering and path production at branches. [Ju et al. (2021)](https://doi.org/10.1140/epjc/s10052-021-09675-8) · [Exa.TrkX inference](https://arxiv.org/abs/2202.06929) · [ATLAS GNN4ITk](https://bib-pubdb1.desy.de/record/619802/files/ATL-PHYS-PUB-2024-018.pdf) · [Walkthrough description](https://indico.cern.ch/event/1338689/contributions/2953876/attachments/6193226/5193226/GNN4ITk%20Graph%20Segmentation%20CHEP%202024.pdf)

ACTS uses a combinatorial Kalman filter that propagates seeds and branches at compatible measurements, then resolves shared-hit ambiguities. TrackML Accuracy challenge accounts describe seeding, following and disambiguating trajectories and cover data-driven association and clustering. These approaches motivate separating edge scoring from a constraint-aware assignment output. Improving edge AP may still change which false bridges are selected and how candidates compete for hits. [ACTS track finding](https://acts.readthedocs.io/en/v48.2.0/core/reconstruction/pattern_recognition/track_finding.html) · [TrackML accuracy report](https://arxiv.org/abs/1904.06778)

## Three native baselines

Weak components use union by size and compression on the retained edges. They emit every connected group with two or more hits and record repeated layers, size over four and giant groups. The threshold for a giant in the analysis is at least 10% of barrel hits. Sparse union work is O(E α(V)), followed by grouping and per-component ordering in O(V log V) worst case. Its score is the sum of all component edge weights less start/end penalties; a branched component has no single directed path score.

Greedy sorts retained edges by decreasing weight, using canonical edge order for ties. It accepts a link if the source has no successor and the target has no predecessor. This forms a set of vertex-disjoint directed chains. It can join two chains but cannot branch. Edge sorting costs O(E log E), with linear scans and storage afterward.

DP maximizes the sum of edge weights on an individual residual track minus p_start+p_end. For retained score s, weight is s−s_cut+0.15, with both start and end penalties at 0.03. These scores are uncalibrated logistic logits. Multiplying scores treated as probabilities would generally shrink the objective with each additional factor below one and can favor short paths. The additive offset explicitly rewards continuation while all allowed edge weights remain positive.

For an available vertex v, define F(v) as the max of 0 and w(v,u)+F(u) for available outward neighbors. Evaluate in decreasing rank. A sorted set holds positive net start objectives; ties prefer the smaller canonical start and then canonical successor. Extract the maximum-scoring residual path, remove its vertices and propagate changed tails upstream in rank order. No paths are enumerated in the native algorithm. The optimum is for the next individual path only. Space is O(V+E); the worst case for K extractions is O(K(E+V log V)), with observed work reported as the number of vertex-tail recomputations.

## Exact reference

The tests independently enumerate feasible paths on tiny layered graphs and check every chosen residual DP objective across 100 seeded cases. A separate exhaustive disjoint-set maximization demonstrates a shared-hit counterexample. Edges of weights 5, 4 and 4 can make the locally best path worth 5 block two compatible weight-4 paths with joint value 8.

An exact integer formulation chooses binary variables for feasible paths and constrains each hit to appear in at most one selected path. For additive links and start/end costs, node splitting with unit capacity and variable source–sink flow also expresses the disjoint path objective. With positive start/end penalties, unneeded singleton paths have positive cost and are avoided in a variable-flow optimum. Rich triplet terms may require expanded states and shared-hit capacity constraints. The initial pipeline does not solve full-event global optimization. [Zhang, Li and Nevatia, CVPR 2008](https://doi.org/10.1109/CVPR.2008.4587584)
