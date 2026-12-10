# Phase 2 complete barrel reconstruction

## Protocol and outputs

Phase 2 used the same longitudinal candidate geometry and frozen Phase 1 edge models A, B and C+. The first ten original development events had prior exposure. Only event000001080 selected the operating point. The next ten in the original development order were frozen before scoring or truth inspection. They were 1062, 1089, 1008, 1041, 1066, 1093, 1085, 1065, 1004 and 1029. Validation and locked inputs stayed closed. The 3 models × 3 exact edge budgets × 3 builders produced 270 separate assignment files. Each event was inferred before loading its truth. All assignment hashes verified. The primary standalone inference was rerun without truth and matched every original primary assignment byte for byte.

Calibration chose A with 10% retained edges and DAG-DP. The sample had 1.23–4.60 million initial graph edges and 1.85–6.77 million indexed pair visits per event. Mean input eligible-edge recall was 95.77%. At the operating point the retained graph reached 90.08% eligible edge recall and 6.56% edge purity.

## Primary track results

| Event suffix | Reconstructed tracks | Matched particles | Eligible particles | Barrel score |
|---|---:|---:|---:|---:|
| 1062 | 4,517 | 905 | 3,543 | 0.24946 |
| 1089 | 6,479 | 1,152 | 5,326 | 0.22744 |
| 1008 | 6,828 | 1,079 | 5,665 | 0.20004 |
| 1041 | 6,201 | 1,141 | 5,050 | 0.23067 |
| 1066 | 7,211 | 1,167 | 5,967 | 0.20260 |
| 1093 | 7,788 | 1,222 | 6,421 | 0.20189 |
| 1085 | 7,314 | 1,099 | 6,027 | 0.19356 |
| 1065 | 6,514 | 1,135 | 5,350 | 0.22342 |
| 1004 | 8,762 | 1,228 | 7,318 | 0.17794 |
| 1029 | 6,743 | 1,158 | 5,488 | 0.21589 |

The 68,357 primary tracks comprise 16,405 two-hit, 10,857 three-hit and 41,095 four-hit chains. 11,286 of 56,155 eligible particles matched, giving 20.47% macro efficiency and 20.10% pooled efficiency. Macro rates were 83.25% fake, 0.94% duplicate, 82.83% merged and 85.75% fragmented. The 57,071 unmatched groups include duplicates. The ten events contain 633 additional same-particle majority fragments under the duplicate definition, 56,912 merged groups and 48,281 fragmented particles. Matched-track mean purity was 87.27% and completeness was 76.09% under equal event weighting; these are means over matches rather than all candidates. The mean barrel score was 0.21229.

There were 229,761 assigned barrel hits and 35,119 unassigned, with macro coverage 86.65%. 1,799 eligible particles had no hit assigned. Pooled strata include two-hit 1,120/8,256, three-hit 2,392/8,188, four-layer 7,045/33,442, pT below 0.5 GeV/c 1,863/31,332, pT in [0.5,2) 8,112/22,979, pT at least 2 GeV/c 1,311/1,844, absolute eta bins 3,439/22,618, 4,880/20,476, 2,967/13,061, and production radius ≥2 mm 418/6,925. Stratum counts and all metrics are in the JSON.

## Paired comparisons and oracle

| Model at 10% | Edge AP | Components score | Greedy score | DP score | DP efficiency |
|---|---:|---:|---:|---:|---:|
| A | 0.16399 | 0.00004 | 0.17811 | 0.21229 | 20.47% |
| B | 0.16131 | 0.00003 | 0.18071 | 0.21190 | 20.60% |
| C+ | 0.18496 | 0.00002 | 0.15266 | 0.14695 | 20.16% |

DP beats greedy in weighted score for A on every paired event at the 10% budget. C+ attains higher edge AP than A, yet has lower weighted score under DP on all ten paired events at the identical budget. Under C+ the greedy builder has greater macro particle efficiency than either A path builder at this budget (21.39%) while scoring 0.15266 by truth weights. The models consequently trade off weighted quality, unweighted efficiency and purity. The comparison uses events as units; it does not treat hits or edges as independent observations.

Weak components keep giant groups rather than hiding them. For A at 10%, every event has a giant and the largest groups range from 17,078 to 33,033 hits. Greedy and DP emit at most four hits per track. Lower edge budgets reduce bridging but lose navigable true support; the CSV provides all 27 paired settings, including the substantial difference between the 1%, 2.5% and 10% budgets.

The primary oracle ladder is 56,155 eligible → 51,707 topology-feasible → 49,162 input-feasible → 46,292 filtered-feasible. Therefore 4,448 eligible particles are excluded by the pure-path representational requirement, 2,545 more by missing true input connections and 2,870 more by filtering. The chosen assembly misses 35,016 of the filtered oracle-feasible particles. Ten actual matches sit outside this pure-path feasibility oracle because a mixed path can satisfy the double-majority criterion. The gap is a diagnostic for ambiguity and score choice rather than an achievable truth-free performance guarantee.

## Timing and memory

Single-thread Release standalone primary inference, no truth loaded, took median 2.394 s wall per event (1.182–3.839 s). Median measured stages were CSV and binary input 187 ms, candidate construction 174 ms, observable feature preparation 1,419 ms, edge scoring 80 ms, ranking 290 ms, filtering 13 ms, assembly 112 ms and CSV serialization 30 ms. These stage medians need not sum to the wall median. Graph export and selected-edge transfer are also logged. The graph native peak working set was at most 81.4 MiB in standalone A, assembly at most 28.7 MiB and the Python process high-water mark 429.6 MiB. Peak values from separate processes are not summed. DP made 84,424–304,175 tail recomputations on the primary input graphs.

The shared evaluation sweep, which also computes triplet features for C+ and runs all 27 builders, took median 8.823 s wall excluding truth. The attributed median for the primary variant in that sweep was 4.092 s because feature preparation is shared. Separated truth work took median 1.231 s per event for joining and edge AP, plus 25 ms for the primary variant. The older Phase 1 timing tables stay intact. Energy loss, extra same-layer crossings, missing layers and a region restriction still limit this baseline. One wall-clock run per event is reported separately from the paired physics metrics.

Twelve figure families were generated and verified in PNG and SVG. Assignment files stay local. [Event metrics](../results/phase2/event_metrics.csv) · [Benchmark](../results/phase2/benchmark_metrics.csv) · [Standalone timing](../results/phase2/standalone_benchmark.csv) · [Manifest](../results/phase2/manifest.json)
