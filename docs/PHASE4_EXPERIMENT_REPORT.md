# Phase 4 experiment report

The experiment uses four adjacent pixel-barrel layers of simulated TrackML events. Every configuration reconstructs explicit hit assignments from raw measured hits. Compare the same event and the same original Model A retained set for all arms. All track utility terms and greedy hit capacity come from the accepted Phase 3 B3. The only difference in the primary comparison is continuation rank.

B3 replay matched both archived Phase 3 assignments byte for byte. Direct raw-hit CPU timings were 6.081 s and 6.318 s, with barrel scores 0.36473 and 0.36671 respectively. Historical diagnostics recomputed from the Phase 3 archive give 93.607% false retained edges, 69.073% of mixed groups with a strictly higher false best edge, and 82.510% of B0 starts with a false first segment. These are different quantities with different denominators. [Replay data](../results/phase4/baseline_replay.json) · [Phase 3 archive](../results/phase3/metrics.json)

Two-event tuning selected M2 seed 194713 and the original zero acceptance threshold. The mean tuning scores were 0.41467 for the selected M2, 0.41326 for the contextual geometry control, and 0.39000 for B3. The choice was sealed before any fresh event was read. [Tuning results](../results/phase4/tuning.json)

## Training and resources

Official PyTorch used CUDA for training and CPU for timed inference. The following table reports training-epoch totals per seed. M4 includes its ranking term in both listed objectives. GPU values are lifetime peaks within the training process, as are Python CPU peak working-set values. They provide upper bounds for individual later runs.

| Model | Parameters | Training seconds, two seeds | Final training loss | Final tuning loss |
|---|---:|---:|---:|---:|
| M1 | 1,177 | 1.97 / 1.39 | 1.196 / 1.178 | 1.162 / 1.142 |
| Capacity control | 3,627 | 1.43 / 1.48 | 1.084 / 1.047 | 1.057 / 1.029 |
| M2 | 889 | 62.89 / 44.98 | 0.612 / 0.613 | 0.583 / 0.580 |
| M3 | 2,809 | 2.00 / 1.28 | 1.166 / 1.152 | 1.142 / 1.125 |
| M4 | 2,809 | 2.47 / 2.59 | 1.661 / 1.633 | 1.624 / 1.586 |

The M2 epoch totals include streamed triplet feature construction. They exclude common graph preparation and train-only normalization. GNN and capacity control share event and update budgets, with the independent MLP having 29% more parameters. The manifest records checkpoint and assignment hashes. [Training metrics](../results/phase4/training_metrics.csv) · [Environment](PHASE4_ML_ENVIRONMENT.md)

## Ten fresh internal development events

| Configuration, K=3 | Barrel score | Macro efficiency | Pooled efficiency | Fake rate | Median CPU inference |
|---|---:|---:|---:|---:|---:|
| M0 / B3 | 0.38243 | 37.79% | 37.64% | 68.95% | 5.03 s |
| M2, frozen seed 194713 | 0.40649 | 41.70% | 41.55% | 65.31% | 5.95 s |
| M2, seed 194714 | 0.40483 | 41.36% | 41.21% | 65.71% | 5.76 s |
| Contextual geometry | 0.40312 | 41.07% | 40.91% | 65.72% | 5.74 s |
| M4, seed 194714 | 0.39172 | 39.60% | 39.44% | 67.15% | 5.30 s |
| M3, seed 194714 | 0.37731 | 37.30% | 37.15% | 69.13% | 5.66 s |

The frozen comparison improved by 0.02406 on average and by at least 0.01984 on every event. An event-paired percentile bootstrap with 10,000 resamples gives a descriptive 95% interval of 0.02278 to 0.02532. Median latency was 1.18 times B3. All three engineering gates passed. Both M2 seeds improved every event, with a mean gap of 0.00166 between seeds. The measured operating point fell short of the aspirations of 0.50 barrel score, 50–55% efficiency and at most 50% fake rate.

M2 improved duplicate rate from 2.10% to 2.02%, merge rate from 55.71% to 53.38% and fragmentation from 64.78% to 63.21%. Matched-track purity declined from 97.52% to 97.02% and completeness from 80.61% to 79.92%. Mean tracks per event moved from 6,678 to 6,596, mean unassigned barrel hits from 6,884 to 6,712 and mean accepted two-hit tracks from 2,690 to 2,442. For truth pT below 0.5 GeV, macro efficiency improved from 14.15% to 18.58%. It improved from 66.74% to 70.21% for pT 0.5–2 GeV and from 87.14% to 87.30% above 2 GeV. For production radius at least 2 mm it rose from 12.27% to 13.23%. [Event metrics](../results/phase4/event_metrics.csv) · [Paired summary](../results/phase4/summary.json)

## Coverage and compute

Mean true-edge recall fell from 95.90% at graph construction to 90.41% after the common upper-decile filter. The sufficient pure-path oracle counted 48,183 particles in the input graph, 45,352 after filtering, and 42,248 if all outgoing steps were restricted by the preliminary top-ten table. The emitted pools covered 27,069 particles for B3 and 29,069 for M2, including 26,727 and 28,752 with positive utility. The emitted pure four-hit path totals were 23,202 and 26,091. The latter two stages measure distinct losses from pruning and candidate scoring. Track selection and conflict then determine final matched-particle efficiency.

On nonempty outgoing groups, 20.90% had no true candidate. Among positive groups, B3 outgoing recall at K=1/3/5/10 was 31.52/61.78/76.69/92.43%. Conditioning instead on a true previous segment and holding the preliminary table fixed, Model A achieved 40.85/75.14/89.25/100%, geometry achieved 83.75/98.48/99.89/100% and M2 achieved 90.44/99.17/99.81/100%. Contextual MRR was 0.605, 0.908 and 0.947, respectively. The conditional denominator excludes false previous segments by definition and includes no-positive groups in the separately reported fraction. Evaluated tracking includes noise and false segments. The ranking CSV contains separate single-positive and multi-positive strata, layer, outgoing-degree, pT and displacement. [Ranking metrics](../results/phase4/ranking_metrics.csv) · [Coverage and ranks](../results/phase4/figures/)

The contextual geometry control scored 0.40312 with nearly the same work as M2. M2 averaged 0.00337 more barrel score, 0.055% more generated prefixes and 0.097% more contextual evaluations in paired ratios. Work was empirically comparable. The same fanout rule allowed modest differences in realized prefix counts. Median generation took 103 ms for B3 and 786 ms for M2. Median physical scoring took 220 and 212 ms, respectively. Greedy selection took 1.94 and 1.92 s. On the exposed tuning replays, M2's contextual feature calculation took 184–345 ms and the network callback took 79–143 ms. Those components are included in generation in the main benchmark. Inference includes raw graph creation and assignment serialization and excludes loading already prepared model weights. The main inference process peaked at approximately 1.09 GiB of working set. Training peaked at approximately 1.74 GiB process working set and 464 MiB of allocated CUDA tensor memory. [Benchmark](../results/phase4/benchmark_metrics.csv) · [Context profile](../results/phase4/context_profile.csv)

## Controls and limits

M1 and M3 both increased retained-edge AP and reduced barrel score for both seeds. The larger independent MLP reached AP 0.21634 and score 0.39082. M2 preserves Model A starts and has the same start-edge AP of 0.17266. M4 improved on M3 by 0.01051 and 0.01441 barrel score at the same parameter count and seeds. For seed 194714 it raised outgoing Recall@3 from 61.91% to 67.48% and sufficient pure-path coverage from 2,669 to 2,896 particles per event. Its gain over B3 was 0.00929, below the practical gate. Its performance also remained below contextual geometry.

The adaptive score-gap control raised barrel score by 0.00439 across all ten events while producing 1.13% more prefixes and slightly fewer particles with a sufficient pure candidate. K=1 completed all events and M2 scored 0.27377 against B3's 0.21025 at that budget. K=5 completed one paired event, with 0.47148 versus 0.46486. K=10 completed none. The 38 explicit budget failures arise from the frozen 800,000-candidate limit. The single completed K=5 pair has no aggregate interpretation across all ten events.

The zero short-track threshold won tuning. Raising the two-hit threshold to 0.5 lowered fake rate to 62.07%, efficiency to 40.29% and score to 0.40084. A threshold of 1.0 reduced mean two-hit tracks to 643 per event and fake rate to 57.56%, with score 0.38107 and efficiency 37.80%. This is a tuning-defined acceptance trade-off with an unchanged truth denominator. Individual-configuration calibration and an exact global matching of context work were outside the measured comparison.

All 28 Python regression tests passed with the CUDA build, including CPU/GPU numerical agreement. Debug and Release CTest passed 5/5 each. The original run encountered a resource cap on an exposed B3 replay and a retry collision with a prior native export path. The resource cap was revised before model training and fresh evaluation. The exporter now uses a separate temporary directory per replay.
