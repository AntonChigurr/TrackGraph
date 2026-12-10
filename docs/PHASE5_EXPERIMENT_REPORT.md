# Phase 5 experiment report

## Reproduction

Use the existing Windows x64 project environments. NumPy and SciPy fit two ridge-logistic estimators on the CPU. The accepted PyTorch M2 model also runs on the CPU in this experiment. No new dependencies, GPU timings or hardware expenditures are involved.

```powershell
$env:PYTHONPATH='python'
.venv-ml/Scripts/python -m trackgraph.phase5 fit
.venv-ml/Scripts/python -m trackgraph.phase5 evaluate
.venv-ml/Scripts/python -m trackgraph.phase5 standalone --event event000001080
.venv-ml/Scripts/python -m trackgraph.phase5_figures
```

The accepted Phase 4 checkpoint identities were verified from its manifest. M2 and geometric K=3 reproduced all four archived assignment hashes across the two already exposed development events. The fit uses 360,000 sampled contexts from three development events, including 6,771 true triplets. Two disjoint tuning events selected M2 as the comparator. Eight fresh development events form the paired evaluation. Twelve development and both original held-out partitions remain unused. The preliminary partition and method matrix were frozen before fresh evaluation. [Protocol](../experiments/phase5/protocol.md) · [Replay](../results/phase5/replay.json)

Timing charges one native graph build to each arm. BCPAL at all tested fractions, M2 and the reference geometry run each repeat the build themselves. Secondary benchmark rows with shared graph cost are identified. Deployment through the sample standalone CLI also runs the geometry quota pass. Work saved by allocation must be interpreted with the quota pass included when assessing deployment. The experiment logs both measured post-graph operations and a full CLI example. [Benchmarks](../results/phase5/benchmark_metrics.csv)

## Paired results

| Arm | Barrel score | Macro efficiency | Pooled efficiency | Fake rate | Fragmentation | Median CPU charge |
|---|---:|---:|---:|---:|---:|---:|
| Phase 3 B3 | 0.38457 | 37.75% | 37.50% | 68.94% | 64.98% | 5.74 s |
| Fixed contextual geometry | 0.40619 | 41.10% | 40.86% | 65.60% | 63.46% | 6.59 s |
| Fixed M2 | 0.40924 | 41.71% | 41.46% | 65.24% | 63.26% | 6.78 s |
| BCPAL full quota | 0.40612 | 41.11% | 40.86% | 65.54% | 63.51% | 7.82 s |
| BCPAL 75% extension quota | 0.40616 | 41.09% | 40.84% | 65.77% | 63.48% | 6.90 s |
| BCPAL 50% extension quota | 0.40660 | 41.17% | 40.92% | 66.16% | 63.31% | 6.12 s |
| Seed lookahead, secondary | 0.43070 | 43.62% | 43.37% | 63.35% | 61.10% | 7.15 s |

Full BCPAL averaged −0.00312 relative to M2 and won zero pairs. The paired descriptive 95% bootstrap interval is −0.00370 to −0.00252. Its score differed from geometric K=3 by −0.00007. It produced 289,045 candidates per event versus 289,163 for M2, while evaluating 2.80% more contexts. The equal-width binary classifier scored 0.40591. The learned recovery target yielded a small difference of +0.00021 over its classification control.

At the 50% extension quota, BCPAL averaged −0.00264 versus M2 with interval −0.00322 to −0.00204. It emitted 40.53% fewer total candidates, evaluated 27.51% fewer contexts and reduced the median CPU charge by 9.72%. This misses the frozen 10% latency criterion, even before charging geometry quota derivation. Fake rate increased by 0.92 percentage points. The geometry half-quota control scored 0.40448 and ran in 5.77 s, showing that simple priorities also preserve much of the benchmark quality at reduced candidate counts. The normalized-residual and score-gap variants scored 0.40428 and 0.37498. Fixed K=5 completed one event and exceeded the candidate ceiling in seven. None of the full evaluation arms reached the three engineering aspirations.

The secondary seed lookahead improved M2 by +0.02146 in all eight pairs. The paired descriptive 95% bootstrap interval is +0.01928 to +0.02330. It adds roughly 42.59% context evaluations at nearly the same generated-candidate count and raises the median CPU charge by 5.50%. Average true seeds increased from 10,427 to 11,087, and represented particles from 3,778 to 3,808. The proportion of accepted tracks with a false first segment fell from 61.94% to 59.11%. Mean sufficient pure-pool coverage increased from 2,953 to 3,128. In the truth pT below 0.5 GeV stratum, macro efficiency increased from 18.45% to 19.88%, and for displacement of at least 2 mm from 13.90% to 14.91%. This is a candidate-budget-controlled seed diagnostic with higher actual contextual work. [Paired summary](../results/phase5/summary.json) · [Event metrics](../results/phase5/event_metrics.csv)

## Failure decomposition and runtime

The input graph contained 151,724 true edges across eight events and 39,375 sufficient pure-path particle oracles. After the upper-decile edge filter these fell to 142,768 edges and 36,974 particle oracles. Restricting all outgoing steps to the preliminary table would leave 130,792 edges and 34,307 oracles. M2's actual emitted pool contained 23,626 particles with sufficient pure paths. Physical utility removed 237 from that pure-pool oracle and selection retained pure sufficient tracks for 16,590. This measures the change in pure-coverage availability. Some selected mixed tracks can also satisfy strict double majority. An average event had 5,524 positive sufficient pure tuples overlapping a selected hit that were not selected themselves. Distinct redundant qualifying pure tuples were common, while no identical hit tuples were emitted.

Among groups with a true predecessor and at least one locally true continuation, Recall@3 was 99.62% for M2 and 99.72% for geometry. On groups with a false predecessor but a locally true next edge, recalls were 60.33% and 73.20%. Extending a false predecessor cannot recover a pure path. Groups conditional on true and false predecessors had no locally true continuation in 11.53% and 24.21% of cases. Together with the lookahead response and remaining conflicts, these figures support seed recovery and downstream selection as higher-leverage hypotheses than more conditional continuation ranking. [Failure decomposition](PHASE5_FAILURE_DECOMPOSITION.md)

The largest CPU components are graph preparation including Model A features, and the greedy hit-disjoint selection. M2 median times for these components were 3.27 s and 2.16 s respectively. Working set for the benchmark process was approximately 0.97 GiB at the median high-water mark. A full BCPAL CLI invocation on an exposed event measured 18.84 s including interpreter/model startup and geometry quota pass. This one cold invocation is separate from the paired allocation timings. A geometry stage cache replay on that exposed event deduplicated 490,613 continuation scores down to 198,102 unique contexts and reproduced all scores exactly. Feature, scoring and gather time fell from 320 ms to 139 ms in that isolated replay. No overall caching speedup was extrapolated. [Cache profile](../results/phase5/cache_profile.json) · [Run log](../results/phase5/run_log.txt)

The first attempt encountered a NumPy integer in replay JSON. A subsequent attempt exposed a diagnostic Boolean-index mismatch after inference on the first fresh event. The correction only changed reporting of selected pure particles and conflicts. The frozen settings and comparator were reused without tuning on that event. All eight events were then completed. Debug and Release CTest passed 5/5 each. The ML Python environment passed 34/34. The original environment completed 34 tests with seven PyTorch-dependent skips. Verified 113 assignment hashes and twelve figure hashes. [Manifest](../results/phase5/manifest.json)
