# Phase 3 global track optimization

## Protocol and outcome

The original 60/20/20 split is unchanged. The first twenty development events are marked exposed. Only 1080 and 1062 were used for tuning, selecting an additive path toll of 0.35 and a physical penalty multiplier of 1.2. The next ten events were reserved before opening truth: 1038, 1034, 1098, 1094, 1086, 1002, 1077, 1053, 1044 and 1000. No original validation or locked inputs were opened. Each event reused the Phase 2 longitudinal graph and Model A top 10% retained edges. Full-event results are paired over those ten events. B2 and B5 operate on separately reported bounded scopes only.

| Full-event arm | Barrel score | Macro efficiency | Pooled efficiency | Fake | Duplicate | Merge | Fragmentation |
|---|---:|---:|---:|---:|---:|---:|---:|
| B0 Phase 2 DAG-DP | 0.20691 | 19.96% | 19.82% | 83.62% | 0.98% | 83.32% | 86.20% |
| B1 additive DAG-DP | 0.20717 | 19.98% | 19.83% | 83.32% | 1.00% | 83.43% | 85.26% |
| B3 physics greedy | 0.37835 | 36.93% | 36.73% | 69.81% | 1.92% | 56.80% | 66.16% |
| B4 physics with local repair | 0.37810 | 36.96% | 36.76% | 71.07% | 1.92% | 56.85% | 68.17% |

B4 matched 21,024 of 57,187 eligible particles in 72,946 assignments. B0 matched 11,334 in 69,578 assignments. Mean matched-track purity and completeness moved from 87.04% and 76.08% to 97.43% and 80.30%, respectively; unassigned hits rose from 35,381 to 66,090. For pT below 0.5 GeV/c, matches rose from 1,752 to 4,044 of 31,560; for 0.5–2 GeV/c they rose from 8,251 to 15,288 of 23,653; for at least 2 GeV/c they rose from 1,331 to 1,692 of 1,974. All other strata and track-length histograms are recorded. The B4 barrel gain was +0.17118 macro, with +0.16116 to +0.18067 per event and improvement on 10/10 events. It passes the frozen practical priority threshold and exceeds 0.35 score. The macro 40% efficiency and 60% fake aspirations remain unmet.

## Identical scopes

B2 returned exact rounded optima in 10/10 72-hit regions with 579–845 allowed links. Mean mathematical objective increased from 63.1111 for regional B1 to 66.2473 for B2. Regional mean barrel score instead decreased from 0.10131 to 0.05171 (two better, three equal, five worse). B2 took median 20.94 ms with MAD 2.85 ms. B5 returned solver-optimal results in 10/10 pools of 72 candidates. On these identical pools mean objective was 26.7140 greedy, 27.0108 repaired and 27.2260 exact. Mean regional barrel score was 0.20414, 0.19797 and 0.20422 respectively. B5 took median 38.88 ms with MAD 5.89 ms. Scores here use the region-restricted truth population and weights. They cannot be compared to full-event scores as though the scopes were equal.

B4 raised the full-event physics objective by a mean of 151.79 relative to B3, with 3,347 one-for-two and 217 two-for-one replacements across ten events. Mean barrel score declined by 0.00026, with an increase on only one event, and fake and fragmentation rates increased. Greedy and repaired results use identical physical scores and candidate pools.

## CPU performance

Reverse-incidence and sparse path algorithms fit the available host. Each event generated 242,120–333,556 paths. The median 29.84 million incidence-pair witnesses included duplicates when tracks shared multiple hits. Standalone truth-free inference with assignment hashes matching the measured study took 2.673 ± 0.354 s on B0 and 5.405 ± 0.433 s on B4, median ± MAD across events. The ratio was 2.02, below the frozen 4× bound. The timings are event dispersion on one host. The preceding Phase 2 median of 2.394 s belongs to a different cohort.

For B4 the measured median stages were 106 ms CSV input, 196 ms candidate graph, 1,534 ms observable features, 88 ms edge scoring, 355 ms rank-based edge filtering, 75 ms candidate generation, 131 ms physical compatibility, 2,770 ms conflict resolution and 28 ms track serialization. The shared study's B3 greedy conflict stage took 1,291 ms. Truth joins and oracle preparation were median 119 ms in the study and B4's additional truth evaluation was 33 ms. Those were outside inference. Native graph peak working set was at most 48.4 MiB. Python high-water working set over the standalone sweep was 321.9 MiB, a cumulative process peak. The bounded references are kept outside production timing.

[Full-event table](../results/phase3/event_metrics.csv) · [Bounded diagnostics](../results/phase3/optimization_diagnostics.csv) · [Inference timing](../results/phase3/standalone_benchmark.csv) · [Manifest](../results/phase3/manifest.json)
