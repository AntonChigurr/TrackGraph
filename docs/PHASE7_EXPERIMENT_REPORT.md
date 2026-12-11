# Phase 7 experiment report

## Reproduction and scope

The first 52 development IDs were previously exposed. The frozen event split uses three exposed training events, two disjoint tuning events and four further development events for internal evaluation. Four untouched development IDs remain reserved. The original validation and locked partitions remained closed. Phase 6 B2 reproduced both archived assignment hashes on two exposed events. The native FASTrack library, geometry and connection binary hashes agreed with Phase 6. The tuning winner was P0, selected with mean 0.43964 pixel score before opening the four fresh events. [Frozen protocol](../experiments/phase7/protocol.md) · [Replay](../results/phase7/replay.json)

Run the commands from the repository root after building the `trackgraph_pixel` CMake target in Release. Everything runs on CPU. The existing PyTorch environment is used for fitting and executing pixel M2.

```powershell
$env:PYTHONPATH='python'
.venv-ml/Scripts/python -m trackgraph.phase7 replay
.venv-ml/Scripts/python -m trackgraph.phase7 fit
.venv-ml/Scripts/python -m trackgraph.phase7 evaluate
.venv-ml/Scripts/python experiments/phase7/competitor.py
.venv-ml/Scripts/python experiments/phase7/graph_check.py
.venv-ml/Scripts/python experiments/phase7/extension_recovery.py
.venv-ml/Scripts/python experiments/phase7/context_diagnostics.py
.venv-ml/Scripts/python experiments/phase7/standalone_profile.py
.venv-ml/Scripts/python -m trackgraph.phase7_figures
```

## Paired evaluation

| Arm and selected region | Weighted regional score | Macro efficiency | Pooled efficiency | Fake rate | Duplicate rate | Fragmentation |
|---|---:|---:|---:|---:|---:|---:|
| P0 pixel | 0.42915 | 55.14% | 55.09% | 63.24% | 29.62% | 61.44% |
| P1 pixel, skips | 0.39448 | 51.17% | 51.11% | 64.25% | 25.97% | 60.65% |
| P2 pixel, cells | 0.39260 | 51.37% | 51.32% | 63.24% | 26.55% | 57.48% |
| P3 pixel, retrained M2 | 0.40383 | 53.07% | 53.01% | 61.84% | 26.49% | 56.77% |
| FASTrack pixel | 0.77850 | 71.69% | 71.65% | 5.89% | 0.08% | 4.33% |
| Phase 6 B2 barrel | 0.43373 | 44.90% | 44.86% | 62.67% | 2.17% | 60.91% |
| FASTrack barrel | 0.53042 | 46.60% | 46.57% | 10.59% | 0.10% | 3.67% |

Each score normalizes the TrackML hit weight to the indicated region and uses the same strict particle and reconstructed-track majority. Inclusive efficiency uses at least two measured hits in that region. The full-event TrackML score has a different population. The barrel and pixel rows cannot be directly subtracted to infer an algorithmic gain. Median-length diagnostics and eligible truth populations are available in event metrics. P0 pixel has 97.13% matched-track purity, 75.85% completeness, 23.38% merge rate and 75.72% hit assignment coverage. FASTrack pixel has 98.96% purity, 97.72% completeness and 76.45% assignment coverage. [Event metrics](../results/phase7/event_metrics.csv) · [Competitor metrics](../results/phase7/competitor_metrics.csv)

FASTRack led in all four pairs. The mean gap is 0.34935 on pixel with a descriptive event-level bootstrap interval 0.34118–0.35752. In the barrel the gap is 0.09668 with interval 0.09440–0.09897. Neither the internal +0.015 gain threshold nor the at-most-0.06 gap target was reached. Feasibility is established for this laptop and these four events. These intervals do not establish population-level performance. [Paired summary](../results/phase7/summary.json)

## Failure and coverage diagnostics

P0 admitted a median 0.749M edges and recalled 96.16% of eligible adjacent-surface truth edges. P1 admitted a median 1.690M edges and recalled 96.33% against its larger, distinct skip-topology denominator. The graph oracle increased from 5,616 to 5,799 sufficient pure-path particles per event, while the emitted pure-pool coverage decreased from 4,427 to 4,055. Skip transitions improved crossing-particle pooled efficiency from 78.32% to 80.68%, while overall score fell by 0.03467 in all four pairs. On the two exposed events, terminal skip recovery without a viable adjacent graph successor yielded zero and two additional candidate prefixes. That diagnostic preserved the adjacent-only score to the shown precision. P0 selected length-two through length-eight tracks across these events. [Missing-layer protocol](PHASE7_MISSING_LAYER_RECOVERY.md) · [Late-skip diagnostic](../results/phase7/late_skip_tuning.json)

With identical graph and geometry treatment, cell features changed P2 relative to P1 by −0.00189 mean score, with only one positive pair. Their extraction took about 0.25 s median, and the larger classifier increased median edge scoring from 0.61 to 1.50 s. Pixel-specific M2 recovered +0.01124 across all four pairs relative to P2. It remained below P0. These results preserve negative missing-layer and cell findings without generalizing to other feature representations.

On a separate exposed-only 30,000-prior-segment sample per event, conditional Recall@1 increased from 97.70% to 98.81% and Recall@3 from 99.85% to 99.93% with M2. Those denominators require a true predecessor and an available same-particle successor in the shortlist. They do not measure overall reconstruction. [Continuation diagnostics](../results/phase7/context_diagnostics.json)

P0 pooled efficiencies were 50.00% for barrel-only particles, 42.84% for endcap-only and 78.32% for cross-volume particles. FASTrack reached 55.78%, 92.84% and 87.82%. For pT below 0.5 GeV the values were 43.47% and 64.07%, and for transverse displacement at least 2 mm they were 21.36% and 34.93%. The separately reported comparison stratum pT at least 1 GeV, absolute eta below 2.5 and at least three pixel hits contains 2,879 eligible particles. P0 matched 2,340 and FASTrack matched 2,308 within that selected stratum. This kinematic-and-hit selection is a literature-oriented reference stratum defined for TrackGraph and keeps the inclusive metric visible. It is not a reproduction of another paper's exact benchmark. [Physics strata](../results/phase7/figures/physics_strata.png)

## Timing and engineering

TrackGraph P0 full event median was 5.33 s on Windows, with graph 0.65 s, edge scores 0.28 s, seed/extension/local physics 1.77 s and greedy conflicts 2.44 s. Python working-set high-water mark was about 0.93 GiB in the multi-arm run and 0.62 GiB in the isolated P0 repeat. The separate standalone profile on one confirmation event gave 4.98 s and 4.95 s and exactly reproduced the saved assignment. On an exposed P3 profiling event, neural callbacks totaled 0.26 s within the full run. There are no GPU timing claims.

For FASTrack pixel, median first / immediate repeat wall time including WSL startup and adapter was 2.53 / 2.47 s. One-time remapping preparation took 0.97 s. Repeat native tracking took 0.30 s, and repeat process maximum RSS was about 128 MiB. WSL and Windows timing and memory scopes differ. The experiment still shows that candidate selection and Python processing are material cost centres. All four fresh events completed each arm within the configured graph and candidate caps. [Benchmarks](../results/phase7/benchmark_metrics.csv) · [Standalone profile](../results/phase7/standalone_profile.csv) · [External timings](../results/phase7/competitor_benchmark.csv)
