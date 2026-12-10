# Phase 6 experiment report

## Protocol and reproduction

The first 48 development IDs were previously exposed. Three exposed events fit seed and track classifiers, two separate exposed events set the acceptance threshold, and four fresh events provided paired internal confirmation. Eight unused development events remain reserved. Original validation and locked sets remained closed. Both Phase 5 controls reproduced exact archived assignment hashes on two exposed events. All inference ran on CPU, with the Phase 4 M2 checkpoint verified by SHA-256. No new native or ML dependencies were installed.

```powershell
$env:PYTHONPATH='python'
.venv-ml/Scripts/python -m trackgraph.phase6 fit
.venv-ml/Scripts/python -m trackgraph.phase6 evaluate
.venv-ml/Scripts/python -m trackgraph.phase6 standalone --event event000001080 --arm B3
.venv-ml/Scripts/python experiments/phase6/standalone_benchmark.py
.venv-ml/Scripts/python -m trackgraph.phase6_figures
```

[Protocol](../experiments/phase6/protocol.md) · [Replays](../results/phase6/replay.json) · [Manifest](../results/phase6/manifest.json)

## Four-event internal confirmation

| Arm | Barrel score | Macro efficiency | Pooled efficiency | Fake rate | Fragmentation |
|---|---:|---:|---:|---:|---:|
| B0 fixed M2 | 0.41134 | 41.72% | 41.59% | 65.23% | 63.04% |
| B1 Phase 5 lookahead | 0.43156 | 43.52% | 43.40% | 63.49% | 61.08% |
| B2 geometry with fixed M2 | 0.43533 | 44.18% | 44.06% | 62.89% | 60.72% |
| B3 cached contextual recovery | 0.41567 | 42.04% | 41.91% | 64.95% | 62.71% |
| B4 irreversible multi-pass | 0.41789 | 42.72% | 42.58% | 64.20% | 63.27% |
| B4R reversible | 0.41710 | 42.57% | 42.44% | 65.63% | 64.92% |
| B5 tuned acceptance | 0.41710 | 42.57% | 42.44% | 65.63% | 64.92% |
| Geometry-short | 0.43199 | 43.68% | 43.56% | 63.38% | 61.19% |
| Learned seed | 0.42477 | 42.80% | 42.68% | 64.22% | 61.99% |

B1 confirmed the Phase 5 result with +0.02022 against B0, winning all four pairs. The descriptive event-paired bootstrap interval is +0.01924 to +0.02162. B2 improved B0 by +0.02399 across all four pairs while keeping the fixed M2 continuation rule. Against B1, B2 improved all four by a mean +0.00377 with interval +0.00278 to +0.00496. Geometry-short averaged +0.00043 against B1, with two wins and interval −0.00091 to +0.00209. B3 and learned seed each improved B0, and both trailed B1. These results concern four fresh development events only.

The input graph represented 19,427 truth particles with sufficient pure paths. The common retained decile represented 18,269. M2's B0 candidate pool averaged 2,923 qualifying particles, while B2 covered 3,089 and B1 covered 3,106. B2 selected a sufficient pure track for 2,238 particles per event versus 2,057 for B0. Particle coverage is a diagnostic for pure paths, and mixed paths can also satisfy strict double majority. B2 seed recall relative to all eligible adjacent links rose from 52.97% to 55.53%, while mean emitted candidates were essentially unchanged at about 286,000 per event. The false-first-link fraction fell from 61.88% to 58.85%. Low-pT macro efficiency increased from 18.47% to 20.64% for pT below 0.5 GeV. At production radius at least 2 mm it rose from 13.41% to 13.82%. [Event metrics](../results/phase6/event_metrics.csv) · [Seed ranks](../results/phase6/seed_ranks.csv) · [Paired summary](../results/phase6/summary.json)

## Cache, passes and acceptance

B3 and B3-uncached produced identical assignment files on all four events. The cache avoided 392,482 repeated evaluations out of 816,233 logical requests per event (48.08% hits) and allocated 20.93 MiB of score storage on average. In the first benchmark the median wall times were 6.20 and 6.18 s respectively. Feature and model evaluation costs fell, but cache lookup, graph preparation and hit selection remained in total latency. B2 has more seed inspection work than B0 but used less contextual computation than the B1 reference. B1's primary benchmark charged its geometry quota pass and an additional diagnostic seed-rank calculation. The standalone replay removes that diagnostic and keeps the actual quota cost. Python process working set was about 0.89 GiB and no GPU timing was measured.

In a separate rotating-order raw-to-assignment replay, B1 and B2 measured 7.387 and 5.824 s respectively, a 21.16% reduction. The two cache arms measured 5.918 and 5.944 s, a 0.44% reduction and below the frozen 5% gate. B3 candidate pools, original physical utilities, and assignments were identical with and without caching. The maximum absolute difference observed in the derived seed ranking score was 2.52e-9, consistent with batch-dependent numerical rounding and without a selected candidate change. All sixteen standalone time replays reproduced the recorded assignment hashes. [Standalone benchmark](../results/phase6/standalone_benchmark.csv)

B4 improved B3 by +0.00222 and reduced fake rate by 0.75 percentage points, with fragmentation increasing from 62.71% to 63.27%. The first pass accepted 2,721 tracks per event, including about 824 that failed strict double majority. Reversible selection replaced about 89 early assignments per event. It scored 0.00079 below irreversible B4 and increased fake rate to 65.63%. On exposed tuning events, two-hit utility cutoffs 0, 0.25 and 0.5 yielded mean scores 0.42201, 0.42010 and 0.41483 and fake rates 64.87%, 63.71% and 61.34%. The frozen tuning winner was zero. B5 reproduced B4R's reconstruction metrics. No thresholds were reselected on fresh events.

All forty reconstruction arms completed. The engineering aspirations of at least 0.50 barrel score, 50–60% efficiency and at most 50% fake rate remained unmet by TrackGraph. FASTrack ran independently, with full input and a separate four-layer-only adapter test. Its cell inputs and small smoke sample limit interpretation. [Benchmarks](../results/phase6/benchmark_metrics.csv) · [FASTRack](PHASE6_COMPETITOR_SMOKE_TEST.md) · [Gallery](FIGURES.md)

Debug and Release CTest passed 5/5 each. The ML environment passed 37/37 tests. The base Python environment passed 27 with ten ML-dependent skips. Assignment hashes, scores, figures, and gallery links were checked. The prior GitHub tree contained 40 published image blobs for Phases 0–5.
