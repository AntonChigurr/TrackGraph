# Phase 8 experiment report

## Reproduction and frozen selection

Original development, validation and locked sets remain intact. Treat the first 56 development events as previously exposed. Reproduce P0 on two of those, tune on two older events, and conduct a separate exploratory comparison on two additional exposed events. Confirm the tuning-selected configuration on two fresh IDs. The last two development IDs remain unused. The strongest exposed tuning score was P2 at 0.45939, versus P0 at 0.43963 and beam three at 0.45866. The two fresh events were opened after freezing that choice and the protocol.

Build the C++ `trackgraph_pixel_select` executable in Release alongside the existing pixel graph. Use the existing ML Python environment from the repository root.

```powershell
$env:PYTHONPATH='python'
.venv-ml/Scripts/python -m trackgraph.phase8 tune
.venv-ml/Scripts/python -m trackgraph.phase8 evaluate
.venv-ml/Scripts/python -m experiments.phase8.competitor
.venv-ml/Scripts/python -m experiments.phase8.diagnose
.venv-ml/Scripts/python -m experiments.phase8.sensitivity
.venv-ml/Scripts/python -m trackgraph.phase8 standalone --event event000001012 --arm P2
.venv-ml/Scripts/python -m trackgraph.phase8_figures
```

[Protocol](../experiments/phase8/protocol.md) · [Replay evidence](../results/phase8/replay.json) · [Manifest](../results/phase8/manifest.json)

## Two fresh pixel events

| Configuration | Pixel score | Macro efficiency | Fake rate | Duplicate rate | Fragmentation | Median CPU wall |
|---|---:|---:|---:|---:|---:|---:|
| P0 exact Phase 7 | 0.43537 | 56.14% | 62.41% | 29.48% | 61.08% | 2.73 s |
| P1 full-prefix, width 1 | 0.44633 | 57.88% | 61.24% | 29.40% | 59.42% | 1.93 s |
| P2 full-prefix, width 2 | 0.45646 | 59.83% | 58.13% | 28.00% | 58.05% | 2.41 s |
| Beam width 3 | 0.45729 | 59.95% | 57.53% | 27.49% | 57.29% | 2.58 s |
| P3 and completion control | 0.45646 | 59.83% | 58.13% | 28.00% | 58.05% | separate rows |
| P4 acceptance and deduplication | 0.45465 | 59.27% | 47.34% | 21.57% | 42.26% | 2.76 s |
| FASTrack, pixel-only input | 0.76980 | 70.76% | 6.23% | 0.08% | 4.45% | 1.89 s WSL repeat |

P2 improved both pairs by +0.02100 and +0.02117. Its average gain of +0.02109 missed the predefined +0.025 score threshold even though runtime and fake-rate requirements were satisfied. The remaining mean FASTrack gap is 0.31334. Beam three was marginally ahead of P2 on confirmation, but the primary configuration stayed frozen. P2 pooled efficiency was 59.85%, matched-track purity 97.30% and completeness 76.28%. FASTrack reached pooled 70.77%, purity 98.93% and completeness 97.67%. P4 reduced fake rate 10.79 percentage points and fragmentation 15.79 points relative to P2 while losing 0.00181 pixel score. Exact deduplication found no identical paths. The frozen P4 penalty effectively eliminated all two-hit tracks because it exceeded their highest possible positive utility. P2 accepted approximately 2,351 two-hit tracks per event and about 2,318 were fake under strict matching. P4 is therefore an exclusion diagnostic. The corrected smaller penalties were investigated on exposed events only.

The frozen stitch and completion arms produced zero compatible proposals and no metric gain. A wider 230 mm and 48-neighbor sensitivity on the two exposed tuning events also yielded zero. The frozen 65 mm radius is smaller than adjacent disk separation, and the endpoint-neighbor scheme can miss plausible partners even when widened. The tests show the operation can join compatible straight fragments. The event results give no evidence of useful real fragment recovery under these proposal and score rules. All fresh arms completed within hard limits. No cell-informed branch or new neural model was added. [Event results](../results/phase8/event_metrics.csv) · [Stitch sensitivity](../results/phase8/sensitivity.json)

## Physics strata and time

Endcap-only pooled efficiency was 41.78% for P0, 42.35% for P2 and 91.58% for FASTrack. P2 reached 58.11% barrel-only, 80.63% crossing, 48.61% below 0.5 GeV, and 22.57% for displaced particles. FASTrack reached 55.09%, 87.13%, 63.84% and 35.25% on those strata. The selected pT at least 1 GeV, absolute eta below 2.5 and at least three pixel hits stratum contained 1,487 particles. P0 matched 1,244, P2 matched 1,262 and FASTrack matched 1,171. For P2 versus FASTrack this is 84.87% versus 78.75%, with matched track purity and completeness still favoring FASTrack on both events. This repeats the earlier selected-population observation on two more events. Fake rate remains inclusive because unmatched tracks cannot be assigned truth momentum. [Physics diagnostics](../results/phase8/sensitivity.json)

P0 and P2 generated median 248,043 and 341,603 candidates, respectively. Requests were 1.43M and 1.78M. P2 prefix fits took 0.48 s median and the complete native selector step 0.082 s. In identical-pool timing on four exposed events, native greedy including file and process overhead averaged 0.093 s against 1.076 s Python and reproduced every mask. A common measured graph/extension/serialization charge plus each selector took 1.87 s versus 2.85 s on average. On fresh events the observed real P2 median was 2.41 s versus 2.73 s P0. Standalone P2 on one confirmation event reproduced the assignment hash in 2.54 s. Python process working set was about 0.74 GiB in the paired run and 0.62 GiB in that standalone run.

FASTRack pixel raw adapter plus WSL process wall took 1.93 s first and 1.89 s repeat, with separate 0.48 s one-time remapping preparation. The repeat core was 0.26 s and its process RSS about 137 MiB. Times are current laptop measurements with distinct environment scopes. No GPU timing is claimed. [Runtime](../results/phase8/benchmark_metrics.csv) · [Native selector profile](../results/phase8/failure_diagnostics.json) · [FASTRack timings](../results/phase8/competitor_benchmark.csv)
