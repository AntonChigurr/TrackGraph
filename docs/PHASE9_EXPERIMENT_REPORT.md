# Phase 9 experiment report

## Reproduction and gates

The Phase 8 checkpoint is the starting point. Two exposed tuning events from Phase 8 provided exact P2 assignment replay and a repeated pinned FASTrack run with the same native output hashes. Two earlier events provided separate exploratory overlap diagnostics. The initial structural gate passed. The executable tuning gate required absolute mean pixel gain of at least 0.005, positive gain on both cases, inclusive fake-rate increase at most one percentage point, macro efficiency loss at most 0.001, and median repeated wall overhead at most 25%. None of the tested arms satisfied all gates. The original validation and locked sets and the two remaining untouched development events stayed closed. [Protocol](../experiments/phase9/protocol.md) · [Structural audit](../results/phase9/structural_gate.json)

```powershell
$env:PYTHONPATH='python'
.venv-ml/Scripts/python -m trackgraph.phase9_audit
.venv-ml/Scripts/python -m trackgraph.phase9 tune
.venv-ml/Scripts/python -m trackgraph.phase9 standalone --event event000001012 --arm H2-L5
.venv-ml/Scripts/python -m experiments.phase9.recovery_details
.venv-ml/Scripts/python -m trackgraph.phase9_figures
```

## Exposed results

| Arm | Pixel score | Macro efficiency | Pooled efficiency | Fake rate | Fragmentation | New matched particles | Added fake tracks |
|---|---:|---:|---:|---:|---:|---:|---:|
| H0 FASTrack | 0.76980 | 70.76% | 70.77% | 6.23% | 4.44% | 0 | 0 |
| H1 residual P2 | 0.83081 | 81.91% | 81.91% | 21.04% | 20.51% | 1,735 | 2,665 |
| H2-L4 four-hit minimum | 0.81804 | 78.94% | 78.95% | 10.70% | 11.56% | 1,274 | 739 |
| H2-L5 five-hit minimum | 0.77165 | 71.02% | 71.03% | 6.36% | 4.62% | 40 | 19 |
| H3-Q0.35 strict residual gate | 0.82765 | 80.73% | 80.74% | 10.06% | 9.67% | 1,552 | 673 |
| H4 simpler local follower | 0.82569 | 80.79% | 80.79% | 21.48% | 20.17% | 1,561 | 2,708 |

The last two columns pool counts across the two exposed events. H1 scored +0.05842 and +0.06361. Of its 1,735 additional matches, 1,271 were among the original TrackGraph-only particles and 464 were missed by both standalone methods. The high-pT count grew from 1,171 to 1,345 of 1,487, low-pT from 5,628 to 6,674 of 8,816, and endcap-only from 3,198 to 3,215 of 3,492. The unfiltered method added 1.54 fake tracks per recovered particle. It increased fake rate by 14.80 percentage points.

H3-Q0.35 improved score by 0.05785, with 0.43 additional false tracks per recovered particle and an inclusive fake-rate cost of 3.83 percentage points. H2-L5 was the best score under the fake-rate gate, with improvements of +0.00225 and +0.00145. Its matched purity and completeness were 98.88% and 97.59%, compared with baseline 98.93% and 97.67%. It recovered nine particles in the reference high-pT stratum. The H1 duplicate rate rose from 0.08% to 1.55%, and mean assigned-hit coverage rose from 76.24% to 88.63%. Neither union-based oracle nor score monotonicity resolves the observed means–precision trade-off. [Event metrics](../results/phase9/event_metrics.csv) · [Profiles and plots](FIGURES.md#phase-9--hybrid-recovery)

## Resource scope and confirmation boundary

Per-arm latency includes FASTrack input conversion, WSL process, output normalization, residual extraction and scoring, native greedy selection, and merged assignment serialization. FASTrack median first-process and repeated wall times were 4.56 and 2.33 s, with about 0.26 s of native tracking in the repeat. The diagnostic H2-L5 repeated median was 2.61 s, adding 0.28 s and 12.07% overhead. A separate single-arm run measured 2.70 s directly and reproduced the stored hybrid assignment. Windows Python process working set was roughly 0.61 GiB, and FASTrack RSS roughly 137 MiB. Memory values describe separate processes rather than summed system use. No fresh evaluation values are reported because the executable gate failed. No assignment replacement or new neural training was warranted by the confirmed residual opportunity and the measured acceptance trade-off. [Timing data](../results/phase9/benchmark_metrics.csv) · [Manifest](../results/phase9/manifest.json)
