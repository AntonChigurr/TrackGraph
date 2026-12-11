# TrackGraph: Resource-Efficient Charged Particle Track Reconstruction and Hybrid Recovery on Consumer Hardware

The six-page English technical research report documents the measured reconstruction pipeline, mathematical scope, related work, negative results and final acceptance decision. It is a software release report without peer review.

[Read the compiled PDF](../report/TrackGraph_Technical_Report.pdf) · [LaTeX source](../report/main.tex) · [Bibliography](../report/references.bib)

## Evidence for the main results

| Topic | Primary project evidence |
|---|---|
| Geometry, topology and graph construction | [Phase 0 benchmark](PHASE0_EXPERIMENT_REPORT.md), [Phase 1 ablation](PHASE1_ABLATION_REPORT.md), [cut-complex derivation](CUT_COMPLEX_MATHEMATICAL_BRIDGE.md) |
| Physical path scoring and assignment | [Phase 2](PHASE2_EXPERIMENT_REPORT.md), [Phase 3](PHASE3_EXPERIMENT_REPORT.md) |
| Contextual ML, allocation and costs | [Phase 4](PHASE4_EXPERIMENT_REPORT.md), [Phase 5](PHASE5_EXPERIMENT_REPORT.md), [Phase 6](PHASE6_EXPERIMENT_REPORT.md) |
| Pixel following and FASTrack | [Phase 7](PHASE7_EXPERIMENT_REPORT.md), [Phase 8](PHASE8_EXPERIMENT_REPORT.md), [common competitor benchmark](PHASE7_COMPETITOR_BENCHMARK.md) |
| Append-only recovery and acceptance | [Phase 9](PHASE9_EXPERIMENT_REPORT.md), [frozen protocol](../experiments/phase9/protocol.md), [result manifest](../results/phase9/manifest.json) |

FASTRack scored 0.76980 with 70.76% macro efficiency and 6.23% fakes. The physics-filtered hybrid scored 0.82765 with 80.73% macro efficiency and 10.06% fakes on the same two previously exposed events. The fake-rate increase exceeded the prespecified allowance. The conservative hybrid passed the measured resource gate but fell below the required score improvement. [Final conclusions and mathematical scope](FINAL_RESEARCH_CONCLUSIONS.md)

## Build the report

From the repository root, use Tectonic 0.17.0 with its standard bundle. The initial build may need network access for the bundle. No event data, model weights or application dependencies enter the PDF build.

```powershell
Push-Location report
try {
    tectonic --outdir . main.tex
    if ($LASTEXITCODE) { throw 'LaTeX build failed' }
    Move-Item -Force main.pdf TrackGraph_Technical_Report.pdf
} finally {
    Pop-Location
}
```
