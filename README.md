# TrackGraph

**Resource-efficient charged-particle tracking and hybrid recovery on consumer hardware.** TrackGraph reconstructs groups of silicon detector hits from simulated TrackML collisions. Its experiments measure where recoverable trajectories are lost and how graph construction, path search and ambiguity resolution trade reconstruction quality for CPU time and memory.

[Technical report (PDF)](report/TrackGraph_Technical_Report.pdf) · [Report sources and evidence](docs/FINAL_TECHNICAL_REPORT.md) · [Reproduce](docs/REPRODUCIBILITY.md) · [Architecture](docs/ARCHITECTURE.md) · [Research conclusions](docs/FINAL_RESEARCH_CONCLUSIONS.md) · [Figure gallery](docs/FIGURES.md)

## Reconstruction pipeline

1. **Geometry and graph construction.** C++20 tools ingest measured hit positions and detector metadata, order candidate doublets, and apply bounded geometric windows. Indexed and brute-force implementations provide an exact comparison under common cuts.
2. **Physical track building.** Bounded continuation search combines transverse circle and longitudinal line compatibility with deterministic hit ownership. The full pixel pipeline covers the barrel and both endcaps in TrackML volumes 7–9.
3. **Contextual machine learning.** Separate restricted-barrel experiments compare learned continuation ranking with conventional geometry under measured candidate budgets. The released pixel hybrid uses geometry-based following.
4. **Hybrid recovery.** The benchmark normalizes pinned FASTrack output, freezes its assigned hits, and runs TrackGraph only on free hits. Independent scoring uses truth after reconstruction.

## Results

On two previously exposed development events, the physics-filtered hybrid recovered 1,552 additional matched particles and added 673 fake tracks. The score improved by 0.05785, while the fake rate increased by 3.83 percentage points.

| Phase 9 arm | Pixel score | Macro efficiency | Fake rate |
|---|---:|---:|---:|
| FASTrack | 0.76980 | 70.76% | 6.23% |
| Physics-filtered hybrid H3-Q0.35 | 0.82765 | 80.73% | 10.06% |
| Conservative five-hit hybrid H2-L5 | 0.77165 | 71.02% | 6.36% |

The hybrid **failed** the joint prespecified criterion. H3 exceeded the allowed one-point fake-rate increase. H2-L5 stayed within that limit and incurred 12.07% median repeated wall overhead, while its +0.00185 score gain fell below +0.005. Independent validation was not performed. [Hybrid report](docs/PHASE9_EXPERIMENT_REPORT.md)

Earlier work found that sparse topology did not beat a matched conventional control. Contextual ranking improved the restricted-barrel baseline by 0.02406, of which geometry captured 0.02069. Standalone pixel tracking remained well behind FASTrack, with Phase 8 P2 reaching 0.45646 versus 0.76980 on its own two-event confirmation pair. [Topology](docs/PHASE1_ABLATION_REPORT.md) · [Contextual ranking](docs/PHASE4_EXPERIMENT_REPORT.md) · [Pixel tracking](docs/PHASE8_EXPERIMENT_REPORT.md)

## Scientific figures

![Aggregate trajectories from actual TrackGraph reconstructions and matched truth](results/phase7/figures/crossing_trajectories.png)

Aggregate crossing profiles from simulated pixel events. The track curves derive from reconstructed or truth-associated hit sequences.

![Hybrid score, fake rate, and incremental true and false tracks](results/phase9/figures/acceptance_tradeoffs.png)

The hybrid score–fake-rate trade-off on the exposed Phase 9 pair. See the [momentum strata and timing measurements](results/phase9/figures/physics_and_runtime.png) and the [full figure gallery](docs/FIGURES.md).

## Build and reproduce

Use Windows x64, Visual Studio 2026 with the C++ desktop workload, CMake, and Python 3.14. Run in PowerShell with CMake and CTest on PATH, or use their full paths from the Visual Studio installation.

```powershell
py -3.14 -m venv .venv
.venv/Scripts/python -m pip install --only-binary=:all: -r requirements.txt
cmake --preset windows-msvc
cmake --build --preset windows-release
ctest --preset windows-release
$env:PYTHONPATH = 'python'
.venv/Scripts/python -m unittest discover -s tests/python
```

Native reconstruction and the baseline tests run on CPU. The measured host used a Ryzen 7 7840HS and 16 GB RAM. The optional ML tests and historical CUDA replay used PyTorch and an RTX 4050 Laptop GPU with 6 GB VRAM. FASTrack replay uses WSL Ubuntu x86-64. [Environment, data acquisition, provenance and replay](docs/REPRODUCIBILITY.md)

## Scope and licensing

The measurements use simulated TrackML data and restrict evaluation to particular detector regions and development events. FASTrack also uses cell measurements and its own detector tables. Timing depends on the Windows/WSL setup. The two remaining development events and the original validation and locked sets were kept sealed. The release establishes an engineering baseline and documents overlap with prior tracking work. It makes no state-of-the-art claim.

TrackGraph is [MIT-licensed](LICENSE). TrackML inputs are available from the organizers under their [competition terms](https://www.kaggle.com/competitions/trackml-particle-identification/rules). The repository distributes aggregate results and figures, without the event archives, processed events or model weights. [Citation](CITATION.cff) · [Changelog](CHANGELOG.md) · [Portfolio summary](docs/PORTFOLIO.md)
