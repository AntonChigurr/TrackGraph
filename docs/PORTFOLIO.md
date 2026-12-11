# TrackGraph portfolio

TrackGraph is a C++20 and Python scientific software project for reconstructing charged-particle tracks from simulated TrackML detector hits. It couples bounded graph and path algorithms to independent scoring and compares an append-only recovery pass with a pinned FASTrack baseline on consumer hardware.

## CV bullets

- Developed a C++20/Python reconstruction pipeline for simulated silicon pixel hits, including sparse graph construction, bounded trajectory following and deterministic hit ownership.
- Built reproducible TrackML benchmarks with frozen event splits, independent truth scoring, hashed artifacts and a pinned external FASTrack baseline.
- Quantified hybrid recovery on exposed development events, improving pixel score from 0.76980 to 0.82765 while documenting a 3.83 percentage-point fake-rate increase that failed the joint acceptance criterion.

## 60-second interview explanation

TrackGraph starts from a cloud of simulated silicon hits and builds a sparse, geometrically constrained candidate graph. It follows a small number of candidate trajectories and assigns each hit to at most one track. I used independent scoring to test where reconstruction loses viable paths and measured CPU time, candidate work and memory. The strongest standalone reference was FASTrack. I evaluated an append-only hybrid that used its unassigned hits and recovered additional particles. On two previously exposed events the physics-filtered hybrid raised pixel score by 0.05785, with a 3.83-point fake-rate increase. That exceeded the predefined fake-rate allowance, and the remaining holdouts stayed sealed. The released project preserves the implementation, reproducibility evidence and negative results.

## Technical interview

Explain exact indexed-versus-brute graph comparisons before discussing learned continuation. The native graph and selector own the hot loops, while Python orchestrates models, experiment provenance and evaluation. Describe how graph recall, pure path coverage and assignment quality isolate different bottlenecks. Compare the equal-width geometry control with the topology model and explain why the stronger control changes the conclusion. Discuss the gap between candidates that maximize a surrogate path utility and tracks that maximize the independent physics score.

For FASTrack, explain the dense hit-ID mapping, external native process, dummy label handling and fixed denominator. Explain why append-only ownership guarantees weakly increasing score but allows worse fake rate. Discuss which resource measurements include process and file overhead and why 12.07% repeated wall overhead applies to the measured five-hit arm. Report development event exposure and the sealed partitions when asked about generalization.

## Relevance to CERN and scientific computing

The project demonstrates scientific C++ and Python integration, graph workloads under explicit memory and runtime bounds, geometry-aware pattern recognition, comparisons against independent detector software, and traceable validation procedures. Its evidence comes from simulation with regional scores and conditional operating points. The technical report records established prior art and the failed acceptance gates. [Report](../report/TrackGraph_Technical_Report.pdf) · [Evidence](FINAL_RESEARCH_CONCLUSIONS.md)
