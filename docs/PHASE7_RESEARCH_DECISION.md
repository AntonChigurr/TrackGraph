# Phase 7 research decision

**Engineering: COMPLETE. Competitive benchmark: EXECUTED. Research target: NOT MET. Novelty: PRIOR_ART_OVERLAP.**

A deterministic and truth-free pixel pipeline now reconstructs variable-length tracks on the barrel and both endcaps. The strongest frozen TrackGraph choice is P0. On four fresh events it reached pixel score 0.42915, with a remaining mean FASTrack gap of 0.34935. Preserve the lower P1 and P2 scores and the partial recovery from contextual P3. Expanding an oracle edge graph did not improve the emitted or selected paths.

The endcap-only efficiency gap, low completeness and high fragmentation warrant a stronger extension and track assembly model. The largest observed discrepancy is downstream of the adjacent graph windows. P0 achieved high topology-relative edge recall, yet its pure pool lost roughly one fifth of the graph-oracle particles. The score and fragmentation gap continued through conflict selection. FASTrack provides existing techniques for hypothesis refinement, fitting and clone rejection. The current evidence does not establish a new mechanism.

For a later approved phase, prioritize a bounded endcap extension policy with full-prefix residuals, alternative hypotheses, and paired clone suppression. Use the same FASTrack regions and separate cell observability. Add independently measured barrel-to-disk intersection and hole diagnostics before further detector expansion. The current architecture is a bounded feasibility baseline for the complete pixel detector. Four development and both original holdout partitions remain reserved. [Report](PHASE7_EXPERIMENT_REPORT.md)
