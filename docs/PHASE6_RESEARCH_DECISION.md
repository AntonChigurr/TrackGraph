# Phase 6 research decision

| Decision | Outcome |
|---|---|
| Engineering | COMPLETE |
| Seed recovery | PROMISING |
| Resource efficiency | PASS for B2 against the accepted B1 lookahead. FAIL for caching as an isolated end-to-end latency intervention |
| External competitor | EXECUTED |
| Novelty | PRIOR_ART_OVERLAP |

The exact Phase 5 lookahead improved the fixed M2 baseline on all four fresh events. B2, geometric seed confirmation followed by fixed M2, improved the accepted lookahead by 0.00377 on average with four positive pairs. Its independent measured median raw-to-assignment time was 21.16% lower, meeting the frozen reduced-cost criterion. Its score gain was smaller than the +0.01 improvement criterion. Working-set and timing results apply to the observed laptop runs and four internal events.

The score cache preserved all measured assignments and removed 48.08% of context evaluations from B3. It achieved only 0.44% median wall improvement in the independent replay, below the 5% criterion. Preserve the negative runtime result. Irreversible multi-pass improved B3 slightly and reduced fakes. Reversible exchange traded off physical performance, while the tuning-selected two-hit cutoff was zero. Keep B2 and the simpler geometry-short control as the main candidates rather than promoting the multi-pass variant.

Triplet confirmation, confidence-based selection, iterative tracking and cache reuse have clear precedent. No meaningful novel mechanism emerged. A later approved phase should begin with the exposed-event full-pixel adjacency study and retain FASTrack as a local reference. Use comparable hit and cell observability where possible. Validate cross-volume transitions and allowed missing layers before training for the larger topology. [Experiment](PHASE6_EXPERIMENT_REPORT.md) · [Detector plan](PHASE6_DETECTOR_EXPANSION_PLAN.md)
