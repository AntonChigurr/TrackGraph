# TrackGraph scientific figures

These figures summarize experiments on simulated TrackML collisions. The Kaggle listing puts dataset use under its competition rules. The new gallery uses derived aggregate measurements. Per-hit coordinates, truth exports and reconstructed hit assignments stay local. Plots of Phase 5 trajectories use medians and interquartile ranges across reconstructed tracks. Historical figures remain at their original checkpoint locations. [TrackML data and terms](https://www.kaggle.com/competitions/trackml-particle-identification/data) · [TrackML organizers](https://sites.google.com/site/trackmlparticle/dataset)

## Selected release figures

- [Reconstructed pixel trajectories](../results/phase7/figures/crossing_trajectories.png)
- [Standalone FASTrack and TrackGraph comparison](../results/phase7/figures/benchmark_and_coverage.png)
- [Hybrid score and fake-rate trade-off](../results/phase9/figures/acceptance_tradeoffs.png)
- [Physics strata and repeated wall time](../results/phase9/figures/physics_and_runtime.png)

The release audit checked all 80 published PNG and SVG files against the historical manifests or their matching local originals. See the [verification scope](REPRODUCIBILITY.md#release-verification-and-data-boundaries).

## Phase 0 — Graph construction

- [Recall versus purity (PNG)](figures/phase0/recall_purity.png) · [SVG](figures/phase0/recall_purity.svg)
- [Construction runtime (PNG)](figures/phase0/runtime.png) · [SVG](figures/phase0/runtime.svg)

## Phase 1 — Geometry and topology

- [Feature ablation (PNG)](figures/phase1/ablation.png) · [SVG](figures/phase1/ablation.svg)
- [Connectivity across budgets (PNG)](figures/phase1/connectivity_budget.png) · [SVG](figures/phase1/connectivity_budget.svg)

## Phase 2 — Track assembly

- [Efficiency versus pT (PNG)](figures/phase2/efficiency_pt.png) · [SVG](figures/phase2/efficiency_pt.svg)
- [Fake rate across budgets (PNG)](figures/phase2/fake_budget.png) · [SVG](figures/phase2/fake_budget.svg)

## Phase 3 — Physical scoring

- [Barrel score (PNG)](figures/phase3/barrel_score.png) · [SVG](figures/phase3/barrel_score.svg)
- [Optimization objective versus score (PNG)](figures/phase3/objective_vs_score.png) · [SVG](figures/phase3/objective_vs_score.svg)

## Phase 4 — Contextual continuation

- [Continuation ranking (PNG)](../results/phase4/figures/continuation_ranks.png) · [SVG](../results/phase4/figures/continuation_ranks.svg)
- [Ablation and compute (PNG)](../results/phase4/figures/ablation_and_cost.png) · [SVG](../results/phase4/figures/ablation_and_cost.svg)

## Phase 5 — Budget allocation

- [Recovery and score versus budget (PNG)](../results/phase5/figures/recovery_budget.png) · [SVG](../results/phase5/figures/recovery_budget.svg)
- [Score, latency and fake-rate trade-offs (PNG)](../results/phase5/figures/quality_and_cost.png) · [SVG](../results/phase5/figures/quality_and_cost.svg)
- [Fixed and adaptive branching, redundancy (PNG)](../results/phase5/figures/branching_and_redundancy.png) · [SVG](../results/phase5/figures/branching_and_redundancy.svg)
- [Seed recovery and memory (PNG)](../results/phase5/figures/seed_and_memory.png) · [SVG](../results/phase5/figures/seed_and_memory.svg)
- [Empirical normalized residuals (PNG)](../results/phase5/figures/normalized_residuals.png) · [SVG](../results/phase5/figures/normalized_residuals.svg)
- [Aggregate reconstructed XY and RZ profiles (PNG)](../results/phase5/figures/trajectory_profiles.png) · [SVG](../results/phase5/figures/trajectory_profiles.svg)

## Phase 6 — Seed recovery and multi-pass selection

- [Seed and pure-path recovery (PNG)](../results/phase6/figures/seed_and_path_recovery.png) · [SVG](../results/phase6/figures/seed_and_path_recovery.svg)
- [Initial-segment ranks (PNG)](../results/phase6/figures/seed_ranks.png) · [SVG](../results/phase6/figures/seed_ranks.svg)
- [Cache and runtime breakdown (PNG)](../results/phase6/figures/cache_and_runtime.png) · [SVG](../results/phase6/figures/cache_and_runtime.svg)
- [Score and latency, efficiency and fakes (PNG)](../results/phase6/figures/quality_and_cost.png) · [SVG](../results/phase6/figures/quality_and_cost.svg)
- [Low momentum and acceptance (PNG)](../results/phase6/figures/physics_and_acceptance.png) · [SVG](../results/phase6/figures/physics_and_acceptance.svg)
- [Aggregate reconstructed XY and RZ profiles (PNG)](../results/phase6/figures/reconstructed_profiles.png) · [SVG](../results/phase6/figures/reconstructed_profiles.svg)

## Phase 7 — Full pixel detector

- [Pixel geometry (PNG)](../results/phase7/figures/pixel_geometry.png) · [SVG](../results/phase7/figures/pixel_geometry.svg)
- [FASTRack comparison and path coverage (PNG)](../results/phase7/figures/benchmark_and_coverage.png) · [SVG](../results/phase7/figures/benchmark_and_coverage.svg)
- [Missing-layer and cell ablations (PNG)](../results/phase7/figures/ablation.png) · [SVG](../results/phase7/figures/ablation.svg)
- [Momentum and pseudorapidity (PNG)](../results/phase7/figures/physics_strata.png) · [SVG](../results/phase7/figures/physics_strata.svg)
- [Aggregate truth and reconstructed crossing profiles (PNG)](../results/phase7/figures/crossing_trajectories.png) · [SVG](../results/phase7/figures/crossing_trajectories.svg)
- [Runtime, memory and quality (PNG)](../results/phase7/figures/resources_and_quality.png) · [SVG](../results/phase7/figures/resources_and_quality.svg)

## Phase 8 — Full-prefix track following

- [Pixel score, efficiency and fragmentation (PNG)](../results/phase8/figures/score_efficiency_fragmentation.png) · [SVG](../results/phase8/figures/score_efficiency_fragmentation.svg)
- [Fake-rate trade-off and physics strata (PNG)](../results/phase8/figures/tradeoffs_and_strata.png) · [SVG](../results/phase8/figures/tradeoffs_and_strata.svg)
- [Runtime, memory and loss stages (PNG)](../results/phase8/figures/runtime_and_failure_stages.png) · [SVG](../results/phase8/figures/runtime_and_failure_stages.svg)
- [Endcap track profiles and prediction residuals (PNG)](../results/phase8/figures/endcap_profiles_and_residuals.png) · [SVG](../results/phase8/figures/endcap_profiles_and_residuals.svg)

## Phase 9 — Hybrid recovery

- [Standalone overlap and residual-path opportunity (PNG)](../results/phase9/figures/overlap_and_residual.png) · [SVG](../results/phase9/figures/overlap_and_residual.svg)
- [Threshold trade-offs and additional true/false tracks (PNG)](../results/phase9/figures/acceptance_tradeoffs.png) · [SVG](../results/phase9/figures/acceptance_tradeoffs.svg)
- [Physics strata and repeated wall time (PNG)](../results/phase9/figures/physics_and_runtime.png) · [SVG](../results/phase9/figures/physics_and_runtime.svg)
- [Aggregate recovered trajectory profiles (PNG)](../results/phase9/figures/recovered_profiles.png) · [SVG](../results/phase9/figures/recovered_profiles.svg)
