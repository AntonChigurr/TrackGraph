# Final research conclusions

| Decision | Outcome |
|---|---|
| Engineering | **COMPLETE** |
| Complementarity | **CONFIRMED** on exposed development events |
| Hybrid reconstruction | **FAIL** under the joint prespecified criterion |
| Resource efficiency | **PASS** for the measured conservative hybrid |
| Scientific novelty | **PRIOR_ART_OVERLAP** |
| Independent validation | **NOT PERFORMED** |

On the two exposed Phase 9 tuning events, 1,828 of 15,573 eligible particles matched TrackGraph alone. Of those, 1,715 retained a strict majority of free hits after FASTrack and 1,339 had a pure qualifying path in the residual graph. The physics-filtered hybrid reached 0.82765 pixel score and 80.73% macro efficiency versus FASTrack's 0.76980 and 70.76%. Its 10.06% fake rate exceeded FASTrack's 6.23% by 3.83 points. The conservative five-hit variant gained 0.00185 score with a 0.13-point fake increase and 12.07% repeated median wall overhead. No arm met the joint acceptance criteria. [Frozen protocol](../experiments/phase9/protocol.md) · [Experiment](PHASE9_EXPERIMENT_REPORT.md)

## Mathematical results and scope

| Result | Assumptions and limitations |
|---|---|
| **3-cut dual face count.** For a simple triangle-free graph, the ordinary Euler characteristic is n − choose(n,2) + sum over vertices of choose(degree,2) − C₄. | The Alexander dual admits sets containing no disconnected triple. Allowed triples are two-edge paths, allowed four-sets are induced 4-cycles, and five-sets are impossible by counting triple-edge incidences modulo three. This project derivation gives no tracking-performance guarantee. [Proof](CUT_COMPLEX_MATHEMATICAL_BRIDGE.md) |
| **Helical reference geometry.** Uniform axial field and negligible material effects yield a transverse circle and a linear relation between longitudinal position and transverse arc length. | Standard physics. Chord slopes, finite-hit fits and residuals are proxies. Scattering, energy loss, missing measurements and nonuniform field limit the approximation. [Geometry](PHYSICS_AND_GEOMETRY.md) |
| **Disjoint additive path optimization.** Optional integral unit-capacity flow on a split-node DAG is equivalent to additive disjoint path selection with initiation and termination costs. | Standard network-flow construction. A strictly positive singleton cost excludes singleton tracks. Exactness applies to integer-rounded additive costs and the bounded region. Prefix-dependent scores and longer minimum lengths do not follow from this construction. [Flow](PHASE3_MIN_COST_FLOW.md) |
| **Nonadditive paths and conflicts.** Binary set packing models a fixed pool of paths with arbitrary utilities and one owner per hit. | Exactness depends on solver optimality and applies only to that pool. Higher utility can lower physical score. Sparse incidence counts shared-hit witnesses with multiplicity. [Packing](PHASE3_CONFLICT_OPTIMIZATION.md) |
| **Independent prefix budgeting.** The largest available nonnegative marginal is optimal at unit cost for independent chains with nonincreasing additive marginal gains and an at-most budget. | Greedy exchange/counting argument. Variable costs, increasing gains, shared hits and candidate interactions invalidate the guarantee. Fixed-set coverage is submodular, which does not transfer to the coupled tracker. [Proof and counterexamples](PHASE5_MATHEMATICAL_ANALYSIS.md) |
| **Append-only score monotonicity.** A valid disjoint append preserves existing double-majority matches and can only add nonnegative hit weight. | Fixed hit population, unchanged baseline tracks and strict majorities. New tracks can worsen fake rate, fragmentation or runtime. This property explains the limited value of score gain alone. [Derivation](PHASE9_HYBRID_RECONSTRUCTION.md) |

## Limits of the engineering evidence

Topology failed against the stronger geometry control. More accurate edge ranking did not reliably improve final assignment. The learned allocator missed its primary objective and isolated cache reuse barely changed wall time. Standalone pixel tracking remained behind FASTrack, particularly in endcap reconstruction. The final hybrid exposed a recovery opportunity while retaining a precision trade-off. Iterative tracking, residual hit removal, geometric following and ambiguity resolution have established precedents. [Prior art](PHASE9_PRIOR_ART.md) · [Technical report](../report/TrackGraph_Technical_Report.pdf)

All final hybrid comparisons are conditional on exposed simulations and this benchmark setup. The two unused development events and the initial validation and locked partitions remained sealed. No deployment or collider-data performance is established.
