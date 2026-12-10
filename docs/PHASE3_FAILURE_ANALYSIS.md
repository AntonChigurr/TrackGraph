# Phase 3 failure analysis

The frozen Phase 2 operating point was replayed on already exposed event000001062. Its assignment SHA-256 and every independent barrel metric matched the Phase 2 record. The Phase 2 findings remain intact. On the ten fresh events, high edge recall persisted but the retained graph was highly ambiguous.

| Diagnostic on the fresh events | Event macro mean |
|---|---:|
| False retained continuations | 93.61% |
| Source hits with more than one retained successor | 18,649 |
| Source hits with both true and false successors | 14,995 |
| Mixed sources where the highest false edge outranks the highest true edge | 69.07% |
| Event median best-true minus best-false logit at mixed sources | −0.206 |
| Retained edges incident to at least one noise hit | 36,958 |
| B0 paths with a false first link | 82.51% |
| B0 first-quarter selections with a false first link | 76.96% |
| Naive sigmoid Brier score on retained edges | 0.5622 |

The balanced Phase 1 training logits are ranking scores. Applying a sigmoid without calibration on this selected sample is strongly misleading. The JSON records edge calibration bins and separate true and false median logits by transition. The raw scores shape the earliest choices: a false first link is already common in the first quartile of B0 extraction. Best physics-scored pure candidates on mixed candidate starts had an average event-median advantage of 0.246 utility units. This conditional comparison covers starts where both pure and mixed candidates were present.

The retained graph had 183,107 pure two-hit paths, 130,351 pure three-hit paths and 71,736 pure four-hit paths. With the three-continuation cap those counts fell to 105,724, 58,886 and 23,418. The pooled feasible-particle count fell from 47,074 in the retained graph to 27,582 before the physics score and 27,258 at positive utility. These are diagnostic losses from observable ranking and utility thresholds. All physics metrics keep the same 57,187-particle denominator. Full-path hit sets are still highly contested in the reduced pool.

## Attribution

Switching from the B0 additive score to B1 on the same solver adds only 0.00026 macro barrel score. Exact flow on the same rounded regional objective improves the objective on every region and lowers the mean restricted score. On the shared full-event physics pool, local repair also raises its mathematical score but does not raise macro barrel score. Greedy optimization is a provable mathematical limitation. For these scores and regions, its removal alone does not restore physical tracks.

B3 changes both the candidate support and its score; the fresh B0→B3 jump cannot identify those two effects separately. A post-run diagnostic on previously exposed events 1080 and 1062 held the pool and greedy selection fixed. Adding the tuned physical penalty raised barrel score from 0.19373 to 0.36104 and from 0.24955 to 0.41896 respectively; the number of emitted four-hit tracks fell from 3,452 to 1,804 and from 2,058 to 1,048. Varying only the additive continuation bonus between 0.05 and 0.15 at the old 0.06 penalty changed barrel score by less than 0.00032 on both. These two events were available for tuning and are supporting diagnostics. They did not alter the frozen choices or the fresh-event comparisons. Taken together, objective quality and physical discriminants are the leading bottlenecks, with candidate truncation and shared-hit optimization separate limitations.

[Failure diagnostics](../results/phase3/optimization_diagnostics.csv) · [Exposed-only tests](../results/phase3/exposed_diagnostics.json)
