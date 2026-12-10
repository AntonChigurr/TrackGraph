# Independent allocation and limits of greedy choice

Let each chain i offer increments Δ(i,1), …, Δ(i,m) in a fixed order. Choosing k_i items earns U_i(k_i) = sum of the first k_i increments, and incurs C_i(k_i). The independent optimization maximizes the sum of U_i subject to a total cost at most B.

**Proposition.** If every item costs one unit, utilities are additive across chains, and each chain has nonincreasing marginal gains, repeatedly selecting the largest available nonnegative marginal maximizes total utility subject to at most B choices. Break ties so that predecessors within a chain precede successors.

**Proof.** At any iteration, every unchosen item has an earliest unchosen item in its own chain. Nonincreasing marginals make that earliest item at least as valuable. The largest available marginal is therefore a largest unchosen marginal across all chains. Choosing it keeps every chain prefix-feasible. Induction shows that greedy takes the globally largest positive values up to B and can stop at zero without affecting the objective. Every feasible solution uses at most B items and earns at most that sum. Ties can change the allocation while preserving the objective.

Tests enumerate every independent prefix combination on 25 seeded small unit-cost instances and compare the true optimum to the sorted allocator. With variable costs, value/cost greedy can pick cost 2 and value 5 over cost 4 and value 9 under budget 4, obtaining 5 instead of 9. Increasing marginals also break the proof. With budget 2, chains (0,10) and (4) give greedy 4 and optimum 10. For shared hits, three tracks with supports {a,b}, {a,c}, {b,d} and utilities 10, 6, 6 yield 10 under highest-first disjoint selection and optimum 12.

Coverage of distinct truth particles under fixed candidate sets is a set coverage function. Candidate availability depends on selected prefixes in the actual search, and physical association also depends on conflicting tracks and utility. These departures prevent transfer of independent-chain or cardinality-constrained submodular guarantees. The learned allocator is a deterministic heuristic.
