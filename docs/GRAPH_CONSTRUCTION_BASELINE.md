# Geometric graph construction baseline

Both backends require an outward adjacent transition, finite geometry and radial separation at least 10⁻⁶ mm in the frozen experiment. For outer minus inner differences, accept |wrapped Δφ / Δr| ≤ the slope cut and |zᵢ − rᵢ Δz/Δr| ≤ the intercept cut. The sweep centres on 0.0006 rad/mm and 150 mm as motivated by Elabd et al. Their particle filters, sector processing and graph definition differ. The cuts were frozen before sample outcomes and carry no optimality claim.

The reference backend enumerates all adjacent-layer pairs. For each source i, the indexed backend bounds Δr above by max target-layer r minus rᵢ. Its search window is the nonnegative bound times the slope cut plus 10⁻¹² rad for floating point rounding. A window crossing the branch cut becomes two sorted intervals. A half-width at least π scans the layer once. Each candidate is tested with the same predicate. Canonical sorting allows comparison independent of enumeration.

Positions and indexing memory scale with hits, and retained edges scale with accepted pairs. There is no dense distance matrix. The frozen 5-million-edge budget caps edge payload at 40 MB (with transient vector growth and buffers). Budget overflow raises an error. Payload capacity excludes the event, temporary containers, allocator overhead and process memory.
