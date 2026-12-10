# Geometry-based triplet baseline

For each accepted edge, inspect up to eight previous and eight next continuations across successive layers. Rank observable continuations by |wrapped Δφ / Δr| / 0.001 rad/mm plus |z₀| / 250 mm and then canonical neighbor index. The cap is per direction and applies to feature computation only. Every candidate edge remains in the scoring support.

Use transverse chords p and q for the consecutive displacements. The magnitude of the signed turn is |atan2(cross(p,q),dot(p,q))|. The reciprocal circumradius magnitude is 2|cross(p,q)|/(|p||q||p+q|), in mm⁻¹. Straight, nondegenerate triplets return zero curvature. Chords below 10⁻⁶ mm are skipped. Longitudinal compatibility uses the absolute change of secant slope Δz/transverse chord. Azimuth continuity compares the wrapped angle change per radial step. The dimensionless score adds the longitudinal change divided by 0.25, turn divided by 0.2 rad, curvature divided by 0.01 mm⁻¹ and azimuth slope change divided by 0.002 rad/mm.

Model C receives the best score clipped at 100, the longitudinal and curvature values of the best usable triplet, the log count of scores ≤2 and a missing-support flag. The score is a soft compatibility feature. Boundary edges and edges from two-hit particles remain eligible. Circumcircle curvature is a local approximation. Energy loss, scattering, nonuniform field and displacement can change these observables. No fitted beamline or fixed field is required by the triplet score.

The rule illustrates local physical continuity and is not a full Kalman or ACTS track seed. Triplet time, edge recall and truth-assisted connectivity are tracked independently in the ablation.
