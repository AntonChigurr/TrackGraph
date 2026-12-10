# Physics and geometry

The Lorentz force is q(v × B) for a purely magnetic field. In a homogeneous axial field, the perpendicular momentum rotates without changing its magnitude and the longitudinal momentum remains constant. The transverse trajectory is a circle and the longitudinal position advances linearly with path length. The magnitude of transverse curvature is 1/R.

`pT [GeV/c] ≈ 0.299792458 × |q/e| × B [T] × R [m]`.

TrackGraph uses r = hypot(x,y), φ = atan2(y,x) and longitudinal z. Position pseudorapidity asinh(z/r) is recorded when r > 10⁻⁹ mm and the ratio is finite. At r = 0 the stored azimuth is zero by convention and outgoing doublets fail the geometric predicate. Angles and differences wrap to [−π,π).

Barrel modules are arranged around the beam axis. Endcap modules form disks at longitudinal locations and are excluded from the Phase 0 graph. Volume 8 layers are ordered by average module-centre radius and linked only to their immediate outer neighbour. Detector identities combine volume and layer. See the detector geometry manifest for measured layer values.

A doublet links two candidate hits, and a triplet can add consistency information about curvature and direction for seeding. The r–z intercept is a secant proxy and displacement, curvature or missing hits can invalidate it. Scattering changes direction, energy loss changes momentum and curvature, and material interactions or inefficiency can break adjacent-layer sequences. The homogeneous-field relation supplies intuition without assigning a TrackML field value.
