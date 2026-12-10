# Truth graph and metrics

Each ordered pair of hits from the same nonzero particle is positive when the target is on the immediate next barrel layer. Counts use the Cartesian product of hits on these layers, including multiple hits and repeated crossings. Noise never makes a positive edge. A missing layer prevents a shortcut; same-layer and nonadjacent pairs are omitted. Each ordered pair is counted once. This is a topology proxy without trajectory-order matching.

Edge recall divides accepted positives by all eligible positives before geometric cuts. Edge purity divides accepted positives by all generated edges. Empty denominators yield JSON null and blank CSV cells. Noise fractions use all event hits and region hits separately. Average degree uses twice the accepted edge count divided by selected hits, including isolates.

Topology pair coverage divides eligible edges by distinct-layer same-particle pairs within the barrel. The complement counts nonadjacent layer pairs. Same-layer pairs are reported separately. This comparison measures pair coverage and does not infer a fraction of reconstructable physical tracks. Barrel-only evaluation excludes full-detector acceptance. Truth strata report recall by pT, absolute momentum pseudorapidity and particle nhits. Purity is global because false edges lack a unique parent particle.

The official challenge score uses reconstructed track assignments and weights hits in tracks with a strict majority in both the predicted track and true particle. Phase 0 reports edge metrics only. [Organizer scoring code](https://github.com/LAL/trackml-library/blob/master/trackml/score.py)
