# Phase 0 figures

The Phase 0.1 run rendered 11 figures for event000001071, each in PNG and SVG. The [manifest](../manifest.json) records the files and hashes. Rendered files are local.

| Basename | Content |
|---|---|
| event_xy, event_rz | All measured event hits |
| barrel_layers | Measured volume 8 hits by layer |
| truth_particle, truth_particles | Truth-only hit positions for selected particles, connected in radial order |
| candidate | Reference-cut edge sample, up to 150 edges per adjacent transition in the displayed sector |
| candidate_truth | Reference-cut sample stratified by transition and truth label, up to 60 edges per group |
| recall_edges, recall_purity | The frozen cut sweep |
| runtime | CPU graph-build median and MAD |
| node_degree | Reference-cut undirected degree of volume 8 nodes |

The edge samples use a deterministic event-ID seed and a sector with |φ| < 0.15 rad and |z| < 100 mm. Displayed truth-label proportions are for the figure sample. See [reproduction](../../../docs/REPRODUCIBILITY.md).
