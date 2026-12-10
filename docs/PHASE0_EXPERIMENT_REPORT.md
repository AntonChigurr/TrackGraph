# Phase 0 experiment report

**COMPLETE after Phase 0.1.** The frozen experiment ran on the prespecified TrackML development event. Validation and locked truth remain unopened.

## Acquisition and audit

The initial checkpoint was partial because the Kaggle endpoint required authentication. Phase 0.1 found a locally supplied 903,185,165-byte training sample with 100 complete events. Frozen seed 194713 split these 60/20/20. Staging verified the central directory and the CRC of each of twelve selected development CSVs. The first three development events were audited. The organizer's separate Zenodo detector CSV supplied geometry. See the [integrity report](DATA_INTEGRITY_REPORT.md) for provenance, SHA-256, inventory and audit findings.

## TrackML graph

Event000001071 contains 100,813 hits and 9,712 particle rows. Volume 8 contains 23,943 hits, including 2,185 of the event's 17,718 noise hits. Candidate edges follow layers 2 → 4 → 6 → 8. The eligible truth denominator is 17,883 under all cuts.

| Cut | Candidates | True | False | Recall | Purity | Mean in/out degree each | Max total degree | Isolates |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| tight | 79,334 | 2,637 | 76,697 | 14.75% | 3.32% | 3.31 | 42 | 8.25% |
| reference | 230,690 | 8,176 | 222,514 | 45.72% | 3.54% | 9.63 | 86 | 2.17% |
| wide | 708,763 | 14,195 | 694,568 | 79.38% | 2.00% | 29.60 | 195 | 0.64% |

The topology permits 17,883 of 33,480 same-particle distinct-layer pairs (53.41%), with 15,597 nonadjacent pairs outside the denominator. There are also 4,490 same-layer pairs. Of 5,043 particles with at least two barrel hits, 4,753 could connect all selected hits under topology alone. At the three cuts, 627, 2,035 and 3,629 particles respectively had all selected hits connected by accepted truth edges. These are truth-assisted connectivity counts. No track assignments or full tracking efficiency were measured. The [metrics JSON](../results/phase0/metrics.json) records recall by transverse momentum, absolute pseudorapidity and hit count.

## CPU measurements

Release, one CPU thread, one warm-up and three timed samples per backend and cut. Build combines geometry, index, enumeration and storage. CSV input, export and truth evaluation have separate timers. The table reports build and evaluation median ± MAD in ms. The [benchmark CSV](../results/phase0/benchmark_metrics.csv) reports median and MAD for every CLI stage. The [run log](../results/phase0/run_log.txt) retains per-invocation data.

| Cut | Brute build | Indexed build | Brute predicate visits | Indexed predicate visits | Indexed export median | Truth evaluation |
|---|---:|---:|---:|---:|---:|---:|
| tight | 438.80 ± 1.16 | 16.23 ± 0.41 | 105,867,107 | 481,620 | 54.18 | 572.15 ± 3.50 |
| reference | 449.48 ± 1.71 | 27.60 ± 0.62 | 105,867,107 | 966,647 | 151.35 | 1,315.85 ± 51.89 |
| wide | 463.36 ± 0.84 | 61.36 ± 0.13 | 105,867,107 | 1,933,982 | 455.10 | 3,162.16 ± 54.49 |

Indexed-run CSV medians were 102.27, 106.09 and 102.65 ms. Retained graph-vector payloads were 1,451,828, 2,500,404 and 8,791,860 bytes in cut order. Live edge payloads were 634,672, 1,845,520 and 5,670,104 bytes. Windows indexed peak working-set maxima were 17,846,272, 17,846,272 and 23,388,160 bytes. Peak working set includes input, transient buffers and export overhead. The independent Python evaluator is outside this process measurement.

The reference build ratio was 16.3× on this event. The preserved synthetic smoke benchmark used 4,000 uniform artificial hits and obtained 14.1191 ms brute force and 0.8257 ms indexed, a 17.1× ratio in that fixture. The real-event ratios range from 7.6× to 27.0× across cuts. Generalizing these ratios requires more events and occupancy regimes.

## Correctness and figures

Canonical exports matched by SHA-256 across the full event for all three cuts. No edge or time limit interrupted processing. Debug and Release each passed CTest 1/1, including 250 seeded comparisons and the added exact-boundary cases on both sides of the azimuth branch cut. All four Python tests passed. The [window analysis](GRAPH_CONSTRUCTION_BASELINE.md) derives the conservative bound and its floating-point assumptions.

The experiment generated 11 figures as 22 local PNG and SVG files. The [manifest](../results/phase0/manifest.json) records filenames and SHA-256 values. Figures cover event XY and RZ, barrel layers, truth trajectories, candidate and labeled edges, recall trade-offs, runtime and node degree.

## Engineering diagnosis

Low purity and candidate volume are the main graph-quality bottleneck. Moving from reference to wide gains 6,019 eligible truth edges and adds 472,054 false edges. In the indexed path, graph export and truth evaluation both take longer than construction, with additional CSV-loading cost. The optimized enumerator has moved the dominant measured cost downstream.

Subject to explicit Phase 1 approval, evaluate a geometry-only triplet consistency filter on frozen development events. Measure candidate reduction at matched eligible-edge recall and truth-assisted connectivity. Before a broader sweep, profile per-edge parsing and memory use in the evaluation pipeline. This run establishes a single-event baseline.
