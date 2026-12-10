# Architecture

C++ consumes detector metadata and measurement CSVs. Each hit has an unsigned 64-bit ID and a composite layer key. Each edge stores two unsigned 32-bit event-local indices. The hits retain original input row order. The graph retains a rank for every event row and uses -1 for out-of-region nodes. Edge export retains both IDs and indices.

Graph building transforms coordinates, groups volume 8 nodes in detector order, runs a shared acceptance predicate and sorts edges lexicographically. The validation pass checks range, direction and duplicates, and computes undirected degrees across all selected hits including isolates. CLI output reports phase timings and vector capacity payload bytes. Truth enters only through the separate Python evaluator.

Python reads the ZIP inventory without opening locked CSVs, then stages selected development inputs. Its benchmark compares canonical data exports before evaluation and keeps non-timed edge exports outside the repeat measurements.
