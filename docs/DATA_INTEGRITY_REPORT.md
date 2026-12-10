# Data integrity report

Sample event audit blocked. No official event rows were read during Phase 0. The tables in the dataset specification derive from organizer documentation. The geometry manifest records the detector CSV separately.

The audit verifies headers, finite numeric fields, integer identifiers, uniqueness, exact hit/truth joins and references from cells and hits to their parent tables. It counts duplicate cell rows, hits without cells, particle count discrepancies and noise. Repeated cells are reported without dropping hit rows. The Phase 0 main metrics include all particles and noise. The optional blacklist is inventoried if present and remains outside the primary evaluation.

Frozen split seed is 194713. A complete 100-event inventory yields 60 development, 20 validation and 20 locked events. Otherwise assign floor(60%) and floor(20%) with at least one per group over at least three complete events. Sort IDs by the SHA-256 of seed and ID, then take consecutive groups. Event membership awaits verified sample files.
