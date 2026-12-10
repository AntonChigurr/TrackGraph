# Decision log

- Use a native MSVC build and CPU-only graph construction.
- Restrict candidate topology to adjacent volume 8 layers derived from measured module centres.
- Freeze development selection by seeded hash and use the first development event for three paired-cut settings. Inspect at most three development events under this protocol.
- Keep all hits in volume 8, including noise. Treat the optional simulator blacklist as provenance and preserve a primary inclusive evaluation.
- Use whole-event brute-force equality when running the initial experiment, with a timeout and hard edge budget. Preserve failures if those limits prevent a reference result.
- Keep the synthetic performance smoke run separate from the blocked TrackML experiment.
