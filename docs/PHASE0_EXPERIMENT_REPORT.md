# Phase 0 experiment report

**PARTIAL.** Engineering checks passed and the TrackML event experiment is blocked at acquisition.

## Data and geometry

Unauthenticated Kaggle GET requests for the sample and file listing returned HTTP 401. The official sample archive sizes, checksums, inventory and current competition rule text were unavailable. Earlier HEAD probes returned HTTP 404. No events were staged, and validation or locked truth was never opened. The organizers describe a 100-event convenience sample, and the frozen protocol derives membership only from a verified archive listing. The current count of available local sample events is zero.

The [accuracy-phase Zenodo release](https://doi.org/10.5281/zenodo.4730167) supplied detectors.csv under CC BY 4.0. The downloaded CSV is 1,942,066 bytes and its MD5 matched Zenodo. All 18,728 detector module keys were unique and required numeric fields parsed as finite values. Python-derived mean radii for volume 8 are about 32, 72, 116 and 172 mm for layers 2, 4, 6 and 8 respectively. The C++ CLI independently read the file and confirmed the layer order with empty hits. All five training archives listed by Zenodo are roughly 16 GB each and exceed the authorized compressed cap.

## Verified software

MSVC compiled x64 Debug and Release. CTest passed 1/1 for each configuration. It tested parsing including a maximum uint64 identifier, geometry, periodic boundary handling, radius edge cases, graph validation, the edge budget and 250 seeded paired comparisons. Python unit tests covered exact IDs, evaluation including noise, split properties and ZIP staging. An isolated temporary synthetic integration run also exercised audit, CLI, timed experiment, graph equality, metrics and 22 figure files. Temporary fixture outputs are excluded from measured results.

## Synthetic smoke benchmark

A deterministic uniform fixture used 4,000 artificial hits evenly divided across four artificial barrel layers and the reference cuts. Single-thread Release runs used one warm-up and five timed repetitions per backend. Canonical edge exports matched exactly. Both produced 1,257 edges, 2,313 isolated nodes and maximum total degree 7. Retained graph vector payload was 26,056 bytes, including 10,056 bytes of live edge payload. There is no measured peak RSS.

| Backend | Predicate visits | Build median (ms) | MAD (ms) |
|---|---:|---:|---:|
| Brute force | 3,000,000 | 14.1191 | 0.0218 |
| Sorted φ | 11,422 | 0.8257 | 0.0330 |

This smoke fixture does not model particle occupancy or provide TrackML edge recall and purity. It demonstrates the effect of rejecting candidates before predicate visits under one controlled distribution. The first smoke invocation failed because the output directory had not been created. The runner now creates it and the successful retry is archived.

## Experiment status

Event metrics and real performance rows are empty. Real event graph construction, truth evaluation, timing, recall and purity trade-offs and TrackML figures remain pending. The main engineering task is to obtain the official sample under the source terms, then execute the frozen pipeline on the prespecified development event. See [reproduction](REPRODUCIBILITY.md).
