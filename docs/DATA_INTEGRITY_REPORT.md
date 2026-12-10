# Data integrity report

## Archive and split

The locally supplied Kaggle sample was present at data/raw/train_sample.zip on 2026-12-10. Its 903,185,165 bytes have SHA-256 892e9f61e20c56d33edae1c0f3e6f6cebcf4d30944fcee01d614dcfd074c72a4. The source page identifies the sample as subject to the competition rules. The original download timestamp and an independently published archive checksum were unavailable. The existing Zenodo detector manifest and prior blocked acquisition record remain available separately.

The ZIP central directory contained 400 files for 100 complete events. The free space check before staging returned 75,788,345,344 bytes. Staging decompressed and CRC-checked 12 event CSVs for the first three development events, plus copied the SHA-256-verified detector file from the existing Zenodo input. Total staged bytes were 84,273,815. ZIP content CRCs outside this scope were left unverified to keep unselected data closed. Raw archives and staged files remain local.

The unchanged protocol ranks IDs by SHA-256 of the seed and ID. Exact IDs for the 60 development, 20 validation and 20 locked events are recorded in [split.json](../data/metadata/split.json). Seed 194713 selected event000001071, event000001074 and event000001040 for auditing in that order. Only event000001071 was used for graph construction and plotting. Validation and locked truth entries were left unopened.

## Event audit

| Event | Hits | Particle rows | Noise hits | Cell rows | Repeated cell rows | Particles without truth hits | Sum of truth weights |
|---|---:|---:|---:|---:|---:|---:|---:|
| event000001071 | 100,813 | 9,712 | 17,718 | 554,623 | 6 | 1,305 | 0.99999998478 |
| event000001074 | 110,844 | 10,903 | 17,840 | 604,461 | 5 | 1,507 | 1.00000008110 |
| event000001040 | 124,385 | 12,494 | 17,792 | 683,364 | 8 | 1,640 | 0.99999995046 |

All expected headers matched. Required fields parsed with exact integer IDs and finite numeric values. Hit and particle primary keys and truth hit keys were unique. The hit/truth and cell/hit joins and nonzero particle references were valid. Every hit had at least one cell and referenced a known detector module. No particle had an nhits disagreement. Weights were nonnegative, all noise truth weights were zero and each sum was within 10⁻⁷ of one. Repeated cell records were retained. There was no blacklist archive in the local inputs, so blacklist membership could not be evaluated. The graph retained noise and low-momentum volume 8 hits.

The [machine-readable audit](../data/metadata/integrity.json) and [archive inventory](../data/metadata/acquisition.json) preserve the exact counts and verification scope.
