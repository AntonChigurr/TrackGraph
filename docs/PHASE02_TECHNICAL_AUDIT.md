# Phase 0.2 technical audit

Baseline e40efa37dbfbadff25f25fec8a044faa4cdeb433. Scope includes all C++ targets, the Python package and scripts, the Visual Studio generator, and available VS Code logs. The audit used the existing project environment and staged data.

| Observation | Root cause | Correction and verification |
|---|---|---|
| VS Code declared C++17 and tried cl.exe on a shell PATH without cl.exe. | An untracked generic IntelliSense configuration duplicated and disagreed with the actual build. | CMake Tools now provides the compiler, C++20 mode and include paths. The x64 MSVC presets configure, build and test both variants. Generated projects contain stdcpp20, cpp/include, Level4 and synchronous exception unwinding. Workspace build tasks and the debug launch refer to the same build tree. |
| ModuleNotFoundError for trackgraph from repository root. | The package lives under python/, which needs to be on the import path. | Workspace settings configure the local .venv, Pylance source path and environment for terminals and test discovery. Python imports pass with the configured path. Pylance logs confirm the .venv interpreter. |
| VS Code discovery reported ImportError: Start directory is not importable. | The adapter uses the workspace as the unittest top-level. The nested test directory lacked package markers. | Added test package markers. The installed adapter returns success with all four tests. The live VS Code log subsequently shows completed discovery without a new import error. |
| The CLI accepted -18446744073709551615 as an edge budget. | stoull accepts a minus sign and converts unsigned results modulo the type width. | Strict unsigned from_chars parsing, checked range and complete token consumption. The negative value now exits 1 with invalid edge budget. |
| Using the hits CSV as the edge output exited 0 and replaced its header. | Export opened an aliased input in truncate mode after loading it. | Existing output paths are checked for filesystem equivalence against both inputs. The CLI test confirms exit 1 and verifies the input bytes. |
| Signed overflow was possible in validation of a hand-constructed graph with source rank INT_MAX. | The validator computed source rank plus one on untrusted graph data. | Check endpoint bounds, volume and strict order before comparing the rank difference. Check rank representation before storing it, and reject nonfinite aggregated layer radii. Tests exercise INT_MAX and cross-volume transitions. |
| An experiment replay used the original Phase 0 output path. Missing repetitions or a plotting reference could also leave invalid state. | The destination was fixed, and the runner assumed the frozen configuration was complete. | Added a separate output destination for replay and checks on repetitions and the reference cut. Both runs keep the frozen config, split and protocol. |
| C4530 appeared during the initial /W4 probe. | Replacing CMAKE_CXX_FLAGS removed CMake's default /EHsc. | Reproduced a clean checkpoint build with /EHsc restored. Current MSVC targets explicitly enable /W4 and /EHsc. No compiler diagnostic was suppressed. |

Both final configurations built and linked. CTest passed 3/3 in each, including an intentional failure sentinel that returned 1 directly in Debug and Release. The checks use exceptions, independent of NDEBUG. The remaining tests cover CLI error handling, parsing with exact uint64 IDs, malformed rows, geometry, edge constraints, periodic and exact cut boundaries, and 250 deterministic backend comparisons. The .venv passed dependency consistency, compileall, package imports and all four Python tests. Python CSV processing uses integer parsing for identifiers and no DataFrame arithmetic. Logs and results are in [results/phase02](../results/phase02/).

## Scientific scope and remaining diagnostics

C++ graph construction receives hits and detector geometry. Python joins truth only after canonical edge sets have been checked. The audit confirmed the adjacent-layer denominator and noise treatment, and distinguished eligible recall from purity and truth-assisted connectivity. Retained vector capacity and the Windows peak working set remain separate. Timing still separates CSV, graph build, export and independent truth evaluation.

## Regression replay

The Release replay used the same event000001071, detector geometry, data metadata, split SHA-256 and frozen configuration as Phase 0.1. No validation or locked data files were accessed. All 32 non-timing event fields per cut matched exactly. Candidate visits, graph capacity and canonical edge hashes also matched. The eligible denominator was 17,883 for each cut.

| Cut | Candidate edges | True edges | Recall | Purity | Brute build median ± MAD (ms) | Indexed build median ± MAD (ms) |
|---|---:|---:|---:|---:|---:|---:|
| tight | 79,334 | 2,637 | 14.75% | 3.32% | 474.73 ± 4.76 | 17.38 ± 1.84 |
| reference | 230,690 | 8,176 | 45.72% | 3.54% | 468.35 ± 1.02 | 29.85 ± 0.18 |
| wide | 708,763 | 14,195 | 79.38% | 2.00% | 502.92 ± 0.90 | 62.80 ± 2.29 |

An intermediate Release build showed a repeatable brute-force slowdown while visit counts matched. Alternating the archived baseline binary and intermediate binary at the reference cut isolated the difference. Rebuilding the same sources with only the geometry-size admission check removed reduced controlled enumeration from 581.65 to 449.02 ms. Reverting the rank cast alone left it at 576.65 ms. The rank bound is now checked at assignment in preprocessing. The final full reference run reduced brute-force enumeration from 586.40 to 457.88 ms, compared with 439.29 ms at the historical checkpoint. The report retains all measured timing variants. The cause of the remaining between-run timing difference was not isolated.

All original Phase 0 artifacts remain intact. The graph and metric results remain valid, and historical timing estimates retain their original experimental context. Detailed timings, canonical and figure hashes, and the isolated benchmark command are in [regression_report.json](../results/phase02/regression_report.json).

## Remaining IDE diagnostics

VS Code's built-in Git channel still reports dubious ownership because the existing .git directory and the desktop process have different Windows owners. Command-line verification and publication use a one-command safe.directory exception. No global settings or ownership were changed. The live Problems panel could not be read because the Windows UI helper twice exited with helper_unknown_error: setup refresh had errors. The audit therefore records IDE logs, adapter output and generated MSVC settings without claiming a count of live Pylance or IntelliSense diagnostics.

The build, test and scientific replay gates are ready for Phase 1 upon explicit approval.
