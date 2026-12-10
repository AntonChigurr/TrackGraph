# Phase 1 paired internal development results

## Frozen graph

Fitting events were 1071, 1074, 1040, 1095 and 1046, in that order, with 1080 held for tuning. Internal development events were 1036, 1056, 1015 and 1032. These are suffixes of event IDs stored in the [configuration](../experiments/phase1/config.json). The original validation and locked partitions were not opened. The software froze model weights locally and recorded the config, protocol and executable hashes before internal staging. The fitting sample contained 120,000 balanced examples across the five independent events. All classifiers used regularized logistic regression.

The selected longitudinal configuration uses slope caps (0.0022, 0.0022, 0.0020) rad/mm and intercept caps (650, 600, 550) mm in outward transition order. Its six-event development macro recall was 95.70% with 2,902,828 mean edges. The independent exact full-event reference for event000001071 matched all 2,284,775 edges. Asymmetric exceeded the edge cap on two development events and displaced exceeded it on five. No incomplete graph contributed to the selection mean.

| Internal event | Wide candidates | Longitudinal candidates | Eligible truths | Longitudinal positives | Recall | Purity |
|---|---:|---:|---:|---:|---:|---:|
| 1036 | 795,883 | 2,547,955 | 18,943 | 18,170 | 95.92% | 0.713% |
| 1056 | 669,810 | 2,116,980 | 17,135 | 16,378 | 95.58% | 0.774% |
| 1015 | 1,120,630 | 3,570,309 | 22,627 | 21,694 | 95.88% | 0.608% |
| 1032 | 720,783 | 2,302,104 | 18,027 | 17,329 | 96.13% | 0.753% |

Wide reached 80.10% macro recall and 1.894% purity. Longitudinal reached 95.88% macro recall and 0.712% purity. Mean edge count grew from 826,777 to 2,634,337, about 3.19×. Pooled eligible recall for pT below 0.5 GeV/c moved from 64.10% to 92.70%; 0.5–2 GeV/c reached 99.70% and ≥2 GeV/c reached 99.35% with longitudinal. Particles with fewer than eight hits reached 89.72%, compared with 96.52% for eight or more. The input graph retained a mean 3,016.25 true four-layer paths at the particle level, compared with 2,518 for wide. Mean disconnected multi-hit particles fell from 1,487.75 to 645.

## Identical-edge models

Average precision is the step-integral of conditional precision–recall using full score tie groups. At the primary budget each model kept exactly floor(10% of candidate edges), with equal counts for all five models on an event. The mean budget was 263,433 edges. The four events are the paired units.

| Model | Macro AP | Eligible recall at 10% | Purity at 10% | Connected multi-hit particles | Mean particles with a directed four-layer true path |
|---|---:|---:|---:|---:|---:|
| A: geometry | 0.168778 | 90.26% | 6.70% | 80.30% | 2763.25 |
| B: A + structure | 0.166201 | 90.25% | 6.70% | 80.04% | 2766.25 |
| C: B + triplets | 0.173750 | 87.97% | 6.53% | 76.28% | 2589.50 |
| D: C + motifs | 0.183025 | 88.03% | 6.53% | 76.11% | 2572.75 |
| C+: C + nonlinear geometry, equal-width control | 0.188329 | 89.28% | 6.63% | 78.38% | 2673.50 |

| Event | D − C AP | D − C+ AP | D − C eligible recall (percentage points) | D − C four-layer paths |
|---|---:|---:|---:|---:|
| 1036 | +0.008866 | −0.003372 | −0.005 | −13 |
| 1056 | +0.012926 | −0.002713 | +0.216 | −10 |
| 1015 | +0.005243 | −0.009354 | −0.071 | −31 |
| 1032 | +0.010063 | −0.005774 | +0.105 | −13 |

D improves AP against C on all four events. The equal-width control beats D on all four, exceeds D's recall at the 10% budget, and leaves more true four-layer paths. Geometry alone gives the highest macro recall at 10%. Triplets improved C's AP over B but lowered primary-budget recall and connectivity. Those results separate ranking improvements from the operational path objective.

Score thresholds fixed on the sixth event give different retained counts on internal events. C, D and C+ respectively retain means of 278,177, 285,235 and 277,473 edges, reach 88.85%, 89.16% and 89.91% eligible recall, and retain mean four-layer path counts of 2636.0, 2631.5 and 2709.5. No internal outcomes were used to retune these thresholds. The matched edge count results compare ranking at fixed bandwidth. The fixed numeric thresholds model deployment from a tuning event.

## Connectivity and costs

Every barrel truth hit participates in fragment evaluation, including isolated hits. A particle is connected if all selected hits belong to one undirected component of retained truth edges; the denominator includes particles with two or more selected hits. Multiple hits per layer remain independent nodes. Missing layers can cause disconnected fragments even before cuts and do not create skip edges. A four-layer path requires an oriented true edge at each rank transition, with no requirement that all other hits from the particle belong to that path. Report the full input's disconnected count and fragment-size histogram independently from each cut or model. These are truth-assisted diagnostics, with no track assignment or claim about full tracking efficiency.

On the four internal events in the final instrumentation run, native graph build took 0.131–0.229 s with 3.15–5.24 million predicate visits. Triplets took 1.13–1.92 s. Exact motifs took 3.76–9.66 s for 1.90–4.15 billion adjacency visits. Native end-to-end including input and binary export was 5.77–13.08 s. The shared per-event pipeline including all five scores, ranking and truth diagnostics was 11.97–23.21 s. Mean D inference took 204 ms, ranking 574 ms and forming the retained graph 10.4 ms. Retained graph construction is measured before the truth join. Native Windows peak working set was 159.9–261.2 MiB. Python process peak reached 692.1 MiB across the run. Retained graph vector capacity was 32.4–32.5 MiB; the 10%-budget live retained edge payload was 1.62–2.72 MiB.

The first run recorded motif times of 2.54–5.36 s. Repeating the frozen evaluation to separate truth work from the graph filter preserved every non-timing metric, with the timing variation shown above. These single-thread observations do not estimate a timing distribution.

The [event](../results/phase1/event_metrics.csv), [ablation](../results/phase1/ablation_metrics.csv) and [benchmark](../results/phase1/benchmark_metrics.csv) CSVs record event-level values. The [JSON](../results/phase1/metrics.json) retains exact barrel-degree histograms, pT and hit-count strata, disconnected component sizes, topology diagnostics and display curves. Eleven plots were generated locally in both PNG and SVG and verified by hash.
