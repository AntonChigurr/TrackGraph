# Risks

- Competition authentication and acceptance can block sample acquisition. Preserve separate geometry provenance and treat event results as blocked.
- Dense events can exhaust the bounded edge budget. Keep the failed run and reject the entire graph on overflow.
- Missing hits, multiple crossings and displaced origins can reduce adjacent-layer recall and purity. Report topology coverage and kinematic strata.
- Disk caches and process scheduling affect wall time. Record repeated timings and dispersion.
- Event-level leakage invalidates comparisons. Generate split membership from the ZIP inventory before reading any event rows.
