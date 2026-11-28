# Reproducing v13 from aggregate evidence

Run the terminal or notebook commands in [README.md](README.md). The notebook and CLI call the same `scripts/reproduce_v13.py` functions. The script checks SHA-256 hashes, decomposition identities, fold counts, inference summaries and linked NAV totals, then writes tables, diagnostic CSVs and three PNG figures to `outputs/v13`. Input evidence is not overwritten. The notebook displays the four tables, three figures and supporting diagnostics inline.

The original seven-fold sample and the extended July and March calendars are separate; shortened and partial folds are marked. Confidence intervals are conditional references. NAV concentration is accounting, and contributor removal is a model stress. Figures recreate the manuscript information rather than its exact styling.

This package reproduces frozen aggregate results; it does not recompute the research from security-level observations. The licensed market data, historical membership and private intermediate records are not included. Full licensed-data recomputation is outside this package's scope. Earlier evidence and scripts remain available as documented in [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

The Colab badge and bootstrap target the same planned immutable tag `v13-aggregate-1`. That tag must be created on the approved release commit after redistribution clearance; a fresh Colab Run all remains a release acceptance check. The local candidate is not yet a published release.
