# Historical universe contamination in an adaptive trend-following backtest: Evidence from Australian equities

Public reproducibility companion for the study of historical universe contamination in an adaptive ASX 200 trend-following backtest using a common point-in-time data panel spanning 2000–2026.

## Reproduce manuscript v13 from aggregate evidence

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Marek-Czarnecki/return-predictability-australia/blob/v13-aggregate-1/reproduce_results.ipynb)

Open the badge and select **Runtime → Run all**. The notebook retrieves the matching `v13-aggregate-1` release, installs dependencies, verifies aggregate evidence, and renders Tables 1–4 and Figures 1–3. The badge and bootstrap target the versioned release. Platform sign-in or trust prompts may appear. No licensed data is needed or uploaded.

For a local terminal or Jupyter session, use Python 3.9 or later from the repository root:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-v13.txt
python scripts/reproduce_v13.py --evidence data/v13 --output outputs/v13
python -m unittest discover -s tests -p 'test_reproduce_v13.py' -v
jupyter notebook reproduce_results.ipynb
```

On Windows activate with `.venv\Scripts\activate`. In Jupyter select Run all. The [notebook](reproduce_results.ipynb) uses the same analysis as the terminal script. Generated files go to `outputs/v13`; the frozen inputs are unchanged. This reproduces exhibits from retained aggregate results, not an independent rerun from licensed observations. See [v13 reproduction](REPRODUCIBILITY_V13.md) and [data availability](DATA_AVAILABILITY.md).

## Principal findings

The controlled four-cell experiment crosses point-in-time and retrospective ASX 200 membership with parameters independently selected under each treatment.

| Evaluation sample | Full-duration folds | Mean universe component (percentage points) |
|---|---:|---:|
| Original seven | 7 | 15.17 |
| Extended July | 22 | 12.02 |
| Extended March | 23 | 13.21 |

In the original seven folds, the total mean difference in benchmark-relative terminal NAV is 15.31 percentage points, comprising a universe component of 15.17 points and a signed parameter component of 0.14 points. Parameter effects vary across folds despite their small signed means.

Compounded-NAV-consistent attribution reconciles security contributions with portfolio outcomes. Removing the ten largest positive contributors from both universe treatments leaves a mean universe component of 10.95 points in the original sample. The dominant mean universe effect persists under alternative roster, parameter-grid and cost specifications.

Historical universe construction is therefore a distinct source of performance distortion that chronological parameter selection alone cannot correct. The findings concern the specified historical model; overlapping calendars and execution-data limitations constrain broader inference.

## Evidence and reproduction scope

The [versioned aggregate release](https://github.com/Marek-Czarnecki/return-predictability-australia/tree/v13-aggregate-1) contains fold-level results, calendar and inference summaries, NAV attribution summaries and robustness diagnostics in `data/v13/`, with SHA-256 hashes. The shared Python implementation reproduces all four manuscript tables and three figures from these retained aggregates. It does not independently rerun the original strategies or validate the licensed source observations.

Licensed security-level market data, historical membership and security-level contribution records are not redistributed.

See [reproduction instructions](REPRODUCIBILITY_V13.md), [data availability](DATA_AVAILABILITY.md) and the [release inventory](PUBLIC_RELEASE_MANIFEST.md).

## Earlier research evidence

The original four-strategy confirmatory study and seven-fold diagnostic evidence remain in `data/evidence/`, with historical code in `scripts/` and `strategies/`. None of the four predefined mechanisms received Holm-adjusted confirmatory support. These materials provide historical context and are separate from the revised aggregate reproduction workflow.

Earlier evidence provenance: private development commits `c835cd89e45a46b0b82356ef6b6d40334971da39` and `7b4bec52bcdf94691b2206c2049cfa6d69ba526e`. Revised aggregate implementation originates from private checkpoint `84641cd`; the public release tag identifies the executable snapshot and its evidence hashes.

