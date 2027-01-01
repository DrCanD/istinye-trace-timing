# İstinye TRACE · Atmospheric monitoring schedules

Research code for *The hidden value of timing in atmospheric monitoring*.

**When should a network spend 28 measurement days at a site?** In 2025, one day in each of 28 intervals across the preceding year reduced mean absolute error (MAE) by **8.19%** compared with four consecutive weeks. Both schedules used the same model and geographic exclusions. This result covers 66 European stations, 114 station–gas records and 39,448 station–gas days.

İstinye TRACE reconstructs daily NO₂, CO₂, CH₄ and N₂O concentrations using local calibration, weather and same-day observations from other regions.

## Reproduce the results

From the repository root, in a clean Python 3.10–3.12 environment, run

```bash
python -m pip install -r requirements.txt
python -m trace_study
```

The analysis uses NumPy and runs offline on a CPU. It reads frozen errors and derived station statistics from `data/`. Each run writes tables to `results/` and checks the following estimates against the manuscript.

| Comparison | Expected result |
|---|---:|
| Primary 2025 concentration MAE | 8.19% lower, 95% time interval 7.69–8.70% |
| Daily concentrations over 2023–2025 | 9.04% lower MAE |
| Changes between successive days over 2023–2025 | 0.90% lower MAE |
| Five visits with a common final date | Matching the target season ranked first in 11 of 12 comparisons |
| Istanbul NO₂ with reference stations beyond 5 km and 10 km | 14.98% and 14.90% lower MAE |

Only the original 2025 concentration comparison was confirmatory. The multi-year, seasonal and Istanbul analyses are exploratory.

## Find a result

| Manuscript | Files under `results/` | Analysis |
|---|---|---|
| Supplementary Table 1 | `primary/coverage.csv`, `primary/budget.csv` | Screen station records, check geographic exclusions and count valid measurements |
| Table 1, Fig. 2, Supplementary Tables 2–4 | `primary/comparisons.csv`, `primary/decision.json`, `primary/records_2025.csv`, `primary/events.csv`, `primary/matched.csv` | Compare errors, intervals, geographic sensitivity and alternative schedules |
| Supplementary Table 5 | `spring/` | Assess weather, transport and persistent offsets |
| Table 1, Figs. 3–4, Supplementary Tables 6–12 | `season/` | Compare five calendars for individual seasons and the full year |
| Supplementary Table 13 | `istanbul/` | Compare station records and reconstruct the proposed campus schedule |

For the headline result, filter `primary/comparisons.csv` to `year=2025`, `metric=level`, `reference=consecutive` and `alternative=stratified`. Read the four gas rows and the `joint` row.

- **Absolute errors** use µg/m³ for NO₂, ppm for CO₂ and ppb for CH₄ and N₂O.
- **Normalized errors** divide MAE by the observed mean for concentrations or the mean absolute observed change for daily changes.
- **Reduction** is positive when the alternative lowers MAE. The joint result is 100 times one minus the geometric mean of four gas-specific MAE ratios. Stations have equal weight within a gas.
- **Intervals** use 10,000 paired draws of 28-day time blocks. Seasonal comparisons discard draws missing required observations. Intervals are conditional on the years, network and fitted models.

<details>
<summary>Analysis inputs and interpretation</summary>

Each observation missing from a campaign consumed one scheduled day. Errors were averaged across schedules and model initializations after scoring.

- `primary/` holds the site register, availability, daily absolute errors, normalization means and summaries for event and matched-day comparisons. Rows follow the eligible subset of `records.csv`. Blank coverage fields mark source-only stations.
- `season/` holds dates, validity masks, errors and seasonal means. Shared final-date eligibility retained 107 records at 63 sites. `DJF` includes January, February and December of one calendar year. `BAL` assigns seven days per season.
- `spring/` contains weather distances, offset discrepancies and loss totals by month and weather class. Outcome-year conditions enter only the retrospective diagnostics.
- `istanbul/` distinguishes 6,264 EEA station-days from 5,178 station-days shared with the municipal feed. The campus schedule is a plan. No campus observations enter the analysis.

</details>

<details>
<summary>Model implementation and requirements for refitting</summary>

[model.py](trace_study/model.py) contains the scientific implementation. Rebuilding the fits requires separate station archives, meteorology, trajectory and geographic features and nested geographic training. Raw hourly observations, pretrained weights and intermediate training files are excluded. The offline analysis starts after prediction and does not repeat raw quality control, feed alignment or model training.

1. Exclude the target region from training and reference selection. Use regional medians for NO₂ or the five nearest eligible ICOS stations outside the excluded cell and its 100 km buffer. Order components by distance. Require at least three reporting components.
2. `daily_features` and `training_arrays` build the two-year fold inputs. `windows` applies training statistics at lags of 14, 10, 7, 4, 3, 2, 1 and 0 days.
3. `fit_external` fits CatBoost and a temporal convolutional network. `fit_direct` fits LTC, CfC, GRU-D and a second temporal convolutional network on 64 histories per training site. Use seeds 1201, 1202 and 1203 separately.
4. Supply inner geographic holdouts to `fit_weights` and `fit_regional`. Centre the regional correction on the calibration year. `reconstruct` accepts one 28-slot campaign and the external predictors. CH₄ uses seven additional emission and transport features.

The original training environment used Python 3.10, NumPy 1.26.4, SciPy 1.12.0, CatBoost 1.2.8, PyTorch 2.3.1 with CUDA 12.1 and ncps 1.0.1. See the manuscript Methods and Supplementary Methods for feature definitions.

</details>

## Citation and license

Dikmen, İ. C. (2027). *İstinye TRACE for atmospheric monitoring schedules* (v1.0.0) [Software]. Zenodo. [https://doi.org/10.5281/zenodo.25878609](https://doi.org/10.5281/zenodo.25878609)

[Archived release](https://zenodo.org/records/25878609) · [Citation metadata](CITATION.cff)

The [MIT license](LICENSE) covers the software. The data retain the terms of their respective providers.

## Data sources and attribution

Hourly measurements were quality screened and aggregated to UTC days with at least 18 valid hours. The archived inputs are derived errors, statistics, metadata and availability indicators.

- Adame et al., [European atmospheric CO₂, CH₄ and N₂O mole fraction data product](https://doi.org/10.18160/34ZE-9GFV), ICOS ERIC Carbon Portal, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- [European Environment Agency verified E1a measurements](https://www.eea.europa.eu/en/datahub/datahubitem-view/778ef9f5-6293-4846-badd-56a29c70880d) and [Istanbul Metropolitan Municipality air quality records](https://data.ibb.gov.tr/dataset/602bd2c7-8480-404d-b52d-41d0dd906b7b).
- [ERA5](https://doi.org/10.24381/cds.adbb2d47) via [Open-Meteo](https://doi.org/10.5281/zenodo.7970649) and [NSF NCAR GDEX](https://doi.org/10.5065/BH6N-5N20), [NCEP/NCAR Reanalysis 1](https://psl.noaa.gov/data/gridded/data.ncep.reanalysis.html), [GSHHG](https://doi.org/10.1029/96JB00104), [ESA WorldCover 2021](https://doi.org/10.5281/zenodo.7254221) and [EDGAR v8.0](https://edgar.jrc.ec.europa.eu/dataset_ghg80).
