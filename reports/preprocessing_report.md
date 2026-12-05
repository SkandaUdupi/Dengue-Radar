# DengueRadar: preprocessing report

## How to reproduce
Run from the `ML proj` folder, with Python 3.13 and `pip install -r requirements.txt`.

1. `python scripts/download_history.py core`, then `rainfall --years 2017 2018 2019`, then `temperature --years 2017 2018 2019 2020`
2. Run the notebooks in order:

| Notebook | Does | Runs on |
|---|---|---|
| `01_load_raw` | Loads files unchanged into `DENGUE.RAW` | Snowflake |
| `02_clean_dengue` | Cleans dengue data, assigns planning areas | Snowflake |
| `03_clean_weather` | Daily station and area weather | Snowflake |
| `04_combine_dataset` | One row per area per week, with tests | Snowflake |
| `05_data_analysis` | Analysis and charts | Laptop only |
| `06_feature_engineering` | Builds `panel.parquet` (see `feature_engineering.md`) | Laptop; last cell uses Snowflake |

Teammates without Snowflake only need the files in `Data/processed/`.

## Inputs
| Dataset | Raw rows | Period |
|---|---|---|
| Rainfall, 5-minute | 48,538,713 | 2017-2024 |
| Air temperature, 1-minute | 31,760,628 | 2017-2020 |
| Dengue cluster archive (SGCharts) | 73,953 | 2013-2020 |
| MOH weekly bulletin (checking only) | 20,070 | 2012-2022 |
| URA planning areas | 55 areas | 2019 plan |
| NEA live clusters and 2023 case grid | small | 2023, 2026 |

## Cleaning and outlier rules
### Dengue
| Rule | Effect |
|---|---|
| Drop the `incorrect_latitude_longitude` folder (May 2013 - Apr 2015) | 16,977 rows |
| Remove exact duplicates | 3 archive rows, 2 grid squares |
| Move rows more than 2 km from their cluster, or at the geocoder's default point; keep the cases | 104 rows |
| Assign each location to a planning area | All rows assigned |
| Keep large case counts | They are real outbreaks and the thing to predict |

Check: correlation with MOH weekly counts is 0.877 (rank 0.916) over 246 weeks.

### Weather
| Rule | Effect |
|---|---|
| Count repeated readings once | A few temperature rows |
| Station-day needs 50% of readings across 20+ hours; incomplete rain totals scaled up | Drops partial days |
| Drop dead or blocked rain gauges (month under 20% of island median) | 843 station-days, 17 stations (2017-2024) |
| Drop isolated impossible rain (up to 800 mm at one station) | 5 station-days |
| Drop stuck temperature sensor days | 2 station-days |
| Area value = 3 nearest stations with data, inverse distance squared | |
| Interpolate area gaps of 3 days or less; longer gaps stay empty | |

## Variables removed
| Source | Removed |
|---|---|
| Weather readings | update times, station name and device ID, reading type, unit |
| Dengue archive | month number; source file name |
| GeoJSON files | object IDs, checksums, edit dates, shape length and area, hyperlinks, premises fields |
| MOH | all diseases except Dengue Fever and Dengue Haemorrhagic Fever |
| Combined table | address, coordinates, cluster ID, recent cases in cluster, source |

## Output files (`Data/processed/`)
| File | Content |
|---|---|
| `area_week.parquet` | **Main hand-over.** 15,400 rows = 55 areas x 280 weeks (2015-06-29 to 2020-11-02) |
| `dengue_snapshots.parquet` | 57,174 cleaned location rows |
| `weather_daily.parquet` | Daily values per station |
| `area_weather_daily.parquet` | Daily values per area, 2017-2020 |
| `areas.geojson`, `area_neighbours.json` | Boundaries and adjacency |

### `area_week` columns
| Column | Meaning | Missing |
|---|---|---|
| area_id, area_name, region, area_km2 | Planning area | none |
| week_start | Monday | none |
| snapshot_date, has_snapshot | Dengue snapshot used (latest in the week) | 33 weeks have none |
| cases | Cases in active clusters in the area | 1,815 rows (no snapshot; **not** zero) |
| active_clusters | Clusters touching the area | 1,815 |
| largest_cluster_cases | Size of the biggest of those clusters (whole cluster) | 1,815 |
| rain_mm, rain_days | Weekly total (scaled to 7 days); days with 0.2 mm or more | 5,060 rows |
| temp_mean, temp_max, temp_min | Weekly, in °C | 4,620 rows |

Weather is missing for all of 2015-2016, plus 13 weeks (rain) and 5 weeks (temperature) later.
No values were imputed beyond the 3-day interpolation.

## Class balance (thresholds 0 / 1-9 / 10+, weeks with a snapshot)
| Split | Weeks | Low | Medium | High |
|---|---|---|---|---|
| Train (Jul 2015 - 2018) | 178 | 79.1% | 12.9% | 8.1% |
| Validate (2019) | 43 | 60.8% | 16.3% | 23.0% |
| Test (Jan - Jun 2020) | 23 | 50.3% | 19.2% | 30.5% |

## Notes for feature engineering
- **Past cases are very predictive.** Correlation of an area's cases with 1, 2, 3, 4 weeks later (training): 0.92, 0.85, 0.78, 0.70. The persistence baseline will be hard to beat.
- **Redundant variables.** cases, active_clusters and largest_cluster_cases have rank correlation near 1.0. rain_mm and rain_days: 0.71.
- **Weather signal is weak.** Rain 2-4 weeks earlier: about 0.27; temperature under 0.2. Based on 2017-2018 only.
- **Target is very skewed** (73% zeros, maximum 1,775). Binning into classes handles this.
- **10 areas never had a cluster.** They are easy "Low" rows and will flatter overall accuracy.
- **Build lags and labels by date**, not by row position: some weeks have no snapshot.
- **Timing.** A week's weather can include days after its snapshot date, so treat predictions as made at the end of week t.
- **Missing weather:** scikit-learn's Random Forest and HistGradientBoosting accept missing values; the classic GradientBoosting does not.

## Limitations
- The archive counts cases inside NEA clusters, not all notified cases.
- Snapshots are sparse after June 2020.
- The 7 August 2020 snapshot has 2,999 rows (3,000 in the file). It matches the MOH peak, but a cut-off file cannot be ruled out.
- No 2015-2016 weather, and weather was not checked against official daily records.
- Live data is saved but not yet turned into area-week rows; that belongs to the prediction pipeline.
