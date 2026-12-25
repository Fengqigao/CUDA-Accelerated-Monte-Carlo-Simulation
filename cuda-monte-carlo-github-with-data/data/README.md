# Research input data

The three original CSV files are included in this package and were only
renamed for consistent paths across the Python and CUDA implementations.

| File | Source / original filename |
|---|---|
| `solar.csv` | NREL NSRDB, Dallas 2024 — `702800_32.77_-96.78_2024.csv` |
| `wind.csv` | NREL Wind Toolkit, Dallas 2020 — `2343130_32.78_-96.81_2020.csv` |
| `electricity_prices.csv` | ERCOT — `4-17-2026.csv` |

Data are supplied under their original terms. Inclusion does not confer
redistribution rights.

## Input format

- **Solar:** first two rows are metadata, followed by a CSV header.
  Required columns: `Year`, `Month`, `Day`, `Hour`, `Minute`, `GHI`
  (W/m²). GHI is interpolated to 288 time steps per day and normalized
  to the seasonal PV peak.
- **Wind:** first row is metadata, followed by a header. The same five
  timestamp columns are required, plus one of
  `wind speed at 100m (m/s)`, `windspeed_100m`, or `wind_speed_100m`.
  The simplified turbine curve uses cut-in 3 m/s, rated 12 m/s, and
  cut-out 25 m/s, followed by seasonal peak normalization.
- **Prices:** header in the first row. Required columns:
  `SettlementPoint`, `SettlementPointPrice` (USD/MWh), and
  `HourEnding`. The loader selects HB_NORTH with 24 distinct
  hour-ending values (1–24) and averages duplicate observations per
  hour. Prices are converted to USD/kWh and each hourly value is
  repeated 12 times for five-minute simulation steps.

## Representative dates

| Season | Solar | Wind |
|---|---|---|
| Spring | 2024-04-16 | 2020-05-07 |
| Summer | 2024-08-12 | 2020-06-14 |
| Autumn | 2024-10-22 | 2020-11-26 |
| Winter | 2024-01-04 | 2020-12-02 |

The model repeats representative daily renewable and price profiles over
30 days; it does not represent a continuous 30-day historical weather
replay. Stochastic data center workload noise is sampled throughout the
trajectory. The CPU reference and CUDA implementations use different
random number generators; see the main README for comparison limitations.

## Usage

Run from the repository root with the default data paths as shown in the
[main README](../README.md). To select alternative input files, supply
`--data-dir PATH`. The Python implementation also supports individual
`--solar-csv`, `--wind-csv`, and `--price-csv` overrides.

The optional `python scripts/create_demo_data.py` generates small,
clearly labeled synthetic inputs in `data/demo/` for smoke tests;
they are not a replacement for the research inputs.
