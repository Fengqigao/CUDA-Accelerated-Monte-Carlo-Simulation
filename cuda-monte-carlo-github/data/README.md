# Input Data and CPU Benchmark

The sequential CPU implementation evaluates 30-day trajectories at a
5-minute resolution (8,640 steps per scenario). It uses three source CSV
files. Include the original data only if authorized to redistribute it.
No source datasets or benchmark outputs are bundled.

## Directory layout

```text
cuda-monte-carlo/
├── cpu/
│   └── monte_carlo_baseline.py
├── data/
│   ├── README.md
│   ├── solar.csv
│   ├── wind.csv
│   └── electricity_prices.csv
├── requirements.txt
└── .gitignore
```

The three CSV files can be renamed copies of the original research inputs.
The script resolves defaults relative to the repository, not the current
working directory.

## 1. Solar data (NSRDB format)

Default: `data/solar.csv`

Original filename: `702800_32.77_-96.78_2024.csv`

The first two rows must be the original metadata rows; the third row is
the CSV header. Required columns (case-sensitive):

| Column | Meaning |
|---|---|
| Year, Month, Day | Calendar date |
| Hour, Minute | Local profile timestamp |
| GHI | Global horizontal irradiance (W/m²) |

The loader selects a representative day, sorts timestamps, interpolates
the samples to 288 points, and normalizes GHI to the configured seasonal
PV peak. This is a simplified irradiance-based power profile, not a
detailed photovoltaic device model.

## 2. Wind data (WTK format)

Default: `data/wind.csv`

Original filename: `2343130_32.78_-96.81_2020.csv`

The first row must be metadata; the second row is the header. Required
timestamp columns: `Year, Month, Day, Hour, Minute`. Provide one of the
following wind speed columns (m/s):

- `wind speed at 100m (m/s)`
- `windspeed_100m`
- `wind_speed_100m`

The original simplified turbine mapping uses cut-in 3 m/s, rated 12 m/s,
and cut-out 25 m/s, followed by seasonal peak normalization.

## 3. Electricity prices (ERCOT)

Default: `data/electricity_prices.csv`

Original filename: `4-17-2026.csv`

The first row is the CSV header. Required columns:

| Column | Meaning |
|---|---|
| SettlementPoint | Must include HB_NORTH |
| SettlementPointPrice | USD/MWh, numeric |
| HourEnding | Hour ending, e.g. 1 or 01:00 |

Use a single day's prices with 24 distinct hour-ending values (1–24) for
HB_NORTH. If there are multiple entries for one hour, the original loader
takes their mean. Prices are converted from USD/MWh to USD/kWh and each
hour is repeated 12 times. The same daily price profile is repeated
throughout every 30-day scenario.

## Representative dates

| Season | Solar | Wind |
|---|---|---|
| Spring | 2024-04-16 | 2020-05-07 |
| Summer | 2024-08-12 | 2020-06-14 |
| Autumn | 2024-10-22 | 2020-11-26 |
| Winter | 2024-01-04 | 2020-12-02 |

Supply annual source files or compatible data containing all the specified
dates. Renewable and price profiles repeat the representative days; this
is not a continuous 30-day historical weather replay. The stochastic
data center load is generated with fresh Gaussian noise each day using
the original NumPy random seed (42).

Research data sources: NREL NSRDB (solar), NREL Wind Toolkit (wind), and
ERCOT wholesale electricity prices. Obtain the original input files or
equivalent authorized data from these sources. Exact research results
require the original CSV contents and matching computational setup.

## Setup and run

Use Python 3.11 or 3.12 and install the tested dependency versions:

```bash
python -m pip install -r requirements.txt
python cpu/monte_carlo_baseline.py
```

Default: 10 scenarios per season (40 timed trajectories total), plus one
untimed summary trajectory per season.

For a custom scale:

```bash
python cpu/monte_carlo_baseline.py --scenarios 100
```

Full research benchmark sweep (may take many hours):

```bash
python cpu/monte_carlo_baseline.py --full-benchmark
```

This executes the original 5,000 / 10,000 / 15,000 / 20,000 / 25,000
scenarios per season, totaling 300,000 timed trajectories across all
five sweep points. The 25,000-scenario point alone contains 100,000
trajectories across four seasons. The seed is set once before the
untimed seasonal summaries and is not reset between sweep points.

Custom paths are supported:

```bash
python cpu/monte_carlo_baseline.py --data-dir ./my_data --output-dir ./my_results
python cpu/monte_carlo_baseline.py --solar-csv ./solar_input.csv --wind-csv ./wind_input.csv --price-csv ./price_input.csv --scenarios 10
```

The default output directory is `results/`. Each run overwrites the
seasonal summary and replaces the benchmark CSV as each sweep point
completes. Use a distinct output directory when preserving prior runs.

## Output formats

- `seasonal_summary.csv`: season, total_cost (USD), peak_load_mw,
  peak_ren_mw, grid_energy_mwh.
- `cpu_benchmark.csv`: scenarios_per_season, total_simulations,
  total_runtime_s, avg_runtime_per_sim_s, avg_runtime_per_sim_ms,
  simulations_per_second, checksum_cost (USD).

The original timing scope includes repeated CSV I/O and data preparation,
stochastic scenario generation, and the sequential state-dependent
numerical simulation. CSV result export and seasonal summaries are
outside the timed region. This baseline deliberately does not cache
inputs, vectorize the state loop, or parallelize scenarios. It is an
end-to-end reference, not a compute-only or hardware-normalized baseline.

The checksum is an aggregate cost diagnostic, not a complete correctness
proof. A matching checksum on the same input and RNG sequence is useful
for regression tests; it does not establish equivalence with another
implementation on its own.

The default .gitignore excludes local input CSVs and generated results.
Review sharing permissions before intentionally adding any research
datasets or measured results to Git.

## Synthetic demo (no research data redistribution)

From the repository root, run `python scripts/create_demo_data.py` to create
synthetic CSVs in `data/demo/`. Pass `--data-dir data/demo` to either CPU or
CUDA implementation. The demo is a schema-compatible smoke-test fixture,
not NREL/ ERCOT data, and cannot reproduce historical measurements.

For the CUDA executables, the default `data/` path resolves from the repository
root (current working directory), or pass `--data-dir` explicitly. Both CUDA
readers accept LF and CRLF line endings.
