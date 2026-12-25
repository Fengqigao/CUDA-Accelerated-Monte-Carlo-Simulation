"""Sequential 30-day Monte Carlo baseline for stochastic microgrid simulation.

The original numerical model, seasonal inputs and benchmark scope are preserved.
This reference intentionally rereads the source CSVs for every scenario.
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import pandas as pd

# =========================
# 1. Basic Settings
# =========================
STEPS_PER_DAY = 288
NUM_DAYS = 30
T = STEPS_PER_DAY * NUM_DAYS          # 30 days, 5-min resolution
DT = 5 / 60                           # hour
hours_day = np.arange(STEPS_PER_DAY) * DT

seasons = ["Spring", "Summer", "Autumn", "Winter"]
RANDOM_SEED = 42
FULL_SCENARIO_LIST = [5000, 10000, 15000, 20000, 25000]

# =========================
# 2. Portable file paths
# =========================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
SOLAR_CSV = DATA_DIR / "solar.csv"
WIND_CSV = DATA_DIR / "wind.csv"
PRICE_CSV = DATA_DIR / "electricity_prices.csv"

# =========================
# 3. Representative dates
# =========================
seasonal_dates = {
    "Spring": {"solar": "2024-04-16", "wind": "2020-05-07"},
    "Summer": {"solar": "2024-08-12", "wind": "2020-06-14"},
    "Autumn": {"solar": "2024-10-22", "wind": "2020-11-26"},
    "Winter": {"solar": "2024-01-04", "wind": "2020-12-02"},
}

# =========================
# 4. MW-level System Parameters
#    Internal unit remains kW / kWh
# =========================
P_ch_max = 1000.0            # kW = 1 MW
P_dis_max = 1000.0           # kW = 1 MW

SOC_init = 4000.0            # kWh = 4 MWh
SOC_min = 1000.0             # kWh = 1 MWh
SOC_max = 8000.0             # kWh = 8 MWh

eta_ch = 0.95
eta_dis = 0.95

# -------------------------
# Adaptive battery coefficients
# -------------------------
alpha_dis_min = 0.20
alpha_dis_max = 0.80
alpha_ch_min = 0.30
alpha_ch_max = 0.90

# =========================
# 5. Seasonal target levels
# =========================
seasonal_targets = {
    "Spring": {
        "pv_peak": 140.0,
        "wind_peak": 28.0,
        "base_load_level": 72.0,
        "dc_base_level": 42.0,
        "dc_sigma": 3.0,
    },
    "Summer": {
        "pv_peak": 175.0,
        "wind_peak": 23.0,
        "base_load_level": 88.0,
        "dc_base_level": 50.0,
        "dc_sigma": 4.0,
    },
    "Autumn": {
        "pv_peak": 120.0,
        "wind_peak": 32.0,
        "base_load_level": 68.0,
        "dc_base_level": 40.0,
        "dc_sigma": 3.0,
    },
    "Winter": {
        "pv_peak": 95.0,
        "wind_peak": 39.0,
        "base_load_level": 82.0,
        "dc_base_level": 46.0,
        "dc_sigma": 3.5,
    },
}

# =========================
# 6. MW-level scaling factors
# =========================
BASE_LOAD_SCALE = 3.0
DC_LOAD_SCALE   = 12.0
RENEWABLE_SCALE = 8.0

# =========================
# 7. Helpers
# =========================
def resample_to_288(arr):
    """Interpolate a daily profile to the original 288 time steps."""
    arr = np.asarray(arr, dtype=float)
    if len(arr) == STEPS_PER_DAY:
        return arr.copy()
    x_old = np.arange(len(arr))
    x_new = np.linspace(0, len(arr) - 1, STEPS_PER_DAY)
    return np.interp(x_new, x_old, arr)


def normalize_to_peak(arr, peak):
    """Scale a profile to its configured peak power."""
    arr = np.asarray(arr, dtype=float)
    max_val = np.max(arr)
    if max_val <= 1e-8:
        return np.zeros_like(arr)
    return peak * arr / max_val


def parse_hour_ending_to_int(v):
    """Parse ERCOT hour-ending values such as 01:00 or 1."""
    s = str(v).strip()
    if ":" in s:
        return int(s.split(":")[0])
    return int(float(s))

# =========================
# 8. Real-data loaders
# =========================
def load_solar_curve(csv_path, target_date, season):
    """Load the representative solar day from an NSRDB-format CSV."""
    df = pd.read_csv(csv_path, skiprows=2)
    df["datetime"] = pd.to_datetime(df[["Year", "Month", "Day", "Hour", "Minute"]])
    target_date = pd.to_datetime(target_date).date()
    day_df = df[df["datetime"].dt.date == target_date].copy().sort_values("datetime")

    if day_df.empty:
        raise ValueError(f"No solar data found for {target_date} in {csv_path}")

    solar_raw = day_df["GHI"].astype(float).to_numpy()
    solar_5min = resample_to_288(solar_raw)
    pv = normalize_to_peak(
        solar_5min,
        seasonal_targets[season]["pv_peak"] * RENEWABLE_SCALE
    )
    return pv


def load_wind_curve(csv_path, target_date, season):
    """Load a representative WTK wind day and apply the turbine curve."""
    df = pd.read_csv(csv_path, skiprows=1)
    df["datetime"] = pd.to_datetime(df[["Year", "Month", "Day", "Hour", "Minute"]])
    target_date = pd.to_datetime(target_date).date()
    day_df = df[df["datetime"].dt.date == target_date].copy().sort_values("datetime")

    if day_df.empty:
        raise ValueError(f"No wind data found for {target_date} in {csv_path}")

    col_candidates = [
        "wind speed at 100m (m/s)",
        "windspeed_100m",
        "wind_speed_100m",
    ]
    wind_col = None
    for c in col_candidates:
        if c in day_df.columns:
            wind_col = c
            break

    if wind_col is None:
        raise KeyError(f"Wind speed column not found. Available columns: {list(day_df.columns)}")

    ws = day_df[wind_col].astype(float).to_numpy()
    ws_5min = resample_to_288(ws)

    cut_in = 3.0
    rated = 12.0
    cut_out = 25.0
    wind_norm = np.zeros_like(ws_5min)

    mask1 = (ws_5min >= cut_in) & (ws_5min < rated)
    wind_norm[mask1] = ((ws_5min[mask1] - cut_in) / (rated - cut_in)) ** 3

    mask2 = (ws_5min >= rated) & (ws_5min <= cut_out)
    wind_norm[mask2] = 1.0

    wind = normalize_to_peak(
        wind_norm,
        seasonal_targets[season]["wind_peak"] * RENEWABLE_SCALE
    )
    return wind


def load_ercot_price_day(csv_path, settlement_point="HB_NORTH"):
    """Load hourly prices in USD/MWh and expand them to USD/kWh per step."""
    df = pd.read_csv(csv_path)
    req_cols = {"SettlementPoint", "SettlementPointPrice", "HourEnding"}
    missing = req_cols - set(df.columns)
    if missing:
        raise KeyError(f"Missing required price columns: {missing}")

    df = df[df["SettlementPoint"].astype(str).str.strip() == settlement_point].copy()
    if df.empty:
        raise ValueError(f"No rows found for settlement point {settlement_point}")

    df["HourEndingInt"] = df["HourEnding"].apply(parse_hour_ending_to_int)
    df["SettlementPointPrice"] = df["SettlementPointPrice"].astype(float)
    df = df.sort_values("HourEndingInt")

    price_hourly = df.groupby("HourEndingInt", as_index=False)["SettlementPointPrice"].mean()
    price_hourly = price_hourly.sort_values("HourEndingInt")

    if len(price_hourly) != 24:
        raise ValueError(f"Expected 24 hourly prices for {settlement_point}, got {len(price_hourly)}")

    price_hourly_kwh = price_hourly["SettlementPointPrice"].to_numpy() / 1000.0
    price_day = np.repeat(price_hourly_kwh, 12)
    return price_day

# =========================
# 9. Daily load generator
# =========================
def generate_daily_load_profiles(season, hours):
    """Generate deterministic base load and Gaussian stochastic data center load."""
    x = hours
    cfg = seasonal_targets[season]

    base_load_level = cfg["base_load_level"]
    dc_base_level = cfg["dc_base_level"]
    dc_sigma = cfg["dc_sigma"]

    morning_peak = 18 * np.exp(-0.5 * ((x - 8.0) / 1.8) ** 2)
    noon_peak = 10 * np.exp(-0.5 * ((x - 13.0) / 2.2) ** 2)
    evening_peak = 28 * np.exp(-0.5 * ((x - 19.0) / 2.0) ** 2)

    base_load = (
        base_load_level
        + morning_peak
        + noon_peak
        + evening_peak
        + 4 * np.sin(2 * np.pi * (x - 6) / 24)
    )

    dc_day_shape = 1 + 0.35 * np.exp(-0.5 * ((x - 14.0) / 3.0) ** 2)
    burst1 = 25 * np.exp(-0.5 * ((x - 13.5) / 1.2) ** 2)
    burst2 = 18 * np.exp(-0.5 * ((x - 17.5) / 1.0) ** 2)

    dc_base = dc_base_level * dc_day_shape + burst1 + burst2
    dc_var = np.random.normal(0.0, dc_sigma * 3.0, len(x))
    dc = np.maximum(dc_base + dc_var, 0.0)

    base_load *= BASE_LOAD_SCALE
    dc *= DC_LOAD_SCALE
    return base_load, dc

# =========================
# 10. Multi-day profile generator
# =========================
def generate_profiles_30days(season, hours_day, num_days):
    """Repeat representative profiles and draw fresh daily workload noise."""
    dates = seasonal_dates[season]

    # Re-read all three files for each scenario, matching the original benchmark.
    pv_day = load_solar_curve(SOLAR_CSV, dates["solar"], season)
    wind_day = load_wind_curve(WIND_CSV, dates["wind"], season)
    price_day = load_ercot_price_day(PRICE_CSV, settlement_point="HB_NORTH")

    pv_all = np.tile(pv_day, num_days)
    wind_all = np.tile(wind_day, num_days)
    price_all = np.tile(price_day, num_days)

    base_load_all = np.zeros(STEPS_PER_DAY * num_days)
    dc_all = np.zeros(STEPS_PER_DAY * num_days)

    for d in range(num_days):
        base_d, dc_d = generate_daily_load_profiles(season, hours_day)
        start = d * STEPS_PER_DAY
        end = (d + 1) * STEPS_PER_DAY
        base_load_all[start:end] = base_d
        dc_all[start:end] = dc_d

    return pv_all, wind_all, base_load_all, dc_all, price_all

# =========================
# 11. Single CPU Simulation (30 days)
# =========================
def run_single_simulation(season):
    """Run one sequential trajectory and return its total grid electricity cost."""
    pv, wind, base_load, dc, price = generate_profiles_30days(season, hours_day, NUM_DAYS)

    soc = SOC_init
    total_cost = 0.0

    for t in range(T):
        p_ren = pv[t] + wind[t]
        p_load = base_load[t] + dc[t]
        p_net = p_load - p_ren

        soc_ratio = (soc - SOC_min) / (SOC_max - SOC_min)
        soc_ratio = min(max(soc_ratio, 0.0), 1.0)

        alpha_dis = alpha_dis_min + (alpha_dis_max - alpha_dis_min) * soc_ratio
        alpha_ch = alpha_ch_min + (alpha_ch_max - alpha_ch_min) * (1.0 - soc_ratio)

        batt_power = 0.0

        if p_net > 0 and soc > SOC_min:
            max_discharge_by_soc = (soc - SOC_min) * eta_dis / DT
            batt_power = alpha_dis * min(p_net, P_dis_max, max_discharge_by_soc)
            soc -= batt_power / eta_dis * DT

        elif p_net < 0 and soc < SOC_max:
            surplus = -p_net
            max_charge_by_soc = (SOC_max - soc) / (eta_ch * DT)
            batt_power = -alpha_ch * min(surplus, P_ch_max, max_charge_by_soc)
            soc -= batt_power * eta_ch * DT

        else:
            batt_power = 0.0

        soc = min(max(soc, SOC_min), SOC_max)
        p_grid = max(0.0, p_net - batt_power)
        total_cost += p_grid * price[t] * DT

    return total_cost

# =========================
# 12. Seasonal summary (single 30-day run)
# =========================
def summarize_single_run(season):
    """Run one trajectory and return seasonal cost, power and energy metrics."""
    pv, wind, base_load, dc, price = generate_profiles_30days(season, hours_day, NUM_DAYS)

    soc = SOC_init
    total_cost = 0.0
    p_load_peak = 0.0
    p_ren_peak = 0.0
    grid_energy = 0.0

    for t in range(T):
        p_ren = pv[t] + wind[t]
        p_load = base_load[t] + dc[t]
        p_net = p_load - p_ren

        soc_ratio = (soc - SOC_min) / (SOC_max - SOC_min)
        soc_ratio = min(max(soc_ratio, 0.0), 1.0)

        alpha_dis = alpha_dis_min + (alpha_dis_max - alpha_dis_min) * soc_ratio
        alpha_ch = alpha_ch_min + (alpha_ch_max - alpha_ch_min) * (1.0 - soc_ratio)

        batt_power = 0.0
        if p_net > 0 and soc > SOC_min:
            max_discharge_by_soc = (soc - SOC_min) * eta_dis / DT
            batt_power = alpha_dis * min(p_net, P_dis_max, max_discharge_by_soc)
            soc -= batt_power / eta_dis * DT
        elif p_net < 0 and soc < SOC_max:
            surplus = -p_net
            max_charge_by_soc = (SOC_max - soc) / (eta_ch * DT)
            batt_power = -alpha_ch * min(surplus, P_ch_max, max_charge_by_soc)
            soc -= batt_power * eta_ch * DT

        soc = min(max(soc, SOC_min), SOC_max)
        p_grid = max(0.0, p_net - batt_power)

        total_cost += p_grid * price[t] * DT
        grid_energy += p_grid * DT
        p_load_peak = max(p_load_peak, p_load)
        p_ren_peak = max(p_ren_peak, p_ren)

    return {
        "total_cost": total_cost,
        "peak_load_mw": p_load_peak / 1000.0,
        "peak_ren_mw": p_ren_peak / 1000.0,
        "grid_energy_mwh": grid_energy / 1000.0,
    }

# =========================
# 13. Benchmark Function
# =========================
def benchmark_cpu(scenarios_per_season):
    """Time the original end-to-end CPU workload, including CSV loading."""
    start = time.perf_counter()

    total_runs = 0
    total_cost_sum = 0.0

    for season in seasons:
        for _ in range(scenarios_per_season):
            total_cost_sum += run_single_simulation(season)
            total_runs += 1

    end = time.perf_counter()

    total_time = end - start
    avg_time = total_time / total_runs
    throughput = total_runs / total_time

    return {
        "scenarios_per_season": scenarios_per_season,
        "total_simulations": total_runs,
        "total_runtime_s": total_time,
        "avg_runtime_per_sim_s": avg_time,
        "avg_runtime_per_sim_ms": avg_time * 1000,
        "simulations_per_second": throughput,
        "checksum_cost": total_cost_sum,
    }

# =========================
# 14. Command-line interface and CSV export
# =========================
def positive_int(value):
    """Validate positive scenario counts."""
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Scenario counts must be positive.")
    return number


def parse_args(argv=None):
    """Parse benchmark scale and data/output paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--scenarios", type=positive_int, default=10, metavar="N",
        help="Scenarios per season (default: 10; four seasons total).",
    )
    mode.add_argument(
        "--full-benchmark", action="store_true",
        help="Run the original five-point sweep (300,000 total simulations).",
    )
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR,
                        help="Directory containing the three input CSV files.")
    parser.add_argument("--solar-csv", type=Path,
                        help="Override the solar CSV path.")
    parser.add_argument("--wind-csv", type=Path,
                        help="Override the wind CSV path.")
    parser.add_argument("--price-csv", type=Path,
                        help="Override the electricity price CSV path.")
    parser.add_argument("--output-dir", type=Path,
                        default=PROJECT_ROOT / "results",
                        help="Directory for newly measured CSV results.")
    return parser.parse_args(argv)


def write_csv(path, rows):
    """Write nonempty result rows with stable column order."""
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    """Run seasonal summaries followed by the requested benchmark."""
    global SOLAR_CSV, WIND_CSV, PRICE_CSV

    args = parse_args(argv)
    SOLAR_CSV = args.solar_csv or args.data_dir / "solar.csv"
    WIND_CSV = args.wind_csv or args.data_dir / "wind.csv"
    PRICE_CSV = args.price_csv or args.data_dir / "electricity_prices.csv"

    missing = [path for path in (SOLAR_CSV, WIND_CSV, PRICE_CSV)
               if not path.is_file()]
    if missing:
        raise SystemExit(
            "Missing input CSV file(s):\n"
            + "\n".join(str(path) for path in missing)
            + "\nSee data/README.md for required formats."
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    # Preserve the original legacy NumPy RNG and draw order, including
    # the four untimed summary trajectories before the benchmark starts.
    np.random.seed(RANDOM_SEED)

    scenario_list = FULL_SCENARIO_LIST if args.full_benchmark else [args.scenarios]
    if args.full_benchmark:
        print("Full benchmark: 300,000 trajectories in total; may take many hours.",
              flush=True)

    print(f"\n========== Seasonal Summary ({NUM_DAYS} Days) ==========")
    seasonal_summary = []
    for season in seasons:
        summary = summarize_single_run(season)
        seasonal_summary.append({"season": season, **summary})
        print(
            f"{season:>8s} | "
            f"Total cost = {summary['total_cost']:10.3f} USD | "
            f"Peak load = {summary['peak_load_mw']:7.3f} MW | "
            f"Peak ren = {summary['peak_ren_mw']:7.3f} MW | "
            f"Grid energy = {summary['grid_energy_mwh']:8.3f} MWh"
        )
    write_csv(args.output_dir / "seasonal_summary.csv", seasonal_summary)

    print(f"\nRunning sequential CPU benchmark for {NUM_DAYS} days...", flush=True)
    results_table = []
    for n in scenario_list:
        result = benchmark_cpu(n)
        results_table.append(result)
        # Export outside the timed region; retain completed sweep points.
        write_csv(args.output_dir / "cpu_benchmark.csv", results_table)
        print(
            f"[Done] {n:5d} scenarios/season | "
            f"Total sims = {result['total_simulations']:6d} | "
            f"Runtime = {result['total_runtime_s']:8.4f} s | "
            f"Avg = {result['avg_runtime_per_sim_ms']:8.4f} ms/sim | "
            f"Throughput = {result['simulations_per_second']:10.2f} sims/s",
            flush=True,
        )

    print(f"\n========== CPU Performance Table ({NUM_DAYS} Days) ==========")
    print(f"{'Scen/Season':>12} | {'Total Sims':>10} | {'Runtime (s)':>12} | "
          f"{'Avg (ms/sim)':>14} | {'Sims/s':>12}")
    print("-" * 72)
    for r in results_table:
        print(
            f"{r['scenarios_per_season']:12d} | "
            f"{r['total_simulations']:10d} | "
            f"{r['total_runtime_s']:12.4f} | "
            f"{r['avg_runtime_per_sim_ms']:14.6f} | "
            f"{r['simulations_per_second']:12.2f}"
        )
    print(f"\nResults saved to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
