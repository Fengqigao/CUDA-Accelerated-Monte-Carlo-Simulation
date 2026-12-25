"""Convert preserved historical CUDA logs into per-season and mean CSV files."""
import csv
import re
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmarks"
FIELDS = ["generation_ms", "h2d_ms", "kernel_ms", "d2h_ms",
          "device_phase_ms", "avg_kernel_ms_per_sim", "checksum_cost"]
SCALES = [5000, 10000, 15000, 20000, 25000]
SEASONS = ["Spring", "Summer", "Autumn", "Winter"]


def parse_log(path, variant):
    rows = []
    wall = None
    for line in path.read_text().splitlines():
        if line.startswith("Overall wall-clock time:"):
            wall = float(re.search(r"([\d.]+) s", line).group(1))
        if not line.startswith("Season "):
            continue
        parts = line.split("|")
        i = int(parts[0].split()[1])
        n = int(parts[1].split("=")[1])
        values = [float(piece.split("=")[1].split()[0]) for piece in parts[2:]]
        rows.append(dict(variant=variant, season=SEASONS[i], scenarios_per_season=n,
                         **dict(zip(FIELDS, values))))
    expected = {(s, n) for s in SEASONS for n in SCALES}
    if len(rows) != 20 or {(r["season"], r["scenarios_per_season"]) for r in rows} != expected or wall is None:
        raise ValueError(f"Incomplete or unexpected historical log: {path}")
    return rows, wall


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    all_rows, means, walls = [], [], []
    for variant in ("baseline", "optimized"):
        rows, wall = parse_log(BENCH / "raw" / f"{variant}_cuda.txt", variant)
        all_rows.extend(rows)
        walls.append({"variant": variant, "timed_trajectories": 300000,
                      "wall_clock_s": wall})
        for n in SCALES:
            chosen = [r for r in rows if r["scenarios_per_season"] == n]
            aggregate = {k: mean(r[k] for r in chosen) for k in FIELDS if k != "checksum_cost"}
            means.append(dict(variant=variant, scenarios_per_season=n, total_scenarios=4*n,
                              **aggregate))
    write_csv(BENCH / "historical_per_season.csv", all_rows)
    write_csv(BENCH / "historical_seasonal_means.csv", means)
    write_csv(BENCH / "historical_wall_clock.csv", walls)


if __name__ == "__main__":
    main()
