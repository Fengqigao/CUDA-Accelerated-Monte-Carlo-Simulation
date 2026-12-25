"""Create small synthetic CSVs with the research input schema, not research data."""
import argparse
import csv
import math
from pathlib import Path

SOLAR_DATES = [(2024, 4, 16), (2024, 8, 12), (2024, 10, 22), (2024, 1, 4)]
WIND_DATES = [(2020, 5, 7), (2020, 6, 14), (2020, 11, 26), (2020, 12, 2)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/demo"))
    args = parser.parse_args()
    d = args.output_dir
    d.mkdir(parents=True, exist_ok=True)
    names = ["solar.csv", "wind.csv", "electricity_prices.csv"]
    if any((d / name).exists() for name in names):
        parser.error("Refusing to overwrite existing input files. Choose a new directory.")
    with (d / names[0]).open("w", newline="", encoding="utf-8") as f:
        f.write("synthetic demo,not NSRDB data\nsynthetic demo,not for research claims\n")
        w = csv.writer(f)
        w.writerow(["Year", "Month", "Day", "Hour", "Minute", "GHI"])
        for date in SOLAR_DATES:
            for t in range(48):
                h = t / 2
                ghi = max(0, 850 * math.sin(math.pi * (h - 6) / 12)) if 6 <= h <= 18 else 0
                w.writerow([*date, t // 2, 30*(t % 2), round(ghi, 4)])
    with (d / names[1]).open("w", newline="", encoding="utf-8") as f:
        f.write("synthetic demo,not Wind Toolkit data\n")
        w = csv.writer(f)
        w.writerow(["Year", "Month", "Day", "Hour", "Minute", "wind speed at 100m (m/s)"])
        for date in WIND_DATES:
            for h in range(24):
                w.writerow([*date, h, 0, round(7+2*math.cos(2*math.pi*h/24),4)])
    with (d / names[2]).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["SettlementPoint", "SettlementPointPrice", "HourEnding"])
        for h in range(1, 25):
            w.writerow(["HB_NORTH", 20+(30 if 17 <= h <= 21 else 0), f"{h}:00"])
    print(f"Synthetic demo inputs created in {d}. Do not use for historical comparisons.")


if __name__ == "__main__":
    main()
