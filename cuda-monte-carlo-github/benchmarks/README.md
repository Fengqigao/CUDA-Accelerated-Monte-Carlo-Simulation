# Historical CUDA benchmark

The files in `raw/` are the original supplied program logs, not measurements
made by this repository refactoring. Each log contains 20 cases: five scenario
counts times four seasons. The full sweep evaluates 300,000 trajectories.
The largest individual scale evaluates 100,000 trajectories across all seasons.

`historical_per_season.csv`, `historical_seasonal_means.csv`, and
`historical_wall_clock.csv` are parsed directly from those logs. Recreate
them from the repository root:

```bash
python scripts/parse_benchmarks.py
```

## Timing definitions

- Generation: host-side allocation and generation of scenario arrays,
  not the seasonal renewable CSV loading.
- H2D: copies of large scenario arrays (excludes shared price constant copy).
- Kernel: CUDA event elapsed time for the kernel, not end-to-end runtime.
- D2H: output cost copying.
- Device phase: wall-clock from just before price copy and allocation to
  completion of D2H, excluding generation, checksum, and cleanup.
- Overall wall-clock: complete five-point sweep, including seasonal input
  reads, generation, kernel and cleanup, but excluding the one-time price
  load. Newly added CSV export is outside this timer.

The supplied logs report 224.63 s for the baseline and 148.52 s for the
optimized sweep. Four-season means at 25,000 scenarios per season are
384.27 / 99.795 ms for H2D and 6.762425 / 5.368475 ms for the kernel.
The maximum absolute checksum difference over all 20 matched cases is
0.0059 USD; aggregate checksum agreement is a diagnostic, not a proof of
per-scenario equivalence.

The logs are from earlier research execution; the GPU model and CUDA
toolkit configuration (A100, CUDA 12.8, -O3, sm_80) are recorded in the
supplied manuscript and run script, not independently verified from the
log files themselves. These figures must not be presented as newly measured
results. The Python reference was historically run on different hardware
and includes repeated CSV I/O, so it is not a compute-only or
hardware-normalized comparison.

The manuscript draft reports a few H2D averages that differ from the
supplied logs (e.g. optimized 25,000: 99.55 vs 99.795 ms). This repository's
tables use the supplied logs and retain the originals for traceability.
