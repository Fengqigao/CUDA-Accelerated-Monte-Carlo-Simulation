# CUDA-Accelerated Monte Carlo Simulation

Scalable scientific computing for long-horizon stochastic systems, combining
mathematical modeling, CUDA parallelism, memory optimization, and HPC deployment.

This project models stochastic data center demand, renewable power, battery
state dynamics, and grid operating costs over 30 days. It evaluates independent
trajectories in parallel while preserving their sequential state evolution.

## Performance highlights

**100,000 scenarios at the largest scale · 8,640 time steps per scenario ·
864 million scenario-time steps**

Historical measurements on the NVIDIA A100 research platform, as documented
in the project manuscript and supplied CUDA logs:

| Metric | Baseline CUDA | Optimized CUDA | Reduction |
|---|---:|---:|---:|
| Full-sweep wall-clock time | 224.63 s | 148.52 s | 33.9% |
| Kernel time (25,000 scenarios/season, four-season mean) | 6.762 ms | 5.368 ms | 20.6% |
| H2D transfer (same scale and mean) | 384.27 ms | 99.795 ms | 74.0% |
| Large input array memory (same scale) | 3.456 GB | 0.864 GB | 75.0% (theoretical) |

The full five-point sweep totals 300,000 trajectories; 100,000 is the largest
individual scale across four seasons. The **1.51× end-to-end speedup** compares
the two CUDA implementations, not the Python reference. Source logs and parsed
results are in [benchmarks/](benchmarks/README.md).

## Modeling and computing workflow

```mermaid
flowchart LR
    A["Renewable, price and workload inputs"] --> B["Mathematical and stochastic modeling"]
    B --> C["30-day scenario generation"]
    C --> D["Sequential Python reference"]
    C --> E["Four-array CUDA baseline"]
    C --> F["Net-load CUDA optimization"]
    D --> G["Cost and performance analysis"]
    E --> G
    F --> G
```

- **Mathematical modeling:** state-dependent battery charge/discharge,
  energy balance, power and state bounds, and grid operating cost.
- **Stochastic modeling:** representative seasonal solar/wind profiles,
  hourly prices, deterministic base loads, and Gaussian workload variability.
- **Numerical simulation:** 5-minute time steps; 30-day state trajectories.
- **Parallel architecture:** one GPU thread per scenario, one sequential
  loop per thread. Time-major array layout coalesces accesses across scenarios.
- **GPU optimization:** precompute net load on the host, transfer one array
  instead of four, use constant memory for price, non-aliasing pointers,
  and precompute loop-invariant coefficients and reciprocals.
- **Performance engineering:** CUDA event timing, memory-transfer measurement,
  aggregate cost checksums, and Slurm batch deployment.

## Repository structure

```text
cpu/                    Sequential Python reference
cuda/baseline/          Original four-array CUDA approach
cuda/optimized/         Original net-load CUDA approach
cuda/benchmark_cli.hpp  Shared command-line and CSV interface
data/                   Input format and source documentation
benchmarks/             Historical raw logs and parsed CSV results
scripts/                Slurm, demo input generator, historical log parser
tests/                  CPU-side and host-side validation
CMakeLists.txt          CUDA build configuration
requirements.txt        Python dependencies
```

## Quick start

### 1. Data

For an executable smoke test without downloading any research datasets:

```bash
python scripts/create_demo_data.py
```

This creates explicitly synthetic inputs in `data/demo/`. They demonstrate
the code path but do not reproduce the measured research results.

For research runs, obtain the exact authorized source CSVs and place them
in `data/` as `solar.csv`, `wind.csv`, and `electricity_prices.csv`.
See [input format and representative dates](data/README.md). Raw source
datasets are not redistributed here.

### 2. CPU reference (Python 3.11/3.12)

```bash
python -m pip install -r requirements.txt
python cpu/monte_carlo_baseline.py --data-dir data/demo
```

The default is ten scenarios per season, 40 timed trajectories total.
Use `--scenarios N` to select a different size or `--full-benchmark` to run
the original five-point sweep. The full sequential Python sweep can take
many hours.

### 3. CUDA builds

Requirements: NVIDIA GPU, compatible CUDA Toolkit and compiler. The
original project used CUDA 12.8 and targeted an A100 (compute capability 8.0).
From the repository root, using CMake 3.18 or newer:

```bash
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=80
cmake --build build --parallel
mkdir -p results
./build/cuda_baseline --data-dir data/demo --output results/cuda_baseline.csv
./build/cuda_optimized --data-dir data/demo --output results/cuda_optimized.csv
```

Alternatively, build directly with NVCC from the repository root:

```bash
mkdir -p build results
nvcc -O3 -std=c++14 -arch=sm_80 cuda/baseline/microgrid_simulation.cu -o build/cuda_baseline
nvcc -O3 -std=c++14 -arch=sm_80 cuda/optimized/microgrid_simulation.cu -o build/cuda_optimized
```

Use a GPU architecture appropriate to your hardware; Windows users may
need the platform-specific executable path and compatible compiler setup.
Both programs default to 10 scenarios per season, support `--scenarios N`
(1–25,000) or `--full-benchmark`, and use the original 256-thread blocks.
Run the full experiment with real input files:

```bash
./build/cuda_baseline --full-benchmark --output results/full_baseline.csv
./build/cuda_optimized --full-benchmark --output results/full_optimized.csv
```

Use a GPU with sufficient memory; the baseline uses about 3.456 GB of
large input arrays at the largest per-season batch alone. Additional
allocations and runtime overhead also need space.

### 4. HPC / Slurm

Submit from the repository root after adapting module names and any
partition/account settings required by your cluster:

```bash
sbatch scripts/run_microgrid.sbatch baseline --data-dir data/demo
sbatch scripts/run_microgrid.sbatch optimized --full-benchmark
```

The second command expects the original CSVs in `data/`. The script
requests one GPU and compiles for A100 by default. Override job wall time
if needed, and set GPU_ARCH to use a different supported architecture.

## Evaluation and reproducibility

- Both CUDA variants use the same model, input data and C++ RNG strategy.
  The Python reference uses NumPy's legacy random stream; identical seed
  values across languages do not imply identical trajectory samples.
- Historical aggregate cost checksums agree to approximately 1e-10 relative
  error across the 20 matched cases. This is not a proof of per-scenario
  equivalence.
- The Python reference includes repeated data loading within the timing
  interval; the CUDA kernel timings do not. See
  [benchmark definitions](benchmarks/README.md) for exact timing boundaries.
- The archived CUDA logs are historical research results, not a new GPU
  benchmark. New test runs write separate output CSVs.
- Host and CPU smoke tests validate software paths but do not replace
  a full CUDA build, GPU execution, or a replicated hardware benchmark.

## Contributors

Fengqi Gao, Jacob Fulcher, and Harrison McGovern.

Graduate project at Southern Methodist University. The original implementation
and contributor attribution are preserved; the repository packaging adds
portability and reproducibility features. Confirm contributor authorization,
data redistribution rights, and the intended license before public release.

## Host-only smoke tests

On a system with Python dependencies and g++ (C++14), run:

```bash
python tests/smoke_test.py
python tests/smoke_test.py --data-dir data
```

The first uses temporary synthetic inputs; the second uses your authorized
research files. The test executes the Python reference at a tiny scale and
compiles an extracted C++ host-only harness for each CUDA source. It checks
that both host implementations construct byte-identical net-load arrays
for the same input and RNG sequence. It does not run CUDA device code.
