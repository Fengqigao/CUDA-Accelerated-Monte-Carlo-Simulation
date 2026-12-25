#!/bin/bash
#SBATCH --job-name=Microgrid_Sim
#SBATCH --output=slurm-%j.log
#SBATCH --error=slurm-%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1
#SBATCH --time=00:10:00

set -euo pipefail
# Submit from the repository root. Supply account/partition when required.
cd "${SLURM_SUBMIT_DIR:-$PWD}"
variant="${1:-optimized}"
case "$variant" in baseline|optimized) ;; *) echo "Expected baseline or optimized" >&2; exit 2 ;; esac
if [[ $# -gt 0 ]]; then shift; fi
module purge
module load gcc
module load cuda
mkdir -p build results
# A100 default; set GPU_ARCH when targeting a different supported architecture.
nvcc -O3 -std=c++14 -arch="${GPU_ARCH:-sm_80}" \
    "cuda/$variant/microgrid_simulation.cu" -o "build/cuda_$variant"
"build/cuda_$variant" --output "results/cuda_${variant}_${SLURM_JOB_ID:-local}.csv" "$@"
