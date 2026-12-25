# CUDA-Accelerated Monte Carlo Simulation

High-performance stochastic simulation using CUDA for large-scale energy systems and data center workloads.

## Overview

This project implements a GPU-accelerated Monte Carlo simulation framework for long-horizon stochastic systems.

The framework evaluates up to 100,000 simulation scenarios over a 30-day horizon, integrating renewable generation, battery energy storage, and stochastic data center workloads.

## Key Features

- Scenario-level GPU parallelization
- Large-scale Monte Carlo simulation
- Sequential state-dependent system modeling
- Coalesced GPU memory access
- CUDA constant memory utilization
- Host-to-device data transfer optimization
- CPU-GPU performance benchmarking
- End-to-end performance bottleneck analysis

## Computational Architecture

Three implementations are developed and evaluated:

1. **CPU Baseline**
   - Sequential Python implementation
   - Reference for simulation logic and performance

2. **Baseline CUDA**
   - One GPU thread per stochastic scenario
   - Time-major memory layout
   - Parallel execution across independent scenarios

3. **Optimized CUDA**
   - Precomputed net-load inputs
   - Reduced global memory accesses
   - Reduced host-to-device data transfer
   - Improved end-to-end execution efficiency

## Experimental Setup

| Parameter | Configuration |
|---|---|
| GPU | NVIDIA A100-SXM4-80GB |
| CUDA Toolkit | 12.8 |
| Compiler Optimization | -O3 |
| GPU Architecture | sm_80 |
| Simulation Horizon | 30 days |
| Time Resolution | 5 minutes |
| Time Steps per Scenario | 8,640 |
| Maximum Total Scenarios | 100,000 |

## Performance Results

| Metric | Baseline CUDA | Optimized CUDA | Improvement |
|---|---:|---:|---:|
| End-to-End Runtime | 224.63 s | 148.52 s | 33.9% reduction |
| Kernel Runtime | 6.762 ms | 5.368 ms | 20.6% reduction |
| Host-to-Device Transfer | 384.27 ms | 99.55 ms | 74.1% reduction |

Kernel and memory transfer measurements are averaged across four seasonal datasets at 25,000 scenarios per season.

### Key Achievements

- 1.51x end-to-end speedup over the baseline CUDA implementation
- 1.26x kernel-level speedup
- 74.1% reduction in host-to-device transfer time
- Scalable simulation of 100,000 stochastic scenarios

## Performance Bottleneck Analysis

GPU acceleration significantly reduces numerical simulation time.

After accelerating the simulation kernel, the dominant computational bottleneck shifts to CPU-side scenario generation and data movement.

This highlights the importance of optimizing the entire computational pipeline rather than focusing exclusively on GPU kernels.

## Technical Skills

- CUDA / C++
- Python
- GPU Programming
- Parallel Computing
- Memory Optimization
- Performance Benchmarking
- Monte Carlo Simulation
- Scientific Computing

## Applications

- High-Performance Computing
- Scientific Simulation
- Energy Systems Modeling
- Green Cloud Computing
- Data Center Energy Management
- Industrial Digital Twins

## Future Improvements

- GPU-side stochastic data generation
- Pinned host memory
- Asynchronous memory transfers
- Overlapping computation and communication
- Multi-GPU execution

## Project Background

Graduate research project developed at Southern Methodist University (SMU).

## Contributors

- Fengqi Gao
- Jacob Fulcher
- Harrison McGovern
