# CUDA-Accelerated Monte Carlo Simulation

A high-performance scientific computing framework integrating mathematical modeling, stochastic simulation, GPU parallel computing, and computational performance optimization.

## Overview

This project develops a CUDA-accelerated Monte Carlo simulation framework for large-scale, long-horizon stochastic systems, with applications in microgrid operation and data center energy management.

The framework evaluates up to 100,000 independent stochastic scenarios over a 30-day simulation horizon, integrating renewable generation, battery energy storage, and variable data center workloads.

The project covers the complete computational workflow from mathematical modeling and numerical simulation to GPU parallelization, memory optimization, and performance benchmarking.

## Mathematical and Stochastic Modeling

- Mathematical modeling of dynamic energy systems
- Stochastic data center workload modeling
- Renewable generation and load modeling
- Battery state-of-charge (SOC) dynamics
- State-dependent charging and discharging constraints
- Time-series numerical simulation
- Operating cost modeling
- Monte Carlo-based uncertainty analysis

The mathematical formulation preserves temporal dependencies within each scenario while enabling parallel execution across independent scenarios.

## Key Features

- Large-scale Monte Carlo simulation
- Scenario-level GPU parallelization
- Sequential state-dependent numerical computation
- Coalesced GPU memory access
- CUDA constant memory utilization
- Host-to-device data transfer optimization
- CPU-GPU performance benchmarking
- End-to-end computational bottleneck analysis

## Computational Architecture

Three computational implementations are developed and evaluated.

### 1. Sequential CPU Baseline

- Python-based numerical simulation
- Sequential scenario and time-step computation
- Reference implementation for performance evaluation

### 2. Baseline CUDA Implementation

- One GPU thread per independent stochastic scenario
- Parallel execution across simulation scenarios
- Sequential state evolution within each GPU thread
- Time-major memory layout for coalesced memory access
- CUDA constant memory for shared electricity price profiles

### 3. Optimized CUDA Implementation

- Precomputed net-load input
- Reduced GPU global memory accesses
- Reduced GPU memory allocation overhead
- Optimized host-to-device data transfer
- Improved end-to-end computational efficiency

## Computational Workflow

Mathematical Modeling
    |
Stochastic Scenario Generation
    |
Numerical Simulation
    |
GPU Parallelization
    |
Memory and Data Transfer Optimization
    |
Performance Benchmarking
    |
Computational Bottleneck Analysis

## Experimental Setup

| Parameter | Configuration |
|---|---|
| CPU Baseline | Intel Core i7-4510U |
| GPU | NVIDIA A100-SXM4-80GB |
| Computing Platform | SMU NVIDIA SuperPOD |
| CUDA Toolkit | 12.8 |
| Compiler Optimization | -O3 |
| GPU Architecture | sm_80 |
| Simulation Horizon | 30 days |
| Time Resolution | 5 minutes |
| Time Steps per Scenario | 8,640 |
| Seasonal Datasets | 4 |
| Maximum Total Scenarios | 100,000 |

## Performance Results

### End-to-End Performance

| Implementation | Runtime |
|---|---:|
| Sequential Python CPU | 24,927.36 s |
| Baseline CUDA | 224.63 s |
| Optimized CUDA | 148.52 s |

The CPU and CUDA implementations were evaluated on different hardware platforms. The CPU implementation serves as a sequential reference rather than a hardware-normalized comparison.

### CUDA Optimization Results

| Metric | Baseline CUDA | Optimized CUDA | Reduction |
|---|---:|---:|---:|
| End-to-End Runtime | 224.63 s | 148.52 s | 33.9% |
| Kernel Runtime | 6.762 ms | 5.368 ms | 20.6% |
| Host-to-Device Transfer | 384.27 ms | 99.55 ms | 74.1% |

Kernel and memory transfer measurements are averaged across four seasonal datasets at 25,000 scenarios per season.

### Key Achievements

- Successfully evaluated 100,000 stochastic simulation scenarios
- Processed 864 million scenario-time steps
- Achieved 1.51x end-to-end speedup over baseline CUDA
- Achieved 1.26x kernel-level speedup at 25,000 scenarios per season
- Reduced host-to-device transfer time by 74.1%
- Reduced large GPU input arrays from four to one

## Performance Bottleneck Analysis

GPU acceleration significantly reduces the computational cost of numerical simulation.

After accelerating the simulation kernel, the dominant computational bottleneck shifts to CPU-side stochastic scenario generation and data movement.

The results demonstrate the importance of optimizing the complete computational pipeline rather than focusing exclusively on GPU kernel execution.

## Technical Skills

| Category | Skills |
|---|---|
| Mathematical Methods | Mathematical Modeling, Stochastic Modeling |
| Numerical Methods | Monte Carlo Simulation, Numerical Simulation |
| Programming | Python, CUDA |
| High-Performance Computing | GPU Programming, Parallel Computing |
| Computational Optimization | Memory Optimization, Data Transfer Optimization |
| Performance Engineering | Benchmarking, Bottleneck Analysis |
| System Modeling | Dynamic Systems, Time-Series Simulation |

## Potential Applications

- High-Performance Computing (HPC)
- Scientific and Engineering Computing
- Large-Scale Stochastic Simulation
- Industrial Digital Twins
- Energy Systems Modeling
- Green Cloud Computing
- Data Center Energy Management
- Computational Risk and Uncertainty Analysis

## Future Improvements

- Parallel CPU-side scenario generation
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
