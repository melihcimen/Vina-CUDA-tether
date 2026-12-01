# Changes relative to upstream

This repository is a fork of [Vina-CUDA](https://github.com/HPCLab-933/Vina-CUDA),
which is itself built on [Vina-GPU 2.1](https://github.com/DeltaGroupNJUPT/Vina-GPU-2.1)
and on AutoDock Vina. All are distributed under the Apache License 2.0, and `LICENSE` is
unchanged. Upstream copyright is held by those authors; the AutoDock Vina source headers
retain the copyright of Dr. Oleg Trott and The Scripps Research Institute.

This file exists to satisfy Apache License 2.0 section 4(a). Anything not listed is
upstream.

This fork is the CUDA port of the restrained-docking feature developed in
[AutoDock-Vina-tether](https://github.com/melihcimen/AutoDock-Vina-tether), which is the
entry point for the method, the benchmark and the results.

## Added

`Vina-CUDA_v1.1/lib/` gains `tether.cpp/.h`, `dihedral_tether.cpp/.h`,
`prepare_tether.cpp/.h`, `cluster.cpp/.h`, `kabsch.cpp/.h`, `subgraph_match.cpp/.h`,
`smarts.cpp/.h`, `mol2.cpp/.h`. These are the same sources as in the CPU fork; the
non-docking subcommands produce byte-identical output across the three engines, which
the CPU fork's `test/engine_checks.sh` (E1, E2) checks.

## Modified upstream files

| File | Change |
|---|---|
| `Vina-CUDA_v1.1/inc/cuda/quasi_newton.cuh` | Tether energy and gradient on the device, and a fix to a shared-memory race described below |
| `Vina-CUDA_v1.1/lib/model.cpp`, `model.h` | Tether lists carried on the model |
| `Vina-CUDA_v1.1/lib/main_procedure_cu.cpp` | Tether data uploaded to the device |
| `Vina-CUDA_v1.1/inc/kernel2.h` | Kernel signature for the tether arrays |
| `Vina-CUDA_v1.1/main/main.cpp` | Command-line flags, kept identical to the CPU fork; the tethered pose window and the far-anchor warning are ported from the CPU engine |
| `Vina-CUDA_v1.1/Makefile` | Build the added sources |

## The shared-memory race

While porting the feature, five arrays in `bfgs_optimized` (`g_new`, `x_new`, `g_orig`,
`x_orig`, `p`) were found to be declared `__shared__`, that is one copy per block, while
`--rilc_bfgs 0` runs 32 independent Monte Carlo trajectories per block. Every trajectory
overwrote the others' intermediate state. Each trajectory now has its own slice.

Measured before and after the fix: `compute-sanitizer --tool racecheck` goes from
reporting hazards to 0 hazards, `--rilc_bfgs 1` goes from aborting to running, and blind
docking success over 72 ligands goes from 43/72 to 55/72. This is a defect in upstream
code, not in the added feature.

## Note on committed binaries

Upstream tracks a compiled binary in this tree, so it remains tracked. It is a local
build of the modified source and is not evidence of anything; rebuild from source.
