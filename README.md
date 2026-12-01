<div align="center">

# Vina-CUDA with Scaffold Restraints (`Vina-CUDA-tether`)

**Native NVIDIA CUDA port of flat-bottom position & dihedral scaffold tethering — with an upstream shared-memory race fix (`0` `compute-sanitizer` hazards) and full CLI parity to `AutoDock-Vina-tether`.**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Backend](https://img.shields.io/badge/Backend-NVIDIA_CUDA-A855F7.svg)](#build--quickstart-linux)
[![Main Hub](https://img.shields.io/badge/Main_Hub-AutoDock--Vina--tether-0EA5E9.svg)](https://github.com/melihcimen/AutoDock-Vina-tether)
[![OpenCL Port](https://img.shields.io/badge/OpenCL_Port-Vina--GPU--2.1--tether-10B981.svg)](https://github.com/melihcimen/Vina-GPU-2.1-tether)

[Overview](#overview) • [Upstream Race Fix](#critical-upstream-shared-memory-race-fix) • [3D X-Ray Visual](#real-3d-x-ray-example-valid-rescue-vs-flip-trap) • [Build & Quickstart](#build--quickstart-linux) • [Tether CLI Reference](#tether-cli-reference) • [Upstream Docs](#upstream-vina-cuda-documentation)

</div>

---

## Overview

This repository is the **native NVIDIA CUDA port** of the scaffold-restrained docking engine developed in **[`AutoDock-Vina-tether`](https://github.com/melihcimen/AutoDock-Vina-tether)**, built on top of [Vina-CUDA v1.1](https://github.com/HPCLab-933/Vina-CUDA).

It runs smooth $C^1$ **flat-bottom quadratic position and dihedral restraints** directly inside the CUDA BFGS / RILC-BFGS kernels (both single-thread and 32-thread cooperative paths) so conserved congeneric-series scaffolds stay near 3D template anchors while new R-groups explore freely—always reporting clean, penalty-free Vina affinities alongside per-atom `REMARK TETHER DEV` audits.

<p align="center">
  <img src="docs/media/blind_vs_tethered.gif" alt="Blind Docking vs. Scaffold-Tethered Docking" width="92%">
</p>

> [!NOTE]
> **[`AutoDock-Vina-tether`](https://github.com/melihcimen/AutoDock-Vina-tether)** is the main project hub for the full scientific method, benchmark ledger ([`HEADLINE.md`](https://github.com/melihcimen/AutoDock-Vina-tether/blob/vs-screen/benchmark/HEADLINE.md)), audit checklist, and limitations. This repository provides the drop-in CUDA engine with identical tether flags and defaults.
>
> **Scope:** Scaffold tethering is ported into `Vina-CUDA_v1.1/`. (`Vina-CUDA_v1.0/`, `QuickVina2-CUDA/`, and `QuickVina-W-CUDA/` remain upstream.)

---

## Critical Upstream Shared-Memory Race Fix

> [!IMPORTANT]
> While porting scaffold restraints into `Vina-CUDA_v1.1/inc/cuda/quasi_newton.cuh`, we identified a **shared-memory race condition in upstream `Vina-CUDA`'s `bfgs_optimized` kernel**: five arrays (`g_new`, `x_new`, `g_orig`, `x_orig`, `p`) were declared `__shared__` (one shared copy per block) even though `--rilc_bfgs 0` runs 32 independent Monte Carlo trajectories per block, causing trajectories to overwrite one another's intermediate BFGS state.
>
> Giving each trajectory its own slice resolved the bug:
> - `compute-sanitizer --tool racecheck`: **hazards → 0 hazards** (`--rilc_bfgs 0`)
> - `--rilc_bfgs 1`: **aborts → runs cleanly**
> - Blind docking success across 72 benchmark ligands: **`43/72 (59.7%)` → `55/72 (76.4%)`**
>
> This is an upstream optimizer fix rather than a tethering effect, and is the single largest measured change in this fork.

---

## How the Restraint Works on CUDA

Inside `Vina-CUDA_v1.1/inc/cuda/quasi_newton.cuh`, the flat-bottom quadratic energy and analytical gradient are added directly into the device optimizer:

$$E_{\text{pos}} = \sum_i k \cdot \max\!\left(0,\; \|\mathbf{r}_i - \mathbf{r}_{\text{ref},i}\| - \text{tol}\right)^2, \qquad E_{\text{dih}} = \sum_j k_{\text{dih}} \cdot \max\!\left(0,\; \left|\operatorname{wrap}(\theta_j - \theta_{\text{ref},j})\right| - \text{tol}_{\text{dih}}\right)^2$$

<p align="center">
  <img src="docs/media/flat_bottom_potential.gif" alt="Flat-Bottom Quadratic Restraint Potential" width="92%">
</p>

### Real 3D X-Ray Example: Valid Rescue vs. Flip Trap

The 360° 3D overlay below was generated directly with **`Vina-CUDA-tether`** on real RCSB PDB X-ray crystal structures (docked from prospective SMILES→3D conformers):
- **Left (`BRD4`, PDB `3MXF` / JQ1 — Valid Use):** Blind CUDA flips the ligand (`7.14 Å`); tethering the conserved scaffold recovers the crystal pose to **`0.47 Å`**.
- **Right (`CDK2`, PDB `2A4L` / Roscovitine — Misuse / Flip Trap):** Roscovitine shares the same purine ring as `1H1Q`, but its experimental binding mode is rotated in the pocket—forcing the template anchors locks it into the wrong orientation (`5.55 Å`).

<p align="center">
  <img src="docs/media/crystal_3d_overlay.gif" alt="Real 3D X-Ray Crystal Overlay from Vina-CUDA-tether" width="92%">
</p>

<details>
<summary><b>Three-Engine Ecosystem & 5-Step Pipeline Diagram</b></summary>
<br>
<p align="center">
  <img src="docs/media/ecosystem_pipeline.png" alt="Three-Engine Ecosystem and Workflow" width="96%">
</p>
</details>

---

## Build & Quickstart (Linux)

### 1. Build `Vina-CUDA_v1.1` from Source

```bash
git clone https://github.com/melihcimen/Vina-CUDA-tether.git
cd Vina-CUDA-tether/Vina-CUDA_v1.1

# Edit WORK_DIR, BOOST_LIB_PATH, NVCC_COMPILER, and GPU arch (-arch=sm_89, etc.) in Makefile as needed,
# or override directly on the command line (works with system CUDA toolkits e.g. CUDA 12.x / 13.x):
make clean
make source -j8 \
    NVCC_COMPILER=/usr/local/cuda/bin/nvcc \
    OPTION="-arch=sm_89 -Xcompiler -w -DBOOST_TIMER_ENABLE_DEPRECATED"
```

> [!TIP]
> Match `-arch=sm_XX` to your NVIDIA GPU (e.g., `sm_80` for A100, `sm_86` for RTX 30xx, `sm_89` for RTX 40xx), and set `ulimit -s unlimited` (or `ulimit -s 8192`) before running.

### 2. Single-Ligand Tethered Docking

```bash
ulimit -s unlimited

# Step 1: Align an analog onto a crystallized template and write anchor coords
./Vina-GPU-2-1-CUDA --prepare_tether \
    --ref template.mol2 --analog analog.mol2 \
    --scaffold_mol2 core.mol2 \
    --out_ligand aligned.mol2 --out_ref analog_ref.txt

# Step 2: Convert aligned.mol2 -> aligned.pdbqt (Meeko) and dock on NVIDIA GPU
./Vina-GPU-2-1-CUDA \
    --receptor receptor.pdbqt \
    --ligand aligned.pdbqt \
    --out docked.pdbqt \
    --center_x 10.0 --center_y 20.0 --center_z 15.0 \
    --size_x 18.0 --size_y 18.0 --size_z 18.0 \
    --thread 8000 --rilc_bfgs 0 --seed 42 \
    --tether_reference analog_ref.txt --tether_k 5.0 --tether_tol 0.5
```

### 3. Batch Screening (`--ligand_directory` + `--ref_dir`)

```bash
./Vina-GPU-2-1-CUDA \
    --receptor receptor.pdbqt \
    --ligand_directory ./ligands_pdbqt \
    --output_directory ./docked_out \
    --ref_dir ./tether_refs \
    --out_table results_summary.csv \
    --center_x 10.0 --center_y 20.0 --center_z 15.0 \
    --size_x 18.0 --size_y 18.0 --size_z 18.0 \
    --thread 8000 --rilc_bfgs 0 --seed 42 \
    --tether_k 5.0 --tether_tol 0.5
```

> [!WARNING]
> **Three Practical Notes:**
> 1. **`--tether_file` uses Vina's internal movable atom order**, NOT PDBQT file line numbers (see [`AutoDock-Vina-tether` — A trap in `--tether_file`](https://github.com/melihcimen/AutoDock-Vina-tether#important-a-trap-in---tether_file)). Always generate `--tether_file` via `benchmark/make_tether_file.py` in the CPU repository.
> 2. **Use `--rilc_bfgs 0`** for the race-checked standard BFGS kernel (`compute-sanitizer --tool racecheck`: 0 hazards). `--rilc_bfgs 1` is significantly faster on large batches via cooperative warp execution, though upstream `rilc_bfgs_update` has not been race-audited to the same level.
> 3. **Use `--tether_rank clean` (default)** when exact pose-filtering parity with CPU `AutoDock-Vina-tether` is required (see [Limitation #8](https://github.com/melihcimen/AutoDock-Vina-tether#limitations-and-negative-results)).

---

## Tether CLI Reference

| Flag | Default | Description |
| :--- | :---: | :--- |
| `--tether_reference <file>` | — | Coordinate-based scaffold anchors (`x y z`); resolved internally against loaded ligand coords |
| `--tether_file <file>` | — | Atom-indexed anchors (`atom x y z tol`) using Vina's internal movable atom indices |
| `--tether_k <float>` | `5.0` | Position tether force constant (`kcal/mol/Å²`); `0` disables restraint |
| `--tether_tol <float>` | `0.5` | Flat-bottom tolerance radius (`Å`) with zero penalty |
| `--tether_resolve_tol <float>` | `0.3` | Coordinate-matching refusal radius for `--tether_reference` (`Å`) |
| `--tether_ambiguity_tol <float>` | `0.5` | Minimum gap between nearest and second-nearest atom matches (`Å`) |
| `--tether_rank <mode>` | `clean` | Output ranking mode: `clean`, `penalized`, `filtered`, `deviation` |
| `--dihedral_tether_file <file>` | — | Torsion-angle tether file (`torsion_index ref_deg [tol_deg]`) |
| `--dihedral_tether_k <float>` | `5.0` | Dihedral tether force constant (`kcal/mol/rad²`) |
| `--dihedral_tether_tol <float>` | `10.0` | Default dihedral flat-bottom tolerance (`degrees`) |
| `--ref_dir <dir>` | — | Batch mode directory of `<stem>_ref.txt` files paired with `--ligand_directory` |
| `--out_table <csv>` | — | Batch CSV summary (`id, tethered, affinity, num_modes, status`) |
| `--prepare_tether` / `--cluster_ligands` | `off` | Built-in C++ scaffold clustering, subgraph matching & Kabsch alignment tools |

What is upstream vs. added is documented file-by-file in [`CHANGES.md`](CHANGES.md).

---

## Upstream Vina-CUDA Documentation

<details>
<summary><b>Click to expand the original upstream Vina-CUDA documentation (Architecture, Benchmarks, Tutorials, Multi-GPU & Changelog)</b></summary>

<br>

# Vina-CUDA
## Introduction
In this project, we propose **Vina-CUDA, QuickVina2-CUDA, and QuickVina-W-CUDA** based on [Vina-GPU 2.1, QuickVina2-GPU 2.1, and QuickVina-W-GPU 2.1](https://github.com/DeltaGroupNJUPT/Vina-GPU-2.1), which aims to further enhance Vina-GPU 2.1 and its variants docking speed by optimizing its core algorithms through deep utilization of GPU hardware features, thereby reducing the cost of virtual screening and increasing the efficiency of drug design.

![Vina-CUDA](./image/Vina-CUDA.png)

## Case Study
The AutoDock-GPU dataset includes diverse compounds from databases such as CASF-2013 and PDB, spanning a wide range of ligand complexities and target characteristics.

### Environment and Parameter Configuration
Software: CUDA version 12.2, BOOST version 1.77.0, 192GB of RAM, and gcc version 9.4.0. Receptors prepared with ADFRsuite `prepare_receptor`; ligands prepared with Meeko (`mk_prepare_ligand.py -i ligand.sdf -o ligand.pdbqt`).

### Acceleration and Accuracy of Vina-CUDA and its Derivatives
* Runtime acceleration compared with Vina-GPU 2.1 across AutoDock-GPU, CASF-2016, PPARG, Astex, and PoseBusters:
![Vina-CUDA runtime](./image/docking_runtime_for_program_update.png)

* Accuracy comparison on the AutoDock-GPU dataset:
![Vina-CUDA accuracy](./image/Autodck-GPU-RSMD-SCORE-Result.png)

## Tutorials (Linux)
**Note:** At least 8M stack size is needed (`ulimit -s 8192`).
1. Install Boost, CUDA Toolkit, GCC, and Python 3 (optional, for `Multi_GPU_docking.py`).
2. Inside `Vina-CUDA_v1.1` (or `QuickVina2-CUDA` / `QuickVina-W-CUDA`), configure `WORK_DIR`, `BOOST_LIB_PATH`, `NVCC_COMPILER`, `GRID_DIM` (`GRID_DIM1*GRID_DIM2 == thread`), and box size (`-DSMALL_BOX` / `-DLARGE_BOX`) in `Makefile`.
3. Run `make clean && make source -j8`, then run with `--config ./input_file_example/1u1b_config.txt`.

| Compile Option | Description |
| :--- | :--- |
| `-g` | Debug symbols |
| `-DTIME_ANALYSIS` | Output runtime analysis in `gpu_runtime.log` |
| `-DDISPLAY_ADDITION_INFO` | Print additional diagnostics |
| `-DGRID_DIM1/2` | Kernel grid size (`GRID_DIM1 * GRID_DIM2 == thread`) |
| `-DSMALL_BOX` | Box volume `< 30×30×30` (lower GPU memory) |
| `-DLARGE_BOX` | Box volume `< 70×70×70` (higher GPU memory) |

## Multi-GPU Docking Usage
1. Open `Multi_GPU_Docking_Procedure/Multi_GPU_docking.py` (based on PyVina).
2. Configure paths to the binary, ligand library, receptor, `GPU_ID`, and `thread`.
3. Run `python3 Multi_GPU_docking.py` and inspect `output/`.

## Upstream Command Usage & Limitations
| Argument | Description | Default |
| :--- | :--- | :---: |
| `--config` | Config file (`.txt`) | — |
| `--receptor` / `--ligand` | Receptor / single ligand `.pdbqt` | — |
| `--ligand_directory` / `--output_directory` | Batch input / output directories | — |
| `--thread` | Parallel docking lanes | `8192` (`<= 10000`) |
| `--search_depth` | Search iterations per lane | heuristic |
| `--center_x/y/z`, `--size_x/y/z` | Search box center & dimensions | `<= 70×70×70` |
| `--rilc_bfgs` | `1` = RILC-BFGS, `0` = BFGS | `1` |

Upstream notes: GPU memory limits threads `<= 10,000`, box `<= 70×70×70`, ligand atoms `<= 100`.

## Upstream Changelog
* `2024-10-12`: Release Vina-CUDA v1.0.
* `2024-11-21`: Added QuickVina-W-CUDA and QuickVina2-CUDA.
* `2025-01-10`: Release Vina-CUDA v1.1 (added optimized BFGS algorithm).

</details>

---

## License & Citations

Distributed under the **Apache License 2.0** (`LICENSE` unchanged). See [`CHANGES.md`](CHANGES.md) for upstream attribution.

* Li, C.; Wang, Y.; Xing, H.; Wang, Y.; Wang, Y.; Ye, J. *"Vina-CUDA: An Efficient Program with in-Depth Utilization of GPU to Accelerate Molecular Docking."* J. Chem. Inf. Model. 2025, 65, 10, 4751–4759. DOI: [10.1021/acs.jcim.4c01933](https://doi.org/10.1021/acs.jcim.4c01933).
* Trott, O. & Olson, A. J. *"AutoDock Vina: improving the speed and accuracy of docking with a new scoring function, efficient optimization, and multithreading."* J. Comput. Chem. 31.2 (2010): 455–461.
* Tang, S. et al. *"Vina-GPU 2.1: towards further optimizing docking speed and precision of AutoDock Vina and its derivatives."* IEEE/ACM TCBB (2024).
