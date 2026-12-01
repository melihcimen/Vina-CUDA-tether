# Vina-CUDA with scaffold restraints (NVIDIA CUDA)

[![build](https://github.com/melihcimen/Vina-CUDA-tether/actions/workflows/tether-ci.yml/badge.svg?branch=vs-screen)](https://github.com/melihcimen/Vina-CUDA-tether/actions/workflows/tether-ci.yml)

A native NVIDIA CUDA fork of [Vina-CUDA](https://github.com/HPCLab-933/Vina-CUDA) that adds flat-bottom scaffold restraints: part of a ligand can be kept near reference 3D coordinates (or restrained on selected torsion angles) while the rest of the molecule is searched normally on the GPU.

This repository is the **CUDA port** of the feature developed in **[AutoDock-Vina-tether](https://github.com/melihcimen/AutoDock-Vina-tether)**, which is the main project hub for the method, benchmark ledger ([`HEADLINE.md`](https://github.com/melihcimen/AutoDock-Vina-tether/blob/vs-screen/benchmark/HEADLINE.md)), audit checklist, and limitations. The sibling OpenCL port is in **[Vina-GPU-2.1-tether](https://github.com/melihcimen/Vina-GPU-2.1-tether)**. All three engines share the same tether flags and defaults (`k = 5.0`, `tol = 0.5 Å`).

![Blind docking vs. scaffold-tethered docking](docs/media/blind_vs_tethered.gif)

> [!NOTE]
> Scaffold restraints are ported into `Vina-CUDA_v1.1/`. (`Vina-CUDA_v1.0/`, `QuickVina2-CUDA/`, and `QuickVina-W-CUDA/` remain upstream.)

## Upstream shared-memory race fix

> [!IMPORTANT]
> While porting scaffold restraints into `Vina-CUDA_v1.1/inc/cuda/quasi_newton.cuh`, we found a shared-memory race condition in upstream `Vina-CUDA`'s `bfgs_optimized` kernel: five arrays (`g_new`, `x_new`, `g_orig`, `x_orig`, `p`) were declared `__shared__` (one copy per block) while `--rilc_bfgs 0` ran 32 independent trajectories per block, so trajectories overwrote each other's state.
>
> Giving each trajectory its own slice fixed the bug:
> - `compute-sanitizer --tool racecheck`: hazards → **0 hazards** (`--rilc_bfgs 0`)
> - `--rilc_bfgs 1`: aborts → runs
> - Blind docking success on 72 benchmark ligands: `43/72 (59.7%)` → **`55/72 (76.4%)`**
>
> This is an upstream optimizer fix rather than an effect of tethering, and it is the largest measured change in this fork.

## How the restraint works on CUDA

Inside `Vina-CUDA_v1.1/inc/cuda/quasi_newton.cuh`, the CUDA kernel adds a smooth flat-bottom quadratic penalty and analytical gradient directly into the device optimizer (supporting both single-thread and 32-thread cooperative paths):

```math
E_{\mathrm{pos}} = \sum_{i} k \cdot \max\left(0,\; \|\mathbf{r}_i - \mathbf{r}_{\mathrm{ref},i}\| - \mathrm{tol}\right)^2
```

```math
E_{\mathrm{dih}} = \sum_{j} k_{\mathrm{dih}} \cdot \max\left(0,\; \left|\mathrm{wrap}(\theta_j - \theta_{\mathrm{ref},j})\right| - \mathrm{tol}_{\mathrm{dih}}\right)^2
```

![Flat-bottom quadratic restraint curve and spring model](docs/media/flat_bottom_potential.gif)

### 3D X-ray example (generated with `Vina-CUDA-tether`)

The 360° overlay below compares blind vs. tethered poses from `Vina-CUDA-tether` on real RCSB PDB X-ray structures (starting from SMILES-generated 3D conformers):
- **Left (`BRD4`, PDB `3MXF` / JQ1 — conserved mode):** blind docking flips the molecule (`7.14 Å`), while tethering the shared core recovers the crystal pose (`0.47 Å`).
- **Right (`CDK2`, PDB `2A4L` / Roscovitine — flipped mode):** Roscovitine shares the same purine ring as `1H1Q`, but binds in a rotated orientation in the crystal, so forcing the template anchors locks it into the wrong pose (`5.55 Å`).

![3D X-ray pose comparison from Vina-CUDA-tether](docs/media/crystal_3d_overlay.gif)

## Build and quickstart (Linux)

```bash
git clone https://github.com/melihcimen/Vina-CUDA-tether.git
cd Vina-CUDA-tether/Vina-CUDA_v1.1

# Edit WORK_DIR / BOOST_LIB_PATH / NVCC_COMPILER in Makefile, or override on the command line:
make clean
make source -j8 \
    NVCC_COMPILER=/usr/local/cuda/bin/nvcc \
    OPTION="-arch=sm_89 -Xcompiler -w -DBOOST_TIMER_ENABLE_DEPRECATED"
```

Match `-arch=sm_XX` to your NVIDIA GPU (for example `sm_80` for A100, `sm_86` for RTX 30xx, `sm_89` for RTX 40xx), and run `ulimit -s unlimited` (or `ulimit -s 8192`) before docking.

### Single-ligand tethered docking

```bash
ulimit -s unlimited

# 1. Align an analog onto a known template and write anchor coordinates
./Vina-GPU-2-1-CUDA --prepare_tether \
    --ref template.mol2 --analog analog.mol2 \
    --scaffold_mol2 core.mol2 \
    --out_ligand aligned.mol2 --out_ref analog_ref.txt

# 2. Convert aligned.mol2 -> aligned.pdbqt (Meeko) and dock on GPU
./Vina-GPU-2-1-CUDA \
    --receptor receptor.pdbqt --ligand aligned.pdbqt --out docked.pdbqt \
    --center_x 10.0 --center_y 20.0 --center_z 15.0 \
    --size_x 18.0 --size_y 18.0 --size_z 18.0 \
    --thread 8000 --rilc_bfgs 0 --seed 42 \
    --tether_reference analog_ref.txt --tether_k 5.0 --tether_tol 0.5
```

### Batch screening (`--ligand_directory` + `--ref_dir`)

```bash
./Vina-GPU-2-1-CUDA \
    --receptor receptor.pdbqt \
    --ligand_directory ./ligands_pdbqt --output_directory ./docked_out \
    --ref_dir ./tether_refs --out_table results.csv \
    --center_x 10.0 --center_y 20.0 --center_z 15.0 \
    --size_x 18.0 --size_y 18.0 --size_z 18.0 \
    --thread 8000 --rilc_bfgs 0 --seed 42 \
    --tether_k 5.0 --tether_tol 0.5
```

> [!WARNING]
> 1. **`--tether_file` uses Vina's internal movable-atom numbering**, not PDBQT line numbers. Use `benchmark/make_tether_file.py` in [`AutoDock-Vina-tether`](https://github.com/melihcimen/AutoDock-Vina-tether#a-trap-in---tether_file) instead of writing indices by hand.
> 2. **Use `--rilc_bfgs 0`** for the race-checked BFGS path (`compute-sanitizer --tool racecheck`: 0 hazards). `--rilc_bfgs 1` is faster on large batches, though upstream `rilc_bfgs_update` has not been race-audited to the same level.
> 3. **Use `--tether_rank clean` (default)** when you need identical mode filtering across CPU and GPU engines (see [Limitation 8](https://github.com/melihcimen/AutoDock-Vina-tether#limitations-and-negative-results)).

## Tether CLI flags

| Flag | Default | Description |
| :--- | :---: | :--- |
| `--tether_reference <file>` | — | Coordinate-based anchors (`x y z`), resolved internally to ligand atoms |
| `--tether_file <file>` | — | Atom-indexed anchors (`atom x y z tol`) in Vina internal movable-atom order |
| `--tether_k <float>` | `5.0` | Position tether force constant (`kcal/mol/Å²`); `0` disables restraint |
| `--tether_tol <float>` | `0.5` | Flat-bottom tolerance radius (`Å`) |
| `--tether_resolve_tol <float>` | `0.3` | Matching radius for `--tether_reference` (`Å`) |
| `--tether_ambiguity_tol <float>` | `0.5` | Minimum gap to second-nearest atom match (`Å`) |
| `--tether_rank <mode>` | `clean` | Pose ranking: `clean`, `penalized`, `filtered`, or `deviation` |
| `--dihedral_tether_file <file>` | — | Torsion-angle tether file (`torsion_index ref_deg [tol_deg]`) |
| `--dihedral_tether_k <float>` | `5.0` | Dihedral force constant (`kcal/mol/rad²`) |
| `--dihedral_tether_tol <float>` | `10.0` | Default dihedral tolerance (`degrees`) |
| `--ref_dir <dir>` | — | Batch directory of `<stem>_ref.txt` files paired with `--ligand_directory` |
| `--out_table <csv>` | — | Batch results CSV (`id, tethered, affinity, num_modes, status`) |
| `--prepare_tether` / `--cluster_ligands` | `off` | Built-in C++ scaffold clustering, subgraph matching, and Kabsch alignment |

Added and modified files are listed in [`CHANGES.md`](CHANGES.md).

## Upstream Vina-CUDA documentation

<details>
<summary>Expand original upstream Vina-CUDA documentation (architecture, tutorials, multi-GPU, changelog)</summary>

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

## License and citations

Distributed under the Apache License 2.0 (`LICENSE` unchanged). See [`CHANGES.md`](CHANGES.md) for upstream attribution.

* Li, C.; Wang, Y.; Xing, H.; Wang, Y.; Wang, Y.; Ye, J. "Vina-CUDA: An Efficient Program with in-Depth Utilization of GPU to Accelerate Molecular Docking." *J. Chem. Inf. Model.* 2025, 65, 10, 4751–4759. DOI: [10.1021/acs.jcim.4c01933](https://doi.org/10.1021/acs.jcim.4c01933).
* Trott, O. & Olson, A. J. "AutoDock Vina: improving the speed and accuracy of docking with a new scoring function, efficient optimization, and multithreading." *J. Comput. Chem.* 31.2 (2010): 455–461.
* Tang, S. et al. "Vina-GPU 2.1: towards further optimizing docking speed and precision of AutoDock Vina and its derivatives." *IEEE/ACM TCBB* (2024).
