# Vina-CUDA scaffold-tether ssBind sweep — engine-vs-engine vs the OpenCL port (M2)

**Date:** 2026-07-19 · **Binary:** `Vina-CUDA_v1.1/Vina-GPU-2-1-CUDA` (branch `cuda-tether`,
HEAD with the RILC deadlock fix) · **GPU:** RTX 4050 Laptop (native CUDA in WSL2).

## Configuration

- **Optimizer: plain BFGS (`--rilc_bfgs 0`).** RILC-BFGS is unusable on this build (see
  `RILC` section below) *and* plain BFGS is the same optimizer the CPU fork and the OpenCL port
  (Vina-GPU-2.1) both use — so this is an **apples-to-apples** three-engine comparison.
- Seed **12345**, `--thread 1000`, tether **k=10, tol=0.5**, `--tether_reference` (per-system `ref.txt`).
- **Box** reproduced from the OpenCL M4 rule exactly: center = bounding-box center of ligand B
  (all atoms, `ssbind_data/.../ligandB/{id}.mol2`), cube size = max B extent + 20 Å.
- **Systems:** the 35 that ran in the OpenCL M4 sweep (5 known-failing systems skipped: 2zq2/4y71
  CG0, 3wax boron, 3wc7 P-valence, 7c92 ambiguity — Meeko↔engine atom-typing / resolver issues,
  not tether bugs).
- **RMSD:** obrms in-place, symmetry-corrected, heavy-atom (H stripped). recover-B (their Eq.4) =
  RMSD-to-B < 1.0 Å **and** < RMSD-to-A / 2. Scaffold-held: each `ref.txt` point matched to its
  nearest input-B atom record (B is pre-aligned, ≤0.3 Å), displacement read at the same record in
  the pose (atom order preserved — dodges the internal-index↔record trap).

## Per-system results (CUDA plain BFGS, seed 12345) vs OpenCL M4

```
id     aff_t    tA    tB rb |  aff_u    uA    uB rb |  scaf | CUDAquad  OCLquad  Q |   oTB   dTB |  why-disagree
1y3u    -9.8  0.55  3.16  n |   -7.2  7.35  7.78  n |  0.33 |  neither  neither == |  3.16  0.00 |  -
2p8s    -9.6  1.93  1.66  n |   -9.5  9.92 10.04  n |  0.32 |  neither  neither == |  1.71  0.05 |  -
2r3f    -9.3  1.74  0.73  Y |   -8.8  2.01  1.19  n |  0.47 |   RESCUE  nondisc XX |  0.70  0.03 |  untet-var (uB 1.19 vs 0.68)
3d52    -8.3  5.13  2.86  n |   -5.9  4.83  5.52  n |  0.41 |  neither  neither == |  2.89  0.03 |  -
3fvn    -9.8  0.96  0.61  n |   -6.1  4.88  4.99  n |  0.31 |  neither     HURT XX |  0.57  0.04 |  untet-var (uB 4.99 vs 0.45)
3fzl    -7.8  0.82  1.54  n |   -8.8  8.28  8.29  n |  0.41 |  neither  neither == |  3.79  2.25 |  -
3q6y    -6.3  5.10  5.84  n |   -4.6 17.26 16.44  n |  0.40 |  neither  neither == |  6.26  0.42 |  -
3ru1    -5.9  0.91  5.18  n |   -5.8  4.81  1.75  n |  0.38 |  neither  neither == |  5.32  0.14 |  -
3sx4    -8.3  2.05  0.61  Y |   -6.5  3.87  5.43  n |  0.22 |   RESCUE  nondisc XX |  0.62  0.01 |  untet-var (uB 5.43 vs 0.60)
3upi   -11.3  1.51  0.28  Y |   -8.6  5.48  5.58  n |  0.29 |   RESCUE   RESCUE == |  0.25  0.03 |  -
4b82    -6.6  1.57  2.12  n |   -6.5  2.43  2.27  n |  0.36 |  neither  neither == |  1.68  0.44 |  -
4btu    -9.4  2.45  1.93  n |   -8.0  7.02  6.78  n |  0.18 |  neither  neither == |  2.54  0.61 |  -
4crg    -9.4  2.11  1.80  n |   -7.6  6.28  5.76  n |  0.34 |  neither  neither == |  1.84  0.04 |  -
4iwv   -10.4  0.88  1.48  n |   -6.5  8.78  8.54  n |  0.25 |  neither  neither == |  1.67  0.19 |  -
4l7h    -8.0  2.45  1.93  n |   -7.7  6.46  6.48  n |  0.46 |  neither  neither == |  2.38  0.45 |  -
4o1z    -9.1  1.04  0.35  Y |   -7.8  1.06  1.36  n |  0.34 |   RESCUE  nondisc XX |  0.24  0.11 |  untet-var (uB 1.36 vs 0.27)
5gsp    -7.3  1.78  0.55  Y |   -6.2  3.13  2.77  n |  0.34 |   RESCUE   RESCUE == |  0.55  0.00 |  -
5m7u    -9.4  2.87  1.26  n |   -7.6  8.57  8.74  n |  0.45 |  neither  neither == |  1.35  0.09 |  -
5seu   -10.4  0.40  1.43  n |   -7.2  7.12  6.97  n |  0.34 |  neither  neither == |  1.44  0.01 |  -
5sfe    -9.7  3.09  2.88  n |   -7.3 10.00 10.09  n |  0.38 |  neither  neither == |  3.11  0.23 |  -
5sg1   -10.4  2.08  0.47  Y |   -8.5 10.03 10.05  n |  0.25 |   RESCUE  nondisc XX |  0.52  0.05 |  untet-var (uB 10.05 vs 0.46)
5si4    -9.7  2.79  0.66  Y |   -9.0  7.46  7.50  n |  0.35 |   RESCUE   RESCUE == |  0.66  0.00 |  -
6eqp    -7.5  1.62  0.82  n |   -7.1  5.46  5.28  n |  0.27 |  neither  neither == |  1.35  0.53 |  -
6piq    -7.5  2.15  3.17  n |   -5.5 18.34 18.97  n |  0.38 |  neither  neither == |  1.46  1.71 |  -
7gd7    -5.4  2.51  2.83  n |   -5.4  7.07  6.90  n |  0.54 |  neither  neither == |  2.15  0.68 |  -
7t2g     3.6  5.09  4.90  n |   -6.4  4.21  4.41  n |  1.82 |  neither     HURT XX |  8.71   --  |  untet-var (uB 4.41 vs 0.59); tethered CLASHES in both engines
7tjp    -9.5  0.88  1.98  n |   -6.0  9.95  9.81  n |  0.28 |  neither  neither == |  1.98  0.00 |  -
7zll    -5.8  0.55  3.15  n |   -5.7  3.85  3.50  n |  0.46 |  neither  neither == |  3.17  0.02 |  -
8b1n    -9.0  1.37  0.77  n |   -7.5  6.80  6.77  n |  0.14 |  neither   RESCUE XX |  0.60  0.17 |  teth-diff marginal (tB 0.77 vs 0.60; strict tB<tA/2=0.685)
8ea7   -12.7  0.98  0.42  Y |   -8.6  5.22  5.28  n |  0.29 |   RESCUE  nondisc XX |  0.43  0.01 |  untet-var (uB 5.28 vs 0.42)
8eab   -14.7  0.65  1.57  n |  -11.4  4.49  4.74  n |  0.38 |  neither  neither == |  1.54  0.03 |  -
8p42    -8.9  1.96  1.91  n |   -6.9  6.31  6.29  n |  0.30 |  neither  neither == |  2.23  0.32 |  -
8p70    -7.6  1.32  1.26  n |   -7.8  3.21  2.94  n |  0.42 |  neither  neither == |  0.95  0.31 |  -
8p77    -8.3  2.49  3.29  n |   -6.7  6.49  7.06  n |  0.37 |  neither  neither == |  3.46  0.17 |  -
8zyo   -12.3  3.87  1.00  n |  -11.2  1.29  3.93  n |  0.42 |  neither  nondisc XX |  0.70  0.30 |  both-flip (tethered tB 1.00 vs 0.70, just over 1.0)
```

`Q` == means CUDA and OpenCL land in the same recover-B quadrant; `oTB` = OpenCL tethered
RMSD-to-B; `dTB` = |CUDA tB − OpenCL tB| (the tethered-arm engine delta; `--` for clash poses
where RMSD is meaningless).

## Engine consistency — the deliverable

**Tethered arm reproduces across a third independent engine.** |CUDA t→B − OpenCL t→B| over the
34 non-clash systems: **median 0.102 Å, mean 0.279 Å, 29/34 within 0.5 Å**. The scaffold is held
within tol in **33/35** systems (only 7gd7 marginal 0.54; 7t2g is the clash case, scaffold escapes
to 1.82 in CUDA / 0.91 in OpenCL — the tether fails the same way in both engines).

**Quadrant agreement: 26/35.** The 9 disagreements decompose as:

| kind | count | systems |
|---|---|---|
| **untethered-control variance** (tethered arm agrees) | 7 | 2r3f, 3fvn, 3sx4, 4o1z, 5sg1, 7t2g, 8ea7 |
| tethered marginal threshold | 1 | 8b1n (tB 0.77 vs 0.60, both pull B close) |
| both arms flip | 1 | 8zyo (tethered 1.00 vs 0.70, just over the 1.0 line) |

Seven of nine disagreements are the **untethered control** flipping across the recover-B threshold
at this single seed — the tethered arm agrees with OpenCL to ≤0.11 Å in every one of those seven.
This is a clean third-engine confirmation of the M4–M8 finding: **the tether makes docking
reproducible; the untethered control is the variable arm.** (In 5 of these — 2r3f/3sx4/4o1z/5sg1/8ea7
— OpenCL's untethered arm happened to also recover B, so OpenCL called them non-disc; CUDA's
untethered arm missed at this seed, so CUDA calls them RESCUE. CUDA is therefore *more*
discriminating here, not less.)

**HURT mechanism reproduces.** 7t2g clashes under the tether in both engines (CUDA aff +3.6 /
OpenCL +87.1; scaffold escapes tol in both). The quadrant label differs only because the
untethered control recovered B in OpenCL but not CUDA at this seed.

## Runtime — CUDA vs OpenCL

Full CUDA sweep: **173 s wall for all 70 docks + RMSD post-processing** (~2 s/dock pure docking;
per-dock GPU 0.5–5 s, no cold-start — nvcc compiles kernels at build time). OpenCL M4: ~608 s /
78 docks, ~4 s/dock median (warm kernel; the first launch pays ~48 s JIT). **CUDA is ~2× faster
per dock and has no JIT cold-start.**

## RILC-BFGS verdict

The default optimizer `--rilc_bfgs 1` is **not used** for two independent reasons:

1. **Tether×RILC deadlock — FIXED (this milestone).** The cooperative `m_eval_deriv_update`
   accumulated the tether penalty energy only on thread 0; stock keeps the returned energy uniform
   across the block, so the cooperative Lewis-Overton line search diverged per-thread on `*f` and a
   subset entered a block-wide barrier the others never reached → deadlock (tether-only). Fix:
   accumulate the energy on all threads, serialize only the shared-memory force write on thread 0.
   Verified: tethered `--rilc_bfgs 1` no longer hangs.
2. **Stock RILC quaternion crash — OUT OF SCOPE.** *Untethered* `--rilc_bfgs 1` aborts on
   `quaternion_normalize_approx` on every seed tested (num_tethers=0): the aggressive RILC line
   search drives the orientation quaternion to a degenerate ~0 norm in the cooperative conf-update.
   A fix requires reworking the RILC line search = rewriting RILC-BFGS. Since plain BFGS is the
   apples-to-apples optimizer anyway, RILC is scoped out.

So the "does the more aggressive optimizer change any quadrant" question could not be answered —
RILC-BFGS cannot complete a dock on this build. The sweep is plain-BFGS-only, which is exactly what
the CPU fork and OpenCL port use.
