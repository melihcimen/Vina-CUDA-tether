# Vina-CUDA RILC-BFGS quaternion degeneracy — root cause, fix, and negative verdict (M3)

**Date:** 2026-07-19 · branch `cuda-tether` · binary `Vina-CUDA_v1.1/Vina-GPU-2-1-CUDA`.

## Objective and verdict

Goal: fix the stock RILC-BFGS crash so Vina-CUDA's real accelerated optimizer (`--rilc_bfgs 1`,
the default) runs, then measure its speed and test the tether under it.

**VERDICT: RILC-BFGS is unusable on this build and is NOT fixable within scope.** There are TWO
independent failures. I root-caused both and *fixed the first* (the quaternion degeneracy), but the
second — an out-of-bounds grid access driven by RILC's own aggressive stepping — is intrinsic to the
optimizer: bounding it neuters the very aggressiveness that would give RILC its speed (defeating the
measurement), and a proper fix means reworking the stock RILC line search / eval. **`--rilc_bfgs 0`
(plain BFGS) remains the honest, apples-to-apples config** — it is byte-identical to the CPU fork and
OpenCL port's optimizer and is proven unchanged here (2r3f tethered recover-B **0.733184**, identical
to M2, after every experiment below and the final revert).

## Layer 1 — the quaternion degeneracy (ROOT-CAUSED + FIXED)

**Mechanism (from instrumentation):** the failing block prints
`QDBG-A blk104 s=0 a=0 q=0,0,0,0` → `QDBG-B blk104 s=0 q=nan,nan,nan,nan`. The orientation
quaternion becomes **exactly (0,0,0,0)**; `quaternion_normalize_approx` then computes `a=sqrt(0)=0`
and divides `q[i] *= 1/a = 0·(1/0) = 0·∞ = NaN`. The NaN propagates to the coordinates.

A quaternion of exactly (0,0,0,0) is **impossible single-threaded** (`angle_to_quaternion` always
returns a unit quaternion; unit×unit stays unit) — so it can only come from a **data race**. The
cooperative RILC path runs one pose per block with all threads sharing `x->orientation`, and calls
`output_type_cl_increment → quaternion_increment` (a non-atomic multi-step read-modify-write:
`angle_to_quaternion` writes q, `multi_update` reads-and-writes q, `normalize` reads-and-writes q)
from **every thread** on that shared quaternion. Under RILC's large step-doubling the racing writes
occasionally cancel q to zero. Two racy sites: `line_search_lewisoverton_update` (the line search)
and `mutate_conf_cl_update` (the cooperative mutate). Plain BFGS never hits it — its backtracking
line search keeps steps ≤ 1 and uses the separate single-thread path.

**Fix (developed + validated, then reverted — see "Decision"):** serialize both cooperative conf
updates on thread 0 with a `__syncthreads` publish, plus a defensive floor guard in
`quaternion_normalize_approx` (never divide by ~0 → fall back to identity). Result: **quaternion
errors dropped to 0 on every seed**, and plain BFGS stayed byte-identical (recover-B 0.733184). The
exact patch is preserved at the end of this file.

## Layer 2 — out-of-bounds grid access (INTRINSIC, out of scope)

With the quaternion fixed, untethered `--rilc_bfgs 1` **still crashes on every seed** (host-side
`terminate called without an active exception`, 0 quaternion errors). `compute-sanitizer` pinpoints
it:

```
Program hit cudaErrorIllegalAddress (error 700) "an illegal memory access was encountered"
  on CUDA API call to cudaDeviceSynchronize
  Host Frame: kernel_monte  ->  main_procedure_cl
```

The RILC kernel does an **illegal memory access**. Step-trajectory instrumentation shows why: the
Lewis-Overton line search doubles the step `1→2→4→…→512` (its 10-iteration cap) without satisfying
Armijo, and subsequent steps overshoot to energies of **1.4e6**. These giant steps push ligand
atoms far outside the docking box; the grid-energy lookup then indexes the grid arrays **out of
bounds** → the kernel faults. (The sanitizer's "WDDM/Device not supported" lines are WSL limitations
of full memcheck; the API error 700 is still reported.)

This is **intrinsic to RILC's aggressive stepping** — the same unbounded step growth that is
supposed to make it fast. Options and why each fails the brief:
- **Cap the step length** (milestone fix ii): would stop the OOB access, but neutering the step
  growth removes the aggressiveness that gives RILC its speed advantage — so a "fixed" RILC could no
  longer answer "is RILC faster than plain BFGS." It also requires choosing a cap value (tuning).
- **Clamp coordinates / bounds-guard the grid lookup**: lives in the shared eval path used by plain
  BFGS, so it would violate the byte-identity constraint, and it masks rather than fixes the blowup.
- Either way this is reworking stock RILC-BFGS — explicitly out of scope.

Per the STEP-3 gate ("if untethered RILC still crashes on any seed after the fix → RILC is genuinely
unfixable in scope; STOP; a clean negative is acceptable"), this is the stopping point.

## Decision (tree state)

Reverted all M3 code changes; the tree stays at the validated M2 state (plain BFGS, byte-identical).
The Layer-1 quaternion fix is correct and validated but targets a path that is unusable regardless
(Layer 2), and its floor guard touches the shared `quaternion_normalize_approx`, so keeping it would
weaken the strict plain-BFGS byte-identity guarantee for no functional gain. It is preserved below so
a future effort that also addresses Layer 2 can reuse it.

## Preserved patch — the Layer-1 quaternion fix (NOT applied)

Apply on top of a build that also bounds the RILC line search (Layer 2), otherwise RILC still
crashes on the OOB grid access.

- `line_search_lewisoverton_update` (quasi_newton.cuh): wrap the per-iteration conf update so only
  thread 0 mutates the shared conf, then publish —
  ```
  if (threadNumInBlock == 0) { *x = *xp; output_type_cl_increment(x, d, *stp, epsilon_fl, torsion_size); }
  __syncthreads();
  ```
- `mutate_conf_cl_update` (mutate_conf.cuh): serialize the orientation increment —
  ```
  if (threadNumInBlock == 0) quaternion_increment(c->orientation, rotation, epsilon_fl);
  __syncthreads();
  ```
- `quaternion_normalize_approx` (mutate_conf.cuh): defensive floor guard —
  ```
  if (!(a > epsilon_fl)) { q[0]=1; q[1]=0; q[2]=0; q[3]=0; return; }   // don't divide by ~0
  ```
