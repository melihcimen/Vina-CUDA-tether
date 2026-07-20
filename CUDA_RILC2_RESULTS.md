# RILC2 — Layer-2 RILC-BFGS crash: defensive fixes attempted, M3 hypothesis REFUTED, negative verdict extended

**Date:** 2026-07-20 · branch `cuda-rilc2` (off `cuda-tether` = M2+M3 state) · `--rilc_bfgs 0` is the
usable config. Extends `CUDA_RILC_RESULTS.md` (M3).

## Objective
M3 left RILC-BFGS with two stock bugs: Layer 1 (cooperative quaternion race → NaN, fixed but reverted)
and Layer 2 (an illegal grid access M3 attributed to the aggressive Lewis-Overton line search driving
atoms outside the box). RILC2 re-applied Layer 1 and attempted the milestone's defensive, RILC-local
Layer-2 fixes (grid-bounds clamp, step-length cap) without rewriting the optimizer.

## Layer 1 — re-applied, works
The preserved patch (`scripts/m3_rilc_quaternion_fix.patch`: serialize the cooperative conf-increment
on thread 0 + `__syncthreads`; floor guard in `quaternion_normalize_approx` that falls back to identity
instead of dividing by ~0) applies cleanly and **eliminates the `quaternion_normalize_approx` crash**
(0 errors). Note: a *different* cooperative degeneracy (`angle_to_quaternion() ERROR`, rotation-axis
not unit) still fires on some seeds — another symptom of the same aggressive-optimizer instability.

## Layer 2 — both primary defensive fixes FAIL; the M3 mechanism is refuted
With Layer 1 active, untethered `--rilc_bfgs 1` on 2r3f still hits `cudaErrorIllegalAddress (700)` in
`kernel_monte`. Direct tests of the two milestone-recommended fixes:

| fix attempted | what | result |
|---|---|---|
| **(i) grid-bounds clamp** | added `!isfinite(s[i])` branch in `g_evaluate`/`g_evaluate_update` → treat a NaN/inf coordinate as maximally-out-of-box (large finite penalty + valid clamped index) | **crash persists**; the `GRIDNAN` probe fired **0 times** → *no NaN coordinate ever reaches the grid lookup* |
| **(ii) step-length cap** | capped the Lewis-Overton `*stp` (initial `1/‖d‖` and the `*= 2.0` doubling) at 1.0 | **crash persists on all 4 seeds** (12345/54321/99999/11111) → the fault is *not* step-magnitude / overshoot |
| conf-NaN probe | check `x->position/orientation/lig_torsion` for non-finite right after the increment, before the eval, across all blocks | fired **0 times** → the conf entering the eval is **finite** |

**Conclusion — the M3 Layer-2 hypothesis is refuted.** The crash is NOT "unbounded step → atom
outside the box → out-of-range grid index": finite out-of-box coordinates are already clamped by
`g_evaluate`, no coordinate goes NaN (GRIDNAN=0), the conf stays finite (CONFNAN=0), and capping the
step to 1.0 does not help. The illegal access occurs with **finite, in-range coordinates and a finite
conf, at a site not addressed by grid-bounds, step-length, or conf-NaN guards**.

**Why it can't be pinpointed here:** `compute-sanitizer --tool memcheck` on this WSL2/WDDM setup
reports only the host backtrace (`kernel_monte`) — it cannot produce the device-side "Invalid
__global__ read of size N at address 0x…" that would name the faulting array/line ("Failed to
initialize WDDM debugger interface / Device not supported"). Isolating the exact fault requires full
device memcheck on native-Linux CUDA (not available here) and, given that the standard defensive
bounds don't catch it, likely reworking the RILC-BFGS/GCS internals — **out of the milestone's scope
("without rewriting the optimizer")**.

## Verdict (extends M3)
**RILC-BFGS remains unusable on this build.** RILC2 strengthens M3's negative verdict with direct
evidence: the two prescribed defensive fixes (grid clamp, step cap) both fail, and the fault is
neither of the two hypothesized mechanisms. `--rilc_bfgs 0` (plain BFGS) is the honest, apples-to-
apples optimizer — the same one the CPU fork and OpenCL port use — and is **proven byte-identical**
after the full investigation: 2r3f tethered recover-B = **0.733184**, exactly the M2 baseline. The
tree is reverted to pristine `cuda-tether` state (no experimental code retained). Step 4 (the RILC
ssBind sweep + tether-under-RILC test) was **not reached** — RILC cannot complete a dock, so its
speed and tether-holding cannot be measured.

## What a future effort would need
Native-Linux CUDA with a working `compute-sanitizer --tool memcheck` to name the exact faulting
access under `--rilc_bfgs 1`, then a targeted guard there (the fault is a specific out-of-range/
uninitialized access in the cooperative RILC path that survives finite coords). Until then, plain
BFGS is the operative CUDA optimizer for all tether work.
