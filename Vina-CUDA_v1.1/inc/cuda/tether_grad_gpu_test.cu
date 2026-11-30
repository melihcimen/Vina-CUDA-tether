// In-kernel GPU finite-difference verification of position & dihedral tether gradients (Audit O-6).
// Tests the actual device functions in inc/cuda/quasi_newton.cuh:
//   1. m_eval_deriv_optimized  (--rilc_bfgs 0 single-thread path)
//   2. m_eval_deriv_update     (--rilc_bfgs 1 32-thread cooperative block path)
//   3. m_eval_deriv            (legacy single-thread path)
// Includes per-atom Cartesian FD checks AND full kinematic-tree configuration-space FD checks
// (position[0..2], orientation[0..2], lig_torsion[0..1]) via output_type_cl_increment inside the kernel.

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>

#include "kernel2.h"
#include "mutate_conf.cuh"
#include "matrix.cuh"
#include "quasi_newton.cuh"

struct gpu_test_report {
    int total_checks;
    int failed_checks;
    float max_abs_err;
    float max_rel_err;
};

__device__ void record_check(
    gpu_test_report* rep,
    const char* suite,
    const char* label,
    int comp,
    float analytic,
    float fd,
    float abs_tol,
    float rel_tol
) {
    float abs_err = fabsf(analytic - fd);
    float denom = fmaxf(fabsf(analytic), fabsf(fd));
    float rel_err = (denom > 1e-4f) ? (abs_err / denom) : abs_err;
    rep->total_checks++;
    if (abs_err > rep->max_abs_err) rep->max_abs_err = abs_err;
    if (rel_err > rep->max_rel_err) rep->max_rel_err = rel_err;
    bool ok = (abs_err <= abs_tol) || (rel_err <= rel_tol);
    if (!ok) {
        rep->failed_checks++;
        printf("[FAIL] %s | %s [comp=%d]: analytic=%.7f fd=%.7f abs_err=%.7f rel_err=%.7f\n",
               suite, label, comp, analytic, fd, abs_err, rel_err);
    } else {
        printf("[PASS] %s | %s [comp=%d]: analytic=%+.6f fd=%+.6f abs_err=%.2e rel_err=%.2e\n",
               suite, label, comp, analytic, fd, abs_err, rel_err);
    }
}

__device__ void zero_change(change_cl* c) {
    for (int i = 0; i < 3; i++) {
        c->position[i] = 0.0f;
        c->orientation[i] = 0.0f;
    }
    for (int i = 0; i < MAX_NUM_OF_LIG_TORSION; i++) c->lig_torsion[i] = 0.0f;
    for (int i = 0; i < MAX_NUM_OF_FLEX_TORSION; i++) c->flex_torsion[i] = 0.0f;
}

__device__ void init_grids_cuda_from_grids(const grids_cl* grids, grids_gpu* grids_cuda) {
    for (int i = 0; i < GRIDS_SIZE; i++) {
        grids_cuda->grid_other[i].m_i = grids->grids[i].m_i;
        grids_cuda->grid_other[i].m_j = grids->grids[i].m_j;
        grids_cuda->grid_other[i].m_k = grids->grids[i].m_k;
        for (int n = 0; n < 3; n++) {
            grids_cuda->grid_other[i].m_init[n] = grids->grids[i].m_init[n];
            grids_cuda->grid_other[i].m_range[n] = grids->grids[i].m_range[n];
            grids_cuda->grid_other[i].m_factor[n] = grids->grids[i].m_factor[n];
            grids_cuda->grid_other[i].m_dim_fl_minus_1[n] = grids->grids[i].m_dim_fl_minus_1[n];
            grids_cuda->grid_other[i].m_factor_inv[n] = grids->grids[i].m_factor_inv[n];
        }
    }
}

__device__ void configure_case(m_cl* m, output_type_cl* x, int case_id) {
    x->position[0] = 1.25f;
    x->position[1] = -0.80f;
    x->position[2] = 2.10f;
    x->orientation[0] = 0.9238795f;
    x->orientation[1] = 0.2209424f;
    x->orientation[2] = -0.1841187f;
    x->orientation[3] = 0.2577661f;
    quaternion_normalize_approx(x->orientation, 1e-6f);
    for (int i = 0; i < MAX_NUM_OF_LIG_TORSION; i++) x->lig_torsion[i] = 0.0f;
    x->lig_torsion[0] = 0.45f;
    x->lig_torsion[1] = -0.70f;

    m->num_tethers = 0;
    m->num_dihedral_tethers = 0;

    if (case_id == 0) {
        // Case 0: Position tether INSIDE flat-bottom (d < tol) -> E=0, grad=0
        set(x, &m->ligand.rigid, &m->m_coords, m->atoms, m->m_num_movable_atoms, 1e-6f);
        m->num_tethers = 2;
        m->tether_atom[0] = 1;
        m->tether_ref[0][0] = m->m_coords.coords[1][0] + 0.10f;
        m->tether_ref[0][1] = m->m_coords.coords[1][1] - 0.10f;
        m->tether_ref[0][2] = m->m_coords.coords[1][2] + 0.05f;
        m->tether_k[0] = 12.0f;
        m->tether_tol[0] = 0.50f;

        m->tether_atom[1] = 5;
        m->tether_ref[1][0] = m->m_coords.coords[5][0] - 0.12f;
        m->tether_ref[1][1] = m->m_coords.coords[5][1] + 0.08f;
        m->tether_ref[1][2] = m->m_coords.coords[5][2] - 0.06f;
        m->tether_k[1] = 15.0f;
        m->tether_tol[1] = 0.40f;
    } else if (case_id == 1) {
        // Case 1: Position tether OUTSIDE flat-bottom across root, branch 1, and branch 2
        m->num_tethers = 3;
        m->tether_atom[0] = 1;
        m->tether_ref[0][0] = 0.20f;
        m->tether_ref[0][1] = -1.50f;
        m->tether_ref[0][2] = 1.10f;
        m->tether_k[0] = 10.0f;
        m->tether_tol[0] = 0.30f;

        m->tether_atom[1] = 3;
        m->tether_ref[1][0] = 2.80f;
        m->tether_ref[1][1] = 0.60f;
        m->tether_ref[1][2] = 3.20f;
        m->tether_k[1] = 8.5f;
        m->tether_tol[1] = 0.25f;

        m->tether_atom[2] = 6;
        m->tether_ref[2][0] = -0.50f;
        m->tether_ref[2][1] = 2.40f;
        m->tether_ref[2][2] = 0.75f;
        m->tether_k[2] = 6.0f;
        m->tether_tol[2] = 0.20f;
    } else if (case_id == 2) {
        // Case 2: Dihedral tether INSIDE flat-bottom (|delta| < tol) -> E=0, grad=0
        m->num_dihedral_tethers = 2;
        m->dihedral_torsion[0] = 0;
        m->dihedral_ref[0] = 0.40f;
        m->dihedral_k[0] = 20.0f;
        m->dihedral_tol[0] = 0.20f;

        m->dihedral_torsion[1] = 1;
        m->dihedral_ref[1] = -0.62f;
        m->dihedral_k[1] = 25.0f;
        m->dihedral_tol[1] = 0.20f;
    } else if (case_id == 3) {
        // Case 3: Dihedral tether OUTSIDE flat-bottom (+delta and -delta)
        m->num_dihedral_tethers = 2;
        m->dihedral_torsion[0] = 0;
        m->dihedral_ref[0] = -0.15f;
        m->dihedral_k[0] = 14.0f;
        m->dihedral_tol[0] = 0.10f;

        m->dihedral_torsion[1] = 1;
        m->dihedral_ref[1] = 0.20f;
        m->dihedral_k[1] = 18.0f;
        m->dihedral_tol[1] = 0.15f;
    } else if (case_id == 4) {
        // Case 4: Dihedral tether ACROSS +/-pi periodic seam (+179 deg vs -179 deg)
        const float deg2rad = 3.14159265358979323846f / 180.0f;
        x->lig_torsion[0] = 179.0f * deg2rad;
        x->lig_torsion[1] = -179.0f * deg2rad;
        m->num_dihedral_tethers = 2;
        m->dihedral_torsion[0] = 0;
        m->dihedral_ref[0] = -179.0f * deg2rad;
        m->dihedral_k[0] = 50.0f;
        m->dihedral_tol[0] = 0.5f * deg2rad;

        m->dihedral_torsion[1] = 1;
        m->dihedral_ref[1] = 179.0f * deg2rad;
        m->dihedral_k[1] = 40.0f;
        m->dihedral_tol[1] = 0.5f * deg2rad;
    } else if (case_id == 5) {
        // Case 5: Combined Position Tethers + Dihedral Tethers Simultaneously Active
        m->num_tethers = 2;
        m->tether_atom[0] = 2;
        m->tether_ref[0][0] = 0.10f;
        m->tether_ref[0][1] = -2.10f;
        m->tether_ref[0][2] = 1.40f;
        m->tether_k[0] = 9.0f;
        m->tether_tol[0] = 0.15f;

        m->tether_atom[1] = 6;
        m->tether_ref[1][0] = 2.90f;
        m->tether_ref[1][1] = 1.70f;
        m->tether_ref[1][2] = -0.30f;
        m->tether_k[1] = 7.5f;
        m->tether_tol[1] = 0.20f;

        m->num_dihedral_tethers = 2;
        m->dihedral_torsion[0] = 0;
        m->dihedral_ref[0] = -0.25f;
        m->dihedral_k[0] = 12.0f;
        m->dihedral_tol[0] = 0.10f;

        m->dihedral_torsion[1] = 1;
        m->dihedral_ref[1] = 0.10f;
        m->dihedral_k[1] = 16.0f;
        m->dihedral_tol[1] = 0.12f;
    }
}

__global__ void verify_tether_gradients_single_thread(
    const m_cl* m_template,
    m_cl* m_work,
    pre_cl* pre,
    grids_cl* grids,
    gpu_test_report* rep
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;

    const float eps = 1e-6f;
    const float v[3] = {1000.0f, 1000.0f, 1000.0f};
    const int n_tors = 2;
    const int n_dim = 6 + n_tors;
    const float h = 1e-3f;

    __shared__ grids_gpu grids_cuda;
    __shared__ m_coords_cl m_coords;
    __shared__ m_minus_forces minus_forces;
    __shared__ rigid_cl m_gpu_rigid;

    init_grids_cuda_from_grids(grids, &grids_cuda);

    const char* case_names[6] = {
        "pos_inside_flat_bottom",
        "pos_outside_multibranch",
        "dih_inside_flat_bottom",
        "dih_outside_both_signs",
        "dih_periodic_pi_seam",
        "combined_pos_and_dih"
    };

    for (int cid = 0; cid < 6; cid++) {
        *m_work = *m_template;
        output_type_cl x;
        configure_case(m_work, &x, cid);

        // 1. Test m_eval_deriv_optimized (--rilc_bfgs 0 path)
        m_coords = m_work->m_coords;
        minus_forces = m_work->minus_forces;
        m_gpu_rigid = m_work->ligand.rigid;
        change_cl g_anal;
        zero_change(&g_anal);

        float e0 = m_eval_deriv_optimized(
            &x, &g_anal, m_work, pre, grids, v, eps,
            &m_coords, &minus_forces, &m_gpu_rigid, &grids_cuda
        );
        (void)e0;

        // Per-atom Cartesian force vs Cartesian central finite differences inside the kernel
        if (cid == 0 || cid == 1 || cid == 5) {
            for (int ti = 0; ti < m_work->num_tethers; ti++) {
                int idx = m_work->tether_atom[ti];
                for (int axis = 0; axis < 3; axis++) {
                    float orig_c = m_coords.coords[idx][axis];
                    float ep = 0.0f, em = 0.0f;
                    for (int sgn = -1; sgn <= 1; sgn += 2) {
                        float c_xyz[3] = {
                            m_coords.coords[idx][0],
                            m_coords.coords[idx][1],
                            m_coords.coords[idx][2]
                        };
                        c_xyz[axis] = orig_c + sgn * h;
                        float ux = c_xyz[0] - m_work->tether_ref[ti][0];
                        float uy = c_xyz[1] - m_work->tether_ref[ti][1];
                        float uz = c_xyz[2] - m_work->tether_ref[ti][2];
                        float d = sqrtf(ux * ux + uy * uy + uz * uz);
                        float tol = (m_work->tether_tol[ti] > 0.0f) ? m_work->tether_tol[ti] : 0.0f;
                        float val = 0.0f;
                        if (d > tol && d > 0.0f) {
                            float ex = d - tol;
                            val = m_work->tether_k[ti] * ex * ex;
                        }
                        if (sgn > 0) ep = val; else em = val;
                    }
                    float fd_atom = (ep - em) / (2.0f * h);
                    record_check(rep, "CUDA_opt_atom_force", case_names[cid], ti * 3 + axis,
                                 minus_forces.coords[idx][axis], fd_atom, 2e-2f, 2e-3f);
                }
            }
        }

        // Verify all 8 configuration-space gradients (position[0..2], orientation[0..2], lig_torsion[0..1])
        for (int k = 0; k < n_dim; k++) {
            change_cl unit_k;
            zero_change(&unit_k);
            find_change_index_write(&unit_k, k, 1.0f, n_tors);

            output_type_cl xp = x;
            output_type_cl xm = x;
            output_type_cl_increment(&xp, &unit_k, +h, eps, n_tors);
            output_type_cl_increment(&xm, &unit_k, -h, eps, n_tors);

            change_cl g_dummy;
            m_coords = m_work->m_coords;
            minus_forces = m_work->minus_forces;
            m_gpu_rigid = m_work->ligand.rigid;
            float ep = m_eval_deriv_optimized(&xp, &g_dummy, m_work, pre, grids, v, eps, &m_coords, &minus_forces, &m_gpu_rigid, &grids_cuda);

            m_coords = m_work->m_coords;
            minus_forces = m_work->minus_forces;
            m_gpu_rigid = m_work->ligand.rigid;
            float em = m_eval_deriv_optimized(&xm, &g_dummy, m_work, pre, grids, v, eps, &m_coords, &minus_forces, &m_gpu_rigid, &grids_cuda);

            float fd_k = (ep - em) / (2.0f * h);
            float anal_k = find_change_index_read(&g_anal, k, n_tors);
            record_check(rep, "CUDA_m_eval_deriv_optimized", case_names[cid], k, anal_k, fd_k, 2.5e-2f, 3e-3f);
        }

        // 2. Also verify legacy single-thread m_eval_deriv on the same case
        *m_work = *m_template;
        configure_case(m_work, &x, cid);
        change_cl g_leg;
        zero_change(&g_leg);
        m_eval_deriv(&x, &g_leg, m_work, pre, grids, v, eps);
        for (int k = 0; k < n_dim; k++) {
            float anal_opt = find_change_index_read(&g_anal, k, n_tors);
            float anal_leg = find_change_index_read(&g_leg, k, n_tors);
            record_check(rep, "CUDA_m_eval_deriv_consistency", case_names[cid], k, anal_leg, anal_opt, 1e-5f, 1e-5f);
        }
    }
}

__global__ void verify_tether_gradients_coop(
    const m_cl* m_template,
    m_cl* m_work,
    pre_cl* pre,
    grids_cl* grids,
    gpu_test_report* rep
) {
    int threadsPerBlock = blockDim.x * blockDim.y;
    int threadNumInBlock = threadIdx.x + blockDim.x * threadIdx.y;

    const float eps = 1e-6f;
    const float v[3] = {1000.0f, 1000.0f, 1000.0f};
    const int n_tors = 2;
    const int n_dim = 6 + n_tors;
    const float h = 1e-3f;

    __shared__ m_coords_cl m_coords;
    __shared__ m_minus_forces minus_forces;
    __shared__ rigid_cl m_gpu_rigid;
    __shared__ grids_gpu grids_cuda;
    __shared__ output_type_cl x_sh;
    __shared__ change_cl g_sh;
    __shared__ change_cl g_dummy;
    __shared__ float e_per_thread[32];

    if (threadNumInBlock == 0) {
        init_grids_cuda_from_grids(grids, &grids_cuda);
    }
    __syncthreads();

    const char* case_names[6] = {
        "pos_inside_flat_bottom",
        "pos_outside_multibranch",
        "dih_inside_flat_bottom",
        "dih_outside_both_signs",
        "dih_periodic_pi_seam",
        "combined_pos_and_dih"
    };

    for (int cid = 0; cid < 6; cid++) {
        if (threadNumInBlock == 0) {
            *m_work = *m_template;
            configure_case(m_work, &x_sh, cid);
            m_coords = m_work->m_coords;
            minus_forces = m_work->minus_forces;
            m_gpu_rigid = m_work->ligand.rigid;
            zero_change(&g_sh);
        }
        __syncthreads();

        float e0 = m_eval_deriv_update(
            &x_sh, &g_sh, m_work, pre, grids, v, eps,
            &m_coords, &minus_forces, threadNumInBlock, threadsPerBlock,
            &m_gpu_rigid, &grids_cuda
        );
        if (threadNumInBlock < 32) e_per_thread[threadNumInBlock] = e0;
        __syncthreads();

        if (threadNumInBlock == 0) {
            for (int t = 1; t < threadsPerBlock && t < 32; t++) {
                if (fabsf(e_per_thread[t] - e_per_thread[0]) > 1e-6f) {
                    rep->failed_checks++;
                    printf("[FAIL] CUDA_coop_uniform_energy | %s thread %d e=%.6f != thread 0 e=%.6f\n",
                           case_names[cid], t, e_per_thread[t], e_per_thread[0]);
                }
            }
            rep->total_checks++;
        }
        __syncthreads();

        for (int k = 0; k < n_dim; k++) {
            float anal_k = find_change_index_read(&g_sh, k, n_tors);

            if (threadNumInBlock == 0) {
                change_cl unit_k;
                zero_change(&unit_k);
                find_change_index_write(&unit_k, k, 1.0f, n_tors);
                *m_work = *m_template;
                configure_case(m_work, &x_sh, cid);
                output_type_cl_increment(&x_sh, &unit_k, +h, eps, n_tors);
                m_coords = m_work->m_coords;
                minus_forces = m_work->minus_forces;
                m_gpu_rigid = m_work->ligand.rigid;
                zero_change(&g_dummy);
            }
            __syncthreads();
            float ep = m_eval_deriv_update(
                &x_sh, &g_dummy, m_work, pre, grids, v, eps,
                &m_coords, &minus_forces, threadNumInBlock, threadsPerBlock,
                &m_gpu_rigid, &grids_cuda
            );
            __syncthreads();

            if (threadNumInBlock == 0) {
                change_cl unit_k;
                zero_change(&unit_k);
                find_change_index_write(&unit_k, k, 1.0f, n_tors);
                *m_work = *m_template;
                configure_case(m_work, &x_sh, cid);
                output_type_cl_increment(&x_sh, &unit_k, -h, eps, n_tors);
                m_coords = m_work->m_coords;
                minus_forces = m_work->minus_forces;
                m_gpu_rigid = m_work->ligand.rigid;
                zero_change(&g_dummy);
            }
            __syncthreads();
            float em = m_eval_deriv_update(
                &x_sh, &g_dummy, m_work, pre, grids, v, eps,
                &m_coords, &minus_forces, threadNumInBlock, threadsPerBlock,
                &m_gpu_rigid, &grids_cuda
            );
            __syncthreads();

            if (threadNumInBlock == 0) {
                float fd_k = (ep - em) / (2.0f * h);
                record_check(rep, "CUDA_m_eval_deriv_update_coop32", case_names[cid], k, anal_k, fd_k, 2.5e-2f, 3e-3f);
            }
            __syncthreads();
        }
    }
}

static void build_test_model_host(m_cl* m, pre_cl* pre, grids_cl* grids) {
    memset(m, 0, sizeof(m_cl));
    memset(pre, 0, sizeof(pre_cl));
    memset(grids, 0, sizeof(grids_cl));

    grids->atu = 1; // AD_TYPE_SIZE
    grids->slope = 0.0f;
    for (int i = 0; i < GRIDS_SIZE; i++) {
        grids->grids[i].m_i = 2;
        grids->grids[i].m_j = 2;
        grids->grids[i].m_k = 2;
        for (int n = 0; n < 3; n++) {
            grids->grids[i].m_init[n] = -100.0f;
            grids->grids[i].m_range[n] = 200.0f;
            grids->grids[i].m_factor[n] = 1.0f / 200.0f;
            grids->grids[i].m_factor_inv[n] = 200.0f;
            grids->grids[i].m_dim_fl_minus_1[n] = 1.0f;
        }
    }

    m->m_num_movable_atoms = 7;
    m->ligand.begin = 0;
    m->ligand.end = 7;
    m->ligand.pairs.num_pairs = 0;

    const float local_coords[7][3] = {
        { 0.0f,  0.0f,  0.0f},
        { 1.40f, 0.20f, -0.30f},
        {-0.80f, 1.10f,  0.50f},
        { 0.60f, -0.40f, 0.90f},
        { 1.50f,  0.75f, 1.20f},
        {-0.50f,  0.95f, -0.70f},
        { 0.85f, -1.25f,  1.10f}
    };
    for (int i = 0; i < 7; i++) {
        m->atoms[i].types[0] = 1;
        m->atoms[i].types[1] = 0;
        m->atoms[i].types[2] = 0;
        m->atoms[i].types[3] = 0;
        for (int j = 0; j < 3; j++) {
            m->atoms[i].coords[j] = local_coords[i][j];
            m->m_coords.coords[i][j] = local_coords[i][j];
        }
    }

    m->ligand.rigid.num_children = 2;
    m->ligand.rigid.atom_range[0][0] = 0;
    m->ligand.rigid.atom_range[0][1] = 3;
    m->ligand.rigid.parent[0] = 0;
    m->ligand.rigid.orientation_q[0][0] = 1.0f;
    m->ligand.rigid.orientation_m[0][0] = 1.0f;
    m->ligand.rigid.orientation_m[0][4] = 1.0f;
    m->ligand.rigid.orientation_m[0][8] = 1.0f;

    m->ligand.rigid.atom_range[1][0] = 3;
    m->ligand.rigid.atom_range[1][1] = 5;
    m->ligand.rigid.parent[1] = 0;
    m->ligand.rigid.relative_origin[1][0] = 1.5f;
    m->ligand.rigid.relative_origin[1][1] = 0.0f;
    m->ligand.rigid.relative_origin[1][2] = 0.0f;
    m->ligand.rigid.relative_axis[1][0] = 1.0f;
    m->ligand.rigid.relative_axis[1][1] = 0.0f;
    m->ligand.rigid.relative_axis[1][2] = 0.0f;

    m->ligand.rigid.atom_range[2][0] = 5;
    m->ligand.rigid.atom_range[2][1] = 7;
    m->ligand.rigid.parent[2] = 1;
    m->ligand.rigid.relative_origin[2][0] = 0.5f;
    m->ligand.rigid.relative_origin[2][1] = 1.2f;
    m->ligand.rigid.relative_origin[2][2] = -0.4f;
    m->ligand.rigid.relative_axis[2][0] = 0.0f;
    m->ligand.rigid.relative_axis[2][1] = 1.0f;
    m->ligand.rigid.relative_axis[2][2] = 0.0f;

    m->ligand.rigid.children_map[0][1] = true;
    m->ligand.rigid.children_map[1][2] = true;
}

int main() {
    m_cl* h_m = (m_cl*)malloc(sizeof(m_cl));
    pre_cl* h_pre = (pre_cl*)malloc(sizeof(pre_cl));
    grids_cl* h_grids = (grids_cl*)malloc(sizeof(grids_cl));
    build_test_model_host(h_m, h_pre, h_grids);

    m_cl* d_m = nullptr;
    m_cl* d_m_work = nullptr;
    pre_cl* d_pre = nullptr;
    grids_cl* d_grids = nullptr;
    gpu_test_report* d_rep = nullptr;

    cudaMalloc(&d_m, sizeof(m_cl));
    cudaMalloc(&d_m_work, sizeof(m_cl));
    cudaMalloc(&d_pre, sizeof(pre_cl));
    cudaMalloc(&d_grids, sizeof(grids_cl));
    cudaMalloc(&d_rep, sizeof(gpu_test_report));

    cudaMemcpy(d_m, h_m, sizeof(m_cl), cudaMemcpyHostToDevice);
    cudaMemcpy(d_pre, h_pre, sizeof(pre_cl), cudaMemcpyHostToDevice);
    cudaMemcpy(d_grids, h_grids, sizeof(grids_cl), cudaMemcpyHostToDevice);

    gpu_test_report h_rep = {0, 0, 0.0f, 0.0f};
    cudaMemcpy(d_rep, &h_rep, sizeof(gpu_test_report), cudaMemcpyHostToDevice);

    printf("=== Running In-Kernel CUDA Tether Gradient Finite-Difference Verification (O-6) ===\n");
    verify_tether_gradients_single_thread<<<1, 1>>>(d_m, d_m_work, d_pre, d_grids, d_rep);
    cudaError_t err1 = cudaGetLastError();
    if (err1 == cudaSuccess) err1 = cudaDeviceSynchronize();
    if (err1 != cudaSuccess) {
        fprintf(stderr, "CUDA kernel error (single_thread): %s\n", cudaGetErrorString(err1));
        return 1;
    }

    verify_tether_gradients_coop<<<1, 32>>>(d_m, d_m_work, d_pre, d_grids, d_rep);
    cudaError_t err2 = cudaGetLastError();
    if (err2 == cudaSuccess) err2 = cudaDeviceSynchronize();
    if (err2 != cudaSuccess) {
        fprintf(stderr, "CUDA kernel error (coop32): %s\n", cudaGetErrorString(err2));
        return 1;
    }

    cudaMemcpy(&h_rep, d_rep, sizeof(gpu_test_report), cudaMemcpyDeviceToHost);
    printf("=== Summary: total_checks=%d failed=%d max_abs_err=%.6e max_rel_err=%.6e ===\n",
           h_rep.total_checks, h_rep.failed_checks, h_rep.max_abs_err, h_rep.max_rel_err);

    cudaFree(d_m);
    cudaFree(d_m_work);
    cudaFree(d_pre);
    cudaFree(d_grids);
    cudaFree(d_rep);
    free(h_m);
    free(h_pre);
    free(h_grids);

    return (h_rep.failed_checks == 0 && h_rep.total_checks > 0) ? 0 : 1;
}
