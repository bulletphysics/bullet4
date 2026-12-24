// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// wuji_eval.cu
//
// Pure C++/CUDA shared library (`libwuji_eval.so`) for evaluating the pre-trained
// Wuji Hand 2 in-hand cube reorientation policy (zero Python/PyTorch at runtime).
//
// Uses:
//   - Unified `libmmp_ppo` (`mmp::Ppo` CUTLASS TF32/BF16 actor inference, deterministic)
//   - `hand_task.cu` + Kernel Factory `kf_collide` convex-hull SAT narrowphase
//   - Baked TDS CUDA kernels (`kernels_cuda.cu`)
//   - Direct GPU forward-kinematics kernel (`k_wuji_write_vbo`) writing directly into
//     `pytinyopengl3`'s mapped CUDA-OpenGL instance VBO (zero host readback).

#include "mmp_ppo.h"
#include "wuji_bundle.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#define WUJI_CK(x)                                                                              \
  do {                                                                                          \
    cudaError_t e_ = (x);                                                                       \
    if (e_ != cudaSuccess) {                                                                    \
      std::fprintf(stderr, "wuji_eval CUDA error %s at %s:%d: %s\n", #x, __FILE__, __LINE__,    \
                   cudaGetErrorString(e_));                                                     \
      return nullptr;                                                                           \
    }                                                                                           \
  } while (0)

#define WUJI_CK_INT(x)                                                                          \
  do {                                                                                          \
    cudaError_t e_ = (x);                                                                       \
    if (e_ != cudaSuccess) {                                                                    \
      std::fprintf(stderr, "wuji_eval CUDA error %s at %s:%d: %s\n", #x, __FILE__, __LINE__,    \
                   cudaGetErrorString(e_));                                                     \
      return 0;                                                                                 \
    }                                                                                           \
  } while (0)

// Isolate baked TDS CUDA kernel symbols so multiple static TDS worlds link cleanly together.
#define tds_kernel_prepare_0_float wuji_cu_tds_kernel_prepare_0_float
#define tds_kernel_prepare_1_float wuji_cu_tds_kernel_prepare_1_float
#define tds_kernel_step_0_float wuji_cu_tds_kernel_step_0_float
#define tds_kernel_step_1_float wuji_cu_tds_kernel_step_1_float
#define tds_kernel_step_2_float wuji_cu_tds_kernel_step_2_float
#define tds_kernel_poses_0_float wuji_cu_tds_kernel_poses_0_float
#define tds_kernel_links_0_float wuji_cu_tds_kernel_links_0_float
#define TDS_KERNELS_FLOAT 1
#include "kernels_cuda.cu"

extern "C" {
int hand_task_num_params();
int hand_task_model_size();
int hand_task_hull_size();
void* hand_task_create(const void* model, const void* hulls, const float* params, int T, float* state,
                       float* control, float* contacts, float* impulses, float* tparams, float* obs, float* reward,
                       uint8_t* done, uint8_t* time_out, const float* actions, int act_row, int obs_row,
                       int log_iters);
void hand_task_destroy(void* h);
int hand_task_init(void* h, cudaStream_t st);
int hand_task_reset_mask(void* h, const uint8_t* mask, unsigned long long salt, cudaStream_t st);
int hand_task_pre(void* h, int t, cudaStream_t st);
int hand_task_collide(void* h, cudaStream_t st);
int hand_task_substep(void* h, int first, cudaStream_t st);
int hand_task_post(void* h, int t, cudaStream_t st);
int hand_task_array(void* h, const char* name, void** ptr, long long* count, int* dtype);
}

namespace {

constexpr int kNL = 33;
constexpr int kNJ = 20;
constexpr int kNH = 27;
constexpr int kNFG = 5;
constexpr int kNCAGE = 21;
constexpr int kNSC = 25;
constexpr int kNSP = 320;
constexpr float kNormEps = 1.0e-2f;

// Mirror of hand_task.cu's Model layout (verified against hand_task_model_size()).
struct WujiModelMirror {
  int N, substeps, decimation, P;
  float h, physics_dt, step_dt, pad0;
  int row_q, row_qd, row_cq, row_cqd, row_tgt, row_kp, row_kd, row_tau, row_par;
  int slot_c[kNH], slot_i[kNH];
  int parent[kNL], joint[kNL];
  float lpos[kNL][3], lrot[kNL][9], axis[kNL][3], mass[kNL], com[kNL][3];
  int palm, mount;
  int cage[kNCAGE], tip_site[kNFG], tip_link[kNFG];
  int n_palm, grp_palm[16], n_distal, grp_distal[16];
  int tip_cols[kNFG][2];
  int finger_col[25];
  float q0[kNJ], kp0[kNJ], kd0[kNJ], effort[kNJ], soft_lo[kNJ], soft_hi[kNJ], reset_lo[kNJ], reset_hi[kNJ];
  float mount_pos[3], mount_q[4], tag_pos[3], tag_q[4];
  float cube_init_pos[3], cube_half, cube_mass, hand_friction, fric_lo, fric_hi, size_lo, size_hi;
  unsigned seed_lo, seed_hi;
  int cap_link[kNSC];
  float cap_p0[kNSC][3], cap_p1[kNSC][3], cap_r[kNSC];
  int n_pairs;
  unsigned char pair_a[kNSP], pair_b[kNSP];
  float cap_reach[kNSC];
};

struct WujiFkTree {
  int row_q, row_cq, row_cqd;
  float h, cube_mass, cube_half;
  int parent[kNL], joint[kNL];
  float lpos[kNL][3], lrot[kNL][9], axis[kNL][3];
  float mount_pos[3], mount_q[4];
};

struct WujiPickState {
  int env;
  float target[3];   // target point in unshifted hand world frame (grid offset already removed)
  float local_a[3];  // grab point in cube local frame
  float hertz;
  float damping_ratio;
  float max_force;
};

struct V3 {
  float x, y, z;
};
struct Q4 {
  float x, y, z, w;
};
struct M3 {
  float m[9];
};

__device__ __forceinline__ V3 v3(float x, float y, float z) { return V3{x, y, z}; }
__device__ __forceinline__ V3 operator+(V3 a, V3 b) { return v3(a.x + b.x, a.y + b.y, a.z + b.z); }
__device__ __forceinline__ V3 operator-(V3 a, V3 b) { return v3(a.x - b.x, a.y - b.y, a.z - b.z); }
__device__ __forceinline__ V3 operator*(V3 a, float s) { return v3(a.x * s, a.y * s, a.z * s); }
__device__ __forceinline__ float dot3(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ __forceinline__ V3 cross3(V3 a, V3 b) {
  return v3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
__device__ __forceinline__ V3 mulv(const M3& R, V3 v) {
  return v3(R.m[0] * v.x + R.m[1] * v.y + R.m[2] * v.z, R.m[3] * v.x + R.m[4] * v.y + R.m[5] * v.z,
            R.m[6] * v.x + R.m[7] * v.y + R.m[8] * v.z);
}
__device__ __forceinline__ V3 mulvT(const M3& R, V3 v) {
  return v3(R.m[0] * v.x + R.m[3] * v.y + R.m[6] * v.z, R.m[1] * v.x + R.m[4] * v.y + R.m[7] * v.z,
            R.m[2] * v.x + R.m[5] * v.y + R.m[8] * v.z);
}
__device__ __forceinline__ M3 mulm(const M3& A, const M3& B) {
  M3 C;
#pragma unroll
  for (int r = 0; r < 3; ++r) {
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      C.m[3 * r + c] = A.m[3 * r] * B.m[c] + A.m[3 * r + 1] * B.m[3 + c] + A.m[3 * r + 2] * B.m[6 + c];
    }
  }
  return C;
}
__device__ __forceinline__ Q4 qnorm(Q4 q) {
  const float inv = rsqrtf(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w + 1e-20f);
  return Q4{q.x * inv, q.y * inv, q.z * inv, q.w * inv};
}
__device__ __forceinline__ Q4 qmul(Q4 a, Q4 b) {
  return Q4{a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y, a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
            a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w, a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z};
}
__device__ __forceinline__ M3 qmat(Q4 q) {
  const float x = q.x, y = q.y, z = q.z, w = q.w;
  return M3{{1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z),
             1 - 2 * (x * x + z * z), 2 * (y * z - w * x), 2 * (x * z - w * y), 2 * (y * z + w * x),
             1 - 2 * (x * x + y * y)}};
}
__device__ __forceinline__ M3 axis_angle_m(V3 a, float th) {
  const float inv = rsqrtf(a.x * a.x + a.y * a.y + a.z * a.z + 1e-20f);
  const float x = a.x * inv, y = a.y * inv, z = a.z * inv;
  const float c = cosf(th), s = sinf(th), t = 1.0f - c;
  return M3{{t * x * x + c, t * x * y - s * z, t * x * z + s * y, t * x * y + s * z, t * y * y + c,
             t * y * z - s * x, t * x * z - s * y, t * y * z + s * x, t * z * z + c}};
}
__device__ __forceinline__ Q4 mat_quat(const M3& R) {
  const float tr = R.m[0] + R.m[4] + R.m[8];
  Q4 q;
  if (tr > 0.0f) {
    const float s = 2.0f * sqrtf(tr + 1.0f);
    q = Q4{(R.m[7] - R.m[5]) / s, (R.m[2] - R.m[6]) / s, (R.m[3] - R.m[1]) / s, 0.25f * s};
  } else if (R.m[0] > R.m[4] && R.m[0] > R.m[8]) {
    const float s = 2.0f * sqrtf(1.0f + R.m[0] - R.m[4] - R.m[8]);
    q = Q4{0.25f * s, (R.m[1] + R.m[3]) / s, (R.m[2] + R.m[6]) / s, (R.m[7] - R.m[5]) / s};
  } else if (R.m[4] > R.m[8]) {
    const float s = 2.0f * sqrtf(1.0f + R.m[4] - R.m[0] - R.m[8]);
    q = Q4{(R.m[1] + R.m[3]) / s, 0.25f * s, (R.m[5] + R.m[7]) / s, (R.m[2] - R.m[6]) / s};
  } else {
    const float s = 2.0f * sqrtf(1.0f + R.m[8] - R.m[0] - R.m[4]);
    q = Q4{(R.m[2] + R.m[6]) / s, (R.m[5] + R.m[7]) / s, 0.25f * s, (R.m[3] - R.m[1]) / s};
  }
  return qnorm(q);
}

__global__ void k_wuji_stats_pre(int N, const int* greach, int* prev_greach) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < N) prev_greach[i] = greach[i];
}

__global__ void k_wuji_stats_post(int N, const int* greach, const int* prev_greach, const float* ori_err,
                                  const uint8_t* done, const uint8_t* time_out, uint8_t* alive, uint8_t* dropped,
                                  float* goals_first, float* steps_alive, float* ori_sum, float* goals_total) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  const int g = greach[i];
  const int prev = prev_greach[i];
  const bool d = done[i] != 0;
  const bool to = time_out[i] != 0;
  if (!d && g > prev) {
    goals_total[i] += float(g - prev);
  }
  if (alive[i]) {
    steps_alive[i] += 1.0f;
    ori_sum[i] += ori_err[i];
    goals_first[i] = float(d ? prev : g);
    if (d) {
      if (!to) dropped[i] = 1;
      alive[i] = 0;
    }
  }
}

__global__ void k_wuji_write_vbo(int N, int render_n, int grid_cols, int grid_rows, float spacing_x, float spacing_y,
                                 const WujiFkTree* tree, const float* state, const float* tilt, const float* ccom,
                                 const float* goal, const int* link_ids, int num_links, int first_slot,
                                 float4* vbo_pos, float4* vbo_orn) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= render_n) return;

  float q[kNJ];
#pragma unroll
  for (int j = 0; j < kNJ; ++j) q[j] = state[size_t(tree->row_q + j) * N + i];

  V3 P[kNL];
  M3 R[kNL];
  const V3 mo = v3(tree->mount_pos[0], tree->mount_pos[1], tree->mount_pos[2]);
  P[0] = mo;
  R[0] = qmat(Q4{tree->mount_q[0], tree->mount_q[1], tree->mount_q[2], tree->mount_q[3]});
  for (int l = 1; l < kNL; ++l) {
    const int p = tree->parent[l];
    M3 L;
#pragma unroll
    for (int k = 0; k < 9; ++k) L.m[k] = tree->lrot[l][k];
    if (tree->joint[l] >= 0) {
      L = mulm(L, axis_angle_m(v3(tree->axis[l][0], tree->axis[l][1], tree->axis[l][2]), q[tree->joint[l]]));
    }
    P[l] = P[p] + mulv(R[p], v3(tree->lpos[l][0], tree->lpos[l][1], tree->lpos[l][2]));
    R[l] = mulm(R[p], L);
  }

  const Q4 q_tilt = Q4{tilt[i], tilt[size_t(N) + i], tilt[size_t(2) * N + i], tilt[size_t(3) * N + i]};
  const M3 Rt = qmat(q_tilt);

  const int gx = i % grid_cols;
  const int gy = i / grid_cols;
  const float ox = (gx - 0.5f * (grid_cols - 1)) * spacing_x;
  const float oy = (gy - 0.5f * (grid_rows - 1)) * spacing_y;

  for (int k = 0; k < num_links; ++k) {
    const int l = link_ids[k];
    const V3 pw = mo + mulv(Rt, P[l] - mo);
    const Q4 qw = mat_quat(mulm(Rt, R[l]));
    const int slot = first_slot + k * render_n + i;
    vbo_pos[slot] = make_float4(pw.x + ox, pw.y + oy, pw.z, 1.0f);
    vbo_orn[slot] = make_float4(qw.x, qw.y, qw.z, qw.w);
  }

  // Cube body (slot group `num_links`) and blue goal die (slot group `num_links + 1`)
  const Q4 cq = qnorm(Q4{state[size_t(tree->row_cq) * N + i], state[size_t(tree->row_cq + 1) * N + i],
                         state[size_t(tree->row_cq + 2) * N + i], state[size_t(tree->row_cq + 3) * N + i]});
  const V3 c_com = v3(state[size_t(tree->row_cq + 4) * N + i], state[size_t(tree->row_cq + 5) * N + i],
                      state[size_t(tree->row_cq + 6) * N + i]);
  const V3 c_off = v3(ccom[i], ccom[size_t(N) + i], ccom[size_t(2) * N + i]);
  const V3 c_hand = c_com - mulv(qmat(cq), c_off);
  const V3 c_w = mo + mulv(Rt, c_hand - mo);
  const Q4 cq_w = qmul(q_tilt, cq);
  const int cube_slot = first_slot + num_links * render_n + i;
  vbo_pos[cube_slot] = make_float4(c_w.x + ox, c_w.y + oy, c_w.z, 1.0f);
  vbo_orn[cube_slot] = make_float4(cq_w.x, cq_w.y, cq_w.z, cq_w.w);

  const Q4 gq = Q4{goal[i], goal[size_t(N) + i], goal[size_t(2) * N + i], goal[size_t(3) * N + i]};
  const Q4 gq_w = qmul(q_tilt, gq);
  const int goal_slot = first_slot + (num_links + 1) * render_n + i;
  vbo_pos[goal_slot] = make_float4(c_w.x + ox, c_w.y + oy, c_w.z + 0.105f, 1.0f);
  vbo_orn[goal_slot] = make_float4(gq_w.x, gq_w.y, gq_w.z, gq_w.w);
}

// Interactive mouse-pick soft spring applied to the picked env's cube inside the captured CUDA graph.
// When pick->env < 0 (not picking), returns immediately in 1 branch with zero overhead.
__global__ void k_wuji_apply_pick(int N, const WujiFkTree* tree, const WujiPickState* pick, float* state,
                                  const float* tilt, const float* ccom, const float* chalf, const float* mass_ratio) {
  const int i = pick->env;
  if (i < 0 || i >= N) return;

  const V3 mo = v3(tree->mount_pos[0], tree->mount_pos[1], tree->mount_pos[2]);
  const Q4 q_tilt = Q4{tilt[i], tilt[size_t(N) + i], tilt[size_t(2) * N + i], tilt[size_t(3) * N + i]};
  const M3 Rt = qmat(q_tilt);

  const Q4 cq = qnorm(Q4{state[size_t(tree->row_cq) * N + i], state[size_t(tree->row_cq + 1) * N + i],
                         state[size_t(tree->row_cq + 2) * N + i], state[size_t(tree->row_cq + 3) * N + i]});
  const M3 Rc = qmat(cq);
  const V3 c_com = v3(state[size_t(tree->row_cq + 4) * N + i], state[size_t(tree->row_cq + 5) * N + i],
                      state[size_t(tree->row_cq + 6) * N + i]);
  const V3 c_off = v3(ccom[i], ccom[size_t(N) + i], ccom[size_t(2) * N + i]);
  const V3 c_hand = c_com - mulv(Rc, c_off);

  V3 w = v3(state[size_t(tree->row_cqd) * N + i], state[size_t(tree->row_cqd + 1) * N + i],
            state[size_t(tree->row_cqd + 2) * N + i]);
  V3 v = v3(state[size_t(tree->row_cqd + 3) * N + i], state[size_t(tree->row_cqd + 4) * N + i],
            state[size_t(tree->row_cqd + 5) * N + i]);

  const V3 tgt_w = v3(pick->target[0], pick->target[1], pick->target[2]);
  const V3 tgt_H = mo + mulvT(Rt, tgt_w - mo);
  const V3 p_a = c_hand + mulv(Rc, v3(pick->local_a[0], pick->local_a[1], pick->local_a[2]));
  const V3 r = p_a - c_com;

  const float m = fmaxf(1e-3f, tree->cube_mass * (mass_ratio ? mass_ratio[i] : 1.0f));
  const float ch = fmaxf(1e-3f, chalf ? chalf[i] : tree->cube_half);
  const float invM = 1.0f / m;
  const float invI = 1.5f / (m * ch * ch);
  const float h = tree->h;
  const float omega = 6.2831853f * fminf(pick->hertz, 0.25f / h);
  const float a1 = 2.0f * pick->damping_ratio + h * omega;
  const float a2 = h * omega * a1;
  const float massScale = a2 / (1.0f + a2);
  const float biasRate = omega / a1;
  const float maxImp = pick->max_force * h;

  const V3 err = tgt_H - p_a;
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    const V3 n = v3(k == 0 ? 1.0f : 0.0f, k == 1 ? 1.0f : 0.0f, k == 2 ? 1.0f : 0.0f);
    const V3 rn = cross3(r, n);
    const float kEff = invM + invI * dot3(rn, rn);
    const float jv = dot3(v, n) + dot3(w, rn);
    const float ek = (k == 0) ? err.x : (k == 1 ? err.y : err.z);
    float dImp = massScale * (biasRate * ek - jv) / kEff;
    dImp = fminf(fmaxf(dImp, -maxImp), maxImp);
    v = v + n * (dImp * invM);
    w = w + rn * (dImp * invI);
  }

  state[size_t(tree->row_cqd) * N + i] = w.x;
  state[size_t(tree->row_cqd + 1) * N + i] = w.y;
  state[size_t(tree->row_cqd + 2) * N + i] = w.z;
  state[size_t(tree->row_cqd + 3) * N + i] = v.x;
  state[size_t(tree->row_cqd + 4) * N + i] = v.y;
  state[size_t(tree->row_cqd + 5) * N + i] = v.z;
}

__global__ void k_wuji_read_cubes(int N, int render_n, int grid_cols, int grid_rows, float spacing_x, float spacing_y,
                                  const WujiFkTree* tree, const float* state, const float* tilt, const float* ccom,
                                  float4* out_pos, float4* out_orn) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= render_n) return;
  const V3 mo = v3(tree->mount_pos[0], tree->mount_pos[1], tree->mount_pos[2]);
  const Q4 q_tilt = Q4{tilt[i], tilt[size_t(N) + i], tilt[size_t(2) * N + i], tilt[size_t(3) * N + i]};
  const M3 Rt = qmat(q_tilt);
  const int gx = i % grid_cols;
  const int gy = i / grid_cols;
  const float ox = (gx - 0.5f * (grid_cols - 1)) * spacing_x;
  const float oy = (gy - 0.5f * (grid_rows - 1)) * spacing_y;
  const Q4 cq = qnorm(Q4{state[size_t(tree->row_cq) * N + i], state[size_t(tree->row_cq + 1) * N + i],
                         state[size_t(tree->row_cq + 2) * N + i], state[size_t(tree->row_cq + 3) * N + i]});
  const V3 c_com = v3(state[size_t(tree->row_cq + 4) * N + i], state[size_t(tree->row_cq + 5) * N + i],
                      state[size_t(tree->row_cq + 6) * N + i]);
  const V3 c_off = v3(ccom[i], ccom[size_t(N) + i], ccom[size_t(2) * N + i]);
  const V3 c_hand = c_com - mulv(qmat(cq), c_off);
  const V3 c_w = mo + mulv(Rt, c_hand - mo);
  const Q4 cq_w = qmul(q_tilt, cq);
  out_pos[i] = make_float4(c_w.x + ox, c_w.y + oy, c_w.z, 1.0f);
  out_orn[i] = make_float4(cq_w.x, cq_w.y, cq_w.z, cq_w.w);
}

__global__ void k_wuji_pick_anchor(int N, int i, int grid_cols, int grid_rows, float spacing_x, float spacing_y,
                                   const WujiFkTree* tree, const float* state, const float* tilt, const float* ccom,
                                   float lx, float ly, float lz, float4* out_world_a) {
  if (i < 0 || i >= N) return;
  const V3 mo = v3(tree->mount_pos[0], tree->mount_pos[1], tree->mount_pos[2]);
  const Q4 q_tilt = Q4{tilt[i], tilt[size_t(N) + i], tilt[size_t(2) * N + i], tilt[size_t(3) * N + i]};
  const M3 Rt = qmat(q_tilt);
  const int gx = i % grid_cols;
  const int gy = i / grid_cols;
  const float ox = (gx - 0.5f * (grid_cols - 1)) * spacing_x;
  const float oy = (gy - 0.5f * (grid_rows - 1)) * spacing_y;
  const Q4 cq = qnorm(Q4{state[size_t(tree->row_cq) * N + i], state[size_t(tree->row_cq + 1) * N + i],
                         state[size_t(tree->row_cq + 2) * N + i], state[size_t(tree->row_cq + 3) * N + i]});
  const M3 Rc = qmat(cq);
  const V3 c_com = v3(state[size_t(tree->row_cq + 4) * N + i], state[size_t(tree->row_cq + 5) * N + i],
                      state[size_t(tree->row_cq + 6) * N + i]);
  const V3 c_off = v3(ccom[i], ccom[size_t(N) + i], ccom[size_t(2) * N + i]);
  const V3 c_hand = c_com - mulv(Rc, c_off);
  const V3 p_a = c_hand + mulv(Rc, v3(lx, ly, lz));
  const V3 pw = mo + mulv(Rt, p_a - mo);
  out_world_a[0] = make_float4(pw.x + ox, pw.y + oy, pw.z, 1.0f);
}

static void launchPrepare(int N, const float* dState, const float* dControl, const float* dContacts,
                          const float* dParams, float* dRows, float* dScratch, cudaStream_t s) {
  const int blocks = (N + 63) / 64;
  tds_kernel_prepare_0_float<<<blocks, 64, 0, s>>>(N, N, dState, dControl, dContacts, dParams, dRows, dScratch, 1);
#if WUJI_PREPARE_SEGS > 1
  tds_kernel_prepare_1_float<<<blocks, 64, 0, s>>>(N, N, dState, dControl, dContacts, dParams, dRows, dScratch, 1);
#endif
}

static void launchStep(int N, const float* dState, const float* dControl, const float* dContacts, const float* dRows,
                       const float* dImpulses, const float* dParams, float* dNextState, float* dImpulsesNext,
                       float* dScratch, cudaStream_t s) {
  const int blocks = (N + 63) / 64;
  tds_kernel_step_0_float<<<blocks, 64, 0, s>>>(N, N, dState, dControl, dContacts, dRows, dImpulses, dParams,
                                                dNextState, dImpulsesNext, dScratch, 1);
#if WUJI_STEP_SEGS > 1
  tds_kernel_step_1_float<<<blocks, 64, 0, s>>>(N, N, dState, dControl, dContacts, dRows, dImpulses, dParams,
                                                dNextState, dImpulsesNext, dScratch, 1);
#endif
#if WUJI_STEP_SEGS > 2
  tds_kernel_step_2_float<<<blocks, 64, 0, s>>>(N, N, dState, dControl, dContacts, dRows, dImpulses, dParams,
                                                dNextState, dImpulsesNext, dScratch, 1);
#endif
}

struct WujiEval {
  int device = 0;
  int N = 0;
  float cube_half = 0.03f;
  cudaStream_t stream = nullptr;
  cudaGraphExec_t exec = nullptr;
  void* task = nullptr;
  void* ppo = nullptr;

  float *dState = nullptr, *dNextState = nullptr, *dControl = nullptr, *dContacts = nullptr;
  float *dTParams = nullptr, *dRows = nullptr, *dImpulses = nullptr, *dImpulsesNext = nullptr;
  float *dScratch = nullptr, *dObs = nullptr, *dAct = nullptr, *dRew = nullptr;
  uint8_t *dDone = nullptr, *dTo = nullptr;

  // Task internal pointers (not owned).
  const float *pTilt = nullptr, *pCcom = nullptr, *pGoal = nullptr, *pOriErr = nullptr;
  const float *pChalf = nullptr, *pMassRatio = nullptr;
  const int* pGreach = nullptr;

  // Evaluation stats & FK buffers.
  int* dPrevGreach = nullptr;
  uint8_t *dAlive = nullptr, *dDropped = nullptr;
  float *dGoalsFirst = nullptr, *dStepsAlive = nullptr, *dOriSum = nullptr, *dGoalsTotal = nullptr;
  WujiFkTree* dTree = nullptr;
  WujiPickState* dPick = nullptr;
  float4* dAnchorOut = nullptr;
  float4* hAnchorPinned = nullptr;
  cudaEvent_t anchorEvent = nullptr;
  float4 anchorCache = {0.f, 0.f, 0.f, 0.f};
  bool anchorValid = false;
  bool anchorPending = false;
  int* dLinkIds = nullptr;
  int cachedNumLinks = 0;
  float4 *dStagePos = nullptr, *dStageOrn = nullptr;
  int stageCap = 0;
};

static bool readFileSlice(const char* path, long long offset, size_t bytes, void* dst) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;
  f.seekg(offset, std::ios::beg);
  return static_cast<bool>(f.read(static_cast<char*>(dst), static_cast<std::streamsize>(bytes)));
}

static void* allocZero(size_t bytes) {
  void* p = nullptr;
  const size_t sz = bytes > 0 ? bytes : 4;
  if (cudaMalloc(&p, sz) != cudaSuccess) return nullptr;
  if (cudaMemset(p, 0, sz) != cudaSuccess) {
    cudaFree(p);
    return nullptr;
  }
  return p;
}

}  // namespace

extern "C" {

// offsets_i64 layout (13 pairs of offset, bytes = 26 int64s):
//   0: model, 1: hulls, 2: params, 3: obs_mean, 4: obs_std,
//   5: W0, 6: b0, 7: W1, 8: b1, 9: W2, 10: b2, 11: W3, 12: b3
void* wuji_eval_create(int device, int num_envs, unsigned int seed, int bf16, const char* data_bin_path,
                       const long long* offsets_and_bytes_26) {
  if (num_envs < 1 || !data_bin_path || !offsets_and_bytes_26) return nullptr;
  if (static_cast<int>(sizeof(WujiModelMirror)) != hand_task_model_size()) {
    std::fprintf(stderr, "wuji_eval: WujiModelMirror size %zu != hand_task_model_size %d\n", sizeof(WujiModelMirror),
                 hand_task_model_size());
    return nullptr;
  }

  WUJI_CK(cudaSetDevice(device));

  auto loadSec = [&](int idx, std::vector<char>& out) -> bool {
    const long long off = offsets_and_bytes_26[2 * idx];
    const size_t sz = static_cast<size_t>(offsets_and_bytes_26[2 * idx + 1]);
    out.resize(sz);
    return readFileSlice(data_bin_path, off, sz, out.data());
  };

  std::vector<char> modelBytes, hullsBytes, paramsBytes;
  std::vector<char> obsMeanB, obsStdB, w0B, b0B, w1B, b1B, w2B, b2B, w3B, b3B;
  if (!loadSec(0, modelBytes) || !loadSec(1, hullsBytes) || !loadSec(2, paramsBytes) || !loadSec(3, obsMeanB) ||
      !loadSec(4, obsStdB) || !loadSec(5, w0B) || !loadSec(6, b0B) || !loadSec(7, w1B) || !loadSec(8, b1B) ||
      !loadSec(9, w2B) || !loadSec(10, b2B) || !loadSec(11, w3B) || !loadSec(12, b3B)) {
    std::fprintf(stderr, "wuji_eval: failed reading sections from %s\n", data_bin_path);
    return nullptr;
  }

  if (static_cast<int>(modelBytes.size()) != hand_task_model_size() ||
      static_cast<int>(hullsBytes.size()) != 27 * hand_task_hull_size() ||
      static_cast<int>(paramsBytes.size()) != hand_task_num_params() * static_cast<int>(sizeof(float))) {
    std::fprintf(stderr, "wuji_eval: binary section size mismatch\n");
    return nullptr;
  }

  WujiModelMirror modelCopy{};
  std::memcpy(&modelCopy, modelBytes.data(), sizeof(WujiModelMirror));
  modelCopy.N = num_envs;
  modelCopy.seed_lo = seed;
  modelCopy.seed_hi = 0u;
  std::memcpy(modelBytes.data(), &modelCopy, sizeof(WujiModelMirror));

  WujiEval* ev = new WujiEval();
  ev->device = device;
  ev->N = num_envs;
  ev->cube_half = modelCopy.cube_half;

  MmpPpoConfig cfg = mmp_ppo_config_default();
  cfg.num_envs = num_envs;
  cfg.num_steps_per_env = 1;
  cfg.obs_actor_dim = kWujiOA;
  cfg.obs_critic_dim = kWujiOC;
  cfg.act_dim = kWujiActDim;
  cfg.num_actor_hidden = 3;
  cfg.actor_hidden[0] = 512;
  cfg.actor_hidden[1] = 256;
  cfg.actor_hidden[2] = 128;
  cfg.num_critic_hidden = 4;
  cfg.critic_hidden[0] = 512;
  cfg.critic_hidden[1] = 512;
  cfg.critic_hidden[2] = 256;
  cfg.critic_hidden[3] = 128;
  cfg.epochs = 1;
  cfg.minibatches = 1;
  cfg.std_mode = MMP_PPO_STD_HETEROSCEDASTIC;
  cfg.obs_norm_mode = MMP_PPO_NORM_PER_STEP;
  cfg.streams = 1;
  cfg.tf32 = 1;
  cfg.epi = 1;
  cfg.bf16 = bf16 ? 1 : 0;

  const MmpPpoBufferDims bd = mmp_ppo_buffer_dims(cfg.obs_actor_dim, cfg.obs_critic_dim, cfg.act_dim);
  const int maxScratch = kWujiPrepareScratch > kWujiStepScratch ? kWujiPrepareScratch : kWujiStepScratch;

  ev->dState = static_cast<float*>(allocZero(size_t(kWujiStateDim) * num_envs * sizeof(float)));
  ev->dNextState = static_cast<float*>(allocZero(size_t(kWujiStateDim) * num_envs * sizeof(float)));
  ev->dControl = static_cast<float*>(allocZero(size_t(kWujiControlDim) * num_envs * sizeof(float)));
  ev->dContacts = static_cast<float*>(allocZero(size_t(kWujiContactsDim) * num_envs * sizeof(float)));
  ev->dTParams = static_cast<float*>(allocZero(size_t(kWujiParamsDim) * num_envs * sizeof(float)));
  ev->dRows = static_cast<float*>(allocZero(size_t(kWujiRowsDim) * num_envs * sizeof(float)));
  ev->dImpulses = static_cast<float*>(allocZero(size_t(kWujiImpulsesDim) * num_envs * sizeof(float)));
  ev->dImpulsesNext = static_cast<float*>(allocZero(size_t(kWujiImpulsesDim) * num_envs * sizeof(float)));
  ev->dScratch = static_cast<float*>(allocZero(size_t(maxScratch) * num_envs * sizeof(float)));
  ev->dObs = static_cast<float*>(allocZero(size_t(num_envs) * bd.obs_row * sizeof(float)));
  ev->dAct = static_cast<float*>(allocZero(size_t(num_envs) * bd.act_row * sizeof(float)));
  ev->dRew = static_cast<float*>(allocZero(size_t(num_envs) * sizeof(float)));
  ev->dDone = static_cast<uint8_t*>(allocZero(size_t(num_envs)));
  ev->dTo = static_cast<uint8_t*>(allocZero(size_t(num_envs)));

  ev->dPrevGreach = static_cast<int*>(allocZero(size_t(num_envs) * sizeof(int)));
  ev->dAlive = static_cast<uint8_t*>(allocZero(size_t(num_envs)));
  ev->dDropped = static_cast<uint8_t*>(allocZero(size_t(num_envs)));
  ev->dGoalsFirst = static_cast<float*>(allocZero(size_t(num_envs) * sizeof(float)));
  ev->dStepsAlive = static_cast<float*>(allocZero(size_t(num_envs) * sizeof(float)));
  ev->dOriSum = static_cast<float*>(allocZero(size_t(num_envs) * sizeof(float)));
  ev->dGoalsTotal = static_cast<float*>(allocZero(size_t(num_envs) * sizeof(float)));
  WUJI_CK(cudaMemset(ev->dAlive, 1, size_t(num_envs)));

  WUJI_CK(cudaStreamCreateWithFlags(&ev->stream, cudaStreamNonBlocking));

  ev->task = hand_task_create(modelBytes.data(), hullsBytes.data(), reinterpret_cast<const float*>(paramsBytes.data()),
                              1, ev->dState, ev->dControl, ev->dContacts, ev->dImpulses, ev->dTParams, ev->dObs,
                              ev->dRew, ev->dDone, ev->dTo, ev->dAct, bd.act_row, bd.obs_row, 1);
  if (!ev->task) {
    std::fprintf(stderr, "wuji_eval: hand_task_create failed\n");
    return nullptr;
  }

  auto lookup = [&](const char* name, const void** dst) -> bool {
    void* ptr = nullptr;
    long long count = 0;
    int dtype = 0;
    if (!hand_task_array(ev->task, name, &ptr, &count, &dtype)) return false;
    *dst = ptr;
    return true;
  };
  if (!lookup("tilt", reinterpret_cast<const void**>(&ev->pTilt)) ||
      !lookup("ccom", reinterpret_cast<const void**>(&ev->pCcom)) ||
      !lookup("goal", reinterpret_cast<const void**>(&ev->pGoal)) ||
      !lookup("ori_err", reinterpret_cast<const void**>(&ev->pOriErr)) ||
      !lookup("greach", reinterpret_cast<const void**>(&ev->pGreach))) {
    std::fprintf(stderr, "wuji_eval: failed looking up hand_task arrays\n");
    return nullptr;
  }
  lookup("chalf", reinterpret_cast<const void**>(&ev->pChalf));
  lookup("mass_ratio", reinterpret_cast<const void**>(&ev->pMassRatio));

  // Upload FK tree for GPU VBO writing & mouse picking.
  WujiFkTree hTree{};
  hTree.row_q = modelCopy.row_q;
  hTree.row_cq = modelCopy.row_cq;
  hTree.row_cqd = modelCopy.row_cqd;
  hTree.h = modelCopy.h;
  hTree.cube_mass = modelCopy.cube_mass;
  hTree.cube_half = modelCopy.cube_half;
  std::memcpy(hTree.parent, modelCopy.parent, sizeof(hTree.parent));
  std::memcpy(hTree.joint, modelCopy.joint, sizeof(hTree.joint));
  std::memcpy(hTree.lpos, modelCopy.lpos, sizeof(hTree.lpos));
  std::memcpy(hTree.lrot, modelCopy.lrot, sizeof(hTree.lrot));
  std::memcpy(hTree.axis, modelCopy.axis, sizeof(hTree.axis));
  std::memcpy(hTree.mount_pos, modelCopy.mount_pos, sizeof(hTree.mount_pos));
  std::memcpy(hTree.mount_q, modelCopy.mount_q, sizeof(hTree.mount_q));
  WUJI_CK(cudaMalloc(&ev->dTree, sizeof(WujiFkTree)));
  WUJI_CK(cudaMemcpy(ev->dTree, &hTree, sizeof(WujiFkTree), cudaMemcpyHostToDevice));

  WujiPickState initPick{};
  initPick.env = -1;
  WUJI_CK(cudaMalloc(&ev->dPick, sizeof(WujiPickState)));
  WUJI_CK(cudaMemcpy(ev->dPick, &initPick, sizeof(WujiPickState), cudaMemcpyHostToDevice));
  WUJI_CK(cudaMalloc(&ev->dAnchorOut, sizeof(float4)));
  WUJI_CK(cudaHostAlloc(reinterpret_cast<void**>(&ev->hAnchorPinned), sizeof(float4), cudaHostAllocDefault));
  WUJI_CK(cudaEventCreateWithFlags(&ev->anchorEvent, cudaEventDisableTiming));

  // Create PPO and load pre-trained actor weights & observation normalizer from wuji_data.bin.
  // If BF16/CUTLASS was requested on a build without CUTLASS, automatically fall back to cuBLASLt TF32.
  ev->ppo = mmp_ppo_create_cfg(&cfg, 42ull, ev->dObs, ev->dRew, ev->dDone, ev->dTo, ev->dAct);
  if (!ev->ppo && cfg.bf16) {
    cfg.bf16 = 0;
    cfg.epi = 0;
    ev->ppo = mmp_ppo_create_cfg(&cfg, 42ull, ev->dObs, ev->dRew, ev->dDone, ev->dTo, ev->dAct);
  }
  if (!ev->ppo) {
    std::fprintf(stderr, "wuji_eval: mmp_ppo_create_cfg failed\n");
    return nullptr;
  }

  int d[16] = {};
  mmp_ppo_dims(ev->ppo, d);
  const int O = d[0], OPa = d[1], AP = d[3], AO = d[9];
  long long offs[64] = {};
  mmp_ppo_layout(ev->ppo, offs);
  const int nParams = mmp_ppo_num_params(ev->ppo);
  std::vector<float> flat(static_cast<size_t>(nParams), 0.0f);

  const float* Ws[4] = {reinterpret_cast<const float*>(w0B.data()), reinterpret_cast<const float*>(w1B.data()),
                        reinterpret_cast<const float*>(w2B.data()), reinterpret_cast<const float*>(w3B.data())};
  const float* Bs[4] = {reinterpret_cast<const float*>(b0B.data()), reinterpret_cast<const float*>(b1B.data()),
                        reinterpret_cast<const float*>(b2B.data()), reinterpret_cast<const float*>(b3B.data())};
  const int realIn[4] = {kWujiOA, 512, 256, 128};
  const int realOut[4] = {512, 256, 128, 2 * kWujiActDim};
  const int padOut[4] = {512, 256, 128, AO};
  (void)OPa;

  for (int l = 0; l < 4; ++l) {
    const long long wo = offs[2 * l];
    const long long bo = offs[2 * l + 1];
    const int ri = realIn[l], ro = realOut[l], po = padOut[l];
    const float* W = Ws[l];
    const float* b = Bs[l];
    for (int c = 0; c < ro; ++c) {
      const int col = (l == 3 && c >= kWujiActDim) ? (AP + (c - kWujiActDim)) : c;
      for (int r = 0; r < ri; ++r) {
        flat[wo + size_t(r) * po + col] = W[size_t(c) * ri + r];
      }
      flat[bo + col] = b[c];
    }
    if (l == 3) {
      for (int c = kWujiActDim; c < AP; ++c) flat[bo + AP + c] = 1.0f;
    }
  }
  if (!mmp_ppo_set_params(ev->ppo, flat.data())) {
    std::fprintf(stderr, "wuji_eval: mmp_ppo_set_params failed\n");
    return nullptr;
  }

  std::vector<float> normHost(3 * size_t(O), 0.0f);
  std::fill(normHost.begin() + size_t(O), normHost.begin() + 2 * size_t(O), 1.0f);
  std::fill(normHost.begin() + 2 * size_t(O), normHost.end(), 1.0f - kNormEps);
  const float* hMean = reinterpret_cast<const float*>(obsMeanB.data());
  const float* hStd = reinterpret_cast<const float*>(obsStdB.data());
  for (int c = 0; c < kWujiOA; ++c) {
    normHost[c] = hMean[c];
    normHost[size_t(O) + c] = hStd[c] * hStd[c];
    normHost[2 * size_t(O) + c] = hStd[c];
  }
  const double normCount = 1.0e6;
  if (!mmp_ppo_set_norm(ev->ppo, normHost.data(), &normCount)) {
    std::fprintf(stderr, "wuji_eval: mmp_ppo_set_norm failed\n");
    return nullptr;
  }
  mmp_ppo_set_mode(ev->ppo, /*deterministic=*/1, /*update_norm=*/0);

  // Initialize environment and apply eval.py's startup reset (salt 12345).
  if (!hand_task_init(ev->task, ev->stream)) return nullptr;
  uint8_t* dOnes = static_cast<uint8_t*>(allocZero(size_t(num_envs)));
  WUJI_CK(cudaMemsetAsync(dOnes, 1, size_t(num_envs), ev->stream));
  if (!hand_task_reset_mask(ev->task, dOnes, 12345ull, ev->stream)) {
    cudaFree(dOnes);
    return nullptr;
  }
  WUJI_CK(cudaStreamSynchronize(ev->stream));
  cudaFree(dOnes);

  auto enqueueStep = [&]() {
    const int blk = (num_envs + 63) / 64;
    k_wuji_stats_pre<<<blk, 64, 0, ev->stream>>>(num_envs, ev->pGreach, ev->dPrevGreach);
    mmp_ppo_act(ev->ppo, 0, ev->stream);
    hand_task_pre(ev->task, 0, ev->stream);
    for (int dec = 0; dec < kWujiDecimation; ++dec) {
      hand_task_collide(ev->task, ev->stream);
      launchPrepare(num_envs, ev->dState, ev->dControl, ev->dContacts, ev->dTParams, ev->dRows, ev->dScratch,
                    ev->stream);
      for (int k = 0; k < kWujiSubsteps; ++k) {
        hand_task_substep(ev->task, k == 0 ? 1 : 0, ev->stream);
        k_wuji_apply_pick<<<1, 1, 0, ev->stream>>>(num_envs, ev->dTree, ev->dPick, ev->dState, ev->pTilt, ev->pCcom,
                                                   ev->pChalf, ev->pMassRatio);
        launchStep(num_envs, ev->dState, ev->dControl, ev->dContacts, ev->dRows, ev->dImpulses, ev->dTParams,
                   ev->dNextState, ev->dImpulsesNext, ev->dScratch, ev->stream);
        cudaMemcpyAsync(ev->dImpulses, ev->dImpulsesNext, size_t(kWujiImpulsesDim) * num_envs * sizeof(float),
                        cudaMemcpyDeviceToDevice, ev->stream);
        cudaMemcpyAsync(ev->dState, ev->dNextState, size_t(kWujiStateDim) * num_envs * sizeof(float),
                        cudaMemcpyDeviceToDevice, ev->stream);
      }
    }
    hand_task_post(ev->task, 0, ev->stream);
    k_wuji_stats_post<<<blk, 64, 0, ev->stream>>>(num_envs, ev->pGreach, ev->dPrevGreach, ev->pOriErr, ev->dDone,
                                                  ev->dTo, ev->dAlive, ev->dDropped, ev->dGoalsFirst, ev->dStepsAlive,
                                                  ev->dOriSum, ev->dGoalsTotal);
  };

  // Warmup eager step (autotunes CUTLASS/cuBLASLt & allocates workspaces), then capture CUDA graph.
  enqueueStep();
  WUJI_CK(cudaStreamSynchronize(ev->stream));

  cudaGraph_t graph = nullptr;
  WUJI_CK(cudaStreamBeginCapture(ev->stream, cudaStreamCaptureModeGlobal));
  enqueueStep();
  WUJI_CK(cudaStreamEndCapture(ev->stream, &graph));
  WUJI_CK(cudaGraphInstantiate(&ev->exec, graph, nullptr, nullptr, 0));
  WUJI_CK(cudaGraphDestroy(graph));

  return ev;
}

int wuji_eval_step(void* handle, int num_steps) {
  auto* ev = static_cast<WujiEval*>(handle);
  if (!ev || num_steps < 0) return 0;
  WUJI_CK_INT(cudaSetDevice(ev->device));
  for (int s = 0; s < num_steps; ++s) {
    WUJI_CK_INT(cudaGraphLaunch(ev->exec, ev->stream));
  }
  return 1;
}

int wuji_eval_sync(void* handle) {
  auto* ev = static_cast<WujiEval*>(handle);
  if (!ev) return 0;
  WUJI_CK_INT(cudaSetDevice(ev->device));
  WUJI_CK_INT(cudaStreamSynchronize(ev->stream));
  return 1;
}

// Writes [goals_per_min, drop_rate, ori_err_mean, goals_total_mean, mean_steps_alive, cube_half]
int wuji_eval_stats(void* handle, double* out6) {
  auto* ev = static_cast<WujiEval*>(handle);
  if (!ev || !out6) return 0;
  WUJI_CK_INT(cudaSetDevice(ev->device));
  WUJI_CK_INT(cudaStreamSynchronize(ev->stream));
  const int N = ev->N;
  std::vector<uint8_t> hDrop(N);
  std::vector<float> hGoals(N), hSteps(N), hOri(N), hTot(N);
  WUJI_CK_INT(cudaMemcpy(hDrop.data(), ev->dDropped, N, cudaMemcpyDeviceToHost));
  WUJI_CK_INT(cudaMemcpy(hGoals.data(), ev->dGoalsFirst, size_t(N) * sizeof(float), cudaMemcpyDeviceToHost));
  WUJI_CK_INT(cudaMemcpy(hSteps.data(), ev->dStepsAlive, size_t(N) * sizeof(float), cudaMemcpyDeviceToHost));
  WUJI_CK_INT(cudaMemcpy(hOri.data(), ev->dOriSum, size_t(N) * sizeof(float), cudaMemcpyDeviceToHost));
  WUJI_CK_INT(cudaMemcpy(hTot.data(), ev->dGoalsTotal, size_t(N) * sizeof(float), cudaMemcpyDeviceToHost));
  double sumDrop = 0.0, sumGoals = 0.0, sumSteps = 0.0, sumOri = 0.0, sumTot = 0.0;
  for (int i = 0; i < N; ++i) {
    sumDrop += hDrop[i];
    sumGoals += hGoals[i];
    sumSteps += hSteps[i];
    sumOri += hOri[i];
    sumTot += hTot[i];
  }
  const double minutes = sumSteps * 0.02 / 60.0;
  out6[0] = minutes > 0.0 ? sumGoals / minutes : 0.0;
  out6[1] = sumDrop / N;
  out6[2] = sumSteps > 0.0 ? sumOri / sumSteps : 0.0;
  out6[3] = sumTot / N;
  out6[4] = sumSteps / N;
  out6[5] = ev->cube_half;
  return 1;
}

int wuji_eval_write_vbo(void* handle, int render_n, int grid_cols, int grid_rows, float spacing_x, float spacing_y,
                        const int* link_ids, int num_links, int first_slot, uintptr_t vbo_pos_ptr,
                        uintptr_t vbo_orn_ptr) {
  auto* ev = static_cast<WujiEval*>(handle);
  if (!ev || render_n < 1 || render_n > ev->N || !link_ids || num_links < 1) return 0;
  WUJI_CK_INT(cudaSetDevice(ev->device));
  if (ev->cachedNumLinks != num_links) {
    if (ev->dLinkIds) cudaFree(ev->dLinkIds);
    WUJI_CK_INT(cudaMalloc(&ev->dLinkIds, size_t(num_links) * sizeof(int)));
    WUJI_CK_INT(cudaMemcpy(ev->dLinkIds, link_ids, size_t(num_links) * sizeof(int), cudaMemcpyHostToDevice));
    ev->cachedNumLinks = num_links;
  }
  const int blk = (render_n + 63) / 64;
  k_wuji_write_vbo<<<blk, 64, 0, ev->stream>>>(
      ev->N, render_n, grid_cols, grid_rows, spacing_x, spacing_y, ev->dTree, ev->dState, ev->pTilt, ev->pCcom,
      ev->pGoal, ev->dLinkIds, num_links, first_slot, reinterpret_cast<float4*>(vbo_pos_ptr),
      reinterpret_cast<float4*>(vbo_orn_ptr));
  WUJI_CK_INT(cudaGetLastError());
  WUJI_CK_INT(cudaStreamSynchronize(ev->stream));
  return 1;
}

int wuji_eval_read_transforms(void* handle, int render_n, int grid_cols, int grid_rows, float spacing_x,
                              float spacing_y, const int* link_ids, int num_links, float* out_pos3, float* out_orn4) {
  auto* ev = static_cast<WujiEval*>(handle);
  if (!ev || render_n < 1 || render_n > ev->N || !link_ids || num_links < 1 || !out_pos3 || !out_orn4) return 0;
  WUJI_CK_INT(cudaSetDevice(ev->device));
  const int total = (num_links + 2) * render_n;
  if (ev->stageCap < total) {
    if (ev->dStagePos) cudaFree(ev->dStagePos);
    if (ev->dStageOrn) cudaFree(ev->dStageOrn);
    WUJI_CK_INT(cudaMalloc(&ev->dStagePos, size_t(total) * sizeof(float4)));
    WUJI_CK_INT(cudaMalloc(&ev->dStageOrn, size_t(total) * sizeof(float4)));
    ev->stageCap = total;
  }
  if (!wuji_eval_write_vbo(handle, render_n, grid_cols, grid_rows, spacing_x, spacing_y, link_ids, num_links, 0,
                           reinterpret_cast<uintptr_t>(ev->dStagePos), reinterpret_cast<uintptr_t>(ev->dStageOrn))) {
    return 0;
  }
  std::vector<float4> hPos(total);
  WUJI_CK_INT(cudaMemcpy(hPos.data(), ev->dStagePos, size_t(total) * sizeof(float4), cudaMemcpyDeviceToHost));
  WUJI_CK_INT(cudaMemcpy(out_orn4, ev->dStageOrn, size_t(total) * sizeof(float4), cudaMemcpyDeviceToHost));
  for (int i = 0; i < total; ++i) {
    out_pos3[3 * i + 0] = hPos[i].x;
    out_pos3[3 * i + 1] = hPos[i].y;
    out_pos3[3 * i + 2] = hPos[i].z;
  }
  return 1;
}

int wuji_eval_set_pick(void* handle, int env, const float* target3, const float* local_a3, float hertz,
                       float damping_ratio, float max_force) {
  auto* ev = static_cast<WujiEval*>(handle);
  if (!ev || !ev->dPick || !target3 || !local_a3 || env < 0 || env >= ev->N) return 0;
  WUJI_CK_INT(cudaSetDevice(ev->device));
  WujiPickState hp{};
  hp.env = env;
  hp.target[0] = target3[0];
  hp.target[1] = target3[1];
  hp.target[2] = target3[2];
  hp.local_a[0] = local_a3[0];
  hp.local_a[1] = local_a3[1];
  hp.local_a[2] = local_a3[2];
  hp.hertz = hertz > 0.0f ? hertz : 14.0f;
  hp.damping_ratio = damping_ratio > 0.0f ? damping_ratio : 1.0f;
  hp.max_force = max_force > 0.0f ? max_force : 5.0f;
  WUJI_CK_INT(cudaMemcpyAsync(ev->dPick, &hp, sizeof(hp), cudaMemcpyHostToDevice, ev->stream));
  return 1;
}

int wuji_eval_clear_pick(void* handle) {
  auto* ev = static_cast<WujiEval*>(handle);
  if (!ev || !ev->dPick) return 0;
  WUJI_CK_INT(cudaSetDevice(ev->device));
  WujiPickState hp{};
  hp.env = -1;
  ev->anchorValid = false;
  ev->anchorPending = false;
  WUJI_CK_INT(cudaMemcpyAsync(ev->dPick, &hp, sizeof(hp), cudaMemcpyHostToDevice, ev->stream));
  return 1;
}

int wuji_eval_read_cubes(void* handle, int render_n, int grid_cols, int grid_rows, float spacing_x, float spacing_y,
                         float* out_pos3, float* out_orn4) {
  auto* ev = static_cast<WujiEval*>(handle);
  if (!ev || render_n < 1 || render_n > ev->N || !out_pos3 || !out_orn4) return 0;
  WUJI_CK_INT(cudaSetDevice(ev->device));
  if (ev->stageCap < render_n) {
    if (ev->dStagePos) cudaFree(ev->dStagePos);
    if (ev->dStageOrn) cudaFree(ev->dStageOrn);
    WUJI_CK_INT(cudaMalloc(&ev->dStagePos, size_t(render_n) * sizeof(float4)));
    WUJI_CK_INT(cudaMalloc(&ev->dStageOrn, size_t(render_n) * sizeof(float4)));
    ev->stageCap = render_n;
  }
  const int blk = (render_n + 63) / 64;
  k_wuji_read_cubes<<<blk, 64, 0, ev->stream>>>(ev->N, render_n, grid_cols, grid_rows, spacing_x, spacing_y, ev->dTree,
                                                ev->dState, ev->pTilt, ev->pCcom, ev->dStagePos, ev->dStageOrn);
  WUJI_CK_INT(cudaGetLastError());
  std::vector<float4> hPos(render_n);
  WUJI_CK_INT(cudaMemcpyAsync(hPos.data(), ev->dStagePos, size_t(render_n) * sizeof(float4), cudaMemcpyDeviceToHost,
                              ev->stream));
  WUJI_CK_INT(cudaMemcpyAsync(out_orn4, ev->dStageOrn, size_t(render_n) * sizeof(float4), cudaMemcpyDeviceToHost,
                              ev->stream));
  WUJI_CK_INT(cudaStreamSynchronize(ev->stream));
  for (int i = 0; i < render_n; ++i) {
    out_pos3[3 * i + 0] = hPos[i].x;
    out_pos3[3 * i + 1] = hPos[i].y;
    out_pos3[3 * i + 2] = hPos[i].z;
  }
  return 1;
}

int wuji_eval_get_pick_anchor(void* handle, int env, int grid_cols, int grid_rows, float spacing_x, float spacing_y,
                              const float* local_a3, float* out_world_a3) {
  auto* ev = static_cast<WujiEval*>(handle);
  if (!ev || !ev->dAnchorOut || !ev->hAnchorPinned || !ev->anchorEvent || !local_a3 || !out_world_a3 || env < 0 ||
      env >= ev->N)
    return 0;
  WUJI_CK_INT(cudaSetDevice(ev->device));
  if (ev->anchorPending && cudaEventQuery(ev->anchorEvent) == cudaSuccess) {
    ev->anchorCache = ev->hAnchorPinned[0];
    ev->anchorValid = true;
    ev->anchorPending = false;
  }
  if (!ev->anchorPending) {
    k_wuji_pick_anchor<<<1, 1, 0, ev->stream>>>(ev->N, env, grid_cols, grid_rows, spacing_x, spacing_y, ev->dTree,
                                                ev->dState, ev->pTilt, ev->pCcom, local_a3[0], local_a3[1],
                                                local_a3[2], ev->dAnchorOut);
    WUJI_CK_INT(cudaMemcpyAsync(ev->hAnchorPinned, ev->dAnchorOut, sizeof(float4), cudaMemcpyDeviceToHost, ev->stream));
    WUJI_CK_INT(cudaEventRecord(ev->anchorEvent, ev->stream));
    ev->anchorPending = true;
  }
  if (!ev->anchorValid) return 0;
  out_world_a3[0] = ev->anchorCache.x;
  out_world_a3[1] = ev->anchorCache.y;
  out_world_a3[2] = ev->anchorCache.z;
  return 1;
}

void wuji_eval_destroy(void* handle) {
  auto* ev = static_cast<WujiEval*>(handle);
  if (!ev) return;
  cudaSetDevice(ev->device);
  if (ev->exec) cudaGraphExecDestroy(ev->exec);
  if (ev->ppo) mmp_ppo_destroy(ev->ppo);
  if (ev->task) hand_task_destroy(ev->task);
  if (ev->anchorEvent) cudaEventDestroy(ev->anchorEvent);
  if (ev->hAnchorPinned) cudaFreeHost(ev->hAnchorPinned);
  if (ev->stream) cudaStreamDestroy(ev->stream);
  cudaFree(ev->dPick);
  cudaFree(ev->dAnchorOut);
  cudaFree(ev->dState);
  cudaFree(ev->dNextState);
  cudaFree(ev->dControl);
  cudaFree(ev->dContacts);
  cudaFree(ev->dTParams);
  cudaFree(ev->dRows);
  cudaFree(ev->dImpulses);
  cudaFree(ev->dImpulsesNext);
  cudaFree(ev->dScratch);
  cudaFree(ev->dObs);
  cudaFree(ev->dAct);
  cudaFree(ev->dRew);
  cudaFree(ev->dDone);
  cudaFree(ev->dTo);
  cudaFree(ev->dPrevGreach);
  cudaFree(ev->dAlive);
  cudaFree(ev->dDropped);
  cudaFree(ev->dGoalsFirst);
  cudaFree(ev->dStepsAlive);
  cudaFree(ev->dOriSum);
  cudaFree(ev->dGoalsTotal);
  cudaFree(ev->dTree);
  cudaFree(ev->dLinkIds);
  cudaFree(ev->dStagePos);
  cudaFree(ev->dStageOrn);
  delete ev;
}

}  // extern "C"
