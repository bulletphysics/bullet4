// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// wuji-isaaclab's Wuji-Hand2-Reorient-v0 as CUDA kernels on tds_bake's arrays (hand_tds.py's baked world):
//
//   k_collide    a world step's contacts: each of the 27 colliders' convex hull (hand_model.py) against each world's
//                cube, a thread a (collider, world): the link's forward kinematics, a bounding-sphere cull, SAT (the
//                cube's faces, the hull's faces, edge pairs by Gregorius' Gauss map test), face clipping (or the
//                closest points of an edge pair), reduction to 4 points, the slot's anchors in the link's and the
//                cube's frames, and the warm start of the points that stayed (matched by their link anchors)
//   k_substep    before every tds_bake sub-step: each world's gravity (the hand tilted by its reset pitch: the
//                simulation runs in the untilted hand's frame) on the cube's velocity and, as feedforward torques, on
//                the hand's joints; at a world step's first sub-step also the actuators' torques of Isaac Lab's
//                ImplicitActuator (for the torque reward) and the joint velocities before the step (joint_acc)
//   k_pre        the policy step's actions: JointPositionOffsetEMAAction (clip, offset from the default pose, soft
//                limits, EMA, warmup hold), the targets less each world's encoder bias into the control
//   k_post1      after the physics: episode length, terminations (time_out, cage_drop, nan_guard), the 9 rewards
//                (x their weights x step_dt), the episode metrics, the logger's sums, the curriculum's sums
//   k_cur        one thread: the curriculum values (reorient_success_curriculum, adaptive_episode_curriculum) and the
//                common step counter
//   k_post2      the resets (root pitch, joints, cube pose, command, action/reward/metric state, history), the
//                command's state machine for every world, the interval velocity disturbance, the observations (the
//                actor's 207 with noise and injections, the critic's 413) with their 3-step histories
//
// Startup domain randomization (k_startup): the hand colliders' friction, the cube's size, centre of mass and mass,
// the PD gains (log-uniform), the encoder bias. Not randomized (tds_bake bakes them): link masses and inertias, joint
// armature.
//
// Conventions: quaternions x y z w (tds_bake's); the hand frame H is the world frame of the untilted hand (the mount at
// hand2_constants' HAND2_MOUNT_POS_W); a world's tilt is a rotation about the world's y axis through the mount's origin.
// Per-world arrays are structure-of-arrays, element k of world i at k * N + i (tds_bake's (dim, N) layout).
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr int NSC = 25, NSP = 320;
constexpr int NJ = 20, NL = 33, NH = 27, HV = 32, HF = 64, HE = 96, HFI = 192, NCAGE = 21, NFG = 5, SP = 4;
constexpr int NR = 9, NM = 13, NT = 3, NCMD = 6;
constexpr int OA = 207, OC = 413;
constexpr int RING = 100;
constexpr int ISN = 32;  // per-iteration stats: iteration, mean reward, mean length, episodes in the ring, curricula,
                         // counter, then MMP_PPO's 16 stats from 8
constexpr float PI = 3.14159265358979f;

// ------------------------------------------------------------------------------------------------- parameters
#define PARAMS(X)                                                                                                    \
  X(w_orientation_alignment, 15.0f) X(w_hand_pose, -0.2f) X(w_action_hf, -30.0f) X(w_torque, -24.0f)                \
  X(w_tip_slide, -0.3f) X(w_cage_escape, -500.0f) X(w_finger_collision, -1.0f) X(w_hold_escalation, 4.694f)         \
  X(w_palm_detach, 0.5f) X(align_bound, 0.2f) X(align_margin, 3.14159f) X(action_scale, 0.5f) X(ema_alpha, 0.3f)    \
  X(warmup_steps, 20.0f) X(success_threshold, 0.2f) X(success_hold_steps, 13.0f) X(goal_switch_delay, 50.0f)        \
  X(min_goal_steps, 0.0f) X(cage_margin, 0.01f) X(cage_up_margin, 0.03f) X(cage_max_outside, 25.0f)                 \
  X(cage_max_count, 37.5f) X(cage_drop_scale, 4.0f) X(cage_decay, 0.5f) X(contact_threshold, 1.0e-3f)             \
  X(episode_steps, 2500.0f) X(corruption, 1.0f) X(noise_joint, 0.06f) X(noise_pos, 0.008f) X(noise_ori, 0.05f)      \
  X(injection_prob, 0.02f) X(pitch_lo, -0.4f) X(pitch_hi, 0.1f) X(cube_pos_noise, 0.01f) X(pert_enabled, 1.0f)      \
  X(pert_interval_lo, 0.6f) X(pert_interval_hi, 1.8f) X(pert_min_speed, 0.05f) X(pert_max_speed, 0.15f)            \
  X(pert_warmup_time, 3.0f) X(pert_warmup_frac, 0.05f) X(pert_rampup_frac, 0.8f) X(pert_time_ramp, 1.0f)            \
  X(dr_enabled, 1.0f) X(dr_friction, 1.0f) X(dr_size, 1.0f) X(dr_cube_com, 0.003f) X(dr_mass_lo, 0.4f)               \
  X(dr_mass_hi, 1.6f) X(dr_kp_lo, 0.75f) X(dr_kp_hi, 1.5f) X(dr_kd_lo, 0.5f) X(dr_kd_hi, 2.0f) X(dr_bias, 0.01f)    \
  X(cur_enabled, 1.0f) X(cur_count_threshold, 3.0f) X(cur_delta_per_loop, 0.08f) X(cur_target_steps, 2000.0f)      \
  X(cur_inc_rate, 0.1f) X(cur_dec_rate, 0.2f) X(cur_min_scale, 0.05f) X(cur_drop_gamma, 1.0f)                      \
  X(max_common_steps, 200000.0f) X(gravity, 9.81f) X(contact_margin, 0.002f) X(contact_slop, 0.0005f)               \
  X(gravity_hand, 1.0f) X(self_collision, 2.0f) X(sc_stiffness, 3000.0f) X(sc_damping, 10.0f) X(collide_debug, 0.0f)

enum ParamId {
#define X(name, value) p_##name,
  PARAMS(X)
#undef X
      NPARAM
};
const char* kParamNames[] = {
#define X(name, value) #name,
    PARAMS(X)
#undef X
};
const float kParamDefaults[] = {
#define X(name, value) value,
    PARAMS(X)
#undef X
};

// the logger's values per policy step (sums over the worlds that reset at that step, unless noted)
enum {
  L_RESETS = 0,
  L_REW = 1,                // episode reward sums (NR)
  L_MET = L_REW + NR,       // episode metric means (NM)
  L_TERM = L_MET + NM,      // fraction of all worlds whose last episode ended by each term (NT; k_cur)
  L_CMD = L_TERM + NT,      // the command's metrics (NCMD)
  L_CUR_S = L_CMD + NCMD,   // success curriculum: value, mean_goal_reach_count, success_env_frac, delta (k_cur)
  L_CUR_A = L_CUR_S + 4,    // adaptive: value, mean_episode_steps, mean_progress, reached_target_frac, early_drop_frac,
                            // delta (k_cur)
  L_N = L_CUR_A + 6
};
// the curriculum's doubles: values, then the sums of the current step's resets
enum { C_SUCC, C_ADAPT, C_N, C_SDELTA, C_GRC, C_SCOUNT, C_ADELTA, C_STEPS, C_PROG, C_REACHED, C_EARLY, C_NUM };

// --------------------------------------------------------------------------------------------- model, hulls
struct Hull {
  int nv, nf, ne, link;
  float center[3], radius;
  float v[HV][3];
  float fn[HF][4];  // outward normal, offset (n . x = offset on the face)
  unsigned char fstart[HF], fcount[HF];
  unsigned char fidx[HFI];
  unsigned char e[HE][4];  // vertices, the face of v0 -> v1, the other face
};

struct Model {
  int N, substeps, decimation, P;
  float h, physics_dt, step_dt, pad0;
  int row_q, row_qd, row_cq, row_cqd, row_tgt, row_kp, row_kd, row_tau, row_par;
  int slot_c[NH], slot_i[NH];
  int parent[NL], joint[NL];
  float lpos[NL][3], lrot[NL][9], axis[NL][3], mass[NL], com[NL][3];
  int palm, mount;
  int cage[NCAGE], tip_site[NFG], tip_link[NFG];
  int n_palm, grp_palm[16], n_distal, grp_distal[16];
  int tip_cols[NFG][2];
  int finger_col[25];
  float q0[NJ], kp0[NJ], kd0[NJ], effort[NJ], soft_lo[NJ], soft_hi[NJ], reset_lo[NJ], reset_hi[NJ];
  float mount_pos[3], mount_q[4], tag_pos[3], tag_q[4];
  float cube_init_pos[3], cube_half, cube_mass, hand_friction, fric_lo, fric_hi, size_lo, size_hi;
  unsigned seed_lo, seed_hi;
  // self-collision: the finger bodies' capsules (link, ends, radius), the pairs (a capsule; a capsule < NSC, or
  // NSC + the collider of a hull)
  int cap_link[NSC];
  float cap_p0[NSC][3], cap_p1[NSC][3], cap_r[NSC];
  int n_pairs;
  unsigned char pair_a[NSP], pair_b[NSP];
  float cap_reach[NSC];  // a capsule's bounding sphere about its segment's midpoint: half its length + its radius
};

// --------------------------------------------------------------------------------------------------- math
struct V3 {
  float x, y, z;
};
__device__ __forceinline__ V3 v3(float x, float y, float z) { return V3{x, y, z}; }
__device__ __forceinline__ V3 operator+(V3 a, V3 b) { return v3(a.x + b.x, a.y + b.y, a.z + b.z); }
__device__ __forceinline__ V3 operator-(V3 a, V3 b) { return v3(a.x - b.x, a.y - b.y, a.z - b.z); }
__device__ __forceinline__ V3 operator-(V3 a) { return v3(-a.x, -a.y, -a.z); }
__device__ __forceinline__ V3 operator*(V3 a, float s) { return v3(a.x * s, a.y * s, a.z * s); }
__device__ __forceinline__ V3 operator*(float s, V3 a) { return v3(a.x * s, a.y * s, a.z * s); }
__device__ __forceinline__ float dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ __forceinline__ V3 cross(V3 a, V3 b) {
  return v3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
__device__ __forceinline__ float norm(V3 a) { return sqrtf(dot(a, a)); }
__device__ __forceinline__ float comp(V3 a, int k) { return k == 0 ? a.x : k == 1 ? a.y : a.z; }
__device__ __forceinline__ void set_comp(V3& a, int k, float v) {
  if (k == 0) a.x = v; else if (k == 1) a.y = v; else a.z = v;
}
__device__ __forceinline__ V3 unit(int k, float s) { return v3(k == 0 ? s : 0.0f, k == 1 ? s : 0.0f, k == 2 ? s : 0.0f); }

struct M3 {
  float m[9];  // row-major
};
__device__ __forceinline__ V3 mul(const M3& R, V3 v) {
  return v3(R.m[0] * v.x + R.m[1] * v.y + R.m[2] * v.z, R.m[3] * v.x + R.m[4] * v.y + R.m[5] * v.z,
            R.m[6] * v.x + R.m[7] * v.y + R.m[8] * v.z);
}
__device__ __forceinline__ V3 mulT(const M3& R, V3 v) {
  return v3(R.m[0] * v.x + R.m[3] * v.y + R.m[6] * v.z, R.m[1] * v.x + R.m[4] * v.y + R.m[7] * v.z,
            R.m[2] * v.x + R.m[5] * v.y + R.m[8] * v.z);
}
__device__ __forceinline__ M3 mul(const M3& A, const M3& B) {
  M3 C;
#pragma unroll
  for (int i = 0; i < 3; ++i)
#pragma unroll
    for (int j = 0; j < 3; ++j)
      C.m[3 * i + j] = A.m[3 * i] * B.m[j] + A.m[3 * i + 1] * B.m[3 + j] + A.m[3 * i + 2] * B.m[6 + j];
  return C;
}
__device__ __forceinline__ M3 mulTA(const M3& A, const M3& B) {  // A^T B
  M3 C;
#pragma unroll
  for (int i = 0; i < 3; ++i)
#pragma unroll
    for (int j = 0; j < 3; ++j) C.m[3 * i + j] = A.m[i] * B.m[j] + A.m[3 + i] * B.m[3 + j] + A.m[6 + i] * B.m[6 + j];
  return C;
}
__device__ __forceinline__ M3 axis_angle(V3 a, float th) {  // rotation about the unit axis a
  const float s = sinf(th), c = cosf(th), t = 1.0f - c;
  M3 R;
  R.m[0] = c + t * a.x * a.x; R.m[1] = t * a.x * a.y - s * a.z; R.m[2] = t * a.x * a.z + s * a.y;
  R.m[3] = t * a.x * a.y + s * a.z; R.m[4] = c + t * a.y * a.y; R.m[5] = t * a.y * a.z - s * a.x;
  R.m[6] = t * a.x * a.z - s * a.y; R.m[7] = t * a.y * a.z + s * a.x; R.m[8] = c + t * a.z * a.z;
  return R;
}

struct Q4 {
  float x, y, z, w;
};
__device__ __forceinline__ Q4 qmul(Q4 a, Q4 b) {
  return Q4{a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y, a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
            a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w, a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z};
}
__device__ __forceinline__ Q4 qconj(Q4 q) { return Q4{-q.x, -q.y, -q.z, q.w}; }
__device__ __forceinline__ Q4 qnorm(Q4 q) {
  const float n = rsqrtf(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
  return Q4{q.x * n, q.y * n, q.z * n, q.w * n};
}
__device__ __forceinline__ V3 qrot(Q4 q, V3 v) {
  const V3 u = v3(q.x, q.y, q.z);
  const V3 t = 2.0f * cross(u, v);
  return v + q.w * t + cross(u, t);
}
__device__ __forceinline__ V3 qrotinv(Q4 q, V3 v) { return qrot(qconj(q), v); }
__device__ __forceinline__ M3 qmat(Q4 q) {
  M3 R;
  const float x = q.x, y = q.y, z = q.z, w = q.w;
  R.m[0] = 1 - 2 * (y * y + z * z); R.m[1] = 2 * (x * y - z * w); R.m[2] = 2 * (x * z + y * w);
  R.m[3] = 2 * (x * y + z * w); R.m[4] = 1 - 2 * (x * x + z * z); R.m[5] = 2 * (y * z - x * w);
  R.m[6] = 2 * (x * z - y * w); R.m[7] = 2 * (y * z + x * w); R.m[8] = 1 - 2 * (x * x + y * y);
  return R;
}
__device__ __forceinline__ Q4 mat_quat(const M3& R) {
  const float t = R.m[0] + R.m[4] + R.m[8];
  Q4 q;
  if (t > 0.0f) {
    const float s = 0.5f * rsqrtf(t + 1.0f);
    q = Q4{(R.m[7] - R.m[5]) * s, (R.m[2] - R.m[6]) * s, (R.m[3] - R.m[1]) * s, 0.25f / s};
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
// Isaac Lab's quat_error_magnitude: the angle of q1 q2^-1, in [0, pi]
__device__ __forceinline__ float quat_err(Q4 a, Q4 b) {
  const Q4 d = qmul(a, qconj(b));
  return 2.0f * atan2f(sqrtf(d.x * d.x + d.y * d.y + d.z * d.z), fabsf(d.w));
}

// ------------------------------------------------------------------------------------- random numbers (Philox)
__device__ __forceinline__ uint4 philox(uint4 c, uint2 k) {
#pragma unroll
  for (int r = 0; r < 10; ++r) {
    const unsigned hi0 = __umulhi(0xD2511F53u, c.x), lo0 = 0xD2511F53u * c.x;
    const unsigned hi1 = __umulhi(0xCD9E8D57u, c.z), lo1 = 0xCD9E8D57u * c.z;
    c = make_uint4(hi1 ^ c.y ^ k.x, lo1, hi0 ^ c.w ^ k.y, lo0);
    k.x += 0x9E3779B9u;
    k.y += 0xBB67AE85u;
  }
  return c;
}
struct Rng {
  uint4 ctr, buf;
  uint2 key;
  int n;
  __device__ Rng(const Model* M, unsigned world, unsigned long long step, unsigned tag) {
    ctr = make_uint4(world, unsigned(step), unsigned(step >> 32) ^ (tag << 20), 0u);
    key = make_uint2(M->seed_lo, M->seed_hi);
    n = 0;
  }
  __device__ unsigned next() {
    if (n == 0) {
      buf = philox(ctr, key);
      ctr.w += 1u;
      n = 4;
    }
    --n;
    return n == 3 ? buf.x : n == 2 ? buf.y : n == 1 ? buf.z : buf.w;
  }
  __device__ float uniform() { return float(next() >> 8) * (1.0f / 16777216.0f); }  // [0, 1)
  __device__ float uniform(float lo, float hi) { return lo + (hi - lo) * uniform(); }
  __device__ float normal() {
    const float u1 = (float(next() >> 8) + 1.0f) * (1.0f / 16777216.0f), u2 = uniform();
    return sqrtf(-2.0f * logf(u1)) * cospif(2.0f * u2);
  }
  // Shoemake: uniform on SO(3)
  __device__ Q4 rotation() {
    const float u1 = uniform(), u2 = uniform(), u3 = uniform();
    const float a = sqrtf(1.0f - u1), b = sqrtf(u1);
    return Q4{a * cospif(2.0f * u2), b * sinpif(2.0f * u3), b * cospif(2.0f * u3), a * sinpif(2.0f * u2)};
  }
};
enum { R_STARTUP = 1, R_RESET, R_CMD, R_PERT, R_OBS, R_INIT };

// ------------------------------------------------------------------------------------------- buffers
struct Buf {
  int N, T, AR, OR;
  float *state, *control, *contacts, *impulses, *params;  // tds_bake's arrays, (dim, N)
  float *obs, *reward;
  uint8_t *done, *time_out;
  const float* actions;
  // per world: the tilt and domain randomization
  float *tilt, *grav, *kp, *kd, *bias, *fric, *chalf, *ccom, *mass_ratio, *size_ratio, *fric_ratio, *kp_ratio,
      *kd_ratio;
  // actions
  float *act, *prev_act, *proc, *c1, *c2, *tau, *qd_before, *jerk_prev;
  int *hf_age, *ep_len, *last_term;
  // command
  float *goal, *ori_err;
  int *hold, *gtimer, *greach, *inwin, *wtimer, *rwtimer, *rhold, *rhold_snap, *within;
  // cage, disturbance, history, episode sums
  float *cage, *pert_dir, *pert_vel, *pert_left, *hist, *rew_sum, *met_sum, *met_cnt, *ep_ret, *ep_steps, *force;
  int* pushes;
  int* sc_mask;  // the finger bodies in self-contact at the last sub-step (bits)
  // global
  float* log;      // K iterations x T steps x L_N
  float* istats;   // K iterations x ISN
  unsigned* iter;  // the iterations begun
  const float* ppo_stats;
  int K;
  float* ring;
  int* ring_head;
  int* term_count;
  double* cur;
  unsigned long long* counter;
};
__device__ __forceinline__ float S(const Buf& B, int row, int i) { return B.state[size_t(row) * B.N + i]; }
__device__ __forceinline__ void Sset(const Buf& B, int row, int i, float v) { B.state[size_t(row) * B.N + i] = v; }

// the history frame's features
enum {
  F_JA_N = 0, F_JA = 20, F_QERR = 40, F_POS_N = 60, F_POS = 63, F_ORI_N = 66, F_ORI = 72, F_ACT = 78, F_QREL = 98,
  F_QD = 118, F_TIP = 138, NFEAT = 153
};

// ------------------------------------------------------------------------------------------ kinematics
struct Pose {
  V3 p;
  M3 R;
};
__device__ __forceinline__ M3 lrot(const Model* M, int l) {
  M3 R;
#pragma unroll
  for (int k = 0; k < 9; ++k) R.m[k] = M->lrot[l][k];
  return R;
}
__device__ __forceinline__ V3 vload(const float* a) { return v3(a[0], a[1], a[2]); }
__device__ __forceinline__ Pose base_pose(const Model* M) {
  Pose b;
  b.p = vload(M->mount_pos);
  b.R = qmat(Q4{M->mount_q[0], M->mount_q[1], M->mount_q[2], M->mount_q[3]});
  return b;
}
// a link's pose in the hand frame, walking up its chain (q: the 20 joint positions)
__device__ Pose link_pose(const Model* M, int link, const float* q) {
  int chain[8], n = 0;
  for (int l = link; l > 0 && n < 8; l = M->parent[l]) chain[n++] = l;
  Pose P = base_pose(M);
  for (int k = n - 1; k >= 0; --k) {
    const int l = chain[k];
    M3 L = lrot(M, l);
    if (M->joint[l] >= 0) L = mul(L, axis_angle(vload(M->axis[l]), q[M->joint[l]]));
    P.p = P.p + mul(P.R, vload(M->lpos[l]));
    P.R = mul(P.R, L);
  }
  return P;
}
// every link's pose (parents come before their children)
__device__ void fk_all(const Model* M, const float* q, V3* P, M3* R) {
  const Pose b = base_pose(M);
  P[0] = b.p;
  R[0] = b.R;
  for (int l = 1; l < NL; ++l) {
    const int p = M->parent[l];
    M3 L = lrot(M, l);
    if (M->joint[l] >= 0) L = mul(L, axis_angle(vload(M->axis[l]), q[M->joint[l]]));
    P[l] = P[p] + mul(R[p], vload(M->lpos[l]));
    R[l] = mul(R[p], L);
  }
}
// the world velocity of a point fixed to link l (a fixed-base tree: the joints' contributions)
__device__ V3 point_velocity(const Model* M, int l, V3 x, const V3* P, const M3* R, const float* qd) {
  V3 v = v3(0, 0, 0);
  for (int k = l; k > 0; k = M->parent[k]) {
    const int j = M->joint[k];
    if (j < 0) continue;
    const V3 a = mul(R[k], vload(M->axis[k]));
    v = v + qd[j] * cross(a, x - P[k]);
  }
  return v;
}

// the cube: its body frame is at its centre of mass (tds_bake's inertia_input), the box centred at -com there
struct Cube {
  V3 c;     // the box's centre (the root link), hand frame
  Q4 q;
  M3 R;
  V3 com;   // the centre of mass
  V3 w, v;  // angular velocity, the centre of mass's velocity
};
__device__ __forceinline__ Cube cube_state(const Model* M, const Buf& B, int i) {
  Cube c;
  c.q = qnorm(Q4{S(B, M->row_cq, i), S(B, M->row_cq + 1, i), S(B, M->row_cq + 2, i), S(B, M->row_cq + 3, i)});
  c.com = v3(S(B, M->row_cq + 4, i), S(B, M->row_cq + 5, i), S(B, M->row_cq + 6, i));
  c.R = qmat(c.q);
  const V3 off = v3(B.ccom[i], B.ccom[B.N + i], B.ccom[2 * B.N + i]);
  c.c = c.com - mul(c.R, off);
  c.w = v3(S(B, M->row_cqd, i), S(B, M->row_cqd + 1, i), S(B, M->row_cqd + 2, i));
  c.v = v3(S(B, M->row_cqd + 3, i), S(B, M->row_cqd + 4, i), S(B, M->row_cqd + 5, i));
  return c;
}

// --------------------------------------------------------------------------- collision: a hull against the cube
constexpr int CLIPN = 32;

// Sutherland-Hodgman: keep the part of poly (n points) with dot(m, p) <= d
__device__ int clip_plane(const V3* in, int n, V3 m, float d, V3* out) {
  int k = 0;
  if (n == 0) return 0;
  V3 a = in[n - 1];
  float da = dot(m, a) - d;
  for (int i = 0; i < n; ++i) {
    const V3 b = in[i];
    const float db = dot(m, b) - d;
    if (da <= 0.0f) {
      if (k < CLIPN) out[k++] = a;
      if (db > 0.0f && k < CLIPN) out[k++] = a + (b - a) * (da / (da - db));
    } else if (db <= 0.0f && k < CLIPN) {
      out[k++] = a + (b - a) * (da / (da - db));
    }
    a = b;
    da = db;
  }
  return k;
}

__device__ void closest_segments(V3 p1, V3 q1, V3 p2, V3 q2, V3& c1, V3& c2) {
  const V3 d1 = q1 - p1, d2 = q2 - p2, r = p1 - p2;
  const float a = dot(d1, d1), e = dot(d2, d2), f = dot(d2, r);
  float s = 0.0f, t = 0.0f;
  if (a <= 1e-12f && e <= 1e-12f) {
  } else if (a <= 1e-12f) {
    t = fminf(fmaxf(f / e, 0.0f), 1.0f);
  } else {
    const float c = dot(d1, r);
    if (e <= 1e-12f) {
      s = fminf(fmaxf(-c / a, 0.0f), 1.0f);
    } else {
      const float b = dot(d1, d2), den = a * e - b * b;
      s = den > 1e-12f ? fminf(fmaxf((b * f - c * e) / den, 0.0f), 1.0f) : 0.0f;
      t = (b * s + f) / e;
      if (t < 0.0f) { t = 0.0f; s = fminf(fmaxf(-c / a, 0.0f), 1.0f); }
      else if (t > 1.0f) { t = 1.0f; s = fminf(fmaxf((b - c) / a, 0.0f), 1.0f); }
    }
  }
  c1 = p1 + d1 * s;
  c2 = p2 + d2 * t;
}

// The contact manifold of a hull and the box, in the hull's (the link's) frame: the box's centre c, axes u[3] (unit,
// link frame) and half extent a. Up to SP points (link frame) with their separations and the normal (link frame) from
// the box toward the hull. Returns the number of points (0: apart by more than margin). The hull's data is read where
// H points (shared memory when a block's threads share a collider).
__device__ int hull_box(const Hull* H, V3 c, const V3* u, float a, float margin, float slop, V3* pts, float* seps,
                        V3& normal) {
  const int nv = H->nv, nf = H->nf, ne = H->ne;
  const V3 hc = vload(H->center);
  // the box's faces: the hull's extent along each box axis
  float best_box = -1e30f;
  int box_axis = 0;
  float box_sign = 1.0f;
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    float lo = 1e30f, hi = -1e30f;
    const float ck = dot(c, u[k]);
    for (int i = 0; i < nv; ++i) {
      const float x = dot(vload(H->v[i]), u[k]) - ck;
      lo = fminf(lo, x);
      hi = fmaxf(hi, x);
    }
    const float sp = lo - a, sn = -a - hi;  // (the +k face, the -k face)
    const float s = fmaxf(sp, sn);
    if (s > margin) return 0;
    if (s > best_box) { best_box = s; box_axis = k; box_sign = sp >= sn ? 1.0f : -1.0f; }
  }
  // the hull's faces: the box's support against each
  float best_hull = -1e30f;
  int hull_face = 0;
  for (int f = 0; f < nf; ++f) {
    const V3 n = vload(H->fn[f]);
    const float s = dot(c, n) - a * (fabsf(dot(n, u[0])) + fabsf(dot(n, u[1])) + fabsf(dot(n, u[2]))) - H->fn[f][3];
    if (s > margin) return 0;
    if (s > best_hull) { best_hull = s; hull_face = f; }
  }
  // edge pairs that build a face of the Minkowski difference (Gregorius): a hull edge (faces A, B) and a box edge along
  // u_k with faces s_j u_j, s_l u_l (negated for the difference): the test reduces to A_k B_k < 0,
  // s_l = sign(bxa_j B_k), s_j = -s_l sign(bxa_j bxa_l) - one box edge at most per hull edge and axis
  float best_edge = -1e30f;
  int edge = -1, edge_k = 0;
  float edge_sj = 0.0f, edge_sl = 0.0f;
  V3 edge_axis = v3(0, 0, 0);
  for (int e = 0; e < ne; ++e) {
    const V3 A = vload(H->fn[H->e[e][2]]), Bn = vload(H->fn[H->e[e][3]]);
    const V3 bxa = cross(Bn, A);
    const V3 P1 = vload(H->v[H->e[e][0]]), EA = vload(H->v[H->e[e][1]]) - P1;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const int j = (k + 1) % 3, l = (k + 2) % 3;
      const float Ak = dot(A, u[k]), Bk = dot(Bn, u[k]), bj = dot(bxa, u[j]), bl = dot(bxa, u[l]);
      if (!(Ak * Bk < 0.0f) || bj == 0.0f || bl == 0.0f) continue;
      const float sl = bj * Bk > 0.0f ? 1.0f : -1.0f;
      const float sj = bj * bl > 0.0f ? -sl : sl;
      V3 ax = cross(EA, u[k]);
      const float len = norm(ax);
      if (len < 0.005f * norm(EA)) continue;  // (near parallel: no reliable axis, Gregorius' tolerance)
      ax = ax * (1.0f / len);
      if (dot(ax, P1 - hc) < 0.0f) ax = -ax;  // (from the hull outward)
      const V3 Q1 = c + u[j] * (sj * a) + u[l] * (sl * a);
      const float s = dot(ax, Q1 - P1);
      if (s > margin) return 0;
      if (s > best_edge) { best_edge = s; edge = e; edge_k = k; edge_sj = sj; edge_sl = sl; edge_axis = ax; }
    }
  }
  const float tol = 0.5f * slop;
  const float face_best = fmaxf(best_box, best_hull);
  if (edge >= 0 && best_edge > 0.9f * face_best + tol) {
    // an edge contact: the closest points of the two edges
    const V3 P1 = vload(H->v[H->e[edge][0]]), P2 = vload(H->v[H->e[edge][1]]);
    const V3 Qm = c + u[(edge_k + 1) % 3] * (edge_sj * a) + u[(edge_k + 2) % 3] * (edge_sl * a);
    V3 c1, c2;
    closest_segments(P1, P2, Qm - u[edge_k] * a, Qm + u[edge_k] * a, c1, c2);
    normal = -edge_axis;  // (box toward hull)
    pts[0] = (c1 + c2) * 0.5f;
    seps[0] = best_edge;
    return 1;
  }
  int n = 0;
  V3 buf0[CLIPN], buf1[CLIPN], mid[CLIPN];
  float sp[CLIPN];
  V3* in = buf0;
  V3* out = buf1;
  int k2 = 0;
  if (best_hull > 0.98f * best_box + tol) {
    // the hull's face is the reference: clip the box's most anti-parallel face against its sides
    const V3 nr = vload(H->fn[hull_face]);
    const float off = H->fn[hull_face][3];
    float d[3];
    int k = 0;
#pragma unroll
    for (int m = 0; m < 3; ++m) d[m] = dot(nr, u[m]);
    if (fabsf(d[1]) > fabsf(d[k])) k = 1;
    if (fabsf(d[2]) > fabsf(d[k])) k = 2;
    const int j = (k + 1) % 3, l = (k + 2) % 3;
    const V3 fc = c + u[k] * (d[k] > 0.0f ? -a : a);  // (the incident face's centre)
    const float cj[4] = {-1, 1, 1, -1}, cl[4] = {-1, -1, 1, 1};
    for (int m = 0; m < 4; ++m) in[m] = fc + u[j] * (cj[m] * a) + u[l] * (cl[m] * a);
    n = 4;
    const int fs = H->fstart[hull_face], fcn = H->fcount[hull_face];
    for (int m = 0; m < fcn && n > 0; ++m) {
      const V3 va = vload(H->v[H->fidx[fs + m]]), vc = vload(H->v[H->fidx[fs + (m + 1) % fcn]]);
      const V3 side = cross(vc - va, nr);
      n = clip_plane(in, n, side, dot(side, va), out);
      V3* tmp = in; in = out; out = tmp;
    }
    normal = -nr;
    for (int m = 0; m < n && k2 < CLIPN - 1; ++m) {
      const float sep = dot(nr, in[m]) - off;
      if (sep <= margin) { mid[k2] = in[m] - nr * (0.5f * sep); sp[k2] = sep; ++k2; }
    }
    // the box's deepest corner along the axis (the SAT depth: clipping against a small reference face can miss it)
    const V3 corner = c - u[0] * copysignf(a, d[0]) - u[1] * copysignf(a, d[1]) - u[2] * copysignf(a, d[2]);
    const float sep = dot(nr, corner) - off;
    if (sep <= margin) { mid[k2] = corner - nr * (0.5f * sep); sp[k2] = sep; ++k2; }
  } else {
    // the box's face is the reference: clip the hull's most anti-parallel face against its four sides
    const V3 nr = u[box_axis] * box_sign;
    int inc = 0;
    float least = 1e30f;
    for (int f = 0; f < nf; ++f) {
      const float dd = dot(vload(H->fn[f]), nr);
      if (dd < least) { least = dd; inc = f; }
    }
    const int fs = H->fstart[inc], fcn = H->fcount[inc];
    for (int m = 0; m < fcn && m < CLIPN; ++m) in[n++] = vload(H->v[H->fidx[fs + m]]);
    const int j = (box_axis + 1) % 3, l = (box_axis + 2) % 3;
    const V3 sides[4] = {u[j], -u[j], u[l], -u[l]};
    for (int m = 0; m < 4 && n > 0; ++m) {
      n = clip_plane(in, n, sides[m], dot(sides[m], c) + a, out);
      V3* tmp = in; in = out; out = tmp;
    }
    normal = nr;
    const float cn = dot(nr, c);
    for (int m = 0; m < n && k2 < CLIPN - 1; ++m) {
      const float sep = dot(nr, in[m]) - cn - a;
      if (sep <= margin) { mid[k2] = in[m] - nr * (0.5f * sep); sp[k2] = sep; ++k2; }
    }
    // the hull's deepest vertex along the axis (the SAT depth: its incident face can lie beyond the box face's sides)
    int dv = 0;
    float lo = 1e30f;
    for (int m = 0; m < nv; ++m) {
      const float x = dot(nr, vload(H->v[m]));
      if (x < lo) { lo = x; dv = m; }
    }
    const float sep = lo - cn - a;
    if (sep <= margin) { mid[k2] = vload(H->v[dv]) - nr * (0.5f * sep); sp[k2] = sep; ++k2; }
  }
  n = k2;
  if (n == 0) return 0;
  V3* buf = mid;
  // reduce to SP points: the deepest, the farthest from it, the largest triangle, the largest quadrilateral
  int pick[SP];
  int np = 0;
  if (n <= SP) {
    for (int m = 0; m < n; ++m) pick[np++] = m;
  } else {
    int i0 = 0;
    for (int m = 1; m < n; ++m) if (sp[m] < sp[i0]) i0 = m;
    int i1 = -1;
    float best = -1.0f;
    for (int m = 0; m < n; ++m) {
      const V3 d = buf[m] - buf[i0];
      const float q = dot(d, d);
      if (m != i0 && q > best) { best = q; i1 = m; }
    }
    int i2 = -1;
    best = -1.0f;
    for (int m = 0; m < n; ++m) {
      if (m == i0 || m == i1) continue;
      const float q = fabsf(dot(cross(buf[i1] - buf[i0], buf[m] - buf[i0]), normal));
      if (q > best) { best = q; i2 = m; }
    }
    // the fourth: the point that adds the most area on the far side of the triangle's edges
    int i3 = -1;
    best = -1.0f;
    for (int m = 0; m < n; ++m) {
      if (m == i0 || m == i1 || m == i2) continue;
      const int ids[3] = {i0, i1, i2};
      float q = 0.0f;
      for (int e = 0; e < 3; ++e) {
        const V3 ea = buf[ids[e]], eb = buf[ids[(e + 1) % 3]];
        q = fmaxf(q, -dot(cross(eb - ea, buf[m] - ea), normal) *
                         (dot(cross(buf[i1] - buf[i0], buf[i2] - buf[i0]), normal) >= 0.0f ? 1.0f : -1.0f));
      }
      if (q > best) { best = q; i3 = m; }
    }
    pick[np++] = i0;
    if (i1 >= 0) pick[np++] = i1;
    if (i2 >= 0) pick[np++] = i2;
    if (i3 >= 0) pick[np++] = i3;
  }
  for (int m = 0; m < np; ++m) {
    pts[m] = buf[pick[m]];
    seps[m] = sp[pick[m]];
  }
  return np;
}

// --------------------------------------------------------------------------------------------- kernels
__global__ void __launch_bounds__(64) k_collide(const Model* __restrict__ M, const Hull* __restrict__ hulls,
                                                const float* __restrict__ P_, Buf B) {
  const int N = B.N, idx = blockIdx.x * blockDim.x + threadIdx.x;
  // the hull in shared memory when the block's threads share a collider (N a multiple of the block size)
  __shared__ Hull sh;
  const int c0 = min(int(blockIdx.x * blockDim.x) / N, NH - 1);
  const bool shared = N % blockDim.x == 0;
  if (shared) {
    const int* src = reinterpret_cast<const int*>(hulls + c0);
    int* dst = reinterpret_cast<int*>(&sh);
    for (int k = threadIdx.x; k < int(sizeof(Hull) / 4); k += blockDim.x) dst[k] = src[k];
    __syncthreads();
  }
  if (idx >= NH * N) return;
  const int c = idx / N, i = idx - c * N;
  const Hull* H = shared ? &sh : hulls + c;
  float q[NJ];
#pragma unroll
  for (int j = 0; j < NJ; ++j) q[j] = S(B, M->row_q + j, i);
  const Pose L = link_pose(M, H->link, q);
  const Cube cb = cube_state(M, B, i);
  const float a = B.chalf[i], margin = P_[p_contact_margin];
  // the box in the link's frame
  const V3 bc = mulT(L.R, cb.c - L.p);
  V3 u[3];
#pragma unroll
  for (int k = 0; k < 3; ++k) u[k] = mulT(L.R, v3(cb.R.m[k], cb.R.m[3 + k], cb.R.m[6 + k]));
  const V3 hcen = vload(H->center);
  const float r = H->radius;
  float* con = B.contacts + size_t(M->slot_c[c]) * N + i;
  float* imp = B.impulses + size_t(M->slot_i[c]) * N + i;
  const int P = M->P;
  const float fr = B.fric[size_t(c) * N + i];
  // the previous world step's points (for the warm start)
  V3 old_a[SP];
  bool old_use[SP];
  float old_lam[SP];
  const V3 old_n = v3(con[0], con[size_t(N)], con[2 * size_t(N)]);
  for (int k = 0; k < P; ++k) {
    const float* pk = con + size_t(4 + 8 * k) * N;
    old_a[k] = v3(pk[0], pk[size_t(N)], pk[2 * size_t(N)]);
    old_use[k] = pk[7 * size_t(N)] > 0.5f;
    old_lam[k] = imp[size_t(k) * N];
  }
  V3 pts[SP];
  float seps[SP];
  V3 nrm = v3(0, 0, 1);
  int np = 0;
  // cull: the hull's bounding sphere against the box
  const V3 d = hcen - bc;
  const float dx = fmaxf(fabsf(dot(d, u[0])) - a, 0.0f), dy = fmaxf(fabsf(dot(d, u[1])) - a, 0.0f),
              dz = fmaxf(fabsf(dot(d, u[2])) - a, 0.0f);
  if (P_[p_collide_debug] != 1.0f && dx * dx + dy * dy + dz * dz <= (r + margin) * (r + margin))
    np = hull_box(H, bc, u, a, margin, P_[p_contact_slop], pts, seps, nrm);
  // the slot: the normal (hand frame, from the cube toward the link), the friction, then per point the anchors
  const V3 nw = mul(L.R, nrm);
  con[0] = nw.x;
  con[size_t(N)] = nw.y;
  con[2 * size_t(N)] = nw.z;
  con[3 * size_t(N)] = fr;
  const V3 off = v3(B.ccom[i], B.ccom[N + i], B.ccom[2 * N + i]);
  bool taken[SP] = {false, false, false, false};
  for (int k = 0; k < P; ++k) {
    float* pk = con + size_t(4 + 8 * k) * N;
    if (k < np) {
      const V3 la = pts[k];
      const V3 rel = la - bc;
      const V3 lb = v3(dot(rel, u[0]), dot(rel, u[1]), dot(rel, u[2])) - off;
      pk[0] = la.x; pk[size_t(N)] = la.y; pk[2 * size_t(N)] = la.z;
      pk[3 * size_t(N)] = lb.x; pk[4 * size_t(N)] = lb.y; pk[5 * size_t(N)] = lb.z;
      pk[6 * size_t(N)] = seps[k];
      pk[7 * size_t(N)] = 1.0f;
      // the warm start: the impulse of the nearest previous point within 2 mm (on the link)
      int best = -1;
      float bd = 4e-6f;
      for (int m = 0; m < P; ++m) {
        if (!old_use[m] || taken[m]) continue;
        const V3 dd = old_a[m] - la;
        const float q2 = dot(dd, dd);
        if (q2 < bd) { bd = q2; best = m; }
      }
      if (best >= 0) taken[best] = true;
      imp[size_t(k) * N] = best >= 0 ? old_lam[best] : 0.0f;
    } else {
      pk[6 * size_t(N)] = 1.0f;
      pk[7 * size_t(N)] = 0.0f;
      imp[size_t(k) * N] = 0.0f;
    }
  }
  if (np == 0 || dot(nw, old_n) < 0.95f) {
    for (int k = P; k < P + 3; ++k) imp[size_t(k) * N] = 0.0f;  // (the friction and twist impulses)
  }
}

// before a sub-step: gravity (the cube's velocity; the hand's feedforward torques); at a world step's first sub-step,
// the actuators' torques and the joint velocities before the step
__global__ void k_substep(const Model* __restrict__ M, const Hull* __restrict__ hulls_sc, const float* __restrict__ P_,
                          Buf B, int first) {
  const int N = B.N, i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  const V3 g = v3(B.grav[i], B.grav[N + i], B.grav[2 * N + i]);
  const float h = M->h;
  for (int k = 0; k < 3; ++k)
    Sset(B, M->row_cqd + 3 + k, i, S(B, M->row_cqd + 3 + k, i) + comp(g, k) * h);
  float q[NJ], tau[NJ];
#pragma unroll
  for (int j = 0; j < NJ; ++j) {
    q[j] = S(B, M->row_q + j, i);
    tau[j] = 0.0f;
  }
  if (first) {
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
      const float qd = S(B, M->row_qd + j, i);
      const float target = B.control[size_t(M->row_tgt + j) * N + i];
      const float t = B.kp[size_t(j) * N + i] * (target - q[j]) - B.kd[size_t(j) * N + i] * qd;
      B.tau[size_t(j) * N + i] = fminf(fmaxf(t, -M->effort[j]), M->effort[j]);
      B.qd_before[size_t(j) * N + i] = qd;
    }
  }
  const int sc = int(P_[p_self_collision]);
  if (P_[p_gravity_hand] != 0.0f || sc > 0) {
    V3 Pl[NL];
    M3 Rl[NL];
    fk_all(M, q, Pl, Rl);
    if (P_[p_gravity_hand] != 0.0f) {
      for (int l = 1; l < NL; ++l) {
        if (M->mass[l] <= 0.0f) continue;
        const V3 c = Pl[l] + mul(Rl[l], vload(M->com[l]));
        const V3 F = g * M->mass[l];
        for (int k = l; k > 0; k = M->parent[k]) {
          const int j = M->joint[k];
          if (j < 0) continue;
          tau[j] += dot(mul(Rl[k], vload(M->axis[k])), cross(c - Pl[k], F));
        }
      }
    }
    if (sc > 0) {
      // self-collision: penalty forces f = max(0, k depth - c v_n) at the pairs' deepest points, as joint torques
      float qd[NJ];
#pragma unroll
      for (int j = 0; j < NJ; ++j) qd[j] = S(B, M->row_qd + j, i);
      V3 c0[NSC], c1[NSC], cm[NSC];
      for (int k = 0; k < NSC; ++k) {
        const int l = M->cap_link[k];
        c0[k] = Pl[l] + mul(Rl[l], vload(M->cap_p0[k]));
        c1[k] = Pl[l] + mul(Rl[l], vload(M->cap_p1[k]));
        cm[k] = (c0[k] + c1[k]) * 0.5f;
      }
      // (the bounding spheres' tests: a 0.1 mm allowance, so they only skip pairs the exact tests would)
      constexpr float SLACK = 1e-4f;
      const float ks = P_[p_sc_stiffness], cs = P_[p_sc_damping], thr = P_[p_contact_threshold];
      int mask = 0;
      for (int p = 0; p < M->n_pairs; ++p) {
        const int a = M->pair_a[p], b = M->pair_b[p];
        const float ra = M->cap_r[a];
        V3 n, x;
        float depth;
        int lb;
        if (b < NSC) {
          const float rb = M->cap_r[b];
          // (a bounding check: the capsules' spheres)
          const float reach = M->cap_reach[a] + M->cap_reach[b] + SLACK;
          const V3 dm = cm[a] - cm[b];
          if (dot(dm, dm) > reach * reach) continue;
          V3 pa, pb;
          closest_segments(c0[a], c1[a], c0[b], c1[b], pa, pb);
          const V3 d = pa - pb;
          const float dist = norm(d);
          depth = ra + rb - dist;
          if (depth <= 0.0f) continue;
          n = dist > 1e-9f ? d * (1.0f / dist) : v3(0.0f, 0.0f, 1.0f);
          x = (pa - n * ra + pb + n * rb) * 0.5f;
          lb = M->cap_link[b];
        } else {
          // a hull of the fixed base (the palm, the mount): the capsule's axis samples against its planes
          const Hull* H = hulls_sc + (b - NSC);
          lb = H->link;
          const M3& RB = Rl[lb];
          const V3 PB = Pl[lb];
          {  // (a bounding check: the capsule's sphere and the hull's; else no sample is near the hull)
            const V3 dh = cm[a] - (PB + mul(RB, vload(H->center)));
            const float reach = M->cap_reach[a] + H->radius + SLACK;
            if (dot(dh, dh) > reach * reach) continue;
          }
          depth = 0.0f;
          for (int sidx = 0; sidx < 5; ++sidx) {
            const V3 xw = c0[a] + (c1[a] - c0[a]) * (0.25f * sidx);
            const V3 xl = mulT(RB, xw - PB);
            const V3 dh = xl - vload(H->center);
            if (dot(dh, dh) > (H->radius + ra) * (H->radius + ra)) continue;
            float best = -1e30f;
            int bf = 0;
            for (int f = 0; f < H->nf; ++f) {
              const float dd = dot(vload(H->fn[f]), xl) - H->fn[f][3];
              if (dd > best) { best = dd; bf = f; }
            }
            const float dep = ra - best;
            if (dep > depth) {
              depth = dep;
              n = mul(RB, vload(H->fn[bf]));
              x = xw - n * (ra - 0.5f * dep);
            }
          }
          if (depth <= 0.0f) continue;
        }
        const int la = M->cap_link[a];
        const V3 vr = point_velocity(M, la, x, Pl, Rl, qd) - point_velocity(M, lb, x, Pl, Rl, qd);
        const float f = fmaxf(ks * depth - cs * dot(vr, n), 0.0f);
        if (f > thr) {
          mask |= 1 << a;
          if (b < NSC) mask |= 1 << b;
        }
        if (sc < 2) continue;
        const V3 F = n * f;
        for (int k = la; k > 0; k = M->parent[k]) {
          const int j = M->joint[k];
          if (j >= 0) tau[j] += dot(mul(Rl[k], vload(M->axis[k])), cross(x - Pl[k], F));
        }
        for (int k = lb; k > 0; k = M->parent[k]) {
          const int j = M->joint[k];
          if (j >= 0) tau[j] -= dot(mul(Rl[k], vload(M->axis[k])), cross(x - Pl[k], F));
        }
      }
      B.sc_mask[i] = mask;
    }
  }
#pragma unroll
  for (int j = 0; j < NJ; ++j) B.control[size_t(M->row_tau + j) * N + i] = tau[j];
}

__global__ void k_pre(const Model* __restrict__ M, const float* __restrict__ P_, Buf B) {
  const int N = B.N, i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  const bool warm = B.ep_len[i] < int(P_[p_warmup_steps]);
  const float alpha = P_[p_ema_alpha], scale = P_[p_action_scale];
#pragma unroll 4
  for (int j = 0; j < NJ; ++j) {
    const size_t k = size_t(j) * N + i;
    const float a = B.actions[size_t(i) * B.AR + j];
    B.prev_act[k] = B.act[k];
    B.act[k] = a;
    const float raw = fminf(fmaxf(M->q0[j] + fminf(fmaxf(a, -1.0f), 1.0f) * scale, M->soft_lo[j]), M->soft_hi[j]);
    const float sm = alpha * raw + (1.0f - alpha) * B.proc[k];
    const float pr = warm ? M->q0[j] : sm;
    B.proc[k] = pr;
    B.control[size_t(M->row_tgt + j) * N + i] = pr - B.bias[k];
  }
}

__device__ __forceinline__ float norm_joint(const Model* M, int j, float x) {
  const float c = 0.5f * (M->soft_lo[j] + M->soft_hi[j]), hr = 0.5f * (M->soft_hi[j] - M->soft_lo[j]);
  return fminf(fmaxf((x - c) / (hr + 1e-6f), -1.0f), 1.0f);
}

// warp-aggregated atomic add of a value of each lane
__device__ __forceinline__ void warp_add(float* dst, float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  if ((threadIdx.x & 31) == 0 && v != 0.0f) atomicAdd(dst, v);
}
__device__ __forceinline__ void warp_add(double* dst, double v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  if ((threadIdx.x & 31) == 0 && v != 0.0) atomicAdd(dst, v);
}

__device__ __forceinline__ float slot_force(const Model* M, const Buf& B, int c, int i) {
  float s = 0.0f;
  for (int k = 0; k < M->P; ++k) s += B.impulses[size_t(M->slot_i[c] + k) * B.N + i];
  return s / M->h;
}

// the tag's pose in the hand frame (the mount is the fixed base)
__device__ __forceinline__ void tag_pose(const Model* M, V3& p, Q4& q) {
  const Q4 mq = Q4{M->mount_q[0], M->mount_q[1], M->mount_q[2], M->mount_q[3]};
  p = vload(M->mount_pos) + qrot(mq, vload(M->tag_pos));
  q = qmul(mq, Q4{M->tag_q[0], M->tag_q[1], M->tag_q[2], M->tag_q[3]});
}

__global__ void k_post1(const Model* __restrict__ M, const float* __restrict__ P_, Buf B, int t) {
  const int N = B.N, i = blockIdx.x * blockDim.x + threadIdx.x;
  const bool live = i < N;
  const int ii = live ? i : 0;
  const float dt = M->step_dt;
  float q[NJ], qd[NJ];
  bool bad = false;
#pragma unroll
  for (int j = 0; j < NJ; ++j) {
    q[j] = S(B, M->row_q + j, ii);
    qd[j] = S(B, M->row_qd + j, ii);
    bad |= !isfinite(q[j]) || !isfinite(qd[j]);
  }
  for (int r = 0; r < 13; ++r) bad |= !isfinite(S(B, (r < 7 ? M->row_cq + r : M->row_cqd + r - 7), ii));
  const int len = B.ep_len[ii] + 1;
  if (live) B.ep_len[i] = len;
  // terminations (cage_drop reads the counter of the previous step's reward)
  const bool time_out = len >= int(P_[p_episode_steps]);
  const bool drop = B.cage[ii] >= P_[p_cage_max_outside];
  const bool terminated = drop || bad;
  const bool done = time_out || terminated;
  // the kinematics
  V3 Pl[NL];
  M3 Rl[NL];
  if (bad) {
#pragma unroll
    for (int j = 0; j < NJ; ++j) { q[j] = 0.0f; qd[j] = 0.0f; }
  }
  fk_all(M, q, Pl, Rl);
  Cube cb = cube_state(M, B, ii);
  if (bad) { cb.q = Q4{0, 0, 0, 1}; cb.c = cb.com = Pl[M->palm]; cb.w = cb.v = v3(0, 0, 0); cb.R = qmat(cb.q); }
  const V3 v_link = cb.v + cross(cb.w, cb.c - cb.com);
  // contacts (the last sub-step's normal impulses)
  const float thr = P_[p_contact_threshold];
  bool tip_found[NFG];
  int n_tip = 0;
  for (int f = 0; f < NFG; ++f) {
    tip_found[f] = slot_force(M, B, M->tip_cols[f][0], ii) > thr || slot_force(M, B, M->tip_cols[f][1], ii) > thr;
    n_tip += tip_found[f];
  }
  bool palm_found = false, distal_found = false;
  for (int k = 0; k < M->n_palm; ++k) palm_found |= slot_force(M, B, M->grp_palm[k], ii) > thr;
  for (int k = 0; k < M->n_distal; ++k) distal_found |= slot_force(M, B, M->grp_distal[k], ii) > thr;
  const int n_self = P_[p_self_collision] > 0.0f ? __popc(B.sc_mask[ii]) : 0;  // (finger bodies in self-contact)
  // rewards
  const Q4 goal = Q4{B.goal[ii], B.goal[N + ii], B.goal[2 * N + ii], B.goal[3 * N + ii]};
  const float err = quat_err(cb.q, goal);
  const float bound = P_[p_align_bound];
  float r[NR];
  r[0] = err <= bound ? 1.0f : fmaxf(1.0f - (err - bound) / P_[p_align_margin], 0.0f);
  float pose = 0.0f, hf = 0.0f, torq = 0.0f, sat = 0.0f, acc = 0.0f, vel2 = 0.0f, dlt = 0.0f, jrk = 0.0f;
  const int age = B.hf_age[ii];
  const bool rs = done;  // (the jerk metric zeroes its cached delta where the env resets this step)
#pragma unroll 4
  for (int j = 0; j < NJ; ++j) {
    const size_t k = size_t(j) * N + ii;
    const float d = q[j] - M->q0[j];
    pose += d * d;
    const float c = B.proc[k], c1 = B.c1[k], c2 = B.c2[k];
    const float jk = c - 2.0f * c1 + c2;
    hf += jk * jk;
    if (live) { B.c2[k] = c1; B.c1[k] = c; }
    const float tq = B.tau[k];
    torq += tq * tq;
    sat += fabsf(tq) > 0.9f * M->effort[j] ? 1.0f : 0.0f;
    const float a = (qd[j] - B.qd_before[k]) / M->physics_dt;
    acc += a * a;
    vel2 += qd[j] * qd[j];
    const float da = B.act[k] - B.prev_act[k];
    dlt += da * da;
    const float pd = rs ? 0.0f : B.jerk_prev[k];
    jrk += (da - pd) * (da - pd);
    if (live) B.jerk_prev[k] = da;
  }
  r[1] = pose;
  r[2] = age >= 2 ? hf : 0.0f;
  if (live) B.hf_age[i] = age + 1;
  r[3] = torq;
  float slide = 0.0f;
  for (int f = 0; f < NFG; ++f) {
    if (!tip_found[f]) continue;
    const int l = M->tip_site[f];
    const V3 vt = point_velocity(M, l, Pl[l], Pl, Rl, qd);
    slide += norm(vt - v_link);
  }
  r[4] = slide;
  // the cage: the palm and the finger links in the palm's frame
  const V3 pp = Pl[M->palm];
  const M3& PR = Rl[M->palm];
  V3 lo = v3(1e30f, 1e30f, 1e30f), hi = v3(-1e30f, -1e30f, -1e30f);
  for (int k = 0; k < NCAGE; ++k) {
    const V3 x = mulT(PR, Pl[M->cage[k]] - pp);
    lo = v3(fminf(lo.x, x.x), fminf(lo.y, x.y), fminf(lo.z, x.z));
    hi = v3(fmaxf(hi.x, x.x), fmaxf(hi.y, x.y), fmaxf(hi.z, x.z));
  }
  const float cm = P_[p_cage_margin];
  const float up_hi = hi.y + P_[p_cage_up_margin];
  lo = lo - v3(cm, cm, cm);
  hi = hi + v3(cm, cm, cm);
  hi.y = up_hi;
  const V3 xc = mulT(PR, cb.c - pp);
  const float esc = fmaxf(lo.x - xc.x, 0.0f) + fmaxf(lo.y - xc.y, 0.0f) + fmaxf(lo.z - xc.z, 0.0f) +
                    fmaxf(xc.x - hi.x, 0.0f) + fmaxf(xc.y - hi.y, 0.0f) + fmaxf(xc.z - hi.z, 0.0f);
  const bool outside = esc > 0.0f;
  float counter = B.cage[ii];
  counter = outside ? counter + 1.0f : fmaxf(counter - P_[p_cage_decay], 0.0f);
  counter = fminf(counter, P_[p_cage_max_count]);
  if (live) B.cage[i] = counter;
  r[5] = outside ? counter / fmaxf(P_[p_cage_max_outside], 1.0f) * P_[p_cage_drop_scale] : 0.0f;
  r[6] = float(n_self);
  r[7] = (B.inwin[ii] && B.within[ii]) ? float(B.rhold_snap[ii]) : 0.0f;
  r[8] = (!palm_found && distal_found) ? 1.0f : 0.0f;
  float reward = 0.0f;
  const float w[NR] = {P_[p_w_orientation_alignment], P_[p_w_hand_pose], P_[p_w_action_hf], P_[p_w_torque],
                       P_[p_w_tip_slide], P_[p_w_cage_escape], P_[p_w_finger_collision], P_[p_w_hold_escalation],
                       P_[p_w_palm_detach]};
  float rsum[NR];
#pragma unroll
  for (int k = 0; k < NR; ++k) {
    const float v = r[k] * w[k] * dt;
    reward += v;
    rsum[k] = B.rew_sum[size_t(k) * N + ii] + v;
    if (live) B.rew_sum[size_t(k) * N + i] = rsum[k];
  }
  if (!isfinite(reward)) reward = 0.0f;
  // the episode metrics (ReorientMetrics, after the rewards)
  float m[NM];
  m[0] = sqrtf(dlt / NJ);
  m[1] = sqrtf(jrk / NJ);
  m[2] = counter > 0.0f ? 1.0f : 0.0f;
  m[3] = float(n_tip);
  m[4] = sat / NJ;
  m[5] = sqrtf(acc / NJ);
  m[6] = sqrtf(vel2 / NJ);
  m[7] = xc.y;
  m[8] = n_self > 0 ? 1.0f : 0.0f;
  m[9] = r[8];
  m[10] = float(len);
  m[11] = float(B.gtimer[ii]);
  m[12] = float(B.greach[ii]);
  const float cnt = B.met_cnt[ii] + 1.0f;
  float msum[NM];
#pragma unroll
  for (int k = 0; k < NM; ++k) {
    msum[k] = B.met_sum[size_t(k) * N + ii] + (isfinite(m[k]) ? m[k] : 0.0f);
    if (live) B.met_sum[size_t(k) * N + i] = msum[k];
  }
  if (live) B.met_cnt[i] = cnt;
  // outputs for the learner, the logger's episode returns
  if (live) {
    B.reward[i] = reward;
    B.done[i] = done;
    B.time_out[i] = time_out;
    const float er = B.ep_ret[i] + reward, el = B.ep_steps[i] + 1.0f;
    if (done) {
      const int slot = atomicAdd(B.ring_head, 1) % RING;
      B.ring[slot] = er;
      B.ring[RING + slot] = el;
      B.ep_ret[i] = 0.0f;
      B.ep_steps[i] = 0.0f;
    } else {
      B.ep_ret[i] = er;
      B.ep_steps[i] = el;
    }
  }
  // the logger's and the curriculum's sums over the worlds that reset now
  const bool dl = live && done;
  if (__any_sync(0xffffffffu, dl)) {
    float* lg = B.log + (size_t((*B.iter) % B.K) * B.T + t) * L_N;
    const float one = dl ? 1.0f : 0.0f;
    warp_add(lg + L_RESETS, one);
    for (int k = 0; k < NR; ++k) warp_add(lg + L_REW + k, dl ? rsum[k] : 0.0f);
    for (int k = 0; k < NM; ++k) warp_add(lg + L_MET + k, dl ? msum[k] / fmaxf(cnt, 1.0f) : 0.0f);
    // the command's metrics, as its last update left them
    const float cmd[NCMD] = {float(B.greach[ii]), B.ori_err[ii], float(B.hold[ii]), float(B.gtimer[ii]),
                             float(B.inwin[ii]), float(B.wtimer[ii])};
    for (int k = 0; k < NCMD; ++k) warp_add(lg + L_CMD + k, dl ? cmd[k] : 0.0f);
    // the curriculum (before the reset: this episode's length and termination)
    const float grc = float(B.greach[ii]);
    const bool succ = grc >= P_[p_cur_count_threshold];
    const float steps = float(len);
    const float tgt = fmaxf(P_[p_cur_target_steps], 1.0f);
    const float prog = fminf(fmaxf(steps / tgt, 0.0f), 1.0f);
    const bool reached = steps >= tgt;
    const bool early = terminated && !reached;
    const double adelta = (reached ? double(P_[p_cur_inc_rate]) : 0.0) -
                          (early ? pow(1.0 - double(prog), double(P_[p_cur_drop_gamma])) * P_[p_cur_dec_rate] : 0.0);
    warp_add(B.cur + C_N, dl ? 1.0 : 0.0);
    warp_add(B.cur + C_SDELTA, dl ? (succ ? 1.0 : -1.0) : 0.0);
    warp_add(B.cur + C_GRC, dl ? double(grc) : 0.0);
    warp_add(B.cur + C_SCOUNT, dl && succ ? 1.0 : 0.0);
    warp_add(B.cur + C_ADELTA, dl ? adelta : 0.0);
    warp_add(B.cur + C_STEPS, dl ? double(steps) : 0.0);
    warp_add(B.cur + C_PROG, dl ? double(prog) : 0.0);
    warp_add(B.cur + C_REACHED, dl && reached ? 1.0 : 0.0);
    warp_add(B.cur + C_EARLY, dl && early ? 1.0 : 0.0);
    if (dl) {  // the last episodes' terminations
      const int bits = (time_out ? 1 : 0) | (drop ? 2 : 0) | (bad ? 4 : 0);
      const int old = B.last_term[i];
      for (int k = 0; k < NT; ++k) {
        const int ob = (old >> k) & 1, nbit = (bits >> k) & 1;
        if (ob != nbit) atomicAdd(&B.term_count[k], nbit - ob);
      }
      B.last_term[i] = bits;
    }
  }
}

__device__ float linear_progress(const Model* M, const float* P_, unsigned long long counter) {
  const float total = fmaxf(P_[p_max_common_steps], 1.0f);
  const float step = float(counter), warm = P_[p_pert_warmup_frac] * total, ramp = P_[p_pert_rampup_frac] * total;
  if (step <= warm) return 0.0f;
  if (step >= ramp) return 1.0f;
  return (step - warm) / fmaxf(ramp - warm, 1.0f);
}

__global__ void k_cur(const float* __restrict__ P_, Buf B, int t) {
  double* c = B.cur;
  float* lg = B.log + (size_t((*B.iter) % B.K) * B.T + t) * L_N;
  *B.counter += 1ull;
  const double n = c[C_N];
  for (int k = 0; k < NT; ++k) lg[L_TERM + k] = float(B.term_count[k]) / float(B.N);
  if (n > 0.0) {
    if (P_[p_cur_enabled] != 0.0f) {
      const double sdelta = c[C_SDELTA] * double(P_[p_cur_delta_per_loop]) / double(B.N);
      c[C_SUCC] = fmax(fmin(c[C_SUCC] + sdelta, 1.0), 0.0);
      const double adelta = c[C_ADELTA] / double(B.N);
      c[C_ADAPT] = fmax(fmin(c[C_ADAPT] + adelta, 1.0), double(P_[p_cur_min_scale]));
      lg[L_CUR_S + 0] = float(c[C_SUCC]);
      lg[L_CUR_S + 1] = float(c[C_GRC] / n);
      lg[L_CUR_S + 2] = float(c[C_SCOUNT] / n);
      lg[L_CUR_S + 3] = float(sdelta);
      lg[L_CUR_A + 0] = float(c[C_ADAPT]);
      lg[L_CUR_A + 1] = float(c[C_STEPS] / n);
      lg[L_CUR_A + 2] = float(c[C_PROG] / n);
      lg[L_CUR_A + 3] = float(c[C_REACHED] / n);
      lg[L_CUR_A + 4] = float(c[C_EARLY] / n);
      lg[L_CUR_A + 5] = float(adelta);
    }
  }
  for (int k = C_N; k < C_NUM; ++k) c[k] = 0.0;
}

// --- resets and observations
__device__ void reset_world(const Model* M, const float* P_, const Buf& B, int i, unsigned long long counter,
                            bool full) {
  const int N = B.N;
  Rng rng(M, i, counter, R_RESET);
  // the root's pitch about the world's y axis through the mount
  const float th = rng.uniform(P_[p_pitch_lo], P_[p_pitch_hi]);
  const Q4 tilt = Q4{0.0f, sinf(0.5f * th), 0.0f, cosf(0.5f * th)};
  B.tilt[i] = tilt.x; B.tilt[N + i] = tilt.y; B.tilt[2 * N + i] = tilt.z; B.tilt[3 * N + i] = tilt.w;
  const V3 g = qrotinv(tilt, v3(0.0f, 0.0f, -P_[p_gravity]));
  B.grav[i] = g.x; B.grav[N + i] = g.y; B.grav[2 * N + i] = g.z;
  // the joints: the default pose plus offsets, within the soft limits, at rest
  for (int j = 0; j < NJ; ++j) {
    const float lo = M->reset_lo[j], hi = M->reset_hi[j];
    const float x = M->q0[j] + (hi > lo ? rng.uniform(lo, hi) : lo);
    Sset(B, M->row_q + j, i, fminf(fmaxf(x, M->soft_lo[j]), M->soft_hi[j]));
    Sset(B, M->row_qd + j, i, 0.0f);
  }
  // the cube: at its world spawn point (with noise), a uniformly random orientation, at rest
  const float pn = P_[p_cube_pos_noise];
  const V3 pw = vload(M->cube_init_pos) + v3(rng.uniform(-pn, pn), rng.uniform(-pn, pn), rng.uniform(-pn, pn));
  const V3 mo = vload(M->mount_pos);
  const V3 pc = mo + qrotinv(tilt, pw - mo);
  const Q4 cq = rng.rotation();
  const V3 off = v3(B.ccom[i], B.ccom[N + i], B.ccom[2 * N + i]);
  const V3 com = pc + qrot(cq, off);
  Sset(B, M->row_cq + 0, i, cq.x); Sset(B, M->row_cq + 1, i, cq.y);
  Sset(B, M->row_cq + 2, i, cq.z); Sset(B, M->row_cq + 3, i, cq.w);
  Sset(B, M->row_cq + 4, i, com.x); Sset(B, M->row_cq + 5, i, com.y); Sset(B, M->row_cq + 6, i, com.z);
  for (int k = 0; k < 6; ++k) Sset(B, M->row_cqd + k, i, 0.0f);
  // the contacts' warm start, the slots' points
  for (int c = 0; c < NH; ++c) {
    for (int k = 0; k < M->P + 3; ++k) B.impulses[size_t(M->slot_i[c] + k) * N + i] = 0.0f;
    for (int k = 0; k < M->P; ++k) B.contacts[size_t(M->slot_c[c] + 4 + 8 * k + 7) * N + i] = 0.0f;
  }
  // the action term, the reward terms' state, the metrics, the disturbance caches and timer, the history
  for (int j = 0; j < NJ; ++j) {
    const size_t k = size_t(j) * N + i;
    B.act[k] = 0.0f;
    B.prev_act[k] = 0.0f;
    B.proc[k] = M->q0[j];
    B.c1[k] = 0.0f;
    B.c2[k] = 0.0f;
    B.control[size_t(M->row_tgt + j) * N + i] = M->q0[j] - B.bias[k];
    if (full) { B.jerk_prev[k] = 0.0f; B.tau[k] = 0.0f; B.qd_before[k] = 0.0f; }
  }
  B.hf_age[i] = 0;
  B.cage[i] = 0.0f;
  for (int k = 0; k < NR; ++k) B.rew_sum[size_t(k) * N + i] = 0.0f;
  for (int k = 0; k < NM; ++k) B.met_sum[size_t(k) * N + i] = 0.0f;
  B.met_cnt[i] = 0.0f;
  for (int k = 0; k < 3; ++k) B.pert_dir[size_t(k) * N + i] = 0.0f;
  for (int k = 0; k < 6; ++k) B.pert_vel[size_t(k) * N + i] = 0.0f;
  B.pert_left[i] = rng.uniform(P_[p_pert_interval_lo], P_[p_pert_interval_hi]);
  B.pushes[i] = 0;
  B.sc_mask[i] = 0;
  B.ep_len[i] = 0;
  // the command: a new goal, uniform in the tag's frame, and its counters
  V3 tp;
  Q4 tq;
  tag_pose(M, tp, tq);
  const Q4 gq = qmul(tq, rng.rotation());
  B.goal[i] = gq.x; B.goal[N + i] = gq.y; B.goal[2 * N + i] = gq.z; B.goal[3 * N + i] = gq.w;
  B.hold[i] = B.gtimer[i] = B.greach[i] = B.wtimer[i] = B.rwtimer[i] = B.rhold[i] = B.rhold_snap[i] = 0;
  B.inwin[i] = B.within[i] = 0;
  B.ori_err[i] = 0.0f;
}

__device__ void command_update(const Model* M, const float* P_, const Buf& B, int i, unsigned long long counter) {
  const int N = B.N;
  const Cube cb = cube_state(M, B, i);
  Q4 goal = Q4{B.goal[i], B.goal[N + i], B.goal[2 * N + i], B.goal[3 * N + i]};
  int gt = B.gtimer[i] + 1;
  const float err = quat_err(cb.q, goal);
  const bool within = err < P_[p_success_threshold];
  const bool appr = !B.inwin[i];
  int hold = B.hold[i];
  hold = (appr && within) ? hold + 1 : (appr ? 0 : hold);
  const bool just = appr && hold >= int(P_[p_success_hold_steps]);
  bool inwin = B.inwin[i] || just;
  int wt = just ? 0 : B.wtimer[i];
  if (just) hold = 0;
  B.greach[i] += just ? 1 : 0;
  if (inwin) wt += 1;
  int rh = (inwin && within) ? B.rhold[i] + 1 : B.rhold[i];
  if (just) rh = 0;
  const bool sw = inwin && wt >= int(P_[p_goal_switch_delay]) && gt >= int(P_[p_min_goal_steps]);
  float metric = err;
  if (sw) {
    Rng rng(M, i, counter, R_CMD);
    V3 tp;
    Q4 tq;
    tag_pose(M, tp, tq);
    goal = qmul(tq, rng.rotation());
    B.goal[i] = goal.x; B.goal[N + i] = goal.y; B.goal[2 * N + i] = goal.z; B.goal[3 * N + i] = goal.w;
    metric = quat_err(cb.q, goal);
  }
  B.rwtimer[i] = wt;
  B.rhold_snap[i] = rh;
  if (sw) { inwin = false; wt = 0; hold = 0; gt = 0; rh = 0; }
  B.within[i] = within;
  B.hold[i] = hold;
  B.gtimer[i] = gt;
  B.inwin[i] = inwin;
  B.wtimer[i] = wt;
  B.rhold[i] = rh;
  B.ori_err[i] = metric;
}

__device__ void disturbance(const Model* M, const float* P_, const Buf& B, int i, unsigned long long counter) {
  const int N = B.N;
  float left = B.pert_left[i] - M->step_dt;
  if (left >= 1e-6f) { B.pert_left[i] = left; return; }
  Rng rng(M, i, counter, R_PERT);
  B.pert_left[i] = rng.uniform(P_[p_pert_interval_lo], P_[p_pert_interval_hi]);
  if (P_[p_pert_enabled] == 0.0f) return;
  for (int k = 0; k < 3; ++k) B.pert_dir[size_t(k) * N + i] = 0.0f;
  for (int k = 0; k < 6; ++k) B.pert_vel[size_t(k) * N + i] = 0.0f;
  if (float(B.ep_len[i]) * M->step_dt < P_[p_pert_warmup_time]) return;
  const float lp = P_[p_pert_time_ramp] != 0.0f ? linear_progress(M, P_, counter) : 1.0f;
  const float mn = P_[p_pert_min_speed];
  const float cur_max = mn + (P_[p_pert_max_speed] - mn) * lp * float(B.cur[C_ADAPT]);
  V3 d = v3(rng.normal(), rng.normal(), rng.normal());
  d = d * (1.0f / fmaxf(norm(d), 1e-6f));
  const float speed = rng.uniform(mn, fmaxf(mn, cur_max));
  const V3 vw = d * speed;
  for (int k = 0; k < 3; ++k) {
    B.pert_dir[size_t(k) * N + i] = comp(d, k);
    B.pert_vel[size_t(k) * N + i] = comp(vw, k);
  }
  const Q4 tilt = Q4{B.tilt[i], B.tilt[N + i], B.tilt[2 * N + i], B.tilt[3 * N + i]};
  const V3 vh = qrotinv(tilt, vw);
  for (int k = 0; k < 3; ++k) Sset(B, M->row_cqd + 3 + k, i, S(B, M->row_cqd + 3 + k, i) + comp(vh, k));
}

__device__ __forceinline__ void rot6d(Q4 q, float* out) {
  const M3 R = qmat(q);
  for (int k = 0; k < 6; ++k) out[k] = R.m[3 + k];
}

// the observations: a history frame appended, then the raw row (the actor's 207, the critic's 413)
__device__ void observe(const Model* M, const float* P_, const Buf& B, int i, unsigned long long counter) {
  const int N = B.N;
  Rng rng(M, i, counter, R_OBS);
  float q[NJ], qd[NJ];
#pragma unroll
  for (int j = 0; j < NJ; ++j) {
    q[j] = S(B, M->row_q + j, i);
    qd[j] = S(B, M->row_qd + j, i);
  }
  V3 Pl[NL];
  M3 Rl[NL];
  fk_all(M, q, Pl, Rl);
  const Cube cb = cube_state(M, B, i);
  const Q4 tilt = Q4{B.tilt[i], B.tilt[N + i], B.tilt[2 * N + i], B.tilt[3 * N + i]};
  const V3 mo = vload(M->mount_pos);
  V3 tp;
  Q4 tq;
  tag_pose(M, tp, tq);
  const bool corrupt = P_[p_corruption] != 0.0f;
  float fr[NFEAT];
  for (int j = 0; j < NJ; ++j) {
    const float ja = norm_joint(M, j, q[j]);
    fr[F_JA + j] = ja;
    fr[F_JA_N + j] = ja + (corrupt ? rng.uniform(-P_[p_noise_joint], P_[p_noise_joint]) : 0.0f);
    fr[F_QERR + j] = ja - norm_joint(M, j, B.proc[size_t(j) * N + i]);
    fr[F_ACT + j] = B.prev_act[size_t(j) * N + i];
    fr[F_QREL + j] = q[j] - M->q0[j];
    fr[F_QD + j] = qd[j];
  }
  const V3 pt = qrotinv(tq, cb.c - tp);
  fr[F_POS] = pt.x; fr[F_POS + 1] = pt.y; fr[F_POS + 2] = pt.z;
  const Q4 goal = Q4{B.goal[i], B.goal[N + i], B.goal[2 * N + i], B.goal[3 * N + i]};
  const Q4 ti = qconj(tq);
  const Q4 qe = qmul(qmul(ti, cb.q), qconj(qmul(ti, goal)));
  rot6d(qe, fr + F_ORI);
  // the actor's: injections (lost tag detections) and noise
  const float inj = corrupt ? P_[p_injection_prob] : 0.0f;
  const bool inj_pos = inj > 0.0f && rng.uniform() < inj;
  for (int k = 0; k < 3; ++k) {
    const float x = inj_pos ? rng.uniform(-0.5f, 0.5f) : fr[F_POS + k];
    fr[F_POS_N + k] = x + (corrupt ? rng.uniform(-P_[p_noise_pos], P_[p_noise_pos]) : 0.0f);
  }
  const bool inj_ori = inj > 0.0f && rng.uniform() < inj;
  float rnd6[6];
  if (inj_ori) rot6d(rng.rotation(), rnd6);
  for (int k = 0; k < 6; ++k) {
    const float x = inj_ori ? rnd6[k] : fr[F_ORI + k];
    fr[F_ORI_N + k] = x + (corrupt ? P_[p_noise_ori] * rng.normal() : 0.0f);
  }
  // the fingertips (the distal links' origins) relative to the env origin, less (0, 0, 0.5), x 5
  for (int f = 0; f < NFG; ++f) {
    const V3 pw = mo + qrot(tilt, Pl[M->tip_link[f]] - mo);
    fr[F_TIP + 3 * f] = 5.0f * pw.x;
    fr[F_TIP + 3 * f + 1] = 5.0f * pw.y;
    fr[F_TIP + 3 * f + 2] = 5.0f * (pw.z - 0.5f);
  }
  // the history (3 frames, oldest first): a reset world's first frame fills all three
  float* hs = B.hist;
  const int pushes = B.pushes[i];
  for (int f = 0; f < NFEAT; ++f) {
    const size_t s0 = size_t(f) * N + i, s1 = size_t(NFEAT + f) * N + i, s2 = size_t(2 * NFEAT + f) * N + i;
    if (pushes == 0) {
      hs[s0] = hs[s1] = hs[s2] = fr[f];
    } else {
      hs[s0] = hs[s1];
      hs[s1] = hs[s2];
      hs[s2] = fr[f];
    }
  }
  B.pushes[i] = pushes + 1;
  float* o = B.obs + size_t(i) * B.OR;
  auto term = [&](float* dst, int feat, int dim) {
    for (int h = 0; h < 3; ++h)
      for (int k = 0; k < dim; ++k) dst[h * dim + k] = hs[size_t(h * NFEAT + feat + k) * N + i];
  };
  // the actor's
  term(o + 0, F_JA_N, 20);
  term(o + 60, F_QERR, 20);
  term(o + 120, F_POS_N, 3);
  term(o + 129, F_ORI_N, 6);
  term(o + 147, F_ACT, 20);
  // the critic's
  float* c = o + OA;
  term(c + 0, F_JA, 20);
  term(c + 60, F_QERR, 20);
  term(c + 120, F_POS, 3);
  term(c + 129, F_ORI, 6);
  term(c + 147, F_ACT, 20);
  term(c + 207, F_QREL, 20);
  term(c + 267, F_QD, 20);
  term(c + 327, F_TIP, 15);
  for (int k = 0; k < 3; ++k) c[372 + k] = fr[F_POS + k];
  for (int k = 0; k < 6; ++k) c[375 + k] = fr[F_ORI + k];
  const V3 vl = qrot(tilt, cb.v + cross(cb.w, cb.c - cb.com));
  const V3 wl = qrot(tilt, cb.w);
  c[381] = vl.x; c[382] = vl.y; c[383] = vl.z;
  c[384] = wl.x; c[385] = wl.y; c[386] = wl.z;
  for (int k = 0; k < 3; ++k) c[387 + k] = B.pert_dir[size_t(k) * N + i];
  for (int k = 0; k < 6; ++k) c[390 + k] = B.pert_vel[size_t(k) * N + i];
  c[396] = float(B.hold[i]) / fmaxf(P_[p_success_hold_steps], 1.0f);
  c[397] = float(B.rwtimer[i]) / fmaxf(P_[p_goal_switch_delay], 1.0f);
  c[398] = float(B.ep_len[i]) / P_[p_episode_steps];
  c[399] = float(B.greach[i]);
  c[400] = fminf(B.cage[i] / fmaxf(P_[p_cage_max_outside], 1.0f), 1.0f);
  c[401] = B.fric_ratio[i];
  c[402] = B.mass_ratio[i];
  c[403] = B.kp_ratio[i];
  c[404] = B.kd_ratio[i];
  c[405] = 1.0f;
  c[406] = B.size_ratio[i];
  const Q4 palm = qmul(tilt, mat_quat(Rl[M->palm]));
  rot6d(palm, c + 407);
  for (int k = OA + OC; k < B.OR; ++k) o[k] = 0.0f;
}

__global__ void k_post2(const Model* __restrict__ M, const float* __restrict__ P_, Buf B) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= B.N) return;
  const unsigned long long counter = *B.counter;
  if (B.done[i]) reset_world(M, P_, B, i, counter, false);
  command_update(M, P_, B, i, counter);
  disturbance(M, P_, B, i, counter);
  observe(M, P_, B, i, counter);
}

// startup: domain randomization, then a reset, the command's first update and the observations (ReorientEnv.reset)
__global__ void k_startup(const Model* __restrict__ M, const float* __restrict__ P_, Buf B) {
  const int N = B.N, i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  Rng rng(M, i, 0ull, R_STARTUP);
  const bool dr = P_[p_dr_enabled] != 0.0f;
  float fs = 0.0f;
  for (int c = 0; c < NH; ++c) {
    const float f = dr && P_[p_dr_friction] != 0.0f ? rng.uniform(M->fric_lo, M->fric_hi) : M->hand_friction;
    B.fric[size_t(c) * N + i] = f;
    fs += f;
  }
  B.fric_ratio[i] = fs / NH / M->hand_friction;
  const float s = dr && P_[p_dr_size] != 0.0f ? rng.uniform(M->size_lo, M->size_hi) : 1.0f;
  B.size_ratio[i] = s;
  B.chalf[i] = M->cube_half * s;
  const float cr = dr ? P_[p_dr_cube_com] : 0.0f;
  for (int k = 0; k < 3; ++k) B.ccom[size_t(k) * N + i] = cr > 0.0f ? rng.uniform(-cr, cr) : 0.0f;
  const float mr = dr ? rng.uniform(P_[p_dr_mass_lo], P_[p_dr_mass_hi]) : 1.0f;
  B.mass_ratio[i] = mr;
  const float mass = M->cube_mass * mr, edge = 2.0f * B.chalf[i], I = mass * edge * edge / 6.0f;
  B.params[size_t(M->row_par) * N + i] = mass;
  for (int k = 1; k < 4; ++k) B.params[size_t(M->row_par + k) * N + i] = I;
  float kps = 0.0f, kds = 0.0f;
  for (int j = 0; j < NJ; ++j) {
    const float kpr = dr ? expf(rng.uniform(logf(P_[p_dr_kp_lo]), logf(P_[p_dr_kp_hi]))) : 1.0f;
    const float kdr = dr ? expf(rng.uniform(logf(P_[p_dr_kd_lo]), logf(P_[p_dr_kd_hi]))) : 1.0f;
    const size_t k = size_t(j) * N + i;
    B.kp[k] = M->kp0[j] * kpr;
    B.kd[k] = M->kd0[j] * kdr;
    kps += kpr;
    kds += kdr;
    B.control[size_t(M->row_kp + j) * N + i] = B.kp[k];
    B.control[size_t(M->row_kd + j) * N + i] = B.kd[k];
    B.control[size_t(M->row_tau + j) * N + i] = 0.0f;
    B.bias[k] = dr && P_[p_dr_bias] > 0.0f ? rng.uniform(-P_[p_dr_bias], P_[p_dr_bias]) : 0.0f;
  }
  B.kp_ratio[i] = kps / NJ;
  B.kd_ratio[i] = kds / NJ;
  B.last_term[i] = 0;
  B.ep_ret[i] = 0.0f;
  B.ep_steps[i] = 0.0f;
  reset_world(M, P_, B, i, 0ull, true);
  command_update(M, P_, B, i, 0ull);
  observe(M, P_, B, i, 0ull);
}

// a reset of the worlds where mask is set (evaluation), with the command's first update and the observations
__global__ void k_reset_mask(const Model* __restrict__ M, const float* __restrict__ P_, Buf B,
                             const uint8_t* __restrict__ mask, unsigned long long salt) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= B.N || !mask[i]) return;
  reset_world(M, P_, B, i, *B.counter + salt, true);
  B.ep_ret[i] = 0.0f;
  B.ep_steps[i] = 0.0f;
  command_update(M, P_, B, i, *B.counter + salt);
  observe(M, P_, B, i, *B.counter + salt);
}


// an iteration's start: the next slot of the log ring, zeroed
__global__ void k_begin_iter(Buf B) {
  __shared__ unsigned slot;
  if (threadIdx.x == 0) {
    const unsigned it = *B.iter + 1u;
    *B.iter = it;
    slot = it % unsigned(B.K);
  }
  __syncthreads();
  float* lg = B.log + size_t(slot) * B.T * L_N;
  for (int k = threadIdx.x; k < B.T * L_N; k += blockDim.x) lg[k] = 0.0f;
}

// an iteration's end: its statistics (the episode ring's means, the curricula, the counter, MMP_PPO's stats)
__global__ void k_end_iter(Buf B) {
  const unsigned it = *B.iter;
  float* st = B.istats + size_t(it % unsigned(B.K)) * ISN;
  if (threadIdx.x == 0) {
    const int head = *B.ring_head, n = head < RING ? head : RING;
    float r = 0.0f, l = 0.0f;
    for (int k = 0; k < n; ++k) { r += B.ring[k]; l += B.ring[RING + k]; }
    st[0] = float(it);
    st[1] = n ? r / n : 0.0f;
    st[2] = n ? l / n : 0.0f;
    st[3] = float(n);
    st[4] = float(B.cur[C_SUCC]);
    st[5] = float(B.cur[C_ADAPT]);
    st[6] = float(*B.counter);
  }
  if (threadIdx.x < 16) st[8 + threadIdx.x] = B.ppo_stats ? B.ppo_stats[threadIdx.x] : 0.0f;
}

// ------------------------------------------------------------------------------------------------ host side
#define CK(x)                                                                                              \
  do {                                                                                                     \
    cudaError_t e_ = (x);                                                                                  \
    if (e_ != cudaSuccess) {                                                                               \
      fprintf(stderr, "hand_task: %s failed: %s (%s:%d)\n", #x, cudaGetErrorString(e_), __FILE__, __LINE__); \
      return 0;                                                                                            \
    }                                                                                                      \
  } while (0)

struct Task {
  Model host;
  Model* M = nullptr;
  Hull* hulls = nullptr;
  float* P_ = nullptr;
  void* kfc = nullptr;  // (a Kernel Factory k_collide's scratch)
  Buf B{};
  std::vector<void*> allocs;
  struct Arr {
    std::string name;
    void* ptr;
    long long count;
    int dtype;  // 0 float, 1 int32, 2 uint8, 3 double, 4 uint64
  };
  std::vector<Arr> arrays;
  template <class T>
  T* alloc(const char* name, long long n, int dtype) {
    void* p = nullptr;
    if (cudaMalloc(&p, size_t(n) * sizeof(T)) != cudaSuccess) return nullptr;
    cudaMemset(p, 0, size_t(n) * sizeof(T));
    allocs.push_back(p);
    arrays.push_back({name, p, n, dtype});
    return static_cast<T*>(p);
  }
  ~Task() {
    for (void* p : allocs) cudaFree(p);
  }
};

int blocks(int n, int b) { return (n + b - 1) / b; }

}  // namespace

#ifdef WUJI_KF_COLLIDE
// a Kernel Factory k_collide (kf/k_collide/candidates/<id>/launch_hand.cu; hand_env.build_task with WUJI_COLLIDE)
extern "C" size_t kfc_scratch_bytes(int N);
extern "C" int kfc_prepare(const void* model, const void* hulls, void* scratch, int N, cudaStream_t st);
extern "C" int kfc_collide(const void* model, const void* hulls, const float* params, int N, float* state, float* ccom,
                           float* chalf, float* fric, float* contacts, float* impulses, void* scratch, cudaStream_t st);
#endif

extern "C" {

int hand_task_num_params() { return NPARAM; }
const char* hand_task_param_name(int k) { return k >= 0 && k < NPARAM ? kParamNames[k] : nullptr; }
float hand_task_param_default(int k) { return k >= 0 && k < NPARAM ? kParamDefaults[k] : 0.0f; }
int hand_task_model_size() { return int(sizeof(Model)); }
int hand_task_hull_size() { return int(sizeof(Hull)); }
int hand_task_log_width() { return L_N; }
#ifdef WUJI_KF_COLLIDE
int hand_task_kf_collide() { return 1; }
#else
int hand_task_kf_collide() { return 0; }
#endif

static bool valid_slot_size(int points) {
#ifdef WUJI_REDUCED_MANIFOLDS
  if (points == 1 || points == 2) return true;
#endif
  return points == SP;
}

void* hand_task_create(const void* model_, const void* hulls_, const float* params, int T, float* state,
                       float* control, float* contacts, float* impulses, float* tparams, float* obs, float* reward,
                       uint8_t* done, uint8_t* time_out, const float* actions, int act_row, int obs_row,
                       int log_iters) {
  const Model* model = static_cast<const Model*>(model_);
  const Hull* hulls = static_cast<const Hull*>(hulls_);
  Task* t = new Task();
  t->host = *model;
  const int N = model->N;
  if (!valid_slot_size(model->P)) {
    fprintf(stderr, "hand_task: slots of %d points (built for %d)\n", model->P, SP);
    delete t;
    return nullptr;
  }
  bool ok = cudaMalloc(&t->M, sizeof(Model)) == cudaSuccess && cudaMalloc(&t->hulls, NH * sizeof(Hull)) == cudaSuccess &&
            cudaMalloc(&t->P_, NPARAM * sizeof(float)) == cudaSuccess;
  if (ok) {
    t->allocs.push_back(t->M);
    t->allocs.push_back(t->hulls);
    t->allocs.push_back(t->P_);
    ok = cudaMemcpy(t->M, model, sizeof(Model), cudaMemcpyHostToDevice) == cudaSuccess &&
         cudaMemcpy(t->hulls, hulls, NH * sizeof(Hull), cudaMemcpyHostToDevice) == cudaSuccess &&
         cudaMemcpy(t->P_, params, NPARAM * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
  }
  Buf& B = t->B;
  B.N = N; B.T = T; B.AR = act_row; B.OR = obs_row; B.K = log_iters > 0 ? log_iters : 1;
  B.state = state; B.control = control; B.contacts = contacts; B.impulses = impulses; B.params = tparams;
  B.obs = obs; B.reward = reward; B.done = done; B.time_out = time_out; B.actions = actions;
#define F(name, n) B.name = t->alloc<float>(#name, (long long)(n), 0)
#define I(name, n) B.name = t->alloc<int>(#name, (long long)(n), 1)
  F(tilt, 4 * N); F(grav, 3 * N); F(kp, NJ * N); F(kd, NJ * N); F(bias, NJ * N); F(fric, NH * N); F(chalf, N);
  F(ccom, 3 * N); F(mass_ratio, N); F(size_ratio, N); F(fric_ratio, N); F(kp_ratio, N); F(kd_ratio, N);
  F(act, NJ * N); F(prev_act, NJ * N); F(proc, NJ * N); F(c1, NJ * N); F(c2, NJ * N); F(tau, NJ * N);
  F(qd_before, NJ * N); F(jerk_prev, NJ * N);
  I(hf_age, N); I(ep_len, N); I(last_term, N);
  F(goal, 4 * N); F(ori_err, N);
  I(hold, N); I(gtimer, N); I(greach, N); I(inwin, N); I(wtimer, N); I(rwtimer, N); I(rhold, N); I(rhold_snap, N);
  I(within, N);
  F(cage, N); F(pert_dir, 3 * N); F(pert_vel, 6 * N); F(pert_left, N); F(hist, 3 * NFEAT * N); F(rew_sum, NR * N);
  F(met_sum, NM * N); F(met_cnt, N); F(ep_ret, N); F(ep_steps, N); F(force, NH * N);
  I(pushes, N); I(sc_mask, N);
  F(log, B.K * T * L_N); F(istats, B.K * ISN); F(ring, 2 * RING);
  I(ring_head, 1); I(term_count, NT);
#undef F
#undef I
  B.cur = t->alloc<double>("cur", C_NUM, 3);
  B.counter = t->alloc<unsigned long long>("counter", 1, 4);
  B.iter = t->alloc<unsigned>("iter", 1, 1);
  for (const auto& a : t->arrays) ok = ok && a.ptr;
#ifdef WUJI_KF_COLLIDE
  if (ok) {
    ok = cudaMalloc(&t->kfc, kfc_scratch_bytes(N)) == cudaSuccess;
    if (ok) {
      t->allocs.push_back(t->kfc);
      ok = kfc_prepare(t->M, t->hulls, t->kfc, N, 0) && cudaDeviceSynchronize() == cudaSuccess;
    }
  }
#endif
  if (ok) {
    const double init[2] = {0.0, double(params[p_cur_min_scale])};
    ok = cudaMemcpy(B.cur, init, sizeof(init), cudaMemcpyHostToDevice) == cudaSuccess;
  }
  if (!ok) {
    fprintf(stderr, "hand_task: out of device memory\n");
    delete t;
    return nullptr;
  }
  return t;
}

void hand_task_destroy(void* h) { delete static_cast<Task*>(h); }

// Rebind after completing a rollout. All task and learner buffers stay live.
// The new bake has the same body layout and geometry, but different slot offsets.
int hand_task_rebind(void* h, const void* model_, float* state, float* control, float* contacts,
                     float* impulses, float* params) {
  Task* t = static_cast<Task*>(h);
  const Model& m = *static_cast<const Model*>(model_);
  if (m.N != t->B.N || !valid_slot_size(m.P)) return 0;
  CK(cudaMemcpy(t->M, &m, sizeof(Model), cudaMemcpyHostToDevice));
  t->host = m;
  t->B.state = state;
  t->B.control = control;
  t->B.contacts = contacts;
  t->B.impulses = impulses;
  t->B.params = params;
  return 1;
}

int hand_task_set_params(void* h, const float* params) {
  Task* t = static_cast<Task*>(h);
  CK(cudaMemcpy(t->P_, params, NPARAM * sizeof(float), cudaMemcpyHostToDevice));
  return 1;
}

int hand_task_init(void* h, cudaStream_t st) {
  Task* t = static_cast<Task*>(h);
  k_startup<<<blocks(t->B.N, 64), 64, 0, st>>>(t->M, t->P_, t->B);
  CK(cudaGetLastError());
  return 1;
}

int hand_task_reset_mask(void* h, const uint8_t* mask, unsigned long long salt, cudaStream_t st) {
  Task* t = static_cast<Task*>(h);
  k_reset_mask<<<blocks(t->B.N, 64), 64, 0, st>>>(t->M, t->P_, t->B, mask, salt);
  CK(cudaGetLastError());
  return 1;
}

int hand_task_begin_iter(void* h, cudaStream_t st) {
  Task* t = static_cast<Task*>(h);
  k_begin_iter<<<1, 256, 0, st>>>(t->B);
  CK(cudaGetLastError());
  return 1;
}

int hand_task_end_iter(void* h, cudaStream_t st) {
  Task* t = static_cast<Task*>(h);
  k_end_iter<<<1, 32, 0, st>>>(t->B);
  CK(cudaGetLastError());
  return 1;
}

int hand_task_set_ppo_stats(void* h, const void* stats) {
  static_cast<Task*>(h)->B.ppo_stats = static_cast<const float*>(stats);
  return 1;
}

// the log ring (K x T x L_N floats), the iterations' stats (K x ISN) and the iterations begun; synchronizes
int hand_task_read_ring(void* h, float* log, float* istats, unsigned* iter) {
  Task* t = static_cast<Task*>(h);
  CK(cudaDeviceSynchronize());
  CK(cudaMemcpy(log, t->B.log, size_t(t->B.K) * t->B.T * L_N * sizeof(float), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(istats, t->B.istats, size_t(t->B.K) * ISN * sizeof(float), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(iter, t->B.iter, sizeof(unsigned), cudaMemcpyDeviceToHost));
  return 1;
}

int hand_task_pre(void* h, int t_, cudaStream_t st) {
  Task* t = static_cast<Task*>(h);
  (void)t_;
  k_pre<<<blocks(t->B.N, 128), 128, 0, st>>>(t->M, t->P_, t->B);
  CK(cudaGetLastError());
  return 1;
}

int hand_task_collide(void* h, cudaStream_t st) {
  Task* t = static_cast<Task*>(h);
#ifdef WUJI_KF_COLLIDE
  const Buf& B = t->B;
  if (!kfc_collide(t->M, t->hulls, t->P_, B.N, B.state, B.ccom, B.chalf, B.fric, B.contacts, B.impulses, t->kfc, st))
    return 0;
#else
  k_collide<<<blocks(NH * t->B.N, 64), 64, 0, st>>>(t->M, t->hulls, t->P_, t->B);
  CK(cudaGetLastError());
#endif
  return 1;
}

int hand_task_substep(void* h, int first, cudaStream_t st) {
  Task* t = static_cast<Task*>(h);
  k_substep<<<blocks(t->B.N, 64), 64, 0, st>>>(t->M, t->hulls, t->P_, t->B, first);
  CK(cudaGetLastError());
  return 1;
}

int hand_task_post(void* h, int t_, cudaStream_t st) {
  Task* t = static_cast<Task*>(h);
  k_post1<<<blocks(t->B.N, 64), 64, 0, st>>>(t->M, t->P_, t->B, t_);
  k_cur<<<1, 1, 0, st>>>(t->P_, t->B, t_);
  k_post2<<<blocks(t->B.N, 64), 64, 0, st>>>(t->M, t->P_, t->B);
  CK(cudaGetLastError());
  return 1;
}

// the logger's values (T x L_N floats), the episode ring (2 x RING: returns, lengths), the ring's head and filled
// count, the common step counter and the curriculum values (2 doubles); synchronizes the device
int hand_task_read(void* h, float* log, float* ring, int* ring_info, unsigned long long* counter, double* cur) {
  Task* t = static_cast<Task*>(h);
  CK(cudaDeviceSynchronize());
  unsigned it = 0;
  CK(cudaMemcpy(&it, t->B.iter, sizeof(unsigned), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(log, t->B.log + size_t(it % unsigned(t->B.K)) * t->B.T * L_N, size_t(t->B.T) * L_N * sizeof(float),
                cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(ring, t->B.ring, 2 * RING * sizeof(float), cudaMemcpyDeviceToHost));
  int head = 0;
  CK(cudaMemcpy(&head, t->B.ring_head, sizeof(int), cudaMemcpyDeviceToHost));
  ring_info[0] = head;
  ring_info[1] = head < RING ? head : RING;
  CK(cudaMemcpy(counter, t->B.counter, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(cur, t->B.cur, 2 * sizeof(double), cudaMemcpyDeviceToHost));
  return 1;
}

int hand_task_set_state(void* h, unsigned long long counter, double succ, double adapt) {
  Task* t = static_cast<Task*>(h);
  CK(cudaMemcpy(t->B.counter, &counter, sizeof(counter), cudaMemcpyHostToDevice));
  const double c[2] = {succ, adapt};
  CK(cudaMemcpy(t->B.cur, c, sizeof(c), cudaMemcpyHostToDevice));
  return 1;
}

// a task array's device pointer, element count and type (0 float, 1 int32, 2 uint8, 3 double, 4 uint64)
int hand_task_array(void* h, const char* name, void** ptr, long long* count, int* dtype) {
  Task* t = static_cast<Task*>(h);
  for (const auto& a : t->arrays) {
    if (a.name == name) {
      *ptr = a.ptr;
      *count = a.count;
      *dtype = a.dtype;
      return 1;
    }
  }
  return 0;
}

}  // extern "C"
