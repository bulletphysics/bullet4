// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Wuji Hand 2 in-hand cube reorientation for one world (N = 1) on the CPU, natively or as WebAssembly:
//
//   - hand_task.cu's device code, verbatim (gen/hand_task_device.inc, extract_device.py), on cuda_shim.h: each kernel
//     launch is a loop over the grid's threads, with hand_task.cu's launch configurations (its host side);
//   - tds_bake's generated CPU kernels, verbatim (gen/kernels_cpu.cpp, src/tds_kernels.cpp): prepare (the contact slots'
//     solver rows, once a world step) and step (a soft sub-step), with Batch.step's copies between sub-steps;
//   - the host orchestration of hand_env.py (HandEnv.__init__, enqueue_step) and eval.py (score: the play config, the
//     reset of every world with salt 12345, deterministic actions), ported to C++;
//   - the policy's actor as MMP_PPO runs it in evaluation (mmp_ppo: k_obs_in, the GEMMs with bias + ELU, k_act with
//     deterministic = 1): x = (obs - mean) / (std + 1e-2), three ELU layers, the means of the output layer.
//
// Deviations from the CUDA code (all in the host part or the shims; the device code is unchanged):
//   - float arithmetic: no FMA contraction here (nvcc contracts hand_task.cu's a * b + c; tds_bake's CUDA kernels are
//     built with --use_fast_math: approximate division, sqrt, sin, cos, denormals flushed), correctly rounded sin, cos,
//     exp, log, atan2 (CUDA's are within 1-3 ulp), rsqrtf = 1 / sqrtf; the policy's dot products are summed in input
//     order (cuBLAS: blocked FMA sums, TF32 inputs in eval.py's default configuration);
//   - threads past a kernel's world count are not run: they return at their first line (k_post1's do no writes);
//   - k_post1's warp reductions are scalar (exact for N = 1, see cuda_shim.h).
#include "cuda_shim.h"

#include <cstring>

#include "gen/tds_dims.h"

namespace wuji_shim {
WujiDim3 threadIdx, blockIdx, blockDim, gridDim;
}

#include "gen/hand_task_device.inc"

#include "wuji_core.h"

extern "C" {
// tds_bake's generated CPU kernels (kernels_cpu.cpp's exports): worlds [begin, end) of arrays of `stride` worlds,
// inputs and outputs in kernels.json's order
void wuji_tds_kernel_prepare_0_float(int begin, int end, int stride, const float* const* inputs, float* const* outputs,
                                     float* scratch, int iterations);
void wuji_tds_kernel_step_0_float(int begin, int end, int stride, const float* const* inputs, float* const* outputs,
                                  float* scratch, int iterations);
}

namespace {

constexpr int N = 1;                   // one world
constexpr int T = 1, K = 10;           // eval.py: HandEnv(num_steps=1), log_iters 10 (the logger's ring)
constexpr int OBS_ROW = 620, ACT_ROW = 32;  // hand_env.py's OBS_ROW, ACT_ROW (mmp_ppo.dims(207, 413, 20))
constexpr int MAXL = 8, MAXH = 1024;   // the policy: layers, widest layer
constexpr int NBODY = NL + 2;          // poses: the links, the cube, the goal
constexpr unsigned MAGIC = 0x494A5557u, VERSION = 1u;
constexpr float NORM_EPS = 1.0e-2f;    // MMP_PPO.cu's NORM_EPS (rsl_rl's EmpiricalNormalization)

// ------------------------------------------------------------------------------------------------- the arrays
// tds_bake's batch arrays (Batch: zero, then the default control, params and state)
struct Physics {
  float state[TDS_DIM_STATE * N], control[TDS_DIM_CONTROL * N], contacts[TDS_DIM_CONTACTS * N],
      impulses[TDS_DIM_IMPULSES * N], params[TDS_DIM_PARAMS * N], rows[TDS_DIM_ROWS * N];
  float next_state[TDS_DIM_STATE * N], impulses_next[TDS_DIM_IMPULSES * N];
  float scratch[256];  // (the CPU kernels take a scratch pointer and use none)
};

// hand_task_create's allocations (each zeroed), N = 1, and HandEnv's obs, reward, done, time_out, actions
struct TaskArrays {
  float tilt[4 * N], grav[3 * N], kp[NJ * N], kd[NJ * N], bias[NJ * N], fric[NH * N], chalf[N], ccom[3 * N],
      mass_ratio[N], size_ratio[N], fric_ratio[N], kp_ratio[N], kd_ratio[N];
  float act[NJ * N], prev_act[NJ * N], proc[NJ * N], c1[NJ * N], c2[NJ * N], tau[NJ * N], qd_before[NJ * N],
      jerk_prev[NJ * N];
  int hf_age[N], ep_len[N], last_term[N];
  float goal[4 * N], ori_err[N];
  int hold[N], gtimer[N], greach[N], inwin[N], wtimer[N], rwtimer[N], rhold[N], rhold_snap[N], within[N];
  float cage[N], pert_dir[3 * N], pert_vel[6 * N], pert_left[N], hist[3 * NFEAT * N], rew_sum[NR * N],
      met_sum[NM * N], met_cnt[N], ep_ret[N], ep_steps[N], force[NH * N];
  int pushes[N], sc_mask[N];
  float log[K * T * L_N], istats[K * ISN], ring[2 * RING];
  int ring_head[1], term_count[NT];
  double cur[C_NUM];
  unsigned long long counter[1];
  unsigned iter[1];
  float obs[N * OBS_ROW], reward[N];
  uint8_t done[N], time_out[N], mask[N];
  float actions[N * ACT_ROW];
};

struct Counters {
  int episodes, drops, timeouts, last_goals, goals_total;
  long long steps_total;
};

alignas(16) uint8_t g_data[WUJI_DATA_MAX];
Model g_model;
Hull g_hulls[NH];
float g_P[NPARAM], g_params_play[NPARAM], g_params_train[NPARAM];
float g_state0[TDS_DIM_STATE], g_control0[TDS_DIM_CONTROL], g_tparams0[TDS_DIM_PARAMS];
const float *g_mean, *g_std, *g_W[MAXL], *g_b[MAXL];
int g_nlayers, g_sizes[MAXL + 1];
bool g_loaded = false, g_ready = false, g_train = false;
Physics g_ph;
TaskArrays g_t;
Buf g_B;
Counters g_c;
float g_poses[NBODY * 7];
float g_x[MAXH], g_h[2][MAXH];
alignas(16) char g_scratch[256];  // (names passed from JavaScript, and wuji_array's outputs)

struct WujiCpuPick {
  bool active = false;
  float target[3] = {};
  float local_a[3] = {};
  float hertz = 14.0f;
  float damping_ratio = 1.0f;
  float max_force = 3.5f;
};
WujiCpuPick g_pick;

void apply_cube_pick_substep() {
  if (!g_pick.active) return;
  const Model* M = &g_model;
  const Buf& B = g_B;
  const V3 mo = vload(M->mount_pos);
  const Q4 tilt = Q4{B.tilt[0], B.tilt[N], B.tilt[2 * N], B.tilt[3 * N]};
  const M3 Rt = qmat(tilt);
  const Cube cb = cube_state(M, B, 0);
  const M3 Rc = qmat(cb.q);
  const V3 c_com = v3(S(B, M->row_cq + 4, 0), S(B, M->row_cq + 5, 0), S(B, M->row_cq + 6, 0));
  V3 w = v3(S(B, M->row_cqd + 0, 0), S(B, M->row_cqd + 1, 0), S(B, M->row_cqd + 2, 0));
  V3 v = v3(S(B, M->row_cqd + 3, 0), S(B, M->row_cqd + 4, 0), S(B, M->row_cqd + 5, 0));

  const V3 tgt_w = v3(g_pick.target[0], g_pick.target[1], g_pick.target[2]);
  const V3 tgt_H = mo + mulT(Rt, tgt_w - mo);
  const V3 p_a = cb.c + mul(Rc, v3(g_pick.local_a[0], g_pick.local_a[1], g_pick.local_a[2]));
  const V3 r = p_a - c_com;

  const float m = fmaxf(1e-3f, M->cube_mass * B.mass_ratio[0]);
  const float ch = fmaxf(1e-3f, B.chalf[0]);
  const float invM = 1.0f / m;
  const float invI = 1.5f / (m * ch * ch);
  const float h = M->h;
  const float omega = 6.2831853f * fminf(g_pick.hertz, 0.25f / h);
  const float a1 = 2.0f * g_pick.damping_ratio + h * omega;
  const float a2 = h * omega * a1;
  const float massScale = a2 / (1.0f + a2);
  const float biasRate = omega / a1;
  const float maxImp = g_pick.max_force * h;

  const V3 err = tgt_H - p_a;
  for (int k = 0; k < 3; ++k) {
    const V3 n = v3(k == 0 ? 1.0f : 0.0f, k == 1 ? 1.0f : 0.0f, k == 2 ? 1.0f : 0.0f);
    const V3 rn = cross(r, n);
    const float kEff = invM + invI * dot(rn, rn);
    const float jv = dot(v, n) + dot(w, rn);
    const float ek = (k == 0) ? err.x : (k == 1 ? err.y : err.z);
    float dImp = massScale * (biasRate * ek - jv) / kEff;
    dImp = fminf(fmaxf(dImp, -maxImp), maxImp);
    v = v + n * (dImp * invM);
    w = w + rn * (dImp * invI);
  }
  B.state[size_t(M->row_cqd + 0) * N] = w.x;
  B.state[size_t(M->row_cqd + 1) * N] = w.y;
  B.state[size_t(M->row_cqd + 2) * N] = w.z;
  B.state[size_t(M->row_cqd + 3) * N] = v.x;
  B.state[size_t(M->row_cqd + 4) * N] = v.y;
  B.state[size_t(M->row_cqd + 5) * N] = v.z;
}

// ------------------------------------------------------------------------------------------------- launches
// A kernel launch: grid x block threads, run one after another; threads at or past `active` (the worlds, or
// k_collide's NH x N (collider, world) pairs) are skipped, as their kernel returns at once (k_post1's run without
// writing anything).
template <class F>
void launch(int grid, int block, int active, F&& kernel) {
  gridDim = WujiDim3{unsigned(grid), 1u, 1u};
  blockDim = WujiDim3{unsigned(block), 1u, 1u};
  for (int b = 0; b < grid; ++b) {
    blockIdx = WujiDim3{unsigned(b), 0u, 0u};
    for (int t = 0; t < block; ++t) {
      if (b * block + t >= active) return;
      threadIdx = WujiDim3{unsigned(t), 0u, 0u};
      kernel();
    }
  }
}
int nblocks(int n, int b) { return (n + b - 1) / b; }

// hand_task.cu's host entry points, as hand_env.py calls them
void task_init() { launch(nblocks(N, 64), 64, N, [] { k_startup(&g_model, g_P, g_B); }); }
void task_reset_mask(unsigned long long salt) {
  launch(nblocks(N, 64), 64, N, [salt] { k_reset_mask(&g_model, g_P, g_B, g_t.mask, salt); });
}
void task_pre() { launch(nblocks(N, 128), 128, N, [] { k_pre(&g_model, g_P, g_B); }); }
void task_collide() { launch(nblocks(NH * N, 64), 64, NH * N, [] { k_collide(&g_model, g_hulls, g_P, g_B); }); }
void task_substep(int first) {
  launch(nblocks(N, 64), 64, N, [first] { k_substep(&g_model, g_hulls, g_P, g_B, first); });
}
void task_post(int t) {
  launch(nblocks(N, 64), 64, N, [t] { k_post1(&g_model, g_P, g_B, t); });
  launch(1, 1, 1, [t] { k_cur(g_P, g_B, t); });
  launch(nblocks(N, 64), 64, N, [] { k_post2(&g_model, g_P, g_B); });
}

// hand_tds.Physics: prepare(), substep() (Batch: launch "step", copy impulses <- impulses_next, state <- next_state)
void phys_prepare() {
  Physics& p = g_ph;
  const float* in[4] = {p.state, p.control, p.contacts, p.params};
  float* out[1] = {p.rows};
  wuji_tds_kernel_prepare_0_float(0, N, N, in, out, p.scratch, 1);
}
void phys_substep() {
  Physics& p = g_ph;
  const float* in[6] = {p.state, p.control, p.contacts, p.rows, p.impulses, p.params};
  float* out[2] = {p.next_state, p.impulses_next};
  wuji_tds_kernel_step_0_float(0, N, N, in, out, p.scratch, 1);
  memcpy(p.impulses, p.impulses_next, sizeof(p.impulses));
  memcpy(p.state, p.next_state, sizeof(p.state));
}

// HandEnv.enqueue_step(t)
void enqueue_step(int t) {
  task_pre();
  for (int d = 0; d < g_model.decimation; ++d) {
    task_collide();
    phys_prepare();
    for (int k = 0; k < g_model.substeps; ++k) {
      task_substep(k == 0 ? 1 : 0);
      apply_cube_pick_substep();
      phys_substep();
    }
  }
  task_post(t);
}

// ------------------------------------------------------------------------------------------------- the policy
// MMP_PPO's act() in evaluation (deterministic): the actor's inputs normalized (k_obs_in), its layers (y = x W + b,
// ELU on the hidden ones: k_bias_elu's elu(h + b), elu(x) = x > 0 ? x : expm1f(x)), and k_act's actions: the means
// (the output layer's first NJ columns; deterministic, so mu + std * 0), zeros after them in the env's action row.
void policy_act() {
  const float* o = g_t.obs;  // (world 0's row: the actor's OA observations first)
  const int n0 = g_sizes[0];
  for (int k = 0; k < n0; ++k) g_x[k] = (o[k] - g_mean[k]) / (g_std[k] + NORM_EPS);
  const float* in = g_x;
  float* out = g_h[0];
  for (int l = 0; l < g_nlayers; ++l) {
    const int ni = g_sizes[l], no = g_sizes[l + 1];
    const bool last = l == g_nlayers - 1;
    const int nout = last ? NJ : no;  // (the output layer: only the means)
    const float* W = g_W[l];
    const float* b = g_b[l];
    for (int j = 0; j < nout; ++j) {
      const float* w = W + size_t(j) * ni;
      float s = 0.0f;
      for (int k = 0; k < ni; ++k) s += in[k] * w[k];
      const float h = s + b[j];
      out[j] = last ? h : (h > 0.0f ? h : expm1f(h));
    }
    in = out;
    out = (out == g_h[0]) ? g_h[1] : g_h[0];
  }
  for (int j = 0; j < ACT_ROW; ++j) g_t.actions[j] = j < NJ ? in[j] : 0.0f;
}

// ------------------------------------------------------------------------------------------------- set up
void bind_buf() {
  Buf& B = g_B;
  TaskArrays& a = g_t;
  B = Buf{};
  B.N = N; B.T = T; B.AR = ACT_ROW; B.OR = OBS_ROW; B.K = K;
  B.state = g_ph.state; B.control = g_ph.control; B.contacts = g_ph.contacts; B.impulses = g_ph.impulses;
  B.params = g_ph.params;
  B.obs = a.obs; B.reward = a.reward; B.done = a.done; B.time_out = a.time_out; B.actions = a.actions;
#define P(name) B.name = a.name
  P(tilt); P(grav); P(kp); P(kd); P(bias); P(fric); P(chalf); P(ccom); P(mass_ratio); P(size_ratio); P(fric_ratio);
  P(kp_ratio); P(kd_ratio); P(act); P(prev_act); P(proc); P(c1); P(c2); P(tau); P(qd_before); P(jerk_prev);
  P(hf_age); P(ep_len); P(last_term); P(goal); P(ori_err); P(hold); P(gtimer); P(greach); P(inwin); P(wtimer);
  P(rwtimer); P(rhold); P(rhold_snap); P(within); P(cage); P(pert_dir); P(pert_vel); P(pert_left); P(hist);
  P(rew_sum); P(met_sum); P(met_cnt); P(ep_ret); P(ep_steps); P(force); P(pushes); P(sc_mask); P(log); P(istats);
  P(ring); P(ring_head); P(term_count); P(cur); P(counter); P(iter);
#undef P
  B.ppo_stats = nullptr;
}

// HandEnv(1, seed, params) (the batch's arrays, hand_task_create, hand_task_init), then eval.py's reset of the
// world (hand_task_reset_mask with salt) unless salt < 0
void reset(unsigned seed_lo, unsigned seed_hi, long long salt) {
  memset(&g_ph, 0, sizeof(g_ph));
  memset(&g_t, 0, sizeof(g_t));
  memcpy(g_ph.state, g_state0, sizeof(g_state0));
  memcpy(g_ph.control, g_control0, sizeof(g_control0));
  memcpy(g_ph.params, g_tparams0, sizeof(g_tparams0));
  g_model.seed_lo = seed_lo;
  g_model.seed_hi = seed_hi;
  bind_buf();
  g_t.cur[0] = 0.0;
  g_t.cur[1] = double(g_P[p_cur_min_scale]);
  task_init();
  if (g_train) g_t.cur[C_ADAPT] = 1.0;  // (eval.py's TRAIN config: adaptive_one, disturbances at full strength)
  if (salt >= 0) {
    g_t.mask[0] = 1;
    task_reset_mask((unsigned long long)salt);
  }
  g_c = Counters{};
  g_pick.active = false;
  g_ready = true;
}

int load(int bytes) {
  g_loaded = g_ready = false;
  if (bytes < 4 * 73 || bytes > WUJI_DATA_MAX) return -1;
  uint32_t h[73];
  memcpy(h, g_data, sizeof(h));
  if (h[0] != MAGIC || h[1] != VERSION) return -2;
  if (h[3] != sizeof(Model) || h[4] != sizeof(Hull) || h[5] != NH || h[6] != NPARAM) return -3;
  if (h[7] != TDS_DIM_STATE || h[8] != TDS_DIM_CONTROL || h[9] != TDS_DIM_CONTACTS || h[10] != TDS_DIM_IMPULSES ||
      h[11] != TDS_DIM_PARAMS || h[12] != TDS_DIM_ROWS)
    return -4;
  const int nl = int(h[13]);
  if (nl < 1 || nl > MAXL) return -5;
  for (int l = 0; l <= nl; ++l) {
    g_sizes[l] = int(h[14 + l]);
    if (g_sizes[l] < 1 || g_sizes[l] > MAXH) return -5;
  }
  if (g_sizes[0] != OA || g_sizes[nl] != 2 * NJ) return -5;
  const uint32_t* sec = h + 23;  // (offset, bytes) pairs
  auto section = [&](int k, size_t want) -> const uint8_t* {
    const uint32_t off = sec[2 * k], n = sec[2 * k + 1];
    if (n != want || off % 16 || size_t(off) + n > size_t(bytes)) return nullptr;
    return g_data + off;
  };
  const uint8_t* m = section(0, sizeof(Model));
  const uint8_t* hl = section(1, NH * sizeof(Hull));
  const uint8_t* pp = section(2, NPARAM * 4);
  const uint8_t* pt = section(3, NPARAM * 4);
  const uint8_t* s0 = section(4, TDS_DIM_STATE * 4);
  const uint8_t* c0 = section(5, TDS_DIM_CONTROL * 4);
  const uint8_t* t0 = section(6, TDS_DIM_PARAMS * 4);
  const uint8_t* mu = section(7, size_t(OA) * 4);
  const uint8_t* sd = section(8, size_t(OA) * 4);
  if (!m || !hl || !pp || !pt || !s0 || !c0 || !t0 || !mu || !sd) return -6;
  for (int l = 0; l < nl; ++l) {
    const uint8_t* W = section(9 + 2 * l, size_t(g_sizes[l]) * g_sizes[l + 1] * 4);
    const uint8_t* b = section(10 + 2 * l, size_t(g_sizes[l + 1]) * 4);
    if (!W || !b) return -7;
    g_W[l] = reinterpret_cast<const float*>(W);
    g_b[l] = reinterpret_cast<const float*>(b);
  }
  g_nlayers = nl;
  memcpy(&g_model, m, sizeof(Model));
  memcpy(g_hulls, hl, sizeof(g_hulls));
  memcpy(g_params_play, pp, sizeof(g_params_play));
  memcpy(g_params_train, pt, sizeof(g_params_train));
  memcpy(g_P, g_params_play, sizeof(g_P));
  memcpy(g_state0, s0, sizeof(g_state0));
  memcpy(g_control0, c0, sizeof(g_control0));
  memcpy(g_tparams0, t0, sizeof(g_tparams0));
  g_mean = reinterpret_cast<const float*>(mu);
  g_std = reinterpret_cast<const float*>(sd);
  if (g_model.N != N || g_model.P != SP) return -8;
  g_loaded = true;
  return 1;
}

// ------------------------------------------------------------------------------------------------- poses
// render.py's Scene.update: the links' poses from the joints (fk_all, the hand's frame), the hand tilted by the
// world's reset pitch about the mount; the cube's centre and orientation tilted the same way; the goal (the cube's
// target orientation) 0.105 m above the cube
void store_pose(float* o, V3 p, Q4 q) {
  o[0] = p.x; o[1] = p.y; o[2] = p.z;
  o[3] = q.x; o[4] = q.y; o[5] = q.z; o[6] = q.w;
}
void compute_poses() {
  const Model* M = &g_model;
  const Buf& B = g_B;
  float q[NJ];
  for (int j = 0; j < NJ; ++j) q[j] = S(B, M->row_q + j, 0);
  V3 P[NL];
  M3 R[NL];
  fk_all(M, q, P, R);
  const Q4 tilt = Q4{B.tilt[0], B.tilt[N], B.tilt[2 * N], B.tilt[3 * N]};
  const M3 Rt = qmat(tilt);
  const V3 mo = vload(M->mount_pos);
  for (int l = 0; l < NL; ++l) store_pose(g_poses + 7 * l, mo + mul(Rt, P[l] - mo), mat_quat(mul(Rt, R[l])));
  const Cube cb = cube_state(M, B, 0);
  const V3 c = mo + mul(Rt, cb.c - mo);
  store_pose(g_poses + 7 * NL, c, qmul(tilt, cb.q));
  const Q4 goal = Q4{B.goal[0], B.goal[N], B.goal[2 * N], B.goal[3 * N]};
  store_pose(g_poses + 7 * (NL + 1), c + v3(0.0f, 0.0f, 0.105f), qmul(tilt, goal));
}

// ------------------------------------------------------------------------------------------------- arrays by name
struct Arr {
  const char* name;
  void* ptr;
  int count, dtype;  // dtype: 0 float, 1 int32, 2 uint8, 3 double, 4 uint64 (hand_task_array's)
};
#define AF(x) {#x, g_t.x, int(sizeof(g_t.x) / 4), 0}
#define AI(x) {#x, g_t.x, int(sizeof(g_t.x) / 4), 1}
#define AP(x) {#x, g_ph.x, int(sizeof(g_ph.x) / 4), 0}
const Arr kArrays[] = {
    AP(state), AP(control), AP(contacts), AP(impulses), AP(params), AP(rows),
    AF(tilt), AF(grav), AF(kp), AF(kd), AF(bias), AF(fric), AF(chalf), AF(ccom), AF(mass_ratio), AF(size_ratio),
    AF(fric_ratio), AF(kp_ratio), AF(kd_ratio), AF(act), AF(prev_act), AF(proc), AF(c1), AF(c2), AF(tau),
    AF(qd_before), AF(jerk_prev), AI(hf_age), AI(ep_len), AI(last_term), AF(goal), AF(ori_err), AI(hold),
    AI(gtimer), AI(greach), AI(inwin), AI(wtimer), AI(rwtimer), AI(rhold), AI(rhold_snap), AI(within), AF(cage),
    AF(pert_dir), AF(pert_vel), AF(pert_left), AF(hist), AF(rew_sum), AF(met_sum), AF(met_cnt), AF(ep_ret),
    AF(ep_steps), AF(force), AI(pushes), AI(sc_mask), AF(log), AF(istats), AF(ring), AI(ring_head), AI(term_count),
    {"cur", g_t.cur, C_NUM, 3}, {"counter", g_t.counter, 1, 4}, {"iter", g_t.iter, 1, 1},
    AF(obs), AF(reward), {"done", g_t.done, N, 2}, {"time_out", g_t.time_out, N, 2}, AF(actions),
};
#undef AF
#undef AI
#undef AP

bool streq(const char* a, const char* b) {
  while (*a && *a == *b) ++a, ++b;
  return *a == *b;
}

}  // namespace

// ================================================================================================== the C API
extern "C" {

WUJI_API uint8_t* wuji_data_buffer(void) { return g_data; }
WUJI_API int wuji_data_capacity(void) { return WUJI_DATA_MAX; }
WUJI_API char* wuji_scratch(void) { return g_scratch; }
WUJI_API int wuji_load(int bytes) { return load(bytes); }

WUJI_API int wuji_reset(unsigned seed, int salt) {
  if (!g_loaded) return 0;
  reset(seed, 0u, salt);
  return 1;
}
WUJI_API int wuji_reset64(unsigned seed_lo, unsigned seed_hi, int salt) {
  if (!g_loaded) return 0;
  reset(seed_lo, seed_hi, salt);
  return 1;
}

WUJI_API int wuji_act(void) {
  if (!g_ready) return 0;
  policy_act();
  return 1;
}

WUJI_API int wuji_env_step(void) {
  if (!g_ready) return 0;
  const int prev = g_t.greach[0];
  enqueue_step(0);
  const bool done = g_t.done[0] != 0, to = g_t.time_out[0] != 0;
  int flags = 0;
  if (done) {
    g_c.episodes += 1;
    g_c.last_goals = prev;
    if (to) g_c.timeouts += 1;
    else g_c.drops += 1;
    flags |= WUJI_DONE | (to ? WUJI_TIME_OUT : WUJI_DROPPED);
  } else if (g_t.greach[0] > prev) {
    g_c.goals_total += g_t.greach[0] - prev;
    flags |= WUJI_GOAL;
  }
  g_c.steps_total += 1;
  return flags | 1;
}

WUJI_API int wuji_step(void) {
  if (!wuji_act()) return 0;
  return wuji_env_step();
}

WUJI_API int wuji_steps(int n) {
  int all = 0;
  for (int k = 0; k < n; ++k) all |= wuji_step();
  return all;
}

WUJI_API const float* wuji_poses(void) {
  if (g_ready) compute_poses();
  return g_poses;
}
WUJI_API int wuji_num_bodies(void) { return NBODY; }
WUJI_API int wuji_num_links(void) { return NL; }
WUJI_API float wuji_cube_half(void) { return g_t.chalf[0]; }
WUJI_API float wuji_pitch(void) { return 2.0f * atan2f(g_t.tilt[1], g_t.tilt[3]); }
WUJI_API float wuji_ori_error(void) { return g_t.ori_err[0]; }

WUJI_API int wuji_goals(void) { return g_t.greach[0]; }
WUJI_API int wuji_goals_total(void) { return g_c.goals_total; }
WUJI_API int wuji_last_episode_goals(void) { return g_c.last_goals; }
WUJI_API int wuji_episode_steps(void) { return g_t.ep_len[0]; }
WUJI_API float wuji_episode_time(void) { return float(g_t.ep_len[0]) * g_model.step_dt; }
WUJI_API float wuji_step_dt(void) { return g_model.step_dt; }
WUJI_API int wuji_episodes(void) { return g_c.episodes; }
WUJI_API int wuji_drops(void) { return g_c.drops; }
WUJI_API int wuji_timeouts(void) { return g_c.timeouts; }
WUJI_API double wuji_steps_total(void) { return double(g_c.steps_total); }
WUJI_API int wuji_episode_length(void) { return int(g_P[p_episode_steps]); }

WUJI_API float* wuji_obs(void) { return g_t.obs; }
WUJI_API float* wuji_actions(void) { return g_t.actions; }
WUJI_API float* wuji_state(void) { return g_ph.state; }
WUJI_API float* wuji_params(void) { return g_P; }
WUJI_API int wuji_num_params(void) { return NPARAM; }
WUJI_API const char* wuji_param_name(int k) { return k >= 0 && k < NPARAM ? kParamNames[k] : nullptr; }
WUJI_API int wuji_param_index(const char* name) {
  for (int k = 0; k < NPARAM; ++k)
    if (streq(kParamNames[k], name)) return k;
  return -1;
}
// eval.py's configs: 0 PLAY (the default), 1 TRAIN (domain randomization, noise, injections, disturbances at full
// strength: adaptive_one); takes effect at the next reset
WUJI_API int wuji_use_params(int train) {
  memcpy(g_P, train ? g_params_train : g_params_play, sizeof(g_P));
  g_train = train != 0;
  return 1;
}
WUJI_API const void* wuji_model(void) { return &g_model; }

// a task or physics array by name (hand_task_array's names, and the physics arrays'): its pointer, element count and
// type (0 float, 1 int32, 2 uint8, 3 double, 4 uint64); 0 if there is none
WUJI_API void* wuji_array(const char* name, int* count, int* dtype) {
  for (const Arr& a : kArrays) {
    if (streq(a.name, name)) {
      if (count) *count = a.count;
      if (dtype) *dtype = a.dtype;
      return a.ptr;
    }
  }
  return nullptr;
}
WUJI_API int wuji_num_arrays(void) { return int(sizeof(kArrays) / sizeof(kArrays[0])); }
WUJI_API const char* wuji_array_name(int k) {
  return k >= 0 && k < wuji_num_arrays() ? kArrays[k].name : nullptr;
}

// the pieces of a step, for checks: the policy (wuji_act), then hand_task's and tds_bake's kernels one by one
WUJI_API void wuji_k_pre(void) { task_pre(); }
WUJI_API void wuji_k_collide(void) { task_collide(); }
WUJI_API void wuji_k_prepare(void) { phys_prepare(); }
WUJI_API void wuji_k_substep(int first) { task_substep(first); }
WUJI_API void wuji_k_step(void) { phys_substep(); }
WUJI_API void wuji_k_post(void) { task_post(0); }

WUJI_API void wuji_set_pick(const float target[3], const float local_a[3], float hertz, float damping_ratio,
                            float max_force) {
  if (!g_ready || !target || !local_a) return;
  g_pick.active = true;
  for (int k = 0; k < 3; ++k) {
    g_pick.target[k] = target[k];
    g_pick.local_a[k] = local_a[k];
  }
  g_pick.hertz = hertz;
  g_pick.damping_ratio = damping_ratio;
  g_pick.max_force = max_force;
}

WUJI_API void wuji_clear_pick(void) { g_pick.active = false; }

WUJI_API int wuji_pick_anchor(float out_world_a[3]) {
  if (!g_ready || !g_pick.active || !out_world_a) return 0;
  const Model* M = &g_model;
  const Buf& B = g_B;
  const V3 mo = vload(M->mount_pos);
  const Q4 tilt = Q4{B.tilt[0], B.tilt[N], B.tilt[2 * N], B.tilt[3 * N]};
  const M3 Rt = qmat(tilt);
  const Cube cb = cube_state(M, B, 0);
  const M3 Rc = qmat(cb.q);
  const V3 p_a = cb.c + mul(Rc, v3(g_pick.local_a[0], g_pick.local_a[1], g_pick.local_a[2]));
  const V3 pw = mo + mul(Rt, p_a - mo);
  out_world_a[0] = pw.x;
  out_world_a[1] = pw.y;
  out_world_a[2] = pw.z;
  return 1;
}

}  // extern "C"
