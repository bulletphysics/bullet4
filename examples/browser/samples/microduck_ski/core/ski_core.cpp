// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The skiing Microduck on the CPU, for the browser: one duck. The simulation is ski.cu's own code (gen/device.inc, taken
// out word for word by extract.py) and tds_bake's CPU kernels of the same duck; this file only runs them in ski_step's
// order, with the trained policy. No libc, own sin/cos/exp (math.cpp), no fused multiply-add: the same bits everywhere.
#include "cuda_shim.h"
#include "gen/layout.h"
#include "gen/snow.h"
#include "gen/device.inc"

#if defined(_MSC_VER) && !defined(__clang__)
#define API extern "C"
extern "C" {
#define KERNEL(name) void tds_kernel_##name##_0_float(int, int, int, const float* const*, float* const*, float*, int)
KERNEL(predict); KERNEL(articulation); KERNEL(advance); KERNEL(links);
#include "gen/hill.inc"
}
#else
#define API extern "C" __attribute__((visibility("default")))
extern "C" {
#define KERNEL(name) void tds_kernel_##name##_0_float(int, int, int, const float* const*, float* const*, float*, int)
KERNEL(predict); KERNEL(articulation); KERNEL(advance); KERNEL(links);
#pragma GCC visibility push(default)      // (the page asks for them too)
#include "gen/hill.inc"
#pragma GCC visibility pop
}
#endif

namespace {
constexpr int IN = (OBS + 3) / 4 * 4, OUT = 32, LAYERS = 4;               // (MMP_PPO: rows of whole float4s; 16 means, 16 deviations)
constexpr int SIZE[LAYERS + 1] = {IN, 256, 128, 64, OUT};
constexpr int pad(int n) { return (n + 63) / 64 * 64; }
constexpr int weights() { int n = 0; for (int l = 0; l < LAYERS; ++l) n += pad(SIZE[l] * SIZE[l + 1]) + pad(SIZE[l + 1]); return n; }
constexpr int WEIGHTS = weights();
float policy[WEIGHTS + 2 * OBS];                                          // then the observations' mean and deviation
float state[NSTATE], next_state[NSTATE], control[3 * NJ], velocity[NV], factor[NF], axis[6 * NV], links[7 * NLINK], scratch[1024];
float obs[IN], actions[OUT], reward[1], level[2], command[5], logs[NLOG], io[1 << 16];
unsigned char done[1], timeout[1];
Env env[1];
Args args() { return {1, 1, IN, OUT, state, control, velocity, factor, axis, links, obs, actions, reward, level, command, logs, done, timeout, env}; }

void run_links() { const float* in[] = {state}; float* out[] = {links}; tds_kernel_links_0_float(0, 1, 1, in, out, scratch, 1); }

void act() {
  static float a[256], b[256];
  float *x = a, *y = b;
  for (int i = 0; i < IN; ++i) x[i] = i < OBS ? (obs[i] - policy[WEIGHTS + i]) / (policy[WEIGHTS + OBS + i] + 1.0e-2f) : 0.f;
  const float* w = policy;
  for (int l = 0; l < LAYERS; ++l) {
    const int n = SIZE[l], m = SIZE[l + 1];
    const float* bias = w + pad(n * m);
    for (int j = 0; j < m; ++j) y[j] = 0.f;
    for (int i = 0; i < n; ++i) {
      const float s = x[i];
      for (int j = 0; j < m; ++j) y[j] += s * w[i * m + j];
    }
    for (int j = 0; j < m; ++j) { const float v = y[j] + bias[j]; y[j] = l == LAYERS - 1 || v > 0.f ? v : expm1f(v); }
    w = bias + pad(m);
    float* t = x; x = y; y = t;
  }
  for (int i = 0; i < NA; ++i) actions[i] = x[i];
}
}  // namespace

API float* web_policy() { return policy; }
API int web_policy_size() { return WEIGHTS; }
API int web_obs_size() { return OBS; }
API float* web_state() { return state; }
API int web_state_size() { return NSTATE; }
API float* web_links() { return links; }
API int web_links_size() { return NLINK; }
API float* web_command() { return command; }                              // steer, crouch, trick, trip, brake
API float* web_logs() { return logs; }
API float* web_obs() { return obs; }
API float* web_actions() { return actions; }
API int* web_env(int what) { return (int*)((char*)env + ski_offset(what)); }
API Env* web_env_all() { return env; }
API int web_env_bytes() { return sizeof(Env); }
API float* web_io() { return io; }

API void web_reset(unsigned start, unsigned seed, float slope, float bump, float kick, float wind, float hard) {
  for (int i = 0; i < 5; ++i) command[i] = 0;
  for (int i = 0; i < NA; ++i) actions[i] = 0;
  env->snow = {slope, bump, kick, wind, hard, seed};
  env->gravity = 5.0f; env->mu_along = 0.03f; env->mu_across = 1.5f; env->drag = 0.06f;    // (ski_env.py: set_snow)
  k_reset_all(args(), start);
  run_links();
  k_observe(args());
  for (int i = 0; i < NLOG; ++i) logs[i] = 0;
}

API void web_simulate() {                                                  // (one policy step with these actions)
  k_pre(args());
  for (int k = 0; k < SUBSTEPS; ++k) {
    const float *a[] = {state, control}, *b[] = {state, velocity};
    float *o1[] = {velocity}, *o2[] = {factor, axis}, *o3[] = {next_state, links};
    tds_kernel_predict_0_float(0, 1, 1, a, o1, scratch, 1);
    tds_kernel_articulation_0_float(0, 1, 1, a, o2, scratch, 1);
    k_contact(args());
    tds_kernel_advance_0_float(0, 1, 1, b, o3, scratch, 1);
    for (int i = 0; i < NSTATE; ++i) state[i] = next_state[i];
  }
  k_post(args());
  run_links();
  k_observe(args());
}
API void web_act() { act(); }
API void web_step() { act(); web_simulate(); }

// for the mesh: height and slopes at n places, with the ramps or without. xy at io, 3 floats each from out on
API void web_heights(const float* p5, unsigned seed, int n, const float* xy, float* out, int ramps) {
  Snow s = {p5[0], p5[1], ramps ? p5[2] : 0.f, p5[3], p5[4], seed};
  Ramps r = snow_ramps(s, n ? xy[0] : 0.f);
  for (int i = 0; i < n; ++i) {
    if (snow_cell(xy[2 * i]) != r.here.cell) r = snow_ramps(s, xy[2 * i]);
    out[3 * i] = snow_height(s, r, xy[2 * i], xy[2 * i + 1], out + 3 * i + 1, out + 3 * i + 2);
  }
}
