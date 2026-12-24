// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The environment: one kernel does a control step of every world: action -> PD targets, the physics substeps, clock and
// reference, reward, termination, reset (reference state initialization) and the next observation.
// Levels of detail: 0 coarse; 1, 2 without self-collisions; 3 the original's full contact model: k_step looks for
// self-contacts, joint limits and falls in every substep and stops the worlds that have one; k_exact finishes them.
#include "mimic_task.h"
#include "mimic_exact.h"
#include <cstdio>

namespace {
constexpr int EXACT_BLOCKS = 512;

template <int LOD>
FN void physics(Trunk& t, Limb& l, const Target& tg, int lane, bool& fell, bool& stop, int& at) {
  if constexpr (LOD == 0) {  // coarse: 4 substeps, the contacts in the metric of the integration
    #pragma unroll 1
    for (int s = 0; s < 4; ++s) substep<false, 0, 6, false>(t, l, tg, lane, 1.0f / 120.0f, s == 3, fell, nullptr);
  } else if constexpr (LOD == 1) {  // MuJoCo's step but for the coupling of two standing feet
    #pragma unroll 1
    for (int s = 0; s < 8; ++s) substep<true, 0, 8, false>(t, l, tg, lane, 1.0f / 240.0f, s == 7, fell, nullptr);
  } else if constexpr (LOD == 2) {
    #pragma unroll 1
    for (int s = 0; s < 8; ++s) substep<true, 3, 12, false>(t, l, tg, lane, 1.0f / 240.0f, s == 7, fell, nullptr);
  } else {
    #pragma unroll 1
    for (int s = 0; s < 8; ++s) {
      if (!stop) at = s;
      substep<true, 3, 12, false, true>(t, l, tg, lane, 1.0f / 240.0f, s == 7, fell, nullptr, &stop);
    }
  }
}
template <int LOD>
__global__ void __launch_bounds__(128) k_step(const MimicEnv E, float* __restrict__ eval) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x, world = i >> 2, k = i & 3, lane = threadIdx.x & 31;
  const int wr = min(world, E.n - 1);  // (threads past the last world only keep the shuffles whole)
  Trunk t; Limb l; Meta m;
  load_state(E.state + size_t(wr) * SD, k, t, l, m);
  const Target tg = targets(E.action + size_t(wr) * MIMIC_ACT_ROW, k);
  bool fell = false, stop = false;
  int at = 0;
  physics<LOD>(t, l, tg, lane, fell, stop, at);
  if (LOD == 3 && stop) {  // k_exact goes on from substep `at`
    if (world < E.n) {
      store_state(E.state + size_t(world) * SD, k, t, l, m);
      if (k == 0) E.list[4 + atomicAdd(E.list, 1)] = world | at << 27;
    }
    return;
  }
  finish(E, eval, tg, t, l, m, fell, world, k, lane);
}

// The worlds that k_step stopped, a block each: the rest of their control step in the full contact model.
__global__ void k_exact(const MimicEnv E, float* __restrict__ eval) {
  __shared__ World w;
  const int tid = threadIdx.x, k = tid & 3;
  const Tri T = triangle(tid);
  #pragma unroll 1
  for (int e = blockIdx.x; e < E.list[0]; e += gridDim.x) {
    const int entry = E.list[4 + e], world = entry & 0x7ffffff;
    Trunk t; Limb l; Meta m;
    load_state(E.state + size_t(world) * SD, k, t, l, m);
    const Target tg = targets(E.action + size_t(world) * MIMIC_ACT_ROW, k);
    bool fell = false;
    __syncthreads();
    #pragma unroll 1
    for (int s = int(uint32_t(entry) >> 27); s < 8; ++s) substep_exact<20, false>(w, t, l, tg, tid, T, 1.0f / 240.0f, s == 7, fell, nullptr);
    if (tid < 32) finish(E, eval, tg, t, l, m, fell, tid < 4 ? world : E.n, k, tid);
    __syncthreads();
  }
}
__global__ void k_listed(int* list) { list[1] += list[0]; list[2] += 1; list[3] = max(list[3], list[0]); list[0] = 0; }

// every world to a random instant of the motion; stagger: random ages, so that the time limits do not arrive together
__global__ void k_reset(float* __restrict__ state, float* __restrict__ obs, float* __restrict__ eval, MimicTables T, int n, uint32_t seed, int stagger) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x, world = i >> 2, k = i & 3;
  if (world >= n) return;
  Trunk t; Limb l; Meta m;
  const uint32_t h = mix(mix(uint32_t(world) * 0x9e3779b9u ^ seed) + 0x632be5abu);
  const int p = int((uint64_t(h) * uint32_t(T.nbin)) >> 32);
  load_state(T.state + size_t(p) * SD, k, t, l, m);
  m = {p, stagger ? int((uint64_t(mix(h + 77u)) * MIMIC_EP_STEPS) >> 32) : 0, 0, int(h >> 4)};
  store_state(state + size_t(world) * SD, k, t, l, m);
  observe(obs + size_t(world) * OBS, t, l, kinematics(t, l, k), m, k, T);
  if (eval) eval[size_t(world) * 4 + k] = 0.0f;
}
// (tests) the observations of the states as they are
__global__ void k_observe(const float* __restrict__ state, float* __restrict__ obs, MimicTables T, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x, world = i >> 2, k = i & 3;
  if (world >= n) return;
  Trunk t; Limb l; Meta m;
  load_state(state + size_t(world) * SD, k, t, l, m);
  observe(obs + size_t(world) * OBS, t, l, kinematics(t, l, k), m, k, T);
}
}  // namespace

extern "C" int mimic_step(const MimicEnv* e, int lod, int eval, void* stream) {
  const cudaStream_t st = cudaStream_t(stream);
  const int blocks = (e->n * 4 + 127) / 128;
  float* ev = eval ? e->eval : nullptr;
  if (lod == 0) k_step<0><<<blocks, 128, 0, st>>>(*e, ev);
  else if (lod == 1) k_step<1><<<blocks, 128, 0, st>>>(*e, ev);
  else if (lod == 2) k_step<2><<<blocks, 128, 0, st>>>(*e, ev);
  else {
    k_step<3><<<blocks, 128, 0, st>>>(*e, ev);
    k_exact<<<EXACT_BLOCKS, TH, 0, st>>>(*e, ev);
    k_listed<<<1, 1, 0, st>>>(e->list);
  }
  return cudaGetLastError();
}
extern "C" int mimic_reset(const MimicEnv* e, unsigned seed, int stagger, int eval, void* stream) {
  k_reset<<<(e->n * 4 + 127) / 128, 128, 0, cudaStream_t(stream)>>>(e->state, e->obs, eval ? e->eval : nullptr, e->tab, e->n, seed, stagger);
  return cudaGetLastError();
}
extern "C" int mimic_observe(const MimicEnv* e, void* stream) {
  k_observe<<<(e->n * 4 + 127) / 128, 128, 0, cudaStream_t(stream)>>>(e->state, e->obs, e->tab, e->n);
  return cudaGetLastError();
}
