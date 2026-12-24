// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The training loop: rollout (policy, sim + env step), returns and PPO update of one iteration as a single CUDA graph.
// The host only launches graphs; the iterations' statistics collect in a device log.
#include "mmp_ppo.h"
#include "mimic_env.h"
#include <cstdio>
#include <cstring>
#include <vector>

namespace {
constexpr int LOG_ROW = 24, LOG_CAP = 8192;  // stats[16], ep[4], rows written
__global__ void k_log(const float* stats, float* ep, float* log, int* n) {
  const int i = threadIdx.x, r = *n % LOG_CAP;
  __syncthreads();
  if (i < 16) log[r * LOG_ROW + i] = stats[i];
  else if (i < 20) { log[r * LOG_ROW + i] = ep[i - 16]; ep[i - 16] = 0.0f; }
  if (i == 0) *n = *n + 1;
}
struct Trainer {
  MmpPpoConfig cfg;
  MimicEnv env = {};
  void* ppo = nullptr;
  std::vector<void*> mem;
  std::vector<cudaGraphExec_t> graphs;
  std::vector<cudaGraph_t> templates;
  cudaStream_t st = nullptr;
  float* log = nullptr;
  int* n_log = nullptr;
  template <class T> T* alloc(size_t n) { void* p = nullptr; if (cudaMalloc(&p, n * sizeof(T)) != cudaSuccess) return nullptr; cudaMemset(p, 0, n * sizeof(T)); mem.push_back(p); return static_cast<T*>(p); }
  float* upload(const float* h, size_t n) { float* p = alloc<float>(n); if (p) cudaMemcpy(p, h, n * sizeof(float), cudaMemcpyHostToDevice); return p; }
};
bool iteration(Trainer* t, int lod, cudaStream_t st) {
  if (!mmp_ppo_begin_iter(t->ppo, st)) return false;
  for (int s = 0; s < t->cfg.num_steps_per_env; ++s) {
    if (!mmp_ppo_act(t->ppo, s, st) || mimic_step(&t->env, lod, 0, st) || !mmp_ppo_process(t->ppo, s, st)) return false;
  }
  return mmp_ppo_returns(t->ppo, st) && mmp_ppo_update(t->ppo, st);
}
}  // namespace

extern "C" {
void* mt_create(const MmpPpoConfig* c, const float* state, const float* ref, const float* pos, const float* tar, int nbin, int nsub, const float* delta, unsigned seed, const RewardCfg* rew) {
  Trainer* t = new Trainer();
  t->cfg = *c;
  const size_t n = c->num_envs;
  MimicEnv& e = t->env;
  e.n = c->num_envs; e.seed = seed;
  e.state = t->alloc<float>(n * 88); e.action = t->alloc<float>(n * MIMIC_ACT_ROW); e.obs = t->alloc<float>(n * MIMIC_OBS); e.reward = t->alloc<float>(n);
  e.done = t->alloc<uint8_t>(n); e.timeout = t->alloc<uint8_t>(n); e.eval = t->alloc<float>(n * 4);
  e.tab = {t->upload(state, size_t(nbin) * 88), t->upload(ref, size_t(nbin) * 120), t->upload(pos, size_t(nbin) * 24), t->upload(tar, size_t(nbin) * 108), nbin, 2 * nsub, {delta[0], delta[1]}};
  e.list = t->alloc<int>(n + 4); if (rew) e.rew = *rew;
  t->log = t->alloc<float>(size_t(LOG_CAP) * LOG_ROW); t->n_log = t->alloc<int>(1);
  cudaStreamCreateWithFlags(&t->st, cudaStreamNonBlocking);
  t->ppo = mmp_ppo_create_cfg(c, seed, e.obs, e.reward, e.done, e.timeout, e.action);
  if (!t->ppo || !e.obs || !t->log) { fprintf(stderr, "mt_create failed\n"); return nullptr; }
  mmp_ppo_set_activation(t->ppo, MMP_PPO_ACT_RELU);
  return t;
}
int mt_eager_eval(void* h, int lod) {
  Trainer* t = static_cast<Trainer*>(h);
  mmp_ppo_set_mode(t->ppo, 1, 0);
  const bool ok = mmp_ppo_act(t->ppo, 0, t->st) && mimic_step(&t->env, lod, 1, t->st) == 0;
  mmp_ppo_set_mode(t->ppo, 0, 1);
  return ok && cudaStreamSynchronize(t->st) == cudaSuccess;
}
void* mt_ppo(void* h) { return static_cast<Trainer*>(h)->ppo; }
const MimicEnv* mt_env(void* h) { return &static_cast<Trainer*>(h)->env; }
void* mt_stream(void* h) { return static_cast<Trainer*>(h)->st; }
int mt_reset(void* h, unsigned seed, int stagger, int eval) { Trainer* t = static_cast<Trainer*>(h); return mimic_reset(&t->env, seed, stagger, eval, t->st); }
// one iteration without a graph: the first one, which also tunes the GEMMs
int mt_eager(void* h, int lod, int n) {
  Trainer* t = static_cast<Trainer*>(h);
  for (int i = 0; i < n; ++i) {
    if (!iteration(t, lod, t->st)) return 0;
    // (the statistics' episode sums stay in mmp_ppo until the log kernel of a graph takes them)
  }
  return cudaStreamSynchronize(t->st) == cudaSuccess;
}
// captures `iters` iterations (kind 0) or `iters` deterministic evaluation steps (kind 1); returns the graph's index or -1
int mt_capture(void* h, int kind, int lod, int iters) {
  Trainer* t = static_cast<Trainer*>(h);
  float *stats = static_cast<float*>(mmp_ppo_stats_ptr(t->ppo)), *ep_dev = static_cast<float*>(mmp_ppo_ep_ptr(t->ppo));
  if (cudaStreamBeginCapture(t->st, cudaStreamCaptureModeGlobal) != cudaSuccess) return -1;
  bool ok = true;
  if (kind == 1) mmp_ppo_set_mode(t->ppo, 1, 0);
  for (int i = 0; i < iters && ok; ++i) {
    if (kind == 0) {
      ok = iteration(t, lod, t->st);
      k_log<<<1, 32, 0, t->st>>>(stats, ep_dev, t->log, t->n_log);
    } else if (kind == 1) {
      ok = mmp_ppo_act(t->ppo, 0, t->st) && mimic_step(&t->env, lod, 1, t->st) == 0;
    } else if (kind == 2) {  // (profiling: the parts alone) policy steps
      ok = mmp_ppo_act(t->ppo, i % t->cfg.num_steps_per_env, t->st);
    } else if (kind == 3) {  // env steps
      ok = mimic_step(&t->env, lod, 0, t->st) == 0;
    } else if (kind == 4) {  // reward and episode bookkeeping
      ok = mmp_ppo_process(t->ppo, i % t->cfg.num_steps_per_env, t->st);
    } else {  // returns and update
      ok = mmp_ppo_returns(t->ppo, t->st) && mmp_ppo_update(t->ppo, t->st);
    }
  }
  if (kind == 1) mmp_ppo_set_mode(t->ppo, 0, 1);
  cudaGraph_t g = nullptr;
  cudaGraphExec_t ex = nullptr;
  cudaError_t e = cudaStreamEndCapture(t->st, &g);
  if (!ok || e != cudaSuccess) { fprintf(stderr, "mt_capture: %s\n", cudaGetErrorString(e)); return -1; }
  e = cudaGraphInstantiate(&ex, g, 0);
  if (e != cudaSuccess) { fprintf(stderr, "mt_capture: instantiate: %s\n", cudaGetErrorString(e)); return -1; }
  t->graphs.push_back(ex); t->templates.push_back(g);
  return int(t->graphs.size()) - 1;
}
int mt_nodes(void* h, int g) { size_t n = 0; cudaGraphGetNodes(static_cast<Trainer*>(h)->templates[g], nullptr, &n); return int(n); }
int mt_run(void* h, int g, int times) {
  Trainer* t = static_cast<Trainer*>(h);
  for (int i = 0; i < times; ++i) { const cudaError_t e = cudaGraphLaunch(t->graphs[g], t->st); if (e) { fprintf(stderr, "mt_run: %s\n", cudaGetErrorString(e)); return 0; } }
  return 1;
}
int mt_sync(void* h) { const cudaError_t e = cudaStreamSynchronize(static_cast<Trainer*>(h)->st); if (e) fprintf(stderr, "mt_sync: %s\n", cudaGetErrorString(e)); return e == cudaSuccess; }
int mt_log(void* h, float* out, int max_rows) {  // the rows logged since the last call
  Trainer* t = static_cast<Trainer*>(h);
  int n = 0;
  if (!mt_sync(h)) return -1;
  cudaMemcpy(&n, t->n_log, sizeof(int), cudaMemcpyDeviceToHost);
  if (n > max_rows) n = max_rows;
  cudaMemcpy(out, t->log, size_t(n) * LOG_ROW * sizeof(float), cudaMemcpyDeviceToHost);
  cudaMemset(t->n_log, 0, sizeof(int));
  return n;
}
// the worlds that needed the full contact model since the last call: sum over the steps, steps, the most in one step
int mt_listed(void* h, int* out) { Trainer* t = static_cast<Trainer*>(h); return mt_sync(h) && cudaMemcpy(out, t->env.list + 1, 12, cudaMemcpyDeviceToHost) == cudaSuccess && cudaMemset(t->env.list + 1, 0, 12) == cudaSuccess; }
// the worlds of another trainer with as many envs: their states and observations
int mt_copy_env(void* dst, void* src) {
  Trainer *d = static_cast<Trainer*>(dst), *s = static_cast<Trainer*>(src);
  if (d->env.n != s->env.n || !mt_sync(src) || !mt_sync(dst)) return 0;
  const size_t n = d->env.n;
  return cudaMemcpy(d->env.state, s->env.state, n * 88 * sizeof(float), cudaMemcpyDeviceToDevice) == cudaSuccess && cudaMemcpy(d->env.obs, s->env.obs, n * MIMIC_OBS * sizeof(float), cudaMemcpyDeviceToDevice) == cudaSuccess;
}
int mt_eval_read(void* h, float* out) { Trainer* t = static_cast<Trainer*>(h); return mt_sync(h) && cudaMemcpy(out, t->env.eval, size_t(t->env.n) * 16, cudaMemcpyDeviceToHost) == cudaSuccess; }
}
