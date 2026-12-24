// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// train_wuji_cpp.cu
//
// Standalone PURE C++/CUDA single-CUDA-graph PPO trainer for Wuji Hand 2 in-hand cube
// reorientation (Wuji-Hand2-Reorient-v0) — ZERO Python, ZERO PyTorch at runtime!
//
// Links directly against:
//   - Unified `libmmp_ppo` (`mmp::Ppo`, HeteroscedasticGaussian std, per-step EmpiricalNorm,
//     asymmetric 207/413 actor/critic, 512-256-128 / 512-512-256-128, CUTLASS TF32/BF16)
//   - `hand_task.cu` (+ optional Kernel Factory 98075b8c convex-hull SAT narrowphase)
//   - Wuji Hand 2's baked TDS CUDA kernels (`kernels_cuda.cu`)
//
// Usage:
//   ./train_wuji_cpp <bundle_dir> [iters=100] [num_envs=8192] [bf16=1]

#include "mmp_ppo.h"
#include "wuji_bundle.h"

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#define CUDA_CK(x)                                                                              \
  do {                                                                                          \
    cudaError_t e_ = (x);                                                                       \
    if (e_ != cudaSuccess) {                                                                    \
      std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #x, __FILE__, __LINE__,              \
                   cudaGetErrorString(e_));                                                     \
      std::exit(1);                                                                             \
    }                                                                                           \
  } while (0)

// Baked TDS Wuji Hand 2 physics kernels (zero-RDC direct launches).
#define TDS_KERNELS_FLOAT 1
#include "kernels_cuda.cu"

extern "C" {
int hand_task_num_params();
int hand_task_model_size();
int hand_task_hull_size();
int hand_task_log_width();
void* hand_task_create(const void* model, const void* hulls, const float* params, int T, float* state,
                       float* control, float* contacts, float* impulses, float* tparams, float* obs, float* reward,
                       uint8_t* done, uint8_t* time_out, const float* actions, int act_row, int obs_row,
                       int log_iters);
void hand_task_destroy(void* h);
int hand_task_init(void* h, cudaStream_t st);
int hand_task_begin_iter(void* h, cudaStream_t st);
int hand_task_end_iter(void* h, cudaStream_t st);
int hand_task_set_ppo_stats(void* h, const void* stats);
int hand_task_pre(void* h, int t, cudaStream_t st);
int hand_task_collide(void* h, cudaStream_t st);
int hand_task_substep(void* h, int first, cudaStream_t st);
int hand_task_post(void* h, int t, cudaStream_t st);
int hand_task_read_ring(void* h, float* log, float* istats, unsigned* iter);
}

static std::vector<char> readBinary(const std::string& path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) {
    std::fprintf(stderr, "Failed to open %s\n", path.c_str());
    std::exit(1);
  }
  const std::streamsize sz = f.tellg();
  f.seekg(0, std::ios::beg);
  std::vector<char> buf(static_cast<size_t>(sz));
  if (!f.read(buf.data(), sz)) {
    std::fprintf(stderr, "Failed to read %s\n", path.c_str());
    std::exit(1);
  }
  return buf;
}

static void initHeteroscedasticPpo(mmp::Ppo& ppo, const MmpPpoConfig& cfg, float initStd, uint64_t seed) {
  int d[16] = {};
  mmp_ppo_dims(ppo.handle(), d);
  const int OPa = d[1], OPc = d[2], AP = d[3], AO = d[9];
  long long offs[64] = {};
  mmp_ppo_layout(ppo.handle(), offs);

  std::vector<int> actorSizes = {OPa};
  for (int i = 0; i < cfg.num_actor_hidden; ++i) actorSizes.push_back(cfg.actor_hidden[i]);
  actorSizes.push_back(AO);
  std::vector<int> criticSizes = {OPc};
  for (int i = 0; i < cfg.num_critic_hidden; ++i) criticSizes.push_back(cfg.critic_hidden[i]);
  criticSizes.push_back(1);

  std::vector<float> flat(static_cast<size_t>(ppo.num_params()), 0.0f);
  std::mt19937 rng(static_cast<uint32_t>(seed));
  auto initNet = [&](const std::vector<int>& sizes, int offBase, bool isActor) {
    const int L = static_cast<int>(sizes.size()) - 1;
    for (int l = 0; l < L; ++l) {
      const int inD = sizes[l], outD = sizes[l + 1];
      const int realIn = (l == 0) ? (isActor ? cfg.obs_actor_dim : cfg.obs_critic_dim) : inD;
      const float bound = 1.0f / std::sqrt(static_cast<float>(realIn));
      std::uniform_real_distribution<float> dist(-bound, bound);
      const long long wo = offs[offBase + 2 * l];
      const long long bo = offs[offBase + 2 * l + 1];
      const bool lastActor = isActor && (l == L - 1);
      if (lastActor) {
        // Heteroscedastic output: first AP cols = mean head, next AP cols = std head.
        for (int r = 0; r < realIn; ++r) {
          for (int c = 0; c < cfg.act_dim; ++c) {
            flat[wo + size_t(r) * outD + c] = dist(rng) * 0.1f;
            flat[wo + size_t(r) * outD + AP + c] = dist(rng) * 0.01f;
          }
        }
        for (int c = 0; c < cfg.act_dim; ++c) {
          flat[bo + c] = 0.0f;
          flat[bo + AP + c] = initStd;
        }
        for (int c = cfg.act_dim; c < AP; ++c) flat[bo + AP + c] = 1.0f;
      } else {
        for (int r = 0; r < realIn; ++r)
          for (int c = 0; c < outD; ++c) flat[wo + size_t(r) * outD + c] = dist(rng);
        for (int c = 0; c < outD; ++c) flat[bo + c] = dist(rng);
      }
    }
  };
  initNet(actorSizes, 0, true);
  initNet(criticSizes, 2 * (static_cast<int>(actorSizes.size()) - 1), false);
  ppo.set_params(flat);
}

static void launchPrepare(int N, const float* dState, const float* dControl, const float* dContacts,
                          const float* dParams, float* dRows, float* dScratch, cudaStream_t s) {
  const int blocks = (N + 63) / 64;
  tds_kernel_prepare_0_float<<<blocks, 64, 0, s>>>(N, N, dState, dControl, dContacts, dParams, dRows, dScratch, 1);
#if WUJI_PREPARE_SEGS > 1
  tds_kernel_prepare_1_float<<<blocks, 64, 0, s>>>(N, N, dState, dControl, dContacts, dParams, dRows, dScratch, 1);
#endif
}

static void launchStep(int N, const float* dState, const float* dControl, const float* dContacts,
                       const float* dRows, const float* dImpulses, const float* dParams,
                       float* dNextState, float* dImpulsesNext, float* dScratch, cudaStream_t s) {
  const int blocks = (N + 63) / 64;
  tds_kernel_step_0_float<<<blocks, 64, 0, s>>>(
      N, N, dState, dControl, dContacts, dRows, dImpulses, dParams, dNextState, dImpulsesNext, dScratch, 1);
#if WUJI_STEP_SEGS > 1
  tds_kernel_step_1_float<<<blocks, 64, 0, s>>>(
      N, N, dState, dControl, dContacts, dRows, dImpulses, dParams, dNextState, dImpulsesNext, dScratch, 1);
#endif
#if WUJI_STEP_SEGS > 2
  tds_kernel_step_2_float<<<blocks, 64, 0, s>>>(
      N, N, dState, dControl, dContacts, dRows, dImpulses, dParams, dNextState, dImpulsesNext, dScratch, 1);
#endif
}

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "Usage: %s <wuji_bundle_dir> [iters=100] [num_envs=8192] [bf16=1]\n", argv[0]);
    return 1;
  }
  const std::string bundleDir = argv[1];
  const int iters = argc > 2 ? std::atoi(argv[2]) : 100;
  const int N = argc > 3 ? std::atoi(argv[3]) : 8192;
  const int bf16 = argc > 4 ? std::atoi(argv[4]) : 1;
  constexpr int T = 40;
  constexpr int kLogEvery = 10;

  std::vector<char> modelBytes = readBinary(bundleDir + "/wuji_model.bin");
  std::vector<char> hullsBytes = readBinary(bundleDir + "/wuji_hulls.bin");
  std::vector<char> paramsBytes = readBinary(bundleDir + "/wuji_params.bin");

  if (int(modelBytes.size()) != hand_task_model_size() || int(hullsBytes.size()) != 27 * hand_task_hull_size()) {
    std::fprintf(stderr, "Bundle struct size mismatch (model %zu vs %d, hulls %zu vs %d)\n",
                 modelBytes.size(), hand_task_model_size(), hullsBytes.size(), 27 * hand_task_hull_size());
    return 1;
  }
  // Patch Model::N (first int field) to the requested num_envs.
  std::memcpy(modelBytes.data(), &N, sizeof(int));

  // Configure Wuji Hand 2 PPO matching WujiHand2ReorientPPORunnerCfg.
  MmpPpoConfig cfg = mmp_ppo_config_default();
  cfg.num_envs = N;
  cfg.num_steps_per_env = T;
  cfg.obs_actor_dim = kWujiOA;
  cfg.obs_critic_dim = kWujiOC;
  cfg.act_dim = kWujiActDim;
  cfg.num_actor_hidden = 3;
  cfg.actor_hidden[0] = 512; cfg.actor_hidden[1] = 256; cfg.actor_hidden[2] = 128;
  cfg.num_critic_hidden = 4;
  cfg.critic_hidden[0] = 512; cfg.critic_hidden[1] = 512; cfg.critic_hidden[2] = 256; cfg.critic_hidden[3] = 128;
  cfg.epochs = 4;
  cfg.minibatches = 32;
  cfg.clip_param = 0.2f;
  cfg.gamma = 0.996f;
  cfg.lam = 0.95f;
  cfg.value_loss_coef = 0.5f;
  cfg.entropy_coef = 0.001f;
  cfg.learning_rate = 1.0e-4f;
  cfg.max_grad_norm = 1.0f;
  cfg.clipped_value = 0;
  cfg.adaptive_lr = 0;
  cfg.std_mode = MMP_PPO_STD_HETEROSCEDASTIC;
  cfg.std_min = 0.2f;
  cfg.std_max = 50.0f;
  cfg.obs_norm_mode = MMP_PPO_NORM_PER_STEP;
  cfg.streams = 3;
  cfg.tf32 = 1;
  cfg.epi = 1;
  cfg.bf16 = bf16;

  const MmpPpoBufferDims bd = mmp_ppo_buffer_dims(cfg.obs_actor_dim, cfg.obs_critic_dim, cfg.act_dim);

  auto allocZero = [](size_t bytes) -> void* {
    void* p = nullptr;
    CUDA_CK(cudaMalloc(&p, bytes > 0 ? bytes : 4));
    CUDA_CK(cudaMemset(p, 0, bytes > 0 ? bytes : 4));
    return p;
  };

  const int maxScratch = kWujiPrepareScratch > kWujiStepScratch ? kWujiPrepareScratch : kWujiStepScratch;
  float* dState = static_cast<float*>(allocZero(size_t(kWujiStateDim) * N * sizeof(float)));
  float* dNextState = static_cast<float*>(allocZero(size_t(kWujiStateDim) * N * sizeof(float)));
  float* dControl = static_cast<float*>(allocZero(size_t(kWujiControlDim) * N * sizeof(float)));
  float* dContacts = static_cast<float*>(allocZero(size_t(kWujiContactsDim) * N * sizeof(float)));
  float* dTParams = static_cast<float*>(allocZero(size_t(kWujiParamsDim) * N * sizeof(float)));
  float* dRows = static_cast<float*>(allocZero(size_t(kWujiRowsDim) * N * sizeof(float)));
  float* dImpulses = static_cast<float*>(allocZero(size_t(kWujiImpulsesDim) * N * sizeof(float)));
  float* dImpulsesNext = static_cast<float*>(allocZero(size_t(kWujiImpulsesDim) * N * sizeof(float)));
  float* dScratch = static_cast<float*>(allocZero(size_t(maxScratch) * N * sizeof(float)));

  float* dObs = static_cast<float*>(allocZero(size_t(N) * bd.obs_row * sizeof(float)));
  float* dAct = static_cast<float*>(allocZero(size_t(N) * bd.act_row * sizeof(float)));
  float* dRew = static_cast<float*>(allocZero(size_t(N) * sizeof(float)));
  uint8_t* dDone = static_cast<uint8_t*>(allocZero(size_t(N)));
  uint8_t* dTo = static_cast<uint8_t*>(allocZero(size_t(N)));

  cudaStream_t stream = nullptr;
  CUDA_CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

  void* task = hand_task_create(
      modelBytes.data(), hullsBytes.data(), reinterpret_cast<const float*>(paramsBytes.data()),
      T, dState, dControl, dContacts, dImpulses, dTParams, dObs, dRew, dDone, dTo, dAct,
      bd.act_row, bd.obs_row, kLogEvery);
  if (!task) {
    std::fprintf(stderr, "hand_task_create failed\n");
    return 1;
  }

  mmp::Ppo ppo(cfg, 42ull, dObs, dRew, dDone, dTo, dAct);
  initHeteroscedasticPpo(ppo, cfg, 0.5f, 42ull);
  hand_task_set_ppo_stats(task, mmp_ppo_stats_ptr(ppo.handle()));
  if (!hand_task_init(task, stream)) {
    std::fprintf(stderr, "hand_task_init failed\n");
    return 1;
  }
  CUDA_CK(cudaStreamSynchronize(stream));

  auto enqueueIteration = [&]() {
    ppo.begin_iter(stream);
    hand_task_begin_iter(task, stream);
    for (int t = 0; t < T; ++t) {
      ppo.act(t, stream);
      hand_task_pre(task, t, stream);
      for (int dec = 0; dec < kWujiDecimation; ++dec) {
        hand_task_collide(task, stream);
        launchPrepare(N, dState, dControl, dContacts, dTParams, dRows, dScratch, stream);
        for (int k = 0; k < kWujiSubsteps; ++k) {
          hand_task_substep(task, k == 0 ? 1 : 0, stream);
          launchStep(N, dState, dControl, dContacts, dRows, dImpulses, dTParams,
                     dNextState, dImpulsesNext, dScratch, stream);
          CUDA_CK(cudaMemcpyAsync(dImpulses, dImpulsesNext, size_t(kWujiImpulsesDim) * N * sizeof(float),
                                  cudaMemcpyDeviceToDevice, stream));
          CUDA_CK(cudaMemcpyAsync(dState, dNextState, size_t(kWujiStateDim) * N * sizeof(float),
                                  cudaMemcpyDeviceToDevice, stream));
        }
      }
      hand_task_post(task, t, stream);
      ppo.process(t, stream);
    }
    ppo.returns(stream);
    ppo.update(stream);
    hand_task_end_iter(task, stream);
  };

  // Warmup iteration (eager), then capture ONE CUDA graph for the entire PPO iteration!
  enqueueIteration();
  CUDA_CK(cudaStreamSynchronize(stream));

  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  CUDA_CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  enqueueIteration();
  CUDA_CK(cudaStreamEndCapture(stream, &graph));
  CUDA_CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
  CUDA_CK(cudaGraphDestroy(graph));

  std::vector<float> hLog(size_t(kLogEvery) * T * kWujiLogWidth, 0.0f);
  std::vector<float> hIstats(size_t(kLogEvery) * kWujiIStatsWidth, 0.0f);
  unsigned iterCounter = 0;
  float stats[16] = {}, ep[4] = {};
  ppo.read(stats, ep);

  std::printf("Pure C++/CUDA Wuji Hand 2 PPO (%s, N=%d envs, T=%d, substeps=%d, points=%d):\n",
              bf16 ? "BF16" : "TF32", N, T, kWujiSubsteps, kWujiSlotPoints);
  const auto t0 = std::chrono::steady_clock::now();
  float firstRet = 0.0f, lastRet = 0.0f;
  bool haveFirst = false;

  for (int it = 1; it <= iters; ++it) {
    CUDA_CK(cudaGraphLaunch(exec, stream));
    if (it % kLogEvery == 0 || it == iters) {
      CUDA_CK(cudaStreamSynchronize(stream));
      hand_task_read_ring(task, hLog.data(), hIstats.data(), &iterCounter);
      const float* st = hIstats.data() + size_t(iterCounter % kLogEvery) * kWujiIStatsWidth;
      const float meanRet = st[1], meanLen = st[2], eps = st[3], meanStd = st[8 + 5];
      if (!haveFirst && eps > 0.0f) { firstRet = meanRet; haveFirst = true; }
      if (eps > 0.0f) lastRet = meanRet;
      std::printf("  iter %4d | ep_ret=%7.2f | ep_len=%6.1f | ring_eps=%3.0f | std=%.3f | succ_cur=%.3f\n",
                  it, meanRet, meanLen, eps, meanStd, st[4]);
    }
  }
  CUDA_CK(cudaStreamSynchronize(stream));
  const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  const double sps = double(iters) * N * T / wall;
  std::printf("DONE: %d iters (%d envs x %d steps) in %.3f s -> %.2fM env-steps/s (ep_ret %.2f -> %.2f)\n",
              iters, N, T, wall, sps * 1e-6, firstRet, lastRet);

  CUDA_CK(cudaGraphExecDestroy(exec));
  hand_task_destroy(task);
  cudaStreamDestroy(stream);
  cudaFree(dState); cudaFree(dNextState); cudaFree(dControl); cudaFree(dContacts);
  cudaFree(dTParams); cudaFree(dRows); cudaFree(dImpulses); cudaFree(dImpulsesNext);
  cudaFree(dScratch); cudaFree(dObs); cudaFree(dAct); cudaFree(dRew); cudaFree(dDone); cudaFree(dTo);
  return 0;
}
