// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// train_microduck_cpp.cu
//
// Standalone PURE C++/CUDA single-CUDA-graph PPO trainer for MicroDuck flat walking
// (ZERO Python, ZERO PyTorch at runtime!).
//
// Links directly against:
//   - Unified `libmmp_ppo` (`mmp::Ppo`, cuBLASLt / CUTLASS BF16/TF32)
//   - MicroDuck's `task.cu` (BAM servo actuators, DR, rewards, resets, obs, + cooperative Primal Newton)
//   - MicroDuck's baked TDS split-solver CUDA kernels (`kernels_cuda.cu`)
//
// Supports all 3 physics curriculum stages (Stage 0 spheres -> Stage 1 moving-support convex hulls
// -> Stage 2 cooperative Primal Newton) with live single-CUDA-graph recapture on stage transition.
//
// Usage:
//   ./train_microduck_cpp [iters=400] [num_envs=4096] [bf16=1] [physics_stage=0]

#include "microduck_bundle.h"
#include "mmp_ppo.h"

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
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

// Exact struct layout expected by microduck_rl's task.cu (`extern "C" int run(...)`).
struct DuckArgs {
  int N, seed, iterations, collision, physics;
  float *state, *control, *distance, *impulses, *mlcp, *mem, *obs, *actions, *reward, *logs, *stage;
  unsigned char *done, *timeout;
  int* counter;
  float* inertial;
};

extern "C" {
int scratch_rows();
int run(const void* raw, int op, int t, int k, cudaStream_t stream);
#if DUCK_CURRICULUM
int newton_run(const void* raw, int k, cudaStream_t stream);
#endif
}

// Baked TDS split-solver CUDA kernels (included directly for zero-RDC direct kernel launches).
#define TDS_KERNELS_FLOAT 1
#include "kernels_cuda.cu"

__global__ void kAddCounter(int* counter, int delta) {
  if (threadIdx.x == 0 && blockIdx.x == 0) *counter += delta;
}

static void initPpoParams(mmp::Ppo& ppo, const MmpPpoConfig& cfg, uint64_t seed) {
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
      const int wCols = lastActor ? cfg.act_dim : outD;
      for (int r = 0; r < realIn; ++r)
        for (int c = 0; c < wCols; ++c) flat[wo + size_t(r) * outD + c] = dist(rng);
      for (int c = 0; c < wCols; ++c) flat[bo + c] = dist(rng);
      if (lastActor) {
        for (int c = 0; c < AP; ++c) flat[bo + AP + c] = 1.0f;  // initial std = 1.0 (rsl_rl default)
      }
    }
  };
  initNet(actorSizes, 0, true);
  initNet(criticSizes, 2 * (static_cast<int>(actorSizes.size()) - 1), false);
  ppo.set_params(flat);
}

static int stageIndexForStep(int step) {
  int idx = 0;
  for (int i = 0; i < kDuckNumStages; ++i)
    if (kDuckStageSteps[i] <= step) idx = i;
  return idx;
}

int main(int argc, char** argv) {
  const int iters = argc > 1 ? std::atoi(argv[1]) : 400;
  const int N = argc > 2 ? std::atoi(argv[2]) : 4096;
  const int bf16 = argc > 3 ? std::atoi(argv[3]) : 1;
  const int initPhysics = argc > 4 ? std::atoi(argv[4]) : 0;
  constexpr int T = 24;
  constexpr int kPgsIters = 10;
  constexpr int kCollision = 2;

  cudaStream_t stream = nullptr;
  CUDA_CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

  // Configure MicroDuck PPO matching MicroduckRlCfg (asymmetric 65/80 obs, 15 joints, 512-256-128 MLP).
  MmpPpoConfig cfg = mmp_ppo_config_default();
  cfg.num_envs = N;
  cfg.num_steps_per_env = T;
  cfg.obs_actor_dim = kDuckOA;
  cfg.obs_critic_dim = kDuckOC;
  cfg.act_dim = kDuckActDim;
  cfg.num_actor_hidden = 3;
  cfg.actor_hidden[0] = 512; cfg.actor_hidden[1] = 256; cfg.actor_hidden[2] = 128;
  cfg.num_critic_hidden = 3;
  cfg.critic_hidden[0] = 512; cfg.critic_hidden[1] = 256; cfg.critic_hidden[2] = 128;
  cfg.epochs = 5;
  cfg.minibatches = 4;
  cfg.learning_rate = 1e-3f;
  cfg.entropy_coef = 0.01f;
  cfg.clip_param = 0.2f;
  cfg.value_loss_coef = 1.0f;
  cfg.gamma = 0.99f;
  cfg.lam = 0.95f;
  cfg.desired_kl = 0.01f;
  cfg.max_grad_norm = 1.0f;
  cfg.obs_norm_mode = MMP_PPO_NORM_PER_ITER;
  cfg.std_mode = MMP_PPO_STD_SCALAR;
  cfg.bf16 = bf16;
  cfg.epi = bf16;
  cfg.tf32 = 1;

  const MmpPpoBufferDims bd = mmp_ppo_buffer_dims(cfg.obs_actor_dim, cfg.obs_critic_dim, cfg.act_dim);

  // Allocate all SoA physics, task, and PPO buffers directly on GPU (zero Python / PyTorch).
  auto allocZero = [](size_t bytes) -> void* {
    void* p = nullptr;
    CUDA_CK(cudaMalloc(&p, bytes > 0 ? bytes : 4));
    CUDA_CK(cudaMemset(p, 0, bytes > 0 ? bytes : 4));
    return p;
  };

  float* dState = static_cast<float*>(allocZero(size_t(kDuckStateDim) * N * sizeof(float)));
  float* dNextState = static_cast<float*>(allocZero(size_t(kDuckStateDim) * N * sizeof(float)));
  float* dControl = static_cast<float*>(allocZero(size_t(kDuckControlDim) * N * sizeof(float)));
  float* dParams = static_cast<float*>(allocZero(size_t(kDuckParamsDim) * N * sizeof(float)));
  float* dVelocity = static_cast<float*>(allocZero(size_t(kDuckVelocityDim) * N * sizeof(float)));
  float* dMlcp = static_cast<float*>(allocZero(size_t(kDuckMlcpDim) * N * sizeof(float)));
  float* dJacobian = static_cast<float*>(allocZero(size_t(kDuckJacobianDim) * N * sizeof(float)));
  float* dFactor = static_cast<float*>(allocZero(size_t(kDuckFactorDim) * N * sizeof(float)));
  float* dDist = static_cast<float*>(allocZero(size_t(kDuckDistDim) * N * sizeof(float)));
  float* dImpulses = static_cast<float*>(allocZero(size_t(kDuckLambdaDim) * N * sizeof(float)));
  float* dScratch = static_cast<float*>(allocZero(size_t(kDuckContactScratch) * N * sizeof(float)));

  const int memRows = scratch_rows();
  float* dMem = static_cast<float*>(allocZero(size_t(memRows) * N * sizeof(float)));
  float* dObs = static_cast<float*>(allocZero(size_t(N) * bd.obs_row * sizeof(float)));
  float* dAct = static_cast<float*>(allocZero(size_t(N) * bd.act_row * sizeof(float)));
  float* dRew = static_cast<float*>(allocZero(size_t(N) * sizeof(float)));
  float* dLogs = static_cast<float*>(allocZero(size_t(kDuckNumLogs) * N * sizeof(float)));
  float* dStage = static_cast<float*>(allocZero(size_t(kDuckStageFloats) * sizeof(float)));
  uint8_t* dDone = static_cast<uint8_t*>(allocZero(size_t(N)));
  uint8_t* dTimeout = static_cast<uint8_t*>(allocZero(size_t(N)));
  int* dCounter = static_cast<int*>(allocZero(sizeof(int)));

  // Initialize default trunk mass scale (params row 0 = 1.0).
  {
    std::vector<float> ones(N, 1.0f);
    CUDA_CK(cudaMemcpy(dParams, ones.data(), size_t(N) * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CK(cudaMemcpy(dStage, kDuckStageWeights[0], size_t(kDuckStageFloats) * sizeof(float), cudaMemcpyHostToDevice));
  }

  DuckArgs args{};
  args.N = N;
  args.seed = 42;
  args.iterations = kPgsIters;
  args.collision = kCollision;
  args.physics = (kDuckCurriculum && initPhysics >= 0 && initPhysics <= 2) ? initPhysics : 0;
  args.state = dState;
  args.control = dControl;
  args.distance = dDist;
  args.impulses = dImpulses;
  args.mlcp = dMlcp;
  args.mem = dMem;
  args.obs = dObs;
  args.actions = dAct;
  args.reward = dRew;
  args.logs = dLogs;
  args.stage = dStage;
  args.done = dDone;
  args.timeout = dTimeout;
  args.counter = dCounter;
  args.inertial = dParams;

  mmp::Ppo ppo(cfg, 42ull, dObs, dRew, dDone, dTimeout, dAct);
  initPpoParams(ppo, cfg, 42ull);

  // Initial reset of all N environments (op = 3, t = -1).
  if (run(&args, 3, -1, 0, stream) != 0) {
    std::fprintf(stderr, "MicroDuck initial reset failed\n");
    return 1;
  }
  CUDA_CK(cudaStreamSynchronize(stream));

  const int physBlocks = (N + 63) / 64;
  auto enqueueIteration = [&]() {
    ppo.begin_iter(stream);
    for (int t = 0; t < T; ++t) {
      ppo.act(t, stream);
      for (int k = 0; k < kDuckDecimation; ++k) {
        run(&args, 0, t, k, stream);
#if DUCK_CURRICULUM
        if (args.physics == 2) {
          newton_run(&args, k, stream);
        } else
#endif
        {
          tds_kernel_contact_0_float<<<physBlocks, 64, 0, stream>>>(
              N, N, dState, dControl, dParams, dVelocity, dMlcp, dJacobian, dFactor, dDist, dScratch, 1);
          tds_kernel_contact_1_float<<<physBlocks, 64, 0, stream>>>(
              N, N, dState, dControl, dParams, dVelocity, dMlcp, dJacobian, dFactor, dDist, dScratch, 1);
          run(&args, 1, 0, 0, stream);
          tds_kernel_integrate_0_float<<<physBlocks, 64, 0, stream>>>(
              N, N, dState, dVelocity, dJacobian, dFactor, dImpulses, dNextState, dScratch, 1);
          CUDA_CK(cudaMemcpyAsync(dState, dNextState, size_t(kDuckStateDim) * N * sizeof(float),
                                  cudaMemcpyDeviceToDevice, stream));
        }
        run(&args, 2, 0, 0, stream);
      }
      run(&args, 3, t, 0, stream);
      ppo.process(t, stream);
    }
    ppo.returns(stream);
    ppo.update(stream);
    kAddCounter<<<1, 1, 0, stream>>>(dCounter, T);
  };

  // Eager warmup iteration (autotunes cuBLASLt / CUTLASS plans), then capture ONE CUDA graph.
  enqueueIteration();
  CUDA_CK(cudaStreamSynchronize(stream));

  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  auto captureGraph = [&]() {
    if (exec) { CUDA_CK(cudaGraphExecDestroy(exec)); exec = nullptr; }
    CUDA_CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    enqueueIteration();
    CUDA_CK(cudaStreamEndCapture(stream, &graph));
    CUDA_CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    CUDA_CK(cudaGraphDestroy(graph));
    graph = nullptr;
  };
  captureGraph();

  float stats[16] = {}, ep[4] = {};
  ppo.read(stats, ep);
  int curStage = 0;

  std::printf("Pure C++/CUDA MicroDuck PPO (%s, physics_stage=%d, N=%d envs, T=%d):\n",
              bf16 ? "BF16" : "TF32", args.physics, N, T);
  const auto t0 = std::chrono::steady_clock::now();
  float firstRet = 0.0f, lastRet = 0.0f;
  bool haveFirst = false;

  for (int it = 1; it <= iters; ++it) {
    const int stIdx = stageIndexForStep(it * T);
    if (stIdx != curStage) {
      curStage = stIdx;
      CUDA_CK(cudaMemcpyAsync(dStage, kDuckStageWeights[curStage], size_t(kDuckStageFloats) * sizeof(float),
                              cudaMemcpyHostToDevice, stream));
    }
    CUDA_CK(cudaGraphLaunch(exec, stream));
    if (it == 1 || it % 25 == 0 || it == iters) {
      CUDA_CK(cudaStreamSynchronize(stream));
      ppo.read(stats, ep);
      const float meanRet = ep[1] > 0.0f ? (ep[0] / ep[1]) : 0.0f;
      const float meanLen = ep[1] > 0.0f ? (ep[2] / ep[1]) : 0.0f;
      if (!haveFirst && ep[1] > 0.0f) { firstRet = meanRet; haveFirst = true; }
      if (ep[1] > 0.0f) lastRet = meanRet;
      std::printf("  iter %4d | ep_ret=%7.2f | ep_len=%6.1f | eps=%5.0f | lr=%.2e | std=%.3f\n",
                  it, meanRet, meanLen, ep[1], stats[0], stats[5]);
    }
  }
  CUDA_CK(cudaStreamSynchronize(stream));
  const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  const double sps = double(iters) * N * T / wall;
  std::printf("DONE: %d iters (%d envs x %d steps) in %.3f s -> %.2fM env-steps/s (ep_ret %.2f -> %.2f)\n",
              iters, N, T, wall, sps * 1e-6, firstRet, lastRet);

  CUDA_CK(cudaGraphExecDestroy(exec));
  cudaStreamDestroy(stream);
  cudaFree(dState); cudaFree(dNextState); cudaFree(dControl); cudaFree(dParams);
  cudaFree(dVelocity); cudaFree(dMlcp); cudaFree(dJacobian); cudaFree(dFactor);
  cudaFree(dDist); cudaFree(dImpulses); cudaFree(dScratch); cudaFree(dMem);
  cudaFree(dObs); cudaFree(dAct); cudaFree(dRew); cudaFree(dLogs); cudaFree(dStage);
  cudaFree(dDone); cudaFree(dTimeout); cudaFree(dCounter);
  return (lastRet > firstRet) ? 0 : 1;
}
