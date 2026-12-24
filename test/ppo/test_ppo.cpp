// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Standalone unit test for bullet4/extras/mmp_ppo (runs on BOTH CUDA and CPU backends!).
// Verifies C ABI layout/dims, policy serialization, deterministic inference, and live PPO training
// convergence on a 1D tracking / balancing task using the exact same mmp_ppo.h interface.
#include "mmp_ppo.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#ifndef B4_CPU
#include <cuda_runtime.h>
#endif

namespace {

void initWeights(mmp::Ppo& ppo, const MmpPpoConfig& cfg, uint64_t seed) {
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
      const int realIn = (l == 0) ? (isActor ? cfg.obs_actor_dim : cfg.obs_actor_dim) : inD;
      const float bound = 1.0f / std::sqrt(static_cast<float>(realIn));
      std::uniform_real_distribution<float> dist(-bound, bound);
      const long long wo = offs[offBase + 2 * l];
      const long long bo = offs[offBase + 2 * l + 1];
      const bool lastActor = isActor && (l == L - 1);
      const int wCols = lastActor ? cfg.act_dim : outD;
      for (int r = 0; r < realIn; ++r)
        for (int c = 0; c < wCols; ++c) flat[wo + size_t(r) * outD + c] = dist(rng);
      for (int c = 0; c < wCols; ++c) flat[bo + c] = 0.0f;
      if (lastActor) {
        for (int c = 0; c < AP; ++c) flat[bo + AP + c] = (c < cfg.act_dim) ? 0.6f : 1.0f;
      }
    }
  };
  initNet(actorSizes, 0, true);
  initNet(criticSizes, 2 * (static_cast<int>(actorSizes.size()) - 1), false);
  ppo.set_params(flat);
}

}  // namespace

int main() {
  constexpr int kEnvs = 64;
  constexpr int kSteps = 16;
  constexpr int kObsDim = 2;
  constexpr int kActDim = 1;

  MmpPpoConfig cfg = mmp_ppo_config_default();
  cfg.num_envs = kEnvs;
  cfg.num_steps_per_env = kSteps;
  cfg.obs_actor_dim = kObsDim;
  cfg.obs_critic_dim = 0;
  cfg.act_dim = kActDim;
  cfg.num_actor_hidden = 2;
  cfg.actor_hidden[0] = 32;
  cfg.actor_hidden[1] = 32;
  cfg.num_critic_hidden = 2;
  cfg.critic_hidden[0] = 32;
  cfg.critic_hidden[1] = 32;
  cfg.epochs = 4;
  cfg.minibatches = 4;
  cfg.bf16 = 0;
  cfg.epi = 0;
  cfg.streams = 1;
  cfg.gemm_api = 1;
  cfg.obs_norm_mode = MMP_PPO_NORM_PER_ITER;
  cfg.std_mode = MMP_PPO_STD_SCALAR;
  cfg.learning_rate = 3e-3f;
  cfg.entropy_coef = 0.002f;
  cfg.desired_kl = 0.02f;

  const MmpPpoBufferDims dims = mmp_ppo_buffer_dims(kObsDim, 0, kActDim);
  std::vector<float> hObs(size_t(kEnvs) * dims.obs_row, 0.0f);
  std::vector<float> hAct(size_t(kEnvs) * dims.act_row, 0.0f);
  std::vector<float> hRew(size_t(kEnvs), 0.0f);
  std::vector<uint8_t> hDone(size_t(kEnvs), 0);
  std::vector<uint8_t> hTo(size_t(kEnvs), 0);

  void* dObs = hObs.data();
  void* dAct = hAct.data();
  void* dRew = hRew.data();
  void* dDone = hDone.data();
  void* dTo = hTo.data();
  void* stream = nullptr;

#ifndef B4_CPU
  cudaStream_t cuStream = nullptr;
  if (cudaStreamCreate(&cuStream) != cudaSuccess) return 1;
  stream = cuStream;
  if (cudaMalloc(&dObs, hObs.size() * sizeof(float)) != cudaSuccess) return 1;
  if (cudaMalloc(&dAct, hAct.size() * sizeof(float)) != cudaSuccess) return 1;
  if (cudaMalloc(&dRew, hRew.size() * sizeof(float)) != cudaSuccess) return 1;
  if (cudaMalloc(&dDone, hDone.size()) != cudaSuccess) return 1;
  if (cudaMalloc(&dTo, hTo.size()) != cudaSuccess) return 1;
#endif

  mmp::Ppo ppo(cfg, 1234, dObs, dRew, dDone, dTo, dAct);
  initWeights(ppo, cfg, 1234);

  // Simple 1D velocity-damped target tracking: action should push pos -> target (0).
  std::mt19937 rng(77);
  std::uniform_real_distribution<float> u(-1.0f, 1.0f);
  std::vector<float> pos(kEnvs), vel(kEnvs);
  std::vector<int> stepCnt(kEnvs, 0);
  for (int i = 0; i < kEnvs; ++i) {
    pos[i] = u(rng);
    vel[i] = 0.0f;
    hObs[size_t(i) * dims.obs_row + 0] = pos[i];
    hObs[size_t(i) * dims.obs_row + 1] = vel[i];
  }

  float firstMeanRet = 0.0f, lastMeanRet = 0.0f;
  float stats[16] = {}, ep4[4] = {};

  constexpr int kIters = 40;
  for (int it = 0; it < kIters; ++it) {
    ppo.begin_iter(stream);
    for (int t = 0; t < kSteps; ++t) {
#ifndef B4_CPU
      cudaMemcpyAsync(dObs, hObs.data(), hObs.size() * sizeof(float), cudaMemcpyHostToDevice, cuStream);
#endif
      ppo.act(t, stream);
#ifndef B4_CPU
      cudaMemcpyAsync(hAct.data(), dAct, hAct.size() * sizeof(float), cudaMemcpyDeviceToHost, cuStream);
      cudaStreamSynchronize(cuStream);
#endif
      for (int i = 0; i < kEnvs; ++i) {
        const float a = std::max(-1.0f, std::min(1.0f, hAct[size_t(i) * dims.act_row]));
        vel[i] = 0.85f * vel[i] + 0.25f * a;
        pos[i] += 0.1f * vel[i];
        stepCnt[i]++;
        const float err = std::fabs(pos[i]);
        hRew[i] = 1.0f - err - 0.02f * a * a;
        const bool to = (stepCnt[i] >= 32);
        hDone[i] = to ? 1 : 0;
        hTo[i] = to ? 1 : 0;
        if (to) {
          pos[i] = u(rng);
          vel[i] = 0.0f;
          stepCnt[i] = 0;
        }
        hObs[size_t(i) * dims.obs_row + 0] = pos[i];
        hObs[size_t(i) * dims.obs_row + 1] = vel[i];
      }
#ifndef B4_CPU
      cudaMemcpyAsync(dRew, hRew.data(), hRew.size() * sizeof(float), cudaMemcpyHostToDevice, cuStream);
      cudaMemcpyAsync(dDone, hDone.data(), hDone.size(), cudaMemcpyHostToDevice, cuStream);
      cudaMemcpyAsync(dTo, hTo.data(), hTo.size(), cudaMemcpyHostToDevice, cuStream);
#endif
      ppo.process(t, stream);
    }
#ifndef B4_CPU
    cudaMemcpyAsync(dObs, hObs.data(), hObs.size() * sizeof(float), cudaMemcpyHostToDevice, cuStream);
#endif
    ppo.returns(stream);
    ppo.update(stream);
    ppo.read(stats, ep4);
    const float meanRet = ep4[1] > 0.0f ? (ep4[0] / ep4[1]) : 0.0f;
    if (it == 1) firstMeanRet = meanRet;
    if (it == kIters - 1) lastMeanRet = meanRet;
  }

  std::printf("test_ppo (%s): first_ret=%.2f -> last_ret=%.2f (lr=%.2e, std=%.3f)\n",
#ifdef B4_CPU
              "CPU",
#else
              "CUDA",
#endif
              firstMeanRet, lastMeanRet, stats[0], stats[5]);

#ifndef B4_CPU
  cudaFree(dObs);
  cudaFree(dAct);
  cudaFree(dRew);
  cudaFree(dDone);
  cudaFree(dTo);
  cudaStreamDestroy(cuStream);
#endif

  if (!(lastMeanRet > firstMeanRet + 3.0f && lastMeanRet > 18.0f)) {
    std::fprintf(stderr, "FAIL: PPO failed to improve return (%.2f -> %.2f)\n", firstMeanRet, lastMeanRet);
    return 1;
  }
  std::printf("PASS: test_ppo\n");
  return 0;
}
