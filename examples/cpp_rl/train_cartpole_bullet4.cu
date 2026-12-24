// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// train_cartpole_bullet4.cu
//
// Pure C++/CUDA single-CUDA-graph RL training using Bullet 4's native GPU articulated
// body dynamics (b4_GpuArticulationsCUDA / Featherstone ABA) + unified `libmmp_ppo`
// (`mmp::Ppo`, cuBLASLt / CUTLASS BF16/TF32) — ZERO Python, ZERO PyTorch, ZERO TDS.
//
// Task: 1,024 parallel Bullet 4 articulated CartPole robots (fixed base -> prismatic cart
// along X -> revolute pole about Y, balanced inverted at theta = 0 under gravity -9.81 m/s^2).
// Every PPO iteration (24 rollout steps x 2 Bullet 4 ABA substeps + rewards/resets/obs +
// GAE + 4x4 minibatch PPO updates) runs inside ONE captured CUDA graph with zero host syncs.
//
// Usage:
//   ./train_cartpole_bullet4 [iters=160] [bf16=0] [num_envs=1024]

#include "bullet4/common/array.h"
#include "bullet4/rigidbody/gpu_articulations_cuda.h"
#include "mmp_ppo.h"

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

namespace {

constexpr int kObsDim = 6;   // [x, x_dot, sin(theta), cos(theta), theta_dot, prev_act]
constexpr int kActDim = 1;   // cart horizontal force
constexpr float kMaxForce = 15.0f;
constexpr float kMaxX = 2.4f;
constexpr float kMaxTheta = 0.42f;  // ~24 deg termination
constexpr int kMaxSteps = 500;

__device__ __forceinline__ uint32_t wangHash(uint32_t x) {
  x = (x ^ 61u) ^ (x >> 16);
  x *= 9u;
  x ^= x >> 4;
  x *= 0x27d4eb2du;
  x ^= x >> 15;
  return x;
}

__device__ __forceinline__ float randSym(uint32_t& s) {
  s = wangHash(s);
  return (float(s & 0x00ffffffu) * (2.0f / 16777216.0f)) - 1.0f;
}

__device__ __forceinline__ void writeObs(float* obsRow, float x, float xd, float th, float thd, float act) {
  obsRow[0] = x * 0.5f;
  obsRow[1] = xd * 0.5f;
  obsRow[2] = sinf(th);
  obsRow[3] = cosf(th);
  obsRow[4] = thd * 0.25f;
  obsRow[5] = act;
}

__global__ void kResetAll(float* q, float* qd, float* ctrl, float* prevAct, int* stepCnt, uint32_t* rng,
                          float* obs, int N, int obsStride, uint32_t seed) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  uint32_t s = wangHash(seed ^ uint32_t(i * 747796405u + 2891336453u));
  const float x = randSym(s) * 0.10f;
  const float th = randSym(s) * 0.08f;
  const float xd = randSym(s) * 0.10f;
  const float thd = randSym(s) * 0.10f;
  q[2 * i + 0] = x;
  q[2 * i + 1] = th;
  qd[2 * i + 0] = xd;
  qd[2 * i + 1] = thd;
  // 2 joints x 4 channels: [target, kp, kd, torque]
  for (int k = 0; k < 8; ++k) ctrl[8 * i + k] = 0.0f;
  prevAct[i] = 0.0f;
  stepCnt[i] = 0;
  rng[i] = s;
  writeObs(obs + size_t(i) * obsStride, x, xd, th, thd, 0.0f);
}

__global__ void kApplyActions(const float* actions, float* ctrl, float* prevAct, int N, int actStride) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  const float a = fminf(fmaxf(actions[size_t(i) * actStride], -1.0f), 1.0f);
  prevAct[i] = a;
  // Joint 0 (prismatic cart): pure force in channel 3 (torque); Joint 1 (revolute pole): passive (0).
  ctrl[8 * i + 3] = a * kMaxForce;
  ctrl[8 * i + 7] = 0.0f;
}

__global__ void kPostStep(float* q, float* qd, float* ctrl, float* prevAct, int* stepCnt, uint32_t* rng,
                          float* obs, float* rewards, uint8_t* dones, uint8_t* timeOuts,
                          float* epStats, int N, int obsStride) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;

  float x = q[2 * i + 0];
  float th = q[2 * i + 1];
  float xd = qd[2 * i + 0];
  float thd = qd[2 * i + 1];
  const float act = prevAct[i];

  const int st = stepCnt[i] + 1;
  stepCnt[i] = st;

  const bool fell = (!isfinite(x) || !isfinite(th) || fabsf(x) > kMaxX || fabsf(th) > kMaxTheta);
  const bool to = (!fell && st >= kMaxSteps);
  const bool done = fell || to;

  // Dense upright survival reward with gentle centering & control regularization.
  float rew = fell ? -2.0f : (1.0f - 0.5f * th * th - 0.05f * x * x - 0.01f * act * act);
  rewards[i] = rew;
  dones[i] = done ? 1 : 0;
  timeOuts[i] = to ? 1 : 0;

  if (done) {
    atomicAdd(&epStats[0], float(st));
    atomicAdd(&epStats[1], 1.0f);
    uint32_t s = rng[i];
    x = randSym(s) * 0.10f;
    th = randSym(s) * 0.08f;
    xd = randSym(s) * 0.10f;
    thd = randSym(s) * 0.10f;
    q[2 * i + 0] = x;
    q[2 * i + 1] = th;
    qd[2 * i + 0] = xd;
    qd[2 * i + 1] = thd;
    prevAct[i] = 0.0f;
    stepCnt[i] = 0;
    rng[i] = s;
    ctrl[8 * i + 3] = 0.0f;
  }

  writeObs(obs + size_t(i) * obsStride, x, xd, th, thd, prevAct[i]);
}

void initPpoParams(mmp::Ppo& ppo, const MmpPpoConfig& cfg, uint64_t seed) {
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
      const int realIn = (l == 0) ? (isActor ? cfg.obs_actor_dim : (cfg.obs_critic_dim ? cfg.obs_critic_dim : cfg.obs_actor_dim)) : inD;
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
        for (int c = 0; c < AP; ++c) flat[bo + AP + c] = (c < cfg.act_dim) ? 0.8f : 1.0f;
      }
    }
  };
  initNet(actorSizes, 0, true);
  initNet(criticSizes, 2 * (static_cast<int>(actorSizes.size()) - 1), false);
  ppo.set_params(flat);
}

}  // namespace

int main(int argc, char** argv) {
  const int iters = argc > 1 ? std::atoi(argv[1]) : 160;
  const int bf16 = argc > 2 ? std::atoi(argv[2]) : 0;
  const int numEnvs = argc > 3 ? std::atoi(argv[3]) : 1024;
  constexpr int kStepsPerEnv = 24;
  constexpr int kSubsteps = 2;
  constexpr float kSubDt = 0.01f;  // 50 Hz policy (2 x 0.01 s Bullet 4 ABA substeps)

  cudaStream_t stream = nullptr;
  CUDA_CK(cudaStreamCreate(&stream));

  // 1. Build 1,024 parallel CartPole articulations natively in Bullet 4 (zero TDS, zero Python).
  b4_GpuArticulationsCUDA art(stream);
  b4_GpuArticulationsCUDA::RobotModel m;
  m.floating = false;
  m.parent = {-1, 0, 1};
  m.joint = {b4_cuda::robot::kJointBase, b4_cuda::robot::kJointPrismatic, b4_cuda::robot::kJointRevolute};
  m.rotation = {0, 0, 0, 1,  0, 0, 0, 1,  0, 0, 0, 1};
  m.translation = {0, 0, 0,  0, 0, 0,  0, 0, 0};
  m.axis = {0, 0, 1,  1, 0, 0,  0, 1, 0};  // cart slides along +X, pole rotates about +Y
  m.armature = {0.0f, 0.0f, 0.0f};
  m.effortLimit = {-1.0f, -1.0f, -1.0f};
  m.damping = {0.0f, 0.05f, 0.005f};
  m.mass = {1.0f, 1.0f, 0.15f};
  // Pole CoM is +0.5 m above the pivot (+Z) -> inverted pendulum!
  m.com = {0, 0, 0,  0, 0, 0,  0, 0, 0.5f};
  m.inertia = {
      0.1f, 0.1f, 0.1f, 0, 0, 0,
      0.02f, 0.02f, 0.02f, 0, 0, 0,
      0.0125f, 0.0125f, 0.001f, 0, 0, 0,
  };
  m.linkBody = {0, 1, 2};
  m.linkRotation = {0, 0, 0, 1,  0, 0, 0, 1,  0, 0, 0, 1};
  m.linkTranslation = {0, 0, 0,  0, 0, 0,  0, 0, 0.5f};
  const int modelId = art.addRobotModel(m);

  b4_Array<int> linkBodies(numEnvs * 3, -1);
  b4_Array<int> colours(numEnvs, 0);
  b4_Array<float> origins(numEnvs * 3, 0.0f);
  const int group = art.addRobotGroup(modelId, numEnvs, linkBodies.span(), colours.span(), origins.span());
  art.upload(0, -1, nullptr);

  int qPer = 0, qdPer = 0, ctrlPer = 0;
  float* dQ = art.getRobotArray(group, b4_GpuArticulationsCUDA::ROBOT_Q, &qPer);
  float* dQd = art.getRobotArray(group, b4_GpuArticulationsCUDA::ROBOT_QD, &qdPer);
  float* dCtrl = art.getRobotArray(group, b4_GpuArticulationsCUDA::ROBOT_CONTROL, &ctrlPer);
  const b4_cuda::robot::Tables robotTbl = art.getTables().robot;
  const float3 gravity = make_float3(0.0f, 0.0f, -9.81f);

  // 2. Configure pure C++/CUDA `mmp::Ppo` (zero Python, zero PyTorch).
  MmpPpoConfig cfg = mmp_ppo_config_default();
  cfg.num_envs = numEnvs;
  cfg.num_steps_per_env = kStepsPerEnv;
  cfg.obs_actor_dim = kObsDim;
  cfg.obs_critic_dim = 0;  // shared actor/critic obs
  cfg.act_dim = kActDim;
  cfg.num_actor_hidden = 2;
  cfg.actor_hidden[0] = 64;
  cfg.actor_hidden[1] = 64;
  cfg.num_critic_hidden = 2;
  cfg.critic_hidden[0] = 64;
  cfg.critic_hidden[1] = 64;
  cfg.epochs = 4;
  cfg.minibatches = 4;
  cfg.bf16 = bf16;
  cfg.epi = bf16;
  cfg.tf32 = 1;
  cfg.obs_norm_mode = MMP_PPO_NORM_PER_ITER;
  cfg.learning_rate = 1e-3f;
  cfg.entropy_coef = 0.005f;
  cfg.desired_kl = 0.015f;
  cfg.gamma = 0.99f;
  cfg.lam = 0.95f;

  const MmpPpoBufferDims dims = mmp_ppo_buffer_dims(cfg.obs_actor_dim, cfg.obs_critic_dim, cfg.act_dim);
  const int obsRow = dims.obs_row;
  const int actRow = dims.act_row;

  float *dObs = nullptr, *dAct = nullptr, *dRew = nullptr, *dPrevAct = nullptr, *dEpStats = nullptr;
  uint8_t *dDone = nullptr, *dTo = nullptr;
  int* dStepCnt = nullptr;
  uint32_t* dRng = nullptr;
  CUDA_CK(cudaMalloc(&dObs, size_t(numEnvs) * obsRow * sizeof(float)));
  CUDA_CK(cudaMalloc(&dAct, size_t(numEnvs) * actRow * sizeof(float)));
  CUDA_CK(cudaMalloc(&dRew, size_t(numEnvs) * sizeof(float)));
  CUDA_CK(cudaMalloc(&dPrevAct, size_t(numEnvs) * sizeof(float)));
  CUDA_CK(cudaMalloc(&dEpStats, 2 * sizeof(float)));
  CUDA_CK(cudaMalloc(&dDone, size_t(numEnvs)));
  CUDA_CK(cudaMalloc(&dTo, size_t(numEnvs)));
  CUDA_CK(cudaMalloc(&dStepCnt, size_t(numEnvs) * sizeof(int)));
  CUDA_CK(cudaMalloc(&dRng, size_t(numEnvs) * sizeof(uint32_t)));
  CUDA_CK(cudaMemsetAsync(dEpStats, 0, 2 * sizeof(float), stream));

  mmp::Ppo ppo(cfg, 42, dObs, dRew, dDone, dTo, dAct);
  initPpoParams(ppo, cfg, 42ull);

  const int blocks = (numEnvs + 255) / 256;
  kResetAll<<<blocks, 256, 0, stream>>>(dQ, dQd, dCtrl, dPrevAct, dStepCnt, dRng, dObs, numEnvs, obsRow, 12345u);
  CUDA_CK(cudaStreamSynchronize(stream));

  auto runOneIteration = [&]() {
    ppo.begin_iter(stream);
    for (int t = 0; t < kStepsPerEnv; ++t) {
      ppo.act(t, stream);
      kApplyActions<<<blocks, 256, 0, stream>>>(dAct, dCtrl, dPrevAct, numEnvs, actRow);
      for (int s = 0; s < kSubsteps; ++s) {
        b4_cuda::robot::step(
            robotTbl,
            b4_cuda::robot::KINEMATICS | b4_cuda::robot::DYNAMICS | b4_cuda::robot::APPLY_QDD | b4_cuda::robot::INTEGRATE,
            kSubDt, gravity, 0.0f, stream);
      }
      kPostStep<<<blocks, 256, 0, stream>>>(dQ, dQd, dCtrl, dPrevAct, dStepCnt, dRng, dObs, dRew, dDone, dTo,
                                            dEpStats, numEnvs, obsRow);
      ppo.process(t, stream);
    }
    ppo.returns(stream);
    ppo.update(stream);
  };

  // Warmup iteration (eager), then capture the ENTIRE PPO iteration in ONE CUDA graph!
  runOneIteration();
  CUDA_CK(cudaStreamSynchronize(stream));

  cudaGraph_t graph = nullptr;
  cudaGraphExec_t graphExec = nullptr;
  CUDA_CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  runOneIteration();
  CUDA_CK(cudaStreamEndCapture(stream, &graph));
  CUDA_CK(cudaGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0));
  CUDA_CK(cudaGraphDestroy(graph));

  float stats[16] = {}, ep4[4] = {};
  float epStats[2] = {};
  float bestMeanLen = 0.0f;

  auto t0 = std::chrono::steady_clock::now();
  for (int it = 1; it <= iters; ++it) {
    CUDA_CK(cudaGraphLaunch(graphExec, stream));
    if (it == 1 || it % 20 == 0 || it == iters) {
      CUDA_CK(cudaStreamSynchronize(stream));
      ppo.read(stats, ep4);
      CUDA_CK(cudaMemcpy(epStats, dEpStats, sizeof(epStats), cudaMemcpyDeviceToHost));
      CUDA_CK(cudaMemsetAsync(dEpStats, 0, sizeof(epStats), stream));
      const float meanLen = epStats[1] > 0.0f ? (epStats[0] / epStats[1]) : float(kMaxSteps);
      if (meanLen > bestMeanLen) bestMeanLen = meanLen;
      std::printf("iter %3d | mean_ep_len=%6.1f/%d | mean_ep_ret=%7.2f | lr=%.2e | std=%.3f\n",
                  it, meanLen, kMaxSteps, ep4[1] > 0.f ? ep4[0] / ep4[1] : 0.f, stats[0], stats[5]);
    }
  }
  CUDA_CK(cudaStreamSynchronize(stream));
  const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  const double stepsPerSec = double(iters) * numEnvs * kStepsPerEnv / wall;
  std::printf("Bullet 4 C++/CUDA CartPole PPO (%s): %d iters in %.3f s -> %.2fM env-steps/s (best ep len %.1f/%d)\n",
              bf16 ? "BF16" : "TF32", iters, wall, stepsPerSec * 1e-6, bestMeanLen, kMaxSteps);

  CUDA_CK(cudaGraphExecDestroy(graphExec));
  cudaFree(dObs); cudaFree(dAct); cudaFree(dRew); cudaFree(dPrevAct); cudaFree(dEpStats);
  cudaFree(dDone); cudaFree(dTo); cudaFree(dStepCnt); cudaFree(dRng);
  cudaStreamDestroy(stream);
  return bestMeanLen >= 250.0f ? 0 : 1;
}
