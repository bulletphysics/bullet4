// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Statically linked pure CUDA evaluator for NVIDIA Dex (Rizon 4s + Sharpa Wave FMB peg insertion).
// Zero .so/.dll files, zero .cubin files, zero RTLD_DEEPBIND, zero CUTLASS, zero Python/PyTorch.
// Compiles cleanly for all CUDA GPU architectures (sm_75..sm_120) on Linux and Windows.
//   - Mode 0: Randomized 3D-Pose Guarded C+ LSTM (1024-wide LSTM + LayerNorm + [512, 512] ELU actor, BF16 Tensor Cores)
//   - Mode 1: Upright Assisted MLP ([512, 256, 128] ELU actor, TF32 Tensor Cores)
//   - Entire 60 Hz tick (pick spring + policy + command + 2x 120 Hz TDS substeps + DaT + observe) captured in 1 CUDA graph.
#include "dex_bundle.h"
#include "dex_eval_api.h"
#include "dex_npz.h"
#include "dex_tds_api.h"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

extern "C" {
int dex_rand_task(int op, void* ptr, cudaStream_t st);
void dex_rand_build_grid(void** ptr, int num, cudaStream_t st);
int dex_upright_task(int op, void* ptr, cudaStream_t st);
void dex_upright_build_grid(void** ptr, int num, cudaStream_t st);
}

namespace {

using bf16_t = __nv_bfloat16;

constexpr float kNormEps = 1.0e-2f;
constexpr int kRandOa = 332;
constexpr int kRandOPa = 336;
constexpr int kRandH = 1024;
constexpr int kRandK = kRandH + kRandOPa;  // 1360
constexpr int kUpOa = 168;
constexpr int kActDim = 29;

#define DEX_CK_PTR(expr)                                                                         \
  do {                                                                                           \
    cudaError_t e_ = (expr);                                                                     \
    if (e_ != cudaSuccess) {                                                                     \
      std::fprintf(stderr, "dex_cuda: %s failed: %s\n", #expr, cudaGetErrorString(e_));          \
      return nullptr;                                                                            \
    }                                                                                            \
  } while (0)

#define DEX_CK_INT(expr)                                                                         \
  do {                                                                                           \
    cudaError_t e_ = (expr);                                                                     \
    if (e_ != cudaSuccess) {                                                                     \
      std::fprintf(stderr, "dex_cuda: %s failed: %s\n", #expr, cudaGetErrorString(e_));          \
      return 0;                                                                                  \
    }                                                                                            \
  } while (0)

struct DexTaskArgs {
  void* arrays[18];
  int N;
  int objects;
  int seed;
  int limit;
  float jitter;
  void* teacher;
  void* labels;
  void* textures;
};

struct DexPickState {
  int world;
  float tx, ty, tz;
  float ox, oy;
  float dt;
};

__device__ __forceinline__ float d_elu(float x) { return x > 0.0f ? x : expm1f(x); }
__device__ __forceinline__ float d_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ float row_sum256(float v) {
  __shared__ float partial[8];
  for (int j = 16; j; j >>= 1) v += __shfl_xor_sync(0xffffffffu, v, j);
  __syncthreads();
  if (!(threadIdx.x & 31)) partial[threadIdx.x >> 5] = v;
  __syncthreads();
  float t = (threadIdx.x % 32 < 8) ? partial[threadIdx.x % 32] : 0.0f;
  for (int j = 4; j; j >>= 1) t += __shfl_xor_sync(0xffffffffu, t, j);
  return __shfl_sync(0xffffffffu, t, 0);
}

__global__ void k_fill_soa(int N, int dim, const float* __restrict__ defaults, float* __restrict__ dst) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  for (int k = 0; k < dim; ++k) dst[size_t(k) * N + i] = defaults[k];
}

// Mode 0: normalize raw obs (clamp [-5, 5]) and pack [x_norm(336), h_prev(1024)] into BF16 z(N, 1360).
__global__ void k_dex_rand_pack_bf16(int N, int obsStride, const float* __restrict__ obs,
                                     const float* __restrict__ mean, const float* __restrict__ stdv,
                                     const uint8_t* __restrict__ done, float* __restrict__ live,
                                     bf16_t* __restrict__ z) {
  const int i = blockIdx.x;
  if (i >= N) return;
  const bool clear = (done[i] != 0);
  const float* row = obs + size_t(i) * obsStride;
  float* st = live + size_t(i) * (2 * kRandH);
  bf16_t* dst = z + size_t(i) * kRandK;

  for (int j = threadIdx.x; j < kRandOPa; j += 256) {
    float v = 0.0f;
    if (j < kRandOa) {
      v = fmaxf(-5.0f, fminf(5.0f, (row[j] - mean[j]) / (stdv[j] + kNormEps)));
    }
    dst[j] = __float2bfloat16(v);
  }
  for (int j = threadIdx.x; j < kRandH; j += 256) {
    float h = clear ? 0.0f : st[j];
    if (clear) {
      st[j] = 0.0f;
      st[kRandH + j] = 0.0f;
    }
    dst[kRandOPa + j] = __float2bfloat16(h);
  }
}

// Mode 0: LSTM cell + LayerNorm -> BF16 emb(N, 1024), updating live[h, c] in place.
__global__ void k_dex_rand_lstm_cell(int N, const float* __restrict__ gates, const float* __restrict__ lstmB,
                                     float* __restrict__ live, bf16_t* __restrict__ emb) {
  const int i = blockIdx.x;
  if (i >= N) return;
  const float* q = gates + size_t(i) * (4 * kRandH);
  float* st = live + size_t(i) * (2 * kRandH);
  bf16_t* out = emb + size_t(i) * kRandH;
  float a = 0.0f, s = 0.0f;
  float h[kRandH / 256];
#pragma unroll
  for (int u = 0; u < kRandH / 256; ++u) {
    const int j = threadIdx.x + 256 * u;
    const float gi = d_sigmoid(q[0 * kRandH + j] + lstmB[0 * kRandH + j] + lstmB[4 * kRandH + j]);
    const float gf = d_sigmoid(q[1 * kRandH + j] + lstmB[1 * kRandH + j] + lstmB[5 * kRandH + j]);
    const float gg = tanhf(q[2 * kRandH + j] + lstmB[2 * kRandH + j] + lstmB[6 * kRandH + j]);
    const float go = d_sigmoid(q[3 * kRandH + j] + lstmB[3 * kRandH + j] + lstmB[7 * kRandH + j]);
    const float c = gf * st[kRandH + j] + gi * gg;
    const float v = go * tanhf(c);
    st[j] = h[u] = v;
    st[kRandH + j] = c;
    a += v;
    s += v * v;
  }
  const float m = row_sum256(a) * (1.0f / float(kRandH));
  const float inv = rsqrtf(fmaxf(0.0f, row_sum256(s) * (1.0f / float(kRandH)) - m * m) + 1.0e-5f);
#pragma unroll
  for (int u = 0; u < kRandH / 256; ++u) {
    const int j = threadIdx.x + 256 * u;
    const float xhat = (h[u] - m) * inv;
    out[j] = __float2bfloat16(xhat * lstmB[8 * kRandH + j] + lstmB[9 * kRandH + j]);
  }
}

__global__ void k_dex_bias_elu_to_bf16(const float* __restrict__ in, const float* __restrict__ bias,
                                       bf16_t* __restrict__ out, int rows, int cols) {
  const int n = rows * cols;
  for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += gridDim.x * blockDim.x) {
    out[idx] = __float2bfloat16(d_elu(in[idx] + bias[idx % cols]));
  }
}

// Mode 1: normalize raw obs (no clip) -> FP32 x(N, 168).
__global__ void k_dex_up_obs_norm(int N, int obsStride, const float* __restrict__ obs,
                                  const float* __restrict__ mean, const float* __restrict__ stdv,
                                  float* __restrict__ out) {
  const int n = N * kUpOa;
  for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += gridDim.x * blockDim.x) {
    const int i = idx / kUpOa;
    const int c = idx - i * kUpOa;
    out[idx] = (obs[size_t(i) * obsStride + c] - mean[c]) / (stdv[c] + kNormEps);
  }
}

__global__ void k_dex_bias_elu_f32(float* __restrict__ h, const float* __restrict__ b, int rows, int cols) {
  const int n = rows * cols;
  for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += gridDim.x * blockDim.x) {
    h[idx] = d_elu(h[idx] + b[idx % cols]);
  }
}

// Deterministic output head: actions[i, 0..28] = out[i, 0..28] + b[0..28], actions[i, 29..31] = 0.
__global__ void k_dex_out_act_det(int N, const float* __restrict__ out64, const float* __restrict__ b64,
                                  float* __restrict__ actions) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= N * 32) return;
  const int i = idx >> 5;
  const int j = idx & 31;
  actions[idx] = (j < kActDim) ? (out64[size_t(i) * 64u + j] + b64[j]) : 0.0f;
}

__global__ void k_dex_apply_pick(int N, const DexPickState* __restrict__ pick, float* __restrict__ state,
                                 float4* __restrict__ out_anchor) {
  const int w = pick->world;
  if (w < 0 || w >= N) return;
  const float px = state[size_t(33) * N + w];
  const float py = state[size_t(34) * N + w];
  const float pz = state[size_t(35) * N + w];
  if (out_anchor) *out_anchor = make_float4(px + pick->ox, py + pick->oy, pz, 1.0f);

  const float avx = state[size_t(65) * N + w];
  const float avy = state[size_t(66) * N + w];
  const float avz = state[size_t(67) * N + w];
  const float lvx = state[size_t(68) * N + w];
  const float lvy = state[size_t(69) * N + w];
  const float lvz = state[size_t(70) * N + w];

  const float omega = 30.0f;
  const float kp = omega * omega;
  const float kd = 1.8f * omega;
  float ax = kp * (pick->tx - px) - kd * lvx;
  float ay = kp * (pick->ty - py) - kd * lvy;
  float az = kp * (pick->tz - pz) - kd * lvz + 9.81f;
  const float an = sqrtf(ax * ax + ay * ay + az * az);
  if (an > 180.0f) {
    const float sc = 180.0f / an;
    ax *= sc;
    ay *= sc;
    az *= sc;
  }
  const float dt = pick->dt;
  auto clampv = [](float v) { return fmaxf(-3.0f, fminf(3.0f, v)); };
  state[size_t(68) * N + w] = clampv(lvx + ax * dt);
  state[size_t(69) * N + w] = clampv(lvy + ay * dt);
  state[size_t(70) * N + w] = clampv(lvz + az * dt);
  state[size_t(65) * N + w] = avx * 0.85f;
  state[size_t(66) * N + w] = avy * 0.85f;
  state[size_t(67) * N + w] = avz * 0.85f;
}

__global__ void k_dex_write_vbo(int N, int render_n, const float2* __restrict__ xy_offsets,
                                const int* __restrict__ part_link_idx, int n_parts, int first_slot,
                                const float* __restrict__ links, const float* __restrict__ extra,
                                float4* __restrict__ vbo_pos, float4* __restrict__ vbo_orn) {
  const int w = blockIdx.x * blockDim.x + threadIdx.x;
  if (w >= render_n) return;
  const float ox = xy_offsets[w].x;
  const float oy = xy_offsets[w].y;

  for (int p = 0; p < n_parts; ++p) {
    const int l = part_link_idx[p];
    const size_t base = size_t(7 * l) * N + w;
    const int slot = first_slot + p * render_n + w;
    vbo_pos[slot] = make_float4(links[base + size_t(0) * N] + ox, links[base + size_t(1) * N] + oy,
                                links[base + size_t(2) * N], 1.0f);
    vbo_orn[slot] = make_float4(links[base + size_t(3) * N], links[base + size_t(4) * N],
                                links[base + size_t(5) * N], links[base + size_t(6) * N]);
  }
  {
    const size_t base = size_t(7 * 52) * N + w;
    const int slot = first_slot + n_parts * render_n + w;
    vbo_pos[slot] = make_float4(links[base + size_t(0) * N] + ox, links[base + size_t(1) * N] + oy,
                                links[base + size_t(2) * N], 1.0f);
    vbo_orn[slot] = make_float4(links[base + size_t(3) * N], links[base + size_t(4) * N],
                                links[base + size_t(5) * N], links[base + size_t(6) * N]);
  }
  {
    const int slot = first_slot + (n_parts + 1) * render_n + w;
    vbo_pos[slot] = make_float4(extra[size_t(76) * N + w] + ox, extra[size_t(77) * N + w] + oy,
                                extra[size_t(78) * N + w], 1.0f);
    vbo_orn[slot] = make_float4(0.0f, 0.0f, 1.0f, 0.0f);
  }
  const float tz = extra[size_t(2) * N + w];
  const float cx = extra[size_t(3) * N + w];
  const float cy = extra[size_t(4) * N + w];
  const float cyaw = extra[size_t(5) * N + w];
  const float syaw = extra[size_t(6) * N + w];
  const float halfYaw = 0.5f * atan2f(syaw, cyaw);
  const float4 tq = make_float4(0.0f, 0.0f, sinf(halfYaw), cosf(halfYaw));
  {
    const int slot = first_slot + (n_parts + 2) * render_n + w;
    vbo_pos[slot] = make_float4(ox + cx, oy + cy, tz - 0.012f, 1.0f);
    vbo_orn[slot] = tq;
  }
  {
    const int slot = first_slot + (n_parts + 3) * render_n + w;
    vbo_pos[slot] = make_float4(ox + cx, oy + cy, tz - 0.024f - 0.110f, 1.0f);
    vbo_orn[slot] = tq;
  }
}

__global__ void k_dex_read_pegs(int N, int render_n, const float2* __restrict__ xy_offsets,
                                const float* __restrict__ links, float* __restrict__ out_pos3) {
  const int w = blockIdx.x * blockDim.x + threadIdx.x;
  if (w >= render_n) return;
  const size_t base = size_t(7 * 52) * N + w;
  out_pos3[3 * w + 0] = links[base + size_t(0) * N] + xy_offsets[w].x;
  out_pos3[3 * w + 1] = links[base + size_t(1) * N] + xy_offsets[w].y;
  out_pos3[3 * w + 2] = links[base + size_t(2) * N];
}

struct DexCudaEval {
  int device = 0;
  int N = 0;
  int policyMode = 0;
  int steps = 0;

  int stateDim = 0, controlDim = 0, contactsDim = 0, impulsesDim = 0, paramsDim = 0;
  int rowsDim = 0, linksDim = 0, obsStride = 0, extraDim = 0, logsDim = 0, adrDim = 0, gridRes = 0;
  int prepScratchDim = 0, stepScratchDim = 0;

  cudaStream_t stream = nullptr;
  cublasHandle_t blas = nullptr;
  void* blasWs = nullptr;
  cudaGraphExec_t graphExec = nullptr;
  bool captured = false;

  // Simulation buffers
  float *dState = nullptr, *dNextState = nullptr, *dControl = nullptr, *dContacts = nullptr;
  float *dImpulses = nullptr, *dImpulsesNext = nullptr, *dParams = nullptr, *dRows = nullptr;
  float *dLinks = nullptr, *dPrepScratch = nullptr, *dStepScratch = nullptr;
  float *dObs = nullptr, *dReward = nullptr, *dActions = nullptr, *dExtra = nullptr;
  float *dLogs = nullptr, *dAdr = nullptr, *dModels = nullptr, *dGrid = nullptr;
  uint8_t *dDone = nullptr, *dTimeout = nullptr;

  // Policy weights & scratch (actor-only, compact VRAM)
  float *dMean = nullptr, *dStd = nullptr;
  bf16_t *dLstmW = nullptr, *dRW0 = nullptr, *dRW1 = nullptr, *dRW2 = nullptr;
  float *dLstmB = nullptr, *dRB0 = nullptr, *dRB1 = nullptr, *dRB2 = nullptr;
  float *dLive = nullptr, *dGates = nullptr, *dTmpF32 = nullptr, *dOut64 = nullptr;
  bf16_t *dZ = nullptr, *dEmb = nullptr, *dH0B = nullptr, *dH1B = nullptr;

  float *dUW[4] = {}, *dUB[4] = {};
  float *dUX = nullptr, *dUH0 = nullptr, *dUH1 = nullptr, *dUH2 = nullptr;

  std::vector<void*> ownedAllocs;

  DexTaskArgs taskArgs{};

  int* dPartLinkIdx = nullptr;
  int partLinkCap = 0;
  float2* dXyOffsets = nullptr;
  int xyCap = 0;
  float4 *dStagePos = nullptr, *dStageOrn = nullptr;
  int stageCap = 0;
  float* dPegStage = nullptr;
  int pegStageCap = 0;

  DexPickState* dPick = nullptr;
  DexPickState* hPick = nullptr;
  float4* hPickAnchor = nullptr;

  std::vector<float> hLogs;
};

static bool allocZero(DexCudaEval* ev, void** ptr, size_t bytes) {
  const size_t sz = std::max<size_t>(bytes, 16u);
  if (cudaMalloc(ptr, sz) != cudaSuccess) return false;
  if (cudaMemset(*ptr, 0, sz) != cudaSuccess) {
    cudaFree(*ptr);
    *ptr = nullptr;
    return false;
  }
  ev->ownedAllocs.push_back(*ptr);
  return true;
}

template <class T>
static bool uploadVec(DexCudaEval* ev, T** dst, const std::vector<T>& src) {
  if (!allocZero(ev, reinterpret_cast<void**>(dst), src.size() * sizeof(T))) return false;
  return cudaMemcpy(*dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice) == cudaSuccess;
}

static bool uploadDefaults(int N, int dim, const float* hDefaults, float* dDst, cudaStream_t stream) {
  float* dTmp = nullptr;
  if (cudaMalloc(&dTmp, size_t(dim) * sizeof(float)) != cudaSuccess) return false;
  bool ok = (cudaMemcpy(dTmp, hDefaults, size_t(dim) * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
  if (ok) {
    k_fill_soa<<<(N + 127) / 128, 128, 0, stream>>>(N, dim, dTmp, dDst);
    ok = (cudaGetLastError() == cudaSuccess) && (cudaStreamSynchronize(stream) == cudaSuccess);
  }
  cudaFree(dTmp);
  return ok;
}

static void launchPrepare(DexCudaEval* ev) {
  if (ev->policyMode == 0) {
    dex_rand_tds_prepare_0(ev->N, ev->N, ev->dState, ev->dControl, ev->dContacts, ev->dParams, ev->dRows,
                           ev->dPrepScratch, 1, ev->stream);
    dex_rand_tds_prepare_1(ev->N, ev->N, ev->dState, ev->dControl, ev->dContacts, ev->dParams, ev->dRows,
                           ev->dPrepScratch, 1, ev->stream);
    dex_rand_tds_prepare_2(ev->N, ev->N, ev->dState, ev->dControl, ev->dContacts, ev->dParams, ev->dRows,
                           ev->dPrepScratch, 1, ev->stream);
    dex_rand_tds_prepare_3(ev->N, ev->N, ev->dState, ev->dControl, ev->dContacts, ev->dParams, ev->dRows,
                           ev->dPrepScratch, 1, ev->stream);
    dex_rand_tds_prepare_4(ev->N, ev->N, ev->dState, ev->dControl, ev->dContacts, ev->dParams, ev->dRows,
                           ev->dPrepScratch, 1, ev->stream);
    dex_rand_tds_prepare_5(ev->N, ev->N, ev->dState, ev->dControl, ev->dContacts, ev->dParams, ev->dRows,
                           ev->dPrepScratch, 1, ev->stream);
  } else {
    dex_up_tds_prepare_0(ev->N, ev->N, ev->dState, ev->dControl, ev->dContacts, ev->dParams, ev->dRows,
                         ev->dPrepScratch, 1, ev->stream);
    dex_up_tds_prepare_1(ev->N, ev->N, ev->dState, ev->dControl, ev->dContacts, ev->dParams, ev->dRows,
                         ev->dPrepScratch, 1, ev->stream);
    dex_up_tds_prepare_2(ev->N, ev->N, ev->dState, ev->dControl, ev->dContacts, ev->dParams, ev->dRows,
                         ev->dPrepScratch, 1, ev->stream);
    dex_up_tds_prepare_3(ev->N, ev->N, ev->dState, ev->dControl, ev->dContacts, ev->dParams, ev->dRows,
                         ev->dPrepScratch, 1, ev->stream);
    dex_up_tds_prepare_4(ev->N, ev->N, ev->dState, ev->dControl, ev->dContacts, ev->dParams, ev->dRows,
                         ev->dPrepScratch, 1, ev->stream);
  }
}

static void launchStep(DexCudaEval* ev) {
  if (ev->policyMode == 0) {
    dex_rand_tds_step_0(ev->N, ev->N, ev->dState, ev->dControl, ev->dContacts, ev->dRows, ev->dImpulses, ev->dParams,
                        ev->dNextState, ev->dImpulsesNext, ev->dStepScratch, 1, ev->stream);
    dex_rand_tds_step_1(ev->N, ev->N, ev->dState, ev->dControl, ev->dContacts, ev->dRows, ev->dImpulses, ev->dParams,
                        ev->dNextState, ev->dImpulsesNext, ev->dStepScratch, 1, ev->stream);
    dex_rand_tds_step_2(ev->N, ev->N, ev->dState, ev->dControl, ev->dContacts, ev->dRows, ev->dImpulses, ev->dParams,
                        ev->dNextState, ev->dImpulsesNext, ev->dStepScratch, 1, ev->stream);
  } else {
    dex_up_tds_step_0(ev->N, ev->N, ev->dState, ev->dControl, ev->dContacts, ev->dRows, ev->dImpulses, ev->dParams,
                      ev->dNextState, ev->dImpulsesNext, ev->dStepScratch, 1, ev->stream);
    dex_up_tds_step_1(ev->N, ev->N, ev->dState, ev->dControl, ev->dContacts, ev->dRows, ev->dImpulses, ev->dParams,
                      ev->dNextState, ev->dImpulsesNext, ev->dStepScratch, 1, ev->stream);
    dex_up_tds_step_2(ev->N, ev->N, ev->dState, ev->dControl, ev->dContacts, ev->dRows, ev->dImpulses, ev->dParams,
                      ev->dNextState, ev->dImpulsesNext, ev->dStepScratch, 1, ev->stream);
  }
}

static void launchLinks(DexCudaEval* ev) {
  if (ev->policyMode == 0) {
    dex_rand_tds_links_0(ev->N, ev->N, ev->dState, ev->dLinks, nullptr, 1, ev->stream);
  } else {
    dex_up_tds_links_0(ev->N, ev->N, ev->dState, ev->dLinks, nullptr, 1, ev->stream);
  }
}

static bool runTask(DexCudaEval* ev, int op) {
  int rc = (ev->policyMode == 0) ? dex_rand_task(op, &ev->taskArgs, ev->stream)
                                 : dex_upright_task(op, &ev->taskArgs, ev->stream);
  if (rc != 0) {
    std::fprintf(stderr, "dex_cuda: task(%d) CUDA error %d: %s\n", op, rc, cudaGetErrorString(cudaError_t(rc)));
    return false;
  }
  return true;
}

static bool policyAct(DexCudaEval* ev) {
  const float one = 1.0f, zero = 0.0f;
  const int N = ev->N;
  if (ev->policyMode == 0) {
    k_dex_rand_pack_bf16<<<N, 256, 0, ev->stream>>>(N, ev->obsStride, ev->dObs, ev->dMean, ev->dStd, ev->dDone,
                                                    ev->dLive, ev->dZ);
    if (cublasGemmEx(ev->blas, CUBLAS_OP_N, CUBLAS_OP_N, 4 * kRandH, N, kRandK, &one, ev->dLstmW, CUDA_R_16BF,
                     4 * kRandH, ev->dZ, CUDA_R_16BF, kRandK, &zero, ev->dGates, CUDA_R_32F, 4 * kRandH,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS)
      return false;
    k_dex_rand_lstm_cell<<<N, 256, 0, ev->stream>>>(N, ev->dGates, ev->dLstmB, ev->dLive, ev->dEmb);

    // Layer 0: (N, 1024) x (1024, 512) -> ELU -> BF16 dH0B
    if (cublasGemmEx(ev->blas, CUBLAS_OP_N, CUBLAS_OP_N, 512, N, kRandH, &one, ev->dRW0, CUDA_R_16BF, 512, ev->dEmb,
                     CUDA_R_16BF, kRandH, &zero, ev->dTmpF32, CUDA_R_32F, 512, CUBLAS_COMPUTE_32F,
                     CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS)
      return false;
    k_dex_bias_elu_to_bf16<<<std::min(4096, (N * 512 + 255) / 256), 256, 0, ev->stream>>>(ev->dTmpF32, ev->dRB0,
                                                                                          ev->dH0B, N, 512);

    // Layer 1: (N, 512) x (512, 512) -> ELU -> BF16 dH1B
    if (cublasGemmEx(ev->blas, CUBLAS_OP_N, CUBLAS_OP_N, 512, N, 512, &one, ev->dRW1, CUDA_R_16BF, 512, ev->dH0B,
                     CUDA_R_16BF, 512, &zero, ev->dTmpF32, CUDA_R_32F, 512, CUBLAS_COMPUTE_32F,
                     CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS)
      return false;
    k_dex_bias_elu_to_bf16<<<std::min(4096, (N * 512 + 255) / 256), 256, 0, ev->stream>>>(ev->dTmpF32, ev->dRB1,
                                                                                          ev->dH1B, N, 512);

    // Output layer: (N, 512) x (512, 64) -> dOut64 -> actions[N, 32]
    if (cublasGemmEx(ev->blas, CUBLAS_OP_N, CUBLAS_OP_N, 64, N, 512, &one, ev->dRW2, CUDA_R_16BF, 64, ev->dH1B,
                     CUDA_R_16BF, 512, &zero, ev->dOut64, CUDA_R_32F, 64, CUBLAS_COMPUTE_32F,
                     CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS)
      return false;
    k_dex_out_act_det<<<(N * 32 + 255) / 256, 256, 0, ev->stream>>>(N, ev->dOut64, ev->dRB2, ev->dActions);
  } else {
    k_dex_up_obs_norm<<<std::min(4096, (N * kUpOa + 255) / 256), 256, 0, ev->stream>>>(N, ev->obsStride, ev->dObs,
                                                                                       ev->dMean, ev->dStd, ev->dUX);
    const int dims[5] = {kUpOa, 512, 256, 128, 64};
    float* bufs[5] = {ev->dUX, ev->dUH0, ev->dUH1, ev->dUH2, ev->dOut64};
    for (int l = 0; l < 4; ++l) {
      const int k = dims[l], n = dims[l + 1];
      if (cublasSgemm(ev->blas, CUBLAS_OP_N, CUBLAS_OP_N, n, N, k, &one, ev->dUW[l], n, bufs[l], k, &zero, bufs[l + 1],
                      n) != CUBLAS_STATUS_SUCCESS)
        return false;
      if (l < 3) {
        k_dex_bias_elu_f32<<<std::min(4096, (N * n + 255) / 256), 256, 0, ev->stream>>>(bufs[l + 1], ev->dUB[l], N, n);
      }
    }
    k_dex_out_act_det<<<(N * 32 + 255) / 256, 256, 0, ev->stream>>>(N, ev->dOut64, ev->dUB[3], ev->dActions);
  }
  return cudaGetLastError() == cudaSuccess;
}

static bool runSubstep(DexCudaEval* ev) {
  if (!runTask(ev, 2)) return false;
  launchPrepare(ev);
  launchStep(ev);
  if (ev->policyMode == 0) {
    const size_t impBytes = size_t(ev->N) * size_t(ev->impulsesDim) * sizeof(float);
    for (int k = 0; k < 3; ++k) {
      if (cudaMemcpyAsync(ev->dImpulses, ev->dImpulsesNext, impBytes, cudaMemcpyDeviceToDevice, ev->stream) !=
          cudaSuccess)
        return false;
      launchStep(ev);
    }
    if (!runTask(ev, 8)) return false;
  }
  if (!runTask(ev, 6)) return false;
  launchLinks(ev);
  if (ev->policyMode == 0) {
    if (!runTask(ev, 10)) return false;
    launchLinks(ev);
    if (!runTask(ev, 10)) return false;
    if (!runTask(ev, 12)) return false;
    launchLinks(ev);
    if (!runTask(ev, 11)) return false;
    launchLinks(ev);
    if (!runTask(ev, 9)) return false;
  }
  return cudaGetLastError() == cudaSuccess;
}

static bool runTick(DexCudaEval* ev) {
  k_dex_apply_pick<<<1, 1, 0, ev->stream>>>(ev->N, ev->dPick, ev->dState, ev->hPickAnchor);
  if (!policyAct(ev)) return false;
  if (!runTask(ev, 1)) return false;
  for (int s = 0; s < 2; ++s) {
    if (!runSubstep(ev)) return false;
  }
  if (!runTask(ev, 3)) return false;
  launchLinks(ev);
  if (!runTask(ev, 4)) return false;
  return cudaGetLastError() == cudaSuccess;
}

static void destroyEval(DexCudaEval* ev) {
  if (!ev) return;
  cudaSetDevice(ev->device);
  if (ev->stream) cudaStreamSynchronize(ev->stream);
  if (ev->graphExec) cudaGraphExecDestroy(ev->graphExec);
  if (ev->blas) cublasDestroy(ev->blas);
  for (void* p : ev->ownedAllocs)
    if (p) cudaFree(p);
  if (ev->dPartLinkIdx) cudaFree(ev->dPartLinkIdx);
  if (ev->dXyOffsets) cudaFree(ev->dXyOffsets);
  if (ev->dStagePos) cudaFree(ev->dStagePos);
  if (ev->dStageOrn) cudaFree(ev->dStageOrn);
  if (ev->dPegStage) cudaFree(ev->dPegStage);
  if (ev->hPick) cudaFreeHost(ev->hPick);
  if (ev->hPickAnchor) cudaFreeHost(ev->hPickAnchor);
  if (ev->stream) cudaStreamDestroy(ev->stream);
  delete ev;
}

}  // namespace

extern "C" {

int dex_eval_num_robot_links(void) { return kDexNumRobotLinks; }

const char* dex_eval_robot_link_name(int index) {
  if (index < 0 || index >= kDexNumRobotLinks) return "";
  return kDexRobotLinkNames[index];
}

void* dex_eval_create(int device, int num_envs, int policy_mode, unsigned int seed, float jitter_mm, int /*bf16*/,
                      const char* data_dir, const char* ckpt_path) {
  namespace fs = std::filesystem;
  const int mode = (policy_mode == 1) ? 1 : 0;
  const int N = std::max(16, ((num_envs + 15) / 16) * 16);
  const unsigned int useSeed = seed ? seed : (mode == 0 ? 583726u : 5417u);
  const std::string dir = (data_dir && data_dir[0]) ? std::string(data_dir) : std::string();

  std::string ckpt;
  if (ckpt_path && ckpt_path[0]) {
    ckpt = ckpt_path;
  } else if (!dir.empty()) {
    const std::string compact = dir + (mode == 0 ? "/dex_rand_policy.npz" : "/dex_upright_policy.npz");
    const std::string legacy =
        dir + (mode == 0 ? "/runs/peg-dat/adapt-guard/C/last.npz" : "/runs/full_peg/rank0/policy_010000.npz");
    std::error_code ec;
    ckpt = fs::is_regular_file(compact, ec) ? compact : legacy;
  }

  dex_io::NpzArchive archive;
  if (ckpt.empty() || !archive.load(ckpt)) {
    std::fprintf(stderr, "dex_cuda: failed to load policy %s\n", ckpt.c_str());
    return nullptr;
  }

  std::vector<float> fmbTri, fmbModels;
  std::vector<int32_t> fmbOffset;
  const std::string geoPath = dir.empty() ? "fmb_geometry.bin" : (dir + "/fmb_geometry.bin");
  if (!dex_io::loadFmbGeometryBin(geoPath, fmbTri, fmbOffset, fmbModels)) {
    std::fprintf(stderr, "dex_cuda: failed to load %s\n", geoPath.c_str());
    return nullptr;
  }

  DEX_CK_PTR(cudaSetDevice(device));
  auto* ev = new DexCudaEval();
  ev->device = device;
  ev->N = N;
  ev->policyMode = mode;

  if (cudaStreamCreateWithFlags(&ev->stream, cudaStreamNonBlocking) != cudaSuccess ||
      cublasCreate(&ev->blas) != CUBLAS_STATUS_SUCCESS) {
    destroyEval(ev);
    return nullptr;
  }
  cublasSetStream(ev->blas, ev->stream);
  cublasSetMathMode(ev->blas, CUBLAS_TF32_TENSOR_OP_MATH);
  const size_t wsBytes = 16u << 20;
  if (!allocZero(ev, &ev->blasWs, wsBytes) || cublasSetWorkspace(ev->blas, ev->blasWs, wsBytes) != CUBLAS_STATUS_SUCCESS) {
    destroyEval(ev);
    return nullptr;
  }

  float adr0 = 50.0f, adr1 = 0.0f, armPace = kDexRandArmPace;
  if (mode == 0) {
    dex_io::DexRandPolicyData pol;
    if (!pol.load(archive)) {
      std::fprintf(stderr, "dex_cuda: invalid Mode 0 policy %s\n", ckpt.c_str());
      destroyEval(ev);
      return nullptr;
    }
    adr0 = pol.adr0;
    adr1 = pol.adr1;
    armPace = pol.armPace;
    if (!uploadVec(ev, &ev->dMean, pol.mean) || !uploadVec(ev, &ev->dStd, pol.stdv) ||
        !uploadVec(ev, reinterpret_cast<uint16_t**>(&ev->dLstmW), pol.lstmW) ||
        !uploadVec(ev, &ev->dLstmB, pol.lstmB) ||
        !uploadVec(ev, reinterpret_cast<uint16_t**>(&ev->dRW0), pol.w0) || !uploadVec(ev, &ev->dRB0, pol.b0) ||
        !uploadVec(ev, reinterpret_cast<uint16_t**>(&ev->dRW1), pol.w1) || !uploadVec(ev, &ev->dRB1, pol.b1) ||
        !uploadVec(ev, reinterpret_cast<uint16_t**>(&ev->dRW2), pol.w2) || !uploadVec(ev, &ev->dRB2, pol.b2) ||
        !allocZero(ev, reinterpret_cast<void**>(&ev->dLive), size_t(N) * 2 * kRandH * sizeof(float)) ||
        !allocZero(ev, reinterpret_cast<void**>(&ev->dGates), size_t(N) * 4 * kRandH * sizeof(float)) ||
        !allocZero(ev, reinterpret_cast<void**>(&ev->dTmpF32), size_t(N) * 512 * sizeof(float)) ||
        !allocZero(ev, reinterpret_cast<void**>(&ev->dOut64), size_t(N) * 64 * sizeof(float)) ||
        !allocZero(ev, reinterpret_cast<void**>(&ev->dZ), size_t(N) * kRandK * sizeof(bf16_t)) ||
        !allocZero(ev, reinterpret_cast<void**>(&ev->dEmb), size_t(N) * kRandH * sizeof(bf16_t)) ||
        !allocZero(ev, reinterpret_cast<void**>(&ev->dH0B), size_t(N) * 512 * sizeof(bf16_t)) ||
        !allocZero(ev, reinterpret_cast<void**>(&ev->dH1B), size_t(N) * 512 * sizeof(bf16_t))) {
      destroyEval(ev);
      return nullptr;
    }
    ev->stateDim = kDexRandStateDim;
    ev->controlDim = kDexRandControlDim;
    ev->contactsDim = kDexRandContactsDim;
    ev->impulsesDim = kDexRandImpulsesDim;
    ev->paramsDim = kDexRandParamsDim;
    ev->rowsDim = kDexRandRowsDim;
    ev->linksDim = kDexRandLinksDim;
    ev->obsStride = kDexRandObsStride;
    ev->extraDim = kDexRandExtraDim;
    ev->logsDim = kDexRandLogsDim;
    ev->adrDim = kDexRandAdrDim;
    ev->gridRes = kDexRandGridRes;
    ev->prepScratchDim = kDexRandPrepScratch;
    ev->stepScratchDim = kDexRandStepScratch;
  } else {
    dex_io::DexUprightPolicyData pol;
    if (!pol.load(archive)) {
      std::fprintf(stderr, "dex_cuda: invalid Mode 1 policy %s\n", ckpt.c_str());
      destroyEval(ev);
      return nullptr;
    }
    if (!uploadVec(ev, &ev->dMean, pol.mean) || !uploadVec(ev, &ev->dStd, pol.stdv) ||
        !uploadVec(ev, &ev->dUW[0], pol.w[0]) || !uploadVec(ev, &ev->dUB[0], pol.b[0]) ||
        !uploadVec(ev, &ev->dUW[1], pol.w[1]) || !uploadVec(ev, &ev->dUB[1], pol.b[1]) ||
        !uploadVec(ev, &ev->dUW[2], pol.w[2]) || !uploadVec(ev, &ev->dUB[2], pol.b[2]) ||
        !uploadVec(ev, &ev->dUW[3], pol.w[3]) || !uploadVec(ev, &ev->dUB[3], pol.b[3]) ||
        !allocZero(ev, reinterpret_cast<void**>(&ev->dUX), size_t(N) * kUpOa * sizeof(float)) ||
        !allocZero(ev, reinterpret_cast<void**>(&ev->dUH0), size_t(N) * 512 * sizeof(float)) ||
        !allocZero(ev, reinterpret_cast<void**>(&ev->dUH1), size_t(N) * 256 * sizeof(float)) ||
        !allocZero(ev, reinterpret_cast<void**>(&ev->dUH2), size_t(N) * 128 * sizeof(float)) ||
        !allocZero(ev, reinterpret_cast<void**>(&ev->dOut64), size_t(N) * 64 * sizeof(float))) {
      destroyEval(ev);
      return nullptr;
    }
    ev->stateDim = kDexUpStateDim;
    ev->controlDim = kDexUpControlDim;
    ev->contactsDim = kDexUpContactsDim;
    ev->impulsesDim = kDexUpImpulsesDim;
    ev->paramsDim = kDexUpParamsDim;
    ev->rowsDim = kDexUpRowsDim;
    ev->linksDim = kDexUpLinksDim;
    ev->obsStride = kDexUpObsStride;
    ev->extraDim = kDexUpExtraDim;
    ev->logsDim = kDexUpLogsDim;
    ev->adrDim = kDexUpAdrDim;
    ev->gridRes = kDexUpGridRes;
    ev->prepScratchDim = kDexUpPrepScratch;
    ev->stepScratchDim = kDexUpStepScratch;
  }

  auto aF = [&](float** p, size_t cnt) { return allocZero(ev, reinterpret_cast<void**>(p), cnt * sizeof(float)); };
  auto aU8 = [&](uint8_t** p, size_t cnt) { return allocZero(ev, reinterpret_cast<void**>(p), cnt); };
  const size_t n = size_t(N);
  const size_t gridCells = size_t(ev->gridRes) * size_t(ev->gridRes) * size_t(ev->gridRes);
  if (!aF(&ev->dState, n * ev->stateDim) || !aF(&ev->dNextState, n * ev->stateDim) ||
      !aF(&ev->dControl, n * ev->controlDim) || !aF(&ev->dContacts, n * ev->contactsDim) ||
      !aF(&ev->dImpulses, n * ev->impulsesDim) || !aF(&ev->dImpulsesNext, n * ev->impulsesDim) ||
      !aF(&ev->dParams, n * ev->paramsDim) || !aF(&ev->dRows, n * ev->rowsDim) ||
      !aF(&ev->dLinks, n * ev->linksDim) || !aF(&ev->dPrepScratch, n * std::max(1, ev->prepScratchDim)) ||
      !aF(&ev->dStepScratch, n * std::max(1, ev->stepScratchDim)) || !aF(&ev->dObs, n * ev->obsStride) ||
      !aF(&ev->dReward, n) || !aU8(&ev->dDone, n) || !aU8(&ev->dTimeout, n) || !aF(&ev->dActions, n * 32) ||
      !aF(&ev->dExtra, n * ev->extraDim) || !aF(&ev->dLogs, n * ev->logsDim) || !aF(&ev->dAdr, size_t(ev->adrDim)) ||
      !aF(&ev->dModels, fmbModels.size()) || !aF(&ev->dGrid, gridCells) ||
      !allocZero(ev, reinterpret_cast<void**>(&ev->dPick), sizeof(DexPickState)) ||
      cudaMallocHost(&ev->hPick, sizeof(DexPickState)) != cudaSuccess ||
      cudaMallocHost(&ev->hPickAnchor, sizeof(float4)) != cudaSuccess) {
    destroyEval(ev);
    return nullptr;
  }

  *ev->hPick = DexPickState{-1, 0.f, 0.f, 0.f, 0.f, 0.f, 1.0f / 60.0f};
  *ev->hPickAnchor = make_float4(0.f, 0.f, 0.f, 0.f);
  cudaMemcpy(ev->dPick, ev->hPick, sizeof(DexPickState), cudaMemcpyHostToDevice);

  if (!uploadDefaults(N, ev->stateDim, (mode == 0) ? kDexRandDefaultState : kDexUpDefaultState, ev->dState,
                      ev->stream) ||
      !uploadDefaults(N, ev->controlDim, (mode == 0) ? kDexRandDefaultControl : kDexUpDefaultControl, ev->dControl,
                      ev->stream) ||
      !uploadDefaults(N, ev->paramsDim, (mode == 0) ? kDexRandDefaultParams : kDexUpDefaultParams, ev->dParams,
                      ev->stream)) {
    destroyEval(ev);
    return nullptr;
  }

  // Upload models & bake 3D SDF grid on GPU (~1 ms)
  if (cudaMemcpy(ev->dModels, fmbModels.data(), fmbModels.size() * sizeof(float), cudaMemcpyHostToDevice) !=
      cudaSuccess) {
    destroyEval(ev);
    return nullptr;
  }
  {
    float* dTri = nullptr;
    int32_t* dOff = nullptr;
    if (cudaMalloc(&dTri, fmbTri.size() * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&dOff, fmbOffset.size() * sizeof(int32_t)) != cudaSuccess ||
        cudaMemcpy(dTri, fmbTri.data(), fmbTri.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(dOff, fmbOffset.data(), fmbOffset.size() * sizeof(int32_t), cudaMemcpyHostToDevice) !=
            cudaSuccess) {
      cudaFree(dTri);
      cudaFree(dOff);
      destroyEval(ev);
      return nullptr;
    }
    void* gridPtrs[4] = {dTri, dOff, ev->dModels, ev->dGrid};
    if (mode == 0)
      dex_rand_build_grid(gridPtrs, 1, ev->stream);
    else
      dex_upright_build_grid(gridPtrs, 1, ev->stream);
    cudaStreamSynchronize(ev->stream);
    cudaFree(dTri);
    cudaFree(dOff);
  }

  std::vector<float> adr(size_t(ev->adrDim), 0.0f);
  if (mode == 0) {
    adr[0] = adr0;
    adr[1] = adr1;
    adr[2] = 0.0f;
    adr[3] = 1.0f;
    adr[4] = 1.0f;
    adr[5] = 0.0f;
    adr[6] = armPace;
    adr[7] = 0.0f;
  }
  cudaMemcpy(ev->dAdr, adr.data(), adr.size() * sizeof(float), cudaMemcpyHostToDevice);

  ev->taskArgs.arrays[0] = ev->dState;
  ev->taskArgs.arrays[1] = ev->dControl;
  ev->taskArgs.arrays[2] = ev->dContacts;
  ev->taskArgs.arrays[3] = ev->dImpulses;
  ev->taskArgs.arrays[4] = ev->dParams;
  ev->taskArgs.arrays[5] = ev->dLinks;
  ev->taskArgs.arrays[6] = ev->dObs;
  ev->taskArgs.arrays[7] = ev->dReward;
  ev->taskArgs.arrays[8] = ev->dDone;
  ev->taskArgs.arrays[9] = ev->dTimeout;
  ev->taskArgs.arrays[10] = ev->dActions;
  ev->taskArgs.arrays[11] = ev->dExtra;
  ev->taskArgs.arrays[12] = ev->dLogs;
  ev->taskArgs.arrays[13] = ev->dAdr;
  ev->taskArgs.arrays[14] = ev->dModels;
  ev->taskArgs.arrays[15] = ev->dGrid;
  ev->taskArgs.arrays[16] = ev->dNextState;
  ev->taskArgs.arrays[17] = ev->dImpulsesNext;
  ev->taskArgs.N = N;
  ev->taskArgs.objects = 1;
  ev->taskArgs.seed = int(useSeed);
  ev->taskArgs.limit = (mode == 0) ? kDexRandLimit : kDexUpLimit;
  ev->taskArgs.jitter = (mode == 0) ? -1.0f : (std::max(0.0f, std::min(50.0f, jitter_mm)) / 1000.0f);
  ev->taskArgs.teacher = nullptr;
  ev->taskArgs.labels = nullptr;
  ev->taskArgs.textures = nullptr;

  if (!runTask(ev, 0)) {
    destroyEval(ev);
    return nullptr;
  }
  launchLinks(ev);
  if (!runTask(ev, 4) || cudaStreamSynchronize(ev->stream) != cudaSuccess) {
    destroyEval(ev);
    return nullptr;
  }

  ev->hLogs.resize(size_t(ev->logsDim) * size_t(N));
  return ev;
}

int dex_eval_step(void* handle, int num_steps) {
  auto* ev = static_cast<DexCudaEval*>(handle);
  if (!ev || num_steps < 1) return 0;
  DEX_CK_INT(cudaSetDevice(ev->device));
  for (int s = 0; s < num_steps; ++s) {
    if (ev->steps == 0) {
      if (!runTick(ev)) return 0;
    } else if (!ev->captured) {
      DEX_CK_INT(cudaStreamSynchronize(ev->stream));
      cudaGraph_t graph = nullptr;
      DEX_CK_INT(cudaStreamBeginCapture(ev->stream, cudaStreamCaptureModeGlobal));
      const bool ok = runTick(ev);
      cudaError_t endErr = cudaStreamEndCapture(ev->stream, &graph);
      if (!ok || endErr != cudaSuccess || !graph) {
        if (graph) cudaGraphDestroy(graph);
        return 0;
      }
      cudaError_t instErr = cudaGraphInstantiateWithFlags(&ev->graphExec, graph, 0);
      cudaGraphDestroy(graph);
      if (instErr != cudaSuccess) return 0;
      ev->captured = true;
      DEX_CK_INT(cudaGraphLaunch(ev->graphExec, ev->stream));
    } else {
      DEX_CK_INT(cudaGraphLaunch(ev->graphExec, ev->stream));
    }
    ++ev->steps;
  }
  return 1;
}

int dex_eval_sync(void* handle) {
  auto* ev = static_cast<DexCudaEval*>(handle);
  if (!ev) return 0;
  DEX_CK_INT(cudaSetDevice(ev->device));
  DEX_CK_INT(cudaStreamSynchronize(ev->stream));
  return 1;
}

int dex_eval_write_vbo(void* handle, int render_n, const float* xy_offsets_2f, const int* part_link_idx, int n_parts,
                       int first_slot, uint64_t vbo_pos_ptr, uint64_t vbo_orn_ptr) {
  auto* ev = static_cast<DexCudaEval*>(handle);
  if (!ev || render_n < 1 || render_n > ev->N || !xy_offsets_2f || !part_link_idx || n_parts < 1) return 0;
  DEX_CK_INT(cudaSetDevice(ev->device));

  if (ev->xyCap < render_n) {
    if (ev->dXyOffsets) cudaFree(ev->dXyOffsets);
    DEX_CK_INT(cudaMalloc(&ev->dXyOffsets, size_t(render_n) * sizeof(float2)));
    ev->xyCap = render_n;
  }
  DEX_CK_INT(cudaMemcpyAsync(ev->dXyOffsets, xy_offsets_2f, size_t(render_n) * sizeof(float2), cudaMemcpyHostToDevice,
                             ev->stream));
  if (ev->partLinkCap < n_parts) {
    if (ev->dPartLinkIdx) cudaFree(ev->dPartLinkIdx);
    DEX_CK_INT(cudaMalloc(&ev->dPartLinkIdx, size_t(n_parts) * sizeof(int)));
    ev->partLinkCap = n_parts;
  }
  DEX_CK_INT(cudaMemcpyAsync(ev->dPartLinkIdx, part_link_idx, size_t(n_parts) * sizeof(int), cudaMemcpyHostToDevice,
                             ev->stream));

  k_dex_write_vbo<<<(render_n + 63) / 64, 64, 0, ev->stream>>>(
      ev->N, render_n, ev->dXyOffsets, ev->dPartLinkIdx, n_parts, first_slot, ev->dLinks, ev->dExtra,
      reinterpret_cast<float4*>(vbo_pos_ptr), reinterpret_cast<float4*>(vbo_orn_ptr));
  DEX_CK_INT(cudaGetLastError());
  DEX_CK_INT(cudaStreamSynchronize(ev->stream));
  return 1;
}

int dex_eval_read_transforms(void* handle, int render_n, const float* xy_offsets_2f, const int* part_link_idx,
                             int n_parts, float* out_pos3, float* out_orn4) {
  auto* ev = static_cast<DexCudaEval*>(handle);
  if (!ev || render_n < 1 || render_n > ev->N || !out_pos3 || !out_orn4) return 0;
  DEX_CK_INT(cudaSetDevice(ev->device));
  const int total = (n_parts + 4) * render_n;
  if (ev->stageCap < total) {
    if (ev->dStagePos) cudaFree(ev->dStagePos);
    if (ev->dStageOrn) cudaFree(ev->dStageOrn);
    DEX_CK_INT(cudaMalloc(&ev->dStagePos, size_t(total) * sizeof(float4)));
    DEX_CK_INT(cudaMalloc(&ev->dStageOrn, size_t(total) * sizeof(float4)));
    ev->stageCap = total;
  }
  if (!dex_eval_write_vbo(handle, render_n, xy_offsets_2f, part_link_idx, n_parts, 0,
                          reinterpret_cast<uint64_t>(ev->dStagePos), reinterpret_cast<uint64_t>(ev->dStageOrn))) {
    return 0;
  }
  std::vector<float4> hPos(static_cast<size_t>(total));
  DEX_CK_INT(cudaMemcpy(hPos.data(), ev->dStagePos, size_t(total) * sizeof(float4), cudaMemcpyDeviceToHost));
  DEX_CK_INT(cudaMemcpy(out_orn4, ev->dStageOrn, size_t(total) * sizeof(float4), cudaMemcpyDeviceToHost));
  for (int i = 0; i < total; ++i) {
    out_pos3[3 * i + 0] = hPos[i].x;
    out_pos3[3 * i + 1] = hPos[i].y;
    out_pos3[3 * i + 2] = hPos[i].z;
  }
  return 1;
}

int dex_eval_read_pegs(void* handle, int render_n, const float* xy_offsets_2f, float* out_pos3) {
  auto* ev = static_cast<DexCudaEval*>(handle);
  if (!ev || render_n < 1 || render_n > ev->N || !xy_offsets_2f || !out_pos3) return 0;
  DEX_CK_INT(cudaSetDevice(ev->device));
  if (ev->xyCap < render_n) {
    if (ev->dXyOffsets) cudaFree(ev->dXyOffsets);
    DEX_CK_INT(cudaMalloc(&ev->dXyOffsets, size_t(render_n) * sizeof(float2)));
    ev->xyCap = render_n;
  }
  if (ev->pegStageCap < render_n) {
    if (ev->dPegStage) cudaFree(ev->dPegStage);
    DEX_CK_INT(cudaMalloc(&ev->dPegStage, size_t(render_n) * 3 * sizeof(float)));
    ev->pegStageCap = render_n;
  }
  DEX_CK_INT(cudaMemcpyAsync(ev->dXyOffsets, xy_offsets_2f, size_t(render_n) * sizeof(float2), cudaMemcpyHostToDevice,
                             ev->stream));
  k_dex_read_pegs<<<(render_n + 63) / 64, 64, 0, ev->stream>>>(ev->N, render_n, ev->dXyOffsets, ev->dLinks,
                                                               ev->dPegStage);
  DEX_CK_INT(cudaGetLastError());
  DEX_CK_INT(cudaMemcpyAsync(out_pos3, ev->dPegStage, size_t(render_n) * 3 * sizeof(float), cudaMemcpyDeviceToHost,
                             ev->stream));
  DEX_CK_INT(cudaStreamSynchronize(ev->stream));
  return 1;
}

int dex_eval_set_pick(void* handle, int world, const float* target_local_3f, const float* grid_xy_2f) {
  auto* ev = static_cast<DexCudaEval*>(handle);
  if (!ev || world < 0 || world >= ev->N || !target_local_3f) return 0;
  DEX_CK_INT(cudaSetDevice(ev->device));
  ev->hPick->world = world;
  ev->hPick->tx = target_local_3f[0];
  ev->hPick->ty = target_local_3f[1];
  ev->hPick->tz = target_local_3f[2];
  ev->hPick->ox = grid_xy_2f ? grid_xy_2f[0] : 0.f;
  ev->hPick->oy = grid_xy_2f ? grid_xy_2f[1] : 0.f;
  ev->hPick->dt = 1.0f / 60.0f;
  DEX_CK_INT(cudaMemcpyAsync(ev->dPick, ev->hPick, sizeof(DexPickState), cudaMemcpyHostToDevice, ev->stream));
  return 1;
}

int dex_eval_clear_pick(void* handle) {
  auto* ev = static_cast<DexCudaEval*>(handle);
  if (!ev) return 0;
  DEX_CK_INT(cudaSetDevice(ev->device));
  ev->hPick->world = -1;
  DEX_CK_INT(cudaMemcpyAsync(ev->dPick, ev->hPick, sizeof(DexPickState), cudaMemcpyHostToDevice, ev->stream));
  return 1;
}

int dex_eval_get_pick_anchor(void* handle, float* out_world_3f) {
  auto* ev = static_cast<DexCudaEval*>(handle);
  if (!ev || !out_world_3f || ev->hPick->world < 0 || ev->hPickAnchor->w < 0.5f) return 0;
  out_world_3f[0] = ev->hPickAnchor->x;
  out_world_3f[1] = ev->hPickAnchor->y;
  out_world_3f[2] = ev->hPickAnchor->z;
  return 1;
}

int dex_eval_stats(void* handle, double* out8) {
  auto* ev = static_cast<DexCudaEval*>(handle);
  if (!ev || !out8) return 0;
  DEX_CK_INT(cudaSetDevice(ev->device));
  DEX_CK_INT(cudaStreamSynchronize(ev->stream));
  const size_t total = size_t(ev->logsDim) * size_t(ev->N);
  if (ev->hLogs.size() < total) ev->hLogs.resize(total);
  DEX_CK_INT(cudaMemcpy(ev->hLogs.data(), ev->dLogs, total * sizeof(float), cudaMemcpyDeviceToHost));

  auto fracPos = [&](int row) -> double {
    if (row < 0 || row >= ev->logsDim) return 0.0;
    int cnt = 0;
    const float* r = ev->hLogs.data() + size_t(row) * size_t(ev->N);
    for (int i = 0; i < ev->N; ++i)
      if (r[i] > 0.0f) ++cnt;
    return double(cnt) / double(ev->N);
  };
  auto countPos = [&](int row) -> double {
    if (row < 0 || row >= ev->logsDim) return 0.0;
    int cnt = 0;
    const float* r = ev->hLogs.data() + size_t(row) * size_t(ev->N);
    for (int i = 0; i < ev->N; ++i)
      if (r[i] > 0.0f) ++cnt;
    return double(cnt);
  };

  out8[0] = fracPos(5);
  out8[1] = fracPos(6);
  out8[2] = fracPos(7);
  out8[3] = countPos(9);
  if (ev->policyMode == 0) {
    out8[4] = fracPos(17);
    out8[5] = fracPos(18);
    out8[6] = 0.0;
  } else {
    out8[4] = fracPos(14);
    out8[5] = fracPos(16);
    out8[6] = fracPos(19);
  }
  out8[7] = double(ev->steps);
  return 1;
}

void dex_eval_destroy(void* handle) { destroyEval(static_cast<DexCudaEval*>(handle)); }

}  // extern "C"
