// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// dex_eval.cu: Pure C++/CUDA NVIDIA Dex (Rizon 4s + Sharpa Wave) policy evaluator shared library
// (`libdex_eval.so`) for Bullet 4 Example Browser (zero Python, zero PyTorch).
//
// Faithful C++/CUDA port of `examples/python/nvidia_dex.py`:
//   - Policy mode 0 ("randomized", default): unassisted full-DR guarded C+ recurrent LSTM policy
//     (`runs/peg-dat/adapt-guard/C/last.npz`) with 60 Hz policy / 120 Hz baked TDS + guarded DaT.
//   - Policy mode 1 ("upright"): earlier assisted upright-only feed-forward MLP policy
//     (`runs/full_peg/rank0/policy_010000.npz`) with +/- jitter_mm XY/table jitter.
//   - Single captured CUDA graph after warmup step 0.
//   - Zero-copy CUDA-GL VBO transform writer (`dex_eval_write_vbo`) for robot links, peg93,
//     board571, worktop slab, and riser.
//   - In-graph right-mouse soft-spring peg picking (`k_dex_apply_pick`) with zero idle overhead
//     and non-blocking tether anchor readback.

#include "dex_bundle.h"
#include "mmp_ppo.h"

#include <cuda_runtime.h>
#include <dlfcn.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace {

#define DEX_CK_PTR(x)                                                                             \
  do {                                                                                            \
    cudaError_t e_ = (x);                                                                         \
    if (e_ != cudaSuccess) {                                                                      \
      std::fprintf(stderr, "dex_eval CUDA error %s at %s:%d: %s\n", #x, __FILE__, __LINE__,       \
                   cudaGetErrorString(e_));                                                       \
      return nullptr;                                                                             \
    }                                                                                             \
  } while (0)

#define DEX_CK_INT(x)                                                                             \
  do {                                                                                            \
    cudaError_t e_ = (x);                                                                         \
    if (e_ != cudaSuccess) {                                                                      \
      std::fprintf(stderr, "dex_eval CUDA error %s at %s:%d: %s\n", #x, __FILE__, __LINE__,       \
                   cudaGetErrorString(e_));                                                       \
      return 0;                                                                                   \
    }                                                                                             \
  } while (0)

// -----------------------------------------------------------------------------
// Minimal CUDA Driver API loader (libcuda.so.1) for launching baked TDS cubins
// -----------------------------------------------------------------------------
using CUresult = int;
using CUmodule = void*;
using CUfunction = void*;
using CUstream = void*;

struct CuDriver {
  void* lib = nullptr;
  CUresult (*moduleLoad)(CUmodule*, const char*) = nullptr;
  CUresult (*moduleUnload)(CUmodule) = nullptr;
  CUresult (*moduleGetFunction)(CUfunction*, CUmodule, const char*) = nullptr;
  CUresult (*launchKernel)(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                           unsigned, CUstream, void**, void**) = nullptr;
  CUresult (*getErrorString)(CUresult, const char**) = nullptr;

  bool load() {
    if (lib) return true;
    lib = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!lib) lib = dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
    if (!lib) {
      std::fprintf(stderr, "dex_eval: failed to dlopen libcuda.so.1: %s\n", dlerror());
      return false;
    }
    auto sym = [&](auto& fn, const char* name) {
      fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(dlsym(lib, name));
      return fn != nullptr;
    };
    return sym(moduleLoad, "cuModuleLoad") && sym(moduleUnload, "cuModuleUnload") &&
           sym(moduleGetFunction, "cuModuleGetFunction") && sym(launchKernel, "cuLaunchKernel") &&
           sym(getErrorString, "cuGetErrorString");
  }

  const char* errStr(CUresult r) const {
    const char* s = nullptr;
    if (getErrorString && getErrorString(r, &s) == 0 && s) return s;
    return "CUDA driver error";
  }
};

static CuDriver g_cu;

// -----------------------------------------------------------------------------
// Minimal ZIP_STORED .npz + .npy reader (zero dependencies; matches numpy.savez)
// -----------------------------------------------------------------------------
struct NpyArray {
  std::string descr;
  std::vector<int64_t> shape;
  const uint8_t* data = nullptr;
  size_t nbytes = 0;

  int64_t numel() const {
    int64_t n = 1;
    for (int64_t d : shape) n *= d;
    return n;
  }
  const float* f32() const { return reinterpret_cast<const float*>(data); }
  const double* f64() const { return reinterpret_cast<const double*>(data); }
  const int64_t* i64() const { return reinterpret_cast<const int64_t*>(data); }
};

static uint16_t rdU16(const uint8_t* p) { return uint16_t(p[0]) | (uint16_t(p[1]) << 8); }
static uint32_t rdU32(const uint8_t* p) {
  return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}
static uint64_t rdU64(const uint8_t* p) {
  return uint64_t(rdU32(p)) | (uint64_t(rdU32(p + 4)) << 32);
}

static bool parseNpy(const uint8_t* buf, size_t len, NpyArray& out) {
  if (len < 10 || std::memcmp(buf, "\x93NUMPY", 6) != 0) return false;
  const uint8_t maj = buf[6];
  size_t hdrLen = 0;
  size_t pos = 0;
  if (maj == 1) {
    hdrLen = rdU16(buf + 8);
    pos = 10;
  } else if (maj == 2 || maj == 3) {
    if (len < 12) return false;
    hdrLen = rdU32(buf + 8);
    pos = 12;
  } else {
    return false;
  }
  if (pos + hdrLen > len) return false;
  std::string hdr(reinterpret_cast<const char*>(buf + pos), hdrLen);

  // Extract descr
  auto dpos = hdr.find("'descr'");
  if (dpos != std::string::npos) {
    auto c = hdr.find(':', dpos);
    auto q1 = hdr.find('\'', c);
    if (q1 == std::string::npos) q1 = hdr.find('"', c);
    if (q1 != std::string::npos) {
      auto q2 = hdr.find(hdr[q1], q1 + 1);
      if (q2 != std::string::npos) out.descr = hdr.substr(q1 + 1, q2 - q1 - 1);
    }
  }
  // Extract shape tuple
  out.shape.clear();
  auto spos = hdr.find("'shape'");
  if (spos != std::string::npos) {
    auto lp = hdr.find('(', spos);
    auto rp = hdr.find(')', lp);
    if (lp != std::string::npos && rp != std::string::npos) {
      std::string tup = hdr.substr(lp + 1, rp - lp - 1);
      const char* p = tup.c_str();
      while (*p) {
        while (*p && (*p == ' ' || *p == ',' || *p == '\t')) ++p;
        if (!*p) break;
        char* endp = nullptr;
        long long v = std::strtoll(p, &endp, 10);
        if (endp == p) break;
        out.shape.push_back(v);
        p = endp;
      }
    }
  }
  out.data = buf + pos + hdrLen;
  out.nbytes = len - (pos + hdrLen);
  return true;
}

struct NpzArchive {
  std::vector<uint8_t> raw;
  std::map<std::string, NpyArray> entries;

  bool load(const std::string& path) {
    entries.clear();
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    const std::streamsize sz = f.tellg();
    if (sz < 22) return false;
    raw.resize(size_t(sz));
    f.seekg(0, std::ios::beg);
    if (!f.read(reinterpret_cast<char*>(raw.data()), sz)) return false;

    // Find End of Central Directory (0x06054b50)
    size_t eocd = std::string::npos;
    const size_t minSearch = (raw.size() > 65557) ? (raw.size() - 65557) : 0;
    for (size_t i = raw.size() - 22; ; --i) {
      if (rdU32(raw.data() + i) == 0x06054b50u) {
        eocd = i;
        break;
      }
      if (i == minSearch) break;
    }
    if (eocd == std::string::npos) return false;

    uint64_t cdEntries = rdU16(raw.data() + eocd + 10);
    uint64_t cdOffset = rdU32(raw.data() + eocd + 16);

    // Handle ZIP64 EOCD if needed
    if (cdOffset == 0xFFFFFFFFu || cdEntries == 0xFFFFu) {
      if (eocd >= 20 && rdU32(raw.data() + eocd - 20) == 0x07064b50u) {
        uint64_t z64Off = rdU64(raw.data() + eocd - 12);
        if (z64Off + 56 <= raw.size() && rdU32(raw.data() + z64Off) == 0x06064b50u) {
          cdEntries = rdU64(raw.data() + z64Off + 32);
          cdOffset = rdU64(raw.data() + z64Off + 48);
        }
      }
    }

    size_t off = size_t(cdOffset);
    for (uint64_t e = 0; e < cdEntries && off + 46 <= raw.size(); ++e) {
      if (rdU32(raw.data() + off) != 0x02014b50u) break;
      const uint16_t method = rdU16(raw.data() + off + 10);
      uint64_t compSize = rdU32(raw.data() + off + 20);
      uint64_t uncompSize = rdU32(raw.data() + off + 24);
      const uint16_t nameLen = rdU16(raw.data() + off + 28);
      const uint16_t extraLen = rdU16(raw.data() + off + 30);
      const uint16_t commLen = rdU16(raw.data() + off + 32);
      uint64_t localOff = rdU32(raw.data() + off + 42);
      if (off + 46 + nameLen + extraLen + commLen > raw.size()) break;

      std::string name(reinterpret_cast<const char*>(raw.data() + off + 46), nameLen);
      // Parse ZIP64 extra field if any size/offset is 0xFFFFFFFF
      if (compSize == 0xFFFFFFFFu || uncompSize == 0xFFFFFFFFu || localOff == 0xFFFFFFFFu) {
        size_t ex = off + 46 + nameLen;
        const size_t exEnd = ex + extraLen;
        while (ex + 4 <= exEnd) {
          const uint16_t hid = rdU16(raw.data() + ex);
          const uint16_t hsz = rdU16(raw.data() + ex + 2);
          ex += 4;
          if (hid == 0x0001u && ex + hsz <= exEnd) {
            size_t p = ex;
            if (uncompSize == 0xFFFFFFFFu && p + 8 <= ex + hsz) { uncompSize = rdU64(raw.data() + p); p += 8; }
            if (compSize == 0xFFFFFFFFu && p + 8 <= ex + hsz) { compSize = rdU64(raw.data() + p); p += 8; }
            if (localOff == 0xFFFFFFFFu && p + 8 <= ex + hsz) { localOff = rdU64(raw.data() + p); p += 8; }
            break;
          }
          ex += hsz;
        }
      }
      off += 46 + nameLen + extraLen + commLen;

      if (method != 0) continue;  // Only uncompressed ZIP_STORED entries
      if (localOff + 30 > raw.size() || rdU32(raw.data() + localOff) != 0x04034b50u) continue;
      const uint16_t lNameLen = rdU16(raw.data() + localOff + 26);
      const uint16_t lExtraLen = rdU16(raw.data() + localOff + 28);
      const size_t dataOff = size_t(localOff) + 30 + lNameLen + lExtraLen;
      if (dataOff + uncompSize > raw.size()) continue;

      if (name.size() > 4 && name.substr(name.size() - 4) == ".npy") {
        name.resize(name.size() - 4);
      }
      NpyArray arr;
      if (parseNpy(raw.data() + dataOff, size_t(uncompSize), arr)) {
        entries[name] = std::move(arr);
      }
    }
    return !entries.empty();
  }

  const NpyArray* get(const std::string& key) const {
    auto it = entries.find(key);
    return (it == entries.end()) ? nullptr : &it->second;
  }
};

// -----------------------------------------------------------------------------
// Task ABI (matches MMP_Dex/task.cu::B) & dynamically loaded LSTM PPO ABI
// -----------------------------------------------------------------------------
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

struct LstmPpoApi {
  void* handle = nullptr;
  void* (*create)(const int*, const float*, unsigned long long, const void*, const void*, const void*,
                  const void*, void*) = nullptr;
  void (*destroy)(void*) = nullptr;
  int (*num_params)(void*) = nullptr;
  int (*dims)(void*, int*) = nullptr;
  int (*set_params)(void*, const float*) = nullptr;
  int (*set_norm)(void*, const float*, const double*) = nullptr;
  int (*set_mode)(void*, int, int) = nullptr;
  int (*act)(void*, int, void*) = nullptr;
  void (*dex_options)(void*, int, float*, int, int, float, float, double*) = nullptr;

  bool load(const std::string& soPath) {
    if (handle) return true;
    handle = dlopen(soPath.c_str(), RTLD_NOW | RTLD_LOCAL | RTLD_DEEPBIND);
    if (!handle) {
      std::fprintf(stderr, "dex_eval: dlopen(%s) failed: %s\n", soPath.c_str(), dlerror());
      return false;
    }
    auto sym = [&](auto& fn, const char* name) {
      fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(dlsym(handle, name));
      return fn != nullptr;
    };
    return sym(create, "mmp_ppo_create") && sym(destroy, "mmp_ppo_destroy") &&
           sym(num_params, "mmp_ppo_num_params") && sym(dims, "mmp_ppo_dims") &&
           sym(set_params, "mmp_ppo_set_params") && sym(set_norm, "mmp_ppo_set_norm") &&
           sym(set_mode, "mmp_ppo_set_mode") && sym(act, "mmp_ppo_act") &&
           sym(dex_options, "dex_options");
  }
};

static LstmPpoApi g_lstm;

struct DexPickState {
  int world;
  float tx, ty, tz;  // local (unshifted) target position
  float ox, oy;      // grid offset for picked world (for anchor readback)
  float dt;          // policy step dt (1/60 s)
};

// -----------------------------------------------------------------------------
// GPU helper kernels: default fill, in-graph pick spring, zero-copy VBO write
// -----------------------------------------------------------------------------
__global__ void k_fill_soa(int N, int dim, const float* __restrict__ defaults, float* __restrict__ dst) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  for (int k = 0; k < dim; ++k) {
    dst[size_t(k) * N + i] = defaults[k];
  }
}

// Critically-damped soft spring + gravity compensation matching nvidia_dex.py::_apply_pick_force,
// running inside the captured CUDA graph (early-exits in 1 branch when pick->world < 0).
__global__ void k_dex_apply_pick(int N, const DexPickState* __restrict__ pick, float* __restrict__ state,
                                 float4* __restrict__ out_anchor) {
  const int w = pick->world;
  if (w < 0 || w >= N) return;

  const float px = state[size_t(33) * N + w];
  const float py = state[size_t(34) * N + w];
  const float pz = state[size_t(35) * N + w];
  if (out_anchor) {
    *out_anchor = make_float4(px + pick->ox, py + pick->oy, pz, 1.0f);
  }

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

// Writes all dynamic instances in shape-major order directly into Bullet 4's OpenGL VBO:
//   [0 .. n_parts-1] : robot link parts (indexed via part_link_idx[p])
//   [n_parts]        : peg93 (link 52)
//   [n_parts + 1]    : board571 (extra[76..78], fixed quat (0, 0, 1, 0))
//   [n_parts + 2]    : worktop slab (extra[2..6], z = tz - 0.012)
//   [n_parts + 3]    : riser (extra[2..6], z = tz - 0.024 - 0.110)
__global__ void k_dex_write_vbo(int N, int render_n, const float2* __restrict__ xy_offsets,
                                const int* __restrict__ part_link_idx, int n_parts, int first_slot,
                                const float* __restrict__ links, const float* __restrict__ extra,
                                float4* __restrict__ vbo_pos, float4* __restrict__ vbo_orn) {
  const int w = blockIdx.x * blockDim.x + threadIdx.x;
  if (w >= render_n) return;

  const float ox = xy_offsets[w].x;
  const float oy = xy_offsets[w].y;

  // 1. Robot link meshes
  for (int p = 0; p < n_parts; ++p) {
    const int l = part_link_idx[p];
    const size_t base = size_t(7 * l) * N + w;
    const int slot = first_slot + p * render_n + w;
    vbo_pos[slot] = make_float4(links[base + size_t(0) * N] + ox, links[base + size_t(1) * N] + oy,
                                links[base + size_t(2) * N], 1.0f);
    vbo_orn[slot] = make_float4(links[base + size_t(3) * N], links[base + size_t(4) * N],
                                links[base + size_t(5) * N], links[base + size_t(6) * N]);
  }

  // 2. Peg93 (link index 52)
  {
    const size_t base = size_t(7 * 52) * N + w;
    const int slot = first_slot + n_parts * render_n + w;
    vbo_pos[slot] = make_float4(links[base + size_t(0) * N] + ox, links[base + size_t(1) * N] + oy,
                                links[base + size_t(2) * N], 1.0f);
    vbo_orn[slot] = make_float4(links[base + size_t(3) * N], links[base + size_t(4) * N],
                                links[base + size_t(5) * N], links[base + size_t(6) * N]);
  }

  // 3. Board571 (extra[76..78], fixed 180 deg Z yaw -> (0, 0, 1, 0))
  {
    const float bx = extra[size_t(76) * N + w];
    const float by = extra[size_t(77) * N + w];
    const float bz = extra[size_t(78) * N + w];
    const int slot = first_slot + (n_parts + 1) * render_n + w;
    vbo_pos[slot] = make_float4(bx + ox, by + oy, bz, 1.0f);
    vbo_orn[slot] = make_float4(0.0f, 0.0f, 1.0f, 0.0f);
  }

  // 4. Worktop slab & riser (extra[2..6] = table_z, cx, cy, cos_yaw, sin_yaw)
  const float tz = extra[size_t(2) * N + w];
  const float cx = extra[size_t(3) * N + w];
  const float cy = extra[size_t(4) * N + w];
  const float cyaw = extra[size_t(5) * N + w];
  const float syaw = extra[size_t(6) * N + w];
  const float half_yaw = 0.5f * atan2f(syaw, cyaw);
  const float4 tq = make_float4(0.0f, 0.0f, sinf(half_yaw), cosf(half_yaw));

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

// -----------------------------------------------------------------------------
// DexEval runtime state
// -----------------------------------------------------------------------------
struct DexEval {
  int device = 0;
  int N = 0;
  int policyMode = 0;  // 0 = randomized (LSTM), 1 = upright (MLP)
  int steps = 0;

  // Layout dims for active mode
  int stateDim = 0, controlDim = 0, contactsDim = 0, impulsesDim = 0, paramsDim = 0;
  int rowsDim = 0, linksDim = 0, obsStride = 0, extraDim = 0, logsDim = 0, adrDim = 0, gridRes = 0;
  int prepScratchDim = 0, stepScratchDim = 0, stepIters = 1;

  cudaStream_t stream = nullptr;
  cudaGraphExec_t graphExec = nullptr;
  bool captured = false;

  // Loaded TDS cubin modules & functions
  std::vector<CUmodule> modules;
  std::vector<CUfunction> fnPrepare;
  std::vector<CUfunction> fnStep;
  CUfunction fnLinks = nullptr;

  // Device buffers
  float *dState = nullptr, *dNextState = nullptr, *dControl = nullptr, *dContacts = nullptr;
  float *dImpulses = nullptr, *dImpulsesNext = nullptr, *dParams = nullptr, *dRows = nullptr;
  float *dLinks = nullptr, *dPrepScratch = nullptr, *dStepScratch = nullptr;
  float *dObs = nullptr, *dReward = nullptr, *dActions = nullptr, *dExtra = nullptr;
  float *dLogs = nullptr, *dAdr = nullptr, *dModels = nullptr, *dGrid = nullptr;
  uint8_t *dDone = nullptr, *dTimeout = nullptr;
  double* dMoments = nullptr;

  DexTaskArgs taskArgs{};
  void* ppo = nullptr;

  // Render/pick staging
  int* dPartLinkIdx = nullptr;
  int partLinkCap = 0;
  float2* dXyOffsets = nullptr;
  int xyCap = 0;
  float4* dStagePos = nullptr;
  float4* dStageOrn = nullptr;
  int stageCap = 0;
  float* dPegStage = nullptr;
  int pegStageCap = 0;

  // Interactive pick state
  DexPickState* dPick = nullptr;
  DexPickState* hPick = nullptr;
  float4* hPickAnchor = nullptr;

  std::vector<float> hLogs;
};

static std::string findSelfDir() {
  Dl_info info{};
  if (dladdr(reinterpret_cast<const void*>(&findSelfDir), &info) && info.dli_fname) {
    return std::filesystem::path(info.dli_fname).parent_path().string();
  }
  return "";
}

static bool launchTdsList(const std::vector<CUfunction>& fns, int N, void** params, cudaStream_t stream) {
  const unsigned block = 128;
  const unsigned grid = (unsigned(N) + block - 1u) / block;
  for (CUfunction fn : fns) {
    CUresult r = g_cu.launchKernel(fn, grid, 1, 1, block, 1, 1, 0, static_cast<CUstream>(stream), params, nullptr);
    if (r != 0) {
      std::fprintf(stderr, "dex_eval: cuLaunchKernel failed (%d): %s\n", r, g_cu.errStr(r));
      return false;
    }
  }
  return true;
}

static bool launchPrepare(DexEval* ev) {
  int N = ev->N, stride = ev->N, iters = 1;
  void* params[] = {&N, &stride, &ev->dState, &ev->dControl, &ev->dContacts, &ev->dParams,
                    &ev->dRows, &ev->dPrepScratch, &iters};
  return launchTdsList(ev->fnPrepare, ev->N, params, ev->stream);
}

static bool launchStep(DexEval* ev) {
  int N = ev->N, stride = ev->N, iters = ev->stepIters;
  void* params[] = {&N, &stride, &ev->dState, &ev->dControl, &ev->dContacts, &ev->dRows,
                    &ev->dImpulses, &ev->dParams, &ev->dNextState, &ev->dImpulsesNext,
                    &ev->dStepScratch, &iters};
  return launchTdsList(ev->fnStep, ev->N, params, ev->stream);
}

static bool launchLinks(DexEval* ev) {
  int N = ev->N, stride = ev->N, iters = 1;
  float* nullScratch = nullptr;
  void* params[] = {&N, &stride, &ev->dState, &ev->dLinks, &nullScratch, &iters};
  const unsigned block = 128;
  const unsigned grid = (unsigned(N) + block - 1u) / block;
  CUresult r = g_cu.launchKernel(ev->fnLinks, grid, 1, 1, block, 1, 1, 0,
                                 static_cast<CUstream>(ev->stream), params, nullptr);
  if (r != 0) {
    std::fprintf(stderr, "dex_eval: cuLaunchKernel(links) failed (%d): %s\n", r, g_cu.errStr(r));
    return false;
  }
  return true;
}

extern "C" int dex_rand_task(int op, void* ptr, cudaStream_t st);
extern "C" void dex_rand_build_grid(void** ptr, int num, cudaStream_t st);
extern "C" int dex_upright_task(int op, void* ptr, cudaStream_t st);
extern "C" void dex_upright_build_grid(void** ptr, int num, cudaStream_t st);

static bool runTask(DexEval* ev, int op) {
  int rc = (ev->policyMode == 0) ? dex_rand_task(op, &ev->taskArgs, ev->stream)
                                 : dex_upright_task(op, &ev->taskArgs, ev->stream);
  if (rc != 0) {
    std::fprintf(stderr, "dex_eval: task(%d) CUDA error %d: %s\n", op, rc, cudaGetErrorString(cudaError_t(rc)));
    return false;
  }
  return true;
}

static bool runSubstep(DexEval* ev) {
  if (!runTask(ev, 2)) return false;
  if (!launchPrepare(ev)) return false;
  if (!launchStep(ev)) return false;
  if (ev->policyMode == 0) {
    // 3x coupled impulse refinement + solve_fingers<false> (exact MMP_Dex/runtime.py::substep)
    const size_t impBytes = size_t(ev->N) * size_t(ev->impulsesDim) * sizeof(float);
    for (int k = 0; k < 3; ++k) {
      if (cudaMemcpyAsync(ev->dImpulses, ev->dImpulsesNext, impBytes, cudaMemcpyDeviceToDevice, ev->stream) !=
          cudaSuccess)
        return false;
      if (!launchStep(ev)) return false;
    }
    if (!runTask(ev, 8)) return false;
  }
  if (!runTask(ev, 6)) return false;
  if (!launchLinks(ev)) return false;
  if (ev->policyMode == 0) {
    // Guarded DaT + split finger clearance (exact MMP_Dex/runtime.py::substep for peg_contact=="guarded")
    if (!runTask(ev, 10)) return false;
    if (!launchLinks(ev)) return false;
    if (!runTask(ev, 10)) return false;
    if (!runTask(ev, 12)) return false;
    if (!launchLinks(ev)) return false;
    if (!runTask(ev, 11)) return false;
    if (!launchLinks(ev)) return false;
    if (!runTask(ev, 9)) return false;
  }
  return true;
}

static bool runTick(DexEval* ev) {
  // In-graph soft-spring peg pick (no-op when pick->world < 0)
  k_dex_apply_pick<<<1, 1, 0, ev->stream>>>(ev->N, ev->dPick, ev->dState, ev->hPickAnchor);

  int rc = 0;
  if (ev->policyMode == 0) {
    rc = g_lstm.act(ev->ppo, 0, ev->stream);
  } else {
    rc = mmp_ppo_act(ev->ppo, 0, ev->stream);
  }
  if (!rc) {
    std::fprintf(stderr, "dex_eval: ppo_act failed\n");
    return false;
  }

  if (!runTask(ev, 1)) return false;
  for (int s = 0; s < 2; ++s) {
    if (!runSubstep(ev)) return false;
  }
  if (!runTask(ev, 3)) return false;
  if (!launchLinks(ev)) return false;
  if (!runTask(ev, 4)) return false;
  return true;
}

static void destroyEval(DexEval* ev) {
  if (!ev) return;
  cudaSetDevice(ev->device);
  if (ev->stream) cudaStreamSynchronize(ev->stream);
  if (ev->graphExec) cudaGraphExecDestroy(ev->graphExec);
  if (ev->ppo) {
    if (ev->policyMode == 0 && g_lstm.destroy)
      g_lstm.destroy(ev->ppo);
    else if (ev->policyMode != 0)
      mmp_ppo_destroy(ev->ppo);
  }
  for (CUmodule m : ev->modules) {
    if (m && g_cu.moduleUnload) g_cu.moduleUnload(m);
  }
  auto dfree = [](void* p) {
    if (p) cudaFree(p);
  };
  dfree(ev->dState);
  dfree(ev->dNextState);
  dfree(ev->dControl);
  dfree(ev->dContacts);
  dfree(ev->dImpulses);
  dfree(ev->dImpulsesNext);
  dfree(ev->dParams);
  dfree(ev->dRows);
  dfree(ev->dLinks);
  dfree(ev->dPrepScratch);
  dfree(ev->dStepScratch);
  dfree(ev->dObs);
  dfree(ev->dReward);
  dfree(ev->dDone);
  dfree(ev->dTimeout);
  dfree(ev->dActions);
  dfree(ev->dExtra);
  dfree(ev->dLogs);
  dfree(ev->dAdr);
  dfree(ev->dModels);
  dfree(ev->dGrid);
  dfree(ev->dMoments);
  dfree(ev->dPartLinkIdx);
  dfree(ev->dXyOffsets);
  dfree(ev->dStagePos);
  dfree(ev->dStageOrn);
  dfree(ev->dPegStage);
  dfree(ev->dPick);
  if (ev->hPick) cudaFreeHost(ev->hPick);
  if (ev->hPickAnchor) cudaFreeHost(ev->hPickAnchor);
  if (ev->stream) cudaStreamDestroy(ev->stream);
  delete ev;
}

static bool loadCubins(DexEval* ev, const std::string& cubinDir, const char* const* names, int numCubins,
                       int prepSegs, int stepSegs) {
  if (!g_cu.load()) return false;
  std::map<std::string, CUfunction> fns;
  for (int i = 0; i < numCubins; ++i) {
    const std::string p = cubinDir + "/" + names[i];
    CUmodule mod = nullptr;
    CUresult r = g_cu.moduleLoad(&mod, p.c_str());
    if (r != 0 || !mod) {
      std::fprintf(stderr, "dex_eval: cuModuleLoad(%s) failed (%d): %s\n", p.c_str(), r, g_cu.errStr(r));
      return false;
    }
    ev->modules.push_back(mod);

    auto probe = [&](const std::string& sym) {
      if (fns.count(sym)) return;
      CUfunction fn = nullptr;
      if (g_cu.moduleGetFunction(&fn, mod, sym.c_str()) == 0 && fn) {
        fns[sym] = fn;
      }
    };
    for (int k = 0; k < prepSegs; ++k) probe("tds_kernel_prepare_" + std::to_string(k) + "_float");
    for (int k = 0; k < stepSegs; ++k) probe("tds_kernel_step_" + std::to_string(k) + "_float");
    probe("tds_kernel_links_0_float");
  }
  ev->fnPrepare.clear();
  for (int k = 0; k < prepSegs; ++k) {
    const std::string sym = "tds_kernel_prepare_" + std::to_string(k) + "_float";
    auto it = fns.find(sym);
    if (it == fns.end()) {
      std::fprintf(stderr, "dex_eval: missing cubin kernel %s\n", sym.c_str());
      return false;
    }
    ev->fnPrepare.push_back(it->second);
  }
  ev->fnStep.clear();
  for (int k = 0; k < stepSegs; ++k) {
    const std::string sym = "tds_kernel_step_" + std::to_string(k) + "_float";
    auto it = fns.find(sym);
    if (it == fns.end()) {
      std::fprintf(stderr, "dex_eval: missing cubin kernel %s\n", sym.c_str());
      return false;
    }
    ev->fnStep.push_back(it->second);
  }
  auto itL = fns.find("tds_kernel_links_0_float");
  if (itL == fns.end()) {
    std::fprintf(stderr, "dex_eval: missing cubin kernel tds_kernel_links_0_float\n");
    return false;
  }
  ev->fnLinks = itL->second;
  return true;
}

static bool loadFmbGeometryBin(const std::string& path, std::vector<float>& tri, std::vector<int32_t>& offset,
                               std::vector<float>& models) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;
  int32_t hdr[5] = {};
  f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
  if (!f || hdr[0] != 0x464D4247 || hdr[2] <= 0 || hdr[3] <= 0 || hdr[4] <= 0) return false;
  tri.resize(size_t(hdr[2]));
  offset.resize(size_t(hdr[3]));
  models.resize(size_t(hdr[4]));
  f.read(reinterpret_cast<char*>(tri.data()), std::streamsize(tri.size() * sizeof(float)));
  f.read(reinterpret_cast<char*>(offset.data()), std::streamsize(offset.size() * sizeof(int32_t)));
  f.read(reinterpret_cast<char*>(models.data()), std::streamsize(models.size() * sizeof(float)));
  return bool(f);
}

static bool uploadDefaults(int N, int dim, const float* hDefaults, float* dDst, cudaStream_t stream) {
  float* dTmp = nullptr;
  if (cudaMalloc(&dTmp, size_t(dim) * sizeof(float)) != cudaSuccess) return false;
  bool ok = (cudaMemcpy(dTmp, hDefaults, size_t(dim) * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
  if (ok) {
    const int blk = (N + 127) / 128;
    k_fill_soa<<<blk, 128, 0, stream>>>(N, dim, dTmp, dDst);
    ok = (cudaGetLastError() == cudaSuccess) && (cudaStreamSynchronize(stream) == cudaSuccess);
  }
  cudaFree(dTmp);
  return ok;
}

}  // namespace

extern "C" {

int dex_eval_num_robot_links(void) { return kDexNumRobotLinks; }

const char* dex_eval_robot_link_name(int index) {
  if (index < 0 || index >= kDexNumRobotLinks) return "";
  return kDexRobotLinkNames[index];
}

// Create a pure C++/CUDA NVIDIA Dex evaluator instance.
//   device:      CUDA device ordinal (matching active GL context)
//   num_envs:    parallel worlds (rounded up to multiple of 16)
//   policy_mode: 0 = randomized 3D pose (guarded C+ LSTM), 1 = upright assisted (MLP)
//   seed:        episode RNG seed (0 -> default for mode)
//   jitter_mm:   table/XY jitter in mm for upright mode (ignored in randomized mode)
//   bf16:        enable BF16 Tensor Cores (forced on in randomized LSTM mode)
//   dex_root:    path to MMP_Dex repo (or nullptr/empty for default baked path)
//   ckpt_path:   optional explicit checkpoint .npz override (or nullptr/empty for mode default)
void* dex_eval_create(int device, int num_envs, int policy_mode, unsigned int seed, float jitter_mm, int bf16,
                      const char* dex_root, const char* ckpt_path) {
  namespace fs = std::filesystem;
  const int mode = (policy_mode == 1) ? 1 : 0;
  const int N = std::max(16, ((num_envs + 15) / 16) * 16);
  const unsigned int useSeed = seed ? seed : (mode == 0 ? 583726u : 5417u);

  const std::string selfDir = findSelfDir();
  std::string bundleDir = kDexBundleDir;
  if (!fs::is_directory(bundleDir) && !selfDir.empty() && fs::is_directory(selfDir + "/dex_bundle")) {
    bundleDir = selfDir + "/dex_bundle";
  }
  std::string rootDir = (dex_root && dex_root[0]) ? std::string(dex_root) : std::string(kDexDefaultRoot);

  std::string checkpoint;
  if (ckpt_path && ckpt_path[0]) {
    checkpoint = ckpt_path;
  } else if (mode == 0) {
    checkpoint = rootDir + "/runs/peg-dat/adapt-guard/C/last.npz";
  } else {
    checkpoint = rootDir + "/runs/full_peg/rank0/policy_010000.npz";
  }

  NpzArchive ckpt;
  if (!ckpt.load(checkpoint)) {
    std::fprintf(stderr, "dex_eval: failed to load checkpoint %s\n", checkpoint.c_str());
    return nullptr;
  }

  std::vector<float> fmbTri, fmbModels;
  std::vector<int32_t> fmbOffset;
  if (!loadFmbGeometryBin(bundleDir + "/fmb_geometry.bin", fmbTri, fmbOffset, fmbModels)) {
    std::fprintf(stderr, "dex_eval: failed to load %s/fmb_geometry.bin\n", bundleDir.c_str());
    return nullptr;
  }

  // Ensure CUDA runtime primary context is active on `device` before loading Driver API cubins.
  DEX_CK_PTR(cudaSetDevice(device));
  DEX_CK_PTR(cudaFree(0));

  auto* ev = new DexEval();
  ev->device = device;
  ev->N = N;
  ev->policyMode = mode;

  if (cudaStreamCreateWithFlags(&ev->stream, cudaStreamNonBlocking) != cudaSuccess) {
    destroyEval(ev);
    return nullptr;
  }

  if (mode == 0) {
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
    ev->stepIters = kDexRandStepIters;
    if (!loadCubins(ev, bundleDir + "/cubins_rand", kDexRandCubins, kDexRandNumCubins, kDexRandPrepSegs,
                    kDexRandStepSegs)) {
      destroyEval(ev);
      return nullptr;
    }
  } else {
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
    ev->stepIters = kDexUpStepIters;
    if (!loadCubins(ev, bundleDir + "/cubins_upright", kDexUpCubins, kDexUpNumCubins, kDexUpPrepSegs,
                    kDexUpStepSegs)) {
      destroyEval(ev);
      return nullptr;
    }
  }

  auto allocZero = [&](auto** ptr, size_t count) -> bool {
    const size_t bytes = count * sizeof(**ptr);
    if (cudaMalloc(ptr, bytes) != cudaSuccess) return false;
    return cudaMemset(*ptr, 0, bytes) == cudaSuccess;
  };

  const size_t n = size_t(N);
  const size_t gridCells = size_t(ev->gridRes) * size_t(ev->gridRes) * size_t(ev->gridRes);
  if (!allocZero(&ev->dState, n * ev->stateDim) || !allocZero(&ev->dNextState, n * ev->stateDim) ||
      !allocZero(&ev->dControl, n * ev->controlDim) || !allocZero(&ev->dContacts, n * ev->contactsDim) ||
      !allocZero(&ev->dImpulses, n * ev->impulsesDim) || !allocZero(&ev->dImpulsesNext, n * ev->impulsesDim) ||
      !allocZero(&ev->dParams, n * ev->paramsDim) || !allocZero(&ev->dRows, n * ev->rowsDim) ||
      !allocZero(&ev->dLinks, n * ev->linksDim) ||
      !allocZero(&ev->dPrepScratch, n * std::max(1, ev->prepScratchDim)) ||
      !allocZero(&ev->dStepScratch, n * std::max(1, ev->stepScratchDim)) ||
      !allocZero(&ev->dObs, n * ev->obsStride) || !allocZero(&ev->dReward, n) ||
      !allocZero(&ev->dDone, n) || !allocZero(&ev->dTimeout, n) || !allocZero(&ev->dActions, n * 32) ||
      !allocZero(&ev->dExtra, n * ev->extraDim) || !allocZero(&ev->dLogs, n * ev->logsDim) ||
      !allocZero(&ev->dAdr, size_t(ev->adrDim)) || !allocZero(&ev->dModels, fmbModels.size()) ||
      !allocZero(&ev->dGrid, gridCells) || !allocZero(&ev->dPick, 1) ||
      cudaMallocHost(&ev->hPick, sizeof(DexPickState)) != cudaSuccess ||
      cudaMallocHost(&ev->hPickAnchor, sizeof(float4)) != cudaSuccess) {
    std::fprintf(stderr, "dex_eval: GPU buffer allocation failed for N=%d\n", N);
    destroyEval(ev);
    return nullptr;
  }

  // Initialize pick state as inactive
  *ev->hPick = DexPickState{-1, 0.f, 0.f, 0.f, 0.f, 0.f, 1.0f / 60.0f};
  *ev->hPickAnchor = make_float4(0.f, 0.f, 0.f, 0.f);
  cudaMemcpy(ev->dPick, ev->hPick, sizeof(DexPickState), cudaMemcpyHostToDevice);

  // Fill baked default state / control / params
  const float* defS = (mode == 0) ? kDexRandDefaultState : kDexUpDefaultState;
  const float* defU = (mode == 0) ? kDexRandDefaultControl : kDexUpDefaultControl;
  const float* defP = (mode == 0) ? kDexRandDefaultParams : kDexUpDefaultParams;
  if (!uploadDefaults(N, ev->stateDim, defS, ev->dState, ev->stream) ||
      !uploadDefaults(N, ev->controlDim, defU, ev->dControl, ev->stream) ||
      !uploadDefaults(N, ev->paramsDim, defP, ev->dParams, ev->stream)) {
    destroyEval(ev);
    return nullptr;
  }

  // Upload models & build 3D SDF collision grid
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

  // Initialize ADR buffer (matching runtime.py + adept_native.restore)
  std::vector<float> adr(size_t(ev->adrDim), 0.0f);
  if (mode == 0) {
    adr[0] = 50.0f;
    adr[1] = 0.0f;
    adr[2] = 0.0f;  // advance = False in eval_only
    adr[3] = 1.0f;  // gravity = 1.0
    adr[4] = 1.0f;  // slow = 1.0
    adr[5] = 0.0f;  // guidance = 0.0
    adr[6] = kDexRandArmPace;
    adr[7] = 0.0f;
    if (const NpyArray* zAdr = ckpt.get("adr"); zAdr && zAdr->numel() >= 2) {
      adr[0] = zAdr->f32()[0];
      adr[1] = zAdr->f32()[1];
    }
    if (const NpyArray* zPace = ckpt.get("arm_pace"); zPace && zPace->numel() >= 1) {
      adr[6] = float(zPace->descr.find("f8") != std::string::npos ? zPace->f64()[0] : zPace->f32()[0]);
    }
  } else {
    adr[0] = 0.0f;
    adr[1] = 0.0f;
    adr[2] = 0.0f;
  }
  cudaMemcpy(ev->dAdr, adr.data(), adr.size() * sizeof(float), cudaMemcpyHostToDevice);

  // Pack DexTaskArgs (exact runtime.py order)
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
  ev->taskArgs.jitter = (mode == 0) ? -1.0f : (std::clamp(jitter_mm, 0.0f, 50.0f) / 1000.0f);
  ev->taskArgs.teacher = nullptr;
  ev->taskArgs.labels = nullptr;
  ev->taskArgs.textures = nullptr;

  // Initial reset + FK + initial observations
  if (!runTask(ev, 0) || !launchLinks(ev) || !runTask(ev, 4) || cudaStreamSynchronize(ev->stream) != cudaSuccess) {
    destroyEval(ev);
    return nullptr;
  }

  // Create PPO evaluator & load checkpoint weights + normalizers
  const NpyArray* zParams = ckpt.get("params");
  const NpyArray* zActor = ckpt.get("actor");
  const NpyArray* zCritic = ckpt.get("critic");
  const NpyArray* zCount = ckpt.get("count");
  if (!zParams || !zActor || !zCritic || !zCount) {
    std::fprintf(stderr, "dex_eval: checkpoint %s missing params/actor/critic/count\n", checkpoint.c_str());
    destroyEval(ev);
    return nullptr;
  }
  const double normCount = (zCount->descr.find("f8") != std::string::npos) ? zCount->f64()[0]
                           : (zCount->descr.find("f4") != std::string::npos) ? double(zCount->f32()[0])
                                                                             : double(zCount->i64()[0]);

  if (mode == 0) {
    // Load sibling libdex_lstm_ppo.so
    std::string lstmSo = selfDir.empty() ? "libdex_lstm_ppo.so" : (selfDir + "/libdex_lstm_ppo.so");
    if (!g_lstm.load(lstmSo)) {
      destroyEval(ev);
      return nullptr;
    }
    const int ints[] = {
        N, 16, kDexRandOa, kDexRandOc, 29,
        2, 512, 512,
        2, 1024, 512,
        4, 4, 1, 0, 1,
        1, 3, 1, 1, 0,  // gemm_api=1, streams=3, epi=1, bf16=1, norm_per_step=0
    };
    const float floats[] = {
        0.05f, 0.998f, 0.95f, 1.0f, 0.002f, 1e-5f, 1.0f, 0.0155f, 1e-6f, 1e6f,
    };
    ev->ppo = g_lstm.create(ints, floats, useSeed, ev->dObs, ev->dReward, ev->dDone, ev->dTimeout, ev->dActions);
    if (!ev->ppo) {
      std::fprintf(stderr, "dex_eval: LSTM mmp_ppo_create failed\n");
      destroyEval(ev);
      return nullptr;
    }
    if (!allocZero(&ev->dMoments, 11)) {
      destroyEval(ev);
      return nullptr;
    }
    double hMom[11] = {0.0, 0.0, 1.0};
    if (const NpyArray* zMom = ckpt.get("moments"); zMom && zMom->numel() == 11) {
      std::memcpy(hMom, zMom->f64(), sizeof(hMom));
    }
    cudaMemcpy(ev->dMoments, hMom, sizeof(hMom), cudaMemcpyHostToDevice);
    g_lstm.dex_options(ev->ppo, 0, nullptr, 20, 200000, 5e-5f, 0.005f, ev->dMoments);

    const int expectedParams = g_lstm.num_params(ev->ppo);
    if (zParams->numel() != expectedParams) {
      std::fprintf(stderr, "dex_eval: LSTM param count mismatch (%lld vs %d)\n",
                   (long long)zParams->numel(), expectedParams);
      destroyEval(ev);
      return nullptr;
    }
    if (!g_lstm.set_params(ev->ppo, zParams->f32())) {
      destroyEval(ev);
      return nullptr;
    }
    int dims[10] = {};
    g_lstm.dims(ev->ppo, dims);
    const int O = dims[0];
    std::vector<float> nrm(size_t(3 * O), 0.0f);
    std::fill(nrm.begin() + O, nrm.end(), 1.0f);
    // In checkpoint: row 0 = mean, row 1 = std, row 2 = var; in q->nrm: row 0 = mean, row 1 = var, row 2 = std.
    const float* am = zActor->f32();
    const float* as = am + kDexRandOa;
    const float* av = am + 2 * kDexRandOa;
    std::memcpy(nrm.data() + 0 * O, am, kDexRandOa * sizeof(float));
    std::memcpy(nrm.data() + 1 * O, av, kDexRandOa * sizeof(float));
    std::memcpy(nrm.data() + 2 * O, as, kDexRandOa * sizeof(float));
    const float* cm = zCritic->f32();
    const float* cs = cm + kDexRandOc;
    const float* cv = cm + 2 * kDexRandOc;
    std::memcpy(nrm.data() + 0 * O + kDexRandOa, cm, kDexRandOc * sizeof(float));
    std::memcpy(nrm.data() + 1 * O + kDexRandOa, cv, kDexRandOc * sizeof(float));
    std::memcpy(nrm.data() + 2 * O + kDexRandOa, cs, kDexRandOc * sizeof(float));
    if (!g_lstm.set_norm(ev->ppo, nrm.data(), &normCount)) {
      destroyEval(ev);
      return nullptr;
    }
    g_lstm.set_mode(ev->ppo, 1, 0);
  } else {
    MmpPpoConfig cfg = mmp_ppo_config_default();
    cfg.num_envs = N;
    cfg.num_steps_per_env = 4;
    cfg.obs_actor_dim = kDexUpOa;
    cfg.obs_critic_dim = kDexUpOc;
    cfg.act_dim = 29;
    cfg.num_actor_hidden = 3;
    cfg.actor_hidden[0] = 512;
    cfg.actor_hidden[1] = 256;
    cfg.actor_hidden[2] = 128;
    cfg.num_critic_hidden = 4;
    cfg.critic_hidden[0] = 512;
    cfg.critic_hidden[1] = 512;
    cfg.critic_hidden[2] = 256;
    cfg.critic_hidden[3] = 128;
    cfg.epochs = 5;
    cfg.minibatches = 4;
    cfg.clipped_value = 1;
    cfg.adaptive_lr = 0;
    cfg.tf32 = 1;
    cfg.gemm_api = 1;
    cfg.streams = 3;
    cfg.epi = 1;
    cfg.bf16 = bf16 ? 1 : 0;
    cfg.obs_norm_mode = MMP_PPO_NORM_PER_STEP;
    cfg.std_mode = MMP_PPO_STD_HETEROSCEDASTIC;
    cfg.clip_param = 0.2f;
    cfg.gamma = 0.99f;
    cfg.lam = 0.95f;
    cfg.value_loss_coef = 2.0f;
    cfg.entropy_coef = 0.0002f;
    cfg.learning_rate = 1e-4f;
    cfg.max_grad_norm = 1.0f;
    cfg.std_min = 0.1f;
    cfg.std_max = 1.5f;
    cfg.obs_clip = 0.0f;

    ev->ppo = mmp_ppo_create_cfg(&cfg, useSeed, ev->dObs, ev->dReward, ev->dDone, ev->dTimeout, ev->dActions);
    if (!ev->ppo) {
      std::fprintf(stderr, "dex_eval: upright mmp_ppo_create_cfg failed\n");
      destroyEval(ev);
      return nullptr;
    }
    const int expectedParams = mmp_ppo_num_params(ev->ppo);
    if (zParams->numel() != expectedParams) {
      std::fprintf(stderr, "dex_eval: upright param count mismatch (%lld vs %d)\n",
                   (long long)zParams->numel(), expectedParams);
      destroyEval(ev);
      return nullptr;
    }
    if (!mmp_ppo_set_params(ev->ppo, zParams->f32())) {
      destroyEval(ev);
      return nullptr;
    }
    int dims[10] = {};
    mmp_ppo_dims(ev->ppo, dims);
    const int O = dims[0];
    std::vector<float> nrm(size_t(3 * O), 0.0f);
    std::fill(nrm.begin() + O, nrm.end(), 1.0f);
    const float* am = zActor->f32();
    const float* as = am + kDexUpOa;
    const float* av = am + 2 * kDexUpOa;
    std::memcpy(nrm.data() + 0 * O, am, kDexUpOa * sizeof(float));
    std::memcpy(nrm.data() + 1 * O, av, kDexUpOa * sizeof(float));
    std::memcpy(nrm.data() + 2 * O, as, kDexUpOa * sizeof(float));
    const float* cm = zCritic->f32();
    const float* cs = cm + kDexUpOc;
    const float* cv = cm + 2 * kDexUpOc;
    std::memcpy(nrm.data() + 0 * O + kDexUpOa, cm, kDexUpOc * sizeof(float));
    std::memcpy(nrm.data() + 1 * O + kDexUpOa, cv, kDexUpOc * sizeof(float));
    std::memcpy(nrm.data() + 2 * O + kDexUpOa, cs, kDexUpOc * sizeof(float));
    if (!mmp_ppo_set_norm(ev->ppo, nrm.data(), &normCount)) {
      destroyEval(ev);
      return nullptr;
    }
    mmp_ppo_set_mode(ev->ppo, 1, 0);
  }

  cudaDeviceSynchronize();
  ev->hLogs.resize(size_t(ev->logsDim) * size_t(N));
  return ev;
}

int dex_eval_step(void* handle, int num_steps) {
  auto* ev = static_cast<DexEval*>(handle);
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
  auto* ev = static_cast<DexEval*>(handle);
  if (!ev) return 0;
  DEX_CK_INT(cudaSetDevice(ev->device));
  DEX_CK_INT(cudaStreamSynchronize(ev->stream));
  return 1;
}

// Writes all dynamic transforms directly into Bullet 4's mapped CUDA-GL VBO (zero-copy).
// Order: [0..n_parts-1] robot link meshes, [n_parts] peg93, [n_parts+1] board571,
//        [n_parts+2] worktop slab, [n_parts+3] riser.
int dex_eval_write_vbo(void* handle, int render_n, const float* xy_offsets_2f, const int* part_link_idx,
                       int n_parts, int first_slot, uint64_t vbo_pos_ptr, uint64_t vbo_orn_ptr) {
  auto* ev = static_cast<DexEval*>(handle);
  if (!ev || render_n < 1 || render_n > ev->N || !xy_offsets_2f || !part_link_idx || n_parts < 1) return 0;
  DEX_CK_INT(cudaSetDevice(ev->device));

  if (ev->xyCap < render_n) {
    if (ev->dXyOffsets) cudaFree(ev->dXyOffsets);
    DEX_CK_INT(cudaMalloc(&ev->dXyOffsets, size_t(render_n) * sizeof(float2)));
    ev->xyCap = render_n;
  }
  DEX_CK_INT(cudaMemcpyAsync(ev->dXyOffsets, xy_offsets_2f, size_t(render_n) * sizeof(float2),
                             cudaMemcpyHostToDevice, ev->stream));

  if (ev->partLinkCap < n_parts) {
    if (ev->dPartLinkIdx) cudaFree(ev->dPartLinkIdx);
    DEX_CK_INT(cudaMalloc(&ev->dPartLinkIdx, size_t(n_parts) * sizeof(int)));
    ev->partLinkCap = n_parts;
  }
  DEX_CK_INT(cudaMemcpyAsync(ev->dPartLinkIdx, part_link_idx, size_t(n_parts) * sizeof(int),
                             cudaMemcpyHostToDevice, ev->stream));

  const int blk = (render_n + 63) / 64;
  k_dex_write_vbo<<<blk, 64, 0, ev->stream>>>(
      ev->N, render_n, ev->dXyOffsets, ev->dPartLinkIdx, n_parts, first_slot, ev->dLinks, ev->dExtra,
      reinterpret_cast<float4*>(vbo_pos_ptr), reinterpret_cast<float4*>(vbo_orn_ptr));
  DEX_CK_INT(cudaGetLastError());
  DEX_CK_INT(cudaStreamSynchronize(ev->stream));
  return 1;
}

int dex_eval_read_transforms(void* handle, int render_n, const float* xy_offsets_2f, const int* part_link_idx,
                             int n_parts, float* out_pos3, float* out_orn4) {
  auto* ev = static_cast<DexEval*>(handle);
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
                          reinterpret_cast<uint64_t>(ev->dStagePos),
                          reinterpret_cast<uint64_t>(ev->dStageOrn))) {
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

// Read world-space peg93 positions for only `render_n` worlds (called once on right-click pick).
int dex_eval_read_pegs(void* handle, int render_n, const float* xy_offsets_2f, float* out_pos3) {
  auto* ev = static_cast<DexEval*>(handle);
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
  DEX_CK_INT(cudaMemcpyAsync(ev->dXyOffsets, xy_offsets_2f, size_t(render_n) * sizeof(float2),
                             cudaMemcpyHostToDevice, ev->stream));
  const int blk = (render_n + 63) / 64;
  k_dex_read_pegs<<<blk, 64, 0, ev->stream>>>(ev->N, render_n, ev->dXyOffsets, ev->dLinks, ev->dPegStage);
  DEX_CK_INT(cudaGetLastError());
  DEX_CK_INT(cudaMemcpyAsync(out_pos3, ev->dPegStage, size_t(render_n) * 3 * sizeof(float),
                             cudaMemcpyDeviceToHost, ev->stream));
  DEX_CK_INT(cudaStreamSynchronize(ev->stream));
  return 1;
}

// Async H2D update of the in-graph peg pick spring (zero blocking sync while dragging!).
int dex_eval_set_pick(void* handle, int world, const float* target_local_3f, const float* grid_xy_2f) {
  auto* ev = static_cast<DexEval*>(handle);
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
  auto* ev = static_cast<DexEval*>(handle);
  if (!ev) return 0;
  DEX_CK_INT(cudaSetDevice(ev->device));
  ev->hPick->world = -1;
  DEX_CK_INT(cudaMemcpyAsync(ev->dPick, ev->hPick, sizeof(DexPickState), cudaMemcpyHostToDevice, ev->stream));
  return 1;
}

// Non-blocking read of the latest world-space peg anchor updated by k_dex_apply_pick.
int dex_eval_get_pick_anchor(void* handle, float* out_world_3f) {
  auto* ev = static_cast<DexEval*>(handle);
  if (!ev || !out_world_3f || ev->hPick->world < 0 || ev->hPickAnchor->w < 0.5f) return 0;
  out_world_3f[0] = ev->hPickAnchor->x;
  out_world_3f[1] = ev->hPickAnchor->y;
  out_world_3f[2] = ev->hPickAnchor->z;
  return 1;
}

// Fill out[8]:
//   [0] success_rate (socket)   [1] holds_rate (2s holds)  [2] failure_rate  [3] invalid_count
//   [4] pickup_rate (upright) or pinch_rate (rand)
//   [5] seated_rate (upright) or lift_rate  (rand)
//   [6] cleared_rate (upright) or 0
//   [7] steps
int dex_eval_stats(void* handle, double* out8) {
  auto* ev = static_cast<DexEval*>(handle);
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
    for (int i = 0; i < ev->N; ++i) {
      if (r[i] > 0.0f) ++cnt;
    }
    return double(cnt) / double(ev->N);
  };
  auto countPos = [&](int row) -> double {
    if (row < 0 || row >= ev->logsDim) return 0.0;
    int cnt = 0;
    const float* r = ev->hLogs.data() + size_t(row) * size_t(ev->N);
    for (int i = 0; i < ev->N; ++i) {
      if (r[i] > 0.0f) ++cnt;
    }
    return double(cnt);
  };

  out8[0] = fracPos(5);   // success
  out8[1] = fracPos(6);   // holds
  out8[2] = fracPos(7);   // failures
  out8[3] = countPos(9);  // invalid
  if (ev->policyMode == 0) {
    out8[4] = fracPos(17);  // pinches
    out8[5] = fracPos(18);  // lifts
    out8[6] = 0.0;
  } else {
    out8[4] = fracPos(14);  // pickup
    out8[5] = fracPos(16);  // seated
    out8[6] = fracPos(19);  // cleared
  }
  out8[7] = double(ev->steps);
  return 1;
}

void dex_eval_destroy(void* handle) { destroyEval(static_cast<DexEval*>(handle)); }

}  // extern "C"
