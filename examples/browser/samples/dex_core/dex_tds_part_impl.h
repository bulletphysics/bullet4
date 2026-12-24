// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Per-part compilation wrapper for NVIDIA Dex baked TDS kernels (one single source for both CPU and CUDA).
// Included by dex_core/tds_parts/{rand_p*,upright_p*}.cu with TDS_KERNEL_PART and DEX_TDS_MODE defined.
#pragma once

#include "dex_tds_api.h"

#ifdef __CUDACC__
#include <cuda_runtime.h>
#define TDS_KERNELS_FLOAT 1
#if DEX_TDS_MODE == 0
#define tds_kernel_prepare_0_float dex_rand_cu_prepare_0_float
#define tds_kernel_prepare_1_float dex_rand_cu_prepare_1_float
#define tds_kernel_prepare_2_float dex_rand_cu_prepare_2_float
#define tds_kernel_prepare_3_float dex_rand_cu_prepare_3_float
#define tds_kernel_prepare_4_float dex_rand_cu_prepare_4_float
#define tds_kernel_prepare_5_float dex_rand_cu_prepare_5_float
#define tds_kernel_step_0_float dex_rand_cu_step_0_float
#define tds_kernel_step_1_float dex_rand_cu_step_1_float
#define tds_kernel_step_2_float dex_rand_cu_step_2_float
#define tds_kernel_poses_0_float dex_rand_cu_poses_0_float
#define tds_kernel_links_0_float dex_rand_cu_links_0_float
#include "rand/kernels_cuda.cu"
#else
#define tds_kernel_prepare_0_float dex_up_cu_prepare_0_float
#define tds_kernel_prepare_1_float dex_up_cu_prepare_1_float
#define tds_kernel_prepare_2_float dex_up_cu_prepare_2_float
#define tds_kernel_prepare_3_float dex_up_cu_prepare_3_float
#define tds_kernel_prepare_4_float dex_up_cu_prepare_4_float
#define tds_kernel_step_0_float dex_up_cu_step_0_float
#define tds_kernel_step_1_float dex_up_cu_step_1_float
#define tds_kernel_step_2_float dex_up_cu_step_2_float
#define tds_kernel_poses_0_float dex_up_cu_poses_0_float
#define tds_kernel_links_0_float dex_up_cu_links_0_float
#include "upright/kernels_cuda.cu"
#endif

#define DEX_DEF_PREP(prefix, k)                                                                                   \
  extern "C" void prefix##_tds_prepare_##k(int N, int stride, const float* state, const float* control,           \
                                           const float* contacts, const float* params, float* rows,               \
                                           float* scratch, int iters, void* stream) {                             \
    const int grid = (N + 127) / 128;                                                                             \
    prefix##_cu_prepare_##k##_float<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(                         \
        N, stride, state, control, contacts, params, rows, scratch, iters);                                       \
  }
#define DEX_DEF_STEP(prefix, k)                                                                                   \
  extern "C" void prefix##_tds_step_##k(int N, int stride, const float* state, const float* control,              \
                                        const float* contacts, const float* rows, const float* impulses,          \
                                        const float* params, float* next_state, float* impulses_next,             \
                                        float* scratch, int iters, void* stream) {                                \
    const int grid = (N + 127) / 128;                                                                             \
    prefix##_cu_step_##k##_float<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(                            \
        N, stride, state, control, contacts, rows, impulses, params, next_state, impulses_next, scratch, iters);  \
  }
#define DEX_DEF_LINKS(prefix)                                                                                     \
  extern "C" void prefix##_tds_links_0(int N, int stride, const float* state, float* links, float* scratch,       \
                                       int iters, void* stream) {                                                 \
    const int grid = (N + 127) / 128;                                                                             \
    prefix##_cu_links_0_float<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(N, stride, state, links,       \
                                                                                   scratch, iters);               \
  }

#else  // Portable C++17 CPU compilation of the exact same generated math

#include <cmath>
#if defined(_MSC_VER) && !defined(__restrict__)
#define __restrict__ __restrict
#endif
#define __device__
#define __forceinline__ inline
#define __global__

#if DEX_TDS_MODE == 0
namespace mmp_dex_fmb_pads_v1_arm_kernels {
using std::cos;
using std::fabs;
using std::sin;
using std::sqrt;
}  // namespace mmp_dex_fmb_pads_v1_arm_kernels
#include "rand/kernels_cuda.cu"
#define DEX_TDS_NS mmp_dex_fmb_pads_v1_arm_kernels
#else
namespace mmp_dex_fmb_v1_kernels {
using std::cos;
using std::fabs;
using std::sin;
using std::sqrt;
}  // namespace mmp_dex_fmb_v1_kernels
#include "upright/kernels_cuda.cu"
#define DEX_TDS_NS mmp_dex_fmb_v1_kernels
#endif

#define DEX_DEF_PREP(prefix, k)                                                                                   \
  extern "C" void prefix##_tds_prepare_##k(int N, int stride, const float* state, const float* control,           \
                                           const float* contacts, const float* params, float* rows,               \
                                           float* scratch, int, void*) {                                          \
    for (int i = 0; i < N; ++i)                                                                                   \
      DEX_TDS_NS::prepare_##k<float>(stride, state + i, control + i, contacts + i, params + i, rows + i,          \
                                     scratch + i, stride);                                                        \
  }
#define DEX_DEF_STEP(prefix, k)                                                                                   \
  extern "C" void prefix##_tds_step_##k(int N, int stride, const float* state, const float* control,              \
                                        const float* contacts, const float* rows, const float* impulses,          \
                                        const float* params, float* next_state, float* impulses_next,             \
                                        float* scratch, int, void*) {                                             \
    for (int i = 0; i < N; ++i)                                                                                   \
      DEX_TDS_NS::step_##k<float>(stride, state + i, control + i, contacts + i, rows + i, impulses + i,           \
                                  params + i, next_state + i, impulses_next + i, scratch + i, stride);            \
  }
#define DEX_DEF_LINKS(prefix)                                                                                     \
  extern "C" void prefix##_tds_links_0(int N, int stride, const float* state, float* links, float* scratch, int,  \
                                       void*) {                                                                   \
    for (int i = 0; i < N; ++i)                                                                                   \
      DEX_TDS_NS::links_0<float>(stride, state + i, links + i, scratch ? (scratch + i) : nullptr, stride);        \
  }
#endif

#if DEX_TDS_MODE == 0
#if TDS_KERNEL_PART == 0
DEX_DEF_PREP(dex_rand, 0)
#elif TDS_KERNEL_PART == 1
DEX_DEF_PREP(dex_rand, 1)
#elif TDS_KERNEL_PART == 2
DEX_DEF_PREP(dex_rand, 2)
#elif TDS_KERNEL_PART == 3
DEX_DEF_PREP(dex_rand, 3)
#elif TDS_KERNEL_PART == 4
DEX_DEF_PREP(dex_rand, 4)
#elif TDS_KERNEL_PART == 5
DEX_DEF_PREP(dex_rand, 5)
#elif TDS_KERNEL_PART == 6
DEX_DEF_STEP(dex_rand, 0)
#elif TDS_KERNEL_PART == 7
DEX_DEF_STEP(dex_rand, 1)
#elif TDS_KERNEL_PART == 8
DEX_DEF_STEP(dex_rand, 2)
#elif TDS_KERNEL_PART == 10
DEX_DEF_LINKS(dex_rand)
#endif
#else
#if TDS_KERNEL_PART == 0
DEX_DEF_PREP(dex_up, 0)
#elif TDS_KERNEL_PART == 1
DEX_DEF_PREP(dex_up, 1)
#elif TDS_KERNEL_PART == 2
DEX_DEF_PREP(dex_up, 2)
#elif TDS_KERNEL_PART == 3
DEX_DEF_PREP(dex_up, 3)
#elif TDS_KERNEL_PART == 4
DEX_DEF_PREP(dex_up, 4)
#elif TDS_KERNEL_PART == 5
DEX_DEF_STEP(dex_up, 0)
#elif TDS_KERNEL_PART == 6
DEX_DEF_STEP(dex_up, 1)
#elif TDS_KERNEL_PART == 7
DEX_DEF_STEP(dex_up, 2)
#elif TDS_KERNEL_PART == 9
DEX_DEF_LINKS(dex_up)
#endif
#endif
