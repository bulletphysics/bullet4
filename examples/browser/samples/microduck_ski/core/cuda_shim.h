// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// What ski.cu's device code needs from CUDA, on the CPU: one world, one thread. (After mmp_online/microduck/src/cuda_shim.h)
#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#define __device__
#define __host__
#define __global__ static
#define __constant__ static const
struct Dim3 { unsigned x, y, z; };
static const Dim3 threadIdx = {0, 0, 0}, blockIdx = {0, 0, 0}, blockDim = {1, 1, 1};
static inline int min(int a, int b) { return a < b ? a : b; }
static inline int max(int a, int b) { return a > b ? a : b; }
static inline void atomicAdd(float* a, float v) { *a += v; }
#ifndef offsetof
#if defined(_MSC_VER) && _MSC_VER < 1925
#define offsetof(t, m) ((size_t)&(((t*)0)->m))
#else
#define offsetof(t, m) __builtin_offsetof(t, m)
#endif
#endif
