// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
The CPU backend's stand-in for <cuda_pipeline.h>: an asynchronous copy completes when it is issued, so committing and
waiting have nothing to do.
*/
#ifndef B4_CPU_CUDA_PIPELINE_H
#define B4_CPU_CUDA_PIPELINE_H

#include <cuda_runtime.h>

inline void __pipeline_memcpy_async(void* dst, const void* src, size_t bytes, size_t = 0) { std::memcpy(dst, src, bytes); }
inline void __pipeline_commit() {}
inline void __pipeline_wait_prior(size_t) {}

#endif  //B4_CPU_CUDA_PIPELINE_H
