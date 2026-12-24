// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <stdexcept>
#include "bullet4/parallel/cuda_array.h"
#include "bullet4/collision/narrow_phase/config.h"

namespace demo
{
inline void check(cudaError_t result)
{
	if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

// Use one stream throughout so the pipeline can capture steps in a CUDA graph.
struct Stream
{
	cudaStream_t handle = nullptr;
	Stream() { check(cudaStreamCreate(&handle)); }
	~Stream() { cudaStreamDestroy(handle); }
	Stream(const Stream&) = delete;
	Stream& operator=(const Stream&) = delete;
};

inline b4_Config configFor(int dynamicBodies)
{
	b4_Config config;
	config.m_maxConvexBodies = dynamicBodies + 11;
	config.m_maxConvexShapes = 12;
	config.m_maxBroadphasePairs = 16 * config.m_maxConvexBodies;
	config.m_maxContactCapacity = config.m_maxBroadphasePairs;
	return config;
}

} // namespace demo
