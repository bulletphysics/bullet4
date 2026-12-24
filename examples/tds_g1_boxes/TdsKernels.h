// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cuda_runtime.h>

namespace g1
{
// Structure-of-arrays layout of the TDS g1_external model, one column per world.
struct TdsKernels
{
	int count;
	cudaStream_t stream;
	float *state, *control, *velocity, *factor, *axis, *links, *next, *scratch;

	void predict();
	void articulate();
	void advance();
	void poses();
};
} // namespace g1
