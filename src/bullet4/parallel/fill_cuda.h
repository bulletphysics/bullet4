// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of b4_OpenCL/ParallelPrimitives/b4_FillCL.h
*/
#ifndef B4_FILL_CUDA_H
#define B4_FILL_CUDA_H

#include "bullet4/parallel/cuda_array.h"
#include "bullet4/shared/cuda_math.h"
#include "bullet4/common/scalar.h"

class b4_FillCUDA
{
	cudaStream_t m_stream;

public:
	explicit b4_FillCUDA(cudaStream_t stream = 0);

	void execute(b4_CudaArray<unsigned int>& src, const unsigned int value, int n, int offset = 0);
	void execute(b4_CudaArray<int>& src, const int value, int n, int offset = 0);
	void execute(b4_CudaArray<float>& src, const float value, int n, int offset = 0);
	void execute(b4_CudaArray<b4_cuInt2>& src, const b4_cuInt2& value, int n, int offset = 0);

	void executeHost(b4_AlignedObjectArray<b4_cuInt2>& src, const b4_cuInt2& value, int n, int offset);
	void executeHost(b4_AlignedObjectArray<int>& src, const int value, int n, int offset);
};

#endif  //B4_FILL_CUDA_H
