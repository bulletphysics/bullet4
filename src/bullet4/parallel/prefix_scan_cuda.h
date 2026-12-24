// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of b4_OpenCL/ParallelPrimitives/b4_PrefixScanCL.h
*/
#ifndef B4_PREFIX_SCAN_CUDA_H
#define B4_PREFIX_SCAN_CUDA_H

#include "bullet4/parallel/cuda_array.h"
#include "bullet4/common/aligned_object_array.h"

class b4_PrefixScanCUDA
{
	enum
	{
		BLOCK_SIZE = 128
	};

	cudaStream_t m_stream;
	b4_CudaArray<unsigned int>* m_workBuffer;

public:
	explicit b4_PrefixScanCUDA(cudaStream_t stream = 0, int size = 0);

	virtual ~b4_PrefixScanCUDA();

	void execute(b4_CudaArray<unsigned int>& src, b4_CudaArray<unsigned int>& dst, int n, unsigned int* sum = 0);
	void executeHost(b4_AlignedObjectArray<unsigned int>& src, b4_AlignedObjectArray<unsigned int>& dst, int n,
					 unsigned int* sum = 0);
};

#endif  //B4_PREFIX_SCAN_CUDA_H
