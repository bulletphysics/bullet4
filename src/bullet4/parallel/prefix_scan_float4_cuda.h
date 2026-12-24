// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of b4_OpenCL/ParallelPrimitives/b4_PrefixScanFloat4CL.h
*/
#ifndef B4_PREFIX_SCAN_FLOAT4_CUDA_H
#define B4_PREFIX_SCAN_FLOAT4_CUDA_H

#include "bullet4/parallel/cuda_array.h"
#include "bullet4/common/vector3.h"

class b4_PrefixScanFloat4CUDA
{
	enum
	{
		BLOCK_SIZE = 128
	};

	cudaStream_t m_stream;
	b4_CudaArray<b4_Vector3>* m_workBuffer;

public:
	explicit b4_PrefixScanFloat4CUDA(cudaStream_t stream = 0, int size = 0);

	virtual ~b4_PrefixScanFloat4CUDA();

	void execute(b4_CudaArray<b4_Vector3>& src, b4_CudaArray<b4_Vector3>& dst, int n, b4_Vector3* sum = 0);
	void executeHost(b4_AlignedObjectArray<b4_Vector3>& src, b4_AlignedObjectArray<b4_Vector3>& dst, int n,
					 b4_Vector3* sum = 0);
};

#endif  //B4_PREFIX_SCAN_FLOAT4_CUDA_H
