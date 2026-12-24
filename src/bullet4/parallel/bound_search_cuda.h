// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of b4_OpenCL/ParallelPrimitives/b4_BoundSearchCL.h
Originally written by Takahiro Harada.
*/
#ifndef B4_BOUNDSEARCH_CUDA_H
#define B4_BOUNDSEARCH_CUDA_H

#include "bullet4/parallel/cuda_array.h"
#include "bullet4/parallel/fill_cuda.h"
#include "bullet4/parallel/sort_data.h"

class b4_BoundSearchCUDA
{
public:
	enum Option
	{
		BOUND_LOWER,
		BOUND_UPPER,
		COUNT,
	};

	cudaStream_t m_stream;

	b4_CudaArray<unsigned int>* m_lower;
	b4_CudaArray<unsigned int>* m_upper;

	b4_FillCUDA* m_filler;

	b4_BoundSearchCUDA(cudaStream_t stream, int size);

	virtual ~b4_BoundSearchCUDA();

	//	src has to be src[i].m_key <= src[i+1].m_key
	///	@param gNumSrc  the source count as it lives on the device, or 0. With it,
	///	                the launch grid is sized from nSrc (a reserved capacity)
	///	                while the kernels use the device count; see
	///	                b4_CudaGraphRegionCUDA.
	void execute(b4_CudaArray<b4_SortData>& src, int nSrc, b4_CudaArray<unsigned int>& dst, int nDst,
				 Option option = BOUND_LOWER, const int* gNumSrc = 0);

	void executeHost(b4_AlignedObjectArray<b4_SortData>& src, int nSrc, b4_AlignedObjectArray<unsigned int>& dst,
					 int nDst, Option option = BOUND_LOWER);
};

#endif  //B4_BOUNDSEARCH_CUDA_H
