// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
b4_SortData, as declared in b4_OpenCL/ParallelPrimitives/b4_RadixSort32CL.h.

Declared separately here so the CUDA tree does not have to include the OpenCL
headers (which pull in CL/cl.h) just for this two-field struct. The definition
is identical, and the OpenCL header's include guard is honoured so a build that
happens to include both does not see a duplicate - but only if the OpenCL header
comes first, since it has no matching test of its own. A translation unit that
mixes the two trees (examples/Metamorphysics/BackendComparison.cpp) must therefore
include the b4_OpenCL headers before the Metamorphysics ones.
*/
#ifndef B4_CUDA_SORT_DATA_H
#define B4_CUDA_SORT_DATA_H

#ifndef B4_RADIXSORT32_H

struct b4_SortData
{
	union
	{
		unsigned int m_key;
		unsigned int x;
	};

	union
	{
		unsigned int m_value;
		unsigned int y;
	};
};

#endif  //B4_RADIXSORT32_H
#endif  //B4_CUDA_SORT_DATA_H
