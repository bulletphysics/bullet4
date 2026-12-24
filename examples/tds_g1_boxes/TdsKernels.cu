// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "TdsKernels.h"

#define TDS_KERNELS_FLOAT
#ifdef B4_CPU
#include "kernels_cpu.cpp"
#else
#include "kernels_cuda.cu"
#endif

namespace g1
{
void TdsKernels::predict()
{
#ifdef B4_CPU
	const float* in[] = {state,control};
	tds_kernel_predict_0_float(0,count,count,in,&velocity,scratch,1);
#else
	tds_kernel_predict_0_float<<<(count+63)/64,64,0,stream>>>(count,count,state,control,velocity,scratch,1);
#endif
}

void TdsKernels::articulate()
{
#ifdef B4_CPU
	const float* in[] = {state,control};
	float* out[] = {factor,axis};
	tds_kernel_articulation_0_float(0,count,count,in,out,scratch,1);
#else
	tds_kernel_articulation_0_float<<<(count+63)/64,64,0,stream>>>(count,count,state,control,factor,axis,scratch,1);
	tds_kernel_articulation_1_float<<<(count+63)/64,64,0,stream>>>(count,count,state,control,factor,axis,scratch,1);
#endif
}

void TdsKernels::advance()
{
#ifdef B4_CPU
	const float* in[] = {state,velocity};
	float* out[] = {next,links};
	tds_kernel_advance_0_float(0,count,count,in,out,scratch,1);
#else
	tds_kernel_advance_0_float<<<(count+63)/64,64,0,stream>>>(count,count,state,velocity,next,links,scratch,1);
#endif
}

void TdsKernels::poses()
{
#ifdef B4_CPU
	const float* in[] = {state};
	tds_kernel_links_0_float(0,count,count,in,&links,scratch,1);
#else
	tds_kernel_links_0_float<<<(count+63)/64,64,0,stream>>>(count,count,state,links,scratch,1);
#endif
}
} // namespace g1
