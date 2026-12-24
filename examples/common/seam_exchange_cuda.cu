// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
See b4_SeamExchangeCUDA.h.
*/
#include "seam_exchange_cuda.h"

#include "bullet4/shared/rigid_body_data.h"
#include "bullet4/shared/launch.h"

namespace b4_cuda
{
namespace
{
__global__ void seamMergeKernel(unsigned char* a, const unsigned char* b, unsigned char* ownsA, int n, int recordSize,
								int posOffset, double cut, bool ownerBelowCut)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n)
		return;
	unsigned char* record = a + (size_t)i * recordSize;
	const unsigned char owner = ownsA[i];
	if (!(owner & 1))
	{
		const int* from = reinterpret_cast<const int*>(b + (size_t)i * recordSize);
		int* to = reinterpret_cast<int*>(record);
		for (int w = 0; w < recordSize / 4; ++w)
			to[w] = from[w];
	}
	if (!(owner & 2))
		ownsA[i] = ((double)(*reinterpret_cast<const float*>(record + posOffset)) < cut) == ownerBelowCut ? 1 : 0;
}

__global__ void packKernel(const b4_cuRigidBodyData_t* bodies, const int* slots, float4* positions,
						   float4* orientations, int numBodies, int base)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= numBodies || slots[i] < 0)
		return;
	const b4_cuRigidBodyData_t& body = bodies[i];
	const int dst = base + slots[i];
	positions[dst] = make_float4(body.m_pos.x, body.m_pos.y, body.m_pos.z, 1.f);
	orientations[dst] = make_float4(body.m_quat.x, body.m_quat.y, body.m_quat.z, body.m_quat.w);
}

__global__ void scatterKernel(const float4* packedPositions, const float4* packedOrientations, const int* ids,
							  float4* positions, float4* orientations, int n, int base)
{
	const int k = blockIdx.x * blockDim.x + threadIdx.x;
	if (k >= n)
		return;
	positions[base + ids[k]] = packedPositions[k];
	orientations[base + ids[k]] = packedOrientations[k];
}
}  // namespace

void SeamMerge(unsigned char* a, const unsigned char* b, unsigned char* ownsA, int n, int recordSize, int posOffset,
			   double cut, cudaStream_t stream, bool ownerBelowCut)
{
	if (n > 0)
		B4_LAUNCH(seamMergeKernel, (n + 127) / 128, 128, 0, stream)(a, b, ownsA, n, recordSize, posOffset, cut,
																	   ownerBelowCut);
}

void PackTransforms(const void* bodies, const int* slots, void* positions, void* orientations, int numBodies, int base,
					cudaStream_t stream)
{
	if (numBodies > 0)
		B4_LAUNCH(packKernel, (numBodies + 255) / 256, 256, 0, stream)(
			static_cast<const b4_cuRigidBodyData_t*>(bodies), slots, static_cast<float4*>(positions),
			static_cast<float4*>(orientations), numBodies, base);
}

void ScatterTransforms(const void* packedPositions, const void* packedOrientations, const int* ids, void* positions,
					   void* orientations, int n, int base, cudaStream_t stream)
{
	if (n > 0)
		B4_LAUNCH(scatterKernel, (n + 255) / 256, 256, 0, stream)(
			static_cast<const float4*>(packedPositions), static_cast<const float4*>(packedOrientations), ids,
			static_cast<float4*>(positions), static_cast<float4*>(orientations), n, base);
}
}  // namespace b4_cuda
