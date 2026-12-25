// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of bullet4/rigidbody/kernels/batchingKernelsNew.cl
Originally written by Takahiro Harada (AMD) / Erwin Coumans.

Both kernels do all their work on work item 0 of each group, so the port is a
direct transliteration and the results are fully deterministic.
*/
#include "batching_kernels_new_cuda.h"
#include "bullet4/shared/launch.h"

namespace b4_cuda
{
namespace
{
typedef unsigned int u32;

#define GET_GROUP_IDX get_group_id(0)
#define GET_LOCAL_IDX get_local_id(0)
#define WG_SIZE B4_BATCHING_NEW_WG_SIZE
#define SIMD_WIDTH 64
#define CHECK_SIZE (WG_SIZE)

//	batching on the GPU
__global__ void createBatchesBruteForceImpl(b4_cuContact4Data* gConstraints, const u32* gN, const u32* gStart,
											int m_staticIdx)
{
	int wgIdx = GET_GROUP_IDX;
	int lIdx = GET_LOCAL_IDX;

	const int m_n = gN[wgIdx];
	const int m_start = gStart[wgIdx];

	if (lIdx == 0)
	{
		for (int i = 0; i < m_n; i++)
		{
			int srcIdx = i + m_start;
			int batchIndex = i;
			gConstraints[srcIdx].m_batchIdx = batchIndex;
		}
	}
}

__device__ u32 readBuf(u32* buff, int idx)
{
	idx = idx % (32 * CHECK_SIZE);
	int bitIdx = idx % 32;
	int bufIdx = idx / 32;
	return buff[bufIdx] & (1 << bitIdx);
}

__device__ void writeBuf(u32* buff, int idx)
{
	idx = idx % (32 * CHECK_SIZE);
	int bitIdx = idx % 32;
	int bufIdx = idx / 32;
	buff[bufIdx] |= (1 << bitIdx);
}

__device__ u32 tryWrite(u32* buff, int idx)
{
	idx = idx % (32 * CHECK_SIZE);
	int bitIdx = idx % 32;
	int bufIdx = idx / 32;
	u32 ans = (u32)atom_or(&buff[bufIdx], (1 << bitIdx));
	return ((ans >> bitIdx) & 1) == 0;
}

//	batching on the GPU
__global__ void createBatchesNewImpl(b4_cuContact4Data* gConstraints, const u32* gN, const u32* gStart, int* batchSizes,
									 int staticIdx)
{
	int wgIdx = GET_GROUP_IDX;
	int lIdx = GET_LOCAL_IDX;
	const int numConstraints = gN[wgIdx];
	const int m_start = gStart[wgIdx];
	b4_cuContact4Data_t tmp;

	__shared__ u32 ldsFixedBuffer[CHECK_SIZE];

	if (lIdx == 0)
	{
		b4_cuContact4Data* cs = &gConstraints[m_start];

		int numValidConstraints = 0;
		int batchIdx = 0;

		while (numValidConstraints < numConstraints)
		{
			int nCurrentBatch = 0;
			//	clear flag

			for (int i = 0; i < CHECK_SIZE; i++)
				ldsFixedBuffer[i] = 0;

			for (int i = numValidConstraints; i < numConstraints; i++)
			{
				int bodyAS = cs[i].m_bodyAPtrAndSignBit;
				int bodyBS = cs[i].m_bodyBPtrAndSignBit;
				int bodyA = abs(bodyAS);
				int bodyB = abs(bodyBS);
				bool aIsStatic = (bodyAS < 0) || bodyAS == staticIdx;
				bool bIsStatic = (bodyBS < 0) || bodyBS == staticIdx;
				int aUnavailable = aIsStatic ? 0 : readBuf(ldsFixedBuffer, bodyA);
				int bUnavailable = bIsStatic ? 0 : readBuf(ldsFixedBuffer, bodyB);

				if (aUnavailable == 0 && bUnavailable == 0)  // ok
				{
					if (!aIsStatic)
					{
						writeBuf(ldsFixedBuffer, bodyA);
					}
					if (!bIsStatic)
					{
						writeBuf(ldsFixedBuffer, bodyB);
					}

					cs[i].m_batchIdx = batchIdx;

					if (i != numValidConstraints)
					{
						tmp = cs[i];
						cs[i] = cs[numValidConstraints];
						cs[numValidConstraints] = tmp;
					}

					numValidConstraints++;

					nCurrentBatch++;
					//	Tracks the original's removed per-SIMD_WIDTH bitfield
					//	reset. That reset let a body be reused inside one batch
					//	once the solver's lanes had supposedly wrapped, but its
					//	windows were aligned to the batch start while the solver
					//	indexes lanes from the cell start, so it placed conflicting
					//	constraints on different lanes of the same batch. Both
					//	back-ends now use the stricter rule - a non-static body
					//	appears at most once per batch - so they still agree.
					//	See batchingKernelsNew.cl for the full account.
				}
			}  //for
			batchIdx++;
		}  //while

		batchSizes[wgIdx] = batchIdx;
	}  //if( lIdx == 0 )
}

}  // namespace

void CreateBatchesBruteForce(int blocks, int blockSize, b4_cuContact4Data* gConstraints, const unsigned int* gN,
							 const unsigned int* gStart, int staticIdx, cudaStream_t stream)
{
	B4_LAUNCH(createBatchesBruteForceImpl, blocks, blockSize, 0, stream)(gConstraints, gN, gStart, staticIdx);
}

void CreateBatchesNew(int blocks, int blockSize, b4_cuContact4Data* gConstraints, const unsigned int* gN,
					  const unsigned int* gStart, int* batchSizes, int staticIdx, cudaStream_t stream)
{
#ifdef __EMSCRIPTEN__
	(void)blockSize;
	B4_LAUNCH_COOP(createBatchesNewImpl, blocks, 1, 0, stream)(gConstraints, gN, gStart, batchSizes, staticIdx);
#else
	B4_LAUNCH_COOP(createBatchesNewImpl, blocks, blockSize, 0, stream)(gConstraints, gN, gStart, batchSizes, staticIdx);
#endif
}

}  // namespace b4_cuda
