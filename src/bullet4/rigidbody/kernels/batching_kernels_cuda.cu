// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of bullet4/rigidbody/kernels/batchingKernels.cl
Originally written by Takahiro Harada (AMD) / Erwin Coumans.
*/
#include "batching_kernels_cuda.h"
#include "bullet4/shared/launch.h"

namespace b4_cuda
{
namespace
{
typedef unsigned int u32;

#define GET_GROUP_IDX get_group_id(0)
#define GET_LOCAL_IDX get_local_id(0)
#define GROUP_LDS_BARRIER __syncthreads()
//	The LDS counters below are updated by other work items inside loops that
//	re-read them, so they must be volatile: without it nvcc hoists the load out
//	of `while (ringCap > WG_SIZE)` and the kernel never terminates. The .cl
//	relies on the OpenCL compiler not making that (legal) optimisation.
#define AtomInc1(x, out) out = atom_inc((unsigned int*)&(x))
#define AtomAdd(x, value) atom_add((unsigned int*)&(x), value)

#define WG_SIZE B4_BATCHING_WG_SIZE
#define STACK_SIZE (WG_SIZE * 10)
#define RING_SIZE 1024
#define CHECK_SIZE (WG_SIZE)

#define GET_RING_CAPACITY (RING_SIZE - ldsRingEnd)
#define RING_END ldsTmp

struct Elem
{
	int m_a;
	int m_b;
	u32 m_idx;
};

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
	atom_or(&buff[bufIdx], (1 << bitIdx));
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
__global__ void createBatchesImpl(const b4_cuContact4Data* gConstraints, b4_cuContact4Data* gConstraintsOut, const u32* gN,
								  const u32* gStart, int* batchSizes, int m_staticIdx)
{
	__shared__ u32 ldsStackIdx[STACK_SIZE];
	__shared__ volatile u32 ldsStackEnd;
	__shared__ Elem ldsRingElem[RING_SIZE];
	__shared__ volatile u32 ldsRingEnd;
	__shared__ volatile u32 ldsTmp;
	__shared__ u32 ldsCheckBuffer[CHECK_SIZE];
	__shared__ u32 ldsFixedBuffer[CHECK_SIZE];
	__shared__ volatile u32 ldsGEnd;
	__shared__ volatile u32 ldsDstEnd;

	int wgIdx = GET_GROUP_IDX;
	int lIdx = GET_LOCAL_IDX;

	const int m_n = gN[wgIdx];
	const int m_start = gStart[wgIdx];

	if (lIdx == 0)
	{
		ldsRingEnd = 0;
		ldsGEnd = 0;
		ldsStackEnd = 0;
		ldsDstEnd = m_start;
	}
	//	The original relies on the wavefront reaching the loop together; on CUDA
	//	the initialising writes above must be published explicitly.
	GROUP_LDS_BARRIER;

	int ie = 0;
	int maxBatch = 0;
	for (ie = 0; ie < 50; ie++)
	{
		ldsFixedBuffer[lIdx] = 0;

		for (int giter = 0; giter < 4; giter++)
		{
			int ringCap = (int)GET_RING_CAPACITY;

			//	1. fill ring
			if ((int)ldsGEnd < m_n)
			{
				while (ringCap > WG_SIZE)
				{
					if ((int)ldsGEnd >= m_n) break;
					if (lIdx < ringCap - WG_SIZE)
					{
						int srcIdx;
						AtomInc1(ldsGEnd, srcIdx);
						if (srcIdx < m_n)
						{
							int dstIdx;
							AtomInc1(ldsRingEnd, dstIdx);

							int a = gConstraints[m_start + srcIdx].m_bodyAPtrAndSignBit;
							int b = gConstraints[m_start + srcIdx].m_bodyBPtrAndSignBit;
							ldsRingElem[dstIdx].m_a = (a > b) ? b : a;
							ldsRingElem[dstIdx].m_b = (a > b) ? a : b;
							ldsRingElem[dstIdx].m_idx = srcIdx;
						}
					}
					ringCap = (int)GET_RING_CAPACITY;
				}
			}

			GROUP_LDS_BARRIER;

			//	2. fill stack
			Elem* dst = ldsRingElem;
			if (lIdx == 0) RING_END = 0;

			int srcIdx = lIdx;
			int end = (int)ldsRingEnd;

			{
				for (int ii = 0; ii < end; ii += WG_SIZE, srcIdx += WG_SIZE)
				{
					Elem e;
					if (srcIdx < end) e = ldsRingElem[srcIdx];
					bool done = (srcIdx < end) ? false : true;

					for (int i = lIdx; i < CHECK_SIZE; i += WG_SIZE) ldsCheckBuffer[lIdx] = 0;

					if (!done)
					{
						int aUsed = readBuf(ldsFixedBuffer, abs(e.m_a));
						int bUsed = readBuf(ldsFixedBuffer, abs(e.m_b));

						if (aUsed == 0 && bUsed == 0)
						{
							int aAvailable = 1;
							int bAvailable = 1;
							int ea = abs(e.m_a);
							int eb = abs(e.m_b);

							bool aStatic = (e.m_a < 0) || (ea == m_staticIdx);
							bool bStatic = (e.m_b < 0) || (eb == m_staticIdx);

							if (!aStatic)
								aAvailable = tryWrite(ldsCheckBuffer, ea);
							if (!bStatic)
								bAvailable = tryWrite(ldsCheckBuffer, eb);

							bool success = (aAvailable && bAvailable);
							if (success)
							{
								if (!aStatic)
									writeBuf(ldsFixedBuffer, ea);
								if (!bStatic)
									writeBuf(ldsFixedBuffer, eb);
							}
							done = success;
						}
					}

					//	put it aside
					if (srcIdx < end)
					{
						if (done)
						{
							int dstIdx;
							AtomInc1(ldsStackEnd, dstIdx);
							if (dstIdx < STACK_SIZE)
								ldsStackIdx[dstIdx] = e.m_idx;
							else
							{
								done = false;
								//	Wraps, exactly as atom_add(-1) on a __local u32 does in the .cl.
								AtomAdd(ldsStackEnd, (u32)-1);
							}
						}
						if (!done)
						{
							int dstIdx;
							AtomInc1(RING_END, dstIdx);
							dst[dstIdx] = e;
						}
					}

					//	if filled, flush
					if ((int)ldsStackEnd == STACK_SIZE)
					{
						for (int i = lIdx; i < STACK_SIZE; i += WG_SIZE)
						{
							int idx = m_start + ldsStackIdx[i];
							int dstIdx;
							AtomInc1(ldsDstEnd, dstIdx);
							gConstraintsOut[dstIdx] = gConstraints[idx];
							gConstraintsOut[dstIdx].m_batchIdx = ie;
						}
						if (lIdx == 0) ldsStackEnd = 0;

						ldsFixedBuffer[lIdx] = 0;
					}
				}
			}

			if (lIdx == 0) ldsRingEnd = RING_END;
		}

		GROUP_LDS_BARRIER;

		for (int i = lIdx; i < (int)ldsStackEnd; i += WG_SIZE)
		{
			int idx = m_start + ldsStackIdx[i];
			int dstIdx;
			AtomInc1(ldsDstEnd, dstIdx);
			gConstraintsOut[dstIdx] = gConstraints[idx];
			gConstraintsOut[dstIdx].m_batchIdx = ie;
		}

		//	in case it couldn't consume any pair. Flush them
		if ((int)ldsStackEnd == 0)
		{
			for (int i = lIdx; i < (int)ldsRingEnd; i += WG_SIZE)
			{
				int idx = m_start + ldsRingElem[i].m_idx;
				int dstIdx;
				AtomInc1(ldsDstEnd, dstIdx);
				gConstraintsOut[dstIdx] = gConstraints[idx];
				int curBatch = 100 + i;
				if (maxBatch < curBatch)
					maxBatch = curBatch;

				gConstraintsOut[dstIdx].m_batchIdx = curBatch;
			}
			GROUP_LDS_BARRIER;
			if (lIdx == 0) ldsRingEnd = 0;
		}

		if (lIdx == 0) ldsStackEnd = 0;

		GROUP_LDS_BARRIER;

		//	termination
		if ((int)ldsGEnd == m_n && (int)ldsRingEnd == 0)
			break;
	}

	if (lIdx == 0)
	{
		if (maxBatch < ie)
			maxBatch = ie;
		batchSizes[wgIdx] = maxBatch;
	}
}

}  // namespace

void CreateBatches(int blocks, int blockSize, const b4_cuContact4Data* gConstraints, b4_cuContact4Data* gConstraintsOut,
				   const unsigned int* gN, const unsigned int* gStart, int* batchSizes, int staticIdx,
				   cudaStream_t stream)
{
	B4_LAUNCH_COOP(createBatchesImpl, blocks, blockSize, 0, stream)(gConstraints, gConstraintsOut, gN, gStart, batchSizes,
														staticIdx);
}

}  // namespace b4_cuda
