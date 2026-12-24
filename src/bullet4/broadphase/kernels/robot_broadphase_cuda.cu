// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
See b4_RobotBroadphaseCUDA.h and b4_GpuRobotBroadphaseCUDA.h.
*/
#include "robot_broadphase_cuda.h"

#include <cfloat>

#include "bullet4/shared/launch.h"

namespace b4_cuda
{
namespace robotbp
{
namespace
{
const int kBlock = 256;

int blocksFor(int n) { return (n + kBlock - 1) / kBlock; }

//	(touching counts, as the broadphases' test)
__device__ __forceinline__ bool overlap(const b4_SapAabbCUDA& a, const b4_SapAabbCUDA& b)
{
	return a.m_min[0] <= b.m_max[0] && b.m_min[0] <= a.m_max[0] && a.m_min[1] <= b.m_max[1] &&
		   b.m_min[1] <= a.m_max[1] && a.m_min[2] <= b.m_max[2] && b.m_min[2] <= a.m_max[2];
}

__device__ __forceinline__ void append(int a, int b, b4_cuInt4* pairs, int capacity, int* gNumPairs)
{
	const int k = atomicAdd(gNumPairs, 1);
	if (k < capacity)
	{
		b4_cuInt4 p;
		p.x = a;
		p.y = b;
		p.z = -1;  //	(NEW_PAIR_MARKER)
		p.w = -1;
		pairs[k] = p;
	}
}

__global__ void aggregateAabbsKernel(int n, const int* start, const int* members, const b4_SapAabbCUDA* bodyAabbs,
									 b4_SapAabbCUDA* aggregateAabbs)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n)
		return;
	float lo[3] = {FLT_MAX, FLT_MAX, FLT_MAX}, hi[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
	int dynamic = 0;
	for (int k = start[i]; k < start[i + 1]; ++k)
	{
		const b4_SapAabbCUDA b = bodyAabbs[members[k]];
		for (int d = 0; d < 3; ++d)
		{
			lo[d] = fminf(lo[d], b.m_min[d]);
			hi[d] = fmaxf(hi[d], b.m_max[d]);
		}
		dynamic |= b.m_signedMaxIndices[3] != 0;
	}
	b4_SapAabbCUDA out;
	for (int d = 0; d < 3; ++d)
	{
		out.m_min[d] = lo[d];
		out.m_max[d] = hi[d];
	}
	out.m_minIndices[3] = i;
	out.m_signedMaxIndices[3] = dynamic;
	aggregateAabbs[i] = out;
}

__global__ void expandPairsKernel(int aggregateCapacity, const int* gNumAggregatePairs, const b4_cuInt4* aggregatePairs,
								  const int* start, const int* members, const b4_SapAabbCUDA* bodyAabbs,
								  b4_cuInt4* pairs, int capacity, int* gNumPairs)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= min(aggregateCapacity, *gNumAggregatePairs))
		return;
	const b4_cuInt4 q = aggregatePairs[i];
	const int a0 = start[q.x], a1 = start[q.x + 1], b0 = start[q.y], b1 = start[q.y + 1];
	for (int a = a0; a < a1; ++a)
	{
		const int bodyA = members[a];
		const b4_SapAabbCUDA boxA = bodyAabbs[bodyA];
		for (int b = b0; b < b1; ++b)
		{
			const int bodyB = members[b];
			if (overlap(boxA, bodyAabbs[bodyB]))
				append(bodyA, bodyB, pairs, capacity, gNumPairs);
		}
	}
}

__global__ void selfPairsKernel(int n, const b4_cuInt2* candidates, const b4_SapAabbCUDA* bodyAabbs,
								b4_cuInt4* pairs, int capacity, int* gNumPairs)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n)
		return;
	const b4_cuInt2 c = candidates[i];
	if (overlap(bodyAabbs[c.x], bodyAabbs[c.y]))
		append(c.x, c.y, pairs, capacity, gNumPairs);
}

__global__ void clampPairsKernel(const int* gRawPairs, int* gNumPairs, int capacity)
{
	*gNumPairs = min(*gRawPairs, capacity);
}
}  // namespace

void AggregateAabbs(int numAggregates, const int* start, const int* members, const b4_SapAabbCUDA* bodyAabbs,
					b4_SapAabbCUDA* aggregateAabbs, cudaStream_t stream)
{
	if (numAggregates > 0)
		B4_LAUNCH(aggregateAabbsKernel, blocksFor(numAggregates), kBlock, 0, stream)(numAggregates, start, members,
																					   bodyAabbs, aggregateAabbs);
}

void ExpandPairs(int aggregateCapacity, const int* gNumAggregatePairs, const b4_cuInt4* aggregatePairs,
				 const int* start, const int* members, const b4_SapAabbCUDA* bodyAabbs, b4_cuInt4* pairs,
				 int capacity, int* gNumPairs, cudaStream_t stream)
{
	if (aggregateCapacity > 0)
		B4_LAUNCH(expandPairsKernel, blocksFor(aggregateCapacity), kBlock, 0, stream)(
			aggregateCapacity, gNumAggregatePairs, aggregatePairs, start, members, bodyAabbs, pairs, capacity,
			gNumPairs);
}

void SelfPairs(int numCandidates, const b4_cuInt2* candidates, const b4_SapAabbCUDA* bodyAabbs, b4_cuInt4* pairs,
			   int capacity, int* gNumPairs, cudaStream_t stream)
{
	if (numCandidates > 0)
		B4_LAUNCH(selfPairsKernel, blocksFor(numCandidates), kBlock, 0, stream)(numCandidates, candidates, bodyAabbs,
																				  pairs, capacity, gNumPairs);
}

void ClampPairs(const int* gRawPairs, int* gNumPairs, int capacity, cudaStream_t stream)
{
	B4_LAUNCH(clampPairsKernel, 1, 1, 0, stream)(gRawPairs, gNumPairs, capacity);
}
}  // namespace robotbp
}  // namespace b4_cuda
