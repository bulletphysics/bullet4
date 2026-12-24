// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
The kernels of b4_GpuRobotBroadphaseCUDA: the robots' boxes (each the union of its links' boxes), and the bodies'
pairs from the pairs of those boxes and from the robots' own link pairs. See b4_GpuRobotBroadphaseCUDA.h.
*/
#ifndef B4_ROBOT_BROADPHASE_CUDA_H
#define B4_ROBOT_BROADPHASE_CUDA_H

#include <cuda_runtime.h>

#include "bullet4/broadphase/sap_aabb_cuda.h"
#include "bullet4/shared/cuda_math.h"

namespace b4_cuda
{
namespace robotbp
{
///	Each aggregate's box, the union of its members' (members[start[i]], ... members[start[i + 1] - 1], body indices
///	into bodyAabbs), into aggregateAabbs[i]: min and max, the aggregate's index as its user pointer
///	(m_minIndices[3]) and 1 for dynamic if any member is (m_signedMaxIndices[3], as the bodies' boxes have it).
void AggregateAabbs(int numAggregates, const int* start, const int* members, const b4_SapAabbCUDA* bodyAabbs,
					b4_SapAabbCUDA* aggregateAabbs, cudaStream_t stream);

///	For each pair of aggregates (aggregatePairs[0 .. min(*gNumAggregatePairs, aggregateCapacity)): x, y their
///	indices), the pairs of their members whose boxes overlap, appended to pairs (x, y the bodies, z = w = -1, as the
///	broadphases write them) at atomicAdd(gNumPairs): its count, past capacity those that had no room.
void ExpandPairs(int aggregateCapacity, const int* gNumAggregatePairs, const b4_cuInt4* aggregatePairs,
				 const int* start, const int* members, const b4_SapAabbCUDA* bodyAabbs, b4_cuInt4* pairs,
				 int capacity, int* gNumPairs, cudaStream_t stream);

///	The candidates (bodies x, y: a robot's own links) whose boxes overlap, appended as ExpandPairs does.
void SelfPairs(int numCandidates, const b4_cuInt2* candidates, const b4_SapAabbCUDA* bodyAabbs, b4_cuInt4* pairs,
			   int capacity, int* gNumPairs, cudaStream_t stream);

///	*gNumPairs = min(*gRawPairs, capacity).
void ClampPairs(const int* gRawPairs, int* gNumPairs, int capacity, cudaStream_t stream);
}  // namespace robotbp
}  // namespace b4_cuda

#endif  //B4_ROBOT_BROADPHASE_CUDA_H
