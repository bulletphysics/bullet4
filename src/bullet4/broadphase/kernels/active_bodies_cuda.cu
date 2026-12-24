// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
The kernels of b4_GpuActiveBodiesCUDA. See b4_ActiveBodiesCUDA.h.
*/
#include "active_bodies_cuda.h"
#include "bullet4/parallel/kernels/grid_stride_cuda.h"
#include "bullet4/shared/launch.h"

namespace b4_cuda
{
namespace active
{
using namespace plbvh;

namespace
{
const int kBlock = 256;

int blocksFor(int n) { return (n + kBlock - 1) / kBlock; }

//	value appended to list[atomicAdd(counter)] by the lanes that take it: one atomic per warp.
//	(all 32 lanes of the warp call it)
__device__ __forceinline__ void append(bool take, int* counter, int* list, int value)
{
	const unsigned mask = __ballot_sync(0xffffffffu, take);
	if (!mask)
		return;
	const int lane = threadIdx.x & 31;
	const int leader = __ffs(mask) - 1;
	int base = 0;
	if (lane == leader)
		base = atomicAdd(counter, __popc(mask));
	base = __shfl_sync(0xffffffffu, base, leader);
	if (take && list)
		list[base + __popc(mask & ((1u << lane) - 1u))] = value;
}

__device__ __forceinline__ bool sameBits(const b4_cuFloat4& a, const b4_cuFloat4& b)
{
	return __float_as_uint(a.x) == __float_as_uint(b.x) && __float_as_uint(a.y) == __float_as_uint(b.y) &&
		   __float_as_uint(a.z) == __float_as_uint(b.z) && __float_as_uint(a.w) == __float_as_uint(b.w);
}

__global__ void classifyKernel(int n, const b4_cuRigidBodyData_t* bodies, const unsigned char* large,
							   b4_cuFloat4* snapPos, b4_cuFloat4* snapQuat, unsigned char* wasMoving,
							   unsigned char* listed, int* smallList, int* largeList, int* listedBodies, int* counts,
							   int snapshot)
{
	//	(the loop is the same for every lane of a warp: append() needs them all)
	for (int first = blockIdx.x * blockDim.x; first < n; first += gridDim.x * blockDim.x)
	{
		const int i = first + threadIdx.x;
		bool active = false, parked = false, inList = false, isLarge = false;
		if (i < n)
		{
			const b4_cuRigidBodyData_t& body = bodies[i];
			//	(the collidable with the position: a body given another shape has moved too)
			const b4_cuFloat4 pos = b4_cuMakeFloat4(body.m_pos.x, body.m_pos.y, body.m_pos.z,
													  __int_as_float(body.m_collidableIdx));
			const b4_cuFloat4 quat = body.m_quat;
			bool same = true;
			if (snapshot)
			{
				snapPos[i] = pos;
				snapQuat[i] = quat;
			}
			else
				same = sameBits(pos, snapPos[i]) && sameBits(quat, snapQuat[i]);
			active = body.m_invMass != 0.f;
			parked = !active && !same;
			const bool moving = active || !same;
			inList = moving || wasMoving[i];
			wasMoving[i] = moving ? 1 : 0;
			listed[i] = inList ? 1 : 0;
			isLarge = large[i] != 0;
		}
		append(inList && !isLarge, counts + COUNT_SMALL, smallList, i);
		append(inList && isLarge, counts + COUNT_LARGE, largeList, i);
		append(inList, counts + COUNT_LISTED, listedBodies, i);
		append(active, counts + COUNT_ACTIVE, nullptr, i);
		append(parked, counts + COUNT_PARKED, nullptr, i);
	}
}

__global__ void markLargeKernel(int numLarge, const int* largeAabbIndices, unsigned char* large)
{
	const int k = blockIdx.x * blockDim.x + threadIdx.x;
	if (k < numLarge)
		large[largeAabbIndices[k]] = 1;
}

__global__ void updateListedAabbsKernel(const int* gNumListed, const int* listedBodies, const b4_cuRigidBodyData_t* bodies,
										const b4_cuCollidable_t* collidables, const b4_cuAabb_t* localAabbs,
										b4_cuAabb_t* worldAabbs, b4_cuSpeculative spec)
{
	B4_CU_SPECULATIVE_FROM_DEVICE(spec);
	const int numListed = *gNumListed;
	for (int t = B4_GRID_STRIDE_FIRST; t < numListed; t += B4_GRID_STRIDE_STEP)
		b4_cuComputeWorldAabb(listedBodies[t], bodies, collidables, localAabbs, worldAabbs, spec);
}

__device__ __forceinline__ bool overlap(const b4_AabbCL& a, const b4_AabbCL& b)
{
	return !(a.m_min.x > b.m_max.x || a.m_max.x < b.m_min.x || a.m_min.y > b.m_max.y || a.m_max.y < b.m_min.y ||
			 a.m_min.z > b.m_max.z || a.m_max.z < b.m_min.z);
}

__device__ __forceinline__ void emit(int x, int y, int* gNumPairs, b4_cuInt4* pairs, int maxPairs,
									 SapPairFilter filter)
{
	if (filter.active() && !filter.allows(x, y))
		return;
	const int k = atomicAdd(gNumPairs, 1);
	if (k < maxPairs)
		pairs[k] = b4_cuMakeInt4(x, y, -1, -1);  // (as the BVH's: a new pair)
}

__device__ void queryStaticOne(int b, const b4_cuRigidBodyData_t* bodies, const unsigned char* listed,
							   const unsigned char* large, const b4_AabbCL* worldAabbs, const StaticTree& tree,
							   const StaticTree& largeTree, const int* largeAabbIndices, int numLarge, int* gNumPairs,
							   b4_cuInt4* pairs, int maxPairs, SapPairFilter filter);

__global__ void queryStaticKernel(const int* gNumListed, const int* listedBodies, const b4_cuRigidBodyData_t* bodies,
								  const unsigned char* listed, const unsigned char* large, const b4_AabbCL* worldAabbs,
								  StaticTree tree, StaticTree largeTree, const int* largeAabbIndices, int numLarge,
								  int* gNumPairs, b4_cuInt4* pairs, int maxPairs, SapPairFilter filter)
{
	const int numListed = *gNumListed;
	for (int t = B4_GRID_STRIDE_FIRST; t < numListed; t += B4_GRID_STRIDE_STEP)
		queryStaticOne(listedBodies[t], bodies, listed, large, worldAabbs, tree, largeTree, largeAabbIndices, numLarge,
					   gNumPairs, pairs, maxPairs, filter);
}

__device__ void queryStaticOne(int b, const b4_cuRigidBodyData_t* bodies, const unsigned char* listed,
							   const unsigned char* large, const b4_AabbCL* worldAabbs, const StaticTree& tree,
							   const StaticTree& largeTree, const int* largeAabbIndices, int numLarge, int* gNumPairs,
							   b4_cuInt4* pairs, int maxPairs, SapPairFilter filter)
{
	//	A static body's pairs with static bodies would be static-static ones: none.
	if (bodies[b].m_invMass == 0.f)
		return;
	const b4_AabbCL aabb = worldAabbs[b];

	//	The static BVH's (small) bodies, but those listed: their leaves are where they were.
	if (tree.numLeaves > 0)
	{
		int stack[B4_PLVBH_TRAVERSE_MAX_STACK_SIZE];
		int size = 0;
		stack[size++] = *tree.rootNodeIndex;
		while (size)
		{
			const int node = stack[--size];
			const int index = node & 0x7fffffff;
			if (node >= 0)  // a leaf (internal nodes have the top bit set)
			{
				const b4_AabbCL& leaf = tree.leafAabbs[tree.leaves[index].m_value];
				if (!overlap(aabb, leaf))
					continue;
				const int s = leaf.m_minIndices[3];
				if (!listed[s])
					emit(b, s, gNumPairs, pairs, maxPairs, filter);
				continue;
			}
			if (!overlap(aabb, tree.internalNodeAabbs[index]) || size + 2 > B4_PLVBH_TRAVERSE_MAX_STACK_SIZE)
				continue;
			stack[size++] = tree.childNodes[index].x;
			stack[size++] = tree.childNodes[index].y;
		}
	}

	//	The large static bodies (registered static: not in the small BVH). Two large bodies are
	//	not paired, as in b4_GpuParallelLinearBvhCUDA; listed ones are in the listed bodies' BVH.
	if (!large[b])
	{
		if (largeTree.numLeaves > 0)
		{
			int stack[B4_PLVBH_TRAVERSE_MAX_STACK_SIZE];
			int size = 0;
			stack[size++] = *largeTree.rootNodeIndex;
			while (size)
			{
				const int node = stack[--size];
				const int index = node & 0x7fffffff;
				if (node >= 0)
				{
					const b4_AabbCL& leaf = largeTree.leafAabbs[largeTree.leaves[index].m_value];
					if (!overlap(aabb, leaf))
						continue;
					const int l = leaf.m_minIndices[3];
					if (!listed[l])
						emit(l, b, gNumPairs, pairs, maxPairs, filter);
					continue;
				}
				if (!overlap(aabb, largeTree.internalNodeAabbs[index]) || size + 2 > B4_PLVBH_TRAVERSE_MAX_STACK_SIZE)
					continue;
				stack[size++] = largeTree.childNodes[index].x;
				stack[size++] = largeTree.childNodes[index].y;
			}
		}
		else
		{
			for (int k = 0; k < numLarge; ++k)
			{
				const int l = largeAabbIndices[k];
				if (!listed[l] && overlap(aabb, worldAabbs[l]))
					emit(l, b, gNumPairs, pairs, maxPairs, filter);
			}
		}
	}
}
}  // namespace

void classify(int numBodies, const b4_cuRigidBodyData_t* bodies, const unsigned char* large, b4_cuFloat4* snapPos,
			  b4_cuFloat4* snapQuat, unsigned char* wasMoving, unsigned char* listed, int* smallList, int* largeList,
			  int* listedBodies, int* counts, bool snapshot, cudaStream_t stream)
{
	if (numBodies > 0)
		B4_LAUNCH_COOP(classifyKernel, blocksFor(numBodies), kBlock, 0, stream)(numBodies, bodies, large, snapPos, snapQuat,
																	wasMoving, listed, smallList, largeList,
																	listedBodies, counts, snapshot ? 1 : 0);
}

void markLarge(int numLarge, const int* largeAabbIndices, unsigned char* large, cudaStream_t stream)
{
	if (numLarge > 0)
		B4_LAUNCH(markLargeKernel, blocksFor(numLarge), kBlock, 0, stream)(numLarge, largeAabbIndices, large);
}

void updateListedAabbs(int numBodies, const int* gNumListed, const int* listedBodies, const b4_cuRigidBodyData_t* bodies,
					   const b4_cuCollidable_t* collidables, const b4_cuAabb_t* localAabbs, b4_cuAabb_t* worldAabbs,
					   b4_cuSpeculative spec, cudaStream_t stream)
{
	if (const int blocks = b4_GridStrideBlocks(numBodies, kBlock))
		B4_LAUNCH(updateListedAabbsKernel, blocks, kBlock, 0, stream)(gNumListed, listedBodies, bodies, collidables, localAabbs,
															   worldAabbs, spec);
}

void queryStatic(int numBodies, const int* gNumListed, const int* listedBodies, const b4_cuRigidBodyData_t* bodies,
				 const unsigned char* listed, const unsigned char* large, const b4_AabbCL* worldAabbs, StaticTree tree,
				 StaticTree largeTree, const int* largeAabbIndices, int numLarge, int* gNumPairs, b4_cuInt4* pairs,
				 int maxPairs, cudaStream_t stream, SapPairFilter filter)
{
	if (const int blocks = b4_GridStrideBlocks(numBodies, 64))
		B4_LAUNCH(queryStaticKernel, blocks, 64, 0, stream)(gNumListed, listedBodies, bodies, listed, large, worldAabbs,
													 tree, largeTree, largeAabbIndices, numLarge, gNumPairs, pairs,
													 maxPairs, filter);
}
}  // namespace active
}  // namespace b4_cuda
