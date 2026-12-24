// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
The compound midphase's BVH version, a warp per broadphase pair.

One thread walking a compound's tree against a triangle mesh's spends nearly all
its time waiting on the next node, and the GPU has nothing else to run while it
does: a few compound pairs among thousands of others leave it idle. So each pair
gets a warp.

Two trees (a compound against a compound or a mesh) are walked by the whole
warp from one stack in shared memory: each round the lanes take up to 32 node
pairs off it, test them, and push the children of those that overlap. Splitting
the trees into fixed shares instead leaves most lanes idle, since the overlap is
usually all in a few of them. A convex shape's box is small, so for that query
each lane simply takes one of 32 subtrees of the compound (b4_cuMidphaseLaneRoot).
*/
#ifdef B4_CPU
#include <algorithm>
#include <cstdlib>
#include "bullet4/cpu/cpu_launch_clamp.h"
#endif
#include "compound_midphase_cuda.h"
#include "bullet4/shared/launch.h"

namespace b4_cuda
{
using namespace narrowphase;

namespace
{
#define B4_MIDPHASE_WARP 32
#define B4_MIDPHASE_LANE_LEVELS 5  //	2^5 lanes, one subtree each
#define B4_MIDPHASE_BLOCK 128
//	Node pairs per warp in shared memory. Popping from the top keeps the walk
//	depth first, so this holds about 32 per level; a lane that finds it full
//	walks its own pair to the end with a stack of its own instead.
#define B4_MIDPHASE_SHARED_STACK 384

//	b4_cuMidphaseTreeVsTree, by a whole warp; every lane must call it.
template <class Emit>
__device__ void warpTreeVsTree(const b4_cuQuantizedBvhNode* nodesA, const b4_cuBvhInfo& infoA,
							   const b4_cuQuantizedBvhNode* nodesB, const b4_cuBvhInfo& infoB,
							   const b4_cuMidphaseTransform& x, float margin, b4_cuInt2* stack, Emit emit)
{
	const int lane = threadIdx.x % B4_MIDPHASE_WARP;
	if (lane == 0)
		stack[0] = b4_cuMakeInt2(0, 0);
	int count = 1;  //	the same in every lane
	__syncwarp();
	while (count > 0)
	{
		const int taken = min(count, B4_MIDPHASE_WARP);
		const bool active = lane < taken;
		b4_cuInt2 top = b4_cuMakeInt2(0, 0);
		if (active)
			top = stack[count - taken + lane];
		count -= taken;
		__syncwarp();

		bool split = false;
		b4_cuInt2 left = top, right = top;
		if (active)
		{
			const b4_cuQuantizedBvhNode a = nodesA[top.x];
			const b4_cuQuantizedBvhNode b = nodesB[top.y];
			b4_cuFloat4 cA, hA, cB, hB;
			b4_cuMidphaseNodeBox(a, infoA, &cA, &hA);
			b4_cuMidphaseNodeBox(b, infoB, &cB, &hB);
			const b4_cuFloat4 bMin = cB - hB, bMax = cB + hB;
			b4_cuMidphaseBoxIntoA(x, bMin, bMax, &cB, &hB);
			if (b4_cuMidphaseOverlap(cA, hA, cB, hB, margin))
			{
				const bool leafA = b4_cuMidphaseIsLeaf(a), leafB = b4_cuMidphaseIsLeaf(b);
				if (leafA && leafB)  //	(with the two boxes, B's in A's frame: speculative pairs are ranked by them)
					emit(b4_cuMidphaseLeafIndex(a), b4_cuMidphaseLeafIndex(b), cA, hA, cB, hB);
				else if (!leafA && (leafB || hA.x + hA.y + hA.z >= hB.x + hB.y + hB.z))
				{
					split = true;
					left.x = top.x + 1;
					right.x = b4_cuMidphaseRightChild(nodesA, top.x);
				}
				else
				{
					split = true;
					left.y = top.y + 1;
					right.y = b4_cuMidphaseRightChild(nodesB, top.y);
				}
			}
		}

		const unsigned splitting = __ballot_sync(0xffffffffu, split);
		const int pushed = 2 * __popc(splitting);
		if (count + pushed > B4_MIDPHASE_SHARED_STACK)
		{
			if (split)
			{
				//	(this rare path has no boxes at hand: its pairs count as touching, never capped)
				const auto touching = [&](int leafA, int leafB) {
					const b4_cuFloat4 o = b4_cuMakeFloat4(0.f, 0.f, 0.f, 0.f), h = b4_cuMakeFloat4(1.f, 1.f, 1.f, 0.f);
					emit(leafA, leafB, o, h, o, h);
				};
				b4_cuMidphaseTreeVsTree(nodesA, infoA, left.x, nodesB, infoB, left.y, x, false, margin, touching);
				b4_cuMidphaseTreeVsTree(nodesA, infoA, right.x, nodesB, infoB, right.y, x, false, margin, touching);
			}
		}
		else
		{
			if (split)
			{
				const int at = count + 2 * __popc(splitting & ((1u << lane) - 1u));
				stack[at] = right;
				stack[at + 1] = left;
			}
			count += pushed;
		}
		__syncwarp();
	}
}

//	Whether a pair has a compound and a dynamic body: the pairs the midphase walks - but those of a compound of one
//	child that primitiveContactsKernel takes as that child (childShapes given: singleChildCapsulePair).
__device__ __forceinline__ bool needsMidphase(const b4_cuInt4& pair, const BodyData* rigidBodies,
											  const btCollidableGpu* collidables, const btGpuChildShape* childShapes)
{
	if (rigidBodies[pair.x].m_invMass == 0.f && rigidBodies[pair.y].m_invMass == 0.f)
		return false;
	const int a = rigidBodies[pair.x].m_collidableIdx, b = rigidBodies[pair.y].m_collidableIdx;
	return (collidables[a].m_shapeType == B4_NP_SHAPE_COMPOUND_OF_CONVEX_HULLS ||
			collidables[b].m_shapeType == B4_NP_SHAPE_COMPOUND_OF_CONVEX_HULLS) &&
		   !singleChildCapsulePair(collidables, childShapes, a, b);
}

// --- capped speculative pairs (b4_cuSpeculative::maxSpeculativePairs) -------------------------------------------
//
//	A (child, child) pair whose boxes overlap only thanks to the speculative reach is speculative; the others touch,
//	or nearly, and are always paired. With a cap, a pair's speculative candidates are ranked by urgency: the time to
//	impact at the children's closing speed - the gap between their boxes over the speed at which the two bodies
//	(linear and angular velocity, at the point between the boxes) approach along it - so a side swinging down
//	outranks a nearer side at rest; candidates not closing come after all closing ones, the nearest first. Two
//	walks of the pair: the first counts the candidates by urgency (a histogram), which gives the most urgent whole
//	bins that fit a pool of B4_MIDPHASE_SPEC_POOL x the cap; the second emits the touching pairs and gathers the
//	pool, from which the warp takes the most urgent, then each next the one farthest from those taken (spread over
//	the pair), ties to the more urgent and then by children, up to the cap. When the most urgent bin alone overflows
//	the pool, its part with the lowest keys of the children (specKey) is the pool, found by one more walk (or a few).
//	What is picked depends on the candidates alone, not on the order the lanes find them: the same every run.
#define B4_MIDPHASE_SPEC_BINS 64		//	48 for the time to impact (4 per octave from 0.1 ms), 16 for the gap
#define B4_MIDPHASE_SPEC_CANDIDATES 128  //	the pool's room per warp
#define B4_MIDPHASE_SPEC_POOL 4
#define B4_MIDPHASE_SPEC_MAX 64		//	caps above this are this
#define B4_MIDPHASE_SPEC_NOT_CLOSING 1000.f

struct SpecCandidate
{
	float urgency;
	int childA, childB;
	float x, y, z;  //	between the boxes, in the tree's frame
};

//	Urgency of a pair of boxes in the frame of body t (the tree), the other's from body o: 0 when they overlap (a
//	touching pair); else the time to impact [s] while closing, or B4_MIDPHASE_SPEC_NOT_CLOSING + the gap [m].
__device__ __forceinline__ float specUrgency(const b4_cuFloat4& cT, const b4_cuFloat4& hT, const b4_cuFloat4& cO,
											 const b4_cuFloat4& hO, const BodyData& t, const BodyData& o,
											 b4_cuFloat4* between)
{
	const b4_cuFloat4 d = cO - cT;
	const b4_cuFloat4 g = b4_cuMakeFloat4(copysignf(fmaxf(0.f, fabsf(d.x) - hT.x - hO.x), d.x),
											copysignf(fmaxf(0.f, fabsf(d.y) - hT.y - hO.y), d.y),
											copysignf(fmaxf(0.f, fabsf(d.z) - hT.z - hO.z), d.z), 0.f);
	const float gap = sqrtf(g.x * g.x + g.y * g.y + g.z * g.z);
	*between = 0.5f * (cT + cO);
	if (!(gap > 0.f))
		return 0.f;
	b4_cuFloat4 p = b4_cuQuatRotate(t.m_quat, *between) + t.m_pos, dir = b4_cuQuatRotate(t.m_quat, (1.f / gap) * g);
	p.w = dir.w = 0.f;
	const b4_cuFloat4 vT = t.m_linVel + b4_cuCross3(t.m_angVel, p - t.m_pos);
	const b4_cuFloat4 vO = o.m_linVel + b4_cuCross3(o.m_angVel, p - o.m_pos);
	const float closing = -b4_cuDot3F4(vO - vT, dir);  //	(dir: from t's box to o's)
	return closing > 1e-6f ? fmaxf(gap / closing, 1e-7f) : B4_MIDPHASE_SPEC_NOT_CLOSING + gap;
}

__device__ __forceinline__ int specBin(float urgency, float reach)
{
	if (urgency < B4_MIDPHASE_SPEC_NOT_CLOSING)
		return min(47, (int)(4.f * log2f(fmaxf(urgency, 1e-4f) * 1e4f)));
	return 48 + min(15, (int)(16.f * (urgency - B4_MIDPHASE_SPEC_NOT_CLOSING) / fmaxf(reach, 1e-9f)));
}

//	The tie-break among a bin's candidates when it overflows the pool: a key of the children, scrambled (splitmix64's
//	finalizer, a bijection: one key per pair of children) so that the lowest keys are a sample spread over the pair
//	rather than its first children. Its digits, 6 bits each from the top (a histogram's 64 bins), the last 4.
#define B4_MIDPHASE_SPEC_DIGITS 11
__device__ __forceinline__ unsigned long long specKey(int childA, int childB)
{
	unsigned long long k = (unsigned long long)(unsigned)childA << 32 | (unsigned)childB;
	k = (k ^ (k >> 30)) * 0xbf58476d1ce4e5b9ull;
	k = (k ^ (k >> 27)) * 0x94d049bb133111ebull;
	return k ^ (k >> 31);
}
__device__ __forceinline__ int specDigit(unsigned long long key, int depth)
{
	return depth < B4_MIDPHASE_SPEC_DIGITS - 1 ? (int)(key >> (58 - 6 * depth)) & 63 : (int)key & 15;
}
//	Whether a key's first depth digits are prefix.
__device__ __forceinline__ bool specPrefixed(unsigned long long key, int depth, unsigned long long prefix)
{
	return depth == 0 || key >> (64 - 6 * depth) == prefix;
}

//	A warp's choice of its pool, by its lane 0: the bins before bin; or, when the first bin that has candidates alone
//	overflows the pool (partial), those of that bin whose key starts with prefix (depth digits) and then a digit
//	before digitCut.
struct SpecSelect
{
	unsigned long long prefix;
	int bin, depth, digitCut;
	bool partial, refine;
};

//	One pair with a compound (needsMidphase), by the whole warp.
__device__ void midphasePair(int pair, int lane, const b4_cuInt4* pairs, const BodyData* rigidBodies,
							 const btCollidableGpu* collidables, const b4_cuAabb_t* aabbLocalSpace,
							 const b4_cuQuantizedBvhNode* quantizedNodes, const b4_cuBvhInfo* bvhInfos,
							 b4_cuInt4* compoundPairsOut, int* numCompoundPairsOut, int compoundPairCapacity,
							 b4_cuInt4* concavePairsOut, int* numConcavePairsOut, int concavePairCapacity,
							 const b4_cuSpeculative& specIn)
{
	const int bodyA = pairs[pair].x;
	const int bodyB = pairs[pair].y;
	b4_cuSpeculative spec = specIn;
	B4_CU_SPECULATIVE_FOR_PAIR(spec, bodyA, bodyB);
	const btCollidableGpu colA = collidables[rigidBodies[bodyA].m_collidableIdx];
	const btCollidableGpu colB = collidables[rigidBodies[bodyB].m_collidableIdx];
	const bool compoundA = colA.m_shapeType == B4_NP_SHAPE_COMPOUND_OF_CONVEX_HULLS;
	const bool compoundB = colB.m_shapeType == B4_NP_SHAPE_COMPOUND_OF_CONVEX_HULLS;

	//	A compound's m_shapeIndex is where its children start in the shared child
	//	array; a BVH leaf holds the index within the compound.
	auto emitCompoundPair = [&](int childA, int childB) {
		const int i = atomicAdd(numCompoundPairsOut, 1);
		if (i < compoundPairCapacity)
			compoundPairsOut[i] = b4_cuMakeInt4(bodyA, bodyB, childA, childB);
	};

	__shared__ b4_cuInt2 stacks[B4_MIDPHASE_BLOCK / B4_MIDPHASE_WARP][B4_MIDPHASE_SHARED_STACK];
	b4_cuInt2* stack = stacks[threadIdx.x / B4_MIDPHASE_WARP];
	__shared__ unsigned specHists[B4_MIDPHASE_BLOCK / B4_MIDPHASE_WARP][B4_MIDPHASE_SPEC_BINS];
	__shared__ SpecCandidate specPools[B4_MIDPHASE_BLOCK / B4_MIDPHASE_WARP][B4_MIDPHASE_SPEC_CANDIDATES];
	__shared__ int specCounts[B4_MIDPHASE_BLOCK / B4_MIDPHASE_WARP];
	__shared__ SpecSelect specSelects[B4_MIDPHASE_BLOCK / B4_MIDPHASE_WARP];

	//	walk(onLeaf) visits the pair's (child, child) pairs, calling onLeaf(childA, childB, urgency, between) for
	//	each (specUrgency); every lane must call it. Without a cap every one is emitted, as before.
	auto capped = [&](float reach, auto walk) {
		const int cap = min(spec.maxSpeculativePairs, B4_MIDPHASE_SPEC_MAX);
		if (cap <= 0)
		{
			walk([&](int childA, int childB, float, const b4_cuFloat4&) { emitCompoundPair(childA, childB); });
			return;
		}
		const int w = threadIdx.x / B4_MIDPHASE_WARP;
		unsigned* hist = specHists[w];
		SpecCandidate* pool = specPools[w];
		SpecSelect& select = specSelects[w];
		const int room = min(B4_MIDPHASE_SPEC_CANDIDATES, B4_MIDPHASE_SPEC_POOL * cap);
		const auto clearHist = [&] {
			for (int b = lane; b < B4_MIDPHASE_SPEC_BINS; b += B4_MIDPHASE_WARP)
				hist[b] = 0;
		};
		//	(lane 0: the first bins whose counts sum to at most room; the sum in *sum)
		const auto fitting = [&](int* sum) {
			int b = 0;
			*sum = 0;
			while (b < B4_MIDPHASE_SPEC_BINS && *sum + (int)hist[b] <= room)
				*sum += hist[b++];
			return b;
		};
		const auto gather = [&](int childA, int childB, float urgency, const b4_cuFloat4& between) {
			const int i = atomicAdd(&specCounts[w], 1);
			if (i < B4_MIDPHASE_SPEC_CANDIDATES)  //	(no more than room arrive)
				pool[i] = SpecCandidate{urgency, childA, childB, between.x, between.y, between.z};
		};

		clearHist();
		__syncwarp();
		walk([&](int, int, float urgency, const b4_cuFloat4&) {
			if (urgency > 0.f)
				atomicAdd(&hist[specBin(urgency, reach)], 1u);
		});
		__syncwarp();
		if (lane == 0)
		{
			//	The most urgent whole bins that fit the pool. If the most urgent one that has candidates does not fit
			//	alone (a translating body: many children about equally far), part of it: the candidates with the
			//	lowest keys (specKey), which the walks below find, digit by digit.
			int sum;
			const int b = fitting(&sum);
			select = SpecSelect{0ull, b, 0, 0, sum == 0 && b < B4_MIDPHASE_SPEC_BINS, false};
			specCounts[w] = 0;
		}
		__syncwarp();
		const bool partial = select.partial;
		const int cut = select.bin;
		clearHist();
		__syncwarp();
		//	The touching pairs, and the pool; or, partial, a histogram of the bin's candidates by their first digit.
		walk([&](int childA, int childB, float urgency, const b4_cuFloat4& between) {
			if (!(urgency > 0.f))
			{
				emitCompoundPair(childA, childB);
				return;
			}
			const int bin = specBin(urgency, reach);
			if (!partial && bin < cut)
				gather(childA, childB, urgency, between);
			else if (partial && bin == cut)
				atomicAdd(&hist[specDigit(specKey(childA, childB), 0)], 1u);
		});
		if (partial)
		{
			for (;;)
			{
				__syncwarp();
				if (lane == 0)
				{
					//	The first digits that fit; if the first one that has candidates does not fit alone, within it by
					//	the next digit (the last one's are single: a key per pair, so they always fit).
					int sum;
					const int d = fitting(&sum);
					select.refine = sum == 0 && select.depth < B4_MIDPHASE_SPEC_DIGITS - 1;
					if (select.refine)
					{
						select.prefix = select.prefix << 6 | (unsigned long long)d;
						select.depth++;
					}
					else
						select.digitCut = d;
				}
				__syncwarp();
				const SpecSelect s = select;
				if (!s.refine)
					break;
				clearHist();
				__syncwarp();
				walk([&](int childA, int childB, float urgency, const b4_cuFloat4&) {
					if (urgency > 0.f && specBin(urgency, reach) == cut)
					{
						const unsigned long long key = specKey(childA, childB);
						if (specPrefixed(key, s.depth, s.prefix))
							atomicAdd(&hist[specDigit(key, s.depth)], 1u);
					}
				});
			}
			const SpecSelect s = select;
			walk([&](int childA, int childB, float urgency, const b4_cuFloat4& between) {
				if (urgency > 0.f && specBin(urgency, reach) == cut)
				{
					const unsigned long long key = specKey(childA, childB);
					if (specPrefixed(key, s.depth, s.prefix) && specDigit(key, s.depth) < s.digitCut)
						gather(childA, childB, urgency, between);
				}
			});
		}
		__syncwarp();
		//	The pick, by the warp: each lane holds the pool's entries lane, lane + 32, ... with their squared distances
		//	to the nearest one taken (infinite before the first, so the first is the most urgent). Spread only among
		//	the about equally urgent - the tier: up to twice the first's time to impact, or, not closing, twice its
		//	gap - so a localized impact (a plate landing on another's rim) is covered before the spread pulls picks
		//	away from it; past the tier, by urgency alone. Each pick is the lanes' best, reduced across the warp.
		const int n = min(specCounts[w], B4_MIDPHASE_SPEC_CANDIDATES);
		float tier = 0.f;  //	(set at the first pick)
		const auto inTier = [&](int i) { return pool[i].urgency <= tier; };
		const auto prefer = [&](int i, float ni, int j, float nj) {  //	i (nearest ni) over j (nearest nj)?
			if (j < 0)
				return i >= 0;
			if (i < 0)
				return false;
			const SpecCandidate &a = pool[i], &b = pool[j];
			const bool ta = inTier(i), tb = inTier(j);
			if (ta != tb)
				return ta;
			if (ta && ni != nj)
				return ni > nj;
			if (a.urgency != b.urgency)
				return a.urgency < b.urgency;
			return a.childA != b.childA ? a.childA < b.childA : a.childB < b.childB;
		};
		constexpr int slots = B4_MIDPHASE_SPEC_CANDIDATES / B4_MIDPHASE_WARP;
		float nearest[slots];
		bool taken[slots];
		for (int s = 0; s < slots; ++s)
		{
			nearest[s] = INFINITY;
			taken[s] = false;
		}
		int last = -1;
		tier = INFINITY;  //	(every candidate in it for the first pick: the most urgent)
		for (int k = 0; k < cap; ++k)
		{
			int mine = -1;
			float mineNearest = 0.f;
			for (int s = 0; s < slots; ++s)
			{
				const int i = lane + B4_MIDPHASE_WARP * s;
				if (i >= n || taken[s])
					continue;
				if (last >= 0)
				{
					const float dx = pool[i].x - pool[last].x, dy = pool[i].y - pool[last].y,
								dz = pool[i].z - pool[last].z;
					nearest[s] = fminf(nearest[s], dx * dx + dy * dy + dz * dz);
				}
				if (prefer(i, nearest[s], mine, mineNearest))
				{
					mine = i;
					mineNearest = nearest[s];
				}
			}
			for (int offset = B4_MIDPHASE_WARP / 2; offset > 0; offset >>= 1)
			{
				const int other = __shfl_xor_sync(0xffffffffu, mine, offset);
				const float otherNearest = __shfl_xor_sync(0xffffffffu, mineNearest, offset);
				if (prefer(other, otherNearest, mine, mineNearest))
				{
					mine = other;
					mineNearest = otherNearest;
				}
			}
			if (mine < 0)  //	(the same in every lane after the reduction)
				break;
			if (lane == 0)
				emitCompoundPair(pool[mine].childA, pool[mine].childB);
			if (mine % B4_MIDPHASE_WARP == lane)
				taken[mine / B4_MIDPHASE_WARP] = true;
			if (k == 0)
			{
				const float u = pool[mine].urgency;
				tier = u < B4_MIDPHASE_SPEC_NOT_CLOSING
						   ? 2.f * u
						   : B4_MIDPHASE_SPEC_NOT_CLOSING + 2.f * (u - B4_MIDPHASE_SPEC_NOT_CLOSING) + 1e-4f;
			}
			last = mine;
		}
		__syncwarp();
	};

	if (compoundA && compoundB)
	{
		const b4_cuBvhInfo infoA = bvhInfos[colA.m_compoundBvhIndex];
		const b4_cuBvhInfo infoB = bvhInfos[colB.m_compoundBvhIndex];
		const b4_cuMidphaseTransform x = b4_cuMidphaseRelative(rigidBodies[bodyA].m_pos, rigidBodies[bodyA].m_quat,
																 rigidBodies[bodyB].m_pos, rigidBodies[bodyB].m_quat);
		capped(spec.convex, [&](auto onLeaf) {
			warpTreeVsTree(&quantizedNodes[infoA.m_nodeOffset], infoA, &quantizedNodes[infoB.m_nodeOffset], infoB, x,
						   spec.convex, stack,
						   [&](int leafA, int leafB, const b4_cuFloat4& cA, const b4_cuFloat4& hA,
							   const b4_cuFloat4& cB, const b4_cuFloat4& hB) {
							   b4_cuFloat4 between;
							   const float urgency =
								   specUrgency(cA, hA, cB, hB, rigidBodies[bodyA], rigidBodies[bodyB], &between);
							   onLeaf(colA.m_shapeIndex + leafA, colB.m_shapeIndex + leafB, urgency, between);
						   });
		});
		return;
	}

	const int compoundBody = compoundA ? bodyA : bodyB;
	const int otherBody = compoundA ? bodyB : bodyA;
	const btCollidableGpu compound = compoundA ? colA : colB;
	const btCollidableGpu other = compoundA ? colB : colA;
	const b4_cuBvhInfo info = bvhInfos[compound.m_compoundBvhIndex];
	const b4_cuQuantizedBvhNode* nodes = &quantizedNodes[info.m_nodeOffset];

	if (other.m_shapeType == B4_NP_SHAPE_CONCAVE_TRIMESH)
	{
		//	Walked in the mesh's frame; the pair puts the mesh first, as the concave
		//	stages expect, whichever order the broadphase gave.
		const b4_cuBvhInfo meshInfo = bvhInfos[other.m_bvhIndex];
		const b4_cuMidphaseTransform x =
			b4_cuMidphaseRelative(rigidBodies[otherBody].m_pos, rigidBodies[otherBody].m_quat,
								   rigidBodies[compoundBody].m_pos, rigidBodies[compoundBody].m_quat);
		warpTreeVsTree(&quantizedNodes[meshInfo.m_nodeOffset], meshInfo, nodes, info, x, spec.convex,
					   stack,
					   [&](int triangle, int child, const b4_cuFloat4&, const b4_cuFloat4&, const b4_cuFloat4&,
						   const b4_cuFloat4&) {
						   const int i = atomicAdd(numConcavePairsOut, 1);
						   if (i < concavePairCapacity)
							   concavePairsOut[i] =
								   b4_cuMakeInt4(otherBody, compoundBody, triangle, compound.m_shapeIndex + child);
					   });
		return;
	}

	//	(lanes without a subtree stay: a capped pair's walks are the warp's)
	const int root = b4_cuMidphaseLaneRoot(nodes, lane, B4_MIDPHASE_LANE_LEVELS);

	//	A convex hull, a sphere or a plane: the compound's tree queried with the
	//	other shape's box, carried into the compound's frame. A plane's box is
	//	unbounded, so every child of it is paired, as before.
	const b4_cuMidphaseTransform x =
		b4_cuMidphaseRelative(rigidBodies[compoundBody].m_pos, rigidBodies[compoundBody].m_quat,
							   rigidBodies[otherBody].m_pos, rigidBodies[otherBody].m_quat);
	const b4_cuAabb_t box = aabbLocalSpace[rigidBodies[otherBody].m_collidableIdx];
	b4_cuFloat4 centre, half;
	b4_cuMidphaseBoxIntoA(x, box.m_minVec, box.m_maxVec, &centre, &half);
	const b4_cuFloat4 bare = half;  //	(the box without the reach: what a touching child overlaps)
	//	(grown as far as its speculative contacts reach, as its world box is: b4_UpdateAabbs.h)
	const float reach =
		other.m_shapeType == B4_NP_SHAPE_SPHERE || other.m_shapeType == B4_NP_SHAPE_CAPSULE ? spec.sphere : spec.convex;
	half += b4_cuMakeFloat4(reach, reach, reach, 0.f);
	capped(reach, [&](auto onLeaf) {
		if (root < 0)
			return;
		b4_cuMidphaseQuery(nodes, info, root, centre, half, false, [&](int leaf, int node) {
			b4_cuFloat4 c, h, between;
			b4_cuMidphaseNodeBox(nodes[node], info, &c, &h);
			const float urgency =
				specUrgency(c, h, centre, bare, rigidBodies[compoundBody], rigidBodies[otherBody], &between);
			if (compoundA)
				onLeaf(compound.m_shapeIndex + leaf, -1, urgency, between);
			else
				onLeaf(-1, compound.m_shapeIndex + leaf, urgency, between);
		});
	});
}

//	Compounds of at most this many children are walked by one lane (smallPair).
#define B4_MIDPHASE_LANE_CHILDREN 4

//	Whether one lane walks a pair (midphaseLane) rather than the warp: without a cap on speculative pairs (whose
//	selection is the warp's), no triangle mesh, and each compound of at most B4_MIDPHASE_LANE_CHILDREN children,
//	whose trees a lane walks in a few node tests. A robot's link with one shape off the link's origin is a compound
//	of one child: a robot's every pair is such a pair, which the warp walked one at a time with 31 lanes idle.
__device__ __forceinline__ bool smallPair(const b4_cuInt4& pair, const BodyData* rigidBodies,
										  const btCollidableGpu* collidables, const b4_cuSpeculative& spec)
{
	if (spec.maxSpeculativePairs > 0)
		return false;
	const btCollidableGpu& a = collidables[rigidBodies[pair.x].m_collidableIdx];
	const btCollidableGpu& b = collidables[rigidBodies[pair.y].m_collidableIdx];
	if (a.m_shapeType == B4_NP_SHAPE_CONCAVE_TRIMESH || b.m_shapeType == B4_NP_SHAPE_CONCAVE_TRIMESH)
		return false;
	return (a.m_shapeType != B4_NP_SHAPE_COMPOUND_OF_CONVEX_HULLS || a.m_numChildShapes <= B4_MIDPHASE_LANE_CHILDREN) &&
		   (b.m_shapeType != B4_NP_SHAPE_COMPOUND_OF_CONVEX_HULLS || b.m_numChildShapes <= B4_MIDPHASE_LANE_CHILDREN);
}

//	A small pair (smallPair) by one lane: the trees walked with one stack (b4_cuMidphaseTreeVsTree,
//	b4_cuMidphaseQuery from the root), the same (child, child) pairs as the warp's walks (midphasePair), in another
//	order (the contacts' order comes from their sort, not this one's).
__device__ void midphaseLane(int pair, const b4_cuInt4* pairs, const BodyData* rigidBodies,
							 const btCollidableGpu* collidables, const b4_cuAabb_t* aabbLocalSpace,
							 const b4_cuQuantizedBvhNode* quantizedNodes, const b4_cuBvhInfo* bvhInfos,
							 b4_cuInt4* compoundPairsOut, int* numCompoundPairsOut, int compoundPairCapacity,
							 const b4_cuSpeculative& specIn)
{
	const int bodyA = pairs[pair].x;
	const int bodyB = pairs[pair].y;
	b4_cuSpeculative spec = specIn;
	B4_CU_SPECULATIVE_FOR_PAIR(spec, bodyA, bodyB);
	const btCollidableGpu colA = collidables[rigidBodies[bodyA].m_collidableIdx];
	const btCollidableGpu colB = collidables[rigidBodies[bodyB].m_collidableIdx];
	const bool compoundA = colA.m_shapeType == B4_NP_SHAPE_COMPOUND_OF_CONVEX_HULLS;
	const bool compoundB = colB.m_shapeType == B4_NP_SHAPE_COMPOUND_OF_CONVEX_HULLS;
	auto emitCompoundPair = [&](int childA, int childB) {
		const int i = atomicAdd(numCompoundPairsOut, 1);
		if (i < compoundPairCapacity)
			compoundPairsOut[i] = b4_cuMakeInt4(bodyA, bodyB, childA, childB);
	};
	if (compoundA && compoundB)
	{
		const b4_cuBvhInfo infoA = bvhInfos[colA.m_compoundBvhIndex];
		const b4_cuBvhInfo infoB = bvhInfos[colB.m_compoundBvhIndex];
		const b4_cuMidphaseTransform x = b4_cuMidphaseRelative(rigidBodies[bodyA].m_pos, rigidBodies[bodyA].m_quat,
																 rigidBodies[bodyB].m_pos, rigidBodies[bodyB].m_quat);
		b4_cuMidphaseTreeVsTree(&quantizedNodes[infoA.m_nodeOffset], infoA, 0, &quantizedNodes[infoB.m_nodeOffset],
								 infoB, 0, x, false, spec.convex, [&](int leafA, int leafB) {
									 emitCompoundPair(colA.m_shapeIndex + leafA, colB.m_shapeIndex + leafB);
								 });
		return;
	}
	const int compoundBody = compoundA ? bodyA : bodyB;
	const int otherBody = compoundA ? bodyB : bodyA;
	const btCollidableGpu compound = compoundA ? colA : colB;
	const btCollidableGpu other = compoundA ? colB : colA;
	const b4_cuBvhInfo info = bvhInfos[compound.m_compoundBvhIndex];
	const b4_cuQuantizedBvhNode* nodes = &quantizedNodes[info.m_nodeOffset];
	const b4_cuMidphaseTransform x =
		b4_cuMidphaseRelative(rigidBodies[compoundBody].m_pos, rigidBodies[compoundBody].m_quat,
							   rigidBodies[otherBody].m_pos, rigidBodies[otherBody].m_quat);
	const b4_cuAabb_t box = aabbLocalSpace[rigidBodies[otherBody].m_collidableIdx];
	b4_cuFloat4 centre, half;
	b4_cuMidphaseBoxIntoA(x, box.m_minVec, box.m_maxVec, &centre, &half);
	const float reach =
		other.m_shapeType == B4_NP_SHAPE_SPHERE || other.m_shapeType == B4_NP_SHAPE_CAPSULE ? spec.sphere : spec.convex;
	half += b4_cuMakeFloat4(reach, reach, reach, 0.f);
	b4_cuMidphaseQuery(nodes, info, 0, centre, half, false, [&](int leaf, int) {
		if (compoundA)
			emitCompoundPair(compound.m_shapeIndex + leaf, -1);
		else
			emitCompoundPair(-1, compound.m_shapeIndex + leaf);
	});
}

//	A warp per 32 pairs: each lane tells whether its pair has a compound (a coalesced look at the pair, its
//	bodies and shapes), and walks it itself if it is small (smallPair); then the warp walks the others one after
//	the other. Most pairs have none (a robot's capsules, spheres and the ground), and a warp per pair spent its
//	loads finding that out.
__global__ void compoundMidphaseKernelImpl(const b4_cuInt4* pairs, const BodyData* rigidBodies,
										   const btCollidableGpu* collidables, const b4_cuAabb_t* aabbLocalSpace,
										   const b4_cuQuantizedBvhNode* quantizedNodes, const b4_cuBvhInfo* bvhInfos,
										   b4_cuInt4* compoundPairsOut, int* numCompoundPairsOut,
										   int compoundPairCapacity, b4_cuInt4* concavePairsOut,
										   int* numConcavePairsOut, int concavePairCapacity, int numPairs,
										   const int* gNumPairs, b4_cuSpeculative spec, const btGpuChildShape* childShapes)
{
	B4_CU_SPECULATIVE_FROM_DEVICE(spec);
	//	Launch grids are sized from a reserved capacity so they stay fixed across
	//	steps (a CUDA graph bakes them in); the real count comes from device memory.
	if (gNumPairs)
		numPairs = *gNumPairs;
	const int first = (blockIdx.x * blockDim.x + threadIdx.x) / B4_MIDPHASE_WARP * B4_MIDPHASE_WARP;
	const int lane = threadIdx.x % B4_MIDPHASE_WARP;
	if (first >= numPairs)
		return;
	const int mine = first + lane;
	bool needs = mine < numPairs && needsMidphase(pairs[mine], rigidBodies, collidables, childShapes);
	if (needs && smallPair(pairs[mine], rigidBodies, collidables, spec))
	{
		midphaseLane(mine, pairs, rigidBodies, collidables, aabbLocalSpace, quantizedNodes, bvhInfos, compoundPairsOut,
					 numCompoundPairsOut, compoundPairCapacity, spec);
		needs = false;
	}
	unsigned todo = __ballot_sync(0xffffffffu, needs);
	while (todo)
	{
		const int k = __ffs(todo) - 1;
		todo &= todo - 1;
		midphasePair(first + k, lane, pairs, rigidBodies, collidables, aabbLocalSpace, quantizedNodes, bvhInfos,
					 compoundPairsOut, numCompoundPairsOut, compoundPairCapacity, concavePairsOut, numConcavePairsOut,
					 concavePairCapacity, spec);
		__syncwarp();
	}
}

#ifdef B4_CPU
//	The CPU engine's midphase without a cap on speculative pairs: a pair at a time by one thread, the trees walked
//	with one stack (b4_cuMidphaseTreeVsTree, b4_cuMidphaseQuery from the root) - the same (child, child) pairs as
//	the warp's walks (a pair of leaves whose boxes overlap overlaps at every pair of their ancestors, whichever is
//	split first), where the warp's ballots and shuffles switch 32 fibers at every round.
void midphasePairSerial(int pair, const b4_cuInt4* pairs, const BodyData* rigidBodies,
						const btCollidableGpu* collidables, const b4_cuAabb_t* aabbLocalSpace,
						const b4_cuQuantizedBvhNode* quantizedNodes, const b4_cuBvhInfo* bvhInfos,
						b4_cuInt4* compoundPairsOut, int* numCompoundPairsOut, int compoundPairCapacity,
						b4_cuInt4* concavePairsOut, int* numConcavePairsOut, int concavePairCapacity,
						const b4_cuSpeculative& specIn)
{
	const int bodyA = pairs[pair].x;
	const int bodyB = pairs[pair].y;
	b4_cuSpeculative spec = specIn;
	B4_CU_SPECULATIVE_FOR_PAIR(spec, bodyA, bodyB);
	const btCollidableGpu colA = collidables[rigidBodies[bodyA].m_collidableIdx];
	const btCollidableGpu colB = collidables[rigidBodies[bodyB].m_collidableIdx];
	const bool compoundA = colA.m_shapeType == B4_NP_SHAPE_COMPOUND_OF_CONVEX_HULLS;
	const bool compoundB = colB.m_shapeType == B4_NP_SHAPE_COMPOUND_OF_CONVEX_HULLS;
	auto emitCompoundPair = [&](int childA, int childB) {
		const int i = (*numCompoundPairsOut)++;
		if (i < compoundPairCapacity)
			compoundPairsOut[i] = b4_cuMakeInt4(bodyA, bodyB, childA, childB);
	};
	if (compoundA && compoundB)
	{
		const b4_cuBvhInfo infoA = bvhInfos[colA.m_compoundBvhIndex];
		const b4_cuBvhInfo infoB = bvhInfos[colB.m_compoundBvhIndex];
		const b4_cuMidphaseTransform x = b4_cuMidphaseRelative(rigidBodies[bodyA].m_pos, rigidBodies[bodyA].m_quat,
																 rigidBodies[bodyB].m_pos, rigidBodies[bodyB].m_quat);
		b4_cuMidphaseTreeVsTree(&quantizedNodes[infoA.m_nodeOffset], infoA, 0, &quantizedNodes[infoB.m_nodeOffset],
								 infoB, 0, x, false, spec.convex, [&](int leafA, int leafB) {
									 emitCompoundPair(colA.m_shapeIndex + leafA, colB.m_shapeIndex + leafB);
								 });
		return;
	}
	const int compoundBody = compoundA ? bodyA : bodyB;
	const int otherBody = compoundA ? bodyB : bodyA;
	const btCollidableGpu compound = compoundA ? colA : colB;
	const btCollidableGpu other = compoundA ? colB : colA;
	const b4_cuBvhInfo info = bvhInfos[compound.m_compoundBvhIndex];
	const b4_cuQuantizedBvhNode* nodes = &quantizedNodes[info.m_nodeOffset];
	if (other.m_shapeType == B4_NP_SHAPE_CONCAVE_TRIMESH)
	{
		const b4_cuBvhInfo meshInfo = bvhInfos[other.m_bvhIndex];
		const b4_cuMidphaseTransform x =
			b4_cuMidphaseRelative(rigidBodies[otherBody].m_pos, rigidBodies[otherBody].m_quat,
								   rigidBodies[compoundBody].m_pos, rigidBodies[compoundBody].m_quat);
		b4_cuMidphaseTreeVsTree(&quantizedNodes[meshInfo.m_nodeOffset], meshInfo, 0, nodes, info, 0, x, false,
								 spec.convex, [&](int triangle, int child) {
									 const int i = (*numConcavePairsOut)++;
									 if (i < concavePairCapacity)
										 concavePairsOut[i] = b4_cuMakeInt4(otherBody, compoundBody, triangle,
																			 compound.m_shapeIndex + child);
								 });
		return;
	}
	const b4_cuMidphaseTransform x =
		b4_cuMidphaseRelative(rigidBodies[compoundBody].m_pos, rigidBodies[compoundBody].m_quat,
							   rigidBodies[otherBody].m_pos, rigidBodies[otherBody].m_quat);
	const b4_cuAabb_t box = aabbLocalSpace[rigidBodies[otherBody].m_collidableIdx];
	b4_cuFloat4 centre, half;
	b4_cuMidphaseBoxIntoA(x, box.m_minVec, box.m_maxVec, &centre, &half);
	const float reach =
		other.m_shapeType == B4_NP_SHAPE_SPHERE || other.m_shapeType == B4_NP_SHAPE_CAPSULE ? spec.sphere : spec.convex;
	half += b4_cuMakeFloat4(reach, reach, reach, 0.f);
	b4_cuMidphaseQuery(nodes, info, 0, centre, half, false, [&](int leaf, int) {
		if (compoundA)
			emitCompoundPair(compound.m_shapeIndex + leaf, -1);
		else
			emitCompoundPair(-1, compound.m_shapeIndex + leaf);
	});
}
#endif

}  // namespace

void compoundMidphaseKernel(int numPairsLaunch, const b4_cuInt4* pairs, const BodyData* rigidBodies,
							const btCollidableGpu* collidables, const b4_cuAabb_t* aabbLocalSpace,
							const b4_cuQuantizedBvhNode* quantizedNodes, const b4_cuBvhInfo* bvhInfos,
							b4_cuInt4* compoundPairsOut, int* numCompoundPairsOut, int compoundPairCapacity,
							b4_cuInt4* concavePairsOut, int* numConcavePairsOut, int concavePairCapacity, int numPairs,
							cudaStream_t stream, const int* gNumPairs, b4_cuSpeculative spec,
							const btGpuChildShape* childShapes)
{
	if (numPairsLaunch <= 0)
		return;
	const int blockSize = B4_MIDPHASE_BLOCK;
	//	(a lane per pair: a warp per 32)
	const long long threads = ((long long)numPairsLaunch + B4_MIDPHASE_WARP - 1) / B4_MIDPHASE_WARP * B4_MIDPHASE_WARP;
	int blocks = (int)((threads + blockSize - 1) / blockSize);
#ifdef B4_CPU
	//	(the pairs by the launching thread for a few thousand, the kernel on all the threads for more;
	//	set_cpu_options(midphase=...) chooses either: see mmpCpuSerial)
	const int count = gNumPairs ? std::min(*gNumPairs, numPairsLaunch) : std::min(numPairs, numPairsLaunch);
#ifdef __EMSCRIPTEN__
	const bool useSerialMidphase = true;
#else
	const bool useSerialMidphase = spec.maxSpeculativePairs <= 0 && mmpCpuSerial(mmp_cpu::kCpuMidphase, count, 4096);
#endif
	if (useSerialMidphase)
	{
		B4_CU_SPECULATIVE_FROM_DEVICE(spec);
		for (int i = 0; i < count; ++i)
			if (needsMidphase(pairs[i], rigidBodies, collidables, childShapes))
				midphasePairSerial(i, pairs, rigidBodies, collidables, aabbLocalSpace, quantizedNodes, bvhInfos,
								   compoundPairsOut, numCompoundPairsOut, compoundPairCapacity, concavePairsOut,
								   numConcavePairsOut, concavePairCapacity, spec);
		return;
	}
	blocks = mmpCpuBlocksFor(blocks, blockSize, gNumPairs, numPairs);  // (cpu/b4_CpuLaunchClamp.h)
	if (blocks <= 0)
		return;
#endif
	B4_LAUNCH_COOP(compoundMidphaseKernelImpl, blocks, blockSize, 0, stream)(
		pairs, rigidBodies, collidables, aabbLocalSpace, quantizedNodes, bvhInfos, compoundPairsOut,
		numCompoundPairsOut, compoundPairCapacity, concavePairsOut, numConcavePairsOut, concavePairCapacity, numPairs,
		gNumPairs, spec, childShapes);
}

}  // namespace b4_cuda
