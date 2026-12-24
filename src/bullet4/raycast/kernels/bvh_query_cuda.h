// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
Batched queries on the parallel linear BVH (b4_GpuParallelLinearBvhCUDA): a segment - a ray, or a box swept along
one - or an AABB against the tree, each leaf the query reaches handed to a callback with its body.

Lineage. Bullet 3's OpenCL ray cast (b3GpuRaycast with plbvhRayTraverse in b3GpuParallelLinearBvh) wrote every
ray/AABB overlap into a global pair buffer, read the count back, sorted the pairs by ray and only then ran the exact
tests, so the closest hit could not shorten a ray. This walk is Bullet 2's instead (btDbvt::rayTestInternal, which
btDbvtBroadphase::rayTest uses): the exact test runs at each leaf as the walk reaches it, the nearer child first, and
every hit shortens the segment (its lambda_max), so the subtrees behind a hit are never entered. Nothing is written
per candidate and nothing is read back, so a batch can be captured into a CUDA graph. A swept box widens every node
box by its half extents, as btDbvtBroadphase::rayTest's aabbMin/aabbMax do for convex sweeps.

__host__ __device__: the CUDA kernels and the CPU backend's loops share it.

The fast path is SegmentWalker over PackedTree: each internal node packed with both children's boxes and collision
group unions (packNode, climbGroups), and the walk an iterator, so a kernel has one copy of its exact tests. On an
RTX 5090, 1M random rays among 50k bodies take 2.2 ms this way against 7.3 ms for Bullet 3's pair pipeline, and
766k height-scan rays on a 524k-triangle terrain 0.25 ms against 1.1 ms (BulletPerformanceTest/ray_bench). walkSegment
and walkOverlap with a callback are there for queries that want one.

Rules the shape casts rely on:
	* A node is skipped only when its entry is past the current maxFraction (strictly), so a tie reaches the leaf.
	* No NaN: a zero component of the segment is replaced by 1e-30 (its inverse is finite), so infinite or huge
	  boxes (planes) give infinities, never inf * 0.
	* The nearest-first stack holds 64 postponed subtrees. A deeper tree (duplicate Morton codes can make one) does
	  not lose any: on overflow the walk finishes, then walks the whole tree again without a stack (parent links),
	  still pruned by maxFraction.
*/
#ifndef B4_BVH_QUERY_CUDA_H
#define B4_BVH_QUERY_CUDA_H

#include "bullet4/broadphase/sap_aabb_cuda.h"
#include "bullet4/parallel/sort_data.h"
#include "bullet4/shared/cuda_math.h"

#if defined(_MSC_VER) && !defined(__CUDA_ARCH__)
#include <intrin.h>
#endif

#ifdef __CUDACC__
#define B4_BVHQ_HD __host__ __device__ __forceinline__
#else
#define B4_BVHQ_HD inline
#endif

namespace b4_bvhq
{
///	A tree as b4_GpuParallelLinearBvhCUDA builds it. A node index with its top bit set is internal (its index is the
///	rest), otherwise it is a leaf (an index into `leaves`).
struct TreeView
{
	const int* root;                  //	one int: the root (-1: empty)
	const b4_cuInt2* children;        //	per internal node: left, right
	const b4_SapAabbCUDA* nodeAabbs;  //	per internal node
	const b4_SortData* leaves;        //	per leaf: m_value indexes leafAabbs
	const b4_SapAabbCUDA* leafAabbs;  //	m_minIndices[3]: the body
	const int* internalParents;       //	per internal node: its parent (the root's: -1); for the overflow walk
	const int* leafParents;           //	per leaf: its parent
	int numLeaves;                    //	0: empty
};

///	AABBs tested one by one (few large ones; m_minIndices[3]: the body).
struct ListView
{
	const b4_SapAabbCUDA* aabbs;
	int count;
};

///	from + t (to - from) for t in [0, maxFraction], every box widened by the half extents (0 for a ray).
struct Segment
{
	float ox, oy, oz;
	float ix, iy, iz;  //	1 / (to - from) per axis, a zero component replaced by 1e-30
	float hx, hy, hz;
};

B4_BVHQ_HD float safeInverse(float d) { return 1.f / (d == 0.f ? 1e-30f : d); }

B4_BVHQ_HD Segment makeSegment(float fx, float fy, float fz, float tx, float ty, float tz, float hx = 0.f,
							   float hy = 0.f, float hz = 0.f)
{
	Segment s;
	s.ox = fx;
	s.oy = fy;
	s.oz = fz;
	s.ix = safeInverse(tx - fx);
	s.iy = safeInverse(ty - fy);
	s.iz = safeInverse(tz - fz);
	s.hx = hx;
	s.hy = hy;
	s.hz = hz;
	return s;
}

///	Whether the segment enters the box (widened by its half extents) at a fraction no later than maxFraction;
///	*entry: that fraction (0 if it starts inside).
B4_BVHQ_HD bool entersBox(const Segment& s, const b4_cuFloat4& lo, const b4_cuFloat4& hi, float maxFraction,
							float* entry)
{
	const float x0 = (lo.x - s.hx - s.ox) * s.ix, x1 = (hi.x + s.hx - s.ox) * s.ix;
	const float y0 = (lo.y - s.hy - s.oy) * s.iy, y1 = (hi.y + s.hy - s.oy) * s.iy;
	const float z0 = (lo.z - s.hz - s.oz) * s.iz, z1 = (hi.z + s.hz - s.oz) * s.iz;
	const float tNear = fmaxf(fmaxf(fminf(x0, x1), fminf(y0, y1)), fmaxf(fminf(z0, z1), 0.f));
	const float tFar = fminf(fminf(fmaxf(x0, x1), fmaxf(y0, y1)), fminf(fmaxf(z0, z1), maxFraction));
	*entry = tNear;
	//	(a little slack: an exact test may touch a box face the slab arithmetic rounds away)
	return tNear <= tFar * (1.f + 1e-6f) + 1e-7f;
}

B4_BVHQ_HD bool enters(const Segment& s, const b4_SapAabbCUDA& b, float maxFraction, float* entry)
{
	//	(two 16-byte loads)
	return entersBox(s, reinterpret_cast<const b4_cuFloat4*>(&b)[0], reinterpret_cast<const b4_cuFloat4*>(&b)[1],
					 maxFraction, entry);
}

B4_BVHQ_HD bool overlaps(const b4_SapAabbCUDA& a, const b4_SapAabbCUDA& b)
{
	return a.m_min[0] <= b.m_max[0] && a.m_max[0] >= b.m_min[0] && a.m_min[1] <= b.m_max[1] &&
		   a.m_max[1] >= b.m_min[1] && a.m_min[2] <= b.m_max[2] && a.m_max[2] >= b.m_min[2];
}

B4_BVHQ_HD bool isLeaf(int node) { return node >= 0; }
B4_BVHQ_HD int internalIndex(int node) { return node & 0x7FFFFFFF; }

B4_BVHQ_HD const b4_SapAabbCUDA& nodeAabb(const TreeView& t, int node)
{
	return isLeaf(node) ? t.leafAabbs[t.leaves[node].m_value] : t.nodeAabbs[internalIndex(node)];
}

B4_BVHQ_HD int leafBody(const TreeView& t, int leaf) { return t.leafAabbs[t.leaves[leaf].m_value].m_minIndices[3]; }

B4_BVHQ_HD int parentOf(const TreeView& t, int node)
{
	const int p = isLeaf(node) ? t.leafParents[node] : t.internalParents[internalIndex(node)];
	return p < 0 ? p : (p | (int)0x80000000);
}

///	Every leaf whose box the test accepts, depth first through parent links: no stack. accept(box) decides per node
///	(it may read state onLeaf changes, such as maxFraction). Used when the stack of the ordered walks overflows.
template <class Accept, class OnLeaf>
B4_BVHQ_HD bool walkStackless(const TreeView& t, int root, Accept& accept, OnLeaf& onLeaf)
{
	int node = root;
	int came = 0;  //	0: down from the parent, 1: up from the left child, 2: up from the right child
	for (;;)
	{
		bool up = false;
		if (came == 0)
		{
			if (accept(nodeAabb(t, node)))
			{
				if (isLeaf(node))
				{
					if (!onLeaf(leafBody(t, node)))
						return false;
					up = true;
				}
				else
					node = t.children[internalIndex(node)].x;
			}
			else
				up = true;
		}
		else if (came == 1)
		{
			node = t.children[internalIndex(node)].y;
			came = 0;
		}
		else
			up = true;
		if (up)
		{
			if (node == root)
				return true;
			const int parent = parentOf(t, node);
			came = t.children[internalIndex(parent)].x == node ? 1 : 2;
			node = parent;
		}
	}
}

#define B4_BVHQ_STACK 64

///	The tree repacked for walks (packNode): each internal node holds its two children's boxes, so a step down is one
///	64-byte load instead of the child pair, then each child's box (a leaf's through its sorted index). Node i is four
///	float4: the left child's min and max, the right child's min and max; the w of each min holds the child as an int,
///	an internal node's index or -(body + 1) for a leaf, and the w of each max the union of the collision groups of the
///	bodies below that child (unsigned bits; 0 for disabled and deleted bodies), so a query whose collision mask
///	shares no bit with it skips the subtree. (The node layout of Aila and Laine's GPU ray traversal.)
struct PackedTree
{
	const b4_cuFloat4* nodes;  //	4 per internal node; nullptr: walk `tree` instead
	TreeView tree;             //	the same tree: its root, a tree of one leaf, and the walk after a stack overflow
};

B4_BVHQ_HD float intBitsToFloat(int i)
{
	union
	{
		int i;
		float f;
	} u;
	u.i = i;
	return u.f;
}

B4_BVHQ_HD int floatBitsToInt(float f)
{
	union
	{
		int i;
		float f;
	} u;
	u.f = f;
	return u.i;
}

///	Internal node i of t, packed (4 float4 at out). childGroups: the union of the groups below each child, two per
///	internal node (climbGroups), or nullptr: every group.
B4_BVHQ_HD void packNode(const TreeView& t, int i, const unsigned* childGroups, b4_cuFloat4* out)
{
	const b4_cuInt2 c = t.children[i];
	for (int k = 0; k < 2; ++k)
	{
		const int child = k ? c.y : c.x;
		const b4_SapAabbCUDA& b = nodeAabb(t, child);
		const int code = isLeaf(child) ? -(leafBody(t, child) + 1) : internalIndex(child);
		const unsigned groups = childGroups ? childGroups[2 * i + k] : 0xFFFFFFFFu;
		out[2 * k] = b4_cuMakeFloat4(b.m_min[0], b.m_min[1], b.m_min[2], intBitsToFloat(code));
		out[2 * k + 1] = b4_cuMakeFloat4(b.m_max[0], b.m_max[1], b.m_max[2], intBitsToFloat((int)groups));
	}
}

///	The segment against the tree, nearest subtree first. onLeaf(body, &maxFraction) runs the exact test of a body
///	whose box the segment enters; it shortens maxFraction on a hit, and returns false to stop the walk (an any-hit
///	query). Returns false if onLeaf stopped it.
template <class OnLeaf>
B4_BVHQ_HD bool walkSegment(const TreeView& t, const Segment& s, float* maxFraction, OnLeaf& onLeaf)
{
	if (t.numLeaves <= 0)
		return true;
	const int root = *t.root;
	if (root == -1)
		return true;
	float entry;
	if (!enters(s, nodeAabb(t, root), *maxFraction, &entry))
		return true;
	int stackNode[B4_BVHQ_STACK];
	float stackEntry[B4_BVHQ_STACK];
	int depth = 0;
	bool overflow = false;
	int node = root;
	for (;;)
	{
		bool next = false;
		if (isLeaf(node))
		{
			if (!onLeaf(leafBody(t, node), maxFraction))
				return false;
		}
		else
		{
			const b4_cuInt2 c = t.children[internalIndex(node)];
			float eL, eR;
			const bool inL = enters(s, nodeAabb(t, c.x), *maxFraction, &eL);
			const bool inR = enters(s, nodeAabb(t, c.y), *maxFraction, &eR);
			if (inL && inR)
			{
				const bool leftFirst = eL <= eR;
				node = leftFirst ? c.x : c.y;
				next = true;
				if (depth < B4_BVHQ_STACK)
				{
					stackNode[depth] = leftFirst ? c.y : c.x;
					stackEntry[depth++] = leftFirst ? eR : eL;
				}
				else
					overflow = true;
			}
			else if (inL || inR)
			{
				node = inL ? c.x : c.y;
				next = true;
			}
		}
		if (!next)
		{
			//	the nearest postponed subtree still within reach
			while (depth > 0)
			{
				--depth;
				if (stackEntry[depth] <= *maxFraction)
				{
					node = stackNode[depth];
					next = true;
					break;
				}
			}
			if (!next)
				break;
		}
	}
	if (!overflow)
		return true;
	auto accept = [&](const b4_SapAabbCUDA& box) {
		float e;
		return enters(s, box, *maxFraction, &e);
	};
	auto leaf = [&](int body) { return onLeaf(body, maxFraction); };
	return walkStackless(t, root, accept, leaf);
}

///	Leaf `leaf`'s share of the group unions: up from the leaf, each internal node's slot for the child it comes
///	from gets the union below that child; the second of a node's two children to arrive goes on up (visits: one per
///	internal node, zeroed first). One call per leaf, in any order, in parallel. (The bottom-up pass of Karras's
///	parallel BVH construction, which Bullet 3's PLBVH builds its tree with.)
B4_BVHQ_HD void climbGroups(const TreeView& t, int leaf, unsigned groups, unsigned* childGroups, int* visits)
{
	int node = leaf;
	int parent = t.numLeaves > 1 ? t.leafParents[leaf] : -1;
	while (parent >= 0)
	{
		const int side = t.children[parent].x == node ? 0 : 1;
#ifdef __CUDA_ARCH__
		atomicExch(&childGroups[2 * parent + side], groups);
		__threadfence();
		if (atomicAdd(&visits[parent], 1) == 0)
			return;
		groups |= atomicOr(&childGroups[2 * parent + 1 - side], 0u);
#elif defined(_MSC_VER)
		_InterlockedExchange(reinterpret_cast<volatile long*>(&childGroups[2 * parent + side]), (long)groups);
		if (_InterlockedExchangeAdd(reinterpret_cast<volatile long*>(&visits[parent]), 1) == 0)
			return;
		groups |= (unsigned)_InterlockedOr(reinterpret_cast<volatile long*>(&childGroups[2 * parent + 1 - side]), 0);
#else
		__atomic_store_n(&childGroups[2 * parent + side], groups, __ATOMIC_SEQ_CST);
		if (__atomic_fetch_add(&visits[parent], 1, __ATOMIC_SEQ_CST) == 0)
			return;
		groups |= __atomic_load_n(&childGroups[2 * parent + 1 - side], __ATOMIC_SEQ_CST);
#endif
		node = parent | (int)0x80000000;
		parent = t.internalParents[parent];
	}
}

///	The bodies a segment reaches, one at a time: the few large boxes in order, then up to two packed trees nearest
///	child first, each subtree pruned by the current maxFraction and the collision mask. The caller tests each body
///	and shortens maxFraction on a hit:
///
///		SegmentWalker w;
///		w.begin(list, &largeTree, &smallTree, segment, mask);
///		int body;
///		while (w.next(maxFraction, &body))
///			... exact test of body, maxFraction = its hit ...
///
///	The walk itself has no callback, so a kernel has one copy of its exact tests (where a callback walk inlines one
///	per call site), and a GPU warp stays in the walk loop until each of its rays has a body to test. After a stack
///	overflow the tree is walked again without a stack, as walkSegment does.
struct SegmentWalker
{
	ListView list;
	const PackedTree* trees[2];
	Segment s;
	unsigned mask;
	int phase;  //	0: the list, 1/2: tree 0 with a stack / without, 3/4: tree 1, 5: done
	bool started;  //	the phase's tree entered
	int listIndex;
	int node;  //	the internal node to step into, -1: pop
	int depth;
	bool overflow;
	int root;  //	the current tree's root (stackless walk)
	int came;  //	stackless walk: 0 down from the parent, 1 up from the left child, 2 up from the right
	bool pendingUp;
	int stackCode[B4_BVHQ_STACK];
	float stackEntry[B4_BVHQ_STACK];

	B4_BVHQ_HD void begin(const ListView& l, const PackedTree* tree0, const PackedTree* tree1, const Segment& seg,
						  unsigned queryMask)
	{
		list = l;
		trees[0] = tree0;
		trees[1] = tree1;
		s = seg;
		mask = queryMask;
		phase = 0;
		started = false;
		listIndex = 0;
	}

	//	Tree k entered: false if it has nothing for the segment (a tree of one leaf yields it: *single). Without packed
	//	nodes it is walked without a stack (phase + 1).
	B4_BVHQ_HD bool startTree(int k, float maxFraction, int* body, bool* single)
	{
		*single = false;
		const PackedTree* p = trees[k];
		if (!p || p->tree.numLeaves <= 0)
			return false;
		root = *p->tree.root;
		if (root == -1)
			return false;
		float e;
		if (!enters(s, nodeAabb(p->tree, root), maxFraction, &e))
			return false;
		if (isLeaf(root))
		{
			*single = true;
			*body = leafBody(p->tree, root);
			return false;
		}
		if (!p->nodes)
		{
			phase += 1;
			node = root;
			came = 0;
			pendingUp = false;
			return true;
		}
		node = internalIndex(root);
		depth = 0;
		overflow = false;
		return true;
	}

	//	The next leaf of the packed tree, or false when it is done.
	B4_BVHQ_HD bool stepPacked(const PackedTree& p, float maxFraction, int* body)
	{
		for (;;)
		{
			if (node >= 0)
			{
				const b4_cuFloat4* n = p.nodes + 4 * node;
				const b4_cuFloat4 l0 = n[0], l1 = n[1], r0 = n[2], r1 = n[3];
				float eL, eR;
				//	(both tests always, no branch: the group test only clears the result)
				bool inL = entersBox(s, l0, l1, maxFraction, &eL) & ((floatBitsToInt(l1.w) & (int)mask) != 0);
				const bool inR = entersBox(s, r0, r1, maxFraction, &eR) & ((floatBitsToInt(r1.w) & (int)mask) != 0);
				int first = floatBitsToInt(l0.w);
				const int right = floatBitsToInt(r0.w);
				if (inL && inR)
				{
					int second = right;
					float secondEntry = eR;
					if (eR < eL)
					{
						second = first;
						secondEntry = eL;
						first = right;
					}
					if (depth < B4_BVHQ_STACK)
					{
						stackCode[depth] = second;
						stackEntry[depth++] = secondEntry;
					}
					else
						overflow = true;
				}
				else if (inR)
				{
					inL = true;
					first = right;
				}
				if (inL)
				{
					if (first >= 0)
					{
						node = first;
						continue;
					}
					node = -1;
					*body = -first - 1;
					return true;
				}
				node = -1;
			}
			//	the nearest postponed child still within reach
			if (depth == 0)
				return false;
			--depth;
			if (stackEntry[depth] > maxFraction)
				continue;
			const int c = stackCode[depth];
			if (c >= 0)
				node = c;
			else
			{
				*body = -c - 1;
				return true;
			}
		}
	}

	//	The next leaf of the tree walked without a stack (node, came), or false when it is done.
	B4_BVHQ_HD bool stepStackless(const TreeView& t, float maxFraction, int* body)
	{
		for (;;)
		{
			bool up = pendingUp;
			pendingUp = false;
			if (!up)
			{
				if (came == 0)
				{
					float e;
					if (enters(s, nodeAabb(t, node), maxFraction, &e))
					{
						if (isLeaf(node))
						{
							*body = leafBody(t, node);
							pendingUp = true;
							return true;
						}
						node = t.children[internalIndex(node)].x;
					}
					else
						up = true;
				}
				else if (came == 1)
				{
					node = t.children[internalIndex(node)].y;
					came = 0;
				}
				else
					up = true;
			}
			if (up)
			{
				if (node == root)
					return false;
				const int parent = parentOf(t, node);
				came = t.children[internalIndex(parent)].x == node ? 1 : 2;
				node = parent;
			}
		}
	}

	///	The next body whose box the segment enters before maxFraction (in a group of the mask, for the trees), or
	///	false when there is none left. (A body may come twice after a stack overflow.)
	B4_BVHQ_HD bool next(float maxFraction, int* body)
	{
		for (;;)
		{
			if (phase == 0)
			{
				while (listIndex < list.count)
				{
					const b4_SapAabbCUDA& b = list.aabbs[listIndex++];
					float e;
					if (enters(s, b, maxFraction, &e))
					{
						*body = b.m_minIndices[3];
						return true;
					}
				}
				phase = 1;
				started = false;
				continue;
			}
			if (phase >= 5)
				return false;
			const int k = (phase - 1) / 2;  //	phases 1, 2: tree 0; 3, 4: tree 1
			if (!started)
			{
				started = true;
				bool single;
				if (!startTree(k, maxFraction, body, &single))
				{
					phase = 3 + 2 * k;
					started = false;
					if (single)
						return true;
				}
				continue;
			}
			if (phase & 1)
			{
				if (stepPacked(*trees[k], maxFraction, body))
					return true;
				if (overflow)
				{
					phase += 1;
					node = root;
					came = 0;
					pendingUp = false;
					continue;
				}
			}
			else if (stepStackless(trees[k]->tree, maxFraction, body))
				return true;
			phase = 3 + 2 * k;
			started = false;
		}
	}
};

///	walkSegment on the packed tree (through SegmentWalker): the same leaves in the same order, subtrees without a body
///	in `mask`'s groups skipped.
template <class OnLeaf>
B4_BVHQ_HD bool walkSegment(const PackedTree& p, const Segment& s, float* maxFraction, OnLeaf& onLeaf,
							unsigned mask = 0xFFFFFFFFu)
{
	SegmentWalker w;
	ListView none;
	none.aabbs = nullptr;
	none.count = 0;
	w.begin(none, &p, nullptr, s, mask);
	int body;
	while (w.next(*maxFraction, &body))
		if (!onLeaf(body, maxFraction))
			return false;
	return true;
}

///	The segment against a few boxes, in order.
template <class OnLeaf>
B4_BVHQ_HD bool walkSegment(const ListView& l, const Segment& s, float* maxFraction, OnLeaf& onLeaf)
{
	for (int i = 0; i < l.count; ++i)
	{
		float entry;
		if (enters(s, l.aabbs[i], *maxFraction, &entry) && !onLeaf(l.aabbs[i].m_minIndices[3], maxFraction))
			return false;
	}
	return true;
}

///	Every leaf whose box overlaps `box`; onLeaf(body) returns false to stop. Returns false if it was stopped.
template <class OnLeaf>
B4_BVHQ_HD bool walkOverlap(const TreeView& t, const b4_SapAabbCUDA& box, OnLeaf& onLeaf)
{
	if (t.numLeaves <= 0)
		return true;
	const int root = *t.root;
	if (root == -1 || !overlaps(box, nodeAabb(t, root)))
		return true;
	int stack[B4_BVHQ_STACK];
	int depth = 0;
	bool overflow = false;
	int node = root;
	for (;;)
	{
		bool next = false;
		if (isLeaf(node))
		{
			if (!onLeaf(leafBody(t, node)))
				return false;
		}
		else
		{
			const b4_cuInt2 c = t.children[internalIndex(node)];
			const bool inL = overlaps(box, nodeAabb(t, c.x));
			const bool inR = overlaps(box, nodeAabb(t, c.y));
			if (inL || inR)
			{
				node = inL ? c.x : c.y;
				next = true;
				if (inL && inR)
				{
					if (depth < B4_BVHQ_STACK)
						stack[depth++] = c.y;
					else
						overflow = true;
				}
			}
		}
		if (!next)
		{
			if (depth == 0)
				break;
			node = stack[--depth];
		}
	}
	if (!overflow)
		return true;
	//	(the leaves already reported are reported again: onLeaf must tolerate that, or stop the walk)
	auto accept = [&](const b4_SapAabbCUDA& b) { return overlaps(box, b); };
	return walkStackless(t, root, accept, onLeaf);
}

template <class OnLeaf>
B4_BVHQ_HD bool walkOverlap(const ListView& l, const b4_SapAabbCUDA& box, OnLeaf& onLeaf)
{
	for (int i = 0; i < l.count; ++i)
		if (overlaps(box, l.aabbs[i]) && !onLeaf(l.aabbs[i].m_minIndices[3]))
			return false;
	return true;
}
}  // namespace b4_bvhq

#endif  //	B4_BVH_QUERY_CUDA_H
