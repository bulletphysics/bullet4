// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
The compound midphase: which children of a compound can touch the other shape of
a broadphase pair, found before any of them goes to the narrowphase.

Every compound has a quantized BVH over its children, built by
b4_GpuNarrowPhaseCUDA::registerCompoundShape in the compound's own frame, and a
triangle mesh has one over its triangles, in the mesh's frame. Both are Bullet's
quantized layout in the one shared node array: a tree's root is its node 0, an
internal node's left child follows it, its escape index is the size of its
subtree, and a leaf holds the child's (or triangle's) index within its own shape.

Everything here works in the frame of one shape, A. The other side's boxes are
carried into it by the relative transform, computed once per pair, so A's boxes
are used as stored and only B's are inflated by the rotation - rather than both
being carried into world space, each through its own body's rotation.

The functions are templates over the node and BVH-info structs, because the BVH
traversal and SAT kernels each declare their own (identical) copies of them.
*/
#ifndef B4_CUDA_COMPOUND_MIDPHASE_H
#define B4_CUDA_COMPOUND_MIDPHASE_H

#include "bullet4/shared/collidable.h"
#include "bullet4/shared/mat3x3.h"

//	Which midphase findCompoundPairsKernel and bvhTraversalKernel run; see
//	b4_CompoundMidphaseCUDA.
#define B4_COMPOUND_MIDPHASE_LEGACY 0  //	Bullet3's: every child against a convex or a triangle
#define B4_COMPOUND_MIDPHASE_FLAT 1    //	each child's box tested in turn, in the compound's frame
#define B4_COMPOUND_MIDPHASE_BVH 2     //	the compound's BVH walked, in one shape's frame

//	The tree-against-tree walk descends one side at a time, so its stack holds at
//	most depth(A) + depth(B) + 1 entries. Bullet's builder never puts more than
//	two thirds of a node's leaves on one side, so a tree of n leaves is at most
//	log_1.5(n) deep: 36 for the 2^21 leaves a node's 21-bit index can name, 72
//	for two of them.
#define B4_MIDPHASE_STACK_SIZE 80

//	B's frame in A's: a point p_B is R p_B + t in A.
struct b4_cuMidphaseTransform
{
	b4_cuMat3x3 m_rot;
	b4_cuMat3x3 m_absRot;
	b4_cuFloat4 m_trans;
};

B4_CUDA_DEV b4_cuMidphaseTransform b4_cuMidphaseRelative(b4_cuFloat4 posA, b4_cuQuat ornA, b4_cuFloat4 posB,
														  b4_cuQuat ornB)
{
	const b4_cuQuat invA = b4_cuQuatInverse(ornA);
	b4_cuMidphaseTransform x;
	x.m_rot = b4_cuQuatGetRotationMatrix(b4_cuQuatMul(invA, ornB));
	x.m_absRot = b4_cuAbsoluteMat3x3(x.m_rot);
	posB.w = 0.f;
	posA.w = 0.f;
	x.m_trans = b4_cuQuatRotate(invA, posB - posA);
	x.m_trans.w = 0.f;
	return x;
}

//	A box in B's frame, given by its corners, as the box that bounds it in A's
//	frame, given by its centre and half extents.
B4_CUDA_DEV void b4_cuMidphaseBoxIntoA(const b4_cuMidphaseTransform& x, const b4_cuFloat4& bMin,
										 const b4_cuFloat4& bMax, b4_cuFloat4* centre, b4_cuFloat4* half)
{
	const b4_cuFloat4 c = 0.5f * (bMin + bMax);
	const b4_cuFloat4 e = 0.5f * (bMax - bMin);
	*centre = b4_cuMtMul1(x.m_rot, c) + x.m_trans;
	*half = b4_cuMtMul1(x.m_absRot, e);
}

//	(Boxes up to margin apart overlap: as far as speculative contacts reach, b4_cuSpeculative.)
B4_CUDA_DEV bool b4_cuMidphaseOverlap(const b4_cuFloat4& centreA, const b4_cuFloat4& halfA,
										const b4_cuFloat4& centreB, const b4_cuFloat4& halfB, float margin)
{
	return fabsf(centreA.x - centreB.x) <= halfA.x + halfB.x + margin &&
		   fabsf(centreA.y - centreB.y) <= halfA.y + halfB.y + margin &&
		   fabsf(centreA.z - centreB.z) <= halfA.z + halfB.z + margin;
}

// --- the quantized nodes -----------------------------------------------------

template <class Node>
B4_CUDA_DEV bool b4_cuMidphaseIsLeaf(const Node& node)
{
	return node.m_escapeIndexOrTriangleIndex >= 0;
}

//	A leaf's index within its shape: the low 21 bits, below the part id.
template <class Node>
B4_CUDA_DEV int b4_cuMidphaseLeafIndex(const Node& node)
{
	return node.m_escapeIndexOrTriangleIndex & ((1 << 21) - 1);
}

//	The right child of internal node i: its left child is i + 1, and a left
//	subtree's escape index is its size.
template <class Node>
B4_CUDA_DEV int b4_cuMidphaseRightChild(const Node* nodes, int i)
{
	const int left = i + 1;
	return b4_cuMidphaseIsLeaf(nodes[left]) ? left + 1 : left - nodes[left].m_escapeIndexOrTriangleIndex;
}

//	How many nodes the subtree at node i has: its escape index, or 1 for a leaf.
template <class Node>
B4_CUDA_DEV int b4_cuMidphaseSubtreeSize(const Node* nodes, int i)
{
	return b4_cuMidphaseIsLeaf(nodes[i]) ? 1 : -nodes[i].m_escapeIndexOrTriangleIndex;
}

//	Splits a tree among 2^levels lanes: the root of lane's share, found by going
//	right or left on each of its bits, or -1 for a lane with none. A leaf reached
//	early belongs to the one lane whose remaining bits are all zero.
template <class Node>
B4_CUDA_DEV int b4_cuMidphaseLaneRoot(const Node* nodes, int lane, int levels)
{
	int node = 0;
	for (int level = levels - 1; level >= 0; level--)
	{
		if (b4_cuMidphaseIsLeaf(nodes[node]))
			return (lane & ((2 << level) - 1)) == 0 ? node : -1;
		node = ((lane >> level) & 1) ? b4_cuMidphaseRightChild(nodes, node) : node + 1;
	}
	return node;
}

template <class Node, class Info>
B4_CUDA_DEV void b4_cuMidphaseNodeBox(const Node& node, const Info& info, b4_cuFloat4* centre, b4_cuFloat4* half)
{
	const b4_cuFloat4 q = info.m_quantization;
	const b4_cuFloat4 lo = b4_cuMakeFloat4(node.m_quantizedAabbMin[0] / q.x, node.m_quantizedAabbMin[1] / q.y,
											 node.m_quantizedAabbMin[2] / q.z, 0.f);
	const b4_cuFloat4 hi = b4_cuMakeFloat4(node.m_quantizedAabbMax[0] / q.x, node.m_quantizedAabbMax[1] / q.y,
											 node.m_quantizedAabbMax[2] / q.z, 0.f);
	*centre = info.m_aabbMin + 0.5f * (lo + hi);
	centre->w = 0.f;
	*half = 0.5f * (hi - lo);
}

//	A box in the tree's frame, quantized outwards (Bullet's quantizeWithClamp), so
//	a query can compare it with the nodes' own integers.
template <class Info>
B4_CUDA_DEV void b4_cuMidphaseQuantize(const Info& info, b4_cuFloat4 point, bool isMax, unsigned short* out)
{
	b4_cuFloat4 v = (b4_cuMinFloat4(b4_cuMaxFloat4(point, info.m_aabbMin), info.m_aabbMax) - info.m_aabbMin) *
					 info.m_quantization;
	if (isMax)
	{
		out[0] = (unsigned short)(((unsigned short)(v.x + 1.f)) | 1);
		out[1] = (unsigned short)(((unsigned short)(v.y + 1.f)) | 1);
		out[2] = (unsigned short)(((unsigned short)(v.z + 1.f)) | 1);
	}
	else
	{
		out[0] = (unsigned short)(((unsigned short)v.x) & 0xfffe);
		out[1] = (unsigned short)(((unsigned short)v.y) & 0xfffe);
		out[2] = (unsigned short)(((unsigned short)v.z) & 0xfffe);
	}
}

template <class Node>
B4_CUDA_DEV bool b4_cuMidphaseQuantizedOverlap(const Node& node, const unsigned short* qMin, const unsigned short* qMax)
{
	return !(qMin[0] > node.m_quantizedAabbMax[0] || qMax[0] < node.m_quantizedAabbMin[0] ||
			 qMin[1] > node.m_quantizedAabbMax[1] || qMax[1] < node.m_quantizedAabbMin[1] ||
			 qMin[2] > node.m_quantizedAabbMax[2] || qMax[2] < node.m_quantizedAabbMin[2]);
}

// --- queries -----------------------------------------------------------------

//	Calls emit(leaf, node) for every leaf of the subtree at `root` whose box
//	overlaps the query box (centre, half extents, in the tree's frame); node is
//	the leaf's index in `nodes`. With `flat`, every leaf is tested in turn and the
//	hierarchy is ignored; otherwise the subtree is walked from its root, skipping
//	each node whose box misses.
template <class Node, class Info, class Emit>
B4_CUDA_DEV void b4_cuMidphaseQuery(const Node* nodes, const Info& info, int root, b4_cuFloat4 centre,
									  b4_cuFloat4 half, bool flat, Emit emit)
{
	const b4_cuFloat4 lo = centre - half, hi = centre + half;
	//	Quantizing clamps to the tree's bounds, so a box wholly outside them would
	//	land on their boundary and graze whatever is there.
	if (lo.x > info.m_aabbMax.x || hi.x < info.m_aabbMin.x || lo.y > info.m_aabbMax.y || hi.y < info.m_aabbMin.y ||
		lo.z > info.m_aabbMax.z || hi.z < info.m_aabbMin.z)
		return;
	unsigned short qMin[3], qMax[3];
	b4_cuMidphaseQuantize(info, lo, false, qMin);
	b4_cuMidphaseQuantize(info, hi, true, qMax);

	const int end = root + b4_cuMidphaseSubtreeSize(nodes, root);
	for (int i = root; i < end;)
	{
		const Node node = nodes[i];
		const bool leaf = b4_cuMidphaseIsLeaf(node);
		const bool overlap = (flat && !leaf) || b4_cuMidphaseQuantizedOverlap(node, qMin, qMax);
		if (overlap && leaf)
			emit(b4_cuMidphaseLeafIndex(node), i);
		i += (overlap || leaf) ? 1 : -node.m_escapeIndexOrTriangleIndex;
	}
}

//	Calls emit(leafA, leafB) for every pair of leaves, one under rootA and one
//	under rootB, whose boxes overlap, A's as stored and B's carried into A's frame
//	by x. Both subtrees are walked together; at each overlapping pair of nodes
//	the larger one is split, so the stack grows by one per level (see
//	B4_MIDPHASE_STACK_SIZE). With `flat`, every leaf of A is tested against every
//	leaf of B instead. Boxes up to margin apart count as overlapping.
template <class Node, class Info, class Emit>
B4_CUDA_DEV void b4_cuMidphaseTreeVsTree(const Node* nodesA, const Info& infoA, int rootA, const Node* nodesB,
										   const Info& infoB, int rootB, const b4_cuMidphaseTransform& x, bool flat,
										   float margin, Emit emit)
{
	if (flat)
	{
		const int endA = rootA + b4_cuMidphaseSubtreeSize(nodesA, rootA);
		const int endB = rootB + b4_cuMidphaseSubtreeSize(nodesB, rootB);
		for (int i = rootA; i < endA; i++)
		{
			if (!b4_cuMidphaseIsLeaf(nodesA[i]))
				continue;
			b4_cuFloat4 cA, hA;
			b4_cuMidphaseNodeBox(nodesA[i], infoA, &cA, &hA);
			for (int j = rootB; j < endB; j++)
			{
				if (!b4_cuMidphaseIsLeaf(nodesB[j]))
					continue;
				b4_cuFloat4 cB, hB, bMin, bMax;
				b4_cuMidphaseNodeBox(nodesB[j], infoB, &cB, &hB);
				bMin = cB - hB;
				bMax = cB + hB;
				b4_cuMidphaseBoxIntoA(x, bMin, bMax, &cB, &hB);
				if (b4_cuMidphaseOverlap(cA, hA, cB, hB, margin))
					emit(b4_cuMidphaseLeafIndex(nodesA[i]), b4_cuMidphaseLeafIndex(nodesB[j]));
			}
		}
		return;
	}

	b4_cuInt2 stack[B4_MIDPHASE_STACK_SIZE];
	int depth = 0;
	stack[depth++] = b4_cuMakeInt2(rootA, rootB);
	while (depth > 0)
	{
		const b4_cuInt2 top = stack[--depth];
		const Node a = nodesA[top.x];
		const Node b = nodesB[top.y];
		b4_cuFloat4 cA, hA, cB, hB;
		b4_cuMidphaseNodeBox(a, infoA, &cA, &hA);
		b4_cuMidphaseNodeBox(b, infoB, &cB, &hB);
		const b4_cuFloat4 bMin = cB - hB, bMax = cB + hB;
		b4_cuMidphaseBoxIntoA(x, bMin, bMax, &cB, &hB);
		if (!b4_cuMidphaseOverlap(cA, hA, cB, hB, margin))
			continue;

		const bool leafA = b4_cuMidphaseIsLeaf(a), leafB = b4_cuMidphaseIsLeaf(b);
		if (leafA && leafB)
		{
			emit(b4_cuMidphaseLeafIndex(a), b4_cuMidphaseLeafIndex(b));
			continue;
		}
		if (depth + 2 > B4_MIDPHASE_STACK_SIZE)
			continue;  //	cannot happen for trees Bullet builds; see B4_MIDPHASE_STACK_SIZE
		const bool splitA = !leafA && (leafB || hA.x + hA.y + hA.z >= hB.x + hB.y + hB.z);
		if (splitA)
		{
			stack[depth++] = b4_cuMakeInt2(b4_cuMidphaseRightChild(nodesA, top.x), top.y);
			stack[depth++] = b4_cuMakeInt2(top.x + 1, top.y);
		}
		else
		{
			stack[depth++] = b4_cuMakeInt2(top.x, b4_cuMidphaseRightChild(nodesB, top.y));
			stack[depth++] = b4_cuMakeInt2(top.x, top.y + 1);
		}
	}
}

#endif  //B4_CUDA_COMPOUND_MIDPHASE_H
