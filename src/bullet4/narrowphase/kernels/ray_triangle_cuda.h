// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
Rays against triangles under a quantized BVH (Bullet's layout, as the concave meshes and b4_MeshQueryCUDA use it): a
watertight ray-triangle test (Woop, Benthin and Wald, "Watertight Ray/Triangle Intersection", JCGT 2013 - a ray
through an edge or vertex shared by triangles hits each of them, never passes between them), and the walk of a BVH's
nodes along a ray. Device code for the mesh queries (b4_MeshQueryCUDA.cu) and the world's ray casts against concave
meshes (Raycast/kernels/b4_RayCastKernelsCUDA.cu).
*/
#ifndef B4_RAY_TRIANGLE_CUDA_H
#define B4_RAY_TRIANGLE_CUDA_H

#include "bullet4/narrowphase/gjk/gjk_common.h"

namespace b4_cuda
{
namespace raytri
{
using b4_gjk::Vec3;
using b4_gjk::makeVec3;

__device__ __forceinline__ float component(Vec3 v, int i) { return i == 0 ? v.x : (i == 1 ? v.y : v.z); }

//	A ray prepared for the test: the axis it runs most along is z, and the shear that makes it the z axis.
struct Ray
{
	Vec3 origin;
	int kx, ky, kz;
	float sx, sy, sz;
};

//	(direction: any length, not zero; distances come out in units of its length)
__device__ __forceinline__ Ray prepareRay(Vec3 origin, Vec3 direction)
{
	Ray r;
	r.origin = origin;
	const Vec3 a = makeVec3(fabsf(direction.x), fabsf(direction.y), fabsf(direction.z));
	r.kz = a.x > a.y ? (a.x > a.z ? 0 : 2) : (a.y > a.z ? 1 : 2);
	r.kx = r.kz == 2 ? 0 : r.kz + 1;
	r.ky = r.kx == 2 ? 0 : r.kx + 1;
	if (component(direction, r.kz) < 0.f)
	{
		const int k = r.kx;
		r.kx = r.ky;
		r.ky = k;
	}
	const float dz = component(direction, r.kz);
	r.sx = component(direction, r.kx) / dz;
	r.sy = component(direction, r.ky) / dz;
	r.sz = 1.f / dz;
	return r;
}

//	The distance along the ray to the triangle, or a negative number for a miss.
__device__ __forceinline__ float rayTriangle(const Ray& r, Vec3 p0, Vec3 p1, Vec3 p2)
{
	const Vec3 a = p0 - r.origin, b = p1 - r.origin, c = p2 - r.origin;
	const float az = component(a, r.kz), bz = component(b, r.kz), cz = component(c, r.kz);
	const float ax = component(a, r.kx) - r.sx * az, ay = component(a, r.ky) - r.sy * az;
	const float bx = component(b, r.kx) - r.sx * bz, by = component(b, r.ky) - r.sy * bz;
	const float cx = component(c, r.kx) - r.sx * cz, cy = component(c, r.ky) - r.sy * cz;
	//	The edge functions, each product and the difference rounded on its own, so that an edge's function in a
	//	neighbouring triangle (the same corners the other way round) is exactly its negative: with a fused
	//	multiply-add (nvcc's default contraction) the two round differently, and a ray through the edge can miss both
	//	triangles. A zero is decided in double, as the paper does. (On the CPU, in double: compilers contract too.)
#ifdef __CUDA_ARCH__
	float u = __fadd_rn(__fmul_rn(cx, by), -__fmul_rn(cy, bx));
	float v = __fadd_rn(__fmul_rn(ax, cy), -__fmul_rn(ay, cx));
	float w = __fadd_rn(__fmul_rn(bx, ay), -__fmul_rn(by, ax));
	if (u == 0.f || v == 0.f || w == 0.f)
#else
	float u, v, w;
#endif
	{
		u = (float)((double)cx * (double)by - (double)cy * (double)bx);
		v = (float)((double)ax * (double)cy - (double)ay * (double)cx);
		w = (float)((double)bx * (double)ay - (double)by * (double)ax);
	}
	if ((u < 0.f || v < 0.f || w < 0.f) && (u > 0.f || v > 0.f || w > 0.f)) return -1.f;
	const float det = u + v + w;
	if (det == 0.f) return -1.f;
	return (u * r.sz * az + v * r.sz * bz + w * r.sz * cz) / det;
}

//	Calls onLeaf(primitive, &reach) for the leaves of the BVH (Bullet's quantized layout: a node's left child follows
//	it, an internal node's escape index is minus the size of its subtree; quantized by aabbMin and quantization) whose
//	boxes the ray from origin along direction crosses within [0, reach], nearer subtrees first; onLeaf may lower reach,
//	which prunes what lies beyond. Node is a struct with the quantized node's members.
template <class Node>
__device__ __forceinline__ bool rayEnters(const Node& node, Vec3 qo, Vec3 inv, float reach, float* tNear)
{
	//	slabs (fminf / fmaxf drop the NaN of an axis the ray runs along, on a slab's plane)
	const float tx0 = ((float)node.m_quantizedAabbMin[0] - qo.x) * inv.x;
	const float tx1 = ((float)node.m_quantizedAabbMax[0] - qo.x) * inv.x;
	const float ty0 = ((float)node.m_quantizedAabbMin[1] - qo.y) * inv.y;
	const float ty1 = ((float)node.m_quantizedAabbMax[1] - qo.y) * inv.y;
	const float tz0 = ((float)node.m_quantizedAabbMin[2] - qo.z) * inv.z;
	const float tz1 = ((float)node.m_quantizedAabbMax[2] - qo.z) * inv.z;
	*tNear = fmaxf(fmaxf(fminf(tx0, tx1), fminf(ty0, ty1)), fmaxf(fminf(tz0, tz1), 0.f));
	const float tFar = fminf(fminf(fmaxf(tx0, tx1), fmaxf(ty0, ty1)), fminf(fmaxf(tz0, tz1), reach));
	//	(a little slack: the quantized boxes are conservative, the slab arithmetic is not)
	return *tNear <= tFar * (1.f + 1e-6f) + 1e-6f;
}

//	(Bullet's builder puts at most two thirds of a node's leaves on one side: 2^21 leaves are at most 36 deep.)
#define B4_RAY_WALK_STACK 40

template <class Node, class OnLeaf>
__device__ __forceinline__ void rayWalk(const Node* nodes, Vec3 aabbMin, Vec3 quantization, Vec3 origin,
										Vec3 direction, float reach, OnLeaf onLeaf)
{
	//	the ray in the BVH's quantized coordinates (the same distances), for the slab tests
	const Vec3 qo = makeVec3((origin.x - aabbMin.x) * quantization.x, (origin.y - aabbMin.y) * quantization.y,
							 (origin.z - aabbMin.z) * quantization.z);
	const Vec3 inv = makeVec3(1.f / (direction.x * quantization.x), 1.f / (direction.y * quantization.y),
							  1.f / (direction.z * quantization.z));
	int stackNode[B4_RAY_WALK_STACK];
	float stackNear[B4_RAY_WALK_STACK];
	int depth = 0;
	float tNear;
	if (!rayEnters(nodes[0], qo, inv, reach, &tNear)) return;
	int node = 0;
	for (;;)
	{
		const Node n = nodes[node];
		int next = -1;
		if (n.m_escapeIndexOrTriangleIndex >= 0)
			onLeaf(n.m_escapeIndexOrTriangleIndex & ((1 << 21) - 1), &reach);
		else
		{
			const int left = node + 1;
			const int leftIndex = nodes[left].m_escapeIndexOrTriangleIndex;
			const int right = leftIndex >= 0 ? left + 1 : left - leftIndex;
			float tLeft, tRight;
			const bool inLeft = rayEnters(nodes[left], qo, inv, reach, &tLeft);
			const bool inRight = rayEnters(nodes[right], qo, inv, reach, &tRight);
			if (inLeft && inRight)
			{
				//	the nearer first, the other for later (the stack holds one per level: it cannot fill)
				const bool leftFirst = tLeft <= tRight;
				next = leftFirst ? left : right;
				if (depth < B4_RAY_WALK_STACK)
				{
					stackNode[depth] = leftFirst ? right : left;
					stackNear[depth++] = leftFirst ? tRight : tLeft;
				}
			}
			else if (inLeft)
				next = left;
			else if (inRight)
				next = right;
		}
		if (next >= 0)
		{
			node = next;
			continue;
		}
		//	the nearest postponed subtree that is still within reach
		for (;;)
		{
			if (depth == 0) return;
			--depth;
			if (stackNear[depth] <= reach * (1.f + 1e-6f) + 1e-6f)
			{
				node = stackNode[depth];
				break;
			}
		}
	}
}
}  // namespace raytri
}  // namespace b4_cuda

#endif  //B4_RAY_TRIANGLE_CUDA_H
