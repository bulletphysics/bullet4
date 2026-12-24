// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
The kernels of b4_DatHullsKernelsCUDA.h, with DAT's vector and quaternion arithmetic (b4_DatMathCUDA.cuh). Built
without contractions, as the other DAT kernels (src/Metamorphysics/CMakeLists.txt), so CUDA and the CPU engine
compute the same bits; every result is a min over the threads' values, the same whatever order they come in.
*/
#include "dat_hulls_kernels_cuda.h"
#include "dat_math_cuda.cuh"

#include "bullet4/common/status.h"
#include "bullet4/shared/launch.h"

#include <climits>

namespace b4_cuda
{
namespace dat
{
namespace hulls
{
namespace
{
constexpr float kFar = 1.0e30f;

//	(an atomic min of a float of either sign: the smaller by <)
B4_CUDA_DEV void atomicMinFloat(float* a, float v)
{
	int* bits = reinterpret_cast<int*>(a);
	int old = *bits;
	for (;;)
	{
		const float current = __int_as_float(old);
		if (!(v < current))
			return;
		const int seen = atomicCAS(bits, old, __float_as_int(v));
		if (seen == old)
			return;
		old = seen;
	}
}

B4_CUDA_DEV V3 closestOnSegment(V3 p, V3 a, V3 b)
{
	const V3 ab = b - a;
	const float l = dot3(ab, ab);
	if (!(l > 0.f))
		return a;
	return a + ab * clampf(dot3(p - a, ab) / l, 0.f, 1.f);
}

B4_CUDA_DEV float distanceSq(V3 a, V3 b)
{
	const V3 d = a - b;
	return dot3(d, d);
}

//	The point of triangle abc closest to p, by its Voronoi regions (Ericson, Real-Time Collision Detection 5.1.5);
//	of a degenerate (zero-area) triangle, the closest of its edges'.
B4_CUDA_DEV V3 closestOnTriangle(V3 p, V3 a, V3 b, V3 c)
{
	const V3 ab = b - a, ac = c - a, ap = p - a;
	const float d1 = dot3(ab, ap), d2 = dot3(ac, ap);
	if (d1 <= 0.f && d2 <= 0.f)
		return a;
	const V3 bp = p - b;
	const float d3 = dot3(ab, bp), d4 = dot3(ac, bp);
	if (d3 >= 0.f && d4 <= d3)
		return b;
	const float vc = d1 * d4 - d3 * d2;
	if (vc <= 0.f && d1 >= 0.f && d3 <= 0.f)
		return a + ab * (d1 / (d1 - d3));
	const V3 cp = p - c;
	const float d5 = dot3(ab, cp), d6 = dot3(ac, cp);
	if (d6 >= 0.f && d5 <= d6)
		return c;
	const float vb = d5 * d2 - d1 * d6;
	if (vb <= 0.f && d2 >= 0.f && d6 <= 0.f)
		return a + ac * (d2 / (d2 - d6));
	const float va = d3 * d6 - d5 * d4;
	if (va <= 0.f && d4 - d3 >= 0.f && d5 - d6 >= 0.f)
		return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
	const float sum = va + vb + vc;
	if (!(sum > 0.f))
	{
		V3 q = closestOnSegment(p, a, b);
		const V3 q1 = closestOnSegment(p, b, c), q2 = closestOnSegment(p, c, a);
		if (distanceSq(q1, p) < distanceSq(q, p))
			q = q1;
		if (distanceSq(q2, p) < distanceSq(q, p))
			q = q2;
		return q;
	}
	const float denom = 1.f / sum;
	return a + ab * (vb * denom) + ac * (vc * denom);
}

//	The distance from p to a box (0 inside): a lower bound of the distance to what the box holds.
B4_CUDA_DEV float boxDistance(V3 p, V3 lo, V3 hi)
{
	const float dx = mx(mx(lo.x - p.x, p.x - hi.x), 0.f);
	const float dy = mx(mx(lo.y - p.y, p.y - hi.y), 0.f);
	const float dz = mx(mx(lo.z - p.z, p.z - hi.z), 0.f);
	return sqrtf(dx * dx + dy * dy + dz * dz);
}

//	The distance from p to hull h's surface (its nearest triangle).
B4_CUDA_DEV float hullDistance(const Union& u, int h, V3 p)
{
	float best = 3.0e38f;
	for (int t = u.triangleRange[2 * h]; t < u.triangleRange[2 * h + 1]; t++)
	{
		const int* tri = u.triangles + 3 * t;
		const V3 q = closestOnTriangle(p, v3(u.vertices[tri[0]]), v3(u.vertices[tri[1]]), v3(u.vertices[tri[2]]));
		best = mn(best, distanceSq(q, p));
	}
	return sqrtf(best);
}

//	The exact signed distance at p (at most maxDist): inside, the largest face-plane distance of a hull holding p,
//	the smallest over those hulls; outside, the distance to the nearest hull. The hulls are looked at in the order
//	of their boxes' distances, until a box is no nearer than the nearest hull found: the same minimum as over every
//	hull, in a few of them.
B4_CUDA_DEV float exactPhiAt(const Union& u, V3 p, float maxDist)
{
	float inside = kFar;
	for (int h = 0; h < u.numHulls; h++)
	{
		const V3 lo = v3(u.lo[h]), hi = v3(u.hi[h]);
		if (p.x < lo.x || p.y < lo.y || p.z < lo.z || p.x > hi.x || p.y > hi.y || p.z > hi.z)
			continue;
		float m = -kFar;
		for (int k = u.planeRange[2 * h]; k < u.planeRange[2 * h + 1]; k++)
		{
			const b4_cuFloat4 pl = u.planes[k];
			m = mx(m, dot3(V3{pl.x, pl.y, pl.z}, p) - pl.w);
		}
		if (m <= 0.f)
			inside = mn(inside, m);
	}
	if (inside <= 0.f)
		return inside;
	float best = maxDist;
	float lastBound = -1.f;
	int last = -1;
	for (int pass = 0; pass < u.numHulls; pass++)
	{
		//	the next hull by its box's distance (ties: the lower index first)
		int pick = -1;
		float bound = 0.f;
		for (int h = 0; h < u.numHulls; h++)
		{
			const float b = boxDistance(p, v3(u.lo[h]), v3(u.hi[h]));
			if (b < lastBound || (b == lastBound && h <= last))
				continue;
			if (pick < 0 || b < bound)
			{
				pick = h;
				bound = b;
			}
		}
		if (pick < 0 || !(bound < best))
			break;
		best = mn(best, hullDistance(u, pick, p));
		lastBound = bound;
		last = pick;
	}
	return best;
}

__global__ void datHullsExactPhi(int n, Union u, const b4_cuFloat4* points, float maxDist, float* out)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n)
		return;
	out[i] = exactPhiAt(u, v3(points[i]), maxDist);
}

__global__ void datHullsCellOvershoot(int numCells, Union u, Grid g, const int* cells, int sub, float maxDist,
									  float floor, float* out)
{
	const int t = blockIdx.x * blockDim.x + threadIdx.x;
	if (t >= numCells)
		return;
	const int c0 = cells[3 * t], c1 = cells[3 * t + 1], c2 = cells[3 * t + 2];
	auto at = [&](int i, int j, int k) { return g.values[((size_t)i * g.ny + j) * g.nz + k]; };
	const float v000 = at(c0, c1, c2), v100 = at(c0 + 1, c1, c2), v010 = at(c0, c1 + 1, c2),
				v110 = at(c0 + 1, c1 + 1, c2), v001 = at(c0, c1, c2 + 1), v101 = at(c0 + 1, c1, c2 + 1),
				v011 = at(c0, c1 + 1, c2 + 1), v111 = at(c0 + 1, c1 + 1, c2 + 1);
	const V3 origin = {g.origin[0], g.origin[1], g.origin[2]};
	float worst = 0.f;
	for (int i = 0; i <= sub; i++)
	{
		const float fx = float(i) / float(sub);
		for (int j = 0; j <= sub; j++)
		{
			const float fy = float(j) / float(sub);
			for (int k = 0; k <= sub; k++)
			{
				const float fz = float(k) / float(sub);
				const float v00 = v000 * (1.f - fx) + v100 * fx;
				const float v10 = v010 * (1.f - fx) + v110 * fx;
				const float v01 = v001 * (1.f - fx) + v101 * fx;
				const float v11 = v011 * (1.f - fx) + v111 * fx;
				const float interp = (v00 * (1.f - fy) + v10 * fy) * (1.f - fz) + (v01 * (1.f - fy) + v11 * fy) * fz;
				const V3 p = origin + g.voxel * V3{float(c0) + fx, float(c1) + fy, float(c2) + fz};
				const float e = exactPhiAt(u, p, maxDist);
				if (e > floor)
					worst = mx(worst, interp - e);
			}
		}
	}
	out[t] = worst;
}

//	A hull's extent along axis (its vertices posed at p, q).
B4_CUDA_DEV void project(const Ruler& r, int h, V3 p, Q q, V3 axis, float* lo, float* hi)
{
	*lo = kFar;
	*hi = -kFar;
	for (int k = r.vertexRange[2 * h]; k < r.vertexRange[2 * h + 1]; k++)
	{
		const float d = dot3(axis, p + qrotate(q, v3(r.vertices[k])));
		*lo = mn(*lo, d);
		*hi = mx(*hi, d);
	}
}

//	How far two posed hulls overlap along axis (<= 0: apart along it).
B4_CUDA_DEV float axisOverlap(const Ruler& r, int ha, V3 pa, Q qa, int hb, V3 pb, Q qb, V3 axis)
{
	float la, ua, lb, ub;
	project(r, ha, pa, qa, axis, &la, &ua);
	project(r, hb, pb, qb, axis, &lb, &ub);
	return mn(ua - lb, ub - la);
}

__global__ void datHullsNearBodies(Ruler r, const b4_cuRigidBodyData* bodies, int* flags)
{
	const int c = blockIdx.x * blockDim.x + threadIdx.x;
	if (c >= r.numCand)
		return;
	const int a = r.cand[2 * c], b = r.cand[2 * c + 1];
	const V3 pa = v3(bodies[a].m_pos), pb = v3(bodies[b].m_pos);
	int near = 0;
	if (b < r.firstPlate)
	{
		const V3 q = qrotateInv(q4(bodies[b].m_quat), pa - pb);
		const V3 o = {mx(fabsf(q.x) - r.half[0], 0.f), mx(fabsf(q.y) - r.half[1], 0.f),
					  mx(fabsf(q.z) - r.half[2], 0.f)};
		near = len3(o) < r.plateRadius ? 1 : 0;
	}
	else
		near = len3(pa - pb) < 2.f * r.plateRadius ? 1 : 0;
	flags[c] = near;
}

__global__ void datHullsSatPairs(long long total, Ruler r, const int* near, const b4_cuRigidBodyData* bodies,
								 float* out)
{
	const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
	if (t >= total)
		return;
	const long long n = r.plateHulls, per = n * n;
	const int c = near[t / per];
	const int ha = int((t / n) % n);
	const int j = int(t % n);
	const int a = r.cand[2 * c], b = r.cand[2 * c + 1];
	int hb = j;
	if (b < r.firstPlate)
	{
		if (j != 0)
			return;
		hb = r.tableHull;
	}
	const V3 pa = v3(bodies[a].m_pos), pb = v3(bodies[b].m_pos);
	const Q qa = q4(bodies[a].m_quat), qb = q4(bodies[b].m_quat);
	const V3 ca = pa + qrotate(qa, v3(r.centre[ha]));
	const V3 cb = pb + qrotate(qb, v3(r.centre[hb]));
	if (len3(ca - cb) > r.radius[ha] + r.radius[hb])
		return;
	float depth = kFar;
	for (int k = r.normalRange[2 * ha]; k < r.normalRange[2 * ha + 1]; k++)
	{
		depth = mn(depth, axisOverlap(r, ha, pa, qa, hb, pb, qb, qrotate(qa, v3(r.normals[k]))));
		if (depth <= 0.f)
			return;
	}
	for (int k = r.normalRange[2 * hb]; k < r.normalRange[2 * hb + 1]; k++)
	{
		depth = mn(depth, axisOverlap(r, ha, pa, qa, hb, pb, qb, qrotate(qb, v3(r.normals[k]))));
		if (depth <= 0.f)
			return;
	}
	for (int k = r.edgeRange[2 * ha]; k < r.edgeRange[2 * ha + 1]; k++)
	{
		const V3 da = qrotate(qa, v3(r.edges[k]));
		for (int l = r.edgeRange[2 * hb]; l < r.edgeRange[2 * hb + 1]; l++)
		{
			const V3 x = cross3(da, qrotate(qb, v3(r.edges[l])));
			const float lx = len3(x);
			if (lx > 1.0e-5f)
			{
				depth = mn(depth, axisOverlap(r, ha, pa, qa, hb, pb, qb, x / lx));
				if (depth <= 0.f)
					return;
			}
		}
	}
	atomicMinFloat(out + c, -depth);
}

constexpr int kBlock = 128;
int blocks(long long n)
{
	const long long b = (n + kBlock - 1) / kBlock;
	if (b > INT_MAX)
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "b4_DatHulls: too many threads for one launch");
		return 0;
	}
	return int(b);
}
}  // namespace

void exactPhi(const Union& u, const b4_cuFloat4* points, int n, float maxDist, float* out, cudaStream_t stream)
{
	const int b = blocks(n);
	if (n > 0 && b > 0)
		B4_LAUNCH(datHullsExactPhi, b, kBlock, 0, stream)(n, u, points, maxDist, out);
}

void cellOvershoot(const Union& u, const Grid& g, const int* cells, int numCells, int sub, float maxDist, float floor,
				   float* out, cudaStream_t stream)
{
	const int b = blocks(numCells);
	if (numCells > 0 && b > 0)
		B4_LAUNCH(datHullsCellOvershoot, b, kBlock, 0, stream)(numCells, u, g, cells, sub, maxDist, floor, out);
}

void nearBodies(const Ruler& r, const b4_cuRigidBodyData* bodies, int* flags, cudaStream_t stream)
{
	const int b = blocks(r.numCand);
	if (r.numCand > 0 && b > 0)
		B4_LAUNCH(datHullsNearBodies, b, kBlock, 0, stream)(r, bodies, flags);
}

void satPairs(const Ruler& r, const int* near, int numNear, const b4_cuRigidBodyData* bodies, float* out,
			  cudaStream_t stream)
{
	const long long total = (long long)numNear * r.plateHulls * r.plateHulls;
	const int b = blocks(total);
	if (total > 0 && b > 0)
		B4_LAUNCH(datHullsSatPairs, b, kBlock, 0, stream)(total, r, near, bodies, out);
}
}  // namespace hulls
}  // namespace dat
}  // namespace b4_cuda
