// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
A yes/no question for GJK: are two convex point clouds within a distance of each other (overlapping, for 0)? MMP's GJK
(bullet::gjk in gjk_epa_bullet.h), its simplex solver and its termination as they are, with one addition: it stops as
soon as a support plane shows the two farther apart than the limit. GJK's support point w of A - B along -u (u the
unit direction of the simplex's nearest point) has every point x of A - B at u . x >= u . w, so the distance is at
least u . w; past the limit there is nothing left to find. A pair clearly apart (most of a collision query's
candidates) ends after a support point or two instead of when the distance has converged, and a pair that is within the
limit gets GJK's answer: overlap when GJK finds it (a tetrahedron around the origin, or the simplex within rounding of
it), and otherwise GJK's distance.

Written for a GPU thread, where the mesh queries (kernels/mesh_query_cuda.cu) run it hundreds of millions of times:
the distance is the simplex's distance to the origin (GJK's own |v|, u . w of a simplex point), so the simplex keeps no
witness points and no backup (a step that would be undone ends the query with the distance before it); the simplex is
indexed with constants only, so it stays in registers; and B's support comes from a template argument, a triangle's
held in registers. As GJK, it is float operations without fused multiply-adds (mesh_query_cuda.cu is compiled with
--fmad=false): with them, a segment through the origin can leave a search direction of rounding alone. A's support can climb the hull's vertex graph
(HullGraphA) instead of scanning every point: a few dozen dot products instead of hundreds for a hull of a few hundred
vertices, which is most of a query's time. Checked against bullet::gjk in test/gjk/test_gjk_within.cpp.
*/
#ifndef B4_GJK_WITHIN_H
#define B4_GJK_WITHIN_H

#include "gjk_epa_bullet.h"

namespace b4_gjk
{
//	The answer of within().
struct WithinResult
{
	bool within;	 //	the distance is at most the limit (or GJK ran out of iterations: conservatively, yes)
	float distance;	 //	0 for an overlap; GJK's distance when within; otherwise a lower bound on it
	int iterations;	 //	support points evaluated
};

//	The index of the point furthest along d (the first on ties), as supportIndex.
B4_GJK_HD int furthestPoint(const float4* points, int count, Vec3 d)
{
	int best = 0;
	float bestDot = points[0].x * d.x + points[0].y * d.y + points[0].z * d.z;
	for (int i = 1; i < count; i++)
	{
		const float s = points[i].x * d.x + points[i].y * d.y + points[i].z * d.z;
		if (s > bestDot)
		{
			bestDot = s;
			best = i;
		}
	}
	return best;
}

//	A's support for within(): its points, every one tried.
struct CloudA
{
	const float4* points;
	int count;
	B4_GJK_HD int support(Vec3 d) const { return furthestPoint(points, count, d); }
	B4_GJK_HD Vec3 point(int i) const { return makeVec3(points[i].x, points[i].y, points[i].z); }
};

//	A's support for within() by hill climbing, where A's points are its hull's vertices and graph[] its vertex graph
//	(null: every point tried, as CloudA): graph[0 .. 5] the vertices furthest along +x, -x, +y, -y, +z, -z; vertex v's
//	neighbours graph[graph[6 + v] .. graph[6 + v + 1]). From the start that the direction's largest component picks,
//	to the neighbour that is furthest along the direction, while one is further than where it is: on a convex polytope
//	a vertex none of whose neighbours is further is a furthest one (a linear function has no other local maxima on
//	it), so this is the support, up to ties, where it may name another of the tied vertices than a scan.
struct HullGraphA
{
	const float4* points;
	int count;
	const int* graph;
	B4_GJK_HD int support(Vec3 d) const
	{
		if (!graph) return furthestPoint(points, count, d);
		const float ax = fabsf(d.x), ay = fabsf(d.y), az = fabsf(d.z);
		int v = ax >= ay && ax >= az ? (d.x >= 0.f ? graph[0] : graph[1])
									 : (ay >= az ? (d.y >= 0.f ? graph[2] : graph[3]) : (d.z >= 0.f ? graph[4] : graph[5]));
		float best = dot(point(v), d);
		for (;;)
		{
			int next = -1;
			const int end = graph[6 + v + 1];
			for (int k = graph[6 + v]; k < end; k++)
			{
				const int n = graph[k];
				const float s = dot(point(n), d);
				if (s > best)
				{
					best = s;
					next = n;
				}
			}
			if (next < 0) return v;
			v = next;
		}
	}
	B4_GJK_HD Vec3 point(int i) const { return makeVec3(points[i].x, points[i].y, points[i].z); }
};

//	B's support for within(): a point cloud placed in A's frame by a rotation matrix and a translation (p -> m p + t).
struct CloudInA
{
	const float4* points;
	int count;
	Mat3 m;
	Vec3 t;
	B4_GJK_HD CloudInA(const float4* p, int n, const Mat3& rotation, Vec3 translation)
		: points(p), count(n), m(rotation), t(translation)
	{
	}
	B4_GJK_HD int support(Vec3 d) const { return furthestPoint(points, count, mulTranspose(m, d)); }
	B4_GJK_HD Vec3 point(int i) const { return mul(m, makeVec3(points[i].x, points[i].y, points[i].z)) + t; }
};

//	B's support for within(): a triangle already in A's frame (the first corner unless another lies strictly further
//	along the direction).
struct TriangleInA
{
	Vec3 p0, p1, p2;
	B4_GJK_HD int support(Vec3 d) const
	{
		const float s1 = dot(d, p1 - p0), s2 = dot(d, p2 - p0);
		int best = 0;
		float bestDot = 0.f;
		if (s1 > bestDot) best = 1, bestDot = s1;
		if (s2 > bestDot) best = 2;
		return best;
	}
	B4_GJK_HD Vec3 point(int i) const { return i == 0 ? p0 : (i == 1 ? p1 : p2); }
};

//	A simplex vertex of within(): the support point w = a - b of A - B and its vertex indices (no witness points).
struct WithinVertex
{
	Vec3 w;
	int indexA, indexB;
};

//	Whether A (in its own frame; see CloudA, HullGraphA) and B (see CloudInA, TriangleInA) are at most `limit` (>= 0)
//	apart. bullet::gjk<Float32>'s loop, step for step, with the support plane's early exit and its first vertex free.
template <class A, class B>
B4_GJK_HD WithinResult within(const A& a, const B& b, float limit)
{
	typedef bullet::Tolerances<float> Tol;
	WithinResult result;
	result.within = true;
	result.distance = 0.f;
	result.iterations = 0;

	//	(indexed with constants only, in loops of constant bounds, so that the simplex stays in registers)
	WithinVertex s[4];
	float bc[4] = {1.f, 0.f, 0.f, 0.f};
	for (int i = 0; i < 4; i++) s[i].w = zero3(), s[i].indexA = s[i].indexB = -1;
	//	The simplex starts with A's and B's first points, a point of A - B like any support point, so the first support
	//	search already makes a segment (bullet::gjk takes that point for its first direction only, and spends a search
	//	on its first vertex: 6 to 10% more searches in the mesh queries, which are most of their time).
	s[0].w = a.point(0) - b.point(0);
	s[0].indexA = s[0].indexB = 0;
	int count = 1;
	int lastA = 0, lastB = 0;  //	the last support point (it may have left the simplex)
	//	u: the unit direction of the simplex's point nearest the origin; distance: its length
	float distance = length(s[0].w);
	if (!(distance > 0.f)) return result;  //	the first points coincide: touching
	Vec3 u = s[0].w / distance;
	float resolution = 2.f * Tol::epsilon() * distance;	 //	what float resolves of distances between the simplex's points
	int stalls = 0;
	int iteration = 0;
	for (;; iteration++)
	{
		if (iteration == bullet::GJK_MAX_ITERATIONS)
		{
			result.iterations = iteration;
			return result;	//	out of iterations: counted as within
		}
		WithinVertex w;
		w.indexA = a.support(-u);
		w.indexB = b.support(u);
		w.w = a.point(w.indexA) - b.point(w.indexB);

		//	(the early exit) the support plane: A - B lies at least u . w from the origin
		const float reach = dot(u, w.w);
		if (reach > limit)
		{
			result.within = false;
			result.distance = reach;
			result.iterations = iteration + 1;
			return result;
		}

		//	the new point is already in the simplex (by its vertices: exact)
		bool inSimplex = w.indexA == lastA && w.indexB == lastB;
		for (int i = 0; i < 4; i++) inSimplex |= i < count && w.indexA == s[i].indexA && w.indexB == s[i].indexB;
		if (inSimplex) break;
		lastA = w.indexA;
		lastB = w.indexB;

		//	converged: the support point is no nearer the origin along u than the simplex, within GJK's relative error
		//	and what float resolves
		if (count > 0 && dot(u, s[0].w - w.w) <= fmaxf(distance * Tol::relError2(), resolution)) break;

		for (int i = 0; i < 4; i++)
			if (i == count) s[i] = w;
		count++;
		Vec3 v;
		if (bullet::solveSimplexOf<bullet::Float32>(s, count, bc, v) == bullet::INSIDE)
		{
			result.iterations = iteration + 1;
			return result;	//	overlap
		}
		Vec3 direction = count == 1	  ? s[0].w
						 : count == 2 ? cross(s[1].w - s[0].w, cross(s[0].w, s[1].w - s[0].w))
									  : cross(s[1].w - s[0].w, s[2].w - s[0].w);
		if (count == 3 && dot(direction, s[0].w) < 0.f) direction = -direction;
		const float directionLength = length(direction);
		float largest = 0.f;
		for (int i = 0; i < 4; i++)
			if (i < count) largest = fmaxf(largest, lengthSq(s[i].w));
		const Vec3 newU = directionLength > 0.f ? direction / directionLength : zero3();
		const float newDistance = dot(newU, s[0].w);
		if (!(newDistance > 8.f * Tol::epsilon() * sqrtf(largest)))
		{
			result.iterations = iteration + 1;
			return result;	//	touching, within rounding: overlap
		}
		resolution = 2.f * Tol::epsilon() * sqrtf(largest);
		if (newDistance > distance + 2.f * resolution) break;  //	(GJK undoes this step: the distance before it)
		stalls = distance - newDistance > resolution ? 0 : stalls + 1;
		distance = newDistance;
		u = newU;
		if (stalls == bullet::GJK_MAX_STALLS) break;
	}
	result.iterations = iteration + 1;
	result.distance = distance;
	result.within = distance <= limit;
	return result;
}

//	within() for A as countA points in its own frame, and B as countB points placed in A's frame by m (the columns of a
//	rotation) and t.
B4_GJK_HD WithinResult within(const float4* pointsA, int countA, const float4* pointsB, int countB, const Mat3& m,
							   Vec3 t, float limit)
{
	CloudA a;
	a.points = pointsA;
	a.count = countA;
	return within(a, CloudInA(pointsB, countB, m, t), limit);
}
}  // namespace b4_gjk

#endif  //B4_GJK_WITHIN_H
