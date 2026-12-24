// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
Bullet 4 shape cast: the time of impact of a convex shape moving by a translation against a fixed convex shape, with no
world (the per-candidate routine of b4_SpatialQuery's casts, and of the GPU's batched casts later).

Follows Bullet 2's GJK ray cast, btSubsimplexConvexCast::calcTimeOfImpact (bullet3
src/BulletCollision/NarrowPhaseCollision/btSubSimplexConvexCast.cpp; Gino van den Bergen, "Ray casting against general
convex objects with application to continuous collision detection", 2004), on Bullet 2's Voronoi simplex solver
(btVoronoiSimplexSolver, as ported in narrowphase/gjk/gjk_epa_bullet.h: b4_gjk::bullet::solveSimplexOf). Written fresh;
optimizations informed by Box3D (b3ShapeCast) and Jolt (GJKClosestPoint::CastShape), and chosen by measurement against
both (bullet4_box3d_samples/tools/sq_bench).

What differs from Bullet 2's:
	- Each shape is a core plus a radius (a point for a sphere, a segment for a capsule, a box, a hull's vertices), so
	  a sphere is one support point. v.w is padded by (rA + rB)|v| (Bullet 2 put the margins in the supports).
	- The simplex keeps A's support points at the start pose and B's, and rebuilds its points w = (a + x) - b for the
	  current x = lambda * translation, so an advance leaves no points from an older lambda in it.
	- Termination when the distance is known (upper bound |v|, lower bound v.w/|v|) within the tolerance of touching,
	  on GJK convergence, on a repeated support point (btVoronoiSimplexSolver::inSimplex) and at an iteration cap.
	- Unrounded pairs (boxes, hulls) are cast in two phases: to a 1 mm skin, where v is a clean contact normal (at
	  touching cores it shrinks to rounding noise), then on to contact without it, so a near miss stays a miss.
	- When GJK stalls short of contact (on a large face, rounding tilts v and the support moves to a far corner, so
	  v.w/|v| is too loose to advance on), it steps by the converged distance |v| along v, as conservative advancement
	  does, and lets GJK check the new pose.
	- A cast that starts with the shapes touching or overlapping (within the tolerance) is reported as such
	  (initialOverlap, fraction 0, no reliable normal): callers that want a contact normal and depth there run a
	  distance / penetration query (b4_SpatialQuery falls back to its conservative-advancement GJK + EPA sweep).
	- Float, deterministic: a fixed operation order, no data-dependent parallelism.

__host__ __device__ (B4_GJK_HD), no STL, no heap, no recursion: the same code runs in CUDA kernels.
*/
#ifndef B4_QUERY_SHAPE_CAST_H
#define B4_QUERY_SHAPE_CAST_H

#include "bullet4/narrowphase/gjk/gjk_epa_bullet.h"

namespace b4_cast
{
using b4_gjk::Quat;
using b4_gjk::Vec3;

//	A convex core and a radius, placed by a pose. The core is a box (`box`, half extents) or a point cloud: up to 8
//	points inline (sphere 1, capsule 2, triangle 3, box corners 8) or `points` with a stride in floats (a hull's
//	vertices, xyz first), in the local frame. An identity orientation skips the rotations.
struct b4_CastProxy
{
	Vec3 local[8];
	const float* points = nullptr;
	int stride = 4;
	int count = 0;
	bool box = false;
	Vec3 halfExtents = {0.f, 0.f, 0.f};
	float radius = 0.f;
	Vec3 position = {0.f, 0.f, 0.f};
	Quat orientation = {0.f, 0.f, 0.f, 1.f};

	B4_GJK_HD Vec3 localPoint(int i) const
	{
		if (points)
			return b4_gjk::makeVec3(points[i * stride + 0], points[i * stride + 1], points[i * stride + 2]);
		return local[i];
	}

	//	The core's furthest point along `direction` (common frame). Ties go to the lowest index (a box: the + side).
	B4_GJK_HD Vec3 support(Vec3 direction) const
	{
		const bool rotated = !(orientation.x == 0.f && orientation.y == 0.f && orientation.z == 0.f);
		const Vec3 d = rotated ? b4_gjk::rotate(b4_gjk::conjugate(orientation), direction) : direction;
		Vec3 best;
		if (box)
		{
			best = b4_gjk::makeVec3(d.x >= 0.f ? halfExtents.x : -halfExtents.x, d.y >= 0.f ? halfExtents.y : -halfExtents.y,
									d.z >= 0.f ? halfExtents.z : -halfExtents.z);
		}
		else
		{
			best = localPoint(0);
			float bestDot = b4_gjk::dot(d, best);
			for (int i = 1; i < count; ++i)
			{
				const Vec3 p = localPoint(i);
				const float s = b4_gjk::dot(d, p);
				if (s > bestDot)
				{
					bestDot = s;
					best = p;
				}
			}
		}
		return (rotated ? b4_gjk::rotate(orientation, best) : best) + position;
	}
};

//	A shape given by a local support function, `Vec3 GetSupport(Vec3 direction) const` (its core: e.g. a support shape of
//	narrowphase/gjk/convex_support.h without its convex radius, which goes in the cast's radius), placed by a pose.
template <typename S>
struct b4_PosedSupport
{
	const S* shape;
	Vec3 position;
	Quat orientation;
	B4_GJK_HD Vec3 support(Vec3 direction) const
	{
		const Vec3 l = shape->GetSupport(b4_gjk::rotate(b4_gjk::conjugate(orientation), direction));
		return b4_gjk::rotate(orientation, l) + position;
	}
};

struct b4_CastResult
{
	bool hit = false;
	bool initialOverlap = false;  // the shapes touch or overlap at the start (fraction 0; normal and point not reliable)
	float fraction = 1.f;
	Vec3 point = {0.f, 0.f, 0.f};   // on B's surface at the time of impact
	Vec3 normal = {0.f, 1.f, 0.f};  // unit, from B toward A
	int iterations = 0;
};

namespace detail
{
struct CastVertex
{
	Vec3 w;  // (a + x) - b, for the current x
	Vec3 a;  // A's core support point at the start pose
	Vec3 b;  // B's core support point
};
}  // namespace detail

//	Casts A (core a, radius radiusA) by `translation` against fixed B, both in one frame (pick its origin near the
//	shapes for precision). Any A and B with `Vec3 support(Vec3 direction) const` returning their core's furthest point
//	work: b4_CastProxy, or b4_PosedSupport around a local support function (cylinders and other support shapes). Reports the first
//	fraction in [0, maxFraction] where the shapes come within `tolerance` of touching.
template <typename A, typename B>
B4_GJK_HD bool b4_shapeCast(const A& a, float radiusA, const B& b, float radiusB, Vec3 translation, float maxFraction,
							b4_CastResult& out, float tolerance = 1e-4f, int maxIterations = 64)
{
	typedef b4_gjk::bullet::Float32 P;
	out = b4_CastResult();
	const float radii = radiusA + radiusB;
	//	Unrounded pairs (boxes, hulls) get a skin: the cast stops with the cores `kSkin` apart, where the closest-point
	//	axis v is a clean contact normal (at touching cores it shrinks to rounding noise), then one linear step along
	//	that normal closes the gap.
	const float kSkin = 1e-3f;
	const float skin = radii < kSkin ? kSkin - radii : 0.f;
	float padded = radii + skin;
	const Vec3 r = translation;

	detail::CastVertex s[4];
	float bc[4] = {1.f, 0.f, 0.f, 0.f};
	int count = 0;
	float lambda = 0.f;
	Vec3 x = b4_gjk::zero3();  // A's offset at lambda

	//	(btSubsimplexConvexCast's first axis: A's support against the motion minus B's along it)
	Vec3 v = a.support(-r) - b.support(r);
	if (b4_gjk::lengthSq(v) < 1e-12f)
		v = b4_gjk::lengthSq(r) > 0.f ? -r : b4_gjk::makeVec3(1.f, 0.f, 0.f);
	Vec3 n = b4_gjk::zero3();      // the axis of the last advance
	Vec3 prevV = b4_gjk::zero3();  // the closest-point axis before the last one
	float vLenSq = b4_gjk::lengthSq(v);
	//	|v|^2 the simplex must beat to count as progress: none yet (the first v is not a simplex point), and none again
	//	after an advance moves the simplex
	float progressLenSq = 3.0e38f;

	//	Phase 0 casts with the skin (if any) and keeps its normal; phase 1 then closes the rest without it, so a near
	//	miss that never comes within the tolerance stays a miss.
	bool haveSkinNormal = false;
	Vec3 skinNormal = b4_gjk::zero3(), skinOnB = b4_gjk::zero3();
	int iter = 0;
	for (int phase = 0; phase < 2; ++phase)
	{
		for (; iter < maxIterations; ++iter)
		{
			out.iterations = iter + 1;
			const float vLen = sqrtf(vLenSq);
			const Vec3 pa = a.support(-v);
			const Vec3 pb = b.support(v);
			Vec3 w = (pa + x) - pb;
			const float vDotW = b4_gjk::dot(v, w);
			const float vw = vDotW - padded * vLen;
			bool advanced = false;
			if (vw > 0.f)
			{
				//	v separates the shapes (with their radii and skin) at lambda: advance to where that plane is reached
				const float vr = b4_gjk::dot(v, r);
				if (vr >= -1e-12f * vLen)
					return false;  // moving away from (or along) the separating plane: no hit
				const float oldLambda = lambda;
				lambda -= vw / vr;
				if (lambda > maxFraction)
					return false;
				if (lambda == oldLambda)
					break;  // cannot advance further: touching
				x = lambda * r;
				n = v;
				for (int i = 0; i < count; ++i)
					s[i].w = (s[i].a + x) - s[i].b;
				w = (pa + x) - pb;
				advanced = true;
			}
			else if (vLen - padded <= tolerance && vLenSq - vDotW <= tolerance * vLen)
			{
				//	Can't advance, and the core distance is known within the tolerance (|v| bounds it from above, v.w/|v|
				//	from below) and within the tolerance of touching (with the skin): the time of impact.
				break;
			}

			//	Add the support point unless it is already in the simplex (btVoronoiSimplexSolver::inSimplex)
			bool repeated = false;
			for (int i = 0; i < count; ++i)
				if (b4_gjk::lengthSq(s[i].w - w) <= 1e-12f)
					repeated = true;
			if (!repeated)
			{
				detail::CastVertex nv;
				nv.w = w;
				nv.a = pa;
				nv.b = pb;
				s[count < 4 ? count : 3] = nv;
				count = count < 4 ? count + 1 : 4;
			}

			Vec3 closest;
			if (b4_gjk::bullet::solveSimplexOf<P>(s, count, bc, closest) == b4_gjk::bullet::INSIDE)
			{
				prevV = v;
				v = b4_gjk::zero3();
				vLenSq = 0.f;
				break;  // the cores overlap at lambda
			}
			const float newLenSq = b4_gjk::lengthSq(closest);
			if (advanced)
				progressLenSq = 3.0e38f;
			if (!(newLenSq < progressLenSq))
			{
				//	GJK has converged at lambda: |v| is the core distance, as close as rounding allows. Touching: done.
				//	Else the support-point bound v.w/|v| is too loose to advance (on a large face, a tilt of v by
				//	rounding moves the support point to a far corner), so step by the distance itself along the normal,
				//	as conservative advancement does, and let GJK check the new pose.
				const float gap = sqrtf(vLenSq) - padded;
				if (gap <= tolerance || !(vLenSq > 1e-14f))
					break;
				const Vec3 nrm = v / sqrtf(vLenSq);
				const float closing = -b4_gjk::dot(nrm, r);
				if (!(closing > 1e-12f))
					return false;  // not closing the gap: no hit
				lambda += gap / closing;
				if (lambda > maxFraction)
					return false;
				x = lambda * r;
				n = v;
				for (int i = 0; i < count; ++i)
					s[i].w = (s[i].a + x) - s[i].b;
				if (b4_gjk::bullet::solveSimplexOf<P>(s, count, bc, closest) == b4_gjk::bullet::INSIDE)
				{
					prevV = v;
					v = b4_gjk::zero3();
					vLenSq = 0.f;
					break;
				}
				prevV = v;
				v = closest;
				vLenSq = b4_gjk::lengthSq(closest);
				progressLenSq = 3.0e38f;
				if (vLenSq <= 1e-14f || sqrtf(vLenSq) - padded <= tolerance)
					break;
				continue;
			}
			prevV = v;
			v = closest;
			vLenSq = newLenSq;
			progressLenSq = newLenSq;
			if (vLenSq <= 1e-14f)
				break;  // the cores touch at lambda
			if (sqrtf(vLenSq) - padded <= tolerance && (skin == 0.f || phase == 1))
				break;  // within tolerance of touching (|v| bounds the core distance from above)
		}
		if (phase == 1 || skin == 0.f || !(vLenSq > 1e-14f))
			break;
		//	End of the skin phase: the cores are about `skin` apart and v is a clean normal. Keep it, and close the gap.
		haveSkinNormal = true;
		skinNormal = v / sqrtf(vLenSq);
		skinOnB = b4_gjk::zero3();
		for (int i = 0; i < count; ++i)
			skinOnB += bc[i] * s[i].b;
		if (sqrtf(vLenSq) - radii <= tolerance)
			break;  // already within tolerance of touching
		padded = radii;
	}

	Vec3 onB = b4_gjk::zero3();
	for (int i = 0; i < count; ++i)
		onB += bc[i] * s[i].b;
	if (haveSkinNormal)
	{
		out.normal = skinNormal;
		onB = skinOnB;
	}
	else if (vLenSq > 1e-14f)
	{
		out.normal = v / sqrtf(vLenSq);  // the cores are apart: v, from B toward A
	}
	else
	{
		//	The cores touch or overlap: the axis before the last, else the last advance axis.
		Vec3 axis = b4_gjk::lengthSq(prevV) > 1e-12f ? prevV : n;
		float axisLen = b4_gjk::length(axis);
		if (!(axisLen > 1e-12f))
		{
			axis = -r;
			axisLen = b4_gjk::length(axis);
		}
		out.normal = axisLen > 0.f ? axis / axisLen : b4_gjk::makeVec3(0.f, 1.f, 0.f);
	}
	out.hit = true;
	out.fraction = lambda;
	out.initialOverlap = lambda == 0.f;
	out.point = onB + radiusB * out.normal;
	return true;
}

//	A pose-free entry like Bullet 2's: proxies already placed in one frame.
B4_GJK_HD bool b4_shapeCast(const b4_CastProxy& a, const b4_CastProxy& b, Vec3 translation, float maxFraction,
							b4_CastResult& out, float tolerance = 1e-4f)
{
	return b4_shapeCast(a, a.radius, b, b.radius, translation, maxFraction, out, tolerance);
}
}  // namespace b4_cast

#endif  // B4_QUERY_SHAPE_CAST_H
