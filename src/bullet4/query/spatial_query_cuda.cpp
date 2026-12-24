// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "bullet4/query/spatial_query_cuda.h"

#include "bullet4/collision/broad_phase/shared/aabb.h"
#include "bullet4/collision/narrow_phase/bvh_info.h"
#include "bullet4/collision/narrow_phase/quantized_bvh.h"
#include "bullet4/collision/narrow_phase/shared/collidable.h"
#include "bullet4/collision/narrow_phase/shared/convex_polyhedron_data.h"
#include "bullet4/collision/narrow_phase/shared/rigid_body_data.h"
#include "bullet4/common/quaternion.h"
#include "bullet4/narrowphase/gjk/gjk_epa_bullet.h"
#include "bullet4/query/shape_cast.h"
#include "bullet4/rigidbody/gpu_narrow_phase_cuda.h"
#include "bullet4/rigidbody/gpu_narrow_phase_internal_data_cuda.h"
#include "bullet4/rigidbody/gpu_rigid_body_pipeline_cuda.h"
#include "bullet4/shared/body_properties.h"
#include "bullet4/shared/collidable.h"

#include <cmath>
#include <cstdlib>
#include <cstring>

namespace
{
inline float clampf(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }
inline b4_Vector3 vecFromFloat4(const b4_Float4& f) { return b4_MakeVector3(f.x, f.y, f.z); }
inline b4_Vector3 quatRotateVec(const b4_Quaternion& q, const b4_Vector3& v) { return b4_QuatRotate(q, v); }

inline void quantizePoint(unsigned short out[3], const b4_Vector3& pt, const b4_Vector3& bvhMin,
						  const b4_Vector3& bvhMax, const b4_Vector3& quant, bool isMax)
{
	const float cx = clampf(pt.x, bvhMin.x, bvhMax.x);
	const float cy = clampf(pt.y, bvhMin.y, bvhMax.y);
	const float cz = clampf(pt.z, bvhMin.z, bvhMax.z);
	const float qx = (cx - bvhMin.x) * quant.x;
	const float qy = (cy - bvhMin.y) * quant.y;
	const float qz = (cz - bvhMin.z) * quant.z;
	if (isMax)
	{
		out[0] = (unsigned short)(((unsigned int)(qx + 1.f)) | 1u);
		out[1] = (unsigned short)(((unsigned int)(qy + 1.f)) | 1u);
		out[2] = (unsigned short)(((unsigned int)(qz + 1.f)) | 1u);
	}
	else
	{
		out[0] = (unsigned short)(((unsigned int)qx) & 0xfffeu);
		out[1] = (unsigned short)(((unsigned int)qy) & 0xfffeu);
		out[2] = (unsigned short)(((unsigned int)qz) & 0xfffeu);
	}
}

inline bool quantizedAabbOverlap(const unsigned short aMin[3], const unsigned short aMax[3],
								 const unsigned short bMin[3], const unsigned short bMax[3])
{
	return !(aMin[0] > bMax[0] || aMax[0] < bMin[0] || aMin[1] > bMax[1] || aMax[1] < bMin[1] ||
			 aMin[2] > bMax[2] || aMax[2] < bMin[2]);
}

// --- Exact Convex Support & GJK Closest-Distance Solver (zero-STL) ---

enum QueryShapeKind
{
	QS_SPHERE = 0,
	QS_CAPSULE = 1,
	QS_BOX = 2,
	QS_CONVEX = 3,
	QS_TRIANGLE = 4,
};

struct ConvexProxy
{
	int kind = QS_SPHERE;
	b4_Vector3 pos = b4_MakeVector3(0.f, 0.f, 0.f);
	b4_Quaternion orn = b4_Quaternion(0.f, 0.f, 0.f, 1.f);
	b4_Quaternion invOrn = b4_Quaternion(0.f, 0.f, 0.f, 1.f);
	float radius = 0.f;      // sphere/capsule radius
	b4_Vector3 halfExt = b4_MakeVector3(0.f, 0.f, 0.f);  // box halfExtents, or capsule p0/p1 stored in tri[0..1]
	b4_Vector3 tri[3] = {b4_MakeVector3(0.f, 0.f, 0.f), b4_MakeVector3(0.f, 0.f, 0.f), b4_MakeVector3(0.f, 0.f, 0.f)};
	const b4_Vector3* verts = nullptr;
	const b4_Float4* hullVerts = nullptr;
	int numVerts = 0;

	b4_Vector3 support(const b4_Vector3& worldDir) const
	{
		if (kind == QS_SPHERE)
		{
			const float lenSq = worldDir.length2();
			if (lenSq > 1e-12f && radius > 0.f)
				return pos + worldDir * (radius / sqrtf(lenSq));
			return pos;
		}
		if (kind == QS_CAPSULE)
		{
			const b4_Vector3 base = (worldDir.dot(tri[1] - tri[0]) >= 0.f) ? tri[1] : tri[0];
			const float lenSq = worldDir.length2();
			if (lenSq > 1e-12f && radius > 0.f)
				return pos + base + worldDir * (radius / sqrtf(lenSq));
			return pos + base;
		}
		if (kind == QS_BOX)
		{
			const b4_Vector3 dLoc = quatRotateVec(invOrn, worldDir);
			const b4_Vector3 sLoc = b4_MakeVector3(dLoc.x >= 0.f ? halfExt.x : -halfExt.x,
												   dLoc.y >= 0.f ? halfExt.y : -halfExt.y,
												   dLoc.z >= 0.f ? halfExt.z : -halfExt.z);
			return pos + quatRotateVec(orn, sLoc);
		}
		if (kind == QS_TRIANGLE)
		{
			const float d0 = worldDir.dot(tri[0]);
			const float d1 = worldDir.dot(tri[1]);
			const float d2 = worldDir.dot(tri[2]);
			if (d0 >= d1 && d0 >= d2)
				return tri[0];
			return (d1 >= d2) ? tri[1] : tri[2];
		}
		// QS_CONVEX
		const b4_Vector3 dLoc = quatRotateVec(invOrn, worldDir);
		float bestDot = -1e30f;
		b4_Vector3 bestV = b4_MakeVector3(0.f, 0.f, 0.f);
		if (verts)
		{
			for (int i = 0; i < numVerts; ++i)
			{
				const float d = dLoc.dot(verts[i]);
				if (d > bestDot)
				{
					bestDot = d;
					bestV = verts[i];
				}
			}
		}
		else if (hullVerts)
		{
			for (int i = 0; i < numVerts; ++i)
			{
				const b4_Vector3 v = vecFromFloat4(hullVerts[i]);
				const float d = dLoc.dot(v);
				if (d > bestDot)
				{
					bestDot = d;
					bestV = v;
				}
			}
		}
		return pos + quatRotateVec(orn, bestV);
	}

	b4_Vector3 center() const
	{
		if (kind == QS_CAPSULE)
			return pos + (tri[0] + tri[1]) * 0.5f;
		if (kind == QS_TRIANGLE)
			return (tri[0] + tri[1] + tri[2]) * (1.f / 3.f);
		return pos;
	}
};

struct GjkResult
{
	bool overlap = false;
	float distance = 0.f;
	b4_Vector3 pointA = b4_MakeVector3(0.f, 0.f, 0.f);
	b4_Vector3 pointB = b4_MakeVector3(0.f, 0.f, 0.f);
	b4_Vector3 normal = b4_MakeVector3(0.f, 1.f, 0.f);  // unit vector pointing from B toward A (pushes A out of B)
};

//	A ConvexProxy as a b4_gjk point-cloud core plus a radius (sphere = 1 point, capsule = 2, box = 8, hull = its
//	vertices, triangle = 3). Small clouds live in `inlinePts`; larger hulls are copied into `heapPts`.
struct GjkCore
{
	float4 inlinePts[64];
	b4_Array<float4> heapPts;
	b4_gjk::Convex convex;
	float radius = 0.f;

	void build(const ConvexProxy& q)
	{
		radius = 0.f;
		int n = 0;
		float4* pts = inlinePts;
		convex.position = b4_gjk::makeVec3(q.pos.x, q.pos.y, q.pos.z);
		convex.orientation = b4_gjk::makeQuat(q.orn.x, q.orn.y, q.orn.z, q.orn.w);
		switch (q.kind)
		{
			case QS_SPHERE:
				pts[n++] = make_float4(0.f, 0.f, 0.f, 0.f);
				radius = q.radius;
				convex.orientation = b4_gjk::identityQuat();
				break;
			case QS_CAPSULE:
				// tri[0..1] are world-space offsets from pos (not rotated by orn)
				pts[n++] = make_float4(q.tri[0].x, q.tri[0].y, q.tri[0].z, 0.f);
				pts[n++] = make_float4(q.tri[1].x, q.tri[1].y, q.tri[1].z, 0.f);
				radius = q.radius;
				convex.orientation = b4_gjk::identityQuat();
				break;
			case QS_BOX:
				for (int i = 0; i < 8; ++i)
					pts[n++] = make_float4((i & 1) ? q.halfExt.x : -q.halfExt.x, (i & 2) ? q.halfExt.y : -q.halfExt.y,
										   (i & 4) ? q.halfExt.z : -q.halfExt.z, 0.f);
				break;
			case QS_TRIANGLE:
				// world-space vertices
				for (int i = 0; i < 3; ++i)
					pts[n++] = make_float4(q.tri[i].x, q.tri[i].y, q.tri[i].z, 0.f);
				convex.position = b4_gjk::zero3();
				convex.orientation = b4_gjk::identityQuat();
				break;
			default:  // QS_CONVEX
			{
				const int count = q.numVerts;
				if (count > 64)
				{
					heapPts.resize((size_t)count);
					pts = heapPts.data();
				}
				for (int i = 0; i < count; ++i)
				{
					const b4_Vector3 v = q.verts ? q.verts[i] : vecFromFloat4(q.hullVerts[i]);
					pts[n++] = make_float4(v.x, v.y, v.z, 0.f);
				}
				if (n == 0)
					pts[n++] = make_float4(0.f, 0.f, 0.f, 0.f);
				break;
			}
		}
		convex.points = pts;
		convex.count = n;
	}
};

//	Signed distance between two convex proxies A and B: Bullet's GJK + EPA (b4_gjk::bullet, shared with the
//	narrowphase) on the point cores, then the radii. Exact for spheres/capsules/boxes/hulls/triangles, robust on
//	symmetric and degenerate simplices (fill-to-tetrahedron + EPA instead of a bare Voronoi simplex).
GjkResult gjkDistance(const ConvexProxy& A, const ConvexProxy& B)
{
	GjkResult res;
	GjkCore ca, cb;
	ca.build(A);
	cb.build(B);
	const b4_gjk::Result r = b4_gjk::bullet::signedDistance<b4_gjk::bullet::Float32>(ca.convex, cb.convex);
	const float radii = ca.radius + cb.radius;

	b4_Vector3 nAB = b4_MakeVector3(r.normal.x, r.normal.y, r.normal.z);  // from A toward B
	const float nLenSq = nAB.length2();
	const b4_Vector3 pA = b4_MakeVector3(r.pointA.x, r.pointA.y, r.pointA.z);
	const b4_Vector3 pB = b4_MakeVector3(r.pointB.x, r.pointB.y, r.pointB.z);
	float coreDist = r.distance;  // negative = core penetration depth (EPA)

	if (!(nLenSq > 1e-12f))
	{
		// Touching cores or EPA without a face: probe the Minkowski difference for the shallowest axis.
		static const float kDirs[14][3] = {
			{1.f, 0.f, 0.f},		  {-1.f, 0.f, 0.f},			{0.f, 1.f, 0.f},		   {0.f, -1.f, 0.f},
			{0.f, 0.f, 1.f},		  {0.f, 0.f, -1.f},			{0.577f, 0.577f, 0.577f},  {-0.577f, 0.577f, 0.577f},
			{0.577f, -0.577f, 0.577f}, {0.577f, 0.577f, -0.577f}, {-0.577f, -0.577f, 0.577f}, {-0.577f, 0.577f, -0.577f},
			{0.577f, -0.577f, -0.577f}, {-0.577f, -0.577f, -0.577f},
		};
		float minPen = 1e30f;
		b4_Vector3 bestN = b4_MakeVector3(0.f, 1.f, 0.f);
		const b4_Vector3 cd = A.center() - B.center();
		for (int k = 0; k < 14; ++k)
		{
			const b4_Vector3 d = b4_MakeVector3(kDirs[k][0], kDirs[k][1], kDirs[k][2]);
			// overlap extent of A and B along d (radii included by ConvexProxy::support)
			const float pen = d.dot(B.support(d) - A.support(-d));
			if (pen < minPen || (pen == minPen && d.dot(cd) > bestN.dot(cd)))
			{
				minPen = pen;
				bestN = d;
			}
		}
		res.overlap = true;
		res.normal = bestN;  // B toward A
		res.distance = -fmaxf(minPen, 1e-4f);
		res.pointA = pA;
		res.pointB = pB;
		return res;
	}

	nAB *= 1.f / sqrtf(nLenSq);
	const float dist = coreDist - radii;
	res.normal = -nAB;  // B toward A
	res.pointA = pA + nAB * ca.radius;
	res.pointB = pB - nAB * cb.radius;
	if (dist < 0.f)
	{
		res.overlap = true;
		res.distance = dist;
	}
	else
	{
		res.overlap = false;
		res.distance = dist;
	}
	return res;
}

// Conservative Advancement sweep of convex proxy A along `displacement` against stationary convex proxy B
bool gjkSweepConvex(ConvexProxy A, const ConvexProxy& B, const b4_Vector3& displacement, float maxFraction,
					float& outFraction, b4_Vector3& outPoint, b4_Vector3& outNormal)
{
	const float moveLen = displacement.length();
	const b4_Vector3 basePos = A.pos;
	if (moveLen <= 1e-7f)
	{
		const GjkResult r = gjkDistance(A, B);
		if (r.overlap)
		{
			outFraction = 0.f;
			outPoint = r.pointB;
			outNormal = r.normal;
			return true;
		}
		return false;
	}

	float t = 0.f;
	for (int iter = 0; iter < 32 && t <= maxFraction; ++iter)
	{
		A.pos = basePos + displacement * t;
		const GjkResult r = gjkDistance(A, B);
		if (r.overlap || r.distance <= 1e-4f)
		{
			outFraction = t;
			outPoint = r.pointB;
			outNormal = r.normal;
			return true;
		}
		// Projected closing speed along normal (r.normal points from B -> A, so approaching means dot(disp, normal) < 0)
		const float closing = -displacement.dot(r.normal);
		if (closing <= 1e-6f)
		{
			// Moving parallel or away from B along the separating axis -> cannot hit
			return false;
		}
		const float dt = r.distance / closing;
		t += dt;
		if (dt <= 1e-6f && r.distance <= 1e-3f)
		{
			outFraction = t;
			outPoint = r.pointB;
			outNormal = r.normal;
			return true;
		}
	}
	return false;
}

//	The cast method of the cast in progress on this thread (set by runCastProxy).
int g_defaultCastMethod = -1;  // -1: not read from B4_SQ_CAST yet
thread_local int t_castMethod = B4_SQ_CAST_GJK;

int defaultCastMethod()
{
	if (g_defaultCastMethod < 0)
	{
		const char* m = getenv("B4_SQ_CAST");
		g_defaultCastMethod =
			(m && (strcmp(m, "legacy") == 0 || strcmp(m, "1") == 0 || strcmp(m, "ca") == 0)) ? B4_SQ_CAST_LEGACY : B4_SQ_CAST_GJK;
	}
	return g_defaultCastMethod;
}

//	A ConvexProxy as a shape-cast core + radius, in a frame whose origin is `origin` (near the shapes, for precision).
void toCastProxy(const ConvexProxy& q, const b4_Vector3& origin, b4_cast::b4_CastProxy& out)
{
	out = b4_cast::b4_CastProxy();
	const b4_Vector3 p = q.pos - origin;
	out.position = b4_gjk::makeVec3(p.x, p.y, p.z);
	switch (q.kind)
	{
		case QS_SPHERE:
			out.count = 1;
			out.local[0] = b4_gjk::zero3();
			out.radius = q.radius;
			break;
		case QS_CAPSULE:
			// (tri[0..1] are world-space offsets from pos, not rotated by orn)
			out.count = 2;
			out.local[0] = b4_gjk::makeVec3(q.tri[0].x, q.tri[0].y, q.tri[0].z);
			out.local[1] = b4_gjk::makeVec3(q.tri[1].x, q.tri[1].y, q.tri[1].z);
			out.radius = q.radius;
			break;
		case QS_BOX:
			out.box = true;
			out.count = 8;
			out.halfExtents = b4_gjk::makeVec3(q.halfExt.x, q.halfExt.y, q.halfExt.z);
			out.orientation = b4_gjk::makeQuat(q.orn.x, q.orn.y, q.orn.z, q.orn.w);
			break;
		case QS_TRIANGLE:
			out.count = 3;
			out.position = b4_gjk::zero3();
			for (int i = 0; i < 3; ++i)
			{
				const b4_Vector3 t = q.tri[i] - origin;
				out.local[i] = b4_gjk::makeVec3(t.x, t.y, t.z);
			}
			break;
		default:  // QS_CONVEX: b4_Vector3 and b4_Float4 are both 4 floats, xyz first
			out.points = q.verts ? &q.verts[0].x : &q.hullVerts[0].x;
			out.stride = 4;
			out.count = q.numVerts;
			out.orientation = b4_gjk::makeQuat(q.orn.x, q.orn.y, q.orn.z, q.orn.w);
			break;
	}
}

//	A ConvexProxy in the frame of a body at framePos with inverse orientation frameInv (casts run in the fixed body's
//	frame, as Bullet 2's convex casts do: the body's support then needs no rotation).
void toCastProxyInFrame(const ConvexProxy& q, const b4_Vector3& framePos, const b4_Quaternion& frameInv,
						b4_cast::b4_CastProxy& out)
{
	out = b4_cast::b4_CastProxy();
	const b4_Vector3 p = quatRotateVec(frameInv, q.pos - framePos);
	out.position = b4_gjk::makeVec3(p.x, p.y, p.z);
	const b4_Quaternion o = frameInv * q.orn;
	switch (q.kind)
	{
		case QS_SPHERE:
			out.count = 1;
			out.local[0] = b4_gjk::zero3();
			out.radius = q.radius;
			break;
		case QS_CAPSULE:
			out.count = 2;
			for (int i = 0; i < 2; ++i)
			{
				const b4_Vector3 t = quatRotateVec(frameInv, q.tri[i]);
				out.local[i] = b4_gjk::makeVec3(t.x, t.y, t.z);
			}
			out.radius = q.radius;
			break;
		case QS_BOX:
			out.box = true;
			out.count = 8;
			out.halfExtents = b4_gjk::makeVec3(q.halfExt.x, q.halfExt.y, q.halfExt.z);
			out.orientation = b4_gjk::makeQuat(o.x, o.y, o.z, o.w);
			break;
		case QS_TRIANGLE:
			out.count = 3;
			out.position = b4_gjk::zero3();
			for (int i = 0; i < 3; ++i)
			{
				const b4_Vector3 t = quatRotateVec(frameInv, q.tri[i] - framePos);
				out.local[i] = b4_gjk::makeVec3(t.x, t.y, t.z);
			}
			break;
		default:  // QS_CONVEX
			out.points = q.verts ? &q.verts[0].x : &q.hullVerts[0].x;
			out.stride = 4;
			out.count = q.numVerts;
			out.orientation = b4_gjk::makeQuat(o.x, o.y, o.z, o.w);
			break;
	}
}

//	The fixed body B in its own frame: its local core, at the origin, unrotated.
void toCastProxyLocal(const ConvexProxy& b, b4_cast::b4_CastProxy& out)
{
	toCastProxyInFrame(b, b.pos, b.invOrn, out);
	out.position = b4_gjk::zero3();
	out.orientation = b4_gjk::identityQuat();
}

//	The cast shape of the cast in progress on this thread, converted once per query (runCastProxy).
thread_local const ConvexProxy* t_castShape = nullptr;
thread_local b4_cast::b4_CastProxy t_castShapeProxy;

//	Sweep A along `displacement` against fixed B: the GJK ray cast, or (legacy, and for casts that start touching or
//	overlapping, to keep Bullet 4's contact normal at fraction 0) conservative advancement with GJK + EPA.
bool sweepPair(const ConvexProxy& A, const ConvexProxy& B, const b4_Vector3& displacement, float maxFraction,
			   float& outFraction, b4_Vector3& outPoint, b4_Vector3& outNormal)
{
	if (t_castMethod == B4_SQ_CAST_LEGACY || (A.kind == QS_CONVEX && A.numVerts <= 0) ||
		(B.kind == QS_CONVEX && B.numVerts <= 0))
		return gjkSweepConvex(A, B, displacement, maxFraction, outFraction, outPoint, outNormal);
	//	The frame: B's own (a body), or near A for a mesh triangle (given in world coordinates)
	const bool bodyFrame = B.kind != QS_TRIANGLE;
	const b4_Vector3 origin = bodyFrame ? B.pos : A.center();
	const b4_Quaternion frameOrn = bodyFrame ? B.orn : b4_Quaternion(0.f, 0.f, 0.f, 1.f);
	b4_cast::b4_CastProxy localA, pb;
	const b4_cast::b4_CastProxy* paPtr = &t_castShapeProxy;
	b4_Vector3 disp = displacement;
	if (bodyFrame)
	{
		const b4_Quaternion frameInv = B.invOrn;
		toCastProxyInFrame(A, origin, frameInv, localA);
		paPtr = &localA;
		toCastProxyLocal(B, pb);
		disp = quatRotateVec(frameInv, displacement);
	}
	else
	{
		if (&A != t_castShape)
		{
			toCastProxy(A, origin, localA);
			paPtr = &localA;
		}
		toCastProxy(B, origin, pb);
	}
	const b4_cast::b4_CastProxy& pa = *paPtr;
	b4_cast::b4_CastResult r;
	const bool gjkHit = b4_cast::b4_shapeCast(pa, pb, b4_gjk::makeVec3(disp.x, disp.y, disp.z), maxFraction, r);
	if (!gjkHit)
		return false;
	if (r.initialOverlap)
		return gjkSweepConvex(A, B, displacement, maxFraction, outFraction, outPoint, outNormal);
	outFraction = r.fraction;
	outPoint = origin + quatRotateVec(frameOrn, b4_MakeVector3(r.point.x, r.point.y, r.point.z));
	outNormal = quatRotateVec(frameOrn, b4_MakeVector3(r.normal.x, r.normal.y, r.normal.z));
	return true;
}

bool bodyPassesFilter(int bodyIdx, unsigned int mask, const b4_BodyProperties* props, int numProps, int ignoreBody,
					  b4_QueryFilterFn filterFn, void* filterUser)
{
	if (bodyIdx == ignoreBody)
		return false;
	if (props && bodyIdx >= 0 && bodyIdx < numProps)
	{
		const b4_BodyProperties& p = props[bodyIdx];
		if ((p.m_flags & (B4_BODY_FLAG_DISABLED | B4_BODY_FLAG_DELETED | B4_BODY_FLAG_SENSOR)) != 0u)
			return false;
		if ((p.m_collisionGroup & mask) == 0u)
			return false;
	}
	if (filterFn && !filterFn(bodyIdx, filterUser))
		return false;
	return true;
}

void fetchHostState(b4_GpuRigidBodyPipelineCUDA& pipeline, b4_Array<b4_RigidBodyData>& bodies, b4_Array<b4_Aabb>& aabbs,
					b4_Array<b4_BodyProperties>& props)
{
	b4_GpuNarrowPhaseCUDA* np = pipeline.getNarrowphase();
	if (!np)
		return;
	const int n = np->getNumRigidBodies();
	if (n <= 0)
		return;
	np->readbackAllBodiesToCpu();
	const b4_RigidBodyData* bCpu = np->getBodiesCpu();
	bodies.resize((size_t)n);
	for (int i = 0; i < n; ++i)
		bodies[(size_t)i] = bCpu[i];

	const b4_GpuNarrowPhaseInternalDataCUDA* npData = np->getInternalData();
	if (npData && npData->m_localShapeAABBCPU)
	{
		const b4_AlignedObjectArray<b4_Aabb>& localAabbs = *npData->m_localShapeAABBCPU;
		aabbs.resize((size_t)n);
		for (int i = 0; i < n; ++i)
		{
			const b4_RigidBodyData& rb = bodies[(size_t)i];
			const int colIdx = rb.m_collidableIdx;
			b4_Aabb wa;
			if (colIdx >= 0 && colIdx < localAabbs.size())
			{
				const b4_Aabb& la = localAabbs[colIdx];
				const b4_Vector3 half = b4_MakeVector3(0.5f * (la.m_max[0] - la.m_min[0]),
													   0.5f * (la.m_max[1] - la.m_min[1]),
													   0.5f * (la.m_max[2] - la.m_min[2]));
				const b4_Vector3 center = b4_MakeVector3(0.5f * (la.m_max[0] + la.m_min[0]),
														 0.5f * (la.m_max[1] + la.m_min[1]),
														 0.5f * (la.m_max[2] + la.m_min[2]));
				const b4_Matrix3x3 rot(rb.m_quat);
				const b4_Vector3 wc = vecFromFloat4(rb.m_pos) + rot * center;
				const b4_Vector3 we = b4_MakeVector3(
					fabsf(rot[0].x) * half.x + fabsf(rot[0].y) * half.y + fabsf(rot[0].z) * half.z,
					fabsf(rot[1].x) * half.x + fabsf(rot[1].y) * half.y + fabsf(rot[1].z) * half.z,
					fabsf(rot[2].x) * half.x + fabsf(rot[2].y) * half.y + fabsf(rot[2].z) * half.z);
				wa.m_min[0] = wc.x - we.x; wa.m_min[1] = wc.y - we.y; wa.m_min[2] = wc.z - we.z; wa.m_min[3] = 0.f;
				wa.m_max[0] = wc.x + we.x; wa.m_max[1] = wc.y + we.y; wa.m_max[2] = wc.z + we.z; wa.m_max[3] = 0.f;
			}
			else
			{
				wa.m_min[0] = wa.m_min[1] = wa.m_min[2] = -1e30f; wa.m_min[3] = 0.f;
				wa.m_max[0] = wa.m_max[1] = wa.m_max[2] = 1e30f; wa.m_max[3] = 0.f;
			}
			aabbs[(size_t)i] = wa;
		}
	}

	const b4_BodyProperties* pGpu = pipeline.getBodyPropertiesGpu();
	if (pGpu)
	{
		props.resize((size_t)n);
		cudaMemcpy(props.data(), pGpu, (size_t)n * sizeof(b4_BodyProperties), cudaMemcpyDeviceToHost);
	}
}

//	The innermost live b4_SpatialQueryBatch on this thread, if any.
thread_local b4_SpatialQueryBatch* t_activeBatch = nullptr;

//	Bodies, world AABBs and body properties for one query: the active batch's snapshot for this pipeline, or a
//	fresh readback into the caller's scratch arrays.
struct HostStateView
{
	const b4_RigidBodyData* bodies = nullptr;
	int numBodies = 0;
	const b4_Aabb* aabbs = nullptr;
	int numAabbs = 0;
	const b4_BodyProperties* props = nullptr;
	int numProps = 0;
	b4_SpatialQueryBatch* batch = nullptr;  // the snapshot's owner, or null for a one-off readback
};

HostStateView hostState(b4_GpuRigidBodyPipelineCUDA& pipeline, b4_Array<b4_RigidBodyData>& bodies,
						b4_Array<b4_Aabb>& aabbs, b4_Array<b4_BodyProperties>& props)
{
	const b4_Array<b4_RigidBodyData>* b = &bodies;
	const b4_Array<b4_Aabb>* a = &aabbs;
	const b4_Array<b4_BodyProperties>* p = &props;
	b4_SpatialQueryBatch* batch = t_activeBatch;
	while (batch && &batch->m_pipeline != &pipeline)
		batch = batch->m_outer;
	if (batch)
	{
		b = &batch->m_bodies;
		a = &batch->m_aabbs;
		p = &batch->m_props;
	}
	else
	{
		fetchHostState(pipeline, bodies, aabbs, props);
	}
	HostStateView v;
	v.bodies = b->empty() ? nullptr : b->data();
	v.numBodies = (int)b->size();
	v.aabbs = a->empty() ? nullptr : a->data();
	v.numAabbs = (int)a->size();
	v.props = p->empty() ? nullptr : p->data();
	v.numProps = (int)p->size();
	v.batch = batch;
	return v;
}

// --- Host BVH over a batch snapshot (binned SAH; casts and overlaps walk it instead of scanning every body) ---

}  // namespace

struct b4_SpatialQueryTree
{
	struct Node
	{
		float mn[3];
		int first;  // leaf: first slot in `items`; internal: index of the first child (the second is first + 1)
		float mx[3];
		int count;  // leaf: number of bodies (> 0); internal: 0
	};
	b4_Array<Node> nodes;
	b4_Array<int> items;      // body indices in leaf order
	b4_Array<b4_Aabb> itemBoxes;  // their world AABBs, in the same order (leaf tests read memory in order)
	b4_Array<float> itemBox[6];   // the same boxes as struct-of-arrays: min x, y, z, max x, y, z (vectorized cast tests)
	b4_Array<int> unbounded;  // bodies without a finite world AABB, ascending: always candidates
	b4_Array<int> scratch;    // one query's candidates (a batch is used on one thread)
	bool built = false;
};

namespace
{
const int kTreeLeafSize = 8;
const int kTreeStackSize = 128;
const int kTreeBins = 16;

struct TreeBuildRef
{
	float mn[3], mx[3];  // the body's world AABB (copied, so build passes read memory in order)
	float c[3];          // its center
	int body;
};

inline bool aabbIsFinite(const b4_Aabb& a)
{
	for (int k = 0; k < 3; ++k)
	{
		// (NaN fails both comparisons, and so does an "infinite" placeholder box)
		if (!(a.m_min[k] >= -1e18f && a.m_max[k] <= 1e18f && a.m_min[k] <= a.m_max[k]))
			return false;
	}
	return true;
}

//	(plain compares: fminf/fmaxf are library calls without -ffast-math)
inline float minf2(float a, float b) { return a < b ? a : b; }
inline float maxf2(float a, float b) { return a > b ? a : b; }

inline float halfArea(const float mn[3], const float mx[3])
{
	const float dx = mx[0] - mn[0], dy = mx[1] - mn[1], dz = mx[2] - mn[2];
	return dx * dy + dy * dz + dz * dx;
}

//	Reorders refs[begin, end) so the ref at `nth` has the nth-smallest center on `axis` (Hoare quickselect).
void selectNth(TreeBuildRef* refs, int begin, int end, int nth, int axis)
{
	int lo = begin, hi = end - 1;
	while (lo < hi)
	{
		const float pivot = refs[(lo + hi) >> 1].c[axis];
		int i = lo, j = hi;
		while (i <= j)
		{
			while (refs[i].c[axis] < pivot) ++i;
			while (refs[j].c[axis] > pivot) --j;
			if (i <= j)
			{
				const TreeBuildRef t = refs[i];
				refs[i] = refs[j];
				refs[j] = t;
				++i;
				--j;
			}
		}
		if (nth <= j)
			hi = j;
		else if (nth >= i)
			lo = i;
		else
			break;
	}
}

//	Box and center bounds of a run of build refs (the root, and both halves of a median split).
struct TreeBounds
{
	float mn[3], mx[3];    // union of the bodies' AABBs
	float cmn[3], cmx[3];  // bounds of their centers
	void reset()
	{
		for (int k = 0; k < 3; ++k)
		{
			mn[k] = cmn[k] = 1e30f;
			mx[k] = cmx[k] = -1e30f;
		}
	}
	void add(const TreeBuildRef& r)
	{
		for (int k = 0; k < 3; ++k)
		{
			mn[k] = minf2(mn[k], r.mn[k]);
			mx[k] = maxf2(mx[k], r.mx[k]);
			cmn[k] = minf2(cmn[k], r.c[k]);
			cmx[k] = maxf2(cmx[k], r.c[k]);
		}
	}
	void add(const TreeBounds& o)
	{
		for (int k = 0; k < 3; ++k)
		{
			mn[k] = minf2(mn[k], o.mn[k]);
			mx[k] = maxf2(mx[k], o.mx[k]);
			cmn[k] = minf2(cmn[k], o.cmn[k]);
			cmx[k] = maxf2(cmx[k], o.cmx[k]);
		}
	}
};

inline TreeBounds boundsOf(const TreeBuildRef* refs, int begin, int end)
{
	TreeBounds b;
	b.reset();
	for (int r = begin; r < end; ++r)
		b.add(refs[r]);
	return b;
}

//	Top-down binned SAH build. Each split hands its children their bounds from the bins, so a level costs one
//	binning pass and one partition pass over the bodies.
void buildTree(b4_SpatialQueryTree& tree, const b4_Aabb* aabbs, int numAabbs, int numBodies)
{
	tree.nodes.clear();
	tree.items.clear();
	tree.unbounded.clear();
	tree.built = true;

	b4_Array<TreeBuildRef> refs;
	refs.reserve((size_t)numBodies);
	for (int i = 0; i < numBodies; ++i)
	{
		if (i >= numAabbs || !aabbIsFinite(aabbs[i]))
		{
			tree.unbounded.push_back(i);
			continue;
		}
		TreeBuildRef r;
		for (int k = 0; k < 3; ++k)
		{
			r.mn[k] = aabbs[i].m_min[k];
			r.mx[k] = aabbs[i].m_max[k];
			r.c[k] = 0.5f * (r.mn[k] + r.mx[k]);
		}
		r.body = i;
		refs.push_back(r);
	}
	const int n = (int)refs.size();
	if (n == 0)
		return;

	struct Task
	{
		int node, begin, end, depth;
		TreeBounds bounds;
	};
	Task stack[kTreeStackSize];
	int sp = 0;
	tree.nodes.reserve((size_t)(2 * n));
	tree.items.resize((size_t)n);
	tree.itemBoxes.resize((size_t)n);
	for (int k = 0; k < 6; ++k)
		tree.itemBox[k].resize((size_t)n);
	tree.nodes.resize(1);
	TreeBuildRef* R = refs.data();
	stack[sp].node = 0;
	stack[sp].begin = 0;
	stack[sp].end = n;
	stack[sp].depth = 0;
	stack[sp].bounds = boundsOf(R, 0, n);
	++sp;

	while (sp > 0)
	{
		const Task task = stack[--sp];
		const int count = task.end - task.begin;
		const TreeBounds& tb = task.bounds;
		{
			b4_SpatialQueryTree::Node& node = tree.nodes[(size_t)task.node];
			for (int k = 0; k < 3; ++k)
			{
				node.mn[k] = tb.mn[k];
				node.mx[k] = tb.mx[k];
			}
		}

		//	Leaf: few bodies, a stack that would overflow, or all centers in one point.
		int axis = 0;
		for (int k = 1; k < 3; ++k)
			if (tb.cmx[k] - tb.cmn[k] > tb.cmx[axis] - tb.cmn[axis])
				axis = k;
		const float extent = tb.cmx[axis] - tb.cmn[axis];
		if (count <= kTreeLeafSize || sp + 2 > kTreeStackSize || task.depth >= 120 || !(extent > 0.f))
		{
			b4_SpatialQueryTree::Node& node = tree.nodes[(size_t)task.node];
			node.first = task.begin;
			node.count = count;
			for (int r = task.begin; r < task.end; ++r)
			{
				tree.items[(size_t)r] = R[r].body;
				tree.itemBoxes[(size_t)r] = aabbs[R[r].body];
				for (int k = 0; k < 3; ++k)
				{
					tree.itemBox[k][(size_t)r] = R[r].mn[k];
					tree.itemBox[3 + k][(size_t)r] = R[r].mx[k];
				}
			}
			continue;
		}

		//	Binned SAH on the widest center axis; a median split when SAH finds nothing or the tree gets deep.
		int mid = -1;
		TreeBounds left, right;
		if (task.depth < 48)
		{
			int binCount[kTreeBins] = {0};
			TreeBounds bins[kTreeBins];
			for (int b = 0; b < kTreeBins; ++b)
				bins[b].reset();
			const float scale = (float)kTreeBins / extent;
			const float base = tb.cmn[axis];
			for (int r = task.begin; r < task.end; ++r)
			{
				int b = (int)((R[r].c[axis] - base) * scale);
				b = b < 0 ? 0 : (b >= kTreeBins ? kTreeBins - 1 : b);
				binCount[b]++;
				bins[b].add(R[r]);
			}
			TreeBounds rightAcc[kTreeBins];
			int rightCount[kTreeBins];
			{
				TreeBounds acc;
				acc.reset();
				int rc = 0;
				for (int b = kTreeBins - 1; b > 0; --b)
				{
					rc += binCount[b];
					if (binCount[b] > 0)
						acc.add(bins[b]);
					rightCount[b] = rc;
					rightAcc[b] = acc;
				}
			}
			TreeBounds acc;
			acc.reset();
			int lc = 0;
			float bestCost = 1e38f;
			int bestSplit = -1;
			for (int b = 0; b < kTreeBins - 1; ++b)
			{
				lc += binCount[b];
				if (binCount[b] > 0)
					acc.add(bins[b]);
				if (lc == 0 || rightCount[b + 1] == 0)
					continue;
				const float cost = (float)lc * halfArea(acc.mn, acc.mx) +
								   (float)rightCount[b + 1] * halfArea(rightAcc[b + 1].mn, rightAcc[b + 1].mx);
				if (cost < bestCost)
				{
					bestCost = cost;
					bestSplit = b;
					left = acc;
				}
			}
			if (bestSplit >= 0)
			{
				right = rightAcc[bestSplit + 1];
				int i = task.begin, j = task.end - 1;
				while (i <= j)
				{
					int b = (int)((R[i].c[axis] - base) * scale);
					b = b < 0 ? 0 : (b >= kTreeBins ? kTreeBins - 1 : b);
					if (b <= bestSplit)
						++i;
					else
					{
						const TreeBuildRef t = R[i];
						R[i] = R[j];
						R[j] = t;
						--j;
					}
				}
				if (i > task.begin && i < task.end)
					mid = i;
			}
		}
		if (mid < 0)
		{
			mid = task.begin + count / 2;
			selectNth(R, task.begin, task.end, mid, axis);
			left = boundsOf(R, task.begin, mid);
			right = boundsOf(R, mid, task.end);
		}

		const int child = (int)tree.nodes.size();
		tree.nodes.resize(tree.nodes.size() + 2);
		tree.nodes[(size_t)task.node].first = child;
		tree.nodes[(size_t)task.node].count = 0;
		Task& t1 = stack[sp++];
		t1.node = child + 1;
		t1.begin = mid;
		t1.end = task.end;
		t1.depth = task.depth + 1;
		t1.bounds = right;
		Task& t0 = stack[sp++];
		t0.node = child;
		t0.begin = task.begin;
		t0.end = mid;
		t0.depth = task.depth + 1;
		t0.bounds = left;
	}
}

//	The batch's tree if this query should use one (building it on demand), else null: then the caller scans.
b4_SpatialQueryTree* activeTree(const HostStateView& hs)
{
	b4_SpatialQueryBatch* batch = hs.batch;
	if (!batch)
		return nullptr;
	batch->m_queryCount++;
	if (batch->m_treeMode == B4_SQ_TREE_NEVER)
		return nullptr;
	if (!batch->m_tree || !batch->m_tree->built)
	{
		//	Auto ("rent until it would have paid to buy"): keep scanning until the scans so far cost about what a
		//	build does, then build. Measured on this host, a build is ~110 ns per body, a scan ~1.5 ns per body per
		//	query plus ~400 ns per body handed to GJK. So a short batch, like a step's few CCD sweeps, never builds,
		//	and a long one wastes at most about one build's worth of scanning.
		if (batch->m_treeMode == B4_SQ_TREE_AUTO)
		{
			const double n = (double)hs.numBodies;
			const double scanned = 1.5 * n * (double)(batch->m_queryCount - 1) + 400.0 * (double)batch->m_bodyTests;
			if (hs.numBodies < 64 || scanned < 110.0 * n)
				return nullptr;
		}
		if (!batch->m_tree)
			batch->m_tree = new b4_SpatialQueryTree();
		buildTree(*batch->m_tree, hs.aabbs, hs.numAabbs, hs.numBodies);
	}
	return batch->m_tree;
}

inline bool aabbOverlapsBox(const b4_Aabb& ab, const b4_Vector3& qMin, const b4_Vector3& qMax)
{
	//	(the exact test of the scan path, so both paths keep the same candidates)
	return !(ab.m_maxVec.x < qMin.x || ab.m_minVec.x > qMax.x || ab.m_maxVec.y < qMin.y || ab.m_minVec.y > qMax.y ||
			 ab.m_maxVec.z < qMin.z || ab.m_minVec.z > qMax.z);
}

inline void siftDown(int* a, int root, int n)
{
	for (;;)
	{
		int c = 2 * root + 1;
		if (c >= n)
			return;
		if (c + 1 < n && a[c + 1] > a[c])
			++c;
		if (a[root] >= a[c])
			return;
		const int t = a[root];
		a[root] = a[c];
		a[c] = t;
		root = c;
	}
}

void sortInts(int* a, int n)
{
	//	(candidate lists are short: insertion sort, with a heap sort above 32 entries)
	if (n <= 32)
	{
		for (int i = 1; i < n; ++i)
		{
			const int v = a[i];
			int j = i - 1;
			while (j >= 0 && a[j] > v)
			{
				a[j + 1] = a[j];
				--j;
			}
			a[j + 1] = v;
		}
		return;
	}
	for (int start = n / 2 - 1; start >= 0; --start)
		siftDown(a, start, n);
	for (int end = n - 1; end > 0; --end)
	{
		const int t = a[0];
		a[0] = a[end];
		a[end] = t;
		siftDown(a, 0, end);
	}
}

//	Bodies whose world AABB overlaps [qMin, qMax], ascending (the order the scan path visits them in).
void treeOverlapCandidates(const b4_SpatialQueryTree& tree, const HostStateView& hs, const b4_Vector3& qMin,
						   const b4_Vector3& qMax, b4_Array<int>& out)
{
	out.clear();
	long long visits = 0;
	for (size_t u = 0; u < tree.unbounded.size(); ++u)
	{
		const int i = tree.unbounded[u];
		if (i >= hs.numAabbs || aabbOverlapsBox(hs.aabbs[i], qMin, qMax))
			out.push_back(i);
	}
	if (!tree.nodes.empty())
	{
		int stack[kTreeStackSize];
		int sp = 0;
		stack[sp++] = 0;
		const b4_SpatialQueryTree::Node* nodes = tree.nodes.data();
		while (sp > 0)
		{
			const b4_SpatialQueryTree::Node& node = nodes[stack[--sp]];
			++visits;
			if (node.mx[0] < qMin.x || node.mn[0] > qMax.x || node.mx[1] < qMin.y || node.mn[1] > qMax.y ||
				node.mx[2] < qMin.z || node.mn[2] > qMax.z)
				continue;
			if (node.count > 0)
			{
				for (int s = node.first; s < node.first + node.count; ++s)
					if (aabbOverlapsBox(tree.itemBoxes[(size_t)s], qMin, qMax))
						out.push_back(tree.items[(size_t)s]);
			}
			else
			{
				stack[sp++] = node.first + 1;
				stack[sp++] = node.first;
			}
		}
	}
	sortInts(out.data(), (int)out.size());
	if (hs.batch)
		hs.batch->m_nodeVisits += visits;
}

//	Entry fraction of the ray c + d*t, t in [0, tMax], into [lo - e, hi + e]; false if it misses. Branchless: cpe = c + e,
//	cme = c - e, inv = 1/d with a still axis given a huge inverse (its slab then bounds nothing when the ray is inside
//	it, and everything when outside).
inline bool sweptBoxEntry(const float lo[3], const float hi[3], const float cpe[3], const float cme[3], const float inv[3],
						  float tMax, float& tEntry)
{
	float t0 = 0.f, t1 = tMax;
	for (int k = 0; k < 3; ++k)
	{
		const float a = (lo[k] - cpe[k]) * inv[k], b = (hi[k] - cme[k]) * inv[k];
		const float mn = a < b ? a : b, mx = a < b ? b : a;
		t0 = mn > t0 ? mn : t0;
		t1 = mx < t1 ? mx : t1;
	}
	tEntry = t0;
	return t0 <= t1;
}

void computeProxyAabb(const ConvexProxy& q, b4_Vector3& outMin, b4_Vector3& outMax)
{
	const b4_Vector3 px = q.support(b4_MakeVector3(1.f, 0.f, 0.f));
	const b4_Vector3 nx = q.support(b4_MakeVector3(-1.f, 0.f, 0.f));
	const b4_Vector3 py = q.support(b4_MakeVector3(0.f, 1.f, 0.f));
	const b4_Vector3 ny = q.support(b4_MakeVector3(0.f, -1.f, 0.f));
	const b4_Vector3 pz = q.support(b4_MakeVector3(0.f, 0.f, 1.f));
	const b4_Vector3 nz = q.support(b4_MakeVector3(0.f, 0.f, -1.f));
	outMin = b4_MakeVector3(nx.x, ny.y, nz.z);
	outMax = b4_MakeVector3(px.x, py.y, pz.z);
}

// Evaluate overlap between query ConvexProxy Q and body collidable `col` (handles sphere, capsule,
// convex hull, plane, compound, and quantized-BVH concave triangle mesh).
bool overlapProxyVsCollidable(const ConvexProxy& Q, const b4_Collidable& col, const b4_Collidable* allCols, int numCols,
							  const b4_GpuNarrowPhaseInternalDataCUDA* np, const b4_Vector3& bPos,
							  const b4_Quaternion& bOrn, float& outPen, b4_Vector3& outPoint, b4_Vector3& outNormal,
							  int& outTriIndex, int depth = 0)
{
	outTriIndex = -1;
	if (col.m_shapeType == B4_CU_SHAPE_PLANE && np && col.m_shapeIndex >= 0 &&
		col.m_shapeIndex < np->m_convexFaces.size())
	{
		const b4_GpuFace& face = np->m_convexFaces[col.m_shapeIndex];
		const b4_Vector3 nLocal = b4_MakeVector3(face.m_plane.x, face.m_plane.y, face.m_plane.z);
		const b4_Vector3 nWorld = quatRotateVec(bOrn, nLocal);
		const b4_Vector3 pDeep = Q.support(-nWorld);
		const float planeDist = nWorld.dot(pDeep - bPos) + face.m_plane.w;
		if (planeDist < 0.f)
		{
			outPen = -planeDist;
			outNormal = nWorld;
			outPoint = pDeep - nWorld * planeDist;
			return true;
		}
		return false;
	}

	if (col.m_shapeType == B4_CU_SHAPE_SPHERE || col.m_shapeType == B4_CU_SHAPE_CAPSULE ||
		col.m_shapeType == B4_CU_SHAPE_CONVEX_HULL)
	{
		ConvexProxy B;
		B.pos = bPos;
		B.orn = bOrn;
		B.invOrn = bOrn.inverse();
		if (col.m_shapeType == B4_CU_SHAPE_SPHERE)
		{
			B.kind = QS_SPHERE;
			B.radius = col.m_radius;
		}
		else if (col.m_shapeType == B4_CU_SHAPE_CAPSULE)
		{
			B.kind = QS_CAPSULE;
			B.radius = col.m_radius;
			const b4_Vector3 ax = quatRotateVec(bOrn, b4_MakeVector3(0.f, 0.f, col.m_height));
			B.tri[0] = -ax;
			B.tri[1] = ax;
		}
		else
		{
			if (!np || col.m_shapeIndex < 0 || col.m_shapeIndex >= np->m_convexPolyhedra.size())
				return false;
			const b4_ConvexPolyhedronData& poly = np->m_convexPolyhedra[col.m_shapeIndex];
			if (poly.m_numVertices <= 0)
				return false;
			B.kind = QS_CONVEX;
			B.hullVerts = &np->m_convexVertices[poly.m_vertexOffset];
			B.numVerts = poly.m_numVertices;
		}
		const GjkResult r = gjkDistance(Q, B);
		if (r.overlap)
		{
			outPen = -r.distance;
			outPoint = r.pointB;
			outNormal = r.normal;
			return true;
		}
		return false;
	}

	if (col.m_shapeType == B4_CU_SHAPE_COMPOUND_OF_CONVEX_HULLS && np && depth < 2)
	{
		bool hit = false;
		float bestPen = -1.f;
		const int first = col.m_shapeIndex;
		const int count = col.m_numChildShapes;
		for (int c = 0; c < count && (first + c) < np->m_cpuChildShapes.size(); ++c)
		{
			const b4_GpuChildShape& ch = np->m_cpuChildShapes[first + c];
			if (ch.m_shapeIndex < 0 || ch.m_shapeIndex >= numCols)
				continue;
			const b4_Vector3 chPos = bPos + quatRotateVec(bOrn, vecFromFloat4(ch.m_childPosition));
			const b4_Quaternion chOrn = bOrn * ch.m_childOrientation;
			float pen = 0.f;
			b4_Vector3 pt, nrm;
			int tri = -1;
			if (overlapProxyVsCollidable(Q, allCols[ch.m_shapeIndex], allCols, numCols, np, chPos, chOrn, pen, pt, nrm,
										 tri, depth + 1) &&
				pen > bestPen)
			{
				bestPen = pen;
				outPen = pen;
				outPoint = pt;
				outNormal = nrm;
				outTriIndex = tri;
				hit = true;
			}
		}
		return hit;
	}

	if (col.m_shapeType == B4_CU_SHAPE_CONCAVE_TRIMESH && np && col.m_shapeIndex >= 0 &&
		col.m_shapeIndex < np->m_convexPolyhedra.size() && col.m_numChildShapes >= 0 &&
		col.m_numChildShapes < np->m_bvhInfoCPU.size())
	{
		const b4_BvhInfo& bvhInfo = np->m_bvhInfoCPU[col.m_numChildShapes];
		if (bvhInfo.m_numNodes <= 0 || bvhInfo.m_nodeOffset + bvhInfo.m_numNodes > np->m_treeNodesCPU.size())
			return false;

		b4_Vector3 wMin, wMax;
		computeProxyAabb(Q, wMin, wMax);
		// Transform query AABB to mesh local space
		const b4_Quaternion invOrn = bOrn.inverse();
		b4_Vector3 lMin = b4_MakeVector3(1e30f, 1e30f, 1e30f);
		b4_Vector3 lMax = b4_MakeVector3(-1e30f, -1e30f, -1e30f);
		for (int ix = 0; ix < 2; ++ix)
			for (int iy = 0; iy < 2; ++iy)
				for (int iz = 0; iz < 2; ++iz)
				{
					const b4_Vector3 corner = b4_MakeVector3(ix ? wMax.x : wMin.x, iy ? wMax.y : wMin.y, iz ? wMax.z : wMin.z);
					const b4_Vector3 lc = quatRotateVec(invOrn, corner - bPos);
					if (lc.x < lMin.x) lMin.x = lc.x;
					if (lc.y < lMin.y) lMin.y = lc.y;
					if (lc.z < lMin.z) lMin.z = lc.z;
					if (lc.x > lMax.x) lMax.x = lc.x;
					if (lc.y > lMax.y) lMax.y = lc.y;
					if (lc.z > lMax.z) lMax.z = lc.z;
				}

		unsigned short qMin[3], qMax[3];
		quantizePoint(qMin, lMin, vecFromFloat4(bvhInfo.m_aabbMin), vecFromFloat4(bvhInfo.m_aabbMax),
					  vecFromFloat4(bvhInfo.m_quantization), false);
		quantizePoint(qMax, lMax, vecFromFloat4(bvhInfo.m_aabbMin), vecFromFloat4(bvhInfo.m_aabbMax),
					  vecFromFloat4(bvhInfo.m_quantization), true);

		const b4_QuantizedBvhNode* nodes = &np->m_treeNodesCPU[bvhInfo.m_nodeOffset];
		const int numNodes = bvhInfo.m_numNodes;
		const b4_ConvexPolyhedronData& poly = np->m_convexPolyhedra[col.m_shapeIndex];

		bool hit = false;
		float bestPen = -1.f;
		int curIndex = 0;
		while (curIndex < numNodes)
		{
			const b4_QuantizedBvhNode& node = nodes[curIndex];
			const bool overlap = quantizedAabbOverlap(qMin, qMax, node.m_quantizedAabbMin, node.m_quantizedAabbMax);
			const bool isLeaf = node.isLeafNode();
			if (isLeaf && overlap)
			{
				const int triIdx = node.getTriangleIndex();
				if (triIdx >= 0 && triIdx < poly.m_numFaces)
				{
					const b4_GpuFace& face = np->m_convexFaces[poly.m_faceOffset + triIdx];
					const int idxOff = face.m_indexOffset;
					const b4_Vector3 v0 = bPos + quatRotateVec(bOrn, vecFromFloat4(np->m_convexVertices[poly.m_vertexOffset + np->m_convexIndices[idxOff + 0]]));
					const b4_Vector3 v1 = bPos + quatRotateVec(bOrn, vecFromFloat4(np->m_convexVertices[poly.m_vertexOffset + np->m_convexIndices[idxOff + 1]]));
					const b4_Vector3 v2 = bPos + quatRotateVec(bOrn, vecFromFloat4(np->m_convexVertices[poly.m_vertexOffset + np->m_convexIndices[idxOff + 2]]));

					ConvexProxy T;
					T.kind = QS_TRIANGLE;
					T.tri[0] = v0;
					T.tri[1] = v1;
					T.tri[2] = v2;
					const GjkResult r = gjkDistance(Q, T);
					if (r.overlap && -r.distance > bestPen)
					{
						bestPen = -r.distance;
						outPen = bestPen;
						outPoint = r.pointB;
						outNormal = r.normal;
						outTriIndex = triIdx;
						hit = true;
					}
				}
			}
			if (overlap || isLeaf)
				++curIndex;
			else
				curIndex += node.getEscapeIndex();
		}
		return hit;
	}

	return false;
}

// Sweep convex proxy Q along `displacement` against body collidable `col`
bool sweepProxyVsCollidable(const ConvexProxy& Q, const b4_Vector3& displacement, const b4_Collidable& col,
							const b4_Collidable* allCols, int numCols, const b4_GpuNarrowPhaseInternalDataCUDA* np,
							const b4_Vector3& bPos, const b4_Quaternion& bOrn, float maxFraction, float& outFraction,
							b4_Vector3& outPoint, b4_Vector3& outNormal, int& outTriIndex, int depth = 0)
{
	outTriIndex = -1;
	if (col.m_shapeType == B4_CU_SHAPE_PLANE && np && col.m_shapeIndex >= 0 &&
		col.m_shapeIndex < np->m_convexFaces.size())
	{
		const b4_GpuFace& face = np->m_convexFaces[col.m_shapeIndex];
		const b4_Vector3 nWorld = quatRotateVec(bOrn, b4_MakeVector3(face.m_plane.x, face.m_plane.y, face.m_plane.z));
		const b4_Vector3 pDeep = Q.support(-nWorld);
		const float d0 = nWorld.dot(pDeep - bPos) + face.m_plane.w;
		if (d0 <= 0.f)
		{
			outFraction = 0.f;
			outPoint = pDeep - nWorld * d0;
			outNormal = nWorld;
			return true;
		}
		const float denom = nWorld.dot(displacement);
		if (denom < -1e-6f)
		{
			const float t = -d0 / denom;
			if (t >= 0.f && t <= maxFraction)
			{
				outFraction = t;
				outPoint = pDeep + displacement * t;
				outNormal = nWorld;
				return true;
			}
		}
		return false;
	}

	if (col.m_shapeType == B4_CU_SHAPE_SPHERE || col.m_shapeType == B4_CU_SHAPE_CAPSULE ||
		col.m_shapeType == B4_CU_SHAPE_CONVEX_HULL)
	{
		ConvexProxy B;
		B.pos = bPos;
		B.orn = bOrn;
		B.invOrn = bOrn.inverse();
		if (col.m_shapeType == B4_CU_SHAPE_SPHERE)
		{
			B.kind = QS_SPHERE;
			B.radius = col.m_radius;
		}
		else if (col.m_shapeType == B4_CU_SHAPE_CAPSULE)
		{
			B.kind = QS_CAPSULE;
			B.radius = col.m_radius;
			const b4_Vector3 ax = quatRotateVec(bOrn, b4_MakeVector3(0.f, 0.f, col.m_height));
			B.tri[0] = -ax;
			B.tri[1] = ax;
		}
		else
		{
			if (!np || col.m_shapeIndex < 0 || col.m_shapeIndex >= np->m_convexPolyhedra.size())
				return false;
			const b4_ConvexPolyhedronData& poly = np->m_convexPolyhedra[col.m_shapeIndex];
			if (poly.m_numVertices <= 0)
				return false;
			B.kind = QS_CONVEX;
			B.hullVerts = &np->m_convexVertices[poly.m_vertexOffset];
			B.numVerts = poly.m_numVertices;
		}
		return sweepPair(Q, B, displacement, maxFraction, outFraction, outPoint, outNormal);
	}

	if (col.m_shapeType == B4_CU_SHAPE_COMPOUND_OF_CONVEX_HULLS && np && depth < 2)
	{
		bool hit = false;
		float bestT = maxFraction;
		const int first = col.m_shapeIndex;
		const int count = col.m_numChildShapes;
		for (int c = 0; c < count && (first + c) < np->m_cpuChildShapes.size(); ++c)
		{
			const b4_GpuChildShape& ch = np->m_cpuChildShapes[first + c];
			if (ch.m_shapeIndex < 0 || ch.m_shapeIndex >= numCols)
				continue;
			const b4_Vector3 chPos = bPos + quatRotateVec(bOrn, vecFromFloat4(ch.m_childPosition));
			const b4_Quaternion chOrn = bOrn * ch.m_childOrientation;
			float t = bestT;
			b4_Vector3 pt, nrm;
			int tri = -1;
			if (sweepProxyVsCollidable(Q, displacement, allCols[ch.m_shapeIndex], allCols, numCols, np, chPos, chOrn,
									   bestT, t, pt, nrm, tri, depth + 1) &&
				t < bestT)
			{
				bestT = t;
				outFraction = t;
				outPoint = pt;
				outNormal = nrm;
				outTriIndex = tri;
				hit = true;
			}
		}
		return hit;
	}

	if (col.m_shapeType == B4_CU_SHAPE_CONCAVE_TRIMESH && np && col.m_shapeIndex >= 0 &&
		col.m_shapeIndex < np->m_convexPolyhedra.size() && col.m_numChildShapes >= 0 &&
		col.m_numChildShapes < np->m_bvhInfoCPU.size())
	{
		const b4_BvhInfo& bvhInfo = np->m_bvhInfoCPU[col.m_numChildShapes];
		if (bvhInfo.m_numNodes <= 0 || bvhInfo.m_nodeOffset + bvhInfo.m_numNodes > np->m_treeNodesCPU.size())
			return false;

		b4_Vector3 sMin, sMax;
		computeProxyAabb(Q, sMin, sMax);
		const b4_Vector3 eMin = sMin + displacement * maxFraction;
		const b4_Vector3 eMax = sMax + displacement * maxFraction;
		const b4_Vector3 wMin = b4_MakeVector3(sMin.x < eMin.x ? sMin.x : eMin.x, sMin.y < eMin.y ? sMin.y : eMin.y,
											   sMin.z < eMin.z ? sMin.z : eMin.z);
		const b4_Vector3 wMax = b4_MakeVector3(sMax.x > eMax.x ? sMax.x : eMax.x, sMax.y > eMax.y ? sMax.y : eMax.y,
											   sMax.z > eMax.z ? sMax.z : eMax.z);

		const b4_Quaternion invOrn = bOrn.inverse();
		b4_Vector3 lMin = b4_MakeVector3(1e30f, 1e30f, 1e30f);
		b4_Vector3 lMax = b4_MakeVector3(-1e30f, -1e30f, -1e30f);
		for (int ix = 0; ix < 2; ++ix)
			for (int iy = 0; iy < 2; ++iy)
				for (int iz = 0; iz < 2; ++iz)
				{
					const b4_Vector3 corner = b4_MakeVector3(ix ? wMax.x : wMin.x, iy ? wMax.y : wMin.y, iz ? wMax.z : wMin.z);
					const b4_Vector3 lc = quatRotateVec(invOrn, corner - bPos);
					if (lc.x < lMin.x) lMin.x = lc.x;
					if (lc.y < lMin.y) lMin.y = lc.y;
					if (lc.z < lMin.z) lMin.z = lc.z;
					if (lc.x > lMax.x) lMax.x = lc.x;
					if (lc.y > lMax.y) lMax.y = lc.y;
					if (lc.z > lMax.z) lMax.z = lc.z;
				}

		unsigned short qMin[3], qMax[3];
		quantizePoint(qMin, lMin, vecFromFloat4(bvhInfo.m_aabbMin), vecFromFloat4(bvhInfo.m_aabbMax),
					  vecFromFloat4(bvhInfo.m_quantization), false);
		quantizePoint(qMax, lMax, vecFromFloat4(bvhInfo.m_aabbMin), vecFromFloat4(bvhInfo.m_aabbMax),
					  vecFromFloat4(bvhInfo.m_quantization), true);

		const b4_QuantizedBvhNode* nodes = &np->m_treeNodesCPU[bvhInfo.m_nodeOffset];
		const int numNodes = bvhInfo.m_numNodes;
		const b4_ConvexPolyhedronData& poly = np->m_convexPolyhedra[col.m_shapeIndex];

		bool hit = false;
		float bestT = maxFraction;
		int curIndex = 0;
		while (curIndex < numNodes)
		{
			const b4_QuantizedBvhNode& node = nodes[curIndex];
			const bool overlap = quantizedAabbOverlap(qMin, qMax, node.m_quantizedAabbMin, node.m_quantizedAabbMax);
			const bool isLeaf = node.isLeafNode();
			if (isLeaf && overlap)
			{
				const int triIdx = node.getTriangleIndex();
				if (triIdx >= 0 && triIdx < poly.m_numFaces)
				{
					const b4_GpuFace& face = np->m_convexFaces[poly.m_faceOffset + triIdx];
					const int idxOff = face.m_indexOffset;
					ConvexProxy T;
					T.kind = QS_TRIANGLE;
					T.tri[0] = bPos + quatRotateVec(bOrn, vecFromFloat4(np->m_convexVertices[poly.m_vertexOffset + np->m_convexIndices[idxOff + 0]]));
					T.tri[1] = bPos + quatRotateVec(bOrn, vecFromFloat4(np->m_convexVertices[poly.m_vertexOffset + np->m_convexIndices[idxOff + 1]]));
					T.tri[2] = bPos + quatRotateVec(bOrn, vecFromFloat4(np->m_convexVertices[poly.m_vertexOffset + np->m_convexIndices[idxOff + 2]]));
					float t = bestT;
					b4_Vector3 pt, nrm;
					if (sweepPair(Q, T, displacement, bestT, t, pt, nrm) && t < bestT)
					{
						bestT = t;
						outFraction = t;
						outPoint = pt;
						outNormal = nrm;
						outTriIndex = triIdx;
						hit = true;
					}
				}
			}
			if (overlap || isLeaf)
				++curIndex;
			else
				curIndex += node.getEscapeIndex();
		}
		return hit;
	}

	return false;
}

int runOverlapProxy(b4_GpuRigidBodyPipelineCUDA& pipeline, const ConvexProxy& Q, unsigned int collisionMask,
					b4_Array<b4_OverlapContact>& outContacts, int ignoreBody, b4_QueryFilterFn filterFn,
					void* filterUser)
{
	outContacts.clear();
	b4_Array<b4_RigidBodyData> bodyScratch;
	b4_Array<b4_Aabb> aabbScratch;
	b4_Array<b4_BodyProperties> propScratch;
	const HostStateView hs = hostState(pipeline, bodyScratch, aabbScratch, propScratch);

	const b4_GpuNarrowPhaseInternalDataCUDA* np = pipeline.getNarrowphase()->getInternalData();
	const b4_Collidable* cols = pipeline.getNarrowphase()->getCollidablesCpu();
	const int numCols = np ? np->m_collidablesCPU.size() : 0;

	b4_Vector3 qMin, qMax;
	computeProxyAabb(Q, qMin, qMax);

	//	Candidates: the tree's bodies overlapping the query AABB in ascending order, or every body (scan).
	b4_SpatialQueryTree* tree = activeTree(hs);
	if (tree)
		treeOverlapCandidates(*tree, hs, qMin, qMax, tree->scratch);
	const int n = tree ? (int)tree->scratch.size() : hs.numBodies;
	long long tests = 0;
	for (int c = 0; c < n; ++c)
	{
		const int i = tree ? tree->scratch[(size_t)c] : c;
		if (!bodyPassesFilter(i, collisionMask, hs.props, hs.numProps, ignoreBody,
							  filterFn, filterUser))
			continue;
		if (!tree && i < hs.numAabbs && !aabbOverlapsBox(hs.aabbs[i], qMin, qMax))
			continue;
		const b4_RigidBodyData& b = hs.bodies[i];
		if (b.m_collidableIdx < 0 || b.m_collidableIdx >= numCols)
			continue;
		float pen = 0.f;
		b4_Vector3 pt, nrm;
		int tri = -1;
		++tests;
		if (overlapProxyVsCollidable(Q, cols[b.m_collidableIdx], cols, numCols, np, vecFromFloat4(b.m_pos), b.m_quat,
									 pen, pt, nrm, tri))
		{
			b4_OverlapContact oc;
			oc.m_bodyIndex = i;
			oc.m_triangleIndex = tri;
			oc.m_penetration = pen;
			oc.m_point = pt;
			oc.m_normal = nrm;
			outContacts.push_back(oc);
		}
	}
	if (hs.batch)
		hs.batch->m_bodyTests += tests;
	return (int)outContacts.size();
}

//	One shape cast: the closest hit over the candidate bodies, ties going to the lowest body index (the scan's
//	answer, whatever order the tree visits bodies in).
struct CastSearch
{
	const ConvexProxy* Q;
	b4_Vector3 displacement;
	unsigned int collisionMask;
	int ignoreBody;
	b4_QueryFilterFn filterFn;
	void* filterUser;
	const HostStateView* hs;
	const b4_GpuNarrowPhaseInternalDataCUDA* np;
	const b4_Collidable* cols;
	int numCols;
	b4_Vector3 sweepMin, sweepMax;
	b4_ShapeCastHit* hit;
	long long tests = 0;

	void test(int i, bool anyOrder)
	{
		if (!bodyPassesFilter(i, collisionMask, hs->props, hs->numProps, ignoreBody, filterFn, filterUser))
			return;
		if (i < hs->numAabbs && !aabbOverlapsBox(hs->aabbs[i], sweepMin, sweepMax))
			return;
		const b4_RigidBodyData& b = hs->bodies[i];
		if (b.m_collidableIdx < 0 || b.m_collidableIdx >= numCols)
			return;
		//	Out of index order a body that ties the best fraction must still report it (compounds and meshes keep
		//	only children strictly below their max fraction), so the bound goes one ulp up.
		const float best = hit->m_fraction;
		const float maxFraction = (anyOrder && hit->m_bodyIndex >= 0) ? nextafterf(best, 2.f) : best;
		float t = maxFraction;
		b4_Vector3 pt, nrm;
		int tri = -1;
		++tests;
		if (!sweepProxyVsCollidable(*Q, displacement, cols[b.m_collidableIdx], cols, numCols, np, vecFromFloat4(b.m_pos),
									b.m_quat, maxFraction, t, pt, nrm, tri))
			return;
		if (!(t < best || (anyOrder && t == best && hit->m_bodyIndex >= 0 && i < hit->m_bodyIndex)))
			return;
		hit->m_bodyIndex = i;
		hit->m_triangleIndex = tri;
		hit->m_fraction = t;
		hit->m_point = pt;
		hit->m_normal = nrm;
	}
};

bool runCastProxy(b4_GpuRigidBodyPipelineCUDA& pipeline, const ConvexProxy& Q, const b4_Vector3& displacement,
				  unsigned int collisionMask, b4_ShapeCastHit& outHit, int ignoreBody, b4_QueryFilterFn filterFn,
				  void* filterUser)
{
	outHit = b4_ShapeCastHit{};
	b4_Array<b4_RigidBodyData> bodyScratch;
	b4_Array<b4_Aabb> aabbScratch;
	b4_Array<b4_BodyProperties> propScratch;
	const HostStateView hs = hostState(pipeline, bodyScratch, aabbScratch, propScratch);
	t_castMethod = hs.batch ? hs.batch->m_castMethod : defaultCastMethod();
	t_castShape = &Q;
	toCastProxy(Q, Q.center(), t_castShapeProxy);

	const b4_GpuNarrowPhaseInternalDataCUDA* np = pipeline.getNarrowphase()->getInternalData();

	b4_Vector3 sMin, sMax;
	computeProxyAabb(Q, sMin, sMax);
	const b4_Vector3 eMin = sMin + displacement;
	const b4_Vector3 eMax = sMax + displacement;

	CastSearch cs;
	cs.Q = &Q;
	cs.displacement = displacement;
	cs.collisionMask = collisionMask;
	cs.ignoreBody = ignoreBody;
	cs.filterFn = filterFn;
	cs.filterUser = filterUser;
	cs.hs = &hs;
	cs.np = np;
	cs.cols = pipeline.getNarrowphase()->getCollidablesCpu();
	cs.numCols = np ? np->m_collidablesCPU.size() : 0;
	cs.sweepMin = b4_MakeVector3(sMin.x < eMin.x ? sMin.x : eMin.x, sMin.y < eMin.y ? sMin.y : eMin.y,
								 sMin.z < eMin.z ? sMin.z : eMin.z);
	cs.sweepMax = b4_MakeVector3(sMax.x > eMax.x ? sMax.x : eMax.x, sMax.y > eMax.y ? sMax.y : eMax.y,
								 sMax.z > eMax.z ? sMax.z : eMax.z);
	cs.hit = &outHit;

	b4_SpatialQueryTree* tree = activeTree(hs);
	if (!tree)
	{
		for (int i = 0; i < hs.numBodies; ++i)
			cs.test(i, false);
	}
	else
	{
		for (size_t u = 0; u < tree->unbounded.size(); ++u)
			cs.test(tree->unbounded[u], true);

		//	The cast shape's start AABB swept as a ray c + d*t through node boxes widened by its half extents
		//	(follows Bullet 2's btDbvtBroadphase::rayTest with aabbMin/aabbMax, as btCollisionWorld::convexSweepTest uses it;
		//	optimizations informed by Box3D's b3DynamicTree_BoxCast and Jolt's QuadTree::CastAABox), padded by more than the 1e-3 m contact
		//	tolerance of the GJK sweep and float rounding, nearest child first, cut short at the best hit.
		float c[3], e[3], d[3], inv[3];
		const float sMinA[3] = {sMin.x, sMin.y, sMin.z}, sMaxA[3] = {sMax.x, sMax.y, sMax.z};
		const float dA[3] = {displacement.x, displacement.y, displacement.z};
		float scale = 0.f;
		for (int k = 0; k < 3; ++k)
		{
			c[k] = 0.5f * (sMinA[k] + sMaxA[k]);
			e[k] = 0.5f * (sMaxA[k] - sMinA[k]);
			d[k] = dA[k];
			inv[k] = 1.f / (fabsf(d[k]) > 1e-30f ? d[k] : 1e-30f);
			scale = fmaxf(scale, fmaxf(fabsf(c[k]), fmaxf(e[k], fabsf(d[k]))));
		}
		const float pad = 2e-3f + 1e-5f * scale;
		float cpe[3], cme[3];
		for (int k = 0; k < 3; ++k)
		{
			e[k] += pad;
			cpe[k] = c[k] + e[k];
			cme[k] = c[k] - e[k];
		}

		struct Entry
		{
			int node;
			float t;
		};
		Entry stack[kTreeStackSize];
		int sp = 0;
		long long visits = 0;
		const b4_SpatialQueryTree::Node* nodes = tree->nodes.data();
		float t0 = 0.f;
		if (!tree->nodes.empty() && sweptBoxEntry(nodes[0].mn, nodes[0].mx, cpe, cme, inv, outHit.m_fraction, t0))
			stack[sp++] = Entry{0, t0};
		while (sp > 0)
		{
			const Entry en = stack[--sp];
			if (en.t > outHit.m_fraction)
				continue;
			const b4_SpatialQueryTree::Node& node = nodes[en.node];
			++visits;
			if (node.count > 0)
			{
				//	(all of a leaf's boxes at once, from struct-of-arrays copies: the loop vectorizes)
				float entry[kTreeLeafSize], exitT[kTreeLeafSize];
				const int first = node.first, cnt = node.count;
				const float* sx[6] = {tree->itemBox[0].data() + first, tree->itemBox[1].data() + first,
									  tree->itemBox[2].data() + first, tree->itemBox[3].data() + first,
									  tree->itemBox[4].data() + first, tree->itemBox[5].data() + first};
				const float tMaxLeaf = outHit.m_fraction;
				for (int j = 0; j < kTreeLeafSize; ++j)
				{
					float t0j = 0.f, t1j = tMaxLeaf;
					for (int k = 0; k < 3; ++k)
					{
						const float lo = j < cnt ? sx[k][j] : 1e30f, hi = j < cnt ? sx[3 + k][j] : -1e30f;
						const float a = (lo - cpe[k]) * inv[k], b = (hi - cme[k]) * inv[k];
						const float mn = a < b ? a : b, mx = a < b ? b : a;
						t0j = mn > t0j ? mn : t0j;
						t1j = mx < t1j ? mx : t1j;
					}
					entry[j] = t0j;
					exitT[j] = t1j;
				}
				for (int j = 0; j < cnt; ++j)
					if (entry[j] <= exitT[j] && entry[j] <= outHit.m_fraction)
						cs.test(tree->items[(size_t)(first + j)], true);
				continue;
			}
			float ta = 0.f, tb = 0.f;
			const bool ha = sweptBoxEntry(nodes[node.first].mn, nodes[node.first].mx, cpe, cme, inv, outHit.m_fraction, ta);
			const bool hb =
				sweptBoxEntry(nodes[node.first + 1].mn, nodes[node.first + 1].mx, cpe, cme, inv, outHit.m_fraction, tb);
			//	(push the farther child first so the nearer one is walked first)
			if (ha && hb)
			{
				if (ta <= tb)
				{
					stack[sp++] = Entry{node.first + 1, tb};
					stack[sp++] = Entry{node.first, ta};
				}
				else
				{
					stack[sp++] = Entry{node.first, ta};
					stack[sp++] = Entry{node.first + 1, tb};
				}
			}
			else if (ha)
				stack[sp++] = Entry{node.first, ta};
			else if (hb)
				stack[sp++] = Entry{node.first + 1, tb};
		}
		if (hs.batch)
			hs.batch->m_nodeVisits += visits;
	}
	if (hs.batch)
		hs.batch->m_bodyTests += cs.tests;
	t_castShape = nullptr;  // (Q lives on the caller's stack)
	return outHit.m_bodyIndex >= 0;
}
}  // namespace

void b4_SpatialQuery::setDefaultCastMethod(int method)
{
	g_defaultCastMethod = method == B4_SQ_CAST_LEGACY ? B4_SQ_CAST_LEGACY : B4_SQ_CAST_GJK;
}

int b4_SpatialQuery::getDefaultCastMethod() { return defaultCastMethod(); }

int b4_SpatialQuery::overlapAabb(b4_GpuRigidBodyPipelineCUDA& pipeline, const b4_Vector3& aabbMin,
								 const b4_Vector3& aabbMax, unsigned int collisionMask, b4_Array<int>& outBodies,
								 int ignoreBody, b4_QueryFilterFn filterFn, void* filterUser)
{
	outBodies.clear();
	b4_Array<b4_RigidBodyData> bodyScratch;
	b4_Array<b4_Aabb> aabbScratch;
	b4_Array<b4_BodyProperties> propScratch;
	const HostStateView hs = hostState(pipeline, bodyScratch, aabbScratch, propScratch);

	b4_SpatialQueryTree* tree = activeTree(hs);
	if (tree)
		treeOverlapCandidates(*tree, hs, aabbMin, aabbMax, tree->scratch);
	const int n = tree ? (int)tree->scratch.size() : hs.numBodies;
	for (int c = 0; c < n; ++c)
	{
		const int i = tree ? tree->scratch[(size_t)c] : c;
		if (!bodyPassesFilter(i, collisionMask, hs.props, hs.numProps, ignoreBody,
							  filterFn, filterUser))
			continue;
		if (!tree && i < hs.numAabbs && !aabbOverlapsBox(hs.aabbs[i], aabbMin, aabbMax))
			continue;
		outBodies.push_back(i);
	}
	return (int)outBodies.size();
}

int b4_SpatialQuery::overlapSphere(b4_GpuRigidBodyPipelineCUDA& pipeline, const b4_Vector3& center, float radius,
								   unsigned int collisionMask, b4_Array<b4_OverlapContact>& outContacts, int ignoreBody,
								   b4_QueryFilterFn filterFn, void* filterUser)
{
	ConvexProxy Q;
	Q.kind = QS_SPHERE;
	Q.pos = center;
	Q.radius = radius;
	return runOverlapProxy(pipeline, Q, collisionMask, outContacts, ignoreBody, filterFn, filterUser);
}

int b4_SpatialQuery::overlapCapsule(b4_GpuRigidBodyPipelineCUDA& pipeline, const b4_Vector3& p0, const b4_Vector3& p1,
									float radius, unsigned int collisionMask, b4_Array<b4_OverlapContact>& outContacts,
									int ignoreBody, b4_QueryFilterFn filterFn, void* filterUser)
{
	ConvexProxy Q;
	Q.kind = QS_CAPSULE;
	Q.pos = b4_MakeVector3(0.f, 0.f, 0.f);
	Q.tri[0] = p0;
	Q.tri[1] = p1;
	Q.radius = radius;
	return runOverlapProxy(pipeline, Q, collisionMask, outContacts, ignoreBody, filterFn, filterUser);
}

int b4_SpatialQuery::overlapBox(b4_GpuRigidBodyPipelineCUDA& pipeline, const b4_Vector3& center,
								const b4_Quaternion& orientation, const b4_Vector3& halfExtents,
								unsigned int collisionMask, b4_Array<b4_OverlapContact>& outContacts, int ignoreBody,
								b4_QueryFilterFn filterFn, void* filterUser)
{
	ConvexProxy Q;
	Q.kind = QS_BOX;
	Q.pos = center;
	Q.orn = orientation;
	Q.invOrn = orientation.inverse();
	Q.halfExt = halfExtents;
	return runOverlapProxy(pipeline, Q, collisionMask, outContacts, ignoreBody, filterFn, filterUser);
}

int b4_SpatialQuery::overlapConvex(b4_GpuRigidBodyPipelineCUDA& pipeline, const b4_Vector3* localVertices,
								   int numVertices, const b4_Vector3& position, const b4_Quaternion& orientation,
								   unsigned int collisionMask, b4_Array<b4_OverlapContact>& outContacts, int ignoreBody,
								   b4_QueryFilterFn filterFn, void* filterUser)
{
	if (!localVertices || numVertices <= 0)
	{
		outContacts.clear();
		return 0;
	}
	ConvexProxy Q;
	Q.kind = QS_CONVEX;
	Q.pos = position;
	Q.orn = orientation;
	Q.invOrn = orientation.inverse();
	Q.verts = localVertices;
	Q.numVerts = numVertices;
	return runOverlapProxy(pipeline, Q, collisionMask, outContacts, ignoreBody, filterFn, filterUser);
}

bool b4_SpatialQuery::castSphere(b4_GpuRigidBodyPipelineCUDA& pipeline, const b4_Vector3& origin,
								 const b4_Vector3& displacement, float radius, unsigned int collisionMask,
								 b4_ShapeCastHit& outHit, int ignoreBody, b4_QueryFilterFn filterFn, void* filterUser)
{
	ConvexProxy Q;
	Q.kind = QS_SPHERE;
	Q.pos = origin;
	Q.radius = radius;
	return runCastProxy(pipeline, Q, displacement, collisionMask, outHit, ignoreBody, filterFn, filterUser);
}

bool b4_SpatialQuery::castCapsule(b4_GpuRigidBodyPipelineCUDA& pipeline, const b4_Vector3& p0, const b4_Vector3& p1,
								  const b4_Vector3& displacement, float radius, unsigned int collisionMask,
								  b4_ShapeCastHit& outHit, int ignoreBody, b4_QueryFilterFn filterFn, void* filterUser)
{
	ConvexProxy Q;
	Q.kind = QS_CAPSULE;
	Q.pos = b4_MakeVector3(0.f, 0.f, 0.f);
	Q.tri[0] = p0;
	Q.tri[1] = p1;
	Q.radius = radius;
	return runCastProxy(pipeline, Q, displacement, collisionMask, outHit, ignoreBody, filterFn, filterUser);
}

bool b4_SpatialQuery::castBox(b4_GpuRigidBodyPipelineCUDA& pipeline, const b4_Vector3& center,
							  const b4_Quaternion& orientation, const b4_Vector3& halfExtents,
							  const b4_Vector3& displacement, unsigned int collisionMask, b4_ShapeCastHit& outHit,
							  int ignoreBody, b4_QueryFilterFn filterFn, void* filterUser)
{
	ConvexProxy Q;
	Q.kind = QS_BOX;
	Q.pos = center;
	Q.orn = orientation;
	Q.invOrn = orientation.inverse();
	Q.halfExt = halfExtents;
	return runCastProxy(pipeline, Q, displacement, collisionMask, outHit, ignoreBody, filterFn, filterUser);
}

bool b4_SpatialQuery::castConvex(b4_GpuRigidBodyPipelineCUDA& pipeline, const b4_Vector3* localVertices, int numVertices,
								 const b4_Vector3& position, const b4_Quaternion& orientation,
								 const b4_Vector3& displacement, unsigned int collisionMask, b4_ShapeCastHit& outHit,
								 int ignoreBody, b4_QueryFilterFn filterFn, void* filterUser)
{
	if (!localVertices || numVertices <= 0)
	{
		outHit = b4_ShapeCastHit{};
		return false;
	}
	ConvexProxy Q;
	Q.kind = QS_CONVEX;
	Q.pos = position;
	Q.orn = orientation;
	Q.invOrn = orientation.inverse();
	Q.verts = localVertices;
	Q.numVerts = numVertices;
	return runCastProxy(pipeline, Q, displacement, collisionMask, outHit, ignoreBody, filterFn, filterUser);
}

int b4_SpatialQuery::overlapMeshTriangles(b4_GpuRigidBodyPipelineCUDA& pipeline, int bodyIndex,
										  const b4_Vector3& aabbMin, const b4_Vector3& aabbMax,
										  b4_Array<int>& outTriangleIndices)
{
	outTriangleIndices.clear();
	b4_GpuNarrowPhaseCUDA* narrowphase = pipeline.getNarrowphase();
	if (!narrowphase || bodyIndex < 0 || bodyIndex >= narrowphase->getNumRigidBodies())
		return 0;
	const b4_GpuNarrowPhaseInternalDataCUDA* np = narrowphase->getInternalData();
	const b4_Collidable* cols = narrowphase->getCollidablesCpu();
	const int numCols = np ? np->m_collidablesCPU.size() : 0;

	narrowphase->readbackAllBodiesToCpu();
	const b4_RigidBodyData& b = narrowphase->getBodiesCpu()[bodyIndex];
	if (b.m_collidableIdx < 0 || b.m_collidableIdx >= numCols)
		return 0;
	const b4_Collidable& col = cols[b.m_collidableIdx];
	if (col.m_shapeType != B4_CU_SHAPE_CONCAVE_TRIMESH || col.m_numChildShapes < 0 ||
		col.m_numChildShapes >= np->m_bvhInfoCPU.size())
		return 0;

	const b4_BvhInfo& bvhInfo = np->m_bvhInfoCPU[col.m_numChildShapes];
	if (bvhInfo.m_numNodes <= 0 || bvhInfo.m_nodeOffset + bvhInfo.m_numNodes > np->m_treeNodesCPU.size())
		return 0;

	const b4_Vector3 bPos = vecFromFloat4(b.m_pos);
	const b4_Quaternion invOrn = b.m_quat.inverse();
	b4_Vector3 lMin = b4_MakeVector3(1e30f, 1e30f, 1e30f);
	b4_Vector3 lMax = b4_MakeVector3(-1e30f, -1e30f, -1e30f);
	for (int ix = 0; ix < 2; ++ix)
		for (int iy = 0; iy < 2; ++iy)
			for (int iz = 0; iz < 2; ++iz)
			{
				const b4_Vector3 corner = b4_MakeVector3(ix ? aabbMax.x : aabbMin.x, iy ? aabbMax.y : aabbMin.y,
														 iz ? aabbMax.z : aabbMin.z);
				const b4_Vector3 lc = quatRotateVec(invOrn, corner - bPos);
				if (lc.x < lMin.x) lMin.x = lc.x;
				if (lc.y < lMin.y) lMin.y = lc.y;
				if (lc.z < lMin.z) lMin.z = lc.z;
				if (lc.x > lMax.x) lMax.x = lc.x;
				if (lc.y > lMax.y) lMax.y = lc.y;
				if (lc.z > lMax.z) lMax.z = lc.z;
			}

	unsigned short qMin[3], qMax[3];
	quantizePoint(qMin, lMin, vecFromFloat4(bvhInfo.m_aabbMin), vecFromFloat4(bvhInfo.m_aabbMax),
				  vecFromFloat4(bvhInfo.m_quantization), false);
	quantizePoint(qMax, lMax, vecFromFloat4(bvhInfo.m_aabbMin), vecFromFloat4(bvhInfo.m_aabbMax),
				  vecFromFloat4(bvhInfo.m_quantization), true);

	const b4_QuantizedBvhNode* nodes = &np->m_treeNodesCPU[bvhInfo.m_nodeOffset];
	const int numNodes = bvhInfo.m_numNodes;
	int curIndex = 0;
	while (curIndex < numNodes)
	{
		const b4_QuantizedBvhNode& node = nodes[curIndex];
		const bool overlap = quantizedAabbOverlap(qMin, qMax, node.m_quantizedAabbMin, node.m_quantizedAabbMax);
		const bool isLeaf = node.isLeafNode();
		if (isLeaf && overlap)
		{
			outTriangleIndices.push_back(node.getTriangleIndex());
		}
		if (overlap || isLeaf)
			++curIndex;
		else
			curIndex += node.getEscapeIndex();
	}
	return (int)outTriangleIndices.size();
}

b4_SpatialQueryBatch::b4_SpatialQueryBatch(b4_GpuRigidBodyPipelineCUDA& pipeline) : m_pipeline(pipeline)
{
	if (const char* mode = getenv("B4_SQ_TREE"))
	{
		if (strcmp(mode, "never") == 0 || strcmp(mode, "0") == 0 || strcmp(mode, "scan") == 0)
			m_treeMode = B4_SQ_TREE_NEVER;
		else if (strcmp(mode, "always") == 0 || strcmp(mode, "1") == 0)
			m_treeMode = B4_SQ_TREE_ALWAYS;
	}
	m_castMethod = defaultCastMethod();
	refresh();
	m_outer = t_activeBatch;
	t_activeBatch = this;
}

b4_SpatialQueryBatch::~b4_SpatialQueryBatch()
{
	//	(scopes are strictly nested on a thread)
	if (t_activeBatch == this)
		t_activeBatch = m_outer;
	delete m_tree;
}

void b4_SpatialQueryBatch::refresh()
{
	m_bodies.clear();
	m_aabbs.clear();
	m_props.clear();
	fetchHostState(m_pipeline, m_bodies, m_aabbs, m_props);
	//	(the tree is rebuilt from the new snapshot at the next query that wants it)
	if (m_tree)
		m_tree->built = false;
	m_queryCount = 0;
}
