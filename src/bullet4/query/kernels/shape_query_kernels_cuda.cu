// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
Batched shape casts and overlaps (shape_query_kernels_cuda.h). The exact tests are the host b4_SpatialQuery's
(query/spatial_query_cuda.cpp: sweepProxyVsCollidable, overlapProxyVsCollidable, sweepPair, gjkSweepConvex,
gjkDistance) on the device's copies of the bodies and shapes, so a batch answers as the host does: the same bodies,
fractions to float rounding.

Lineage. The walk follows Bullet 2's btDbvtBroadphase::rayTest / aabbTest as btCollisionWorld::convexSweepTest uses
them; the per-body cast is the GJK ray cast of Bullet 2's btSubsimplexConvexCast (query/shape_cast.h), and the
overlap and starting-inside tests Bullet 2's GJK and EPA (btGjkPairDetector, btGjkEpa2; gjk_epa_bullet.h).
Optimizations informed by Box3D (b3DynamicTree_BoxCast, b3ShapeCast) and Jolt (QuadTree::CastAABox,
GJKClosestPoint::CastShape).
*/
#include "shape_query_kernels_cuda.h"

#include "bullet4/narrowphase/gjk/gjk_epa_bullet.h"
#include "bullet4/query/shape_cast.h"
#include "bullet4/shared/collidable.h"
#include "bullet4/shared/launch.h"

#include <math.h>

namespace b4_cuda
{
namespace
{
using b4_gjk::Quat;
using b4_gjk::Vec3;

enum
{
	QK_SPHERE = 0,
	QK_CAPSULE = 1,
	QK_BOX = 2,
	QK_CONVEX = 3,
	QK_TRIANGLE = 4,
};

//	A convex shape in the world, as the host's ConvexProxy: a capsule's tri[0..1] are its segment's ends relative to
//	pos (already rotated), a triangle's tri[] its corners, a hull's points in its own frame.
struct QProxy
{
	int kind;
	Vec3 pos;
	Quat orn;
	float radius;
	Vec3 halfExt;
	Vec3 tri[3];
	const b4_cuFloat4* hull;
	int numVerts;
};

__device__ __forceinline__ Vec3 xyz(const b4_cuFloat4& f) { return b4_gjk::makeVec3(f.x, f.y, f.z); }
__device__ __forceinline__ Quat quatOf(const b4_cuFloat4& f) { return b4_gjk::makeQuat(f.x, f.y, f.z, f.w); }

__device__ QProxy emptyProxy()
{
	QProxy p;
	p.kind = QK_SPHERE;
	p.pos = b4_gjk::zero3();
	p.orn = b4_gjk::identityQuat();
	p.radius = 0.f;
	p.halfExt = b4_gjk::zero3();
	p.tri[0] = p.tri[1] = p.tri[2] = b4_gjk::zero3();
	p.hull = nullptr;
	p.numVerts = 0;
	return p;
}

__device__ Vec3 support(const QProxy& q, Vec3 d)
{
	if (q.kind == QK_SPHERE)
	{
		const float lenSq = b4_gjk::lengthSq(d);
		if (lenSq > 1e-12f && q.radius > 0.f)
			return q.pos + d * (q.radius / sqrtf(lenSq));
		return q.pos;
	}
	if (q.kind == QK_CAPSULE)
	{
		const Vec3 base = b4_gjk::dot(d, q.tri[1] - q.tri[0]) >= 0.f ? q.tri[1] : q.tri[0];
		const float lenSq = b4_gjk::lengthSq(d);
		if (lenSq > 1e-12f && q.radius > 0.f)
			return q.pos + base + d * (q.radius / sqrtf(lenSq));
		return q.pos + base;
	}
	if (q.kind == QK_BOX)
	{
		const Vec3 l = b4_gjk::rotate(b4_gjk::conjugate(q.orn), d);
		const Vec3 s = b4_gjk::makeVec3(l.x >= 0.f ? q.halfExt.x : -q.halfExt.x, l.y >= 0.f ? q.halfExt.y : -q.halfExt.y,
										l.z >= 0.f ? q.halfExt.z : -q.halfExt.z);
		return q.pos + b4_gjk::rotate(q.orn, s);
	}
	if (q.kind == QK_TRIANGLE)
	{
		const float d0 = b4_gjk::dot(d, q.tri[0]), d1 = b4_gjk::dot(d, q.tri[1]), d2 = b4_gjk::dot(d, q.tri[2]);
		if (d0 >= d1 && d0 >= d2)
			return q.tri[0];
		return d1 >= d2 ? q.tri[1] : q.tri[2];
	}
	const Vec3 l = b4_gjk::rotate(b4_gjk::conjugate(q.orn), d);
	float bestDot = -1e30f;
	Vec3 best = b4_gjk::zero3();
	for (int i = 0; i < q.numVerts; ++i)
	{
		const Vec3 v = xyz(q.hull[i]);
		const float s = b4_gjk::dot(l, v);
		if (s > bestDot)
		{
			bestDot = s;
			best = v;
		}
	}
	return q.pos + b4_gjk::rotate(q.orn, best);
}

__device__ Vec3 center(const QProxy& q)
{
	if (q.kind == QK_CAPSULE)
		return q.pos + (q.tri[0] + q.tri[1]) * 0.5f;
	if (q.kind == QK_TRIANGLE)
		return (q.tri[0] + q.tri[1] + q.tri[2]) * (1.f / 3.f);
	return q.pos;
}

__device__ void proxyAabb(const QProxy& q, Vec3& mn, Vec3& mx)
{
	const Vec3 px = support(q, b4_gjk::makeVec3(1.f, 0.f, 0.f)), nx = support(q, b4_gjk::makeVec3(-1.f, 0.f, 0.f));
	const Vec3 py = support(q, b4_gjk::makeVec3(0.f, 1.f, 0.f)), ny = support(q, b4_gjk::makeVec3(0.f, -1.f, 0.f));
	const Vec3 pz = support(q, b4_gjk::makeVec3(0.f, 0.f, 1.f)), nz = support(q, b4_gjk::makeVec3(0.f, 0.f, -1.f));
	mn = b4_gjk::makeVec3(nx.x, ny.y, nz.z);
	mx = b4_gjk::makeVec3(px.x, py.y, pz.z);
}

//	------------------------------------------------------------------------------------------------------------------
//	Signed distance (the host's gjkDistance): Bullet's GJK + EPA on the point cores, then the radii.

struct GjkCore
{
	float4 pts[8];
	b4_gjk::Convex convex;
	float radius;
};

__device__ void buildCore(const QProxy& q, GjkCore& c)
{
	c.radius = 0.f;
	int n = 0;
	c.convex.points = c.pts;
	c.convex.position = q.pos;
	c.convex.orientation = q.orn;
	switch (q.kind)
	{
		case QK_SPHERE:
			c.pts[n++] = make_float4(0.f, 0.f, 0.f, 0.f);
			c.radius = q.radius;
			c.convex.orientation = b4_gjk::identityQuat();
			break;
		case QK_CAPSULE:
			c.pts[n++] = make_float4(q.tri[0].x, q.tri[0].y, q.tri[0].z, 0.f);
			c.pts[n++] = make_float4(q.tri[1].x, q.tri[1].y, q.tri[1].z, 0.f);
			c.radius = q.radius;
			c.convex.orientation = b4_gjk::identityQuat();
			break;
		case QK_BOX:
			for (int i = 0; i < 8; ++i)
				c.pts[n++] = make_float4((i & 1) ? q.halfExt.x : -q.halfExt.x, (i & 2) ? q.halfExt.y : -q.halfExt.y,
										 (i & 4) ? q.halfExt.z : -q.halfExt.z, 0.f);
			break;
		case QK_TRIANGLE:
			for (int i = 0; i < 3; ++i)
				c.pts[n++] = make_float4(q.tri[i].x, q.tri[i].y, q.tri[i].z, 0.f);
			c.convex.position = b4_gjk::zero3();
			c.convex.orientation = b4_gjk::identityQuat();
			break;
		default:  //	a hull: its own vertices (only their xyz are read)
			if (q.numVerts > 0)
			{
				c.convex.points = reinterpret_cast<const float4*>(q.hull);
				n = q.numVerts;
			}
			else
				c.pts[n++] = make_float4(0.f, 0.f, 0.f, 0.f);
			break;
	}
	c.convex.count = n;
}

struct GjkRes
{
	bool overlap;
	float distance;
	Vec3 pointA, pointB;
	Vec3 normal;  //	unit, from B towards A
};

__device__ GjkRes gjkDistance(const QProxy& A, const QProxy& B)
{
	GjkRes res;
	GjkCore ca, cb;
	buildCore(A, ca);
	buildCore(B, cb);
	const b4_gjk::Result r = b4_gjk::bullet::signedDistance<b4_gjk::bullet::Float32>(ca.convex, cb.convex);
	const float radii = ca.radius + cb.radius;
	Vec3 nAB = r.normal;  //	from A towards B
	const float nLenSq = b4_gjk::lengthSq(nAB);
	if (!(nLenSq > 1e-12f))
	{
		//	touching cores, or EPA without a face: the shallowest of 14 axes
		const float kDirs[14][3] = {
			{1.f, 0.f, 0.f},			{-1.f, 0.f, 0.f},			{0.f, 1.f, 0.f},			{0.f, -1.f, 0.f},
			{0.f, 0.f, 1.f},			{0.f, 0.f, -1.f},			{0.577f, 0.577f, 0.577f},	{-0.577f, 0.577f, 0.577f},
			{0.577f, -0.577f, 0.577f},	{0.577f, 0.577f, -0.577f},	{-0.577f, -0.577f, 0.577f}, {-0.577f, 0.577f, -0.577f},
			{0.577f, -0.577f, -0.577f}, {-0.577f, -0.577f, -0.577f},
		};
		float minPen = 1e30f;
		Vec3 bestN = b4_gjk::makeVec3(0.f, 1.f, 0.f);
		const Vec3 cd = center(A) - center(B);
		for (int k = 0; k < 14; ++k)
		{
			const Vec3 d = b4_gjk::makeVec3(kDirs[k][0], kDirs[k][1], kDirs[k][2]);
			const float pen = b4_gjk::dot(d, support(B, d) - support(A, -d));
			if (pen < minPen || (pen == minPen && b4_gjk::dot(d, cd) > b4_gjk::dot(bestN, cd)))
			{
				minPen = pen;
				bestN = d;
			}
		}
		res.overlap = true;
		res.normal = bestN;
		res.distance = -fmaxf(minPen, 1e-4f);
		res.pointA = r.pointA;
		res.pointB = r.pointB;
		return res;
	}
	nAB = nAB * (1.f / sqrtf(nLenSq));
	const float dist = r.distance - radii;
	res.normal = -nAB;
	res.pointA = r.pointA + nAB * ca.radius;
	res.pointB = r.pointB - nAB * cb.radius;
	res.overlap = dist < 0.f;
	res.distance = dist;
	return res;
}

//	Conservative advancement of A along disp against fixed B (the host's gjkSweepConvex): the cast for a start that
//	touches or overlaps, which keeps Bullet 4's contact normal and deepest point at fraction 0.
__device__ bool gjkSweepConvex(QProxy A, const QProxy& B, Vec3 disp, float maxFraction, float& outF, Vec3& outP,
							   Vec3& outN)
{
	const float moveLen = b4_gjk::length(disp);
	const Vec3 basePos = A.pos;
	if (moveLen <= 1e-7f)
	{
		const GjkRes r = gjkDistance(A, B);
		if (!r.overlap)
			return false;
		outF = 0.f;
		outP = r.pointB;
		outN = r.normal;
		return true;
	}
	float t = 0.f;
	for (int iter = 0; iter < 32 && t <= maxFraction; ++iter)
	{
		A.pos = basePos + disp * t;
		const GjkRes r = gjkDistance(A, B);
		if (r.overlap || r.distance <= 1e-4f)
		{
			outF = t;
			outP = r.pointB;
			outN = r.normal;
			return true;
		}
		const float closing = -b4_gjk::dot(disp, r.normal);
		if (closing <= 1e-6f)
			return false;
		const float dt = r.distance / closing;
		t += dt;
		if (dt <= 1e-6f && r.distance <= 1e-3f)
		{
			outF = t;
			outP = r.pointB;
			outN = r.normal;
			return true;
		}
	}
	return false;
}

//	------------------------------------------------------------------------------------------------------------------
//	The GJK ray cast (the host's sweepPair)

__device__ void toCastProxy(const QProxy& q, Vec3 origin, b4_cast::b4_CastProxy& out)
{
	out = b4_cast::b4_CastProxy();
	out.position = q.pos - origin;
	switch (q.kind)
	{
		case QK_SPHERE:
			out.count = 1;
			out.local[0] = b4_gjk::zero3();
			out.radius = q.radius;
			break;
		case QK_CAPSULE:
			out.count = 2;
			out.local[0] = q.tri[0];
			out.local[1] = q.tri[1];
			out.radius = q.radius;
			break;
		case QK_BOX:
			out.box = true;
			out.count = 8;
			out.halfExtents = q.halfExt;
			out.orientation = q.orn;
			break;
		case QK_TRIANGLE:
			out.count = 3;
			out.position = b4_gjk::zero3();
			for (int i = 0; i < 3; ++i)
				out.local[i] = q.tri[i] - origin;
			break;
		default:
			out.points = &q.hull[0].x;
			out.stride = 4;
			out.count = q.numVerts;
			out.orientation = q.orn;
			break;
	}
}

__device__ void toCastProxyInFrame(const QProxy& q, Vec3 framePos, Quat frameInv, b4_cast::b4_CastProxy& out)
{
	out = b4_cast::b4_CastProxy();
	out.position = b4_gjk::rotate(frameInv, q.pos - framePos);
	const Quat o = frameInv * q.orn;
	switch (q.kind)
	{
		case QK_SPHERE:
			out.count = 1;
			out.local[0] = b4_gjk::zero3();
			out.radius = q.radius;
			break;
		case QK_CAPSULE:
			out.count = 2;
			out.local[0] = b4_gjk::rotate(frameInv, q.tri[0]);
			out.local[1] = b4_gjk::rotate(frameInv, q.tri[1]);
			out.radius = q.radius;
			break;
		case QK_BOX:
			out.box = true;
			out.count = 8;
			out.halfExtents = q.halfExt;
			out.orientation = o;
			break;
		case QK_TRIANGLE:
			out.count = 3;
			out.position = b4_gjk::zero3();
			for (int i = 0; i < 3; ++i)
				out.local[i] = b4_gjk::rotate(frameInv, q.tri[i] - framePos);
			break;
		default:
			out.points = &q.hull[0].x;
			out.stride = 4;
			out.count = q.numVerts;
			out.orientation = o;
			break;
	}
}

__device__ bool sweepPair(const QProxy& A, const QProxy& B, Vec3 disp, float maxFraction, float& outF, Vec3& outP,
						  Vec3& outN)
{
	if ((A.kind == QK_CONVEX && A.numVerts <= 0) || (B.kind == QK_CONVEX && B.numVerts <= 0))
		return gjkSweepConvex(A, B, disp, maxFraction, outF, outP, outN);
	//	The frame: B's own (a body), or near A for a mesh triangle
	const bool bodyFrame = B.kind != QK_TRIANGLE;
	const Vec3 origin = bodyFrame ? B.pos : center(A);
	const Quat frameOrn = bodyFrame ? B.orn : b4_gjk::identityQuat();
	b4_cast::b4_CastProxy pa, pb;
	Vec3 d = disp;
	if (bodyFrame)
	{
		const Quat frameInv = b4_gjk::conjugate(B.orn);
		toCastProxyInFrame(A, origin, frameInv, pa);
		toCastProxyInFrame(B, B.pos, frameInv, pb);
		pb.position = b4_gjk::zero3();
		pb.orientation = b4_gjk::identityQuat();
		d = b4_gjk::rotate(frameInv, disp);
	}
	else
	{
		toCastProxy(A, origin, pa);
		toCastProxy(B, origin, pb);
	}
	b4_cast::b4_CastResult r;
	if (!b4_cast::b4_shapeCast(pa, pb, d, maxFraction, r))
		return false;
	if (r.initialOverlap)
		return gjkSweepConvex(A, B, disp, maxFraction, outF, outP, outN);
	outF = r.fraction;
	outP = origin + b4_gjk::rotate(frameOrn, r.point);
	outN = b4_gjk::rotate(frameOrn, r.normal);
	return true;
}

//	------------------------------------------------------------------------------------------------------------------
//	Bodies' shapes

//	A convex collidable (sphere, capsule, hull) posed at pos/orn; false for any other shape.
__device__ bool convexProxy(const RayCastCollidable& col, Vec3 pos, Quat orn, const RayCastWorld& w, QProxy& B)
{
	B = emptyProxy();
	B.pos = pos;
	B.orn = orn;
	if (col.m_shapeType == B4_CU_SHAPE_SPHERE)
	{
		B.kind = QK_SPHERE;
		B.radius = col.m_radius;
		return true;
	}
	if (col.m_shapeType == B4_CU_SHAPE_CAPSULE)
	{
		B.kind = QK_CAPSULE;
		B.radius = col.m_radius;
		const Vec3 ax = b4_gjk::rotate(orn, b4_gjk::makeVec3(0.f, 0.f, col.m_height));
		B.tri[0] = -ax;
		B.tri[1] = ax;
		return true;
	}
	if (col.m_shapeType == B4_CU_SHAPE_CONVEX_HULL)
	{
		if (col.m_shapeIndex < 0)
			return false;
		const RayCastConvexPolyhedron& poly = w.convexShapes[col.m_shapeIndex];
		if (poly.m_numVertices <= 0)
			return false;
		B.kind = QK_CONVEX;
		B.hull = w.meshes.vertices + poly.m_vertexOffset;
		B.numVerts = poly.m_numVertices;
		return true;
	}
	return false;
}

//	A mesh's triangle `tri` in the world
__device__ QProxy meshTriangle(const RayCastConvexPolyhedron& mesh, int tri, Vec3 pos, Quat orn, const RayCastWorld& w)
{
	QProxy T = emptyProxy();
	T.kind = QK_TRIANGLE;
	const RayCastGpuFace& face = w.faces[mesh.m_faceOffset + tri];
	const int* corner = w.meshes.indices + face.m_indexOffset;
	const b4_cuFloat4* v = w.meshes.vertices + mesh.m_vertexOffset;
	for (int k = 0; k < 3; ++k)
		T.tri[k] = pos + b4_gjk::rotate(orn, xyz(v[corner[k]]));
	return T;
}

__device__ __forceinline__ float clampf(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }

__device__ void quantizePoint(unsigned short out[3], Vec3 p, Vec3 bvhMin, Vec3 bvhMax, Vec3 quant, bool isMax)
{
	const float qx = (clampf(p.x, bvhMin.x, bvhMax.x) - bvhMin.x) * quant.x;
	const float qy = (clampf(p.y, bvhMin.y, bvhMax.y) - bvhMin.y) * quant.y;
	const float qz = (clampf(p.z, bvhMin.z, bvhMax.z) - bvhMin.z) * quant.z;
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

//	The mesh's triangles whose quantized boxes meet the world box mn..mx, in BVH order: visit(tri) returns false to
//	stop (the host's stackless escape-index walk).
template <class Visit>
__device__ void meshTriangles(const RayCastCollidable& col, Vec3 pos, Quat orn, Vec3 mn, Vec3 mx, const RayCastWorld& w,
							  Visit& visit)
{
	if (!w.meshes.nodes || col.m_shapeIndex < 0 || col.m_bvhIndex < 0)
		return;
	const RayCastBvhInfo info = w.meshes.bvhInfos[col.m_bvhIndex];
	if (info.m_numNodes <= 0)
		return;
	const RayCastConvexPolyhedron& mesh = w.convexShapes[col.m_shapeIndex];
	//	the box in the mesh's frame
	const Quat inv = b4_gjk::conjugate(orn);
	Vec3 lMin = b4_gjk::makeVec3(1e30f, 1e30f, 1e30f), lMax = b4_gjk::makeVec3(-1e30f, -1e30f, -1e30f);
	for (int ix = 0; ix < 2; ++ix)
		for (int iy = 0; iy < 2; ++iy)
			for (int iz = 0; iz < 2; ++iz)
			{
				const Vec3 c = b4_gjk::makeVec3(ix ? mx.x : mn.x, iy ? mx.y : mn.y, iz ? mx.z : mn.z);
				const Vec3 l = b4_gjk::rotate(inv, c - pos);
				lMin.x = l.x < lMin.x ? l.x : lMin.x;
				lMin.y = l.y < lMin.y ? l.y : lMin.y;
				lMin.z = l.z < lMin.z ? l.z : lMin.z;
				lMax.x = l.x > lMax.x ? l.x : lMax.x;
				lMax.y = l.y > lMax.y ? l.y : lMax.y;
				lMax.z = l.z > lMax.z ? l.z : lMax.z;
			}
	unsigned short qMin[3], qMax[3];
	quantizePoint(qMin, lMin, xyz(info.m_aabbMin), xyz(info.m_aabbMax), xyz(info.m_quantization), false);
	quantizePoint(qMax, lMax, xyz(info.m_aabbMin), xyz(info.m_aabbMax), xyz(info.m_quantization), true);
	const RayCastBvhNode* nodes = w.meshes.nodes + info.m_nodeOffset;
	int cur = 0;
	while (cur < info.m_numNodes)
	{
		const RayCastBvhNode& node = nodes[cur];
		const bool overlap = !(qMin[0] > node.m_quantizedAabbMax[0] || qMax[0] < node.m_quantizedAabbMin[0] ||
							   qMin[1] > node.m_quantizedAabbMax[1] || qMax[1] < node.m_quantizedAabbMin[1] ||
							   qMin[2] > node.m_quantizedAabbMax[2] || qMax[2] < node.m_quantizedAabbMin[2]);
		const bool isLeaf = node.m_escapeIndexOrTriangleIndex >= 0;
		if (isLeaf && overlap)
		{
			const int tri = node.m_escapeIndexOrTriangleIndex & ~(int)(0xFFFFFFFFu << (31 - 10));
			if (tri >= 0 && tri < mesh.m_numFaces && !visit(mesh, tri))
				return;
		}
		if (overlap || isLeaf)
			++cur;
		else
			cur += -node.m_escapeIndexOrTriangleIndex;
	}
}

//	------------------------------------------------------------------------------------------------------------------
//	A cast against one body (the host's sweepProxyVsCollidable)

struct CastHit
{
	float t;
	Vec3 p, n;
	int tri;
};

__device__ bool sweepPlane(const QProxy& Q, Vec3 disp, const RayCastCollidable& col, Vec3 pos, Quat orn,
						   const RayCastWorld& w, float maxFraction, CastHit& h)
{
	const b4_cuFloat4 plane = w.faces[col.m_shapeIndex].m_plane;
	const Vec3 n = b4_gjk::rotate(orn, xyz(plane));
	const Vec3 deep = support(Q, -n);
	const float d0 = b4_gjk::dot(n, deep - pos) + plane.w;
	if (d0 <= 0.f)
	{
		h.t = 0.f;
		h.p = deep - n * d0;
		h.n = n;
		return true;
	}
	const float denom = b4_gjk::dot(n, disp);
	if (denom < -1e-6f)
	{
		const float t = -d0 / denom;
		if (t >= 0.f && t <= maxFraction)
		{
			h.t = t;
			h.p = deep + disp * t;
			h.n = n;
			return true;
		}
	}
	return false;
}

//	Any shape but a compound
__device__ bool sweepLeafShape(const QProxy& Q, Vec3 disp, const RayCastCollidable& col, Vec3 pos, Quat orn,
							   const RayCastWorld& w, float maxFraction, CastHit& h)
{
	h.tri = -1;
	if (col.m_shapeType == B4_CU_SHAPE_PLANE)
		return col.m_shapeIndex >= 0 && sweepPlane(Q, disp, col, pos, orn, w, maxFraction, h);
	if (col.m_shapeType == B4_CU_SHAPE_CONCAVE_TRIMESH)
	{
		Vec3 sMin, sMax;
		proxyAabb(Q, sMin, sMax);
		const Vec3 eMin = sMin + disp * maxFraction, eMax = sMax + disp * maxFraction;
		const Vec3 mn = b4_gjk::makeVec3(sMin.x < eMin.x ? sMin.x : eMin.x, sMin.y < eMin.y ? sMin.y : eMin.y,
										 sMin.z < eMin.z ? sMin.z : eMin.z);
		const Vec3 mx = b4_gjk::makeVec3(sMax.x > eMax.x ? sMax.x : eMax.x, sMax.y > eMax.y ? sMax.y : eMax.y,
										 sMax.z > eMax.z ? sMax.z : eMax.z);
		bool hit = false;
		float best = maxFraction;
		auto visit = [&](const RayCastConvexPolyhedron& mesh, int tri) {
			const QProxy T = meshTriangle(mesh, tri, pos, orn, w);
			float t = best;
			Vec3 p, n;
			if (sweepPair(Q, T, disp, best, t, p, n) && t < best)
			{
				best = t;
				h.t = t;
				h.p = p;
				h.n = n;
				h.tri = tri;
				hit = true;
			}
			return true;
		};
		meshTriangles(col, pos, orn, mn, mx, w, visit);
		return hit;
	}
	QProxy B;
	if (!convexProxy(col, pos, orn, w, B))
		return false;
	return sweepPair(Q, B, disp, maxFraction, h.t, h.p, h.n);
}

//	A compound's children (and theirs, one level down, as the host's depth < 2), keeping only hits strictly below the
//	best so far.
__device__ bool sweepCollidable(const QProxy& Q, Vec3 disp, const RayCastCollidable& col, Vec3 pos, Quat orn,
								const RayCastWorld& w, float maxFraction, CastHit& h)
{
	if (col.m_shapeType != B4_CU_SHAPE_COMPOUND_OF_CONVEX_HULLS)
		return sweepLeafShape(Q, disp, col, pos, orn, w, maxFraction, h);
	if (!w.childShapes)
		return false;
	bool hit = false;
	float best = maxFraction;
	for (int c = 0; c < col.m_numChildShapes; ++c)
	{
		const RayCastChildShape& ch = w.childShapes[col.m_shapeIndex + c];
		if (ch.m_shapeIndex < 0)
			continue;
		const RayCastCollidable child = w.collidables[ch.m_shapeIndex];
		const Vec3 chPos = pos + b4_gjk::rotate(orn, xyz(ch.m_childPosition));
		const Quat chOrn = orn * quatOf(ch.m_childOrientation);
		if (child.m_shapeType != B4_CU_SHAPE_COMPOUND_OF_CONVEX_HULLS)
		{
			CastHit c1;
			c1.t = best;
			if (sweepLeafShape(Q, disp, child, chPos, chOrn, w, best, c1) && c1.t < best)
			{
				best = c1.t;
				h = c1;
				hit = true;
			}
			continue;
		}
		//	a compound child: its own children (the host stops there)
		float bestInner = best;
		bool innerHit = false;
		CastHit inner;
		for (int g = 0; g < child.m_numChildShapes; ++g)
		{
			const RayCastChildShape& gc = w.childShapes[child.m_shapeIndex + g];
			if (gc.m_shapeIndex < 0)
				continue;
			const RayCastCollidable grand = w.collidables[gc.m_shapeIndex];
			if (grand.m_shapeType == B4_CU_SHAPE_COMPOUND_OF_CONVEX_HULLS)
				continue;
			const Vec3 gPos = chPos + b4_gjk::rotate(chOrn, xyz(gc.m_childPosition));
			const Quat gOrn = chOrn * quatOf(gc.m_childOrientation);
			CastHit c2;
			c2.t = bestInner;
			if (sweepLeafShape(Q, disp, grand, gPos, gOrn, w, bestInner, c2) && c2.t < bestInner)
			{
				bestInner = c2.t;
				inner = c2;
				innerHit = true;
			}
		}
		if (innerHit && inner.t < best)
		{
			best = inner.t;
			h = inner;
			hit = true;
		}
	}
	return hit;
}

//	------------------------------------------------------------------------------------------------------------------
//	Overlap with one body (the host's overlapProxyVsCollidable, without the contact it also reports)

__device__ bool overlapLeafShape(const QProxy& Q, const RayCastCollidable& col, Vec3 pos, Quat orn, const RayCastWorld& w)
{
	if (col.m_shapeType == B4_CU_SHAPE_PLANE)
	{
		if (col.m_shapeIndex < 0)
			return false;
		const b4_cuFloat4 plane = w.faces[col.m_shapeIndex].m_plane;
		const Vec3 n = b4_gjk::rotate(orn, xyz(plane));
		const Vec3 deep = support(Q, -n);
		return b4_gjk::dot(n, deep - pos) + plane.w < 0.f;
	}
	if (col.m_shapeType == B4_CU_SHAPE_CONCAVE_TRIMESH)
	{
		Vec3 mn, mx;
		proxyAabb(Q, mn, mx);
		bool hit = false;
		auto visit = [&](const RayCastConvexPolyhedron& mesh, int tri) {
			if (gjkDistance(Q, meshTriangle(mesh, tri, pos, orn, w)).overlap)
				hit = true;
			return !hit;
		};
		meshTriangles(col, pos, orn, mn, mx, w, visit);
		return hit;
	}
	QProxy B;
	return convexProxy(col, pos, orn, w, B) && gjkDistance(Q, B).overlap;
}

__device__ bool overlapCollidable(const QProxy& Q, const RayCastCollidable& col, Vec3 pos, Quat orn, const RayCastWorld& w)
{
	if (col.m_shapeType != B4_CU_SHAPE_COMPOUND_OF_CONVEX_HULLS)
		return overlapLeafShape(Q, col, pos, orn, w);
	if (!w.childShapes)
		return false;
	for (int c = 0; c < col.m_numChildShapes; ++c)
	{
		const RayCastChildShape& ch = w.childShapes[col.m_shapeIndex + c];
		if (ch.m_shapeIndex < 0)
			continue;
		const RayCastCollidable child = w.collidables[ch.m_shapeIndex];
		const Vec3 chPos = pos + b4_gjk::rotate(orn, xyz(ch.m_childPosition));
		const Quat chOrn = orn * quatOf(ch.m_childOrientation);
		if (child.m_shapeType != B4_CU_SHAPE_COMPOUND_OF_CONVEX_HULLS)
		{
			if (overlapLeafShape(Q, child, chPos, chOrn, w))
				return true;
			continue;
		}
		for (int g = 0; g < child.m_numChildShapes; ++g)
		{
			const RayCastChildShape& gc = w.childShapes[child.m_shapeIndex + g];
			if (gc.m_shapeIndex < 0)
				continue;
			const RayCastCollidable grand = w.collidables[gc.m_shapeIndex];
			if (grand.m_shapeType != B4_CU_SHAPE_COMPOUND_OF_CONVEX_HULLS &&
				overlapLeafShape(Q, grand, chPos + b4_gjk::rotate(chOrn, xyz(gc.m_childPosition)),
								 chOrn * quatOf(gc.m_childOrientation), w))
				return true;
		}
	}
	return false;
}

//	------------------------------------------------------------------------------------------------------------------
//	Queries

//	The query's shape in the world; false if it names no shape (a convex query whose collidable is not a hull).
__device__ bool queryProxy(const b4_BatchShape& s, const RayCastWorld& w, QProxy& q)
{
	q = emptyProxy();
	q.pos = b4_gjk::makeVec3(s.m_position[0], s.m_position[1], s.m_position[2]);
	q.orn = b4_gjk::makeQuat(s.m_orientation[0], s.m_orientation[1], s.m_orientation[2], s.m_orientation[3]);
	switch (s.m_type)
	{
		case B4_BATCH_SHAPE_SPHERE:
			q.kind = QK_SPHERE;
			q.radius = s.m_radius;
			q.orn = b4_gjk::identityQuat();
			return true;
		case B4_BATCH_SHAPE_CAPSULE:
		{
			q.kind = QK_CAPSULE;
			q.radius = s.m_radius;
			const Vec3 ax = b4_gjk::rotate(q.orn, b4_gjk::makeVec3(0.f, 0.f, s.m_halfHeight));
			q.tri[0] = -ax;
			q.tri[1] = ax;
			return true;
		}
		case B4_BATCH_SHAPE_BOX:
			q.kind = QK_BOX;
			q.halfExt = b4_gjk::makeVec3(s.m_halfExtents[0], s.m_halfExtents[1], s.m_halfExtents[2]);
			return true;
		case B4_BATCH_SHAPE_CONVEX:
		{
			if (s.m_collidable < 0)
				return false;
			const RayCastCollidable col = w.collidables[s.m_collidable];
			if (col.m_shapeType != B4_CU_SHAPE_CONVEX_HULL || col.m_shapeIndex < 0)
				return false;
			const RayCastConvexPolyhedron& poly = w.convexShapes[col.m_shapeIndex];
			if (poly.m_numVertices <= 0)
				return false;
			q.kind = QK_CONVEX;
			q.hull = w.meshes.vertices + poly.m_vertexOffset;
			q.numVerts = poly.m_numVertices;
			return true;
		}
		default:
			return false;
	}
}

__device__ __forceinline__ bool bodyPasses(const b4_QueryFilter& f, int b, const RayCastWorld& w)
{
	return b4_QueryFilterPasses(f, b, w.props, w.numProps, w.bodyEnvs, w.numBodyEnvs);
}

__device__ __forceinline__ void bodyPose(const RayCastBody& body, Vec3& pos, Quat& orn)
{
	pos = xyz(body.m_pos);
	orn = quatOf(body.m_quat);
}

__device__ void castOne(int i, const ShapeQueryBatch& q, const RayCastWorld& w, const RayCastTrees& trees)
{
	const b4_BatchShapeCast& in = q.casts[i];
	b4_BatchShapeCastHit& out = q.castResults[i];
	out.m_bodyIndex = -1;
	out.m_triangleIndex = -1;
	out.m_fraction = 1.f;
	out.m_pad = 0;
	for (int k = 0; k < 4; ++k)
		out.m_point[k] = out.m_normal[k] = 0.f;
	QProxy A;
	if (!queryProxy(in.m_shape, w, A))
		return;
	const Vec3 disp = b4_gjk::makeVec3(in.m_translation[0], in.m_translation[1], in.m_translation[2]);
	const b4_QueryFilter& f = q.filters ? q.filters[i] : q.filter;

	//	The start box swept as a ray through node boxes widened by its half extents, padded past the casts' 1e-3 m
	//	contact tolerance and float rounding (as the host tree's walk)
	Vec3 sMin, sMax;
	proxyAabb(A, sMin, sMax);
	const Vec3 c = (sMin + sMax) * 0.5f;
	const Vec3 e = (sMax - sMin) * 0.5f;
	float scale = 0.f;
	scale = fmaxf(scale, fmaxf(fabsf(c.x), fmaxf(e.x, fabsf(disp.x))));
	scale = fmaxf(scale, fmaxf(fabsf(c.y), fmaxf(e.y, fabsf(disp.y))));
	scale = fmaxf(scale, fmaxf(fabsf(c.z), fmaxf(e.z, fabsf(disp.z))));
	const float pad = 2e-3f + 1e-5f * scale;
	const b4_bvhq::Segment s = b4_bvhq::makeSegment(c.x, c.y, c.z, c.x + disp.x, c.y + disp.y, c.z + disp.z, e.x + pad,
													e.y + pad, e.z + pad);
	b4_bvhq::SegmentWalker walker;
	b4_bvhq::ListView list = trees.largeList;
	if (trees.largeIsTree)
		list.count = 0;
	walker.begin(list, trees.largeIsTree ? &trees.large : nullptr, &trees.small, s, f.m_collisionMask);

	float best = 1.f;
	int bestBody = -1;
	CastHit bestHit;
	bestHit.tri = -1;
	float maxFraction = 1.f;
	int b;
	while (walker.next(maxFraction, &b))
	{
		if (!bodyPasses(f, b, w))
			continue;
		const RayCastBody& body = w.bodies[b];
		if ((int)body.m_collidableIdx < 0)
			continue;
		//	Out of index order a body that ties the best fraction must still report it, so the bound goes one ulp up
		const float bound = bestBody >= 0 ? nextafterf(best, 2.f) : best;
		Vec3 pos;
		Quat orn;
		bodyPose(body, pos, orn);
		CastHit h;
		h.t = bound;
		h.tri = -1;
		if (!sweepCollidable(A, disp, w.collidables[body.m_collidableIdx], pos, orn, w, bound, h))
			continue;
		if (!(h.t < best || (h.t == best && bestBody >= 0 && b < bestBody)))
			continue;
		best = h.t;
		bestBody = b;
		bestHit = h;
		maxFraction = best;
		if (q.anyHit)
			break;
	}
	if (bestBody < 0)
		return;
	out.m_bodyIndex = bestBody;
	out.m_triangleIndex = bestHit.tri;
	out.m_fraction = best;
	out.m_point[0] = bestHit.p.x;
	out.m_point[1] = bestHit.p.y;
	out.m_point[2] = bestHit.p.z;
	out.m_normal[0] = bestHit.n.x;
	out.m_normal[1] = bestHit.n.y;
	out.m_normal[2] = bestHit.n.z;
}

__device__ void overlapOne(int i, const ShapeQueryBatch& q, const RayCastWorld& w, const RayCastTrees& trees)
{
	int* out = q.hitBodies + (size_t)i * (size_t)(q.maxHits > 0 ? q.maxHits : 0);
	int count = 0;
	QProxy Q;
	if (!queryProxy(q.shapes[i], w, Q))
	{
		q.hitCounts[i] = 0;
		return;
	}
	const b4_QueryFilter& f = q.filters ? q.filters[i] : q.filter;
	Vec3 mn, mx;
	proxyAabb(Q, mn, mx);
	b4_SapAabbCUDA box;
	box.m_min[0] = mn.x;
	box.m_min[1] = mn.y;
	box.m_min[2] = mn.z;
	box.m_min[3] = 0.f;
	box.m_max[0] = mx.x;
	box.m_max[1] = mx.y;
	box.m_max[2] = mx.z;
	box.m_max[3] = 0.f;
	const int maxHits = q.maxHits > 0 ? q.maxHits : 0;
	auto onLeaf = [&](int b) -> bool {
		if (!bodyPasses(f, b, w))
			return true;
		const RayCastBody& body = w.bodies[b];
		if ((int)body.m_collidableIdx < 0)
			return true;
		//	(ascending; a body already kept is one the walk reported twice, after a stack overflow)
		const int stored = count < maxHits ? count : maxHits;
		int at = stored;
		while (at > 0 && out[at - 1] > b)
			--at;
		if (at > 0 && out[at - 1] == b)
			return true;
		Vec3 pos;
		Quat orn;
		bodyPose(body, pos, orn);
		if (!overlapCollidable(Q, w.collidables[body.m_collidableIdx], pos, orn, w))
			return true;
		if (at < maxHits)
		{
			for (int k = (stored < maxHits ? stored : maxHits - 1); k > at; --k)
				out[k] = out[k - 1];
			out[at] = b;
		}
		++count;
		return !q.anyHit;
	};
	bool go = true;
	if (trees.largeIsTree)
		go = b4_bvhq::walkOverlap(trees.large.tree, box, onLeaf);
	else
		go = b4_bvhq::walkOverlap(trees.largeList, box, onLeaf);
	if (go)
		b4_bvhq::walkOverlap(trees.small.tree, box, onLeaf);
	q.hitCounts[i] = count;
}

//	64-thread blocks, as the fused rays: the walk is latency bound
#define B4_SHAPE_QUERY_BLOCK 64

__global__ void castShapesKernel(ShapeQueryBatch q, RayCastWorld w, RayCastTrees trees)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < q.count)
		castOne(i, q, w, trees);
}

__global__ void overlapShapesKernel(ShapeQueryBatch q, RayCastWorld w, RayCastTrees trees)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < q.count)
		overlapOne(i, q, w, trees);
}

#ifdef B4_CPU
struct ShapeCpuContext
{
	const ShapeQueryBatch* q;
	const RayCastWorld* w;
	const RayCastTrees* trees;
	bool overlap;
};
static const int kShapeCpuChunk = 64;
static void shapeChunkCpu(void* context, size_t chunk)
{
	const ShapeCpuContext& c = *static_cast<const ShapeCpuContext*>(context);
	const int begin = (int)chunk * kShapeCpuChunk;
	const int end = begin + kShapeCpuChunk < c.q->count ? begin + kShapeCpuChunk : c.q->count;
	for (int i = begin; i < end; ++i)
	{
		if (c.overlap)
			overlapOne(i, *c.q, *c.w, *c.trees);
		else
			castOne(i, *c.q, *c.w, *c.trees);
	}
}
#endif

void runBatch(const ShapeQueryBatch& batch, const RayCastWorld& world, const RayCastTrees& trees, bool overlap,
			  cudaStream_t stream)
{
	if (batch.count <= 0)
		return;
#ifdef B4_CPU
	(void)stream;
	ShapeCpuContext context{&batch, &world, &trees, overlap};
	mmp_cpu::parallelFor((size_t)((batch.count + kShapeCpuChunk - 1) / kShapeCpuChunk), shapeChunkCpu, &context);
#else
	const int blocks = (batch.count + B4_SHAPE_QUERY_BLOCK - 1) / B4_SHAPE_QUERY_BLOCK;
	if (overlap)
		B4_LAUNCH(overlapShapesKernel, blocks, B4_SHAPE_QUERY_BLOCK, 0, stream)(batch, world, trees);
	else
		B4_LAUNCH(castShapesKernel, blocks, B4_SHAPE_QUERY_BLOCK, 0, stream)(batch, world, trees);
#endif
}
}  // namespace

void castShapesBatch(const ShapeQueryBatch& batch, const RayCastWorld& world, const RayCastTrees& trees,
					 cudaStream_t stream)
{
	runBatch(batch, world, trees, false, stream);
}

void overlapShapesBatch(const ShapeQueryBatch& batch, const RayCastWorld& world, const RayCastTrees& trees,
						cudaStream_t stream)
{
	runBatch(batch, world, trees, true, stream);
}
}  // namespace b4_cuda
