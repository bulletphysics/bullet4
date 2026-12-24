// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "bullet4/query/shape_pair_query_cuda.h"

#include "bullet4/broadphase/gpu_sap_broadphase_cuda.h"
#include "bullet4/collision/narrow_phase/config.h"
#include "bullet4/collision/narrow_phase/contact4.h"
#include "bullet4/collision/narrow_phase/convex_utility.h"
#include "bullet4/common/aligned_object_array.h"
#include "bullet4/common/vector3.h"
#include "bullet4/narrowphase/gjk/gjk_distance.h"
#include "bullet4/rigidbody/gpu_narrow_phase_cuda.h"
#include "bullet4/rigidbody/gpu_rigid_body_pipeline_cuda.h"
#include "bullet4/shared/collidable.h"

#include <cuda_runtime.h>

#include <math.h>
#include <string.h>

namespace
{
//	--- small pose math (x, y, z, w quaternions) ------------------------------------------------------------------

struct Pose
{
	b4_gjk::Vec3 p;
	b4_gjk::Quat q;
};

b4_gjk::Quat normalized(b4_gjk::Quat q)
{
	const float n = sqrtf(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
	if (!(n > 1e-20f))
		return b4_gjk::identityQuat();
	const float s = 1.f / n;
	return b4_gjk::makeQuat(q.x * s, q.y * s, q.z * s, q.w * s);
}

Pose toPose(const b4_QueryPose& in)
{
	Pose o;
	o.p = b4_gjk::makeVec3(in.position[0], in.position[1], in.position[2]);
	o.q = normalized(b4_gjk::makeQuat(in.orientation[0], in.orientation[1], in.orientation[2], in.orientation[3]));
	return o;
}

//	inv(a) * b
Pose relative(const Pose& a, const Pose& b)
{
	Pose o;
	o.p = b4_gjk::invRotate(a.q, b.p - a.p);
	o.q = normalized(b4_gjk::conjugate(a.q) * b.q);
	return o;
}

void store3(float* out, b4_gjk::Vec3 v)
{
	out[0] = v.x;
	out[1] = v.y;
	out[2] = v.z;
}

b4_gjk::Vec3 load3(const float* in) { return b4_gjk::makeVec3(in[0], in[1], in[2]); }

//	Shortest-arc spherical interpolation, at a constant angular rate (what the advancement bound assumes).
b4_gjk::Quat slerp(b4_gjk::Quat a, b4_gjk::Quat b, float t)
{
	float d = a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
	if (d < 0.f)
	{
		b = b4_gjk::makeQuat(-b.x, -b.y, -b.z, -b.w);
		d = -d;
	}
	float wa = 1.f - t, wb = t;
	if (d < 0.9995f)
	{
		const float theta = acosf(d);
		const float s = 1.f / sinf(theta);
		wa = sinf((1.f - t) * theta) * s;
		wb = sinf(t * theta) * s;
	}
	return normalized(b4_gjk::makeQuat(wa * a.x + wb * b.x, wa * a.y + wb * b.y, wa * a.z + wb * b.z,
									   wa * a.w + wb * b.w));
}

//	The rotation angle from a to b (shortest arc).
float rotationAngle(b4_gjk::Quat a, b4_gjk::Quat b)
{
	float d = fabsf(a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w);
	if (d > 1.f)
		d = 1.f;
	return 2.f * acosf(d);
}

bool isConvex(const b4_QueryShape& s)
{
	if (s.type == B4_QUERY_SHAPE_SPHERE || s.type == B4_QUERY_SHAPE_CAPSULE)
		return true;
	return s.type == B4_QUERY_SHAPE_HULL && s.vertices && s.numVertices > 0;
}

//	A shape as a b4_gjk point cloud (its core) plus a radius: a sphere is a point, a capsule a segment on z.
struct Core
{
	float4 inlinePts[64];
	b4_Array<float4> heapPts;
	b4_gjk::Convex convex;
	float radius = 0.f;
	float reach = 0.f;  //	furthest surface point from the shape's origin

	void build(const b4_QueryShape& s, const Pose& pose)
	{
		int n = 0;
		float4* pts = inlinePts;
		radius = 0.f;
		if (s.type == B4_QUERY_SHAPE_SPHERE)
		{
			pts[n++] = make_float4(0.f, 0.f, 0.f, 0.f);
			radius = s.radius;
		}
		else if (s.type == B4_QUERY_SHAPE_CAPSULE)
		{
			pts[n++] = make_float4(0.f, 0.f, -s.halfHeight, 0.f);
			pts[n++] = make_float4(0.f, 0.f, s.halfHeight, 0.f);
			radius = s.radius;
		}
		else
		{
			if (s.numVertices > 64)
			{
				heapPts.resize((size_t)s.numVertices);
				pts = heapPts.data();
			}
			for (int i = 0; i < s.numVertices; i++)
				pts[n++] = make_float4(s.vertices[3 * i], s.vertices[3 * i + 1], s.vertices[3 * i + 2], 0.f);
			radius = s.radius > 0.f ? s.radius : 0.f;  //	a rounded point cloud (Box3D's b3ShapeProxy)
		}
		float r2 = 0.f;
		for (int i = 0; i < n; i++)
		{
			const float d2 = pts[i].x * pts[i].x + pts[i].y * pts[i].y + pts[i].z * pts[i].z;
			if (d2 > r2)
				r2 = d2;
		}
		reach = sqrtf(r2) + radius;
		convex.points = pts;
		convex.count = n;
		setPose(pose);
	}

	void setPose(const Pose& pose)
	{
		convex.position = pose.p;
		convex.orientation = pose.q;
	}
};

b4_ShapeDistanceResult coreDistance(int method, const Core& ca, const Core& cb)
{
	b4_ShapeDistanceResult out;
	b4_gjk::Result r;
	if (method == B4_SHAPE_DISTANCE_BULLET_EPA)
		r = b4_gjk::bullet::signedDistance<b4_gjk::bullet::Float32>(ca.convex, cb.convex);
	else
		r = b4_gjk::distance(method, ca.convex, cb.convex);
	out.iterations = r.iterations;
	out.status = r.status;
	const float radii = ca.radius + cb.radius;
	b4_gjk::Vec3 n = r.normal;
	const float len = b4_gjk::length(n);
	const bool hasNormal = len > 1e-12f;
	if (hasNormal)
		n = n / len;
	b4_gjk::Vec3 pa = r.pointA, pb = r.pointB;
	if (hasNormal)
	{
		pa += ca.radius * n;
		pb -= cb.radius * n;
	}
	float dist = r.distance;
	//	Overlapping cores without EPA: Box3D's b3ShapeDistance answer, zero.
	if (r.status == b4_gjk::OVERLAP && method != B4_SHAPE_DISTANCE_BULLET_EPA)
		dist = 0.f;
	else
		dist -= radii;
	out.distance = dist;
	store3(out.pointA, pa);
	store3(out.pointB, pb);
	store3(out.normal, hasNormal ? n : b4_gjk::zero3());
	out.lowerBound = hasNormal ? b4_gjk::certifiedSeparation(ca.convex, cb.convex, n) - radii : dist;
	return out;
}

}  // namespace

//	--- b4_ShapePairQuery ----------------------------------------------------------------------------------------

struct b4_ShapePairQuery::Impl
{
	cudaStream_t stream = nullptr;
	b4_GpuSapBroadphaseCUDA* bp = nullptr;
	b4_GpuNarrowPhaseCUDA* np = nullptr;
	b4_GpuRigidBodyPipelineCUDA* pipeline = nullptr;
	b4_AlignedObjectArray<b4_Vector3> meshVertices;  //	the narrowphase keeps pointers to these
	b4_AlignedObjectArray<int> meshIndices;
	b4_Array<float> hullPoints[2];
	int dynamicBody = -1;  //	the user's A, or B when A is the mesh
	int staticBody = -1;
	bool swapped = false;  //	the static body is the user's A
	float convexSpeculative = B4_CU_CONVEX_SPECULATIVE_DISTANCE;
	float sphereSpeculative = B4_CU_SPHERE_SPECULATIVE_DISTANCE;
	bool oneSided = false;

	void destroy()
	{
		delete pipeline;
		delete np;
		delete bp;
		pipeline = nullptr;
		np = nullptr;
		bp = nullptr;
		dynamicBody = staticBody = -1;
	}

	int registerShape(const b4_QueryShape& s, int slot)
	{
		const float scale[4] = {1.f, 1.f, 1.f, 1.f};
		switch (s.type)
		{
			case B4_QUERY_SHAPE_SPHERE:
				return np->registerSphereShape(s.radius);
			case B4_QUERY_SHAPE_CAPSULE:
				return np->registerCapsuleShape(s.radius, s.halfHeight);
			case B4_QUERY_SHAPE_HULL:
			{
				b4_Array<float>& pts = hullPoints[slot];
				pts.resize((size_t)s.numVertices * 4);
				for (int i = 0; i < s.numVertices; i++)
				{
					pts[4 * i + 0] = s.vertices[3 * i + 0];
					pts[4 * i + 1] = s.vertices[3 * i + 1];
					pts[4 * i + 2] = s.vertices[3 * i + 2];
					pts[4 * i + 3] = 0.f;
				}
				return np->registerConvexHullShape(pts.data(), 4 * sizeof(float), s.numVertices, scale);
			}
			case B4_QUERY_SHAPE_MESH:
			{
				meshVertices.resize(s.numVertices);
				for (int i = 0; i < s.numVertices; i++)
					meshVertices[i] =
						b4_MakeVector3(s.vertices[3 * i + 0], s.vertices[3 * i + 1], s.vertices[3 * i + 2]);
				meshIndices.resize(3 * s.numTriangles);
				for (int i = 0; i < 3 * s.numTriangles; i++)
					meshIndices[i] = s.indices[i];
				return np->registerConcaveMesh(&meshVertices, &meshIndices, scale, true);
			}
		}
		return -1;
	}
};

b4_ShapePairQuery::b4_ShapePairQuery() : m_impl(new Impl) { cudaStreamCreate(&m_impl->stream); }

b4_ShapePairQuery::~b4_ShapePairQuery()
{
	m_impl->destroy();
	if (m_impl->stream)
		cudaStreamDestroy(m_impl->stream);
	delete m_impl;
}

void b4_ShapePairQuery::setSpeculativeDistances(float convex, float sphere)
{
	m_impl->convexSpeculative = convex;
	m_impl->sphereSpeculative = sphere;
}

void b4_ShapePairQuery::setOneSidedMeshes(bool oneSided) { m_impl->oneSided = oneSided; }

static bool validShape(const b4_QueryShape& s)
{
	switch (s.type)
	{
		case B4_QUERY_SHAPE_SPHERE:
			return s.radius > 0.f;
		case B4_QUERY_SHAPE_CAPSULE:
			return s.radius > 0.f && s.halfHeight >= 0.f;
		case B4_QUERY_SHAPE_HULL:
			return s.vertices && s.numVertices >= 4;
		case B4_QUERY_SHAPE_MESH:
			return s.vertices && s.indices && s.numVertices >= 3 && s.numTriangles >= 1;
	}
	return false;
}

bool b4_ShapePairQuery::setShapes(const b4_QueryShape& a, const b4_QueryShape& b)
{
	Impl& d = *m_impl;
	d.destroy();
	if (!validShape(a) || !validShape(b))
		return false;
	if (a.type == B4_QUERY_SHAPE_MESH && b.type == B4_QUERY_SHAPE_MESH)
		return false;
	d.swapped = a.type == B4_QUERY_SHAPE_MESH;
	const b4_QueryShape& dyn = d.swapped ? b : a;
	const b4_QueryShape& sta = d.swapped ? a : b;

	//	Room for the two shapes' features: a hull of n points has at most 2n - 4 faces and 3n - 6 edges (the face
	//	array is m_maxConvexShapes * m_maxFacesPerShape long, shared by both).
	const int points = (a.type == B4_QUERY_SHAPE_HULL ? a.numVertices : 0) + (b.type == B4_QUERY_SHAPE_HULL ? b.numVertices : 0);
	b4_Config cfg;
	cfg.m_maxConvexBodies = 8;
	cfg.m_maxConvexShapes = 8;
	cfg.m_maxBroadphasePairs = 64;
	cfg.m_maxContactCapacity = 4096;
	cfg.m_maxFacesPerShape = 2 * points > cfg.m_maxFacesPerShape ? 2 * points : cfg.m_maxFacesPerShape;
	cfg.m_maxConvexVertices = 2 * points > cfg.m_maxConvexVertices ? 2 * points : cfg.m_maxConvexVertices;
	cfg.m_maxConvexUniqueEdges = 3 * points > cfg.m_maxConvexUniqueEdges ? 3 * points : cfg.m_maxConvexUniqueEdges;
	cfg.m_maxConvexIndices = 8 * points > cfg.m_maxConvexIndices ? 8 * points : cfg.m_maxConvexIndices;
	d.bp = new b4_GpuSapBroadphaseCUDA(d.stream);
	d.np = new b4_GpuNarrowPhaseCUDA(cfg, d.stream);
	d.pipeline = new b4_GpuRigidBodyPipelineCUDA(d.np, d.bp, cfg, d.stream);
	d.pipeline->setExactCounts(true);
	d.np->setSpeculativeDistances(d.convexSpeculative, d.sphereSpeculative);
	d.np->setOneSidedMeshes(d.oneSided);

	const int dynShape = d.registerShape(dyn, 0);
	const int staShape = d.registerShape(sta, 1);
	if (dynShape < 0 || staShape < 0)
	{
		d.destroy();
		return false;
	}
	//	The static body stays at the origin; collide() places the dynamic one relative to it, so the static body's
	//	bounding box never needs refitting.
	const float zero[3] = {0.f, 0.f, 0.f};
	const float identity[4] = {0.f, 0.f, 0.f, 1.f};
	d.staticBody = d.pipeline->registerPhysicsInstance(0.f, zero, identity, staShape, 0, false);
	d.dynamicBody = d.pipeline->registerPhysicsInstance(1.f, zero, identity, dynShape, 1, false);
	d.pipeline->writeAllInstancesToGpu();
	d.np->writeAllBodiesToGpu();
	d.bp->writeAabbsToGpu();
	return d.staticBody >= 0 && d.dynamicBody >= 0;
}

int b4_ShapePairQuery::collide(const b4_QueryPose& poseA, const b4_QueryPose& poseB, b4_Array<b4_ShapeManifold>& out)
{
	out.clear();
	Impl& d = *m_impl;
	if (!d.pipeline)
		return 0;
	const Pose pa = toPose(poseA), pb = toPose(poseB);
	const Pose& sta = d.swapped ? pa : pb;
	const Pose& dyn = d.swapped ? pb : pa;
	const Pose rel = relative(sta, dyn);
	const float pos[3] = {rel.p.x, rel.p.y, rel.p.z};
	const float orn[4] = {rel.q.x, rel.q.y, rel.q.z, rel.q.w};
	d.pipeline->setBodyPose(d.dynamicBody, pos, orn);
	const float zero[3] = {0.f, 0.f, 0.f};
	d.pipeline->setBodyVelocity(d.dynamicBody, zero, zero);

	d.pipeline->computeAabbs();
	d.pipeline->computeOverlappingPairs();
	d.pipeline->computeContacts();
	cudaStreamSynchronize(d.stream);
	const b4_Contact4* contacts = d.np->getContactsCPU();
	const int n = d.np->getNumContactsGpu();
	const int userA = d.swapped ? d.staticBody : d.dynamicBody;
	for (int i = 0; i < n && contacts; i++)
	{
		const b4_Contact4& c = contacts[i];
		const int npts = c.getNPoints();
		if (npts <= 0)
			continue;
		//	The contact's normal on its B points from its B to its A; its points lie on its B, .w the separation.
		b4_gjk::Vec3 nBA = b4_gjk::makeVec3(c.m_worldNormalOnB.x, c.m_worldNormalOnB.y, c.m_worldNormalOnB.z);
		const float len = b4_gjk::length(nBA);
		if (len > 0.f)
			nBA = nBA / len;
		const bool contactAIsUserA = c.getBodyA() == userA;
		b4_ShapeManifold m;
		//	User normal from A to B. The contact's A to B is -nBA.
		const b4_gjk::Vec3 nUser = contactAIsUserA ? -nBA : nBA;
		store3(m.normal, b4_gjk::rotate(sta.q, nUser));
		m.numPoints = npts > 4 ? 4 : npts;
		for (int k = 0; k < m.numPoints; k++)
		{
			const float sep = c.m_worldPosB[k].w;
			const b4_gjk::Vec3 onB = b4_gjk::makeVec3(c.m_worldPosB[k].x, c.m_worldPosB[k].y, c.m_worldPosB[k].z);
			const b4_gjk::Vec3 onA = onB + sep * nBA;
			const b4_gjk::Vec3 userA3 = contactAIsUserA ? onA : onB;
			const b4_gjk::Vec3 userB3 = contactAIsUserA ? onB : onA;
			store3(m.points[k].pointOnA, sta.p + b4_gjk::rotate(sta.q, userA3));
			store3(m.points[k].pointOnB, sta.p + b4_gjk::rotate(sta.q, userB3));
			m.points[k].separation = sep;
		}
		const bool aIsMesh = d.swapped;
		const bool bIsMesh = !d.swapped && d.meshIndices.size() > 0;
		const int childA = contactAIsUserA ? c.m_childIndexA : c.m_childIndexB;
		const int childB = contactAIsUserA ? c.m_childIndexB : c.m_childIndexA;
		m.childIndexA = aIsMesh ? childA : -1;
		m.childIndexB = bIsMesh ? childB : -1;
		out.push_back(m);
	}
	return (int)out.size();
}

//	--- distance and time of impact -----------------------------------------------------------------------------

bool b4_ShapeDistance(int method, const b4_QueryShape& a, const b4_QueryPose& poseA, const b4_QueryShape& b,
					  const b4_QueryPose& poseB, b4_ShapeDistanceResult& out)
{
	out = b4_ShapeDistanceResult();
	if (!isConvex(a) || !isConvex(b) || method < 0 || method >= B4_SHAPE_DISTANCE_NUM_METHODS)
	{
		out.status = B4_SHAPE_DISTANCE_NOT_IMPLEMENTED;
		return false;
	}
	Core ca, cb;
	ca.build(a, toPose(poseA));
	cb.build(b, toPose(poseB));
	out = coreDistance(method, ca, cb);
	return true;
}

bool b4_TimeOfImpact(const b4_QueryShape& a, const b4_QuerySweep& sweepA, const b4_QueryShape& b,
					 const b4_QuerySweep& sweepB, float tMax, float target, b4_TimeOfImpactResult& out,
					 b4_Array<b4_TimeOfImpactStep>* trace)
{
	out = b4_TimeOfImpactResult();
	out.t = tMax;
	if (trace)
		trace->clear();
	if (!isConvex(a) || !isConvex(b))
		return false;
	const Pose a0 = toPose(sweepA.start), a1 = toPose(sweepA.end);
	const Pose b0 = toPose(sweepB.start), b1 = toPose(sweepB.end);
	Core ca, cb;
	ca.build(a, a0);
	cb.build(b, b0);
	const b4_gjk::Vec3 vA = a1.p - a0.p, vB = b1.p - b0.p;
	const float angularBound = rotationAngle(a0.q, a1.q) * ca.reach + rotationAngle(b0.q, b1.q) * cb.reach;
	const float tolerance = 0.25f * (target > 0.005f ? target : 0.005f);
	const int maxIterations = 64;

	float t = 0.f;
	for (int iter = 0; iter < maxIterations; iter++)
	{
		Pose pa, pb;
		pa.p = a0.p + t * vA;
		pa.q = slerp(a0.q, a1.q, t);
		pb.p = b0.p + t * vB;
		pb.q = slerp(b0.q, b1.q, t);
		ca.setPose(pa);
		cb.setPose(pb);
		const b4_ShapeDistanceResult r = coreDistance(B4_SHAPE_DISTANCE_BULLET, ca, cb);
		out.iterations = iter + 1;
		if (trace)
		{
			b4_TimeOfImpactStep s;
			s.t = t;
			s.distance = r.distance;
			memcpy(s.pointA, r.pointA, sizeof(s.pointA));
			memcpy(s.pointB, r.pointB, sizeof(s.pointB));
			memcpy(s.normal, r.normal, sizeof(s.normal));
			trace->push_back(s);
		}
		out.distance = r.distance;
		memcpy(out.point, r.pointB, sizeof(out.point));
		memcpy(out.normal, r.normal, sizeof(out.normal));
		const bool coresOverlap = r.status == B4_SHAPE_DISTANCE_OVERLAP;
		if (coresOverlap || r.distance < target - tolerance)
		{
			//	Started inside the target: Box3D's b3_toiStateOverlapped. Later iterations never get here: they
			//	stop at the target from above.
			out.state = iter == 0 ? B4_TOI_OVERLAPPED : B4_TOI_HIT;
			out.t = t;
			return true;
		}
		if (r.distance < target + tolerance)
		{
			out.state = B4_TOI_HIT;
			out.t = t;
			return true;
		}
		const b4_gjk::Vec3 n = load3(r.normal);
		const float bound = b4_gjk::dot(vA - vB, n) + angularBound;
		if (!(bound > 1e-9f))
		{
			out.state = B4_TOI_SEPARATED;
			out.t = tMax;
			return true;
		}
		t += (r.distance - target) / bound;
		if (t >= tMax)
		{
			out.state = B4_TOI_SEPARATED;
			out.t = tMax;
			return true;
		}
	}
	out.state = B4_TOI_MAX_ITERATIONS;
	out.t = t;
	return true;
}

bool b4_ShapeCast(const b4_QueryShape& a, const b4_QueryPose& poseA, const float translation[3],
				  const b4_QueryShape& b, const b4_QueryPose& poseB, float target, b4_TimeOfImpactResult& out,
				  b4_Array<b4_TimeOfImpactStep>* trace)
{
	b4_QuerySweep sa, sb;
	sa.start = poseA;
	sa.end = poseA;
	for (int i = 0; i < 3; i++)
		sa.end.position[i] += translation[i];
	sb.start = poseB;
	sb.end = poseB;
	return b4_TimeOfImpact(a, sa, b, sb, 1.f, target, out, trace);
}

//	--- hull report ----------------------------------------------------------------------------------------------

namespace
{
//	Whether the points span a volume: a tetrahedron of them larger than rounding at their size.
bool spansVolume(const float* p, int n)
{
	if (n < 4)
		return false;
	const b4_gjk::Vec3 p0 = load3(p);
	int i1 = -1;
	float best = 0.f;
	for (int i = 1; i < n; i++)
	{
		const float d = b4_gjk::lengthSq(load3(p + 3 * i) - p0);
		if (d > best)
			best = d, i1 = i;
	}
	if (i1 < 0)
		return false;
	const float size = sqrtf(best);
	const b4_gjk::Vec3 e1 = load3(p + 3 * i1) - p0;
	int i2 = -1;
	best = 0.f;
	for (int i = 1; i < n; i++)
	{
		const float d = b4_gjk::lengthSq(b4_gjk::cross(e1, load3(p + 3 * i) - p0));
		if (d > best)
			best = d, i2 = i;
	}
	if (i2 < 0 || !(sqrtf(best) > 1e-5f * size * size))
		return false;
	const b4_gjk::Vec3 nrm = b4_gjk::cross(e1, load3(p + 3 * i2) - p0);
	best = 0.f;
	for (int i = 1; i < n; i++)
	{
		const float d = fabsf(b4_gjk::dot(nrm, load3(p + 3 * i) - p0));
		if (d > best)
			best = d;
	}
	return best > 1e-5f * size * size * size;
}
}  // namespace

namespace
{
//	The hull's faces as outward planes (n, d with n.p + d = 0 on the face), whichever way b4_ConvexUtility wound them.
void outwardPlanes(const b4_ConvexUtility& util, b4_Array<float>& planes)
{
	b4_gjk::Vec3 c = b4_gjk::zero3();
	const int nv = util.m_vertices.size();
	for (int i = 0; i < nv; i++)
		c += b4_gjk::makeVec3(util.m_vertices[i].x, util.m_vertices[i].y, util.m_vertices[i].z);
	if (nv > 0)
		c = c / (float)nv;
	planes.clear();
	for (int f = 0; f < util.m_faces.size(); f++)
	{
		const b4_MyFace& face = util.m_faces[f];
		b4_gjk::Vec3 n = b4_gjk::makeVec3(face.m_plane[0], face.m_plane[1], face.m_plane[2]);
		float d = face.m_plane[3];
		if (b4_gjk::dot(n, c) + d > 0.f)
		{
			n = -n;
			d = -d;
		}
		planes.push_back(n.x);
		planes.push_back(n.y);
		planes.push_back(n.z);
		planes.push_back(d);
	}
}

bool buildUtility(const float* points, int numPoints, bool mergeCoplanarFaces, b4_ConvexUtility& util)
{
	b4_AlignedObjectArray<b4_Vector3> in;
	in.resize(numPoints);
	for (int i = 0; i < numPoints; i++)
		in[i] = b4_MakeVector3(points[3 * i], points[3 * i + 1], points[3 * i + 2]);
	return util.initializePolyhedralFeatures(&in[0], numPoints, mergeCoplanarFaces);
}

//	At most maxVertices of the hull's vertices, furthest first (quickhull's order, as Box3D's b3CreateHull spends its
//	vertex budget): the four that span the most volume, then repeatedly the one furthest outside the hull of those
//	chosen, until none is outside by more than a millionth of the size.
void reduceHullVertices(const b4_ConvexUtility& full, int maxVertices, b4_Array<float>& outPoints)
{
	const int n = full.m_vertices.size();
	b4_Array<b4_gjk::Vec3> v;
	v.resize((size_t)n);
	for (int i = 0; i < n; i++)
		v[i] = b4_gjk::makeVec3(full.m_vertices[i].x, full.m_vertices[i].y, full.m_vertices[i].z);
	b4_Array<int> chosen;
	b4_Array<unsigned char> used;
	used.resize((size_t)n, 0);
	//	initial tetrahedron: the furthest pair, the furthest from their line, the furthest from their plane
	int i0 = 0, i1 = 0;
	float best = -1.f;
	for (int i = 0; i < n; i++)
		for (int j = i + 1; j < n; j++)
		{
			const float d = b4_gjk::lengthSq(v[j] - v[i]);
			if (d > best)
				best = d, i0 = i, i1 = j;
		}
	const float size = sqrtf(best);
	int i2 = -1;
	best = -1.f;
	for (int i = 0; i < n; i++)
	{
		const float d = b4_gjk::lengthSq(b4_gjk::cross(v[i1] - v[i0], v[i] - v[i0]));
		if (i != i0 && i != i1 && d > best)
			best = d, i2 = i;
	}
	int i3 = -1;
	best = -1.f;
	const b4_gjk::Vec3 nrm = b4_gjk::cross(v[i1] - v[i0], v[i2] - v[i0]);
	for (int i = 0; i < n; i++)
	{
		const float d = fabsf(b4_gjk::dot(nrm, v[i] - v[i0]));
		if (i != i0 && i != i1 && i != i2 && d > best)
			best = d, i3 = i;
	}
	const int first[4] = {i0, i1, i2, i3};
	for (int k = 0; k < 4; k++)
	{
		chosen.push_back(first[k]);
		used[first[k]] = 1;
	}
	//	Each round, every face of the hull of those chosen nominates the vertex furthest outside it, and the furthest
	//	nominee joins: one vertex per rebuild, as quickhull spends its budget. (Taking several nominees per round,
	//	even only those half as far out as the furthest, spends the budget on neighbouring rim points: a thin slab
	//	lost its thickness, 60% of its volume. An incremental quickhull would keep the order without the rebuilds.)
	b4_Array<float> pts, planes;
	b4_Array<int> nominee;
	b4_Array<float> nomineeDistance;
	while ((int)chosen.size() < maxVertices)
	{
		pts.clear();
		for (size_t k = 0; k < chosen.size(); k++)
		{
			pts.push_back(v[chosen[k]].x);
			pts.push_back(v[chosen[k]].y);
			pts.push_back(v[chosen[k]].z);
		}
		b4_ConvexUtility util;
		if (!buildUtility(pts.data(), (int)chosen.size(), true, util))
			break;
		outwardPlanes(util, planes);
		const int numFaces = (int)planes.size() / 4;
		nominee.assign((size_t)numFaces, -1);
		nomineeDistance.assign((size_t)numFaces, 1e-6f * size);
		for (int i = 0; i < n; i++)
		{
			if (used[i])
				continue;
			int face = -1;
			float outside = -1e30f;
			for (int f = 0; f < numFaces; f++)
			{
				const float* pl = &planes[4 * f];
				const float d = pl[0] * v[i].x + pl[1] * v[i].y + pl[2] * v[i].z + pl[3];
				if (d > outside)
					outside = d, face = f;
			}
			if (face >= 0 && outside > nomineeDistance[face])
				nomineeDistance[face] = outside, nominee[face] = i;
		}
		const int budget = maxVertices - (int)chosen.size();
		int added = 0;
		for (; added < budget; added++)
		{
			int best = -1;
			for (int f = 0; f < numFaces; f++)
				if (nominee[f] >= 0 && !used[nominee[f]] && (best < 0 || nomineeDistance[f] > nomineeDistance[best]))
					best = f;
			if (best < 0 || added > 0)
				break;
			chosen.push_back(nominee[best]);
			used[nominee[best]] = 1;
			nominee[best] = -1;
		}
		if (added == 0)
			break;
	}
	outPoints.clear();
	for (size_t k = 0; k < chosen.size(); k++)
	{
		outPoints.push_back(v[chosen[k]].x);
		outPoints.push_back(v[chosen[k]].y);
		outPoints.push_back(v[chosen[k]].z);
	}
}
}  // namespace

bool b4_BuildHullReport(const float* points, int numPoints, bool mergeCoplanarFaces, b4_HullReport& out, int maxVertices)
{
	out = b4_HullReport();
	if (!points || !spansVolume(points, numPoints))
		return false;
	b4_ConvexUtility util;
	if (!buildUtility(points, numPoints, mergeCoplanarFaces, util))
		return false;
	if (maxVertices > 0 && util.m_vertices.size() > (maxVertices < 4 ? 4 : maxVertices))
	{
		b4_Array<float> reduced;
		reduceHullVertices(util, maxVertices < 4 ? 4 : maxVertices, reduced);
		return b4_BuildHullReport(reduced.data(), (int)reduced.size() / 3, mergeCoplanarFaces, out, 0);
	}

	const int nv = util.m_vertices.size();
	out.vertices.resize((size_t)nv * 3);
	b4_gjk::Vec3 ref = b4_gjk::zero3();
	for (int i = 0; i < nv; i++)
	{
		const b4_Vector3& v = util.m_vertices[i];
		out.vertices[3 * i + 0] = v.x;
		out.vertices[3 * i + 1] = v.y;
		out.vertices[3 * i + 2] = v.z;
		ref += b4_gjk::makeVec3(v.x, v.y, v.z);
	}
	if (nv > 0)
		ref = ref / (float)nv;

	//	Faces counter-clockwise from outside, planes outward: flip any that face the interior point.
	b4_Array<unsigned long long> edgeKeys;
	for (int f = 0; f < util.m_faces.size(); f++)
	{
		const b4_MyFace& face = util.m_faces[f];
		const int k = face.m_indices.size();
		if (k < 3)
			continue;
		b4_gjk::Vec3 nrm = b4_gjk::zero3();
		for (int j = 0; j < k; j++)  //	Newell's normal of the polygon as listed
		{
			const b4_gjk::Vec3 p = load3(&out.vertices[3 * face.m_indices[j]]);
			const b4_gjk::Vec3 q = load3(&out.vertices[3 * face.m_indices[(j + 1) % k]]);
			nrm += b4_gjk::cross(p, q);
		}
		const float len = b4_gjk::length(nrm);
		if (!(len > 0.f))
			continue;
		nrm = nrm / len;
		const b4_gjk::Vec3 p0 = load3(&out.vertices[3 * face.m_indices[0]]);
		const bool flip = b4_gjk::dot(nrm, p0 - ref) < 0.f;
		if (flip)
			nrm = -nrm;
		out.faceStart.push_back((int)out.faceVertices.size());
		for (int j = 0; j < k; j++)
			out.faceVertices.push_back(face.m_indices[flip ? k - 1 - j : j]);
		float dmin = 1e30f;
		for (int j = 0; j < k; j++)
		{
			const float dd = b4_gjk::dot(nrm, load3(&out.vertices[3 * face.m_indices[j]]));
			if (dd < dmin)
				dmin = dd;
		}
		out.facePlanes.push_back(nrm.x);
		out.facePlanes.push_back(nrm.y);
		out.facePlanes.push_back(nrm.z);
		out.facePlanes.push_back(-dmin);
		out.surfaceArea += 0.5f * len;  //	Newell's normal is twice the polygon's area
		for (int j = 0; j < k; j++)
		{
			const unsigned int u = (unsigned int)face.m_indices[j], v = (unsigned int)face.m_indices[(j + 1) % k];
			edgeKeys.push_back(u < v ? ((unsigned long long)u << 32) | v : ((unsigned long long)v << 32) | u);
		}
	}
	out.faceStart.push_back((int)out.faceVertices.size());

	//	Edges: each once.
	b4_AlignedObjectArray<unsigned long long> keys;
	keys.resize((int)edgeKeys.size());
	for (int i = 0; i < keys.size(); i++)
		keys[i] = edgeKeys[i];
	struct Less
	{
		bool operator()(unsigned long long x, unsigned long long y) const { return x < y; }
	};
	keys.quickSort(Less());
	for (int i = 0; i < keys.size(); i++)
	{
		if (i > 0 && keys[i] == keys[i - 1])
			continue;
		out.edges.push_back((int)(keys[i] >> 32));
		out.edges.push_back((int)(keys[i] & 0xffffffffu));
	}

	//	volume, centroid, inertia and area at unit density (geometry/mass_properties.h), of the exact hull
	b4_MassProperties mass;
	float exactArea = 0.f;
	if (b4_ComputeConvexHullMass(points, 3, numPoints, 1.f, mass, &exactArea))
	{
		out.surfaceArea = exactArea;
		out.volume = mass.mass;
		for (int i = 0; i < 3; i++)
			out.centroid[i] = mass.center[i];
		for (int i = 0; i < 9; i++)
			out.inertia[i] = mass.inertia[i];
		//	the largest sphere about the centroid: its nearest face
		float inner = 1e30f;
		for (size_t f = 0; f + 3 < out.facePlanes.size(); f += 4)
		{
			const float d = -(out.facePlanes[f] * out.centroid[0] + out.facePlanes[f + 1] * out.centroid[1] +
							  out.facePlanes[f + 2] * out.centroid[2] + out.facePlanes[f + 3]);
			inner = d < inner ? d : inner;
		}
		out.innerRadius = inner > 0.f ? inner : 0.f;
	}
	return true;
}

bool b4_ComputeMassProperties(const b4_QueryShape& shape, float density, b4_MassProperties& out)
{
	out = b4_MassProperties();
	switch (shape.type)
	{
		case B4_QUERY_SHAPE_SPHERE:
			b4_ComputeSphereMass(shape.radius, density, out);
			return shape.radius > 0.f;
		case B4_QUERY_SHAPE_CAPSULE:
			b4_ComputeCapsuleMass(shape.radius, shape.halfHeight, density, out);
			return shape.radius > 0.f;
		case B4_QUERY_SHAPE_HULL:
		{
			b4_HullReport hull;
			if (!b4_BuildHullReport(shape.vertices, shape.numVertices, true, hull))
				return false;
			out.mass = density * hull.volume;
			for (int i = 0; i < 3; i++)
				out.center[i] = hull.centroid[i];
			for (int i = 0; i < 9; i++)
				out.inertia[i] = density * hull.inertia[i];
			return true;
		}
	}
	return false;
}
