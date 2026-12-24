// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of bullet4/collision/NarrowPhaseCollision/kernels/primitiveContacts.cl
Written by Erwin Coumans.
*/
#ifdef B4_CPU
#include "bullet4/cpu/cpu_launch_clamp.h"
#endif
#include "primitive_contacts_cuda.h"
#include "bullet4/shared/collidable.h"
#include "bullet4/collision/narrow_phase/shared/mesh_edge_flag_bits.h"
#include "bullet4/shared/launch.h"
#include "bullet4/narrowphase/gjk/gjk_epa_bullet.h"
#include "bullet4/narrowphase/gjk/gjk_jolt.h"

namespace b4_cuda
{
using namespace narrowphase;

namespace
{
#define AppendInc(x, out) out = atomic_inc(x)
#define B4_CU_SHAPE_CONVEX_HULL B4_NP_SHAPE_CONVEX_HULL
#define B4_CU_SHAPE_PLANE B4_NP_SHAPE_PLANE
#define B4_CU_SHAPE_CONCAVE_TRIMESH B4_NP_SHAPE_CONCAVE_TRIMESH
#define B4_CU_SHAPE_COMPOUND_OF_CONVEX_HULLS B4_NP_SHAPE_COMPOUND_OF_CONVEX_HULLS
#define B4_CU_SHAPE_SPHERE B4_NP_SHAPE_SPHERE


__device__ __forceinline__ b4_cuFloat4 lerp3(const b4_cuFloat4 a, const b4_cuFloat4 b, float t)
{
	return b4_cuMakeFloat4(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t, 0.f);
}

__device__ float signedDistanceFromPointToPlane(b4_cuFloat4 point, b4_cuFloat4 planeEqn, b4_cuFloat4* closestPointOnFace)
{
	b4_cuFloat4 n = b4_cuMakeFloat4(planeEqn.x, planeEqn.y, planeEqn.z, 0);
	float dist = dot3F4(n, point) + planeEqn.w;
	*closestPointOnFace = point - dist * n;
	return dist;
}

__device__ bool IsPointInPolygon(b4_cuFloat4 p, const btGpuFace* face, const b4_cuFloat4* baseVertex,
								 const int* convexIndices, b4_cuFloat4* out)
{
	b4_cuFloat4 a;
	b4_cuFloat4 b;
	b4_cuFloat4 ab;
	b4_cuFloat4 ap;
	b4_cuFloat4 v;

	b4_cuFloat4 plane = b4_cuMakeFloat4(face->m_plane.x, face->m_plane.y, face->m_plane.z, 0.f);

	if (face->m_numIndices < 2)
		return false;

	b4_cuFloat4 v0 = baseVertex[convexIndices[face->m_indexOffset + face->m_numIndices - 1]];

	b = v0;

	for (unsigned i = 0; i != face->m_numIndices; ++i)
	{
		a = b;
		b4_cuFloat4 vi = baseVertex[convexIndices[face->m_indexOffset + i]];
		b = vi;
		ab = b - a;
		ap = p - a;
		v = cross3(ab, plane);

		if (dot(ap, v) > 0.f)
		{
			float ab_m2 = dot(ab, ab);
			float rt = ab_m2 != 0.f ? dot(ab, ap) / ab_m2 : 0.f;
			if (rt <= 0.f)
			{
				*out = a;
			}
			else if (rt >= 1.f)
			{
				*out = b;
			}
			else
			{
				float s = 1.f - rt;
				out[0].x = s * a.x + rt * b.x;
				out[0].y = s * a.y + rt * b.y;
				out[0].z = s * a.z + rt * b.z;
			}
			return false;
		}
	}
	return true;
}

//	The point of a convex face's polygon closest to p (p in the hull's frame), when p's projection on the face's plane
//	lies outside the polygon: the nearest point of the edges p lies outside of. Returns false when it lies inside.
__device__ bool closestOnFacePolygon(b4_cuFloat4 p, const btGpuFace& face, const b4_cuFloat4* baseVertex,
									 const int* convexIndices, b4_cuFloat4* out)
{
	const b4_cuFloat4 plane = b4_cuMakeFloat4(face.m_plane.x, face.m_plane.y, face.m_plane.z, 0.f);
	if (face.m_numIndices < 2)
		return false;
	bool outside = false;
	float best = 1e30f;
	b4_cuFloat4 b = baseVertex[convexIndices[face.m_indexOffset + face.m_numIndices - 1]];
	for (int i = 0; i < face.m_numIndices; ++i)
	{
		const b4_cuFloat4 a = b;
		b = baseVertex[convexIndices[face.m_indexOffset + i]];
		b4_cuFloat4 ab = b - a, ap = p - a;
		ab.w = ap.w = 0.f;
		if (dot3F4(ap, cross3(ab, plane)) <= 0.f)
			continue;
		outside = true;
		const float ab2 = dot3F4(ab, ab);
		const float t = ab2 > 0.f ? fminf(fmaxf(dot3F4(ab, ap) / ab2, 0.f), 1.f) : 0.f;
		b4_cuFloat4 q = a + ab * t, d = p - q;
		q.w = d.w = 0.f;
		const float d2 = dot3F4(d, d);
		if (d2 < best)
		{
			best = d2;
			*out = q;
		}
	}
	return outside;
}

__device__ void computeContactSphereConvex(int pairIndex, int bodyIndexA, int bodyIndexB, int collidableIndexA,
										   int collidableIndexB, const BodyData* rigidBodies,
										   const btCollidableGpu* collidables, const ConvexPolyhedronCL* convexShapes,
										   const b4_cuFloat4* convexVertices, const int* convexIndices,
										   const btGpuFace* faces, struct b4_cuContact4Data* __restrict__ globalContactsOut,
										   volatile int* nGlobalContactsOut, int maxContactCapacity,
										   b4_cuFloat4 spherePos2, float radius, b4_cuFloat4 pos, b4_cuFloat4 quat,
										   float speculativeDistance = 0.f, int childIndexSphere = -1,
										   int childIndexConvex = -1, bool convexIsBodyA = false)
{
	b4_cuFloat4 invPos;
	b4_cuFloat4 invOrn;

	trInverse(pos, quat, &invPos, &invOrn);

	b4_cuFloat4 spherePos = transform(&spherePos2, &invPos, &invOrn);

	int shapeIndex = collidables[collidableIndexB].m_shapeIndex;
	int numFaces = convexShapes[shapeIndex].m_numFaces;
	b4_cuFloat4 closestPnt = b4_cuMakeFloat4(0, 0, 0, 0);
	b4_cuFloat4 hitNormalWorld = b4_cuMakeFloat4(0, 0, 0, 0);
	//	A centre outside the hull is separated by the smallest distance to the polygons of the faces it lies outside
	//	of (the closest point lies on one of them). The original took the largest: near a flat edge (a polygonal
	//	cylinder's, say) the centre is also outside the neighbouring face's plane, and the distance to that face's
	//	far vertex won, turning the normal almost tangential - or, beyond the radius, dropping a touching contact.
	//	A centre inside every face plane uses the least deep face, as the original.
	float minDist = -1000000.f;
	float outsideDist = 1e30f;
	b4_cuFloat4 outsidePnt = closestPnt, outsideNormal = hitNormalWorld;
	bool bCollide = true;
	const b4_cuFloat4* baseVertex = &convexVertices[convexShapes[shapeIndex].m_vertexOffset];

	for (int f = 0; f < numFaces; f++)
	{
		btGpuFace face = faces[convexShapes[shapeIndex].m_faceOffset + f];

		// set up a plane equation
		b4_cuFloat4 planeEqn;
		b4_cuFloat4 n1 = face.m_plane;
		n1.w = 0.f;
		planeEqn = n1;
		planeEqn.w = face.m_plane.w;

		// compute a signed distance from the vertex in cloth to the face of rigidbody.
		b4_cuFloat4 pntReturn;
		float dist = signedDistanceFromPointToPlane(spherePos, planeEqn, &pntReturn);

		// If the distance is beyond radius + speculative reach, the plane is a separating plane.
		if (dist > radius + speculativeDistance)
		{
			bCollide = false;
			break;
		}

		if (dist > 0)
		{
			//	The face's polygon point closest to the centre: its plane point, or the nearest point of the edges
			//	the centre lies outside of (a zero offset: the centre is on an edge, so use the face's normal).
			float candidate = dist;
			b4_cuFloat4 point = pntReturn, normal = planeEqn;
			b4_cuFloat4 out = b4_cuMakeFloat4(0, 0, 0, 0);
			if (closestOnFacePolygon(spherePos, face, baseVertex, convexIndices, &out))
			{
				b4_cuFloat4 tmp = spherePos - out;
				tmp.w = 0.f;
				const float l2 = dot3F4(tmp, tmp);
				if (l2 >= 1.e-12f)
				{
					candidate = sqrtf(l2);
					point = out;
					normal = tmp / candidate;
				}
			}
			if (candidate < outsideDist)
			{
				outsideDist = candidate;
				outsidePnt = point;
				outsideNormal = normal;
			}
		}
		else
		{
			if (dist > minDist)
			{
				minDist = dist;
				closestPnt = pntReturn;
				//	The .cl writes `hitNormalWorld.xyz = planeEqn.xyz`, which
				//	leaves w untouched.
				hitNormalWorld.x = planeEqn.x;
				hitNormalWorld.y = planeEqn.y;
				hitNormalWorld.z = planeEqn.z;
			}
		}
	}
	if (bCollide && outsideDist < 1e29f)
	{
		minDist = outsideDist;
		closestPnt = outsidePnt;
		hitNormalWorld = outsideNormal;
	}

	if (bCollide && minDist > -10000)
	{
		b4_cuFloat4 normalOnSurfaceB1 = qtRotate(quat, -hitNormalWorld);
		b4_cuFloat4 pOnB1 = transform(&closestPnt, &pos, &quat);

		float actualDepth = minDist - radius;
		if (actualDepth <= speculativeDistance)
		{
			pOnB1.w = actualDepth;

			int dstIdx;
			AppendInc((int*)nGlobalContactsOut, dstIdx);

			// Count every contact so the caller can grow and retry, but only
			// write into the currently allocated contact buffer.
			if (dstIdx < maxContactCapacity)
			{
				struct b4_cuContact4Data* c = &globalContactsOut[dstIdx];
				c->m_restituitionCoeffCmp = (0.f * 0xffff);
				c->m_frictionCoeffCmp = (0.7f * 0xffff);
				c->m_batchIdx = pairIndex;
				if (!convexIsBodyA)
				{
					//	A the sphere, B the convex.
					c->m_worldNormalOnB = -normalOnSurfaceB1;
					c->m_bodyAPtrAndSignBit = rigidBodies[bodyIndexA].m_invMass == 0 ? -bodyIndexA : bodyIndexA;
					c->m_bodyBPtrAndSignBit = rigidBodies[bodyIndexB].m_invMass == 0 ? -bodyIndexB : bodyIndexB;
					c->m_worldPosB[0] = pOnB1;
					c->m_childIndexA = childIndexSphere;
					c->m_childIndexB = childIndexConvex;
				}
				else
				{
					//	A compound pair whose first body is the convex: keep the pair's orientation (the PGS
					//	manifold model keys a manifold by its bodies and child indices, and the hull-hull children of the same
					//	pair arrive that way). The point on B is on the sphere's surface, the normal flips.
					c->m_worldNormalOnB = normalOnSurfaceB1;
					c->m_bodyAPtrAndSignBit = rigidBodies[bodyIndexB].m_invMass == 0 ? -bodyIndexB : bodyIndexB;
					c->m_bodyBPtrAndSignBit = rigidBodies[bodyIndexA].m_invMass == 0 ? -bodyIndexA : bodyIndexA;
					b4_cuFloat4 pOnSphere = spherePos2 + normalOnSurfaceB1 * radius;
					pOnSphere.w = actualDepth;
					c->m_worldPosB[0] = pOnSphere;
					c->m_childIndexA = childIndexConvex;
					c->m_childIndexB = childIndexSphere;
				}

				GET_NPOINTS(*c) = 1;
			}
		}
	}  //if (hasCollision)
}

//	The support of a hull on a plane (planeSupportPoints, computeContactPlaneConvex).
//	Heights within this of each other count as the same [m]: which vertices make the manifold must not follow the
//	soft contacts' load or noise, which leave a resting support's corners some hundredths of a millimetre apart.
#define B4_PLANE_SUPPORT_TOUCH 1.0e-4f
//	cos(3 degrees): the hull's faces this close to facing the plane are its support - a flat support of a real part is
//	a few faces a fraction of a degree apart - and all of a face landing at an angle, or rocking (a manifold of two or
//	more points is recycled while its pair turns up to 3 degrees, PGS recycleMultiDegrees).
#define B4_PLANE_SUPPORT_FACING 0.99862953f
//	tan(1 degree): slopes within this of the least count as the same, and of those vertices the farthest is taken.
#define B4_PLANE_SUPPORT_TIE 0.017455065f
//	A vertex is farther than the best so far when it is by this factor (squared distances; linear ones its root): of
//	vertices about as far, the first in the hull's order stays, the same one from step to step, unless one is lower
//	by more than B4_PLANE_SUPPORT_TOUCH.
#define B4_PLANE_SUPPORT_FARTHER2 1.001f
#define B4_PLANE_SUPPORT_FARTHER 1.0005f

//	A vertex's height above the deepest one, base, along up (out of the plane, in the hull's frame).
__device__ __forceinline__ float planeSupportHeight(b4_cuFloat4 up, b4_cuFloat4 base, b4_cuFloat4 p)
{
	return dot3F4(up, p - base);
}

//	A vector's part across up: along the plane.
__device__ __forceinline__ b4_cuFloat4 planeSupportAcross(b4_cuFloat4 up, b4_cuFloat4 d)
{
	return d - dot3F4(d, up) * up;
}

//	The number of support vertices face f contributes: all of its, if it faces the plane within 3 degrees (up: out of
//	the plane); f = -1 is the deepest vertex alone.
__device__ __forceinline__ int planeSupportFaceCount(const btGpuFace* faces, int f, b4_cuFloat4 up)
{
	if (f < 0)
		return 1;
	return -dot3F4(faces[f].m_plane, up) >= B4_PLANE_SUPPORT_FACING ? faces[f].m_numIndices : 0;
}

//	The k-th support vertex of face f (f = -1: the deepest vertex).
__device__ __forceinline__ int planeSupportVertex(const btGpuFace* faces, const int* indices, int f, int k, int deepest)
{
	return f < 0 ? deepest : indices[faces[f].m_indexOffset + k];
}

//	Whether a vertex h above the deepest may be one of the manifold's where the support has none: it touches with the
//	deepest, or it is within reach (the world's speculative distance) of the plane. (Not any vertex the hull would
//	come down on turning a little: such points a rolling polygon's manifold had ahead of it braked it, the solver
//	taking them to close their gap in a sub-step at the speed they approach with.)
__device__ __forceinline__ bool planeSupportCandidate(float h, float separation, float reach)
{
	return h <= B4_PLANE_SUPPORT_TOUCH || separation < reach;
}

//	Whether a vertex at distance d (squared or not, as best) and height h beats the best so far, at bestD and bestH:
//	it is farther, by the factor, or about as far and lower by more than B4_PLANE_SUPPORT_TOUCH.
__device__ __forceinline__ bool planeSupportBeats(float d, float h, float bestD, float bestH, float factor)
{
	return d > bestD * factor || (d * factor >= bestD && h < bestH - B4_PLANE_SUPPORT_TOUCH);
}

//	The manifold's vertices (up to four, their indices in idx) of a hull of n vertices v and numFaces faces (its own
//	frame; indices: the faces' vertex indices) on a plane, up: the plane's normal out of it in the hull's frame,
//	deepest: the hull's deepest vertex, separation0 its separation, spread: the distance along the plane below which
//	two vertices are one.
//	The support is the deepest vertex and the vertices of all the faces that face the plane within 3 degrees, not one
//	face's: a flat support of a real part is a few faces a fraction of a degree apart, whose one most facing the plane
//	- a sliver of the support - gave the manifold, and turned from one to another as the part rocked by hundredths of a
//	degree; and a flat face landing at an angle, or rocking, is all of it. Two of its corners come first, about the
//	farthest apart: p0, the farthest from its first vertex, and p1, the farthest from p0 - not from the deepest vertex,
//	which noise picks among a flat support's - unless p0 is higher than the deepest by more than
//	B4_PLANE_SUPPORT_TOUCH, which is then p0. Then on either side of the line through them, the support's vertex
//	farthest from it. Where the support has none (a hull on an edge or a corner), touching vertices or those within
//	reach (planeSupportCandidate): of them the one the hull comes down on first turning about that line, or about p0
//	for p1 (the least slope, the farthest of those within B4_PLANE_SUPPORT_TIE of it). The ones above the plane are
//	speculative contacts, which the solver lets close but not cross: the support is the manifold's from its first
//	touch, which contact recycling then reuses. (The
//	manifold had only the vertices of that face inside the plane: a flat face landing from 2 mm touched first at one
//	end, and recycled, that manifold tipped a part standing 3.7 mm inside its support polygon.)
__device__ int planeSupportPoints(const b4_cuFloat4* v, int n, const btGpuFace* faces, int numFaces,
								  const int* indices, b4_cuFloat4 up, int deepest, float separation0, float reach,
								  float spread, int* idx)
{
	const b4_cuFloat4 base = v[deepest];
	const float spread2 = spread * spread;

	//	p0: of the support, the farthest from its first vertex
	int first = -1;
	for (int f = 0; f < numFaces && first < 0; f++)
		if (planeSupportFaceCount(faces, f, up) > 0)
			first = planeSupportVertex(faces, indices, f, 0, deepest);
	if (first < 0)
		first = deepest;
	int p0 = deepest;
	{
		float best = spread2, bestH = FLT_MAX;
		for (int f = -1; f < numFaces; f++)
		{
			const int count = planeSupportFaceCount(faces, f, up);
			for (int k = 0; k < count; k++)
			{
				const int i = planeSupportVertex(faces, indices, f, k, deepest);
				const float h = planeSupportHeight(up, base, v[i]);
				const b4_cuFloat4 d = planeSupportAcross(up, v[i] - v[first]);
				const float l2 = dot3F4(d, d);
				if (planeSupportBeats(l2, h, best, bestH, B4_PLANE_SUPPORT_FARTHER2))
				{
					best = l2;
					bestH = h;
					p0 = i;
				}
			}
		}
		if (bestH > B4_PLANE_SUPPORT_TOUCH)
			p0 = deepest;
	}
	idx[0] = p0;
	int count = 1;
	const float h0 = planeSupportHeight(up, base, v[p0]);

	//	p1: of the support, the farthest from p0; with none apart from it, of the candidates the one the hull comes
	//	down on turning about p0
	int p1 = -1;
	{
		float best = spread2, bestH = FLT_MAX;
		for (int f = -1; f < numFaces; f++)
		{
			const int count = planeSupportFaceCount(faces, f, up);
			for (int k = 0; k < count; k++)
			{
				const int i = planeSupportVertex(faces, indices, f, k, deepest);
				const float h = planeSupportHeight(up, base, v[i]);
				const b4_cuFloat4 d = planeSupportAcross(up, v[i] - v[p0]);
				const float l2 = dot3F4(d, d);
				if (l2 > spread2 && planeSupportBeats(l2, h, best, bestH, B4_PLANE_SUPPORT_FARTHER2))
				{
					best = l2;
					bestH = h;
					p1 = i;
				}
			}
		}
	}
	if (p1 < 0)
	{
		float least = FLT_MAX;
		for (int pass = 0; pass < 2; pass++)
		{
			float best = spread2;
			for (int i = 0; i < n; i++)
			{
				const float h = planeSupportHeight(up, base, v[i]);
				const b4_cuFloat4 d = planeSupportAcross(up, v[i] - v[p0]);
				const float l2 = dot3F4(d, d);
				if (l2 <= spread2 || !planeSupportCandidate(h, separation0 + h, reach))
					continue;
				const float slope = (h - h0) / sqrtf(l2);
				if (pass == 0)
					least = fminf(least, slope);
				else if (slope <= least + B4_PLANE_SUPPORT_TIE && l2 > best * B4_PLANE_SUPPORT_FARTHER2)
				{
					best = l2;
					p1 = i;
				}
			}
			if (least == FLT_MAX)
				break;
		}
	}
	if (p1 < 0)
		return count;
	idx[count++] = p1;

	//	p2, p3: on either side of the line through p0 and p1, the support's vertex farthest from it, or with none, of
	//	the candidates the one the hull comes down on turning about it
	const b4_cuFloat4 edge = planeSupportAcross(up, v[p1] - v[p0]);
	const float invEdge2 = 1.f / dot3F4(edge, edge);
	const float invEdge = sqrtf(invEdge2);
	float farthest[2] = {spread, spread}, farthestH[2] = {FLT_MAX, FLT_MAX};
	int side[2] = {-1, -1};
	for (int f = -1; f < numFaces; f++)
	{
		const int count = planeSupportFaceCount(faces, f, up);
		for (int k = 0; k < count; k++)
		{
			const int i = planeSupportVertex(faces, indices, f, k, deepest);
			const float h = planeSupportHeight(up, base, v[i]);
			const float area = dot3F4(cross3(edge, planeSupportAcross(up, v[i] - v[p0])), up);
			const float distance = fabsf(area) * invEdge;
			const int s = area > 0.f ? 0 : 1;
			if (distance > spread && planeSupportBeats(distance, h, farthest[s], farthestH[s], B4_PLANE_SUPPORT_FARTHER))
			{
				farthest[s] = distance;
				farthestH[s] = h;
				side[s] = i;
			}
		}
	}
	if (side[0] < 0 || side[1] < 0)
	{
		const float h1 = planeSupportHeight(up, base, v[p1]);
		float least[2] = {FLT_MAX, FLT_MAX};
		for (int pass = 0; pass < 2; pass++)
		{
			for (int i = 0; i < n; i++)
			{
				const float h = planeSupportHeight(up, base, v[i]);
				const b4_cuFloat4 w = planeSupportAcross(up, v[i] - v[p0]);
				const float area = dot3F4(cross3(edge, w), up);
				const float distance = fabsf(area) * invEdge;
				const int s = area > 0.f ? 0 : 1;
				if (side[s] >= 0 && farthestH[s] != FLT_MAX)
					continue;
				if (distance <= spread || !planeSupportCandidate(h, separation0 + h, reach))
					continue;
				const float t = dot3F4(w, edge) * invEdge2;
				const float slope = (h - (h0 + t * (h1 - h0))) / distance;
				if (pass == 0)
					least[s] = fminf(least[s], slope);
				else if (slope <= least[s] + B4_PLANE_SUPPORT_TIE && distance > farthest[s] * B4_PLANE_SUPPORT_FARTHER)
				{
					farthest[s] = distance;
					side[s] = i;
				}
			}
		}
	}
	if (side[0] >= 0)
		idx[count++] = side[0];
	if (side[1] >= 0)
		idx[count++] = side[1];
	return count;
}

//	A hull vertex in the world frame, w: its distance to the plane.
__device__ __forceinline__ b4_cuFloat4 planeContactPoint(b4_cuFloat4 vtx, b4_cuFloat4 posB, Quaternion ornB,
														  b4_cuFloat4 invPosA, Quaternion invOrnA,
														  b4_cuFloat4 planeNormal, float planeConstant)
{
	b4_cuFloat4 vtxWorld = transform(&vtx, &posB, &ornB);
	b4_cuFloat4 vtxInPlane = transform(&vtxWorld, &invPosA, &invOrnA);
	vtxWorld.w = dot3F4(planeNormal, vtxInPlane) - planeConstant;
	return vtxWorld;
}

//	Plane against a convex hull: a contact once the hull's deepest vertex is within reach of the plane (the world's
//	convex speculative distance, b4_cuSpeculative; 0: inside it), of up to four of its vertices that span its support
//	(planeSupportPoints) - any number of them, from any of its faces. The ones above the plane are speculative
//	contacts, which the solver lets close but not cross. (Bullet's took the vertices already inside the plane, the
//	first 64 in vertex order: a peg dropped at 0.3 m/s sank 3 mm before it had a contact, and one landing on an end had
//	none at the other, which then fell through. Its reduction also replaced a corner of the manifold by the deepest
//	point, whichever was missing, and measured spread across the normal in the hull's frame. Then the hull's face
//	facing the plane the most gave the points, the first 64 of its vertices.)
//	childIndexA/B: the plane's and the hull's child shapes of compounds (-1: none), which key the manifold for the
//	determinism sort and the warm start: without them a compound's children on a plane were manifolds of one key.
__device__ int computeContactPlaneConvex(int pairIndex, int bodyIndexA, int bodyIndexB, int collidableIndexA,
										 int collidableIndexB, const BodyData* rigidBodies,
										 const btCollidableGpu* collidables, const ConvexPolyhedronCL* convexShapes,
										 const b4_cuFloat4* convexVertices, const int* convexIndices,
										 const btGpuFace* faces, struct b4_cuContact4Data* __restrict__ globalContactsOut,
										 volatile int* nGlobalContactsOut, int maxContactCapacity, b4_cuFloat4 posB,
										 Quaternion ornB, float reach, int childIndexA = -1, int childIndexB = -1)
{
	int resultIndex = -1;

	int shapeIndex = collidables[collidableIndexB].m_shapeIndex;
	const ConvexPolyhedronCL* hullB = &convexShapes[shapeIndex];

	b4_cuFloat4 posA;
	posA = rigidBodies[bodyIndexA].m_pos;
	Quaternion ornA;
	ornA = rigidBodies[bodyIndexA].m_quat;

	b4_cuFloat4 planeEq;
	planeEq = faces[collidables[collidableIndexA].m_shapeIndex].m_plane;
	b4_cuFloat4 planeNormal = b4_cuMakeFloat4(planeEq.x, planeEq.y, planeEq.z, 0.f);
	b4_cuFloat4 planeNormalWorld;
	planeNormalWorld = qtRotate(ornA, planeNormal);
	float planeConstant = planeEq.w;

	b4_cuFloat4 invPosA;
	Quaternion invOrnA;
	trInverse(posA, ornA, &invPosA, &invOrnA);
	b4_cuFloat4 invPosB;
	Quaternion invOrnB;
	b4_cuFloat4 planeInConvexPos1;
	Quaternion planeInConvexOrn1;
	{
		trInverse(posB, ornB, &invPosB, &invOrnB);
		trMul(invPosB, invOrnB, posA, ornA, &planeInConvexPos1, &planeInConvexOrn1);
	}

	//	(into the plane, in the hull's frame)
	b4_cuFloat4 planeNormalInConvex = qtRotate(planeInConvexOrn1, -planeNormal);

	int deepest = 0;
	float maxDot = -FLT_MAX;
	for (int i = 0; i < hullB->m_numVertices; i++)
	{
		float curDot = dot3F4(convexVertices[hullB->m_vertexOffset + i], planeNormalInConvex);
		if (curDot > maxDot)
		{
			maxDot = curDot;
			deepest = i;
		}
	}
	const b4_cuFloat4* hullVertices = &convexVertices[hullB->m_vertexOffset];
	const b4_cuFloat4 deepestPoint =
		planeContactPoint(hullVertices[deepest], posB, ornB, invPosA, invOrnA, planeNormal, planeConstant);
	if (!(deepestPoint.w < reach))
		return resultIndex;

	//	(vertices closer than a millionth of the hull's size along the plane are one: of its deepest vertex's distance
	//	from its origin, or of a metre)
	const b4_cuFloat4 deepestVertex = hullVertices[deepest];
	const float spread = 1e-6f * fmaxf(1.f, sqrtf(dot3F4(deepestVertex, deepestVertex)));
	int contactIdx[4];
	const int numReducedPoints =
		planeSupportPoints(hullVertices, hullB->m_numVertices, &faces[hullB->m_faceOffset], hullB->m_numFaces,
						   convexIndices, -planeNormalInConvex, deepest, deepestPoint.w, reach, spread, contactIdx);

	{
		int dstIdx;
		AppendInc((int*)nGlobalContactsOut, dstIdx);

		if (dstIdx < maxContactCapacity)
		{
			resultIndex = dstIdx;
			struct b4_cuContact4Data* c = &globalContactsOut[dstIdx];
			c->m_worldNormalOnB = -planeNormalWorld;
			c->m_restituitionCoeffCmp = (0.f * 0xffff);
			c->m_frictionCoeffCmp = (0.7f * 0xffff);
			c->m_batchIdx = pairIndex;
			c->m_bodyAPtrAndSignBit = rigidBodies[bodyIndexA].m_invMass == 0 ? -bodyIndexA : bodyIndexA;
			c->m_bodyBPtrAndSignBit = rigidBodies[bodyIndexB].m_invMass == 0 ? -bodyIndexB : bodyIndexB;
			c->m_childIndexA = childIndexA;
			c->m_childIndexB = childIndexB;

			for (int k = 0; k < numReducedPoints; k++)
				c->m_worldPosB[k] = contactIdx[k] == deepest
										? deepestPoint
										: planeContactPoint(hullVertices[contactIdx[k]], posB, ornB, invPosA, invOrnA,
															planeNormal, planeConstant);

			GET_NPOINTS(*c) = numReducedPoints;
		}  //if (dstIdx < numPairs)
	}

	return resultIndex;
}

__device__ void computeContactPlaneSphere(int pairIndex, int bodyIndexA, int bodyIndexB, int collidableIndexA,
										  int collidableIndexB, const BodyData* rigidBodies,
										  const btCollidableGpu* collidables, const btGpuFace* faces,
										  struct b4_cuContact4Data* __restrict__ globalContactsOut,
										  volatile int* nGlobalContactsOut, int maxContactCapacity, float reach,
										  const b4_cuFloat4* childSpherePos = nullptr, int childIndexSphere = -1)
{
	b4_cuFloat4 planeEq = faces[collidables[collidableIndexA].m_shapeIndex].m_plane;
	float radius = collidables[collidableIndexB].m_radius;
	b4_cuFloat4 posA1 = rigidBodies[bodyIndexA].m_pos;
	b4_cuFloat4 ornA1 = rigidBodies[bodyIndexA].m_quat;
	//	A sphere that is a child of a compound sits at the child's world position, not the body's.
	b4_cuFloat4 posB1 = childSpherePos ? *childSpherePos : rigidBodies[bodyIndexB].m_pos;
	b4_cuFloat4 ornB1 = rigidBodies[bodyIndexB].m_quat;

	bool hasCollision = false;
	b4_cuFloat4 planeNormal1 = b4_cuMakeFloat4(planeEq.x, planeEq.y, planeEq.z, 0.f);
	float planeConstant = planeEq.w;
	b4_cuFloat4 convexInPlaneTransPos1;
	Quaternion convexInPlaneTransOrn1;
	{
		b4_cuFloat4 invPosA;
		Quaternion invOrnA;
		trInverse(posA1, ornA1, &invPosA, &invOrnA);
		trMul(invPosA, invOrnA, posB1, ornB1, &convexInPlaneTransPos1, &convexInPlaneTransOrn1);
	}
	b4_cuFloat4 planeInConvexPos1;
	Quaternion planeInConvexOrn1;
	{
		b4_cuFloat4 invPosB;
		Quaternion invOrnB;
		trInverse(posB1, ornB1, &invPosB, &invOrnB);
		trMul(invPosB, invOrnB, posA1, ornA1, &planeInConvexPos1, &planeInConvexOrn1);
	}
	b4_cuFloat4 vtx1 = qtRotate(planeInConvexOrn1, -planeNormal1) * radius;
	b4_cuFloat4 vtxInPlane1 = transform(&vtx1, &convexInPlaneTransPos1, &convexInPlaneTransOrn1);
	float distance = dot3F4(planeNormal1, vtxInPlane1) - planeConstant;
	hasCollision = distance < reach;
	if (hasCollision)
	{
		b4_cuFloat4 vtxInPlaneProjected1 = vtxInPlane1 - distance * planeNormal1;
		b4_cuFloat4 vtxInPlaneWorld1 = transform(&vtxInPlaneProjected1, &posA1, &ornA1);
		b4_cuFloat4 normalOnSurfaceB1 = qtRotate(ornA1, planeNormal1);
		b4_cuFloat4 pOnB1 = vtxInPlaneWorld1 + normalOnSurfaceB1 * distance;
		pOnB1.w = distance;

		int dstIdx;
		AppendInc((int*)nGlobalContactsOut, dstIdx);

		if (dstIdx < maxContactCapacity)
		{
			struct b4_cuContact4Data* c = &globalContactsOut[dstIdx];
			c->m_worldNormalOnB = -normalOnSurfaceB1;
			c->m_restituitionCoeffCmp = (0.f * 0xffff);
			c->m_frictionCoeffCmp = (0.7f * 0xffff);
			c->m_batchIdx = pairIndex;
			c->m_bodyAPtrAndSignBit = rigidBodies[bodyIndexA].m_invMass == 0 ? -bodyIndexA : bodyIndexA;
			c->m_bodyBPtrAndSignBit = rigidBodies[bodyIndexB].m_invMass == 0 ? -bodyIndexB : bodyIndexB;
			c->m_worldPosB[0] = pOnB1;
			c->m_childIndexA = -1;
			c->m_childIndexB = childIndexSphere;
			GET_NPOINTS(*c) = 1;
		}  //if (dstIdx < numPairs)
	}      //if (hasCollision)
}

// --- capsules --------------------------------------------------------------------------------------------------
//
//	A capsule (B4_CU_SHAPE_CAPSULE) is the set of points within m_radius of a segment along its local z axis, from
//	-m_height to +m_height. Its contacts are closed form, one manifold per pair in the pair's orientation (its bodies
//	and child indices, as the PGS manifold model keys manifolds): against a plane the segment's ends, against a sphere
//	the closest point of the segment, against another capsule the closest points of the segments, or two when they lie
//	side by side, against a convex hull the ends and the middle of the segment as spheres (approximately: exact
//	where the capsule lies on a face), and against a triangle of a mesh (findConcaveSphereContactsKernel) the ends of
//	the part of the segment over the triangle, or else the closest points of the segment and the triangle's edges. Each
//	reaches the spheres' speculative distance.

#define B4_CU_SHAPE_CAPSULE B4_NP_SHAPE_CAPSULE

//	Up to four points, as a pair's contact: the normal points from B to A, the points are on B's surface, with w their
//	separation along the normal (negative: penetration).
struct CapsuleManifold
{
	b4_cuFloat4 normal;
	b4_cuFloat4 points[4];
	int count;
};

__device__ __forceinline__ float capsuleDot(b4_cuFloat4 a, b4_cuFloat4 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

__device__ __forceinline__ b4_cuFloat4 capsuleVec(b4_cuFloat4 a)
{
	a.w = 0.f;
	return a;
}

__device__ __forceinline__ void capsuleSegment(b4_cuFloat4 pos, Quaternion orn, float halfHeight, b4_cuFloat4* p0,
											   b4_cuFloat4* p1)
{
	const b4_cuFloat4 axis = capsuleVec(qtRotate(orn, b4_cuMakeFloat4(0.f, 0.f, halfHeight, 0.f)));
	pos.w = 0.f;
	*p0 = pos - axis;
	*p1 = pos + axis;
}

__device__ __forceinline__ b4_cuFloat4 capsuleClosestOnSegment(b4_cuFloat4 a, b4_cuFloat4 b, b4_cuFloat4 p)
{
	const b4_cuFloat4 d = b - a;
	const float dd = capsuleDot(d, d);
	const float t = dd > 1e-20f ? fminf(fmaxf(capsuleDot(p - a, d) / dd, 0.f), 1.f) : 0.f;
	return a + d * t;
}

//	A unit vector perpendicular to d (not zero), the one closest to hint if that is not along d.
__device__ __forceinline__ b4_cuFloat4 capsulePerpendicular(b4_cuFloat4 d, b4_cuFloat4 hint)
{
	const float dd = capsuleDot(d, d);
	b4_cuFloat4 v = dd > 1e-20f ? hint - d * (capsuleDot(hint, d) / dd) : hint;
	float l2 = capsuleDot(v, v);
	if (l2 < 1e-12f)
	{
		//	(hint along d, or zero: any perpendicular)
		v = fabsf(d.x) < 0.57f ? b4_cuMakeFloat4(0.f, d.z, -d.y, 0.f) : b4_cuMakeFloat4(d.z, 0.f, -d.x, 0.f);
		if (dd < 1e-20f)
			v = b4_cuMakeFloat4(0.f, 0.f, 1.f, 0.f);
		l2 = capsuleDot(v, v);
	}
	return v * (1.f / sqrtf(l2));
}

//	The closest points c1 = p1 + s (q1 - p1) and c2 = p2 + t (q2 - p2) of two segments (Ericson, Real-Time Collision
//	Detection, 5.1.9).
__device__ void capsuleClosestSegments(b4_cuFloat4 p1, b4_cuFloat4 q1, b4_cuFloat4 p2, b4_cuFloat4 q2,
									   b4_cuFloat4* c1, b4_cuFloat4* c2)
{
	const b4_cuFloat4 d1 = q1 - p1, d2 = q2 - p2, r = p1 - p2;
	const float a = capsuleDot(d1, d1), e = capsuleDot(d2, d2), f = capsuleDot(d2, r);
	const float eps = 1e-20f;
	float s = 0.f, t = 0.f;
	if (a <= eps && e <= eps)
	{
	}
	else if (a <= eps)
	{
		t = fminf(fmaxf(f / e, 0.f), 1.f);
	}
	else
	{
		const float c = capsuleDot(d1, r);
		if (e <= eps)
		{
			s = fminf(fmaxf(-c / a, 0.f), 1.f);
		}
		else
		{
			const float b = capsuleDot(d1, d2);
			const float denom = a * e - b * b;
			s = denom > 1e-7f * a * e ? fminf(fmaxf((b * f - c * e) / denom, 0.f), 1.f) : 0.f;
			t = (b * s + f) / e;
			if (t < 0.f)
			{
				t = 0.f;
				s = fminf(fmaxf(-c / a, 0.f), 1.f);
			}
			else if (t > 1.f)
			{
				t = 1.f;
				s = fminf(fmaxf((b - c) / a, 0.f), 1.f);
			}
		}
	}
	*c1 = p1 + d1 * s;
	*c2 = p2 + d2 * t;
}

//	A capsule (A: segment a0 a1, radius ra) against a plane (B: its body's pose and plane, n . x = constant in the
//	body's frame): the segment's ends within reach.
__device__ void capsulePlaneManifold(b4_cuFloat4 a0, b4_cuFloat4 a1, float ra, b4_cuFloat4 planePos, Quaternion planeOrn,
									 b4_cuFloat4 planeEq, float reach, CapsuleManifold* m)
{
	const b4_cuFloat4 nLocal = b4_cuMakeFloat4(planeEq.x, planeEq.y, planeEq.z, 0.f);
	const b4_cuFloat4 n = capsuleVec(qtRotate(planeOrn, nLocal));
	planePos.w = 0.f;
	//	a point of the plane in the world
	const b4_cuFloat4 origin = planePos + n * planeEq.w;
	m->normal = n;
	m->count = 0;
	const b4_cuFloat4 ends[2] = {a0, a1};
	for (int k = 0; k < 2; ++k)
	{
		const float distance = capsuleDot(ends[k] - origin, n);
		const float separation = distance - ra;
		if (separation < reach)
		{
			b4_cuFloat4 p = ends[k] - n * distance;
			p.w = separation;
			m->points[m->count++] = p;
		}
	}
}

//	A capsule (A) against a sphere (B: centre cb, radius rb).
__device__ void capsuleSphereManifold(b4_cuFloat4 a0, b4_cuFloat4 a1, float ra, b4_cuFloat4 cb, float rb, float reach,
									  CapsuleManifold* m)
{
	cb.w = 0.f;
	const b4_cuFloat4 q = capsuleClosestOnSegment(a0, a1, cb);
	const b4_cuFloat4 d = q - cb;
	const float len = sqrtf(capsuleDot(d, d));
	m->count = 0;
	const float separation = len - ra - rb;
	if (separation >= reach)
		return;
	m->normal = len > 1e-6f ? d * (1.f / len) : capsulePerpendicular(a1 - a0, b4_cuMakeFloat4(0.f, 0.f, 1.f, 0.f));
	b4_cuFloat4 p = cb + m->normal * rb;
	p.w = separation;
	m->points[m->count++] = p;
}

//	Two capsules (A: a0 a1 ra, B: b0 b1 rb): the closest points, and where the segments lie side by side (within about
//	11 degrees) both ends of their overlap along the common normal.
__device__ void capsuleCapsuleManifold(b4_cuFloat4 a0, b4_cuFloat4 a1, float ra, b4_cuFloat4 b0, b4_cuFloat4 b1,
									   float rb, b4_cuFloat4 centreA, b4_cuFloat4 centreB, float reach, CapsuleManifold* m)
{
	b4_cuFloat4 ca, cb;
	capsuleClosestSegments(a0, a1, b0, b1, &ca, &cb);
	const b4_cuFloat4 d = ca - cb;
	const float len = sqrtf(capsuleDot(d, d));
	m->count = 0;
	if (len - ra - rb >= reach)
		return;
	const b4_cuFloat4 da = a1 - a0, db = b1 - b0;
	b4_cuFloat4 n;
	if (len > 1e-6f)
	{
		n = d * (1.f / len);
	}
	else
	{
		//	(the segments cross: across both, towards A)
		b4_cuFloat4 c = cross3(capsuleVec(da), capsuleVec(db));
		const float l2 = capsuleDot(c, c);
		const b4_cuFloat4 towards = capsuleVec(centreA - centreB);
		if (l2 > 1e-12f * capsuleDot(da, da) * capsuleDot(db, db))
		{
			n = c * (1.f / sqrtf(l2));
			if (capsuleDot(n, towards) < 0.f)
				n = -n;
		}
		else
		{
			n = capsulePerpendicular(db, towards);
		}
	}
	n.w = 0.f;
	m->normal = n;
	const float laa = capsuleDot(da, da), lbb = capsuleDot(db, db);
	const float cosine = laa > 1e-20f && lbb > 1e-20f ? fabsf(capsuleDot(da, db)) / sqrtf(laa * lbb) : 0.f;
	if (cosine > 0.98f)
	{
		//	side by side: the part of A's segment over B's, its ends against their closest points of B's
		float t0 = capsuleDot(b0 - a0, da) / laa, t1 = capsuleDot(b1 - a0, da) / laa;
		const float lo = fmaxf(fminf(t0, t1), 0.f), hi = fminf(fmaxf(t0, t1), 1.f);
		if (hi - lo > 1e-3f)
		{
			const float ts[2] = {lo, hi};
			for (int k = 0; k < 2; ++k)
			{
				const b4_cuFloat4 pa = a0 + da * ts[k];
				const b4_cuFloat4 pb = capsuleClosestOnSegment(b0, b1, pa);
				const float separation = capsuleDot(pa - pb, n) - ra - rb;
				if (separation < reach)
				{
					b4_cuFloat4 p = pb + n * rb;
					p.w = separation;
					m->points[m->count++] = p;
				}
			}
			if (m->count)
				return;
		}
	}
	b4_cuFloat4 p = cb + n * rb;
	p.w = len - ra - rb;
	m->points[m->count++] = p;
}

//	A sphere (centre in the world) against a convex hull at pos, quat: the closest point of the hull's surface and its
//	outward normal (world), and the separation, if less than reach. A centre outside the hull is separated by the
//	smallest distance to the polygons of the faces it lies outside of (the closest point is on one of them); taking
//	the largest, as computeContactSphereConvex's search does, picks a far vertex of a neighbouring face near a flat
//	edge (a polygonal cylinder's, say) and turns the normal almost tangential. A centre inside every face plane
//	(deep penetration) uses the least deep face, as before.
__device__ bool sphereConvexQuery(b4_cuFloat4 centre, float radius, int collidableIndexHull,
								  const btCollidableGpu* collidables, const ConvexPolyhedronCL* convexShapes,
								  const b4_cuFloat4* convexVertices, const int* convexIndices, const btGpuFace* faces,
								  b4_cuFloat4 pos, Quaternion quat, float reach, b4_cuFloat4* pointOnHull,
								  b4_cuFloat4* normalOut, float* separation)
{
	b4_cuFloat4 invPos;
	Quaternion invOrn;
	pos.w = 0.f;
	centre.w = 0.f;
	trInverse(pos, quat, &invPos, &invOrn);
	const b4_cuFloat4 spherePos = transform(&centre, &invPos, &invOrn);
	const int shapeIndex = collidables[collidableIndexHull].m_shapeIndex;
	const int numFaces = convexShapes[shapeIndex].m_numFaces;
	const b4_cuFloat4* base = &convexVertices[convexShapes[shapeIndex].m_vertexOffset];
	b4_cuFloat4 closest = b4_cuMakeFloat4(0, 0, 0, 0), normal = b4_cuMakeFloat4(0, 0, 0, 0);
	b4_cuFloat4 insideClosest = closest, insideNormal = normal;
	float outsideDist = 1e30f, insideDist = -1e30f;
	const float far = radius + reach;
	for (int f = 0; f < numFaces; f++)
	{
		const btGpuFace face = faces[convexShapes[shapeIndex].m_faceOffset + f];
		const b4_cuFloat4 plane = face.m_plane;
		b4_cuFloat4 onPlane;
		const float dist = signedDistanceFromPointToPlane(spherePos, plane, &onPlane);
		//	A separating plane: the true distance is at least dist.
		if (dist > far)
			return false;
		const b4_cuFloat4 faceNormal = b4_cuMakeFloat4(plane.x, plane.y, plane.z, 0.f);
		if (dist > 0.f)
		{
			b4_cuFloat4 out = b4_cuMakeFloat4(0, 0, 0, 0);
			float candidate = dist;
			b4_cuFloat4 point = onPlane, n = faceNormal;
			if (closestOnFacePolygon(spherePos, face, base, convexIndices, &out))
			{
				b4_cuFloat4 tmp = spherePos - out;
				tmp.w = 0.f;
				const float l2 = capsuleDot(tmp, tmp);
				if (l2 >= 1e-12f)
				{
					candidate = sqrtf(l2);
					point = out;
					n = tmp * (1.f / candidate);
				}
			}
			if (candidate < outsideDist)
			{
				outsideDist = candidate;
				closest = point;
				normal = n;
			}
		}
		else if (dist > insideDist)
		{
			insideDist = dist;
			insideClosest = onPlane;
			insideNormal = faceNormal;
		}
	}
	const bool outside = outsideDist < 1e29f;
	if (!outside && insideDist < -1e29f)
		return false;
	const float distance = outside ? outsideDist : insideDist;
	if (!outside)
	{
		closest = insideClosest;
		normal = insideNormal;
	}
	if (distance - radius >= reach)
		return false;
	closest.w = 0.f;
	*pointOnHull = transform(&closest, &pos, &quat);
	pointOnHull->w = 0.f;
	*normalOut = capsuleVec(qtRotate(quat, normal));
	*separation = distance - radius;
	return true;
}

//	A capsule (A) against a convex hull (B): the segment's ends and middle as spheres, along the deepest one's normal.
//	(B4_CU_CAPSULE_HULL_SPHERES: an edge of the hull near the segment's inside is missed)
__device__ void capsuleConvexManifoldSpheres(b4_cuFloat4 a0, b4_cuFloat4 a1, float ra, int collidableIndexHull,
									  const btCollidableGpu* collidables, const ConvexPolyhedronCL* convexShapes,
									  const b4_cuFloat4* vertices, const int* indices, const btGpuFace* faces,
									  b4_cuFloat4 hullPos, Quaternion hullOrn, float reach, CapsuleManifold* m)
{
	const b4_cuFloat4 centres[3] = {a0, a1, (a0 + a1) * 0.5f};
	float deepest = 1e30f;
	m->count = 0;
	for (int k = 0; k < 3; ++k)
	{
		b4_cuFloat4 p, n;
		float separation;
		if (!sphereConvexQuery(centres[k], ra, collidableIndexHull, collidables, convexShapes, vertices, indices, faces,
							   hullPos, hullOrn, reach, &p, &n, &separation))
			continue;
		if (separation < deepest)
		{
			deepest = separation;
			m->normal = n;
		}
		p.w = separation;
		m->points[m->count++] = p;
	}
}

#ifdef B4_CPU
#define B4_CAPSULE_HULL_CALL
#else
//	(a call on a GPU, not inlined: the GJK would raise the registers of every primitive pair's kernel)
#define B4_CAPSULE_HULL_CALL __noinline__
#endif

//	Clips the segment s0 s1 (the hull's frame) to the side planes of a hull face, as Box3D's b3ClipSegmentToHullFace:
//	false if less than a segment is left. The side planes point out of the face whatever its winding (its centre).
__device__ bool capsuleClipToFace(b4_cuFloat4* s0, b4_cuFloat4* s1, const btGpuFace& face, const b4_cuFloat4* base,
								  const int* indices)
{
	const b4_cuFloat4 n = capsuleVec(face.m_plane);
	b4_cuFloat4 centre = b4_cuMakeFloat4(0.f, 0.f, 0.f, 0.f);
	for (int k = 0; k < face.m_numIndices; k++)
		centre = centre + capsuleVec(base[indices[face.m_indexOffset + k]]);
	centre = centre * (1.f / (float)face.m_numIndices);
	for (int k = 0; k < face.m_numIndices; k++)
	{
		const b4_cuFloat4 v0 = capsuleVec(base[indices[face.m_indexOffset + k]]);
		const b4_cuFloat4 v1 = capsuleVec(base[indices[face.m_indexOffset + (k + 1) % face.m_numIndices]]);
		b4_cuFloat4 side = cross3(v1 - v0, n);
		if (capsuleDot(side, centre - v0) > 0.f)
			side = side * -1.f;
		const float d0 = capsuleDot(side, *s0 - v0), d1 = capsuleDot(side, *s1 - v0);
		if (d0 > 0.f && d1 > 0.f)
			return false;
		if (d0 > 0.f)
			*s0 = *s0 + (*s1 - *s0) * (d0 / (d0 - d1));
		else if (d1 > 0.f)
			*s1 = *s0 + (*s1 - *s0) * (d0 / (d0 - d1));
	}
	return true;
}

//	Two points along a hull face's normal: the segment s0 s1 clipped to the face, if a point of it is within maxDistance
//	of the face's plane (Box3D's b3BuildHullFaceAndCapsuleContact, and its shallow case's two points). The points on
//	the hull's face, their separations those of the capsule's surface.
__device__ bool capsuleFaceContact(b4_cuFloat4 s0, b4_cuFloat4 s1, float ra, float maxDistance, const btGpuFace& face,
								   const b4_cuFloat4* base, const int* indices, b4_cuFloat4 points[2], float separations[2])
{
	if (!capsuleClipToFace(&s0, &s1, face, base, indices))
		return false;
	const b4_cuFloat4 n = capsuleVec(face.m_plane);
	const float d0 = capsuleDot(n, s0) + face.m_plane.w, d1 = capsuleDot(n, s1) + face.m_plane.w;
	if (d0 > maxDistance && d1 > maxDistance)
		return false;
	points[0] = s0 - n * d0;
	points[1] = s1 - n * d1;
	separations[0] = d0 - ra;
	separations[1] = d1 - ra;
	return true;
}

//	A capsule (A, its segment a0 a1 and radius ra) against a convex hull (B), as Box3D's b3CollideHullAndCapsule
//	(B4_CU_CAPSULE_HULL_BOX3D), or by GJK and EPA (B4_CU_CAPSULE_HULL_GJK); the manifold as capsuleConvexManifoldSpheres',
//	which it falls back on where these find nothing with the segment inside the hull.
//	(kEpa: compiled with the GJK and EPA mode; its polytope's arrays cost ~6.6 KB of stack and ~45 registers on a GPU,
//	so the default kernels are built without it: B4_CU_CAPSULE_HULL_GJK runs the kernels instantiated with it)
template <bool kEpa>
__device__ B4_CAPSULE_HULL_CALL void capsuleConvexManifoldExact(
	b4_cuFloat4 a0, b4_cuFloat4 a1, float ra, int collidableIndexHull, const btCollidableGpu* collidables,
	const ConvexPolyhedronCL* convexShapes, const b4_cuFloat4* vertices, const int* indices, const btGpuFace* faces,
	b4_cuFloat4 hullPos, Quaternion hullOrn, float reach, int mode, CapsuleManifold* m)
{
	m->count = 0;
	const ConvexPolyhedronCL& hull = convexShapes[collidables[collidableIndexHull].m_shapeIndex];
	const b4_cuFloat4* base = &vertices[hull.m_vertexOffset];
	const btGpuFace* hullFaces = &faces[hull.m_faceOffset];
	//	In the hull's frame
	b4_cuFloat4 invPos;
	Quaternion invOrn;
	trInverse(hullPos, hullOrn, &invPos, &invOrn);
	b4_cuFloat4 p = capsuleVec(a0), q = capsuleVec(a1);
	p = capsuleVec(transform(&p, &invPos, &invOrn));
	q = capsuleVec(transform(&q, &invPos, &invOrn));
	const float4 segment[2] = {make_float4(p.x, p.y, p.z, 0.f), make_float4(q.x, q.y, q.z, 0.f)};
	b4_gjk::Convex hullC, segmentC;
	hullC.points = reinterpret_cast<const float4*>(base);
	hullC.count = hull.m_numVertices;
	hullC.position = b4_gjk::zero3();
	hullC.orientation = b4_gjk::identityQuat();
	segmentC.points = segment;
	segmentC.count = 2;
	segmentC.position = b4_gjk::zero3();
	segmentC.orientation = b4_gjk::identityQuat();

	//	The hull's faces against the segment (its support against each): a face it is beyond by more than the radius and
	//	the reach separates them - no contact, as the distance would say, without it (most of the broadphase's pairs) -
	//	and the face of least penetration is the SAT's face axis when the segment touches the hull.
	int faceIndex = 0;
	float faceSeparation = -FLT_MAX;
	for (int f = 0; f < hull.m_numFaces; f++)
	{
		const b4_cuFloat4 plane = hullFaces[f].m_plane;
		const float d = fminf(capsuleDot(capsuleVec(plane), p), capsuleDot(capsuleVec(plane), q)) + plane.w;
		if (d > faceSeparation)
		{
			faceSeparation = d;
			faceIndex = f;
		}
	}
	if (faceSeparation - ra >= reach)
		return;

	b4_cuFloat4 normal = b4_cuMakeFloat4(0.f, 0.f, 0.f, 0.f), points[2];
	float separations[2];
	int count = 0;
	if (kEpa && mode == B4_CU_CAPSULE_HULL_GJK)
	{
		const b4_gjk::Result r = b4_gjk::bullet::signedDistance(hullC, segmentC);
		const b4_cuFloat4 n = b4_cuMakeFloat4(r.normal.x, r.normal.y, r.normal.z, 0.f);
		if ((r.status == b4_gjk::SEPARATED || r.status == b4_gjk::OVERLAP) && capsuleDot(n, n) > 0.25f)
		{
			if (r.distance - ra >= reach)
				return;
			normal = n;
			points[0] = b4_cuMakeFloat4(r.pointA.x, r.pointA.y, r.pointA.z, 0.f);
			separations[0] = r.distance - ra;
			count = 1;
		}
	}
	else
	{
		//	The segment's distance from the hull (without the radius): apart, the shallow case
		const b4_gjk::Result r = b4_gjk::jolt::distance(hullC, segmentC);
		const b4_cuFloat4 onHull = b4_cuMakeFloat4(r.pointA.x, r.pointA.y, r.pointA.z, 0.f);
		const b4_cuFloat4 onSegment = b4_cuMakeFloat4(r.pointB.x, r.pointB.y, r.pointB.z, 0.f);
		const b4_cuFloat4 delta = onSegment - onHull;
		const float distance = sqrtf(capsuleDot(delta, delta));
		if (r.status == b4_gjk::SEPARATED && distance > 100.f * FLT_EPSILON)
		{
			if (distance - ra >= reach)
				return;
			const b4_cuFloat4 n = delta * (1.f / distance);
			//	the hull's face most along it; two points if the closest points' difference is nearly its normal
			int refFace = 0;
			float best = -FLT_MAX;
			for (int f = 0; f < hull.m_numFaces; f++)
			{
				const float d = capsuleDot(capsuleVec(hullFaces[f].m_plane), n);
				if (d > best)
				{
					best = d;
					refFace = f;
				}
			}
			if (best > 0.998f &&
				capsuleFaceContact(p, q, ra, ra + reach, hullFaces[refFace], base, indices, points, separations))
			{
				normal = capsuleVec(hullFaces[refFace].m_plane);
				count = 2;
			}
			else
			{
				normal = n;
				points[0] = onHull;
				separations[0] = distance - ra;
				count = 1;
			}
		}
		else
		{
			//	The segment touches the hull: SAT, the hull's faces (faceSeparation, above) ...
			if (faceSeparation > ra)
				return;
			//	... and the cross products of its edges with the segment, each edge from both its faces (the hull's
			//	support along each, where Box3D's Gauss map keeps only the edges that can realize the axis)
			const b4_cuFloat4 e = q - p;
			const float eLen2 = capsuleDot(e, e);
			float edgeSeparation = -FLT_MAX;
			b4_cuFloat4 edgeAxis = b4_cuMakeFloat4(0.f, 0.f, 0.f, 0.f), edge0 = edgeAxis, edge1 = edgeAxis;
			for (int f = 0; f < hull.m_numFaces; f++)
			{
				const btGpuFace& face = hullFaces[f];
				for (int k = 0; k < face.m_numIndices; k++)
				{
					const b4_cuFloat4 v0 = capsuleVec(base[indices[face.m_indexOffset + k]]);
					const b4_cuFloat4 v1 = capsuleVec(base[indices[face.m_indexOffset + (k + 1) % face.m_numIndices]]);
					const b4_cuFloat4 h = v1 - v0;
					b4_cuFloat4 axis = cross3(h, e);
					const float axisLen2 = capsuleDot(axis, axis);
					//	(nearly parallel edges: Box3D's B3_PARALLEL_EDGE_TOL)
					if (axisLen2 <= 0.005f * 0.005f * capsuleDot(h, h) * eLen2 || axisLen2 < 1e-24f)
						continue;
					axis = axis * (1.f / sqrtf(axisLen2));
					float hullMin = FLT_MAX, hullMax = -FLT_MAX;
					for (int v = 0; v < hull.m_numVertices; v++)
					{
						const float d = capsuleDot(axis, capsuleVec(base[v]));
						hullMin = fminf(hullMin, d);
						hullMax = fmaxf(hullMax, d);
					}
					const float dp = capsuleDot(axis, p), dq = capsuleDot(axis, q);
					const float above = fminf(dp, dq) - hullMax, below = hullMin - fmaxf(dp, dq);
					const float separation = fmaxf(above, below);
					//	only the edge that supports the hull along the axis (parallel edges share the axis): Box3D's arcs
					//	on the Gauss map, which cross only for it
					const float onEdge = capsuleDot(axis, v0), support = above >= below ? hullMax : hullMin;
					if (fabsf(onEdge - support) > 1e-4f * (1.f + fabsf(support)))
						continue;
					if (separation > edgeSeparation)
					{
						edgeSeparation = separation;
						edgeAxis = above >= below ? axis : axis * -1.f;  //	from the hull towards the segment
						edge0 = v0;
						edge1 = v1;
					}
				}
			}
			if (edgeSeparation > ra)
				return;
			//	The face's two points, if the segment clipped to it is near it (Box3D: within its speculative distance)
			float faceContactSeparation = FLT_MAX;
			if (capsuleFaceContact(p, q, ra, reach, hullFaces[faceIndex], base, indices, points, separations))
			{
				normal = capsuleVec(hullFaces[faceIndex].m_plane);
				count = 2;
				faceContactSeparation = fminf(separations[0], separations[1]);
			}
			//	An edge's point instead, if there is no face contact or the edge's axis is better by a linear slop
			if (edgeSeparation > -FLT_MAX && (count == 0 || edgeSeparation - ra > faceContactSeparation + 0.005f))
			{
				//	the edge's and the segment's lines' closest points, within both (b3LineDistance, b3IsWithinSegments)
				const b4_cuFloat4 h = edge1 - edge0, w = edge0 - p;
				const float a = capsuleDot(h, h), b = capsuleDot(h, e), c = capsuleDot(h, w), f = capsuleDot(e, w);
				const float denom = a * eLen2 - b * b;
				if (denom > 1e-12f * a * eLen2)
				{
					const float s = (b * f - c * eLen2) / denom, t = (a * f - b * c) / denom;
					if (s >= 0.f && s <= 1.f && t >= 0.f && t <= 1.f)
					{
						const b4_cuFloat4 onEdge = edge0 + h * s, onSegment = p + e * t;
						normal = edgeAxis;
						points[0] = onEdge;
						separations[0] = capsuleDot(edgeAxis, onSegment - onEdge) - ra;
						count = 1;
					}
				}
			}
		}
	}
	if (count == 0)
	{
		//	(nothing found with the segment in the hull: as the original)
		capsuleConvexManifoldSpheres(a0, a1, ra, collidableIndexHull, collidables, convexShapes, vertices, indices, faces,
									 hullPos, hullOrn, reach, m);
		return;
	}
	m->normal = capsuleVec(qtRotate(hullOrn, normal));
	for (int k = 0; k < count; k++)
	{
		b4_cuFloat4 point = points[k];
		point.w = 0.f;
		point = transform(&point, &hullPos, &hullOrn);
		point.w = separations[k];
		m->points[k] = point;
	}
	m->count = count;
}

//	A capsule (A) against a convex hull (B), as b4_cuSpeculative::capsuleHullMode says (b4_CuCapsuleHullMode).
template <bool kEpa>
__device__ void capsuleConvexManifold(b4_cuFloat4 a0, b4_cuFloat4 a1, float ra, int collidableIndexHull,
									  const btCollidableGpu* collidables, const ConvexPolyhedronCL* convexShapes,
									  const b4_cuFloat4* vertices, const int* indices, const btGpuFace* faces,
									  b4_cuFloat4 hullPos, Quaternion hullOrn, float reach, int mode, CapsuleManifold* m)
{
	if (mode == B4_CU_CAPSULE_HULL_SPHERES)
		capsuleConvexManifoldSpheres(a0, a1, ra, collidableIndexHull, collidables, convexShapes, vertices, indices, faces,
									 hullPos, hullOrn, reach, m);
	else
		capsuleConvexManifoldExact<kEpa>(a0, a1, ra, collidableIndexHull, collidables, convexShapes, vertices, indices, faces,
								   hullPos, hullOrn, reach, mode, m);
}

//	Writes a capsule's manifold (m: the capsule as A, its normal from the other shape towards the capsule, its points on
//	the other shape) as the pair's contact, in the pair's orientation: the capsule is body A (capsuleA) or body B,
//	childA and childB the pair's child indices.
__device__ void emitCapsuleManifold(CapsuleManifold m, bool capsuleA, int pairIndex, int bodyIndexA, int bodyIndexB,
									int childA, int childB, const BodyData* rigidBodies,
									struct b4_cuContact4Data* __restrict__ globalContactsOut,
									volatile int* nGlobalContactsOut, int maxContactCapacity)
{
	if (m.count <= 0)
		return;
	if (!capsuleA)
	{
		//	the pair's B is the capsule: the normal from it, the points on its surface
		for (int k = 0; k < m.count; ++k)
		{
			const float separation = m.points[k].w;
			m.points[k] = m.points[k] + m.normal * separation;
			m.points[k].w = separation;
		}
		m.normal = -m.normal;
		m.normal.w = 0.f;
	}
	int dstIdx;
	AppendInc((int*)nGlobalContactsOut, dstIdx);
	if (dstIdx >= maxContactCapacity)
		return;
	struct b4_cuContact4Data* c = &globalContactsOut[dstIdx];
	c->m_worldNormalOnB = m.normal;
	c->m_restituitionCoeffCmp = (0.f * 0xffff);
	c->m_frictionCoeffCmp = (0.7f * 0xffff);
	c->m_batchIdx = pairIndex;
	c->m_bodyAPtrAndSignBit = rigidBodies[bodyIndexA].m_invMass == 0 ? -bodyIndexA : bodyIndexA;
	c->m_bodyBPtrAndSignBit = rigidBodies[bodyIndexB].m_invMass == 0 ? -bodyIndexB : bodyIndexB;
	for (int k = 0; k < m.count; ++k)
		c->m_worldPosB[k] = m.points[k];
	c->m_childIndexA = childA;
	c->m_childIndexB = childB;
	GET_NPOINTS(*c) = m.count;
}

//	A capsule (A: segment a0 a1, radius ra) against a triangle of a mesh (B: its corners v, in the world), two-sided as
//	computeContactSphereTriangle's sphere. Where the segment passes over the triangle (its part within the planes
//	through the triangle's edges along its normal: the sphere's "contact wedge"), the two ends of that part against the
//	face, along the face's normal towards the capsule (towards the part's farther end where the segment pierces the
//	face: the shallower way out). Otherwise the closest points of the segment and the triangle's edges (the sphere's
//	"contact capsules"), one point along the line between them. Where that would push the capsule out across flat edges
//	only (edgeFlags: the face's b4_MeshEdgeFlagBits.h, when the mesh's edges were identified), the neighbouring
//	triangle continues the surface: the contact is along the face's normal instead, under the segment's closest point,
//	as the hulls' ghost axes are replaced in b4_SatCUDA.cu (unless the face is B4_FLAT_EDGE_FACE_DEPTH_SLACK deeper).
//	One normal per manifold, as a pair's contact has.
__device__ void capsuleTriangleManifold(b4_cuFloat4 a0, b4_cuFloat4 a1, float ra, const b4_cuFloat4* v, int edgeFlags,
										float reach, CapsuleManifold* m, bool oneSided = false)
{
	m->count = 0;
	a0.w = 0.f;
	a1.w = 0.f;
	const b4_cuFloat4 corners[3] = {capsuleVec(v[0]), capsuleVec(v[1]), capsuleVec(v[2])};
	b4_cuFloat4 nf = capsuleVec(cross3(corners[1] - corners[0], corners[2] - corners[0]));
	const float n2 = capsuleDot(nf, nf);
	if (n2 < 1e-24f)
		return;  //	(a degenerate triangle: no face, and its edges are its neighbours')
	nf = nf * (1.f / sqrtf(n2));
	//	A one-sided mesh (b4_cuSpeculative::oneSidedMeshes): no contact with the segment's middle behind the face.
	if (oneSided && capsuleDot((a0 + a1) * 0.5f - corners[0], nf) < 0.f)
		return;
	//	Both ends farther than the radius and the reach from the triangle's plane, on the same side: no point of the
	//	segment comes within them of the triangle (its edges are in the plane), so neither way below finds a contact.
	//	(A millimetre to spare for rounding: what is left out here, they leave out too. Most of a mesh's pairs - those
	//	whose boxes overlap but whose surfaces do not - end here.)
	{
		const float d0 = capsuleDot(a0 - corners[0], nf), d1 = capsuleDot(a1 - corners[0], nf);
		const float limit = ra + fmaxf(reach, 0.f) + 1e-3f;
		if ((d0 > limit && d1 > limit) || (d0 < -limit && d1 < -limit))
			return;
	}
	const b4_cuFloat4 d = a1 - a0;
	//	the part of the segment over the triangle, [lo, hi] along it (clipped by the edges' planes)
	float lo = 0.f, hi = 1.f;
	for (int i = 0; i < 3 && lo <= hi; ++i)
	{
		const b4_cuFloat4 p = corners[i], q = corners[(i + 1) % 3];
		const b4_cuFloat4 inward = capsuleVec(cross3(nf, q - p));
		const float at0 = capsuleDot(inward, a0 - p), rate = capsuleDot(inward, d);
		if (fabsf(rate) < 1e-20f)
		{
			if (at0 < 0.f)
				hi = -1.f;  //	(along the edge's plane, outside it)
		}
		else if (rate > 0.f)
		{
			lo = fmaxf(lo, -at0 / rate);
		}
		else
		{
			hi = fminf(hi, -at0 / rate);
		}
	}
	if (lo <= hi)
	{
		const float s0 = capsuleDot(a0 + d * lo - corners[0], nf), s1 = capsuleDot(a0 + d * hi - corners[0], nf);
		const b4_cuFloat4 n = (fabsf(s1) > fabsf(s0) ? s1 : s0) < 0.f ? -nf : nf;
		m->normal = n;
		const float ts[2] = {lo, hi};
		const int ends = hi - lo > 1e-4f ? 2 : 1;
		for (int k = 0; k < ends; ++k)
		{
			const b4_cuFloat4 pa = a0 + d * ts[k];
			const float distance = capsuleDot(pa - corners[0], n);
			const float separation = distance - ra;
			if (separation < reach)
			{
				b4_cuFloat4 pb = pa - n * distance;
				pb.w = separation;
				m->points[m->count++] = pb;
			}
		}
		return;
	}
	//	beside the triangle: the closest points of the segment and its edges
	float best = 1e30f;
	b4_cuFloat4 onSegment = a0, onEdge = corners[0];
	int edge = 0;
	for (int i = 0; i < 3; ++i)
	{
		b4_cuFloat4 ca, cb;
		capsuleClosestSegments(a0, a1, corners[i], corners[(i + 1) % 3], &ca, &cb);
		const b4_cuFloat4 e = ca - cb;
		const float l2 = capsuleDot(e, e);
		if (l2 < best)
		{
			best = l2;
			onSegment = ca;
			onEdge = cb;
			edge = i;
		}
	}
	const float len = sqrtf(best);
	const float separation = len - ra;
	if (separation >= reach)
		return;
	if (edgeFlags & (edgeFlags >> 4) & 7)
	{
		//	the edges the contact pushes across: the closest edge, and at a corner the other edge there too
		const b4_cuFloat4 p = corners[edge], q = corners[(edge + 1) % 3];
		const float l2 = capsuleDot(q - p, q - p);
		const float t = l2 > 1e-20f ? capsuleDot(onEdge - p, q - p) / l2 : 0.f;
		int crossed = 1 << edge;
		if (t < 1e-4f)
			crossed |= 1 << ((edge + 2) % 3);
		else if (t > 1.f - 1e-4f)
			crossed |= 1 << ((edge + 1) % 3);
		int flat = 0;
		for (int k = 0; k < 3; ++k)
			if (B4_MESH_EDGE_IS_FLAT(edgeFlags, k))
				flat |= 1 << k;
		if ((crossed & flat) == crossed)
		{
			const float distance = capsuleDot(onSegment - corners[0], nf);
			const float faceSeparation = fabsf(distance) - ra;
			if (faceSeparation >= separation - B4_FLAT_EDGE_FACE_DEPTH_SLACK)
			{
				const b4_cuFloat4 n = distance < 0.f ? -nf : nf;
				m->normal = n;
				b4_cuFloat4 pb = onSegment - n * fabsf(distance);
				pb.w = faceSeparation;
				m->points[m->count++] = pb;
				return;
			}
		}
	}
	b4_cuFloat4 n;
	if (len > 1e-6f)
		n = (onSegment - onEdge) * (1.f / len);
	else
		n = capsuleDot((a0 + a1) * 0.5f - corners[0], nf) < 0.f ? -nf : nf;  //	(on an edge: the middle's side)
	n.w = 0.f;
	m->normal = n;
	onEdge.w = separation;
	m->points[m->count++] = onEdge;
}

//	The shape types a capsule has contacts with here.
__device__ __forceinline__ bool capsulePartner(int type)
{
	return type == B4_CU_SHAPE_CAPSULE || type == B4_CU_SHAPE_SPHERE || type == B4_CU_SHAPE_PLANE ||
		   type == B4_CU_SHAPE_CONVEX_HULL;
}

//	The contacts of a pair of shapes of which one or both are capsules (and the other a capsule, sphere, plane or
//	convex hull): one manifold in the pair's orientation. posA, ornA, posB, ornB are the shapes' world poses (with a
//	compound child's transform), childA and childB their child indices (-1: the body's own shape).
template <bool kEpa>
__device__ void computeContactCapsule(int pairIndex, int bodyIndexA, int bodyIndexB, int childA, int childB,
									  int collidableIndexA, int collidableIndexB, b4_cuFloat4 posA, Quaternion ornA,
									  b4_cuFloat4 posB, Quaternion ornB, const BodyData* rigidBodies,
									  const btCollidableGpu* collidables, const ConvexPolyhedronCL* convexShapes,
									  const b4_cuFloat4* vertices, const int* indices, const btGpuFace* faces,
									  struct b4_cuContact4Data* __restrict__ globalContactsOut,
									  volatile int* nGlobalContactsOut, int maxContactCapacity, float reach,
									  int capsuleHullMode)
{
	posA.w = 0.f;
	posB.w = 0.f;
	const btCollidableGpu colA = collidables[collidableIndexA];
	const btCollidableGpu colB = collidables[collidableIndexB];
	CapsuleManifold m;
	m.count = 0;
	m.normal = b4_cuMakeFloat4(0.f, 0.f, 1.f, 0.f);
	//	with the capsule as A (flipped below if it is B)
	const bool capsuleA = colA.m_shapeType == B4_CU_SHAPE_CAPSULE;
	const btCollidableGpu& capsule = capsuleA ? colA : colB;
	const btCollidableGpu& other = capsuleA ? colB : colA;
	const int otherCollidable = capsuleA ? collidableIndexB : collidableIndexA;
	const b4_cuFloat4 capsulePos = capsuleA ? posA : posB, otherPos = capsuleA ? posB : posA;
	const Quaternion capsuleOrn = capsuleA ? ornA : ornB, otherOrn = capsuleA ? ornB : ornA;
	b4_cuFloat4 c0, c1;
	capsuleSegment(capsulePos, capsuleOrn, capsule.m_height, &c0, &c1);
	switch (other.m_shapeType)
	{
		case B4_CU_SHAPE_CAPSULE:
		{
			b4_cuFloat4 o0, o1;
			capsuleSegment(otherPos, otherOrn, other.m_height, &o0, &o1);
			capsuleCapsuleManifold(c0, c1, capsule.m_radius, o0, o1, other.m_radius, capsulePos, otherPos, reach, &m);
			break;
		}
		case B4_CU_SHAPE_SPHERE:
			capsuleSphereManifold(c0, c1, capsule.m_radius, otherPos, other.m_radius, reach, &m);
			break;
		case B4_CU_SHAPE_PLANE:
			capsulePlaneManifold(c0, c1, capsule.m_radius, otherPos, otherOrn, faces[other.m_shapeIndex].m_plane, reach,
								 &m);
			break;
		case B4_CU_SHAPE_CONVEX_HULL:
			capsuleConvexManifold<kEpa>(c0, c1, capsule.m_radius, otherCollidable, collidables, convexShapes, vertices, indices,
								  faces, otherPos, otherOrn, reach, capsuleHullMode, &m);
			break;
		default:
			return;
	}
	emitCapsuleManifold(m, capsuleA, pairIndex, bodyIndexA, bodyIndexB, childA, childB, rigidBodies, globalContactsOut,
						nGlobalContactsOut, maxContactCapacity);
}

//	Broadphase pair i's primitive contact (spheres, capsules, planes; at most one), appended to globalContactsOut.
//	(spec: after B4_CU_SPECULATIVE_FROM_DEVICE)
template <bool kEpa>
__device__ void primitivePair(int i, b4_cuInt4* pairs, const BodyData* rigidBodies, const btCollidableGpu* collidables,
							  const ConvexPolyhedronCL* convexShapes, const b4_cuFloat4* vertices,
							  const b4_cuFloat4* uniqueEdges, const btGpuFace* faces, const int* indices,
							  struct b4_cuContact4Data* __restrict__ globalContactsOut, volatile int* nGlobalContactsOut,
							  int maxContactCapacity, b4_cuSpeculative spec, const btGpuChildShape* childShapes)
{
	int pairIndex = i;
	(void)uniqueEdges;

	{
		int bodyIndexA = pairs[i].x;
		int bodyIndexB = pairs[i].y;
		// filterPairsKernel uses equal indices for a rejected pair. A spherical
		// sentinel otherwise produces a spurious sphere/sphere contact.
		if (bodyIndexA == bodyIndexB) return;
		B4_CU_SPECULATIVE_FOR_PAIR(spec, bodyIndexA, bodyIndexB);

		int collidableIndexA = rigidBodies[bodyIndexA].m_collidableIdx;
		int collidableIndexB = rigidBodies[bodyIndexB].m_collidableIdx;

		if (singleChildCapsulePair(collidables, childShapes, collidableIndexA, collidableIndexB))
		{
			//	a compound of one child as that child at its pose (singleChildCapsulePair): the compound pair's call
			//	(processCompoundPairsPrimitivesKernelOne's poses and child indices), without the midphase and pair
			if (rigidBodies[bodyIndexA].m_invMass == 0.f && rigidBodies[bodyIndexB].m_invMass == 0.f)
				return;
			const int childA = singleChild(collidables, collidableIndexA);
			const int childB = singleChild(collidables, collidableIndexB);
			b4_cuFloat4 posA = rigidBodies[bodyIndexA].m_pos, posB = rigidBodies[bodyIndexB].m_pos;
			Quaternion ornA = rigidBodies[bodyIndexA].m_quat, ornB = rigidBodies[bodyIndexB].m_quat;
			if (childA >= 0)
			{
				collidableIndexA = childShapes[childA].m_shapeIndex;
				const b4_cuFloat4 childPos = childShapes[childA].m_childPosition;
				posA = qtRotate(ornA, childPos) + posA;
				ornA = qtMul(ornA, childShapes[childA].m_childOrientation);
			}
			if (childB >= 0)
			{
				collidableIndexB = childShapes[childB].m_shapeIndex;
				const b4_cuFloat4 childPos = childShapes[childB].m_childPosition;
				posB = transform(&childPos, &posB, &ornB);
				ornB = qtMul(ornB, childShapes[childB].m_childOrientation);
			}
			computeContactCapsule<kEpa>(pairIndex, bodyIndexA, bodyIndexB, childA, childB, collidableIndexA, collidableIndexB,
								  posA, ornA, posB, ornB, rigidBodies, collidables, convexShapes, vertices, indices, faces,
								  globalContactsOut, nGlobalContactsOut, maxContactCapacity, spec.sphere,
								  spec.capsuleHullMode);
			return;
		}

		{
			const int typeA = collidables[collidableIndexA].m_shapeType;
			const int typeB = collidables[collidableIndexB].m_shapeType;
			if ((typeA == B4_CU_SHAPE_CAPSULE || typeB == B4_CU_SHAPE_CAPSULE) && capsulePartner(typeA) &&
				capsulePartner(typeB))
			{
				if (rigidBodies[bodyIndexA].m_invMass != 0.f || rigidBodies[bodyIndexB].m_invMass != 0.f)
					computeContactCapsule<kEpa>(pairIndex, bodyIndexA, bodyIndexB, -1, -1, collidableIndexA, collidableIndexB,
										  rigidBodies[bodyIndexA].m_pos, rigidBodies[bodyIndexA].m_quat,
										  rigidBodies[bodyIndexB].m_pos, rigidBodies[bodyIndexB].m_quat, rigidBodies,
										  collidables, convexShapes, vertices, indices, faces, globalContactsOut,
										  nGlobalContactsOut, maxContactCapacity, spec.sphere, spec.capsuleHullMode);
				return;
			}
		}

		if (collidables[collidableIndexA].m_shapeType == B4_CU_SHAPE_PLANE &&
			collidables[collidableIndexB].m_shapeType == B4_CU_SHAPE_CONVEX_HULL)
		{
			b4_cuFloat4 posB;
			posB = rigidBodies[bodyIndexB].m_pos;
			Quaternion ornB;
			ornB = rigidBodies[bodyIndexB].m_quat;
			int contactIndex = computeContactPlaneConvex(pairIndex, bodyIndexA, bodyIndexB, collidableIndexA,
														 collidableIndexB, rigidBodies, collidables, convexShapes,
														 vertices, indices, faces, globalContactsOut,
														 nGlobalContactsOut, maxContactCapacity, posB, ornB, spec.convex);
			if (contactIndex >= 0)
				pairs[pairIndex].z = contactIndex;

			return;
		}

		if (collidables[collidableIndexA].m_shapeType == B4_CU_SHAPE_CONVEX_HULL &&
			collidables[collidableIndexB].m_shapeType == B4_CU_SHAPE_PLANE)
		{
			b4_cuFloat4 posA;
			posA = rigidBodies[bodyIndexA].m_pos;
			Quaternion ornA;
			ornA = rigidBodies[bodyIndexA].m_quat;

			int contactIndex = computeContactPlaneConvex(pairIndex, bodyIndexB, bodyIndexA, collidableIndexB,
														 collidableIndexA, rigidBodies, collidables, convexShapes,
														 vertices, indices, faces, globalContactsOut,
														 nGlobalContactsOut, maxContactCapacity, posA, ornA, spec.convex);

			if (contactIndex >= 0)
				pairs[pairIndex].z = contactIndex;

			return;
		}

		if (collidables[collidableIndexA].m_shapeType == B4_CU_SHAPE_PLANE &&
			collidables[collidableIndexB].m_shapeType == B4_CU_SHAPE_SPHERE)
		{
			computeContactPlaneSphere(pairIndex, bodyIndexA, bodyIndexB, collidableIndexA, collidableIndexB,
									  rigidBodies, collidables, faces, globalContactsOut, nGlobalContactsOut,
									  maxContactCapacity, spec.sphere);
			return;
		}

		if (collidables[collidableIndexA].m_shapeType == B4_CU_SHAPE_SPHERE &&
			collidables[collidableIndexB].m_shapeType == B4_CU_SHAPE_PLANE)
		{
			computeContactPlaneSphere(pairIndex, bodyIndexB, bodyIndexA, collidableIndexB, collidableIndexA,
									  rigidBodies, collidables, faces, globalContactsOut, nGlobalContactsOut,
									  maxContactCapacity, spec.sphere);

			return;
		}

		if (collidables[collidableIndexA].m_shapeType == B4_CU_SHAPE_SPHERE &&
			collidables[collidableIndexB].m_shapeType == B4_CU_SHAPE_CONVEX_HULL)
		{
			b4_cuFloat4 spherePos = rigidBodies[bodyIndexA].m_pos;
			float sphereRadius = collidables[collidableIndexA].m_radius;
			b4_cuFloat4 convexPos = rigidBodies[bodyIndexB].m_pos;
			b4_cuFloat4 convexOrn = rigidBodies[bodyIndexB].m_quat;

			computeContactSphereConvex(pairIndex, bodyIndexA, bodyIndexB, collidableIndexA, collidableIndexB,
									   rigidBodies, collidables, convexShapes, vertices, indices, faces,
									   globalContactsOut, nGlobalContactsOut, maxContactCapacity, spherePos,
									   sphereRadius, convexPos, convexOrn, spec.sphere);

			return;
		}

		if (collidables[collidableIndexA].m_shapeType == B4_CU_SHAPE_CONVEX_HULL &&
			collidables[collidableIndexB].m_shapeType == B4_CU_SHAPE_SPHERE)
		{
			b4_cuFloat4 spherePos = rigidBodies[bodyIndexB].m_pos;
			float sphereRadius = collidables[collidableIndexB].m_radius;
			b4_cuFloat4 convexPos = rigidBodies[bodyIndexA].m_pos;
			b4_cuFloat4 convexOrn = rigidBodies[bodyIndexA].m_quat;

			computeContactSphereConvex(pairIndex, bodyIndexB, bodyIndexA, collidableIndexB, collidableIndexA,
									   rigidBodies, collidables, convexShapes, vertices, indices, faces,
									   globalContactsOut, nGlobalContactsOut, maxContactCapacity, spherePos,
									   sphereRadius, convexPos, convexOrn, spec.sphere);
			return;
		}

		if (collidables[collidableIndexA].m_shapeType == B4_CU_SHAPE_SPHERE &&
			collidables[collidableIndexB].m_shapeType == B4_CU_SHAPE_SPHERE)
		{
			//sphere-sphere
			float radiusA = collidables[collidableIndexA].m_radius;
			float radiusB = collidables[collidableIndexB].m_radius;
			b4_cuFloat4 posA = rigidBodies[bodyIndexA].m_pos;
			b4_cuFloat4 posB = rigidBodies[bodyIndexB].m_pos;

			b4_cuFloat4 diff = posA - posB;
			float len = length(diff);

			///iff distance exceeds speculative reach, don't generate a new contact
			if (len <= (radiusA + radiusB + spec.sphere))
			{
				///distance (negative means penetration)
				float dist = len - (radiusA + radiusB);
				b4_cuFloat4 normalOnSurfaceB = b4_cuMakeFloat4(1.f, 0.f, 0.f, 0.f);
				if (len > 0.00001)
				{
					normalOnSurfaceB = diff / len;
				}
				b4_cuFloat4 contactPosB = posB + normalOnSurfaceB * radiusB;
				contactPosB.w = dist;

				int dstIdx;
				AppendInc((int*)nGlobalContactsOut, dstIdx);

				if (dstIdx < maxContactCapacity)
				{
					struct b4_cuContact4Data* c = &globalContactsOut[dstIdx];
					c->m_worldNormalOnB = normalOnSurfaceB;
					c->m_restituitionCoeffCmp = (0.f * 0xffff);
					c->m_frictionCoeffCmp = (0.7f * 0xffff);
					c->m_batchIdx = pairIndex;
					int bodyA = pairs[pairIndex].x;
					int bodyB = pairs[pairIndex].y;
					c->m_bodyAPtrAndSignBit = rigidBodies[bodyA].m_invMass == 0 ? -bodyA : bodyA;
					c->m_bodyBPtrAndSignBit = rigidBodies[bodyB].m_invMass == 0 ? -bodyB : bodyB;
					c->m_worldPosB[0] = contactPosB;
					c->m_childIndexA = -1;
					c->m_childIndexB = -1;
					GET_NPOINTS(*c) = 1;
				}  //if (dstIdx < numPairs)
			}      //if ( len <= (radiusA+radiusB))

			return;
		}  //B4_CU_SHAPE_SPHERE B4_CU_SHAPE_SPHERE
	}
}

template <bool kEpa>
__global__ void primitiveContactsKernelImpl(b4_cuInt4* pairs, const BodyData* rigidBodies,
											const btCollidableGpu* collidables,
											const ConvexPolyhedronCL* convexShapes, const b4_cuFloat4* vertices,
											const b4_cuFloat4* uniqueEdges, const btGpuFace* faces, const int* indices,
											struct b4_cuContact4Data* __restrict__ globalContactsOut,
											volatile int* nGlobalContactsOut, int numPairs, int maxContactCapacity, const int* gNumPairs,
											b4_cuSpeculative spec, const btGpuChildShape* childShapes)
{
	B4_CU_SPECULATIVE_FROM_DEVICE(spec);
	//	Launch grids are sized from a reserved capacity so they stay fixed
	//	across steps (a CUDA graph bakes them in); the real count comes from
	//	device memory. See b4_CudaGraphRegionCUDA.
	if (gNumPairs)
		numPairs = *gNumPairs;

	int i = get_global_id(0);
	if (i < numPairs)
		primitivePair<kEpa>(i, pairs, rigidBodies, collidables, convexShapes, vertices, uniqueEdges, faces, indices,
					  globalContactsOut, nGlobalContactsOut, maxContactCapacity, spec, childShapes);
}

// work-in-progress
template <bool kEpa>
__device__ __forceinline__ void processCompoundPairsPrimitivesKernelOne(int i, 
	const b4_cuInt4* gpuCompoundPairs, const BodyData* rigidBodies, const btCollidableGpu* collidables,
	const ConvexPolyhedronCL* convexShapes, const b4_cuFloat4* vertices, const b4_cuFloat4* uniqueEdges,
	const btGpuFace* faces, const int* indices, btAabbCL* aabbs, const btGpuChildShape* gpuChildShapes,
	struct b4_cuContact4Data* __restrict__ globalContactsOut, volatile int* nGlobalContactsOut, int numCompoundPairs,
	int maxContactCapacity, b4_cuSpeculative spec)
{
	
	if (i < numCompoundPairs)
	{
		int bodyIndexA = gpuCompoundPairs[i].x;
		int bodyIndexB = gpuCompoundPairs[i].y;
		B4_CU_SPECULATIVE_FOR_PAIR(spec, bodyIndexA, bodyIndexB);

		int childShapeIndexA = gpuCompoundPairs[i].z;
		int childShapeIndexB = gpuCompoundPairs[i].w;

		int collidableIndexA = -1;
		int collidableIndexB = -1;

		b4_cuFloat4 ornA = rigidBodies[bodyIndexA].m_quat;
		b4_cuFloat4 posA = rigidBodies[bodyIndexA].m_pos;

		b4_cuFloat4 ornB = rigidBodies[bodyIndexB].m_quat;
		b4_cuFloat4 posB = rigidBodies[bodyIndexB].m_pos;

		if (childShapeIndexA >= 0)
		{
			collidableIndexA = gpuChildShapes[childShapeIndexA].m_shapeIndex;
			b4_cuFloat4 childPosA = gpuChildShapes[childShapeIndexA].m_childPosition;
			b4_cuFloat4 childOrnA = gpuChildShapes[childShapeIndexA].m_childOrientation;
			b4_cuFloat4 newPosA = qtRotate(ornA, childPosA) + posA;
			b4_cuFloat4 newOrnA = qtMul(ornA, childOrnA);
			posA = newPosA;
			ornA = newOrnA;
		}
		else
		{
			collidableIndexA = rigidBodies[bodyIndexA].m_collidableIdx;
		}

		if (childShapeIndexB >= 0)
		{
			collidableIndexB = gpuChildShapes[childShapeIndexB].m_shapeIndex;
			b4_cuFloat4 childPosB = gpuChildShapes[childShapeIndexB].m_childPosition;
			b4_cuFloat4 childOrnB = gpuChildShapes[childShapeIndexB].m_childOrientation;
			b4_cuFloat4 newPosB = transform(&childPosB, &posB, &ornB);
			b4_cuFloat4 newOrnB = qtMul(ornB, childOrnB);
			posB = newPosB;
			ornB = newOrnB;
		}
		else
		{
			collidableIndexB = rigidBodies[bodyIndexB].m_collidableIdx;
		}

		int shapeIndexA = collidables[collidableIndexA].m_shapeIndex;
		int shapeIndexB = collidables[collidableIndexB].m_shapeIndex;

		int shapeTypeA = collidables[collidableIndexA].m_shapeType;
		int shapeTypeB = collidables[collidableIndexB].m_shapeType;

		int pairIndex = i;
		if ((shapeTypeA == B4_CU_SHAPE_CAPSULE || shapeTypeB == B4_CU_SHAPE_CAPSULE) && capsulePartner(shapeTypeA) &&
			capsulePartner(shapeTypeB))
		{
			//	a capsule child, or a compound's child against a capsule
			computeContactCapsule<kEpa>(pairIndex, bodyIndexA, bodyIndexB, childShapeIndexA, childShapeIndexB, collidableIndexA,
								  collidableIndexB, posA, ornA, posB, ornB, rigidBodies, collidables, convexShapes, vertices,
								  indices, faces, globalContactsOut, nGlobalContactsOut, maxContactCapacity, spec.sphere,
								  spec.capsuleHullMode);
			return;
		}
		if ((shapeTypeA == B4_CU_SHAPE_PLANE) && (shapeTypeB == B4_CU_SHAPE_CONVEX_HULL))
		{
			computeContactPlaneConvex(pairIndex, bodyIndexA, bodyIndexB, collidableIndexA, collidableIndexB,
									  rigidBodies, collidables, convexShapes, vertices, indices, faces,
									  globalContactsOut, nGlobalContactsOut, maxContactCapacity, posB, ornB, spec.convex,
									  childShapeIndexA, childShapeIndexB);
			return;
		}

		if ((shapeTypeA == B4_CU_SHAPE_CONVEX_HULL) && (shapeTypeB == B4_CU_SHAPE_PLANE))
		{
			computeContactPlaneConvex(pairIndex, bodyIndexB, bodyIndexA, collidableIndexB, collidableIndexA,
									  rigidBodies, collidables, convexShapes, vertices, indices, faces,
									  globalContactsOut, nGlobalContactsOut, maxContactCapacity, posA, ornA, spec.convex,
									  childShapeIndexB, childShapeIndexA);
			return;
		}

		//	Sphere children (a sphere has no polyhedron, so processCompoundPairsKernel's SAT skips them). The
		//	sphere is at the child's world position (posA/posB above already include the child transform),
		//	and the contact carries both child indices, in the pair's own orientation.
		posA.w = 0.f;
		posB.w = 0.f;

		if ((shapeTypeA == B4_CU_SHAPE_CONVEX_HULL) && (shapeTypeB == B4_CU_SHAPE_SPHERE))
		{
			computeContactSphereConvex(pairIndex, bodyIndexB, bodyIndexA, collidableIndexB, collidableIndexA,
									   rigidBodies, collidables, convexShapes, vertices, indices, faces,
									   globalContactsOut, nGlobalContactsOut, maxContactCapacity, posB,
									   collidables[collidableIndexB].m_radius, posA, ornA, spec.sphere,
									   childShapeIndexB, childShapeIndexA, true);
			return;
		}

		if ((shapeTypeA == B4_CU_SHAPE_SPHERE) && (shapeTypeB == B4_CU_SHAPE_CONVEX_HULL))
		{
			computeContactSphereConvex(pairIndex, bodyIndexA, bodyIndexB, collidableIndexA, collidableIndexB,
									   rigidBodies, collidables, convexShapes, vertices, indices, faces,
									   globalContactsOut, nGlobalContactsOut, maxContactCapacity, posA,
									   collidables[collidableIndexA].m_radius, posB, ornB, spec.sphere,
									   childShapeIndexA, childShapeIndexB, false);
			return;
		}

		if ((shapeTypeA == B4_CU_SHAPE_SPHERE) && (shapeTypeB == B4_CU_SHAPE_SPHERE))
		{
			float radiusA = collidables[collidableIndexA].m_radius;
			float radiusB = collidables[collidableIndexB].m_radius;
			b4_cuFloat4 diff = posA - posB;
			float len = length(diff);
			if (len <= (radiusA + radiusB + spec.sphere))
			{
				float dist = len - (radiusA + radiusB);
				b4_cuFloat4 normalOnSurfaceB = b4_cuMakeFloat4(1.f, 0.f, 0.f, 0.f);
				if (len > 0.00001)
					normalOnSurfaceB = diff / len;
				b4_cuFloat4 contactPosB = posB + normalOnSurfaceB * radiusB;
				contactPosB.w = dist;

				int dstIdx;
				AppendInc((int*)nGlobalContactsOut, dstIdx);
				if (dstIdx < maxContactCapacity)
				{
					struct b4_cuContact4Data* c = &globalContactsOut[dstIdx];
					c->m_worldNormalOnB = normalOnSurfaceB;
					c->m_restituitionCoeffCmp = (0.f * 0xffff);
					c->m_frictionCoeffCmp = (0.7f * 0xffff);
					c->m_batchIdx = pairIndex;
					c->m_bodyAPtrAndSignBit = rigidBodies[bodyIndexA].m_invMass == 0 ? -bodyIndexA : bodyIndexA;
					c->m_bodyBPtrAndSignBit = rigidBodies[bodyIndexB].m_invMass == 0 ? -bodyIndexB : bodyIndexB;
					c->m_worldPosB[0] = contactPosB;
					c->m_childIndexA = childShapeIndexA;
					c->m_childIndexB = childShapeIndexB;
					GET_NPOINTS(*c) = 1;
				}
			}
			return;
		}

		if ((shapeTypeA == B4_CU_SHAPE_PLANE) && (shapeTypeB == B4_CU_SHAPE_SPHERE))
		{
			computeContactPlaneSphere(pairIndex, bodyIndexA, bodyIndexB, collidableIndexA, collidableIndexB,
									  rigidBodies, collidables, faces, globalContactsOut, nGlobalContactsOut,
									  maxContactCapacity, spec.sphere, &posB, childShapeIndexB);
			return;
		}

		if ((shapeTypeA == B4_CU_SHAPE_SPHERE) && (shapeTypeB == B4_CU_SHAPE_PLANE))
		{
			computeContactPlaneSphere(pairIndex, bodyIndexB, bodyIndexA, collidableIndexB, collidableIndexA,
									  rigidBodies, collidables, faces, globalContactsOut, nGlobalContactsOut,
									  maxContactCapacity, spec.sphere, &posA, childShapeIndexA);
			return;
		}
	}  //	if (i<numCompoundPairs)
}

//	A grid-stride loop over the device count gCount (at most numCompoundPairs, the
//	buffers' capacity), so that the launch width needs no count from the host.
template <bool kEpa>
__global__ void processCompoundPairsPrimitivesKernelImpl(
	const b4_cuInt4* gpuCompoundPairs, const BodyData* rigidBodies, const btCollidableGpu* collidables,
	const ConvexPolyhedronCL* convexShapes, const b4_cuFloat4* vertices, const b4_cuFloat4* uniqueEdges,
	const btGpuFace* faces, const int* indices, btAabbCL* aabbs, const btGpuChildShape* gpuChildShapes,
	struct b4_cuContact4Data* __restrict__ globalContactsOut, volatile int* nGlobalContactsOut, int numCompoundPairs,
	int maxContactCapacity, const int* gCount, b4_cuSpeculative spec)
{
	B4_CU_SPECULATIVE_FROM_DEVICE(spec);
	const int n = gCount ? min(*gCount, numCompoundPairs) : numCompoundPairs;
	for (int i = get_global_id(0); i < n; i += gridDim.x * blockDim.x)
		processCompoundPairsPrimitivesKernelOne<kEpa>(i, gpuCompoundPairs, rigidBodies, collidables, convexShapes, vertices, uniqueEdges, faces, indices, aabbs, gpuChildShapes, globalContactsOut, nGlobalContactsOut, numCompoundPairs, maxContactCapacity, spec);
}

__device__ bool pointInTriangle(const b4_cuFloat4* vertices, const b4_cuFloat4* normal, b4_cuFloat4* p)
{
	const b4_cuFloat4* p1 = &vertices[0];
	const b4_cuFloat4* p2 = &vertices[1];
	const b4_cuFloat4* p3 = &vertices[2];

	b4_cuFloat4 edge1;
	edge1 = (*p2 - *p1);
	b4_cuFloat4 edge2;
	edge2 = (*p3 - *p2);
	b4_cuFloat4 edge3;
	edge3 = (*p1 - *p3);

	b4_cuFloat4 p1_to_p;
	p1_to_p = (*p - *p1);
	b4_cuFloat4 p2_to_p;
	p2_to_p = (*p - *p2);
	b4_cuFloat4 p3_to_p;
	p3_to_p = (*p - *p3);

	b4_cuFloat4 edge1_normal;
	edge1_normal = (cross(edge1, *normal));
	b4_cuFloat4 edge2_normal;
	edge2_normal = (cross(edge2, *normal));
	b4_cuFloat4 edge3_normal;
	edge3_normal = (cross(edge3, *normal));

	float r1, r2, r3;
	r1 = dot(edge1_normal, p1_to_p);
	r2 = dot(edge2_normal, p2_to_p);
	r3 = dot(edge3_normal, p3_to_p);

	if (r1 > 0 && r2 > 0 && r3 > 0)
		return true;
	if (r1 <= 0 && r2 <= 0 && r3 <= 0)
		return true;
	return false;
}

__device__ float segmentSqrDistance(b4_cuFloat4 from, b4_cuFloat4 to, b4_cuFloat4 p, b4_cuFloat4* nearest)
{
	b4_cuFloat4 diff = p - from;
	b4_cuFloat4 v = to - from;
	float t = dot(v, diff);

	if (t > 0)
	{
		float dotVV = dot(v, v);
		if (t < dotVV)
		{
			t /= dotVV;
			diff -= t * v;
		}
		else
		{
			t = 1;
			diff -= v;
		}
	}
	else
	{
		t = 0;
	}
	*nearest = from + t * v;
	return dot(diff, diff);
}

//	A sphere against a triangle of a mesh, two-sided: where the centre is over the triangle (its "contact wedge"),
//	along the face's normal; otherwise against the nearest of its edges (their "contact capsules"), along the line from
//	the edge's closest point to the centre. Where that would push the sphere out across flat edges only (edgeFlags: the
//	face's b4_MeshEdgeFlagBits.h, when the mesh's edges were identified), the neighbouring triangle continues the
//	surface: the contact is along the face's normal instead, as capsuleTriangleManifold's and the hulls' in
//	b4_SatCUDA.cu (unless the face is B4_FLAT_EDGE_FACE_DEPTH_SLACK deeper).
__device__ void computeContactSphereTriangle(int pairIndex, int bodyIndexA, int bodyIndexB, int collidableIndexA,
											 int collidableIndexB, const BodyData* rigidBodies,
											 const btCollidableGpu* collidables, const b4_cuFloat4* triangleVertices,
											 struct b4_cuContact4Data* __restrict__ globalContactsOut,
											 volatile int* nGlobalContactsOut, int maxContactCapacity, float reach,
											 b4_cuFloat4 spherePos2, float radius, b4_cuFloat4 pos, b4_cuFloat4 quat,
											 int faceIndex, int compoundChild = -1, int edgeFlags = 0,
											 bool oneSided = false)
{
	b4_cuFloat4 invPos;
	b4_cuFloat4 invOrn;

	trInverse(pos, quat, &invPos, &invOrn);
	b4_cuFloat4 spherePos = transform(&spherePos2, &invPos, &invOrn);
	int numFaces = 3;
	b4_cuFloat4 closestPnt = b4_cuMakeFloat4(0, 0, 0, 0);
	b4_cuFloat4 hitNormalWorld = b4_cuMakeFloat4(0, 0, 0, 0);
	float minDist = -1000000.f;
	bool bCollide = false;

	//////////////////////////////////////

	b4_cuFloat4 sphereCenter;
	sphereCenter = spherePos;

	const b4_cuFloat4* vertices = triangleVertices;
	float contactBreakingThreshold = reach;
	float radiusWithThreshold = radius + contactBreakingThreshold;
	b4_cuFloat4 edge10;
	edge10 = vertices[1] - vertices[0];
	edge10.w = 0.f;  //is this needed?
	b4_cuFloat4 edge20;
	edge20 = vertices[2] - vertices[0];
	edge20.w = 0.f;  //is this needed?
	b4_cuFloat4 normal = cross3(edge10, edge20);
	normal = normalize(normal);
	b4_cuFloat4 p1ToCenter;
	p1ToCenter = sphereCenter - vertices[0];

	float distanceFromPlane = dot(p1ToCenter, normal);

	//	A one-sided mesh (b4_cuSpeculative::oneSidedMeshes): no contact with the centre behind the face.
	if (oneSided && distanceFromPlane < 0.f)
		return;

	if (distanceFromPlane < 0.f)
	{
		//triangle facing the other way
		distanceFromPlane *= -1.f;
		normal *= -1.f;
	}
	hitNormalWorld = normal;

	bool isInsideContactPlane = distanceFromPlane < radiusWithThreshold;

	// Check for contact / intersection
	bool hasContact = false;
	b4_cuFloat4 contactPoint;
	if (isInsideContactPlane)
	{
		if (pointInTriangle(vertices, &normal, &sphereCenter))
		{
			// Inside the contact wedge - touches a point on the shell plane
			hasContact = true;
			contactPoint = sphereCenter - normal * distanceFromPlane;
		}
		else
		{
			// Could be inside one of the contact capsules: the nearest edge's
			float best = radiusWithThreshold * radiusWithThreshold;
			b4_cuFloat4 nearestOnEdge;
			int edge = -1;
			int numEdges = 3;
			for (int i = 0; i < numEdges; i++)
			{
				b4_cuFloat4 pa = vertices[i];
				b4_cuFloat4 pb = vertices[(i + 1) % 3];

				float distanceSqr = segmentSqrDistance(pa, pb, sphereCenter, &nearestOnEdge);
				if (distanceSqr < best)
				{
					// Yep, we're inside a capsule
					best = distanceSqr;
					edge = i;
					hasContact = true;
					contactPoint = nearestOnEdge;
				}
			}
			if (hasContact && (edgeFlags & (edgeFlags >> 4) & 7) && distanceFromPlane > FLT_EPSILON)
			{
				//	the edges the contact pushes across: the nearest edge, and at a corner the other edge there too
				const b4_cuFloat4 p = vertices[edge], q = vertices[(edge + 1) % 3];
				const b4_cuFloat4 e = q - p;
				const float l2 = dot3F4(e, e);
				const float t = l2 > 1e-20f ? dot3F4(contactPoint - p, e) / l2 : 0.f;
				int crossed = 1 << edge;
				if (t < 1e-4f)
					crossed |= 1 << ((edge + 2) % 3);
				else if (t > 1.f - 1e-4f)
					crossed |= 1 << ((edge + 1) % 3);
				int flat = 0;
				for (int k = 0; k < 3; ++k)
					if (B4_MESH_EDGE_IS_FLAT(edgeFlags, k))
						flat |= 1 << k;
				//	(the face is at most as far as the edge: sqrt(best) - distanceFromPlane >= 0)
				if ((crossed & flat) == crossed && sqrtf(best) - distanceFromPlane <= B4_FLAT_EDGE_FACE_DEPTH_SLACK)
					contactPoint = sphereCenter - normal * distanceFromPlane;
			}
		}
	}

	if (hasContact)
	{
		closestPnt = contactPoint;
		b4_cuFloat4 contactToCenter = sphereCenter - contactPoint;
		minDist = length(contactToCenter);
		if (minDist > FLT_EPSILON)
		{
			hitNormalWorld = normalize(contactToCenter);
			bCollide = true;
		}
	}

	/////////////////////////////////////

	if (bCollide && minDist > -10000)
	{
		b4_cuFloat4 normalOnSurfaceB1 = qtRotate(quat, -hitNormalWorld);
		b4_cuFloat4 pOnB1 = transform(&closestPnt, &pos, &quat);
		float actualDepth = minDist - radius;

		if (actualDepth <= contactBreakingThreshold)
		{
			pOnB1.w = actualDepth;
			int dstIdx;

			float lenSqr = dot3F4(normalOnSurfaceB1, normalOnSurfaceB1);
			if (lenSqr > FLT_EPSILON)
			{
				AppendInc((int*)nGlobalContactsOut, dstIdx);

				if (dstIdx < maxContactCapacity)
				{
					struct b4_cuContact4Data* c = &globalContactsOut[dstIdx];
					c->m_restituitionCoeffCmp = (0.f * 0xffff);
					c->m_frictionCoeffCmp = (0.7f * 0xffff);
					c->m_batchIdx = pairIndex;
					if (compoundChild < 0)
					{
						//	A plain sphere: body A is the sphere, body B the mesh.
						c->m_worldNormalOnB = -normalOnSurfaceB1;
						c->m_bodyAPtrAndSignBit = rigidBodies[bodyIndexA].m_invMass == 0 ? -bodyIndexA : bodyIndexA;
						c->m_bodyBPtrAndSignBit = rigidBodies[bodyIndexB].m_invMass == 0 ? -bodyIndexB : bodyIndexB;
						c->m_worldPosB[0] = pOnB1;
						c->m_childIndexA = -1;
						c->m_childIndexB = faceIndex;
					}
					else
					{
						//	A sphere child of a compound takes the orientation of the convex-vs-triangle path
						//	(A the mesh, B the compound; childA the triangle, childB the child), because the PGS
						//	manifold model keys a manifold by its bodies and child indices and a compound's other
						//	children arrive that way. The point on B is on the sphere's surface.
						c->m_worldNormalOnB = normalOnSurfaceB1;
						c->m_bodyAPtrAndSignBit = rigidBodies[bodyIndexB].m_invMass == 0 ? -bodyIndexB : bodyIndexB;
						c->m_bodyBPtrAndSignBit = rigidBodies[bodyIndexA].m_invMass == 0 ? -bodyIndexA : bodyIndexA;
						b4_cuFloat4 pOnSphere = spherePos2 + normalOnSurfaceB1 * radius;
						pOnSphere.w = actualDepth;
						c->m_worldPosB[0] = pOnSphere;
						c->m_childIndexA = faceIndex;
						c->m_childIndexB = compoundChild;
					}

					GET_NPOINTS(*c) = 1;
				}
			}
		}
	}  //if (hasCollision)
}

//	The corners of triangle f of a mesh (its convex shape record), in the world; returns its edge flags.
__device__ int concaveTriangleWorld(const BodyData& body, const ConvexPolyhedronCL& mesh, const btGpuFace* faces,
									const int* indices, const b4_cuFloat4* vertices, int f, b4_cuFloat4* out)
{
	const btGpuFace face = faces[mesh.m_faceOffset + f];
	b4_cuFloat4 pos = body.m_pos;
	pos.w = 0.f;
	const b4_cuFloat4 orn = body.m_quat;
	for (int j = 0; j < 3; j++)
	{
		const b4_cuFloat4 local = vertices[mesh.m_vertexOffset + indices[face.m_indexOffset + j]];
		out[j] = transform(&local, &pos, &orn);
		out[j].w = 0.f;
	}
	return face.m_edgeFlags;
}

//	Concave pair i when its convex is a sphere or a capsule (or a compound's sphere or capsule child): at most one
//	contact, appended to globalContactsOut. Other pairs: nothing. (spec: after B4_CU_SPECULATIVE_FROM_DEVICE)
__device__ void concaveSpherePair(int i, const b4_cuInt4* concavePairs, const BodyData* rigidBodies,
								  const btCollidableGpu* collidables, const ConvexPolyhedronCL* convexShapes,
								  const b4_cuFloat4* vertices, const btGpuFace* faces, const int* indices,
								  const btGpuChildShape* gpuChildShapes,
								  struct b4_cuContact4Data* __restrict__ globalContactsOut, volatile int* nGlobalContactsOut,
								  int maxContactCapacity, b4_cuSpeculative spec)
{
	int bodyIndexA = concavePairs[i].x;
	int bodyIndexB = concavePairs[i].y;
	B4_CU_SPECULATIVE_FOR_PAIR(spec, bodyIndexA, bodyIndexB);

	int collidableIndexA = rigidBodies[bodyIndexA].m_collidableIdx;
	int collidableIndexB = rigidBodies[bodyIndexB].m_collidableIdx;

	int shapeIndexA = collidables[collidableIndexA].m_shapeIndex;
	int shapeIndexB = collidables[collidableIndexB].m_shapeIndex;

	//	A capsule: its segment against the triangle (capsuleTriangleManifold). Body A of the contact is the capsule, B the
	//	mesh, child B the triangle, as a plain sphere's below.
	if (collidables[collidableIndexB].m_shapeType == B4_CU_SHAPE_CAPSULE)
	{
		const int f = concavePairs[i].z;
		b4_cuFloat4 triangle[3];
		const int edgeFlags =
			concaveTriangleWorld(rigidBodies[bodyIndexA], convexShapes[shapeIndexA], faces, indices, vertices, f, triangle);
		b4_cuFloat4 c0, c1;
		capsuleSegment(rigidBodies[bodyIndexB].m_pos, rigidBodies[bodyIndexB].m_quat,
					   collidables[collidableIndexB].m_height, &c0, &c1);
		CapsuleManifold m;
		capsuleTriangleManifold(c0, c1, collidables[collidableIndexB].m_radius, triangle, edgeFlags, spec.sphere, &m,
								spec.oneSidedMeshes != 0);
		emitCapsuleManifold(m, true, i, bodyIndexB, bodyIndexA, -1, f, rigidBodies, globalContactsOut,
							nGlobalContactsOut, maxContactCapacity);
		return;
	}

	if (collidables[collidableIndexB].m_shapeType == B4_CU_SHAPE_SPHERE)
	{
		int f = concavePairs[i].z;
		btGpuFace face = faces[convexShapes[shapeIndexA].m_faceOffset + f];

		b4_cuFloat4 verticesA[3];
		for (int j = 0; j < 3; j++)
		{
			int index = indices[face.m_indexOffset + j];
			b4_cuFloat4 vert = vertices[convexShapes[shapeIndexA].m_vertexOffset + index];
			verticesA[j] = vert;
		}

		b4_cuFloat4 spherePos = rigidBodies[bodyIndexB].m_pos;
		float sphereRadius = collidables[collidableIndexB].m_radius;
		b4_cuFloat4 convexPos = rigidBodies[bodyIndexA].m_pos;
		b4_cuFloat4 convexOrn = rigidBodies[bodyIndexA].m_quat;

		computeContactSphereTriangle(i, bodyIndexB, bodyIndexA, collidableIndexB, collidableIndexA, rigidBodies,
									 collidables, verticesA, globalContactsOut, nGlobalContactsOut,
									 maxContactCapacity, spec.sphere, spherePos, sphereRadius, convexPos, convexOrn, f, -1,
									 face.m_edgeFlags, spec.oneSidedMeshes != 0);

		return;
	}

	//	A sphere child of a compound (findConcaveSeparatingAxisKernel leaves those pairs alone).
	if (collidables[collidableIndexB].m_shapeType == B4_CU_SHAPE_COMPOUND_OF_CONVEX_HULLS)
	{
		const int child = concavePairs[i].w;
		if (child < 0)
			return;
		const int childCollidable = gpuChildShapes[child].m_shapeIndex;
		if (collidables[childCollidable].m_shapeType == B4_CU_SHAPE_CAPSULE)
		{
			//	A capsule child: the mesh is body A, the compound B, child A the triangle, child B the child (the
			//	convex-vs-triangle path's orientation, as a sphere child's below).
			const int f = concavePairs[i].z;
			b4_cuFloat4 triangle[3];
			const int edgeFlags = concaveTriangleWorld(rigidBodies[bodyIndexA], convexShapes[shapeIndexA], faces, indices,
													   vertices, f, triangle);
			b4_cuFloat4 posB = rigidBodies[bodyIndexB].m_pos;
			posB.w = 0.f;
			const b4_cuFloat4 ornB = rigidBodies[bodyIndexB].m_quat;
			const b4_cuFloat4 childPos = gpuChildShapes[child].m_childPosition;
			const b4_cuFloat4 childOrn = gpuChildShapes[child].m_childOrientation;
			b4_cuFloat4 c0, c1;
			capsuleSegment(transform(&childPos, &posB, &ornB), qtMul(ornB, childOrn), collidables[childCollidable].m_height,
						   &c0, &c1);
			CapsuleManifold m;
			capsuleTriangleManifold(c0, c1, collidables[childCollidable].m_radius, triangle, edgeFlags, spec.sphere, &m,
									spec.oneSidedMeshes != 0);
			emitCapsuleManifold(m, false, i, bodyIndexA, bodyIndexB, f, child, rigidBodies, globalContactsOut,
								nGlobalContactsOut, maxContactCapacity);
			return;
		}
		if (collidables[childCollidable].m_shapeType != B4_CU_SHAPE_SPHERE)
			return;

		const int f = concavePairs[i].z;
		btGpuFace face = faces[convexShapes[shapeIndexA].m_faceOffset + f];
		b4_cuFloat4 verticesA[3];
		for (int j = 0; j < 3; j++)
		{
			int index = indices[face.m_indexOffset + j];
			verticesA[j] = vertices[convexShapes[shapeIndexA].m_vertexOffset + index];
		}

		b4_cuFloat4 posB = rigidBodies[bodyIndexB].m_pos;
		posB.w = 0.f;
		b4_cuFloat4 ornB = rigidBodies[bodyIndexB].m_quat;
		b4_cuFloat4 childPosB = gpuChildShapes[child].m_childPosition;
		b4_cuFloat4 spherePos = transform(&childPosB, &posB, &ornB);
		float sphereRadius = collidables[childCollidable].m_radius;

		computeContactSphereTriangle(i, bodyIndexB, bodyIndexA, collidableIndexB, collidableIndexA, rigidBodies,
									 collidables, verticesA, globalContactsOut, nGlobalContactsOut,
									 maxContactCapacity, spec.sphere, spherePos, sphereRadius, rigidBodies[bodyIndexA].m_pos,
									 rigidBodies[bodyIndexA].m_quat, f, child, face.m_edgeFlags,
									 spec.oneSidedMeshes != 0);
	}
}

__global__ void findConcaveSphereContactsKernelImpl(b4_cuInt4* concavePairs, const BodyData* rigidBodies,
													const btCollidableGpu* collidables,
													const ConvexPolyhedronCL* convexShapes, const b4_cuFloat4* vertices,
													const b4_cuFloat4* uniqueEdges, const btGpuFace* faces,
													const int* indices, const btGpuChildShape* gpuChildShapes, btAabbCL* aabbs,
													struct b4_cuContact4Data* __restrict__ globalContactsOut,
													volatile int* nGlobalContactsOut, int numConcavePairs,
													int maxContactCapacity, const int* gCount, b4_cuSpeculative spec)
{
	B4_CU_SPECULATIVE_FROM_DEVICE(spec);
	int i = get_global_id(0);
	if (i >= (gCount ? min(*gCount, numConcavePairs) : numConcavePairs))
		return;
	concaveSpherePair(i, concavePairs, rigidBodies, collidables, convexShapes, vertices, faces, indices, gpuChildShapes,
					  globalContactsOut, nGlobalContactsOut, maxContactCapacity, spec);
}

}  // namespace

#ifdef B4_CPU
bool concaveSphereContactCpu(int pairIndex, const b4_cuInt4* concavePairs, const BodyData* rigidBodies,
							 const btCollidableGpu* collidables, const ConvexPolyhedronCL* convexShapes,
							 const b4_cuFloat4* vertices, const btGpuFace* faces, const int* indices,
							 const btGpuChildShape* gpuChildShapes, b4_cuSpeculative spec, b4_cuContact4Data& out)
{
	B4_CU_SPECULATIVE_FROM_DEVICE(spec);
	int written = 0;  //	(a one-contact buffer: the pair writes at most one)
	concaveSpherePair(pairIndex, concavePairs, rigidBodies, collidables, convexShapes, vertices, faces, indices,
					  gpuChildShapes, &out, &written, 1, spec);
	return written > 0;
}

int primitiveContactCpu(int pairIndex, b4_cuInt4* pairs, const BodyData* rigidBodies, const btCollidableGpu* collidables,
						const ConvexPolyhedronCL* convexShapes, const b4_cuFloat4* vertices,
						const b4_cuFloat4* uniqueEdges, const btGpuFace* faces, const int* indices,
						b4_cuSpeculative spec, const btGpuChildShape* childShapes, b4_cuContact4Data& out)
{
	B4_CU_SPECULATIVE_FROM_DEVICE(spec);
	//	(a plane's contact stores its index in the pair's z: the one-contact buffer's 0, to be the contact's place)
	const int z = pairs[pairIndex].z;
	pairs[pairIndex].z = -0x7fffffff;
	int written = 0;
	if (spec.capsuleHullMode == B4_CU_CAPSULE_HULL_GJK)
		primitivePair<true>(pairIndex, pairs, rigidBodies, collidables, convexShapes, vertices, uniqueEdges, faces,
							indices, &out, &written, 1, spec, childShapes);
	else
		primitivePair<false>(pairIndex, pairs, rigidBodies, collidables, convexShapes, vertices, uniqueEdges, faces,
							 indices, &out, &written, 1, spec, childShapes);
	const bool storesIndex = pairs[pairIndex].z == 0;
	if (!storesIndex)
		pairs[pairIndex].z = z;
	return written > 0 ? (storesIndex ? 2 : 1) : 0;
}
#endif

void primitiveContactsKernel(int blocks, int blockSize, b4_cuInt4* pairs, const BodyData* rigidBodies,
							 const btCollidableGpu* collidables, const ConvexPolyhedronCL* convexShapes,
							 const b4_cuFloat4* vertices, const b4_cuFloat4* uniqueEdges, const btGpuFace* faces,
							 const int* indices, struct b4_cuContact4Data* globalContactsOut, int* nGlobalContactsOut,
							 int numPairs, int maxContactCapacity, cudaStream_t stream, const int* gNumPairs,
							 b4_cuSpeculative spec, const btGpuChildShape* childShapes)
{
#ifdef B4_CPU
	blocks = mmpCpuBlocksFor(blocks, blockSize, gNumPairs, numPairs);  // (cpu/b4_CpuLaunchClamp.h)
	if (blocks <= 0)
		return;
	B4_CPU_THREAD_LIMIT(mmpCpuItems(gNumPairs, numPairs));
#endif
	if (spec.capsuleHullMode == B4_CU_CAPSULE_HULL_GJK)
		B4_LAUNCH(primitiveContactsKernelImpl<true>, blocks, blockSize, 0, stream)(
			pairs, rigidBodies, collidables, convexShapes, vertices, uniqueEdges, faces, indices, globalContactsOut,
			nGlobalContactsOut, numPairs, maxContactCapacity, gNumPairs, spec, childShapes);
	else
		B4_LAUNCH(primitiveContactsKernelImpl<false>, blocks, blockSize, 0, stream)(
			pairs, rigidBodies, collidables, convexShapes, vertices, uniqueEdges, faces, indices, globalContactsOut,
			nGlobalContactsOut, numPairs, maxContactCapacity, gNumPairs, spec, childShapes);
}

void processCompoundPairsPrimitivesKernel(int blocks, int blockSize, const b4_cuInt4* gpuCompoundPairs,
										  const BodyData* rigidBodies, const btCollidableGpu* collidables,
										  const ConvexPolyhedronCL* convexShapes, const b4_cuFloat4* vertices,
										  const b4_cuFloat4* uniqueEdges, const btGpuFace* faces, const int* indices,
										  btAabbCL* aabbs, const btGpuChildShape* gpuChildShapes,
										  struct b4_cuContact4Data* globalContactsOut, int* nGlobalContactsOut,
										  int numCompoundPairs, int maxContactCapacity, cudaStream_t stream, const int* gCount,
										  b4_cuSpeculative spec)
{
#ifdef B4_CPU
	blocks = mmpCpuBlocksFor(blocks, blockSize, gCount, numCompoundPairs);  // (cpu/b4_CpuLaunchClamp.h)
	if (blocks <= 0)
		return;
	B4_CPU_THREAD_LIMIT(mmpCpuItems(gCount, numCompoundPairs));
#endif
	if (spec.capsuleHullMode == B4_CU_CAPSULE_HULL_GJK)
		B4_LAUNCH(processCompoundPairsPrimitivesKernelImpl<true>, blocks, blockSize, 0, stream)(
			gpuCompoundPairs, rigidBodies, collidables, convexShapes, vertices, uniqueEdges, faces, indices, aabbs,
			gpuChildShapes, globalContactsOut, nGlobalContactsOut, numCompoundPairs, maxContactCapacity, gCount, spec);
	else
		B4_LAUNCH(processCompoundPairsPrimitivesKernelImpl<false>, blocks, blockSize, 0, stream)(
			gpuCompoundPairs, rigidBodies, collidables, convexShapes, vertices, uniqueEdges, faces, indices, aabbs,
			gpuChildShapes, globalContactsOut, nGlobalContactsOut, numCompoundPairs, maxContactCapacity, gCount, spec);
}

void findConcaveSphereContactsKernel(int blocks, int blockSize, b4_cuInt4* concavePairs, const BodyData* rigidBodies,
									 const btCollidableGpu* collidables, const ConvexPolyhedronCL* convexShapes,
									 const b4_cuFloat4* vertices, const b4_cuFloat4* uniqueEdges, const btGpuFace* faces,
									 const int* indices, const btGpuChildShape* gpuChildShapes, btAabbCL* aabbs,
									 struct b4_cuContact4Data* globalContactsOut, int* nGlobalContactsOut,
									 int numConcavePairs, int maxContactCapacity, cudaStream_t stream, const int* gCount,
									 b4_cuSpeculative spec)
{
	B4_LAUNCH(findConcaveSphereContactsKernelImpl, blocks, blockSize, 0, stream)(
		concavePairs, rigidBodies, collidables, convexShapes, vertices, uniqueEdges, faces, indices, gpuChildShapes, aabbs,
		globalContactsOut, nGlobalContactsOut, numConcavePairs, maxContactCapacity, gCount, spec);
}

}  // namespace b4_cuda
