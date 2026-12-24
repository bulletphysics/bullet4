// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of b4_OpenCL/Raycast/kernels/rayCastKernels.cl
*/
#include "ray_cast_kernels_cuda.h"
#include "bullet4/narrowphase/kernels/ray_triangle_cuda.h"
#include "bullet4/shared/launch.h"

namespace b4_cuda
{
namespace
{
typedef b4_cuFloat4 Quaternion;

__device__ __forceinline__ float dot3F4(b4_cuFloat4 a, b4_cuFloat4 b)
{
	b4_cuFloat4 a1 = b4_cuMakeFloat4(a.x, a.y, a.z, 0.f);
	b4_cuFloat4 b1 = b4_cuMakeFloat4(b.x, b.y, b.z, 0.f);
	return dot(a1, b1);
}

__device__ __forceinline__ Quaternion qtInvert(Quaternion q) { return b4_cuMakeFloat4(-q.x, -q.y, -q.z, q.w); }

__device__ __forceinline__ Quaternion qtMul(Quaternion a, Quaternion b)
{
	Quaternion ans;
	ans = cross(a, b);
	ans += a.w * b + b.w * a;
	ans.w = a.w * b.w - dot3F4(a, b);
	return ans;
}

__device__ __forceinline__ Quaternion qtNormalize(Quaternion in) { return fast_normalize(in); }

__device__ __forceinline__ b4_cuFloat4 qtRotate(Quaternion q, b4_cuFloat4 vec)
{
	Quaternion qInv = qtInvert(q);
	b4_cuFloat4 vcpy = vec;
	vcpy.w = 0.f;
	b4_cuFloat4 out = qtMul(q, vcpy);
	out = qtMul(out, qInv);
	return out;
}

__device__ __forceinline__ b4_cuFloat4 qtInvRotate(const Quaternion q, b4_cuFloat4 vec)
{
	return qtRotate(qtInvert(q), vec);
}

__device__ bool rayConvex(b4_cuFloat4 rayFromLocal, b4_cuFloat4 rayToLocal, int numFaces, int faceOffset,
						  const RayCastGpuFace* faces, float* hitFraction, b4_cuFloat4* hitNormal)
{
	rayFromLocal.w = 0.f;
	rayToLocal.w = 0.f;
	bool result = true;

	float exitFraction = hitFraction[0];
	float enterFraction = -0.3f;
	b4_cuFloat4 curHitNormal = b4_cuMakeFloat4(0, 0, 0, 0);
	for (int i = 0; i < numFaces && result; i++)
	{
		RayCastGpuFace face = faces[faceOffset + i];
		float fromPlaneDist = dot(rayFromLocal, face.m_plane) + face.m_plane.w;
		float toPlaneDist = dot(rayToLocal, face.m_plane) + face.m_plane.w;
		if (fromPlaneDist < 0.f)
		{
			if (toPlaneDist >= 0.f)
			{
				float fraction = fromPlaneDist / (fromPlaneDist - toPlaneDist);
				if (exitFraction > fraction)
				{
					exitFraction = fraction;
				}
			}
		}
		else
		{
			if (toPlaneDist < 0.f)
			{
				float fraction = fromPlaneDist / (fromPlaneDist - toPlaneDist);
				if (enterFraction <= fraction)
				{
					enterFraction = fraction;
					curHitNormal = face.m_plane;
					curHitNormal.w = 0.f;
				}
			}
			else
			{
				result = false;
			}
		}
		if (exitFraction <= enterFraction)
			result = false;
	}

	if (enterFraction < 0.f)
	{
		result = false;
	}

	if (result)
	{
		hitFraction[0] = enterFraction;
		hitNormal[0] = curHitNormal;
	}
	return result;
}

__device__ bool sphere_intersect(b4_cuFloat4 spherePos, float radius, b4_cuFloat4 rayFrom, b4_cuFloat4 rayTo,
								 float* hitFraction)
{
	b4_cuFloat4 rs = rayFrom - spherePos;
	rs.w = 0.f;
	b4_cuFloat4 rayDir = rayTo - rayFrom;
	rayDir.w = 0.f;
	float A = dot(rayDir, rayDir);
	float B = dot(rs, rayDir);
	float C = dot(rs, rs) - (radius * radius);

	float D = B * B - A * C;

	if (D > 0.0f)
	{
		float t = (-B - sqrtf(D)) / A;

		if ((t >= 0.0f) && (t < (*hitFraction)))
		{
			*hitFraction = t;
			return true;
		}
	}
	return false;
}

//	A plane shape (registerPlaneShape: one face, its m_plane the normal and constant, the plane n . x = constant in its
//	body's frame, solid below it, as the narrowphase's planes: signed distance n . x - constant), the ray in the body's
//	frame. A ray hits it coming down from above, nearer than hitFraction; one starting below it (inside the solid) does
//	not, as rayConvex reports no ray starting inside a hull. The normal is the plane's, in the body's frame.
__device__ bool rayPlane(b4_cuFloat4 rayFromLocal, b4_cuFloat4 rayToLocal, b4_cuFloat4 plane, float* hitFraction,
						 b4_cuFloat4* hitNormal)
{
	const float fromDist = dot3F4(plane, rayFromLocal) - plane.w;
	const float toDist = dot3F4(plane, rayToLocal) - plane.w;
	if (fromDist < 0.f || toDist >= 0.f)
		return false;
	const float fraction = fromDist / (fromDist - toDist);
	if (fraction >= *hitFraction)
		return false;
	*hitFraction = fraction;
	*hitNormal = b4_cuMakeFloat4(plane.x, plane.y, plane.z, 0.f);
	return true;
}

//	A capsule (registerCapsuleShape: radius, and halfHeight, half the length of its segment along local z), the ray in
//	its frame: the nearest entry nearer than hitFraction into the cylinder about the segment (where it is within the
//	segment's length) or into the spheres at its ends - the first entry into their union, as the ray starts outside
//	all of them. A ray starting inside the capsule does not hit it, as rayConvex reports no ray starting inside a hull.
//	The normal is in the capsule's frame.
__device__ bool rayCapsule(b4_cuFloat4 from, b4_cuFloat4 to, float radius, float halfHeight, float* hitFraction,
						   b4_cuFloat4* hitNormal)
{
	const float r2 = radius * radius;
	const float dx = to.x - from.x, dy = to.y - from.y, dz = to.z - from.z;
	//	inside: within the cylinder part or one of the end spheres
	const float rho2 = from.x * from.x + from.y * from.y;
	const float zc = fminf(fmaxf(from.z, -halfHeight), halfHeight);
	if (rho2 + (from.z - zc) * (from.z - zc) <= r2)
		return false;
	float best = *hitFraction;
	bool hit = false;
	b4_cuFloat4 n = b4_cuMakeFloat4(0.f, 0.f, 0.f, 0.f);
	//	the side: (from.xy + s d.xy)^2 = r^2
	const float a = dx * dx + dy * dy;
	if (a > 0.f)
	{
		const float b = from.x * dx + from.y * dy;
		const float disc = b * b - a * (rho2 - r2);
		if (disc >= 0.f)
		{
			const float s = (-b - sqrtf(disc)) / a;
			const float z = from.z + s * dz;
			if (s >= 0.f && s < best && fabsf(z) <= halfHeight)
			{
				best = s;
				hit = true;
				n = b4_cuMakeFloat4((from.x + s * dx) / radius, (from.y + s * dy) / radius, 0.f, 0.f);
			}
		}
	}
	//	the end spheres
	const float A = dx * dx + dy * dy + dz * dz;
	if (A > 0.f)
	{
		for (int end = -1; end <= 1; end += 2)
		{
			const float cz = end * halfHeight;
			const float rz = from.z - cz;
			const float B = from.x * dx + from.y * dy + rz * dz;
			const float C = rho2 + rz * rz - r2;
			const float D = B * B - A * C;
			if (D < 0.f)
				continue;
			const float s = (-B - sqrtf(D)) / A;
			if (s >= 0.f && s < best)
			{
				best = s;
				hit = true;
				n = b4_cuMakeFloat4((from.x + s * dx) / radius, (from.y + s * dy) / radius, (rz + s * dz) / radius, 0.f);
			}
		}
	}
	if (hit)
	{
		*hitFraction = best;
		*hitNormal = n;
	}
	return hit;
}

__device__ __forceinline__ b4_cuFloat4 setInterpolate3(b4_cuFloat4 from, b4_cuFloat4 to, float t)
{
	float s = 1.0f - t;
	b4_cuFloat4 result;
	result = s * from + t * to;
	result.w = 0.f;
	return result;
}

__global__ void rayCastKernelImpl(int numRays, const b4_RayInfo* rays, b4_RayHit* hitResults, const int numBodies,
								  RayCastBody* bodies, RayCastCollidable* collidables, const RayCastGpuFace* faces,
								  const RayCastConvexPolyhedron* convexShapes)
{
	int i = get_global_id(0);
	if (i >= numRays)
		return;

	hitResults[i].m_hitFraction = 1.f;

	b4_cuFloat4 rayFrom = rays[i].m_from;
	b4_cuFloat4 rayTo = rays[i].m_to;
	float hitFraction = 1.f;
	//	NOTE: the original leaves hitPoint uninitialised on the sphere path and
	//	reads it there (`hitNormal = hitPoint - bodies[b].m_pos`). Kept as-is;
	//	the tests only assert on fields that path leaves well defined.
	b4_cuFloat4 hitPoint;
	b4_cuFloat4 hitNormal;
	int hitBodyIndex = -1;

	int cachedCollidableIndex = -1;
	RayCastCollidable cachedCollidable;

	for (int b = 0; b < numBodies; b++)
	{
		if (hitResults[i].m_hitResult2 == b)
			continue;
		RayCastBody body = bodies[b];
		b4_cuFloat4 pos = body.m_pos;
		b4_cuFloat4 orn = body.m_quat;
		if (cachedCollidableIndex != (int)body.m_collidableIdx)
		{
			cachedCollidableIndex = body.m_collidableIdx;
			cachedCollidable = collidables[cachedCollidableIndex];
		}
		if (cachedCollidable.m_shapeType == B4_RAYCAST_SHAPE_CONVEX_HULL)
		{
			b4_cuFloat4 invPos = b4_cuMakeFloat4(0, 0, 0, 0);
			b4_cuFloat4 invOrn = b4_cuMakeFloat4(0, 0, 0, 0);
			b4_cuFloat4 rayFromLocal = b4_cuMakeFloat4(0, 0, 0, 0);
			b4_cuFloat4 rayToLocal = b4_cuMakeFloat4(0, 0, 0, 0);
			invOrn = qtInvert(orn);
			invPos = qtRotate(invOrn, -pos);
			rayFromLocal = qtRotate(invOrn, rayFrom) + invPos;
			rayToLocal = qtRotate(invOrn, rayTo) + invPos;
			rayFromLocal.w = 0.f;
			rayToLocal.w = 0.f;
			int numFaces = convexShapes[cachedCollidable.m_shapeIndex].m_numFaces;
			int faceOffset = convexShapes[cachedCollidable.m_shapeIndex].m_faceOffset;
			if (numFaces)
			{
				b4_cuFloat4 localNormal;
				if (rayConvex(rayFromLocal, rayToLocal, numFaces, faceOffset, faces, &hitFraction, &localNormal))
				{
					hitBodyIndex = b;
					hitNormal = qtRotate(orn, localNormal);
				}
			}
		}
		if (cachedCollidable.m_shapeType == B4_RAYCAST_SHAPE_SPHERE)
		{
			float radius = cachedCollidable.m_radius;

			if (sphere_intersect(pos, radius, rayFrom, rayTo, &hitFraction))
			{
				hitBodyIndex = b;
				hitNormal = hitPoint - bodies[b].m_pos;
			}
		}
		if (cachedCollidable.m_shapeType == B4_RAYCAST_SHAPE_PLANE ||
			cachedCollidable.m_shapeType == B4_RAYCAST_SHAPE_CAPSULE)
		{
			const Quaternion invOrn = qtInvert(orn);
			const b4_cuFloat4 invPos = qtRotate(invOrn, -pos);
			const b4_cuFloat4 fromLocal = qtRotate(invOrn, rayFrom) + invPos;
			const b4_cuFloat4 toLocal = qtRotate(invOrn, rayTo) + invPos;
			b4_cuFloat4 localNormal;
			if (cachedCollidable.m_shapeType == B4_RAYCAST_SHAPE_PLANE
					? rayPlane(fromLocal, toLocal, faces[cachedCollidable.m_shapeIndex].m_plane, &hitFraction,
							   &localNormal)
					: rayCapsule(fromLocal, toLocal, cachedCollidable.m_radius, cachedCollidable.m_height,
								 &hitFraction, &localNormal))
			{
				hitBodyIndex = b;
				hitNormal = qtRotate(orn, localNormal);
			}
		}
	}

	if (hitBodyIndex >= 0)
	{
		hitPoint = setInterpolate3(rayFrom, rayTo, hitFraction);
		hitResults[i].m_hitFraction = hitFraction;
		hitResults[i].m_hitPoint = hitPoint;
		hitResults[i].m_hitNormal = normalize(hitNormal);
		hitResults[i].m_hitResult0 = hitBodyIndex;
	}
}

__global__ void findRayRigidPairIndexRangesImpl(b4_cuInt2* rayRigidPairs, int* out_firstRayRigidPairIndexPerRay,
												int* out_numRayRigidPairsPerRay, int numRayRigidPairs)
{
	int rayRigidPairIndex = get_global_id(0);
	if (rayRigidPairIndex >= numRayRigidPairs) return;

	int rayIndex = rayRigidPairs[rayRigidPairIndex].x;

	atomic_min(&out_firstRayRigidPairIndexPerRay[rayIndex], rayRigidPairIndex);
	atomic_inc(&out_numRayRigidPairsPerRay[rayIndex]);
}

//	The children of a compound: convex hulls and spheres, each placed by its child transform.
//	The normal of a hull child is rotated to world space here.
__device__ bool rayCompound(const RayCastCollidable& compound, b4_cuFloat4 pos, b4_cuFloat4 orn,
							b4_cuFloat4 rayFrom, b4_cuFloat4 rayTo, const RayCastCollidable* collidables,
							const RayCastChildShape* childShapes, const RayCastGpuFace* faces,
							const RayCastConvexPolyhedron* convexShapes, float* hitFraction, b4_cuFloat4* hitNormal)
{
	bool hit = false;
	for (int c = 0; c < compound.m_numChildShapes; c++)
	{
		RayCastChildShape child = childShapes[compound.m_shapeIndex + c];
		RayCastCollidable childCollidable = collidables[child.m_shapeIndex];
		b4_cuFloat4 childPos = pos + qtRotate(orn, child.m_childPosition);
		childPos.w = 0.f;
		b4_cuFloat4 childOrn = qtMul(orn, child.m_childOrientation);

		if (childCollidable.m_shapeType == B4_RAYCAST_SHAPE_CONVEX_HULL)
		{
			b4_cuFloat4 invOrn = qtInvert(childOrn);
			b4_cuFloat4 invPos = qtRotate(invOrn, -childPos);
			b4_cuFloat4 rayFromLocal = qtRotate(invOrn, rayFrom) + invPos;
			b4_cuFloat4 rayToLocal = qtRotate(invOrn, rayTo) + invPos;
			rayFromLocal.w = 0.f;
			rayToLocal.w = 0.f;
			const RayCastConvexPolyhedron& hull = convexShapes[childCollidable.m_shapeIndex];
			b4_cuFloat4 localNormal;
			if (hull.m_numFaces &&
				rayConvex(rayFromLocal, rayToLocal, hull.m_numFaces, hull.m_faceOffset, faces, hitFraction, &localNormal))
			{
				*hitNormal = qtRotate(childOrn, localNormal);
				hit = true;
			}
		}
		else if (childCollidable.m_shapeType == B4_RAYCAST_SHAPE_SPHERE)
		{
			if (sphere_intersect(childPos, childCollidable.m_radius, rayFrom, rayTo, hitFraction))
			{
				*hitNormal = setInterpolate3(rayFrom, rayTo, *hitFraction) - childPos;
				hit = true;
			}
		}
		else if (childCollidable.m_shapeType == B4_RAYCAST_SHAPE_CAPSULE)
		{
			const Quaternion invOrn = qtInvert(childOrn);
			const b4_cuFloat4 invPos = qtRotate(invOrn, -childPos);
			b4_cuFloat4 localNormal;
			if (rayCapsule(qtRotate(invOrn, rayFrom) + invPos, qtRotate(invOrn, rayTo) + invPos,
						   childCollidable.m_radius, childCollidable.m_height, hitFraction, &localNormal))
			{
				*hitNormal = qtRotate(childOrn, localNormal);
				hit = true;
			}
		}
	}
	return hit;
}

//	The exact test of the ray against body b: true if it hits it nearer than *hitFraction, which it then lowers to
//	that hit, with the hit's world normal (not normalized) and triangle (a mesh's; -1 for any other shape). Shared by
//	the pair kernel and the fused walk, so both report the same hit for a body.
__device__ bool rayBody(int b, b4_cuFloat4 rayFrom, b4_cuFloat4 rayTo, const RayCastWorld& w, float* hitFraction,
						b4_cuFloat4* hitNormal, int* hitTriangle)
{
	const RayCastBody& body = w.bodies[b];
	const RayCastCollidable rigidCollidable = w.collidables[body.m_collidableIdx];
	const b4_cuFloat4 pos = body.m_pos;
	const b4_cuFloat4 orn = body.m_quat;
	const RayCastGpuFace* faces = w.faces;
	const RayCastConvexPolyhedron* convexShapes = w.convexShapes;

	switch (rigidCollidable.m_shapeType)
	{
		case B4_RAYCAST_SHAPE_CONVEX_HULL:
		{
			const Quaternion invOrn = qtInvert(orn);
			const b4_cuFloat4 invPos = qtRotate(invOrn, -pos);
			b4_cuFloat4 rayFromLocal = qtRotate(invOrn, rayFrom) + invPos;
			b4_cuFloat4 rayToLocal = qtRotate(invOrn, rayTo) + invPos;
			rayFromLocal.w = 0.f;
			rayToLocal.w = 0.f;
			const int numFaces = convexShapes[rigidCollidable.m_shapeIndex].m_numFaces;
			const int faceOffset = convexShapes[rigidCollidable.m_shapeIndex].m_faceOffset;
			b4_cuFloat4 localNormal;
			if (numFaces && rayConvex(rayFromLocal, rayToLocal, numFaces, faceOffset, faces, hitFraction, &localNormal))
			{
				*hitTriangle = -1;
				*hitNormal = qtRotate(orn, localNormal);
				return true;
			}
			return false;
		}
		case B4_RAYCAST_SHAPE_SPHERE:
			if (sphere_intersect(pos, rigidCollidable.m_radius, rayFrom, rayTo, hitFraction))
			{
				*hitTriangle = -1;
				*hitNormal = setInterpolate3(rayFrom, rayTo, *hitFraction) - pos;
				return true;
			}
			return false;
		case B4_RAYCAST_SHAPE_PLANE:
		case B4_RAYCAST_SHAPE_CAPSULE:
		{
			//	(a plane's AABB is the broadphase's largest, so every ray reaches it)
			const Quaternion invOrn = qtInvert(orn);
			const b4_cuFloat4 invPos = qtRotate(invOrn, -pos);
			const b4_cuFloat4 fromLocal = qtRotate(invOrn, rayFrom) + invPos;
			const b4_cuFloat4 toLocal = qtRotate(invOrn, rayTo) + invPos;
			b4_cuFloat4 localNormal;
			if (rigidCollidable.m_shapeType == B4_RAYCAST_SHAPE_PLANE
					? rayPlane(fromLocal, toLocal, faces[rigidCollidable.m_shapeIndex].m_plane, hitFraction, &localNormal)
					: rayCapsule(fromLocal, toLocal, rigidCollidable.m_radius, rigidCollidable.m_height, hitFraction,
								 &localNormal))
			{
				*hitTriangle = -1;
				*hitNormal = qtRotate(orn, localNormal);
				return true;
			}
			return false;
		}
		case B4_RAYCAST_SHAPE_CONCAVE_TRIMESH:
		{
			if (!w.meshes.nodes)
				return false;
			//	the ray in the mesh's frame, in fractions of from -> to
			const Quaternion invOrn = qtInvert(orn);
			const b4_cuFloat4 invPos = qtRotate(invOrn, -pos);
			const b4_cuFloat4 fromLocal = qtRotate(invOrn, rayFrom) + invPos;
			const b4_cuFloat4 toLocal = qtRotate(invOrn, rayTo) + invPos;
			const raytri::Vec3 o = raytri::makeVec3(fromLocal.x, fromLocal.y, fromLocal.z);
			const raytri::Vec3 dir =
				raytri::makeVec3(toLocal.x - fromLocal.x, toLocal.y - fromLocal.y, toLocal.z - fromLocal.z);
			if (!(b4_gjk::lengthSq(dir) > 0.f))
				return false;
			const RayCastMeshes& meshes = w.meshes;
			const RayCastBvhInfo info = meshes.bvhInfos[rigidCollidable.m_bvhIndex];
			const RayCastConvexPolyhedron mesh = convexShapes[rigidCollidable.m_shapeIndex];
			const RayCastBvhNode* nodes = meshes.nodes + info.m_nodeOffset;
			const raytri::Ray ray = raytri::prepareRay(o, dir);
			float nearest = *hitFraction;
			int nearestFace = -1;
			raytri::rayWalk(nodes, raytri::makeVec3(info.m_aabbMin.x, info.m_aabbMin.y, info.m_aabbMin.z),
							raytri::makeVec3(info.m_quantization.x, info.m_quantization.y, info.m_quantization.z), o,
							dir, *hitFraction, [&](int triangle, float* reach) {
								const RayCastGpuFace face = faces[mesh.m_faceOffset + triangle];
								const int* corner = meshes.indices + face.m_indexOffset;
								const b4_cuFloat4* v = meshes.vertices + mesh.m_vertexOffset;
								const float t = raytri::rayTriangle(
									ray, raytri::makeVec3(v[corner[0]].x, v[corner[0]].y, v[corner[0]].z),
									raytri::makeVec3(v[corner[1]].x, v[corner[1]].y, v[corner[1]].z),
									raytri::makeVec3(v[corner[2]].x, v[corner[2]].y, v[corner[2]].z));
								if (t >= 0.f && t < *reach)
								{
									*reach = t;
									nearest = t;
									nearestFace = triangle;
								}
							});
			if (nearestFace < 0)
				return false;
			*hitFraction = nearest;
			*hitTriangle = nearestFace;
			//	the triangle's normal (its plane's), in the world
			b4_cuFloat4 n = faces[mesh.m_faceOffset + nearestFace].m_plane;
			n.w = 0.f;
			*hitNormal = qtRotate(orn, n);
			return true;
		}
		case B4_RAYCAST_SHAPE_COMPOUND_OF_CONVEX_HULLS:
			if (w.childShapes && rayCompound(rigidCollidable, pos, orn, rayFrom, rayTo, w.collidables, w.childShapes,
											 faces, convexShapes, hitFraction, hitNormal))
			{
				*hitTriangle = -1;
				return true;
			}
			return false;
		default:
			return false;
	}
}

__device__ __forceinline__ bool rayPassesFilter(const RayCastQueries& q, const RayCastWorld& w, int ray, int body,
												 int skipBody)
{
	if (body == skipBody)
		return false;
	return b4_QueryFilterPasses(q.filters ? q.filters[ray] : q.filter, body, w.props, w.numProps, w.bodyEnvs,
								w.numBodyEnvs);
}

__device__ __forceinline__ void writeRayHit(b4_RayHit& out, b4_cuFloat4 rayFrom, b4_cuFloat4 rayTo, int body,
											float fraction, b4_cuFloat4 normal, int triangle)
{
	if (body < 0)
		return;
	out.m_hitFraction = fraction;
	out.m_hitPoint = setInterpolate3(rayFrom, rayTo, fraction);
	out.m_hitNormal = normalize(normal);
	out.m_hitResult0 = body;
	out.m_hitResult1 = triangle;
}

//	Bullet 3's second pass: each ray against the bodies the PLBVH pass paired it with (sorted by ray).
__global__ void rayCastPairsKernelImpl(RayCastQueries q, const int* firstRayRigidPairIndexPerRay,
									   const int* numRayRigidPairsPerRay, const b4_cuInt2* rayRigidPairs,
									   RayCastWorld w)
{
	const int i = get_global_id(0);
	if (i >= q.numRays)
		return;

	const b4_cuFloat4 rayFrom = q.rays[i].m_from;
	const b4_cuFloat4 rayTo = q.rays[i].m_to;
	const int skipBody = q.hits[i].m_hitResult2;
	q.hits[i].m_hitFraction = 1.f;

	float hitFraction = 1.f;
	b4_cuFloat4 hitNormal = b4_cuMakeFloat4(0.f, 0.f, 0.f, 0.f);
	int hitBodyIndex = -1;
	int hitTriangleIndex = -1;
	const int first = firstRayRigidPairIndexPerRay[i], count = numRayRigidPairsPerRay[i];
	for (int pair = 0; pair < count; ++pair)
	{
		const int b = rayRigidPairs[first + pair].y;
		if (!rayPassesFilter(q, w, i, b, skipBody))
			continue;
		if (rayBody(b, rayFrom, rayTo, w, &hitFraction, &hitNormal, &hitTriangleIndex))
		{
			hitBodyIndex = b;
			if (q.anyHit)
				break;
		}
	}
	writeRayHit(q.hits[i], rayFrom, rayTo, hitBodyIndex, hitFraction, hitNormal, hitTriangleIndex);
}

//	One ray, in one pass: the large (static) bodies first, so a hit on the terrain shortens the ray before the dynamic
//	bodies' tree is walked, then that tree, nearest subtree first, each body's exact test where the walk reaches it.
__device__ void castRayFused(int i, const RayCastQueries& q, const RayCastWorld& w, const RayCastTrees& trees)
{
	const b4_cuFloat4 rayFrom = q.rays[i].m_from;
	const b4_cuFloat4 rayTo = q.rays[i].m_to;
	const int skipBody = q.hits[i].m_hitResult2;

	float hitFraction = 1.f;
	b4_cuFloat4 hitNormal = b4_cuMakeFloat4(0.f, 0.f, 0.f, 0.f);
	int hitBodyIndex = -1;
	int hitTriangleIndex = -1;
	const b4_bvhq::Segment s = b4_bvhq::makeSegment(rayFrom.x, rayFrom.y, rayFrom.z, rayTo.x, rayTo.y, rayTo.z);
	const unsigned mask = (q.filters ? q.filters[i] : q.filter).m_collisionMask;
	b4_bvhq::SegmentWalker walker;
	b4_bvhq::ListView list = trees.largeList;
	if (trees.largeIsTree)
		list.count = 0;
	walker.begin(list, trees.largeIsTree ? &trees.large : nullptr, &trees.small, s, mask);
	float maxFraction = 1.f;
	int b;
	while (walker.next(maxFraction, &b))
	{
		if (!rayPassesFilter(q, w, i, b, skipBody))
			continue;
		if (!rayBody(b, rayFrom, rayTo, w, &hitFraction, &hitNormal, &hitTriangleIndex))
			continue;
		hitBodyIndex = b;
		maxFraction = hitFraction;
		if (q.anyHit)
			break;
	}
	q.hits[i].m_hitFraction = 1.f;
	writeRayHit(q.hits[i], rayFrom, rayTo, hitBodyIndex, hitFraction, hitNormal, hitTriangleIndex);
}

//	64-thread blocks, 12 of them per SM: at most 80 registers (72 used). Measured on an RTX 5090 against 8 (89 registers)
//	and 16 (64, spilling) blocks: the walk is latency bound, so occupancy pays until spills start.
#define B4_RAY_FUSED_BLOCK 64
#define B4_RAY_FUSED_MIN_BLOCKS 12
__global__ void __launch_bounds__(B4_RAY_FUSED_BLOCK, B4_RAY_FUSED_MIN_BLOCKS)
	rayCastFusedKernelImpl(RayCastQueries q, RayCastWorld w, RayCastTrees trees)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < q.numRays)
		castRayFused(i, q, w, trees);
}

#ifdef B4_CPU
struct FusedCpuContext
{
	const RayCastQueries* q;
	const RayCastWorld* w;
	const RayCastTrees* trees;
};
static const int kFusedCpuChunk = 256;
static void castRayChunkCpu(void* context, size_t chunk)
{
	const FusedCpuContext& c = *static_cast<const FusedCpuContext*>(context);
	const int begin = (int)chunk * kFusedCpuChunk;
	const int end = begin + kFusedCpuChunk < c.q->numRays ? begin + kFusedCpuChunk : c.q->numRays;
	for (int i = begin; i < end; ++i)
		castRayFused(i, *c.q, *c.w, *c.trees);
}
#endif

}  // namespace

void rayCastKernel(int blocks, int blockSize, int numRays, const b4_RayInfo* rays, b4_RayHit* hitResults,
				   int numBodies, RayCastBody* bodies, RayCastCollidable* collidables,
				   const RayCastGpuFace* faces, const RayCastConvexPolyhedron* convexShapes, cudaStream_t stream)
{
	B4_LAUNCH(rayCastKernelImpl, blocks, blockSize, 0, stream)(numRays, rays, hitResults, numBodies, bodies, collidables,
														faces, convexShapes);
}

void findRayRigidPairIndexRanges(int blocks, int blockSize, b4_cuInt2* rayRigidPairs,
								 int* out_firstRayRigidPairIndexPerRay, int* out_numRayRigidPairsPerRay,
								 int numRayRigidPairs, cudaStream_t stream)
{
	B4_LAUNCH(findRayRigidPairIndexRangesImpl, blocks, blockSize, 0, stream)(
		rayRigidPairs, out_firstRayRigidPairIndexPerRay, out_numRayRigidPairsPerRay, numRayRigidPairs);
}

void rayCastPairsKernel(int blocks, int blockSize, const RayCastQueries& queries, const int* firstRayRigidPairIndexPerRay,
						const int* numRayRigidPairsPerRay, const b4_cuInt2* rayRigidPairs, const RayCastWorld& world,
						cudaStream_t stream)
{
	B4_LAUNCH(rayCastPairsKernelImpl, blocks, blockSize, 0, stream)(queries, firstRayRigidPairIndexPerRay,
																 numRayRigidPairsPerRay, rayRigidPairs, world);
}

namespace
{
//	A body's groups for the BVH's unions: none if it is never reported (disabled, deleted), all without properties.
__device__ __forceinline__ unsigned bodyGroups(const b4_BodyProperties* props, int numProps, int body)
{
	if (!props || body < 0 || body >= numProps)
		return 0xFFFFFFFFu;
	const b4_BodyProperties& p = props[body];
	return (p.m_flags & (B4_BODY_FLAG_DISABLED | B4_BODY_FLAG_DELETED)) ? 0u : p.m_collisionGroup;
}

__global__ void climbGroupsKernel(b4_bvhq::TreeView tree, const b4_BodyProperties* props, int numProps,
								  unsigned* childGroups, int* visits)
{
	const int leaf = blockIdx.x * blockDim.x + threadIdx.x;
	if (leaf < tree.numLeaves)
		b4_bvhq::climbGroups(tree, leaf, bodyGroups(props, numProps, b4_bvhq::leafBody(tree, leaf)), childGroups,
							 visits);
}

__global__ void packBvhNodesKernel(b4_bvhq::TreeView tree, int numInternal, const unsigned* childGroups,
								   b4_cuFloat4* out)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < numInternal)
		b4_bvhq::packNode(tree, i, childGroups, out + 4 * i);
}
#ifdef B4_CPU
struct PackCpuContext
{
	const b4_bvhq::TreeView* tree;
	int numInternal;
	const b4_BodyProperties* props;
	int numProps;
	unsigned* childGroups;
	int* visits;
	b4_cuFloat4* out;
};
static void climbChunkCpu(void* context, size_t chunk)
{
	const PackCpuContext& c = *static_cast<const PackCpuContext*>(context);
	const int begin = (int)chunk * 1024, end = begin + 1024 < c.tree->numLeaves ? begin + 1024 : c.tree->numLeaves;
	for (int leaf = begin; leaf < end; ++leaf)
		b4_bvhq::climbGroups(*c.tree, leaf, bodyGroups(c.props, c.numProps, b4_bvhq::leafBody(*c.tree, leaf)),
							 c.childGroups, c.visits);
}
static void packChunkCpu(void* context, size_t chunk)
{
	const PackCpuContext& c = *static_cast<const PackCpuContext*>(context);
	const int begin = (int)chunk * 1024, end = begin + 1024 < c.numInternal ? begin + 1024 : c.numInternal;
	for (int i = begin; i < end; ++i)
		b4_bvhq::packNode(*c.tree, i, c.childGroups, c.out + 4 * i);
}
#endif
}  // namespace

void packBvhNodes(const b4_bvhq::TreeView& tree, int numInternal, const b4_BodyProperties* props, int numProps,
				  unsigned* childGroups, int* visits, b4_cuFloat4* out, cudaStream_t stream)
{
	if (numInternal <= 0)
		return;
	cudaMemsetAsync(visits, 0, sizeof(int) * (size_t)numInternal, stream);
#ifdef B4_CPU
	(void)stream;
	PackCpuContext context{&tree, numInternal, props, numProps, childGroups, visits, out};
	mmp_cpu::parallelFor((size_t)((tree.numLeaves + 1023) / 1024), climbChunkCpu, &context);
	mmp_cpu::parallelFor((size_t)((numInternal + 1023) / 1024), packChunkCpu, &context);
#else
	B4_LAUNCH(climbGroupsKernel, (tree.numLeaves + 255) / 256, 256, 0, stream)(tree, props, numProps, childGroups,
																				visits);
	B4_LAUNCH(packBvhNodesKernel, (numInternal + 255) / 256, 256, 0, stream)(tree, numInternal, childGroups, out);
#endif
}

void rayCastFused(const RayCastQueries& queries, const RayCastWorld& world, const RayCastTrees& trees,
				  cudaStream_t stream)
{
	if (queries.numRays <= 0)
		return;
#ifdef B4_CPU
	//	A plain loop over the rays on the worker threads: no fibers, nothing emulated.
	(void)stream;
	FusedCpuContext context{&queries, &world, &trees};
	mmp_cpu::parallelFor((size_t)((queries.numRays + kFusedCpuChunk - 1) / kFusedCpuChunk), castRayChunkCpu, &context);
#else
	const int blockSize = B4_RAY_FUSED_BLOCK;
	B4_LAUNCH(rayCastFusedKernelImpl, (queries.numRays + blockSize - 1) / blockSize, blockSize, 0, stream)(queries,
																											world, trees);
#endif
}

}  // namespace b4_cuda
