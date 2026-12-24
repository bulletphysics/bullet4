// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
GJK and EPA in Bullet 4: the shared types for the distance between two convex point clouds, each given in its own
frame and placed in the world by a rigid transform.

Bullet 4's heritage is primarily Bullet 3's OpenCL GPU pipeline, plus recent learnings from other engines, including
Box3D, Jolt, MuJoCo and Newton Physics. For GJK and EPA, the base is Bullet's own: Bullet 2's btGjkPairDetector,
btVoronoiSimplexSolver and btGjkEpa2, by Erwin Coumans and Nathanael Presson (zlib), in gjk_epa_bullet.h.
  - It is one GJK, with EPA as a stage of its own, made __host__ __device__ for the GPU.
  - Its float tolerances are relative to the shapes' size.
  - Two ideas come from Box3D's GJK: it runs in A's frame, and the search direction comes from the simplex's geometry.

Ports of the Jolt and MuJoCo Warp GJK/EPA are learnings that improved and sped up the base. Each stays close to its
original, so that it can be checked against it:

	gjk_epa_bullet.h	the base: Bullet's GJK and EPA (Erwin Coumans, Nathanael Presson, zlib)
	gjk_within.h		Bullet's GJK as a "within distance d?" query for the mesh queries. It stops at the first support
						plane past d, and can climb a hull's vertex graph instead of scanning every point.
	gjk_jolt.h			Jolt's GJKClosestPoint::GetClosestPoints (Jorrit Rouwe, MIT)
	epa_jolt.h, convex_support.h, convex_contact_jolt.h
						Jolt's EPA, its support-function shapes with a convex radius (tapered capsules,
						cylinders) and its convex-vs-convex contact manifold (MIT). They give the support
						shapes their contacts (kernels/support_contacts_cuda.cu).
	gjk_mujoco.h		MuJoCo Warp's gjk, with its signed-volume sub-distance (The Newton Developers, Apache-2.0)
	gjk_distance.h		one entry for all of them, by method (b4_ShapeDistance), and a certified lower bound

Box3D's other ideas live beside this code, in the SAT path for hulls:
  - Gauss-map edge pruning (kernels/sat_gauss_map.h).
  - The SAT axis cache (kernels/sat_cache.h).
  - The reference-face rule of the hull clipping.

Everything here is __host__ __device__, so each port is checked on the CPU against its original (test/gjk) and runs
unchanged in CUDA kernels. Those are kernels/convex_distance_cuda.cu, convex_distance_mujoco_cuda.cu,
mesh_query_cuda.cu and support_contacts_cuda.cu, all compiled without fused multiply-adds.

Without the CUDA headers (a C++ compiler that cannot find cuda_runtime.h) it is plain C++, for the CPU alone: float4
and make_float4 are defined here, and the functions are inline. Float precision throughout, as the originals.
*/
#ifndef B4_GJK_COMMON_H
#define B4_GJK_COMMON_H

#include <float.h>
#include <math.h>

#if defined(__CUDACC__) || __has_include(<cuda_runtime.h>)
#include <cuda_runtime.h>
#define B4_GJK_HD __host__ __device__ __forceinline__
#else
//	(no CUDA: the CPU alone, with CUDA's float4 and make_float4)
struct float4
{
	float x, y, z, w;
};
inline float4 make_float4(float x, float y, float z, float w) { return float4{x, y, z, w}; }
#define B4_GJK_HD inline
#endif

namespace b4_gjk
{
struct Vec3
{
	float x, y, z;
};

B4_GJK_HD Vec3 makeVec3(float x, float y, float z)
{
	Vec3 v;
	v.x = x;
	v.y = y;
	v.z = z;
	return v;
}
B4_GJK_HD Vec3 zero3() { return makeVec3(0.f, 0.f, 0.f); }
B4_GJK_HD Vec3 operator+(Vec3 a, Vec3 b) { return makeVec3(a.x + b.x, a.y + b.y, a.z + b.z); }
B4_GJK_HD Vec3 operator-(Vec3 a, Vec3 b) { return makeVec3(a.x - b.x, a.y - b.y, a.z - b.z); }
B4_GJK_HD Vec3 operator-(Vec3 a) { return makeVec3(-a.x, -a.y, -a.z); }
B4_GJK_HD Vec3 operator*(float s, Vec3 a) { return makeVec3(s * a.x, s * a.y, s * a.z); }
B4_GJK_HD Vec3 operator*(Vec3 a, float s) { return makeVec3(s * a.x, s * a.y, s * a.z); }
B4_GJK_HD Vec3 operator/(Vec3 a, float s) { return makeVec3(a.x / s, a.y / s, a.z / s); }
B4_GJK_HD Vec3& operator+=(Vec3& a, Vec3 b)
{
	a = a + b;
	return a;
}
B4_GJK_HD Vec3& operator-=(Vec3& a, Vec3 b)
{
	a = a - b;
	return a;
}
B4_GJK_HD Vec3& operator*=(Vec3& a, float s)
{
	a = a * s;
	return a;
}
B4_GJK_HD float dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
B4_GJK_HD Vec3 cross(Vec3 a, Vec3 b) { return makeVec3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); }
B4_GJK_HD float lengthSq(Vec3 a) { return dot(a, a); }
B4_GJK_HD float length(Vec3 a) { return sqrtf(dot(a, a)); }

//	A rotation as MMP stores it: (x, y, z, w), w the scalar part.
struct Quat
{
	float x, y, z, w;
};

B4_GJK_HD Quat makeQuat(float x, float y, float z, float w)
{
	Quat q;
	q.x = x;
	q.y = y;
	q.z = z;
	q.w = w;
	return q;
}
B4_GJK_HD Quat identityQuat() { return makeQuat(0.f, 0.f, 0.f, 1.f); }
B4_GJK_HD Quat conjugate(Quat q) { return makeQuat(-q.x, -q.y, -q.z, q.w); }
B4_GJK_HD Quat operator*(Quat a, Quat b)
{
	return makeQuat(a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y, a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
					a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w, a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z);
}
//	q v q^-1, for a unit q.
B4_GJK_HD Vec3 rotate(Quat q, Vec3 v)
{
	Vec3 u = makeVec3(q.x, q.y, q.z);
	Vec3 t = 2.f * cross(u, v);
	return v + q.w * t + cross(u, t);
}
B4_GJK_HD Vec3 invRotate(Quat q, Vec3 v) { return rotate(conjugate(q), v); }

//	A rotation matrix by its columns.
struct Mat3
{
	Vec3 cx, cy, cz;
};

B4_GJK_HD Mat3 matrixFromQuat(Quat q)
{
	float xx = q.x * q.x, yy = q.y * q.y, zz = q.z * q.z;
	float xy = q.x * q.y, xz = q.x * q.z, yz = q.y * q.z;
	float wx = q.w * q.x, wy = q.w * q.y, wz = q.w * q.z;
	Mat3 m;
	m.cx = makeVec3(1.f - 2.f * (yy + zz), 2.f * (xy + wz), 2.f * (xz - wy));
	m.cy = makeVec3(2.f * (xy - wz), 1.f - 2.f * (xx + zz), 2.f * (yz + wx));
	m.cz = makeVec3(2.f * (xz + wy), 2.f * (yz - wx), 1.f - 2.f * (xx + yy));
	return m;
}
B4_GJK_HD Vec3 mul(const Mat3& m, Vec3 v) { return v.x * m.cx + v.y * m.cy + v.z * m.cz; }
B4_GJK_HD Vec3 mulTranspose(const Mat3& m, Vec3 v) { return makeVec3(dot(m.cx, v), dot(m.cy, v), dot(m.cz, v)); }

//	A convex point cloud: its points in its own frame (MMP's hull vertex arrays as they are, float4 with w unused),
//	placed in the world by position and orientation. Points inside the hull are allowed (they are never support
//	points), so any point set describes its convex hull. At least one point.
struct Convex
{
	const float4* points;
	int count;
	Vec3 position;
	Quat orientation;
};

B4_GJK_HD Vec3 localPoint(const Convex& c, int i) { return makeVec3(c.points[i].x, c.points[i].y, c.points[i].z); }

//	The index of the point furthest along a direction in the convex's own frame (the first on ties).
B4_GJK_HD int supportIndex(const Convex& c, Vec3 localDirection)
{
	int best = 0;
	float bestDot = dot(localPoint(c, 0), localDirection);
	for (int i = 1; i < c.count; i++)
	{
		float d = dot(localPoint(c, i), localDirection);
		if (d > bestDot)
		{
			bestDot = d;
			best = i;
		}
	}
	return best;
}

enum Status
{
	SEPARATED = 0,		//	apart; distance and witness points converged
	OVERLAP = 1,		//	touching or overlapping (within the method's tolerance): distance 0
	MAX_ITERATIONS = 2,	//	stopped at the iteration limit: the last estimate
	NOT_IMPLEMENTED = 3,
	EPA_FAILED = 4,		//	EPA's polytope could not grow (gjk_epa_bullet.h): the last estimate of the penetration
};

//	A query's answer, in the world frame.
struct Result
{
	float distance;	 //	between the witness points; 0 when the hulls overlap (EPA: minus the penetration depth)
	Vec3 pointA;	 //	closest point on A
	Vec3 pointB;	 //	closest point on B
	Vec3 normal;	 //	unit, from A towards B; zero when they overlap
	int iterations;	 //	GJK iterations, as the method counts them (about its support point evaluations)
	int status;		 //	Status
};

B4_GJK_HD Result emptyResult(int status)
{
	Result r;
	r.distance = 0.f;
	r.pointA = r.pointB = r.normal = zero3();
	r.iterations = 0;
	r.status = status;
	return r;
}

enum Method
{
	JOLT = 0,
	MUJOCO = 1,
	BULLET = 2,  //	Bullet's own GJK and EPA, the base (gjk_epa_bullet.h)
	NUM_METHODS = 3,
};

}  // namespace b4_gjk

#endif  //B4_GJK_COMMON_H
