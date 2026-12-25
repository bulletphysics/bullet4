// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
See b4_PgsManifoldKernelsCUDA.h.
*/
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>  //	(first: CCCL before the MMP headers' macros)

#include "pgs_manifold_kernels_cuda.h"
#include "bullet4/parallel/kernels/grid_stride_cuda.h"

#include <cfloat>
#include <cstdlib>
#ifdef B4_CPU
#include <algorithm>
#include "bullet4/cpu/cpu_launch_clamp.h"
#else
#include <cooperative_groups.h>
#endif

#include "bullet4/shared/collidable.h"
#include "bullet4/shared/contact4_data.h"
#include "bullet4/shared/rigid_body_data.h"
#include "bullet4/shared/launch.h"

namespace b4_cuda
{
namespace pgsmanifold
{
namespace
{
const int kBodyBlock = 64;
const int kSolveWidth = 32;  // lanes per cell, as the PGS contact solve kernels
constexpr float kMinFrictionWeight = 1e-10f;  // B4_MIN_FRICTION_WEIGHT
const int kReducedChildFlag = 0x40000000;  // a reduced manifold's child indices (reduceManifolds)

// --- small vector and quaternion helpers ---------------------------------------

__device__ __forceinline__ float3 v3(const b4_cuFloat4& a) { return make_float3(a.x, a.y, a.z); }
__device__ __forceinline__ b4_cuFloat4 f4(float3 a, float w) { return b4_cuMakeFloat4(a.x, a.y, a.z, w); }
__device__ __forceinline__ float3 operator+(float3 a, float3 b) { return make_float3(a.x + b.x, a.y + b.y, a.z + b.z); }
__device__ __forceinline__ float3 operator-(float3 a, float3 b) { return make_float3(a.x - b.x, a.y - b.y, a.z - b.z); }
__device__ __forceinline__ float3 operator-(float3 a) { return make_float3(-a.x, -a.y, -a.z); }
__device__ __forceinline__ float3 operator*(float s, float3 a) { return make_float3(s * a.x, s * a.y, s * a.z); }
__device__ __forceinline__ float dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ __forceinline__ float3 cross(float3 a, float3 b)
{
	return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
__device__ __forceinline__ float3 normalize3(float3 a)
{
	float len = sqrtf(dot(a, a));
	return len < FLT_EPSILON ? make_float3(0.f, 0.f, 0.f) : (1.f / len) * a;
}

struct Quat
{
	float3 v;
	float s;
};
__device__ __forceinline__ Quat quat(const b4_cuFloat4& q) { return Quat{make_float3(q.x, q.y, q.z), q.w}; }
__device__ __forceinline__ b4_cuFloat4 f4(Quat q) { return b4_cuMakeFloat4(q.v.x, q.v.y, q.v.z, q.s); }

// Rotates v by q: v + 2 * cross(q.v, cross(q.v, v) + q.s * v)
__device__ __forceinline__ float3 rotate(Quat q, float3 v)
{
	float3 t1 = cross(q.v, v);
	float3 t2 = t1 + q.s * v;
	float3 t3 = cross(q.v, t2);
	return v + 2.f * t3;
}
// Rotates v by the inverse of q.
__device__ __forceinline__ float3 invRotate(Quat q, float3 v)
{
	float3 t1 = cross(q.v, v);
	float3 t2 = t1 - q.s * v;
	float3 t3 = cross(q.v, t2);
	return v + 2.f * t3;
}
// Quaternion product.
__device__ __forceinline__ Quat mulQuat(Quat q1, Quat q2)
{
	float3 t1 = cross(q1.v, q2.v);
	float3 t2 = t1 + q1.s * q2.v;
	float3 t3 = t2 + q2.s * q1.v;
	return Quat{t3, q1.s * q2.s - dot(q1.v, q2.v)};
}
// Normalizes a quaternion.
__device__ __forceinline__ Quat normalizeQuat(Quat q)
{
	float lengthSq = dot(q.v, q.v) + q.s * q.s;
	if (lengthSq > 1000.f * FLT_MIN)
	{
		float s = 1.f / sqrtf(lengthSq);
		return Quat{s * q.v, s * q.s};
	}
	return Quat{make_float3(0.f, 0.f, 0.f), 1.f};
}
// First-order rotation update (Giesen).
__device__ __forceinline__ Quat integrateRotation(Quat q1, float3 deltaRotation)
{
	Quat qd = mulQuat(Quat{0.5f * deltaRotation, 0.f}, q1);
	return normalizeQuat(Quat{q1.v + qd.v, qd.s + q1.s});
}

// A unit vector perpendicular to a unit vector.
__device__ __forceinline__ float3 perp(float3 a)
{
	float3 p;
	if (a.x < -0.5f || 0.5f < a.x)
		p = make_float3(a.y, -a.x, 0.f);
	else
		p = make_float3(0.f, a.z, -a.y);
	return normalize3(p);
}

// Row-major 3x3 as three float3 rows.
struct Mat3
{
	float3 r0, r1, r2;
};
__device__ __forceinline__ float3 mul(const Mat3& m, float3 v) { return make_float3(dot(m.r0, v), dot(m.r1, v), dot(m.r2, v)); }
__device__ __forceinline__ Mat3 loadMat(const b4_cuFloat4* rows) { return Mat3{v3(rows[0]), v3(rows[1]), v3(rows[2])}; }
__device__ __forceinline__ Mat3 addMat(const Mat3& a, const Mat3& b) { return Mat3{a.r0 + b.r0, a.r1 + b.r1, a.r2 + b.r2}; }

// The rotation matrix of a quaternion, as rows.
__device__ Mat3 matrixFromQuat(Quat q)
{
	float x = q.v.x, y = q.v.y, z = q.v.z, w = q.s;
	float x2 = x + x, y2 = y + y, z2 = z + z;
	float xx = x * x2, xy = x * y2, xz = x * z2;
	float yy = y * y2, yz = y * z2, zz = z * z2;
	float wx = w * x2, wy = w * y2, wz = w * z2;
	return Mat3{make_float3(1.f - (yy + zz), xy - wz, xz + wy), make_float3(xy + wz, 1.f - (xx + zz), yz - wx),
				make_float3(xz - wy, yz + wx, 1.f - (xx + yy))};
}

__device__ Mat3 transpose(const Mat3& m)
{
	return Mat3{make_float3(m.r0.x, m.r1.x, m.r2.x), make_float3(m.r0.y, m.r1.y, m.r2.y),
				make_float3(m.r0.z, m.r1.z, m.r2.z)};
}

__device__ Mat3 mulMat(const Mat3& a, const Mat3& b)
{
	Mat3 bt = transpose(b);
	return Mat3{make_float3(dot(a.r0, bt.r0), dot(a.r0, bt.r1), dot(a.r0, bt.r2)),
				make_float3(dot(a.r1, bt.r0), dot(a.r1, bt.r1), dot(a.r1, bt.r2)),
				make_float3(dot(a.r2, bt.r0), dot(a.r2, bt.r1), dot(a.r2, bt.r2))};
}

__device__ Mat3 invertMat(const Mat3& m)
{
	// rows of the inverse are the cross products of the columns, over the determinant
	Mat3 t = transpose(m);  // t.r* are the columns of m
	float3 c0 = cross(t.r1, t.r2), c1 = cross(t.r2, t.r0), c2 = cross(t.r0, t.r1);
	float det = dot(t.r0, c0);
	if (fabsf(det) <= 1000.f * FLT_MIN)
		return Mat3{make_float3(0, 0, 0), make_float3(0, 0, 0), make_float3(0, 0, 0)};
	float inv = 1.f / det;
	return Mat3{inv * c0, inv * c1, inv * c2};
}

// Solves a 3x3 system given by its columns.
__device__ float3 solve3(float3 cx, float3 cy, float3 cz, float3 b)
{
	float det = dot(cx, cross(cy, cz));
	if (fabsf(det) > 1000.f * FLT_MIN)
		det = 1.f / det;
	return make_float3(det * dot(b, cross(cy, cz)), det * dot(cx, cross(b, cz)), det * dot(cx, cross(cy, b)));
}

// --- bodies --------------------------------------------------------------------

//	The bodies a pass over bodies takes: every one, a thread each, or those of a list,
//	list[0 .. *gCount), the grid striding over them (see prepareBodies in the header).
__device__ __forceinline__ int bodyCount(int n, const int* list, const int* gCount)
{
	return list ? min(n, *gCount) : n;
}

__device__ void prepareBody(int i, b4_cuRigidBodyData* bodies, b4_cuInertiaData* inertias, BodyState* states,
							BodyMass* masses, const b4_cuFloat4* localAabbs,
							const b4_BodyProperties* bodyProps = nullptr)
{
	const b4_cuRigidBodyData& body = bodies[i];
	const unsigned int flags = bodyProps ? bodyProps[i].m_flags : 0u;
	const bool disabled = (flags & (B4_BODY_FLAG_DISABLED | B4_BODY_FLAG_DELETED | B4_BODY_FLAG_SLEEPING)) != 0u;
	const bool kinematic = (flags & B4_BODY_FLAG_KINEMATIC) != 0u;
	float invMass = disabled ? 0.f : body.m_invMass;
	Mat3 invLocal = disabled ? Mat3{make_float3(0, 0, 0), make_float3(0, 0, 0), make_float3(0, 0, 0)}
							 : loadMat(inertias[i].m_initInvInertia.m_row);

	//	The world inverse inertia from the step-start orientation, as finalizing a
	//	step computes it for the next one. The CUDA pipeline never updates
	//	m_invInertiaWorld after registration, so it is refreshed here too.
	Mat3 R = matrixFromQuat(quat(body.m_quat));
	Mat3 invWorld = mulMat(mulMat(R, invLocal), transpose(R));
	Mat3 local = invMass > 0.f ? invertMat(invLocal) : Mat3{make_float3(0, 0, 0), make_float3(0, 0, 0), make_float3(0, 0, 0)};

	BodyMass m;
	m.invI[0] = f4(invWorld.r0, invMass);
	m.invI[1] = f4(invWorld.r1, 0.f);
	m.invI[2] = f4(invWorld.r2, 0.f);
	m.localI[0] = f4(local.r0, 0.f);
	m.localI[1] = f4(local.r1, 0.f);
	m.localI[2] = f4(local.r2, 0.f);
	//	Largest distance from the centre along each local axis, for the recycling
	//	test; from the shape's local AABB.
	m.maxExtent = b4_cuMakeFloat4(0.f, 0.f, 0.f, 0.f);
	if (localAabbs)
	{
		const b4_cuFloat4 lo = localAabbs[2 * body.m_collidableIdx];
		const b4_cuFloat4 hi = localAabbs[2 * body.m_collidableIdx + 1];
		m.maxExtent = b4_cuMakeFloat4(fmaxf(fabsf(lo.x), fabsf(hi.x)), fmaxf(fabsf(lo.y), fabsf(hi.y)),
									 fmaxf(fabsf(lo.z), fabsf(hi.z)), 0.f);
	}
	masses[i] = m;

	inertias[i].m_invInertiaWorld.m_row[0] = f4(invWorld.r0, 0.f);
	inertias[i].m_invInertiaWorld.m_row[1] = f4(invWorld.r1, 0.f);
	inertias[i].m_invInertiaWorld.m_row[2] = f4(invWorld.r2, 0.f);

	BodyState s;
	bool keepVel = !disabled && (invMass > 0.f || kinematic);
	s.v = keepVel ? body.m_linVel : b4_cuMakeFloat4(0.f, 0.f, 0.f, 0.f);
	s.w = keepVel ? body.m_angVel : b4_cuMakeFloat4(0.f, 0.f, 0.f, 0.f);
	s.v.w = 0.f;
	s.w.w = 0.f;
	s.dp = b4_cuMakeFloat4(0.f, 0.f, 0.f, 0.f);
	s.dq = b4_cuMakeFloat4(0.f, 0.f, 0.f, 1.f);
	states[i] = s;
}

__global__ void prepareBodiesKernel(int n, b4_cuRigidBodyData* bodies, b4_cuInertiaData* inertias, BodyState* states,
									BodyMass* masses, const b4_cuFloat4* localAabbs, const int* list, const int* gCount,
									const b4_BodyProperties* bodyProps)
{
	const int count = bodyCount(n, list, gCount);
	for (int t = B4_GRID_STRIDE_FIRST; t < count; t += B4_GRID_STRIDE_STEP)
		prepareBody(list ? list[t] : t, bodies, inertias, states, masses, localAabbs, bodyProps);
}

// Gravity, Pade damping and the implicit gyroscopic solve.
__device__ void integrateVelocity(int i, const b4_cuRigidBodyData* bodies, const BodyMass* masses, BodyState* states,
								  const Params& p)
{
	float invMass = masses[i].invI[0].w;
	if (invMass == 0.f)
		return;
	if (p.splitPush)
	{
		//	(the push velocities of the sub-step, from zero)
		p.pushVelocities[2 * i] = b4_cuMakeFloat4(0.f, 0.f, 0.f, 0.f);
		p.pushVelocities[2 * i + 1] = b4_cuMakeFloat4(0.f, 0.f, 0.f, 0.f);
	}

	BodyState s = states[i];
	float h = p.h;
	float3 v = v3(s.v);
	float3 w = v3(s.w);

	float linDamp = p.linearDamping;
	float angDamp = p.angularDamping;
	float gravFactor = 1.f;
	unsigned int dofs = B4_DOF_ALL;
	if (p.bodyProps)
	{
		const b4_BodyProperties& bp = p.bodyProps[i];
		gravFactor = bp.m_gravityFactor;
		if (bp.m_linearDamping >= 0.f)
			linDamp = bp.m_linearDamping;
		if (bp.m_angularDamping >= 0.f)
			angDamp = bp.m_angularDamping;
		dofs = bp.m_allowedDofs;
	}
	float linearDamping = 1.f / (1.f + h * linDamp);
	float angularDamping = 1.f / (1.f + h * angDamp);
	v = (h * gravFactor) * v3(p.gravity) + linearDamping * v;
	w = angularDamping * w;

	if (p.enableGyroscopic)
	{
		Quat q = mulQuat(quat(s.dq), quat(bodies[i].m_quat));
		const BodyMass& m = masses[i];
		float i00 = m.localI[0].x, i01 = m.localI[0].y, i02 = m.localI[0].z;
		float i11 = m.localI[1].y, i12 = m.localI[1].z, i22 = m.localI[2].z;

		float3 omega1 = invRotate(q, w);
		float3 omega2 = omega1;

		// One Newton iteration (B4_GYROSCOPIC_ITERATIONS) on
		// I * (w2 - w1) + h * cross(w2, I * w2) = 0, in local coordinates.
		float w1 = omega2.x, w2 = omega2.y, w3 = omega2.z;
		float Iw1 = i00 * w1 + i01 * w2 + i02 * w3;
		float Iw2 = i01 * w1 + i11 * w2 + i12 * w3;
		float Iw3 = i02 * w1 + i12 * w2 + i22 * w3;
		float3 dw = omega2 - omega1;
		float3 b = make_float3(i00 * dw.x + i01 * dw.y + i02 * dw.z + h * (w2 * Iw3 - w3 * Iw2),
							   i01 * dw.x + i11 * dw.y + i12 * dw.z + h * (w3 * Iw1 - w1 * Iw3),
							   i02 * dw.x + i12 * dw.y + i22 * dw.z + h * (w1 * Iw2 - w2 * Iw1));
		float3 cx = make_float3(i00 + h * (w2 * i02 - w3 * i01), i01 + h * (w3 * i00 - w1 * i02 - Iw3),
								i02 + h * (w1 * i01 - w2 * i00 + Iw2));
		float3 cy = make_float3(i01 + h * (w2 * i12 - w3 * i11 + Iw3), i11 + h * (w3 * i01 - w1 * i12),
								i12 + h * (w1 * i11 - w2 * i01 - Iw1));
		float3 cz = make_float3(i02 + h * (w2 * i22 - w3 * i12 - Iw2), i12 + h * (w3 * i02 - w1 * i22 + Iw1),
								i22 + h * (w1 * i12 - w2 * i02));
		omega2 = omega2 - solve3(cx, cy, cz, b);
		w = rotate(q, omega2);
	}

	if (dofs != B4_DOF_ALL)
	{
		if (!(dofs & B4_DOF_TRANSLATION_X)) v.x = 0.f;
		if (!(dofs & B4_DOF_TRANSLATION_Y)) v.y = 0.f;
		if (!(dofs & B4_DOF_TRANSLATION_Z)) v.z = 0.f;
		if (!(dofs & B4_DOF_ROTATION_X)) w.x = 0.f;
		if (!(dofs & B4_DOF_ROTATION_Y)) w.y = 0.f;
		if (!(dofs & B4_DOF_ROTATION_Z)) w.z = 0.f;
	}

	states[i].v = f4(v, 0.f);
	states[i].w = f4(w, 0.f);
}

__global__ void integrateVelocitiesKernel(int n, const b4_cuRigidBodyData* bodies, const BodyMass* masses,
										  BodyState* states, Params p, const int* list, const int* gCount)
{
	const int count = bodyCount(n, list, gCount);
	for (int t = B4_GRID_STRIDE_FIRST; t < count; t += B4_GRID_STRIDE_STEP)
		integrateVelocity(list ? list[t] : t, bodies, masses, states, p);
}


// Speed caps, then accumulate the deltas.
__device__ void integratePosition(int i, const BodyMass* masses, BodyState* states, const Params& p)
{
	const unsigned int flags = p.bodyProps ? p.bodyProps[i].m_flags : 0u;
	const bool disabled = (flags & (B4_BODY_FLAG_DISABLED | B4_BODY_FLAG_DELETED | B4_BODY_FLAG_SLEEPING)) != 0u;
	const bool kinematic = (flags & B4_BODY_FLAG_KINEMATIC) != 0u;
	if (disabled || (masses[i].invI[0].w == 0.f && !kinematic))
		return;

	BodyState s = states[i];
	float3 v = v3(s.v);
	float3 w = v3(s.w);

	if (!kinematic)
	{
		if (p.bodyProps && p.bodyProps[i].m_allowedDofs != B4_DOF_ALL)
		{
			const unsigned int dofs = p.bodyProps[i].m_allowedDofs;
			if (!(dofs & B4_DOF_TRANSLATION_X)) v.x = 0.f;
			if (!(dofs & B4_DOF_TRANSLATION_Y)) v.y = 0.f;
			if (!(dofs & B4_DOF_TRANSLATION_Z)) v.z = 0.f;
			if (!(dofs & B4_DOF_ROTATION_X)) w.x = 0.f;
			if (!(dofs & B4_DOF_ROTATION_Y)) w.y = 0.f;
			if (!(dofs & B4_DOF_ROTATION_Z)) w.z = 0.f;
		}
		float vv = dot(v, v);
		if (vv > p.maxLinearSpeed * p.maxLinearSpeed)
			v = (p.maxLinearSpeed / sqrtf(vv)) * v;
		float ww = dot(w, w);
		if (ww > p.maxAngularSpeed * p.maxAngularSpeed)
			w = (p.maxAngularSpeed / sqrtf(ww)) * w;
	}

	s.v = f4(v, 0.f);
	s.w = f4(w, 0.f);
	if (p.splitPush && !kinematic)
	{
		//	the push velocities move the body too, but are no part of its velocity
		v = v + v3(p.pushVelocities[2 * i]);
		w = w + v3(p.pushVelocities[2 * i + 1]);
	}
	s.dp = f4(v3(s.dp) + p.h * v, 0.f);
	s.dq = f4(integrateRotation(quat(s.dq), p.h * w));
	states[i] = s;
}

__global__ void integratePositionsKernel(int n, const BodyMass* masses, BodyState* states, Params p, const int* list,
										 const int* gCount)
{
	const int count = bodyCount(n, list, gCount);
	for (int t = B4_GRID_STRIDE_FIRST; t < count; t += B4_GRID_STRIDE_STEP)
		integratePosition(list ? list[t] : t, masses, states, p);
}

// The transform part of finishing a step.
__device__ void finalizeBody(int i, b4_cuRigidBodyData* bodies, const BodyState* states,
							 const b4_BodyProperties* bodyProps = nullptr)
{
	const unsigned int flags = bodyProps ? bodyProps[i].m_flags : 0u;
	const bool disabled = (flags & (B4_BODY_FLAG_DISABLED | B4_BODY_FLAG_DELETED | B4_BODY_FLAG_SLEEPING)) != 0u;
	const bool kinematic = (flags & B4_BODY_FLAG_KINEMATIC) != 0u;
	if (disabled || (bodies[i].m_invMass == 0.f && !kinematic))
		return;
	const BodyState& s = states[i];
	b4_cuRigidBodyData& body = bodies[i];
	body.m_pos = f4(v3(body.m_pos) + v3(s.dp), body.m_pos.w);
	body.m_quat = f4(normalizeQuat(mulQuat(quat(s.dq), quat(body.m_quat))));
	body.m_linVel = s.v;
	body.m_angVel = s.w;
}

__global__ void finalizeBodiesKernel(int n, b4_cuRigidBodyData* bodies, const BodyState* states, const int* list,
									 const int* gCount, const b4_BodyProperties* bodyProps)
{
	const int count = bodyCount(n, list, gCount);
	for (int t = B4_GRID_STRIDE_FIRST; t < count; t += B4_GRID_STRIDE_STEP)
		finalizeBody(list ? list[t] : t, bodies, states, bodyProps);
}

__device__ __forceinline__ void exportJointBody(int i, const b4_cuRigidBodyData* bodies, const BodyState* states,
												b4_cuRigidBodyData* jointBodies, bool beginSubstep)
{
	const BodyState& s = states[i];
	if (beginSubstep)
	{
		jointBodies[i] = bodies[i];
		jointBodies[i].m_pos = f4(v3(bodies[i].m_pos) + v3(s.dp), bodies[i].m_pos.w);
		jointBodies[i].m_quat = f4(normalizeQuat(mulQuat(quat(s.dq), quat(bodies[i].m_quat))));
	}
	jointBodies[i].m_linVel = s.v;
	jointBodies[i].m_angVel = s.w;
}

__device__ __forceinline__ void importJointVelocity(int i, const b4_cuRigidBodyData* jointBodies, BodyState* states)
{
	states[i].v = jointBodies[i].m_linVel;
	states[i].w = jointBodies[i].m_angVel;
}

__global__ void exportJointBodiesKernel(int n, const b4_cuRigidBodyData* bodies, const BodyState* states,
									  b4_cuRigidBodyData* jointBodies, bool beginSubstep, int bodyA, int bodyB)
{
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n) return;
	if (bodyA >= 0) i = i == 0 ? bodyA : bodyB;
	exportJointBody(i, bodies, states, jointBodies, beginSubstep);
}

__global__ void importJointVelocitiesKernel(int n, const b4_cuRigidBodyData* jointBodies, BodyState* states, int bodyA, int bodyB)
{
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n) return;
	if (bodyA >= 0) i = i == 0 ? bodyA : bodyB;
	importJointVelocity(i, jointBodies, states);
}

// --- contacts ------------------------------------------------------------------

__device__ __forceinline__ float component(const b4_cuFloat4& v, int k)
{
	return k == 0 ? v.x : k == 1 ? v.y : k == 2 ? v.z : v.w;
}

//	The lookup key of a contact's body pair. With sortedSlots it is the raw
//	signed body fields - the key the determinism sort orders contacts by - so a
//	table written in that order is sorted already; otherwise abs() as before.
__device__ __forceinline__ unsigned long long pairKey(const b4_cuContact4Data& c, int sortedSlots)
{
	unsigned a = (unsigned)(sortedSlots ? c.m_bodyAPtrAndSignBit : abs(c.m_bodyAPtrAndSignBit));
	unsigned b = (unsigned)(sortedSlots ? c.m_bodyBPtrAndSignBit : abs(c.m_bodyBPtrAndSignBit));
	return ((unsigned long long)a << 32) | b;
}

///	`order` maps a sorted position to a WarmContact; null means the identity
///	(the table is in key order already).
__device__ int findWarmContact(unsigned long long key, int childA, int childB, const WarmContact* warm,
							   const unsigned long long* keys, const int* order, int numPrev)
{
	int lo = 0, hi = numPrev;
	while (lo < hi)
	{
		int mid = (lo + hi) >> 1;
		if (keys[mid] < key)
			lo = mid + 1;
		else
			hi = mid;
	}
	for (int j = lo; j < numPrev && keys[j] == key; ++j)
	{
		const int index = order ? order[j] : j;
		const WarmContact& w = warm[index];
		if (w.childA == childA && w.childB == childB)
			return index;
	}
	return -1;
}

// Component-wise cross of absolute values, used by the recycling arc test.
__device__ __forceinline__ float3 modifiedCross(float3 a, float3 b)
{
	return make_float3(a.y * b.z + a.z * b.y, a.z * b.x + a.x * b.z, a.x * b.y + a.y * b.x);
}
__device__ __forceinline__ Quat conjugate(Quat q) { return Quat{-q.v, q.s}; }
__device__ __forceinline__ float dotQuat(Quat a, Quat b) { return dot(a.v, b.v) + a.s * b.s; }

//	Bullet's persistent manifold (btPersistentManifold): the last step's points, kept
//	on each body in its frame, follow the bodies, and are dropped once they have
//	separated, or slid apart, by more than the speculative distance; this step's
//	points are merged in - one near an old point takes its place and its impulse -
//	and at most four kept: the deepest, and those spanning the largest area. A
//	manifold has one normal, this step's: with a different one (a new feature), the
//	old points go.
__device__ void persistentManifold(const b4_cuContact4Data& c, float3 posA, Quat qA, float3 posB, Quat qB,
								   const WarmContact* w, const WarmImpulse* wi, const Params& p, float3& normal,
								   int& pointCount, float3 rAs[4], float3 rBs[4], float sep[4],
								   float normalImpulse[4], WarmContact& next)
{
	const float tol = p.speculativeDistance;
	normal = -v3(c.m_worldNormalOnB);  // A to B
	const int fresh = min(max((int)c.m_worldNormalOnB.w, 0), 4);
	float3 onA[8], onB[8];
	float impulse[8];
	int n = 0;
	//	(a manifold without points is one a contact filter disabled: no old ones either)
	if (w && fresh > 0 && dot(v3(w->normal), normal) > 0.95f)
	{
		const int old = min(max((int)w->normal.w, 0), 4);
		for (int k = 0; k < old; ++k)
		{
			const float3 a = posA + rotate(qA, v3(w->anchorA[k]));
			const float3 b = posB + rotate(qB, v3(w->anchorB[k]));
			const float d = dot(b - a, normal);
			const float3 slide = (b - a) - d * normal;
			if (d > tol || dot(slide, slide) > tol * tol)
				continue;
			onA[n] = a;
			onB[n] = b;
			impulse[n] = p.warmStartScale * component(wi->normal, k);
			++n;
		}
	}
	const int old = n;
	unsigned claimed = 0;
	for (int f = 0; f < fresh; ++f)
	{
		const float3 b = v3(c.m_worldPosB[f]);
		const float3 a = b - c.m_worldPosB[f].w * normal;  // (the separation is along the normal)
		int best = -1;
		float bestD2 = tol * tol;
		for (int j = 0; j < old; ++j)
		{
			const float3 d = onA[j] - a;
			const float d2 = dot(d, d);
			if (!(claimed & (1u << j)) && d2 < bestD2)
			{
				bestD2 = d2;
				best = j;
			}
		}
		if (best >= 0)
		{
			claimed |= 1u << best;
			onA[best] = a;
			onB[best] = b;
		}
		else
		{
			onA[n] = a;
			onB[n] = b;
			impulse[n] = 0.f;
			++n;
		}
	}

	//	At most four: the deepest, the farthest from it, the largest triangle, and the
	//	point adding the most area (in the contact plane).
	int keep[4] = {0, 1, 2, 3};
	if (n > 4)
	{
		float3 q[8];
		for (int i = 0; i < n; ++i)
			q[i] = onA[i] - dot(onA[i], normal) * normal;
		int i0 = 0;
		for (int i = 1; i < n; ++i)
			if (dot(onB[i] - onA[i], normal) < dot(onB[i0] - onA[i0], normal))
				i0 = i;
		int i1 = i0 == 0 ? 1 : 0;
		for (int i = 0; i < n; ++i)
			if (i != i0 && dot(q[i] - q[i0], q[i] - q[i0]) > dot(q[i1] - q[i0], q[i1] - q[i0]))
				i1 = i;
		const auto area = [&](int a, int b, int c_) {
			const float3 x = cross(q[b] - q[a], q[c_] - q[a]);
			return dot(x, x);
		};
		int i2 = -1;
		for (int i = 0; i < n; ++i)
			if (i != i0 && i != i1 && (i2 < 0 || area(i0, i1, i) > area(i0, i1, i2)))
				i2 = i;
		int i3 = -1;
		float best = -1.f;
		for (int i = 0; i < n; ++i)
		{
			if (i == i0 || i == i1 || i == i2)
				continue;
			const float added = sqrtf(area(i0, i1, i)) + sqrtf(area(i1, i2, i)) + sqrtf(area(i2, i0, i));
			if (added > best)
			{
				best = added;
				i3 = i;
			}
		}
		keep[0] = i0;
		keep[1] = i1;
		keep[2] = i2;
		keep[3] = i3;
		n = 4;
	}

	pointCount = n;
	for (int k = 0; k < 4; ++k)
	{
		rAs[k] = make_float3(0.f, 0.f, 0.f);
		rBs[k] = rAs[k];
		next.anchorA[k] = b4_cuMakeFloat4(0.f, 0.f, 0.f, 0.f);
		next.anchorB[k] = next.anchorA[k];
		if (k >= n)
			continue;
		const int i = keep[k];
		const float3 middle = 0.5f * (onA[i] + onB[i]);
		sep[k] = dot(onB[i] - onA[i], normal);
		rAs[k] = middle - posA;
		rBs[k] = middle - posB;
		normalImpulse[k] = impulse[i];
		next.anchorA[k] = f4(invRotate(qA, onA[i] - posA), 0.f);
		next.anchorB[k] = f4(invRotate(qB, onB[i] - posB), 0.f);
	}
	next.normal = f4(normal, (float)n);
	next.cachedQA = f4(qA);
	next.cachedQB = f4(qB);
	next.relativePosition = f4(invRotate(qA, posB - posA), 0.f);
	next.relativeRotation = f4(mulQuat(conjugate(qA), qB));
}

// Builds the constraint of one manifold, preceded by contact recycling: while a
// pair has barely moved since its manifold was built, that manifold - normal and
// anchors frozen in the world - is reused with only its separations updated,
// instead of this step's fresh one.
//	The recycling test (see prepareManifold): whether the pair (a, b) has moved and turned little enough since its cached
//	manifold w was built. (On the CPU backend one function, which its narrowphase calls too: cpu::recycledContact.)
#ifdef B4_CPU
B4_CPU_NOINLINE
#endif
__device__ bool recycles(const WarmContact& w, float3 posA, Quat qA, float3 posB, Quat qB, float mA, float mB,
						 const BodyMass* masses, int a, int b, const Params& p)
{
	const bool multi = (int)w.normal.w > 1;
	float angleA = dotQuat(qA, quat(w.cachedQA));
	float angleB = dotQuat(qB, quat(w.cachedQB));
	float angularDistance = fminf(angleA * angleA, angleB * angleB);
	float3 relP = invRotate(qA, posB - posA);
	float3 dRel = relP - v3(w.relativePosition);
	float distSquared = dot(dRel, dRel);
	float tol = multi ? p.recycleDistanceMulti : p.recycleDistance;
	if (angularDistance > (multi ? p.recycleAngularDistanceMulti : p.recycleAngularDistance) && distSquared < tol * tol)
	{
		float slack = tol - sqrtf(distSquared);
		Quat relQ = mulQuat(conjugate(qA), qB);
		Quat qr = mulQuat(conjugate(quat(w.relativeRotation)), relQ);
		float3 extentA = mA == 0.f ? make_float3(0.f, 0.f, 0.f) : v3(masses[a].maxExtent);
		float3 extentB = mB == 0.f ? make_float3(0.f, 0.f, 0.f) : v3(masses[b].maxExtent);
		float3 maxExtent = make_float3(fmaxf(extentA.x, extentB.x), fmaxf(extentA.y, extentB.y), fmaxf(extentA.z, extentB.z));
		float3 arc = modifiedCross(make_float3(fabsf(qr.v.x), fabsf(qr.v.y), fabsf(qr.v.z)), maxExtent);
		return 4.f * dot(arc, arc) < slack * slack;
	}
	return false;
}

//	Manifold i's constraint, cc, and its entry in the next step's manifold cache.
__device__ __forceinline__ void prepareManifold(int i, const b4_cuContact4Data* contacts, const b4_cuRigidBodyData* bodies,
												const BodyState* states, const BodyMass* masses,
												const WarmContact* prevWarm, const unsigned long long* prevKeys,
												const int* prevOrder, const WarmImpulse* prevImpulses, int numPrev,
												WarmContact* nextWarm, unsigned long long* nextKeys, int sortedSlots,
												const Params& p, ContactConstraint& cc)
{
	const b4_cuContact4Data& c = contacts[i];
	//	Where this manifold is cached for the next step: its position in the
	//	determinism-sorted order (stamped before batching), or just i.
	const int slot = sortedSlots ? c.m_unused1 : i;
	int a = abs(c.m_bodyAPtrAndSignBit);
	int b = abs(c.m_bodyBPtrAndSignBit);

	float mA = masses[a].invI[0].w;
	float mB = masses[b].invI[0].w;
	Mat3 iA = loadMat(masses[a].invI);
	Mat3 iB = loadMat(masses[b].invI);
	float3 posA = v3(bodies[a].m_pos);
	float3 posB = v3(bodies[b].m_pos);
	const Quat qA = quat(bodies[a].m_quat);
	const Quat qB = quat(bodies[b].m_quat);
	float3 vA = v3(states[a].v), wA = v3(states[a].w);
	float3 vB = v3(states[b].v), wB = v3(states[b].w);

	//	The same body pair's manifold from the previous step. (The CPU backend's narrowphase found it already where it
	//	recycles it: its index plus one in m_unused2, which is 0 otherwise - cpu/b4_CpuRecycle.h; unless a contact
	//	filter has since taken its points, which nothing recycles back.)
	int prev = -1;
	bool recycled = false;
#ifdef B4_CPU
	//	(not a reduced manifold's: its m_unused2 is its push weight, reduceManifolds)
	if (c.m_childIndexA < kReducedChildFlag && c.m_unused2 > 0 && c.m_unused2 <= numPrev && (int)c.m_worldNormalOnB.w > 0)
	{
		prev = c.m_unused2 - 1;
		recycled = true;
	}
	else
#endif
	if (numPrev > 0)
	{
		prev = findWarmContact(pairKey(c, sortedSlots), c.m_childIndexA, c.m_childIndexB, prevWarm, prevKeys, prevOrder,
							   numPrev);
	}

	//	Recycling test: small relative translation and rotation
	//	since the cached manifold was built, including the arc the bodies' extents
	//	sweep. The anchors stay as built while the bodies turn: one point (a sphere
	//	or a corner on a surface) still bears where it did, but the points of an edge
	//	or a face span the support, whose lever arms turning bodies make wrong - a box
	//	that landed on an edge rocked on it for good, a tall one on its end wobbled -
	//	so such manifolds are recycled within smaller tolerances.
	//	A manifold whose points were zeroed this step - a user contact filter's way
	//	of disabling it, see contact_filter.py - is never recycled back to life,
	//	nor is one of a body whose shape has recycling off (b4_Collidable.h).
	const bool recyclable =
		!p.collidableFlags ||
		!((p.collidableFlags[bodies[a].m_collidableIdx] | p.collidableFlags[bodies[b].m_collidableIdx]) &
		  (B4_COLLIDABLE_NO_CONTACT_RECYCLING | B4_COLLIDABLE_DAT));
	bool recycle = recycled;
	if (!recycle && prev >= 0 && p.recycleDistance > 0.f && (int)c.m_worldNormalOnB.w > 0 && !p.persistentContacts &&
		recyclable)
		recycle = recycles(prevWarm[prev], posA, qA, posB, qB, mA, mB, masses, a, b, p);

	//	The manifold this step solves: normal (A to B), anchors, separations.
	float3 normal;
	int pointCount;
	float3 rAs[4], rBs[4];
	float sep[4] = {0.f, 0.f, 0.f, 0.f};
	float normalImpulse[4] = {0.f, 0.f, 0.f, 0.f};
	WarmContact next;
	next.bodyA = a;
	next.bodyB = b;
	next.childA = c.m_childIndexA;
	next.childB = c.m_childIndexB;

	if (p.persistentContacts)
	{
		persistentManifold(c, posA, qA, posB, qB, prev >= 0 ? &prevWarm[prev] : nullptr,
						   prev >= 0 ? &prevImpulses[prev] : nullptr, p, normal, pointCount, rAs, rBs, sep,
						   normalImpulse, next);
	}
	else if (recycle)
	{
		//	The anchors and normal stay exactly as they were built; only the
		//	separation is updated from how far the anchor points have moved.
		const WarmContact& w = prevWarm[prev];
		normal = v3(w.normal);
		pointCount = min(max((int)w.normal.w, 0), 4);
		Quat dqA = mulQuat(qA, conjugate(quat(w.cachedQA)));
		Quat dqB = mulQuat(qB, conjugate(quat(w.cachedQB)));
		float3 dc = posB - posA;
		for (int k = 0; k < 4; ++k)
		{
			rAs[k] = v3(w.anchorA[k]);
			rBs[k] = v3(w.anchorB[k]);
			if (k < pointCount)
			{
				float3 dp = dc + rotate(dqB, rBs[k]) - rotate(dqA, rAs[k]);
				sep[k] = w.anchorA[k].w + dot(dp, normal);
				normalImpulse[k] = p.warmStartScale * component(prevImpulses[prev].normal, k);
			}
		}
		next.normal = w.normal;
		for (int k = 0; k < 4; ++k)
		{
			next.anchorA[k] = w.anchorA[k];
			next.anchorB[k] = f4(v3(w.anchorB[k]), 0.f);
		}
		next.cachedQA = w.cachedQA;
		next.cachedQB = w.cachedQB;
		next.relativePosition = w.relativePosition;
		next.relativeRotation = w.relativeRotation;
	}
	else
	{
		//	This step's manifold. Its normal is on B pointing to A; the solver's
		//	points from A to B.
		normal = -v3(c.m_worldNormalOnB);
		pointCount = min(max((int)c.m_worldNormalOnB.w, 0), 4);
		for (int k = 0; k < 4; ++k)
		{
			rAs[k] = make_float3(0.f, 0.f, 0.f);
			rBs[k] = rAs[k];
			if (k >= pointCount)
				continue;
			sep[k] = c.m_worldPosB[k].w;  // signed separation, negative when overlapping
			//	Points go half way between the surfaces (the narrowphase reports them
			//	on B), which keeps them in place when the reference face swaps.
			float3 point = v3(c.m_worldPosB[k]) - (0.5f * sep[k]) * normal;
			rAs[k] = point - posA;
			rBs[k] = point - posB;
		}

		//	Warm start the points from the previous manifold. Clipped points carry no
		//	feature id, so the nearest unclaimed old anchor in A's frame is used.
		if (prev >= 0 && p.warmStartScale > 0.f)
		{
			const WarmContact& w = prevWarm[prev];
			//	A flipped or swung normal means a different contact feature.
			if (dot(v3(w.normal), normal) > 0.95f)
			{
				Quat cachedQA = quat(w.cachedQA);
				int prevCount = min(max((int)w.normal.w, 0), 4);
				//	(the old anchors in A's frame, once for all the new points)
				float3 prevLocal[4];
				for (int j = 0; j < prevCount; ++j)
					prevLocal[j] = invRotate(cachedQA, v3(w.anchorA[j]));
				unsigned claimed = 0;
				for (int k = 0; k < pointCount; ++k)
				{
					float3 local = invRotate(qA, rAs[k]);
					int best = -1;
					float bestD2 = p.warmStartTolerance2;
					for (int j = 0; j < prevCount; ++j)
					{
						if (claimed & (1u << j))
							continue;
						float3 d = local - prevLocal[j];
						float d2 = dot(d, d);
						if (d2 < bestD2)
						{
							bestD2 = d2;
							best = j;
						}
					}
					if (best >= 0)
					{
						claimed |= 1u << best;
						normalImpulse[k] = p.warmStartScale * component(prevImpulses[prev].normal, best);
					}
				}
			}
		}

		//	Cache this manifold for recycling: frozen anchors, the separation it was
		//	built with, and the bodies' poses at the time.
		next.normal = f4(normal, (float)pointCount);
		for (int k = 0; k < 4; ++k)
		{
			next.anchorA[k] = f4(rAs[k], sep[k]);
			next.anchorB[k] = f4(rBs[k], 0.f);
		}
		next.cachedQA = f4(qA);
		next.cachedQB = f4(qB);
		next.relativePosition = f4(invRotate(qA, posB - posA), 0.f);
		next.relativeRotation = f4(mulQuat(conjugate(qA), qB));
	}

	// Anisotropic friction setup (optional; zero change when p.bodyProps is null or both bodies are isotropic).
	// Approximation when both bodies specify an axis: tangent1 aligns with the body having smaller scaleAlong.
	bool hasAniso = false;
	bool anisoA = false, anisoB = false;
	float3 axA = make_float3(0.f, 0.f, 0.f), axB = make_float3(0.f, 0.f, 0.f);
	float scA = 1.f, scB = 1.f;
	float3 tangent1 = perp(normal);
	if (p.bodyProps)
	{
		const b4_cuFloat4 fa = p.bodyProps[a].m_frictionAxis;
		const b4_cuFloat4 fb = p.bodyProps[b].m_frictionAxis;
		const float la2 = fa.x * fa.x + fa.y * fa.y + fa.z * fa.z;
		const float lb2 = fb.x * fb.x + fb.y * fb.y + fb.z * fb.z;
		if (la2 > 1e-10f)
		{
			anisoA = true;
			axA = rotate(qA, make_float3(fa.x, fa.y, fa.z));
			scA = fa.w;
		}
		if (lb2 > 1e-10f)
		{
			anisoB = true;
			axB = rotate(qB, make_float3(fb.x, fb.y, fb.z));
			scB = fb.w;
		}
		hasAniso = anisoA || anisoB;
		if (hasAniso)
		{
			const float3 primary = (anisoA && (!anisoB || scA <= scB)) ? axA : axB;
			float3 proj = primary - dot(primary, normal) * normal;
			const float pLen2 = dot(proj, proj);
			if (pLen2 > 1e-10f) tangent1 = (1.f / sqrtf(pLen2)) * proj;
		}
	}
	float3 tangent2 = cross(tangent1, normal);

	//	Friction and twist carry over whenever the pair was in contact last step.
	float2 frictionImpulse = make_float2(0.f, 0.f);
	float twistImpulse = 0.f;
	if (prev >= 0 && p.warmStartScale > 0.f && dot(v3(prevWarm[prev].normal), normal) > 0.95f)
	{
		float3 fi = v3(prevImpulses[prev].friction);
		frictionImpulse = make_float2(p.warmStartScale * dot(fi, tangent1), p.warmStartScale * dot(fi, tangent2));
		twistImpulse = p.warmStartScale * prevImpulses[prev].friction.w;
	}
	next.frictionImpulse = b4_cuMakeFloat4(0.f, 0.f, 0.f, 0.f);
	nextWarm[slot] = next;
	if (sortedSlots)
		nextKeys[slot] = pairKey(c, 1);

	//	Material mixing: product of the friction coefficients, clamped as the
	//	PGS solver does; restitution takes the larger.
	float friction = fminf(10.f, fmaxf(0.f, bodies[a].m_frictionCoeff * bodies[b].m_frictionCoeff));
	float anisoRatio = 1.f;
	float fAcrossScale = 1.f;
	if (hasAniso)
	{
		const float fA1 = anisoA ? anisoFactor(axA, scA, tangent1) : 1.f;
		const float fB1 = anisoB ? anisoFactor(axB, scB, tangent1) : 1.f;
		const float fA2 = anisoA ? anisoFactor(axA, scA, tangent2) : 1.f;
		const float fB2 = anisoB ? anisoFactor(axB, scB, tangent2) : 1.f;
		fAcrossScale = fA2 * fB2;
		const float fAlongScale = fA1 * fB1;
		friction = fminf(10.f, friction * fAcrossScale);
		anisoRatio = fAcrossScale > 1e-12f ? (fAlongScale / fAcrossScale) : 1.f;
	}
	float restitution = fmaxf(bodies[a].m_restituitionCoeff, bodies[b].m_restituitionCoeff);
	bool isStatic = (mA == 0.f || mB == 0.f);

	float3 centerA = make_float3(0.f, 0.f, 0.f), centerB = centerA;
	float totalWeight = 0.f;
	float invTau = 1.f / p.speculativeDistance;
	float baseSep[4] = {0, 0, 0, 0}, normalMass[4] = {0, 0, 0, 0}, relVel[4] = {0, 0, 0, 0};

	for (int k = 0; k < pointCount; ++k)
	{
		float3 rA = rAs[k], rB = rBs[k];
		//	(the rest offset: the solver's surfaces are this far out, in every sweep; the recycling cache keeps
		//	the geometric separation)
		float s = sep[k] - p.restOffset;
		baseSep[k] = s - dot(rB - rA, normal);

		float3 rnA = cross(rA, normal), rnB = cross(rB, normal);
		float kNormal = mA + mB + dot(rnA, mul(iA, rnA)) + dot(rnB, mul(iB, rnB));
		normalMass[k] = kNormal > 0.f ? 1.f / kNormal : 0.f;

		float3 vrA = vA + cross(wA, rA);
		float3 vrB = vB + cross(wB, rB);
		relVel[k] = dot(normal, vrB - vrA);

		float weight = fminf(fmaxf(2.f - s * invTau, kMinFrictionWeight), 1.f);
		centerA = centerA + weight * rA;
		centerB = centerB + weight * rB;
		totalWeight += weight;
	}

	if (totalWeight > 0.f)
	{
		float invWeight = 1.f / totalWeight;
		centerA = invWeight * centerA;
		centerB = invWeight * centerB;
	}

	float3 rtA1 = cross(centerA, tangent1), rtA2 = cross(centerA, tangent2);
	float3 rtB1 = cross(centerB, tangent1), rtB2 = cross(centerB, tangent2);
	float k00 = mA + mB + dot(rtA1, mul(iA, rtA1)) + dot(rtB1, mul(iB, rtB1));
	float k11 = mA + mB + dot(rtA2, mul(iA, rtA2)) + dot(rtB2, mul(iB, rtB2));
	float k01 = dot(rtA1, mul(iA, rtA2)) + dot(rtB1, mul(iB, rtB2));
	float det = k00 * k11 - k01 * k01;
	float invDet = fabsf(det) > 1000.f * FLT_MIN ? 1.f / det : 0.f;
	// Inverse of the symmetric 2x2 K
	//	a reduced manifold's points stand for its group's support points: their push weight (reduceManifolds)
	const float pushWeight = c.m_childIndexA >= kReducedChildFlag ? fmaxf(__int_as_float(c.m_unused2), 1.f) : 1.f;
	cc.tangentMass = b4_cuMakeFloat4(invDet * k11, -invDet * k01, invDet * k00, pushWeight);

	float kTwist = dot(normal, mul(addMat(iA, iB), normal));
	float twistMass = kTwist > 0.f ? 1.f / kTwist : 0.f;

	cc.normal = f4(normal, friction);
	cc.tangent1 = f4(tangent1, restitution);
	cc.tangent2 = f4(tangent2, twistMass);
	cc.centerA = f4(centerA, twistImpulse);
	cc.centerB = f4(centerB, 0.f);
	for (int k = 0; k < 4; ++k)
	{
		bool used = k < pointCount;
		cc.rA[k] = f4(used ? rAs[k] : make_float3(0.f, 0.f, 0.f), baseSep[k]);
		cc.rB[k] = f4(used ? rBs[k] : make_float3(0.f, 0.f, 0.f), normalMass[k]);
	}
	cc.normalImpulse = b4_cuMakeFloat4(normalImpulse[0], normalImpulse[1], normalImpulse[2], normalImpulse[3]);
	cc.totalNormalImpulse = b4_cuMakeFloat4(0.f, 0.f, 0.f, 0.f);
	cc.relativeVelocity = b4_cuMakeFloat4(relVel[0], relVel[1], relVel[2], relVel[3]);
	float lever[4];
	for (int k = 0; k < 4; ++k)
	{
		float3 d = rAs[k] - centerA;
		float arm = k < pointCount ? p.twistFriction * sqrtf(dot(d, d)) : 0.f;
		if (hasAniso && arm > 0.f && fAcrossScale > 1e-12f)
		{
			float3 dir = cross(normal, d);
			const float d2 = dot(dir, dir);
			if (d2 > 1e-12f)
			{
				dir = (1.f / sqrtf(d2)) * dir;
				const float fDir = (anisoA ? anisoFactor(axA, scA, dir) : 1.f) *
								   (anisoB ? anisoFactor(axB, scB, dir) : 1.f);
				arm *= fDir / fAcrossScale;
			}
		}
		lever[k] = arm;
	}
	cc.leverArm = b4_cuMakeFloat4(lever[0], lever[1], lever[2], lever[3]);
	cc.restitutionImpulse = b4_cuMakeFloat4(0.f, 0.f, 0.f, 0.f);
	float rollingRes = 0.f;
	float tanVel1 = 0.f, tanVel2 = 0.f;
	float3 tvA = make_float3(0.f, 0.f, 0.f);
	float3 tvB = make_float3(0.f, 0.f, 0.f);
	if (p.bodyProps)
	{
		rollingRes = fmaxf(p.bodyProps[a].m_tangentVelocity.w, p.bodyProps[b].m_tangentVelocity.w);
		tvA = rotate(qA, v3(p.bodyProps[a].m_tangentVelocity));
		tvB = rotate(qB, v3(p.bodyProps[b].m_tangentVelocity));
	}
	if (p.triTangentVels && p.bodyTriTangentOffsets && p.bodyTriTangentCounts)
	{
		const int childA = c.m_childIndexA;
		const int childB = c.m_childIndexB;
		int offA = p.bodyTriTangentOffsets[a];
		if (offA >= 0 && childA >= 0 && childA < p.bodyTriTangentCounts[a])
			tvA = tvA + rotate(qA, v3(p.triTangentVels[offA + childA]));
		int offB = p.bodyTriTangentOffsets[b];
		if (offB >= 0 && childB >= 0 && childB < p.bodyTriTangentCounts[b])
			tvB = tvB + rotate(qB, v3(p.triTangentVels[offB + childB]));
	}
	if (p.bodyProps || p.triTangentVels)
	{
		float3 tv = tvA - tvB;
		tanVel1 = dot(tv, tangent1);
		tanVel2 = dot(tv, tangent2);
	}
	cc.friction = b4_cuMakeFloat4(frictionImpulse.x, frictionImpulse.y, encodeFrictionZ(isStatic, anisoRatio, hasAniso),
								  rollingRes);
	cc.pushImpulse = b4_cuMakeFloat4(0.f, 0.f, 0.f, 0.f);
	//	Friction anchors: the slip and twist the pair's manifold had at the last step's end (storeImpulses), in this
	//	manifold's tangents - while it is the same contact, as the friction's warm start - else a new anchor here.
	cc.anchor = b4_cuMakeFloat4(0.f, 0.f, 0.f, tanVel1);
	cc.anchorImpulse = b4_cuMakeFloat4(0.f, 0.f, 0.f, tanVel2);
	if (p.frictionAnchors && prev >= 0 && dot(v3(prevWarm[prev].normal), normal) > 0.95f)
	{
		//	(kept in A's frame: the anchor turns with the bodies, as a held part with the hand)
		const b4_cuFloat4 slip = prevWarm[prev].frictionImpulse;
		const float3 e = rotate(qA, v3(slip));
		cc.anchor = b4_cuMakeFloat4(dot(e, tangent1), dot(e, tangent2), slip.w, tanVel1);
	}
	cc.bodyA = a;
	cc.bodyB = b;
	cc.pointCount = pointCount;
	cc.batch = c.m_batchIdx;
}

__global__ void prepareContactsKernel(int n, const b4_cuContact4Data* contacts, const b4_cuRigidBodyData* bodies,
									  const BodyState* states, const BodyMass* masses, ContactConstraint* constraints,
									  const WarmContact* prevWarm, const unsigned long long* prevKeys,
									  const int* prevOrder, const WarmImpulse* prevImpulses, int numPrev,
									  WarmContact* nextWarm, unsigned long long* nextKeys, int sortedSlots, Params p, const int* gCount, const int* gNumPrev)
{
	if (gCount)
		n = min(n, *gCount);
	if (gNumPrev)
		numPrev = *gNumPrev;
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n)
		return;
	ContactConstraint cc;
	prepareManifold(i, contacts, bodies, states, masses, prevWarm, prevKeys, prevOrder, prevImpulses, numPrev, nextWarm,
					nextKeys, sortedSlots, p, cc);
	constraints[i] = cc;
}

__device__ __forceinline__ float get(const b4_cuFloat4& v, int k) { return k == 0 ? v.x : k == 1 ? v.y : k == 2 ? v.z : v.w; }
__device__ __forceinline__ void set(b4_cuFloat4& v, int k, float x)
{
	if (k == 0) v.x = x;
	else if (k == 1) v.y = x;
	else if (k == 2) v.z = x;
	else v.w = x;
}

//	Friction anchors (Params::frictionAnchors): the slip of the manifold's friction anchor now (a world vector) - how
//	far the material points at its friction centre, B's minus A's, have moved apart since the step began, plus the
//	slip the manifold carried in (c.anchor, along the tangents), which turns with A - and the twist about the normal,
//	the same way. The rows' lever arms, normal and tangents stay as the step began (and a robot's Jacobians as at
//	the step's start), so velocity-level friction misses the part of the relative motion that comes from the bodies
//	turning during the step: a part held in a turning hand creeps outward by about r w^2 dt / 2 a second, whatever
//	the friction coefficient and the grip. The bodies' accumulated deltas (dp, dq) move the friction centre's arms
//	here, so this is the slip of the material points themselves.
__device__ __forceinline__ float3 anchorSlip(const ContactConstraint& c, float3 dp, Quat dqA, Quat dqB, float3 normal,
											 float& twist)
{
	const float3 cA = v3(c.centerA), cB = v3(c.centerB);
	const float3 carried = c.anchor.x * v3(c.tangent1) + c.anchor.y * v3(c.tangent2);
	//	(B's turn relative to A's, about the normal, as a small angle)
	const Quat r = mulQuat(dqB, conjugate(dqA));
	twist = c.anchor.z + (r.s < 0.f ? -2.f : 2.f) * dot(r.v, normal);
	return rotate(dqA, carried) + dp + (rotate(dqB, cB) - cB) - (rotate(dqA, cA) - cA);
}

//	Twist friction about the normal, then the central friction, bounded by this pass's normal
//	impulses. The relax pass always runs it; the push pass too with Params::pushPassFriction.
//	Both work on the same accumulators (c.friction.xy, c.centerA.w), which are warm-started.
//	With an anchor (the push pass with Params::frictionAnchors: the pass's contact softness, and anchorSlip's slip and
//	twist) each row also aims at a velocity that pulls the slip back at the softness's bias rate, as the push pass's
//	normal rows do a penetration. The share of the impulse that pull added is kept apart (c.anchorImpulse) and lets
//	go of the softness's impulse scale of itself every pass, so it is a spring whose force follows the slip, not an
//	integral of it: where anchors disagree - the many manifolds of a compound, or two fingers whose linkage lets
//	them shift - they would otherwise wind up against each other until the friction cone gave way. The rest of the
//	impulse is the friction's as without anchors, which holds the load as rigidly as ever (leaking all of it, as a
//	soft row does, made a grasp near its limit slip). Where a row reaches the friction cone the contact slides, and
//	its anchor is dragged along: slip and anchor impulse shrink by the factor the cone took off the impulse (all of
//	them without a normal impulse).
__device__ __forceinline__ void solveFriction(ContactConstraint& c, float3 normal, float friction,
											  float totalNormalImpulse, float totalTwistLimit, float mA, float mB,
											  const Mat3& iA, const Mat3& iB, float3& vA, float3& wA, float3& vB, float3& wB,
											  const Softness* anchorSoftness = nullptr, float slip1 = 0.f, float slip2 = 0.f,
											  float twist = 0.f)
{
	const bool anchor = anchorSoftness != nullptr;
	const float anchorRate = anchor ? anchorSoftness->biasRate : 0.f;
	const float anchorLeak = anchor ? anchorSoftness->impulseScale : 0.f;
	// Twist friction about the normal
	{
		float twistSpeed = dot(normal, wB - wA);
		float maxImpulse = friction * totalTwistLimit;
		float delta = -c.tangent2.w * twistSpeed;
		float old = c.centerA.w;
		float pull = 0.f;
		if (anchor)
		{
			pull = -c.tangent2.w * anchorRate * twist - anchorLeak * c.anchorImpulse.z;
			delta += pull;
		}
		float impulse = fminf(fmaxf(old + delta, -maxImpulse), maxImpulse);
		if (anchor)
		{
			c.anchorImpulse.z += pull;
			if (impulse != old + delta)
			{
				const float scale = impulse / (old + delta);
				c.anchorImpulse.z *= scale;
				c.anchor.z -= (1.f - scale) * twist;
			}
		}
		c.centerA.w = impulse;
		delta = impulse - old;
		wA = wA - mul(iA, delta * normal);
		wB = wB + mul(iB, delta * normal);
	}

	// Rolling resistance (clamped 3D angular impulse proportional to totalNormalImpulse)
	if (c.friction.w > 0.f && totalNormalImpulse > 0.f)
	{
		Mat3 rollingMass = invertMat(addMat(iA, iB));
		float3 imp = -1.f * mul(rollingMass, wB - wA);
		float maxImp = c.friction.w * totalNormalImpulse;
		float magSq = dot(imp, imp);
		if (magSq > maxImp * maxImp + 1e-12f)
		{
			imp = (maxImp / sqrtf(magSq)) * imp;
		}
		wA = wA - mul(iA, imp);
		wB = wB + mul(iB, imp);
	}

	// Central friction: one coupled 2D impulse at the friction centre
	{
		float3 t1 = v3(c.tangent1), t2 = v3(c.tangent2);
		float3 rA = v3(c.centerA), rB = v3(c.centerB);
		float3 vr = (vB + cross(wB, rB)) - (vA + cross(wA, rA));
		float vt1 = dot(vr, t1) - c.anchor.w, vt2 = dot(vr, t2) - c.anchorImpulse.w;
		const b4_cuFloat4& K = c.tangentMass;
		float d1 = -(K.x * vt1 + K.y * vt2);
		float d2 = -(K.y * vt1 + K.z * vt2);
		float pull1 = 0.f, pull2 = 0.f;
		if (anchor)
		{
			pull1 = -anchorRate * (K.x * slip1 + K.y * slip2) - anchorLeak * c.anchorImpulse.x;
			pull2 = -anchorRate * (K.y * slip1 + K.z * slip2) - anchorLeak * c.anchorImpulse.y;
			d1 += pull1;
			d2 += pull2;
		}
		float n1 = c.friction.x + d1, n2 = c.friction.y + d2;
		float maxImpulse = friction * totalNormalImpulse;
		if (anchor)
		{
			c.anchorImpulse.x += pull1;
			c.anchorImpulse.y += pull2;
		}
		if (frictionHasAniso(c.friction.z))
		{
			const float oldN1 = n1, oldN2 = n2;
			const float limit1 = maxImpulse * frictionAnisoRatio(c.friction.z);
			frictionInEllipse(n1, n2, K.x, K.y, K.z, limit1, maxImpulse);
			if (anchor && (n1 != oldN1 || n2 != oldN2))
			{
				const float s1 = fabsf(oldN1) > 1e-12f ? fminf(fmaxf(n1 / oldN1, 0.f), 1.f) : 1.f;
				const float s2 = fabsf(oldN2) > 1e-12f ? fminf(fmaxf(n2 / oldN2, 0.f), 1.f) : 1.f;
				c.anchorImpulse.x *= s1;
				c.anchorImpulse.y *= s2;
				c.anchor.x -= (1.f - s1) * slip1;
				c.anchor.y -= (1.f - s2) * slip2;
			}
		}
		else
		{
			float lengthSquared = n1 * n1 + n2 * n2;
			if (lengthSquared > maxImpulse * maxImpulse)
			{
				float scale = maxImpulse / sqrtf(lengthSquared);
				n1 *= scale;
				n2 *= scale;
				if (anchor)
				{
					c.anchorImpulse.x *= scale;
					c.anchorImpulse.y *= scale;
					c.anchor.x -= (1.f - scale) * slip1;
					c.anchor.y -= (1.f - scale) * slip2;
				}
			}
		}
		d1 = n1 - c.friction.x;
		d2 = n2 - c.friction.y;
		c.friction.x = n1;
		c.friction.y = n2;

		float3 P = d1 * t1 + d2 * t2;
		vA = vA - mA * P;
		wA = wA - mul(iA, cross(rA, P));
		vB = vB + mB * P;
		wB = wB + mul(iB, cross(rB, P));
	}
}

// One manifold, one pass: warm start, push, relax or restitution.
template <int PassType>
__device__ void solveManifold(ContactConstraint* gc, const BodyMass* masses, BodyState* states, const Params& p)
{
#ifdef B4_CPU
	//	(in place: a copy is a 432-byte memcpy on a CPU, as the points are indexed by the loop's k)
	ContactConstraint& c = *gc;
#else
	//	A copy, the accumulators the pass changes written back at the end. (Working in place on *gc instead made
	//	every pass 5-28% slower on an RTX 5090 - ConvexVsMesh, nsys: relax 5.9 -> 7.7 us, warm start 4.2 -> 5.1 us a
	//	launch - its fields reloaded from L1 around every store instead of kept in registers.)
	ContactConstraint c = *gc;
#endif
	//	A manifold with a robot link: b4_GpuArticulationsCUDA's passes solve it.
	if (c.centerB.w != 0.f)
		return;
	if constexpr (PassType == PASS_RESTITUTION)
	{
		if (c.tangent1.w == 0.f)
			return;
	}
	const int a = c.bodyA, b = c.bodyB;
	const float mA = masses[a].invI[0].w, mB = masses[b].invI[0].w;
	const Mat3 iA = loadMat(masses[a].invI), iB = loadMat(masses[b].invI);

	float3 vA = v3(states[a].v), wA = v3(states[a].w);
	float3 vB = v3(states[b].v), wB = v3(states[b].w);
	const float3 normal = v3(c.normal);
	const int pointCount = c.pointCount;

	if constexpr (PassType == PASS_WARM_START)
	{
		if (p.splitPush)
			c.pushImpulse = b4_cuMakeFloat4(0.f, 0.f, 0.f, 0.f);  // (a sub-step's split push starts from zero)
		const b4_cuFloat4 normalImpulse = c.normalImpulse;
		for (int k = 0; k < pointCount; ++k)
		{
			float3 P = get(normalImpulse, k) * normal;
			wA = wA - mul(iA, cross(v3(c.rA[k]), P));
			vA = vA - mA * P;
			wB = wB + mul(iB, cross(v3(c.rB[k]), P));
			vB = vB + mB * P;
		}
		{
			const b4_cuFloat4 fr = c.friction;
			float3 P = fr.x * v3(c.tangent1) + fr.y * v3(c.tangent2);
			wA = wA - mul(iA, cross(v3(c.centerA), P));
			vA = vA - mA * P;
			wB = wB + mul(iB, cross(v3(c.centerB), P));
			vB = vB + mB * P;
		}
		{
			float3 P = c.centerA.w * normal;
			wA = wA - mul(iA, P);
			wB = wB + mul(iB, P);
		}
	}
	else if constexpr (PassType == PASS_PUSH)
	{
		const Quat dqA = quat(states[a].dq), dqB = quat(states[b].dq);
		const float3 dp = v3(states[b].dp) - v3(states[a].dp);
		//	Soft non-penetration (no restitution); friction only with p.pushPassFriction or p.frictionAnchors.
		const bool isStatic = frictionIsStatic(c.friction.z);
		const Softness soft = isStatic ? p.staticSoftness : p.contactSoftness;
		const float pushWeight = c.tangentMass.w;
		const b4_cuFloat4 leverArm = c.leverArm;
		b4_cuFloat4 normalImpulse = c.normalImpulse;
		b4_cuFloat4 pushImpulse = p.splitPush ? c.pushImpulse : b4_cuMakeFloat4(0.f, 0.f, 0.f, 0.f);
		float totalNormalImpulse = 0.f;
		float totalTwistLimit = 0.f;
		//	(with a split push, the bodies' push velocities)
		float3 vpA = make_float3(0.f, 0.f, 0.f), wpA = vpA, vpB = vpA, wpB = vpA;
		if (p.splitPush)
		{
			if (mA != 0.f)
			{
				vpA = v3(p.pushVelocities[2 * a]);
				wpA = v3(p.pushVelocities[2 * a + 1]);
			}
			if (mB != 0.f)
			{
				vpB = v3(p.pushVelocities[2 * b]);
				wpB = v3(p.pushVelocities[2 * b + 1]);
			}
		}
		for (int k = 0; k < pointCount; ++k)
		{
			const b4_cuFloat4 rA4 = c.rA[k];
			const b4_cuFloat4 rB4 = c.rB[k];
			float3 rA = v3(rA4), rB = v3(rB4);
			float3 ds = dp + (rotate(dqB, rB) - rotate(dqA, rA));
			float s = dot(ds, normal) + rA4.w;

			float velocityBias, massScale, impulseScale;
			if (s > 0.f)
			{
				velocityBias = s * p.invH;  // speculative
				massScale = 1.f;
				impulseScale = 0.f;
			}
			else if (isStatic && p.staticContactErp > 0.f)
			{
				velocityBias = fmaxf(p.staticContactErp * p.invH * s, -p.contactSpeed);  // rigid (Bullet's)
				massScale = 1.f;
				impulseScale = 0.f;
			}
			else
			{
				//	(a reduced manifold's points push as the support points they stand for - a stiffer spring, the
				//	same rigid response - at most half the overlap out in a sub-step)
				const float rate = soft.massScale * soft.biasRate;
				const float weight = fminf(fmaxf(pushWeight, 1.f), 0.5f / fmaxf(rate * p.h, 1e-9f));
				velocityBias = fmaxf(weight * rate * s, -p.contactSpeed);
				massScale = soft.massScale;
				impulseScale = soft.impulseScale;
			}
			if (p.splitPush && s <= 0.f)
			{
				//	split: the push-out bias on the push velocities (its own impulse, at least zero), the velocities
				//	without it (rigid, as the relax pass)
				float vnp = dot((vpB + cross(wpB, rB)) - (vpA + cross(wpA, rA)), normal);
				float oldPush = get(pushImpulse, k);
				float push = fmaxf(oldPush - rB4.w * (vnp + velocityBias), 0.f);
				set(pushImpulse, k, push);
				float3 P = (push - oldPush) * normal;
				vpA = vpA - mA * P;
				wpA = wpA - mul(iA, cross(rA, P));
				vpB = vpB + mB * P;
				wpB = wpB + mul(iB, cross(rB, P));
				velocityBias = 0.f;
				massScale = 1.f;
				impulseScale = 0.f;
			}

			float vn = dot((vB + cross(wB, rB)) - (vA + cross(wA, rA)), normal);
			float old = get(normalImpulse, k);
			float delta = -rB4.w * (massScale * vn + velocityBias) - impulseScale * old;
			float impulse = fmaxf(old + delta, 0.f);
			delta = impulse - old;
			set(normalImpulse, k, impulse);
			totalNormalImpulse += impulse;
			totalTwistLimit += get(leverArm, k) * impulse;

			float3 P = delta * normal;
			vA = vA - mA * P;
			wA = wA - mul(iA, cross(rA, P));
			vB = vB + mB * P;
			wB = wB + mul(iB, cross(rB, P));
		}
		c.normalImpulse = normalImpulse;
		if (p.splitPush)
			c.pushImpulse = pushImpulse;
		if (p.frictionAnchors)
		{
			float twist;
			const float3 slip = anchorSlip(c, dp, dqA, dqB, normal, twist);
			solveFriction(c, normal, c.normal.w, totalNormalImpulse, totalTwistLimit, mA, mB, iA, iB, vA, wA, vB, wB,
						  &soft, dot(slip, v3(c.tangent1)), dot(slip, v3(c.tangent2)), twist);
		}
		else if (p.pushPassFriction)
			solveFriction(c, normal, c.normal.w, totalNormalImpulse, totalTwistLimit, mA, mB, iA, iB, vA, wA, vB, wB);
		if (p.splitPush)
		{
			if (mA != 0.f)
			{
				p.pushVelocities[2 * a] = f4(vpA, 0.f);
				p.pushVelocities[2 * a + 1] = f4(wpA, 0.f);
			}
			if (mB != 0.f)
			{
				p.pushVelocities[2 * b] = f4(vpB, 0.f);
				p.pushVelocities[2 * b + 1] = f4(wpB, 0.f);
			}
		}
	}
	else if constexpr (PassType == PASS_RELAX)
	{
		const Quat dqA = quat(states[a].dq), dqB = quat(states[b].dq);
		const float3 dp = v3(states[b].dp) - v3(states[a].dp);
		const float friction = c.normal.w;
		const b4_cuFloat4 leverArm = c.leverArm;
		b4_cuFloat4 normalImpulse = c.normalImpulse;
		b4_cuFloat4 totalNormalImpulseVec = p.deferNormalImpulseAccumulation ? b4_cuMakeFloat4(0.f, 0.f, 0.f, 0.f)
																			 : c.totalNormalImpulse;
		float totalNormalImpulse = 0.f;
		float totalTwistLimit = 0.f;
		for (int k = 0; k < pointCount; ++k)
		{
			const b4_cuFloat4 rA4 = c.rA[k];
			const b4_cuFloat4 rB4 = c.rB[k];
			float3 rA = v3(rA4), rB = v3(rB4);
			float3 ds = dp + (rotate(dqB, rB) - rotate(dqA, rA));
			float s = dot(ds, normal) + rA4.w;
			float velocityBias = s > 0.f ? s * p.invH : 0.f;

			float vn = dot((vB + cross(wB, rB)) - (vA + cross(wA, rA)), normal);
			float old = get(normalImpulse, k);
			float delta = -rB4.w * (vn + velocityBias);
			float impulse = fmaxf(old + delta, 0.f);
			delta = impulse - old;
			set(normalImpulse, k, impulse);
			if (!p.deferNormalImpulseAccumulation)
				set(totalNormalImpulseVec, k, get(totalNormalImpulseVec, k) + impulse);
			totalNormalImpulse += impulse;
			totalTwistLimit += get(leverArm, k) * impulse;

			float3 P = delta * normal;
			vA = vA - mA * P;
			wA = wA - mul(iA, cross(rA, P));
			vB = vB + mB * P;
			wB = wB + mul(iB, cross(rB, P));
		}
		c.normalImpulse = normalImpulse;
		if (!p.deferNormalImpulseAccumulation)
			c.totalNormalImpulse = totalNormalImpulseVec;

		solveFriction(c, normal, friction, totalNormalImpulse, totalTwistLimit, mA, mB, iA, iB, vA, wA, vB, wB);
	}
	else  // PASS_RESTITUTION
	{
		const float restitution = c.tangent1.w;
		const Quat dqA = quat(states[a].dq), dqB = quat(states[b].dq);
		const float3 dp = v3(states[b].dp) - v3(states[a].dp);
		b4_cuFloat4 normalImpulse = c.normalImpulse;
		b4_cuFloat4 totalNormalImpulseVec = c.totalNormalImpulse;
		b4_cuFloat4 restitutionImpulse = c.restitutionImpulse;
		b4_cuFloat4 relVelVec = c.relativeVelocity;
		for (int k = 0; k < pointCount; ++k)
		{
			const b4_cuFloat4 rA4 = c.rA[k];
			const b4_cuFloat4 rB4 = c.rB[k];
			float3 rA = v3(rA4), rB = v3(rB4);
			float normalMass = rB4.w;
			float vn = dot((vB + cross(wB, rB)) - (vA + cross(wA, rA)), normal);
			float relativeVelocity = get(relVelVec, k);
			if (p.restitutionPropagation && vn < relativeVelocity)
			{
				relativeVelocity = vn;
				set(relVelVec, k, relativeVelocity);
			}
			float compression = get(totalNormalImpulseVec, k) - get(restitutionImpulse, k);
			bool armed = relativeVelocity < -p.restitutionThreshold &&
						 (compression > 0.f || (p.restitutionPropagation && vn < -p.restitutionThreshold));

			float velocityBias;
			if (armed)
				velocityBias = restitution * relativeVelocity;
			else
			{
				float3 ds = dp + (rotate(dqB, rB) - rotate(dqA, rA));
				float s = dot(ds, normal) + rA4.w;
				velocityBias = s > 0.f ? s * p.invH : 0.f;
			}

			float old = get(normalImpulse, k);
			float impulse = -normalMass * (vn + velocityBias);
			impulse = fmaxf(old + impulse, 0.f) - old;
			float approach = fminf(fmaxf(-normalMass * vn, 0.f), fmaxf(impulse, 0.f));
			if (armed)
			{
				// Poisson kinetic restitution guarantees no energy gain.
				float allowance = restitution * (compression + approach) - get(restitutionImpulse, k);
				impulse = fminf(impulse, approach + fmaxf(allowance, 0.f));
			}
			set(normalImpulse, k, old + impulse);
			set(restitutionImpulse, k, get(restitutionImpulse, k) + impulse - approach);
			set(totalNormalImpulseVec, k, get(totalNormalImpulseVec, k) + impulse);

			float3 P = impulse * normal;
			vA = vA - mA * P;
			wA = wA - mul(iA, cross(rA, P));
			vB = vB + mB * P;
			wB = wB + mul(iB, cross(rB, P));
		}
		c.normalImpulse = normalImpulse;
		c.totalNormalImpulse = totalNormalImpulseVec;
		c.restitutionImpulse = restitutionImpulse;
		if (p.restitutionPropagation)
			c.relativeVelocity = relVelVec;
	}

#ifndef B4_CPU
	//	The accumulators the passes change, back to the constraint.
	gc->normalImpulse = c.normalImpulse;
	gc->totalNormalImpulse = c.totalNormalImpulse;
	gc->restitutionImpulse = c.restitutionImpulse;
	gc->friction = c.friction;
	gc->centerA.w = c.centerA.w;
	if (p.splitPush)
		gc->pushImpulse = c.pushImpulse;
	if (p.restitutionPropagation)
		gc->relativeVelocity = c.relativeVelocity;
	if (p.frictionAnchors)
	{
		gc->anchor = c.anchor;
		gc->anchorImpulse = c.anchorImpulse;
	}
#endif
	//	Static bodies stay at rest.
	if (mA != 0.f)
	{
		states[a].v = f4(vA, 0.f);
		states[a].w = f4(wA, 0.f);
	}
	if (mB != 0.f)
	{
		states[b].v = f4(vB, 0.f);
		states[b].w = f4(wB, 0.f);
	}
}

//	A dynamic body's side of its manifolds' warm start (solveManifold<PASS_WARM_START>'s arithmetic for that side, in
//	the order of the manifolds in refs): the cached normal impulses at the points, the friction at the friction centre,
//	the twist about the normal.
__device__ __forceinline__ void warmStartBody(int i, const BodyMass* masses, BodyState* states,
											  const ContactConstraint* constraints, const int* refs,
											  const b4_cuInt2* ranges)
{
	const b4_cuInt2 r = ranges[i];
	if (r.y <= r.x)
		return;
	const float m = masses[i].invI[0].w;
	const Mat3 I = loadMat(masses[i].invI);
	float3 v = v3(states[i].v), w = v3(states[i].w);
	for (int j = r.x; j < r.y; ++j)
	{
		const int ref = refs[j];
		const ContactConstraint& c = constraints[ref >> 1];
		const float3 normal = v3(c.normal);
		const int pointCount = c.pointCount;
		const b4_cuFloat4 normalImpulse = c.normalImpulse;
		const b4_cuFloat4 fr = c.friction;
		const float3 F = fr.x * v3(c.tangent1) + fr.y * v3(c.tangent2);
		const float3 T = c.centerA.w * normal;
		if (!(ref & 1))
		{
			for (int k = 0; k < pointCount; ++k)
			{
				const float3 P = get(normalImpulse, k) * normal;
				w = w - mul(I, cross(v3(c.rA[k]), P));
				v = v - m * P;
			}
			w = w - mul(I, cross(v3(c.centerA), F));
			v = v - m * F;
			w = w - mul(I, T);
		}
		else
		{
			for (int k = 0; k < pointCount; ++k)
			{
				const float3 P = get(normalImpulse, k) * normal;
				w = w + mul(I, cross(v3(c.rB[k]), P));
				v = v + m * P;
			}
			w = w + mul(I, cross(v3(c.centerB), F));
			v = v + m * F;
			w = w + mul(I, T);
		}
	}
	states[i].v = f4(v, 0.f);
	states[i].w = f4(w, 0.f);
}

__global__ void integrateVelocitiesWarmKernel(int n, const b4_cuRigidBodyData* bodies, const BodyMass* masses,
											  BodyState* states, Params p, const ContactConstraint* constraints,
											  const int* refs, const b4_cuInt2* ranges)
{
	for (int i = B4_GRID_STRIDE_FIRST; i < n; i += B4_GRID_STRIDE_STEP)
	{
		integrateVelocity(i, bodies, masses, states, p);
		warmStartBody(i, masses, states, constraints, refs, ranges);
	}
}

//	Two keys per constraint slot, a side's body if it is dynamic (else the sentinel, sorted to the end).
__global__ void warmRefKeysKernel(int capacity, const ContactConstraint* constraints, const int* gCount,
								  const BodyMass* masses, unsigned int sentinel, unsigned int* keys, int* refs)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= capacity)
		return;
	const int n = gCount ? min(*gCount, capacity) : capacity;
	unsigned int ka = sentinel, kb = sentinel;
	if (i < n)
	{
		const ContactConstraint& c = constraints[i];
		if (c.centerB.w == 0.f)  //	(a robot link's manifold is its engine's)
		{
			if (masses[c.bodyA].invI[0].w != 0.f)
				ka = (unsigned int)c.bodyA;
			if (masses[c.bodyB].invI[0].w != 0.f)
				kb = (unsigned int)c.bodyB;
		}
	}
	keys[2 * i] = ka;
	refs[2 * i] = 2 * i;
	keys[2 * i + 1] = kb;
	refs[2 * i + 1] = 2 * i + 1;
}

//	Each body's [begin, end) in the sorted refs (zeroed before: none).
__global__ void warmRangesKernel(int total, const unsigned int* keys, unsigned int sentinel, b4_cuInt2* ranges)
{
	const int j = blockIdx.x * blockDim.x + threadIdx.x;
	if (j >= total)
		return;
	const unsigned int k = keys[j];
	if (k == sentinel)
		return;
	if (j == 0 || keys[j - 1] != k)
		ranges[k].x = j;
	if (j == total - 1 || keys[j + 1] != k)
		ranges[k].y = j + 1;
}

//	Same cell walk as batchSolveKernelContactImpl: one warp per cell of the colour,
//	the lanes spread over one batch at a time.
template <int PassType>
__global__ __launch_bounds__(kSolveWidth) void solvePassKernel(const BodyMass* masses, BodyState* states,
																ContactConstraint* constraints,
																const unsigned int* gN, const unsigned int* gOffsets,
																const int* batchSizes, int colour, b4_cuInt4 grid,
																Params p)
{
	int lIdx = threadIdx.x;
	int wgIdx = blockIdx.x;
	const bool grid2d = (grid.y == 1);
	const int numColours = grid2d ? 4 : 8;
	if (colour >= 0 && wgIdx >= grid.x * grid.y * grid.z / numColours)
		return;

	int cellIdx;
	if (colour < 0)
	{
		cellIdx = wgIdx;
	}
	else if (grid2d)
	{
		const int zIdx = (wgIdx / (grid.x / 2)) * 2 + ((colour & 2) >> 1);
		const int xIdx = (wgIdx % (grid.x / 2)) * 2 + (colour & 1);
		cellIdx = xIdx + zIdx * grid.x;
	}
	else
	{
		const int zIdx = (wgIdx / ((grid.x * grid.y) / 4)) * 2 + ((colour & 4) >> 2);
		const int remain = (wgIdx % ((grid.x * grid.y) / 4));
		const int yIdx = (remain / (grid.x / 2)) * 2 + ((colour & 2) >> 1);
		const int xIdx = (remain % (grid.x / 2)) * 2 + (colour & 1);
		cellIdx = xIdx + yIdx * grid.x + zIdx * (grid.x * grid.y);
	}

	if (gN[cellIdx] == 0)
		return;

	int maxBatch = batchSizes[cellIdx];
	const int start = gOffsets[cellIdx];
	const int end = start + gN[cellIdx];

	int idx = start + lIdx;
	for (int batch = 0; batch < maxBatch; ++batch)
	{
		for (; idx < end && constraints[idx].batch == batch; idx += kSolveWidth)
			solveManifold<PassType>(&constraints[idx], masses, states, p);
		__syncwarp();
	}
}

// The accumulated impulses go into the manifold cache that prepareContacts wrote,
// plus sort data for next step's lookup.
//	The impulses go into a compact record per manifold, at the manifold's cache
//	slot: 32 contiguous bytes, rather than eight scattered floats in the 240-byte
//	WarmContact. With sortedSlots that is all - the cache is in key order already
//	(see prepareContacts); otherwise sort data for the (bodyB, bodyA) sorts.
__device__ __forceinline__ WarmImpulse warmImpulseOf(const ContactConstraint& c)
{
	WarmImpulse w;
	w.normal = c.normalImpulse;
	w.friction = f4(c.friction.x * v3(c.tangent1) + c.friction.y * v3(c.tangent2), c.centerA.w);
	return w;
}

//	A manifold's friction anchor at the step's end, as its WarmContact keeps it for the next step (frictionImpulse):
//	the slip in the tangent plane as a vector in A's frame (A's orientation at the step's end: its step-start one,
//	bodies, turned by its delta), the twist in w; past maxSlip or maxTwist, none (the next step anchors anew).
__device__ __forceinline__ b4_cuFloat4 anchorAtEnd(const ContactConstraint& c, const b4_cuRigidBodyData* bodies,
													const BodyState* states, float maxSlip, float maxTwist)
{
	if (c.pointCount <= 0)
		return b4_cuMakeFloat4(0.f, 0.f, 0.f, 0.f);
	const BodyState& sA = states[c.bodyA];
	const BodyState& sB = states[c.bodyB];
	const Quat dqA = quat(sA.dq);
	float twist;
	float3 slip = anchorSlip(c, v3(sB.dp) - v3(sA.dp), dqA, quat(sB.dq), v3(c.normal), twist);
	const Quat qA = mulQuat(dqA, quat(bodies[c.bodyA].m_quat));
	//	(in A's frame, without the part along the normal - a change of separation, no slip)
	slip = invRotate(qA, slip);
	const float3 normal = invRotate(qA, rotate(dqA, v3(c.normal)));
	slip = slip - dot(slip, normal) * normal;
	if (!(dot(slip, slip) <= maxSlip * maxSlip))
		slip = make_float3(0.f, 0.f, 0.f);
	if (!(fabsf(twist) <= maxTwist))
		twist = 0.f;
	return f4(slip, twist);
}

__global__ void storeImpulsesKernel(int n, const ContactConstraint* constraints, const b4_cuContact4Data* contacts,
									WarmImpulse* impulses, b4_cuInt2* sortData, int sortedSlots, const int* gCount,
									const b4_cuRigidBodyData* anchorBodies, const BodyState* anchorStates,
									WarmContact* anchorWarm, float maxSlip, float maxTwist)
{
	if (gCount)
		n = min(n, *gCount);
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n)
		return;
	const ContactConstraint& c = constraints[i];
	const int slot = sortedSlots ? contacts[i].m_unused1 : i;
	impulses[slot] = warmImpulseOf(c);
	if (anchorWarm)
		anchorWarm[slot].frictionImpulse = anchorAtEnd(c, anchorBodies, anchorStates, maxSlip, maxTwist);
	if (!sortedSlots)
		sortData[i] = b4_cuMakeInt2(c.bodyB, i);
}

//	Each contact's position in the determinism-sorted order, carried through the
//	batching in the otherwise unused field.
__global__ void stampSlotsKernel(int n, b4_cuContact4Data* contacts, const int* gCount)
{
	if (gCount)
		n = min(n, *gCount);
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < n)
		contacts[i].m_unused1 = i;
}

__global__ void rekeyByBodyAKernel(int n, const WarmContact* warm, b4_cuInt2* sortData, const int* gCount)
{
	if (gCount)
		n = min(n, *gCount);
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < n)
		sortData[i].x = warm[sortData[i].y].bodyA;
}

__global__ void gatherWarmKeysKernel(int n, const WarmContact* warm, const b4_cuInt2* sortData,
									 unsigned long long* keys, int* order, const int* gCount)
{
	if (gCount)
		n = min(n, *gCount);
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n)
		return;
	int index = sortData[i].y;
	keys[i] = ((unsigned long long)(unsigned)warm[index].bodyA << 32) | (unsigned)warm[index].bodyB;
	order[i] = index;
}

int blocksFor(int n) { return (n + kBodyBlock - 1) / kBodyBlock; }
#ifdef B4_CPU
//	the most bodies a pass over them goes over in a loop on the calling thread, not a launch (see prepareBodies)
const int kCpuSerialBodies = 4096;
#endif
//	(a pass over a list strides over its count, which only the device has)
int bodyBlocks(int n, const int* list) { return list ? b4_GridStrideBlocks(n, kBodyBlock) : blocksFor(n); }

}  // namespace

void prepareBodies(int numBodies, b4_cuRigidBodyData* bodies, b4_cuInertiaData* inertias, BodyState* states,
				   BodyMass* masses, const b4_cuFloat4* localAabbs, cudaStream_t stream, const int* list,
				   const int* gCount, const b4_BodyProperties* bodyProps)
{
#ifdef B4_CPU
	//	(the CPU engine: a few thousand bodies by a loop here, not a launch whose threads each cost a call and a copy
	//	of the arguments - most of a pass over a robot's scene, whose bodies are static or the robots' proxies)
	{
		const int count = list ? std::min(numBodies, *gCount) : numBodies;
		if (count <= kCpuSerialBodies)
		{
			for (int t = 0; t < count; ++t)
				prepareBody(list ? list[t] : t, bodies, inertias, states, masses, localAabbs, bodyProps);
			return;
		}
	}
#endif
#ifdef B4_CPU
	B4_CPU_THREAD_LIMIT(list && gCount ? std::min(numBodies, *gCount) : numBodies);
#endif
	if (numBodies > 0)
		B4_LAUNCH(prepareBodiesKernel, bodyBlocks(numBodies, list), kBodyBlock, 0, stream)(numBodies, bodies, inertias, states,
																					masses, localAabbs, list, gCount, bodyProps);
}

void prepareContacts(int numContacts, const b4_cuContact4Data* contacts, const b4_cuRigidBodyData* bodies,
					 const BodyState* states, const BodyMass* masses, ContactConstraint* constraints,
					 const WarmContact* prevWarm, const unsigned long long* prevKeys, const int* prevOrder,
					 const WarmImpulse* prevImpulses, int numPrev, WarmContact* nextWarm,
					 unsigned long long* nextKeys, bool sortedSlots, const Params& params, cudaStream_t stream,
					 const int* gNumContacts, const int* gNumPrev)
{
#ifdef B4_CPU
	B4_CPU_THREAD_LIMIT(gNumContacts ? std::min(numContacts, *gNumContacts) : numContacts);
#endif
	if (numContacts > 0)
		B4_LAUNCH(prepareContactsKernel, blocksFor(numContacts), kBodyBlock, 0, stream)(
			numContacts, contacts, bodies, states, masses, constraints, prevWarm, prevKeys, prevOrder, prevImpulses,
			numPrev, nextWarm, nextKeys, sortedSlots ? 1 : 0, params, gNumContacts, gNumPrev);
}

void stampSlots(int numContacts, b4_cuContact4Data* contacts, cudaStream_t stream, const int* gNumContacts)
{
#ifdef B4_CPU
	B4_CPU_THREAD_LIMIT(gNumContacts ? std::min(numContacts, *gNumContacts) : numContacts);
#endif
	if (numContacts > 0)
		B4_LAUNCH(stampSlotsKernel, blocksFor(numContacts), kBodyBlock, 0, stream)(numContacts, contacts, gNumContacts);
}

size_t buildWarmRefs(int capacity, const ContactConstraint* constraints, const int* gCount, const BodyMass* masses,
					 int numBodies, unsigned int* keysIn, unsigned int* keysOut, int* refsIn, int* refsOut,
					 b4_cuInt2* ranges, void* temp, size_t tempBytes, cudaStream_t stream)
{
	const int total = 2 * std::max(capacity, 0);
	const unsigned int sentinel = (unsigned int)std::max(numBodies, 0);
	int endBit = 1;
	while (endBit < 32 && (sentinel >> endBit) != 0)
		endBit++;
	size_t need = 0;
	cub::DeviceRadixSort::SortPairs(nullptr, need, keysIn, keysOut, refsIn, refsOut, std::max(total, 1), 0, endBit, stream);
	if (!temp || capacity <= 0 || numBodies <= 0)
		return need;
	B4_LAUNCH(warmRefKeysKernel, blocksFor(capacity), kBodyBlock, 0, stream)(capacity, constraints, gCount, masses,
																		 sentinel, keysIn, refsIn);
	cub::DeviceRadixSort::SortPairs(temp, tempBytes, keysIn, keysOut, refsIn, refsOut, total, 0, endBit, stream);
	cudaMemsetAsync(ranges, 0, (size_t)numBodies * sizeof(b4_cuInt2), stream);
	B4_LAUNCH(warmRangesKernel, blocksFor(total), kBodyBlock, 0, stream)(total, keysOut, sentinel, ranges);
	return need;
}

void integrateVelocitiesWarm(int numBodies, const b4_cuRigidBodyData* bodies, const BodyMass* masses, BodyState* states,
							 const Params& params, cudaStream_t stream, const ContactConstraint* constraints,
							 const int* refs, const b4_cuInt2* ranges)
{
	if (numBodies > 0)
		B4_LAUNCH(integrateVelocitiesWarmKernel, blocksFor(numBodies), kBodyBlock, 0, stream)(
			numBodies, bodies, masses, states, params, constraints, refs, ranges);
}

void integrateVelocities(int numBodies, const b4_cuRigidBodyData* bodies, const BodyMass* masses, BodyState* states,
						 const Params& params, cudaStream_t stream, const int* list, const int* gCount)
{
#ifdef B4_CPU
	//	(the CPU engine: a few thousand bodies by a loop here, not a launch whose threads each cost a call and a copy
	//	of the arguments - most of a pass over a robot's scene, whose bodies are static or the robots' proxies)
	{
		const int count = list ? std::min(numBodies, *gCount) : numBodies;
		if (count <= kCpuSerialBodies)
		{
			for (int t = 0; t < count; ++t)
				integrateVelocity(list ? list[t] : t, bodies, masses, states, params);
			return;
		}
	}
#endif
#ifdef B4_CPU
	B4_CPU_THREAD_LIMIT(list && gCount ? std::min(numBodies, *gCount) : numBodies);
#endif
	if (numBodies > 0)
		B4_LAUNCH(integrateVelocitiesKernel, bodyBlocks(numBodies, list), kBodyBlock, 0, stream)(numBodies, bodies, masses,
																						  states, params, list, gCount);
}

void integratePositions(int numBodies, const BodyMass* masses, BodyState* states, const Params& params,
						cudaStream_t stream, const int* list, const int* gCount)
{
#ifdef B4_CPU
	//	(the CPU engine: a few thousand bodies by a loop here, not a launch whose threads each cost a call and a copy
	//	of the arguments - most of a pass over a robot's scene, whose bodies are static or the robots' proxies)
	{
		const int count = list ? std::min(numBodies, *gCount) : numBodies;
		if (count <= kCpuSerialBodies)
		{
			for (int t = 0; t < count; ++t)
				integratePosition(list ? list[t] : t, masses, states, params);
			return;
		}
	}
#endif
#ifdef B4_CPU
	B4_CPU_THREAD_LIMIT(list && gCount ? std::min(numBodies, *gCount) : numBodies);
#endif
	if (numBodies > 0)
		B4_LAUNCH(integratePositionsKernel, bodyBlocks(numBodies, list), kBodyBlock, 0, stream)(numBodies, masses, states,
																						 params, list, gCount);
}

#ifndef B4_CPU
template <int V>
struct PassTag
{
	static constexpr int value = V;
};

__global__ __launch_bounds__(kSolveWidth) void solveAllSubStepsCoopKernel(
	int numBodies, const b4_cuRigidBodyData* bodies, const BodyMass* masses, BodyState* states,
	ContactConstraint* constraints, const unsigned int* gN, const unsigned int* gOffsets, const int* batchSizes,
	b4_cuInt4 gridCells, Params p, const int* list, const int* gListed, int subSteps, int pushIterations,
	int relaxIterations, int restitutionIterations, int numGroups)
{
	namespace cg = cooperative_groups;
	cg::grid_group gg = cg::this_grid();
	const int lIdx = threadIdx.x;
	const int blockId = blockIdx.x;
	const int numBlocks = gridDim.x;
	const int totalThreads = numBlocks * kSolveWidth;
	const int tid = blockId * kSolveWidth + lIdx;
	const int bodyN = bodyCount(numBodies, list, gListed);
	const bool grid2d = (gridCells.y == 1);
	const int numColours = numGroups > 0 ? 1 : (grid2d ? 4 : 8);
	const int cellsPerColour = numGroups > 0 ? numGroups : (gridCells.x * gridCells.y * gridCells.z) / numColours;
	const int xyQuarter = grid2d ? 1 : (gridCells.x * gridCells.y) / 4;
	const int xHalf = gridCells.x / 2;
	const int xyStride = gridCells.x * gridCells.y;

	auto runContactPass = [&](auto passTag) {
		constexpr int PassType = decltype(passTag)::value;
		for (int colour = 0; colour < numColours; ++colour)
		{
			const int cZ = grid2d ? ((colour & 2) >> 1) : ((colour & 4) >> 2);
			const int cY = grid2d ? 0 : ((colour & 2) >> 1);
			const int cX = (colour & 1);
			for (int wgIdx = blockId; wgIdx < cellsPerColour; wgIdx += numBlocks)
			{
				int cellIdx;
				if (numGroups > 0)
				{
					cellIdx = wgIdx;
				}
				else if (grid2d)
				{
					const int zIdx = (wgIdx / xHalf) * 2 + cZ;
					const int xIdx = (wgIdx % xHalf) * 2 + cX;
					cellIdx = xIdx + zIdx * gridCells.x;
				}
				else
				{
					const int zIdx = (wgIdx / xyQuarter) * 2 + cZ;
					const int remain = wgIdx % xyQuarter;
					const int yIdx = (remain / xHalf) * 2 + cY;
					const int xIdx = (remain % xHalf) * 2 + cX;
					cellIdx = xIdx + yIdx * gridCells.x + zIdx * xyStride;
				}
				const unsigned int cnt = gN[cellIdx];
				if (cnt == 0)
					continue;
				const int maxBatch = batchSizes[cellIdx];
				const int start = (int)gOffsets[cellIdx];
				const int end = start + (int)cnt;
				int idx = start + lIdx;
				for (int batch = 0; batch < maxBatch; ++batch)
				{
					for (; idx < end && constraints[idx].batch == batch; idx += kSolveWidth)
						solveManifold<PassType>(&constraints[idx], masses, states, p);
					__syncwarp();
				}
			}
			gg.sync();
		}
	};

	for (int sub = 0; sub < subSteps; ++sub)
	{
		for (int t = tid; t < bodyN; t += totalThreads)
			integrateVelocity(list ? list[t] : t, bodies, masses, states, p);
		gg.sync();
		runContactPass(PassTag<PASS_WARM_START>{});
		for (int it = 0; it < pushIterations; ++it)
			runContactPass(PassTag<PASS_PUSH>{});
		for (int t = tid; t < bodyN; t += totalThreads)
			integratePosition(list ? list[t] : t, masses, states, p);
		gg.sync();
		for (int it = 0; it < relaxIterations; ++it)
			runContactPass(PassTag<PASS_RELAX>{});
	}
	for (int it = 0; it < restitutionIterations; ++it)
		runContactPass(PassTag<PASS_RESTITUTION>{});
}
#endif

void solvePass(Pass pass, const BodyMass* masses, BodyState* states, ContactConstraint* constraints,
			   const unsigned int* cellCounts, const unsigned int* cellOffsets, const int* batchSizes, b4_cuInt4 grid,
			   const Params& params, cudaStream_t stream, int numGroups)
{
	const int numColours = (grid.y == 1) ? 4 : 8;
	const int groups = numGroups ? numGroups : grid.x * grid.y * grid.z / numColours;
	for (int colour = numGroups ? -1 : 0; colour < (numGroups ? 0 : numColours); ++colour)
	{
		switch (pass)
		{
			case PASS_WARM_START:
				B4_LAUNCH_COOP(solvePassKernel<PASS_WARM_START>, groups, kSolveWidth, 0, stream)(
					masses, states, constraints, cellCounts, cellOffsets, batchSizes, colour, grid, params);
				break;
			case PASS_PUSH:
				B4_LAUNCH_COOP(solvePassKernel<PASS_PUSH>, groups, kSolveWidth, 0, stream)(
					masses, states, constraints, cellCounts, cellOffsets, batchSizes, colour, grid, params);
				break;
			case PASS_RELAX:
				B4_LAUNCH_COOP(solvePassKernel<PASS_RELAX>, groups, kSolveWidth, 0, stream)(
					masses, states, constraints, cellCounts, cellOffsets, batchSizes, colour, grid, params);
				break;
			case PASS_RESTITUTION:
				B4_LAUNCH_COOP(solvePassKernel<PASS_RESTITUTION>, groups, kSolveWidth, 0, stream)(
					masses, states, constraints, cellCounts, cellOffsets, batchSizes, colour, grid, params);
				break;
		}
	}
}

bool solveAllSubStepsCoop(int numBodies, const b4_cuRigidBodyData* bodies, const BodyMass* masses, BodyState* states,
						  ContactConstraint* constraints, const unsigned int* cellCounts,
						  const unsigned int* cellOffsets, const int* batchSizes, b4_cuInt4 grid, const Params& params,
						  const int* list, const int* gListed, int subSteps, int pushIterations, int relaxIterations,
						  int restitutionIterations, cudaStream_t stream, int numGroups)
{
#ifdef B4_CPU
	(void)numBodies; (void)bodies; (void)masses; (void)states; (void)constraints; (void)cellCounts;
	(void)cellOffsets; (void)batchSizes; (void)grid; (void)params; (void)list; (void)gListed;
	(void)subSteps; (void)pushIterations; (void)relaxIterations; (void)restitutionIterations;
	(void)stream; (void)numGroups;
	return false;
#else
	//	Opt-in via B4_COOP_SOLVER=1: on Blackwell/RTX 5090, 112 software grid.sync() barriers across
	//	small 32-thread CTAs with 163 regs/thread run ~1.87x slower than hardware CUDA-graph dispatch
	//	of specialized per-pass kernels (1.62 ms vs 0.87 ms on ConvexVsMesh).
	static const bool enabled = std::getenv("B4_COOP_SOLVER") && std::atoi(std::getenv("B4_COOP_SOLVER")) != 0;
	if (!enabled || subSteps <= 0)
		return false;

	int dev = 0;
	if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64)
		return false;
	static int s_maxCoopBlocks[64] = {};
	static int s_probed[64] = {};
	if (!s_probed[dev])
	{
		int coopOk = 0, smCount = 0, maxBlocksPerSm = 0;
		cudaDeviceGetAttribute(&coopOk, cudaDevAttrCooperativeLaunch, dev);
		cudaDeviceGetAttribute(&smCount, cudaDevAttrMultiProcessorCount, dev);
		if (coopOk && smCount > 0 &&
			cudaOccupancyMaxActiveBlocksPerMultiprocessor(&maxBlocksPerSm, solveAllSubStepsCoopKernel, kSolveWidth,
														  0) == cudaSuccess)
		{
			s_maxCoopBlocks[dev] = maxBlocksPerSm * smCount;
		}
		s_probed[dev] = 1;
	}
	const int maxCoopBlocks = s_maxCoopBlocks[dev];
	if (maxCoopBlocks <= 0)
		return false;

	const int numColours = (grid.y == 1) ? 4 : 8;
	const int cellsPerColour = numGroups > 0 ? numGroups : (grid.x * grid.y * grid.z) / numColours;
	const int bodyBlocksNeeded = (numBodies + kSolveWidth - 1) / kSolveWidth;
	int launchBlocks = cellsPerColour > bodyBlocksNeeded ? cellsPerColour : bodyBlocksNeeded;
	if (launchBlocks < 1)
		launchBlocks = 1;
	if (launchBlocks > maxCoopBlocks)
		launchBlocks = maxCoopBlocks;

	void* args[] = {
		&numBodies, &bodies, &masses, &states, &constraints, &cellCounts, &cellOffsets, &batchSizes,
		&grid, const_cast<Params*>(&params), &list, &gListed, &subSteps, &pushIterations, &relaxIterations,
		&restitutionIterations, &numGroups};
	const cudaError_t err = cudaLaunchCooperativeKernel(
		reinterpret_cast<const void*>(solveAllSubStepsCoopKernel), dim3((unsigned int)launchBlocks),
		dim3((unsigned int)kSolveWidth), args, 0, stream);
	if (err != cudaSuccess)
	{
		cudaGetLastError();
		return false;
	}
	return true;
#endif
}

namespace
{
//	A colour's manifolds share no dynamic body: a thread each.
template <int PassType>
__global__ void solveColourKernel(const BodyMass* masses, BodyState* states, ContactConstraint* constraints, int first,
								  int count, Params p)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < count)
		solveManifold<PassType>(&constraints[first + i], masses, states, p);
}

//	The overflow, whose manifolds may share bodies: one thread, in order.
template <int PassType>
__global__ void solveInOrderKernel(const BodyMass* masses, BodyState* states, ContactConstraint* constraints, int first,
								   int count, Params p)
{
	for (int i = 0; i < count; ++i)
		solveManifold<PassType>(&constraints[first + i], masses, states, p);
}

template <int PassType>
void solveColours(const BodyMass* masses, BodyState* states, ContactConstraint* constraints, const int* colourOffsets,
				  int numColours, const Params& params, cudaStream_t stream)
{
	const int kColourBlock = 64;
	for (int c = 0; c < numColours; ++c)
	{
		const int first = colourOffsets[c], count = colourOffsets[c + 1] - first;
		if (count <= 0)
			continue;
		if (c < numColours - 1)
			B4_LAUNCH(solveColourKernel<PassType>, (count + kColourBlock - 1) / kColourBlock, kColourBlock, 0, stream)(
				masses, states, constraints, first, count, params);
		else
			B4_LAUNCH(solveInOrderKernel<PassType>, 1, 1, 0, stream)(masses, states, constraints, first, count, params);
	}
}
}  // namespace

#ifdef B4_CPU
namespace cpu
{
void integrateVelocities(int first, int last, const int* list, const b4_cuRigidBodyData* bodies, const BodyMass* masses,
						 BodyState* states, const Params& p)
{
	for (int t = first; t < last; t++)
		integrateVelocity(list ? list[t] : t, bodies, masses, states, p);
}

void integratePositions(int first, int last, const int* list, const BodyMass* masses, BodyState* states, const Params& p)
{
	for (int t = first; t < last; t++)
		integratePosition(list ? list[t] : t, masses, states, p);
}

void prepareBodies(int first, int last, const int* list, b4_cuRigidBodyData* bodies, b4_cuInertiaData* inertias,
				   BodyState* states, BodyMass* masses, const b4_cuFloat4* localAabbs, const b4_BodyProperties* bodyProps)
{
	for (int t = first; t < last; t++)
		prepareBody(list ? list[t] : t, bodies, inertias, states, masses, localAabbs, bodyProps);
}

void finalizeBodies(int first, int last, const int* list, b4_cuRigidBodyData* bodies, const BodyState* states,
					const b4_BodyProperties* bodyProps)
{
	for (int t = first; t < last; t++)
		finalizeBody(list ? list[t] : t, bodies, states, bodyProps);
}

void prepareManifold(int i, const b4_cuContact4Data* contacts, const b4_cuRigidBodyData* bodies, const BodyState* states,
					 const BodyMass* masses, const WarmContact* prevWarm, const unsigned long long* prevKeys,
					 const int* prevOrder, const WarmImpulse* prevImpulses, int numPrev, WarmContact* nextWarm,
					 unsigned long long* nextKeys, int sortedSlots, const Params& p, ContactConstraint& constraint)
{
	b4_cuda::pgsmanifold::prepareManifold(i, contacts, bodies, states, masses, prevWarm, prevKeys, prevOrder, prevImpulses,
										   numPrev, nextWarm, nextKeys, sortedSlots, p, constraint);
}

//	findWarmContact for keys that come in order: the search goes on from where the last one ended (*cursor, -1 at
//	first), widening its steps, then halves them (and the cursor moves on to where it ended).
int findWarmContactFrom(unsigned long long key, int childA, int childB, const WarmContact* warm,
						const unsigned long long* keys, int numPrev, int* cursor)
{
	int lo = *cursor < 0 ? 0 : min(*cursor, numPrev), hi = lo;
	if (lo > 0 && keys[lo - 1] >= key)
		lo = 0, hi = 0;  //	(not in order after all: from the start)
	for (int step = 1; hi < numPrev && keys[hi] < key; step *= 2)
	{
		lo = hi + 1;
		hi = min(numPrev, hi + step);
	}
	while (lo < hi)
	{
		const int mid = (lo + hi) >> 1;
		if (keys[mid] < key)
			lo = mid + 1;
		else
			hi = mid;
	}
	*cursor = lo;
	for (int j = lo; j < numPrev && keys[j] == key; ++j)
		if (warm[j].childA == childA && warm[j].childB == childB)
			return j;
	return -1;
}

int recycledContact(b4_cuContact4Data& c, const b4_cuRigidBodyData* bodies, const BodyMass* masses,
					const WarmContact* prevWarm, const unsigned long long* prevKeys, const int* prevOrder, int numPrev,
					const Params& p, int* cursor)
{
	if (numPrev <= 0 || p.recycleDistance <= 0.f || p.persistentContacts)
		return 0;
	const int a = abs(c.m_bodyAPtrAndSignBit), b = abs(c.m_bodyBPtrAndSignBit);
	if (p.collidableFlags &&
		((p.collidableFlags[bodies[a].m_collidableIdx] | p.collidableFlags[bodies[b].m_collidableIdx]) &
		 (B4_COLLIDABLE_NO_CONTACT_RECYCLING | B4_COLLIDABLE_DAT)))
		return 0;
	const int prev = cursor && !prevOrder
						 ? findWarmContactFrom(pairKey(c, 1), c.m_childIndexA, c.m_childIndexB, prevWarm, prevKeys, numPrev, cursor)
						 : findWarmContact(pairKey(c, 1), c.m_childIndexA, c.m_childIndexB, prevWarm, prevKeys, prevOrder, numPrev);
	if (prev < 0)
		return 0;
	const WarmContact& w = prevWarm[prev];
	const int pointCount = min(max((int)w.normal.w, 0), 4);
	const float3 posA = v3(bodies[a].m_pos), posB = v3(bodies[b].m_pos);
	const Quat qA = quat(bodies[a].m_quat), qB = quat(bodies[b].m_quat);
	if (pointCount <= 0 || !recycles(w, posA, qA, posB, qB, masses[a].invI[0].w, masses[b].invI[0].w, masses, a, b, p))
		return 0;
	//	The manifold prepareManifold will reuse: its points where the bodies carried the anchors, its separations as
	//	it updates them; on B, as the narrowphase reports them (the solver takes them half way between the surfaces).
	const float3 normal = v3(w.normal);
	const Quat dqA = mulQuat(qA, conjugate(quat(w.cachedQA)));
	const Quat dqB = mulQuat(qB, conjugate(quat(w.cachedQB)));
	const float3 dc = posB - posA;
	for (int k = 0; k < pointCount; ++k)
	{
		const float3 rA = rotate(dqA, v3(w.anchorA[k]));
		const float3 dp = dc + rotate(dqB, v3(w.anchorB[k])) - rA;
		const float s = w.anchorA[k].w + dot(dp, normal);
		c.m_worldPosB[k] = f4(posA + rA + (0.5f * s) * normal, s);
	}
	c.m_worldNormalOnB = f4(-normal, (float)pointCount);
	return prev + 1;
}

WarmImpulse warmImpulse(const ContactConstraint& c) { return warmImpulseOf(c); }

void exportJointBodies(int first, int last, int bodyA, int bodyB, const b4_cuRigidBodyData* bodies,
					   const BodyState* states, b4_cuRigidBodyData* jointBodies, bool beginSubstep)
{
	for (int t = first; t < last; t++)
		exportJointBody(bodyA >= 0 ? (t == 0 ? bodyA : bodyB) : t, bodies, states, jointBodies, beginSubstep);
}

void importJointVelocities(int first, int last, int bodyA, int bodyB, const b4_cuRigidBodyData* jointBodies,
						   BodyState* states)
{
	for (int t = first; t < last; t++)
		importJointVelocity(bodyA >= 0 ? (t == 0 ? bodyA : bodyB) : t, jointBodies, states);
}

void solveManifolds(Pass pass, int first, int last, const BodyMass* masses, BodyState* states,
					ContactConstraint* constraints, const Params& p)
{
	for (int i = first; i < last; i++)
		switch (pass)
		{
			case PASS_WARM_START:
				solveManifold<PASS_WARM_START>(&constraints[i], masses, states, p);
				break;
			case PASS_PUSH:
				solveManifold<PASS_PUSH>(&constraints[i], masses, states, p);
				break;
			case PASS_RELAX:
				solveManifold<PASS_RELAX>(&constraints[i], masses, states, p);
				break;
			case PASS_RESTITUTION:
				solveManifold<PASS_RESTITUTION>(&constraints[i], masses, states, p);
				break;
			default:
				break;
		}
}
}  // namespace cpu
#endif

void solvePassColoured(Pass pass, const BodyMass* masses, BodyState* states, ContactConstraint* constraints,
					   const int* colourOffsets, int numColours, const Params& params, cudaStream_t stream)
{
	switch (pass)
	{
		case PASS_WARM_START:
			solveColours<PASS_WARM_START>(masses, states, constraints, colourOffsets, numColours, params, stream);
			break;
		case PASS_PUSH:
			solveColours<PASS_PUSH>(masses, states, constraints, colourOffsets, numColours, params, stream);
			break;
		case PASS_RELAX:
			solveColours<PASS_RELAX>(masses, states, constraints, colourOffsets, numColours, params, stream);
			break;
		case PASS_RESTITUTION:
			solveColours<PASS_RESTITUTION>(masses, states, constraints, colourOffsets, numColours, params, stream);
			break;
		default:
			break;
	}
}

namespace
{
__global__ void initColouringKernel(int numContacts, const b4_cuContact4Data* contactsIn, const int* gNumContacts,
									int numBodies, int staticIdx, unsigned int numColours, unsigned int* keysIn,
									int* valsIn)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= numContacts)
		return;
	const int count = gNumContacts ? min(*gNumContacts, numContacts) : numContacts;
	valsIn[i] = i;
	if (i >= count)
	{
		keysIn[i] = numColours + 1u;
		return;
	}
	const int aS = contactsIn[i].m_bodyAPtrAndSignBit;
	const int bS = contactsIn[i].m_bodyBPtrAndSignBit;
	const bool aDyn = aS >= 0 && aS != staticIdx && aS < numBodies;
	const bool bDyn = bS >= 0 && bS != staticIdx && bS < numBodies && bS != aS;
	//	Static-static contacts (degenerate) cannot race with any dynamic body -> colour 0.
	keysIn[i] = (!aDyn && !bDyn) ? 0u : numColours;
}

__global__ void colourProposeKernel(int numContacts, const b4_cuContact4Data* contactsIn, const int* gNumContacts,
									int numBodies, int staticIdx, unsigned int uncoloured, const unsigned int* keysIn,
									unsigned int* bodyWinner)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	const int count = gNumContacts ? min(*gNumContacts, numContacts) : numContacts;
	if (i >= count || keysIn[i] != uncoloured)
		return;
	const int aS = contactsIn[i].m_bodyAPtrAndSignBit;
	const int bS = contactsIn[i].m_bodyBPtrAndSignBit;
	const bool aDyn = aS >= 0 && aS != staticIdx && aS < numBodies;
	const bool bDyn = bS >= 0 && bS != staticIdx && bS < numBodies && bS != aS;
	if (aDyn)
		atomicMin(&bodyWinner[aS], (unsigned int)i);
	if (bDyn)
		atomicMin(&bodyWinner[bS], (unsigned int)i);
}

__global__ void colourAcceptKernel(int numContacts, const b4_cuContact4Data* contactsIn, const int* gNumContacts,
								   int numBodies, int staticIdx, unsigned int colour, unsigned int uncoloured,
								   unsigned int* keysIn, unsigned int* bodyWinner)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	const int count = gNumContacts ? min(*gNumContacts, numContacts) : numContacts;
	if (i >= count || keysIn[i] != uncoloured)
		return;
	const int aS = contactsIn[i].m_bodyAPtrAndSignBit;
	const int bS = contactsIn[i].m_bodyBPtrAndSignBit;
	const bool aDyn = aS >= 0 && aS != staticIdx && aS < numBodies;
	const bool bDyn = bS >= 0 && bS != staticIdx && bS < numBodies && bS != aS;
	const bool wonA = !aDyn || bodyWinner[aS] == (unsigned int)i;
	const bool wonB = !bDyn || bodyWinner[bS] == (unsigned int)i;
	//	Only the unique minimum-index thread that won bodyWinner[body] resets it to 0xffffffffu,
	//	so no memset is needed between colour rounds and no other thread races on the reset.
	if (aDyn && wonA)
		bodyWinner[aS] = 0xffffffffu;
	if (bDyn && wonB)
		bodyWinner[bS] = 0xffffffffu;
	if (wonA && wonB)
		keysIn[i] = colour;
}

__global__ void findColourOffsetsKernel(int numContacts, const int* gNumContacts, const unsigned int* keysOut,
										int numColours, int* colourOffsets, int* maxUsedColourOut)
{
	const int c = threadIdx.x;
	const int count = gNumContacts ? min(*gNumContacts, numContacts) : numContacts;
	if (c <= numColours + 1)
	{
		if (c == 0 || count == 0)
		{
			colourOffsets[c] = 0;
		}
		else if (c == numColours + 1)
		{
			colourOffsets[c] = count;
		}
		else
		{
			int lo = 0, hi = count;
			while (lo < hi)
			{
				const int mid = (lo + hi) >> 1;
				if (keysOut[mid] < (unsigned int)c)
					lo = mid + 1;
				else
					hi = mid;
			}
			colourOffsets[c] = lo;
		}
	}
	__syncthreads();
	if (c == 0 && maxUsedColourOut)
	{
		int used = 0;
		for (int k = 0; k < numColours; ++k)
		{
			if (colourOffsets[k + 1] > colourOffsets[k])
				used = k + 1;
		}
		//	If overflow is non-empty, signal numColours + 1 so caller can grow activeColours up to kGpuMaxColours.
		if (colourOffsets[numColours + 1] > colourOffsets[numColours])
			used = numColours + 1;
		*maxUsedColourOut = used;
	}
}

__global__ void gatherColouredContactsKernel(int numContacts, const int* gNumContacts,
											 const b4_cuContact4Data* contactsIn, const int* valsOut,
											 b4_cuContact4Data* contactsOut)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	const int count = gNumContacts ? min(*gNumContacts, numContacts) : numContacts;
	if (i >= count)
		return;
	contactsOut[i] = contactsIn[valsOut[i]];
}

template <int PassType>
__global__ void solveColourDeviceKernel(const BodyMass* masses, BodyState* states, ContactConstraint* constraints,
										const int* colourOffsets, int colour, Params p)
{
	const int first = colourOffsets[colour];
	const int count = colourOffsets[colour + 1] - first;
	const int stride = gridDim.x * blockDim.x;
	for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride)
		solveManifold<PassType>(&constraints[first + i], masses, states, p);
}

template <int PassType>
__global__ void solveInOrderDeviceKernel(const BodyMass* masses, BodyState* states, ContactConstraint* constraints,
										 const int* colourOffsets, int firstColour, int endColour, Params p)
{
	const int first = colourOffsets[firstColour];
	const int end = colourOffsets[endColour];
	for (int i = first; i < end; ++i)
		solveManifold<PassType>(&constraints[i], masses, states, p);
}

template <int PassType>
void solveColoursDeviceImpl(const BodyMass* masses, BodyState* states, ContactConstraint* constraints,
							const int* colourOffsetsGpu, int activeColours, int totalColours, int maxContacts,
							int numBodies, const Params& params, cudaStream_t stream)
{
	const int kColourBlock = 64;
	const int maxPerColour = maxContacts < numBodies ? maxContacts : numBodies;
	const int blocks = maxPerColour > 0 ? (maxPerColour + kColourBlock - 1) / kColourBlock : 1;
	for (int c = 0; c < activeColours; ++c)
		B4_LAUNCH(solveColourDeviceKernel<PassType>, blocks, kColourBlock, 0, stream)(
			masses, states, constraints, colourOffsetsGpu, c, params);
	B4_LAUNCH(solveInOrderDeviceKernel<PassType>, 1, 1, 0, stream)(
		masses, states, constraints, colourOffsetsGpu, activeColours, totalColours + 1, params);
}
}  // namespace

size_t colourContactsGpu(int numContacts, const b4_cuContact4Data* contactsIn, b4_cuContact4Data* contactsOut,
						 const int* gNumContacts, int numBodies, int staticIdx, int numColours,
						 unsigned int* bodyWinner, unsigned int* keysIn, unsigned int* keysOut, int* valsIn,
						 int* valsOut, int* colourOffsets, int* maxUsedColourOut, void* sortTemp,
						 size_t sortTempBytes, cudaStream_t stream)
{
	if (numContacts <= 0)
		return 0;
	if (numColours > kGpuMaxColours)
		numColours = kGpuMaxColours;
	if (!sortTemp)
	{
		size_t need = 0;
		cub::DeviceRadixSort::SortPairs(nullptr, need, keysIn, keysOut, valsIn, valsOut, numContacts, 0, 5, stream);
		return need > 0 ? need : 1;
	}
	const int kBlock = 128;
	const int blocks = (numContacts + kBlock - 1) / kBlock;
	B4_LAUNCH(initColouringKernel, blocks, kBlock, 0, stream)(
		numContacts, contactsIn, gNumContacts, numBodies, staticIdx, (unsigned int)numColours, keysIn, valsIn);
	if (numBodies > 0)
		cudaMemsetAsync(bodyWinner, 0xff, (size_t)numBodies * sizeof(unsigned int), stream);
	for (int c = 0; c < numColours; ++c)
	{
		B4_LAUNCH(colourProposeKernel, blocks, kBlock, 0, stream)(
			numContacts, contactsIn, gNumContacts, numBodies, staticIdx, (unsigned int)numColours, keysIn, bodyWinner);
		B4_LAUNCH(colourAcceptKernel, blocks, kBlock, 0, stream)(
			numContacts, contactsIn, gNumContacts, numBodies, staticIdx, (unsigned int)c, (unsigned int)numColours,
			keysIn, bodyWinner);
	}
	cub::DeviceRadixSort::SortPairs(sortTemp, sortTempBytes, keysIn, keysOut, valsIn, valsOut, numContacts, 0, 5,
									stream);
	B4_LAUNCH_COOP(findColourOffsetsKernel, 1, 32, 0, stream)(
		numContacts, gNumContacts, keysOut, numColours, colourOffsets, maxUsedColourOut);
	B4_LAUNCH(gatherColouredContactsKernel, blocks, kBlock, 0, stream)(
		numContacts, gNumContacts, contactsIn, valsOut, contactsOut);
	return sortTempBytes;
}

void solvePassColouredDevice(Pass pass, const BodyMass* masses, BodyState* states, ContactConstraint* constraints,
							 const int* colourOffsetsGpu, int activeColours, int totalColours, int maxContacts,
							 int numBodies, const Params& params, cudaStream_t stream)
{
	switch (pass)
	{
		case PASS_WARM_START:
			solveColoursDeviceImpl<PASS_WARM_START>(masses, states, constraints, colourOffsetsGpu, activeColours,
													totalColours, maxContacts, numBodies, params, stream);
			break;
		case PASS_PUSH:
			solveColoursDeviceImpl<PASS_PUSH>(masses, states, constraints, colourOffsetsGpu, activeColours,
											  totalColours, maxContacts, numBodies, params, stream);
			break;
		case PASS_RELAX:
			solveColoursDeviceImpl<PASS_RELAX>(masses, states, constraints, colourOffsetsGpu, activeColours,
											   totalColours, maxContacts, numBodies, params, stream);
			break;
		case PASS_RESTITUTION:
			solveColoursDeviceImpl<PASS_RESTITUTION>(masses, states, constraints, colourOffsetsGpu, activeColours,
													 totalColours, maxContacts, numBodies, params, stream);
			break;
		default:
			break;
	}
}

void storeImpulses(int numContacts, const ContactConstraint* constraints, const b4_cuContact4Data* contacts,
				   WarmImpulse* impulses, b4_cuInt2* sortData, bool sortedSlots, cudaStream_t stream,
				   const int* gNumContacts, const b4_cuRigidBodyData* anchorBodies, const BodyState* anchorStates,
				   WarmContact* anchorWarm, float maxSlip, float maxTwist)
{
#ifdef B4_CPU
	B4_CPU_THREAD_LIMIT(gNumContacts ? std::min(numContacts, *gNumContacts) : numContacts);
#endif
	if (numContacts > 0)
		B4_LAUNCH(storeImpulsesKernel, blocksFor(numContacts), kBodyBlock, 0, stream)(
			numContacts, constraints, contacts, impulses, sortData, sortedSlots ? 1 : 0, gNumContacts, anchorBodies,
			anchorStates, anchorBodies && anchorStates ? anchorWarm : nullptr, maxSlip, maxTwist);
}

//	Cached manifolds that involve a flagged body (flags: one per pipeline body, nonzero = clear): childA becomes
//	kClearedChild, which no contact has (child indices are -1 or more), so findWarmContact - the only way the next
//	step reaches this cache, for warm starting, recycling and persistent manifolds alike - never returns them; the key
//	table stays valid. Impulses are zeroed as well.
__global__ void clearBodyWarmKernel(int n, const int* gCount, WarmContact* warm, WarmImpulse* impulses, int numBodies,
									const int* flags)
{
	if (gCount)
		n = min(n, *gCount);
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n)
		return;
	WarmContact& w = warm[i];
	const bool a = w.bodyA >= 0 && w.bodyA < numBodies && flags[w.bodyA] != 0;
	const bool b = w.bodyB >= 0 && w.bodyB < numBodies && flags[w.bodyB] != 0;
	if (!a && !b)
		return;
	w.childA = kClearedChild;
	impulses[i].normal = b4_cuMakeFloat4(0.f, 0.f, 0.f, 0.f);
	impulses[i].friction = b4_cuMakeFloat4(0.f, 0.f, 0.f, 0.f);
}

void clearBodyWarm(int capacity, const int* gCount, WarmContact* warm, WarmImpulse* impulses, int numBodies,
				   const int* flags, cudaStream_t stream)
{
	if (capacity > 0)
		B4_LAUNCH(clearBodyWarmKernel, blocksFor(capacity), kBodyBlock, 0, stream)(capacity, gCount, warm, impulses, numBodies,
																			flags);
}

//	Per body: 1 if it is a link of a flagged copy of the robot group (copies = instances firstInstance ..), else 0.
__global__ void robotFlagsToBodiesKernel(int numBodies, const b4_cuInt2* bodyLinks, int firstInstance, int numCopies,
										 const int* copyFlags, int* bodyFlags)
{
	const int b = blockIdx.x * blockDim.x + threadIdx.x;
	if (b >= numBodies)
		return;
	const int copy = bodyLinks[b].x - firstInstance;
	bodyFlags[b] = (copy >= 0 && copy < numCopies && copyFlags[copy] != 0) ? 1 : 0;
}

void robotFlagsToBodies(int numBodies, const b4_cuInt2* bodyLinks, int firstInstance, int numCopies, const int* copyFlags,
						int* bodyFlags, cudaStream_t stream)
{
	if (numBodies > 0)
		B4_LAUNCH(robotFlagsToBodiesKernel, blocksFor(numBodies), kBodyBlock, 0, stream)(numBodies, bodyLinks, firstInstance,
																				  numCopies, copyFlags, bodyFlags);
}

void rekeyByBodyA(int numContacts, const WarmContact* warm, b4_cuInt2* sortData, cudaStream_t stream,
				  const int* gNumContacts)
{
	if (numContacts > 0)
		B4_LAUNCH(rekeyByBodyAKernel, blocksFor(numContacts), kBodyBlock, 0, stream)(numContacts, warm, sortData,
																			  gNumContacts);
}

void gatherWarmKeys(int numContacts, const WarmContact* warm, const b4_cuInt2* sortData, unsigned long long* keys,
					int* order, cudaStream_t stream, const int* gNumContacts)
{
	if (numContacts > 0)
		B4_LAUNCH(gatherWarmKeysKernel, blocksFor(numContacts), kBodyBlock, 0, stream)(numContacts, warm, sortData, keys,
																				order, gNumContacts);
}

__global__ void accumulateNormalImpulsesKernel(int n, ContactConstraint* constraints, const int* gCount)
{
	if (gCount)
		n = min(n, *gCount);
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n) return;
	constraints[i].totalNormalImpulse += constraints[i].normalImpulse;
}

void accumulateNormalImpulses(int numContacts, ContactConstraint* constraints, cudaStream_t stream,
							  const int* gNumContacts)
{
	if (numContacts)
		B4_LAUNCH(accumulateNormalImpulsesKernel, blocksFor(numContacts), kBodyBlock, 0, stream)(numContacts, constraints,
																						  gNumContacts);
}

__global__ void accumulateStepImpulsesKernel(int n, const ContactConstraint* constraints,
											 const b4_cuContact4Data* contacts, int sortedSlots, WarmImpulse* out,
											 const int* gCount)
{
	if (gCount)
		n = min(n, *gCount);
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n)
		return;
	const ContactConstraint& c = constraints[i];
	const int slot = sortedSlots ? contacts[i].m_unused1 : i;
	WarmImpulse w = out[slot];
	w.normal += c.normalImpulse;
	const float3 friction = v3(w.friction) + c.friction.x * v3(c.tangent1) + c.friction.y * v3(c.tangent2);
	w.friction = f4(friction, w.friction.w + c.centerA.w);
	out[slot] = w;
}

void accumulateStepImpulses(int numContacts, const ContactConstraint* constraints, const b4_cuContact4Data* contacts,
							bool sortedSlots, WarmImpulse* out, cudaStream_t stream, const int* gNumContacts)
{
	if (numContacts)
		B4_LAUNCH(accumulateStepImpulsesKernel, blocksFor(numContacts), kBodyBlock, 0, stream)(
			numContacts, constraints, contacts, sortedSlots ? 1 : 0, out, gNumContacts);
}

void finalizeBodies(int numBodies, b4_cuRigidBodyData* bodies, const BodyState* states, cudaStream_t stream,
					const int* list, const int* gCount, const b4_BodyProperties* bodyProps)
{
#ifdef B4_CPU
	//	(the CPU engine: a few thousand bodies by a loop here, not a launch whose threads each cost a call and a copy
	//	of the arguments - most of a pass over a robot's scene, whose bodies are static or the robots' proxies)
	{
		const int count = list ? std::min(numBodies, *gCount) : numBodies;
		if (count <= kCpuSerialBodies)
		{
			for (int t = 0; t < count; ++t)
				finalizeBody(list ? list[t] : t, bodies, states, bodyProps);
			return;
		}
	}
#endif
#ifdef B4_CPU
	B4_CPU_THREAD_LIMIT(list && gCount ? std::min(numBodies, *gCount) : numBodies);
#endif
	if (numBodies > 0)
		B4_LAUNCH(finalizeBodiesKernel, bodyBlocks(numBodies, list), kBodyBlock, 0, stream)(numBodies, bodies, states, list,
																					 gCount, bodyProps);
}

void exportJointBodies(int numBodies, const b4_cuRigidBodyData* bodies, const BodyState* states,
					   b4_cuRigidBodyData* jointBodies, bool beginSubstep, cudaStream_t stream, int bodyA, int bodyB)
{
	if (bodyA >= 0) numBodies = 2;
	if (numBodies)
		B4_LAUNCH(exportJointBodiesKernel, blocksFor(numBodies), kBodyBlock, 0, stream)(numBodies, bodies, states, jointBodies, beginSubstep, bodyA, bodyB);
}

void importJointVelocities(int numBodies, const b4_cuRigidBodyData* jointBodies, BodyState* states, cudaStream_t stream, int bodyA, int bodyB)
{
	if (bodyA >= 0) numBodies = 2;
	if (numBodies)
		B4_LAUNCH(importJointVelocitiesKernel, blocksFor(numBodies), kBodyBlock, 0, stream)(numBodies, jointBodies, states, bodyA, bodyB);
}

// --- manifold reduction per body pair (Settings::maxManifoldsPerPair) ---------------------------------------------
//
//	A body pair with more manifolds than the threshold - a compound's child pairs, a thousand for two nested plates -
//	is solved as one manifold per normal direction instead: its manifolds are grouped by their normal's cell in a
//	cube map in body A's frame (`cells` x `cells` a face: 4, ~22 degrees, 8, ~11; the groups stay as the pair
//	moves together). A group's manifold has its deepest point's normal (by the separation predicted at the step's
//	end, s + h ds/dt, so a point about to be hit outranks a nearer one at rest), and four points: of those within
//	kReduceBand of the deepest, the extremes both ways along two tangents fixed in body A's frame - the area the
//	group supports, by the same hull vertices from step to step, which warm starting needs. Each point's separation
//	is measured along the group's normal. Its child indices are kReduceChild | its cell, so warm starting and
//	recycling find it again next step. The solver gets the reduced manifolds, in the contacts' order (by body pair);
//	the narrowphase's contacts stay as they are (DAT, readouts). Every choice is by a key with the point's index in
//	the low word: the same on every run. Its points push as the group's support points they stand for (the push
//	weight, support / points, in m_unused2): four points are a far softer spring than hundreds.
namespace
{
const int kReduceMaxCells = 8;  //	a cube map face's cells per side, at most (4: ~22 degrees, 8: ~11)
const int kReduceGroups = 6 * kReduceMaxCells * kReduceMaxCells;
const int kReduceBlock = 128;
const int kReduceBlocks = 128;  //	blocks striding over the pairs to reduce
const int kReduceChild = 0x40000000;
const unsigned long long kNoKey = ~0ull;
constexpr float kReduceBand = 0.001f;  //	[m] a group's points this far above its deepest are its support

__device__ __forceinline__ int normalCell(float3 n, int cells)
{
	const float ax = fabsf(n.x), ay = fabsf(n.y), az = fabsf(n.z);
	int face;
	float u, v, m;
	if (ax >= ay && ax >= az) { face = n.x > 0.f ? 0 : 1; m = ax; u = n.y; v = n.z; }
	else if (ay >= az) { face = n.y > 0.f ? 2 : 3; m = ay; u = n.z; v = n.x; }
	else { face = n.z > 0.f ? 4 : 5; m = az; u = n.x; v = n.y; }
	const float s = m > 0.f ? 1.f / m : 0.f;
	const int iu = min(cells - 1, max(0, (int)((u * s + 1.f) * 0.5f * cells)));
	const int iv = min(cells - 1, max(0, (int)((v * s + 1.f) * 0.5f * cells)));
	return (face * cells + iu) * cells + iv;
}

//	a float's bits, in its order as unsigned
__device__ __forceinline__ unsigned orderedBits(float f)
{
	const unsigned u = __float_as_uint(f);
	return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ bool samePair(const b4_cuContact4Data& a, const b4_cuContact4Data& b)
{
	return a.m_bodyAPtrAndSignBit == b.m_bodyAPtrAndSignBit && a.m_bodyBPtrAndSignBit == b.m_bodyBPtrAndSignBit;
}

__device__ __forceinline__ int bodyIndex(int field) { return abs(field); }

//	Every contact goes on as itself (outCount 1), except the pairs with more than `threshold` manifolds: their first
//	contacts are listed for reduceGroupsKernel (the contacts are sorted by body pair). A pair with a body whose shape
//	has B4_COLLIDABLE_NO_MANIFOLD_REDUCTION keeps its manifolds, however many.
__global__ void reduceMarkKernel(int capacity, const b4_cuContact4Data* contacts, const int* gCount, int threshold,
								 const b4_cuRigidBodyData* bodies, const int* collidableFlags, int* outCount,
								 int* reducedAt, int* bigStarts, int* numBig)
{
	const int n = gCount ? min(capacity, *gCount) : capacity;
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= capacity)
		return;
	reducedAt[i] = 0;
	outCount[i] = i < n ? 1 : 0;
	if (i < n && (i == 0 || !samePair(contacts[i], contacts[i - 1])) && i + threshold < n &&
		samePair(contacts[i + threshold], contacts[i]) &&
		!(collidableFlags &&
		  ((collidableFlags[bodies[bodyIndex(contacts[i].m_bodyAPtrAndSignBit)].m_collidableIdx] |
			collidableFlags[bodies[bodyIndex(contacts[i].m_bodyBPtrAndSignBit)].m_collidableIdx]) &
		   B4_COLLIDABLE_NO_MANIFOLD_REDUCTION)))
		bigStarts[atomicAdd(numBig, 1)] = i;
}

//	The inverse of orderedBits
__device__ __forceinline__ float fromOrderedBits(unsigned u)
{
	return __uint_as_float((u & 0x80000000u) ? (u & 0x7fffffffu) : ~u);
}

//	The tangents of a cell's face in body A's frame (as normalCell takes u and v), in the world, square to n
__device__ __forceinline__ void cellTangents(int g, int cells, Quat qA, float3 n, float3& u, float3& v)
{
	const int face = g / (cells * cells);
	const int axis = face / 2;
	const float3 local = axis == 0 ? make_float3(0.f, 1.f, 0.f) : axis == 1 ? make_float3(0.f, 0.f, 1.f) : make_float3(1.f, 0.f, 0.f);
	u = rotate(qA, local);
	u = normalize3(u - dot(u, n) * n);
	v = cross(n, u);
}

//	A point's separation predicted at the step's end (the normal on B points to A: ds/dt = v_rel . n)
__device__ __forceinline__ float predictedSeparation(const b4_cuFloat4& point, float3 nB, float3 posA, float3 vA,
													 float3 wA, float3 posB, float3 vB, float3 wB, float h)
{
	const float3 pB = v3(point);
	const float3 pA = pB + point.w * nB;
	const float3 rel = (vA + cross(wA, pA - posA)) - (vB + cross(wB, pB - posB));
	return point.w + h * dot(rel, nB);
}

//	A block per pair to reduce: its manifolds [s, e) become one per normal group, written to scratch[s, s + groups).
//	A group's four points: of its points within kReduceBand of its deepest (at the step's end), the extremes along
//	two tangents fixed in body A's frame, both ways - the same hull vertices from step to step while the pair rests,
//	so warm starting finds them again (Bullet's GPU reduction takes its tangents from the first point instead).
__global__ void reduceGroupsKernel(int capacity, const b4_cuContact4Data* contacts, const int* gCount,
								   const b4_cuRigidBodyData* bodies, float h, int cells, int* outCount, int* reducedAt,
								   const int* bigStarts, const int* numBig, b4_cuContact4Data* scratch)
{
	__shared__ unsigned long long key[5][kReduceGroups];  //	the deepest; the extremes along +u, -u, +v, -v
	__shared__ float3 groupNormal[kReduceGroups], tanU[kReduceGroups], tanV[kReduceGroups];
	__shared__ float band[kReduceGroups];
	__shared__ int sEnd, sRank[kReduceGroups], sGroups, support[kReduceGroups];
	const int n = gCount ? min(capacity, *gCount) : capacity;
	const int tid = threadIdx.x;
	const int groupsUsed = 6 * cells * cells;
	for (int big = blockIdx.x; big < *numBig; big += gridDim.x)
	{
		const int s = bigStarts[big];
		const b4_cuContact4Data& first = contacts[s];
		//	the pair's end: the first contact of another pair
		if (tid == 0)
			sEnd = n;
		__syncthreads();
		for (int base = s + 1; base < n; base += blockDim.x)
		{
			const int j = base + tid;
			if (j < n && !samePair(contacts[j], first))
				atomicMin(&sEnd, j);
			__syncthreads();
			const bool found = sEnd < n;
			__syncthreads();
			if (found)
				break;
		}
		const int e = sEnd;
		for (int i = s + tid; i < e; i += blockDim.x)
			outCount[i] = 0;
		for (int g = tid; g < groupsUsed; g += blockDim.x)
		{
			key[0][g] = kNoKey;
			key[1][g] = key[2][g] = key[3][g] = key[4][g] = 0;
			support[g] = 0;
		}
		const b4_cuRigidBodyData& A = bodies[bodyIndex(first.m_bodyAPtrAndSignBit)];
		const b4_cuRigidBodyData& B = bodies[bodyIndex(first.m_bodyBPtrAndSignBit)];
		const Quat qA = quat(A.m_quat);
		const float3 posA = v3(A.m_pos), posB = v3(B.m_pos);
		const float3 vA = v3(A.m_linVel), wA = v3(A.m_angVel), vB = v3(B.m_linVel), wB = v3(B.m_angVel);
		__syncthreads();

		//	1. per group, the deepest point at the step's end
		for (int m = s + tid; m < e; m += blockDim.x)
		{
			const b4_cuContact4Data& c = contacts[m];
			const float3 nB = v3(c.m_worldNormalOnB);
			const int g = normalCell(invRotate(qA, nB), cells);
			const int points = min(max((int)c.m_worldNormalOnB.w, 0), 4);
			for (int k = 0; k < points; ++k)
			{
				const float p = predictedSeparation(c.m_worldPosB[k], nB, posA, vA, wA, posB, vB, wB, h);
				atomicMin(&key[0][g], ((unsigned long long)orderedBits(p) << 32) | (unsigned)((m - s) * 4 + k));
			}
		}
		__syncthreads();
		for (int g = tid; g < groupsUsed; g += blockDim.x)
			if (key[0][g] != kNoKey)
			{
				const unsigned idx = (unsigned)key[0][g];
				const float3 n0 = v3(contacts[s + idx / 4].m_worldNormalOnB);
				groupNormal[g] = n0;
				band[g] = fromOrderedBits((unsigned)(key[0][g] >> 32)) + kReduceBand;
				float3 u, v;
				cellTangents(g, cells, qA, n0, u, v);
				tanU[g] = u;
				tanV[g] = v;
			}
		__syncthreads();

		//	2. the extremes along +u, -u, +v, -v of the points within the band
		for (int m = s + tid; m < e; m += blockDim.x)
		{
			const b4_cuContact4Data& c = contacts[m];
			const float3 nB = v3(c.m_worldNormalOnB);
			const int g = normalCell(invRotate(qA, nB), cells);
			const int points = min(max((int)c.m_worldNormalOnB.w, 0), 4);
			for (int k = 0; k < points; ++k)
			{
				if (predictedSeparation(c.m_worldPosB[k], nB, posA, vA, wA, posB, vB, wB, h) > band[g])
					continue;
				const float3 p = v3(c.m_worldPosB[k]);
				const float du = dot(p, tanU[g]), dv = dot(p, tanV[g]);
				const unsigned idx = (unsigned)((m - s) * 4 + k);
				atomicAdd(&support[g], 1);
				atomicMax(&key[1][g], ((unsigned long long)orderedBits(du) << 32) | idx);
				atomicMax(&key[2][g], ((unsigned long long)orderedBits(-du) << 32) | idx);
				atomicMax(&key[3][g], ((unsigned long long)orderedBits(dv) << 32) | idx);
				atomicMax(&key[4][g], ((unsigned long long)orderedBits(-dv) << 32) | idx);
			}
		}
		__syncthreads();

		//	the groups in cell order, each a manifold in scratch
		if (tid == 0)
		{
			int groups = 0;
			for (int g = 0; g < groupsUsed; ++g)
				sRank[g] = key[0][g] != kNoKey ? groups++ : -1;
			sGroups = groups;
		}
		__syncthreads();
		for (int g = tid; g < groupsUsed; g += blockDim.x)
		{
			if (sRank[g] < 0)
				continue;
			const unsigned deepest = (unsigned)key[0][g];
			b4_cuContact4Data out = contacts[s + deepest / 4];
			const float3 n0 = groupNormal[g];
			unsigned taken[4];
			int count = 0;
			for (int x = 1; x <= 4; ++x)
			{
				const unsigned idx = (unsigned)key[x][g];
				bool again = false;
				for (int t = 0; t < count; ++t)
					again |= taken[t] == idx;
				if (again)
					continue;
				taken[count] = idx;
				const b4_cuContact4Data& c = contacts[s + idx / 4];
				const b4_cuFloat4 p = c.m_worldPosB[idx % 4];
				out.m_worldPosB[count++] = f4(v3(p), p.w * dot(v3(c.m_worldNormalOnB), n0));
			}
			//	Keep the group's deepest point whenever it is an actual geometric penetration strictly deeper than all
			//	4 spatial extremes, so a localized rim or edge overlap is never evicted by wider, shallower points
			//	within kReduceBand (while resting non-penetrating stacks keep all 4 stable rim corners untouched).
			bool hasDeepest = false;
			int shallowest = 0;
			float minSep = 1.0e30f;
			float maxSep = -1.0e30f;
			for (int t = 0; t < count; ++t)
			{
				if (taken[t] == deepest)
					hasDeepest = true;
				const float sepT = out.m_worldPosB[t].w;
				if (sepT < minSep)
					minSep = sepT;
				if (sepT > maxSep)
				{
					maxSep = sepT;
					shallowest = t;
				}
			}
			if (!hasDeepest)
			{
				const b4_cuContact4Data& cd = contacts[s + deepest / 4];
				const b4_cuFloat4 pd = cd.m_worldPosB[deepest % 4];
				if (count < 4)
					out.m_worldPosB[count++] = f4(v3(pd), pd.w);
				else if (pd.w < -5.0e-5f && pd.w < minSep - 5.0e-5f)
					out.m_worldPosB[shallowest] = f4(v3(pd), pd.w);
			}
			out.m_worldNormalOnB = f4(n0, (float)count);
			out.m_childIndexA = out.m_childIndexB = kReduceChild | g;
			out.m_unused1 = 0;
			out.m_unused2 = __float_as_int(fmaxf((float)support[g] / (float)count, 1.f));  //	the push weight
			scratch[s + sRank[g]] = out;
		}
		__syncthreads();
		if (tid == 0)
		{
			outCount[s] = sGroups;
			reducedAt[s] = 1;
		}
		__syncthreads();
	}
}

//	The contacts and the reduced manifolds, at their places in the scan of the counts; the count to the device.
__global__ void reduceGatherKernel(int capacity, const b4_cuContact4Data* contacts, const int* outCount,
								   const int* offsets, const int* reducedAt, const b4_cuContact4Data* scratch,
								   b4_cuContact4Data* out, int* gOut)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= capacity)
		return;
	if (i == capacity - 1)
		*gOut = offsets[i] + outCount[i];
	if (reducedAt[i])
	{
		for (int g = 0; g < outCount[i]; ++g)
			out[offsets[i] + g] = scratch[i + g];
	}
	else if (outCount[i])
		out[offsets[i]] = contacts[i];
}

__global__ void setCountKernel(int* count, int value) { *count = value; }

//	Two contact buffers one after the other: a's first min(*aCount, aCapacity), then b's first min(*bCount, bCapacity),
//	a thread per slot of both capacities (the launch stays the same from step to step); the count to outCount.
__global__ void appendContactsKernel(const b4_cuContact4Data* a, const int* aCount, int aCapacity,
									 const b4_cuContact4Data* b, const int* bCount, int bCapacity,
									 b4_cuContact4Data* out, int* outCount)
{
	const int na = aCount ? min(max(*aCount, 0), aCapacity) : aCapacity;
	const int nb = bCount ? min(max(*bCount, 0), bCapacity) : bCapacity;
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i == 0)
		*outCount = na + nb;
	if (i < na)
		out[i] = a[i];
	else if (i < na + nb)
		out[i] = b[i - na];
}
}  // namespace

void setCount(int* count, int value, cudaStream_t stream)
{
	B4_LAUNCH(setCountKernel, 1, 1, 0, stream)(count, value);
}

void appendContacts(const b4_cuContact4Data* a, const int* aCount, int aCapacity, const b4_cuContact4Data* b,
					const int* bCount, int bCapacity, b4_cuContact4Data* out, int* outCount, cudaStream_t stream)
{
	const int n = std::max(aCapacity, 0) + std::max(bCapacity, 0);
	B4_LAUNCH(appendContactsKernel, std::max((n + kReduceBlock - 1) / kReduceBlock, 1), kReduceBlock, 0, stream)(
		a, aCount, std::max(aCapacity, 0), b, bCount, std::max(bCapacity, 0), out, outCount);
}

size_t reduceManifolds(int capacity, const b4_cuContact4Data* contacts, const int* gCount,
					   const b4_cuRigidBodyData* bodies, const int* collidableFlags, int threshold, int cells, float h,
					   int* outCount, int* offsets, int* reducedAt, int* bigStarts, int* numBig,
					   b4_cuContact4Data* scratch, b4_cuContact4Data* out, int* gOut, void* temp, size_t tempBytes,
					   cudaStream_t stream)
{
	size_t need = 0;
	cub::DeviceScan::ExclusiveSum(nullptr, need, outCount, offsets, capacity, stream);
	if (!temp || capacity <= 0)
		return need;
	cudaMemsetAsync(numBig, 0, sizeof(int), stream);
	const int blocks = (capacity + kReduceBlock - 1) / kReduceBlock;
	B4_LAUNCH(reduceMarkKernel, blocks, kReduceBlock, 0, stream)(capacity, contacts, gCount, max(threshold, 1), bodies,
														 collidableFlags, outCount, reducedAt, bigStarts, numBig);
#ifdef B4_CPU
	//	On the CPU engine, numBig is host memory and reduceMarkKernel has finished: launch only the big groups
	//	present, with 1 thread per group (avoids 128-fiber cooperative switching while staying bit-identical).
	const int groupBlocks = std::min(std::max(*numBig, 0), kReduceBlocks);
	if (groupBlocks > 0)
		B4_LAUNCH_COOP(reduceGroupsKernel, groupBlocks, 1, 0, stream)(capacity, contacts, gCount, bodies, h,
																	  min(max(cells, 1), kReduceMaxCells), outCount,
																	  reducedAt, bigStarts, numBig, scratch);
#else
	B4_LAUNCH_COOP(reduceGroupsKernel, kReduceBlocks, kReduceBlock, 0, stream)(capacity, contacts, gCount, bodies, h,
																	min(max(cells, 1), kReduceMaxCells), outCount,
																	reducedAt, bigStarts, numBig, scratch);
#endif
	cub::DeviceScan::ExclusiveSum(temp, tempBytes, outCount, offsets, capacity, stream);
	B4_LAUNCH(reduceGatherKernel, blocks, kReduceBlock, 0, stream)(capacity, contacts, outCount, offsets, reducedAt, scratch,
															 out, gOut);
	return need;
}

namespace
{
__device__ __forceinline__ bool binarySearchPair(const unsigned long long* pairs, int n, unsigned long long key)
{
	int lo = 0, hi = n;
	while (lo < hi)
	{
		int mid = (lo + hi) >> 1;
		unsigned long long v = pairs[mid];
		if (v == key)
			return true;
		if (v < key)
			lo = mid + 1;
		else
			hi = mid;
	}
	return false;
}

__global__ void filterContactsKernel(int capacity, b4_cuContact4Data* contacts, const int* gNumContacts,
									 const b4_BodyProperties* bodyProps, int numBodyProps,
									 const unsigned long long* filterPairs, int numFilterPairs,
									 b4_ContactEvent* sensorOut, int* sensorCountGpu, int sensorCapacity)
{
	const int n = gNumContacts ? min(max(*gNumContacts, 0), capacity) : capacity;
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n)
		return;
	b4_cuContact4Data& c = contacts[i];
	const int ptCount = (int)c.m_worldNormalOnB.w;
	if (ptCount <= 0)
		return;

	const int a = abs(c.m_bodyAPtrAndSignBit);
	const int b = abs(c.m_bodyBPtrAndSignBit);
	bool disable = false;
	bool isSensor = false;

	if (bodyProps && a < numBodyProps && b < numBodyProps)
	{
		const b4_BodyProperties& pA = bodyProps[a];
		const b4_BodyProperties& pB = bodyProps[b];
		if (((pA.m_flags | pB.m_flags) & (B4_BODY_FLAG_DISABLED | B4_BODY_FLAG_DELETED)) != 0u)
		{
			disable = true;
		}
		else if ((pA.m_collisionGroup & pB.m_collisionMask) == 0u || (pB.m_collisionGroup & pA.m_collisionMask) == 0u)
		{
			disable = true;
		}
		else if (((pA.m_flags | pB.m_flags) & B4_BODY_FLAG_SENSOR) != 0u)
		{
			isSensor = true;
			disable = true;
		}
	}

	if (!disable && filterPairs && numFilterPairs > 0)
	{
		const unsigned int loB = (unsigned int)(a < b ? a : b);
		const unsigned int hiB = (unsigned int)(a < b ? b : a);
		const unsigned long long key = ((unsigned long long)loB << 32) | (unsigned long long)hiB;
		if (binarySearchPair(filterPairs, numFilterPairs, key))
			disable = true;
	}

	if (isSensor && sensorOut && sensorCountGpu && sensorCapacity > 0)
	{
		int slot = atomicAdd(sensorCountGpu, 1);
		if (slot < sensorCapacity)
		{
			b4_ContactEvent ev;
			ev.m_bodyA = a;
			ev.m_bodyB = b;
			ev.m_maxNormalImpulse = 0.f;
			ev.m_approachSpeed = 0.f;
			ev.m_point = b4_cuMakeFloat4(c.m_worldPosB[0].x, c.m_worldPosB[0].y, c.m_worldPosB[0].z,
										 (float)B4_CONTACT_EVENT_SENSOR);
			ev.m_normal = b4_cuMakeFloat4(-c.m_worldNormalOnB.x, -c.m_worldNormalOnB.y, -c.m_worldNormalOnB.z, 0.f);
			sensorOut[slot] = ev;
		}
	}

	if (disable)
	{
		c.m_worldNormalOnB.w = 0.f;
	}
}
}  // namespace

void filterContacts(int numContacts, b4_cuContact4Data* contacts, const b4_BodyProperties* bodyProps,
					int numBodyProps, const unsigned long long* filterPairs, int numFilterPairs,
					b4_ContactEvent* sensorOut, int* sensorCountGpu, int sensorCapacity, cudaStream_t stream,
					const int* gNumContacts)
{
	if (sensorCountGpu)
		cudaMemsetAsync(sensorCountGpu, 0, sizeof(int), stream);
	if (numContacts <= 0)
		return;
#ifdef B4_CPU
	B4_CPU_THREAD_LIMIT(gNumContacts ? std::min(numContacts, *gNumContacts) : numContacts);
#endif
	B4_LAUNCH(filterContactsKernel, blocksFor(numContacts), kBodyBlock, 0, stream)(
		numContacts, contacts, gNumContacts, bodyProps, numBodyProps, filterPairs, numFilterPairs,
		sensorOut, sensorCountGpu, sensorCapacity);
}


}  // namespace pgsmanifold
}  // namespace b4_cuda
