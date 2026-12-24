// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
DAT's device math (b4_DatKernelsCUDA.cu, b4_DatSdfKernelsCUDA.cu, b4_DatHullsKernelsCUDA.cu): Warp's vec3 and quat
formulas (warp/native/vec.h, quat.h; DAT started as a Warp prototype) one for one, min/max as a < b ? a : b,
sin/cos/atan2 in float, and DAT's shared functions (the trajectory of a body point, a vertex's truncation, a body's
scale-back). Built without contractions (--fmad=false, -ffp-contract=off: src/Metamorphysics/CMakeLists.txt), CUDA
and the CPU engine give the same bits.
*/
#ifndef B4_DAT_MATH_CUDA_CUH
#define B4_DAT_MATH_CUDA_CUH

#include "dat_kernels_cuda.h"

namespace b4_cuda
{
namespace dat
{
namespace
{

struct V3
{
	float x, y, z;
};
struct Q
{
	float x, y, z, w;
};

B4_CUDA_DEV V3 operator+(V3 a, V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
B4_CUDA_DEV V3 operator-(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
B4_CUDA_DEV V3 operator-(V3 a) { return {-a.x, -a.y, -a.z}; }
B4_CUDA_DEV V3 operator*(V3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
B4_CUDA_DEV V3 operator*(float s, V3 a) { return {a.x * s, a.y * s, a.z * s}; }
B4_CUDA_DEV V3 operator/(V3 a, float s) { return {a.x / s, a.y / s, a.z / s}; }
B4_CUDA_DEV float dot3(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
B4_CUDA_DEV float len3(V3 a) { return sqrtf(dot3(a, a)); }
B4_CUDA_DEV V3 cross3(V3 a, V3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
B4_CUDA_DEV V3 normalize3(V3 a)
{
	const float l = len3(a);
	if (l > 0.f)
		return a / l;
	return {0.f, 0.f, 0.f};
}
B4_CUDA_DEV float mn(float a, float b) { return a < b ? a : b; }
B4_CUDA_DEV float mx(float a, float b) { return a > b ? a : b; }
B4_CUDA_DEV float clampf(float x, float lo, float hi) { return mn(mx(lo, x), hi); }

B4_CUDA_DEV Q qmul(Q a, Q b)
{
	return {a.w * b.x + b.w * a.x + a.y * b.z - b.y * a.z, a.w * b.y + b.w * a.y + a.z * b.x - b.z * a.x,
			a.w * b.z + b.w * a.z + a.x * b.y - b.x * a.y, a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z};
}
B4_CUDA_DEV Q qinverse(Q q) { return {-q.x, -q.y, -q.z, q.w}; }
B4_CUDA_DEV Q qnormalize(Q q)
{
	const float l = sqrtf(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
	if (l > 0.f)
	{
		const float inv = 1.f / l;
		return {q.x * inv, q.y * inv, q.z * inv, q.w * inv};
	}
	return {0.f, 0.f, 0.f, 1.f};
}
B4_CUDA_DEV V3 qrotate(Q q, V3 x)
{
	const float c = 2.f * q.w * q.w - 1.f;
	const float d = 2.f * (q.x * x.x + q.y * x.y + q.z * x.z);
	return {x.x * c + q.x * d + (q.y * x.z - q.z * x.y) * q.w * 2.f,
			x.y * c + q.y * d + (q.z * x.x - q.x * x.z) * q.w * 2.f,
			x.z * c + q.z * d + (q.x * x.y - q.y * x.x) * q.w * 2.f};
}
B4_CUDA_DEV V3 qrotateInv(Q q, V3 x)
{
	const float c = 2.f * q.w * q.w - 1.f;
	const float d = 2.f * (q.x * x.x + q.y * x.y + q.z * x.z);
	return {x.x * c + q.x * d - (q.y * x.z - q.z * x.y) * q.w * 2.f,
			x.y * c + q.y * d - (q.z * x.x - q.x * x.z) * q.w * 2.f,
			x.z * c + q.z * d - (q.x * x.y - q.y * x.x) * q.w * 2.f};
}
B4_CUDA_DEV Q qFromAxisAngle(V3 axis, float angle)
{
	const float half = angle * 0.5f;
	const float w = cosf(half);
	const V3 v = axis * sinf(half);
	return {v.x, v.y, v.z, w};
}

B4_CUDA_DEV V3 v3(const b4_cuFloat4& f) { return {f.x, f.y, f.z}; }
B4_CUDA_DEV Q q4(const b4_cuFloat4& f) { return {f.x, f.y, f.z, f.w}; }
B4_CUDA_DEV void store(b4_cuFloat4& f, V3 v)
{
	f.x = v.x;
	f.y = v.y;
	f.z = v.z;
}
B4_CUDA_DEV void store(b4_cuFloat4& f, Q q)
{
	f.x = q.x;
	f.y = q.y;
	f.z = q.z;
	f.w = q.w;
}

//	(atomic min/max of non-negative floats: their bits order as ints)
B4_CUDA_DEV void atomicMinPositive(float* a, float v) { atomicMin(reinterpret_cast<int*>(a), __float_as_int(v)); }
B4_CUDA_DEV void atomicMaxPositive(float* a, float v) { atomicMax(reinterpret_cast<int*>(a), __float_as_int(v)); }

constexpr int kBisections = 16;

//	World-frame shortest-arc rotation from q0 to q1: its angle, the unit axis into *axis.
B4_CUDA_DEV float rotationDelta(Q q0, Q q1, V3* axis)
{
	const Q r = qnormalize(qmul(q1, qinverse(q0)));
	V3 v = {r.x, r.y, r.z};
	float w = r.w;
	if (w < 0.f)
	{
		v = -v;
		w = -w;
	}
	const float s = len3(v);
	if (s < 1.0e-12f)
	{
		*axis = {0.f, 0.f, 1.f};
		return 0.f;
	}
	*axis = v / s;
	return 2.f * atan2f(s, w);
}

//	A body point at r0 from the centre of mass c0 at the step's start, a fraction t into the step (Eq. 18).
B4_CUDA_DEV V3 trajectory(float t, V3 c0, V3 dx, V3 axis, float angle, V3 r0)
{
	const float ta = t * angle;
	const V3 par = axis * dot3(axis, r0);
	const V3 perp = r0 - par;
	return c0 + t * dx + par + cosf(ta) * perp + sinf(ta) * cross3(axis, r0);
}

//	The fraction of the step a vertex may take with dot(n, x) staying at most `limit` - or, already past it, at most
//	where it started: the first crossing sampled, bisected, times gamma (Alg. 1).
B4_CUDA_DEV float vertexTruncation(V3 n, float limit, V3 c0, V3 dx, V3 axis, float angle, V3 r0, int samples,
									float gamma)
{
	const float s0 = dot3(n, c0 + r0) - limit;
	const float allowed = mx(s0, 0.f);
	if (s0 + len3(dx) + fabsf(angle) * len3(r0) <= allowed)
		return 1.f;
	float lo = 0.f, hi = 1.f;
	bool crossed = false;
	for (int k = 0; k < samples; k++)
	{
		const float tk = float(k + 1) / float(samples);
		if (dot3(n, trajectory(tk, c0, dx, axis, angle, r0)) - limit > allowed)
		{
			lo = float(k) / float(samples);
			hi = tk;
			crossed = true;
			break;
		}
	}
	if (!crossed)
		return 1.f;
	for (int j = 0; j < kBisections; j++)
	{
		const float mid = 0.5f * (lo + hi);
		if (dot3(n, trajectory(mid, c0, dx, axis, angle, r0)) - limit > allowed)
			hi = mid;
		else
			lo = mid;
	}
	return clampf(gamma * lo, 0.f, 1.f);
}

//	Where a body ends the step as far as its partners know: the solver's pose, or its fallback's.
B4_CUDA_DEV void endPose(const b4_cuRigidBodyData* bodies, int b, const BodyBuffers& bb, V3* p, Q* q)
{
	if (bb.fallback[b] != 0)
	{
		*p = v3(bb.fbPos[b]);
		*q = q4(bb.fbQuat[b]);
		return;
	}
	*p = v3(bodies[b].m_pos);
	*q = q4(bodies[b].m_quat);
}

//	The paper's truncation of a body's step: t, and whether the isotropic bound held it, the pose into *p, *q.
B4_CUDA_DEV float scaleBack(const b4_cuRigidBodyData* bodies, int b, const BodyBuffers& bb, float isotropic,
							 bool* held, V3* p, Q* q)
{
	const V3 dx = v3(bodies[b].m_pos) - v3(bb.pos0[b]);
	V3 axis;
	const float angle = rotationDelta(q4(bb.quat0[b]), q4(bodies[b].m_quat), &axis);
	float t = bb.bodyT[b];
	*held = false;
	if (isotropic > 0.f)  //	pairs beyond the reach: no point moves farther than this
	{
		const float bound = len3(dx) + fabsf(angle) * bb.radius[b];
		if (bound > isotropic && isotropic / bound < t)
		{
			t = isotropic / bound;
			*held = true;
		}
	}
	*p = v3(bb.pos0[b]) + t * dx;
	*q = qnormalize(qmul(qFromAxisAngle(axis, t * angle), q4(bb.quat0[b])));
	return t;
}

B4_CUDA_DEV float bodyIso(float isotropic, const BodyBuffers& bb, int perBody, int b)
{
	return perBody != 0 ? bb.isoBody[b] : isotropic;
}
}  // namespace
}  // namespace dat
}  // namespace b4_cuda

#endif  //B4_DAT_MATH_CUDA_CUH
