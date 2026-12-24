// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
Spatial vector algebra for the robots' dynamics (b4_RobotDynamicsCUDA.h), in
device code: 6D motion and force vectors (Featherstone, Rigid Body Dynamics
Algorithms, chapter 2) as (angular, linear) pairs, all in one coordinate frame,
and symmetric 6x6 inertias in the block form

    [ I   H ]
    [ H^T M ]

with I and M symmetric (xx, yy, zz, xy, xz, yz) and H row-major, as rigid and
articulated body inertias have; the inverse of an articulated inertia has the
same form. Only for .cu files.
*/
#ifndef B4_SPATIAL_CUDA_H
#define B4_SPATIAL_CUDA_H

#include <cuda_runtime.h>

namespace b4_cuda
{
namespace spatial
{
__device__ __forceinline__ float3 add(float3 a, float3 b) { return make_float3(a.x + b.x, a.y + b.y, a.z + b.z); }
__device__ __forceinline__ float3 sub(float3 a, float3 b) { return make_float3(a.x - b.x, a.y - b.y, a.z - b.z); }
__device__ __forceinline__ float3 scale(float s, float3 a) { return make_float3(s * a.x, s * a.y, s * a.z); }
__device__ __forceinline__ float dot3(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ __forceinline__ float3 cross3(float3 a, float3 b)
{
	return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}

///	A motion (angular velocity, linear velocity) or force (moment, force) vector.
struct Vec
{
	float3 w, v;
};

__device__ __forceinline__ Vec zero()
{
	const float3 z = make_float3(0.f, 0.f, 0.f);
	return Vec{z, z};
}
__device__ __forceinline__ Vec add(const Vec& a, const Vec& b) { return Vec{add(a.w, b.w), add(a.v, b.v)}; }
__device__ __forceinline__ Vec sub(const Vec& a, const Vec& b) { return Vec{sub(a.w, b.w), sub(a.v, b.v)}; }
__device__ __forceinline__ Vec scale(float s, const Vec& a) { return Vec{scale(s, a.w), scale(s, a.v)}; }
///	A motion vector times a force vector (power).
__device__ __forceinline__ float dot(const Vec& m, const Vec& f) { return dot3(m.w, f.w) + dot3(m.v, f.v); }
///	The motion cross product a x b of two motion vectors.
__device__ __forceinline__ Vec crossMotion(const Vec& a, const Vec& b)
{
	return Vec{cross3(a.w, b.w), add(cross3(a.w, b.v), cross3(a.v, b.w))};
}
///	The force cross product a x* f of a motion and a force vector.
__device__ __forceinline__ Vec crossForce(const Vec& a, const Vec& f)
{
	return Vec{add(cross3(a.w, f.w), cross3(a.v, f.v)), cross3(a.w, f.v)};
}

__device__ __forceinline__ Vec load(const float* p) { return Vec{make_float3(p[0], p[1], p[2]), make_float3(p[3], p[4], p[5])}; }
__device__ __forceinline__ void store(float* p, const Vec& a)
{
	p[0] = a.w.x;
	p[1] = a.w.y;
	p[2] = a.w.z;
	p[3] = a.v.x;
	p[4] = a.v.y;
	p[5] = a.v.z;
}

///	Floats of a packed inertia: I (6), H (9), M (6).
enum
{
	kInertiaFloats = 21
};

///	A symmetric 3x3 matrix (xx, yy, zz, xy, xz, yz) times a vector.
__device__ __forceinline__ float3 mulSym(const float* s, float3 a)
{
	return make_float3(s[0] * a.x + s[3] * a.y + s[4] * a.z, s[3] * a.x + s[1] * a.y + s[5] * a.z,
					   s[4] * a.x + s[5] * a.y + s[2] * a.z);
}
__device__ __forceinline__ float3 mulRows(const float* h, float3 a)
{
	return make_float3(h[0] * a.x + h[1] * a.y + h[2] * a.z, h[3] * a.x + h[4] * a.y + h[5] * a.z,
					   h[6] * a.x + h[7] * a.y + h[8] * a.z);
}
__device__ __forceinline__ float3 mulRowsTransposed(const float* h, float3 a)
{
	return make_float3(h[0] * a.x + h[3] * a.y + h[6] * a.z, h[1] * a.x + h[4] * a.y + h[7] * a.z,
					   h[2] * a.x + h[5] * a.y + h[8] * a.z);
}

///	A packed inertia (or inverse inertia) times a vector: (I w + H v, H^T w + M v).
__device__ __forceinline__ Vec mulInertia(const float* ia, const Vec& a)
{
	return Vec{add(mulSym(ia, a.w), mulRows(ia + 6, a.v)), add(mulRowsTransposed(ia + 6, a.w), mulSym(ia + 15, a.v))};
}

///	ia -= s u u^T for a 6-vector u (as the force vector U of the articulated body algorithm).
__device__ __forceinline__ void subtractOuter(float* ia, const Vec& u, float s)
{
	const float3 a = u.w, b = u.v;
	ia[0] -= s * a.x * a.x;
	ia[1] -= s * a.y * a.y;
	ia[2] -= s * a.z * a.z;
	ia[3] -= s * a.x * a.y;
	ia[4] -= s * a.x * a.z;
	ia[5] -= s * a.y * a.z;
	ia[6] -= s * a.x * b.x;
	ia[7] -= s * a.x * b.y;
	ia[8] -= s * a.x * b.z;
	ia[9] -= s * a.y * b.x;
	ia[10] -= s * a.y * b.y;
	ia[11] -= s * a.y * b.z;
	ia[12] -= s * a.z * b.x;
	ia[13] -= s * a.z * b.y;
	ia[14] -= s * a.z * b.z;
	ia[15] -= s * b.x * b.x;
	ia[16] -= s * b.y * b.y;
	ia[17] -= s * b.z * b.z;
	ia[18] -= s * b.x * b.y;
	ia[19] -= s * b.x * b.z;
	ia[20] -= s * b.y * b.z;
}

///	A motion vector about a point, about the point d from it instead: (w, v + w x d).
__device__ __forceinline__ Vec motionTo(const Vec& m, float3 d) { return Vec{m.w, add(m.v, cross3(m.w, d))}; }
///	A force vector about a point, about the point -d from it instead (d: the first point less the second):
///	(n + d x f, f).
__device__ __forceinline__ Vec forceFrom(const Vec& f, float3 d) { return Vec{add(f.w, cross3(d, f.v)), f.v}; }

///	A packed inertia about a point, about the point -d from it instead (d: the first point less the second, as
///	forceFrom): with X = [d]x, I - H X - (H X)^T - X M X, H + X M and M (X^T ia X of the motion transform X = (1, 0;
///	-X, 1)). Short d keep the large terms of a heavy body far away out of the sums (Featherstone's body coordinates),
///	where they would cancel in float to the size of a light body's inertia.
__device__ __forceinline__ void shiftInertia(float* ia, float3 d)
{
	const float X[9] = {0.f, -d.z, d.y, d.z, 0.f, -d.x, -d.y, d.x, 0.f};
	const float M[9] = {ia[15], ia[18], ia[19], ia[18], ia[16], ia[20], ia[19], ia[20], ia[17]};
	float XM[9], HX[9];
#pragma unroll
	for (int r = 0; r < 3; ++r)
	{
#pragma unroll
		for (int c = 0; c < 3; ++c)
		{
			XM[r * 3 + c] = X[r * 3] * M[c] + X[r * 3 + 1] * M[3 + c] + X[r * 3 + 2] * M[6 + c];
			HX[r * 3 + c] = ia[6 + r * 3] * X[c] + ia[6 + r * 3 + 1] * X[3 + c] + ia[6 + r * 3 + 2] * X[6 + c];
		}
	}
	//	X M X, symmetric: its (r, c) for r <= c
	auto xmx = [&](int r, int c) { return XM[r * 3] * X[c] + XM[r * 3 + 1] * X[3 + c] + XM[r * 3 + 2] * X[6 + c]; };
	ia[0] -= 2.f * HX[0] + xmx(0, 0);
	ia[1] -= 2.f * HX[4] + xmx(1, 1);
	ia[2] -= 2.f * HX[8] + xmx(2, 2);
	ia[3] -= HX[1] + HX[3] + xmx(0, 1);
	ia[4] -= HX[2] + HX[6] + xmx(0, 2);
	ia[5] -= HX[5] + HX[7] + xmx(1, 2);
#pragma unroll
	for (int e = 0; e < 9; ++e)
		ia[6 + e] += XM[e];
}

///	The full symmetric 6x6 matrix of a packed one, row-major.
__device__ __forceinline__ void unpack(const float* ia, float* m)
{
	const int sym[3][3] = {{0, 3, 4}, {3, 1, 5}, {4, 5, 2}};
	for (int r = 0; r < 3; ++r)
	{
		for (int c = 0; c < 3; ++c)
		{
			m[r * 6 + c] = ia[sym[r][c]];
			m[(r + 3) * 6 + c + 3] = ia[15 + sym[r][c]];
			m[r * 6 + c + 3] = ia[6 + r * 3 + c];
			m[(r + 3) * 6 + c] = ia[6 + c * 3 + r];
		}
	}
}

__device__ __forceinline__ void pack(const float* m, float* ia)
{
	ia[0] = m[0];
	ia[1] = m[7];
	ia[2] = m[14];
	ia[3] = 0.5f * (m[1] + m[6]);
	ia[4] = 0.5f * (m[2] + m[12]);
	ia[5] = 0.5f * (m[8] + m[13]);
	for (int r = 0; r < 3; ++r)
		for (int c = 0; c < 3; ++c)
			ia[6 + r * 3 + c] = 0.5f * (m[r * 6 + c + 3] + m[(c + 3) * 6 + r]);
	ia[15] = m[21];
	ia[16] = m[28];
	ia[17] = m[35];
	ia[18] = 0.5f * (m[22] + m[27]);
	ia[19] = 0.5f * (m[23] + m[33]);
	ia[20] = 0.5f * (m[29] + m[34]);
}

///	The Cholesky factor L (A = L L^T, the rows of its lower triangle packed: L(i, j)
///	at i (i + 1) / 2 + j, 21 floats) of a symmetric positive definite packed
///	inertia, such as a floating base's articulated inertia (one thread).
__device__ inline void choleskyInertia(const float* ia, float* l)
{
	float a[36];
	unpack(ia, a);
	for (int i = 0; i < 6; ++i)
	{
		for (int j = 0; j <= i; ++j)
		{
			float s = a[i * 6 + j];
			for (int k = 0; k < j; ++k)
				s -= l[i * (i + 1) / 2 + k] * l[j * (j + 1) / 2 + k];
			if (i == j)
				l[i * (i + 1) / 2 + i] = sqrtf(fmaxf(s, 1e-30f));
			else
				l[i * (i + 1) / 2 + j] = s / l[j * (j + 1) / 2 + j];
		}
	}
}

///	A^-1 b with the Cholesky factor of A: L y = b, then L^T x = y.
__device__ inline Vec choleskySolve(const float* l, const Vec& b)
{
	float x[6] = {b.w.x, b.w.y, b.w.z, b.v.x, b.v.y, b.v.z};
	for (int i = 0; i < 6; ++i)
	{
		float s = x[i];
		for (int k = 0; k < i; ++k)
			s -= l[i * (i + 1) / 2 + k] * x[k];
		x[i] = s / l[i * (i + 1) / 2 + i];
	}
	for (int i = 5; i >= 0; --i)
	{
		float s = x[i];
		for (int k = i + 1; k < 6; ++k)
			s -= l[k * (k + 1) / 2 + i] * x[k];
		x[i] = s / l[i * (i + 1) / 2 + i];
	}
	return Vec{make_float3(x[0], x[1], x[2]), make_float3(x[3], x[4], x[5])};
}

}  // namespace spatial
}  // namespace b4_cuda

#endif  //B4_SPATIAL_CUDA_H
