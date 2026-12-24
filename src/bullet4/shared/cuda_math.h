// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA compatibility layer for the b4_OpenCL kernel ports.

The .cl sources are written in OpenCL C, which has vector types with
component-wise arithmetic, swizzles and a set of built-in functions that CUDA
does not provide. This header supplies the subset the Bullet kernels actually
use, so a port can stay close to line-for-line with its original.

Conventions used by the ports:
  * `float4` in the .cl source becomes `b4_cuFloat4` here (CUDA already has a
    `float4` with different semantics, so the name is not reused).
  * `(float4)(a,b,c,d)` literals become `b4_cuMakeFloat4(a,b,c,d)`.
  * `v.xyz` is available as a member and yields a b4_cuFloat4 with w == 0.
*/
#ifndef B4_CUDA_MATH_H
#define B4_CUDA_MATH_H

#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstring>

//	Host+device for anything a test may also want to run on the CPU (vector
//	construction, arithmetic, dot/cross); device-only for the intrinsics and
//	work-item built-ins that have no host equivalent.
#define B4_CUDA_HD static __host__ __device__ __forceinline__
#define B4_CUDA_DEV static __device__ __forceinline__

// ---------------------------------------------------------------------------
// Vector types
// ---------------------------------------------------------------------------

struct __align__(16) b4_cuFloat4
{
	union
	{
		struct
		{
			float x, y, z, w;
		};
		float s[4];
	};

	//	OpenCL's `v.xyz` used as a value; the ports spell it `v.xyz()`.
	__host__ __device__ __forceinline__ b4_cuFloat4 xyz() const;
};

struct __align__(16) b4_cuInt4
{
	union
	{
		struct
		{
			int x, y, z, w;
		};
		int s[4];
	};
};

struct __align__(16) b4_cuUnsignedInt4
{
	union
	{
		struct
		{
			unsigned int x, y, z, w;
		};
		unsigned int s[4];
	};
};

struct __align__(8) b4_cuInt2
{
	union
	{
		struct
		{
			int x, y;
		};
		int s[2];
	};
};

struct __align__(8) b4_cuUnsignedInt2
{
	union
	{
		struct
		{
			unsigned int x, y;
		};
		unsigned int s[2];
	};
};

typedef b4_cuFloat4 b4_cuQuat;

B4_CUDA_HD b4_cuFloat4 b4_cuMakeFloat4(float x, float y, float z, float w = 0.f)
{
	b4_cuFloat4 v;
	v.x = x;
	v.y = y;
	v.z = z;
	v.w = w;
	return v;
}

B4_CUDA_HD b4_cuInt4 b4_cuMakeInt4(int x, int y, int z, int w = 0)
{
	b4_cuInt4 v;
	v.x = x;
	v.y = y;
	v.z = z;
	v.w = w;
	return v;
}

B4_CUDA_HD b4_cuUnsignedInt4 b4_cuMakeUnsignedInt4(unsigned int x, unsigned int y, unsigned int z, unsigned int w = 0)
{
	b4_cuUnsignedInt4 v;
	v.x = x;
	v.y = y;
	v.z = z;
	v.w = w;
	return v;
}

B4_CUDA_HD b4_cuInt2 b4_cuMakeInt2(int x, int y)
{
	b4_cuInt2 v;
	v.x = x;
	v.y = y;
	return v;
}

__host__ __device__ __forceinline__ b4_cuFloat4 b4_cuFloat4::xyz() const { return b4_cuMakeFloat4(x, y, z, 0.f); }

// ---------------------------------------------------------------------------
// Component-wise arithmetic (OpenCL semantics, including scalar broadcast)
// ---------------------------------------------------------------------------

B4_CUDA_HD b4_cuFloat4 operator-(const b4_cuFloat4& a) { return b4_cuMakeFloat4(-a.x, -a.y, -a.z, -a.w); }

B4_CUDA_HD b4_cuFloat4 operator+(const b4_cuFloat4& a, const b4_cuFloat4& b)
{
	return b4_cuMakeFloat4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}
B4_CUDA_HD b4_cuFloat4 operator-(const b4_cuFloat4& a, const b4_cuFloat4& b)
{
	return b4_cuMakeFloat4(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w);
}
B4_CUDA_HD b4_cuFloat4 operator*(const b4_cuFloat4& a, const b4_cuFloat4& b)
{
	return b4_cuMakeFloat4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w);
}
B4_CUDA_HD b4_cuFloat4 operator/(const b4_cuFloat4& a, const b4_cuFloat4& b)
{
	return b4_cuMakeFloat4(a.x / b.x, a.y / b.y, a.z / b.z, a.w / b.w);
}

B4_CUDA_HD b4_cuFloat4 operator*(const b4_cuFloat4& a, float s) { return b4_cuMakeFloat4(a.x * s, a.y * s, a.z * s, a.w * s); }
B4_CUDA_HD b4_cuFloat4 operator*(float s, const b4_cuFloat4& a) { return a * s; }
B4_CUDA_HD b4_cuFloat4 operator/(const b4_cuFloat4& a, float s) { return b4_cuMakeFloat4(a.x / s, a.y / s, a.z / s, a.w / s); }
B4_CUDA_HD b4_cuFloat4 operator+(const b4_cuFloat4& a, float s) { return b4_cuMakeFloat4(a.x + s, a.y + s, a.z + s, a.w + s); }
B4_CUDA_HD b4_cuFloat4 operator-(const b4_cuFloat4& a, float s) { return b4_cuMakeFloat4(a.x - s, a.y - s, a.z - s, a.w - s); }

B4_CUDA_HD b4_cuFloat4& operator+=(b4_cuFloat4& a, const b4_cuFloat4& b)
{
	a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
	return a;
}
B4_CUDA_HD b4_cuFloat4& operator-=(b4_cuFloat4& a, const b4_cuFloat4& b)
{
	a.x -= b.x; a.y -= b.y; a.z -= b.z; a.w -= b.w;
	return a;
}
B4_CUDA_HD b4_cuFloat4& operator*=(b4_cuFloat4& a, float s)
{
	a.x *= s; a.y *= s; a.z *= s; a.w *= s;
	return a;
}
B4_CUDA_HD b4_cuFloat4& operator/=(b4_cuFloat4& a, float s)
{
	a.x /= s; a.y /= s; a.z /= s; a.w /= s;
	return a;
}
B4_CUDA_HD b4_cuFloat4& operator*=(b4_cuFloat4& a, const b4_cuFloat4& b)
{
	a.x *= b.x; a.y *= b.y; a.z *= b.z; a.w *= b.w;
	return a;
}

// ---------------------------------------------------------------------------
// OpenCL built-ins
// ---------------------------------------------------------------------------

//	Note: OpenCL's dot() on float4 includes w. The Bullet code relies on that,
//	and uses b4_Dot3F4 where it wants the 3-component version.
B4_CUDA_HD float dot(const b4_cuFloat4& a, const b4_cuFloat4& b)
{
	return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

B4_CUDA_HD b4_cuFloat4 cross(const b4_cuFloat4& a, const b4_cuFloat4& b)
{
	return b4_cuMakeFloat4(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x, 0.f);
}

B4_CUDA_HD float length(const b4_cuFloat4& a) { return sqrtf(dot(a, a)); }

B4_CUDA_HD b4_cuFloat4 normalize(const b4_cuFloat4& a)
{
	const float len = length(a);
	return a * (1.f / len);
}

//	OpenCL's fast_normalize/native_* are lower-precision variants. CUDA's
//	__frsqrt_rn/__fdividef are the closest equivalents; the ports use them so
//	the intent survives, at the cost of not being bit-identical to OpenCL.
//	These have device intrinsics and portable host fallbacks, so the headers
//	still compile in the host pass of a .cu and in plain .cpp test code.
B4_CUDA_HD b4_cuFloat4 fast_normalize(const b4_cuFloat4& a)
{
	const float d2 = dot(a, a);
#ifdef __CUDA_ARCH__
	return a * rsqrtf(d2);
#else
	return a * (1.f / sqrtf(d2));
#endif
}

B4_CUDA_HD float native_sqrt(float x) { return sqrtf(x); }
B4_CUDA_HD float native_divide(float a, float b)
{
#ifdef __CUDA_ARCH__
	return __fdividef(a, b);
#else
	return a / b;
#endif
}
B4_CUDA_HD float native_recip(float x) { return 1.f / x; }

B4_CUDA_HD b4_cuFloat4 fabs(const b4_cuFloat4& a)
{
	return b4_cuMakeFloat4(fabsf(a.x), fabsf(a.y), fabsf(a.z), fabsf(a.w));
}

B4_CUDA_HD b4_cuFloat4 floor(const b4_cuFloat4& a)
{
	return b4_cuMakeFloat4(floorf(a.x), floorf(a.y), floorf(a.z), floorf(a.w));
}

B4_CUDA_HD b4_cuFloat4 fmin(const b4_cuFloat4& a, const b4_cuFloat4& b)
{
	return b4_cuMakeFloat4(fminf(a.x, b.x), fminf(a.y, b.y), fminf(a.z, b.z), fminf(a.w, b.w));
}
B4_CUDA_HD b4_cuFloat4 fmax(const b4_cuFloat4& a, const b4_cuFloat4& b)
{
	return b4_cuMakeFloat4(fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z), fmaxf(a.w, b.w));
}

B4_CUDA_HD b4_cuFloat4 min(const b4_cuFloat4& a, const b4_cuFloat4& b) { return fmin(a, b); }
B4_CUDA_HD b4_cuFloat4 max(const b4_cuFloat4& a, const b4_cuFloat4& b) { return fmax(a, b); }
//	Scalar min/max for float, int and unsigned int already come from CUDA's
//	math_functions.hpp with OpenCL-compatible semantics.

//	Component-wise integer min/max with a broadcast scalar, as OpenCL allows.
B4_CUDA_HD b4_cuInt4 min(const b4_cuInt4& a, int b)
{
	return b4_cuMakeInt4(a.x < b ? a.x : b, a.y < b ? a.y : b, a.z < b ? a.z : b, a.w < b ? a.w : b);
}
B4_CUDA_HD b4_cuInt4 max(int a, const b4_cuInt4& b)
{
	return b4_cuMakeInt4(a > b.x ? a : b.x, a > b.y ? a : b.y, a > b.z ? a : b.z, a > b.w ? a : b.w);
}
B4_CUDA_HD b4_cuInt4& operator+=(b4_cuInt4& a, int s)
{
	a.x += s; a.y += s; a.z += s; a.w += s;
	return a;
}
B4_CUDA_HD b4_cuInt4& operator<<=(b4_cuInt4& a, int s)
{
	a.x <<= s; a.y <<= s; a.z <<= s; a.w <<= s;
	return a;
}

//	OpenCL relational built-ins on vectors set the *least* significant bit of
//	each component (0 or 1), which callers then shift into the sign bit for
//	select(). Reproduced exactly.
B4_CUDA_HD b4_cuInt4 isless(const b4_cuFloat4& a, const b4_cuFloat4& b)
{
	return b4_cuMakeInt4(a.x < b.x ? 1 : 0, a.y < b.y ? 1 : 0, a.z < b.z ? 1 : 0, a.w < b.w ? 1 : 0);
}

//	OpenCL select(a, b, c) == c ? b : a
//	For vector types the choice is made on each component's most significant bit.
B4_CUDA_HD b4_cuFloat4 select(const b4_cuFloat4& a, const b4_cuFloat4& b, const b4_cuInt4& c)
{
	return b4_cuMakeFloat4(c.x < 0 ? b.x : a.x, c.y < 0 ? b.y : a.y, c.z < 0 ? b.z : a.z, c.w < 0 ? b.w : a.w);
}
B4_CUDA_HD float select(float a, float b, int c) { return c ? b : a; }
B4_CUDA_HD int select(int a, int b, int c) { return c ? b : a; }
B4_CUDA_HD unsigned int select(unsigned int a, unsigned int b, int c) { return c ? b : a; }

B4_CUDA_HD float sign(float x) { return x > 0.f ? 1.f : (x < 0.f ? -1.f : 0.f); }

B4_CUDA_HD unsigned int upsample(unsigned short hi, unsigned short lo)
{
	return ((unsigned int)hi << 16) | lo;
}
B4_CUDA_HD unsigned long long upsample(unsigned int hi, unsigned int lo)
{
	return ((unsigned long long)hi << 32) | lo;
}

B4_CUDA_HD int clz(unsigned int x)
{
#ifdef __CUDA_ARCH__
	return __clz((int)x);
#else
	if (!x) return 32;
	int n = 0;
	while (!(x & 0x80000000u)) { x <<= 1; n++; }
	return n;
#endif
}

//	OpenCL's clz on a 64-bit type counts leading zeros across all 64 bits.
B4_CUDA_HD int clz(unsigned long long x)
{
#ifdef __CUDA_ARCH__
	return __clzll((long long)x);
#else
	if (!x) return 64;
	int n = 0;
	while (!(x & 0x8000000000000000ull)) { x <<= 1; n++; }
	return n;
#endif
}
B4_CUDA_HD int clz(long long x) { return clz((unsigned long long)x); }

B4_CUDA_HD int as_int(float f)
{
	int i;
	memcpy(&i, &f, sizeof(i));
	return i;
}
B4_CUDA_HD unsigned int as_uint(float f)
{
	unsigned int u;
	memcpy(&u, &f, sizeof(u));
	return u;
}
B4_CUDA_HD float as_float(int i)
{
	float f;
	memcpy(&f, &i, sizeof(f));
	return f;
}

// ---------------------------------------------------------------------------
// Work-item and synchronisation built-ins (1D; that is all the kernels use)
// ---------------------------------------------------------------------------

//	(in a translation unit with kernels: nvcc's, or a .cu the CPU backend compiles as C++ - B4_CPU_CU_SOURCE - where
//	cpu/include/cuda_runtime.h supplies threadIdx, __syncthreads() and the atomics on the host)
#if defined(__CUDACC__) || defined(B4_CPU_CU_SOURCE)

#define CLK_LOCAL_MEM_FENCE 0
#define CLK_GLOBAL_MEM_FENCE 0

B4_CUDA_DEV int get_global_id(int) { return blockIdx.x * blockDim.x + threadIdx.x; }
B4_CUDA_DEV int get_local_id(int) { return threadIdx.x; }
B4_CUDA_DEV int get_group_id(int) { return blockIdx.x; }
B4_CUDA_DEV int get_local_size(int) { return blockDim.x; }
B4_CUDA_DEV int get_global_size(int) { return gridDim.x * blockDim.x; }
B4_CUDA_DEV int get_num_groups(int) { return gridDim.x; }

#define barrier(flags) __syncthreads()
//	OpenCL's mem_fence orders memory ops within a work-group. On NVIDIA the
//	.cl sources additionally assume wavefront lockstep around it; ports that
//	depend on that restructure the code instead (see the radix sort notes).
#define mem_fence(flags) __threadfence_block()

// ---------------------------------------------------------------------------
// Atomics (OpenCL 1.x spells them atom_* and atomic_*)
// ---------------------------------------------------------------------------

B4_CUDA_DEV int atomic_inc(int* p) { return atomicAdd(p, 1); }
B4_CUDA_DEV unsigned int atomic_inc(unsigned int* p) { return atomicAdd(p, 1u); }
B4_CUDA_DEV int atomic_add(int* p, int v) { return atomicAdd(p, v); }
B4_CUDA_DEV unsigned int atomic_add(unsigned int* p, unsigned int v) { return atomicAdd(p, v); }
B4_CUDA_DEV int atomic_xchg(int* p, int v) { return atomicExch(p, v); }
B4_CUDA_DEV int atomic_max(int* p, int v) { return atomicMax(p, v); }
B4_CUDA_DEV unsigned int atomic_max(unsigned int* p, unsigned int v) { return atomicMax(p, v); }
B4_CUDA_DEV int atomic_min(int* p, int v) { return atomicMin(p, v); }
B4_CUDA_DEV int atomic_or(int* p, int v) { return atomicOr(p, v); }
B4_CUDA_DEV unsigned int atomic_or(unsigned int* p, unsigned int v) { return atomicOr(p, v); }
B4_CUDA_DEV int atomic_and(int* p, int v) { return atomicAnd(p, v); }
B4_CUDA_DEV int atomic_cmpxchg(int* p, int cmp, int val) { return atomicCAS(p, cmp, val); }
B4_CUDA_DEV unsigned int atomic_cmpxchg(unsigned int* p, unsigned int cmp, unsigned int val)
{
	return atomicCAS(p, cmp, val);
}

#define atom_inc atomic_inc
#define atom_add atomic_add
#define atom_xchg atomic_xchg
#define atom_max atomic_max
#define atom_min atomic_min
#define atom_or atomic_or
#define atom_and atomic_and
#define atom_cmpxchg atomic_cmpxchg

#endif  //__CUDACC__ || B4_CPU_CU_SOURCE

// ---------------------------------------------------------------------------
// Address-space qualifiers: no-ops in CUDA
// ---------------------------------------------------------------------------

//	These mirror the OpenCL branch of b4_PlatformDefinitions.h. They are guarded
//	because a translation unit may also include Bullet's host headers, which
//	define B4_INFINITY, b4_Assert and friends for the CPU build; the host
//	definitions are the correct ones there.
//
//	Host translation units (the pipeline classes and the tests) pull in the host
//	header first so its unguarded #defines land before these guarded ones - both
//	orders end up with the host definitions, but this way without a wall of
//	redefinition warnings. Device code never sees the host header.
#if !defined(__CUDACC__) && !defined(B4_CPU_CU_SOURCE)
#include "bullet4/common/shared/platform_definitions.h"
#endif

#if defined(__cplusplus) && !defined(__CUDACC__) && !defined(__global)
#include <cstddef>
#if defined(_LIBCPP_VERSION)
// Parse libc++'s locale::__global() before defining the legacy OpenCL __global macro.
#include <locale>
#endif
#endif

#ifndef __global
#define __global
#endif
#ifndef __constant
#define __constant const
#endif
#ifndef b4_ConstArray
#define b4_ConstArray(a) const a*
#endif
#ifndef b4_cuFloat4ConstArg
#define b4_cuFloat4ConstArg const b4_cuFloat4&
#endif
#ifndef b4_cuQuatConstArg
#define b4_cuQuatConstArg const b4_cuQuat&
#endif
#ifndef b4_cuMat3x3ConstArg
#define b4_cuMat3x3ConstArg const b4_cuMat3x3&
#endif

#ifndef B4_LARGE_FLOAT
#define B4_LARGE_FLOAT 1e18f
#endif
#ifndef B4_INFINITY
#define B4_INFINITY 1e18f
#endif
#ifndef b4_Assert
#define b4_Assert(a)
#endif
#ifndef b4_AtomicInc
#define b4_AtomicInc atomic_inc
#endif
#ifndef b4_AtomicAdd
#define b4_AtomicAdd atomic_add
#endif
#if !defined(B4_SCALAR_H)
#ifndef b4_Fabs
#define b4_Fabs fabsf
#endif
#ifndef b4_Sqrt
#define b4_Sqrt sqrtf
#endif
#endif
//	CUDA device trig helpers: __sinf/__cosf on device, deterministic math when
//	B4_CROSS_PLATFORM_DETERMINISTIC is set, sinf/cosf otherwise. Never macro-define
//	b4_Sin/b4_Cos so host code's common/scalar.h functions stay intact.
#if defined(B4_CROSS_PLATFORM_DETERMINISTIC) && !defined(__CUDA_ARCH__)
#include "bullet4/common/deterministic_math.h"
#endif
B4_CUDA_HD float b4_CuSin(float x)
{
#if defined(__CUDA_ARCH__)
	return __sinf(x);
#elif defined(B4_CROSS_PLATFORM_DETERMINISTIC)
	return b4_det_math::sinf(x);
#else
	return sinf(x);
#endif
}
B4_CUDA_HD float b4_CuCos(float x)
{
#if defined(__CUDA_ARCH__)
	return __cosf(x);
#elif defined(B4_CROSS_PLATFORM_DETERMINISTIC)
	return b4_det_math::cosf(x);
#else
	return cosf(x);
#endif
}
#ifndef B4_STATIC
#define B4_STATIC
#endif

#include "launch.h"

#endif  //B4_CUDA_MATH_H
