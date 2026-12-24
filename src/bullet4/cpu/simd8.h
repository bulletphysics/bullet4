// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
Bullet 4 — Portable 8-wide SIMD abstraction for the CPU backend.

Backends (all bit-for-bit IEEE-754 identical):
  - AVX / AVX2 (__m256): GCC, Clang, Apple Clang, MSVC
  - ARM64 NEON (2x float32x4_t): Apple Silicon, Linux ARM64, Windows ARM64
  - SSE2 (2x __m128): x86-64 baseline on GCC, Clang, MSVC
  - Scalar (float[8]): universal fallback, or forced via B4_CPU_DISABLE_SIMD=1

Determinism contract:
  - Separate IEEE-754 mul + add (no hardware FMA intrinsics)
  - Exact IEEE-754 div and sqrt (no approximate rcp/rsqrt)
  - Identical NaN-handling vmin / vmax: (a < b || b != b) ? a : b
*/
#ifndef B4_CPU_SIMD8_H
#define B4_CPU_SIMD8_H

#include <cmath>
#include <cstdint>
#include <cstring>

#if !defined(B4_CPU_DISABLE_SIMD)
#if defined(__AVX__)
#include <immintrin.h>
#define B4_SIMD8_AVX 1
#elif defined(__aarch64__) || defined(_M_ARM64) || defined(__ARM_NEON)
#include <arm_neon.h>
#define B4_SIMD8_NEON 1
#elif defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#include <emmintrin.h>
#define B4_SIMD8_SSE2 1
#else
#define B4_SIMD8_SCALAR 1
#endif
#else
#define B4_SIMD8_SCALAR 1
#endif

namespace b4_cpu
{
constexpr int kSimdLanes = 8;

#if defined(B4_SIMD8_AVX)

struct alignas(32) Mask8
{
	__m256 v;
	Mask8() : v(_mm256_setzero_ps()) {}
	explicit Mask8(__m256 m) : v(m) {}
};

struct alignas(32) Float8
{
	__m256 v;
	Float8() : v(_mm256_setzero_ps()) {}
	explicit Float8(__m256 x) : v(x) {}

	float lane(int i) const
	{
		alignas(32) float tmp[8];
		_mm256_store_ps(tmp, v);
		return tmp[i];
	}
	void setLane(int i, float val)
	{
		alignas(32) float tmp[8];
		_mm256_store_ps(tmp, v);
		tmp[i] = val;
		v = _mm256_load_ps(tmp);
	}
};

inline Float8 splat8(float x) { return Float8(_mm256_set1_ps(x)); }
inline Float8 loadu8(const float* p) { return Float8(_mm256_loadu_ps(p)); }
inline Float8 load8(const float* p) { return Float8(_mm256_load_ps(p)); }
inline void store8(float* p, Float8 a) { _mm256_store_ps(p, a.v); }

inline Float8 operator+(Float8 a, Float8 b) { return Float8(_mm256_add_ps(a.v, b.v)); }
inline Float8 operator-(Float8 a, Float8 b) { return Float8(_mm256_sub_ps(a.v, b.v)); }
inline Float8 operator*(Float8 a, Float8 b) { return Float8(_mm256_mul_ps(a.v, b.v)); }
inline Float8 operator/(Float8 a, Float8 b) { return Float8(_mm256_div_ps(a.v, b.v)); }
inline Float8 operator-(Float8 a) { return Float8(_mm256_xor_ps(a.v, _mm256_set1_ps(-0.f))); }
inline Float8& operator+=(Float8& a, Float8 b) { a.v = _mm256_add_ps(a.v, b.v); return a; }

inline Mask8 operator>(Float8 a, Float8 b) { return Mask8(_mm256_cmp_ps(a.v, b.v, _CMP_GT_OQ)); }
inline Mask8 operator<(Float8 a, Float8 b) { return Mask8(_mm256_cmp_ps(a.v, b.v, _CMP_LT_OQ)); }
inline Mask8 operator!=(Float8 a, Float8 b) { return Mask8(_mm256_cmp_ps(a.v, b.v, _CMP_NEQ_UQ)); }
inline Mask8 operator&(Mask8 a, Mask8 b) { return Mask8(_mm256_and_ps(a.v, b.v)); }
inline Mask8 operator|(Mask8 a, Mask8 b) { return Mask8(_mm256_or_ps(a.v, b.v)); }
inline Mask8 operator~(Mask8 a)
{
	const __m256 allOnes = _mm256_cmp_ps(a.v, a.v, _CMP_TRUE_UQ);
	return Mask8(_mm256_andnot_ps(a.v, allOnes));
}

inline Float8 select8(Mask8 m, Float8 ifTrue, Float8 ifFalse)
{
	return Float8(_mm256_blendv_ps(ifFalse.v, ifTrue.v, m.v));
}
inline bool any8(Mask8 m) { return _mm256_movemask_ps(m.v) != 0; }
inline Float8 vsqrt8(Float8 a) { return Float8(_mm256_sqrt_ps(a.v)); }
//	CUDA fmaxf/fminf semantics: returns the non-NaN operand if one is NaN.
inline Float8 vmax8(Float8 a, Float8 b) { return select8((a > b) | (b != b), a, b); }
inline Float8 vmin8(Float8 a, Float8 b) { return select8((a < b) | (b != b), a, b); }

inline void transposeIn8(const float* const p[8], Float8& x, Float8& y, Float8& z, Float8& w)
{
	const __m256 r0 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(p[0])), _mm_loadu_ps(p[4]), 1);
	const __m256 r1 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(p[1])), _mm_loadu_ps(p[5]), 1);
	const __m256 r2 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(p[2])), _mm_loadu_ps(p[6]), 1);
	const __m256 r3 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(p[3])), _mm_loadu_ps(p[7]), 1);
	const __m256 t0 = _mm256_unpacklo_ps(r0, r1), t1 = _mm256_unpackhi_ps(r0, r1);
	const __m256 t2 = _mm256_unpacklo_ps(r2, r3), t3 = _mm256_unpackhi_ps(r2, r3);
	x = Float8(_mm256_shuffle_ps(t0, t2, 0x44));
	y = Float8(_mm256_shuffle_ps(t0, t2, 0xEE));
	z = Float8(_mm256_shuffle_ps(t1, t3, 0x44));
	w = Float8(_mm256_shuffle_ps(t1, t3, 0xEE));
}

inline void transposeOut8(Float8 x, Float8 y, Float8 z, float* const p[8], unsigned mask)
{
	const __m256 w = _mm256_setzero_ps();
	const __m256 t0 = _mm256_unpacklo_ps(x.v, y.v), t1 = _mm256_unpackhi_ps(x.v, y.v);
	const __m256 t2 = _mm256_unpacklo_ps(z.v, w), t3 = _mm256_unpackhi_ps(z.v, w);
	const __m256 r0 = _mm256_shuffle_ps(t0, t2, 0x44), r1 = _mm256_shuffle_ps(t0, t2, 0xEE);
	const __m256 r2 = _mm256_shuffle_ps(t1, t3, 0x44), r3 = _mm256_shuffle_ps(t1, t3, 0xEE);
	const __m128 lanes[8] = {_mm256_castps256_ps128(r0), _mm256_castps256_ps128(r1), _mm256_castps256_ps128(r2),
							 _mm256_castps256_ps128(r3), _mm256_extractf128_ps(r0, 1), _mm256_extractf128_ps(r1, 1),
							 _mm256_extractf128_ps(r2, 1), _mm256_extractf128_ps(r3, 1)};
	for (int i = 0; i < 8; i++)
		if (mask & (1u << i))
			_mm_storeu_ps(p[i], lanes[i]);
}

inline void hminmaxPair8(Float8 mnA, Float8 mxA, Float8 mnB, Float8 mxB, float& min0, float& max0, float& min1, float& max1)
{
	__m256 lo = _mm256_min_ps(_mm256_permute2f128_ps(mnA.v, mnB.v, 0x20), _mm256_permute2f128_ps(mnA.v, mnB.v, 0x31));
	__m256 hi = _mm256_max_ps(_mm256_permute2f128_ps(mxA.v, mxB.v, 0x20), _mm256_permute2f128_ps(mxA.v, mxB.v, 0x31));
	lo = _mm256_min_ps(lo, _mm256_permute_ps(lo, 0x4E));
	lo = _mm256_min_ps(lo, _mm256_permute_ps(lo, 0xB1));
	hi = _mm256_max_ps(hi, _mm256_permute_ps(hi, 0x4E));
	hi = _mm256_max_ps(hi, _mm256_permute_ps(hi, 0xB1));
	min0 = _mm256_cvtss_f32(lo);
	min1 = _mm_cvtss_f32(_mm256_extractf128_ps(lo, 1));
	max0 = _mm256_cvtss_f32(hi);
	max1 = _mm_cvtss_f32(_mm256_extractf128_ps(hi, 1));
}

#elif defined(B4_SIMD8_NEON)

struct alignas(32) Mask8
{
	uint32x4_t lo, hi;
	Mask8() : lo(vdupq_n_u32(0)), hi(vdupq_n_u32(0)) {}
	Mask8(uint32x4_t a, uint32x4_t b) : lo(a), hi(b) {}
};

struct alignas(32) Float8
{
	float32x4_t lo, hi;
	Float8() : lo(vdupq_n_f32(0.f)), hi(vdupq_n_f32(0.f)) {}
	Float8(float32x4_t a, float32x4_t b) : lo(a), hi(b) {}

	float lane(int i) const
	{
		alignas(32) float tmp[8];
		vst1q_f32(tmp, lo);
		vst1q_f32(tmp + 4, hi);
		return tmp[i];
	}
	void setLane(int i, float val)
	{
		alignas(32) float tmp[8];
		vst1q_f32(tmp, lo);
		vst1q_f32(tmp + 4, hi);
		tmp[i] = val;
		lo = vld1q_f32(tmp);
		hi = vld1q_f32(tmp + 4);
	}
};

inline Float8 splat8(float x) { return Float8(vdupq_n_f32(x), vdupq_n_f32(x)); }
inline Float8 loadu8(const float* p) { return Float8(vld1q_f32(p), vld1q_f32(p + 4)); }
inline Float8 load8(const float* p) { return Float8(vld1q_f32(p), vld1q_f32(p + 4)); }
inline void store8(float* p, Float8 a)
{
	vst1q_f32(p, a.lo);
	vst1q_f32(p + 4, a.hi);
}

inline Float8 operator+(Float8 a, Float8 b) { return Float8(vaddq_f32(a.lo, b.lo), vaddq_f32(a.hi, b.hi)); }
inline Float8 operator-(Float8 a, Float8 b) { return Float8(vsubq_f32(a.lo, b.lo), vsubq_f32(a.hi, b.hi)); }
inline Float8 operator*(Float8 a, Float8 b) { return Float8(vmulq_f32(a.lo, b.lo), vmulq_f32(a.hi, b.hi)); }
inline Float8 operator/(Float8 a, Float8 b) { return Float8(vdivq_f32(a.lo, b.lo), vdivq_f32(a.hi, b.hi)); }
inline Float8 operator-(Float8 a) { return Float8(vnegq_f32(a.lo), vnegq_f32(a.hi)); }
inline Float8& operator+=(Float8& a, Float8 b)
{
	a.lo = vaddq_f32(a.lo, b.lo);
	a.hi = vaddq_f32(a.hi, b.hi);
	return a;
}

inline Mask8 operator>(Float8 a, Float8 b) { return Mask8(vcgtq_f32(a.lo, b.lo), vcgtq_f32(a.hi, b.hi)); }
inline Mask8 operator<(Float8 a, Float8 b) { return Mask8(vcltq_f32(a.lo, b.lo), vcltq_f32(a.hi, b.hi)); }
inline Mask8 operator!=(Float8 a, Float8 b)
{
	return Mask8(vmvnq_u32(vceqq_f32(a.lo, b.lo)), vmvnq_u32(vceqq_f32(a.hi, b.hi)));
}
inline Mask8 operator&(Mask8 a, Mask8 b) { return Mask8(vandq_u32(a.lo, b.lo), vandq_u32(a.hi, b.hi)); }
inline Mask8 operator|(Mask8 a, Mask8 b) { return Mask8(vorrq_u32(a.lo, b.lo), vorrq_u32(a.hi, b.hi)); }
inline Mask8 operator~(Mask8 a) { return Mask8(vmvnq_u32(a.lo), vmvnq_u32(a.hi)); }

inline Float8 select8(Mask8 m, Float8 ifTrue, Float8 ifFalse)
{
	return Float8(vbslq_f32(m.lo, ifTrue.lo, ifFalse.lo), vbslq_f32(m.hi, ifTrue.hi, ifFalse.hi));
}
inline bool any8(Mask8 m) { return vmaxvq_u32(vorrq_u32(m.lo, m.hi)) != 0; }
inline Float8 vsqrt8(Float8 a) { return Float8(vsqrtq_f32(a.lo), vsqrtq_f32(a.hi)); }
inline Float8 vmax8(Float8 a, Float8 b) { return select8((a > b) | (b != b), a, b); }
inline Float8 vmin8(Float8 a, Float8 b) { return select8((a < b) | (b != b), a, b); }

inline void transposeIn8(const float* const p[8], Float8& x, Float8& y, Float8& z, Float8& w)
{
	alignas(32) float sx[8], sy[8], sz[8], sw[8];
	for (int i = 0; i < 8; i++)
	{
		sx[i] = p[i][0];
		sy[i] = p[i][1];
		sz[i] = p[i][2];
		sw[i] = p[i][3];
	}
	x = load8(sx);
	y = load8(sy);
	z = load8(sz);
	w = load8(sw);
}

inline void transposeOut8(Float8 x, Float8 y, Float8 z, float* const p[8], unsigned mask)
{
	alignas(32) float sx[8], sy[8], sz[8];
	store8(sx, x);
	store8(sy, y);
	store8(sz, z);
	for (int i = 0; i < 8; i++)
		if (mask & (1u << i))
		{
			p[i][0] = sx[i];
			p[i][1] = sy[i];
			p[i][2] = sz[i];
			p[i][3] = 0.f;
		}
}

inline void hminmaxPair8(Float8 mnA, Float8 mxA, Float8 mnB, Float8 mxB, float& min0, float& max0, float& min1, float& max1)
{
	min0 = vminvq_f32(vminq_f32(mnA.lo, mnA.hi));
	max0 = vmaxvq_f32(vmaxq_f32(mxA.lo, mxA.hi));
	min1 = vminvq_f32(vminq_f32(mnB.lo, mnB.hi));
	max1 = vmaxvq_f32(vmaxq_f32(mxB.lo, mxB.hi));
}

#elif defined(B4_SIMD8_SSE2)

struct alignas(32) Mask8
{
	__m128 lo, hi;
	Mask8() : lo(_mm_setzero_ps()), hi(_mm_setzero_ps()) {}
	Mask8(__m128 a, __m128 b) : lo(a), hi(b) {}
};

struct alignas(32) Float8
{
	__m128 lo, hi;
	Float8() : lo(_mm_setzero_ps()), hi(_mm_setzero_ps()) {}
	Float8(__m128 a, __m128 b) : lo(a), hi(b) {}

	float lane(int i) const
	{
		alignas(32) float tmp[8];
		_mm_store_ps(tmp, lo);
		_mm_store_ps(tmp + 4, hi);
		return tmp[i];
	}
	void setLane(int i, float val)
	{
		alignas(32) float tmp[8];
		_mm_store_ps(tmp, lo);
		_mm_store_ps(tmp + 4, hi);
		tmp[i] = val;
		lo = _mm_load_ps(tmp);
		hi = _mm_load_ps(tmp + 4);
	}
};

inline Float8 splat8(float x) { return Float8(_mm_set1_ps(x), _mm_set1_ps(x)); }
inline Float8 loadu8(const float* p) { return Float8(_mm_loadu_ps(p), _mm_loadu_ps(p + 4)); }
inline Float8 load8(const float* p) { return Float8(_mm_load_ps(p), _mm_load_ps(p + 4)); }
inline void store8(float* p, Float8 a)
{
	_mm_store_ps(p, a.lo);
	_mm_store_ps(p + 4, a.hi);
}

inline Float8 operator+(Float8 a, Float8 b) { return Float8(_mm_add_ps(a.lo, b.lo), _mm_add_ps(a.hi, b.hi)); }
inline Float8 operator-(Float8 a, Float8 b) { return Float8(_mm_sub_ps(a.lo, b.lo), _mm_sub_ps(a.hi, b.hi)); }
inline Float8 operator*(Float8 a, Float8 b) { return Float8(_mm_mul_ps(a.lo, b.lo), _mm_mul_ps(a.hi, b.hi)); }
inline Float8 operator/(Float8 a, Float8 b) { return Float8(_mm_div_ps(a.lo, b.lo), _mm_div_ps(a.hi, b.hi)); }
inline Float8 operator-(Float8 a)
{
	const __m128 sign = _mm_set1_ps(-0.f);
	return Float8(_mm_xor_ps(a.lo, sign), _mm_xor_ps(a.hi, sign));
}
inline Float8& operator+=(Float8& a, Float8 b)
{
	a.lo = _mm_add_ps(a.lo, b.lo);
	a.hi = _mm_add_ps(a.hi, b.hi);
	return a;
}

inline Mask8 operator>(Float8 a, Float8 b) { return Mask8(_mm_cmpgt_ps(a.lo, b.lo), _mm_cmpgt_ps(a.hi, b.hi)); }
inline Mask8 operator<(Float8 a, Float8 b) { return Mask8(_mm_cmplt_ps(a.lo, b.lo), _mm_cmplt_ps(a.hi, b.hi)); }
inline Mask8 operator!=(Float8 a, Float8 b) { return Mask8(_mm_cmpneq_ps(a.lo, b.lo), _mm_cmpneq_ps(a.hi, b.hi)); }
inline Mask8 operator&(Mask8 a, Mask8 b) { return Mask8(_mm_and_ps(a.lo, b.lo), _mm_and_ps(a.hi, b.hi)); }
inline Mask8 operator|(Mask8 a, Mask8 b) { return Mask8(_mm_or_ps(a.lo, b.lo), _mm_or_ps(a.hi, b.hi)); }
inline Mask8 operator~(Mask8 a)
{
	const __m128 allOnes = _mm_castsi128_ps(_mm_set1_epi32(-1));
	return Mask8(_mm_andnot_ps(a.lo, allOnes), _mm_andnot_ps(a.hi, allOnes));
}

inline Float8 select8(Mask8 m, Float8 ifTrue, Float8 ifFalse)
{
	return Float8(_mm_or_ps(_mm_and_ps(m.lo, ifTrue.lo), _mm_andnot_ps(m.lo, ifFalse.lo)),
				  _mm_or_ps(_mm_and_ps(m.hi, ifTrue.hi), _mm_andnot_ps(m.hi, ifFalse.hi)));
}
inline bool any8(Mask8 m) { return (_mm_movemask_ps(m.lo) | _mm_movemask_ps(m.hi)) != 0; }
inline Float8 vsqrt8(Float8 a) { return Float8(_mm_sqrt_ps(a.lo), _mm_sqrt_ps(a.hi)); }
inline Float8 vmax8(Float8 a, Float8 b) { return select8((a > b) | (b != b), a, b); }
inline Float8 vmin8(Float8 a, Float8 b) { return select8((a < b) | (b != b), a, b); }

inline void transposeIn8(const float* const p[8], Float8& x, Float8& y, Float8& z, Float8& w)
{
	__m128 r0 = _mm_loadu_ps(p[0]), r1 = _mm_loadu_ps(p[1]), r2 = _mm_loadu_ps(p[2]), r3 = _mm_loadu_ps(p[3]);
	_MM_TRANSPOSE4_PS(r0, r1, r2, r3);
	__m128 r4 = _mm_loadu_ps(p[4]), r5 = _mm_loadu_ps(p[5]), r6 = _mm_loadu_ps(p[6]), r7 = _mm_loadu_ps(p[7]);
	_MM_TRANSPOSE4_PS(r4, r5, r6, r7);
	x = Float8(r0, r4);
	y = Float8(r1, r5);
	z = Float8(r2, r6);
	w = Float8(r3, r7);
}

inline void transposeOut8(Float8 x, Float8 y, Float8 z, float* const p[8], unsigned mask)
{
	__m128 r0 = x.lo, r1 = y.lo, r2 = z.lo, r3 = _mm_setzero_ps();
	_MM_TRANSPOSE4_PS(r0, r1, r2, r3);
	__m128 r4 = x.hi, r5 = y.hi, r6 = z.hi, r7 = _mm_setzero_ps();
	_MM_TRANSPOSE4_PS(r4, r5, r6, r7);
	const __m128 lanes[8] = {r0, r1, r2, r3, r4, r5, r6, r7};
	for (int i = 0; i < 8; i++)
		if (mask & (1u << i))
			_mm_storeu_ps(p[i], lanes[i]);
}

inline void hminmaxPair8(Float8 mnA, Float8 mxA, Float8 mnB, Float8 mxB, float& min0, float& max0, float& min1, float& max1)
{
	auto hmin4 = [](__m128 v) {
		v = _mm_min_ps(v, _mm_shuffle_ps(v, v, _MM_SHUFFLE(2, 3, 0, 1)));
		v = _mm_min_ps(v, _mm_shuffle_ps(v, v, _MM_SHUFFLE(1, 0, 3, 2)));
		return _mm_cvtss_f32(v);
	};
	auto hmax4 = [](__m128 v) {
		v = _mm_max_ps(v, _mm_shuffle_ps(v, v, _MM_SHUFFLE(2, 3, 0, 1)));
		v = _mm_max_ps(v, _mm_shuffle_ps(v, v, _MM_SHUFFLE(1, 0, 3, 2)));
		return _mm_cvtss_f32(v);
	};
	min0 = hmin4(_mm_min_ps(mnA.lo, mnA.hi));
	max0 = hmax4(_mm_max_ps(mxA.lo, mxA.hi));
	min1 = hmin4(_mm_min_ps(mnB.lo, mnB.hi));
	max1 = hmax4(_mm_max_ps(mxB.lo, mxB.hi));
}

#else  // B4_SIMD8_SCALAR

struct alignas(32) Mask8
{
	int v[8];
	Mask8() { std::memset(v, 0, sizeof(v)); }
};

struct alignas(32) Float8
{
	float v[8];
	Float8() { std::memset(v, 0, sizeof(v)); }

	float lane(int i) const { return v[i]; }
	void setLane(int i, float val) { v[i] = val; }
};

inline Float8 splat8(float x)
{
	Float8 r;
	for (int i = 0; i < 8; i++)
		r.v[i] = x;
	return r;
}
inline Float8 loadu8(const float* p)
{
	Float8 r;
	std::memcpy(r.v, p, 8 * sizeof(float));
	return r;
}
inline Float8 load8(const float* p) { return loadu8(p); }
inline void store8(float* p, Float8 a) { std::memcpy(p, a.v, 8 * sizeof(float)); }

inline Float8 operator+(Float8 a, Float8 b)
{
	Float8 r;
	for (int i = 0; i < 8; i++)
		r.v[i] = a.v[i] + b.v[i];
	return r;
}
inline Float8 operator-(Float8 a, Float8 b)
{
	Float8 r;
	for (int i = 0; i < 8; i++)
		r.v[i] = a.v[i] - b.v[i];
	return r;
}
inline Float8 operator*(Float8 a, Float8 b)
{
	Float8 r;
	for (int i = 0; i < 8; i++)
		r.v[i] = a.v[i] * b.v[i];
	return r;
}
inline Float8 operator/(Float8 a, Float8 b)
{
	Float8 r;
	for (int i = 0; i < 8; i++)
		r.v[i] = a.v[i] / b.v[i];
	return r;
}
inline Float8 operator-(Float8 a)
{
	Float8 r;
	for (int i = 0; i < 8; i++)
		r.v[i] = -a.v[i];
	return r;
}
inline Float8& operator+=(Float8& a, Float8 b)
{
	for (int i = 0; i < 8; i++)
		a.v[i] += b.v[i];
	return a;
}

inline Mask8 operator>(Float8 a, Float8 b)
{
	Mask8 r;
	for (int i = 0; i < 8; i++)
		r.v[i] = a.v[i] > b.v[i] ? -1 : 0;
	return r;
}
inline Mask8 operator<(Float8 a, Float8 b)
{
	Mask8 r;
	for (int i = 0; i < 8; i++)
		r.v[i] = a.v[i] < b.v[i] ? -1 : 0;
	return r;
}
inline Mask8 operator!=(Float8 a, Float8 b)
{
	Mask8 r;
	for (int i = 0; i < 8; i++)
		r.v[i] = a.v[i] != b.v[i] ? -1 : 0;
	return r;
}
inline Mask8 operator&(Mask8 a, Mask8 b)
{
	Mask8 r;
	for (int i = 0; i < 8; i++)
		r.v[i] = a.v[i] & b.v[i];
	return r;
}
inline Mask8 operator|(Mask8 a, Mask8 b)
{
	Mask8 r;
	for (int i = 0; i < 8; i++)
		r.v[i] = a.v[i] | b.v[i];
	return r;
}
inline Mask8 operator~(Mask8 a)
{
	Mask8 r;
	for (int i = 0; i < 8; i++)
		r.v[i] = ~a.v[i];
	return r;
}

inline Float8 select8(Mask8 m, Float8 ifTrue, Float8 ifFalse)
{
	Float8 r;
	for (int i = 0; i < 8; i++)
		r.v[i] = m.v[i] ? ifTrue.v[i] : ifFalse.v[i];
	return r;
}
inline bool any8(Mask8 m)
{
	for (int i = 0; i < 8; i++)
		if (m.v[i])
			return true;
	return false;
}
inline Float8 vsqrt8(Float8 a)
{
	Float8 r;
	for (int i = 0; i < 8; i++)
		r.v[i] = std::sqrt(a.v[i]);
	return r;
}
inline Float8 vmax8(Float8 a, Float8 b) { return select8((a > b) | (b != b), a, b); }
inline Float8 vmin8(Float8 a, Float8 b) { return select8((a < b) | (b != b), a, b); }

inline void transposeIn8(const float* const p[8], Float8& x, Float8& y, Float8& z, Float8& w)
{
	for (int i = 0; i < 8; i++)
	{
		x.v[i] = p[i][0];
		y.v[i] = p[i][1];
		z.v[i] = p[i][2];
		w.v[i] = p[i][3];
	}
}

inline void transposeOut8(Float8 x, Float8 y, Float8 z, float* const p[8], unsigned mask)
{
	for (int i = 0; i < 8; i++)
		if (mask & (1u << i))
		{
			p[i][0] = x.v[i];
			p[i][1] = y.v[i];
			p[i][2] = z.v[i];
			p[i][3] = 0.f;
		}
}

inline void hminmaxPair8(Float8 mnA, Float8 mxA, Float8 mnB, Float8 mxB, float& min0, float& max0, float& min1, float& max1)
{
	min0 = mnA.v[0];
	max0 = mxA.v[0];
	min1 = mnB.v[0];
	max1 = mxB.v[0];
	for (int i = 1; i < 8; i++)
	{
		if (mnA.v[i] < min0) min0 = mnA.v[i];
		if (mxA.v[i] > max0) max0 = mxA.v[i];
		if (mnB.v[i] < min1) min1 = mnB.v[i];
		if (mxB.v[i] > max1) max1 = mxB.v[i];
	}
}

#endif

}  // namespace b4_cpu

#endif  // B4_CPU_SIMD8_H
