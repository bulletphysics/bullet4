// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
Bullet 4 — Cross-platform deterministic single-precision transcendentals.

Uses only IEEE-754 +, -, *, /, sqrtf, and bit manipulation (zero libm calls),
guaranteeing bit-for-bit identical results across x86-64, ARM64, GCC, Clang,
Apple Clang, MSVC, and CUDA when compiled without FMA contraction
(-ffp-contract=off / /fp:precise / --fmad=false).

Approximations follow Cephes / Jolt / Cody-Waite range reduction (~1-2 ULP).
*/
#ifndef B4_COMMON_DETERMINISTIC_MATH_H
#define B4_COMMON_DETERMINISTIC_MATH_H

#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#define B4_DET_HD __host__ __device__ inline
#else
#define B4_DET_HD inline
#endif

namespace b4_det_math
{

B4_DET_HD uint32_t floatToBits(float x)
{
	uint32_t u = 0;
	std::memcpy(&u, &x, sizeof(u));
	return u;
}

B4_DET_HD float bitsToFloat(uint32_t u)
{
	float x = 0.f;
	std::memcpy(&x, &u, sizeof(x));
	return x;
}

B4_DET_HD float absf(float x) { return bitsToFloat(floatToBits(x) & 0x7fffffffu); }

// ---------------------------------------------------------------------------
// sincosf / sinf / cosf / tanf — Cody-Waite reduction + Cephes minimax
// ---------------------------------------------------------------------------

B4_DET_HD void sincosf(float x, float* outSin, float* outCos)
{
	constexpr float kFourOverPi = 1.2732395447351626861510701069801f;
	constexpr float kDp1 = 0.78515625f;
	constexpr float kDp2 = 2.4187564849853515625e-4f;
	constexpr float kDp3 = 3.77489497744594108e-8f;

	const uint32_t origBits = floatToBits(x);
	const uint32_t signBit = origBits & 0x80000000u;
	float ax = bitsToFloat(origBits & 0x7fffffffu);

	// Quadrant index q = round(ax / (pi/4)), adjusted to multiple of 2 -> pi/2 octants.
	int j = static_cast<int>(ax * kFourOverPi);
	j = (j + 1) & ~1;
	const float y = static_cast<float>(j);

	// Cody-Waite extended-precision argument reduction: r = ax - y * (pi/4).
	const float r = ((ax - y * kDp1) - y * kDp2) - y * kDp3;
	const float z = r * r;

	// Minimax polynomials on [-pi/4, pi/4]:
	// sin(r) ~ r + r^3 * (-1/6 + z*(1/120 + z*(-1/5040)))
	// cos(r) ~ 1 - 0.5*z + z^2 * (1/24 + z*(-1/720 + z*(1/40320)))
	const float sPoly = ((-1.9515295891e-4f * z + 8.3321608736e-3f) * z - 1.6666654611e-1f) * z * r + r;
	const float cPoly = ((2.443315711809948e-5f * z - 1.388731625493765e-3f) * z + 4.166664568298827e-2f) * z * z -
						0.5f * z + 1.0f;

	const int quad = j & 7;  // 0, 2, 4, 6
	const bool swap = (quad == 2 || quad == 6);
	const bool negSin = (quad == 4 || quad == 6);
	const bool negCos = (quad == 2 || quad == 4);

	float s = swap ? cPoly : sPoly;
	float c = swap ? sPoly : cPoly;

	uint32_t sBits = floatToBits(s) ^ signBit ^ (negSin ? 0x80000000u : 0u);
	uint32_t cBits = floatToBits(c) ^ (negCos ? 0x80000000u : 0u);

	*outSin = bitsToFloat(sBits);
	*outCos = bitsToFloat(cBits);
}

B4_DET_HD float sinf(float x)
{
	float s, c;
	sincosf(x, &s, &c);
	return s;
}

B4_DET_HD float cosf(float x)
{
	float s, c;
	sincosf(x, &s, &c);
	return c;
}

B4_DET_HD float tanf(float x)
{
	float s, c;
	sincosf(x, &s, &c);
	return s / c;
}

// ---------------------------------------------------------------------------
// atanf / atan2f / asinf / acosf — Cephes minimax on [0, tan(pi/8)]
// ---------------------------------------------------------------------------

B4_DET_HD float atanf(float x)
{
	constexpr float kPiOver2 = 1.5707963267948966f;
	constexpr float kPiOver4 = 0.7853981633974483f;
	constexpr float kTan3PiOver8 = 2.414213562373095f;
	constexpr float kTanPiOver8 = 0.4142135623730950f;

	const uint32_t bits = floatToBits(x);
	const uint32_t signBit = bits & 0x80000000u;
	float ax = bitsToFloat(bits & 0x7fffffffu);

	float y = 0.f;
	if (ax > kTan3PiOver8)
	{
		y = kPiOver2;
		ax = -1.f / ax;
	}
	else if (ax > kTanPiOver8)
	{
		y = kPiOver4;
		ax = (ax - 1.f) / (ax + 1.f);
	}

	const float z = ax * ax;
	const float p = (((8.05374449538e-2f * z - 1.38776856032e-1f) * z + 1.99777106478e-1f) * z - 3.33329491539e-1f) *
						z * ax +
					ax;
	const float res = y + p;
	return bitsToFloat(floatToBits(res) ^ signBit);
}

B4_DET_HD float atan2f(float y, float x)
{
	constexpr float kPi = 3.1415926535897932f;
	constexpr float kPiOver2 = 1.5707963267948966f;

	if (x == 0.f && y == 0.f)
		return 0.f;
	if (x == 0.f)
		return y > 0.f ? kPiOver2 : -kPiOver2;
	if (y == 0.f)
		return x >= 0.f ? 0.f : kPi;

	const float ax = absf(x);
	const float ay = absf(y);
	float angle;
	if (ax >= ay)
	{
		angle = atanf(y / x);
		if (x < 0.f)
			angle = (y >= 0.f) ? (angle + kPi) : (angle - kPi);
	}
	else
	{
		angle = (y > 0.f ? kPiOver2 : -kPiOver2) - atanf(x / y);
	}
	return angle;
}

B4_DET_HD float asinf(float x)
{
	if (x <= -1.f)
		return -1.5707963267948966f;
	if (x >= 1.f)
		return 1.5707963267948966f;
	const float d = 1.f - x * x;
	return atan2f(x, d > 0.f ? std::sqrt(d) : 0.f);
}

B4_DET_HD float acosf(float x)
{
	if (x <= -1.f)
		return 3.1415926535897932f;
	if (x >= 1.f)
		return 0.f;
	const float d = 1.f - x * x;
	return atan2f(d > 0.f ? std::sqrt(d) : 0.f, x);
}

// ---------------------------------------------------------------------------
// expf / logf / powf — IEEE-754 range reduction + Cephes minimax
// ---------------------------------------------------------------------------

B4_DET_HD float expf(float x)
{
	constexpr float kLog2E = 1.44269504088896341f;
	constexpr float kLn2Hi = 0.693359375f;
	constexpr float kLn2Lo = -2.12194440e-4f;

	if (x > 88.3762626647949f)
		return bitsToFloat(0x7f800000u);  // +inf
	if (x < -87.3365447505531f)
		return 0.f;

	// n = round(x / ln(2))
	const float fn = x * kLog2E;
	const int n = static_cast<int>(fn >= 0.f ? (fn + 0.5f) : (fn - 0.5f));
	const float nf = static_cast<float>(n);

	// r = x - n * ln(2) in [-ln(2)/2, ln(2)/2]
	const float r = (x - nf * kLn2Hi) - nf * kLn2Lo;
	const float r2 = r * r;

	const float p = (((((1.9875691500e-4f * r + 1.3981999507e-3f) * r + 8.3334519073e-3f) * r + 4.1665795894e-2f) * r +
					  1.6666665459e-1f) *
						 r +
					 5.0000001201e-1f) *
						r2 +
					r + 1.0f;

	// Scale by 2^n safely without overflowing/underflowing the exponent field.
	if (n > 127)
	{
		const uint32_t s1 = static_cast<uint32_t>(n - 64 + 127) << 23;
		const uint32_t s2 = static_cast<uint32_t>(64 + 127) << 23;
		return (p * bitsToFloat(s1)) * bitsToFloat(s2);
	}
	if (n < -126)
	{
		const uint32_t s1 = static_cast<uint32_t>(n + 64 + 127) << 23;
		const uint32_t s2 = static_cast<uint32_t>(-64 + 127) << 23;
		return (p * bitsToFloat(s1)) * bitsToFloat(s2);
	}
	const uint32_t pow2n = static_cast<uint32_t>(n + 127) << 23;
	return p * bitsToFloat(pow2n);
}

B4_DET_HD float logf(float x)
{
	if (x <= 0.f)
		return x == 0.f ? bitsToFloat(0xff800000u) : bitsToFloat(0x7fc00000u);

	constexpr float kSqrtHalf = 0.707106781186547524f;
	constexpr float kLn2Hi = 0.693359375f;
	constexpr float kLn2Lo = -2.12194440e-4f;

	uint32_t bits = floatToBits(x);
	int e = static_cast<int>((bits >> 23) & 0xffu) - 126;
	// Mantissa in [0.5, 1.0).
	float m = bitsToFloat((bits & 0x007fffffu) | 0x3f000000u);

	if (m < kSqrtHalf)
	{
		e -= 1;
		m = m + m;
	}
	const float u = m - 1.0f;
	const float u2 = u * u;

	const float p =
		((((((((7.0376836292e-2f * u - 1.1514610310e-1f) * u + 1.1676998740e-1f) * u - 1.2420140846e-1f) * u +
			1.4249322787e-1f) *
			   u -
		   1.6668057665e-1f) *
			  u +
		  2.0000714765e-1f) *
			 u -
		 2.4999993993e-1f) *
			u +
		 3.3333331174e-1f) *
			u * u2 -
		0.5f * u2 + u;

	const float ef = static_cast<float>(e);
	return p + ef * kLn2Lo + ef * kLn2Hi;
}

B4_DET_HD float powf(float a, float b)
{
	if (b == 0.f || a == 1.f)
		return 1.f;
	if (a == 0.f)
		return b > 0.f ? 0.f : bitsToFloat(0x7f800000u);
	if (b == 1.f)
		return a;
	if (b == 2.f)
		return a * a;
	if (a < 0.f)
	{
		const int bi = static_cast<int>(b);
		if (static_cast<float>(bi) == b)
		{
			const float mag = expf(b * logf(-a));
			return (bi & 1) ? -mag : mag;
		}
		return bitsToFloat(0x7fc00000u);  // NaN
	}
	return expf(b * logf(a));
}

}  // namespace b4_det_math

#undef B4_DET_HD
#endif  // B4_COMMON_DETERMINISTIC_MATH_H
