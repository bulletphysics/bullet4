/*
Copyright (c) 2003-2013 Gino van den Bergen / Erwin Coumans  http://bulletphysics.org

This software is provided 'as-is', without any express or implied warranty.
In no event will the authors be held liable for any damages arising from the use of this software.
Permission is granted to anyone to use this software for any purpose, 
including commercial applications, and to alter it and redistribute it freely, 
subject to the following restrictions:

1. The origin of this software must not be misrepresented; you must not claim that you wrote the original software. If you use this software in a product, an acknowledgment in the product documentation would be appreciated but is not required.
2. Altered source versions must be plainly marked as such, and must not be misrepresented as being the original software.
3. This notice may not be removed or altered from any source distribution.
*/

#ifndef B4_SCALAR_H
#define B4_SCALAR_H

#ifdef B4_MANAGED_CODE
//Aligned data types not supported in managed code
#pragma unmanaged
#endif

#include <math.h>
#include <stdlib.h>  //size_t for MSVC 6.0
#include <float.h>

//Original repository is at http://github.com/erwincoumans/bullet3
#define B4_BULLET_VERSION 400
#define B4_VERSION_STRING "4.0.0-alpha"

inline int b4_GetVersion()
{
	return B4_BULLET_VERSION;
}

#if defined(DEBUG) || defined(_DEBUG)
#define B4_DEBUG
#endif

#include "logging.h"  //for MMP_Error

#undef b4_Assert

#ifdef _WIN32

#if  defined(__GNUC__)	// it should handle both MINGW and CYGWIN
#define B4_FORCE_INLINE             __inline__ __attribute__((always_inline))
#define B4_ATTRIBUTE_ALIGNED16(a)   a __attribute__((aligned(16)))
#define B4_ATTRIBUTE_ALIGNED64(a)   a __attribute__((aligned(64)))
#define B4_ATTRIBUTE_ALIGNED128(a)  a __attribute__((aligned(128)))
#elif ( defined(_MSC_VER) && _MSC_VER < 1300 )
#define B4_FORCE_INLINE inline
#define B4_ATTRIBUTE_ALIGNED16(a) a
#define B4_ATTRIBUTE_ALIGNED64(a) a
#define B4_ATTRIBUTE_ALIGNED128(a) a
#else
//#define B4_HAS_ALIGNED_ALLOCATOR
#pragma warning(disable : 4324)  // disable padding warning
//			#pragma warning(disable:4530) // Disable the exception disable but used in MSCV Stl warning.
#pragma warning(disable : 4996)  //Turn off warnings about deprecated C routines
//			#pragma warning(disable:4786) // Disable the "debug name too long" warning

#define B4_FORCE_INLINE __forceinline
#define B4_ATTRIBUTE_ALIGNED16(a) __declspec(align(16)) a
#define B4_ATTRIBUTE_ALIGNED64(a) __declspec(align(64)) a
#define B4_ATTRIBUTE_ALIGNED128(a) __declspec(align(128)) a
#ifdef _XBOX
#define B4_USE_VMX128

#include <ppcintrinsics.h>
#define B4_HAVE_NATIVE_FSEL
#define b4_Fsel(a, b, c) __fsel((a), (b), (c))
#else

#if (defined(_WIN32) && (_MSC_VER) && _MSC_VER >= 1400) && (!defined(B4_USE_DOUBLE_PRECISION))
#if (defined(_M_IX86) || defined(_M_X64))


#ifdef __clang__
//#define B4_NO_SIMD_OPERATOR_OVERLOADS
#define B4_DISABLE_SSE
#endif //__clang__

#ifndef B4_DISABLE_SSE
#define B4_USE_SSE
#endif //B4_DISABLE_SSE

#ifdef B4_USE_SSE
//B4_USE_SSE_IN_API is disabled under Windows by default, because
//it makes it harder to integrate Bullet into your application under Windows
//(structured embedding Bullet structs/classes need to be 16-byte aligned)
//with relatively little performance gain
//If you are not embedded Bullet data in your classes, or make sure that you align those classes on 16-byte boundaries
//you can manually enable this line or set it in the build system for a bit of performance gain (a few percent, dependent on usage)
//#define B4_USE_SSE_IN_API
#endif  //B4_USE_SSE
#include <emmintrin.h>
#endif
#endif

#endif  //_XBOX

#endif  //__MINGW32__

#ifdef B4_DEBUG
#ifdef _MSC_VER
#include <stdio.h>
#define b4_Assert(x) { if(!(x)){b4_Error("Assert " __FILE__ ":%u (%s)\n", __LINE__, #x);__debugbreak();	}}
#else  //_MSC_VER
#include <assert.h>
#define b4_Assert assert
#endif  //_MSC_VER
#else
#define b4_Assert(x)
#endif
//b4_FullAssert is optional, slows down a lot
#define b4_FullAssert(x)

#define b4_Likely(_c) _c
#define b4_Unlikely(_c) _c

#else

#if defined(__CELLOS_LV2__)
#define B4_FORCE_INLINE inline __attribute__((always_inline))
#define B4_ATTRIBUTE_ALIGNED16(a) a __attribute__((aligned(16)))
#define B4_ATTRIBUTE_ALIGNED64(a) a __attribute__((aligned(64)))
#define B4_ATTRIBUTE_ALIGNED128(a) a __attribute__((aligned(128)))
#ifndef assert
#include <assert.h>
#endif
#ifdef B4_DEBUG
#ifdef __SPU__
#include <spu_printf.h>
#define printf spu_printf
#define b4_Assert(x)               \
	{                             \
		if (!(x))                 \
		{                         \
			b4_Error(              \
				"Assert "__FILE__ \
				":%u (" #x ")\n", \
				__LINE__);        \
			spu_hcmpeq(0, 0);     \
		}                         \
	}
#else
#define b4_Assert assert
#endif

#else
#define b4_Assert(x)
#endif
//b4_FullAssert is optional, slows down a lot
#define b4_FullAssert(x)

#define b4_Likely(_c) _c
#define b4_Unlikely(_c) _c

#else

#ifdef USE_LIBSPE2

#define B4_FORCE_INLINE __inline
#define B4_ATTRIBUTE_ALIGNED16(a) a __attribute__((aligned(16)))
#define B4_ATTRIBUTE_ALIGNED64(a) a __attribute__((aligned(64)))
#define B4_ATTRIBUTE_ALIGNED128(a) a __attribute__((aligned(128)))
#ifndef assert
#include <assert.h>
#endif
#ifdef B4_DEBUG
#define b4_Assert assert
#else
#define b4_Assert(x)
#endif
//b4_FullAssert is optional, slows down a lot
#define b4_FullAssert(x)

#define b4_Likely(_c) __builtin_expect((_c), 1)
#define b4_Unlikely(_c) __builtin_expect((_c), 0)

#else
//non-windows systems

#if (defined(__APPLE__) && (!defined(B4_USE_DOUBLE_PRECISION)))
#if defined(__i386__) || defined(__x86_64__)
#define B4_USE_SSE
//B4_USE_SSE_IN_API is enabled on Mac OSX by default, because memory is automatically aligned on 16-byte boundaries
//if apps run into issues, we will disable the next line
#define B4_USE_SSE_IN_API
#ifdef B4_USE_SSE
// include appropriate SSE level
#if defined(__SSE4_1__)
#include <smmintrin.h>
#elif defined(__SSSE3__)
#include <tmmintrin.h>
#elif defined(__SSE3__)
#include <pmmintrin.h>
#else
#include <emmintrin.h>
#endif
#endif  //B4_USE_SSE
#elif defined(__armv7__)
#ifdef __clang__
#define B4_USE_NEON 1

#if defined B4_USE_NEON && defined(__clang__)
#include <arm_neon.h>
#endif  //B4_USE_NEON
#endif  //__clang__
#endif  //__arm__

#define B4_FORCE_INLINE inline __attribute__((always_inline))
///@todo: check out alignment methods for other platforms/compilers
#define B4_ATTRIBUTE_ALIGNED16(a) a __attribute__((aligned(16)))
#define B4_ATTRIBUTE_ALIGNED64(a) a __attribute__((aligned(64)))
#define B4_ATTRIBUTE_ALIGNED128(a) a __attribute__((aligned(128)))
#ifndef assert
#include <assert.h>
#endif

#if defined(DEBUG) || defined(_DEBUG)
#if defined(__i386__) || defined(__x86_64__)
#include <stdio.h>
#define b4_Assert(x)                                                             \
	{                                                                           \
		if (!(x))                                                               \
		{                                                                       \
			b4_Error("Assert %s in line %d, file %s\n", #x, __LINE__, __FILE__); \
			asm volatile("int3");                                               \
		}                                                                       \
	}
#else  //defined (__i386__) || defined (__x86_64__)
#define b4_Assert assert
#endif  //defined (__i386__) || defined (__x86_64__)
#else   //defined(DEBUG) || defined (_DEBUG)
#define b4_Assert(x)
#endif  //defined(DEBUG) || defined (_DEBUG)

//b4_FullAssert is optional, slows down a lot
#define b4_FullAssert(x)
#define b4_Likely(_c) _c
#define b4_Unlikely(_c) _c

#else

#define B4_FORCE_INLINE inline
///@todo: check out alignment methods for other platforms/compilers
#define B4_ATTRIBUTE_ALIGNED16(a) a __attribute__((aligned(16)))
#define B4_ATTRIBUTE_ALIGNED64(a) a __attribute__((aligned(64)))
#define B4_ATTRIBUTE_ALIGNED128(a) a __attribute__((aligned(128)))
///#define B4_ATTRIBUTE_ALIGNED16(a) a
///#define B4_ATTRIBUTE_ALIGNED64(a) a
///#define B4_ATTRIBUTE_ALIGNED128(a) a
#ifndef assert
#include <assert.h>
#endif

#if defined(DEBUG) || defined(_DEBUG)
#define b4_Assert assert
#else
#define b4_Assert(x)
#endif

//b4_FullAssert is optional, slows down a lot
#define b4_FullAssert(x)
#define b4_Likely(_c) _c
#define b4_Unlikely(_c) _c
#endif  //__APPLE__

#endif  // LIBSPE2

#endif  //__CELLOS_LV2__
#endif

///The b4_Scalar type abstracts floating point numbers, to easily switch between double and single floating point precision.
#undef B4_LARGE_FLOAT
#if defined(B4_USE_DOUBLE_PRECISION)
typedef double b4_Scalar;
//this number could be bigger in double precision
#define B4_LARGE_FLOAT 1e30
#else
typedef float b4_Scalar;
//keep B4_LARGE_FLOAT*B4_LARGE_FLOAT < FLT_MAX
#define B4_LARGE_FLOAT 1e18f
#endif

#ifdef B4_USE_SSE
typedef __m128 b4_SimdFloat4;
#endif  //B4_USE_SSE

#if defined B4_USE_SSE_IN_API && defined(B4_USE_SSE)
#ifdef _WIN32

#ifndef B4_NAN
static int b4_NanMask = 0x7F800001;
#define B4_NAN (*(float *)&b4_NanMask)
#endif

#ifndef B4_INFINITY_MASK
static int b4_InfinityMask = 0x7F800000;
#define B4_INFINITY_MASK (*(float *)&b4_InfinityMask)
#endif
#ifndef B4_NO_SIMD_OPERATOR_OVERLOADS
inline __m128 operator+(const __m128 A, const __m128 B)
{
	return _mm_add_ps(A, B);
}

inline __m128 operator-(const __m128 A, const __m128 B)
{
	return _mm_sub_ps(A, B);
}

inline __m128 operator*(const __m128 A, const __m128 B)
{
	return _mm_mul_ps(A, B);
}
#endif //B4_NO_SIMD_OPERATOR_OVERLOADS
#define b4_CastfTo128i(a) (_mm_castps_si128(a))
#define b4_CastfTo128d(a) (_mm_castps_pd(a))
#define b4_CastiTo128f(a) (_mm_castsi128_ps(a))
#define b4_CastdTo128f(a) (_mm_castpd_ps(a))
#define b4_CastdTo128i(a) (_mm_castpd_si128(a))
#define b4_Assign128(r0, r1, r2, r3) _mm_setr_ps(r0, r1, r2, r3)

#else  //_WIN32

#define b4_CastfTo128i(a) ((__m128i)(a))
#define b4_CastfTo128d(a) ((__m128d)(a))
#define b4_CastiTo128f(a) ((__m128)(a))
#define b4_CastdTo128f(a) ((__m128)(a))
#define b4_CastdTo128i(a) ((__m128i)(a))
#define b4_Assign128(r0, r1, r2, r3) \
	(__m128) { r0, r1, r2, r3 }
#endif  //_WIN32
#endif  //B4_USE_SSE_IN_API

#ifdef B4_USE_NEON
#include <arm_neon.h>

typedef float32x4_t b4_SimdFloat4;
#undef B4_INFINITY
#define B4_INFINITY INFINITY
#define B4_NAN NAN
#define b4_Assign128(r0, r1, r2, r3) \
	(float32x4_t) { r0, r1, r2, r3 }
#endif

#define B4_DECLARE_ALIGNED_ALLOCATOR()                                                                   \
	B4_FORCE_INLINE void *operator new(size_t sizeInBytes) { return b4_AlignedAlloc(sizeInBytes, 16); }   \
	B4_FORCE_INLINE void operator delete(void *ptr) { b4_AlignedFree(ptr); }                              \
	B4_FORCE_INLINE void *operator new(size_t, void *ptr) { return ptr; }                                \
	B4_FORCE_INLINE void operator delete(void *, void *) {}                                              \
	B4_FORCE_INLINE void *operator new[](size_t sizeInBytes) { return b4_AlignedAlloc(sizeInBytes, 16); } \
	B4_FORCE_INLINE void operator delete[](void *ptr) { b4_AlignedFree(ptr); }                            \
	B4_FORCE_INLINE void *operator new[](size_t, void *ptr) { return ptr; }                              \
	B4_FORCE_INLINE void operator delete[](void *, void *) {}

#if defined(B4_CROSS_PLATFORM_DETERMINISTIC)
#include "bullet4/common/deterministic_math.h"
#endif

/// Returns true when the Bullet4 library was built with B4_CROSS_PLATFORM_DETERMINISTIC=ON.
bool b4_IsCrossPlatformDeterministic();

#undef b4_Sqrt
#undef b4_Fabs
#undef b4_Sin
#undef b4_Cos

#if defined(B4_USE_DOUBLE_PRECISION) || defined(B4_FORCE_DOUBLE_FUNCTIONS)

B4_FORCE_INLINE b4_Scalar b4_Sqrt(b4_Scalar x)
{
	return sqrt(x);
}
B4_FORCE_INLINE b4_Scalar b4_Fabs(b4_Scalar x) { return fabs(x); }
B4_FORCE_INLINE b4_Scalar b4_Cos(b4_Scalar x) { return cos(x); }
B4_FORCE_INLINE b4_Scalar b4_Sin(b4_Scalar x) { return sin(x); }
B4_FORCE_INLINE b4_Scalar b4_Tan(b4_Scalar x) { return tan(x); }
B4_FORCE_INLINE b4_Scalar b4_Acos(b4_Scalar x)
{
	if (x < b4_Scalar(-1)) x = b4_Scalar(-1);
	if (x > b4_Scalar(1)) x = b4_Scalar(1);
	return acos(x);
}
B4_FORCE_INLINE b4_Scalar b4_Asin(b4_Scalar x)
{
	if (x < b4_Scalar(-1)) x = b4_Scalar(-1);
	if (x > b4_Scalar(1)) x = b4_Scalar(1);
	return asin(x);
}
B4_FORCE_INLINE b4_Scalar b4_Atan(b4_Scalar x) { return atan(x); }
B4_FORCE_INLINE b4_Scalar b4_Atan2(b4_Scalar x, b4_Scalar y) { return atan2(x, y); }
B4_FORCE_INLINE b4_Scalar b4_Exp(b4_Scalar x) { return exp(x); }
B4_FORCE_INLINE b4_Scalar b4_Log(b4_Scalar x) { return log(x); }
B4_FORCE_INLINE b4_Scalar b4_Pow(b4_Scalar x, b4_Scalar y) { return pow(x, y); }
B4_FORCE_INLINE b4_Scalar b4_Fmod(b4_Scalar x, b4_Scalar y) { return fmod(x, y); }

#else

B4_FORCE_INLINE b4_Scalar b4_Sqrt(b4_Scalar y)
{
#ifdef USE_APPROXIMATION
	double x, z, tempf;
	unsigned long *tfptr = ((unsigned long *)&tempf) + 1;

	tempf = y;
	*tfptr = (0xbfcdd90a - *tfptr) >> 1; /* estimate of 1/sqrt(y) */
	x = tempf;
	z = y * b4_Scalar(0.5);
	x = (b4_Scalar(1.5) * x) - (x * x) * (x * z); /* iteration formula     */
	x = (b4_Scalar(1.5) * x) - (x * x) * (x * z);
	x = (b4_Scalar(1.5) * x) - (x * x) * (x * z);
	x = (b4_Scalar(1.5) * x) - (x * x) * (x * z);
	x = (b4_Scalar(1.5) * x) - (x * x) * (x * z);
	return x * y;
#else
	return sqrtf(y);
#endif
}
B4_FORCE_INLINE b4_Scalar b4_Fabs(b4_Scalar x) { return fabsf(x); }
#if defined(B4_CROSS_PLATFORM_DETERMINISTIC)
B4_FORCE_INLINE b4_Scalar b4_Cos(b4_Scalar x) { return b4_det_math::cosf(x); }
B4_FORCE_INLINE b4_Scalar b4_Sin(b4_Scalar x) { return b4_det_math::sinf(x); }
B4_FORCE_INLINE b4_Scalar b4_Tan(b4_Scalar x) { return b4_det_math::tanf(x); }
B4_FORCE_INLINE b4_Scalar b4_Acos(b4_Scalar x) { return b4_det_math::acosf(x); }
B4_FORCE_INLINE b4_Scalar b4_Asin(b4_Scalar x) { return b4_det_math::asinf(x); }
B4_FORCE_INLINE b4_Scalar b4_Atan(b4_Scalar x) { return b4_det_math::atanf(x); }
B4_FORCE_INLINE b4_Scalar b4_Atan2(b4_Scalar x, b4_Scalar y) { return b4_det_math::atan2f(x, y); }
B4_FORCE_INLINE b4_Scalar b4_Exp(b4_Scalar x) { return b4_det_math::expf(x); }
B4_FORCE_INLINE b4_Scalar b4_Log(b4_Scalar x) { return b4_det_math::logf(x); }
B4_FORCE_INLINE b4_Scalar b4_Pow(b4_Scalar x, b4_Scalar y) { return b4_det_math::powf(x, y); }
#else
B4_FORCE_INLINE b4_Scalar b4_Cos(b4_Scalar x) { return cosf(x); }
B4_FORCE_INLINE b4_Scalar b4_Sin(b4_Scalar x) { return sinf(x); }
B4_FORCE_INLINE b4_Scalar b4_Tan(b4_Scalar x) { return tanf(x); }
B4_FORCE_INLINE b4_Scalar b4_Acos(b4_Scalar x)
{
	if (x < b4_Scalar(-1))
		x = b4_Scalar(-1);
	if (x > b4_Scalar(1))
		x = b4_Scalar(1);
	return acosf(x);
}
B4_FORCE_INLINE b4_Scalar b4_Asin(b4_Scalar x)
{
	if (x < b4_Scalar(-1))
		x = b4_Scalar(-1);
	if (x > b4_Scalar(1))
		x = b4_Scalar(1);
	return asinf(x);
}
B4_FORCE_INLINE b4_Scalar b4_Atan(b4_Scalar x) { return atanf(x); }
B4_FORCE_INLINE b4_Scalar b4_Atan2(b4_Scalar x, b4_Scalar y) { return atan2f(x, y); }
B4_FORCE_INLINE b4_Scalar b4_Exp(b4_Scalar x) { return expf(x); }
B4_FORCE_INLINE b4_Scalar b4_Log(b4_Scalar x) { return logf(x); }
B4_FORCE_INLINE b4_Scalar b4_Pow(b4_Scalar x, b4_Scalar y) { return powf(x, y); }
#endif
B4_FORCE_INLINE b4_Scalar b4_Fmod(b4_Scalar x, b4_Scalar y) { return fmodf(x, y); }

#endif

#define B4_2_PI b4_Scalar(6.283185307179586232)
#define B4_PI (B4_2_PI * b4_Scalar(0.5))
#define B4_HALF_PI (B4_2_PI * b4_Scalar(0.25))
#define B4_RADS_PER_DEG (B4_2_PI / b4_Scalar(360.0))
#define B4_DEGS_PER_RAD (b4_Scalar(360.0) / B4_2_PI)
#define B4_SQRT12 b4_Scalar(0.7071067811865475244008443621048490)

#define b4_RecipSqrt(x) ((b4_Scalar)(b4_Scalar(1.0) / b4_Sqrt(b4_Scalar(x)))) /* reciprocal square root */

#undef B4_EPSILON
#undef B4_INFINITY
#ifdef B4_USE_DOUBLE_PRECISION
#define B4_EPSILON DBL_EPSILON
#define B4_INFINITY DBL_MAX
#else
#define B4_EPSILON FLT_EPSILON
#define B4_INFINITY FLT_MAX
#endif

B4_FORCE_INLINE b4_Scalar b4_Atan2Fast(b4_Scalar y, b4_Scalar x)
{
	b4_Scalar coeff_1 = B4_PI / 4.0f;
	b4_Scalar coeff_2 = 3.0f * coeff_1;
	b4_Scalar abs_y = b4_Fabs(y);
	b4_Scalar angle;
	if (x >= 0.0f)
	{
		b4_Scalar r = (x - abs_y) / (x + abs_y);
		angle = coeff_1 - coeff_1 * r;
	}
	else
	{
		b4_Scalar r = (x + abs_y) / (abs_y - x);
		angle = coeff_2 - coeff_1 * r;
	}
	return (y < 0.0f) ? -angle : angle;
}

B4_FORCE_INLINE bool b4_FuzzyZero(b4_Scalar x) { return b4_Fabs(x) < B4_EPSILON; }

B4_FORCE_INLINE bool b4_Equal(b4_Scalar a, b4_Scalar eps)
{
	return (((a) <= eps) && !((a) < -eps));
}
B4_FORCE_INLINE bool b4_GreaterEqual(b4_Scalar a, b4_Scalar eps)
{
	return (!((a) <= eps));
}

B4_FORCE_INLINE int b4_IsNegative(b4_Scalar x)
{
	return x < b4_Scalar(0.0) ? 1 : 0;
}

B4_FORCE_INLINE b4_Scalar b4_Radians(b4_Scalar x) { return x * B4_RADS_PER_DEG; }
B4_FORCE_INLINE b4_Scalar b4_Degrees(b4_Scalar x) { return x * B4_DEGS_PER_RAD; }

#define B4_DECLARE_HANDLE(name) \
	typedef struct name##__     \
	{                           \
		int unused;             \
	} * name

#ifndef b4_Fsel
B4_FORCE_INLINE b4_Scalar b4_Fsel(b4_Scalar a, b4_Scalar b, b4_Scalar c)
{
	return a >= 0 ? b : c;
}
#endif
#define b4_Fsels(a, b, c) (b4_Scalar) b4_Fsel(a, b, c)

B4_FORCE_INLINE bool b4_MachineIsLittleEndian()
{
	long int i = 1;
	const char *p = (const char *)&i;
	if (p[0] == 1)  // Lowest address contains the least significant byte
		return true;
	else
		return false;
}

///b4_Select avoids branches, which makes performance much better for consoles like Playstation 3 and XBox 360
///Thanks Phil Knight. See also http://www.cellperformance.com/articles/2006/04/more_techniques_for_eliminatin_1.html
B4_FORCE_INLINE unsigned b4_Select(unsigned condition, unsigned valueIfConditionNonZero, unsigned valueIfConditionZero)
{
	// Set testNz to 0xFFFFFFFF if condition is nonzero, 0x00000000 if condition is zero
	// Rely on positive value or'ed with its negative having sign bit on
	// and zero value or'ed with its negative (which is still zero) having sign bit off
	// Use arithmetic shift right, shifting the sign bit through all 32 bits
	unsigned testNz = (unsigned)(((int)condition | -(int)condition) >> 31);
	unsigned testEqz = ~testNz;
	return ((valueIfConditionNonZero & testNz) | (valueIfConditionZero & testEqz));
}
B4_FORCE_INLINE int b4_Select(unsigned condition, int valueIfConditionNonZero, int valueIfConditionZero)
{
	unsigned testNz = (unsigned)(((int)condition | -(int)condition) >> 31);
	unsigned testEqz = ~testNz;
	return static_cast<int>((valueIfConditionNonZero & testNz) | (valueIfConditionZero & testEqz));
}
B4_FORCE_INLINE float b4_Select(unsigned condition, float valueIfConditionNonZero, float valueIfConditionZero)
{
#ifdef B4_HAVE_NATIVE_FSEL
	return (float)b4_Fsel((b4_Scalar)condition - b4_Scalar(1.0f), valueIfConditionNonZero, valueIfConditionZero);
#else
	return (condition != 0) ? valueIfConditionNonZero : valueIfConditionZero;
#endif
}

template <typename T>
B4_FORCE_INLINE void b4_Swap(T &a, T &b)
{
	T tmp = a;
	a = b;
	b = tmp;
}

//PCK: endian swapping functions
B4_FORCE_INLINE unsigned b4_SwapEndian(unsigned val)
{
	return (((val & 0xff000000) >> 24) | ((val & 0x00ff0000) >> 8) | ((val & 0x0000ff00) << 8) | ((val & 0x000000ff) << 24));
}

B4_FORCE_INLINE unsigned short b4_SwapEndian(unsigned short val)
{
	return static_cast<unsigned short>(((val & 0xff00) >> 8) | ((val & 0x00ff) << 8));
}

B4_FORCE_INLINE unsigned b4_SwapEndian(int val)
{
	return b4_SwapEndian((unsigned)val);
}

B4_FORCE_INLINE unsigned short b4_SwapEndian(short val)
{
	return b4_SwapEndian((unsigned short)val);
}

///b4_SwapFloat uses using char pointers to swap the endianness
////b4_SwapFloat/b4_SwapDouble will NOT return a float, because the machine might 'correct' invalid floating point values
///Not all values of sign/exponent/mantissa are valid floating point numbers according to IEEE 754.
///When a floating point unit is faced with an invalid value, it may actually change the value, or worse, throw an exception.
///In most systems, running user mode code, you wouldn't get an exception, but instead the hardware/os/runtime will 'fix' the number for you.
///so instead of returning a float/double, we return integer/long long integer
B4_FORCE_INLINE unsigned int b4_SwapEndianFloat(float d)
{
	unsigned int a = 0;
	unsigned char *dst = (unsigned char *)&a;
	unsigned char *src = (unsigned char *)&d;

	dst[0] = src[3];
	dst[1] = src[2];
	dst[2] = src[1];
	dst[3] = src[0];
	return a;
}

// unswap using char pointers
B4_FORCE_INLINE float b4_UnswapEndianFloat(unsigned int a)
{
	float d = 0.0f;
	unsigned char *src = (unsigned char *)&a;
	unsigned char *dst = (unsigned char *)&d;

	dst[0] = src[3];
	dst[1] = src[2];
	dst[2] = src[1];
	dst[3] = src[0];

	return d;
}

// swap using char pointers
B4_FORCE_INLINE void b4_SwapEndianDouble(double d, unsigned char *dst)
{
	unsigned char *src = (unsigned char *)&d;

	dst[0] = src[7];
	dst[1] = src[6];
	dst[2] = src[5];
	dst[3] = src[4];
	dst[4] = src[3];
	dst[5] = src[2];
	dst[6] = src[1];
	dst[7] = src[0];
}

// unswap using char pointers
B4_FORCE_INLINE double b4_UnswapEndianDouble(const unsigned char *src)
{
	double d = 0.0;
	unsigned char *dst = (unsigned char *)&d;

	dst[0] = src[7];
	dst[1] = src[6];
	dst[2] = src[5];
	dst[3] = src[4];
	dst[4] = src[3];
	dst[5] = src[2];
	dst[6] = src[1];
	dst[7] = src[0];

	return d;
}

// returns normalized value in range [-B4_PI, B4_PI]
B4_FORCE_INLINE b4_Scalar b4_NormalizeAngle(b4_Scalar angleInRadians)
{
	angleInRadians = b4_Fmod(angleInRadians, B4_2_PI);
	if (angleInRadians < -B4_PI)
	{
		return angleInRadians + B4_2_PI;
	}
	else if (angleInRadians > B4_PI)
	{
		return angleInRadians - B4_2_PI;
	}
	else
	{
		return angleInRadians;
	}
}

///rudimentary class to provide type info
struct b4_TypedObject
{
	b4_TypedObject(int objectType)
		: m_objectType(objectType)
	{
	}
	int m_objectType;
	inline int getObjectType() const
	{
		return m_objectType;
	}
};

///align a pointer to the provided alignment, upwards
template <typename T>
T *b4_AlignPointer(T *unalignedPtr, size_t alignment)
{
	struct b4_ConvertPointerSizeT
	{
		union {
			T *ptr;
			size_t integer;
		};
	};
	b4_ConvertPointerSizeT converter;

	const size_t bit_mask = ~(alignment - 1);
	converter.ptr = unalignedPtr;
	converter.integer += alignment - 1;
	converter.integer &= bit_mask;
	return converter.ptr;
}

#endif  //B4_SCALAR_H
