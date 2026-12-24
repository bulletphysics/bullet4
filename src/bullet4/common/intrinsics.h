// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
Bullet 4 — Portable compiler intrinsics, bit operations, and FP control guard.
Works across GCC, Clang, Apple Clang, MSVC, and NVCC on x86-64 and ARM64.
*/
#ifndef B4_COMMON_INTRINSICS_H
#define B4_COMMON_INTRINSICS_H

#include <cstdint>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#define B4_ARCH_X86 1
#elif defined(__aarch64__) || defined(_M_ARM64)
#define B4_ARCH_ARM64 1
#endif

#if defined(B4_CROSS_PLATFORM_DETERMINISTIC)
#include <cfenv>
#include <cfloat>
#endif

// ---------------------------------------------------------------------------
// Inline, visibility, branch hints, prefetch, spin-wait pause
// ---------------------------------------------------------------------------

#if defined(_MSC_VER)
#define B4_CPU_ALWAYS_INLINE __forceinline
#define B4_CPU_NOINLINE __declspec(noinline)
#define B4_CPU_HIDDEN
#define B4_LIKELY(x) (x)
#define B4_UNLIKELY(x) (x)
#else
#define B4_CPU_ALWAYS_INLINE inline __attribute__((always_inline))
#define B4_CPU_NOINLINE __attribute__((noinline))
#define B4_CPU_HIDDEN __attribute__((visibility("hidden")))
#define B4_LIKELY(x) __builtin_expect(!!(x), 1)
#define B4_UNLIKELY(x) __builtin_expect(!!(x), 0)
#endif

inline void b4_PrefetchRead(const void* p)
{
#if defined(_MSC_VER) && defined(B4_ARCH_X86)
	_mm_prefetch(reinterpret_cast<const char*>(p), _MM_HINT_T0);
#elif defined(__GNUC__) || defined(__clang__)
	__builtin_prefetch(p, 0);
#else
	(void)p;
#endif
}

inline void b4_PrefetchWrite(const void* p)
{
#if defined(_MSC_VER) && defined(B4_ARCH_X86)
	_mm_prefetch(reinterpret_cast<const char*>(p), _MM_HINT_T0);
#elif defined(__GNUC__) || defined(__clang__)
	__builtin_prefetch(p, 1);
#else
	(void)p;
#endif
}

inline void b4_CpuPause()
{
#if defined(_MSC_VER) && defined(B4_ARCH_X86)
	_mm_pause();
#elif defined(_MSC_VER) && defined(B4_ARCH_ARM64)
	__yield();
#elif defined(B4_ARCH_X86)
	__builtin_ia32_pause();
#elif defined(B4_ARCH_ARM64)
	asm volatile("yield");
#endif
}

// ---------------------------------------------------------------------------
// Portable bit operations (MSVC + GCC/Clang)
// ---------------------------------------------------------------------------

inline int b4_Popcount32(unsigned int x)
{
#if defined(_MSC_VER)
	return (int)__popcnt(x);
#else
	return __builtin_popcount(x);
#endif
}

inline int b4_Popcount64(unsigned long long x)
{
#if defined(_MSC_VER)
#if defined(_M_X64) || defined(_M_ARM64)
	return (int)__popcnt64(x);
#else
	return (int)(__popcnt((unsigned int)x) + __popcnt((unsigned int)(x >> 32)));
#endif
#else
	return __builtin_popcountll(x);
#endif
}

inline int b4_Ctz32(unsigned int x)
{
#if defined(_MSC_VER)
	unsigned long idx = 0;
	return _BitScanForward(&idx, x) ? (int)idx : 32;
#else
	return x ? __builtin_ctz(x) : 32;
#endif
}

inline int b4_Clz32(unsigned int x)
{
#if defined(_MSC_VER)
	unsigned long idx = 0;
	return _BitScanReverse(&idx, x) ? (int)(31u - idx) : 32;
#else
	return x ? __builtin_clz(x) : 32;
#endif
}

inline int b4_Clz64(unsigned long long x)
{
#if defined(_MSC_VER)
#if defined(_M_X64) || defined(_M_ARM64)
	unsigned long idx = 0;
	return _BitScanReverse64(&idx, x) ? (int)(63u - idx) : 64;
#else
	unsigned int hi = (unsigned int)(x >> 32);
	if (hi)
		return b4_Clz32(hi);
	return 32 + b4_Clz32((unsigned int)x);
#endif
#else
	return x ? __builtin_clzll(x) : 64;
#endif
}

inline int b4_Ffs32(int x)
{
#if defined(_MSC_VER)
	unsigned long idx = 0;
	return _BitScanForward(&idx, (unsigned long)(unsigned int)x) ? (int)(idx + 1u) : 0;
#else
	return __builtin_ffs(x);
#endif
}

inline int b4_Ffs64(long long x)
{
#if defined(_MSC_VER)
#if defined(_M_X64) || defined(_M_ARM64)
	unsigned long idx = 0;
	return _BitScanForward64(&idx, (unsigned long long)x) ? (int)(idx + 1u) : 0;
#else
	unsigned int lo = (unsigned int)(unsigned long long)x;
	if (lo)
		return b4_Ffs32((int)lo);
	unsigned int hi = (unsigned int)((unsigned long long)x >> 32);
	return hi ? 32 + b4_Ffs32((int)hi) : 0;
#endif
#else
	return __builtin_ffsll(x);
#endif
}

// ---------------------------------------------------------------------------
// Cross-platform IEEE-754 FP control word guard
//
// Pins round-to-nearest-even and denormals-enabled (disables FTZ / DAZ) while
// Bullet 4 executes, restoring the caller's FP state on scope exit.
// ---------------------------------------------------------------------------

class b4_FpControlGuard
{
public:
#if defined(B4_CROSS_PLATFORM_DETERMINISTIC) && !defined(__CUDA_ARCH__)
	b4_FpControlGuard()
	{
#if defined(B4_ARCH_X86)
		m_saved = _mm_getcsr();
		// Clear FTZ (bit 15 = 0x8000), DAZ (bit 6 = 0x0040), and rounding mode (bits 13..14 = 0x6000 -> 0 = RN).
		const unsigned int deterministic = m_saved & ~(0x8000u | 0x0040u | 0x6000u);
		if (deterministic != m_saved)
			_mm_setcsr(deterministic);
#elif defined(B4_ARCH_ARM64) && !defined(_MSC_VER)
		uint64_t fpcr = 0;
		asm volatile("mrs %0, fpcr" : "=r"(fpcr));
		m_saved = fpcr;
		// Clear FZ (bit 24), FZ16 (bit 19), DN (bit 25), and RMode (bits 22..23 -> 0 = RN).
		const uint64_t deterministic = fpcr & ~((1ull << 24) | (1ull << 19) | (1ull << 25) | (3ull << 22));
		if (deterministic != fpcr)
			asm volatile("msr fpcr, %0" : : "r"(deterministic));
#elif defined(_MSC_VER)
		unsigned int current = 0;
		_controlfp_s(&current, 0, 0);
		m_saved = current;
		unsigned int unused = 0;
		_controlfp_s(&unused, _RC_NEAR | _DN_SAVE, _MCW_RC | _MCW_DN);
#else
		m_saved = std::fegetround();
		if (m_saved != FE_TONEAREST)
			std::fesetround(FE_TONEAREST);
#endif
	}

	~b4_FpControlGuard()
	{
#if defined(B4_ARCH_X86)
		_mm_setcsr(m_saved);
#elif defined(B4_ARCH_ARM64) && !defined(_MSC_VER)
		asm volatile("msr fpcr, %0" : : "r"(m_saved));
#elif defined(_MSC_VER)
		unsigned int unused = 0;
		_controlfp_s(&unused, m_saved, _MCW_RC | _MCW_DN);
#else
		std::fesetround(m_saved);
#endif
	}

private:
#if defined(B4_ARCH_X86)
	unsigned int m_saved = 0;
#elif defined(B4_ARCH_ARM64) && !defined(_MSC_VER)
	uint64_t m_saved = 0;
#elif defined(_MSC_VER)
	unsigned int m_saved = 0;
#else
	int m_saved = 0;
#endif
#else
	b4_FpControlGuard() = default;
	~b4_FpControlGuard() = default;
#endif
	b4_FpControlGuard(const b4_FpControlGuard&) = delete;
	b4_FpControlGuard& operator=(const b4_FpControlGuard&) = delete;
};

#endif  // B4_COMMON_INTRINSICS_H
