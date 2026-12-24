// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef B4_PLATFORM_DEFINITIONS_H
#define B4_PLATFORM_DEFINITIONS_H

struct MyTest
{
	int bla;
};

#ifdef __cplusplus
#if !defined(__CUDACC__)
#include <cstddef>
#if defined(_LIBCPP_VERSION)
// Parse libc++'s locale::__global() before defining the legacy OpenCL __global macro.
#include <locale>
#endif
#endif
//#define b4_ConstArray(a) const b4_AlignedObjectArray<a>&
#define b4_ConstArray(a) const a *
#define b4_AtomicInc(a) ((*a)++)

inline int b4_AtomicAdd(volatile int *p, int val)
{
	int oldValue = *p;
	int newValue = oldValue + val;
	*p = newValue;
	return oldValue;
}

#define __global

#define B4_STATIC static
#else
//keep B4_LARGE_FLOAT*B4_LARGE_FLOAT < FLT_MAX
#define B4_LARGE_FLOAT 1e18f
#define B4_INFINITY 1e18f
#define b4_Assert(a)
#define b4_ConstArray(a) __global const a *
#define b4_AtomicInc atomic_inc
#define b4_AtomicAdd atomic_add
#define b4_Fabs fabs
#define b4_Sqrt native_sqrt
#define b4_Sin native_sin
#define b4_Cos native_cos

#define B4_STATIC
#endif

#endif
