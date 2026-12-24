// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef B4_INDEPENDENT_GROUPS_CUDA_CUH
#define B4_INDEPENDENT_GROUPS_CUDA_CUH

extern "C" __device__ void __assertfail(const char*, const char*, unsigned int, const char*, size_t);

// Explicitly independent sets of dynamic bodies. Static bodies may be shared.
// Never silently discard a constraint or race when the caller's grouping is wrong.
__device__ __forceinline__ int b4_independentConstraintGroup(
    int a, int b, bool staticA, bool staticB, const int* groups, int count)
{
    const int ga = staticA ? -1 : groups[a];
    const int gb = staticB ? -1 : groups[b];
    if ((!staticA && (ga < 0 || ga >= count)) || (!staticB && (gb < 0 || gb >= count)) ||
        (!staticA && !staticB && ga != gb))
        __assertfail("Dynamic constraint crosses independent solver groups", __FILE__, __LINE__, __func__, sizeof(char));
    return staticA ? (staticB ? 0 : gb) : ga;
}

#endif
