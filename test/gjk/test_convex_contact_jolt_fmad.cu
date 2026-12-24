// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
test_convex_contact_jolt's GPU runner built with nvcc's default --fmad=true (CMakeLists.txt): the port as a CUDA build
that does not turn off fused multiply-adds would run it, for the comparison against the CPU within float tolerance.
*/
#include "convex_contact_gpu.cuh"

std::vector<b4_gjk::ContactManifold> runContactsGpuFmad(const std::vector<ContactGpuPair>& inPairs, float* outKernelMs)
{
	return runContactsGpuImpl(inPairs, outKernelMs);
}
