// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
A world's warm starts on the host: what the solvers keep from one step for the next - the contact solver's manifold
cache (impulses, points, keys; the classic solver's cache), the soft joints' accumulated impulses, the joints' device
state - so a world of the same scene, built anew on another device or the other engine (World.to), continues with
them instead of starting cold. b4_GpuRigidBodyPipelineCUDA::exportWarmState fills it, importWarmState gives it to
another pipeline before its next step.

The contents are the device buffers' bytes as they are. The CUDA and the CPU engine are built from the same sources,
so their structs are laid out alike; the sizes of the structs go with the bytes ("size.*") and an import checks them.
Body, shape and joint indices are the world's: the worlds must have been built by the same calls.
*/
#ifndef B4_SOLVER_WARM_STATE_CUDA_H
#define B4_SOLVER_WARM_STATE_CUDA_H

#include "bullet4/common/array.h"
#include "bullet4/common/hash_map.h"
#include "bullet4/common/string.h"

struct b4_SolverWarmStateCUDA
{
	b4_HashMap<b4_String, b4_Array<unsigned char> > bytes;
	b4_HashMap<b4_String, long long> values;

	long long value(const b4_String& name, long long otherwise = 0) const
	{
		const long long* found = values.find(name);
		return found ? *found : otherwise;
	}
	const b4_Array<unsigned char>* find(const b4_String& name) const
	{
		return bytes.find(name);
	}
};

#endif  //B4_SOLVER_WARM_STATE_CUDA_H
