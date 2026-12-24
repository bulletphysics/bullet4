// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "pgs_manifold_kernels_cuda.h"
#include "bullet4/shared/solver_prelude.h"

namespace b4_cuda::pgsmomentum
{
// Only allocated for accelerated passes. A separate history for each contact
// keeps independent simulations independent, even in a shared batch.
struct Impulses
{
	float normal[4];
	float t1, t2, twist;
};

struct History
{
	Impulses previous, predicted;
	int age;
	b4_cuFloat4 push;  // the warm-start pass clears this positional accumulator
};

// Before sweep 1 (zero based), seed history only. Before each later sweep,
// temporarily expose the impulse delta to the existing conflict-free warm
// start. Restore the projected accumulators before the actual PGS sweep.
template <class Constraint>
void prepare(int capacity, const int* count, Constraint* contacts, History* history,
			 int iteration, bool normal, bool friction, cudaStream_t stream);

template <class Constraint>
void restore(int capacity, const int* count, Constraint* contacts, const History* history, cudaStream_t stream);

#ifdef B4_CPU
//	The CPU backend's stages (cpu/b4_CpuContactSolver): prepare and restore of the manifold contacts [first, last),
//	as the kernels do them.
namespace cpu
{
void prepare(int first, int last, pgsmanifold::ContactConstraint* contacts, History* history, int iteration,
			 bool normal, bool friction);
void restore(int first, int last, pgsmanifold::ContactConstraint* contacts, const History* history);
}  // namespace cpu
#endif
}  // namespace b4_cuda::pgsmomentum
