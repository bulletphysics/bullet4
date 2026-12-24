// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "pgs_momentum_cuda.h"
#include <type_traits>
#include "bullet4/shared/launch.h"

namespace b4_cuda::pgsmomentum
{
namespace
{
using pgsmanifold::ContactConstraint;
constexpr int kBlock = 128;

__device__ Impulses read(const Constraint4& c)
{
	return {{c.m_appliedRambdaDt[0], c.m_appliedRambdaDt[1], c.m_appliedRambdaDt[2], c.m_appliedRambdaDt[3]},
			c.m_fAppliedRambdaDt[0], c.m_fAppliedRambdaDt[1], 0.f};
}

__device__ Impulses read(const ContactConstraint& c)
{
	const auto& n = c.normalImpulse;
	return {{n.x, n.y, n.z, n.w}, c.friction.x, c.friction.y, c.centerA.w};
}

__device__ void write(Constraint4& c, const Impulses& x)
{
	for (int j = 0; j < 4; ++j) c.m_appliedRambdaDt[j] = x.normal[j];
	c.m_fAppliedRambdaDt[0] = x.t1;
	c.m_fAppliedRambdaDt[1] = x.t2;
}

__device__ void write(ContactConstraint& c, const Impulses& x)
{
	c.normalImpulse = b4_cuMakeFloat4(x.normal[0], x.normal[1], x.normal[2], x.normal[3]);
	c.friction.x = x.t1;
	c.friction.y = x.t2;
	c.centerA.w = x.twist;
}

__device__ float clampSigned(float v, float limit)
{
	return fminf(limit, fmaxf(-limit, v));
}

__device__ void projectFriction(const Constraint4& c, Impulses& y)
{
	const float limit = c.m_linear.w * (y.normal[0] + y.normal[1] + y.normal[2] + y.normal[3]);
	y.t1 = clampSigned(y.t1, limit);
	y.t2 = clampSigned(y.t2, limit);
}

__device__ void projectFriction(const ContactConstraint& c, Impulses& y)
{
	const float arm[] = {c.leverArm.x, c.leverArm.y, c.leverArm.z, c.leverArm.w};
	float sum = 0.f, twist = 0.f;
	for (int j = 0; j < c.pointCount; ++j)
	{
		sum += y.normal[j];
		twist += y.normal[j] * arm[j];
	}
	const float limit = c.normal.w * sum;
	if (pgsmanifold::frictionHasAniso(c.friction.z))
	{
		const float limit1 = limit * pgsmanifold::frictionAnisoRatio(c.friction.z);
		if (limit1 > 0.f && limit > 0.f)
		{
			const float e2 = (y.t1 / limit1) * (y.t1 / limit1) + (y.t2 / limit) * (y.t2 / limit);
			if (e2 > 1.f)
			{
				const float scale = 1.f / sqrtf(e2);
				y.t1 *= scale;
				y.t2 *= scale;
			}
		}
		else
		{
			y.t1 = 0.f;
			y.t2 = 0.f;
		}
	}
	else
	{
		const float t2 = y.t1*y.t1 + y.t2*y.t2;
		if (t2 > limit*limit)
		{
			const float scale = limit / sqrtf(t2);
			y.t1 *= scale;
			y.t2 *= scale;
		}
	}
	y.twist = clampSigned(y.twist, c.normal.w * twist);
}

__device__ Impulses difference(const Impulses& a, const Impulses& b)
{
	Impulses d;
	for (int j = 0; j < 4; ++j) d.normal[j] = a.normal[j] - b.normal[j];
	d.t1 = a.t1 - b.t1;
	d.t2 = a.t2 - b.t2;
	d.twist = a.twist - b.twist;
	return d;
}

// Project the extrapolated impulses before each PGS sweep, following Yuval Tassa's
// MuJoCo implementation (https://github.com/google-deepmind/mujoco/commit/c499f7f2).
// Momentum comes from Nesterov (1983), https://www.mathnet.ru/eng/dan/v269/i3/p543.
// Mazhar, Heyn, Negrut and Tasora (2015), https://doi.org/10.1145/2735627,
// applied momentum and restart to frictional contact using projected gradient
// descent (APGD). Here the existing PGS sweep supplies the correction.
template <class Constraint>
__device__ void prepareOne(Constraint& c, History& h, bool seed, bool normal, bool friction)
{
	const Impulses x = read(c);
	if (seed)
	{
		h.previous = h.predicted = x;
		h.age = 1;
		return;
	}

	// Adapt O'Donoghue and Candes, "Adaptive Restart for Accelerated Gradient
	// Schemes" (https://doi.org/10.1007/s10208-013-9150-3), per contact block.
	// Restart if the preceding sweep's correction opposes the projected extrapolation.
	const Impulses a = difference(x, h.predicted);
	const Impulses b = difference(h.predicted, h.previous);
	float dot = a.t1*b.t1 + a.t2*b.t2 + a.twist*b.twist;
	for (int j = 0; j < 4; ++j) dot += a.normal[j] * b.normal[j];
	h.age = dot < 0.f ? 0 : h.age + 1;
	Impulses y = x;
	if (h.age > 1)
	{
		const float beta = float(h.age - 1) / float(h.age + 2);
		const Impulses d = difference(x, h.previous);
		if (normal)
			for (int j = 0; j < 4; ++j)
				y.normal[j] = fmaxf(0.f, x.normal[j] + beta*d.normal[j]);
		if (friction)
		{
			y.t1 += beta*d.t1;
			y.t2 += beta*d.t2;
			y.twist += beta*d.twist;
			projectFriction(c, y);
		}
	}
	if constexpr (std::is_same_v<Constraint, ContactConstraint>) h.push = c.pushImpulse;
	h.previous = x;
	h.predicted = y;
	write(c, difference(y, x));
}

template <class Constraint>
__device__ void restoreOne(Constraint& c, const History& h)
{
	write(c, h.predicted);
	if constexpr (std::is_same_v<Constraint, ContactConstraint>) c.pushImpulse = h.push;
}

template <class Constraint>
__global__ void prepareKernel(int n, const int* count, Constraint* contacts, History* history,
							  bool seed, bool normal, bool friction)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n || (count && i >= *count)) return;
	prepareOne(contacts[i], history[i], seed, normal, friction);
}

template <class Constraint>
__global__ void restoreKernel(int n, const int* count, Constraint* contacts, const History* history)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n || (count && i >= *count)) return;
	restoreOne(contacts[i], history[i]);
}
}  // namespace

#ifdef B4_CPU
namespace cpu
{
void prepare(int first, int last, ContactConstraint* contacts, History* history, int iteration, bool normal,
			 bool friction)
{
	for (int i = first; i < last; i++)
		prepareOne(contacts[i], history[i], iteration == 1, normal, friction);
}

void restore(int first, int last, ContactConstraint* contacts, const History* history)
{
	for (int i = first; i < last; i++)
		restoreOne(contacts[i], history[i]);
}
}  // namespace cpu
#endif

template <class Constraint>
void prepare(int n, const int* count, Constraint* contacts, History* history,
			 int iteration, bool normal, bool friction, cudaStream_t stream)
{
	B4_LAUNCH(prepareKernel<Constraint>, (n + kBlock - 1) / kBlock, kBlock, 0, stream)(
		n, count, contacts, history, iteration == 1, normal, friction);
}

template <class Constraint>
void restore(int n, const int* count, Constraint* contacts, const History* history, cudaStream_t stream)
{
	B4_LAUNCH(restoreKernel<Constraint>, (n + kBlock - 1) / kBlock, kBlock, 0, stream)(n, count, contacts, history);
}

template void prepare(int, const int*, Constraint4*, History*, int, bool, bool, cudaStream_t);
template void prepare(int, const int*, ContactConstraint*, History*, int, bool, bool, cudaStream_t);
template void restore(int, const int*, Constraint4*, const History*, cudaStream_t);
template void restore(int, const int*, ContactConstraint*, const History*, cudaStream_t);
}  // namespace b4_cuda::pgsmomentum
