// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "dvi_solver_cuda.h"
#include <cuda/atomic>
#include <algorithm>
#include <cstdlib>
#include "bullet4/shared/quat.h"
#include "bullet4/shared/launch.h"

namespace b4_cuda { namespace dvi {
namespace {
using namespace joint;
__device__ b4_cuFloat4 mul(const Matrix3x3& m, b4_cuFloat4 v)
{
	return b4_cuMakeFloat4(b4_cuDot3F4(m.m_row[0], v), b4_cuDot3F4(m.m_row[1], v), b4_cuDot3F4(m.m_row[2], v));
}
__device__ void add(b4_cuFloat4* v, b4_cuFloat4 x)
{
	atomicAdd(&v->x, x.x); atomicAdd(&v->y, x.y); atomicAdd(&v->z, x.z);
}
__device__ float dotVelocity(const Row& r, const Velocity* v)
{
	return b4_cuDot3F4(r.linear, v[r.a].linear - v[r.b].linear)
		+ b4_cuDot3F4(r.angularA, v[r.a].angular) + b4_cuDot3F4(r.angularB, v[r.b].angular);
}
__device__ float freeVelocity(const Row& r, const b4_RigidBodyCL* b)
{
	return b4_cuDot3F4(r.linear, b[r.a].m_linVel - b[r.b].m_linVel)
		+ b4_cuDot3F4(r.angularA, b[r.a].m_angVel) + b4_cuDot3F4(r.angularB, b[r.b].m_angVel);
}
__device__ void scatterRow(const Row& r, Velocity* v)
{
	if (!r.active || r.impulse == 0.f) return;
	add(&v[r.a].linear, r.massLinearA*r.impulse);
	add(&v[r.a].angular, r.massAngularA*r.impulse);
	add(&v[r.b].linear, r.massLinearB*r.impulse);
	add(&v[r.b].angular, r.massAngularB*r.impulse);
}
template<class R> __device__ R dot3T(const b4_cuFloat4& a, const b4_cuFloat4& b)
{
	return (R)a.x * (R)b.x + (R)a.y * (R)b.y + (R)a.z * (R)b.z;
}
template<class R> __device__ R entryAsymT(const Row& x, const Row& y)
{
	R result = R(0);
	if (x.a == y.a) result += dot3T<R>(x.linear, y.massLinearA) + dot3T<R>(x.angularA, y.massAngularA);
	if (x.a == y.b) result += dot3T<R>(x.linear, y.massLinearB) + dot3T<R>(x.angularA, y.massAngularB);
	if (x.b == y.a) result += -dot3T<R>(x.linear, y.massLinearA) + dot3T<R>(x.angularB, y.massAngularA);
	if (x.b == y.b) result += -dot3T<R>(x.linear, y.massLinearB) + dot3T<R>(x.angularB, y.massAngularB);
	return result;
}
template<class R> __device__ R entryT(const Row& x, const Row& y)
{
	if (!x.active || !y.active) return R(0);
	return R(0.5) * (entryAsymT<R>(x, y) + entryAsymT<R>(y, x));
}
__device__ float entry(const Row& x, const Row& y)
{
	return entryT<float>(x, y);
}

__global__ void predictKernel(int n, b4_RigidBodyCL* bodies, BodyInertia* inertias, b4_cuFloat4 gravity, float dt)
{
	int i = blockIdx.x*blockDim.x + threadIdx.x;
	if (i >= n) return;
	auto& b = bodies[i];
	auto& inertia = inertias[i];
	Matrix3x3 world = {};
	if (b.m_invMass > 0.f)
	{
		for (int axis = 0; axis < 3; ++axis)
		{
			b4_cuFloat4 e = b4_cuMakeFloat4(0, 0, 0); e.s[axis] = 1.f;
			b4_cuFloat4 col = b4_cuQuatRotate(b.m_quat, mul(inertia.m_initInvInertia, b4_cuQuatInvRotate(b.m_quat, e)));
			for (int j = 0; j < 3; ++j) world.m_row[j].s[axis] = col.s[j];
		}
		b.m_linVel += gravity*dt;
		// Explicit Newton--Euler gyroscopic load, with full local inertia.
		const Matrix3x3& inv = inertia.m_initInvInertia;
		b4_cuFloat4 c0 = b4_cuCross3(inv.m_row[1], inv.m_row[2]);
		b4_cuFloat4 c1 = b4_cuCross3(inv.m_row[2], inv.m_row[0]);
		b4_cuFloat4 c2 = b4_cuCross3(inv.m_row[0], inv.m_row[1]);
		float det = b4_cuDot3F4(inv.m_row[0], c0);
		if (fabsf(det) > 1.e-20f)
		{
			b4_cuFloat4 w = b4_cuQuatInvRotate(b.m_quat, b.m_angVel);
			b4_cuFloat4 momentum = (c0*w.x + c1*w.y + c2*w.z)/det;
			b.m_angVel -= b4_cuQuatRotate(b.m_quat, mul(inv, b4_cuCross3(w, momentum)))*dt;
		}
		b.m_linVel.w = b.m_angVel.w = 0.f;
	}
	inertia.m_invInertiaWorld = world;
}

__global__ void layoutKernel(int n, const b4_GpuGenericConstraint* c, unsigned int* counts, unsigned int* offsets)
{
	int i = blockIdx.x*blockDim.x + threadIdx.x;
	if (i >= n) return;
	offsets[i] = 6*i;
	counts[i] = c[i].m_constraintType == B4_GPU_DISTANCE_CONSTRAINT_TYPE ? 0 : c[i].m_constraintType == B4_GPU_POINT2POINT_CONSTRAINT_TYPE ? 3 :
		((c[i].m_constraintType == B4_GPU_HINGE_CONSTRAINT_TYPE || c[i].m_constraintType == B4_GPU_SLIDER_CONSTRAINT_TYPE) && !(c[i].m_flags & B4_CONSTRAINT_FLAG_MOTOR) ? 5 : 6);
}

__global__ void convertKernel(int n, b4_SolverConstraint* source, const b4_GpuGenericConstraint* joints,
	const b4_RigidBodyCL* bodies, Row* rows, int* degree)
{
	int i = blockIdx.x*blockDim.x + threadIdx.x;
	if (i >= 6*n) return;
	const auto& c = joints[i/6];
	const auto& s = source[i];
	int count = c.m_constraintType == B4_GPU_DISTANCE_CONSTRAINT_TYPE ? 0 : c.m_constraintType == B4_GPU_POINT2POINT_CONSTRAINT_TYPE ? 3 :
		((c.m_constraintType == B4_GPU_HINGE_CONSTRAINT_TYPE || c.m_constraintType == B4_GPU_SLIDER_CONSTRAINT_TYPE) && !(c.m_flags & B4_CONSTRAINT_FLAG_MOTOR) ? 5 : 6);
	Row r = {};
	r.a = c.m_rbA; r.b = c.m_rbB;
	r.motor = i%6 == 5 && (c.m_constraintType == B4_GPU_HINGE_CONSTRAINT_TYPE || c.m_constraintType == B4_GPU_SLIDER_CONSTRAINT_TYPE);
	r.active = (c.m_flags & B4_CONSTRAINT_FLAG_ENABLED) && i%6 < count && s.m_jacDiagABInv > 0.f;
	if (r.active)
	{
		r.linear = s.m_contactNormal; r.angularA = s.m_relpos1CrossNormal; r.angularB = s.m_relpos2CrossNormal;
		r.massLinearA = r.linear*bodies[r.a].m_invMass;
		r.massLinearB = -r.linear*bodies[r.b].m_invMass;
		r.massAngularA = s.m_angularComponentA; r.massAngularB = s.m_angularComponentB;
		r.diagonal = 1.f/s.m_jacDiagABInv;
		// Bullet stores -(J v_free + b) / D_ii; recover the unscaled RHS.
		r.rhs = -s.m_rhs/s.m_jacDiagABInv;
		r.bias = r.rhs - freeVelocity(r, bodies);
		r.lower = s.m_lowerLimit; r.upper = s.m_upperLimit;
		if (i%6 == 5 && (c.m_constraintType == B4_GPU_HINGE_CONSTRAINT_TYPE || c.m_constraintType == B4_GPU_SLIDER_CONSTRAINT_TYPE))
		{
			if (bodies[r.a].m_invMass > 0.f) atomicAdd(degree+r.a, 1);
			if (bodies[r.b].m_invMass > 0.f) atomicAdd(degree+r.b, 1);
		}
	}
	rows[i] = r;
}

__global__ void contactKernel(int n, const b4_cuContact4Data* contacts, const b4_RigidBodyCL* bodies,
	const BodyInertia* inertias, Row* rows, float* friction, int* degree, float dt, b4_GpuDviSolverCUDA::Settings s)
{
	int p = blockIdx.x*blockDim.x + threadIdx.x;
	if (p >= 4*n) return;
	const auto& c = contacts[p/4];
	int a = abs(c.m_bodyAPtrAndSignBit), b = abs(c.m_bodyBPtrAndSignBit);
	bool active = p%4 < (int)c.m_worldNormalOnB.w && a != b && (bodies[a].m_invMass + bodies[b].m_invMass > 0.f);
	friction[p] = fminf(10.f, fmaxf(0.f, bodies[a].m_frictionCoeff*bodies[b].m_frictionCoeff));
	b4_cuFloat4 axes[3] = {};
	b4_cuFloat4 ra = {}, rb = {};
	float bias = 0.f;
	if (active)
	{
		axes[0] = b4_cuFastNormalize4(c.m_worldNormalOnB);
		b4_cuFloat4 ref = fabsf(axes[0].x) < 0.7f ? b4_cuMakeFloat4(1,0,0) : b4_cuMakeFloat4(0,1,0);
		axes[1] = b4_cuFastNormalize4(b4_cuCross3(axes[0], ref));
		axes[2] = b4_cuCross3(axes[0], axes[1]);
		float separation = c.m_worldPosB[p%4].w;
		b4_cuFloat4 point = c.m_worldPosB[p%4].xyz() + axes[0]*(0.5f*separation);
		ra = point - bodies[a].m_pos; rb = point - bodies[b].m_pos;
		// Speculative separated contacts constrain closing velocity over h.
		bias = separation > 0.f ? separation/dt : fmaxf(-s.maxRecoverySpeed, fminf(0.f, separation+s.contactSlop)/(dt+s.alpha));
		if (bodies[a].m_invMass > 0.f) atomicAdd(degree+a, 1);
		if (bodies[b].m_invMass > 0.f) atomicAdd(degree+b, 1);
	}
	for (int axis = 0; axis < 3; ++axis)
	{
		Row r = {}; r.a = a; r.b = b; r.active = active;
		if (active)
		{
			r.linear = axes[axis]; r.angularA = b4_cuCross3(ra, r.linear); r.angularB = -b4_cuCross3(rb, r.linear);
			r.massLinearA = r.linear*bodies[a].m_invMass; r.massLinearB = -r.linear*bodies[b].m_invMass;
			r.massAngularA = mul(inertias[a].m_invInertiaWorld, r.angularA);
			r.massAngularB = mul(inertias[b].m_invInertiaWorld, r.angularB);
			r.diagonal = entry(r, r);
			r.rhs = freeVelocity(r, bodies) + (axis == 0 ? bias : 0.f);
		}
		rows[3*p+axis] = r;
	}
}

template<class R> __global__ void assembleKernel(SparseT<R> s, const Row* rows, float reg)
{
	int e = blockIdx.x*blockDim.x + threadIdx.x;
	if (e >= s.nonzeros) return;
	int i = s.entryRows[e], j = s.columns[e];
	const Row& r = rows[s.rowMap[i]];
	s.factor[e] = entryT<R>(r, rows[s.rowMap[j]]) + (i == j ? (r.active ? (R)reg : R(1)) : R(0));
}

template<class R> __global__ void factorKernel(SparseT<R> s, R minPivot)
{
	if (s.invOffset[blockIdx.x] < 0) return;
	int begin = s.islandStarts[blockIdx.x], end = s.islandStarts[blockIdx.x+1];
	for (int k = begin; k < end; ++k)
	{
		if (threadIdx.x == 0)
		{
			R d = s.factor[s.rowPtr[k+1]-1];
			for (int e = s.rowPtr[k]; e < s.rowPtr[k+1]-1; ++e)
				d -= s.factor[e]*s.factor[e]*s.diagonal[s.columns[e]];
			s.diagonal[k] = fmax(d, minPivot);
		}
		__syncthreads();
		for (int c = s.colPtr[k]+threadIdx.x; c < s.colPtr[k+1]; c += blockDim.x)
		{
			int e = s.colSlots[c], i = s.entryRows[e];
			R value = s.factor[e];
			int p = s.rowPtr[i], q = s.rowPtr[k];
			while (p < e && q < s.rowPtr[k+1]-1)
			{
				int a = s.columns[p], b = s.columns[q];
				if (a == b) { value -= s.factor[p]*s.factor[q]*s.diagonal[a]; ++p; ++q; }
				else if (a < b) ++p; else ++q;
			}
			s.factor[e] = value/s.diagonal[k];
		}
		__syncthreads();
	}
}

template<class R> __device__ R warpSum(R value)
{
	for (int d = 16; d; d >>= 1) value += __shfl_down_sync(0xffffffffu, value, d);
	return value;
}

// Update the entire supernode panel from previously factored columns.
// One warp per entry spans the GPU even when a level has few supernodes.
template<class R> __global__ void factorPanelLevelKernel(SparseT<R> s, int start, int count)
{
	const int task = (blockIdx.x*blockDim.x + threadIdx.x)/32, lane = threadIdx.x & 31;
	if (task >= count) return;
	const int e = s.factorEntries.indices[start+task], row = s.entryRows[e], col = s.columns[e];
	const int begin = s.blockStarts[s.rowBlock[col]];
	R sum = 0;
	for (int q = s.rowPtr[col]+lane; q < s.rowPtr[col+1]-1; q += 32)
	{
		const int k = s.columns[q];
		if (k >= begin) break;
		int lo = s.rowPtr[row], hi = e;
		while (lo < hi) { int mid = lo+(hi-lo)/2; if (s.columns[mid] < k) lo = mid+1; else hi = mid; }
		if (lo < e && s.columns[lo] == k) sum += s.factor[lo]*s.factor[q]*s.diagonal[k];
	}
	sum = warpSum(sum);
	if (!lane) s.factor[e] -= sum;
}

// Factor the dense diagonal tile and solve its rectangular panel in one block.
// Identical column suffixes guarantee contiguous panel entries in each CSR row.
template<class R> __global__ void factorNodeLevelKernel(SparseT<R> s, int start, R minPivot)
{
	const int node = s.factorLevels.indices[start+blockIdx.x];
	const int begin = s.blockStarts[node], n = s.blockStarts[node+1]-begin;
	const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
	__shared__ R tile[32*33], inverseTile[32*33], diagonal[32], reciprocal[32];
	for (int t = threadIdx.x; t < n*n; t += blockDim.x)
	{
		int row = t/n, col = t%n;
		if (col <= row) tile[33*row+col] = s.factor[s.rowPtr[begin+row+1]-1-row+col];
	}
	__syncthreads();
	for (int pivot = 0; pivot < n; ++pivot)
	{
		if (!threadIdx.x)
		{
			diagonal[pivot] = fmax(tile[33*pivot+pivot], minPivot);
			reciprocal[pivot] = R(1)/diagonal[pivot];
		}
		__syncthreads();
		if (threadIdx.x > pivot && threadIdx.x < n) tile[33*threadIdx.x+pivot] *= reciprocal[pivot];
		__syncthreads();
		for (int t = threadIdx.x; t < n*n; t += blockDim.x)
		{
			int row = t/n, col = t%n;
			if (row >= col && col > pivot) tile[33*row+col] -= tile[33*row+pivot]*tile[33*col+pivot]*diagonal[pivot];
		}
		__syncthreads();
	}
	for (int t = threadIdx.x; t < n*n; t += blockDim.x)
	{
		int row = t/n, col = t%n;
		if (col < row) s.factor[s.rowPtr[begin+row+1]-1-row+col] = tile[33*row+col];
	}
	if (threadIdx.x < n) s.diagonal[begin+threadIdx.x] = diagonal[threadIdx.x];
	for (int q = s.colPtr[begin]+n-1+warp; q < s.colPtr[begin+1]; q += blockDim.x/32)
	{
		const int e = s.colSlots[q];
		R x = lane < n ? s.factor[e+lane] : R(0);
		for (int pivot = 0; pivot < n; ++pivot)
		{
			const R value = __shfl_sync(0xffffffffu, x, pivot);
			if (lane > pivot && lane < n) x -= tile[33*lane+pivot]*value;
		}
		if (lane < n) s.factor[e+lane] = x*reciprocal[lane];
	}
	// Selectively invert only the tiny unit-lower diagonal tile. All columns
	// solve in parallel; repeated triangular applications become mat-vecs.
	__syncthreads();
	if (!warp)
	{
		R* inverse = s.inverse+s.blockInverseOffset[node];
		if (lane < n) inverse[n*n+lane] = reciprocal[lane];
		for (int row = 0; row < n; ++row)
		{
			R x = lane == row ? R(1) : R(0);
			if (lane < row)
				for (int k = lane; k < row; ++k) x -= tile[33*row+k]*inverseTile[33*k+lane];
			if (lane < n) inverseTile[33*row+lane] = x;
			__syncwarp();
		}
	}
	__syncthreads();
	for (int t = threadIdx.x; t < n*n; t += blockDim.x)
		s.inverse[s.blockInverseOffset[node]+t] = inverseTile[33*(t/n)+t%n];
}

// A block dequeues one sparse supernode (at most 32 scalar rows). Identical
// filled column suffixes make its diagonal tile dense; external contributions
// run in parallel and warps apply its cached inverse. Only edges
// of the elimination tree need device-scope publication. Topological dequeue means
// a dependency is always already claimed, never trapped in a pending block.
template<class R, bool Forward> __global__ void triangularQueueKernel(SparseT<R> s, Row* rows,
	const Velocity* contacts, const Velocity* motors, int count)
{
	__shared__ int task;
	__shared__ R rhs[32];
	const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
	for (;;)
	{
		if (!threadIdx.x) task = atomicAdd(s.workCounter, 1);
		__syncthreads();
		if (task >= count) return;
		const int node = (Forward ? s.forwardBlocks : s.backwardBlocks)[task];
		const int begin = s.blockStarts[node], end = s.blockStarts[node+1], n = end-begin;
		const int* offsets = Forward ? s.forwardDepOffsets : s.backwardDepOffsets;
		const int* dependencies = Forward ? s.forwardDeps : s.backwardDeps;
		for (int p = offsets[node]+threadIdx.x; p < offsets[node+1]; p += blockDim.x)
		{
			cuda::atomic_ref<int, cuda::thread_scope_device> ready(s.rowReady[dependencies[p]]);
			while (!ready.load(cuda::memory_order_acquire)) {}
		}
		__syncthreads();
		for (int row = warp; row < n; row += blockDim.x/32)
		{
			const int i = begin+row;
			R sum = 0;
			const int start = Forward ? s.rowPtr[i] : s.colPtr[i]+n-1-row;
			const int stop = Forward ? s.rowPtr[i+1]-1-row : s.colPtr[i+1];
			for (int p = start+lane; p < stop; p += 32)
			{
				const int e = Forward ? p : s.colSlots[p];
				const int other = Forward ? s.columns[e] : s.entryRows[e];
				sum += s.factor[e]*s.solution[other];
			}
			sum = warpSum(sum);
			if (!lane)
			{
				const Row& r = rows[s.rowMap[i]];
				rhs[row] = (Forward ? (r.active ? -(R)r.rhs-dotVelocity(r, contacts)-dotVelocity(r, motors) : R(0))
					: s.solution[i]*s.inverse[s.blockInverseOffset[node]+n*n+row])-sum;
			}
		}
		__syncthreads();
		const R* inverse = s.inverse+s.blockInverseOffset[node];
		for (int row = warp; row < n; row += blockDim.x/32)
		{
			R x = lane < n ? inverse[Forward ? row*n+lane : lane*n+row]*rhs[lane] : R(0);
			x = warpSum(x);
			if (!lane)
			{
				s.solution[begin+row] = x;
				if (!Forward) rows[s.rowMap[begin+row]].impulse = (float)x;
			}
		}
		__syncthreads();
		if (!threadIdx.x)
		{
			cuda::atomic_ref<int, cuda::thread_scope_device> ready(s.rowReady[node]);
			ready.store(1, cuda::memory_order_release);
		}
	}
}

__global__ void clearLargeBodiesKernel(int n, const int* bodies, Velocity* velocity)
{
	const int i = blockIdx.x*blockDim.x+threadIdx.x;
	if (i < n) velocity[bodies[i]] = {b4_cuMakeFloat4(0,0,0), b4_cuMakeFloat4(0,0,0)};
}

// The existing CreateBatchesFast coloring guarantees disjoint dynamic bodies
// within a color. One thread accumulates all axes of one joint; no global
// floating-point atomics, and static bodies are never written.
template<class R> __global__ void scatterColorKernel(SparseT<R> s, const Row* rows, Velocity* velocity,
	int start, int count)
{
	const int task = blockIdx.x*blockDim.x+threadIdx.x;
	if (task >= count) return;
	const int j = s.scatterColors.indices[start+task];
	Velocity a = {}, b = {};
	for (int axis = 0; axis < 6; ++axis)
	{
		const Row& r = rows[6*j+axis];
		if (!r.active || r.motor) continue;
		a.linear += r.massLinearA*r.impulse; a.angular += r.massAngularA*r.impulse;
		b.linear += r.massLinearB*r.impulse; b.angular += r.massAngularB*r.impulse;
	}
	if (s.jointLocal[2*j] >= 0)
	{
		velocity[rows[6*j].a].linear += a.linear;
		velocity[rows[6*j].a].angular += a.angular;
	}
	if (s.jointLocal[2*j+1] >= 0)
	{
		velocity[rows[6*j].b].linear += b.linear;
		velocity[rows[6*j].b].angular += b.angular;
	}
}

// A^-1 column by column from the LDL^T factor: block per island, a warp's 32 threads solve 32 columns at
// a time. The columns live in shared memory (thread = lane, so no bank conflicts) and are written out
// coalesced, row-major; A^-1 is symmetric, so this is also the layout the solve reads. The factor is
// reused for every solve of a phase, so this one-off cost is amortized over the coupling sweeps.
// The same sparse LDL^T and inverse-column arithmetic as factorKernel and
// invertKernel, with factors and topology held on chip for <=64-row islands.
// This removes dependent global loads and the intermediate kernel boundary;
// precision, elimination order, regularization and solved equations are unchanged.
template<class R> __global__ void factorInvertSmallKernel(SparseT<R> s, R minPivot)
{
	constexpr int maxRows = 64, maxEntries = maxRows*(maxRows+1)/2;
	__shared__ R factor[maxEntries], diagonal[maxRows], work[maxRows*32];
	__shared__ unsigned short topology[maxEntries], slots[maxEntries];
	__shared__ int rowPtr[maxRows+1], colPtr[maxRows+1];
	const int island = blockIdx.x, off = s.invOffset[island];
	if (off < 0) return;
	const int begin = s.islandStarts[island], end = s.islandStarts[island+1], n = end-begin;
	const int first = s.rowPtr[begin], entries = s.rowPtr[end]-first;
	const int colFirst = s.colPtr[begin], colEntries = s.colPtr[end]-colFirst;
	const int lane = threadIdx.x;
	for (int e = lane; e < entries; e += 32)
	{
		factor[e] = s.factor[first+e];
		topology[e] = (s.columns[first+e]-begin) | ((s.entryRows[first+e]-begin)<<6);
	}
	for (int e = lane; e < colEntries; e += 32) slots[e] = s.colSlots[colFirst+e]-first;
	for (int i = lane; i <= n; i += 32)
	{
		rowPtr[i] = s.rowPtr[begin+i]-first;
		colPtr[i] = s.colPtr[begin+i]-colFirst;
	}
	__syncwarp();
	for (int k = 0; k < n; ++k)
	{
		if (lane == 0)
		{
			R d = factor[rowPtr[k+1]-1];
			for (int e = rowPtr[k]; e < rowPtr[k+1]-1; ++e)
				d -= factor[e]*factor[e]*diagonal[topology[e]&63];
			diagonal[k] = fmax(d, minPivot);
		}
		__syncwarp();
		for (int c = colPtr[k]+lane; c < colPtr[k+1]; c += 32)
		{
			const int e = slots[c], i = topology[e]>>6;
			R value = factor[e];
			int p = rowPtr[i], q = rowPtr[k];
			while (p < e && q < rowPtr[k+1]-1)
			{
				const int a = topology[p]&63, b = topology[q]&63;
				if (a == b) { value -= factor[p]*factor[q]*diagonal[a]; ++p; ++q; }
				else if (a < b) ++p;
				else ++q;
			}
			factor[e] = value/diagonal[k];
		}
		__syncwarp();
	}
	for (int e = lane; e < entries; e += 32) s.factor[first+e] = factor[e];
	for (int i = lane; i < n; i += 32) s.diagonal[begin+i] = diagonal[i];
	for (int c0 = 0; c0 < n; c0 += 32)
	{
		const int c = c0+lane;
		for (int i = 0; i < n; ++i)
		{
			R v = (i == c) ? R(1) : R(0);
			for (int e = rowPtr[i]; e < rowPtr[i+1]-1; ++e) v -= factor[e]*work[(topology[e]&63)*32+lane];
			work[i*32+lane] = v;
		}
		for (int i = 0; i < n; ++i) work[i*32+lane] /= diagonal[i];
		for (int i = n-1; i >= 0; --i)
		{
			R v = work[i*32+lane];
			for (int q = colPtr[i]; q < colPtr[i+1]; ++q)
			{
				const int e = slots[q]; v -= factor[e]*work[(topology[e]>>6)*32+lane];
			}
			work[i*32+lane] = v;
		}
		if (c < n)
			for (int i = 0; i < n; ++i) s.inverse[(size_t)off + (size_t)i*n + c] = work[i*32+lane];
		__syncwarp();
	}
}

template<class R> __global__ void invertKernel(SparseT<R> s)
{
	B4_DYNAMIC_SHARED_ALIGNED(16, unsigned char, sharedBytes);
	R* columns = reinterpret_cast<R*>(sharedBytes);
	const int island = blockIdx.x, begin = s.islandStarts[island], end = s.islandStarts[island+1];
	const int n = end-begin, off = s.invOffset[island];
	if (off < 0) return;
	const int lane = threadIdx.x;
	for (int c0 = 0; c0 < n; c0 += 32)
	{
		const int c = c0+lane;
		for (int i = begin; i < end; ++i)
		{
			R v = (i-begin == c) ? R(1) : R(0);
			for (int e = s.rowPtr[i]; e < s.rowPtr[i+1]-1; ++e) v -= s.factor[e]*columns[(s.columns[e]-begin)*32+lane];
			columns[(i-begin)*32+lane] = v;
		}
		for (int i = begin; i < end; ++i) columns[(i-begin)*32+lane] /= s.diagonal[i];
		for (int i = end-1; i >= begin; --i)
		{
			R v = columns[(i-begin)*32+lane];
			for (int q = s.colPtr[i]; q < s.colPtr[i+1]; ++q)
			{
				int e = s.colSlots[q]; v -= s.factor[e]*columns[(s.entryRows[e]-begin)*32+lane];
			}
			columns[(i-begin)*32+lane] = v;
		}
		if (c < n)
			for (int i = 0; i < n; ++i) s.inverse[(size_t)off + (size_t)i*n + c] = columns[i*32+lane];
		__syncwarp();
	}
}

template<class R> __global__ void solveKernel(SparseT<R> s, Row* rows, const Velocity* contacts, const Velocity* motors)
{
	B4_DYNAMIC_SHARED_ALIGNED(16, unsigned char, sharedBytes);
	R* rhsShared = reinterpret_cast<R*>(sharedBytes);
	int begin = s.islandStarts[blockIdx.x], end = s.islandStarts[blockIdx.x+1];
	const int off = s.invOffset[blockIdx.x], n = end-begin;
	if (off >= 0)
	{
		for (int i = threadIdx.x; i < n; i += blockDim.x)
		{
			const Row& r = rows[s.rowMap[begin+i]];
			rhsShared[i] = r.active ? -(R)r.rhs-dotVelocity(r, contacts)-dotVelocity(r, motors) : 0.f;
		}
		__syncthreads();
		for (int i = threadIdx.x; i < n; i += blockDim.x)
		{
			const R* row = s.inverse + (size_t)off + (size_t)i*n;
			R x = 0;
			for (int j = 0; j < n; ++j) x += row[j]*rhsShared[j];
			rows[s.rowMap[begin+i]].impulse = (float)x;
		}
		return;
	}

}

__global__ void scatterKernel(int n, const Row* rows, Velocity* velocity, const int* map, int stride, int offset)
{
	int i = blockIdx.x*blockDim.x + threadIdx.x;
	if (i < n)
	{
		const Row& r = rows[map ? map[i] : stride*i+offset];
		if (stride != 6 || r.motor) scatterRow(r, velocity);
	}
}

__global__ void projectKernel(int n, Row* rows, const float* friction, const int* degree,
	const Velocity* bilateral, const Velocity* contacts, const Velocity* motors,
	b4_GpuDviSolverCUDA::Settings s, bool motor)
{
	int i = blockIdx.x*blockDim.x + threadIdx.x;
	if (i >= n) return;
	Row* r = rows + (motor ? 6*i+5 : 3*i);
	if (!r[0].active || (motor && !r[0].motor)) return;
	const float e = s.regularization + (motor ? 0.f : s.contactCompliance);
	const float trace = r[0].diagonal + (motor ? 0.f : r[1].diagonal+r[2].diagonal);
	// Cauchy--Schwarz on each body's incident blocks bounds the global
	// Delassus spectrum. Unlike independent per-axis scales, this common
	// scalar permits an exact Euclidean friction-cone projection.
	float step = s.relaxation / (fmaxf(1.f, (float)max(degree[r[0].a], degree[r[0].b]))*trace+e);
	b4_cuFloat4 candidate = {};
	for (int axis = 0; axis < (motor ? 1 : 3); ++axis)
	{
		const Row& q = r[axis];
		float residual = q.rhs + dotVelocity(q, bilateral) + dotVelocity(q, contacts) + dotVelocity(q, motors) + e*q.impulse;
		candidate.s[axis] = q.impulse-step*residual;
	}
	if (motor) r[0].impulse = fminf(r[0].upper, fmaxf(r[0].lower, candidate.x));
	else
	{
		candidate = projectCone(candidate, friction[i]);
		for (int axis = 0; axis < 3; ++axis) r[axis].impulse = candidate.s[axis];
	}
}

template<class R> __global__ void solveScatterKernel(SparseT<R> s, Row* rows, const Velocity* contacts, const Velocity* motors, Velocity* bilateral)
{
	B4_DYNAMIC_SHARED_ALIGNED(16, unsigned char, smem);
	Velocity* sv = reinterpret_cast<Velocity*>(smem);
	R* rhs = reinterpret_cast<R*>(smem + (size_t)s.maxLocalBodies*sizeof(Velocity));
	const int island = blockIdx.x, begin = s.islandStarts[island], end = s.islandStarts[island+1], n = end-begin;
	const int off = s.invOffset[island], nb = s.bodyStart[island+1]-s.bodyStart[island];
	if (off < 0) return; // Large islands use the grid-wide level/color schedules.
	const bool local = s.localOk[island] & 1;
	const Velocity zero = {b4_cuMakeFloat4(0, 0, 0), b4_cuMakeFloat4(0, 0, 0)};
	for (int i = threadIdx.x; i < nb; i += blockDim.x)
	{
		if (local) sv[i] = zero; else bilateral[s.bodyList[s.bodyStart[island]+i]] = zero;
	}
	if (off >= 0)
	{
		for (int i = threadIdx.x; i < n; i += blockDim.x)
		{
			const Row& r = rows[s.rowMap[begin+i]];
			rhs[i] = r.active ? -(R)r.rhs-dotVelocity(r, contacts)-dotVelocity(r, motors) : 0.f;
		}
		__syncthreads();
		// One warp per row: lanes read the row of A^-1 contiguously, then a shuffle reduction.
		const int lane = threadIdx.x & 31;
		for (int i = threadIdx.x >> 5; i < n; i += blockDim.x >> 5)
		{
			const R* row = s.inverse + (size_t)off + (size_t)i*n;
			R x = 0;
			for (int j = lane; j < n; j += 32) x += row[j]*rhs[j];
			for (int d = 16; d > 0; d >>= 1) x += __shfl_down_sync(0xffffffffu, x, d);
			if (!lane) rows[s.rowMap[begin+i]].impulse = (float)x;
		}
	}

	__syncthreads();
	for (int p = threadIdx.x; p < n; p += blockDim.x)
	{
		const int row = s.rowMap[begin+p];
		const Row& r = rows[row];
		if (!r.active || r.impulse == 0.f) continue;
		const int la = s.jointLocal[2*(row/6)], lb = s.jointLocal[2*(row/6)+1];
		if (local)
		{
			if (la >= 0) { add(&sv[la].linear, r.massLinearA*r.impulse); add(&sv[la].angular, r.massAngularA*r.impulse); }
			if (lb >= 0) { add(&sv[lb].linear, r.massLinearB*r.impulse); add(&sv[lb].angular, r.massAngularB*r.impulse); }
		}
		else
		{
			if (la >= 0) { add(&bilateral[r.a].linear, r.massLinearA*r.impulse); add(&bilateral[r.a].angular, r.massAngularA*r.impulse); }
			if (lb >= 0) { add(&bilateral[r.b].linear, r.massLinearB*r.impulse); add(&bilateral[r.b].angular, r.massAngularB*r.impulse); }
		}
	}
	if (local)
	{
		__syncthreads();
		for (int i = threadIdx.x; i < nb; i += blockDim.x) bilateral[s.bodyList[s.bodyStart[island]+i]] = sv[i];
	}
}

__global__ void refreshKernel(int n, Row* rows, const b4_RigidBodyCL* bodies, bool keepImpulses)
{
	int i = blockIdx.x*blockDim.x + threadIdx.x;
	if (i >= n) return;
	Row& r = rows[i];
	if (r.active) r.rhs = r.bias + freeVelocity(r, bodies);
	// Bilateral impulses are re-solved directly; only the bounded motor rows (index 5) iterate.
	if (!keepImpulses || i%6 != 5) r.impulse = 0.f;
}

// One block per island runs all motor Jacobi iterations. Each iteration is the old
// project -> zero -> scatter, as a delta: every thread computes its new bounded impulse from the
// velocities of the previous iteration, the block synchronizes, then all add (new - old) impulse
// to the shared velocity increments. Identical to rebuilding the increments from scratch.
__device__ float dotLocal(const Row& r, const Velocity* v, int la, int lb)
{
	b4_cuFloat4 zero = b4_cuMakeFloat4(0, 0, 0);
	b4_cuFloat4 la_ = la >= 0 ? v[la].linear : zero, aa = la >= 0 ? v[la].angular : zero;
	b4_cuFloat4 lb_ = lb >= 0 ? v[lb].linear : zero, ab = lb >= 0 ? v[lb].angular : zero;
	return b4_cuDot3F4(r.linear, la_ - lb_) + b4_cuDot3F4(r.angularA, aa) + b4_cuDot3F4(r.angularB, ab);
}

// Same iteration with the island's few bodies' velocity increments in shared memory and each
// motor row held in registers by its thread: no global-memory latency inside the loop.
template<class R> __device__ void motorJacobiLocal(const SparseT<R>& s, Row* rows, const int* degree, const Velocity* bilateral,
	const Velocity* contacts, Velocity* motors, const b4_GpuDviSolverCUDA::Settings& st)
{
	B4_DYNAMIC_SHARED(Velocity, shared);
	const int island = blockIdx.x, nb = s.bodyStart[island+1]-s.bodyStart[island];
	const int m0 = s.motorStart[island], nm = s.motorStart[island+1]-m0;
	Velocity* sb = shared; Velocity* sc = shared+nb; Velocity* sm = shared+2*nb;
	for (int i = threadIdx.x; i < nb; i += blockDim.x)
	{
		const int g = s.bodyList[s.bodyStart[island]+i];
		sb[i] = bilateral[g]; sc[i] = contacts[g]; sm[i] = motors[g];
	}
	Row q = {};
	int la = -1, lb = -1, joint = -1;
	float scale = 0.f;
	const bool mine = threadIdx.x < nm;
	if (mine)
	{
		joint = s.motorJoint[m0+threadIdx.x];
		la = s.motorBody[2*(m0+threadIdx.x)]; lb = s.motorBody[2*(m0+threadIdx.x)+1];
		q = rows[6*joint+5];
		scale = st.relaxation / (fmaxf(1.f, (float)max(degree[q.a], degree[q.b]))*q.diagonal + st.regularization);
	}
	const bool live = mine && q.active && q.motor;
	__shared__ unsigned int changed[2];
	if (threadIdx.x == 0) changed[0] = changed[1] = 0;
	__syncthreads();
	for (int it = 0; it < st.iterations; ++it)
	{
		const int flag = it & 1;
		if (threadIdx.x == 0) changed[flag^1] = 0;
		float d = 0.f;
		if (live)
		{
			float residual = q.rhs + dotLocal(q, sb, la, lb) + dotLocal(q, sc, la, lb) + dotLocal(q, sm, la, lb)
				+ st.regularization*q.impulse;
			float value = fminf(q.upper, fmaxf(q.lower, q.impulse-scale*residual));
			d = value-q.impulse;
			q.impulse = value;
			if (fabsf(d) > st.tolerance) atomicOr(&changed[flag], 1u);
		}
		__syncthreads();
		const bool done = changed[flag] == 0;
		if (live && d != 0.f)
		{
			if (la >= 0) { add(&sm[la].linear, q.massLinearA*d); add(&sm[la].angular, q.massAngularA*d); }
			if (lb >= 0) { add(&sm[lb].linear, q.massLinearB*d); add(&sm[lb].angular, q.massAngularB*d); }
		}
		__syncthreads();
		if (done) break;
	}
	if (live) rows[6*joint+5].impulse = q.impulse;
	for (int i = threadIdx.x; i < nb; i += blockDim.x) motors[s.bodyList[s.bodyStart[island]+i]] = sm[i];
}

template<class R> __global__ void motorJacobiKernel(SparseT<R> s, Row* rows, float* delta, const int* degree, const Velocity* bilateral,
	const Velocity* contacts, Velocity* motors, b4_GpuDviSolverCUDA::Settings st)
{
	if ((s.localOk[blockIdx.x] & 3) == 3) { motorJacobiLocal(s, rows, degree, bilateral, contacts, motors, st); return; }
	const int begin = s.islandStarts[blockIdx.x], end = s.islandStarts[blockIdx.x+1];
	const float e = st.regularization;
	__shared__ unsigned int changed[2];
	if (threadIdx.x == 0) changed[0] = changed[1] = 0;
	__syncthreads();
	for (int it = 0; it < st.iterations; ++it)
	{
		const int flag = it & 1;
		if (threadIdx.x == 0) changed[flag^1] = 0;   // the flag the next iteration will use; nobody reads it now
		for (int p = begin+threadIdx.x; p < end; p += blockDim.x)
		{
			if (s.rowMap[p] % 6) continue;
			const int j = s.rowMap[p]/6;
			Row& q = rows[6*j+5];
			float d = 0.f;
			if (q.active && q.motor)
			{
				float step = st.relaxation / (fmaxf(1.f, (float)max(degree[q.a], degree[q.b]))*q.diagonal + e);
				float residual = q.rhs + dotVelocity(q, bilateral) + dotVelocity(q, contacts) + dotVelocity(q, motors) + e*q.impulse;
				float value = fminf(q.upper, fmaxf(q.lower, q.impulse-step*residual));
				d = value-q.impulse;
				q.impulse = value;
				if (fabsf(d) > st.tolerance) atomicOr(&changed[flag], 1u);
			}
			delta[j] = d;
		}
		__syncthreads();
		const bool done = changed[flag] == 0;   // converged: this iteration's deltas are below tolerance, applied below
		for (int p = begin+threadIdx.x; p < end; p += blockDim.x)
		{
			if (s.rowMap[p] % 6) continue;
			const int j = s.rowMap[p]/6;
			const Row& q = rows[6*j+5];
			const float d = delta[j];
			if (d == 0.f) continue;
			add(&motors[q.a].linear, q.massLinearA*d); add(&motors[q.a].angular, q.massAngularA*d);
			add(&motors[q.b].linear, q.massLinearB*d); add(&motors[q.b].angular, q.massAngularB*d);
		}
		__syncthreads();
		if (done) break;
	}
}

template<class R> __global__ void fusedJointsKernel(SparseT<R> s, Row* rows, const int* degree, Velocity* bilateral, Velocity* motors,
	b4_GpuDviSolverCUDA::Settings st, bool hasMotors)
{
	B4_DYNAMIC_SHARED_ALIGNED(16, unsigned char, smem);
	const int island = blockIdx.x, begin = s.islandStarts[island], n = s.islandStarts[island+1]-begin;
	const int nb = s.bodyStart[island+1]-s.bodyStart[island], ld = n|1;
	const int m0 = s.motorStart[island], nm = s.motorStart[island+1]-m0;
	Velocity* sb = reinterpret_cast<Velocity*>(smem);
	Velocity* sm = sb + s.maxLocalBodies;
	R* rhsS = reinterpret_cast<R*>(sm + s.maxLocalBodies);
	R* inv = rhsS + s.maxFusedRows;
	const int t = threadIdx.x;
	const Velocity zero = {b4_cuMakeFloat4(0, 0, 0), b4_cuMakeFloat4(0, 0, 0)};
	// On-chip state: A^-1 (padded rows), velocity increments, then this thread's rows in registers.
	const R* global = s.inverse + (size_t)s.invOffset[island];
	for (int k = t; k < n*n; k += blockDim.x) inv[(k/n)*ld + k%n] = global[k];
	for (int i = t; i < nb; i += blockDim.x) { sb[i] = zero; sm[i] = motors[s.bodyList[s.bodyStart[island]+i]]; }
	Row br = {}; int la = -1, lb = -1; bool hasB = t < n;
	if (hasB)
	{
		const int row = s.rowMap[begin+t];
		br = rows[row]; la = s.jointLocal[2*(row/6)]; lb = s.jointLocal[2*(row/6)+1];
	}
	Row mr = {}; int mla = -1, mlb = -1, mjoint = -1; float scale = 0.f;
	if (hasMotors && t < nm)
	{
		mjoint = s.motorJoint[m0+t]; mla = s.motorBody[2*(m0+t)]; mlb = s.motorBody[2*(m0+t)+1];
		mr = rows[6*mjoint+5];
		scale = st.relaxation / (fmaxf(1.f, (float)max(degree[mr.a], degree[mr.b]))*mr.diagonal + st.regularization);
	}
	const bool live = hasMotors && t < nm && mr.active && mr.motor;
	__shared__ unsigned int changed[2];
	if (t == 0) changed[0] = changed[1] = 0;
	__syncthreads();
	for (int sweep = 0; sweep < st.couplingIterations; ++sweep)
	{
		bool settled = false;
		if (hasMotors)
		{
			// The bilateral increments sb are fixed during the motor iterations: fold them into the offset once.
			const float offset = live ? mr.rhs + dotLocal(mr, sb, mla, mlb) : 0.f;
			for (int it = 0; it < st.iterations; ++it)
			{
				const int flag = it & 1;
				if (t == 0) changed[flag^1] = 0;
				float d = 0.f;
				if (live)
				{
					float residual = offset + dotLocal(mr, sm, mla, mlb) + st.regularization*mr.impulse;
					float value = fminf(mr.upper, fmaxf(mr.lower, mr.impulse-scale*residual));
					d = value-mr.impulse;
					mr.impulse = value;
					if (fabsf(d) > st.tolerance) atomicOr(&changed[flag], 1u);
				}
				__syncthreads();
				const bool done = changed[flag] == 0;
				if (live && d != 0.f)
				{
					if (mla >= 0) { add(&sm[mla].linear, mr.massLinearA*d); add(&sm[mla].angular, mr.massAngularA*d); }
					if (mlb >= 0) { add(&sm[mlb].linear, mr.massLinearB*d); add(&sm[mlb].angular, mr.massAngularB*d); }
				}
				__syncthreads();
				if (done) { settled = it == 0; break; }
			}
		}
		// A sweep whose first motor iteration changed nothing would repeat the previous sweep's solve exactly.
		if (sweep > 0 && settled) break;
		// Bilateral solve against the current motor increments (no contacts in this path).
		if (hasB) rhsS[t] = br.active ? -(R)br.rhs - dotLocal(br, sm, la, lb) : 0.f;
		for (int i = t; i < nb; i += blockDim.x) sb[i] = zero;
		__syncthreads();
		if (hasB)
		{
			const R* row = inv + (size_t)t*ld;
			R x = 0;
			for (int j = 0; j < n; ++j) x += row[j]*rhsS[j];
			br.impulse = (float)x;
			if (br.active && br.impulse != 0.f)
			{
				if (la >= 0) { add(&sb[la].linear, br.massLinearA*br.impulse); add(&sb[la].angular, br.massAngularA*br.impulse); }
				if (lb >= 0) { add(&sb[lb].linear, br.massLinearB*br.impulse); add(&sb[lb].angular, br.massAngularB*br.impulse); }
			}
		}
		__syncthreads();
	}
	if (hasB) rows[s.rowMap[begin+t]].impulse = br.impulse;
	if (live) rows[6*mjoint+5].impulse = mr.impulse;
	for (int i = t; i < nb; i += blockDim.x)
	{
		const int g = s.bodyList[s.bodyStart[island]+i];
		bilateral[g] = sb[i]; motors[g] = sm[i];
	}
}

__global__ void finishKernel(int n, b4_RigidBodyCL* bodies, const Velocity* bilateral,
	const Velocity* contacts, const Velocity* motors, float dt)
{
	int i = blockIdx.x*blockDim.x + threadIdx.x;
	if (i >= n || bodies[i].m_invMass == 0.f) return;
	auto& b = bodies[i];
	if (bilateral)
	{
		b.m_linVel += bilateral[i].linear + contacts[i].linear + motors[i].linear;
		b.m_angVel += bilateral[i].angular + contacts[i].angular + motors[i].angular;
	}
	if (dt == 0.f) return;
	b.m_pos += b.m_linVel*dt;
	float speed = sqrtf(b4_cuDot3F4(b.m_angVel, b.m_angVel));
	float angle = 0.5f*dt*speed;
	float scale = speed > 1.e-8f ? sinf(angle)/speed : 0.5f*dt;
	b4_cuFloat4 dq = b.m_angVel*scale; dq.w = cosf(angle);
	b.m_quat = b4_cuQuatNormalized(b4_cuQuatMul(dq, b.m_quat));
}

__global__ void breakKernel(int n, const Row* rows, b4_GpuGenericConstraint* joints)
{
	int i = blockIdx.x*blockDim.x + threadIdx.x;
	if (i >= n) return;
	for (int k = 0; k < 6; ++k)
		if (rows[6*i+k].active && fabsf(rows[6*i+k].impulse) >= joints[i].m_breakingImpulseThreshold)
			joints[i].m_flags &= ~B4_CONSTRAINT_FLAG_ENABLED;
}
int blocks(int n) { return (n+127)/128; }

__global__ void copySubsetKernel(int n, const int* indices, b4_GpuGenericConstraint* all,
	b4_GpuGenericConstraint* subset, bool scatter)
{
	int i = blockIdx.x*blockDim.x + threadIdx.x;
	if (i < n)
	{
		if (scatter) all[indices[i]] = subset[i];
		else subset[i] = all[indices[i]];
	}
}

__global__ void dampKernel(int n, b4_RigidBodyCL* bodies, float damping)
{
	int i = blockIdx.x*blockDim.x + threadIdx.x;
	if (i < n && bodies[i].m_invMass > 0.f) bodies[i].m_angVel *= damping;
}

__global__ void beginGroupKernel(int n, b4_RigidBodyCL* bodies, const Velocity* correction, Velocity* input)
{
	int i = blockIdx.x*blockDim.x + threadIdx.x;
	if (i >= n) return;
	bodies[i].m_linVel -= correction[i].linear;
	bodies[i].m_angVel -= correction[i].angular;
	input[i] = {bodies[i].m_linVel, bodies[i].m_angVel};
}

__global__ void endGroupKernel(int n, const b4_RigidBodyCL* bodies, const Velocity* input, Velocity* correction)
{
	int i = blockIdx.x*blockDim.x + threadIdx.x;
	if (i < n) correction[i] = {bodies[i].m_linVel - input[i].linear, bodies[i].m_angVel - input[i].angular};
}
}

void beginJointGroup(int n, joint::b4_RigidBodyCL* bodies, const Velocity* correction, Velocity* input, cudaStream_t stream)
{ if (n) B4_LAUNCH(beginGroupKernel, blocks(n),128,0,stream)(n,bodies,correction,input); }
void endJointGroup(int n, const joint::b4_RigidBodyCL* bodies, const Velocity* input, Velocity* correction, cudaStream_t stream)
{ if (n) B4_LAUNCH(endGroupKernel, blocks(n),128,0,stream)(n,bodies,input,correction); }

void copyJointSubset(int n, const int* indices, joint::b4_GpuGenericConstraint* all,
	joint::b4_GpuGenericConstraint* subset, bool scatter, cudaStream_t stream)
{ if (n) B4_LAUNCH(copySubsetKernel, blocks(n),128,0,stream)(n,indices,all,subset,scatter); }

void advancePoses(int n, joint::b4_RigidBodyCL* bodies, float dt, float damping, cudaStream_t stream)
{
	if (!n) return;
	B4_LAUNCH(finishKernel, blocks(n),128,0,stream)(n,bodies,nullptr,nullptr,nullptr,dt);
	B4_LAUNCH(dampKernel, blocks(n),128,0,stream)(n,bodies,damping);
}

void predict(int n, joint::b4_RigidBodyCL* b, joint::BodyInertia* in, b4_cuFloat4 g, float dt, cudaStream_t st)
{ if(n) B4_LAUNCH(predictKernel, blocks(n),128,0,st)(n,b,in,g,dt); }
void jointLayout(int n, const joint::b4_GpuGenericConstraint* c, unsigned int* counts, unsigned int* offsets, cudaStream_t st)
{ if(n) B4_LAUNCH(layoutKernel, blocks(n),128,0,st)(n,c,counts,offsets); }
void convertJoints(int n, joint::b4_SolverConstraint* src, const joint::b4_GpuGenericConstraint* c,
	const joint::b4_RigidBodyCL* b, Row* r, int* degree, cudaStream_t st)
{ if(n) B4_LAUNCH(convertKernel, blocks(6*n),128,0,st)(n,src,c,b,r,degree); }
void prepareContacts(int n, const b4_cuContact4Data* c, const joint::b4_RigidBodyCL* b,
	const joint::BodyInertia* in, Row* r, float* mu, int* degree, float dt, b4_GpuDviSolverCUDA::Settings s, cudaStream_t st)
{ if(n) B4_LAUNCH(contactKernel, blocks(4*n),128,0,st)(n,c,b,in,r,mu,degree,dt,s); }
template<class R> void factorJoints(SparseT<R> s, const Row* r, float reg, cudaStream_t st)
{
	if (!s.rows) return;
	// For A = J M^-1 J^T + reg*I (J M^-1 J^T >= 0), every true LDL^T pivot satisfies d_k >= reg.
	// Flooring pivots at max(reg, 1e-12) keeps redundant closed loops stable against FP32 rounding
	// in J and M^-1 without altering well-conditioned systems.
	const R minPivot = (R)reg > (R)1.e-12 ? (R)reg : (R)1.e-12;
	B4_LAUNCH(assembleKernel, blocks(s.nonzeros),128,0,st)(s,r,reg);
	const bool useSmall = s.maxDense > 0 && s.maxDense <= 64 && !std::getenv("B4_DISABLE_SMALL_DVI_FUSION");
	if (useSmall) B4_LAUNCH_COOP(factorInvertSmallKernel, s.islands,32,0,st)(s, minPivot);
	else if (s.islands > s.largeIslands) B4_LAUNCH_COOP(factorKernel, s.islands,32,0,st)(s, minPivot);
	for (int level = 0; level < s.factorLevels.levels; ++level)
	{
		int start = s.factorEntries.hostOffsets[level], count = s.factorEntries.hostOffsets[level+1]-start;
		B4_LAUNCH_COOP(factorPanelLevelKernel, (count+3)/4,128,0,st)(s,start,count);
		start = s.factorLevels.hostOffsets[level]; count = s.factorLevels.hostOffsets[level+1]-start;
		B4_LAUNCH_COOP(factorNodeLevelKernel, count,128,0,st)(s,start, minPivot);
	}
	if (s.maxDense && !useSmall) B4_LAUNCH_COOP(invertKernel, s.islands,32,s.maxDense*32*sizeof(R),st)(s);
}
template<class R> void solveLargeJoints(SparseT<R> s, Row* r, const Velocity* c, const Velocity* m, cudaStream_t st)
{
	if (!s.largeIslands) return;
	const int count = s.largeBlocks;
	const int grid = std::min(256, count);
	cudaMemsetAsync(s.workCounter, 0, sizeof(int), st);
	cudaMemsetAsync(s.rowReady, 0, s.rows*sizeof(int), st);
	B4_LAUNCH_COOP((triangularQueueKernel<R,true>), grid,128,0,st)(s,r,c,m,count);
	cudaMemsetAsync(s.workCounter, 0, sizeof(int), st);
	cudaMemsetAsync(s.rowReady, 0, s.rows*sizeof(int), st);
	B4_LAUNCH_COOP((triangularQueueKernel<R,false>), grid,128,0,st)(s,r,c,m,count);
}
template<class R> void solveJoints(SparseT<R> s, Row* r, const Velocity* c, const Velocity* m, cudaStream_t st)
{
	if (!s.rows) return;
	if (s.islands > s.largeIslands) B4_LAUNCH_COOP(solveKernel, s.islands,128,s.maxDense*sizeof(R),st)(s,r,c,m);
	solveLargeJoints(s,r,c,m,st);
}
template<class R> void solveJointsFused(SparseT<R> s, Row* r, const int* degree, Velocity* bilateral, Velocity* motors,
	b4_GpuDviSolverCUDA::Settings st, bool hasMotors, cudaStream_t stream)
{
	if (!s.rows || !s.maxFusedRows) return;
	const int n = s.maxFusedRows;
	const size_t shared = 2*(size_t)s.maxLocalBodies*sizeof(Velocity) + (size_t)n*sizeof(R) + (size_t)n*(n+1)*sizeof(R);
	B4_LAUNCH_COOP(fusedJointsKernel, s.islands,64,shared,stream)(s,r,degree,bilateral,motors,st,hasMotors);
}
template<class R> void solveAndScatterJoints(SparseT<R> s, Row* r, const Velocity* c, const Velocity* m, Velocity* bilateral, cudaStream_t st)
{
	if (!s.rows) return;
	const size_t shared = (size_t)s.maxLocalBodies*sizeof(Velocity) + (size_t)s.maxDense*sizeof(R);
	if (s.islands > s.largeIslands) B4_LAUNCH_COOP(solveScatterKernel, s.islands,128,shared,st)(s,r,c,m,bilateral);
	if (s.largeIslands)
	{
		solveLargeJoints(s,r,c,m,st);
		if (s.largeBodies) B4_LAUNCH(clearLargeBodiesKernel, blocks(s.largeBodies),128,0,st)(s.largeBodies,s.largeBodyList,bilateral);
		for (int color = 0; color < s.scatterColors.levels; ++color)
		{
			const int start = s.scatterColors.hostOffsets[color], count = s.scatterColors.hostOffsets[color+1]-start;
			B4_LAUNCH(scatterColorKernel, blocks(count),128,0,st)(s,r,bilateral,start,count);
		}
	}
}
void refreshJointRows(int n, Row* r, const joint::b4_RigidBodyCL* b, bool keep, cudaStream_t st)
{ if(n) B4_LAUNCH(refreshKernel, blocks(n),128,0,st)(n,r,b,keep); }
template<class R> void iterateMotors(SparseT<R> s, Row* r, float* delta, const int* degree, const Velocity* b, const Velocity* c, Velocity* m,
	b4_GpuDviSolverCUDA::Settings st, cudaStream_t stream)
{ if(s.rows) B4_LAUNCH_COOP(motorJacobiKernel, s.islands,32,s.maxLocalBodies*3*sizeof(Velocity),stream)(s,r,delta,degree,b,c,m,st); }
void scatter(int n, const Row* r, Velocity* v, cudaStream_t st)
{ if(n) B4_LAUNCH(scatterKernel, blocks(n),128,0,st)(n,r,v,nullptr,1,0); }
template<class R> void scatterBilateral(SparseT<R> s, const Row* r, Velocity* v, cudaStream_t st)
{ if(s.rows) B4_LAUNCH(scatterKernel, blocks(s.rows),128,0,st)(s.rows,r,v,s.rowMap,1,0); }
void scatterMotors(int n, const Row* r, Velocity* v, cudaStream_t st)
{ if(n) B4_LAUNCH(scatterKernel, blocks(n),128,0,st)(n,r,v,nullptr,6,5); }
void projectContacts(int n, Row* r, const float* mu, const int* degree, const Velocity* b,
	const Velocity* c, const Velocity* m, b4_GpuDviSolverCUDA::Settings s, cudaStream_t st)
{ if(n) B4_LAUNCH(projectKernel, blocks(n),128,0,st)(n,r,mu,degree,b,c,m,s,false); }
void projectMotors(int n, Row* r, const int* degree, const Velocity* b,
	const Velocity* c, const Velocity* m, b4_GpuDviSolverCUDA::Settings s, cudaStream_t st)
{ if(n) B4_LAUNCH(projectKernel, blocks(n),128,0,st)(n,r,nullptr,degree,b,c,m,s,true); }
void finish(int n, joint::b4_RigidBodyCL* b, const Velocity* j, const Velocity* c, const Velocity* m, float dt, cudaStream_t st)
{ if(n) B4_LAUNCH(finishKernel, blocks(n),128,0,st)(n,b,j,c,m,dt); }
void breakJoints(int n, const Row* r, joint::b4_GpuGenericConstraint* c, cudaStream_t st)
{ if(n) B4_LAUNCH(breakKernel, blocks(n),128,0,st)(n,r,c); }

#define B4_DVI_INSTANTIATE(R) \
	template void factorJoints<R>(SparseT<R>, const Row*, float, cudaStream_t); \
	template void solveJoints<R>(SparseT<R>, Row*, const Velocity*, const Velocity*, cudaStream_t); \
	template void solveJointsFused<R>(SparseT<R>, Row*, const int*, Velocity*, Velocity*, b4_GpuDviSolverCUDA::Settings, bool, cudaStream_t); \
	template void solveAndScatterJoints<R>(SparseT<R>, Row*, const Velocity*, const Velocity*, Velocity*, cudaStream_t); \
	template void iterateMotors<R>(SparseT<R>, Row*, float*, const int*, const Velocity*, const Velocity*, Velocity*, b4_GpuDviSolverCUDA::Settings, cudaStream_t); \
	template void scatterBilateral<R>(SparseT<R>, const Row*, Velocity*, cudaStream_t);
B4_DVI_INSTANTIATE(float)
B4_DVI_INSTANTIATE(double)

} }
