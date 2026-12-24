// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
See b4_ArticulationKernelsCUDA.h.
*/
// cub comes before any MMP header: b4_CudaMath.h defines the OpenCL shim
// `#define __constant const`, and CCCL (CUDA 13.x) declares an alias template
// named __constant in cuda/__utility/__basic_any/basic_any_fwd.h.
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <cuda_pipeline.h>

#include "articulation_kernels_cuda.h"

#include <cfloat>
#include <climits>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#ifdef B4_CPU
#include "bullet4/common/array.h"
#include "bullet4/cpu/cpu_launch_clamp.h"
#endif

#include "bullet4/shared/contact4_data.h"
#include "bullet4/shared/rigid_body_data.h"
#include "bullet4/shared/solver_grid.h"
#include "spatial_cuda.h"

namespace b4_cuda
{
namespace articulation
{
using pgsmanifold::BodyMass;
using pgsmanifold::BodyState;
using pgsmanifold::ContactConstraint;
using pgsmanifold::Params;
using pgsmanifold::Softness;

namespace
{
const int kBlock = 64;
//	solvePassKernel's warps per block: one, so that a warp whose robots are done frees its place on the SM at once.
//	With 4, a block held its place until its slowest robot was done (fallen humanoids' manifolds vary): 14.7% of
//	the SM's warps active against 25% possible (Nsight Compute, 16,384 humanoids), the passes waiting on memory.
const int kWarpsPerBlock = 1;
//	colourRobots: one block, at most kMaxColourRounds rounds
const int kColourThreads = 1024;
const int kMaxColourRounds = 64;
//	solveCells: warps per block (a block per cell)
const int kCellWarps = 8;
//	A manifold's constraint as float4s: a robot's group copies it into shared memory together, a float4 a lane
//	(copyConstraint).
constexpr int kConstraintVecs = sizeof(ContactConstraint) / sizeof(float4);
static_assert(sizeof(ContactConstraint) % sizeof(float4) == 0, "ContactConstraint is loaded as float4s");

// --- small vector and quaternion helpers, as b4_PgsManifoldKernelsCUDA.cu ------

__device__ __forceinline__ float3 v3(const b4_cuFloat4& a) { return make_float3(a.x, a.y, a.z); }
__device__ __forceinline__ b4_cuFloat4 f4(float3 a, float w) { return b4_cuMakeFloat4(a.x, a.y, a.z, w); }
__device__ __forceinline__ float3 operator+(float3 a, float3 b) { return make_float3(a.x + b.x, a.y + b.y, a.z + b.z); }
__device__ __forceinline__ float3 operator-(float3 a, float3 b) { return make_float3(a.x - b.x, a.y - b.y, a.z - b.z); }
__device__ __forceinline__ float3 operator*(float s, float3 a) { return make_float3(s * a.x, s * a.y, s * a.z); }
__device__ __forceinline__ float dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ __forceinline__ float3 cross(float3 a, float3 b)
{
	return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}

struct Quat
{
	float3 v;
	float s;
};
__device__ __forceinline__ Quat quat(const b4_cuFloat4& q) { return Quat{make_float3(q.x, q.y, q.z), q.w}; }
__device__ __forceinline__ b4_cuFloat4 f4(Quat q) { return b4_cuMakeFloat4(q.v.x, q.v.y, q.v.z, q.s); }
__device__ __forceinline__ float3 rotate(Quat q, float3 v)
{
	float3 t1 = cross(q.v, v);
	float3 t2 = t1 + q.s * v;
	float3 t3 = cross(q.v, t2);
	return v + 2.f * t3;
}
__device__ __forceinline__ Quat mulQuat(Quat q1, Quat q2)
{
	float3 t1 = cross(q1.v, q2.v);
	float3 t2 = t1 + q1.s * q2.v;
	float3 t3 = t2 + q2.s * q1.v;
	return Quat{t3, q1.s * q2.s - dot(q1.v, q2.v)};
}
__device__ __forceinline__ Quat conjugate(Quat q) { return Quat{make_float3(-q.v.x, -q.v.y, -q.v.z), q.s}; }
__device__ __forceinline__ Quat normalizeQuat(Quat q)
{
	float lengthSq = dot(q.v, q.v) + q.s * q.s;
	if (lengthSq > 1000.f * FLT_MIN)
	{
		float s = rsqrtf(lengthSq);
		return Quat{s * q.v, s * q.s};
	}
	return Quat{make_float3(0.f, 0.f, 0.f), 1.f};
}

struct Mat3
{
	float3 r0, r1, r2;
};
__device__ __forceinline__ float3 mul(const Mat3& m, float3 v) { return make_float3(dot(m.r0, v), dot(m.r1, v), dot(m.r2, v)); }
__device__ __forceinline__ Mat3 loadMat(const b4_cuFloat4* rows) { return Mat3{v3(rows[0]), v3(rows[1]), v3(rows[2])}; }

__device__ __forceinline__ float get(const b4_cuFloat4& v, int k) { return k == 0 ? v.x : k == 1 ? v.y : k == 2 ? v.z : v.w; }
__device__ __forceinline__ void set(b4_cuFloat4& v, int k, float x)
{
	if (k == 0) v.x = x;
	else if (k == 1) v.y = x;
	else if (k == 2) v.z = x;
	else v.w = x;
}

// --- robots --------------------------------------------------------------------

//	The chain of degrees of freedom that move a link, ancestors first.
__device__ __forceinline__ const int* chainOf(const Tables& t, const Type& type, int link, int& length)
{
	const int start = t.pool[type.chainStart + link];
	length = t.pool[type.chainStart + link + 1] - start;
	return t.pool + type.chainDofs + start;
}

__device__ __forceinline__ float3 axisAngular(const Instance& r, int dof)
{
	const float* a = r.axis + 6 * dof * r.stride;
	return make_float3(a[0], a[r.stride], a[2 * r.stride]);
}
__device__ __forceinline__ float3 axisLinear(const Instance& r, int dof)
{
	const float* a = r.axis + (6 * dof + 3) * r.stride;
	return make_float3(a[0], a[r.stride], a[2 * r.stride]);
}

//	A degree of freedom's axis, from Tables::axesT for an external robot when there is one (transposed this step).
__device__ __forceinline__ float3 axisAngular(const Tables& t, int instance, const Instance& r, int dof)
{
	if (t.axesT && r.robot < 0)
	{
		const float* a = t.axesT + (size_t)instance * 6 * t.maxDofs + 6 * dof;
		return make_float3(a[0], a[1], a[2]);
	}
	return axisAngular(r, dof);
}
__device__ __forceinline__ float3 axisLinear(const Tables& t, int instance, const Instance& r, int dof)
{
	if (t.axesT && r.robot < 0)
	{
		const float* a = t.axesT + (size_t)instance * 6 * t.maxDofs + 6 * dof + 3;
		return make_float3(a[0], a[1], a[2]);
	}
	return axisLinear(r, dof);
}

__device__ __forceinline__ const float* rowsJ(const Tables& t, const float* rows, int side, int row)
{
	return rows + (size_t)side * t.rowStride + row * t.chainStride;
}
__device__ __forceinline__ const float* rowsW(const Tables& t, const float* rows, int side, int row)
{
	return rows + (size_t)side * t.rowStride + kRows * t.chainStride + row * t.maxDofs;
}

//	Whether a robot's rows are in factor coordinates this step (Tables::factorRows).
__device__ __forceinline__ bool factorRowsOf(const Tables& t, int instance, const Instance& r)
{
	return t.factorRows && t.coupled && t.factorsT && r.robot < 0 && r.factor && !t.coupled[instance] &&
		   instance != t.pick.instance && t.types[r.type].numCouplings == 0;
}

//	A row of a side in factor coordinates (Tables::factorRows) times another row (of the same side, or of the other
//	side of a manifold between two links of one robot): Z . Z over the chains' common part, their shared ancestors
//	(chains ancestors first).
__device__ float factorRowProduct(const Tables& t, const float* rows, int sideA, const int* chainA, int lengthA,
								  int rowA, int sideB, const int* chainB, int lengthB, int rowB)
{
	const float* a = rowsJ(t, rows, sideA, rowA);
	const float* b = rowsJ(t, rows, sideB, rowB);
	float sum = 0.f;
	for (int k = 0; k < lengthA && k < lengthB && chainA[k] == chainB[k]; ++k)
		sum += a[k] * b[k];
	return sum;
}

//	Solves M x = y in place with the factorization M = L^T D L, for a y that is
//	nonzero only on the chain (which holds all its ancestors).
__device__ void solveFactor(const Tables& t, const Type& type, const Instance& r, const int* chain, int chainLength,
							float* x)
{
	const int* parent = t.pool + type.parent;
	const int* factorIndex = t.pool + type.factorIndex;
	const float* factor = r.factor;
	const int stride = r.stride;
	//	L^T z = y, descendants first; only the chain is nonzero
	for (int c = chainLength - 1; c >= 0; --c)
	{
		const int i = chain[c];
		const float xi = x[i];
		int o = factorIndex[i] + 1;
		for (int j = parent[i]; j >= 0; j = parent[j], ++o)
			x[j] -= factor[o * stride] * xi;
	}
	for (int c = 0; c < chainLength; ++c)
	{
		const int i = chain[c];
		x[i] /= factor[factorIndex[i] * stride];
	}
	//	L x = D^-1 z, over all degrees of freedom, ancestors first
	for (int i = 0; i < type.numDofs; ++i)
	{
		float xi = x[i];
		int o = factorIndex[i] + 1;
		for (int j = parent[i]; j >= 0; j = parent[j], ++o)
			xi -= factor[o * stride] * x[j];
		x[i] = xi;
	}
}

//	solveFactor with the instance's factor in shared memory (factor[o] for its factor[o * stride]), and x too.
__device__ void solveFactorShared(const int* parent, const int* factorIndex, const float* factor, const int* chain,
								  int chainLength, int numDofs, float* x)
{
	for (int c = chainLength - 1; c >= 0; --c)
	{
		const int i = chain[c];
		const float xi = x[i];
		int o = factorIndex[i] + 1;
		for (int j = parent[i]; j >= 0; j = parent[j], ++o)
			x[j] -= factor[o] * xi;
	}
	for (int c = 0; c < chainLength; ++c)
	{
		const int i = chain[c];
		x[i] /= factor[factorIndex[i]];
	}
	for (int i = 0; i < numDofs; ++i)
	{
		float xi = x[i];
		int o = factorIndex[i] + 1;
		for (int j = parent[i]; j >= 0; j = parent[j], ++o)
			xi -= factor[o] * x[j];
		x[i] = xi;
	}
}

//	solveFactorShared for the kRows rows of a side at once, by a warp (x of row r at xs + r n, a row unused where
//	setup[r][6] is 0): each part's operations spread over the lanes - the L^T pass's updates of a chain entry's
//	ancestors, the division by D, and the L pass a level of the tree at a time (Type::levels) - each value's
//	operations in solveFactorShared's order, so the same results.
__device__ void solveFactorWarp(int lane, const Tables& t, const Type& type, const float* factor, const int* chain,
								int chainLength, const float (*setup)[8], float* xs)
{
	const int n = type.numDofs;
	const int* parent = t.pool + type.parent;
	const int* factorIndex = t.pool + type.factorIndex;
	//	L^T z = y, descendants first: chain[c]'s ancestors are chain[c - 1] (L at factorIndex + 1), chain[c - 2], ...
	for (int c = chainLength - 1; c > 0; --c)
	{
		const int i = chain[c];
		const int o = factorIndex[i] + c;  // (+ c - a for ancestor chain[a])
		for (int item = lane; item < kRows * c; item += 32)
		{
			const int row = item / c, a = item % c;
			if (setup[row][6] != 0.f)
				xs[row * n + chain[a]] -= factor[o - a] * xs[row * n + i];
		}
		__syncwarp();
	}
	for (int item = lane; item < kRows * chainLength; item += 32)
	{
		const int row = item / chainLength, c = item % chainLength;
		if (setup[row][6] != 0.f)
			xs[row * n + chain[c]] /= factor[factorIndex[chain[c]]];
	}
	__syncwarp();
	//	L x = D^-1 z over all degrees of freedom, a level after another (the root's has no ancestors)
	const int* levels = t.pool + type.levels;
	const int* levelStart = t.pool + type.levelStart;
	for (int level = 1; level < type.numLevels; ++level)
	{
		const int first = levelStart[level], count = levelStart[level + 1] - first;
		for (int item = lane; item < kRows * count; item += 32)
		{
			const int row = item / count, i = levels[first + item % count];
			if (setup[row][6] == 0.f)
				continue;
			float* x = xs + row * n;
			float xi = x[i];
			int o = factorIndex[i] + 1;
			for (int j = parent[i]; j >= 0; j = parent[j], ++o)
				xi -= factor[o] * x[j];
			x[i] = xi;
		}
		__syncwarp();
	}
}

//	The side's used rows in factor coordinates (Tables::factorRows): Z = D^-1/2 L^-T J^T, solveFactorWarp's L^T pass
//	along the chain (x of row r at xs + r n, J on the chain) and D^-1/2 for its D^-1, and no forward pass: Z is on
//	the chain only.
__device__ void factorRowsWarp(int lane, const Tables& t, const Type& type, const float* factor, const int* chain,
							   int chainLength, const float (*setup)[8], float* xs)
{
	const int n = type.numDofs;
	const int* factorIndex = t.pool + type.factorIndex;
	for (int c = chainLength - 1; c > 0; --c)
	{
		const int i = chain[c];
		const int o = factorIndex[i] + c;  // (+ c - a for ancestor chain[a])
		for (int item = lane; item < kRows * c; item += 32)
		{
			const int row = item / c, a = item % c;
			if (setup[row][6] != 0.f)
				xs[row * n + chain[a]] -= factor[o - a] * xs[row * n + i];
		}
		__syncwarp();
	}
	for (int item = lane; item < kRows * chainLength; item += 32)
	{
		const int row = item / chainLength, c = item % chainLength;
		if (setup[row][6] != 0.f)
			xs[row * n + chain[c]] /= sqrtf(factor[factorIndex[chain[c]]]);
	}
	__syncwarp();
}

//	The world motion vector of a degree of freedom about the point ref (in the
//	robot's frame), from its motion vector about the origin.
__device__ __forceinline__ spatial::Vec axisAbout(const Instance& r, int dof, float3 ref)
{
	const float3 w = axisAngular(r, dof);
	return spatial::Vec{w, axisLinear(r, dof) + cross(w, ref)};
}

template <int MaxDepth>
__device__ void outwardResponse(const Tables& t, const Instance& r, spatial::Vec Z, float* x, spatial::Vec* scratch);

//	The response w = M^-1 J^T of a robot with built-in dynamics to a unit impulse
//	on a link, along direction at point (in the robot's frame), or with twist a
//	unit angular impulse about direction: Bullet's
//	btMultiBody::calcAccelerationDeltasMultiDof with the U, 1/D and the base's
//	inertia factor of the robot's articulated body algorithm
//	(b4_RobotDynamicsCUDA.h).
//	The impulse's zero-acceleration force goes in along the link's chain, then the
//	accelerations out over all bodies, depth first. x (one per degree of freedom,
//	zero off the chain) gets w. MaxDepth: at least the robot's bodies' depth, the outward path on the stack; 0: the
//	path in scratch (responsePathFloats(Tables::maxDepth) floats), for robots deeper than kMaxChain.
template <int MaxDepth = kMaxChain>
__device__ void responseToImpulse(const Tables& t, const Instance& r, int link, bool twist, float3 direction,
								  float3 point, float* x, spatial::Vec* scratch = nullptr)
{
	const robot::Robot rb = t.robot.robots[r.robot];
	const robot::Model m = t.robot.models[rb.model];
	const robot::Body* bodies = t.robot.bodies + m.firstBody;
	const float* response = rb.response;
	const float* base = response + 7 * m.numBodies;  // the base's inertia factor, reference point
	const float3 ref = make_float3(base[21], base[22], base[23]);
	const int baseDofs = m.floating ? 6 : 0;
	//	the impulse as a spatial force about the reference point
	const spatial::Vec F = twist ? spatial::Vec{direction, make_float3(0.f, 0.f, 0.f)}
								 : spatial::Vec{cross(point - ref, direction), direction};
	spatial::Vec Z = spatial::scale(-1.f, F);
	for (int i = t.robot.links[m.firstLink + link].body; i > 0; i = bodies[i].parent)
	{
		const int dof = baseDofs + i - 1;
		const float* u = response + 7 * i;
		const float y = -spatial::dot(axisAbout(r, dof, ref), Z);
		x[dof] = y;
		Z = spatial::add(Z, spatial::scale(y * u[6], spatial::load(u)));
	}
	outwardResponse<MaxDepth>(t, r, Z, x, scratch);
}

//	The outward half of a response (responseToImpulse, responseToJointImpulse): x holds the inward pass's u of each
//	degree of freedom (zero off the impulse's chains) and Z the bias force the impulse leaves at the base; x gets
//	the response, the accelerations out over all bodies, depth first. The path (each depth's acceleration) on the
//	stack (MaxDepth > 0) or in scratch (MaxDepth 0: robots deeper than kMaxChain).
template <int MaxDepth = kMaxChain>
__device__ void outwardResponse(const Tables& t, const Instance& r, spatial::Vec Z, float* x, spatial::Vec* scratch)
{
	const robot::Robot rb = t.robot.robots[r.robot];
	const robot::Model m = t.robot.models[rb.model];
	const robot::Body* bodies = t.robot.bodies + m.firstBody;
	const float* response = rb.response;
	const float* base = response + 7 * m.numBodies;
	const float3 ref = make_float3(base[21], base[22], base[23]);
	const int baseDofs = m.floating ? 6 : 0;
	spatial::Vec stackPath[MaxDepth > 0 ? MaxDepth + 1 : 1];
	spatial::Vec* path = MaxDepth > 0 ? stackPath : scratch;
	path[0] = spatial::zero();
	if (m.floating)
	{
		path[0] = spatial::scale(-1.f, spatial::choleskySolve(base, Z));
		spatial::store(x, path[0]);
	}
	for (int i = 1; i < m.numBodies; ++i)
	{
		const int depth = bodies[i].depth;
		const int dof = baseDofs + i - 1;
		const float* u = response + 7 * i;
		const spatial::Vec a = path[depth - 1];
		const float qdd = (x[dof] - spatial::dot(a, spatial::load(u))) * u[6];
		x[dof] = qdd;
		path[depth] = spatial::add(a, spatial::scale(qdd, axisAbout(r, dof, ref)));
	}
}

//	The response w = M^-1 J^T of a robot with built-in dynamics to a joint-space impulse: tauA on the joint of
//	body a and tauB on that of body b (revolute or prismatic joints), as responseToImpulse - the torques' u go in
//	along each body's chain (u = tau at the body itself, then -S^T Z, adding up where the chains meet), then the
//	accelerations out. x (one per degree of freedom, zero) gets w.
template <int MaxDepth = kMaxChain>
__device__ void responseToJointImpulse(const Tables& t, const Instance& r, int a, float tauA, int b, float tauB,
									   float* x, spatial::Vec* scratch = nullptr)
{
	const robot::Robot rb = t.robot.robots[r.robot];
	const robot::Model m = t.robot.models[rb.model];
	const robot::Body* bodies = t.robot.bodies + m.firstBody;
	const float* response = rb.response;
	const float* base = response + 7 * m.numBodies;
	const float3 ref = make_float3(base[21], base[22], base[23]);
	const int baseDofs = m.floating ? 6 : 0;
	spatial::Vec Z0 = spatial::zero();
	for (int side = 0; side < 2; ++side)
	{
		float tau = side ? tauB : tauA;
		spatial::Vec Z = spatial::zero();
		for (int i = side ? b : a; i > 0; i = bodies[i].parent)
		{
			const int dof = baseDofs + i - 1;
			const float* u = response + 7 * i;
			const float y = tau - spatial::dot(axisAbout(r, dof, ref), Z);
			tau = 0.f;
			x[dof] += y;
			Z = spatial::add(Z, spatial::scale(y * u[6], spatial::load(u)));
		}
		Z0 = spatial::add(Z0, Z);
	}
	outwardResponse<MaxDepth>(t, r, Z0, x, scratch);
}

//	The path of a robot's responses in Tables::responseScratch (robots deeper than kMaxChain): slot 0 for
//	couplingRows and testResponse, 1 + row for loopRows' rows.
__device__ __forceinline__ spatial::Vec* responsePath(const Tables& t, int robot, int slot)
{
	return reinterpret_cast<spatial::Vec*>(t.responseScratch + (size_t)robot * t.responseScratchFloats +
										   (size_t)slot * responsePathFloats(t.maxDepth));
}

template <int MaxDepth>
__global__ void testResponseKernel(Tables t, int instance, int link, int twist, float3 direction, float3 point,
								   float* out)
{
	const Instance r = t.instances[instance];
	const int n = t.types[r.type].numDofs;
	for (int k = 0; k < n; ++k)
		out[k] = 0.f;
	responseToImpulse<MaxDepth>(t, r, link, twist != 0, direction, point, out,
								MaxDepth > 0 ? nullptr : responsePath(t, r.robot, 0));
}

__global__ void filterPairsKernel(int numPairs, b4_cuInt4* pairs, const int* gNumPairs, const int* bodyWorlds,
								  const b4_cuInt2* bodyFilters, Tables t, int selfCollision, int skipBody)
{
	if (gNumPairs)
		numPairs = min(numPairs, *gNumPairs);
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= numPairs)
		return;
	const int a = pairs[i].x, b = pairs[i].y;
	bool reject = false;
	if (bodyWorlds)
	{
		const int wa = bodyWorlds[a], wb = bodyWorlds[b];
		reject = wa >= 0 && wb >= 0 && wa != wb;
	}
	if (!reject && bodyFilters)
	{
		//	MuJoCo's rule: contype of one and conaffinity of the other
		const b4_cuInt2 fa = bodyFilters[a], fb = bodyFilters[b];
		reject = ((fa.x & fb.y) | (fb.x & fa.y)) == 0;
	}
	if (!reject && t.bodyLinks)
	{
		const b4_cuInt2 la = t.bodyLinks[a], lb = t.bodyLinks[b];
		if (la.x >= 0 && la.x == lb.x)
		{
			const Type type = t.types[t.instances[la.x].type];
			reject = !selfCollision || t.pool[type.adjacent + la.y * type.numLinks + lb.y];
		}
	}
	if (reject)
	{
		pairs[i].x = skipBody;
		pairs[i].y = skipBody;
	}
}

__global__ void classifyKernel(int n, const int* gCount, const ContactConstraint* constraints, Tables t,
							   long long* counts)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n)
		return;
	if (gCount && i >= *gCount)
	{
		counts[i] = 0LL;  // not a contact this step
		return;
	}
	const ContactConstraint& c = constraints[i];
	const int sides = (t.bodyLinks[c.bodyA].x >= 0 ? 1 : 0) + (t.bodyLinks[c.bodyB].x >= 0 ? 1 : 0);
	counts[i] = sides ? 1LL + ((long long)sides << 32) : 0LL;
}

__global__ void buildManifoldsKernel(int n, ContactConstraint* constraints, Tables t, const long long* counts,
									 const long long* scanned, int sideCapacity, Manifold* manifolds, Side* sides,
									 unsigned int* keys, unsigned int* values, int* overflow)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n)
		return;
	keys[i] = (unsigned int)t.numInstances;  // not a robot's (sorted last)
	values[i] = 0u;
	if (counts[i] == 0)
		return;
	const long long before = scanned[i] - counts[i];
	const int m = (int)(before & 0xffffffffLL);
	int s = (int)(before >> 32);
	const int numSides = (int)(counts[i] >> 32);
	values[i] = (unsigned int)m;
	ContactConstraint& c = constraints[i];
	const b4_cuInt2 la = t.bodyLinks[c.bodyA], lb = t.bodyLinks[c.bodyB];
	const bool self = la.x >= 0 && la.x == lb.x;
	if (t.selfFriction != 1.f && self)
	{
		//	two links of one robot: their friction coefficient scaled (setSelfCollisionFriction), which also bounds
		//	the twist friction; frictionless (0, as MuJoCo's humanoid), no friction carried over from the last step
		//	either (else the warm start applies it before a sweep clamps it; a scaled one came from a solve that
		//	clamped it already)
		c.normal.w *= t.selfFriction;
		if (t.selfFriction == 0.f)
			c.friction.x = c.friction.y = c.centerA.w = 0.f;
	}
	if (t.coupled && !self && !pgsmanifold::frictionIsStatic(c.friction.z))
	{
		//	(friction.z: 1 against a static body, prepareManifold's) another robot or a moving body: their passes
		//	go together, colour by colour (Tables::coupled)
		if (la.x >= 0)
			t.coupled[la.x] = 1;
		if (lb.x >= 0)
			t.coupled[lb.x] = 1;
	}
	if (s + numSides > sideCapacity)
	{
		//	no room for its rows this step: the rigid passes solve it, with the
		//	robot's links fixed
		manifolds[m].constraint = -1;
		for (int k = s; k < sideCapacity; ++k)
			sides[k].instance = -1;
		atomicAdd(overflow, 1);
		return;
	}
	//	the rigid passes skip it
	c.centerB.w = 1.f;
	Manifold manifold;
	manifold.constraint = i;
	manifold.owner = 0x7fffffff;
	const int bodies[2] = {c.bodyA, c.bodyB};
	for (int k = 0; k < 2; ++k)
	{
		const b4_cuInt2 link = t.bodyLinks[bodies[k]];
		manifold.side[k] = -1;
		if (link.x < 0)
			continue;
		Side side;
		side.instance = link.x;
		side.link = link.y;
		side.constraint = i;
		side.isB = k;
		sides[s] = side;
		manifold.side[k] = s++;
		manifold.owner = min(manifold.owner, link.x);
	}
	manifolds[m] = manifold;
	keys[i] = (unsigned int)manifold.owner;
}

__global__ void findRangesKernel(int n, int numInstances, const unsigned int* keys, int* rangeStart, int* rangeEnd)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n)
		return;
	const unsigned int key = keys[i];
	if (key >= (unsigned int)numInstances)
		return;
	if (i == 0 || keys[i - 1] != key)
		rangeStart[key] = i;
	if (i == n - 1 || keys[i + 1] != key)
		rangeEnd[key] = i + 1;
}

__global__ void canonicalKeysKernel(int n, const ContactConstraint* constraints, const b4_cuContact4Data* contacts,
									const Manifold* manifolds, const Side* sides, Tables t, const unsigned int* ownerKeys,
									const unsigned int* manifoldOf, unsigned int* otherKeys, unsigned int* compositeKeys,
									unsigned int* iota)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n)
		return;
	iota[i] = (unsigned int)i;
	const unsigned int owner = ownerKeys[i];
	if (owner >= (unsigned int)t.numInstances)
	{
		otherKeys[i] = 0xffffffffu;
		compositeKeys[i] = (unsigned int)t.numInstances << kCanonicalShift;
		return;
	}
	const Manifold m = manifolds[manifoldOf[i]];
	const ContactConstraint& c = constraints[i];
	const int bodies[2] = {c.bodyA, c.bodyB};
	const int children[2] = {contacts[i].m_childIndexA, contacts[i].m_childIndexB};
	//	the owner's side: of the owner's instance; with both sides of it (self-collision), the lower link
	int own = -1;
	for (int k = 0; k < 2; ++k)
	{
		if (m.side[k] < 0)
			continue;
		const Side s = sides[m.side[k]];
		if (s.instance != (int)owner)
			continue;
		if (own < 0 || s.link < sides[m.side[own]].link)
			own = k;
	}
	if (own < 0)
		own = m.side[0] >= 0 ? 0 : 1;
	const int other = 1 - own;
	const int ownLink = m.side[own] >= 0 ? sides[m.side[own]].link : 0;
	compositeKeys[i] = (owner << kCanonicalShift) | ((unsigned int)(ownLink & 0xff) << 6) |
					   ((unsigned int)(children[own] + 1) & 0x3fu);
	otherKeys[i] = ((unsigned int)(bodies[other] & 0xffffff) << 8) | ((unsigned int)(children[other] + 1) & 0xffu);
}

__global__ void gatherCanonicalKernel(int n, const unsigned int* order, const unsigned int* compositeIn,
									  const unsigned int* manifoldIn, unsigned int* compositeOut, unsigned int* manifoldOut)
{
	const int j = blockIdx.x * blockDim.x + threadIdx.x;
	if (j >= n)
		return;
	const unsigned int i = order[j];
	compositeOut[j] = compositeIn[i];
	manifoldOut[j] = manifoldIn[i];
}

__global__ void ownersOfCompositeKernel(int n, unsigned int* keys)
{
	const int j = blockIdx.x * blockDim.x + threadIdx.x;
	if (j < n)
		keys[j] >>= kCanonicalShift;
}

//	One thread per row of a Side: J over the link's chain, and w = M^-1 J^T.
//	MaxDofs > 0: w is worked out in an array on the stack, then written (the robots have at most MaxDofs degrees of
//	freedom and MaxDepth levels of bodies): the stack interleaves the threads' arrays, so a warp's accesses to a
//	degree of freedom coalesce. 0: in place, in its row. The driver reserves a kernel's stack for every thread the GPU
//	can run, and more than 1 KB costs memory (see b4_SatClipHullContactsCUDA.cu): an array of all kMaxDofs would.
template <int MaxDofs, int MaxDepth>
__device__ void prepareRow(int sideIndex, int row, const Side* sides, const ContactConstraint* constraints,
						   const b4_cuRigidBodyData* bodies, const Tables& t, float* rows, int* sideDofs)
{
	const Side side = sides[sideIndex];
	if (side.instance < 0)
		return;
	const Instance r = t.instances[side.instance];
	const Type type = t.types[r.type];
	const ContactConstraint& c = constraints[side.constraint];
	int chainLength;
	const int* chain = chainOf(t, type, side.link, chainLength);
	if (row == 0)
	{
		for (int k = 0; k < t.chainStride; ++k)
			sideDofs[sideIndex * t.chainStride + k] = k < chainLength ? chain[k] : -1;
	}
	float* J = rows + (size_t)sideIndex * t.rowStride + row * t.chainStride;
	float* W = rows + (size_t)sideIndex * t.rowStride + kRows * t.chainStride + row * t.maxDofs;

	const float3 normal = v3(c.normal);
	const float3 direction = row == kRowTangent1 ? v3(c.tangent1) : row == kRowTangent2 ? v3(c.tangent2) : normal;
	//	the contact point (or friction centre) in the robot's frame
	const int body = side.isB ? c.bodyB : c.bodyA;
	float3 anchor;
	if (row < 4)
		anchor = side.isB ? v3(c.rB[row]) : v3(c.rA[row]);
	else
		anchor = side.isB ? v3(c.centerB) : v3(c.centerA);
	float3 point;
	if (r.robot >= 0)
	{
		//	(the link's current pose: with the response every sub-step it has moved
		//	since the step began)
		const float* l = r.links + 7 * side.link * r.stride;
		point = make_float3(l[0], l[r.stride], l[2 * r.stride]) + anchor;
	}
	else
	{
		point = v3(bodies[body].m_pos) + anchor - v3(r.origin);
	}
	//	The rows measure the velocity of B relative to A.
	const float sign = side.isB ? 1.f : -1.f;
	const bool used = row >= 4 || row < c.pointCount;
	//	(nothing reads the row of a point the manifold does not have: neither assemble
	//	nor the passes, see loadSide)
	if (!used)
		return;

	float stack[MaxDofs > 0 ? MaxDofs : 1];
	float* x = MaxDofs > 0 ? stack : W;
	for (int k = 0; k < type.numDofs; ++k)
		x[k] = 0.f;
	for (int k = 0; k < t.chainStride; ++k)
	{
		float j = 0.f;
		if (k < chainLength && used)
		{
			const int dof = chain[k];
			const float3 w = axisAngular(r, dof);
			j = row == kRowTwist ? dot(direction, w) : dot(direction, axisLinear(r, dof) + cross(w, point));
			j *= sign;
			x[dof] = j;
		}
		J[k] = j;
	}
	if (used && factorRowsOf(t, side.instance, r))
	{
		//	(Tables::factorRows: Z = D^-1/2 L^-T J^T in J's place, and no w - solveFactor's L^T pass, on the chain)
		const int* parent = t.pool + type.parent;
		const int* factorIndex = t.pool + type.factorIndex;
		for (int c2 = chainLength - 1; c2 >= 0; --c2)
		{
			const int i = chain[c2];
			const float xi = x[i];
			int o = factorIndex[i] + 1;
			for (int j = parent[i]; j >= 0; j = parent[j], ++o)
				x[j] -= r.factor[o * r.stride] * xi;
		}
		for (int k = 0; k < t.chainStride; ++k)
			J[k] = k < chainLength ? x[chain[k]] / sqrtf(r.factor[factorIndex[chain[k]] * r.stride]) : 0.f;
		return;
	}
	if (used && r.robot >= 0)
		responseToImpulse<MaxDepth>(t, r, side.link, row == kRowTwist, sign * direction, point, x);
	else if (used)
		solveFactor(t, type, r, chain, chainLength, x);
	if (MaxDofs > 0)
		for (int k = 0; k < type.numDofs; ++k)
			W[k] = x[k];
}

#ifdef B4_CPU
//	The CPU engine's prepareRow for all the rows of a side of a robot with built-in dynamics at once: J of each row
//	as prepareRow's, and the responses (responseToImpulse's inward and outward passes) together, each body's u and
//	motion vector loaded once for all the rows - a row's arithmetic is responseToImpulse's. False where it does not
//	apply (prepareRow then).
constexpr int kCpuSideDepth = 24;
bool prepareSideCpu(int sideIndex, const Side* sides, const ContactConstraint* constraints, const Tables& t, float* rows,
					int* sideDofs)
{
	const Side side = sides[sideIndex];
	if (side.instance < 0)
		return true;
	const Instance r = t.instances[side.instance];
	if (r.robot < 0 || t.maxDepth > kCpuSideDepth)
		return false;
	const Type type = t.types[r.type];
	const ContactConstraint& c = constraints[side.constraint];
	int chainLength;
	const int* chain = chainOf(t, type, side.link, chainLength);
	for (int k = 0; k < t.chainStride; ++k)
		sideDofs[sideIndex * t.chainStride + k] = k < chainLength ? chain[k] : -1;
	const float* l = r.links + 7 * side.link * r.stride;
	const float3 linkPos = make_float3(l[0], l[r.stride], l[2 * r.stride]);
	const float sign = side.isB ? 1.f : -1.f;
	const float3 normal = v3(c.normal);
	int n = 0;
	bool twist[kRows];
	float3 direction[kRows], point[kRows];
	float* x[kRows];
	for (int row = 0; row < kRows; ++row)
	{
		if (!(row >= 4 || row < c.pointCount))
			continue;
		const float3 d = row == kRowTangent1 ? v3(c.tangent1) : row == kRowTangent2 ? v3(c.tangent2) : normal;
		const float3 anchor =
			row < 4 ? (side.isB ? v3(c.rB[row]) : v3(c.rA[row])) : (side.isB ? v3(c.centerB) : v3(c.centerA));
		const float3 p = linkPos + anchor;
		float* J = rows + (size_t)sideIndex * t.rowStride + row * t.chainStride;
		float* W = rows + (size_t)sideIndex * t.rowStride + kRows * t.chainStride + row * t.maxDofs;
		for (int k = 0; k < type.numDofs; ++k)
			W[k] = 0.f;
		for (int k = 0; k < t.chainStride; ++k)
		{
			float j = 0.f;
			if (k < chainLength)
			{
				const int dof = chain[k];
				const float3 w = axisAngular(r, dof);
				j = row == kRowTwist ? dot(d, w) : dot(d, axisLinear(r, dof) + cross(w, p));
				j *= sign;
				W[dof] = j;
			}
			J[k] = j;
		}
		twist[n] = row == kRowTwist;
		direction[n] = sign * d;
		point[n] = p;
		x[n] = W;
		++n;
	}
	const robot::Robot& rb = t.robot.robots[r.robot];
	const robot::Model& m = t.robot.models[rb.model];
	const robot::Body* bodies = t.robot.bodies + m.firstBody;
	const float* response = rb.response;
	const float* base = response + 7 * m.numBodies;
	const float3 ref = make_float3(base[21], base[22], base[23]);
	const int baseDofs = m.floating ? 6 : 0;
	spatial::Vec Z[kRows];
	for (int k = 0; k < n; ++k)
	{
		const spatial::Vec F = twist[k] ? spatial::Vec{direction[k], make_float3(0.f, 0.f, 0.f)}
										: spatial::Vec{cross(point[k] - ref, direction[k]), direction[k]};
		Z[k] = spatial::scale(-1.f, F);
	}
	for (int i = t.robot.links[m.firstLink + side.link].body; i > 0; i = bodies[i].parent)
	{
		const int dof = baseDofs + i - 1;
		const float* u = response + 7 * i;
		const spatial::Vec axis = axisAbout(r, dof, ref);
		const spatial::Vec U = spatial::load(u);
		for (int k = 0; k < n; ++k)
		{
			const float y = -spatial::dot(axis, Z[k]);
			x[k][dof] = y;
			Z[k] = spatial::add(Z[k], spatial::scale(y * u[6], U));
		}
	}
	spatial::Vec path[kCpuSideDepth + 1][kRows];
	for (int k = 0; k < n; ++k)
	{
		path[0][k] = spatial::zero();
		if (m.floating)
		{
			path[0][k] = spatial::scale(-1.f, spatial::choleskySolve(base, Z[k]));
			spatial::store(x[k], path[0][k]);
		}
	}
	for (int i = 1; i < m.numBodies; ++i)
	{
		const int depth = bodies[i].depth;
		const int dof = baseDofs + i - 1;
		const float* u = response + 7 * i;
		const spatial::Vec U = spatial::load(u);
		const spatial::Vec axis = axisAbout(r, dof, ref);
		for (int k = 0; k < n; ++k)
		{
			const spatial::Vec a = path[depth - 1][k];
			const float qdd = (x[k][dof] - spatial::dot(a, U)) * u[6];
			x[k][dof] = qdd;
			path[depth][k] = spatial::add(a, spatial::scale(qdd, axis));
		}
	}
	return true;
}
#endif

//	prepareRow's rows of a side of a robot of an external engine (its factorization M = L^T D L), by a warp: the
//	instance's factor loaded once into shared memory for all the side's rows (strided by the copies in global memory,
//	each float its own load - once per row, a thread per row, before), J a lane per (row, chain entry), each row's
//	solve (solveFactor's) from shared memory with its x there (not on the thread's stack, in local memory). The same
//	arithmetic per row. shared: kRows x 8 floats of setup, type.factorSize of factor, kRows x numDofs of x.
__device__ void prepareExternalSideWarp(int sideIndex, int lane, const Side& side, const Instance& r, const Type& type,
										const ContactConstraint* constraints, const b4_cuRigidBodyData* bodies,
										const Tables& t, float* rows, int* sideDofs, float* shared)
{
	const int n = type.numDofs;
	const bool factorRows = factorRowsOf(t, side.instance, r);
	float(*setup)[8] = reinterpret_cast<float(*)[8]>(shared);
	float* factor = shared + kRows * 8;
	float* xs = factor + type.factorSize;
	const ContactConstraint& c = constraints[side.constraint];
	int chainLength;
	const int* chain = chainOf(t, type, side.link, chainLength);
	for (int k = lane; k < t.chainStride; k += 32)
		sideDofs[sideIndex * t.chainStride + k] = k < chainLength ? chain[k] : -1;
	if (factorRows)
	{
		//	(in factor coordinates the L^T pass reads only the chain's entries: from Tables::factorsT, not a copy of
		//	the whole factor for each side - some 8 sides a humanoid)
	}
	else if (t.factorsT)
	{
		//	(a robot's factor in one piece: transposeFactors)
		const float* f = t.factorsT + (size_t)side.instance * t.maxFactor;
		for (int k = lane; k < type.factorSize; k += 32)
			factor[k] = f[k];
	}
	else
		for (int k = lane; k < type.factorSize; k += 32)
			factor[k] = r.factor[k * r.stride];
	for (int k = lane; k < kRows * n; k += 32)
		xs[k] = 0.f;
	//	The rows measure the velocity of B relative to A.
	const float sign = side.isB ? 1.f : -1.f;
	if (lane < kRows)
	{
		const int row = lane;
		const float3 normal = v3(c.normal);
		const float3 direction = row == kRowTangent1 ? v3(c.tangent1) : row == kRowTangent2 ? v3(c.tangent2) : normal;
		float3 anchor;
		if (row < 4)
			anchor = side.isB ? v3(c.rB[row]) : v3(c.rA[row]);
		else
			anchor = side.isB ? v3(c.centerB) : v3(c.centerA);
		const int body = side.isB ? c.bodyB : c.bodyA;
		const float3 point = v3(bodies[body].m_pos) + anchor - v3(r.origin);
		setup[row][0] = direction.x;
		setup[row][1] = direction.y;
		setup[row][2] = direction.z;
		setup[row][3] = point.x;
		setup[row][4] = point.y;
		setup[row][5] = point.z;
		setup[row][6] = (row >= 4 || row < c.pointCount) ? 1.f : 0.f;
	}
	__syncwarp();
	float* J = rows + (size_t)sideIndex * t.rowStride;
	float* W = J + kRows * t.chainStride;
	for (int item = lane; item < kRows * t.chainStride; item += 32)
	{
		const int row = item / t.chainStride, k = item % t.chainStride;
		if (setup[row][6] == 0.f)
			continue;
		float j = 0.f;
		if (k < chainLength)
		{
			const float3 direction = make_float3(setup[row][0], setup[row][1], setup[row][2]);
			const float3 point = make_float3(setup[row][3], setup[row][4], setup[row][5]);
			const int dof = chain[k];
			const float3 w = axisAngular(t, side.instance, r, dof);
			j = row == kRowTwist ? dot(direction, w)
								 : dot(direction, axisLinear(t, side.instance, r, dof) + cross(w, point));
			j *= sign;
			xs[row * n + dof] = j;
		}
		if (!factorRows)
			J[row * t.chainStride + k] = j;
	}
	__syncwarp();
	if (factorRows)
	{
		//	(Tables::factorRows: Z in J's place, on the chain, and no w)
		factorRowsWarp(lane, t, type, t.factorsT + (size_t)side.instance * t.maxFactor, chain, chainLength, setup, xs);
		for (int item = lane; item < kRows * t.chainStride; item += 32)
		{
			const int row = item / t.chainStride, k = item % t.chainStride;
			if (setup[row][6] != 0.f)
				J[row * t.chainStride + k] = k < chainLength ? xs[row * n + chain[k]] : 0.f;
		}
		return;
	}
	solveFactorWarp(lane, t, type, factor, chain, chainLength, setup, xs);
	__syncwarp();
	for (int item = lane; item < kRows * n; item += 32)
	{
		const int row = item / n, k = item % n;
		if (setup[row][6] != 0.f)
			W[row * t.maxDofs + k] = xs[item];
	}
}

//	Tables::factorsT from the external robots' factors (a float of every copy after another, Instance::factor with
//	its stride): a tile of 32 robots x 32 floats per block, read along the robots (a group's copies are neighbours)
//	and written along the floats, through shared memory.
__global__ void transposeFactorsKernel(Tables t)
{
	__shared__ float tile[32][33];
	const int i0 = blockIdx.x * 32, k0 = blockIdx.y * 32;
	const int tx = threadIdx.x, ty = threadIdx.y;  // (32 x 8)
	{
		const int i = i0 + tx;
		const Instance* r = i < t.numInstances ? &t.instances[i] : nullptr;
		const int size = r && r->robot < 0 && r->factor ? t.types[r->type].factorSize : 0;
		for (int dk = ty; dk < 32; dk += 8)
		{
			const int k = k0 + dk;
			tile[dk][tx] = k < size ? r->factor[(size_t)k * r->stride] : 0.f;
		}
	}
	__syncthreads();
	for (int di = ty; di < 32; di += 8)
	{
		const int i = i0 + di, k = k0 + tx;
		if (i < t.numInstances && k < t.maxFactor)
			t.factorsT[(size_t)i * t.maxFactor + k] = tile[tx][di];
	}
}

//	Tables::axesT from the external robots' degree of freedom axes (Instance::axis, as their factors), the same way.
__global__ void transposeAxesKernel(Tables t)
{
	__shared__ float tile[32][33];
	const int i0 = blockIdx.x * 32, k0 = blockIdx.y * 32;
	const int tx = threadIdx.x, ty = threadIdx.y;  // (32 x 8)
	const int width = 6 * t.maxDofs;
	{
		const int i = i0 + tx;
		const Instance* r = i < t.numInstances ? &t.instances[i] : nullptr;
		const int size = r && r->robot < 0 && r->factor && r->axis ? 6 * t.types[r->type].numDofs : 0;
		for (int dk = ty; dk < 32; dk += 8)
		{
			const int k = k0 + dk;
			tile[dk][tx] = k < size ? r->axis[(size_t)k * r->stride] : 0.f;
		}
	}
	__syncthreads();
	for (int di = ty; di < 32; di += 8)
	{
		const int i = i0 + di, k = k0 + tx;
		if (i < t.numInstances && k < width)
			t.axesT[(size_t)i * width + k] = tile[tx][di];
	}
}

template <int MaxDofs, int MaxDepth>
__global__ void prepareRowsKernel(int sideCapacity, const long long* total, const Side* sides,
								  const ContactConstraint* constraints, const b4_cuRigidBodyData* bodies, Tables t,
								  float* rows, int* sideDofs)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= sideCapacity * kRows)
		return;
	//	neighbouring threads do the rows of one side (a link of one robot), so that they
	//	share the loads of its robot's arrays: neighbouring sides are often of other
	//	robots (11% less time than a row of neighbouring sides per warp, 16,384 humanoids)
	const int sideIndex = i / kRows;
	const int row = i % kRows;
	if (sideIndex >= min((int)(*total >> 32), sideCapacity))
		return;
	prepareRow<MaxDofs, MaxDepth>(sideIndex, row, sides, constraints, bodies, t, rows, sideDofs);
}

//	prepareRowsKernel's rows and responses with a warp per side, for robots with built-in dynamics of up to
//	kWarpRowBodies bodies: responseToImpulse for the side's rows together, its outward pass a level of the tree at
//	a time with a lane per (body, row) - the bodies' accelerations in shared memory instead of each row's arrays on
//	its stack (local memory, which made the kernel wait on L2), and a body's data loaded once for all its rows. The
//	same arithmetic per row. A side of a robot of an external engine takes prepareRow (MaxDofs, MaxDepth).
const int kRowWarps = 4;
const int kWarpRowBodies = 32;

//	One side's rows by a warp (prepareRowsWarpKernel): warpShared is the warp's buffer (warpFloats), in shared
//	memory or, for robots too large for it (deeper than kMaxChain), in Tables::rowScratch.
template <int MaxDofs, int MaxDepth>
__device__ void prepareSideWarp(int sideIndex, int lane, float* warpShared, int warpFloats, int externalWarp,
								const Side* sides, const ContactConstraint* constraints,
								const b4_cuRigidBodyData* bodies, const Tables& t, float* rows, int* sideDofs)
{
	const Side side = sides[sideIndex];
	if (side.instance < 0)
		return;
	const Instance r = t.instances[side.instance];
	const Type type = t.types[r.type];
	if (r.robot < 0)
	{
		//	(B4_PREPARE_ROWS_EXTERNAL_WARP=0, or a factor too large for the warp's shared memory: a lane per row)
		if (externalWarp && kRows * 8 + type.factorSize + kRows * type.numDofs <= warpFloats)
			prepareExternalSideWarp(sideIndex, lane, side, r, type, constraints, bodies, t, rows, sideDofs, warpShared);
		else if (lane < kRows)
			prepareRow<MaxDofs, MaxDepth>(sideIndex, lane, sides, constraints, bodies, t, rows, sideDofs);
		return;
	}
	const ContactConstraint& c = constraints[side.constraint];
	int chainLength;
	const int* chain = chainOf(t, type, side.link, chainLength);
	for (int k = lane; k < t.chainStride; k += 32)
		sideDofs[sideIndex * t.chainStride + k] = k < chainLength ? chain[k] : -1;
	float* J = rows + (size_t)sideIndex * t.rowStride;
	float* W = J + kRows * t.chainStride;
	//	The rows measure the velocity of B relative to A.
	const float sign = side.isB ? 1.f : -1.f;
	const int stride = r.stride;
	const float* link = r.links + 7 * side.link * stride;
	const int B = t.robot.maxBodies;
	float(*setup)[8] = reinterpret_cast<float(*)[8]>(warpShared + kRows * 7 * B);
	//	(a[row][body][k] and y[row][body])
	const auto aOf = [warpShared, B](int row, int body) { return warpShared + (row * B + body) * 6; };
	const auto yOf = [warpShared, B](int row, int body) -> float& { return warpShared[kRows * 6 * B + row * B + body]; };
	if (lane < kRows)
	{
		const int row = lane;
		const float3 normal = v3(c.normal);
		const float3 direction = row == kRowTangent1 ? v3(c.tangent1) : row == kRowTangent2 ? v3(c.tangent2) : normal;
		float3 anchor;
		if (row < 4)
			anchor = side.isB ? v3(c.rB[row]) : v3(c.rA[row]);
		else
			anchor = side.isB ? v3(c.centerB) : v3(c.centerA);
		const float3 point = make_float3(link[0], link[stride], link[2 * stride]) + anchor;
		setup[row][0] = direction.x;
		setup[row][1] = direction.y;
		setup[row][2] = direction.z;
		setup[row][3] = point.x;
		setup[row][4] = point.y;
		setup[row][5] = point.z;
		setup[row][6] = (row >= 4 || row < c.pointCount) ? 1.f : 0.f;
	}
	__syncwarp();
	//	J of each used row (a lane per row and chain entry)
	const int jItems = kRows * t.chainStride;
	for (int item = lane; item < jItems; item += 32)
	{
		const int row = item / t.chainStride, k = item % t.chainStride;
		if (setup[row][6] == 0.f)
			continue;
		float j = 0.f;
		if (k < chainLength)
		{
			const float3 direction = make_float3(setup[row][0], setup[row][1], setup[row][2]);
			const float3 point = make_float3(setup[row][3], setup[row][4], setup[row][5]);
			const int dof = chain[k];
			const float3 w = axisAngular(r, dof);
			j = row == kRowTwist ? dot(direction, w) : dot(direction, axisLinear(r, dof) + cross(w, point));
			j *= sign;
		}
		J[row * t.chainStride + k] = j;
	}

	//	responseToImpulse, all rows: the inward pass along the link's chain and the base, a lane per row
	const robot::Robot rb = t.robot.robots[r.robot];
	const robot::Model m = t.robot.models[rb.model];
	const robot::Body* modelBodies = t.robot.bodies + m.firstBody;
	const float* response = rb.response;
	const float* base = response + 7 * m.numBodies;  // the base's inertia factor, reference point
	const float3 ref = make_float3(base[21], base[22], base[23]);
	const int baseDofs = m.floating ? 6 : 0;
	for (int item = lane; item < kRows * B; item += 32)
		yOf(item / B, item % B) = 0.f;
	__syncwarp();
	if (lane < kRows && setup[lane][6] != 0.f)
	{
		const int row = lane;
		const float3 direction = sign * make_float3(setup[row][0], setup[row][1], setup[row][2]);
		const float3 point = make_float3(setup[row][3], setup[row][4], setup[row][5]);
		//	the impulse as a spatial force about the reference point
		const spatial::Vec F = row == kRowTwist ? spatial::Vec{direction, make_float3(0.f, 0.f, 0.f)}
												: spatial::Vec{cross(point - ref, direction), direction};
		spatial::Vec Z = spatial::scale(-1.f, F);
		for (int i = t.robot.links[m.firstLink + side.link].body; i > 0; i = modelBodies[i].parent)
		{
			const int dof = baseDofs + i - 1;
			const float* u = response + 7 * i;
			const float yi = -spatial::dot(axisAbout(r, dof, ref), Z);
			yOf(row, i) = yi;
			Z = spatial::add(Z, spatial::scale(yi * u[6], spatial::load(u)));
		}
		spatial::Vec a0 = spatial::zero();
		if (m.floating)
		{
			a0 = spatial::scale(-1.f, spatial::choleskySolve(base, Z));
			spatial::store(W + row * t.maxDofs, a0);
		}
		spatial::store(aOf(row, 0), a0);
	}
	__syncwarp();
	//	the outward pass, a level at a time: a lane per (body, row) of the level
	for (int level = 1; level <= m.maxDepth; ++level)
	{
		const int first = t.robot.pool[m.levelStart + level];
		const int items = (t.robot.pool[m.levelStart + level + 1] - first) * kRows;
		for (int item = lane; item < items; item += 32)
		{
			const int row = item % kRows;
			if (setup[row][6] == 0.f)
				continue;
			const int i = t.robot.pool[m.levelBodies + first + item / kRows];
			const int dof = baseDofs + i - 1;
			const float* u = response + 7 * i;
			const spatial::Vec parentA = spatial::load(aOf(row, modelBodies[i].parent));
			const float qdd = (yOf(row, i) - spatial::dot(parentA, spatial::load(u))) * u[6];
			W[row * t.maxDofs + dof] = qdd;
			spatial::store(aOf(row, i), spatial::add(parentA, spatial::scale(qdd, axisAbout(r, dof, ref))));
		}
		__syncwarp();
	}
}


template <int MaxDofs, int MaxDepth>
__global__ __launch_bounds__(kRowWarps * 32) void prepareRowsWarpKernel(int warpFloats, int externalWarp, int sideCapacity,
																		const long long* total,
																		const Side* sides,
																		const ContactConstraint* constraints,
																		const b4_cuRigidBodyData* bodies, Tables t,
																		float* rows, int* sideDofs, float* scratch)
{
	//	Per warp (warpFloats), for B = the robots' most bodies: per row each body's acceleration (B x 6, the path),
	//	per row the inward pass's y on the chain (B), and per row its direction, point and whether it is used (8).
	//	Sized by the robots, not kWarpRowBodies: more blocks fit on an SM (5 instead of 3 of a humanoid's). For a
	//	robot of an external engine, prepareExternalSideWarp's (its factor, and x of each row).
	//	scratch (robots deeper than kMaxChain, Tables::rowScratch): each warp's buffer in global memory, a grid of at
	//	most Tables::rowScratchWarps warps taking the sides a warp-stride at a time; null: shared memory, a side a warp.
	B4_DYNAMIC_SHARED(float, rowShared);
	const int warp = threadIdx.x >> 5;
	const int lane = threadIdx.x & 31;
	const int count = min((int)(*total >> 32), sideCapacity);
	if (scratch)
	{
		const int globalWarp = blockIdx.x * kRowWarps + warp;
		float* warpScratch = scratch + (size_t)globalWarp * warpFloats;
		for (int sideIndex = globalWarp; sideIndex < count; sideIndex += gridDim.x * kRowWarps)
		{
			prepareSideWarp<MaxDofs, MaxDepth>(sideIndex, lane, warpScratch, warpFloats, externalWarp, sides,
											   constraints, bodies, t, rows, sideDofs);
			__syncwarp();
		}
		return;
	}
	const int sideIndex = blockIdx.x * kRowWarps + warp;
	if (sideIndex >= count)
		return;
	prepareSideWarp<MaxDofs, MaxDepth>(sideIndex, lane, rowShared + (size_t)warp * warpFloats, warpFloats, externalWarp,
									   sides, constraints, bodies, t, rows, sideDofs);
}

//	The pick's point on its link now, in the robot's frame.
__device__ __forceinline__ float3 pickPoint(const Tables& t, const Instance& r)
{
	const float* l = r.links + 7 * t.pick.link * r.stride;
	const Quat q = Quat{make_float3(l[3 * r.stride], l[4 * r.stride], l[5 * r.stride]), l[6 * r.stride]};
	return make_float3(l[0], l[r.stride], l[2 * r.stride]) + rotate(q, v3(t.pick.local));
}

//	Thread a: the pick's row along axis a (as a contact's, for the velocity of the
//	link's point), and its 1 / (J w).
template <int MaxDepth>
__global__ void pickRowsKernel(Tables t)
{
	const int a = threadIdx.x;
	if (a >= 3 || t.pick.instance < 0)
		return;
	const Instance r = t.instances[t.pick.instance];
	const Type type = t.types[r.type];
	int chainLength;
	const int* chain = chainOf(t, type, t.pick.link, chainLength);
	float* J = t.pick.rows + a * (t.chainStride + t.maxDofs);
	float* W = J + t.chainStride;
	const float3 point = pickPoint(t, r);
	const float3 direction = make_float3(a == 0 ? 1.f : 0.f, a == 1 ? 1.f : 0.f, a == 2 ? 1.f : 0.f);
	float* x = W;  // (in place, as prepareRowsKernel's)
	for (int k = 0; k < type.numDofs; ++k)
		x[k] = 0.f;
	for (int k = 0; k < t.chainStride; ++k)
	{
		float j = 0.f;
		if (k < chainLength)
		{
			const int dof = chain[k];
			j = dot(direction, axisLinear(r, dof) + cross(axisAngular(r, dof), point));
			x[dof] = j;
		}
		J[k] = j;
	}
	const int rowsEnd = 3 * (t.chainStride + t.maxDofs) + 3;
	if (r.robot >= 0)
		responseToImpulse<MaxDepth>(t, r, t.pick.link, false, direction, point, x,
									MaxDepth > 0 ? nullptr
												 : reinterpret_cast<spatial::Vec*>(
													   t.pick.rows + rowsEnd + a * responsePathFloats(t.maxDepth)));
	else
		solveFactor(t, type, r, chain, chainLength, x);
	float k = 0.f;
	for (int c = 0; c < chainLength; ++c)
		k += J[c] * x[chain[c]];
	t.pick.rows[3 * (t.chainStride + t.maxDofs) + a] = k > 0.f ? 1.f / k : 0.f;
}

//	A thread per robot: the rows of its model's coupling constraints (b4_RobotDynamicsCUDA.h), J = e_f - m e_p for
//	the follower f and its partner p - the response w = M^-1 J^T and 1 / (J w) - into the robot's coupling array.
template <int MaxDepth>
__global__ void couplingRowsKernel(Tables t)
{
	const int index = blockIdx.x * blockDim.x + threadIdx.x;
	if (index >= t.robot.numRobots)
		return;
	const robot::Robot rb = t.robot.robots[index];
	const robot::Model m = t.robot.models[rb.model];
	if (m.numCouplings <= 0)
		return;
	const Instance r = t.instances[rb.instance];
	const robot::Body* bodies = t.robot.bodies + m.firstBody;
	const int n = m.numDofs, baseDofs = m.floating ? 6 : 0;
	for (int c = 0; c < m.numCouplings; ++c)
	{
		const int f = t.robot.pool[m.couplings + c];
		const int partner = bodies[f].coupled;
		const float multiplier = bodies[f].coupling.x;
		float* row = rb.coupling + (size_t)c * robot::couplingFloats(n);
		for (int k = 0; k < n; ++k)
			row[k] = 0.f;
		responseToJointImpulse<MaxDepth>(t, r, f, 1.f, partner, -multiplier, row,
										 MaxDepth > 0 ? nullptr : responsePath(t, index, 0));
		const float k = row[baseDofs + f - 1] - multiplier * row[baseDofs + partner - 1];
		row[n] = k > 0.f ? 1.f / k : 0.f;
	}
}

// --- loop closures (robot::Loop) ----------------------------------------------------

//	A link's pose now, in the robot's frame.
__device__ __forceinline__ void linkPose(const Instance& r, int link, float3& position, Quat& rotation)
{
	const float* l = r.links + 7 * link * r.stride;
	position = make_float3(l[0], l[r.stride], l[2 * r.stride]);
	rotation = Quat{make_float3(l[3 * r.stride], l[4 * r.stride], l[5 * r.stride]), l[6 * r.stride]};
}

//	A loop closure at the links' poses now, in the robot's frame: its anchors on links A and B, a hinge's axes on
//	both, and the two directions perpendicular to A's axis that a hinge's angular rows act along (Bullet's
//	btPlaneSpace1).
struct LoopFrame
{
	float3 pointA, pointB, axisA, axisB, u1, u2;
};

__device__ __forceinline__ LoopFrame loopFrame(const Instance& r, const robot::Loop& loop)
{
	float3 pa, pb;
	Quat qa, qb;
	linkPose(r, loop.linkA, pa, qa);
	linkPose(r, loop.linkB, pb, qb);
	LoopFrame f;
	f.pointA = pa + rotate(qa, v3(loop.anchorA));
	f.pointB = pb + rotate(qb, v3(loop.anchorB));
	f.axisA = rotate(qa, v3(loop.axisA));
	f.axisB = rotate(qb, v3(loop.axisB));
	const float3 a = f.axisA;
	if (fabsf(a.z) > 0.70710678f)
	{
		const float k = rsqrtf(a.y * a.y + a.z * a.z);
		f.u1 = make_float3(0.f, -a.z * k, a.y * k);
	}
	else
	{
		const float k = rsqrtf(a.x * a.x + a.y * a.y);
		f.u1 = make_float3(-a.y * k, a.x * k, 0.f);
	}
	f.u2 = cross(a, f.u1);
	return f;
}

//	Row k of a loop: k < 3 holds the anchors together along u1, u2 and A's axis (the hinge's frame, so that a planar
//	linkage's row across its plane - along the axis, which its joints cannot move - is left out exactly, see
//	kLoopRowMinNorm2); a hinge's rows 3 and 4 keep the axes aligned, angular about u1 and u2. Its direction, whether
//	it is angular, and its position error C, with dC/dt = J qd for J = J_A - J_B (link A's motion against link B's):
//	the anchors' offset along the direction, and for the angular rows (axisB x axisA) . u, minus B's rotation from A
//	about u.
__device__ __forceinline__ void loopRow(const LoopFrame& f, int k, float3& direction, bool& twist, float& error)
{
	if (k < 3)
	{
		direction = k == 0 ? f.u1 : k == 1 ? f.u2 : f.axisA;
		twist = false;
		error = dot(f.pointA - f.pointB, direction);
	}
	else
	{
		direction = k == 3 ? f.u1 : f.u2;
		twist = true;
		error = dot(cross(f.axisB, f.axisA), direction);
	}
}

//	The response w = M^-1 J^T of a robot with built-in dynamics to a pair of opposite unit impulses, as a joint
//	between two of its links applies: along direction at pointA on link A and against it at pointB on link B (with
//	twist angular ones about direction) - responseToImpulse's inward pass up each link's chain, adding up where
//	they meet (as responseToJointImpulse's), then the accelerations out. x (one per degree of freedom, zero) gets w.
template <int MaxDepth = kMaxChain>
__device__ void responseToLinkPair(const Tables& t, const Instance& r, int linkA, int linkB, bool twist,
								   float3 direction, float3 pointA, float3 pointB, float* x,
								   spatial::Vec* scratch = nullptr)
{
	const robot::Robot rb = t.robot.robots[r.robot];
	const robot::Model m = t.robot.models[rb.model];
	const robot::Body* bodies = t.robot.bodies + m.firstBody;
	const float* response = rb.response;
	const float* base = response + 7 * m.numBodies;
	const float3 ref = make_float3(base[21], base[22], base[23]);
	const int baseDofs = m.floating ? 6 : 0;
	spatial::Vec Z0 = spatial::zero();
	for (int side = 0; side < 2; ++side)
	{
		const float3 d = (side ? -1.f : 1.f) * direction;
		const float3 point = side ? pointB : pointA;
		const spatial::Vec F = twist ? spatial::Vec{d, make_float3(0.f, 0.f, 0.f)}
									 : spatial::Vec{cross(point - ref, d), d};
		spatial::Vec Z = spatial::scale(-1.f, F);
		for (int i = t.robot.links[m.firstLink + (side ? linkB : linkA)].body; i > 0; i = bodies[i].parent)
		{
			const int dof = baseDofs + i - 1;
			const float* u = response + 7 * i;
			const float y = -spatial::dot(axisAbout(r, dof, ref), Z);
			x[dof] += y;
			Z = spatial::add(Z, spatial::scale(y * u[6], spatial::load(u)));
		}
		Z0 = spatial::add(Z0, Z);
	}
	outwardResponse<MaxDepth>(t, r, Z0, x, scratch);
}

//	A row whose J is this small (its squared norm) is left out: a planar linkage's rows across its plane (the
//	out-of-plane anchor offset and both angular rows of a hinge whose axis is the plane's normal), which the tree's
//	joints cannot move, and which would only amplify rounding.
constexpr float kLoopRowMinNorm2 = 1e-8f;
//	The loops' block: A's diagonal is scaled by 1 + kLoopRegularization before it is factored (rows that are
//	dependent within float precision stay solvable), and a pivot below kLoopPivot times its diagonal leaves its row
//	out (a row the ones before it already hold).
constexpr float kLoopRegularization = 1e-5f;
constexpr float kLoopPivot = 1e-4f;
//	The loops' position error taken out per push pass (Baumgarte): the fraction of the error in a sub-step.
constexpr float kLoopErp = 0.2f;

//	Robots (a warp each) per block of the loop kernels.
constexpr int kLoopWarps = 4;

//	The row of a robot's loop rows: its loop c and its row k in that loop.
__device__ __forceinline__ void loopOfRow(const Tables& t, const robot::Model& m, int i, int& c, int& k)
{
	c = 0;
	k = i;
	while (c < m.numLoops && k >= t.robot.loops[m.firstLoop + c].numRows)
		k -= t.robot.loops[m.firstLoop + c++].numRows;
}

//	A warp per robot: the rows of its model's loop closures (robot::Loop) at the links' poses now - J = J_A - J_B
//	over the two links' chains, the response w = M^-1 J^T and 1 / (J w), a lane per row - into the robot's loop array
//	(J, w, then 1 / (J w); the accumulated impulses stay, the warm start), then the block A = J M^-1 J^T, its entries
//	spread over the lanes, factored column by column (lane 0 the pivot, the lanes the column below it). Each entry
//	is summed in the same order as by one thread, so the factor is the same.
template <int MaxDepth>
__global__ void loopRowsKernel(Tables t)
{
	const int lane = threadIdx.x & 31;
	const int index = blockIdx.x * kLoopWarps + (threadIdx.x >> 5);
	if (index >= t.robot.numRobots)
		return;
	const robot::Robot rb = t.robot.robots[index];
	const robot::Model m = t.robot.models[rb.model];
	if (m.numLoops <= 0)
		return;
	const Instance r = t.instances[rb.instance];
	const Type type = t.types[r.type];
	const int n = m.numDofs, stride = robot::loopRowFloats(n), R = m.numLoopRows;
	float* rows = rb.loop;
	for (int i = lane; i < R; i += 32)
	{
		int c, k;
		loopOfRow(t, m, i, c, k);
		const robot::Loop loop = t.robot.loops[m.firstLoop + c];
		const LoopFrame f = loopFrame(r, loop);
		int lengthA, lengthB;
		const int* chainA = chainOf(t, type, loop.linkA, lengthA);
		const int* chainB = chainOf(t, type, loop.linkB, lengthB);
		float* row = rows + (size_t)i * stride;
		float3 direction;
		bool twist;
		float error;
		loopRow(f, k, direction, twist, error);
		float* J = row;
		float* W = row + n;
		for (int d = 0; d < n; ++d)
		{
			J[d] = 0.f;
			W[d] = 0.f;
		}
		for (int s = 0; s < 2; ++s)
		{
			const int* chain = s ? chainB : chainA;
			const int length = s ? lengthB : lengthA;
			const float3 point = s ? f.pointB : f.pointA;
			const float sign = s ? -1.f : 1.f;
			for (int e = 0; e < length; ++e)
			{
				const int dof = chain[e];
				const float3 w = axisAngular(r, dof);
				J[dof] += sign * (twist ? dot(direction, w) : dot(direction, axisLinear(r, dof) + cross(w, point)));
			}
		}
		float norm2 = 0.f;
		for (int d = 0; d < n; ++d)
			norm2 += J[d] * J[d];
		if (!(norm2 > kLoopRowMinNorm2))
		{
			row[2 * n] = 0.f;  // (left out: solveLoops skips it)
			row[2 * n + 1] = 0.f;
			continue;
		}
		responseToLinkPair<MaxDepth>(t, r, loop.linkA, loop.linkB, twist, direction, f.pointA, f.pointB, W,
									 MaxDepth > 0 ? nullptr : responsePath(t, index, 1 + i));
		float k2 = 0.f;
		for (int d = 0; d < n; ++d)
			k2 += J[d] * W[d];
		row[2 * n] = k2 > 0.f ? 1.f / k2 : 0.f;
	}
	__syncwarp();
	//	The loops' block (robot::loopBlockFloats): A = J M^-1 J^T of the rows in use (the left-out ones an identity
	//	row and column), factored A = L L^T in place (lower), so that solveLoops gives all the loops' impulses at
	//	once. A row whose pivot vanishes (dependent on the rows before it) is left out too.
	float* L = rows + (size_t)R * stride;
	float* active = L + (size_t)R * R + R;
	for (int i = lane; i < R; i += 32)
		active[i] = rows[(size_t)i * stride + 2 * n] > 0.f ? 1.f : 0.f;
	__syncwarp();
	const int entries = R * (R + 1) / 2;
	for (int e = lane; e < entries; e += 32)
	{
		//	(entry e of the lower triangle, row by row: e = i (i + 1) / 2 + j)
		int i = (int)((sqrtf(8.f * (float)e + 1.f) - 1.f) * 0.5f);
		while ((i + 1) * (i + 2) / 2 <= e)
			++i;
		while (i * (i + 1) / 2 > e)
			--i;
		const int j = e - i * (i + 1) / 2;
		const float* Ji = rows + (size_t)i * stride;
		float a = i == j ? 1.f : 0.f;
		if (active[i] != 0.f && active[j] != 0.f)
		{
			const float* Wj = rows + (size_t)j * stride + n;
			a = 0.f;
			for (int k = 0; k < n; ++k)
				a += Ji[k] * Wj[k];
		}
		L[(size_t)i * R + j] = a;
	}
	__syncwarp();
	for (int j = 0; j < R; ++j)
	{
		int keep = 0;
		float d = 1.f;
		if (lane == 0)
		{
			const float diag = L[(size_t)j * R + j];
			float s = diag * (1.f + kLoopRegularization);
			for (int k = 0; k < j; ++k)
				s -= L[(size_t)j * R + k] * L[(size_t)j * R + k];
			keep = (s > kLoopPivot * diag) && active[j] != 0.f;
			if (keep)
				d = sqrtf(s);
			else
				active[j] = 0.f;  // (left out: an identity row and column, which gives it no impulse)
			L[(size_t)j * R + j] = d;
		}
		keep = __shfl_sync(0xffffffffu, keep, 0);
		d = __shfl_sync(0xffffffffu, d, 0);
		if (!keep)
		{
			for (int k = lane; k < j; k += 32)
				L[(size_t)j * R + k] = 0.f;
			for (int i = j + 1 + lane; i < R; i += 32)
				L[(size_t)i * R + j] = 0.f;
		}
		else
			for (int i = j + 1 + lane; i < R; i += 32)
			{
				float v = L[(size_t)i * R + j];
				for (int k = 0; k < j; ++k)
					v -= L[(size_t)i * R + k] * L[(size_t)j * R + k];
				L[(size_t)i * R + j] = v / d;
			}
		__syncwarp();
	}
}

//	A warp per robot with loop closures: its positions projected back onto the loops after a sub-step's
//	integration (post-stabilization; the velocities stay): with the loops' errors C at the links' poses now (a lane
//	per row), one Gauss-Newton step dq = M^-1 J^T y, A y = -C (lane 0's triangular solves), with the rows and the
//	factored block of the step's start (loopRowsKernel), dq a lane per degree of freedom - the change of the
//	positions of least kinetic metric that closes the loops to first order. Large speeds of light links turn the
//	joints far in a sub-step, farther than a velocity constraint linearized at its start keeps the loops closed; this
//	takes that drift out each sub-step, without adding momentum.
__global__ void loopPositionsKernel(Tables t)
{
	const int lane = threadIdx.x & 31;
	const int index = blockIdx.x * kLoopWarps + (threadIdx.x >> 5);
	if (index >= t.robot.numRobots)
		return;
	const robot::Robot rb = t.robot.robots[index];
	const robot::Model m = t.robot.models[rb.model];
	if (m.numLoops <= 0)
		return;
	const Instance r = t.instances[rb.instance];
	const int n = m.numDofs, stride = robot::loopRowFloats(n), R = m.numLoopRows;
	const float* rows = rb.loop;
	const float* L = rows + (size_t)R * stride;
	float* y = rb.loop + (size_t)R * stride + (size_t)R * R;  // (the block's scratch vector)
	const float* active = y + R;
	for (int i = lane; i < R; i += 32)
	{
		int c, k;
		loopOfRow(t, m, i, c, k);
		const LoopFrame f = loopFrame(r, t.robot.loops[m.firstLoop + c]);
		float3 direction;
		bool twist;
		float error;
		loopRow(f, k, direction, twist, error);
		y[i] = active[i] != 0.f ? -error : 0.f;
	}
	__syncwarp();
	if (lane == 0)
	{
		for (int a = 0; a < R; ++a)
		{
			float s = y[a];
			for (int k = 0; k < a; ++k)
				s -= L[(size_t)a * R + k] * y[k];
			y[a] = s / L[(size_t)a * R + a];
		}
		for (int a = R - 1; a >= 0; --a)
		{
			float s = y[a];
			for (int k = a + 1; k < R; ++k)
				s -= L[(size_t)k * R + a] * y[k];
			y[a] = s / L[(size_t)a * R + a];
		}
	}
	__syncwarp();
	//	dq = W y on the degrees of freedom; the base's (angular, origin) as a rotation and a translation
	const robot::Body* bodies = t.robot.bodies + m.firstBody;
	const int baseDofs = m.floating ? 6 : 0;
	float baseDq = 0.f;  // (lane k < 6: the base's degree of freedom k)
	for (int k = lane; k < n; k += 32)
	{
		float s = 0.f;
		for (int a = 0; a < R; ++a)
			if (active[a] != 0.f)
				s += rows[(size_t)a * stride + n + k] * y[a];
		if (k < baseDofs)
			baseDq = s;
		else
		{
			const int b = k - baseDofs + 1;
			if (bodies[b].joint == robot::kJointRevolute || bodies[b].joint == robot::kJointPrismatic)
				rb.q[bodies[b].positionIndex] += s;
		}
	}
	float dq[6];
	for (int k = 0; k < 6; ++k)
		dq[k] = __shfl_sync(0xffffffffu, baseDq, k);
	if (m.floating && lane == 0)
	{
		for (int k = 0; k < 3; ++k)
			rb.q[k] += dq[3 + k];
		//	(q = normalize(q + 1/2 (w, 0) q), w the rotation)
		const float x = rb.q[3], yq = rb.q[4], z = rb.q[5], w = rb.q[6];
		const float wx = 0.5f * dq[0], wy = 0.5f * dq[1], wz = 0.5f * dq[2];
		float nx = x + (wx * w + wy * z - wz * yq), ny = yq + (wy * w + wz * x - wx * z),
			  nz = z + (wz * w + wx * yq - wy * x), nw = w - (wx * x + wy * yq + wz * z);
		const float inv = rsqrtf(nx * nx + ny * ny + nz * nz + nw * nw);
		rb.q[3] = nx * inv;
		rb.q[4] = ny * inv;
		rb.q[5] = nz * inv;
		rb.q[6] = nw * inv;
	}
}

//	J w of a row of side j and a row of side w (the same side, or the other side
//	of a manifold between two links of one robot).
__device__ float rowProduct(const Tables& t, const float* rows, int sideJ, const int* chain, int chainLength,
							int rowJ, int sideW, int rowW)
{
	const float* J = rowsJ(t, rows, sideJ, rowJ);
	const float* W = rowsW(t, rows, sideW, rowW);
	float sum = 0.f;
	for (int k = 0; k < chainLength; ++k)
		sum += J[k] * W[chain[k]];
	return sum;
}

//	rowProduct, or for rows in factor coordinates (factor: Tables::factorRows) factorRowProduct, Z . Z.
__device__ float sideRowProduct(const Tables& t, const float* rows, const Side* sides, const Type& type, bool factor,
								int sideJ, const int* chain, int chainLength, int rowJ, int sideW, int rowW)
{
	if (!factor)
		return rowProduct(t, rows, sideJ, chain, chainLength, rowJ, sideW, rowW);
	int lengthW = chainLength;
	const int* chainW = sideW == sideJ ? chain : chainOf(t, type, sides[sideW].link, lengthW);
	return factorRowProduct(t, rows, sideJ, chain, chainLength, rowJ, sideW, chainW, lengthW, rowW);
}

__global__ void assembleKernel(int n, const long long* total, const Manifold* manifolds, const Side* sides,
							   ContactConstraint* constraints, const BodyMass* masses, Tables t, const float* rows)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n || i >= (int)(*total & 0xffffffffLL))
		return;
	const Manifold manifold = manifolds[i];
	if (manifold.constraint < 0)
		return;
	ContactConstraint& c = constraints[manifold.constraint];
	const float3 normal = v3(c.normal), t1 = v3(c.tangent1), t2 = v3(c.tangent2);
	float k[kRows] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
	float k45 = 0.f;
	const int bodies[2] = {c.bodyA, c.bodyB};
	for (int s = 0; s < 2; ++s)
	{
		if (manifold.side[s] >= 0)
		{
			const Side side = sides[manifold.side[s]];
			const Instance r = t.instances[side.instance];
			const Type type = t.types[r.type];
			int chainLength;
			const int* chain = chainOf(t, type, side.link, chainLength);
			//	Two links of one robot (self-collision): their rows act on the same
			//	joint velocities, so J M^-1 J^T has the cross terms J_s M^-1 J_o^T.
			const int other = manifold.side[1 - s];
			const bool same = other >= 0 && sides[other].instance == side.instance;
			const bool factor = factorRowsOf(t, side.instance, r);
			for (int row = 0; row < kRows; ++row)
			{
				if (row < 4 && row >= c.pointCount)
					continue;
				k[row] += sideRowProduct(t, rows, sides, type, factor, manifold.side[s], chain, chainLength, row,
										 manifold.side[s], row);
				if (same)
					k[row] += sideRowProduct(t, rows, sides, type, factor, manifold.side[s], chain, chainLength, row,
											 other, row);
			}
			k45 += sideRowProduct(t, rows, sides, type, factor, manifold.side[s], chain, chainLength, kRowTangent1,
								  manifold.side[s], kRowTangent2);
			if (same)
				k45 += sideRowProduct(t, rows, sides, type, factor, manifold.side[s], chain, chainLength, kRowTangent1,
									  other, kRowTangent2);
			continue;
		}
		const BodyMass& mass = masses[bodies[s]];
		const float m = mass.invI[0].w;
		if (m == 0.f)
			continue;
		const Mat3 inertia = loadMat(mass.invI);
		for (int row = 0; row < c.pointCount; ++row)
		{
			const float3 rn = cross(s ? v3(c.rB[row]) : v3(c.rA[row]), normal);
			k[row] += m + dot(rn, mul(inertia, rn));
		}
		const float3 center = s ? v3(c.centerB) : v3(c.centerA);
		const float3 rt1 = cross(center, t1), rt2 = cross(center, t2);
		k[kRowTangent1] += m + dot(rt1, mul(inertia, rt1));
		k[kRowTangent2] += m + dot(rt2, mul(inertia, rt2));
		k45 += dot(rt1, mul(inertia, rt2));
		k[kRowTwist] += dot(normal, mul(inertia, normal));
	}
	for (int row = 0; row < 4; ++row)
		c.rB[row].w = row < c.pointCount && k[row] > 0.f ? 1.f / k[row] : 0.f;
	const float det = k[kRowTangent1] * k[kRowTangent2] - k45 * k45;
	const float invDet = fabsf(det) > 1000.f * FLT_MIN ? 1.f / det : 0.f;
	c.tangentMass = b4_cuMakeFloat4(invDet * k[kRowTangent2], -invDet * k45, invDet * k[kRowTangent1], 0.f);
	c.tangent2.w = k[kRowTwist] > 0.f ? 1.f / k[kRowTwist] : 0.f;
}

//	assembleKernel with eight lanes per manifold (four manifolds a warp): lane product works out that row
//	product of each robot side s (product 0-6: a row with itself, 7: tangent 1 with tangent 2), and against
//	the other side (cross) for two links of one robot, each by rowProduct as that kernel's thread does, and the
//	group's lane 0 adds them up in that thread's order, so the sums are the same bit for bit. The products'
//	loads are then spread over the lanes instead of one thread's dependent loop over up to 32 of them. (A warp
//	per manifold left 24 of its lanes idle in the common manifold of a link and the ground: 16,384 humanoids,
//	145 -> 116 us.)
__global__ void assembleWarpKernel(int n, const long long* total, const Manifold* manifolds, const Side* sides,
								   ContactConstraint* constraints, const BodyMass* masses, Tables t, const float* rows)
{
	const int i = (int)(((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 3);
	const int lane = threadIdx.x & 7;
	const unsigned group = 0xffu << (threadIdx.x & 24);
	if (i >= n || i >= (int)(*total & 0xffffffffLL))
		return;  // (the whole group)
	const Manifold manifold = manifolds[i];
	if (manifold.constraint < 0)
		return;
	ContactConstraint& c = constraints[manifold.constraint];
	const int pointCount = c.pointCount;
	bool same[2] = {false, false};
#pragma unroll
	for (int s = 0; s < 2; ++s)
	{
		const int other = manifold.side[1 - s];
		same[s] = manifold.side[s] >= 0 && other >= 0 && sides[other].instance == sides[manifold.side[s]].instance;
	}
	float value[2] = {0.f, 0.f}, crossValue[2] = {0.f, 0.f};
#pragma unroll
	for (int s = 0; s < 2; ++s)
	{
		const int product = lane;
		const int sideIndex = manifold.side[s];
		const bool used = !(product < 4 && product >= pointCount);
		if (sideIndex >= 0 && used)
		{
			const Side side = sides[sideIndex];
			const Instance r = t.instances[side.instance];
			const Type type = t.types[r.type];
			int chainLength;
			const int* chain = chainOf(t, type, side.link, chainLength);
			const int rowJ = product == 7 ? kRowTangent1 : product;
			const int rowW = product == 7 ? kRowTangent2 : product;
			const bool factor = factorRowsOf(t, side.instance, r);
			value[s] = sideRowProduct(t, rows, sides, type, factor, sideIndex, chain, chainLength, rowJ, sideIndex, rowW);
			if (same[s])
				crossValue[s] = sideRowProduct(t, rows, sides, type, factor, sideIndex, chain, chainLength, rowJ,
											   manifold.side[1 - s], rowW);
		}
	}
	//	(products[s * 16 + cross * 8 + product], as with a lane each)
	float products[32];
#pragma unroll
	for (int j = 0; j < 8; ++j)
	{
#pragma unroll
		for (int s = 0; s < 2; ++s)
		{
			products[s * 16 + j] = __shfl_sync(group, value[s], j, 8);
			products[s * 16 + 8 + j] = __shfl_sync(group, crossValue[s], j, 8);
		}
	}
	if (lane != 0)
		return;
	const float3 normal = v3(c.normal), t1 = v3(c.tangent1), t2 = v3(c.tangent2);
	float k[kRows] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
	float k45 = 0.f;
	const int bodies[2] = {c.bodyA, c.bodyB};
#pragma unroll
	for (int s = 0; s < 2; ++s)
	{
		if (manifold.side[s] >= 0)
		{
#pragma unroll
			for (int row = 0; row < kRows; ++row)
			{
				if (row < 4 && row >= pointCount)
					continue;
				k[row] += products[s * 16 + row];
				if (same[s])
					k[row] += products[s * 16 + 8 + row];
			}
			k45 += products[s * 16 + 7];
			if (same[s])
				k45 += products[s * 16 + 15];
			continue;
		}
		const BodyMass& mass = masses[bodies[s]];
		const float m = mass.invI[0].w;
		if (m == 0.f)
			continue;
		const Mat3 inertia = loadMat(mass.invI);
		for (int row = 0; row < pointCount; ++row)
		{
			const float3 rn = cross(s ? v3(c.rB[row]) : v3(c.rA[row]), normal);
			k[row] += m + dot(rn, mul(inertia, rn));
		}
		const float3 center = s ? v3(c.centerB) : v3(c.centerA);
		const float3 rt1 = cross(center, t1), rt2 = cross(center, t2);
		k[kRowTangent1] += m + dot(rt1, mul(inertia, rt1));
		k[kRowTangent2] += m + dot(rt2, mul(inertia, rt2));
		k45 += dot(rt1, mul(inertia, rt2));
		k[kRowTwist] += dot(normal, mul(inertia, normal));
	}
	for (int row = 0; row < 4; ++row)
		c.rB[row].w = row < pointCount && k[row] > 0.f ? 1.f / k[row] : 0.f;
	const float det = k[kRowTangent1] * k[kRowTangent2] - k45 * k45;
	const float invDet = fabsf(det) > 1000.f * FLT_MIN ? 1.f / det : 0.f;
	c.tangentMass = b4_cuMakeFloat4(invDet * k[kRowTangent2], -invDet * k45, invDet * k[kRowTangent1], 0.f);
	c.tangent2.w = k[kRowTwist] > 0.f ? 1.f / k[kRowTwist] : 0.f;
}

__global__ void freezeProxiesKernel(Tables t, BodyMass* masses)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= t.numProxies)
		return;
	BodyMass& m = masses[t.proxies[i].body];
	for (int k = 0; k < 3; ++k)
		m.invI[k] = b4_cuMakeFloat4(0.f, 0.f, 0.f, 0.f);
}

//	The pose of a link in the world.
__device__ void linkPose(const Instance& r, int link, float3& local, float3& position, Quat& orientation)
{
	const float* l = r.links + 7 * link * r.stride;
	const int s = r.stride;
	local = make_float3(l[0], l[s], l[2 * s]);
	position = local + v3(r.origin);
	orientation = normalizeQuat(Quat{make_float3(l[3 * s], l[4 * s], l[5 * s]), l[6 * s]});
}

__global__ void updateProxiesKernel(Tables t, const b4_cuRigidBodyData* bodies, BodyState* states, int velocities)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= t.numProxies)
		return;
	const Proxy proxy = t.proxies[i];
	const Instance r = t.instances[proxy.instance];
	const Type type = t.types[r.type];
	float3 local, position;
	Quat orientation;
	linkPose(r, proxy.link, local, position, orientation);
	const b4_cuRigidBodyData& body = bodies[proxy.body];
	BodyState& s = states[proxy.body];
	s.dp = f4(position - v3(body.m_pos), 0.f);
	s.dq = f4(normalizeQuat(mulQuat(orientation, conjugate(quat(body.m_quat)))));
	if (!velocities)
		return;
	//	(only for the bodies' velocities after the step: the contact passes use qd)
	int chainLength;
	const int* chain = chainOf(t, type, proxy.link, chainLength);
	float3 v = make_float3(0.f, 0.f, 0.f), w = v;
	for (int k = 0; k < chainLength; ++k)
	{
		const int dof = chain[k];
		const float qd = r.qd[dof * r.stride];
		const float3 wd = axisAngular(t, proxy.instance, r, dof);
		w = w + qd * wd;
		v = v + qd * (axisLinear(t, proxy.instance, r, dof) + cross(wd, local));
	}
	s.v = f4(v, 0.f);
	s.w = f4(w, 0.f);
}

__global__ void syncProxiesKernel(Tables t, b4_cuRigidBodyData* bodies)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= t.numProxies)
		return;
	const Proxy proxy = t.proxies[i];
	const Instance r = t.instances[proxy.instance];
	float3 local, position;
	Quat orientation;
	linkPose(r, proxy.link, local, position, orientation);
	b4_cuRigidBodyData& body = bodies[proxy.body];
	body.m_pos = f4(position, body.m_pos.w);
	body.m_quat = f4(orientation);
	body.m_linVel = b4_cuMakeFloat4(0.f, 0.f, 0.f, 0.f);
	body.m_angVel = b4_cuMakeFloat4(0.f, 0.f, 0.f, 0.f);
}

__global__ void syncProxiesWithVelocitiesKernel(Tables t, b4_cuRigidBodyData* bodies)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= t.numProxies)
		return;
	const Proxy proxy = t.proxies[i];
	const Instance r = t.instances[proxy.instance];
	const Type type = t.types[r.type];
	float3 local, position;
	Quat orientation;
	linkPose(r, proxy.link, local, position, orientation);
	b4_cuRigidBodyData& body = bodies[proxy.body];
	body.m_pos = f4(position, body.m_pos.w);
	body.m_quat = f4(orientation);
	int chainLength;
	const int* chain = chainOf(t, type, proxy.link, chainLength);
	float3 v = make_float3(0.f, 0.f, 0.f), w = v;
	for (int k = 0; k < chainLength; ++k)
	{
		const int dof = chain[k];
		const float qd = r.qd[dof * r.stride];
		const float3 wd = axisAngular(t, proxy.instance, r, dof);
		w = w + qd * wd;
		v = v + qd * (axisLinear(t, proxy.instance, r, dof) + cross(wd, local));
	}
	body.m_linVel = f4(v, 0.f);
	body.m_angVel = f4(w, 0.f);
}

__global__ void buildRecordsKernel(int n, const unsigned int* sortedKeys, const unsigned int* order,
								   const Manifold* manifolds, const Side* sides, const ContactConstraint* constraints,
								   Tables t, SolveRecord* records)
{
	const int j = blockIdx.x * blockDim.x + threadIdx.x;
	if (j >= n || sortedKeys[j] >= (unsigned int)t.numInstances)
		return;
	const Manifold manifold = manifolds[order[j]];
	SolveRecord record;
	record.constraint = manifold.constraint;
	const ContactConstraint& constraint = constraints[manifold.constraint];
	record.pointCount = constraint.pointCount;
	record.body[0] = constraint.bodyA;
	record.body[1] = constraint.bodyB;
	for (int s = 0; s < 2; ++s)
	{
		record.side[s] = manifold.side[s];
		record.instance[s] = -1;
		record.numDofs[s] = 0;
		if (manifold.side[s] >= 0)
		{
			const int instance = sides[manifold.side[s]].instance;
			record.instance[s] = instance;
			record.numDofs[s] = t.types[t.instances[instance].type].numDofs;
		}
	}
	records[j] = record;
}

// --- the contact passes ----------------------------------------------------------

//	The lanes of a robot's group: the whole warp (G = 32), or the half of it the thread is in (G = 16, two
//	robots a warp).
template <int G = 32>
__device__ __forceinline__ unsigned groupMask()
{
	return G == 32 ? 0xffffffffu : (0xffffu << (threadIdx.x & 16));
}

//	The sum over the group's lanes, in every lane. With G = 16 the butterfly is the 32-lane one without its
//	first step, which adds the upper half's zeros: the same sums, bit for bit, when only the lower 16 lanes
//	hold values (a chain of at most 16 degrees of freedom).
template <int G = 32>
__device__ __forceinline__ float warpSum(float x)
{
	for (int offset = G / 2; offset > 0; offset >>= 1)
		x += __shfl_xor_sync(groupMask<G>(), x, offset);
	return x;
}

//	A robot side of a manifold, to the warp that solves it. Each lane holds the
//	Jacobian entry of one degree of freedom of the link's chain (the lane-th) in
//	every row, and the responses of P degrees of freedom (lane + 32 j), so that
//	solving a row reads no global memory. With P = 0 (robots with more than 64
//	degrees of freedom) the responses are read from the row buffer instead.
//
//	The warp's own robot (owner) keeps its qd in registers when P > 0: lane k + 32 j
//	holds qd[k + 32 j] in Pair::ownerQd[j], so that a row's velocity gathers the
//	chain's entries with a shuffle and applying a row is a register update, without
//	the shared memory round trip and __syncwarp of each row. The sums and updates
//	are the same operations in the same order as with shared memory.
template <int P, int G = 32>
struct RobotSide
{
	float* qd;  // the warp's shared memory (stride 1) for its robot, else the robot's array
	float* push;  // with a split push, its robot's push velocities (stride 1), else null
	int stride;
	int n;
	int dof;  // the lane's degree of freedom of the chain, -1 past its end
	bool owner;  // qd in the registers of the Pair (P > 0 and the warp's own robot)
	//	rows in factor coordinates (Tables::factorRows): J holds Z, qd is u (the owner's, shared memory), no W
	bool factor;
	float J[kRows];
	float W[kRows][P > 0 ? P : 1];
	const float* rows;  // w of row 0, for P = 0
	int maxDofs;
	//	A chain longer than the group (P = 0 only: the dispatch takes P = 0 when Tables::chainStride > kMaxChain): J
	//	and dof above hold its first G entries, the rest are read from the row buffer, a group-stride at a time.
	bool longChain;
	const float* jRows;  // J of row 0 (Tables::chainStride per row)
	const int* dofs;     // the side's chain (sideDofs)
	int chainStride;
};

//	Only the rows the pass uses are read: the solve passes stream the robots' rows from
//	memory, so a row of a point the manifold does not have, or the friction rows of a
//	push pass without friction, would cost bandwidth for nothing. jacobian: the pass
//	measures velocities (all but the warm start); points: the manifold's contact points;
//	friction: the tangent and twist rows.
template <int P, int G>
__device__ __forceinline__ void loadSide(RobotSide<P, G>& s, const Tables& t, const float* rows, const int* sideDofs,
										 int sideIndex, int instance, int numDofs, int owner, float* ownerQd, int lane,
										 bool jacobian, int points, bool friction, bool factor = false)
{
	//	(factor: the owner's rows in factor coordinates, Tables::factorRows - ownerQd is its u; Z, in J's place, is
	//	also what an impulse adds, so the warm start reads it too)
	s.factor = factor;
	jacobian = jacobian || factor;
	s.owner = P > 0 && instance == owner && !factor;
	{
		const int robot = t.instances[instance].robot;
		s.push = robot >= 0 ? t.robot.robots[robot].push : nullptr;
	}
	if (instance == owner)
	{
		s.qd = ownerQd;
		s.stride = 1;
	}
	else
	{
		//	(a robot of another colour, in its arrays)
		const Instance r = t.instances[instance];
		s.qd = r.qd;
		s.stride = r.stride;
	}
	s.n = numDofs;
	s.dof = lane < t.chainStride ? sideDofs[sideIndex * t.chainStride + lane] : -1;
	const float* J = rows + (size_t)sideIndex * t.rowStride;
	const float* W = J + kRows * t.chainStride;
	s.rows = W;
	s.maxDofs = t.maxDofs;
	s.jRows = J;
	s.dofs = sideDofs + (size_t)sideIndex * t.chainStride;
	s.chainStride = t.chainStride;
	//	(sideDofs ends a chain with -1, or at chainStride)
	s.longChain = P == 0 && !factor && t.chainStride > G && s.dofs[G] >= 0;
#pragma unroll
	for (int row = 0; row < kRows; ++row)
	{
		const bool needed = row < 4 ? row < points : friction;
		//	(prepareRows writes zeros past the chain)
		s.J[row] = needed && jacobian && lane < t.chainStride ? J[row * t.chainStride + lane] : 0.f;
		if (P > 0)
		{
#pragma unroll
			for (int j = 0; j < (P > 0 ? P : 1); ++j)
			{
				const int k = lane + G * j;
				s.W[row][j] = needed && !factor && k < s.n ? W[row * t.maxDofs + k] : 0.f;
			}
		}
	}
}

//	J qd of a row, in every lane.
template <int P, int G>
__device__ __forceinline__ float rowVelocity(const RobotSide<P, G>& s, int row, const float (&ownerQd)[P > 0 ? P : 1])
{
	if (P > 0 && s.owner)
	{
		//	(every lane takes part in the shuffles; past the chain J is 0)
		const int dof = s.dof >= 0 ? s.dof : 0;
		float q = 0.f;
#pragma unroll
		for (int j = 0; j < (P > 0 ? P : 1); ++j)
		{
			const float v = __shfl_sync(groupMask<G>(), ownerQd[j], dof & (G - 1), G);
			if (dof / G == j)
				q = v;
		}
		return warpSum<G>(s.dof >= 0 ? s.J[row] * q : 0.f);
	}
	float sum = s.dof >= 0 ? s.J[row] * s.qd[s.dof * s.stride] : 0.f;
	if (P == 0 && s.longChain)
	{
		const float* J = s.jRows + row * s.chainStride;
		for (int k = (threadIdx.x & (G - 1)) + G; k < s.chainStride; k += G)
		{
			const int dof = s.dofs[k];
			if (dof < 0)
				break;
			sum += J[k] * s.qd[dof * s.stride];
		}
	}
	return warpSum<G>(sum);
}

//	qd += w impulse, with every lane holding the same impulse.
template <int P, int G>
__device__ __forceinline__ void applyRow(const RobotSide<P, G>& s, int row, float impulse, int lane,
										 float (&ownerQd)[P > 0 ? P : 1])
{
	if (s.factor)
	{
		//	(Tables::factorRows) u += Z impulse, on the chain only (a lane per chain entry)
		if (s.dof >= 0)
			s.qd[s.dof] += s.J[row] * impulse;
		__syncwarp(groupMask<G>());
		return;
	}
	if (P > 0 && s.owner)
	{
#pragma unroll
		for (int j = 0; j < (P > 0 ? P : 1); ++j)
		{
			const int k = lane + G * j;
			if (k < s.n)
				ownerQd[j] += s.W[row][j] * impulse;
		}
		return;
	}
	if (P > 0)
	{
#pragma unroll
		for (int j = 0; j < (P > 0 ? P : 1); ++j)
		{
			const int k = lane + G * j;
			if (k < s.n)
				s.qd[k * s.stride] += s.W[row][j] * impulse;
		}
	}
	else
	{
		const float* W = s.rows + row * s.maxDofs;
		for (int k = lane; k < s.n; k += G)
			s.qd[k * s.stride] += W[k] * impulse;
	}
	__syncwarp(groupMask<G>());
}

//	J push of a row (a split push: the robot's push velocities), in every lane.
template <int P, int G>
__device__ __forceinline__ float rowPushVelocity(const RobotSide<P, G>& s, int row)
{
	float sum = s.dof >= 0 && s.push ? s.J[row] * s.push[s.dof] : 0.f;
	if (P == 0 && s.longChain && s.push)
	{
		const float* J = s.jRows + row * s.chainStride;
		for (int k = (threadIdx.x & (G - 1)) + G; k < s.chainStride; k += G)
		{
			const int dof = s.dofs[k];
			if (dof < 0)
				break;
			sum += J[k] * s.push[dof];
		}
	}
	return warpSum<G>(sum);
}

//	push += w impulse (a split push), with every lane holding the same impulse.
template <int P, int G>
__device__ __forceinline__ void applyPushRow(const RobotSide<P, G>& s, int row, float impulse, int lane)
{
	if (!s.push)
		return;
	if (P > 0)
	{
#pragma unroll
		for (int j = 0; j < (P > 0 ? P : 1); ++j)
		{
			const int k = lane + G * j;
			if (k < s.n)
				s.push[k] += s.W[row][j] * impulse;
		}
	}
	else
	{
		const float* W = s.rows + row * s.maxDofs;
		for (int k = lane; k < s.n; k += G)
			s.push[k] += W[k] * impulse;
	}
	__syncwarp(groupMask<G>());
}

//	The two bodies of a manifold: a robot side, or a rigid body (velocity, mass),
//	the same in every lane.
template <int P, int G = 32>
struct Pair
{
	bool robot[2];
	RobotSide<P, G> side[2];
	float m[2];
	Mat3 inertia[2];
	float3 v[2], w[2], dp[2];
	float3 vp[2], wp[2];  // a rigid body's push velocities (a split push)
	Quat dq[2];
	float ownerQd[P > 0 ? P : 1];  // the warp's own robot's qd (RobotSide::owner)
};

//	Whether side s of a manifold is a robot: with Kind 0 as the pair says, else as
//	Kind's bit s (1: A is a robot, 2: B is, 3: both), known when compiling, so that a
//	manifold of a robot and a rigid body (the ground) solves its rows without the other
//	kind's code and branches. The helpers below take s from unrolled loops.
template <int Kind>
__device__ __forceinline__ bool isRobot(const bool (&robot)[2], int s)
{
	return Kind == 0 ? robot[s] : ((Kind >> s) & 1) != 0;
}

//	The velocity of B relative to A along a linear row at the anchors rA, rB.
template <int Kind, int P, int G>
__device__ __forceinline__ float linearVelocity(const Pair<P, G>& b, int row, float3 direction, float3 rA, float3 rB)
{
	float vn = 0.f;
#pragma unroll
	for (int s = 0; s < 2; ++s)
	{
		if (isRobot<Kind>(b.robot, s))
			vn += rowVelocity(b.side[s], row, b.ownerQd);
		else
			vn += (s ? 1.f : -1.f) * dot(direction, b.v[s] + cross(b.w[s], s ? rB : rA));
	}
	return vn;
}

template <int Kind, int P, int G>
__device__ __forceinline__ void applyLinear(Pair<P, G>& b, int row, float3 direction, float3 rA, float3 rB, float impulse,
											int lane)
{
#pragma unroll
	for (int s = 0; s < 2; ++s)
	{
		if (isRobot<Kind>(b.robot, s))
		{
			applyRow(b.side[s], row, impulse, lane, b.ownerQd);
		}
		else if (b.m[s] != 0.f)
		{
			const float3 P_ = ((s ? 1.f : -1.f) * impulse) * direction;
			b.v[s] = b.v[s] + b.m[s] * P_;
			b.w[s] = b.w[s] + mul(b.inertia[s], cross(s ? rB : rA, P_));
		}
	}
}

//	The push velocity (a split push) of B relative to A along a linear row, and an impulse on the push velocities.
template <int Kind, int P, int G>
__device__ __forceinline__ float linearPushVelocity(const Pair<P, G>& b, int row, float3 direction, float3 rA, float3 rB)
{
	float vn = 0.f;
#pragma unroll
	for (int s = 0; s < 2; ++s)
	{
		if (isRobot<Kind>(b.robot, s))
			vn += rowPushVelocity(b.side[s], row);
		else
			vn += (s ? 1.f : -1.f) * dot(direction, b.vp[s] + cross(b.wp[s], s ? rB : rA));
	}
	return vn;
}

template <int Kind, int P, int G>
__device__ __forceinline__ void applyPush(Pair<P, G>& b, int row, float3 direction, float3 rA, float3 rB, float impulse,
										  int lane)
{
#pragma unroll
	for (int s = 0; s < 2; ++s)
	{
		if (isRobot<Kind>(b.robot, s))
			applyPushRow(b.side[s], row, impulse, lane);
		else if (b.m[s] != 0.f)
		{
			const float3 P_ = ((s ? 1.f : -1.f) * impulse) * direction;
			b.vp[s] = b.vp[s] + b.m[s] * P_;
			b.wp[s] = b.wp[s] + mul(b.inertia[s], cross(s ? rB : rA, P_));
		}
	}
}

template <int Kind, int P, int G>
__device__ __forceinline__ float twistVelocity(const Pair<P, G>& b, float3 normal)
{
	float v = 0.f;
#pragma unroll
	for (int s = 0; s < 2; ++s)
	{
		if (isRobot<Kind>(b.robot, s))
			v += rowVelocity(b.side[s], kRowTwist, b.ownerQd);
		else
			v += (s ? 1.f : -1.f) * dot(normal, b.w[s]);
	}
	return v;
}

template <int Kind, int P, int G>
__device__ __forceinline__ void applyTwist(Pair<P, G>& b, float3 normal, float impulse, int lane)
{
#pragma unroll
	for (int s = 0; s < 2; ++s)
	{
		if (isRobot<Kind>(b.robot, s))
			applyRow(b.side[s], kRowTwist, impulse, lane, b.ownerQd);
		else if (b.m[s] != 0.f)
			b.w[s] = b.w[s] + mul(b.inertia[s], ((s ? 1.f : -1.f) * impulse) * normal);
	}
}

//	The accumulated impulses of a manifold (ContactConstraint's), in registers.
struct Impulses
{
	b4_cuFloat4 normal;
	b4_cuFloat4 total;
	float t1, t2;  // friction at the centre
	float twist;
	b4_cuFloat4 anchor;  // the friction anchor's (Params::frictionAnchors)
	b4_cuFloat4 anchorImpulse;
};

//	The slip and twist of a manifold's friction anchor, as anchorSlip in b4_PgsManifoldKernelsCUDA.cu (a robot
//	link's dp and dq are its proxy body's, which advance() moves to the link every sub-step).
__device__ __forceinline__ float3 anchorSlip(const ContactConstraint* c, const b4_cuFloat4& anchor, float3 dp, Quat dqA,
											 Quat dqB, float3 normal, float& twist)
{
	const float3 cA = v3(c->centerA), cB = v3(c->centerB);
	const float3 carried = anchor.x * v3(c->tangent1) + anchor.y * v3(c->tangent2);
	const Quat r = mulQuat(dqB, conjugate(dqA));
	twist = anchor.z + (r.s < 0.f ? -2.f : 2.f) * dot(r.v, normal);
	return rotate(dqA, carried) + dp + (rotate(dqB, cB) - cB) - (rotate(dqA, cA) - cA);
}

//	Twist and central friction, as solveFriction in b4_PgsManifoldKernelsCUDA.cu (with an anchor too).
template <int Kind, int P, int G>
__device__ __forceinline__ void solveFriction(const ContactConstraint* c, Impulses& acc, Pair<P, G>& b, float3 normal,
											  float friction, float totalNormalImpulse, float totalTwistLimit, int lane,
											  const Softness* anchorSoftness = nullptr, float slip1 = 0.f, float slip2 = 0.f,
											  float twist = 0.f)
{
	const bool anchor = anchorSoftness != nullptr;
	const float anchorRate = anchor ? anchorSoftness->biasRate : 0.f;
	const float anchorLeak = anchor ? anchorSoftness->impulseScale : 0.f;
	{
		const float twistSpeed = twistVelocity<Kind>(b, normal);
		const float maxImpulse = friction * totalTwistLimit;
		float delta = -c->tangent2.w * twistSpeed;
		const float old = acc.twist;
		float pull = 0.f;
		if (anchor)
		{
			pull = -c->tangent2.w * anchorRate * twist - anchorLeak * acc.anchorImpulse.z;
			delta += pull;
		}
		acc.twist = fminf(fmaxf(old + delta, -maxImpulse), maxImpulse);
		if (anchor)
		{
			acc.anchorImpulse.z += pull;
			if (acc.twist != old + delta)
			{
				const float scale = acc.twist / (old + delta);
				acc.anchorImpulse.z *= scale;
				acc.anchor.z -= (1.f - scale) * twist;
			}
		}
		delta = acc.twist - old;
		applyTwist<Kind>(b, normal, delta, lane);
	}
	{
		const float3 t1 = v3(c->tangent1), t2 = v3(c->tangent2);
		const float3 rA = v3(c->centerA), rB = v3(c->centerB);
		const float vt1 = linearVelocity<Kind>(b, kRowTangent1, t1, rA, rB);
		const float vt2 = linearVelocity<Kind>(b, kRowTangent2, t2, rA, rB);
		const b4_cuFloat4 K = c->tangentMass;
		float n1 = acc.t1 - (K.x * vt1 + K.y * vt2);
		float n2 = acc.t2 - (K.y * vt1 + K.z * vt2);
		if (anchor)
		{
			const float pull1 = -anchorRate * (K.x * slip1 + K.y * slip2) - anchorLeak * acc.anchorImpulse.x;
			const float pull2 = -anchorRate * (K.y * slip1 + K.z * slip2) - anchorLeak * acc.anchorImpulse.y;
			n1 += pull1;
			n2 += pull2;
			acc.anchorImpulse.x += pull1;
			acc.anchorImpulse.y += pull2;
		}
		const float maxImpulse = friction * totalNormalImpulse;
		if (pgsmanifold::frictionHasAniso(c->friction.z))
		{
			const float oldN1 = n1, oldN2 = n2;
			const float limit1 = maxImpulse * pgsmanifold::frictionAnisoRatio(c->friction.z);
			pgsmanifold::frictionInEllipse(n1, n2, K.x, K.y, K.z, limit1, maxImpulse);
			if (anchor && (n1 != oldN1 || n2 != oldN2))
			{
				const float s1 = fabsf(oldN1) > 1e-12f ? fminf(fmaxf(n1 / oldN1, 0.f), 1.f) : 1.f;
				const float s2 = fabsf(oldN2) > 1e-12f ? fminf(fmaxf(n2 / oldN2, 0.f), 1.f) : 1.f;
				acc.anchorImpulse.x *= s1;
				acc.anchorImpulse.y *= s2;
				acc.anchor.x -= (1.f - s1) * slip1;
				acc.anchor.y -= (1.f - s2) * slip2;
			}
		}
		else
		{
			const float lengthSquared = n1 * n1 + n2 * n2;
			if (lengthSquared > maxImpulse * maxImpulse)
			{
				const float scale = maxImpulse / sqrtf(lengthSquared);
				n1 *= scale;
				n2 *= scale;
				if (anchor)
				{
					acc.anchorImpulse.x *= scale;
					acc.anchorImpulse.y *= scale;
					acc.anchor.x -= (1.f - scale) * slip1;
					acc.anchor.y -= (1.f - scale) * slip2;
				}
			}
		}
		const float d1 = n1 - acc.t1, d2 = n2 - acc.t2;
		acc.t1 = n1;
		acc.t2 = n2;
		applyLinear<Kind>(b, kRowTangent1, t1, rA, rB, d1, lane);
		applyLinear<Kind>(b, kRowTangent2, t2, rA, rB, d2, lane);
	}
}

//	The rows of a manifold whose pair is loaded (solveRobotManifold), with Kind the kinds of its
//	sides (isRobot).
template <int PassType, int Kind, int P, int G>
__device__ __forceinline__ void solveLoadedManifold(Pair<P, G>& b, const ContactConstraint* c, ContactConstraint* out, const int (&bodies)[2],
													BodyState* states, const Params& p, int lane)
{
	const float3 normal = v3(c->normal);
	const float3 dp = b.dp[1] - b.dp[0];
	const int pointCount = c->pointCount;
	Impulses acc;
	acc.normal = c->normalImpulse;
	acc.total = c->totalNormalImpulse;
	b4_cuFloat4 pushImpulse = c->pushImpulse;
	acc.t1 = c->friction.x;
	acc.t2 = c->friction.y;
	acc.twist = c->centerA.w;
	acc.anchor = c->anchor;
	acc.anchorImpulse = c->anchorImpulse;

	if (PassType == pgsmanifold::PASS_WARM_START)
	{
		pushImpulse = b4_cuMakeFloat4(0.f, 0.f, 0.f, 0.f);  // (a sub-step's split push starts from zero)
#pragma unroll
		for (int k = 0; k < 4; ++k)
			if (k < pointCount)
				applyLinear<Kind>(b, k, normal, v3(c->rA[k]), v3(c->rB[k]), get(acc.normal, k), lane);
		applyLinear<Kind>(b, kRowTangent1, v3(c->tangent1), v3(c->centerA), v3(c->centerB), acc.t1, lane);
		applyLinear<Kind>(b, kRowTangent2, v3(c->tangent2), v3(c->centerA), v3(c->centerB), acc.t2, lane);
		applyTwist<Kind>(b, normal, acc.twist, lane);
	}
	else if (PassType == pgsmanifold::PASS_PUSH || PassType == pgsmanifold::PASS_RELAX)
	{
		const bool push = PassType == pgsmanifold::PASS_PUSH;
		const Softness soft = pgsmanifold::frictionIsStatic(c->friction.z) ? p.staticSoftness : p.contactSoftness;
		float totalNormalImpulse = 0.f;
		float totalTwistLimit = 0.f;
#pragma unroll
		for (int k = 0; k < 4; ++k)
		{
			if (k >= pointCount)
				continue;
			const b4_cuFloat4 anchorA = c->rA[k], anchorB = c->rB[k];
			const float3 rA = v3(anchorA), rB = v3(anchorB);
			const float3 ds = dp + (rotate(b.dq[1], rB) - rotate(b.dq[0], rA));
			const float s = dot(ds, normal) + anchorA.w;
			float velocityBias = 0.f, massScale = 1.f, impulseScale = 0.f;
			if (s > 0.f)
				velocityBias = s * p.invH;  // speculative
			else if (push && p.robotContactErp > 0.f)
				velocityBias = fmaxf(p.robotContactErp * p.invH * s, -p.contactSpeed);  // rigid (Bullet's)
			else if (push)
			{
				velocityBias = fmaxf(soft.massScale * soft.biasRate * s, -p.contactSpeed);
				massScale = soft.massScale;
				impulseScale = soft.impulseScale;
			}
			if (push && p.splitPush && s <= 0.f)
			{
				//	split: the push-out bias on the push velocities (its own impulse, at least zero), the velocities
				//	without it (rigid, as the relax pass)
				const float vnp = linearPushVelocity<Kind>(b, k, normal, rA, rB);
				const float oldPush = get(pushImpulse, k);
				const float pushed = fmaxf(oldPush - anchorB.w * (vnp + velocityBias), 0.f);
				set(pushImpulse, k, pushed);
				applyPush<Kind>(b, k, normal, rA, rB, pushed - oldPush, lane);
				velocityBias = 0.f;
				massScale = 1.f;
				impulseScale = 0.f;
			}
			const float vn = linearVelocity<Kind>(b, k, normal, rA, rB);
			const float old = get(acc.normal, k);
			float delta = -anchorB.w * (massScale * vn + velocityBias) - impulseScale * old;
			const float impulse = fmaxf(old + delta, 0.f);
			delta = impulse - old;
			set(acc.normal, k, impulse);
			if (!push && !p.deferNormalImpulseAccumulation)
				set(acc.total, k, get(acc.total, k) + impulse);
			totalNormalImpulse += impulse;
			totalTwistLimit += get(c->leverArm, k) * impulse;
			applyLinear<Kind>(b, k, normal, rA, rB, delta, lane);
		}
		if (push && p.frictionAnchors)
		{
			float twist;
			const float3 slip = anchorSlip(c, acc.anchor, dp, b.dq[0], b.dq[1], normal, twist);
			solveFriction<Kind>(c, acc, b, normal, c->normal.w, totalNormalImpulse, totalTwistLimit, lane, &soft,
								dot(slip, v3(c->tangent1)), dot(slip, v3(c->tangent2)), twist);
		}
		else if (!push || p.pushPassFriction)
			solveFriction<Kind>(c, acc, b, normal, c->normal.w, totalNormalImpulse, totalTwistLimit, lane);
	}
	//	(no restitution for robot manifolds)

	if (lane == 0)
	{
		out->normalImpulse = acc.normal;
		out->totalNormalImpulse = acc.total;
		out->friction.x = acc.t1;
		out->friction.y = acc.t2;
		out->centerA.w = acc.twist;
		out->pushImpulse = pushImpulse;
		if (PassType == pgsmanifold::PASS_PUSH && p.frictionAnchors)
		{
			out->anchor = acc.anchor;
			out->anchorImpulse = acc.anchorImpulse;
		}
#pragma unroll
		for (int s = 0; s < 2; ++s)
		{
			if (!isRobot<Kind>(b.robot, s) && b.m[s] != 0.f)
			{
				states[bodies[s]].v = f4(b.v[s], 0.f);
				states[bodies[s]].w = f4(b.w[s], 0.f);
				if (p.splitPush && (PassType == pgsmanifold::PASS_PUSH))
				{
					p.pushVelocities[2 * bodies[s]] = f4(b.vp[s], 0.f);
					p.pushVelocities[2 * bodies[s] + 1] = f4(b.wp[s], 0.f);
				}
			}
		}
	}
}

//	A manifold's constraint into the group's shared memory (cache), a float4 a lane, with copies that run while
//	the group works on (cp.async; __pipeline_wait_prior and a __syncwarp before reading it). Every lane reads the
//	same fields, and read one by one from global memory, as the rows need them, each was a round trip of its own.
template <int G>
__device__ __forceinline__ void copyConstraint(float4* cache, const ContactConstraint* c, int lane)
{
	const float4* source = reinterpret_cast<const float4*>(c);
	for (int i = lane; i < kConstraintVecs; i += G)
		__pipeline_memcpy_async(cache + i, source + i, sizeof(float4));
}

//	One manifold, one pass, by a whole warp: solveManifold of the manifold model with
//	robot rows; its constraint c, read from its copy in shared memory (cached).
template <int PassType, int P, int G = 32, bool Factor = false>
__device__ void solveRobotManifold(const Tables& t, const SolveRecord& record, const int* sideDofs, int owner,
								   float* ownerQd, const float* rows, ContactConstraint* c, const BodyMass* masses,
								   BodyState* states, const Params& p, int lane, float (&ownerRegs)[P > 0 ? P : 1],
								   const ContactConstraint* cached)
{
	//	(from the record, not the constraint: the bodies' states then load at the same time as
	//	the constraint, instead of after it)
	const int bodies[2] = {record.body[0], record.body[1]};
	Pair<P, G> b;
#pragma unroll
	for (int j = 0; j < (P > 0 ? P : 1); ++j)
		b.ownerQd[j] = ownerRegs[j];
#pragma unroll
	for (int s = 0; s < 2; ++s)
	{
		const BodyState& state = states[bodies[s]];
		b.dp[s] = v3(state.dp);
		b.dq[s] = quat(state.dq);
		b.robot[s] = record.side[s] >= 0;
		if (b.robot[s])
		{
			//	(the push pass solves the friction rows only with pushPassFriction or frictionAnchors)
			loadSide(b.side[s], t, rows, sideDofs, record.side[s], record.instance[s], record.numDofs[s], owner, ownerQd,
					 lane, PassType != pgsmanifold::PASS_WARM_START, record.pointCount,
					 PassType != pgsmanifold::PASS_PUSH || p.pushPassFriction || p.frictionAnchors, Factor);
			b.m[s] = 0.f;
			b.v[s] = b.w[s] = make_float3(0.f, 0.f, 0.f);
		}
		else
		{
			const BodyMass& mass = masses[bodies[s]];
			b.m[s] = mass.invI[0].w;
			b.inertia[s] = loadMat(mass.invI);
			b.v[s] = v3(state.v);
			b.w[s] = v3(state.w);
		}
		b.vp[s] = b.wp[s] = make_float3(0.f, 0.f, 0.f);
		if (!b.robot[s] && b.m[s] != 0.f && p.splitPush && PassType == pgsmanifold::PASS_PUSH)
		{
			b.vp[s] = v3(p.pushVelocities[2 * bodies[s]]);
			b.wp[s] = v3(p.pushVelocities[2 * bodies[s] + 1]);
		}
	}
	//	(a robot manifold has a robot side; with the ground or a rigid body, the other is not)
	const int kind = (b.robot[0] ? 1 : 0) | (b.robot[1] ? 2 : 0);
	if (kind == 1)
		solveLoadedManifold<PassType, 1>(b, cached, c, bodies, states, p, lane);
	else if (kind == 2)
		solveLoadedManifold<PassType, 2>(b, cached, c, bodies, states, p, lane);
	else if (kind == 3)
		solveLoadedManifold<PassType, 3>(b, cached, c, bodies, states, p, lane);
	else
		solveLoadedManifold<PassType, 0>(b, cached, c, bodies, states, p, lane);
#pragma unroll
	for (int j = 0; j < (P > 0 ? P : 1); ++j)
		ownerRegs[j] = b.ownerQd[j];
	__syncwarp(groupMask<G>());
}

//	One warp per robot of the colour, walking its manifolds in order.
//	The pick's rows, by the warp of its robot, on the joint velocities qd (shared,
//	stride 1): the accumulated impulses in the warm start, soft (with the push
//	passes' softness) in the push passes, rigid without bias in the relax passes.
template <int PassType, int G = 32>
__device__ void solvePick(const Tables& t, const Instance& r, float* qd, int lane)
{
	if (PassType == pgsmanifold::PASS_RESTITUTION)
		return;
	const Pick& pick = t.pick;
	const Type type = t.types[r.type];
	int chainLength;
	const int* chain = chainOf(t, type, pick.link, chainLength);
	const float3 error = pickPoint(t, r) - v3(pick.target);
	const float* mass = pick.rows + 3 * (t.chainStride + t.maxDofs);
	for (int a = 0; a < 3; ++a)
	{
		const float* J = pick.rows + a * (t.chainStride + t.maxDofs);
		const float* W = J + t.chainStride;
		const float old = pick.impulse[a];
		float delta = old;
		if (PassType != pgsmanifold::PASS_WARM_START)
		{
			//	(a lane per chain entry; a chain longer than the group, lane-strided)
			float partial = 0.f;
			for (int k = lane; k < chainLength; k += G)
				partial += J[k] * qd[chain[k]];
			const float v = warpSum<G>(partial);
			const float c = a == 0 ? error.x : a == 1 ? error.y : error.z;
			delta = PassType == pgsmanifold::PASS_PUSH
						? -pick.massScale * mass[a] * (v + pick.biasRate * c) - pick.impulseScale * old
						: -mass[a] * v;
			delta = fminf(fmaxf(old + delta, -pick.maxImpulse), pick.maxImpulse) - old;
		}
		for (int i = lane; i < type.numDofs; i += G)
			qd[i] += W[i] * delta;
		__syncwarp(groupMask<G>());
		if (PassType != pgsmanifold::PASS_WARM_START && lane == 0)
			pick.impulse[a] = old + delta;
		__syncwarp(groupMask<G>());
	}
}

//	Each external robot's joint limit rows for this step (Type::numLimits, Tables::limitRows): the limits within
//	2 limitGap of an end (one the step may reach, at up to a gap's travel; the passes keep those within limitGap),
//	compacted, each with its index in its type (row[2]), the response w = M^-1 e_d (solveFactor's) and 1 / w_d, the
//	accumulated impulse cleared; their count (Tables::limitCounts). A warp per robot, a lane per limit, the factor
//	and each lane's w in shared memory (a lane's w maxDofs + 1 floats apart: no bank conflicts); once a step, after
//	the robots' factors (prepareContacts), from Tables::factorsT when there is one (transposeFactors first: a robot's
//	factor read along the floats, not a float of every copy after another).
__global__ void limitRowsKernel(Tables t)
{
	B4_DYNAMIC_SHARED(float, shared);
	const int instance = blockIdx.x;
	if (instance >= t.numInstances)
		return;
	const Instance r = t.instances[instance];
	const Type type = t.types[r.type];
	const int lane = threadIdx.x;
	if (r.robot >= 0 || type.numLimits <= 0 || !r.factor || !r.q)
	{
		if (lane == 0)
			t.limitCounts[instance] = 0;
		return;
	}
	const int n = type.numDofs;
	const bool factorRows = factorRowsOf(t, instance, r);
	float* factor = shared;
	float* x = shared + t.maxFactor + lane * (t.maxDofs + 1);
	bool loaded = false;
	int count = 0;
	for (int base = 0; base < type.numLimits; base += 32)
	{
		const int k = base + lane;
		bool candidate = false;
		if (k < type.numLimits)
		{
			const float q = r.q[(size_t)t.pool[type.limitQ + k] * r.stride];
			const float lower = t.fpool[type.limitRange + k], upper = t.fpool[type.limitRange + type.numLimits + k];
			candidate = fminf(q - lower, upper - q) <= 2.f * t.limitGap;
		}
		const unsigned ballot = __ballot_sync(0xffffffffu, candidate);
		if (!ballot)
			continue;
		if (!loaded)
		{
			if (t.factorsT)
			{
				const float* f0 = t.factorsT + (size_t)instance * t.maxFactor;
				for (int f = lane; f < type.factorSize; f += 32)
					factor[f] = f0[f];
			}
			else
			{
				for (int f = lane; f < type.factorSize; f += 32)
					factor[f] = r.factor[(size_t)f * r.stride];
			}
			__syncwarp();
			loaded = true;
		}
		if (candidate && factorRows)
		{
			//	(Tables::factorRows) Z = D^-1/2 L^-T e_d on d's chain (Type::limitChains: d and its ancestors, root
			//	first), the L^T pass from d by chain position (as factorRowsWarp: chain[a] is the (c - a)-th ancestor
			//	of chain[c]), no forward pass; row[4 + c] Z, row[3] the chain's length, row[1] 1 / Z . Z
			const int start = t.pool[type.limitChains + k];
			const int length = t.pool[type.limitChains + k + 1] - start;
			const int* chain = t.pool + type.limitChains + type.numLimits + 1 + start;
			const int* factorIndex = t.pool + type.factorIndex;
			for (int c = 0; c < length; ++c)
				x[c] = c == length - 1 ? 1.f : 0.f;
			for (int c = length - 1; c > 0; --c)
			{
				const int o = factorIndex[chain[c]] + c;
				const float xc = x[c];
				for (int a = 0; a < c; ++a)
					x[a] -= factor[o - a] * xc;
			}
			const int slot = count + __popc(ballot & ((1u << lane) - 1u));
			float* row = t.limitRows + ((size_t)instance * t.maxLimits + slot) * t.limitRowFloats;
			float sum = 0.f;
			for (int c = 0; c < t.chainStride; ++c)
			{
				const float z = c < length ? x[c] / sqrtf(factor[factorIndex[chain[c]]]) : 0.f;
				sum += z * z;
				row[4 + c] = z;
			}
			row[0] = 0.f;
			row[1] = sum > 0.f ? 1.f / sum : 0.f;
			row[2] = (float)k;
			row[3] = (float)length;
		}
		else if (candidate)
		{
			const int d = t.pool[type.limitDofs + k];
			const int* parent = t.pool + type.parent;
			int chain[kMaxChain];
			int length = 0;
			for (int j = d; j >= 0 && length < kMaxChain; j = parent[j])
				chain[length++] = j;
			for (int a = 0, b = length - 1; a < b; ++a, --b)
			{
				const int tmp = chain[a];
				chain[a] = chain[b];
				chain[b] = tmp;
			}
			for (int i = 0; i < n; ++i)
				x[i] = i == d ? 1.f : 0.f;
			solveFactorShared(parent, t.pool + type.factorIndex, factor, chain, length, n, x);
			const int slot = count + __popc(ballot & ((1u << lane) - 1u));
			float* row = t.limitRows + ((size_t)instance * t.maxLimits + slot) * t.limitRowFloats;
			row[0] = 0.f;
			row[1] = x[d] > 0.f ? 1.f / x[d] : 0.f;
			row[2] = (float)k;
			row[3] = 0.f;
			for (int i = 0; i < n; ++i)
				row[4 + i] = x[i];
		}
		count += __popc(ballot);
		__syncwarp();
	}
	if (lane == 0)
		t.limitCounts[instance] = count;
}

//	A robot's joint limit rows (Tables::limitRows), by the group of its robot, on its joint velocities qd (shared,
//	stride 1), as Newton's Steel's: the end nearer the position, a row J = s e_d (s = 1 at the lower end, -1 at the
//	upper) while within limitGap of it, C = s (q - end) >= 0 kept: J qd >= -C / h while C >= 0 (closing at most the
//	gap in the sub-step, a speculative contact's law), and a violation pushed out at limitErp per sub-step in the
//	push passes (J qd >= -erp C / h) and held in the relax passes (J qd >= 0); the impulse is not negative and starts
//	at zero in each sub-step (the warm start clears it, no warm starting). The positions are the pass's.
//	With a group of lanes (G 16 or 32) the rows' scalars (their limit, position, end, bias and accumulated impulse)
//	are read at once, a lane per row, and only the impulses and qd's updates go a row after another (the same
//	arithmetic in the same order as one lane's loop, below: the same results, bit for bit). A humanoid lying on the
//	ground has some 15 rows near an end, which a lane's chain of loads per row made cost more than its contacts.
template <int PassType, int G = 32>
__device__ void solveLimits(const Tables& t, int instance, const Instance& r, float* qd, int lane, const Params& p)
{
	if constexpr (PassType == pgsmanifold::PASS_RESTITUTION)
	{
		return;
	}
	else
	{
		if (!t.limitRowsOn || r.robot >= 0 || !r.q)
			return;
		const int count = t.limitCounts[instance];
		if constexpr (G > 1)
		{
			float* rows = t.limitRows + (size_t)instance * t.maxLimits * t.limitRowFloats;
			if constexpr (PassType == pgsmanifold::PASS_WARM_START)
			{
				for (int j = lane; j < count; j += G)
					rows[(size_t)j * t.limitRowFloats] = 0.f;
			}
			else
			{
				const Type type = t.types[r.type];
				const int n = type.numDofs;
				const unsigned mask = groupMask<G>();
				for (int base = 0; base < count; base += G)
				{
					const int j = base + lane;
					int on = 0, d = 0;
					float sign = 0.f, C = 0.f, inverse = 0.f, accumulated = 0.f;
					if (j < count)
					{
						const float* row = rows + (size_t)j * t.limitRowFloats;
						const int k = (int)row[2];
						d = t.pool[type.limitDofs + k];
						const float q = r.q[(size_t)t.pool[type.limitQ + k] * r.stride];
						const float lower = t.fpool[type.limitRange + k];
						const float upper = t.fpool[type.limitRange + type.numLimits + k];
						const bool atLower = q - lower <= upper - q;
						C = atLower ? q - lower : upper - q;
						sign = atLower ? 1.f : -1.f;
						on = C <= t.limitGap ? 1 : 0;
						inverse = row[1];
						accumulated = row[0];
					}
					const int m = min(G, count - base);
					//	row i's impulse from qd, in every lane (lane i holds its scalars)
					const auto impulse = [&](int i, float& value, float& delta) {
						const int di = __shfl_sync(mask, d, i, G);
						const float si = __shfl_sync(mask, sign, i, G);
						const float Ci = __shfl_sync(mask, C, i, G);
						const float old = __shfl_sync(mask, accumulated, i, G);
						//	(the bias here, next to its use, as the one-lane loop has it: the compiler fuses the same products)
						const float target =
							Ci >= 0.f ? -Ci * p.invH : PassType == pgsmanifold::PASS_RELAX ? 0.f : -t.limitErp * Ci * p.invH;
						value = fmaxf(old + __shfl_sync(mask, inverse, i, G) * (target - si * qd[di]), 0.f);
						delta = (value - old) * si;
					};
					constexpr int kAhead = 8;           // rows whose responses are loaded at once
					constexpr int kPerLane = 2;         // a lane's elements of a response: robots of up to 2 G dofs
					if (n <= kPerLane * G)
					{
						//	the responses of kAhead rows loaded together, a lane's elements in registers: one wait on memory
						//	for them, not one per row (each row's update needs the one before it)
						for (int first = 0; first < m; first += kAhead)
						{
							float w[kAhead][kPerLane];
#pragma unroll
							for (int a = 0; a < kAhead; ++a)
#pragma unroll
								for (int k = 0; k < kPerLane; ++k)
								{
									const int e = lane + k * G;
									w[a][k] = first + a < m && e < n
												  ? rows[(size_t)(base + first + a) * t.limitRowFloats + 4 + e]
												  : 0.f;
								}
#pragma unroll
							for (int a = 0; a < kAhead; ++a)
							{
								const int i = first + a;
								if (i >= m || !__shfl_sync(mask, on, i, G))
									continue;
								float value, delta;
								impulse(i, value, delta);
								__syncwarp(mask);
#pragma unroll
								for (int k = 0; k < kPerLane; ++k)
								{
									const int e = lane + k * G;
									if (e < n)
										qd[e] += w[a][k] * delta;
								}
								__syncwarp(mask);
								if (lane == i)
									accumulated = value;
							}
						}
					}
					else
						for (int i = 0; i < m; ++i)
						{
							if (!__shfl_sync(mask, on, i, G))
								continue;
							float value, delta;
							impulse(i, value, delta);
							const float* w = rows + (size_t)(base + i) * t.limitRowFloats + 4;
							__syncwarp(mask);
							for (int e = lane; e < n; e += G)
								qd[e] += w[e] * delta;
							__syncwarp(mask);
							if (lane == i)
								accumulated = value;
						}
					if (on)
						rows[(size_t)j * t.limitRowFloats] = accumulated;
				}
			}
		}
		else
		{
			const Type type = t.types[r.type];
			const int n = type.numDofs;
			for (int j = 0; j < count; ++j)
			{
				float* row = t.limitRows + ((size_t)instance * t.maxLimits + j) * t.limitRowFloats;
				if constexpr (PassType == pgsmanifold::PASS_WARM_START)
				{
					if (lane == 0)
						row[0] = 0.f;
				}
				else
				{
					const int k = (int)row[2];
					const int d = t.pool[type.limitDofs + k];
					const float q = r.q[(size_t)t.pool[type.limitQ + k] * r.stride];
					const float lower = t.fpool[type.limitRange + k],
								upper = t.fpool[type.limitRange + type.numLimits + k];
					const bool atLower = q - lower <= upper - q;
					const float C = atLower ? q - lower : upper - q, sign = atLower ? 1.f : -1.f;
					if (C > t.limitGap)
						continue;
					const float target =
						C >= 0.f ? -C * p.invH : PassType == pgsmanifold::PASS_RELAX ? 0.f : -t.limitErp * C * p.invH;
					const float old = row[0];
					const float accumulated = fmaxf(old + row[1] * (target - sign * qd[d]), 0.f);
					const float delta = (accumulated - old) * sign;
					__syncwarp(groupMask<G>());
					for (int i = lane; i < n; i += G)
						qd[i] += row[4 + i] * delta;
					__syncwarp(groupMask<G>());
					if (lane == 0)
						row[0] = accumulated;
				}
			}
		}
	}
}

//	solveLimits for a robot in factor coordinates (Tables::factorRows) by its group of G lanes, on its u (shared,
//	stride 1): a row's J qd is Z . u over its chain (limitRowsKernel's row[4 + c], its degrees of freedom those of
//	its limit's Type::limitChains), and its impulse adds Z times it to u. The same law, rows and order as solveLimits.
template <int PassType, int G>
__device__ void solveLimitsFactor(const Tables& t, int instance, const Instance& r, float* u, int lane, const Params& p)
{
	if constexpr (PassType == pgsmanifold::PASS_RESTITUTION)
	{
		return;
	}
	else
	{
		if (!t.limitRowsOn || r.robot >= 0 || !r.q)
			return;
		const int count = t.limitCounts[instance];
		const int F = t.limitRowFloats;
		float* rows = t.limitRows + (size_t)instance * t.maxLimits * F;
		if constexpr (PassType == pgsmanifold::PASS_WARM_START)
		{
			for (int j = lane; j < count; j += G)
				rows[(size_t)j * F] = 0.f;
		}
		else
		{
			const Type type = t.types[r.type];
			const unsigned mask = groupMask<G>();
			for (int base = 0; base < count; base += G)
			{
				//	(a lane per row: its scalars at once, as solveLimits)
				const int j = base + lane;
				int on = 0, length = 0, chainAt = 0;
				float sign = 0.f, C = 0.f, inverse = 0.f, accumulated = 0.f;
				if (j < count)
				{
					const float* row = rows + (size_t)j * F;
					const int k = (int)row[2];
					const float q = r.q[(size_t)t.pool[type.limitQ + k] * r.stride];
					const float lower = t.fpool[type.limitRange + k];
					const float upper = t.fpool[type.limitRange + type.numLimits + k];
					const bool atLower = q - lower <= upper - q;
					C = atLower ? q - lower : upper - q;
					sign = atLower ? 1.f : -1.f;
					on = C <= t.limitGap ? 1 : 0;
					inverse = row[1];
					accumulated = row[0];
					length = (int)row[3];
					chainAt = type.limitChains + type.numLimits + 1 + t.pool[type.limitChains + k];
				}
				const int m = min(G, count - base);
				if (t.chainStride <= G)
				{
					//	kAhead rows' Z and degrees of freedom loaded at once, a lane per chain entry (their headers came
					//	above): one wait on memory for them, not a chain of loads per row (each row's impulse needs the
					//	one before it). The same arithmetic as the loop below.
					constexpr int kAhead = 8;
					for (int first = 0; first < m; first += kAhead)
					{
						float z[kAhead];
						int dof[kAhead];
#pragma unroll
						for (int a = 0; a < kAhead; ++a)
						{
							const int i = min(first + a, m - 1);
							const int len = __shfl_sync(mask, length, i, G);
							const int at = __shfl_sync(mask, chainAt, i, G);
							const bool mine = first + a < m && lane < len;
							z[a] = mine ? rows[(size_t)(base + i) * F + 4 + lane] : 0.f;
							dof[a] = mine ? t.pool[at + lane] : -1;
						}
#pragma unroll
						for (int a = 0; a < kAhead; ++a)
						{
							const int i = first + a;
							if (i >= m || !__shfl_sync(mask, on, i, G))
								continue;
							const float v = warpSum<G>(dof[a] >= 0 ? z[a] * u[dof[a]] : 0.f);
							const float si = __shfl_sync(mask, sign, i, G);
							const float Ci = __shfl_sync(mask, C, i, G);
							const float old = __shfl_sync(mask, accumulated, i, G);
							const float target = Ci >= 0.f ? -Ci * p.invH
														   : PassType == pgsmanifold::PASS_RELAX ? 0.f
																								 : -t.limitErp * Ci * p.invH;
							const float value = fmaxf(old + __shfl_sync(mask, inverse, i, G) * (target - si * v), 0.f);
							const float delta = (value - old) * si;
							__syncwarp(mask);
							if (dof[a] >= 0)
								u[dof[a]] += z[a] * delta;
							__syncwarp(mask);
							if (lane == i)
								accumulated = value;
						}
					}
					if (on)
						rows[(size_t)j * F] = accumulated;
					continue;
				}
				for (int i = 0; i < m; ++i)
				{
					if (!__shfl_sync(mask, on, i, G))
						continue;
					const float* row = rows + (size_t)(base + i) * F;
					const int length = (int)row[3];
					//	(the row's chain: Type::limitChains of its limit)
					const int* chain =
						t.pool + type.limitChains + type.numLimits + 1 + t.pool[type.limitChains + (int)row[2]];
					float v = 0.f;
					for (int c = lane; c < length; c += G)
						v += row[4 + c] * u[chain[c]];
					v = warpSum<G>(v);
					const float si = __shfl_sync(mask, sign, i, G);
					const float Ci = __shfl_sync(mask, C, i, G);
					const float old = __shfl_sync(mask, accumulated, i, G);
					const float target = Ci >= 0.f ? -Ci * p.invH
												   : PassType == pgsmanifold::PASS_RELAX ? 0.f
																						 : -t.limitErp * Ci * p.invH;
					const float value = fmaxf(old + __shfl_sync(mask, inverse, i, G) * (target - si * v), 0.f);
					const float delta = (value - old) * si;
					__syncwarp(mask);
					for (int c = lane; c < length; c += G)
						u[chain[c]] += row[4 + c] * delta;
					__syncwarp(mask);
					if (lane == i)
						accumulated = value;
				}
				if (on)
					rows[(size_t)j * F] = accumulated;
			}
		}
	}
}

//	Whether a robot has joint limit rows to solve this step (solveLimits: limitRowsKernel found some near an end).
__device__ __forceinline__ bool hasLimits(const Tables& t, int instance, const Instance& r)
{
	return t.limitRowsOn && r.robot < 0 && t.limitCounts[instance] > 0;
}

//	The sweeps over a robot's coupling constraints in a push or relax pass (they share their partner, a gripper's
//	driver, so that one sweep leaves each a little off).
constexpr int kCouplingSweeps = 4;

//	Whether an instance is a robot whose model has coupling constraints (its type says so: no load of the robot's
//	tables for the others).
__device__ __forceinline__ bool hasCouplings(const Tables& t, const Instance& r)
{
	return t.types[r.type].numCouplings > 0;
}

//	A robot's coupling constraints (b4_RobotDynamicsCUDA.h), by the group of its robot, on the joint velocities qd
//	(shared, stride 1), C = q_f - m q_p - o with the rows of couplingRowsKernel: the accumulated impulses in the
//	warm start; a constraint with a stiffness k > 0 (finite) its implicit spring and damper in the push and relax
//	passes (ERP h k / (h k + d), CFM 1 / (h (h k + d)), through the row's effective mass); a rigid one (k <= 0) soft
//	in the push passes - Box2D's soft step at a quarter of the sub-step rate, damping ratio 1 - and rigid without
//	bias in the relax passes. The positions are the robot's of the pass (the sub-step's start in the push passes,
//	its end in the relax passes).
template <int PassType, int G = 32>
__device__ void solveCouplings(const Tables& t, const Instance& r, float* qd, int lane, const Params& p)
{
	if (PassType == pgsmanifold::PASS_RESTITUTION || r.robot < 0)
		return;
	const robot::Robot rb = t.robot.robots[r.robot];
	const robot::Model m = t.robot.models[rb.model];
	if (m.numCouplings <= 0)
		return;
	const robot::Body* bodies = t.robot.bodies + m.firstBody;
	const int n = m.numDofs, baseDofs = m.floating ? 6 : 0, stride = robot::couplingFloats(n);
	//	(a rigid constraint's push: makeSoft(0.25 / h, 1, h))
	const float omegaH = 0.5f * 3.14159265f, a1 = 2.f + omegaH, a2 = omegaH * a1, a3 = 1.f / (1.f + a2);
	const float rigidBias = omegaH / a1 * p.invH, rigidMassScale = a2 * a3, rigidImpulseScale = a3;
	const int sweeps = PassType == pgsmanifold::PASS_WARM_START ? 1 : kCouplingSweeps;
	for (int sweep = 0; sweep < sweeps; ++sweep)
	{
		for (int c = 0; c < m.numCouplings; ++c)
		{
			const int f = t.robot.pool[m.couplings + c];
			const int partner = bodies[f].coupled;
			const b4_cuFloat4 coupling = bodies[f].coupling;
			float* row = rb.coupling + (size_t)c * stride;
			const float old = row[n + 1];
			float delta = old;
			if (PassType != pgsmanifold::PASS_WARM_START)
			{
				const float mass = row[n];
				const float v = qd[baseDofs + f - 1] - coupling.x * qd[baseDofs + partner - 1];
				const float error =
					rb.q[bodies[f].positionIndex] - coupling.x * rb.q[bodies[partner].positionIndex] - coupling.y;
				const float k = bodies[f].inertia.w, d = bodies[f].inertiaOff.w;
				float bias = 0.f, massScale = 1.f, impulseScale = 0.f;
				if (k > 0.f && k <= FLT_MAX)
				{
					const float gamma = 1.f / (p.h * (d + p.h * k));  // CFM / h
					massScale = 1.f / (1.f + mass * gamma);
					impulseScale = mass * gamma * massScale;
					bias = k / (d + p.h * k) * error;
				}
				else if (PassType == pgsmanifold::PASS_PUSH)
				{
					bias = rigidBias * error;
					massScale = rigidMassScale;
					impulseScale = rigidImpulseScale;
				}
				delta = -massScale * mass * (v + bias) - impulseScale * old;
			}
			for (int i = lane; i < n; i += G)
				qd[i] += row[i] * delta;
			__syncwarp(groupMask<G>());
			if (PassType != pgsmanifold::PASS_WARM_START && lane == 0)
				row[n + 1] = old + delta;
			__syncwarp(groupMask<G>());
		}
	}
}

//	A robot's loop closures (robot::Loop), by the group of its robot, on the joint velocities qd (shared, stride 1),
//	all rows at once with the factored block of loopRowsKernel - an exact projection, as Gauss's principle gives
//	the tree's motion under the loops, so that a load the tree alone would turn into a large speed of a light link
//	(a servo's horn, clamped at its effort limit) is taken out whole, which one sweep of rows by rows does not. The
//	accumulated impulses in the warm start; rigid in velocity in every pass, the impulses dl = A^-1 (-(J qd + bias)),
//	with the Baumgarte bias kLoopErp / h of the position error of the links' poses now (the sub-step's start) in the
//	push passes and none in the relax passes. Rows left out at loopRowsKernel get no impulse.
template <int PassType, int G = 32>
__device__ void solveLoops(const Tables& t, const Instance& r, float* qd, int lane, const Params& p)
{
	if (PassType == pgsmanifold::PASS_RESTITUTION || r.robot < 0)
		return;
	const robot::Robot rb = t.robot.robots[r.robot];
	const robot::Model m = t.robot.models[rb.model];
	if (m.numLoops <= 0)
		return;
	const int n = m.numDofs, stride = robot::loopRowFloats(n), R = m.numLoopRows;
	float* rows = rb.loop;
	const float* L = rows + (size_t)R * stride;
	float* x = rows + (size_t)R * stride + (size_t)R * R;  // (scratch: the right-hand side, then the impulses)
	const float* active = x + R;
	if (PassType == pgsmanifold::PASS_WARM_START)
	{
		for (int k = lane; k < n; k += G)
		{
			float s = 0.f;
			for (int i = 0; i < R; ++i)
				if (active[i] != 0.f)
					s += rows[(size_t)i * stride + n + k] * rows[(size_t)i * stride + 2 * n + 1];
			qd[k] += s;
		}
		__syncwarp(groupMask<G>());
		return;
	}
	//	(rigid in velocity in every pass - a soft step would leave part of a large speed of a light link to the
	//	positions - with the position error's Baumgarte bias in the push passes)
	const bool push = PassType == pgsmanifold::PASS_PUSH;
	const float bias = push ? kLoopErp * p.invH : 0.f;
	const float massScale = 1.f, impulseScale = 0.f;
	//	the right-hand side, a lane per row: -(J qd + bias C)
	for (int i = lane; i < R; i += G)
	{
		float b = 0.f;
		if (active[i] != 0.f)
		{
			const float* Ji = rows + (size_t)i * stride;
			float v = 0.f;
			for (int k = 0; k < n; ++k)
				v += Ji[k] * qd[k];
			float error = 0.f;
			if (push)
			{
				//	(the row's loop and its row in it)
				int c = 0, k = i;
				while (c < m.numLoops && k >= t.robot.loops[m.firstLoop + c].numRows)
					k -= t.robot.loops[m.firstLoop + c++].numRows;
				const LoopFrame f = loopFrame(r, t.robot.loops[m.firstLoop + c]);
				float3 direction;
				bool twist;
				loopRow(f, k, direction, twist, error);
			}
			b = -(v + bias * error);
		}
		x[i] = b;
	}
	__syncwarp(groupMask<G>());
	//	L L^T y = b, then the impulses (one lane: R^2 multiply-adds)
	if (lane == 0)
	{
		for (int i = 0; i < R; ++i)
		{
			float s = x[i];
			for (int k = 0; k < i; ++k)
				s -= L[(size_t)i * R + k] * x[k];
			x[i] = s / L[(size_t)i * R + i];
		}
		for (int i = R - 1; i >= 0; --i)
		{
			float s = x[i];
			for (int k = i + 1; k < R; ++k)
				s -= L[(size_t)k * R + i] * x[k];
			x[i] = s / L[(size_t)i * R + i];
		}
		for (int i = 0; i < R; ++i)
			x[i] = active[i] != 0.f
					   ? massScale * x[i] - impulseScale * rows[(size_t)i * stride + 2 * n + 1]
					   : 0.f;
	}
	__syncwarp(groupMask<G>());
	for (int k = lane; k < n; k += G)
	{
		float s = 0.f;
		for (int i = 0; i < R; ++i)
			s += rows[(size_t)i * stride + n + k] * x[i];
		qd[k] += s;
	}
	for (int i = lane; i < R; i += G)
		rows[(size_t)i * stride + 2 * n + 1] += x[i];
	__syncwarp(groupMask<G>());
}

//	One robot's manifolds (and pick, and coupling constraints), by a whole warp, with qd in registers (P > 0,
//	see RobotSide) or in shared memory.
template <int PassType, int P, int G = 32>
__device__ __forceinline__ void solveRobot(const Tables& t, int instance, const SolveRecord* records,
										   const int* sideDofs, const int* rangeStart, const int* rangeEnd,
										   const float* rows, ContactConstraint* constraints, const BodyMass* masses,
										   BodyState* states, const Params& p, float* qd, int lane, float4* cache)
{
	const Instance r = t.instances[instance];
	const int start = rangeStart[instance], end = rangeEnd[instance];
	const bool picked = instance == t.pick.instance;
	if (start >= end && !picked && !hasCouplings(t, r) && !hasLimits(t, instance, r))
		return;
	const int n = t.types[r.type].numDofs;
	float regs[P > 0 ? P : 1];
	if (P > 0)
	{
#pragma unroll
		for (int j = 0; j < (P > 0 ? P : 1); ++j)
		{
			const int k = lane + G * j;
			regs[j] = k < n ? r.qd[k * r.stride] : 0.f;
		}
	}
	else
	{
		for (int k = lane; k < n; k += G)
			qd[k] = r.qd[k * r.stride];
		__syncwarp(groupMask<G>());
	}
	//	The constraints, copied a manifold ahead into the two halves of the group's cache (copyConstraint): the
	//	next one's while one is solved. (ahead: the constraint after next, read a manifold early.)
	SolveRecord next = start < end ? records[start] : SolveRecord{};
	int ahead = start + 1 < end ? records[start + 1].constraint : -1;
	if (start < end)
		copyConstraint<G>(cache, &constraints[next.constraint], lane);
	__pipeline_commit();
	for (int j = start; j < end; ++j)
	{
		const SolveRecord record = next;
		if (j + 1 < end)
			next = records[j + 1];
		if (ahead >= 0)
			copyConstraint<G>(cache + ((j + 1 - start) & 1) * kConstraintVecs, &constraints[ahead], lane);
		__pipeline_commit();
		ahead = j + 2 < end ? records[j + 2].constraint : -1;
		__pipeline_wait_prior(1);
		__syncwarp(groupMask<G>());
		const ContactConstraint* cached =
			reinterpret_cast<const ContactConstraint*>(cache + ((j - start) & 1) * kConstraintVecs);
		solveRobotManifold<PassType, P, G>(t, record, sideDofs, instance, qd, rows, &constraints[record.constraint],
										masses, states, p, lane, regs, cached);
	}
	if (P > 0)
	{
		//	(the pick and the write back below read qd from shared memory)
#pragma unroll
		for (int j = 0; j < (P > 0 ? P : 1); ++j)
		{
			const int k = lane + G * j;
			if (k < n)
				qd[k] = regs[j];
		}
		__syncwarp(groupMask<G>());
	}
	if (hasCouplings(t, r))
	{
		solveCouplings<PassType, G>(t, r, qd, lane, p);
		solveLoops<PassType, G>(t, r, qd, lane, p);
	}
	solveLimits<PassType, G>(t, instance, r, qd, lane, p);
	if (picked)
		solvePick<PassType, G>(t, r, qd, lane);
	for (int k = lane; k < n; k += G)
		r.qd[k * r.stride] = qd[k];
	__syncwarp(groupMask<G>());
}

//	A pass over a robot's manifolds and joint limit rows in factor coordinates (Tables::factorRows), on its u
//	(shared, stride 1): solveRobot's loop over its records, its sides' rows as Z (solveRobotManifold's Factor), then
//	solveLimitsFactor. No owner registers: u is in shared memory, as an impulse touches its chain's entries only.
template <int PassType, int P, int G>
__device__ void solveFactorPass(const Tables& t, int instance, const Instance& r, const SolveRecord* records,
								const int* sideDofs, int start, int end, const float* rows, ContactConstraint* constraints,
								const BodyMass* masses, BodyState* states, const Params& p, float* u, int lane,
								float4* cache)
{
	float regs[P > 0 ? P : 1];
#pragma unroll
	for (int j = 0; j < (P > 0 ? P : 1); ++j)
		regs[j] = 0.f;
	SolveRecord next = start < end ? records[start] : SolveRecord{};
	int ahead = start + 1 < end ? records[start + 1].constraint : -1;
	if (start < end)
		copyConstraint<G>(cache, &constraints[next.constraint], lane);
	__pipeline_commit();
	for (int j = start; j < end; ++j)
	{
		const SolveRecord record = next;
		if (j + 1 < end)
			next = records[j + 1];
		if (ahead >= 0)
			copyConstraint<G>(cache + ((j + 1 - start) & 1) * kConstraintVecs, &constraints[ahead], lane);
		__pipeline_commit();
		ahead = j + 2 < end ? records[j + 2].constraint : -1;
		__pipeline_wait_prior(1);
		__syncwarp(groupMask<G>());
		const ContactConstraint* cached =
			reinterpret_cast<const ContactConstraint*>(cache + ((j - start) & 1) * kConstraintVecs);
		solveRobotManifold<PassType, P, G, true>(t, record, sideDofs, instance, u, rows, &constraints[record.constraint],
												 masses, states, p, lane, regs, cached);
	}
	solveLimitsFactor<PassType, G>(t, instance, r, u, lane, p);
}

//	A robot in factor coordinates (Tables::factorRows) by its group of G lanes: u = D^1/2 L qd from its qd, the
//	passes (the warm start and Tables::fusedPushes push passes, or the relax pass) on u, then qd += L^-1 D^-1/2
//	(u - u0), the change of u, a level of the tree at a time (a robot without impulses keeps its qd, bit for bit).
//	shared: u and u0 (maxDofs each), then the robot's factor (maxFactor, from Tables::factorsT).
template <int P, int G>
__device__ void solveFactorRobot(const Tables& t, int instance, const Instance& r, const SolveRecord* records,
								 const int* sideDofs, const int* rangeStart, const int* rangeEnd, const float* rows,
								 ContactConstraint* constraints, const BodyMass* masses, BodyState* states,
								 const Params& p, float* shared, int lane, float4* cache, bool relax)
{
	const int start = rangeStart[instance], end = rangeEnd[instance];
	if (start >= end && !hasLimits(t, instance, r))
		return;
	const Type type = t.types[r.type];
	const int n = type.numDofs;
	const unsigned mask = groupMask<G>();
	const int* parent = t.pool + type.parent;
	const int* factorIndex = t.pool + type.factorIndex;
	float* u = shared;
	float* u0 = shared + t.maxDofs;
	float* factor = shared + 2 * t.maxDofs;
	const float* f0 = t.factorsT + (size_t)instance * t.maxFactor;
	for (int f = lane; f < type.factorSize; f += G)
		factor[f] = f0[f];
	for (int k = lane; k < n; k += G)
		u0[k] = r.qd[(size_t)k * r.stride];
	__syncwarp(mask);
	//	u = D^1/2 L qd: a lane per degree of freedom, from its ancestors' qd
	for (int i = lane; i < n; i += G)
	{
		float v = u0[i];
		int o = factorIndex[i] + 1;
		for (int j = parent[i]; j >= 0; j = parent[j], ++o)
			v += factor[o] * u0[j];
		u[i] = sqrtf(factor[factorIndex[i]]) * v;
	}
	__syncwarp(mask);
	for (int i = lane; i < n; i += G)
		u0[i] = u[i];
	__syncwarp(mask);
	if (relax)
		solveFactorPass<pgsmanifold::PASS_RELAX, P, G>(t, instance, r, records, sideDofs, start, end, rows, constraints,
													   masses, states, p, u, lane, cache);
	else
	{
		solveFactorPass<pgsmanifold::PASS_WARM_START, P, G>(t, instance, r, records, sideDofs, start, end, rows,
															constraints, masses, states, p, u, lane, cache);
		for (int i = 0; i < t.fusedPushes; ++i)
			solveFactorPass<pgsmanifold::PASS_PUSH, P, G>(t, instance, r, records, sideDofs, start, end, rows,
														  constraints, masses, states, p, u, lane, cache);
	}
	//	x = L^-1 D^-1/2 (u - u0) in u0, ancestors first, then qd += x
	for (int i = lane; i < n; i += G)
		u0[i] = (u[i] - u0[i]) / sqrtf(factor[factorIndex[i]]);
	__syncwarp(mask);
	const int* levels = t.pool + type.levels;
	const int* levelStart = t.pool + type.levelStart;
	for (int level = 1; level < type.numLevels; ++level)
	{
		const int first = levelStart[level], count = levelStart[level + 1] - first;
		for (int item = lane; item < count; item += G)
		{
			const int i = levels[first + item];
			float xi = u0[i];
			int o = factorIndex[i] + 1;
			for (int j = parent[i]; j >= 0; j = parent[j], ++o)
				xi -= factor[o] * u0[j];
			u0[i] = xi;
		}
		__syncwarp(mask);
	}
	for (int k = lane; k < n; k += G)
		r.qd[(size_t)k * r.stride] += u0[k];
	__syncwarp(mask);
}

//	The robots of a colour (their fixed colour, or with t.colours this step's), a
//	group of G lanes each: a warp, or with G = 16 half of one.
template <int PassType, int P, int G = 32>
__global__ __launch_bounds__(kWarpsPerBlock * 32, 12 / kWarpsPerBlock) void solvePassKernel(Tables t, const SolveRecord* records,
																		const int* sideDofs,
																		const int* rangeStart, const int* rangeEnd,
																		const float* rows, ContactConstraint* constraints,
																		const BodyMass* masses, BodyState* states,
																		int colour, Params p)
{
	B4_DYNAMIC_SHARED(float, sharedQd);
	const int group = threadIdx.x / G;  // the block's robot
	__shared__ float4 constraintCache[kWarpsPerBlock * (32 / G)][2 * kConstraintVecs];
	const int lane = threadIdx.x & (G - 1);
	const int instance = blockIdx.x * kWarpsPerBlock * (32 / G) + group;
	if (instance >= t.numInstances)
		return;
	//	(the robots that share nothing that moves took their warm start and push passes in solveIsolatedKernel)
	if (PassType != pgsmanifold::PASS_RELAX && PassType != pgsmanifold::PASS_RESTITUTION && t.fusedPushes > 0 &&
		!t.coupled[instance])
		return;
	//	(and those in factor coordinates their relax pass too)
	if (PassType == pgsmanifold::PASS_RELAX && t.factorRows && !t.coupled[instance] &&
		factorRowsOf(t, instance, t.instances[instance]))
		return;
	const int c = t.colours ? t.colours[instance] : t.instances[instance].colour;
	if (c != colour)
		return;
	if constexpr (PassType == pgsmanifold::PASS_WARM_PUSH)
	{
		//	exactly the two launches' work for this robot, one after the other (the
		//	robots of a colour share no manifold); the push finds the rows in L2
		solveRobot<pgsmanifold::PASS_WARM_START, P, G>(t, instance, records, sideDofs, rangeStart, rangeEnd, rows,
													 constraints, masses, states, p, sharedQd + group * t.maxDofs, lane, constraintCache[group]);
		solveRobot<pgsmanifold::PASS_PUSH, P, G>(t, instance, records, sideDofs, rangeStart, rangeEnd, rows, constraints,
											   masses, states, p, sharedQd + group * t.maxDofs, lane, constraintCache[group]);
	}
	else
		solveRobot<PassType, P, G>(t, instance, records, sideDofs, rangeStart, rangeEnd, rows, constraints, masses,
								states, p, sharedQd + group * t.maxDofs, lane, constraintCache[group]);
}

//	The robots that share no manifold with anything that moves but themselves (Tables::coupled 0): the warm start
//	and Tables::fusedPushes push passes, a robot's one after the other in one launch, a group of G lanes each as
//	solvePassKernel's. Their rows come from memory in the first pass and from L2 in the others (each pass's launch
//	read them all from memory again: some 10 KB a humanoid, with 15 limit rows and 6 manifolds). Those in factor
//	coordinates (Tables::factorRows) take solveFactorRobot, and with relax their relax pass too (the others' relax
//	is solvePassKernel's). shared per robot: isolatedFloats(t).
template <int P, int G = 32>
__global__ __launch_bounds__(kWarpsPerBlock * 32, 12 / kWarpsPerBlock) void solveIsolatedKernel(
	Tables t, const SolveRecord* records, const int* sideDofs, const int* rangeStart, const int* rangeEnd,
	const float* rows, ContactConstraint* constraints, const BodyMass* masses, BodyState* states, Params p, int relax)
{
	B4_DYNAMIC_SHARED(float, shared);
	const int group = threadIdx.x / G;  // the block's robot
	__shared__ float4 constraintCache[kWarpsPerBlock * (32 / G)][2 * kConstraintVecs];
	const int lane = threadIdx.x & (G - 1);
	const int instance = blockIdx.x * kWarpsPerBlock * (32 / G) + group;
	if (instance >= t.numInstances || t.coupled[instance])
		return;
	float* mine = shared + group * (t.factorRows ? 2 * t.maxDofs + t.maxFactor : t.maxDofs);
	const Instance r = t.instances[instance];
	if (factorRowsOf(t, instance, r))
	{
		//	(in this kernel, not one of their own with fewer registers: more robots an SM then share its L1, and
		//	each robot's rows, limit rows and constraints, some 8 KB read five times a step, fall out of it - 65,536
		//	humanoids: 64 registers 9.6 ms a step, 168 here 8.9)
		solveFactorRobot<P, G>(t, instance, r, records, sideDofs, rangeStart, rangeEnd, rows, constraints, masses,
							   states, p, mine, lane, constraintCache[group], relax != 0);
		return;
	}
	if (relax)
		return;
	solveRobot<pgsmanifold::PASS_WARM_START, P, G>(t, instance, records, sideDofs, rangeStart, rangeEnd, rows,
												 constraints, masses, states, p, mine, lane, constraintCache[group]);
	for (int i = 0; i < t.fusedPushes; ++i)
		solveRobot<pgsmanifold::PASS_PUSH, P, G>(t, instance, records, sideDofs, rangeStart, rangeEnd, rows,
											   constraints, masses, states, p, mine, lane, constraintCache[group]);
}

//	The robots of the serial list (colourRobots), one after the other by one warp.
template <int PassType, int P>
__global__ __launch_bounds__(32) void solveSerialKernel(Tables t, const SolveRecord* records, const int* sideDofs,
														 const int* rangeStart, const int* rangeEnd, const float* rows,
														 ContactConstraint* constraints, const BodyMass* masses,
														 BodyState* states, const int* serial, const int* stats,
														 Params p)
{
	B4_DYNAMIC_SHARED(float, sharedQd);
	const int lane = threadIdx.x & 31;
	const int count = stats[1];
	__shared__ float4 constraintCache[2 * kConstraintVecs];
	for (int i = 0; i < count; ++i)
	{
		//	(a robot on the serial list shares a manifold with another; for safety, as solvePassKernel)
		if (PassType != pgsmanifold::PASS_RELAX && PassType != pgsmanifold::PASS_RESTITUTION && t.fusedPushes > 0 &&
			!t.coupled[serial[i]])
			continue;
		solveRobot<PassType, P>(t, serial[i], records, sideDofs, rangeStart, rangeEnd, rows, constraints, masses,
								states, p, sharedQd, lane, constraintCache);
	}
}

#ifdef B4_CPU
//	The CPU engine's robot passes: solveRobot's math by one thread, a robot's chains and degrees of freedom in
//	plain loops instead of a warp's lanes (on the CPU a warp's collectives are fiber switches: a sum of a row is 32
//	lanes times five shuffles). The same rows, in the same order; the sums of a row in the chain's order instead of
//	a butterfly's. set_cpu_options(robots="kernels") runs the kernels.
namespace serialsolve
{
struct Side
{
	float* qd;  // the owner's copy (stride 1), else the robot's array
	int stride;
	float* push;  // a split push's velocities of the robot (stride 1), or null
	int n;
	const int* dofs;  // the chain's degrees of freedom, chainStride of them, -1 past the chain
	int chainLength;
	const float* J;  // row r at J + r * chainStride
	const float* W;  // row r at W + r * maxDofs
	int chainStride, maxDofs;
};

struct Bodies
{
	bool robot[2];
	Side side[2];
	float m[2];
	Mat3 inertia[2];
	float3 v[2], w[2], dp[2], vp[2], wp[2];
	Quat dq[2];
};

inline float rowVelocity(const Side& s, int row)
{
	const float* J = s.J + row * s.chainStride;
	float v = 0.f;
	for (int l = 0; l < s.chainLength; ++l)
		v += J[l] * s.qd[s.dofs[l] * s.stride];
	return v;
}

inline void applyRow(const Side& s, int row, float impulse)
{
	const float* W = s.W + row * s.maxDofs;
	if (s.stride == 1)
		for (int k = 0; k < s.n; ++k)
			s.qd[k] += W[k] * impulse;
	else
		for (int k = 0; k < s.n; ++k)
			s.qd[k * s.stride] += W[k] * impulse;
}

inline float rowPushVelocity(const Side& s, int row)
{
	if (!s.push)
		return 0.f;
	const float* J = s.J + row * s.chainStride;
	float v = 0.f;
	for (int l = 0; l < s.chainLength; ++l)
		v += J[l] * s.push[s.dofs[l]];
	return v;
}

inline void applyPushRow(const Side& s, int row, float impulse)
{
	if (!s.push)
		return;
	const float* W = s.W + row * s.maxDofs;
	for (int k = 0; k < s.n; ++k)
		s.push[k] += W[k] * impulse;
}

inline float linearVelocity(const Bodies& b, int row, float3 direction, float3 rA, float3 rB)
{
	float vn = 0.f;
	for (int s = 0; s < 2; ++s)
		vn += b.robot[s] ? rowVelocity(b.side[s], row)
						 : (s ? 1.f : -1.f) * dot(direction, b.v[s] + cross(b.w[s], s ? rB : rA));
	return vn;
}

inline void applyLinear(Bodies& b, int row, float3 direction, float3 rA, float3 rB, float impulse)
{
	for (int s = 0; s < 2; ++s)
	{
		if (b.robot[s])
			applyRow(b.side[s], row, impulse);
		else if (b.m[s] != 0.f)
		{
			const float3 P_ = ((s ? 1.f : -1.f) * impulse) * direction;
			b.v[s] = b.v[s] + b.m[s] * P_;
			b.w[s] = b.w[s] + mul(b.inertia[s], cross(s ? rB : rA, P_));
		}
	}
}

inline float linearPushVelocity(const Bodies& b, int row, float3 direction, float3 rA, float3 rB)
{
	float vn = 0.f;
	for (int s = 0; s < 2; ++s)
		vn += b.robot[s] ? rowPushVelocity(b.side[s], row)
						 : (s ? 1.f : -1.f) * dot(direction, b.vp[s] + cross(b.wp[s], s ? rB : rA));
	return vn;
}

inline void applyPush(Bodies& b, int row, float3 direction, float3 rA, float3 rB, float impulse)
{
	for (int s = 0; s < 2; ++s)
	{
		if (b.robot[s])
			applyPushRow(b.side[s], row, impulse);
		else if (b.m[s] != 0.f)
		{
			const float3 P_ = ((s ? 1.f : -1.f) * impulse) * direction;
			b.vp[s] = b.vp[s] + b.m[s] * P_;
			b.wp[s] = b.wp[s] + mul(b.inertia[s], cross(s ? rB : rA, P_));
		}
	}
}

inline float twistVelocity(const Bodies& b, float3 normal)
{
	float v = 0.f;
	for (int s = 0; s < 2; ++s)
		v += b.robot[s] ? rowVelocity(b.side[s], kRowTwist) : (s ? 1.f : -1.f) * dot(normal, b.w[s]);
	return v;
}

inline void applyTwist(Bodies& b, float3 normal, float impulse)
{
	for (int s = 0; s < 2; ++s)
	{
		if (b.robot[s])
			applyRow(b.side[s], kRowTwist, impulse);
		else if (b.m[s] != 0.f)
			b.w[s] = b.w[s] + mul(b.inertia[s], ((s ? 1.f : -1.f) * impulse) * normal);
	}
}

//	solveFriction's
inline void solveFriction(const ContactConstraint* c, Impulses& acc, Bodies& b, float3 normal, float friction,
						  float totalNormalImpulse, float totalTwistLimit, const Softness* anchorSoftness = nullptr,
						  float slip1 = 0.f, float slip2 = 0.f, float twist = 0.f)
{
	const bool anchor = anchorSoftness != nullptr;
	const float anchorRate = anchor ? anchorSoftness->biasRate : 0.f;
	const float anchorLeak = anchor ? anchorSoftness->impulseScale : 0.f;
	{
		const float twistSpeed = twistVelocity(b, normal);
		const float maxImpulse = friction * totalTwistLimit;
		float delta = -c->tangent2.w * twistSpeed;
		const float old = acc.twist;
		float pull = 0.f;
		if (anchor)
		{
			pull = -c->tangent2.w * anchorRate * twist - anchorLeak * acc.anchorImpulse.z;
			delta += pull;
		}
		acc.twist = fminf(fmaxf(old + delta, -maxImpulse), maxImpulse);
		if (anchor)
		{
			acc.anchorImpulse.z += pull;
			if (acc.twist != old + delta)
			{
				const float scale = acc.twist / (old + delta);
				acc.anchorImpulse.z *= scale;
				acc.anchor.z -= (1.f - scale) * twist;
			}
		}
		delta = acc.twist - old;
		applyTwist(b, normal, delta);
	}
	{
		const float3 t1 = v3(c->tangent1), t2 = v3(c->tangent2);
		const float3 rA = v3(c->centerA), rB = v3(c->centerB);
		const float vt1 = linearVelocity(b, kRowTangent1, t1, rA, rB);
		const float vt2 = linearVelocity(b, kRowTangent2, t2, rA, rB);
		const b4_cuFloat4 K = c->tangentMass;
		float n1 = acc.t1 - (K.x * vt1 + K.y * vt2);
		float n2 = acc.t2 - (K.y * vt1 + K.z * vt2);
		if (anchor)
		{
			const float pull1 = -anchorRate * (K.x * slip1 + K.y * slip2) - anchorLeak * acc.anchorImpulse.x;
			const float pull2 = -anchorRate * (K.y * slip1 + K.z * slip2) - anchorLeak * acc.anchorImpulse.y;
			n1 += pull1;
			n2 += pull2;
			acc.anchorImpulse.x += pull1;
			acc.anchorImpulse.y += pull2;
		}
		const float maxImpulse = friction * totalNormalImpulse;
		if (pgsmanifold::frictionHasAniso(c->friction.z))
		{
			const float oldN1 = n1, oldN2 = n2;
			const float limit1 = maxImpulse * pgsmanifold::frictionAnisoRatio(c->friction.z);
			pgsmanifold::frictionInEllipse(n1, n2, K.x, K.y, K.z, limit1, maxImpulse);
			if (anchor && (n1 != oldN1 || n2 != oldN2))
			{
				const float s1 = fabsf(oldN1) > 1e-12f ? fminf(fmaxf(n1 / oldN1, 0.f), 1.f) : 1.f;
				const float s2 = fabsf(oldN2) > 1e-12f ? fminf(fmaxf(n2 / oldN2, 0.f), 1.f) : 1.f;
				acc.anchorImpulse.x *= s1;
				acc.anchorImpulse.y *= s2;
				acc.anchor.x -= (1.f - s1) * slip1;
				acc.anchor.y -= (1.f - s2) * slip2;
			}
		}
		else
		{
			const float lengthSquared = n1 * n1 + n2 * n2;
			if (lengthSquared > maxImpulse * maxImpulse)
			{
				const float scale = maxImpulse / sqrtf(lengthSquared);
				n1 *= scale;
				n2 *= scale;
				if (anchor)
				{
					acc.anchorImpulse.x *= scale;
					acc.anchorImpulse.y *= scale;
					acc.anchor.x -= (1.f - scale) * slip1;
					acc.anchor.y -= (1.f - scale) * slip2;
				}
			}
		}
		const float d1 = n1 - acc.t1, d2 = n2 - acc.t2;
		acc.t1 = n1;
		acc.t2 = n2;
		applyLinear(b, kRowTangent1, t1, rA, rB, d1);
		applyLinear(b, kRowTangent2, t2, rA, rB, d2);
	}
}

//	solveLoadedManifold's
template <int PassType>
void solveManifold(Bodies& b, ContactConstraint* c, const int (&bodies)[2], BodyState* states, const Params& p)
{
	const float3 normal = v3(c->normal);
	const float3 dp = b.dp[1] - b.dp[0];
	const int pointCount = c->pointCount;
	Impulses acc;
	acc.normal = c->normalImpulse;
	acc.total = c->totalNormalImpulse;
	b4_cuFloat4 pushImpulse = c->pushImpulse;
	acc.t1 = c->friction.x;
	acc.t2 = c->friction.y;
	acc.twist = c->centerA.w;
	acc.anchor = c->anchor;
	acc.anchorImpulse = c->anchorImpulse;

	if (PassType == pgsmanifold::PASS_WARM_START)
	{
		pushImpulse = b4_cuMakeFloat4(0.f, 0.f, 0.f, 0.f);
		for (int k = 0; k < 4 && k < pointCount; ++k)
			applyLinear(b, k, normal, v3(c->rA[k]), v3(c->rB[k]), get(acc.normal, k));
		applyLinear(b, kRowTangent1, v3(c->tangent1), v3(c->centerA), v3(c->centerB), acc.t1);
		applyLinear(b, kRowTangent2, v3(c->tangent2), v3(c->centerA), v3(c->centerB), acc.t2);
		applyTwist(b, normal, acc.twist);
	}
	else if (PassType == pgsmanifold::PASS_PUSH || PassType == pgsmanifold::PASS_RELAX)
	{
		const bool push = PassType == pgsmanifold::PASS_PUSH;
		const Softness soft = pgsmanifold::frictionIsStatic(c->friction.z) ? p.staticSoftness : p.contactSoftness;
		float totalNormalImpulse = 0.f;
		float totalTwistLimit = 0.f;
		for (int k = 0; k < 4 && k < pointCount; ++k)
		{
			const b4_cuFloat4 anchorA = c->rA[k], anchorB = c->rB[k];
			const float3 rA = v3(anchorA), rB = v3(anchorB);
			const float3 ds = dp + (rotate(b.dq[1], rB) - rotate(b.dq[0], rA));
			const float s = dot(ds, normal) + anchorA.w;
			float velocityBias = 0.f, massScale = 1.f, impulseScale = 0.f;
			if (s > 0.f)
				velocityBias = s * p.invH;
			else if (push && p.robotContactErp > 0.f)
				velocityBias = fmaxf(p.robotContactErp * p.invH * s, -p.contactSpeed);
			else if (push)
			{
				velocityBias = fmaxf(soft.massScale * soft.biasRate * s, -p.contactSpeed);
				massScale = soft.massScale;
				impulseScale = soft.impulseScale;
			}
			if (push && p.splitPush && s <= 0.f)
			{
				const float vnp = linearPushVelocity(b, k, normal, rA, rB);
				const float oldPush = get(pushImpulse, k);
				const float pushed = fmaxf(oldPush - anchorB.w * (vnp + velocityBias), 0.f);
				set(pushImpulse, k, pushed);
				applyPush(b, k, normal, rA, rB, pushed - oldPush);
				velocityBias = 0.f;
				massScale = 1.f;
				impulseScale = 0.f;
			}
			const float vn = linearVelocity(b, k, normal, rA, rB);
			const float old = get(acc.normal, k);
			float delta = -anchorB.w * (massScale * vn + velocityBias) - impulseScale * old;
			const float impulse = fmaxf(old + delta, 0.f);
			delta = impulse - old;
			set(acc.normal, k, impulse);
			if (!push && !p.deferNormalImpulseAccumulation)
				set(acc.total, k, get(acc.total, k) + impulse);
			totalNormalImpulse += impulse;
			totalTwistLimit += get(c->leverArm, k) * impulse;
			applyLinear(b, k, normal, rA, rB, delta);
		}
		if (push && p.frictionAnchors)
		{
			float twist;
			const float3 slip = anchorSlip(c, acc.anchor, dp, b.dq[0], b.dq[1], normal, twist);
			solveFriction(c, acc, b, normal, c->normal.w, totalNormalImpulse, totalTwistLimit, &soft,
						  dot(slip, v3(c->tangent1)), dot(slip, v3(c->tangent2)), twist);
		}
		else if (!push || p.pushPassFriction)
			solveFriction(c, acc, b, normal, c->normal.w, totalNormalImpulse, totalTwistLimit);
	}

	c->normalImpulse = acc.normal;
	c->totalNormalImpulse = acc.total;
	c->friction.x = acc.t1;
	c->friction.y = acc.t2;
	c->centerA.w = acc.twist;
	c->pushImpulse = pushImpulse;
	if (PassType == pgsmanifold::PASS_PUSH && p.frictionAnchors)
	{
		c->anchor = acc.anchor;
		c->anchorImpulse = acc.anchorImpulse;
	}
	for (int s = 0; s < 2; ++s)
	{
		if (!b.robot[s] && b.m[s] != 0.f)
		{
			states[bodies[s]].v = f4(b.v[s], 0.f);
			states[bodies[s]].w = f4(b.w[s], 0.f);
			if (p.splitPush && PassType == pgsmanifold::PASS_PUSH)
			{
				p.pushVelocities[2 * bodies[s]] = f4(b.vp[s], 0.f);
				p.pushVelocities[2 * bodies[s] + 1] = f4(b.wp[s], 0.f);
			}
		}
	}
}

//	solvePick's, on qd (stride 1)
template <int PassType>
void solvePick(const Tables& t, const Instance& r, float* qd)
{
	if (PassType == pgsmanifold::PASS_RESTITUTION)
		return;
	const Pick& pick = t.pick;
	const Type type = t.types[r.type];
	int chainLength;
	const int* chain = chainOf(t, type, pick.link, chainLength);
	const float3 error = pickPoint(t, r) - v3(pick.target);
	const float* mass = pick.rows + 3 * (t.chainStride + t.maxDofs);
	for (int a = 0; a < 3; ++a)
	{
		const float* J = pick.rows + a * (t.chainStride + t.maxDofs);
		const float* W = J + t.chainStride;
		const float old = pick.impulse[a];
		float delta = old;
		if (PassType != pgsmanifold::PASS_WARM_START)
		{
			float v = 0.f;
			for (int l = 0; l < chainLength; ++l)
				v += J[l] * qd[chain[l]];
			const float c = a == 0 ? error.x : a == 1 ? error.y : error.z;
			delta = PassType == pgsmanifold::PASS_PUSH
						? -pick.massScale * mass[a] * (v + pick.biasRate * c) - pick.impulseScale * old
						: -mass[a] * v;
			delta = fminf(fmaxf(old + delta, -pick.maxImpulse), pick.maxImpulse) - old;
		}
		for (int i = 0; i < type.numDofs; ++i)
			qd[i] += W[i] * delta;
		if (PassType != pgsmanifold::PASS_WARM_START)
			pick.impulse[a] = old + delta;
	}
}

//	solveCouplings', on qd (stride 1)
template <int PassType>
void solveCouplings(const Tables& t, const Instance& r, float* qd, const Params& p)
{
	if (PassType == pgsmanifold::PASS_RESTITUTION || r.robot < 0)
		return;
	const robot::Robot rb = t.robot.robots[r.robot];
	const robot::Model m = t.robot.models[rb.model];
	if (m.numCouplings <= 0)
		return;
	const robot::Body* bodies = t.robot.bodies + m.firstBody;
	const int n = m.numDofs, baseDofs = m.floating ? 6 : 0, stride = robot::couplingFloats(n);
	const float omegaH = 0.5f * 3.14159265f, a1 = 2.f + omegaH, a2 = omegaH * a1, a3 = 1.f / (1.f + a2);
	const float rigidBias = omegaH / a1 * p.invH, rigidMassScale = a2 * a3, rigidImpulseScale = a3;
	const int sweeps = PassType == pgsmanifold::PASS_WARM_START ? 1 : kCouplingSweeps;
	for (int sweep = 0; sweep < sweeps; ++sweep)
	{
		for (int c = 0; c < m.numCouplings; ++c)
		{
			const int f = t.robot.pool[m.couplings + c];
			const int partner = bodies[f].coupled;
			const b4_cuFloat4 coupling = bodies[f].coupling;
			float* row = rb.coupling + (size_t)c * stride;
			const float old = row[n + 1];
			float delta = old;
			if (PassType != pgsmanifold::PASS_WARM_START)
			{
				const float mass = row[n];
				const float v = qd[baseDofs + f - 1] - coupling.x * qd[baseDofs + partner - 1];
				const float error =
					rb.q[bodies[f].positionIndex] - coupling.x * rb.q[bodies[partner].positionIndex] - coupling.y;
				const float k = bodies[f].inertia.w, d = bodies[f].inertiaOff.w;
				float bias = 0.f, massScale = 1.f, impulseScale = 0.f;
				if (k > 0.f && k <= FLT_MAX)
				{
					const float gamma = 1.f / (p.h * (d + p.h * k));
					massScale = 1.f / (1.f + mass * gamma);
					impulseScale = mass * gamma * massScale;
					bias = k / (d + p.h * k) * error;
				}
				else if (PassType == pgsmanifold::PASS_PUSH)
				{
					bias = rigidBias * error;
					massScale = rigidMassScale;
					impulseScale = rigidImpulseScale;
				}
				delta = -massScale * mass * (v + bias) - impulseScale * old;
			}
			for (int i = 0; i < n; ++i)
				qd[i] += row[i] * delta;
			if (PassType != pgsmanifold::PASS_WARM_START)
				row[n + 1] = old + delta;
		}
	}
}

//	solveLoops', on qd (stride 1)
template <int PassType>
void solveLoops(const Tables& t, const Instance& r, float* qd, const Params& p)
{
	if (PassType == pgsmanifold::PASS_RESTITUTION || r.robot < 0)
		return;
	const robot::Robot rb = t.robot.robots[r.robot];
	const robot::Model m = t.robot.models[rb.model];
	if (m.numLoops <= 0)
		return;
	const int n = m.numDofs, stride = robot::loopRowFloats(n), R = m.numLoopRows;
	float* rows = rb.loop;
	const float* L = rows + (size_t)R * stride;
	float* x = rows + (size_t)R * stride + (size_t)R * R;
	const float* active = x + R;
	if (PassType == pgsmanifold::PASS_WARM_START)
	{
		for (int k = 0; k < n; ++k)
		{
			float s = 0.f;
			for (int i = 0; i < R; ++i)
				if (active[i] != 0.f)
					s += rows[(size_t)i * stride + n + k] * rows[(size_t)i * stride + 2 * n + 1];
			qd[k] += s;
		}
		return;
	}
	const bool push = PassType == pgsmanifold::PASS_PUSH;
	const float bias = push ? kLoopErp * p.invH : 0.f;
	for (int i = 0; i < R; ++i)
	{
		float b = 0.f;
		if (active[i] != 0.f)
		{
			const float* Ji = rows + (size_t)i * stride;
			float v = 0.f;
			for (int k = 0; k < n; ++k)
				v += Ji[k] * qd[k];
			float error = 0.f;
			if (push)
			{
				int c = 0, k = i;
				while (c < m.numLoops && k >= t.robot.loops[m.firstLoop + c].numRows)
					k -= t.robot.loops[m.firstLoop + c++].numRows;
				const LoopFrame f = loopFrame(r, t.robot.loops[m.firstLoop + c]);
				float3 direction;
				bool twist;
				loopRow(f, k, direction, twist, error);
			}
			b = -(v + bias * error);
		}
		x[i] = b;
	}
	for (int i = 0; i < R; ++i)
	{
		float s = x[i];
		for (int k = 0; k < i; ++k)
			s -= L[(size_t)i * R + k] * x[k];
		x[i] = s / L[(size_t)i * R + i];
	}
	for (int i = R - 1; i >= 0; --i)
	{
		float s = x[i];
		for (int k = i + 1; k < R; ++k)
			s -= L[(size_t)k * R + i] * x[k];
		x[i] = s / L[(size_t)i * R + i];
	}
	for (int i = 0; i < R; ++i)
		x[i] = active[i] != 0.f ? x[i] : 0.f;
	for (int k = 0; k < n; ++k)
	{
		float s = 0.f;
		for (int i = 0; i < R; ++i)
			s += rows[(size_t)i * stride + n + k] * x[i];
		qd[k] += s;
	}
	for (int i = 0; i < R; ++i)
		rows[(size_t)i * stride + 2 * n + 1] += x[i];
}

inline void loadSide(Side& s, const Tables& t, const float* rows, const int* sideDofs, int sideIndex, int instance,
					 int numDofs, int owner, float* ownerQd)
{
	const Instance r = t.instances[instance];
	s.push = r.robot >= 0 ? t.robot.robots[r.robot].push : nullptr;
	if (instance == owner)
	{
		s.qd = ownerQd;
		s.stride = 1;
	}
	else
	{
		s.qd = r.qd;
		s.stride = r.stride;
	}
	s.n = numDofs;
	s.dofs = sideDofs + (size_t)sideIndex * t.chainStride;
	int length = 0;
	while (length < t.chainStride && s.dofs[length] >= 0)
		++length;
	s.chainLength = length;
	s.J = rows + (size_t)sideIndex * t.rowStride;
	s.W = s.J + kRows * t.chainStride;
	s.chainStride = t.chainStride;
	s.maxDofs = t.maxDofs;
}

//	solveRobot's
template <int PassType>
void solveRobot(const Tables& t, int instance, const SolveRecord* records, const int* sideDofs, const int* rangeStart,
				const int* rangeEnd, const float* rows, ContactConstraint* constraints, const BodyMass* masses,
				BodyState* states, const Params& p)
{
	const Instance r = t.instances[instance];
	const int start = rangeStart[instance], end = rangeEnd[instance];
	const bool picked = instance == t.pick.instance;
	const bool couplings = hasCouplings(t, r);
	if (start >= end && !picked && !couplings && !hasLimits(t, instance, r))
		return;
	const int n = t.types[r.type].numDofs;
	static thread_local b4_Array<float> buffer;
	if ((int)buffer.size() < n)
		buffer.resizeNoInit((size_t)n);
	float* qd = buffer.data();
	for (int k = 0; k < n; ++k)
		qd[k] = r.qd[k * r.stride];
	for (int j = start; j < end; ++j)
	{
		const SolveRecord& record = records[j];
		ContactConstraint* c = &constraints[record.constraint];
		const int bodies[2] = {record.body[0], record.body[1]};
		Bodies b;
		for (int s = 0; s < 2; ++s)
		{
			const BodyState& state = states[bodies[s]];
			b.dp[s] = v3(state.dp);
			b.dq[s] = quat(state.dq);
			b.robot[s] = record.side[s] >= 0;
			if (b.robot[s])
			{
				loadSide(b.side[s], t, rows, sideDofs, record.side[s], record.instance[s], record.numDofs[s],
						 instance, qd);
				b.m[s] = 0.f;
				b.v[s] = b.w[s] = make_float3(0.f, 0.f, 0.f);
			}
			else
			{
				const BodyMass& mass = masses[bodies[s]];
				b.m[s] = mass.invI[0].w;
				b.inertia[s] = loadMat(mass.invI);
				b.v[s] = v3(state.v);
				b.w[s] = v3(state.w);
			}
			b.vp[s] = b.wp[s] = make_float3(0.f, 0.f, 0.f);
			if (!b.robot[s] && b.m[s] != 0.f && p.splitPush && PassType == pgsmanifold::PASS_PUSH)
			{
				b.vp[s] = v3(p.pushVelocities[2 * bodies[s]]);
				b.wp[s] = v3(p.pushVelocities[2 * bodies[s] + 1]);
			}
		}
		solveManifold<PassType>(b, c, bodies, states, p);
	}
	if (couplings)
	{
		solveCouplings<PassType>(t, r, qd, p);
		solveLoops<PassType>(t, r, qd, p);
	}
	solveLimits<PassType, 1>(t, instance, r, qd, 0, p);
	if (picked)
		solvePick<PassType>(t, r, qd);
	for (int k = 0; k < n; ++k)
		r.qd[k * r.stride] = qd[k];
}

template <int PassType>
void solveInstance(const Tables& t, int instance, const SolveRecord* records, const int* sideDofs,
				   const int* rangeStart, const int* rangeEnd, const float* rows, ContactConstraint* constraints,
				   const BodyMass* masses, BodyState* states, const Params& p)
{
	if constexpr (PassType == pgsmanifold::PASS_WARM_PUSH)
	{
		solveRobot<pgsmanifold::PASS_WARM_START>(t, instance, records, sideDofs, rangeStart, rangeEnd, rows,
												 constraints, masses, states, p);
		solveRobot<pgsmanifold::PASS_PUSH>(t, instance, records, sideDofs, rangeStart, rangeEnd, rows, constraints,
										   masses, states, p);
	}
	else
		solveRobot<PassType>(t, instance, records, sideDofs, rangeStart, rangeEnd, rows, constraints, masses, states,
							 p);
}

//	solvePassKernel's: the robots of a colour, in order
template <int PassType>
void solveColour(const Tables& t, const SolveRecord* records, const int* sideDofs, const int* rangeStart,
				 const int* rangeEnd, const float* rows, ContactConstraint* constraints, const BodyMass* masses,
				 BodyState* states, int colour, const Params& p)
{
	//	(a colour's robots share no bodies: from 8 robots, spread over the threads)
	struct Colour
	{
		const Tables* t;
		const SolveRecord* records;
		const int *sideDofs, *rangeStart, *rangeEnd;
		const float* rows;
		ContactConstraint* constraints;
		const BodyMass* masses;
		BodyState* states;
		int colour;
		const Params* p;
	} job{&t, records, sideDofs, rangeStart, rangeEnd, rows, constraints, masses, states, colour, &p};
	auto one = [](void* context, size_t i) {
		const Colour& j = *static_cast<const Colour*>(context);
		const int instance = (int)i;
		const int c = j.t->colours ? j.t->colours[instance] : j.t->instances[instance].colour;
		if (c == j.colour)
			solveInstance<PassType>(*j.t, instance, j.records, j.sideDofs, j.rangeStart, j.rangeEnd, j.rows,
									j.constraints, j.masses, j.states, *j.p);
	};
	if (t.numInstances >= 8 && mmp_cpu::hardwareThreads() > 1 && mmp_cpu::path(mmp_cpu::kCpuRobots) != mmp_cpu::kCpuPathSerial)
		mmp_cpu::parallelFor((size_t)t.numInstances, one, &job);
	else
		for (int instance = 0; instance < t.numInstances; ++instance)
			one(&job, (size_t)instance);
}

//	set_cpu_options(robots="kernels"): the robots' solve as the GPU's warps
inline bool useKernels() { return mmp_cpu::path(mmp_cpu::kCpuRobots) == mmp_cpu::kCpuPathKernels; }
}  // namespace serialsolve
#endif

//	See cellRecords: the scheduling record of each of the robots' manifolds.
__global__ void cellRecordsKernel(int sortSize, const int* gCount, const SolveRecord* records,
								  const ContactConstraint* constraints, const BodyMass* masses,
								  const b4_cuRigidBodyData* bodies, int numInstances, float scale, b4_cuInt4 grid,
								  b4_cuContact4Data* out, b4_cuInt2* sortData)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= sortSize)
		return;
	if (i >= *gCount)
	{
		//	(sorted to the tail, past every cell)
		sortData[i].x = (int)0xffffffff;
		sortData[i].y = i;
		return;
	}
	const SolveRecord record = records[i];
	const ContactConstraint& c = constraints[record.constraint];
	int keys[2];
	for (int s = 0; s < 2; ++s)
	{
		const int body = s == 0 ? c.bodyA : c.bodyB;
		if (record.side[s] >= 0)
			keys[s] = record.instance[s];
		else
			keys[s] = masses[body].invI[0].w != 0.f ? numInstances + body : -1;
	}
	if (keys[1] == keys[0])
		keys[1] = -1;  // (a robot's manifold with itself: one key)
	b4_cuContact4Data r;
	r.m_batchIdx = 0;
	r.m_bodyAPtrAndSignBit = keys[0];
	r.m_bodyBPtrAndSignBit = keys[1];
	r.m_childIndexA = i;
	r.m_childIndexB = 0;
	r.m_unused1 = r.m_unused2 = -1;
	out[i] = r;
	//	the cell of the owner's link (a robot side; the first, as buildRecords orders them)
	const int link = record.side[0] >= 0 ? c.bodyA : c.bodyB;
	sortData[i].x = b4_cuSolverGridCell(bodies[link].m_pos, scale, grid).w;
	sortData[i].y = i;
}

//	See solveCells: the cells of one colour, a block each, as the rigid passes.
template <int PassType, int P>
__global__ __launch_bounds__(kCellWarps * 32) void solveCellsKernel(Tables t, const b4_cuContact4Data* batched,
																	 const unsigned int* gN,
																	 const unsigned int* gOffsets,
																	 const int* batchSizes, int colour,
																	 b4_cuInt4 grid, const SolveRecord* records,
																	 const int* sideDofs, const float* rows,
																	 ContactConstraint* constraints,
																	 const BodyMass* masses, BodyState* states,
																	 Params p)
{
	const int cellsPerColour = grid.x * grid.y * grid.z / 8;
	const int wgIdx = blockIdx.x;
	if (wgIdx >= cellsPerColour)
		return;
	const int zIdx = (wgIdx / ((grid.x * grid.y) / 4)) * 2 + ((colour & 4) >> 2);
	const int remain = wgIdx % ((grid.x * grid.y) / 4);
	const int yIdx = (remain / (grid.x / 2)) * 2 + ((colour & 2) >> 1);
	const int xIdx = (remain % (grid.x / 2)) * 2 + (colour & 1);
	const int cell = xIdx + yIdx * grid.x + zIdx * (grid.x * grid.y);
	if (gN[cell] == 0)
		return;
	const int maxBatch = batchSizes[cell];
	const int start = gOffsets[cell];
	const int end = start + gN[cell];
	const int warp = threadIdx.x >> 5;
	const int lane = threadIdx.x & 31;
	__shared__ float4 constraintCache[kCellWarps][kConstraintVecs];
	//	(the records of a cell are in ascending batches: each warp walks every
	//	kCellWarps-th, solving those of the current batch, then all wait)
	int idx = start + warp;
	for (int batch = 0; batch < maxBatch; ++batch)
	{
		for (; idx < end && batched[idx].m_batchIdx == batch; idx += kCellWarps)
		{
			const SolveRecord record = records[batched[idx].m_childIndexA];
			//	(no owner: both robots' qd in their arrays)
			float none[P > 0 ? P : 1] = {};
			copyConstraint<32>(constraintCache[warp], &constraints[record.constraint], lane);
			__pipeline_commit();
			__pipeline_wait_prior(0);
			__syncwarp();
			solveRobotManifold<PassType, P>(t, record, sideDofs, -1, nullptr, rows, &constraints[record.constraint],
											masses, states, p, lane, none,
											reinterpret_cast<const ContactConstraint*>(constraintCache[warp]));
		}
		__syncthreads();
	}
}

//	The rows of robots beside their manifolds - the pick's, coupling constraints - a block (one warp) per robot
//	(colouring by cells, after a pass's cells).
template <int PassType>
__global__ __launch_bounds__(32) void solveRowsKernel(Tables t, Params p)
{
	B4_DYNAMIC_SHARED(float, sharedQd);
	const int instance = blockIdx.x;
	if (instance >= t.numInstances)
		return;
	const Instance r = t.instances[instance];
	const bool picked = instance == t.pick.instance;
	if (!picked && !hasCouplings(t, r) && !hasLimits(t, instance, r))
		return;
	const int lane = threadIdx.x & 31;
	const int n = t.types[r.type].numDofs;
	for (int k = lane; k < n; k += 32)
		sharedQd[k] = r.qd[k * r.stride];
	__syncwarp();
	solveCouplings<PassType>(t, r, sharedQd, lane, p);
	solveLoops<PassType>(t, r, sharedQd, lane, p);
	solveLimits<PassType>(t, instance, r, sharedQd, lane, p);
	if (picked)
		solvePick<PassType>(t, r, sharedQd, lane);
	for (int k = lane; k < n; k += 32)
		r.qd[k * r.stride] = sharedQd[k];
}

//	See colourRobots. The resources of a robot: its own qd (index instance), the qd
//	of the other robots of the manifolds it owns, whose warp writes them, and
//	their dynamic bodies (numInstances + body), whose velocities it writes.
template <typename F>
__device__ __forceinline__ void forResources(const Tables& t, int instance, const SolveRecord* records,
											 const int* rangeStart, const int* rangeEnd,
											 const ContactConstraint* constraints, const BodyMass* masses, F f)
{
	f(instance);
	for (int j = rangeStart[instance]; j < rangeEnd[instance]; ++j)
	{
		const SolveRecord& record = records[j];
		for (int s = 0; s < 2; ++s)
		{
			if (record.side[s] >= 0)
			{
				if (record.instance[s] != instance)
					f(record.instance[s]);
			}
			else
			{
				const ContactConstraint& c = constraints[record.constraint];
				const int body = s == 0 ? c.bodyA : c.bodyB;
				if (masses[body].invI[0].w != 0.f)
					f(t.numInstances + body);
			}
		}
	}
}

__device__ __forceinline__ unsigned int hashInstance(unsigned int x)
{
	x ^= x >> 16;
	x *= 0x7feb352dU;
	x ^= x >> 15;
	x *= 0x846ca68bU;
	x ^= x >> 16;
	return x;
}

__global__ __launch_bounds__(kColourThreads) void colourRobotsKernel(Tables t, const SolveRecord* records,
																	   const int* rangeStart, const int* rangeEnd,
																	   const ContactConstraint* constraints,
																	   const BodyMass* masses, int numColours,
																	   unsigned long long* claims, unsigned int* used,
																	   int* colours, int* serial, int* stats)
{
	__shared__ int remaining;
	__shared__ int maxColour;
	__shared__ int numSerial;
	const int n = t.numInstances;
	const int numResources = n + t.numBodies;
	for (int x = threadIdx.x; x < numResources; x += blockDim.x)
		used[x] = 0u;
	for (int r = threadIdx.x; r < n; r += blockDim.x)
		colours[r] = -1;
	if (threadIdx.x == 0)
	{
		maxColour = -1;
		numSerial = 0;
	}
	__syncthreads();
	for (int round = 0; round < kMaxColourRounds; ++round)
	{
		//	the claims of the uncoloured robots' resources
		for (int r = threadIdx.x; r < n; r += blockDim.x)
			if (colours[r] < 0)
				forResources(t, r, records, rangeStart, rangeEnd, constraints, masses,
							 [&](int x) { claims[x] = ~0ULL; });
		if (threadIdx.x == 0)
			remaining = 0;
		__syncthreads();
		for (int r = threadIdx.x; r < n; r += blockDim.x)
		{
			if (colours[r] >= 0)
				continue;
			const unsigned long long key = ((unsigned long long)hashInstance((unsigned)r) << 32) | (unsigned)r;
			forResources(t, r, records, rangeStart, rangeEnd, constraints, masses,
						 [&](int x) { atomicMin(&claims[x], key); });
		}
		__syncthreads();
		//	A robot that holds all its resources takes the smallest colour that none of
		//	them has; the robots that do so in a round have no resource in common.
		for (int r = threadIdx.x; r < n; r += blockDim.x)
		{
			if (colours[r] >= 0)
				continue;
			const unsigned long long key = ((unsigned long long)hashInstance((unsigned)r) << 32) | (unsigned)r;
			bool holds = true;
			unsigned int taken = 0u;
			forResources(t, r, records, rangeStart, rangeEnd, constraints, masses, [&](int x) {
				holds = holds && claims[x] == key;
				taken |= used[x];
			});
			if (!holds)
			{
				atomicAdd(&remaining, 1);
				continue;
			}
			const int colour = taken == ~0u ? kMaxColours : __ffs(~taken) - 1;
			if (colour >= numColours)
			{
				//	more colours than the passes launched: the serial pass (and it keeps
				//	its colour, for the next step's number of passes)
				serial[atomicAdd(&numSerial, 1)] = r;
				colours[r] = kSerialColour;
			}
			else
			{
				colours[r] = colour;
			}
			if (colour < kMaxColours)
			{
				forResources(t, r, records, rangeStart, rangeEnd, constraints, masses,
							 [&](int x) { atomicOr(&used[x], 1u << colour); });
			}
			atomicMax(&maxColour, colour);
		}
		__syncthreads();
		if (remaining == 0)
			break;
		__syncthreads();
	}
	//	(robots left after the rounds: serial)
	for (int r = threadIdx.x; r < n; r += blockDim.x)
	{
		if (colours[r] < 0)
		{
			serial[atomicAdd(&numSerial, 1)] = r;
			colours[r] = kSerialColour;
			atomicMax(&maxColour, kMaxColours);
		}
	}
	__syncthreads();
	if (threadIdx.x == 0)
	{
		stats[0] = maxColour + 1;
		stats[1] = numSerial;
	}
}

//	The multi-block colouring (colourRobots): a robot's key in a round, smaller in
//	later rounds, so that a claim always beats those left from earlier rounds.
__device__ __forceinline__ unsigned long long roundKey(int r, int round)
{
	return ((unsigned long long)(kColourRounds - 1 - round) << 56) |
		   ((unsigned long long)(hashInstance((unsigned)r) & 0xffffffu) << 32) | (unsigned)r;
}

//	(the robots left after the last round: none, so nothing more to do)
__device__ __forceinline__ bool colouringDone(const int* stats, int round)
{
	return round > 0 && stats[2 + round - 1] == 0;
}

__global__ void claimResourcesKernel(Tables t, const SolveRecord* records, const int* rangeStart, const int* rangeEnd,
									 const ContactConstraint* constraints, const BodyMass* masses, int round,
									 const int* colours, unsigned long long* claims, const int* stats)
{
	if (colouringDone(stats, round))
		return;
	for (int r = blockIdx.x * blockDim.x + threadIdx.x; r < t.numInstances; r += gridDim.x * blockDim.x)
	{
		if (colours[r] >= 0)
			continue;
		const unsigned long long key = roundKey(r, round);
		forResources(t, r, records, rangeStart, rangeEnd, constraints, masses,
					 [&](int x) { atomicMin(&claims[x], key); });
	}
}

//	A robot that holds all its resources takes the smallest colour none of them has
//	(the robots that do so in a round share no resource, so used[] is not read and
//	written at once).
__global__ void takeColoursKernel(Tables t, const SolveRecord* records, const int* rangeStart, const int* rangeEnd,
								  const ContactConstraint* constraints, const BodyMass* masses, int round,
								  int numColours, const unsigned long long* claims, unsigned int* used, int* colours,
								  int* serial, int* stats)
{
	if (colouringDone(stats, round))
		return;
	for (int r = blockIdx.x * blockDim.x + threadIdx.x; r < t.numInstances; r += gridDim.x * blockDim.x)
	{
		if (colours[r] >= 0)
			continue;
		const unsigned long long key = roundKey(r, round);
		bool holds = true;
		unsigned int taken = 0u;
		forResources(t, r, records, rangeStart, rangeEnd, constraints, masses, [&](int x) {
			holds = holds && claims[x] == key;
			taken |= used[x];
		});
		if (!holds)
		{
			atomicAdd(&stats[2 + round], 1);
			continue;
		}
		const int colour = taken == ~0u ? kMaxColours : __ffs(~taken) - 1;
		if (colour >= numColours)
		{
			serial[atomicAdd(&stats[1], 1)] = r;
			colours[r] = kSerialColour;
		}
		else
		{
			colours[r] = colour;
		}
		if (colour < kMaxColours)
			forResources(t, r, records, rangeStart, rangeEnd, constraints, masses,
						 [&](int x) { atomicOr(&used[x], 1u << colour); });
		atomicMax(&stats[0], colour + 1);
	}
}

//	The robots left after the last round: serial.
__global__ void serialLeftKernel(Tables t, int* colours, int* serial, int* stats)
{
	if (stats[2 + kColourRounds - 1] == 0)
		return;
	for (int r = blockIdx.x * blockDim.x + threadIdx.x; r < t.numInstances; r += gridDim.x * blockDim.x)
	{
		if (colours[r] < 0)
		{
			serial[atomicAdd(&stats[1], 1)] = r;
			colours[r] = kSerialColour;
			atomicMax(&stats[0], kMaxColours + 1);
		}
	}
}

template <int PassType>
void launchSerial(size_t shared, cudaStream_t stream, const Tables& t, const SolveRecord* records, const int* sideDofs,
				  const int* rangeStart, const int* rangeEnd, const float* rows, ContactConstraint* constraints,
				  const BodyMass* masses, BodyState* states, const int* serial, const int* stats, const Params& p)
{
	static const bool globalRows = getenv("B4_ARTICULATION_GLOBAL_ROWS") &&
								   atoi(getenv("B4_ARTICULATION_GLOBAL_ROWS")) != 0;
	if (t.maxDofs <= 64 && t.chainStride <= kMaxChain && !globalRows)
		B4_LAUNCH_COOP((solveSerialKernel<PassType, 2>), 1, 32, shared, stream)(t, records, sideDofs, rangeStart, rangeEnd, rows,
																   constraints, masses, states, serial, stats, p);
	else
		B4_LAUNCH_COOP((solveSerialKernel<PassType, 0>), 1, 32, shared, stream)(t, records, sideDofs, rangeStart, rangeEnd, rows,
																   constraints, masses, states, serial, stats, p);
}

//	Whether two robots a warp keep every SM of the current device as busy as a warp each would: the
//	robots at least twice the warps the kernel can have resident. Below that, a warp each runs more of
//	them at once (4,096 humanoids on 170 SMs: 4% faster in halves, 2,048: 4% slower).
template <typename Kernel>
bool halfWarpsPay(int robots, Kernel kernel)
{
	static int residentWarps[64] = {};
	int device = 0;
	if (cudaGetDevice(&device) != cudaSuccess)
		return false;
	int& warps = residentWarps[device & 63];
	if (warps == 0)
	{
		int sms = 0, blocksPerSm = 0;
		if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess ||
			cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocksPerSm, kernel, kWarpsPerBlock * 32, 0) != cudaSuccess)
			sms = blocksPerSm = 0;
		//	(unknown: never)
		warps = sms * blocksPerSm > 0 ? sms * blocksPerSm * kWarpsPerBlock : INT_MAX / 2;
	}
	return robots >= 2 * warps;
}

template <int PassType>
void launchPass(int blocks, size_t shared, cudaStream_t stream, const Tables& t, const SolveRecord* records,
				const int* sideDofs, const int* rangeStart, const int* rangeEnd, const float* rows,
				ContactConstraint* constraints, const BodyMass* masses, BodyState* states, int colour, const Params& p)
{
	//	the responses in registers, two degrees of freedom per lane, up to 64
	//	(B4_ARTICULATION_GLOBAL_ROWS=1 always reads them from memory, for testing)
	static const bool globalRows = getenv("B4_ARTICULATION_GLOBAL_ROWS") &&
								   atoi(getenv("B4_ARTICULATION_GLOBAL_ROWS")) != 0;
	//	two robots a warp, 16 lanes each, when a link's chain fits in 16 lanes and the degrees of freedom in
	//	32: the rows' scalar work and the sums are then shared by two robots, with the same results. It pays
	//	once the robots fill the GPU with half as many warps (halfWarpsPay); B4_ROBOT_HALF_WARPS=0 or 1: never
	//	or always.
	static const int halfWarps = getenv("B4_ROBOT_HALF_WARPS") ? atoi(getenv("B4_ROBOT_HALF_WARPS")) : -1;
	if (halfWarps != 0 && t.maxDofs <= 32 && t.chainStride <= 16 && !globalRows &&
		(halfWarps > 0 || halfWarpsPay(t.numInstances, solvePassKernel<PassType, 2, 16>)))
	{
		const int robotsPerBlock = 2 * kWarpsPerBlock;
		B4_LAUNCH_COOP((solvePassKernel<PassType, 2, 16>), (t.numInstances + robotsPerBlock - 1) / robotsPerBlock, kWarpsPerBlock * 32,
										   (size_t)robotsPerBlock * t.maxDofs * sizeof(float), stream)(
			t, records, sideDofs, rangeStart, rangeEnd, rows, constraints, masses, states, colour, p);
	}
	else if (t.maxDofs <= 64 && t.chainStride <= kMaxChain && !globalRows)
		B4_LAUNCH_COOP((solvePassKernel<PassType, 2>), blocks, kWarpsPerBlock * 32, shared, stream)(
			t, records, sideDofs, rangeStart, rangeEnd, rows, constraints, masses, states, colour, p);
	else
		B4_LAUNCH_COOP((solvePassKernel<PassType, 0>), blocks, kWarpsPerBlock * 32, shared, stream)(
			t, records, sideDofs, rangeStart, rangeEnd, rows, constraints, masses, states, colour, p);
}

int blocksFor(int n) { return (n + kBlock - 1) / kBlock; }

}  // namespace

void solveIsolated(const Tables& t, const SolveRecord* records, const int* sideDofs, const int* rangeStart,
				   const int* rangeEnd, const float* rows, ContactConstraint* constraints, const BodyMass* masses,
				   BodyState* states, const Params& p, bool relax, cudaStream_t stream)
{
	if (t.numInstances <= 0 || t.fusedPushes <= 0 || !t.coupled || (relax && !t.factorRows))
		return;
	//	(the groups launchPass takes for the push passes: the same arithmetic)
	static const bool globalRows = getenv("B4_ARTICULATION_GLOBAL_ROWS") &&
								   atoi(getenv("B4_ARTICULATION_GLOBAL_ROWS")) != 0;
	static const int halfWarps = getenv("B4_ROBOT_HALF_WARPS") ? atoi(getenv("B4_ROBOT_HALF_WARPS")) : -1;
	const int flag = relax ? 1 : 0;
	const int blocks = (t.numInstances + kWarpsPerBlock - 1) / kWarpsPerBlock;
	//	(per robot its qd, or in factor coordinates u, u0 and its factor: solveFactorRobot)
	const size_t perRobot = (size_t)(t.factorRows ? 2 * t.maxDofs + t.maxFactor : t.maxDofs) * sizeof(float);
	if (halfWarps != 0 && t.maxDofs <= 32 && t.chainStride <= 16 && !globalRows &&
		(halfWarps > 0 || halfWarpsPay(t.numInstances, solvePassKernel<pgsmanifold::PASS_PUSH, 2, 16>)))
	{
		const int robotsPerBlock = 2 * kWarpsPerBlock;
		B4_LAUNCH_COOP((solveIsolatedKernel<2, 16>), (t.numInstances + robotsPerBlock - 1) / robotsPerBlock,
						kWarpsPerBlock * 32, robotsPerBlock * perRobot, stream)(
			t, records, sideDofs, rangeStart, rangeEnd, rows, constraints, masses, states, p, flag);
	}
	else if (t.maxDofs <= 64 && t.chainStride <= kMaxChain && !globalRows)
		B4_LAUNCH_COOP((solveIsolatedKernel<2>), blocks, kWarpsPerBlock * 32, kWarpsPerBlock * perRobot, stream)(
			t, records, sideDofs, rangeStart, rangeEnd, rows, constraints, masses, states, p, flag);
	else
		B4_LAUNCH_COOP((solveIsolatedKernel<0>), blocks, kWarpsPerBlock * 32, kWarpsPerBlock * perRobot, stream)(
			t, records, sideDofs, rangeStart, rangeEnd, rows, constraints, masses, states, p, flag);
}

void filterPairs(int numPairs, b4_cuInt4* pairs, const int* gNumPairs, const int* bodyWorlds,
				 const b4_cuInt2* bodyFilters, const Tables& tables, bool selfCollision, int skipBody, cudaStream_t stream)
{
#ifdef B4_CPU
	B4_CPU_THREAD_LIMIT(gNumPairs ? std::min(numPairs, *gNumPairs) : numPairs);
#endif
	if (numPairs > 0 && (bodyWorlds || bodyFilters || tables.bodyLinks))
		B4_LAUNCH(filterPairsKernel, blocksFor(numPairs), kBlock, 0, stream)(numPairs, pairs, gNumPairs, bodyWorlds,
																	  bodyFilters, tables, selfCollision ? 1 : 0,
																	  skipBody);
}

void classify(int numContacts, const int* gNumContacts, const ContactConstraint* constraints, const Tables& tables,
			  long long* counts, cudaStream_t stream)
{
	if (numContacts > 0)
		B4_LAUNCH(classifyKernel, blocksFor(numContacts), kBlock, 0, stream)(numContacts, gNumContacts, constraints, tables,
																	   counts);
}

void buildManifolds(int numContacts, ContactConstraint* constraints, const Tables& tables, const long long* counts,
					const long long* scanned, int sideCapacity, Manifold* manifolds, Side* sides, unsigned int* keys,
					unsigned int* values, int* overflow, cudaStream_t stream)
{
	if (numContacts > 0)
		B4_LAUNCH(buildManifoldsKernel, blocksFor(numContacts), kBlock, 0, stream)(
			numContacts, constraints, tables, counts, scanned, sideCapacity, manifolds, sides, keys, values, overflow);
}

void findRanges(int numContacts, int numInstances, const unsigned int* sortedKeys, int* rangeStart, int* rangeEnd,
				cudaStream_t stream)
{
	if (numContacts > 0)
		B4_LAUNCH(findRangesKernel, blocksFor(numContacts), kBlock, 0, stream)(numContacts, numInstances, sortedKeys,
																		  rangeStart, rangeEnd);
}

void transposeFactors(const Tables& tables, cudaStream_t stream)
{
	if (!tables.factorsT || tables.maxFactor <= 0 || tables.numInstances <= 0)
		return;
	const dim3 grid((tables.numInstances + 31) / 32, (tables.maxFactor + 31) / 32);
	B4_LAUNCH_COOP(transposeFactorsKernel, grid, dim3(32, 8), 0, stream)(tables);
	if (tables.axesT)
	{
		const dim3 axes((tables.numInstances + 31) / 32, (6 * tables.maxDofs + 31) / 32);
		B4_LAUNCH_COOP(transposeAxesKernel, axes, dim3(32, 8), 0, stream)(tables);
	}
}

void prepareRows(int sideCapacity, const long long* total, const Side* sides, const ContactConstraint* constraints,
				 const b4_cuRigidBodyData* bodies, const Tables& tables, float* rows, int* sideDofs,
				 cudaStream_t stream, bool transposed)
{
	//	(on the stack for robots of up to 64 degrees of freedom and 24 levels: 860 bytes)
	const bool onStack = tables.maxDofs <= 64 && tables.maxDepth <= 24;
	//	a warp per side for robots of up to kWarpRowBodies bodies (B4_PREPARE_ROWS_WARP=0: a thread per row)
#ifdef B4_CPU
	//	(the CPU engine: by default a side's rows together, prepareSideCpu - a warp's collectives are fiber switches;
	//	B4_PREPARE_ROWS_WARP=1: the warps)
	static const bool warpRows = getenv("B4_PREPARE_ROWS_WARP") && atoi(getenv("B4_PREPARE_ROWS_WARP")) != 0;
#else
	static const bool warpRows = !(getenv("B4_PREPARE_ROWS_WARP") && atoi(getenv("B4_PREPARE_ROWS_WARP")) == 0);
#endif
#ifdef B4_CPU
	//	(the CPU engine: the count is host memory and the kernels before this one have run, so launch only the sides
	//	there are - the kernel visits every thread of its grid, a capacity of >= 1024 sides for a handful)
	sideCapacity = std::min(sideCapacity, (int)(*total >> 32));
#endif
	if (sideCapacity <= 0)
		return;
	if (!transposed)
		transposeFactors(tables, stream);
	if (tables.maxDepth > kMaxChain && tables.rowScratch)
	{
		//	Robots deeper than kMaxChain: a response's outward path does not fit a thread's stack, nor a robot's bodies
		//	a warp's shared memory - the warp kernel with each warp's buffer in Tables::rowScratch (rowScratchFloats:
		//	kRows (7 B + 8), or an external robot's), at most rowScratchWarps warps taking the sides in turn.
		const int blocks = std::max(1, std::min((sideCapacity + kRowWarps - 1) / kRowWarps,
												 tables.rowScratchWarps / kRowWarps));
		B4_LAUNCH_COOP((prepareRowsWarpKernel<0, kMaxChain>), blocks, kRowWarps * 32, 0, stream)(
			tables.rowScratchFloats, 1, sideCapacity, total, sides, constraints, bodies, tables, rows, sideDofs,
			tables.rowScratch);
		return;
	}
	if (warpRows && tables.robot.maxBodies <= kWarpRowBodies)
	{
		auto prepareRowsWarp = onStack ? prepareRowsWarpKernel<64, 24> : prepareRowsWarpKernel<0, kMaxChain>;
		//	(per warp: the built-in robots' bodies, and with robots of an external engine their factors and rows' x,
		//	within the 48 KiB of a block's static limit, else those take a lane per row)
		static const bool externalWarp =
			!(getenv("B4_PREPARE_ROWS_EXTERNAL_WARP") && atoi(getenv("B4_PREPARE_ROWS_EXTERNAL_WARP")) == 0);
		int warpFloats = kRows * (7 * tables.robot.maxBodies + 8);
		const int external = kRows * 8 + tables.maxFactor + kRows * tables.maxDofs;
		if (externalWarp && tables.maxFactor > 0 && (size_t)kRowWarps * external * sizeof(float) <= 48 * 1024)
			warpFloats = std::max(warpFloats, external);
		const size_t shared = (size_t)kRowWarps * warpFloats * sizeof(float);
		B4_LAUNCH_COOP(prepareRowsWarp, (sideCapacity + kRowWarps - 1) / kRowWarps, kRowWarps * 32, shared, stream)(
			warpFloats, externalWarp ? 1 : 0, sideCapacity, total, sides, constraints, bodies, tables, rows, sideDofs,
			nullptr);
		return;
	}
#ifdef B4_CPU
	//	(the CPU engine: the rows of a few sides by a loop here, without a launch's call and copy of the tables for
	//	each row; many by the launch, on all the threads)
	if (onStack && sideCapacity * kRows <= 4096)
	{
		for (int i = 0; i < sideCapacity; ++i)
			if (!prepareSideCpu(i, sides, constraints, tables, rows, sideDofs))
				for (int row = 0; row < kRows; ++row)
					prepareRow<64, 24>(i, row, sides, constraints, bodies, tables, rows, sideDofs);
		return;
	}
#endif
	auto prepareRows = onStack ? prepareRowsKernel<64, 24> : prepareRowsKernel<0, kMaxChain>;
#ifdef B4_CPU
	B4_CPU_THREAD_LIMIT((long long)sideCapacity * kRows);
#endif
	B4_LAUNCH(prepareRows, blocksFor(sideCapacity * kRows), kBlock, 0, stream)(sideCapacity, total, sides, constraints, bodies,
																	tables, rows, sideDofs);
}

void testResponse(const Tables& tables, int instance, int link, bool twist, float3 direction, float3 point, float* out,
				  cudaStream_t stream)
{
	if (tables.maxDepth > kMaxChain)
		B4_LAUNCH(testResponseKernel<0>, 1, 1, 0, stream)(tables, instance, link, twist ? 1 : 0, direction, point, out);
	else
		B4_LAUNCH(testResponseKernel<kMaxChain>, 1, 1, 0, stream)(tables, instance, link, twist ? 1 : 0, direction, point, out);
}

void canonicalKeys(int n, const ContactConstraint* constraints, const b4_cuContact4Data* contacts,
				   const Manifold* manifolds, const Side* sides, const Tables& tables, const unsigned int* ownerKeys,
				   const unsigned int* manifoldOf, unsigned int* otherKeys, unsigned int* compositeKeys,
				   unsigned int* iota, cudaStream_t stream)
{
	if (n > 0)
		B4_LAUNCH(canonicalKeysKernel, blocksFor(n), kBlock, 0, stream)(n, constraints, contacts, manifolds, sides, tables,
																	ownerKeys, manifoldOf, otherKeys, compositeKeys, iota);
}

void gatherCanonical(int n, const unsigned int* order, const unsigned int* compositeIn, const unsigned int* manifoldIn,
					 unsigned int* compositeOut, unsigned int* manifoldOut, cudaStream_t stream)
{
	if (n > 0)
		B4_LAUNCH(gatherCanonicalKernel, blocksFor(n), kBlock, 0, stream)(n, order, compositeIn, manifoldIn, compositeOut,
																	  manifoldOut);
}

void ownersOfComposite(int n, unsigned int* keys, cudaStream_t stream)
{
	if (n > 0)
		B4_LAUNCH(ownersOfCompositeKernel, blocksFor(n), kBlock, 0, stream)(n, keys);
}

void buildRecords(int numContacts, const unsigned int* sortedKeys, const unsigned int* order,
				  const Manifold* manifolds, const Side* sides, const ContactConstraint* constraints,
				  const Tables& tables, SolveRecord* records, cudaStream_t stream)
{
	if (numContacts > 0)
		B4_LAUNCH(buildRecordsKernel, blocksFor(numContacts), kBlock, 0, stream)(numContacts, sortedKeys, order, manifolds,
																		  sides, constraints, tables, records);
}

void assemble(int numContacts, const long long* total, const Manifold* manifolds, const Side* sides,
			  ContactConstraint* constraints, const BodyMass* masses, const Tables& tables, const float* rows,
			  cudaStream_t stream)
{
	//	(B4_ASSEMBLE_WARPS=0: a thread per manifold, as before)
#ifdef B4_CPU
	//	(the CPU engine: a thread per manifold by default, B4_ASSEMBLE_WARPS=1: the warps)
	static const bool warps = getenv("B4_ASSEMBLE_WARPS") && atoi(getenv("B4_ASSEMBLE_WARPS")) != 0;
#else
	static const bool warps = !getenv("B4_ASSEMBLE_WARPS") || atoi(getenv("B4_ASSEMBLE_WARPS")) != 0;
#endif
#ifdef B4_CPU
	//	(the CPU engine: only the manifolds there are, not the contact capacity; see prepareRows)
	numContacts = std::min(numContacts, (int)(*total & 0xffffffffLL));
#endif
#ifdef B4_CPU
	B4_CPU_THREAD_LIMIT(numContacts);
#endif
	if (numContacts > 0 && warps)
		B4_LAUNCH_COOP(assembleWarpKernel, blocksFor(numContacts * 8), kBlock, 0, stream)(numContacts, total, manifolds, sides,
																			   constraints, masses, tables, rows);
	else if (numContacts > 0)
		B4_LAUNCH(assembleKernel, blocksFor(numContacts), kBlock, 0, stream)(numContacts, total, manifolds, sides,
																	  constraints, masses, tables, rows);
}

size_t inclusiveSum(void* temp, size_t tempBytes, const long long* in, long long* out, int n, cudaStream_t stream)
{
	cub::DeviceScan::InclusiveSum(temp, tempBytes, in, out, n, stream);
	return tempBytes;
}

size_t sortPairs(void* temp, size_t tempBytes, const unsigned int* keysIn, unsigned int* keysOut,
				 const unsigned int* valuesIn, unsigned int* valuesOut, int n, int endBit, cudaStream_t stream)
{
	cub::DeviceRadixSort::SortPairs(temp, tempBytes, keysIn, keysOut, valuesIn, valuesOut, n, 0, endBit, stream);
	return tempBytes;
}

void updateProxies(const Tables& tables, const b4_cuRigidBodyData* bodies, BodyState* states, bool velocities,
				   cudaStream_t stream)
{
#ifdef B4_CPU
	B4_CPU_THREAD_LIMIT(tables.numProxies);
#endif
	if (tables.numProxies > 0)
		B4_LAUNCH(updateProxiesKernel, blocksFor(tables.numProxies), kBlock, 0, stream)(tables, bodies, states,
																				 velocities ? 1 : 0);
}

void syncProxies(const Tables& tables, b4_cuRigidBodyData* bodies, cudaStream_t stream)
{
#ifdef B4_CPU
	B4_CPU_THREAD_LIMIT(tables.numProxies);
#endif
	if (tables.numProxies > 0)
		B4_LAUNCH(syncProxiesKernel, blocksFor(tables.numProxies), kBlock, 0, stream)(tables, bodies);
}

void syncProxiesWithVelocities(const Tables& tables, b4_cuRigidBodyData* bodies, cudaStream_t stream)
{
#ifdef B4_CPU
	B4_CPU_THREAD_LIMIT(tables.numProxies);
#endif
	if (tables.numProxies > 0)
		B4_LAUNCH(syncProxiesWithVelocitiesKernel, blocksFor(tables.numProxies), kBlock, 0, stream)(tables, bodies);
}

void freezeProxies(const Tables& tables, BodyMass* masses, cudaStream_t stream)
{
#ifdef B4_CPU
	B4_CPU_THREAD_LIMIT(tables.numProxies);
#endif
	if (tables.numProxies > 0)
		B4_LAUNCH(freezeProxiesKernel, blocksFor(tables.numProxies), kBlock, 0, stream)(tables, masses);
}

void pickRows(const Tables& tables, cudaStream_t stream)
{
	if (tables.pick.instance < 0)
		return;
	//	(robots deeper than kMaxChain: the outward paths in the pick's buffer)
	if (tables.maxDepth > kMaxChain)
		B4_LAUNCH(pickRowsKernel<0>, 1, 32, 0, stream)(tables);
	else
		B4_LAUNCH(pickRowsKernel<kMaxChain>, 1, 32, 0, stream)(tables);
}

void limitRows(const Tables& tables, cudaStream_t stream)
{
	if (!tables.limitRowsOn || tables.numInstances <= 0)
		return;
	B4_LAUNCH_COOP(limitRowsKernel, tables.numInstances, 32,
					(size_t)(std::max(tables.maxFactor, 1) + 32 * (tables.maxDofs + 1)) * sizeof(float), stream)(tables);
}

void couplingRows(const Tables& tables, cudaStream_t stream)
{
	if (tables.robot.numRobots <= 0)
		return;
	//	(robots deeper than kMaxChain: the outward paths in Tables::responseScratch)
	if (tables.maxDepth > kMaxChain)
		B4_LAUNCH(couplingRowsKernel<0>, (tables.robot.numRobots + kBlock - 1) / kBlock, kBlock, 0, stream)(tables);
	else
		B4_LAUNCH(couplingRowsKernel<kMaxChain>, (tables.robot.numRobots + kBlock - 1) / kBlock, kBlock, 0, stream)(tables);
}

void loopRows(const Tables& tables, cudaStream_t stream)
{
	if (tables.robot.numRobots <= 0)
		return;
	//	(robots deeper than kMaxChain: the outward paths in Tables::responseScratch)
	if (tables.maxDepth > kMaxChain)
		B4_LAUNCH_COOP(loopRowsKernel<0>, (tables.robot.numRobots + kLoopWarps - 1) / kLoopWarps, kLoopWarps * 32, 0,
						stream)(tables);
	else
		B4_LAUNCH_COOP(loopRowsKernel<kMaxChain>, (tables.robot.numRobots + kLoopWarps - 1) / kLoopWarps, kLoopWarps * 32,
						0, stream)(tables);
}

void loopPositions(const Tables& tables, cudaStream_t stream)
{
	if (tables.robot.numRobots > 0)
		B4_LAUNCH_COOP(loopPositionsKernel, (tables.robot.numRobots + kLoopWarps - 1) / kLoopWarps, kLoopWarps * 32, 0,
						stream)(tables);
}

void colourRobots(const Tables& tables, const SolveRecord* records, const int* rangeStart, const int* rangeEnd,
				  const ContactConstraint* constraints, const BodyMass* masses, int numColours,
				  unsigned long long* claims, unsigned int* used, int* colours, int* serial, int* stats,
				  cudaStream_t stream)
{
	const int n = tables.numInstances;
	if (n <= 0)
		return;
	static const char* forced = getenv("B4_COLOUR_BLOCKS");
#ifdef __EMSCRIPTEN__
	(void)forced;
	const bool many = true;
#else
	const bool many = forced ? strcmp(forced, "1") != 0 : n > kSingleBlockColourRobots;
#endif
	if (!many)
	{
		B4_LAUNCH_COOP(colourRobotsKernel, 1, kColourThreads, 0, stream)(tables, records, rangeStart, rangeEnd, constraints, masses,
															 numColours, claims, used, colours, serial, stats);
		return;
	}
	//	(robot indices fill the keys' low 32 bits)
	const size_t numResources = (size_t)n + tables.numBodies;
	cudaMemsetAsync(claims, 0xff, numResources * sizeof(unsigned long long), stream);
	cudaMemsetAsync(used, 0, numResources * sizeof(unsigned int), stream);
	cudaMemsetAsync(colours, 0xff, (size_t)n * sizeof(int), stream);  // (-1: uncoloured)
	cudaMemsetAsync(stats, 0, kColourStats * sizeof(int), stream);
	const int threads = 256;
	const int blocks = (n + threads - 1) / threads;
	for (int round = 0; round < kColourRounds; ++round)
	{
		B4_LAUNCH(claimResourcesKernel, blocks, threads, 0, stream)(tables, records, rangeStart, rangeEnd, constraints, masses,
															 round, colours, claims, stats);
		B4_LAUNCH(takeColoursKernel, blocks, threads, 0, stream)(tables, records, rangeStart, rangeEnd, constraints, masses,
														  round, numColours, claims, used, colours, serial, stats);
	}
	B4_LAUNCH(serialLeftKernel, blocks, threads, 0, stream)(tables, colours, serial, stats);
}

void solveSerial(pgsmanifold::Pass pass, const Tables& tables, const SolveRecord* records, const int* sideDofs,
				 const int* rangeStart, const int* rangeEnd, const float* rows, ContactConstraint* constraints,
				 const BodyMass* masses, BodyState* states, const int* serial, const int* stats,
				 const Params& params, cudaStream_t stream)
{
	if (tables.numInstances <= 0)
		return;
#ifdef B4_CPU
	if (!serialsolve::useKernels())
	{
		const int count = stats[1];
		for (int i = 0; i < count; ++i)
		{
			if (pass == pgsmanifold::PASS_WARM_START)
				serialsolve::solveInstance<pgsmanifold::PASS_WARM_START>(tables, serial[i], records, sideDofs, rangeStart,
																		 rangeEnd, rows, constraints, masses, states, params);
			else if (pass == pgsmanifold::PASS_PUSH)
				serialsolve::solveInstance<pgsmanifold::PASS_PUSH>(tables, serial[i], records, sideDofs, rangeStart,
																   rangeEnd, rows, constraints, masses, states, params);
			else if (pass == pgsmanifold::PASS_RELAX)
				serialsolve::solveInstance<pgsmanifold::PASS_RELAX>(tables, serial[i], records, sideDofs, rangeStart,
																	rangeEnd, rows, constraints, masses, states, params);
		}
		return;
	}
#endif
	const size_t shared = (size_t)tables.maxDofs * sizeof(float);
	switch (pass)
	{
		case pgsmanifold::PASS_WARM_START:
			launchSerial<pgsmanifold::PASS_WARM_START>(shared, stream, tables, records, sideDofs, rangeStart, rangeEnd,
														rows, constraints, masses, states, serial, stats, params);
			break;
		case pgsmanifold::PASS_PUSH:
			launchSerial<pgsmanifold::PASS_PUSH>(shared, stream, tables, records, sideDofs, rangeStart, rangeEnd, rows,
												  constraints, masses, states, serial, stats, params);
			break;
		case pgsmanifold::PASS_RELAX:
			launchSerial<pgsmanifold::PASS_RELAX>(shared, stream, tables, records, sideDofs, rangeStart, rangeEnd, rows,
												   constraints, masses, states, serial, stats, params);
			break;
		default:
			break;
	}
}

void solvePass(pgsmanifold::Pass pass, int colour, const Tables& tables, const SolveRecord* records,
			   const int* sideDofs, const int* rangeStart, const int* rangeEnd, const float* rows,
			   ContactConstraint* constraints, const BodyMass* masses, BodyState* states, const Params& params,
			   cudaStream_t stream)
{
	if (tables.numInstances <= 0)
		return;
#ifdef B4_CPU
	if (!serialsolve::useKernels())
	{
		switch (pass)
		{
			case pgsmanifold::PASS_WARM_START:
				serialsolve::solveColour<pgsmanifold::PASS_WARM_START>(tables, records, sideDofs, rangeStart, rangeEnd, rows,
																	   constraints, masses, states, colour, params);
				break;
			case pgsmanifold::PASS_PUSH:
				serialsolve::solveColour<pgsmanifold::PASS_PUSH>(tables, records, sideDofs, rangeStart, rangeEnd, rows,
																 constraints, masses, states, colour, params);
				break;
			case pgsmanifold::PASS_RELAX:
				serialsolve::solveColour<pgsmanifold::PASS_RELAX>(tables, records, sideDofs, rangeStart, rangeEnd, rows,
																  constraints, masses, states, colour, params);
				break;
			case pgsmanifold::PASS_WARM_PUSH:
				serialsolve::solveColour<pgsmanifold::PASS_WARM_PUSH>(tables, records, sideDofs, rangeStart, rangeEnd, rows,
																	  constraints, masses, states, colour, params);
				break;
			default:
				break;
		}
		return;
	}
#endif
	const int blocks = (tables.numInstances + kWarpsPerBlock - 1) / kWarpsPerBlock;
	const size_t shared = (size_t)kWarpsPerBlock * tables.maxDofs * sizeof(float);
	switch (pass)
	{
		case pgsmanifold::PASS_WARM_START:
			launchPass<pgsmanifold::PASS_WARM_START>(blocks, shared, stream, tables, records, sideDofs, rangeStart,
													  rangeEnd, rows, constraints, masses, states, colour, params);
			break;
		case pgsmanifold::PASS_PUSH:
			launchPass<pgsmanifold::PASS_PUSH>(blocks, shared, stream, tables, records, sideDofs, rangeStart, rangeEnd,
												rows, constraints, masses, states, colour, params);
			break;
		case pgsmanifold::PASS_RELAX:
			launchPass<pgsmanifold::PASS_RELAX>(blocks, shared, stream, tables, records, sideDofs, rangeStart,
												 rangeEnd, rows, constraints, masses, states, colour, params);
			break;
		case pgsmanifold::PASS_WARM_PUSH:
			launchPass<pgsmanifold::PASS_WARM_PUSH>(blocks, shared, stream, tables, records, sideDofs, rangeStart,
													 rangeEnd, rows, constraints, masses, states, colour, params);
			break;
		default:  // no restitution for robot manifolds
			break;
	}
}

void cellRecords(int sortSize, const int* gCount, const SolveRecord* records, const ContactConstraint* constraints,
				 const BodyMass* masses, const b4_cuRigidBodyData* bodies, int numInstances, float scale,
				 b4_cuInt4 grid, b4_cuContact4Data* out, b4_cuInt2* sortData, cudaStream_t stream)
{
	if (sortSize > 0)
		B4_LAUNCH(cellRecordsKernel, blocksFor(sortSize), kBlock, 0, stream)(sortSize, gCount, records, constraints, masses,
																	   bodies, numInstances, scale, grid, out, sortData);
}

namespace
{
template <int PassType>
void launchCells(int colour, const Tables& t, const b4_cuContact4Data* batched, const unsigned int* cellCounts,
				 const unsigned int* cellOffsets, const int* batchSizes, b4_cuInt4 grid, const SolveRecord* records,
				 const int* sideDofs, const float* rows, ContactConstraint* constraints, const BodyMass* masses,
				 BodyState* states, const Params& p, cudaStream_t stream)
{
	static const bool globalRows = getenv("B4_ARTICULATION_GLOBAL_ROWS") &&
								   atoi(getenv("B4_ARTICULATION_GLOBAL_ROWS")) != 0;
	const int blocks = grid.x * grid.y * grid.z / 8;
	if (t.maxDofs <= 64 && t.chainStride <= kMaxChain && !globalRows)
		B4_LAUNCH_COOP((solveCellsKernel<PassType, 2>), blocks, kCellWarps * 32, 0, stream)(
			t, batched, cellCounts, cellOffsets, batchSizes, colour, grid, records, sideDofs, rows, constraints, masses,
			states, p);
	else
		B4_LAUNCH_COOP((solveCellsKernel<PassType, 0>), blocks, kCellWarps * 32, 0, stream)(
			t, batched, cellCounts, cellOffsets, batchSizes, colour, grid, records, sideDofs, rows, constraints, masses,
			states, p);
}
}  // namespace

void solveCells(pgsmanifold::Pass pass, int colour, const Tables& tables, const b4_cuContact4Data* batched,
				const unsigned int* cellCounts, const unsigned int* cellOffsets, const int* batchSizes,
				b4_cuInt4 grid, const SolveRecord* records, const int* sideDofs, const float* rows,
				ContactConstraint* constraints, const BodyMass* masses, BodyState* states, const Params& params,
				cudaStream_t stream)
{
	if (tables.numInstances <= 0)
		return;
	switch (pass)
	{
		case pgsmanifold::PASS_WARM_START:
			launchCells<pgsmanifold::PASS_WARM_START>(colour, tables, batched, cellCounts, cellOffsets, batchSizes, grid,
													   records, sideDofs, rows, constraints, masses, states, params,
													   stream);
			break;
		case pgsmanifold::PASS_PUSH:
			launchCells<pgsmanifold::PASS_PUSH>(colour, tables, batched, cellCounts, cellOffsets, batchSizes, grid,
												 records, sideDofs, rows, constraints, masses, states, params, stream);
			break;
		case pgsmanifold::PASS_RELAX:
			launchCells<pgsmanifold::PASS_RELAX>(colour, tables, batched, cellCounts, cellOffsets, batchSizes, grid,
												  records, sideDofs, rows, constraints, masses, states, params, stream);
			break;
		default:  // no restitution for robot manifolds
			break;
	}
}

void solveRowsOnly(pgsmanifold::Pass pass, const Tables& tables, const Params& params, cudaStream_t stream)
{
	if (tables.numInstances <= 0)
		return;
	const size_t shared = (size_t)tables.maxDofs * sizeof(float);
	const int blocks = tables.numInstances;
	switch (pass)
	{
		case pgsmanifold::PASS_WARM_START:
			B4_LAUNCH_COOP(solveRowsKernel<pgsmanifold::PASS_WARM_START>, blocks, 32, shared, stream)(tables, params);
			break;
		case pgsmanifold::PASS_PUSH:
			B4_LAUNCH_COOP(solveRowsKernel<pgsmanifold::PASS_PUSH>, blocks, 32, shared, stream)(tables, params);
			break;
		case pgsmanifold::PASS_RELAX:
			B4_LAUNCH_COOP(solveRowsKernel<pgsmanifold::PASS_RELAX>, blocks, 32, shared, stream)(tables, params);
			break;
		default:
			break;
	}
}

}  // namespace articulation
}  // namespace b4_cuda
