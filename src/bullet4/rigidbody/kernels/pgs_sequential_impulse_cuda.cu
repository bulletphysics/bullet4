// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
Optional sequential-impulse features for the batched PGS contact solver. See the header.

Sign conventions are those of b4_SolveContactCUDA.cu: jacCoeffInv is negative, so an impulse is
-(relVel + b) / K, and a negative b (penetration) pushes the bodies apart.
*/
#include "pgs_sequential_impulse_cuda.h"

#include "bullet4/shared/quat.h"
#include "bullet4/shared/launch.h"

namespace b4_cuda
{
namespace
{
const int kWidth = B4_SOLVER_BATCH_WG_SIZE;
const int kBlock = 64;

inline int blocksFor(int n) { return (n + kBlock - 1) / kBlock; }

__device__ __forceinline__ unsigned int hashKey(int a, int b, int ca, int cb)
{
	unsigned int h = (unsigned int)a * 73856093u ^ (unsigned int)b * 19349663u ^ (unsigned int)(ca + 1) * 83492791u ^
					 (unsigned int)(cb + 1) * 2654435761u;
	h ^= h >> 15;
	h *= 2246822519u;
	h ^= h >> 13;
	return h;
}

__global__ void prepareSplitKernel(int n, const int* gN, const b4_cuContact4Data* contacts, Constraint4* constraints,
								   PgsExtra* extras, PgsSiParams p)
{
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= (gN ? *gN : n))
		return;
	const int points = (int)contacts[i].m_worldNormalOnB.w;
	for (int ic = 0; ic < 4; ++ic)
	{
		float bias = 0.f;
		if (ic < points)
		{
			const float w = contacts[i].m_worldPosB[ic].w;
			const float x = w + p.slop;
			if (x < 0.f)
				bias = fmaxf(x * p.baumgarte * p.invDt, -p.maxCorrection);
			//	The velocity solve has no positional term, but for a point not yet touching: a speculative
			//	contact, free to close the gap in the step.
			constraints[i].m_b[ic] = fmaxf(w, 0.f) * p.invDt;
		}
		extras[i].pseudoBias[ic] = bias;
		extras[i].pseudoRambda[ic] = 0.f;
	}
}

__global__ void warmLookupKernel(int n, const int* gN, const b4_cuContact4Data* contacts, Constraint4* constraints,
								 const PgsWarmEntry* prev, const int* table, int tableMask, PgsSiParams p)
{
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= (gN ? *gN : n))
		return;
	const b4_cuContact4Data& c = contacts[i];
	const int a = abs(c.m_bodyAPtrAndSignBit), b = abs(c.m_bodyBPtrAndSignBit);
	unsigned int slot = hashKey(a, b, c.m_childIndexA, c.m_childIndexB) & tableMask;
	int found = -1;
	for (int probe = 0; probe <= tableMask; ++probe)
	{
		const int idx = table[slot];
		if (idx < 0)
			break;
		const PgsWarmEntry& e = prev[idx];
		if (e.bodyA == a && e.bodyB == b && e.childA == c.m_childIndexA && e.childB == c.m_childIndexB)
		{
			found = idx;
			break;
		}
		slot = (slot + 1) & tableMask;
	}
	if (found < 0)
		return;
	const PgsWarmEntry& e = prev[found];
	const int points = (int)c.m_worldNormalOnB.w;
	float sum = 0.f;
	for (int ic = 0; ic < points && ic < 4; ++ic)
	{
		float best = p.warmTolerance2;
		int match = -1;
		for (int j = 0; j < e.count && j < 4; ++j)
		{
			const float dx = c.m_worldPosB[ic].x - e.pos[j].x, dy = c.m_worldPosB[ic].y - e.pos[j].y,
						dz = c.m_worldPosB[ic].z - e.pos[j].z;
			const float d2 = dx * dx + dy * dy + dz * dz;
			if (d2 < best)
				best = d2, match = j;
		}
		if (match >= 0)
		{
			constraints[i].m_appliedRambdaDt[ic] = e.impulse[match];
			sum += e.impulse[match];
		}
	}
	if (sum > 0.f)
	{
		const float limit = constraints[i].m_linear.w * sum;
		for (int k = 0; k < 2; ++k)
			constraints[i].m_fAppliedRambdaDt[k] = fminf(fmaxf(e.friction[k], -limit), limit);
	}
}

__device__ void warmStartConstraint(Body* gBodies, Shape* gShapes, Constraint4* cs)
{
	const int aIdx = cs->m_bodyA, bIdx = cs->m_bodyB;
	const b4_cuFloat4 posA = gBodies[aIdx].m_pos, posB = gBodies[bIdx].m_pos;
	b4_cuFloat4 linVelA = gBodies[aIdx].m_linVel, angVelA = gBodies[aIdx].m_angVel;
	b4_cuFloat4 linVelB = gBodies[bIdx].m_linVel, angVelB = gBodies[bIdx].m_angVel;
	const float invMassA = gBodies[aIdx].m_invMass, invMassB = gBodies[bIdx].m_invMass;
	const Matrix3x3 invInertiaA = gShapes[aIdx].m_invInertia, invInertiaB = gShapes[bIdx].m_invInertia;

	const auto apply = [&](b4_cuFloat4 linear, b4_cuFloat4 angular0, b4_cuFloat4 angular1, float rambdaDt) {
		linVelA += invMassA * linear * rambdaDt;
		angVelA += b4_cuMtMul1(invInertiaA, angular0) * rambdaDt;
		linVelB += invMassB * (-linear) * rambdaDt;
		angVelB += b4_cuMtMul1(invInertiaB, angular1) * rambdaDt;
	};

	for (int ic = 0; ic < 4; ++ic)
	{
		const float rambdaDt = cs->m_appliedRambdaDt[ic];
		if (cs->m_jacCoeffInv[ic] == 0.f || rambdaDt == 0.f)
			continue;
		b4_cuFloat4 linear, angular0, angular1;
		setLinearAndAngular(-cs->m_linear, cs->m_worldPos[ic] - posA, cs->m_worldPos[ic] - posB, &linear, &angular0,
							&angular1);
		apply(linear, angular0, angular1, rambdaDt);
	}
	if (cs->m_fJacCoeffInv[0] != 0.f || cs->m_fJacCoeffInv[1] != 0.f)
	{
		const b4_cuFloat4 n = -cs->m_linear;
		b4_cuFloat4 tangent[2];
		btPlaneSpace1(&n, &tangent[0], &tangent[1]);
		for (int k = 0; k < 2; ++k)
		{
			if (cs->m_fAppliedRambdaDt[k] == 0.f)
				continue;
			b4_cuFloat4 linear, angular0, angular1;
			setLinearAndAngular(tangent[k], cs->m_center - posA, cs->m_center - posB, &linear, &angular0, &angular1);
			apply(linear, angular0, angular1, cs->m_fAppliedRambdaDt[k]);
		}
	}

	if (invMassA != 0.f)
		gBodies[aIdx].m_linVel = linVelA, gBodies[aIdx].m_angVel = angVelA;
	if (invMassB != 0.f)
		gBodies[bIdx].m_linVel = linVelB, gBodies[bIdx].m_angVel = angVelB;
}

__device__ void solvePseudoConstraint(Body* gBodies, Shape* gShapes, Constraint4* cs, PgsExtra* ex,
									  PgsPseudoVelocity* pseudo)
{
	const int aIdx = cs->m_bodyA, bIdx = cs->m_bodyB;
	const b4_cuFloat4 posA = gBodies[aIdx].m_pos, posB = gBodies[bIdx].m_pos;
	b4_cuFloat4 linVelA = pseudo[aIdx].v, angVelA = pseudo[aIdx].w;
	b4_cuFloat4 linVelB = pseudo[bIdx].v, angVelB = pseudo[bIdx].w;
	const float invMassA = gBodies[aIdx].m_invMass, invMassB = gBodies[bIdx].m_invMass;
	const Matrix3x3 invInertiaA = gShapes[aIdx].m_invInertia, invInertiaB = gShapes[bIdx].m_invInertia;

	for (int ic = 0; ic < 4; ++ic)
	{
		if (cs->m_jacCoeffInv[ic] == 0.f)
			continue;
		b4_cuFloat4 linear, angular0, angular1;
		setLinearAndAngular(-cs->m_linear, cs->m_worldPos[ic] - posA, cs->m_worldPos[ic] - posB, &linear, &angular0,
							&angular1);
		float rambdaDt = calcRelVel(cs->m_linear, -cs->m_linear, angular0, angular1, linVelA, angVelA, linVelB, angVelB) +
						 ex->pseudoBias[ic];
		rambdaDt *= cs->m_jacCoeffInv[ic];
		const float prev = ex->pseudoRambda[ic];
		const float updated = fmaxf(prev + rambdaDt, 0.f);
		rambdaDt = updated - prev;
		ex->pseudoRambda[ic] = updated;

		linVelA += invMassA * linear * rambdaDt;
		angVelA += b4_cuMtMul1(invInertiaA, angular0) * rambdaDt;
		linVelB += invMassB * (-linear) * rambdaDt;
		angVelB += b4_cuMtMul1(invInertiaB, angular1) * rambdaDt;
	}
	if (invMassA != 0.f)
		pseudo[aIdx].v = linVelA, pseudo[aIdx].w = angVelA;
	if (invMassB != 0.f)
		pseudo[bIdx].v = linVelB, pseudo[bIdx].w = angVelB;
}

//	The cell walk of batchSolveKernelContactImpl: one warp per cell of the colour.
template <class Fn>
__device__ void walkCells(Constraint4* gConstraints, int* gN, int* gOffsets, int* batchSizes, int cellBatch,
						  b4_cuInt4 nSplit, Fn fn)
{
	const int lIdx = threadIdx.x;
	const int wgIdx = blockIdx.x;
	if (wgIdx >= nSplit.x * nSplit.y * nSplit.z / 8)
		return;
	const int zIdx = (wgIdx / ((nSplit.x * nSplit.y) / 4)) * 2 + ((cellBatch & 4) >> 2);
	const int remain = (wgIdx % ((nSplit.x * nSplit.y) / 4));
	const int yIdx = (remain / (nSplit.x / 2)) * 2 + ((cellBatch & 2) >> 1);
	const int xIdx = (remain % (nSplit.x / 2)) * 2 + (cellBatch & 1);
	const int cellIdx = xIdx + yIdx * nSplit.x + zIdx * (nSplit.x * nSplit.y);
	if (gN[cellIdx] == 0)
		return;
	const int maxBatch = batchSizes[cellIdx];
	const int start = gOffsets[cellIdx];
	const int end = start + gN[cellIdx];
	int idx = start + lIdx;
	for (int batch = 0; batch < maxBatch; ++batch)
	{
		for (; idx < end && gConstraints[idx].m_batchIdx == batch; idx += kWidth)
			fn(idx);
		__syncwarp();
	}
}

__global__ __launch_bounds__(kWidth) void warmStartKernel(Body* gBodies, Shape* gShapes, Constraint4* gConstraints,
														int* gN, int* gOffsets, int* batchSizes, int cellBatch,
														b4_cuInt4 nSplit)
{
	walkCells(gConstraints, gN, gOffsets, batchSizes, cellBatch, nSplit,
			  [&](int idx) { warmStartConstraint(gBodies, gShapes, &gConstraints[idx]); });
}

__global__ __launch_bounds__(kWidth) void solvePseudoKernel(Body* gBodies, Shape* gShapes, Constraint4* gConstraints,
														  PgsExtra* extras, PgsPseudoVelocity* pseudo, int* gN,
														  int* gOffsets, int* batchSizes, int cellBatch,
														  b4_cuInt4 nSplit)
{
	walkCells(gConstraints, gN, gOffsets, batchSizes, cellBatch, nSplit, [&](int idx) {
		solvePseudoConstraint(gBodies, gShapes, &gConstraints[idx], &extras[idx], pseudo);
	});
}

__global__ void storeWarmKernel(int n, const int* gN, const b4_cuContact4Data* contacts, const Constraint4* constraints,
								PgsWarmEntry* cache, int* table, int tableMask)
{
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= (gN ? *gN : n))
		return;
	const b4_cuContact4Data& c = contacts[i];
	PgsWarmEntry e;
	e.bodyA = abs(c.m_bodyAPtrAndSignBit);
	e.bodyB = abs(c.m_bodyBPtrAndSignBit);
	e.childA = c.m_childIndexA;
	e.childB = c.m_childIndexB;
	e.count = (int)c.m_worldNormalOnB.w;
	e.pad = 0;
	for (int k = 0; k < 4; ++k)
		e.pos[k] = c.m_worldPosB[k], e.impulse[k] = constraints[i].m_appliedRambdaDt[k];
	e.friction[0] = constraints[i].m_fAppliedRambdaDt[0];
	e.friction[1] = constraints[i].m_fAppliedRambdaDt[1];
	cache[i] = e;
	unsigned int slot = hashKey(e.bodyA, e.bodyB, e.childA, e.childB) & tableMask;
	while (atomicCAS(&table[slot], -1, i) != -1)
		slot = (slot + 1) & tableMask;
}

__global__ void postIntegrateKernel(int n, b4_cuRigidBodyData_t* bodies, const PgsPseudoVelocity* pseudo, float dt,
									float linearDamping)
{
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n || bodies[i].m_invMass == 0.f)
		return;
	if (linearDamping > 0.f)
	{
		const float s = expf(-linearDamping * dt);
		bodies[i].m_linVel.x *= s, bodies[i].m_linVel.y *= s, bodies[i].m_linVel.z *= s;
	}
	if (pseudo)
	{
		bodies[i].m_pos += pseudo[i].v * dt;
		const b4_cuFloat4 w = pseudo[i].w;
		const b4_cuQuat q = bodies[i].m_quat;
		b4_cuQuat dq;
		dq.x = 0.5f * dt * w.x, dq.y = 0.5f * dt * w.y, dq.z = 0.5f * dt * w.z, dq.w = 0.f;
		const b4_cuQuat r = b4_cuQuatMul(dq, q);
		b4_cuQuat out;
		out.x = q.x + r.x, out.y = q.y + r.y, out.z = q.z + r.z, out.w = q.w + r.w;
		bodies[i].m_quat = b4_cuQuatNormalized(out);
	}
}

__global__ void saveStartKernel(int n, const b4_cuRigidBodyData_t* bodies, PgsStartBody* start)
{
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < n)
		start[i].pos = bodies[i].m_pos, start[i].quat = bodies[i].m_quat;
}

__global__ void saveSubKernel(int n, const int* gN, const b4_cuContact4Data* contacts, const Constraint4* constraints,
							  const b4_cuRigidBodyData_t* bodies, PgsSubData* sub)
{
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= (gN ? *gN : n))
		return;
	const b4_cuContact4Data& c = contacts[i];
	const b4_cuFloat4 posA = bodies[abs(c.m_bodyAPtrAndSignBit)].m_pos, posB = bodies[abs(c.m_bodyBPtrAndSignBit)].m_pos;
	for (int k = 0; k < 4; ++k)
	{
		sub[i].rA[k] = c.m_worldPosB[k] - posA;
		sub[i].rB[k] = c.m_worldPosB[k] - posB;
		sub[i].w0[k] = c.m_worldPosB[k].w;
	}
	sub[i].cA = constraints[i].m_center - posA;
}

__device__ __forceinline__ b4_cuFloat4 rotateBy(const b4_cuQuat& q, const b4_cuQuat& q0, b4_cuFloat4 v)
{
	//	The rotation the body has made since the start of the step, applied to v.
	const b4_cuQuat d = b4_cuQuatMul(q, b4_cuQuatInvert(q0));
	return b4_cuQuatRotate(d, b4_cuMakeFloat4(v.x, v.y, v.z, 0.f));
}

__global__ void updateSubKernel(int n, const int* gN, Constraint4* constraints, PgsExtra* extras, const PgsSubData* sub,
								const PgsStartBody* start, const b4_cuRigidBodyData_t* bodies, PgsSubParams p)
{
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= (gN ? *gN : n))
		return;
	Constraint4& cs = constraints[i];
	const int a = cs.m_bodyA, b = cs.m_bodyB;
	const b4_cuFloat4 posA = bodies[a].m_pos, posB = bodies[b].m_pos;
	const b4_cuFloat4 n3 = cs.m_linear;  // normal on B: points from B towards A
	for (int k = 0; k < 4; ++k)
	{
		if (cs.m_jacCoeffInv[k] == 0.f)
			continue;
		const b4_cuFloat4 rA0 = sub[i].rA[k], rB0 = sub[i].rB[k];
		const b4_cuFloat4 rA = rotateBy(bodies[a].m_quat, start[a].quat, rA0);
		const b4_cuFloat4 rB = rotateBy(bodies[b].m_quat, start[b].quat, rB0);
		const b4_cuFloat4 xA = posA + rA, xB = posB + rB;
		const b4_cuFloat4 x0A = start[a].pos + rA0, x0B = start[b].pos + rB0;
		const float moved = n3.x * ((xA.x - xB.x) - (x0A.x - x0B.x)) + n3.y * ((xA.y - xB.y) - (x0A.y - x0B.y)) +
							n3.z * ((xA.z - xB.z) - (x0A.z - x0B.z));
		const float sep = sub[i].w0[k] + moved;
		cs.m_worldPos[k] = xA;
		if (p.split)
		{
			const float x = sep + p.slop;
			extras[i].pseudoBias[k] = x < 0.f ? fmaxf(x * p.baumgarte * p.invDt, -p.maxCorrection) : 0.f;
			extras[i].pseudoRambda[k] = 0.f;
			cs.m_b[k] = fmaxf(sep, 0.f) * p.invDt;
		}
		else
			cs.m_b[k] = (fmaxf(sep, 0.f) + (fminf(sep, 0.f) + p.drift) * p.coeff) * p.invDt;
		if (!p.warm)
			cs.m_appliedRambdaDt[k] = 0.f;
	}
	cs.m_center = posA + rotateBy(bodies[a].m_quat, start[a].quat, sub[i].cA);
	if (!p.warm)
		cs.m_fAppliedRambdaDt[0] = cs.m_fAppliedRambdaDt[1] = 0.f;
}

}  // namespace

void PgsSaveStart(int numBodies, const b4_cuRigidBodyData_t* bodies, PgsStartBody* start, cudaStream_t stream)
{
	if (numBodies > 0)
		B4_LAUNCH(saveStartKernel, blocksFor(numBodies), kBlock, 0, stream)(numBodies, bodies, start);
}

void PgsSaveSub(int launchCount, int n, const int* gN, const b4_cuContact4Data* contacts,
				const Constraint4* constraints, const b4_cuRigidBodyData_t* bodies, PgsSubData* sub,
				cudaStream_t stream)
{
	if (launchCount > 0)
		B4_LAUNCH(saveSubKernel, blocksFor(launchCount), kBlock, 0, stream)(n, gN, contacts, constraints, bodies, sub);
}

void PgsUpdateSub(int launchCount, int n, const int* gN, Constraint4* constraints, PgsExtra* extras,
				  const PgsSubData* sub, const PgsStartBody* start, const b4_cuRigidBodyData_t* bodies,
				  PgsSubParams p, cudaStream_t stream)
{
	if (launchCount > 0)
		B4_LAUNCH(updateSubKernel, blocksFor(launchCount), kBlock, 0, stream)(n, gN, constraints, extras, sub, start, bodies,
																	   p);
}

void PgsPrepareSplit(int launchCount, int n, const int* gN, const b4_cuContact4Data* contacts, Constraint4* constraints,
					 PgsExtra* extras, PgsSiParams p, cudaStream_t stream)
{
	if (launchCount > 0)
		B4_LAUNCH(prepareSplitKernel, blocksFor(launchCount), kBlock, 0, stream)(n, gN, contacts, constraints, extras, p);
}

void PgsWarmLookup(int launchCount, int n, const int* gN, const b4_cuContact4Data* contacts, Constraint4* constraints,
				   const PgsWarmEntry* prev, const int* table, int tableMask, PgsSiParams p, cudaStream_t stream)
{
	if (launchCount > 0)
		B4_LAUNCH(warmLookupKernel, blocksFor(launchCount), kBlock, 0, stream)(n, gN, contacts, constraints, prev, table,
																		tableMask, p);
}

void PgsWarmStartApply(int blocks, Body* bodies, Shape* shapes, Constraint4* constraints, int* gN, int* gOffsets,
					   int* batchSizes, int cellBatch, b4_cuInt4 nSplit, cudaStream_t stream)
{
	B4_LAUNCH_COOP(warmStartKernel, blocks, kWidth, 0, stream)(bodies, shapes, constraints, gN, gOffsets, batchSizes, cellBatch,
												   nSplit);
}

void PgsSolvePseudo(int blocks, Body* bodies, Shape* shapes, Constraint4* constraints, PgsExtra* extras,
					PgsPseudoVelocity* pseudo, int* gN, int* gOffsets, int* batchSizes, int cellBatch, b4_cuInt4 nSplit,
					cudaStream_t stream)
{
	B4_LAUNCH_COOP(solvePseudoKernel, blocks, kWidth, 0, stream)(bodies, shapes, constraints, extras, pseudo, gN, gOffsets,
													 batchSizes, cellBatch, nSplit);
}

void PgsStoreWarm(int launchCount, int n, const int* gN, const b4_cuContact4Data* contacts,
				  const Constraint4* constraints, PgsWarmEntry* cache, int* table, int tableMask, cudaStream_t stream)
{
	if (launchCount > 0)
		B4_LAUNCH(storeWarmKernel, blocksFor(launchCount), kBlock, 0, stream)(n, gN, contacts, constraints, cache, table,
																	   tableMask);
}

void PgsPostIntegrate(int numBodies, b4_cuRigidBodyData_t* bodies, const PgsPseudoVelocity* pseudo, float dt,
					  float linearDamping, cudaStream_t stream)
{
	if (numBodies > 0)
		B4_LAUNCH(postIntegrateKernel, blocksFor(numBodies), kBlock, 0, stream)(numBodies, bodies, pseudo, dt, linearDamping);
}

}  // namespace b4_cuda
