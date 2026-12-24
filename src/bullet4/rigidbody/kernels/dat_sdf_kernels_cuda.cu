// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
The SDF DAT's kernels (b4_DatSdfKernelsCUDA.h): the Warp prototype's one for one, with its arithmetic in the same
order (b4_DatMathCUDA.cuh): without contractions CUDA and the CPU engine compute the same bits. Warp's integer
division and modulo of non-negative ints are C's; its float-to-int conversions truncate; its atomic min of a float
that may be negative is a compare-and-swap loop (atomicMinFloat), the others act on non-negative floats (their bits
order as ints) or on integers - every result is the same whatever order the threads come in.
*/
#include <cub/device/device_scan.cuh>  //	(first: MMP's headers define names CCCL's use)

#include "dat_sdf_kernels_cuda.h"
#include "dat_math_cuda.cuh"

#include "bullet4/common/status.h"
#include "bullet4/shared/launch.h"

#include <algorithm>

namespace b4_cuda
{
namespace dat
{
namespace sdf
{
namespace
{
constexpr float kLsScale = 1073741824.f;  //	2^30: the least-squares sums as int64s (sums the same every run)
constexpr float kHoldBound = 1.0e-30f;    //	a held body's bound: scaleBack keeps it where it started, its velocity kept

B4_CUDA_DEV float signf(float x) { return x < 0.f ? -1.f : 1.f; }
B4_CUDA_DEV int imin(int a, int b) { return a < b ? a : b; }

//	(an atomic min of a float of either sign, as Warp's: the smaller by <)
B4_CUDA_DEV void atomicMinFloat(float* a, float v)
{
	int* bits = reinterpret_cast<int*>(a);
	int old = *bits;
	for (;;)
	{
		const float current = __int_as_float(old);
		if (!(v < current))
			return;
		const int seen = atomicCAS(bits, old, __float_as_int(v));
		if (seen == old)
			return;
		old = seen;
	}
}
B4_CUDA_DEV void atomicAddInt64(long long* a, long long v)
{
	atomicAdd(reinterpret_cast<unsigned long long*>(a), static_cast<unsigned long long>(v));
}

B4_CUDA_DEV bool closed(const int* gate) { return gate && *gate <= 0; }

B4_CUDA_DEV int bodyWorld(int b, int firstPlate, int perWorld)
{
	return b < firstPlate ? b : (b - firstPlate) / perWorld;
}

B4_CUDA_DEV V3 point(const b4_cuFloat4* p, int i) { return v3(p[i]); }

//	A box's signed distance at p (its frame) and its gradient.
B4_CUDA_DEV float boxPhi(V3 half, V3 p, V3* grad)
{
	const V3 q = {fabsf(p.x) - half.x, fabsf(p.y) - half.y, fabsf(p.z) - half.z};
	const V3 o = {mx(q.x, 0.f), mx(q.y, 0.f), mx(q.z, 0.f)};
	const float lo = len3(o);
	const V3 s = {signf(p.x), signf(p.y), signf(p.z)};
	if (lo > 0.f)
	{
		const V3 u = o / lo;
		*grad = {u.x * s.x, u.y * s.y, u.z * s.z};
		return lo;
	}
	const float m = mx(q.x, mx(q.y, q.z));
	V3 g = {0.f, 0.f, s.z};
	if (q.x >= q.y && q.x >= q.z)
		g = {s.x, 0.f, 0.f};
	else if (q.y >= q.z)
		g = {0.f, s.y, 0.f};
	*grad = g;
	return m;
}

//	The plate's signed distance at p (its frame) and its gradient: trilinear in the grid; outside it, the distance to
//	the grid's edge on top of the edge's value.
B4_CUDA_DEV float gridPhi(const Shapes& s, V3 p, V3* grad)
{
	const int nx = s.nx, ny = s.ny, nz = s.nz;
	const V3 origin = {s.originX, s.originY, s.originZ};
	const float voxel = s.voxel;
	const V3 g = (p - origin) / voxel;
	const V3 c = {clampf(g.x, 0.f, float(nx - 1)), clampf(g.y, 0.f, float(ny - 1)), clampf(g.z, 0.f, float(nz - 1))};
	const int i = imin(int(c.x), nx - 2);
	const int j = imin(int(c.y), ny - 2);
	const int k = imin(int(c.z), nz - 2);
	const float fx = c.x - float(i);
	const float fy = c.y - float(j);
	const float fz = c.z - float(k);
	const float* sdf = s.grid;
	auto at = [&](int x, int y, int z) { return sdf[((size_t)x * ny + y) * nz + z]; };
	const float v000 = at(i, j, k);
	const float v100 = at(i + 1, j, k);
	const float v010 = at(i, j + 1, k);
	const float v110 = at(i + 1, j + 1, k);
	const float v001 = at(i, j, k + 1);
	const float v101 = at(i + 1, j, k + 1);
	const float v011 = at(i, j + 1, k + 1);
	const float v111 = at(i + 1, j + 1, k + 1);
	const float v00 = v000 * (1.f - fx) + v100 * fx;
	const float v10 = v010 * (1.f - fx) + v110 * fx;
	const float v01 = v001 * (1.f - fx) + v101 * fx;
	const float v11 = v011 * (1.f - fx) + v111 * fx;
	const float v0 = v00 * (1.f - fy) + v10 * fy;
	const float v1 = v01 * (1.f - fy) + v11 * fy;
	float value = v0 * (1.f - fz) + v1 * fz;
	const float dx = (v100 - v000) * (1.f - fy) * (1.f - fz) + (v110 - v010) * fy * (1.f - fz) +
					 (v101 - v001) * (1.f - fy) * fz + (v111 - v011) * fy * fz;
	const float dy = (v010 - v000) * (1.f - fx) * (1.f - fz) + (v110 - v100) * fx * (1.f - fz) +
					 (v011 - v001) * (1.f - fx) * fz + (v111 - v101) * fx * fz;
	const float dz = (v001 - v000) * (1.f - fx) * (1.f - fy) + (v101 - v100) * fx * (1.f - fy) +
					 (v011 - v010) * (1.f - fx) * fy + (v111 - v110) * fx * fy;
	V3 gr = V3{dx, dy, dz} / voxel;
	const V3 out = (g - c) * voxel;
	const float dOut = len3(out);
	if (dOut > 0.f)
	{
		value = value + dOut;
		gr = out / dOut;
	}
	*grad = gr;
	return value;
}

//	A body's signed distance at p, in its frame: a table's box, a plate's grid.
B4_CUDA_DEV float bodyPhi(int table, const Shapes& s, V3 p, V3* grad)
{
	if (table != 0)
		return boxPhi(V3{s.halfX, s.halfY, s.halfZ}, p, grad);
	return gridPhi(s, p, grad);
}

B4_CUDA_DEV V3 bodyPos(const b4_cuRigidBodyData* bodies, int b) { return v3(bodies[b].m_pos); }
B4_CUDA_DEV Q bodyQuat(const b4_cuRigidBodyData* bodies, int b) { return q4(bodies[b].m_quat); }
B4_CUDA_DEV bool fixedBody(const b4_cuRigidBodyData* bodies, const BodyBuffers& bb, int b)
{
	return bodies[b].m_invMass <= 0.f || bb.fallback[b] != 0;
}

//	Bodies a (a plate) and b (a plate, or a table) within the reach of each other: bounding spheres; a plate's
//	sphere against a table's box.
B4_CUDA_DEV bool pairNear(int b, const Shapes& s, V3 pa, V3 pb, Q qb, float reach)
{
	const float radius = s.plateRadius;
	if (b < s.firstPlate)
	{
		V3 g;
		const float d = boxPhi(V3{s.halfX, s.halfY, s.halfZ}, qrotateInv(qb, pa - pb), &g);
		return d < radius + reach;
	}
	return len3(pa - pb) < 2.f * radius + reach;
}

//	Group u of the checked pairs' sides: its pair (into *c), the point's body and the surface's (the pair's first's
//	points against the second, then the second's against the first), the group's index in its side.
B4_CUDA_DEV void groupSide(int u, int per, const Shapes& s, const int* nearPairs, int* c, int* a, int* b, int* d, int* j)
{
	const int k = u / (2 * per);
	*d = (u / per) % 2;
	*j = u % per;
	*c = nearPairs[k];
	*a = s.cand[2 * *c];
	*b = s.cand[2 * *c + 1];
	if (*d == 1)
	{
		*a = s.cand[2 * *c + 1];
		*b = s.cand[2 * *c];
	}
}

//	The items a launch over room covers: per x *count of them (count on the device), at most room.
B4_CUDA_DEV int liveCount(int room, const int* count, int per)
{
	const long long live = (long long)per * (long long)count[0];
	return live < (long long)room ? (int)live : room;
}

#define B4_STRIDE(i, n) for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < (n); i += gridDim.x * blockDim.x)

__global__ void datSdfBodyMotion(int numBodies, const b4_cuRigidBodyData* bodies, BodyBuffers bb, Bodies sb,
								 int firstPlate, int perWorld, Step* step)
{
	const int b = blockIdx.x * blockDim.x + threadIdx.x;
	if (b >= numBodies)
		return;
	sb.motion[b] = 0.f;
	if (bodies[b].m_invMass <= 0.f)
		return;
	V3 axis;
	const float angle = rotationDelta(q4(bb.quat0[b]), bodyQuat(bodies, b), &axis);
	const float m = len3(bodyPos(bodies, b) - v3(bb.pos0[b])) + fabsf(angle) * bb.radius[b];
	sb.motion[b] = m;
	atomicMaxPositive(sb.worldMotion + bodyWorld(b, firstPlate, perWorld), m);
	atomicMax(&step->motionUm, int(mn(m, 1.f) * 1.0e6f));
}

__global__ void datSdfPartnerMotion(Shapes s, Candidates cand, Bodies sb)
{
	const int c = blockIdx.x * blockDim.x + threadIdx.x;
	if (c >= s.numCand || cand.flags[c] == 0)
		return;
	const int a = s.cand[2 * c], b = s.cand[2 * c + 1];
	if (a < s.firstPlate || b < s.firstPlate)
		return;
	atomicMaxPositive(sb.partner + a, mx(sb.motion[b], sb.partnerPrev[b]));
	atomicMaxPositive(sb.partner + b, mx(sb.motion[a], sb.partnerPrev[a]));
}

__global__ void datSdfBodyBounds(int numBodies, const b4_cuRigidBodyData* bodies, BodyBuffers bb, Bodies sb,
								 float slack, float floor, float cap, float tableMotion, float partnerScale,
								 int firstPlate, int perWorld, Step* step)
{
	const int b = blockIdx.x * blockDim.x + threadIdx.x;
	if (b >= numBodies)
		return;
	if (bodies[b].m_invMass <= 0.f)
	{
		sb.bound[b] = 0.f;
		sb.jump[b] = 0.f;
		return;
	}
	const float m = sb.motion[b];
	float mb = (1.f + slack) * m + tableMotion * sb.worldMotion[bodyWorld(b, firstPlate, perWorld)] + floor;
	mb = mb + partnerScale * sb.partner[b];
	if (mb > cap)
	{
		mb = cap;
		atomicAdd(&step->held, 1);
	}
	sb.bound[b] = mb;
	V3 jaxis;
	const float jangle = rotationDelta(q4(sb.endQuat[b]), q4(bb.quat0[b]), &jaxis);
	sb.jump[b] = len3(v3(bb.pos0[b]) - v3(sb.endPos[b])) + fabsf(jangle) * bb.radius[b];
}

__global__ void datSdfPairBudget(Shapes s, BodyBuffers bb, Bodies sb, Candidates cand, float clearance, float maxReach)
{
	const int c = blockIdx.x * blockDim.x + threadIdx.x;
	if (c >= s.numCand)
		return;
	const int a = s.cand[2 * c], b = s.cand[2 * c + 1];
	if (cand.flags[c] != 0)
		cand.budget[c] = mn(cand.pairMin[c], maxReach) - cand.spent[c];
	float sphere = 0.f;
	const V3 pa = v3(bb.pos0[a]), pb = v3(bb.pos0[b]);
	if (b < s.firstPlate)
	{
		V3 g;
		const float d = boxPhi(V3{s.halfX, s.halfY, s.halfZ}, qrotateInv(q4(bb.quat0[b]), pa - pb), &g);
		sphere = d - s.plateRadius;
	}
	else
		sphere = len3(pa - pb) - 2.f * s.plateRadius;
	const float left = mx(cand.budget[c] - sb.jump[a] - sb.jump[b], sphere) - sb.bound[a] - sb.bound[b];
	cand.flags[c] = 0;
	if (left >= clearance)
		cand.budget[c] = left;
	else
	{
		cand.flags[c] = 1;
		cand.pairMin[c] = 1.0e30f;
		cand.spent[c] = sb.bound[a] + sb.bound[b];
	}
}

__global__ void datSdfCompactCount(int n, const int* flags, const int* scan, int* out, int* count)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n)
		return;
	if (flags[i] != 0)
		out[scan[i] - 1] = i;
	if (i == n - 1)
		count[0] = scan[i];
}

//	Per group of a checked side: which of its samples are within reach of the other's surface, and the least distance
//	of any (the pair's pairMin).
__global__ void datSdfSideEval(int group, Shapes s, BodyBuffers bb, Bodies sb, Candidates cand, float clearance,
							   float maxReach, const Step* step, Sides sides)
{
	const int nPoints = s.numPoints;
	const int per = (nPoints + group - 1) / group;
	const int live = 2 * per * imin(step->checked, sides.room);
	B4_STRIDE(u, live)
	{
		int c, a, b, d, j;
		groupSide(u, per, s, cand.nearPairs, &c, &a, &b, &d, &j);
		const int i0 = j * group;
		int i1 = imin(i0 + group, nPoints);
		if (a < s.firstPlate)  //	a table's points: along its box's edges
			i1 = imin(i1, s.numTablePoints);
		const float thr = mn(sb.bound[a] + sb.bound[b] + clearance, maxReach);
		const int table = b < s.firstPlate ? 1 : 0;
		const V3 pa = v3(bb.pos0[a]);
		const Q qa = q4(bb.quat0[a]);
		const V3 pb = v3(bb.pos0[b]);
		const Q qb = q4(bb.quat0[b]);
		float least = maxReach;
		unsigned int mask = 0u;
		int cnt = 0;
		for (int i = i0; i < i1; i++)
		{
			const V3 x = a >= s.firstPlate ? point(s.points, i) : point(s.tablePoints, i);
			const V3 y = qrotateInv(qb, pa + qrotate(qa, x) - pb);
			V3 gr;
			const float phi = bodyPhi(table, s, y, &gr);
			least = mn(least, phi);
			if (phi < thr)
			{
				mask = mask | (1u << (unsigned int)(i - i0));
				cnt += 1;
			}
		}
		sides.masks[u] = mask;
		if (cnt)
			atomicAdd(sides.count + u / per, cnt);
		if (least < cand.pairMin[c])
			atomicMinFloat(cand.pairMin + c, least);
	}
}

__global__ void datSdfHoldPastRoom(Shapes s, Candidates cand, Bodies sb, Sides sides, const Step* step, int* dropped)
{
	const int k = sides.room + blockIdx.x * blockDim.x + threadIdx.x;
	if (k >= step->checked)
		return;
	const int c = cand.nearPairs[k];
	sb.hold[s.cand[2 * c]] = 1;
	sb.hold[s.cand[2 * c + 1]] = 1;
	atomicAdd(dropped, 1);
}

__global__ void datSdfPairTotal(int numSides, Sides sides, int room, Step* step, int* dropped)
{
	if (blockIdx.x != 0 || threadIdx.x != 0)
		return;
	const int found = numSides > 0 ? sides.scan[numSides - 1] : 0;
	step->found = found;
	step->pairs = imin(found, room);
	if (found > room)
		atomicAdd(dropped, found - room);
}

//	A side's groups' first point pairs in the side (sides.count's order: in group order): one block a side, a scan of
//	the groups' counts in chunks of its threads.
constexpr int kSideThreads = 128;
__global__ void datSdfSideOffsets(int group, int numPoints, Sides sides, const Step* step)
{
	__shared__ int scan[kSideThreads];
	const int per = (numPoints + group - 1) / group;
	const int live = 2 * imin(step->checked, sides.room);
	for (int side = blockIdx.x; side < live; side += gridDim.x)
	{
		if (sides.count[side] == 0)  //	(the same for the whole block)
			continue;
		int base = 0;
		for (int j0 = 0; j0 < per; j0 += blockDim.x)
		{
			const int j = j0 + threadIdx.x;
			const size_t u = (size_t)side * per + j;
			const int n = j < per ? __popc(sides.masks[u]) : 0;
			scan[threadIdx.x] = n;
			__syncthreads();
			for (int off = 1; off < (int)blockDim.x; off <<= 1)
			{
				const int v = (int)threadIdx.x >= off ? scan[threadIdx.x - off] : 0;
				__syncthreads();
				scan[threadIdx.x] += v;
				__syncthreads();
			}
			if (j < per)
				sides.offset[u] = (unsigned int)(base + scan[threadIdx.x] - n);
			base += scan[blockDim.x - 1];
			__syncthreads();
		}
	}
}

//	Point i of body a against body b's surface, as pair j.
B4_CUDA_DEV void writeOne(int a, int b, int i, int j, const Shapes& s, const b4_cuRigidBodyData* bodies,
						   const BodyBuffers& bb, float skin, float gamma, int samples, float clearance, float shareLo,
						   const PairBuffers& pairs, b4_cuFloat4* pts)
{
	const int table = b < s.firstPlate ? 1 : 0;
	const V3 pt = a >= s.firstPlate ? point(s.points, i) : point(s.tablePoints, i);
	const V3 o = v3(bb.pos0[a]);  //	(relative to a's start: float32 precision)
	const Q qa0 = q4(bb.quat0[a]);
	const Q qb0 = q4(bb.quat0[b]);
	const V3 ra0 = qrotate(qa0, pt);
	const V3 xa0 = ra0;
	const V3 y = qrotateInv(qb0, (o + xa0) - v3(bb.pos0[b]));
	V3 g;
	const float phi = bodyPhi(table, s, y, &g);
	const float gl = len3(g);
	if (gl > 1.0e-6f)
		g = g / gl;
	else
		g = V3{0.f, 0.f, 1.f};
	const V3 cB = y - (phi - clearance) * g;  //	the closest point on b's surface (b's frame), out by the clearance
	const V3 n = -qrotate(qb0, g);            //	from a's point to b's surface (A to B)
	const V3 cb0 = v3(bb.pos0[b]) - o;
	const V3 rb0 = qrotate(qb0, cB);
	const V3 dxa = bodyPos(bodies, a) - v3(bb.pos0[a]);
	const V3 dxb = bodyPos(bodies, b) - v3(bb.pos0[b]);
	const Q qa1 = bodyQuat(bodies, a);
	const Q qb1 = bodyQuat(bodies, b);
	V3 axisA, axisB;
	const float angleA = rotationDelta(qa0, qa1, &axisA);
	const float angleB = rotationDelta(qb0, qb1, &axisB);
	const float maxA = dot3(n, xa0);
	const float minB = dot3(n, cb0 + rb0);
	const float approachA = mx(0.f, dot3(n, dxa + qrotate(qa1, pt) - ra0));
	const float approachB = mx(0.f, -dot3(n, dxb + qrotate(qb1, cB) - rb0));
	const bool dynamicB = bodies[b].m_invMass > 0.f;
	float share = 1.f;
	if (dynamicB)
	{
		share = 0.5f;
		if (approachA + approachB > 0.f)
			share = clampf(approachA / (approachA + approachB), shareLo, 1.f - shareLo);
	}
	int* pair = pairs.body + 8 * (size_t)j;
	pair[0] = a;
	pair[1] = b;
	pair[2] = 2 * j;
	pair[3] = 2 * j + 1;
	pair[4] = 2 * j + 1;
	pair[5] = 2 * j + 2;
	pair[6] = -1;  //	(points, not a compound child's hull)
	pair[7] = -1;
	store(pts[2 * (size_t)j], pt);
	store(pts[2 * (size_t)j + 1], cB);
	store(pairs.n[j], n);
	pairs.overlap[j] = maxA - minB;
	pairs.share[j] = share;

	//	the paper's plane at the start (the convex DAT's datTruncatePairs), for the fallback
	const float gap = minB - maxA + skin;
	float limitA = 0.5f * (maxA + minB);
	float limitB = limitA;
	if (gap > 1.0e-7f)
	{
		float lam = 0.5f;
		if (approachA + approachB > 0.f)
			lam = clampf(approachA / (approachA + approachB), 0.05f, 0.95f);
		const float plane = maxA - 0.5f * skin + lam * gap;
		limitA = plane + 0.5f * skin;
		limitB = plane - 0.5f * skin;
	}
	if (len3(dxa) > 0.f || angleA != 0.f)
	{
		const float ta = vertexTruncation(n, limitA, V3{0.f, 0.f, 0.f}, dxa, axisA, angleA, ra0, samples, gamma);
		if (ta < 1.f)
			atomicMinPositive(bb.bodyT + a, ta);
	}
	if (dynamicB && (len3(dxb) > 0.f || angleB != 0.f))
	{
		const float tb = vertexTruncation(-n, -limitB, cb0, dxb, axisB, angleB, rb0, samples, gamma);
		if (tb < 1.f)
			atomicMinPositive(bb.bodyT + b, tb);
	}
}

//	Per group: its samples within reach, written as point pairs from the group's first (its side's first plus its
//	offset in the side); those past the room are not, and hold both bodies of the pair.
__global__ void datSdfWritePairs(int group, Shapes s, const b4_cuRigidBodyData* bodies, BodyBuffers bb, Bodies sb,
								 Candidates cand, Sides sides, const Step* step, int room,
								 float skin, float gamma, int samples, float clearance, float shareLo,
								 PairBuffers pairs, b4_cuFloat4* pts)
{
	const int per = (s.numPoints + group - 1) / group;
	const int live = 2 * per * imin(step->checked, sides.room);
	B4_STRIDE(u, live)
	{
		const unsigned int m = sides.masks[u];
		if (m == 0u)
			continue;
		int c, a, b, d, jj;
		groupSide(u, per, s, cand.nearPairs, &c, &a, &b, &d, &jj);
		const int side = u / per;
		const int i0 = jj * group;
		int j = sides.scan[side] - sides.count[side] + (int)sides.offset[u];
		long long up = 0;
		bool past = false;
		for (int bit = 0; bit < group; bit++)
		{
			if (((m >> (unsigned int)bit) & 1u) != 0u)
			{
				if (j < room)
				{
					writeOne(a, b, i0 + bit, j, s, bodies, bb, skin, gamma, samples, clearance, shareLo, pairs, pts);
					float nz = pairs.n[j].z;  //	(from the point's body to the other's)
					if (d == 1)
						nz = -nz;
					up = up + (long long)(nz * 1.0e6f);
				}
				else
					past = true;
				j += 1;
			}
		}
		atomicAddInt64(cand.up + c, up);
		if (past)
		{
			sb.hold[a] = 1;
			sb.hold[b] = 1;
		}
	}
}

__global__ void datSdfResolveGate(Step* step)
{
	if (blockIdx.x == 0 && threadIdx.x == 0)
		step->resolve = (step->pairs > 0 || step->held > 0) ? 1 : 0;
}

__global__ void datSdfStartPoses(int numBodies, const b4_cuRigidBodyData* bodies, Bodies sb)
{
	const int b = blockIdx.x * blockDim.x + threadIdx.x;
	if (b >= numBodies)
		return;
	sb.endPos[b] = bodies[b].m_pos;
	sb.endQuat[b] = bodies[b].m_quat;
}

__global__ void datSdfApplyHold(int numBodies, const b4_cuRigidBodyData* bodies, Bodies sb, const int* gate)
{
	if (closed(gate))
		return;
	const int b = blockIdx.x * blockDim.x + threadIdx.x;
	if (b >= numBodies)
		return;
	if (sb.hold[b] != 0 && bodies[b].m_invMass > 0.f)
		sb.bound[b] = kHoldBound;
}

__global__ void datSdfHoldFast(int numBodies, const b4_cuRigidBodyData* bodies, BodyBuffers bb, Bodies sb,
							   const int* gate)
{
	if (closed(gate))
		return;
	const int b = blockIdx.x * blockDim.x + threadIdx.x;
	if (b >= numBodies)
		return;
	if (bodies[b].m_invMass <= 0.f || sb.motion[b] <= sb.bound[b])
		return;
	bool held;
	V3 p;
	Q q;
	scaleBack(bodies, b, bb, sb.bound[b], &held, &p, &q);
	store(bb.fbPos[b], p);
	store(bb.fbQuat[b], q);
	bb.fallback[b] = 1;
}

__global__ void datSdfProjectActive(int numBodies, PlaneBuffers planes, BodyBuffers bb, Bodies sb, const int* gate)
{
	if (closed(gate))
		return;
	const int b = blockIdx.x * blockDim.x + threadIdx.x;
	if (b >= numBodies)
		return;
	const unsigned long long key = bb.bodyKey[b];
	if (key == 0ull)
		return;
	const int i = int(key & 0xFFFFFFFFull);
	const V3 n = v3(planes.n[i]);
	const float e = planes.excess[i];
	const int k = sb.nActive[b];
	V3 step = (-e) * n;
	V3 u = n;
	float lu = 1.f;
	V3 q0 = {0.f, 0.f, 0.f};
	int used = 0;
	if (k > 0)
	{
		const V3 a0 = v3(sb.active[2 * b]);
		if (dot3(a0, step) > 0.f)
		{
			q0 = a0;
			u = u - dot3(u, q0) * q0;
			used = 1;
		}
	}
	if (k > 1)
	{
		const V3 a1 = v3(sb.active[2 * b + 1]);
		if (dot3(a1, step) > 0.f)
		{
			V3 q1 = a1;
			if (used == 1)
			{
				q1 = q1 - dot3(q1, q0) * q0;
				const float lq = len3(q1);
				if (lq > 1.0e-3f)
					q1 = q1 / lq;
			}
			u = u - dot3(u, q1) * q1;
			used = 1;
		}
	}
	if (used == 1)
	{
		lu = len3(u);
		if (lu > 0.3f)
			step = (-(e / (lu * lu))) * u;  //	n . step = -e, the active ones' . step = 0
	}
	if (k < 2)
	{
		store(sb.active[2 * b + k], n);
		sb.nActive[b] = k + 1;
	}
	else
	{
		sb.active[2 * b] = sb.active[2 * b + 1];
		store(sb.active[2 * b + 1], n);
	}
	store(bb.candPos[b], v3(bb.candPos[b]) + step);
	const V3 vel = v3(bb.candVel[b]);
	const float vn = dot3(vel, n);
	if (vn > 0.f)
		store(bb.candVel[b], vel - vn * n);
	bb.projected[b] = 1;
	bb.bodyKey[b] = 0ull;
}

__global__ void datSdfClearKeys(int numBodies, BodyBuffers bb, const int* gate)
{
	if (closed(gate))
		return;
	const int b = blockIdx.x * blockDim.x + threadIdx.x;
	if (b < numBodies)
		bb.bodyKey[b] = 0ull;
}

//	How far a plane side's points are across its plane at the body's candidate pose (its worst).
B4_CUDA_DEV float worstExcess(const PlaneBuffers& planes, int i, const b4_cuFloat4* pts, const BodyBuffers& bb, int b)
{
	const V3 n = v3(planes.n[i]);
	const float limit = planes.limit[i];
	const V3 pc = v3(bb.candPos[b]);
	const Q qc = q4(bb.candQuat[b]);
	float worst = -1.0e30f;
	for (int k = planes.start[i]; k < planes.end[i]; k++)
		worst = mx(worst, dot3(n, pc + qrotate(qc, point(pts, k))) - limit);
	return worst;
}

__global__ void datSdfPlaneCheck(int room, PlaneBuffers planes, const b4_cuFloat4* pts, BodyBuffers bb, float tol,
								 const int* gate, const int* pairCount)
{
	if (closed(gate))
		return;
	const int live = liveCount(2 * room, pairCount, 2);
	B4_STRIDE(i, live)
	{
		const int b = planes.body[i];
		if (b < 0)
			continue;
		const float worst = worstExcess(planes, i, pts, bb, b);
		planes.excess[i] = worst;
		if (worst > tol)
			atomicMax(bb.bodyKey + b, 1ull);
	}
}

__global__ void datSdfLsAccumulate(int room, PlaneBuffers planes, const b4_cuFloat4* pts, BodyBuffers bb, Bodies sb,
								   int weighted, const int* gate, const int* pairCount)
{
	if (closed(gate))
		return;
	const int live = liveCount(2 * room, pairCount, 2);
	B4_STRIDE(i, live)
	{
		const int b = planes.body[i];
		if (b < 0)
			continue;
		const float worst = worstExcess(planes, i, pts, bb, b);
		if (worst <= 1.0e-6f)
			continue;
		V3 n = v3(planes.n[i]);
		float e = mn(worst, 0.2f);
		float w = 1.f;
		if (weighted != 0)
			w = mn(1.0e3f * e, 100.f);
		n = n * sqrtf(w);
		e = e * sqrtf(w);
		long long* acc = sb.lsSums + 9 * b;
		atomicAddInt64(acc + 0, (long long)(n.x * n.x * kLsScale));
		atomicAddInt64(acc + 1, (long long)(n.x * n.y * kLsScale));
		atomicAddInt64(acc + 2, (long long)(n.x * n.z * kLsScale));
		atomicAddInt64(acc + 3, (long long)(n.y * n.y * kLsScale));
		atomicAddInt64(acc + 4, (long long)(n.y * n.z * kLsScale));
		atomicAddInt64(acc + 5, (long long)(n.z * n.z * kLsScale));
		atomicAddInt64(acc + 6, (long long)(e * n.x * kLsScale));
		atomicAddInt64(acc + 7, (long long)(e * n.y * kLsScale));
		atomicAddInt64(acc + 8, (long long)(e * n.z * kLsScale));
		atomicMax(sb.lsEmax + b, int(mn(worst, 0.2f) * 1.0e9f));
	}
}

//	Warp's 3x3 inverse (warp/native/mat.h inverse_impl): the adjugate over the determinant, zero when singular.
B4_CUDA_DEV void inverse33(const float m[3][3], float out[3][3])
{
	const V3 r1 = {m[1][0], m[1][1], m[1][2]}, r2 = {m[2][0], m[2][1], m[2][2]};
	const float det = dot3(V3{m[0][0], m[0][1], m[0][2]}, cross3(r1, r2));
	if (det != 0.f)
	{
		float b[3][3];
		b[0][0] = m[1][1] * m[2][2] - m[1][2] * m[2][1];
		b[1][0] = m[1][2] * m[2][0] - m[1][0] * m[2][2];
		b[2][0] = m[1][0] * m[2][1] - m[1][1] * m[2][0];
		b[0][1] = m[0][2] * m[2][1] - m[0][1] * m[2][2];
		b[1][1] = m[0][0] * m[2][2] - m[0][2] * m[2][0];
		b[2][1] = m[0][1] * m[2][0] - m[0][0] * m[2][1];
		b[0][2] = m[0][1] * m[1][2] - m[0][2] * m[1][1];
		b[1][2] = m[0][2] * m[1][0] - m[0][0] * m[1][2];
		b[2][2] = m[0][0] * m[1][1] - m[0][1] * m[1][0];
		const float rcp = 1.f / det;
		for (int r = 0; r < 3; r++)
			for (int c = 0; c < 3; c++)
				out[r][c] = b[r][c] * rcp;
		return;
	}
	for (int r = 0; r < 3; r++)
		for (int c = 0; c < 3; c++)
			out[r][c] = 0.f;
}

__global__ void datSdfLsApply(int numBodies, BodyBuffers bb, Bodies sb, const int* gate)
{
	if (closed(gate))
		return;
	const int b = blockIdx.x * blockDim.x + threadIdx.x;
	if (b >= numBodies)
		return;
	const int em = sb.lsEmax[b];
	if (em == 0)  //	(no plane added to the sums: they are zero)
		return;
	const float s = 1.f / kLsScale;
	long long* acc = sb.lsSums + 9 * b;
	float m[3][3] = {{float(acc[0]) * s, float(acc[1]) * s, float(acc[2]) * s},
					 {float(acc[1]) * s, float(acc[3]) * s, float(acc[4]) * s},
					 {float(acc[2]) * s, float(acc[4]) * s, float(acc[5]) * s}};
	const V3 r = {float(acc[6]) * s, float(acc[7]) * s, float(acc[8]) * s};
	for (int k = 0; k < 9; k++)  //	(zero again for the next push)
		acc[k] = 0;
	sb.lsEmax[b] = 0;
	const float lam = 1.0e-3f * (m[0][0] + m[1][1] + m[2][2]);
	for (int i = 0; i < 3; i++)
		for (int j = 0; j < 3; j++)
			m[i][j] = m[i][j] + (i == j ? lam : 0.f);
	float inv[3][3];
	inverse33(m, inv);
	//	(Warp's matrix-vector product: column 0 x r.x, then += column 1 x r.y, += column 2 x r.z)
	V3 prod = V3{inv[0][0], inv[1][0], inv[2][0]} * r.x;
	prod = prod + V3{inv[0][1], inv[1][1], inv[2][1]} * r.y;
	prod = prod + V3{inv[0][2], inv[1][2], inv[2][2]} * r.z;
	V3 move = -prod;
	float lm = len3(move);
	const float cap = 4.0e-9f * float(em);
	if (lm > cap)
	{
		move = move * (cap / lm);
		lm = cap;
	}
	if (lm <= 0.f)
		return;
	store(bb.candPos[b], v3(bb.candPos[b]) + move);
	const V3 u = move / lm;
	const V3 v = v3(bb.candVel[b]);
	const float vin = -dot3(v, u);
	if (vin > 0.f)
		store(bb.candVel[b], v + vin * u);
	bb.projected[b] = 1;
}

__global__ void datSdfMarkFailed(int numBodies, const b4_cuRigidBodyData* bodies, BodyBuffers bb, Bodies sb,
								 int* failures, int firstPlate, int perWorld, const int* gate)
{
	if (closed(gate))
		return;
	const int b = blockIdx.x * blockDim.x + threadIdx.x;
	if (b >= numBodies)
		return;
	if (bodies[b].m_invMass <= 0.f || bb.fallback[b] != 0)
		return;
	bool f = bb.bodyKey[b] != 0ull;
	if (!f)
	{
		V3 axis;
		const float angle = rotationDelta(q4(bb.quat0[b]), bodyQuat(bodies, b), &axis);
		f = len3(v3(bb.candPos[b]) - v3(bb.pos0[b])) + fabsf(angle) * bb.radius[b] > sb.bound[b];
	}
	if (f)
	{
		atomicAdd(failures, 1);
		sb.worldFailed[bodyWorld(b, firstPlate, perWorld)] = 1;
	}
}

__global__ void datSdfLevelGates(const int* failures, Step* step)
{
	if (blockIdx.x != 0 || threadIdx.x != 0)
		return;
	const bool failed = step->resolve > 0 && failures[0] > 0;
	step->levels = failed && step->pairs > 0 ? 1 : 0;
	step->copy = failed && step->pairs == 0 ? 1 : 0;
}

__global__ void datSdfCopyIf(int n, int* dst, const int* src, const int* gate)
{
	if (closed(gate))
		return;
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < n)
		dst[i] = src[i];
}

__global__ void datSdfLevelInit(int numBodies, const b4_cuRigidBodyData* bodies, BodyBuffers bb, Bodies sb,
								const int* gate)
{
	if (closed(gate))
		return;
	const int b = blockIdx.x * blockDim.x + threadIdx.x;
	if (b >= numBodies)
		return;
	sb.level[b] = fixedBody(bodies, bb, b) ? 0 : 1;
}

__global__ void datSdfLevelRelax(Shapes s, Candidates cand, const b4_cuRigidBodyData* bodies, BodyBuffers bb,
								 Bodies sb, const Step* step, const int* gate)
{
	if (closed(gate))
		return;
	const int checked = step->checked;
	B4_STRIDE(k, checked)
	{
		const int c = cand.nearPairs[k];
		const int a = s.cand[2 * c], b = s.cand[2 * c + 1];
		const bool fixedA = fixedBody(bodies, bb, a);
		const bool fixedB = fixedBody(bodies, bb, b);
		int lower = a, upper = b;
		if (!fixedA)
		{
			const long long up = cand.up[c];
			const float za = bb.pos0[a].z, zb = bb.pos0[b].z;
			if (fixedB)
			{
				lower = b;
				upper = a;
			}
			else if (up < 0 || (up == 0 && (zb < za || (zb == za && b < a))))
			{
				lower = b;
				upper = a;
			}
		}
		if (fixedBody(bodies, bb, upper))
			continue;
		atomicMax(sb.level + upper, sb.level[lower] + 1);
	}
}

__global__ void datSdfLevelMax(int numBodies, const b4_cuRigidBodyData* bodies, Bodies sb, int cap, Step* step,
							   const int* gate)
{
	if (closed(gate))
		return;
	const int b = blockIdx.x * blockDim.x + threadIdx.x;
	if (b >= numBodies)
		return;
	if (bodies[b].m_invMass <= 0.f)
		return;
	sb.level[b] = imin(sb.level[b], cap);
	atomicMax(&step->top, sb.level[b]);
}

__global__ void datSdfLevelKGates(int cap, Step* step)
{
	const int k = blockIdx.x * blockDim.x + threadIdx.x + 1;
	if (k <= cap)
		step->level[k] = step->levels > 0 && k <= step->top ? 1 : 0;
}

__global__ void datSdfPlacePlanesLevel(int room, PairBuffers pairs, const b4_cuRigidBodyData* bodies, BodyBuffers bb,
									   Bodies sb, const b4_cuFloat4* pts, float skin, int k, PlaneBuffers planes,
									   const int* gate, const int* pairCount)
{
	if (closed(gate))
		return;
	const int live = liveCount(room, pairCount, 1);
	B4_STRIDE(c, live)
	{
		planes.body[2 * c] = -1;
		planes.body[2 * c + 1] = -1;
		const int* pair = pairs.body + 8 * (size_t)c;
		const int a = pair[0];
		if (a < 0)
			continue;
		const int b = pair[1];
		const int la = sb.level[a], lb = sb.level[b];
		if (la > k || lb > k || (la < k && lb < k))
			continue;
		const bool fixedA = la < k;
		const bool fixedB = lb < k;
		const V3 n = v3(pairs.n[c]);
		V3 pa, pb;
		Q qa, qb;
		endPose(bodies, a, bb, &pa, &qa);
		endPose(bodies, b, bb, &pb, &qb);
		float maxA = -1.0e30f;
		for (int i = pair[2]; i < pair[3]; i++)
			maxA = mx(maxA, dot3(n, pa + qrotate(qa, point(pts, i))));
		float minB = 1.0e30f;
		for (int i = pair[4]; i < pair[5]; i++)
			minB = mn(minB, dot3(n, pb + qrotate(qb, point(pts, i))));
		float share = pairs.share[c];
		if (fixedB)
			share = 1.f;
		else if (fixedA)
			share = 0.f;
		const float roomLeft = mx(skin, pairs.overlap[c]) - (maxA - minB);
		if (roomLeft >= 0.f)
			share = 0.5f;
		const float endA = maxA + share * roomLeft;
		const float endB = minB - (1.f - share) * roomLeft;
		if (!fixedA)
		{
			planes.body[2 * c] = a;
			store(planes.n[2 * c], n);
			planes.limit[2 * c] = endA;
			planes.start[2 * c] = pair[2];
			planes.end[2 * c] = pair[3];
			planes.child[2 * c] = -1;
		}
		if (!fixedB)
		{
			planes.body[2 * c + 1] = b;
			store(planes.n[2 * c + 1], -n);
			planes.limit[2 * c + 1] = -endB;
			planes.start[2 * c + 1] = pair[4];
			planes.end[2 * c + 1] = pair[5];
			planes.child[2 * c + 1] = -1;
		}
	}
}

__global__ void datSdfLevelStart(int numBodies, const b4_cuRigidBodyData* bodies, BodyBuffers bb, Bodies sb, int k,
								 int activeSet, const int* gate)
{
	if (closed(gate))
		return;
	const int b = blockIdx.x * blockDim.x + threadIdx.x;
	if (b >= numBodies)
		return;
	if (activeSet != 0)
		sb.nActive[b] = 0;
	bb.bodyKey[b] = 0ull;
	if (sb.level[b] != k)
		return;
	bb.projected[b] = 0;
	bb.candPos[b] = bodies[b].m_pos;
	bb.candQuat[b] = bodies[b].m_quat;
	bb.candVel[b] = bodies[b].m_linVel;
}

__global__ void datSdfLevelFix(int numBodies, const b4_cuRigidBodyData* bodies, BodyBuffers bb, Bodies sb, int k,
							   int* reasons, int firstPlate, int perWorld, const int* gate)
{
	if (closed(gate))
		return;
	const int b = blockIdx.x * blockDim.x + threadIdx.x;
	if (b >= numBodies)
		return;
	if (sb.level[b] != k || bodies[b].m_invMass <= 0.f)
		return;
	V3 axis;
	const float angle = rotationDelta(q4(bb.quat0[b]), bodyQuat(bodies, b), &axis);
	bb.fallback[b] = 2;
	store(bb.fbPos[b], v3(bb.candPos[b]));
	store(bb.fbQuat[b], bodyQuat(bodies, b));
	store(sb.fbVel[b], v3(bb.candVel[b]));
	if (bb.bodyKey[b] != 0ull)
	{
		sb.unresolved[bodyWorld(b, firstPlate, perWorld)] = 1;
		atomicAdd(reasons + 0, 1);
	}
	else if (len3(v3(bb.candPos[b]) - v3(bb.pos0[b])) + fabsf(angle) * bb.radius[b] > sb.bound[b])
	{
		sb.unresolved[bodyWorld(b, firstPlate, perWorld)] = 1;
		atomicAdd(reasons + 1, 1);
	}
}

__global__ void datSdfApplyLevels(int numBodies, b4_cuRigidBodyData* bodies, BodyBuffers bb, Bodies sb, int* stats,
								  float* minT, int firstPlate, int perWorld, const int* gate)
{
	if (closed(gate))
		return;
	const int b = blockIdx.x * blockDim.x + threadIdx.x;
	if (b >= numBodies)
		return;
	if (bodies[b].m_invMass <= 0.f)
		return;
	b4_cuRigidBodyData& body = bodies[b];
	const bool resolved = sb.unresolved[bodyWorld(b, firstPlate, perWorld)] == 0;
	if (resolved && bb.fallback[b] != 1)
	{
		V3 p, v;
		if (bb.fallback[b] == 2)
		{
			p = v3(bb.fbPos[b]);
			v = v3(sb.fbVel[b]);
		}
		else if (bb.projected[b] != 0)
		{
			p = v3(bb.candPos[b]);
			v = v3(bb.candVel[b]);
		}
		else
			return;
		store(body.m_pos, p);
		store(body.m_linVel, v);
		atomicAdd(stats + 0, 1);
		return;
	}
	bool held;
	V3 p;
	Q q;
	const float t = scaleBack(bodies, b, bb, sb.bound[b], &held, &p, &q);
	if (held)
		atomicAdd(stats + 2, 1);
	if (t >= 1.f)
		return;
	store(body.m_pos, p);
	store(body.m_quat, q);
	const float s = held ? 1.f : t;
	store(body.m_linVel, s * v3(body.m_linVel));
	store(body.m_angVel, s * v3(body.m_angVel));
	atomicAdd(stats + 1, 1);
	if (t <= 0.f)
		atomicAdd(stats + 3, 1);
	if (!resolved)
		atomicAdd(stats + 4, 1);
	atomicMinPositive(minT, t);
}

__global__ void datSdfClearances(int threads, Shapes s, const b4_cuFloat4* measure, int numMeasure,
								 const b4_cuRigidBodyData* bodies, float* out)
{
	const int t = blockIdx.x * blockDim.x + threadIdx.x;
	if (t >= threads)
		return;
	const int c = t / (2 * numMeasure);
	const int d = (t / numMeasure) % 2;
	const int i = t % numMeasure;
	const int c0 = s.cand[2 * c], c1 = s.cand[2 * c + 1];
	int a = c0, b = c1;
	if (d == 1)
	{
		a = c1;
		b = c0;
	}
	if (a < s.firstPlate)
		return;
	const Q qb = bodyQuat(bodies, b);
	if (!pairNear(c1, s, bodyPos(bodies, c0), bodyPos(bodies, c1), bodyQuat(bodies, c1), 0.006f))
		return;
	const V3 x = bodyPos(bodies, a) + qrotate(bodyQuat(bodies, a), point(measure, i));
	const V3 y = qrotateInv(qb, x - bodyPos(bodies, b));
	V3 g;
	const float phi = bodyPhi(b < s.firstPlate ? 1 : 0, s, y, &g);
	atomicMinFloat(out + c, phi);
}

__global__ void datSdfAutoMargin(const Step* step, double lo, double hi, double scale, float* margin)
{
	if (blockIdx.x != 0 || threadIdx.x != 0)
		return;
	double m = scale * (1.0e-6 * (double)step->motionUm);
	if (!(m >= lo))
		m = lo;
	if (m > hi)
		m = hi;
	*margin = (float)m;
}

#ifndef B4_CPU
//	A conditional node's value: its gate open.
__global__ void datSetCondition(cudaGraphConditionalHandle handle, const int* gate)
{
	if (blockIdx.x == 0 && threadIdx.x == 0)
		cudaGraphSetConditional(handle, gate[0] > 0 ? 1u : 0u);
}
#endif

__global__ void datUnionAabbs(int numBodies, float* aabbs, const float* other, const int* mask)
{
	const int b = blockIdx.x * blockDim.x + threadIdx.x;
	if (b >= numBodies || (mask && mask[b] == 0))
		return;
	float* box = aabbs + 8 * b;
	const float* o = other + 8 * b;
	for (int k = 0; k < 3; k++)
	{
		box[k] = fminf(box[k], o[k]);  //	(Warp's min and max: fminf, fmaxf)
		box[4 + k] = fmaxf(box[4 + k], o[4 + k]);
	}
}

//	A mixed world's pairs: each pair's owner (pairs: 4 ints, the bodies first; kinds: 0 table, 1 convex, 2 SDF):
//	convex-owned 1, SDF-owned 0, none past the count.
__global__ void datMixedFlags(int capacity, const int* count, const int* pairs, const int* kinds, int sdfMixed,
							  int* convex)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= capacity)
		return;
	const int n = imin(count[0], capacity);
	int f = 0;
	if (i < n)
	{
		const int ka = kinds[pairs[4 * i]], kb = kinds[pairs[4 * i + 1]];
		const bool mixed = (ka == 1 && kb == 2) || (ka == 2 && kb == 1);
		const bool sdf = mixed ? sdfMixed != 0 : (ka == 2 || kb == 2);
		f = sdf ? 0 : 1;
	}
	convex[i] = f;
}

//	The pairs, in their order, to the convex-owned list or the SDF-owned one (scan: convex's inclusive prefix sum),
//	and the two counts.
__global__ void datMixedScatter(int capacity, const int* count, const int* pairs, const int* convex, const int* scan,
								int* convexOut, int* convexCount, int* sdfOut, int* sdfCount, int sdfLimit,
								int* sdfDropped)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= capacity)
		return;
	const int n = imin(count[0], capacity);
	if (i < n)
	{
		const int k = convex[i] ? scan[i] - 1 : i - scan[i];
		int* out = convex[i] ? convexOut : sdfOut;
		for (int w = 0; w < 4; w++)
			out[4 * k + w] = pairs[4 * i + w];
	}
	if (i == (n > 0 ? n - 1 : 0))
	{
		const int c = n > 0 ? scan[n - 1] : 0;
		*convexCount = c;
		*sdfCount = n - c;
		*sdfDropped = sdfLimit >= 0 && n - c > sdfLimit ? n - c - sdfLimit : 0;
	}
}

//	Two contact buffers (counts on the device) one after the other into out, and the total.
__global__ void datMixedMerge(int capA, const int* countA, const b4_cuContact4Data* a, int capB, const int* countB,
							  const b4_cuContact4Data* b, b4_cuContact4Data* out, int* outCount)
{
	const int t = blockIdx.x * blockDim.x + threadIdx.x;
	if (t >= capA + capB)
		return;
	const int na = imin(countA[0], capA), nb = imin(countB[0], capB);
	if (t < capA)
	{
		if (t < na)
			out[t] = a[t];
	}
	else if (t - capA < nb)
		out[na + t - capA] = b[t - capA];
	if (t == 0)
		*outCount = na + nb;
}

#undef B4_STRIDE

constexpr int kBlock = 128;
int blocks(int n) { return (n + kBlock - 1) / kBlock; }
int blocksLong(long long n) { return (int)std::min<long long>((n + kBlock - 1) / kBlock, 1LL << 30); }

//	A grid-stride launch's blocks over room items of which per x *count are live (count on the device): on the CUDA
//	engine at most kStrideBlocks; on the CPU engine (its device memory is the host's, its launches done when issued)
//	the live ones'.
int stride(long long room, const int* count, int per, int most = kStrideBlocks)
{
#ifdef B4_CPU
	(void)most;
	return blocksLong(std::min<long long>(room, (long long)per * std::max(count[0], 0)));
#else
	(void)count;
	(void)per;
	return std::min(blocksLong(room), most);
#endif
}
//	(the sides' groups: a launch each a step, the heaviest - a thread a group as far as 2^21 threads go)
constexpr int kGroupBlocks = 16384;
}  // namespace

bool live(const int* gate)
{
#ifdef B4_CPU
	return !gate || *gate > 0;
#else
	(void)gate;
	return true;
#endif
}

void runIf(cudaStream_t stream, const int* gate, cudaStream_t inner, StreamCallback body)
{
#ifdef B4_CPU
	(void)inner;
	if (live(gate))
		body(stream);
#else
	cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
	cudaGraph_t graph = nullptr;
	if (!inner || cudaStreamGetCaptureInfo(stream, &status, nullptr, &graph) != cudaSuccess ||
		status != cudaStreamCaptureStatusActive)
	{
		cudaGetLastError();
		body(stream);  //	(not captured: the kernels read their gates)
		return;
	}
	auto check = [](cudaError_t e, const char* what) -> bool {
		if (e != cudaSuccess)
		{
			b4_ReportErrorf(B4_ERR_CUDA, "runIf: %s: %s", what, cudaGetErrorString(e));
			return false;
		}
		return true;
	};
	cudaGraphConditionalHandle handle;
	if (!check(cudaGraphConditionalHandleCreate(&handle, graph, 0, cudaGraphCondAssignDefault), "handle"))
		return;
	B4_LAUNCH(datSetCondition, 1, 32, 0, stream)(handle, gate);
	const cudaGraphNode_t* deps = nullptr;
	size_t numDeps = 0;
	if (!check(cudaStreamGetCaptureInfo(stream, &status, nullptr, &graph, &deps, nullptr, &numDeps), "capture info"))
		return;
	cudaGraphNodeParams params = {};
	params.type = cudaGraphNodeTypeConditional;
	params.conditional.handle = handle;
	params.conditional.type = cudaGraphCondTypeIf;
	params.conditional.size = 1;
	cudaGraphNode_t node;
	if (!check(cudaGraphAddNode(&node, graph, deps, nullptr, numDeps, &params), "conditional node"))
		return;
	if (!check(cudaStreamBeginCaptureToGraph(inner, params.conditional.phGraph_out[0], nullptr, nullptr, 0,
											 cudaStreamCaptureModeRelaxed),
			   "capture the body"))
		return;
	body(inner);
	cudaGraph_t done = nullptr;
	if (!check(cudaStreamEndCapture(inner, &done), "the body's capture"))
		return;
	check(cudaStreamUpdateCaptureDependencies(stream, &node, nullptr, 1, cudaStreamSetCaptureDependencies),
		  "dependencies");
#endif
}

size_t scanBytes(int n)
{
	size_t bytes = 0;
	cub::DeviceScan::InclusiveSum(nullptr, bytes, (const int*)nullptr, (int*)nullptr, n > 0 ? n : 1);
	return bytes;
}

void inclusiveScan(void* scratch, size_t scratchBytes, const int* in, int* out, int n, cudaStream_t stream)
{
	if (n > 0)
		cub::DeviceScan::InclusiveSum(scratch, scratchBytes, in, out, n, stream);
}

void bodyMotion(int numBodies, const b4_cuRigidBodyData* bodies, const BodyBuffers& bb, const Bodies& sb,
				int firstPlate, int perWorld, Step* step, cudaStream_t stream)
{
	if (numBodies > 0)
		B4_LAUNCH(datSdfBodyMotion, blocks(numBodies), kBlock, 0, stream)(numBodies, bodies, bb, sb, firstPlate,
																			perWorld, step);
}

void partnerMotion(const Shapes& s, const Candidates& cand, const Bodies& sb, cudaStream_t stream)
{
	if (s.numCand > 0)
		B4_LAUNCH(datSdfPartnerMotion, blocks(s.numCand), kBlock, 0, stream)(s, cand, sb);
}

void bodyBounds(int numBodies, const b4_cuRigidBodyData* bodies, const BodyBuffers& bb, const Bodies& sb, float slack,
				float floor, float cap, float tableMotion, float partnerScale, int firstPlate, int perWorld, Step* step,
				cudaStream_t stream)
{
	if (numBodies > 0)
		B4_LAUNCH(datSdfBodyBounds, blocks(numBodies), kBlock, 0, stream)(
			numBodies, bodies, bb, sb, slack, floor, cap, tableMotion, partnerScale, firstPlate, perWorld, step);
}

void pairBudget(const Shapes& s, const BodyBuffers& bb, const Bodies& sb, const Candidates& cand, float clearance,
				float maxReach, cudaStream_t stream)
{
	if (s.numCand > 0)
		B4_LAUNCH(datSdfPairBudget, blocks(s.numCand), kBlock, 0, stream)(s, bb, sb, cand, clearance, maxReach);
}

void compactCount(int n, const int* flags, const int* scan, int* out, int* count, cudaStream_t stream)
{
	if (n > 0)
		B4_LAUNCH(datSdfCompactCount, blocks(n), kBlock, 0, stream)(n, flags, scan, out, count);
}

void sideEval(int group, const Shapes& s, const BodyBuffers& bb, const Bodies& sb, const Candidates& cand,
			  float clearance, float maxReach, const Step* step, const Sides& sides, cudaStream_t stream)
{
	const int per = groups(s, group);
	const int grid = stride(2LL * per * sides.room, &step->checked, 2 * per, kGroupBlocks);
	if (grid > 0)
		B4_LAUNCH(datSdfSideEval, grid, kBlock, 0, stream)(group, s, bb, sb, cand, clearance, maxReach, step, sides);
}

void holdPastRoom(const Shapes& s, const Candidates& cand, const Bodies& sb, const Sides& sides, const Step* step,
				  int* dropped, cudaStream_t stream)
{
	const int past = s.numCand - sides.room;
#ifdef B4_CPU
	if (step->checked <= sides.room)
		return;
#endif
	if (past > 0)
		B4_LAUNCH(datSdfHoldPastRoom, blocks(past), kBlock, 0, stream)(s, cand, sb, sides, step, dropped);
}

void pairTotal(int numSides, const Sides& sides, int room, Step* step, int* dropped, cudaStream_t stream)
{
	B4_LAUNCH(datSdfPairTotal, 1, 32, 0, stream)(numSides, sides, room, step, dropped);
}

void writeSides(int group, const Shapes& s, const b4_cuRigidBodyData* bodies, const BodyBuffers& bb, const Bodies& sb,
				const Candidates& cand, const Sides& sides, const Step* step, int room, float skin, float gamma,
				int samples, float clearance, float shareLo, const PairBuffers& pairs, b4_cuFloat4* pts,
				cudaStream_t stream)
{
	const int per = groups(s, group);
	//	(a block a checked side: of the room's 2 x numCand sides, the live ones' on the CPU engine)
#ifdef B4_CPU
	const int sideGrid = 2 * std::max(std::min(step->checked, sides.room), 0);
#else
	const int sideGrid = std::min(2 * sides.room, kStrideBlocks);
#endif
	if (sideGrid > 0)
		B4_LAUNCH_COOP(datSdfSideOffsets, sideGrid, kSideThreads, 0, stream)(group, s.numPoints, sides, step);
	const int grid = stride(2LL * per * sides.room, &step->checked, 2 * per, kGroupBlocks);
	if (grid > 0)
		B4_LAUNCH(datSdfWritePairs, grid, kBlock, 0, stream)(group, s, bodies, bb, sb, cand, sides, step, room, skin,
															  gamma, samples, clearance, shareLo, pairs, pts);
}

void resolveGate(Step* step, cudaStream_t stream) { B4_LAUNCH(datSdfResolveGate, 1, 32, 0, stream)(step); }

void startPoses(int numBodies, const b4_cuRigidBodyData* bodies, const Bodies& sb, cudaStream_t stream)
{
	if (numBodies > 0)
		B4_LAUNCH(datSdfStartPoses, blocks(numBodies), kBlock, 0, stream)(numBodies, bodies, sb);
}

void applyHold(int numBodies, const b4_cuRigidBodyData* bodies, const Bodies& sb, const int* gate,
			   cudaStream_t stream)
{
	if (numBodies > 0 && live(gate))
		B4_LAUNCH(datSdfApplyHold, blocks(numBodies), kBlock, 0, stream)(numBodies, bodies, sb, gate);
}

void holdFast(int numBodies, const b4_cuRigidBodyData* bodies, const BodyBuffers& bb, const Bodies& sb,
			  const int* gate, cudaStream_t stream)
{
	if (numBodies > 0 && live(gate))
		B4_LAUNCH(datSdfHoldFast, blocks(numBodies), kBlock, 0, stream)(numBodies, bodies, bb, sb, gate);
}

void projectActive(int numBodies, const PlaneBuffers& planes, const BodyBuffers& bb, const Bodies& sb,
				   const int* gate, cudaStream_t stream)
{
	if (numBodies > 0 && live(gate))
		B4_LAUNCH(datSdfProjectActive, blocks(numBodies), kBlock, 0, stream)(numBodies, planes, bb, sb, gate);
}

void clearKeys(int numBodies, const BodyBuffers& bb, const int* gate, cudaStream_t stream)
{
	if (numBodies > 0 && live(gate))
		B4_LAUNCH(datSdfClearKeys, blocks(numBodies), kBlock, 0, stream)(numBodies, bb, gate);
}

void planeCheck(int room, const PlaneBuffers& planes, const b4_cuFloat4* pts, const BodyBuffers& bb, float tol,
				const int* gate, const int* pairs, cudaStream_t stream)
{
	if (room <= 0 || !live(gate))
		return;
	const int grid = stride(2LL * room, pairs, 2);
	if (grid > 0)
		B4_LAUNCH(datSdfPlaneCheck, grid, kBlock, 0, stream)(room, planes, pts, bb, tol, gate, pairs);
}

void lsAccumulate(int room, const PlaneBuffers& planes, const b4_cuFloat4* pts, const BodyBuffers& bb,
				  const Bodies& sb, int weighted, const int* gate, const int* pairs, cudaStream_t stream)
{
	if (room <= 0 || !live(gate))
		return;
	const int grid = stride(2LL * room, pairs, 2);
	if (grid > 0)
		B4_LAUNCH(datSdfLsAccumulate, grid, kBlock, 0, stream)(room, planes, pts, bb, sb, weighted, gate, pairs);
}

void lsApply(int numBodies, const BodyBuffers& bb, const Bodies& sb, const int* gate, cudaStream_t stream)
{
	if (numBodies > 0 && live(gate))
		B4_LAUNCH(datSdfLsApply, blocks(numBodies), kBlock, 0, stream)(numBodies, bb, sb, gate);
}

void markFailed(int numBodies, const b4_cuRigidBodyData* bodies, const BodyBuffers& bb, const Bodies& sb,
				int* failures, int firstPlate, int perWorld, const int* gate, cudaStream_t stream)
{
	if (numBodies > 0 && live(gate))
		B4_LAUNCH(datSdfMarkFailed, blocks(numBodies), kBlock, 0, stream)(numBodies, bodies, bb, sb, failures,
																			firstPlate, perWorld, gate);
}

void levelGates(const int* failures, Step* step, cudaStream_t stream)
{
	B4_LAUNCH(datSdfLevelGates, 1, 32, 0, stream)(failures, step);
}

void copyIf(int n, int* dst, const int* src, const int* gate, cudaStream_t stream)
{
	if (n > 0 && live(gate))
		B4_LAUNCH(datSdfCopyIf, blocks(n), kBlock, 0, stream)(n, dst, src, gate);
}

void levelInit(int numBodies, const b4_cuRigidBodyData* bodies, const BodyBuffers& bb, const Bodies& sb,
			   const int* gate, cudaStream_t stream)
{
	if (numBodies > 0 && live(gate))
		B4_LAUNCH(datSdfLevelInit, blocks(numBodies), kBlock, 0, stream)(numBodies, bodies, bb, sb, gate);
}

void levelRelax(const Shapes& s, const Candidates& cand, const b4_cuRigidBodyData* bodies, const BodyBuffers& bb,
				const Bodies& sb, const Step* step, const int* gate, cudaStream_t stream)
{
	if (s.numCand <= 0 || !live(gate))
		return;
	const int grid = stride(s.numCand, &step->checked, 1);
	if (grid > 0)
		B4_LAUNCH(datSdfLevelRelax, grid, kBlock, 0, stream)(s, cand, bodies, bb, sb, step, gate);
}

void levelMax(int numBodies, const b4_cuRigidBodyData* bodies, const Bodies& sb, int cap, Step* step,
			  const int* gate, cudaStream_t stream)
{
	if (numBodies > 0 && live(gate))
		B4_LAUNCH(datSdfLevelMax, blocks(numBodies), kBlock, 0, stream)(numBodies, bodies, sb, cap, step, gate);
}

void levelKGates(int cap, Step* step, cudaStream_t stream)
{
	cap = std::min(cap, kMaxLevelGates);
	if (cap > 0)
		B4_LAUNCH(datSdfLevelKGates, blocks(cap), kBlock, 0, stream)(cap, step);
}

void placePlanesLevel(int room, const PairBuffers& pairs, const b4_cuRigidBodyData* bodies, const BodyBuffers& bb,
					  const Bodies& sb, const b4_cuFloat4* pts, float skin, int k, const PlaneBuffers& planes,
					  const int* gate, const int* pairCount, cudaStream_t stream)
{
	if (room <= 0 || !live(gate))
		return;
	const int grid = stride(room, pairCount, 1);
	if (grid > 0)
		B4_LAUNCH(datSdfPlacePlanesLevel, grid, kBlock, 0, stream)(room, pairs, bodies, bb, sb, pts, skin, k, planes,
																	 gate, pairCount);
}

void levelStart(int numBodies, const b4_cuRigidBodyData* bodies, const BodyBuffers& bb, const Bodies& sb, int k,
				int activeSet, const int* gate, cudaStream_t stream)
{
	if (numBodies > 0 && live(gate))
		B4_LAUNCH(datSdfLevelStart, blocks(numBodies), kBlock, 0, stream)(numBodies, bodies, bb, sb, k, activeSet,
																			gate);
}

void levelFix(int numBodies, const b4_cuRigidBodyData* bodies, const BodyBuffers& bb, const Bodies& sb, int k,
			  int* reasons, int firstPlate, int perWorld, const int* gate, cudaStream_t stream)
{
	if (numBodies > 0 && live(gate))
		B4_LAUNCH(datSdfLevelFix, blocks(numBodies), kBlock, 0, stream)(numBodies, bodies, bb, sb, k, reasons,
																		  firstPlate, perWorld, gate);
}

void applyLevels(int numBodies, b4_cuRigidBodyData* bodies, const BodyBuffers& bb, const Bodies& sb, int* stats,
				 float* minT, int firstPlate, int perWorld, const int* gate, cudaStream_t stream)
{
	if (numBodies > 0 && live(gate))
		B4_LAUNCH(datSdfApplyLevels, blocks(numBodies), kBlock, 0, stream)(numBodies, bodies, bb, sb, stats, minT,
																			 firstPlate, perWorld, gate);
}

void clearances(const Shapes& s, const b4_cuFloat4* measure, int numMeasure, const b4_cuRigidBodyData* bodies,
				float* out, cudaStream_t stream)
{
	const long long threads = (long long)s.numCand * 2 * numMeasure;
	if (threads > 0)
		B4_LAUNCH(datSdfClearances, blocks(int(threads)), kBlock, 0, stream)(int(threads), s, measure, numMeasure,
																			   bodies, out);
}

void autoMargin(const Step* step, double lo, double hi, double scale, float* margin, cudaStream_t stream)
{
	B4_LAUNCH(datSdfAutoMargin, 1, 32, 0, stream)(step, lo, hi, scale, margin);
}

void splitPairs(int capacity, const int* count, const int* pairs, const int* kinds, int sdfMixed, int* flags,
				int* scan, void* scratch, size_t scratchBytes, int* convexOut, int* convexCount, int* sdfOut,
				int* sdfCount, int sdfLimit, int* sdfDropped, cudaStream_t stream)
{
	if (capacity <= 0)
	{
		cudaMemsetAsync(convexCount, 0, sizeof(int), stream);
		cudaMemsetAsync(sdfCount, 0, sizeof(int), stream);
		cudaMemsetAsync(sdfDropped, 0, sizeof(int), stream);
		return;
	}
	B4_LAUNCH(datMixedFlags, blocks(capacity), kBlock, 0, stream)(capacity, count, pairs, kinds, sdfMixed, flags);
	inclusiveScan(scratch, scratchBytes, flags, scan, capacity, stream);
	B4_LAUNCH(datMixedScatter, blocks(capacity), kBlock, 0, stream)(capacity, count, pairs, flags, scan, convexOut,
																	   convexCount, sdfOut, sdfCount, sdfLimit,
																	   sdfDropped);
}

void mergeContacts(int capA, const int* countA, const b4_cuContact4Data* a, int capB, const int* countB,
				   const b4_cuContact4Data* b, b4_cuContact4Data* out, int* outCount, cudaStream_t stream)
{
	if (capA + capB <= 0)
	{
		cudaMemsetAsync(outCount, 0, sizeof(int), stream);
		return;
	}
	B4_LAUNCH(datMixedMerge, blocks(capA + capB), kBlock, 0, stream)(capA, countA, a, capB, countB, b, out, outCount);
}

void unionAabbs(int numBodies, float* aabbs, const float* other, const int* mask, cudaStream_t stream)
{
	if (numBodies > 0)
		B4_LAUNCH(datUnionAabbs, blocks(numBodies), kBlock, 0, stream)(numBodies, aabbs, other, mask);
}
}  // namespace sdf
}  // namespace dat
}  // namespace b4_cuda
