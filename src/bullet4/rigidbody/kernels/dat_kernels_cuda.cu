// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
DAT's kernels (b4_DatKernelsCUDA.h): the Warp prototype's (the plates example's, before these), one for one, with
Warp's arithmetic - its vec3 and quat formulas (warp/native/vec.h, quat.h), min/max as a < b ? a : b, sin/cos/atan2
in float. Without contractions CUDA and the CPU engine compute the same bits.
*/
#include "dat_kernels_cuda.h"
#include "dat_math_cuda.cuh"

#include "bullet4/shared/launch.h"
#include <algorithm>

namespace b4_cuda
{
namespace dat
{
namespace
{
constexpr float kExcessTol = 1.0e-6f;         //	[m] a vertex this far across its plane counts
constexpr float kExcessScale = 17179869184.f;  //	2^34: an excess [m] (at most 0.2) as the high word of a key

//	A side of a pair: its hull's vertex run, and the compound child shape whose transform moves the run into the body's
//	frame (-1: the body's own hull, already in it).
struct Side
{
	int start, end, child, poly;  //	(poly: its convex polyhedron, for its faces)
};

//	A contact's hull on a body: a compound's child (the contact's child index, into the world's child shapes), or the
//	body's own convex hull; false: not a convex hull.
B4_CUDA_DEV bool hullOf(int body, int child, const b4_cuRigidBodyData* bodies, const Hulls& h, Side* side)
{
	const int collidable = bodies[body].m_collidableIdx;
	int hull = collidable;
	side->child = -1;
	if (h.collidables[collidable].m_shapeType == B4_CU_SHAPE_COMPOUND_OF_CONVEX_HULLS)
	{
		if (child < 0)
			return false;
		hull = h.childShapes[child].m_shapeIndex;
		side->child = child;
	}
	const b4_cuCollidable& c = h.collidables[hull];
	if (c.m_shapeType != B4_CU_SHAPE_CONVEX_HULL)
		return false;
	const b4_cuConvexPolyhedronData& p = h.polyhedra[c.m_shapeIndex];
	side->poly = c.m_shapeIndex;
	side->start = p.m_vertexOffset;
	side->end = p.m_vertexOffset + p.m_numVertices;
	return true;
}

//	The two sides of a contact; false: DAT does not check it (a body's shape has DAT off, where flags are given: both
//	need it on; or a side is not a convex hull).
B4_CUDA_DEV bool pairHulls(int a, int childA, int b, int childB, const b4_cuRigidBodyData* bodies, const Hulls& h,
							Side* sa, Side* sb)
{
	if (h.flags && !((h.flags[bodies[a].m_collidableIdx] & h.flags[bodies[b].m_collidableIdx]) & B4_COLLIDABLE_DAT))
		return false;
	return hullOf(a, childA, bodies, h, sa) && hullOf(b, childB, bodies, h, sb);
}

//	Vertex i of a side's run, in its body's frame (a compound child's moved by the child's transform).
B4_CUDA_DEV V3 vertex(const Hulls& h, int i, int child)
{
	const V3 v = v3(h.vertices[i]);
	if (child < 0)
		return v;
	const b4_cuGpuChildShape& c = h.childShapes[child];
	return v3(c.m_childPosition) + qrotate(q4(c.m_childOrientation), v);
}

//	A body's collision world, for the fallback per world (perTable): none set (-1), or no worlds, is world 0.
B4_CUDA_DEV int worldOf(const BodyBuffers& bb, int b)
{
	const int w = bb.bodyWorld ? bb.bodyWorld[b] : 0;
	return w < 0 ? 0 : w;
}

//	A contact manifold's bodies and normal from A to B; false: no manifold in this slot.
B4_CUDA_DEV bool manifold(int c, const int* gCount, const b4_cuContact4Data* contacts, int* a, int* b, V3* n)
{
	if (c >= gCount[0] || int(contacts[c].m_worldNormalOnB.w) <= 0)
		return false;
	const b4_cuContact4Data& m = contacts[c];
	*a = abs(m.m_bodyAPtrAndSignBit);
	*b = abs(m.m_bodyBPtrAndSignBit);
	*n = -normalize3(v3(m.m_worldNormalOnB));
	return true;
}

__global__ void datKeepStart(int numBodies, const b4_cuRigidBodyData* bodies, BodyBuffers bb)
{
	const int b = blockIdx.x * blockDim.x + threadIdx.x;
	if (b >= numBodies)
		return;
	bb.pos0[b] = bodies[b].m_pos;
	bb.quat0[b] = bodies[b].m_quat;
	bb.bodyT[b] = 1.f;
}

//	Each body's radius: its hulls' farthest vertex from its centre of mass (a compound's children moved by their
//	transforms); 0 for a body without a convex hull.
__global__ void datBodyRadii(int numBodies, const b4_cuRigidBodyData* bodies, Hulls h, float* radius)
{
	const int b = blockIdx.x * blockDim.x + threadIdx.x;
	if (b >= numBodies)
		return;
	const b4_cuCollidable& c = h.collidables[bodies[b].m_collidableIdx];
	const bool compound = c.m_shapeType == B4_CU_SHAPE_COMPOUND_OF_CONVEX_HULLS;
	const int children = compound ? c.m_numChildShapes : 1;
	float r = 0.f;
	for (int k = 0; k < children; k++)
	{
		Side s;
		if (!hullOf(b, compound ? c.m_shapeIndex + k : -1, bodies, h, &s))
			continue;
		for (int i = s.start; i < s.end; i++)
			r = mx(r, len3(vertex(h, i, s.child)));
	}
	radius[b] = r;
}

__global__ void datMaxMotion(int numBodies, const b4_cuRigidBodyData* bodies, BodyBuffers bb, float dt, float gravity,
							 float* out)
{
	const int b = blockIdx.x * blockDim.x + threadIdx.x;
	if (b >= numBodies || bodies[b].m_invMass <= 0.f)
		return;
	const V3 v = v3(bodies[b].m_linVel), w = v3(bodies[b].m_angVel);
	const float m = (len3(v) + len3(w) * bb.radius[b]) * dt + gravity * dt * dt;
	atomicMaxPositive(out, mx(m, bb.lastMotion[b]));
}

//	The farthest a side's run reaches along m with its body at (c0, q0) and at (c1, q1).
B4_CUDA_DEV void reachAlong(const Hulls& h, const Side& s, V3 m, V3 c0, Q q0, V3 c1, Q q1, float* e0, float* e1)
{
	float a = -1.0e30f, b = -1.0e30f;
	for (int i = s.start; i < s.end; i++)
	{
		const V3 v = vertex(h, i, s.child);
		a = mx(a, dot3(m, c0 + qrotate(q0, v)));
		b = mx(b, dot3(m, c1 + qrotate(q1, v)));
	}
	*e0 = a;
	*e1 = b;
}

//	A face's normal of a side's hull in its body's frame (a compound child's turned by the child's orientation).
B4_CUDA_DEV V3 faceNormal(const Hulls& h, const Side& s, int f)
{
	const V3 n = v3(h.faces[h.polyhedra[s.poly].m_faceOffset + f].m_plane);
	if (s.child < 0)
		return n;
	return qrotate(q4(h.childShapes[s.child].m_childOrientation), n);
}

constexpr int kAxisWork = 8192;  //	(faces x vertices of a pair past which its manifold's normal is kept)

//	planeAxis (h.faces): the pair's plane normal (from A to B) - of the manifold's normal n and the two hulls' face
//	normals (each body's at the step's start and end orientation) - that separates the hulls at the step's start as
//	well as n does (overlap at most max(skin, n's)) and that the solver's step crosses least (its overlap at the
//	step's end past max(skin, its start overlap)); n where n is not crossed. A nut turning on its bolt: the narrowphase's
//	normal for a nut wedge beside a bolt wedge is often the radial plane between them, which the turn crosses by its
//	whole sweep, where the thread flank between the same two separates them just as well and the turn slides along it.
//	Poses relative to A's start (ca0 = 0): A from (0, qa0) to (dxa, qa1), B from (cb0, qb0) to (cb0 + dxb, qb1).
B4_CUDA_DEV V3 separatingAxis(V3 n, const Hulls& h, const Side& A, const Side& B, Q qa0, Q qa1, V3 dxa, V3 cb0, Q qb0,
							   Q qb1, V3 dxb, float skin)
{
	const V3 zero = {0.f, 0.f, 0.f};
	const V3 cb1 = cb0 + dxb;
	float a0, a1, b0, b1;
	reachAlong(h, A, n, zero, qa0, dxa, qa1, &a0, &a1);
	reachAlong(h, B, -n, cb0, qb0, cb1, qb1, &b0, &b1);
	const float allow = mx(skin, a0 + b0);
	float best = (a1 + b1) - allow;
	if (!(best > kExcessTol))
		return n;
	const int fa = h.polyhedra[A.poly].m_numFaces, fb = h.polyhedra[B.poly].m_numFaces;
	if ((fa + fb) * ((A.end - A.start) + (B.end - B.start)) > kAxisWork)
		return n;
	V3 axis = n;
	const bool turnedA = qa0.x != qa1.x || qa0.y != qa1.y || qa0.z != qa1.z || qa0.w != qa1.w;
	const bool turnedB = qb0.x != qb1.x || qb0.y != qb1.y || qb0.z != qb1.z || qb0.w != qb1.w;
	auto tryAxis = [&](V3 m) {
		reachAlong(h, A, m, zero, qa0, dxa, qa1, &a0, &a1);
		reachAlong(h, B, -m, cb0, qb0, cb1, qb1, &b0, &b1);
		const float start = a0 + b0;
		if (start > allow)
			return;  //	(does not separate them at the start as n does)
		const float crossed = (a1 + b1) - mx(skin, start);
		if (crossed < best - kExcessTol)
		{
			best = crossed;
			axis = m;
		}
	};
	for (int f = 0; f < fa + fb; f++)  //	A's faces at start, end, and midpoint orientation; B's (from A to B: -)
	{
		const bool sideA = f < fa;
		const int idx = sideA ? f : f - fa;
		const bool turned = sideA ? turnedA : turnedB;
		const V3 local = faceNormal(h, sideA ? A : B, idx);
		const V3 m0 = sideA ? qrotate(qa0, local) : -qrotate(qb0, local);
		tryAxis(m0);
		if (turned)
		{
			const V3 m1 = sideA ? qrotate(qa1, local) : -qrotate(qb1, local);
			tryAxis(m1);
			//	Midpoint normal between start and end: doubles the tilt angle two parallel wide hulls can rotate
			//	together in a step while staying separated by a single fixed plane at both start and end.
			const V3 sum = m0 + m1;
			if (dot3(sum, sum) > 1.0e-6f)
				tryAxis(normalize3(sum));
		}
	}
	return axis;
}

//	Per manifold, once per step: the paper's plane between its two hulls at the step's start, and each side's
//	truncation of its step along its trajectory against it (bodyT); for mode "project", the pair. kPlaneAxis: h.faces is
//	set (planeAxis) - a template so the default's registers stay those of the normal alone (80, not 111: sm_120).
template <bool kPlaneAxis>
__global__ void datTruncatePairs(int slots, const int* gCount, const b4_cuContact4Data* contacts,
								 const b4_cuRigidBodyData* bodies, BodyBuffers bb, Hulls h, float skin, float gamma,
								 int samples, PairBuffers pairs, const int* gate)
{
	if (gate && *gate <= 0)
		return;  //	(gated: a round or pass the device skips)
	const int c = blockIdx.x * blockDim.x + threadIdx.x;
	if (c >= slots)
		return;
	int* pair = pairs.body + 8 * c;
	pair[0] = -1;
	int a, b;
	V3 n;
	if (!manifold(c, gCount, contacts, &a, &b, &n))
		return;
	Side A, B;
	if (!pairHulls(a, contacts[c].m_childIndexA, b, contacts[c].m_childIndexB, bodies, h, &A, &B))
		return;
	const int sa = A.start, ea = A.end, sb = B.start, eb = B.end;

	const V3 o = v3(bb.pos0[a]);  //	(everything relative to A's start: float32 precision)
	const V3 ca0 = v3(bb.pos0[a]) - o;
	const V3 cb0 = v3(bb.pos0[b]) - o;
	const Q qa0 = q4(bb.quat0[a]), qb0 = q4(bb.quat0[b]);
	const Q qa1 = q4(bodies[a].m_quat), qb1 = q4(bodies[b].m_quat);
	const V3 dxa = v3(bodies[a].m_pos) - v3(bb.pos0[a]);
	const V3 dxb = v3(bodies[b].m_pos) - v3(bb.pos0[b]);
	V3 axisA, axisB;
	const float angleA = rotationDelta(qa0, qa1, &axisA);
	const float angleB = rotationDelta(qb0, qb1, &axisB);
	if (kPlaneAxis)  //	(planeAxis: the separating axis the step crosses least)
		n = normalize3(separatingAxis(n, h, A, B, qa0, qa1, dxa, cb0, qb0, qb1, dxb, skin));

	//	the hulls' supports along n at the start, and how far each moved towards the other (Eq. 9, 10)
	float maxA = -1.0e30f, approachA = 0.f;
	for (int i = sa; i < ea; i++)
	{
		const V3 v = vertex(h, i, A.child);
		const V3 r0 = qrotate(qa0, v);
		maxA = mx(maxA, dot3(n, ca0 + r0));
		approachA = mx(approachA, dot3(n, dxa + qrotate(qa1, v) - r0));
	}
	float minB = 1.0e30f, approachB = 0.f;
	for (int i = sb; i < eb; i++)
	{
		const V3 v = vertex(h, i, B.child);
		const V3 r0 = qrotate(qb0, v);
		minB = mn(minB, dot3(n, cb0 + r0));
		approachB = mx(approachB, -dot3(n, dxb + qrotate(qb1, v) - r0));
	}

	//	the plane (Eq. 11): in a gap - or an overlap within the skin - each side's share in proportion to its approach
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

	const bool dynamicA = bodies[a].m_invMass > 0.f;
	const bool dynamicB = bodies[b].m_invMass > 0.f;
	float share = 0.5f;  //	A's share of an excess (all of it facing a static body)
	if (!dynamicB)
		share = 1.f;
	else if (!dynamicA)
		share = 0.f;
	else if (approachA + approachB > 0.f)
		share = clampf(approachA / (approachA + approachB), 0.05f, 0.95f);
	pair[0] = a;
	pair[1] = b;
	pair[2] = sa;
	pair[3] = ea;
	pair[4] = sb;
	pair[5] = eb;
	pair[6] = A.child;
	pair[7] = B.child;
	store(pairs.n[c], n);
	pairs.overlap[c] = maxA - minB;
	pairs.share[c] = share;

	if (dynamicA && (len3(dxa) > 0.f || angleA != 0.f))
	{
		float t = 1.f;
		for (int i = sa; i < ea; i++)
		{
			const V3 r0 = qrotate(qa0, vertex(h, i, A.child));
			t = mn(t, vertexTruncation(n, limitA, ca0, dxa, axisA, angleA, r0, samples, gamma));
		}
		if (t < 1.f)
			atomicMinPositive(bb.bodyT + a, t);
	}
	if (dynamicB && (len3(dxb) > 0.f || angleB != 0.f))
	{
		float t = 1.f;
		for (int i = sb; i < eb; i++)
		{
			const V3 r0 = qrotate(qb0, vertex(h, i, B.child));
			t = mn(t, vertexTruncation(-n, -limitB, cb0, dxb, axisB, angleB, r0, samples, gamma));
		}
		if (t < 1.f)
			atomicMinPositive(bb.bodyT + b, t);
	}
}


//	The items a launch over n slots covers: n, or with a count on the device (count: pairs; per: items a pair) only the
//	first per x *count - a grid-stride loop then covers them from a grid sized for the slots' room.
B4_CUDA_DEV int liveItems(int n, const int* count, int per)
{
	if (!count)
		return n;
	const long long live = (long long)per * (long long)count[0];
	return live < (long long)n ? (int)live : n;
}

//	mode "project", each round: the pair's plane at the step's end, per side (2c: A, 2c + 1: B).
B4_CUDA_DEV void placePlane(int c, const PairBuffers& pairs, const b4_cuRigidBodyData* bodies, const BodyBuffers& bb,
							 const Hulls& h, float skin, const PlaneBuffers& planes)
{
	planes.body[2 * c] = -1;
	planes.body[2 * c + 1] = -1;
	const int* pair = pairs.body + 8 * c;
	const int a = pair[0];
	if (a < 0)
		return;
	const int b = pair[1];
	const bool fixedA = bodies[a].m_invMass <= 0.f || bb.fallback[a] != 0;
	const bool fixedB = bodies[b].m_invMass <= 0.f || bb.fallback[b] != 0;
	if (fixedA && fixedB)
		return;
	const V3 n = v3(pairs.n[c]);
	V3 pa, pb;
	Q qa, qb;
	endPose(bodies, a, bb, &pa, &qa);
	endPose(bodies, b, bb, &pb, &qb);
	float maxA = -1.0e30f;
	for (int i = pair[2]; i < pair[3]; i++)
		maxA = mx(maxA, dot3(n, pa + qrotate(qa, vertex(h, i, pair[6]))));
	float minB = 1.0e30f;
	for (int i = pair[4]; i < pair[5]; i++)
		minB = mn(minB, dot3(n, pb + qrotate(qb, vertex(h, i, pair[7]))));
	float share = pairs.share[c];
	if (fixedB)
		share = 1.f;
	else if (fixedA)
		share = 0.f;
	const float room = mx(skin, pairs.overlap[c]) - (maxA - minB);  //	< 0: the excess to take back
	if (room >= 0.f)
		share = 0.5f;
	const float endA = maxA + share * room;
	const float endB = minB - (1.f - share) * room;
	if (!fixedA)
	{
		planes.body[2 * c] = a;
		store(planes.n[2 * c], n);
		planes.limit[2 * c] = endA;
		planes.start[2 * c] = pair[2];
		planes.end[2 * c] = pair[3];
		planes.child[2 * c] = pair[6];
	}
	if (!fixedB)
	{
		planes.body[2 * c + 1] = b;
		store(planes.n[2 * c + 1], -n);
		planes.limit[2 * c + 1] = -endB;
		planes.start[2 * c + 1] = pair[4];
		planes.end[2 * c + 1] = pair[5];
		planes.child[2 * c + 1] = pair[7];
	}
}

//	count: the pairs' count on the device (nullptr: all slots), the slots past it left as they are.
__global__ void datPlacePlanes(int slots, PairBuffers pairs, const b4_cuRigidBodyData* bodies, BodyBuffers bb,
							   Hulls h, float skin, PlaneBuffers planes, const int* gate, const int* count)
{
	if (gate && *gate <= 0)
		return;  //	(gated: a round or pass the device skips)
	const int n = liveItems(slots, count, 1);
	for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < n; c += gridDim.x * blockDim.x)
		placePlane(c, pairs, bodies, bb, h, skin, planes);
}

//	mode "project", each round: every body not fallen back starts from the solver's pose and velocity.
__global__ void datStartCandidates(int numBodies, const b4_cuRigidBodyData* bodies, BodyBuffers bb, const int* gate)
{
	if (gate && *gate <= 0)
		return;  //	(gated: a round or pass the device skips)
	const int b = blockIdx.x * blockDim.x + threadIdx.x;
	if (b >= numBodies)
		return;
	bb.bodyKey[b] = 0ull;
	bb.projected[b] = 0;
	if (bb.fallback[b] != 0)
		return;
	bb.candPos[b] = bodies[b].m_pos;
	bb.candQuat[b] = bodies[b].m_quat;
	bb.candVel[b] = bodies[b].m_linVel;
	if (bb.candAngVel)
		bb.candAngVel[b] = bodies[b].m_angVel;
}

//	Per plane side: how far its hull's vertices are across its end-of-step plane at the body's candidate pose; a
//	body's key becomes its most-crossed plane (excess in the high word, plane side in the low word).
B4_CUDA_DEV void planeExcessOf(int i, const PlaneBuffers& planes, const Hulls& h, const BodyBuffers& bb)
{
	const int b = planes.body[i];
	if (b < 0)
		return;
	const V3 n = v3(planes.n[i]);
	const float limit = planes.limit[i];
	const V3 pc = v3(bb.candPos[b]);
	const Q qc = q4(bb.candQuat[b]);
	float worst = -1.0e30f;
	int worstVertex = planes.start[i];
	const int child = planes.child[i];
	for (int k = planes.start[i]; k < planes.end[i]; k++)
	{
		const float e = dot3(n, pc + qrotate(qc, vertex(h, k, child))) - limit;
		if (e > worst)
		{
			worst = e;
			worstVertex = k;
		}
	}
	planes.excess[i] = worst;
	if (planes.worst)
		planes.worst[i] = worstVertex;
	if (worst > kExcessTol)
	{
		const unsigned long long q = (unsigned long long)(unsigned int)(mn(worst, 0.2f) * kExcessScale);
		atomicMax(bb.bodyKey + b, (q << 32) | (unsigned long long)(unsigned int)i);
	}
}

//	pairCount: the pairs' count on the device (nullptr: all planes), its 2 x pairCount plane sides checked.
__global__ void datPlaneExcess(int numPlanes, PlaneBuffers planes, Hulls h, BodyBuffers bb, const int* gate,
							   const int* pairCount)
{
	if (gate && *gate <= 0)
		return;  //	(gated: a round or pass the device skips)
	const int n = liveItems(numPlanes, pairCount, 2);
	for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
		planeExcessOf(i, planes, h, bb);
}

//	The body's inverse inertia in the world at orientation q, applied to x: R I^-1 R^T x (m_initInvInertia: the
//	inverse in the body's frame).
B4_CUDA_DEV V3 invInertiaTimes(const b4_cuInertiaData& inertia, Q q, V3 x)
{
	const V3 l = qrotateInv(q, x);
	const b4_cuMat3x3& m = inertia.m_initInvInertia;
	const V3 r = {m.m_row[0].x * l.x + m.m_row[0].y * l.y + m.m_row[0].z * l.z,
				  m.m_row[1].x * l.x + m.m_row[1].y * l.y + m.m_row[1].z * l.z,
				  m.m_row[2].x * l.x + m.m_row[2].y * l.y + m.m_row[2].z * l.z};
	return qrotate(q, r);
}

//	A body across a plane is moved back along its normal by the excess; its linear velocity into the plane goes. With
//	rotation (bb.inertias), the step's own turn is taken back too, as far as that helps: a crossing the body's turning
//	made (a nut turning on the flat-faced wedges of its bolt's thread) cannot be moved back, and scaling the whole step
//	back stops the turn. The push is an impulse's at the body's vertex the most across, restricted to the step's motion:
//	about the axis the body turned about in the step (a, by angle) and along the plane's normal, shared by the body's
//	inverse mass and its inverse inertia about a (k): lambda = excess / (1/m + k (a . r x n)^2), the turn back
//	phi = -lambda k (a . r x n), at most the turn the body still has and never forward (a turn of any other axis -
//	tilting a light part, the cheapest move by its inertia - pushes it into the planes on its other side), the rest of
//	the excess along the normal. The vertex's velocity into the plane goes the same way.
__global__ void datProjectBodies(int numBodies, PlaneBuffers planes, const b4_cuRigidBodyData* bodies, Hulls h,
								 BodyBuffers bb, const int* gate)
{
	if (gate && *gate <= 0)
		return;  //	(gated: a round or pass the device skips)
	const int b = blockIdx.x * blockDim.x + threadIdx.x;
	if (b >= numBodies)
		return;
	const unsigned long long key = bb.bodyKey[b];
	if (key == 0ull)
		return;
	const int i = int(key & 0xFFFFFFFFull);
	const V3 n = v3(planes.n[i]);
	float excess = planes.excess[i];
	if (bb.inertias && bb.candAngVel && planes.worst)
	{
		V3 axis;
		const float angle = rotationDelta(q4(bb.quat0[b]), q4(bodies[b].m_quat), &axis);
		if (angle > 1.0e-9f)
		{
			const float invMass = bodies[b].m_invMass;
			const Q qc = q4(bb.candQuat[b]);
			const V3 r = qrotate(qc, vertex(h, planes.worst[i], planes.child[i]));
			const float arn = dot3(axis, cross3(r, n));  //	(the vertex's motion along n per radian about the axis)
			const float k = dot3(axis, invInertiaTimes(bb.inertias[b], qc, axis));
			const float w = invMass + k * arn * arn;
			if (w > 0.f && k > 0.f)
			{
				V3 candAxis;
				const float candAngle = rotationDelta(q4(bb.quat0[b]), qc, &candAxis);
				const float cand = candAngle * dot3(candAxis, axis);
				const float phi = clampf(-(excess / w) * k * arn, -mx(cand, 0.f), 0.f);
				if (phi < 0.f)
					store(bb.candQuat[b], qnormalize(qmul(qFromAxisAngle(axis, phi), qc)));
				excess = mx(excess + arn * phi, 0.f);  //	(what the turn back did not take: along the normal)
				const V3 vel = v3(bb.candVel[b]);
				const V3 angVel = v3(bb.candAngVel[b]);
				const float vn = dot3(n, vel + cross3(angVel, r));
				if (vn > 0.f)
				{
					const float spin = dot3(angVel, axis);
					const float dw = clampf(-(vn / w) * k * arn, -mx(spin, 0.f), 0.f);
					store(bb.candAngVel[b], angVel + dw * axis);
					const float rest = mx(vn + arn * dw, 0.f);
					store(bb.candVel[b], vel - rest * n);
				}
				store(bb.candPos[b], v3(bb.candPos[b]) - excess * n);
				bb.projected[b] = 1;
				bb.bodyKey[b] = 0ull;
				return;
			}
		}
	}
	store(bb.candPos[b], v3(bb.candPos[b]) - excess * n);
	const V3 vel = v3(bb.candVel[b]);
	const float vn = dot3(vel, n);
	if (vn > 0.f)
		store(bb.candVel[b], vel - vn * n);
	bb.projected[b] = 1;
	bb.bodyKey[b] = 0ull;
}

//	Projector "ls": the sums as int64s (the same whatever order the atomics come in, and on the CPU engine): the
//	matrices' entries (rows of length about 1) x 2^30, the excesses [m] (at most 0.2) x 2^40, the velocities [m/s] (at
//	most 100) x 2^32.
constexpr float kLsMatScale = 1073741824.f;
constexpr float kLsPosScale = 1099511627776.f;
constexpr float kLsVelScale = 4294967296.f;
constexpr float kLsRidge = 1.0e-3f;  //	the regularization: this x the matrix's trace
constexpr float kLsCap = 4.f;        //	a body moves at most this x its deepest excess (its velocity: x its fastest)
//	a plane's weight: its excess over this [m], within [kLsWeightLo, kLsWeightHi] - the deeper planes count the more,
//	so that the fit takes the deepest out first (unweighted, it fits their mean: the deepest keep about half)
constexpr float kLsWeightRef = 1.0e-5f, kLsWeightLo = 0.01f, kLsWeightHi = 100.f;
//	lsSums' layout: the position matrix's upper triangle (10), its right-hand side (4), the velocity's (10, 4), the
//	deepest excess and the fastest velocity into a plane
constexpr int kLsPos = 0, kLsVel = 14, kLsMaxExcess = 28, kLsMaxVel = 29;

B4_CUDA_DEV void atomicAddLs(long long* a, float v, float scale)
{
	atomicAdd(reinterpret_cast<unsigned long long*>(a), static_cast<unsigned long long>((long long)(v * scale)));
}

//	A row added to a system's sums with weight w: its matrix's upper triangle (w x row x row) and its right-hand side
//	(w x target x row).
B4_CUDA_DEV void lsAddRow(long long* sys, const float row[4], float target, float w, float scale)
{
	int k = 0;
	for (int p = 0; p < 4; p++)
		for (int q = p; q < 4; q++)
			atomicAddLs(sys + k++, w * (row[p] * row[q]), kLsMatScale);
	for (int p = 0; p < 4; p++)
		atomicAddLs(sys + 10 + p, w * (target * row[p]), scale);
}

//	With rotation, the body's turn in the step: its axis, and s = sqrt(m k) (k: its inverse inertia about the axis at
//	orientation q), the scale of a lever about the axis in its mass metric (1 / s: its radius of gyration about it);
//	false: no turn (no rotation, the step turned it by nothing, or it cannot turn about the axis).
B4_CUDA_DEV bool lsTurn(const b4_cuRigidBodyData* bodies, const BodyBuffers& bb, int b, Q q, V3* axis, float* s)
{
	if (!bb.inertias || !bb.candAngVel)
		return false;
	const float angle = rotationDelta(q4(bb.quat0[b]), q4(bodies[b].m_quat), axis);
	const float invMass = bodies[b].m_invMass;
	if (!(angle > 1.0e-9f) || !(invMass > 0.f))
		return false;
	const float k = dot3(*axis, invInertiaTimes(bb.inertias[b], q, *axis));
	if (!(k > 0.f))
		return false;
	*s = sqrtf(k / invMass);
	return true;
}

//	Per plane side: its excess (as planeExcessOf), and where it crosses, its row in its body's sums.
__global__ void datLsAccumulate(int numPlanes, PlaneBuffers planes, const b4_cuRigidBodyData* bodies, Hulls h,
								BodyBuffers bb, const int* gate, const int* pairCount)
{
	if (gate && *gate <= 0)
		return;  //	(gated: a round or pass the device skips)
	const int live = liveItems(numPlanes, pairCount, 2);
	for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < live; i += gridDim.x * blockDim.x)
	{
		const int b = planes.body[i];
		if (b < 0)
			continue;
		const V3 n = v3(planes.n[i]);
		const float limit = planes.limit[i];
		const V3 pc = v3(bb.candPos[b]);
		const Q qc = q4(bb.candQuat[b]);
		const int child = planes.child[i];
		float worst = -1.0e30f;
		int worstVertex = planes.start[i];
		for (int k = planes.start[i]; k < planes.end[i]; k++)
		{
			const float e = dot3(n, pc + qrotate(qc, vertex(h, k, child))) - limit;
			if (e > worst)
			{
				worst = e;
				worstVertex = k;
			}
		}
		planes.excess[i] = worst;
		if (planes.worst)
			planes.worst[i] = worstVertex;
		if (!(worst > kExcessTol))
			continue;
		const float e = mn(worst, 0.2f);
		long long* acc = bb.lsSums + kLsSums * b;
		V3 axis;
		float s = 0.f;
		const bool turn = lsTurn(bodies, bb, b, qc, &axis, &s);
		V3 r = {0.f, 0.f, 0.f};
		float row[4] = {n.x, n.y, n.z, 0.f};
		if (turn)
		{
			r = qrotate(qc, vertex(h, worstVertex, child));
			row[3] = dot3(axis, cross3(r, n)) * s;  //	(the vertex's motion along n per radian, in the mass metric)
		}
		const float w = clampf(e / kLsWeightRef, kLsWeightLo, kLsWeightHi);
		lsAddRow(acc + kLsPos, row, e, w, kLsPosScale);
		atomicMax(reinterpret_cast<unsigned long long*>(acc + kLsMaxExcess),
				  static_cast<unsigned long long>((long long)(e * kLsPosScale)));
		//	the vertex's velocity into the plane (with rotation, its turning's too, as projectBodies')
		V3 vel = v3(bb.candVel[b]);
		if (turn)
			vel = vel + cross3(v3(bb.candAngVel[b]), r);
		const float vn = mn(dot3(n, vel), 100.f);
		if (vn > 0.f)
		{
			lsAddRow(acc + kLsVel, row, vn, w, kLsVelScale);
			atomicMax(reinterpret_cast<unsigned long long*>(acc + kLsMaxVel),
					  static_cast<unsigned long long>((long long)(vn * kLsVelScale)));
		}
	}
}

//	Solve (M + ridge) x = -rhs for the first `dim` unknowns (M symmetric positive semi-definite; Cholesky); a zero x
//	where it breaks down.
B4_CUDA_DEV void lsSolve(int dim, const float m[4][4], const float rhs[4], float ridge, float x[4])
{
	float l[4][4] = {};
	for (int j = 0; j < dim; j++)
	{
		float d = m[j][j] + ridge;
		for (int k = 0; k < j; k++)
			d = d - l[j][k] * l[j][k];
		if (!(d > 0.f))
		{
			for (int k = 0; k < 4; k++)
				x[k] = 0.f;
			return;
		}
		l[j][j] = sqrtf(d);
		for (int i = j + 1; i < dim; i++)
		{
			float v = m[i][j];
			for (int k = 0; k < j; k++)
				v = v - l[i][k] * l[j][k];
			l[i][j] = v / l[j][j];
		}
	}
	float y[4] = {};
	for (int i = 0; i < dim; i++)
	{
		float v = -rhs[i];
		for (int k = 0; k < i; k++)
			v = v - l[i][k] * y[k];
		y[i] = v / l[i][i];
	}
	for (int i = dim - 1; i >= 0; i--)
	{
		float v = y[i];
		for (int k = i + 1; k < dim; k++)
			v = v - l[k][i] * x[k];
		x[i] = v / l[i][i];
	}
}

//	A body's system from its sums (cleared): the least squares of its rows in its mass metric, x[0..2] the move,
//	x[3] the turn about the axis over s; the turn clamped within [lo, 0] (x[3] fixed there and the move solved again),
//	the whole capped at kLsCap x the largest target. False: no rows.
B4_CUDA_DEV bool lsSystem(long long* sys, long long* largest, float scale, bool turn, float s, float lo, float x[4])
{
	const long long most = *largest;
	float m[4][4];
	float rhs[4];
	int k = 0;
	for (int p = 0; p < 4; p++)
		for (int q = p; q < 4; q++)
		{
			m[p][q] = float(sys[k]) / kLsMatScale;
			m[q][p] = m[p][q];
			sys[k++] = 0;
		}
	for (int p = 0; p < 4; p++)
	{
		rhs[p] = float(sys[10 + p]) / scale;
		sys[10 + p] = 0;
	}
	*largest = 0;
	for (int p = 0; p < 4; p++)
		x[p] = 0.f;
	if (most <= 0)  //	(rows too slight to count: none)
		return false;
	const int dim = turn ? 4 : 3;
	float trace = 0.f;
	for (int p = 0; p < dim; p++)
		trace = trace + m[p][p];
	const float ridge = kLsRidge * trace;
	lsSolve(dim, m, rhs, ridge, x);
	if (turn)
	{
		const float phi = clampf(s * x[3], lo, 0.f);
		if (phi != s * x[3])  //	(the turn at its bound: the move for it)
		{
			x[3] = phi / s;
			const float fixed[4] = {rhs[0] + m[0][3] * x[3], rhs[1] + m[1][3] * x[3], rhs[2] + m[2][3] * x[3], 0.f};
			float t[4];
			lsSolve(3, m, fixed, kLsRidge * (m[0][0] + m[1][1] + m[2][2]), t);
			x[0] = t[0];
			x[1] = t[1];
			x[2] = t[2];
		}
	}
	const float norm = sqrtf(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]);
	const float cap = kLsCap * (float(most) / scale);
	if (norm > cap)
		for (int p = 0; p < 4; p++)
			x[p] = x[p] * (cap / norm);
	return true;
}

__global__ void datLsProject(int numBodies, const b4_cuRigidBodyData* bodies, BodyBuffers bb, const int* gate)
{
	if (gate && *gate <= 0)
		return;  //	(gated: a round or pass the device skips)
	const int b = blockIdx.x * blockDim.x + threadIdx.x;
	if (b >= numBodies)
		return;
	long long* acc = bb.lsSums + kLsSums * b;
	if (acc[kLsMaxExcess] == 0)
		return;
	const Q qc = q4(bb.candQuat[b]);
	V3 axis;
	float s = 0.f;
	const bool turn = lsTurn(bodies, bb, b, qc, &axis, &s);
	//	the move: the turn back at most the turn the candidate still has, never forward
	float lo = 0.f;
	if (turn)
	{
		V3 candAxis;
		const float candAngle = rotationDelta(q4(bb.quat0[b]), qc, &candAxis);
		const float cand = candAngle * dot3(candAxis, axis);
		lo = -mx(cand, 0.f);
	}
	float x[4];
	lsSystem(acc + kLsPos, acc + kLsMaxExcess, kLsPosScale, turn, s, lo, x);
	store(bb.candPos[b], v3(bb.candPos[b]) + V3{x[0], x[1], x[2]});
	const float phi = s * x[3];
	if (turn && phi < 0.f)
		store(bb.candQuat[b], qnormalize(qmul(qFromAxisAngle(axis, phi), qc)));
	//	the velocity: the spin about the axis taken down at most to zero
	float spin = 0.f;
	if (turn)
		spin = dot3(v3(bb.candAngVel[b]), axis);
	if (lsSystem(acc + kLsVel, acc + kLsMaxVel, kLsVelScale, turn, s, -mx(spin, 0.f), x))
	{
		store(bb.candVel[b], v3(bb.candVel[b]) + V3{x[0], x[1], x[2]});
		if (turn)
			store(bb.candAngVel[b], v3(bb.candAngVel[b]) + (s * x[3]) * axis);
	}
	bb.projected[b] = 1;
}


//	mode "project", each round: a body still across a plane, or outside the isotropic bound, falls back to the
//	paper's truncation.
__global__ void datMarkFallback(int numBodies, const b4_cuRigidBodyData* bodies, BodyBuffers bb, float isotropicAll,
								int perBody, int* failures, int round, int last, const int* gate)
{
	if (gate && *gate <= 0)
		return;  //	(gated: a round or pass the device skips)
	const int b = blockIdx.x * blockDim.x + threadIdx.x;
	if (b >= numBodies || bodies[b].m_invMass <= 0.f || bb.fallback[b] != 0)
		return;
	const float isotropic = bodyIso(isotropicAll, bb, perBody, b);
	bool failed = bb.bodyKey[b] != 0ull;
	if (!failed && isotropic > 0.f)
	{
		V3 axis;
		const float angle = rotationDelta(q4(bb.quat0[b]), q4(bb.inertias ? bb.candQuat[b] : bodies[b].m_quat), &axis);
		failed = len3(v3(bb.candPos[b]) - v3(bb.pos0[b])) + fabsf(angle) * bb.radius[b] > isotropic;
	}
	if (failed)
	{
		bool held;
		V3 p;
		Q q;
		scaleBack(bodies, b, bb, isotropic, &held, &p, &q);
		store(bb.fbPos[b], p);
		store(bb.fbQuat[b], q);
		bb.fallback[b] = 1;
		atomicAdd(failures + round, 1);
		if (round == last)
			bb.worldFailed[worldOf(bb, b)] = 1;
	}
}

__global__ void datApplyTruncation(int numBodies, b4_cuRigidBodyData* bodies, BodyBuffers bb, float isotropicAll,
								   int perBody, float dt, int everyone, const int* failures, int last,
								   int fromDisplacement, int* stats, float* minT, int motionHistory, int perTable, const int* gate)
{
	if (gate && *gate <= 0)
		return;  //	(gated: a round or pass the device skips)
	const int b = blockIdx.x * blockDim.x + threadIdx.x;
	if (b >= numBodies || bodies[b].m_invMass <= 0.f)
		return;
	b4_cuRigidBodyData& body = bodies[b];
	const float isotropic = bodyIso(isotropicAll, bb, perBody, b);
	if (motionHistory != 0)  //	(the solver's motion, for the next step's reach)
	{
		V3 saxis;
		const float sangle = rotationDelta(q4(bb.quat0[b]), q4(body.m_quat), &saxis);
		bb.lastMotion[b] = len3(v3(body.m_pos) - v3(bb.pos0[b])) + fabsf(sangle) * bb.radius[b];
	}
	bool allBack = everyone != 0 || failures[last] > 0;
	if (perTable != 0 && everyone == 0)  //	(only the tables a body of which still fell back in the last round)
		allBack = bb.worldFailed[worldOf(bb, b)] != 0;
	if (!allBack && bb.fallback[b] == 0)
	{
		if (bb.projected[b] != 0)  //	(the solver's rotation and angular velocity are kept, but with rotation)
		{
			store(body.m_pos, v3(bb.candPos[b]));
			store(body.m_linVel, v3(bb.candVel[b]));
			if (bb.inertias && bb.candAngVel)
			{
				store(body.m_quat, q4(bb.candQuat[b]));
				store(body.m_angVel, v3(bb.candAngVel[b]));
			}
			atomicAdd(stats + 0, 1);
		}
		return;
	}
	bool held;
	V3 p;
	Q q;
	const float t = scaleBack(bodies, b, bb, isotropic, &held, &p, &q);
	if (held)
		atomicAdd(stats + 2, 1);
	if (t >= 1.f)
		return;
	const V3 dx = v3(body.m_pos) - v3(bb.pos0[b]);
	V3 axis;
	const float angle = rotationDelta(q4(bb.quat0[b]), q4(body.m_quat), &axis);
	store(body.m_pos, p);
	store(body.m_quat, q);
	V3 v, w;
	if (fromDisplacement != 0)  //	(the paper's: velocities from the truncated displacement)
	{
		v = (t / dt) * dx;
		w = (t * angle / dt) * axis;
	}
	else  //	the solver's: as it is when held by the isotropic bound alone, else scaled as the step
	{
		const float s = held ? 1.f : t;
		v = s * v3(body.m_linVel);
		w = s * v3(body.m_angVel);
	}
	store(body.m_linVel, v);
	store(body.m_angVel, w);
	atomicAdd(stats + 1, 1);
	if (t <= 0.f)
		atomicAdd(stats + 3, 1);
	if (everyone == 0 && bb.fallback[b] == 0)
		atomicAdd(stats + 4, 1);
	atomicMinPositive(minT, t);
}

__global__ void datHullOverlaps(int slots, const int* gCount, const b4_cuContact4Data* contacts,
								const b4_cuRigidBodyData* bodies, Hulls h, float* overlap)
{
	const int c = blockIdx.x * blockDim.x + threadIdx.x;
	if (c >= slots)
		return;
	overlap[c] = -1.0e30f;
	int a, b;
	V3 n;
	if (!manifold(c, gCount, contacts, &a, &b, &n))
		return;
	Side A, B;
	if (!pairHulls(a, contacts[c].m_childIndexA, b, contacts[c].m_childIndexB, bodies, h, &A, &B))
		return;
	const V3 o = v3(bodies[a].m_pos);
	const Q qa = q4(bodies[a].m_quat), qb = q4(bodies[b].m_quat);
	const V3 pb = v3(bodies[b].m_pos) - o;
	float maxA = -1.0e30f;
	for (int i = A.start; i < A.end; i++)
		maxA = mx(maxA, dot3(n, qrotate(qa, vertex(h, i, A.child))));
	float minB = 1.0e30f;
	for (int i = B.start; i < B.end; i++)
		minB = mn(minB, dot3(n, pb + qrotate(qb, vertex(h, i, B.child))));
	overlap[c] = maxA - minB;
}

//	auto reach: the coming step's reach from the fastest body's motion (maxMotion's), within [base, maxReach].
__global__ void datReach(const float* motion, float base, float maxReach, float scale, float* reach, float* reachMax)
{
	if (blockIdx.x * blockDim.x + threadIdx.x != 0)
		return;
	const float r = mx(base, mn(maxReach, scale * motion[0]));
	*reach = r;
	*reachMax = mx(*reachMax, r);
}

//	Each body's isotropic bound: scale x the reach (on the device: its own, perBody, or the one for all), where its
//	mask is set (no mask: every body).
__global__ void datIsoFromReach(int numBodies, const float* reach, int perBody, float scale, const int* mask,
								float* isoBody)
{
	const int b = blockIdx.x * blockDim.x + threadIdx.x;
	if (b >= numBodies)
		return;
	isoBody[b] = (mask == nullptr || mask[b] != 0) ? scale * reach[perBody ? b : 0] : 0.f;
}

//	Each body's own reach from its own motion bound (as datMaxMotion's, for one body), within [base, maxReach]; a
//	static body's base.
__global__ void datBodyReach(int numBodies, const b4_cuRigidBodyData* bodies, BodyBuffers bb, float dt, float gravity,
							 float base, float maxReach, float scale, float* reachBodies, float* reachMax,
							 const float* baseBodies)
{
	const int b = blockIdx.x * blockDim.x + threadIdx.x;
	if (b >= numBodies)
		return;
	float floor = base;
	if (baseBodies)  //	(a body's own: NaN the world's, negative none - which it keeps)
	{
		const float own = baseBodies[b];
		if (own < 0.f)
		{
			reachBodies[b] = own;
			return;
		}
		if (own == own)
			floor = own;
	}
	float r = floor;
	if (bodies[b].m_invMass > 0.f)
	{
		const V3 v = v3(bodies[b].m_linVel), w = v3(bodies[b].m_angVel);
		const float m = mx((len3(v) + len3(w) * bb.radius[b]) * dt + gravity * dt * dt, bb.lastMotion[b]);
		r = mx(floor, mn(maxReach, scale * m));
	}
	reachBodies[b] = r;
	atomicMaxPositive(reachMax, r);
}

//	The narrowphase's kept compound child pairs (keptPairs in b4_DatKernelsCUDA.h) that end the step crossing.
__global__ void datKeptPairs(int capacity, const int* count, const int* pairs, const b4_cuFloat4* normals,
							 const int* kept, const b4_cuRigidBodyData* bodies, Hulls h, float tol, unsigned* added,
							 b4_cuContact4Data* out, int* outCount, int outCapacity, int* found, int* dropped)
{
	const int n = liveItems(capacity, count, 1);
	for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
	{
		if (kept[i] == 0 || (added[i >> 5] & (1u << (i & 31))) != 0)
			continue;
		const int* p = pairs + 4 * i;
		const int a = p[0], b = p[1];
		if (!(bodies[a].m_invMass > 0.f) && !(bodies[b].m_invMass > 0.f))
			continue;
		//	(as datHullOverlaps: the two hulls' overlap along the pair's normal, from A to B, at the current poses)
		const V3 normal = -normalize3(v3(normals[i]));
		Side A, B;
		if (!pairHulls(a, p[2], b, p[3], bodies, h, &A, &B))
			continue;
		const V3 o = v3(bodies[a].m_pos);
		const Q qa = q4(bodies[a].m_quat), qb = q4(bodies[b].m_quat);
		const V3 pb = v3(bodies[b].m_pos) - o;
		float maxA = -1.0e30f;
		for (int k = A.start; k < A.end; k++)
			maxA = mx(maxA, dot3(normal, qrotate(qa, vertex(h, k, A.child))));
		float minB = 1.0e30f;
		for (int k = B.start; k < B.end; k++)
			minB = mn(minB, dot3(normal, pb + qrotate(qb, vertex(h, k, B.child))));
		if (!(maxA - minB > tol))
			continue;
		const int at = atomicAdd(outCount, 1);
		if (at >= outCapacity)
		{
			atomicAdd(dropped, 1);  //	(past the room: not checked this step)
			continue;
		}
		b4_cuContact4Data& c = out[at];
		const b4_cuFloat4 nb = normals[i];
		c.m_worldNormalOnB = b4_cuMakeFloat4(nb.x, nb.y, nb.z, 1.f);  //	(one point: DAT reads the pair and the normal)
		for (int k = 0; k < 4; k++)
			c.m_worldPosB[k] = b4_cuMakeFloat4(o.x + pb.x, o.y + pb.y, o.z + pb.z, 0.f);
		c.m_restituitionCoeffCmp = 0;
		c.m_frictionCoeffCmp = 0;
		c.m_batchIdx = i;
		c.m_bodyAPtrAndSignBit = bodies[a].m_invMass == 0.f ? -a : a;
		c.m_bodyBPtrAndSignBit = bodies[b].m_invMass == 0.f ? -b : b;
		c.m_childIndexA = p[2];
		c.m_childIndexB = p[3];
		c.m_unused1 = 0;
		c.m_unused2 = 0;
		atomicOr(added + (i >> 5), 1u << (i & 31));
		*found = 1;
	}
}

//	One block: a bitonic sort of (pair index, slot) keys in shared memory, then the manifolds moved through scratch.
constexpr int kSortThreads = 1024;
__global__ void datSortKept(int capacity, const int* outCount, const int* found, b4_cuContact4Data* out,
							b4_cuContact4Data* scratch)
{
	__shared__ unsigned long long keys[kKeptSortRoom];
	if (found[0] == 0)
		return;
	const int n = min(outCount[0], capacity);
	if (n < 2)
		return;
	int size = 2;
	while (size < n)
		size <<= 1;
	for (int k = threadIdx.x; k < size; k += blockDim.x)
		keys[k] = k < n ? ((unsigned long long)(unsigned)out[k].m_batchIdx << 32) | (unsigned)k : ~0ull;
	__syncthreads();
	for (int len = 2; len <= size; len <<= 1)
		for (int stride = len >> 1; stride > 0; stride >>= 1)
		{
			for (int k = threadIdx.x; k < size; k += blockDim.x)
			{
				const int j = k ^ stride;
				if (j > k)
				{
					const unsigned long long x = keys[k], y = keys[j];
					if ((x > y) == ((k & len) == 0))
					{
						keys[k] = y;
						keys[j] = x;
					}
				}
			}
			__syncthreads();
		}
	for (int k = threadIdx.x; k < n; k += blockDim.x)
		scratch[k] = out[(int)(keys[k] & 0xffffffffull)];
	__syncthreads();
	for (int k = threadIdx.x; k < n; k += blockDim.x)
		out[k] = scratch[k];
}

constexpr int kBlock = 128;
int blocks(int n) { return (n + kBlock - 1) / kBlock; }
#ifdef B4_CPU
inline bool gateClosed(const int* gate) { return gate && *gate <= 0; }
inline long long cpuLive(int n, const int* count, int per)
{
	return count ? std::min<long long>(n, (long long)per * std::max(count[0], 0)) : (long long)n;
}
#endif
}  // namespace

void keepStart(int numBodies, const b4_cuRigidBodyData* bodies, const BodyBuffers& b, cudaStream_t stream)
{
	if (numBodies > 0)
		B4_LAUNCH(datKeepStart, blocks(numBodies), kBlock, 0, stream)(numBodies, bodies, b);
}

void bodyRadii(int numBodies, const b4_cuRigidBodyData* bodies, const Hulls& h, float* radius, cudaStream_t stream)
{
	if (numBodies > 0)
		B4_LAUNCH(datBodyRadii, blocks(numBodies), kBlock, 0, stream)(numBodies, bodies, h, radius);
}

void maxMotion(int numBodies, const b4_cuRigidBodyData* bodies, const BodyBuffers& b, float dt, float gravity,
			   float* out, cudaStream_t stream)
{
	if (numBodies > 0)
		B4_LAUNCH(datMaxMotion, blocks(numBodies), kBlock, 0, stream)(numBodies, bodies, b, dt, gravity, out);
}

void reach(const float* motion, float base, float maxReach, float scale, float* reach, float* reachMax,
		   cudaStream_t stream)
{
	B4_LAUNCH(datReach, 1, kBlock, 0, stream)(motion, base, maxReach, scale, reach, reachMax);
}

void isotropicFromReach(int numBodies, const float* reach, int perBody, float scale, const int* mask, float* isoBody,
						cudaStream_t stream)
{
	if (numBodies > 0)
		B4_LAUNCH(datIsoFromReach, blocks(numBodies), kBlock, 0, stream)(numBodies, reach, perBody, scale, mask,
																		   isoBody);
}

void bodyReach(int numBodies, const b4_cuRigidBodyData* bodies, const BodyBuffers& b, float dt, float gravity,
			   float base, float maxReach, float scale, float* reachBodies, float* reachMax, cudaStream_t stream,
			   const float* baseBodies)
{
	if (numBodies > 0)
		B4_LAUNCH(datBodyReach, blocks(numBodies), kBlock, 0, stream)(numBodies, bodies, b, dt, gravity, base,
																		maxReach, scale, reachBodies, reachMax,
																		baseBodies);
}

void truncatePairs(int slots, const int* gCount, const b4_cuContact4Data* contacts, const b4_cuRigidBodyData* bodies,
				   const BodyBuffers& b, const Hulls& h, float skin, float gamma, int samples, const PairBuffers& pairs,
				   cudaStream_t stream, const int* gate)
{
	if (slots <= 0)
		return;
#ifdef B4_CPU
	if (gateClosed(gate))
		return;
	mmp_cpu::ThreadLimit limit(slots);
#endif
	if (h.faces)
		B4_LAUNCH(datTruncatePairs<true>, blocks(slots), kBlock, 0, stream)(slots, gCount, contacts, bodies, b, h,
																			  skin, gamma, samples, pairs, gate);
	else
		B4_LAUNCH(datTruncatePairs<false>, blocks(slots), kBlock, 0, stream)(slots, gCount, contacts, bodies, b, h,
																			   skin, gamma, samples, pairs, gate);
}

void startCandidates(int numBodies, const b4_cuRigidBodyData* bodies, const BodyBuffers& b, cudaStream_t stream, const int* gate)
{
	if (numBodies <= 0)
		return;
#ifdef B4_CPU
	if (gateClosed(gate))
		return;
	mmp_cpu::ThreadLimit limit(numBodies);
#endif
	B4_LAUNCH(datStartCandidates, blocks(numBodies), kBlock, 0, stream)(numBodies, bodies, b, gate);
}

int strideBlocks(int n, const int* count, int per)
{
	if (!count)
		return blocks(n);
#ifdef B4_CPU
	//	(the CPU engine's device memory is the host's, and its launches are done when issued: the count is there)
	return blocks((int)std::min<long long>(n, (long long)per * std::max(count[0], 0)));
#else
	(void)per;
	return std::min(blocks(n), kStrideBlocks);
#endif
}

void placePlanes(int slots, const PairBuffers& pairs, const b4_cuRigidBodyData* bodies, const BodyBuffers& b,
				 const Hulls& h, float skin, const PlaneBuffers& planes, cudaStream_t stream, const int* gate,
				 const int* count)
{
#ifdef B4_CPU
	if (gateClosed(gate))
		return;
#endif
	const int grid = slots > 0 ? strideBlocks(slots, count, 1) : 0;
	if (grid > 0)
	{
#ifdef B4_CPU
		mmp_cpu::ThreadLimit limit(cpuLive(slots, count, 1));
#endif
		B4_LAUNCH(datPlacePlanes, grid, kBlock, 0, stream)(slots, pairs, bodies, b, h, skin, planes, gate, count);
	}
}

void planeExcess(int numPlanes, const PlaneBuffers& planes, const Hulls& h, const BodyBuffers& b, cudaStream_t stream,
				 const int* gate, const int* pairCount)
{
#ifdef B4_CPU
	if (gateClosed(gate))
		return;
#endif
	const int grid = numPlanes > 0 ? strideBlocks(numPlanes, pairCount, 2) : 0;
	if (grid > 0)
	{
#ifdef B4_CPU
		mmp_cpu::ThreadLimit limit(cpuLive(numPlanes, pairCount, 2));
#endif
		B4_LAUNCH(datPlaneExcess, grid, kBlock, 0, stream)(numPlanes, planes, h, b, gate, pairCount);
	}
}

void projectBodies(int numBodies, const PlaneBuffers& planes, const b4_cuRigidBodyData* bodies, const Hulls& h,
				   const BodyBuffers& b, cudaStream_t stream, const int* gate)
{
	if (numBodies <= 0)
		return;
#ifdef B4_CPU
	if (gateClosed(gate))
		return;
	mmp_cpu::ThreadLimit limit(numBodies);
#endif
	B4_LAUNCH(datProjectBodies, blocks(numBodies), kBlock, 0, stream)(numBodies, planes, bodies, h, b, gate);
}

void lsAccumulate(int numPlanes, const PlaneBuffers& planes, const b4_cuRigidBodyData* bodies, const Hulls& h,
				  const BodyBuffers& b, cudaStream_t stream, const int* gate, const int* pairCount)
{
#ifdef B4_CPU
	if (gateClosed(gate))
		return;
#endif
	const int grid = numPlanes > 0 ? strideBlocks(numPlanes, pairCount, 2) : 0;
	if (grid > 0)
	{
#ifdef B4_CPU
		mmp_cpu::ThreadLimit limit(cpuLive(numPlanes, pairCount, 2));
#endif
		B4_LAUNCH(datLsAccumulate, grid, kBlock, 0, stream)(numPlanes, planes, bodies, h, b, gate, pairCount);
	}
}

void lsProject(int numBodies, const b4_cuRigidBodyData* bodies, const BodyBuffers& b, cudaStream_t stream,
			   const int* gate)
{
	if (numBodies <= 0)
		return;
#ifdef B4_CPU
	if (gateClosed(gate))
		return;
	mmp_cpu::ThreadLimit limit(numBodies);
#endif
	B4_LAUNCH(datLsProject, blocks(numBodies), kBlock, 0, stream)(numBodies, bodies, b, gate);
}

void markFallback(int numBodies, const b4_cuRigidBodyData* bodies, const BodyBuffers& b, float isotropicAll,
				  int perBody, int* failures, int round, int last, cudaStream_t stream, const int* gate)
{
	if (numBodies <= 0)
		return;
#ifdef B4_CPU
	if (gateClosed(gate))
		return;
	mmp_cpu::ThreadLimit limit(numBodies);
#endif
	B4_LAUNCH(datMarkFallback, blocks(numBodies), kBlock, 0, stream)(numBodies, bodies, b, isotropicAll, perBody,
																	   failures, round, last, gate);
}

void applyTruncation(int numBodies, b4_cuRigidBodyData* bodies, const BodyBuffers& b, float isotropicAll, int perBody,
					 float dt, int everyone, const int* failures, int last, int fromDisplacement, int* stats, float* minT,
					 int motionHistory, int perTable, cudaStream_t stream, const int* gate)
{
	if (numBodies <= 0)
		return;
#ifdef B4_CPU
	if (gateClosed(gate))
		return;
	mmp_cpu::ThreadLimit limit(numBodies);
#endif
	B4_LAUNCH(datApplyTruncation, blocks(numBodies), kBlock, 0, stream)(
		numBodies, bodies, b, isotropicAll, perBody, dt, everyone, failures, last, fromDisplacement, stats, minT,
		motionHistory, perTable, gate);
}

void hullOverlaps(int slots, const int* gCount, const b4_cuContact4Data* contacts, const b4_cuRigidBodyData* bodies,
				  const Hulls& h, float* overlap, cudaStream_t stream)
{
	if (slots > 0)
		B4_LAUNCH(datHullOverlaps, blocks(slots), kBlock, 0, stream)(slots, gCount, contacts, bodies, h, overlap);
}

void keptPairs(int capacity, const int* count, const int* pairs, const b4_cuFloat4* normals, const int* kept,
			   const b4_cuRigidBodyData* bodies, const Hulls& h, float tol, unsigned* added, b4_cuContact4Data* out,
			   int* outCount, int outCapacity, int* found, int* dropped, cudaStream_t stream)
{
	const int grid = capacity > 0 ? strideBlocks(capacity, count, 1) : 0;
	if (grid > 0)
	{
#ifdef B4_CPU
		mmp_cpu::ThreadLimit limit(cpuLive(capacity, count, 1));
#endif
		B4_LAUNCH(datKeptPairs, grid, kBlock, 0, stream)(capacity, count, pairs, normals, kept, bodies, h,
														 tol, added, out, outCount, outCapacity, found, dropped);
	}
}

void sortKept(int capacity, const int* outCount, const int* found, b4_cuContact4Data* out,
			  b4_cuContact4Data* scratch, cudaStream_t stream)
{
	capacity = std::min(capacity, kKeptSortRoom);
#ifdef B4_CPU
	if ((found && *found == 0) || (outCount && *outCount < 2))
		return;
#endif
	if (capacity > 1)
#ifdef __EMSCRIPTEN__
		B4_LAUNCH_COOP(datSortKept, 1, 1, 0, stream)(capacity, outCount, found, out, scratch);
#else
		B4_LAUNCH_COOP(datSortKept, 1, kSortThreads, 0, stream)(capacity, outCount, found, out, scratch);
#endif
}
}  // namespace dat
}  // namespace b4_cuda
