// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
The CPU backend's manifold solver. See the header.
*/
#include "bullet4/cpu/cpu_contact_solver.h"
#include "bullet4/common/array.h"
#include "bullet4/common/intrinsics.h"
#include "bullet4/common/logging.h"
#include "bullet4/cpu/simd8.h"
#include "bullet4/rigidbody/kernels/pgs_momentum_cuda.h"
#include "bullet4/shared/contact4_data.h"
#include "bullet4/shared/rigid_body_data.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>

using namespace b4_cuda::pgsmanifold;

namespace
{
using F8 = b4_cpu::Float8;
using I8 = b4_cpu::Mask8;
constexpr int kLanes = b4_cpu::kSimdLanes;

inline F8 splat(float x) { return b4_cpu::splat8(x); }
inline F8 vmax(F8 a, F8 b) { return b4_cpu::vmax8(a, b); }
inline F8 vmin(F8 a, F8 b) { return b4_cpu::vmin8(a, b); }
inline F8 vsqrt(F8 a) { return b4_cpu::vsqrt8(a); }
inline F8 vselect(I8 m, F8 ifTrue, F8 ifFalse) { return b4_cpu::select8(m, ifTrue, ifFalse); }
inline bool any(I8 m) { return b4_cpu::any8(m); }

struct V3
{
	F8 x, y, z;
};
inline V3 operator+(const V3& a, const V3& b) { return V3{a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3 operator-(const V3& a, const V3& b) { return V3{a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 operator*(F8 s, const V3& a) { return V3{s * a.x, s * a.y, s * a.z}; }
inline F8 dot(const V3& a, const V3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 cross(const V3& a, const V3& b) { return V3{a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
//	a matrix's rows, m[0..2], m[3..5], m[6..8], times v
inline V3 mul(const F8* m, const V3& v)
{
	return V3{m[0] * v.x + m[1] * v.y + m[2] * v.z, m[3] * v.x + m[4] * v.y + m[5] * v.z, m[6] * v.x + m[7] * v.y + m[8] * v.z};
}
inline V3 load(const F8* v) { return V3{v[0], v[1], v[2]}; }
inline void store(F8* to, const V3& v)
{
	to[0] = v.x;
	to[1] = v.y;
	to[2] = v.z;
}

struct Q8
{
	V3 v;
	F8 s;
};
//	rotate() of the kernels: v + 2 * cross(q.v, cross(q.v, v) + q.s * v)
inline V3 rotate(const Q8& q, const V3& v)
{
	const V3 t1 = cross(q.v, v);
	const V3 t2 = t1 + q.s * v;
	const V3 t3 = cross(q.v, t2);
	return v + splat(2.f) * t3;
}

//	Eight float4s, one per lane, as four vectors x, y, z, w; and back.
inline void transposeIn(const float* const p[kLanes], F8& x, F8& y, F8& z, F8& w)
{
	b4_cpu::transposeIn8(p, x, y, z, w);
}

//	(x, y, z, 0) of each lane to p[lane], for the lanes of mask
inline void transposeOut(F8 x, F8 y, F8 z, float* const p[kLanes], unsigned mask)
{
	b4_cpu::transposeOut8(x, y, z, p, mask);
}

//	A body for the lanes without a manifold: at rest, never written.
const BodyState kNoBody = {b4_cuMakeFloat4(0.f, 0.f, 0.f, 0.f), b4_cuMakeFloat4(0.f, 0.f, 0.f, 0.f),
						   b4_cuMakeFloat4(0.f, 0.f, 0.f, 0.f), b4_cuMakeFloat4(0.f, 0.f, 0.f, 1.f)};
}  // namespace

namespace b4_cpu
{
//	Eight manifolds of a colour, a lane each: ContactConstraint's fields (see b4_PgsManifoldKernelsCUDA.h) and the
//	bodies' masses, each a vector of its eight values. Lanes past the colour's end have no bodies and solve nothing.
struct alignas(32) Wide
{
	F8 mA, mB;
	F8 iA[9], iB[9];  //	the world inverse inertias' rows
	F8 n[3], friction;
	F8 t1[3], restitution;
	F8 t2[3], twistMass;
	F8 cA[3], cB[3];
	F8 rA[4][3], baseSeparation[4];
	F8 rB[4][3], normalMass[4];
	F8 normalImpulse[4], totalNormalImpulse[4], relativeVelocity[4], leverArm[4], restitutionImpulse[4];
	F8 k00, k01, k11;  //	tangentMass
	F8 pushWeight;     //	tangentMass.w: a reduced manifold's points push as the support points they stand for
	F8 friction1, friction2, twistImpulse, isStatic;
	int bodyA[kLanes], bodyB[kLanes];  //	-1: none
	int first;                          //	its first manifold in the constraints
	int lanes;                          //	manifolds in it
	int pointCount;                     //	the most points of one of them
	unsigned writeA, writeB;            //	the lanes whose body A (B) is dynamic, whose velocities the solve writes
};

//	Eight manifolds' momentum history (b4_cuda::pgsmomentum::History, lane by lane): their impulses before the last
//	extrapolation and the extrapolated ones, the sweeps since the last restart.
struct alignas(32) WideHistory
{
	F8 previousNormal[4], previousT1, previousT2, previousTwist;
	F8 predictedNormal[4], predictedT1, predictedT2, predictedTwist;
	F8 age;
};

struct ContactSolver::Data
{
	b4_Array<Wide> wide;
	b4_Array<int> wideOffsets;  //	per colour, its first Wide (numColours: the end)
	//	the stages: what each does, and its blocks
	struct Stage
	{
		int kind;
		int colour;     //	a contact colour; of a joint batch's cells, its list in jointCells; of its joints, a colour
		int batch = 0;  //	a joint batch
		int mode = 0;   //	a joint solve's: kJointWarm, kJointBias or kJointRelax; an export's: whether of the poses
	};
	b4_Array<Stage> stages;
	b4_Array<int> blocks;
	//	per joint batch and colour (of solveSoftJointCells' launches), the cells with joints
	b4_Array<b4_Array<int>> jointCells;
	b4_Array<int> firstCells;
	const Step* step = nullptr;
	int bodyStageBodies = 0;
	//	B4_CPU_SOLVER_SCALAR=1: every colour's manifolds solved one by one, by solveManifold from the constraints, as the
	//	overflow's (and the kernels') - the stages' order with the kernels' arithmetic, for comparison with them
	bool scalar = false;
	int firstScalar = 0;  //	the manifolds from there on, in colour order, are solved so: the overflow's, or all

	//	The island path (see solveIslands): groups of whole contact islands, each solved start to end by one thread.
	Step islandStep;              //	the step, with its order: the manifolds by group, then colour, then colour order
	b4_Array<int> parent;         //	per body, union-find over the manifolds' dynamic bodies
	b4_Array<int> groupOf;        //	per island root, its group (per body: -1 for none)
	b4_Array<int> weight;         //	per island root, manifolds and bodies
	b4_Array<int> cellCount;      //	per group and colour, its manifolds (then their first place)
	b4_Array<int> islandOrder;    //	per place of the islands' order, the contact
	b4_Array<int> groupWide;      //	per group and colour, its first Wide (groups * colours + 1)
	b4_Array<int> wideFirst;      //	per Wide, its first place in islandOrder
	b4_Array<int> wideLanes;      //	per Wide, its manifolds
	b4_Array<int> groupBodyStart;  //	per group, its first body in groupBodies (groups + 1)
	b4_Array<int> groupBodies;    //	the moving dynamic bodies, by group
	b4_Array<unsigned char> isDynamic;  //	per body
	b4_Array<int> placeGroup;     //	per contact, a dynamic body of it, then its group
	b4_Array<WideHistory> wideHistory;  //	per Wide, its manifolds' momentum (Step::history, the eight-lane path)
	int numGroups = 0, groupColours = 0;
};

namespace
{
enum StageKind
{
	kPrepareBodies,
	kFinalizeBodies,
	kPrepare,
	kIntegrateVelocities,
	kIntegratePositions,
	kWarmStart,
	kPush,
	kRelax,
	kRestitution,
	kStore,
	kAccumulate,    //	the sub-step's normal impulses into their sums (joints defer it: see relax)
	kJointExport,   //	the bodies copied for the joints
	kJointCells,    //	a joint batch's cells of a colour
	kJointColour,   //	a joint batch's joints of a graph colour (JointBatch::numColours)
	kJointSingle,   //	a batch of one joint
	kJointImport,   //	their velocities copied back
	kIslandGroup,   //	a group of islands, every pass (solveIslands)
	kMomentumPrepare,  //	the manifolds' momentum before a sweep (Step::history): colour 1 with friction, mode the sweep
	kMomentumRestore,  //	and their extrapolated impulses back, after the warm start pass that applied the change
};
//	A joint solve's softness: a sub-step's warm start, a biased (push) or an unbiased (relax, restitution) solve.
enum JointMode
{
	kJointWarm,
	kJointBias,
	kJointRelax,
};
const int kWidePerBlock = 4;     //	a stage block of a colour: 32 manifolds
const int kBodiesPerBlock = 256;  //	of a pass over bodies
const int kOverflowPerBlock = 256;  //	of the overflow's manifolds, prepared or stored
const int kJointCellsPerBlock = 2;  //	of a joint batch's cells of a colour
const int kJointsPerBlock = 16;     //	of a joint batch's joints of a graph colour
const int kScalarPerBlock = 64;     //	of a colour's manifolds, solved one by one (B4_CPU_SOLVER_SCALAR=1)

//	a.resize(n), its capacity doubling as it grows (b4_Array::resize reserves n exactly: an array that grows a little
//	every step would be copied whole every step - the Wides, ~3 KB each, while a scene's contacts build up)
template <typename T>
void growTo(b4_Array<T>& a, size_t n)
{
	if (n > a.capacity())
		a.reserve(std::max(n, 2 * a.capacity()));
	a.resize(n);
}

//	The manifolds at [first, first + lanes) of the colour order, prepared, into w: each lane's constraint first, then
//	the Wide's vectors from them four fields at a time (transposeIn8). (Not lane by lane with Float8::setLane: its
//	vector store, scalar store and vector load back stall on store forwarding, ~110 times a manifold - most of the
//	solver's time on one thread, more than its 13 sweeps.) Lanes past the colour's end read zeros, and solve nothing.
void prepare(Wide& w, const ContactSolver::Step& s, int first, int lanes)
{
	static const ContactConstraint kNoConstraint = {};
	static const BodyMass kNoMass = {};
	w.first = first;
	w.lanes = lanes;
	w.pointCount = 0;
	w.writeA = w.writeB = 0;
	const BodyMass* masses = s.masses;
	ContactConstraint cs[kLanes];
	const ContactConstraint* c[kLanes];
	const BodyMass* ma[kLanes];
	const BodyMass* mb[kLanes];
	for (int l = 0; l < kLanes; l++)
	{
		w.bodyA[l] = w.bodyB[l] = -1;
		if (l >= lanes)
		{
			c[l] = &kNoConstraint;
			ma[l] = mb[l] = &kNoMass;
			continue;
		}
		b4_cuda::pgsmanifold::cpu::prepareManifold(s.order[first + l], s.contacts, s.bodies, s.states, masses, s.prevWarm, s.prevKeys,
													s.prevOrder, s.prevImpulses, s.numPrev, s.nextWarm, s.nextKeys, 1,
													s.params, cs[l]);
		c[l] = &cs[l];
		ma[l] = &masses[cs[l].bodyA];
		mb[l] = &masses[cs[l].bodyB];
		w.bodyA[l] = cs[l].bodyA;
		w.bodyB[l] = cs[l].bodyB;
		if (ma[l]->invI[0].w != 0.f)
			w.writeA |= 1u << l;
		if (mb[l]->invI[0].w != 0.f)
			w.writeB |= 1u << l;
		w.pointCount = std::max(w.pointCount, cs[l].pointCount);
	}
	const float* p[kLanes];
	F8 unused;
	//	(a float4 field of every lane's constraint, or mass, as four vectors)
	const auto field = [&](const b4_cuFloat4& (*of)(const ContactConstraint&), F8& x, F8& y, F8& z, F8& v) {
		for (int l = 0; l < kLanes; l++)
			p[l] = &of(*c[l]).x;
		transposeIn(p, x, y, z, v);
	};
	for (int r = 0; r < 3; r++)
	{
		for (int l = 0; l < kLanes; l++)
			p[l] = &ma[l]->invI[r].x;
		transposeIn(p, w.iA[3 * r], w.iA[3 * r + 1], w.iA[3 * r + 2], r == 0 ? w.mA : unused);
		for (int l = 0; l < kLanes; l++)
			p[l] = &mb[l]->invI[r].x;
		transposeIn(p, w.iB[3 * r], w.iB[3 * r + 1], w.iB[3 * r + 2], r == 0 ? w.mB : unused);
	}
	field([](const ContactConstraint& x) -> const b4_cuFloat4& { return x.normal; }, w.n[0], w.n[1], w.n[2], w.friction);
	field([](const ContactConstraint& x) -> const b4_cuFloat4& { return x.tangent1; }, w.t1[0], w.t1[1], w.t1[2], w.restitution);
	field([](const ContactConstraint& x) -> const b4_cuFloat4& { return x.tangent2; }, w.t2[0], w.t2[1], w.t2[2], w.twistMass);
	field([](const ContactConstraint& x) -> const b4_cuFloat4& { return x.centerA; }, w.cA[0], w.cA[1], w.cA[2], w.twistImpulse);
	field([](const ContactConstraint& x) -> const b4_cuFloat4& { return x.centerB; }, w.cB[0], w.cB[1], w.cB[2], unused);
	for (int k = 0; k < 4; k++)
	{
		for (int l = 0; l < kLanes; l++)
			p[l] = &c[l]->rA[k].x;
		transposeIn(p, w.rA[k][0], w.rA[k][1], w.rA[k][2], w.baseSeparation[k]);
		for (int l = 0; l < kLanes; l++)
			p[l] = &c[l]->rB[k].x;
		transposeIn(p, w.rB[k][0], w.rB[k][1], w.rB[k][2], w.normalMass[k]);
	}
	//	(the points' values, a float4 of four points each)
	const auto points = [&](const b4_cuFloat4& (*of)(const ContactConstraint&), F8* v) { field(of, v[0], v[1], v[2], v[3]); };
	points([](const ContactConstraint& x) -> const b4_cuFloat4& { return x.normalImpulse; }, w.normalImpulse);
	points([](const ContactConstraint& x) -> const b4_cuFloat4& { return x.totalNormalImpulse; }, w.totalNormalImpulse);
	points([](const ContactConstraint& x) -> const b4_cuFloat4& { return x.relativeVelocity; }, w.relativeVelocity);
	points([](const ContactConstraint& x) -> const b4_cuFloat4& { return x.leverArm; }, w.leverArm);
	points([](const ContactConstraint& x) -> const b4_cuFloat4& { return x.restitutionImpulse; }, w.restitutionImpulse);
	field([](const ContactConstraint& x) -> const b4_cuFloat4& { return x.tangentMass; }, w.k00, w.k01, w.k11, w.pushWeight);
	field([](const ContactConstraint& x) -> const b4_cuFloat4& { return x.friction; }, w.friction1, w.friction2, w.isStatic, unused);
}

//	storeImpulsesKernel: the manifolds' impulses for the next step's warm start, at their slots
void store(const Wide& w, const ContactSolver::Step& s)
{
	for (int l = 0; l < w.lanes; l++)
	{
		//	(the contacts are stamped with their places in the sorted order, which are their indices: m_unused1 == index)
		WarmImpulse& out = s.impulses[s.order[w.first + l]];
		out.normal = b4_cuMakeFloat4(w.normalImpulse[0].lane(l), w.normalImpulse[1].lane(l), w.normalImpulse[2].lane(l), w.normalImpulse[3].lane(l));
		const float f1 = w.friction1.lane(l), f2 = w.friction2.lane(l);
		out.friction = b4_cuMakeFloat4(f1 * w.t1[0].lane(l) + f2 * w.t2[0].lane(l), f1 * w.t1[1].lane(l) + f2 * w.t2[1].lane(l),
										f1 * w.t1[2].lane(l) + f2 * w.t2[2].lane(l), w.twistImpulse.lane(l));
	}
}

void store(const ContactConstraint& c, int slot, const ContactSolver::Step& s)
{
	s.impulses[slot] = b4_cuda::pgsmanifold::cpu::warmImpulse(c);
}

struct Bodies8
{
	V3 vA, wA, vB, wB;
	V3 dp;  //	B's minus A's
	Q8 dqA, dqB;
};

template <bool Positions>
inline void gather(const Wide& c, const BodyState* states, Bodies8& b)
{
	const float* p[kLanes];
	F8 w;
	const auto bodyA = [&](int l) { return c.bodyA[l] >= 0 ? &states[c.bodyA[l]] : &kNoBody; };
	const auto bodyB = [&](int l) { return c.bodyB[l] >= 0 ? &states[c.bodyB[l]] : &kNoBody; };
	for (int l = 0; l < kLanes; l++)
		p[l] = &bodyA(l)->v.x;
	transposeIn(p, b.vA.x, b.vA.y, b.vA.z, w);
	for (int l = 0; l < kLanes; l++)
		p[l] = &bodyA(l)->w.x;
	transposeIn(p, b.wA.x, b.wA.y, b.wA.z, w);
	for (int l = 0; l < kLanes; l++)
		p[l] = &bodyB(l)->v.x;
	transposeIn(p, b.vB.x, b.vB.y, b.vB.z, w);
	for (int l = 0; l < kLanes; l++)
		p[l] = &bodyB(l)->w.x;
	transposeIn(p, b.wB.x, b.wB.y, b.wB.z, w);
	if (Positions)
	{
		V3 dpA, dpB;
		for (int l = 0; l < kLanes; l++)
			p[l] = &bodyA(l)->dp.x;
		transposeIn(p, dpA.x, dpA.y, dpA.z, w);
		for (int l = 0; l < kLanes; l++)
			p[l] = &bodyB(l)->dp.x;
		transposeIn(p, dpB.x, dpB.y, dpB.z, w);
		b.dp = dpB - dpA;
		for (int l = 0; l < kLanes; l++)
			p[l] = &bodyA(l)->dq.x;
		transposeIn(p, b.dqA.v.x, b.dqA.v.y, b.dqA.v.z, b.dqA.s);
		for (int l = 0; l < kLanes; l++)
			p[l] = &bodyB(l)->dq.x;
		transposeIn(p, b.dqB.v.x, b.dqB.v.y, b.dqB.v.z, b.dqB.s);
	}
}

//	Static bodies stay at rest: only dynamic bodies' velocities are written.
inline void scatter(const Wide& c, BodyState* states, const Bodies8& b)
{
	float* p[kLanes];
	static float sink[4];
	for (int l = 0; l < kLanes; l++)
		p[l] = c.bodyA[l] >= 0 ? &states[c.bodyA[l]].v.x : sink;
	transposeOut(b.vA.x, b.vA.y, b.vA.z, p, c.writeA);
	for (int l = 0; l < kLanes; l++)
		p[l] = c.bodyA[l] >= 0 ? &states[c.bodyA[l]].w.x : sink;
	transposeOut(b.wA.x, b.wA.y, b.wA.z, p, c.writeA);
	for (int l = 0; l < kLanes; l++)
		p[l] = c.bodyB[l] >= 0 ? &states[c.bodyB[l]].v.x : sink;
	transposeOut(b.vB.x, b.vB.y, b.vB.z, p, c.writeB);
	for (int l = 0; l < kLanes; l++)
		p[l] = c.bodyB[l] >= 0 ? &states[c.bodyB[l]].w.x : sink;
	transposeOut(b.wB.x, b.wB.y, b.wB.z, p, c.writeB);
}

//	An impulse P along the manifold at the anchors (rA, rB): A takes -P, B +P.
inline void apply(const Wide& c, Bodies8& b, const V3& rA, const V3& rB, const V3& P)
{
	b.vA = b.vA - c.mA * P;
	b.wA = b.wA - mul(c.iA, cross(rA, P));
	b.vB = b.vB + c.mB * P;
	b.wB = b.wB + mul(c.iB, cross(rB, P));
}

//	solveFriction: twist friction about the normal, then the central friction at the friction centre
inline void solveFriction(Wide& c, Bodies8& b, const V3& n, F8 friction, F8 totalNormalImpulse, F8 totalTwistLimit)
{
	{
		const F8 twistSpeed = dot(n, b.wB - b.wA);
		const F8 maxImpulse = friction * totalTwistLimit;
		F8 delta = -c.twistMass * twistSpeed;
		const F8 old = c.twistImpulse;
		const F8 impulse = vmin(vmax(old + delta, -maxImpulse), maxImpulse);
		c.twistImpulse = impulse;
		delta = impulse - old;
		b.wA = b.wA - mul(c.iA, delta * n);
		b.wB = b.wB + mul(c.iB, delta * n);
	}
	{
		const V3 t1 = load(c.t1), t2 = load(c.t2), rA = load(c.cA), rB = load(c.cB);
		const V3 vr = (b.vB + cross(b.wB, rB)) - (b.vA + cross(b.wA, rA));
		const F8 vt1 = dot(vr, t1), vt2 = dot(vr, t2);
		F8 d1 = -(c.k00 * vt1 + c.k01 * vt2);
		F8 d2 = -(c.k01 * vt1 + c.k11 * vt2);
		F8 n1 = c.friction1 + d1, n2 = c.friction2 + d2;
		const F8 maxImpulse = friction * totalNormalImpulse;
		const F8 lengthSquared = n1 * n1 + n2 * n2;
		const I8 clamp = lengthSquared > maxImpulse * maxImpulse;
		if (any(clamp))
		{
			const F8 scale = maxImpulse / vsqrt(lengthSquared);
			n1 = vselect(clamp, n1 * scale, n1);
			n2 = vselect(clamp, n2 * scale, n2);
		}
		d1 = n1 - c.friction1;
		d2 = n2 - c.friction2;
		c.friction1 = n1;
		c.friction2 = n2;
		const V3 P = d1 * t1 + d2 * t2;
		apply(c, b, rA, rB, P);
	}
}

void warmStart(Wide& c, BodyState* states)
{
	Bodies8 b;
	gather<false>(c, states, b);
	const V3 n = load(c.n);
	for (int k = 0; k < c.pointCount; ++k)
		apply(c, b, load(c.rA[k]), load(c.rB[k]), c.normalImpulse[k] * n);
	apply(c, b, load(c.cA), load(c.cB), c.friction1 * load(c.t1) + c.friction2 * load(c.t2));
	const V3 P = c.twistImpulse * n;
	b.wA = b.wA - mul(c.iA, P);
	b.wB = b.wB + mul(c.iB, P);
	scatter(c, states, b);
}

//	(the separation of a point: how the anchors moved in the sub-steps, along the normal, and its base separation)
inline F8 separation(const Wide& c, const Bodies8& b, const V3& n, const V3& rA, const V3& rB, int k)
{
	const V3 ds = b.dp + (rotate(b.dqB, rB) - rotate(b.dqA, rA));
	return dot(ds, n) + c.baseSeparation[k];
}

inline F8 normalSpeed(const Bodies8& b, const V3& n, const V3& rA, const V3& rB)
{
	return dot((b.vB + cross(b.wB, rB)) - (b.vA + cross(b.wA, rA)), n);
}

void push(Wide& c, BodyState* states, const Params& p)
{
	Bodies8 b;
	gather<true>(c, states, b);
	const V3 n = load(c.n);
	const I8 isStatic = c.isStatic != splat(0.f);
	const F8 softBias = vselect(isStatic, splat(p.staticSoftness.biasRate), splat(p.contactSoftness.biasRate));
	const F8 softMass = vselect(isStatic, splat(p.staticSoftness.massScale), splat(p.contactSoftness.massScale));
	const F8 softImpulse = vselect(isStatic, splat(p.staticSoftness.impulseScale), splat(p.contactSoftness.impulseScale));
	const I8 rigid = p.staticContactErp > 0.f ? isStatic : I8{};
	//	(solveManifold's: a reduced manifold's points push as the support points they stand for, at most half the
	//	overlap out in a sub-step)
	const F8 rate = softMass * softBias;
	const F8 weight = vmin(vmax(c.pushWeight, splat(1.f)), splat(0.5f) / vmax(rate * splat(p.h), splat(1e-9f)));
	F8 totalNormalImpulse = splat(0.f), totalTwistLimit = splat(0.f);
	for (int k = 0; k < c.pointCount; ++k)
	{
		const V3 rA = load(c.rA[k]), rB = load(c.rB[k]);
		const F8 s = separation(c, b, n, rA, rB, k);
		const I8 speculative = s > splat(0.f);
		const I8 hard = ~speculative & rigid;
		const F8 bias = vselect(speculative, s * splat(p.invH),
								vselect(hard, vmax(splat(p.staticContactErp * p.invH) * s, splat(-p.contactSpeed)),
										vmax(weight * rate * s, splat(-p.contactSpeed))));
		const F8 massScale = vselect(speculative | hard, splat(1.f), softMass);
		const F8 impulseScale = vselect(speculative | hard, splat(0.f), softImpulse);

		const F8 vn = normalSpeed(b, n, rA, rB);
		const F8 old = c.normalImpulse[k];
		F8 delta = -c.normalMass[k] * (massScale * vn + bias) - impulseScale * old;
		const F8 impulse = vmax(old + delta, splat(0.f));
		delta = impulse - old;
		c.normalImpulse[k] = impulse;
		totalNormalImpulse += impulse;
		totalTwistLimit += c.leverArm[k] * impulse;
		apply(c, b, rA, rB, delta * n);
	}
	if (p.pushPassFriction)
		solveFriction(c, b, n, c.friction, totalNormalImpulse, totalTwistLimit);
	scatter(c, states, b);
}

void relax(Wide& c, BodyState* states, const Params& p)
{
	Bodies8 b;
	gather<true>(c, states, b);
	const V3 n = load(c.n);
	F8 totalNormalImpulse = splat(0.f), totalTwistLimit = splat(0.f);
	for (int k = 0; k < c.pointCount; ++k)
	{
		const V3 rA = load(c.rA[k]), rB = load(c.rB[k]);
		const F8 s = separation(c, b, n, rA, rB, k);
		const F8 bias = vselect(s > splat(0.f), s * splat(p.invH), splat(0.f));
		const F8 vn = normalSpeed(b, n, rA, rB);
		const F8 old = c.normalImpulse[k];
		F8 delta = -c.normalMass[k] * (vn + bias);
		const F8 impulse = vmax(old + delta, splat(0.f));
		delta = impulse - old;
		c.normalImpulse[k] = impulse;
		if (!p.deferNormalImpulseAccumulation)
			c.totalNormalImpulse[k] = c.totalNormalImpulse[k] + impulse;
		totalNormalImpulse += impulse;
		totalTwistLimit += c.leverArm[k] * impulse;
		apply(c, b, rA, rB, delta * n);
	}
	solveFriction(c, b, n, c.friction, totalNormalImpulse, totalTwistLimit);
	scatter(c, states, b);
}

void restitution(Wide& c, BodyState* states, const Params& p)
{
	const I8 active = c.restitution != splat(0.f);
	if (!any(active))
		return;
	Bodies8 b;
	gather<true>(c, states, b);
	const V3 n = load(c.n);
	for (int k = 0; k < c.pointCount; ++k)
	{
		const V3 rA = load(c.rA[k]), rB = load(c.rB[k]);
		const F8 relativeVelocity = c.relativeVelocity[k];
		const F8 compression = c.totalNormalImpulse[k] - c.restitutionImpulse[k];
		const I8 armed = (relativeVelocity < splat(-p.restitutionThreshold)) & (compression > splat(0.f));
		const F8 s = separation(c, b, n, rA, rB, k);
		const F8 bias = vselect(armed, c.restitution * relativeVelocity, vselect(s > splat(0.f), s * splat(p.invH), splat(0.f)));
		const F8 normalMass = c.normalMass[k];
		const F8 vn = normalSpeed(b, n, rA, rB);
		const F8 old = c.normalImpulse[k];
		F8 impulse = -normalMass * (vn + bias);
		impulse = vmax(old + impulse, splat(0.f)) - old;
		F8 approach = vmin(vmax(-normalMass * vn, splat(0.f)), vmax(impulse, splat(0.f)));
		const F8 allowance = c.restitution * (compression + approach) - c.restitutionImpulse[k];
		impulse = vselect(armed, vmin(impulse, approach + vmax(allowance, splat(0.f))), impulse);
		//	(manifolds without restitution: nothing)
		impulse = vselect(active, impulse, splat(0.f));
		approach = vselect(active, approach, splat(0.f));
		c.normalImpulse[k] = old + impulse;
		c.restitutionImpulse[k] = c.restitutionImpulse[k] + impulse - approach;
		c.totalNormalImpulse[k] = c.totalNormalImpulse[k] + impulse;
		apply(c, b, rA, rB, impulse * n);
	}
	scatter(c, states, b);
}

//	pgsmomentum's prepare and restore (pgs_momentum_cuda.cu), eight manifolds at a time: before sweep `iteration` (from
//	1) of a kind, the impulses' history seeded (1) or extrapolated - by Nesterov's momentum, restarted where the last
//	sweep's correction opposed the extrapolation, the normal impulses kept non-negative and the friction in its cone -
//	and the change of the impulses left in them for a warm start pass to apply; then the extrapolated impulses restored.
//	Lanes without manifolds have zero impulses: they stay zero. (A point a manifold lacks has a zero impulse and lever
//	arm, so the sums over four points are the sums over its points.)
void momentumPrepare(Wide& w, WideHistory& h, int iteration, bool friction)
{
	const F8 zero = splat(0.f), one = splat(1.f);
	if (iteration == 1)
	{
		for (int j = 0; j < 4; j++)
			h.previousNormal[j] = h.predictedNormal[j] = w.normalImpulse[j];
		h.previousT1 = h.predictedT1 = w.friction1;
		h.previousT2 = h.predictedT2 = w.friction2;
		h.previousTwist = h.predictedTwist = w.twistImpulse;
		h.age = one;
		return;
	}
	const F8 x1 = w.friction1, x2 = w.friction2, xt = w.twistImpulse;
	//	the restart: the last sweep's correction (x - predicted) against the extrapolation (predicted - previous)
	F8 dot = (x1 - h.predictedT1) * (h.predictedT1 - h.previousT1) + (x2 - h.predictedT2) * (h.predictedT2 - h.previousT2) +
			 (xt - h.predictedTwist) * (h.predictedTwist - h.previousTwist);
	for (int j = 0; j < 4; j++)
		dot = dot + (w.normalImpulse[j] - h.predictedNormal[j]) * (h.predictedNormal[j] - h.previousNormal[j]);
	h.age = vselect(dot < zero, zero, h.age + one);
	const I8 accelerate = h.age > one;
	const F8 beta = (h.age - one) / (h.age + splat(2.f));
	F8 yn[4];
	for (int j = 0; j < 4; j++)
	{
		const F8 xn = w.normalImpulse[j];
		yn[j] = vselect(accelerate, vmax(zero, xn + beta * (xn - h.previousNormal[j])), xn);
	}
	F8 y1 = x1, y2 = x2, yt = xt;
	if (friction)
	{
		y1 = vselect(accelerate, x1 + beta * (x1 - h.previousT1), x1);
		y2 = vselect(accelerate, x2 + beta * (x2 - h.previousT2), x2);
		yt = vselect(accelerate, xt + beta * (xt - h.previousTwist), xt);
		//	(projectFriction: the cone of the extrapolated normal impulses, where extrapolated)
		const F8 sum = ((yn[0] + yn[1]) + yn[2]) + yn[3];
		const F8 twist = ((yn[0] * w.leverArm[0] + yn[1] * w.leverArm[1]) + yn[2] * w.leverArm[2]) + yn[3] * w.leverArm[3];
		const F8 limit = w.friction * sum;
		const F8 t2 = y1 * y1 + y2 * y2;
		const I8 clamp = accelerate & (t2 > limit * limit);
		if (any(clamp))
		{
			const F8 scale = limit / vsqrt(t2);
			y1 = vselect(clamp, y1 * scale, y1);
			y2 = vselect(clamp, y2 * scale, y2);
		}
		const F8 twistLimit = w.friction * twist;
		yt = vselect(accelerate, vmin(twistLimit, vmax(zero - twistLimit, yt)), yt);
	}
	for (int j = 0; j < 4; j++)
	{
		h.previousNormal[j] = w.normalImpulse[j];
		h.predictedNormal[j] = yn[j];
		w.normalImpulse[j] = yn[j] - w.normalImpulse[j];
	}
	h.previousT1 = x1, h.previousT2 = x2, h.previousTwist = xt;
	h.predictedT1 = y1, h.predictedT2 = y2, h.predictedTwist = yt;
	w.friction1 = y1 - x1;
	w.friction2 = y2 - x2;
	w.twistImpulse = yt - xt;
}

void momentumRestore(Wide& w, const WideHistory& h)
{
	for (int j = 0; j < 4; j++)
		w.normalImpulse[j] = h.predictedNormal[j];
	w.friction1 = h.predictedT1;
	w.friction2 = h.predictedT2;
	w.twistImpulse = h.predictedTwist;
}

//	Group g of the island path: its bodies and manifolds through every pass of the step, as the stages take them all,
//	in the same order for each body - colour by colour, a colour's Wides one after another. No two groups share a
//	dynamic body, so the groups run at once without waiting for each other; a manifold's arithmetic is its lane's in
//	either path, and so are the results, bit for bit.
void solveIslandGroup(ContactSolver::Data& d, const ContactSolver::Step& s, int g)
{
	const int colours = d.groupColours;
	const int* wide = d.groupWide.data() + (size_t)g * colours;  //	[wide[c], wide[c + 1]): colour c's Wides
	const int* bodies = d.groupBodies.data() + d.groupBodyStart[(size_t)g];
	const int numBodies = d.groupBodyStart[(size_t)g + 1] - d.groupBodyStart[(size_t)g];
	Wide* w = d.wide.data();
	const int first = wide[0], last = wide[colours];
	{
		//	(what the group's manifolds read and write, asked for first, as the stages' kPrepare: the contacts, then
		//	through them the cache entries and the bodies, so the misses overlap)
		const int placeFirst = first < last ? d.wideFirst[(size_t)first] : 0;
		const int placeLast = first < last ? d.wideFirst[(size_t)last - 1] + d.wideLanes[(size_t)last - 1] : 0;
		for (int k = placeFirst; k < placeLast; k++)
		{
			const char* c = reinterpret_cast<const char*>(&s.contacts[s.order[k]]);
			b4_PrefetchRead(c);
			b4_PrefetchRead(c + 64);
		}
		for (int k = placeFirst; k < placeLast; k++)
		{
			const int i = s.order[k];
			const b4_cuContact4Data& c = s.contacts[i];
			const char* next = reinterpret_cast<const char*>(&s.nextWarm[i]);
			for (int line = 0; line < (int)sizeof(WarmContact); line += 64)
				b4_PrefetchWrite(next + line);
			if (c.m_childIndexA < 0x40000000 && c.m_unused2 > 0 && c.m_unused2 <= s.numPrev)
			{
				const char* prev = reinterpret_cast<const char*>(&s.prevWarm[c.m_unused2 - 1]);
				for (int line = 0; line < (int)sizeof(WarmContact); line += 64)
					b4_PrefetchRead(prev + line);
				b4_PrefetchRead(&s.prevImpulses[c.m_unused2 - 1]);
			}
		}
	}
	for (int wi = first; wi < last; wi++)
		prepare(w[wi], s, d.wideFirst[(size_t)wi], d.wideLanes[(size_t)wi]);
	//	(momentum, Step::history: as the stages' - before sweep i from the second of at least three)
	WideHistory* history = s.history ? d.wideHistory.data() : nullptr;
	const auto momentum = [&](int i, int sweeps, bool friction) {
		if (!history || i == 0 || sweeps < 3)
			return;
		for (int wi = first; wi < last; wi++)
			momentumPrepare(w[wi], history[wi], i, friction);
		if (i < 2)
			return;
		for (int wi = first; wi < last; wi++)
			warmStart(w[wi], s.states);
		for (int wi = first; wi < last; wi++)
			momentumRestore(w[wi], history[wi]);
	};
	const bool pushFriction = s.params.pushPassFriction || s.params.frictionAnchors;
	for (int subStep = 0; subStep < s.subSteps; subStep++)
	{
		b4_cuda::pgsmanifold::cpu::integrateVelocities(0, numBodies, bodies, s.bodies, s.masses, s.states, s.params);
		for (int wi = first; wi < last; wi++)
			warmStart(w[wi], s.states);
		for (int i = 0; i < s.pushIterations; i++)
		{
			momentum(i, s.pushIterations, pushFriction);
			for (int wi = first; wi < last; wi++)
				push(w[wi], s.states, s.params);
		}
		b4_cuda::pgsmanifold::cpu::integratePositions(0, numBodies, bodies, s.masses, s.states, s.params);
		for (int i = 0; i < s.relaxIterations; i++)
		{
			momentum(i, s.relaxIterations, true);
			for (int wi = first; wi < last; wi++)
				relax(w[wi], s.states, s.params);
		}
	}
	for (int i = 0; i < s.restitutionIterations; i++)
		for (int wi = first; wi < last; wi++)
			restitution(w[wi], s.states, s.params);
	for (int wi = first; wi < last; wi++)
		store(w[wi], s);
	b4_cuda::pgsmanifold::cpu::finalizeBodies(0, numBodies, bodies, s.bodies, s.states);
}

//	The island path's groups, for `workers` threads: false where it does not apply (the stages then solve the step).
//	Islands: the dynamic bodies joined by manifolds (static bodies join none). Groups: whole islands, by body order,
//	about the same work each; a group's manifolds, colour by colour, in Wides of eight. It takes steps without joints,
//	per-body properties or an overflow, whose islands are small enough to share out: the largest at most an eighth of
//	the work.
bool buildIslandGroups(ContactSolver::Data& d, const ContactSolver::Step& s, int workers)
{
	if (s.numJointBatches > 0 || s.params.bodyProps || s.numColours < 2 || s.numBodies <= 0)
		return false;
	const int colours = s.numColours - 1;  //	(without the overflow)
	const int placed = s.colourOffsets[colours];
	if (s.colourOffsets[colours + 1] != placed || placed <= 0)
		return false;  //	(manifolds in the overflow: they share bodies, solved in order by the stages)
	//	(no overflow: the colours hold every contact, [0, placed) - the passes below go over them in their own order,
	//	reading each contact once, and over the colour order only through small arrays)
	const int n = s.numBodies;
	d.isDynamic.resize((size_t)n);
	unsigned char* isDynamic = d.isDynamic.data();
	for (int i = 0; i < n; i++)
		isDynamic[i] = s.bodies[i].m_invMass != 0.f;
	d.parent.resize((size_t)n);
	int* parent = d.parent.data();
	for (int i = 0; i < n; i++)
		parent[i] = i;
	const auto find = [parent](int x) {
		while (parent[x] != x)
			x = parent[x] = parent[parent[x]];
		return x;
	};
	//	per contact, a dynamic body of it (its island's, once the islands are known)
	growTo(d.placeGroup, (size_t)placed);
	int* contactBody = d.placeGroup.data();  //	(then the contact's group)
	for (int c = 0; c < placed; c++)
	{
		const b4_cuContact4Data& k = s.contacts[c];
		int a = std::abs(k.m_bodyAPtrAndSignBit), b = std::abs(k.m_bodyBPtrAndSignBit);
		a = a < n && isDynamic[a] ? a : -1;
		b = b < n && isDynamic[b] ? b : -1;
		if (a < 0 && b < 0)
			return false;  //	(a manifold of no dynamic body: none of an island's)
		contactBody[c] = a >= 0 ? a : b;
		if (a >= 0 && b >= 0)
		{
			const int ra = find(a), rb = find(b);
			if (ra != rb)
				parent[std::max(ra, rb)] = std::min(ra, rb);  //	(the lower root: the same islands every run)
		}
	}
	//	every body to its root (parent[i] is its root from here on); per root its work: 4 per manifold, 1 per moving body
	for (int i = 0; i < n; i++)
		parent[i] = parent[parent[i]] == parent[i] ? parent[i] : find(i);
	d.weight.assign((size_t)n, 0);
	int* weight = d.weight.data();
	for (int c = 0; c < placed; c++)
		weight[parent[contactBody[c]]] += 4;
	const int numMoving = s.list ? s.numListed : s.numBodies;
	for (int t = 0; t < numMoving; t++)
	{
		const int i = s.list ? s.list[t] : t;
		if (i >= 0 && i < n && isDynamic[i])
			weight[parent[i]] += 1;
	}
	long long total = 0;
	int largest = 0;
	for (int i = 0; i < n; i++)
		if (parent[i] == i)
		{
			total += weight[i];
			largest = std::max(largest, weight[i]);
		}
	if (total <= 0 || (long long)largest * 8 > total)
		return false;
	//	the groups: islands by root, in about 4 groups a worker (fewer when the step is small: a group's Wides fill up)
	const int numGroups = (int)std::max(1ll, std::min<long long>((long long)workers * 4, total / 256));
	d.groupOf.resize((size_t)n);
	int* groupOf = d.groupOf.data();  //	(per root)
	{
		int g = 0;
		long long acc = 0;
		for (int i = 0; i < n; i++)
		{
			if (parent[i] != i || weight[i] == 0)
				continue;
			groupOf[i] = g;
			acc += weight[i];
			if (g + 1 < numGroups && acc * numGroups >= total * (g + 1))
				g++;
		}
	}
	for (int c = 0; c < placed; c++)
		contactBody[c] = groupOf[parent[contactBody[c]]];
	const int* contactGroup = contactBody;
	//	the manifolds by group and colour (counting sort, each colour's order kept)
	d.cellCount.assign((size_t)numGroups * colours, 0);
	int* cell = d.cellCount.data();
	for (int c = 0; c < colours; c++)
		for (int k = s.colourOffsets[c]; k < s.colourOffsets[c + 1]; k++)
			cell[(size_t)contactGroup[s.order[k]] * colours + c]++;
	d.groupWide.resize((size_t)numGroups * colours + 1);
	int numWide = 0;
	for (int gc = 0, at = 0; gc < numGroups * colours; gc++)
	{
		d.groupWide[(size_t)gc] = numWide;
		numWide += (cell[gc] + kLanes - 1) / kLanes;
		const int count = cell[gc];
		cell[gc] = at;  //	(its first place)
		at += count;
	}
	d.groupWide[(size_t)numGroups * colours] = numWide;
	growTo(d.islandOrder, (size_t)placed);
	growTo(d.wideFirst, (size_t)std::max(numWide, 1));
	growTo(d.wideLanes, (size_t)std::max(numWide, 1));
	for (int gc = 0; gc < numGroups * colours; gc++)
	{
		const int end = gc + 1 < numGroups * colours ? cell[gc + 1] : placed;
		for (int wi = d.groupWide[(size_t)gc], at = cell[gc]; at < end; wi++, at += kLanes)
		{
			d.wideFirst[(size_t)wi] = at;
			d.wideLanes[(size_t)wi] = std::min(kLanes, end - at);
		}
	}
	for (int c = 0; c < colours; c++)
		for (int k = s.colourOffsets[c]; k < s.colourOffsets[c + 1]; k++)
		{
			const int contact = s.order[k];
			d.islandOrder[(size_t)cell[(size_t)contactGroup[contact] * colours + c]++] = contact;
		}
	//	the moving dynamic bodies by group
	d.groupBodyStart.assign((size_t)numGroups + 1, 0);
	for (int t = 0; t < numMoving; t++)
	{
		const int i = s.list ? s.list[t] : t;
		if (i >= 0 && i < n && isDynamic[i])
			d.groupBodyStart[(size_t)groupOf[parent[i]] + 1]++;
	}
	for (int g = 0; g < numGroups; g++)
		d.groupBodyStart[(size_t)g + 1] += d.groupBodyStart[(size_t)g];
	growTo(d.groupBodies, (size_t)std::max(d.groupBodyStart[(size_t)numGroups], 1));
	{
		b4_Array<int>& cursor = d.cellCount;  //	(reused: per group, its next body)
		cursor.assign((size_t)numGroups, 0);
		for (int t = 0; t < numMoving; t++)
		{
			const int i = s.list ? s.list[t] : t;
			if (!(i >= 0 && i < n && isDynamic[i]))
				continue;
			const int g = groupOf[parent[i]];
			d.groupBodies[(size_t)(d.groupBodyStart[(size_t)g] + cursor[(size_t)g]++)] = i;
		}
	}
	if (d.wide.size() < (size_t)numWide)
		growTo(d.wide, (size_t)numWide);
	if (s.history && d.wideHistory.size() < (size_t)numWide)
		growTo(d.wideHistory, (size_t)numWide);
	d.islandStep = s;
	d.islandStep.order = d.islandOrder.data();
	d.numGroups = numGroups;
	d.groupColours = colours;
	return true;
}

void runStage(void* context, int stage, int block)
{
	ContactSolver::Data& d = *static_cast<ContactSolver::Data*>(context);
	const ContactSolver::Step& s = *d.step;
	const ContactSolver::Data::Stage& st = d.stages[(size_t)stage];
	const int numMoving = s.list ? s.numListed : s.numBodies;
	const int overflow = s.numColours - 1;
	switch (st.kind)
	{
		case kPrepare:
		{
			if (st.colour == overflow || d.scalar)
			{
				//	(to the constraints, which the overflow is solved from)
				const int first = s.colourOffsets[st.colour] + block * kOverflowPerBlock;
				const int last = std::min(s.colourOffsets[st.colour + 1], first + kOverflowPerBlock);
				for (int i = first; i < last; i++)
					b4_cuda::pgsmanifold::cpu::prepareManifold(s.order[i], s.contacts, s.bodies, s.states, s.masses, s.prevWarm,
																s.prevKeys, s.prevOrder, s.prevImpulses, s.numPrev,
																s.nextWarm, s.nextKeys, 1, s.params, s.constraints[i]);
				break;
			}
			const int begin = d.wideOffsets[(size_t)st.colour], end = d.wideOffsets[(size_t)st.colour + 1];
			const int wideFirst = begin + block * kWidePerBlock, wideLast = std::min(end, begin + (block + 1) * kWidePerBlock);
			//	(what the block's manifolds read and write, asked for first: their contacts, then through them the cache
			//	entries and the bodies, so the misses overlap instead of coming one after the other)
			const int first = s.colourOffsets[st.colour] + (wideFirst - begin) * kLanes;
			const int last = std::min(s.colourOffsets[st.colour + 1], s.colourOffsets[st.colour] + (wideLast - begin) * kLanes);
			for (int k = first; k < last; k++)
			{
				const char* c = reinterpret_cast<const char*>(&s.contacts[s.order[k]]);
				b4_PrefetchRead(c);
				b4_PrefetchRead(c + 64);
			}
			for (int k = first; k < last; k++)
			{
				const int i = s.order[k];
				const b4_cuContact4Data& c = s.contacts[i];
				const char* next = reinterpret_cast<const char*>(&s.nextWarm[i]);
				for (int line = 0; line < (int)sizeof(WarmContact); line += 64)
					b4_PrefetchWrite(next + line);
				if (c.m_childIndexA < 0x40000000 && c.m_unused2 > 0 && c.m_unused2 <= s.numPrev)  //	(a reduced manifold's: its weight)
				{
					const char* prev = reinterpret_cast<const char*>(&s.prevWarm[c.m_unused2 - 1]);
					for (int line = 0; line < (int)sizeof(WarmContact); line += 64)
						b4_PrefetchRead(prev + line);
					b4_PrefetchRead(&s.prevImpulses[c.m_unused2 - 1]);
				}
				for (int body : {std::abs(c.m_bodyAPtrAndSignBit), std::abs(c.m_bodyBPtrAndSignBit)})
				{
					b4_PrefetchRead(&s.bodies[body]);
					b4_PrefetchRead(&s.states[body]);
					b4_PrefetchRead(&s.masses[body]);
					b4_PrefetchRead(reinterpret_cast<const char*>(&s.masses[body]) + 64);
				}
			}
			for (int wi = wideFirst; wi < wideLast; wi++)
			{
				const int at = s.colourOffsets[st.colour] + (wi - begin) * kLanes;
				prepare(d.wide[(size_t)wi], s, at, std::min(kLanes, s.colourOffsets[st.colour + 1] - at));
			}
			break;
		}
		case kStore:
		{
			const int total = d.wideOffsets[(size_t)overflow];
			const int wideBlocks = (total + kWidePerBlock - 1) / kWidePerBlock;
			if (block < wideBlocks)
			{
				for (int wi = block * kWidePerBlock; wi < std::min(total, (block + 1) * kWidePerBlock); wi++)
					store(d.wide[(size_t)wi], s);
				break;
			}
			const int first = d.firstScalar + (block - wideBlocks) * kOverflowPerBlock;
			const int last = std::min(s.colourOffsets[overflow + 1], first + kOverflowPerBlock);
			for (int i = first; i < last; i++)
				store(s.constraints[i], s.order[i], s);
			break;
		}
		case kAccumulate:
		{
			//	(as accumulateNormalImpulsesKernel)
			const int total = d.wideOffsets[(size_t)overflow];
			const int wideBlocks = (total + kWidePerBlock - 1) / kWidePerBlock;
			if (block < wideBlocks)
			{
				for (int wi = block * kWidePerBlock; wi < std::min(total, (block + 1) * kWidePerBlock); wi++)
				{
					Wide& w = d.wide[(size_t)wi];
					for (int k = 0; k < 4; k++)
						w.totalNormalImpulse[k] = w.totalNormalImpulse[k] + w.normalImpulse[k];
				}
				break;
			}
			const int first = d.firstScalar + (block - wideBlocks) * kOverflowPerBlock;
			const int last = std::min(s.colourOffsets[overflow + 1], first + kOverflowPerBlock);
			for (int i = first; i < last; i++)
				for (int k = 0; k < 4; k++)
					s.constraints[i].totalNormalImpulse.s[k] += s.constraints[i].normalImpulse.s[k];
			break;
		}
		case kJointExport:
		case kJointImport:
		{
			const int count = s.singleBodyA >= 0 ? 2 : s.numBodies;
			const int first = block * kBodiesPerBlock, last = std::min(count, (block + 1) * kBodiesPerBlock);
			if (st.kind == kJointExport)
				b4_cuda::pgsmanifold::cpu::exportJointBodies(first, last, s.singleBodyA, s.singleBodyB, s.bodies, s.states,
															  s.jointBodies, st.mode != 0);
			else
				b4_cuda::pgsmanifold::cpu::importJointVelocities(first, last, s.singleBodyA, s.singleBodyB, s.jointBodies,
																  s.states);
			break;
		}
		case kJointCells:
		case kJointColour:
		case kJointSingle:
		{
			const ContactSolver::JointBatch& j = s.jointBatches[st.batch];
			const bool bias = st.mode == kJointBias;
			const float biasRate = bias ? s.jointBiasRate : 0.f, massScale = bias ? s.jointMassScale : 1.f;
			const float impulseScale = bias ? s.jointImpulseScale : 0.f;
			auto* bodies = reinterpret_cast<b4_cuda::joint::b4_RigidBodyCL*>(s.jointBodies);
			if (st.kind == kJointSingle)
			{
				b4_cuda::joint::cpu::solveSingleSoftJoint(bodies, s.jointInertias, j.constraints, j.states, s.params.h, biasRate,
														   massScale, impulseScale, st.mode == kJointWarm, j.dissipationOnly);
				break;
			}
			if (st.kind == kJointColour)
			{
				//	(no two joints of a colour share a dynamic body: its blocks run in parallel, the same whatever the
				//	threads)
				const int begin = j.colourOffsets[st.colour], end = j.colourOffsets[st.colour + 1];
				const int first = begin + block * kJointsPerBlock;
				const int count = std::min(end, first + kJointsPerBlock) - first;
				b4_cuda::joint::cpu::solveSoftJointList(j.colourJoints + first, count, bodies, s.jointInertias,
														 j.constraints, j.states, s.params.h, biasRate, massScale,
														 impulseScale, st.mode == kJointWarm, j.dissipationOnly);
				break;
			}
			const b4_Array<int>& cells = d.jointCells[(size_t)st.colour];
			const int first = block * kJointCellsPerBlock;
			const int count = std::min((int)cells.size(), first + kJointCellsPerBlock) - first;
			b4_cuda::joint::cpu::solveSoftJointCells(cells.data() + first, count, bodies, s.jointInertias, j.constraints,
													  j.states, j.records, j.counts, j.offsets, j.batches, s.params.h,
													  biasRate, massScale, impulseScale, st.mode == kJointWarm,
													  j.dissipationOnly);
			break;
		}
		case kIslandGroup:
			solveIslandGroup(d, s, block);
			break;
		case kMomentumPrepare:
		case kMomentumRestore:
		{
			//	the Wides (eight at a time), then the manifolds solved one by one - all of them, d.scalar - from the
			//	constraints (the per-manifold history, by place)
			const int total = d.scalar ? 0 : d.wideOffsets[(size_t)overflow];
			const int wideBlocks = (total + kWidePerBlock - 1) / kWidePerBlock;
			if (block < wideBlocks)
			{
				for (int wi = block * kWidePerBlock; wi < std::min(total, (block + 1) * kWidePerBlock); wi++)
				{
					if (st.kind == kMomentumPrepare)
						momentumPrepare(d.wide[(size_t)wi], d.wideHistory[(size_t)wi], st.mode, st.colour != 0);
					else
						momentumRestore(d.wide[(size_t)wi], d.wideHistory[(size_t)wi]);
				}
				break;
			}
			const int first = d.firstScalar + (block - wideBlocks) * kOverflowPerBlock;
			const int last = std::min(s.colourOffsets[s.numColours], first + kOverflowPerBlock);
			if (st.kind == kMomentumPrepare)
				b4_cuda::pgsmomentum::cpu::prepare(first, last, s.constraints, s.history, st.mode, true, st.colour != 0);
			else
				b4_cuda::pgsmomentum::cpu::restore(first, last, s.constraints, s.history);
			break;
		}
		case kPrepareBodies:
			b4_cuda::pgsmanifold::cpu::prepareBodies(block * kBodiesPerBlock, std::min(s.numPrepare, (block + 1) * kBodiesPerBlock),
													  s.prepareList, s.bodies, s.inertias, s.states, s.masses, s.localAabbs,
													  s.params.bodyProps);
			break;
		case kFinalizeBodies:
			b4_cuda::pgsmanifold::cpu::finalizeBodies(block * kBodiesPerBlock, std::min(numMoving, (block + 1) * kBodiesPerBlock),
													   s.list, s.bodies, s.states, s.params.bodyProps);
			break;
		case kIntegrateVelocities:
			b4_cuda::pgsmanifold::cpu::integrateVelocities(block * kBodiesPerBlock, std::min(numMoving, (block + 1) * kBodiesPerBlock), s.list, s.bodies,
								s.masses, s.states, s.params);
			break;
		case kIntegratePositions:
			b4_cuda::pgsmanifold::cpu::integratePositions(block * kBodiesPerBlock, std::min(numMoving, (block + 1) * kBodiesPerBlock), s.list, s.masses,
							   s.states, s.params);
			break;
		default:
		{
			const Pass pass = st.kind == kWarmStart ? PASS_WARM_START : st.kind == kPush ? PASS_PUSH
							: st.kind == kRelax	   ? PASS_RELAX
												   : PASS_RESTITUTION;
			if (st.colour == overflow)
			{
				//	the overflow: in order, as solveInOrderKernel
				b4_cuda::pgsmanifold::cpu::solveManifolds(pass, s.colourOffsets[overflow], s.colourOffsets[overflow + 1], s.masses, s.states,
							   s.constraints, s.params);
				break;
			}
			if (d.scalar)
			{
				const int first = s.colourOffsets[st.colour] + block * kScalarPerBlock;
				b4_cuda::pgsmanifold::cpu::solveManifolds(pass, first, std::min(s.colourOffsets[st.colour + 1], first + kScalarPerBlock),
														   s.masses, s.states, s.constraints, s.params);
				break;
			}
			const int end = d.wideOffsets[(size_t)st.colour + 1];
			for (int wi = d.wideOffsets[(size_t)st.colour] + block * kWidePerBlock;
				 wi < std::min(end, d.wideOffsets[(size_t)st.colour] + (block + 1) * kWidePerBlock); wi++)
			{
				Wide& w = d.wide[(size_t)wi];
				switch (st.kind)
				{
					case kWarmStart:
						warmStart(w, s.states);
						break;
					case kPush:
						push(w, s.states, s.params);
						break;
					case kRelax:
						relax(w, s.states, s.params);
						break;
					default:
						restitution(w, s.states, s.params);
						break;
				}
			}
			break;
		}
	}
}
}  // namespace

ContactSolver::ContactSolver() : m_data(new Data) {}
ContactSolver::~ContactSolver() { delete m_data; }

bool ContactSolver::supports(const Params& p)
{
	return !p.splitPush && !p.frictionAnchors && !p.bodyProps && !p.restitutionPropagation && !p.triTangentVels;
}

void ContactSolver::solve(const Step& s)
{
	Data& d = *m_data;
	d.step = &s;
	static const bool scalar = getenv("B4_CPU_SOLVER_SCALAR") && atoi(getenv("B4_CPU_SOLVER_SCALAR")) != 0;
	d.scalar = scalar || s.scalar;

	//	The island path: with more than one thread (B4_CPU_ISLANDS=0: never, 2: on one thread too), when the step's
	//	contact islands are small - most scenes of separate bodies or small piles on static ground - groups of whole
	//	islands solve every pass on a thread each: two stages for the step instead of a few for every colour of every
	//	pass, with their barriers. The same results as the stages', bit for bit (see solveIslandGroup).
	static const int islands = getenv("B4_CPU_ISLANDS") ? atoi(getenv("B4_CPU_ISLANDS")) : 1;
	const int workers = mmp_cpu::hardwareThreads();
	bool islandPath = false;
	if (!d.scalar && islands != 0 && (workers > 1 || islands == 2))
	{
		B4_PROFILE("island groups");
		islandPath = buildIslandGroups(d, s, workers);
	}
	if (islandPath)
	{
		B4_PROFILE("island solve");
		d.step = &d.islandStep;
		d.stages.clear();
		d.blocks.clear();
		if (s.numPrepare > 0)
		{
			d.stages.push_back(Data::Stage{kPrepareBodies, 0});
			d.blocks.push_back((s.numPrepare + kBodiesPerBlock - 1) / kBodiesPerBlock);
		}
		d.stages.push_back(Data::Stage{kIslandGroup, 0});
		d.blocks.push_back(d.numGroups);
		mmp_cpu::Stages stages{(int)d.stages.size(), d.blocks.data(), runStage, &d};
		mmp_cpu::runStages(stages);
		d.step = nullptr;
		return;
	}
	const bool contacts = s.numColours > 0;
	const int overflow = s.numColours - 1;  //	(-1 without contacts)
	d.firstScalar = contacts ? s.colourOffsets[d.scalar ? 0 : overflow] : 0;
	d.wideOffsets.assign((size_t)std::max(s.numColours, 0) + 1, 0);
	for (int c = 0; c < s.numColours; c++)
	{
		const int count = c < overflow && !d.scalar ? s.colourOffsets[c + 1] - s.colourOffsets[c] : 0;
		d.wideOffsets[(size_t)c + 1] = d.wideOffsets[(size_t)c] + (count + kLanes - 1) / kLanes;
	}
	const int numWide = contacts ? d.wideOffsets[(size_t)overflow] : 0;
	if (d.wide.size() < (size_t)numWide)
		growTo(d.wide, (size_t)numWide);

	const int numMoving = s.list ? s.numListed : s.numBodies;
	const int bodyBlocks = (numMoving + kBodiesPerBlock - 1) / kBodiesPerBlock;
	d.stages.clear();
	d.blocks.clear();
	const auto add = [&](int kind, int colour, int blocks) {
		if (blocks <= 0)
			return;
		d.stages.push_back(Data::Stage{kind, colour});
		d.blocks.push_back(blocks);
	};
	const int numOverflow = contacts ? s.colourOffsets[overflow + 1] - s.colourOffsets[overflow] : 0;
	const int overflowBlocks = (numOverflow + kOverflowPerBlock - 1) / kOverflowPerBlock;
	const int numScalar = contacts ? s.colourOffsets[overflow + 1] - d.firstScalar : 0;
	const int perManifoldBlocks = (numWide + kWidePerBlock - 1) / kWidePerBlock + (numScalar + kOverflowPerBlock - 1) / kOverflowPerBlock;
	const auto colours = [&](int kind) {
		if (!contacts)
			return;
		for (int c = 0; c < overflow; c++)
		{
			const int count = s.colourOffsets[c + 1] - s.colourOffsets[c];
			if (d.scalar)
				add(kind, c, (count + (kind == kPrepare ? kOverflowPerBlock : kScalarPerBlock) - 1) /
								 (kind == kPrepare ? kOverflowPerBlock : kScalarPerBlock));
			else
				add(kind, c, (d.wideOffsets[(size_t)c + 1] - d.wideOffsets[(size_t)c] + kWidePerBlock - 1) / kWidePerBlock);
		}
		if (numOverflow > 0)
			add(kind, overflow, kind == kPrepare ? overflowBlocks : 1);
	};
	add(kPrepareBodies, 0, (s.numPrepare + kBodiesPerBlock - 1) / kBodiesPerBlock);
	//	(each colour's manifolds prepared as they are then solved: by the same blocks, so mostly by the same threads)
	colours(kPrepare);

	//	The joints: per batch and colour of its cells, those with joints. A joint solve, as the kernels' (solveJoints in
	//	b4_GpuPgsContactSolverCUDA::stepManifold, the pipeline's sweep): the bodies copied, the poses too but for the
	//	unbiased solves, which keep the biased ones' (the positions integrated in between); the batches, each in the
	//	iterations its own count spreads over the solves; the velocities copied back.
	const bool joints = s.numJointBatches > 0;
	d.jointCells.clear();
	d.firstCells.assign((size_t)std::max(s.numJointBatches, 0), 0);
	b4_Array<int>& firstCells = d.firstCells;
	for (int b = 0; b < s.numJointBatches; b++)
	{
		const JointBatch& j = s.jointBatches[b];
		firstCells[(size_t)b] = (int)d.jointCells.size();
		if (!j.records || j.numColours > 0)
			continue;
		for (int colour = 0; colour < (j.numGroups ? 1 : 9); colour++)
		{
			d.jointCells.emplace_back();
			b4_cuda::joint::cpu::softJointCells(j.counts, j.split, colour, j.numGroups, d.jointCells.back());
		}
	}
	const int jointBodyBlocks = s.singleBodyA >= 0 ? 1 : (s.numBodies + kBodiesPerBlock - 1) / kBodiesPerBlock;
	const auto jointSolve = [&](int mode, int iteration, int total) {
		d.stages.push_back(Data::Stage{kJointExport, 0, 0, mode != kJointRelax});
		d.blocks.push_back(jointBodyBlocks);
		for (int b = 0; b < s.numJointBatches; b++)
		{
			const JointBatch& j = s.jointBatches[b];
			if (mode != kJointWarm && iteration > 0)
			{
				const int budget = std::min(total, j.iterations);
				if ((iteration * budget) / total == ((iteration - 1) * budget) / total)
					continue;
			}
			if (!j.records)
			{
				d.stages.push_back(Data::Stage{kJointSingle, 0, b, mode});
				d.blocks.push_back(1);
				continue;
			}
			if (j.numColours > 0)
			{
				//	by graph colour, as the kernels on a GPU (solveSoftJointList): a stage per colour
				for (int colour = 0; colour < j.numColours; colour++)
				{
					const int count = j.colourOffsets[colour + 1] - j.colourOffsets[colour];
					if (count > 0)
					{
						d.stages.push_back(Data::Stage{kJointColour, colour, b, mode});
						d.blocks.push_back((count + kJointsPerBlock - 1) / kJointsPerBlock);
					}
				}
				continue;
			}
			for (int list = firstCells[(size_t)b]; list < firstCells[(size_t)b] + (j.numGroups ? 1 : 9); list++)
			{
				const int cells = (int)d.jointCells[(size_t)list].size();
				if (cells > 0)
				{
					d.stages.push_back(Data::Stage{kJointCells, list, b, mode});
					d.blocks.push_back((cells + kJointCellsPerBlock - 1) / kJointCellsPerBlock);
				}
			}
		}
		d.stages.push_back(Data::Stage{kJointImport, 0, 0, 0});
		d.blocks.push_back(jointBodyBlocks);
	};

	//	Momentum before sweep i of a kind (sweepContact's in b4_GpuPgsContactSolverCUDA::stepManifold): from the second
	//	sweep of at least three, the history seeded, then from the third the change of the extrapolated impulses applied
	//	by a warm start pass and the impulses restored.
	const int momentumBlocks = contacts ? perManifoldBlocks : 0;
	if (s.history && numWide > 0 && d.wideHistory.size() < (size_t)numWide)
		growTo(d.wideHistory, (size_t)numWide);
	const auto momentum = [&](int i, int sweeps, bool friction) {
		if (!s.history || i == 0 || sweeps < 3 || momentumBlocks <= 0)
			return;
		d.stages.push_back(Data::Stage{kMomentumPrepare, friction ? 1 : 0, 0, i});
		d.blocks.push_back(momentumBlocks);
		if (i < 2)
			return;
		colours(kWarmStart);
		d.stages.push_back(Data::Stage{kMomentumRestore, 0});
		d.blocks.push_back(momentumBlocks);
	};
	const bool pushFriction = s.params.pushPassFriction || s.params.frictionAnchors;
	for (int subStep = 0; subStep < s.subSteps; subStep++)
	{
		add(kIntegrateVelocities, 0, bodyBlocks);
		colours(kWarmStart);
		if (!joints)
		{
			for (int i = 0; i < s.pushIterations; i++)
			{
				momentum(i, s.pushIterations, pushFriction);
				colours(kPush);
			}
			add(kIntegratePositions, 0, bodyBlocks);
			for (int i = 0; i < s.relaxIterations; i++)
			{
				momentum(i, s.relaxIterations, true);
				colours(kRelax);
			}
			continue;
		}
		jointSolve(kJointWarm, -2, s.pushCount);
		for (int i = 0; i < s.pushCount; i++)
		{
			jointSolve(kJointBias, i, s.pushCount);
			if (s.pushIterations > 0 &&
				((i + 1) * s.contactPushCount) / s.pushCount != (i * s.contactPushCount) / s.pushCount)
				colours(kPush);
		}
		add(kIntegratePositions, 0, bodyBlocks);
		for (int i = 0; i < s.relaxCount; i++)
		{
			if (s.relaxIterations > 0 &&
				(i == 0 || (i * s.contactRelaxCount) / s.relaxCount != ((i - 1) * s.contactRelaxCount) / s.relaxCount))
				colours(kRelax);
			jointSolve(kJointRelax, i, s.relaxCount);
		}
		if (s.relaxIterations > 0)
			add(kAccumulate, 0, perManifoldBlocks);
	}
	if (contacts && s.restitutionIterations > 0)
		for (int sweep = 0; sweep < (joints ? s.sweeps : 1); sweep++)
		{
			for (int i = 0; i < s.restitutionIterations; i++)
				colours(kRestitution);
			if (joints)
				jointSolve(kJointRelax, sweep, s.sweeps);
		}
	add(kStore, 0, perManifoldBlocks);
	add(kFinalizeBodies, 0, bodyBlocks);

	mmp_cpu::Stages stages{(int)d.stages.size(), d.blocks.data(), runStage, &d};
	mmp_cpu::runStages(stages);
	d.step = nullptr;
}
}  // namespace b4_cpu
