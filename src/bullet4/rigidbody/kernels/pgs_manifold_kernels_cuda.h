// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
Contact step kernels for b4_GpuPgsContactSolverCUDA's manifold step model: soft contacts with warm
starting, sub-stepping and a relax pass, as options of the PGS solver.

Per step:
    prepareBodies       world inverse inertia, solver velocities, zero deltas
    prepareContacts     constraint rows from the batched contacts, warm impulses
    [ integrateVelocities -> warmStart -> push (soft bias) -> integratePositions
      -> relax (no bias) ] x subSteps
    restitution         optional, after the sub-steps
    storeImpulses       impulses kept for the next step's warm start
    finalize            positions and orientations from the accumulated deltas

The contact passes (warmStart, push, relax, restitution) walk the spatial cells
and batches b4_SolverCUDA::sortAndBatch builds, exactly as the PGS solve kernels do:
cells of one colour share no dynamic body, and within a cell the constraints of one
batch do not either, so a pass is 8 launches with no atomics.

The contact model:
  * normal impulses per point, with anchors fixed at the start of the step and the
    separation re-evaluated every sub-step from the bodies' accumulated deltas;
  * soft contact (hertz, damping ratio) in the biased pass, stiffer against static
    bodies, capped push-out speed; speculative contacts land on the surface;
  * optionally a split push (Params::splitPush, as Bullet's split impulse): the
    biased pass solves the velocities without the push-out of a penetration, which
    goes to push velocities instead (its own impulse per point, from zero each
    sub-step), which integratePositions adds to the velocities to move the bodies
    and drops (robots: their push arrays, b4_RobotDynamicsCUDA.h) - so pushing a
    penetration out adds no velocity;
  * friction at the manifold's weighted centre as one coupled 2D impulse clamped to
    a disc, plus twist friction about the normal - solved in the relax pass only;
  * optionally friction anchors (Params::frictionAnchors): the push pass's friction
    also pulls back the slip of the material points at the friction centre, measured
    from the bodies' poses and carried from step to step while the contact sticks
    (see anchorSlip and solveFriction in the .cu), so that a part held inside the
    friction cone does not creep;
  * warm starting from the previous step, matched per contact by body pair and per
    point by the nearest anchor in body A's frame (clipped points carry no
    feature ids);
  * contact recycling: a pair that has barely moved reuses last step's manifold,
    normal and anchors frozen, with only the separations updated.
Not included: rolling resistance, conveyor tangent speed, sleeping, and continuous
collision.
*/
#ifndef B4_PGS_MANIFOLD_KERNELS_CUDA_H
#define B4_PGS_MANIFOLD_KERNELS_CUDA_H

#include <cuda_runtime.h>
#include <cstdint>

#include "bullet4/shared/body_properties.h"
#include "bullet4/shared/cuda_math.h"

struct b4_cuContact4Data;
struct b4_cuRigidBodyData;
struct b4_cuInertiaData;

namespace b4_cuda
{
namespace pgsmanifold
{
// Encoding in ContactConstraint::friction.z (zero extra bytes in ContactConstraint):
//   0         : dynamic-dynamic, isotropic (bit-identical to prior encoding)
//   1         : involves static body, isotropic (bit-identical to prior encoding)
//   2 + ratio : involves static body, anisotropic (ratio = frictionAlong / frictionAcross > 0)
//   -ratio    : dynamic-dynamic, anisotropic (ratio = frictionAlong / frictionAcross > 0)
__host__ __device__ __forceinline__ bool frictionIsStatic(float fz) { return fz > 0.f; }
__host__ __device__ __forceinline__ bool frictionHasAniso(float fz) { return fz < 0.f || fz > 1.5f; }
__host__ __device__ __forceinline__ float frictionAnisoRatio(float fz)
{
	return fz > 1.5f ? (fz - 2.f) : (fz < 0.f ? -fz : 1.f);
}
__host__ __device__ __forceinline__ float encodeFrictionZ(bool isStatic, float ratio, bool hasAniso)
{
	if (!hasAniso) return isStatic ? 1.f : 0.f;
	const float r = ratio > 1e-4f ? ratio : 1e-4f;
	return isStatic ? (2.f + r) : (-r);
}
__host__ __device__ __forceinline__ float anisoFactor(float3 axisWorld, float scaleAlong, float3 dir)
{
	const float c = axisWorld.x * dir.x + axisWorld.y * dir.y + axisWorld.z * dir.z;
	const float c2 = c * c;
	const float s = scaleAlong > 1e-3f ? scaleAlong : 1e-3f;
	const float perp2 = (1.f - c2) > 0.f ? (1.f - c2) : 0.f;
	return 1.f / sqrtf(c2 / (s * s) + perp2);
}
// Exact energy-minimizing impulse projection onto the anisotropic friction ellipse
// (n1 / limit1)^2 + (n2 / limit2)^2 <= 1 in the effective-mass metric K = [[kx, ky], [ky, kz]].
__host__ __device__ __forceinline__ void frictionInEllipse(float& n1, float& n2, float kx, float ky, float kz,
														   float limit1, float limit2)
{
	if (!(limit1 > 0.f && limit2 > 0.f))
	{
		n1 = 0.f;
		n2 = 0.f;
		return;
	}
	float y1 = n1 / limit1;
	float y2 = n2 / limit2;
	float s = y1 * y1 + y2 * y2;
	if (s <= 1.f) return;
	const float det = kx * kz - ky * ky;
	if (det > 0.f)
	{
		const float inv = 1.f / det;
		const float a00 = kz * inv, a01 = -ky * inv, a11 = kx * inv;
		const float b1 = limit1 * (a00 * n1 + a01 * n2);
		const float b2 = limit2 * (a01 * n1 + a11 * n2);
		const float b00 = a00 * limit1 * limit1;
		const float b01 = a01 * limit1 * limit2;
		const float b11 = a11 * limit2 * limit2;
		float lambda = 0.f;
		for (int i = 0; i < 12 && s > 1.00001f; ++i)
		{
			float p = b00 + lambda, q = b11 + lambda;
			const float denomDet = p * q - b01 * b01;
			if (!(denomDet > 0.f)) break;
			float j = 1.f / denomDet;
			const float quad = q * y1 * y1 - 2.f * b01 * y1 * y2 + p * y2 * y2;
			if (!(quad > 0.f)) break;
			lambda += (sqrtf(s) - 1.f) * s / (j * quad);
			p = b00 + lambda;
			q = b11 + lambda;
			const float denomDet2 = p * q - b01 * b01;
			if (!(denomDet2 > 0.f)) break;
			j = 1.f / denomDet2;
			y1 = j * (q * b1 - b01 * b2);
			y2 = j * (p * b2 - b01 * b1);
			s = y1 * y1 + y2 * y2;
		}
	}
	const float scale = s > 1.f ? 1.f / sqrtf(s) : 1.f;
	n1 = limit1 * y1 * scale;
	n2 = limit2 * y2 * scale;
}

///	The (hertz, damping ratio) spring as the three scalars the impulse update uses.
struct Softness
{
	float biasRate;
	float massScale;
	float impulseScale;
	float pad;
};

struct Params
{
	float h, invH, dt, invDt;
	Softness contactSoftness;  // dynamic vs dynamic
	Softness staticSoftness;   // against a static body: twice the hertz, half the damping
	float contactSpeed;        // cap on the push-out speed, m/s
	float maxLinearSpeed;
	float maxAngularSpeed;     // B4_MAX_ROTATION per full step
	float linearDamping;       // 1/s, Pade approximated
	float angularDamping;
	float restitutionThreshold;
	float warmStartScale;      // 1, or 0 to disable warm starting
	float warmStartTolerance2; // squared anchor distance for matching points across steps
	float speculativeDistance; // friction centre weighting, as B4_SPECULATIVE_DISTANCE
	int enableGyroscopic;
	int deferNormalImpulseAccumulation; // coupled sweeps count compression once per substep
	int pushPassFriction;          // 1: the push pass applies friction too (Settings::pushPassFriction)
	float twistFriction;           // scale of the twist friction's lever arms (Settings::twistFriction)
	float robotContactErp;         // > 0: rigid push for robot manifolds (Settings::robotContactErp)
	float staticContactErp;        // > 0: rigid push against static bodies (Settings::staticContactErp)
	float restOffset;              // contacts rest this far apart (Settings::restOffset)
	float recycleDistance;         // B4_CONTACT_RECYCLE_DISTANCE; 0 disables contact recycling
	float recycleAngularDistance;  // B4_CONTACT_RECYCLE_ANGULAR_DISTANCE (a squared quaternion dot)
	//	the same for manifolds of two or more points (see prepareContactsKernel)
	float recycleDistanceMulti;
	float recycleAngularDistanceMulti;
	int persistentContacts;        // 1: Bullet's persistent manifolds instead (Settings::persistentContacts)
	int splitPush;                 // 1: the push-out of penetrations as split impulse (see above)
	int frictionAnchors;           // 1: friction anchors (Settings::frictionAnchors, see above)
	int restitutionPropagation;    // 1: multi-body elastic wave propagation during PASS_RESTITUTION
	float anchorMaxSlip;           // with frictionAnchors: a slip carried to the next step is dropped past this [m]
	float anchorMaxTwist;          // ... and a twist about the normal past this [rad]
	b4_cuFloat4* pushVelocities;  // with splitPush: per body its push velocity, linear then angular (2 each)
	const int* collidableFlags;    // B4_COLLIDABLE_* bits per collidable, or 0 (b4_GpuStepSolverArgsCUDA)
	const b4_BodyProperties* bodyProps;  // optional per-body properties (kinematic, rollingResistance, tangentVelocity, flags)
	const b4_cuFloat4* triTangentVels;   // optional per-triangle tangent velocities across concave meshes (null when unused)
	const int* bodyTriTangentOffsets;    // per-body start offset into triTangentVels (-1 if none)
	const int* bodyTriTangentCounts;     // per-body triangle count in triTangentVels
	b4_cuFloat4 gravity;
};

///	Solver velocities and the position/rotation accumulated over the sub-steps.
struct BodyState
{
	b4_cuFloat4 v;   // linear velocity
	b4_cuFloat4 w;   // angular velocity
	b4_cuFloat4 dp;  // delta position
	b4_cuFloat4 dq;  // delta rotation, quaternion (x, y, z, w)
};

///	Mass properties frozen for the step: the world inverse inertia (rows, w of row 0
///	= inverse mass) and the local inertia the gyroscopic solve needs.
struct BodyMass
{
	b4_cuFloat4 invI[3];
	b4_cuFloat4 localI[3];
	b4_cuFloat4 maxExtent;  // per local axis, for the contact recycling test
};

///	One manifold (one b4_Contact4), up to four points. Point data is packed four to a
///	float4 so a thread reads a manifold with a few wide loads.
struct ContactConstraint
{
	b4_cuFloat4 normal;    // from A to B; w = friction
	b4_cuFloat4 tangent1;  // w = restitution
	b4_cuFloat4 tangent2;  // w = twist mass
	b4_cuFloat4 centerA;   // friction centre relative to A; w = twist impulse
	b4_cuFloat4 centerB;   // w = 1: a robot link's manifold (b4_ArticulationKernelsCUDA.h), not solved here
	b4_cuFloat4 rA[4];     // anchors; w = base separation
	b4_cuFloat4 rB[4];     // w = normal mass
	b4_cuFloat4 normalImpulse;
	b4_cuFloat4 totalNormalImpulse;
	b4_cuFloat4 relativeVelocity;
	b4_cuFloat4 leverArm;
	b4_cuFloat4 restitutionImpulse;
	b4_cuFloat4 tangentMass;  // inverse 2x2, (k00, k01, k11); w = push weight (a reduced manifold's: see reduceManifolds)
	b4_cuFloat4 friction;     // accumulated (t1, t2) impulse; z = 1 against a static body; w = rollingResistance
	b4_cuFloat4 pushImpulse;  // with Params::splitPush: the sub-step's push-out impulse per point
	//	with Params::frictionAnchors: the slip along (tangent1, tangent2) and the twist about the normal that the
	//	friction anchor had at the step's start (carried in from earlier steps); w = tangentVelocity1
	b4_cuFloat4 anchor;
	//	with Params::frictionAnchors: the share of the friction impulse (t1, t2, twist) the anchor's pull added, which
	//	leaks away (see solveFriction in the .cu); w = tangentVelocity2
	b4_cuFloat4 anchorImpulse;
	int bodyA, bodyB, pointCount, batch;
};

///	A manifold kept for the next step: for warm starting, and for contact
///	recycling, which reuses it outright while the pair has barely moved.
struct WarmContact
{
	int bodyA, bodyB, childA, childB;
	b4_cuFloat4 normal;              // world, A to B, as built; w = point count
	b4_cuFloat4 anchorA[4];          // world, as built; w = separation when built (persistent: the point on A, in A's frame)
	b4_cuFloat4 anchorB[4];          // w unused (impulses are in WarmImpulse) (persistent: the point on B, in B's frame)
	//	with Params::frictionAnchors the friction anchor's slip at the step's end (a vector in the tangent plane, in
	//	A's frame) and its twist about the normal (w), which the next step's manifold of the pair carries on; else 0
	b4_cuFloat4 frictionImpulse;
	b4_cuFloat4 cachedQA, cachedQB;  // orientations when the manifold was built
	b4_cuFloat4 relativePosition;    // B's position in A's frame when built
	b4_cuFloat4 relativeRotation;    // conj(qA) * qB when built
};

///	A manifold's accumulated impulses, kept for the next step's warm start
///	alongside its WarmContact (same index). Separate, so storing them is one
///	32-byte write per manifold.
struct WarmImpulse
{
	b4_cuFloat4 normal;    // per point
	b4_cuFloat4 friction;  // world vector; w = twist impulse
};

enum Pass
{
	PASS_WARM_START = 0,
	PASS_PUSH,
	PASS_RELAX,
	PASS_RESTITUTION,
	//	Robots only (b4_GpuArticulationsCUDA::solvePass): the warm start and then the
	//	push pass of each robot in one launch, which reads the robots' rows from DRAM
	//	once instead of twice. Never given to the rigid passes.
	PASS_WARM_PUSH,
};

///	`localAabbs` are the narrowphase's local-space AABBs, two float4 (min, max)
///	per collidable; they give each body's extent for the recycling test.
///
///	The passes over bodies (prepareBodies, integrateVelocities, integratePositions,
///	finalizeBodies) go over every body, or with a list over the bodies list[0 .. *gCount)
///	(those that can move: b4_GpuActiveBodiesCUDA), at most numBodies: the count stays on the
///	device, the grid striding over it (b4_GridStrideCUDA.h).
void prepareBodies(int numBodies, b4_cuRigidBodyData* bodies, b4_cuInertiaData* inertias, BodyState* states,
				   BodyMass* masses, const b4_cuFloat4* localAabbs, cudaStream_t stream, const int* list = nullptr,
				   const int* gCount = nullptr, const b4_BodyProperties* bodyProps = nullptr);

///	`contacts` are the batched contacts (b4_SolverCUDA's contact buffer after
///	sortAndBatch); constraint i is built from contact i. The previous step's
///	WarmContacts/WarmImpulses are looked up through `prevKeys`, sorted, with
///	`prevOrder` mapping a sorted position back to one (null: the identity).
///
///	sortedSlots: the contacts were in determinism-sorted order before batching
///	and stampSlots() recorded each one's position there; constraint i then
///	caches its manifold at that position, and writes its key to nextKeys, so
///	the next step's table is in key order with no sorting. Otherwise it caches
///	at i and the table is sorted afterwards (storeImpulses .. gatherWarmKeys).
///
///	The contact-indexed functions take an optional count on the device
///	(gNumContacts; numContacts is then a capacity, the launches' width), and
///	prepareContacts the previous step's (gNumPrev, for numPrev), so that no
///	count is needed on the host.
void prepareContacts(int numContacts, const b4_cuContact4Data* contacts, const b4_cuRigidBodyData* bodies,
					 const BodyState* states, const BodyMass* masses, ContactConstraint* constraints,
					 const WarmContact* prevWarm, const unsigned long long* prevKeys, const int* prevOrder,
					 const WarmImpulse* prevImpulses, int numPrev, WarmContact* nextWarm,
					 unsigned long long* nextKeys, bool sortedSlots, const Params& params, cudaStream_t stream,
					 const int* gNumContacts = nullptr, const int* gNumPrev = nullptr);

///	Manifold reduction (Settings::maxManifoldsPerPair): the contacts, sorted by body pair, with every pair of more
///	than `threshold` manifolds as one manifold of at most four points per normal direction (see the kernels), to
///	`out` and its count to gOut. A pair with a body whose collidable has B4_COLLIDABLE_NO_MANIFOLD_REDUCTION in
///	collidableFlags (or 0: none) is not reduced. outCount, offsets, reducedAt, bigStarts and scratch hold
///	`capacity` entries, numBig one; temp, CUB's scan storage: called with temp null it returns the bytes that needs
///	and does nothing.
size_t reduceManifolds(int capacity, const b4_cuContact4Data* contacts, const int* gCount,
					   const b4_cuRigidBodyData* bodies, const int* collidableFlags, int threshold, int cells, float h,
					   int* outCount, int* offsets, int* reducedAt, int* bigStarts, int* numBig,
					   b4_cuContact4Data* scratch, b4_cuContact4Data* out, int* gOut, void* temp, size_t tempBytes,
					   cudaStream_t stream);

///	A count on the device set from the host (a launch: captured into graphs with the value it had).
void setCount(int* count, int value, cudaStream_t stream);

///	out: a's contacts, the first min(*aCount, aCapacity), then b's, the first min(*bCount, bCapacity) (a null count:
///	its capacity), and their total to outCount; out holds aCapacity + bCapacity. The launch depends on the capacities
///	only, so it stays the same in a step's graph while the counts change.
void appendContacts(const b4_cuContact4Data* a, const int* aCount, int aCapacity, const b4_cuContact4Data* b,
					const int* bCount, int bCapacity, b4_cuContact4Data* out, int* outCount, cudaStream_t stream);

///	Before batching: contact i records i (in m_unused1), its sorted position.
void stampSlots(int numContacts, b4_cuContact4Data* contacts, cudaStream_t stream, const int* gNumContacts = nullptr);

void integrateVelocities(int numBodies, const b4_cuRigidBodyData* bodies, const BodyMass* masses, BodyState* states,
						 const Params& params, cudaStream_t stream, const int* list = nullptr, const int* gCount = nullptr);

void integratePositions(int numBodies, const BodyMass* masses, BodyState* states, const Params& params,
						cudaStream_t stream, const int* list = nullptr, const int* gCount = nullptr);

///	One Gauss-Seidel pass over every contact: 8 colour launches over the grid.
void solvePass(Pass pass, const BodyMass* masses, BodyState* states, ContactConstraint* constraints,
			   const unsigned int* cellCounts, const unsigned int* cellOffsets, const int* batchSizes,
			   b4_cuInt4 grid, const Params& params, cudaStream_t stream, int numGroups = 0);

///	The warm start by bodies (CUDA, rigid manifolds without robots, joints, split push or a body list): per dynamic body
///	the manifolds it is in, A's or B's side, stably sorted by body - refs holds constraint * 2 + side, ranges per body
///	its [begin, end) in refs - built once a step; then each sub-step's integrateVelocitiesWarm applies a body's
///	cached impulses right after its velocity integration, the warm start pass's arithmetic side by side, in place of
///	that pass's colour launches (eight a sub-step for the cells). keysIn/Out and refsIn/Out hold 2 * capacity entries,
///	ranges numBodies; temp is CUB's: with temp null, nothing is launched and the bytes it needs are returned.
size_t buildWarmRefs(int capacity, const ContactConstraint* constraints, const int* gCount, const BodyMass* masses,
					 int numBodies, unsigned int* keysIn, unsigned int* keysOut, int* refsIn, int* refsOut,
					 b4_cuInt2* ranges, void* temp, size_t tempBytes, cudaStream_t stream);
void integrateVelocitiesWarm(int numBodies, const b4_cuRigidBodyData* bodies, const BodyMass* masses, BodyState* states,
							 const Params& params, cudaStream_t stream, const ContactConstraint* constraints,
							 const int* refs, const b4_cuInt2* ranges);

///	Persistent cooperative CUDA solver: runs all sub-steps (integrateVelocities, warm-start, push,
///	integratePositions, relax) and optional restitution passes in a single cooperative grid kernel launch
///	using grid.sync() barriers, preserving exact bit-for-bit solve order while eliminating >100 launch
///	boundaries per step. Returns false on CPU or when cooperative launch is unavailable (caller falls back).
bool solveAllSubStepsCoop(int numBodies, const b4_cuRigidBodyData* bodies, const BodyMass* masses, BodyState* states,
						  ContactConstraint* constraints, const unsigned int* cellCounts,
						  const unsigned int* cellOffsets, const int* batchSizes, b4_cuInt4 grid, const Params& params,
						  const int* list, const int* gListed, int subSteps, int pushIterations, int relaxIterations,
						  int restitutionIterations, cudaStream_t stream, int numGroups = 0);

///	One Gauss-Seidel pass over contacts in colours instead of cells (the CPU backend's: colourContacts in
///	b4_GpuPgsContactSolverCUDA): colour c is constraints [colourOffsets[c], colourOffsets[c + 1]), no two of which
///	share a dynamic body, so it is one launch with a thread per manifold; the last of the numColours ranges is the
///	overflow, solved in order by one thread. colourOffsets (numColours + 1) is in host memory.
#ifdef B4_CPU
//	The CPU backend's solver stages (cpu/b4_CpuContactSolver.cpp): the passes over bodies, bodies [first, last) of the
//	list (or all), and the manifolds [first, last) of a pass solved in order, as the kernels do.
namespace cpu
{
void integrateVelocities(int first, int last, const int* list, const b4_cuRigidBodyData* bodies, const BodyMass* masses,
						 BodyState* states, const Params& p);
void integratePositions(int first, int last, const int* list, const BodyMass* masses, BodyState* states, const Params& p);
void prepareBodies(int first, int last, const int* list, b4_cuRigidBodyData* bodies, b4_cuInertiaData* inertias,
				   BodyState* states, BodyMass* masses, const b4_cuFloat4* localAabbs,
				   const b4_BodyProperties* bodyProps = nullptr);
void finalizeBodies(int first, int last, const int* list, b4_cuRigidBodyData* bodies, const BodyState* states,
					const b4_BodyProperties* bodyProps = nullptr);
void solveManifolds(Pass pass, int first, int last, const BodyMass* masses, BodyState* states,
					ContactConstraint* constraints, const Params& p);
//	what storeImpulses keeps of a constraint
WarmImpulse warmImpulse(const ContactConstraint& c);
//	exportJointBodies' and importJointVelocities' bodies [first, last) (with bodyA >= 0: 0 is bodyA, 1 bodyB)
void exportJointBodies(int first, int last, int bodyA, int bodyB, const b4_cuRigidBodyData* bodies,
					   const BodyState* states, b4_cuRigidBodyData* jointBodies, bool beginSubstep);
void importJointVelocities(int first, int last, int bodyA, int bodyB, const b4_cuRigidBodyData* jointBodies,
						   BodyState* states);
//	Whether prepareManifold will reuse the cached manifold of contact c's pair (contact recycling, with the cache in key
//	order: sortedSlots): if so, c - its bodies and children set - gets that manifold, and it returns its index in the
//	cache plus one (else 0). For the narrowphase, which then leaves the pair (cpu/b4_CpuRecycle.h).
int recycledContact(b4_cuContact4Data& c, const b4_cuRigidBodyData* bodies, const BodyMass* masses,
					const WarmContact* prevWarm, const unsigned long long* prevKeys, const int* prevOrder, int numPrev,
					const Params& p, int* cursor = nullptr);
//	prepareContacts' manifold i: its constraint, and its entry in the next step's cache (nextWarm, nextKeys)
void prepareManifold(int i, const b4_cuContact4Data* contacts, const b4_cuRigidBodyData* bodies, const BodyState* states,
					 const BodyMass* masses, const WarmContact* prevWarm, const unsigned long long* prevKeys,
					 const int* prevOrder, const WarmImpulse* prevImpulses, int numPrev, WarmContact* nextWarm,
					 unsigned long long* nextKeys, int sortedSlots, const Params& p, ContactConstraint& constraint);
}  // namespace cpu
#endif

///	Deterministic GPU graph colouring for contact manifolds (zero host sync, CUDA-graph capturable):
///	assigns each manifold a conflict-free colour in [0, numColours) using deterministic atomicMin
///	matching per dynamic body (overflow -> colour numColours), stably radix-sorts contacts into
///	contactsOut by colour, and writes device colourOffsets[0..numColours+1] plus *maxUsedColourOut.
///	Call with sortTemp == nullptr first to query required CUB temporary storage bytes.
constexpr int kGpuMaxColours = 16;

size_t colourContactsGpu(int numContacts, const b4_cuContact4Data* contactsIn, b4_cuContact4Data* contactsOut,
						 const int* gNumContacts, int numBodies, int staticIdx, int numColours,
						 unsigned int* bodyWinner, unsigned int* keysIn, unsigned int* keysOut, int* valsIn,
						 int* valsOut, int* colourOffsets, int* maxUsedColourOut, void* sortTemp,
						 size_t sortTempBytes, cudaStream_t stream);

///	One Gauss-Seidel pass over GPU-coloured manifolds whose colourOffsets live on the device
///	(zero host sync, CUDA-graph capturable). Launches 1 thread per manifold for colours [0, activeColours),
///	then solves any remaining colours [activeColours, totalColours] in order.
void solvePassColouredDevice(Pass pass, const BodyMass* masses, BodyState* states, ContactConstraint* constraints,
							 const int* colourOffsetsGpu, int activeColours, int totalColours, int maxContacts,
							 int numBodies, const Params& params, cudaStream_t stream);

void solvePassColoured(Pass pass, const BodyMass* masses, BodyState* states, ContactConstraint* constraints,
					   const int* colourOffsets, int numColours, const Params& params, cudaStream_t stream);

///	Writes each constraint's impulses to its slot (see prepareContacts). Without
///	sortedSlots it also writes (bodyB, index) sort data for the lookup; the caller
///	then sorts by bodyB, re-keys by bodyA, sorts again and gathers the keys.
///	With anchorBodies (the step-start bodies), anchorStates and anchorWarm (Params::frictionAnchors) it also writes
///	each manifold's friction anchor at the step's end, from the bodies' accumulated deltas, to its WarmContact
///	(frictionImpulse) in anchorWarm, dropping a slip past maxSlip or a twist past maxTwist.
void storeImpulses(int numContacts, const ContactConstraint* constraints, const b4_cuContact4Data* contacts,
				   WarmImpulse* impulses, b4_cuInt2* sortData, bool sortedSlots, cudaStream_t stream,
				   const int* gNumContacts = nullptr, const b4_cuRigidBodyData* anchorBodies = nullptr,
				   const BodyState* anchorStates = nullptr, WarmContact* anchorWarm = nullptr, float maxSlip = 0.f,
				   float maxTwist = 0.f);
///	A cached manifold's childA after clearRobotWarm: no contact has it, so lookups never find the manifold.
constexpr int kClearedChild = -2;

///	Make the cached manifolds (warm starting, recycling) that involve a body flagged in `flags` (one per pipeline body,
///	device, nonzero = clear) unfindable for the next step. Launch over `capacity`, the count from gCount when non-null.
void clearBodyWarm(int capacity, const int* gCount, WarmContact* warm, WarmImpulse* impulses, int numBodies,
				   const int* flags, cudaStream_t stream);

///	bodyFlags[b] = 1 for the link bodies of the robot copies flagged in copyFlags (copy c = instance firstInstance + c),
///	else 0; bodyLinks: per body its (instance, link) or (-1, -1).
void robotFlagsToBodies(int numBodies, const b4_cuInt2* bodyLinks, int firstInstance, int numCopies, const int* copyFlags,
						int* bodyFlags, cudaStream_t stream);

void rekeyByBodyA(int numContacts, const WarmContact* warm, b4_cuInt2* sortData, cudaStream_t stream,
				  const int* gNumContacts = nullptr);
void gatherWarmKeys(int numContacts, const WarmContact* warm, const b4_cuInt2* sortData, unsigned long long* keys,
					int* order, cudaStream_t stream, const int* gNumContacts = nullptr);

void finalizeBodies(int numBodies, b4_cuRigidBodyData* bodies, const BodyState* states, cudaStream_t stream,
					const int* list = nullptr, const int* gCount = nullptr,
					const b4_BodyProperties* bodyProps = nullptr);

///	Contact filtering & sensor overlap capture (the built-in step_filtered stage):
///	zeroes m_worldNormalOnB.w on contacts whose bodies are disabled, fail group/mask checks,
///	appear in sorted filterPairs ((min(a,b) << 32) | max(a,b)), or involve a sensor body.
///	Sensor overlaps are optionally recorded into sensorOut[0..*sensorCountGpu).
void filterContacts(int numContacts, b4_cuContact4Data* contacts, const b4_BodyProperties* bodyProps,
					int numBodyProps, const unsigned long long* filterPairs, int numFilterPairs,
					b4_ContactEvent* sensorOut, int* sensorCountGpu, int sensorCapacity, cudaStream_t stream,
					const int* gNumContacts = nullptr);

// Snapshot substep transforms without changing the step-start bodies used by
// contact anchors. Between sweeps only velocities change. Inertia stays frozen
// for the full step, matching the contact solver's BodyMass.
void exportJointBodies(int numBodies, const b4_cuRigidBodyData* bodies, const BodyState* states,
					   b4_cuRigidBodyData* jointBodies, bool beginSubstep, cudaStream_t stream, int bodyA = -1, int bodyB = -1);
void importJointVelocities(int numBodies, const b4_cuRigidBodyData* jointBodies, BodyState* states, cudaStream_t stream, int bodyA = -1, int bodyB = -1);
void accumulateNormalImpulses(int numContacts, ContactConstraint* constraints, cudaStream_t stream,
							  const int* gNumContacts = nullptr);
///	The step's impulses (opt-in, b4_GpuPgsContactSolverCUDA::setRecordStepImpulses): after each sub-step,
///	adds every manifold's accumulated impulses of that sub-step (the per-point normal impulses, the friction
///	impulse as a world vector, the twist impulse in w) to out, at the manifold's cache slot (sortedSlots:
///	contacts[i].m_unused1, else i), the slot of its WarmContact. out is zeroed before the step's first sub-step,
///	so after the step it holds the impulses the step applied (without restitution's).
void accumulateStepImpulses(int numContacts, const ContactConstraint* constraints, const b4_cuContact4Data* contacts,
							bool sortedSlots, WarmImpulse* out, cudaStream_t stream, const int* gNumContacts = nullptr);

}  // namespace pgsmanifold
}  // namespace b4_cuda

#endif  //B4_PGS_MANIFOLD_KERNELS_CUDA_H
