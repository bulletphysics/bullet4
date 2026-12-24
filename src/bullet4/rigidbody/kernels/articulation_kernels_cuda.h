// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
Kernels of b4_GpuArticulationsCUDA: articulated bodies - robots in reduced
coordinates, whose dynamics are built in (b4_RobotDynamicsCUDA.h) or computed
by an external engine, such as Tiny Differentiable Simulator's baked kernels
(tds_bake) - in the contact passes of the PGS solver's manifold model
(b4_PgsManifoldKernelsCUDA.h).

A robot with n degrees of freedom (joint velocities qd) is one body to the
contact solver. Its links are bodies of the pipeline ("proxies") with
collision shapes, so the broadphase and narrowphase find their contacts like
any other body's, but their poses come from the robot's dynamics. A contact row
on a link acts through the robot's joint space: with the row's Jacobian J over
the degrees of freedom that move the link, built from their world motion
vectors, the robot's response to a unit impulse is w = M^-1 J^T, and the row's
effective mass is 1 / (J w + the other body's term). A robot with built-in
dynamics computes w as Bullet's btMultiBody::calcAccelerationDeltasMultiDof,
from its articulated body algorithm (responseToImpulse), an external engine's
from the factorization M = L^T D L of its mass matrix along the kinematic tree
(Featherstone, Rigid Body Dynamics Algorithms, section 6.5).

An external engine's arrays are in structure-of-arrays layout: element k of
robot copy i is at array[k * stride + i]. An Instance points at its copy's
first element. (A robot with built-in dynamics has its own arrays, stride 1.)
    qd       n joint velocities: the floating base's angular and linear
             velocity in world coordinates first, if it has one
    factor   for each degree of freedom i: D(i), then L(i, j) for the
             ancestors j = parent[i], parent[parent[i]], ... (factorIndex[i]
             is where D(i) is); not for robots with built-in dynamics
    axis     6 per degree of freedom: its angular velocity w and the linear
             velocity v of the point at the robot frame's origin for qd = 1,
             so that a point p of a link moves with the sum of (v + w x p) qd
             over the link's chain of degrees of freedom
    links    7 per link (the base is link 0): position, quaternion (x, y, z, w)
Positions are in the robot's frame, which is translated by Instance::origin in
the world.

Each contact pass (warm start, push, relax) solves the manifolds of robots in
a separate launch after the pass over the rigid manifolds: one warp per robot,
which walks its manifolds in order with qd in shared memory, the lanes spread
over the degrees of freedom. Robots of one colour run at once, so robots that
can touch each other or the same dynamic body need different colours: fixed
ones (Instance::colour), or with dynamic colours this step's from its contacts
(colourRobots), then robots of the serial list one after the other.
*/
#ifndef B4_ARTICULATION_KERNELS_CUDA_H
#define B4_ARTICULATION_KERNELS_CUDA_H

#include <cuda_runtime.h>

#include "bullet4/shared/cuda_math.h"
#include "bullet4/rigidbody/kernels/pgs_manifold_kernels_cuda.h"
#include "bullet4/rigidbody/kernels/robot_dynamics_cuda.h"

struct b4_cuRigidBodyData;

namespace b4_cuda
{
namespace articulation
{
enum
{
	//	Rows of a manifold: the normals of up to four points, the two friction
	//	directions at the friction centre, and the twist about the normal.
	kRows = 7,
	kRowTangent1 = 4,
	kRowTangent2 = 5,
	kRowTwist = 6,
	//	Longest chain of degrees of freedom that move a link held in registers, one per lane. Longer chains (deep
	//	robots, up to the robot dynamics' bodies) take the global-rows path (P = 0): their Jacobians are read from the
	//	row buffer a lane-stride at a time, and their responses' paths go to Tables::rowScratch / responseScratch.
	kMaxChain = 32,
	//	Most degrees of freedom of a robot (robot dynamics: at most robot::kMaxBodies bodies, plus a floating base).
	kMaxDofs = 512,
	//	Dynamic colours (colourRobots): at most this many, and the colour of robots
	//	in the serial list.
	kMaxColours = 32,
	kSerialColour = 1 << 20,
	//	colourRobots: the rounds of the multi-block colouring, and the ints of its
	//	stats (colours, serial, then the robots left after each round)
	kColourRounds = 16,
	kColourStats = 2 + kColourRounds,
	//	colourRobots: more robots than this are coloured by the whole GPU (two
	//	launches per round), fewer by one block (no launches per round)
	kSingleBlockColourRobots = 2048,
};

///	A kind of robot: its kinematic tree, in a shared pool of ints.
struct Type
{
	int numDofs;
	int numLinks;
	int parent;       // pool offset of parent[numDofs], -1 for the root
	int factorIndex;  // pool offset of factorIndex[numDofs]
	int chainStart;   // pool offset of numLinks + 1 chain starts (prefix sums)
	int chainDofs;    // pool offset of the chains, each ancestors first
	int adjacent;     // pool offset of numLinks x numLinks flags: one link is an ancestor of the other
	int numCouplings;  // a robot model's coupling constraints (robot::Model::numCouplings), 0 for others
	int factorSize;    // floats of an instance's factor: D(i) and L(i, j) of each degree of freedom's ancestors j
	int levels;        // pool offset of the degrees of freedom by their depth (root first), for a level at a time
	int levelStart;    // pool offset of numLevels + 1 starts of the levels in it (prefix sums)
	int numLevels;
	//	Joint limits as rows of the contact solve (an external engine's robots, Tables::limitRowsOn): numLimits
	//	limited degrees of freedom (pool offset limitDofs), each one's coordinate in the instance's positions (pool
	//	offset limitQ: Instance::q[limitQ[k] * stride]), and their lower and upper ends (fpool offset limitRange:
	//	lower[numLimits], then upper[numLimits]).
	int numLimits;
	int limitDofs;
	int limitQ;
	int limitRange;
	//	pool offset of each limit's chain (its degree of freedom and its ancestors, root first: a row in factor
	//	coordinates, Tables::factorRows): numLimits + 1 starts, then the chains (from limitChains + numLimits + 1)
	int limitChains;
};

///	One robot, see the layout above.
struct Instance
{
	float* qd;
	const float* factor;
	const float* axis;
	const float* links;
	int stride;
	int type;
	int colour;
	int robot;  // its robot::Robot with built-in dynamics, -1 for an external engine's
	b4_cuFloat4 origin;
	const float* q;  // an external engine's robot's positions (element k at q[k * stride]), for its limit rows; or null
};

///	A manifold with at least one link of a robot.
struct Manifold
{
	int constraint;  // in the manifold model's ContactConstraint array
	int side[2];     // the Side of body A and of body B, -1 for other bodies
	int owner;       // the instance whose warp solves it
};

///	A link of a robot in a manifold; its rows follow in the row buffer.
struct Side
{
	int instance;
	int link;
	int constraint;
	int isB;
};

///	A manifold as its robot's warp solves it, in the order of the robots'
///	ranges: everything to load its rows without following indices.
struct SolveRecord
{
	int constraint;
	int side[2];      // -1 for other bodies
	int instance[2];  // of the robot sides
	int numDofs[2];
	int pointCount;  // the manifold's contact points (its constraint's): the rows to read
	int body[2];     // the constraint's bodyA and bodyB, so that their states load with the constraint
};

///	A body of the pipeline that is a link of a robot.
struct Proxy
{
	int body;
	int instance;
	int link;
	int pad;
};

///	The registered robots, in device memory.
///	A point of a link of a robot held at a target: a soft point to point
///	constraint, three rows (world x, y, z) solved with the robot's contacts in its
///	passes - picking with the mouse, as a rigid body is held by a joint.
struct Pick
{
	int instance;  // -1 for none
	int link;
	int pad[2];
	b4_cuFloat4 local;   // the point, in the link's frame
	b4_cuFloat4 target;  // in the robot's frame
	float biasRate, massScale, impulseScale;  // of the push passes (pgsmanifold::Softness)
	float maxImpulse;                         // per axis and sub-step
	float* rows;     // per axis J (Tables::chainStride) and w (maxDofs), then the three 1 / (J w): pickRows'; for
	                 // robots deeper than kMaxChain, then each axis's outward path ((maxDepth + 1) spatial vectors)
	float* impulse;  // the three accumulated impulses
};

struct Tables
{
	const Type* types;
	const int* pool;
	const Instance* instances;
	int numInstances;
	///	per body: (instance, link), or (-1, -1) for other bodies
	const b4_cuInt2* bodyLinks;
	int numBodies;
	const Proxy* proxies;
	int numProxies;
	///	lanes of a Side's Jacobian rows and of its degrees of freedom (sideDofs): the longest chain of the robots,
	///	a multiple of 4, at most kMaxChain (a lane past it has no degree of freedom)
	int chainStride;
	///	floats of a Side's rows: kRows * (chainStride + maxDofs), J then w
	int rowStride;
	int maxDofs;
	int maxDepth;   // of the robots' bodies
	int maxFactor;  // the most floats of a type's factor (Type::factorSize)
	///	the robots with built-in dynamics
	robot::Tables robot;
	Pick pick;
	///	per instance this step's colour (dynamic colours, colourRobots), or null for
	///	the instances' fixed colours
	const int* colours;
	//	The external engines' robots' factors, a robot after another (numInstances x maxFactor: instance i's factor
	//	from factorsT[i * maxFactor]), as prepareRows transposes them (transposeFactors) from the engines' layout of
	//	a float of every copy after another (Instance::factor, stride); null: none (prepareRows reads Instance::factor).
	float* factorsT;
	//	Joint limit rows (Type::numLimits; limitRowsKernel, solveLimits): on or off, the floats of the types' limit
	//	ranges, each instance's maxLimits rows of limitRowFloats (the accumulated impulse, the effective mass 1 / w_d,
	//	two spare, then the response w = M^-1 e_d over the degrees of freedom), active within limitGap (rad or m)
	//	of an end, a violation pushed out at limitErp per sub-step (Baumgarte), as Newton's Steel's limit rows.
	int limitRowsOn;
	int maxLimits;
	int limitRowFloats;
	float limitGap;
	float limitErp;
	const float* fpool;
	float* limitRows;   // each instance's rows, the step's candidates first (row[2]: the limit's index in its type)
	int* limitCounts;   // each instance's candidate rows this step (limitRowsKernel: within 2 limitGap of an end)
	//	the friction of a contact between two links of one robot, as a factor of its bodies' (buildManifoldsKernel)
	float selfFriction;
	//	Per instance 1 if it shares a manifold with another robot or a moving body this step, else 0
	//	(buildManifoldsKernel), or null. With fusedPushes > 0 the others take the warm start and fusedPushes push
	//	passes in one launch (solveIsolated) and the colour passes but the relax skip them: they share nothing that
	//	moves but themselves, so where their passes fall among the others' changes nothing.
	int* coupled;
	int fusedPushes;
	//	Rows in factor coordinates (factorRowsOf: an external engine's robot, its factor transposed, sharing nothing
	//	that moves, no coupling constraints, not the pick), as Newton's Steel's rows: with M = L^T D L, a row J's
	//	Z = D^-1/2 L^-T J^T in its J's place, on the link's chain only (L^-T keeps a chain's support: ancestors), and
	//	no response w = M^-1 J^T (a robot's degrees of freedom wide); its J qd = Z . u with u = D^1/2 L qd, an
	//	impulse adds Z impulse to u (on the chain only), and J M^-1 J^T = Z . Z. The passes of such a robot
	//	(solveIsolatedKernel) take u from qd at their start and give qd += L^-1 D^-1/2 (the change of u) at their
	//	end. A limit row's Z is the L^T pass from its degree of freedom (on its ancestors), no forward pass.
	int factorRows;
	//	The external robots' degree of freedom axes (Instance::axis: 6 floats a degree of freedom, a float of every
	//	copy after another), a robot after another, 6 maxDofs floats each (transposeFactors, once a step), or null:
	//	read along a robot instead of a cache line for each float.
	float* axesT;
	//	Robots deeper than kMaxChain (maxDepth > kMaxChain): scratch for the responses' outward paths, which do not
	//	fit a thread's stack. rowScratch: prepareRows' per-warp buffers (rowScratchWarps of rowScratchFloats each),
	//	null otherwise. responseScratch: per robot (robot::Tables index) responseScratchFloats, (maxLoopRows + 1)
	//	paths of (maxDepth + 1) spatial vectors - couplingRows' (one) and loopRows' (one per row) - null otherwise.
	float* rowScratch;
	int rowScratchWarps;
	int rowScratchFloats;
	float* responseScratch;
	int responseScratchFloats;
};

///	Floats of one outward path of a response (responseToImpulse & co. with MaxDepth 0): maxDepth + 1 spatial vectors.
__host__ __device__ inline int responsePathFloats(int maxDepth) { return 6 * (maxDepth + 1); }

///	Rejects broadphase pairs of bodies in different worlds (both >= 0), and of
///	two links of one robot - all of them, or with selfCollision a link and its
///	ancestor: they become (skipBody, skipBody), a pair of a static body with
///	itself, which the narrowphase skips. bodyWorlds may be null, and
///	tables.bodyLinks without robots.
void filterPairs(int numPairs, b4_cuInt4* pairs, const int* gNumPairs, const int* bodyWorlds,
				 const b4_cuInt2* bodyFilters, const Tables& tables, bool selfCollision, int skipBody, cudaStream_t stream);

///	counts[i] = 1 + (number of robot links in manifold i << 32) if it has one,
///	else 0, to be scanned. The scan's last element is the device-side total of
///	the manifolds with robot links (low 32 bits) and their sides (high 32 bits),
///	which the following kernels read, so that the host needs no count (their
///	launches are sized by numContacts and the side capacity). With gNumContacts
///	(the contacts' count on the device) numContacts is a capacity, and the
///	constraints after the count are not contacts (count 0).
void classify(int numContacts, const int* gNumContacts, const pgsmanifold::ContactConstraint* constraints,
			  const Tables& tables, long long* counts, cudaStream_t stream);

///	From classify's counts and their inclusive scan: the Manifolds and Sides,
///	the articulated flag of the constraints (centerB.w = 1), which the rigid passes
///	skip, and per constraint a sort key - the owner of its manifold, or
///	numInstances (a sentinel, sorted last) for others - with the manifold's index
///	as value. A manifold whose sides do not fit into sideCapacity is left to the
///	rigid passes (and its sides marked unused), and overflow counts them.
void buildManifolds(int numContacts, pgsmanifold::ContactConstraint* constraints, const Tables& tables,
					const long long* counts, const long long* scanned, int sideCapacity, Manifold* manifolds,
					Side* sides, unsigned int* keys, unsigned int* values, int* overflow, cudaStream_t stream);

///	The canonical order of a robot's manifolds (opt-in, b4_GpuArticulationsCUDA::setCanonicalOrder): keys that
///	do not depend on where the solver's cells fall, from body and child-shape indices only. Per contact i (one
///	thread each, n of them, sentinels where ownerKeys[i] == numInstances): otherKeys[i] the other side's body
///	(24 bits) and child shape (8 bits), compositeKeys[i] = owner << kCanonicalShift | own link (8 bits) << 6 | own
///	child shape (6 bits), iota[i] = i. Sorted stably by otherKeys and then by compositeKeys, a robot's manifolds
///	come in the same order wherever the robot is. contacts: the batched contacts the constraints were built from.
enum
{
	kCanonicalShift = 14
};
void canonicalKeys(int n, const pgsmanifold::ContactConstraint* constraints, const b4_cuContact4Data* contacts,
				   const Manifold* manifolds, const Side* sides, const Tables& tables, const unsigned int* ownerKeys,
				   const unsigned int* manifoldOf, unsigned int* otherKeys, unsigned int* compositeKeys,
				   unsigned int* iota, cudaStream_t stream);
///	compositeOut[j] = compositeIn[order[j]], manifoldOut[j] = manifoldIn[order[j]].
void gatherCanonical(int n, const unsigned int* order, const unsigned int* compositeIn, const unsigned int* manifoldIn,
					 unsigned int* compositeOut, unsigned int* manifoldOut, cudaStream_t stream);
///	keys[j] >>= kCanonicalShift, in place: the owners of the sorted composite keys, for findRanges and buildRecords.
void ownersOfComposite(int n, unsigned int* keys, cudaStream_t stream);

///	rangeStart/rangeEnd[instance] of the sorted keys (zeroed before), numContacts
///	of them.
void findRanges(int numContacts, int numInstances, const unsigned int* sortedKeys, int* rangeStart, int* rangeEnd,
				cudaStream_t stream);

///	The Jacobian and response of every row of every Side (of the total, at most
///	sideCapacity), and the degree of freedom of each lane (tables.chainStride per side:
///	the link's chain, then -1).
///	transposed: Tables::factorsT is this step's already (transposeFactors), else prepareRows transposes them.
void prepareRows(int sideCapacity, const long long* total, const Side* sides,
				 const pgsmanifold::ContactConstraint* constraints, const b4_cuRigidBodyData* bodies,
				 const Tables& tables, float* rows, int* sideDofs, cudaStream_t stream, bool transposed = false);

///	Tables::factorsT from the external robots' factors, and Tables::axesT from their axes (none: nothing).
void transposeFactors(const Tables& tables, cudaStream_t stream);

///	The response w (out: numDofs floats, device) of an instance with built-in
///	dynamics to a unit impulse on a link along direction at point, or an angular
///	one about direction with twist (for tests).
void testResponse(const Tables& tables, int instance, int link, bool twist, float3 direction, float3 point, float* out,
				  cudaStream_t stream);

///	The SolveRecords of the manifolds in the sorted order (numContacts sorted
///	keys and values, the robots' manifolds first).
void buildRecords(int numContacts, const unsigned int* sortedKeys, const unsigned int* order,
				  const Manifold* manifolds, const Side* sides, const pgsmanifold::ContactConstraint* constraints,
				  const Tables& tables, SolveRecord* records, cudaStream_t stream);

///	The effective masses of the manifolds' rows (of the total), into their
///	constraints.
void assemble(int numContacts, const long long* total, const Manifold* manifolds, const Side* sides,
			  pgsmanifold::ContactConstraint* constraints, const pgsmanifold::BodyMass* masses, const Tables& tables,
			  const float* rows, cudaStream_t stream);

///	Zero mass for the proxies, so that the manifold model's integration skips
///	them.
void freezeProxies(const Tables& tables, pgsmanifold::BodyMass* masses, cudaStream_t stream);

///	One contact pass over the robots of a colour.
///	The rows of tables.pick, at the link's current pose.
void pickRows(const Tables& tables, cudaStream_t stream);
///	Floats of the pick's rows (and, for robots deeper than kMaxChain, its three outward paths).
inline int pickRowFloats(int chainStride, int maxDofs, int maxDepth)
{
	return 3 * (chainStride + maxDofs) + 3 + (maxDepth > kMaxChain ? 3 * responsePathFloats(maxDepth) : 0);
}
///	The rows of the robots' coupling constraints (robot::Model::couplings, b4_RobotDynamicsCUDA.h) into their
///	coupling arrays - w = M^-1 J^T and 1 / (J w) - from the responses of the robots' last RESPONSE; a contact pass
///	solves them with the robot's manifolds (or solveRowsOnly).
void couplingRows(const Tables& tables, cudaStream_t stream);
///	The external robots' joint limit rows for this step (Type::numLimits, Tables::limitRows: limitRowsKernel).
void limitRows(const Tables& tables, cudaStream_t stream);
///	The rows of the robots' loop closures (robot::Loop, b4_RobotDynamicsCUDA.h) at the links' poses now into their
///	loop arrays - J = J_A - J_B, w = M^-1 J^T and 1 / (J w) - from the responses of the robots' last RESPONSE (and
///	the poses and axes of its KINEMATICS and AXES); a contact pass solves them with the robot's manifolds (or
///	solveRowsOnly).
void loopRows(const Tables& tables, cudaStream_t stream);
///	The positions of robots with loop closures projected back onto their loops after a sub-step's integration
///	(post-stabilization, one Gauss-Newton step with loopRows' block, the velocities unchanged); the robots'
///	KINEMATICS, AXES and LINKS run again after it.
void loopPositions(const Tables& tables, cudaStream_t stream);

///	Dynamic colours of the robots for this step's contact passes, from their
///	manifolds (after buildRecords): two robots get different colours
///	when one's warp writes the other's qd (the manifolds it owns) or both write the
///	velocity of a dynamic body, so that robots that touch nothing another robot
///	touches all share colour 0. Jones-Plassmann: in rounds, an uncoloured robot that
///	holds the smallest key (a hash of its index) on all its resources takes the
///	smallest colour that none of them has. Robots that get a colour of numColours or
///	more (the passes launched), or none after its rounds, are listed in serial for
///	solveSerial (colour kSerialColour). claims and used: numInstances + numBodies
///	each; stats (kColourStats): the number of colours used (all robots' with the
///	serial ones), the length of serial, and the robots left after each round. Up to
///	kSingleBlockColourRobots robots one block does all rounds (a launch, at most 64
///	rounds); more, the whole GPU, a launch per phase of each of kColourRounds rounds,
///	each claim tagged with its round so that no round has to clear the last one's
///	(B4_COLOUR_BLOCKS=1 or =many forces either).
void colourRobots(const Tables& tables, const SolveRecord* records, const int* rangeStart, const int* rangeEnd,
				  const pgsmanifold::ContactConstraint* constraints, const pgsmanifold::BodyMass* masses,
				  int numColours, unsigned long long* claims, unsigned int* used, int* colours, int* serial,
				  int* stats, cudaStream_t stream);

///	One contact pass over the robots of the serial list (colourRobots), one after
///	the other by one warp, after the passes of the colours.
void solveSerial(pgsmanifold::Pass pass, const Tables& tables, const SolveRecord* records, const int* sideDofs,
				 const int* rangeStart, const int* rangeEnd, const float* rows,
				 pgsmanifold::ContactConstraint* constraints, const pgsmanifold::BodyMass* masses,
				 pgsmanifold::BodyState* states, const int* serial, const int* stats,
				 const pgsmanifold::Params& params, cudaStream_t stream);

void solvePass(pgsmanifold::Pass pass, int colour, const Tables& tables, const SolveRecord* records,
			   const int* sideDofs, const int* rangeStart, const int* rangeEnd, const float* rows,
			   pgsmanifold::ContactConstraint* constraints, const pgsmanifold::BodyMass* masses,
			   pgsmanifold::BodyState* states, const pgsmanifold::Params& params, cudaStream_t stream);

///	The warm start and the Tables::fusedPushes push passes of the robots that share no manifold with anything that
///	moves (Tables::coupled 0), all in one launch: a robot's rows come from memory once for all of them, then from
///	the caches. The same passes as solvePass's, in the same order for each robot. relax: the relax pass of those
///	in factor coordinates (Tables::factorRows), the others' being solvePass's.
void solveIsolated(const Tables& tables, const SolveRecord* records, const int* sideDofs, const int* rangeStart,
				   const int* rangeEnd, const float* rows, pgsmanifold::ContactConstraint* constraints,
				   const pgsmanifold::BodyMass* masses, pgsmanifold::BodyState* states,
				   const pgsmanifold::Params& params, bool relax, cudaStream_t stream);

///	Colouring by cells (the alternative to colours of robots): the robots'
///	manifolds go through the rigid contacts' scheduling, b4_SolverCUDA::sortAndBatch
///	- the solver grid's spatial cells, then a greedy colouring of each cell's
///	records into batches that share no key - and are solved one manifold per warp.
///	A record's keys are what its warp writes: the qd of each robot side (key: the
///	instance) and the velocity of a dynamic body (numInstances + body); static
///	bodies, and the second side of a robot's manifold with itself, have none (-1).
///	Its cell is that of the owner's link (the first robot side). For the first
///	*gCount (the robots' manifolds) of records: the scheduling records (out, with
///	the record's index in m_childIndexA) and the sort data (cell, index), sentinel
///	keys up to sortSize.
void cellRecords(int sortSize, const int* gCount, const SolveRecord* records,
				 const pgsmanifold::ContactConstraint* constraints, const pgsmanifold::BodyMass* masses,
				 const b4_cuRigidBodyData* bodies, int numInstances, float scale, b4_cuInt4 grid,
				 struct b4_cuContact4Data* out, b4_cuInt2* sortData, cudaStream_t stream);

///	One contact pass over the manifolds of the cells of one of the eight cell
///	colours (as the rigid passes walk them): a block per cell, its batches in order,
///	a warp per manifold of a batch, the robots' qd in their arrays. batched: the
///	cells' records after sortAndBatch, with their batch.
void solveCells(pgsmanifold::Pass pass, int colour, const Tables& tables, const struct b4_cuContact4Data* batched,
				const unsigned int* cellCounts, const unsigned int* cellOffsets, const int* batchSizes,
				b4_cuInt4 grid, const SolveRecord* records, const int* sideDofs, const float* rows,
				pgsmanifold::ContactConstraint* constraints, const pgsmanifold::BodyMass* masses,
				pgsmanifold::BodyState* states, const pgsmanifold::Params& params, cudaStream_t stream);

///	The rows of robots beside their manifolds alone - the pick's, the coupling constraints' - a warp per robot
///	that has any (with colouring by cells, after a pass's cells).
void solveRowsOnly(pgsmanifold::Pass pass, const Tables& tables, const pgsmanifold::Params& params,
				   cudaStream_t stream);

///	CUB's inclusive sum of long longs and stable radix sort of (key, value)
///	pairs; with temp null they return the bytes of temporary storage needed.
size_t inclusiveSum(void* temp, size_t tempBytes, const long long* in, long long* out, int n, cudaStream_t stream);
size_t sortPairs(void* temp, size_t tempBytes, const unsigned int* keysIn, unsigned int* keysOut,
				 const unsigned int* valuesIn, unsigned int* valuesOut, int n, int endBit, cudaStream_t stream);

///	The solver state of the proxies from the robots: the motion since the start
///	of the step from the link poses, and with velocities their velocities from qd.
void updateProxies(const Tables& tables, const b4_cuRigidBodyData* bodies, pgsmanifold::BodyState* states,
				   bool velocities, cudaStream_t stream);

///	The poses of the proxies from the robots' link poses, velocities zero.
void syncProxies(const Tables& tables, b4_cuRigidBodyData* bodies, cudaStream_t stream);

///	The poses and velocities of the proxies from the robots' link poses and qd (for step solvers such as Primal Newton).
void syncProxiesWithVelocities(const Tables& tables, b4_cuRigidBodyData* bodies, cudaStream_t stream);

}  // namespace articulation
}  // namespace b4_cuda

#endif  //B4_ARTICULATION_KERNELS_CUDA_H
