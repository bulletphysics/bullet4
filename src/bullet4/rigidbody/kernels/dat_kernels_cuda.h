// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
Planar Divide and Truncate (DAT) for convex hull pairs of rigid bodies (Chen, Hsu, Ayman, Macklin, "Divide and
Truncate", SIGGRAPH 2026, Sec. 3.3 and 3.6; a World runs it for its shapes with DAT on: set_shape_dat, set_dat): the
kernels of the Warp prototype it started as, ported one for one, with its arithmetic (Warp's quaternion and vector formulas). b4_DatCUDA (RigidBody/b4_DatCUDA.h) runs them around a step; the CPU engine
builds the same source.

A body's pose and velocities are its b4_cuRigidBodyData; a contact manifold is an b4_cuContact4Data of the
step's narrowphase (its normal on B, bodies and children, its point count in m_worldNormalOnB.w). The hulls are the
world's own, read where its narrowphase keeps them on the device (Hulls): a body's collidable, a convex hull (a box
is one) or a compound of them; a contact's child is the index of a compound's child in the world's child shapes,
whose transform moves the child hull's vertices into the body's frame.
*/
#ifndef B4_DAT_KERNELS_CUDA_H
#define B4_DAT_KERNELS_CUDA_H

#include "bullet4/shared/collidable.h"
#include "bullet4/shared/contact4_data.h"
#include "bullet4/shared/convex_polyhedron_data.h"
#include "bullet4/shared/cuda_math.h"
#include "bullet4/shared/rigid_body_data.h"

#include <cuda_runtime.h>

namespace b4_cuda
{
namespace dat
{
//	The world's shapes on its device (its narrowphase's arrays, read where they are): collidables, compounds' child
//	shapes (each a collidable and its transform in the compound), convex polyhedra and their vertices. flags: each
//	collidable's B4_COLLIDABLE_* bits - a pair is checked when both bodies' have B4_COLLIDABLE_DAT; nullptr: every
//	pair. Pairs with a side that is not a convex hull (a sphere, a capsule, a mesh's triangle) are not checked.
struct Hulls
{
	const b4_cuCollidable* collidables;
	const b4_cuGpuChildShape* childShapes;
	const b4_cuConvexPolyhedronData* polyhedra;
	const b4_cuFloat4* vertices;
	const int* flags;
	//	the convex polyhedra's faces (their planes in the hull's frame): with them, a pair's plane is the separating
	//	axis the step crosses least (b4_DatCUDA::Settings::planeAxis; nullptr: the manifold's normal)
	const b4_cuGpuFace* faces;
};

//	Per body, kept from before the step and worked on after it.
struct BodyBuffers
{
	b4_cuFloat4 *pos0, *quat0;   //	the step's start
	float* bodyT;                 //	the paper's truncation: the smallest over the body's pairs
	b4_cuFloat4 *candPos, *candQuat, *candVel;
	unsigned long long* bodyKey;  //	the most-crossed plane: excess (high word), plane side (low word)
	int* projected;
	float* lastMotion;            //	the solver's motion in the last step (auto reach)
	int* fallback;                //	fell back to "scale" this step
	b4_cuFloat4 *fbPos, *fbQuat;
	const float* radius;          //	the farthest vertex from the centre of mass
	const float* isoBody;         //	per body's isotropic bound (perBody), else isotropic for all
	const int* bodyWorld;         //	its collision world (table): the fallback per table
	int* worldFailed;             //	per collision world: a body of it still fell back in the last round
	//	mode "project" with rotation (b4_DatCUDA::Settings::rotation; nullptr: off): the angular velocity as projected,
	//	and the bodies' inertias (m_initInvInertia, the inverse in the body's frame), with which a push back across a
	//	plane turns the body as well as moving it
	b4_cuFloat4* candAngVel;
	const b4_cuInertiaData* inertias;
	//	projector "ls" (b4_DatCUDA::Settings::projector; nullptr: off, the most-crossed plane a pass): per body
	//	kLsSums int64s, the least-squares sums of its crossed planes (lsAccumulate), zero between passes (lsProject
	//	clears what it applies)
	long long* lsSums;
};
//	The int64s a body's least-squares sums take (lsSums): the position system (a 4 x 4 upper triangle, 4 right-hand
//	sides), the velocity system (as many), the largest excess and velocity into a plane, padding.
constexpr int kLsSums = 32;
constexpr int kLsMaxExcessOffset = 28;

//	Per manifold: its pair (bodies, both hulls' runs; body -1: none), normal, start overlap, A's share of an excess.
struct PairBuffers
{
	int* body;  //	8 per pair: a, b, A's first and end vertex, B's, then A's and B's child shape (-1: the body's own)
	b4_cuFloat4* n;
	float *overlap, *share;
};

//	Per plane side (2 per pair: A, then B).
struct PlaneBuffers
{
	int* body;
	b4_cuFloat4* n;
	float* limit;
	int *start, *end, *child;  //	its hull's vertex run, and the child shape whose transform moves it (-1: none)
	float* excess;
	int* worst;                //	the vertex the most across (rotation's; nullptr: not kept)
};

//	gate (the launches below that take one): a device int; 0 (or less) makes the kernel return at once - a round of
//	planes or a pass that the device, not the host, decides to skip, so the launches stay the same every step (a CUDA
//	graph can hold them) and no count is read back.
void keepStart(int numBodies, const b4_cuRigidBodyData* bodies, const BodyBuffers& b, cudaStream_t stream);
//	Each body's radius: its hulls' farthest vertex from its centre of mass (0: no hull).
void bodyRadii(int numBodies, const b4_cuRigidBodyData* bodies, const Hulls& h, float* radius, cudaStream_t stream);
//	auto reach: the farthest a body's point moves in the coming step into *out (a float, zeroed first).
void maxMotion(int numBodies, const b4_cuRigidBodyData* bodies, const BodyBuffers& b, float dt, float gravity,
			   float* out, cudaStream_t stream);
//	auto reach on the device: *reach = max(base, min(maxReach, scale x *motion)) (maxMotion's), *reachMax the largest.
void reach(const float* motion, float base, float maxReach, float scale, float* reach, float* reachMax,
		   cudaStream_t stream);
//	isoBody[b] = scale x *reach where mask[b] != 0 (mask nullptr: every body), else 0.
//	Each body's own reach (reachBodies, numBodies): max(base, min(maxReach, scale x the farthest its points move in the
//	coming step)), a static body's base; the largest into reachMax. baseBodies (numBodies; nullptr: none): a body's
//	own base in place of `base` - NaN for `base`, negative for no reach at all (kept: no speculative contacts).
void bodyReach(int numBodies, const b4_cuRigidBodyData* bodies, const BodyBuffers& b, float dt, float gravity,
			   float base, float maxReach, float scale, float* reachBodies, float* reachMax, cudaStream_t stream,
			   const float* baseBodies = nullptr);
//	(perBody: reach is one per body, else one for all)
void isotropicFromReach(int numBodies, const float* reach, int perBody, float scale, const int* mask, float* isoBody,
						cudaStream_t stream);
void truncatePairs(int slots, const int* gCount, const b4_cuContact4Data* contacts, const b4_cuRigidBodyData* bodies,
				   const BodyBuffers& b, const Hulls& h, float skin, float gamma, int samples, const PairBuffers& pairs,
				   cudaStream_t stream,
					const int* gate = nullptr);
void startCandidates(int numBodies, const b4_cuRigidBodyData* bodies, const BodyBuffers& b, cudaStream_t stream,
					const int* gate = nullptr);
//	count (placePlanes: the pairs; planeExcess: pairCount, 2 plane sides a pair): a count on the device of the slots in
//	use (nullptr: all of them), for room that is mostly empty (the SDF DAT's point pairs): a grid-stride loop over the
//	count, from a grid of at most kStrideBlocks blocks.
void placePlanes(int slots, const PairBuffers& pairs, const b4_cuRigidBodyData* bodies, const BodyBuffers& b,
				 const Hulls& h, float skin, const PlaneBuffers& planes, cudaStream_t stream,
					const int* gate = nullptr, const int* count = nullptr);
void planeExcess(int numPlanes, const PlaneBuffers& planes, const Hulls& h, const BodyBuffers& b, cudaStream_t stream,
					const int* gate = nullptr, const int* pairCount = nullptr);
//	The blocks (of 128 threads) a launch over n items takes when only per x *count of them are live (count on the
//	device; nullptr: all n): the CUDA engine's grid-stride launches, at most kStrideBlocks; the CPU engine's, the count's
//	(its device memory is the host's, its launches done when issued).
constexpr int kStrideBlocks = 1024;
int strideBlocks(int n, const int* count, int per);
//	A body across a plane is pushed back to it at its vertex the most across: along the plane's normal, its rotation kept
//	and its linear velocity into the plane taken off - or, with rotation (b.inertias), partly by taking back some of
//	the step's own turn (about the axis it turned about, never forward), shared by the body's inverse mass and inverse
//	inertia about that axis, the rest along the normal; the vertex's velocity into the plane goes the same way.
void projectBodies(int numBodies, const PlaneBuffers& planes, const b4_cuRigidBodyData* bodies, const Hulls& h,
				   const BodyBuffers& b, cudaStream_t stream, const int* gate = nullptr);
//	Projector "ls" (b.lsSums), a pass in two launches - in place of planeExcess and projectBodies - that moves a body out
//	of all the planes it crosses at once, not the most-crossed one alone (planes crossed all around a body, whose
//	sideways parts cancel: one at a time they push it from side to side). lsAccumulate: per plane side, its excess
//	(planeExcess's, without the body's key) and, where it crosses, its row added to its body's sums, weighted by its
//	excess: the plane's normal, and with rotation (b.inertias) its worst vertex's lever about the axis the body turned
//	about in the step; and, where that vertex's velocity goes into the plane, the same row for the velocity. lsProject:
//	per body with sums, the regularized least squares in its mass metric (one plane alone: projectBodies' push), the
//	turn back clamped as projectBodies' (never forward, at most the turn the step has), the move capped at kLsCap x its
//	deepest excess; the velocity likewise; the sums cleared. The sums are int64s: the same bits in any order, and on the
//	CPU engine.
void lsAccumulate(int numPlanes, const PlaneBuffers& planes, const b4_cuRigidBodyData* bodies, const Hulls& h,
				  const BodyBuffers& b, cudaStream_t stream, const int* gate = nullptr, const int* pairCount = nullptr);
void lsProject(int numBodies, const b4_cuRigidBodyData* bodies, const BodyBuffers& b, cudaStream_t stream,
			   const int* gate = nullptr);
void markFallback(int numBodies, const b4_cuRigidBodyData* bodies, const BodyBuffers& b, float isotropicAll,
				  int perBody, int* failures, int round, int last, cudaStream_t stream,
					const int* gate = nullptr);
//	stats: bodies projected, scaled back, held by the isotropic bound, stopped, scaled back because the rounds ran
//	out; minT: the smallest scale.
void applyTruncation(int numBodies, b4_cuRigidBodyData* bodies, const BodyBuffers& b, float isotropicAll, int perBody,
					 float dt, int everyone, const int* failures, int last, int fromDisplacement, int* stats, float* minT,
					 int motionHistory, int perTable, cudaStream_t stream,
					const int* gate = nullptr);
//	Per manifold, its hulls' overlap along its normal at the bodies' current poses (-1e30 for a slot past the count).
void hullOverlaps(int slots, const int* gCount, const b4_cuContact4Data* contacts, const b4_cuRigidBodyData* bodies,
				  const Hulls& h, float* overlap, cudaStream_t stream);
//	The narrowphase's kept compound child pairs (b4_GpuNarrowPhaseCUDA::getCompoundPairsGpu: pairs, 4 ints each;
//	normals from B to A; kept flags; at most capacity, *count of them) whose hulls end the step - at the bodies'
//	current poses - overlapping along their normal by more than tol, and that are not flagged in `added` (a bit per
//	pair) yet: each appended to out as a one-point manifold, as the narrowphase writes them, and flagged; *found set
//	to 1 if any was. *outCount counts them all; those past outCapacity are neither written nor flagged, but counted in
//	*dropped.
void keptPairs(int capacity, const int* count, const int* pairs, const b4_cuFloat4* normals, const int* kept,
			   const b4_cuRigidBodyData* bodies, const Hulls& h, float tol, unsigned* added, b4_cuContact4Data* out,
			   int* outCount, int outCapacity, int* found, int* dropped, cudaStream_t stream);
//	The most kept pairs sortKept orders (keptPairs' outCapacity at most).
constexpr int kKeptSortRoom = 4096;
//	keptPairs' manifolds (the first min(*outCount, capacity) of out) put in the order of their pairs (m_batchIdx):
//	keptPairs appends them in whatever order its threads reach the atomic, and DAT's plane indices - its ties -
//	follow that order. Skipped where *found is 0 (nothing appended). scratch: room for capacity manifolds.
void sortKept(int capacity, const int* outCount, const int* found, b4_cuContact4Data* out,
			  b4_cuContact4Data* scratch, cudaStream_t stream);
}  // namespace dat
}  // namespace b4_cuda

#endif  //B4_DAT_KERNELS_CUDA_H
