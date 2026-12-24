// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
The SDF DAT's kernels: its Warp prototype's kernels, ported one for one, with the same arithmetic as the convex DAT's
(b4_DatMathCUDA.cuh). b4_DatSdfCUDA (RigidBody/b4_DatSdfCUDA.h) runs them after a step, with the convex DAT's own
(b4_DatKernelsCUDA.h) for what the two share: the step's start, the planes at its end, the pushes and the scale-back;
and the step of an SDF world (RigidBody/b4_SdfStepCUDA.h) the mixed worlds' pair split and contact merge. The CPU
engine builds the same source.

A plate is a signed distance grid (its body frame) and points sampled on its surface; a table, a box and points
along its edges. Each candidate pair of bodies (a plate and its table, two plates of a table) whose samples come
near the other's surface gives point pairs - the sample and the closest point on the other's surface - which are the
convex DAT's hull pairs with one vertex a side: PairBuffers over a vertex array of two points per pair.

No count is read back: the counts stay on the device, every launch is sized by room (the candidate pairs, the point
pairs' room) and covers what the counts say is live, and what the device decides to skip is gated (a device int:
the kernel returns at once where it is 0) - the same launches every step, which a CUDA graph can hold. On the CPU
engine, whose device memory is the host's and whose launches are done when issued, the wrappers read a gate and a
count directly and launch only what is live.
*/
#ifndef B4_DAT_SDF_KERNELS_CUDA_H
#define B4_DAT_SDF_KERNELS_CUDA_H

#include "dat_kernels_cuda.h"

#include <type_traits>

namespace b4_cuda
{
namespace dat
{
namespace sdf
{
//	The shapes: the plate's grid (nx * ny * nz values, x slowest, z fastest; its first value at origin), the plate's
//	surface samples, the tables' box (half extents) and its edge samples, the candidate pairs (2 ints each: a plate,
//	then a plate or a table). Bodies before firstPlate are tables (table k: collision world k); plate p's table is
//	(p - firstPlate) / perWorld.
struct Shapes
{
	const float* grid;
	int nx, ny, nz;
	float originX, originY, originZ, voxel;
	float halfX, halfY, halfZ;
	const b4_cuFloat4* points;
	int numPoints;
	const b4_cuFloat4* tablePoints;
	int numTablePoints;
	const int* cand;
	int numCand;
	int firstPlate, perWorld;
	float plateRadius;
};

//	Per body (and per collision world), beside dat::BodyBuffers.
struct Bodies
{
	float* bound;                  //	the farthest its points may end from where they started (BodyBuffers::isoBody)
	float* jump;                   //	how far it was moved between the last step's end and this one's start
	float* motion;                 //	its motion in the solver's step
	float *partner, *partnerPrev;  //	its partners' most motion (partner hops)
	b4_cuFloat4 *endPos, *endQuat;  //	where it ended the last step
	int* level;
	b4_cuFloat4* fbVel;           //	a levelled body's pushed velocity
	b4_cuFloat4* active;          //	2 per body: the planes it was last pushed out of
	int* nActive;
	long long* lsSums;             //	9 per body: n n^T and excess x n, x 2^30 (zero between pushes: lsApply clears)
	int* lsEmax;
	float* worldMotion;            //	per collision world: its bodies' most motion
	int *unresolved, *worldFailed; //	per collision world
	int* hold;                     //	a pair of its had point pairs past the room: held where it started
};

//	Per candidate pair.
struct Candidates
{
	int *flags, *scan, *nearPairs;  //	checked this step, the flags' inclusive scan, the checked ones' indices
	float *budget, *pairMin, *spent;
	long long* up;                 //	how much the second body lies above the first: the pairs' normals' z, x 1e6
};

//	The checked pairs' sides (2 per checked pair: the first body's samples against the second, then the second's
//	against the first): per group of `group` samples of a side, a bit per sample within reach (masks: groups() of them
//	a side) and the group's first point pair in its side (offset), for the first `room` checked pairs; per side (2 per
//	candidate pair) its count and their inclusive scan - the point pairs' order. A checked pair past the room has no
//	point pairs: its bodies are held where they started (holdPastRoom).
struct Sides
{
	unsigned int *masks, *offset;
	int *count, *scan;
	int room;
};

//	The device ints the step's launches read (zeroed before each step): the checked pairs, the bodies held by the
//	bound's cap, the most motion [um]; the point pairs found, those with room; whether there is anything to resolve,
//	the levels to run, the unresolved worlds to copy, the top level, and each level's gate (1..kMaxLevelGates).
constexpr int kMaxLevelGates = 64;
struct Step
{
	int checked, held, motionUm;
	int found, pairs;
	int resolve, levels, copy, top;
	int level[kMaxLevelGates + 1];
};

//	The groups of a side: ceil(numPoints / group).
inline int groups(const Shapes& s, int group) { return (s.numPoints + group - 1) / group; }

//	scratch: temp for the scans (scanBytes() of it). The scans are inclusive sums of ints (CUB).
size_t scanBytes(int n);
void inclusiveScan(void* scratch, size_t scratchBytes, const int* in, int* out, int n, cudaStream_t stream);

//	Whether a gated launch runs: on the CUDA engine always (the kernel reads the gate); on the CPU engine only where
//	the gate is open, read on the host.
bool live(const int* gate);
//	body(s) - launches on stream s - only where *gate > 0. In a CUDA graph being captured on `stream`, a conditional
//	(IF) node, its body captured on `inner` (a stream of its own for each depth of nesting): the graph skips the whole
//	body where the gate is closed. Otherwise the body runs on `stream` (its kernels read their gates; on the CPU engine
//	it runs only where the gate is open).
struct StreamCallback
{
	void (*fn)(void* ctx, cudaStream_t) = nullptr;
	void* ctx = nullptr;
	void operator()(cudaStream_t s) const { fn(ctx, s); }
};
void runIf(cudaStream_t stream, const int* gate, cudaStream_t inner, StreamCallback body);
template <typename Fn>
inline void runIf(cudaStream_t stream, const int* gate, cudaStream_t inner, Fn&& body)
{
	using RawFn = typename std::remove_reference<Fn>::type;
	struct Thunk
	{
		static void call(void* ctx, cudaStream_t s) { (*static_cast<RawFn*>(ctx))(s); }
	};
	runIf(stream, gate, inner, StreamCallback{&Thunk::call, const_cast<void*>(static_cast<const void*>(&body))});
}

//	cull "motion": each body's motion and bound, the candidate pairs' budgets, the checked ones compacted (step->checked)
void bodyMotion(int numBodies, const b4_cuRigidBodyData* bodies, const BodyBuffers& bb, const Bodies& sb,
				int firstPlate, int perWorld, Step* step, cudaStream_t stream);
void partnerMotion(const Shapes& s, const Candidates& cand, const Bodies& sb, cudaStream_t stream);
void bodyBounds(int numBodies, const b4_cuRigidBodyData* bodies, const BodyBuffers& bb, const Bodies& sb, float slack,
				float floor, float cap, float tableMotion, float partnerScale, int firstPlate, int perWorld, Step* step,
				cudaStream_t stream);
void pairBudget(const Shapes& s, const BodyBuffers& bb, const Bodies& sb, const Candidates& cand, float clearance,
				float maxReach, cudaStream_t stream);
void compactCount(int n, const int* flags, const int* scan, int* out, int* count, cudaStream_t stream);
//	The checked pairs' sides: their samples within reach of the other's surface (Sides: masks, counts), and each
//	pair's least clearance (cand.pairMin). sides.count must be zero.
void sideEval(int group, const Shapes& s, const BodyBuffers& bb, const Bodies& sb, const Candidates& cand,
			  float clearance, float maxReach, const Step* step, const Sides& sides, cudaStream_t stream);
//	The checked pairs past the sides' room: their bodies held (sb.hold), counted in *dropped.
void holdPastRoom(const Shapes& s, const Candidates& cand, const Bodies& sb, const Sides& sides, const Step* step,
				  int* dropped, cudaStream_t stream);
//	After the sides' scan: the point pairs found, and those that have room (step->found, step->pairs); *dropped
//	counts those that have none.
void pairTotal(int numSides, const Sides& sides, int room, Step* step, int* dropped, cudaStream_t stream);
//	The point pairs, in their order (by the sides' scan, and in a side by sample): those past the room are not written,
//	and the bodies of their pair are held (sb.hold).
void writeSides(int group, const Shapes& s, const b4_cuRigidBodyData* bodies, const BodyBuffers& bb, const Bodies& sb,
				const Candidates& cand, const Sides& sides, const Step* step, int room, float skin, float gamma,
				int samples, float clearance, float shareLo, const PairBuffers& pairs, b4_cuFloat4* pts,
				cudaStream_t stream);
//	step->resolve: anything to do - point pairs, or bodies the bound's cap holds.
void resolveGate(Step* step, cudaStream_t stream);
void startPoses(int numBodies, const b4_cuRigidBodyData* bodies, const Bodies& sb, cudaStream_t stream);

//	resolving (gate: step->resolve, a level's step->level[k]; pairs: &step->pairs, of `room`)
void applyHold(int numBodies, const b4_cuRigidBodyData* bodies, const Bodies& sb, const int* gate,
			   cudaStream_t stream);
void holdFast(int numBodies, const b4_cuRigidBodyData* bodies, const BodyBuffers& bb, const Bodies& sb,
			  const int* gate, cudaStream_t stream);
void projectActive(int numBodies, const PlaneBuffers& planes, const BodyBuffers& bb, const Bodies& sb,
				   const int* gate, cudaStream_t stream);
void clearKeys(int numBodies, const BodyBuffers& bb, const int* gate, cudaStream_t stream);
void planeCheck(int room, const PlaneBuffers& planes, const b4_cuFloat4* pts, const BodyBuffers& bb, float tol,
				const int* gate, const int* pairs, cudaStream_t stream);
void lsAccumulate(int room, const PlaneBuffers& planes, const b4_cuFloat4* pts, const BodyBuffers& bb,
				  const Bodies& sb, int weighted, const int* gate, const int* pairs, cudaStream_t stream);
//	(clears the sums it applied: the next lsAccumulate starts from zero)
void lsApply(int numBodies, const BodyBuffers& bb, const Bodies& sb, const int* gate, cudaStream_t stream);
void markFailed(int numBodies, const b4_cuRigidBodyData* bodies, const BodyBuffers& bb, const Bodies& sb,
				int* failures, int firstPlate, int perWorld, const int* gate, cudaStream_t stream);
//	After markFailed: step->levels (bodies failed, and there are point pairs) and step->copy (failed, none).
void levelGates(const int* failures, Step* step, cudaStream_t stream);
//	dst[i] = src[i] for i < n, where *gate.
void copyIf(int n, int* dst, const int* src, const int* gate, cudaStream_t stream);
void levelInit(int numBodies, const b4_cuRigidBodyData* bodies, const BodyBuffers& bb, const Bodies& sb,
			   const int* gate, cudaStream_t stream);
void levelRelax(const Shapes& s, const Candidates& cand, const b4_cuRigidBodyData* bodies, const BodyBuffers& bb,
				const Bodies& sb, const Step* step, const int* gate, cudaStream_t stream);
void levelMax(int numBodies, const b4_cuRigidBodyData* bodies, const Bodies& sb, int cap, Step* step,
			  const int* gate, cudaStream_t stream);
//	After levelMax: step->level[k] for k = 1..cap (<= kMaxLevelGates): the levels gate, and k <= step->top.
void levelKGates(int cap, Step* step, cudaStream_t stream);
void placePlanesLevel(int room, const PairBuffers& pairs, const b4_cuRigidBodyData* bodies, const BodyBuffers& bb,
					  const Bodies& sb, const b4_cuFloat4* pts, float skin, int k, const PlaneBuffers& planes,
					  const int* gate, const int* pairCount, cudaStream_t stream);
//	(activeSet: every body's active planes cleared too)
void levelStart(int numBodies, const b4_cuRigidBodyData* bodies, const BodyBuffers& bb, const Bodies& sb, int k,
				int activeSet, const int* gate, cudaStream_t stream);
void levelFix(int numBodies, const b4_cuRigidBodyData* bodies, const BodyBuffers& bb, const Bodies& sb, int k,
			  int* reasons, int firstPlate, int perWorld, const int* gate, cudaStream_t stream);
//	stats: as dat::applyTruncation's; minT: the smallest scale.
void applyLevels(int numBodies, b4_cuRigidBodyData* bodies, const BodyBuffers& bb, const Bodies& sb, int* stats,
				 float* minT, int firstPlate, int perWorld, const int* gate, cudaStream_t stream);

//	Per candidate pair within 6 mm at the bodies' current poses: the least signed distance of either's samples
//	(measure, numMeasure of them) from the other's surface, atomically into out (filled with 1e30 first).
void clearances(const Shapes& s, const b4_cuFloat4* measure, int numMeasure, const b4_cuRigidBodyData* bodies,
				float* out, cudaStream_t stream);

//	The collider's margin for the coming step from the step's most motion (Step::motionUm, x 1e-6 m): min(hi, max(lo,
//	scale x the motion)), computed in double and rounded to float.
void autoMargin(const Step* step, double lo, double hi, double scale, float* margin, cudaStream_t stream);

//	A mixed world's AABBs: each body's (8 floats: min xyz, index; max xyz, flag) grown to cover its other one (other's
//	min and max), for the bodies with mask[b] != 0 (mask nullptr: all).
void unionAabbs(int numBodies, float* aabbs, const float* other, const int* mask, cudaStream_t stream);
//	A mixed world's pairs (capacity of them, *count used; 4 ints each, the bodies first) split by owner on the
//	device, in their order (a prefix sum: the same lists every run): convex-owned (both bodies' kinds - 0 table,
//	1 convex, 2 SDF - without an SDF one; a convex-SDF pair if !sdfMixed) and SDF-owned, with their counts. flags,
//	scan: capacity ints; scratch: scanBytes(capacity). *sdfDropped: the SDF-owned pairs past sdfLimit (the SDF
//	collider's room, which skips them; -1: no limit).
void splitPairs(int capacity, const int* count, const int* pairs, const int* kinds, int sdfMixed, int* flags,
				int* scan, void* scratch, size_t scratchBytes, int* convexOut, int* convexCount, int* sdfOut,
				int* sdfCount, int sdfLimit, int* sdfDropped, cudaStream_t stream);
//	Two contact buffers (capA and capB of room, their counts on the device) one after the other into out, and
//	*outCount their total.
void mergeContacts(int capA, const int* countA, const b4_cuContact4Data* a, int capB, const int* countB,
				   const b4_cuContact4Data* b, b4_cuContact4Data* out, int* outCount, cudaStream_t stream);
}  // namespace sdf
}  // namespace dat
}  // namespace b4_cuda

#endif  //B4_DAT_SDF_KERNELS_CUDA_H
