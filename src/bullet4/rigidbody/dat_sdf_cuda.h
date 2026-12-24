// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
Planar Divide and Truncate (DAT) of an SDF world's steps (plates collided as signed distance grids,
b4_SdfCollisionCUDA): the convex DAT's planes per surface sample point instead of per convex hull pair, over its
kernels (kernels/b4_DatSdfKernelsCUDA.h) and the convex DAT's (kernels/b4_DatKernelsCUDA.h) on the world's stream.
Before a step keepStart; after it afterStep truncates the step against the point pairs of the bodies' surface samples
and the other bodies' surfaces. b4_SdfStepCUDA runs it inside the step of an SDF (or mixed) world; its shapes come
from b4_DatSdfShapesCUDA. The CPU engine builds the same source.

A plate is its signed distance grid and points sampled on its surface; a table, a box and points along its edges.
Every pair of bodies that can meet in a step - a table and its plates, two plates of a table (the collision worlds) -
gets, for every sample point of one that starts close enough to the other's surface, a point pair: the point, and the
closest point on the other's surface (along the grid's gradient). Each point pair is one of the convex DAT's hull
pairs with a single vertex a side, so the planes are the convex DAT's: placed at the step's end, a body across one
pushed back along its normal (its rotation and sliding kept, its velocity into it removed). The lists are compacted by
prefix sums and every sum is an integer: the same on every run. The checked pairs' samples are kept as bit masks, with
room for as many checked pairs as earlier steps had (at least 1024, or 64 a table), not every candidate pair: 256
plates on a table are 32,896 candidate pairs, of which a step at rest checks a few hundred.

- Bounds, not a reach. DAT runs after the solver's step, so it knows how far each body moved. A body's bound is its
  motion this step (its points' farthest: translation plus angle x radius) times 1 + slack, plus floor, plus the
  fastest motion among the plates it touches, a few hops through its stack (never through a table, which would couple
  every plate on it). Projection may move it no farther (the isotropic bound, per body). A body the solver moved
  farther than the grid's reach allows (cap) is held there first, its velocity kept, and fixed like a table.
- Budgets. A pair's samples are checked only if they start within the two bounds (plus clearance) of the other's
  surface, and a pair is not looked at at all while its budget - the least clearance of its samples when last
  checked, less every bound since - stays above the clearance. Plates at rest a millimetre apart cost nothing; a fast
  plate checks only its own pairs.
- Squeezed stacks. The first round pushes every body out of its planes (projector 1, least squares: the move out of
  all its violated planes at once, weighted by depth). If a body is still across a plane, the bodies are resolved in
  levels instead (shock propagation): each body's level is its longest chain of bodies under it - a table 0, the
  pairs' normals telling which body rests on which - and each level is pushed out of the levels below, fixed where
  they ended, then fixed itself. A body that still fails scales its own table back. (levels off: the convex DAT's
  rounds instead.)

No count is read back, and every step makes the same launches (a CUDA graph replays them; setUseCudaGraph): the
counts stay on the device, launches cover what they say is live, and what is not needed is skipped on the device
(gates). The point pairs have room that follows the counts of earlier steps (read back without waiting,
b4_AsyncCountsCUDA): grown to 1.5 x the most found, at least reservePointPairs'. A step that finds more than there is
room for writes those that fit, and holds the bodies of the pairs whose point pairs had none where they started (their
velocity kept): no crossing, a step of their motion lost (Stats::dropped); likewise a checked pair past the room for
checked pairs (Stats::droppedChecks). On the CPU engine the rooms grow within the step: nothing is dropped.

The buffers live on the current CUDA device when it is made; every call runs there, on the stream passed.
*/
#ifndef B4_DAT_SDF_CUDA_H
#define B4_DAT_SDF_CUDA_H

#include "bullet4/shared/rigid_body_data.h"

#include <cuda_runtime.h>

class b4_DatSdfCUDA
{
public:
	//	The shapes (host arrays, copied): the plate's grid (nx * ny * nz values, x slowest; its first value at
	//	origin, voxel apart), its surface samples (xyz, body frame), the tables' box (half extents) and the samples
	//	along its edges, the clearance readout's samples, the candidate pairs (2 ints each: a plate, then a plate or a
	//	table). Bodies before firstPlate are tables, one per collision world; then perWorld plates per world.
	struct Shapes
	{
		const float* grid = nullptr;
		int nx = 0, ny = 0, nz = 0;
		float origin[3] = {0.f, 0.f, 0.f};
		float voxel = 0.f;
		float half[3] = {0.f, 0.f, 0.f};
		const float* points = nullptr;
		int numPoints = 0;
		const float* tablePoints = nullptr;
		int numTablePoints = 0;
		const float* measure = nullptr;
		int numMeasure = 0;
		const int* cand = nullptr;
		int numCand = 0;
		int firstPlate = 0, perWorld = 1, worlds = 0;
		float plateRadius = 0.f;  //	the farthest sample from a plate's centre of mass
	};
	struct Settings
	{
		float gamma = 0.85f, skin = 0.0005f;
		int samples = 16;
		float slack = 0.5f, floor = 5.0e-5f, clearance = 2.0e-5f, shareLo = 0.f;
		float tableMotion = 0.f, partnerScale = 1.f;
		int partnerHops = 3, group = 32;
		float maxReach = 0.04f;  //	the extended grid's reach
		float cap = 0.018f;      //	a body's bound at most (0.45 x maxReach)
		float tol = 1.5e-5f;     //	the final checks: a body across a plane by more (max(1e-6, 0.75 x clearance))
		bool levels = true;
		int maxLevels = 6, levelPasses = 12;
		bool activeSet = true;
		int projector = 1;       //	0: the most-crossed plane, 1: least squares ("ls"), 2: the two alternating ("mix")
		bool lsWeighted = true;
		//	the convex DAT's rounds (levels off)
		bool project = true;
		int passes = 4, rounds = 3;
		bool displacement = false, motionHistory = true;
		bool perTable = true;  //	rounds run out: scale back only the tables still falling back
	};
	struct Stats
	{
		//	body steps projected (or levelled), scaled back, held by the bound, stopped, scaled back because a level
		//	(or the rounds) failed; the smallest scale; point pairs that had no room, and checked pairs that had none
		//	(their bodies held)
		int projected = 0, scaled = 0, isotropic = 0, stopped = 0, allBack = 0;
		float minT = 1.f;
		long long dropped = 0, droppedChecks = 0;
	};
	//	The last afterStep's: candidate pairs checked, point pairs found (and the room for them), bodies held by the
	//	cap, the fastest body's motion [m].
	struct Readout
	{
		int checkedPairs = 0, pointPairs = 0, room = 0, held = 0;
		double lastMotionMax = 0.0;
	};

	//	radius: per body, its samples' farthest from its centre of mass (a table's: 0).
	b4_DatSdfCUDA(int numBodies, const Shapes& shapes, const float* radius);
	~b4_DatSdfCUDA();
	b4_DatSdfCUDA(const b4_DatSdfCUDA&) = delete;
	b4_DatSdfCUDA& operator=(const b4_DatSdfCUDA&) = delete;

	int numBodies() const;
	int numCand() const;
	int device() const;

	//	Before the step: keep every body's pose (the step's start).
	void keepStart(const b4_cuRigidBodyData* bodies, cudaStream_t stream);
	//	After the step: the step truncated. No read-back; with a CUDA graph (setUseCudaGraph) the same graph every step
	//	while the settings, buffers and room stay.
	void afterStep(b4_cuRigidBodyData* bodies, float dt, const Settings& settings, cudaStream_t stream);
	//	afterStep's launches replayed as a CUDA graph (on a CUDA stream; not on the CPU engine). On by default.
	void setUseCudaGraph(bool on);
	unsigned long long graphCaptures() const;
	unsigned long long graphReplays() const;
	//	Room for at least this many point pairs from the next step on (they take 168 bytes each).
	void reservePointPairs(int count);
	int pointPairRoom() const;
	//	Since the last call (waits for the stream).
	Stats takeStats(cudaStream_t stream);
	//	The last afterStep's counts (waits for the stream).
	Readout readout(cudaStream_t stream);
	//	The collider's margin for the coming step, on the device: min(hi, max(lo, scale x the last afterStep's fastest
	//	body's motion)) into *margin (a device float).
	void autoMargin(double lo, double hi, double scale, float* margin, cudaStream_t stream);
	//	Per candidate pair within 6 mm at the current poses: the least signed distance of either's readout samples
	//	from the other's surface (< 0: in it; 1e30: farther), into host out[numCand] (waits).
	void clearances(const b4_cuRigidBodyData* bodies, float* out, cudaStream_t stream);

private:
	struct Impl;
	Impl* m_impl;
};

#endif  //B4_DAT_SDF_CUDA_H
