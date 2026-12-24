// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
The step of a world whose contacts come from an SDF collider (b4_SdfCollisionCUDA), with DAT, on the world's stream:
the world's own stages (b4_GpuRigidBodyPipelineCUDA's stage API) around the collider, and the SDF DAT
(b4_DatSdfCUDA) - and in a mixed world the convex DAT (b4_DatCUDA) - after the solve.

- An SDF world (kinds nullptr): every body has an SDF shape; the collider's boxes are the broadphase's, its contacts
  every pair's.
- A mixed world (kinds: per body 0 table, 1 convex, 2 SDF; every body has both shapes): each pair is the world's
  narrowphase's (hull SAT and clipping) or the collider's, by its bodies' kinds - a pair with an SDF body the
  collider's, a convex-SDF pair the collider's if sdfMixed, else the world's. The broadphase boxes cover both shapes;
  the pairs are split by owner on the device, in their order; the two contact buffers are merged on the device and
  solved as one. The convex DAT truncates the step against the world's (convex-owned) manifolds first, then the SDF
  DAT against every candidate pair - the last word, so that a body it moves is checked against all its neighbours.

No count is read back: every stage keeps its counts on the device and launches over its capacity. Each DAT replays a
CUDA graph of its own (recorded once per set of buffers and settings), whose parts a step does not need are skipped on
the device (conditional nodes). The collision and the solve can be captured into a CUDA graph each step too
(setUseCudaGraph, as b4_GpuRigidBodyPipelineCUDA captures its own step: only after a step that did not wait, and not
while CPU joints are there) - off by default: capturing and updating the graph every step costs about what launching
its kernels does, but before the device can start, where launches overlap with the device's work (the plates' grids,
RTX 5090: 0.1 ms a step slower with it, the same throughput). At most B4_STEPS_IN_FLIGHT (2) steps are queued on the
device.
*/
#ifndef B4_SDF_STEP_CUDA_H
#define B4_SDF_STEP_CUDA_H

#include "dat_cuda.h"
#include "dat_sdf_cuda.h"

#include <cuda_runtime.h>

class b4_GpuRigidBodyPipelineCUDA;
class b4_SdfCollisionCUDA;
class b4_DatSdfShapesCUDA;

class b4_SdfStepCUDA
{
public:
	//	DAT's settings, as given: the engine's floats are computed from these doubles (cap = 0.45 x the shapes'
	//	reach, tol = max(1e-6, 0.75 x clearance), the convex DAT's 2.5 / gamma and 0.5 x gamma, ...).
	struct DatOptions
	{
		bool enabled = false;
		double gamma = 0.85, skin = 0.0005;
		int samples = 16;
		bool project = true;        //	mode "project" (else "scale": the paper's)
		int passes = 4, rounds = 3;
		bool displacement = false;  //	velocity "displacement" (mode "scale": velocities from the truncated step)
		bool isotropic = true;      //	the convex DAT: no point of a body moves farther than 0.5 x gamma x the reach
		bool autoReach = true;      //	the convex DAT: the reach from the fastest body (at most maxReach)
		double maxReach = 0.1, gravity = 9.81;
		bool motionHistory = true;
		bool perTable = true;       //	rounds run out: only the tables still falling back scaled back
		bool keptPairs = true;      //	the convex DAT: the kept compound pairs that still cross too
		bool cudaGraph = true;      //	the DATs' launches replayed as CUDA graphs
		//	the SDF DAT's (b4_DatSdfCUDA::Settings)
		double slack = 0.5, floor = 5.0e-5, clearance = 2.0e-5, shareLo = 0.0, tableMotion = 0.0, partnerScale = 1.0;
		int partnerHops = 3, group = 32;
		bool levels = true;
		int maxLevels = 6, levelPasses = 12;
		bool activeSet = true;
		int projector = 1;          //	0 the most-crossed plane, 1 least squares, 2 the two alternating
		bool lsWeighted = true;
	};
	//	The last step's counts (a mixed world's pair split; the contacts).
	struct Counts
	{
		int convexPairs = 0, convexManifolds = 0, sdfPairs = 0, sdfContacts = 0, sdfDropped = 0, contacts = 0;
	};

	//	pipeline: the world's (its narrowphase, bodies, stream; finalized); collider: every body's SDF shape set, on
	//	the world's device. kinds (host, one per body; nullptr: an SDF world).
	b4_SdfStepCUDA(b4_GpuRigidBodyPipelineCUDA* pipeline, b4_SdfCollisionCUDA* collider, const int* kinds,
					bool sdfMixed);
	~b4_SdfStepCUDA();
	b4_SdfStepCUDA(const b4_SdfStepCUDA&) = delete;
	b4_SdfStepCUDA& operator=(const b4_SdfStepCUDA&) = delete;

	int numBodies() const;
	bool mixed() const;
	b4_GpuRigidBodyPipelineCUDA* pipeline() const;

	//	The SDF DAT's shapes (made once, b4_DatSdfShapesCUDA, extended to maxReach): the SDF DAT is made anew.
	void setDatShapes(const b4_DatSdfShapesCUDA& shapes, double maxReach);
	bool hasDatShapes() const;
	//	DAT on or off, and its settings (on needs the shapes).
	void setDat(const DatOptions& options);
	const DatOptions& dat() const;
	//	The collider's margin each step from the SDF DAT's fastest body: min(hi, max(lo, 2.5 / gamma x its motion in
	//	the last step)), on the device (b4_SdfCollisionCUDA::setMarginGpu); off: the collider's own.
	void setAutoMargin(bool on, double lo, double hi);
	//	The collision and solve captured into a CUDA graph each step (off by default; the DATs' graphs: DatOptions).
	void setUseCudaGraph(bool on);
	void reservePointPairs(int count);

	//	One step of dt. Returns the contacts' capacity; their count is at contactCountGpu().
	int step(float dt);

	const b4_cuContact4Data* contacts() const;
	const int* contactCountGpu() const;
	//	(wait for the stream)
	Counts counts();
	b4_DatCUDA::Stats takeConvexStats();
	b4_DatSdfCUDA::Stats takeSdfStats();
	b4_DatSdfCUDA::Readout readout();
	void clearances(float* out);
	int numCand() const;
	//	The step's graph: steps captured, executable graphs made, steps not captured; the DATs' replays.
	void graphCounts(unsigned long long* captured, unsigned long long* instantiated, unsigned long long* uncaptured,
					 unsigned long long* datReplays) const;

private:
	struct Impl;
	Impl* m_impl;
};

#endif  //B4_SDF_STEP_CUDA_H
