// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
Planar Divide and Truncate (DAT) of a world's steps, for its convex hulls (compounds' children, boxes): its kernels
(kernels/b4_DatKernelsCUDA.h) on the world's stream. Before a step keepStart (and autoReach, for a reach set from the
bodies' motion); after it afterStep truncates the step against the step's contact manifolds. A World runs it inside
its step for the shapes that have DAT on (World.set_shape_dat, set_dat). The CPU engine builds the same source.

The buffers live on the current CUDA device when it is made; every call runs there, on the stream passed.
*/
#ifndef B4_DAT_CUDA_H
#define B4_DAT_CUDA_H

#include "bullet4/shared/collidable.h"
#include "bullet4/shared/contact4_data.h"
#include "bullet4/shared/convex_polyhedron_data.h"
#include "bullet4/shared/rigid_body_data.h"

#include <cuda_runtime.h>

class b4_DatCUDA
{
public:
	struct Settings
	{
		float gamma = 0.85f;  //	the paper's relaxation
		float skin = 0.0005f;  //	[m] the overlap allowed
		int samples = 16;  //	along each vertex's trajectory, before bisecting
		bool project = true;  //	mode "project" (else "scale": the paper's)
		int passes = 4;  //	"project"'s pushes per round
		int rounds = 3;  //	"project"'s rounds of planes (1 to 8)
		bool displacement = false;  //	"scale": velocities from the truncated displacement (else the solver's)
		bool motionHistory = true;  //	keep each body's motion in the step (maxMotion)
		bool perTable = true;  //	rounds run out: scale back only the tables (setBodyWorlds) still falling back
		//	> 0: each body's isotropic bound is this x the reach autoReach computed on the device (where its
		//	setIsotropicMask is set), in place of afterStep's isotropic and setIsotropicPerBody's
		float isotropicFromReach = 0.f;
		//	isotropicFromReach from each body's own reach (autoReachBodies), not the one for all (autoReach)
		bool reachPerBody = false;
		//	"project" also takes back some of a body's turn in the step (about the axis it turned about, never forward):
		//	a body across a plane is pushed back at its vertex the most across by its inverse mass along the plane's
		//	normal and its inverse inertia about that axis (afterStep's inertias), and that vertex's velocity into the
		//	plane goes the same way. Else (the default) it moves along the normal only, its rotation kept: a crossing
		//	that the body's turning made - a nut turning on its bolt's flat-faced thread wedges crosses their flanks by
		//	a few hundredths of a millimetre a step - cannot be pushed back, the rounds run out and the whole step is
		//	scaled back, the turn with it: the nut stops.
		bool rotation = false;
		//	"project"'s push a pass: 0 (the default) the most-crossed plane of each body (one plane a pass); 1 ("ls")
		//	all the planes a body crosses at once: the least squares of their excesses (each weighted by its excess)
		//	in the body's mass metric - with rotation its turn back about the step's axis too, clamped as above - and
		//	of its vertices' velocities into them. Planes crossed all around a body (a nut on its bolt's thread) whose
		//	sideways parts cancel: one at a time they push it from side to side and the passes run out; all at once
		//	the sideways parts cancel.
		int projector = 0;
		//	A pair's plane: 0 (the default) along its manifold's normal; 1 ("motion") along the separating axis - of that
		//	normal and the two hulls' face normals at each body's start and end orientation - that separates them at
		//	the step's start as well (overlap at most max(skin, the normal's)) and that the solver's step crosses
		//	least, where it crosses the normal's. Still a plane that separates the pair at the step's start: the
		//	guarantee is the same. A nut turned on its bolt's thread wedges: the narrowphase's normal of a nut wedge
		//	beside a bolt wedge is often the radial plane between them, which a turn of a few degrees crosses by a
		//	millimetre at the nut's rim (and the turn is scaled back), where a flank separates them as well and the
		//	turn slides along it. Needs WorldShapes::faces.
		int planeAxis = 0;
	};
	//	The narrowphase's kept compound child pairs (b4_GpuNarrowPhaseCUDA::getCompoundPairsGpu, on the device):
	//	pairs SAT kept within the speculative reach, whose faces can still clip to no contact points - apart and
	//	offset sideways, a plate's rim swinging into another's - so they have no manifold.
	struct KeptPairs
	{
		const int* pairs = nullptr;      //	4 ints each: body A, body B, child A, child B (-1: the body's own shape)
		const float* normals = nullptr;  //	float4 each: the SAT normal, from B to A (a manifold's m_worldNormalOnB)
		const int* kept = nullptr;       //	SAT kept it
		const int* count = nullptr;      //	the pairs' count
		int capacity = 0;
	};
	struct Stats
	{
		//	body steps projected, scaled back, held by the isotropic bound, stopped, scaled back because the rounds
		//	ran out; the smallest scale
		int projected = 0, scaled = 0, isotropic = 0, stopped = 0, allBack = 0;
		float minT = 1.f;
		int keptDropped = 0;  //	kept pairs found crossing past the room (not checked)
		float reachMax = 0.f;  //	the largest reach autoReach set
	};

	//	The world's shapes where its narrowphase keeps them on the device (b4_GpuNarrowPhaseCUDA: collidables, child
	//	shapes, convex polyhedra, their vertices), read in place - DAT keeps no copy. flags: each collidable's
	//	B4_COLLIDABLE_* bits, a pair checked when both bodies' have B4_COLLIDABLE_DAT; nullptr: every pair.
	struct WorldShapes
	{
		const b4_cuCollidable* collidables = nullptr;
		const b4_cuGpuChildShape* childShapes = nullptr;
		const b4_cuConvexPolyhedronData* polyhedra = nullptr;
		const b4_cuFloat4* vertices = nullptr;
		const int* flags = nullptr;
		const b4_cuGpuFace* faces = nullptr;  //	the convex polyhedra's faces (Settings::planeAxis; nullptr: none)
	};

	explicit b4_DatCUDA(int numBodies);
	~b4_DatCUDA();
	b4_DatCUDA(const b4_DatCUDA&) = delete;
	b4_DatCUDA& operator=(const b4_DatCUDA&) = delete;

	int numBodies() const;
	int device() const;

	//	The world's shapes (pointers only: set them again when the world's arrays move). The bodies' radii follow
	//	from them: computeRadii.
	void setShapes(const WorldShapes& shapes);
	//	Each body's radius (its hulls' farthest vertex from its centre of mass) from the shapes set, on the device:
	//	once, and again when bodies change shape.
	void computeRadii(const b4_cuRigidBodyData* bodies, cudaStream_t stream);
	//	Before the step: keep every body's pose (the step's start).
	void keepStart(const b4_cuRigidBodyData* bodies, cudaStream_t stream);
	//	The farthest any body's point moves in the coming step: at its velocities plus gravity's, or as far as the
	//	solver moved it in the last step (motionHistory). Waits for the stream (a read-back).
	float maxMotion(const b4_cuRigidBodyData* bodies, float dt, float gravity, cudaStream_t stream);
	//	The same motion, made the coming step's convex reach on the device, with no read-back: max(base, min(maxReach,
	//	scale x motion)) into reachGpu() - the float a World reads its reach from (set_convex_reach_ptr).
	void autoReach(const b4_cuRigidBodyData* bodies, float dt, float gravity, float base, float maxReach, float scale,
				   cudaStream_t stream);
	const float* reachGpu() const;
	//	The same per body, each from its own motion (a static body's: base), with no read-back: into reachBodiesGpu()
	//	(numBodies floats) - what a world's narrowphase reads each body's reach from (setConvexSpeculativeBodiesGpu).
	//	baseBodies (device, numBodies; nullptr: none): each body's own base in place of `base` - NaN for `base`,
	//	negative for none, kept (World.set_body_speculative's).
	void autoReachBodies(const b4_cuRigidBodyData* bodies, float dt, float gravity, float base, float maxReach,
						 float scale, cudaStream_t stream, const float* baseBodies = nullptr);
	const float* reachBodiesGpu() const;
	//	Which bodies Settings::isotropicFromReach bounds (host, numBodies; nonzero: bounded); nullptr: every body.
	void setIsotropicMask(const int* mask);
	//	afterStep's launches replayed as a CUDA graph (on a CUDA stream; not on the CPU engine): recorded once per
	//	set of buffers and settings, then launched at once.
	void setUseCudaGraph(bool on);
	//	afterStep's graph: recordings, and replays of one.
	unsigned long long graphCaptures() const;
	unsigned long long graphReplays() const;
	//	After the step: the step truncated against the step's manifolds (slots of them, *gCount used). isotropic: no
	//	point of a body moves farther than this (0: off). kept: then the kept compound pairs whose hulls still cross
	//	along their normal become manifolds too, and the step is truncated again against them all (twice at most).
	//	No read-back: the same launches every step, the rounds and passes not needed skipped on the device.
	//	inertias: the bodies' (the world's, on the device), which Settings::rotation needs (nullptr: no rotation).
	void afterStep(b4_cuRigidBodyData* bodies, const b4_cuContact4Data* contacts, const int* gCount, int slots,
				   float isotropic, float dt, const Settings& settings, cudaStream_t stream,
				   const KeptPairs* kept = nullptr, const b4_cuInertiaData* inertias = nullptr);
	//	Since the last call (waits for the stream).
	Stats takeStats(cudaStream_t stream);
	//	Per manifold, its hulls' overlap along its normal at the bodies' current poses, into host out[slots] (waits).
	void hullOverlaps(const b4_cuRigidBodyData* bodies, const b4_cuContact4Data* contacts, const int* gCount,
					  int slots, float* out, cudaStream_t stream);
	//	Each body's own isotropic bound (host, numBodies) instead of afterStep's one for all; nullptr: one for all.
	void setIsotropicPerBody(const float* bounds);
	//	Each body's collision world (host, numBodies, non-negative: its table), for Settings::perTable, copied; until
	//	set, all in one.
	void setBodyWorlds(const int* worlds);
	//	The same from a world's own device array (b4_GpuArticulationsCUDA's: numBodies ints, -1 none set), read in
	//	place, and how many worlds there are; nullptr: all in one.
	void setBodyWorldsGpu(const int* worlds, int numWorlds);

private:
	void init(int numBodies);
	struct Impl;
	Impl* m_impl;
};

#endif  //B4_DAT_CUDA_H
