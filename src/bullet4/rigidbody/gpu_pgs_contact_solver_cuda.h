// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of bullet4/rigidbody/b4_GpuPgsContactSolver.h
Originally written by Takahiro Harada / Erwin Coumans.

The original carries a host mirror of every stage behind the file-scope
booleans gCpuBatchContacts / gCpuSolveConstraint / gCpuRadixSort /
gCpuSetSortData / gCpuSortContactsDeterminism / gUseCpuCopyConstraints /
gUseScanHost / gReorderContactsOnCpu, plus a gUseLargeBatches mode. All of them
default to the GPU path, so only that path is carried over here - which also
drops the three `sortConstraintByBatch*` host batchers, since they are only
reachable from gCpuBatchContacts or gUseLargeBatches.
*/
#ifndef B4_GPU_PGS_CONTACT_SOLVER_CUDA_H
#define B4_GPU_PGS_CONTACT_SOLVER_CUDA_H

#include "bullet4/parallel/cuda_array.h"
#include "bullet4/parallel/cuda_graph_region_cuda.h"
#include "bullet4/rigidbody/gpu_step_solver_cuda.h"

#include "bullet4/collision/narrow_phase/contact4.h"
#include "bullet4/collision/narrow_phase/shared/rigid_body_data.h"
#include "bullet4/rigidbody/solver_cuda.h"
#include "bullet4/rigidbody/gpu_constraint4.h"
#ifdef B4_CPU
#include "bullet4/cpu/cpu_joints.h"
#include "bullet4/cpu/cpu_recycle.h"
#endif

class b4_GpuPgsContactSolverCUDA
{
protected:
	int m_debugOutput;

	struct b4_GpuBatchingPgsSolverInternalDataCUDA* m_data;
	const int* m_bodyGroups = nullptr;
	int m_numGroups = 0;

	void solveContactConstraint(const b4_CudaArray<b4_RigidBodyData>* bodyBuf, const b4_CudaArray<b4_InertiaData>* shapeBuf,
								b4_CudaArray<b4_GpuConstraint4>* constraint, void* additionalData, int n,
								int maxNumBatches, int numIterations, const b4_AlignedObjectArray<int>* batchSizes);

public:
	b4_GpuPgsContactSolverCUDA(int pairCapacity, cudaStream_t stream = 0);
	virtual ~b4_GpuPgsContactSolverCUDA();

	///	Sort the contacts into a canonical order before solving, so the result does
	///	not depend on the order the narrowphase happened to emit them in. This is
	///	the original's `optionalSortContactsDeterminism`, which is a file-scope
	///	bool there; it is exposed here because it costs four radix-sort passes plus
	///	a reorder - a large share of the step - and is only worth paying for when
	///	run-to-run reproducibility matters. Defaults to true, as in the original.
	void setSortContactsForDeterminism(bool sort);
	bool getSortContactsForDeterminism() const;

	///	Which batching kernel to use; defaults to the parallel one.
	void setBatchingMode(b4_BatchingModeCUDA mode);
	void setIndependentGroups(const int* bodyGroups, int count);

	///	Gauss-Seidel iterations per step, 4 in the original (hardcoded there).
	///	Propagating load down a stack of N contacts needs O(N) iterations, so tall
	///	stacks sink badly at the default.
	void setNumIterations(int numIterations);
	int getNumIterations() const;

	///	How the solver resolves contacts and joints. By default it uses the manifold model below, with
	///	soft contacts, warm starting and 4 sub-steps; clearing manifoldModel (with warmStarting off and
	///	substeps 1) gives the classic batched PGS, whose optional sequential-impulse features are the
	///	warmStarting, splitImpulse, baumgarte, slop, maxCorrection, warmStartTolerance and linearDamping
	///	options and the iteration count.
	struct Options
	{
		///	Seed each manifold's accumulated normal and friction impulses from the previous step's
		///	(matched by body pair and child indices, points by position) and apply them before iterating.
		bool warmStarting = true;
		///	Correct penetration with split impulses: the velocity sweeps have no positional bias, and a
		///	separate sweep over pseudo velocities, with bias -baumgarte * (penetration - slop) / dt
		///	capped at maxCorrection, moves the bodies without adding energy. Off: Bullet's bias folded
		///	into the velocity solve.
		bool splitImpulse = false;
		float baumgarte = 0.2f;
		float slop = 0.01f;           // allowed penetration, metres
		float maxCorrection = 2.f;    // m/s
		float warmStartTolerance = 0.05f;  // metres
		///	Exponential linear damping rate in 1/s, applied after integration; 0 is off.
		float linearDamping = 0.f;
		///	Sub-steps per step: the iterations run once per sub-step, with the bodies integrated and each
		///	contact's separation, anchors and friction centre updated in between, as in a sub-stepped solver. The
		///	narrowphase still runs once per step. Needs the caller to drive solvePreparedContacts(k) and
		///	integrate(dt / substeps) for k = 0..substeps-1; the pipeline does that for plain PGS steps.
		int substeps = 4;

		///	The manifold step model. Instead of one row per contact point solved to convergence and
		///	then integrated by the pipeline, each sub-step integrates velocities (gravity, damping,
		///	gyroscopic), warm starts, solves soft contacts with a bias (push), integrates positions and
		///	solves again without the bias (relax), with friction at the manifold's weighted centre; the
		///	step then finalizes the bodies itself. warmStarting, warmStartTolerance, substeps and
		///	linearDamping (here a Pade damper) apply to it; iterations, baumgarte, slop, maxCorrection and
		///	splitImpulse do not. Contacts only: PGS steps with joints keep the classic model.
		bool manifoldModel = true;
		/// Experimental projected momentum within a contact phase. The first two
		/// sweeps are ordinary PGS. Never extrapolate split position impulses.
		bool nesterov = false;
		int pushIterations = 1;       // biased sweeps per sub-step
		int relaxIterations = 1;      // unbiased sweeps per sub-step
		float contactHertz = 30.f;    // contact spring frequency; reduced when the sub-step is long
		float contactDampingRatio = 10.f;
		float contactSpeed = 3.f;     // cap on the push-out speed, m/s
		float angularDamping = 0.f;   // 1/s
		float maxLinearSpeed = 400.f; // m/s
		float linearSlop = 0.005f;    // the speculative distance is 4x this
		bool gyroscopic = true;
		///	While a pair has moved less than 10 linear slops and rotated less than about 10 degrees since
		///	its manifold was built (with two or more points: one linear slop and 3 degrees), that manifold
		///	is reused with only its separations updated.
		bool contactRecycling = true;
		///	The recycling tolerances of manifolds of two or more points, in linear slops and degrees (1 and 3,
		///	about Jolt's body pair cache): a support's frozen anchors otherwise let a box rock on an edge, or a
		///	tall one wobble on its end. 10 and 10 are Box3D's, as for one point: a one-box-deep wall (the
		///	100-row large pyramid) then stands, where with 1 and 3 it slowly leans out of its plane and falls.
		float recycleMultiSlops = 1.f;
		float recycleMultiDegrees = 3.f;
		///	Instead of recycling, Bullet's persistent manifolds: the last step's points follow the bodies
		///	and are merged with the new ones, which take over a nearby old point's impulse; at most four.
		bool persistentContacts = false;
		///	Also apply friction in the push sweeps, not only in the relax sweeps.
		bool pushPassFriction = false;
		///	Friction anchors: the push sweeps' friction (with them on, whatever pushPassFriction says) also pulls
		///	back, as a spring of the contact's push softness (contactHertz, contactDampingRatio) on top of the
		///	friction's usual impulse, the slip of the material points at each manifold's friction centre - measured
		///	from the bodies' poses every sub-step and carried from step to step while the pair's manifold sticks -
		///	and the twist about its normal. Without them
		///	friction acts on velocities alone, through lever arms (and robots' Jacobians) frozen at the step's start,
		///	so a part held in a turning hand creeps outward by about r w^2 dt / 2 a second (r: its distance from the
		///	turn's axis, w the turn rate, dt the step), whatever the friction and the grip. Where the friction cone
		///	is reached the contact slides as before and drags its anchor along; a slip past 4 linear slops or a
		///	twist past 0.25 rad is not carried to the next step. Off by default.
		bool frictionAnchors = false;
		///	The push sweeps' push-out of penetrations as split impulse (Bullet's): the velocities are solved
		///	without it, and it goes to push velocities that move the bodies (and robots, through their push
		///	arrays) in the sub-step but are no part of their velocities - pushing a penetration out adds no
		///	momentum. For the push sweeps without relax sweeps (PhysX's TGS without velocity iterations).
		bool splitPush = false;
		///	Scale of the twist friction about a manifold's normal, whose limit is the friction coefficient times
		///	the points' normal impulses times their distances to the friction centre: 0 leaves none, as a single
		///	point contact without torsional friction has (MuJoCo's condim 3), and less lets a held part turn
		///	about the normal under a smaller torque.
		float twistFriction = 1.f;
		///	Rigid instead of soft contacts in the push sweeps, as Bullet's sequential impulses: the normal impulse
		///	stops the approach entirely and pushes a penetration out at this fraction of it per sub-step (an ERP;
		///	capped at contactSpeed), independent of the bodies' masses and of the sub-step's length. 0: soft
		///	(contactHertz, capped at 1/8 of the sub-step rate). For manifolds with a robot's link (a gripper
		///	squeezing a light part), and for those against a static body.
		float robotContactErp = 0.f;
		float staticContactErp = 0.f;
		///	Contacts rest this far apart [m], as PhysX's rest offset: every point's separation is taken less this,
		///	so a speculative point stops the approach here and the soft push-out aims here instead of at the
		///	surface. The narrowphase's speculative distance must exceed it for points to exist. 0: touching.
		float restOffset = 0.f;
		///	A body pair with more manifolds than this (a compound's child pairs) is solved as one manifold per normal
		///	direction, of four points each: the deepest, the farthest from it and the two spanning the largest
		///	area (pgsmanifold::reduceManifolds). The narrowphase's contacts stay as they are. 0: off. Needs the
		///	contacts sorted for determinism and their count on the device (World.step).
		int maxManifoldsPerPair = 0;
		///	The reduction's normal directions: a cube map with this many cells a face side (1..8; 4: ~22 degrees).
		int reductionCells = 4;
		///	Run a restitution sweep after the sub-steps (bodies with restitution only).
		bool restitution = false;
		bool restitutionPropagation = false;
		int restitutionIterations = 1;
		float restitutionThreshold = 1.f;  // closing speed above which restitution applies, m/s
		///	Joints solved inside the sub-steps: the spring of their position error.
		float jointHertz = 60.f;
		float jointDampingRatio = 2.f;
	};
	void setOptions(const Options& options);
	const Options& getOptions() const;

	///	The full step the split impulse's bias and damping use; set before each solve (default 1/60).
	void setTimeStep(float dt);
	///	The device count of the contacts prepareContacts() prepared: the reduced ones' with maxManifoldsPerPair.
	const int* getPreparedNumContactsGpu() const;
	///	Whether the contact counts passed with a count on the device (gNumContacts)
	///	are a capacity that stays the same from step to step (the pipeline's with the
	///	contact count on the device): the launches then cover it, rather than the
	///	reserved capacity (twice the largest count). Default false.
	void setContactsAreCapacity(bool capacity) { m_contactsAreCapacity = capacity; }
	bool getContactsAreCapacity() const { return m_contactsAreCapacity; }

	///	The whole step of the manifold model, on the contacts prepareContacts() batched (args.numContacts of
	///	them, 0 if none): prepares the bodies, sub-steps, stores the warm start and finalizes the bodies, so the
	///	pipeline's integrator must not run. args.bodies and args.inertias are the pipeline's, localAabbs the
	///	narrowphase's (two float4 per collidable, or null). With `joints` the joints are solved inside the
	///	sub-steps, interleaved with the contact sweeps, with couplingIterations sweeps. The callback is
	///	velocity-only: in prepared mode stepArgs.jointIterationCount tells it to prepare the frame (-1),
	///	warm start a sub-step (-2) or advance an interleaved iteration (>= 0). Current joint poses
	///	follow accumulated deltas; inertia is frozen per frame. A zero jointIterationCount retains the
	///	legacy replacement-sweep callback.
	struct JointSweep
	{
		using FnPtr = void (*)(void* ctx, const b4_GpuStepSolverArgsCUDA&, bool beginSubstep);
		FnPtr fn;
		void* ctx;
		JointSweep() : fn(nullptr), ctx(nullptr) {}
		JointSweep(FnPtr f, void* c) : fn(f), ctx(c) {}
		explicit operator bool() const { return fn != nullptr; }
		void operator()(const b4_GpuStepSolverArgsCUDA& args, bool beginSubstep) const { fn(ctx, args, beginSubstep); }
		template <typename Fn>
		static JointSweep from(Fn& f)
		{
			return JointSweep(
				[](void* p, const b4_GpuStepSolverArgsCUDA& a, bool b) { (*static_cast<Fn*>(p))(a, b); },
				&f);
		}
	};
	struct JointGraphKey
	{
		using FnPtr = unsigned long long (*)(void* ctx);
		FnPtr fn;
		void* ctx;
		JointGraphKey() : fn(nullptr), ctx(nullptr) {}
		JointGraphKey(FnPtr f, void* c) : fn(f), ctx(c) {}
		explicit operator bool() const { return fn != nullptr; }
		unsigned long long operator()() const { return fn(ctx); }
		template <typename Fn>
		static JointGraphKey from(Fn& f)
		{
			return JointGraphKey([](void* p) -> unsigned long long { return (*static_cast<Fn*>(p))(); }, &f);
		}
	};
	void stepManifold(const b4_GpuStepSolverArgsCUDA& args, const JointSweep& joints = JointSweep(),
					  int couplingIterations = 1, int pgsIterations = 0,
					  const JointGraphKey& jointGraphKey = JointGraphKey(), int singleBodyA = -1,
					  int singleBodyB = -1, bool singlePointAnchor = false);
	bool getManifoldModel() const { return m_options.manifoldModel; }
#ifdef B4_CPU
	///	The CPU backend: the manifold model's contact recycling test, for its narrowphase to ask before it collides a
	///	pair (cpu/b4_CpuRecycle.h); none (recycled null) while there is no manifold cache it applies to.
	b4_cpu::RecycleTest getRecycleTest();
	///	The CPU backend: the joints' batches (cpu/b4_CpuJoints.h), which stepManifold solves in its stages with the
	///	contacts when they are all soft joints; the pipeline sets them for its call (empty: the kernels as on a GPU).
	void setCpuJoints(const b4_cpu::JointBatches& batches) { m_cpuJoints = batches; }
#endif
	///	Robots in reduced coordinates whose links are bodies (not owned), solved in the manifold model's
	///	sub-steps; see b4_GpuArticulationsCUDA.h. 0 for none.
	void setArticulations(class b4_GpuArticulationsCUDA* articulations) { m_articulations = articulations; }
	///	The manifold model with robots, and every dynamic body a robot link: no rigid manifolds, and none solved
	///	by cells, so the contacts need no batching (prepareContacts).
	bool robotsOnly() const;
	const b4_CudaGraphRegionCUDA& jointIterationGraph() const;
	const b4_CudaGraphRegionCUDA& substepGraph() const;

	///	After the integrator: moves bodies by their pseudo velocities and applies linear damping.
	///	Does nothing unless splitImpulse or linearDamping is on.
	void postIntegrate(b4_RigidBodyData* bodies, int numBodies);

	///	Edge length of the spatial cells constraints are batched into (default 6,
	///	as in b4_OpenCL).
	///
	///	This is what actually sets the solver's parallelism. The solve kernel runs
	///	one work group per *occupied* cell, so what matters is how many cells the
	///	scene covers, not how many the grid has: a scene 16 x 17 x 32 units across
	///	occupies about 54 cells at size 6 no matter how large the grid is. Smaller
	///	cells spread the same constraints over more work groups.
	///
	///	Cells in the same red/black pass are two cells apart, so the size must stay
	///	comfortably above the largest dynamic body's extent - otherwise one body
	///	can reach into two cells that are solved concurrently, which is a race.
	///	Grows every buffer solveContacts() would otherwise grow, so the solve can be
	///	captured into a CUDA graph (allocating during capture is illegal). Call it
	///	*outside* the captured region. Rounds up and keeps a high-water mark, so in
	///	steady state it does nothing. numBodies: for the split impulses' pseudo
	///	velocities, one per body.
	void reserveForContacts(int numContacts, int numBodies = 0);

	void setGridDimensions(int x, int y, int z);
	b4_cuInt4 getGridDimensions() const;

	void setBatchCellSize(float cellSize);
	float getBatchCellSize() const;

	///	How many contacts the solver's buffers and launch grids are sized for.
	int getReservedContacts() const;

	///	prepareContacts() + solvePreparedContacts().
	void solveContacts(int numBodies, b4_RigidBodyData* bodyBuf, b4_InertiaData* inertiaBuf, int numContacts,
					   b4_Contact4* contactBuf, const struct b4_Config& config, int static0Index,
					   const int* gNumContacts = 0);

	///	The two halves of solveContacts, callable separately: sort/reorder/batch,
	///	then convert to constraints and iterate.
	///	Reorders the contacts for a deterministic solve order. Must run before
	///	prepareContacts. With gNumContacts (the count on the device; numContacts is
	///	then a capacity) its launches do not depend on the count; without, they are
	///	sized from the exact count and cannot go inside a captured CUDA graph.
	void sortContactsForDeterminism(int numBodies, b4_RigidBodyData* bodyBuf, b4_InertiaData* inertiaBuf,
									int numContacts, b4_Contact4* contactBuf, const int* gNumContacts = nullptr);

	///	Whether contacts can carry compound child indices. With no compound shapes
	///	in the scene every m_childIndexA/B is -1, so the two child-index passes of
	///	the deterministic sort order a constant key and cannot change anything -
	///	they are two full radix sorts, about a sixth of the step's GPU time, doing
	///	nothing. Default true, i.e. do them.
	void setContactsHaveChildIndices(bool haveChildIndices);
	bool getContactsHaveChildIndices() const;

	///	@param gNumContacts  the contact count as it lives on the device, or 0.
	///	                     With it, every contact-indexed launch is sized from the
	///	                     reserved capacity rather than the exact count, so the
	///	                     grids stay fixed from step to step and the region can
	///	                     be captured into a CUDA graph once and replayed.
	///	collidableFlags: the B4_COLLIDABLE_* bits of the bodies' collidables (b4_RigidBodyData::m_collidableIdx), for
	///	the manifold reduction's B4_COLLIDABLE_NO_MANIFOLD_REDUCTION, or 0.
	void prepareContacts(int numBodies, b4_RigidBodyData* bodyBuf, b4_InertiaData* inertiaBuf, int numContacts,
						 b4_Contact4* contactBuf, const struct b4_Config& config, int static0Index,
						 const int* gNumContacts = 0, const int* collidableFlags = 0);
	void solvePreparedContacts(int substep = 0);

	///	The manifold model's cache after a step, read only (device pointers, valid until the next step; the
	///	buffers are double buffered and may grow, so fetch them again after every step). Slot k of
	///	getWarmContactsGpu() (pgsmanifold::WarmContact) and of getWarmImpulsesGpu() (pgsmanifold::WarmImpulse:
	///	the impulses of the step's last sub-step) is the same manifold. getNumWarm() is the count, or a capacity
	///	when the count stayed on the device (getNumWarmGpu() is then non-null and holds it).
	const void* getWarmContactsGpu() const;
	const void* getWarmImpulsesGpu() const;
	int getNumWarm() const;
	void advanceWarmBufferParity();
	bool isGpuColoured() const;
	///	Make the cached manifolds that involve a body flagged in `bodyFlags` (device ints, numBodies, nonzero = clear)
	///	unfindable by the next step's warm start and recycling: those bodies step cold. On the solver's stream, no host
	///	sync, launch sized by the cache's capacity.
	void clearBodyWarm(const int* bodyFlags, int numBodies);
	///	The same for the link bodies of the robot copies flagged in `copyFlags` (numCopies; copy c is articulation instance
	///	firstInstance + c), through a per-body scratch array.
	void clearRobotWarm(const void* bodyLinks, int numBodies, int firstInstance, int numCopies, const int* copyFlags);
	const int* getNumWarmGpu() const;
	///	Opt in to the step's impulses: each manifold's impulses summed over the step's sub-steps (restitution's
	///	not included), as pgsmanifold::WarmImpulse at the slot of its WarmContact. Off by default (no cost).
	void setRecordStepImpulses(bool record);
	bool getRecordStepImpulses() const;
	const void* getStepImpulsesGpu() const;
	///	The warm starts the next step reads (the manifold model's cache, the classic solver's, the joint bodies), copied
	///	to the host, and given to another solver of the same scene - on another device or engine - before its next
	///	step (World.to; b4_SolverWarmStateCUDA.h). Both wait for the solver's stream.
	void exportWarmState(struct b4_SolverWarmStateCUDA& state) const;
	void importWarmState(const struct b4_SolverWarmStateCUDA& state);

	///	Optional per-body simulation properties (kinematic, rolling resistance, tangent velocity, flags).
	///	Null (default) adds zero overhead.
	void setBodyPropertiesGpu(const struct b4_BodyProperties* props) { m_bodyPropsGpu = props; }
	const struct b4_BodyProperties* getBodyPropertiesGpu() const { return m_bodyPropsGpu; }

	///	Optional per-triangle surface tangent velocities for concave conveyor meshes (null when unused).
	void setTriTangentVelocitiesGpu(const b4_cuFloat4* triVels, const int* bodyOffsets, const int* bodyCounts)
	{
		m_triTangentVelsGpu = triVels;
		m_bodyTriTangentOffsetsGpu = bodyOffsets;
		m_bodyTriTangentCountsGpu = bodyCounts;
	}

protected:
	Options m_options;
	float m_timeStep = 1.f / 60.f;
	bool m_contactsAreCapacity = false;
	class b4_GpuArticulationsCUDA* m_articulations = nullptr;
	const struct b4_BodyProperties* m_bodyPropsGpu = nullptr;
	const b4_cuFloat4* m_triTangentVelsGpu = nullptr;
	const int* m_bodyTriTangentOffsetsGpu = nullptr;
	const int* m_bodyTriTangentCountsGpu = nullptr;
#ifdef B4_CPU
	b4_cpu::JointBatches m_cpuJoints;
#endif
};

#endif  //B4_GPU_PGS_CONTACT_SOLVER_CUDA_H
