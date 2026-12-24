// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of bullet4/rigidbody/b4_GpuRigidBodyPipeline.h
Originally written by Erwin Coumans.

Two of the original's alternative paths are not carried over, both because they
are off by default and neither is GPU work:

  * gUseDbvt selects b4_DynamicBvhBroadphase, a CPU broadphase from
    b4_Collision that has nothing to port; the GPU SAP broadphase is used
    instead, as in the OpenCL default.
  * gUseJacobi selects b4_GpuJacobiContactSolver instead of the PGS contact
    solver. Its kernels live in solverUtils.cl / solveContactJacobi and are
    already ported and tested; only the host driver is missing, so this can be
    added later without touching the rest of the pipeline.

The CPU fallbacks gCalcWorldSpaceAabbOnCpu / gIntegrateOnCpu /
gUseCalculateOverlappingPairsHost / gClearPairsOnGpu=false are likewise dropped.
*/
#ifndef B4_GPU_RIGIDBODY_PIPELINE_CUDA_H
#define B4_GPU_RIGIDBODY_PIPELINE_CUDA_H

#include "bullet4/parallel/cuda_array.h"

#include "bullet4/collision/narrow_phase/config.h"
#include "bullet4/common/array.h"
#include "bullet4/shared/body_properties.h"
#include "bullet4/collision/narrow_phase/raycast_info.h"
#include "bullet4/query/shape_query_types.h"
#include "bullet4/common/aligned_object_array.h"
#include "bullet4/common/shared/int4.h"
#include "gpu_joint_solver_cuda.h"

enum b4_BatchingModeCUDA : int;

///	Which solver resolves contacts and advances the bodies each step.
enum b4_SolverTypeCUDA
{
	///	Bullet's batched projected Gauss-Seidel solver; by default with the manifold
	///	model (see b4_GpuPgsContactSolverCUDA::Options). Default.
	B4_SOLVER_PGS = 0,
	///	A b4_GpuStepSolverCUDA installed with setStepSolver().
	B4_SOLVER_CUSTOM,
	/// Sparse direct bilateral joints and projected friction-cone Jacobi.
	B4_SOLVER_DVI,
	/// TDS primal contact objective with matrix-free Newton steps.
	B4_SOLVER_PRIMAL_NEWTON,
};

///	The inertia bodies are registered with, when none is given (setBodyMassProperties sets one, e.g. from a URDF or
///	MJCF file). As MuJoCo, PhysX, Box3D and Jolt do by default, exact.
enum b4_InertiaModelCUDA
{
	///	Exact (geometry/mass_properties.h): spheres and capsules in closed form, convex hulls and compounds of them
	///	from their volume (the full tensor, products of inertia included, about the body origin, a Bullet 4 body's
	///	center of mass). Meshes and height fields: a box of the local AABB. Default.
	B4_INERTIA_EXACT = 0,
	///	Former names of B4_INERTIA_EXACT.
	B4_INERTIA_AUTO = B4_INERTIA_EXACT,
	B4_INERTIA_SHAPE = B4_INERTIA_EXACT,
	///	The model before exact hulls: spheres and capsules in closed form, every other shape a box of its local AABB
	///	(exact for axis-aligned boxes only). Kept for A/B runs and reproducing earlier results.
	B4_INERTIA_AABB = 3,
};
//	The environment's B4_INERTIA=exact|aabb overrides setInertiaModel (A/B runs without rebuilding). (Bullet 3's
//	inflated inertia, a box twice the body's world AABB, is gone.)

struct b4_cuInt4;

class b4_GpuRigidBodyPipelineCUDA
{
protected:
	struct b4_GpuRigidBodyPipelineInternalDataCUDA* m_data;

	bool setJointMotors(int type, int count, const int* uids, const float* positions,
		const float* velocities, float gain, float force, bool enabled);
	int allocateCollidable();
	//	The collidable moved by -center (cached), or base when it cannot be (meshes) or needs not be.
	int recenteredCollidable(int base, const float center[3]);
	//	Robot link bodies stay centered: the articulations write their link poses to the body buffers.
	void keepRobotLinksCentered();
	//	A body's center of mass moved to newCenter (body frame) keeping its body-frame pose: its state, collidable
	//	and joint pivots. The caller uploads.
	void moveBodyCenter(int bodyIndex, struct b4_RigidBodyData& body, const float newCenter[3]);
	void solveMixedJointsAndIntegrate(int numContacts, struct b4_Contact4* contacts, float timeStep);

public:
	b4_GpuRigidBodyPipelineCUDA(class b4_GpuNarrowPhaseCUDA* narrowphase,
							   class b4_GpuBroadphaseInterfaceCUDA* broadphaseSap, const b4_Config& config,
							   cudaStream_t stream = 0);
	virtual ~b4_GpuRigidBodyPipelineCUDA();

	///	One full step: computeAabbs, computeOverlappingPairs, computeContacts,
	///	solveJoints, solveContacts, integrate.
	void stepSimulation(float deltaTime);
	///	Whether stepSimulation may capture a step into a CUDA graph (the default; see
	///	there). Off for host-timed profiling, whose zones wait for the stream.
	void setUseStepGraph(bool use);
	///	Size every step's stages by that step's exact pair/contact counts (waits for them), as B4_EXACT_COUNTS=1 does
	///	process-wide. Off by default on CUDA, where capacities follow earlier steps' counts read back asynchronously:
	///	faster, but when many contacts appear at once (a stack landing) or the GPU is busy, pairs beyond the lagging
	///	capacity are dropped for a step. Hosts that read the bodies back every step lose nothing by turning it on.
	void setExactCounts(bool exact);
	bool getExactCounts() const;
	//	Every step's narrowphase launches as wide as its capacities, no count read back (also on by itself in a
	//	step the caller captures): the first step allocates for them, so that later ones can be captured.
	void setDeviceOnlyCounts(bool on);
	///	Only the bodies that can move in the broadphase, the AABBs and the solver's passes
	///	over bodies (see b4_GpuActiveBodiesCUDA): on by default with the BVH broadphase,
	///	where it is possible (B4_ACTIVE_BODIES=0: off). Returns whether it is on.
	bool setTrackActiveBodies(bool track);
	bool getTrackActiveBodies() const;
	///	Its counts of the last step: listed, dynamic, parked bodies (read back: they stay on the
	///	device otherwise), and static BVH builds.
	void getActiveBodyCounts(int* listed, int* active, int* parked, long long* builds) const;

	// --- stage API -------------------------------------------------------
	//
	//	The pieces stepSimulation() is built from, so collision detection can be
	//	replaced: run your own broadphase and/or narrowphase and hand the
	//	resulting device buffers to the later stages. All buffers stay on the
	//	GPU; the accessors below hand out raw device pointers.

	///	World-space AABBs from body transforms and local AABBs.
	void computeAabbs();

	///	GPU sweep-and-prune. Returns the pair count, also kept for computeContacts.
	int computeOverlappingPairs();

	///	Narrowphase. Pass your own pair buffer, or (0, -1) to use the broadphase's.
	///	Returns the contact count.
	//	pairCountGpu: the pairs' count on the device (numPairs then their buffer's capacity, the launch width), for a
	//	pair buffer of the caller's own as for the broadphase's: no count from the host.
	int computeContacts(b4_Int4* pairs = 0, int numPairs = -1, const int* pairCountGpu = nullptr);

	///	Joint constraints, if any were added.
	void solveJoints(float timeStep = 1.f / 60.f, int iterations = 4);

	// Explicit assignments enable joint routing. Unassigned joints inherit the
	// world solver (DVI, otherwise PGS). The PGS manifold model couples these
	// assignments in every substep. UIDs remain valid after array compaction.
	bool setJointSolver(int uid, int solver, int iterations = 4);
	int getJointSolver(int uid) const;
	int getJointSolverIterations(int uid) const;
	void setJointCouplingIterations(int iterations);
	int getJointCouplingIterations() const;
	// Custom IDs >= B4_JOINT_SOLVER_CUSTOM_FIRST. Not owned; must outlive use.
	void registerJointSolver(int id, class b4_GpuJointSolverCUDA* solver);

	///	batchContacts() + solveBatchedContacts().
	///	Pass contacts = 0 to use the narrowphase's own contact buffer.
	void solveContacts(int numContacts, struct b4_Contact4* contacts = 0);

	///	The deterministic contact reorder solveContacts() does first. Exposed
	///	separately because its launches are sized from the exact contact count, so
	///	it cannot be captured into a CUDA graph; see
	///	b4_GpuPgsContactSolverCUDA::sortContactsForDeterminism.
	void sortContactsForDeterminism(int numContacts, struct b4_Contact4* contacts = 0);

	///	Sort, reorder and batch the contacts, then convert and iterate. Split so a
	///	caller can inspect or replace the batching in between.
	void batchContacts(int numContacts, struct b4_Contact4* contacts = 0);
	///	substep/substeps: PGS sub-stepping (b4_GpuPgsContactSolverCUDA::Options::substeps); the prepared contacts
	///	stay prepared until the last sub-step.
	void solveBatchedContacts(int substep = 0, int substeps = 1);

	///	damping: angular damping is applied to this power (a sub-step takes its share of the step's).
	void integrate(float timeStep, float damping = 1.f);
	///	The PGS contact solver's manifold model: solves and integrates the whole step (see
	///	b4_GpuPgsContactSolverCUDA::Options::manifoldModel). The contacts must have been batched.
	void solveManifoldStep(int numContacts, float timeStep);
	///	True when the PGS contact solver runs its manifold model (no step solver installed).
	bool manifoldModelActive() const;
	void setupGpuAabbsFull();

	// --- exchangeable solver ------------------------------------------------
	//
	//	A step solves contacts and advances the bodies with a b4_GpuStepSolverCUDA.
	//	By default none is installed and the PGS contact solver steps the bodies
	//	itself (its manifold model; see b4_GpuPgsContactSolverCUDA::Options);
	//	setStepSolver() installs another solver.
	//	B4_SOLVER_DVI owns joints and contacts. B4_SOLVER_PRIMAL_NEWTON
	//	solves contacts and couples the selected joint backends through sweeps.
	void setSolverType(b4_SolverTypeCUDA type);
	b4_SolverTypeCUDA getSolverType() const;

	///	Installs a solver (not owned); 0 selects PGS.
	void setStepSolver(class b4_GpuStepSolverCUDA* solver);
	class b4_GpuStepSolverCUDA* getStepSolver() const;

	///	Robots in reduced coordinates whose links are bodies of the pipeline, solved in the manifold
	///	model's sub-steps, and the pair filter by worlds; created when first asked for. See
	///	b4_GpuArticulationsCUDA.h.
	class b4_GpuArticulationsCUDA* getArticulations();
	///	Sets the poses of the robots' link bodies from their engine's link poses, for the start and
	///	after a reset; call after finalize (writeAllInstancesToGpu).
	void syncArticulations();

	/// The optional DVI solver, for settings and sparse factor statistics.
	class b4_GpuDviSolverCUDA* getDviSolver();
	class b4_GpuPrimalNewtonSolverCUDA* getPrimalNewtonSolver();

	void setBodyRegistrationMargin(float margin);
	void setInertiaModel(b4_InertiaModelCUDA model);
	b4_InertiaModelCUDA getInertiaModel() const;
	///	Exact mass properties of a registered collidable at a density (geometry/mass_properties.h): spheres, capsules,
	///	convex hulls and compounds of them. False for other shapes (meshes, height fields, planes).
	bool computeCollidableMassProperties(int collidableIndex, float density, struct b4_MassProperties& out) const;

	///	The solve-and-advance half of stepSimulation(), for callers driving the
	///	stages themselves: contacts (0 = the narrowphase's own) are solved and every
	///	body is advanced by timeStep, with whichever solver is active - the step
	///	solver, or PGS (determinism sort, batch, solve) plus integrate.
	void solveAndIntegrate(int numContacts, struct b4_Contact4* contacts, float timeStep, const int* contactCountGpu = nullptr);
	int computeOverlappingPairsDevice(int capacity = 0);
	const int* getPairCountGpu() const;

	// --- device buffer accessors -----------------------------------------

	struct b4_RigidBodyData* getBodiesGpu();
	struct b4_InertiaData* getBodyInertiasGpu();
	struct b4_Contact4* getContactsGpu();
	int getNumContactsGpu() const;
	b4_Int4* getOverlappingPairsGpu();
	int getNumOverlappingPairs() const;
	///	What had no room so far in the steps' capacities (that follow earlier counts:
	///	dropped for a step each): pairs, concave (triangle) pairs and contacts. Waits
	///	for the stream, for the latest counts.
	void getDroppedCounts(long long* pairs, long long* compoundPairs, long long* concavePairs, long long* contacts);
	///	World-space AABBs, one per body, as b4_Aabb (two float4: min, max).
	struct b4_Aabb* getWorldSpaceAabbsGpu();
	int getStatic0Index() const;
	///	The narrowphase and stream the pipeline was made with (a step of its own, b4_SdfStepCUDA, drives the stages
	///	with them).
	class b4_GpuNarrowPhaseCUDA* getNarrowphase();
	class b4_GpuBroadphaseInterfaceCUDA* getBroadphase();
	cudaStream_t getStream() const;
	///	Whether a step driven by the stage API can be captured into a CUDA graph as stepSimulation captures its own:
	///	the PGS manifold model, a stream of its own, no CPU joints or constraints (their uploads), robots that allow it.
	bool stagesCapturable() const;
	///	What a step needs from the host before its stages run (the robots' tables, when they changed: a trajectory
	///	played, a robot added), which waits for the stream - so a step driven by the stage API that captures its
	///	stages into a CUDA graph calls it first, as stepSimulation does (computeOverlappingPairs does it too, but
	///	inside the capture, where waiting is not allowed).
	void prepareStages();

	int registerConvexPolyhedron(class b4_ConvexUtility* convex);

	int registerPhysicsInstance(float mass, const float* position, const float* orientation, int collisionShapeIndex,
								int userData, bool writeInstanceToGpu);
	//if you passed "writeInstanceToGpu" false in the registerPhysicsInstance method (for performance) you need to call writeAllInstancesToGpu after all instances are registered
	void writeAllInstancesToGpu();
	void copyConstraintsToHost();
	///	The device constraints, b4_GpuGenericConstraint[getNumConstraints()] in
	///	creation order. Pending host changes are uploaded first, so a kernel can
	///	then edit fields such as a hinge's m_motor in place, every step, with no
	///	host round trip. Any later host-side change (creating, removing or
	///	enabling a constraint, setHingeMotors) uploads the host copy over them.
	struct b4_GpuGenericConstraint* getConstraintsGpu();
	int getNumConstraints() const;
	void setGravity(const float* grav);

	///	Per-step multiplicative angular damping; 0.99 (the original's hardcoded
	///	value) by default, 1.0 for none.
	void setAngularDamping(float damping);
	float getAngularDamping() const;
	void reset();

	///	Forwards to b4_GpuPgsContactSolverCUDA::setSortContactsForDeterminism.
	void setSortContactsForDeterminism(bool sort);

	///	Batching kernel for the PGS and joint solvers.
	void setBatchingMode(b4_BatchingModeCUDA mode);

	///	Forwards to b4_GpuPgsContactSolverCUDA::setNumIterations.
	void setNumSolverIterations(int numIterations);
	///	The PGS contact solver, for its optional sequential-impulse features (warm starting, split impulse,
	///	linear damping); see b4_GpuPgsContactSolverCUDA::Options.
	class b4_GpuPgsContactSolverCUDA* getPgsContactSolver();
	int getNumSolverIterations() const;

	///	Replay the solve + integrate tail of a step from a CUDA graph rather than
	///	launching its ~200 kernels one at a time.
	///
	///	Needs the pipeline, narrowphase and broadphase to share a *non-default*
	///	stream: the legacy default stream cannot be captured, and with stream 0
	///	this silently stays off. Off by default.
	void setUseCudaGraph(bool useGraph);
	bool getUseCudaGraph() const;
	unsigned long long getSoftJointPreparationCount() const;
	///	The warm starts the next step reads - the contact solver's manifold cache, the soft joints' accumulated
	///	impulses, the joints' device state (broken, motor targets) - on the host, and given to a pipeline of the same
	///	scene, on another device or engine, before its next step (World.to; b4_SolverWarmStateCUDA.h). The soft
	///	joints' go to their batches when its next step makes them. Both wait for the stream.
	void exportWarmState(struct b4_SolverWarmStateCUDA& state);
	void importWarmState(const struct b4_SolverWarmStateCUDA& state);

	///	How many times the region was captured, how many times an executable graph
	///	had to be built from scratch (topology changed), and how many times it fell
	///	back to plain launches. In steady state only `captures` should be growing.
	void getCudaGraphStats(unsigned long long& captures, unsigned long long& instantiations,
						   unsigned long long& fallbacks, unsigned long long& replays) const;

private:
	unsigned long long solveGraphKey(float deltaTime) const;
	///	The step after the counts' setup: the stages.
	void stepStages(float deltaTime);
	///	stepStages captured into a CUDA graph, and launched.
	void captureStep(float deltaTime);
	///	Uploads the articulations' tables when they changed; false if there are none.
	bool prepareArticulations();

public:
	///	Forwards to b4_GpuPgsContactSolverCUDA::setBatchCellSize - the edge length
	///	of the solver's spatial cells, which is what sets its parallelism.
	void setSolverGridDimensions(int x, int y, int z);
	///	Independent sets of bodies the manifold model solves at once, a block each, instead of by spatial cells:
	///	one group per body (count: getNumBodies(), or 0 to turn it off), dynamic bodies' in [0, 65535], static
	///	bodies' -1 allowed. Robots' link bodies need one too, one group per robot: the group of what it touches
	///	(the robot's own manifolds are still solved by the robot's pass, by its colour). Throws if a dynamic joint
	///	crosses groups, if a robot's links are in two, or - with the pair filter's worlds set
	///	(b4_GpuArticulationsCUDA::setBodyWorlds) - if two dynamic bodies the filter lets touch are in two (checked
	///	again in each step after the filter changes). Without worlds the groups promise that bodies of different
	///	groups never touch; a manifold across groups asserts on the device.
	void setSolverGroups(const int* groups, int count);
	///	setSolverGroups with a group per pair-filter world: each world's dynamic bodies (robots' links included)
	///	one group, the worlds numbered in order; static bodies none. Throws if a dynamic body is in all worlds (-1).
	void setSolverGroupsFromWorlds();
	int getNumSolverGroups() const;
	///	Contact records of the caller's (b4_Contact4, at most capacity, the first *countGpu of them, read on the
	///	device) solved with the narrowphase's in every stepSimulation, as if it had found them: put after its
	///	contacts in a buffer of the pipeline's, with the count on the device, then sorted and solved with
	///	them by manifold PGS (with reduction) or primal Newton (all points). The records and the count are read
	///	when the step runs on the stream: write them in it before each step. nullptr (or capacity 0) removes them.
	///	The stage API (solveAndIntegrate) takes contacts of its own instead and ignores these.
	void setExternalContacts(const b4_Contact4* contacts, int capacity, const int* countGpu);
	b4_cuInt4 getSolverGridDimensions() const;
	void setBatchCellSize(float cellSize);
	float getBatchCellSize() const;
	void validateSolverGroupJoint(int bodyA, int bodyB) const;
	void validateSolverGroups() const;

	///	The solvers batch contacts by spatial cell, and cells of one colour are only
	///	guaranteed to share no body when every dynamic body is smaller than a cell;
	///	a larger one lets two contacts on it be solved at once, a race that tears
	///	stacks and arches apart. Returns the longest side of the largest dynamic
	///	body's shape (its local AABB), from the host copies of the bodies, and its
	///	index in `bodyIndex` (-1 when there are no dynamic bodies).
	float getLargestDynamicBodyExtent(int* bodyIndex = 0) const;

	int createPoint2PointConstraint(int bodyA, int bodyB, const float* pivotInA, const float* pivotInB,
									float breakingThreshold);
	int createFixedConstraint(int bodyA, int bodyB, const float* pivotInA, const float* pivotInB,
							  const float* relTargetAB, float breakingThreshold);
	// Prismatic rail in A's frame. Target displacement is dot(pivotB-pivotA, axisA).
	// Preserves the initial relative orientation; no hard travel stops.
	int createSliderConstraint(int bodyA, int bodyB, const float* pivotInA,
		const float* pivotInB, const float* axisInA, float breakingThreshold);
	bool setSliderMotors(int count, const int* uids, const float* positions,
		const float* velocities, float gain, float maxForce, bool enabled = true);
	int createHingeConstraint(int bodyA, int bodyB, const float* pivotInA, const float* pivotInB,
							  const float* axisInA, const float* axisInB, float breakingThreshold);
	///	Moves an existing point-to-point constraint's pivot on body B.
	///
	///	Mouse picking needs the anchor to follow the cursor, and the only way to do
	///	that with the existing API is to destroy and recreate the constraint - which
	///	is what GpuRigidBodyDemo does, and which calls recomputeBatches() and
	///	re-uploads every constraint each time the mouse moves. The constraint *set*
	///	does not change when only a pivot moves, so row allocations and offsets
	///	remain valid; this updates the one constraint in place instead.
	///
	///	Returns false if no constraint with that uid exists.
	bool setConstraintPivotB(int uid, const float* pivotInB);
	///	Built-in constraint-based mouse picking: casts a ray, creates a point-to-point constraint
	///	between the hit dynamic body and `anchorBody` (or the first static body when < 0), moves
	///	pivot B in place during drag without rebuilding batches, and removes it on stopPick().
	///	Returns hit distance (> 0) on hit, or -1.f on miss.
	float startPick(const float* rayOrigin, const float* rayDir, float maxDist = 2000.f, int anchorBody = -1);
	bool dragPick(const float* rayOrigin, const float* rayDir, float hitDist);
	void stopPick();
	bool getPickSegment(float* worldPointA, float* worldTarget, bool waitForCompletion = true) const;
	int getPickedBody() const;
	///	A spring on a point joint (stiffness N/m, damping N*s/m; stiffness 0: the hard joint again), in every pass, its
	///	frequency and damping ratio those of the bodies' reduced mass. A PGS joint: one without a solver is assigned to
	///	PGS (a DVI one is refused), so it is solved under every world solver - by the soft step with PGS manifold
	///	contacts, by the classic joint rows (a soft row each) under DVI and Primal Newton, coupled through the sweeps.
	bool setPointJointSpring(int uid, float stiffness, float damping);
	///	A PGS joint's own softness in the soft step's push pass, in place of the world's joint_hertz and
	///	joint_damping_ratio (capped at a quarter of the sub-step rate as they are); hertz 0 restores the world's.
	bool setJointSoftness(int uid, float hertz, float dampingRatio);
	///	Angular dissipation of a PGS point joint: viscous damping (N*m*s/rad) and
	///	Coulomb friction torque (N*m) on the bodies' relative rotation.
	bool setJointDissipation(int uid, float damping, float friction);
	///	A rigid distance (restLength) between the bodies' centres: createSoftDistanceConstraint's joint without a spring
	///	or limits (that for anchors, limits and springs), assigned to PGS so that every world solver solves it (the soft
	///	step with PGS manifold contacts, the classic joint rows under DVI and Primal Newton).
	int createDistanceConstraint(int bodyA, int bodyB, float restLength, float breakingThreshold);
	int createSoftDistanceConstraint(int bodyA, int bodyB, const float* pivotInA, const float* pivotInB,
									 float restLength, float minLength, float maxLength, bool enableLimit,
									 float springHertz, float springDampingRatio, float breakingThreshold);
	int createD6Constraint(int bodyA, int bodyB, const float* pivotInA, const float* pivotInB,
						   const float* frameInA, unsigned int dofMask, float breakingThreshold);
	int createMotionLockConstraint(int bodyA, int bodyB, const float* pivotInA, const float* pivotInB,
								   const float* frameInA, unsigned int lockMask, float breakingThreshold);
	int createMotorConstraint(int bodyA, int bodyB, const float* pivotInA, const float* pivotInB,
							  float linearHertz, float linearDampingRatio, float maxForce,
							  float angularHertz, float angularDampingRatio, float maxTorque,
							  float breakingThreshold);
	int createWheelConstraint(int bodyA, int bodyB, const float* pivotInA, const float* pivotInB,
							  const float* frameInA, const float* suspAxisA, const float* spinAxisB,
							  float lowerLimit, float upperLimit, float springHertz, float springDampingRatio,
							  float breakingThreshold);

	bool setHingeLimits(int uid, float lowerAngle, float upperAngle, bool enabled = true);
	bool setHingeSpring(int uid, float hertz, float dampingRatio, float targetAngle = 0.f, bool enabled = true);
	bool setSliderLimits(int uid, float lowerTranslation, float upperTranslation, bool enabled = true);
	bool setSliderSpring(int uid, float hertz, float dampingRatio, float targetTranslation = 0.f, bool enabled = true);
	bool setSphericalLimits(int uid, const float* axisInA, const float* axisInB, float swingConeAngle,
							float twistLower, float twistUpper, bool enabled = true);
	bool setSphericalSpring(int uid, float hertz, float dampingRatio, bool enabled = true);
	bool setSphericalMotor(int uid, const float* targetAngVelLocal, float maxTorque, bool enabled = true);
	int createParallelConstraint(int bodyA, int bodyB, const float* relTargetAB, float hertz, float dampingRatio,
								 float maxTorque, float breakingThreshold);
	bool setParallelTarget(int uid, const float* relTargetAB);
	///	Box3D-style parallel joint: keeps frame Z of A and B parallel (rotations about frameInA X and Y locked, twist
	///	about Z free), soft (hertz > 0) or rigid (hertz == 0), torque-limited when maxTorque > 0. relTargetAB is the
	///	B-relative-to-A rotation at which the frames line up (frameA.q * conj(frameB.q)).
	int createParallelAxisConstraint(int bodyA, int bodyB, const float* frameInA, const float* relTargetAB, float hertz,
									 float dampingRatio, float maxTorque, float breakingThreshold);
	bool setWheelMotor(int uid, float targetSpeed, float maxTorque, bool enabled = true);
	bool setMotorTarget(int uid, const float* pivotInA, const float* relTargetAB);

	///	Turns a constraint off (or back on) in place: one element uploaded, no
	///	topology rebuild and no reallocation, unlike removeConstraintByUid. Cheap
	///	enough to flip every frame.
	bool setConstraintEnabled(int uid, bool enabled);
	bool setHingeMotors(int count, const int* uids, const float* positions,
	                    const float* velocities, float positionGain, float maxTorque, bool enabled);

	void removeConstraintByUid(int uid);

	void addConstraint(class b4_TypedConstraint* constraint);
	void removeConstraint(b4_TypedConstraint* constraint);

	void castRays(const b4_AlignedObjectArray<b4_RayInfo>& rays, b4_AlignedObjectArray<b4_RayHit>& hitResults);

	///	castRays with the rays and hits already on the device; see
	///	b4_GpuRaycastCUDA::castRaysDevice.
	void castRaysDevice(b4_RayInfo* raysGpu, b4_RayHit* hitResultsGpu, int numRays);

	///	castRays / castRaysDevice with options (b4_RayCastOptions): a collision mask, environment and ignored body per
	///	ray or for all of them, any-hit rays, the method. Bodies are filtered by their properties (collision group;
	///	disabled and deleted bodies are skipped; sensors too with B4_QUERY_FLAG_SKIP_SENSORS) and environments (setBodyEnvironments). Without options the
	///	same filter applies with the defaults. With options.m_filters, castRays takes them in host memory and
	///	castRaysDevice in device memory. castRaysDevice reads nothing back, so with a valid raycast BVH (no step since
	///	the last cast) it can be captured into a CUDA graph.
	void castRays(const b4_AlignedObjectArray<b4_RayInfo>& rays, b4_AlignedObjectArray<b4_RayHit>& hitResults,
				  const b4_RayCastOptions& options);
	void castRaysDevice(b4_RayInfo* raysGpu, b4_RayHit* hitResultsGpu, int numRays, const b4_RayCastOptions& options);

	///	Before a batched query (rays, shape casts, overlaps): the broadphase AABBs from the bodies' current poses, if a
	///	step has run since they were computed - a step computes them before it integrates, so after it they lag the
	///	bodies by a step's motion. Invalidates the raycast BVH when it recomputes them. castRays and castRaysDevice
	///	call it first.
	void refreshQueryAabbs();

	///	Batched shape casts and overlaps (query/shape_query_types.h): each query walks the raycast PLBVH once, as a ray
	///	does, with the rays' filter (options.m_filter, or one per query in options.m_filters) and the host
	///	b4_SpatialQuery's exact tests, so both give the same answers. Casts: the first body along each translation
	///	(ties to the lowest body index). Overlaps: up to maxHitsPerShape overlapping bodies per shape in ascending order
	///	(hitBodies, maxHitsPerShape slots per shape) and how many overlap it (hitCounts; may exceed maxHitsPerShape). The
	///	plain forms take and return host arrays; the *Device forms device arrays and read nothing back. They call
	///	refreshQueryAabbs first.
	void castShapes(const b4_BatchShapeCast* casts, int numCasts, b4_BatchShapeCastHit* results,
					const b4_BatchShapeQueryOptions& options = b4_BatchShapeQueryOptions());
	void castShapesDevice(const b4_BatchShapeCast* castsGpu, b4_BatchShapeCastHit* resultsGpu, int numCasts,
						  const b4_BatchShapeQueryOptions& options = b4_BatchShapeQueryOptions());
	void overlapShapes(const b4_BatchShape* shapes, int numShapes, int maxHitsPerShape, int* hitBodies, int* hitCounts,
					   const b4_BatchShapeQueryOptions& options = b4_BatchShapeQueryOptions());
	void overlapShapesDevice(const b4_BatchShape* shapesGpu, int numShapes, int maxHitsPerShape, int* hitBodiesGpu,
							 int* hitCountsGpu, const b4_BatchShapeQueryOptions& options = b4_BatchShapeQueryOptions());

	///	Each body's environment, for queries that filter by one (b4_QueryFilter::m_envId; -1: shared by all
	///	environments, as terrain is). envIds[i] for body i < count; bodies past count, and bodies added later, are -1.
	///	count 0 clears them.
	void setBodyEnvironments(const int* envIds, int count);
	void setBodyEnvironment(int bodyIndex, int envId);
	///	The environments on the device, one per body, or nullptr if none was set; *count (optional): how many.
	const int* getBodyEnvironmentsGpu(int* count = nullptr);

	// --- Per-body simulation properties, collision filtering, sensors & contact events ---
	//
	//	All arrays are allocated lazily on first use: scenes that do not call these setters
	//	incur zero memory or runtime overhead.
	void setBodyKinematic(int bodyIndex, bool isKinematic);
	void setBodyKinematicVelocity(int bodyIndex, const float linVel[3], const float angVel[3]);
	void setBodyRollingResistance(int bodyIndex, float rollingResistance);
	/// Set directional (anisotropic) friction in Manifold PGS (ignored by Primal Newton / DVI / legacy PGS).
	/// axis: body-local low-friction direction ({0,0,0} restores isotropic friction).
	/// scaleAlong: friction along axis relative to across-axis friction (clamped >= 1e-3f).
	void setBodyAnisotropicFriction(int bodyIndex, const float axis[3], float scaleAlong);
	void setBodyTangentVelocity(int bodyIndex, const float tangentVel[3]);
	void setBodyGravityFactor(int bodyIndex, float gravityFactor);
	void setBodyDamping(int bodyIndex, float linearDamping, float angularDamping);
	void setBodyAllowedDofs(int bodyIndex, unsigned int allowedDofsMask);
	void setBodyCollisionFilter(int bodyIndex, unsigned int group, unsigned int mask);
	void setBodySensor(int bodyIndex, bool isSensor);
	void setBodyEnabled(int bodyIndex, bool enabled);
	void addCollisionFilterPair(int bodyA, int bodyB);
	void clearCollisionFilterPairs();
	void setEnableContactEvents(bool enable, float hitSpeedThreshold = 1.0f);
	const b4_BodyProperties* getBodyPropertiesGpu();

	int getSensorOverlaps(b4_Array<b4_ContactEvent>& outEvents) const;
	int getContactBeginEvents(b4_Array<b4_ContactEvent>& outEvents) const;
	int getContactPersistEvents(b4_Array<b4_ContactEvent>& outEvents) const;
	int getContactEndEvents(b4_Array<b4_ContactEvent>& outEvents) const;
	int getContactHitEvents(b4_Array<b4_ContactEvent>& outEvents) const;

	// --- Madrona-inspired GPU-friendly dynamic spawn/remove, motion-type switch & batched mutations ---
	b4_BodyHandle createBodyHandle(float mass, const float* position, const float* orientation, int collidableIndex,
								   int userIndex = -1);
	bool removeBody(int bodyIndex);
	bool removeBodyHandle(b4_BodyHandle handle);
	bool isBodyValid(b4_BodyHandle handle) const;
	void setBodyMotionType(int bodyIndex, b4_BodyMotionType motionType, float massIfDynamic = -1.f);
	void setBodyShape(int bodyIndex, int newCollidableIndex);
	void queueBodyMutation(const b4_BodyMutationCmd& cmd);
	void flushBodyMutations();

	// --- Per-body state writes (one body's host copy + a single small host->device copy, no full re-upload) ---
	//	For hosts that change a few bodies between steps (SetLinearVelocity, teleports). Pose writes also refresh the
	//	body's world inverse inertia and invalidate the raycast BVH.
	void setBodyVelocity(int bodyIndex, const float* linVel, const float* angVel);
	///	The body-frame pose (null: keep that part).
	void setBodyPose(int bodyIndex, const float* position, const float* orientation);
	///	A dynamic body's mass properties, e.g. from a URDF <inertial> or an MJCF body, in place of the shapes': mass,
	///	inertia about the center of mass (row-major, in the body frame; products of inertia allowed) and, optionally,
	///	the center of mass in the body frame (null: keep the current one). The body keeps its body-frame pose. With
	///	center of mass offsets off, the inertia is shifted to the body origin instead. False for a static or kinematic
	///	body, a non-positive mass or a singular inertia.
	bool setBodyMassProperties(int bodyIndex, float mass, const float* inertia, const float* center = nullptr);

	// --- center of mass offsets ---------------------------------------------------------------------------------
	//
	//	As in PhysX, Jolt, Box3D and MuJoCo, a body is posed in its body frame (where its shapes and joints attach)
	//	and simulated at its center of mass: registerPhysicsInstance, setBodyPose, getBodyPose and joint pivots and
	//	frames use the body frame; the body buffers (getBodiesGpu, getBodiesCpu after a read-back) hold the center of
	//	mass's pose and its linear velocity. A body's center of mass is its shapes' exact one (geometry/
	//	mass_properties.h), or setBodyMassProperties's; centered shapes (spheres, capsules, boxes, centered hulls),
	//	static bodies and robot links keep it at their origin, so their buffers hold their body frame as before.
	//	Off-center collidables are re-centered once (a cached copy: hull vertices and compound children moved, a
	//	sphere or capsule a one-child compound), so the solvers and collision kernels are unchanged.

	///	Off (or the environment's B4_COM_OFFSET=0): every body's origin is its center of mass, as before, and code
	///	that writes the body buffers directly keeps working. Set before registering bodies.
	void setCenterOfMassOffsets(bool enabled);
	///	Bodies registered with an off-center shape are re-centered by the next step (or computeAabbs); this does it
	///	now (to read their centers or buffers before stepping). Robot links stay centered, and a body stays at its
	///	origin (inertia about it) when the narrowphase has no room for the re-centered copy of its collidable.
	void applyCenterOfMassOffsets();
	bool getCenterOfMassOffsets() const;
	///	A body's center of mass in its body frame.
	void getBodyLocalCenter(int bodyIndex, float center[3]) const;
	///	A body's body-frame pose from its state as read back (getBodiesCpu after readbackAllBodiesToCpu).
	void getBodyPoseFromState(int bodyIndex, const struct b4_RigidBodyData& state, float position[3],
							  float orientation[4]) const;
	///	A body's body-frame pose now (one body read back when it is on the device).
	void getBodyPose(int bodyIndex, float position[3], float orientation[4]) const;
	///	A body's center of mass in the world.
	void getBodyWorldCenterOfMass(int bodyIndex, float center[3]) const;

	// --- Per-triangle surface tangent velocities (concave conveyor meshes, lazy) ---
	void setBodyTriangleTangentVelocities(int bodyIndex, const b4_Vector3* triTangents, int numTriangles);

	// --- Swept TOI CCD, Sleeping, Restitution Propagation & Large-World Origin Shifting ---
	void setBodyBullet(int bodyIndex, bool isBullet, float ccdMotionThreshold = 0.f);
	void setEnableSleeping(bool enable, float linThreshold = 0.08f, float angThreshold = 0.10f,
						   float timeToSleep = 0.5f);
	bool isSleepingEnabled() const;
	void wakeBody(int bodyIndex);
	int getAwakeBodyCount() const;
	void setEnableRestitutionPropagation(bool enable);
	void setWorldOriginOffset(const double origin[3]);
	void getWorldOriginOffset(double outOrigin[3]) const;
	void shiftWorldOrigin(const double delta[3]);

	// --- Gear / Rack / multi-axis D6 (PEEL) ---
	//	Solved by the soft step (PGS manifold model, the default) only; not routable to DVI.
	///	Gear (PhysX PxGearJoint): couples body A's rotation about axisInA (A's frame) to body B's about axisInB (B's
	///	frame): gearRatio * (wA . axisA) + (wB . axisB) = 0, so gears meshing on parallel, same-direction axes turn
	///	opposite ways, B at gearRatio times A's rate. The angle relation gearRatio*thetaA + thetaB is held at its value
	///	when the joint is first stepped (each sub-step's travel accumulated on the device: no slip over full turns or
	///	with non-integer ratios). The gears' hinges are separate joints. Returns the uid, or -1.
	int createGearConstraint(int bodyA, int bodyB, const float* axisInA, const float* axisInB, float gearRatio,
							 float breakingThreshold);
	///	Rack and pinion (PhysX PxRackAndPinionJoint): pinion A turns about pinionAxisInA, rack B slides along
	///	rackAxisInB: (wA . axisA) = ratio * (vB . rackAxis), ratio in radians per unit of rack travel
	///	(rackAndPinionRatio). As PhysX, the sign follows the layout: negated when (axisA x (anchorB - anchorA)) .
	///	rackAxis < 0 at creation (anchors pinionPivotInA, rackPivotInB), so the rack moves with the pinion's near rim on
	///	either side. Drift-corrected as the gear. Returns the uid, or -1.
	int createRackAndPinionConstraint(int pinionBody, int rackBody, const float* pinionPivotInA,
									  const float* pinionAxisInA, const float* rackPivotInB, const float* rackAxisInB,
									  float ratio, float breakingThreshold);
	///	PhysX's rack-and-pinion ratio, 2 pi nbRackTeeth / (rackLength nbPinionTeeth); 0 for invalid input.
	static float rackAndPinionRatio(unsigned int nbRackTeeth, unsigned int nbPinionTeeth, float rackLength);
	///	A D6's motion per DOF (createD6Constraint), PEEL's / PhysX's convention, in joint frame A (frameInA at
	///	pivotInA; anchor B's offset from anchor A, B's rotation from the rest pose): linear X, Y, Z and twist (about
	///	X): lower == upper locked (at 0), lower > upper free, lower < upper limited to [lower, upper] (bounds beyond
	///	+-1e18 open; a twist range of 2 pi or more free); swing about Y and Z: 0 locked, < 0 free, > 0 limited to
	///	+-swing (both limited: an elliptical cone). Replaces the D6's lock mask (dofMask bits 0-5). The rest pose is the
	///	relative orientation at creation; setMotorTarget's relTargetAB sets another (frameA * frameB^-1 for PhysX-style
	///	frames). Not for wheels. Returns false for an unknown uid, a non-D6 or invalid input.
	bool setD6Limits(int uid, const float* linearLower, const float* linearUpper, float twistLower, float twistUpper,
					 float swingY, float swingZ);

	// --- Angular drives (Jolt's swing-twist / six-DOF motors, PhysX's D6 twist / swing drives) ---
	//	Solved by the soft step only, as the D6 limits. setJointDissipation also takes a D6 (not a motor, wheel or drive):
	//	friction / damping on the bodies' relative spin, as a point joint's.
	///	An angular drive between bodyA and bodyB: a constraint of its own beside the joint that holds them (no DOF
	///	locked). Joint frame A is qA * frameInA (X the twist axis), joint frame B qB * relRestAB^-1 * frameInA; they
	///	coincide at the rest pose relRestAB = qA^-1 * qB (frameA * frameB^-1 for PhysX-style frames; null: the pose at
	///	creation). Off until setAngularDrive. Returns the uid, or -1.
	int createAngularDriveConstraint(int bodyA, int bodyB, const float* frameInA, const float* relRestAB,
									 float breakingThreshold);
	///	setAngularDrive's twist (about joint frame B's X) or swing (about its Y and Z) group, Jolt's EMotorState:
	///	position (a spring of hertz / dampingRatio toward the target rotation), velocity (alone: a rigid row to the target
	///	velocity; with position: the spring's damping toward it), both off: free. Each row's torque <= maxTorque.
	struct b4_AngularDriveGroup
	{
		bool position = false;
		bool velocity = false;
		float hertz = 0.f;
		float dampingRatio = 1.f;
		float maxTorque = 1e30f;
	};
	///	Drives joint frame B's rotation in joint frame A toward targetRotation (x, y, z, w; null: the rest pose) and B's
	///	angular velocity relative to A, in joint frame B's axes, toward targetAngVel (null: 0), as Jolt's swing-twist
	///	motors (rotation error 2 (q^-1 target).xyz about B's axes). False for a uid not from createAngularDriveConstraint.
	bool setAngularDrive(int uid, const float* targetRotation, const float* targetAngVel, const b4_AngularDriveGroup& twist,
						 const b4_AngularDriveGroup& swing);

	struct b4_RigidBodyData* getBodyBuffer();

	int getNumBodies() const;

private:
	void prepareBodyProperties();
	void harvestContactEvents();
	void runSweptCcdPrePass(float deltaTime);
	void updateSleeping(float deltaTime);
};

#endif  //B4_GPU_RIGIDBODY_PIPELINE_CUDA_H
