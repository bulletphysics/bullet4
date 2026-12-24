// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
Articulated bodies in the PGS solver's manifold model: robots in reduced
coordinates colliding with anything in the world through the bodies of their
links. Their dynamics are built in - the articulated body algorithm on the GPU,
see kernels/b4_RobotDynamicsCUDA.h (addRobotModel, addRobotGroup; robots.py) -
or an external engine computes them, such as the baked kernels of Tiny
Differentiable Simulator (addType, addInstance; tds_coupling.py).

The pipeline finds the contacts of the links ("proxies", ordinary bodies with
collision shapes whose poses the robot sets) with its broadphase and
narrowphase, and the manifold model solves them together with all other
contacts, with each robot acting as one body: a contact row on a link moves
the robot's joint velocities through its mass matrix, see
kernels/b4_ArticulationKernelsCUDA.h.

An external engine owns its robots' arrays in device memory and runs its
kernels on the pipeline's stream when called back, in each step of dt with
n sub-steps of h = dt / n:

    BEGIN_STEP            factor and axis at the step's start
    for each sub-step k:
      PREDICT(k)          qd = the unconstrained joint velocities after h
      ... contact passes (warm start, push) change qd ...
      ADVANCE(k)          positions integrated with qd over h; link poses
      ... relax pass changes qd ...
      END_SUBSTEP(k)      qd is final for the sub-step
    END_STEP

so a robot's time step is the sub-step h. Robots with built-in dynamics do the
same in the same places: the articulated body algorithm at the step's start
gives the contact responses and the first sub-step's velocities, and again at
each later sub-step's PREDICT; with setResponseEverySubstep(true) the contact
rows are rebuilt from it there too (more exact for fast robots, slower). Only
the manifold model (the default PGS) supports articulations, and contacts of
robot links have no restitution.

    world bodies:      link proxies are bodies with a positive mass, so the
                       narrowphase treats them as dynamic, but the solver and
                       integrator leave them to the robot
    worlds:            setBodyWorld() puts bodies into worlds; pairs of bodies
                       of different worlds (both >= 0) are not collided
    colouring:         which robots' contacts are solved at the same time
                       (setColouring):
                       FIXED: by the robots' colours - robots of one colour at
                       once, a warp each - so two robots that can touch each
                       other, or the same dynamic body, need different colours
                       (robots in different worlds can share one);
                       DYNAMIC: each step's colours from the robots' contacts
                       (colourRobots in the kernels' header): robots that touch
                       nothing another robot touches share colour 0, so many
                       robots in one world cost no more passes than in many
                       worlds;
                       CELLS: the rigid contacts' scheduling - the solver
                       grid's cells and a greedy colouring of each cell's
                       manifolds (b4_SolverCUDA::sortAndBatch) with a key per
                       robot - a warp per manifold (solveCells)

An external engine's callback runs on the host. With capturable (such as a
native function that only enqueues kernels and copies on the stream, see
tds_coupling.py's NativeProgram) the step's work, the callback's included, is
recorded into the step's CUDA graphs like the rest; the sub-step graph is then
replayed without calling it again, so its launches must not change between
steps.
*/
#ifndef B4_GPU_ARTICULATIONS_CUDA_H
#define B4_GPU_ARTICULATIONS_CUDA_H

#include <cuda_runtime.h>

#include "bullet4/common/array.h"
#include "bullet4/common/hash_map.h"
#include "bullet4/common/span.h"
#include "bullet4/parallel/cuda_array.h"
#include "bullet4/rigidbody/kernels/articulation_kernels_cuda.h"
#include "bullet4/rigidbody/kernels/robot_ik_cuda.h"
#include "bullet4/parallel/async_counts_cuda.h"

struct b4_RigidBodyData;

class b4_GpuArticulationsCUDA
{
public:
	enum Event
	{
		BEGIN_STEP = 0,
		PREDICT,
		ADVANCE,
		END_SUBSTEP,
		END_STEP,
	};
	///	(event, sub-step): run the external engine's kernels on the stream.
	struct Callback
	{
		using FnPtr = void (*)(void* ctx, int event, int substep);
		FnPtr fn;
		void* ctx;
		Callback() : fn(nullptr), ctx(nullptr) {}
		Callback(FnPtr f, void* c) : fn(f), ctx(c) {}
		explicit operator bool() const { return fn != nullptr; }
		void operator()(int event, int substep) const { fn(ctx, event, substep); }
	};

	///	A robot model with built-in dynamics, see kernels/b4_RobotDynamicsCUDA.h:
	///	its bodies in depth-first order, the base first, and its links.
	struct RobotModel
	{
		bool floating = true;
		b4_Array<int> parent;             // per body, -1 for the base
		b4_Array<int> joint;              // per body, robot::JointType (ball joints: one body per axis)
		b4_Array<float> rotation;         // 4 per body: the joint frame in the parent's frame (quaternion)
		b4_Array<float> translation;      // 3 per body
		b4_Array<float> axis;             // 3 per body, in the body's frame
		b4_Array<float> armature;         // per body
		b4_Array<float> effortLimit;      // per body, < 0 for none
		b4_Array<float> lowerLimit;       // per body, the joint's range (lower > upper: none), or empty
		b4_Array<float> upperLimit;       // per body, or empty
		b4_Array<float> topSpeed;         // per body, the motor's top speed (<= 0: none), or empty
		b4_Array<float> damping;          // per body, the joint's passive damping (not limited), or empty
		b4_Array<int> coupled;            // per body, the body whose joint this one's follows (0: none), or empty
		b4_Array<float> couplingStiffness;  // per body, of the coupling's spring, or empty
		b4_Array<float> couplingDamping;    // per body, of its damper, or empty
		b4_Array<float> couplingMultiplier;  // per body, the follower's position per the partner's (1), or empty
		b4_Array<float> couplingOffset;      // per body, added to it (0), or empty
		b4_Array<int> couplingConstraint;    // per body, 1: the coupling is a constraint (a mimic joint, both joints
		                                     // feel it; stiffness <= 0 rigid), 0: a spring on the follower; or empty
		b4_Array<float> mass;             // per body
		b4_Array<float> com;              // 3 per body, in the body's frame
		b4_Array<float> inertia;          // 6 per body about the centre of mass: xx, yy, zz, xy, xz, yz
		b4_Array<int> linkBody;           // per link
		b4_Array<float> linkRotation;     // 4 per link, in its body's frame
		b4_Array<float> linkTranslation;  // 3 per link
		//	loop closures (kernels/b4_RobotDynamicsCUDA.h, robot::Loop): joints between two links that the tree
		//	does not have, each solved as rows of the robot's contact solve
		b4_Array<int> loopLinks;     // 2 per loop: link A, link B (different links)
		b4_Array<float> loopFrames;  // 12 per loop: anchor in A's frame, anchor in B's, axis in A's, axis in B's
		b4_Array<int> loopRows;      // per loop: 5 a hinge (the anchors meet, the axes align), 3 a point joint (the
		                             // anchors meet), 2 a hinge of a planar linkage (the anchors meet in the plane
		                             // across the axis, which the linkage's parallel joints already keep)
		//	pairs of links (2 ints each) that never collide with each other, even with self-collision (as the
		//	links joined by a loop, which are always left out)
		b4_Array<int> excludedLinkPairs;
		float basePosition[3] = {0.f, 0.f, 0.f};  // of a fixed base, in the robot's frame
		float baseRotation[4] = {0.f, 0.f, 0.f, 1.f};
		float gravityScale = 1.f;  // of the robot's weight, 0: gravity compensated
		float stopErp = 0.f;        // the joints' stops: 0 the default ones, > 0 their ERP (b4_RobotDynamicsCUDA.h)
		float stopCfm = 0.f;        // and their CFM, in (0, 1)
		float stopTolerance = 0.f;  // how close to an end a joint moving or pushed into it is held
		bool stopSplit = false;     // split stops: a stop's pull back toward an end moves only positions
		bool speedStop = false;     // the robots' max_speed as speed stops (constraints), not motors' top speeds
		bool pdClampImplicit = false;  // a PD clamped at its effort limit keeps its implicit term (robot::Model)
	};
	///	The arrays of a group of robots, (count, per robot) each.
	enum RobotArray
	{
		ROBOT_Q = 0,
		ROBOT_QD,
		ROBOT_QDD,
		ROBOT_CONTROL,
		ROBOT_AXIS,
		ROBOT_LINKS,
		ROBOT_BODIES,
		ROBOT_RESPONSE,
		ROBOT_STOPS,
		ROBOT_PUSH,
		ROBOT_MASS_SCALE,
		ROBOT_MAX_SPEED,
		ROBOT_TARGET_VELOCITY,
		ROBOT_COUPLING,
		ROBOT_LOOP,
		kNumRobotArrays
	};

	explicit b4_GpuArticulationsCUDA(cudaStream_t stream);
	~b4_GpuArticulationsCUDA();

	b4_GpuArticulationsCUDA(const b4_GpuArticulationsCUDA&) = delete;
	b4_GpuArticulationsCUDA& operator=(const b4_GpuArticulationsCUDA&) = delete;

	///	A kind of robot with numDofs degrees of freedom: parent[i] of each (-1 for
	///	none, parents before children), factorIndex[i] (the offset of D(i) in its
	///	factor array, followed by L(i, j) of the ancestors j), and for each link
	///	(the base first) the degrees of freedom that move it, ancestors first.
	///	Returns its index.
	int addType(b4_Span<const int> parent, b4_Span<const int> factorIndex,
				const b4_Array<b4_Array<int> >& linkDofs,
				int maxChain = b4_cuda::articulation::kMaxChain);

	///	A robot of a type, with its arrays (see the kernels' header) at the given
	///	device addresses, stride elements apart; linkBodies[l] is the pipeline
	///	body of each link, -1 for links without collision shapes. Returns its
	///	index.
	int addInstance(int type, float* qd, const float* factor, const float* axis, const float* links, int stride,
					b4_Span<const int> linkBodies, int colour, const float origin[3]);
	void setInstanceArrays(int instance, float* qd, const float* factor, const float* axis, const float* links,
						   int stride);
	void setInstanceOrigin(int instance, const float origin[3]);
	///	An external engine's robot's positions (element k at q[k * stride], the instance's stride), for its type's
	///	limit rows (setTypeLimits).
	void setInstancePositions(int instance, const float* q);
	///	Joint limits of a type, as rows of the contact solve (with setLimitRows on): the limited degrees of freedom,
	///	each one's coordinate in its robots' positions (setInstancePositions), and its lower and upper ends. For a
	///	type of an external engine's robots whose engine does not limit their joints itself.
	void setTypeLimits(int type, b4_Span<const int> dofs, b4_Span<const int> positionIndex,
					   b4_Span<const float> lower, b4_Span<const float> upper);
	///	Joint limits as rows (setTypeLimits): on (the default: a type's limits are rows once set) or off; active
	///	within gap of an end, a violation pushed out at erp per sub-step (Baumgarte, as Newton's Steel's limit rows),
	///	solved with each robot's contacts.
	void setLimitRows(bool on, float gap, float erp);
	///	The limit rows' responses for this step (each robot's factor solved for each of its limits).
	void buildLimitRows(cudaStream_t stream);
	void setInstanceColour(int instance, int colour);

	///	Returns the model's index.
	int addRobotModel(const RobotModel& model);
	///	count robots of a model with their arrays (q: the base at the robot frame's
	///	origin, all else zero): linkBodies (count x links) are the bodies of their
	///	links or -1, colours (count, or empty for 0) and origins (3 per robot)
	///	as addInstance's. Returns the group's index.
	int addRobotGroup(int model, int count, b4_Span<const int> linkBodies, b4_Span<const int> colours,
					  b4_Span<const float> origins);
	int getNumRobotGroups() const { return (int)m_groups.size(); }
	int getRobotGroupSize(int group) const;
	int getRobotGroupModel(int group) const;
	///	The instance (addInstance's index) of the group's first robot; the others follow.
	int getRobotGroupFirstInstance(int group) const;
	///	Per pipeline body its (instance, link), or (-1, -1) for bodies that are no robot's link (device), and the count.
	const void* getBodyLinksGpu() const { return m_bodyLinksGpu.getDeviceBuffer(); }
	int getNumBodyLinks() const { return m_bodyLinksGpu.size(); }
	///	A group's array in device memory, and its floats per robot.
	float* getRobotArray(int group, int array, int* perRobot = nullptr) const;
	///	The model's numbers: bodies, links, degrees of freedom, floating.
	void getRobotModelInfo(int model, int* numBodies, int* numLinks, int* numDofs, bool* floating) const;
	///	Floats of q of a robot model's robots (its ball joints take four each).
	int getRobotModelPositions(int model) const;
	///	A group plays a trajectory (see kernels/b4_RobotDynamicsCUDA.h): a table of
	///	numRows rows of joints.size() columns, column k the control channel
	///	channels[k] (0 target, 1 kp, 2 kd, 3 torque, 4 target velocity) of joints[k]; row r at time
	///	startTime + r rowDt of the robots' clock, looping from loopStart (< 0: none).
	///	The table one for all the group's robots, or one per robot (count tables of
	///	numRows rows, robot i's the i-th); startTimes one for all, or one per robot.
	void setRobotTrajectory(int group, b4_Span<const float> table, int numRows, b4_Span<const int> joints,
							b4_Span<const int> channels, float rowDt, b4_Span<const float> startTimes,
							float loopStart);
	///	Replaces the tables (and start times: one for all, or one each) of some
	///	robots of a group playing a table per robot (the same rows and columns), in
	///	place: the other robots play on, nothing is rebuilt.
	void updateRobotTrajectory(int group, b4_Span<const int> copies, b4_Span<const float> tables,
							   b4_Span<const float> startTimes);
	void clearRobotTrajectory(int group);
	///	The robots' clock: the sum of the steps' dt (also on the device).
	double getRobotTime() const { return m_time; }

	///	Holds a point of a link of a robot (local: in the link's frame) at a target in
	///	the world: a soft point to point constraint (hertz, dampingRatio, at most
	///	maxForce N), solved with the robot's contacts - picking with the mouse. One at a
	///	time; setting it again moves the target.
	void setRobotPick(int group, int copy, int link, const float local[3], const float target[3], float maxForce,
					  float hertz = 30.f, float dampingRatio = 1.f);
	void clearRobotPick();
	///	Whether the contact passes have rows to solve without any contact (the pick, coupling constraints), so that
	///	the solver runs them in a step without contacts too.
	bool solvesWithoutContacts() const { return m_pick.instance >= 0 || m_haveCouplings || (m_limitRowsOn && m_limitRows.size()); }
	void setRobotTime(double time);
	///	World.to's warm starts (b4_SolverWarmStateCUDA.h): the robots' clock as the device has it - a float sum of
	///	the steps, which getRobotTime, a double, does not give back exactly - with the host's, and the pick's
	///	accumulated impulse. Both wait for the stream.
	void exportWarmState(struct b4_SolverWarmStateCUDA& state) const;
	void importWarmState(const struct b4_SolverWarmStateCUDA& state);
	///	Rebuild the robots' contact rows at every sub-step (default: once per step).
	void setResponseEverySubstep(bool every) { m_responseEverySubstep = every; }
	bool getResponseEverySubstep() const { return m_responseEverySubstep; }
	///	With setResponseEverySubstep(true): also rebuild them after the sub-step's integration, before its relax
	///	pass (default false), so that every contact pass solves with the responses of the configuration it acts on.
	///	A pass with another configuration's rows does not take the joint velocities' kinetic energy as it is now: a
	///	long chain in heavy sliding contact (PEEL's capsule chain draped over an edge under a 100 kg box) then gains
	///	energy every sub-step. Costs a second articulated body pass and row build per sub-step. Both options rebuild
	///	an external engine's robots' rows from the factor and axes it last wrote: the engine has to recompute them in
	///	its PREDICT and ADVANCE callbacks (after integrating) too, or its rows stay those of the step's start.
	void setResponseBeforeRelax(bool before) { m_responseBeforeRelax = before; }
	bool getResponseBeforeRelax() const { return m_responseBeforeRelax; }
	///	Runs the articulated body algorithm on all robots with built-in dynamics
	///	without stepping: qdd, axis, links and the responses (for tests).
	void computeRobotDynamics(float h, const float gravity[3]);
	///	The response w (numDofs floats, host) of a robot instance with built-in
	///	dynamics to a unit impulse on a link along direction at point (robot frame),
	///	or with twist an angular impulse, after computeRobotDynamics (for tests).
	void robotResponse(int instance, int link, const float direction[3], const float point[3], bool twist,
					   float* out);

	///	Inverse kinematics of robots of a group on the device (kernels/b4_RobotIkCUDA.h: Tiny Differentiable
	///	Simulator's TinyInverseKinematics): for each of copies, numTargets targets, their positions and
	///	rotations in the world (the copy's origin is taken off here). seeds, references, lower and upper:
	///	numJoints floats per copy, or null. Waits for the solutions (numJoints per copy) and results (4 per
	///	copy: iterations, status, residual, rows) when q or results is given; writeTargets makes the solutions
	///	the robots' PD targets on the device (with neither, nothing waits).
	void solveRobotIk(int group, b4_Span<const int> copies, int numTargets,
					  b4_Span<const b4_cuda::robot::IkTarget> targets, const float* seeds,
					  const float* references, const float* lower, const float* upper,
					  const b4_cuda::robot::IkSettings& settings, bool writeTargets, float* q, float* results);
	///	Whether the tables are on the device (the pipeline uploads them before a step or a sync).
	bool uploaded() const { return !m_dirty; }

	void getInstanceOrigin(int instance, float origin[3]) const;

	int getNumTypes() const { return (int)m_types.size(); }
	int getNumInstances() const { return (int)m_instances.size(); }
	int getNumProxies() const { return (int)m_proxies.size(); }
	int getNumColours() const { return m_numColours; }
	bool empty() const { return m_instances.empty(); }

	///	World of a body for the pair filter, -1 (the default) for all worlds.
	void setBodyWorld(int body, int world);
	void setBodyWorlds(const int* worlds, int count);
	//	Each body's world on the device (numBodies ints, -1: none), as upload() last left it; nullptr while none is
	//	set. And how many worlds there are (the largest + 1, at least 1).
	const int* getBodyWorldsGpu();
	int getNumBodyWorlds() const;
	///	Collision filters of the bodies, as MuJoCo's contype and conaffinity: two bodies collide when
	///	(contype_a & conaffinity_b) | (contype_b & conaffinity_a) is not 0 (and their worlds do). count 0: none.
	void setBodyCollisionFilters(const int* contype, const int* conaffinity, int count);
	const b4_cuInt2* getBodyFiltersGpu() const
	{
		return m_haveFilters && m_bodyFiltersGpu.size() > 0 ? m_bodyFiltersGpu.getDeviceBuffer() : nullptr;
	}
	///	Contacts between the links of one robot of which neither is an ancestor of
	///	the other (different branches of the tree), off by default.
	void setSelfCollision(bool selfCollision)
	{
		m_dirty = m_dirty || selfCollision != m_selfCollision;  // (a new version: the robots' pairs change)
		m_selfCollision = selfCollision;
	}
	bool getSelfCollision() const { return m_selfCollision; }
	///	Which of a robot's own link pairs self-collision leaves out: false (the default) a link and all its
	///	ancestors, as Bullet's URDF_USE_SELF_COLLISION_EXCLUDE_ALL_PARENTS (robots' shapes often overlap a few
	///	joints up the chain); true only a link and its nearest ancestor with collision shapes, as MuJoCo's rule
	///	(parent and child bodies), for a model converted from MJCF, whose bodies of several hinges are chains of
	///	links without shapes. Links fixed to each other, loops and excluded pairs never collide either way. A type
	///	takes the rule in effect when its first robot is added (which links have bodies says which have shapes).
	void setSelfCollisionParentOnly(bool parentOnly) { m_selfCollisionParentOnly = parentOnly; }
	bool getSelfCollisionParentOnly() const { return m_selfCollisionParentOnly; }
	///	The friction of contacts between two links of one robot, as a factor of the coefficient their bodies give
	///	(1, the default); 0: frictionless, as MuJoCo's humanoid, whose body geoms have condim 1 (a contact's condim
	///	is the larger of its geoms', so the links' contacts with the floor, condim 3, keep their friction).
	void setSelfCollisionFriction(float factor)
	{
		m_dirty = m_dirty || factor != m_selfCollisionFriction;  // (the tables change)
		m_selfCollisionFriction = factor;
	}
	float getSelfCollisionFriction() const { return m_selfCollisionFriction; }
	///	The pair filter on the host, for checks against it (the pipeline's solver groups): each body's world (-1, and
	///	bodies past the array: all worlds), the collision filters (contype, conaffinity; empty: none, and bodies past
	///	them collide with all) and the robots' link bodies. getPairFilterVersion changes whenever any of them does.
	const b4_Array<int>& getBodyWorldsHost() const { return m_bodyWorlds; }
	const b4_Array<b4_cuInt2>& getBodyFiltersHost() const { return m_bodyFilters; }
	const b4_Array<b4_cuda::articulation::Proxy>& getProxies() const { return m_proxies; }
	unsigned getPairFilterVersion() const { return m_pairFilterVersion; }

	///	capturable: the callback only enqueues work on the stream, the same in every
	///	step (see above).
	void setCallback(const Callback& callback, bool capturable = false)
	{
		m_callback = callback;
		m_callbackCapturable = capturable;
		++m_callbackVersion;
	}

	///	How the robots' contacts are scheduled (see above).
	enum Colouring
	{
		COLOURING_FIXED = 0,
		COLOURING_DYNAMIC = 1,
		COLOURING_CELLS = 2,
	};
	void setColouring(int colouring);
	///	Solve each robot's manifolds in an order of body and child-shape indices (canonical) instead of the order
	///	the solver's cell batching left them in, so a robot's contact solve does not depend on where it stands
	///	relative to the cells. Off by default (the behaviour is unchanged); needs the batched contacts in
	///	prepareContacts and fewer than 2^18 instances, else the owner order alone is used.
	void setCanonicalOrder(bool canonical) { m_canonicalOrder = canonical; }
	bool getCanonicalOrder() const { return m_canonicalOrder; }
	int getColouring() const { return m_colouring; }
	///	Colours from each step's contacts (DYNAMIC) or the fixed ones.
	void setDynamicColours(bool dynamic) { setColouring(dynamic ? COLOURING_DYNAMIC : COLOURING_FIXED); }
	bool getDynamicColours() const { return m_colouring == COLOURING_DYNAMIC; }
	///	The solver grid (dimensions, and the edge of a cell) that CELLS schedules in, the
	///	rigid contacts'; set by the solver before prepareContacts.
	void setSolverGrid(const b4_cuInt4& grid, float cellSize);
	///	The contact passes launched per colour (dynamic colours: the most colours used
	///	so far, read back a step late; cells: the eight cell colours), and the last read
	///	back step's colours and robots solved serially.
	int getNumColourPasses() const
	{
		return m_colouring == COLOURING_DYNAMIC ? m_colourPasses : m_colouring == COLOURING_CELLS ? 8 : m_numColours;
	}
	///	Whether solvePass takes PASS_WARM_PUSH, the warm start and the push pass in one
	///	launch per colour: with one colour pass (as robots in worlds of their own), where
	///	the robots solved together share no manifold, so that it gives the same result as
	///	the two passes (robots left to the serial list still get the two, after it).
	///	B4_FUSED_WARM_START=0 turns it off.
	bool canFuseWarmStart() const;
	void getLastColours(int* colours, int* serial) const
	{
		*colours = m_lastColours;
		*serial = m_lastSerial;
	}

	// --- called by the pipeline ------------------------------------------------

	///	Uploads changed tables; numBodies is the pipeline's (bodies on the host),
	///	skipBody a static body (or -1) for the pair filter.
	void upload(int numBodies, int skipBody, const b4_RigidBodyData* bodies);
	///	Whether all dynamic bodies are robot links, so that all manifolds are the
	///	robots' and the rigid contact passes have nothing to do (as of the last
	///	upload).
	bool onlyLinksAreDynamic() const { return m_onlyLinksAreDynamic; }
	///	The push passes of a sub-step, when the contact solver runs them one after the other with nothing between
	///	them that touches the robots but their own passes (0: not so): the robots that share no manifold with
	///	anything that moves then take their warm start and these passes in one launch (Tables::fusedPushes,
	///	solveIsolated). B4_FUSED_PUSHES=0 turns it off. factorRows: those of an external engine then solve in factor
	///	coordinates, as Newton's Steel (Tables::factorRows; not with a split push, whose push velocities take the
	///	rows' responses). B4_FACTOR_ROWS=0 turns that off.
	void setFusedPushes(int pushes, bool factorRows);
	///	The pairs a broadphase need test (b4_GpuSapBroadphaseCUDA::setCandidatePairs, as MuJoCo Warp's NXN
	///	broadphase): the pairs of links of each robot that may collide (with self-collision, neither an ancestor
	///	of the other), and each link against each body of proxyBodies that is not a robot link (the ground),
	///	without the pairs the pair filter always rejects (worlds, contype and conaffinity). Only when every
	///	dynamic body is a robot link and each robot is alone in its pair-filter world, so that no two robots can
	///	touch; false (no pairs) otherwise, or with more than 16 such other bodies.
	bool robotPairCandidates(b4_Span<const int> proxyBodies, b4_Array<b4_cuInt2>& pairs) const;
	///	For the robot broadphase (b4_GpuRobotBroadphaseCUDA::setAggregates): bodyRobot[body] (numBodies of them), the
	///	robot whose link it is or -1; and with self-collision each robot's own link pairs that may touch (bodies;
	///	not the pairs self-collision leaves out, setSelfCollisionParentOnly).
	void robotAggregates(int numBodies, b4_Array<int>& bodyRobot, b4_Array<b4_cuInt2>& selfPairs) const;
	///	Changes whenever upload takes new robots, worlds or bodies.
	unsigned getVersion() const { return m_version; }
	bool filtersPairs() const;
	///	Whether there are pairs to filter: links of one robot, or bodies in two worlds.
	bool needsPairFilter() const;
	void filterPairs(struct b4_cuInt4* pairs, int numPairs, const int* gNumPairs, cudaStream_t stream);
	///	The proxies' poses from the link poses (after the external engine has
	///	set them, such as at the start).
	void syncProxies(b4_RigidBodyData* bodies, cudaStream_t stream);

	///	The steps of b4_GpuPgsContactSolverCUDA::stepManifold, see above.
	void beginStep(const b4_cuda::pgsmanifold::Params& params, cudaStream_t stream);
	void prepareContacts(int numContacts, const int* gNumContacts, b4_cuda::pgsmanifold::ContactConstraint* constraints,
						 const b4_RigidBodyData* bodies, b4_cuda::pgsmanifold::BodyMass* masses, cudaStream_t stream,
						 const struct b4_cuContact4Data* contacts = nullptr);
	void predict(int substep, const b4_cuda::pgsmanifold::Params& params, cudaStream_t stream);
	void solvePass(b4_cuda::pgsmanifold::Pass pass, b4_cuda::pgsmanifold::ContactConstraint* constraints,
				   const b4_cuda::pgsmanifold::BodyMass* masses, b4_cuda::pgsmanifold::BodyState* states,
				   const b4_cuda::pgsmanifold::Params& params, cudaStream_t stream);
	void advance(int substep, const b4_cuda::pgsmanifold::Params& params, const b4_RigidBodyData* bodies,
				 b4_cuda::pgsmanifold::BodyState* states, cudaStream_t stream);
	void endSubstep(int substep);
	void endStep(const b4_cuda::pgsmanifold::Params& params, const b4_RigidBodyData* bodies,
				 b4_cuda::pgsmanifold::BodyState* states, cudaStream_t stream);

	///	Whether the sub-steps' work (predict, the contact passes, advance) can be
	///	captured into a CUDA graph and replayed - not with an external engine's
	///	callback - and a key of everything such a graph bakes in (pointers, sizes).
	bool capturable() const;
	unsigned long long captureKey() const;

	///	Manifolds with robot links, and their robot links, as last read back (a
	///	step late: no step waits for them).
	int getNumManifolds() const { return m_lastManifolds; }
	int getNumSides() const { return m_lastSides; }
	/// Reserve contact rows before graph capture even if the robot starts in free space.
	void reserveSides(int count) { if (count > m_sideCapacity) m_sideCapacity = count; }
	///	The last step's counts, waiting for the stream (for statistics), and the
	///	manifolds that had no room for their rows so far (left to the rigid passes).
	void readTotals(int* manifolds, int* sides, int* overflows);

	///	Coupled step-solver interface (used by b4_GpuPrimalNewtonSolverCUDA):
	///	  beginPrimalStep:  computes unconstrained predicted qd*, ABA response / axes (and external BEGIN_STEP/PREDICT)
	///	  finishPrimalStep: integrates q with final qd, updates link poses/axes, and writes proxy poses & velocities
	void beginPrimalStep(float dt, const float gravity[3], cudaStream_t stream);
	void finishPrimalStep(float dt, const float gravity[3], b4_RigidBodyData* bodies, cudaStream_t stream);
	b4_cuda::articulation::Tables getTables() const { return tables(); }
	int getTotalDofs() const { return m_totalDofs; }
	const int* getDofOffsetsGpu() const { return m_dofOffsetsGpu.getDeviceBuffer(); }

private:
	void call(int event, int substep);
	b4_cuda::articulation::Tables tables() const;
	b4_cuda::robot::Tables robotTables() const;
	int newInstance(int type, b4_Span<const int> linkBodies, int colour, const float origin[3]);
	void runRobots(int flags, float h, const float gravity[3], cudaStream_t stream, float offset = 0.f);
	void prepareRobotRows(cudaStream_t stream);
	void pollTotals();

	struct RobotGroup
	{
		int model = 0;
		int count = 0;
		int firstInstance = 0;
		int firstRobot = 0;
		int perRobot[kNumRobotArrays] = {};
		b4_CudaArray<float> arrays[kNumRobotArrays];
		//	its trajectory, if any (a table per robot: copyStride floats each; a start time each)
		b4_CudaArray<float> table;
		b4_CudaArray<int> column;
		b4_CudaArray<float> starts;
	};

	cudaStream_t m_stream;
	Callback m_callback;
	bool m_callbackCapturable = false;
	unsigned m_callbackVersion = 0;
	int m_colouring = COLOURING_FIXED;
	bool m_canonicalOrder = false;
	//	CELLS: the solver grid, and the scheduling (b4_SolverCUDA and its records)
	b4_cuInt4 m_grid = {0, 0, 0, 0};
	float m_cellSize = 0.f;
	struct CellScheduling;
	CellScheduling* m_cells = nullptr;  // owned
	bool m_cellsPrepared = false;
	int m_colourPasses = 1;
	int m_lastColours = 0;
	int m_lastSerial = 0;
	b4_CudaArray<unsigned long long> m_claims;
	b4_CudaArray<unsigned int> m_used;
	b4_CudaArray<int> m_colours;
	b4_CudaArray<int> m_serial;
	b4_CudaArray<int> m_colourStats;
	bool m_selfCollision = false;
	bool m_selfCollisionParentOnly = false;  // setSelfCollisionParentOnly
	float m_selfCollisionFriction = 1.f;     // setSelfCollisionFriction
	//	Per type (addType): its links' chains of degrees of freedom, its loops' and excluded link pairs (which never
	//	collide), and whether the parent-only rule was applied to its pair table (setSelfCollisionParentOnly).
	b4_Array<b4_Array<b4_Array<int> > > m_typeLinkDofs;
	b4_Array<b4_Array<b4_cuInt2> > m_typeExclusions;
	b4_Array<char> m_typeParentRule;
	///	The parent-only rule for a type, from the links of its first robot that have bodies (the shapes).
	void applyParentOnlyRule(int type, b4_Span<const int> linkBodies);
	bool m_dirty = true;
	int m_numColours = 1;
	int m_maxDofs = 0;
	int m_maxChain = 1;  // the longest chain of degrees of freedom of a link (addType)
	int m_maxDepth = 0;  // of the robots' bodies (built-in dynamics)
	int m_skipBody = -1;
	int m_numBodies = 0;
	unsigned m_version = 0;
	bool m_haveWorlds = false;
	bool m_onlyLinksAreDynamic = false;

	b4_Array<b4_cuda::articulation::Type> m_types;
	b4_Array<int> m_pool;
	b4_Array<float> m_fpool;  // the types' limit ranges (Tables::fpool)
	bool m_limitRowsOn = true;
	float m_limitGap = 0.1f, m_limitErp = 0.2f;
	b4_Array<b4_cuda::articulation::Instance> m_instances;
	b4_Array<b4_cuda::articulation::Proxy> m_proxies;
	b4_HashMap<int, unsigned char> m_proxyBodies;  // the bodies of m_proxies
	b4_Array<int> m_bodyWorlds;
	b4_Array<b4_cuInt2> m_bodyFilters;  // contype, conaffinity
	bool m_haveFilters = false;
	unsigned m_pairFilterVersion = 0;  // worlds, filters or link bodies changed (getPairFilterVersion)

	//	robots with built-in dynamics
	b4_Array<b4_cuda::robot::Model> m_models;
	bool m_haveCouplings = false;  // robots whose models have coupling constraints or loops (solved in every pass)
	bool m_haveLoops = false;      // robots whose models have loop closures
	b4_Array<int> m_modelTypes;
	bool m_splitPush = false;  // the contact solver's split push this step (robot::Tables::splitPush)
	b4_Array<b4_cuda::robot::Body> m_robotBodies;
	b4_Array<b4_cuda::robot::Link> m_robotLinks;
	b4_Array<b4_cuda::robot::Loop> m_robotLoops;
	b4_Array<int> m_robotPool;
	b4_Array<b4_cuda::robot::Robot> m_robots;
	b4_Array<RobotGroup*> m_groups;  // owned
	int m_maxBodies = 0;
	bool m_responseEverySubstep = false;
	bool m_responseBeforeRelax = false;
	b4_CudaArray<b4_cuda::robot::Model> m_modelsGpu;
	b4_CudaArray<b4_cuda::robot::Body> m_robotBodiesGpu;
	b4_CudaArray<b4_cuda::robot::Link> m_robotLinksGpu;
	b4_CudaArray<b4_cuda::robot::Loop> m_robotLoopsGpu;
	b4_CudaArray<int> m_robotPoolGpu;
	b4_CudaArray<b4_cuda::robot::Robot> m_robotsGpu;
	b4_Array<b4_cuda::robot::Trajectory> m_trajectories;  // per group
	b4_CudaArray<b4_cuda::robot::Trajectory> m_trajectoriesGpu;
	b4_CudaArray<float> m_clock;
	b4_CudaArray<float> m_factorsT;  // Tables::factorsT: the external robots' factors, a robot after another
	b4_CudaArray<float> m_axesT;     // Tables::axesT: the external robots' axes, a robot after another
	b4_CudaArray<int> m_coupled;     // Tables::coupled
	int m_fusedPushes = 0;            // Tables::fusedPushes (setFusedPushes)
	bool m_factorRows = false;        // Tables::factorRows (setFusedPushes)
	///	The floats of a joint limit row (Tables::limitRowFloats): 4, then its response over the degrees of freedom,
	///	or in factor coordinates its Z over its chain (Type::limitChains).
	int limitRowFloats() const
	{
		const int dofs = (m_maxDofs + 3) & ~3;
		const int chain = std::min((int)b4_cuda::articulation::kMaxChain, (std::max(m_maxChain, 1) + 3) & ~3);
		return 4 + std::max(dofs, chain);
	}
	//	the pick (setRobotPick): its constraint's parameters, rows and accumulated impulses
	b4_cuda::articulation::Pick m_pick = {-1, 0, {0, 0}, {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f},
										   0.f, 0.f, 0.f, 0.f, nullptr, nullptr};
	float m_pickTarget[3] = {0.f, 0.f, 0.f};  // in the world
	float m_pickHertz = 30.f, m_pickDampingRatio = 1.f, m_pickMaxForce = 0.f;
	b4_CudaArray<float> m_pickRows;
	//	Tables::rowScratch / responseScratch (robots deeper than kMaxChain, see upload)
	b4_CudaArray<float> m_rowScratch;
	b4_CudaArray<float> m_responseScratch;
	int m_rowScratchWarps = 0;
	int m_rowScratchFloats = 0;
	int m_responseScratchFloats = 0;
	b4_CudaArray<float> m_pickImpulse;
	void preparePick(const b4_cuda::pgsmanifold::Params& params, cudaStream_t stream);
	double m_time = 0.;
	b4_CudaArray<float> m_responseOut;
	//	solveRobotIk's problems: robots, targets, the per-joint inputs, outputs and scratch
	b4_CudaArray<int> m_ikRobots;
	b4_CudaArray<b4_cuda::robot::IkTarget> m_ikTargets;
	b4_CudaArray<float> m_ikInputs;
	b4_CudaArray<float> m_ikOutputs;
	b4_CudaArray<float> m_ikScratch;
	//	this step's, for rebuilding the robots' rows
	b4_cuda::pgsmanifold::ContactConstraint* m_stepConstraints = nullptr;
	const b4_RigidBodyData* m_stepBodies = nullptr;
	const b4_cuda::pgsmanifold::BodyMass* m_stepMasses = nullptr;

	b4_CudaArray<b4_cuda::articulation::Type> m_typesGpu;
	b4_CudaArray<int> m_poolGpu;
	b4_CudaArray<float> m_fpoolGpu;
	b4_CudaArray<float> m_limitRows;  // Tables::limitRows
	b4_CudaArray<int> m_limitCounts;  // Tables::limitCounts
	b4_CudaArray<b4_cuda::articulation::Instance> m_instancesGpu;
	b4_CudaArray<b4_cuda::articulation::Proxy> m_proxiesGpu;
	b4_CudaArray<b4_cuInt2> m_bodyLinksGpu;
	b4_CudaArray<int> m_dofOffsetsGpu;
	int m_totalDofs = 0;
	b4_CudaArray<int> m_bodyWorldsGpu;
	b4_CudaArray<b4_cuInt2> m_bodyFiltersGpu;

	//	per step: no counts on the host, see prepareContacts
	int m_numContacts = 0;
	int m_sideCapacity = 0;
	int m_usedSideCapacity = 0;
	struct Totals
	{
		long long total;  // the scan's: manifolds | sides << 32
		int overflow;
		int colours;  // dynamic colours: the colours used, and the robots solved serially
		int serial;
		int pad;
	};
	b4_AsyncCountsCUDA<Totals> m_totals;
	b4_FirstCountCUDA m_firstTotals;
	int m_lastManifolds = 0;
	int m_lastSides = 0;
	int m_overflows = 0;
	b4_CudaArray<int> m_overflow;
	b4_CudaArray<long long> m_total;  // the scan's total, at a fixed address
	b4_CudaArray<long long> m_counts;
	b4_CudaArray<long long> m_scanned;
	b4_CudaArray<b4_cuda::articulation::Manifold> m_manifolds;
	b4_CudaArray<b4_cuda::articulation::Side> m_sides;
	b4_CudaArray<unsigned int> m_keys[2];
	b4_CudaArray<unsigned int> m_values[2];
	b4_CudaArray<unsigned int> m_canon[5];  // canonical order: other keys, composite keys, iota, order, scratch
	b4_CudaArray<int> m_rangeStart;
	b4_CudaArray<int> m_rangeEnd;
	b4_CudaArray<float> m_rows;
	b4_CudaArray<int> m_sideDofs;
	b4_CudaArray<b4_cuda::articulation::SolveRecord> m_records;
	b4_CudaArray<unsigned char> m_temp;
};

#endif  //B4_GPU_ARTICULATIONS_CUDA_H
