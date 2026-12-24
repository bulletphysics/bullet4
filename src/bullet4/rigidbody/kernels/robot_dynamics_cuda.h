// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
Robots with built-in dynamics, for b4_GpuArticulationsCUDA: the articulated body
algorithm (ABA, Featherstone, Rigid Body Dynamics Algorithms, chapter 7) of
robots in reduced coordinates, one warp per robot, and their response to contact
impulses as Bullet's btMultiBody::calcAccelerationDeltasMultiDof, from the ABA's
U and D of each joint and the inverse articulated inertia of the base: no mass
matrix (see responseToImpulse in b4_ArticulationKernelsCUDA.cu).

A model is a tree of bodies. Body 0 is the base, fixed or floating; each other
body is moved by one revolute or prismatic joint, or one axis of a ball joint,
and carries the links fixed to it, merged into one rigid body. The bodies are in
depth-first order (each body is followed by its subtree), so a body's parent
comes before it, and body i > 0 has degree of freedom i - 1 (+ 6 with a floating
base). Links are the URDF's links, each fixed to a body at an offset.

A ball joint (as MuJoCo's ball and Bullet's spherical joints) rotates its child
freely about a point: its position is the child's rotation in the joint frame, a
unit quaternion, and its degrees of freedom are the child's angular velocity
relative to the parent along its axes, which are fixed in the child - one to
three orthonormal axes (three: MuJoCo's and Bullet's, in the joint frame's x y z;
two: PhysX's spherical joint with one axis locked, about which the child can
still turn as it rolls on the other two). A ball of n axes is n bodies, each the
only child of the one before: the first (kJointBall) at the joint frame, the
next ones (kJointBallAxis) at their parent's (no offset); all but the last have
no mass and no links, so that the chain is exactly a joint of n degrees of
freedom in the ABA and the contacts' response, and all n take the child's pose.
The ball's coordinate along an axis a (for the control's target and the stops)
is a . log(rotation), the rotation vector's component (PhysX's spherical joint
positions), and its sub-step rotates the quaternion by exp(h sum qd_k a_k) about
the child's axes (exactly, for a constant relative angular velocity).

The arrays of a robot (float32, contiguous per robot):
    q         floating base: position (3) and quaternion x y z w (4) in the
              robot's frame; then one per joint, four per ball joint (the
              quaternion x y z w, at its first body's place: positionIndex)
    qd        floating base: its angular velocity and the velocity of its origin,
              in the robot's frame (6); then one per joint
    qdd       the accelerations of the last DYNAMICS
    control   4 per joint: target position, kp, kd and torque. The PD is
              implicit (as Tiny Differentiable Simulator's), toward the target
              and the target velocity v (target_velocity, 0 by default): tau =
              kp (target + h v - q - h qd) + kd (v - qd) + torque, with h kd +
              h^2 kp added to the joint's armature, unless tau exceeds the joint's
              effort limit (>= 0): then it is clamped, and explicit - or, with the
              model's pdClampImplicit, clamped with the h kd + h^2 kp kept in the
              joint's armature: a servo whose own link is light (its inertia far
              below that term) but which drives a heavy linkage through loop
              closures (DR Legs' servo horns) would otherwise lose almost all of
              its inertia whenever it saturates, and the tree's response to the
              clamped torque, which the loops then take back, grows a hundredfold. (With v the
              PD tracks a moving target without the lag kd / kp x its speed that
              damping toward zero speed gives; a trajectory's v is sampled at the
              sub-step's end, its target at the start, as before. Without a v the
              torque is the same to the bit as before there was one.) A joint with a motor's top speed has
              a DC motor's limits (its voltage's): between E (-1 - qd / top) and
              E (1 - qd / top), within the effort limit E - the torque along the
              motion falls linearly with speed, to none at the top speed, and
              beyond it the motor brakes
    axis      6 per degree of freedom: its world motion vector, the angular
              velocity and the velocity of the point at the robot frame's origin
              for qd = 1 (dof_axis, see b4_ArticulationKernelsCUDA.h)
    links     7 per link: position and quaternion in the robot's frame
    bodies    7 per body: the same of the bodies, from the last KINEMATICS
    response  7 per body (U, 1/D; nothing for the base), then the Cholesky
              factor of a floating base's articulated inertia (21, see
              choleskyInertia in b4_SpatialCUDA.h) and the reference point (3)
    stops     one per degree of freedom: the joint's stop's share of its qdd in
              the last DYNAMICS, with its parent held (0: not stopped; the
              base's 0)
    push      one per degree of freedom: a model with split stops (see below),
              or with the contact solver's split push (Tables::splitPush): the
              push velocities of the last DYNAMICS (and of the contacts solved
              after it), which INTEGRATE adds to qd to move q (the base's first)
    mass_scale one per body, 1 by default: the factor of the body's mass and its
              rotational inertia in this robot (its centre of mass stays: a denser
              body of the same shape), for robots of one model with masses of
              their own, such as a randomized payload
    max_speed one per joint (as control), infinity by default: the joint's
              motor's top (no-load) speed in this robot (see below)
    target_velocity one per joint, 0 by default: the PD's target velocity
              (see control), the trajectories' channel 4
    coupling  per coupling constraint of the model (Model::couplings, see
              below) numDofs + 2 floats: its response w = M^-1 J^T, 1 / (J w)
              and its accumulated impulse (of a sub-step: / h is its force)
    loop      per row of the model's loop closures (Loop, Model::numLoopRows)
              2 numDofs + 2 floats: its J, its response w = M^-1 J^T,
              1 / (J w) and its accumulated impulse; then the rows' block
              (loopBlockFloats): the factor of A = J M^-1 J^T, a scratch
              vector, each row's use

A robot can play a Trajectory: a table of controls (any joints' targets, gains,
torques or target velocities) at times startTime + k rowDt, interpolated linearly, held after the last
row or looped from loopStart, by the robots' clock, which advanceClock moves on
at the end of each step on the device; the played values are written to the
control array.

The algorithms use spatial vectors in the robot's (world-aligned) frame about a
reference point at the base's origin, fixed during a call, so that the inertias
stay small when a robot is far from the origin of its frame.

A joint's passive damping d adds -d qd to its torque, after the effort limit (as MuJoCo's joint damping),
and h d to its armature. A coupled joint (Body::coupled, such as a gripper's second finger, which follows the
first as MuJoCo's joint equality) follows its partner's position q' times a multiplier m plus an offset o (as a
URDF <mimic>; Body::coupling, 1 and 0 by default), in one of two ways:

- a spring (the default): it is pulled to m q' + o and the speed m qd' by a spring k and damper d,
  k (m q' + o + h m qd' - q - h qd) + d (m qd' - qd), implicit in its own coordinate (h d + h^2 k added to its
  armature) and explicit in the partner's: stable for any k, since the explicit part is smaller than the
  implicit one. One way only: the partner feels nothing of it (a load on the follower does not reach the
  partner, which moves on as if alone). Two joints coupled to each other (each the other's partner) are a
  symmetric coupling.
- a constraint (Body::coupling.z = 1, a mimic joint): C = q - m q' - o = 0 is a row J = e_q - m e_q' of the
  robot's contact solve (b4_ArticulationKernelsCUDA.h), solved with its contacts in each pass, its impulse
  acting through the articulated inertias on both joints and the whole robot - a load on the follower (a
  gripper's pad against a part) reaches the partner (the driver) and its actuator. With k > 0 it is a soft
  constraint, an implicit spring k and damper d on C through the robot's effective mass 1 / (J M^-1 J^T) (ODE's
  ERP h k / (h k + d) and CFM 1 / (h (h k + d))), stable for any k; with k <= 0 rigid: soft only in the push
  passes, as stiff as a sub-step allows (Box2D's soft step at a quarter of the sub-step rate), and rigid
  (velocities only) in the relax passes. The model lists its constraints (Model::couplings, the followers'
  bodies); their rows (the robot's coupling array) come from the articulated body algorithm's responses (U,
  1/D) when the contacts' do (articulation::couplingRows).

A joint with a range stops at its ends, with an implicit spring k and damper d
to the end, added to its torque and (h d + h^2 k) to D, the joint's articulated
inertia, in the inward pass: exact implicit Euler for the joint's own coordinate.
A joint that would pass an end in the sub-step (at q + h qd) lands on it, as a
speculative contact (k = 20 D / h^2, d = 0: 20/21 of the way); one already past
it is pushed back a fifth of the way per sub-step, its speed damped (k = 5.25 D /
h^2, d = 20 D / h), so that it does not bounce back out, and against a torque T
it stays within T h^2 / (5.25 D) of the end.

In these terms a stop is a constraint with an ERP and a CFM (as ODE's and
Bullet's): with the joint's parent held, it takes the fraction ERP = s / (1 + s
+ e) of the way to the end in a sub-step (k = s D / h^2, d = e D / h), and its
joint's inertia becomes D / CFM, CFM = 1 / (1 + s + e): a torque T moves it CFM
as much as it would move the free joint. The default stops are ERP 0.95, CFM
0.048 (would pass) and ERP 0.2, CFM 0.038 (past). A model with a stop ERP > 0
has stops of its own ERP and CFM (0 < CFM < 1, ERP <= 1 - CFM) for both: k = ERP /
CFM D / h^2, d = ((1 - ERP) / CFM - 1) D / h - small CFMs are close to rigid
constraints (as PhysX's articulation limits) - which also hold a joint within
the stop tolerance of an end that moves or is pushed (by its torque) into it.

A ball axis's stop works on its coordinate a . log(rotation), pushing along its
axis (as PhysX's limits of spherical joints), and moves the joint back toward the
end at most at 100 rad/s (as PhysX's maximum joint velocity, Isaac Gym's for MJCF
joints): a ball's coordinate can be far past an end, or jump where its rotation
vector flips at pi. That coordinate also moves with the ball's other axes, the more
so the more the ball is turned (c' = a . J^-1(v) w, J^-1 = I + [v]x / 2 + ... the
inverse of SO(3)'s right Jacobian), so a ball's stop can stay past its end while
pulling back; with a contact holding the child (a foot on the ground), each
sub-step's pull then speeds the child up and the contact turns that into motion
of the whole robot. Split stops avoid it.

A joint's top speed (max_speed) is a motor's no-load speed: below it the
joint's actuator - its control's PD and torque - has its whole effort limit E;
past it (at the start of a sub-step) the motor's back EMF exceeds its supply and
its torque along the motion is at most E (1 - |qd| / top), a brake the stronger
the faster (implicit in qd: a damper E / top toward the top speed, h E / top added
to the armature), and at least -E; a command that brakes harder stands. So the
actuator cannot spin a joint up past its top speed, nor can the robot's own
motion (a thigh spinning a knee), while impacts still move it faster (a landing
foot), braked only as hard as the motor can; and it takes nothing from the
robot's momentum. A joint without an effort limit only loses the actuator's drive
along its motion. A model with speedStop holds its joints
at their top speeds instead (PhysX's articulations' maximum joint velocity as a
constraint): a speed stop - a joint faster than it at the start of a sub-step gets
an implicit damper d toward that speed, d (top - qd - h qdd) for its signed top
speed, in the inward pass - added to its torque and h d to D - so that, as a
constraint through the articulation, it acts on the rest of the robot too. With d
= (1 / CFM - 1) D / h (the model's stop CFM, or 0.01 without stops of an ERP), the
joint's speed after the sub-step, its parent held, is CFM qd' + (1 - CFM) top, qd'
the speed it would have reached without the stop: a joint whose own torque would
take it below the top speed in that sub-step stays a little below it, and free of
the stop in the next one. A joint that reaches its top speed within a sub-step
passes it for that sub-step.

Split stops (a model's stopSplit, as Bullet's split impulse): a stop past its end
keeps its damping, -(h k + d) qd, in the dynamics - what stops the joint going
further - while its spring's pull back toward the end, k (end - q), moves only the
positions: those forces go through the articulated inertias of the same pass
(U, D with the stops' share, the base's factor), without velocities or gravity,
and h times their accelerations are push velocities, which INTEGRATE adds to qd
to move q but which are no part of qd. So the correction of a violated stop adds
no momentum, which a contact (solved after the dynamics, with the joint's
velocity) would otherwise turn into motion of the whole robot. Stops that would
pass an end in the sub-step stay as they are (speculative: the joint lands on the
end).

The modes (flags) of step(), in this order:
    INTEGRATE   q += h qd (the base quaternion with dq = 1/2 (w, 0) q h, normalized;
                a ball's q exp(h w / 2), w = sum qd_k a_k in the child's frame;
                with split stops qd + push)
    KINEMATICS  forward kinematics: the bodies' poses (written to bodies) and
                joint axes from q; without it they come from bodies and axis,
                as the last KINEMATICS left them (positions do not change
                between a sub-step's advance and the next one's predict)
    DYNAMICS    the ABA: qdd, with the control's torques and gravity
    APPLY_QDD   qd += h qdd
    RESPONSE    keep U, 1/D and the base's articulated inertia factor
    AXES        write axis (with KINEMATICS)
    LINKS       write links
The inward pass works on each body with 8 lanes (its inertia's entries), the
other passes with a lane per body.
*/
#ifndef B4_ROBOT_DYNAMICS_CUDA_H
#define B4_ROBOT_DYNAMICS_CUDA_H

#include <cuda_runtime.h>

#include "bullet4/shared/cuda_math.h"

namespace b4_cuda
{
namespace robot
{
///	The most bodies of a model: step() runs a robot with a warp, up to 9 bodies a lane (its largest instantiation).
constexpr int kMaxBodies = 32 * 9;

enum JointType
{
	kJointBase = 0,
	kJointRevolute = 1,
	kJointPrismatic = 2,
	kJointBall = 3,      // a ball joint's first axis (see above)
	kJointBallAxis = 4,  // another axis of its parent's ball joint
};

enum Flags
{
	INTEGRATE = 1,
	KINEMATICS = 2,
	DYNAMICS = 4,
	APPLY_QDD = 8,
	RESPONSE = 16,
	AXES = 32,
	LINKS = 64,
};

///	A body of a model.
struct Body
{
	int parent;  // -1 for the base
	int joint;   // JointType
	int depth;   // 0 for the base
	int coupled;  // the body whose joint this one's follows (a coupling, see the comment above), 0: none
	b4_cuFloat4 rotation;     // the joint frame in the parent body's frame (quaternion)
	b4_cuFloat4 translation;  // w: the joint's effort limit, < 0 for none
	b4_cuFloat4 axis;         // in the body's frame, unit; w: armature
	b4_cuFloat4 com;          // centre of mass in the body's frame; w: mass
	b4_cuFloat4 inertia;      // about the centre of mass in the body's frame: xx, yy, zz; w: coupling stiffness
	b4_cuFloat4 inertiaOff;   // xy, xz, yz; w: coupling damping
	b4_cuFloat4 limits;       // the joint's range, x lower and y upper (x > y: none); z the motor's top speed
	                           // (<= 0: none); w the joint's passive damping
	int positionIndex;  // of its joint's position in q (a ball's quaternion)
	int ballAxes;       // a ball joint's axes (bodies), 0 for other joints
	int ballAxis;       // which of them this body's is, from 0
	int ballParent;     // the body that the ball's first body hangs from
	b4_cuFloat4 coupling;  // of a coupled joint (see the comment above): x its multiplier, y its offset, z 1 a
	                        // constraint (else a spring), w unused
};

///	A link: fixed to a body.
struct Link
{
	int body;
	int pad[3];
	b4_cuFloat4 rotation;  // in the body's frame
	b4_cuFloat4 translation;
};

///	A loop closure of a model (Model::loops): a joint between two of its links that the kinematic tree does not
///	have, such as the rod of a four-bar linkage or a parallel leg's second chain meeting the foot, as PyBullet's
///	createConstraint between two links of a multibody (btMultiBodyPoint2Point). Its rows are solved with the
///	robot's contacts in each pass (b4_ArticulationKernelsCUDA.h, solveLoops): three that hold the anchors of the
///	two links together (a point joint), and with a hinge two more that keep the links' axes aligned, so that only
///	the rotation about the axis is free. A planar linkage (all its joints' axes parallel, as a four-bar's) keeps
///	itself in its plane: its closing hinge needs only the two rows across its axis (numRows 2) - the others would
///	be nearly zero, and nearly dependent, rows (its axes are parallel only to the precision of the model). Rigid in velocity, all of a robot's loop rows solved at once (a factored
///	block, an exact projection), with a Baumgarte bias toward the anchors' and axes' positions in the push passes.
struct Loop
{
	int linkA;
	int linkB;
	int numRows;  // 5: a hinge, 3: a point joint, 2: a planar linkage's hinge (the rows in its plane only)
	int pad;
	b4_cuFloat4 anchorA;  // the joint's point in link A's frame
	b4_cuFloat4 anchorB;  // and in link B's
	b4_cuFloat4 axisA;    // a hinge's axis in link A's frame (unit)
	b4_cuFloat4 axisB;    // and in link B's
};

///	A model: its bodies and links in the pools, and the offsets of its tables in
///	the int pool.
struct Model
{
	int numBodies;
	int numLinks;
	int numDofs;
	int floating;
	int firstBody;
	int firstLink;
	int maxDepth;
	int levelStart;   // maxDepth + 2 entries: the bodies of depth d are levelBodies[levelStart[d] .. levelStart[d + 1])
	int levelBodies;  // numBodies
	int childStart;   // numBodies + 1
	int children;     // numBodies - 1: the children of body i are children[childStart[i] .. childStart[i + 1])
	int numPositions;  // floats of q: positionFloats, plus 4 - n for each ball joint of n axes
	int numCouplings;  // its coupling constraints (see above)
	int couplings;     // numCouplings: the bodies whose joints follow another's as constraints, in the int pool
	int numLoops;      // its loop closures (Loop), from firstLoop in Tables::loops
	int firstLoop;
	int numLoopRows;   // the rows of all its loops (2, 3 or 5 each): the robot's loop array holds that many
	int stopSplit;     // 1: split stops (see above)
	int speedStop;     // 1: the joints' top speeds (max_speed) are speed stops; 0: motors' (see above)
	int pdClampImplicit;  // 1: a PD clamped at its effort limit keeps its implicit term h kd + h^2 kp (see above)
	float gravityScale;  // of the model's weight: 1 gravity, 0 none (gravity compensation)
	float stopErp;        // the stops' (see above): 0 the default ones, > 0 their ERP, with stopCfm their CFM
	float stopCfm;
	float stopTolerance;  // stops of an ERP: how close to an end a joint moving or pushed into it is held
	b4_cuFloat4 basePosition;  // of a fixed base, in the robot's frame
	b4_cuFloat4 baseRotation;
};

///	The control channels of a trajectory's columns: the control array's four, and the target velocity.
enum Channel
{
	kChannelTarget = 0,
	kChannelKp = 1,
	kChannelKd = 2,
	kChannelTorque = 3,
	kChannelVelocity = 4,
	kNumChannels = 5,
};

///	A table of controls, see above: row k at time startTime + k rowDt, and
///	column[kNumChannels * joint + channel] the column of a joint's control channel
///	(target, kp, kd, torque, target velocity: Channel), -1 for none. loopStart < 0: no loop, else the rows from that
///	time to the last repeat (the last row the same as the first of the loop).
///	copyStride > 0: each robot of the group its own table, the copy's (Robot::copy)
///	at table + copy * copyStride; startTimes: each copy its own start (else startTime).
struct Trajectory
{
	const float* table;
	const int* column;
	const float* startTimes;  // per copy, or nullptr
	int numRows;
	int numColumns;
	float rowDt;
	float startTime;
	float loopStart;
	int copyStride;  // floats: 0, the copies share the table
};

///	A robot: its model and arrays (see above), and its instance of the contact
///	solver (b4_ArticulationKernelsCUDA.h).
struct Robot
{
	int instance;
	int model;
	int trajectory;  // -1 for none
	int copy;        // in its group (its row of a trajectory of a table per copy)
	float* q;
	float* qd;
	float* qdd;
	float* control;
	float* axis;
	float* links;
	float* bodies;
	float* response;
	float* stops;
	float* push;
	float* massScale;  // one per body (1: the model's), see the header's arrays
	float* maxSpeed;   // one per joint (infinity: none), see the header's arrays
	float* targetVelocity;  // one per joint, see the header's arrays
	float* coupling;        // the coupling constraints' rows (numCouplings x (numDofs + 2)), see the header's arrays
	float* loop;            // the loop closures' rows (numLoopRows x loopRowFloats), see the header's arrays
};

///	Floats of a robot's response array.
inline int responseFloats(int numBodies) { return 7 * numBodies + 24; }
///	Floats of a robot's position array.
inline int positionFloats(int numBodies, bool floating) { return numBodies - 1 + (floating ? 7 : 0); }
///	Floats of a coupling constraint's row in a robot's coupling array: w, 1 / (J w), the accumulated impulse.
__host__ __device__ inline int couplingFloats(int numDofs) { return numDofs + 2; }
///	Floats of a loop closure's row in a robot's loop array: J, w = M^-1 J^T, 1 / (J w), the accumulated impulse.
__host__ __device__ inline int loopRowFloats(int numDofs) { return 2 * numDofs + 2; }
///	Floats of a robot's loop block after its rows (numLoopRows of them): the factor of A = J M^-1 J^T (rows^2), a
///	scratch vector and each row's use (rows each).
__host__ __device__ inline int loopBlockFloats(int rows) { return rows * rows + 2 * rows; }

///	The models and robots, in device memory.
struct Tables
{
	const Robot* robots;
	int numRobots;
	int maxBodies;  // of all models
	const Model* models;
	const Body* bodies;
	const Link* links;
	const Loop* loops;  // the models' loop closures
	const int* pool;
	const Trajectory* trajectories;
	const float* clock;  // the robots' time
	int splitPush;  // 1: the contacts' push-out goes to the robots' push arrays too (the solver's split push)
};

///	Shared memory per robot of step().
size_t scratchBytes(int maxBodies);

///	Runs the modes of flags on all robots, with the sub-step h and gravity, at
///	time offset after the clock.
void step(const Tables& tables, int flags, float h, float3 gravity, float offset, cudaStream_t stream);

///	clock += dt, on the device.
void advanceClock(float* clock, float dt, cudaStream_t stream);

}  // namespace robot
}  // namespace b4_cuda

#endif  //B4_ROBOT_DYNAMICS_CUDA_H
