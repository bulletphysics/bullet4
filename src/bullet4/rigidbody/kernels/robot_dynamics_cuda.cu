// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
See b4_RobotDynamicsCUDA.h.

One warp per robot, and each lane owns bodies: body i is lane i % 32's, slot
i / 32, with its quantities in that lane's registers through all the passes over
the tree, which go a level (depth) at a time from the base (forward kinematics,
the outward pass) or from the leaves (the inward pass, where each body gathers
its children's articulated inertias, so the sums have a fixed order). Shared
memory only holds what parents and children exchange: a body's pose and velocity
(kinematics), its articulated inertia and bias force (inward), its acceleration
(outward), and the bodies' children. The model's data is loaded before each pass,
so that the level loops wait on no global memory.
*/
#include "robot_dynamics_cuda.h"

#include <cfloat>
#include <cstdlib>

#include "bullet4/common/status.h"
#include "spatial_cuda.h"
#include "bullet4/shared/launch.h"

namespace b4_cuda
{
namespace robot
{
namespace
{
using namespace spatial;

//	A body's floats in shared memory (odd, so that lanes reading the same field of
//	different bodies use different banks): kinematics, its pose and velocity for
//	the children; inward, its articulated inertia and bias force for the parent;
//	outward, its acceleration for the children; at the end its pose again.
enum
{
	kXQuat = 0,
	kXPos = 4,
	kXV = 7,
	kXIA = 0,
	kXPA = kInertiaFloats,
	kXA = 0,
	kXPush = 6,  // (a split stops' push pass: the push accelerations, where the inertia was)
	kExchange = kInertiaFloats + 6 + 1,
};

const int kMaxWarps = 4;
//	The fastest a ball joint's stop moves it back toward an end it is past, rad/s (as PhysX's articulations' maximum
//	joint velocity, which Isaac Gym gives MJCF joints).
constexpr float kBallStopSpeed = 100.f;
//	A speed stop's CFM in a model without stops of its own ERP and CFM (see the header).
constexpr float kSpeedStopCfm = 0.01f;
const size_t kDefaultShared = 48 * 1024;

//	Shared memory per robot, in floats: the bodies' exchange, then their children
//	(starts and lists).
__host__ __device__ inline int scratchFloats(int maxBodies) { return maxBodies * kExchange + 2 * maxBodies + 2; }

struct Quat
{
	float3 v;
	float s;
};

__device__ __forceinline__ float3 v3(const b4_cuFloat4& a) { return make_float3(a.x, a.y, a.z); }
__device__ __forceinline__ Quat quatOf(const b4_cuFloat4& a) { return Quat{make_float3(a.x, a.y, a.z), a.w}; }
__device__ __forceinline__ Quat loadQuat(const float* p) { return Quat{make_float3(p[0], p[1], p[2]), p[3]}; }
__device__ __forceinline__ void storeQuat(float* p, const Quat& q)
{
	p[0] = q.v.x;
	p[1] = q.v.y;
	p[2] = q.v.z;
	p[3] = q.s;
}
__device__ __forceinline__ float3 load3(const float* p) { return make_float3(p[0], p[1], p[2]); }
__device__ __forceinline__ void store3(float* p, float3 a)
{
	p[0] = a.x;
	p[1] = a.y;
	p[2] = a.z;
}
__device__ __forceinline__ Quat mulQuat(const Quat& a, const Quat& b)
{
	return Quat{add(add(scale(a.s, b.v), scale(b.s, a.v)), cross3(a.v, b.v)), a.s * b.s - dot3(a.v, b.v)};
}
__device__ __forceinline__ Quat normalize(const Quat& q)
{
	const float lengthSq = dot3(q.v, q.v) + q.s * q.s;
	if (lengthSq < 1000.f * FLT_MIN)
		return Quat{make_float3(0.f, 0.f, 0.f), 1.f};
	const float s = rsqrtf(lengthSq);
	return Quat{scale(s, q.v), s * q.s};
}
__device__ __forceinline__ float3 rotate(const Quat& q, float3 v)
{
	const float3 t = scale(2.f, cross3(q.v, v));
	return add(add(v, scale(q.s, t)), cross3(q.v, t));
}
//	The rotation vector (unit axis times angle, the angle in [0, pi]) of a unit quaternion: its logarithm, times 2.
__device__ __forceinline__ float3 rotationVector(const Quat& q)
{
	const float sign = q.s < 0.f ? -1.f : 1.f;
	const float s = sqrtf(dot3(q.v, q.v));
	return scale(sign * (s > 1e-12f ? 2.f * atan2f(s, sign * q.s) / s : 2.f), q.v);
}
//	The unit quaternion of a rotation vector.
__device__ __forceinline__ Quat quatOfRotationVector(float3 r)
{
	const float angle = sqrtf(dot3(r, r));
	if (angle < 1e-8f)
		return normalize(Quat{scale(0.5f, r), 1.f});
	float sn, cs;
	sincosf(0.5f * angle, &sn, &cs);
	return Quat{scale(sn / angle, r), cs};
}
//	Row-major rotation matrix.
__device__ __forceinline__ void toMatrix(const Quat& q, float* r)
{
	const float x = q.v.x, y = q.v.y, z = q.v.z, w = q.s;
	r[0] = 1.f - 2.f * (y * y + z * z);
	r[1] = 2.f * (x * y - z * w);
	r[2] = 2.f * (x * z + y * w);
	r[3] = 2.f * (x * y + z * w);
	r[4] = 1.f - 2.f * (x * x + z * z);
	r[5] = 2.f * (y * z - x * w);
	r[6] = 2.f * (x * z - y * w);
	r[7] = 2.f * (y * z + x * w);
	r[8] = 1.f - 2.f * (x * x + y * y);
}

//	The packed spatial inertia (b4_SpatialCUDA.h) of a body about the reference
//	point: mass at c (relative to the reference point), rotational inertia about
//	the centre of mass R I R^T.
__device__ __forceinline__ void bodyInertia(const Body& body, const float* r, float3 c, float* ia)
{
	const float d[3] = {body.inertia.x, body.inertia.y, body.inertia.z};
	const float o[3] = {body.inertiaOff.x, body.inertiaOff.y, body.inertiaOff.z};  // xy, xz, yz
	const float local[9] = {d[0], o[0], o[1], o[0], d[1], o[2], o[1], o[2], d[2]};
	float ri[9];
	for (int i = 0; i < 3; ++i)
		for (int j = 0; j < 3; ++j)
			ri[i * 3 + j] = r[i * 3] * local[j] + r[i * 3 + 1] * local[3 + j] + r[i * 3 + 2] * local[6 + j];
	float w[9];
	for (int i = 0; i < 3; ++i)
		for (int j = 0; j < 3; ++j)
			w[i * 3 + j] = ri[i * 3] * r[j * 3] + ri[i * 3 + 1] * r[j * 3 + 1] + ri[i * 3 + 2] * r[j * 3 + 2];
	const float m = body.com.w;
	ia[0] = w[0] + m * (c.y * c.y + c.z * c.z);
	ia[1] = w[4] + m * (c.x * c.x + c.z * c.z);
	ia[2] = w[8] + m * (c.x * c.x + c.y * c.y);
	ia[3] = 0.5f * (w[1] + w[3]) - m * c.x * c.y;
	ia[4] = 0.5f * (w[2] + w[6]) - m * c.x * c.z;
	ia[5] = 0.5f * (w[5] + w[7]) - m * c.y * c.z;
	//	H = m [c]x
	ia[6] = 0.f;
	ia[7] = -m * c.z;
	ia[8] = m * c.y;
	ia[9] = m * c.z;
	ia[10] = 0.f;
	ia[11] = -m * c.x;
	ia[12] = -m * c.y;
	ia[13] = m * c.x;
	ia[14] = 0.f;
	ia[15] = ia[16] = ia[17] = m;
	ia[18] = ia[19] = ia[20] = 0.f;
}

//	A body's articulated inertia and bias force, its own (as the inertia pass left
//	them in its exchange) plus its children's (as the inward pass left them), in
//	registers.
__device__ __forceinline__ void gather(const float* x, const int* childStart, const int* children, int i, float* ia)
{
	const float* own = x + i * kExchange;
#pragma unroll
	for (int e = 0; e < kInertiaFloats + 6; ++e)
		ia[e] = own[e];
	for (int k = childStart[i]; k < childStart[i + 1]; ++k)
	{
		const float* c = x + children[k] * kExchange;
#pragma unroll
		for (int e = 0; e < kInertiaFloats + 6; ++e)
			ia[e] += c[e];
	}
}

//	A trajectory's column at a time, see the header.
__device__ __forceinline__ float sample(const Trajectory& tr, const float* table, float startTime, int column,
									  float time)
{
	float x = (time - startTime) / tr.rowDt;
	const float last = (float)(tr.numRows - 1);
	if (x >= last && tr.loopStart >= 0.f)
	{
		const float loop = (tr.loopStart - startTime) / tr.rowDt;
		if (last > loop)
			x = loop + fmodf(x - loop, last - loop);
	}
	x = fminf(fmaxf(x, 0.f), last);
	const int i0 = min((int)x, tr.numRows - 1);
	const int i1 = min(i0 + 1, tr.numRows - 1);
	const float f = x - (float)i0;
	const float a = table[i0 * tr.numColumns + column], b = table[i1 * tr.numColumns + column];
	return a + f * (b - a);
}

__global__ void advanceClockKernel(float* clock, float dt) { *clock += dt; }

//	the robot's lanes wait for each other (none to wait for with one)
template <int L>
__device__ __forceinline__ void robotSync()
{
	if (L > 1)
		__syncwarp();
}

//	B bodies per lane (numBodies <= L B). Flags: the flags when compiling (the sub-steps' launches, see launch),
//	so that each gets the registers of its own passes; -1 for those of the launch (runtime). L: the lanes of a
//	robot, a warp's 32, or on the CPU one thread with every body (no warp synchronization to switch fibers at).
template <int B, int Flags, int L = 32>
__global__ void stepKernel(Tables t, int runtimeFlags, float h, float3 gravity, float offset)
{
	const int flags = Flags >= 0 ? Flags : runtimeFlags;
	B4_DYNAMIC_SHARED(float, scratch);
	const int warpsPerBlock = blockDim.x / L;
	const int warp = threadIdx.x / L;
	const int lane = threadIdx.x % L;
	const int index = blockIdx.x * warpsPerBlock + warp;
	if (index >= t.numRobots)
		return;
	const Robot r = t.robots[index];
	const Model m = t.models[r.model];
	const Body* bodies = t.bodies + m.firstBody;
	const int numBodies = m.numBodies;
	const int baseDofs = m.floating ? 6 : 0;
	float* q = r.q;
	float* qd = r.qd;
	float* x = scratch + (size_t)warp * scratchFloats(t.maxBodies);
	int* childStart = reinterpret_cast<int*>(x + t.maxBodies * kExchange);
	int* children = childStart + numBodies + 1;
	for (int k = lane; k <= numBodies; k += L)
		childStart[k] = t.pool[m.childStart + k];
	for (int k = lane; k < numBodies - 1; k += L)
		children[k] = t.pool[m.children + k];

	//	the lane's bodies: index, parent, joint, depth (-1: none), and where their joints' positions are in q with
	//	their balls' (Body::positionIndex, ballAxes, ballAxis, ballParent)
	int body[B], parent[B], joint[B], depth[B];
	int4 ball[B];
#pragma unroll
	for (int j = 0; j < B; ++j)
	{
		body[j] = lane + L * j;
		parent[j] = joint[j] = 0;
		depth[j] = -1;
		ball[j] = make_int4(0, 0, 0, 0);
		if (body[j] < numBodies)
		{
			const int4 head = *reinterpret_cast<const int4*>(bodies + body[j]);
			parent[j] = head.x;
			joint[j] = head.y;
			depth[j] = head.z;
			ball[j] = *reinterpret_cast<const int4*>(&bodies[body[j]].positionIndex);
		}
	}

	if (flags & INTEGRATE)
	{
		//	(with split stops or a split contact push, the velocities plus the push velocities)
		const float* push = m.stopSplit || t.splitPush ? r.push : nullptr;
		auto speed = [&](int d) { return push ? qd[d] + push[d] : qd[d]; };
#pragma unroll
		for (int j = 0; j < B; ++j)
		{
			if (depth[j] <= 0 || joint[j] == kJointBallAxis)
				continue;
			if (joint[j] == kJointBall)
			{
				//	the ball's quaternion turned about the child's axes by h w, w = sum qd_k a_k (its bodies are this
				//	one and the next ballAxes - 1)
				float3 w = make_float3(0.f, 0.f, 0.f);
				for (int k = 0; k < ball[j].y; ++k)
					w = add(w, scale(speed(baseDofs + body[j] + k - 1), v3(bodies[body[j] + k].axis)));
				float* p = q + ball[j].x;
				storeQuat(p, normalize(mulQuat(loadQuat(p), quatOfRotationVector(scale(h, w)))));
			}
			else
				q[ball[j].x] += h * speed(baseDofs + body[j] - 1);
		}
		if (m.floating && lane == 0)
		{
			const float3 w = make_float3(speed(0), speed(1), speed(2));
			const Quat o = loadQuat(q + 3);
			//	dq = 1/2 (w, 0) q h
			const float3 dv = scale(0.5f * h, add(scale(o.s, w), cross3(w, o.v)));
			const float ds = -0.5f * h * dot3(w, o.v);
			storeQuat(q + 3, normalize(Quat{add(o.v, dv), o.s + ds}));
			q[0] += h * speed(3);
			q[1] += h * speed(4);
			q[2] += h * speed(5);
		}
	}
	robotSync<L>();
	const float3 ref = m.floating ? make_float3(q[0], q[1], q[2]) : v3(m.basePosition);

	//	The joints' state, and what kinematics needs of the model (or the poses and
	//	motion vectors of the last KINEMATICS), loaded before the level loop.
	float qv[B], qdv[B];
	Quat quat[B], ballQuat[B];
	float3 pos[B], dpar[B];  // (dpar: from the parent body's point, see DYNAMICS)
	Vec S[B], v[B], c[B];
	b4_cuFloat4 rotation[B], translation[B], axis[B];
#pragma unroll
	for (int j = 0; j < B; ++j)
	{
		qv[j] = qdv[j] = 0.f;
		quat[j] = ballQuat[j] = Quat{make_float3(0.f, 0.f, 0.f), 1.f};
		pos[j] = dpar[j] = make_float3(0.f, 0.f, 0.f);
		S[j] = v[j] = c[j] = zero();
		if (depth[j] <= 0)
			continue;
		const int i = body[j];
		if (joint[j] == kJointBall || joint[j] == kJointBallAxis)
		{
			//	a ball's axis: its coordinate a . log(rotation)
			ballQuat[j] = normalize(loadQuat(q + ball[j].x));
			qv[j] = dot3(v3(bodies[i].axis), rotationVector(ballQuat[j]));
		}
		else
			qv[j] = q[ball[j].x];
		qdv[j] = qd[baseDofs + i - 1];
		if (flags & KINEMATICS)
		{
			rotation[j] = bodies[i].rotation;
			translation[j] = bodies[i].translation;
			axis[j] = bodies[i].axis;
		}
		else
		{
			//	the stored pose, and the motion vector about the reference point from
			//	the one about the origin
			const float* pose = r.bodies + 7 * i;
			pos[j] = sub(load3(pose), ref);
			quat[j] = loadQuat(pose + 3);
			const float* a = r.axis + 6 * (baseDofs + i - 1);
			const float3 w = load3(a);
			S[j] = Vec{w, add(load3(a + 3), cross3(w, ref))};
		}
	}

	//	Kinematics, from the base: poses, joint motion vectors and velocities.
	for (int level = 0; level <= m.maxDepth; ++level)
	{
#pragma unroll
		for (int j = 0; j < B; ++j)
		{
			if (depth[j] != level)
				continue;
			const int i = body[j];
			float* xi = x + i * kExchange;
			if (i == 0)
			{
				quat[j] = quatOf(m.baseRotation);
				if (m.floating)
				{
					quat[j] = normalize(loadQuat(q + 3));
					v[j] = Vec{make_float3(qd[0], qd[1], qd[2]), make_float3(qd[3], qd[4], qd[5])};
				}
				pos[j] = make_float3(0.f, 0.f, 0.f);
			}
			else
			{
				const float* xp = x + parent[j] * kExchange;
				if (flags & KINEMATICS)
				{
					const Quat parentQuat = loadQuat(xp + kXQuat);
					const Quat jointQuat = mulQuat(parentQuat, quatOf(rotation[j]));
					const float3 jointPos = add(load3(xp + kXPos), rotate(parentQuat, v3(translation[j])));
					const float3 axisLocal = v3(axis[j]);
					const float3 a = rotate(jointQuat, axisLocal);
					quat[j] = jointQuat;
					pos[j] = jointPos;
					if (joint[j] == kJointRevolute)
					{
						float sn, cs;
						sincosf(0.5f * qv[j], &sn, &cs);
						quat[j] = mulQuat(jointQuat, Quat{scale(sn, axisLocal), cs});
						//	a rotation about the axis through jointPos
						S[j] = Vec{a, cross3(jointPos, a)};
					}
					else if (joint[j] == kJointPrismatic)
					{
						pos[j] = add(jointPos, scale(qv[j], a));
						S[j] = Vec{make_float3(0.f, 0.f, 0.f), a};
					}
					else
					{
						//	a ball's axis, fixed in the child: its first body turns the joint frame by the ball's
						//	rotation, the others are at their parent's pose
						if (joint[j] == kJointBall)
							quat[j] = mulQuat(jointQuat, ballQuat[j]);
						const float3 b = rotate(quat[j], axisLocal);
						S[j] = Vec{b, cross3(jointPos, b)};
					}
				}
				dpar[j] = sub(pos[j], load3(xp + kXPos));
				const Vec vJ = scale(qdv[j], S[j]);
				v[j] = add(load(xp + kXV), vJ);
				c[j] = crossMotion(v[j], vJ);
				if (ball[j].y > 0)
				{
					//	a ball's velocity product: its axes move with the child, so c = v x (v - v of the body it
					//	hangs from), all on its last body (the others have no mass, so that only the sum matters)
					const Vec vParent = load(x + ball[j].w * kExchange + kXV);
					c[j] = ball[j].z == ball[j].y - 1 ? crossMotion(v[j], sub(v[j], vParent)) : zero();
				}
			}
			storeQuat(xi + kXQuat, quat[j]);
			store3(xi + kXPos, pos[j]);
			store(xi + kXV, v[j]);
		}
		robotSync<L>();
	}
	if (flags & KINEMATICS)
	{
#pragma unroll
		for (int j = 0; j < B; ++j)
		{
			if (depth[j] < 0)
				continue;
			float* pose = r.bodies + 7 * body[j];
			store3(pose, add(ref, pos[j]));
			storeQuat(pose + 3, quat[j]);
		}
	}

	if (flags & DYNAMICS)
	{
		//	The bodies' inertias and bias forces, with gravity, into their exchange
		//	(kinematics is done with it). The dynamics passes keep each body's
		//	inertias, forces and accelerations about its own point (pos, its joint's
		//	for revolute and ball joints) and hand them to the parent about the
		//	parent's (dpar from it): about the reference point, the large terms of
		//	a heavy body far from the base cancel in float to the size of a light
		//	body's inertia (a capsule's 0.002 about its axis), so the articulated
		//	inertias lose definiteness and a robot gains energy under contact.
#pragma unroll
		for (int j = 0; j < B; ++j)
		{
			if (depth[j] < 0 || (body[j] == 0 && !m.floating))
				continue;
			const Body model = bodies[body[j]];
			float rot[9];
			toMatrix(quat[j], rot);
			const float3 com = v3(model.com);
			const float3 cm = make_float3(rot[0] * com.x + rot[1] * com.y + rot[2] * com.z,
										  rot[3] * com.x + rot[4] * com.y + rot[5] * com.z,
										  rot[6] * com.x + rot[7] * com.y + rot[8] * com.z);
			float ia[kInertiaFloats];
			bodyInertia(model, rot, cm, ia);
			//	(this robot's own mass for the body: mass and rotational inertia scaled, the centre of mass kept)
			const float massScale = r.massScale[body[j]];
			if (massScale != 1.f)
			{
#pragma unroll
				for (int e = 0; e < kInertiaFloats; ++e)
					ia[e] *= massScale;
			}
			const Vec weight = mulInertia(
				ia, Vec{make_float3(0.f, 0.f, 0.f),
						make_float3(gravity.x * m.gravityScale, gravity.y * m.gravityScale, gravity.z * m.gravityScale)});
			const Vec vo = motionTo(v[j], pos[j]);
			const Vec bias = sub(crossForce(vo, mulInertia(ia, vo)), weight);
			float* xi = x + body[j] * kExchange;
#pragma unroll
			for (int e = 0; e < kInertiaFloats; ++e)
				xi[kXIA + e] = ia[e];
			store(xi + kXPA, bias);
		}

		//	the joints' torques and armatures (implicit PD, see the header), their
		//	stops (where a joint would pass its range in the sub-step) and speed stops
		float force[B], armature[B], stopAt[B], freeInvD[B], pushForce[B], speedAt[B];
		int stop[B];  // 0 none, 1 would pass an end, 2 past one
#pragma unroll
		for (int j = 0; j < B; ++j)
		{
			force[j] = armature[j] = stopAt[j] = freeInvD[j] = pushForce[j] = speedAt[j] = 0.f;
			stop[j] = 0;
			if (depth[j] <= 0)
				continue;
			float* control = r.control + 4 * (body[j] - 1);
			float* velocity = r.targetVelocity + (body[j] - 1);
			float ctrl[kNumChannels] = {control[0], control[1], control[2], control[3], *velocity};
			if (r.trajectory >= 0)
			{
				//	the trajectory's controls, also into the control array (and the target velocity's, sampled at the
				//	sub-step's end, where the implicit PD compares it with the joint's speed)
				const Trajectory tr = t.trajectories[r.trajectory];
				const float time = *t.clock + offset;
				const float* table = tr.table + (size_t)r.copy * tr.copyStride;
				const float start = tr.startTimes ? tr.startTimes[r.copy] : tr.startTime;
				for (int k = 0; k < kNumChannels; ++k)
				{
					const int column = tr.column[kNumChannels * (body[j] - 1) + k];
					if (column >= 0)
					{
						ctrl[k] = sample(tr, table, start, column, k == kChannelVelocity ? time + h : time);
						(k == kChannelVelocity ? *velocity : control[k]) = ctrl[k];
					}
				}
			}
			//	the implicit PD toward the target and the target velocity (see the header): kp (target + h v - q -
			//	h qd) + kd (v - qd) + torque, its v's terms added apart (so that without a v the torque is the same
			//	to the bit as a PD without one: the compiler contracts the sum's products as it did)
			const float kp = ctrl[kChannelKp], kd = ctrl[kChannelKd], v = ctrl[kChannelVelocity];
			float f = kp * (ctrl[kChannelTarget] - qv[j] - h * qdv[j]) - kd * qdv[j] + ctrl[kChannelTorque];
			if (v != 0.f)
				f += (h * kp + kd) * v;
			float extra = h * kd + h * h * kp;
			const float limit = bodies[body[j]].translation.w;
			const b4_cuFloat4 limits = bodies[body[j]].limits;
			float lo = -limit, hi = limit;
			if (limits.z > 0.f)
			{
				//	a DC motor: its torque along the motion falls with speed (see the header)
				hi = fminf(limit * (1.f - qdv[j] / limits.z), limit);
				lo = fmaxf(limit * (-1.f - qdv[j] / limits.z), -limit);
			}
			if (limit >= 0.f && (f > hi || f < lo))
			{
				f = fminf(fmaxf(f, lo), hi);
				//	(explicit, or with the model's pdClampImplicit the PD's implicit term kept, see the header)
				extra = m.pdClampImplicit ? extra : 0.f;
			}
			//	past its top speed the joint's motor brakes (see the header), or, with the model's speed stops, the
			//	joint is held at that speed
			const float maxSpeed = r.maxSpeed[body[j] - 1];
			if (fabsf(qdv[j]) > maxSpeed)
			{
				const float s = qdv[j] > 0.f ? 1.f : -1.f;
				if (m.speedStop)
					speedAt[j] = s * maxSpeed;
				else if (limit > 0.f)
				{
					//	its torque along the motion at most E (1 - |qd| / top) (implicit in qd: a damper E / top
					//	toward the top speed), and at least -E
					const float d = limit / maxSpeed;
					const float brake = d * (maxSpeed - fabsf(qdv[j]));  // along the motion, < 0
					if (s * f > brake)
					{
						if (brake > -limit)
						{
							f = d * (s * maxSpeed - qdv[j]);
							extra = h * d;
						}
						else
						{
							f = -s * limit;
							extra = 0.f;
						}
					}
				}
				else if (s * f > 0.f)
				{
					//	(without an effort limit: the actuator only stops driving it)
					f = 0.f;
					extra = 0.f;
				}
			}
			//	the joint's passive damping (beyond the effort limit) and its coupling to another joint
			const float damping = limits.w;
			f -= damping * qdv[j];
			extra += h * damping;
			//	(a spring: a constraint is solved with the contacts, b4_ArticulationKernelsCUDA.h)
			const int partner = bodies[body[j]].coupled;
			const b4_cuFloat4 coupling = bodies[body[j]].coupling;
			if (partner > 0 && coupling.z == 0.f)
			{
				const float k = bodies[body[j]].inertia.w, d = bodies[body[j]].inertiaOff.w;
				const float qp = coupling.x * q[bodies[partner].positionIndex] + coupling.y;
				const float qdp = coupling.x * qd[baseDofs + partner - 1];
				f += k * (qp + h * qdp - qv[j] - h * qdv[j]) + d * (qdp - qdv[j]);
				extra += h * d + h * h * k;
			}
			force[j] = f;
			armature[j] = bodies[body[j]].axis.w + extra;
			if (limits.x <= limits.y)
			{
				const float next = qv[j] + h * qdv[j];
				bool lower = qv[j] < limits.x || (qv[j] <= limits.y && next < limits.x);
				bool upper = qv[j] > limits.y || (qv[j] >= limits.x && next > limits.y);
				if (m.stopErp > 0.f && !lower && !upper)
				{
					//	a stop of an ERP also holds a joint at an end that it moves or is pushed into
					lower = qv[j] < limits.x + m.stopTolerance && (qdv[j] < 0.f || f < 0.f);
					upper = !lower && qv[j] > limits.y - m.stopTolerance && (qdv[j] > 0.f || f > 0.f);
				}
				if (lower || upper)
				{
					stopAt[j] = lower ? limits.x : limits.y;
					stop[j] = (qv[j] < limits.x || qv[j] > limits.y) ? 2 : 1;
				}
			}
		}
		robotSync<L>();

		//	Inward pass, from the leaves: U = IA S, D, u, and the articulated
		//	inertia and bias force passed to the parent, Ia = IA - U U^T / D and
		//	pa = pA + Ia c + U u / D (all about the body's point, Ia and pa then
		//	moved to the parent's; U too stays about the body's point, see RESPONSE).
		Vec U[B];
		float invD[B], u[B];
#pragma unroll
		for (int j = 0; j < B; ++j)
		{
			U[j] = zero();
			invD[j] = u[j] = 0.f;
		}
		for (int level = m.maxDepth; level >= 1; --level)
		{
#pragma unroll
			for (int j = 0; j < B; ++j)
			{
				if (depth[j] != level)
					continue;
				float ia[kInertiaFloats + 6];
				gather(x, childStart, children, body[j], ia);
				const Vec pA = load(ia + kInertiaFloats);
				const Vec So = motionTo(S[j], pos[j]);
				U[j] = mulInertia(ia, So);
				float D = dot(So, U[j]) + armature[j];
				if (stop[j])
				{
					//	the stop's implicit spring and damper (see the header): the default ones, or of the model's
					//	ERP and CFM; then stopAt holds its force, and freeInvD the joint's 1 / D without it, for the
					//	stop's share of qdd
					float k, d;
					if (m.stopErp > 0.f)
					{
						const float cfm = m.stopCfm, erp = fminf(m.stopErp, 1.f - cfm);
						k = erp / cfm * D / (h * h);
						d = ((1.f - erp) / cfm - 1.f) * D / h;
					}
					else
					{
						k = (stop[j] == 2 ? 5.25f : 20.f) * D / (h * h);
						d = (stop[j] == 2 ? 20.f : 0.f) * D / h;
					}
					freeInvD[j] = D > 0.f ? 1.f / D : 0.f;
					float error = stopAt[j] - qv[j];
					if (ball[j].y > 0 && D > 0.f)
					{
						//	a ball's stop moves its joint back at most at kBallStopSpeed: its coordinate can be far past an
						//	end (or jump, where the rotation vector flips at pi)
						const float kk = k * h * h / D, erp = kk / (1.f + kk + d * h / D);
						const float most = kBallStopSpeed * h / fmaxf(erp, 1e-3f);
						error = fminf(fmaxf(error, -most), most);
					}
					if (m.stopSplit && stop[j] == 2)
					{
						//	a split stop past its end: its damping here, its pull back in the push pass below
						pushForce[j] = k * error;
						stopAt[j] = -(h * k + d) * qdv[j];
					}
					else
						stopAt[j] = k * (error - h * qdv[j]) - d * qdv[j];
					force[j] += stopAt[j];
					D += h * d + h * h * k;
				}
				if (speedAt[j] != 0.f)
				{
					//	the speed stop's implicit damper toward its speed (see the header)
					const float cfm = m.stopErp > 0.f ? m.stopCfm : kSpeedStopCfm;
					const float d = (1.f / cfm - 1.f) * D / h;
					force[j] += d * (speedAt[j] - qdv[j]);
					D += h * d;
				}
				invD[j] = D > 0.f ? 1.f / D : 0.f;
				u[j] = force[j] - dot(So, pA);
				subtractOuter(ia, U[j], invD[j]);
				const Vec pa = add(add(pA, mulInertia(ia, motionTo(c[j], pos[j]))), scale(u[j] * invD[j], U[j]));
				shiftInertia(ia, dpar[j]);
				float* xi = x + body[j] * kExchange;
#pragma unroll
				for (int e = 0; e < kInertiaFloats; ++e)
					xi[kXIA + e] = ia[e];
				store(xi + kXPA, forceFrom(pa, dpar[j]));
			}
			robotSync<L>();
		}

		//	The base: a floating one's acceleration from its articulated inertia,
		//	with its Cholesky factor (lane 0).
		float factor[kInertiaFloats];
		Vec a0 = zero(), baseQdd = zero();
		if (lane == 0 && m.floating)
		{
			float ia[kInertiaFloats + 6];
			gather(x, childStart, children, 0, ia);
			choleskyInertia(ia, factor);
			a0 = scale(-1.f, choleskySolve(factor, load(ia + kInertiaFloats)));
			//	qdd of the base: the angular acceleration, and the acceleration of its
			//	origin (the reference point), a0.v + w x v
			baseQdd = Vec{a0.w, add(a0.v, cross3(v[0].w, v[0].v))};
		}
		robotSync<L>();
		if (lane == 0)
			store(x + kXA, a0);
		robotSync<L>();

		//	Outward pass, from the base: the joint accelerations (each body's about
		//	its point, from its parent's about the parent's).
		float qdd[B];
#pragma unroll
		for (int j = 0; j < B; ++j)
			qdd[j] = 0.f;
		for (int level = 1; level <= m.maxDepth; ++level)
		{
#pragma unroll
			for (int j = 0; j < B; ++j)
			{
				if (depth[j] != level)
					continue;
				const Vec a =
					add(motionTo(load(x + parent[j] * kExchange + kXA), dpar[j]), motionTo(c[j], pos[j]));
				const float aU = dot(a, U[j]);
				qdd[j] = (u[j] - aU) * invD[j];
				//	the stop's share of qdd, the parent held: less the qdd without its force and inertia
				r.stops[baseDofs + body[j] - 1] = stop[j] ? qdd[j] - (u[j] - stopAt[j] - aU) * freeInvD[j] : 0.f;
				store(x + body[j] * kExchange + kXA, add(a, scale(qdd[j], motionTo(S[j], pos[j]))));
			}
			robotSync<L>();
		}

#pragma unroll
		for (int j = 0; j < B; ++j)
		{
			if (depth[j] <= 0)
				continue;
			const int d = baseDofs + body[j] - 1;
			r.qdd[d] = qdd[j];
			if (flags & APPLY_QDD)
				qd[d] += h * qdd[j];
			if (flags & RESPONSE)
			{
				//	(U about the reference point, as the contact rows take it)
				float* out = r.response + 7 * body[j];
				store(out, forceFrom(U[j], pos[j]));
				out[6] = invD[j];
			}
		}
		if (lane == 0)
		{
			if (m.floating)
			{
				float base[6];
				store(base, baseQdd);
				for (int k = 0; k < 6; ++k)
				{
					r.qdd[k] = base[k];
					if (flags & APPLY_QDD)
						qd[k] += h * base[k];
				}
			}
			if (flags & RESPONSE)
			{
				float* out = r.response + 7 * numBodies;
				for (int e = 0; e < kInertiaFloats; ++e)
					out[e] = m.floating ? factor[e] : 0.f;
				store3(out + kInertiaFloats, ref);
			}
		}

		if (m.stopSplit)
		{
			//	Split stops (see the header): the pulls of the stops past their ends as forces through the articulated
			//	inertias above (U, D with the stops' share, the base's factor), without velocities or gravity - an
			//	inward pass of their bias forces (into the exchange's bias, which the outward pass is done with), the
			//	base's acceleration, an outward pass of the accelerations - h of which are the push velocities.
			bool pushing = false;
#pragma unroll
			for (int j = 0; j < B; ++j)
				pushing = pushing || pushForce[j] != 0.f;
			if (L == 1 ? pushing : __any_sync(0xffffffffu, pushing))
			{
				float uPush[B];
#pragma unroll
				for (int j = 0; j < B; ++j)
					uPush[j] = 0.f;
				for (int level = m.maxDepth; level >= 1; --level)
				{
#pragma unroll
					for (int j = 0; j < B; ++j)
					{
						if (depth[j] != level)
							continue;
						Vec pA = zero();
						for (int k = childStart[body[j]]; k < childStart[body[j] + 1]; ++k)
							pA = add(pA, load(x + children[k] * kExchange + kXPA));
						uPush[j] = pushForce[j] - dot(motionTo(S[j], pos[j]), pA);
						store(x + body[j] * kExchange + kXPA,
							  forceFrom(add(pA, scale(uPush[j] * invD[j], U[j])), dpar[j]));
					}
					robotSync<L>();
				}
				Vec a0Push = zero();
				if (lane == 0 && m.floating)
				{
					Vec pA = zero();
					for (int k = childStart[0]; k < childStart[1]; ++k)
						pA = add(pA, load(x + children[k] * kExchange + kXPA));
					a0Push = scale(-1.f, choleskySolve(factor, pA));
				}
				robotSync<L>();
				if (lane == 0)
					store(x + kXPush, a0Push);
				robotSync<L>();
				for (int level = 1; level <= m.maxDepth; ++level)
				{
#pragma unroll
					for (int j = 0; j < B; ++j)
					{
						if (depth[j] != level)
							continue;
						const Vec a = motionTo(load(x + parent[j] * kExchange + kXPush), dpar[j]);
						const float qddPush = (uPush[j] - dot(a, U[j])) * invD[j];
						r.push[baseDofs + body[j] - 1] = h * qddPush;
						store(x + body[j] * kExchange + kXPush, add(a, scale(qddPush, motionTo(S[j], pos[j]))));
					}
					robotSync<L>();
				}
				if (lane == 0 && m.floating)
				{
					//	(the base's: its angular velocity and its origin's, the reference point's)
					float base[6];
					store(base, scale(h, a0Push));
					for (int k = 0; k < 6; ++k)
						r.push[k] = base[k];
				}
			}
			else
				for (int k = lane; k < m.numDofs; k += L)
					r.push[k] = 0.f;
		}
		else if (t.splitPush)
		{
			//	(the contacts' split push adds to them, from zero)
			for (int k = lane; k < m.numDofs; k += L)
				r.push[k] = 0.f;
		}
	}

	if (flags & AXES)
	{
		//	the motion vectors about the robot frame's origin: v - w x ref
#pragma unroll
		for (int j = 0; j < B; ++j)
			if (depth[j] > 0)
				store(r.axis + 6 * (baseDofs + body[j] - 1), Vec{S[j].w, sub(S[j].v, cross3(S[j].w, ref))});
		for (int k = lane; m.floating && k < 6; k += L)
		{
			//	the base: (e, ref x e) for its angular velocity, (0, e) for its origin's
			float e[3] = {0.f, 0.f, 0.f};
			e[k % 3] = 1.f;
			const float3 a = make_float3(e[0], e[1], e[2]);
			store(r.axis + 6 * k, k < 3 ? Vec{a, cross3(ref, a)} : Vec{make_float3(0.f, 0.f, 0.f), a});
		}
	}

	if (flags & LINKS)
	{
		//	the bodies' poses, for the links of other lanes
		robotSync<L>();
#pragma unroll
		for (int j = 0; j < B; ++j)
		{
			if (depth[j] < 0)
				continue;
			float* xi = x + body[j] * kExchange;
			storeQuat(xi + kXQuat, quat[j]);
			store3(xi + kXPos, pos[j]);
		}
		robotSync<L>();
		const Link* links = t.links + m.firstLink;
		for (int l = lane; l < m.numLinks; l += L)
		{
			const Link link = links[l];
			const float* xb = x + link.body * kExchange;
			const Quat o = loadQuat(xb + kXQuat);
			const float3 p = add(add(ref, load3(xb + kXPos)), rotate(o, v3(link.translation)));
			const Quat lo = normalize(mulQuat(o, quatOf(link.rotation)));
			float* out = r.links + 7 * l;
			store3(out, p);
			storeQuat(out + 3, lo);
		}
	}
}

template <int B, int Flags>
void launchFlags(const Tables& t, int flags, float h, float3 gravity, float offset, cudaStream_t stream)
{
	const size_t perRobot = scratchFloats(t.maxBodies) * sizeof(float);
#ifdef B4_CPU
	//	a robot to a thread, all its bodies (32 B) that thread's: the passes over the tree's levels with no warp to
	//	synchronize, whose fibers would switch at every level (set_cpu_options(robots="kernels"): the warps)
	const int path = mmp_cpu::path(mmp_cpu::kCpuRobots);
	if (path != mmp_cpu::kCpuPathKernels)
	{
		//	(a robot to a thread is a launch of few threads, each a whole robot's step: on the pool from 4 robots;
		//	robots="serial": all by the launching thread)
		mmp_cpu::PoolFrom robotsPerThread(path == mmp_cpu::kCpuPathSerial ? ~(size_t)0 : 4);
		//	(a robot of up to 16 bodies, as the quadrupeds: their slots, not a warp's 32)
		if (B == 1 && t.maxBodies <= 16)
			B4_LAUNCH((stepKernel<16, Flags, 1>), t.numRobots, 1, perRobot, stream)(t, flags, h, gravity, offset);
		else
			B4_LAUNCH((stepKernel<32 * B, Flags, 1>), t.numRobots, 1, perRobot, stream)(t, flags, h, gravity, offset);
		return;
	}
#endif
	int warps = kMaxWarps;
	while (warps > 1 && warps * perRobot > kDefaultShared)
		--warps;
	const size_t bytes = warps * perRobot;
	if (bytes > kDefaultShared)
	{
		const cudaError_t e =
			cudaFuncSetAttribute(stepKernel<B, Flags>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes);
		if (e != cudaSuccess)
		{
			b4_ReportErrorf(B4_ERR_CUDA, "robots with %d bodies need %zu bytes of shared memory: %s",
							t.maxBodies, bytes, cudaGetErrorString(e));
			return;
		}
	}
	const int blocks = (t.numRobots + warps - 1) / warps;
	B4_LAUNCH_COOP((stepKernel<B, Flags>), blocks, warps * 32, bytes, stream)(t, flags, h, gravity, offset);
}

//	The sub-steps' two launches compiled for their flags: the dynamics of a sub-step after the first
//	(b4_GpuArticulationsCUDA::predict), and the advance (integration, kinematics, axes, links). 16,384
//	humanoids: 89 -> 79 and 48 -> 37 us. The advance computes bit for bit what the runtime-flags kernel does; the
//	dynamics, whose multiplies and adds are contracted differently, agrees with it to rounding.
template <int B>
void launch(const Tables& t, int flags, float h, float3 gravity, float offset, cudaStream_t stream)
{
	if (flags == (DYNAMICS | APPLY_QDD))
		launchFlags<B, DYNAMICS | APPLY_QDD>(t, flags, h, gravity, offset, stream);
	else if (flags == (INTEGRATE | KINEMATICS | AXES | LINKS))
		launchFlags<B, INTEGRATE | KINEMATICS | AXES | LINKS>(t, flags, h, gravity, offset, stream);
	else
		launchFlags<B, -1>(t, flags, h, gravity, offset, stream);
}

}  // namespace

size_t scratchBytes(int maxBodies) { return scratchFloats(maxBodies) * sizeof(float); }

void step(const Tables& t, int flags, float h, float3 gravity, float offset, cudaStream_t stream)
{
	if (t.numRobots <= 0)
		return;
	//	bodies per lane
	if (t.maxBodies <= 32)
		launch<1>(t, flags, h, gravity, offset, stream);
	else if (t.maxBodies <= 64)
		launch<2>(t, flags, h, gravity, offset, stream);
	else if (t.maxBodies <= 128)
		launch<4>(t, flags, h, gravity, offset, stream);
	else if (t.maxBodies <= kMaxBodies)
		launch<9>(t, flags, h, gravity, offset, stream);
	else
		b4_ReportErrorf(B4_ERR_INVALID_ARG, "robots have at most %d bodies (a model has %d)", kMaxBodies, t.maxBodies);
}

void advanceClock(float* clock, float dt, cudaStream_t stream) { B4_LAUNCH(advanceClockKernel, 1, 1, 0, stream)(clock, dt); }

}  // namespace robot
}  // namespace b4_cuda
