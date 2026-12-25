// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of bullet4/rigidbody/kernels/jointSolver.cl
Originally written by Erwin Coumans.
*/
#include "joint_solver_cuda.h"
#include "bullet4/shared/solver_grid.h"
#include "independent_groups_cuda.cuh"

namespace b4_cuda
{
using namespace joint;

namespace
{
#define MOTIONCLAMP 100000  //unused, for debugging/safety in case constraint solver fails
#define B4_JOINT_INFINITY 1e30f

__device__ __forceinline__ float dot3F4(b4_cuFloat4 a, b4_cuFloat4 b)
{
	b4_cuFloat4 a1 = b4_cuMakeFloat4(a.x, a.y, a.z, 0.f);
	b4_cuFloat4 b1 = b4_cuMakeFloat4(b.x, b.y, b.z, 0.f);
	return dot(a1, b1);
}

__device__ __forceinline__ b4_cuFloat4 b4_cuMtMul1(Matrix3x3 a, b4_cuFloat4 b)
{
	b4_cuFloat4 ans;
	ans.x = dot3F4(a.m_row[0], b);
	ans.y = dot3F4(a.m_row[1], b);
	ans.z = dot3F4(a.m_row[2], b);
	ans.w = 0.f;
	return ans;
}

__device__ __forceinline__ b4_cuFloat4 b4_cuMtMul3(b4_cuFloat4 a, Matrix3x3 b)
{
	b4_cuFloat4 colx = b4_cuMakeFloat4(b.m_row[0].x, b.m_row[1].x, b.m_row[2].x, 0);
	b4_cuFloat4 coly = b4_cuMakeFloat4(b.m_row[0].y, b.m_row[1].y, b.m_row[2].y, 0);
	b4_cuFloat4 colz = b4_cuMakeFloat4(b.m_row[0].z, b.m_row[1].z, b.m_row[2].z, 0);

	b4_cuFloat4 ans;
	ans.x = dot3F4(a, colx);
	ans.y = dot3F4(a, coly);
	ans.z = dot3F4(a, colz);
	return ans;
}

__device__ __forceinline__ b4_cuFloat4 cross3(b4_cuFloat4 a, b4_cuFloat4 b) { return cross(a, b); }

__device__ __forceinline__ b4_cuFloat4 fastNormalize4(b4_cuFloat4 v)
{
	v = b4_cuMakeFloat4(v.x, v.y, v.z, 0.f);
	return fast_normalize(v);
}

__device__ __forceinline__ Quaternion qtInvert(Quaternion q) { return b4_cuMakeFloat4(-q.x, -q.y, -q.z, q.w); }

__device__ __forceinline__ Quaternion qtMul(Quaternion a, Quaternion b)
{
	Quaternion ans;
	ans = cross3(a, b);
	ans += a.w * b + b.w * a;
	ans.w = a.w * b.w - dot3F4(a, b);
	return ans;
}

__device__ __forceinline__ Quaternion qtNormalize(Quaternion in) { return fastNormalize4(in); }

__device__ __forceinline__ b4_cuFloat4 qtRotate(Quaternion q, b4_cuFloat4 vec)
{
	Quaternion qInv = qtInvert(q);
	b4_cuFloat4 vcpy = vec;
	vcpy.w = 0.f;
	b4_cuFloat4 out = qtMul(qtMul(q, vcpy), qInv);
	return out;
}

__device__ __forceinline__ void internalApplyImpulse(b4_GpuSolverBody* body, b4_cuFloat4 linearComponent,
													 b4_cuFloat4 angularComponent, float impulseMagnitude)
{
	// Static bodies can be shared by simultaneous joints; never write them.
	if (body->m_invMass.x == 0.f) return;
	body->m_deltaLinearVelocity += linearComponent * impulseMagnitude * body->m_linearFactor;
	body->m_deltaAngularVelocity += angularComponent * (impulseMagnitude * body->m_angularFactor);
}

__device__ __forceinline__ void resolveSingleConstraintRowGeneric(b4_GpuSolverBody* body1, b4_GpuSolverBody* body2,
												  b4_SolverConstraint* c)
{
	float deltaImpulse = c->m_rhs - c->m_appliedImpulse * c->m_cfm;
	float deltaVel1Dotn = dot3F4(c->m_contactNormal, body1->m_deltaLinearVelocity) +
						  dot3F4(c->m_relpos1CrossNormal, body1->m_deltaAngularVelocity);
	float deltaVel2Dotn = -dot3F4(c->m_contactNormal, body2->m_deltaLinearVelocity) +
						  dot3F4(c->m_relpos2CrossNormal, body2->m_deltaAngularVelocity);

	deltaImpulse -= deltaVel1Dotn * c->m_jacDiagABInv;
	deltaImpulse -= deltaVel2Dotn * c->m_jacDiagABInv;

	float sum = c->m_appliedImpulse + deltaImpulse;
	if (sum < c->m_lowerLimit)
	{
		deltaImpulse = c->m_lowerLimit - c->m_appliedImpulse;
		c->m_appliedImpulse = c->m_lowerLimit;
	}
	else if (sum > c->m_upperLimit)
	{
		deltaImpulse = c->m_upperLimit - c->m_appliedImpulse;
		c->m_appliedImpulse = c->m_upperLimit;
	}
	else
	{
		c->m_appliedImpulse = sum;
	}

	internalApplyImpulse(body1, c->m_contactNormal * body1->m_invMass, c->m_angularComponentA, deltaImpulse);
	internalApplyImpulse(body2, -c->m_contactNormal * body2->m_invMass, c->m_angularComponentB, deltaImpulse);
}

__device__ __forceinline__ void solveJointRows(b4_GpuSolverBody* bodies, b4_SolverConstraint* rows,
	unsigned int offset, unsigned int count)
{
	if (!count) return;
	const int a = rows[offset].m_solverBodyIdA, b = rows[offset].m_solverBodyIdB;
	if (a == b)
	{
		// Preserve aliasing semantics for a constraint attached to itself.
		for (unsigned int i = 0; i < count; ++i)
			resolveSingleConstraintRowGeneric(&bodies[a], &bodies[b], &rows[offset + i]);
		return;
	}
	// A batch owns both dynamic bodies until its barrier. Keep velocities and
	// factors in registers across all 3/5/6 rows, as the contact solver already
	// does across a manifold. Only impulses and final velocities change.
	b4_GpuSolverBody bodyA = bodies[a], bodyB = bodies[b];
	for (unsigned int i = 0; i < count; ++i)
	{
		b4_SolverConstraint row = rows[offset + i];
		resolveSingleConstraintRowGeneric(&bodyA, &bodyB, &row);
		rows[offset + i].m_appliedImpulse = row.m_appliedImpulse;
	}
	if (bodyA.m_invMass.x != 0.f)
	{
		bodies[a].m_deltaLinearVelocity = bodyA.m_deltaLinearVelocity;
		bodies[a].m_deltaAngularVelocity = bodyA.m_deltaAngularVelocity;
	}
	if (bodyB.m_invMass.x != 0.f)
	{
		bodies[b].m_deltaLinearVelocity = bodyB.m_deltaLinearVelocity;
		bodies[b].m_deltaAngularVelocity = bodyB.m_deltaAngularVelocity;
	}
}

// Use unwrapped coordinates when checking distance: distant endpoints that
// alias into adjacent wrapped cells must still go through the overflow pass.
__global__ void setJointBatchKeysImpl(b4_GpuGenericConstraint* constraints,
	b4_RigidBodyCL* bodies, int count, float scale, b4_cuInt4 split,
	b4_cuContact4Data* records, b4_cuInt2* keys, const int* bodyGroups, int numGroups)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	keys[i] = {-1, i};
	if (i >= count) return;
	const int a = constraints[i].m_rbA, b = constraints[i].m_rbB;
	const bool staticA = bodies[a].m_invMass == 0.f;
	const bool staticB = bodies[b].m_invMass == 0.f;
	b4_cuContact4Data record = {};
	// Encode static body zero without the ambiguous negative-zero convention.
	// These IDs are used only for conflict detection, never to access bodies.
	record.m_bodyAPtrAndSignBit = staticA ? -1 : a;
	record.m_bodyBPtrAndSignBit = staticB ? -1 : b;
	record.m_childIndexA = i;
	records[i] = record;
	if (bodyGroups)
	{
		keys[i].x = b4_independentConstraintGroup(a, b, staticA, staticB, bodyGroups, numGroups);
		return;
	}
	b4_cuInt4 ca = b4_cuSolverGridCoordinates(bodies[a].m_pos, scale);
	b4_cuInt4 cb = b4_cuSolverGridCoordinates(bodies[b].m_pos, scale);
	if (staticA) ca = cb;
	if (staticB) cb = ca;
	int cell = split.x * split.y * split.z;
	// For short joints, an endpoint's incident cells can only be its own cell
	// or one cell lower on each axis. Distinct such cells have different
	// checkerboard colours, even after power-of-two wrapping. Long joints
	// cannot satisfy that invariant and are solved in a separate overflow pass.
	if (abs(ca.x - cb.x) <= 1 && abs(ca.y - cb.y) <= 1 && abs(ca.z - cb.z) <= 1)
	{
		const int x = min(ca.x, cb.x) & (split.x - 1);
		const int y = min(ca.y, cb.y) & (split.y - 1);
		const int z = min(ca.z, cb.z) & (split.z - 1);
		cell = x + y * split.x + z * split.x * split.y;
	}
	keys[i].x = cell;
}

template<int SolveWidth>
__global__ __launch_bounds__(SolveWidth) void solveJointCellsImpl(b4_GpuSolverBody* bodies, b4_SolverConstraint* rows,
	unsigned int* rowCounts, unsigned int* rowOffsets, b4_GpuGenericConstraint* constraints,
	b4_cuContact4Data* records, const unsigned int* counts, const unsigned int* offsets,
	const int* batches, b4_cuInt4 split, int colour)
{
	const int group = blockIdx.x;
	int cell = split.x * split.y * split.z;
	if (colour < 8)
	{
		const int z = (group / (split.x * split.y / 4)) * 2 + ((colour & 4) >> 2);
		const int rem = group % (split.x * split.y / 4);
		const int y = (rem / (split.x / 2)) * 2 + ((colour & 2) >> 1);
		const int x = (rem % (split.x / 2)) * 2 + (colour & 1);
		cell = x + y * split.x + z * split.x * split.y;
	}
	const int end = offsets[cell] + counts[cell];
	int index = offsets[cell] + threadIdx.x;
	for (int batch = 0; batch < batches[cell]; ++batch)
	{
		for (; index < end && records[index].m_batchIdx == batch; index += SolveWidth)
		{
			const int joint = records[index].m_childIndexA;
			if (!(constraints[joint].m_flags & B4_CONSTRAINT_FLAG_ENABLED)) continue;
			solveJointRows(bodies, rows, rowOffsets[joint], rowCounts[joint]);
		}
		if (SolveWidth == 32) __syncwarp();
		else __syncthreads();
	}
}

__global__ void solveJointConstraintRowsImpl(b4_GpuSolverBody* solverBodies, b4_BatchConstraint* batchConstraints,
											 b4_SolverConstraint* rows, unsigned int* numConstraintRowsInfo1,
											 unsigned int* rowOffsets, b4_GpuGenericConstraint* constraints,
											 int batchOffset, int numConstraintsInBatch)
{
	int b = get_global_id(0);
	if (b >= numConstraintsInBatch)
		return;

	b4_BatchConstraint* c = &batchConstraints[b + batchOffset];
	int originalConstraintIndex = c->m_originalConstraintIndex;
	if (constraints[originalConstraintIndex].m_flags & B4_CONSTRAINT_FLAG_ENABLED)
	{
		int numConstraintRows = numConstraintRowsInfo1[originalConstraintIndex];
		int rowOffset = rowOffsets[originalConstraintIndex];
		for (int jj = 0; jj < numConstraintRows; jj++)
		{
			b4_SolverConstraint* constraint = &rows[rowOffset + jj];
			resolveSingleConstraintRowGeneric(&solverBodies[constraint->m_solverBodyIdA],
											  &solverBodies[constraint->m_solverBodyIdB], constraint);
		}
	}
}

__global__ void initSolverBodiesImpl(b4_GpuSolverBody* solverBodies, b4_RigidBodyCL* bodiesCL, int numBodies)
{
	int i = get_global_id(0);
	if (i >= numBodies)
		return;

	b4_GpuSolverBody* solverBody = &solverBodies[i];
	b4_RigidBodyCL* bodyCL = &bodiesCL[i];

	solverBody->m_deltaLinearVelocity = b4_cuMakeFloat4(0.f, 0.f, 0.f, 0.f);
	solverBody->m_deltaAngularVelocity = b4_cuMakeFloat4(0.f, 0.f, 0.f, 0.f);
	solverBody->m_pushVelocity = b4_cuMakeFloat4(0.f, 0.f, 0.f, 0.f);
	solverBody->m_pushVelocity = b4_cuMakeFloat4(0.f, 0.f, 0.f, 0.f);
	solverBody->m_invMass = b4_cuMakeFloat4(bodyCL->m_invMass, bodyCL->m_invMass, bodyCL->m_invMass, 0.f);
	solverBody->m_originalBodyIndex = i;
	solverBody->m_angularFactor = b4_cuMakeFloat4(1, 1, 1, 0);
	solverBody->m_linearFactor = b4_cuMakeFloat4(1, 1, 1, 0);
	solverBody->m_linearVelocity = bodyCL->m_linVel;
	solverBody->m_angularVelocity = bodyCL->m_angVel;
}

__global__ void breakViolatedConstraintsKernelImpl(b4_GpuGenericConstraint* constraints,
												   unsigned int* numConstraintRows, unsigned int* rowOffsets,
												   b4_SolverConstraint* rows, int numConstraints)
{
	int cid = get_global_id(0);
	if (cid >= numConstraints)
		return;
	int numRows = numConstraintRows[cid];
	if (numRows)
	{
		for (int i = 0; i < numRows; i++)
		{
			int rowIndex = rowOffsets[cid] + i;
			float breakingThreshold = constraints[cid].m_breakingImpulseThreshold;
			if (fabsf(rows[rowIndex].m_appliedImpulse) >= breakingThreshold)
			{
				constraints[cid].m_flags = 0;  //&= ~B4_CONSTRAINT_FLAG_ENABLED;
			}
		}
	}
}

__global__ void getInfo1KernelImpl(unsigned int* infos, b4_GpuGenericConstraint* constraints, int numConstraints)
{
	int i = get_global_id(0);
	if (i >= numConstraints)
		return;

	b4_GpuGenericConstraint* constraint = &constraints[i];

	switch (constraint->m_constraintType)
	{
		case B4_GPU_POINT2POINT_CONSTRAINT_TYPE:
		{
			infos[i] = 3;
			break;
		}
		case B4_GPU_FIXED_CONSTRAINT_TYPE:
		{
			infos[i] = 6;
			break;
		}
		case B4_GPU_SLIDER_CONSTRAINT_TYPE:
		case B4_GPU_HINGE_CONSTRAINT_TYPE:
		{
			// Five bilateral rows leave one hinge rotation or slider translation
			// free; an optional sixth row drives it with a bounded motor.
			infos[i] = (constraint->m_flags & B4_CONSTRAINT_FLAG_MOTOR) ? 6 : 5;
			break;
		}
		case B4_GPU_SOFT_DISTANCE_CONSTRAINT_TYPE:
		{
			// As solveSoftDistanceJoint: a rigid or spring row (none with a limit and no spring), two limit rows,
			// a motor row.
			const int flags = constraint->m_flags;
			const bool spring = (flags & B4_CONSTRAINT_FLAG_SPRING) && constraint->m_spring.x > 0.f;
			const bool limit = (flags & B4_CONSTRAINT_FLAG_LIMIT) != 0;
			const bool motor = (flags & B4_CONSTRAINT_FLAG_MOTOR) && constraint->m_motor.w > 0.f;
			infos[i] = (spring || !limit ? 1 : 0) + (limit ? 2 : 0) + (motor ? 1 : 0);
			break;
		}
		default:
		{
			// Gear, rack and pinion, D6, motion lock, motor, wheel: soft step only (soft_joint_solver_cuda.cuh), no
			// rows in this classic PGS path. (Written: the counts' buffer is not cleared.)
			infos[i] = 0;
		}
	}
}

__global__ void initBatchConstraintsKernelImpl(unsigned int* numConstraintRows, unsigned int* rowOffsets,
											   b4_BatchConstraint* batchConstraints,
											   b4_GpuGenericConstraint* constraints, b4_RigidBodyCL* bodies,
											   int numConstraints)
{
	int i = get_global_id(0);
	if (i >= numConstraints)
		return;

	int rbA = constraints[i].m_rbA;
	int rbB = constraints[i].m_rbB;

	batchConstraints[i].m_bodyAPtrAndSignBit = bodies[rbA].m_invMass != 0.f ? rbA : -rbA;
	batchConstraints[i].m_bodyBPtrAndSignBit = bodies[rbB].m_invMass != 0.f ? rbB : -rbB;
	batchConstraints[i].m_batchId = -1;
	batchConstraints[i].m_originalConstraintIndex = i;
}

//	The jacobian views into the constraint rows. The .cl declares these as
//	unions of __global float4*/__global float*; CUDA has one address space, so
//	the union collapses to a pair of aliasing pointers.
struct b4_GpuConstraintInfo2
{
	float fps, erp;

	union
	{
		b4_cuFloat4* m_J1linearAxisFloat4;
		float* m_J1linearAxis;
	};
	union
	{
		b4_cuFloat4* m_J1angularAxisFloat4;
		float* m_J1angularAxis;
	};
	union
	{
		b4_cuFloat4* m_J2linearAxisFloat4;
		float* m_J2linearAxis;
	};
	union
	{
		b4_cuFloat4* m_J2angularAxisFloat4;
		float* m_J2angularAxis;
	};
	int rowskip;

	float* m_constraintError;
	float* cfm;

	float* m_lowerLimit;
	float* m_upperLimit;

	int* findex;
	int m_numIterations;

	float m_damping;

	//	A soft row's (a spring's) mass and impulse scales (Box2D's soft step): its effective mass is scaled by
	//	rowMassScale and its accumulated impulse fed back by rowImpulseScale, its error (m_constraintError) already
	//	the spring's bias. rowImpulseScale 0: a rigid row.
	float rowMassScale[6];
	float rowImpulseScale[6];
};

//	A spring of `hertz` and `dampingRatio` on a row, as the soft step's (capped at a quarter of the step rate):
//	returns the bias rate (1/s) of its error, and sets the row's scales.
__device__ float softRow(b4_GpuConstraintInfo2* info, int row, float hertz, float dampingRatio)
{
	const float h = 1.f / info->fps;
	const float omega = 6.28318531f * fminf(hertz, .25f * info->fps), a1 = 2.f * dampingRatio + h * omega;
	const float a2 = h * omega * a1, a3 = 1.f / (1.f + a2);
	info->rowMassScale[row] = a2 * a3;
	info->rowImpulseScale[row] = a3;
	return omega / a1;
}

__device__ void getSkewSymmetricMatrix(b4_cuFloat4 vecIn, b4_cuFloat4* v0, b4_cuFloat4* v1, b4_cuFloat4* v2)
{
	*v0 = b4_cuMakeFloat4(0., -vecIn.z, vecIn.y, 0.f);
	*v1 = b4_cuMakeFloat4(vecIn.z, 0., -vecIn.x, 0.f);
	*v2 = b4_cuMakeFloat4(-vecIn.y, vecIn.x, 0.f, 0.f);
}

__device__ void getInfo2Point2Point(b4_GpuGenericConstraint* constraint, b4_GpuConstraintInfo2* info,
									b4_RigidBodyCL* bodies)
{
	b4_cuFloat4 posA = bodies[constraint->m_rbA].m_pos;
	Quaternion rotA = bodies[constraint->m_rbA].m_quat;

	b4_cuFloat4 posB = bodies[constraint->m_rbB].m_pos;
	Quaternion rotB = bodies[constraint->m_rbB].m_quat;

	// anchor points in global coordinates with respect to body PORs.

	// set jacobian
	info->m_J1linearAxis[0] = 1;
	info->m_J1linearAxis[info->rowskip + 1] = 1;
	info->m_J1linearAxis[2 * info->rowskip + 2] = 1;

	b4_cuFloat4 a1 = qtRotate(rotA, constraint->m_pivotInA);

	{
		b4_cuFloat4* angular0 = (b4_cuFloat4*)(info->m_J1angularAxis);
		b4_cuFloat4* angular1 = (b4_cuFloat4*)(info->m_J1angularAxis + info->rowskip);
		b4_cuFloat4* angular2 = (b4_cuFloat4*)(info->m_J1angularAxis + 2 * info->rowskip);
		b4_cuFloat4 a1neg = -a1;
		getSkewSymmetricMatrix(a1neg, angular0, angular1, angular2);
	}
	if (info->m_J2linearAxis)
	{
		info->m_J2linearAxis[0] = -1;
		info->m_J2linearAxis[info->rowskip + 1] = -1;
		info->m_J2linearAxis[2 * info->rowskip + 2] = -1;
	}

	b4_cuFloat4 a2 = qtRotate(rotB, constraint->m_pivotInB);

	{
		b4_cuFloat4* angular0 = (b4_cuFloat4*)(info->m_J2angularAxis);
		b4_cuFloat4* angular1 = (b4_cuFloat4*)(info->m_J2angularAxis + info->rowskip);
		b4_cuFloat4* angular2 = (b4_cuFloat4*)(info->m_J2angularAxis + 2 * info->rowskip);
		getSkewSymmetricMatrix(a2, angular0, angular1, angular2);
	}

	// set right hand side
	float currERP = info->erp;

	float k = info->fps * currERP;
	if (constraint->m_constraintType == B4_GPU_POINT2POINT_CONSTRAINT_TYPE &&
		(constraint->m_flags & B4_CONSTRAINT_FLAG_POINT_SPRING) && constraint->m_springStiffness < 0.f)
	{
		//	setPointJointSpring's (m_springStiffness = -hertz, m_springDamping = the damping ratio), in every sweep
		for (int r = 0; r < 3; ++r)
			k = softRow(info, r, -constraint->m_springStiffness, constraint->m_springDamping);
	}
	int j;
	b4_cuFloat4 result = a2 + posB - a1 - posA;
	//	The .cl takes `&result` as a float* directly; b4_cuFloat4 exposes the same
	//	four floats through its `s` array.
	float* resultPtr = result.s;

	for (j = 0; j < 3; j++)
	{
		info->m_constraintError[j * info->rowskip] = k * (resultPtr[j]);
	}
}

__device__ Quaternion nearest(Quaternion first, Quaternion qd)
{
	Quaternion diff, sum;
	diff = first - qd;
	sum = first + qd;

	if (dot(diff, diff) < dot(sum, sum))
		return qd;
	return (-qd);
}

__device__ float b4_Acos(float x)
{
	if (x < -1)
		x = -1;
	if (x > 1)
		x = 1;
	return acosf(x);
}

__device__ float getAngle(Quaternion orn)
{
	if (orn.w >= 1.f)
		orn.w = 1.f;
	float s = 2.f * b4_Acos(orn.w);
	return s;
}

__device__ void calculateDiffAxisAngleQuaternion(Quaternion orn0, Quaternion orn1a, b4_cuFloat4* axis, float* angle)
{
	Quaternion orn1 = nearest(orn0, orn1a);

	Quaternion dorn = qtMul(orn1, qtInvert(orn0));
	*axis = b4_cuMakeFloat4(dorn.x, dorn.y, dorn.z, 0.f);

	//check for axis length
	float len = dot3F4(*axis, *axis);
	// acos(w) amplifies rounding around the identity into a spurious
	// angular correction on a rotating slider. The vector part retains it.
	*angle = 2.f * atan2f(sqrtf(len), dorn.w);
	if (len < FLT_EPSILON * FLT_EPSILON)
		*axis = b4_cuMakeFloat4(1, 0, 0, 0);
	else
		*axis /= sqrtf(len);
}

__device__ void getInfo2FixedOrientation(b4_GpuGenericConstraint* constraint, b4_GpuConstraintInfo2* info,
										 b4_RigidBodyCL* bodies, int start_row)
{
	Quaternion worldOrnA = bodies[constraint->m_rbA].m_quat;
	Quaternion worldOrnB = bodies[constraint->m_rbB].m_quat;

	int s = info->rowskip;
	int start_index = start_row * s;

	// 3 rows to make body rotations equal
	info->m_J1angularAxis[start_index] = 1;
	info->m_J1angularAxis[start_index + s + 1] = 1;
	info->m_J1angularAxis[start_index + s * 2 + 2] = 1;
	if (info->m_J2angularAxis)
	{
		info->m_J2angularAxis[start_index] = -1;
		info->m_J2angularAxis[start_index + s + 1] = -1;
		info->m_J2angularAxis[start_index + s * 2 + 2] = -1;
	}

	float currERP = info->erp;
	float k = info->fps * currERP;
	b4_cuFloat4 diff;
	float angle;
	b4_cuFloat4 qrelCur = qtMul(worldOrnA, qtInvert(worldOrnB));
	//	m_relTargetAB is body-relative (R = qA^-1 * qB, see createFixedConstraint): the world-frame target of
	//	qA * qB^-1 for A's current orientation is qA * R^-1 * qA^-1
	const Quaternion worldTarget = qtMul(qtMul(worldOrnA, qtInvert(constraint->m_relTargetAB)), qtInvert(worldOrnA));

	calculateDiffAxisAngleQuaternion(worldTarget, qrelCur, &diff, &angle);
	diff *= -angle;

	float* resultPtr = diff.s;

	for (int j = 0; j < 3; j++)
	{
		info->m_constraintError[(3 + j) * info->rowskip] = k * resultPtr[j];
	}
}

///	Two vectors spanning the plane perpendicular to n, for the hinge's angular
///	rows. n is assumed normalized.
__device__ void jointPlaneSpace(b4_cuFloat4 n, b4_cuFloat4* p, b4_cuFloat4* q)
{
	if (fabsf(n.z) > 0.70710678f)
	{
		//	choose p in the y-z plane
		float a = n.y * n.y + n.z * n.z;
		float k = rsqrtf(a);
		*p = b4_cuMakeFloat4(0.f, -n.z * k, n.y * k, 0.f);
		//	q = n x p
		*q = b4_cuMakeFloat4(a * k, -n.x * p->z, n.x * p->y, 0.f);
	}
	else
	{
		//	choose p in the x-y plane
		float a = n.x * n.x + n.y * n.y;
		float k = rsqrtf(a);
		*p = b4_cuMakeFloat4(-n.y * k, n.x * k, 0.f, 0.f);
		//	q = n x p
		*q = b4_cuMakeFloat4(-n.z * p->y, n.z * p->x, a * k, 0.f);
	}
}

///	The angular half of a hinge: two rows that keep body B's hinge axis aligned
///	with body A's, leaving rotation about the axis itself free.
///
///	p and q span the plane perpendicular to the axis, so constraining the relative
///	angular velocity along both removes exactly the two tilting degrees of
///	freedom. The positional error is `axisA x axisB`, which is zero when the two
///	are parallel and otherwise points along the rotation that would realign them -
///	so its components along p and q are the two row errors.
__device__ void getInfo2HingeAxis(b4_GpuGenericConstraint* constraint, b4_GpuConstraintInfo2* info,
								  b4_RigidBodyCL* bodies, int start_row)
{
	Quaternion rotA = bodies[constraint->m_rbA].m_quat;
	Quaternion rotB = bodies[constraint->m_rbB].m_quat;

	b4_cuFloat4 axisA = fastNormalize4(qtRotate(rotA, constraint->m_axisInA));
	b4_cuFloat4 axisB = fastNormalize4(qtRotate(rotB, constraint->m_axisInB));

	b4_cuFloat4 p, q;
	jointPlaneSpace(axisA, &p, &q);

	const int s = info->rowskip;
	const int start_index = start_row * s;

	info->m_J1angularAxis[start_index + 0] = p.x;
	info->m_J1angularAxis[start_index + 1] = p.y;
	info->m_J1angularAxis[start_index + 2] = p.z;
	info->m_J1angularAxis[start_index + s + 0] = q.x;
	info->m_J1angularAxis[start_index + s + 1] = q.y;
	info->m_J1angularAxis[start_index + s + 2] = q.z;

	if (info->m_J2angularAxis)
	{
		info->m_J2angularAxis[start_index + 0] = -p.x;
		info->m_J2angularAxis[start_index + 1] = -p.y;
		info->m_J2angularAxis[start_index + 2] = -p.z;
		info->m_J2angularAxis[start_index + s + 0] = -q.x;
		info->m_J2angularAxis[start_index + s + 1] = -q.y;
		info->m_J2angularAxis[start_index + s + 2] = -q.z;
	}

	const float k = info->fps * info->erp;
	b4_cuFloat4 u = cross3(axisA, axisB);
	info->m_constraintError[start_row * s] = k * dot3F4(u, p);
	info->m_constraintError[(start_row + 1) * s] = k * dot3F4(u, q);
}

// Position error biases a bounded velocity row, solved together with all five
// structural hinge rows. Positive angles rotate B about A's local hinge axis.
__device__ void getInfo2HingeMotor(b4_GpuGenericConstraint* c, b4_GpuConstraintInfo2* info,
                                 b4_RigidBodyCL* bodies)
{
    const int r = 5 * info->rowskip;
    info->m_lowerLimit[r] = 0.f;
    info->m_upperLimit[r] = 0.f;
    if (!(c->m_flags & B4_CONSTRAINT_FLAG_MOTOR) || c->m_motor.w <= 0.f) return;
    Quaternion qa = bodies[c->m_rbA].m_quat;
    Quaternion qb = bodies[c->m_rbB].m_quat;
    Quaternion relative = qtMul(qtMul(qtInvert(qa), qb), qtInvert(c->m_relTargetAB));
    const float relSign = relative.w < 0.f ? -1.f : 1.f;  // q and -q are the same rotation
    const float angle = 2.f * atan2f(relSign * dot3F4(relative, c->m_axisInA), relSign * relative.w);
    const float delta = c->m_motor.x - angle;
    const float error = atan2f(sinf(delta), cosf(delta));
    const b4_cuFloat4 axis = fastNormalize4(qtRotate(qa, c->m_axisInA));
    info->m_J1angularAxis[r] = -axis.x;
    info->m_J1angularAxis[r+1] = -axis.y;
    info->m_J1angularAxis[r+2] = -axis.z;
    info->m_J2angularAxis[r] = axis.x;
    info->m_J2angularAxis[r+1] = axis.y;
    info->m_J2angularAxis[r+2] = axis.z;
    info->m_constraintError[r] = c->m_motor.y + c->m_motor.z * info->fps * error;
    const float impulse = c->m_motor.w / info->fps;
    info->m_lowerLimit[r] = -impulse;
    info->m_upperLimit[r] = impulse;
}

// createSoftDistanceConstraint's rows (as solveSoftDistanceJoint in the soft step): along the anchors' direction, a
// rigid row at the rest length (the ERP's bias) or a spring's, a lower and an upper limit row (speculative while the
// length is inside), a force-limited motor row. Row value: (vA + wA x rA - vB - wB x rB) . dir = -d(len)/dt.
__device__ void getInfo2SoftDistance(b4_GpuGenericConstraint* c, b4_GpuConstraintInfo2* info, b4_RigidBodyCL* bodies)
{
	const b4_RigidBodyCL& a = bodies[c->m_rbA];
	const b4_RigidBodyCL& b = bodies[c->m_rbB];
	const b4_cuFloat4 ra = qtRotate(a.m_quat, c->m_pivotInA);
	const b4_cuFloat4 rb = qtRotate(b.m_quat, c->m_pivotInB);
	const b4_cuFloat4 d = b.m_pos + rb - a.m_pos - ra;
	const float lenSq = dot3F4(d, d);
	const float len = lenSq > 1e-12f ? sqrtf(lenSq) : 0.f;
	const b4_cuFloat4 dir = len > 1e-6f ? d * (1.f / len) : b4_cuMakeFloat4(0.f, 1.f, 0.f, 0.f);
	const b4_cuFloat4 angularA = cross3(ra, dir), angularB = -cross3(rb, dir);
	const bool spring = (c->m_flags & B4_CONSTRAINT_FLAG_SPRING) && c->m_spring.x > 0.f;
	const bool limit = (c->m_flags & B4_CONSTRAINT_FLAG_LIMIT) != 0;
	const bool motor = (c->m_flags & B4_CONSTRAINT_FLAG_MOTOR) && c->m_motor.w > 0.f;
	const float minLen = c->m_limit.x, maxLen = c->m_limit.y, restLen = c->m_limit.z;
	int row = 0;
	auto axis = [&](float error, float lower, float upper) {
		const int r = row * info->rowskip;
		for (int k = 0; k < 3; ++k)
		{
			info->m_J1linearAxis[r + k] = dir.s[k];
			info->m_J1angularAxis[r + k] = angularA.s[k];
			info->m_J2angularAxis[r + k] = angularB.s[k];
		}
		info->m_constraintError[r] = error;
		info->m_lowerLimit[r] = lower;
		info->m_upperLimit[r] = upper;
		++row;
	};
	if (spring)
	{
		const float bias = softRow(info, row, c->m_spring.x, c->m_spring.y);
		axis(bias * (len - restLen), -B4_JOINT_INFINITY, B4_JOINT_INFINITY);
	}
	else if (!limit)
		axis(info->fps * info->erp * (len - restLen), -B4_JOINT_INFINITY, B4_JOINT_INFINITY);
	if (limit)
	{
		// Min length: a negative impulse pushes the anchors apart. Max length: a positive one pulls them together.
		const float errMin = len - minLen, errMax = len - maxLen;
		axis(errMin < 0.f ? info->fps * info->erp * errMin : errMin * info->fps, -B4_JOINT_INFINITY, 0.f);
		axis(errMax > 0.f ? info->fps * info->erp * errMax : errMax * info->fps, 0.f, B4_JOINT_INFINITY);
	}
	if (motor)
	{
		// d(len)/dt = m_motor.y
		const float impulse = c->m_motor.w / info->fps;
		axis(-c->m_motor.y, -impulse, impulse);
	}
}

// Five bilateral rows lock orientation and translation perpendicular to A's
// rail. A sixth, force-limited row drives displacement along the rail.
__device__ void getInfo2Slider(b4_GpuGenericConstraint* c, b4_GpuConstraintInfo2* info, b4_RigidBodyCL* bodies)
{
    const auto& a = bodies[c->m_rbA];
    const auto& b = bodies[c->m_rbB];
    // Store qA^-1*qB, so the locked orientation follows A under arbitrary
    // world rotations (the rail is not tied to the creation-time world frame).
    b4_cuFloat4 angularError;
    float angle;
    calculateDiffAxisAngleQuaternion(b.m_quat, qtMul(a.m_quat, c->m_relTargetAB), &angularError, &angle);
    for (int k = 0; k < 3; ++k)
    {
        int r = k * info->rowskip;
        info->m_J1angularAxis[r+k] = 1.f;
        info->m_J2angularAxis[r+k] = -1.f;
        info->m_constraintError[r] = -info->fps * info->erp * angle * angularError.s[k];
    }
    b4_cuFloat4 ra = qtRotate(a.m_quat, c->m_pivotInA);
    b4_cuFloat4 rb = qtRotate(b.m_quat, c->m_pivotInB);
    b4_cuFloat4 d = b.m_pos + rb - a.m_pos - ra;
    b4_cuFloat4 axis = fastNormalize4(qtRotate(a.m_quat, c->m_axisInA));
    b4_cuFloat4 p, q;
    jointPlaneSpace(axis, &p, &q);
    for (int row = 3; row < 6; ++row)
    {
        if (row == 5 && !(c->m_flags & B4_CONSTRAINT_FLAG_MOTOR)) break;
        // Structural rows use A-B, the motor uses B-A so positive targets
        // move B along A's rail. Include the derivative of the rotating rail.
        b4_cuFloat4 n = row == 3 ? p : row == 4 ? q : -axis;
        b4_cuFloat4 ja = cross3(ra + d, n), jb = -cross3(rb, n);
        int r = row * info->rowskip;
        for (int k = 0; k < 3; ++k)
        {
            info->m_J1linearAxis[r+k] = n.s[k];
            // As for point joints, the compact row stores J1 only. J2 = -J1.
            if (info->m_J2linearAxis) info->m_J2linearAxis[r+k] = -n.s[k];
            info->m_J1angularAxis[r+k] = ja.s[k];
            info->m_J2angularAxis[r+k] = jb.s[k];
        }
        if (row < 5) info->m_constraintError[r] = info->fps * info->erp * dot3F4(d, n);
        else
        {
            info->m_constraintError[r] = c->m_motor.y + c->m_motor.z * info->fps * (c->m_motor.x - dot3F4(d, axis));
            float impulse = c->m_motor.w / info->fps;
            info->m_lowerLimit[r] = -impulse;
            info->m_upperLimit[r] = impulse;
        }
    }
}

#include "soft_joint_solver_cuda.cuh"
#include "bullet4/shared/launch.h"

__global__ void writeBackVelocitiesKernelImpl(b4_RigidBodyCL* bodies, b4_GpuSolverBody* solverBodies, int numBodies)
{
	int i = get_global_id(0);
	if (i >= numBodies)
		return;

	if (bodies[i].m_invMass)
	{
		{
			bodies[i].m_linVel += solverBodies[i].m_deltaLinearVelocity;
		}
		{
			bodies[i].m_angVel += solverBodies[i].m_deltaAngularVelocity;
		}
	}
}

__global__ void getInfo2KernelImpl(b4_SolverConstraint* solverConstraintRows, unsigned int* infos,
								   unsigned int* constraintRowOffsets, b4_GpuGenericConstraint* constraints,
								   b4_RigidBodyCL* bodies,
								   BodyInertia* inertias, b4_GpuSolverBody* solverBodies, float timeStep,
								   float globalErp, float globalCfm, float globalDamping, int globalNumIterations,
								   int numConstraints)
{
	int i = get_global_id(0);
	if (i >= numConstraints)
		return;

	//for now, always initialize the batch info
	int info1 = infos[i];

	b4_SolverConstraint* currentConstraintRow = &solverConstraintRows[constraintRowOffsets[i]];
	b4_GpuGenericConstraint* constraint = &constraints[i];

	b4_RigidBodyCL* rbA = &bodies[constraint->m_rbA];
	b4_RigidBodyCL* rbB = &bodies[constraint->m_rbB];

	int solverBodyIdA = constraint->m_rbA;
	int solverBodyIdB = constraint->m_rbB;

	b4_GpuSolverBody* bodyAPtr = &solverBodies[solverBodyIdA];
	b4_GpuSolverBody* bodyBPtr = &solverBodies[solverBodyIdB];


	if (info1)
	{
		int overrideNumSolverIterations = 0;

		int j;
		for (j = 0; j < info1; j++)
		{
			currentConstraintRow[j].m_angularComponentA = b4_cuMakeFloat4(0, 0, 0, 0);
			currentConstraintRow[j].m_angularComponentB = b4_cuMakeFloat4(0, 0, 0, 0);
			currentConstraintRow[j].m_appliedImpulse = 0.f;
			currentConstraintRow[j].m_appliedPushImpulse = 0.f;
			currentConstraintRow[j].m_cfm = 0.f;
			currentConstraintRow[j].m_contactNormal = b4_cuMakeFloat4(0, 0, 0, 0);
			currentConstraintRow[j].m_friction = 0.f;
			currentConstraintRow[j].m_frictionIndex = 0;
			currentConstraintRow[j].m_jacDiagABInv = 0.f;
			currentConstraintRow[j].m_lowerLimit = 0.f;
			currentConstraintRow[j].m_upperLimit = 0.f;

			currentConstraintRow[j].m_originalConstraint = i;
			currentConstraintRow[j].m_overrideNumSolverIterations = 0;
			currentConstraintRow[j].m_relpos1CrossNormal = b4_cuMakeFloat4(0, 0, 0, 0);
			currentConstraintRow[j].m_relpos2CrossNormal = b4_cuMakeFloat4(0, 0, 0, 0);
			currentConstraintRow[j].m_rhs = 0.f;
			currentConstraintRow[j].m_rhsPenetration = 0.f;
			currentConstraintRow[j].m_solverBodyIdA = 0;
			currentConstraintRow[j].m_solverBodyIdB = 0;

			currentConstraintRow[j].m_lowerLimit = -B4_JOINT_INFINITY;
			currentConstraintRow[j].m_upperLimit = B4_JOINT_INFINITY;
			currentConstraintRow[j].m_appliedImpulse = 0.f;
			currentConstraintRow[j].m_appliedPushImpulse = 0.f;
			currentConstraintRow[j].m_solverBodyIdA = solverBodyIdA;
			currentConstraintRow[j].m_solverBodyIdB = solverBodyIdB;
			currentConstraintRow[j].m_overrideNumSolverIterations = overrideNumSolverIterations;
		}

		bodyAPtr->m_deltaLinearVelocity = b4_cuMakeFloat4(0, 0, 0, 0);
		bodyAPtr->m_deltaAngularVelocity = b4_cuMakeFloat4(0, 0, 0, 0);
		bodyAPtr->m_pushVelocity = b4_cuMakeFloat4(0, 0, 0, 0);
		bodyAPtr->m_turnVelocity = b4_cuMakeFloat4(0, 0, 0, 0);
		bodyBPtr->m_deltaLinearVelocity = b4_cuMakeFloat4(0, 0, 0, 0);
		bodyBPtr->m_deltaAngularVelocity = b4_cuMakeFloat4(0, 0, 0, 0);
		bodyBPtr->m_pushVelocity = b4_cuMakeFloat4(0, 0, 0, 0);
		bodyBPtr->m_turnVelocity = b4_cuMakeFloat4(0, 0, 0, 0);

		b4_GpuConstraintInfo2 info2;
		info2.fps = 1.f / timeStep;
		info2.erp = globalErp;
		info2.m_J1linearAxisFloat4 = &currentConstraintRow->m_contactNormal;
		info2.m_J1angularAxisFloat4 = &currentConstraintRow->m_relpos1CrossNormal;
		info2.m_J2linearAxisFloat4 = 0;
		info2.m_J2angularAxisFloat4 = &currentConstraintRow->m_relpos2CrossNormal;
		info2.rowskip = sizeof(b4_SolverConstraint) / sizeof(float);  //check this

		info2.m_constraintError = &currentConstraintRow->m_rhs;
		currentConstraintRow->m_cfm = globalCfm;
		info2.m_damping = globalDamping;
		info2.cfm = &currentConstraintRow->m_cfm;
		info2.m_lowerLimit = &currentConstraintRow->m_lowerLimit;
		info2.m_upperLimit = &currentConstraintRow->m_upperLimit;
		info2.m_numIterations = globalNumIterations;
		for (j = 0; j < 6; ++j)
		{
			info2.rowMassScale[j] = 1.f;
			info2.rowImpulseScale[j] = 0.f;
		}

		switch (constraint->m_constraintType)
		{
			case B4_GPU_SOFT_DISTANCE_CONSTRAINT_TYPE:
			{
				getInfo2SoftDistance(constraint, &info2, bodies);
				break;
			}
			case B4_GPU_POINT2POINT_CONSTRAINT_TYPE:
			{
				getInfo2Point2Point(constraint, &info2, bodies);
				break;
			}
			case B4_GPU_FIXED_CONSTRAINT_TYPE:
			{
				getInfo2Point2Point(constraint, &info2, bodies);

				getInfo2FixedOrientation(constraint, &info2, bodies, 3);

				break;
			}
			case B4_GPU_SLIDER_CONSTRAINT_TYPE:
			{
				getInfo2Slider(constraint, &info2, bodies);
				break;
			}
			case B4_GPU_HINGE_CONSTRAINT_TYPE:
			{
				getInfo2Point2Point(constraint, &info2, bodies);

				getInfo2HingeAxis(constraint, &info2, bodies, 3);
				if (constraint->m_flags & B4_CONSTRAINT_FLAG_MOTOR)
					getInfo2HingeMotor(constraint, &info2, bodies);

				break;
			}

			default:
			{
			}
		}

		///finalize the constraint setup
		for (j = 0; j < info1; j++)
		{
			b4_SolverConstraint* solverConstraint = &currentConstraintRow[j];

			if (solverConstraint->m_upperLimit >= constraint->m_breakingImpulseThreshold)
			{
				solverConstraint->m_upperLimit = constraint->m_breakingImpulseThreshold;
			}

			if (solverConstraint->m_lowerLimit <= -constraint->m_breakingImpulseThreshold)
			{
				solverConstraint->m_lowerLimit = -constraint->m_breakingImpulseThreshold;
			}

			Matrix3x3 invInertiaWorldA = inertias[constraint->m_rbA].m_invInertiaWorld;
			{
				b4_cuFloat4 ftorqueAxis1 = solverConstraint->m_relpos1CrossNormal;
				solverConstraint->m_angularComponentA = b4_cuMtMul1(invInertiaWorldA, ftorqueAxis1);
			}

			Matrix3x3 invInertiaWorldB = inertias[constraint->m_rbB].m_invInertiaWorld;
			{
				b4_cuFloat4 ftorqueAxis2 = solverConstraint->m_relpos2CrossNormal;
				solverConstraint->m_angularComponentB = b4_cuMtMul1(invInertiaWorldB, ftorqueAxis2);
			}

			{
				//it is ok to use solverConstraint->m_contactNormal instead of -solverConstraint->m_contactNormal
				//because it gets multiplied iMJlB
				b4_cuFloat4 iMJlA = solverConstraint->m_contactNormal * rbA->m_invMass;
				b4_cuFloat4 iMJaA = b4_cuMtMul3(solverConstraint->m_relpos1CrossNormal, invInertiaWorldA);
				b4_cuFloat4 iMJlB = solverConstraint->m_contactNormal * rbB->m_invMass;  //sign of normal?
				b4_cuFloat4 iMJaB = b4_cuMtMul3(solverConstraint->m_relpos2CrossNormal, invInertiaWorldB);

				float sum = dot3F4(iMJlA, solverConstraint->m_contactNormal);
				sum += dot3F4(iMJaA, solverConstraint->m_relpos1CrossNormal);
				sum += dot3F4(iMJlB, solverConstraint->m_contactNormal);
				sum += dot3F4(iMJaB, solverConstraint->m_relpos2CrossNormal);
				float fsum = fabsf(sum);
				if (fsum > FLT_EPSILON)
				{
					solverConstraint->m_jacDiagABInv = 1.f / sum;
				}
				else
				{
					solverConstraint->m_jacDiagABInv = 0.f;
				}
				if (j < 6 && info2.rowImpulseScale[j] > 0.f)
				{
					//	A soft row: Box2D's impulse = -massScale * m * (Cdot + bias) - impulseScale * accumulated
					solverConstraint->m_jacDiagABInv *= info2.rowMassScale[j];
					solverConstraint->m_cfm = info2.rowImpulseScale[j];
				}
			}

			///fix rhs
			///todo: add force/torque accelerators
			{
				float rel_vel;
				float vel1Dotn = dot3F4(solverConstraint->m_contactNormal, rbA->m_linVel) +
								 dot3F4(solverConstraint->m_relpos1CrossNormal, rbA->m_angVel);
				float vel2Dotn = -dot3F4(solverConstraint->m_contactNormal, rbB->m_linVel) +
								 dot3F4(solverConstraint->m_relpos2CrossNormal, rbB->m_angVel);

				rel_vel = vel1Dotn + vel2Dotn;

				float restitution = 0.f;
				float positionalError = solverConstraint->m_rhs;  //already filled in by getConstraintInfo2
				float velocityError = restitution - rel_vel * info2.m_damping;
				float penetrationImpulse = positionalError * solverConstraint->m_jacDiagABInv;
				float velocityImpulse = velocityError * solverConstraint->m_jacDiagABInv;
				solverConstraint->m_rhs = penetrationImpulse + velocityImpulse;
				solverConstraint->m_appliedImpulse = 0.f;
			}
		}
	}
}

}  // namespace

void prepareSoftJoints(int n, joint::b4_GpuGenericConstraint* c, joint::SoftJointState* s,
                       bool clear, bool warm, float h, cudaStream_t stream)
{
    if (n) B4_LAUNCH(prepareSoftJointsImpl, (n+63)/64,64,0,stream)(n,c,s,clear,warm,h);
}

void solveSingleSoftJoint(joint::b4_RigidBodyCL* bodies, const joint::BodyInertia* inertias,
    joint::b4_GpuGenericConstraint* constraints, joint::SoftJointState* states,
    float h, float biasRate, float massScale, float impulseScale, bool warmStart, cudaStream_t stream,
    bool dissipationOnly)
{
    B4_LAUNCH(solveSingleSoftJointImpl, 1,32,0,stream)(bodies,inertias,constraints,states,
        h,biasRate,massScale,impulseScale,warmStart,dissipationOnly);
}

void solveSoftJointCells(joint::b4_RigidBodyCL* bodies, const joint::BodyInertia* inertias,
    joint::b4_GpuGenericConstraint* constraints, joint::SoftJointState* states, const b4_cuContact4Data* records,
    const unsigned int* counts, const unsigned int* offsets, const int* batches,
    b4_cuInt4 split, int colour, float h, float biasRate, float massScale, float impulseScale,
    bool warm, cudaStream_t stream, int width, int numGroups, bool dissipationOnly)
{
    int blocks=numGroups ? numGroups : (colour==8?1:split.x*split.y*split.z/8);
    if (numGroups) colour=-1;
#ifdef B4_CPU
    // (B4_CPU_CELL_KERNELS=1: the kernels below, as on a GPU)
    static const bool kernels=getenv("B4_CPU_CELL_KERNELS") && atoi(getenv("B4_CPU_CELL_KERNELS"))!=0;
    if (!kernels)
    {
        B4_LAUNCH(solveSoftJointCellsSerialImpl, (blocks+15)/16,16,0,stream)(bodies,inertias,constraints,states,
            records,counts,offsets,batches,split,colour,blocks,h,biasRate,massScale,impulseScale,warm,dissipationOnly);
        return;
    }
#endif
    if (width==64) B4_LAUNCH_COOP(solveSoftJointCellsImpl<64>, blocks,64,0,stream)(bodies,inertias,constraints,states,records,
        counts,offsets,batches,split,colour,h,biasRate,massScale,impulseScale,warm,dissipationOnly);
    else B4_LAUNCH_COOP(solveSoftJointCellsImpl<32>, blocks,32,0,stream)(bodies,inertias,constraints,states,records,
        counts,offsets,batches,split,colour,h,biasRate,massScale,impulseScale,warm,dissipationOnly);
}

#ifndef B4_CPU
void collectSoftJointActiveCells(const unsigned int* counts, b4_cuInt4 split, int* activeCells,
    int* activeCounts, int maxPerColour, cudaStream_t stream)
{
    const int totalCells = split.x * split.y * split.z + 1;
    cudaMemsetAsync(activeCounts, 0, 9 * sizeof(int), stream);
    B4_LAUNCH(collectSoftJointActiveCellsImpl, (totalCells + 255) / 256, 256, 0, stream)(
        counts, split, activeCells, activeCounts, maxPerColour);
}

void solveSoftJointColoursFused(const int* ids, const int* offsets, int numColours, joint::b4_RigidBodyCL* bodies,
    const joint::BodyInertia* inertias, joint::b4_GpuGenericConstraint* constraints, joint::SoftJointState* states,
    float h, float biasRate, float massScale, float impulseScale, bool warmStart, cudaStream_t stream,
    bool dissipationOnly)
{
    if (numColours <= 0) return;
    B4_LAUNCH(solveSoftJointColoursFusedImpl, 1, 256, 0, stream)(ids, offsets, numColours, bodies, inertias, constraints,
        states, h, biasRate, massScale, impulseScale, warmStart, dissipationOnly);
}

void solveSoftJointList(const int* ids, int count, joint::b4_RigidBodyCL* bodies, const joint::BodyInertia* inertias,
    joint::b4_GpuGenericConstraint* constraints, joint::SoftJointState* states, float h, float biasRate,
    float massScale, float impulseScale, bool warmStart, cudaStream_t stream, bool dissipationOnly)
{
    if (count <= 0) return;
    B4_LAUNCH(solveSoftJointListImpl, (count + 63) / 64, 64, 0, stream)(ids, count, bodies, inertias, constraints, states,
        h, biasRate, massScale, impulseScale, warmStart, dissipationOnly);
}

void solveSoftJointAllColours(joint::b4_RigidBodyCL* bodies, const joint::BodyInertia* inertias,
    joint::b4_GpuGenericConstraint* constraints, joint::SoftJointState* states, const b4_cuContact4Data* records,
    const unsigned int* counts, const unsigned int* offsets, const int* batches,
    const int* activeCells, const int* activeCounts, int maxPerColour,
    float h, float biasRate, float massScale, float impulseScale,
    bool warm, cudaStream_t stream, bool dissipationOnly)
{
    solveSoftJointAllColoursImpl<<<1, 256, 0, stream>>>(bodies, inertias, constraints, states, records,
        counts, offsets, batches, activeCells, activeCounts, maxPerColour, h, biasRate, massScale, impulseScale,
        warm, dissipationOnly);
}
#endif

#ifdef B4_CPU
namespace joint
{
namespace cpu
{
void softJointCells(const unsigned int* counts, b4_cuInt4 split, int colour, int numGroups, b4_Array<int>& cells)
{
    int groups=numGroups ? numGroups : (colour==8?1:split.x*split.y*split.z/8);
    if (numGroups) colour=-1;
    cells.clear();
    for (int group=0; group<groups; ++group)
    {
        const int cell=softJointCell(group,split,colour);
        if (counts[cell]) cells.push_back(cell);
    }
}

void solveSoftJointCells(const int* cells, int numCells, b4_RigidBodyCL* bodies, const BodyInertia* inertias,
    b4_GpuGenericConstraint* constraints, SoftJointState* states, const b4_cuContact4Data* records,
    const unsigned int* counts, const unsigned int* offsets, const int* batches, float h, float biasRate,
    float massScale, float impulseScale, bool warmStart, bool dissipationOnly)
{
    for (int k=0; k<numCells; ++k)
        solveSoftJointCellSerial(cells[k],bodies,inertias,constraints,states,records,counts,offsets,batches,h,biasRate,
            massScale,impulseScale,warmStart,dissipationOnly);
}

void solveSingleSoftJoint(b4_RigidBodyCL* bodies, const BodyInertia* inertias, b4_GpuGenericConstraint* constraints,
    SoftJointState* states, float h, float biasRate, float massScale, float impulseScale, bool warmStart,
    bool dissipationOnly)
{
    solveSoftJoint(0,bodies,inertias,constraints,states,h,biasRate,massScale,impulseScale,warmStart,dissipationOnly);
}

void solveSoftJointList(const int* ids, int count, b4_RigidBodyCL* bodies, const BodyInertia* inertias,
    b4_GpuGenericConstraint* constraints, SoftJointState* states, float h, float biasRate, float massScale,
    float impulseScale, bool warmStart, bool dissipationOnly)
{
    for (int k=0; k<count; ++k)
        solveSoftJoint(ids[k],bodies,inertias,constraints,states,h,biasRate,massScale,impulseScale,warmStart,
            dissipationOnly);
}
}  // namespace cpu
}  // namespace joint
#endif

void setJointBatchKeys(int sortSize, b4_GpuGenericConstraint* constraints,
	b4_RigidBodyCL* bodies, int count, float cellSize, b4_cuInt4 split,
	b4_cuContact4Data* records, b4_cuInt2* keys, cudaStream_t stream, const int* bodyGroups, int numGroups)
{
	B4_LAUNCH(setJointBatchKeysImpl, sortSize / 64, 64, 0, stream)(
		constraints, bodies, count, 1.f / cellSize, split, records, keys, bodyGroups, numGroups);
}

void solveJointCells(b4_GpuSolverBody* bodies, b4_SolverConstraint* rows,
	unsigned int* rowCounts, unsigned int* rowOffsets, b4_GpuGenericConstraint* constraints,
	b4_cuContact4Data* records, const unsigned int* counts, const unsigned int* offsets,
	const int* batches, b4_cuInt4 split, int colour, cudaStream_t stream, int solveWidth)
{
	const int blocks = colour == 8 ? 1 : split.x * split.y * split.z / 8;
#ifdef __EMSCRIPTEN__
	(void)stream;
	(void)solveWidth;
	for (int group = 0; group < blocks; ++group)
	{
		int cell = split.x * split.y * split.z;
		if (colour < 8)
		{
			const int z = (group / (split.x * split.y / 4)) * 2 + ((colour & 4) >> 2);
			const int rem = group % (split.x * split.y / 4);
			const int y = (rem / (split.x / 2)) * 2 + ((colour & 2) >> 1);
			const int x = (rem % (split.x / 2)) * 2 + (colour & 1);
			cell = x + y * split.x + z * split.x * split.y;
		}
		const int end = offsets[cell] + counts[cell];
		const int nBatches = batches[cell];
		for (int index = offsets[cell]; index < end && records[index].m_batchIdx < nBatches; ++index)
		{
			const int joint = records[index].m_childIndexA;
			if (!(constraints[joint].m_flags & B4_CONSTRAINT_FLAG_ENABLED)) continue;
			solveJointRows(bodies, rows, rowOffsets[joint], rowCounts[joint]);
		}
	}
	return;
#endif
	if (solveWidth == 64)
		B4_LAUNCH_COOP(solveJointCellsImpl<64>, blocks, 64, 0, stream)(bodies, rows, rowCounts, rowOffsets,
			constraints, records, counts, offsets, batches, split, colour);
	else
		B4_LAUNCH_COOP(solveJointCellsImpl<32>, blocks, 32, 0, stream)(bodies, rows, rowCounts, rowOffsets,
			constraints, records, counts, offsets, batches, split, colour);
}

void solveJointConstraintRows(int blocks, int blockSize, b4_GpuSolverBody* solverBodies,
							  b4_BatchConstraint* batchConstraints, b4_SolverConstraint* rows,
							  unsigned int* numConstraintRowsInfo1, unsigned int* rowOffsets,
							  b4_GpuGenericConstraint* constraints, int batchOffset, int numConstraintsInBatch,
							  cudaStream_t stream)
{
	B4_LAUNCH(solveJointConstraintRowsImpl, blocks, blockSize, 0, stream)(solverBodies, batchConstraints, rows,
																   numConstraintRowsInfo1, rowOffsets, constraints,
																   batchOffset, numConstraintsInBatch);
}

void initSolverBodies(int blocks, int blockSize, b4_GpuSolverBody* solverBodies, b4_RigidBodyCL* bodiesCL,
					  int numBodies, cudaStream_t stream)
{
	B4_LAUNCH(initSolverBodiesImpl, blocks, blockSize, 0, stream)(solverBodies, bodiesCL, numBodies);
}

void breakViolatedConstraintsKernel(int blocks, int blockSize, b4_GpuGenericConstraint* constraints,
									unsigned int* numConstraintRows, unsigned int* rowOffsets,
									b4_SolverConstraint* rows, int numConstraints, cudaStream_t stream)
{
	B4_LAUNCH(breakViolatedConstraintsKernelImpl, blocks, blockSize, 0, stream)(constraints, numConstraintRows, rowOffsets,
																		 rows, numConstraints);
}

void getInfo1Kernel(int blocks, int blockSize, unsigned int* infos, b4_GpuGenericConstraint* constraints,
					int numConstraints, cudaStream_t stream)
{
	B4_LAUNCH(getInfo1KernelImpl, blocks, blockSize, 0, stream)(infos, constraints, numConstraints);
}

void initBatchConstraintsKernel(int blocks, int blockSize, unsigned int* numConstraintRows, unsigned int* rowOffsets,
								b4_BatchConstraint* batchConstraints, b4_GpuGenericConstraint* constraints,
								b4_RigidBodyCL* bodies, int numConstraints, cudaStream_t stream)
{
	B4_LAUNCH(initBatchConstraintsKernelImpl, blocks, blockSize, 0, stream)(numConstraintRows, rowOffsets, batchConstraints,
																	 constraints, bodies, numConstraints);
}

void writeBackVelocitiesKernel(int blocks, int blockSize, b4_RigidBodyCL* bodies, b4_GpuSolverBody* solverBodies,
							   int numBodies, cudaStream_t stream)
{
	B4_LAUNCH(writeBackVelocitiesKernelImpl, blocks, blockSize, 0, stream)(bodies, solverBodies, numBodies);
}

void getInfo2Kernel(int blocks, int blockSize, b4_SolverConstraint* solverConstraintRows, unsigned int* infos,
					unsigned int* constraintRowOffsets, b4_GpuGenericConstraint* constraints,
					b4_RigidBodyCL* bodies, BodyInertia* inertias,
					b4_GpuSolverBody* solverBodies, float timeStep, float globalErp, float globalCfm,
					float globalDamping, int globalNumIterations, int numConstraints, cudaStream_t stream)
{
	B4_LAUNCH(getInfo2KernelImpl, blocks, blockSize, 0, stream)(solverConstraintRows, infos, constraintRowOffsets,
														 constraints, bodies, inertias,
														 solverBodies, timeStep, globalErp, globalCfm,
														 globalDamping, globalNumIterations, numConstraints);
}

}  // namespace b4_cuda
