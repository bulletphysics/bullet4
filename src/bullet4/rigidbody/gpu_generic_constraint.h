/*
Copyright (c) 2013 Advanced Micro Devices, Inc.  

This software is provided 'as-is', without any express or implied warranty.
In no event will the authors be held liable for any damages arising from the use of this software.
Permission is granted to anyone to use this software for any purpose, 
including commercial applications, and to alter it and redistribute it freely, 
subject to the following restrictions:

1. The origin of this software must not be misrepresented; you must not claim that you wrote the original software. If you use this software in a product, an acknowledgment in the product documentation would be appreciated but is not required.
2. Altered source versions must be plainly marked as such, and must not be misrepresented as being the original software.
3. This notice may not be removed or altered from any source distribution.
*/
//Originally written by Erwin Coumans

#ifndef B4_GPU_GENERIC_CONSTRAINT_H
#define B4_GPU_GENERIC_CONSTRAINT_H

#include "bullet4/common/quaternion.h"
struct b4_RigidBodyData;
enum B4_CONSTRAINT_FLAGS
{
	B4_CONSTRAINT_FLAG_ENABLED = 1,
	B4_CONSTRAINT_FLAG_MOTOR = 2,
	B4_CONSTRAINT_FLAG_LIMIT = 4,
	B4_CONSTRAINT_FLAG_SPRING = 8,
	// D6 only: per-axis [lower, upper] linear limits, twist limits and (elliptical) swing limits (setD6Limits).
	B4_CONSTRAINT_FLAG_D6_LIMITS = 16,
	// D6 only: Jolt's swing-twist motors / PhysX's D6 drives, a constraint of its own (createAngularDriveConstraint).
	B4_CONSTRAINT_FLAG_ANGULAR_DRIVE = 32,
	// Point joint: m_springStiffness / m_springDamping are a spring's (setPointJointSpring), soft in every pass.
	B4_CONSTRAINT_FLAG_POINT_SPRING = 64,
};

enum b4_GpuGenericConstraintType
{
	B4_GPU_POINT2POINT_CONSTRAINT_TYPE = 3,
	B4_GPU_FIXED_CONSTRAINT_TYPE = 4,
	B4_GPU_HINGE_CONSTRAINT_TYPE = 5,
	B4_GPU_SLIDER_CONSTRAINT_TYPE = 6,        // CUDA: force-limited prismatic servo
	B4_GPU_DISTANCE_CONSTRAINT_TYPE = 7,      // unused (was M-ABD's; createDistanceConstraint makes a soft distance joint)
	B4_GPU_D6_CONSTRAINT_TYPE = 8,            // Unified 6-DOF soft constraint (MotionLock, Motor, Wheel, Parallel, D6)
	B4_GPU_SOFT_DISTANCE_CONSTRAINT_TYPE = 9, // Off-center anchors + [min, max] limits + linear spring
	B4_GPU_GEAR_CONSTRAINT_TYPE = 10,             // PxGearJoint: ratio*(wA.axisA) + (wB.axisB) = 0, drift-corrected
	B4_GPU_RACK_AND_PINION_CONSTRAINT_TYPE = 11,  // PxRackAndPinionJoint: (wA.axisA) = ratio*(vB.axisB), drift-corrected

	B4_GPU_MAX_CONSTRAINT_TYPE = 12
};

struct b4_GpuConstraintInfo2
{
	// integrator parameters: frames per second (1/stepsize), default error
	// reduction parameter (0..1).
	b4_Scalar fps, erp;

	// for the first and second body, pointers to two (linear and angular)
	// n*3 jacobian sub matrices, stored by rows. these matrices will have
	// been initialized to 0 on entry. if the second body is zero then the
	// J2xx pointers may be 0.
	b4_Scalar *m_J1linearAxis, *m_J1angularAxis, *m_J2linearAxis, *m_J2angularAxis;

	// elements to jump from one row to the next in J's
	int rowskip;

	// right hand sides of the equation J*v = c + cfm * lambda. cfm is the
	// "constraint force mixing" vector. c is set to zero on entry, cfm is
	// set to a constant value (typically very small or zero) value on entry.
	b4_Scalar *m_constraintError, *cfm;

	// lo and hi limits for variables (set to -/+ infinity on entry).
	b4_Scalar *m_lowerLimit, *m_upperLimit;

	// findex vector for variables. see the LCP solver interface for a
	// description of what this does. this is set to -1 on entry.
	// note that the returned indexes are relative to the first index of
	// the constraint.
	int* findex;
	// number of solver iterations
	int m_numIterations;

	//damping of the velocity
	b4_Scalar m_damping;
};

B4_ATTRIBUTE_ALIGNED16(struct)
b4_GpuGenericConstraint
{
	int m_constraintType;
	int m_rbA;
	int m_rbB;
	float m_breakingImpulseThreshold;

	b4_Vector3 m_pivotInA;
	b4_Vector3 m_pivotInB;
	b4_Quaternion m_relTargetAB;

	///	Local hinge axes, or the slider rail axis in A (CUDA).
	b4_Vector3 m_axisInA;
	b4_Vector3 m_axisInB;

	// CUDA servo: target angle/displacement, velocity, gain, max torque/force.
	b4_Vector3 m_motor;

	int m_flags;
	int m_uid;
	// A PGS joint's own softness: -hertz (0: the world's) and its damping ratio (setJointSoftness, push pass only;
	// setPointJointSpring with B4_CONSTRAINT_FLAG_POINT_SPRING, every pass). Reuses padding.
	float m_springStiffness;
	float m_springDamping;

	// Unified limit, soft spring, and 6-DOF parameters (zeroed by default for backwards compatibility).
	// Hinge/Slider: m_limit = (lower, upper, springTarget, 0), m_spring = (hertz, dampingRatio, 0, 0)
	// Spherical:    m_limit = (coneAngle, twistLower, twistUpper, 0), m_spring = (hertz, dampingRatio, 0, 0)
	// SoftDistance: m_limit = (minLen, maxLen, restLen, 0), m_spring = (hertz, dampingRatio, 0, 0)
	// D6:           m_limit = (linLimLo, linLimHi, aux, dofMaskBits), m_spring = (linHertz, linDamp, angHertz, angDamp)
	// D6 + B4_CONSTRAINT_FLAG_D6_LIMITS (not a wheel): m_limit = (swingYMax, swingZMax, limitedMaskBits, dofMaskBits),
	//               m_axisInA = (linLower.xyz, twistLower), m_axisInB = (linUpper.xyz, twistUpper), in frame A
	// D6, not a motor / wheel / drive: m_motor = (damping, friction, 0, 0) of the relative spin (setJointDissipation)
	// D6 + B4_CONSTRAINT_FLAG_ANGULAR_DRIVE: no DOF rows (dofMask 0); joint frame B = qB * m_relTargetAB^-1 * m_frameInA,
	//               m_axisInB = target rotation of joint frame B in joint frame A (x, y, z, w), m_axisInA = (target
	//               angular velocity of B relative to A in joint frame B, mode bits: 1 twist position, 2 twist
	//               velocity, 4 swing position, 8 swing velocity), m_spring = (twistHertz, twistDampingRatio,
	//               swingHertz, swingDampingRatio), m_limit = (twistMaxTorque, swingMaxTorque, 0, 0)
	// Gear:         m_axisInA/B = each gear's axis in its body frame, m_limit.x = ratio
	// RackAndPinion: m_axisInA = pinion axis (A-local), m_axisInB = rack axis (B-local), m_limit.x = signed ratio
	b4_Vector3 m_limit;
	b4_Vector3 m_spring;
	b4_Quaternion m_frameInA;

	int getRigidBodyA() const
	{
		return m_rbA;
	}
	int getRigidBodyB() const
	{
		return m_rbB;
	}

	const b4_Vector3& getPivotInA() const
	{
		return m_pivotInA;
	}

	const b4_Vector3& getPivotInB() const
	{
		return m_pivotInB;
	}

	int isEnabled() const
	{
		return m_flags & B4_CONSTRAINT_FLAG_ENABLED;
	}

	float getBreakingImpulseThreshold() const
	{
		return m_breakingImpulseThreshold;
	}

	///internal method used by the constraint solver, don't use them directly
	void getInfo1(unsigned int* info, const b4_RigidBodyData* bodies);

	///internal method used by the constraint solver, don't use them directly
	void getInfo2(b4_GpuConstraintInfo2 * info, const b4_RigidBodyData* bodies);
};

#endif  //B4_GPU_GENERIC_CONSTRAINT_H