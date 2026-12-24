// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
The original: Jolt's GJKClosestPoint::GetClosestPoints (Jorrit Rouwe, MIT; JoltPhysics at JOLT_COMMIT, header only, no
Jolt library is built), run on the inputs the port (src/Metamorphysics/NarrowphaseCollision/gjk/b4_GjkJolt.h) gets
and called the way the port's entry calls it, with Jolt's own Mat44 / Quat / TransformedConvexObject: transforms
relative to body 1 (PhysicsSystem::ProcessBodyPair), B in A's frame with the initial axis, tolerance and outputs of
ConvexShape::sCollideConvexVsConvex, a ConvexHullShape::HullWithConvex support over the raw points. Differences against
the port are then differences in the GJK itself.

Built with Jolt's default x86-64 instruction sets (AVX2, FMA: JPH_USE_FMADD) and -ffp-contract=off (CMakeLists.txt), so
that only Jolt's explicit FMAs fuse, as in its CROSS_PLATFORM_DETERMINISTIC builds; Jolt's own CMake builds use
-ffp-contract=fast, which lets the compiler fuse other a * b + c too (last-bit differences, as the port's on the GPU).
Jolt's asserts are on: a failed one is counted (mmp_jolt_reference_assert_failures), not fatal.
*/
#define JPH_ENABLE_ASSERTS

#include <Jolt/Jolt.h>

#include <Jolt/Geometry/GJKClosestPoint.h>
#include <Jolt/Physics/PhysicsSettings.h>

#include <cfloat>
#include <cmath>
#include <cstdarg>
#include <cstdio>

using namespace JPH;

//	The hooks Jolt/Core/IssueReporting.cpp defines (the Jolt library is not linked).
namespace JPH
{
static void traceImpl(const char* inFMT, ...)
{
	va_list list;
	va_start(list, inFMT);
	std::vfprintf(stderr, inFMT, list);
	va_end(list);
	std::fprintf(stderr, "\n");
}
TraceFunction Trace = traceImpl;

static int sAssertFailures = 0;
static bool assertFailedImpl(const char* inExpression, const char* inMessage, const char* inFile, uint inLine)
{
	if (sAssertFailures++ < 10)
		std::fprintf(stderr, "Jolt assert failed: %s:%u: (%s) %s\n", inFile, inLine, inExpression, inMessage != nullptr ? inMessage : "");
	return false;  //	(no breakpoint)
}
AssertFailedFunction AssertFailed = assertFailedImpl;
}  // namespace JPH

namespace
{
//	ConvexHullShape::HullWithConvex::GetSupport (Jolt/Physics/Collision/Shape/ConvexHullShape.cpp: a hull without convex
//	radius, unscaled), over float4 points; counts its calls (GetClosestPoints calls inA.GetSupport once per iteration).
struct PointCloudSupport
{
	const float* mPoints;  //	x, y, z, w per point
	int mNumPoints;
	mutable int mNumCalls = 0;

	Vec3 GetSupport(Vec3Arg inDirection) const
	{
		++mNumCalls;

		//	Find the point with the highest projection on inDirection
		float best_dot = -FLT_MAX;
		Vec3 best_point = Vec3::sZero();

		for (int i = 0; i < mNumPoints; ++i)
		{
			Vec3 point(mPoints[4 * i], mPoints[4 * i + 1], mPoints[4 * i + 2]);

			//	Check if its support is bigger than the current max
			float dot = point.Dot(inDirection);
			if (dot > best_dot)
			{
				best_dot = dot;
				best_point = point;
			}
		}

		return best_point;
	}
};
}  // namespace

extern "C"
{
	//	The original on one pair, in the world (as b4_gjk::Result): each convex its points (4 floats each) and pose (position
	//	x, y, z, orientation x, y, z, w). out: distance, point on A (3), point on B (3), normal (3); iterations, status
	//	(0 separated, 1 overlap); returns GetClosestPoints' squared distance.
	float mmp_jolt_reference_distance(const float* inPointsA, int inCountA, const float* inPoseA, const float* inPointsB, int inCountB,
									  const float* inPoseB, float* outResult, int* outIterations, int* outStatus)
	{
		//	PhysicsSystem::ProcessBodyPair, the center of mass transforms being the convexes' frames (Body::
		//	GetCenterOfMassTransform: sRotationTranslation(mRotation, mPosition)): get transforms relative to body1
		Vec3 offset(inPoseA[0], inPoseA[1], inPoseA[2]);
		Mat44 transform1 = Mat44::sRotation(Quat(inPoseA[3], inPoseA[4], inPoseA[5], inPoseA[6]));
		Mat44 transform2 = Mat44::sRotationTranslation(Quat(inPoseB[3], inPoseB[4], inPoseB[5], inPoseB[6]), Vec3(inPoseB[0], inPoseB[1], inPoseB[2])).PostTranslated(-offset);

		//	ConvexShape::sCollideConvexVsConvex: get transforms
		Mat44 inverse_transform1 = transform1.InversedRotationTranslation();
		Mat44 transform_2_to_1 = inverse_transform1 * transform2;

		//	... use shape2.com - shape1.com as the initial penetration axis, not near zero
		Vec3 penetration_axis = transform_2_to_1.GetTranslation();
		if (penetration_axis.IsNearZero())
			penetration_axis = Vec3::sAxisX();

		PointCloudSupport shape1{inPointsA, inCountA};
		PointCloudSupport shape2{inPointsB, inCountB};

		//	Transform shape 2 in the space of shape 1
		TransformedConvexObject<PointCloudSupport> transformed2(transform_2_to_1, shape2);

		//	EPAPenetrationDepth::GetPenetrationDepthStepGJK's call, with the default collision tolerance and no maximum
		//	distance (the points are undefined when the simplex ends as a tetrahedron: they start at A's origin, as the port's)
		GJKClosestPoint gjk;
		Vec3 point1 = Vec3::sZero(), point2 = Vec3::sZero();
		float dist_sq = gjk.GetClosestPoints(shape1, transformed2, cDefaultCollisionTolerance, FLT_MAX, penetration_axis, point1, point2);

		//	Convert to world space: relative to the base offset (sCollideConvexVsConvex), plus the base offset
		//	(ContactManifold::GetWorldSpaceContactPointOn1 / 2)
		Vec3 world1 = offset + transform1 * point1;
		Vec3 world2 = offset + transform1 * point2;
		Vec3 normal = Vec3::sZero();
		float distance = 0.0f;
		if (dist_sq != 0.0f)
		{
			normal = transform1.Multiply3x3(penetration_axis).Normalized();
			distance = std::sqrt(dist_sq);
		}
		outResult[0] = distance;
		for (int k = 0; k < 3; ++k)
		{
			outResult[1 + k] = world1[k];
			outResult[4 + k] = world2[k];
			outResult[7 + k] = normal[k];
		}
		*outIterations = shape1.mNumCalls;
		*outStatus = dist_sq == 0.0f ? 1 : 0;
		return dist_sq;
	}

	//	Jolt asserts that failed so far.
	int mmp_jolt_reference_assert_failures() { return JPH::sAssertFailures; }
}
