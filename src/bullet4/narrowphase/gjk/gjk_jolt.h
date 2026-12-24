/*
Jolt Physics Library (https://github.com/jrouwe/JoltPhysics)
SPDX-FileCopyrightText: 2021 Jorrit Rouwe
SPDX-License-Identifier: MIT

Copyright 2021 Jorrit Rouwe

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

-----------------------------------------------------------------------------------------------------------------------

A CUDA port (__host__ __device__, scalar float) of Jolt Physics' GJK closest point query,
GJKClosestPoint::GetClosestPoints, for Metamorphysics (gjk_common.h). Ported from JoltPhysics at commit
a76f1d7a8dfafc56e57a9490c5d118abe9c82969:

	Jolt/Geometry/GJKClosestPoint.h		GJKClosestPoint: GetClosest, GetMaxYLengthSq, UpdatePointSetYPQ,
										CalculatePointAAndB, GetClosestPoints
	Jolt/Geometry/ClosestPoint.h		ClosestPoint: GetBaryCentricCoordinates, GetClosestPointOnLine,
										GetClosestPointOnTriangle, OriginOutsideOfPlane,
										OriginOutsideOfTetrahedronPlanes, GetClosestPointOnTetrahedron
	Jolt/Geometry/ConvexSupport.h		TransformedConvexObject
	Jolt/Physics/Collision/Shape/ConvexHullShape.cpp	ConvexHullShape::HullWithConvex::GetSupport
	Jolt/Physics/Collision/Shape/ConvexShape.cpp		ConvexShape::sCollideConvexVsConvex	} how the entry
	Jolt/Physics/PhysicsSystem.cpp						PhysicsSystem::ProcessBodyPair		} calls it
	Jolt/Math/Math.h, Vec3.inl, Vec4.inl, Mat44.inl	the math it uses, in the same operation order

It is checked against the original, compiled from those headers, by test/gjk/test_gjk_jolt_port.cu:
on the CPU the port reproduces it bit for bit; on the GPU nvcc fuses a * b + c into FMAs, so results differ in the last
bits (and, where those bits decide a branch, in the path taken); built with -fmad=false the GPU reproduces it bit for
bit too.

The entry, distance(a, b), does what Jolt's narrow phase does for two convex hulls (PhysicsSystem::ProcessBodyPair,
ConvexShape::sCollideConvexVsConvex, then EPAPenetrationDepth::GetPenetrationDepthStepGJK, which calls
GetClosestPoints), each Convex's frame standing for its body's center of mass frame:
	- Transforms relative to body 1 (ProcessBodyPair): the base offset is A's position, transform1 = Mat44::sRotation(A's
	  orientation), transform2 = B's transform PostTranslated(-offset). So B's position relative to A is a difference of
	  nearby floats, not of two large rotated ones: precision does not drop far from the origin.
	- B is expressed in A's frame (sCollideConvexVsConvex): transform_2_to_1 = transform1.InversedRotationTranslation()
	  * transform2, and B's support goes through TransformedConvexObject.
	- The initial ioV is transform_2_to_1.GetTranslation() (B's origin relative to A's: "shape2.com - shape1.com"),
	  or Vec3::sAxisX() when it IsNearZero() (|v|^2 <= 1e-12): ConvexShape.cpp, sCollideConvexVsConvex.
	- inTolerance is CollideShapeSettings::mCollisionTolerance = cDefaultCollisionTolerance = 1.0e-4f
	  (Jolt/Physics/Collision/CollideShape.h, Jolt/Physics/PhysicsSettings.h: "If objects are closer than this distance,
	  they are considered to be colliding (used for GJK)"), passed through GetPenetrationDepthStepGJK unchanged.
	- inMaxDistSq is FLT_MAX (Jolt passes the squared sum of the convex radii and the maximum separation distance; a
	  distance query has no cap, so the "distance bigger than max" early out never fires for finite inputs).
	- The witness points (in A's frame) go to the world as Jolt's do: transform1 * point, relative to the base offset
	  (sCollideConvexVsConvex), plus the base offset (ContactManifold::GetWorldSpaceContactPointOn1). The normal is
	  transform1.Multiply3x3(ioV).Normalized(), as the narrow phase normalizes CollideShapeResult::mPenetrationAxis
	  (PhysicsSystem.cpp).
	- Result: distance = sqrt of the returned squared distance. OVERLAP when GetClosestPoints returns 0 (full simplex,
	  |v| <= inTolerance, or |v|^2 <= FLT_EPSILON max|y|^2), with distance 0 and normal zero; else SEPARATED. The
	  original has no iteration cap (it stops when |v|^2 stops decreasing), so MAX_ITERATIONS never occurs.
	  iterations counts the support point evaluations of the main loop.

Deviations from the original:
	1.	Scalar float math on b4_gjk::Vec3 instead of Jolt's SIMD Vec3 / Vec4 / UVec4 / Mat44 (no W lane), with the
		operation order of Jolt's SSE code: Dot is (x + y) + z (Vec3::ReduceSum); Mat44 * Vec3 is ((c0 x + c1 y) + c2 z)
		+ c3; Mat44 * Mat44 adds the translation column times the w of each column, as Jolt does; vector negation is
		0 - v (Neg below, as _mm_sub_ps(0, v), so -(+0) is +0); Vec4::GetSignBits reads the sign bits (-0 counts as
		negative); Mat44::sRotation is Jolt's scalar path (equal to its SSE4.1 path, Jolt makes sure of that).
		DifferenceOfProducts and Vec3::CrossPrecise are Jolt's JPH_USE_FMADD versions with fmaf (Jolt's default on
		x86-64 with FMA and on ARM64; correctly rounded on the CPU and the GPU alike). Device code is compiled with
		nvcc's default -fmad=true: other a * b + c become FMAs on the GPU (see above).
	2.	Only GetClosestPoints and what it uses: no Intersects, CastRay, CastShape, GetClosestPointsSimplex,
		UpdatePointSetY / P / PQ. No JPH_GJK_DEBUG code (Trace, DebugRenderer, DrawState), no JPH_ASSERT, no JPH_DEBUG
		memset of the outputs. Jolt's if constexpr, templates and branch structure are kept.
	3.	The support of a convex is ConvexHullShape::HullWithConvex::GetSupport (a hull without convex radius, unscaled:
		the max dot over the points, first wins on ties, -FLT_MAX / zero start) over the Convex's float4 points, all of
		them (Jolt's hull keeps only its vertices; interior points never win), in the Convex's own frame (Jolt's hull
		points are relative to the center of mass, and the transforms are the center of mass transforms: here the
		Convex's frame plays that role).
	4.	An iteration counter (GJKClosestPoint::mNumIterations), incremented per support evaluation of the main loop.
	5.	The entry stands for ProcessBodyPair + sCollideConvexVsConvex's use of GetClosestPoints: no body pair / bounding
		box early outs, no convex radius, no EPA (no penetration depth: overlap is reported as such), inMaxDistSq =
		FLT_MAX, world space outputs (Jolt's are relative to the base offset).
	6.	When the simplex ends as a tetrahedron (origin inside, distance 0) Jolt leaves outPointA / outPointB untouched
		(undefined): the entry starts them at A's origin, so an overlap may report A's position as both witness points.
	7.	uint32 is unsigned int; UVec4 results of comparisons are four bools (UVec4 below).
*/
#ifndef B4_GJK_JOLT_H
#define B4_GJK_JOLT_H

#include "gjk_common.h"

namespace b4_gjk
{
namespace jolt
{
typedef unsigned int uint32;

//	-- Jolt/Physics/PhysicsSettings.h -------------------------------------------------------------------------------------

//	If objects are closer than this distance, they are considered to be colliding (used for GJK) (unit: meter)
constexpr float cDefaultCollisionTolerance = 1.0e-4f;

//	-- Jolt/Math/Math.h, Jolt/Core/Core.h (std::min, std::max) -------------------------------------------------------------

B4_GJK_HD float Min(float inA, float inB) { return inB < inA ? inB : inA; }  //	std::min
B4_GJK_HD float Max(float inA, float inB) { return inA < inB ? inB : inA; }  //	std::max

//	Clamp a value between two values
B4_GJK_HD float Clamp(float inV, float inMin, float inMax) { return Min(Max(inV, inMin), inMax); }

//	Square a value
B4_GJK_HD float Square(float inV) { return inV * inV; }

//	Calculates inA * inB - inC * inD with more precision (the JPH_USE_FMADD version)
B4_GJK_HD float DifferenceOfProducts(float inA, float inB, float inC, float inD)
{
	float cd = inC * inD;
	float err = fmaf(-inC, inD, cd);
	float dop = fmaf(inA, inB, -cd);
	return dop + err;
}

//	-- Jolt/Math/Vec3.inl, Vec4.inl: what Jolt's SIMD vectors do, on b4_gjk::Vec3 -------------------------------------------

B4_GJK_HD Vec3 sZero() { return zero3(); }
B4_GJK_HD Vec3 sAxisX() { return makeVec3(1.0f, 0.0f, 0.0f); }

//	Vec3::operator - (): _mm_sub_ps(_mm_setzero_ps(), v), so +0 stays +0
B4_GJK_HD Vec3 Neg(Vec3 inV) { return makeVec3(0.0f - inV.x, 0.0f - inV.y, 0.0f - inV.z); }

//	Vec3::operator * (Vec3Arg): component wise
B4_GJK_HD Vec3 Mul(Vec3 inA, Vec3 inB) { return makeVec3(inA.x * inB.x, inA.y * inB.y, inA.z * inB.z); }

//	Vec3::sFusedMultiplyAdd (JPH_USE_FMADD: _mm_fmadd_ps)
B4_GJK_HD Vec3 sFusedMultiplyAdd(Vec3 inMul1, Vec3 inMul2, Vec3 inAdd)
{
	return makeVec3(fmaf(inMul1.x, inMul2.x, inAdd.x), fmaf(inMul1.y, inMul2.y, inAdd.y), fmaf(inMul1.z, inMul2.z, inAdd.z));
}

//	Vec3::sDifferenceOfProducts: inA * inB - inC * inD with more precision (the JPH_USE_FMADD version)
B4_GJK_HD Vec3 sDifferenceOfProducts(Vec3 inA, Vec3 inB, Vec3 inC, Vec3 inD)
{
	Vec3 cd = Mul(inC, inD);
	Vec3 err = sFusedMultiplyAdd(Neg(inC), inD, cd);
	Vec3 dop = sFusedMultiplyAdd(inA, inB, Neg(cd));
	return dop + err;
}

//	Vec3::Swizzle<SWIZZLE_Y, SWIZZLE_Z, SWIZZLE_X>
B4_GJK_HD Vec3 SwizzleYZX(Vec3 inV) { return makeVec3(inV.y, inV.z, inV.x); }

//	Vec3::CrossPrecise: the cross product inA x inB, each component a DifferenceOfProducts
B4_GJK_HD Vec3 CrossPrecise(Vec3 inA, Vec3 inB) { return SwizzleYZX(sDifferenceOfProducts(inA, SwizzleYZX(inB), SwizzleYZX(inA), inB)); }

//	Vec3::IsNearZero
B4_GJK_HD bool IsNearZero(Vec3 inV, float inMaxDistSq = 1.0e-12f) { return lengthSq(inV) <= inMaxDistSq; }

//	Vec3::Normalized: *this / Length()
B4_GJK_HD Vec3 Normalized(Vec3 inV) { return inV / sqrtf(lengthSq(inV)); }

//	The four lanes of a UVec4 comparison result
struct UVec4
{
	bool mX, mY, mZ, mW;

	B4_GJK_HD bool GetX() const { return mX; }
	B4_GJK_HD bool GetY() const { return mY; }
	B4_GJK_HD bool GetZ() const { return mZ; }
	B4_GJK_HD bool GetW() const { return mW; }
};

//	Vec4::GetSignBits: the sign bits (_mm_movemask_ps), so -0 counts as negative
B4_GJK_HD int GetSignBits(float inX, float inY, float inZ, float inW)
{
	return (copysignf(1.0f, inX) < 0.0f ? 1 : 0) | (copysignf(1.0f, inY) < 0.0f ? 2 : 0) | (copysignf(1.0f, inZ) < 0.0f ? 4 : 0) |
		   (copysignf(1.0f, inW) < 0.0f ? 8 : 0);
}

//	-- Jolt/Math/Mat44.inl, for rotation + translation matrices ------------------------------------------------------------

//	Columns 0..2 the rotation (w 0), column 3 the translation (w 1); the w row is implicit.
struct Mat44
{
	Vec3 mCol[4];

	//	Mat44::sRotation, its scalar path (equal to its SSE4.1 path)
	static B4_GJK_HD Mat44 sRotation(Quat inQuat)
	{
		//	See: https://en.wikipedia.org/wiki/Quaternions_and_spatial_rotation section 'Quaternion-derived rotation matrix'
		float x = inQuat.x;
		float y = inQuat.y;
		float z = inQuat.z;
		float w = inQuat.w;

		float tx = x + x;  //	Note: Using x + x instead of 2.0f * x to force this function to return the same value as the SSE4.1 version across platforms.
		float ty = y + y;
		float tz = z + z;

		float xx = tx * x;
		float yy = ty * y;
		float zz = tz * z;
		float xy = tx * y;
		float xz = tx * z;
		float xw = tx * w;
		float yz = ty * z;
		float yw = ty * w;
		float zw = tz * w;

		Mat44 m;
		m.mCol[0] = makeVec3((1.0f - yy) - zz, xy + zw, xz - yw);  //	Note: Added extra brackets to force this function to return the same value as the SSE4.1 version across platforms.
		m.mCol[1] = makeVec3(xy - zw, (1.0f - zz) - xx, yz + xw);
		m.mCol[2] = makeVec3(xz + yw, yz - xw, (1.0f - xx) - yy);
		m.mCol[3] = sZero();
		return m;
	}

	//	Mat44::sRotationTranslation
	static B4_GJK_HD Mat44 sRotationTranslation(Quat inR, Vec3 inT)
	{
		Mat44 m = sRotation(inR);
		m.mCol[3] = inT;  //	SetTranslation
		return m;
	}

	B4_GJK_HD Vec3 GetTranslation() const { return mCol[3]; }

	//	Mat44::PostTranslated: the translation moved by inTranslation
	B4_GJK_HD Mat44 PostTranslated(Vec3 inTranslation) const
	{
		Mat44 m = *this;
		m.mCol[3] = GetTranslation() + inTranslation;
		return m;
	}

	//	Mat44::Multiply3x3: ((c0 x + c1 y) + c2 z)
	B4_GJK_HD Vec3 Multiply3x3(Vec3 inV) const { return mCol[0] * inV.x + mCol[1] * inV.y + mCol[2] * inV.z; }

	//	Mat44::Transposed3x3: the transposed rotation, no translation
	B4_GJK_HD Mat44 Transposed3x3() const
	{
		Mat44 result;
		result.mCol[0] = makeVec3(mCol[0].x, mCol[1].x, mCol[2].x);
		result.mCol[1] = makeVec3(mCol[0].y, mCol[1].y, mCol[2].y);
		result.mCol[2] = makeVec3(mCol[0].z, mCol[1].z, mCol[2].z);
		result.mCol[3] = sZero();
		return result;
	}

	//	Mat44::Multiply3x3Transposed
	B4_GJK_HD Vec3 Multiply3x3Transposed(Vec3 inV) const { return Transposed3x3().Multiply3x3(inV); }

	//	Mat44::operator * (Vec3Arg): ((c0 x + c1 y) + c2 z) + c3
	B4_GJK_HD Vec3 operator*(Vec3 inV) const { return Multiply3x3(inV) + mCol[3]; }

	//	Mat44::operator * (Mat44Arg): column i is ((c0 m.x + c1 m.y) + c2 m.z) + c3 m.w, m.w 0 for the rotation columns
	//	(kept: adding c3 * 0 turns a -0 into +0, as Jolt's does) and 1 for the translation
	B4_GJK_HD Mat44 operator*(const Mat44& inM) const
	{
		Mat44 result;
		for (int i = 0; i < 3; ++i) result.mCol[i] = Multiply3x3(inM.mCol[i]) + mCol[3] * 0.0f;
		result.mCol[3] = Multiply3x3(inM.mCol[3]) + mCol[3];
		return result;
	}

	//	Mat44::InversedRotationTranslation
	B4_GJK_HD Mat44 InversedRotationTranslation() const
	{
		Mat44 m = Transposed3x3();
		m.mCol[3] = Neg(m.Multiply3x3(GetTranslation()));
		return m;
	}
};

//	-- Jolt/Physics/Collision/Shape/ConvexHullShape.cpp, Jolt/Geometry/ConvexSupport.h ----------------------------------------

//	ConvexHullShape::HullWithConvex::GetSupport (no convex radius, unscaled), over a Convex's points (float4, w unused)
struct PointCloudSupport
{
	const float4* mPoints;
	int mNumPoints;

	B4_GJK_HD Vec3 GetSupport(Vec3 inDirection) const
	{
		//	Find the point with the highest projection on inDirection
		float best_dot = -FLT_MAX;
		Vec3 best_point = sZero();

		for (int i = 0; i < mNumPoints; ++i)
		{
			Vec3 point = makeVec3(mPoints[i].x, mPoints[i].y, mPoints[i].z);

			//	Check if its support is bigger than the current max
			float dot = b4_gjk::dot(point, inDirection);
			if (dot > best_dot)
			{
				best_dot = dot;
				best_point = point;
			}
		}

		return best_point;
	}
};

//	Structure that transforms a convex object (supports only uniform scaling)
template <typename ConvexObject>
struct TransformedConvexObject
{
	//	Create transformed convex object.
	B4_GJK_HD TransformedConvexObject(const Mat44& inTransform, const ConvexObject& inObject) : mTransform(inTransform), mObject(inObject) {}

	//	Calculate the support vector for this convex shape.
	B4_GJK_HD Vec3 GetSupport(Vec3 inDirection) const { return mTransform * mObject.GetSupport(mTransform.Multiply3x3Transposed(inDirection)); }

	Mat44 mTransform;
	const ConvexObject& mObject;
};

//	-- Jolt/Geometry/ClosestPoint.h --------------------------------------------------------------------------------------------

//	Helper utils to find the closest point to a line segment, triangle or tetrahedron
namespace ClosestPoint
{
//	Compute barycentric coordinates of closest point to origin for infinite line defined by (inA, inB)
//	Point can then be computed as inA * outU + inB * outV
//	Returns false if the points inA, inB do not form a line (are at the same point)
B4_GJK_HD bool GetBaryCentricCoordinates(Vec3 inA, Vec3 inB, float& outU, float& outV)
{
	Vec3 ab = inB - inA;
	float denominator = lengthSq(ab);
	if (denominator < Square(FLT_EPSILON))
	{
		//	Degenerate line segment, fallback to points
		if (lengthSq(inA) < lengthSq(inB))
		{
			//	A closest
			outU = 1.0f;
			outV = 0.0f;
		}
		else
		{
			//	B closest
			outU = 0.0f;
			outV = 1.0f;
		}
		return false;
	}
	else
	{
		outV = -dot(inA, ab) / denominator;
		outU = 1.0f - outV;
	}
	return true;
}

//	Compute barycentric coordinates of closest point to origin for plane defined by (inA, inB, inC)
//	Point can then be computed as inA * outU + inB * outV + inC * outW
//	Returns false if the points inA, inB, inC do not form a plane (are on the same line or at the same point)
B4_GJK_HD bool GetBaryCentricCoordinates(Vec3 inA, Vec3 inB, Vec3 inC, float& outU, float& outV, float& outW)
{
	//	Taken from: Real-Time Collision Detection - Christer Ericson (Section: Barycentric Coordinates)
	//	With p = 0
	//	Adjusted to always include the shortest edge of the triangle in the calculation to improve numerical accuracy

	//	First calculate the three edges
	Vec3 v0 = inB - inA;
	Vec3 v1 = inC - inA;
	Vec3 v2 = inC - inB;

	//	Make sure that the shortest edge is included in the calculation to keep the products a * b - c * d as small as possible to preserve accuracy
	float d00 = lengthSq(v0);
	float d11 = lengthSq(v1);
	float d22 = lengthSq(v2);
	if (d00 <= d22)
	{
		//	Use v0 and v1 to calculate barycentric coordinates
		float d01 = dot(v0, v1);

		//	Denominator must be positive:
		//	|v0|^2 * |v1|^2 - (v0 . v1)^2 = |v0|^2 * |v1|^2 * (1 - cos(angle)^2) >= 0
		float denominator = DifferenceOfProducts(d00, d11, d01, d01);
		//	(1 - cos(angle)^2) == 1.0e-6 or angle ~ 0.06 degrees which means the triangle is degenerate and we fall back to calculating the closest point on the longest edge
		if (denominator <= 1.0e-6f * d00 * d11)
		{
			//	Degenerate triangle, return coordinates along longest edge
			if (d00 > d11)
			{
				GetBaryCentricCoordinates(inA, inB, outU, outV);
				outW = 0.0f;
			}
			else
			{
				GetBaryCentricCoordinates(inA, inC, outU, outW);
				outV = 0.0f;
			}
			return false;
		}
		else
		{
			float a0 = dot(inA, v0);
			float a1 = dot(inA, v1);
			outV = DifferenceOfProducts(d01, a1, d11, a0) / denominator;
			outW = DifferenceOfProducts(d01, a0, d00, a1) / denominator;
			outU = 1.0f - outV - outW;
		}
	}
	else
	{
		//	Use v1 and v2 to calculate barycentric coordinates
		float d12 = dot(v1, v2);

		float denominator = DifferenceOfProducts(d11, d22, d12, d12);
		if (denominator <= 1.0e-6f * d11 * d22)
		{
			//	Degenerate triangle, return coordinates along longest edge
			if (d11 > d22)
			{
				GetBaryCentricCoordinates(inA, inC, outU, outW);
				outV = 0.0f;
			}
			else
			{
				GetBaryCentricCoordinates(inB, inC, outV, outW);
				outU = 0.0f;
			}
			return false;
		}
		else
		{
			float c1 = dot(inC, v1);
			float c2 = dot(inC, v2);
			outU = DifferenceOfProducts(d22, c1, d12, c2) / denominator;
			outV = DifferenceOfProducts(d11, c2, d12, c1) / denominator;
			outW = 1.0f - outU - outV;
		}
	}
	return true;
}

//	Get the closest point to the origin of line (inA, inB)
//	outSet describes which features are closest: 1 = a, 2 = b, 3 = line segment ab
B4_GJK_HD Vec3 GetClosestPointOnLine(Vec3 inA, Vec3 inB, uint32& outSet)
{
	float u, v;
	GetBaryCentricCoordinates(inA, inB, u, v);
	if (v <= 0.0f)
	{
		//	inA is closest point
		outSet = 0b0001;
		return inA;
	}
	else if (u <= 0.0f)
	{
		//	inB is closest point
		outSet = 0b0010;
		return inB;
	}
	else
	{
		//	Closest point lies on line inA inB
		outSet = 0b0011;
		return u * inA + v * inB;
	}
}

//	Get the closest point to the origin of triangle (inA, inB, inC)
//	outSet describes which features are closest: 1 = a, 2 = b, 4 = c, 5 = line segment ac, 7 = triangle interior etc.
//	If MustIncludeC is true, the function assumes that C is part of the closest feature (vertex, edge, face) and does less work, if the assumption is not true then a closest point to the other features is returned.
template <bool MustIncludeC = false>
B4_GJK_HD Vec3 GetClosestPointOnTriangle(Vec3 inA, Vec3 inB, Vec3 inC, uint32& outSet)
{
	//	Taken from: Real-Time Collision Detection - Christer Ericson (Section: Closest Point on Triangle to Point)
	//	With p = 0

	//	The most accurate normal is calculated by using the two shortest edges
	//	See: https://box2d.org/posts/2014/01/troublesome-triangle/
	//	The difference in normals is most pronounced when one edge is much smaller than the others (in which case the other 2 must have roughly the same length).
	//	Therefore we can suffice by just picking the shortest from 2 edges and use that with the 3rd edge to calculate the normal.
	//	In this case we ensure that ab is shorter than bc by swapping a and c if it is not.
	bool swap_ac;
	{
		Vec3 ba = inA - inB;
		Vec3 bc = inC - inB;
		swap_ac = dot(bc, bc) < dot(ba, ba);  //	Vec4::sLess(bc.DotV4(bc), ba.DotV4(ba))
	}
	Vec3 a = swap_ac ? inC : inA;  //	Vec3::sSelect(inA, inC, swap_ac)
	Vec3 c = swap_ac ? inA : inC;  //	Vec3::sSelect(inC, inA, swap_ac)

	//	Calculate normal
	Vec3 ab = inB - a;
	Vec3 ac = c - a;
	Vec3 n = CrossPrecise(ab, ac);
	float n_len_sq = lengthSq(n);

	//	Check degenerate
	if (n_len_sq < 1.0e-10f)  //	Square(FLT_EPSILON) was too small and caused numerical problems, see test case TestCollideParallelTriangleVsCapsule
	{
		//	Degenerate, fallback to vertices and edges

		//	Start with vertex C being the closest
		uint32 closest_set = 0b0100;
		Vec3 closest_point = inC;
		float best_dist_sq = lengthSq(inC);

		//	If the closest point must include C then A or B cannot be closest
		//	Note that we test vertices first because we want to prefer a closest vertex over a closest edge (this results in an outSet with fewer bits set)
		if constexpr (!MustIncludeC)
		{
			//	Try vertex A
			float a_len_sq = lengthSq(inA);
			if (a_len_sq < best_dist_sq)
			{
				closest_set = 0b0001;
				closest_point = inA;
				best_dist_sq = a_len_sq;
			}

			//	Try vertex B
			float b_len_sq = lengthSq(inB);
			if (b_len_sq < best_dist_sq)
			{
				closest_set = 0b0010;
				closest_point = inB;
				best_dist_sq = b_len_sq;
			}
		}

		//	Edge AC
		float ac_len_sq = lengthSq(ac);
		if (ac_len_sq > Square(FLT_EPSILON))
		{
			float v = Clamp(-dot(a, ac) / ac_len_sq, 0.0f, 1.0f);
			Vec3 q = a + v * ac;
			float dist_sq = lengthSq(q);
			if (dist_sq < best_dist_sq)
			{
				closest_set = 0b0101;
				closest_point = q;
				best_dist_sq = dist_sq;
			}
		}

		//	Edge BC
		Vec3 bc = inC - inB;
		float bc_len_sq = lengthSq(bc);
		if (bc_len_sq > Square(FLT_EPSILON))
		{
			float v = Clamp(-dot(inB, bc) / bc_len_sq, 0.0f, 1.0f);
			Vec3 q = inB + v * bc;
			float dist_sq = lengthSq(q);
			if (dist_sq < best_dist_sq)
			{
				closest_set = 0b0110;
				closest_point = q;
				best_dist_sq = dist_sq;
			}
		}

		//	If the closest point must include C then AB cannot be closest
		if constexpr (!MustIncludeC)
		{
			//	Edge AB
			ab = inB - inA;
			float ab_len_sq = lengthSq(ab);
			if (ab_len_sq > Square(FLT_EPSILON))
			{
				float v = Clamp(-dot(inA, ab) / ab_len_sq, 0.0f, 1.0f);
				Vec3 q = inA + v * ab;
				float dist_sq = lengthSq(q);
				if (dist_sq < best_dist_sq)
				{
					closest_set = 0b0011;
					closest_point = q;
					best_dist_sq = dist_sq;
				}
			}
		}

		outSet = closest_set;
		return closest_point;
	}

	//	Check if P in vertex region outside A
	Vec3 ap = Neg(a);
	float d1 = dot(ab, ap);
	float d2 = dot(ac, ap);
	if (d1 <= 0.0f && d2 <= 0.0f)
	{
		outSet = swap_ac ? 0b0100 : 0b0001;
		return a;  //	barycentric coordinates (1,0,0)
	}

	//	Check if P in vertex region outside B
	Vec3 bp = Neg(inB);
	float d3 = dot(ab, bp);
	float d4 = dot(ac, bp);
	if (d3 >= 0.0f && d4 <= d3)
	{
		outSet = 0b0010;
		return inB;  //	barycentric coordinates (0,1,0)
	}

	//	Check if P in edge region of AB, if so return projection of P onto AB
	if (d1 * d4 <= d3 * d2 && d1 >= 0.0f && d3 <= 0.0f)
	{
		float v = d1 / (d1 - d3);
		outSet = swap_ac ? 0b0110 : 0b0011;
		return a + v * ab;  //	barycentric coordinates (1-v,v,0)
	}

	//	Check if P in vertex region outside C
	Vec3 cp = Neg(c);
	float d5 = dot(ab, cp);
	float d6 = dot(ac, cp);
	if (d6 >= 0.0f && d5 <= d6)
	{
		outSet = swap_ac ? 0b0001 : 0b0100;
		return c;  //	barycentric coordinates (0,0,1)
	}

	//	Check if P in edge region of AC, if so return projection of P onto AC
	if (d5 * d2 <= d1 * d6 && d2 >= 0.0f && d6 <= 0.0f)
	{
		float w = d2 / (d2 - d6);
		outSet = 0b0101;
		return a + w * ac;  //	barycentric coordinates (1-w,0,w)
	}

	//	Check if P in edge region of BC, if so return projection of P onto BC
	float d4_d3 = d4 - d3;
	float d5_d6 = d5 - d6;
	if (d3 * d6 <= d5 * d4 && d4_d3 >= 0.0f && d5_d6 >= 0.0f)
	{
		float w = d4_d3 / (d4_d3 + d5_d6);
		outSet = swap_ac ? 0b0011 : 0b0110;
		return inB + w * (c - inB);  //	barycentric coordinates (0,1-w,w)
	}

	//	P inside face region.
	//	Here we deviate from Christer Ericson's article to improve accuracy.
	//	Determine distance between triangle and origin: distance = (centroid - origin) . normal / |normal|
	//	Closest point to origin is then: distance . normal / |normal|
	//	Note that this way of calculating the closest point is much more accurate than first calculating barycentric coordinates
	//	and then calculating the closest point based on those coordinates.
	outSet = 0b0111;
	return n * dot(a + inB + c, n) / (3.0f * n_len_sq);
}

//	Check if the origin is outside the plane of triangle (inA, inB, inC). inD specifies the front side of the plane.
//	(Not used by GetClosestPoints, which tests the four planes at once with OriginOutsideOfTetrahedronPlanes.)
B4_GJK_HD bool OriginOutsideOfPlane(Vec3 inA, Vec3 inB, Vec3 inC, Vec3 inD)
{
	//	Taken from: Real-Time Collision Detection - Christer Ericson (Section: Closest Point on Tetrahedron to Point)
	//	With p = 0

	//	Test if point p and d lie on opposite sides of plane through abc
	Vec3 n = CrossPrecise(inB - inA, inC - inA);
	float signp = dot(inA, n);		  //	[AP AB AC]
	float signd = dot(inD - inA, n);  //	[AD AB AC]

	//	Points on opposite sides if expression signs are the same
	//	Note that we left out the minus sign in signp so we need to check > 0 instead of < 0 as in Christer's book
	//	We compare against a small negative value to allow for a little bit of slop in the calculations
	return signp * signd > -FLT_EPSILON;
}

//	Returns for each of the planes of the tetrahedron if the origin is inside it
//	Roughly equivalent to:
//		[OriginOutsideOfPlane(inA, inB, inC, inD),
//		 OriginOutsideOfPlane(inA, inC, inD, inB),
//		 OriginOutsideOfPlane(inA, inD, inB, inC),
//		 OriginOutsideOfPlane(inB, inD, inC, inA)]
B4_GJK_HD UVec4 OriginOutsideOfTetrahedronPlanes(Vec3 inA, Vec3 inB, Vec3 inC, Vec3 inD)
{
	Vec3 ab = inB - inA;
	Vec3 ac = inC - inA;
	Vec3 ad = inD - inA;
	Vec3 bd = inD - inB;
	Vec3 bc = inC - inB;

	Vec3 ab_cross_ac = CrossPrecise(ab, ac);
	Vec3 ac_cross_ad = CrossPrecise(ac, ad);
	Vec3 ad_cross_ab = CrossPrecise(ad, ab);
	Vec3 bd_cross_bc = CrossPrecise(bd, bc);

	//	For each plane get the side on which the origin is
	float signp0 = dot(inA, ab_cross_ac);  //	ABC
	float signp1 = dot(inA, ac_cross_ad);  //	ACD
	float signp2 = dot(inA, ad_cross_ab);  //	ADB
	float signp3 = dot(inB, bd_cross_bc);  //	BDC

	//	For each plane get the side that is outside (determined by the 4th point)
	float signd0 = dot(ad, ab_cross_ac);   //	D
	float signd1 = dot(ab, ac_cross_ad);   //	B
	float signd2 = dot(ac, ad_cross_ab);   //	C
	float signd3 = -dot(ab, bd_cross_bc);  //	A

	//	The winding of all triangles has been chosen so that signd should have the
	//	same sign for all components. If this is not the case the tetrahedron
	//	is degenerate and we return that the origin is in front of all sides
	int sign_bits = GetSignBits(signd0, signd1, signd2, signd3);
	switch (sign_bits)
	{
		case 0:
			//	All positive
			return UVec4{signp0 >= -FLT_EPSILON, signp1 >= -FLT_EPSILON, signp2 >= -FLT_EPSILON, signp3 >= -FLT_EPSILON};

		case 0xf:
			//	All negative
			return UVec4{signp0 <= FLT_EPSILON, signp1 <= FLT_EPSILON, signp2 <= FLT_EPSILON, signp3 <= FLT_EPSILON};

		default:
			//	Mixed signs, degenerate tetrahedron
			return UVec4{true, true, true, true};
	}
}

//	Get the closest point between tetrahedron (inA, inB, inC, inD) to the origin
//	outSet specifies which feature was closest, 1 = a, 2 = b, 4 = c, 8 = d. Edges have 2 bits set, triangles 3 and if the point is in the interior 4 bits are set.
//	If MustIncludeD is true, the function assumes that D is part of the closest feature (vertex, edge, face, tetrahedron) and does less work, if the assumption is not true then a closest point to the other features is returned.
template <bool MustIncludeD = false>
B4_GJK_HD Vec3 GetClosestPointOnTetrahedron(Vec3 inA, Vec3 inB, Vec3 inC, Vec3 inD, uint32& outSet)
{
	//	Taken from: Real-Time Collision Detection - Christer Ericson (Section: Closest Point on Tetrahedron to Point)
	//	With p = 0

	//	Start out assuming point inside all halfspaces, so closest to itself
	uint32 closest_set = 0b1111;
	Vec3 closest_point = sZero();
	float best_dist_sq = FLT_MAX;

	//	Determine for each of the faces of the tetrahedron if the origin is in front of the plane
	UVec4 origin_out_of_planes = OriginOutsideOfTetrahedronPlanes(inA, inB, inC, inD);

	//	If point outside face abc then compute closest point on abc
	if (origin_out_of_planes.GetX())  //	OriginOutsideOfPlane(inA, inB, inC, inD)
	{
		if constexpr (MustIncludeD)
		{
			//	If the closest point must include D then ABC cannot be closest but the closest point
			//	cannot be an interior point either so we return A as closest point
			closest_set = 0b0001;
			closest_point = inA;
		}
		else
		{
			//	Test the face normally
			closest_point = GetClosestPointOnTriangle<false>(inA, inB, inC, closest_set);
		}
		best_dist_sq = lengthSq(closest_point);
	}

	//	Repeat test for face acd
	if (origin_out_of_planes.GetY())  //	OriginOutsideOfPlane(inA, inC, inD, inB)
	{
		uint32 set;
		Vec3 q = GetClosestPointOnTriangle<MustIncludeD>(inA, inC, inD, set);
		float dist_sq = lengthSq(q);
		if (dist_sq < best_dist_sq)
		{
			best_dist_sq = dist_sq;
			closest_point = q;
			closest_set = (set & 0b0001) + ((set & 0b0110) << 1);
		}
	}

	//	Repeat test for face adb
	if (origin_out_of_planes.GetZ())  //	OriginOutsideOfPlane(inA, inD, inB, inC)
	{
		//	Keep original vertex order, it doesn't matter if the triangle is facing inward or outward
		//	and it improves consistency for GJK which will always add a new vertex D and keep the closest
		//	feature from the previous iteration in ABC
		uint32 set;
		Vec3 q = GetClosestPointOnTriangle<MustIncludeD>(inA, inB, inD, set);
		float dist_sq = lengthSq(q);
		if (dist_sq < best_dist_sq)
		{
			best_dist_sq = dist_sq;
			closest_point = q;
			closest_set = (set & 0b0011) + ((set & 0b0100) << 1);
		}
	}

	//	Repeat test for face bdc
	if (origin_out_of_planes.GetW())  //	OriginOutsideOfPlane(inB, inD, inC, inA)
	{
		//	Keep original vertex order, it doesn't matter if the triangle is facing inward or outward
		//	and it improves consistency for GJK which will always add a new vertex D and keep the closest
		//	feature from the previous iteration in ABC
		uint32 set;
		Vec3 q = GetClosestPointOnTriangle<MustIncludeD>(inB, inC, inD, set);
		float dist_sq = lengthSq(q);
		if (dist_sq < best_dist_sq)
		{
			closest_point = q;
			closest_set = set << 1;
		}
	}

	outSet = closest_set;
	return closest_point;
}
}  // namespace ClosestPoint

//	-- Jolt/Geometry/GJKClosestPoint.h ----------------------------------------------------------------------------------------

//	Convex vs convex collision detection
//	Based on: A Fast and Robust GJK Implementation for Collision Detection of Convex Objects - Gino van den Bergen
class GJKClosestPoint
{
private:
	//	Get new closest point to origin given simplex mY of mNumPoints points
	//
	//	@param inPrevVLenSq Length of |outV|^2 from the previous iteration, used as a maximum value when selecting a new closest point.
	//	@param outV Closest point
	//	@param outVLenSq |outV|^2
	//	@param outSet Set of points that form the new simplex closest to the origin (bit 1 = mY[0], bit 2 = mY[1], ...)
	//
	//	If LastPointPartOfClosestFeature is true then the last point added will be assumed to be part of the closest feature and the function will do less work.
	//
	//	@return True if new closest point was found.
	//	False if the function failed, in this case the output variables are not modified
	template <bool LastPointPartOfClosestFeature>
	B4_GJK_HD bool GetClosest(float inPrevVLenSq, Vec3& outV, float& outVLenSq, uint32& outSet) const
	{
		uint32 set;
		Vec3 v;

		switch (mNumPoints)
		{
			case 1:
				//	Single point
				set = 0b0001;
				v = mY[0];
				break;

			case 2:
				//	Line segment
				v = ClosestPoint::GetClosestPointOnLine(mY[0], mY[1], set);
				break;

			case 3:
				//	Triangle
				v = ClosestPoint::GetClosestPointOnTriangle<LastPointPartOfClosestFeature>(mY[0], mY[1], mY[2], set);
				break;

			case 4:
				//	Tetrahedron
				v = ClosestPoint::GetClosestPointOnTetrahedron<LastPointPartOfClosestFeature>(mY[0], mY[1], mY[2], mY[3], set);
				break;

			default:
				return false;
		}

		float v_len_sq = lengthSq(v);
		if (v_len_sq < inPrevVLenSq)  //	Note, comparison order important: If v_len_sq is NaN then this expression will be false so we will return false
		{
			//	Return closest point
			outV = v;
			outVLenSq = v_len_sq;
			outSet = set;
			return true;
		}

		//	No better match found
		return false;
	}

	//	Get max(|Y_0|^2 .. |Y_n|^2)
	B4_GJK_HD float GetMaxYLengthSq() const
	{
		float y_len_sq = lengthSq(mY[0]);
		for (int i = 1; i < mNumPoints; ++i) y_len_sq = Max(y_len_sq, lengthSq(mY[i]));
		return y_len_sq;
	}

	//	Remove points that are not in the set, updates mY, mP and mQ
	B4_GJK_HD void UpdatePointSetYPQ(uint32 inSet)
	{
		int num_points = 0;
		for (int i = 0; i < mNumPoints; ++i)
			if ((inSet & (1 << i)) != 0)
			{
				mY[num_points] = mY[i];
				mP[num_points] = mP[i];
				mQ[num_points] = mQ[i];
				++num_points;
			}
		mNumPoints = num_points;
	}

	//	Calculate closest points on A and B
	B4_GJK_HD void CalculatePointAAndB(Vec3& outPointA, Vec3& outPointB) const
	{
		switch (mNumPoints)
		{
			case 1:
				outPointA = mP[0];
				outPointB = mQ[0];
				break;

			case 2:
			{
				float u, v;
				ClosestPoint::GetBaryCentricCoordinates(mY[0], mY[1], u, v);
				outPointA = u * mP[0] + v * mP[1];
				outPointB = u * mQ[0] + v * mQ[1];
			}
			break;

			case 3:
			{
				float u, v, w;
				ClosestPoint::GetBaryCentricCoordinates(mY[0], mY[1], mY[2], u, v, w);
				outPointA = u * mP[0] + v * mP[1] + w * mP[2];
				outPointB = u * mQ[0] + v * mQ[1] + w * mQ[2];
			}
			break;

			case 4:
				break;
		}
	}

public:
	//	Get closest points between inA and inB
	//
	//	@param inA The convex object A, must support the GetSupport(Vec3) function.
	//	@param inB The convex object B, must support the GetSupport(Vec3) function.
	//	@param inTolerance The minimal distance between A and B before the objects are considered colliding and processing is terminated.
	//	@param inMaxDistSq The maximum squared distance between A and B before the objects are considered infinitely far away and processing is terminated.
	//	@param ioV Initial guess for the separating axis. Start with any non-zero vector if you don't know.
	//		If return value is 0, ioV = (0, 0, 0).
	//		If the return value is bigger than 0 but smaller than FLT_MAX, ioV will be the separating axis in the direction from A to B and its length the squared distance between A and B.
	//		If the return value is FLT_MAX, ioV will be the separating axis in the direction from A to B and the magnitude of the vector is meaningless.
	//	@param outPointA , outPointB
	//		If the return value is 0 the points are invalid.
	//		If the return value is bigger than 0 but smaller than FLT_MAX these will contain the closest point on A and B.
	//		If the return value is FLT_MAX the points are invalid.
	//
	//	@return The squared distance between A and B or FLT_MAX when they are further away than inMaxDistSq.
	template <typename A, typename B>
	B4_GJK_HD float GetClosestPoints(const A& inA, const B& inB, float inTolerance, float inMaxDistSq, Vec3& ioV, Vec3& outPointA, Vec3& outPointB)
	{
		float tolerance_sq = Square(inTolerance);

		//	Reset state
		mNumPoints = 0;
		mNumIterations = 0;

		//	Length^2 of v
		float v_len_sq = lengthSq(ioV);

		//	Previous length^2 of v
		float prev_v_len_sq = FLT_MAX;

		for (;;)
		{
			//	Get support points for shape A and B in the direction of v
			Vec3 p = inA.GetSupport(ioV);
			Vec3 q = inB.GetSupport(Neg(ioV));
			++mNumIterations;

			//	Get support point of the minkowski sum A - B of v
			Vec3 w = p - q;

			float dot = b4_gjk::dot(ioV, w);

			//	Test if we have a separation of more than inMaxDistSq, in which case we terminate early
			if (dot < 0.0f && dot * dot > v_len_sq * inMaxDistSq)
			{
				return FLT_MAX;
			}

			//	Store the point for later use
			mY[mNumPoints] = w;
			mP[mNumPoints] = p;
			mQ[mNumPoints] = q;
			++mNumPoints;

			uint32 set;
			if (!GetClosest<true>(prev_v_len_sq, ioV, v_len_sq, set))
			{
				--mNumPoints;  //	Undo add last point
				break;
			}

			//	If there are 4 points, the origin is inside the tetrahedron and we're done
			if (set == 0xf)
			{
				ioV = sZero();
				v_len_sq = 0.0f;
				break;
			}

			//	Update the points of the simplex
			UpdatePointSetYPQ(set);

			//	If v is very close to zero, we consider this a collision
			if (v_len_sq <= tolerance_sq)
			{
				ioV = sZero();
				v_len_sq = 0.0f;
				break;
			}

			//	If v is very small compared to the length of y, we also consider this a collision
			if (v_len_sq <= FLT_EPSILON * GetMaxYLengthSq())
			{
				ioV = sZero();
				v_len_sq = 0.0f;
				break;
			}

			//	The next separation axis to test is the negative of the closest point of the Minkowski sum to the origin
			//	Note: This must be done before terminating as converged since the separating axis is -v
			ioV = Neg(ioV);

			//	If the squared length of v is not changing enough, we've converged and there is no collision
			if (prev_v_len_sq - v_len_sq <= FLT_EPSILON * prev_v_len_sq)
			{
				//	v is a separating axis
				break;
			}
			prev_v_len_sq = v_len_sq;
		}

		//	Get the closest points
		CalculatePointAAndB(outPointA, outPointB);

		return v_len_sq;
	}

	//	(MMP) The support point evaluations of the last GetClosestPoints' main loop
	B4_GJK_HD int GetNumIterations() const { return mNumIterations; }

private:
	Vec3 mY[4];			   //	Support points on A - B
	Vec3 mP[4];			   //	Support point on A
	Vec3 mQ[4];			   //	Support point on B
	int mNumPoints = 0;	   //	Number of points in mY, mP and mQ that are valid
	int mNumIterations = 0;  //	(MMP) support point evaluations of the main loop
};

//	-- the entry: the narrow phase's call for two convex hulls, as a distance query -------------------------------------------

B4_GJK_HD Result distance(const Convex& a, const Convex& b)
{
	//	PhysicsSystem::ProcessBodyPair (Jolt/Physics/PhysicsSystem.cpp), the bodies' center of mass transforms being here
	//	the Convexes' frames: get transforms relative to body1
	Vec3 offset = a.position;
	Mat44 transform1 = Mat44::sRotation(a.orientation);
	Mat44 transform2 = Mat44::sRotationTranslation(b.orientation, b.position).PostTranslated(Neg(offset));

	//	ConvexShape::sCollideConvexVsConvex (inCenterOfMassTransform1 / 2 = transform1 / 2): get transforms
	Mat44 inverse_transform1 = transform1.InversedRotationTranslation();
	Mat44 transform_2_to_1 = inverse_transform1 * transform2;

	//	Note: As we don't remember the penetration axis from the last iteration, and it is likely that shape2 is pushed out of
	//	collision relative to shape1 by comparing their COM's, we use that as an initial penetration axis: shape2.com - shape1.com
	//	This has been seen to improve performance by approx. 1% over using a fixed axis like (1, 0, 0).
	Vec3 penetration_axis = transform_2_to_1.GetTranslation();

	//	Ensure that we do not pass in a near zero penetration axis
	if (IsNearZero(penetration_axis)) penetration_axis = sAxisX();

	PointCloudSupport shape1 = {a.points, a.count};
	PointCloudSupport shape2 = {b.points, b.count};

	//	Transform shape 2 in the space of shape 1
	TransformedConvexObject<PointCloudSupport> transformed2(transform_2_to_1, shape2);

	//	EPAPenetrationDepth::GetPenetrationDepthStepGJK's call, with no convex radius and no maximum distance. (Jolt leaves
	//	the points undefined when the simplex ends as a tetrahedron: they start at A's origin here.)
	GJKClosestPoint gjk;
	Vec3 point1 = sZero(), point2 = sZero();
	float dist_sq = gjk.GetClosestPoints(shape1, transformed2, cDefaultCollisionTolerance, FLT_MAX, penetration_axis, point1, point2);

	//	Convert to world space: relative to the base offset (sCollideConvexVsConvex), then the world
	//	(ContactManifold::GetWorldSpaceContactPointOn1 / 2: mBaseOffset + the relative point)
	Result r;
	r.pointA = offset + transform1 * point1;
	r.pointB = offset + transform1 * point2;
	r.iterations = gjk.GetNumIterations();
	if (dist_sq == 0.0f)
	{
		r.distance = 0.0f;
		r.normal = zero3();
		r.status = OVERLAP;
	}
	else
	{
		Vec3 penetration_axis_world = transform1.Multiply3x3(penetration_axis);
		r.distance = sqrtf(dist_sq);
		r.normal = Normalized(penetration_axis_world);
		r.status = SEPARATED;
	}
	return r;
}
}  // namespace jolt
}  // namespace b4_gjk

#endif  //B4_GJK_JOLT_H
