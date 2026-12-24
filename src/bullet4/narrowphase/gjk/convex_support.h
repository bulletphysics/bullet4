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

Support-function convex shapes for GJK / EPA (__host__ __device__, scalar float, POD, no virtual functions): a port of
Jolt Physics' convex shapes as its narrow phase sees them, ConvexShape::GetSupportFunction (the support point with or
without the convex radius), Shape::GetSupportingFace and Shape::GetLocalBounds. Ported from JoltPhysics at commit
db80c26d7d063594d6e6151f452a262afa468c58:

	Jolt/Physics/Collision/Shape/SphereShape.cpp		SphereNoConvex, SphereWithConvex, GetLocalBounds
	Jolt/Physics/Collision/Shape/BoxShape.cpp/.h		Box, GetSupportFunction, GetSupportingFace, GetLocalBounds
	Jolt/Physics/Collision/Shape/CapsuleShape.cpp		CapsuleNoConvex, CapsuleWithConvex, GetSupportingFace, ...
	Jolt/Physics/Collision/Shape/TaperedCapsuleShape.cpp	TaperedCapsule, the constructor (centers, center of mass,
														convex radius), CapsuleShapeSettings::Create, ...
	Jolt/Physics/Collision/Shape/CylinderShape.cpp		Cylinder, cCylinderTopFace, GetSupportingFace, ...
	Jolt/Physics/Collision/Shape/TaperedCylinderShape.cpp	TaperedCylinder, GetScaled, the constructor (center of mass),
														cTaperedCylinderFace, GetSupportingFace, ...
	Jolt/Physics/Collision/Shape/TriangleShape.cpp		TriangleNoConvex, TriangleWithConvex, GetSupportingFace, ...
	Jolt/Physics/Collision/Shape/ConvexHullShape.cpp	HullNoConvex, HullWithConvex, GetSupportFunction (the hull
														shrunk by the convex radius), GetSupportingFace, and from the
														constructor: the faces of each point (the ones used to shrink
														it first) and the reduction of the convex radius
	Jolt/Physics/Collision/Shape/ScaleHelpers.h			ScaleConvexRadius
	Jolt/Geometry/ConvexSupport.h						TriangleConvexSupport, AddConvexRadius
	Jolt/Geometry/AABox.h, Plane.h						what the above use
	Jolt/Math/Vec3.inl, Vec4.inl (SinCos), Mat44.inl, Quat.inl, Trigonometry.h, Math.h	the math, in the same
														operation order (the rest is in gjk_jolt.h)

Checked against Jolt, compiled from its sources, by test/gjk/test_convex_contact_jolt.cu (through
convex_contact_jolt.h, which is what uses these).

The shapes, SupportShape (one struct, the type selects the fields), with Jolt's defaults:
	SHAPE_POINT_CLOUD		points (float4, w unused, the convention of gjk_common.h's Convex) and, optionally, the faces
							(Bullet 4's hull layout: HullFace, the same layout as b4_cuGpuFace in
							bullet4/shared/convex_polyhedron_data.h, and an index array): a ConvexHullShape. Without
							faces there is no supporting face (one contact point). Its convex radius is 0 unless
							prepareHullConvexRadius gives it Jolt's (ConvexHullShapeSettings' default 0.05, reduced for
							thin hulls and sharp edges) and the shrunk points.
	SHAPE_SPHERE			radius; all of it convex radius
	SHAPE_BOX				halfExtent, convexRadius (default 0.05, at most the smallest half extent)
	SHAPE_CAPSULE			halfHeight (of the cylinder part, along local Y), radius; all of the radius is convex radius
	SHAPE_TAPERED_CAPSULE	from halfHeight, topRadius, bottomRadius: top / bottom (sphere centers relative to the
							center of mass), convex radius = the smaller radius
	SHAPE_CYLINDER			halfHeight (along Y), radius, convexRadius (default 0.05, at most halfHeight and radius)
	SHAPE_TAPERED_CYLINDER	from halfHeight, topRadius, bottomRadius: top / bottom (y of the caps relative to the center
							of mass), convexRadius (default 0.05, at most the smaller radius)
	SHAPE_TRIANGLE			vertices[3], convexRadius (default 0)
The make functions build them as Jolt's settings' Create() does (TaperedCapsuleShapeSettings::Create makes a sphere or
a capsule when the shape is one, TaperedCylinderShapeSettings::Create a cylinder when the radii are equal,
CapsuleShapeSettings::Create a sphere when the height is 0).

Frames: as in Jolt everything is relative to the shape's center of mass. centerOfMass is where that point is in the
frame the shape was described in (Jolt's Shape::GetCenterOfMass(): nonzero for the tapered shapes; the points of a
point cloud are taken as they are, their frame being the center of mass frame, as Bullet 4's hulls). A body placed at
(position, rotation) in the shape's own frame has its center of mass frame at position + rotate(rotation,
centerOfMass) (Body::SetPositionAndRotationInternal), the pose the contact functions take.

Deviations from the original:
	1.	Scalar float math with the operation order of Jolt's SSE code (as gjk_jolt.h): Dot is (x + y) + z, Vec3
		negation is 0 - v, Vec3::Abs is max(0 - v, v) (_mm_max_ps: -0 stays -0), Vec3::sMin / sMax are _mm_min_ps /
		_mm_max_ps (a < b ? a : b), Mat44 * Vec3 is ((c0 x + c1 y) + c2 z) + c3, CrossPrecise / DifferenceOfProducts the
		JPH_USE_FMADD versions (fmaf). Vec4::SinCos (Jolt's own polynomial, for Cos(DegreesToRadians(1)) and
		Quat::sRotation) is ported lane for lane.
	2.	Scale is (1, 1, 1): bodies are not scaled in PhysicsSystem::ProcessBodyPair. Jolt's multiplications by the
		scale are exact there and are left out; ScaleHelpers::ScaleConvexRadius's clamp to cDefaultConvexRadius is kept
		(a box or cylinder made with a convex radius above 0.05 m is shrunk by 0.05 m only, as in Jolt).
	3.	Jolt's virtual Support objects in a SupportBuffer become a POD Support with a kind and the values Jolt's
		GetSupportFunction precomputes (the same values, computed in the same order).
	4.	A hull's point faces (ConvexHullShape::Point::mFirstFace / mNumFacesForShrinking, mFaceIdx) are not stored:
		HullVertexFaces recomputes them from the faces as the constructor does (the faces that contain the point, in
		face order, with the 3, else 2, used to shrink the hull moved to the front). GetSupportingFace needs that
		order only to break exact ties between faces, so it builds it only then. A point is taken to be in at most
		cMaxFacesPerHullVertex faces.
	5.	Jolt's ConvexHullShapeSettings builds the hull (ConvexHullBuilder), its planes and center of mass: here the
		hull is given (points, planes, faces). prepareHullConvexRadius ports what the constructor does after that for
		the convex radius, and the shrinking of GetSupportFunction(ExcludeConvexRadius), whose points Jolt computes on
		every call: here once, into corePoints.
	6.	Supporting faces hold at most 32 points (Jolt's SupportingFace): a push beyond is dropped instead of writing
		past the end (Jolt asserts; a hull face returns at most 16 points).
	7.	uint is unsigned int; the triangle's IsInsideOut flip and the scaled hull variants (HullWithConvexScaled) are not
		needed at unit scale.
*/
#ifndef B4_CONVEX_SUPPORT_H
#define B4_CONVEX_SUPPORT_H

#include <string.h>

#include "gjk_jolt.h"

namespace b4_gjk
{
namespace jolt
{
//	-- Jolt/Physics/PhysicsSettings.h -------------------------------------------------------------------------------------

//	A factor that determines the accuracy of the penetration depth calculation. If the change of the squared distance is
//	less than tolerance * current_penetration_depth^2 the algorithm will terminate. (unit: dimensionless)
constexpr float cDefaultPenetrationTolerance = 1.0e-4f;  //	Stop when there's less than 1% change

//	How much padding to add around objects
constexpr float cDefaultConvexRadius = 0.05f;

//	Used by (Tapered)CapsuleShape to determine when supporting face is an edge rather than a point (unit: meter)
constexpr float cCapsuleProjectionSlop = 0.02f;

//	-- Jolt/Math/Math.h ------------------------------------------------------------------------------------------------------

static constexpr float JPH_PI = 3.14159265358979323846f;

//	Convert a value from degrees to radians
B4_GJK_HD constexpr float DegreesToRadians(float inV) { return inV * (JPH_PI / 180.0f); }

//	Get the sign of a value
B4_GJK_HD float Sign(float inV) { return inV < 0 ? -1.0f : 1.0f; }

B4_GJK_HD unsigned int FloatAsUInt(float inV)
{
	unsigned int u;
	memcpy(&u, &inV, sizeof(u));
	return u;
}
B4_GJK_HD float UIntAsFloat(unsigned int inV)
{
	float f;
	memcpy(&f, &inV, sizeof(f));
	return f;
}

//	-- Jolt/Math/Vec3.inl ---------------------------------------------------------------------------------------------------

//	Vec3::Length
B4_GJK_HD float Length(Vec3 inV) { return sqrtf(lengthSq(inV)); }

//	Vec3::Cross (_mm_shuffle_ps / _mm_mul_ps / _mm_sub_ps: each component a * b - c * d)
B4_GJK_HD Vec3 Cross(Vec3 inA, Vec3 inB) { return cross(inA, inB); }

//	Vec3::Abs: _mm_max_ps(_mm_sub_ps(0, v), v), which returns its second operand when they are equal (-0 stays -0)
B4_GJK_HD float AbsMax(float inV)
{
	float neg = 0.0f - inV;
	return neg > inV ? neg : inV;
}
B4_GJK_HD Vec3 Abs(Vec3 inV) { return makeVec3(AbsMax(inV.x), AbsMax(inV.y), AbsMax(inV.z)); }

//	Vec3::sMin / sMax: _mm_min_ps / _mm_max_ps
B4_GJK_HD float MinPs(float inA, float inB) { return inA < inB ? inA : inB; }
B4_GJK_HD float MaxPs(float inA, float inB) { return inA > inB ? inA : inB; }
B4_GJK_HD Vec3 sMin(Vec3 inA, Vec3 inB) { return makeVec3(MinPs(inA.x, inB.x), MinPs(inA.y, inB.y), MinPs(inA.z, inB.z)); }
B4_GJK_HD Vec3 sMax(Vec3 inA, Vec3 inB) { return makeVec3(MaxPs(inA.x, inB.x), MaxPs(inA.y, inB.y), MaxPs(inA.z, inB.z)); }

//	Vec3::ReduceMin: sMin(v, v.Swizzle<Y, UNUSED, Z>()) then sMin with its Z
B4_GJK_HD float ReduceMin(Vec3 inV) { return MinPs(MinPs(inV.x, inV.y), inV.z); }

//	Vec3::GetHighestComponentIndex
B4_GJK_HD int GetHighestComponentIndex(Vec3 inV)
{
	return inV.x > inV.y ? (inV.z > inV.x ? 2 : 0) : (inV.z > inV.y ? 2 : 1);
}

B4_GJK_HD float GetComponent(Vec3 inV, int inIndex) { return inIndex == 0 ? inV.x : (inIndex == 1 ? inV.y : inV.z); }

//	Vec3::NormalizedOr (the SSE4.1 version: the squared length is (x^2 + y^2) + z^2, denormals count as zero)
B4_GJK_HD Vec3 NormalizedOr(Vec3 inV, Vec3 inZeroValue)
{
	float len_sq = lengthSq(inV);
	if (len_sq <= FLT_MIN) return inZeroValue;
	float len = sqrtf(len_sq);
	return makeVec3(inV.x / len, inV.y / len, inV.z / len);
}

//	Vec3::GetNormalizedPerpendicular (the SSE version): [z, 0, -x] when x^2 > y^2, else [0, z, -y], divided by
//	sqrt(max(x^2, y^2) + z^2)
B4_GJK_HD Vec3 GetNormalizedPerpendicular(Vec3 inV)
{
	float xx = inV.x * inV.x, yy = inV.y * inV.y, zz = inV.z * inV.z;
	Vec3 perp_x = makeVec3(inV.z, 0.0f, 0.0f - inV.x);
	Vec3 perp_y = makeVec3(0.0f, inV.z, 0.0f - inV.y);
	Vec3 result = xx > yy ? perp_x : perp_y;
	float len = sqrtf(MaxPs(xx, yy) + zz);
	return makeVec3(result.x / len, result.y / len, result.z / len);
}

//	-- Jolt/Math/Vec4.inl: Vec4::SinCos, one lane; Jolt/Math/Trigonometry.h ---------------------------------------------------

//	Implementation based on sinf.c from the cephes library, combines sinf and cosf in a single function
B4_GJK_HD void SinCos(float inX, float& outSin, float& outCos)
{
	//	Make argument positive and remember sign for sin only since cos is symmetric around x (highest bit of a float is
	//	the sign bit)
	unsigned int sin_sign = FloatAsUInt(inX) & 0x80000000U;
	float x = UIntAsFloat(FloatAsUInt(inX) ^ sin_sign);

	//	x / (PI / 2) rounded to nearest int gives us the quadrant closest to x (_mm_cvttps_epi32: truncation)
	unsigned int quadrant = (unsigned int)(int)(0.6366197723675814f * x + 0.5f);

	//	Make x relative to the closest quadrant (two step Cody-Waite argument reduction)
	float float_quadrant = (float)(int)quadrant;
	x = ((x - float_quadrant * 1.5703125f) - float_quadrant * 0.0004837512969970703125f) - float_quadrant * 7.549789948768648e-8f;

	//	Calculate x2 = x^2
	float x2 = x * x;

	//	Taylor expansion:
	//	Cos(x) = 1 - x^2/2! + x^4/4! - x^6/6! + x^8/8! + ... = (((x2/8!- 1/6!) * x2 + 1/4!) * x2 - 1/2!) * x2 + 1
	float taylor_cos = ((2.443315711809948e-5f * x2 - 1.388731625493765e-3f) * x2 + 4.166664568298827e-2f) * x2 * x2 - 0.5f * x2 + 1.0f;
	//	Sin(x) = x - x^3/3! + x^5/5! - x^7/7! + ... = ((-x2/7! + 1/5!) * x2 - 1/3!) * x2 * x + x
	float taylor_sin = ((-1.9515295891e-4f * x2 + 8.3321608736e-3f) * x2 - 1.6666654611e-1f) * x2 * x + x;

	//	The lowest 2 bits of quadrant indicate the quadrant that we are in (see Jolt)
	unsigned int bit1 = quadrant << 31;
	unsigned int bit2 = (quadrant << 30) & 0x80000000U;

	//	Select which one of the results is sin and which one is cos
	float s = bit1 != 0 ? taylor_cos : taylor_sin;
	float c = bit1 != 0 ? taylor_sin : taylor_cos;

	//	Update the signs
	sin_sign = sin_sign ^ bit2;
	unsigned int cos_sign = bit1 ^ bit2;

	//	Correct the signs
	outSin = UIntAsFloat(FloatAsUInt(s) ^ sin_sign);
	outCos = UIntAsFloat(FloatAsUInt(c) ^ cos_sign);
}

B4_GJK_HD float Cos(float inX)
{
	float s, c;
	SinCos(inX, s, c);
	return c;
}

//	-- Jolt/Math/Mat44.inl, Quat.inl: the rest of what the shapes and EPA use (Mat44 is gjk_jolt.h's) ------------------------

//	Mat44(inC1, inC2, inC3, (inC4, 1)): a rotation (+ scale) and translation
B4_GJK_HD Mat44 Mat44FromColumns(Vec3 inC1, Vec3 inC2, Vec3 inC3, Vec3 inC4)
{
	Mat44 m;
	m.mCol[0] = inC1;
	m.mCol[1] = inC2;
	m.mCol[2] = inC3;
	m.mCol[3] = inC4;
	return m;
}

//	Mat44::PreScaled: inScale.GetX() * mCol[0], ...
B4_GJK_HD Mat44 PreScaled(const Mat44& inM, Vec3 inScale)
{
	return Mat44FromColumns(inScale.x * inM.mCol[0], inScale.y * inM.mCol[1], inScale.z * inM.mCol[2], inM.mCol[3]);
}

//	Mat44::PreTranslated: the translation plus Multiply3x3(inTranslation)
B4_GJK_HD Mat44 PreTranslated(const Mat44& inM, Vec3 inTranslation)
{
	return Mat44FromColumns(inM.mCol[0], inM.mCol[1], inM.mCol[2], inM.GetTranslation() + inM.Multiply3x3(inTranslation));
}

//	Mat44::sRotation(inAxis, inAngle) = sRotation(Quat::sRotation(inAxis, inAngle)): [inAxis * sin(0.5f * inAngle),
//	cos(0.5f * inAngle)] with Vec4::SinCos
B4_GJK_HD Mat44 sRotationAxisAngle(Vec3 inAxis, float inAngle)
{
	float s, c;
	SinCos(0.5f * inAngle, s, c);
	return Mat44::sRotation(makeQuat(inAxis.x * s, inAxis.y * s, inAxis.z * s, c));
}

//	-- Jolt/Geometry/AABox.h ---------------------------------------------------------------------------------------------------

//	Axis aligned box
struct AABox
{
	Vec3 mMin;
	Vec3 mMax;

	static B4_GJK_HD AABox sMake(Vec3 inMin, Vec3 inMax)
	{
		AABox b;
		b.mMin = inMin;
		b.mMax = inMax;
		return b;
	}

	//	AABox(): an invalid box (FLT_MAX, -FLT_MAX)
	static B4_GJK_HD AABox sEmpty()
	{
		return sMake(makeVec3(FLT_MAX, FLT_MAX, FLT_MAX), makeVec3(-FLT_MAX, -FLT_MAX, -FLT_MAX));
	}

	//	Encapsulate point in bounding box
	B4_GJK_HD void Encapsulate(Vec3 inPos)
	{
		mMin = sMin(mMin, inPos);
		mMax = sMax(mMax, inPos);
	}

	//	Widen the box on both sides by inVector
	B4_GJK_HD void ExpandBy(Vec3 inVector)
	{
		mMin -= inVector;
		mMax += inVector;
	}

	//	Get center of bounding box
	B4_GJK_HD Vec3 GetCenter() const { return 0.5f * (mMin + mMax); }

	//	Get extent of bounding box (half of the size)
	B4_GJK_HD Vec3 GetExtent() const { return 0.5f * (mMax - mMin); }

	//	Calculate the support vector for this convex shape: Vec3::sSelect(mMax, mMin, Vec3::sLess(inDirection, 0))
	B4_GJK_HD Vec3 GetSupport(Vec3 inDirection) const
	{
		return makeVec3(inDirection.x < 0.0f ? mMin.x : mMax.x, inDirection.y < 0.0f ? mMin.y : mMax.y,
						inDirection.z < 0.0f ? mMin.z : mMax.z);
	}
};

//	-- a fixed capacity Vec3 array (Jolt/Core/StaticArray.h: StaticArray<Vec3, N>) ----------------------------------------------

template <int N>
struct StaticVec3Array
{
	Vec3 mData[N];
	int mSize;

	B4_GJK_HD int size() const { return mSize; }
	B4_GJK_HD static constexpr int capacity() { return N; }
	B4_GJK_HD bool empty() const { return mSize == 0; }
	B4_GJK_HD void clear() { mSize = 0; }
	//	(Jolt asserts on a full array: the point is dropped)
	B4_GJK_HD void push_back(Vec3 inV)
	{
		if (mSize < N) mData[mSize++] = inV;
	}
	B4_GJK_HD Vec3& operator[](int inIdx) { return mData[inIdx]; }
	B4_GJK_HD const Vec3& operator[](int inIdx) const { return mData[inIdx]; }
};

//	Shape::SupportingFace: the vertices of a face, world space (relative to the base offset in the narrow phase)
typedef StaticVec3Array<32> SupportingFace;

//	Supporting face of the box: AABox::GetSupportingFace, the face that faces inDirection the most (its normal opposite
//	to inDirection)
B4_GJK_HD void AABoxGetSupportingFace(const AABox& inBox, Vec3 inDirection, SupportingFace& outVertices)
{
	Vec3 mn = inBox.mMin, mx = inBox.mMax;
	outVertices.mSize = 4;

	int axis = GetHighestComponentIndex(Abs(inDirection));
	if (GetComponent(inDirection, axis) < 0.0f)
	{
		switch (axis)
		{
			case 0:
				outVertices[0] = makeVec3(mx.x, mn.y, mn.z);
				outVertices[1] = makeVec3(mx.x, mx.y, mn.z);
				outVertices[2] = makeVec3(mx.x, mx.y, mx.z);
				outVertices[3] = makeVec3(mx.x, mn.y, mx.z);
				break;

			case 1:
				outVertices[0] = makeVec3(mn.x, mx.y, mn.z);
				outVertices[1] = makeVec3(mn.x, mx.y, mx.z);
				outVertices[2] = makeVec3(mx.x, mx.y, mx.z);
				outVertices[3] = makeVec3(mx.x, mx.y, mn.z);
				break;

			case 2:
				outVertices[0] = makeVec3(mn.x, mn.y, mx.z);
				outVertices[1] = makeVec3(mx.x, mn.y, mx.z);
				outVertices[2] = makeVec3(mx.x, mx.y, mx.z);
				outVertices[3] = makeVec3(mn.x, mx.y, mx.z);
				break;
		}
	}
	else
	{
		switch (axis)
		{
			case 0:
				outVertices[0] = makeVec3(mn.x, mn.y, mn.z);
				outVertices[1] = makeVec3(mn.x, mn.y, mx.z);
				outVertices[2] = makeVec3(mn.x, mx.y, mx.z);
				outVertices[3] = makeVec3(mn.x, mx.y, mn.z);
				break;

			case 1:
				outVertices[0] = makeVec3(mn.x, mn.y, mn.z);
				outVertices[1] = makeVec3(mx.x, mn.y, mn.z);
				outVertices[2] = makeVec3(mx.x, mn.y, mx.z);
				outVertices[3] = makeVec3(mn.x, mn.y, mx.z);
				break;

			case 2:
				outVertices[0] = makeVec3(mn.x, mn.y, mn.z);
				outVertices[1] = makeVec3(mn.x, mx.y, mn.z);
				outVertices[2] = makeVec3(mx.x, mx.y, mn.z);
				outVertices[3] = makeVec3(mx.x, mn.y, mn.z);
				break;
		}
	}
}

//	-- Jolt/Geometry/Plane.h ---------------------------------------------------------------------------------------------------

//	Plane: x . normal + constant = 0
struct Plane
{
	Vec3 mNormal;
	float mConstant;

	static B4_GJK_HD Plane sMake(Vec3 inNormal, float inConstant)
	{
		Plane p;
		p.mNormal = inNormal;
		p.mConstant = inConstant;
		return p;
	}

	//	Create from point and normal
	static B4_GJK_HD Plane sFromPointAndNormal(Vec3 inPoint, Vec3 inNormal) { return sMake(inNormal, -dot(inNormal, inPoint)); }

	B4_GJK_HD Vec3 GetNormal() const { return mNormal; }
	B4_GJK_HD float GetConstant() const { return mConstant; }

	//	Offset the plane (positive value means move it in the direction of the plane normal): mNormalAndConstant -
	//	Vec4(Vec3::sZero(), inDistance)
	B4_GJK_HD Plane Offset(float inDistance) const
	{
		return sMake(makeVec3(mNormal.x - 0.0f, mNormal.y - 0.0f, mNormal.z - 0.0f), mConstant - inDistance);
	}

	//	Distance point to plane
	B4_GJK_HD float SignedDistance(Vec3 inPoint) const { return dot(inPoint, mNormal) + mConstant; }

	//	Returns intersection point between 3 planes
	static B4_GJK_HD bool sIntersectPlanes(const Plane& inP1, const Plane& inP2, const Plane& inP3, Vec3& outPoint)
	{
		//	We solve the equation:
		//	|ax, ay, az, aw|   | x |   | 0 |
		//	|bx, by, bz, bw| * | y | = | 0 |
		//	|cx, cy, cz, cw|   | z |   | 0 |
		//	| 0,	 0,	 0,	 1|   | 1 |   | 1 |
		//	Where normal of plane 1 = (ax, ay, az), plane constant of 1 = aw, normal of plane 2 = (bx, by, bz) etc.
		//	This involves inverting the matrix and multiplying it with [0, 0, 0, 1]

		//	Fetch the normals and plane constants for the three planes
		float ax = inP1.mNormal.x, ay = inP1.mNormal.y, az = inP1.mNormal.z, aw = inP1.mConstant;
		float bx = inP2.mNormal.x, by = inP2.mNormal.y, bz = inP2.mNormal.z, bw = inP2.mConstant;
		float cx = inP3.mNormal.x, cy = inP3.mNormal.y, cz = inP3.mNormal.z, cw = inP3.mConstant;

		//	Result is a vector that we have to divide by:
		float denominator = dot(inP1.mNormal, cross(inP2.mNormal, inP3.mNormal));
		if (denominator == 0.0f) return false;

		//	The numerator is:
		//	[aw*(bz*cy-by*cz)+ay*(bw*cz-bz*cw)+az*(by*cw-bw*cy)]
		//	[aw*(bx*cz-bz*cx)+ax*(bz*cw-bw*cz)+az*(bw*cx-bx*cw)]
		//	[aw*(by*cx-bx*cy)+ax*(bw*cy-by*cw)+ay*(bx*cw-bw*cx)]
		//	(Jolt's Vec4 swizzles, lane by lane: (a.SplatW() * (...) + a.Swizzle<...>() * (...)) + a.Swizzle<...>() * (...))
		float nx = (aw * (bz * cy - by * cz) + ay * (bw * cz - bz * cw)) + az * (by * cw - bw * cy);
		float ny = (aw * (bx * cz - bz * cx) + ax * (bz * cw - bw * cz)) + az * (bw * cx - bx * cw);
		float nz = (aw * (by * cx - bx * cy) + ax * (bw * cy - by * cw)) + ay * (bx * cw - bw * cx);
		outPoint = makeVec3(nx / denominator, ny / denominator, nz / denominator);
		return true;
	}
};

}  // namespace jolt

//	-- the shapes --------------------------------------------------------------------------------------------------------------

//	A face of a hull in Bullet 4's layout (b4_cuGpuFace, bullet4/shared/convex_polyhedron_data.h): the outward unit
//	normal and plane constant (dot(normal, p) + m_plane.w = 0 on the face, Jolt's Plane), and its vertices'
//	indices[m_indexOffset .. m_indexOffset + m_numIndices) counter clockwise seen from outside.
struct HullFace
{
	float4 m_plane;
	int m_indexOffset;
	int m_numIndices;
	int m_edgeFlags;
	int m_unusedPadding2;
};

enum SupportShapeType
{
	SHAPE_POINT_CLOUD = 0,		 //	ConvexHullShape
	SHAPE_SPHERE = 1,			 //	SphereShape
	SHAPE_BOX = 2,				 //	BoxShape
	SHAPE_CAPSULE = 3,			 //	CapsuleShape
	SHAPE_TAPERED_CAPSULE = 4,	 //	TaperedCapsuleShape
	SHAPE_CYLINDER = 5,			 //	CylinderShape
	SHAPE_TAPERED_CYLINDER = 6,	 //	TaperedCylinderShape
	SHAPE_TRIANGLE = 7,			 //	TriangleShape
	NUM_SHAPE_TYPES = 8,
};

//	A convex shape given by its support function (see the top). All lengths in the center of mass frame.
struct SupportShape
{
	int type;			   //	SupportShapeType
	float convexRadius;	   //	the shape's convex radius (Jolt's mConvexRadius, after Jolt's clamping)
	Vec3 centerOfMass;	   //	the center of mass in the frame the shape was described in (Shape::GetCenterOfMass)
	Vec3 halfExtent;	   //	box
	float radius;		   //	sphere, capsule, cylinder
	float halfHeight;	   //	capsule (of the cylinder part), cylinder
	float topRadius;	   //	tapered capsule, tapered cylinder
	float bottomRadius;	   //	tapered capsule, tapered cylinder
	float top;			   //	tapered capsule: top sphere center (mTopCenter); tapered cylinder: top cap (mTop)
	float bottom;		   //	tapered capsule: bottom sphere center (mBottomCenter); tapered cylinder: bottom cap
	Vec3 vertices[3];	   //	triangle
	const float4* points;  //	point cloud: the points (w unused)
	int count;
	const float4* corePoints;  //	point cloud: the points shrunk by convexRadius (prepareHullConvexRadius), count of them
	const HullFace* faces;	   //	point cloud: the faces (optional)
	int numFaces;
	const int* indices;	 //	point cloud: the faces' vertex indices
};

B4_GJK_HD SupportShape emptySupportShape(int inType)
{
	SupportShape s;
	s.type = inType;
	s.convexRadius = 0.0f;
	s.centerOfMass = zero3();
	s.halfExtent = zero3();
	s.radius = s.halfHeight = s.topRadius = s.bottomRadius = s.top = s.bottom = 0.0f;
	s.vertices[0] = s.vertices[1] = s.vertices[2] = zero3();
	s.points = 0;
	s.count = 0;
	s.corePoints = 0;
	s.faces = 0;
	s.numFaces = 0;
	s.indices = 0;
	return s;
}

//	SphereShape
B4_GJK_HD SupportShape makeSphere(float inRadius)
{
	SupportShape s = emptySupportShape(SHAPE_SPHERE);
	s.radius = inRadius;
	s.convexRadius = inRadius;
	return s;
}

//	BoxShape: mConvexRadius = min(inConvexRadius, inHalfExtent.ReduceMin())
B4_GJK_HD SupportShape makeBox(Vec3 inHalfExtent, float inConvexRadius = jolt::cDefaultConvexRadius)
{
	SupportShape s = emptySupportShape(SHAPE_BOX);
	s.halfExtent = inHalfExtent;
	s.convexRadius = jolt::Min(inConvexRadius, jolt::ReduceMin(inHalfExtent));
	return s;
}

//	CapsuleShapeSettings::Create: a sphere when the cylinder has no height
B4_GJK_HD SupportShape makeCapsule(float inHalfHeightOfCylinder, float inRadius)
{
	if (inHalfHeightOfCylinder == 0.0f) return makeSphere(inRadius);
	SupportShape s = emptySupportShape(SHAPE_CAPSULE);
	s.halfHeight = inHalfHeightOfCylinder;
	s.radius = inRadius;
	s.convexRadius = inRadius;
	return s;
}

//	TaperedCapsuleShapeSettings::Create and the TaperedCapsuleShape constructor: a sphere (centered on the bigger end:
//	the center of mass there) when one sphere holds the other, a capsule when the radii are equal
B4_GJK_HD SupportShape makeTaperedCapsule(float inHalfHeightOfTaperedCylinder, float inTopRadius, float inBottomRadius)
{
	//	TaperedCapsuleShapeSettings::IsSphere
	if (fabsf(inTopRadius - inBottomRadius) >= 2.0f * inHalfHeightOfTaperedCylinder)
	{
		//	Determine sphere center and radius
		float radius, center;
		if (inTopRadius > inBottomRadius)
		{
			radius = inTopRadius;
			center = inHalfHeightOfTaperedCylinder;
		}
		else
		{
			radius = inBottomRadius;
			center = -inHalfHeightOfTaperedCylinder;
		}
		SupportShape s = makeSphere(radius);
		if (fabsf(center) > 1.0e-6f) s.centerOfMass = makeVec3(0.0f, center, 0.0f);  //	(a RotatedTranslatedShape in Jolt)
		return s;
	}
	if (inTopRadius == inBottomRadius) return makeCapsule(inHalfHeightOfTaperedCylinder, inTopRadius);

	SupportShape s = emptySupportShape(SHAPE_TAPERED_CAPSULE);
	s.topRadius = inTopRadius;
	s.bottomRadius = inBottomRadius;

	//	Approximation: The center of mass is exactly half way between the top and bottom cap of the tapered capsule
	s.top = inHalfHeightOfTaperedCylinder + 0.5f * (inBottomRadius - inTopRadius);
	s.bottom = -inHalfHeightOfTaperedCylinder + 0.5f * (inBottomRadius - inTopRadius);

	//	Calculate center of mass
	s.centerOfMass = makeVec3(0.0f, inHalfHeightOfTaperedCylinder - s.top, 0.0f);

	//	Calculate convex radius
	s.convexRadius = jolt::Min(inTopRadius, inBottomRadius);
	return s;
}

//	CylinderShape: mConvexRadius = min(inConvexRadius, min(inHalfHeight, inRadius))
B4_GJK_HD SupportShape makeCylinder(float inHalfHeight, float inRadius, float inConvexRadius = jolt::cDefaultConvexRadius)
{
	SupportShape s = emptySupportShape(SHAPE_CYLINDER);
	s.halfHeight = inHalfHeight;
	s.radius = inRadius;
	s.convexRadius = jolt::Min(inConvexRadius, jolt::Min(inHalfHeight, inRadius));
	return s;
}

//	TaperedCylinderShapeSettings::Create (a cylinder when the radii are equal) and the TaperedCylinderShape constructor
B4_GJK_HD SupportShape makeTaperedCylinder(float inHalfHeight, float inTopRadius, float inBottomRadius,
										   float inConvexRadius = jolt::cDefaultConvexRadius)
{
	if (inTopRadius == inBottomRadius) return makeCylinder(inHalfHeight, inTopRadius, inConvexRadius);

	SupportShape s = emptySupportShape(SHAPE_TAPERED_CYLINDER);
	s.topRadius = inTopRadius;
	s.bottomRadius = inBottomRadius;
	s.convexRadius = jolt::Min(inConvexRadius, jolt::Min(inTopRadius, inBottomRadius));

	//	Calculate the center of mass (using wxMaxima, see Jolt)
	float h = 2.0f * inHalfHeight;
	float tr = inTopRadius;
	float tr2 = jolt::Square(tr);
	float br = inBottomRadius;
	float br2 = jolt::Square(br);
	float com = h * (3 * tr2 + 2 * br * tr + br2) / (4.0f * (tr2 + br * tr + br2));
	s.top = h - com;
	s.bottom = -com;

	//	TaperedCylinderShape::GetCenterOfMass
	s.centerOfMass = makeVec3(0.0f, -0.5f * (s.top + s.bottom), 0.0f);
	return s;
}

//	TriangleShape (its center of mass is its frame's origin)
B4_GJK_HD SupportShape makeTriangle(Vec3 inV1, Vec3 inV2, Vec3 inV3, float inConvexRadius = 0.0f)
{
	SupportShape s = emptySupportShape(SHAPE_TRIANGLE);
	s.vertices[0] = inV1;
	s.vertices[1] = inV2;
	s.vertices[2] = inV3;
	s.convexRadius = inConvexRadius;
	return s;
}

//	A ConvexHullShape over points (at least one) relative to its center of mass, with no convex radius; the faces
//	(optional) give the supporting faces. prepareHullConvexRadius gives it Jolt's convex radius.
B4_GJK_HD SupportShape makePointCloud(const float4* inPoints, int inCount, const HullFace* inFaces = 0, int inNumFaces = 0,
									  const int* inIndices = 0)
{
	SupportShape s = emptySupportShape(SHAPE_POINT_CLOUD);
	s.points = inPoints;
	s.count = inCount;
	s.faces = inFaces;
	s.numFaces = inFaces != 0 ? inNumFaces : 0;
	s.indices = inIndices;
	return s;
}

namespace jolt
{
//	-- Jolt/Physics/Collision/Shape/ConvexHullShape.cpp: what the constructor keeps per point ------------------------------------

//	The most faces a hull point can be in here (deviation 4)
constexpr int cMaxFacesPerHullVertex = 64;

B4_GJK_HD Vec3 HullPoint(const float4* inPoints, int inIdx) { return makeVec3(inPoints[inIdx].x, inPoints[inIdx].y, inPoints[inIdx].z); }
B4_GJK_HD Vec3 HullPlaneNormal(const SupportShape& inHull, int inFace)
{
	const float4& p = inHull.faces[inFace].m_plane;
	return makeVec3(p.x, p.y, p.z);
}
B4_GJK_HD Plane HullPlane(const SupportShape& inHull, int inFace) { return Plane::sMake(HullPlaneNormal(inHull, inFace), inHull.faces[inFace].m_plane.w); }

B4_GJK_HD bool HullFaceHasVertex(const SupportShape& inHull, int inFace, int inVertex)
{
	const HullFace& face = inHull.faces[inFace];
	for (int v = 0; v < face.m_numIndices; ++v)
		if (inHull.indices[face.m_indexOffset + v] == inVertex) return true;
	return false;
}

//	The faces that use point inVertex in Jolt's order (ConvexHullShape's constructor): in face order, then the 3 normals
//	that form the largest tetrahedron (else the 2 most apart, else none) moved to the front. Returns their number (at most
//	cMaxFacesPerHullVertex) and in outNumFacesForShrinking how many of the first are used to shrink the hull.
B4_GJK_HD int HullVertexFaces(const SupportShape& inHull, int inVertex, unsigned short* outFaces, int& outNumFacesForShrinking)
{
	//	For each point, find faces that use the point
	int num_faces = 0;
	for (int f = 0; f < inHull.numFaces && num_faces < cMaxFacesPerHullVertex; ++f)
		if (HullFaceHasVertex(inHull, f, inVertex)) outFaces[num_faces++] = (unsigned short)f;

	//	Find the 3 normals that form the largest tetrahedron
	//	The largest tetrahedron we can get is ((1, 0, 0) x (0, 1, 0)) . (0, 0, 1) = 1, if the volume is only 5% of that,
	//	the three vectors are too coplanar and we fall back to using only 2 plane normals
	float biggest_volume = 0.05f;
	unsigned short best3[3] = {0xffff, 0xffff, 0xffff};

	//	When using 2 normals, we get the two with the biggest angle between them with a minimal difference of 1 degree
	//	otherwise we fall back to just using 1 plane normal
	float smallest_dot = Cos(DegreesToRadians(1.0f));
	unsigned short best2[2] = {0xffff, 0xffff};

	for (int face1 = 0; face1 < num_faces; ++face1)
	{
		Vec3 normal1 = HullPlaneNormal(inHull, outFaces[face1]);
		for (int face2 = face1 + 1; face2 < num_faces; ++face2)
		{
			Vec3 normal2 = HullPlaneNormal(inHull, outFaces[face2]);
			Vec3 cross_n = Cross(normal1, normal2);

			//	Determine the 2 face normals that are most apart
			float d = dot(normal1, normal2);
			if (d < smallest_dot)
			{
				smallest_dot = d;
				best2[0] = outFaces[face1];
				best2[1] = outFaces[face2];
			}

			//	Determine the 3 face normals that form the largest tetrahedron
			for (int face3 = face2 + 1; face3 < num_faces; ++face3)
			{
				Vec3 normal3 = HullPlaneNormal(inHull, outFaces[face3]);
				float volume = fabsf(dot(cross_n, normal3));
				if (volume > biggest_volume)
				{
					biggest_volume = volume;
					best3[0] = outFaces[face1];
					best3[1] = outFaces[face2];
					best3[2] = outFaces[face3];
				}
			}
		}
	}

	//	Move the best faces to the front of the list so we can use them for shrinking the hull by convex radius
	const unsigned short* front = 0;
	int num_front = 0;
	if (best3[0] != 0xffff)
	{
		front = best3;
		num_front = 3;
	}
	else if (best2[0] != 0xffff)
	{
		front = best2;
		num_front = 2;
	}
	if (num_front > 0)
	{
		//	Remove these faces from the list of faces (keeping the order of the rest) and reinsert them at the front
		int n = num_front;
		for (int i = num_faces - 1, w = num_faces - 1; i >= 0; --i)
		{
			unsigned short f = outFaces[i];
			bool is_front = false;
			for (int k = 0; k < num_front; ++k) is_front |= f == front[k];
			if (!is_front) outFaces[w--] = f;
		}
		for (int k = 0; k < n; ++k) outFaces[k] = front[k];
	}
	outNumFacesForShrinking = num_front > 0 ? num_front : 1;
	return num_faces;
}

}  // namespace jolt

//	The part of ConvexHullShape's constructor after the hull is built: the convex radius, from inMaxConvexRadius
//	(ConvexHullShapeSettings::mMaxConvexRadius) reduced to half the hull's thinnest extent and so that shrinking does not
//	move a sharp corner by more than inMaxErrorConvexRadius (mMaxErrorConvexRadius); and the points shrunk by it, as
//	GetSupportFunction(ExcludeConvexRadius) computes them, into outCorePoints (inHull.count of them). Sets
//	inHull.convexRadius and inHull.corePoints and returns the radius. Needs the faces.
B4_GJK_HD float prepareHullConvexRadius(SupportShape& ioHull, float4* outCorePoints,
										float inMaxConvexRadius = jolt::cDefaultConvexRadius, float inMaxErrorConvexRadius = 0.05f)
{
	using namespace jolt;

	float convex_radius = inMaxConvexRadius;
	if (ioHull.faces == 0 || ioHull.numFaces == 0 || convex_radius < 0.0f) convex_radius = 0.0f;

	//	If the convex radius is already zero, there's no point in further reducing it
	if (convex_radius > 0.0f)
	{
		//	Find out how thin the hull is by walking over all planes and checking the thickness of the hull in that direction
		float min_size = FLT_MAX;
		for (int f = 0; f < ioHull.numFaces; ++f)
		{
			Plane plane = HullPlane(ioHull, f);

			//	Take the point that is furthest away from the plane as thickness of this hull
			float max_dist = 0.0f;
			for (int i = 0; i < ioHull.count; ++i)
			{
				float dist = -plane.SignedDistance(HullPoint(ioHull.points, i));  //	Point is always behind plane, so we need to negate
				if (dist > max_dist) max_dist = dist;
			}
			min_size = Min(min_size, max_dist);
		}

		//	We need to fit in 2x the convex radius in min_size, so reduce the convex radius if it's bigger than that
		convex_radius = Min(convex_radius, 0.5f * min_size);
	}

	//	Now walk over all points and see if we have to further reduce the convex radius because of sharp edges
	unsigned short faces[cMaxFacesPerHullVertex];
	if (convex_radius > 0.0f)
		for (int i = 0; i < ioHull.count; ++i)
		{
			int num_shrink;
			int num_faces = HullVertexFaces(ioHull, i, faces, num_shrink);
			if (num_faces > 0 && num_shrink != 1)  //	If we have a single face, shifting back is easy and we don't need to reduce the convex radius
			{
				//	Get first two planes
				Plane p1 = HullPlane(ioHull, faces[0]);
				Plane p2 = HullPlane(ioHull, faces[1]);
				Plane p3;
				Vec3 offset_mask;

				if (num_shrink == 3)
				{
					//	Get third plane
					p3 = HullPlane(ioHull, faces[2]);

					//	All 3 planes will be offset by the convex radius
					offset_mask = makeVec3(1.0f, 1.0f, 1.0f);
				}
				else
				{
					//	Third plane has normal perpendicular to the other two planes and goes through the vertex position
					p3 = Plane::sFromPointAndNormal(HullPoint(ioHull.points, i), Cross(p1.GetNormal(), p2.GetNormal()));

					//	Only the first and 2nd plane will be offset, the 3rd plane is only there to guide the intersection point
					offset_mask = makeVec3(1.0f, 1.0f, 0.0f);
				}

				//	The error that is introduced by a convex radius r is: error = r * |offset| - r, offset = -n^-1 (1, 1, 1)
				//	(see Jolt). n = Mat44(Vec4(n1, 0), Vec4(n2, 0), Vec4(n3, 0), Vec4(0, 0, 0, 1)).Transposed(): its rows
				//	are the normals, JPH_EL(r, c) = normal r, component c.
				Vec3 r0 = p1.GetNormal(), r1 = p2.GetNormal(), r2 = p3.GetNormal();
				//	n.GetDeterminant3x3() = GetAxisX().Dot(GetAxisY().CrossPrecise(GetAxisZ())), the axes being n's columns
				Vec3 col0 = makeVec3(r0.x, r1.x, r2.x), col1 = makeVec3(r0.y, r1.y, r2.y), col2 = makeVec3(r0.z, r1.z, r2.z);
				float det_n = dot(col0, CrossPrecise(col1, col2));
				if (det_n == 0.0f)
				{
					//	If the determinant is zero, the matrix is not invertible so no solution exists to move the point backwards
					//	and we have to choose a convex radius of zero
					convex_radius = 0.0f;
					break;
				}
				//	n.Adjointed3x3(), its columns (JPH_EL(r, c) of n = component c of row r)
#define B4_JOLT_EL(r, c) (r == 0 ? GetComponent(r0, c) : (r == 1 ? GetComponent(r1, c) : GetComponent(r2, c)))
				Vec3 adj0 = makeVec3(B4_JOLT_EL(1, 1) * B4_JOLT_EL(2, 2) - B4_JOLT_EL(1, 2) * B4_JOLT_EL(2, 1),
									 B4_JOLT_EL(1, 2) * B4_JOLT_EL(2, 0) - B4_JOLT_EL(1, 0) * B4_JOLT_EL(2, 2),
									 B4_JOLT_EL(1, 0) * B4_JOLT_EL(2, 1) - B4_JOLT_EL(1, 1) * B4_JOLT_EL(2, 0));
				Vec3 adj1 = makeVec3(B4_JOLT_EL(0, 2) * B4_JOLT_EL(2, 1) - B4_JOLT_EL(0, 1) * B4_JOLT_EL(2, 2),
									 B4_JOLT_EL(0, 0) * B4_JOLT_EL(2, 2) - B4_JOLT_EL(0, 2) * B4_JOLT_EL(2, 0),
									 B4_JOLT_EL(0, 1) * B4_JOLT_EL(2, 0) - B4_JOLT_EL(0, 0) * B4_JOLT_EL(2, 1));
				Vec3 adj2 = makeVec3(B4_JOLT_EL(0, 1) * B4_JOLT_EL(1, 2) - B4_JOLT_EL(0, 2) * B4_JOLT_EL(1, 1),
									 B4_JOLT_EL(0, 2) * B4_JOLT_EL(1, 0) - B4_JOLT_EL(0, 0) * B4_JOLT_EL(1, 2),
									 B4_JOLT_EL(0, 0) * B4_JOLT_EL(1, 1) - B4_JOLT_EL(0, 1) * B4_JOLT_EL(1, 0));
#undef B4_JOLT_EL
				//	((adj_n * offset_mask) / det_n).Length(): Mat44 * Vec3 adds the (zero) translation
				Vec3 adj_mask = ((offset_mask.x * adj0 + offset_mask.y * adj1) + offset_mask.z * adj2) + zero3();
				float offset = Length(adj_mask / det_n);
				float max_convex_radius = inMaxErrorConvexRadius / (offset - 1.0f);
				convex_radius = Min(convex_radius, max_convex_radius);
			}
		}

	//	ConvexHullShape::GetSupportFunction(ExcludeConvexRadius), unscaled: shrink the points by the convex radius
	if (convex_radius > 0.0f)
	{
		for (int i = 0; i < ioHull.count; ++i)
		{
			Vec3 position = HullPoint(ioHull.points, i);
			Vec3 new_point;

			int num_shrink;
			int num_faces = HullVertexFaces(ioHull, i, faces, num_shrink);
			if (num_faces == 0)
			{
				//	(Not a vertex of the hull: an interior point never supports, it stays where it is)
				new_point = position;
			}
			else if (num_shrink == 1)
			{
				//	Simply shift back by the convex radius using our 1 plane
				new_point = position - HullPlaneNormal(ioHull, faces[0]) * convex_radius;
			}
			else
			{
				//	Get first two planes and offset inwards by convex radius
				Plane p1 = HullPlane(ioHull, faces[0]).Offset(-convex_radius);
				Plane p2 = HullPlane(ioHull, faces[1]).Offset(-convex_radius);
				Plane p3;

				if (num_shrink == 3)
				{
					//	Get third plane and offset inwards by convex radius
					p3 = HullPlane(ioHull, faces[2]).Offset(-convex_radius);
				}
				else
				{
					//	Third plane has normal perpendicular to the other two planes and goes through the vertex position
					p3 = Plane::sFromPointAndNormal(position, Cross(p1.GetNormal(), p2.GetNormal()));
				}

				//	Find intersection point between the three planes
				if (!Plane::sIntersectPlanes(p1, p2, p3, new_point))
				{
					//	Fallback: Just push point back using the first plane
					new_point = position - p1.GetNormal() * convex_radius;
				}
			}

			outCorePoints[i] = make_float4(new_point.x, new_point.y, new_point.z, 0.0f);
		}
		ioHull.corePoints = outCorePoints;
	}
	else
		ioHull.corePoints = 0;

	ioHull.convexRadius = convex_radius;
	return convex_radius;
}

namespace jolt
{
//	-- ConvexShape::GetSupportFunction ---------------------------------------------------------------------------------------------

//	How the GetSupport function should behave (ConvexShape::ESupportMode)
enum ESupportMode
{
	ExcludeConvexRadius,  //	the shape excluding the convex radius; GetConvexRadius returns it
	IncludeConvexRadius,  //	the shape including the convex radius; GetConvexRadius returns 0
	Default,			  //	the shape as accurately / efficiently as Jolt represents it (support + convex radius)
};

//	The Support classes of Jolt's convex shapes
enum ESupportKind
{
	SUPPORT_HULL,					 //	ConvexHullShape::HullWithConvex / HullNoConvex: the max over points
	SUPPORT_SPHERE_NO_CONVEX,		 //	SphereShape::SphereNoConvex
	SUPPORT_SPHERE_WITH_CONVEX,		 //	SphereShape::SphereWithConvex
	SUPPORT_BOX,					 //	BoxShape::Box
	SUPPORT_CAPSULE_NO_CONVEX,		 //	CapsuleShape::CapsuleNoConvex
	SUPPORT_CAPSULE_WITH_CONVEX,	 //	CapsuleShape::CapsuleWithConvex
	SUPPORT_TAPERED_CAPSULE,		 //	TaperedCapsuleShape::TaperedCapsule
	SUPPORT_CYLINDER,				 //	CylinderShape::Cylinder
	SUPPORT_TAPERED_CYLINDER,		 //	TaperedCylinderShape::TaperedCylinder
	SUPPORT_TRIANGLE_NO_CONVEX,		 //	TriangleShape::TriangleNoConvex
	SUPPORT_TRIANGLE_WITH_CONVEX,	 //	TriangleShape::TriangleWithConvex
};

//	ConvexShape::Support: the support function GetSupportFunction made, with the values it precomputed
struct Support
{
	int mKind;			   //	ESupportKind
	float mConvexRadius;   //	GetConvexRadius()
	Vec3 mV[3];			   //	box: min, max; capsule: half height vector; tapered capsule: top, bottom center; triangle
	float mF[4];		   //	radii, heights (see GetSupport)
	const float4* mPoints;  //	hull
	int mNumPoints;

	//	Calculate the support vector for this convex shape (relative to the center of mass)
	B4_GJK_HD Vec3 GetSupport(Vec3 inDirection) const
	{
		switch (mKind)
		{
			case SUPPORT_HULL:
			{
				//	Find the point with the highest projection on inDirection
				float best_dot = -FLT_MAX;
				Vec3 best_point = sZero();

				for (int i = 0; i < mNumPoints; ++i)
				{
					Vec3 point = HullPoint(mPoints, i);

					//	Check if its support is bigger than the current max
					float d = dot(point, inDirection);
					if (d > best_dot)
					{
						best_dot = d;
						best_point = point;
					}
				}

				return best_point;
			}

			case SUPPORT_SPHERE_NO_CONVEX:
				return sZero();

			case SUPPORT_SPHERE_WITH_CONVEX:
			{
				float len = Length(inDirection);
				return len > 0.0f ? (mF[0] / len) * inDirection : sZero();
			}

			case SUPPORT_BOX:
				return AABox::sMake(mV[0], mV[1]).GetSupport(inDirection);

			case SUPPORT_CAPSULE_NO_CONVEX:
				if (inDirection.y > 0)
					return mV[0];
				else
					return Neg(mV[0]);

			case SUPPORT_CAPSULE_WITH_CONVEX:
			{
				float len = Length(inDirection);
				Vec3 radius = len > 0.0f ? inDirection * (mF[0] / len) : sZero();

				if (inDirection.y > 0)
					return radius + mV[0];
				else
					return radius - mV[0];
			}

			case SUPPORT_TAPERED_CAPSULE:
			{
				//	Check zero vector
				float len = Length(inDirection);
				if (len == 0.0f) return mV[0] + makeVec3(0.0f, mF[0], 0.0f);  //	Return top

				//	Check if the support of the top sphere or bottom sphere is bigger
				Vec3 support_top = mV[0] + (mF[0] / len) * inDirection;
				Vec3 support_bottom = mV[1] + (mF[1] / len) * inDirection;
				if (dot(support_top, inDirection) > dot(support_bottom, inDirection))
					return support_top;
				else
					return support_bottom;
			}

			case SUPPORT_CYLINDER:
			{
				//	Support mapping, taken from:
				//	A Fast and Robust GJK Implementation for Collision Detection of Convex Objects - Gino van den Bergen
				//	page 8
				float half_height = mF[0], radius = mF[1];
				float x = inDirection.x, y = inDirection.y, z = inDirection.z;
				float o = sqrtf(Square(x) + Square(z));
				if (o > 0.0f)
					return makeVec3((radius * x) / o, Sign(y) * half_height, (radius * z) / o);
				else
					return makeVec3(0.0f, Sign(y) * half_height, 0.0f);
			}

			case SUPPORT_TAPERED_CYLINDER:
			{
				float top = mF[0], bottom = mF[1], top_radius = mF[2], bottom_radius = mF[3];
				float x = inDirection.x, y = inDirection.y, z = inDirection.z;
				float o = sqrtf(Square(x) + Square(z));
				if (o > 0.0f)
				{
					Vec3 top_support = makeVec3((top_radius * x) / o, top, (top_radius * z) / o);
					Vec3 bottom_support = makeVec3((bottom_radius * x) / o, bottom, (bottom_radius * z) / o);
					return dot(inDirection, top_support) > dot(inDirection, bottom_support) ? top_support : bottom_support;
				}
				else
				{
					if (y > 0.0f)
						return makeVec3(0.0f, top, 0.0f);
					else
						return makeVec3(0.0f, bottom, 0.0f);
				}
			}

			case SUPPORT_TRIANGLE_NO_CONVEX:
			case SUPPORT_TRIANGLE_WITH_CONVEX:
			{
				//	TriangleConvexSupport::GetSupport: project vertices on inDirection
				float d1 = dot(mV[0], inDirection);
				float d2 = dot(mV[1], inDirection);
				float d3 = dot(mV[2], inDirection);

				//	Return vertex with biggest projection
				Vec3 support;
				if (d1 > d2)
				{
					if (d1 > d3)
						support = mV[0];
					else
						support = mV[2];
				}
				else
				{
					if (d2 > d3)
						support = mV[1];
					else
						support = mV[2];
				}
				if (mKind == SUPPORT_TRIANGLE_NO_CONVEX) return support;

				//	TriangleWithConvex
				float len = Length(inDirection);
				if (len > 0.0f) support += (mF[0] / len) * inDirection;
				return support;
			}
		}
		return sZero();
	}

	//	Convex radius of shape
	B4_GJK_HD float GetConvexRadius() const { return mConvexRadius; }
};

B4_GJK_HD Support MakeSupport(int inKind, float inConvexRadius)
{
	Support s;
	s.mKind = inKind;
	s.mConvexRadius = inConvexRadius;
	s.mV[0] = s.mV[1] = s.mV[2] = sZero();
	s.mF[0] = s.mF[1] = s.mF[2] = s.mF[3] = 0.0f;
	s.mPoints = 0;
	s.mNumPoints = 0;
	return s;
}

//	ScaleHelpers::ScaleConvexRadius at unit scale
B4_GJK_HD float ScaleConvexRadius(float inConvexRadius) { return Min(inConvexRadius, cDefaultConvexRadius); }

//	ConvexShape::GetSupportFunction (unit scale): the support function for this shape, including or excluding its convex
//	radius
B4_GJK_HD Support GetSupportFunction(const SupportShape& inShape, ESupportMode inMode)
{
	switch (inShape.type)
	{
		case SHAPE_POINT_CLOUD:
		{
			//	If there's no convex radius, we don't need to shrink the hull: HullWithConvex
			Support s = MakeSupport(SUPPORT_HULL, 0.0f);
			s.mPoints = inShape.points;
			s.mNumPoints = inShape.count;
			if (inShape.convexRadius != 0.0f && inShape.corePoints != 0 && inMode == ExcludeConvexRadius)
			{
				//	HullNoConvex over the shrunk points
				s.mPoints = inShape.corePoints;
				s.mConvexRadius = inShape.convexRadius;
			}
			return s;
		}

		case SHAPE_SPHERE:
		{
			Support s = MakeSupport(inMode == IncludeConvexRadius ? SUPPORT_SPHERE_WITH_CONVEX : SUPPORT_SPHERE_NO_CONVEX,
									inMode == IncludeConvexRadius ? 0.0f : inShape.radius);
			s.mF[0] = inShape.radius;
			return s;
		}

		case SHAPE_BOX:
		{
			if (inMode != ExcludeConvexRadius)
			{
				//	Make box out of our half extents
				Support s = MakeSupport(SUPPORT_BOX, 0.0f);
				s.mV[0] = Neg(inShape.halfExtent);
				s.mV[1] = inShape.halfExtent;
				return s;
			}

			//	Reduce the box by our convex radius
			float convex_radius = ScaleConvexRadius(inShape.convexRadius);
			Vec3 convex_radius3 = makeVec3(convex_radius, convex_radius, convex_radius);
			Vec3 reduced_half_extent = inShape.halfExtent - convex_radius3;
			Support s = MakeSupport(SUPPORT_BOX, convex_radius);
			s.mV[0] = Neg(reduced_half_extent);
			s.mV[1] = reduced_half_extent;
			return s;
		}

		case SHAPE_CAPSULE:
		{
			Support s = MakeSupport(inMode == IncludeConvexRadius ? SUPPORT_CAPSULE_WITH_CONVEX : SUPPORT_CAPSULE_NO_CONVEX,
									inMode == IncludeConvexRadius ? 0.0f : inShape.radius);
			s.mV[0] = makeVec3(0.0f, inShape.halfHeight, 0.0f);
			s.mF[0] = inShape.radius;
			return s;
		}

		case SHAPE_TAPERED_CAPSULE:
		{
			Support s = MakeSupport(SUPPORT_TAPERED_CAPSULE, 0.0f);
			s.mV[0] = makeVec3(0.0f, inShape.top, 0.0f);
			s.mV[1] = makeVec3(0.0f, inShape.bottom, 0.0f);
			if (inMode == IncludeConvexRadius)
			{
				s.mF[0] = inShape.topRadius;
				s.mF[1] = inShape.bottomRadius;
			}
			else
			{
				//	Get radii reduced by convex radius
				s.mF[0] = inShape.topRadius - inShape.convexRadius;
				s.mF[1] = inShape.bottomRadius - inShape.convexRadius;
				s.mConvexRadius = inShape.convexRadius;
			}
			return s;
		}

		case SHAPE_CYLINDER:
		{
			Support s = MakeSupport(SUPPORT_CYLINDER, 0.0f);
			if (inMode != ExcludeConvexRadius)
			{
				s.mF[0] = inShape.halfHeight;
				s.mF[1] = inShape.radius;
			}
			else
			{
				float convex_radius = ScaleConvexRadius(inShape.convexRadius);
				s.mF[0] = inShape.halfHeight - convex_radius;
				s.mF[1] = inShape.radius - convex_radius;
				s.mConvexRadius = convex_radius;
			}
			return s;
		}

		case SHAPE_TAPERED_CYLINDER:
		{
			//	GetScaled at unit scale: convex radius min(1, 1) * mConvexRadius, no clamp
			Support s = MakeSupport(SUPPORT_TAPERED_CYLINDER, 0.0f);
			float convex_radius = inShape.convexRadius;
			if (inMode != ExcludeConvexRadius)
			{
				s.mF[0] = inShape.top;
				s.mF[1] = inShape.bottom;
				s.mF[2] = inShape.topRadius;
				s.mF[3] = inShape.bottomRadius;
			}
			else
			{
				s.mF[0] = inShape.top - convex_radius;
				s.mF[1] = inShape.bottom + convex_radius;
				s.mF[2] = inShape.topRadius - convex_radius;
				s.mF[3] = inShape.bottomRadius - convex_radius;
				s.mConvexRadius = convex_radius;
			}
			return s;
		}

		case SHAPE_TRIANGLE:
		{
			float convex_radius = inShape.convexRadius;
			bool with_convex = inMode == IncludeConvexRadius && convex_radius > 0.0f;
			Support s = MakeSupport(with_convex ? SUPPORT_TRIANGLE_WITH_CONVEX : SUPPORT_TRIANGLE_NO_CONVEX,
									with_convex ? 0.0f : convex_radius);
			s.mV[0] = inShape.vertices[0];
			s.mV[1] = inShape.vertices[1];
			s.mV[2] = inShape.vertices[2];
			s.mF[0] = convex_radius;
			return s;
		}
	}
	return MakeSupport(SUPPORT_SPHERE_NO_CONVEX, 0.0f);
}

//	-- Shape::GetLocalBounds ---------------------------------------------------------------------------------------------------------

B4_GJK_HD AABox GetLocalBounds(const SupportShape& inShape)
{
	switch (inShape.type)
	{
		case SHAPE_POINT_CLOUD:
		{
			//	ConvexHullShape::mLocalBounds: every hull point encapsulated
			AABox box = AABox::sEmpty();
			for (int i = 0; i < inShape.count; ++i) box.Encapsulate(HullPoint(inShape.points, i));
			return box;
		}

		case SHAPE_SPHERE:
		{
			Vec3 half_extent = makeVec3(inShape.radius, inShape.radius, inShape.radius);
			return AABox::sMake(Neg(half_extent), half_extent);
		}

		case SHAPE_BOX:
			return AABox::sMake(Neg(inShape.halfExtent), inShape.halfExtent);

		case SHAPE_CAPSULE:
		{
			Vec3 extent = makeVec3(inShape.radius, inShape.radius, inShape.radius) + makeVec3(0.0f, inShape.halfHeight, 0.0f);
			return AABox::sMake(Neg(extent), extent);
		}

		case SHAPE_TAPERED_CAPSULE:
		{
			float max_radius = Max(inShape.topRadius, inShape.bottomRadius);
			return AABox::sMake(makeVec3(-max_radius, inShape.bottom - inShape.bottomRadius, -max_radius),
								makeVec3(max_radius, inShape.top + inShape.topRadius, max_radius));
		}

		case SHAPE_CYLINDER:
		{
			Vec3 extent = makeVec3(inShape.radius, inShape.halfHeight, inShape.radius);
			return AABox::sMake(Neg(extent), extent);
		}

		case SHAPE_TAPERED_CYLINDER:
		{
			float max_radius = Max(inShape.topRadius, inShape.bottomRadius);
			return AABox::sMake(makeVec3(-max_radius, inShape.bottom, -max_radius), makeVec3(max_radius, inShape.top, max_radius));
		}

		case SHAPE_TRIANGLE:
		{
			AABox bounds = AABox::sMake(inShape.vertices[0], inShape.vertices[0]);
			bounds.Encapsulate(inShape.vertices[1]);
			bounds.Encapsulate(inShape.vertices[2]);
			bounds.ExpandBy(makeVec3(inShape.convexRadius, inShape.convexRadius, inShape.convexRadius));
			return bounds;
		}
	}
	return AABox::sMake(sZero(), sZero());
}

//	-- Shape::GetSupportingFace ------------------------------------------------------------------------------------------------------

//	Approximation of top face with 8 vertices (CylinderShape.cpp)
B4_GJK_HD Vec3 CylinderTopFace(int inIdx)
{
	const float s = 0.707106769f;
	switch (inIdx)
	{
		case 0: return makeVec3(0.0f, 1.0f, 1.0f);
		case 1: return makeVec3(s, 1.0f, s);
		case 2: return makeVec3(1.0f, 1.0f, 0.0f);
		case 3: return makeVec3(s, 1.0f, -s);
		case 4: return makeVec3(0.0f, 1.0f, -1.0f);
		case 5: return makeVec3(-s, 1.0f, -s);
		case 6: return makeVec3(-1.0f, 1.0f, 0.0f);
		default: return makeVec3(-s, 1.0f, s);
	}
}

//	Approximation of a face of the tapered cylinder (TaperedCylinderShape.cpp): the top face at y = 0
B4_GJK_HD Vec3 TaperedCylinderFace(int inIdx)
{
	Vec3 v = CylinderTopFace(inIdx);
	v.y = 0.0f;
	return v;
}

//	transform * Mat44(base_x, Vec4(0, 1, 0, 0), base_z, Vec4(0, 0, 0, 1)) of the (tapered) cylinder's faces, with base_x =
//	Vec4(inX, 0, inZ, 0) / inLen and base_z = base_x.Swizzle<Z, Y, X, W>() * Vec4(-1, 0, 1, 0)
B4_GJK_HD Mat44 AlignXZ(const Mat44& inTransform, float inX, float inZ, float inLen)
{
	Vec3 base_x = makeVec3(inX / inLen, 0.0f / inLen, inZ / inLen);
	Vec3 base_z = makeVec3(base_x.z * -1.0f, base_x.y * 0.0f, base_x.x * 1.0f);
	return inTransform * Mat44FromColumns(base_x, makeVec3(0.0f, 1.0f, 0.0f), base_z, sZero());
}

//	Shape::GetSupportingFace (unit scale): the vertices of the face that faces inDirection the most (inDirection in the
//	shape's center of mass frame), transformed by inCenterOfMassTransform
B4_GJK_HD void GetSupportingFace(const SupportShape& inShape, Vec3 inDirection, const Mat44& inCenterOfMassTransform,
								 SupportingFace& outVertices)
{
	switch (inShape.type)
	{
		case SHAPE_POINT_CLOUD:
		{
			if (inShape.faces == 0 || inShape.numFaces == 0 || inShape.count == 0) return;

			//	Find the vertex that is closest, the face must contain that vertex
			Vec3 neg_support_direction = inDirection;
			int support_point = 0;
			float support_dist = dot(HullPoint(inShape.points, 0), neg_support_direction);
			for (int p = 1; p < inShape.count; ++p)
			{
				float dist = dot(HullPoint(inShape.points, p), neg_support_direction);
				if (dist < support_dist)
				{
					support_dist = dist;
					support_point = p;
				}
			}

			//	Select the most aligned face that contains the deepest vertex (the first in Jolt's face order of the point on a
			//	tie: that order differs from the face order only for the faces moved to the front, so it is needed only then)
			float best_dot = FLT_MAX;
			int best_face_idx = 0;
			int num_best = 0;
			for (int f = 0; f < inShape.numFaces; ++f)
				if (HullFaceHasVertex(inShape, f, support_point))
				{
					Vec3 plane_normal = HullPlaneNormal(inShape, f);
					float d = dot(plane_normal, inDirection) / Length(plane_normal);
					if (d < best_dot)
					{
						best_dot = d;
						best_face_idx = f;
						num_best = 1;
					}
					else if (d == best_dot)
						++num_best;
				}
			if (num_best > 1)
			{
				unsigned short faces[cMaxFacesPerHullVertex];
				int num_shrink;
				int num_faces = HullVertexFaces(inShape, support_point, faces, num_shrink);
				for (int k = 0; k < num_faces; ++k)
				{
					Vec3 plane_normal = HullPlaneNormal(inShape, faces[k]);
					if (dot(plane_normal, inDirection) / Length(plane_normal) == best_dot)
					{
						best_face_idx = faces[k];
						break;
					}
				}
			}

			//	Get vertices
			const HullFace& best_face = inShape.faces[best_face_idx];
			const int* first_vtx = inShape.indices + best_face.m_indexOffset;
			const int* end_vtx = first_vtx + best_face.m_numIndices;

			//	If we have more than 1/2 the capacity of outVertices worth of vertices, we start skipping vertices (note we
			//	can't fill the buffer completely since extra edges will be generated by clipping).
			int max_vertices_to_return = outVertices.capacity() / 2;
			int delta_vtx = (int(best_face.m_numIndices) + max_vertices_to_return) / max_vertices_to_return;

			//	Normal winding of supporting face
			for (const int* v = first_vtx; v < end_vtx; v += delta_vtx)
				outVertices.push_back(inCenterOfMassTransform * HullPoint(inShape.points, *v));
			return;
		}

		case SHAPE_SPHERE:
			return;	 //	Hit is always a single point, no point in returning anything

		case SHAPE_BOX:
		{
			AABox box = AABox::sMake(Neg(inShape.halfExtent), inShape.halfExtent);
			AABoxGetSupportingFace(box, inDirection, outVertices);

			//	Transform to world space
			for (int i = 0; i < outVertices.size(); ++i) outVertices[i] = inCenterOfMassTransform * outVertices[i];
			return;
		}

		case SHAPE_CAPSULE:
		{
			//	Get direction in horizontal plane
			Vec3 direction = makeVec3(inDirection.x, 0.0f, inDirection.z);

			//	Check zero vector, in this case we're hitting from top/bottom so there's no supporting face
			float len = Length(direction);
			if (len == 0.0f) return;

			//	Get scaled capsule
			Vec3 scaled_half_height_of_cylinder = makeVec3(0.0f, inShape.halfHeight, 0.0f);
			float scaled_radius = inShape.radius;

			//	Get support point for top and bottom sphere in the opposite of inDirection (including convex radius)
			float direction_len = Length(inDirection);
			Vec3 support = (scaled_radius / direction_len) * inDirection;
			Vec3 support_top = scaled_half_height_of_cylinder - support;
			Vec3 support_bottom = Neg(scaled_half_height_of_cylinder) - support;

			//	Get projection on inDirection
			float proj_top = dot(support_top, inDirection);
			float proj_bottom = dot(support_bottom, inDirection);

			//	If projection is roughly equal then return line, otherwise we return nothing as there's only 1 point
			if (fabsf(proj_top - proj_bottom) < cCapsuleProjectionSlop * direction_len)
			{
				outVertices.push_back(inCenterOfMassTransform * support_top);
				outVertices.push_back(inCenterOfMassTransform * support_bottom);
			}
			return;
		}

		case SHAPE_TAPERED_CAPSULE:
		{
			//	Check zero vector
			float len = Length(inDirection);
			if (len == 0.0f) return;

			//	Get scaled tapered capsule
			Vec3 scaled_top_center = makeVec3(0.0f, inShape.top, 0.0f);
			Vec3 scaled_bottom_center = makeVec3(0.0f, inShape.bottom, 0.0f);
			float scaled_top_radius = inShape.topRadius;
			float scaled_bottom_radius = inShape.bottomRadius;

			//	Get support point for top and bottom sphere in the opposite of inDirection (including convex radius)
			Vec3 support_top = scaled_top_center - (scaled_top_radius / len) * inDirection;
			Vec3 support_bottom = scaled_bottom_center - (scaled_bottom_radius / len) * inDirection;

			//	Get projection on inDirection
			float proj_top = dot(support_top, inDirection);
			float proj_bottom = dot(support_bottom, inDirection);

			//	If projection is roughly equal then return line, otherwise we return nothing as there's only 1 point
			if (fabsf(proj_top - proj_bottom) < cCapsuleProjectionSlop * len)
			{
				outVertices.push_back(inCenterOfMassTransform * support_top);
				outVertices.push_back(inCenterOfMassTransform * support_bottom);
			}
			return;
		}

		case SHAPE_CYLINDER:
		{
			float scaled_half_height = inShape.halfHeight;
			float scaled_radius = inShape.radius;

			float x = inDirection.x, y = inDirection.y, z = inDirection.z;
			float xz_sq = Square(x) + Square(z);
			float y_sq = Square(y);

			//	Check which component is bigger
			if (xz_sq > y_sq)
			{
				//	Hitting side
				float f = -scaled_radius / sqrtf(xz_sq);
				float vx = x * f;
				float vz = z * f;
				outVertices.push_back(inCenterOfMassTransform * makeVec3(vx, scaled_half_height, vz));
				outVertices.push_back(inCenterOfMassTransform * makeVec3(vx, -scaled_half_height, vz));
			}
			else
			{
				//	Hitting top or bottom

				//	When the inDirection is more than 5 degrees from vertical, align the vertices so that 1 of the vertices
				//	points towards inDirection in the XZ plane. This ensures that we always have a vertex towards max
				//	penetration depth.
				Mat44 transform = inCenterOfMassTransform;
				if (xz_sq > 0.00765427f * y_sq) transform = AlignXZ(transform, x, z, sqrtf(xz_sq));

				//	Adjust for scale and height
				Vec3 multiplier = y < 0.0f ? makeVec3(scaled_radius, scaled_half_height, scaled_radius)
										   : makeVec3(-scaled_radius, -scaled_half_height, scaled_radius);
				transform = PreScaled(transform, multiplier);

				for (int i = 0; i < 8; ++i) outVertices.push_back(transform * CylinderTopFace(i));
			}
			return;
		}

		case SHAPE_TAPERED_CYLINDER:
		{
			float top = inShape.top, bottom = inShape.bottom, top_radius = inShape.topRadius, bottom_radius = inShape.bottomRadius;

			//	Get the normal of the side of the cylinder: sCalculateSideNormalXZ(-inDirection), sCalculateSideNormal
			Vec3 neg_direction = Neg(inDirection);
			Vec3 normal_xz = NormalizedOr(Mul(makeVec3(1.0f, 0.0f, 1.0f), neg_direction), sAxisX());
			float tan_alpha = (bottom_radius - top_radius) / (top - bottom);
			Vec3 normal = Normalized(makeVec3(normal_xz.x, tan_alpha, normal_xz.z));

			constexpr float cMinRadius = 1.0e-3f;

			//	Check if the normal is closer to the side than to the top or bottom
			if (fabsf(dot(normal, inDirection)) > fabsf(inDirection.y))
			{
				//	Return the side of the cylinder
				outVertices.push_back(inCenterOfMassTransform * (normal_xz * top_radius + makeVec3(0.0f, top, 0.0f)));
				outVertices.push_back(inCenterOfMassTransform * (normal_xz * bottom_radius + makeVec3(0.0f, bottom, 0.0f)));
			}
			else
			{
				//	When the inDirection is more than 5 degrees from vertical, align the vertices so that 1 of the vertices
				//	points towards inDirection in the XZ plane. This ensures that we always have a vertex towards max
				//	penetration depth.
				Mat44 transform = inCenterOfMassTransform;
				float xz_sq = Square(inDirection.x) + Square(inDirection.z);  //	Vec4(x, 0, z, 0).LengthSq()
				float y_sq = Square(inDirection.y);
				if (xz_sq > 0.00765427f * y_sq) transform = AlignXZ(transform, inDirection.x, inDirection.z, sqrtf(xz_sq));

				if (inDirection.y < 0.0f)
				{
					//	Top of the cylinder
					if (top_radius > cMinRadius)
					{
						Vec3 top_3d = makeVec3(0.0f, top, 0.0f);
						for (int i = 0; i < 8; ++i) outVertices.push_back(transform * (top_radius * TaperedCylinderFace(i) + top_3d));
					}
				}
				else
				{
					//	Bottom of the cylinder
					if (bottom_radius > cMinRadius)
					{
						Vec3 bottom_3d = makeVec3(0.0f, bottom, 0.0f);
						for (int i = 7; i >= 0; --i) outVertices.push_back(transform * (bottom_radius * TaperedCylinderFace(i) + bottom_3d));
					}
				}
			}
			return;
		}

		case SHAPE_TRIANGLE:
		{
			outVertices.push_back(inCenterOfMassTransform * inShape.vertices[0]);
			outVertices.push_back(inCenterOfMassTransform * inShape.vertices[1]);
			outVertices.push_back(inCenterOfMassTransform * inShape.vertices[2]);
			return;
		}
	}
}

}  // namespace jolt
}  // namespace b4_gjk

#endif  //B4_CONVEX_SUPPORT_H
