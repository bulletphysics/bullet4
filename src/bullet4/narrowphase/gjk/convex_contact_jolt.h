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

A CUDA port (__host__ __device__, scalar float, fixed capacity, no heap) of Jolt Physics' contact generation between
two convex shapes: what its narrow phase does for a body pair (PhysicsSystem::ProcessBodyPair) whose shapes are convex,
ConvexShape::sCollideConvexVsConvex (GJK, then EPA when the cores overlap, and the supporting faces), then
ManifoldBetweenTwoFaces (the faces clipped against each other into contact points) and PruneContactPoints (at most 4).
Ported from JoltPhysics at commit db80c26d7d063594d6e6151f452a262afa468c58:

	Jolt/Physics/PhysicsSystem.cpp				ProcessBodyPair: the transforms relative to body 1, the collide settings,
												ReductionCollideShapeCollector::AddHit and the manifold's normalization
												and pruning after it
	Jolt/Physics/Collision/Shape/ConvexShape.cpp	ConvexShape::sCollideConvexVsConvex
	Jolt/Physics/Collision/ManifoldBetweenTwoFaces.cpp	ManifoldBetweenTwoFaces, PruneContactPoints
	Jolt/Geometry/ClipPoly.h					ClipPolyVsPlane, ClipPolyVsPoly, ClipPolyVsEdge
	Jolt/Geometry/OrientedBox.cpp/.h			OrientedBox::Overlaps(AABox), sOverlaps
	Jolt/Physics/Collision/ContactListener.h	ContactManifold::GetWorldSpaceContactPointOn1 / 2
	Jolt/Physics/PhysicsSettings.h, Jolt/Physics/Collision/CollideShape.h	the defaults

with the shapes of convex_support.h and the GJK / EPA of epa_jolt.h. Checked against Jolt, compiled from its sources and
run as a PhysicsSystem with a ContactListener, by test/gjk/test_convex_contact_jolt.cu: on the CPU bit for bit, and on
the GPU against the CPU.

The entry, collideConvexVsConvex(a, poseA, b, poseB, settings, manifold), takes each shape's center of mass pose
(Body::GetCenterOfMassPosition / GetRotation; see convex_support.h for the shapes' frames) and returns Jolt's
ContactManifold:
	- normal: unit, world space, pointing from A towards B (Jolt's mWorldSpaceNormal: the direction to move B out of
	  collision), the normalized penetration axis of sCollideConvexVsConvex, normalized again as ProcessBodyPair
	  normalizes the (summed) manifold normal;
	- penetrationDepth: positive when the shapes overlap, negative (minus the distance) when they are apart by less
	  than maxSeparationDistance (a speculative contact);
	- numPoints (0: no contact, else 1 to 4) pairs of contact points, on A and on B, in world space (mBaseOffset +
	  mRelativeContactPointsOn1 / 2[i], the base offset being A's center of mass): for B in A, pointOnB - pointOnA is
	  along the normal by about the depth.
A is Jolt's body 1, the body the query is done in (ProcessBodyPair makes it the one with the higher motion type, or the
lower body ID; the caller chooses here).

Deviations from the original:
	1.	The math is gjk_jolt.h's and convex_support.h's (Jolt's SSE operation order, scalar floats, unit scale).
	2.	Only what one convex pair goes through: no Body / shape filter / sensor / contact cache / validate callback, one
		CollideShapeResult (a pair of convex shapes gives one hit), so the reduction collector's manifold is that hit's.
		The early out fraction is the collector's initial FLT_MAX. Jolt dispatches a convex shape against a TriangleShape
		to CollideConvexVsTriangles (back face culling, active edges), and a sphere against a triangle to
		CollideSphereVsTriangles: neither is ported, a triangle here is a convex shape like the others.
	3.	ContactPoints (64) and SupportingFace (32) are fixed arrays; a push beyond is dropped (Jolt asserts; it cannot
		happen with Jolt's shapes' faces).
	4.	Jolt's large locals (EPA's support points and hull, the CollideShapeResult's faces, the contact point arrays, the
		clipping and pruning buffers) can be given in a ContactWorkspace (an overload of collideConvexVsConvex, and of
		CollideConvexVsConvex, ManifoldBetweenTwoFaces, ClipPolyVsPoly, PruneContactPoints), so that a GPU kernel can
		keep them in global memory: the driver reserves a kernel's stack for every resident thread. The overloads without
		one make it on the stack. The results are the same.
	5.	The intermediate CollideShapeResult (CollideResult below: contact points, penetration axis and depth, faces,
		relative to A's center of mass) and the stage that produced it are available through
		CollideConvexVsConvex for tests.
*/
#ifndef B4_CONVEX_CONTACT_JOLT_H
#define B4_CONVEX_CONTACT_JOLT_H

#include "epa_jolt.h"

namespace b4_gjk
{
//	The settings of a contact query (Jolt's defaults: PhysicsSettings, CollideShapeSettings).
struct ContactSettings
{
	float maxSeparationDistance;	   //	CollideShapeSettings::mMaxSeparationDistance: ProcessBodyPair passes
									   //	PhysicsSettings::mSpeculativeContactDistance (0.02 m), 0 for sensors
	float speculativeContactDistance;  //	PhysicsSettings::mSpeculativeContactDistance (0.02 m): with
									   //	manifoldTolerance, how far apart face points may be to become contact points
	float manifoldTolerance;		   //	PhysicsSettings::mManifoldTolerance (1e-3 m)
	float collisionTolerance;		   //	CollideSettingsBase::mCollisionTolerance (cDefaultCollisionTolerance, 1e-4 m)
	float penetrationTolerance;		   //	CollideSettingsBase::mPenetrationTolerance (cDefaultPenetrationTolerance, 1e-4)
};

B4_GJK_HD ContactSettings defaultContactSettings()
{
	ContactSettings s;
	s.maxSeparationDistance = 0.02f;
	s.speculativeContactDistance = 0.02f;
	s.manifoldTolerance = 1.0e-3f;
	s.collisionTolerance = jolt::cDefaultCollisionTolerance;
	s.penetrationTolerance = jolt::cDefaultPenetrationTolerance;
	return s;
}

//	The contact between two convex shapes (Jolt's ContactManifold, in world space; see the top).
struct ContactManifold
{
	Vec3 normal;			 //	unit, from A towards B
	float penetrationDepth;	 //	> 0 overlapping, < 0 apart (speculative)
	int numPoints;			 //	0: no contact
	Vec3 pointsOnA[4];		 //	world space
	Vec3 pointsOnB[4];
};

namespace jolt
{
//	Jolt/Physics/Collision/ContactListener.h: ContactPoints
typedef StaticVec3Array<64> ContactPoints;

//	-- Jolt/Geometry/OrientedBox.cpp ------------------------------------------------------------------------------------------------

//	Separating axis test between box A (axis aligned, centered at the origin) and box B (positioned by inRot in A's space).
//	Taken from: Real Time Collision Detection - Christer Ericson, Chapter 4.4.1, page 103-105.
//	The 15 axes are tested 3 at a time.
B4_GJK_HD bool sOverlaps(const Mat44& inRot, Vec3 inHalfExtentsA, Vec3 inHalfExtentsB, float inEpsilon)
{
	//	Add in an epsilon term to counteract arithmetic errors when two edges are parallel and their cross product is (near)
	//	null (see text for details)
	Vec3 epsilon = makeVec3(inEpsilon, inEpsilon, inEpsilon);

	//	Columns of the rotation (B's axes in A's space) and their absolute values
	Vec3 c0 = inRot.mCol[0], c1 = inRot.mCol[1], c2 = inRot.mCol[2];
	Vec3 abs_c0 = Abs(c0) + epsilon, abs_c1 = Abs(c1) + epsilon, abs_c2 = Abs(c2) + epsilon;

	Vec3 t = inRot.GetTranslation();
	Vec3 bx = makeVec3(inHalfExtentsB.x, inHalfExtentsB.x, inHalfExtentsB.x);
	Vec3 by = makeVec3(inHalfExtentsB.y, inHalfExtentsB.y, inHalfExtentsB.y);
	Vec3 bz = makeVec3(inHalfExtentsB.z, inHalfExtentsB.z, inHalfExtentsB.z);

	//	Test axes L = A0, L = A1, L = A2 (Vec3::sLess(...).TestAnyXYZTrue())
	Vec3 rb = Mul(abs_c0, bx) + Mul(abs_c1, by) + Mul(abs_c2, bz);
	Vec3 lhs = inHalfExtentsA + rb, rhs = Abs(t);
	if (lhs.x < rhs.x || lhs.y < rhs.y || lhs.z < rhs.z) return false;

	//	Rows of the rotation and their absolute values
	Mat44 rot_t = inRot.Transposed3x3();
	Vec3 r0 = rot_t.mCol[0], r1 = rot_t.mCol[1], r2 = rot_t.mCol[2];
	Vec3 abs_r0 = Abs(r0) + epsilon, abs_r1 = Abs(r1) + epsilon, abs_r2 = Abs(r2) + epsilon;

	Vec3 tx = makeVec3(t.x, t.x, t.x), ty = makeVec3(t.y, t.y, t.y), tz = makeVec3(t.z, t.z, t.z);
	Vec3 ax = makeVec3(inHalfExtentsA.x, inHalfExtentsA.x, inHalfExtentsA.x);
	Vec3 ay = makeVec3(inHalfExtentsA.y, inHalfExtentsA.y, inHalfExtentsA.y);
	Vec3 az = makeVec3(inHalfExtentsA.z, inHalfExtentsA.z, inHalfExtentsA.z);

	//	Test axes L = B0, L = B1, L = B2
	Vec3 ra = Mul(abs_r0, ax) + Mul(abs_r1, ay) + Mul(abs_r2, az);
	Vec3 dist = Mul(r0, tx) + Mul(r1, ty) + Mul(r2, tz);
	lhs = ra + inHalfExtentsB;
	rhs = Abs(dist);
	if (lhs.x < rhs.x || lhs.y < rhs.y || lhs.z < rhs.z) return false;

	//	Radius of B projected on axis L = Ai x Bj, first calculated for all i per j and then transposed to get all j per i
	Vec3 rb_cross_t0 = Mul(abs_c2, by) + Mul(abs_c1, bz);
	Vec3 rb_cross_t1 = Mul(abs_c2, bx) + Mul(abs_c0, bz);
	Vec3 rb_cross_t2 = Mul(abs_c1, bx) + Mul(abs_c0, by);
	Vec3 rb_cross_x = makeVec3(rb_cross_t0.x, rb_cross_t1.x, rb_cross_t2.x);
	Vec3 rb_cross_y = makeVec3(rb_cross_t0.y, rb_cross_t1.y, rb_cross_t2.y);
	Vec3 rb_cross_z = makeVec3(rb_cross_t0.z, rb_cross_t1.z, rb_cross_t2.z);

	bool separated = false;

	//	Test axes L = A0 x B0, L = A0 x B1, L = A0 x B2
	ra = Mul(abs_r2, ay) + Mul(abs_r1, az);
	lhs = ra + rb_cross_x;
	rhs = Abs(Mul(r1, tz) - Mul(r2, ty));
	separated |= lhs.x < rhs.x || lhs.y < rhs.y || lhs.z < rhs.z;

	//	Test axes L = A1 x B0, L = A1 x B1, L = A1 x B2
	ra = Mul(abs_r2, ax) + Mul(abs_r0, az);
	lhs = ra + rb_cross_y;
	rhs = Abs(Mul(r2, tx) - Mul(r0, tz));
	separated |= lhs.x < rhs.x || lhs.y < rhs.y || lhs.z < rhs.z;

	//	Test axes L = A2 x B0, L = A2 x B1, L = A2 x B2
	ra = Mul(abs_r1, ax) + Mul(abs_r0, ay);
	lhs = ra + rb_cross_z;
	rhs = Abs(Mul(r0, ty) - Mul(r1, tx));
	separated |= lhs.x < rhs.x || lhs.y < rhs.y || lhs.z < rhs.z;

	//	If no separating axis is found, the boxes must be intersecting
	return !separated;
}

//	OrientedBox(inOrientation, inBox).Overlaps(inOtherBox): OrientedBox(inOrientation.PreTranslated(inBox.GetCenter()),
//	inBox.GetExtent()); A is the aabox and B is the oriented box (this saves us from having to invert the orientation of
//	the oriented box)
B4_GJK_HD bool OrientedBoxOverlaps(const Mat44& inOrientation, const AABox& inBox, const AABox& inOtherBox, float inEpsilon = 1.0e-6f)
{
	Mat44 orientation = PreTranslated(inOrientation, inBox.GetCenter());
	Vec3 half_extents = inBox.GetExtent();
	Mat44 rot = Mat44FromColumns(orientation.mCol[0], orientation.mCol[1], orientation.mCol[2],
								 orientation.mCol[3] - inOtherBox.GetCenter());
	return sOverlaps(rot, inOtherBox.GetExtent(), half_extents, inEpsilon);
}

//	AABox::Scaled(Vec3::sOne()): AABox::sFromTwoPoints(mMin * 1, mMax * 1)
B4_GJK_HD AABox AABoxScaledByOne(const AABox& inBox) { return AABox::sMake(sMin(inBox.mMin, inBox.mMax), sMax(inBox.mMin, inBox.mMax)); }

//	-- Jolt/Geometry/ClipPoly.h ----------------------------------------------------------------------------------------------------

//	Clip inPolygonToClip against the positive halfspace of plane defined by inPlaneOrigin and inPlaneNormal.
//	inPlaneNormal does not need to be normalized.
B4_GJK_HD void ClipPolyVsPlane(const SupportingFace& inPolygonToClip, Vec3 inPlaneOrigin, Vec3 inPlaneNormal, SupportingFace& outClippedPolygon)
{
	//	Determine state of last point
	Vec3 e1 = inPolygonToClip[inPolygonToClip.size() - 1];
	float prev_num = dot(inPlaneOrigin - e1, inPlaneNormal);
	bool prev_inside = prev_num < 0.0f;

	//	Loop through all vertices
	for (int j = 0; j < inPolygonToClip.size(); ++j)
	{
		//	Check if second point is inside
		Vec3 e2 = inPolygonToClip[j];
		float num = dot(inPlaneOrigin - e2, inPlaneNormal);
		bool cur_inside = num < 0.0f;

		//	In -> Out or Out -> In: Add point on clipping plane
		if (cur_inside != prev_inside)
		{
			//	Solve: (X - inPlaneOrigin) . inPlaneNormal = 0 and X = e1 + t * (e2 - e1) for X
			Vec3 e12 = e2 - e1;
			float denom = dot(e12, inPlaneNormal);
			if (denom != 0.0f)
				outClippedPolygon.push_back(e1 + (prev_num / denom) * e12);
			else
				cur_inside = prev_inside;  //	Edge is parallel to plane, treat point as if it were on the same side as the last point
		}

		//	Point inside, add it
		if (cur_inside) outClippedPolygon.push_back(e2);

		//	Update previous state
		prev_num = num;
		prev_inside = cur_inside;
		e1 = e2;
	}
}

//	Clip polygon versus polygon.
//	Both polygons are assumed to be in counter clockwise order.
//	@param inProjectionDirection Direction along which inClippingPolygon is projected onto inPolygonToClip. Each edge of
//	inClippingPolygon is extruded along this direction to form a clipping plane, so the result is the part of
//	inPolygonToClip that is inside inClippingPolygon when looking along this direction. Does not need to be normalized.
//	@param inClippingPolygon is the polygon which inClippedPolygon is clipped against
//	@param inPolygonToClip is the polygon that is clipped
//	@param outClippedPolygon will contain clipped polygon when function returns
//	@param ioTmpVertices two polygons to work in (Jolt: locals)
B4_GJK_HD void ClipPolyVsPoly(const SupportingFace& inPolygonToClip, const SupportingFace& inClippingPolygon, Vec3 inProjectionDirection,
							  SupportingFace& outClippedPolygon, SupportingFace* ioTmpVertices)
{
	SupportingFace* tmp_vertices = ioTmpVertices;
	int tmp_vertices_idx = 0;

	for (int i = 0; i < inClippingPolygon.size(); ++i)
	{
		//	Get edge to clip against
		Vec3 clip_e1 = inClippingPolygon[i];
		Vec3 clip_e2 = inClippingPolygon[(i + 1) % inClippingPolygon.size()];
		Vec3 clip_normal = Cross(inProjectionDirection, clip_e2 - clip_e1);  //	Pointing inward to the clipping polygon

		//	Get source and target polygon
		const SupportingFace& src_polygon = (i == 0) ? inPolygonToClip : tmp_vertices[tmp_vertices_idx];
		tmp_vertices_idx ^= 1;
		SupportingFace& tgt_polygon = (i == inClippingPolygon.size() - 1) ? outClippedPolygon : tmp_vertices[tmp_vertices_idx];
		tgt_polygon.clear();

		//	Clip against the edge
		ClipPolyVsPlane(src_polygon, clip_e1, clip_normal, tgt_polygon);

		//	Break out if no polygon left
		if (tgt_polygon.size() < 3)
		{
			outClippedPolygon.clear();
			break;
		}
	}
}

B4_GJK_HD void ClipPolyVsPoly(const SupportingFace& inPolygonToClip, const SupportingFace& inClippingPolygon, Vec3 inProjectionDirection,
							  SupportingFace& outClippedPolygon)
{
	SupportingFace tmp_vertices[2];
	ClipPolyVsPoly(inPolygonToClip, inClippingPolygon, inProjectionDirection, outClippedPolygon, tmp_vertices);
}

//	Projects the edge inEdgeVertex1, inEdgeVertex2 along inProjectionDirection onto the convex polygon inPolygonToClip and
//	returns the end points of the part of the projected edge that is inside inPolygonToClip (in the plane of
//	inPolygonToClip). Returns nothing if the projected edge is (nearly) a point (e.g. when the edge is (nearly) parallel to
//	inProjectionDirection), if inPolygonToClip is (nearly) parallel to inProjectionDirection or if the projected edge doesn't
//	overlap with inPolygonToClip. inProjectionDirection does not need to be normalized.
B4_GJK_HD void ClipPolyVsEdge(const SupportingFace& inPolygonToClip, Vec3 inEdgeVertex1, Vec3 inEdgeVertex2, Vec3 inProjectionDirection,
							  SupportingFace& outClippedPolygon)
{
	//	If inPolygonToClip is (nearly) parallel to inProjectionDirection, we can't project the edge onto it.
	//	Note that this also returns when the polygon normal is zero (the first 3 vertices of the polygon are collinear).
	Vec3 polygon_normal = Cross(inPolygonToClip[2] - inPolygonToClip[0], inPolygonToClip[1] - inPolygonToClip[0]);
	float projection_direction_dot_polygon_normal = dot(inProjectionDirection, polygon_normal);
	constexpr float cMinPolygonNormalCosSq = 1.0e-6f;
	if (Square(projection_direction_dot_polygon_normal) <= cMinPolygonNormalCosSq * lengthSq(inProjectionDirection) * lengthSq(polygon_normal))
		return;

	//	Project vertices of edge along inProjectionDirection onto the plane of inPolygonToClip.
	Vec3 projection_direction_div_dot = inProjectionDirection / projection_direction_dot_polygon_normal;
	Vec3 v1 = inEdgeVertex1 + dot(polygon_normal, inPolygonToClip[0] - inEdgeVertex1) * projection_direction_div_dot;
	Vec3 v2 = inEdgeVertex2 + dot(polygon_normal, inPolygonToClip[0] - inEdgeVertex2) * projection_direction_div_dot;
	Vec3 v12 = v2 - v1;
	float v12_len_sq = lengthSq(v12);
	if (v12_len_sq < 1.0e-12f) return;  //	Projected edge is shorter than 1 um, this also happens when the edge is (nearly) parallel to inProjectionDirection

	//	We're going to clip the polygon against the edge, build a plane that cuts the polygon along the edge.
	Vec3 edge_normal = Cross(polygon_normal, v12);

	//	Determine state of last point of the polygon
	Vec3 e1 = inPolygonToClip[inPolygonToClip.size() - 1];
	float prev_num = dot(v1 - e1, edge_normal);
	bool prev_inside = prev_num < 0.0f;

	//	Loop through all vertices
	int clip_bits = 0;
	for (int j = 0; j < inPolygonToClip.size(); ++j)
	{
		//	Check if second point is inside
		Vec3 e2 = inPolygonToClip[j];
		float num = dot(v1 - e2, edge_normal);
		bool cur_inside = num < 0.0f;

		//	In -> Out or Out -> In: Add point on clipping plane
		if (cur_inside != prev_inside)
		{
			//	Solve: (v1 - X) . edge_normal = 0 and X = e1 + t * (e2 - e1) for X
			Vec3 e12 = e2 - e1;
			float denom = dot(e12, edge_normal);
			if (denom != 0.0f)
			{
				Vec3 clipped_point = e1 + (prev_num / denom) * e12;

				//	Project point on line segment v1, v2 so see if it falls outside if the edge
				float projection = dot(clipped_point - v1, v12);
				if (projection <= 0.0f)
				{
					outClippedPolygon.push_back(v1);
					clip_bits |= 0b01;
				}
				else if (projection >= v12_len_sq)
				{
					outClippedPolygon.push_back(v2);
					clip_bits |= 0b10;
				}
				else
				{
					outClippedPolygon.push_back(clipped_point);
					clip_bits = 0b11;
				}
			}
			else
				cur_inside = prev_inside;  //	Edge is parallel to plane, treat point as if it were on the same side as the last point
		}

		//	Update previous state
		prev_num = num;
		prev_inside = cur_inside;
		e1 = e2;
	}

	//	If all intersection points were clamped to the same end of the edge, the projected edge doesn't overlap with
	//	inPolygonToClip
	if (clip_bits != 0b11) outClippedPolygon.clear();
}

//	-- Jolt/Physics/Collision/ManifoldBetweenTwoFaces.cpp -------------------------------------------------------------------------

//	Remove contact points if there are > 4 (no more than 4 are needed for a stable solution)
//	@param inPenetrationAxis is the world space penetration axis (must be normalized)
//	@param ioContactPointsOn1 The contact points on shape 1 relative to inCenterOfMass
//	@param ioContactPointsOn2 The contact points on shape 2 relative to inCenterOfMass
//	On output ioContactPointsOn1/2 are reduced to 4 or less points
//	@param ioProjected, ioPenetrationDepthSq (64 floats) to work in (Jolt: locals)
B4_GJK_HD void PruneContactPoints(Vec3 inPenetrationAxis, ContactPoints& ioContactPointsOn1, ContactPoints& ioContactPointsOn2,
								  ContactPoints& ioProjected, float* ioPenetrationDepthSq)
{
	//	We use a heuristic of (distance to center of mass) * (penetration depth) to find the contact point that we should keep
	//	Neither of those two terms should ever become zero, so we clamp against this minimum value
	constexpr float cMinDistanceSq = 1.0e-6f;  //	1 mm

	ContactPoints& projected = ioProjected;
	projected.mSize = 0;
	float* penetration_depth_sq = ioPenetrationDepthSq;
	for (int i = 0; i < ioContactPointsOn1.size(); ++i)
	{
		//	Project contact points on the plane through inCenterOfMass with normal inPenetrationAxis and center around the
		//	center of mass of body 1 (note that since all points are relative to inCenterOfMass we can project onto the
		//	plane through the origin)
		Vec3 v1 = ioContactPointsOn1[i];
		projected.push_back(v1 - dot(v1, inPenetrationAxis) * inPenetrationAxis);

		//	Calculate penetration depth^2 of each point and clamp against the minimal distance
		Vec3 v2 = ioContactPointsOn2[i];
		penetration_depth_sq[i] = Max(cMinDistanceSq, lengthSq(v2 - v1));
	}

	//	Find the point that is furthest away from the center of mass (its torque will have the biggest influence)
	//	and the point that has the deepest penetration depth. Use the heuristic (distance to center of mass) * (penetration
	//	depth) for this.
	unsigned int point1 = 0;
	float val = Max(cMinDistanceSq, lengthSq(projected[0])) * penetration_depth_sq[0];
	for (unsigned int i = 0; i < (unsigned int)projected.size(); ++i)
	{
		float v = Max(cMinDistanceSq, lengthSq(projected[i])) * penetration_depth_sq[i];
		if (v > val)
		{
			val = v;
			point1 = i;
		}
	}
	Vec3 point1v = projected[point1];

	//	Find point furthest from the first point forming a line segment with point1. Again combine this with the heuristic
	//	for deepest point as per above.
	unsigned int point2 = (unsigned int)-1;
	val = -FLT_MAX;
	for (unsigned int i = 0; i < (unsigned int)projected.size(); ++i)
		if (i != point1)
		{
			float v = Max(cMinDistanceSq, lengthSq(projected[i] - point1v)) * penetration_depth_sq[i];
			if (v > val)
			{
				val = v;
				point2 = i;
			}
		}
	Vec3 point2v = projected[point2];

	//	Find furthest points on both sides of the line segment in order to maximize the area
	unsigned int point3 = (unsigned int)-1;
	unsigned int point4 = (unsigned int)-1;
	float min_val = 0.0f;
	float max_val = 0.0f;
	Vec3 perp = Cross(point2v - point1v, inPenetrationAxis);
	for (unsigned int i = 0; i < (unsigned int)projected.size(); ++i)
		if (i != point1 && i != point2)
		{
			float v = dot(perp, projected[i] - point1v);
			if (v < min_val)
			{
				min_val = v;
				point3 = i;
			}
			else if (v > max_val)
			{
				max_val = v;
				point4 = i;
			}
		}

	//	Add points to array (in order so they form a polygon)
	Vec3 points_to_keep_on_1[4], points_to_keep_on_2[4];
	int num = 0;
	points_to_keep_on_1[num] = ioContactPointsOn1[point1];
	points_to_keep_on_2[num++] = ioContactPointsOn2[point1];
	if (point3 != (unsigned int)-1)
	{
		points_to_keep_on_1[num] = ioContactPointsOn1[point3];
		points_to_keep_on_2[num++] = ioContactPointsOn2[point3];
	}
	points_to_keep_on_1[num] = ioContactPointsOn1[point2];
	points_to_keep_on_2[num++] = ioContactPointsOn2[point2];
	if (point4 != (unsigned int)-1)
	{
		points_to_keep_on_1[num] = ioContactPointsOn1[point4];
		points_to_keep_on_2[num++] = ioContactPointsOn2[point4];
	}

	//	Copy the points back to the input buffer
	ioContactPointsOn1.mSize = ioContactPointsOn2.mSize = num;
	for (int i = 0; i < num; ++i)
	{
		ioContactPointsOn1[i] = points_to_keep_on_1[i];
		ioContactPointsOn2[i] = points_to_keep_on_2[i];
	}
}

B4_GJK_HD void PruneContactPoints(Vec3 inPenetrationAxis, ContactPoints& ioContactPointsOn1, ContactPoints& ioContactPointsOn2)
{
	ContactPoints projected;
	float penetration_depth_sq[64];
	PruneContactPoints(inPenetrationAxis, ioContactPointsOn1, ioContactPointsOn2, projected, penetration_depth_sq);
}

//	Determine contact points between 2 faces of 2 shapes and return them in outContactPoints 1 & 2
//	@param inContactPoint1 The contact point on shape 1 relative to inCenterOfMass
//	@param inContactPoint2 The contact point on shape 2 relative to inCenterOfMass
//	@param inPenetrationAxis The local space penetration axis in world space
//	@param inMaxContactDistance After face 2 is clipped against face 1, each remaining point on face 2 is tested against
//	the plane of face 1. If the distance on the positive side of the plane is larger than this distance, the point will
//	be discarded as a contact point.
//	@param inShape1Face The supporting faces on shape 1 relative to inCenterOfMass
//	@param inShape2Face The supporting faces on shape 2 relative to inCenterOfMass
//	@param outContactPoints1 Returns the contact points between the two shapes for shape 1 relative to inCenterOfMass (any
//	existing points in the output array are left as is)
//	@param outContactPoints2 Returns the contact points between the two shapes for shape 2 relative to inCenterOfMass (any
//	existing points in the output array are left as is)
//	@param ioClippedFace, ioClipTmpVertices (2) polygons to work in (Jolt: locals)
B4_GJK_HD void ManifoldBetweenTwoFaces(Vec3 inContactPoint1, Vec3 inContactPoint2, Vec3 inPenetrationAxis, float inMaxContactDistance,
									   const SupportingFace& inShape1Face, const SupportingFace& inShape2Face, ContactPoints& outContactPoints1,
									   ContactPoints& outContactPoints2, SupportingFace& ioClippedFace, SupportingFace* ioClipTmpVertices)
{
	//	Remember size before adding new points, to check at the end if we added some
	int old_size = outContactPoints1.size();

	//	Both faces need to have at least 2 points or else there can never be more than 1 contact point
	//	At least one face needs to have at least 3 points (in the case that it has 2 points only if the edges match exactly
	//	you can have 2 contact points, but this situation is unstable anyhow)
	int size1 = inShape1Face.size(), size2 = inShape2Face.size();
	if ((size2 < size1 ? size2 : size1) >= 2 && (size1 < size2 ? size2 : size1) >= 3)
	{
		//	Swap the shapes if the 2nd face doesn't have enough vertices
		const SupportingFace *shape1_face, *shape2_face;
		ContactPoints *contact_points1, *contact_points2;
		Vec3 penetration_axis;
		if (inShape2Face.size() >= 3)
		{
			shape1_face = &inShape1Face;
			shape2_face = &inShape2Face;
			contact_points1 = &outContactPoints1;
			contact_points2 = &outContactPoints2;
			penetration_axis = inPenetrationAxis;
		}
		else
		{
			shape1_face = &inShape2Face;
			shape2_face = &inShape1Face;
			contact_points1 = &outContactPoints2;
			contact_points2 = &outContactPoints1;
			penetration_axis = Neg(inPenetrationAxis);
		}

		//	Determine plane origin and first edge direction
		Vec3 plane_origin = (*shape1_face)[0];
		Vec3 first_edge = (*shape1_face)[1] - plane_origin;

		Vec3 plane_normal;
		SupportingFace& clipped_face = ioClippedFace;
		clipped_face.mSize = 0;
		if (shape1_face->size() >= 3)
		{
			//	Clip the polygon of face 2 against that of 1
			ClipPolyVsPoly(*shape2_face, *shape1_face, penetration_axis, clipped_face, ioClipTmpVertices);

			//	Three vertices, can just calculate the normal
			plane_normal = Cross(first_edge, (*shape1_face)[2] - plane_origin);
		}
		else
		{
			//	Clip the polygon of face 2 against edge of 1
			ClipPolyVsEdge(*shape2_face, (*shape1_face)[0], (*shape1_face)[1], penetration_axis, clipped_face);

			//	Two vertices, first find a perpendicular to the edge and penetration axis and then use the perpendicular
			//	together with the edge to form a normal
			plane_normal = Cross(Cross(first_edge, penetration_axis), first_edge);
		}

		//	If penetration axis and plane normal are (nearly) perpendicular, fall back to the contact points
		constexpr float cMinCosSq = 1.0e-6f;
		float penetration_axis_len_sq = lengthSq(penetration_axis);
		float penetration_axis_dot_plane_normal = dot(penetration_axis, plane_normal);
		if (Square(penetration_axis_dot_plane_normal) > cMinCosSq * penetration_axis_len_sq * lengthSq(plane_normal))
		{
			float penetration_axis_len = sqrtf(penetration_axis_len_sq);

			for (int i = 0; i < clipped_face.size(); ++i)
			{
				Vec3 p2 = clipped_face[i];

				//	Project clipped face back onto the plane of face 1, we do this by solving:
				//	p1 = p2 + distance * penetration_axis / |penetration_axis|
				//	(p1 - plane_origin) . plane_normal = 0
				//	This gives us:
				//	distance = -|penetration_axis| * (p2 - plane_origin) . plane_normal / penetration_axis . plane_normal
				float distance = dot(p2 - plane_origin, plane_normal) / penetration_axis_dot_plane_normal;  //	note left out -|penetration_axis| term

				//	If the point is less than inMaxContactDistance in front of the plane of face 2, add it as a contact point
				if (distance * penetration_axis_len < inMaxContactDistance)
				{
					Vec3 p1 = p2 - distance * penetration_axis;
					contact_points1->push_back(p1);
					contact_points2->push_back(p2);
				}
			}
		}
	}

	//	If the clipping result is empty, use the contact point itself
	if (outContactPoints1.size() == old_size)
	{
		outContactPoints1.push_back(inContactPoint1);
		outContactPoints2.push_back(inContactPoint2);
	}
}

B4_GJK_HD void ManifoldBetweenTwoFaces(Vec3 inContactPoint1, Vec3 inContactPoint2, Vec3 inPenetrationAxis, float inMaxContactDistance,
									   const SupportingFace& inShape1Face, const SupportingFace& inShape2Face, ContactPoints& outContactPoints1,
									   ContactPoints& outContactPoints2)
{
	SupportingFace clipped_face, clip_tmp_vertices[2];
	ManifoldBetweenTwoFaces(inContactPoint1, inContactPoint2, inPenetrationAxis, inMaxContactDistance, inShape1Face, inShape2Face, outContactPoints1,
							outContactPoints2, clipped_face, clip_tmp_vertices);
}

//	-- Jolt/Physics/Collision/Shape/ConvexShape.cpp: sCollideConvexVsConvex -------------------------------------------------------

//	How sCollideConvexVsConvex ended
enum ECollideStage
{
	COLLIDE_NONE_BOUNDS = 0,	//	the bounding boxes (expanded by the max separation distance) do not overlap
	COLLIDE_NONE_GJK = 1,		//	GJK: apart by more than the convex radii + max separation distance
	COLLIDE_NONE_EPA = 2,		//	EPA found no penetration
	COLLIDE_NONE_EARLY_OUT = 3,	//	the collector's early out fraction (never with FLT_MAX)
	COLLIDE_GJK = 4,			//	a hit from GJK (the cores within the convex radii + max separation distance)
	COLLIDE_EPA = 5,			//	a hit from EPA (the cores overlap)
};

//	CollideShapeResult: relative to body 1's center of mass (the base offset), world space orientation
struct CollideResult
{
	Vec3 mContactPointOn1;	 //	Contact point on the surface of shape 1
	Vec3 mContactPointOn2;	 //	Contact point on the surface of shape 2. If the penetration depth is 0, this will be the same as mContactPointOn1.
	Vec3 mPenetrationAxis;	 //	Direction to move shape 2 out of collision along the shortest path (magnitude is meaningless)
	float mPenetrationDepth;  //	Penetration depth (move shape 2 by this distance to resolve the collision); negative when apart
	SupportingFace mShape1Face;  //	Colliding face on shape 1 (optional result)
	SupportingFace mShape2Face;  //	Colliding face on shape 2 (optional result)
};

//	ConvexShape::sCollideConvexVsConvex (unit scale, ECollectFacesMode::CollectFaces): the hit, if any (returns
//	COLLIDE_GJK or COLLIDE_EPA), between inShape1 and inShape2 at their center of mass transforms. EPA works in
//	ioEPAWorkspace.
B4_GJK_HD int CollideConvexVsConvex(const SupportShape& inShape1, const SupportShape& inShape2, const Mat44& inCenterOfMassTransform1,
									const Mat44& inCenterOfMassTransform2, float inMaxSeparationDistance, float inCollisionTolerance,
									float inPenetrationTolerance, CollideResult& outResult, EPAWorkspace& ioEPAWorkspace)
{
	//	Get transforms
	Mat44 inverse_transform1 = inCenterOfMassTransform1.InversedRotationTranslation();
	Mat44 transform_2_to_1 = inverse_transform1 * inCenterOfMassTransform2;

	//	Get bounding boxes
	float max_separation_distance = inMaxSeparationDistance;
	AABox shape1_bbox = AABoxScaledByOne(GetLocalBounds(inShape1));
	shape1_bbox.ExpandBy(makeVec3(max_separation_distance, max_separation_distance, max_separation_distance));
	AABox shape2_bbox = AABoxScaledByOne(GetLocalBounds(inShape2));

	//	Check if they overlap
	if (!OrientedBoxOverlaps(transform_2_to_1, shape2_bbox, shape1_bbox)) return COLLIDE_NONE_BOUNDS;

	//	Note: As we don't remember the penetration axis from the last iteration, and it is likely that shape2 is pushed out
	//	of collision relative to shape1 by comparing their COM's, we use that as an initial penetration axis: shape2.com -
	//	shape1.com. This has been seen to improve performance by approx. 1% over using a fixed axis like (1, 0, 0).
	Vec3 penetration_axis = transform_2_to_1.GetTranslation();

	//	Ensure that we do not pass in a near zero penetration axis
	if (IsNearZero(penetration_axis)) penetration_axis = sAxisX();

	Vec3 point1, point2;
	EPAPenetrationDepth pen_depth;
	EPAPenetrationDepth::EStatus status;

	//	Scope to limit lifetime of SupportBuffer
	{
		//	Create support function
		Support shape1_excl_cvx_radius = GetSupportFunction(inShape1, ExcludeConvexRadius);
		Support shape2_excl_cvx_radius = GetSupportFunction(inShape2, ExcludeConvexRadius);

		//	Transform shape 2 in the space of shape 1
		TransformedConvexObject<Support> transformed2_excl_cvx_radius(transform_2_to_1, shape2_excl_cvx_radius);

		//	Perform GJK step
		status = pen_depth.GetPenetrationDepthStepGJK(shape1_excl_cvx_radius, shape1_excl_cvx_radius.GetConvexRadius() + max_separation_distance,
													  transformed2_excl_cvx_radius, shape2_excl_cvx_radius.GetConvexRadius(),
													  inCollisionTolerance, penetration_axis, point1, point2);
	}

	//	Check result of collision detection
	int stage = COLLIDE_GJK;
	switch (status)
	{
		case EPAPenetrationDepth::Colliding:
			break;

		case EPAPenetrationDepth::NotColliding:
			return COLLIDE_NONE_GJK;

		case EPAPenetrationDepth::Indeterminate:
		{
			//	Need to run expensive EPA algorithm

			//	We know we're overlapping at this point, so we can set the max separation distance to 0.
			//	Numerically it is possible that GJK finds that the shapes are overlapping but EPA finds that they're separated.
			//	In order to avoid this, we clamp the max separation distance to 1 so that we don't excessively inflate the
			//	shape, but we still inflate it enough to avoid the case where EPA misses the collision.
			max_separation_distance = Min(max_separation_distance, 1.0f);

			//	Create support function
			Support shape1_incl_cvx_radius = GetSupportFunction(inShape1, IncludeConvexRadius);
			Support shape2_incl_cvx_radius = GetSupportFunction(inShape2, IncludeConvexRadius);

			//	Add separation distance
			AddConvexRadius<Support> shape1_add_max_separation_distance(shape1_incl_cvx_radius, max_separation_distance);

			//	Transform shape 2 in the space of shape 1
			TransformedConvexObject<Support> transformed2_incl_cvx_radius(transform_2_to_1, shape2_incl_cvx_radius);

			//	Perform EPA step
			if (!pen_depth.GetPenetrationDepthStepEPA(shape1_add_max_separation_distance, transformed2_incl_cvx_radius, inPenetrationTolerance,
													  penetration_axis, point1, point2, ioEPAWorkspace))
				return COLLIDE_NONE_EPA;
			stage = COLLIDE_EPA;
			break;
		}
	}

	//	Check if the penetration is bigger than the early out fraction
	float penetration_depth = Length(point2 - point1) - max_separation_distance;
	if (-penetration_depth >= FLT_MAX) return COLLIDE_NONE_EARLY_OUT;  //	(ioCollector.GetEarlyOutFraction(): FLT_MAX)

	//	Correct point1 for the added separation distance
	float penetration_axis_len = Length(penetration_axis);
	if (penetration_axis_len > 0.0f) point1 -= penetration_axis * (max_separation_distance / penetration_axis_len);

	//	Convert to world space
	point1 = inCenterOfMassTransform1 * point1;
	point2 = inCenterOfMassTransform1 * point2;
	Vec3 penetration_axis_world = inCenterOfMassTransform1.Multiply3x3(penetration_axis);

	//	Create collision result
	outResult.mContactPointOn1 = point1;
	outResult.mContactPointOn2 = point2;
	outResult.mPenetrationAxis = penetration_axis_world;
	outResult.mPenetrationDepth = penetration_depth;

	//	Gather faces
	outResult.mShape1Face.clear();
	outResult.mShape2Face.clear();

	//	Get supporting face of shape 1
	GetSupportingFace(inShape1, Neg(penetration_axis), inCenterOfMassTransform1, outResult.mShape1Face);

	//	Get supporting face of shape 2
	GetSupportingFace(inShape2, transform_2_to_1.Multiply3x3Transposed(penetration_axis), inCenterOfMassTransform2, outResult.mShape2Face);

	return stage;
}

B4_GJK_HD int CollideConvexVsConvex(const SupportShape& inShape1, const SupportShape& inShape2, const Mat44& inCenterOfMassTransform1,
									const Mat44& inCenterOfMassTransform2, float inMaxSeparationDistance, float inCollisionTolerance,
									float inPenetrationTolerance, CollideResult& outResult)
{
	EPAWorkspace epa_workspace;
	return CollideConvexVsConvex(inShape1, inShape2, inCenterOfMassTransform1, inCenterOfMassTransform2, inMaxSeparationDistance,
								 inCollisionTolerance, inPenetrationTolerance, outResult, epa_workspace);
}

}  // namespace jolt

//	-- the entry: PhysicsSystem::ProcessBodyPair for two convex shapes ------------------------------------------------------------

//	Everything collideConvexVsConvex works in that is large (Jolt: locals): EPA's support points and hull, the
//	CollideShapeResult with its supporting faces, the contact points, the clipping and pruning buffers. A GPU kernel can
//	keep one per persistent thread in global memory (cudaMalloc, no initialization needed) and pass it in, which keeps
//	its stack small; nothing in it survives a call.
struct ContactWorkspace
{
	jolt::EPAWorkspace epa;
	jolt::CollideResult result;
	jolt::ContactPoints points1, points2;
	jolt::SupportingFace clippedFace, clipTmpVertices[2];
	jolt::ContactPoints pruneProjected;
	float prunePenetrationDepthSq[64];
};

//	Lightweight workspace (~4.5 KB, no 20 KB EPAWorkspace) for GJK-only separated-pair manifolds: supporting faces,
//	ManifoldBetweenTwoFaces clipping buffers, and PruneContactPoints buffers.
struct GjkManifoldWorkspace
{
	jolt::SupportingFace face1, face2;
	jolt::ContactPoints points1, points2;
	jolt::SupportingFace clippedFace, clipTmpVertices[2];
	jolt::ContactPoints pruneProjected;
	float prunePenetrationDepthSq[64];
};

//	The contact manifold between a and b at their center of mass poses (see the top), working in ioWorkspace; returns
//	the stage (jolt::ECollideStage: COLLIDE_GJK or COLLIDE_EPA when there is a contact, outManifold.numPoints > 0).
B4_GJK_HD int collideConvexVsConvex(const SupportShape& inA, Vec3 inPositionA, Quat inRotationA, const SupportShape& inB, Vec3 inPositionB,
									Quat inRotationB, const ContactSettings& inSettings, ContactManifold& outManifold, ContactWorkspace& ioWorkspace)
{
	using namespace jolt;

	outManifold.numPoints = 0;
	outManifold.normal = zero3();
	outManifold.penetrationDepth = 0.0f;

	//	Get transforms relative to body1
	Vec3 offset = inPositionA;
	Mat44 transform1 = Mat44::sRotation(inRotationA);
	Mat44 transform2 = Mat44::sRotationTranslation(inRotationB, inPositionB).PostTranslated(Neg(offset));

	//	Perform collision detection between the two shapes (CollisionDispatch::sCollideShapeVsShape)
	CollideResult& result = ioWorkspace.result;
	int stage = CollideConvexVsConvex(inA, inB, transform1, transform2, inSettings.maxSeparationDistance, inSettings.collisionTolerance,
									  inSettings.penetrationTolerance, result, ioWorkspace.epa);
	if (stage != COLLIDE_GJK && stage != COLLIDE_EPA) return stage;

	//	ReductionCollideShapeCollector::AddHit: calculate normal, a new manifold
	Vec3 world_space_normal = Normalized(result.mPenetrationAxis);
	Vec3 manifold_normal = world_space_normal;
	float manifold_depth = result.mPenetrationDepth;

	//	Determine contact points
	ContactPoints& points1 = ioWorkspace.points1;
	ContactPoints& points2 = ioWorkspace.points2;
	points1.mSize = points2.mSize = 0;
	ManifoldBetweenTwoFaces(result.mContactPointOn1, result.mContactPointOn2, result.mPenetrationAxis,
							inSettings.speculativeContactDistance + inSettings.manifoldTolerance, result.mShape1Face, result.mShape2Face, points1,
							points2, ioWorkspace.clippedFace, ioWorkspace.clipTmpVertices);

	//	Prune if we have more than 32 points (this means we could run out of space in the next iteration)
	if (points1.size() > 32)
		PruneContactPoints(world_space_normal, points1, points2, ioWorkspace.pruneProjected, ioWorkspace.prunePenetrationDepthSq);

	//	ProcessBodyPair: normalize the normal (is a sum of all normals from merged manifolds)
	manifold_normal = Normalized(manifold_normal);

	//	If we still have too many points, prune them now
	if (points1.size() > 4)
		PruneContactPoints(manifold_normal, points1, points2, ioWorkspace.pruneProjected, ioWorkspace.prunePenetrationDepthSq);

	//	The manifold in world space (ContactManifold::GetWorldSpaceContactPointOn1 / 2: mBaseOffset + the relative point)
	outManifold.normal = manifold_normal;
	outManifold.penetrationDepth = manifold_depth;
	outManifold.numPoints = points1.size();
	for (int i = 0; i < points1.size(); ++i)
	{
		outManifold.pointsOnA[i] = offset + points1[i];
		outManifold.pointsOnB[i] = offset + points2[i];
	}
	return stage;
}

//	The same with a workspace on the stack (about 25 KB at Jolt's EPA capacities: see ContactWorkspace)
B4_GJK_HD int collideConvexVsConvex(const SupportShape& inA, Vec3 inPositionA, Quat inRotationA, const SupportShape& inB, Vec3 inPositionB,
									Quat inRotationB, const ContactSettings& inSettings, ContactManifold& outManifold)
{
	ContactWorkspace workspace;
	return collideConvexVsConvex(inA, inPositionA, inRotationA, inB, inPositionB, inRotationB, inSettings, outManifold, workspace);
}

}  // namespace b4_gjk

#endif  //B4_CONVEX_CONTACT_JOLT_H
