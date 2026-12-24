// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
Contacts of hull pairs by Jolt's GJK and EPA (narrowphase/gjk/convex_contact_jolt.h: a port of Jolt's
ConvexShape::sCollideConvexVsConvex, ManifoldBetweenTwoFaces and PruneContactPoints) instead of the separating axis
test (SAT) and face clipping.

  - A hull that samples a smooth shape - a tapered capsule, a cylinder, a tapered cylinder - can be given that shape
    (b4_GpuNarrowPhaseCUDA::setCollidableSupportShape). Its pairs with other hulls then get the contacts of the shape
    itself: its rounded surface, with its convex radius, as Jolt's.
  - With B4_HULL_CONTACT_GJK (setHullContactMethod, or B4_HULL_CONTACT=gjk) every hull pair takes this path.
  - The other side of a pair without a shape of its own is its hull, as Jolt's ConvexHullShape: its points and faces,
    no convex radius.
  - Everything else about such a hull stays the hull's: its bounds, mass, ray casts, and its contacts with spheres,
    capsules, planes, compounds and meshes.

GPU: the separating axis kernels leave these pairs alone (hasSeparatingAxis 0), so the clipping skips them too;
supportContactsKernel then runs between the clipping and newContactReductionKernel. It writes a pair's normal, points
and count where the clipping would (separatingNormals, worldVertsB2, clippingFaces[i].w) and marks the pair
hasSeparatingAxis 1, so the reduction takes it as a clipped pair. CPU: hullHullPair calls b4_cuSupportPairContact
itself.
*/
#ifndef B4_SUPPORT_CONTACTS_CUDA_H
#define B4_SUPPORT_CONTACTS_CUDA_H

#include "bullet4/narrowphase/gjk/convex_contact_jolt.h"
#include "bullet4/shared/collidable.h"
#include "bullet4/shared/convex_polyhedron_data.h"
#include "bullet4/shared/quat.h"
#include "bullet4/shared/rigid_body_data.h"

//	How hull pairs get their contacts (b4_GpuNarrowPhaseCUDA::setHullContactMethod). Pairs with a hull that has a
//	support shape take GJK / EPA either way.
enum b4_HullContactMethod
{
	B4_HULL_CONTACT_SAT = 0,      //	pure SAT + face clipping
	B4_HULL_CONTACT_GJK = 1,      //	full Jolt GJK / EPA + supporting-face clipping
	B4_HULL_CONTACT_GJK_SAT = 2,  //	GJK + supporting-face manifold for separated pairs, SAT + clipping once overlapping
};

//	Verdict of b4_cuGjkSeparatedHullContact (GJK-only pre-pass for B4_HULL_CONTACT_GJK_SAT, zero EPA).
enum b4_GjkSeparatedStatus
{
	B4_GJK_SEP_APART = 0,    //	strictly separated beyond maxSeparation (no contact; skip SAT)
	B4_GJK_SEP_CONTACT = 1,  //	strictly separated within maxSeparation (exact GJK manifold written; skip SAT)
	B4_GJK_SEP_OVERLAP = 2,  //	overlapping or within GJK collision tolerance (hand off to SAT + face clipping)
};

//	The shapes a hull can be given, as b4_gjk::SupportShapeType numbers them
enum b4_SupportShapeType
{
	B4_SUPPORT_SHAPE_SPHERE = 1,
	B4_SUPPORT_SHAPE_BOX = 2,
	B4_SUPPORT_SHAPE_CAPSULE = 3,
	B4_SUPPORT_SHAPE_TAPERED_CAPSULE = 4,
	B4_SUPPORT_SHAPE_CYLINDER = 5,
	B4_SUPPORT_SHAPE_TAPERED_CYLINDER = 6,
};

//	A shape given to a hull collidable, in Jolt's conventions: the axis along local y, and lengths about the shape's
//	center of mass, whose frame is at localPosition / localOrientation in the collidable's frame.
struct b4_SupportShapeDesc
{
	int type;            //	b4_SupportShapeType
	float halfHeight;    //	capsule (of its cylinder part), tapered capsule (of its tapered part), cylinders
	float radius;        //	sphere, capsule, cylinder
	float topRadius;     //	tapered capsule, tapered cylinder
	float bottomRadius;  //	tapered capsule, tapered cylinder
	float convexRadius;  //	box, cylinder, tapered cylinder (Jolt's default 0.05; clamped as Jolt clamps it)
	float halfExtent[3];  //	box
	float localPosition[3];
	float localOrientation[4];  //	x, y, z, w
};

//	The device form: the prepared shape (Jolt's derived lengths: a tapered capsule's sphere centers, ...) and its frame
//	in the collidable's
struct b4_cuSupportShape
{
	b4_gjk::SupportShape shape;
	b4_cuFloat4 localPosition;
	b4_cuQuat localOrientation;
};

//	The device form of a description; false for a type it does not know
inline bool b4_MakeSupportShape(const b4_SupportShapeDesc& d, b4_cuSupportShape& out)
{
	using namespace b4_gjk;
	switch (d.type)
	{
		case B4_SUPPORT_SHAPE_SPHERE:
			out.shape = makeSphere(d.radius);
			break;
		case B4_SUPPORT_SHAPE_BOX:
			out.shape = makeBox(makeVec3(d.halfExtent[0], d.halfExtent[1], d.halfExtent[2]), d.convexRadius);
			break;
		case B4_SUPPORT_SHAPE_CAPSULE:
			out.shape = makeCapsule(d.halfHeight, d.radius);
			break;
		case B4_SUPPORT_SHAPE_TAPERED_CAPSULE:
			out.shape = makeTaperedCapsule(d.halfHeight, d.topRadius, d.bottomRadius);
			break;
		case B4_SUPPORT_SHAPE_CYLINDER:
			out.shape = makeCylinder(d.halfHeight, d.radius, d.convexRadius);
			break;
		case B4_SUPPORT_SHAPE_TAPERED_CYLINDER:
			out.shape = makeTaperedCylinder(d.halfHeight, d.topRadius, d.bottomRadius, d.convexRadius);
			break;
		default:
			return false;
	}
	out.localPosition = b4_cuMakeFloat4(d.localPosition[0], d.localPosition[1], d.localPosition[2], 0.f);
	out.localOrientation = b4_cuMakeFloat4(d.localOrientation[0], d.localOrientation[1], d.localOrientation[2],
										   d.localOrientation[3]);
	return true;
}

//	A hull pair's contact by GJK / EPA. shapeA, shapeB: the hulls' support shapes (null: the hull's own points and
//	faces, hullA / hullB at the body pose). Writes the normal from B towards A (the separating axis tests'
//	orientation) and at most 4 points on B, each with its signed distance along the normal in w (negative: overlap);
//	returns their number (0: no contact within maxSeparation). workspace: where GJK / EPA keep their large state (about
//	25 KB: b4_gjk::ContactWorkspace); a GPU kernel passes one in global memory, since the driver reserves a kernel's
//	stack for every thread the GPU can hold.
B4_GJK_HD int b4_cuSupportPairContact(const b4_cuSupportShape* shapeA, const b4_cuConvexPolyhedronData_t* hullA,
									  b4_cuFloat4 posA, b4_cuQuat ornA, const b4_cuSupportShape* shapeB,
									  const b4_cuConvexPolyhedronData_t* hullB, b4_cuFloat4 posB, b4_cuQuat ornB,
									  const b4_cuFloat4* vertices, const b4_cuGpuFace_t* faces, const int* indices,
									  float maxSeparation, b4_cuFloat4* normalBtoA, b4_cuFloat4* pointsOnB,
									  b4_gjk::ContactWorkspace& workspace)
{
	using namespace b4_gjk;
	const auto shapeOf = [&](const b4_cuSupportShape* s, const b4_cuConvexPolyhedronData_t* hull) {
		return s ? s->shape
				 : makePointCloud(reinterpret_cast<const float4*>(vertices + hull->m_vertexOffset), hull->m_numVertices,
								  reinterpret_cast<const HullFace*>(faces + hull->m_faceOffset), hull->m_numFaces,
								  indices);
	};
	const SupportShape a = shapeOf(shapeA, hullA), b = shapeOf(shapeB, hullB);
	//	the shapes' frames: the bodies' poses, then a support shape's own frame in its collidable's
	const auto frame = [](const b4_cuSupportShape* s, b4_cuFloat4 p, b4_cuQuat q, Vec3& pos, Quat& rot) {
		pos = makeVec3(p.x, p.y, p.z);
		rot = makeQuat(q.x, q.y, q.z, q.w);
		if (s)
		{
			pos = pos + rotate(rot, makeVec3(s->localPosition.x, s->localPosition.y, s->localPosition.z));
			rot = rot * makeQuat(s->localOrientation.x, s->localOrientation.y, s->localOrientation.z,
								 s->localOrientation.w);
		}
	};
	Vec3 pA, pB;
	Quat qA, qB;
	frame(shapeA, posA, ornA, pA, qA);
	frame(shapeB, posB, ornB, pB, qB);
	ContactSettings settings = defaultContactSettings();
	settings.maxSeparationDistance = maxSeparation;
	//	(face points up to this far apart become contact points, as the face clipping keeps them, 2 cm)
	settings.speculativeContactDistance = maxSeparation > 0.02f ? maxSeparation : 0.02f;
	ContactManifold m;
	collideConvexVsConvex(a, pA, qA, b, pB, qB, settings, m, workspace);
	if (m.numPoints <= 0)
		return 0;
	//	Jolt's normal goes from A towards B
	*normalBtoA = b4_cuMakeFloat4(-m.normal.x, -m.normal.y, -m.normal.z, 0.f);
	const int n = m.numPoints < 4 ? m.numPoints : 4;
	for (int k = 0; k < n; ++k)
	{
		const Vec3 pB = m.pointsOnB[k];
		pointsOnB[k] = b4_cuMakeFloat4(pB.x, pB.y, pB.z, dot(pB - m.pointsOnA[k], m.normal));
	}
	return n;
}

//	GJK-only separated-pair contact between two convex hulls (no EPA, zero 20 KB EPAWorkspace):
//	  - B4_GJK_SEP_APART:   separated by more than maxSeparation (no contact; caller skips SAT and clipping).
//	  - B4_GJK_SEP_CONTACT: strictly separated within (0, maxSeparation]; writes exact GJK unit normal (B -> A) and
//	                        1..4 supporting-face manifold points on B with positive signed separations in w.
//	  - B4_GJK_SEP_OVERLAP: overlapping (or within Jolt's collision tolerance); caller runs SAT + face clipping.
B4_GJK_HD int b4_cuGjkSeparatedHullContact(const b4_cuConvexPolyhedronData_t* hullA, b4_cuFloat4 posA, b4_cuQuat ornA,
										   const b4_cuConvexPolyhedronData_t* hullB, b4_cuFloat4 posB, b4_cuQuat ornB,
										   const b4_cuFloat4* vertices, const b4_cuGpuFace_t* faces, const int* indices,
										   float maxSeparation, b4_cuFloat4* normalBtoA, b4_cuFloat4* pointsOnB,
										   int* numPointsOut, b4_gjk::GjkManifoldWorkspace& workspace)
{
	using namespace b4_gjk;
	using namespace b4_gjk::jolt;
	*numPointsOut = 0;

	const Vec3 offset = makeVec3(posA.x, posA.y, posA.z);
	const Quat rotA = makeQuat(ornA.x, ornA.y, ornA.z, ornA.w);
	const Quat rotB = makeQuat(ornB.x, ornB.y, ornB.z, ornB.w);
	const Vec3 relPosB = makeVec3(posB.x, posB.y, posB.z) - offset;
	const Mat44 transform1 = Mat44::sRotation(rotA);
	const Mat44 transform2 = Mat44::sRotationTranslation(rotB, relPosB);
	const Mat44 invTransform1 = transform1.InversedRotationTranslation();
	const Mat44 transform2to1 = invTransform1 * transform2;

	//	Initial search direction from hull A's local center to hull B's local center (handles off-origin compound children)
	const Vec3 cA = makeVec3(hullA->m_localCenter.x, hullA->m_localCenter.y, hullA->m_localCenter.z);
	const Vec3 cB = makeVec3(hullB->m_localCenter.x, hullB->m_localCenter.y, hullB->m_localCenter.z);
	Vec3 v = (transform2to1 * cB) - cA;
	if (IsNearZero(v))
		v = sAxisX();

	const PointCloudSupport s1 = {reinterpret_cast<const float4*>(vertices + hullA->m_vertexOffset),
								  hullA->m_numVertices};
	const PointCloudSupport s2 = {reinterpret_cast<const float4*>(vertices + hullB->m_vertexOffset),
								  hullB->m_numVertices};
	const TransformedConvexObject<PointCloudSupport> t2(transform2to1, s2);

	GJKClosestPoint gjk;
	Vec3 point1 = sZero(), point2 = sZero();
	const float maxDistSq = maxSeparation > 0.f ? maxSeparation * maxSeparation : 0.f;
	const float distSq = gjk.GetClosestPoints(s1, t2, cDefaultCollisionTolerance, maxDistSq, v, point1, point2);
	if (distSq > maxDistSq)
		return B4_GJK_SEP_APART;
	if (distSq <= 0.0f)
		return B4_GJK_SEP_OVERLAP;

	//	Certify that v (A -> B) is a genuine separating axis: with convexRadius == 0, GJK can break out early on
	//	!GetClosest when two thin hulls barely overlap, leaving a non-separating v. A positive support gap
	//	dot(qCert - pCert, v) > tol * |v| proves A and B are strictly separated along v (so every clipped face point
	//	is guaranteed positive separation); otherwise hand off to SAT + clipping.
	const Vec3 pCert = s1.GetSupport(v);
	const Vec3 qCert = t2.GetSupport(Neg(v));
	if (dot(qCert - pCert, v) <= cDefaultCollisionTolerance * sqrtf(distSq))
		return B4_GJK_SEP_OVERLAP;

	//	Strictly separated within speculative reach: build supporting-face manifold along the exact GJK axis.
	const Vec3 p1Rel = transform1 * point1;
	const Vec3 p2Rel = transform1 * point2;
	const Vec3 axisWorld = transform1.Multiply3x3(v);  //	A -> B, length == sqrt(distSq) > 1e-4
	const Vec3 normalAtoB = Normalized(axisWorld);

	const SupportShape shapeA = makePointCloud(
		reinterpret_cast<const float4*>(vertices + hullA->m_vertexOffset), hullA->m_numVertices,
		reinterpret_cast<const HullFace*>(faces + hullA->m_faceOffset), hullA->m_numFaces, indices);
	const SupportShape shapeB = makePointCloud(
		reinterpret_cast<const float4*>(vertices + hullB->m_vertexOffset), hullB->m_numVertices,
		reinterpret_cast<const HullFace*>(faces + hullB->m_faceOffset), hullB->m_numFaces, indices);

	workspace.face1.clear();
	workspace.face2.clear();
	GetSupportingFace(shapeA, Neg(v), transform1, workspace.face1);
	GetSupportingFace(shapeB, transform2to1.Multiply3x3Transposed(v), transform2, workspace.face2);

	workspace.points1.mSize = 0;
	workspace.points2.mSize = 0;
	const float specContactDist = maxSeparation > 0.02f ? maxSeparation : 0.02f;
	ManifoldBetweenTwoFaces(p1Rel, p2Rel, axisWorld, specContactDist + 1.0e-3f, workspace.face1, workspace.face2,
							workspace.points1, workspace.points2, workspace.clippedFace, workspace.clipTmpVertices);

	if (workspace.points1.size() > 32)
		PruneContactPoints(normalAtoB, workspace.points1, workspace.points2, workspace.pruneProjected,
						   workspace.prunePenetrationDepthSq);
	if (workspace.points1.size() > 4)
		PruneContactPoints(normalAtoB, workspace.points1, workspace.points2, workspace.pruneProjected,
						   workspace.prunePenetrationDepthSq);

	const int n = workspace.points1.size() < 4 ? workspace.points1.size() : 4;
	*normalBtoA = b4_cuMakeFloat4(-normalAtoB.x, -normalAtoB.y, -normalAtoB.z, 0.f);
	for (int k = 0; k < n; ++k)
	{
		const Vec3 wA = offset + workspace.points1[k];
		const Vec3 wB = offset + workspace.points2[k];
		pointsOnB[k] = b4_cuMakeFloat4(wB.x, wB.y, wB.z, dot(wB - wA, normalAtoB));
	}
	*numPointsOut = n;
	return B4_GJK_SEP_CONTACT;
}

struct b4_cuContact4Data;

namespace b4_cuda
{
//	The GPU's hull pairs by GJK / EPA (see the top): pairs of two hulls where either has a support shape
//	(supportIndex per collidable, -1 none; numSupportIndices of them) or allHulls. numWorkspaces threads, each with its
//	workspace (workspaces[thread], global memory), go over the pairs.
void supportContactsKernel(b4_gjk::ContactWorkspace* workspaces, int numWorkspaces, const b4_cuInt4* pairs,
						   const b4_cuRigidBodyData_t* bodies, const b4_cuCollidable_t* collidables,
						   const b4_cuConvexPolyhedronData_t* convexShapes,
						   const b4_cuFloat4* vertices, const b4_cuGpuFace_t* faces, const int* indices,
						   const int* supportIndex, int numSupportIndices, const b4_cuSupportShape* supports,
						   int allHulls, b4_cuFloat4* separatingNormals, int* hasSeparatingAxis,
						   b4_cuInt4* clippingFaces, b4_cuFloat4* worldVertsB2, int vertexFaceCapacity, int numPairs,
						   const int* gNumPairs, b4_cuSpeculative spec, cudaStream_t stream = 0);

//	GJK-only pre-pass for B4_HULL_CONTACT_GJK_SAT on top-level hull-hull pairs (no EPA):
//	  hasSeparatingAxis[i] = 0 (apart or non-hull), 2 (overlapping -> run SAT + clipping),
//	  or 3 (separated within spec.convex -> GJK manifold written to separatingNormals / clippingFaces.w / worldVertsB2).
void gjkSeparatedHullKernel(b4_gjk::GjkManifoldWorkspace* workspaces, int numWorkspaces, const b4_cuInt4* pairs,
							const b4_cuRigidBodyData_t* bodies, const b4_cuCollidable_t* collidables,
							const b4_cuConvexPolyhedronData_t* convexShapes, const b4_cuFloat4* vertices,
							const b4_cuGpuFace_t* faces, const int* indices, const int* supportIndex,
							int numSupportIndices, b4_cuFloat4* separatingNormals, int* hasSeparatingAxis,
							b4_cuInt4* clippingFaces, b4_cuFloat4* worldVertsB2, int vertexFaceCapacity, int numPairs,
							const int* gNumPairs, b4_cuSpeculative spec, cudaStream_t stream = 0);

//	GJK-only pre-pass for B4_HULL_CONTACT_GJK_SAT on compound child hull-hull pairs (no EPA):
//	  gpuHasCompoundSepNormalsOut[i] = 0 (apart or non-hull), 2 (overlapping -> run SAT + clipping),
//	  or 3 (separated within spec.convex -> exact GJK contact appended to globalContactsOut and exact GJK normal stored
//	  in gpuCompoundSepNormalsOut[i] so DAT's keptPairs still sees the pair with the true GJK axis).
void gjkSeparatedCompoundKernel(b4_gjk::GjkManifoldWorkspace* workspaces, int numWorkspaces,
								const b4_cuInt4* gpuCompoundPairs, const b4_cuRigidBodyData_t* bodies,
								const b4_cuCollidable_t* collidables, const b4_cuConvexPolyhedronData_t* convexShapes,
								const b4_cuFloat4* vertices, const b4_cuGpuFace_t* faces, const int* indices,
								const b4_cuGpuChildShape_t* gpuChildShapes, b4_cuFloat4* gpuCompoundSepNormalsOut,
								int* gpuHasCompoundSepNormalsOut, struct b4_cuContact4Data* globalContactsOut,
								int* nGlobalContactsOut, int numCompoundPairs, int maxContactCapacity,
								const int* gCount, b4_cuSpeculative spec, cudaStream_t stream = 0);
}  // namespace b4_cuda

//	Whether a pair of these two hull collidables takes GJK / EPA, and their support shapes (null: none)
B4_GJK_HD bool b4_cuSupportPair(int collidableA, int collidableB, const int* supportIndex, int numSupportIndices,
								const b4_cuSupportShape* supports, int allHulls, const b4_cuSupportShape** shapeA,
								const b4_cuSupportShape** shapeB)
{
	const int ia = supportIndex && collidableA < numSupportIndices ? supportIndex[collidableA] : -1;
	const int ib = supportIndex && collidableB < numSupportIndices ? supportIndex[collidableB] : -1;
	*shapeA = ia >= 0 ? &supports[ia] : nullptr;
	*shapeB = ib >= 0 ? &supports[ib] : nullptr;
	return allHulls || ia >= 0 || ib >= 0;
}

#endif  //B4_SUPPORT_CONTACTS_CUDA_H
