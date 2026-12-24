// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
The original of convex_contact_jolt.h: Jolt's narrow phase, the Jolt library built from its sources (JOLT_DIR, at the
port's commit, test/gjk/CMakeLists.txt), run on the inputs of test_convex_contact_jolt.cu.

	jolt_contact_reference_collide		two bodies in a PhysicsSystem (A dynamic, B static, so A is ProcessBodyPair's body
										1), one Update, the manifold a ContactListener gets in OnContactAdded (or
										OnContactPersisted): Jolt's ProcessBodyPair as it is
	jolt_contact_reference_collide_shape	CollisionDispatch::sCollideShapeVsShape with ProcessBodyPair's transforms and
										settings: the CollideShapeResult (contact points, penetration axis and depth, faces)

Jolt dispatches a convex shape against a TriangleShape to its triangle code (CollideConvexVsTriangles,
CollideSphereVsTriangles); the port treats a triangle as a convex shape, so ConvexShape::sRegister is called again after
RegisterTypes, which makes every convex pair, triangles too, go through ConvexShape::sCollideConvexVsConvex.

Built with Jolt's default x86-64 instruction sets (AVX2, FMA: JPH_USE_FMADD) and -ffp-contract=off (CMakeLists.txt), so
that only Jolt's explicit FMAs fuse, as the port's (fmaf); Jolt's own CMake builds use -ffp-contract=fast. Jolt's asserts
are on (USE_ASSERTS): a failed one is counted (jolt_contact_reference_assert_failures), not fatal.
*/
#include <Jolt/Jolt.h>

#include <Jolt/Core/Factory.h>
#include <Jolt/Core/JobSystemSingleThreaded.h>
#include <Jolt/Core/TempAllocator.h>
#include <Jolt/Physics/Body/BodyCreationSettings.h>
#include <Jolt/Physics/Collision/CollideShape.h>
#include <Jolt/Physics/Collision/CollisionCollectorImpl.h>
#include <Jolt/Physics/Collision/CollisionDispatch.h>
#include <Jolt/Physics/Collision/ContactListener.h>
#include <Jolt/Physics/Collision/Shape/BoxShape.h>
#include <Jolt/Physics/Collision/Shape/CapsuleShape.h>
#include <Jolt/Physics/Collision/Shape/ConvexHullShape.h>
#include <Jolt/Physics/Collision/Shape/CylinderShape.h>
#include <Jolt/Physics/Collision/Shape/SphereShape.h>
#include <Jolt/Physics/Collision/Shape/TaperedCapsuleShape.h>
#include <Jolt/Physics/Collision/Shape/TaperedCylinderShape.h>
#include <Jolt/Physics/Collision/Shape/TriangleShape.h>
#include <Jolt/Physics/PhysicsSettings.h>
#include <Jolt/Physics/PhysicsSystem.h>
#include <Jolt/RegisterTypes.h>

#include <cstdarg>
#include <cstdio>

#include "convex_contact_reference.h"

using namespace JPH;

//	The hooks of Jolt/Core/IssueReporting.cpp
namespace
{
int sAssertFailures = 0;

void traceImpl(const char* inFMT, ...)
{
	va_list list;
	va_start(list, inFMT);
	std::vfprintf(stderr, inFMT, list);
	va_end(list);
	std::fprintf(stderr, "\n");
}

#ifdef JPH_ENABLE_ASSERTS
bool assertFailedImpl(const char* inExpression, const char* inMessage, const char* inFile, uint inLine)
{
	if (sAssertFailures++ < 10)
		std::fprintf(stderr, "Jolt assert failed: %s:%u: (%s) %s\n", inFile, inLine, inExpression, inMessage != nullptr ? inMessage : "");
	return false;  //	(no breakpoint)
}
#endif

namespace Layers
{
static constexpr ObjectLayer NON_MOVING = 0;
static constexpr ObjectLayer MOVING = 1;
static constexpr ObjectLayer NUM_LAYERS = 2;
}  // namespace Layers

class ObjectLayerPairFilterImpl : public ObjectLayerPairFilter
{
public:
	virtual bool ShouldCollide(ObjectLayer inObject1, ObjectLayer inObject2) const override
	{
		return inObject1 == Layers::MOVING || inObject2 == Layers::MOVING;
	}
};

class BPLayerInterfaceImpl final : public BroadPhaseLayerInterface
{
public:
	virtual uint GetNumBroadPhaseLayers() const override { return 2; }
	virtual BroadPhaseLayer GetBroadPhaseLayer(ObjectLayer inLayer) const override { return BroadPhaseLayer(BroadPhaseLayer::Type(inLayer)); }
#if defined(JPH_EXTERNAL_PROFILE) || defined(JPH_PROFILE_ENABLED)
	virtual const char* GetBroadPhaseLayerName(BroadPhaseLayer inLayer) const override { return "layer"; }
#endif
};

class ObjectVsBroadPhaseLayerFilterImpl : public ObjectVsBroadPhaseLayerFilter
{
public:
	virtual bool ShouldCollide(ObjectLayer inLayer1, BroadPhaseLayer inLayer2) const override
	{
		return inLayer1 == Layers::MOVING || inLayer2 == BroadPhaseLayer(Layers::MOVING);
	}
};

//	The manifolds of one Update (persisted: the previous case's bodies had the same IDs, the contact cache remembers it)
class RecordingContactListener : public ContactListener
{
public:
	virtual void OnContactAdded(const Body& inBody1, const Body& inBody2, const ContactManifold& inManifold, ContactSettings& ioSettings) override
	{
		Record(inBody1, inManifold);
	}

	virtual void OnContactPersisted(const Body& inBody1, const Body& inBody2, const ContactManifold& inManifold, ContactSettings& ioSettings) override
	{
		Record(inBody1, inManifold);
	}

	void Record(const Body& inBody1, const ContactManifold& inManifold)
	{
		if (mNumManifolds++ == 0)
		{
			mManifold = inManifold;
			mBody1 = inBody1.GetID();
		}
	}

	int mNumManifolds = 0;
	ContactManifold mManifold;
	BodyID mBody1;
};

struct Reference
{
	TempAllocatorImpl mTempAllocator {16 * 1024 * 1024};
	JobSystemSingleThreaded mJobSystem {cMaxPhysicsJobs};
	BPLayerInterfaceImpl mBroadPhaseLayerInterface;
	ObjectVsBroadPhaseLayerFilterImpl mObjectVsBroadPhaseLayerFilter;
	ObjectLayerPairFilterImpl mObjectLayerPairFilter;
	PhysicsSystem mPhysicsSystem;
	RecordingContactListener mListener;
};
Reference* sReference = nullptr;

void storePose(const Body& inBody, float* outPose)
{
	RVec3 p = inBody.GetCenterOfMassPosition();
	Quat q = inBody.GetRotation();
	outPose[0] = float(p.GetX()), outPose[1] = float(p.GetY()), outPose[2] = float(p.GetZ());
	outPose[3] = q.GetX(), outPose[4] = q.GetY(), outPose[5] = q.GetZ(), outPose[6] = q.GetW();
}

void storeVec3(Vec3Arg inV, float* outV)
{
	outV[0] = inV.GetX(), outV[1] = inV.GetY(), outV[2] = inV.GetZ();
}

//	A body whose center of mass is at inCom (as near as Jolt's Body::SetPositionAndRotationInternal puts it), with ID
//	inID: A has 0, B has 1, so that ContactConstraintManager::AddContactConstraint, which gives the listener the bodies in
//	ID order (ContactManifold::SwapShapes), keeps A as body 1
BodyID createBody(uint32 inID, const Shape* inShape, const float* inCom, EMotionType inMotionType, ObjectLayer inLayer)
{
	Quat rotation(inCom[3], inCom[4], inCom[5], inCom[6]);
	RVec3 position = RVec3(inCom[0], inCom[1], inCom[2]) - rotation * inShape->GetCenterOfMass();
	BodyCreationSettings settings(inShape, position, rotation, inMotionType, inLayer);
	settings.mOverrideMassProperties = EOverrideMassProperties::MassAndInertiaProvided;  //	(a triangle has no volume)
	settings.mMassPropertiesOverride.mMass = 1.0f;
	settings.mMassPropertiesOverride.mInertia = Mat44::sIdentity();
	BodyInterface& bodies = sReference->mPhysicsSystem.GetBodyInterface();
	Body* body = bodies.CreateBodyWithID(BodyID(inID), settings);
	if (body == nullptr) return BodyID();
	bodies.AddBody(body->GetID(), EActivation::Activate);
	return body->GetID();
}
}  // namespace

extern "C"
{
	int jolt_contact_reference_init()
	{
		Trace = traceImpl;
		JPH_IF_ENABLE_ASSERTS(AssertFailed = assertFailedImpl;)
		RegisterDefaultAllocator();
		Factory::sInstance = new Factory();
		RegisterTypes();

		//	Every convex pair through sCollideConvexVsConvex, triangles included (see the top)
		ConvexShape::sRegister();

		sReference = new Reference();
		sReference->mPhysicsSystem.Init(64, 0, 64, 64, sReference->mBroadPhaseLayerInterface, sReference->mObjectVsBroadPhaseLayerFilter,
										sReference->mObjectLayerPairFilter);
		sReference->mPhysicsSystem.SetContactListener(&sReference->mListener);
		return 1;
	}

	void* jolt_contact_reference_create_shape(const JoltShapeDesc* inDesc)
	{
		ShapeSettings::ShapeResult result;
		switch (inDesc->type)
		{
			case 0:
			{
				Array<Vec3> points;
				for (int i = 0; i < inDesc->numPoints; ++i)
					points.push_back(Vec3(inDesc->points[3 * i], inDesc->points[3 * i + 1], inDesc->points[3 * i + 2]));
				result = ConvexHullShapeSettings(points, inDesc->convexRadius).Create();
				break;
			}
			case 1:
				result = SphereShapeSettings(inDesc->radius).Create();
				break;
			case 2:
				result = BoxShapeSettings(Vec3(inDesc->halfExtent[0], inDesc->halfExtent[1], inDesc->halfExtent[2]), inDesc->convexRadius).Create();
				break;
			case 3:
				result = CapsuleShapeSettings(inDesc->halfHeight, inDesc->radius).Create();
				break;
			case 4:
				result = TaperedCapsuleShapeSettings(inDesc->halfHeight, inDesc->topRadius, inDesc->bottomRadius).Create();
				break;
			case 5:
				result = CylinderShapeSettings(inDesc->halfHeight, inDesc->radius, inDesc->convexRadius).Create();
				break;
			case 6:
				result = TaperedCylinderShapeSettings(inDesc->halfHeight, inDesc->topRadius, inDesc->bottomRadius, inDesc->convexRadius).Create();
				break;
			case 7:
			{
				const float* v = inDesc->vertices;
				result = TriangleShapeSettings(Vec3(v[0], v[1], v[2]), Vec3(v[3], v[4], v[5]), Vec3(v[6], v[7], v[8]), inDesc->convexRadius).Create();
				break;
			}
			default:
				return nullptr;
		}
		if (result.HasError()) return nullptr;
		Shape* shape = const_cast<Shape*>(result.Get().GetPtr());
		shape->AddRef();
		return shape;
	}

	void jolt_contact_reference_release_shape(void* inShape)
	{
		if (inShape != nullptr) static_cast<Shape*>(inShape)->Release();
	}

	void jolt_contact_reference_shape_info(void* inShape, JoltShapeInfo* outInfo, float* outPoints, float* outPlanes, int* outFaceFirst,
										   int* outFaceCount, int* outIndices)
	{
		const Shape* shape = static_cast<const Shape*>(inShape);
		storeVec3(shape->GetCenterOfMass(), outInfo->centerOfMass);
		outInfo->subType = int(shape->GetSubType());
		outInfo->convexRadius = 0.0f;
		outInfo->numPoints = outInfo->numFaces = outInfo->numIndices = 0;
		if (shape->GetSubType() != EShapeSubType::ConvexHull) return;

		const ConvexHullShape* hull = static_cast<const ConvexHullShape*>(shape);
		outInfo->convexRadius = hull->GetConvexRadius();
		outInfo->numPoints = int(hull->GetNumPoints());
		outInfo->numFaces = int(hull->GetNumFaces());
		int num_indices = 0;
		for (uint f = 0; f < hull->GetNumFaces(); ++f)
		{
			uint vertices[256];
			uint n = hull->GetFaceVertices(f, 256, vertices);
			if (outFaceFirst != nullptr)
			{
				outFaceFirst[f] = num_indices;
				outFaceCount[f] = int(n);
				for (uint k = 0; k < n; ++k) outIndices[num_indices + int(k)] = int(vertices[k]);
				const Plane& plane = hull->GetPlanes()[f];
				storeVec3(plane.GetNormal(), outPlanes + 4 * f);
				outPlanes[4 * f + 3] = plane.GetConstant();
			}
			num_indices += int(n);
		}
		outInfo->numIndices = num_indices;
		if (outPoints != nullptr)
			for (uint i = 0; i < hull->GetNumPoints(); ++i)
			{
				storeVec3(hull->GetPoint(i), outPoints + 4 * i);
				outPoints[4 * i + 3] = 0.0f;
			}
	}

	void jolt_contact_reference_collide(void* inShapeA, const float* inComA, void* inShapeB, const float* inComB, JoltContact* outContact)
	{
		Reference& r = *sReference;
		BodyInterface& bodies = r.mPhysicsSystem.GetBodyInterface();
		PhysicsSettings settings = r.mPhysicsSystem.GetPhysicsSettings();
		settings.mUseBodyPairContactCache = false;	//	(each pair is new)
		r.mPhysicsSystem.SetPhysicsSettings(settings);

		BodyID a = createBody(0, static_cast<const Shape*>(inShapeA), inComA, EMotionType::Dynamic, Layers::MOVING);
		BodyID b = createBody(1, static_cast<const Shape*>(inShapeB), inComB, EMotionType::Static, Layers::NON_MOVING);
		{
			BodyLockRead lock_a(r.mPhysicsSystem.GetBodyLockInterface(), a);
			storePose(lock_a.GetBody(), outContact->comA);
		}
		{
			BodyLockRead lock_b(r.mPhysicsSystem.GetBodyLockInterface(), b);
			storePose(lock_b.GetBody(), outContact->comB);
		}

		r.mListener.mNumManifolds = 0;
		r.mPhysicsSystem.Update(1.0f / 60.0f, 1, &r.mTempAllocator, &r.mJobSystem);

		outContact->numManifolds = r.mListener.mNumManifolds;
		outContact->numPoints = 0;
		outContact->body1IsA = 0;
		if (r.mListener.mNumManifolds > 0)
		{
			const ContactManifold& m = r.mListener.mManifold;
			outContact->body1IsA = r.mListener.mBody1 == a;
			outContact->numPoints = int(m.mRelativeContactPointsOn1.size());
			storeVec3(m.mWorldSpaceNormal, outContact->normal);
			outContact->depth = m.mPenetrationDepth;
			for (int i = 0; i < outContact->numPoints && i < 4; ++i)
			{
				storeVec3(Vec3(m.GetWorldSpaceContactPointOn1(uint(i))), outContact->pointsOnA[i]);
				storeVec3(Vec3(m.GetWorldSpaceContactPointOn2(uint(i))), outContact->pointsOnB[i]);
			}
		}

		bodies.RemoveBody(a);
		bodies.RemoveBody(b);
		bodies.DestroyBody(a);
		bodies.DestroyBody(b);
	}

	void jolt_contact_reference_collide_shape(void* inShapeA, const float* inComA, void* inShapeB, const float* inComB,
											  JoltCollideShapeResult* outResult)
	{
		const PhysicsSettings& physics_settings = sReference->mPhysicsSystem.GetPhysicsSettings();

		//	PhysicsSystem::ProcessBodyPair: create the query settings
		CollideShapeSettings settings;
		settings.mCollectFacesMode = ECollectFacesMode::CollectFaces;
		settings.mActiveEdgeMode = physics_settings.mCheckActiveEdges ? EActiveEdgeMode::CollideOnlyWithActive : EActiveEdgeMode::CollideWithAll;
		settings.mMaxSeparationDistance = physics_settings.mSpeculativeContactDistance;

		//	Get transforms relative to body1
		RVec3 offset(inComA[0], inComA[1], inComA[2]);
		Mat44 transform1 = Mat44::sRotation(Quat(inComA[3], inComA[4], inComA[5], inComA[6]));
		Mat44 transform2 = RMat44::sRotationTranslation(Quat(inComB[3], inComB[4], inComB[5], inComB[6]), RVec3(inComB[0], inComB[1], inComB[2]))
							   .PostTranslated(-offset)
							   .ToMat44();

		AllHitCollisionCollector<CollideShapeCollector> collector;
		SubShapeIDCreator part1, part2;
		CollisionDispatch::sCollideShapeVsShape(static_cast<const Shape*>(inShapeA), static_cast<const Shape*>(inShapeB), Vec3::sOne(),
												Vec3::sOne(), transform1, transform2, part1, part2, settings, collector);

		outResult->numHits = int(collector.mHits.size());
		outResult->numFace1 = outResult->numFace2 = 0;
		if (collector.mHits.empty()) return;
		const CollideShapeResult& hit = collector.mHits[0];
		storeVec3(hit.mContactPointOn1, outResult->point1);
		storeVec3(hit.mContactPointOn2, outResult->point2);
		storeVec3(hit.mPenetrationAxis, outResult->axis);
		outResult->depth = hit.mPenetrationDepth;
		outResult->numFace1 = int(hit.mShape1Face.size());
		outResult->numFace2 = int(hit.mShape2Face.size());
		for (int i = 0; i < outResult->numFace1; ++i) storeVec3(hit.mShape1Face[i], outResult->face1[i]);
		for (int i = 0; i < outResult->numFace2; ++i) storeVec3(hit.mShape2Face[i], outResult->face2[i]);
	}

	int jolt_contact_reference_assert_failures() { return sAssertFailures; }
}
