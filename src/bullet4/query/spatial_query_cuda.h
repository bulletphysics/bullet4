// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef B4_QUERY_SPATIAL_QUERY_CUDA_H
#define B4_QUERY_SPATIAL_QUERY_CUDA_H

#include "bullet4/collision/broad_phase/shared/aabb.h"
#include "bullet4/collision/narrow_phase/shared/rigid_body_data.h"
#include "bullet4/common/array.h"
#include "bullet4/shared/body_properties.h"
#include "bullet4/common/quaternion.h"
#include "bullet4/common/vector3.h"

class b4_GpuRigidBodyPipelineCUDA;

/// Optional per-body query filter callback: return false to ignore `bodyIndex` during spatial queries
/// (prevents ignored bodies from occluding closer hits behind them, e.g. PEEL SetSQFlag).
using b4_QueryFilterFn = bool (*)(int bodyIndex, void* userData);

struct b4_ShapeCastHit
{
	int m_bodyIndex = -1;
	int m_triangleIndex = -1;
	float m_fraction = 1.f;
	b4_Vector3 m_point = b4_MakeVector3(0.f, 0.f, 0.f);
	b4_Vector3 m_normal = b4_MakeVector3(0.f, 1.f, 0.f);
};

struct b4_OverlapContact
{
	int m_bodyIndex = -1;
	int m_triangleIndex = -1;
	float m_penetration = 0.f;  // > 0 when overlapping
	b4_Vector3 m_point = b4_MakeVector3(0.f, 0.f, 0.f);
	b4_Vector3 m_normal = b4_MakeVector3(0.f, 1.f, 0.f);  // pushes query shape out of body
};

/// How a b4_SpatialQueryBatch finds the bodies a cast or overlap may touch. Results are identical in every mode.
enum b4_SpatialQueryTreeMode
{
	B4_SQ_TREE_AUTO = 0,    ///< scan until the scans have cost about one BVH build, then build it (default)
	B4_SQ_TREE_ALWAYS = 1,  ///< build the BVH at the first query
	B4_SQ_TREE_NEVER = 2,   ///< test every body's AABB (the reference path)
};

/// The exact test each cast runs per candidate body (query/shape_cast.h). Starting-inside rule, the same for both:
/// a cast that starts with the shapes touching or overlapping hits at fraction 0, with Bullet 4's contact normal and
/// depth point from GJK + EPA (Box3D also reports fraction 0 but without a normal; Jolt by default ignores the
/// back faces of a shape the cast starts in).
enum b4_SpatialQueryCastMethod
{
	B4_SQ_CAST_GJK = 0,     ///< GJK ray cast (b4_cast::b4_shapeCast), falling back to the sweep below at fraction 0
	B4_SQ_CAST_LEGACY = 1,  ///< conservative advancement with a GJK + EPA signed distance per step (the reference)
};

struct b4_SpatialQueryTree;  // host BVH over a batch snapshot's world AABBs (spatial_query_cuda.cpp)

/// Snapshot scope for many queries on one pipeline: while an instance is alive (on the calling thread), every
/// b4_SpatialQuery on `pipeline` reuses one host copy of the bodies, their world AABBs and body properties, taken at
/// construction (or refresh()), instead of reading the world back per query (~70 us per query on CUDA). Create it
/// after stepping / writing bodies and destroy it before the next step; refresh() re-takes the snapshot.
/// Scopes nest (the innermost one for a pipeline wins).
/// Casts and overlaps inside a batch walk a BVH built over the snapshot (binned SAH). Follows Bullet 2's
/// btDbvtBroadphase::rayTest / btCollisionWorld::convexSweepTest: the cast shape's AABB is swept as a ray through node
/// boxes widened by its half extents, nearest child first, cut short at the closest hit so far; overlaps follow
/// btDbvtBroadphase::aabbTest. Optimizations informed by Box3D (b3DynamicTree_BoxCast, b3ShapeCast) and Jolt
/// (QuadTree::CastAABox, GJKClosestPoint::CastShape). A query costs O(log N) instead of O(N); each candidate gets
/// the GJK ray cast of query/shape_cast.h (Bullet 2's btSubsimplexConvexCast lineage).
/// The env var B4_SQ_TREE=auto|always|never sets the initial m_treeMode, and m_castMethod starts at
/// b4_SpatialQuery::getDefaultCastMethod() (env B4_SQ_CAST=gjk|legacy).
class b4_SpatialQueryBatch
{
public:
	explicit b4_SpatialQueryBatch(b4_GpuRigidBodyPipelineCUDA& pipeline);
	~b4_SpatialQueryBatch();
	void refresh();

	b4_GpuRigidBodyPipelineCUDA& m_pipeline;
	b4_Array<b4_RigidBodyData> m_bodies;
	b4_Array<b4_Aabb> m_aabbs;
	b4_Array<b4_BodyProperties> m_props;
	b4_SpatialQueryBatch* m_outer = nullptr;

	int m_treeMode = B4_SQ_TREE_AUTO;  ///< b4_SpatialQueryTreeMode
	int m_castMethod = B4_SQ_CAST_GJK;  ///< b4_SpatialQueryCastMethod for this batch's casts
	int m_queryCount = 0;              ///< casts and overlaps made since the snapshot was taken
	long long m_nodeVisits = 0;        ///< tree nodes visited (statistics)
	long long m_bodyTests = 0;         ///< bodies handed to the exact (GJK) test
	b4_SpatialQueryTree* m_tree = nullptr;

private:
	b4_SpatialQueryBatch(const b4_SpatialQueryBatch&) = delete;
	b4_SpatialQueryBatch& operator=(const b4_SpatialQueryBatch&) = delete;
};

/// Unified exact GJK + conservative-advancement spatial query API over b4_GpuRigidBodyPipelineCUDA
/// (zero-STL, -fno-rtti, -fno-exceptions, CPU & CUDA).
/// Supports spheres, capsules, boxes, arbitrary convex hulls, planes, compounds, and quantized-BVH
/// concave triangle meshes. Honors collision masks, sensors, disabled/deleted bodies, and custom filters.
class b4_SpatialQuery
{
public:
	/// The cast method of casts outside a b4_SpatialQueryBatch, and the initial one of new batches
	/// (b4_SpatialQueryCastMethod; the env var B4_SQ_CAST=gjk|legacy sets it at the first use).
	static void setDefaultCastMethod(int method);
	static int getDefaultCastMethod();

	static int overlapAabb(b4_GpuRigidBodyPipelineCUDA& pipeline, const b4_Vector3& aabbMin,
						   const b4_Vector3& aabbMax, unsigned int collisionMask, b4_Array<int>& outBodies,
						   int ignoreBody = -1, b4_QueryFilterFn filterFn = nullptr, void* filterUser = nullptr);

	static int overlapSphere(b4_GpuRigidBodyPipelineCUDA& pipeline, const b4_Vector3& center, float radius,
							 unsigned int collisionMask, b4_Array<b4_OverlapContact>& outContacts,
							 int ignoreBody = -1, b4_QueryFilterFn filterFn = nullptr, void* filterUser = nullptr);

	static int overlapCapsule(b4_GpuRigidBodyPipelineCUDA& pipeline, const b4_Vector3& p0, const b4_Vector3& p1,
							  float radius, unsigned int collisionMask, b4_Array<b4_OverlapContact>& outContacts,
							  int ignoreBody = -1, b4_QueryFilterFn filterFn = nullptr, void* filterUser = nullptr);

	static int overlapBox(b4_GpuRigidBodyPipelineCUDA& pipeline, const b4_Vector3& center,
						  const b4_Quaternion& orientation, const b4_Vector3& halfExtents, unsigned int collisionMask,
						  b4_Array<b4_OverlapContact>& outContacts, int ignoreBody = -1,
						  b4_QueryFilterFn filterFn = nullptr, void* filterUser = nullptr);

	static int overlapConvex(b4_GpuRigidBodyPipelineCUDA& pipeline, const b4_Vector3* localVertices, int numVertices,
							 const b4_Vector3& position, const b4_Quaternion& orientation, unsigned int collisionMask,
							 b4_Array<b4_OverlapContact>& outContacts, int ignoreBody = -1,
							 b4_QueryFilterFn filterFn = nullptr, void* filterUser = nullptr);

	static bool castSphere(b4_GpuRigidBodyPipelineCUDA& pipeline, const b4_Vector3& origin,
						   const b4_Vector3& displacement, float radius, unsigned int collisionMask,
						   b4_ShapeCastHit& outHit, int ignoreBody = -1, b4_QueryFilterFn filterFn = nullptr,
						   void* filterUser = nullptr);

	static bool castCapsule(b4_GpuRigidBodyPipelineCUDA& pipeline, const b4_Vector3& p0, const b4_Vector3& p1,
							const b4_Vector3& displacement, float radius, unsigned int collisionMask,
							b4_ShapeCastHit& outHit, int ignoreBody = -1, b4_QueryFilterFn filterFn = nullptr,
							void* filterUser = nullptr);

	static bool castBox(b4_GpuRigidBodyPipelineCUDA& pipeline, const b4_Vector3& center,
						const b4_Quaternion& orientation, const b4_Vector3& halfExtents,
						const b4_Vector3& displacement, unsigned int collisionMask, b4_ShapeCastHit& outHit,
						int ignoreBody = -1, b4_QueryFilterFn filterFn = nullptr, void* filterUser = nullptr);

	static bool castConvex(b4_GpuRigidBodyPipelineCUDA& pipeline, const b4_Vector3* localVertices, int numVertices,
						   const b4_Vector3& position, const b4_Quaternion& orientation,
						   const b4_Vector3& displacement, unsigned int collisionMask, b4_ShapeCastHit& outHit,
						   int ignoreBody = -1, b4_QueryFilterFn filterFn = nullptr, void* filterUser = nullptr);

	/// Direct midphase quantized-BVH query: returns indices of triangles on concave mesh body `bodyIndex`
	/// whose AABBs overlap `[aabbMin, aabbMax]` in world space.
	static int overlapMeshTriangles(b4_GpuRigidBodyPipelineCUDA& pipeline, int bodyIndex, const b4_Vector3& aabbMin,
									const b4_Vector3& aabbMax, b4_Array<int>& outTriangleIndices);
};

#endif  // B4_QUERY_SPATIAL_QUERY_CUDA_H
