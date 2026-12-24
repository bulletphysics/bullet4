// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of b4_OpenCL/Raycast/kernels/rayCastKernels.cl

Concave triangle meshes (static bodies) are hit too, which the original does not do: their own BVH walked along the
ray, the watertight ray-triangle test of NarrowphaseCollision/kernels/b4_RayTriangleCUDA.h. So are planes (from
above: a ray starting below one, inside its solid, does not hit it) and capsules (also as compounds' children; a ray
starting inside one does not hit it).

Note that this .cl file declares its own copies of Body/Collidable/
ConvexPolyhedronCL/b4_cuGpuFace rather than including the shared headers, and its
b4_cuGpuFace has two int fields where the shared one has four. The layouts are
reproduced here exactly as the .cl declares them.
*/
#ifndef B4_RAYCAST_KERNELS_CUDA_H
#define B4_RAYCAST_KERNELS_CUDA_H

#include "bullet4/raycast/kernels/bvh_query_cuda.h"
#include "bullet4/shared/cuda_math.h"
#include "bullet4/shared/query_filter.h"

namespace b4_cuda
{
#define B4_RAYCAST_SHAPE_CONVEX_HULL 3
#define B4_RAYCAST_SHAPE_PLANE 4
#define B4_RAYCAST_SHAPE_CONCAVE_TRIMESH 5
#define B4_RAYCAST_SHAPE_COMPOUND_OF_CONVEX_HULLS 6
#define B4_RAYCAST_SHAPE_SPHERE 7
#define B4_RAYCAST_SHAPE_CAPSULE 8

struct b4_RayInfo
{
	b4_cuFloat4 m_from;
	b4_cuFloat4 m_to;
};

struct b4_RayHit
{
	float m_hitFraction;
	int m_hitResult0;
	int m_hitResult1;
	int m_hitResult2;
	b4_cuFloat4 m_hitPoint;
	b4_cuFloat4 m_hitNormal;
};

struct RayCastBody
{
	b4_cuFloat4 m_pos;
	b4_cuFloat4 m_quat;
	b4_cuFloat4 m_linVel;
	b4_cuFloat4 m_angVel;

	unsigned int m_collidableIdx;
	float m_invMass;
	float m_restituitionCoeff;
	float m_frictionCoeff;
};

struct RayCastCollidable
{
	union
	{
		int m_numChildShapes;
		int m_bvhIndex;
	};
	float m_radius;
	int m_shapeType;
	union
	{
		int m_shapeIndex;
		float m_height;  //	a capsule's: half the length of its segment along local z
	};
};

struct RayCastConvexPolyhedron
{
	b4_cuFloat4 m_localCenter;
	b4_cuFloat4 m_extents;
	b4_cuFloat4 mC;
	b4_cuFloat4 mE;

	float m_radius;
	int m_faceOffset;
	int m_numFaces;
	int m_numVertices;

	int m_vertexOffset;
	int m_uniqueEdgesOffset;
	int m_numUniqueEdges;
	int m_unused;
};

//	Two int fields only, matching this .cl file's local declaration.
struct RayCastGpuFace
{
	b4_cuFloat4 m_plane;
	int m_indexOffset;
	int m_numIndices;
};

//	One child of a compound; matches btGpuChildShape. m_shapeIndex is a collidable index.
struct RayCastChildShape
{
	b4_cuFloat4 m_childPosition;
	b4_cuFloat4 m_childOrientation;
	int m_shapeIndex;
	int m_unused[3];
};

//	A concave mesh's BVH (b4_BvhInfo, b4_QuantizedBvhNode), as the concave midphase uses it.
struct RayCastBvhInfo
{
	b4_cuFloat4 m_aabbMin;
	b4_cuFloat4 m_aabbMax;
	b4_cuFloat4 m_quantization;
	int m_numNodes;
	int m_numSubTrees;
	int m_nodeOffset;
	int m_subTreeOffset;
};

struct RayCastBvhNode
{
	unsigned short m_quantizedAabbMin[3];
	unsigned short m_quantizedAabbMax[3];
	int m_escapeIndexOrTriangleIndex;
};

//	What a ray needs of the world's concave triangle meshes: their BVHs, and their triangles (a mesh is a polyhedron
//	whose faces are its triangles, their corners at indices[face.m_indexOffset ..] into its vertices).
struct RayCastMeshes
{
	const RayCastBvhInfo* bvhInfos;
	const RayCastBvhNode* nodes;
	const b4_cuFloat4* vertices;
	const int* indices;
};

void rayCastKernel(int blocks, int blockSize, int numRays, const b4_RayInfo* rays, b4_RayHit* hitResults,
				   int numBodies, RayCastBody* bodies, RayCastCollidable* collidables,
				   const RayCastGpuFace* faces, const RayCastConvexPolyhedron* convexShapes,
				   cudaStream_t stream = 0);

void findRayRigidPairIndexRanges(int blocks, int blockSize, b4_cuInt2* rayRigidPairs,
								 int* out_firstRayRigidPairIndexPerRay, int* out_numRayRigidPairsPerRay,
								 int numRayRigidPairs, cudaStream_t stream = 0);

//	What the exact tests read of the world, and which bodies a ray may hit.
struct RayCastWorld
{
	const RayCastBody* bodies;
	const RayCastCollidable* collidables;
	const RayCastGpuFace* faces;
	const RayCastConvexPolyhedron* convexShapes;
	const RayCastChildShape* childShapes;  //	(nullptr: compounds are not hit)
	RayCastMeshes meshes;                  //	(nodes nullptr: meshes are not hit)
	const b4_BodyProperties* props;        //	for the filter (nullptr: none set)
	int numProps;
	const int* bodyEnvs;  //	each body's environment, -1 shared (nullptr: none set)
	int numBodyEnvs;
};

//	A batch of rays. Each hit's m_hitResult2 is a body the ray skips (-1: none), as the callers set it up.
struct RayCastQueries
{
	const b4_RayInfo* rays;
	b4_RayHit* hits;
	int numRays;
	const b4_QueryFilter* filters;  //	one per ray, or nullptr: `filter` for all of them
	b4_QueryFilter filter;
	int anyHit;  //	stop a ray at the first hit found (not necessarily the nearest)
};

//	The raycast PLBVH: the small (dynamic) bodies' tree, and the large (static) ones as a tree of their own or a list.
struct RayCastTrees
{
	b4_bvhq::PackedTree small;
	b4_bvhq::PackedTree large;
	b4_bvhq::ListView largeList;
	int largeIsTree;
};

//	The tree's internal nodes 0 .. numInternal-1, packed for walks (b4_bvhq::packNode): 4 float4 each at out, with
//	the union of the collision groups below each child (from props: the bodies' properties, nullptr if none).
//	childGroups and visits: scratch, 2 and 1 per internal node.
void packBvhNodes(const b4_bvhq::TreeView& tree, int numInternal, const b4_BodyProperties* props, int numProps,
				  unsigned* childGroups, int* visits, b4_cuFloat4* out, cudaStream_t stream = 0);

void rayCastPairsKernel(int blocks, int blockSize, const RayCastQueries& queries, const int* firstRayRigidPairIndexPerRay,
						const int* numRayRigidPairsPerRay, const b4_cuInt2* rayRigidPairs, const RayCastWorld& world,
						cudaStream_t stream = 0);

//	Each ray in one pass over the PLBVH, its exact tests where the walk reaches a body (bvh_query_cuda.h): no pair
//	buffer, sort or readback. A CUDA kernel, or on the CPU backend a loop over the rays on its worker threads.
void rayCastFused(const RayCastQueries& queries, const RayCastWorld& world, const RayCastTrees& trees,
				  cudaStream_t stream = 0);

}  // namespace b4_cuda

#endif  //B4_RAYCAST_KERNELS_CUDA_H
