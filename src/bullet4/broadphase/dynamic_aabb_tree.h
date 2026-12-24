// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
Bullet 4 — Native CPU Dynamic AABB BVH Tree.

Combines ideas from:
  - Bullet 3 (btDbvtBroadphase): two-tree static/dynamic broadphase separation.
  - Box3D (b3DynamicTree): 32-byte nodes stored in contiguous sibling pairs (one 64-byte
    cache line per pair), DFS array layout, backwards linear refit, partial rebuild of
    dirty subtrees, and linear-time O(N) cross-subtree self/cross collision.
  - Parallel deterministic top-down rebuild: pre-computes exact DFS offsets per subtree
    from leaf/weight counts so 1T and MT builds produce bit-identical trees.

Zero STL, zero RTTI, zero exceptions; all allocations route through b4_Array / b4_AlignedAlloc.
*/
#ifndef B4_DYNAMIC_AABB_TREE_H
#define B4_DYNAMIC_AABB_TREE_H

#include "bullet4/broadphase/kernels/sap_kernels_cuda.h"
#include "bullet4/broadphase/sap_aabb_cuda.h"
#include "bullet4/common/array.h"
#include "bullet4/shared/cuda_math.h"

#include <cstdint>

/// 32-byte BVH node. Siblings are allocated in contiguous even/odd pairs [p, p + 1]
/// so both children of an internal node share a single 64-byte cache line.
struct alignas(16) b4_DbvhNode
{
	float min[3];
	uint32_t flagIndex;  // bit 31: LEAF, bit 30: MOVED, bits 0..29: leftChild (internal) or proxyId (leaf)
	float max[3];
	int32_t userData;  // leaf: caller userData (e.g. body ID); internal: descendant node count (even)
};
static_assert(sizeof(b4_DbvhNode) == 32, "b4_DbvhNode must be 32 bytes");

struct b4_DbvhProxy
{
	int32_t node;      // index into m_nodes, or -1 if free
	int32_t userData;  // caller userData (e.g. body ID)
	int32_t next;      // free-list link
};

class b4_DynamicAabbTree
{
public:
	static constexpr uint32_t kLeafBit = 1u << 31;
	static constexpr uint32_t kMovedBit = 1u << 30;
	static constexpr uint32_t kIndexMask = 0x3fffffffu;
	static constexpr uint32_t kEmptyNode = kLeafBit | kIndexMask;
	static constexpr int32_t kRootNode = 0;

	explicit b4_DynamicAabbTree(int initialCapacity = 16);
	~b4_DynamicAabbTree() = default;

	void reset(int initialCapacity = 16);

	/// Insert a new proxy and return its stable proxyId.
	int createProxy(const float aabbMin[3], const float aabbMax[3], int userData);
	/// Remove a proxy by proxyId.
	void destroyProxy(int proxyId);

	/// Update a single proxy's AABB. Returns true if the AABB changed (and marks ancestors moved).
	bool updateProxy(int proxyId, const float aabbMin[3], const float aabbMax[3]);

	/// Batch-update all proxies in [0, count) from `allAabbs[aabbIndices[i]]` (parallel on multi-core CPU).
	/// Returns the number of proxies whose AABB actually changed.
	int updateFromAabbs(const b4_SapAabbCUDA* allAabbs, const int* aabbIndices, const int* proxyIds, int count);

	/// Refit all dirty internal nodes bottom-up (single cache-linear backwards scan when DFS-ordered).
	void refit();

	/// Rebuild dirty subtrees (or the entire tree when `fullBuild` is true) into DFS order,
	/// clearing all MOVED bits. Top-level splits run in parallel deterministically for large trees.
	int rebuild(bool fullBuild = false);

	/// Clear all MOVED bits without rebuilding.
	void clearMoved();

	/// Find all overlapping pairs inside this tree via linear-time parallel cross-subtree traversal.
	/// When `movedOnly` is true, only pairs involving at least one MOVED node are emitted.
	/// Emits at most `maxPairs` pairs into `outPairs` and returns the total (unclamped) pair count.
	int findSelfPairs(b4_cuInt4* outPairs, int maxPairs, bool movedOnly = false,
					  b4_cuda::SapPairFilter filter = {}) const;

	/// Find all overlapping pairs between two trees (e.g. dynamic vs static, or bipartite A vs B)
	/// via BFS-seeded parallel cross-subtree traversal. Returns total (unclamped) pair count.
	static int findCrossPairs(const b4_DynamicAabbTree& treeA, const b4_DynamicAabbTree& treeB, b4_cuInt4* outPairs,
							  int maxPairs, bool movedOnly = false, b4_cuda::SapPairFilter filter = {});

	/// Query all leaves overlapping `queryMin..queryMax`. Callback returns false to early-out.
	using QueryCallback = bool (*)(int proxyId, int userData, void* ctx);
	void queryAabb(const float queryMin[3], const float queryMax[3], QueryCallback cb, void* ctx) const;

	/// Raycast query (origin + t * dir, t in [0, maxT]). Callback returns updated maxT (<= 0 stops).
	using RayCallback = float (*)(int proxyId, int userData, void* ctx);
	void rayCast(const float origin[3], const float dir[3], float maxT, RayCallback cb, void* ctx) const;

	int getProxyCount() const { return m_proxyCount; }
	int getNodeEnd() const { return m_nodeEnd; }
	bool isDfsOrdered() const { return m_dfsOrdered; }
	bool hasMoved() const { return m_proxyCount > 0 && (m_anyLeafMoved || ((m_nodes[kRootNode].flagIndex & kMovedBit) != 0)); }
	bool needsRebuild(float areaRatioThreshold = 1.10f) const;
	const b4_DbvhNode* getNodes() const { return m_nodes.data(); }

	/// Validate tree invariants (for tests/debugging).
	bool validate() const;

private:
	int allocateSiblingPair();
	void freeSiblingPair(int pair);
	int allocateProxy();
	void refitUnorderedRecursive(int nodeIdx);

	b4_Array<b4_DbvhNode> m_nodes;
	b4_Array<int32_t> m_parents;
	b4_Array<b4_DbvhProxy> m_proxies;
	int m_nodeEnd = 2;
	int m_pairFreeList = -1;
	int m_proxyFreeList = -1;
	int m_proxyCount = 0;
	double m_builtInternalArea = 0.0;
	double m_curInternalArea = 0.0;
	bool m_dfsOrdered = true;
	bool m_anyLeafMoved = false;

	// Persistent scratch buffers reused across rebuilds / parallel queries (zero per-step heap churn).
	b4_Array<b4_DbvhNode> m_swapNodes;
	b4_Array<int32_t> m_swapParents;
	b4_Array<b4_DbvhNode> m_buildItems;
	b4_Array<int32_t> m_buildIndices;
	b4_Array<float> m_buildCentroids;  // 3 floats per build item
	mutable b4_Array<int32_t> m_siblings;
	mutable b4_Array<b4_Array<b4_cuInt4>> m_chunkPairs;
};

#endif  // B4_DYNAMIC_AABB_TREE_H
