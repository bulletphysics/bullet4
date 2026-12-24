// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Optional SDF narrowphase. Emits the existing b4_Contact4 ABI; no solver changes.
#ifndef B4_SDF_COLLISION_CUDA_H
#define B4_SDF_COLLISION_CUDA_H
#include "bullet4/common/span.h"
#include <cstddef>
#include <cuda_runtime_api.h>

struct b4_SdfSettings {
    int lanesPerPair = 0; // 0: smallest tile covering seeds; otherwise a power of two <=32
    int iterations = 50;
    int seeds = 5; // four temporal seeds plus one exploration seed
    int contacts = 4; // points kept per pair (the temporal manifold) and published as contacts, at most 32
    // overlap depth: da + db (exact distance fields), or twice the shallower of the two (fields that are not
    // distances away from their surfaces, such as grids of thin walls)
    bool shallowOverlap = false;
    // BOLT-NUT pairs: contacts sampled on the nut's surface in seeds / 4 sectors around its axis (a seed's lane each for
    // a sector and one kind of surface: the two thread flanks, the teeth's crests, the end faces) instead of the
    // search; needs seeds >= 4 (32: 8 sectors)
    bool threadContacts = false;
    // Pairs with a capsule (a CAPSULE shape, or a compound of one): contacts from the capsule's segment in the other
    // shape's field (its ends, and the minima of the distance along it, refined) instead of the search: exact for
    // distance fields, deterministic, and two points where a capsule lies along a surface.
    bool capsuleContacts = true;
    // Pairs with a sphere (a SPHERE shape, or a compound of one) against any shape but a capsule: one contact from the
    // sphere's centre projected onto the other shape's surface (along the field's gradient, then corrected by the
    // field and gradient there) instead of the search. Exact for distance fields and deterministic; a grid is read
    // near its surface, within its band, where the centre may be outside it. Off by default.
    bool sphereContacts = false;
    bool stochasticSampling = true; // false: deterministic low-discrepancy exploration
    float cacheReplacementThreshold = .01f; // distance bias favoring cached search points
    float tolerance = .01f;
    float epsilon = .1f;
    float alpha = .01f;
    float margin = .05f;
    // Optional total collision skin: offset both anchors by half this distance
    // and subtract it from solver separation. Zero preserves geometric depths.
    float contactOffset = 0.f;
    // Pack a pair's published points into b4_Contact4 manifolds of up to four points whose normals are within this
    // angle [degrees] of the manifold's first (best-ranked) point, which gives the manifold its normal; 0 (the
    // default): every point is a one-point contact of its own. Fewer, fuller manifolds take fewer solver batches (a
    // batch holds one manifold per body) and get the manifold model's friction (at the manifold's centre, plus
    // twist). The search path only: thread_contacts and capsule_contacts publish one-point contacts as before.
    float packAngle = 0.f;
};

class b4_SdfCollisionCUDA {
  public:
    // BOLT, NUT: ISO-like threads (AssembleNIST's thread SDFs), 9 parameters each: bolt pitch, pitch radius, root,
    // crest, thread z0, thread z1, head flat, head top, phase; nut pitch, pitch radius, clearance, minor, major,
    // hex flat, z0, z1, phase (the thread along z, right-handed).
    // TRIANGLE (addTriangles): a triangle whose corners are three bodies' positions, rounded by a radius - a
    // deforming one, such as a cloth's; its field is read from the bodies each step.
    // MESH (addMesh): a static triangle mesh with its BVH, such as a World concave mesh's; a pair with one is searched
    // one candidate triangle at a time.
    enum Kind { SPHERE, BOX, CYLINDER, TORUS, CAPSULE, PLANE, GRID, COMPOUND, BOLT, NUT, TRIANGLE, MESH };
    b4_SdfCollisionCUDA(int maxBodies, int maxPairs, int device);
    ~b4_SdfCollisionCUDA();
    b4_SdfCollisionCUDA(const b4_SdfCollisionCUDA &) = delete;
    b4_SdfCollisionCUDA &operator=(const b4_SdfCollisionCUDA &) = delete;
    int addShape(Kind kind, b4_Span<const float> parameters, b4_Span<const float> bounds,
                 b4_Span<const float> seeds);
    int addGrid(const float *values, const int dimensions[3], const float origin[3], const float spacing[3],
                b4_Span<const float> seeds);
    // Union (minimum distance) of already-registered, non-compound shapes, each
    // placed by a child pose: 7 floats per child, position XYZ then quaternion
    // XYZW, as in the rigid-body compound shape. Bounds and seeds are the
    // children's, transformed.
    int addCompound(b4_Span<const int> children, b4_Span<const float> poses);
    // count TRIANGLE shapes (consecutive; returns the first): triangle i's corners are the positions of bodies
    // vertexBodies[3i .. 3i+2], rounded by radius (the distance to the triangle minus radius), read from the world's
    // bodies (the buffer updateAabbs is given) when the collider runs. The body that uses one (one body a triangle:
    // setBodyShape) can have any pose: its bounds and seeds (the corners and centroid) follow the triangle. Not a
    // compound's child.
    int addTriangles(const int *vertexBodies, int count, float radius);
    // A MESH: numTriangles triangles (9 floats each: three corners in the frame of the body that uses it) rounded by
    // radius (> 0: the distance to a triangle minus radius - a surface, not a solid, so a radius more than the
    // contacts' depths), with their quantized BVH: numNodes 16-byte nodes whose leaves name the triangles by index, as
    // b4_GpuNarrowPhaseCUDA builds a concave mesh's (World.concave_mesh_data gives both), its bounds and quantization.
    // A pair with a mesh is searched once per triangle of the BVH under the other body's box (grown by radius); those
    // pairs count against max_pairs. The mesh body's box stays as given (updateAabbs leaves it). Not a compound's child.
    int addMesh(const float *triangles, int numTriangles, const void *bvhNodes, int numNodes, const float aabbMin[3],
                const float aabbMax[3], const float quantization[3], float radius);
    void setBodyShape(int body, int shape);
    void setSettings(const b4_SdfSettings &settings);
    b4_SdfSettings settings() const;
    // Replaces only XYZ, preserving SAP body metadata in W. Bounds include the skin. Every body needs an SDF shape,
    // unless subset: then bodies without one keep their boxes and compute skips pairs with such a body (so the
    // collider can serve a subset of a world's bodies, with pairs and boxes of the caller's own).
    void updateAabbs(int bodies, const void *bodiesGpu, void *aabbsGpu, cudaStream_t stream, bool subset = false);
    int compute(int pairs, const void *pairsGpu, const void *bodiesGpu, const void *aabbsGpu,
                cudaStream_t stream);
    // No readback: returns reserved contact capacity, with the live count on CUDA.
    int computeDevice(int pairCapacity, const int* pairCountGpu, const void *pairsGpu,
                      const void *bodiesGpu, const void *aabbsGpu, cudaStream_t stream);
    const int* contactCountGpu() const;
    // The margin read from this device float (written on the stream before each use, e.g. by a step's DAT from its
    // bodies' motion: b4_SdfStepCUDA's auto margin) instead of settings().margin; nullptr: settings().margin.
    void setMarginGpu(const float *margin);
    // Room for the contacts of this many pairs (computeDevice grows it to its pairs otherwise - not in a captured step).
    void reserveContacts(int pairs);
    const float *marginGpu() const;
    int pairCapacity() const;
    void evaluate(int shape, int count, const float *xyzHost, float *distanceGradientHost);
    void clearCache();
    void *contacts() const;
    int device() const;
    int maxBodies() const;

  private:
    struct Impl;
    Impl *m;
};
#endif
