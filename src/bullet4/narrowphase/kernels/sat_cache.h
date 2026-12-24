// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
A separating axis cache per hull pair, as Box3D's b3SATCache (box3d/src/convex_manifold.c, b3CollideHulls).

A pair's separating axis test (SAT) keeps the axis it chose: a face of A or of B, an edge pair (by the Gauss map's
edge records, sat_gauss_map.h), or any unit axis (edge directions without records; or another method's, such as
GJK's). It also keeps the separation along that axis. The next step tests that axis alone first:
  - apart by more than the speculative distance: the pair is done, with no contact;
  - else, a separation within the slop (B4_SAT_CACHE_SLOP, Box3D's linear slop) of last step's: the axis is taken
    without the full test. When its clip then finds no points, the entry is dropped, so the next step runs the full
    test (Box3D takes a cached feature only when the contact it builds touches);
  - otherwise: the full test, whose axis replaces the entry.

Two tables, open addressing with linear probing, keyed by the pair's bodies in canonical order (the lower index
first). An entry's A and B follow that order, so a pair listed the other way round swaps its faces and edges, and its
axis is kept in the first body's frame. The previous step's table is read and this step's is written. Each is a power
of two at least twice the pairs it holds, and a probe runs to an empty slot, so which pairs are found never depends on
the order they were written in (inserts that find no room are counted: overflow). Keys and entries are separate
arrays, so a clear touches the keys only.
  - GPU: one buffer of two halves, the half written this step picked by a parity word on the device (the step's
    CUDA graph fixes the pointers), cleared and flipped by small kernels at the start of the step.
  - CPU: two tables sized to each step's pairs (growing geometrically), swapped on the host.
*/
#ifndef B4_SAT_CACHE_H
#define B4_SAT_CACHE_H

#include "bullet4/shared/quat.h"

//	A free slot's key
#define B4_SAT_CACHE_EMPTY 0xFFFFFFFFFFFFFFFFull
//	Box3D's B3_LINEAR_SLOP: how far a cached axis' separation may move from one step to the next and still be taken
#define B4_SAT_CACHE_SLOP 0.005f

enum b4_CuSatAxisType
{
	B4_SAT_AXIS_NONE = 0,
	//	indexA: a face of A
	B4_SAT_AXIS_FACE_A = 1,
	//	indexB: a face of B
	B4_SAT_AXIS_FACE_B = 2,
	//	indexA, indexB: an edge record of A and one of B (sat_gauss_map.h)
	B4_SAT_AXIS_EDGES = 3,
	//	normal only: a unit axis
	B4_SAT_AXIS_NORMAL = 4,
};

struct b4_cuSatCacheEntry
{
	unsigned char type;  //	b4_CuSatAxisType
	unsigned char hit;   //	taken from the previous step's entry, not found by the full test
	unsigned short indexA, indexB;
	unsigned short pad;
	float separation;  //	along the axis: negative for an overlap
	float normal[3];   //	the axis, in the first body's frame (every type)
	int shapeA, shapeB;  //	the hulls (convex shape indices) it was found for: another body in a slot, or another
						 //	shape, does not take it
};

//	The tables as the kernels see them (by value)
struct b4_cuSatCache
{
	unsigned long long* keys;     //	this step's table (GPU: both halves, see parity)
	b4_cuSatCacheEntry* entries;
	int capacity;                 //	of this step's table (GPU: of each half), a power of two; 0: the cache is off
	const int* parity;            //	GPU: this step's table is the half (*parity & 1), the previous one the other
	const unsigned long long* prevKeys;  //	CPU: the previous step's table
	const b4_cuSatCacheEntry* prevEntries;
	int prevCapacity;
	int* overflow;  //	inserts that found no room
	float slop;
};

//	One step's tables, resolved
struct b4_cuSatCacheTables
{
	const unsigned long long* prevKeys;
	const b4_cuSatCacheEntry* prevEntries;
	int prevCapacity;
	unsigned long long* nextKeys;
	b4_cuSatCacheEntry* nextEntries;
	int nextCapacity;
};

B4_CUDA_DEV b4_cuSatCacheTables b4_cuSatCacheResolve(const b4_cuSatCache& c)
{
	b4_cuSatCacheTables t;
	if (c.parity)
	{
		const int next = *c.parity & 1;
		t.nextKeys = c.keys + (size_t)c.capacity * next;
		t.nextEntries = c.entries + (size_t)c.capacity * next;
		t.prevKeys = c.keys + (size_t)c.capacity * (1 - next);
		t.prevEntries = c.entries + (size_t)c.capacity * (1 - next);
		t.nextCapacity = t.prevCapacity = c.capacity;
	}
	else
	{
		t.nextKeys = c.keys;
		t.nextEntries = c.entries;
		t.nextCapacity = c.capacity;
		t.prevKeys = c.prevKeys;
		t.prevEntries = c.prevEntries;
		t.prevCapacity = c.prevKeys ? c.prevCapacity : 0;
	}
	return t;
}

//	A pair's key: its bodies in canonical order (*swapped: bodyA is the second)
B4_CUDA_DEV unsigned long long b4_cuSatCacheKey(int bodyA, int bodyB, bool* swapped)
{
	*swapped = bodyA > bodyB;
	const unsigned int lo = (unsigned int)(*swapped ? bodyB : bodyA), hi = (unsigned int)(*swapped ? bodyA : bodyB);
	return ((unsigned long long)lo << 32) | hi;
}

B4_CUDA_DEV unsigned int b4_cuSatCacheHash(unsigned long long key)
{
	//	splitmix64's finalizer
	key ^= key >> 30;
	key *= 0xbf58476d1ce4e5b9ull;
	key ^= key >> 27;
	key *= 0x94d049bb133111ebull;
	key ^= key >> 31;
	return (unsigned int)key;
}

//	The entry of key in a table, or null
B4_CUDA_DEV const b4_cuSatCacheEntry* b4_cuSatCacheFind(const unsigned long long* keys,
														  const b4_cuSatCacheEntry* entries, int capacity,
														  unsigned long long key)
{
	if (capacity <= 0)
		return nullptr;
	const unsigned int mask = (unsigned int)capacity - 1u;
	unsigned int slot = b4_cuSatCacheHash(key) & mask;
	for (int probe = 0; probe < capacity; ++probe, slot = (slot + 1u) & mask)
	{
		const unsigned long long k = keys[slot];
		if (k == key)
			return &entries[slot];
		if (k == B4_SAT_CACHE_EMPTY)
			return nullptr;
	}
	return nullptr;
}

#if defined(__CUDACC__) || defined(B4_CPU)
//	Writes key's entry into a table (each key once a step); counts it in *overflow when there is no room. (Kernels
//	and the CPU engine only: the atomics.)
B4_CUDA_DEV void b4_cuSatCacheInsert(unsigned long long* keys, b4_cuSatCacheEntry* entries, int capacity,
									 unsigned long long key, const b4_cuSatCacheEntry& entry, int* overflow)
{
	if (capacity <= 0)
		return;
	const unsigned int mask = (unsigned int)capacity - 1u;
	unsigned int slot = b4_cuSatCacheHash(key) & mask;
	for (int probe = 0; probe < capacity; ++probe, slot = (slot + 1u) & mask)
	{
		const unsigned long long k = keys[slot];
		if (k != B4_SAT_CACHE_EMPTY && k != key)
			continue;
		const unsigned long long was = k == key ? k : atomicCAS(&keys[slot], B4_SAT_CACHE_EMPTY, key);
		if (was == B4_SAT_CACHE_EMPTY || was == key)
		{
			entries[slot] = entry;
			return;
		}
	}
	if (overflow)
		atomicAdd(overflow, 1);
}
#endif

//	An entry as the pair (bodyA, bodyB) of hulls shapeA, shapeB reads it: false when it was found for other
//	hulls; else *p with A and B in the pair's order (the axis stays in the first body's frame: *axisInB when that is
//	the pair's B)
B4_CUDA_DEV bool b4_cuSatCacheForPair(const b4_cuSatCacheEntry& e, bool swapped, int shapeA, int shapeB,
									  b4_cuSatCacheEntry* p, bool* axisInB)
{
	if (e.shapeA != (swapped ? shapeB : shapeA) || e.shapeB != (swapped ? shapeA : shapeB))
		return false;
	*axisInB = swapped;
	*p = e;
	if (swapped)
	{
		p->indexA = e.indexB;
		p->indexB = e.indexA;
		p->shapeA = shapeA;
		p->shapeB = shapeB;
		if (e.type == B4_SAT_AXIS_FACE_A)
			p->type = B4_SAT_AXIS_FACE_B;
		else if (e.type == B4_SAT_AXIS_FACE_B)
			p->type = B4_SAT_AXIS_FACE_A;
	}
	return true;
}

//	The entry of a pair's axis (type, indices and hulls in the pair's order; axis in world space, either sign),
//	canonical
B4_CUDA_DEV b4_cuSatCacheEntry b4_cuSatCacheMake(int type, int indexA, int indexB, float separation,
												 b4_cuFloat4 worldAxis, b4_cuQuat ornA, b4_cuQuat ornB, bool swapped,
												 bool hit, int shapeA, int shapeB)
{
	b4_cuSatCacheEntry e;
	e.shapeA = swapped ? shapeB : shapeA;
	e.shapeB = swapped ? shapeA : shapeB;
	e.type = (unsigned char)type;
	e.hit = hit ? 1 : 0;
	e.pad = 0;
	e.indexA = (unsigned short)(swapped ? indexB : indexA);
	e.indexB = (unsigned short)(swapped ? indexA : indexB);
	if (swapped && type == B4_SAT_AXIS_FACE_A)
		e.type = B4_SAT_AXIS_FACE_B;
	else if (swapped && type == B4_SAT_AXIS_FACE_B)
		e.type = B4_SAT_AXIS_FACE_A;
	e.separation = separation;
	worldAxis.w = 0.f;
	const b4_cuFloat4 local = b4_cuQuatRotate(b4_cuQuatInvert(swapped ? ornB : ornA), worldAxis);
	e.normal[0] = local.x;
	e.normal[1] = local.y;
	e.normal[2] = local.z;
	return e;
}

//	An entry's axis in world space (axisInB: from b4_cuSatCacheForPair)
B4_CUDA_DEV b4_cuFloat4 b4_cuSatCacheAxis(const b4_cuSatCacheEntry& e, bool axisInB, b4_cuQuat ornA, b4_cuQuat ornB)
{
	return b4_cuQuatRotate(axisInB ? ornB : ornA, b4_cuMakeFloat4(e.normal[0], e.normal[1], e.normal[2], 0.f));
}

#endif  //B4_SAT_CACHE_H
