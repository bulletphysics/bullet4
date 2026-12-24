/*
Bullet Continuous Collision Detection and Physics Library
Copyright (c) 2003-2013 Erwin Coumans  http://bulletphysics.org

This software is provided 'as-is', without any express or implied warranty.
In no event will the authors be held liable for any damages arising from the use of this software.
Permission is granted to anyone to use this software for any purpose,
including commercial applications, and to alter it and redistribute it freely,
subject to the following restrictions:

1. The origin of this software must not be misrepresented; you must not claim that you wrote the original software. If you use this software in a product, an acknowledgment in the product documentation would be appreciated but is not required.
2. Altered source versions must be plainly marked as such, and must not be misrepresented as being the original software.
3. This notice may not be removed or altered from any source distribution.
*/
///b4_DynamicBvh implementation by Nathanael Presson

#ifndef B4_DYNAMIC_BOUNDING_VOLUME_TREE_H
#define B4_DYNAMIC_BOUNDING_VOLUME_TREE_H

#include "bullet4/common/aligned_object_array.h"
#include "bullet4/common/vector3.h"
#include "bullet4/common/transform.h"
#include "bullet4/geometry/aabb_util.h"

//
// Compile time configuration
//

// Implementation profiles
#define B4_DBVT_IMPL_GENERIC 0  // Generic implementation
#define B4_DBVT_IMPL_SSE 1      // SSE

// Template implementation of ICollide
#ifdef _WIN32
#if (defined(_MSC_VER) && _MSC_VER >= 1400)
#define B4_DBVT_USE_TEMPLATE 1
#else
#define B4_DBVT_USE_TEMPLATE 0
#endif
#else
#define B4_DBVT_USE_TEMPLATE 0
#endif

// Use only intrinsics instead of inline asm
#define B4_DBVT_USE_INTRINSIC_SSE 1

// Using memmov for collideOCL
#define B4_DBVT_USE_MEMMOVE 1

// Enable benchmarking code
#define B4_DBVT_ENABLE_BENCHMARK 0

// Inlining
#define B4_DBVT_INLINE B4_FORCE_INLINE

// Specific methods implementation

//SSE gives errors on a MSVC 7.1
#if defined(B4_USE_SSE)  //&& defined (_WIN32)
#define B4_DBVT_SELECT_IMPL B4_DBVT_IMPL_SSE
#define B4_DBVT_MERGE_IMPL B4_DBVT_IMPL_SSE
#define B4_DBVT_INT0_IMPL B4_DBVT_IMPL_SSE
#else
#define B4_DBVT_SELECT_IMPL B4_DBVT_IMPL_GENERIC
#define B4_DBVT_MERGE_IMPL B4_DBVT_IMPL_GENERIC
#define B4_DBVT_INT0_IMPL B4_DBVT_IMPL_GENERIC
#endif

#if (B4_DBVT_SELECT_IMPL == B4_DBVT_IMPL_SSE) || \
	(B4_DBVT_MERGE_IMPL == B4_DBVT_IMPL_SSE) ||  \
	(B4_DBVT_INT0_IMPL == B4_DBVT_IMPL_SSE)
#include <emmintrin.h>
#endif

//
// Auto config and checks
//

#if B4_DBVT_USE_TEMPLATE
#define B4_DBVT_VIRTUAL
#define B4_DBVT_VIRTUAL_DTOR(a)
#define B4_DBVT_PREFIX template <typename T>
#define B4_DBVT_IPOLICY T& policy
#define B4_DBVT_CHECKTYPE                        \
	static const ICollide& typechecker = *(T*)1; \
	(void)typechecker;
#else
#define B4_DBVT_VIRTUAL_DTOR(a) \
	virtual ~a() {}
#define B4_DBVT_VIRTUAL virtual
#define B4_DBVT_PREFIX
#define B4_DBVT_IPOLICY ICollide& policy
#define B4_DBVT_CHECKTYPE
#endif

#if B4_DBVT_USE_MEMMOVE
#if !defined(__CELLOS_LV2__) && !defined(__MWERKS__)
#include <memory.h>
#endif
#include <string.h>
#endif

#ifndef B4_DBVT_USE_TEMPLATE
#error "B4_DBVT_USE_TEMPLATE undefined"
#endif

#ifndef B4_DBVT_USE_MEMMOVE
#error "B4_DBVT_USE_MEMMOVE undefined"
#endif

#ifndef B4_DBVT_ENABLE_BENCHMARK
#error "B4_DBVT_ENABLE_BENCHMARK undefined"
#endif

#ifndef B4_DBVT_SELECT_IMPL
#error "B4_DBVT_SELECT_IMPL undefined"
#endif

#ifndef B4_DBVT_MERGE_IMPL
#error "B4_DBVT_MERGE_IMPL undefined"
#endif

#ifndef B4_DBVT_INT0_IMPL
#error "B4_DBVT_INT0_IMPL undefined"
#endif

//
// Defaults volumes
//

/* b4_DbvtAabbMm			*/
struct b4_DbvtAabbMm
{
	B4_DBVT_INLINE b4_Vector3 Center() const { return ((mi + mx) / 2); }
	B4_DBVT_INLINE b4_Vector3 Lengths() const { return (mx - mi); }
	B4_DBVT_INLINE b4_Vector3 Extents() const { return ((mx - mi) / 2); }
	B4_DBVT_INLINE const b4_Vector3& Mins() const { return (mi); }
	B4_DBVT_INLINE const b4_Vector3& Maxs() const { return (mx); }
	static inline b4_DbvtAabbMm FromCE(const b4_Vector3& c, const b4_Vector3& e);
	static inline b4_DbvtAabbMm FromCR(const b4_Vector3& c, b4_Scalar r);
	static inline b4_DbvtAabbMm FromMM(const b4_Vector3& mi, const b4_Vector3& mx);
	static inline b4_DbvtAabbMm FromPoints(const b4_Vector3* pts, int n);
	static inline b4_DbvtAabbMm FromPoints(const b4_Vector3** ppts, int n);
	B4_DBVT_INLINE void Expand(const b4_Vector3& e);
	B4_DBVT_INLINE void SignedExpand(const b4_Vector3& e);
	B4_DBVT_INLINE bool Contain(const b4_DbvtAabbMm& a) const;
	B4_DBVT_INLINE int Classify(const b4_Vector3& n, b4_Scalar o, int s) const;
	B4_DBVT_INLINE b4_Scalar ProjectMinimum(const b4_Vector3& v, unsigned signs) const;
	B4_DBVT_INLINE friend bool b4_Intersect(const b4_DbvtAabbMm& a,
										   const b4_DbvtAabbMm& b);

	B4_DBVT_INLINE friend bool b4_Intersect(const b4_DbvtAabbMm& a,
										   const b4_Vector3& b);

	B4_DBVT_INLINE friend b4_Scalar b4_Proximity(const b4_DbvtAabbMm& a,
											   const b4_DbvtAabbMm& b);
	B4_DBVT_INLINE friend int b4_Select(const b4_DbvtAabbMm& o,
									   const b4_DbvtAabbMm& a,
									   const b4_DbvtAabbMm& b);
	B4_DBVT_INLINE friend void b4_Merge(const b4_DbvtAabbMm& a,
									   const b4_DbvtAabbMm& b,
									   b4_DbvtAabbMm& r);
	B4_DBVT_INLINE friend bool b4_NotEqual(const b4_DbvtAabbMm& a,
										  const b4_DbvtAabbMm& b);

	B4_DBVT_INLINE b4_Vector3& tMins() { return (mi); }
	B4_DBVT_INLINE b4_Vector3& tMaxs() { return (mx); }

private:
	B4_DBVT_INLINE void AddSpan(const b4_Vector3& d, b4_Scalar& smi, b4_Scalar& smx) const;

private:
	b4_Vector3 mi, mx;
};

// Types
typedef b4_DbvtAabbMm b4_DbvtVolume;

/* b4_DbvtNode				*/
struct b4_DbvtNode
{
	b4_DbvtVolume volume;
	b4_DbvtNode* parent;
	B4_DBVT_INLINE bool isleaf() const { return (childs[1] == 0); }
	B4_DBVT_INLINE bool isinternal() const { return (!isleaf()); }
	union {
		b4_DbvtNode* childs[2];
		void* data;
		int dataAsInt;
	};
};

///The b4_DynamicBvh class implements a fast dynamic bounding volume tree based on axis aligned bounding boxes (aabb tree).
///This b4_DynamicBvh is used for soft body collision detection and for the b4_DynamicBvhBroadphase. It has a fast insert, remove and update of nodes.
///Unlike the b4_QuantizedBvh, nodes can be dynamically moved around, which allows for change in topology of the underlying data structure.
struct b4_DynamicBvh
{
	/* Stack element	*/
	struct sStkNN
	{
		const b4_DbvtNode* a;
		const b4_DbvtNode* b;
		sStkNN() {}
		sStkNN(const b4_DbvtNode* na, const b4_DbvtNode* nb) : a(na), b(nb) {}
	};
	struct sStkNP
	{
		const b4_DbvtNode* node;
		int mask;
		sStkNP(const b4_DbvtNode* n, unsigned m) : node(n), mask(m) {}
	};
	struct sStkNPS
	{
		const b4_DbvtNode* node;
		int mask;
		b4_Scalar value;
		sStkNPS() {}
		sStkNPS(const b4_DbvtNode* n, unsigned m, b4_Scalar v) : node(n), mask(m), value(v) {}
	};
	struct sStkCLN
	{
		const b4_DbvtNode* node;
		b4_DbvtNode* parent;
		sStkCLN(const b4_DbvtNode* n, b4_DbvtNode* p) : node(n), parent(p) {}
	};
	// Policies/Interfaces

	/* ICollide	*/
	struct ICollide
	{
		B4_DBVT_VIRTUAL_DTOR(ICollide)
		B4_DBVT_VIRTUAL void Process(const b4_DbvtNode*, const b4_DbvtNode*) {}
		B4_DBVT_VIRTUAL void Process(const b4_DbvtNode*) {}
		B4_DBVT_VIRTUAL void Process(const b4_DbvtNode* n, b4_Scalar) { Process(n); }
		B4_DBVT_VIRTUAL bool Descent(const b4_DbvtNode*) { return (true); }
		B4_DBVT_VIRTUAL bool AllLeaves(const b4_DbvtNode*) { return (true); }
	};
	/* IWriter	*/
	struct IWriter
	{
		virtual ~IWriter() {}
		virtual void Prepare(const b4_DbvtNode* root, int numnodes) = 0;
		virtual void WriteNode(const b4_DbvtNode*, int index, int parent, int child0, int child1) = 0;
		virtual void WriteLeaf(const b4_DbvtNode*, int index, int parent) = 0;
	};
	/* IClone	*/
	struct IClone
	{
		virtual ~IClone() {}
		virtual void CloneLeaf(b4_DbvtNode*) {}
	};

	// Constants
	enum
	{
		B4_SIMPLE_STACKSIZE = 64,
		B4_DOUBLE_STACKSIZE = B4_SIMPLE_STACKSIZE * 2
	};

	// Fields
	b4_DbvtNode* m_root;
	b4_DbvtNode* m_free;
	int m_lkhd;
	int m_leaves;
	unsigned m_opath;

	b4_AlignedObjectArray<sStkNN> m_stkStack;
	mutable b4_AlignedObjectArray<const b4_DbvtNode*> m_rayTestStack;

	// Methods
	b4_DynamicBvh();
	~b4_DynamicBvh();
	void clear();
	bool empty() const { return (0 == m_root); }
	void optimizeBottomUp();
	void optimizeTopDown(int bu_treshold = 128);
	void optimizeIncremental(int passes);
	b4_DbvtNode* insert(const b4_DbvtVolume& box, void* data);
	void update(b4_DbvtNode* leaf, int lookahead = -1);
	void update(b4_DbvtNode* leaf, b4_DbvtVolume& volume);
	bool update(b4_DbvtNode* leaf, b4_DbvtVolume& volume, const b4_Vector3& velocity, b4_Scalar margin);
	bool update(b4_DbvtNode* leaf, b4_DbvtVolume& volume, const b4_Vector3& velocity);
	bool update(b4_DbvtNode* leaf, b4_DbvtVolume& volume, b4_Scalar margin);
	void remove(b4_DbvtNode* leaf);
	void write(IWriter* iwriter) const;
	void clone(b4_DynamicBvh& dest, IClone* iclone = 0) const;
	static int maxdepth(const b4_DbvtNode* node);
	static int countLeaves(const b4_DbvtNode* node);
	static void extractLeaves(const b4_DbvtNode* node, b4_AlignedObjectArray<const b4_DbvtNode*>& leaves);
#if B4_DBVT_ENABLE_BENCHMARK
	static void benchmark();
#else
	static void benchmark()
	{
	}
#endif
	// B4_DBVT_IPOLICY must support ICollide policy/interface
	B4_DBVT_PREFIX
	static void enumNodes(const b4_DbvtNode* root,
						  B4_DBVT_IPOLICY);
	B4_DBVT_PREFIX
	static void enumLeaves(const b4_DbvtNode* root,
						   B4_DBVT_IPOLICY);
	B4_DBVT_PREFIX
	void collideTT(const b4_DbvtNode* root0,
				   const b4_DbvtNode* root1,
				   B4_DBVT_IPOLICY);

	B4_DBVT_PREFIX
	void collideTTpersistentStack(const b4_DbvtNode* root0,
								  const b4_DbvtNode* root1,
								  B4_DBVT_IPOLICY);
#if 0
	B4_DBVT_PREFIX
		void		collideTT(	const b4_DbvtNode* root0,
		const b4_DbvtNode* root1,
		const b4_Transform& xform,
		B4_DBVT_IPOLICY);
	B4_DBVT_PREFIX
		void		collideTT(	const b4_DbvtNode* root0,
		const b4_Transform& xform0,
		const b4_DbvtNode* root1,
		const b4_Transform& xform1,
		B4_DBVT_IPOLICY);
#endif

	B4_DBVT_PREFIX
	void collideTV(const b4_DbvtNode* root,
				   const b4_DbvtVolume& volume,
				   B4_DBVT_IPOLICY) const;
	///rayTest is a re-entrant ray test, and can be called in parallel as long as the b4_AlignedAlloc is thread-safe (uses locking etc)
	///rayTest is slower than rayTestInternal, because it builds a local stack, using memory allocations, and it recomputes signs/rayDirectionInverses each time
	B4_DBVT_PREFIX
	static void rayTest(const b4_DbvtNode* root,
						const b4_Vector3& rayFrom,
						const b4_Vector3& rayTo,
						B4_DBVT_IPOLICY);
	///rayTestInternal is faster than rayTest, because it uses a persistent stack (to reduce dynamic memory allocations to a minimum) and it uses precomputed signs/rayInverseDirections
	///rayTestInternal is used by b4_DynamicBvhBroadphase to accelerate world ray casts
	B4_DBVT_PREFIX
	void rayTestInternal(const b4_DbvtNode* root,
						 const b4_Vector3& rayFrom,
						 const b4_Vector3& rayTo,
						 const b4_Vector3& rayDirectionInverse,
						 unsigned int signs[3],
						 b4_Scalar lambda_max,
						 const b4_Vector3& aabbMin,
						 const b4_Vector3& aabbMax,
						 B4_DBVT_IPOLICY) const;

	B4_DBVT_PREFIX
	static void collideKDOP(const b4_DbvtNode* root,
							const b4_Vector3* normals,
							const b4_Scalar* offsets,
							int count,
							B4_DBVT_IPOLICY);
	B4_DBVT_PREFIX
	static void collideOCL(const b4_DbvtNode* root,
						   const b4_Vector3* normals,
						   const b4_Scalar* offsets,
						   const b4_Vector3& sortaxis,
						   int count,
						   B4_DBVT_IPOLICY,
						   bool fullsort = true);
	B4_DBVT_PREFIX
	static void collideTU(const b4_DbvtNode* root,
						  B4_DBVT_IPOLICY);
	// Helpers
	static B4_DBVT_INLINE int nearest(const int* i, const b4_DynamicBvh::sStkNPS* a, b4_Scalar v, int l, int h)
	{
		int m = 0;
		while (l < h)
		{
			m = (l + h) >> 1;
			if (a[i[m]].value >= v)
				l = m + 1;
			else
				h = m;
		}
		return (h);
	}
	static B4_DBVT_INLINE int allocate(b4_AlignedObjectArray<int>& ifree,
									   b4_AlignedObjectArray<sStkNPS>& stock,
									   const sStkNPS& value)
	{
		int i;
		if (ifree.size() > 0)
		{
			i = ifree[ifree.size() - 1];
			ifree.pop_back();
			stock[i] = value;
		}
		else
		{
			i = stock.size();
			stock.push_back(value);
		}
		return (i);
	}
	//
private:
	b4_DynamicBvh(const b4_DynamicBvh&) {}
};

//
// Inline's
//

//
inline b4_DbvtAabbMm b4_DbvtAabbMm::FromCE(const b4_Vector3& c, const b4_Vector3& e)
{
	b4_DbvtAabbMm box;
	box.mi = c - e;
	box.mx = c + e;
	return (box);
}

//
inline b4_DbvtAabbMm b4_DbvtAabbMm::FromCR(const b4_Vector3& c, b4_Scalar r)
{
	return (FromCE(c, b4_MakeVector3(r, r, r)));
}

//
inline b4_DbvtAabbMm b4_DbvtAabbMm::FromMM(const b4_Vector3& mi, const b4_Vector3& mx)
{
	b4_DbvtAabbMm box;
	box.mi = mi;
	box.mx = mx;
	return (box);
}

//
inline b4_DbvtAabbMm b4_DbvtAabbMm::FromPoints(const b4_Vector3* pts, int n)
{
	b4_DbvtAabbMm box;
	box.mi = box.mx = pts[0];
	for (int i = 1; i < n; ++i)
	{
		box.mi.setMin(pts[i]);
		box.mx.setMax(pts[i]);
	}
	return (box);
}

//
inline b4_DbvtAabbMm b4_DbvtAabbMm::FromPoints(const b4_Vector3** ppts, int n)
{
	b4_DbvtAabbMm box;
	box.mi = box.mx = *ppts[0];
	for (int i = 1; i < n; ++i)
	{
		box.mi.setMin(*ppts[i]);
		box.mx.setMax(*ppts[i]);
	}
	return (box);
}

//
B4_DBVT_INLINE void b4_DbvtAabbMm::Expand(const b4_Vector3& e)
{
	mi -= e;
	mx += e;
}

//
B4_DBVT_INLINE void b4_DbvtAabbMm::SignedExpand(const b4_Vector3& e)
{
	if (e.x > 0)
		mx.setX(mx.x + e[0]);
	else
		mi.setX(mi.x + e[0]);
	if (e.y > 0)
		mx.setY(mx.y + e[1]);
	else
		mi.setY(mi.y + e[1]);
	if (e.z > 0)
		mx.setZ(mx.z + e[2]);
	else
		mi.setZ(mi.z + e[2]);
}

//
B4_DBVT_INLINE bool b4_DbvtAabbMm::Contain(const b4_DbvtAabbMm& a) const
{
	return ((mi.x <= a.mi.x) &&
			(mi.y <= a.mi.y) &&
			(mi.z <= a.mi.z) &&
			(mx.x >= a.mx.x) &&
			(mx.y >= a.mx.y) &&
			(mx.z >= a.mx.z));
}

//
B4_DBVT_INLINE int b4_DbvtAabbMm::Classify(const b4_Vector3& n, b4_Scalar o, int s) const
{
	b4_Vector3 pi, px;
	switch (s)
	{
		case (0 + 0 + 0):
			px = b4_MakeVector3(mi.x, mi.y, mi.z);
			pi = b4_MakeVector3(mx.x, mx.y, mx.z);
			break;
		case (1 + 0 + 0):
			px = b4_MakeVector3(mx.x, mi.y, mi.z);
			pi = b4_MakeVector3(mi.x, mx.y, mx.z);
			break;
		case (0 + 2 + 0):
			px = b4_MakeVector3(mi.x, mx.y, mi.z);
			pi = b4_MakeVector3(mx.x, mi.y, mx.z);
			break;
		case (1 + 2 + 0):
			px = b4_MakeVector3(mx.x, mx.y, mi.z);
			pi = b4_MakeVector3(mi.x, mi.y, mx.z);
			break;
		case (0 + 0 + 4):
			px = b4_MakeVector3(mi.x, mi.y, mx.z);
			pi = b4_MakeVector3(mx.x, mx.y, mi.z);
			break;
		case (1 + 0 + 4):
			px = b4_MakeVector3(mx.x, mi.y, mx.z);
			pi = b4_MakeVector3(mi.x, mx.y, mi.z);
			break;
		case (0 + 2 + 4):
			px = b4_MakeVector3(mi.x, mx.y, mx.z);
			pi = b4_MakeVector3(mx.x, mi.y, mi.z);
			break;
		case (1 + 2 + 4):
			px = b4_MakeVector3(mx.x, mx.y, mx.z);
			pi = b4_MakeVector3(mi.x, mi.y, mi.z);
			break;
	}
	if ((b4_Dot(n, px) + o) < 0) return (-1);
	if ((b4_Dot(n, pi) + o) >= 0) return (+1);
	return (0);
}

//
B4_DBVT_INLINE b4_Scalar b4_DbvtAabbMm::ProjectMinimum(const b4_Vector3& v, unsigned signs) const
{
	const b4_Vector3* b[] = {&mx, &mi};
	const b4_Vector3 p = b4_MakeVector3(b[(signs >> 0) & 1]->x,
									  b[(signs >> 1) & 1]->y,
									  b[(signs >> 2) & 1]->z);
	return (b4_Dot(p, v));
}

//
B4_DBVT_INLINE void b4_DbvtAabbMm::AddSpan(const b4_Vector3& d, b4_Scalar& smi, b4_Scalar& smx) const
{
	for (int i = 0; i < 3; ++i)
	{
		if (d[i] < 0)
		{
			smi += mx[i] * d[i];
			smx += mi[i] * d[i];
		}
		else
		{
			smi += mi[i] * d[i];
			smx += mx[i] * d[i];
		}
	}
}

//
B4_DBVT_INLINE bool b4_Intersect(const b4_DbvtAabbMm& a,
								const b4_DbvtAabbMm& b)
{
#if B4_DBVT_INT0_IMPL == B4_DBVT_IMPL_SSE
	const __m128 rt(_mm_or_ps(_mm_cmplt_ps(_mm_load_ps(b.mx), _mm_load_ps(a.mi)),
							  _mm_cmplt_ps(_mm_load_ps(a.mx), _mm_load_ps(b.mi))));
#if defined(_WIN32)
	const __int32* pu((const __int32*)&rt);
#else
	const int* pu((const int*)&rt);
#endif
	return ((pu[0] | pu[1] | pu[2]) == 0);
#else
	return ((a.mi.x <= b.mx.x) &&
			(a.mx.x >= b.mi.x) &&
			(a.mi.y <= b.mx.y) &&
			(a.mx.y >= b.mi.y) &&
			(a.mi.z <= b.mx.z) &&
			(a.mx.z >= b.mi.z));
#endif
}

//
B4_DBVT_INLINE bool b4_Intersect(const b4_DbvtAabbMm& a,
								const b4_Vector3& b)
{
	return ((b.x >= a.mi.x) &&
			(b.y >= a.mi.y) &&
			(b.z >= a.mi.z) &&
			(b.x <= a.mx.x) &&
			(b.y <= a.mx.y) &&
			(b.z <= a.mx.z));
}

//////////////////////////////////////

//
B4_DBVT_INLINE b4_Scalar b4_Proximity(const b4_DbvtAabbMm& a,
									const b4_DbvtAabbMm& b)
{
	const b4_Vector3 d = (a.mi + a.mx) - (b.mi + b.mx);
	return (b4_Fabs(d.x) + b4_Fabs(d.y) + b4_Fabs(d.z));
}

//
B4_DBVT_INLINE int b4_Select(const b4_DbvtAabbMm& o,
							const b4_DbvtAabbMm& a,
							const b4_DbvtAabbMm& b)
{
#if B4_DBVT_SELECT_IMPL == B4_DBVT_IMPL_SSE

#if defined(_WIN32)
	static B4_ATTRIBUTE_ALIGNED16(const unsigned __int32) mask[] = {0x7fffffff, 0x7fffffff, 0x7fffffff, 0x7fffffff};
#else
	static B4_ATTRIBUTE_ALIGNED16(const unsigned int) mask[] = {0x7fffffff, 0x7fffffff, 0x7fffffff, 0x00000000 /*0x7fffffff*/};
#endif
	///@todo: the intrinsic version is 11% slower
#if B4_DBVT_USE_INTRINSIC_SSE

	union b4_SSEUnion  ///NOTE: if we use more intrinsics, move b4_SSEUnion into the LinearMath directory
	{
		__m128 ssereg;
		float floats[4];
		int ints[4];
	};

	__m128 omi(_mm_load_ps(o.mi));
	omi = _mm_add_ps(omi, _mm_load_ps(o.mx));
	__m128 ami(_mm_load_ps(a.mi));
	ami = _mm_add_ps(ami, _mm_load_ps(a.mx));
	ami = _mm_sub_ps(ami, omi);
	ami = _mm_and_ps(ami, _mm_load_ps((const float*)mask));
	__m128 bmi(_mm_load_ps(b.mi));
	bmi = _mm_add_ps(bmi, _mm_load_ps(b.mx));
	bmi = _mm_sub_ps(bmi, omi);
	bmi = _mm_and_ps(bmi, _mm_load_ps((const float*)mask));
	__m128 t0(_mm_movehl_ps(ami, ami));
	ami = _mm_add_ps(ami, t0);
	ami = _mm_add_ss(ami, _mm_shuffle_ps(ami, ami, 1));
	__m128 t1(_mm_movehl_ps(bmi, bmi));
	bmi = _mm_add_ps(bmi, t1);
	bmi = _mm_add_ss(bmi, _mm_shuffle_ps(bmi, bmi, 1));

	b4_SSEUnion tmp;
	tmp.ssereg = _mm_cmple_ss(bmi, ami);
	return tmp.ints[0] & 1;

#else
	B4_ATTRIBUTE_ALIGNED16(__int32 r[1]);
	__asm
	{
		mov		eax,o
			mov		ecx,a
			mov		edx,b
			movaps	xmm0,[eax]
		movaps	xmm5,mask
			addps	xmm0,[eax+16]	
		movaps	xmm1,[ecx]
		movaps	xmm2,[edx]
		addps	xmm1,[ecx+16]
		addps	xmm2,[edx+16]
		subps	xmm1,xmm0
			subps	xmm2,xmm0
			andps	xmm1,xmm5
			andps	xmm2,xmm5
			movhlps	xmm3,xmm1
			movhlps	xmm4,xmm2
			addps	xmm1,xmm3
			addps	xmm2,xmm4
			pshufd	xmm3,xmm1,1
			pshufd	xmm4,xmm2,1
			addss	xmm1,xmm3
			addss	xmm2,xmm4
			cmpless	xmm2,xmm1
			movss	r,xmm2
	}
	return (r[0] & 1);
#endif
#else
	return (b4_Proximity(o, a) < b4_Proximity(o, b) ? 0 : 1);
#endif
}

//
B4_DBVT_INLINE void b4_Merge(const b4_DbvtAabbMm& a,
							const b4_DbvtAabbMm& b,
							b4_DbvtAabbMm& r)
{
#if B4_DBVT_MERGE_IMPL == B4_DBVT_IMPL_SSE
	__m128 ami(_mm_load_ps(a.mi));
	__m128 amx(_mm_load_ps(a.mx));
	__m128 bmi(_mm_load_ps(b.mi));
	__m128 bmx(_mm_load_ps(b.mx));
	ami = _mm_min_ps(ami, bmi);
	amx = _mm_max_ps(amx, bmx);
	_mm_store_ps(r.mi, ami);
	_mm_store_ps(r.mx, amx);
#else
	for (int i = 0; i < 3; ++i)
	{
		if (a.mi[i] < b.mi[i])
			r.mi[i] = a.mi[i];
		else
			r.mi[i] = b.mi[i];
		if (a.mx[i] > b.mx[i])
			r.mx[i] = a.mx[i];
		else
			r.mx[i] = b.mx[i];
	}
#endif
}

//
B4_DBVT_INLINE bool b4_NotEqual(const b4_DbvtAabbMm& a,
							   const b4_DbvtAabbMm& b)
{
	return ((a.mi.x != b.mi.x) ||
			(a.mi.y != b.mi.y) ||
			(a.mi.z != b.mi.z) ||
			(a.mx.x != b.mx.x) ||
			(a.mx.y != b.mx.y) ||
			(a.mx.z != b.mx.z));
}

//
// Inline's
//

//
B4_DBVT_PREFIX
inline void b4_DynamicBvh::enumNodes(const b4_DbvtNode* root,
									B4_DBVT_IPOLICY)
{
	B4_DBVT_CHECKTYPE
	policy.Process(root);
	if (root->isinternal())
	{
		enumNodes(root->childs[0], policy);
		enumNodes(root->childs[1], policy);
	}
}

//
B4_DBVT_PREFIX
inline void b4_DynamicBvh::enumLeaves(const b4_DbvtNode* root,
									 B4_DBVT_IPOLICY)
{
	B4_DBVT_CHECKTYPE
	if (root->isinternal())
	{
		enumLeaves(root->childs[0], policy);
		enumLeaves(root->childs[1], policy);
	}
	else
	{
		policy.Process(root);
	}
}

//
B4_DBVT_PREFIX
inline void b4_DynamicBvh::collideTT(const b4_DbvtNode* root0,
									const b4_DbvtNode* root1,
									B4_DBVT_IPOLICY)
{
	B4_DBVT_CHECKTYPE
	if (root0 && root1)
	{
		int depth = 1;
		int treshold = B4_DOUBLE_STACKSIZE - 4;
		b4_AlignedObjectArray<sStkNN> stkStack;
		stkStack.resize(B4_DOUBLE_STACKSIZE);
		stkStack[0] = sStkNN(root0, root1);
		do
		{
			sStkNN p = stkStack[--depth];
			if (depth > treshold)
			{
				stkStack.resize(stkStack.size() * 2);
				treshold = stkStack.size() - 4;
			}
			if (p.a == p.b)
			{
				if (p.a->isinternal())
				{
					stkStack[depth++] = sStkNN(p.a->childs[0], p.a->childs[0]);
					stkStack[depth++] = sStkNN(p.a->childs[1], p.a->childs[1]);
					stkStack[depth++] = sStkNN(p.a->childs[0], p.a->childs[1]);
				}
			}
			else if (b4_Intersect(p.a->volume, p.b->volume))
			{
				if (p.a->isinternal())
				{
					if (p.b->isinternal())
					{
						stkStack[depth++] = sStkNN(p.a->childs[0], p.b->childs[0]);
						stkStack[depth++] = sStkNN(p.a->childs[1], p.b->childs[0]);
						stkStack[depth++] = sStkNN(p.a->childs[0], p.b->childs[1]);
						stkStack[depth++] = sStkNN(p.a->childs[1], p.b->childs[1]);
					}
					else
					{
						stkStack[depth++] = sStkNN(p.a->childs[0], p.b);
						stkStack[depth++] = sStkNN(p.a->childs[1], p.b);
					}
				}
				else
				{
					if (p.b->isinternal())
					{
						stkStack[depth++] = sStkNN(p.a, p.b->childs[0]);
						stkStack[depth++] = sStkNN(p.a, p.b->childs[1]);
					}
					else
					{
						policy.Process(p.a, p.b);
					}
				}
			}
		} while (depth);
	}
}

B4_DBVT_PREFIX
inline void b4_DynamicBvh::collideTTpersistentStack(const b4_DbvtNode* root0,
												   const b4_DbvtNode* root1,
												   B4_DBVT_IPOLICY)
{
	B4_DBVT_CHECKTYPE
	if (root0 && root1)
	{
		int depth = 1;
		int treshold = B4_DOUBLE_STACKSIZE - 4;

		m_stkStack.resize(B4_DOUBLE_STACKSIZE);
		m_stkStack[0] = sStkNN(root0, root1);
		do
		{
			sStkNN p = m_stkStack[--depth];
			if (depth > treshold)
			{
				m_stkStack.resize(m_stkStack.size() * 2);
				treshold = m_stkStack.size() - 4;
			}
			if (p.a == p.b)
			{
				if (p.a->isinternal())
				{
					m_stkStack[depth++] = sStkNN(p.a->childs[0], p.a->childs[0]);
					m_stkStack[depth++] = sStkNN(p.a->childs[1], p.a->childs[1]);
					m_stkStack[depth++] = sStkNN(p.a->childs[0], p.a->childs[1]);
				}
			}
			else if (b4_Intersect(p.a->volume, p.b->volume))
			{
				if (p.a->isinternal())
				{
					if (p.b->isinternal())
					{
						m_stkStack[depth++] = sStkNN(p.a->childs[0], p.b->childs[0]);
						m_stkStack[depth++] = sStkNN(p.a->childs[1], p.b->childs[0]);
						m_stkStack[depth++] = sStkNN(p.a->childs[0], p.b->childs[1]);
						m_stkStack[depth++] = sStkNN(p.a->childs[1], p.b->childs[1]);
					}
					else
					{
						m_stkStack[depth++] = sStkNN(p.a->childs[0], p.b);
						m_stkStack[depth++] = sStkNN(p.a->childs[1], p.b);
					}
				}
				else
				{
					if (p.b->isinternal())
					{
						m_stkStack[depth++] = sStkNN(p.a, p.b->childs[0]);
						m_stkStack[depth++] = sStkNN(p.a, p.b->childs[1]);
					}
					else
					{
						policy.Process(p.a, p.b);
					}
				}
			}
		} while (depth);
	}
}

#if 0
//
B4_DBVT_PREFIX
inline void		b4_DynamicBvh::collideTT(	const b4_DbvtNode* root0,
								  const b4_DbvtNode* root1,
								  const b4_Transform& xform,
								  B4_DBVT_IPOLICY)
{
	B4_DBVT_CHECKTYPE
		if(root0&&root1)
		{
			int								depth=1;
			int								treshold=B4_DOUBLE_STACKSIZE-4;
			b4_AlignedObjectArray<sStkNN>	stkStack;
			stkStack.resize(B4_DOUBLE_STACKSIZE);
			stkStack[0]=sStkNN(root0,root1);
			do	{
				sStkNN	p=stkStack[--depth];
				if(b4_Intersect(p.a->volume,p.b->volume,xform))
				{
					if(depth>treshold)
					{
						stkStack.resize(stkStack.size()*2);
						treshold=stkStack.size()-4;
					}
					if(p.a->isinternal())
					{
						if(p.b->isinternal())
						{					
							stkStack[depth++]=sStkNN(p.a->childs[0],p.b->childs[0]);
							stkStack[depth++]=sStkNN(p.a->childs[1],p.b->childs[0]);
							stkStack[depth++]=sStkNN(p.a->childs[0],p.b->childs[1]);
							stkStack[depth++]=sStkNN(p.a->childs[1],p.b->childs[1]);
						}
						else
						{
							stkStack[depth++]=sStkNN(p.a->childs[0],p.b);
							stkStack[depth++]=sStkNN(p.a->childs[1],p.b);
						}
					}
					else
					{
						if(p.b->isinternal())
						{
							stkStack[depth++]=sStkNN(p.a,p.b->childs[0]);
							stkStack[depth++]=sStkNN(p.a,p.b->childs[1]);
						}
						else
						{
							policy.Process(p.a,p.b);
						}
					}
				}
			} while(depth);
		}
}
//
B4_DBVT_PREFIX
inline void		b4_DynamicBvh::collideTT(	const b4_DbvtNode* root0,
								  const b4_Transform& xform0,
								  const b4_DbvtNode* root1,
								  const b4_Transform& xform1,
								  B4_DBVT_IPOLICY)
{
	const b4_Transform	xform=xform0.inverse()*xform1;
	collideTT(root0,root1,xform,policy);
}
#endif

//
B4_DBVT_PREFIX
inline void b4_DynamicBvh::collideTV(const b4_DbvtNode* root,
									const b4_DbvtVolume& vol,
									B4_DBVT_IPOLICY) const
{
	B4_DBVT_CHECKTYPE
	if (root)
	{
		B4_ATTRIBUTE_ALIGNED16(b4_DbvtVolume)
		volume(vol);
		b4_AlignedObjectArray<const b4_DbvtNode*> stack;
		stack.resize(0);
		stack.reserve(B4_SIMPLE_STACKSIZE);
		stack.push_back(root);
		do
		{
			const b4_DbvtNode* n = stack[stack.size() - 1];
			stack.pop_back();
			if (b4_Intersect(n->volume, volume))
			{
				if (n->isinternal())
				{
					stack.push_back(n->childs[0]);
					stack.push_back(n->childs[1]);
				}
				else
				{
					policy.Process(n);
				}
			}
		} while (stack.size() > 0);
	}
}

B4_DBVT_PREFIX
inline void b4_DynamicBvh::rayTestInternal(const b4_DbvtNode* root,
										  const b4_Vector3& rayFrom,
										  const b4_Vector3& rayTo,
										  const b4_Vector3& rayDirectionInverse,
										  unsigned int signs[3],
										  b4_Scalar lambda_max,
										  const b4_Vector3& aabbMin,
										  const b4_Vector3& aabbMax,
										  B4_DBVT_IPOLICY) const
{
	(void)rayTo;
	B4_DBVT_CHECKTYPE
	if (root)
	{
		int depth = 1;
		int treshold = B4_DOUBLE_STACKSIZE - 2;
		b4_AlignedObjectArray<const b4_DbvtNode*>& stack = m_rayTestStack;
		stack.resize(B4_DOUBLE_STACKSIZE);
		stack[0] = root;
		b4_Vector3 bounds[2];
		do
		{
			const b4_DbvtNode* node = stack[--depth];
			bounds[0] = node->volume.Mins() - aabbMax;
			bounds[1] = node->volume.Maxs() - aabbMin;
			b4_Scalar tmin = 1.f, lambda_min = 0.f;
			unsigned int result1 = false;
			result1 = b4_RayAabb2(rayFrom, rayDirectionInverse, signs, bounds, tmin, lambda_min, lambda_max);
			if (result1)
			{
				if (node->isinternal())
				{
					if (depth > treshold)
					{
						stack.resize(stack.size() * 2);
						treshold = stack.size() - 2;
					}
					stack[depth++] = node->childs[0];
					stack[depth++] = node->childs[1];
				}
				else
				{
					policy.Process(node);
				}
			}
		} while (depth);
	}
}

//
B4_DBVT_PREFIX
inline void b4_DynamicBvh::rayTest(const b4_DbvtNode* root,
								  const b4_Vector3& rayFrom,
								  const b4_Vector3& rayTo,
								  B4_DBVT_IPOLICY)
{
	B4_DBVT_CHECKTYPE
	if (root)
	{
		b4_Vector3 rayDir = (rayTo - rayFrom);
		rayDir.normalize();

		///what about division by zero? --> just set rayDirection[i] to INF/B4_LARGE_FLOAT
		b4_Vector3 rayDirectionInverse;
		rayDirectionInverse[0] = rayDir[0] == b4_Scalar(0.0) ? b4_Scalar(B4_LARGE_FLOAT) : b4_Scalar(1.0) / rayDir[0];
		rayDirectionInverse[1] = rayDir[1] == b4_Scalar(0.0) ? b4_Scalar(B4_LARGE_FLOAT) : b4_Scalar(1.0) / rayDir[1];
		rayDirectionInverse[2] = rayDir[2] == b4_Scalar(0.0) ? b4_Scalar(B4_LARGE_FLOAT) : b4_Scalar(1.0) / rayDir[2];
		unsigned int signs[3] = {rayDirectionInverse[0] < 0.0, rayDirectionInverse[1] < 0.0, rayDirectionInverse[2] < 0.0};

		b4_Scalar lambda_max = rayDir.dot(rayTo - rayFrom);
#ifdef COMPARE_BTRAY_AABB2
		b4_Vector3 resultNormal;
#endif  //COMPARE_BTRAY_AABB2

		b4_AlignedObjectArray<const b4_DbvtNode*> stack;

		int depth = 1;
		int treshold = B4_DOUBLE_STACKSIZE - 2;

		stack.resize(B4_DOUBLE_STACKSIZE);
		stack[0] = root;
		b4_Vector3 bounds[2];
		do
		{
			const b4_DbvtNode* node = stack[--depth];

			bounds[0] = node->volume.Mins();
			bounds[1] = node->volume.Maxs();

			b4_Scalar tmin = 1.f, lambda_min = 0.f;
			unsigned int result1 = b4_RayAabb2(rayFrom, rayDirectionInverse, signs, bounds, tmin, lambda_min, lambda_max);

#ifdef COMPARE_BTRAY_AABB2
			b4_Scalar param = 1.f;
			bool result2 = b4_RayAabb(rayFrom, rayTo, node->volume.Mins(), node->volume.Maxs(), param, resultNormal);
			b4_Assert(result1 == result2);
#endif  //TEST_BTRAY_AABB2

			if (result1)
			{
				if (node->isinternal())
				{
					if (depth > treshold)
					{
						stack.resize(stack.size() * 2);
						treshold = stack.size() - 2;
					}
					stack[depth++] = node->childs[0];
					stack[depth++] = node->childs[1];
				}
				else
				{
					policy.Process(node);
				}
			}
		} while (depth);
	}
}

//
B4_DBVT_PREFIX
inline void b4_DynamicBvh::collideKDOP(const b4_DbvtNode* root,
									  const b4_Vector3* normals,
									  const b4_Scalar* offsets,
									  int count,
									  B4_DBVT_IPOLICY)
{
	B4_DBVT_CHECKTYPE
	if (root)
	{
		const int inside = (1 << count) - 1;
		b4_AlignedObjectArray<sStkNP> stack;
		int signs[sizeof(unsigned) * 8];
		b4_Assert(count < int(sizeof(signs) / sizeof(signs[0])));
		for (int i = 0; i < count; ++i)
		{
			signs[i] = ((normals[i].x >= 0) ? 1 : 0) +
					   ((normals[i].y >= 0) ? 2 : 0) +
					   ((normals[i].z >= 0) ? 4 : 0);
		}
		stack.reserve(B4_SIMPLE_STACKSIZE);
		stack.push_back(sStkNP(root, 0));
		do
		{
			sStkNP se = stack[stack.size() - 1];
			bool out = false;
			stack.pop_back();
			for (int i = 0, j = 1; (!out) && (i < count); ++i, j <<= 1)
			{
				if (0 == (se.mask & j))
				{
					const int side = se.node->volume.Classify(normals[i], offsets[i], signs[i]);
					switch (side)
					{
						case -1:
							out = true;
							break;
						case +1:
							se.mask |= j;
							break;
					}
				}
			}
			if (!out)
			{
				if ((se.mask != inside) && (se.node->isinternal()))
				{
					stack.push_back(sStkNP(se.node->childs[0], se.mask));
					stack.push_back(sStkNP(se.node->childs[1], se.mask));
				}
				else
				{
					if (policy.AllLeaves(se.node)) enumLeaves(se.node, policy);
				}
			}
		} while (stack.size());
	}
}

//
B4_DBVT_PREFIX
inline void b4_DynamicBvh::collideOCL(const b4_DbvtNode* root,
									 const b4_Vector3* normals,
									 const b4_Scalar* offsets,
									 const b4_Vector3& sortaxis,
									 int count,
									 B4_DBVT_IPOLICY,
									 bool fsort)
{
	B4_DBVT_CHECKTYPE
	if (root)
	{
		const unsigned srtsgns = (sortaxis[0] >= 0 ? 1 : 0) +
								 (sortaxis[1] >= 0 ? 2 : 0) +
								 (sortaxis[2] >= 0 ? 4 : 0);
		const int inside = (1 << count) - 1;
		b4_AlignedObjectArray<sStkNPS> stock;
		b4_AlignedObjectArray<int> ifree;
		b4_AlignedObjectArray<int> stack;
		int signs[sizeof(unsigned) * 8];
		b4_Assert(count < int(sizeof(signs) / sizeof(signs[0])));
		for (int i = 0; i < count; ++i)
		{
			signs[i] = ((normals[i].x >= 0) ? 1 : 0) +
					   ((normals[i].y >= 0) ? 2 : 0) +
					   ((normals[i].z >= 0) ? 4 : 0);
		}
		stock.reserve(B4_SIMPLE_STACKSIZE);
		stack.reserve(B4_SIMPLE_STACKSIZE);
		ifree.reserve(B4_SIMPLE_STACKSIZE);
		stack.push_back(allocate(ifree, stock, sStkNPS(root, 0, root->volume.ProjectMinimum(sortaxis, srtsgns))));
		do
		{
			const int id = stack[stack.size() - 1];
			sStkNPS se = stock[id];
			stack.pop_back();
			ifree.push_back(id);
			if (se.mask != inside)
			{
				bool out = false;
				for (int i = 0, j = 1; (!out) && (i < count); ++i, j <<= 1)
				{
					if (0 == (se.mask & j))
					{
						const int side = se.node->volume.Classify(normals[i], offsets[i], signs[i]);
						switch (side)
						{
							case -1:
								out = true;
								break;
							case +1:
								se.mask |= j;
								break;
						}
					}
				}
				if (out) continue;
			}
			if (policy.Descent(se.node))
			{
				if (se.node->isinternal())
				{
					const b4_DbvtNode* pns[] = {se.node->childs[0], se.node->childs[1]};
					sStkNPS nes[] = {sStkNPS(pns[0], se.mask, pns[0]->volume.ProjectMinimum(sortaxis, srtsgns)),
									 sStkNPS(pns[1], se.mask, pns[1]->volume.ProjectMinimum(sortaxis, srtsgns))};
					const int q = nes[0].value < nes[1].value ? 1 : 0;
					int j = stack.size();
					if (fsort && (j > 0))
					{
						/* Insert 0	*/
						j = nearest(&stack[0], &stock[0], nes[q].value, 0, stack.size());
						stack.push_back(0);
#if B4_DBVT_USE_MEMMOVE
						memmove(&stack[j + 1], &stack[j], sizeof(int) * (stack.size() - j - 1));
#else
						for (int k = stack.size() - 1; k > j; --k) stack[k] = stack[k - 1];
#endif
						stack[j] = allocate(ifree, stock, nes[q]);
						/* Insert 1	*/
						j = nearest(&stack[0], &stock[0], nes[1 - q].value, j, stack.size());
						stack.push_back(0);
#if B4_DBVT_USE_MEMMOVE
						memmove(&stack[j + 1], &stack[j], sizeof(int) * (stack.size() - j - 1));
#else
						for (int k = stack.size() - 1; k > j; --k) stack[k] = stack[k - 1];
#endif
						stack[j] = allocate(ifree, stock, nes[1 - q]);
					}
					else
					{
						stack.push_back(allocate(ifree, stock, nes[q]));
						stack.push_back(allocate(ifree, stock, nes[1 - q]));
					}
				}
				else
				{
					policy.Process(se.node, se.value);
				}
			}
		} while (stack.size());
	}
}

//
B4_DBVT_PREFIX
inline void b4_DynamicBvh::collideTU(const b4_DbvtNode* root,
									B4_DBVT_IPOLICY)
{
	B4_DBVT_CHECKTYPE
	if (root)
	{
		b4_AlignedObjectArray<const b4_DbvtNode*> stack;
		stack.reserve(B4_SIMPLE_STACKSIZE);
		stack.push_back(root);
		do
		{
			const b4_DbvtNode* n = stack[stack.size() - 1];
			stack.pop_back();
			if (policy.Descent(n))
			{
				if (n->isinternal())
				{
					stack.push_back(n->childs[0]);
					stack.push_back(n->childs[1]);
				}
				else
				{
					policy.Process(n);
				}
			}
		} while (stack.size() > 0);
	}
}

//
// PP Cleanup
//

#undef B4_DBVT_USE_MEMMOVE
#undef B4_DBVT_USE_TEMPLATE
#undef B4_DBVT_VIRTUAL_DTOR
#undef B4_DBVT_VIRTUAL
#undef B4_DBVT_PREFIX
#undef B4_DBVT_IPOLICY
#undef B4_DBVT_CHECKTYPE
#undef B4_DBVT_IMPL_GENERIC
#undef B4_DBVT_IMPL_SSE
#undef B4_DBVT_USE_INTRINSIC_SSE
#undef B4_DBVT_SELECT_IMPL
#undef B4_DBVT_MERGE_IMPL
#undef B4_DBVT_INT0_IMPL

#endif
