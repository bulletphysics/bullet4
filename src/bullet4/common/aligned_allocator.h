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

#ifndef B4_ALIGNED_ALLOCATOR
#define B4_ALIGNED_ALLOCATOR

///we probably replace this with our own aligned memory allocator
///so we replace _aligned_malloc and _aligned_free with our own
///that is better portable and more predictable

#include "scalar.h"
//#define B4_DEBUG_MEMORY_ALLOCATIONS 1
#ifdef B4_DEBUG_MEMORY_ALLOCATIONS

#define b4_AlignedAlloc(a, b) \
	b4_AlignedAllocInternal(a, b, __LINE__, __FILE__)

#define b4_AlignedFree(ptr) \
	b4_AlignedFreeInternal(ptr, __LINE__, __FILE__)

void* b4_AlignedAllocInternal(size_t size, int alignment, int line, char* filename);

void b4_AlignedFreeInternal(void* ptr, int line, char* filename);

#else
void* b4_AlignedAllocInternal(size_t size, int alignment);
void b4_AlignedFreeInternal(void* ptr);

#define b4_AlignedAlloc(size, alignment) b4_AlignedAllocInternal(size, alignment)
#define b4_AlignedFree(ptr) b4_AlignedFreeInternal(ptr)

#endif
typedef int btSizeType;

typedef void*(b4_AlignedAllocFunc)(size_t size, int alignment);
typedef void(b4_AlignedFreeFunc)(void* memblock);
typedef void*(b4_AllocFunc)(size_t size);
typedef void(b4_FreeFunc)(void* memblock);

///The developer can let all Bullet memory allocations go through a custom memory allocator, using b4_AlignedAllocSetCustom
void b4_AlignedAllocSetCustom(b4_AllocFunc* allocFunc, b4_FreeFunc* freeFunc);
///If the developer has already an custom aligned allocator, then b4_AlignedAllocSetCustomAligned can be used. The default aligned allocator pre-allocates extra memory using the non-aligned allocator, and instruments it.
void b4_AlignedAllocSetCustomAligned(b4_AlignedAllocFunc* allocFunc, b4_AlignedFreeFunc* freeFunc);

///The b4_AlignedAllocator is a portable class for aligned memory allocations.
///Default implementations for unaligned and aligned allocations can be overridden by a custom allocator using b4_AlignedAllocSetCustom and b4_AlignedAllocSetCustomAligned.
template <typename T, unsigned Alignment>
class b4_AlignedAllocator
{
	typedef b4_AlignedAllocator<T, Alignment> self_type;

public:
	//just going down a list:
	b4_AlignedAllocator() {}
	/*
	b4_AlignedAllocator( const self_type & ) {}
	*/

	template <typename Other>
	b4_AlignedAllocator(const b4_AlignedAllocator<Other, Alignment>&)
	{
	}

	typedef const T* const_pointer;
	typedef const T& const_reference;
	typedef T* pointer;
	typedef T& reference;
	typedef T value_type;

	pointer address(reference ref) const { return &ref; }
	const_pointer address(const_reference ref) const { return &ref; }
	pointer allocate(btSizeType n, const_pointer* hint = 0)
	{
		(void)hint;
		return reinterpret_cast<pointer>(b4_AlignedAlloc(sizeof(value_type) * n, Alignment));
	}
	void construct(pointer ptr, const value_type& value) { new (ptr) value_type(value); }
	void deallocate(pointer ptr)
	{
		b4_AlignedFree(reinterpret_cast<void*>(ptr));
	}
	void destroy(pointer ptr) { ptr->~value_type(); }

	template <typename O>
	struct rebind
	{
		typedef b4_AlignedAllocator<O, Alignment> other;
	};
	template <typename O>
	self_type& operator=(const b4_AlignedAllocator<O, Alignment>&)
	{
		return *this;
	}

	friend bool operator==(const self_type&, const self_type&) { return true; }
};

#endif  //B4_ALIGNED_ALLOCATOR
