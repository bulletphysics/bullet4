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

#include "aligned_allocator.h"

#ifdef B4_ALLOCATOR_STATISTICS
int b4_g_numAlignedAllocs = 0;
int b4_g_numAlignedFree = 0;
int b4_g_totalBytesAlignedAllocs = 0;  //detect memory leaks
#endif

static void *b4_AllocDefault(size_t size)
{
	return malloc(size);
}

static void b4_FreeDefault(void *ptr)
{
	free(ptr);
}

static b4_AllocFunc *b4_s_allocFunc = b4_AllocDefault;
static b4_FreeFunc *b4_s_freeFunc = b4_FreeDefault;

#if defined(B4_HAS_ALIGNED_ALLOCATOR)
#include <malloc.h>
static void *b4_AlignedAllocDefault(size_t size, int alignment)
{
	return _aligned_malloc(size, (size_t)alignment);
}

static void b4_AlignedFreeDefault(void *ptr)
{
	_aligned_free(ptr);
}
#elif defined(__CELLOS_LV2__)
#include <stdlib.h>

static inline void *b4_AlignedAllocDefault(size_t size, int alignment)
{
	return memalign(alignment, size);
}

static inline void b4_AlignedFreeDefault(void *ptr)
{
	free(ptr);
}
#else

static inline void *b4_AlignedAllocDefault(size_t size, int alignment)
{
	void *ret;
	char *real;
	real = (char *)b4_s_allocFunc(size + sizeof(void *) + (alignment - 1));
	if (real)
	{
		ret = b4_AlignPointer(real + sizeof(void *), alignment);
		*((void **)(ret)-1) = (void *)(real);
	}
	else
	{
		ret = (void *)(real);
	}
	return (ret);
}

static inline void b4_AlignedFreeDefault(void *ptr)
{
	void *real;

	if (ptr)
	{
		real = *((void **)(ptr)-1);
		b4_s_freeFunc(real);
	}
}
#endif

static b4_AlignedAllocFunc *b4_s_alignedAllocFunc = b4_AlignedAllocDefault;
static b4_AlignedFreeFunc *b4_s_alignedFreeFunc = b4_AlignedFreeDefault;

void b4_AlignedAllocSetCustomAligned(b4_AlignedAllocFunc *allocFunc, b4_AlignedFreeFunc *freeFunc)
{
	b4_s_alignedAllocFunc = allocFunc ? allocFunc : b4_AlignedAllocDefault;
	b4_s_alignedFreeFunc = freeFunc ? freeFunc : b4_AlignedFreeDefault;
}

void b4_AlignedAllocSetCustom(b4_AllocFunc *allocFunc, b4_FreeFunc *freeFunc)
{
	b4_s_allocFunc = allocFunc ? allocFunc : b4_AllocDefault;
	b4_s_freeFunc = freeFunc ? freeFunc : b4_FreeDefault;
}

#ifdef B4_DEBUG_MEMORY_ALLOCATIONS
//this generic allocator provides the total allocated number of bytes
#include <stdio.h>

void *b4_AlignedAllocInternal(size_t size, int alignment, int line, char *filename)
{
	void *ret;
	char *real;
#ifdef B4_ALLOCATOR_STATISTICS
	b4_g_totalBytesAlignedAllocs += size;
	b4_g_numAlignedAllocs++;
#endif
	real = (char *)b4_s_allocFunc(size + 2 * sizeof(void *) + (alignment - 1));
	if (real)
	{
		ret = (void *)b4_AlignPointer(real + 2 * sizeof(void *), alignment);
		*((void **)(ret)-1) = (void *)(real);
		*((int *)(ret)-2) = size;
	}
	else
	{
		ret = (void *)(real);  //??
	}

	b4_Printf("allocation#%d at address %x, from %s,line %d, size %d\n", b4_g_numAlignedAllocs, real, filename, line, size);

	int *ptr = (int *)ret;
	*ptr = 12;
	return (ret);
}

void b4_AlignedFreeInternal(void *ptr, int line, char *filename)
{
	void *real;
#ifdef B4_ALLOCATOR_STATISTICS
	b4_g_numAlignedFree++;
#endif
	if (ptr)
	{
		real = *((void **)(ptr)-1);
		int size = *((int *)(ptr)-2);
#ifdef B4_ALLOCATOR_STATISTICS
		b4_g_totalBytesAlignedAllocs -= size;
#endif
		b4_Printf("free #%d at address %x, from %s,line %d, size %d\n", b4_g_numAlignedFree, real, filename, line, size);

		b4_s_freeFunc(real);
	}
	else
	{
		b4_Printf("NULL ptr\n");
	}
}

#else  //B4_DEBUG_MEMORY_ALLOCATIONS

void *b4_AlignedAllocInternal(size_t size, int alignment)
{
#ifdef B4_ALLOCATOR_STATISTICS
	b4_g_numAlignedAllocs++;
#endif
	void *ptr;
	ptr = b4_s_alignedAllocFunc(size, alignment);
	//	b4_Printf("b4_AlignedAllocInternal %d, %x\n",size,ptr);
	return ptr;
}

void b4_AlignedFreeInternal(void *ptr)
{
	if (!ptr)
	{
		return;
	}
#ifdef B4_ALLOCATOR_STATISTICS
	b4_g_numAlignedFree++;
#endif
	//	b4_Printf("b4_AlignedFreeInternal %x\n",ptr);
	b4_s_alignedFreeFunc(ptr);
}

#endif  //B4_DEBUG_MEMORY_ALLOCATIONS
