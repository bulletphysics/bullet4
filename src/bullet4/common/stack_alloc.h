/*
Copyright (c) 2003-2013 Gino van den Bergen / Erwin Coumans  http://bulletphysics.org

This software is provided 'as-is', without any express or implied warranty.
In no event will the authors be held liable for any damages arising from the use of this software.
Permission is granted to anyone to use this software for any purpose, 
including commercial applications, and to alter it and redistribute it freely, 
subject to the following restrictions:

1. The origin of this software must not be misrepresented; you must not claim that you wrote the original software. If you use this software in a product, an acknowledgment in the product documentation would be appreciated but is not required.
2. Altered source versions must be plainly marked as such, and must not be misrepresented as being the original software.
3. This notice may not be removed or altered from any source distribution.
*/

/*
StackAlloc extracted from GJK-EPA collision solver by Nathanael Presson
Nov.2006
*/

#ifndef B4_STACK_ALLOC
#define B4_STACK_ALLOC

#include "scalar.h"  //for MMP_Assert
#include "aligned_allocator.h"

///The b4_Block class is an internal structure for the b4_StackAlloc memory allocator.
struct b4_Block
{
	b4_Block* previous;
	unsigned char* address;
};

///The StackAlloc class provides some fast stack-based memory allocator (LIFO last-in first-out)
class b4_StackAlloc
{
public:
	b4_StackAlloc(unsigned int size)
	{
		ctor();
		create(size);
	}
	~b4_StackAlloc() { destroy(); }

	inline void create(unsigned int size)
	{
		destroy();
		data = (unsigned char*)b4_AlignedAlloc(size, 16);
		totalsize = size;
	}
	inline void destroy()
	{
		b4_Assert(usedsize == 0);
		//Raise(L"StackAlloc is still in use");

		if (usedsize == 0)
		{
			if (!ischild && data)
				b4_AlignedFree(data);

			data = 0;
			usedsize = 0;
		}
	}

	int getAvailableMemory() const
	{
		return static_cast<int>(totalsize - usedsize);
	}

	unsigned char* allocate(unsigned int size)
	{
		const unsigned int nus(usedsize + size);
		if (nus < totalsize)
		{
			usedsize = nus;
			return (data + (usedsize - size));
		}
		b4_Assert(0);
		//&& (L"Not enough memory"));

		return (0);
	}
	B4_FORCE_INLINE b4_Block* beginBlock()
	{
		b4_Block* pb = (b4_Block*)allocate(sizeof(b4_Block));
		pb->previous = current;
		pb->address = data + usedsize;
		current = pb;
		return (pb);
	}
	B4_FORCE_INLINE void endBlock(b4_Block* block)
	{
		b4_Assert(block == current);
		//Raise(L"Unmatched blocks");
		if (block == current)
		{
			current = block->previous;
			usedsize = (unsigned int)((block->address - data) - sizeof(b4_Block));
		}
	}

private:
	void ctor()
	{
		data = 0;
		totalsize = 0;
		usedsize = 0;
		current = 0;
		ischild = false;
	}
	unsigned char* data;
	unsigned int totalsize;
	unsigned int usedsize;
	b4_Block* current;
	bool ischild;
};

#endif  //B4_STACK_ALLOC
