// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
Bullet 4 — Linear bump/arena allocator for zero-malloc per-step scratch memory.

Backed by a single pre-allocated aligned buffer from b4_AlignedAlloc.
Supports O(1) allocate(), scoped b4_TempScope unwind, and O(1) reset().
*/
#ifndef B4_COMMON_TEMP_ALLOCATOR_H
#define B4_COMMON_TEMP_ALLOCATOR_H

#include "bullet4/common/aligned_allocator.h"
#include "bullet4/common/span.h"

#include <cstddef>
#include <cstdint>

class b4_TempAllocator
{
	unsigned char* m_base = nullptr;
	size_t m_capacity = 0;
	size_t m_offset = 0;

public:
	explicit b4_TempAllocator(size_t capacityBytes = 0)
	{
		if (capacityBytes > 0)
			init(capacityBytes);
	}

	~b4_TempAllocator() { destroy(); }

	b4_TempAllocator(const b4_TempAllocator&) = delete;
	b4_TempAllocator& operator=(const b4_TempAllocator&) = delete;

	void init(size_t capacityBytes)
	{
		destroy();
		m_base = static_cast<unsigned char*>(b4_AlignedAlloc(capacityBytes, 64));
		m_capacity = m_base ? capacityBytes : 0;
		m_offset = 0;
	}

	void destroy()
	{
		if (m_base)
			b4_AlignedFree(m_base);
		m_base = nullptr;
		m_capacity = 0;
		m_offset = 0;
	}

	void* allocate(size_t bytes, size_t alignment = 16)
	{
		const size_t mask = alignment - 1;
		const size_t aligned = (m_offset + mask) & ~mask;
		if (aligned + bytes > m_capacity)
			return nullptr;
		m_offset = aligned + bytes;
		return m_base + aligned;
	}

	template <typename T>
	b4_Span<T> allocateArray(size_t count, size_t alignment = alignof(T) > 16 ? alignof(T) : 16)
	{
		T* p = static_cast<T*>(allocate(count * sizeof(T), alignment));
		return p ? b4_Span<T>(p, count) : b4_Span<T>();
	}

	size_t mark() const { return m_offset; }
	void rewind(size_t savedMark) { m_offset = savedMark; }
	void reset() { m_offset = 0; }
	size_t used() const { return m_offset; }
	size_t capacity() const { return m_capacity; }
};

class b4_TempScope
{
	b4_TempAllocator& m_alloc;
	size_t m_mark;

public:
	explicit b4_TempScope(b4_TempAllocator& alloc) : m_alloc(alloc), m_mark(alloc.mark()) {}
	~b4_TempScope() { m_alloc.rewind(m_mark); }

	b4_TempScope(const b4_TempScope&) = delete;
	b4_TempScope& operator=(const b4_TempScope&) = delete;
};

#endif  // B4_COMMON_TEMP_ALLOCATOR_H
