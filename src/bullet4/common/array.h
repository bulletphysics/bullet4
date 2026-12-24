// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
Bullet 4 — Zero-STL contiguous aligned array with familiar STL-shaped API.

All allocations route through Bullet 4's central aligned allocator
(b4_AlignedAlloc / b4_AlignedFree). Supports range-for, move semantics,
explicit reserve/resize/resizeNoInit, and zero-exception builds.
*/
#ifndef B4_COMMON_ARRAY_H
#define B4_COMMON_ARRAY_H

#include "bullet4/common/aligned_allocator.h"
#include "bullet4/common/span.h"

#include <cstddef>
#include <cstring>
#include <initializer_list>
#include <new>
#include <type_traits>

template <typename T>
class b4_Array
{
	T* m_data = nullptr;
	size_t m_size = 0;
	size_t m_capacity = 0;

	static T* allocateRaw(size_t count)
	{
		if (count == 0)
			return nullptr;
		const size_t align = alignof(T) > 16 ? alignof(T) : 16;
		return static_cast<T*>(b4_AlignedAlloc(count * sizeof(T), static_cast<int>(align)));
	}

	static void deallocateRaw(T* ptr)
	{
		if (ptr)
			b4_AlignedFree(ptr);
	}

	void destroyRange(size_t from, size_t to)
	{
		if constexpr (!std::is_trivially_destructible<T>::value)
		{
			for (size_t i = from; i < to; ++i)
				m_data[i].~T();
		}
	}

	void growFor(size_t needed)
	{
		size_t next = m_capacity ? m_capacity * 2 : 8;
		if (next < needed)
			next = needed;
		reserve(next);
	}

public:
	using value_type = T;
	using iterator = T*;
	using const_iterator = const T*;

	b4_Array() = default;

	explicit b4_Array(size_t count) { resize(count); }

	b4_Array(size_t count, const T& value) { assign(count, value); }

	b4_Array(std::initializer_list<T> init)
	{
		if (init.size() > 0)
		{
			reserve(init.size());
			for (const T& v : init)
				new (m_data + m_size++) T(v);
		}
	}

	b4_Array(const b4_Array& other)
	{
		if (other.m_size > 0)
		{
			reserve(other.m_size);
			if constexpr (std::is_trivially_copyable<T>::value)
			{
				std::memcpy(m_data, other.m_data, other.m_size * sizeof(T));
			}
			else
			{
				for (size_t i = 0; i < other.m_size; ++i)
					new (m_data + i) T(other.m_data[i]);
			}
			m_size = other.m_size;
		}
	}

	b4_Array(b4_Array&& other) noexcept : m_data(other.m_data), m_size(other.m_size), m_capacity(other.m_capacity)
	{
		other.m_data = nullptr;
		other.m_size = 0;
		other.m_capacity = 0;
	}

	~b4_Array()
	{
		destroyRange(0, m_size);
		deallocateRaw(m_data);
	}

	b4_Array& operator=(const b4_Array& other)
	{
		if (this == &other)
			return *this;
		clear();
		if (other.m_size > 0)
		{
			reserve(other.m_size);
			if constexpr (std::is_trivially_copyable<T>::value)
			{
				std::memcpy(m_data, other.m_data, other.m_size * sizeof(T));
			}
			else
			{
				for (size_t i = 0; i < other.m_size; ++i)
					new (m_data + i) T(other.m_data[i]);
			}
			m_size = other.m_size;
		}
		return *this;
	}

	b4_Array& operator=(b4_Array&& other) noexcept
	{
		if (this == &other)
			return *this;
		destroyRange(0, m_size);
		deallocateRaw(m_data);
		m_data = other.m_data;
		m_size = other.m_size;
		m_capacity = other.m_capacity;
		other.m_data = nullptr;
		other.m_size = 0;
		other.m_capacity = 0;
		return *this;
	}

	T* data() { return m_data; }
	const T* data() const { return m_data; }
	size_t size() const { return m_size; }
	size_t capacity() const { return m_capacity; }
	bool empty() const { return m_size == 0; }

	T* begin() { return m_data; }
	T* end() { return m_data + m_size; }
	const T* begin() const { return m_data; }
	const T* end() const { return m_data + m_size; }

	T& operator[](size_t i) { return m_data[i]; }
	const T& operator[](size_t i) const { return m_data[i]; }
	T& front() { return m_data[0]; }
	const T& front() const { return m_data[0]; }
	T& back() { return m_data[m_size - 1]; }
	const T& back() const { return m_data[m_size - 1]; }

	b4_Span<T> span() { return b4_Span<T>(m_data, m_size); }
	b4_Span<const T> span() const { return b4_Span<const T>(m_data, m_size); }

	void reserve(size_t newCapacity)
	{
		if (newCapacity <= m_capacity)
			return;
		T* next = allocateRaw(newCapacity);
		if (m_size > 0)
		{
			if constexpr (std::is_trivially_copyable<T>::value)
			{
				std::memcpy(next, m_data, m_size * sizeof(T));
			}
			else
			{
				for (size_t i = 0; i < m_size; ++i)
				{
					new (next + i) T(static_cast<T&&>(m_data[i]));
					m_data[i].~T();
				}
			}
		}
		deallocateRaw(m_data);
		m_data = next;
		m_capacity = newCapacity;
	}

	void resize(size_t newSize)
	{
		if (newSize > m_size)
		{
			if (newSize > m_capacity)
			{
				if (m_capacity == 0)
					reserve(newSize);
				else
					growFor(newSize);
			}
			for (size_t i = m_size; i < newSize; ++i)
				new (m_data + i) T();
		}
		else if (newSize < m_size)
		{
			destroyRange(newSize, m_size);
		}
		m_size = newSize;
	}

	void resize(size_t newSize, const T& value)
	{
		if (newSize > m_size)
		{
			if (newSize > m_capacity)
			{
				if (m_capacity == 0)
					reserve(newSize);
				else
					growFor(newSize);
			}
			for (size_t i = m_size; i < newSize; ++i)
				new (m_data + i) T(value);
		}
		else if (newSize < m_size)
		{
			destroyRange(newSize, m_size);
		}
		m_size = newSize;
	}

	// Fast uninitialized resize for trivially-copyable scratch buffers.
	void resizeNoInit(size_t newSize)
	{
		static_assert(std::is_trivially_copyable<T>::value, "resizeNoInit requires a trivially copyable type");
		if (newSize > m_capacity)
		{
			if (m_capacity == 0)
				reserve(newSize);
			else
				growFor(newSize);
		}
		m_size = newSize;
	}

	void assign(size_t count, const T& value)
	{
		clear();
		if (count > m_capacity)
			reserve(count);
		for (size_t i = 0; i < count; ++i)
			new (m_data + i) T(value);
		m_size = count;
	}

	void append(const T* first, size_t count)
	{
		if (count == 0)
			return;
		if (m_size + count > m_capacity)
			growFor(m_size + count);
		if constexpr (std::is_trivially_copyable<T>::value)
		{
			std::memcpy(m_data + m_size, first, count * sizeof(T));
			m_size += count;
		}
		else
		{
			for (size_t i = 0; i < count; ++i)
				new (m_data + m_size++) T(first[i]);
		}
	}

	void append(std::initializer_list<T> init)
	{
		if (init.size() == 0)
			return;
		if (m_size + init.size() > m_capacity)
			growFor(m_size + init.size());
		for (const T& v : init)
			new (m_data + m_size++) T(v);
	}

	bool operator==(const b4_Array& other) const
	{
		if (m_size != other.m_size)
			return false;
		for (size_t i = 0; i < m_size; ++i)
		{
			if (!(m_data[i] == other.m_data[i]))
				return false;
		}
		return true;
	}

	bool operator!=(const b4_Array& other) const { return !(*this == other); }

	void push_back(const T& value)
	{
		if (m_size == m_capacity)
		{
			T copy(value);
			growFor(m_size + 1);
			new (m_data + m_size) T(static_cast<T&&>(copy));
		}
		else
		{
			new (m_data + m_size) T(value);
		}
		++m_size;
	}

	void push_back(T&& value)
	{
		if (m_size == m_capacity)
		{
			T copy(static_cast<T&&>(value));
			growFor(m_size + 1);
			new (m_data + m_size) T(static_cast<T&&>(copy));
		}
		else
		{
			new (m_data + m_size) T(static_cast<T&&>(value));
		}
		++m_size;
	}

	template <typename... Args>
	T& emplace_back(Args&&... args)
	{
		if (m_size == m_capacity)
			growFor(m_size + 1);
		T* slot = new (m_data + m_size) T(static_cast<Args&&>(args)...);
		++m_size;
		return *slot;
	}

	void pop_back()
	{
		if (m_size > 0)
		{
			--m_size;
			if constexpr (!std::is_trivially_destructible<T>::value)
				m_data[m_size].~T();
		}
	}

	void clear()
	{
		destroyRange(0, m_size);
		m_size = 0;
	}

	void reset()
	{
		destroyRange(0, m_size);
		deallocateRaw(m_data);
		m_data = nullptr;
		m_size = 0;
		m_capacity = 0;
	}

	void swap(b4_Array& other) noexcept
	{
		T* td = m_data;
		size_t ts = m_size;
		size_t tc = m_capacity;
		m_data = other.m_data;
		m_size = other.m_size;
		m_capacity = other.m_capacity;
		other.m_data = td;
		other.m_size = ts;
		other.m_capacity = tc;
	}
};

#endif  // B4_COMMON_ARRAY_H
