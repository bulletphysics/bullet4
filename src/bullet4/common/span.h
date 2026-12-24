// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
Bullet 4 — Non-owning contiguous view (zero allocations, host + device safe).
*/
#ifndef B4_COMMON_SPAN_H
#define B4_COMMON_SPAN_H

#include <cstddef>
#include <initializer_list>
#include <type_traits>

#if defined(__CUDACC__)
#define B4_SPAN_HD __host__ __device__ inline
#else
#define B4_SPAN_HD inline
#endif

template <typename T>
class b4_Span
{
	T* m_data = nullptr;
	size_t m_size = 0;

public:
	B4_SPAN_HD b4_Span() {}
	B4_SPAN_HD b4_Span(T* ptr, size_t count) : m_data(ptr), m_size(count) {}

	template <typename U, typename std::enable_if<std::is_same<const U, T>::value, int>::type = 0>
	B4_SPAN_HD b4_Span(const b4_Span<U>& other) : m_data(other.data()), m_size(other.size())
	{
	}

	template <typename U, typename std::enable_if<std::is_same<const U, T>::value, int>::type = 0>
	B4_SPAN_HD b4_Span(std::initializer_list<U> il) : m_data(il.begin()), m_size(il.size())
	{
	}

	template <size_t N>
	B4_SPAN_HD b4_Span(T (&arr)[N]) : m_data(arr), m_size(N) {}

	B4_SPAN_HD T* data() const { return m_data; }
	B4_SPAN_HD size_t size() const { return m_size; }
	B4_SPAN_HD bool empty() const { return m_size == 0; }

	B4_SPAN_HD T* begin() const { return m_data; }
	B4_SPAN_HD T* end() const { return m_data + m_size; }

	B4_SPAN_HD T& operator[](size_t i) const { return m_data[i]; }
	B4_SPAN_HD T& front() const { return m_data[0]; }
	B4_SPAN_HD T& back() const { return m_data[m_size - 1]; }

	B4_SPAN_HD b4_Span<T> subspan(size_t offset, size_t count) const
	{
		return b4_Span<T>(m_data + offset, count);
	}
};

#undef B4_SPAN_HD
#endif  // B4_COMMON_SPAN_H
