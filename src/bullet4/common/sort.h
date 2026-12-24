// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
Bullet 4 — Cross-platform deterministic sorting (zero STL <algorithm> sort).

Guarantees identical element ordering across Linux, macOS, Windows, GCC, Clang,
and MSVC even when keys compare equal:
  - b4_Sort: deterministic introsort (median-of-3 quicksort + heapsort + insertion sort)
  - b4_StableSort: deterministic bottom-up merge sort (uses b4_Array scratch)
*/
#ifndef B4_COMMON_SORT_H
#define B4_COMMON_SORT_H

#include "bullet4/common/array.h"

#include <cstddef>

namespace b4_sort_detail
{

template <typename T>
inline void swapValues(T& a, T& b)
{
	T tmp = static_cast<T&&>(a);
	a = static_cast<T&&>(b);
	b = static_cast<T&&>(tmp);
}

template <typename T, typename Less>
inline void insertionSort(T* data, size_t count, Less less)
{
	for (size_t i = 1; i < count; ++i)
	{
		T key = static_cast<T&&>(data[i]);
		size_t j = i;
		while (j > 0 && less(key, data[j - 1]))
		{
			data[j] = static_cast<T&&>(data[j - 1]);
			--j;
		}
		data[j] = static_cast<T&&>(key);
	}
}

template <typename T, typename Less>
inline void siftDown(T* data, size_t start, size_t count, Less less)
{
	size_t root = start;
	while (2 * root + 1 < count)
	{
		size_t child = 2 * root + 1;
		size_t swapIdx = root;
		if (less(data[swapIdx], data[child]))
			swapIdx = child;
		if (child + 1 < count && less(data[swapIdx], data[child + 1]))
			swapIdx = child + 1;
		if (swapIdx == root)
			return;
		swapValues(data[root], data[swapIdx]);
		root = swapIdx;
	}
}

template <typename T, typename Less>
inline void heapSort(T* data, size_t count, Less less)
{
	if (count < 2)
		return;
	for (size_t start = count / 2; start > 0; --start)
		siftDown(data, start - 1, count, less);
	for (size_t end = count - 1; end > 0; --end)
	{
		swapValues(data[end], data[0]);
		siftDown(data, 0, end, less);
	}
}

template <typename T, typename Less>
inline void introSort(T* data, size_t count, int depthLimit, Less less)
{
	while (count > 16)
	{
		if (depthLimit == 0)
		{
			heapSort(data, count, less);
			return;
		}
		--depthLimit;

		// Median-of-three pivot selection at (0, mid, count - 1).
		const size_t mid = count >> 1;
		if (less(data[mid], data[0]))
			swapValues(data[mid], data[0]);
		if (less(data[count - 1], data[0]))
			swapValues(data[count - 1], data[0]);
		if (less(data[count - 1], data[mid]))
			swapValues(data[count - 1], data[mid]);

		const T pivot = data[mid];
		size_t i = 0;
		size_t j = count - 1;
		for (;;)
		{
			while (less(data[i], pivot))
				++i;
			while (less(pivot, data[j]))
				--j;
			if (i >= j)
				break;
			swapValues(data[i], data[j]);
			++i;
			--j;
		}

		// Recurse on smaller partition, tail-loop on larger.
		const size_t leftCount = j + 1;
		const size_t rightCount = count - leftCount;
		if (leftCount < rightCount)
		{
			introSort(data, leftCount, depthLimit, less);
			data += leftCount;
			count = rightCount;
		}
		else
		{
			introSort(data + leftCount, rightCount, depthLimit, less);
			count = leftCount;
		}
	}
	if (count > 1)
		insertionSort(data, count, less);
}

}  // namespace b4_sort_detail

template <typename T, typename Less>
inline void b4_Sort(T* first, T* last, Less less)
{
	const size_t count = static_cast<size_t>(last - first);
	if (count < 2)
		return;
	int depth = 0;
	for (size_t n = count; n > 1; n >>= 1)
		++depth;
	b4_sort_detail::introSort(first, count, 2 * depth, less);
}

template <typename T>
inline void b4_Sort(T* first, T* last)
{
	b4_Sort(first, last, [](const T& a, const T& b) { return a < b; });
}

template <typename T, typename Less>
inline void b4_StableSort(T* first, T* last, Less less)
{
	const size_t count = static_cast<size_t>(last - first);
	if (count < 2)
		return;
	if (count <= 16)
	{
		b4_sort_detail::insertionSort(first, count, less);
		return;
	}
	b4_Array<T> scratch;
	scratch.resize(count);
	T* src = first;
	T* dst = scratch.data();
	for (size_t width = 1; width < count; width *= 2)
	{
		for (size_t lo = 0; lo < count; lo += 2 * width)
		{
			const size_t mid = (lo + width < count) ? (lo + width) : count;
			const size_t hi = (lo + 2 * width < count) ? (lo + 2 * width) : count;
			size_t i = lo, j = mid, k = lo;
			while (i < mid && j < hi)
			{
				if (less(src[j], src[i]))
					dst[k++] = static_cast<T&&>(src[j++]);
				else
					dst[k++] = static_cast<T&&>(src[i++]);
			}
			while (i < mid)
				dst[k++] = static_cast<T&&>(src[i++]);
			while (j < hi)
				dst[k++] = static_cast<T&&>(src[j++]);
		}
		T* tmp = src;
		src = dst;
		dst = tmp;
	}
	if (src != first)
	{
		for (size_t i = 0; i < count; ++i)
			first[i] = static_cast<T&&>(src[i]);
	}
}

template <typename T>
inline void b4_StableSort(T* first, T* last)
{
	b4_StableSort(first, last, [](const T& a, const T& b) { return a < b; });
}

#endif  // B4_COMMON_SORT_H
