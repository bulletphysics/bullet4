// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
The CPU backend's stand-in for the parts of CUB the kernels use: device-wide radix sort and scan, and block-wide
radix sort and reduction. Same signatures and results (the sorts are stable, as CUB's); the block-wide ones meet at
__syncthreads(), so the kernels using them run cooperatively (B4_LAUNCH_COOP).
*/
#ifndef B4_CPU_CUB_CUH
#define B4_CPU_CUB_CUH

#include <cuda_runtime.h>

#include "bullet4/common/array.h"
#include "bullet4/common/sort.h"

#include <cstring>
#include <type_traits>

namespace cub
{
struct NullType
{
};

namespace detail
{
//	A key's bits as an unsigned integer in the order CUB sorts it: signed integers with the sign bit flipped, floats
//	with negative ones reversed.
template <class K>
inline typename std::make_unsigned<typename std::conditional<std::is_floating_point<K>::value,
	typename std::conditional<sizeof(K) == 4, int, long long>::type, K>::type>::type
radixBits(K key)
{
	typedef typename std::conditional<std::is_floating_point<K>::value,
		typename std::conditional<sizeof(K) == 4, unsigned int, unsigned long long>::type,
		typename std::make_unsigned<K>::type>::type U;
	U u;
	std::memcpy(&u, &key, sizeof(K));
	const U top = U(1) << (sizeof(K) * 8 - 1);
	if (std::is_floating_point<K>::value)
		return (u & top) ? U(~u) : U(u ^ top);
	if (std::is_signed<K>::value)
		return u ^ top;
	return u;
}

template <class K>
inline unsigned long long radixDigits(K key, int beginBit, int endBit)
{
	unsigned long long u = (unsigned long long)radixBits(key) >> beginBit;
	const int bits = endBit - beginBit;
	return bits >= 64 ? u : (u & ((1ull << bits) - 1ull));
}

//	Device sorts of at most this many keys sort by insertion (the same order: stable by the digits).
const int kSmallSort = 64;

//	The order that sorts keys[0..n) stably by bits [beginBit, endBit): a radix sort, eight bits a pass, of the keys'
//	bits with their indices.
template <class K>
inline void radixOrder(const K* keys, int n, int beginBit, int endBit, b4_Array<unsigned int>& order)
{
	typedef decltype(radixBits(K())) U;
	b4_Array<U> k0((size_t)n), k1((size_t)n);
	b4_Array<unsigned int> i0((size_t)n), i1((size_t)n);
	for (int i = 0; i < n; i++)
	{
		k0[(size_t)i] = radixBits(keys[i]);
		i0[(size_t)i] = (unsigned int)i;
	}
	for (int shift = beginBit; shift < endBit; shift += 8)
	{
		const int rem = endBit - shift;
		const int bits = rem < 8 ? rem : 8;
		const U mask = (U)((1u << bits) - 1u);
		size_t start[257] = {};
		for (int i = 0; i < n; i++)
			start[((k0[(size_t)i] >> shift) & mask) + 1]++;
		for (int d = 0; d < 256; d++)
			start[d + 1] += start[d];
		for (int i = 0; i < n; i++)
		{
			const size_t at = start[(k0[(size_t)i] >> shift) & mask]++;
			k1[at] = k0[(size_t)i];
			i1[at] = i0[(size_t)i];
		}
		k0.swap(k1);
		i0.swap(i1);
	}
	order.swap(i0);
}

//	The same with b4_StableSort (the block-wide sort, of a few keys).
template <class K>
inline void sortedOrder(const K* keys, int n, int beginBit, int endBit, b4_Array<int>& order)
{
	order.resize((size_t)n);
	for (int i = 0; i < n; i++)
		order[(size_t)i] = i;
	b4_StableSort(order.begin(), order.end(), [&](int a, int b) {
		return radixDigits(keys[a], beginBit, endBit) < radixDigits(keys[b], beginBit, endBit);
	});
}
}  // namespace detail

struct DeviceRadixSort
{
	template <class K, class V, class N>
	static cudaError_t SortPairs(void* temp, size_t& tempBytes, const K* keysIn, K* keysOut, const V* valuesIn, V* valuesOut,
								 N count, int beginBit = 0, int endBit = (int)sizeof(K) * 8, cudaStream_t = 0)
	{
		if (!temp)
		{
			tempBytes = 16;  //	(not used, but a caller allocates it before sorting)
			return cudaSuccess;
		}
		const int n = (int)count;
		if (n <= detail::kSmallSort)
		{
			//	(a few keys: a stable insertion sort of their digits, in place of the passes over 256 buckets)
			unsigned long long digits[detail::kSmallSort];
			K keys[detail::kSmallSort];
			V values[detail::kSmallSort];
			for (int i = 0; i < n; i++)
			{
				const unsigned long long d = detail::radixDigits(keysIn[i], beginBit, endBit);
				int j = i;
				for (; j > 0 && digits[j - 1] > d; j--)
				{
					digits[j] = digits[j - 1];
					keys[j] = keys[j - 1];
					values[j] = values[j - 1];
				}
				digits[j] = d;
				keys[j] = keysIn[i];
				values[j] = valuesIn[i];
			}
			for (int i = 0; i < n; i++)
			{
				keysOut[i] = keys[i];
				valuesOut[i] = values[i];
			}
			return cudaSuccess;
		}
		b4_Array<unsigned int> order;
		detail::radixOrder(keysIn, n, beginBit, endBit, order);
		b4_Array<K> keys((size_t)n);
		b4_Array<V> values((size_t)n);
		for (int i = 0; i < n; i++)
		{
			keys[(size_t)i] = keysIn[order[(size_t)i]];
			values[(size_t)i] = valuesIn[order[(size_t)i]];
		}
		for (int i = 0; i < n; i++)
		{
			keysOut[i] = keys[(size_t)i];
			valuesOut[i] = values[(size_t)i];
		}
		return cudaSuccess;
	}
	template <class K, class N>
	static cudaError_t SortKeys(void* temp, size_t& tempBytes, const K* keysIn, K* keysOut, N count, int beginBit = 0,
								int endBit = (int)sizeof(K) * 8, cudaStream_t = 0)
	{
		if (!temp)
		{
			tempBytes = 16;
			return cudaSuccess;
		}
		const int n = (int)count;
		b4_Array<unsigned int> order;
		detail::radixOrder(keysIn, n, beginBit, endBit, order);
		b4_Array<K> keys((size_t)n);
		for (int i = 0; i < n; i++)
			keys[(size_t)i] = keysIn[order[(size_t)i]];
		for (int i = 0; i < n; i++)
			keysOut[i] = keys[(size_t)i];
		return cudaSuccess;
	}
};

struct DeviceScan
{
	template <class In, class Out, class N>
	static cudaError_t InclusiveSum(void* temp, size_t& tempBytes, In in, Out out, N count, cudaStream_t = 0)
	{
		if (!temp)
		{
			tempBytes = 16;
			return cudaSuccess;
		}
		typename std::remove_reference<decltype(*out)>::type sum{};
		for (N i = 0; i < count; i++)
		{
			sum = sum + in[i];
			out[i] = sum;
		}
		return cudaSuccess;
	}
	template <class In, class Out, class N>
	static cudaError_t ExclusiveSum(void* temp, size_t& tempBytes, In in, Out out, N count, cudaStream_t = 0)
	{
		if (!temp)
		{
			tempBytes = 16;
			return cudaSuccess;
		}
		typename std::remove_reference<decltype(*out)>::type sum{};
		for (N i = 0; i < count; i++)
		{
			const auto v = in[i];
			out[i] = sum;
			sum = sum + v;
		}
		return cudaSuccess;
	}
};

//	Thread t holds keys[t * ITEMS .. (t + 1) * ITEMS) of the block (a blocked arrangement), before and after.
template <class K, int THREADS, int ITEMS, class V = NullType, int RADIX_BITS = 4, bool MEMOIZE = true, int... Rest>
class BlockRadixSort
{
public:
	struct TempStorage
	{
		K keys[THREADS * ITEMS];
		V values[THREADS * ITEMS];
	};
	explicit BlockRadixSort(TempStorage& temp) : m_temp(temp) {}

	void Sort(K (&keys)[ITEMS], V (&values)[ITEMS], int beginBit = 0, int endBit = (int)sizeof(K) * 8)
	{
		const int t = (int)((threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x);
		for (int i = 0; i < ITEMS; i++)
		{
			m_temp.keys[t * ITEMS + i] = keys[i];
			m_temp.values[t * ITEMS + i] = values[i];
		}
		__syncthreads();
		if (t == 0)
		{
			b4_Array<int> order;
			detail::sortedOrder(m_temp.keys, THREADS * ITEMS, beginBit, endBit, order);
			b4_Array<K> k((size_t)(THREADS * ITEMS));
			b4_Array<V> v((size_t)(THREADS * ITEMS));
			for (int i = 0; i < THREADS * ITEMS; i++)
			{
				k[(size_t)i] = m_temp.keys[i];
				v[(size_t)i] = m_temp.values[i];
			}
			for (int i = 0; i < THREADS * ITEMS; i++)
			{
				m_temp.keys[i] = k[(size_t)order[(size_t)i]];
				m_temp.values[i] = v[(size_t)order[(size_t)i]];
			}
		}
		__syncthreads();
		for (int i = 0; i < ITEMS; i++)
		{
			keys[i] = m_temp.keys[t * ITEMS + i];
			values[i] = m_temp.values[t * ITEMS + i];
		}
		__syncthreads();  //	(before the storage is used again)
	}

private:
	TempStorage& m_temp;
};

template <class T, int THREADS, int... Rest>
class BlockReduce
{
public:
	struct TempStorage
	{
		T values[THREADS];
		T total;
	};
	explicit BlockReduce(TempStorage& temp) : m_temp(temp) {}

	//	The sum (valid in thread 0, as CUB's; here in every thread).
	T Sum(T input)
	{
		const int t = (int)((threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x);
		m_temp.values[t] = input;
		__syncthreads();
		if (t == 0)
		{
			T sum = m_temp.values[0];
			for (int i = 1; i < THREADS; i++)
				sum = sum + m_temp.values[i];
			m_temp.total = sum;
		}
		__syncthreads();
		const T total = m_temp.total;
		__syncthreads();
		return total;
	}

private:
	TempStorage& m_temp;
};
}  // namespace cub

#endif  //B4_CPU_CUB_CUH
