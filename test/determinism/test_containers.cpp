// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
Bullet 4 — Zero-STL, zero-exception, zero-RTTI container & utility unit tests.
Verifies b4_Array, b4_Span, b4_HashMap, b4_TempAllocator, b4_Sort, b4_StableSort,
and b4_Status.
*/

#include "bullet4/common/array.h"
#include "bullet4/common/hash_map.h"
#include "bullet4/common/sort.h"
#include "bullet4/common/span.h"
#include "bullet4/common/status.h"
#include "bullet4/common/string.h"
#include "bullet4/common/temp_allocator.h"

#include <cstdio>
#include <cstdlib>

namespace
{

void check(bool cond, const char* msg)
{
	if (!cond)
	{
		std::fprintf(stderr, "FAIL test_containers: %s\n", msg);
		std::exit(1);
	}
}

struct Pair
{
	int key;
	int order;
};

}  // namespace

int main()
{
	// 1. b4_Array + b4_Span
	{
		b4_Array<int> a;
		check(a.empty() && a.size() == 0, "array initially empty");
		for (int i = 0; i < 64; ++i)
			a.push_back(i * 3);
		check(a.size() == 64 && a.front() == 0 && a.back() == 189, "array push_back");

		int sum = 0;
		for (int v : a)
			sum += v;
		check(sum == 3 * 63 * 64 / 2, "array range-for");

		b4_Span<const int> sp = a.span().subspan(10, 5);
		check(sp.size() == 5 && sp[0] == 30 && sp[4] == 42, "span subspan");

		b4_Array<int> b(a);
		check(b.size() == 64 && b[17] == 51, "array copy");
		b4_Array<int> c(static_cast<b4_Array<int>&&>(b));
		check(c.size() == 64 && b.empty(), "array move");

		a.resizeNoInit(128);
		check(a.size() == 128, "array resizeNoInit");
	}

	// 2. b4_HashMap (deterministic insertion-order iteration + O(1) lookup)
	{
		b4_HashMap<int, int> m;
		for (int i = 0; i < 100; ++i)
		{
			const int k = (i * 73) % 100;
			bool inserted = false;
			m.insertIfAbsent(k, i * 10, &inserted);
			check(inserted, "hash_map insert");
		}
		check(m.size() == 100, "hash_map size");
		for (int i = 0; i < 100; ++i)
		{
			const int k = (i * 73) % 100;
			int* v = m.find(k);
			check(v && *v == i * 10, "hash_map find");
		}
		check(m.find(999) == nullptr, "hash_map miss");

		// Iteration order must match exact insertion order across every platform/compiler.
		int idx = 0;
		for (const auto& entry : m)
		{
			check(entry.key == (idx * 73) % 100 && entry.value == idx * 10, "hash_map deterministic order");
			++idx;
		}
		check(idx == 100, "hash_map iterated all");

		// Erase preserves deterministic order and removes element.
		check(m.erase(73), "hash_map erase present");
		check(!m.erase(73), "hash_map erase missing");
		check(m.size() == 99 && !m.contains(73), "hash_map size after erase");
		idx = 0;
		for (const auto& entry : m)
		{
			if (idx == 1)
				++idx;  // 73 was inserted at idx == 1
			check(entry.key == (idx * 73) % 100 && entry.value == idx * 10, "hash_map order after erase");
			++idx;
		}
	}

	// 2b. b4_String + b4_HashMap<b4_String, int>
	{
		b4_String empty;
		check(empty.empty() && empty.size() == 0 && empty == "", "string empty");
		b4_String s = b4_String("size.") + "WarmContact";
		check(s == "size.WarmContact" && s.size() == 16, "string concat");
		b4_String f = b4_String::format("joints.soft.%d.%d", 2, 8);
		check(f == "joints.soft.2.8", "string format");
		b4_HashMap<b4_String, int> sm;
		sm[s] = 42;
		sm[f] = 99;
		check(sm.find("size.WarmContact") && *sm.find("size.WarmContact") == 42, "string map lookup 1");
		check(sm.find("joints.soft.2.8") && *sm.find("joints.soft.2.8") == 99, "string map lookup 2");
	}

	// 3. b4_TempAllocator + b4_TempScope
	{
		b4_TempAllocator arena(4096);
		check(arena.used() == 0 && arena.capacity() == 4096, "arena init");
		{
			b4_TempScope scope(arena);
			b4_Span<float> s1 = arena.allocateArray<float>(64);
			check(s1.size() == 64 && arena.used() >= 256, "arena alloc 1");
			s1[0] = 1.f;
			s1[63] = 2.f;
		}
		check(arena.used() == 0, "arena scope unwind");
	}

	// 4. b4_Sort + b4_StableSort
	{
		b4_Array<int> vals;
		for (int i = 0; i < 200; ++i)
			vals.push_back((i * 137 + 19) % 97);
		b4_Sort(vals.begin(), vals.end());
		for (size_t i = 1; i < vals.size(); ++i)
			check(vals[i - 1] <= vals[i], "b4_Sort sorted");

		b4_Array<Pair> pairs;
		for (int i = 0; i < 120; ++i)
			pairs.push_back(Pair{i % 7, i});
		b4_StableSort(pairs.begin(), pairs.end(), [](const Pair& a, const Pair& b) { return a.key < b.key; });
		for (size_t i = 1; i < pairs.size(); ++i)
		{
			check(pairs[i - 1].key <= pairs[i].key, "b4_StableSort keys");
			if (pairs[i - 1].key == pairs[i].key)
				check(pairs[i - 1].order < pairs[i].order, "b4_StableSort stability");
		}
	}

	// 5. b4_Status
	{
		b4_ClearLastError();
		check(b4_GetLastErrorStatus() == B4_OK, "status clear");
		b4_SetErrorCallback([](b4_Status, const char*) {});  // silence log in unit test
		b4_ReportError(B4_ERR_INVALID_ARG, "test invalid arg");
		check(b4_GetLastErrorStatus() == B4_ERR_INVALID_ARG, "status recorded");
		b4_SetErrorCallback(nullptr);
		b4_ClearLastError();
	}

	std::printf("ALL CONTAINER TESTS PASSED\n");
	return 0;
}
