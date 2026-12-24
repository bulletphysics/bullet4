// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
Bullet 4 — Zero-STL flat hash map with deterministic insertion-order iteration.

Entries are stored densely in a b4_Array<Entry> (so iteration is cache-friendly
and 100% deterministic across platforms/compilers) with a power-of-2 open-address
index table backed by Bullet 4's central aligned allocator.
*/
#ifndef B4_COMMON_HASH_MAP_H
#define B4_COMMON_HASH_MAP_H

#include "bullet4/common/array.h"

#include <cstdint>

namespace b4_hash_detail
{
template <typename K, typename = void>
struct HasGetHash : std::false_type {};
template <typename K>
struct HasGetHash<K, std::void_t<decltype(std::declval<const K&>().getHash())>> : std::true_type {};

template <typename K, typename = void>
struct HasEquals : std::false_type {};
template <typename K>
struct HasEquals<K, std::void_t<decltype(std::declval<const K&>().equals(std::declval<const K&>()))>> : std::true_type {};

template <typename K>
inline bool keysEqual(const K& a, const K& b)
{
	if constexpr (HasEquals<K>::value)
		return a.equals(b);
	else
		return a == b;
}
}  // namespace b4_hash_detail

template <typename K>
struct b4_DefaultHash
{
	uint64_t operator()(const K& key) const
	{
		if constexpr (b4_hash_detail::HasGetHash<K>::value)
		{
			return static_cast<uint64_t>(key.getHash());
		}
		else
		{
			// SplitMix64 finalizer on integer / trivially-copyable keys.
			uint64_t x = 0;
			if constexpr (sizeof(K) <= 8)
			{
				std::memcpy(&x, &key, sizeof(K));
			}
			else
			{
				const auto* p = reinterpret_cast<const unsigned char*>(&key);
				x = 14695981039346656037ull;
				for (size_t i = 0; i < sizeof(K); ++i)
				{
					x ^= static_cast<uint64_t>(p[i]);
					x *= 1099511628211ull;
				}
			}
			x ^= x >> 30;
			x *= 0xbf58476d1ce4e5b9ull;
			x ^= x >> 27;
			x *= 0x94d049bb133111ebull;
			x ^= x >> 31;
			return x;
		}
	}
};

template <typename K, typename V, typename Hash = b4_DefaultHash<K>>
class b4_HashMap
{
public:
	struct Entry
	{
		K key;
		V value;
	};

private:
	static constexpr int32_t kEmpty = -1;

	b4_Array<Entry> m_entries;
	b4_Array<int32_t> m_buckets;  // power-of-2 table storing indices into m_entries
	Hash m_hash;

	void rehash(size_t bucketCount)
	{
		size_t cap = 16;
		while (cap < bucketCount)
			cap *= 2;
		m_buckets.assign(cap, kEmpty);
		const size_t mask = cap - 1;
		for (size_t i = 0; i < m_entries.size(); ++i)
		{
			size_t slot = static_cast<size_t>(m_hash(m_entries[i].key)) & mask;
			while (m_buckets[slot] != kEmpty)
				slot = (slot + 1) & mask;
			m_buckets[slot] = static_cast<int32_t>(i);
		}
	}

	void ensureCapacity(size_t nextEntries)
	{
		// Keep load factor <= 0.65.
		if (m_buckets.empty() || nextEntries * 10 >= m_buckets.size() * 6)
			rehash(nextEntries * 2 + 16);
	}

public:
	b4_HashMap() = default;

	size_t size() const { return m_entries.size(); }
	bool empty() const { return m_entries.empty(); }

	Entry* begin() { return m_entries.begin(); }
	Entry* end() { return m_entries.end(); }
	const Entry* begin() const { return m_entries.begin(); }
	const Entry* end() const { return m_entries.end(); }

	void reserve(size_t count)
	{
		m_entries.reserve(count);
		if (count > 0)
			ensureCapacity(count);
	}

	void clear()
	{
		m_entries.clear();
		if (!m_buckets.empty())
			m_buckets.assign(m_buckets.size(), kEmpty);
	}

	V* find(const K& key)
	{
		if (m_buckets.empty())
			return nullptr;
		const size_t mask = m_buckets.size() - 1;
		size_t slot = static_cast<size_t>(m_hash(key)) & mask;
		while (m_buckets[slot] != kEmpty)
		{
			Entry& e = m_entries[static_cast<size_t>(m_buckets[slot])];
			if (b4_hash_detail::keysEqual(e.key, key))
				return &e.value;
			slot = (slot + 1) & mask;
		}
		return nullptr;
	}

	const V* find(const K& key) const
	{
		if (m_buckets.empty())
			return nullptr;
		const size_t mask = m_buckets.size() - 1;
		size_t slot = static_cast<size_t>(m_hash(key)) & mask;
		while (m_buckets[slot] != kEmpty)
		{
			const Entry& e = m_entries[static_cast<size_t>(m_buckets[slot])];
			if (b4_hash_detail::keysEqual(e.key, key))
				return &e.value;
			slot = (slot + 1) & mask;
		}
		return nullptr;
	}

	bool contains(const K& key) const { return find(key) != nullptr; }

	bool erase(const K& key)
	{
		if (m_buckets.empty())
			return false;
		const size_t mask = m_buckets.size() - 1;
		size_t slot = static_cast<size_t>(m_hash(key)) & mask;
		while (m_buckets[slot] != kEmpty)
		{
			const size_t idx = static_cast<size_t>(m_buckets[slot]);
			if (b4_hash_detail::keysEqual(m_entries[idx].key, key))
			{
				// Shift left to preserve deterministic insertion order, then rebuild buckets.
				for (size_t i = idx; i + 1 < m_entries.size(); ++i)
					m_entries[i] = static_cast<Entry&&>(m_entries[i + 1]);
				m_entries.pop_back();
				m_buckets.assign(m_buckets.size(), kEmpty);
				for (size_t i = 0; i < m_entries.size(); ++i)
				{
					size_t s = static_cast<size_t>(m_hash(m_entries[i].key)) & mask;
					while (m_buckets[s] != kEmpty)
						s = (s + 1) & mask;
					m_buckets[s] = static_cast<int32_t>(i);
				}
				return true;
			}
			slot = (slot + 1) & mask;
		}
		return false;
	}

	// Inserts or overwrites value for key (also compatible with Bullet3 b4_HashMap::insert).
	void insert(const K& key, const V& value)
	{
		ensureCapacity(m_entries.size() + 1);
		const size_t mask = m_buckets.size() - 1;
		size_t slot = static_cast<size_t>(m_hash(key)) & mask;
		while (m_buckets[slot] != kEmpty)
		{
			Entry& e = m_entries[static_cast<size_t>(m_buckets[slot])];
			if (b4_hash_detail::keysEqual(e.key, key))
			{
				e.value = value;
				return;
			}
			slot = (slot + 1) & mask;
		}
		const int32_t idx = static_cast<int32_t>(m_entries.size());
		m_entries.push_back(Entry{key, value});
		m_buckets[slot] = idx;
	}

	// Inserts if absent; returns pointer to value (existing or newly inserted).
	V* insertIfAbsent(const K& key, const V& value, bool* inserted = nullptr)
	{
		ensureCapacity(m_entries.size() + 1);
		const size_t mask = m_buckets.size() - 1;
		size_t slot = static_cast<size_t>(m_hash(key)) & mask;
		while (m_buckets[slot] != kEmpty)
		{
			Entry& e = m_entries[static_cast<size_t>(m_buckets[slot])];
			if (b4_hash_detail::keysEqual(e.key, key))
			{
				if (inserted)
					*inserted = false;
				return &e.value;
			}
			slot = (slot + 1) & mask;
		}
		const int32_t idx = static_cast<int32_t>(m_entries.size());
		m_entries.push_back(Entry{key, value});
		m_buckets[slot] = idx;
		if (inserted)
			*inserted = true;
		return &m_entries[static_cast<size_t>(idx)].value;
	}

	V& operator[](const K& key)
	{
		ensureCapacity(m_entries.size() + 1);
		const size_t mask = m_buckets.size() - 1;
		size_t slot = static_cast<size_t>(m_hash(key)) & mask;
		while (m_buckets[slot] != kEmpty)
		{
			Entry& e = m_entries[static_cast<size_t>(m_buckets[slot])];
			if (b4_hash_detail::keysEqual(e.key, key))
				return e.value;
			slot = (slot + 1) & mask;
		}
		const int32_t idx = static_cast<int32_t>(m_entries.size());
		m_entries.emplace_back(Entry{key, V()});
		m_buckets[slot] = idx;
		return m_entries[static_cast<size_t>(idx)].value;
	}
};

#endif  // B4_COMMON_HASH_MAP_H
