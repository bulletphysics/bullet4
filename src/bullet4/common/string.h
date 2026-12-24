// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
Bullet 4 — Zero-STL string backed by b4_Array<char>.

Avoids <string> and std::allocator in core engine code. Empty strings perform
zero allocations (c_str() returns ""). Implements getHash() and equals() so
b4_String works directly as a key in b4_HashMap<b4_String, V>.
*/
#ifndef B4_COMMON_STRING_H
#define B4_COMMON_STRING_H

#include "bullet4/common/array.h"

#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>

class b4_String
{
	b4_Array<char> m_buf;  // empty or (len + 1) NUL-terminated

public:
	b4_String() = default;

	b4_String(const char* s) { assign(s); }

	b4_String(const char* s, size_t n) { assign(s, n); }

	const char* c_str() const { return m_buf.empty() ? "" : m_buf.data(); }
	const char* data() const { return c_str(); }
	size_t size() const { return m_buf.empty() ? 0 : m_buf.size() - 1; }
	bool empty() const { return size() == 0; }
	void clear() { m_buf.clear(); }

	void assign(const char* s)
	{
		if (!s || !s[0])
		{
			m_buf.clear();
			return;
		}
		assign(s, std::strlen(s));
	}

	void assign(const char* s, size_t n)
	{
		if (!s || n == 0)
		{
			m_buf.clear();
			return;
		}
		m_buf.resizeNoInit(n + 1);
		std::memcpy(m_buf.data(), s, n);
		m_buf[n] = '\0';
	}

	void append(const char* s, size_t n)
	{
		if (!s || n == 0)
			return;
		const size_t cur = size();
		m_buf.resizeNoInit(cur + n + 1);
		std::memcpy(m_buf.data() + cur, s, n);
		m_buf[cur + n] = '\0';
	}

	void append(const char* s)
	{
		if (s && s[0])
			append(s, std::strlen(s));
	}

	b4_String& operator+=(const char* s)
	{
		append(s);
		return *this;
	}

	b4_String& operator+=(const b4_String& other)
	{
		append(other.c_str(), other.size());
		return *this;
	}

	bool equals(const b4_String& other) const
	{
		const size_t n = size();
		return n == other.size() && (n == 0 || std::memcmp(c_str(), other.c_str(), n) == 0);
	}

	uint64_t getHash() const
	{
		const unsigned char* p = reinterpret_cast<const unsigned char*>(c_str());
		const size_t n = size();
		uint64_t h = 14695981039346656037ull;
		for (size_t i = 0; i < n; ++i)
		{
			h ^= static_cast<uint64_t>(p[i]);
			h *= 1099511628211ull;
		}
		return h;
	}

	bool operator==(const b4_String& other) const { return equals(other); }
	bool operator!=(const b4_String& other) const { return !equals(other); }
	bool operator==(const char* s) const { return std::strcmp(c_str(), s ? s : "") == 0; }
	bool operator!=(const char* s) const { return !(*this == s); }
	bool operator<(const b4_String& other) const { return std::strcmp(c_str(), other.c_str()) < 0; }

	static b4_String format(const char* fmt, ...)
	{
		char stackBuf[256];
		va_list args;
		va_start(args, fmt);
		int needed = std::vsnprintf(stackBuf, sizeof(stackBuf), fmt ? fmt : "", args);
		va_end(args);
		if (needed <= 0)
			return b4_String();
		if (static_cast<size_t>(needed) < sizeof(stackBuf))
			return b4_String(stackBuf, static_cast<size_t>(needed));
		b4_String out;
		out.m_buf.resizeNoInit(static_cast<size_t>(needed) + 1);
		va_start(args, fmt);
		std::vsnprintf(out.m_buf.data(), out.m_buf.size(), fmt ? fmt : "", args);
		va_end(args);
		out.m_buf[static_cast<size_t>(needed)] = '\0';
		return out;
	}
};

inline b4_String operator+(const b4_String& a, const char* b)
{
	b4_String r(a);
	r += b;
	return r;
}

inline b4_String operator+(const char* a, const b4_String& b)
{
	b4_String r(a);
	r += b;
	return r;
}

#endif  // B4_COMMON_STRING_H
