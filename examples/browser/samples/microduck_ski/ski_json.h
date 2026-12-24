// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// A small JSON reader for the tables: what it reads may come from the net, so it checks everything and never throws.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

namespace b4
{
namespace ski
{
class Json
{
public:
	enum class Type { Null, Bool, Number, String, Array, Object };
	Type type = Type::Null;
	bool boolean = false;
	double number = 0;
	std::string string;
	std::vector<Json> items;
	std::map<std::string, Json> members;

	const Json& operator[](const char* key) const
	{
		static const Json none;
		const auto it = members.find(key);
		return it == members.end() ? none : it->second;
	}
	bool isTrue() const { return type == Type::Bool && boolean; }
	bool isWhole(double lo, double hi) const { return type == Type::Number && number >= lo && number <= hi && number == double(int64_t(number)); }

	static bool parse(const std::string& text, Json& out)
	{
		const char *p = text.c_str(), *end = p + text.size();
		out = Json();
		if (!value(p, end, out, 0)) return false;
		skip(p, end);
		return p == end;
	}
	static std::string quote(const std::string& s)
	{
		static const char hex[] = "0123456789abcdef";
		std::string o = "\"";
		for (unsigned char c : s)
		{
			if (c == '"' || c == '\\') o += '\\';
			if (c < 0x20)
				o += std::string("\\u00") + hex[c >> 4] + hex[c & 15];
			else
				o += char(c);
		}
		return o + "\"";
	}

private:
	static void skip(const char*& p, const char* end)
	{
		while (p < end && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) ++p;
	}
	static bool word(const char*& p, const char* end, const char* w)
	{
		for (; *w; ++w, ++p)
			if (p >= end || *p != *w) return false;
		return true;
	}
	static bool text(const char*& p, const char* end, std::string& out)
	{
		if (p >= end || *p != '"') return false;
		for (++p; p < end && *p != '"'; ++p)
		{
			if (*p != '\\')
			{
				out += *p;
				continue;
			}
			if (++p >= end) return false;
			switch (*p)
			{
				case 'n': out += '\n'; break;
				case 't': out += '\t'; break;
				case 'r': out += '\r'; break;
				case 'b': out += '\b'; break;
				case 'f': out += '\f'; break;
				case 'u':
				{
					if (end - p < 5) return false;
					char h[5] = {p[1], p[2], p[3], p[4], 0}, *stop = nullptr;
					const long c = std::strtol(h, &stop, 16);
					if (stop != h + 4) return false;
					out += c < 128 ? char(c) : '?';  // (the game's letters are plain ASCII)
					p += 4;
					break;
				}
				default: out += *p;
			}
		}
		if (p >= end) return false;
		++p;
		return true;
	}
	static bool value(const char*& p, const char* end, Json& v, int depth)
	{
		skip(p, end);
		if (p >= end || depth > 16) return false;
		if (*p == '{' || *p == '[')
		{
			const bool object = *p == '{';
			const char close = object ? '}' : ']';
			v.type = object ? Type::Object : Type::Array;
			++p;
			skip(p, end);
			if (p < end && *p == close) return ++p, true;
			for (;;)
			{
				std::string key;
				if (object)
				{
					skip(p, end);
					if (!text(p, end, key)) return false;
					skip(p, end);
					if (p >= end || *p++ != ':') return false;
				}
				Json item;
				if (!value(p, end, item, depth + 1)) return false;
				if (object)
					v.members[key] = std::move(item);
				else
					v.items.push_back(std::move(item));
				skip(p, end);
				if (p >= end) return false;
				if (*p == close) return ++p, true;
				if (*p++ != ',') return false;
			}
		}
		if (*p == '"') return v.type = Type::String, text(p, end, v.string);
		if (*p == 't') return v.type = Type::Bool, v.boolean = true, word(p, end, "true");
		if (*p == 'f') return v.type = Type::Bool, word(p, end, "false");
		if (*p == 'n') return word(p, end, "null");
		std::string digits;
		while (p < end && ((*p >= '0' && *p <= '9') || *p == '-' || *p == '+' || *p == '.' || *p == 'e' || *p == 'E')) digits += *p++;
		char* stop = nullptr;
		v.type = Type::Number;
		v.number = std::strtod(digits.c_str(), &stop);
		return !digits.empty() && *stop == 0;
	}
};
}  // namespace ski
}  // namespace b4
