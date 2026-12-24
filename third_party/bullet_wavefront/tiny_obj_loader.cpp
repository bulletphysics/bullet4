//
// Copyright 2012-2013, Syoyo Fujita.
//
// Licensed under 2-clause BSD liecense.
//

// Erwin Coumans: improved performance, especially in debug mode on Visual Studio (25sec -> 4sec)
//
// Geometry-only adaptation for Metamorphysics. See README.md and LICENSE.txt.
#include "tiny_obj_loader.h"

#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace bt_tinyobj
{
namespace
{
//See http://stackoverflow.com/questions/6089231/getting-std-ifstream-to-handle-lf-cr-and-crlf
std::istream& safeGetline(std::istream& is, std::string& t)
{
	t.clear();

	// The characters in the stream are read one-by-one using a std::streambuf.
	// That is faster than reading them one-by-one using the std::istream.
	// Code that uses streambuf this way must be guarded by a sentry object.
	// The sentry object performs various tasks,
	// such as thread synchronization and updating the stream state.

	std::istream::sentry se(is, true);
	std::streambuf* sb = is.rdbuf();

	for (;;)
	{
		int c = sb->sbumpc();
		switch (c)
		{
			case '\n':
				return is;
			case '\r':
				if (sb->sgetc() == '\n')
					sb->sbumpc();
				return is;
			case EOF:
				// Also handle the case when the last line has no line ending
				if (t.empty())
					is.setstate(std::ios::eofbit);
				return is;
			default:
				t += (char)c;
		}
	}
}

static inline bool isSpace(const char c)
{
	return (c == ' ') || (c == '\t');
}

static inline bool isNewLine(const char c)
{
	return (c == '\r') || (c == '\n') || (c == '\0');
}

// Make index zero-base, and also support relative index.
static inline bool fixIndex(int idx, int n, int* ret)
{
	if (!ret)
	{
		return false;
	}

	if (idx > 0)
	{
		(*ret) = idx - 1;
		return true;
	}

	if (idx == 0)
	{
		// zero is not allowed according to the spec.
		return false;
	}

	if (idx < 0)
	{
		(*ret) = n + idx;  // negative value = relative
		return true;
	}

	return false;  // never reach here.
}

// Read one nonzero index without accepting partial conversions or integer overflow.
static bool parseIndex(const char*& token, int& index)
{
	if (isSpace(*token)) return false;
	char* end;
	errno = 0;
	long value = std::strtol(token, &end, 10);
	if (errno == ERANGE || value < INT_MIN || value > INT_MAX || value == 0) return false;
	index = static_cast<int>(value);
	token = end;
	return true;
}

// Parse triples i, i/j/k, i//k, i/j. UV and normal indices never split a simulation vertex.
static bool parseTriple(const char*& token, int vsize, int& vertex)
{
	int index;
	if (!parseIndex(token, index) || !fixIndex(index, vsize, &vertex) || vertex < 0 || vertex >= vsize)
		return false;
	if (*token == '/')
	{
		++token;
		if (*token != '/' && !parseIndex(token, index)) return false;
		if (*token == '/')
		{
			++token;
			if (!parseIndex(token, index)) return false;
		}
	}
	return isSpace(*token) || isNewLine(*token) || *token == '#';
}
}  // namespace

mesh_t LoadObj(std::istream& input)
{
	mesh_t mesh;
	std::string linebuf;
	size_t line = 0;
	while (input.peek() != EOF)
	{
		safeGetline(input, linebuf);
		++line;
		auto invalid = [line](const char* reason) {
			return std::invalid_argument("OBJ line " + std::to_string(line) + ": " + reason);
		};
		if (linebuf.find('\0') != std::string::npos) throw invalid("embedded NUL");
		const char* token = linebuf.c_str();
		token += std::strspn(token, " \t");
		if (token[0] == '\0' || token[0] == '#') continue;

		if (token[0] == 'v' && (isSpace(token[1]) || isNewLine(token[1])))
		{
			if (mesh.vertices.size() / 3 >= INT_MAX) throw invalid("too many vertices");
			++token;
			for (int k = 0; k < 3; ++k)
			{
				char* end;
				float v = std::strtof(token, &end);
				if (token == end || !std::isfinite(v) || !(isSpace(*end) || isNewLine(*end) || *end == '#'))
					throw invalid("expected finite vertex coordinates");
				mesh.vertices.push_back(v);
				token = end;
			}
		}
		else if (token[0] == 'f' && (isSpace(token[1]) || isNewLine(token[1])))
		{
			++token;
			token += std::strspn(token, " \t");
			size_t count = 0;
			int first = -1, previous = -1;
			while (!isNewLine(*token) && *token != '#')
			{
				int vertex;
				if (!parseTriple(token, static_cast<int>(mesh.vertices.size() / 3), vertex))
					throw invalid("invalid face index");
				// Bullet's triangle fan, emitted directly in face order across all groups.
				if (count == 0) first = vertex;
				if (count >= 2) mesh.indices.insert(mesh.indices.end(), {first, previous, vertex});
				previous = vertex;
				++count;
				token += std::strspn(token, " \t");
			}
			// Some Bullet assets (samurai_monastry.obj) export loose edges as two-index faces.
			// Like the upstream loader, emit no triangles for these edges.
			if (count < 2) throw invalid("expected an edge or face");
		}
		// Ignore object names, material libraries and other non-geometry records.
	}
	if (input.bad()) throw std::runtime_error("Failed to read OBJ file");
	if (mesh.vertices.empty()) throw std::invalid_argument("OBJ file contains no vertices");
	return mesh;
}
}  // namespace bt_tinyobj
