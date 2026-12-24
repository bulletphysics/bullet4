// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// b4_pt_loaders.h: Zero-dependency C++ asset loaders for Bullet 4's C++/CUDA Path Tracer examples.
//   - Fast single-pass JSON parser + Base64 decoder for embedded-buffer glTF 2.0 (Cornell Box 2026 & Holiday Still Life)
//   - ZIP archive extractor (STORED + DEFLATE via stb_image's stbi_zlib_decode_noheader_malloc, with local-header fallback)
//   - Scanline OpenEXR HDR decoder (NONE, ZIPS, ZIP via stbi_zlib_decode_malloc + predictor/deinterleave + IEEE-754 half LUT)
//   - Belcour & Barla (2017) thin-film iridescence 256-entry reflectance LUT (KHR_materials_iridescence)
//   - Background curl downloader + live byte/file progress tracker sharing ~/.cache/tinyopengl3/casual-effects
#pragma once

#include "b4_example.h"

#include "stb_image/stb_image.h"
#include "visualizer/cuda/tiny_path_tracer.h"
#include "visualizer/opengl/tiny_gl_instancing_renderer.h"
#include "visualizer/opengl/tiny_opengl3_app.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)
#include <signal.h>
#include <strings.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace b4
{
namespace pt
{
constexpr float kPi = 3.14159265358979323846f;

inline float linearToSrgb(float x)
{
	const float c = std::clamp(x, 0.f, 1.f);
	return (c <= 0.0031308f) ? (12.92f * c) : (1.055f * std::pow(c, 1.f / 2.4f) - 0.055f);
}

inline uint16_t rdU16(const uint8_t* p) { return uint16_t(p[0]) | (uint16_t(p[1]) << 8); }
inline uint32_t rdU32(const uint8_t* p)
{
	return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}
inline int32_t rdI32(const uint8_t* p) { return static_cast<int32_t>(rdU32(p)); }
inline float rdF32(const uint8_t* p)
{
	float v = 0.f;
	std::memcpy(&v, p, 4);
	return v;
}

// ============================================================================
// 1. Minimal fast JSON parser (handles 97 MB embedded-buffer glTF smoothly)
// ============================================================================

struct Json
{
	enum class Type
	{
		Null,
		Bool,
		Number,
		String,
		Array,
		Object
	};
	Type type = Type::Null;
	bool bval = false;
	double nval = 0.0;
	std::string sval;
	std::vector<Json> arr;
	std::map<std::string, Json> obj;

	bool isNull() const { return type == Type::Null; }
	bool isObject() const { return type == Type::Object; }
	bool isArray() const { return type == Type::Array; }
	bool isString() const { return type == Type::String; }
	bool isNumber() const { return type == Type::Number; }
	bool isBool() const { return type == Type::Bool; }

	bool has(const std::string& k) const { return type == Type::Object && obj.find(k) != obj.end(); }
	const Json& at(const std::string& k) const
	{
		static const Json kNull;
		if (type != Type::Object) return kNull;
		auto it = obj.find(k);
		return (it != obj.end()) ? it->second : kNull;
	}
	const Json& at(size_t i) const
	{
		static const Json kNull;
		return (type == Type::Array && i < arr.size()) ? arr[i] : kNull;
	}
	double num(double def = 0.0) const { return isNumber() ? nval : def; }
	int asInt(int def = 0) const { return isNumber() ? int(std::llround(nval)) : def; }
	bool asBool(bool def = false) const { return isBool() ? bval : def; }
	const std::string& str() const { return sval; }
};

class JsonParser
{
public:
	JsonParser(const char* data, size_t len) : m_data(data), m_len(len) {}

	bool parse(Json& out)
	{
		skipWs();
		return parseValue(out);
	}

private:
	const char* m_data;
	size_t m_len;
	size_t m_pos = 0;

	void skipWs()
	{
		while (m_pos < m_len)
		{
			const unsigned char c = static_cast<unsigned char>(m_data[m_pos]);
			if (c == ' ' || c == '\t' || c == '\n' || c == '\r')
				++m_pos;
			else
				break;
		}
	}

	bool parseStringRaw(std::string& out)
	{
		if (m_pos >= m_len || m_data[m_pos] != '"') return false;
		++m_pos;
		const size_t start = m_pos;
		bool hasEscape = false;
		while (m_pos < m_len)
		{
			const char c = m_data[m_pos];
			if (c == '"')
			{
				if (!hasEscape)
				{
					out.assign(m_data + start, m_pos - start);
					++m_pos;
					return true;
				}
				break;
			}
			if (c == '\\')
			{
				hasEscape = true;
				m_pos += 2;
				continue;
			}
			++m_pos;
		}
		if (!hasEscape) return false;
		// Slow path with escape handling
		out.clear();
		out.reserve(m_pos - start);
		size_t i = start;
		while (i < m_len && m_data[i] != '"')
		{
			if (m_data[i] == '\\' && i + 1 < m_len)
			{
				const char e = m_data[++i];
				switch (e)
				{
					case '"': out.push_back('"'); break;
					case '\\': out.push_back('\\'); break;
					case '/': out.push_back('/'); break;
					case 'b': out.push_back('\b'); break;
					case 'f': out.push_back('\f'); break;
					case 'n': out.push_back('\n'); break;
					case 'r': out.push_back('\r'); break;
					case 't': out.push_back('\t'); break;
					case 'u':
						if (i + 4 < m_len)
						{
							unsigned cp = 0;
							for (int k = 1; k <= 4; ++k)
							{
								const char h = m_data[i + k];
								cp <<= 4;
								if (h >= '0' && h <= '9') cp |= unsigned(h - '0');
								else if (h >= 'a' && h <= 'f') cp |= unsigned(h - 'a' + 10);
								else if (h >= 'A' && h <= 'F') cp |= unsigned(h - 'A' + 10);
							}
							if (cp < 0x80) out.push_back(char(cp));
							i += 4;
						}
						break;
					default: out.push_back(e); break;
				}
				++i;
			}
			else
			{
				out.push_back(m_data[i++]);
			}
		}
		if (i >= m_len || m_data[i] != '"') return false;
		m_pos = i + 1;
		return true;
	}

	bool parseValue(Json& out)
	{
		skipWs();
		if (m_pos >= m_len) return false;
		const char c = m_data[m_pos];
		if (c == '{')
		{
			out.type = Json::Type::Object;
			++m_pos;
			skipWs();
			if (m_pos < m_len && m_data[m_pos] == '}')
			{
				++m_pos;
				return true;
			}
			while (m_pos < m_len)
			{
				skipWs();
				std::string key;
				if (!parseStringRaw(key)) return false;
				skipWs();
				if (m_pos >= m_len || m_data[m_pos] != ':') return false;
				++m_pos;
				Json val;
				if (!parseValue(val)) return false;
				out.obj.emplace(std::move(key), std::move(val));
				skipWs();
				if (m_pos < m_len && m_data[m_pos] == ',')
				{
					++m_pos;
					continue;
				}
				if (m_pos < m_len && m_data[m_pos] == '}')
				{
					++m_pos;
					return true;
				}
				return false;
			}
			return false;
		}
		if (c == '[')
		{
			out.type = Json::Type::Array;
			++m_pos;
			skipWs();
			if (m_pos < m_len && m_data[m_pos] == ']')
			{
				++m_pos;
				return true;
			}
			while (m_pos < m_len)
			{
				Json elem;
				if (!parseValue(elem)) return false;
				out.arr.push_back(std::move(elem));
				skipWs();
				if (m_pos < m_len && m_data[m_pos] == ',')
				{
					++m_pos;
					continue;
				}
				if (m_pos < m_len && m_data[m_pos] == ']')
				{
					++m_pos;
					return true;
				}
				return false;
			}
			return false;
		}
		if (c == '"')
		{
			out.type = Json::Type::String;
			return parseStringRaw(out.sval);
		}
		if (c == 't' && m_pos + 4 <= m_len && std::memcmp(m_data + m_pos, "true", 4) == 0)
		{
			out.type = Json::Type::Bool;
			out.bval = true;
			m_pos += 4;
			return true;
		}
		if (c == 'f' && m_pos + 5 <= m_len && std::memcmp(m_data + m_pos, "false", 5) == 0)
		{
			out.type = Json::Type::Bool;
			out.bval = false;
			m_pos += 5;
			return true;
		}
		if (c == 'n' && m_pos + 4 <= m_len && std::memcmp(m_data + m_pos, "null", 4) == 0)
		{
			out.type = Json::Type::Null;
			m_pos += 4;
			return true;
		}
		if (c == '-' || (c >= '0' && c <= '9'))
		{
			char* end = nullptr;
			out.type = Json::Type::Number;
			out.nval = std::strtod(m_data + m_pos, &end);
			if (end == m_data + m_pos) return false;
			m_pos = size_t(end - m_data);
			return true;
		}
		return false;
	}
};

inline bool parseJsonFile(const std::string& path, Json& out)
{
	std::ifstream f(path, std::ios::binary | std::ios::ate);
	if (!f) return false;
	const std::streamsize sz = f.tellg();
	if (sz <= 0) return false;
	f.seekg(0);
	std::string text(static_cast<size_t>(sz), '\0');
	if (!f.read(&text[0], sz)) return false;
	JsonParser p(text.data(), text.size());
	return p.parse(out);
}

// Fast Base64 decoder
inline std::vector<uint8_t> decodeBase64(const char* s, size_t len)
{
	static const int8_t kLut[256] = {
		-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
		-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
		-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
		-1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
		-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
		-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
		-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
		-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
	};
	std::vector<uint8_t> out;
	out.reserve((len * 3u) / 4u + 4u);
	uint32_t acc = 0;
	int bits = 0;
	for (size_t i = 0; i < len; ++i)
	{
		const int8_t v = kLut[static_cast<uint8_t>(s[i])];
		if (v < 0) continue;
		acc = (acc << 6) | uint32_t(v);
		bits += 6;
		if (bits >= 8)
		{
			bits -= 8;
			out.push_back(static_cast<uint8_t>((acc >> bits) & 0xffu));
		}
	}
	return out;
}

// ============================================================================
// 2. ZIP Extractor (STORED + DEFLATE via stb_image, local-header fallback)
// ============================================================================

using ProgressFn = std::function<void(const std::string& heading, const std::string& detail, float fraction)>;

inline bool extractZipToDir(const std::string& zipPath, const std::string& destDir, const ProgressFn& onProgress,
							const std::string& label)
{
	namespace fs = std::filesystem;
	std::ifstream f(zipPath, std::ios::binary | std::ios::ate);
	if (!f) return false;
	const std::streamsize sz = f.tellg();
	if (sz < 22) return false;
	f.seekg(0);
	std::vector<uint8_t> buf(static_cast<size_t>(sz));
	if (!f.read(reinterpret_cast<char*>(buf.data()), sz)) return false;

	// Locate End of Central Directory (PK\x05\x06)
	const size_t minPos = (buf.size() > 65557u) ? (buf.size() - 65557u) : 0u;
	size_t eocd = std::string::npos;
	for (size_t i = buf.size() - 22; i >= minPos; --i)
	{
		if (rdU32(buf.data() + i) == 0x06054b50u)
		{
			eocd = i;
			break;
		}
		if (i == 0) break;
	}
	if (eocd == std::string::npos) return false;

	const uint16_t totalEntries = rdU16(buf.data() + eocd + 10);
	size_t cdPos = rdU32(buf.data() + eocd + 16);

	struct ZipItem
	{
		std::string name;
		uint16_t cdMethod = 0;
		uint32_t cdCompSize = 0;
		uint32_t localOff = 0;
	};
	std::vector<ZipItem> items;
	items.reserve(totalEntries);
	for (uint16_t e = 0; e < totalEntries; ++e)
	{
		if (cdPos + 46 > buf.size() || rdU32(buf.data() + cdPos) != 0x02014b50u) break;
		const uint16_t method = rdU16(buf.data() + cdPos + 10);
		const uint32_t compSz = rdU32(buf.data() + cdPos + 20);
		const uint16_t nameLen = rdU16(buf.data() + cdPos + 28);
		const uint16_t extraLen = rdU16(buf.data() + cdPos + 30);
		const uint16_t commLen = rdU16(buf.data() + cdPos + 32);
		const uint32_t localOff = rdU32(buf.data() + cdPos + 42);
		if (cdPos + 46 + nameLen > buf.size()) break;
		std::string name(reinterpret_cast<const char*>(buf.data() + cdPos + 46), nameLen);
		cdPos += 46 + nameLen + extraLen + commLen;
		for (char& ch : name)
			if (ch == '\\') ch = '/';
		items.push_back({std::move(name), method, compSz, localOff});
	}

	std::error_code ec;
	fs::create_directories(destDir, ec);
	const fs::path rootCanon = fs::weakly_canonical(destDir, ec);
	auto lastUi = std::chrono::steady_clock::now();

	for (size_t idx = 0; idx < items.size(); ++idx)
	{
		const auto& it = items[idx];
		if (it.name.empty() || it.name.find("..") != std::string::npos) continue;
		const fs::path target = fs::weakly_canonical(rootCanon / it.name, ec);
		if (target.string().rfind(rootCanon.string(), 0) != 0) continue;
		if (it.name.back() == '/')
		{
			fs::create_directories(target, ec);
			continue;
		}
		const size_t lo = it.localOff;
		if (lo + 30 > buf.size() || rdU32(buf.data() + lo) != 0x04034b50u) continue;
		const uint16_t lMethod = rdU16(buf.data() + lo + 8);
		const uint32_t lCompSize = rdU32(buf.data() + lo + 18) ? rdU32(buf.data() + lo + 18) : it.cdCompSize;
		const uint16_t lNameLen = rdU16(buf.data() + lo + 26);
		const uint16_t lExtraLen = rdU16(buf.data() + lo + 28);
		const size_t dataStart = lo + 30u + lNameLen + lExtraLen;
		if (dataStart + lCompSize > buf.size()) continue;

		fs::create_directories(target.parent_path(), ec);
		std::ofstream out(target, std::ios::binary);
		if (!out) continue;

		if (lMethod == 0)
		{
			out.write(reinterpret_cast<const char*>(buf.data() + dataStart), static_cast<std::streamsize>(lCompSize));
		}
		else if (lMethod == 8)
		{
			int outLen = 0;
			char* decoded = stbi_zlib_decode_noheader_malloc(reinterpret_cast<const char*>(buf.data() + dataStart),
															 int(lCompSize), &outLen);
			if (decoded && outLen > 0)
			{
				out.write(decoded, static_cast<std::streamsize>(outLen));
			}
			if (decoded) stbi_image_free(decoded);
		}

		const auto now = std::chrono::steady_clock::now();
		if (onProgress && (idx + 1 == items.size() ||
						   std::chrono::duration<double>(now - lastUi).count() > 0.08))
		{
			lastUi = now;
			const float frac = float(idx + 1) / float(std::max<size_t>(1, items.size()));
			char det[96];
			std::snprintf(det, sizeof(det), "%zu / %zu files (%.0f%%)", idx + 1, items.size(), frac * 100.f);
			onProgress(label, det, frac);
		}
	}
	return true;
}

// ============================================================================
// 3. Scanline OpenEXR HDR Decoder (NONE=0, ZIPS=2, ZIP=3; HALF & FLOAT RGB)
// ============================================================================

inline const std::array<float, 65536>& halfToFloatTable()
{
	static std::array<float, 65536> tbl;
	static bool ready = false;
	if (ready) return tbl;
	for (uint32_t h = 0; h < 65536u; ++h)
	{
		const uint32_t s = (h & 0x8000u) << 16;
		uint32_t e = (h >> 10) & 0x1fu;
		uint32_t m = h & 0x03ffu;
		uint32_t u = 0;
		if (e == 0)
		{
			if (m == 0)
			{
				u = s;
			}
			else
			{
				int exp = -14;
				while ((m & 0x0400u) == 0)
				{
					m <<= 1;
					--exp;
				}
				m &= 0x03ffu;
				u = s | (uint32_t(exp + 127) << 23) | (m << 13);
			}
		}
		else if (e == 31)
		{
			u = s | 0x7f800000u | (m << 13);
		}
		else
		{
			u = s | ((e - 15u + 127u) << 23) | (m << 13);
		}
		float f = 0.f;
		std::memcpy(&f, &u, 4);
		tbl[h] = f;
	}
	ready = true;
	return tbl;
}

inline bool decodeExrRgb(const std::string& path, std::vector<float>& outRgb, int& outW, int& outH)
{
	std::ifstream f(path, std::ios::binary | std::ios::ate);
	if (!f) return false;
	const std::streamsize sz = f.tellg();
	if (sz < 32) return false;
	f.seekg(0);
	std::vector<uint8_t> bytes(static_cast<size_t>(sz));
	if (!f.read(reinterpret_cast<char*>(bytes.data()), sz)) return false;

	if (rdU32(bytes.data()) != 20000630u) return false;
	size_t pos = 8;
	auto readCString = [&]() -> std::string {
		const size_t start = pos;
		while (pos < bytes.size() && bytes[pos] != 0) ++pos;
		std::string s(reinterpret_cast<const char*>(bytes.data() + start), pos - start);
		if (pos < bytes.size()) ++pos;
		return s;
	};

	struct ExrChan
	{
		std::string name;
		int pixelType = 1;  // 0=UINT, 1=HALF, 2=FLOAT
		int bytesPerSample = 2;
		int target = -1;    // 0=R, 1=G, 2=B
	};
	int compression = 0;
	int dw[4] = {0, 0, 0, 0};
	std::vector<ExrChan> channels;

	while (pos < bytes.size())
	{
		const std::string name = readCString();
		if (name.empty()) break;
		const std::string type = readCString();
		(void)type;
		if (pos + 4 > bytes.size()) return false;
		const int32_t attrSz = rdI32(bytes.data() + pos);
		pos += 4;
		if (attrSz < 0 || pos + size_t(attrSz) > bytes.size()) return false;
		const size_t valEnd = pos + size_t(attrSz);

		if (name == "compression" && attrSz >= 1)
		{
			compression = bytes[pos];
		}
		else if (name == "dataWindow" && attrSz >= 16)
		{
			for (int k = 0; k < 4; ++k) dw[k] = rdI32(bytes.data() + pos + size_t(k) * 4u);
		}
		else if (name == "channels")
		{
			size_t cp = pos;
			while (cp < valEnd && bytes[cp] != 0)
			{
				const size_t cs = cp;
				while (cp < valEnd && bytes[cp] != 0) ++cp;
				std::string cname(reinterpret_cast<const char*>(bytes.data() + cs), cp - cs);
				++cp;
				if (cp + 16 > valEnd) break;
				const int pt = rdI32(bytes.data() + cp);
				cp += 16;
				ExrChan ch;
				ch.name = cname;
				ch.pixelType = pt;
				ch.bytesPerSample = (pt == 1) ? 2 : 4;
				if (cname == "R" || cname == "r") ch.target = 0;
				else if (cname == "G" || cname == "g") ch.target = 1;
				else if (cname == "B" || cname == "b") ch.target = 2;
				channels.push_back(std::move(ch));
			}
		}
		pos = valEnd;
	}

	const int width = dw[2] - dw[0] + 1;
	const int height = dw[3] - dw[1] + 1;
	if (width <= 0 || height <= 0 || (compression != 0 && compression != 2 && compression != 3)) return false;

	const int linesPerBlock = (compression == 3) ? 16 : 1;
	const int numBlocks = (height + linesPerBlock - 1) / linesPerBlock;
	if (pos + size_t(numBlocks) * 8u > bytes.size()) return false;
	std::vector<uint64_t> offsets(static_cast<size_t>(numBlocks));
	for (int b = 0; b < numBlocks; ++b)
	{
		const uint64_t lo = rdU32(bytes.data() + pos);
		const uint64_t hi = rdU32(bytes.data() + pos + 4);
		offsets[size_t(b)] = lo | (hi << 32);
		pos += 8;
	}

	outRgb.assign(size_t(width) * size_t(height) * 3u, 0.f);
	const auto& halfTbl = halfToFloatTable();
	std::vector<uint8_t> deinterleaved;

	for (int b = 0; b < numBlocks; ++b)
	{
		const uint64_t off = offsets[size_t(b)];
		if (off + 8 > bytes.size()) continue;
		const int y0 = rdI32(bytes.data() + off) - dw[1];
		const int dataSize = rdI32(bytes.data() + off + 4);
		if (dataSize <= 0 || off + 8 + size_t(dataSize) > bytes.size()) continue;
		const int lines = std::min(linesPerBlock, height - y0);

		const uint8_t* raw = bytes.data() + off + 8;
		const uint8_t* uncompPtr = raw;
		size_t uncompLen = size_t(dataSize);

		if (compression != 0)
		{
			int decLen = 0;
			char* dec = stbi_zlib_decode_malloc(reinterpret_cast<const char*>(raw), dataSize, &decLen);
			if (!dec || decLen <= 0)
			{
				if (dec) stbi_image_free(dec);
				continue;
			}
			// 1. Predictor reconstruction
			uint8_t* src = reinterpret_cast<uint8_t*>(dec);
			for (int i = 1; i < decLen; ++i)
				src[i] = static_cast<uint8_t>((int(src[i - 1]) + int(src[i]) - 128) & 0xff);
			// 2. Deinterleave even/odd bytes
			deinterleaved.resize(static_cast<size_t>(decLen));
			const int half = (decLen + 1) >> 1;
			int t1 = 0, t2 = half;
			for (int i = 0; i < decLen; i += 2)
			{
				deinterleaved[size_t(i)] = src[t1++];
				if (i + 1 < decLen) deinterleaved[size_t(i + 1)] = src[t2++];
			}
			stbi_image_free(dec);
			uncompPtr = deinterleaved.data();
			uncompLen = deinterleaved.size();
		}

		size_t uoff = 0;
		for (int ly = 0; ly < lines; ++ly)
		{
			const size_t rowBase = size_t(y0 + ly) * size_t(width) * 3u;
			for (const auto& ch : channels)
			{
				const size_t rowBytes = size_t(width) * size_t(ch.bytesPerSample);
				if (uoff + rowBytes > uncompLen) break;
				if (ch.target >= 0)
				{
					if (ch.pixelType == 1)
					{
						for (int x = 0; x < width; ++x)
							outRgb[rowBase + size_t(x) * 3u + size_t(ch.target)] =
								halfTbl[rdU16(uncompPtr + uoff + size_t(x) * 2u)];
					}
					else if (ch.pixelType == 2)
					{
						for (int x = 0; x < width; ++x)
							outRgb[rowBase + size_t(x) * 3u + size_t(ch.target)] =
								rdF32(uncompPtr + uoff + size_t(x) * 4u);
					}
				}
				uoff += rowBytes;
			}
		}
	}
	outW = width;
	outH = height;
	return true;
}

// ============================================================================
// 4. Belcour & Barla (2017) thin-film iridescence LUT + embedded glTF 2.0 loader
// ============================================================================

inline std::vector<float> filmReflectance(const float f0[3], double ior, double thicknessNm, double factor)
{
	constexpr int kN = 256;
	std::vector<float> out(size_t(kN) * 3u);
	double metalIor[3];
	for (int c = 0; c < 3; ++c)
	{
		const double sb = std::sqrt(std::clamp(double(f0[c]), 0.0, 0.99999));
		metalIor[c] = (1.0 + sb) / (1.0 - sb);
	}
	auto fresnel = [](double a, double b, double c) {
		const double r0 = ((a - b) / (a + b)) * ((a - b) / (a + b));
		return r0 + (1.0 - r0) * std::pow(1.0 - c, 5.0);
	};
	constexpr double kAmp[4] = {5.4856e-13, 4.4201e-13, 5.2481e-13, 0.97470e-13};
	constexpr double kFreq[4] = {1.681e6, 1.7953e6, 2.2084e6, 2.2399e6};
	constexpr double kVar[4] = {4.3278e9, 9.3046e9, 6.6121e9, 4.5282e9};
	double weights[4];
	for (int k = 0; k < 4; ++k) weights[k] = kAmp[k] * std::sqrt(2.0 * double(kPi) * kVar[k]) / 1.0685e-7;
	constexpr double kToRgb[3][3] = {
		{3.24045, -0.96927, 0.05564},
		{-1.53714, 1.87601, -0.20403},
		{-0.49853, 0.04156, 1.05723},
	};
	for (int i = 0; i < kN; ++i)
	{
		const double cosine = double(i) / double(kN - 1);
		const double transmitted = std::sqrt(std::max(0.0, 1.0 - (1.0 - cosine * cosine) / (ior * ior)));
		const double outer = fresnel(1.0, ior, cosine);
		double rgb[3];
		double inner[3], prod[3], ret[3];
		for (int c = 0; c < 3; ++c)
		{
			inner[c] = fresnel(ior, metalIor[c], transmitted);
			prod[c] = std::clamp(outer * inner[c], 0.0, 0.99999);
			ret[c] = inner[c] * (1.0 - outer) * (1.0 - outer) / (1.0 - prod[c]);
			rgb[c] = outer + ret[c];
		}
		for (int order = 1; order <= 2; ++order)
		{
			const double phase = double(order) * 4.0 * double(kPi) * ior * thicknessNm * 1e-9 * transmitted;
			double w[4];
			for (int k = 0; k < 4; ++k)
				w[k] = weights[k] * std::exp(-kVar[k] * phase * phase) * std::cos(kFreq[k] * phase);
			w[0] += w[3];
			double dRgb[3] = {0.0, 0.0, 0.0};
			for (int c = 0; c < 3; ++c)
				dRgb[c] = w[0] * kToRgb[0][c] + w[1] * kToRgb[1][c] + w[2] * kToRgb[2][c];
			for (int c = 0; c < 3; ++c)
			{
				const double sgn = (metalIor[c] >= ior) ? -1.0 : 1.0;
				rgb[c] += 2.0 * (ret[c] + outer - 1.0) * std::pow(sgn * std::sqrt(prod[c]), order) * dRgb[c];
			}
		}
		for (int c = 0; c < 3; ++c)
		{
			const double un = double(f0[c]) + (1.0 - double(f0[c])) * std::pow(1.0 - cosine, 5.0);
			out[size_t(i) * 3u + size_t(c)] = float(std::clamp(un + factor * (rgb[c] - un), 0.0, 1.0));
		}
	}
	return out;
}

struct PtCameraDesc
{
	float target[3] = {0.f, 0.f, 0.f};
	float distance = 4.f;
	float yaw = 0.f;
	float pitch = 0.f;
	float fov = 45.f;
};

struct PtHolidayMeta
{
	bool valid = false;
	PtCameraDesc camera;
	bool hasLamp = false;
	float lampCorner[3] = {};
	float lampU[3] = {};
	float lampV[3] = {};
	float lampRad[3] = {};
	float exposure = 1.f;
};

inline bool loadEmbeddedGltfScene(TinyGLInstancingRenderer& renderer, const std::string& gltfPath,
								  int& outInstanceCount, std::map<std::string, PtCameraDesc>* outCornellCams = nullptr,
								  PtHolidayMeta* outHolidayMeta = nullptr)
{
	Json doc;
	if (!parseJsonFile(gltfPath, doc) || !doc.isObject()) return false;

	// Extract Cornell Box 2026 published views if requested
	if (outCornellCams)
	{
		outCornellCams->clear();
		const Json& nodes = doc.at("nodes");
		const Json& cams = doc.at("cameras");
		for (size_t i = 0; i < nodes.arr.size(); ++i)
		{
			const Json& node = nodes.arr[i];
			if (!node.has("camera") || !node.has("name")) continue;
			const std::string& n = node.at("name").str();
			if (n.rfind("camera_", 0) != 0) continue;
			const Json& mat = node.at("matrix");
			if (mat.arr.size() < 16) continue;
			const double m8 = mat.arr[8].num(), m9 = mat.arr[9].num(), m10 = mat.arr[10].num();
			const double x = -m8, y = -m9, z = -m10;
			const int camIdx = node.at("camera").asInt(-1);
			const double yfov = cams.at(size_t(camIdx)).at("perspective").at("yfov").num(0.7);
			const double dist = (n == "camera_front") ? 4.0 : 1.0;
			PtCameraDesc cd;
			cd.target[0] = float(mat.arr[12].num() - dist * m8);
			cd.target[1] = float(mat.arr[13].num() - dist * m9);
			cd.target[2] = float(mat.arr[14].num() - dist * m10);
			cd.distance = float(dist);
			cd.yaw = float(std::atan2(x, z) * 180.0 / double(kPi));
			cd.pitch = float(std::asin(std::clamp(y, -1.0, 1.0)) * 180.0 / double(kPi));
			cd.fov = float(yfov * 180.0 / double(kPi));
			(*outCornellCams)[n.substr(7)] = cd;
		}
	}

	// Extract holiday extras metadata if requested
	if (outHolidayMeta && doc.at("extras").has("holiday"))
	{
		const Json& h = doc.at("extras").at("holiday");
		const Json& c = h.at("camera");
		if (c.isObject())
		{
			for (int k = 0; k < 3; ++k) outHolidayMeta->camera.target[k] = float(c.at("target").at(size_t(k)).num());
			outHolidayMeta->camera.distance = float(c.at("distance").num(9.1));
			outHolidayMeta->camera.yaw = float(c.at("yaw").num(180.0));
			outHolidayMeta->camera.pitch = float(c.at("pitch").num(-4.8));
			outHolidayMeta->camera.fov = float(c.at("fov").num(38.0));
			outHolidayMeta->valid = true;
		}
		const Json& lp = h.at("lamp");
		if (lp.isArray() && lp.arr.size() >= 4)
		{
			for (int k = 0; k < 3; ++k)
			{
				outHolidayMeta->lampCorner[k] = float(lp.arr[0].at(size_t(k)).num());
				outHolidayMeta->lampU[k] = float(lp.arr[1].at(size_t(k)).num());
				outHolidayMeta->lampV[k] = float(lp.arr[2].at(size_t(k)).num());
				outHolidayMeta->lampRad[k] = float(lp.arr[3].at(size_t(k)).num());
			}
			outHolidayMeta->hasLamp = true;
		}
		outHolidayMeta->exposure = float(h.at("exposure").num(1.0));
	}

	// Decode the embedded base64 buffer
	const std::string& uri = doc.at("buffers").at(0).at("uri").str();
	const size_t comma = uri.find(',');
	if (comma == std::string::npos) return false;
	const std::vector<uint8_t> bin = decodeBase64(uri.data() + comma + 1, uri.size() - (comma + 1));
	if (bin.empty()) return false;

	const Json& views = doc.at("bufferViews");
	const Json& accessors = doc.at("accessors");
	const Json& images = doc.at("images");
	const Json& texturesJ = doc.at("textures");
	const Json& materials = doc.at("materials");
	const Json& meshes = doc.at("meshes");
	const Json& nodes = doc.at("nodes");

	auto viewSlice = [&](int bvIdx, const uint8_t*& ptr, size_t& len) -> bool {
		if (bvIdx < 0 || size_t(bvIdx) >= views.arr.size()) return false;
		const Json& v = views.arr[size_t(bvIdx)];
		const size_t off = size_t(v.at("byteOffset").asInt(0));
		const size_t bl = size_t(v.at("byteLength").asInt(0));
		if (off + bl > bin.size()) return false;
		ptr = bin.data() + off;
		len = bl;
		return true;
	};

	auto accessorFloatPtr = [&](int accIdx, int& count, int& comps) -> const float* {
		if (accIdx < 0 || size_t(accIdx) >= accessors.arr.size()) return nullptr;
		const Json& a = accessors.arr[size_t(accIdx)];
		if (a.at("componentType").asInt(0) != 5126) return nullptr;
		const uint8_t* ptr = nullptr;
		size_t len = 0;
		if (!viewSlice(a.at("bufferView").asInt(-1), ptr, len)) return nullptr;
		const size_t aOff = size_t(a.at("byteOffset").asInt(0));
		count = a.at("count").asInt(0);
		const std::string& tp = a.at("type").str();
		comps = (tp == "VEC4") ? 4 : ((tp == "VEC3") ? 3 : ((tp == "VEC2") ? 2 : 1));
		if (aOff + size_t(count) * size_t(comps) * 4u > len) return nullptr;
		return reinterpret_cast<const float*>(ptr + aOff);
	};

	auto readIndices = [&](int accIdx, std::vector<int>& out) -> bool {
		if (accIdx < 0 || size_t(accIdx) >= accessors.arr.size()) return false;
		const Json& a = accessors.arr[size_t(accIdx)];
		const int ctype = a.at("componentType").asInt(0);
		const int count = a.at("count").asInt(0);
		const uint8_t* ptr = nullptr;
		size_t len = 0;
		if (!viewSlice(a.at("bufferView").asInt(-1), ptr, len)) return false;
		const size_t aOff = size_t(a.at("byteOffset").asInt(0));
		out.resize(size_t(count));
		if (ctype == 5125 && aOff + size_t(count) * 4u <= len)
		{
			for (int i = 0; i < count; ++i) out[size_t(i)] = int(rdU32(ptr + aOff + size_t(i) * 4u));
			return true;
		}
		if (ctype == 5123 && aOff + size_t(count) * 2u <= len)
		{
			for (int i = 0; i < count; ++i) out[size_t(i)] = int(rdU16(ptr + aOff + size_t(i) * 2u));
			return true;
		}
		return false;
	};

	std::map<int, int> loadedTex;
	auto getTex = [&](const Json& info) -> int {
		if (!info.isObject() || !info.has("index")) return -1;
		const int tIdx = info.at("index").asInt(-1);
		if (tIdx < 0 || size_t(tIdx) >= texturesJ.arr.size()) return -1;
		const int srcIdx = texturesJ.arr[size_t(tIdx)].at("source").asInt(-1);
		if (srcIdx < 0 || size_t(srcIdx) >= images.arr.size()) return -1;
		auto it = loadedTex.find(srcIdx);
		if (it != loadedTex.end()) return it->second;
		const uint8_t* ptr = nullptr;
		size_t len = 0;
		if (!viewSlice(images.arr[size_t(srcIdx)].at("bufferView").asInt(-1), ptr, len)) return -1;
		int w = 0, h = 0, comp = 0;
		stbi_set_flip_vertically_on_load(0);
		unsigned char* rgb = stbi_load_from_memory(ptr, int(len), &w, &h, &comp, 3);
		int texId = -1;
		if (rgb && w > 0 && h > 0)
		{
			// glTF v=0 already addresses the top row -> flipPixelsY = false
			texId = renderer.register_texture(rgb, w, h, false);
		}
		if (rgb) stbi_image_free(rgb);
		loadedTex[srcIdx] = texId;
		return texId;
	};

	const int sceneIdx = doc.at("scene").asInt(0);
	const Json& rootNodes = doc.at("scenes").at(size_t(sceneIdx)).at("nodes");
	outInstanceCount = 0;

	for (size_t ri = 0; ri < rootNodes.arr.size(); ++ri)
	{
		const int nodeIdx = rootNodes.arr[ri].asInt(-1);
		if (nodeIdx < 0 || size_t(nodeIdx) >= nodes.arr.size()) continue;
		const Json& node = nodes.arr[size_t(nodeIdx)];
		if (!node.has("mesh")) continue;
		const int meshIdx = node.at("mesh").asInt(-1);
		if (meshIdx < 0 || size_t(meshIdx) >= meshes.arr.size()) continue;

		TINY::TinyVector3f pos(0.f, 0.f, 0.f);
		if (node.has("translation") && node.at("translation").arr.size() >= 3)
		{
			pos = TINY::TinyVector3f(float(node.at("translation").arr[0].num()),
									 float(node.at("translation").arr[1].num()),
									 float(node.at("translation").arr[2].num()));
		}
		TINY::TinyQuaternionf rot(0.f, 0.f, 0.f, 1.f);
		if (node.has("rotation") && node.at("rotation").arr.size() >= 4)
		{
			rot = TINY::TinyQuaternionf(float(node.at("rotation").arr[0].num()),
										float(node.at("rotation").arr[1].num()),
										float(node.at("rotation").arr[2].num()),
										float(node.at("rotation").arr[3].num()));
		}

		const Json& prims = meshes.arr[size_t(meshIdx)].at("primitives");
		for (size_t pi = 0; pi < prims.arr.size(); ++pi)
		{
			const Json& prim = prims.arr[pi];
			const Json& attrs = prim.at("attributes");
			int nVerts = 0, pComp = 0, nNorm = 0, nComp = 0, nUv = 0, uvComp = 0;
			const float* pPtr = accessorFloatPtr(attrs.at("POSITION").asInt(-1), nVerts, pComp);
			const float* nPtr = accessorFloatPtr(attrs.at("NORMAL").asInt(-1), nNorm, nComp);
			const float* uvPtr = accessorFloatPtr(attrs.at("TEXCOORD_0").asInt(-1), nUv, uvComp);
			std::vector<int> indices;
			if (!pPtr || nVerts <= 0 || !readIndices(prim.at("indices").asInt(-1), indices)) continue;

			std::vector<float> verts9(size_t(nVerts) * 9u, 0.f);
			for (int v = 0; v < nVerts; ++v)
			{
				float* dst = verts9.data() + size_t(v) * 9u;
				dst[0] = pPtr[v * 3 + 0];
				dst[1] = pPtr[v * 3 + 1];
				dst[2] = pPtr[v * 3 + 2];
				dst[3] = 1.f;
				if (nPtr && v < nNorm)
				{
					dst[4] = nPtr[v * 3 + 0];
					dst[5] = nPtr[v * 3 + 1];
					dst[6] = nPtr[v * 3 + 2];
				}
				else
					dst[5] = 1.f;
				if (uvPtr && v < nUv)
				{
					dst[7] = uvPtr[v * 2 + 0];
					dst[8] = uvPtr[v * 2 + 1];
				}
			}

			const int matIdx = prim.at("material").asInt(-1);
			const Json& mat = (matIdx >= 0 && size_t(matIdx) < materials.arr.size()) ? materials.arr[size_t(matIdx)]
																					 : Json{};
			const Json& ext = mat.at("extensions");
			const Json& pbr = mat.at("pbrMetallicRoughness");
			float baseLin[3] = {1.f, 1.f, 1.f};
			if (pbr.has("baseColorFactor") && pbr.at("baseColorFactor").arr.size() >= 3)
			{
				for (int c = 0; c < 3; ++c) baseLin[c] = float(pbr.at("baseColorFactor").arr[size_t(c)].num(1.0));
			}
			const float colSrgb[3] = {linearToSrgb(baseLin[0]), linearToSrgb(baseLin[1]), linearToSrgb(baseLin[2])};
			const int baseTex = getTex(pbr.at("baseColorTexture"));
			const int shape = renderer.register_shape(verts9.data(), nVerts, indices.data(), int(indices.size()),
													  B3_GL_TRIANGLES, baseTex, true);

			const float roughness = float(pbr.at("roughnessFactor").num(1.0));
			const float metallic = float(pbr.at("metallicFactor").num(0.0));
			const Json& normInfo = mat.at("normalTexture");
			const Json& aniso = ext.at("KHR_materials_anisotropy");

			TinyPathTracerSurface surf;
			surf.normal_texture = getTex(normInfo);
			surf.normal_scale = float(normInfo.at("scale").num(1.0));
			surf.roughness_texture = getTex(pbr.at("metallicRoughnessTexture"));
			surf.roughness = roughness;
			if (normInfo.isObject() || aniso.isObject())
			{
				int nTan = 0, tComp = 0;
				const float* tPtr = accessorFloatPtr(attrs.at("TANGENT").asInt(-1), nTan, tComp);
				if (tPtr && nTan > 0 && tComp == 4) surf.tangents.assign(tPtr, tPtr + size_t(nTan) * 4u);
				surf.anisotropy = float(aniso.at("anisotropyStrength").num(0.0));
				surf.rotation = float(aniso.at("anisotropyRotation").num(0.0));
			}
			if (ext.has("KHR_materials_iridescence"))
			{
				const Json& film = ext.at("KHR_materials_iridescence");
				surf.film = filmReflectance(baseLin, film.at("iridescenceIor").num(1.3),
											film.at("iridescenceThicknessMaximum").num(400.0),
											film.at("iridescenceFactor").num(1.0));
			}
			if (ext.has("KHR_materials_volume"))
			{
				const Json& vol = ext.at("KHR_materials_volume");
				const double dist = std::max(1e-6, vol.at("attenuationDistance").num(1.0));
				for (int c = 0; c < 3; ++c)
				{
					const double ac = std::clamp(vol.at("attenuationColor").at(size_t(c)).num(1.0), 1e-6, 1.0);
					surf.absorption[c] = float(-std::log(ac) / dist);
				}
			}

			const float fuzz = 2.f * roughness * roughness;
			if (mat.has("emissiveFactor"))
			{
				surf.single_sided_emission = !mat.at("doubleSided").asBool(false);
				const double str = ext.at("KHR_materials_emissive_strength").at("emissiveStrength").num(1.0);
				const TINY::TinyVector3f emit(float(mat.at("emissiveFactor").at(0).num(0.0) * str),
											  float(mat.at("emissiveFactor").at(1).num(0.0) * str),
											  float(mat.at("emissiveFactor").at(2).num(0.0) * str));
				renderer.set_shape_material(shape, TINY_MATERIAL_EMISSIVE, 0.f, emit);
			}
			else if (ext.has("KHR_materials_transmission"))
			{
				const float ior = float(ext.at("KHR_materials_ior").at("ior").num(1.5));
				renderer.set_shape_material(shape, TINY_MATERIAL_GLASS, ior, TINY::TinyVector3f(0.f, 0.f, 0.f));
			}
			else if (metallic >= 0.5f)
			{
				renderer.set_shape_material(shape, TINY_MATERIAL_METAL, fuzz, TINY::TinyVector3f(0.f, 0.f, 0.f));
			}
			else
			{
				renderer.set_shape_material(shape, TINY_MATERIAL_LAMBERTIAN, 0.f, TINY::TinyVector3f(0.f, 0.f, 0.f));
				const std::string& mname = mat.at("name").str();
				if (roughness < 0.5f || mname.rfind("Glazed_Ceramic", 0) == 0)
					renderer.set_shape_coat(shape, 0.04f, fuzz, 1.f);
			}
			renderer.set_shape_surface(shape, surf);

			renderer.register_graphics_instance(shape, pos, rot, TINY::TinyVector3f(colSrgb[0], colSrgb[1], colSrgb[2]),
												TINY::TinyVector3f(1.f, 1.f, 1.f), 1.f, false);
			++outInstanceCount;
		}
	}
	renderer.rebuild_graphics_instances();
	renderer.write_transforms();
	return outInstanceCount > 0;
}

// ============================================================================
// 5. Non-blocking background downloader with live byte & extraction progress
// ============================================================================

inline std::string casualEffectsCacheDir()
{
	if (const char* env = std::getenv("TINY_CASUAL_EFFECTS_DIR"); env && env[0]) return std::string(env);
#ifdef _WIN32
	if (const char* lad = std::getenv("LOCALAPPDATA"); lad && lad[0]) return std::string(lad) + "\\tinyopengl3\\casual-effects";
	return ".tinyopengl3_cache";
#else
	if (const char* home = std::getenv("HOME"); home && home[0])
		return std::string(home) + "/.cache/tinyopengl3/casual-effects";
	return "/tmp/tinyopengl3_casual_effects";
#endif
}

struct DownloadTaskItem
{
	std::string url;
	std::string destPath;    // file path (for raw file) or extraction dir (for zip)
	std::string label;
	bool isZip = false;
};

class PtAsyncDownloader
{
public:
	enum class State
	{
		Idle,
		Running,
		Ready,
		Failed
	};

	~PtAsyncDownloader() { stop(); }

	State state() const { return m_state.load(); }

	void snapshot(std::string& heading, std::string& detail, float& frac) const
	{
		std::lock_guard<std::mutex> lk(m_mu);
		heading = m_heading;
		detail = m_detail;
		frac = m_frac;
	}

	void stop()
	{
		m_cancel.store(true);
#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)
		const pid_t p = m_childPid.exchange(-1);
		if (p > 0) kill(p, SIGTERM);
#endif
		if (m_worker.joinable()) m_worker.join();
		m_cancel.store(false);
	}

	void start(std::vector<DownloadTaskItem> items, const std::string& completeMarker = "")
	{
		stop();
		m_state.store(State::Running);
		setProgress("Preparing download...", "Connecting...", -1.f);
		m_worker = std::thread([this, items = std::move(items), completeMarker]() {
			namespace fs = std::filesystem;
			std::error_code ec;
			for (size_t i = 0; i < items.size(); ++i)
			{
				if (m_cancel.load()) return;
				const auto& item = items[i];
				const std::string dlPath = item.isZip ? (item.destPath + ".download.zip") : item.destPath;
				if (!item.isZip && fs::exists(dlPath, ec) && fs::file_size(dlPath, ec) > 0) continue;
				fs::create_directories(fs::path(dlPath).parent_path(), ec);
				if (!downloadOne(item.url, dlPath, item.label))
				{
					if (!m_cancel.load()) m_state.store(State::Failed);
					return;
				}
				if (item.isZip)
				{
					if (m_cancel.load())
					{
						fs::remove(dlPath, ec);
						return;
					}
					setProgress("Extracting " + item.label, "Reading ZIP archive...", 0.f);
					const bool ok = extractZipToDir(
						dlPath, item.destPath,
						[this](const std::string& h, const std::string& d, float f) { setProgress(h, d, f); },
						"Extracting " + item.label);
					fs::remove(dlPath, ec);
					if (!ok)
					{
						setProgress("Extraction failed", item.label, 0.f);
						m_state.store(State::Failed);
						return;
					}
				}
			}
			if (!completeMarker.empty())
			{
				fs::create_directories(fs::path(completeMarker).parent_path(), ec);
				std::ofstream mk(completeMarker);
			}
			setProgress("Ready", "Loading scene into GPU memory...", 1.f);
			m_state.store(State::Ready);
		});
	}

private:
	void setProgress(const std::string& h, const std::string& d, float f)
	{
		std::lock_guard<std::mutex> lk(m_mu);
		m_heading = h;
		m_detail = d;
		m_frac = f;
	}

	static int64_t probeContentLength(const std::string& url)
	{
#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)
		const std::string cmd =
			"curl -fsSIL --connect-timeout 8 -H 'Accept: */*' -A 'tinyopengl3-example' '" + url + "' 2>/dev/null";
		FILE* pipe = popen(cmd.c_str(), "r");
		if (!pipe) return 0;
		char line[512];
		int64_t len = 0;
		while (std::fgets(line, sizeof(line), pipe))
		{
			if (strncasecmp(line, "content-length:", 15) == 0)
			{
				const long long v = std::atoll(line + 15);
				if (v > 0) len = int64_t(v);
			}
		}
		pclose(pipe);
		return len;
#else
		(void)url;
		return 0;
#endif
	}

	bool downloadOne(const std::string& url, const std::string& outPath, const std::string& label)
	{
		namespace fs = std::filesystem;
		std::error_code ec;
		const std::string partPath = outPath + ".part";
		fs::remove(partPath, ec);
		setProgress("Downloading " + label, "Connecting...", -1.f);
		const int64_t totalBytes = probeContentLength(url);
		if (m_cancel.load()) return false;

#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)
		pid_t pid = fork();
		if (pid == 0)
		{
			execlp("curl", "curl", "-fsSL", "--retry", "2", "--connect-timeout", "15", "-H", "Accept: */*", "-A",
				   "tinyopengl3-example", url.c_str(), "-o", partPath.c_str(), static_cast<char*>(nullptr));
			_exit(127);
		}
		if (pid < 0)
		{
			setProgress("Download failed", "fork() failed", 0.f);
			return false;
		}
		m_childPid.store(pid);
		int status = 0;
		while (true)
		{
			const pid_t r = waitpid(pid, &status, WNOHANG);
			const int64_t got = fs::exists(partPath, ec) ? int64_t(fs::file_size(partPath, ec)) : 0;
			char det[128];
			if (totalBytes > 0)
			{
				const float frac = std::clamp(float(double(got) / double(totalBytes)), 0.f, 1.f);
				std::snprintf(det, sizeof(det), "%.1f / %.1f MB (%.0f%%)", double(got) / (1024.0 * 1024.0),
							  double(totalBytes) / (1024.0 * 1024.0), frac * 100.f);
				setProgress("Downloading " + label, det, frac);
			}
			else
			{
				std::snprintf(det, sizeof(det), "%.1f MB downloaded...", double(got) / (1024.0 * 1024.0));
				setProgress("Downloading " + label, det, -1.f);
			}
			if (r == pid) break;
			if (m_cancel.load())
			{
				kill(pid, SIGTERM);
				waitpid(pid, &status, 0);
				m_childPid.store(-1);
				fs::remove(partPath, ec);
				return false;
			}
			std::this_thread::sleep_for(std::chrono::milliseconds(60));
		}
		m_childPid.store(-1);
		if (!WIFEXITED(status) || WEXITSTATUS(status) != 0 || !fs::exists(partPath, ec))
		{
			fs::remove(partPath, ec);
			setProgress("Download failed", "Could not fetch " + url, 0.f);
			return false;
		}
#else
		const std::string cmd = "curl.exe -fsSL --retry 2 --connect-timeout 15 -H \"Accept: */*\" -A "
								"\"tinyopengl3-example\" \"" +
								url + "\" -o \"" + partPath + "\"";
		if (std::system(cmd.c_str()) != 0 || !fs::exists(partPath, ec))
		{
			fs::remove(partPath, ec);
			setProgress("Download failed", "Could not fetch " + url, 0.f);
			return false;
		}
#endif
		fs::rename(partPath, outPath, ec);
		if (ec)
		{
			fs::copy_file(partPath, outPath, fs::copy_options::overwrite_existing, ec);
			fs::remove(partPath, ec);
		}
		return fs::exists(outPath, ec);
	}

	mutable std::mutex m_mu;
	std::atomic<State> m_state{State::Idle};
	std::atomic<bool> m_cancel{false};
#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)
	std::atomic<pid_t> m_childPid{-1};
#endif
	std::string m_heading;
	std::string m_detail;
	float m_frac = -1.f;
	std::thread m_worker;
};

}  // namespace pt
}  // namespace b4
