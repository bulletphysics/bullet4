// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// b4_asset_cache.h: Unified Native + WebAssembly runtime asset loader & metamorphysics_web models.bin parser.
// - Checks $B4_ASSETS_DIR / --assets-dir / local dev checkout / ~/.cache/bullet4_assets/ first.
// - On Native: non-blocking background fetch via system curl/PowerShell (zero extra C++ libraries).
// - On WebAssembly (__EMSCRIPTEN__): non-blocking emscripten_fetch() (same-origin or CORS raw.githubusercontent.com).
// - Never touches the network when offline==true (including --headless CTest runs).
#pragma once

#include "b4_example.h"

#include <atomic>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#ifdef __EMSCRIPTEN__
#include <emscripten/fetch.h>
#endif

namespace b4
{
// Parsed metamorphysics_web/docs/data/models.json + models.bin bundle.
// Vertex layout in models.bin (20 bytes/vertex):
//   [0..11]  float3 pos (xyz)
//   [12..15] int8x4 normal (nx, ny, nz, pad) / 127.0f
//   [16..19] uint8x4 color (r, g, b, linkIndex)
struct ModelBundle
{
	struct SubMesh
	{
		uint32_t firstIndex = 0;
		uint32_t indexCount = 0;
	};
	struct Vertex20
	{
		float x, y, z;
		int8_t nx, ny, nz, nw;
		uint8_t r, g, b, link;
	};
	static_assert(sizeof(Vertex20) == 20, "models.bin vertex stride must be 20 bytes");

	uint32_t numVertices = 0;
	uint32_t numIndices = 0;
	std::string credit;
	std::map<std::string, SubMesh> meshes;
	std::vector<Vertex20> vertices;
	std::vector<uint32_t> indices;

	bool valid() const { return !vertices.empty() && !indices.empty() && !meshes.empty(); }

	// Minimal zero-dependency parser for models.json + models.bin bytes.
	bool parse(const std::string& jsonText, const std::vector<uint8_t>& binBytes)
	{
		*this = ModelBundle{};
		auto findUint = [&](const std::string& src, const std::string& key, size_t start, uint32_t& out) -> bool {
			const size_t p = src.find("\"" + key + "\"", start);
			if (p == std::string::npos) return false;
			const size_t c = src.find(':', p + key.size() + 2);
			if (c == std::string::npos) return false;
			size_t i = c + 1;
			while (i < src.size() && std::isspace(static_cast<unsigned char>(src[i]))) ++i;
			if (i >= src.size() || !std::isdigit(static_cast<unsigned char>(src[i]))) return false;
			out = static_cast<uint32_t>(std::strtoul(src.c_str() + i, nullptr, 10));
			return true;
		};
		auto findStr = [&](const std::string& src, const std::string& key, std::string& out) -> bool {
			const size_t p = src.find("\"" + key + "\"");
			if (p == std::string::npos) return false;
			const size_t c = src.find(':', p + key.size() + 2);
			const size_t q0 = (c != std::string::npos) ? src.find('"', c + 1) : std::string::npos;
			const size_t q1 = (q0 != std::string::npos) ? src.find('"', q0 + 1) : std::string::npos;
			if (q1 == std::string::npos) return false;
			out = src.substr(q0 + 1, q1 - q0 - 1);
			return true;
		};

		if (!findUint(jsonText, "vertices", 0, numVertices) || !findUint(jsonText, "indices", 0, numIndices))
			return false;
		findStr(jsonText, "credit", credit);

		const size_t mp = jsonText.find("\"meshes\"");
		if (mp != std::string::npos)
		{
			size_t cur = jsonText.find('{', mp);
			if (cur != std::string::npos)
			{
				++cur;
				int depth = 1;
				while (cur < jsonText.size() && depth > 0)
				{
					while (cur < jsonText.size() &&
						   (std::isspace(static_cast<unsigned char>(jsonText[cur])) || jsonText[cur] == ','))
						++cur;
					if (cur >= jsonText.size() || jsonText[cur] == '}') break;
					if (jsonText[cur] == '"')
					{
						const size_t q1 = jsonText.find('"', cur + 1);
						if (q1 == std::string::npos) break;
						const std::string name = jsonText.substr(cur + 1, q1 - cur - 1);
						const size_t ob = jsonText.find('{', q1 + 1);
						const size_t cb = (ob != std::string::npos) ? jsonText.find('}', ob + 1) : std::string::npos;
						if (cb == std::string::npos) break;
						const std::string sub = jsonText.substr(ob, cb - ob + 1);
						SubMesh sm;
						if (findUint(sub, "first", 0, sm.firstIndex) && findUint(sub, "count", 0, sm.indexCount))
							meshes[name] = sm;
						cur = cb + 1;
					}
					else
					{
						++cur;
					}
				}
			}
		}

		const size_t vBytes = size_t(numVertices) * sizeof(Vertex20);
		const size_t iBytes = size_t(numIndices) * sizeof(uint32_t);
		if (binBytes.size() < vBytes + iBytes) return false;
		vertices.resize(numVertices);
		indices.resize(numIndices);
		std::memcpy(vertices.data(), binBytes.data(), vBytes);
		std::memcpy(indices.data(), binBytes.data() + vBytes, iBytes);
		return valid();
	}

	// Register a static sub-mesh (e.g. "pine", "stone", "bunny", "gift") into ExampleScene.
	// Returns scene shape ID and average RGB albedo color.
	int registerSubMesh(ExampleScene& scene, const std::string& name, Vec3* outAvgColor = nullptr,
						int onlyLink = -1) const
	{
		auto it = meshes.find(name);
		if (it == meshes.end()) return -1;
		const uint32_t first = it->second.firstIndex;
		const uint32_t count = it->second.indexCount;
		if (first + count > indices.size()) return -1;

		std::vector<float> verts9;
		std::vector<int> tris;
		std::map<uint32_t, int> remap;
		double rSum = 0.0, gSum = 0.0, bSum = 0.0;
		size_t cCount = 0;

		for (uint32_t t = 0; t + 2 < count; t += 3)
		{
			const uint32_t i0 = indices[first + t + 0];
			const uint32_t i1 = indices[first + t + 1];
			const uint32_t i2 = indices[first + t + 2];
			if (i0 >= vertices.size() || i1 >= vertices.size() || i2 >= vertices.size()) continue;
			if (onlyLink >= 0 && int(vertices[i0].link) != onlyLink) continue;
			const uint32_t tri[3] = {i0, i1, i2};
			for (uint32_t vi : tri)
			{
				auto rit = remap.find(vi);
				int localIdx = -1;
				if (rit == remap.end())
				{
					localIdx = int(verts9.size() / 9);
					remap[vi] = localIdx;
					const Vertex20& v = vertices[vi];
					verts9.insert(verts9.end(), {v.x, v.y, v.z, 1.f, float(v.nx) / 127.f, float(v.ny) / 127.f,
												 float(v.nz) / 127.f, 0.f, 0.f});
					rSum += double(v.r) / 255.0;
					gSum += double(v.g) / 255.0;
					bSum += double(v.b) / 255.0;
					++cCount;
				}
				else
				{
					localIdx = rit->second;
				}
				tris.push_back(localIdx);
			}
		}
		if (tris.empty()) return -1;
		if (outAvgColor && cCount > 0)
			*outAvgColor = Vec3(float(rSum / cCount), float(gSum / cCount), float(bSum / cCount));
		return scene.registerMesh(verts9.data(), int(verts9.size() / 9), tris.data(), int(tris.size()));
	}
};

// Lightweight async asset pack downloader & local cache for metamorphysics_web/docs/data/.
class AssetFetcher
{
public:
	enum class State
	{
		Idle,
		Downloading,
		Ready,
		Failed,
	};

	static constexpr const char* kDefaultWebBase =
		"https://raw.githubusercontent.com/metamorphysics/metamorphysics_web/main/docs/data";
	static constexpr const char* kPagesWebBase = "https://metamorphysics.ai/data";

	~AssetFetcher() { cancel(); }

	State state() const { return m_state.load(); }
	float progress() const { return m_progress.load(); }
	int totalFiles() const { return m_totalFiles.load(); }
	int completedFiles() const { return m_completedFiles.load(); }
	uint64_t activeFileBytes() const
	{
#ifdef __EMSCRIPTEN__
		return 0;
#else
		std::string p;
		{
			std::lock_guard<std::mutex> lk(m_mu);
			p = m_activeTmpPath;
		}
		if (p.empty()) return 0;
		std::error_code ec;
		const auto sz = std::filesystem::file_size(p, ec);
		return ec ? 0u : static_cast<uint64_t>(sz);
#endif
	}
	std::string statusMessage() const
	{
		std::lock_guard<std::mutex> lk(m_mu);
		return m_status;
	}
	bool getFileBytes(const std::string& relPath, std::vector<uint8_t>& out) const
	{
		std::lock_guard<std::mutex> lk(m_mu);
		auto it = m_files.find(relPath);
		if (it == m_files.end()) return false;
		out = it->second;
		return true;
	}

	static std::string cacheRoot(const std::string& customAssetsDir = "")
	{
		if (!customAssetsDir.empty()) return customAssetsDir;
		if (const char* env = std::getenv("B4_ASSETS_DIR"); env && env[0]) return std::string(env);
#ifdef _WIN32
		if (const char* lad = std::getenv("LOCALAPPDATA"); lad && lad[0])
			return std::string(lad) + "\\bullet4_assets";
		return ".bullet4_assets";
#else
		if (const char* home = std::getenv("HOME"); home && home[0])
			return std::string(home) + "/.cache/bullet4_assets";
		return "/tmp/bullet4_assets";
#endif
	}

	// Try to load files synchronously from local cache or sibling dev trees (never touches network).
	bool tryLoadLocal(const std::vector<std::string>& relPaths, const std::string& dataDir = "",
					  const std::string& assetsDir = "")
	{
#ifdef __EMSCRIPTEN__
		(void)relPaths;
		(void)dataDir;
		(void)assetsDir;
		return false;
#else
		namespace fs = std::filesystem;
		std::vector<fs::path> roots;
		if (!assetsDir.empty()) roots.push_back(fs::path(assetsDir));
		if (const char* env = std::getenv("B4_ASSETS_DIR"); env && env[0]) roots.push_back(fs::path(env));
		roots.push_back(fs::path(cacheRoot()));
		if (!dataDir.empty())
		{
			fs::path p(dataDir);
			roots.push_back(p / "assets");
			roots.push_back(p / ".." / ".." / "final" / "metamorphysics_web" / "docs" / "data");
			roots.push_back(p / ".." / ".." / "metamorphysics_web" / "docs" / "data");
		}

		for (const auto& root : roots)
		{
			bool allFound = true;
			std::map<std::string, std::vector<uint8_t>> loaded;
			for (const auto& rel : relPaths)
			{
				const fs::path fp = root / rel;
				std::ifstream in(fp, std::ios::binary | std::ios::ate);
				if (!in)
				{
					allFound = false;
					break;
				}
				const std::streamsize sz = in.tellg();
				if (sz <= 0)
				{
					allFound = false;
					break;
				}
				in.seekg(0, std::ios::beg);
				std::vector<uint8_t> buf(static_cast<size_t>(sz));
				if (!in.read(reinterpret_cast<char*>(buf.data()), sz))
				{
					allFound = false;
					break;
				}
				loaded[rel] = std::move(buf);
			}
			if (allFound)
			{
				std::lock_guard<std::mutex> lk(m_mu);
				m_files = std::move(loaded);
				m_status = "Loaded from local cache: " + root.string();
				m_state.store(State::Ready);
				return true;
			}
		}
		return false;
#endif
	}

	// Start a non-blocking download of `relPaths` from metamorphysics_web/docs/data/.
	void startDownload(const std::vector<std::string>& relPaths, bool offline, const std::string& dataDir = "",
					   const std::string& assetsDir = "", bool keepInMemory = true)
	{
		if (m_state.load() == State::Downloading) return;
		if (keepInMemory && tryLoadLocal(relPaths, dataDir, assetsDir)) return;
		if (offline)
		{
			std::lock_guard<std::mutex> lk(m_mu);
			m_status = "Offline mode: asset pack not cached locally.";
			m_state.store(State::Failed);
			return;
		}
		cancel();
		m_cancel.store(false);
		m_progress.store(0.f);
		m_totalFiles.store(int(relPaths.size()));
		m_completedFiles.store(0);
		m_state.store(State::Downloading);
		{
			std::lock_guard<std::mutex> lk(m_mu);
			m_activeTmpPath.clear();
			m_status = "Downloading from metamorphysics_web...";
		}

#ifdef __EMSCRIPTEN__
		m_webPending = int(relPaths.size());
		m_webFailed = false;
		for (const auto& rel : relPaths)
		{
			struct WebReq
			{
				AssetFetcher* self;
				std::string rel;
			};
			auto* req = new WebReq{this, rel};
			emscripten_fetch_attr_t attr;
			emscripten_fetch_attr_init(&attr);
			std::strcpy(attr.requestMethod, "GET");
			attr.attributes = EMSCRIPTEN_FETCH_LOAD_TO_MEMORY;
			attr.userData = req;
			attr.onsuccess = [](emscripten_fetch_t* f) {
				auto* r = static_cast<WebReq*>(f->userData);
				if (r && r->self)
				{
					std::lock_guard<std::mutex> lk(r->self->m_mu);
					const auto* ptr = reinterpret_cast<const uint8_t*>(f->data);
					r->self->m_files[r->rel].assign(ptr, ptr + f->numBytes);
					if (--r->self->m_webPending <= 0)
					{
						r->self->m_status = r->self->m_webFailed ? "Download failed" : "Assets ready";
						r->self->m_state.store(r->self->m_webFailed ? State::Failed : State::Ready);
					}
				}
				delete r;
				emscripten_fetch_close(f);
			};
			attr.onerror = [](emscripten_fetch_t* f) {
				auto* r = static_cast<WebReq*>(f->userData);
				if (r && r->self)
				{
					std::lock_guard<std::mutex> lk(r->self->m_mu);
					r->self->m_webFailed = true;
					if (--r->self->m_webPending <= 0)
					{
						r->self->m_status = "Download failed (network/CORS)";
						r->self->m_state.store(State::Failed);
					}
				}
				delete r;
				emscripten_fetch_close(f);
			};
			const std::string url = std::string(kDefaultWebBase) + "/" + rel;
			emscripten_fetch(&attr, url.c_str());
		}
#else
		const std::string root = cacheRoot(assetsDir);
		m_worker = std::thread([this, relPaths, root, keepInMemory]() {
			namespace fs = std::filesystem;
			std::error_code ec;
			fs::create_directories(root, ec);
			std::map<std::string, std::vector<uint8_t>> loaded;
			for (size_t idx = 0; idx < relPaths.size(); ++idx)
			{
				if (m_cancel.load()) return;
				const std::string& rel = relPaths[idx];
				const fs::path dst = fs::path(root) / rel;
				m_completedFiles.store(int(idx));
				m_progress.store(float(idx) / float(std::max<size_t>(1u, relPaths.size())));
				if (!fs::is_regular_file(dst, ec) || fs::file_size(dst, ec) == 0)
				{
					fs::create_directories(dst.parent_path(), ec);
					const fs::path tmp = dst.string() + ".tmp";
					{
						std::lock_guard<std::mutex> lk(m_mu);
						m_activeTmpPath = tmp.string();
						m_status = "Downloading " + rel + " (" + std::to_string(idx + 1) + "/" +
								   std::to_string(relPaths.size()) + ")...";
					}
					const std::string url = std::string(kDefaultWebBase) + "/" + rel;
#ifdef _WIN32
					const std::string cmd =
						"curl.exe -fsSL --retry 2 --connect-timeout 10 \"" + url + "\" -o \"" + tmp.string() + "\"";
#else
					const std::string cmd =
						"curl -fsSL --retry 2 --connect-timeout 10 \"" + url + "\" -o \"" + tmp.string() + "\"";
#endif
					const int rc = std::system(cmd.c_str());
					{
						std::lock_guard<std::mutex> lk(m_mu);
						m_activeTmpPath.clear();
					}
					if (m_cancel.load())
					{
						fs::remove(tmp, ec);
						return;
					}
					if (rc != 0 || !fs::exists(tmp, ec) || fs::file_size(tmp, ec) == 0)
					{
						fs::remove(tmp, ec);
						std::lock_guard<std::mutex> lk(m_mu);
						m_status = "Download failed for " + rel + " (check network / curl).";
						m_state.store(State::Failed);
						return;
					}
					fs::remove(dst, ec);
					ec.clear();
					fs::rename(tmp, dst, ec);
					if (ec)
					{
						ec.clear();
						fs::copy_file(tmp, dst, fs::copy_options::overwrite_existing, ec);
						fs::remove(tmp, ec);
					}
				}
				if (keepInMemory)
				{
					std::ifstream in(dst, std::ios::binary | std::ios::ate);
					const std::streamsize sz = in ? static_cast<std::streamsize>(in.tellg()) : 0;
					if (sz <= 0)
					{
						std::lock_guard<std::mutex> lk(m_mu);
						m_status = "Empty file downloaded: " + rel;
						m_state.store(State::Failed);
						return;
					}
					in.seekg(0, std::ios::beg);
					std::vector<uint8_t> buf(static_cast<size_t>(sz));
					in.read(reinterpret_cast<char*>(buf.data()), sz);
					loaded[rel] = std::move(buf);
				}
			}
			m_completedFiles.store(int(relPaths.size()));
			m_progress.store(1.f);
			std::lock_guard<std::mutex> lk(m_mu);
			m_activeTmpPath.clear();
			if (keepInMemory) m_files = std::move(loaded);
			m_status = "Cached in " + root;
			m_state.store(State::Ready);
		});
#endif
	}

	void cancel()
	{
		m_cancel.store(true);
#ifndef __EMSCRIPTEN__
		if (m_worker.joinable()) m_worker.join();
#endif
		m_cancel.store(false);
		m_state.store(State::Idle);
	}

private:
	mutable std::mutex m_mu;
	std::atomic<State> m_state{State::Idle};
	std::atomic<bool> m_cancel{false};
	std::atomic<float> m_progress{0.f};
	std::atomic<int> m_totalFiles{0};
	std::atomic<int> m_completedFiles{0};
	std::string m_status;
	std::string m_activeTmpPath;
	std::map<std::string, std::vector<uint8_t>> m_files;
#ifdef __EMSCRIPTEN__
	int m_webPending = 0;
	bool m_webFailed = false;
#else
	std::thread m_worker;
#endif
};

}  // namespace b4
