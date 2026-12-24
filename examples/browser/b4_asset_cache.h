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
#include <memory>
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
		return m_activeWebBytes.load();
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
#ifdef __EMSCRIPTEN__
		return "/bullet4_assets";
#elif defined(_WIN32)
		if (const char* lad = std::getenv("LOCALAPPDATA"); lad && lad[0])
			return std::string(lad) + "\\bullet4_assets";
		return ".bullet4_assets";
#else
		if (const char* home = std::getenv("HOME"); home && home[0])
			return std::string(home) + "/.cache/bullet4_assets";
		return "/tmp/bullet4_assets";
#endif
	}

	// Try to load files synchronously from local cache (or Emscripten MEMFS) or sibling dev trees (never touches network).
	bool tryLoadLocal(const std::vector<std::string>& relPaths, const std::string& dataDir = "",
					  const std::string& assetsDir = "")
	{
		namespace fs = std::filesystem;
		std::vector<fs::path> roots;
		if (!assetsDir.empty()) roots.push_back(fs::path(assetsDir));
		if (const char* env = std::getenv("B4_ASSETS_DIR"); env && env[0]) roots.push_back(fs::path(env));
		roots.push_back(fs::path(cacheRoot()));
#ifndef __EMSCRIPTEN__
		if (!dataDir.empty())
		{
			fs::path p(dataDir);
			roots.push_back(p / "assets");
			roots.push_back(p / ".." / ".." / "final" / "metamorphysics_web" / "docs" / "data");
			roots.push_back(p / ".." / ".." / "metamorphysics_web" / "docs" / "data");
		}
#else
		(void)dataDir;
#endif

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
		auto job = std::make_shared<WebJob>();
		job->self = this;
		job->relPaths = relPaths;
		job->root = cacheRoot(assetsDir);
		job->keepInMemory = keepInMemory;
		m_webJob = job;
		m_activeWebBytes.store(0);
		startNextWebFile(job, 0, false);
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
#ifdef __EMSCRIPTEN__
		if (m_webJob)
		{
			m_webJob->cancelled.store(true);
			m_webJob.reset();
		}
		m_activeWebBytes.store(0);
#else
		if (m_worker.joinable()) m_worker.join();
#endif
		m_cancel.store(false);
		m_state.store(State::Idle);
	}

private:
#ifdef __EMSCRIPTEN__
	struct WebJob
	{
		AssetFetcher* self = nullptr;
		std::vector<std::string> relPaths;
		std::string root;
		bool keepInMemory = true;
		std::atomic<bool> cancelled{false};
	};

	static void startNextWebFile(std::shared_ptr<WebJob> job, size_t idx, bool useFallback)
	{
		namespace fs = std::filesystem;
		if (!job || job->cancelled.load()) return;
		AssetFetcher* self = job->self;
		const size_t total = job->relPaths.size();

		// Skip files already cached in Emscripten MEMFS
		while (idx < total)
		{
			const std::string& rel = job->relPaths[idx];
			const fs::path dst = fs::path(job->root) / rel;
			std::error_code ec;
			if (fs::is_regular_file(dst, ec) && fs::file_size(dst, ec) > 0)
			{
				if (job->keepInMemory)
				{
					std::ifstream in(dst, std::ios::binary | std::ios::ate);
					const std::streamsize sz = in ? static_cast<std::streamsize>(in.tellg()) : 0;
					if (sz > 0)
					{
						in.seekg(0, std::ios::beg);
						std::vector<uint8_t> buf(static_cast<size_t>(sz));
						if (in.read(reinterpret_cast<char*>(buf.data()), sz))
						{
							std::lock_guard<std::mutex> lk(self->m_mu);
							self->m_files[rel] = std::move(buf);
						}
					}
				}
				++idx;
				self->m_completedFiles.store(int(idx));
				self->m_progress.store(float(idx) / float(std::max<size_t>(1u, total)));
				continue;
			}
			break;
		}

		if (idx >= total)
		{
			self->m_activeWebBytes.store(0);
			self->m_completedFiles.store(int(total));
			self->m_progress.store(1.f);
			std::lock_guard<std::mutex> lk(self->m_mu);
			self->m_status = "Assets ready (cached in browser memory)";
			self->m_state.store(State::Ready);
			return;
		}

		const std::string& rel = job->relPaths[idx];
		self->m_activeWebBytes.store(0);
		self->m_completedFiles.store(int(idx));
		self->m_progress.store(float(idx) / float(std::max<size_t>(1u, total)));
		{
			std::lock_guard<std::mutex> lk(self->m_mu);
			self->m_status = "Downloading " + rel + " (" + std::to_string(idx + 1) + "/" + std::to_string(total) + ")...";
		}

		struct WebReq
		{
			std::shared_ptr<WebJob> job;
			size_t idx = 0;
			bool usedFallback = false;
		};
		auto* req = new WebReq{job, idx, useFallback};
		emscripten_fetch_attr_t attr;
		emscripten_fetch_attr_init(&attr);
		std::strcpy(attr.requestMethod, "GET");
		attr.attributes = EMSCRIPTEN_FETCH_LOAD_TO_MEMORY;
		attr.userData = req;
		attr.onprogress = [](emscripten_fetch_t* f) {
			auto* r = static_cast<WebReq*>(f->userData);
			if (!r || !r->job || r->job->cancelled.load()) return;
			AssetFetcher* s = r->job->self;
			s->m_activeWebBytes.store(static_cast<uint64_t>(f->dataOffset + f->numBytes));
			if (f->totalBytes > 0)
			{
				const float frac = std::min(1.f, float(f->dataOffset + f->numBytes) / float(f->totalBytes));
				const float totalF = float(std::max<size_t>(1u, r->job->relPaths.size()));
				s->m_progress.store((float(r->idx) + frac) / totalF);
			}
		};
		attr.onsuccess = [](emscripten_fetch_t* f) {
			auto* r = static_cast<WebReq*>(f->userData);
			if (r && r->job && !r->job->cancelled.load())
			{
				AssetFetcher* s = r->job->self;
				const std::string& relPath = r->job->relPaths[r->idx];
				const fs::path dst = fs::path(r->job->root) / relPath;
				std::error_code ec;
				fs::create_directories(dst.parent_path(), ec);
				std::ofstream out(dst, std::ios::binary | std::ios::trunc);
				const bool wrote = out && (f->numBytes == 0 ||
										   bool(out.write(reinterpret_cast<const char*>(f->data),
														  static_cast<std::streamsize>(f->numBytes))));
				out.close();
				if (!wrote || f->numBytes == 0)
				{
					fs::remove(dst, ec);
					if (!r->usedFallback)
					{
						auto j = r->job;
						const size_t i = r->idx;
						delete r;
						emscripten_fetch_close(f);
						startNextWebFile(j, i, true);
						return;
					}
					std::lock_guard<std::mutex> lk(s->m_mu);
					s->m_status = "Download failed for " + relPath;
					s->m_state.store(State::Failed);
				}
				else
				{
					if (r->job->keepInMemory)
					{
						const auto* ptr = reinterpret_cast<const uint8_t*>(f->data);
						std::lock_guard<std::mutex> lk(s->m_mu);
						s->m_files[relPath].assign(ptr, ptr + f->numBytes);
					}
					auto j = r->job;
					const size_t nextIdx = r->idx + 1;
					delete r;
					emscripten_fetch_close(f);
					startNextWebFile(j, nextIdx, false);
					return;
				}
			}
			delete r;
			emscripten_fetch_close(f);
		};
		attr.onerror = [](emscripten_fetch_t* f) {
			auto* r = static_cast<WebReq*>(f->userData);
			if (r && r->job && !r->job->cancelled.load())
			{
				if (!r->usedFallback)
				{
					auto j = r->job;
					const size_t i = r->idx;
					delete r;
					emscripten_fetch_close(f);
					startNextWebFile(j, i, true);
					return;
				}
				AssetFetcher* s = r->job->self;
				std::lock_guard<std::mutex> lk(s->m_mu);
				s->m_status = "Download failed for " + r->job->relPaths[r->idx] + " (HTTP " +
							  std::to_string(f->status) + ")";
				s->m_state.store(State::Failed);
			}
			delete r;
			emscripten_fetch_close(f);
		};
		// Try same-origin ../data/ first (instant on metamorphysics.ai/browser/ & local http.server),
		// then fall back to raw.githubusercontent.com if not hosted alongside docs/data/.
		const std::string url = useFallback ? (std::string(kDefaultWebBase) + "/" + rel) : ("../data/" + rel);
		emscripten_fetch(&attr, url.c_str());
	}
#endif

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
	std::atomic<uint64_t> m_activeWebBytes{0};
	std::shared_ptr<WebJob> m_webJob;
#else
	std::thread m_worker;
#endif
};

}  // namespace b4
