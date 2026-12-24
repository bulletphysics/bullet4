// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Bullet 4 Example Browser: NVIDIA Dex (Rizon 4s + Sharpa Wave) dexterous FMB peg insertion.
//
// Faithful C++ port of `metamorphysics/examples/python/nvidia_dex.py`:
//   - Primary CUDA mode (when `libdex_eval.so` + `MMP_Dex/renders/visuals.npz` are found locally):
//     runs the exact pre-trained RL policies in pure CUDA via `dlopen` (zero Python, zero PyTorch):
//       * "Randomized 3D Pose (Guarded LSTM)" (default): unassisted full-DR guarded C+ recurrent LSTM
//         (60 Hz policy / 120 Hz baked TDS soft-contact + guarded DaT, single CUDA graph, BF16 Tensor Cores)
//       * "Upright Assisted (MLP)": earlier assisted upright-only feed-forward policy
//     with zero-copy CUDA-GL VBO transform writes, up to 8,192 parallel GPU envs (1..25 rendered stations),
//     exact studio marble floor, etched-slate worktop, glowing cyan pedestal/wrist rings, live success/hold
//     telemetry, and in-graph right-mouse peg picking!
//   - Fallback mode (CPU `-DB4_CPU=ON`, WebAssembly, `--offline` CTests, or standalone bullet4 without
//     `libdex_eval.so`): builds a live Bullet 4 rigid-body FMB peg-insertion station (with exact `visuals.npz`
//     meshes if present, or procedural Rizon-Sharpa geometry) with interactive right-mouse peg dragging.
#include "b4_sample_common.h"
#include "b4_download_ui.h"

#include "imgui.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <string>
#include <vector>

#if !defined(B4_CPU) && !defined(__EMSCRIPTEN__) && !defined(_WIN32)
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#endif

namespace b4
{
namespace
{
// -----------------------------------------------------------------------------
// Zero-dependency ZIP_STORED .npz + .npy loader (reads MMP_Dex/renders/visuals.npz directly)
// -----------------------------------------------------------------------------
namespace dex_npz
{
struct NpyView
{
	std::vector<int64_t> shape;
	const uint8_t* data = nullptr;
	size_t nbytes = 0;

	int64_t numel() const
	{
		int64_t n = 1;
		for (int64_t d : shape) n *= d;
		return n;
	}
	const float* f32() const { return reinterpret_cast<const float*>(data); }
};

inline uint16_t rd16(const uint8_t* p) { return uint16_t(p[0]) | (uint16_t(p[1]) << 8); }
inline uint32_t rd32(const uint8_t* p)
{
	return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}
inline uint64_t rd64(const uint8_t* p) { return uint64_t(rd32(p)) | (uint64_t(rd32(p + 4)) << 32); }

inline bool parseNpy(const uint8_t* buf, size_t len, NpyView& out)
{
	if (len < 10 || std::memcmp(buf, "\x93NUMPY", 6) != 0) return false;
	const uint8_t maj = buf[6];
	size_t hdrLen = 0, pos = 0;
	if (maj == 1)
	{
		hdrLen = rd16(buf + 8);
		pos = 10;
	}
	else if (maj == 2 || maj == 3)
	{
		if (len < 12) return false;
		hdrLen = rd32(buf + 8);
		pos = 12;
	}
	else
	{
		return false;
	}
	if (pos + hdrLen > len) return false;
	const std::string hdr(reinterpret_cast<const char*>(buf + pos), hdrLen);
	out.shape.clear();
	const size_t sp = hdr.find("'shape'");
	if (sp != std::string::npos)
	{
		const size_t lp = hdr.find('(', sp);
		const size_t rp = hdr.find(')', lp);
		if (lp != std::string::npos && rp != std::string::npos)
		{
			const std::string tup = hdr.substr(lp + 1, rp - lp - 1);
			const char* p = tup.c_str();
			while (*p)
			{
				while (*p && (*p == ' ' || *p == ',' || *p == '\t')) ++p;
				if (!*p) break;
				char* endp = nullptr;
				const long long v = std::strtoll(p, &endp, 10);
				if (endp == p) break;
				out.shape.push_back(v);
				p = endp;
			}
		}
	}
	out.data = buf + pos + hdrLen;
	out.nbytes = len - (pos + hdrLen);
	return true;
}

struct Archive
{
	std::vector<uint8_t> raw;
	std::map<std::string, NpyView> entries;

	bool load(const std::string& path)
	{
		entries.clear();
		std::ifstream f(path, std::ios::binary | std::ios::ate);
		if (!f) return false;
		const std::streamsize sz = f.tellg();
		if (sz < 22) return false;
		raw.resize(size_t(sz));
		f.seekg(0, std::ios::beg);
		if (!f.read(reinterpret_cast<char*>(raw.data()), sz)) return false;

		size_t eocd = std::string::npos;
		const size_t minSearch = (raw.size() > 65557) ? (raw.size() - 65557) : 0;
		for (size_t i = raw.size() - 22;; --i)
		{
			if (rd32(raw.data() + i) == 0x06054b50u)
			{
				eocd = i;
				break;
			}
			if (i == minSearch) break;
		}
		if (eocd == std::string::npos) return false;

		uint64_t cdEntries = rd16(raw.data() + eocd + 10);
		uint64_t cdOffset = rd32(raw.data() + eocd + 16);
		if (cdOffset == 0xFFFFFFFFu || cdEntries == 0xFFFFu)
		{
			if (eocd >= 20 && rd32(raw.data() + eocd - 20) == 0x07064b50u)
			{
				const uint64_t z64Off = rd64(raw.data() + eocd - 12);
				if (z64Off + 56 <= raw.size() && rd32(raw.data() + z64Off) == 0x06064b50u)
				{
					cdEntries = rd64(raw.data() + z64Off + 32);
					cdOffset = rd64(raw.data() + z64Off + 48);
				}
			}
		}

		size_t off = size_t(cdOffset);
		for (uint64_t e = 0; e < cdEntries && off + 46 <= raw.size(); ++e)
		{
			if (rd32(raw.data() + off) != 0x02014b50u) break;
			const uint16_t method = rd16(raw.data() + off + 10);
			uint64_t compSize = rd32(raw.data() + off + 20);
			uint64_t uncompSize = rd32(raw.data() + off + 24);
			const uint16_t nameLen = rd16(raw.data() + off + 28);
			const uint16_t extraLen = rd16(raw.data() + off + 30);
			const uint16_t commLen = rd16(raw.data() + off + 32);
			uint64_t localOff = rd32(raw.data() + off + 42);
			if (off + 46 + nameLen + extraLen + commLen > raw.size()) break;

			std::string name(reinterpret_cast<const char*>(raw.data() + off + 46), nameLen);
			if (compSize == 0xFFFFFFFFu || uncompSize == 0xFFFFFFFFu || localOff == 0xFFFFFFFFu)
			{
				size_t ex = off + 46 + nameLen;
				const size_t exEnd = ex + extraLen;
				while (ex + 4 <= exEnd)
				{
					const uint16_t hid = rd16(raw.data() + ex);
					const uint16_t hsz = rd16(raw.data() + ex + 2);
					ex += 4;
					if (hid == 0x0001u && ex + hsz <= exEnd)
					{
						size_t p = ex;
						if (uncompSize == 0xFFFFFFFFu && p + 8 <= ex + hsz)
						{
							uncompSize = rd64(raw.data() + p);
							p += 8;
						}
						if (compSize == 0xFFFFFFFFu && p + 8 <= ex + hsz)
						{
							compSize = rd64(raw.data() + p);
							p += 8;
						}
						if (localOff == 0xFFFFFFFFu && p + 8 <= ex + hsz)
						{
							localOff = rd64(raw.data() + p);
							p += 8;
						}
						break;
					}
					ex += hsz;
				}
			}
			off += 46 + nameLen + extraLen + commLen;
			if (method != 0) continue;
			if (localOff + 30 > raw.size() || rd32(raw.data() + localOff) != 0x04034b50u) continue;
			const uint16_t lNameLen = rd16(raw.data() + localOff + 26);
			const uint16_t lExtraLen = rd16(raw.data() + localOff + 28);
			const size_t dataOff = size_t(localOff) + 30 + lNameLen + lExtraLen;
			if (dataOff + uncompSize > raw.size()) continue;

			if (name.size() > 4 && name.substr(name.size() - 4) == ".npy") name.resize(name.size() - 4);
			NpyView view;
			if (parseNpy(raw.data() + dataOff, size_t(uncompSize), view)) entries[name] = std::move(view);
		}
		return !entries.empty();
	}
};
}  // namespace dex_npz

// -----------------------------------------------------------------------------
// Visual mesh pack & exact procedural etched-slate worktop texture (nvidia_dex.py)
// -----------------------------------------------------------------------------
struct DexMeshPart
{
	std::string name;
	std::string linkName;
	int linkIdx = -1;
	std::vector<float> verts9;
	std::vector<int> indices;
	Vec3 color{0.86f, 0.88f, 0.90f};
	MaterialType material = MaterialType::Lambertian;
	float matParam = 0.f;
	float coat = 0.14f;
};

struct DexVisualAssets
{
	std::vector<DexMeshPart> robotParts;
	DexMeshPart peg;
	DexMeshPart board;
	bool valid = false;
};

inline bool endsWith(const std::string& s, const char* suf)
{
	const size_t n = std::strlen(suf);
	return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
}

inline void copyPaddedVerts(const dex_npz::NpyView& view, std::vector<float>& outVerts9, std::vector<int>& outIndices)
{
	if (view.shape.size() != 2 || view.shape[1] != 9 || view.shape[0] <= 0) return;
	const int n = int(view.shape[0]);
	const int pad = (n % 4 != 0) ? (4 - (n % 4)) : 0;
	outVerts9.resize(size_t(n + pad) * 9);
	std::memcpy(outVerts9.data(), view.f32(), size_t(n) * 9 * sizeof(float));
	for (int k = 0; k < pad; ++k)
	{
		std::memcpy(outVerts9.data() + size_t(n + k) * 9, view.f32() + size_t(k % n) * 9, 9 * sizeof(float));
	}
	outIndices.resize(size_t(n));
	for (int i = 0; i < n; ++i) outIndices[size_t(i)] = i;
}

inline bool loadDexVisualAssets(const std::string& npzPath, const std::map<std::string, int>& linkIndex,
								DexVisualAssets& out)
{
	out = DexVisualAssets{};
	dex_npz::Archive arc;
	if (!arc.load(npzPath)) return false;

	bool hasPeg = false, hasBoard = false;
	for (const auto& kv : arc.entries)  // std::map preserves sorted key order (matches sorted(data.files))
	{
		const std::string& key = kv.first;
		const dex_npz::NpyView& view = kv.second;
		if (key == "peg93")
		{
			out.peg.name = "peg93";
			copyPaddedVerts(view, out.peg.verts9, out.peg.indices);
			out.peg.color = Vec3(0.10f, 0.72f, 0.40f);
			out.peg.material = MaterialType::Lambertian;
			out.peg.coat = 0.14f;
			hasPeg = !out.peg.indices.empty();
		}
		else if (key == "board571")
		{
			out.board.name = "board571";
			copyPaddedVerts(view, out.board.verts9, out.board.indices);
			out.board.color = Vec3(0.94f, 0.44f, 0.10f);
			out.board.material = MaterialType::Lambertian;
			out.board.coat = 0.12f;
			hasBoard = !out.board.indices.empty();
		}
		else
		{
			const size_t c1 = key.find(':');
			if (c1 == std::string::npos) continue;
			const size_t c2 = key.find(':', c1 + 1);
			if (c2 == std::string::npos) continue;
			const std::string lname = key.substr(0, c1);
			const std::string mat = key.substr(c1 + 1, c2 - c1 - 1);
			auto it = linkIndex.find(lname);
			if (it == linkIndex.end()) continue;

			DexMeshPart part;
			part.name = key;
			part.linkName = lname;
			part.linkIdx = it->second;
			copyPaddedVerts(view, part.verts9, part.indices);
			if (part.indices.empty()) continue;

			part.color = Vec3(0.86f, 0.88f, 0.90f);
			part.material = MaterialType::Lambertian;
			part.matParam = 0.f;
			part.coat = 0.14f;
			if (mat == "robot")
			{
				part.color = Vec3(0.48f, 0.53f, 0.58f);
				part.coat = 0.22f;
			}
			else if (mat == "ring")
			{
				part.color = Vec3(0.07f, 0.78f, 0.96f);
				part.material = MaterialType::Emissive;
				part.matParam = 1.2f;
				part.coat = 0.f;
			}
			else if (mat == "hand")
			{
				if (lname.find("elastomer") != std::string::npos)
				{
					part.color = Vec3(0.13f, 0.14f, 0.16f);
					part.coat = 0.02f;
				}
				else if (endsWith(lname, "_PP") || endsWith(lname, "_MP") || endsWith(lname, "_MC"))
				{
					part.color = Vec3(0.64f, 0.68f, 0.72f);
					part.coat = 0.12f;
				}
				else if (endsWith(lname, "_DP") || endsWith(lname, "_VL"))
				{
					part.color = Vec3(0.40f, 0.44f, 0.49f);
					part.coat = 0.14f;
				}
				else
				{
					part.color = Vec3(0.24f, 0.27f, 0.31f);
					part.coat = 0.10f;
				}
			}
			out.robotParts.push_back(std::move(part));
		}
	}
	out.valid = hasPeg && hasBoard && !out.robotParts.empty();
	return out.valid;
}

// Exact port of nvidia_dex.py::make_worktop_rgb(512)
inline std::vector<unsigned char> makeWorktopRgb(int size = 512)
{
	std::vector<unsigned char> rgb(size_t(size) * size_t(size) * 3);
	const int pitch = size / 4;
	std::mt19937 rng(2026);
	std::normal_distribution<float> grainDist(0.f, 3.f);
	for (int y = 0; y < size; ++y)
	{
		const int dy = std::abs(((y + pitch / 2) % pitch) - pitch / 2);
		for (int x = 0; x < size; ++x)
		{
			const int dx = std::abs(((x + pitch / 2) % pitch) - pitch / 2);
			const bool cross = (dx < 1 && dy < 7) || (dy < 1 && dx < 7);
			const bool grid = (dx < 1) || (dy < 1);
			const float val = std::clamp(218.f + grainDist(rng) + (cross ? 30.f : 0.f) - (grid ? 7.f : 0.f), 0.f, 255.f);
			const size_t idx = (size_t(y) * size_t(size) + size_t(x)) * 3;
			rgb[idx + 0] = static_cast<unsigned char>(std::clamp(val * 0.78f, 0.f, 255.f));
			rgb[idx + 1] = static_cast<unsigned char>(std::clamp(val * 0.87f, 0.f, 255.f));
			rgb[idx + 2] = static_cast<unsigned char>(std::clamp(val * 0.94f, 0.f, 255.f));
		}
	}
	return rgb;
}

inline int registerDexMeshPart(ExampleScene& scene, const DexMeshPart& m)
{
	const int sh = scene.registerMesh(m.verts9.data(), int(m.verts9.size() / 9), m.indices.data(), int(m.indices.size()));
	if (m.material == MaterialType::Emissive)
	{
		scene.setShapeMaterial(sh, MaterialType::Emissive, m.matParam);
	}
	else if (m.material == MaterialType::Metal)
	{
		scene.setShapeMaterial(sh, MaterialType::Metal, m.matParam);
	}
	else
	{
		scene.setShapeMaterial(sh, MaterialType::Lambertian, 0.f);
		if (m.coat > 0.f) scene.setShapeCoat(sh, m.coat, 0.10f, 0.55f);
	}
	return sh;
}

#if !defined(B4_CPU) && !defined(__EMSCRIPTEN__) && !defined(_WIN32)
// Dynamic dlopen wrapper for Bullet 4's pure C++/CUDA libdex_eval.so
struct DexEvalLib
{
	void* handle = nullptr;
	int (*num_robot_links)() = nullptr;
	const char* (*robot_link_name)(int) = nullptr;
	void* (*create)(int, int, int, unsigned int, float, int, const char*, const char*) = nullptr;
	int (*step)(void*, int) = nullptr;
	int (*sync)(void*) = nullptr;
	int (*write_vbo)(void*, int, const float*, const int*, int, int, uint64_t, uint64_t) = nullptr;
	int (*read_transforms)(void*, int, const float*, const int*, int, float*, float*) = nullptr;
	int (*read_pegs)(void*, int, const float*, float*) = nullptr;
	int (*set_pick)(void*, int, const float*, const float*) = nullptr;
	int (*clear_pick)(void*) = nullptr;
	int (*get_pick_anchor)(void*, float*) = nullptr;
	int (*stats)(void*, double*) = nullptr;
	void (*destroy)(void*) = nullptr;

	bool load(const std::string& path)
	{
		if (handle) return true;
		// Keep the evaluator's PPO symbols separate from those of the host.
		int flags = RTLD_NOW | RTLD_LOCAL;
#ifdef RTLD_DEEPBIND
		flags |= RTLD_DEEPBIND;
#endif
		handle = dlopen(path.c_str(), flags);
		if (!handle) return false;
		auto sym = [&](auto& fn, const char* name) {
			fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(dlsym(handle, name));
			return fn != nullptr;
		};
		const bool ok = sym(num_robot_links, "dex_eval_num_robot_links") &&
						sym(robot_link_name, "dex_eval_robot_link_name") && sym(create, "dex_eval_create") &&
						sym(step, "dex_eval_step") && sym(sync, "dex_eval_sync") &&
						sym(write_vbo, "dex_eval_write_vbo") && sym(read_transforms, "dex_eval_read_transforms") &&
						sym(stats, "dex_eval_stats") && sym(destroy, "dex_eval_destroy");
		// Optional pick ABI
		sym(read_pegs, "dex_eval_read_pegs");
		sym(set_pick, "dex_eval_set_pick");
		sym(clear_pick, "dex_eval_clear_pick");
		sym(get_pick_anchor, "dex_eval_get_pick_anchor");
		if (!ok)
		{
			dlclose(handle);
			handle = nullptr;
		}
		return ok;
	}

	bool supportsPick() const { return handle && read_pegs && set_pick && clear_pick && get_pick_anchor; }

	void unload()
	{
		if (handle)
		{
			dlclose(handle);
			handle = nullptr;
		}
	}
};
#endif

// -----------------------------------------------------------------------------
// NVIDIA Dex Sample
// -----------------------------------------------------------------------------
class NvidiaDexSample : public RigidBodySample
{
public:
	static constexpr float kPolicyHz = 60.0f;
	static constexpr float kPolicyDt = 1.0f / kPolicyHz;
	static constexpr float kSpacingX = 1.85f;
	static constexpr float kSpacingY = 2.05f;
	static constexpr float kFloorZ = -0.26f;
	static constexpr int kDefaultSeedRand = 583726;
	static constexpr int kDefaultSeedUpright = 5417;

	static constexpr int kEnvChoices[5] = {64, 256, 1024, 4096, 8192};
	static constexpr int kRenderChoices[5] = {1, 4, 9, 16, 25};

	void defineParams(ParamList& p) override
	{
		p.addCombo("Policy", {"Randomized 3D Pose (Guarded LSTM)", "Upright Assisted (MLP)"}, 0, true,
				   "Unassisted full-DR guarded C+ recurrent LSTM (default) vs earlier upright assisted MLP");
		p.addCombo("Parallel Envs", {"64", "256", "1,024", "4,096", "8,192"}, 2, true,
				   "Parallel Rizon 4s + Sharpa Wave environments simulated on GPU");
		p.addCombo("Rendered Robots", {"1 (Single)", "4 (2x2)", "9 (3x3)", "16 (4x4)", "25 (5x5)"}, 4, true,
				   "Robot stations drawn in the viewport (world 0 sits dead-center at origin)");
		p.addBool("Close-Up Camera", true, false, "Frame central world 0 up close with neighboring stations behind it");
		p.addFloat("Orbit Speed (deg/s)", 0.f, -45.f, 45.f, false, "Slowly orbit camera around the focused robot");
		p.addFloat("Upright Jitter (mm)", 25.f, 0.f, 50.f, true, "XY & table height jitter (used by Upright Assisted)");
		p.addInt("Seed", kDefaultSeedRand, 1, 9999999, true, "Randomized episode RNG seed");
		p.addButton("Reset Episode", "Reset all parallel Rizon-Sharpa stations with a fresh seed");
	}

	void setup(ExampleContext& ctx) override
	{
		cleanupDex();
		m_useCudaEval = false;
		m_accumDt = 0.f;
		m_policySteps = 0;
		m_envStepsPerSec = 0.0;
		std::memset(m_stats, 0, sizeof(m_stats));
		m_wallStart = std::chrono::steady_clock::now();

		if (ctx.setVsyncFn) ctx.setVsyncFn(true);

		m_policyMode = std::clamp(ctx.params->getInt("Policy", 0), 0, 1);
		const int envIdx = std::clamp(ctx.params->getInt("Parallel Envs", 2), 0, 4);
		const int renIdx = std::clamp(ctx.params->getInt("Rendered Robots", 4), 0, 4);
		m_numEnvs = kEnvChoices[envIdx];
		m_renderN = std::min(m_numEnvs, kRenderChoices[renIdx]);
		m_closeup = ctx.params->getBool("Close-Up Camera", true);
		m_jitterMm = ctx.params->getFloat("Upright Jitter (mm)", 25.f);
		m_seed = ctx.params->getInt("Seed", m_policyMode == 0 ? kDefaultSeedRand : kDefaultSeedUpright);
		if (m_seedMode >= 0 && m_seedMode != m_policyMode)
		{
			m_seed = (m_policyMode == 0) ? kDefaultSeedRand : kDefaultSeedUpright;
			if (Param* sp = ctx.params->find("Seed")) sp->intVal = m_seed;
		}
		m_seedMode = m_policyMode;

		locateDexResources(ctx);
		m_waitingForAssets = false;

		if (m_dexRootDir.empty() && !ctx.offline)
		{
			destroyWorld();
			m_waitingForAssets = true;
			m_useCudaEval = false;
			ctx.scene->setBackgroundColor(0.08f, 0.09f, 0.11f);
			ctx.bodyCount = 0;
			m_assetFetcher.startDownload({"dex/renders/visuals.npz"}, false, ctx.dataDir, ctx.assetsDir, false);
			ctx.statusText = "NVIDIA Dex: downloading meshes (29 MB)...";
			return;
		}

#if !defined(B4_CPU) && !defined(__EMSCRIPTEN__) && !defined(_WIN32)
		if (!ctx.offline && !m_dexRootDir.empty() && !m_dexLibPath.empty())
		{
			if (setupCudaEval(ctx))
			{
				m_useCudaEval = true;
				applyDexCamera(*ctx.scene, m_closeup);
				return;
			}
		}
#endif
		setupBullet4Fallback(ctx);
		applyDexCamera(*ctx.scene, m_closeup);
	}

	void step(ExampleContext& ctx, float dt) override
	{
		if (m_waitingForAssets)
		{
			if (m_assetFetcher.state() == AssetFetcher::State::Ready)
			{
				ctx.requestRestart = true;
				return;
			}
			ctx.statusText = m_assetFetcher.statusMessage();
			return;
		}
		const bool cu = ctx.params->getBool("Close-Up Camera", true);
		if (cu != m_closeup)
		{
			m_closeup = cu;
			applyDexCamera(*ctx.scene, m_closeup);
		}
		if (ctx.params->consumeButton("Reset Episode"))
		{
			m_seed += 1;
			if (Param* sp = ctx.params->find("Seed")) sp->intVal = m_seed;
			ctx.requestRestart = true;
			return;
		}
		const float orbitDegSec = ctx.params->getFloat("Orbit Speed (deg/s)", 0.f);
		if (std::fabs(orbitDegSec) > 1e-3f && !ctx.offline)
		{
			ctx.scene->orbitCameraYaw(orbitDegSec * std::min(dt, 0.05f));
		}

#if !defined(B4_CPU) && !defined(__EMSCRIPTEN__) && !defined(_WIN32)
		if (m_useCudaEval && m_evalHandle)
		{
			stepCudaEval(ctx, dt);
			return;
		}
#endif
		stepAndSync(ctx, dt);
		ctx.statusText = "NVIDIA Dex (Bullet 4 Fallback) | Right-drag the green peg93 to test board571 insertion";
	}

	void drawOverlay(ExampleContext& ctx) override
	{
		if (!m_waitingForAssets) return;
		drawAssetDownloadCard(ctx, m_assetFetcher, "NVIDIA Dex",
							  "Flexiv Rizon 4s + Sharpa Wave 5-finger hand + FMB board/peg meshes (~29 MB)",
							  [&]() {
								  m_assetFetcher.startDownload({"dex/renders/visuals.npz"}, false, ctx.dataDir,
															   ctx.assetsDir, false);
							  });
	}

	void drawGui(ExampleContext& ctx) override
	{
		if (m_waitingForAssets)
		{
			drawAssetDownloadSidebar(ctx, m_assetFetcher, [&]() {
				m_assetFetcher.startDownload({"dex/renders/visuals.npz"}, false, ctx.dataDir, ctx.assetsDir, false);
			});
			return;
		}
		ImGui::Spacing();
		ImGui::Separator();
		if (m_useCudaEval)
		{
			ImGui::TextColored(ImVec4(0.32f, 0.88f, 0.56f, 1.0f), "Backend: libdex_eval.so (Exact nvidia_dex.py CUDA)");
			ImGui::Text("Mode: %s", m_policyMode == 0 ? "Randomized 3D-Pose (Guarded LSTM)" : "Upright Assisted (MLP)");
			ImGui::Text("Envs: %d | Rendered: %d (%dx%d grid)", m_numEnvs, m_renderN, m_gridCols, m_gridRows);
			if (m_policyMode == 0)
			{
				ImGui::Text("Socket: %.1f%% | 2s Holds: %.1f%% | Lifts: %.1f%%", m_stats[0] * 100.0, m_stats[1] * 100.0,
							m_stats[5] * 100.0);
			}
			else
			{
				ImGui::Text("Pickup: %.1f%% | Seated: %.1f%% | Cleared: %.1f%%", m_stats[4] * 100.0, m_stats[5] * 100.0,
							m_stats[6] * 100.0);
			}
			ImGui::Text("Throughput: %.2fM env-steps/s | Invalid: %d", m_envStepsPerSec * 1e-6, int(m_stats[3]));
			ImGui::TextDisabled("Zero-copy CUDA-GL VBO: %s", m_lastZeroCopy ? "ON" : "CPU fallback");
		}
		else
		{
			ImGui::TextColored(ImVec4(0.95f, 0.78f, 0.32f, 1.0f), "Backend: Bullet 4 Rigid-Body Station (%s)",
							   m_assets.valid ? "Exact visuals.npz" : "Procedural");
			ImGui::TextWrapped("To run the full 4,096-env pre-trained CUDA LSTM policy (nvidia_dex.py), build "
							   "libdex_eval.so in Bullet 4 (export_dex_cpp.py + cmake --build build-cpp-rl "
							   "--target dex_eval) or set B4_DEX_LIB / MMP_DEX_ROOT.");
			ImGui::TextDisabled("Right-drag the green peg93 to drop/insert into the orange board571.");
		}
	}

	void teardown(ExampleContext& ctx) override
	{
		m_assetFetcher.cancel();
		cleanupDex();
		RigidBodySample::teardown(ctx);
	}

	bool onPick(ExampleContext& ctx, Vec3 ro, Vec3 rd, float& hitDist) override
	{
#if !defined(B4_CPU) && !defined(__EMSCRIPTEN__) && !defined(_WIN32)
		if (m_useCudaEval && m_evalHandle && m_evalLib.supportsPick())
		{
			std::vector<float> pegPos(size_t(m_renderN) * 3);
			if (!m_evalLib.read_pegs(m_evalHandle, m_renderN, m_xyOffsets.data(), pegPos.data())) return false;

			// Exact ray-sphere pick test matching nvidia_dex.py::start_pick (7.5 cm pick radius around peg93).
			const float rLen = std::sqrt(rd.x * rd.x + rd.y * rd.y + rd.z * rd.z);
			if (rLen < 1e-8f) return false;
			const Vec3 d(rd.x / rLen, rd.y / rLen, rd.z / rLen);
			constexpr float kRadius = 0.075f;
			constexpr float kR2 = kRadius * kRadius;

			int bestW = -1;
			float bestT = 200.f;
			Vec3 bestCenter(0.f, 0.f, 0.f);
			for (int w = 0; w < m_renderN; ++w)
			{
				const Vec3 c(pegPos[3 * w + 0], pegPos[3 * w + 1], pegPos[3 * w + 2]);
				const Vec3 oc(c.x - ro.x, c.y - ro.y, c.z - ro.z);
				const float proj = oc.x * d.x + oc.y * d.y + oc.z * d.z;
				if (proj <= 0.f || proj >= bestT) continue;
				const float d2 = oc.x * oc.x + oc.y * oc.y + oc.z * oc.z - proj * proj;
				if (d2 > kR2) continue;
				const float th = std::max(0.05f, proj - std::sqrt(std::max(0.f, kR2 - d2)));
				if (th < bestT)
				{
					bestT = th;
					bestW = w;
					bestCenter = c;
				}
			}
			if (bestW < 0) return false;

			m_cudaPickWorld = bestW;
			m_cudaPickGridOff = Vec3(m_xyOffsets[size_t(bestW) * 2 + 0], m_xyOffsets[size_t(bestW) * 2 + 1], 0.f);
			m_cudaPickTarget = Vec3(ro.x + d.x * bestT, ro.y + d.y * bestT, ro.z + d.z * bestT);
			m_cudaPickAnchor = bestCenter;
			const float tgtLocal[3] = {m_cudaPickTarget.x - m_cudaPickGridOff.x,
									   m_cudaPickTarget.y - m_cudaPickGridOff.y, m_cudaPickTarget.z};
			const float gxy[2] = {m_cudaPickGridOff.x, m_cudaPickGridOff.y};
			m_evalLib.set_pick(m_evalHandle, bestW, tgtLocal, gxy);
			hitDist = bestT;
			return true;
		}
#endif
		return RigidBodySample::onPick(ctx, ro, rd, hitDist);
	}

	void onDrag(ExampleContext& ctx, Vec3 ro, Vec3 rd, float hitDist) override
	{
#if !defined(B4_CPU) && !defined(__EMSCRIPTEN__) && !defined(_WIN32)
		if (m_useCudaEval && m_evalHandle && m_cudaPickWorld >= 0 && m_evalLib.supportsPick())
		{
			const float rLen = std::sqrt(rd.x * rd.x + rd.y * rd.y + rd.z * rd.z);
			if (rLen < 1e-8f) return;
			const Vec3 d(rd.x / rLen, rd.y / rLen, rd.z / rLen);
			m_cudaPickTarget = Vec3(ro.x + d.x * hitDist, ro.y + d.y * hitDist, ro.z + d.z * hitDist);
			const float tgtLocal[3] = {m_cudaPickTarget.x - m_cudaPickGridOff.x,
									   m_cudaPickTarget.y - m_cudaPickGridOff.y, m_cudaPickTarget.z};
			const float gxy[2] = {m_cudaPickGridOff.x, m_cudaPickGridOff.y};
			m_evalLib.set_pick(m_evalHandle, m_cudaPickWorld, tgtLocal, gxy);
			return;
		}
#endif
		RigidBodySample::onDrag(ctx, ro, rd, hitDist);
	}

	void onRelease(ExampleContext& ctx) override
	{
#if !defined(B4_CPU) && !defined(__EMSCRIPTEN__) && !defined(_WIN32)
		if (m_useCudaEval && m_evalHandle && m_cudaPickWorld >= 0 && m_evalLib.clear_pick)
		{
			m_evalLib.clear_pick(m_evalHandle);
			m_cudaPickWorld = -1;
			return;
		}
#endif
		RigidBodySample::onRelease(ctx);
	}

	const char* helpText() const override
	{
		if (m_useCudaEval)
			return "Right-drag ANY green peg93 to pull or disturb it while the Rizon 4s + Sharpa Wave LSTM policy "
				   "re-grasps, reorients, and inserts it into board571! Toggle Close-Up Camera to inspect the full grid.";
		return "NVIDIA Dex (Bullet 4 fallback): right-drag the green peg93 to drop or insert it into the orange board.";
	}

private:
	void computeGridOffsets(int renderN)
	{
		m_gridCols = std::max(1, int(std::ceil(std::sqrt(double(renderN)))));
		m_gridRows = std::max(1, (renderN + m_gridCols - 1) / m_gridCols);
		int focusSlot = (m_gridRows / 2) * m_gridCols + (m_gridCols / 2);
		if (focusSlot >= renderN) focusSlot = 0;

		std::vector<int> order(static_cast<size_t>(renderN));
		for (int i = 0; i < renderN; ++i) order[size_t(i)] = i;
		if (focusSlot != 0) std::swap(order[0], order[size_t(focusSlot)]);

		const int fx = focusSlot % m_gridCols;
		const int fy = focusSlot / m_gridCols;
		m_xyOffsets.assign(size_t(renderN) * 2, 0.f);
		for (int slot = 0; slot < renderN; ++slot)
		{
			const int w = order[size_t(slot)];
			const int gx = slot % m_gridCols;
			const int gy = slot / m_gridCols;
			m_xyOffsets[size_t(w) * 2 + 0] = float(gx - fx) * kSpacingX;
			m_xyOffsets[size_t(w) * 2 + 1] = float(gy - fy) * kSpacingY;
		}
	}

	void locateDexResources(const ExampleContext& ctx)
	{
		m_dexRootDir.clear();
		m_dexLibPath.clear();
#if !defined(__EMSCRIPTEN__)
		namespace fs = std::filesystem;
		std::vector<fs::path> rootCandidates;
		if (const char* env = std::getenv("MMP_DEX_ROOT"); env && env[0]) rootCandidates.push_back(fs::path(env));
		rootCandidates.push_back(fs::path(AssetFetcher::cacheRoot(ctx.assetsDir)) / "dex");
		if (!ctx.assetsDir.empty())
		{
			rootCandidates.push_back(fs::path(ctx.assetsDir) / "dex");
			rootCandidates.push_back(fs::path(ctx.assetsDir) / "MMP_Dex");
		}
		if (!ctx.dataDir.empty())
		{
			fs::path p(ctx.dataDir);
			rootCandidates.push_back(p / "assets" / "dex");
			rootCandidates.push_back(p / ".." / ".." / "final" / "metamorphysics_web" / "docs" / "data" / "dex");
			rootCandidates.push_back(p / ".." / ".." / "metamorphysics_web" / "docs" / "data" / "dex");
			rootCandidates.push_back(p / ".." / ".." / "MMP_Dex");
		}
		if (const char* home = std::getenv("HOME"); home && home[0])
		{
			rootCandidates.push_back(fs::path(home) / "dev" / "MMP_Dex");
		}
		// Prefer a full local MMP_Dex checkout (with runs/ checkpoints for libdex_eval.so) before falling back
		// to a cached visual-only pack so local CUDA policy evaluation is never shadowed by the cache.
		for (const auto& c : rootCandidates)
		{
			std::error_code ec;
			if (fs::is_regular_file(c / "renders" / "visuals.npz", ec) && fs::is_directory(c / "runs", ec))
			{
				m_dexRootDir = fs::canonical(c, ec).string();
				if (m_dexRootDir.empty()) m_dexRootDir = c.string();
				break;
			}
		}
		if (m_dexRootDir.empty())
		{
			for (const auto& c : rootCandidates)
			{
				std::error_code ec;
				if (fs::is_regular_file(c / "renders" / "visuals.npz", ec))
				{
					m_dexRootDir = fs::canonical(c, ec).string();
					if (m_dexRootDir.empty()) m_dexRootDir = c.string();
					break;
				}
			}
		}

		std::vector<fs::path> libCandidates;
		if (const char* env = std::getenv("B4_DEX_LIB"); env && env[0]) libCandidates.push_back(fs::path(env));
#ifdef B4_DEX_EVAL_PATH
		libCandidates.emplace_back(B4_DEX_EVAL_PATH);
#endif
		if (!ctx.dataDir.empty())
			libCandidates.push_back(fs::path(ctx.dataDir) / ".." / "build-cpp-rl" / "libdex_eval.so");
		if (const char* env = std::getenv("MMP_DIR"); env && env[0])
		{
			libCandidates.push_back(fs::path(env) / "build-cpp-rl" / "libdex_eval.so");
		}
		if (!ctx.dataDir.empty())
		{
			fs::path p(ctx.dataDir);
			libCandidates.push_back(p / ".." / ".." / "metamorphysics" / "build-cpp-rl" / "libdex_eval.so");
		}
		if (const char* home = std::getenv("HOME"); home && home[0])
		{
			libCandidates.push_back(fs::path(home) / "dev" / "metamorphysics" / "build-cpp-rl" / "libdex_eval.so");
		}
		for (const auto& c : libCandidates)
		{
			std::error_code ec;
			if (fs::is_regular_file(c, ec))
			{
				m_dexLibPath = fs::canonical(c, ec).string();
				if (m_dexLibPath.empty()) m_dexLibPath = c.string();
				break;
			}
		}
#else
		(void)ctx;
#endif
	}

	void applyDexCamera(ExampleScene& scene, bool closeup)
	{
		scene.setBackgroundColor(0.74f, 0.83f, 0.93f);
		const bool cu = (m_renderN <= 1) || closeup;
		if (cu)
		{
			scene.setCamera(Vec3(0.48f, -0.04f, 0.34f), 1.18f, 38.f, -22.f, 2, 0.02f, 200.f);
			scene.setShadowMapWorldSize(2.4f);
		}
		else
		{
			const float g = float(std::max(m_gridCols, m_gridRows));
			const float dist = 1.85f + 1.35f * (g - 1.f);
			scene.setCamera(Vec3(0.35f, 0.f, 0.25f), dist, 42.f, -34.f, 2, 0.02f, 200.f);
			const float span = std::hypot(float(m_gridCols) * kSpacingX, float(m_gridRows) * kSpacingY);
			scene.setShadowMapWorldSize(std::max(4.0f, span * 1.1f));
		}
	}

#if !defined(B4_CPU) && !defined(__EMSCRIPTEN__) && !defined(_WIN32)
	bool setupCudaEval(ExampleContext& ctx)
	{
		if (!m_evalLib.load(m_dexLibPath)) return false;

		int dev = 0;
		cudaGetDevice(&dev);
		m_evalHandle = m_evalLib.create(dev, m_numEnvs, m_policyMode, static_cast<unsigned int>(m_seed), m_jitterMm, 1,
										m_dexRootDir.c_str(), nullptr);
		if (!m_evalHandle) return false;

		std::map<std::string, int> linkIndex;
		const int nLinks = m_evalLib.num_robot_links();
		for (int i = 0; i < nLinks; ++i)
		{
			const char* nm = m_evalLib.robot_link_name(i);
			if (nm && nm[0]) linkIndex[nm] = i;
		}
		if (!loadDexVisualAssets(m_dexRootDir + "/renders/visuals.npz", linkIndex, m_assets))
		{
			m_evalLib.destroy(m_evalHandle);
			m_evalHandle = nullptr;
			return false;
		}

		computeGridOffsets(m_renderN);
		const int nParts = int(m_assets.robotParts.size());
		m_partLinkIdx.resize(size_t(nParts));
		for (int i = 0; i < nParts; ++i) m_partLinkIdx[size_t(i)] = m_assets.robotParts[size_t(i)].linkIdx;

		const int totalInst = 1 + 3 * m_renderN + (nParts + 4) * m_renderN + 32;
		ctx.scene->reserveInstances(totalInst);

		// 1. Bright mirror-polished studio marble floor (exact nvidia_dex.py / browser_examples.py)
		const float floorHx = std::max(12.f, float(m_gridCols) * kSpacingX * 0.8f + 8.f);
		const float floorHy = std::max(12.f, float(m_gridRows) * kSpacingY * 0.8f + 8.f);
		const int marbleTex = ctx.scene->registerMarbleTexture(512);
		const int floorSh = (marbleTex >= 0)
								? ctx.scene->registerTexturedBox(floorHx, floorHy, 0.05f, marbleTex,
																 std::max(10.f, (2.f * floorHx) / 2.2f))
								: ctx.scene->registerBox(floorHx, floorHy, 0.05f);
		ctx.scene->setShapeMaterial(floorSh, MaterialType::Lambertian, 0.08f);
		ctx.scene->setShapeCoat(floorSh, 0.22f, 0.015f, 0.65f);
		ctx.scene->addInstance(floorSh, Vec3(0.f, 0.f, kFloorZ - 0.05f), Quat(),
							   (marbleTex >= 0) ? Vec3(0.76f, 0.80f, 0.86f) : Vec3(0.56f, 0.60f, 0.66f));

		// 2. Static robot pedestals & glowing cyan accent trim (1 per rendered station)
		const int baseSh = ctx.scene->registerBox(0.58f, 0.68f, 0.037f);
		ctx.scene->setShapeMaterial(baseSh, MaterialType::Metal, 0.25f);
		const float legHz = std::max(0.05f, (-0.074f - kFloorZ) * 0.5f);
		const int legSh = ctx.scene->registerBox(0.54f, 0.64f, legHz);
		const int trimSh = ctx.scene->registerBox(0.585f, 0.685f, 0.004f);
		ctx.scene->setShapeMaterial(trimSh, MaterialType::Emissive, 1.0f);

		for (int w = 0; w < m_renderN; ++w)
		{
			const float ox = m_xyOffsets[size_t(w) * 2 + 0];
			const float oy = m_xyOffsets[size_t(w) * 2 + 1];
			ctx.scene->addInstance(baseSh, Vec3(ox + 0.30f, oy, -0.037f), Quat(), Vec3(0.24f, 0.28f, 0.33f));
			ctx.scene->addInstance(legSh, Vec3(ox + 0.30f, oy, (kFloorZ - 0.074f) * 0.5f), Quat(),
								   Vec3(0.16f, 0.19f, 0.23f));
			ctx.scene->addInstance(trimSh, Vec3(ox + 0.30f, oy, -0.068f), Quat(), Vec3(0.07f, 0.72f, 0.88f));
		}

		// 3. Dynamic instances in exact shape-major order for zero-copy k_dex_write_vbo():
		//    [0..nParts-1] robot links, [nParts] peg93, [nParts+1] board571, [nParts+2] worktop, [nParts+3] riser.
		m_dynHandles.clear();
		m_dynHandles.reserve(size_t(nParts + 4) * size_t(m_renderN));

		for (const auto& m : m_assets.robotParts)
		{
			const int sh = registerDexMeshPart(*ctx.scene, m);
			for (int w = 0; w < m_renderN; ++w) m_dynHandles.push_back(ctx.scene->addInstance(sh, Vec3(), Quat(), m.color));
		}
		{
			const int pegSh = registerDexMeshPart(*ctx.scene, m_assets.peg);
			for (int w = 0; w < m_renderN; ++w)
				m_dynHandles.push_back(ctx.scene->addInstance(pegSh, Vec3(), Quat(), m_assets.peg.color));
		}
		{
			const int boardSh = registerDexMeshPart(*ctx.scene, m_assets.board);
			for (int w = 0; w < m_renderN; ++w)
				m_dynHandles.push_back(ctx.scene->addInstance(boardSh, Vec3(), Quat(), m_assets.board.color));
		}
		{
			const auto wtRgb = makeWorktopRgb(512);
			const int wtTex = ctx.scene->registerTexture(wtRgb.data(), 512, 512, false);
			const int wtSh = (wtTex >= 0) ? ctx.scene->registerTexturedBox(0.368f, 0.610f, 0.012f, wtTex, 2.0f)
										  : ctx.scene->registerBox(0.368f, 0.610f, 0.012f);
			ctx.scene->setShapeCoat(wtSh, 0.08f, 0.12f, 0.5f);
			for (int w = 0; w < m_renderN; ++w)
				m_dynHandles.push_back(ctx.scene->addInstance(wtSh, Vec3(), Quat(), Vec3(0.46f, 0.52f, 0.58f)));
		}
		{
			const int riserSh = ctx.scene->registerBox(0.340f, 0.580f, 0.110f);
			ctx.scene->setShapeMaterial(riserSh, MaterialType::Metal, 0.30f);
			for (int w = 0; w < m_renderN; ++w)
				m_dynHandles.push_back(ctx.scene->addInstance(riserSh, Vec3(), Quat(), Vec3(0.22f, 0.26f, 0.30f)));
		}

		ctx.scene->commitTransforms();

		// Check contiguous VBO slot range for zero-copy CUDA-GL writes
		m_firstSlot = m_dynHandles.empty() ? -1 : ctx.scene->getInternalInstanceSlot(m_dynHandles[0]);
		m_vboContiguous = (m_firstSlot >= 0);
		if (m_vboContiguous)
		{
			for (size_t k = 0; k < m_dynHandles.size(); ++k)
			{
				if (ctx.scene->getInternalInstanceSlot(m_dynHandles[k]) != m_firstSlot + int(k))
				{
					m_vboContiguous = false;
					break;
				}
			}
		}

		syncCudaEvalTransforms(*ctx.scene);
		m_evalLib.stats(m_evalHandle, m_stats);
		ctx.bodyCount = m_numEnvs * 53;
		ctx.contactCount = 0;
		return true;
	}

	void syncCudaEvalTransforms(ExampleScene& scene)
	{
		const int nParts = int(m_partLinkIdx.size());
		m_lastZeroCopy = false;
		if (m_vboContiguous && m_firstSlot >= 0)
		{
			m_lastZeroCopy = scene.writeInstanceVboFromGpu([&](uint64_t posPtr, uint64_t ornPtr, int totalInst) {
				if (m_firstSlot + (nParts + 4) * m_renderN > totalInst) return false;
				return m_evalLib.write_vbo(m_evalHandle, m_renderN, m_xyOffsets.data(), m_partLinkIdx.data(), nParts,
										   m_firstSlot, posPtr, ornPtr) != 0;
			});
		}
		if (!m_lastZeroCopy)
		{
			const int total = (nParts + 4) * m_renderN;
			m_cpuPos3.resize(size_t(total) * 3);
			m_cpuOrn4.resize(size_t(total) * 4);
			if (m_evalLib.read_transforms(m_evalHandle, m_renderN, m_xyOffsets.data(), m_partLinkIdx.data(), nParts,
										  m_cpuPos3.data(), m_cpuOrn4.data()))
			{
				for (int k = 0; k < total && k < int(m_dynHandles.size()); ++k)
				{
					scene.setTransform(m_dynHandles[size_t(k)],
									   Vec3(m_cpuPos3[3 * k + 0], m_cpuPos3[3 * k + 1], m_cpuPos3[3 * k + 2]),
									   Quat(m_cpuOrn4[4 * k + 0], m_cpuOrn4[4 * k + 1], m_cpuOrn4[4 * k + 2],
											m_cpuOrn4[4 * k + 3]));
				}
				scene.commitTransforms();
			}
		}
	}

	void stepCudaEval(ExampleContext& ctx, float dt)
	{
		int stepsToRun = 1;
		if (!ctx.offline)
		{
			m_accumDt += std::min(dt, 0.1f);
			stepsToRun = 0;
			while (m_accumDt >= kPolicyDt && stepsToRun < 4)
			{
				m_accumDt -= kPolicyDt;
				++stepsToRun;
			}
		}
		if (stepsToRun > 0)
		{
			m_evalLib.step(m_evalHandle, stepsToRun);
			m_policySteps += stepsToRun;
		}
		syncCudaEvalTransforms(*ctx.scene);
		if (m_cudaPickWorld >= 0 && ctx.solver->showDebugLines)
		{
			float wa[3] = {};
			if (m_evalLib.get_pick_anchor && m_evalLib.get_pick_anchor(m_evalHandle, wa))
				m_cudaPickAnchor = Vec3(wa[0], wa[1], wa[2]);
			ctx.scene->drawLine(m_cudaPickAnchor, m_cudaPickTarget, Vec3(0.2f, 0.95f, 0.45f), 3.f);
		}

		if (m_policySteps > 0 && ((m_policySteps % 20) == 0 || m_policySteps <= 2 || ctx.offline))
		{
			m_evalLib.stats(m_evalHandle, m_stats);
			const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - m_wallStart).count();
			m_envStepsPerSec = (wall > 1e-6) ? (double(m_numEnvs) * double(m_policySteps) / wall) : 0.0;
		}
		ctx.bodyCount = m_numEnvs * 53;
		ctx.contactCount = 0;

		char buf[240];
		if (m_policyMode == 0)
		{
			std::snprintf(buf, sizeof(buf),
						  "%d envs (%d drawn) | socket %.1f%% | 2s holds %.1f%% | %.2fM env-steps/s", m_numEnvs,
						  m_renderN, m_stats[0] * 100.0, m_stats[1] * 100.0, m_envStepsPerSec * 1e-6);
		}
		else
		{
			std::snprintf(buf, sizeof(buf),
						  "%d envs (%d drawn) | pickup %.1f%% | seated %.1f%% | cleared %.1f%% | %.2fM env-steps/s",
						  m_numEnvs, m_renderN, m_stats[4] * 100.0, m_stats[5] * 100.0, m_stats[6] * 100.0,
						  m_envStepsPerSec * 1e-6);
		}
		ctx.statusText = buf;
	}
#endif

	// Bullet 4 rigid-body station fallback (CPU -DB4_CPU=ON, WebAssembly, offline CTest, or standalone bullet4)
	void setupBullet4Fallback(ExampleContext& ctx)
	{
		m_numEnvs = 1;
		m_renderN = 1;
		computeGridOffsets(1);

		createWorld(*ctx.solver, 32, 2048, 2, 128, 128, 1 << 14, 32);
		m_pipeline->setCenterOfMassOffsets(false);
		m_pipeline->setUseStepGraph(false);
		const float g[3] = {0.f, 0.f, -9.81f};
		m_pipeline->setGravity(g);

		// Studio marble floor at z = kFloorZ
		const int marbleTex = ctx.scene->registerMarbleTexture(512);
		int floorVis = (marbleTex >= 0) ? ctx.scene->registerTexturedBox(12.f, 12.f, 0.05f, marbleTex, 11.f)
										: ctx.scene->registerBox(12.f, 12.f, 0.05f);
		ctx.scene->setShapeMaterial(floorVis, MaterialType::Lambertian, 0.08f);
		ctx.scene->setShapeCoat(floorVis, 0.22f, 0.015f, 0.65f);
		int dummyVis = -1;
		const int floorCol = addBoxShape(*ctx.scene, 12.f, 12.f, 0.05f, dummyVis);
		const float fp[4] = {0.f, 0.f, kFloorZ - 0.05f, 0.f};
		const float fq[4] = {0.f, 0.f, 0.f, 1.f};
		m_groundBody = m_pipeline->registerPhysicsInstance(0.f, fp, fq, floorCol, 0, false);
		ctx.scene->addInstance(floorVis, Vec3(0.f, 0.f, kFloorZ - 0.05f), Quat(),
							   (marbleTex >= 0) ? Vec3(0.76f, 0.80f, 0.86f) : Vec3(0.56f, 0.60f, 0.66f));

		// Worktop table (static physics box at z = 0.23 m) + pedestal + cyan trim
		const float tableZ = 0.23f;
		const auto wtRgb = makeWorktopRgb(512);
		const int wtTex = ctx.scene->registerTexture(wtRgb.data(), 512, 512, false);
		const int wtVis = (wtTex >= 0) ? ctx.scene->registerTexturedBox(0.368f, 0.610f, 0.012f, wtTex, 2.0f)
									   : ctx.scene->registerBox(0.368f, 0.610f, 0.012f);
		ctx.scene->setShapeCoat(wtVis, 0.08f, 0.12f, 0.5f);
		const int wtCol = addBoxShape(*ctx.scene, 0.368f, 0.610f, 0.012f, dummyVis);
		const float wp[4] = {0.585f, 0.f, tableZ - 0.012f, 0.f};
		m_pipeline->registerPhysicsInstance(0.f, wp, fq, wtCol, 0, false);
		ctx.scene->addInstance(wtVis, Vec3(0.585f, 0.f, tableZ - 0.012f), Quat(), Vec3(0.46f, 0.52f, 0.58f));

		const int riserSh = ctx.scene->registerBox(0.340f, 0.580f, 0.110f);
		ctx.scene->setShapeMaterial(riserSh, MaterialType::Metal, 0.30f);
		ctx.scene->addInstance(riserSh, Vec3(0.585f, 0.f, tableZ - 0.024f - 0.110f), Quat(), Vec3(0.22f, 0.26f, 0.30f));

		const int baseSh = ctx.scene->registerBox(0.58f, 0.68f, 0.037f);
		ctx.scene->setShapeMaterial(baseSh, MaterialType::Metal, 0.25f);
		ctx.scene->addInstance(baseSh, Vec3(0.30f, 0.f, -0.037f), Quat(), Vec3(0.24f, 0.28f, 0.33f));
		const int trimSh = ctx.scene->registerBox(0.585f, 0.685f, 0.004f);
		ctx.scene->setShapeMaterial(trimSh, MaterialType::Emissive, 1.0f);
		ctx.scene->addInstance(trimSh, Vec3(0.30f, 0.f, -0.068f), Quat(), Vec3(0.07f, 0.72f, 0.88f));

		// Exact ready-pose snapshot of the Flexiv Rizon 4s arm + Sharpa Wave 5-finger hand (38 visual links)
		// so Windows/macOS/CPU builds render the full robot meshes from visuals.npz instead of a cylinder.
		struct DexReadyLink
		{
			const char* name;
			Vec3 pos;
			Quat orn;
		};
		static const DexReadyLink kReadyLinks[] = {
			{"adapter_link", {0.55147f, 0.09592f, 0.69728f}, {-0.60245f, 0.29092f, -0.22212f, 0.70928f}},
			{"base_link", {0.00000f, 0.00000f, 0.00000f}, {0.00000f, 0.00000f, 0.00000f, 1.00000f}},
			{"link1", {0.00000f, 0.00000f, 0.15500f}, {0.00000f, 0.00000f, 0.89638f, 0.44328f}},
			{"link2", {-0.02384f, -0.01821f, 0.36500f}, {0.26134f, -0.12924f, 0.85744f, 0.42402f}},
			{"link3", {0.01775f, -0.13032f, 0.53515f}, {0.08120f, -0.28001f, 0.89181f, -0.34595f}},
			{"link4", {0.07988f, -0.18317f, 0.71050f}, {-0.03097f, 0.66735f, 0.44399f, 0.59712f}},
			{"link5", {0.22134f, -0.05509f, 0.76181f}, {-0.60548f, 0.28233f, -0.32282f, 0.67043f}},
			{"link6", {0.37027f, 0.06628f, 0.75239f}, {-0.24240f, 0.65429f, -0.64192f, 0.31793f}},
			{"link7", {0.46711f, 0.00598f, 0.68428f}, {-0.44526f, 0.49932f, 0.06621f, 0.74029f}},
			{"right_hand_C_MC", {0.57596f, 0.12204f, 0.70105f}, {-0.22029f, 0.63171f, 0.34447f, 0.65860f}},
			{"right_hand_wrist", {0.55623f, 0.10100f, 0.69801f}, {-0.22029f, 0.63171f, 0.34447f, 0.65860f}},
			{"right_index_DP", {0.67149f, 0.26878f, 0.72753f}, {-0.57831f, -0.30756f, 0.26646f, 0.70708f}},
			{"right_index_MCP_VL", {0.61899f, 0.21194f, 0.71452f}, {-0.56984f, -0.32055f, 0.23836f, 0.71813f}},
			{"right_index_MP", {0.65042f, 0.24571f, 0.72350f}, {-0.57813f, -0.30790f, 0.26604f, 0.70724f}},
			{"right_index_PP", {0.61899f, 0.21194f, 0.71452f}, {0.90746f, 0.40267f, 0.05898f, -0.10437f}},
			{"right_index_elastomer", {0.67149f, 0.26878f, 0.72753f}, {0.04383f, -0.08494f, 0.92971f, 0.35568f}},
			{"right_middle_DP", {0.68710f, 0.25595f, 0.73436f}, {-0.55243f, -0.35610f, 0.21741f, 0.72162f}},
			{"right_middle_MCP_VL", {0.63593f, 0.20043f, 0.71287f}, {-0.55596f, -0.34407f, 0.20817f, 0.72745f}},
			{"right_middle_MP", {0.66656f, 0.23367f, 0.72574f}, {-0.55243f, -0.35610f, 0.21741f, 0.72162f}},
			{"right_middle_PP", {0.63593f, 0.20043f, 0.71287f}, {0.90089f, 0.40553f, 0.09810f, -0.11964f}},
			{"right_middle_elastomer", {0.68710f, 0.25595f, 0.73436f}, {0.01525f, -0.15394f, 0.92379f, 0.35027f}},
			{"right_pinky_DP", {0.70100f, 0.22920f, 0.69201f}, {-0.51675f, -0.19053f, 0.47005f, 0.68973f}},
			{"right_pinky_MC", {0.65393f, 0.16956f, 0.69517f}, {0.65460f, 0.13815f, 0.60944f, -0.42544f}},
			{"right_pinky_MCP_VL", {0.65912f, 0.16386f, 0.70096f}, {-0.51119f, -0.21068f, 0.37809f, 0.74253f}},
			{"right_pinky_MP", {0.68570f, 0.20257f, 0.69902f}, {-0.51670f, -0.19066f, 0.46988f, 0.68984f}},
			{"right_pinky_PP", {0.65912f, 0.16386f, 0.70096f}, {0.86857f, 0.45256f, -0.11152f, -0.16832f}},
			{"right_pinky_elastomer", {0.70100f, 0.22920f, 0.69201f}, {0.22625f, 0.05327f, 0.93353f, 0.27295f}},
			{"right_ring_DP", {0.69771f, 0.24105f, 0.72048f}, {-0.57762f, -0.31240f, 0.27813f, 0.70101f}},
			{"right_ring_MCP_VL", {0.64665f, 0.18283f, 0.70782f}, {-0.57116f, -0.31819f, 0.24133f, 0.71714f}},
			{"right_ring_MP", {0.67723f, 0.21743f, 0.71659f}, {-0.57652f, -0.31441f, 0.27567f, 0.70198f}},
			{"right_ring_PP", {0.64665f, 0.18283f, 0.70782f}, {0.90269f, 0.41419f, 0.05645f, -0.10208f}},
			{"right_ring_elastomer", {0.69771f, 0.24105f, 0.72048f}, {0.04456f, -0.07883f, 0.93458f, 0.34405f}},
			{"right_thumb_CMC_VL", {0.57114f, 0.15662f, 0.69723f}, {0.70260f, 0.24243f, -0.59181f, 0.31201f}},
			{"right_thumb_DP", {0.62316f, 0.17662f, 0.60921f}, {0.59875f, 0.42113f, -0.20063f, 0.65107f}},
			{"right_thumb_MC", {0.56759f, 0.16006f, 0.69647f}, {0.39734f, 0.51611f, -0.08588f, 0.75390f}},
			{"right_thumb_MCP_VL", {0.60114f, 0.16714f, 0.63997f}, {0.60510f, 0.44258f, -0.18059f, 0.63669f}},
			{"right_thumb_PP", {0.60114f, 0.16714f, 0.63997f}, {-0.03700f, 0.43966f, 0.15592f, 0.88376f}},
			{"right_thumb_elastomer", {0.62316f, 0.17662f, 0.60921f}, {0.73516f, -0.51466f, -0.28472f, 0.33704f}},
		};
		constexpr int kNumReadyLinks = int(sizeof(kReadyLinks) / sizeof(kReadyLinks[0]));

		// Orange board571 + dynamic green peg93 (interactive right-drag body!)
		int boardVis = -1, pegVis = -1;
		if (!m_dexRootDir.empty())
		{
			std::map<std::string, int> linkIndex;
			for (int i = 0; i < kNumReadyLinks; ++i) linkIndex[kReadyLinks[i].name] = i;
			loadDexVisualAssets(m_dexRootDir + "/renders/visuals.npz", linkIndex, m_assets);
		}
		if (m_assets.valid)
		{
			boardVis = registerDexMeshPart(*ctx.scene, m_assets.board);
			pegVis = registerDexMeshPart(*ctx.scene, m_assets.peg);
		}
		else
		{
			boardVis = ctx.scene->registerBox(0.09f, 0.09f, 0.022f);
			ctx.scene->setShapeCoat(boardVis, 0.12f, 0.10f, 0.55f);
			pegVis = ctx.scene->registerBox(0.025f, 0.025f, 0.048f);
			ctx.scene->setShapeCoat(pegVis, 0.14f, 0.10f, 0.55f);
		}

		const int boardCol = addBoxShape(*ctx.scene, 0.09f, 0.09f, 0.020f, dummyVis);
		const float bp[4] = {0.65f, -0.22f, tableZ + (m_assets.valid ? 0.f : 0.020f), 0.f};
		const float bq[4] = {0.f, 0.f, 1.f, 0.f};
		m_pipeline->registerPhysicsInstance(0.f, bp, bq, boardCol, 0, false);
		ctx.scene->addInstance(boardVis, Vec3(bp[0], bp[1], bp[2]), Quat(0.f, 0.f, 1.f, 0.f), Vec3(0.94f, 0.44f, 0.10f));

		const int pegCol = addBoxShape(*ctx.scene, 0.026f, 0.026f, 0.048f, dummyVis);
		const float pp[4] = {0.58f, 0.10f, tableZ + 0.075f, 0.f};
		const int pegBody = m_pipeline->registerPhysicsInstance(0.12f, pp, fq, pegCol, 0, false);
		m_np->getInternalData()->m_bodyBufferCPU->at(pegBody).m_frictionCoeff = 0.85f;
		const int pegInst = ctx.scene->addInstance(pegVis, Vec3(pp[0], pp[1], pp[2]), Quat(), Vec3(0.10f, 0.72f, 0.40f));
		ctx.scene->bindBodyInstance(pegBody, pegInst);
		m_visuals.push_back(BodyVisual{pegBody, pegInst, 0.075f, true});

		// Render full Flexiv Rizon 4s + Sharpa Wave robot meshes when visuals.npz is loaded;
		// otherwise keep a minimal pedestal silhouette until the background download completes.
		if (m_assets.valid && !m_assets.robotParts.empty())
		{
			for (const auto& part : m_assets.robotParts)
			{
				if (part.linkIdx < 0 || part.linkIdx >= kNumReadyLinks) continue;
				const int sh = registerDexMeshPart(*ctx.scene, part);
				if (sh >= 0)
					ctx.scene->addInstance(sh, kReadyLinks[part.linkIdx].pos, kReadyLinks[part.linkIdx].orn, part.color);
			}
		}
		else
		{
			const int armCol = ctx.scene->registerCylinder(0.055f, 0.14f, 2);
			ctx.scene->setShapeMaterial(armCol, MaterialType::Lambertian, 0.f);
			ctx.scene->setShapeCoat(armCol, 0.22f, 0.10f, 0.55f);
			ctx.scene->addInstance(armCol, Vec3(0.f, 0.f, 0.14f), Quat(), Vec3(0.48f, 0.53f, 0.58f));
			const int ringSh = ctx.scene->registerCylinder(0.058f, 0.008f, 2);
			ctx.scene->setShapeMaterial(ringSh, MaterialType::Emissive, 1.2f);
			ctx.scene->addInstance(ringSh, Vec3(0.f, 0.f, 0.28f), Quat(), Vec3(0.07f, 0.78f, 0.96f));
		}

		uploadWorld(*ctx.scene);
	}

	void cleanupDex()
	{
#if !defined(B4_CPU) && !defined(__EMSCRIPTEN__) && !defined(_WIN32)
		if (m_evalHandle && m_evalLib.destroy)
		{
			m_evalLib.destroy(m_evalHandle);
			m_evalHandle = nullptr;
		}
		m_cudaPickWorld = -1;
#endif
		m_dynHandles.clear();
		m_partLinkIdx.clear();
		m_xyOffsets.clear();
		m_firstSlot = -1;
		m_vboContiguous = false;
		m_lastZeroCopy = false;
	}

	std::string m_dexRootDir;
	std::string m_dexLibPath;
	DexVisualAssets m_assets;
	AssetFetcher m_assetFetcher;
	bool m_waitingForAssets = false;
	bool m_useCudaEval = false;

	int m_policyMode = 0;
	int m_numEnvs = 1024;
	int m_renderN = 25;
	int m_gridCols = 5;
	int m_gridRows = 5;
	bool m_closeup = true;
	float m_jitterMm = 25.f;
	int m_seed = kDefaultSeedRand;
	int m_seedMode = -1;

	float m_accumDt = 0.f;
	int m_policySteps = 0;
	double m_stats[8] = {};
	double m_envStepsPerSec = 0.0;
	std::chrono::steady_clock::time_point m_wallStart;

	std::vector<int> m_dynHandles;
	std::vector<int> m_partLinkIdx;
	std::vector<float> m_xyOffsets;
	std::vector<float> m_cpuPos3;
	std::vector<float> m_cpuOrn4;
	int m_firstSlot = -1;
	bool m_vboContiguous = false;
	bool m_lastZeroCopy = false;

#if !defined(B4_CPU) && !defined(__EMSCRIPTEN__) && !defined(_WIN32)
	DexEvalLib m_evalLib;
	void* m_evalHandle = nullptr;
	int m_cudaPickWorld = -1;
	Vec3 m_cudaPickGridOff{0.f, 0.f, 0.f};
	Vec3 m_cudaPickTarget{0.f, 0.f, 0.f};
	Vec3 m_cudaPickAnchor{0.f, 0.f, 0.f};
#endif
};

}  // namespace

void registerNvidiaDexSample()
{
	ExampleRegistry::global().add(
		"Robotics", "NVIDIA Dex",
		"Rizon 4s + Sharpa Wave pre-trained RL policy inserting FMB peg93 into board571 (nvidia_dex.py CUDA + Bullet 4 fallback)",
		[]() -> std::unique_ptr<Example> { return std::make_unique<NvidiaDexSample>(); });
}

}  // namespace b4
