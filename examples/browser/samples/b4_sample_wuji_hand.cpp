// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// b4_sample_wuji_hand.cpp: Wuji Hand 2 In-Hand Cube Reorientation (close C++ port of metamorphysics/examples/python/wuji_hand.py).
//
// Primary CUDA path (1:1 with wuji_hand.py):
//   - Statically links `wuji_cuda_eval` (`wuji_eval_create/step/sync/stats/write_vbo/read_transforms/destroy`)
//     and reads `docs/wuji/wuji_data.json` + `wuji_data.bin` + `docs/wuji/assets/{meshes.json,meshes.bin,die_red.png,die_blue.png}`.
//   - Simulates 1..16,384 parallel Wuji Hand 2 environments on GPU via the pre-trained RL policy (`mmp_ppo` BF16/TF32)
//     at 50 Hz policy / 200 Hz physics and renders up to 256 hands in a grid (SPACING_X=0.30 m, SPACING_Y=0.24 m),
//     writing GPU forward-kinematics transforms directly into the mapped CUDA-OpenGL instance VBO (zero host readback).
//
// Cross-platform CPU path (`-DB4_CPU=ON`, macOS, Windows CPU, WebAssembly):
//   - Statically links `wuji_cpu_core` running the exact same baked TDS dynamics and pre-trained RL policy from `wuji_data.bin`.
#include "b4_sample_common.h"
#include "b4_download_ui.h"
#include "wuji_core/wuji_core.h"
#ifdef B4_HAVE_WUJI_CUDA
#include "wuji_core/wuji_cuda_eval.h"
#endif

#include "imgui.h"
#include "bullet4/rigidbody/gpu_articulations_cuda.h"

#include "stb_image/stb_image.h"

#if !defined(__EMSCRIPTEN__) && !defined(B4_CPU)
#include <cuda_runtime.h>
#endif
#ifdef __EMSCRIPTEN__
#include <emscripten.h>
#endif

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace b4
{
namespace
{
constexpr float kSpacingX = 0.30f;  // metres between hands along X (matches wuji_hand.py & docs/wuji/preview.html)
constexpr float kSpacingY = 0.24f;  // metres between hands along Y
constexpr float kPolicyHz = 50.0f;  // 20 ms per policy step (2 decimation x 2 substeps)
constexpr float kPolicyDt = 1.0f / kPolicyHz;

inline float linearToSrgb(float c)
{
	const float x = std::max(0.f, c);
	return (x <= 0.0031308f) ? (12.92f * x) : (1.055f * std::pow(x, 1.0f / 2.4f) - 0.055f);
}

// Mirror of hand_task.cu's Model struct (5,752 bytes) for reading exact kinematics/hulls in fallback mode too.
constexpr int kWujiNL = 33;
constexpr int kWujiNJ = 20;
constexpr int kWujiNH = 27;
constexpr int kWujiNFG = 5;
constexpr int kWujiNCAGE = 21;
constexpr int kWujiNSC = 25;
constexpr int kWujiNSP = 320;
constexpr int kWujiHV = 32;
constexpr int kWujiHF = 64;
constexpr int kWujiHE = 96;
constexpr int kWujiHFI = 192;

struct WujiModelBin
{
	int N, substeps, decimation, P;
	float h, physics_dt, step_dt, pad0;
	int row_q, row_qd, row_cq, row_cqd, row_tgt, row_kp, row_kd, row_tau, row_par;
	int slot_c[kWujiNH], slot_i[kWujiNH];
	int parent[kWujiNL], joint[kWujiNL];
	float lpos[kWujiNL][3], lrot[kWujiNL][9], axis[kWujiNL][3], mass[kWujiNL], com[kWujiNL][3];
	int palm, mount;
	int cage[kWujiNCAGE], tip_site[kWujiNFG], tip_link[kWujiNFG];
	int n_palm, grp_palm[16], n_distal, grp_distal[16];
	int tip_cols[kWujiNFG][2];
	int finger_col[25];
	float q0[kWujiNJ], kp0[kWujiNJ], kd0[kWujiNJ], effort[kWujiNJ], soft_lo[kWujiNJ], soft_hi[kWujiNJ],
		reset_lo[kWujiNJ], reset_hi[kWujiNJ];
	float mount_pos[3], mount_q[4], tag_pos[3], tag_q[4];
	float cube_init_pos[3], cube_half, cube_mass, hand_friction, fric_lo, fric_hi, size_lo, size_hi;
	unsigned seed_lo, seed_hi;
	int cap_link[kWujiNSC];
	float cap_p0[kWujiNSC][3], cap_p1[kWujiNSC][3], cap_r[kWujiNSC];
	int n_pairs;
	unsigned char pair_a[kWujiNSP], pair_b[kWujiNSP];
	float cap_reach[kWujiNSC];
};

struct WujiHullBin
{
	int nv, nf, ne, link;
	float center[3], radius;
	float v[kWujiHV][3];
	float fn[kWujiHF][4];
	unsigned char fstart[kWujiHF], fcount[kWujiHF];
	unsigned char fidx[kWujiHFI];
	unsigned char e[kWujiHE][4];
};

struct WujiMeshEntry
{
	std::string name;
	int link = -1;
	bool isMetal = true;
	Vec3 color{0.8f, 0.81f, 0.83f};
	float fuzz = 0.3f;
	int vertexOffset = 0;
	int vertexCount = 0;
	int indexOffset = 0;
	int indexCount = 0;
};

struct WujiMeshPack
{
	int numVertices = 0;
	int numIndices = 0;
	size_t indexByteOffset = 0;
	float cubeHalf = 0.027f;
	float goalScale = 0.6f;
	Vec3 goalOffset{0.f, 0.f, 0.105f};
	Vec3 mountPos{0.f, 0.f, 0.50025f};
	std::vector<WujiMeshEntry> meshes;
	std::vector<float> rows;
	std::vector<uint32_t> indices;

	bool valid() const { return !meshes.empty() && !rows.empty() && !indices.empty(); }
};

// Minimal zero-dependency JSON helpers for wuji_data.json and meshes.json.
namespace wuji_json
{
bool readTextFile(const std::string& path, std::string& out)
{
	std::ifstream f(path);
	if (!f) return false;
	std::ostringstream ss;
	ss << f.rdbuf();
	out = ss.str();
	return !out.empty();
}

bool readBinaryFile(const std::string& path, std::vector<uint8_t>& out)
{
	std::ifstream f(path, std::ios::binary | std::ios::ate);
	if (!f) return false;
	const std::streamsize sz = f.tellg();
	if (sz <= 0) return false;
	f.seekg(0, std::ios::beg);
	out.resize(size_t(sz));
	return static_cast<bool>(f.read(reinterpret_cast<char*>(out.data()), sz));
}

bool findKeyValuePos(const std::string& s, const std::string& key, size_t start, size_t end, size_t& valPos)
{
	const std::string pat = "\"" + key + "\"";
	size_t p = start;
	while (p < end)
	{
		p = s.find(pat, p);
		if (p == std::string::npos || p >= end) return false;
		size_t c = p + pat.size();
		while (c < end && std::isspace(static_cast<unsigned char>(s[c]))) ++c;
		if (c < end && s[c] == ':')
		{
			++c;
			while (c < end && std::isspace(static_cast<unsigned char>(s[c]))) ++c;
			valPos = c;
			return valPos < end;
		}
		p += pat.size();
	}
	return false;
}

bool findI64(const std::string& s, const std::string& key, size_t start, size_t end, long long& out)
{
	size_t vp = 0;
	if (!findKeyValuePos(s, key, start, end, vp)) return false;
	char* ep = nullptr;
	out = std::strtoll(s.c_str() + vp, &ep, 10);
	return ep != s.c_str() + vp;
}

bool findFloat(const std::string& s, const std::string& key, size_t start, size_t end, float& out)
{
	size_t vp = 0;
	if (!findKeyValuePos(s, key, start, end, vp)) return false;
	char* ep = nullptr;
	out = std::strtof(s.c_str() + vp, &ep);
	return ep != s.c_str() + vp;
}

bool findString(const std::string& s, const std::string& key, size_t start, size_t end, std::string& out)
{
	size_t vp = 0;
	if (!findKeyValuePos(s, key, start, end, vp) || s[vp] != '"') return false;
	const size_t q1 = s.find('"', vp + 1);
	if (q1 == std::string::npos || q1 >= end) return false;
	out = s.substr(vp + 1, q1 - vp - 1);
	return true;
}

bool findVec3(const std::string& s, const std::string& key, size_t start, size_t end, Vec3& out)
{
	size_t vp = 0;
	if (!findKeyValuePos(s, key, start, end, vp) || s[vp] != '[') return false;
	const size_t rb = s.find(']', vp + 1);
	if (rb == std::string::npos || rb >= end) return false;
	float v[3] = {0.f, 0.f, 0.f};
	size_t cur = vp + 1;
	for (int k = 0; k < 3; ++k)
	{
		while (cur < rb && (std::isspace(static_cast<unsigned char>(s[cur])) || s[cur] == ',')) ++cur;
		char* ep = nullptr;
		v[k] = std::strtof(s.c_str() + cur, &ep);
		if (ep == s.c_str() + cur) return false;
		cur = size_t(ep - s.c_str());
	}
	out = Vec3(v[0], v[1], v[2]);
	return true;
}

bool findBalanced(const std::string& s, size_t openPos, char openCh, char closeCh, size_t& closePos)
{
	if (openPos >= s.size() || s[openPos] != openCh) return false;
	int depth = 0;
	bool inStr = false;
	for (size_t i = openPos; i < s.size(); ++i)
	{
		const char c = s[i];
		if (c == '"' && (i == 0 || s[i - 1] != '\\')) inStr = !inStr;
		if (inStr) continue;
		if (c == openCh) ++depth;
		else if (c == closeCh && --depth == 0)
		{
			closePos = i;
			return true;
		}
	}
	return false;
}

bool parseDataSections(const std::string& jsonText, bool trainConfig, long long outOffsets26[26])
{
	size_t secVal = 0;
	if (!findKeyValuePos(jsonText, "sections", 0, jsonText.size(), secVal)) return false;
	size_t secEnd = 0;
	if (!findBalanced(jsonText, secVal, '{', '}', secEnd)) return false;

	const char* keys[13] = {"model", "hulls", trainConfig ? "params_train" : "params_play",
							"obs_mean", "obs_std", "W0", "b0", "W1", "b1", "W2", "b2", "W3", "b3"};
	for (int k = 0; k < 13; ++k)
	{
		size_t kv = 0;
		if (!findKeyValuePos(jsonText, keys[k], secVal, secEnd, kv)) return false;
		size_t ke = 0;
		if (!findBalanced(jsonText, kv, '{', '}', ke)) return false;
		long long off = -1, bytes = -1;
		if (!findI64(jsonText, "offset", kv, ke, off) || !findI64(jsonText, "bytes", kv, ke, bytes)) return false;
		outOffsets26[2 * k + 0] = off;
		outOffsets26[2 * k + 1] = bytes;
	}
	return true;
}

bool loadMeshPack(const std::string& assetsDir, WujiMeshPack& pack)
{
	pack = WujiMeshPack{};
	std::string jt;
	if (!readTextFile(assetsDir + "/meshes.json", jt)) return false;
	std::vector<uint8_t> raw;
	if (!readBinaryFile(assetsDir + "/meshes.bin", raw)) return false;

	long long nv = 0, ni = 0, idxOff = 0;
	if (!findI64(jt, "numVertices", 0, jt.size(), nv) || !findI64(jt, "numIndices", 0, jt.size(), ni) ||
		!findI64(jt, "indexByteOffset", 0, jt.size(), idxOff))
		return false;
	pack.numVertices = int(nv);
	pack.numIndices = int(ni);
	pack.indexByteOffset = size_t(idxOff);
	findFloat(jt, "cubeHalf", 0, jt.size(), pack.cubeHalf);
	findFloat(jt, "goalScale", 0, jt.size(), pack.goalScale);
	findVec3(jt, "goalOffset", 0, jt.size(), pack.goalOffset);
	findVec3(jt, "mountPos", 0, jt.size(), pack.mountPos);

	const size_t vBytes = size_t(nv) * 9 * sizeof(float);
	const size_t iBytes = size_t(ni) * sizeof(uint32_t);
	if (raw.size() < vBytes || raw.size() < pack.indexByteOffset + iBytes) return false;
	pack.rows.resize(size_t(nv) * 9);
	std::memcpy(pack.rows.data(), raw.data(), vBytes);
	pack.indices.resize(size_t(ni));
	std::memcpy(pack.indices.data(), raw.data() + pack.indexByteOffset, iBytes);

	size_t mv = 0;
	if (!findKeyValuePos(jt, "meshes", 0, jt.size(), mv)) return false;
	size_t me = 0;
	if (!findBalanced(jt, mv, '[', ']', me)) return false;

	size_t cur = mv + 1;
	while (cur < me)
	{
		const size_t ob = jt.find('{', cur);
		if (ob == std::string::npos || ob >= me) break;
		size_t cb = 0;
		if (!findBalanced(jt, ob, '{', '}', cb) || cb > me) break;
		WujiMeshEntry e;
		std::string mat;
		long long link = -1, vo = 0, vc = 0, io = 0, ic = 0;
		findString(jt, "name", ob, cb, e.name);
		findString(jt, "material", ob, cb, mat);
		e.isMetal = (mat == "metal");
		findI64(jt, "link", ob, cb, link);
		findVec3(jt, "color", ob, cb, e.color);
		findFloat(jt, "fuzz", ob, cb, e.fuzz);
		findI64(jt, "vertexOffset", ob, cb, vo);
		findI64(jt, "vertexCount", ob, cb, vc);
		findI64(jt, "indexOffset", ob, cb, io);
		findI64(jt, "indexCount", ob, cb, ic);
		e.link = int(link);
		e.vertexOffset = int(vo);
		e.vertexCount = int(vc);
		e.indexOffset = int(io);
		e.indexCount = int(ic);
		if (!e.name.empty() && e.vertexCount > 0 && e.indexCount > 0) pack.meshes.push_back(std::move(e));
		cur = cb + 1;
	}
	return pack.valid();
}
}  // namespace wuji_json

// Procedural 6-face pip-die RGB texture (used only when die_red.png / die_blue.png are unavailable).
std::vector<unsigned char> generateDieFaceRGB(int size, Vec3 baseColor)
{
	std::vector<unsigned char> rgb(size_t(size) * size_t(size) * 3, 255);
	const int r0 = int(std::clamp(baseColor.x, 0.f, 1.f) * 255.f);
	const int g0 = int(std::clamp(baseColor.y, 0.f, 1.f) * 255.f);
	const int b0 = int(std::clamp(baseColor.z, 0.f, 1.f) * 255.f);
	const float pips[5][2] = {{0.28f, 0.28f}, {0.72f, 0.28f}, {0.50f, 0.50f}, {0.28f, 0.72f}, {0.72f, 0.72f}};
	for (int y = 0; y < size; ++y)
	{
		for (int x = 0; x < size; ++x)
		{
			const float u = (float(x) + 0.5f) / float(size);
			const float v = (float(y) + 0.5f) / float(size);
			const bool border = (u < 0.06f || u > 0.94f || v < 0.06f || v > 0.94f);
			bool pip = false;
			for (const auto& pt : pips)
			{
				const float dx = u - pt[0], dy = v - pt[1];
				if (dx * dx + dy * dy < 0.085f * 0.085f) pip = true;
			}
			const size_t idx = (size_t(y) * size_t(size) + size_t(x)) * 3;
			if (pip)
			{
				rgb[idx + 0] = 246;
				rgb[idx + 1] = 246;
				rgb[idx + 2] = 248;
			}
			else if (border)
			{
				rgb[idx + 0] = static_cast<unsigned char>(r0 * 3 / 4);
				rgb[idx + 1] = static_cast<unsigned char>(g0 * 3 / 4);
				rgb[idx + 2] = static_cast<unsigned char>(b0 * 3 / 4);
			}
			else
			{
				rgb[idx + 0] = static_cast<unsigned char>(r0);
				rgb[idx + 1] = static_cast<unsigned char>(g0);
				rgb[idx + 2] = static_cast<unsigned char>(b0);
			}
		}
	}
	return rgb;
}

int loadPngTexture(ExampleScene& scene, const std::string& path, Vec3 fallbackColor)
{
	int w = 0, h = 0, comp = 0;
	unsigned char* data = stbi_load(path.c_str(), &w, &h, &comp, 3);
	if (data)
	{
		const int tex = (w > 0 && h > 0) ? scene.registerTexture(data, w, h, true) : -1;
		stbi_image_free(data);
		if (tex >= 0) return tex;
	}
	const auto rgb = generateDieFaceRGB(128, fallbackColor);
	return scene.registerTexture(rgb.data(), 128, 128, true);
}

Quat mat3ToQuat(const float R[9])
{
	const float tr = R[0] + R[4] + R[8];
	Quat q;
	if (tr > 0.f)
	{
		const float s = 2.f * std::sqrt(tr + 1.f);
		q = Quat((R[7] - R[5]) / s, (R[2] - R[6]) / s, (R[3] - R[1]) / s, 0.25f * s);
	}
	else if (R[0] > R[4] && R[0] > R[8])
	{
		const float s = 2.f * std::sqrt(1.f + R[0] - R[4] - R[8]);
		q = Quat(0.25f * s, (R[1] + R[3]) / s, (R[2] + R[6]) / s, (R[7] - R[5]) / s);
	}
	else if (R[4] > R[8])
	{
		const float s = 2.f * std::sqrt(1.f + R[4] - R[0] - R[8]);
		q = Quat((R[1] + R[3]) / s, 0.25f * s, (R[5] + R[7]) / s, (R[2] - R[6]) / s);
	}
	else
	{
		const float s = 2.f * std::sqrt(1.f + R[8] - R[0] - R[4]);
		q = Quat((R[2] + R[6]) / s, (R[5] + R[7]) / s, 0.25f * s, (R[3] - R[1]) / s);
	}
	const float n = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
	return (n > 1e-12f) ? Quat(q.x / n, q.y / n, q.z / n, q.w / n) : Quat();
}

class WujiHandSample final : public RigidBodySample
{
public:
	~WujiHandSample() override { cleanupWuji(); }

	void defineParams(ParamList& p) override
	{
#if !defined(B4_CPU) && !defined(__EMSCRIPTEN__)
		p.addCombo("Parallel Envs", {"1", "16", "64", "256", "1,024", "4,096", "16,384"}, 5, true,
				   "Parallel Wuji Hand 2 environments simulated on GPU (wuji_hand.py default: 4,096)");
		p.addCombo("Rendered Hands", {"1 (Single Hand)", "16 (4x4 Grid)", "64 (8x8 Grid)", "256 (16x16 Grid)"}, 3,
				   true, "Max hands drawn in viewport while all parallel envs simulate on GPU (wuji_hand.py default: 256)");
		p.addBool("Close-Up Camera", true, false,
				  "Keep single-hand close-up camera on center hand (matches wuji_hand.py --closeup)");
		p.addFloat("Orbit Speed (deg/s)", 0.0f, -60.0f, 60.0f, false,
				   "Slowly orbit camera around focused hand (matches wuji_hand.py --orbit)");
		p.addCombo("Eval Config", {"Play (Clean)", "Train (Noisy / DR)"}, 0, true,
				   "Play evaluation config or noisy/domain-randomized training config (--train-config)");
		p.addBool("BF16 Tensor Cores", true, true, "Use BF16 Tensor Cores for actor inference (wuji_hand.py --bf16)");
		p.addInt("Seed", 2027, 0, 99999, true, "Philox RNG seed (wuji_hand.py default: 2027)");
#else
		p.addBool("Close-Up Camera", true, false, "Close-up camera on hand");
		p.addFloat("Orbit Speed (deg/s)", 0.0f, -60.0f, 60.0f, false, "Slowly orbit camera around hand");
		p.addCombo("Eval Config", {"Play (Clean)", "Train (Noisy / DR)"}, 0, true,
				   "Play evaluation config or noisy/domain-randomized training config");
		p.addInt("Seed", 2027, 0, 99999, true, "Philox RNG seed");
#endif
		p.addButton("Reset Episode", "Reset Wuji Hand 2 cube reorientation episode");
	}

	void setup(ExampleContext& ctx) override
	{
		cleanupWuji();
		m_accumDt = 0.f;
		m_policySteps = 0;
		m_wallStart = std::chrono::steady_clock::now();
		m_lastOrbitYaw = 0.f;
		m_closeupApplied = ctx.params->getBool("Close-Up Camera", true);

		// Locate docs/wuji/ and (on native CUDA) libwuji_eval.so.
		locateWujiResources(ctx);
		m_waitingForAssets = false;

		// Load meshes.json + meshes.bin if available (used in BOTH CUDA libwuji_eval and Bullet 4 ABA fallback!).
		m_hasMeshes = !m_wujiDocsDir.empty() && wuji_json::loadMeshPack(m_wujiDocsDir + "/assets", m_meshPack);

		if ((!m_hasMeshes || m_wujiDocsDir.empty()) && !ctx.offline)
		{
			destroyWorld();
			m_useCudaEval = false;
			m_waitingForAssets = true;
			ctx.scene->setBackgroundColor(0.08f, 0.09f, 0.11f);
			ctx.bodyCount = 0;
			m_assetFetcher.startDownload(
				{"wuji/wuji_data.json", "wuji/wuji_data.bin", "wuji/assets/meshes.json", "wuji/assets/meshes.bin",
				 "wuji/assets/die_red.png", "wuji/assets/die_blue.png"},
				false, ctx.dataDir, ctx.assetsDir, false);
			ctx.statusText = "Wuji Hand 2: downloading meshes (~8 MB)...";
			return;
		}

#if defined(B4_HAVE_WUJI_CUDA) && !defined(B4_CPU) && !defined(__EMSCRIPTEN__)
		if (!m_wujiDocsDir.empty() && m_hasMeshes && setupCudaEval(ctx))
		{
			m_useCudaEval = true;
			m_useCpuCore = false;
			applyWujiCamera(*ctx.scene, m_closeupApplied);
			return;
		}
#endif
		m_useCudaEval = false;
		m_useCpuCore = false;
#ifdef __EMSCRIPTEN__
		m_useWebGpu = false;
		if (!ctx.offline && !m_wujiDocsDir.empty() && m_hasMeshes && webGpuWujiEnabled() && setupWebGpuEval(ctx))
		{
			m_useWebGpu = true;
			applyWujiCamera(*ctx.scene, m_closeupApplied);
			return;
		}
#endif
		if (!ctx.offline && !m_wujiDocsDir.empty() && m_hasMeshes && setupCpuCoreEval(ctx))
		{
			m_useCpuCore = true;
			applyWujiCamera(*ctx.scene, m_closeupApplied);
			return;
		}
		setupBullet4Fallback(ctx);
		applyWujiCamera(*ctx.scene, m_closeupApplied);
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
		if (ctx.params->consumeButton("Reset Episode"))
		{
			ctx.requestRestart = true;
			return;
		}
#ifdef __EMSCRIPTEN__
		{
			const bool wantGpu = webGpuWujiEnabled();
			const int wantHands = webGpuWujiHands();
			if (wantGpu != m_useWebGpu || (m_useWebGpu && wantHands != m_webGpuHands))
			{
				if (wantGpu && wantHands > 1) ctx.params->setBool("Close-Up Camera", false);
				else if (!wantGpu) ctx.params->setBool("Close-Up Camera", true);
				ctx.requestRestart = true;
				return;
			}
		}
#endif
		const bool closeupNow = ctx.params->getBool("Close-Up Camera", true);
		if (closeupNow != m_closeupApplied)
		{
			m_closeupApplied = closeupNow;
			applyWujiCamera(*ctx.scene, m_closeupApplied);
		}
		const float orbitDegPerSec = ctx.params->getFloat("Orbit Speed (deg/s)", 0.0f);
		if (std::fabs(orbitDegPerSec) > 1e-4f)
			ctx.scene->orbitCameraYaw(orbitDegPerSec * std::min(dt, 0.05f));

#if defined(B4_HAVE_WUJI_CUDA) && !defined(B4_CPU) && !defined(__EMSCRIPTEN__)
		if (m_useCudaEval && m_evalHandle)
		{
			stepCudaEval(ctx, dt);
			return;
		}
#endif
#ifdef __EMSCRIPTEN__
		if (m_useWebGpu)
		{
			stepWebGpuEval(ctx, dt);
			return;
		}
#endif
		if (m_useCpuCore)
		{
			stepCpuCoreEval(ctx, dt);
			return;
		}
		stepBullet4Fallback(ctx, dt);
	}

	void drawOverlay(ExampleContext& ctx) override
	{
		if (!m_waitingForAssets) return;
		drawAssetDownloadCard(
			ctx, m_assetFetcher, "Wuji Hand 2",
			"Wuji Hand 2 3D meshes, articulated kinematics & pipped dice textures (~8 MB)", [&]() {
				m_assetFetcher.startDownload(
					{"wuji/wuji_data.json", "wuji/wuji_data.bin", "wuji/assets/meshes.json", "wuji/assets/meshes.bin",
					 "wuji/assets/die_red.png", "wuji/assets/die_blue.png"},
					false, ctx.dataDir, ctx.assetsDir, false);
			});
	}

	void drawGui(ExampleContext& ctx) override
	{
		if (m_waitingForAssets)
		{
			drawAssetDownloadSidebar(ctx, m_assetFetcher, [&]() {
				m_assetFetcher.startDownload(
					{"wuji/wuji_data.json", "wuji/wuji_data.bin", "wuji/assets/meshes.json", "wuji/assets/meshes.bin",
					 "wuji/assets/die_red.png", "wuji/assets/die_blue.png"},
					false, ctx.dataDir, ctx.assetsDir, false);
			});
			return;
		}
		ImGui::Spacing();
		ImGui::Separator();
		if (m_useCudaEval)
		{
			ImGui::TextColored(ImVec4(0.32f, 0.88f, 0.56f, 1.0f), "Backend: CUDA Policy Core (static mmp_ppo)");
			ImGui::Text("Envs: %d | Rendered: %d (%dx%d grid)", m_numEnvs, m_renderN, m_gridCols, m_gridRows);
			ImGui::Text("Goals/min: %.1f | Drop: %.2f%% | Ori err: %.3f rad", m_stats[0], m_stats[1] * 100.0,
						m_stats[2]);
			ImGui::Text("Total goals/env: %.2f | %.2fM env-steps/s", m_stats[3], m_envStepsPerSec * 1e-6);
			ImGui::TextDisabled("Zero-copy CUDA-GL VBO: %s", m_lastZeroCopy ? "ON" : "CPU fallback");
		}
		else if (m_useWebGpu)
		{
			ImGui::TextColored(ImVec4(0.32f, 0.88f, 0.56f, 1.0f), "Backend: WebGPU Compute (%d parallel hands)",
							   m_renderN);
			ImGui::Text("Goals: %.0f total (%.1f/min/hand) | Drops: %.0f", m_stats[0], m_stats[1], m_stats[2]);
			ImGui::Text("Episodes: %.0f | Avg ori err: %.3f rad", m_stats[3], m_stats[4]);
			ImGui::TextDisabled("Right-drag any red die to perturb it in the hand.");
		}
		else if (m_useCpuCore)
		{
			ImGui::TextColored(ImVec4(0.32f, 0.88f, 0.56f, 1.0f), "Backend: Cross-Platform Policy Core (wuji_data.bin)");
			const double mins = std::max(1e-6, wuji_steps_total() * double(wuji_step_dt()) / 60.0);
			const double gpm = double(wuji_goals_total()) / mins;
			ImGui::Text("Goals: %d (total %d, %.1f/min)", wuji_goals(), wuji_goals_total(), gpm);
			ImGui::Text("Ori err: %.3f rad | Episodes: %d | Drops: %d", wuji_ori_error(), wuji_episodes(), wuji_drops());
			ImGui::Text("Episode time: %.1f / %.0f s", wuji_episode_time(),
						float(wuji_episode_length()) * wuji_step_dt());
			ImGui::TextDisabled("Right-drag the red die to perturb it in the hand.");
		}
		else
		{
			ImGui::TextColored(ImVec4(0.95f, 0.78f, 0.32f, 1.0f), "Backend: Bullet 4 Native ABA (%s)",
							   m_hasMeshes ? "Exact Wuji Meshes" : "Procedural Hand");
			ImGui::TextDisabled("Right-drag the red die to perturb it in the hand.");
		}
	}

	void teardown(ExampleContext& ctx) override
	{
		m_assetFetcher.cancel();
		cleanupWuji();
		RigidBodySample::teardown(ctx);
	}

	bool onPick(ExampleContext& ctx, Vec3 ro, Vec3 rd, float& hitDist) override
	{
#if defined(B4_HAVE_WUJI_CUDA) && !defined(B4_CPU) && !defined(__EMSCRIPTEN__)
		if (m_useCudaEval && m_evalHandle)
		{
			std::vector<float> pos3(size_t(m_renderN) * 3);
			std::vector<float> orn4(size_t(m_renderN) * 4);
			if (!wuji_eval_read_cubes(m_evalHandle, m_renderN, m_gridCols, m_gridRows, kSpacingX, kSpacingY,
									  pos3.data(), orn4.data()))
				return false;

			// Exact ray-OBB intersection against all rendered red dice (with 2 mm click margin).
			const float ch = m_meshPack.cubeHalf + 0.002f;
			int bestEnv = -1;
			float bestT = 1e30f;
			Vec3 bestLocalA(0.f, 0.f, 0.f);
			Vec3 bestHitPt(0.f, 0.f, 0.f);

			for (int i = 0; i < m_renderN; ++i)
			{
				const Vec3 cPos(pos3[3 * i + 0], pos3[3 * i + 1], pos3[3 * i + 2]);
				const Quat cQ(orn4[4 * i + 0], orn4[4 * i + 1], orn4[4 * i + 2], orn4[4 * i + 3]);
				const Quat cQInv(-cQ.x, -cQ.y, -cQ.z, cQ.w);
				const Vec3 lo = quatRotate(cQInv, Vec3(ro.x - cPos.x, ro.y - cPos.y, ro.z - cPos.z));
				const Vec3 ld = quatRotate(cQInv, rd);

				float tmin = 0.f, tmax = bestT;
				const float o[3] = {lo.x, lo.y, lo.z};
				const float d[3] = {ld.x, ld.y, ld.z};
				bool hit = true;
				for (int a = 0; a < 3; ++a)
				{
					if (std::fabs(d[a]) < 1e-8f)
					{
						if (o[a] < -ch || o[a] > ch)
						{
							hit = false;
							break;
						}
					}
					else
					{
						float t0 = (-ch - o[a]) / d[a];
						float t1 = (ch - o[a]) / d[a];
						if (t0 > t1) std::swap(t0, t1);
						tmin = std::max(tmin, t0);
						tmax = std::min(tmax, t1);
						if (tmin > tmax)
						{
							hit = false;
							break;
						}
					}
				}
				if (hit && tmin > 0.f && tmin < bestT)
				{
					bestT = tmin;
					bestEnv = i;
					bestLocalA = Vec3(std::clamp(lo.x + ld.x * tmin, -m_meshPack.cubeHalf, m_meshPack.cubeHalf),
									  std::clamp(lo.y + ld.y * tmin, -m_meshPack.cubeHalf, m_meshPack.cubeHalf),
									  std::clamp(lo.z + ld.z * tmin, -m_meshPack.cubeHalf, m_meshPack.cubeHalf));
					bestHitPt = Vec3(ro.x + rd.x * tmin, ro.y + rd.y * tmin, ro.z + rd.z * tmin);
				}
			}
			if (bestEnv < 0) return false;

			m_cudaPickEnv = bestEnv;
			m_cudaPickLocalA = bestLocalA;
			m_cudaPickTarget = bestHitPt;
			m_cudaPickAnchor = bestHitPt;
			const int gx = bestEnv % m_gridCols;
			const int gy = bestEnv / m_gridCols;
			m_cudaPickGridOff = Vec3((float(gx) - 0.5f * float(m_gridCols - 1)) * kSpacingX,
									 (float(gy) - 0.5f * float(m_gridRows - 1)) * kSpacingY, 0.f);
			const float tgtUnshifted[3] = {bestHitPt.x - m_cudaPickGridOff.x, bestHitPt.y - m_cudaPickGridOff.y,
										   bestHitPt.z};
			const float locA[3] = {bestLocalA.x, bestLocalA.y, bestLocalA.z};
			wuji_eval_set_pick(m_evalHandle, m_cudaPickEnv, tgtUnshifted, locA, 14.0f, 1.0f, 5.0f);
			hitDist = bestT;
			return true;
		}
#endif
#ifdef __EMSCRIPTEN__
		if (m_useWebGpu && !m_webGpuPoses.empty())
		{
			const float ch = m_meshPack.cubeHalf + 0.004f;
			int bestEnv = -1;
			float bestT = 1e30f;
			Vec3 bestLocalA{}, bestHitPt{}, bestOff{};
			for (int i = 0; i < m_renderN; ++i)
			{
				const size_t base = size_t(i) * 245u + 33u * 7u;
				if (base + 7u > m_webGpuPoses.size()) break;
				const int gx = i % m_gridCols;
				const int gy = i / m_gridCols;
				const Vec3 off((float(gx) - 0.5f * float(m_gridCols - 1)) * kSpacingX,
							   (float(gy) - 0.5f * float(m_gridRows - 1)) * kSpacingY, 0.f);
				const Vec3 cPos(m_webGpuPoses[base + 0] + off.x, m_webGpuPoses[base + 1] + off.y,
								m_webGpuPoses[base + 2]);
				const Quat cQ(m_webGpuPoses[base + 3], m_webGpuPoses[base + 4], m_webGpuPoses[base + 5],
							  m_webGpuPoses[base + 6]);
				const float rad = ch * 1.6f;
				const float ocx = ro.x - cPos.x, ocy = ro.y - cPos.y, ocz = ro.z - cPos.z;
				const float b = ocx * rd.x + ocy * rd.y + ocz * rd.z;
				const float cv = ocx * ocx + ocy * ocy + ocz * ocz - rad * rad;
				const float disc = b * b - cv;
				if (disc < 0.f) continue;
				const float t = -b - std::sqrt(disc);
				if (t > 0.f && t < bestT)
				{
					bestT = t;
					bestEnv = i;
					bestOff = off;
					bestHitPt = Vec3(ro.x + rd.x * t, ro.y + rd.y * t, ro.z + rd.z * t);
					const Quat cQInv(-cQ.x, -cQ.y, -cQ.z, cQ.w);
					bestLocalA = quatRotate(cQInv, Vec3(bestHitPt.x - cPos.x, bestHitPt.y - cPos.y,
														bestHitPt.z - cPos.z));
				}
			}
			if (bestEnv < 0) return false;
			m_webGpuPickEnv = bestEnv;
			m_webGpuPickLocalA = bestLocalA;
			m_webGpuPickTarget = bestHitPt;
			m_webGpuPickGridOff = bestOff;
			EM_ASM({ if (window.B4WujiGPU) window.B4WujiGPU.setPull($0, $1, $2, $3, $4, $5, $6); }, bestEnv,
				   bestLocalA.x, bestLocalA.y, bestLocalA.z, bestHitPt.x - bestOff.x, bestHitPt.y - bestOff.y,
				   bestHitPt.z);
			hitDist = bestT;
			return true;
		}
#endif
		if (m_useCpuCore)
		{
			const float* poses = wuji_poses();
			const float* cp = poses + 7 * kWujiNL;
			const Vec3 c(cp[0], cp[1], cp[2]);
			const Quat cq(cp[3], cp[4], cp[5], cp[6]);
			const float rad = std::max(0.032f, wuji_cube_half() * 1.6f);
			const float ocx = ro.x - c.x, ocy = ro.y - c.y, ocz = ro.z - c.z;
			const float b = ocx * rd.x + ocy * rd.y + ocz * rd.z;
			const float cv = ocx * ocx + ocy * ocy + ocz * ocz - rad * rad;
			const float disc = b * b - cv;
			if (disc < 0.f) return false;
			const float t = -b - std::sqrt(disc);
			if (t <= 0.f) return false;
			const Vec3 hit(ro.x + rd.x * t, ro.y + rd.y * t, ro.z + rd.z * t);
			const Quat cqInv(-cq.x, -cq.y, -cq.z, cq.w);
			m_cpuPickActive = true;
			m_cpuPickLocalA = quatRotate(cqInv, Vec3(hit.x - c.x, hit.y - c.y, hit.z - c.z));
			m_cpuPickTarget = hit;
			m_cpuPickAnchor = hit;
			const float tgt[3] = {hit.x, hit.y, hit.z};
			const float locA[3] = {m_cpuPickLocalA.x, m_cpuPickLocalA.y, m_cpuPickLocalA.z};
			wuji_set_pick(tgt, locA, 14.0f, 1.0f, 5.0f);
			hitDist = t;
			return true;
		}
		return RigidBodySample::onPick(ctx, ro, rd, hitDist);
	}

	void onDrag(ExampleContext& ctx, Vec3 ro, Vec3 rd, float hitDist) override
	{
#if defined(B4_HAVE_WUJI_CUDA) && !defined(B4_CPU) && !defined(__EMSCRIPTEN__)
		if (m_useCudaEval && m_evalHandle && m_cudaPickEnv >= 0)
		{
			m_cudaPickTarget = Vec3(ro.x + rd.x * hitDist, ro.y + rd.y * hitDist, ro.z + rd.z * hitDist);
			const float tgtUnshifted[3] = {m_cudaPickTarget.x - m_cudaPickGridOff.x,
										   m_cudaPickTarget.y - m_cudaPickGridOff.y, m_cudaPickTarget.z};
			const float locA[3] = {m_cudaPickLocalA.x, m_cudaPickLocalA.y, m_cudaPickLocalA.z};
			wuji_eval_set_pick(m_evalHandle, m_cudaPickEnv, tgtUnshifted, locA, 14.0f, 1.0f, 5.0f);
			return;
		}
#endif
#ifdef __EMSCRIPTEN__
		if (m_useWebGpu && m_webGpuPickEnv >= 0)
		{
			m_webGpuPickTarget = Vec3(ro.x + rd.x * hitDist, ro.y + rd.y * hitDist, ro.z + rd.z * hitDist);
			EM_ASM({ if (window.B4WujiGPU) window.B4WujiGPU.setPull($0, $1, $2, $3, $4, $5, $6); }, m_webGpuPickEnv,
				   m_webGpuPickLocalA.x, m_webGpuPickLocalA.y, m_webGpuPickLocalA.z,
				   m_webGpuPickTarget.x - m_webGpuPickGridOff.x, m_webGpuPickTarget.y - m_webGpuPickGridOff.y,
				   m_webGpuPickTarget.z);
			return;
		}
#endif
		if (m_useCpuCore && m_cpuPickActive)
		{
			m_cpuPickTarget = Vec3(ro.x + rd.x * hitDist, ro.y + rd.y * hitDist, ro.z + rd.z * hitDist);
			const float tgt[3] = {m_cpuPickTarget.x, m_cpuPickTarget.y, m_cpuPickTarget.z};
			const float locA[3] = {m_cpuPickLocalA.x, m_cpuPickLocalA.y, m_cpuPickLocalA.z};
			wuji_set_pick(tgt, locA, 14.0f, 1.0f, 5.0f);
			return;
		}
		RigidBodySample::onDrag(ctx, ro, rd, hitDist);
	}

	void onRelease(ExampleContext& ctx) override
	{
#if defined(B4_HAVE_WUJI_CUDA) && !defined(B4_CPU) && !defined(__EMSCRIPTEN__)
		if (m_useCudaEval && m_evalHandle && m_cudaPickEnv >= 0)
		{
			wuji_eval_clear_pick(m_evalHandle);
			m_cudaPickEnv = -1;
			return;
		}
#endif
#ifdef __EMSCRIPTEN__
		if (m_useWebGpu && m_webGpuPickEnv >= 0)
		{
			EM_ASM({ if (window.B4WujiGPU) window.B4WujiGPU.clearPull(); });
			m_webGpuPickEnv = -1;
			return;
		}
#endif
		if (m_useCpuCore && m_cpuPickActive)
		{
			wuji_clear_pick();
			m_cpuPickActive = false;
			return;
		}
		RigidBodySample::onRelease(ctx);
	}

	const char* helpText() const override
	{
		if (m_useCudaEval || m_useCpuCore)
			return "Right-drag the red die to pull, twist, or fling it while the pre-trained RL policy catches and reorients it!";
		return "Wuji Hand 2 (offline fallback): right-drag the red die to test 20-DOF articulated finger contact.";
	}

private:
	void locateWujiResources(const ExampleContext& ctx)
	{
		m_wujiDocsDir.clear();
		namespace fs = std::filesystem;
		std::vector<fs::path> docCandidates;
		if (const char* env = std::getenv("B4_WUJI_DATA_DIR"); env && env[0]) docCandidates.push_back(fs::path(env));
		if (const char* env = std::getenv("MMP_DIR"); env && env[0])
			docCandidates.push_back(fs::path(env) / "docs" / "wuji");
		docCandidates.push_back(fs::path(AssetFetcher::cacheRoot(ctx.assetsDir)) / "wuji");
		if (!ctx.assetsDir.empty()) docCandidates.push_back(fs::path(ctx.assetsDir) / "wuji");
#if !defined(__EMSCRIPTEN__)
		if (!ctx.dataDir.empty())
		{
			fs::path p(ctx.dataDir);
			docCandidates.push_back(p / "assets" / "wuji");
			docCandidates.push_back(p / ".." / ".." / "final" / "metamorphysics_web" / "docs" / "data" / "wuji");
			docCandidates.push_back(p / ".." / ".." / "metamorphysics_web" / "docs" / "data" / "wuji");
			docCandidates.push_back(p / ".." / ".." / "metamorphysics" / "docs" / "wuji");
			docCandidates.push_back(p / ".." / "docs" / "wuji");
		}
		if (const char* home = std::getenv("HOME"); home && home[0])
		{
			docCandidates.push_back(fs::path(home) / "dev" / "metamorphysics" / "docs" / "wuji");
			docCandidates.push_back(fs::path(home) / ".cache" / "bullet4_assets" / "wuji");
		}
#endif
		for (const auto& c : docCandidates)
		{
			std::error_code ec;
			if (fs::is_regular_file(c / "wuji_data.json", ec) && fs::is_regular_file(c / "wuji_data.bin", ec))
			{
				m_wujiDocsDir = fs::canonical(c, ec).string();
				if (m_wujiDocsDir.empty()) m_wujiDocsDir = c.string();
				break;
			}
		}
	}

	void applyWujiCamera(ExampleScene& scene, bool closeup)
	{
		const Vec3 mount = m_hasMeshes ? m_meshPack.mountPos : Vec3(0.f, 0.f, 0.50025f);
		const bool single = (m_renderN <= 1);
		const bool cu = single || closeup;
		const int focusGx = m_gridCols / 2;
		const int focusGy = m_gridRows / 2;
		const float focusX = cu ? (float(focusGx) - 0.5f * float(m_gridCols - 1)) * kSpacingX : 0.f;
		const float focusY = cu ? (float(focusGy) - 0.5f * float(m_gridRows - 1)) * kSpacingY : 0.f;

		if (cu)
		{
			const Vec3 tgt(mount.x - 0.07f + focusX, mount.y + focusY, mount.z + 0.06f);
			scene.setCamera(tgt, 0.21f, 215.f, -22.f, 2, 0.01f, 200.f);
			scene.setShadowMapWorldSize(0.65f);
		}
		else
		{
			const int g = std::max(m_gridCols, m_gridRows);
			const float dist = 0.21f * (1.f + 1.1f * float(g - 1));
			const Vec3 tgt(mount.x - 0.03f, mount.y, mount.z + 0.01f);
			scene.setCamera(tgt, dist, 215.f, -38.f, 2, 0.01f, 200.f);
			const float span = std::hypot(float(m_gridCols) * kSpacingX, float(m_gridRows) * kSpacingY);
			scene.setShadowMapWorldSize(std::max(0.65f, span * 0.6f));
		}
		scene.setBackgroundColor(0.94f, 0.94f, 0.945f);
		scene.setLightPosition(Vec3(0.3f, -0.4f, 1.0f));
	}

	int registerMeshFromPack(ExampleScene& scene, const WujiMeshEntry& m, int texId = -1)
	{
		const float* v = m_meshPack.rows.data() + size_t(m.vertexOffset) * 9;
		std::vector<int> idx(size_t(m.indexCount));
		for (int k = 0; k < m.indexCount; ++k) idx[size_t(k)] = int(m_meshPack.indices[size_t(m.indexOffset + k)]);
		const int shape = (texId >= 0) ? scene.registerTexturedMesh(v, m.vertexCount, idx.data(), m.indexCount, texId, false)
									   : scene.registerMesh(v, m.vertexCount, idx.data(), m.indexCount);
		if (shape >= 0)
			scene.setShapeMaterial(shape, m.isMetal ? MaterialType::Metal : MaterialType::Lambertian, m.fuzz);
		return shape;
	}

#if defined(B4_HAVE_WUJI_CUDA) && !defined(B4_CPU) && !defined(__EMSCRIPTEN__)
	bool setupCudaEval(ExampleContext& ctx)
	{
		static const int kEnvPresets[7] = {1, 16, 64, 256, 1024, 4096, 16384};
		static const int kRenderPresets[4] = {1, 16, 64, 256};
		const int envIdx = std::clamp(ctx.params->getInt("Parallel Envs", 5), 0, 6);
		const int renIdx = std::clamp(ctx.params->getInt("Rendered Hands", 3), 0, 3);
		const bool trainCfg = (ctx.params->getInt("Eval Config", 0) == 1);
		const bool bf16 = ctx.params->getBool("BF16 Tensor Cores", true);
		const unsigned seed = static_cast<unsigned>(std::max(0, ctx.params->getInt("Seed", 2027)));

		// In offline/headless CTest keep startup fast (256 envs); interactively honor the full preset (default 4,096).
		m_numEnvs = ctx.offline ? std::min(kEnvPresets[envIdx], 256) : kEnvPresets[envIdx];
		m_renderN = std::min(m_numEnvs, kRenderPresets[renIdx]);
		m_gridCols = int(std::ceil(std::sqrt(double(m_renderN))));
		m_gridRows = (m_renderN + m_gridCols - 1) / m_gridCols;

		std::string dataJson;
		if (!wuji_json::readTextFile(m_wujiDocsDir + "/wuji_data.json", dataJson)) return false;
		long long offsets[26] = {};
		if (!wuji_json::parseDataSections(dataJson, trainCfg, offsets)) return false;

		int cudaDev = 0;
		cudaGetDevice(&cudaDev);
		const std::string dataBin = m_wujiDocsDir + "/wuji_data.bin";
		m_evalHandle = wuji_eval_create(cudaDev, m_numEnvs, seed, bf16 ? 1 : 0, dataBin.c_str(), offsets);
		if (!m_evalHandle) return false;

		// Partition link meshes vs die mesh (exact wuji_hand.py layout).
		std::vector<const WujiMeshEntry*> linkMeshes;
		const WujiMeshEntry* dieMesh = nullptr;
		for (const auto& m : m_meshPack.meshes)
		{
			if (m.name == "die") dieMesh = &m;
			else linkMeshes.push_back(&m);
		}
		if (linkMeshes.empty() || !dieMesh)
		{
			wuji_eval_destroy(m_evalHandle);
			m_evalHandle = nullptr;
			return false;
		}
		m_linkIds.clear();
		m_linkIds.reserve(linkMeshes.size());
		for (const auto* m : linkMeshes) m_linkIds.push_back(m->link);

		const int numLinks = int(linkMeshes.size());
		const int totalInst = 1 + (numLinks + 2) * m_renderN;
		ctx.scene->reserveInstances(totalInst + 32);

		// Slot 0: bright studio floor (matches wuji_hand.py & docs/wuji/wuji_scene.js).
		const float floorHalfX = std::max(2.0f, float(m_gridCols) * kSpacingX * 0.5f + 1.5f);
		const float floorHalfY = std::max(2.0f, float(m_gridRows) * kSpacingY * 0.5f + 1.5f);
		const int floorShape = ctx.scene->registerBox(1.f, 1.f, 1.f);
		ctx.scene->setShapeMaterial(floorShape, MaterialType::Lambertian, 0.35f);
		ctx.scene->addInstance(floorShape, Vec3(-0.05f, 0.f, 0.405f), Quat(), Vec3(0.95f, 0.95f, 0.95f),
							   Vec3(floorHalfX, floorHalfY, 0.01f), 1.f);

		// Slots 1 .. 1 + numLinks * renderN - 1: hand links (shape-major, exact wuji_hand.py order).
		if (m_useCpuCore) wuji_clear_pick();
		m_useCpuCore = false;
		m_cpuPickActive = false;
		m_instanceHandles.clear();
		m_instanceHandles.reserve(size_t(numLinks + 2) * size_t(m_renderN));
		for (const auto* m : linkMeshes)
		{
			const int shape = registerMeshFromPack(*ctx.scene, *m, -1);
			const Vec3 srgb(linearToSrgb(m->color.x), linearToSrgb(m->color.y), linearToSrgb(m->color.z));
			for (int i = 0; i < m_renderN; ++i)
				m_instanceHandles.push_back(ctx.scene->addInstance(shape, Vec3(), Quat(), srgb));
		}

		// Red cube & blue goal die (exact wuji_hand.py textures & scales).
		const std::string assetsDir = m_wujiDocsDir + "/assets";
		const int redTex = loadPngTexture(*ctx.scene, assetsDir + "/die_red.png", Vec3(0.84f, 0.12f, 0.12f));
		const int blueTex = loadPngTexture(*ctx.scene, assetsDir + "/die_blue.png", Vec3(0.14f, 0.36f, 0.86f));
		const float ch = m_meshPack.cubeHalf;
		const float gh = m_meshPack.goalScale * ch;
		const int cubeShape = registerMeshFromPack(*ctx.scene, *dieMesh, redTex);
		const int goalShape = registerMeshFromPack(*ctx.scene, *dieMesh, blueTex);
		for (int i = 0; i < m_renderN; ++i)
			m_instanceHandles.push_back(ctx.scene->addInstance(cubeShape, Vec3(), Quat(), Vec3(1.f, 1.f, 1.f),
															   Vec3(ch, ch, ch), 1.f));
		for (int i = 0; i < m_renderN; ++i)
			m_instanceHandles.push_back(ctx.scene->addInstance(goalShape, Vec3(), Quat(), Vec3(1.f, 1.f, 1.f),
															   Vec3(gh, gh, gh), 1.f));

		ctx.scene->commitTransforms();

		// Verify contiguous shape-major VBO layout for direct zero-copy wuji_eval_write_vbo().
		m_firstSlot = m_instanceHandles.empty() ? -1 : ctx.scene->getInternalInstanceSlot(m_instanceHandles[0]);
		m_vboContiguous = (m_firstSlot >= 0);
		if (m_vboContiguous)
		{
			for (size_t k = 0; k < m_instanceHandles.size(); ++k)
			{
				if (ctx.scene->getInternalInstanceSlot(m_instanceHandles[k]) != m_firstSlot + int(k))
				{
					m_vboContiguous = false;
					break;
				}
			}
		}

		// Push initial frame poses so frame 0 renders cleanly even if paused.
		syncCudaEvalTransforms(*ctx.scene);
		if (m_cudaPickEnv >= 0 && ctx.solver->showDebugLines)
		{
			const float locA[3] = {m_cudaPickLocalA.x, m_cudaPickLocalA.y, m_cudaPickLocalA.z};
			float wa[3] = {};
			if (wuji_eval_get_pick_anchor(m_evalHandle, m_cudaPickEnv, m_gridCols, m_gridRows, kSpacingX,
										  kSpacingY, locA, wa))
				m_cudaPickAnchor = Vec3(wa[0], wa[1], wa[2]);
			ctx.scene->drawLine(m_cudaPickAnchor, m_cudaPickTarget, Vec3(0.2f, 0.95f, 0.45f), 3.f);
		}
		wuji_eval_stats(m_evalHandle, m_stats);
		ctx.bodyCount = (numLinks + 2) * m_numEnvs;
		ctx.contactCount = 0;
		return true;
	}

	void syncCudaEvalTransforms(ExampleScene& scene)
	{
		const int numLinks = int(m_linkIds.size());
		m_lastZeroCopy = false;
		if (m_vboContiguous && m_firstSlot >= 0)
		{
			m_lastZeroCopy = scene.writeInstanceVboFromGpu([&](uint64_t posPtr, uint64_t ornPtr, int totalInst) {
				if (m_firstSlot + (numLinks + 2) * m_renderN > totalInst) return false;
				return wuji_eval_write_vbo(m_evalHandle, m_renderN, m_gridCols, m_gridRows, kSpacingX, kSpacingY,
										   m_linkIds.data(), numLinks, m_firstSlot, posPtr, ornPtr) != 0;
			});
		}
		if (!m_lastZeroCopy)
		{
			const int total = (numLinks + 2) * m_renderN;
			m_cpuPos3.resize(size_t(total) * 3);
			m_cpuOrn4.resize(size_t(total) * 4);
			if (wuji_eval_read_transforms(m_evalHandle, m_renderN, m_gridCols, m_gridRows, kSpacingX, kSpacingY,
										  m_linkIds.data(), numLinks, m_cpuPos3.data(), m_cpuOrn4.data()))
			{
				for (int k = 0; k < total && k < int(m_instanceHandles.size()); ++k)
				{
					scene.setTransform(m_instanceHandles[size_t(k)],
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
		// Exact 50 Hz policy cadence (in headless mode run 1 policy step per tick; interactively accumulate dt).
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
			wuji_eval_step(m_evalHandle, stepsToRun);
			m_policySteps += stepsToRun;
		}
		syncCudaEvalTransforms(*ctx.scene);
		if (m_cudaPickEnv >= 0 && ctx.solver->showDebugLines)
		{
			const float locA[3] = {m_cudaPickLocalA.x, m_cudaPickLocalA.y, m_cudaPickLocalA.z};
			float wa[3] = {};
			if (wuji_eval_get_pick_anchor(m_evalHandle, m_cudaPickEnv, m_gridCols, m_gridRows, kSpacingX,
										  kSpacingY, locA, wa))
				m_cudaPickAnchor = Vec3(wa[0], wa[1], wa[2]);
			ctx.scene->drawLine(m_cudaPickAnchor, m_cudaPickTarget, Vec3(0.2f, 0.95f, 0.45f), 3.f);
		}

		if (m_policySteps > 0 && ((m_policySteps % 25) == 0 || m_policySteps <= 2 || ctx.offline))
		{
			wuji_eval_stats(m_evalHandle, m_stats);
			const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - m_wallStart).count();
			m_envStepsPerSec = (wall > 1e-6) ? (double(m_numEnvs) * double(m_policySteps) / wall) : 0.0;
		}
		ctx.bodyCount = (int(m_linkIds.size()) + 2) * m_numEnvs;
		ctx.contactCount = 0;

		char buf[220];
		std::snprintf(buf, sizeof(buf),
					  "%d envs (%d shown) | goals/min %.1f | drop %.1f%% | ori %.2f rad | %.2fM env-steps/s",
					  m_numEnvs, m_renderN, m_stats[0], m_stats[1] * 100.0, m_stats[2], m_envStepsPerSec * 1e-6);
		ctx.statusText = buf;
	}
#endif

#ifdef __EMSCRIPTEN__
	static bool webGpuWujiEnabled()
	{
		return EM_ASM_INT({
			return (window.B4WujiGPU && window.B4WujiGPU.isSupported() && window.B4WujiGPU.isEnabled()) ? 1 : 0;
		}) != 0;
	}

	static int webGpuWujiHands()
	{
		return std::clamp(EM_ASM_INT({ return window.B4WujiGPU ? window.B4WujiGPU.numHands() : 16; }), 1, 64);
	}

	bool setupWebGpuEval(ExampleContext& ctx)
	{
		m_webGpuHands = webGpuWujiHands();
		m_numEnvs = m_webGpuHands;
		m_renderN = m_webGpuHands;
		m_gridCols = int(std::ceil(std::sqrt(double(m_renderN))));
		m_gridRows = (m_renderN + m_gridCols - 1) / m_gridCols;
		m_closeupApplied = (m_renderN <= 1);
		ctx.params->setBool("Close-Up Camera", m_closeupApplied);

		std::vector<const WujiMeshEntry*> linkMeshes;
		const WujiMeshEntry* dieMesh = nullptr;
		for (const auto& m : m_meshPack.meshes)
		{
			if (m.name == "die") dieMesh = &m;
			else linkMeshes.push_back(&m);
		}
		if (linkMeshes.empty() || !dieMesh) return false;

		m_linkIds.clear();
		m_linkIds.reserve(linkMeshes.size());
		for (const auto* m : linkMeshes) m_linkIds.push_back(m->link);

		const int numLinks = int(linkMeshes.size());
		const int totalInst = 1 + (numLinks + 2) * m_renderN;
		ctx.scene->reserveInstances(totalInst + 32);

		// Studio floor enlarged to fit the WebGPU hand grid.
		const float floorHalfX = std::max(2.0f, float(m_gridCols) * kSpacingX * 0.5f + 0.8f);
		const float floorHalfY = std::max(2.0f, float(m_gridRows) * kSpacingY * 0.5f + 0.8f);
		const int floorShape = ctx.scene->registerBox(1.f, 1.f, 1.f);
		ctx.scene->setShapeMaterial(floorShape, MaterialType::Lambertian, 0.35f);
		ctx.scene->addInstance(floorShape, Vec3(-0.05f, 0.f, 0.405f), Quat(), Vec3(0.95f, 0.95f, 0.95f),
							   Vec3(floorHalfX, floorHalfY, 0.01f), 1.f);

		// Shape-major instance layout matching setupCudaEval: [link0*N, link1*N, ..., cube*N, goal*N].
		m_instanceHandles.clear();
		m_instanceHandles.reserve(size_t(numLinks + 2) * size_t(m_renderN));
		for (const auto* m : linkMeshes)
		{
			const int shape = registerMeshFromPack(*ctx.scene, *m, -1);
			const Vec3 srgb(linearToSrgb(m->color.x), linearToSrgb(m->color.y), linearToSrgb(m->color.z));
			for (int i = 0; i < m_renderN; ++i)
				m_instanceHandles.push_back(ctx.scene->addInstance(shape, Vec3(0.f, 0.f, -50.f), Quat(), srgb));
		}

		const std::string assetsDir = m_wujiDocsDir + "/assets";
		const int redTex = loadPngTexture(*ctx.scene, assetsDir + "/die_red.png", Vec3(0.84f, 0.12f, 0.12f));
		const int blueTex = loadPngTexture(*ctx.scene, assetsDir + "/die_blue.png", Vec3(0.14f, 0.36f, 0.86f));
		const float ch = m_meshPack.cubeHalf;
		const float gh = m_meshPack.goalScale * ch;
		const int cubeShape = registerMeshFromPack(*ctx.scene, *dieMesh, redTex);
		const int goalShape = registerMeshFromPack(*ctx.scene, *dieMesh, blueTex);
		for (int i = 0; i < m_renderN; ++i)
			m_instanceHandles.push_back(ctx.scene->addInstance(cubeShape, Vec3(0.f, 0.f, -50.f), Quat(),
															   Vec3(1.f, 1.f, 1.f), Vec3(ch, ch, ch), 1.f));
		for (int i = 0; i < m_renderN; ++i)
			m_instanceHandles.push_back(ctx.scene->addInstance(goalShape, Vec3(0.f, 0.f, -50.f), Quat(),
															   Vec3(1.f, 1.f, 1.f), Vec3(gh, gh, gh), 1.f));

		m_webGpuPoses.assign(size_t(m_renderN) * 245u, 0.f);
		m_webGpuPickEnv = -1;
		const bool trainCfg = (ctx.params->getInt("Eval Config", 0) == 1);
		const unsigned seed = static_cast<unsigned>(std::max(0, ctx.params->getInt("Seed", 2027)));
		EM_ASM({ if (window.B4WujiGPU) window.B4WujiGPU.reset($0, $1); }, int(seed), trainCfg ? 1 : 0);

		ctx.scene->commitTransforms();
		ctx.bodyCount = (numLinks + 2) * m_renderN;
		ctx.contactCount = 0;
		ctx.statusText = "Wuji Hand 2 (WebGPU): compiling shaders...";
		return true;
	}

	void stepWebGpuEval(ExampleContext& ctx, float dt)
	{
		const bool ready = EM_ASM_INT({ return (window.B4WujiGPU && window.B4WujiGPU.isReady()) ? 1 : 0; }) != 0;
		if (!ready)
		{
			ctx.statusText = "Wuji Hand 2 (WebGPU): compiling WGSL kernels...";
			return;
		}
		m_accumDt += std::min(dt, 0.1f);
		int stepsToRun = 0;
		while (m_accumDt >= kPolicyDt && stepsToRun < 4)
		{
			m_accumDt -= kPolicyDt;
			++stepsToRun;
		}
		EM_ASM({ if (window.B4WujiGPU) window.B4WujiGPU.step($0); }, stepsToRun);
		m_policySteps += stepsToRun;

		const int got = EM_ASM_INT(
			{ return window.B4WujiGPU ? window.B4WujiGPU.copyPoses($0, $1) : 0; }, m_webGpuPoses.data(),
			int(m_webGpuPoses.size()));
		if (got >= m_renderN * 245)
		{
			const int numLinks = int(m_linkIds.size());
			for (int i = 0; i < m_renderN; ++i)
			{
				const int gx = i % m_gridCols;
				const int gy = i / m_gridCols;
				const float ox = (float(gx) - 0.5f * float(m_gridCols - 1)) * kSpacingX;
				const float oy = (float(gy) - 0.5f * float(m_gridRows - 1)) * kSpacingY;
				const float* wp = m_webGpuPoses.data() + size_t(i) * 245u;
				for (int k = 0; k < numLinks; ++k)
				{
					const int link = m_linkIds[size_t(k)];
					if (link < 0 || link >= kWujiNL) continue;
					const float* p = wp + 7 * link;
					ctx.scene->setTransform(m_instanceHandles[size_t(k * m_renderN + i)],
											Vec3(p[0] + ox, p[1] + oy, p[2]), Quat(p[3], p[4], p[5], p[6]));
				}
				const float* cp = wp + 7 * kWujiNL;
				const float* gp = wp + 7 * (kWujiNL + 1);
				ctx.scene->setTransform(m_instanceHandles[size_t(numLinks * m_renderN + i)],
										Vec3(cp[0] + ox, cp[1] + oy, cp[2]), Quat(cp[3], cp[4], cp[5], cp[6]));
				ctx.scene->setTransform(m_instanceHandles[size_t((numLinks + 1) * m_renderN + i)],
										Vec3(gp[0] + ox, gp[1] + oy, gp[2]), Quat(gp[3], gp[4], gp[5], gp[6]));
			}
			ctx.scene->commitTransforms();
		}

		EM_ASM({ if (window.B4WujiGPU) window.B4WujiGPU.copyStats($0); }, m_stats);
		ctx.bodyCount = (int(m_linkIds.size()) + 2) * m_renderN;
		ctx.contactCount = 0;
		char buf[192];
		std::snprintf(buf, sizeof(buf), "Wuji Hand 2 (WebGPU x%d) | goals %.0f (%.1f/min/hand) | drops %.0f",
					  m_renderN, m_stats[0], m_stats[1], m_stats[2]);
		ctx.statusText = buf;
	}
#endif

	// Cross-platform portable CPU policy core (exact hand_task.cu + tds_bake + pre-trained policy from wuji_data.bin).
	bool setupCpuCoreEval(ExampleContext& ctx)
	{
		std::vector<uint8_t> binBytes;
		if (!wuji_json::readBinaryFile(m_wujiDocsDir + "/wuji_data.bin", binBytes)) return false;
		if (binBytes.empty() || int(binBytes.size()) > wuji_data_capacity()) return false;
		std::memcpy(wuji_data_buffer(), binBytes.data(), binBytes.size());
		if (wuji_load(int(binBytes.size())) <= 0) return false;

		const bool trainCfg = (ctx.params->getInt("Eval Config", 0) == 1);
		const unsigned seed = static_cast<unsigned>(std::max(0, ctx.params->getInt("Seed", 2027)));
		wuji_use_params(trainCfg ? 1 : 0);
		if (!wuji_reset(seed, 12345)) return false;

		std::vector<const WujiMeshEntry*> linkMeshes;
		const WujiMeshEntry* dieMesh = nullptr;
		for (const auto& m : m_meshPack.meshes)
		{
			if (m.name == "die") dieMesh = &m;
			else linkMeshes.push_back(&m);
		}
		if (linkMeshes.empty() || !dieMesh) return false;

		m_numEnvs = 1;
		m_renderN = 1;
		m_gridCols = 1;
		m_gridRows = 1;
		m_cpuPickActive = false;
		m_linkIds.clear();
		m_linkIds.reserve(linkMeshes.size());
		for (const auto* m : linkMeshes) m_linkIds.push_back(m->link);

		const int numLinks = int(linkMeshes.size());
		ctx.scene->reserveInstances(numLinks + 16);

		// Bright studio floor (exact wuji_hand.py & wuji_scene.js)
		const int floorShape = ctx.scene->registerBox(1.f, 1.f, 1.f);
		ctx.scene->setShapeMaterial(floorShape, MaterialType::Lambertian, 0.35f);
		ctx.scene->addInstance(floorShape, Vec3(-0.05f, 0.f, 0.405f), Quat(), Vec3(0.95f, 0.95f, 0.95f),
							   Vec3(2.0f, 2.0f, 0.01f), 1.f);

		m_instanceHandles.clear();
		m_instanceHandles.reserve(size_t(numLinks + 2));
		for (const auto* m : linkMeshes)
		{
			const int shape = registerMeshFromPack(*ctx.scene, *m, -1);
			const Vec3 srgb(linearToSrgb(m->color.x), linearToSrgb(m->color.y), linearToSrgb(m->color.z));
			m_instanceHandles.push_back(ctx.scene->addInstance(shape, Vec3(), Quat(), srgb));
		}

		const std::string assetsDir = m_wujiDocsDir + "/assets";
		const int redTex = loadPngTexture(*ctx.scene, assetsDir + "/die_red.png", Vec3(0.84f, 0.12f, 0.12f));
		const int blueTex = loadPngTexture(*ctx.scene, assetsDir + "/die_blue.png", Vec3(0.14f, 0.36f, 0.86f));
		const float ch = wuji_cube_half();
		const float gh = m_meshPack.goalScale * ch;
		const int cubeShape = registerMeshFromPack(*ctx.scene, *dieMesh, redTex);
		const int goalShape = registerMeshFromPack(*ctx.scene, *dieMesh, blueTex);
		m_instanceHandles.push_back(ctx.scene->addInstance(cubeShape, Vec3(), Quat(), Vec3(1.f, 1.f, 1.f),
														   Vec3(ch, ch, ch), 1.f));
		m_instanceHandles.push_back(ctx.scene->addInstance(goalShape, Vec3(), Quat(), Vec3(1.f, 1.f, 1.f),
														   Vec3(gh, gh, gh), 1.f));

		syncCpuCoreTransforms(*ctx.scene);
		ctx.bodyCount = numLinks + 2;
		ctx.contactCount = 0;
		return true;
	}

	void syncCpuCoreTransforms(ExampleScene& scene)
	{
		const float* poses = wuji_poses();
		const int numLinks = int(m_linkIds.size());
		for (int k = 0; k < numLinks && k < int(m_instanceHandles.size()); ++k)
		{
			const int link = m_linkIds[size_t(k)];
			if (link < 0 || link >= kWujiNL) continue;
			const float* p = poses + 7 * link;
			scene.setTransform(m_instanceHandles[size_t(k)], Vec3(p[0], p[1], p[2]), Quat(p[3], p[4], p[5], p[6]));
		}
		if (numLinks + 1 < int(m_instanceHandles.size()))
		{
			const float* cp = poses + 7 * kWujiNL;
			const float* gp = poses + 7 * (kWujiNL + 1);
			scene.setTransform(m_instanceHandles[size_t(numLinks)], Vec3(cp[0], cp[1], cp[2]),
							   Quat(cp[3], cp[4], cp[5], cp[6]));
			scene.setTransform(m_instanceHandles[size_t(numLinks + 1)], Vec3(gp[0], gp[1], gp[2]),
							   Quat(gp[3], gp[4], gp[5], gp[6]));
		}
		scene.commitTransforms();
	}

	void stepCpuCoreEval(ExampleContext& ctx, float dt)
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
			wuji_steps(stepsToRun);
			m_policySteps += stepsToRun;
		}
		syncCpuCoreTransforms(*ctx.scene);
		if (m_cpuPickActive && ctx.solver->showDebugLines)
		{
			float wa[3] = {};
			if (wuji_pick_anchor(wa)) m_cpuPickAnchor = Vec3(wa[0], wa[1], wa[2]);
			ctx.scene->drawLine(m_cpuPickAnchor, m_cpuPickTarget, Vec3(0.2f, 0.95f, 0.45f), 3.f);
		}
		ctx.bodyCount = int(m_linkIds.size()) + 2;
		ctx.contactCount = 0;

		const double mins = std::max(1e-6, wuji_steps_total() * double(wuji_step_dt()) / 60.0);
		const double gpm = double(wuji_goals_total()) / mins;
		char buf[192];
		std::snprintf(buf, sizeof(buf), "Wuji Hand 2 (Policy) | goals %d (%.1f/min) | drops %d | ori %.2f rad",
					  wuji_goals(), gpm, wuji_drops(), wuji_ori_error());
		ctx.statusText = buf;
	}

	// Native Bullet 4 ABA fallback (offline CTest only when wuji_data.bin is unavailable).
	void setupBullet4Fallback(ExampleContext& ctx)
	{
		m_numEnvs = 1;
		m_renderN = 1;
		m_gridCols = 1;
		m_gridRows = 1;
		m_fbSimTime = 0.f;
		m_fbHandGroup = -1;
		m_fbCubeBody = -1;
		m_fbGoalInst = -1;
		m_fbQ0.assign(kWujiNJ, 0.f);

		// Try to load exact WujiModelBin + 27 convex hulls from wuji_data.bin if available locally.
		bool loadedExactBin = false;
		WujiModelBin modelBin{};
		std::vector<WujiHullBin> hullsBin;
		if (!m_wujiDocsDir.empty())
		{
			std::string dj;
			long long off[26] = {};
			std::vector<uint8_t> binBytes;
			if (wuji_json::readTextFile(m_wujiDocsDir + "/wuji_data.json", dj) &&
				wuji_json::parseDataSections(dj, false, off) &&
				wuji_json::readBinaryFile(m_wujiDocsDir + "/wuji_data.bin", binBytes) &&
				off[1] == static_cast<long long>(sizeof(WujiModelBin)) &&
				off[3] == static_cast<long long>(kWujiNH * sizeof(WujiHullBin)) &&
				size_t(off[0] + off[1]) <= binBytes.size() && size_t(off[2] + off[3]) <= binBytes.size())
			{
				std::memcpy(&modelBin, binBytes.data() + off[0], sizeof(WujiModelBin));
				hullsBin.resize(kWujiNH);
				std::memcpy(hullsBin.data(), binBytes.data() + off[2], kWujiNH * sizeof(WujiHullBin));
				loadedExactBin = true;
			}
		}

		createWorld(*ctx.solver, 64, 4096, 2, 128, 256, 1 << 15, 64);
		m_pipeline->setCenterOfMassOffsets(false);
		m_pipeline->setUseStepGraph(false);
		const float g[3] = {0.f, 0.f, -9.81f};
		m_pipeline->setGravity(g);

		// Studio floor (Z-up, at z = 0.405 m matching wuji_hand.py).
		int floorVis = -1;
		const int floorCol = addBoxShape(*ctx.scene, 2.0f, 2.0f, 0.01f, floorVis);
		ctx.scene->setShapeMaterial(floorVis, MaterialType::Lambertian, 0.35f);
		m_groundBody = addBody(*ctx.scene, 0.f, Vec3(-0.05f, 0.f, 0.405f), Quat(), floorCol, floorVis,
							   Vec3(0.95f, 0.95f, 0.95f), 0.f, 0.7f, 0.05f);

		const float ch = loadedExactBin ? modelBin.cube_half : (m_hasMeshes ? m_meshPack.cubeHalf : 0.027f);
		const float gh = (m_hasMeshes ? m_meshPack.goalScale : 0.6f) * ch;

		// Red cube & blue goal die visuals.
		const std::string assetsDir = m_wujiDocsDir.empty() ? "" : (m_wujiDocsDir + "/assets");
		const int redTex = loadPngTexture(*ctx.scene, assetsDir + "/die_red.png", Vec3(0.84f, 0.12f, 0.12f));
		const int blueTex = loadPngTexture(*ctx.scene, assetsDir + "/die_blue.png", Vec3(0.14f, 0.36f, 0.86f));
		const WujiMeshEntry* dieMesh = nullptr;
		if (m_hasMeshes)
		{
			for (const auto& m : m_meshPack.meshes)
				if (m.name == "die") dieMesh = &m;
		}
		int cubeVis = -1, goalVis = -1;
		if (dieMesh)
		{
			cubeVis = registerMeshFromPack(*ctx.scene, *dieMesh, redTex);
			goalVis = registerMeshFromPack(*ctx.scene, *dieMesh, blueTex);
		}
		else
		{
			cubeVis = ctx.scene->registerTexturedBox(ch, ch, ch, redTex, 1.f);
			goalVis = ctx.scene->registerTexturedBox(gh, gh, gh, blueTex, 1.f);
		}
		int unusedBoxVis = -1;
		const int cubeCol = addBoxShape(*ctx.scene, ch, ch, ch, unusedBoxVis);

		const Vec3 cubeInit =
			loadedExactBin
				? Vec3(modelBin.cube_init_pos[0], modelBin.cube_init_pos[1], modelBin.cube_init_pos[2])
				: Vec3(-0.075f, 0.0f, 0.572f);
		const float cubeMass = loadedExactBin ? std::max(0.02f, modelBin.cube_mass) : 0.08f;
		const float cp[4] = {cubeInit.x, cubeInit.y, cubeInit.z, 0.f};
		const float cq[4] = {0.f, 0.f, 0.f, 1.f};
		m_fbCubeBody = m_pipeline->registerPhysicsInstance(cubeMass, cp, cq, cubeCol, 0, false);
		m_np->getInternalData()->m_bodyBufferCPU->at(m_fbCubeBody).m_frictionCoeff = 0.85f;
		const int cubeInst = ctx.scene->addInstance(cubeVis, cubeInit, Quat(), Vec3(1.f, 1.f, 1.f),
													dieMesh ? Vec3(ch, ch, ch) : Vec3(1.f, 1.f, 1.f), 1.f);
		ctx.scene->bindBodyInstance(m_fbCubeBody, cubeInst);
		m_visuals.push_back(BodyVisual{m_fbCubeBody, cubeInst, ch * 1.6f, true});

		m_fbGoalInst = ctx.scene->addInstance(goalVis, Vec3(cubeInit.x, cubeInit.y, cubeInit.z + 0.105f), Quat(),
											  Vec3(1.f, 1.f, 1.f), dieMesh ? Vec3(gh, gh, gh) : Vec3(1.f, 1.f, 1.f),
											  1.f);

		// Build fixed-base 20-DOF articulated hand in Bullet 4's Featherstone ABA.
		b4_GpuArticulationsCUDA::RobotModel rm;
		rm.floating = false;
		rm.gravityScale = 0.f;  // gravity-compensated hand matches hand_task.cu
		std::vector<int> linkBodies;

		if (loadedExactBin)
		{
			for (int k = 0; k < 3; ++k) rm.basePosition[k] = modelBin.mount_pos[k];
			for (int k = 0; k < 4; ++k) rm.baseRotation[k] = modelBin.mount_q[k];

			// Map link -> visual mesh & hull collider.
			std::map<int, const WujiMeshEntry*> visByLink;
			if (m_hasMeshes)
				for (const auto& m : m_meshPack.meshes)
					if (m.link >= 0) visByLink[m.link] = &m;
			std::map<int, int> colByLink;
			const float unit[4] = {1.f, 1.f, 1.f, 1.f};
			for (int hi = 0; hi < kWujiNH; ++hi)
			{
				const auto& hb = hullsBin[size_t(hi)];
				if (hb.nv < 4 || hb.link < 0 || hb.link >= kWujiNL) continue;
				std::vector<float> v4(size_t(hb.nv) * 4);
				for (int vi = 0; vi < hb.nv; ++vi)
				{
					v4[4 * vi + 0] = hb.v[vi][0];
					v4[4 * vi + 1] = hb.v[vi][1];
					v4[4 * vi + 2] = hb.v[vi][2];
					v4[4 * vi + 3] = 0.f;
				}
				colByLink[hb.link] = m_np->registerConvexHullShape(v4.data(), 16, hb.nv, unit);
			}

			// Collapse fixed links onto their nearest movable ancestor body via linkBody/linkRotation/linkTranslation.
			std::array<int, kWujiNL> bodyOfLink{};
			std::array<Vec3, kWujiNL> relPos{};
			std::array<Quat, kWujiNL> relQuat{};
			m_fbJointBody.assign(kWujiNJ, -1);

			auto vecAdd = [](Vec3 a, Vec3 b) { return Vec3(a.x + b.x, a.y + b.y, a.z + b.z); };
			for (int l = 0; l < kWujiNL; ++l)
			{
				const int pLink = modelBin.parent[l];
				const int jIdx = modelBin.joint[l];
				const Vec3 lpos(modelBin.lpos[l][0], modelBin.lpos[l][1], modelBin.lpos[l][2]);
				const Quat lq = mat3ToQuat(modelBin.lrot[l]);
				const bool movable = (l == 0) || (jIdx >= 0 && jIdx < kWujiNJ);

				if (movable)
				{
					const int bIdx = int(rm.parent.size());
					bodyOfLink[size_t(l)] = bIdx;
					relPos[size_t(l)] = Vec3(0.f, 0.f, 0.f);
					relQuat[size_t(l)] = Quat();

					int parentBody = -1;
					Vec3 jPos = lpos;
					Quat jQuat = lq;
					if (l > 0 && pLink >= 0)
					{
						parentBody = bodyOfLink[size_t(pLink)];
						jPos = vecAdd(relPos[size_t(pLink)], quatRotate(relQuat[size_t(pLink)], lpos));
						jQuat = quatMul(relQuat[size_t(pLink)], lq);
						// Transform from parent body frame -> child joint frame.
					}
					rm.parent.push_back(parentBody);
					rm.joint.push_back((l == 0) ? b4_cuda::robot::kJointBase : b4_cuda::robot::kJointRevolute);
					if (jIdx >= 0 && jIdx < kWujiNJ) m_fbJointBody[size_t(jIdx)] = bIdx;

					rm.rotation.push_back(jQuat.x);
					rm.rotation.push_back(jQuat.y);
					rm.rotation.push_back(jQuat.z);
					rm.rotation.push_back(jQuat.w);
					rm.translation.push_back(jPos.x);
					rm.translation.push_back(jPos.y);
					rm.translation.push_back(jPos.z);
					for (int k = 0; k < 3; ++k) rm.axis.push_back(modelBin.axis[l][k]);
					rm.armature.push_back((jIdx >= 0) ? 1.5e-4f : 0.f);
					rm.effortLimit.push_back((jIdx >= 0 && jIdx < kWujiNJ) ? modelBin.effort[jIdx] : -1.f);
					rm.lowerLimit.push_back((jIdx >= 0 && jIdx < kWujiNJ) ? modelBin.soft_lo[jIdx] : 1.f);
					rm.upperLimit.push_back((jIdx >= 0 && jIdx < kWujiNJ) ? modelBin.soft_hi[jIdx] : -1.f);
					rm.damping.push_back((jIdx >= 0 && jIdx < kWujiNJ) ? 0.002f : 0.f);
					const float m = std::max(0.005f, modelBin.mass[l]);
					rm.mass.push_back(m);
					for (int k = 0; k < 3; ++k) rm.com.push_back(modelBin.com[l][k]);
					const float Idiag = std::max(1e-6f, m * 0.00025f);
					rm.inertia.push_back(Idiag);
					rm.inertia.push_back(Idiag);
					rm.inertia.push_back(Idiag);
					rm.inertia.push_back(0.f);
					rm.inertia.push_back(0.f);
					rm.inertia.push_back(0.f);
				}
				else
				{
					bodyOfLink[size_t(l)] = (pLink >= 0) ? bodyOfLink[size_t(pLink)] : 0;
					relPos[size_t(l)] = (pLink >= 0)
											? vecAdd(relPos[size_t(pLink)], quatRotate(relQuat[size_t(pLink)], lpos))
											: lpos;
					relQuat[size_t(l)] = (pLink >= 0) ? quatMul(relQuat[size_t(pLink)], lq) : lq;
				}

				int colId = colByLink.count(l) ? colByLink[l] : -1;
				int visId = -1;
				Vec3 colRgb(0.8f, 0.81f, 0.83f);
				if (visByLink.count(l))
				{
					const auto* vm = visByLink[l];
					visId = registerMeshFromPack(*ctx.scene, *vm, -1);
					colRgb = Vec3(linearToSrgb(vm->color.x), linearToSrgb(vm->color.y), linearToSrgb(vm->color.z));
				}
				if (colId >= 0 || visId >= 0)
				{
					rm.linkBody.push_back(bodyOfLink[size_t(l)]);
					rm.linkRotation.push_back(relQuat[size_t(l)].x);
					rm.linkRotation.push_back(relQuat[size_t(l)].y);
					rm.linkRotation.push_back(relQuat[size_t(l)].z);
					rm.linkRotation.push_back(relQuat[size_t(l)].w);
					rm.linkTranslation.push_back(relPos[size_t(l)].x);
					rm.linkTranslation.push_back(relPos[size_t(l)].y);
					rm.linkTranslation.push_back(relPos[size_t(l)].z);

					if (colId < 0)
					{
						int dummy = -1;
						colId = addSphereShape(*ctx.scene, 0.004f, dummy);
					}
					const int pb = addBody(*ctx.scene, 0.02f, Vec3(0.f, 0.f, 0.5f), Quat(), colId, visId, colRgb, 0.f,
										   0.85f, 0.02f);
					linkBodies.push_back(pb);
				}
			}
			for (int j = 0; j < kWujiNJ; ++j)
			{
				m_fbQ0[size_t(j)] = modelBin.q0[j];
				m_fbKp[size_t(j)] = modelBin.kp0[j];
				m_fbKd[size_t(j)] = modelBin.kd0[j];
			}
		}
		else
		{
			// Completely offline procedural 20-DOF articulated 5-finger palm cradling the red cube.
			const float mountZ = 0.50f;
			rm.basePosition[0] = -0.075f;
			rm.basePosition[1] = 0.0f;
			rm.basePosition[2] = mountZ;
			rm.baseRotation[0] = 0.f;
			rm.baseRotation[1] = 0.f;
			rm.baseRotation[2] = 0.f;
			rm.baseRotation[3] = 1.f;

			auto pushBody = [&](int parent, int jtype, Vec3 tr, Vec3 ax, float mass, float lo, float hi, int col,
								int vis, Vec3 color) -> int {
				const int idx = int(rm.parent.size());
				rm.parent.push_back(parent);
				rm.joint.push_back(jtype);
				rm.rotation.push_back(0.f);
				rm.rotation.push_back(0.f);
				rm.rotation.push_back(0.f);
				rm.rotation.push_back(1.f);
				rm.translation.push_back(tr.x);
				rm.translation.push_back(tr.y);
				rm.translation.push_back(tr.z);
				rm.axis.push_back(ax.x);
				rm.axis.push_back(ax.y);
				rm.axis.push_back(ax.z);
				rm.armature.push_back(jtype == b4_cuda::robot::kJointRevolute ? 1.5e-4f : 0.f);
				rm.effortLimit.push_back(1.2f);
				rm.lowerLimit.push_back(lo);
				rm.upperLimit.push_back(hi);
				rm.damping.push_back(0.005f);
				rm.mass.push_back(mass);
				rm.com.push_back(0.f);
				rm.com.push_back(0.f);
				rm.com.push_back(0.f);
				const float I = mass * 0.0003f;
				rm.inertia.push_back(I);
				rm.inertia.push_back(I);
				rm.inertia.push_back(I);
				rm.inertia.push_back(0.f);
				rm.inertia.push_back(0.f);
				rm.inertia.push_back(0.f);
				rm.linkBody.push_back(idx);
				rm.linkRotation.push_back(0.f);
				rm.linkRotation.push_back(0.f);
				rm.linkRotation.push_back(0.f);
				rm.linkRotation.push_back(1.f);
				rm.linkTranslation.push_back(0.f);
				rm.linkTranslation.push_back(0.f);
				rm.linkTranslation.push_back(0.f);
				const int pb = addBody(*ctx.scene, mass, Vec3(-0.075f, 0.f, mountZ), Quat(), col, vis, color, 0.f,
									   0.85f, 0.02f);
				linkBodies.push_back(pb);
				return idx;
			};

			int palmVis = -1, segVis = -1, tipVis = -1;
			const int palmCol = addBoxShape(*ctx.scene, 0.044f, 0.048f, 0.012f, palmVis);
			const int segCol = addBoxShape(*ctx.scene, 0.009f, 0.009f, 0.018f, segVis);
			const int tipCol = addSphereShape(*ctx.scene, 0.010f, tipVis);
			ctx.scene->setShapeMaterial(palmVis, MaterialType::Metal, 0.30f);
			ctx.scene->setShapeMaterial(segVis, MaterialType::Metal, 0.25f);
			ctx.scene->setShapeMaterial(tipVis, MaterialType::Lambertian, 0.15f);

			const Vec3 silver(0.90f, 0.91f, 0.92f), dark(0.66f, 0.66f, 0.68f), tipColRgb(0.18f, 0.18f, 0.20f);
			const int palm = pushBody(-1, b4_cuda::robot::kJointBase, Vec3(0.f, 0.f, 0.f), Vec3(0.f, 0.f, 1.f), 0.20f,
									  1.f, -1.f, palmCol, palmVis, silver);
			const float fy[5] = {-0.036f, -0.028f, -0.008f, 0.012f, 0.032f};
			const float fx[5] = {0.032f, -0.044f, -0.048f, -0.044f, -0.038f};
			for (int f = 0; f < 5; ++f)
			{
				const float sign = (f == 0) ? -1.f : 1.f;
				const int b0 = pushBody(palm, b4_cuda::robot::kJointRevolute, Vec3(fx[f], fy[f], 0.018f),
										Vec3(1.f, 0.f, 0.f), 0.015f, -0.4f, 0.4f, segCol, segVis, dark);
				const int b1 = pushBody(b0, b4_cuda::robot::kJointRevolute, Vec3(0.f, 0.f, 0.022f),
										Vec3(0.f, sign, 0.f), 0.015f, -0.2f, 1.4f, segCol, segVis, silver);
				const int b2 = pushBody(b1, b4_cuda::robot::kJointRevolute, Vec3(0.f, 0.f, 0.026f),
										Vec3(0.f, sign, 0.f), 0.012f, -0.2f, 1.4f, segCol, segVis, dark);
				pushBody(b2, b4_cuda::robot::kJointRevolute, Vec3(0.f, 0.f, 0.024f), Vec3(0.f, sign, 0.f), 0.010f,
						 -0.2f, 1.2f, tipCol, tipVis, tipColRgb);
				m_fbQ0[size_t(4 * f + 0)] = 0.0f;
				m_fbQ0[size_t(4 * f + 1)] = 0.42f;
				m_fbQ0[size_t(4 * f + 2)] = 0.55f;
				m_fbQ0[size_t(4 * f + 3)] = 0.35f;
			}
			m_fbKp.fill(1.2f);
			m_fbKd.fill(0.06f);
		}

		auto* art = m_pipeline->getArticulations();
		const int modelId = art->addRobotModel(rm);
		const int colour = 0;
		const float origin[3] = {0.f, 0.f, 0.f};
		m_fbHandGroup = art->addRobotGroup(modelId, 1, b4_Span<const int>(linkBodies.data(), linkBodies.size()),
										   b4_Span<const int>(&colour, 1), b4_Span<const float>(origin, 3));

		uploadWorld(*ctx.scene);
		m_pipeline->syncArticulations();

		// Set initial joint positions & PD gains on the 20 DOFs.
		int nQ = 0, nCtrl = 0;
		float* qGpu = art->getRobotArray(m_fbHandGroup, b4_GpuArticulationsCUDA::ROBOT_Q, &nQ);
		float* ctrlGpu = art->getRobotArray(m_fbHandGroup, b4_GpuArticulationsCUDA::ROBOT_CONTROL, &nCtrl);
		if (qGpu && nQ > 0)
		{
			std::vector<float> qHost(size_t(nQ), 0.f);
			for (int j = 0; j < std::min(nQ, kWujiNJ); ++j) qHost[size_t(j)] = m_fbQ0[size_t(j)];
			cudaMemcpyAsync(qGpu, qHost.data(), qHost.size() * sizeof(float), cudaMemcpyHostToDevice, m_stream);
		}
		if (ctrlGpu && nCtrl >= 3 * kWujiNJ)
		{
			std::vector<float> ctrl(size_t(nCtrl), 0.f);
			const int nj = nCtrl / 4;
			for (int j = 0; j < std::min(nj, kWujiNJ); ++j)
			{
				ctrl[size_t(j)] = m_fbQ0[size_t(j)];
				ctrl[size_t(nj + j)] = m_fbKp[size_t(j)];
				ctrl[size_t(2 * nj + j)] = m_fbKd[size_t(j)];
			}
			cudaMemcpyAsync(ctrlGpu, ctrl.data(), ctrl.size() * sizeof(float), cudaMemcpyHostToDevice, m_stream);
		}
		cudaStreamSynchronize(m_stream);
		m_pipeline->syncArticulations();
		syncScene(ctx);
	}

	void stepBullet4Fallback(ExampleContext& ctx, float dt)
	{
		if (!m_pipeline) return;
		m_fbSimTime += dt;

		// Gentle rhythmic finger cradling / wave modulation around default pose q0.
		if (m_fbHandGroup >= 0)
		{
			auto* art = m_pipeline->getArticulations();
			int nCtrl = 0;
			float* ctrlGpu = art->getRobotArray(m_fbHandGroup, b4_GpuArticulationsCUDA::ROBOT_CONTROL, &nCtrl);
			if (ctrlGpu && nCtrl >= 4)
			{
				const int nj = nCtrl / 4;
				std::vector<float> ctrl(size_t(nCtrl), 0.f);
				for (int j = 0; j < std::min(nj, kWujiNJ); ++j)
				{
					const int finger = j / 4;
					const float phase = m_fbSimTime * 2.2f + float(finger) * 1.1f;
					const float amp = ((j % 4) == 0) ? 0.06f : 0.14f;
					ctrl[size_t(j)] = m_fbQ0[size_t(j)] + amp * std::sin(phase);
					ctrl[size_t(nj + j)] = m_fbKp[size_t(j)];
					ctrl[size_t(2 * nj + j)] = m_fbKd[size_t(j)];
				}
				cudaMemcpyAsync(ctrlGpu, ctrl.data(), ctrl.size() * sizeof(float), cudaMemcpyHostToDevice, m_stream);
			}
		}

		applySolverSettings(*ctx.solver);
		m_pipeline->stepSimulation(std::min(dt, 1.f / 60.f));
		syncScene(ctx);

		// Rotate hovering blue goal die cleanly above the cube.
		if (m_fbGoalInst >= 0 && m_fbCubeBody >= 0)
		{
			const Quat gq = quatMul(quatFromAxisAngle(Vec3(0.f, 0.f, 1.f), m_fbSimTime * 0.7f),
									quatFromAxisAngle(Vec3(1.f, 0.f, 0.f), 0.5f * std::sin(m_fbSimTime * 0.5f)));
			const Vec3 mount = m_hasMeshes ? m_meshPack.mountPos : Vec3(0.f, 0.f, 0.50f);
			ctx.scene->setTransform(m_fbGoalInst, Vec3(mount.x - 0.075f, mount.y, mount.z + 0.175f), gq);
			ctx.scene->commitTransforms();
		}

		ctx.statusText = m_hasMeshes ? "Wuji Hand 2 | Bullet 4 ABA fallback (exact meshes)"
									 : "Wuji Hand 2 | Bullet 4 ABA fallback (offline procedural hand)";
	}

	void cleanupWuji()
	{
#if defined(B4_HAVE_WUJI_CUDA) && !defined(B4_CPU) && !defined(__EMSCRIPTEN__)
		if (m_evalHandle)
		{
			wuji_eval_destroy(m_evalHandle);
			m_evalHandle = nullptr;
		}
#endif
		m_useCudaEval = false;
		m_vboContiguous = false;
		m_firstSlot = -1;
		m_cudaPickEnv = -1;
		m_linkIds.clear();
		if (m_useCpuCore) wuji_clear_pick();
		m_useCpuCore = false;
#ifdef __EMSCRIPTEN__
		if (m_useWebGpu) EM_ASM({ if (window.B4WujiGPU) window.B4WujiGPU.clearPull(); });
		m_useWebGpu = false;
		m_webGpuPickEnv = -1;
		m_webGpuPoses.clear();
#endif
		m_cpuPickActive = false;
		m_instanceHandles.clear();
		m_cpuPos3.clear();
		m_cpuOrn4.clear();
		m_fbHandGroup = -1;
		m_fbCubeBody = -1;
		m_fbGoalInst = -1;
		for (double& s : m_stats) s = 0.0;
		m_envStepsPerSec = 0.0;
	}

	std::string m_wujiDocsDir;
	bool m_hasMeshes = false;
	bool m_waitingForAssets = false;
	WujiMeshPack m_meshPack;
	AssetFetcher m_assetFetcher;

	void* m_evalHandle = nullptr;
	bool m_useCudaEval = false;
	bool m_useCpuCore = false;
	bool m_useWebGpu = false;
	int m_webGpuHands = 0;
	std::vector<float> m_webGpuPoses;
	int m_webGpuPickEnv = -1;
	Vec3 m_webGpuPickLocalA{};
	Vec3 m_webGpuPickTarget{};
	Vec3 m_webGpuPickGridOff{};
	bool m_cpuPickActive = false;
	Vec3 m_cpuPickLocalA{};
	Vec3 m_cpuPickTarget{};
	Vec3 m_cpuPickAnchor{};
	bool m_vboContiguous = false;
	bool m_lastZeroCopy = false;
	int m_firstSlot = -1;
	int m_numEnvs = 1;
	int m_renderN = 1;
	int m_gridCols = 1;
	int m_gridRows = 1;
	bool m_closeupApplied = true;
	float m_accumDt = 0.f;
	float m_lastOrbitYaw = 0.f;
	long long m_policySteps = 0;
	std::chrono::steady_clock::time_point m_wallStart;
	double m_stats[6] = {};
	double m_envStepsPerSec = 0.0;

	std::vector<int> m_linkIds;
	std::vector<int> m_instanceHandles;
	std::vector<float> m_cpuPos3;
	std::vector<float> m_cpuOrn4;
	int m_cudaPickEnv = -1;
	Vec3 m_cudaPickLocalA;
	Vec3 m_cudaPickTarget;
	Vec3 m_cudaPickAnchor;
	Vec3 m_cudaPickGridOff;

	// Bullet 4 native ABA fallback state.
	int m_fbHandGroup = -1;
	int m_fbCubeBody = -1;
	int m_fbGoalInst = -1;
	float m_fbSimTime = 0.f;
	std::vector<int> m_fbJointBody;
	std::vector<float> m_fbQ0;
	std::array<float, kWujiNJ> m_fbKp{};
	std::array<float, kWujiNJ> m_fbKd{};
};

}  // namespace

void registerWujiHandSample()
{
	ExampleRegistry::global().add(
		"Robotics", "Wuji Hand 2",
		"In-hand cube reorientation with pre-trained RL policy (wuji_hand.py CUDA grid + Bullet 4 ABA fallback)",
		[]() -> std::unique_ptr<Example> { return std::make_unique<WujiHandSample>(); });
}

}  // namespace b4
