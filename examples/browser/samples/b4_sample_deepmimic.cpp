// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Bullet 4 Example Browser: MimicKit DeepMimic (Spin Kick) — faithful C++ port of MMP_MimicKit.
//
// Preserves the exact look & working of MMP_MimicKit/report/videos/side_by_side.mp4 (left side, MMP)
// and MMP_MimicKit/example_browser.py:
//   - Polished chrome/metal 13-part humanoid (`METAL = (0.60, 0.62, 0.65)`, Metal roughness 0.10)
//     built from the exact `humanoid_newton.mjb` spheres, capsules, and beveled feet boxes.
//   - Crisp white 17-bone stick-figure reference motion with a soft dark edge overlaid cleanly over
//     the humanoid (ON by default, matching side_by_side.mp4) plus GPU 3D rods on huge grids (8x8..256x256).
//   - Glossy light-blue Microduck marble floor (`addMarbleFloor(..., 4.0, 0.5, 2)`) & 45 deg FOV camera.
//   - Primary CUDA path: loads `MMP_MimicKit/build/libmimic.so`, `assets/spinkick_tables.npz`, and
//     `runs/p_full.npz` (trained in 22.9 s), runs the exact [1024, 512] ReLU policy + 240 Hz contact
//     physics in a single CUDA graph with zero-copy CUDA-GL VBO sync (`syncBodiesFromGpu`) and
//     right-mouse 34x34 articulated mass-matrix drag (`mv_pick`/`mv_control`/`mv_release`).
//   - Automatic CPU / offline / standalone fallback: plays back `spinkick_tables.npz` via exact CPU
//     forward kinematics when present, or a procedural spin-kick fallback if assets are absent.
#include "b4_sample_common.h"
#include "b4_download_ui.h"
#include "b4_mimic_cpu_core.h"

#include "imgui.h"

#if !defined(__EMSCRIPTEN__) && !defined(B4_CPU)
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#include <cuda_gl_interop.h>
#include <cuda_runtime.h>
#endif

#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)
#include <dlfcn.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace b4
{
namespace
{
constexpr int kParts = 13;
constexpr int kBones = 17;
constexpr int kStateDim = 88;
constexpr int kObsDim = 464;
constexpr int kActDim = 28;
constexpr float kSpacing = 2.5f;
constexpr float kControlHz = 30.0f;
constexpr float kControlDt = 1.0f / kControlHz;
constexpr int kGridChoices[9] = {1, 2, 4, 8, 16, 32, 64, 128, 256};

const Vec3 kMetalColor(0.60f, 0.62f, 0.65f);
const Vec3 kWhiteColor(0.95f, 0.95f, 0.95f);

// ---------------- Small math helpers (wxyz quaternions matching MuJoCo / mimic_phys.h) ----------------

struct V3
{
	float x = 0.f, y = 0.f, z = 0.f;
};
struct Q4
{
	float w = 1.f, x = 0.f, y = 0.f, z = 0.f;  // wxyz
};

inline V3 operator+(V3 a, V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3 operator-(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 operator*(float s, V3 a) { return {s * a.x, s * a.y, s * a.z}; }
inline V3 operator*(V3 a, float s) { return {s * a.x, s * a.y, s * a.z}; }
inline float vdot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 vcross(V3 a, V3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline float vnorm(V3 a) { return std::sqrt(vdot(a, a)); }
inline V3 vlerp(V3 a, V3 b, float u) { return a + u * (b - a); }

inline Q4 qmul(Q4 a, Q4 b)
{
	return {a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z, a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
			a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x, a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w};
}
inline Q4 qnorm(Q4 q)
{
	const float n = std::sqrt(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z);
	if (n < 1e-12f) return {1.f, 0.f, 0.f, 0.f};
	const float inv = 1.f / n;
	return {q.w * inv, q.x * inv, q.y * inv, q.z * inv};
}
inline Q4 qnlerp(Q4 a, Q4 b, float u)
{
	const float s = (a.w * b.w + a.x * b.x + a.y * b.y + a.z * b.z < 0.f) ? -u : u;
	const float r = 1.f - u;
	return qnorm({r * a.w + s * b.w, r * a.x + s * b.x, r * a.y + s * b.y, r * a.z + s * b.z});
}
inline V3 qrot(Q4 q, V3 v)
{
	const V3 u{q.x, q.y, q.z};
	const V3 t = 2.f * vcross(u, v);
	return v + q.w * t + vcross(u, t);
}
inline Q4 qfromAxisAngle(V3 axis, float rad)
{
	const float half = 0.5f * rad;
	const float s = std::sin(half), c = std::cos(half);
	const float l = vnorm(axis);
	if (l < 1e-8f) return {1.f, 0.f, 0.f, 0.f};
	return {c, axis.x * s / l, axis.y * s / l, axis.z * s / l};
}
inline Q4 qalongZ(V3 d)
{
	const float l = vnorm(d);
	if (l < 1e-8f) return {1.f, 0.f, 0.f, 0.f};
	d = (1.f / l) * d;
	return (d.z < -0.9999f) ? Q4{0.f, 1.f, 0.f, 0.f} : qnorm({1.f + d.z, -d.y, d.x, 0.f});
}

// ---------------- Exact humanoid_newton.mjb body/geom tables (16 bodies, 18 geoms -> 13 parts) ----------------

static const V3 kBodyPos[16] = {
	{0.f, 0.f, 0.f},                               // 0 world
	{0.f, 0.f, 0.f},                               // 1 pelvis
	{0.f, 0.f, 0.236150995f},                      // 2 torso
	{0.f, 0.f, 0.223894f},                         // 3 head
	{-0.0240499992f, -0.183109999f, 0.243499994f}, // 4 right_upper_arm
	{0.f, -0.274787992f, 0.f},                     // 5 right_lower_arm
	{0.f, -0.258947015f, 0.f},                     // 6 right_hand
	{-0.0240499992f, 0.183109999f, 0.243499994f},  // 7 left_upper_arm
	{0.f, 0.274787992f, 0.f},                      // 8 left_lower_arm
	{0.f, 0.258947015f, 0.f},                      // 9 left_hand
	{0.f, -0.0848869979f, 0.f},                    // 10 right_thigh
	{0.f, 0.f, -0.421546012f},                     // 11 right_shin
	{0.f, 0.f, -0.409869999f},                     // 12 right_foot
	{0.f, 0.0848869979f, 0.f},                     // 13 left_thigh
	{0.f, 0.f, -0.421546012f},                     // 14 left_shin
	{0.f, 0.f, -0.409869999f},                     // 15 left_foot
};

// Exact limb offsets in mimic_view.cu lane order: 0=right leg, 1=left leg, 2=right arm (+head), 3=left arm
static const V3 kRUp[4] = {
	{0.f, -0.0848869979f, 0.f},
	{0.f, 0.0848869979f, 0.f},
	{-0.0240499992f, -0.183109999f, 0.243499994f},
	{-0.0240499992f, 0.183109999f, 0.243499994f},
};
static const V3 kRLo[4] = {
	{0.f, 0.f, -0.421546012f},
	{0.f, 0.f, -0.421546012f},
	{0.f, -0.274787992f, 0.f},
	{0.f, 0.274787992f, 0.f},
};
static const V3 kRTip[4] = {
	{0.f, 0.f, -0.409869999f},
	{0.f, 0.f, -0.409869999f},
	{0.f, 0.f, 0.223894f},
	{0.f, 0.f, 0.f},
};
static const V3 kRHand[4] = {
	{0.f, 0.f, 0.f},
	{0.f, 0.f, 0.f},
	{0.f, -0.258947015f, 0.f},
	{0.f, 0.258947015f, 0.f},
};
static const V3 kRTorso = {0.f, 0.f, 0.236150995f};

struct MimicGeomDef
{
	int part;      // 0..12
	int type;      // 2=sphere, 3=capsule(along z), 6=beveled box
	V3 size;       // sphere:(r,r,r), capsule:(r,half,r), box:(hx,hy,hz)
	V3 pos;        // position in part's primary body frame
	Q4 quat;       // orientation (wxyz) in part's primary body frame
};

// Exact 18 geoms from assets/humanoid_newton.mjb (hand spheres offset by body_pos[6] and body_pos[9])
static const MimicGeomDef kHumanGeoms[18] = {
	{0, 2, {0.090f, 0.090f, 0.090f}, {0.f, 0.f, 0.070f}, {1.f, 0.f, 0.f, 0.f}},
	{0, 2, {0.070f, 0.070f, 0.070f}, {0.f, 0.f, 0.205f}, {1.f, 0.f, 0.f, 0.f}},
	{1, 2, {0.110f, 0.110f, 0.110f}, {0.f, 0.f, 0.120f}, {1.f, 0.f, 0.f, 0.f}},
	{1, 3, {0.045f, 0.041787092f, 0.045f}, {-0.01142375f, -0.08697725f, 0.23320684f},
	 {0.66874239f, -0.73716310f, 0.09682034f, 0.f}},
	{1, 3, {0.045f, 0.041787092f, 0.045f}, {-0.01142375f, 0.08697725f, 0.23320684f},
	 {0.66874239f, 0.73716310f, 0.09682034f, 0.f}},
	{2, 2, {0.095f, 0.095f, 0.095f}, {0.f, 0.f, 0.175f}, {1.f, 0.f, 0.f, 0.f}},
	{3, 3, {0.055f, 0.16000001f, 0.055f}, {0.f, 0.f, -0.200f}, {1.f, 0.f, 0.f, 0.f}},
	{4, 3, {0.055f, 0.16000001f, 0.055f}, {0.f, 0.f, -0.200f}, {1.f, 0.f, 0.f, 0.f}},
	{5, 3, {0.045f, 0.10000000f, 0.045f}, {0.f, -0.130f, 0.f}, {0.70710678f, -0.70710678f, 0.f, 0.f}},
	{6, 3, {0.045f, 0.10000000f, 0.045f}, {0.f, 0.130f, 0.f}, {0.70710678f, 0.70710678f, 0.f, 0.f}},
	{7, 3, {0.050f, 0.16250000f, 0.050f}, {0.f, 0.f, -0.1925f}, {1.f, 0.f, 0.f, 0.f}},
	{8, 3, {0.050f, 0.16250000f, 0.050f}, {0.f, 0.f, -0.1925f}, {1.f, 0.f, 0.f, 0.f}},
	{9, 3, {0.040f, 0.07625000f, 0.040f}, {0.f, -0.11125f, 0.f}, {0.70710678f, -0.70710678f, 0.f, 0.f}},
	{9, 2, {0.040f, 0.040f, 0.040f}, {0.f, -0.258947015f, 0.f}, {1.f, 0.f, 0.f, 0.f}},
	{10, 3, {0.040f, 0.07625000f, 0.040f}, {0.f, 0.11125f, 0.f}, {0.70710678f, 0.70710678f, 0.f, 0.f}},
	{10, 2, {0.040f, 0.040f, 0.040f}, {0.f, 0.258947015f, 0.f}, {1.f, 0.f, 0.f, 0.f}},
	{11, 6, {0.0885f, 0.045f, 0.0275f}, {0.045f, 0.f, -0.0225f}, {1.f, 0.f, 0.f, 0.f}},
	{12, 6, {0.0885f, 0.045f, 0.0275f}, {0.045f, 0.f, -0.0225f}, {1.f, 0.f, 0.f, 0.f}},
};

inline std::array<float, kBones> boneLengths()
{
	const V3 neck = kBodyPos[3];
	const float toeLen = vnorm({0.13f, 0.f, -0.02f});
	return {
		vnorm(kBodyPos[10]), vnorm(kBodyPos[11]), vnorm(kBodyPos[12]), toeLen,
		vnorm(kBodyPos[13]), vnorm(kBodyPos[14]), vnorm(kBodyPos[15]), toeLen,
		vnorm(kBodyPos[4] - neck), vnorm(kBodyPos[5]), vnorm(kBodyPos[6]), vnorm(neck),
		vnorm(kBodyPos[7] - neck), vnorm(kBodyPos[8]), vnorm(kBodyPos[9]), vnorm(kBodyPos[2]),
		0.175f,
	};
}

// ---------------- Smooth humanoid part & rod mesh builders (matching render_ours.py / tools/mesh.py) ----------------

void appendSphereOrCapsule(std::vector<float>& verts9, std::vector<int>& indices, float radius, float halfZ, V3 offset,
						   Q4 orn, int nu = 28, int nv = 12)
{
	const int base = int(verts9.size() / 9);
	std::vector<std::array<float, 3>> rings;
	rings.reserve(size_t(2 * nv));
	for (int i = 0; i < nv; ++i)
	{
		const float a = 0.5f * kPi * float(i) / float(nv - 1);
		rings.push_back({std::sin(a), std::cos(a), halfZ});
	}
	for (int i = 0; i < nv; ++i)
	{
		const float a = 0.5f * kPi + 0.5f * kPi * float(i) / float(nv - 1);
		rings.push_back({std::sin(a), std::cos(a), -halfZ});
	}
	for (size_t r = 0; r < rings.size(); ++r)
	{
		const float s = rings[r][0], c = rings[r][1], oz = rings[r][2];
		for (int j = 0; j <= nu; ++j)
		{
			const float u = 2.f * kPi * float(j) / float(nu);
			const V3 nLocal{s * std::cos(u), s * std::sin(u), c};
			const V3 pLocal{nLocal.x * radius, nLocal.y * radius, nLocal.z * radius + oz};
			const V3 pW = qrot(orn, pLocal) + offset;
			const V3 nW = qrot(orn, nLocal);
			verts9.insert(verts9.end(),
						  {pW.x, pW.y, pW.z, 1.f, nW.x, nW.y, nW.z, float(j) / float(nu), float(r) / float(rings.size() - 1)});
		}
	}
	const int stride = nu + 1;
	for (int i = 0; i + 1 < int(rings.size()); ++i)
	{
		for (int j = 0; j < nu; ++j)
		{
			const int a = base + i * stride + j;
			const int b = base + (i + 1) * stride + j;
			indices.insert(indices.end(), {a, b, a + 1, a + 1, b, b + 1});
		}
	}
}

void appendBeveledBox(std::vector<float>& verts9, std::vector<int>& indices, V3 halfExt, V3 offset, Q4 orn,
					  float bev = 0.008f, int n = 4)
{
	// Exact rounded-edge box from tools/render_ours.py::box() for clean metallic reflections on the feet
	const float hx = std::max(1e-4f, halfExt.x - bev);
	const float hy = std::max(1e-4f, halfExt.y - bev);
	const float hz = std::max(1e-4f, halfExt.z - bev);
	const float h[3] = {hx, hy, hz};
	const int L = 2 * n;
	std::vector<float> t(static_cast<size_t>(L));
	for (int i = 0; i < L; ++i)
	{
		const float ang = -0.25f * kPi + 0.5f * kPi * float(i) / float(L - 1);
		t[size_t(i)] = std::tan(ang);
	}
	for (int ax = 0; ax < 3; ++ax)
	{
		for (int sg : {-1, 1})
		{
			const int base = int(verts9.size() / 9);
			const int a = (ax + 1) % 3, b = (ax + 2) % 3;
			for (int i = 0; i < L; ++i)
			{
				for (int j = 0; j < L; ++j)
				{
					float d[3] = {0.f, 0.f, 0.f};
					d[ax] = float(sg);
					d[a] = t[size_t(i)];
					d[b] = t[size_t(j)];
					float c[3];
					for (int k = 0; k < 3; ++k)
						c[k] = ((k == ax) ? float(sg) : (d[k] >= 0.f ? 1.f : -1.f)) * h[k];
					const float invL = 1.f / std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
					const V3 nLocal{d[0] * invL, d[1] * invL, d[2] * invL};
					const V3 pLocal{c[0] + bev * nLocal.x, c[1] + bev * nLocal.y, c[2] + bev * nLocal.z};
					const V3 pW = qrot(orn, pLocal) + offset;
					const V3 nW = qrot(orn, nLocal);
					verts9.insert(verts9.end(), {pW.x, pW.y, pW.z, 1.f, nW.x, nW.y, nW.z, 0.f, 0.f});
				}
			}
			for (int i = 0; i < L - 1; ++i)
			{
				for (int j = 0; j < L - 1; ++j)
				{
					const int q0 = base + i * L + j;
					const int q1 = base + (i + 1) * L + j;
					const int q2 = base + i * L + (j + 1);
					const int q3 = base + (i + 1) * L + (j + 1);
					if (sg > 0)
						indices.insert(indices.end(), {q0, q1, q2, q2, q1, q3});
					else
						indices.insert(indices.end(), {q0, q2, q1, q2, q3, q1});
				}
			}
		}
	}
}

int registerRodMesh(ExampleScene& scene, float radius, int sides = 8)
{
	std::vector<float> v;
	std::vector<int> idx;
	v.reserve(size_t(sides) * 2 * 9);
	idx.reserve(size_t(sides) * 6);
	for (int s = 0; s < sides; ++s)
	{
		const float t = 2.f * kPi * float(s) / float(sides);
		const float c = std::cos(t), sn = std::sin(t);
		for (float z : {-0.5f, 0.5f})
			v.insert(v.end(), {radius * c, radius * sn, z, 1.f, c, sn, 0.f, 0.f, 0.f});
		const int a = 2 * s, b = 2 * s + 1, cc = 2 * ((s + 1) % sides), d = 2 * ((s + 1) % sides) + 1;
		idx.insert(idx.end(), {a, cc, b, b, cc, d});
	}
	return scene.registerMesh(v.data(), int(v.size() / 9), idx.data(), int(idx.size()));
}

// ---------------- Zero-dependency uncompressed-ZIP (.npz) + .npy loader ----------------

struct NpyArray
{
	std::string descr;
	std::vector<size_t> shape;
	std::vector<uint8_t> data;

	size_t count() const
	{
		size_t n = 1;
		for (size_t d : shape) n *= d;
		return shape.empty() ? (data.empty() ? 0u : 1u) : n;
	}
	const float* f32() const { return reinterpret_cast<const float*>(data.data()); }
	double asScalarDouble() const
	{
		if (descr.find("f8") != std::string::npos && data.size() >= 8)
		{
			double v = 0.0;
			std::memcpy(&v, data.data(), 8);
			return v;
		}
		if (descr.find("f4") != std::string::npos && data.size() >= 4)
		{
			float v = 0.f;
			std::memcpy(&v, data.data(), 4);
			return double(v);
		}
		if (descr.find("i8") != std::string::npos && data.size() >= 8)
		{
			int64_t v = 0;
			std::memcpy(&v, data.data(), 8);
			return double(v);
		}
		if (descr.find("i4") != std::string::npos && data.size() >= 4)
		{
			int32_t v = 0;
			std::memcpy(&v, data.data(), 4);
			return double(v);
		}
		return 0.0;
	}
	int asScalarInt() const { return int(std::llround(asScalarDouble())); }
};

inline uint16_t rdU16(const uint8_t* p) { return uint16_t(p[0]) | (uint16_t(p[1]) << 8); }
inline uint32_t rdU32(const uint8_t* p)
{
	return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

bool parseNpy(const uint8_t* bytes, size_t len, NpyArray& out)
{
	if (len < 10 || std::memcmp(bytes, "\x93NUMPY", 6) != 0) return false;
	const uint8_t major = bytes[6];
	size_t hdrOff = 10, hdrLen = 0;
	if (major == 1)
	{
		hdrLen = rdU16(bytes + 8);
	}
	else if (major >= 2)
	{
		if (len < 12) return false;
		hdrOff = 12;
		hdrLen = rdU32(bytes + 8);
	}
	else
		return false;
	if (hdrOff + hdrLen > len) return false;
	const std::string hdr(reinterpret_cast<const char*>(bytes + hdrOff), hdrLen);

	// Parse 'descr': '<f4'
	out.descr.clear();
	const size_t dp = hdr.find("'descr'");
	if (dp != std::string::npos)
	{
		const size_t q1 = hdr.find('\'', dp + 7);
		const size_t q2 = (q1 != std::string::npos) ? hdr.find('\'', q1 + 1) : std::string::npos;
		if (q2 != std::string::npos) out.descr = hdr.substr(q1 + 1, q2 - q1 - 1);
	}
	// Parse 'shape': (a, b, ...)
	out.shape.clear();
	const size_t sp = hdr.find("'shape'");
	if (sp != std::string::npos)
	{
		const size_t lp = hdr.find('(', sp);
		const size_t rp = (lp != std::string::npos) ? hdr.find(')', lp) : std::string::npos;
		if (rp != std::string::npos)
		{
			size_t cur = lp + 1;
			while (cur < rp)
			{
				while (cur < rp && (hdr[cur] == ' ' || hdr[cur] == ',' || hdr[cur] == '\t')) ++cur;
				if (cur >= rp) break;
				size_t val = 0;
				bool any = false;
				while (cur < rp && hdr[cur] >= '0' && hdr[cur] <= '9')
				{
					val = val * 10u + size_t(hdr[cur] - '0');
					any = true;
					++cur;
				}
				if (any) out.shape.push_back(val);
				else ++cur;
			}
		}
	}
	const size_t dataOff = hdrOff + hdrLen;
	out.data.assign(bytes + dataOff, bytes + len);
	return true;
}

bool loadNpzStored(const std::string& path, std::map<std::string, NpyArray>& out)
{
	std::ifstream f(path, std::ios::binary | std::ios::ate);
	if (!f) return false;
	const std::streamsize sz = f.tellg();
	if (sz < 22) return false;
	f.seekg(0);
	std::vector<uint8_t> buf(static_cast<size_t>(sz));
	if (!f.read(reinterpret_cast<char*>(buf.data()), sz)) return false;

	// Find End-of-Central-Directory record (PK\x05\x06)
	const size_t maxBack = std::min<size_t>(buf.size(), 65557u);
	size_t eocd = std::string::npos;
	for (size_t i = buf.size() - 22; i + maxBack >= buf.size(); --i)
	{
		if (buf[i] == 0x50 && buf[i + 1] == 0x4b && buf[i + 2] == 0x05 && buf[i + 3] == 0x06)
		{
			eocd = i;
			break;
		}
		if (i == 0) break;
	}
	if (eocd == std::string::npos) return false;
	const uint16_t numEntries = rdU16(buf.data() + eocd + 10);
	const uint32_t cdOff = rdU32(buf.data() + eocd + 16);
	size_t pos = cdOff;
	for (uint16_t e = 0; e < numEntries; ++e)
	{
		if (pos + 46 > buf.size() || rdU32(buf.data() + pos) != 0x02014b50u) return false;
		const uint16_t method = rdU16(buf.data() + pos + 10);
		const uint32_t uncompSz = rdU32(buf.data() + pos + 24);
		const uint16_t nameLen = rdU16(buf.data() + pos + 28);
		const uint16_t extraLen = rdU16(buf.data() + pos + 30);
		const uint16_t commLen = rdU16(buf.data() + pos + 32);
		const uint32_t lfhOff = rdU32(buf.data() + pos + 42);
		if (pos + 46 + nameLen > buf.size()) return false;
		std::string name(reinterpret_cast<const char*>(buf.data() + pos + 46), nameLen);
		pos += 46 + nameLen + extraLen + commLen;
		if (method != 0) continue;  // stored (.npz default) only
		if (lfhOff + 30 > buf.size() || rdU32(buf.data() + lfhOff) != 0x04034b50u) continue;
		const uint16_t lNameLen = rdU16(buf.data() + lfhOff + 26);
		const uint16_t lExtraLen = rdU16(buf.data() + lfhOff + 28);
		const size_t dataStart = size_t(lfhOff) + 30u + lNameLen + lExtraLen;
		if (dataStart + uncompSz > buf.size()) continue;
		if (name.size() > 4 && name.compare(name.size() - 4, 4, ".npy") == 0) name.resize(name.size() - 4);
		NpyArray arr;
		if (parseNpy(buf.data() + dataStart, uncompSz, arr)) out[name] = std::move(arr);
	}
	return !out.empty();
}

std::string findMimicKitRoot(const ExampleContext& ctx)
{
	namespace fs = std::filesystem;
	std::vector<std::string> cands;
	if (const char* env = std::getenv("MMP_MIMICKIT_DIR"))
		if (*env) cands.push_back(env);
	cands.push_back((fs::path(AssetFetcher::cacheRoot(ctx.assetsDir)) / "deepmimic").string());
	if (!ctx.assetsDir.empty()) cands.push_back((fs::path(ctx.assetsDir) / "deepmimic").string());
	if (!ctx.dataDir.empty())
	{
		fs::path p(ctx.dataDir);
		cands.push_back((p / "assets" / "deepmimic").string());
		cands.push_back((p / ".." / ".." / "final" / "metamorphysics_web" / "docs" / "data" / "deepmimic").string());
		cands.push_back((p / ".." / ".." / "metamorphysics_web" / "docs" / "data" / "deepmimic").string());
		cands.push_back(ctx.dataDir + "/../../MMP_MimicKit");
		cands.push_back(ctx.dataDir + "/../../../MMP_MimicKit");
	}
	if (const char* home = std::getenv("HOME"))
		if (*home) cands.push_back(std::string(home) + "/dev/MMP_MimicKit");
	cands.push_back("../MMP_MimicKit");
	cands.push_back("../../MMP_MimicKit");
	// Prefer a full local MMP_MimicKit checkout (with libmimic.so + trained checkpoint) over a
	// cached motion-only pack so local CUDA policy evaluation is never shadowed by the cache.
	for (const auto& c : cands)
	{
		std::error_code ec;
		const fs::path root(c);
		if (fs::exists(root / "assets" / "spinkick_tables.npz", ec) &&
			fs::exists(root / "build" / "libmimic.so", ec) &&
			fs::exists(root / "runs" / "p_full.npz", ec))
		{
			return fs::weakly_canonical(root, ec).string();
		}
	}
	for (const auto& c : cands)
	{
		std::error_code ec;
		const fs::path root(c);
		if (fs::exists(root / "assets" / "spinkick_tables.npz", ec) &&
			(fs::exists(root / "assets" / "spinkick_policy.npz", ec) ||
			 fs::exists(root / "runs" / "p_full.npz", ec)))
		{
			return fs::weakly_canonical(root, ec).string();
		}
	}
	return {};
}

// ---------------- Exact CPU forward kinematics matching mimic_view.cu::poses() ----------------

struct CpuPoses
{
	V3 p[kParts];
	Q4 q[kParts];
	std::array<std::pair<V3, V3>, kBones> bones;
};

inline void evalStateToPoses(const float* s, V3 shift, CpuPoses& out)
{
	// State layout (mimic_state.h, SD = 88):
	// [0..2] root pos, [4..7] root quat wxyz, [16..19] abdomen quat wxyz
	// lane k at 24 + 16*k: [0..3] q1 wxyz, [7] th, [8..11] q3 wxyz
	const V3 rootPos{s[0] + shift.x, s[1] + shift.y, s[2]};
	const Q4 rootQ = qnorm({s[4], s[5], s[6], s[7]});
	const Q4 abdQ = qnorm({s[16], s[17], s[18], s[19]});

	out.p[0] = rootPos;
	out.q[0] = rootQ;
	out.p[1] = rootPos + qrot(rootQ, kRTorso);
	out.q[1] = qmul(rootQ, abdQ);

	for (int k = 0; k < 4; ++k)
	{
		const float* lk = s + 24 + 16 * k;
		const Q4 q1 = qnorm({lk[0], lk[1], lk[2], lk[3]});
		const float th = lk[7];
		const Q4 q3 = qnorm({lk[8], lk[9], lk[10], lk[11]});
		const bool leg = (k < 2);
		const V3 base = leg ? out.p[0] : out.p[1];
		const Q4 qb = leg ? out.q[0] : out.q[1];
		const float sh = std::sin(0.5f * th), ch = std::cos(0.5f * th);

		const V3 p1 = base + qrot(qb, kRUp[k]);
		const Q4 r1 = qmul(qb, q1);
		const V3 p2 = p1 + qrot(r1, kRLo[k]);
		const Q4 r2 = qmul(r1, leg ? Q4{ch, 0.f, sh, 0.f} : Q4{ch, 0.f, 0.f, sh});
		out.p[3 + k] = p1;
		out.q[3 + k] = r1;
		out.p[7 + k] = p2;
		out.q[7 + k] = r2;
		if (leg)
		{
			out.p[11 + k] = p2 + qrot(r2, kRTip[k]);
			out.q[11 + k] = qmul(r2, q3);
		}
		else if (k == 2)
		{
			out.p[2] = out.p[1] + qrot(out.q[1], kRTip[2]);
			out.q[2] = qmul(out.q[1], q3);
		}
	}

	// Exact 17 bones matching mimic_view.cu::v_bodies()
	const V3 neck = out.p[1] + qrot(out.q[1], kRTip[2]);
	for (int k = 0; k < 4; ++k)
	{
		const bool leg = (k < 2);
		out.bones[size_t(4 * k + 0)] = {leg ? out.p[0] : neck, out.p[3 + k]};
		out.bones[size_t(4 * k + 1)] = {out.p[3 + k], out.p[7 + k]};
		if (leg)
		{
			out.bones[size_t(4 * k + 2)] = {out.p[7 + k], out.p[11 + k]};
			out.bones[size_t(4 * k + 3)] = {out.p[11 + k], out.p[11 + k] + qrot(out.q[11 + k], {0.13f, 0.f, -0.02f})};
		}
		else
		{
			out.bones[size_t(4 * k + 2)] = {out.p[7 + k], out.p[7 + k] + qrot(out.q[7 + k], kRHand[k])};
		}
	}
	out.bones[11] = {out.p[1], out.p[2]};
	out.bones[15] = {out.p[0], out.p[1]};
	out.bones[16] = {out.p[2], out.p[2] + qrot(out.q[2], {0.f, 0.f, 0.175f})};
}

// Synthesizes a clean procedural spin-kick state when assets/spinkick_tables.npz is absent (standalone CI / offline).
inline void evalProceduralSpinKick(float phaseSec, CpuPoses& out)
{
	float s[kStateDim] = {};
	const float period = 1.28f;
	const float u = std::fmod(phaseSec, period) / period;
	const float w = 2.f * kPi * u;
	const float kick = std::pow(std::max(0.f, std::sin(kPi * u)), 1.6f);
	const float hop = 0.24f * std::pow(std::max(0.f, std::sin(kPi * std::clamp((u - 0.15f) / 0.7f, 0.f, 1.f))), 1.4f);

	s[0] = 0.f;
	s[1] = 0.f;
	s[2] = 0.86f + hop;
	const Q4 rq = qmul(qfromAxisAngle({0.f, 0.f, 1.f}, w), qfromAxisAngle({0.f, 1.f, 0.f}, -0.22f * kick));
	s[4] = rq.w; s[5] = rq.x; s[6] = rq.y; s[7] = rq.z;
	const Q4 aq = qfromAxisAngle({0.f, 1.f, 0.f}, 0.18f * kick);
	s[16] = aq.w; s[17] = aq.x; s[18] = aq.y; s[19] = aq.z;

	auto setLane = [&](int k, Q4 q1, float th, Q4 q3) {
		float* l = s + 24 + 16 * k;
		l[0] = q1.w; l[1] = q1.x; l[2] = q1.y; l[3] = q1.z;
		l[7] = th;
		l[8] = q3.w; l[9] = q3.x; l[10] = q3.y; l[11] = q3.z;
	};
	// Right leg (kicking high), left leg (planted / tucked), right arm & left arm (guard)
	setLane(0, qfromAxisAngle({0.f, 1.f, 0.f}, -1.55f * kick), 0.35f + 0.85f * (1.f - kick), {1, 0, 0, 0});
	setLane(1, qfromAxisAngle({0.f, 1.f, 0.f}, 0.25f * kick), 0.45f + 0.55f * hop * 3.f, {1, 0, 0, 0});
	setLane(2, qfromAxisAngle({1.f, 0.f, 0.f}, 0.65f + 0.45f * kick), 1.45f, {1, 0, 0, 0});
	setLane(3, qfromAxisAngle({1.f, 0.f, 0.f}, -0.75f - 0.35f * kick), -1.35f, {1, 0, 0, 0});
	evalStateToPoses(s, {0.f, 0.f, 0.f}, out);
}

// ---------------- Dynamic CUDA loader for MMP_MimicKit/build/libmimic.so ----------------

#if !defined(_WIN32) && !defined(__EMSCRIPTEN__) && !defined(B4_CPU)

struct MimicPpoConfigAbi
{
	int num_envs, num_steps_per_env, obs_actor_dim, obs_critic_dim, act_dim;
	int num_actor_hidden, actor_hidden[7], num_critic_hidden, critic_hidden[7];
	int epochs, minibatches, clipped_value, adaptive_lr, tf32, gemm_api, streams, epi, bf16, obs_norm_mode, std_mode;
	float clip_param, gamma, lam, value_loss_coef, entropy_coef, learning_rate, max_grad_norm, desired_kl;
	float std_min, std_max, obs_clip, min_lr, max_lr;
};

struct MimicPpoCurriculumAbi
{
	int imitation_mode;
	const float* labels;
	int labels_stride;
	int critic_warmup_iters;
	int lr_decay_iters;
	float critic_lr;
	float bounds_coef;
	int ordered_minibatches;
	double* value_moments;
};

struct MimicRewardCfgAbi
{
	float w_pose, w_vel, w_root, w_rootv, w_key;
	float s_pose, s_vel, s_root, s_rootv, s_key;
	float rot, angvel, w_torque, max_dist, fall;
};

struct MimicBodyAbi
{
	float pos[4], quat[4], vel[4], ang[4];
	int collidable;
	float inv_mass, restitution, friction;
};
static_assert(sizeof(MimicBodyAbi) == 80, "MimicBodyAbi must match b4_cuRigidBodyData");

struct MimicNoteAbi
{
	float focus[3], error, grabbed[3], force, pick, restarts;
	int world, part, frame, pad[3];
};

struct MimicLib
{
	void* dl = nullptr;
	void* (*mt_create)(const MimicPpoConfigAbi*, const float*, const float*, const float*, const float*, int, int,
					   const float*, unsigned, const MimicRewardCfgAbi*) = nullptr;
	void* (*mt_ppo)(void*) = nullptr;
	const void* (*mt_env)(void*) = nullptr;
	void* (*mt_stream)(void*) = nullptr;
	int (*mt_reset)(void*, unsigned, int, int) = nullptr;
	int (*mt_capture)(void*, int, int, int) = nullptr;
	int (*mt_run)(void*, int, int) = nullptr;
	int (*mt_sync)(void*) = nullptr;
	int (*mmp_ppo_num_params)(void*) = nullptr;
	int (*mmp_ppo_layout)(void*, long long*) = nullptr;
	int (*mmp_ppo_set_params)(void*, const float*) = nullptr;
	int (*mmp_ppo_set_curriculum)(void*, const MimicPpoCurriculumAbi*) = nullptr;
	int (*mmp_ppo_set_norm)(void*, const float*, const double*) = nullptr;
	void* (*mv_create)(const void*, void*, int, int, float, int) = nullptr;
	void (*mv_destroy)(void*) = nullptr;
	const void* (*mv_bodies)(void*) = nullptr;
	const float* (*mv_note)(void*) = nullptr;
	int (*mv_focus)(void*) = nullptr;
	int (*mv_start)(void*) = nullptr;
	int (*mv_control)(void*, int, const float*, float, float, float) = nullptr;
	int (*mv_draw)(void*, float, int, int, int) = nullptr;
	float (*mv_pick)(void*, const float*, const float*) = nullptr;
	void (*mv_release)(void*) = nullptr;

	bool load(const std::string& soPath)
	{
		if (dl) return true;
		dl = dlopen(soPath.c_str(), RTLD_NOW | RTLD_LOCAL);
		if (!dl) return false;
		auto sym = [&](auto& fn, const char* name) {
			fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(dlsym(dl, name));
			return fn != nullptr;
		};
		return sym(mt_create, "mt_create") && sym(mt_ppo, "mt_ppo") && sym(mt_env, "mt_env") &&
			   sym(mt_stream, "mt_stream") && sym(mt_reset, "mt_reset") && sym(mt_capture, "mt_capture") &&
			   sym(mt_run, "mt_run") && sym(mt_sync, "mt_sync") && sym(mmp_ppo_num_params, "mmp_ppo_num_params") &&
			   sym(mmp_ppo_layout, "mmp_ppo_layout") && sym(mmp_ppo_set_params, "mmp_ppo_set_params") &&
			   sym(mmp_ppo_set_curriculum, "mmp_ppo_set_curriculum") && sym(mmp_ppo_set_norm, "mmp_ppo_set_norm") &&
			   sym(mv_create, "mv_create") && sym(mv_destroy, "mv_destroy") && sym(mv_bodies, "mv_bodies") &&
			   sym(mv_note, "mv_note") && sym(mv_focus, "mv_focus") && sym(mv_start, "mv_start") &&
			   sym(mv_control, "mv_control") && sym(mv_draw, "mv_draw") && sym(mv_pick, "mv_pick") &&
			   sym(mv_release, "mv_release");
	}
};

struct MimicLiveSession
{
	MimicLib* lib = nullptr;
	void* trainer = nullptr;
	void* view = nullptr;
	void* stream = nullptr;
	const void* bodies = nullptr;
	const MimicNoteAbi* note = nullptr;
	int graph = -1;
	int side = 1;
	int k = 1;
	int focus = 0;
	int frame = 0;
	int held = -1;
	float target[3] = {0.f, 0.f, 0.f};
	V3 meanVel{0.f, 0.f, 0.f};
	int cudaDevice = 0;

	void start(unsigned seed = 12345u)
	{
		cudaSetDevice(cudaDevice);
		lib->mt_reset(trainer, seed, 0, 1);
		lib->mv_start(view);
		frame = 0;
		held = -1;
		target[0] = target[1] = target[2] = 0.f;
	}

	void step(float force = 1500.f, float rate = 15.f, float top = 7.f)
	{
		cudaSetDevice(cudaDevice);
		lib->mv_control(view, held, target, force, rate, top);
		lib->mt_run(trainer, graph, 1);
	}

	void draw(float u, bool sticks, int stepped)
	{
		cudaSetDevice(cudaDevice);
		++frame;
		lib->mv_draw(view, u, sticks ? 1 : 0, frame, stepped);
	}

	float pick(Vec3 ro, Vec3 rd)
	{
		cudaSetDevice(cudaDevice);
		const float len = std::sqrt(rd.x * rd.x + rd.y * rd.y + rd.z * rd.z);
		if (len < 1e-8f) return -1.f;
		const float o[3] = {ro.x, ro.y, ro.z};
		const float d[3] = {rd.x / len, rd.y / len, rd.z / len};
		const float t = lib->mv_pick(view, o, d);
		if (t > 0.f)
		{
			held = note->world;
			target[0] = o[0] + t * d[0];
			target[1] = o[1] + t * d[1];
			target[2] = o[2] + t * d[2];
			return t;
		}
		held = -1;
		return -1.f;
	}

	void drag(Vec3 ro, Vec3 rd, float hitDist)
	{
		if (held < 0) return;
		const float len = std::sqrt(rd.x * rd.x + rd.y * rd.y + rd.z * rd.z);
		if (len < 1e-8f) return;
		target[0] = ro.x + hitDist * (rd.x / len);
		target[1] = ro.y + hitDist * (rd.y / len);
		target[2] = ro.z + hitDist * (rd.z / len);
	}

	void release()
	{
		held = -1;
		cudaSetDevice(cudaDevice);
		lib->mv_release(view);
	}
};

// Process-wide cache keyed by (root, side), identical to example_browser.py's LIVE dict
// so restarts and example switches are instant without re-tuning CUTLASS or leaking GPU trainers.
MimicLiveSession* getOrCreateLiveSession(const std::string& root, int side)
{
	static MimicLib sLib;
	static std::map<std::pair<std::string, int>, std::unique_ptr<MimicLiveSession>> sCache;
	const auto key = std::make_pair(root, side);
	auto it = sCache.find(key);
	if (it != sCache.end()) return it->second.get();

	const std::string soPath = root + "/build/libmimic.so";
	const std::string tabPath = root + "/assets/spinkick_tables.npz";
	const std::string polPath = root + "/runs/p_full.npz";
	if (!sLib.load(soPath)) return nullptr;

	std::map<std::string, NpyArray> tab, pol;
	if (!loadNpzStored(tabPath, tab) || !loadNpzStored(polPath, pol)) return nullptr;
	if (!tab.count("state") || !tab.count("ref") || !tab.count("pos") || !tab.count("tar") || !tab.count("nbin") ||
		!tab.count("nsub") || !tab.count("delta"))
		return nullptr;
	if (!pol.count("norm") || !pol.count("count") || !pol.count("a0W") || !pol.count("c0W")) return nullptr;

	// Select the exact CUDA device driving the OpenGL context so CUDA-GL zero-copy interop always works!
	int cudaDev = 0;
	unsigned int glCount = 0;
	int glDevs[4] = {0};
	if (cudaGLGetDevices(&glCount, glDevs, 4, cudaGLDeviceListCurrentFrame) == cudaSuccess && glCount > 0)
	{
		cudaDev = glDevs[0];
	}
	else
	{
		cudaGetLastError();
	}
	cudaSetDevice(cudaDev);

	// Discover actor / critic hidden widths from checkpoint weights
	std::vector<std::pair<const NpyArray*, const NpyArray*>> actorLayers, criticLayers;
	for (int i = 0; i < 8; ++i)
	{
		const std::string wk = "a" + std::to_string(i) + "W";
		const std::string bk = "a" + std::to_string(i) + "b";
		if (pol.count(wk) && pol.count(bk)) actorLayers.push_back({&pol[wk], &pol[bk]});
		const std::string cwk = "c" + std::to_string(i) + "W";
		const std::string cbk = "c" + std::to_string(i) + "b";
		if (pol.count(cwk) && pol.count(cbk)) criticLayers.push_back({&pol[cwk], &pol[cbk]});
	}
	if (actorLayers.size() < 2 || criticLayers.size() < 2) return nullptr;

	const int k = side * side;
	MimicPpoConfigAbi cfg{};
	cfg.num_envs = std::max(256, k);
	cfg.num_steps_per_env = 1;
	cfg.obs_actor_dim = kObsDim;
	cfg.obs_critic_dim = 0;
	cfg.act_dim = kActDim;
	cfg.num_actor_hidden = int(actorLayers.size()) - 1;
	for (int i = 0; i < cfg.num_actor_hidden && i < 7; ++i)
		cfg.actor_hidden[i] = int(actorLayers[size_t(i)].first->shape.back());
	cfg.num_critic_hidden = int(criticLayers.size()) - 1;
	for (int i = 0; i < cfg.num_critic_hidden && i < 7; ++i)
		cfg.critic_hidden[i] = int(criticLayers[size_t(i)].first->shape.back());
	cfg.epochs = 1;
	cfg.minibatches = 1;
	cfg.clipped_value = 0;
	cfg.adaptive_lr = 0;
	cfg.tf32 = 1;
	cfg.gemm_api = 3;
	cfg.streams = 3;
	cfg.epi = 1;
	cfg.bf16 = 1;
	cfg.obs_norm_mode = 1;
	cfg.std_mode = 0;
	cfg.clip_param = 0.2f;
	cfg.gamma = 0.99f;
	cfg.lam = 0.95f;
	cfg.value_loss_coef = 1.0f;
	cfg.entropy_coef = 0.0f;
	cfg.learning_rate = 3e-4f;
	cfg.max_grad_norm = 1.0f;
	cfg.desired_kl = 0.01f;
	cfg.std_min = 0.05f;
	cfg.std_max = 0.05f * 1.00001f;
	cfg.obs_clip = 10.0f;
	cfg.min_lr = 1e-5f;
	cfg.max_lr = 1e-3f;

	// Exact MimicKit reward with max_dist=1e9, fall=0 (matches example_browser.py)
	const MimicRewardCfgAbi rew{0.5f, 0.1f, 0.15f, 0.1f, 0.15f, 0.25f, 0.01f, 5.0f,
								1.0f, 10.0f, 0.1f, 0.1f, 0.0f, 1e9f, 0.0f};
	const int nbin = tab["nbin"].asScalarInt();
	const int nsub = tab["nsub"].asScalarInt();
	const float* delta = tab["delta"].f32();

	void* trainer = sLib.mt_create(&cfg, tab["state"].f32(), tab["ref"].f32(), tab["pos"].f32(), tab["tar"].f32(), nbin,
								   nsub, delta, 1u, &rew);
	if (!trainer) return nullptr;

	void* ppo = sLib.mt_ppo(trainer);
	MimicPpoCurriculumAbi cur{};
	cur.labels_stride = 32;
	cur.bounds_coef = 10.0f;
	cur.ordered_minibatches = 2;
	if (!sLib.mmp_ppo_set_curriculum(ppo, &cur)) return nullptr;

	// Pack actor & critic weights according to mmp_ppo_layout
	const int nParams = sLib.mmp_ppo_num_params(ppo);
	long long offsets[32] = {};
	const int nOff = sLib.mmp_ppo_layout(ppo, offsets);
	if (nParams <= 0 || nOff < 2 * int(actorLayers.size() + criticLayers.size())) return nullptr;
	std::vector<float> flat(static_cast<size_t>(nParams), 0.f);
	int q = 0;
	auto packNet = [&](const auto& layers) {
		for (const auto& [wArr, bArr] : layers)
		{
			const size_t wc = wArr->count();
			const size_t bc = bArr->count();
			if (offsets[q] + static_cast<long long>(wc) <= nParams)
				std::memcpy(flat.data() + offsets[q], wArr->f32(), wc * sizeof(float));
			if (offsets[q + 1] + static_cast<long long>(bc) <= nParams)
				std::memcpy(flat.data() + offsets[q + 1], bArr->f32(), bc * sizeof(float));
			q += 2;
		}
	};
	packNet(actorLayers);
	packNet(criticLayers);
	if (!sLib.mmp_ppo_set_params(ppo, flat.data())) return nullptr;

	const double normCount = pol["count"].asScalarDouble();
	if (!sLib.mmp_ppo_set_norm(ppo, pol["norm"].f32(), &normCount)) return nullptr;
	if (sLib.mt_reset(trainer, 1u, 1, 0) != 0) return nullptr;

	// Capture deterministic eval step graph with full contact model (kind=1, lod=3, iters=1)
	const int graph = sLib.mt_capture(trainer, 1, 3, 1);
	if (graph < 0) return nullptr;

	void* stream = sLib.mt_stream(trainer);
	void* view = sLib.mv_create(sLib.mt_env(trainer), stream, k, side, kSpacing, 1);
	if (!view) return nullptr;

	auto sess = std::make_unique<MimicLiveSession>();
	sess->lib = &sLib;
	sess->trainer = trainer;
	sess->view = view;
	sess->stream = stream;
	sess->bodies = sLib.mv_bodies(view);
	sess->note = reinterpret_cast<const MimicNoteAbi*>(sLib.mv_note(view));
	sess->graph = graph;
	sess->side = side;
	sess->k = k;
	sess->focus = sLib.mv_focus(view);
	sess->cudaDevice = cudaDev;
	const float speedScale = float(30 * 2 * nsub) / float(std::max(1, nbin));
	sess->meanVel = {delta[0] * speedScale, delta[1] * speedScale, 0.f};

	MimicLiveSession* ptr = sess.get();
	sCache.emplace(key, std::move(sess));
	return ptr;
}
#endif

// ---------------- Cross-platform CPU physics + policy cache ----------------

struct CpuModelData
{
	std::vector<float> states;  // [nbin * 88]
	std::vector<float> tar;     // [nbin * 108]
	int nbin = 0;
	int stride = 128;
	float delta[2] = {0.f, 0.f};
	mimic_cpu::ActorPolicy actor;
	bool loaded = false;
	bool hasPolicy = false;
};

struct CpuWorldState
{
	float state[kStateDim] = {};
	float prevState[kStateDim] = {};
	float offX = 0.f;
	float offY = 0.f;
	float err = 0.f;
	float badSteps = 0.f;
	CpuPoses lastPoses{};
};

const CpuModelData& loadCpuModelCached(const std::string& root)
{
	static std::string sLoadedRoot;
	static CpuModelData sData;
	if (sData.loaded && sData.hasPolicy && sLoadedRoot == root) return sData;
	sData = CpuModelData{};
	sLoadedRoot = root;
	if (root.empty()) return sData;
	std::map<std::string, NpyArray> tab;
	if (!loadNpzStored(root + "/assets/spinkick_tables.npz", tab)) return sData;
	if (!tab.count("state") || !tab.count("tar") || !tab.count("nbin") || !tab.count("nsub") || !tab.count("delta"))
		return sData;
	const int nbin = tab["nbin"].asScalarInt();
	const int nsub = tab["nsub"].asScalarInt();
	if (nbin <= 0 || tab["state"].count() < size_t(nbin) * kStateDim || tab["tar"].count() < size_t(nbin) * 108u)
		return sData;
	sData.nbin = nbin;
	sData.stride = std::max(1, 2 * nsub);
	sData.delta[0] = tab["delta"].f32()[0];
	sData.delta[1] = tab["delta"].f32()[1];
	sData.states.assign(tab["state"].f32(), tab["state"].f32() + size_t(nbin) * kStateDim);
	sData.tar.assign(tab["tar"].f32(), tab["tar"].f32() + size_t(nbin) * 108u);
	sData.loaded = true;

	std::map<std::string, NpyArray> pol;
	const bool polOk = loadNpzStored(root + "/assets/spinkick_policy.npz", pol) ||
					   loadNpzStored(root + "/runs/p_full.npz", pol);
	if (polOk && pol.count("norm") && pol["norm"].count() >= size_t(3 * mimic_cpu::kObs))
	{
		const float* nrm = pol["norm"].f32();
		sData.actor.mean.assign(nrm, nrm + mimic_cpu::kObs);
		sData.actor.stdv.assign(nrm + 2 * mimic_cpu::kObs, nrm + 3 * mimic_cpu::kObs);
		for (int i = 0; i < 8; ++i)
		{
			const std::string wk = "a" + std::to_string(i) + "W";
			const std::string bk = "a" + std::to_string(i) + "b";
			if (!pol.count(wk) || !pol.count(bk)) break;
			const auto& wArr = pol[wk];
			const auto& bArr = pol[bk];
			if (wArr.shape.size() < 2) break;
			mimic_cpu::ActorPolicy::Layer L;
			L.inDim = int(wArr.shape[0]);
			L.outDim = int(wArr.shape[1]);
			if (wArr.count() < size_t(L.inDim) * size_t(L.outDim) || bArr.count() < size_t(L.outDim)) break;
			L.W.assign(wArr.f32(), wArr.f32() + size_t(L.inDim) * size_t(L.outDim));
			L.b.assign(bArr.f32(), bArr.f32() + size_t(L.outDim));
			sData.actor.layers.push_back(std::move(L));
		}
		sData.hasPolicy = sData.actor.valid();
	}
	return sData;
}

// ---------------- Main Example Browser sample ----------------

class MimicKitDeepMimicSample : public Example
{
public:
	void defineParams(ParamList& p) override
	{
		p.addCombo("Humanoids",
				   {"1 x 1", "2 x 2", "4 x 4", "8 x 8", "16 x 16", "32 x 32", "64 x 64", "128 x 128", "256 x 256"}, 0,
				   true, "All of them are simulated and path traced (1 x 1 matches side_by_side.mp4)");
		p.addBool("Reference motion", true, true,
				  "The clip the policy is rewarded for following, as white stick figures");
		p.addBool("Follow", true, false, "The camera goes along with the motion; orbit and zoom freely");
		p.addFloat("Speed", 1.0f, 0.1f, 2.0f, false, "Playback speed (the physics stays at 240 Hz)");
		p.addFloat("Drag force", 1500.0f, 100.0f, 4000.0f, false,
				   "The most the right mouse button pulls with, in newtons (a humanoid weighs 490 N)");
		p.addButton("Start over", "A new episode");
	}

	void setup(ExampleContext& ctx) override
	{
		m_side = kGridChoices[std::clamp(ctx.params->getInt("Humanoids", 0), 0, 8)];
		if (ctx.offline) m_side = 1;
#ifdef B4_CPU
		m_side = std::min(m_side, 8);
#endif
		m_k = m_side * m_side;
		m_sticks = ctx.params->getBool("Reference motion", true);
		m_use3dRods = m_sticks && (m_side >= 8);
		m_acc = 0.f;
		m_steps = 0;
		m_lastZeroCopy = false;
		m_boneLens = boneLengths();
		m_rootDir = findMimicKitRoot(ctx);
		m_waitingForAssets = false;

		// Match example_browser.py vsync
		ctx.setVsync(true);

		if (m_rootDir.empty() && !ctx.offline)
		{
			m_gpuActive = false;
			m_waitingForAssets = true;
			ctx.scene->setBackgroundColor(0.08f, 0.09f, 0.11f);
			ctx.bodyCount = 0;
			m_assetFetcher.startDownload(
				{"deepmimic/assets/spinkick_tables.npz", "deepmimic/assets/spinkick_policy.npz"}, false, ctx.dataDir,
				ctx.assetsDir, false);
			ctx.statusText = "MimicKit DeepMimic: downloading policy & motion tables (10.4 MB)...";
			return;
		}

		// Try native CUDA libmimic.so session (skipped only in headless offline CTest or CPU builds)
		m_gpuActive = false;
#if !defined(_WIN32) && !defined(__EMSCRIPTEN__) && !defined(B4_CPU)
		m_live = nullptr;
		if (!ctx.offline && !m_rootDir.empty())
		{
			m_live = getOrCreateLiveSession(m_rootDir, m_side);
			if (m_live) m_gpuActive = true;
		}
#endif
		m_cpuHeldWorld = -1;
		m_cpuHeldPart = -1;
		m_cpuMeanErr = 0.f;
		if (!m_gpuActive)
		{
			// Cap CPU simulation grid at 8x8 (64 live 240 Hz humanoids + [1024,512] RL policy)
			if (m_side > 8)
			{
				m_side = 8;
				m_k = m_side * m_side;
				m_use3dRods = m_sticks && (m_side >= 8);
			}
			m_cpuData = &loadCpuModelCached(m_rootDir);
			m_cpuWorlds.clear();
			m_cpuWorlds.resize(size_t(m_k));
			m_cpuPhases.resize(size_t(m_k), 0);
			m_cpuOffX.resize(size_t(m_k), 0.f);
			m_cpuOffY.resize(size_t(m_k), 0.f);
			m_focus = (m_side / 2) * m_side + (m_side / 2);
			for (int w = 0; w < m_k; ++w)
			{
				const float gx = (float(w % m_side) - 0.5f * float(m_side - 1)) * kSpacing;
				const float gy = (float(w / m_side) - 0.5f * float(m_side - 1)) * kSpacing;
				if (m_cpuData && m_cpuData->loaded)
				{
					const int ph = (w == m_focus) ? 0 : int((size_t(w) * 997u) % size_t(m_cpuData->nbin));
					auto& cw = m_cpuWorlds[size_t(w)];
					std::memcpy(cw.state, m_cpuData->states.data() + size_t(ph) * kStateDim, sizeof(cw.state));
					mimic_cpu::Trunk t;
					mimic_cpu::Limb l[4];
					mimic_cpu::Meta m;
					mimic_cpu::loadState(cw.state, t, l, m);
					m = {ph, 0, 0, w};
					mimic_cpu::storeState(cw.state, t, l, m);
					std::memcpy(cw.prevState, cw.state, sizeof(cw.state));
					const float frac = float(ph) / float(m_cpuData->nbin);
					cw.offX = gx - frac * m_cpuData->delta[0];
					cw.offY = gy - frac * m_cpuData->delta[1];
					cw.err = 0.f;
					cw.badSteps = 0.f;
				}
				else
				{
					m_cpuPhases[size_t(w)] = (w == m_focus) ? 0 : (w * 7);
					m_cpuOffX[size_t(w)] = gx;
					m_cpuOffY[size_t(w)] = gy;
				}
			}
		}

		// Register the 13 polished-metal humanoid part meshes (exact humanoid_newton.mjb geometry)
		auto& scene = *ctx.scene;
		m_boundCount = m_k * (kParts + (m_use3dRods ? kBones : 0));
		scene.reserveInstances(m_boundCount + 2);

		std::array<int, kParts> partShapes{};
		for (int p = 0; p < kParts; ++p)
		{
			std::vector<float> verts9;
			std::vector<int> idx;
			for (const auto& g : kHumanGeoms)
			{
				if (g.part != p) continue;
				if (g.type == 6)
					appendBeveledBox(verts9, idx, g.size, g.pos, g.quat, 0.008f, 4);
				else
					appendSphereOrCapsule(verts9, idx, g.size.x, (g.type == 3) ? g.size.y : 0.f, g.pos, g.quat, 28, 12);
			}
			partShapes[size_t(p)] = scene.registerMesh(verts9.data(), int(verts9.size() / 9), idx.data(), int(idx.size()));
			scene.setShapeMaterial(partShapes[size_t(p)], MaterialType::Metal, 0.10f);
		}

		// Body slots are [part or bone][world], identical to mimic_view.cu so GPU VBO copy is 1:1
		m_partInst.resize(size_t(m_k) * kParts);
		int slot = 0;
		for (int p = 0; p < kParts; ++p)
		{
			for (int w = 0; w < m_k; ++w)
			{
				const int inst = scene.addInstance(partShapes[size_t(p)], Vec3(0.f, 0.f, 0.f), Quat(), kMetalColor,
												   Vec3(1.f, 1.f, 1.f));
				m_partInst[size_t(p) * size_t(m_k) + size_t(w)] = inst;
				scene.bindBodyInstance(slot++, inst);
			}
		}
		m_rodInst.clear();
		if (m_use3dRods)
		{
			const int rodShape = registerRodMesh(scene, 0.009f, 8);
			m_rodInst.resize(size_t(m_k) * kBones);
			for (int b = 0; b < kBones; ++b)
			{
				const Vec3 sc(1.f, 1.f, m_boneLens[size_t(b)]);
				for (int w = 0; w < m_k; ++w)
				{
					const int inst = scene.addInstance(rodShape, Vec3(0.f, 0.f, 0.f), Quat(), kWhiteColor, sc);
					m_rodInst[size_t(b) * size_t(m_k) + size_t(w)] = inst;
					scene.bindBodyInstance(slot++, inst);
				}
			}
		}

		// Glossy Microduck light-blue marble floor (exact match to side_by_side.mp4 & example_browser.py)
		const float extent = kSpacing * float(m_side);
		const float floorHalf = std::max(200.f, 8.f * std::ceil((0.5f * extent + 300.f) / 8.f));
		scene.addMarbleFloor(floorHalf, 4.0f, 0.5f, 2);
		scene.setBackgroundColor(0.74f, 0.83f, 0.93f);

		// Compute center & initial pose
		const float cxy = (float(m_side / 2) - 0.5f * float(m_side - 1)) * kSpacing;
		m_center = {cxy, cxy, 1.0f};
		m_meanVel = {0.f, 0.f, 0.f};

#if !defined(_WIN32) && !defined(__EMSCRIPTEN__) && !defined(B4_CPU)
		if (m_gpuActive && m_live)
		{
			m_live->start(12345u);
			m_live->step(1500.f);
			m_live->draw(0.f, m_sticks, 1);
			m_live->lib->mt_sync(m_live->trainer);
			m_focus = m_live->focus;
			m_meanVel = m_live->meanVel;
			syncFromGpu(scene);
		}
#endif
		if (!m_gpuActive)
		{
			if (m_cpuData && m_cpuData->loaded)
			{
				const float speedScale = float(30 * m_cpuData->stride) / float(m_cpuData->nbin);
				m_meanVel = {m_cpuData->delta[0] * speedScale, m_cpuData->delta[1] * speedScale, 0.f};
				if (m_cpuData->hasPolicy) stepCpuWorlds(1500.f);
			}
			syncFromCpu(scene, 0.f);
		}

		// Exact camera framing of side_by_side.mp4 for 1x1 (eye = at + (-3.5, -3.5, 1.0), 45 deg vertical FOV)
		m_camTarget = computeEyeTarget();
		const float dist = (m_side == 1) ? 5.05f : (3.6f + 4.8f * std::sqrt(float(std::min(m_side, 16))));
		const float pitch = (m_side == 1) ? -11.42f : ((m_side < 4) ? -14.f : -20.f);
		scene.setCamera(Vec3(m_camTarget.x, m_camTarget.y, m_camTarget.z), dist, -45.f, pitch, 2, 0.05f,
						std::max(500.f, 3.f * extent));
		scene.setCameraFov(45.f);
		scene.setShadowMapWorldSize(std::min(8.f + 3.f * float(m_side), 100.f));

		ctx.bodyCount = 15 * m_k;
		updateStatus(ctx);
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
		auto& p = *ctx.params;
		if (p.consumeButton("Start over") || m_steps > 30 * 480)
		{
			ctx.requestRestart = true;
			return;
		}
		const float clampedDt = std::min(dt, 0.1f);
		m_acc += clampedDt * p.getFloat("Speed", 1.0f) * kControlHz;
		int n = 0;
		const float dragForce = p.getFloat("Drag force", 1500.f);

#if !defined(_WIN32) && !defined(__EMSCRIPTEN__) && !defined(B4_CPU)
		if (m_gpuActive && m_live)
		{
			while (m_acc >= 1.f)
			{
				m_acc -= 1.f;
				++m_steps;
				++n;
				m_live->step(dragForce);
			}
			m_live->draw(m_acc, m_sticks, n);
			syncFromGpu(*ctx.scene);
			if (m_live->held >= 0)
			{
				ctx.scene->drawLine(Vec3(m_live->note->grabbed[0], m_live->note->grabbed[1], m_live->note->grabbed[2]),
									Vec3(m_live->target[0], m_live->target[1], m_live->target[2]),
									Vec3(0.95f, 0.15f, 0.10f), 3.0f);
			}
			else if (p.getBool("Follow", true))
			{
				const V3 eye = computeEyeTarget();
				const float k = 1.f - std::exp(-8.f * clampedDt);
				const V3 d = k * (eye - m_camTarget);
				m_camTarget = m_camTarget + d;
				ctx.scene->shiftCameraTarget(Vec3(d.x, d.y, d.z));
			}
		}
#endif
		if (!m_gpuActive)
		{
			while (m_acc >= 1.f)
			{
				m_acc -= 1.f;
				++m_steps;
				++n;
				if (m_cpuData && m_cpuData->hasPolicy) stepCpuWorlds(dragForce);
			}
			syncFromCpu(*ctx.scene, m_acc);
			if (m_cpuHeldWorld >= 0 && m_cpuHeldWorld < int(m_cpuWorlds.size()))
			{
				const auto& cw = m_cpuWorlds[size_t(m_cpuHeldWorld)];
				const V3 p = cw.lastPoses.p[m_cpuHeldPart] +
							 qrot(cw.lastPoses.q[m_cpuHeldPart],
								  {m_cpuHeldLocal[0], m_cpuHeldLocal[1], m_cpuHeldLocal[2]});
				ctx.scene->drawLine(Vec3(p.x, p.y, p.z),
									Vec3(m_cpuHeldTarget[0], m_cpuHeldTarget[1], m_cpuHeldTarget[2]),
									Vec3(0.95f, 0.15f, 0.10f), 3.0f);
			}
			else if (p.getBool("Follow", true))
			{
				const V3 eye = computeEyeTarget();
				const float k = 1.f - std::exp(-8.f * clampedDt);
				const V3 d = k * (eye - m_camTarget);
				m_camTarget = m_camTarget + d;
				ctx.scene->shiftCameraTarget(Vec3(d.x, d.y, d.z));
			}
		}

		ctx.bodyCount = 15 * m_k;
		updateStatus(ctx);
	}

	void drawOverlay(ExampleContext& ctx) override
	{
		if (!m_waitingForAssets) return;
		drawAssetDownloadCard(
			ctx, m_assetFetcher, "MimicKit DeepMimic",
			"Spin-kick [1024, 512] RL actor policy & motion tables (~10.4 MB)", [&]() {
				m_assetFetcher.startDownload(
					{"deepmimic/assets/spinkick_tables.npz", "deepmimic/assets/spinkick_policy.npz"}, false,
					ctx.dataDir, ctx.assetsDir, false);
			});
	}

	void drawGui(ExampleContext& ctx) override
	{
		if (m_waitingForAssets)
		{
			drawAssetDownloadSidebar(ctx, m_assetFetcher, [&]() {
				m_assetFetcher.startDownload(
					{"deepmimic/assets/spinkick_tables.npz", "deepmimic/assets/spinkick_policy.npz"}, false,
					ctx.dataDir, ctx.assetsDir, false);
			});
			return;
		}
		ImGui::Spacing();
		ImGui::Separator();
		if (m_gpuActive)
		{
			ImGui::TextColored(ImVec4(0.32f, 0.88f, 0.56f, 1.0f), "Live CUDA PPO [1024, 512] | 240 Hz");
#if !defined(_WIN32) && !defined(__EMSCRIPTEN__) && !defined(B4_CPU)
			if (m_live)
				ImGui::Text("Tracking error: %.1f cm | Sync: %s", 100.f * m_live->note->error,
							m_lastZeroCopy ? "Zero-copy VBO" : "GPU->CPU");
#endif
		}
		else if (m_cpuData && m_cpuData->hasPolicy)
		{
			ImGui::TextColored(ImVec4(0.32f, 0.88f, 0.56f, 1.0f), "Cross-Platform Policy [1024, 512] | 240 Hz");
			ImGui::Text("Tracking error: %.1f cm", 100.f * m_cpuMeanErr);
		}
		else
		{
			ImGui::Text("Offline Standalone Fallback");
		}
		ImGui::TextDisabled("White stick figure: reference pose");
		ImGui::TextDisabled("Right-drag any body part to pull.");
	}

	void teardown(ExampleContext& ctx) override
	{
		m_assetFetcher.cancel();
		if (ctx.scene) ctx.scene->clearOverlaySticks();
#if !defined(_WIN32) && !defined(__EMSCRIPTEN__) && !defined(B4_CPU)
		if (m_gpuActive && m_live) m_live->release();
		if (m_bonesEvent)
		{
			cudaEventDestroy(m_bonesEvent);
			m_bonesEvent = nullptr;
		}
		if (m_pinnedBones)
		{
			cudaFreeHost(m_pinnedBones);
			m_pinnedBones = nullptr;
			m_pinnedBonesCap = 0;
		}
		m_live = nullptr;
#endif
		m_gpuActive = false;
	}

	bool onPick(ExampleContext&, Vec3 ro, Vec3 rd, float& hitDist) override
	{
		if (m_waitingForAssets) return false;
#if !defined(_WIN32) && !defined(__EMSCRIPTEN__) && !defined(B4_CPU)
		if (m_gpuActive && m_live)
		{
			const float t = m_live->pick(ro, rd);
			if (t > 0.f)
			{
				hitDist = t;
				return true;
			}
			return false;
		}
#endif
		if (!m_gpuActive && m_cpuData && m_cpuData->hasPolicy && !m_cpuWorlds.empty())
		{
			const float len = std::sqrt(rd.x * rd.x + rd.y * rd.y + rd.z * rd.z);
			if (len < 1e-8f) return false;
			const mimic_cpu::V3 rO{ro.x, ro.y, ro.z};
			const mimic_cpu::V3 rD{rd.x / len, rd.y / len, rd.z / len};
			float bestT = 1e30f;
			int bestW = -1, bestP = -1;
			for (int w = 0; w < int(m_cpuWorlds.size()); ++w)
			{
				const auto& lp = m_cpuWorlds[size_t(w)].lastPoses;
				for (int p = 0; p < kParts; ++p)
				{
					const mimic_cpu::V3 pp{lp.p[p].x, lp.p[p].y, lp.p[p].z};
					const mimic_cpu::Q4 pq{lp.q[p].w, lp.q[p].x, lp.q[p].y, lp.q[p].z};
					const float t = mimic_cpu::rayHitPart(pp, pq, p, rO, rD);
					if (t > 0.f && t < bestT)
					{
						bestT = t;
						bestW = w;
						bestP = p;
					}
				}
			}
			if (bestW >= 0)
			{
				const auto& lp = m_cpuWorlds[size_t(bestW)].lastPoses;
				const V3 hitPt{ro.x + bestT * rD.x, ro.y + bestT * rD.y, ro.z + bestT * rD.z};
				const Q4 qInv{lp.q[bestP].w, -lp.q[bestP].x, -lp.q[bestP].y, -lp.q[bestP].z};
				const V3 loc = qrot(qInv, hitPt - lp.p[bestP]);
				m_cpuHeldWorld = bestW;
				m_cpuHeldPart = bestP;
				m_cpuHeldLocal[0] = loc.x;
				m_cpuHeldLocal[1] = loc.y;
				m_cpuHeldLocal[2] = loc.z;
				m_cpuHeldTarget[0] = hitPt.x;
				m_cpuHeldTarget[1] = hitPt.y;
				m_cpuHeldTarget[2] = hitPt.z;
				hitDist = bestT;
				return true;
			}
		}
		return false;
	}

	void onDrag(ExampleContext&, Vec3 ro, Vec3 rd, float hitDist) override
	{
#if !defined(_WIN32) && !defined(__EMSCRIPTEN__) && !defined(B4_CPU)
		if (m_gpuActive && m_live)
		{
			m_live->drag(ro, rd, hitDist);
			return;
		}
#endif
		if (!m_gpuActive && m_cpuHeldWorld >= 0)
		{
			const float len = std::sqrt(rd.x * rd.x + rd.y * rd.y + rd.z * rd.z);
			if (len < 1e-8f) return;
			m_cpuHeldTarget[0] = ro.x + hitDist * (rd.x / len);
			m_cpuHeldTarget[1] = ro.y + hitDist * (rd.y / len);
			m_cpuHeldTarget[2] = ro.z + hitDist * (rd.z / len);
		}
	}

	void onRelease(ExampleContext&) override
	{
#if !defined(_WIN32) && !defined(__EMSCRIPTEN__) && !defined(B4_CPU)
		if (m_gpuActive && m_live) m_live->release();
#endif
		m_cpuHeldWorld = -1;
		m_cpuHeldPart = -1;
	}

	const char* helpText() const override
	{
		return "MimicKit's DeepMimic spin kick: PPO policy trained by mmp_ppo in 22.9 s in one CUDA graph with "
			   "240 Hz articulated contact physics. White stick figures: the reference motion. Right mouse: grab and "
			   "drag any body part.";
	}

private:
	V3 computeEyeTarget() const
	{
#if !defined(_WIN32) && !defined(__EMSCRIPTEN__) && !defined(B4_CPU)
		if (m_gpuActive && m_live && m_side < 4)
			return {m_live->note->focus[0], m_live->note->focus[1], 1.0f};
#endif
		if (!m_gpuActive && m_side < 4) return {m_cpuFocusPos.x, m_cpuFocusPos.y, 1.0f};
		return m_center + m_meanVel * (float(m_steps) * kControlDt);
	}

	void updateStatus(ExampleContext& ctx) const
	{
		char buf[220];
#if !defined(_WIN32) && !defined(__EMSCRIPTEN__) && !defined(B4_CPU)
		if (m_gpuActive && m_live)
		{
			std::snprintf(buf, sizeof(buf), "%d humanoid%s | [1024, 512] (22.9 s) | %.1f s | err %.1f cm", m_k,
						  (m_k == 1 ? "" : "s"), float(m_steps) * kControlDt, 100.f * m_live->note->error);
			ctx.statusText = buf;
			return;
		}
#endif
		if (m_cpuData && m_cpuData->hasPolicy)
		{
			std::snprintf(buf, sizeof(buf), "%d humanoid%s | [1024, 512] 240 Hz | %.1f s | err %.1f cm", m_k,
						  (m_k == 1 ? "" : "s"), float(m_steps) * kControlDt, 100.f * m_cpuMeanErr);
		}
		else
		{
			std::snprintf(buf, sizeof(buf), "MimicKit DeepMimic (offline) | %d humanoid%s | %.1f s", m_k,
						  (m_k == 1 ? "" : "s"), float(m_steps) * kControlDt);
		}
		ctx.statusText = buf;
	}

#if !defined(_WIN32) && !defined(__EMSCRIPTEN__) && !defined(B4_CPU)
	void syncFromGpu(ExampleScene& scene)
	{
		if (!m_live) return;
		const auto stream = static_cast<cudaStream_t>(m_live->stream);

		// Read reference bones BEFORE syncBodiesFromGpu (which maps the GL VBO and waits on VSync),
		// so event sync only waits for mv_draw (~0.1 ms) with zero VSync stall and zero frame lag!
		scene.clearOverlaySticks();
		if (m_sticks)
		{
			cudaSetDevice(m_live->cudaDevice);
			const auto* base = static_cast<const MimicBodyAbi*>(m_live->bodies);
			const int nCopy = (m_side <= 4) ? (kBones * m_k) : kBones;
			if (!m_bonesEvent) cudaEventCreateWithFlags(&m_bonesEvent, cudaEventDisableTiming);
			if (m_pinnedBonesCap < nCopy)
			{
				if (m_pinnedBones) cudaFreeHost(m_pinnedBones);
				m_pinnedBones = nullptr;
				m_pinnedBonesCap = 0;
				if (cudaHostAlloc(&m_pinnedBones, size_t(nCopy) * sizeof(MimicBodyAbi), cudaHostAllocDefault) ==
					cudaSuccess)
				{
					m_pinnedBonesCap = nCopy;
				}
			}
			if (m_pinnedBones && m_bonesEvent)
			{
				if (m_side <= 4)
				{
					cudaMemcpyAsync(m_pinnedBones, base + size_t(kParts) * size_t(m_k),
									size_t(nCopy) * sizeof(MimicBodyAbi), cudaMemcpyDeviceToHost, stream);
				}
				else
				{
					for (int b = 0; b < kBones; ++b)
					{
						cudaMemcpyAsync(&m_pinnedBones[b], base + size_t(kParts + b) * size_t(m_k) + size_t(m_focus),
										sizeof(MimicBodyAbi), cudaMemcpyDeviceToHost, stream);
					}
				}
				cudaEventRecord(m_bonesEvent, stream);
			}
		}

		m_lastZeroCopy = scene.syncBodiesFromGpu(m_live->bodies, m_boundCount, m_live->stream);
		if (!m_lastZeroCopy)
		{
			// Fallback if CUDA-GL interop is unavailable (e.g. headless or different GL GPU)
			cudaSetDevice(m_live->cudaDevice);
			m_hostBodies.resize(size_t(m_boundCount));
			cudaMemcpyAsync(m_hostBodies.data(), m_live->bodies, size_t(m_boundCount) * sizeof(MimicBodyAbi),
							cudaMemcpyDeviceToHost, stream);
			cudaStreamSynchronize(stream);
			for (int p = 0; p < kParts; ++p)
				for (int w = 0; w < m_k; ++w)
				{
					const auto& b = m_hostBodies[size_t(p) * size_t(m_k) + size_t(w)];
					scene.setTransform(m_partInst[size_t(p) * size_t(m_k) + size_t(w)],
									   Vec3(b.pos[0], b.pos[1], b.pos[2]),
									   Quat(b.quat[0], b.quat[1], b.quat[2], b.quat[3]));
				}
			if (m_use3dRods)
			{
				for (int r = 0; r < kBones; ++r)
					for (int w = 0; w < m_k; ++w)
					{
						const auto& b = m_hostBodies[size_t(kParts + r) * size_t(m_k) + size_t(w)];
						scene.setTransform(m_rodInst[size_t(r) * size_t(m_k) + size_t(w)],
										   Vec3(b.pos[0], b.pos[1], b.pos[2]),
										   Quat(b.quat[0], b.quat[1], b.quat[2], b.quat[3]));
					}
			}
			scene.commitTransforms();
		}

		// Crisp unoccluded white stick-figure reference pose (matching side_by_side.mp4 left side!)
		if (m_sticks && m_pinnedBones && m_bonesEvent)
		{
			cudaSetDevice(m_live->cudaDevice);
			cudaEventSynchronize(m_bonesEvent);
			auto pushBone = [&](const MimicBodyAbi& bd, int b, float width) {
				const V3 c{bd.pos[0], bd.pos[1], bd.pos[2]};
				const Q4 q{bd.quat[3], bd.quat[0], bd.quat[1], bd.quat[2]};  // xyzw -> wxyz
				const V3 half = qrot(q, {0.f, 0.f, 0.5f * m_boneLens[size_t(b)]});
				const V3 pa = c - half, pb = c + half;
				scene.addOverlayStick(Vec3(pa.x, pa.y, pa.z), Vec3(pb.x, pb.y, pb.z), Vec3(1.f, 1.f, 1.f), width,
									  2.05f * width, 0.36f);
			};
			if (m_side <= 4)
			{
				const float width = (m_side == 1) ? 3.5f : ((m_side == 2) ? 2.6f : 1.9f);
				for (int w = 0; w < m_k; ++w)
					for (int b = 0; b < kBones; ++b)
						pushBone(m_pinnedBones[size_t(b) * size_t(m_k) + size_t(w)], b, width);
			}
			else
			{
				for (int b = 0; b < kBones; ++b) pushBone(m_pinnedBones[b], b, 2.2f);
			}
		}
	}
#endif

	void stepCpuWorlds(float dragForce)
	{
		if (!m_cpuData || !m_cpuData->hasPolicy || m_cpuWorlds.empty()) return;
		mimic_cpu::MotionTables T{};
		T.state = m_cpuData->states.data();
		T.tar = m_cpuData->tar.data();
		T.nbin = m_cpuData->nbin;
		T.stride = m_cpuData->stride;
		T.delta[0] = m_cpuData->delta[0];
		T.delta[1] = m_cpuData->delta[1];

		float errSum = 0.f;
		for (int w = 0; w < int(m_cpuWorlds.size()); ++w)
		{
			auto& cw = m_cpuWorlds[size_t(w)];
			std::memcpy(cw.prevState, cw.state, sizeof(cw.state));

			if (w == m_cpuHeldWorld && m_cpuHeldPart >= 0)
			{
				const float offXY[2] = {cw.offX, cw.offY};
				mimic_cpu::applyArticulatedPull(cw.state, m_cpuHeldPart, m_cpuHeldLocal, offXY, m_cpuHeldTarget,
												dragForce);
			}

			mimic_cpu::Trunk t;
			mimic_cpu::Limb l[4];
			mimic_cpu::Meta m;
			mimic_cpu::loadState(cw.state, t, l, m);

			float obs[mimic_cpu::kObs], act[mimic_cpu::kAct];
			mimic_cpu::buildObservation(obs, t, l, m, T);
			m_cpuData->actor.eval(obs, act);
			mimic_cpu::Target tg[4];
			mimic_cpu::computeTargets(act, tg);
			for (int s = 0; s < 8; ++s) mimic_cpu::physicsSubstep(t, l, tg, mimic_cpu::kSubDt);

			++m.step;
			m.phase += T.stride;
			if (m.phase >= T.nbin)
			{
				m.phase -= T.nbin;
				++m.loops;
			}
			mimic_cpu::storeState(cw.state, t, l, m);

			// Exact mimic_view.cu::v_control: tracking error, reference translation follow, auto-restart on fall
			const float* refS = T.state + size_t(m.phase) * kStateDim;
			const V3 refShift{float(m.loops) * T.delta[0], float(m.loops) * T.delta[1], 0.f};
			CpuPoses curP{}, refP{};
			evalStateToPoses(cw.state, {0.f, 0.f, 0.f}, curP);
			evalStateToPoses(refS, refShift, refP);
			float e = 0.f;
			for (int p = 1; p < kParts; ++p) e += vnorm((curP.p[p] - curP.p[0]) - (refP.p[p] - refP.p[0]));
			e /= float(kParts - 1);
			cw.err = std::isfinite(e) ? e : 1.0f;
			errSum += cw.err;

			const float dx = t.pos.x - refP.p[0].x;
			const float dy = t.pos.y - refP.p[0].y;
			const float distXY = std::sqrt(dx * dx + dy * dy);
			const bool good = (w == m_cpuHeldWorld) || (t.pos.z > 0.5f && cw.err < 0.45f);
			cw.badSteps = good ? 0.f : (cw.badSteps + 1.f);
			const bool restart = !(cw.badSteps <= 45.f);
			const bool move = restart || !(distXY <= 0.3f);
			float mx = 0.f, my = 0.f;
			if (move && std::isfinite(distXY) && distXY > 1e-6f)
			{
				const float s = restart ? 1.f : (1.f - 0.3f / distXY);
				mx = s * dx;
				my = s * dy;
			}
			if (m.step > 200) m.step = 1;
			if (restart)
			{
				mimic_cpu::Trunk rt;
				mimic_cpu::Limb rl[4];
				mimic_cpu::Meta rm;
				mimic_cpu::loadState(refS, rt, rl, rm);
				rt.pos.x += refShift.x;
				rt.pos.y += refShift.y;
				t = rt;
				for (int k = 0; k < 4; ++k) l[k] = rl[k];
				cw.badSteps = 0.f;
				mimic_cpu::storeState(cw.state, t, l, m);
				std::memcpy(cw.prevState, cw.state, sizeof(cw.state));
			}
			else if (move)
			{
				t.pos.x -= mx;
				t.pos.y -= my;
				mimic_cpu::storeState(cw.state, t, l, m);
				// Also shift prevState in XY by -mx/-my so interpolation stays smooth across offset shift!
				cw.prevState[0] -= mx;
				cw.prevState[1] -= my;
			}
			cw.offX += mx;
			cw.offY += my;
		}
		m_cpuMeanErr = errSum / float(std::max<size_t>(1u, m_cpuWorlds.size()));
	}

	void syncFromCpu(ExampleScene& scene, float u)
	{
		scene.clearOverlaySticks();
		const float ovWidth = (m_side == 1) ? 3.5f : ((m_side == 2) ? 2.6f : 1.9f);
		for (int w = 0; w < m_k; ++w)
		{
			CpuPoses poseA{}, poseB{}, refA{}, refB{};
			const bool liveCpu = (m_cpuData && m_cpuData->hasPolicy && w < int(m_cpuWorlds.size()));
			if (liveCpu)
			{
				const auto& cw = m_cpuWorlds[size_t(w)];
				const V3 o{cw.offX, cw.offY, 0.f};
				evalStateToPoses(cw.prevState, o, poseA);
				evalStateToPoses(cw.state, o, poseB);
				if (m_sticks)
				{
					const int phA = std::clamp(mimic_cpu::floatAsInt(cw.prevState[3]), 0, m_cpuData->nbin - 1);
					const int lpA = mimic_cpu::floatAsInt(cw.prevState[15]);
					const int phB = std::clamp(mimic_cpu::floatAsInt(cw.state[3]), 0, m_cpuData->nbin - 1);
					const int lpB = mimic_cpu::floatAsInt(cw.state[15]);
					evalStateToPoses(m_cpuData->states.data() + size_t(phA) * kStateDim,
									 {cw.offX + float(lpA) * m_cpuData->delta[0],
									  cw.offY + float(lpA) * m_cpuData->delta[1], 0.f},
									 refA);
					evalStateToPoses(m_cpuData->states.data() + size_t(phB) * kStateDim,
									 {cw.offX + float(lpB) * m_cpuData->delta[0],
									  cw.offY + float(lpB) * m_cpuData->delta[1], 0.f},
									 refB);
				}
			}
			else
			{
				const float t0 = (float(m_steps) + float(m_cpuPhases[size_t(w)])) * kControlDt;
				evalProceduralSpinKick(t0, poseA);
				evalProceduralSpinKick(t0 + kControlDt, poseB);
				for (int p = 0; p < kParts; ++p)
				{
					poseA.p[p].x += m_cpuOffX[size_t(w)];
					poseA.p[p].y += m_cpuOffY[size_t(w)];
					poseB.p[p].x += m_cpuOffX[size_t(w)];
					poseB.p[p].y += m_cpuOffY[size_t(w)];
				}
				for (int b = 0; b < kBones; ++b)
				{
					poseA.bones[size_t(b)].first.x += m_cpuOffX[size_t(w)];
					poseA.bones[size_t(b)].first.y += m_cpuOffY[size_t(w)];
					poseA.bones[size_t(b)].second.x += m_cpuOffX[size_t(w)];
					poseA.bones[size_t(b)].second.y += m_cpuOffY[size_t(w)];
					poseB.bones[size_t(b)].first.x += m_cpuOffX[size_t(w)];
					poseB.bones[size_t(b)].first.y += m_cpuOffY[size_t(w)];
					poseB.bones[size_t(b)].second.x += m_cpuOffX[size_t(w)];
					poseB.bones[size_t(b)].second.y += m_cpuOffY[size_t(w)];
				}
				refA = poseA;
				refB = poseB;
			}

			for (int p = 0; p < kParts; ++p)
			{
				const V3 pos = vlerp(poseA.p[p], poseB.p[p], u);
				const Q4 q = qnlerp(poseA.q[p], poseB.q[p], u);
				scene.setTransform(m_partInst[size_t(p) * size_t(m_k) + size_t(w)], Vec3(pos.x, pos.y, pos.z),
								   Quat(q.x, q.y, q.z, q.w));
				if (liveCpu)
				{
					m_cpuWorlds[size_t(w)].lastPoses.p[p] = pos;
					m_cpuWorlds[size_t(w)].lastPoses.q[p] = q;
				}
				if (w == m_focus && p == 0) m_cpuFocusPos = pos;
			}
			if (m_sticks)
			{
				const bool drawOv = (m_side <= 4) || (w == m_focus);
				for (int b = 0; b < kBones; ++b)
				{
					const V3 pa = vlerp(refA.bones[size_t(b)].first, refB.bones[size_t(b)].first, u);
					const V3 pb = vlerp(refA.bones[size_t(b)].second, refB.bones[size_t(b)].second, u);
					if (m_use3dRods)
					{
						const V3 mid = 0.5f * (pa + pb);
						const Q4 rq = qalongZ(pb - pa);
						scene.setTransform(m_rodInst[size_t(b) * size_t(m_k) + size_t(w)], Vec3(mid.x, mid.y, mid.z),
										   Quat(rq.x, rq.y, rq.z, rq.w));
					}
					if (drawOv)
					{
						scene.addOverlayStick(Vec3(pa.x, pa.y, pa.z), Vec3(pb.x, pb.y, pb.z), Vec3(1.f, 1.f, 1.f),
											  ovWidth, 2.05f * ovWidth, 0.36f);
					}
				}
			}
		}
		scene.commitTransforms();
	}

	std::string m_rootDir;
	int m_side = 1;
	int m_k = 1;
	int m_focus = 0;
	int m_boundCount = 0;
	bool m_sticks = true;
	bool m_use3dRods = false;
	bool m_gpuActive = false;
	bool m_lastZeroCopy = false;
	float m_acc = 0.f;
	int m_steps = 0;
	V3 m_center{0.f, 0.f, 1.f};
	V3 m_meanVel{0.f, 0.f, 0.f};
	V3 m_camTarget{0.f, 0.f, 1.f};
	V3 m_cpuFocusPos{0.f, 0.f, 0.85f};
	std::array<float, kBones> m_boneLens{};
	std::vector<int> m_partInst;
	std::vector<int> m_rodInst;

#if !defined(_WIN32) && !defined(__EMSCRIPTEN__) && !defined(B4_CPU)
	MimicLiveSession* m_live = nullptr;
	std::vector<MimicBodyAbi> m_hostBodies;
	MimicBodyAbi* m_pinnedBones = nullptr;
	int m_pinnedBonesCap = 0;
	cudaEvent_t m_bonesEvent = nullptr;
#endif
	const CpuModelData* m_cpuData = nullptr;
	AssetFetcher m_assetFetcher;
	bool m_waitingForAssets = false;
	std::vector<CpuWorldState> m_cpuWorlds;
	float m_cpuMeanErr = 0.f;
	int m_cpuHeldWorld = -1;
	int m_cpuHeldPart = -1;
	float m_cpuHeldLocal[3] = {};
	float m_cpuHeldTarget[3] = {};
	std::vector<int> m_cpuPhases;
	std::vector<float> m_cpuOffX;
	std::vector<float> m_cpuOffY;
};

}  // namespace

void registerMimicKitDeepMimicSample()
{
	ExampleRegistry::global().add(
		"Robotics", "MimicKit DeepMimic",
		"DeepMimic humanoid spin kick trained in 22.9 s (CUDA PPO + 240 Hz contact physics + white reference pose)",
		[]() -> std::unique_ptr<Example> { return std::make_unique<MimicKitDeepMimicSample>(); });
}

}  // namespace b4
