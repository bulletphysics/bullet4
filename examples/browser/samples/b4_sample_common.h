// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// b4_sample_common.h: Shared helpers, analytical snow formula, and RigidBodySample base class
// for Bullet 4 Example Browser samples (CUDA, multi-threaded CPU, and WebAssembly).
#pragma once

#if defined(__EMSCRIPTEN__)
// Parse libc++ locale::__global() before the physics headers define the OpenCL __global macro.
#include <locale>
#endif
#include "b4_example.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#ifdef B4_CPU
#include "bullet4/broadphase/dynamic_bvh_broadphase.h"
#endif
#include "bullet4/broadphase/gpu_parallel_linear_bvh_broadphase_cuda.h"
#include "bullet4/broadphase/gpu_sap_broadphase_cuda.h"
#include "bullet4/collision/narrow_phase/config.h"
#include "bullet4/rigidbody/gpu_narrow_phase_cuda.h"
#include "bullet4/rigidbody/gpu_narrow_phase_internal_data_cuda.h"
#include "bullet4/rigidbody/gpu_pgs_contact_solver_cuda.h"
#include "bullet4/rigidbody/gpu_rigid_body_pipeline_cuda.h"

namespace b4
{
constexpr float kPi = 3.14159265358979323846f;

inline Vec3 paletteColor(int idx)
{
	static const Vec3 kColors[] = {
		{0.85f, 0.36f, 0.30f}, {0.28f, 0.64f, 0.86f}, {0.34f, 0.76f, 0.48f}, {0.92f, 0.72f, 0.26f},
		{0.68f, 0.45f, 0.85f}, {0.90f, 0.52f, 0.24f}, {0.32f, 0.78f, 0.76f}, {0.82f, 0.42f, 0.62f},
	};
	return kColors[((idx % 8) + 8) % 8];
}

inline Quat quatFromAxisAngle(Vec3 axis, float rad)
{
	const float len = std::sqrt(axis.x * axis.x + axis.y * axis.y + axis.z * axis.z);
	if (len < 1e-8f) return Quat();
	const float s = std::sin(0.5f * rad) / len;
	return Quat(axis.x * s, axis.y * s, axis.z * s, std::cos(0.5f * rad));
}

inline Quat quatMul(Quat a, Quat b)
{
	return Quat(a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
				a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
				a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
				a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z);
}

inline Vec3 quatRotate(Quat q, Vec3 v)
{
	const float tx = 2.f * (q.y * v.z - q.z * v.y);
	const float ty = 2.f * (q.z * v.x - q.x * v.z);
	const float tz = 2.f * (q.x * v.y - q.y * v.x);
	return Vec3(v.x + q.w * tx + (q.y * tz - q.z * ty),
				v.y + q.w * ty + (q.z * tx - q.x * tz),
				v.z + q.w * tz + (q.x * ty - q.y * tx));
}

inline b4_GpuBroadphaseInterfaceCUDA* createBroadphase(int mode, cudaStream_t stream)
{
#ifdef __EMSCRIPTEN__
	// LBVH uses cooperative radix-sort kernels that require fibers; use DBVH on WebAssembly.
	if (mode == 1) mode = 2;
#endif
#ifdef B4_CPU
	if (mode == 2) return new b4_DynamicBvhBroadphase(stream);
#endif
	if (mode == 1) return new b4_GpuParallelLinearBvhBroadphaseCUDA(stream);
	return new b4_GpuSapBroadphaseCUDA(stream);
}

// Exact analytical winding snow hill & challenge course from metamorphysics.ai (snow.h).
// Z-up, downhill along +X, centerline at y = course(x), smooth banks, jump ramps (kickers),
// pines, slalom gates, stones, hopping bunnies, and boost presents. Zero dependencies;
// compiles identically on CUDA host, multi-threaded CPU, and WebAssembly.
struct FormulaHill
{
	static constexpr float kCell = 10.f;
	static constexpr float kKickLength = 1.6f;
	static constexpr float kKickHeight = 0.42f;
	static constexpr float kKickHalfWidth = 0.85f;
	static constexpr float kKickBend = 0.16f;
	static constexpr float kFloor = 1.0f;
	static constexpr float kBankWidth = 2.8f;
	static constexpr float kBankHeight = 1.55f;
	static constexpr float kPineCell = 0.9f;
	static constexpr float kPineFrom = 4.2f;
	static constexpr float kPineTo = 8.6f;
	static constexpr float kLength = 250.f;
	static constexpr float kSteeper = 0.12f;
	static constexpr float kGateCell = 5.f;
	static constexpr float kStoneCell = 2.f;
	static constexpr float kStoneSunk = 0.2f;
	static constexpr float kBunnyCell = 10.f;
	static constexpr float kBunnyRadius = 0.08f;
	static constexpr float kGiftCell = 12.f;

	float slope = 0.30f;
	float bump = 0.010f;
	float kick = 1.0f;
	float wind = 0.95f;
	float hard = 1.0f;
	unsigned seed = 5u;

	struct Kicker
	{
		float x = 0.f, y = 0.f, c = 1.f, s = 0.f, height = 0.f;
		int cell = 0;
	};
	struct Ramps
	{
		Kicker here, next;
	};

	static unsigned hash(unsigned a, unsigned b)
	{
		unsigned h = a * 0x9E3779B1u ^ (b + 0x7F4A7C15u) * 0x85EBCA77u;
		h ^= h >> 15;
		h *= 0x2C1B3C6Du;
		h ^= h >> 12;
		h *= 0x297A2D39u;
		h ^= h >> 15;
		return h;
	}
	static float rand01(unsigned s, int cell, unsigned k)
	{
		return float(hash(s + k * 7919u, unsigned(cell)) >> 8) * (1.f / 16777216.f);
	}
	static int cellOf(float x) { return int(std::floor(x / kCell)); }
	static float bend(float d1, float d2)
	{
		const float g = 1.f + d1 * d1;
		return d2 / (g * std::sqrt(g));
	}

	void course(float x, float& y, float& d1, float& d2) const
	{
		const float k1 = 0.2856f, k2 = 0.4833f, a1 = 2.63f, a2 = 0.72f;
		const float p1 = 6.2831853f * rand01(seed, 0, 6);
		const float p2 = 6.2831853f * rand01(seed, 1, 6);
		const float s1 = std::sin(k1 * x + p1), c1 = std::cos(k1 * x + p1);
		const float s2 = std::sin(k2 * x + p2), c2 = std::cos(k2 * x + p2);
		y = wind * (a1 * s1 + a2 * s2);
		d1 = wind * (a1 * k1 * c1 + a2 * k2 * c2);
		d2 = -wind * (a1 * k1 * k1 * s1 + a2 * k2 * k2 * s2);
	}

	Kicker kicker(int cell) const
	{
		Kicker k{0.f, 0.f, 1.f, 0.f, 0.f, cell};
		float minBend = 1e9f;
		for (int i = 0; i < 5; ++i)
		{
			const float x = cell * kCell + 2.2f + 1.25f * float(i) + 0.6f * rand01(seed, cell, 1);
			float a = 0.f, b = 0.f, c = 0.f;
			course(x + 0.8f, a, b, c);
			const float ab = std::fabs(bend(b, c));
			if (ab < minBend)
			{
				minBend = ab;
				k.x = x;
			}
		}
		if (cell < 0 || kick <= 0.f || minBend > kKickBend || rand01(seed, cell, 3) > 0.9f) return k;
		float y = 0.f, d1 = 0.f, dd = 0.f;
		course(k.x, y, d1, dd);
		const float g = 1.f / std::sqrt(1.f + d1 * d1);
		k.c = g;
		k.s = d1 * g;
		k.y = y + 0.7f * (rand01(seed, cell, 2) - 0.5f) / g;
		k.height = kick * kKickHeight * (0.5f + 0.5f * rand01(seed, cell, 4));
		return k;
	}

	Ramps rampsAt(float x) const
	{
		const int c = cellOf(x);
		return Ramps{kicker(c), kicker(c + 1)};
	}

	float heightAndSlope(float x, float y, float& hx, float& hy, bool withRamps = true) const
	{
		float yc = 0.f, d1 = 0.f, d2 = 0.f;
		course(x, yc, d1, d2);
		const float g = 1.f / (1.f + d1 * d1);
		const float c = std::sqrt(g);
		const float off = y - yc;
		const float t = d1 * g;
		const float dt = d2 * (1.f - d1 * d1) * g * g;
		const float way = x + off * t;
		const float u1 = hard > 0.f ? hard * kSteeper / kLength : 0.f;
		const float in = way < 0.f ? 0.f : (way > kLength ? kLength : way);
		const float steep = slope + u1 * in;
		float h = -slope * way - u1 * in * (way - 0.5f * in);
		float dx = -steep * (1.f - d1 * t + off * dt);
		float dy = -steep * t;

		// Smooth canyon side banks (flat floor ±1.0 m, then 2.8 m bank rising 1.55 m)
		const float d = off * c;
		const float side = d > 0.f ? 1.f : -1.f;
		const float u = (std::fabs(d) - kFloor) / kBankWidth;
		if (u >= 1.f)
		{
			h += kBankHeight;
		}
		else if (u > 0.f)
		{
			h += kBankHeight * u * u * (3.f - 2.f * u);
			const float e = kBankHeight * 6.f * u * (1.f - u) / kBankWidth * side;
			dx += e * (-d1 * c - off * d1 * d2 * c * g);
			dy += e * c;
		}

		// Rolling snow bumps
		if (bump > 0.f)
		{
			const float kx[3] = {2.6f, 4.1f, 1.1f};
			const float ky[3] = {1.9f, -2.7f, 0.9f};
			const float amp[3] = {0.35f, 0.15f, 1.0f};
			for (int i = 0; i < 3; ++i)
			{
				const float ph = kx[i] * x + ky[i] * y + 6.2831853f * rand01(seed, i, 5);
				const float w = std::cos(ph) * bump * amp[i];
				h += bump * amp[i] * std::sin(ph);
				dx += kx[i] * w;
				dy += ky[i] * w;
			}
		}

		// Jump kickers (exact snow_height ramp equation)
		if (withRamps && kick > 0.f)
		{
			const int cell = cellOf(x);
			const Kicker k = kicker(cell);
			if (k.height > 0.f)
			{
				const float px = x - k.x, py = y - k.y;
				const float v = (px * k.c + py * k.s) / kKickLength;
				const float w = -px * k.s + py * k.c;
				const float e = (std::fabs(w) - kKickHalfWidth) / 0.3f;
				if (v > 0.f && v < 1.f && e < 1.f)
				{
					const float q = e <= 0.f ? 1.f : (1.f - e * e * (3.f - 2.f * e));
					const float dv = k.height * 2.f * v / kKickLength * q;
					const float dw =
						e <= 0.f ? 0.f : k.height * v * v * (-6.f * e * (1.f - e) / 0.3f) * (w > 0.f ? 1.f : -1.f);
					h += k.height * v * v * q;
					dx += dv * k.c - dw * k.s;
					dy += dv * k.s + dw * k.c;
				}
			}
		}
		hx = dx;
		hy = dy;
		return h;
	}

	float heightAt(float x, float y, bool withRamps = true) const
	{
		float hx = 0.f, hy = 0.f;
		return heightAndSlope(x, y, hx, hy, withRamps);
	}

	Vec3 normalAt(float x, float y, float* outH = nullptr, bool withRamps = true) const
	{
		float hx = 0.f, hy = 0.f;
		const float h = heightAndSlope(x, y, hx, hy, withRamps);
		if (outH) *outH = h;
		const float invLen = 1.f / std::sqrt(hx * hx + hy * hy + 1.f);
		return Vec3(-hx * invLen, -hy * invLen, invLen);
	}

	float levelAt(float x) const
	{
		const float l = x / kLength;
		return hard * (l < 0.f ? 0.f : (l > 1.f ? 1.f : l));
	}

	bool atRamp(float x, float before, float after) const
	{
		const Kicker k = kicker(cellOf(x));
		return k.height > 0.f && x > k.x - before && x < k.x + kKickLength * k.c + after;
	}

	float swingAt(int i) const
	{
		const float l = levelAt(float(i) * kGateCell);
		if (i < 2) return 0.f;
		const float side = (l > 0.65f) ? ((i & 1) ? 1.f : -1.f) : (rand01(seed, i, 21) < 0.5f ? -1.f : 1.f);
		return side * (0.25f + 0.55f * l) * (0.5f + 0.5f * rand01(seed, i, 20));
	}

	float nodeAt(int i, bool& hasGate) const
	{
		hasGate = false;
		if (i < 2 || hard <= 0.f) return 0.f;
		const float x = float(i) * kGateCell;
		if (i & 1)
		{
			const Kicker k = kicker(cellOf(x));
			if (k.height > 0.f)
			{
				float y = 0.f, d1 = 0.f, d2 = 0.f;
				course(k.x, y, d1, d2);
				return (k.y - y) * k.c;
			}
			if (levelAt(x) < 0.4f) return 0.5f * (swingAt(i - 1) + swingAt(i + 1));
		}
		hasGate = x < kLength - 2.f;
		return swingAt(i);
	}

	float laneAt(float x) const
	{
		const int i = int(std::floor(x / kGateCell));
		bool g = false;
		const float u = x / kGateCell - float(i);
		const float a = nodeAt(i, g);
		const float b = nodeAt(i + 1, g);
		return a + (b - a) * u * u * (3.f - 2.f * u);
	}

	bool pine(int i, int side, float& x, float& y, float& size) const
	{
		const unsigned k = side > 0 ? 7u : 11u;
		if (rand01(seed, i, k) > 0.75f) return false;
		float yc = 0.f, d1 = 0.f, d2 = 0.f;
		x = float(i) * kPineCell;
		course(x, yc, d1, d2);
		const float d = kPineFrom + (kPineTo - kPineFrom) * rand01(seed, i, k + 1);
		y = yc + float(side) * d * std::sqrt(1.f + d1 * d1);
		size = 0.6f + 0.9f * rand01(seed, i, k + 2);
		return true;
	}

	bool gate(int i, float& x, float& y, float& c, float& s, float& halfW) const
	{
		bool has = false;
		const float d = nodeAt(i, has);
		if (!has) return false;
		float yc = 0.f, d1 = 0.f, d2 = 0.f;
		x = float(i) * kGateCell;
		course(x, yc, d1, d2);
		const float g = 1.f / std::sqrt(1.f + d1 * d1);
		y = yc + d / g;
		c = g;
		s = d1 * g;
		halfW = 0.75f - 0.37f * levelAt(x);
		return true;
	}

	bool stone(int i, int j, float& x, float& y, float& r) const
	{
		const unsigned k = 30u + 8u * unsigned(j);
		if (hard <= 0.f) return false;
		x = (float(i) + rand01(seed, i, k)) * kStoneCell;
		const float l = levelAt(x);
		if (x < 18.f || x > kLength - 2.f || rand01(seed, i, k + 1) > (j ? 1.1f * l * l : 0.20f + 0.75f * l))
			return false;
		if (atRamp(x, 1.2f, 3.5f)) return false;
		r = 0.12f + (0.05f + 0.11f * l) * rand01(seed, i, k + 2);
		const float far = rand01(seed, i, k + 3);
		const float side = rand01(seed, i, k + 4) < 0.5f ? -1.f : 1.f;
		const float gap = 0.78f - 0.40f * l + r + (1.4f - 0.9f * l) * far * far;
		const float lane = laneAt(x);
		float d = lane + side * gap;
		if (std::fabs(d) > 2.3f) d = lane - side * gap;
		float yc = 0.f, d1 = 0.f, d2 = 0.f;
		course(x, yc, d1, d2);
		y = yc + d * std::sqrt(1.f + d1 * d1);
		return true;
	}

	bool bunny(int i, int j, float t, float& x, float& y, float& up, float& to) const
	{
		const unsigned k = 60u + 8u * unsigned(j);
		if (hard <= 0.f) return false;
		x = (float(i) + 0.1f + 0.8f * rand01(seed, i, k)) * kBunnyCell;
		const float l = levelAt(x);
		if (x < 32.f || x > kLength - 4.f || rand01(seed, i, k + 1) > (j ? 2.f * l - 1.f : 0.35f + 0.65f * l))
			return false;
		const Kicker q = kicker(i);
		if (q.height > 0.f && x > q.x - 0.5f && x < q.x + 2.2f) x = q.x - 1.4f;
		const float reach = 1.2f + 0.5f * rand01(seed, i, k + 2);
		const float v = (0.5f + 0.9f * l) * (0.8f + 0.4f * rand01(seed, i, k + 3));
		const float rest = 0.4f + 0.8f * rand01(seed, i, k + 4);
		const float T = 2.f * reach / v + rest;
		float u = t / (2.f * T) + rand01(seed, i, k + 5);
		u = (u - std::floor(u)) * 2.f * T;
		const bool back = u >= T;
		float run = (back ? u - T : u) * v / (2.f * reach);
		const float hops = std::floor(2.f * reach / 0.27f + 0.5f);
		if (run > 1.f) run = 1.f;
		const float f = run * hops - std::floor(run * hops);
		float d = (2.f * run - 1.f) * reach;
		up = run < 1.f ? 0.44f * f * (1.f - f) : 0.f;
		to = back ? -1.f : 1.f;
		if (back) d = -d;
		float yc = 0.f, d1 = 0.f, d2 = 0.f;
		course(x, yc, d1, d2);
		y = yc + d * std::sqrt(1.f + d1 * d1);
		return true;
	}

	bool gift(int i, float& x, float& y) const
	{
		if (hard <= 0.f || i < 1 || rand01(seed, i, 80) > 0.8f) return false;
		x = (float(i) + 0.15f + 0.7f * rand01(seed, i, 81)) * kGiftCell;
		if (x > kLength - 6.f || atRamp(x, 0.3f, 0.5f)) return false;
		float yc = 0.f, d1 = 0.f, d2 = 0.f;
		const float lane = laneAt(x);
		course(x, yc, d1, d2);
		for (int k = 0; k < 6; ++k)
		{
			const float side = rand01(seed, i, 82) < 0.5f ? -1.f : 1.f;
			const float d = lane + ((k & 1) ? -side : side) * (0.45f + 0.7f * rand01(seed, i, 83u + unsigned(k)));
			if (std::fabs(d) > 1.9f) continue;
			y = yc + d * std::sqrt(1.f + d1 * d1);
			bool free = true;
			const int c = int(std::floor(x / kStoneCell)) - 1;
			for (int m = 0; m < 6 && free; ++m)
			{
				float sx = 0.f, sy = 0.f, r = 0.f;
				if (stone(c + m / 2, m & 1, sx, sy, r))
					free = (sx - x) * (sx - x) + (sy - y) * (sy - y) > (r + 0.24f) * (r + 0.24f);
			}
			if (free) return true;
		}
		return false;
	}

	// Procedural seamless 256x256 groomed alpine corduroy snow texture (inspired by metamorphysics.ai snowTexture,
	// tuned with cool-blue groove contrast so ridges & bank contours read crisply in both PathTracer and OpenGL).
	static std::vector<unsigned char> generateGroomedSnowRGB(int sz = 256)
	{
		std::vector<unsigned char> rgb(size_t(sz * sz) * 3u);
		auto noiseAt = [&](int ix, int iy, unsigned salt) {
			const int wx = ((ix % sz) + sz) % sz;
			const int wy = ((iy % sz) + sz) % sz;
			return rand01(salt, wy * sz + wx, 3u) * 2.f - 1.f;
		};
		for (int y = 0; y < sz; ++y)
		{
			// y maps to V (across-slope coordinate) -> groomed corduroy ridges run along U (downhill)!
			const float vf = float(y) / float(sz);
			const float corduroy = std::cos(2.f * kPi * 16.f * vf);
			const float wideWave = std::sin(2.f * kPi * 3.f * vf);
			for (int x = 0; x < sz; ++x)
			{
				const float uf = float(x) / float(sz);
				// Multi-scale subtle crystalline grain + faint wind-blown cross-drifts
				const float nFine =
					0.25f * (noiseAt(x, y, 17u) + noiseAt(x + 1, y, 17u) + noiseAt(x, y + 1, 17u) +
							 noiseAt(x + 1, y + 1, 17u));
				const float nCoarse = noiseAt(x / 4, y / 4, 91u);
				const float drift = 0.03f * std::sin(2.f * kPi * (2.f * uf + 1.f * vf));
				// Bright snow crests vs cool alpine-blue corduroy troughs (avoids clipping to flat #FFFFFF!)
				const float ridge = 0.82f + 0.085f * corduroy + 0.025f * wideWave + 0.035f * nFine +
									0.025f * nCoarse + drift;
				const float r = std::clamp(ridge * 0.90f, 0.55f, 0.96f);
				const float g = std::clamp(ridge * 0.95f, 0.62f, 0.98f);
				const float b = std::clamp(ridge * 1.03f, 0.72f, 1.00f);
				const size_t idx = (size_t(y) * size_t(sz) + size_t(x)) * 3u;
				rgb[idx + 0] = static_cast<unsigned char>(std::lround(r * 255.f));
				rgb[idx + 1] = static_cast<unsigned char>(std::lround(g * 255.f));
				rgb[idx + 2] = static_cast<unsigned char>(std::lround(b * 255.f));
			}
		}
		return rgb;
	}

	// Build a crisp groomed snow canyon mesh strip following snow_course(x) from xMin to xMax.
	// Uses fine lateral spacing inside the ski corridor ([-2.4, +2.4] m) matching scene.js so banks & kickers stay sharp.
	int registerTerrainMesh(ExampleScene& scene, float xMin, float xMax, float dxStep = 0.25f, float halfW = 10.5f,
							float /*dyStep*/ = 0.35f) const
	{
		std::vector<float> side;
		auto pushSpan = [&](float a, float b, float st) {
			for (float d = a; d < b - 1e-4f; d += st)
				if (std::fabs(d) <= halfW + 1e-3f) side.push_back(d);
		};
		pushSpan(-halfW, -4.4f, 0.75f);
		pushSpan(-4.4f, -2.4f, 0.30f);
		pushSpan(-2.4f, 2.4f, 0.16f);
		pushSpan(2.4f, 4.4f, 0.30f);
		pushSpan(4.4f, halfW, 0.75f);
		side.push_back(halfW);

		const int nx = std::max(4, int((xMax - xMin) / dxStep) + 1);
		const int ny = int(side.size());
		std::vector<float> verts9;
		std::vector<int> indices;
		verts9.reserve(size_t(nx * ny) * 9);
		indices.reserve(size_t((nx - 1) * (ny - 1)) * 6);

		for (int ix = 0; ix < nx; ++ix)
		{
			const float x = xMin + (xMax - xMin) * float(ix) / float(nx - 1);
			float yc = 0.f, d1 = 0.f, d2 = 0.f;
			course(x, yc, d1, d2);
			const float stretch = std::sqrt(1.f + d1 * d1);
			for (int iy = 0; iy < ny; ++iy)
			{
				const float off = side[size_t(iy)];
				const float y = yc + off * stretch;
				float h = 0.f;
				const Vec3 n = normalAt(x, y, &h, true);
				// U runs along downhill course x, V runs across slope off -> groomed corduroy tracks follow the canyon!
				verts9.insert(verts9.end(), {x, y, h, 1.f, n.x, n.y, n.z, x * 0.45f, off * 0.55f});
			}
		}
		for (int ix = 0; ix + 1 < nx; ++ix)
		{
			for (int iy = 0; iy + 1 < ny; ++iy)
			{
				const int a = ix * ny + iy;
				const int b = (ix + 1) * ny + iy;
				const int c = (ix + 1) * ny + (iy + 1);
				const int d = ix * ny + (iy + 1);
				indices.insert(indices.end(), {a, b, c, a, c, d});
			}
		}
		const auto snowRgb = generateGroomedSnowRGB(256);
		const int snowTex = scene.registerTexture(snowRgb.data(), 256, 256, false);
		const int shape = (snowTex >= 0)
							  ? scene.registerTexturedMesh(verts9.data(), nx * ny, indices.data(), int(indices.size()),
														   snowTex, false)
							  : scene.registerMesh(verts9.data(), nx * ny, indices.data(), int(indices.size()));
		scene.setShapeMaterial(shape, MaterialType::Lambertian, 0.35f);
		scene.setShapeCoat(shape, 0.04f, 0.28f, 0.40f);
		return shape;
	}
};

// Shared Bullet 4 RigidBody sample base (interactive right-drag picking, GPU zero-copy VBO sync).
class RigidBodySample : public Example
{
public:
	~RigidBodySample() override { destroyWorld(); }

	void teardown(ExampleContext&) override { destroyWorld(); }

protected:
	struct BodyVisual
	{
		int bodyIdx = -1;
		int instIdx = -1;
		float pickRadius = 0.5f;
		bool dynamic = false;
	};

	void createWorld(const SolverSettings& s, int maxBodies = 2048, int maxContacts = 1 << 16, int upAxis = 1,
					 int maxShapes = 256, int maxCompoundChildren = 1024, int maxConvexVerts = 1 << 15,
					 int maxFacesPerShape = 64)
	{
		destroyWorld();
		m_upAxis = upAxis;
		b4_Config cfg;
		cfg.m_maxConvexBodies = std::max(64, maxBodies);
		cfg.m_maxConvexShapes = std::max(64, maxShapes);
		cfg.m_maxBroadphasePairs = std::max(4096, maxBodies * 16);
		cfg.m_maxContactCapacity = std::max(1 << 15, maxContacts);
		cfg.m_maxFacesPerShape = std::max(12, maxFacesPerShape);
		cfg.m_maxConvexVertices = std::max(1 << 14, maxConvexVerts);
		cfg.m_maxConvexIndices = std::max(1 << 16, maxConvexVerts * 4);
		cfg.m_maxConvexUniqueEdges = std::max(1 << 14, maxConvexVerts);
		cfg.m_maxCompoundChildShapes = std::max(256, maxCompoundChildren);

		cudaStreamCreate(&m_stream);
		m_bp = createBroadphase(s.broadphase, m_stream);
		m_np = new b4_GpuNarrowPhaseCUDA(cfg, m_stream);
		m_pipeline = new b4_GpuRigidBodyPipelineCUDA(m_np, m_bp, cfg, m_stream);
		m_pipeline->setBatchingMode(B4_BATCHING_PARALLEL);
		m_pipeline->setSolverGridDimensions(32, 16, 32);
#ifndef B4_CPU
		m_pipeline->setUseStepGraph(true);
#endif
		m_hasAppliedSolver = false;
		applySolverSettings(s);
	}

	void destroyWorld()
	{
		m_visuals.clear();
		delete m_pipeline;
		delete m_np;
		delete m_bp;
		if (m_stream) cudaStreamDestroy(m_stream);
		m_pipeline = nullptr;
		m_np = nullptr;
		m_bp = nullptr;
		m_stream = nullptr;
		m_groundBody = -1;
		m_hasAppliedSolver = false;
	}

	void applySolverSettings(const SolverSettings& s)
	{
		if (!m_pipeline) return;
		if (m_hasAppliedSolver && s.substeps == m_appliedSolver.substeps &&
			s.pushIterations == m_appliedSolver.pushIterations &&
			s.relaxIterations == m_appliedSolver.relaxIterations && s.nesterov == m_appliedSolver.nesterov &&
			s.gravity == m_appliedSolver.gravity)
		{
			return;
		}
		float g[3] = {0.f, 0.f, 0.f};
		g[m_upAxis] = -s.gravity;
		m_pipeline->setGravity(g);
		auto o = m_pipeline->getPgsContactSolver()->getOptions();
		o.substeps = std::max(1, s.substeps);
		o.pushIterations = std::max(1, s.pushIterations);
		o.relaxIterations = std::max(0, s.relaxIterations);
		o.nesterov = s.nesterov && (o.substeps <= 4);
		o.jointHertz = 30.f;
		o.jointDampingRatio = 1.5f;
		m_pipeline->getPgsContactSolver()->setOptions(o);
		m_appliedSolver = s;
		m_hasAppliedSolver = true;
	}

	int addBoxShape(ExampleScene& scene, float hx, float hy, float hz, int& visShape)
	{
		const float verts[8 * 4] = {
			-hx, -hy, -hz, 0, hx, -hy, -hz, 0, -hx, hy, -hz, 0, hx, hy, -hz, 0,
			-hx, -hy,  hz, 0, hx, -hy,  hz, 0, -hx, hy,  hz, 0, hx, hy,  hz, 0,
		};
		const float scale[4] = {1, 1, 1, 1};
		const int col = m_np->registerConvexHullShape(verts, 4 * sizeof(float), 8, scale);
		visShape = scene.registerBox(hx, hy, hz);
		return col;
	}

	int addSphereShape(ExampleScene& scene, float radius, int& visShape)
	{
		const int col = m_np->registerSphereShape(radius);
		visShape = scene.registerSphere(radius);
		return col;
	}

	int addCapsuleShape(ExampleScene& scene, float radius, float halfHeight, int& visShape)
	{
		const int col = m_np->registerCapsuleShape(radius, halfHeight);
		visShape = scene.registerCapsule(radius, halfHeight, 1);
		return col;
	}

	int addBody(ExampleScene& scene, float mass, Vec3 pos, Quat quat, int colShape, int visShape, Vec3 color,
				float pickRadius, float friction = 0.6f, float restitution = 0.05f)
	{
		const float p[4] = {pos.x, pos.y, pos.z, 0.f};
		const float q[4] = {quat.x, quat.y, quat.z, quat.w};
		const int b = m_pipeline->registerPhysicsInstance(mass, p, q, colShape, 0, false);
		auto& bd = m_np->getInternalData()->m_bodyBufferCPU->at(b);
		bd.m_frictionCoeff = friction;
		bd.m_restituitionCoeff = restitution;
		const int inst = (visShape >= 0) ? scene.addInstance(visShape, pos, quat, color) : -1;
		if (inst >= 0) scene.bindBodyInstance(b, inst);
		m_visuals.push_back(BodyVisual{b, inst, pickRadius, mass > 0.f});
		return b;
	}

	void addGround(ExampleScene& scene, float halfXZ = 40.f, float halfY = 1.f)
	{
		int unusedVis = -1;
		const int col = addBoxShape(scene, halfXZ, halfY, halfXZ, unusedVis);
		const int marbleTex = scene.registerMarbleTexture(512);
		const float tilePeriod = 4.f;
		const float texScale = std::max(1.f, (2.f * halfXZ) / tilePeriod);
		const int vis = (marbleTex >= 0) ? scene.registerTexturedBox(halfXZ, halfY, halfXZ, marbleTex, texScale)
										 : unusedVis;
		if (marbleTex >= 0)
		{
			scene.setShapeMaterial(vis, MaterialType::Lambertian, 0.08f);
			scene.setShapeCoat(vis, 0.22f, 0.015f, 0.65f);
		}
		const Vec3 tint = (marbleTex >= 0) ? Vec3(0.76f, 0.80f, 0.86f) : Vec3(0.56f, 0.60f, 0.66f);
		m_groundPos = Vec3(0.f, -halfY, 0.f);
		m_groundBody = addBody(scene, 0.f, m_groundPos, Quat(), col, vis, tint, 0.f, std::sqrt(0.7f), 0.05f);
	}

	void uploadWorld(ExampleScene& scene)
	{
		m_np->writeAllBodiesToGpu();
		m_bp->writeAabbsToGpu();
		m_pipeline->writeAllInstancesToGpu();
		scene.commitTransforms();
	}

	void syncScene(ExampleContext& ctx)
	{
		const bool zeroCopy = ctx.scene->syncBodiesFromGpu(m_np->getBodiesGpu(), int(m_visuals.size()), m_stream);
		if (!zeroCopy)
		{
			cudaStreamSynchronize(m_stream);
			m_np->readbackAllBodiesToCpu();
			const b4_RigidBodyData* bodies = m_np->getBodiesCpu();
			for (const auto& v : m_visuals)
			{
				if (!v.dynamic || v.instIdx < 0) continue;
				const auto& b = bodies[v.bodyIdx];
				ctx.scene->setTransform(v.instIdx, Vec3(b.m_pos.x, b.m_pos.y, b.m_pos.z),
										Quat(b.m_quat.x, b.m_quat.y, b.m_quat.z, b.m_quat.w));
			}
			ctx.scene->commitTransforms();
			ctx.contactCount = m_np->getNumContactsGpu();
		}
		else
		{
			ctx.contactCount = 0;
		}
		ctx.bodyCount = int(m_visuals.size());

		if (m_pipeline && ctx.solver->showDebugLines)
		{
			float wa[3], wt[3];
			if (m_pipeline->getPickSegment(wa, wt, false))
				ctx.scene->drawLine(Vec3(wa[0], wa[1], wa[2]), Vec3(wt[0], wt[1], wt[2]), Vec3(0.2f, 0.95f, 0.45f),
									3.f);
		}
	}

	void stepAndSync(ExampleContext& ctx, float dt)
	{
		if (!m_pipeline) return;
		applySolverSettings(*ctx.solver);
		m_pipeline->stepSimulation(dt);
		syncScene(ctx);
	}

	bool onPick(ExampleContext&, Vec3 ro, Vec3 rd, float& hitDist) override
	{
		if (!m_pipeline) return false;
		const float o[3] = {ro.x, ro.y, ro.z};
		const float d[3] = {rd.x, rd.y, rd.z};
		const float dist = m_pipeline->startPick(o, d, 2000.f, m_groundBody);
		if (dist <= 0.f) return false;
		hitDist = dist;
		return true;
	}

	void onDrag(ExampleContext&, Vec3 ro, Vec3 rd, float hitDist) override
	{
		if (!m_pipeline) return;
		const float o[3] = {ro.x, ro.y, ro.z};
		const float d[3] = {rd.x, rd.y, rd.z};
		m_pipeline->dragPick(o, d, hitDist);
	}

	void onRelease(ExampleContext&) override
	{
		if (m_pipeline) m_pipeline->stopPick();
	}

	const char* helpText() const override { return "Right-drag any dynamic body to grab and fling it."; }

	cudaStream_t m_stream = nullptr;
	b4_GpuBroadphaseInterfaceCUDA* m_bp = nullptr;
	b4_GpuNarrowPhaseCUDA* m_np = nullptr;
	b4_GpuRigidBodyPipelineCUDA* m_pipeline = nullptr;
	std::vector<BodyVisual> m_visuals;
	int m_groundBody = -1;
	int m_upAxis = 1;
	Vec3 m_groundPos;
	SolverSettings m_appliedSolver;
	bool m_hasAppliedSolver = false;
};

}  // namespace b4
