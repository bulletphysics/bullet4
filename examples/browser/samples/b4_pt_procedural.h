// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// b4_pt_procedural.h: Exact C++ ports of the procedural Path Tracer scenes from pathtracer_demo.py
// and pathtracer_chess.py (NVIDIA Warp-OptiX, Apache-2.0):
//   - Marble Atrium (built-in)
//   - Hotel Lobby (built-in, with bookmatched Calacatta marble, brass joinery, chandelier, and crystal sphere)
//   - Chess Set (built-in, wood or glass & gold pieces, 4 seamless 512x512 growth-ring wood textures)
#pragma once

#include "b4_pt_loaders.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include <tuple>
#include <vector>

namespace b4
{
namespace pt
{
namespace detail
{
constexpr double kTau = 6.283185307179586476925286766559;

struct D3
{
	double x = 0.0, y = 0.0, z = 0.0;
};
inline D3 operator+(D3 a, D3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline D3 operator-(D3 a, D3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline D3 operator*(double s, D3 a) { return {s * a.x, s * a.y, s * a.z}; }
inline double ddot(D3 a, D3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline D3 dcross(D3 a, D3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline double dnorm(D3 a) { return std::sqrt(ddot(a, a)); }

// ============================================================================
// 1. Marble Atrium & Hotel Lobby (exact port of pathtracer_demo.py)
// ============================================================================

inline std::map<std::string, std::vector<unsigned char>> makeAtriumTextures(bool hotel)
{
	constexpr int N = 512;
	std::mt19937_64 rng(76);
	std::uniform_real_distribution<double> uDist(-1.0, 1.0);
	std::normal_distribution<double> nDist(0.0, 0.022);

	auto makeGrid = [&](int nx, int ny) {
		std::vector<double> g(size_t(ny) * size_t(nx));
		for (double& v : g) v = uDist(rng);
		return g;
	};
	auto sampleGrid = [](const std::vector<double>& g, int nx, int ny, double u, double v) {
		double x = u * double(nx), y = v * double(ny);
		int ix = int(std::floor(x)), iy = int(std::floor(y));
		double fx = x - double(ix), fy = y - double(iy);
		fx = fx * fx * (3.0 - 2.0 * fx);
		fy = fy * fy * (3.0 - 2.0 * fy);
		int x0 = ((ix % nx) + nx) % nx, x1 = (x0 + 1) % nx;
		int y0 = ((iy % ny) + ny) % ny, y1 = (y0 + 1) % ny;
		const double a = g[size_t(y0) * size_t(nx) + size_t(x0)] * (1.0 - fx) +
						 g[size_t(y0) * size_t(nx) + size_t(x1)] * fx;
		const double b = g[size_t(y1) * size_t(nx) + size_t(x0)] * (1.0 - fx) +
						 g[size_t(y1) * size_t(nx) + size_t(x1)] * fx;
		return a * (1.0 - fy) + b * fy;
	};

	std::vector<double> fine(size_t(N) * N);
	for (double& v : fine) v = nDist(rng);

	// Grids in exact same RNG consumption order as atrium_textures()
	auto gP1 = makeGrid(6, 6), gP2 = makeGrid(35, 32), gP3 = makeGrid(95, 4);
	auto gM1 = makeGrid(4, 5), gM2 = makeGrid(17, 15), gM3 = makeGrid(68, 64);
	auto gM4 = makeGrid(6, 4), gM5 = makeGrid(24, 21), gM6 = makeGrid(64, 69);
	auto gL1 = makeGrid(9, 5), gL2 = makeGrid(29, 19), gL3 = makeGrid(75, 68);
	auto gU1 = makeGrid(4, 3), gU2 = makeGrid(15, 3);
	auto gG1 = makeGrid(24, 2), gG2 = makeGrid(110, 4), gG3 = makeGrid(225, 6);

	std::vector<double> gH1, gH2, gH3, gH4, gH5, gH6;
	if (hotel)
	{
		gH1 = makeGrid(4, 4);
		gH2 = makeGrid(13, 11);
		gH3 = makeGrid(43, 32);
		gH4 = makeGrid(112, 93);
		gH5 = makeGrid(6, 5);
		gH6 = makeGrid(9, 8);
	}

	std::map<std::string, std::vector<unsigned char>> out;
	const char* names[6] = {"stone", "calcite", "wall", "floor", "oak", "walnut"};
	for (const char* nm : names) out[nm].resize(size_t(N) * N * 3u);

	auto putTint = [](std::vector<unsigned char>& dst, size_t idx, double r, double g, double b, double val) {
		dst[idx + 0] = static_cast<unsigned char>(std::clamp(r * val, 0.0, 255.0));
		dst[idx + 1] = static_cast<unsigned char>(std::clamp(g * val, 0.0, 255.0));
		dst[idx + 2] = static_cast<unsigned char>(std::clamp(b * val, 0.0, 255.0));
	};

	for (int row = 0; row < N; ++row)
	{
		const double v = double(row) / double(N);
		for (int col = 0; col < N; ++col)
		{
			const double u = double(col) / double(N);
			const size_t i = size_t(row) * N + size_t(col);
			const size_t px = i * 3u;
			const double f = fine[i];

			const double plaster = 0.98 + 0.018 * sampleGrid(gP1, 6, 6, u, v) +
								   0.025 * sampleGrid(gP2, 35, 32, u, v) + 0.024 * sampleGrid(gP3, 95, 4, u, v) + f;
			putTint(out["stone"], px, 217, 218, 219, plaster);
			putTint(out["calcite"], px, 249, 247, 242, plaster);
			putTint(out["wall"], px, 142, 143, 145, plaster);

			const double tile = std::floor(4.0 * u) + 4.0 * std::floor(4.0 * v);
			const double x = u + tile * 0.273 + 0.13 * sampleGrid(gM1, 4, 5, u, v) +
							 0.033 * sampleGrid(gM2, 17, 15, u, v) + 0.008 * sampleGrid(gM3, 68, 64, u, v);
			const double y = v + tile * 0.173 + 0.07 * sampleGrid(gM4, 6, 4, u, v) +
							 0.027 * sampleGrid(gM5, 24, 21, u, v) + 0.006 * sampleGrid(gM6, 64, 69, u, v);
			const double layer = sampleGrid(gL1, 9, 5, x, y) + 0.18 * sampleGrid(gL2, 29, 19, x, y) +
								 0.045 * sampleGrid(gL3, 75, 68, u, v);
			const double veins = std::exp(-8.0 * std::fabs(layer)) + 0.45 * std::exp(-20.0 * std::fabs(layer - 0.19));
			const double grout = (std::min(std::fmod(u, 0.25), std::fmod(v, 0.25)) < 1.0 / 512.0) ? 1.0 : 0.0;
			const double marble = 0.99 - 0.105 * veins + 0.037 * layer + f - 0.03 * grout;
			putTint(out["floor"], px, 228, 221, 212, marble);

			const double gu = u + 0.017 * sampleGrid(gU1, 4, 3, u, v) + 0.003 * sampleGrid(gU2, 15, 3, u, v);
			const double grain = 0.97 + 0.06 * sampleGrid(gG1, 24, 2, gu, v) +
								 0.047 * sampleGrid(gG2, 110, 4, gu, v) + 0.034 * sampleGrid(gG3, 225, 6, gu, v) + f;
			putTint(out["oak"], px, 174, 148, 99, grain);
			putTint(out["walnut"], px, 104, 72, 47, grain);

			if (hotel)
			{
				const double folded = std::fabs(2.0 * u - 1.0);
				const double warp = 0.14 * sampleGrid(gH1, 4, 4, folded, v) +
									0.042 * sampleGrid(gH2, 13, 11, folded, v) +
									0.012 * sampleGrid(gH3, 43, 32, folded, v) +
									0.004 * sampleGrid(gH4, 112, 93, folded, v);
				const double strata = 1.25 * folded - 1.85 * v + warp;
				double modv = std::fmod(strata + 0.5, 1.0);
				if (modv < 0.0) modv += 1.0;
				const double dist = std::fabs(modv - 0.5);
				const double vein = std::exp(-dist * 32.0) + 0.40 * std::exp(-std::fabs(dist - 0.044) * 85.0);
				const double iv = 0.985 + 0.042 * sampleGrid(gH5, 6, 5, folded, v);
				const double gold =
					std::exp(-std::fabs(dist - 0.070) * 110.0) * (0.5 + 0.45 * sampleGrid(gH6, 9, 8, folded, v));
				const double cut = (std::min(std::fmod(u, 0.5), std::fmod(v, 0.5)) < 1.0 / 512.0) ? 1.0 : 0.0;
				auto& fl = out["floor"];
				fl[px + 0] = static_cast<unsigned char>(std::clamp(222.0 * iv - vein * 98.0 - gold * 28.0 - cut * 17.0, 0.0, 255.0));
				fl[px + 1] = static_cast<unsigned char>(std::clamp(215.0 * iv - vein * 94.0 - gold * 44.0 - cut * 17.0, 0.0, 255.0));
				fl[px + 2] = static_cast<unsigned char>(std::clamp(202.0 * iv - vein * 82.0 - gold * 61.0 - cut * 17.0, 0.0, 255.0));
			}
		}
	}
	return out;
}

class AtriumBuilder
{
public:
	struct Part
	{
		std::vector<float> verts;
		std::vector<int> idx;
	};
	std::map<std::string, Part> parts;

	void face(const std::string& mat, const std::vector<D3>& pts, double scale = 3.0, int along = -1)
	{
		if (pts.size() < 3) return;
		const D3 ab = pts[1] - pts[0], ac = pts[2] - pts[0];
		const D3 cr = dcross(ab, ac);
		const double len = dnorm(cr);
		if (len < 1e-12) return;
		const D3 n = (1.0 / len) * cr;
		int axis = 0;
		if (std::fabs(n.y) > std::fabs(n.x) && std::fabs(n.y) >= std::fabs(n.z)) axis = 1;
		else if (std::fabs(n.z) > std::fabs(n.x) && std::fabs(n.z) > std::fabs(n.y)) axis = 2;
		int uAx = (axis == 0) ? 2 : 0;
		int vAx = (axis == 1) ? 2 : 1;
		if (uAx == along) std::swap(uAx, vAx);

		auto comp = [](D3 p, int a) { return a == 0 ? p.x : (a == 1 ? p.y : p.z); };
		auto& part = parts[mat];
		const int start = int(part.verts.size() / 9);
		for (const auto& pt : pts)
		{
			part.verts.insert(part.verts.end(), {float(pt.x), float(pt.y), float(pt.z), 1.f, float(n.x), float(n.y),
												 float(n.z), float(comp(pt, uAx) / scale), float(comp(pt, vAx) / scale)});
		}
		for (size_t k = 1; k + 1 < pts.size(); ++k)
			part.idx.insert(part.idx.end(), {start, start + int(k), start + int(k) + 1});
	}

	void box(const std::string& mat, double x0, double x1, double y0, double y1, double z0, double z1, int along = -1,
			 const std::string& bottom = "")
	{
		face(mat, {{x0, y0, z1}, {x1, y0, z1}, {x1, y1, z1}, {x0, y1, z1}}, 3.0, along);
		face(mat, {{x1, y0, z0}, {x0, y0, z0}, {x0, y1, z0}, {x1, y1, z0}}, 3.0, along);
		face(mat, {{x0, y0, z0}, {x0, y0, z1}, {x0, y1, z1}, {x0, y1, z0}}, 3.0, along);
		face(mat, {{x1, y0, z1}, {x1, y0, z0}, {x1, y1, z0}, {x1, y1, z1}}, 3.0, along);
		face(mat, {{x0, y1, z1}, {x1, y1, z1}, {x1, y1, z0}, {x0, y1, z0}}, 3.0, along);
		face(bottom.empty() ? mat : bottom, {{x0, y0, z0}, {x1, y0, z0}, {x1, y0, z1}, {x0, y0, z1}}, 3.0, along);
	}

	void column(const std::string& mat, double x, double z, double r, double bottom, double top, int sides)
	{
		std::vector<std::pair<double, double>> ring(static_cast<size_t>(sides));
		for (int k = 0; k < sides; ++k)
		{
			const double a = kTau * double(k) / double(sides);
			ring[size_t(k)] = {x + r * std::cos(a), z + r * std::sin(a)};
		}
		for (int k = 0; k < sides; ++k)
		{
			const auto [ax, az] = ring[size_t(k)];
			const auto [bx, bz] = ring[size_t((k + sides - 1) % sides)];
			face(mat, {{ax, bottom, az}, {bx, bottom, bz}, {bx, top, bz}, {ax, top, az}});
		}
		std::vector<D3> cap;
		cap.reserve(size_t(sides));
		for (int k = sides - 1; k >= 0; --k) cap.push_back({ring[size_t(k)].first, top, ring[size_t(k)].second});
		face(mat, cap);
	}

	void sculpture()
	{
		const double x = 7.84, y = 3.50, z = -11.56, r = 1.95;
		auto pt = [&](double lat, double lon) -> D3 {
			return {x + r * std::cos(lat) * std::cos(lon), y + r * std::sin(lat),
					z + r * std::cos(lat) * std::sin(lon)};
		};
		std::vector<double> rings;
		for (int a = -70; a < 90; a += 10) rings.push_back(double(a) * double(kPi) / 180.0);
		for (int k = 0; k < 32; ++k)
		{
			const double a = kTau * double(k) / 32.0, b = kTau * double(k + 1) / 32.0;
			for (size_t ri = 0; ri + 1 < rings.size(); ++ri)
				face("orb", {pt(rings[ri], b), pt(rings[ri], a), pt(rings[ri + 1], a), pt(rings[ri + 1], b)});
			face("orb", {pt(rings.back(), b), pt(rings.back(), a), {x, y + r, z}});
		}
		std::vector<D3> seat;
		for (int k = 0; k < 32; ++k) seat.push_back(pt(rings.front(), kTau * double(k) / 32.0));
		face("orb", seat);
	}

	void furnishHotel()
	{
		face("polish", {{-3, .009, 8}, {19.5, .009, 8}, {19.5, .009, -27}, {-3, .009, -27}});
		for (double x : {1.90, 2.02, 13.60, 13.72}) box("brass", x, x + .026, .010, .014, -26.95, 8);
		for (double z : {-7.86, -11.6, -15.35, -19.1, -22.85, -26.5})
		{
			column("brass", 1.015, z, .413, .018, .14, 36);
			column("brass", 1.015, z, .413, 4.13, 4.29, 36);
		}
		for (int x = 2; x < 15; ++x) box("brass", x, x + .035, 5.43, 6.15, -17.97, -17.93);
		box("brass", 1.63, 14.3, 6.14, 6.19, -17.99, -17.91);
		for (int z = -17; z < -11; ++z) box("brass", 14.17, 14.21, 5.43, 6.15, z, z + .035);
		box("brass", 14.15, 14.23, 6.14, 6.19, -17.99, -12);

		for (double z : {-10.8, -8.4, -6.0, -3.6, -1.2, 1.2, 3.6, 6.0})
		{
			box("walnut", 19.39, 19.49, .14, 10.3, z - 1.18, z + 1.18);
			box("brass", 19.374, 19.39, .14, 10.3, z - 1.16, z - 1.13);
			box("brass", 19.36, 19.39, 5.0, 6.38, z - .15, z + .15);
			for (double off : {-.085, .085}) column("opal", 19.31, z + off, .045, 5.08, 6.30, 12);
		}
		for (double z : {-24.0, -13.2, -8.9, -4.6, -0.3})
		{
			box("brass", -2.99, -2.9, 1.48, 2.4, z - .17, z + .17);
			column("opal", -2.85, z, .09, 1.56, 2.32, 16);
		}

		const double cx = 7.84, cz = -11.56;
		for (auto [radius, y] : std::array<std::pair<double, double>, 2>{{{2.1, 7.50}, {1.26, 6.94}}})
		{
			auto arc = [&](double r, double h, double a) -> D3 { return {cx + r * std::cos(a), h, cz + r * std::sin(a)}; };
			const double inside = radius - 0.10;
			for (int k = 0; k < 80; ++k)
			{
				const double a = kTau * double(k) / 80.0, b = kTau * double(k + 1) / 80.0;
				face("brass", {arc(radius, y, b), arc(radius, y, a), arc(radius, y + .11, a), arc(radius, y + .11, b)});
				face("brass", {arc(inside, y, a), arc(inside, y, b), arc(inside, y + .11, b), arc(inside, y + .11, a)});
				face("brass", {arc(inside, y + .11, a), arc(inside, y + .11, b), arc(radius, y + .11, b), arc(radius, y + .11, a)});
				face("opal", {arc(inside, y, b), arc(inside, y, a), arc(radius, y, a), arc(radius, y, b)});
			}
			for (int k = 0; k < 3; ++k)
			{
				const double a = kTau * double(k) / 3.0 + 0.45;
				column("cable", cx + radius * std::cos(a), cz + radius * std::sin(a), .030, y + .11, 11.05, 16);
			}
		}

		box("calcite", 1.64, 6.56, .012, .25, -25.51, -24.70);
		box("walnut", 1.6, 6.6, .25, 1.18, -25.55, -24.45);
		box("walnut", 1.6, 6.6, .14, .25, -24.53, -24.45);
		face("kick_light", {{1.68, .025, -24.695}, {6.52, .025, -24.695}, {6.52, .165, -24.695}, {1.68, .165, -24.695}});
		for (int k = 0; k < 46; ++k)
		{
			const double x = 1.62 + double(k) * 0.108;
			box("oak", x, x + .065, .14, 1.11, -24.46, -24.40);
		}
		box("calcite", 1.48, 6.72, 1.14, 1.26, -25.62, -24.34);
		for (double x : {2.15, 5.85})
		{
			column("brass", x, -24.96, .11, 1.26, 1.31, 24);
			column("brass", x, -24.96, .028, 1.31, 1.60, 16);
			column("opal", x, -24.96, .18, 1.60, 1.74, 32);
		}

		for (auto [x, z] : std::array<std::pair<double, double>, 3>{{{2.72, -5.1}, {10.15, -5.45}, {11.15, -22.6}}})
		{
			box("brass", x + .16, x + 2.12, .018, .14, z - .79, z - .12);
			box("leather", x, x + 2.28, .14, .31, z - .91, z);
			for (int k = 0; k < 3; ++k)
			{
				const double left = x + double(k) * 0.76 + 0.015;
				box("velvet", left, left + .732, .31, .48, z - .72, z - .018);
				box("velvet", left, left + .732, .34, .84, z - .91, z - .725);
			}
			box("leather", x - .065, x + .045, .27, .66, z - .91, z - .035);
			box("leather", x + 2.24, x + 2.35, .27, .66, z - .91, z - .035);
		}

		for (auto [px, pz] : std::array<std::pair<double, double>, 3>{{{1.83, -16.6}, {12.85, -8.15}, {7.5, -24.5}}})
		{
			column("brass", px, pz, .30, .015, .52, 36);
			column("soil", px, pz, .286, .52, .525, 32);
			for (int leaf = 0; leaf < 12; ++leaf)
			{
				const double az = double(leaf) * 2.40;
				const double reach = .57 + .18 * std::sin(double(leaf) * 5.12);
				const double rise = .83 + .34 * std::cos(double(leaf) * 1.49);
				auto frond = [&](double t, double w) -> D3 {
					const double d = reach * t * t;
					return {px + d * std::cos(az) - w * std::sin(az), .51 + rise * std::sin(2.05 * t),
							pz + d * std::sin(az) + w * std::cos(az)};
				};
				for (int k = 0; k < 7; ++k)
				{
					const double t = double(k) / 7.0, u = double(k + 1) / 7.0;
					const double w0 = .07 * std::sin(double(kPi) * t), w1 = .07 * std::sin(double(kPi) * u);
					std::vector<D3> c = {frond(t, -w0), frond(u, -w1), frond(u, w1), frond(t, w0)};
					if (k == 0) c.pop_back();
					if (k == 6) c.erase(c.begin() + 2);
					face("foliage", c);
				}
			}
		}
	}
};

// ============================================================================
// 2. Procedural Chess Set (exact port of pathtracer_chess.py)
// ============================================================================

struct ChessMeshData
{
	std::vector<D3> p;
	std::vector<std::array<int, 3>> t;
	std::vector<D3> n;
	std::vector<std::array<double, 2>> uv;
};

inline ChessMeshData smoothNormals(ChessMeshData m)
{
	std::map<std::tuple<long long, long long, long long>, int> weldMap;
	std::vector<int> welded(m.p.size(), 0);
	int nUnique = 0;
	for (size_t i = 0; i < m.p.size(); ++i)
	{
		const auto key = std::make_tuple(static_cast<long long>(std::llround(m.p[i].x * 1e6)),
										 static_cast<long long>(std::llround(m.p[i].y * 1e6)),
										 static_cast<long long>(std::llround(m.p[i].z * 1e6)));
		auto it = weldMap.find(key);
		if (it == weldMap.end())
		{
			weldMap[key] = nUnique;
			welded[i] = nUnique++;
		}
		else
			welded[i] = it->second;
	}
	std::vector<D3> acc(size_t(nUnique), {0, 0, 0});
	for (const auto& tri : m.t)
	{
		const D3 fn = dcross(m.p[size_t(tri[1])] - m.p[size_t(tri[0])], m.p[size_t(tri[2])] - m.p[size_t(tri[0])]);
		for (int c = 0; c < 3; ++c) acc[size_t(welded[size_t(tri[c])])] = acc[size_t(welded[size_t(tri[c])])] + fn;
	}
	for (auto& v : acc)
	{
		const double l = std::max(dnorm(v), 1e-20);
		v = (1.0 / l) * v;
	}
	m.n.resize(m.p.size());
	for (size_t i = 0; i < m.p.size(); ++i) m.n[i] = acc[size_t(welded[i])];
	return m;
}

inline ChessMeshData chessLathe(std::vector<std::pair<double, double>> prof, int segments = 64, bool roundProfile = true)
{
	for (int pass = 0; pass < (roundProfile ? 2 : 0); ++pass)
	{
		std::vector<std::pair<double, double>> nxt;
		nxt.push_back(prof.front());
		for (size_t i = 0; i + 1 < prof.size(); ++i)
		{
			const auto [r0, y0] = prof[i];
			const auto [r1, y1] = prof[i + 1];
			nxt.push_back({0.8 * r0 + 0.2 * r1, 0.8 * y0 + 0.2 * y1});
			nxt.push_back({0.2 * r0 + 0.8 * r1, 0.2 * y0 + 0.8 * y1});
		}
		nxt.push_back(prof.back());
		prof = std::move(nxt);
	}
	const size_t P = prof.size();
	std::vector<std::pair<double, double>> tang(P);
	for (size_t i = 0; i < P; ++i)
	{
		double dr, dy;
		if (i == 0) { dr = prof[1].first - prof[0].first; dy = prof[1].second - prof[0].second; }
		else if (i + 1 == P) { dr = prof[P - 1].first - prof[P - 2].first; dy = prof[P - 1].second - prof[P - 2].second; }
		else { dr = 0.5 * (prof[i + 1].first - prof[i - 1].first); dy = 0.5 * (prof[i + 1].second - prof[i - 1].second); }
		const double l = std::max(std::hypot(dr, dy), 1e-12);
		tang[i] = {dr / l, dy / l};
	}
	auto sgn = [](double x) { return (x > 0.0) ? 1.0 : ((x < 0.0) ? -1.0 : 0.0); };
	tang[0] = {sgn(tang[0].first), 0.0};
	tang[P - 1] = {sgn(tang[P - 1].first), 0.0};

	double yMin = prof[0].second, yMax = prof[0].second;
	for (const auto& [r, y] : prof) { yMin = std::min(yMin, y); yMax = std::max(yMax, y); }
	const double ySpan = std::max(1e-9, yMax - yMin);

	ChessMeshData out;
	const size_t nQuads = (P - 1) * size_t(segments);
	out.p.reserve(nQuads * 4);
	out.n.reserve(nQuads * 4);
	out.uv.reserve(nQuads * 4);
	out.t.reserve(nQuads * 2);

	for (size_t k = 0; k + 1 < P; ++k)
	{
		for (int j = 0; j < segments; ++j)
		{
			const int start = int(out.p.size());
			const size_t ptIdx[4] = {k, k + 1, k + 1, k};
			const int stIdx[4] = {j, j, j + 1, j + 1};
			for (int q = 0; q < 4; ++q)
			{
				const double ang = kTau * double(stIdx[q]) / double(segments);
				const double ca = std::cos(ang), sa = std::sin(ang);
				const auto [r, y] = prof[ptIdx[q]];
				const auto [dr, dy] = tang[ptIdx[q]];
				out.p.push_back({r * ca, y, r * sa});
				out.n.push_back({dy * ca, -dr, dy * sa});
				out.uv.push_back({double(stIdx[q]) / double(segments), (y - yMin) / ySpan});
			}
			if (prof[k + 1].first > 0.0) out.t.push_back({start + 0, start + 1, start + 2});
			if (prof[k].first > 0.0) out.t.push_back({start + 0, start + 2, start + 3});
		}
	}
	return out;
}

inline ChessMeshData chessExtrude(const std::vector<std::pair<double, double>>& pts, double depth)
{
	auto cross2 = [&](int a, int b, int c) {
		const double ax = pts[size_t(b)].first - pts[size_t(a)].first;
		const double ay = pts[size_t(b)].second - pts[size_t(a)].second;
		const double bx = pts[size_t(c)].first - pts[size_t(a)].first;
		const double by = pts[size_t(c)].second - pts[size_t(a)].second;
		return ax * by - ay * bx;
	};
	std::vector<int> rem(pts.size());
	std::iota(rem.begin(), rem.end(), 0);
	std::vector<std::array<int, 3>> faces;
	while (rem.size() > 3)
	{
		bool clipped = false;
		for (size_t k = 0; k < rem.size(); ++k)
		{
			const int a = rem[(k + rem.size() - 1) % rem.size()];
			const int b = rem[k];
			const int c = rem[(k + 1) % rem.size()];
			if (cross2(a, b, c) <= 1e-10) continue;
			bool inside = false;
			for (int q : rem)
			{
				if (q == a || q == b || q == c) continue;
				if (cross2(a, b, q) >= -1e-10 && cross2(b, c, q) >= -1e-10 && cross2(c, a, q) >= -1e-10)
				{
					inside = true;
					break;
				}
			}
			if (inside) continue;
			faces.push_back({a, b, c});
			rem.erase(rem.begin() + ptrdiff_t(k));
			clipped = true;
			break;
		}
		if (!clipped) break;
	}
	if (rem.size() == 3) faces.push_back({rem[0], rem[1], rem[2]});

	double minX = pts[0].first, maxX = pts[0].first, minY = pts[0].second, maxY = pts[0].second;
	for (const auto& [x, y] : pts) { minX = std::min(minX, x); maxX = std::max(maxX, x); minY = std::min(minY, y); maxY = std::max(maxY, y); }
	const double sx = std::max(1e-9, maxX - minX), sy = std::max(1e-9, maxY - minY);

	ChessMeshData out;
	for (int sgn : {-1, 1})
	{
		const int off = int(out.p.size());
		for (const auto& [x, y] : pts)
		{
			out.p.push_back({x, y, double(sgn) * 0.5 * depth});
			out.n.push_back({0, 0, double(sgn)});
			out.uv.push_back({(x - minX) / sx, (y - minY) / sy});
		}
		for (const auto& f : faces)
		{
			if (sgn < 0) out.t.push_back({off + f[2], off + f[1], off + f[0]});
			else out.t.push_back({off + f[0], off + f[1], off + f[2]});
		}
	}
	double perim = 0.0;
	for (size_t i = 0; i < pts.size(); ++i)
	{
		const auto [ax, ay] = pts[i];
		const auto [bx, by] = pts[(i + 1) % pts.size()];
		const double dx = bx - ax, dy = by - ay, l = std::max(std::hypot(dx, dy), 1e-12);
		const D3 nm{dy / l, -dx / l, 0.0};
		const int st = int(out.p.size());
		out.p.push_back({ax, ay, -0.5 * depth}); out.n.push_back(nm); out.uv.push_back({perim, 0.0});
		out.p.push_back({bx, by, -0.5 * depth}); out.n.push_back(nm); out.uv.push_back({perim + l, 0.0});
		out.p.push_back({bx, by,  0.5 * depth}); out.n.push_back(nm); out.uv.push_back({perim + l, depth});
		out.p.push_back({ax, ay,  0.5 * depth}); out.n.push_back(nm); out.uv.push_back({perim, depth});
		out.t.push_back({st, st + 1, st + 2});
		out.t.push_back({st, st + 2, st + 3});
		perim += l;
	}
	return out;
}

inline ChessMeshData chessBeveledExtrude(const std::vector<std::pair<double, double>>& outline, double depth)
{
	const size_t C = outline.size();
	double cx = 0.0, cy = 0.0;
	double minX = outline[0].first, maxX = outline[0].first, minY = outline[0].second, maxY = outline[0].second;
	for (const auto& [x, y] : outline)
	{
		cx += x; cy += y;
		minX = std::min(minX, x); maxX = std::max(maxX, x);
		minY = std::min(minY, y); maxY = std::max(maxY, y);
	}
	cx /= double(C); cy /= double(C);
	const double sx = std::max(1e-9, maxX - minX), sy = std::max(1e-9, maxY - minY);
	std::vector<std::pair<double, double>> inner(C);
	for (size_t i = 0; i < C; ++i)
		inner[i] = {cx + 0.88 * (outline[i].first - cx), cy + 0.88 * (outline[i].second - cy)};

	ChessMeshData base = chessExtrude(inner, depth);
	ChessMeshData out;
	out.p.assign(base.p.begin(), base.p.begin() + ptrdiff_t(2 * C));
	out.uv.assign(base.uv.begin(), base.uv.begin() + ptrdiff_t(2 * C));
	const size_t capTris = 2 * (C - 2);
	out.t.assign(base.t.begin(), base.t.begin() + ptrdiff_t(capTris));

	for (double z : {-depth * 0.28, depth * 0.28})
	{
		for (const auto& [x, y] : outline)
		{
			out.p.push_back({x, y, z});
			out.uv.push_back({(x - minX) / sx, (y - minY) / sy});
		}
	}
	for (auto [first, second] : std::array<std::pair<int, int>, 3>{{{0, int(2 * C)}, {int(2 * C), int(3 * C)}, {int(3 * C), int(C)}}})
	{
		for (size_t i = 0; i < C; ++i)
		{
			const int j = int((i + 1) % C);
			out.t.push_back({first + int(i), first + j, second + j});
			out.t.push_back({first + int(i), second + j, second + int(i)});
		}
	}

	std::vector<std::pair<double, double>> en(C), outward(C);
	for (size_t i = 0; i < C; ++i)
	{
		const auto [ax, ay] = outline[i];
		const auto [bx, by] = outline[(i + 1) % C];
		const double dx = bx - ax, dy = by - ay, l = std::max(std::hypot(dx, dy), 1e-12);
		en[i] = {dy / l, -dx / l};
	}
	for (size_t i = 0; i < C; ++i)
	{
		const auto [e0x, e0y] = en[i];
		const auto [e1x, e1y] = en[(i + C - 1) % C];
		const double ox = e0x + e1x, oy = e0y + e1y, l = std::max(std::hypot(ox, oy), 1e-12);
		outward[i] = {ox / l, oy / l};
	}

	out.n.assign(4 * C, {0, 0, 0});
	for (size_t i = 0; i < C; ++i)
	{
		out.n[i] = {0, 0, -1};
		out.n[C + i] = {0, 0, 1};
		out.n[2 * C + i] = {outward[i].first, outward[i].second, 0};
		out.n[3 * C + i] = {outward[i].first, outward[i].second, 0};
	}
	// Duplicate cap boundaries for beveled walls
	const double invSq2 = 1.0 / std::sqrt(2.0);
	for (size_t i = 0; i < 2 * C; ++i)
	{
		out.p.push_back(out.p[i]);
		out.uv.push_back(out.uv[i]);
		const auto& ow = outward[i % C];
		out.n.push_back({ow.first * invSq2, ow.second * invSq2, (i < C ? -1.0 : 1.0) * invSq2});
	}
	for (size_t ti = capTris; ti < out.t.size(); ++ti)
		for (int k = 0; k < 3; ++k)
			if (out.t[ti][k] < int(2 * C)) out.t[ti][k] += int(4 * C);
	return out;
}

inline ChessMeshData chessTimberBox(D3 size)
{
	const double sz[3] = {size.x, size.y, size.z};
	const double h[3] = {0.5 * size.x, 0.5 * size.y, 0.5 * size.z};
	const int st[3] = {std::max(1, int(std::ceil(sz[0] / 0.25))), std::max(1, int(std::ceil(sz[1] / 0.25))),
					   std::max(1, int(std::ceil(sz[2] / 0.25)))};
	ChessMeshData out;
	for (int ax = 0; ax < 3; ++ax)
	{
		const int u = (ax + 1) % 3, v = (ax + 2) % 3;
		for (int sgn : {-1, 1})
		{
			const int start = int(out.p.size());
			double nrm[3] = {0, 0, 0};
			nrm[ax] = double(sgn);
			const D3 nv{nrm[0], nrm[1], nrm[2]};
			for (int i = 0; i <= st[u]; ++i)
			{
				const double x = -h[u] + 2.0 * h[u] * double(i) / double(st[u]);
				for (int j = 0; j <= st[v]; ++j)
				{
					const double y = -h[v] + 2.0 * h[v] * double(j) / double(st[v]);
					double pt[3] = {0, 0, 0};
					pt[ax] = double(sgn) * h[ax];
					pt[u] = x;
					pt[v] = y;
					out.p.push_back({pt[0], pt[1], pt[2]});
					out.n.push_back(nv);
					out.uv.push_back({0.0, 0.0});
				}
			}
			const int stride = st[v] + 1;
			for (int i = 0; i < st[u]; ++i)
			{
				for (int j = 0; j < st[v]; ++j)
				{
					const int a = start + i * stride + j;
					if (sgn > 0)
					{
						out.t.push_back({a, a + stride, a + stride + 1});
						out.t.push_back({a, a + stride + 1, a + 1});
					}
					else
					{
						out.t.push_back({a + stride + 1, a + stride, a});
						out.t.push_back({a + 1, a + stride + 1, a});
					}
				}
			}
		}
	}
	return out;
}

inline ChessMeshData chessHorseHead()
{
	std::vector<std::array<double, 4>> secs = {
		{0.46, -0.055, 0.0, 0.0},  {0.48, -0.055, 0.18, 0.14}, {0.65, -0.075, 0.24, 0.19},
		{0.85, -0.12, 0.22, 0.18}, {1.05, -0.16, 0.17, 0.13},  {1.20, -0.18, 0.14, 0.11},
		{1.25, 0.08, 0.34, 0.13},  {1.32, 0.08, 0.35, 0.15},   {1.40, 0.04, 0.34, 0.15},
		{1.47, -0.02, 0.27, 0.15}, {1.55, -0.10, 0.17, 0.13},  {1.60, -0.13, 0.10, 0.09},
		{1.63, -0.13, 0.0, 0.0},
	};
	for (int pass = 0; pass < 3; ++pass)
	{
		std::vector<std::array<double, 4>> nxt;
		nxt.push_back(secs.front());
		for (size_t i = 0; i + 1 < secs.size(); ++i)
		{
			std::array<double, 4> a{}, b{};
			for (int c = 0; c < 4; ++c)
			{
				a[c] = 0.75 * secs[i][c] + 0.25 * secs[i + 1][c];
				b[c] = 0.25 * secs[i][c] + 0.75 * secs[i + 1][c];
			}
			nxt.push_back(a);
			nxt.push_back(b);
		}
		nxt.push_back(secs.back());
		secs = std::move(nxt);
	}
	ChessMeshData out;
	constexpr int S = 64;
	for (size_t k = 0; k < secs.size(); ++k)
	{
		const auto [y, cx, rx, rz] = secs[k];
		for (int j = 0; j <= S; ++j)
		{
			const double ang = kTau * double(j) / double(S);
			double px = cx + rx * std::cos(ang), py = y, pz = rz * std::sin(ang);
			py -= 0.30 * std::max(px, 0.0) * std::clamp((py - 1.0) / 0.2, 0.0, 1.0);
			out.p.push_back({px, py, pz});
			out.uv.push_back({double(j) / double(S), double(k) / double(secs.size() - 1)});
		}
	}
	for (size_t k = 0; k + 1 < secs.size(); ++k)
	{
		for (int j = 0; j < S; ++j)
		{
			const int a = int(k) * (S + 1) + j, b = a + S + 1;
			if (k + 2 < secs.size()) out.t.push_back({a, b, b + 1});
			if (k > 0) out.t.push_back({a, b + 1, a + 1});
		}
	}
	return smoothNormals(std::move(out));
}

inline ChessMeshData chessCrown()
{
	ChessMeshData m = chessLathe({{0, 1.60}, {0.16, 1.60}, {0.18, 1.76}, {0.22, 1.88}, {0.28, 2.00},
								  {0.29, 2.035}, {0.26, 2.045}, {0.23, 1.97}, {0.17, 1.82}, {0.13, 1.75}, {0, 1.75}},
								 128, true);
	for (auto& p : m.p)
	{
		const double ang = std::atan2(p.z, p.x);
		const double w = std::pow(std::clamp((p.y - 1.78) / 0.25, 0.0, 1.0), 2.0);
		const double wave = std::cos(8.0 * ang);
		p.y += 0.065 * wave * w;
		p.x *= (1.0 + 0.045 * wave * w);
		p.z *= (1.0 + 0.045 * wave * w);
	}
	return smoothNormals(std::move(m));
}

inline ChessMeshData clipClosedMesh(const ChessMeshData& data, D3 normal, double offset)
{
	normal = (1.0 / std::max(dnorm(normal), 1e-12)) * normal;
	ChessMeshData out;
	struct Vtx { D3 p, n; std::array<double, 2> uv; };
	std::map<std::tuple<long long, long long, long long>, D3> boundary;
	for (const auto& tri : data.t)
	{
		std::vector<Vtx> poly = {
			{data.p[size_t(tri[0])], data.n[size_t(tri[0])], data.uv[size_t(tri[0])]},
			{data.p[size_t(tri[1])], data.n[size_t(tri[1])], data.uv[size_t(tri[1])]},
			{data.p[size_t(tri[2])], data.n[size_t(tri[2])], data.uv[size_t(tri[2])]},
		};
		std::vector<Vtx> clipped;
		for (size_t i = 0; i < poly.size(); ++i)
		{
			const Vtx& a = poly[i];
			const Vtx& b = poly[(i + 1) % poly.size()];
			const double da = ddot(a.p, normal) - offset;
			const double db = ddot(b.p, normal) - offset;
			if (da >= 0.0) clipped.push_back(a);
			if ((da >= 0.0) != (db >= 0.0))
			{
				const double f = da / (da - db);
				D3 ip = a.p + f * (b.p - a.p);
				D3 inrm = a.n + f * (b.n - a.n);
				const auto key = std::make_tuple(static_cast<long long>(std::llround(ip.x * 1e6)),
												 static_cast<long long>(std::llround(ip.y * 1e6)),
												 static_cast<long long>(std::llround(ip.z * 1e6)));
				auto it = boundary.find(key);
				if (it == boundary.end()) boundary[key] = ip;
				else ip = it->second;
				clipped.push_back({ip, inrm, {a.uv[0] + f * (b.uv[0] - a.uv[0]), a.uv[1] + f * (b.uv[1] - a.uv[1])}});
			}
		}
		if (clipped.size() < 3) continue;
		const int st = int(out.p.size());
		for (const auto& v : clipped)
		{
			out.p.push_back(v.p);
			const double nl = std::max(dnorm(v.n), 1e-12);
			out.n.push_back((1.0 / nl) * v.n);
			out.uv.push_back(v.uv);
		}
		for (size_t j = 1; j + 1 < clipped.size(); ++j) out.t.push_back({st, st + int(j), st + int(j) + 1});
	}
	if (!boundary.empty())
	{
		std::vector<D3> pts;
		pts.reserve(boundary.size());
		D3 cen{0, 0, 0};
		for (const auto& [k, pt] : boundary) { pts.push_back(pt); cen = cen + pt; }
		cen = (1.0 / double(pts.size())) * cen;
		D3 ax{1, 0, 0};
		if (std::fabs(normal.y) <= std::fabs(normal.x) && std::fabs(normal.y) <= std::fabs(normal.z)) ax = {0, 1, 0};
		else if (std::fabs(normal.z) < std::fabs(normal.x) && std::fabs(normal.z) < std::fabs(normal.y)) ax = {0, 0, 1};
		D3 u = dcross(normal, ax);
		u = (1.0 / std::max(dnorm(u), 1e-12)) * u;
		D3 v = dcross(normal, u);
		std::sort(pts.begin(), pts.end(), [&](D3 a, D3 b) {
			return std::atan2(ddot(a - cen, v), ddot(a - cen, u)) < std::atan2(ddot(b - cen, v), ddot(b - cen, u));
		});
		const int st = int(out.p.size());
		const D3 capN = (-1.0) * normal;
		out.p.push_back(cen); out.n.push_back(capN); out.uv.push_back({0.0, 0.0});
		for (const auto& pt : pts)
		{
			out.p.push_back(pt); out.n.push_back(capN);
			out.uv.push_back({ddot(pt - cen, u), ddot(pt - cen, v)});
		}
		for (size_t j = 0; j < pts.size(); ++j)
			out.t.push_back({st, st + 1 + int((j + 1) % pts.size()), st + 1 + int(j)});
	}
	return out;
}

inline std::vector<unsigned char> makeWoodTexture(std::array<double, 3> light, std::array<double, 3> dark,
												  int size = 512)
{
	std::mt19937_64 rng(41);
	std::uniform_real_distribution<double> u01(0.0, 1.0);
	auto makeG = [&](int r, int c) {
		std::vector<double> g(size_t(r) * size_t(c));
		for (double& x : g) x = u01(rng);
		return g;
	};
	auto samp = [](const std::vector<double>& g, int rows, int cols, double u, double v) {
		const double x = u * double(cols), y = v * double(rows);
		const int ix = int(x), iy = int(y);
		double fx = x - double(ix), fy = y - double(iy);
		fx = fx * fx * (3.0 - 2.0 * fx);
		fy = fy * fy * (3.0 - 2.0 * fy);
		const int x0 = ix % cols, x1 = (x0 + 1) % cols;
		const int y0 = iy % rows, y1 = (y0 + 1) % rows;
		const double a = g[size_t(y0) * size_t(cols) + size_t(x0)] * (1.0 - fx) +
						 g[size_t(y0) * size_t(cols) + size_t(x1)] * fx;
		const double b = g[size_t(y1) * size_t(cols) + size_t(x0)] * (1.0 - fx) +
						 g[size_t(y1) * size_t(cols) + size_t(x1)] * fx;
		return a * (1.0 - fy) + b * fy;
	};

	auto gW1 = makeG(3, 7), gW2 = makeG(9, 19);
	std::vector<double> gaps(24), centers(24), widths(24), amps(24);
	double gsum = 0.0;
	for (int i = 0; i < 24; ++i) { gaps[size_t(i)] = 0.55 + (1.6 - 0.55) * u01(rng); gsum += gaps[size_t(i)]; }
	double acc = 0.0;
	for (int i = 0; i < 24; ++i)
	{
		acc += gaps[size_t(i)];
		centers[size_t(i)] = acc / gsum;
		widths[size_t(i)] = 0.003 + 0.003 * u01(rng);
		amps[size_t(i)] = 0.8 + 0.2 * u01(rng);
	}
	auto gFib = makeG(5, 140), gCloud = makeG(3, 11), gStr = makeG(9, 29);

	std::vector<unsigned char> rgb(size_t(size) * size_t(size) * 3u);
	for (int row = 0; row < size; ++row)
	{
		const double v = double(row) / double(size);
		for (int col = 0; col < size; ++col)
		{
			const double u = double(col) / double(size);
			const double warped = u + 0.032 * (samp(gW1, 3, 7, u, v) - 0.5) + 0.009 * (samp(gW2, 9, 19, u, v) - 0.5);
			double lines = 0.0, shoulders = 0.0;
			for (int k = 0; k < 24; ++k)
			{
				double d = std::fmod(warped - centers[size_t(k)] + 0.5, 1.0);
				if (d < 0.0) d += 1.0;
				d = std::fabs(d - 0.5);
				const double dw = d / widths[size_t(k)];
				const double dw3 = dw / 3.0;
				lines = std::max(lines, std::exp(-(dw * dw)) * amps[size_t(k)]);
				shoulders = std::max(shoulders, std::exp(-(dw3 * dw3)));
			}
			const double blend = std::clamp(0.08 + 0.17 * samp(gCloud, 3, 11, u, v) +
											0.08 * samp(gFib, 5, 140, u, v) + 0.20 * shoulders +
											0.48 * lines * (0.75 + 0.25 * samp(gStr, 9, 29, u, v)),
											0.0, 1.0);
			const size_t px = (size_t(row) * size_t(size) + size_t(col)) * 3u;
			for (int c = 0; c < 3; ++c)
			{
				const double val = light[size_t(c)] * (1.0 - blend) + dark[size_t(c)] * blend;
				rgb[px + size_t(c)] = static_cast<unsigned char>(std::clamp(val * 255.0, 0.0, 255.0));
			}
		}
	}
	return rgb;
}

inline std::vector<std::array<double, 2>> computeWoodUvs(const std::vector<D3>& pts, int grainAxis, D3 origin)
{
	std::vector<std::array<double, 2>> uvs(pts.size());
	const int t0 = (grainAxis == 0) ? 1 : 0;
	const int t1 = (grainAxis == 2) ? 1 : 2;
	auto comp = [](D3 p, int a) { return a == 0 ? p.x : (a == 1 ? p.y : p.z); };
	for (size_t i = 0; i < pts.size(); ++i)
	{
		const D3 q = pts[i] + origin;
		const double r = std::hypot(comp(q, t0) + 1.7, comp(q, t1) + 0.8);
		uvs[i] = {0.5 * r, 0.5 * comp(q, grainAxis)};
	}
	return uvs;
}

}  // namespace detail

// ============================================================================
// Public procedural scene builders
// ============================================================================

inline int buildAtriumScene(TinyOpenGL3App& app, bool hotel)
{
	using namespace detail;
	auto& renderer = *app.m_renderer;
	AtriumBuilder m;

	m.face("floor", {{-3, 0, 8}, {19.5, 0, 8}, {19.5, 0, -27}, {-3, 0, -27}}, 6.5);
	m.box("wall", -3, 19.5, 0, 11.25, 8, 8.2);
	m.box("wall", -3, 19.5, 11.1, 11.3, -27, 8);

	m.box("wall", -3, .35, 0, 11.1, -27.3, -27);
	m.box("wall", 10.74, 19.5, 0, 11.1, -27.3, -27);
	m.box("wall", .35, 10.74, 9.04, 11.1, -27.3, -27);
	for (double x : {.35, 10.24}) m.box("frame", x, x + .5, 0, 9.04, -27.55, -26.98);
	m.box("frame", .85, 10.24, 8.57, 9.04, -27.55, -26.98);
	m.box("burgundy", .33, .85, 0, 8.6, -35, -27.55);
	m.box("burgundy", 10.24, 10.75, 0, 8.6, -35, -27.55);
	m.box("burgundy", .35, 10.74, 8.58, 8.75, -35, -27.5);
	m.box("burgundy", .35, 10.74, -.2, 0, -35, -27);
	m.box("burgundy", .35, 10.74, 0, 8.6, -35.3, -35);
	m.box("burgundy", .85, 10.24, 8.20, 8.60, -27.55, -27.44);
	m.face("rose_cove", {{.86, 8.20, -27.56}, {10.21, 8.20, -27.56}, {10.21, 8.57, -27.56}, {.86, 8.57, -27.56}});
	for (int k = 0; k < 4; ++k) m.box("burgundy", 1.6, 9.42, 0, (k + 1) * .36, -35, -28.55 - k * .78);
	for (int col = 0; col < 6; ++col)
		for (int row = 0; row < 6; ++row)
		{
			const double x = 1.15 + col * 1.25, y = 1.48 + row * 1.15;
			m.face("rose_edge", {{x, y, -34.96}, {x + 1.18, y, -34.96}, {x + 1.18, y + 1.08, -34.96}, {x, y + 1.08, -34.96}});
			m.face("rose_light", {{x + .06, y + .06, -34.955}, {x + 1.12, y + .06, -34.955},
								  {x + 1.12, y + 1.02, -34.955}, {x + .06, y + 1.02, -34.955}});
		}

	m.box("wall", -3.25, -3, 0, 11.1, -27, -20.15);
	m.box("wall", -3.25, -3, 0, 11.1, -16.7, 8);
	m.box("wall", -3.25, -3, 3.38, 11.1, -20.15, -16.7);
	m.box("frame", -3.27, -3.02, 0, 3.38, -20.15, -16.7);
	m.box("frame", -3.02, -3.01, 0, 3.14, -19.97, -16.88);
	for (auto [za, zb] : std::array<std::pair<double, double>, 3>{{{-27, -20.9}, {-16.4, -15.05}, {-12.35, 8}}})
		m.box("wall", 19.5, 19.8, 0, 11.1, za, zb);
	m.box("wall", 19.5, 19.8, 3.18, 11.1, -20.9, -16.4);
	m.box("wall", 19.5, 19.8, 0, 5.42, -15.05, -12.35);
	m.box("wall", 19.5, 19.8, 8.03, 11.1, -15.05, -12.35);

	struct Alcove { double za, zb, bot, top, end; const char *fin, *lgt; };
	for (const auto& a : std::array<Alcove, 2>{
			 {{-20.9, -16.4, 0, 3.18, 21.75, "amber", "amber_light"},
			  {-15.05, -12.35, 5.42, 8.03, 20.70, "green", "green_light"}}})
	{
		m.box("frame", 19.48, 20.05, a.bot, a.top, a.za, a.za + .18);
		m.box("frame", 19.48, 20.05, a.bot, a.top, a.zb - .18, a.zb);
		m.box("frame", 19.48, 20.05, a.top - .18, a.top, a.za + .18, a.zb - .18);
		m.box(a.fin, 19.5, a.end, a.bot - .12, a.bot, a.za, a.zb);
		m.box(a.fin, 20.05, a.end, a.bot, a.top, a.za, a.za + .18);
		m.box(a.fin, 20.05, a.end, a.bot, a.top, a.zb - .18, a.zb);
		m.box(a.fin, 19.8, a.end, a.top, a.top + .1, a.za, a.zb);
		m.box(a.fin, a.end, a.end + .1, a.bot, a.top, a.za, a.zb);
		m.face(a.lgt, {{a.end - .82, a.top - .04, a.za + .2}, {a.end - .08, a.top - .04, a.za + .2},
					   {a.end - .08, a.top - .04, a.zb - .2}, {a.end - .82, a.top - .04, a.zb - .2}});
	}

	m.box("stone", -3, 1.62, 4.30, 5.43, -27, -7.35);
	m.box("calcite", 1.62, 19.5, 4.30, 5.43, -20.7, -17.9);
	m.box("calcite", 14.12, 19.5, 4.30, 5.43, -17.9, -12.0);
	m.box("stone", 14.61, 19.5, 4.30, 5.43, -12, -11.04);
	m.face("gallery_light", {{1.625, 4.65, -17.85}, {1.625, 4.65, -7.50}, {1.625, 5.12, -7.50}, {1.625, 5.12, -17.85}});

	for (double z : {-7.86, -11.6, -15.35, -19.1, -22.85, -26.5}) m.column("stone", 1.015, z, .395, 0, 4.30, 10);
	for (double z : {-12.35, -16.95, -20.3}) m.box("stone", 14.12, 14.67, 0, 4.3, z - .31, z + .31);

	for (auto [x0, x1, foot] : std::array<std::tuple<double, double, double>, 2>{{{14.61, 14.83, .08}, {14.83, 19.5, -1.45}}})
	{
		m.face("stone", {{x0, 0, -11.04}, {x0, 0, foot}, {x0, 5.43, -11.04}});
		m.face("stone", {{x1, 5.43, -11.04}, {x1, 0, foot}, {x1, 0, -11.04}});
		m.face("stone", {{x0, 0, foot}, {x1, 0, foot}, {x1, 5.43, -11.04}, {x0, 5.43, -11.04}});
	}
	for (auto [za, ya, zb, yb] : std::array<std::array<double, 4>, 2>{{{-17.88, 5.43, -11.04, 5.43}, {-11.04, 5.43, -1.45, 0}}})
	{
		m.face("stone", {{15.07, ya, za}, {15.07, yb, zb}, {15.07, yb + .22, zb}, {15.07, ya + .22, za}});
		m.face("cove_light", {{15.15, ya, za}, {15.15, yb, zb}, {15.15, yb + .22, zb}, {15.15, ya + .22, za}});
		m.face("stone", {{15.07, ya + .22, za}, {15.07, yb + .22, zb}, {15.15, yb + .22, zb}, {15.15, ya + .22, za}});
	}

	m.box("stone", 5.49, 10.16, 0, .39, -13.82, -9.31);
	m.box("stone", 6.04, 9.61, .39, .79, -13.27, -9.86);
	m.column("walnut", 7.84, -11.56, .63, .79, 1.70, 16);
	if (hotel)
	{
		m.furnishHotel();
	}
	else
	{
		m.sculpture();
		for (auto [x, z] : std::array<std::pair<double, double>, 4>{{{2.91, -5.22}, {10.12, -5.08}, {3.23, -21.64}, {10.66, -22.74}}})
		{
			m.box("oak", x + .27, x + 1.61, 0, .065, z - .56, z - .21);
			m.box("oak", x, x + 1.88, .065, .497, z - .77, z);
		}
	}

	for (int i = 0; i < 4; ++i)
	{
		const double x = 1.68 + 4.0 * i;
		m.box("reveal", x, x + .8, 10.15, 11.06, -24.42, 8.38, 2, "oak");
	}
	for (int i = 0; i < 3; ++i)
	{
		const double x = 2.48 + 4.0 * i;
		for (int j = 0; j < 9; ++j)
		{
			const double z = -24.42 + 4.0 * j;
			m.box("reveal", x, x + 3.2, 10.15, 11.06, z, z + .8, 0, "oak");
			if (j == 8) break;
			const double za = z + .8, zb = z + 4.0;
			m.face((j == 1 || j == 2) ? "diffuser_bright" : "diffuser",
				   {{x, 11.05, za}, {x + 3.2, 11.05, za}, {x + 3.2, 11.05, zb}, {x, 11.05, zb}});
			m.box("stone", x + 1.565, x + 1.635, 11.02, 11.045, za, zb);
			m.box("stone", x, x + 3.2, 11.02, 11.045, za + 1.565, za + 1.635);
		}
	}

	// Upload procedural textures & finishes
	const auto texRgb = makeAtriumTextures(hotel);
	std::map<std::string, int> texIds;
	for (const auto& [nm, px] : texRgb) texIds[nm] = renderer.register_texture(px.data(), 512, 512, true);

	struct Finish { std::string tex; std::array<float, 3> col; };
	std::map<std::string, Finish> finishes = {
		{"orb", {"calcite", {1, 1, 1}}},        {"burgundy", {"stone", {.69f, .46f, .52f}}},
		{"amber", {"stone", {.87f, .64f, .38f}}}, {"green", {"stone", {.23f, .53f, .32f}}},
		{"reveal", {"oak", {.33f, .35f, .39f}}},  {"frame", {"oak", {.65f, .60f, .53f}}},
	};
	std::map<std::string, std::array<float, 3>> emit = {
		{"diffuser", {3.5f, 3.55f, 3.60f}},     {"diffuser_bright", {5.7f, 5.65f, 5.5f}},
		{"rose_light", {1.04f, .115f, .225f}},  {"rose_edge", {.75f, .082f, .18f}},
		{"rose_cove", {2.65f, .38f, .58f}},     {"amber_light", {2.7f, 1.7f, .83f}},
		{"green_light", {.42f, 1.7f, .68f}},    {"gallery_light", {3.85f, 3.86f, 3.88f}},
		{"cove_light", {12.5f, 12.45f, 12.4f}},
	};
	if (hotel)
	{
		finishes["brass"] = {"", {.91f, .79f, .58f}};
		finishes["cable"] = {"", {.31f, .29f, .26f}};
		finishes["leather"] = {"walnut", {.67f, .56f, .45f}};
		finishes["velvet"] = {"stone", {.29f, .38f, .29f}};
		finishes["foliage"] = {"stone", {.22f, .47f, .32f}};
		finishes["soil"] = {"walnut", {.28f, .21f, .18f}};
		finishes["burgundy"] = {"walnut", {.94f, .89f, .81f}};
		finishes["green"] = {"stone", {.53f, .57f, .48f}};
		finishes["frame"] = {"walnut", {1.f, .96f, .91f}};
		finishes["wall"] = {"stone", {.59f, .57f, .54f}};
		emit["diffuser"] = {3.65f, 3.15f, 2.62f};
		emit["diffuser_bright"] = {5.5f, 4.88f, 4.03f};
		emit["rose_light"] = {1.8f, .96f, .46f};
		emit["rose_edge"] = {1.1f, .59f, .27f};
		emit["rose_cove"] = {2.4f, 1.7f, 1.18f};
		emit["green_light"] = {1.8f, 1.6f, 1.14f};
		emit["opal"] = {4.6f, 2.95f, 1.58f};
		emit["kick_light"] = {.52f, .44f, .33f};
	}

	int count = 0;
	for (const auto& [mat, part] : m.parts)
	{
		std::string texName = mat;
		std::array<float, 3> col = {1.f, 1.f, 1.f};
		auto fit = finishes.find(mat);
		if (fit != finishes.end()) { texName = fit->second.tex; col = fit->second.col; }
		const int tid = texIds.count(texName) ? texIds[texName] : -1;
		const int sh = renderer.register_shape(part.verts.data(), int(part.verts.size() / 9), part.idx.data(),
											   int(part.idx.size()), B3_GL_TRIANGLES, tid, false);
		if (mat == "polish")
		{
			renderer.set_shape_material(sh, TINY_MATERIAL_GLASS, 1.f, TINY::TinyVector3f(0.f, 0.f, 0.f));
		}
		else if (mat == "brass")
		{
			renderer.set_shape_material(sh, TINY_MATERIAL_METAL, 0.18f, TINY::TinyVector3f(0.f, 0.f, 0.f));
		}
		else if (emit.count(mat))
		{
			const auto& e = emit[mat];
			renderer.set_shape_material(sh, TINY_MATERIAL_EMISSIVE, 0.f, TINY::TinyVector3f(e[0], e[1], e[2]));
			col = {std::min(1.f, e[0]), std::min(1.f, e[1]), std::min(1.f, e[2])};
		}
		renderer.register_graphics_instance(sh, TINY::TinyVector3f(0.f, 0.f, 0.f), TINY::TinyQuaternionf(0, 0, 0, 1),
											TINY::TinyVector3f(col[0], col[1], col[2]), TINY::TinyVector3f(1, 1, 1),
											1.f, false);
		++count;
	}
	if (hotel)
	{
		const int sp = app.register_graphics_unit_sphere_shape(SPHERE_LOD_HIGH, -1);
		renderer.set_shape_material(sp, TINY_MATERIAL_GLASS, 1.5f, TINY::TinyVector3f(0.f, 0.f, 0.f));
		renderer.register_graphics_instance(sp, TINY::TinyVector3f(7.84f, 3.60f, -11.56f),
											TINY::TinyQuaternionf(0, 0, 0, 1), TINY::TinyVector3f(1, 1, 1),
											TINY::TinyVector3f(3.88f, 3.88f, 3.88f), 1.f, false);
		++count;
	}
	renderer.rebuild_graphics_instances();
	renderer.write_transforms();
	return count;
}

inline int buildChessScene(TinyOpenGL3App& app, bool glassPieces)
{
	using namespace detail;
	auto& renderer = *app.m_renderer;

	const std::array<std::array<double, 3>, 4> woodLight = {
		{{0.89, 0.75, 0.52}, {0.43, 0.26, 0.14}, {0.91, 0.78, 0.56}, {0.46, 0.28, 0.15}}};
	const std::array<std::array<double, 3>, 4> woodDark = {
		{{0.64, 0.43, 0.22}, {0.18, 0.075, 0.025}, {0.67, 0.46, 0.25}, {0.20, 0.09, 0.035}}};
	int woodTex[4];
	for (int i = 0; i < 4; ++i)
	{
		const auto px = makeWoodTexture(woodLight[size_t(i)], woodDark[size_t(i)], 512);
		woodTex[i] = renderer.register_texture(px.data(), 512, 512, true);
	}

	struct ChessMat
	{
		int kind = TINY_MATERIAL_LAMBERTIAN;
		float param = 0.f;
		std::array<float, 3> color = {1, 1, 1};
		int tex = -1;
		std::array<float, 2> uvOff = {0, 0};
		float coat = 0.f;
		float coatFuzz = 0.f;
		bool isWood = false;
	};
	auto makeWoodMat = [&](int idx, float uOff, float vOff) -> ChessMat {
		if (glassPieces && idx >= 2)
		{
			if (idx == 2) return {TINY_MATERIAL_GLASS, 1.52f, {1.f, 1.f, 1.f}, -1, {0, 0}, 0.f, 0.f, false};
			return {TINY_MATERIAL_METAL, 2.f * 0.06f * 0.06f, {1.f, 0.77f, 0.33f}, -1, {0, 0}, 0.f, 0.f, false};
		}
		const float r = (idx < 2) ? 0.34f : 0.30f;
		const float fuzz = 2.f * r * r;
		return {TINY_MATERIAL_LAMBERTIAN, 0.f, {1.f, 1.f, 1.f}, woodTex[idx], {uOff, vOff}, 0.04f, fuzz, true};
	};
	const ChessMat brassMat{TINY_MATERIAL_METAL, 2.f * 0.19f * 0.19f, {0.83f, 0.49f, 0.10f}, -1, {0, 0}, 0.f, 0.f, false};
	const ChessMat floorMat{TINY_MATERIAL_LAMBERTIAN, 0.f, {0.16f, 0.17f, 0.18f}, -1, {0, 0}, 0.f, 0.f, false};

	int instCount = 0;
	auto registerMesh = [&](const ChessMeshData& md, const ChessMat& mat) -> int {
		if (md.p.empty() || md.t.empty()) return -1;
		std::vector<float> v9;
		v9.reserve(md.p.size() * 9u);
		for (size_t i = 0; i < md.p.size(); ++i)
		{
			v9.push_back(float(md.p[i].x));
			v9.push_back(float(md.p[i].y));
			v9.push_back(float(md.p[i].z));
			v9.push_back(1.f);
			v9.push_back(float(md.n[i].x));
			v9.push_back(float(md.n[i].y));
			v9.push_back(float(md.n[i].z));
			v9.push_back(float(md.uv[i][0]) + mat.uvOff[0]);
			v9.push_back(float(md.uv[i][1]) + mat.uvOff[1]);
		}
		std::vector<int> idx;
		idx.reserve(md.t.size() * 3u);
		for (const auto& tr : md.t) idx.insert(idx.end(), {tr[0], tr[1], tr[2]});
		const int sh = renderer.register_shape(v9.data(), int(md.p.size()), idx.data(), int(idx.size()),
											   B3_GL_TRIANGLES, mat.tex, true);
		renderer.set_shape_material(sh, mat.kind, mat.param, TINY::TinyVector3f(0.f, 0.f, 0.f));
		if (mat.coat > 0.f) renderer.set_shape_coat(sh, mat.coat, mat.coatFuzz, 0.25f);
		return sh;
	};
	auto addInst = [&](int sh, const ChessMat& mat, D3 pos, TINY::TinyQuaternionf q = TINY::TinyQuaternionf(0, 0, 0, 1)) {
		if (sh < 0) return;
		const TINY::TinyVector3f col = (mat.tex >= 0) ? TINY::TinyVector3f(1, 1, 1)
													  : TINY::TinyVector3f(linearToSrgb(mat.color[0]),
																		   linearToSrgb(mat.color[1]),
																		   linearToSrgb(mat.color[2]));
		renderer.register_graphics_instance(sh, TINY::TinyVector3f(float(pos.x), float(pos.y), float(pos.z)), q, col,
											TINY::TinyVector3f(1, 1, 1), 1.f, false);
		++instCount;
	};
	auto addBox = [&](double sx, double sy, double sz, const ChessMat& mat, D3 pos, int grainAxis = 2,
					  D3 grainOrigin = {0, 0, 0}, bool usePosOrigin = true, double grainAngle = 0.0,
					  double grainSlope = 0.0) {
		ChessMeshData md = mat.isWood
							   ? chessTimberBox({sx, sy, sz})
							   : chessExtrude({{-0.5 * sx, -0.5 * sy}, {0.5 * sx, -0.5 * sy}, {0.5 * sx, 0.5 * sy},
											   {-0.5 * sx, 0.5 * sy}},
											  sz);
		if (mat.isWood)
		{
			std::vector<D3> timber = md.p;
			const double c = std::cos(grainAngle), s = std::sin(grainAngle);
			for (size_t i = 0; i < timber.size(); ++i)
			{
				const double tx = c * md.p[i].x - s * md.p[i].z;
				const double tz = s * md.p[i].x + c * md.p[i].z;
				timber[i].x = tx;
				timber[i].z = tz;
				if (grainAxis != 1) timber[i].y += grainSlope * (grainAxis == 0 ? tx : tz);
			}
			md.uv = computeWoodUvs(timber, grainAxis, usePosOrigin ? pos : grainOrigin);
		}
		const int sh = registerMesh(md, mat);
		addInst(sh, mat, pos);
	};

	const ChessMat sqMat[2] = {makeWoodMat(0, 0.f, 0.f), makeWoodMat(1, 0.f, 0.f)};
	addBox(2000, 0.15, 2000, floorMat, {0, -0.3, 0});
	addBox(8, 0.22, 8, sqMat[1], {0, -0.01, 0});
	for (double sgn : {-1.0, 1.0})
	{
		addBox(0.7, 0.22, 9.4, sqMat[1], {sgn * 4.35, -0.01, 0}, 2);
		addBox(8, 0.22, 0.7, sqMat[1], {0, -0.01, sgn * 4.35}, 0);
	}
	addBox(8.3, 0.035, 8.3, brassMat, {0, 0.115, 0});

	std::mt19937_64 cuts(73);
	auto urand = [&](std::mt19937_64& g, double lo, double hi) {
		return std::uniform_real_distribution<double>(lo, hi)(g);
	};
	for (int row = 0; row < 8; ++row)
	{
		for (int col = 0; col < 8; ++col)
		{
			const int axis = ((row / 2 + col) % 3 == 0) ? 0 : 2;
			const double shift = urand(cuts, -0.4, 0.4), depth = urand(cuts, 0.25, 0.65), along = urand(cuts, -2.0, 2.0);
			const D3 orig = (axis == 0) ? D3{along, -1.7 + depth, -0.8 + shift} : D3{-1.7 + shift, -0.8 + depth, along};
			const double slope = urand(cuts, 0.035, 0.075);
			const double ang = urand(cuts, -8.0, 8.0) * double(kPi) / 180.0;
			addBox(0.997, 0.09, 0.997, sqMat[(row + col) & 1], {col - 3.5, 0.17, row - 3.5}, axis, orig, false, ang, slope);
		}
	}

	const std::vector<std::pair<double, double>> baseProf = {
		{0, 0},       {0.29, 0},     {0.345, 0.025}, {0.36, 0.065},  {0.355, 0.105}, {0.31, 0.14},
		{0.28, 0.16}, {0.325, 0.205}, {0.31, 0.245},  {0.245, 0.29},  {0.21, 0.34},
	};
	const std::map<std::string, std::vector<std::pair<double, double>>> stems = {
		{"pawn", {{0.15, 0.28}, {0.115, 0.36}, {0.085, 0.49}, {0.085, 0.59}, {0.12, 0.65}, {0.18, 0.68}, {0.18, 0.705}, {0.13, 0.73}, {0, 0.73}}},
		{"rook", {{0.25, 0.38}, {0.23, 0.46}, {0.22, 0.65}, {0.215, 0.96}, {0.23, 1.12}, {0.29, 1.15}, {0.30, 1.20}, {0.30, 1.27}, {0.24, 1.29}, {0, 1.29}}},
		{"knight", {{0.24, 0.37}, {0.28, 0.405}, {0.28, 0.44}, {0.22, 0.475}, {0, 0.475}}},
		{"bishop", {{0.19, 0.39}, {0.14, 0.50}, {0.10, 0.73}, {0.095, 1.0}, {0.13, 1.12}, {0.23, 1.17}, {0.23, 1.205}, {0.16, 1.25}, {0.095, 1.29}, {0, 1.29}}},
		{"queen", {{0.19, 0.43}, {0.14, 0.63}, {0.12, 0.94}, {0.115, 1.29}, {0.14, 1.45}, {0.23, 1.50}, {0.27, 1.53}, {0.27, 1.57}, {0.18, 1.62}, {0, 1.62}}},
		{"king", {{0.19, 0.43}, {0.15, 0.66}, {0.125, 1.03}, {0.12, 1.38}, {0.14, 1.55}, {0.24, 1.61}, {0.28, 1.64}, {0.28, 1.68}, {0.19 * 1.20, 1.73}, {0.17 * 1.20, 1.79 + 0.08 * (0.06 / 0.325)}, {0.25 * 1.20, 2.015 + 0.08 * (0.285 / 0.325)}, {0.25 * 1.20, 2.055 + 0.08}, {0, 2.055 + 0.08}}},
	};
	const std::map<std::string, double> prop = {
		{"pawn", 0.76}, {"rook", 1.0}, {"knight", 1.0}, {"bishop", 0.94}, {"queen", 1.0}, {"king", 1.05}};
	const std::array<std::string, 8> arrange = {"rook", "knight", "bishop", "queen", "king", "bishop", "knight", "rook"};

	auto ballProf = [](double r, double cy) {
		std::vector<std::pair<double, double>> bp(33);
		for (int i = 0; i <= 32; ++i)
		{
			const double a = -0.5 * double(kPi) + double(kPi) * double(i) / 32.0;
			bp[size_t(i)] = {(i == 0 || i == 32) ? 0.0 : r * std::cos(a), cy + r * std::sin(a)};
		}
		return bp;
	};

	std::mt19937_64 pieceCuts(119), grainDirs(271);
	const std::array<std::string, 6> kinds = {"pawn", "rook", "knight", "bishop", "queen", "king"};

	for (int side = 0; side < 2; ++side)
	{
		for (const std::string& kind : kinds)
		{
			const double w = prop.at(kind);
			std::vector<std::pair<double, double>> fullProf;
			for (const auto& [r, y] : baseProf) fullProf.push_back({r * w, y * (kind == "pawn" ? 0.70 : 1.0)});
			for (const auto& pt : stems.at(kind)) fullProf.push_back(pt);

			const int ringSh = registerMesh(
				chessLathe({{0, 0.042}, {0.356 * w, 0.042}, {0.356 * w, 0.07}, {0, 0.07}}, 64, true), brassMat);

			struct Comp { ChessMeshData mesh; D3 offset; bool isBrass; int cachedBrassSh; };
			std::vector<Comp> comps;
			auto pushWood = [&](ChessMeshData md, D3 off = {0, 0, 0}) { comps.push_back({std::move(md), off, false, -1}); };
			auto pushBrass = [&](ChessMeshData md, D3 off = {0, 0, 0}) {
				const int sh = registerMesh(md, brassMat);
				comps.push_back({std::move(md), off, true, sh});
			};

			pushWood(chessLathe(fullProf, 64, true));
			if (kind == "queen") pushWood(chessCrown());
			if (kind == "bishop" || kind == "queen" || kind == "king")
			{
				const double y = (kind == "bishop") ? 1.19 : ((kind == "queen") ? 1.55 : 1.66);
				const double r = (kind == "bishop") ? 0.232 : ((kind == "queen") ? 0.272 : 0.282);
				pushBrass(chessLathe({{0, y - 0.012}, {r, y - 0.012}, {r, y + 0.012}, {0, y + 0.012}}, 64, true));
			}
			if (kind == "pawn") pushWood(chessLathe(ballProf(0.18, 0.89), 64, false));
			if (kind == "knight")
			{
				pushWood(chessHorseHead());
				pushWood(chessBeveledExtrude({{-0.34, 0.75}, {-0.29, 0.80}, {-0.28, 1.10}, {-0.27, 1.30},
											  {-0.20, 1.50}, {-0.14, 1.60}, {-0.23, 1.64}, {-0.33, 1.45},
											  {-0.39, 1.20}, {-0.40, 0.95}},
											 0.10));
				const ChessMeshData ear = chessBeveledExtrude({{-0.20, 1.55}, {-0.08, 1.56}, {-0.18, 1.77}}, 0.07);
				pushWood(ear, {0, 0, -0.105});
				pushWood(ear, {0, 0,  0.105});
			}
			if (kind == "king")
			{
				std::vector<std::pair<double, double>> cross = {
					{-0.07, 2.025}, {0.07, 2.025}, {0.045, 2.19}, {0.16, 2.17}, {0.16, 2.31}, {0.045, 2.29},
					{0.075, 2.43},  {-0.075, 2.43}, {-0.045, 2.29}, {-0.16, 2.31}, {-0.16, 2.17}, {-0.045, 2.19}};
				for (auto& [x, y] : cross) { x *= 1.18; y = 2.105 + (y - 2.025) * 1.08; }
				pushBrass(chessBeveledExtrude(cross, 0.18));
			}
			if (kind == "bishop")
			{
				const ChessMeshData head = chessLathe({{0, 1.25}, {0.095, 1.29}, {0.15, 1.35}, {0.215, 1.45},
													   {0.20, 1.55}, {0.13, 1.65}, {0.05, 1.76}, {0, 1.80}},
													  64, true);
				pushWood(clipClosedMesh(head, {0, -1, 0}, -1.48));
				const ChessMeshData upper = clipClosedMesh(head, {0, 1, 0}, 1.48);
				const double nl = std::hypot(0.75, -0.66);
				const D3 nm{0.75 / nl, -0.66 / nl, 0.0};
				const double off = nm.y * 1.59;
				pushWood(clipClosedMesh(upper, nm, off + 0.013));
				pushWood(clipClosedMesh(upper, (-1.0) * nm, -off + 0.013));
				pushWood(chessLathe(ballProf(0.065, 1.80), 64, false));
			}
			if (kind == "queen")
			{
				pushBrass(chessLathe(ballProf(0.105, 2.04), 64, false));
				const ChessMeshData bead = chessLathe(ballProf(0.033, 2.105), 32, false);
				const int beadSh = registerMesh(bead, brassMat);
				for (int i = 0; i < 8; ++i)
				{
					const double a = double(i) * double(kPi) / 4.0;
					comps.push_back({{}, {0.28 * std::cos(a), 0.0, 0.28 * std::sin(a)}, true, beadSh});
				}
			}
			if (kind == "rook")
			{
				for (int bi = 0; bi < 6; ++bi)
				{
					const double a0 = double(bi) * double(kPi) / 3.0;
					std::vector<std::pair<double, double>> ol;
					for (int k = 0; k < 9; ++k)
					{
						const double a = a0 + 0.10 + (double(kPi) / 3.0 - 0.20) * double(k) / 8.0;
						ol.push_back({0.30 * std::cos(a), 0.30 * std::sin(a)});
					}
					for (int k = 8; k >= 0; --k)
					{
						const double a = a0 + 0.10 + (double(kPi) / 3.0 - 0.20) * double(k) / 8.0;
						ol.push_back({0.205 * std::cos(a), 0.205 * std::sin(a)});
					}
					ChessMeshData bt = chessBeveledExtrude(ol, 0.22);
					for (auto& pt : bt.p) { std::swap(pt.y, pt.z); pt.y += 1.36; }
					for (auto& nm : bt.n) std::swap(nm.y, nm.z);
					for (auto& tr : bt.t) std::swap(tr[1], tr[2]);
					pushWood(std::move(bt));
				}
			}

			// If glass/gold mode, wood components don't need per-piece UV meshes -> share shapes across instances!
			std::vector<int> sharedNonWood;
			if (glassPieces)
			{
				const ChessMat pm = makeWoodMat(2 + side, 0.f, 0.f);
				sharedNonWood.resize(comps.size(), -1);
				for (size_t ci = 0; ci < comps.size(); ++ci)
					if (!comps[ci].isBrass) sharedNonWood[ci] = registerMesh(comps[ci].mesh, pm);
			}

			std::vector<std::pair<int, int>> squares;
			if (kind == "pawn")
			{
				for (int i = 0; i < 8; ++i) squares.push_back({i, side == 0 ? 1 : 6});
			}
			else
			{
				for (int i = 0; i < 8; ++i)
					if (arrange[size_t(i)] == kind) squares.push_back({i, side == 0 ? 0 : 7});
			}

			for (const auto& [col, row] : squares)
			{
				const float uo = float(urand(pieceCuts, 0.0, 1.0));
				const float vo = float(urand(pieceCuts, 0.0, 1.0));
				const ChessMat pMat = makeWoodMat(2 + side, uo, vo);
				const double ga = urand(grainDirs, -double(kPi), double(kPi));
				const double ca = std::cos(ga), sa = std::sin(ga);
				const D3 origin{double(col) - 3.5, 0.215, double(row) - 3.5};
				addInst(ringSh, brassMat, origin);

				for (size_t ci = 0; ci < comps.size(); ++ci)
				{
					const auto& comp = comps[ci];
					int sh = comp.cachedBrassSh;
					if (!comp.isBrass)
					{
						if (glassPieces)
						{
							sh = sharedNonWood[ci];
						}
						else
						{
							ChessMeshData copy = comp.mesh;
							std::vector<D3> rot(copy.p.size());
							for (size_t vi = 0; vi < copy.p.size(); ++vi)
							{
								const D3 t = copy.p[vi] + comp.offset;
								rot[vi] = {ca * t.x - sa * t.z, t.y, sa * t.x + ca * t.z};
							}
							copy.uv = computeWoodUvs(rot, 1, {0, 0, 0});
							sh = registerMesh(copy, pMat);
						}
					}
					D3 off = comp.offset;
					TINY::TinyQuaternionf q(0, 0, 0, 1);
					if (kind == "knight")
					{
						const double ang = (side == 0) ? (-0.5 * double(kPi)) : (0.5 * double(kPi));
						off = {std::cos(ang) * off.x + std::sin(ang) * off.z, off.y,
							   -std::sin(ang) * off.x + std::cos(ang) * off.z};
						q = TINY::TinyQuaternionf(0.f, float(std::sin(0.5 * ang)), 0.f, float(std::cos(0.5 * ang)));
					}
					addInst(sh, comp.isBrass ? brassMat : pMat, origin + off, q);
				}
			}
		}
	}

	renderer.rebuild_graphics_instances();
	renderer.write_transforms();
	return instCount;
}

}  // namespace pt
}  // namespace b4
