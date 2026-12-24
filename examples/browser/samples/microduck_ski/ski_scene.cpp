// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "ski_scene.h"

#include "../../b4_asset_cache.h"
#include "visualizer/opengl/tiny_gl_instancing_renderer.h"
#include "visualizer/opengl/tiny_opengl3_app.h"
#include "visualizer/opengl/tiny_path_tracer.h"

#include <algorithm>
#include <cmath>
#include <map>

namespace b4
{
namespace ski
{
namespace
{
constexpr double kPi = 3.14159265358979323846;
// a tile of snow: 10 m along the course, 11.2 m to each side of its middle line
constexpr int kRows = 100, kTall = kRows + 3;  // (a skirt before and after hides the seams)
constexpr double kLong = 10, kUv = 1.2;        // [m]; metres for each copy of the texture
constexpr int kTracks = 1200, kFlakes = 900, kFalling = 2400, kPapers = 240, kSnowLevels = 5;
constexpr int kRound = 180, kRings = 16;  // the mountains
constexpr int kSkyWide = 256, kSkyHigh = 256;
constexpr double kRelief = 1.8;  // the renderer's light is softer than the web page's: steeper normals show the same relief
constexpr double kAway = -1e4;  // where instances wait that are not to be seen
constexpr double kShadowSize = 20;  // [m] the shadow map reaches this far around the camera's target

Vec operator+(const Vec& a, const Vec& b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
Vec operator-(const Vec& a, const Vec& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
Vec operator*(double s, const Vec& a) { return {s * a[0], s * a[1], s * a[2]}; }
double dot(const Vec& a, const Vec& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
Vec cross(const Vec& a, const Vec& b) { return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}; }
Vec norm(const Vec& a) { return 1 / std::sqrt(dot(a, a)) * a; }
double wrap(double a) { return a - 2 * kPi * std::floor(a / (2 * kPi) + 0.5); }
double clip(double x, double a, double b) { return std::min(b, std::max(a, x)); }
double smoothstep(double a, double b, double x)
{
	const double t = clip((x - a) / (b - a), 0, 1);
	return t * t * (3 - 2 * t);
}
Vec mix(const Vec& a, const Vec& b, double t) { return a + t * (b - a); }
Vec3 vec3(const Vec& a) { return {float(a[0]), float(a[1]), float(a[2])}; }
Quat turned(double yaw) { return {0.f, 0.f, float(std::sin(yaw / 2)), float(std::cos(yaw / 2))}; }
Vec rotate(const float* q, const Vec& v)  // q: x y z w
{
	const Vec u = {q[0], q[1], q[2]}, t = 2.0 * cross(u, v);
	return v + double(q[3]) * t + cross(u, t);
}
const Vec kSun = norm({-0.36, -0.46, 0.81});  // to the sun: behind the skier, from the right

Vec fogColor(double storm) { return mix({0.80, 0.89, 0.98}, {0.80, 0.84, 0.89}, storm); }
Vec topColor(double storm) { return mix({0.38, 0.62, 0.92}, {0.66, 0.73, 0.82}, storm); }
double fogAt(double d, double storm)
{
	d /= 95 - 40 * storm;
	return 1 - std::exp(-d * d);
}
uint8_t byte(double x) { return uint8_t(clip(255 * x, 0, 255)); }

void vertex(std::vector<float>& v, const Vec& p, const Vec& n, double s = 0, double t = 0)
{
	v.insert(v.end(), {float(p[0]), float(p[1]), float(p[2]), 1.f, float(n[0]), float(n[1]), float(n[2]), float(s), float(t)});
}
TinyGLInstancingRenderer* renderer(ExampleScene& s)
{
	TinyOpenGL3App* app = s.nativeApp();
	return app ? app->m_renderer : nullptr;
}
}  // namespace

std::function<double()> randomFrom(uint32_t seed)
{
	uint32_t s = seed ? seed : 1;
	return [s]() mutable {
		s = (s ^ s >> 15) * 2246822519u + 0x9e3779b9u;
		return double(s ^ s >> 13) / 4294967296.0;
	};
}
static double normal(const std::function<double()>& r)
{
	const double a = std::sqrt(-2 * std::log(1 - r()));
	return a * std::cos(6.283185 * r());
}

// ---- the meshes -------------------------------------------------------------------------------------------------------

std::vector<Scene::Part> Scene::split(const ModelBundle& models, const char* mesh, bool byLink)
{
	std::vector<Part> parts;
	const auto it = models.meshes.find(mesh);
	if (it == models.meshes.end() || size_t(it->second.firstIndex) + it->second.indexCount > models.indices.size()) return parts;
	struct Piece
	{
		std::vector<float> v;
		std::vector<int> t;
		std::map<uint32_t, int> seen;
	};
	std::map<uint32_t, Piece> pieces;  // by link and colour
	for (uint32_t k = 0; k + 2 < it->second.indexCount; k += 3)
	{
		const uint32_t* tri = &models.indices[it->second.firstIndex + k];
		if (std::max({tri[0], tri[1], tri[2]}) >= models.vertices.size()) continue;
		const auto& f = models.vertices[tri[0]];
		// (some of the triangles are the wrong way around: the web page draws both sides, this renderer the front only)
		const auto corner = [&](int c) { const auto& q = models.vertices[tri[c]]; return Vec{q.x, q.y, q.z}; };
		Vec out{};
		for (int c = 0; c < 3; ++c) out = out + Vec{double(models.vertices[tri[c]].nx), double(models.vertices[tri[c]].ny), double(models.vertices[tri[c]].nz)};
		const bool turn = dot(cross(corner(1) - corner(0), corner(2) - corner(0)), out) < 0;
		Piece& p = pieces[uint32_t(byLink ? f.link : 0) << 24 | uint32_t(f.r) << 16 | uint32_t(f.g) << 8 | f.b];
		for (int c = 0; c < 3; ++c)
		{
			const auto at = p.seen.emplace(tri[c], int(p.v.size() / 9));
			if (at.second)
			{
				const auto& q = models.vertices[tri[c]];
				vertex(p.v, {q.x, q.y, q.z}, {q.nx / 127.0, q.ny / 127.0, q.nz / 127.0});
			}
			p.t.push_back(at.first->second);
		}
		if (turn) std::swap(p.t[p.t.size() - 1], p.t[p.t.size() - 2]);
	}
	for (const auto& p : pieces)
	{
		Part part;
		part.link = int(p.first >> 24);
		part.color = {float(p.first >> 16 & 255) / 255.f, float(p.first >> 8 & 255) / 255.f, float(p.first & 255) / 255.f};
		part.shape = m_scene.registerMesh(p.second.v.data(), int(p.second.v.size() / 9), p.second.t.data(), int(p.second.t.size()));
		parts.push_back(part);
	}
	return parts;
}

void Scene::want(Pool& pool, size_t copies)
{
	while (pool.ids.size() < copies * pool.parts.size())
		for (const Part& p : pool.parts) pool.ids.push_back(m_scene.addInstance(p.shape, {0, 0, float(kAway)}, {}, p.color));
}
void Scene::hide(int id) { m_scene.setTransform(id, {0, 0, float(kAway)}, {}); }
void Scene::hideRest(Pool& pool)
{
	for (size_t k = pool.used * pool.parts.size(); k < pool.ids.size(); ++k) hide(pool.ids[k]);
}
void Scene::place(Pool& pool, size_t k, const Vec& at, double yaw, const Vec& size, Vec3 tint)
{
	TinyGLInstancingRenderer* r = renderer(m_scene);
	const float s[3] = {float(size[0]), float(size[1]), float(size[2])};
	for (size_t p = 0; p < pool.parts.size(); ++p)
	{
		const int id = pool.ids[k * pool.parts.size() + p];
		const Vec3 c = pool.parts[p].color;
		m_scene.setTransform(id, vec3(at), turned(yaw));
		m_scene.setColor(id, {c.x * tint.x, c.y * tint.y, c.z * tint.z});
		if (r && id >= 0) r->write_single_instance_scale_to_cpu(s, id);
	}
}

Scene::Scene(ExampleScene& scene, const ModelBundle& models) : m_scene(scene)
{
	const double cols[7][3] = {{-11.2, -8.4, 0.7}, {-8.4, -4.4, 0.5}, {-4.4, -2.4, 0.2}, {-2.4, 2.4, 0.1}, {2.4, 4.4, 0.2}, {4.4, 8.4, 0.5}, {8.4, 11.21, 0.7}};
	for (const auto& c : cols)
		for (double d = c[0]; d < c[1] - 1e-6; d += c[2]) m_side.push_back(d);
	const int wide = int(m_side.size());
	for (int r = 0; r + 1 < kTall; ++r)
		for (int c = 0; c + 1 < wide; ++c)
		{
			const int a = r * wide + c, b = a + wide;
			m_snowIndex.insert(m_snowIndex.end(), {a, b, b + 1, a, b + 1, a + 1});
		}
	m_scene.reserveInstances(16 * 1024);
	snowTextures();
	skyAndMountains();
	rampIndices();

	m_duckParts = split(models, "duck", true);
	for (const Part& p : m_duckParts) m_duck.push_back(m_scene.addInstance(p.shape, {0, 0, float(kAway)}, {}, p.color));
	m_pine.parts = split(models, "pine");
	m_stone.parts = split(models, "stone");
	m_box.parts = split(models, "box");
	m_bunny.parts = split(models, "bunny");
	m_gift.parts = split(models, "gift");
	m_ball.parts = split(models, "ball");
	want(m_bunny, 24);
	want(m_gift, 12);
	want(m_ball, 1);

	// tracks, powder, snowfall, confetti
	std::vector<float> v;
	for (const auto& c : {std::array<double, 2>{-1, -1}, {1, -1}, {1, 1}, {-1, 1}}) vertex(v, {0.050 * c[0], 0.0105 * c[1], 0}, {0, 0, 1});
	const int quad[6] = {0, 1, 2, 0, 2, 3};
	const int track = m_scene.registerMesh(v.data(), 4, quad, 6);
	for (int i = 0; i < kTracks; ++i) m_trackIds.push_back(m_scene.addInstance(track, {0, 0, float(kAway)}, {}, {0.80f, 0.87f, 0.97f}));
	v.clear();
	for (int c = 0; c < 3; ++c)
		for (int s = 1; s >= -1; s -= 2)
		{
			Vec p{};
			p[size_t(c)] = s;
			vertex(v, p, p);
		}
	const int eight[24] = {0, 2, 4, 2, 1, 4, 1, 3, 4, 3, 0, 4, 2, 0, 5, 1, 2, 5, 3, 1, 5, 0, 3, 5};
	const int paper = m_scene.registerMesh(v.data(), 6, eight, 24);
	v.clear();
	std::vector<int> ball;  // (all its normals to the sun: a white dot, not a shaded ball)
	for (int i = 0; i <= 6; ++i)
		for (int j = 0; j <= 10; ++j)
		{
			const double e = kPi * (i / 6.0 - 0.5), a = 2 * kPi * j / 10;
			vertex(v, {std::cos(e) * std::cos(a), std::cos(e) * std::sin(a), std::sin(e)}, kSun);
			if (i < 6 && j < 10)
			{
				const int q = i * 11 + j;
				ball.insert(ball.end(), {q, q + 1, q + 12, q, q + 12, q + 11});
			}
		}
	const int flake = m_scene.registerMesh(v.data(), int(v.size() / 9), ball.data(), int(ball.size()));
	const auto r = randomFrom(4);
	const auto dot3 = [](double s) { return Vec3(float(s), float(s), float(s)); };
	for (int i = 0; i < kFlakes; ++i)
	{
		const double q = r();
		m_flakeIds.push_back(m_scene.addInstance(flake, {0, 0, float(kAway)}, {}, {1, 1, 1}, dot3(0.0026 + 0.0070 * q * q)));
	}
	m_flakes.resize(kFlakes);
	for (int i = 0; i < kFalling; ++i)
	{
		Falling f;
		for (double& x : f.at) x = r();
		const double q = r();
		f.v[0] = 0.25 * normal(r);
		f.v[1] = 0.25 * normal(r);
		f.v[2] = -0.6 - 0.4 * r();
		m_fall.push_back(f);
		m_fallIds.push_back(m_scene.addInstance(flake, {0, 0, float(kAway)}, {}, {1, 1, 1}, dot3(0.004 + 0.008 * q * q)));
	}
	const Vec3 colors[6] = {{1.f, 0.15f, 0.20f}, {1.f, 0.75f, 0.10f}, {0.20f, 0.70f, 0.30f}, {0.20f, 0.50f, 1.f}, {1.f, 0.45f, 0.75f}, {1.f, 0.50f, 0.10f}};
	for (int i = 0; i < kPapers; ++i)
	{
		Vec go;
		go[0] = 1.6 * normal(r);
		go[1] = 1.6 * normal(r);
		go[2] = 1.5 + 3.5 * r();
		const float s = float(1.4 * (0.011 + 0.011 * r()));
		m_paper.push_back(go);
		m_paperIds.push_back(m_scene.addInstance(paper, {0, 0, float(kAway)}, {}, colors[i % 6], {s, s, 0.15f * s}));
	}
	m_scene.setShadowMapWorldSize(float(kShadowSize));
	m_scene.setLightPosition(vec3(100.0 * kSun));
	clear();
}

// ---- the hill ---------------------------------------------------------------------------------------------------------

void Scene::snowTextures()  // groomed: fine ridges along the hill, a little noise; tiles. Fainter ones for far away
{
	const int n = 256;
	const auto r = randomFrom(1);
	std::vector<double> noise(size_t(n * n));
	for (double& x : noise) x = normal(r);
	for (int level = 0; level < kSnowLevels; ++level)
	{
		std::vector<uint8_t> img;
		for (int y = 0; y < n; ++y)
			for (int x = 0; x < n; ++x)
			{
				double q = 0;
				for (int k = 0; k < 4; ++k) q += noise[size_t((y + k / 2) % n * n + (x + k % 2) % n)];
				const double v = 0.955 + 0.045 * std::cos(2 * kPi * 16 * y / n) + 0.007 * q, faint = double(level) / (kSnowLevels - 1);
				for (int c = 0; c < 3; ++c) img.push_back(byte(v + faint * (0.96 - v)));
			}
		m_snowTextures.push_back(m_scene.registerTexture(img.data(), n, n, false));
	}
}

void Scene::snowTile(int i, int shape)
{
	const int wide = int(m_side.size());
	std::vector<float> xy(size_t(2 * wide)), h(size_t(3 * wide)), v;
	v.reserve(size_t(9 * wide * kTall));
	const double y0 = m_hill.courseY(i * kLong);
	const float mid[2] = {float(i * kLong), float(y0)};
	float z0[3];
	m_hill.heights(1, mid, z0, false);
	double along = i + 2 < int(m_along.size()) ? std::fmod(m_along[size_t(i + 2)] / kUv, 1) : 0, last = 0;
	for (int row = 0; row <= kRows; ++row)
	{
		const double px = i * kLong + row * kLong / kRows;
		double c[3];
		m_hill.course(px, c);
		const double k = std::sqrt(1 + c[1] * c[1]);
		if (row) along += 0.5 * (k + last) * kLong / kRows / kUv;
		last = k;
		for (int q = 0; q < wide; ++q) xy[size_t(2 * q)] = float(px), xy[size_t(2 * q + 1)] = float(c[0] + m_side[size_t(q)] * k);
		m_hill.heights(wide, xy.data(), h.data(), false);
		for (int low = row == 0 || row == kRows ? 2 : 1; low-- > 0;)  // (the skirts: the first row's before it, the last row's after it)
			for (int q = 0; q < wide; ++q)
			{
				const float* s = &h[size_t(3 * q)];
				const double drop = (row == 0 ? low == 1 : low == 0 && row == kRows) ? 0.12 : 0;
				vertex(v, {px - i * kLong, xy[size_t(2 * q + 1)] - y0, double(s[0]) - z0[0] - drop}, norm({-kRelief * s[1], -kRelief * s[2], 1}), along, (m_side[size_t(q)] + 11.3) / kUv);
			}
	}
	m_scene.updateMesh(shape, v.data());
}

void Scene::rampIndices()  // on top of the snow, along each ramp, and its lip
{
	for (int k = 0; k < 9; ++k) m_rampSide.push_back(-1.15 + 0.0375 * k);
	for (int k = 0; k < 21; ++k) m_rampSide.push_back(-0.8 + 0.08 * k);
	for (int k = 0; k < 9; ++k) m_rampSide.push_back(0.85 + 0.0375 * k);
	const int n = int(m_rampSide.size());
	for (int r = 0; r <= 28; ++r)
		if (r != 27)
			for (int c = 0; c + 1 < n; ++c)
			{
				const int a = r * n + c, b = a + n;
				m_rampIndex.insert(m_rampIndex.end(), {a, b, b + 1, a, b + 1, a + 1});
			}
}
void Scene::rampMesh(int cell, int shape)
{
	const int rows = 28, n = int(m_rampSide.size());
	double q[5];
	m_hill.kicker(cell, q);
	std::vector<float> xy, top(size_t(3 * rows * n)), bare(size_t(3 * rows * n)), v;
	for (int r = 0; r < rows; ++r)
		for (double w : m_rampSide)
		{
			const double u = 1.5995 * r / (rows - 1);
			xy.push_back(float(q[0] + u * q[2] - w * q[3]));
			xy.push_back(float(q[1] + u * q[3] + w * q[2]));
		}
	m_hill.heights(rows * n, xy.data(), top.data());
	m_hill.heights(rows * n, xy.data(), bare.data(), false);
	const double z0 = m_hill.height(q[0], q[1]);
	for (int k = 0; k < rows * n; ++k)
	{
		const float* h = &top[size_t(3 * k)];
		vertex(v, {xy[size_t(2 * k)] - q[0], xy[size_t(2 * k + 1)] - q[1], h[0] + 0.0015 - z0}, norm({-kRelief * h[1], -kRelief * h[2], 1}), 1.5995 * (k / n) / (rows - 1) / kUv, (m_rampSide[size_t(k % n)] + 11.3) / kUv);
	}
	for (int low = 0; low < 2; ++low)
		for (int k = 0; k < n; ++k)
		{
			const int j = (rows - 1) * n + k;
			vertex(v, {xy[size_t(2 * j)] - q[0], xy[size_t(2 * j + 1)] - q[1], (low ? bare[size_t(3 * j)] - 0.02 : top[size_t(3 * j)] + 0.0015) - z0}, norm({3 * q[2], 3 * q[3], 1}), 0.5 / kUv, (m_rampSide[size_t(k)] + 11.3) / kUv);
		}
	m_scene.updateMesh(shape, v.data());
}

void Scene::newHill(const Hill& hill)
{
	m_hill = hill;
	const double end = hill.length;
	const int last = int(std::floor((end + 30) / kLong)), wide = int(m_side.size());
	m_along.assign(size_t(std::ceil((end + 60) / kLong)) + 3, 0.0);  // the course's length up to each tile
	for (size_t i = 1; i < m_along.size(); ++i)
	{
		double s = 0;
		for (int k = 0; k < 20; ++k)
		{
			const double d = hill.courseSlope((double(i) - 2) * kLong + (k + 0.5) * 0.5);
			s += 0.5 * std::sqrt(1 + d * d);
		}
		m_along[i] = m_along[i - 1] + s;
	}

	// what stands on it. Its places first, then as many instances as that needs
	struct Thing
	{
		Vec at;
		double yaw;
		Vec size;
		Vec3 tint;
	};
	std::vector<Thing> pines, stones, boxes;
	const auto r = randomFrom(hill.seed + 1);
	const Vec3 white(1, 1, 1);
	m_pines.clear();
	for (int i = int(std::ceil(-10 / 0.9)); i < (end + 40) / 0.9; ++i)
		for (int side = -1; side <= 1; side += 2)
		{
			double q[3];
			if (!hill.pine(i, side, q)) continue;
			const float t = std::min(1.f, float((0.85 + 0.2 * (((i * 2 + side) % 3 + 3) % 3)) / 1.25));
			const double z = hill.height(q[0], q[1]) - 0.03;
			pines.push_back({{q[0], q[1], z}, 6.28 * r(), {q[2], q[2], 1.25 * q[2]}, {t, t, t}});
			m_pines.push_back({q[0], q[1], z, {t, t, t}});
		}
	for (int i = 0; i <= end / 2; ++i)
		for (int j = 0; j < 2; ++j)
		{
			double q[3];
			if (hill.stone(i, j, q)) stones.push_back({{q[0], q[1], hill.height(q[0], q[1]) + 0.2 * q[2]}, 6.28 * r(), {q[2], q[2], q[2]}, white});
		}
	for (int i = 0; i <= end / 5; ++i)
	{
		double q[5];
		if (!hill.gate(i, q)) continue;
		const Vec3 color = (i >> 1) % 2 ? Vec3(0.08f, 0.25f, 0.85f) : Vec3(0.88f, 0.07f, 0.10f);
		const double yaw = std::atan2(q[3], q[2]);
		for (int side = -1; side <= 1; side += 2)
		{
			const auto at = [&](double w) { return Vec{q[0] - side * w * q[3], q[1] + side * w * q[2], 0}; };
			const Vec a = at(q[4] + 0.02), b = at(q[4] + 0.12);
			const double z = hill.height(a[0], a[1]);
			boxes.push_back({{a[0], a[1], z + 0.27}, yaw, {0.010, 0.010, 0.29}, color});
			boxes.push_back({{b[0], b[1], z + 0.46}, yaw, {0.004, 0.10, 0.075}, color});
		}
	}
	std::vector<int> cells;
	for (int cell = -1; cell <= last; ++cell)
	{
		double q[5];
		hill.kicker(cell, q);
		if (!(q[4] > 0.05)) continue;
		cells.push_back(cell);
		for (double side : {-1.05, 1.05})
		{
			const double a = q[0] + 1.55 * q[2] - side * q[3], b = q[1] + 1.55 * q[3] + side * q[2], z = hill.height(a, b);
			boxes.push_back({{a, b, z + 0.17}, 0, {0.005, 0.005, 0.17}, {0.25f, 0.27f, 0.30f}});
			boxes.push_back({{a, b - 0.045, z + 0.30}, 0, {0.002, 0.045, 0.03}, {1.f, 0.45f, 0.05f}});
		}
	}
	const Vec3 red(0.85f, 0.08f, 0.10f);
	const double yc = hill.courseY(end), z[2] = {hill.height(end, yc - 2.6), hill.height(end, yc + 2.6)}, top = std::max(z[0], z[1]) + 0.75;
	for (int k = 0; k < 2; ++k) boxes.push_back({{end, yc + (k ? 2.6 : -2.6), (z[k] + top) / 2}, 0, {0.03, 0.03, (top - z[k]) / 2}, red});
	for (int k = 0; k < 26; ++k)
		for (int row = 0; row < 2; ++row) boxes.push_back({{end, yc - 2.5 + 0.2 * k, top - 0.06 - 0.12 * row}, 0, {0.015, 0.1, 0.06}, (k + row) % 2 ? white : red});

	const size_t n = size_t(last + 3), empty = size_t(wide * kTall);
	while (m_tiles.size() < n)
	{
		std::vector<float> v(9 * empty, 0.f);
		const int shape = m_scene.registerTexturedMesh(v.data(), int(empty), m_snowIndex.data(), int(m_snowIndex.size()), m_snowTextures[0]);
		m_tiles.push_back({shape, m_scene.addInstance(shape, {0, 0, float(kAway)}, {}, white), 0, 0});
	}
	while (m_ramps.size() < cells.size())
	{
		std::vector<float> v(9 * 30 * m_rampSide.size(), 0.f);
		const int shape = m_scene.registerTexturedMesh(v.data(), int(v.size() / 9), m_rampIndex.data(), int(m_rampIndex.size()), m_snowTextures[0]);
		m_ramps.push_back({shape, m_scene.addInstance(shape, {0, 0, float(kAway)}, {}, white), 0, 0});
	}
	const auto fill = [&](Pool& pool, const std::vector<Thing>& things) {
		want(pool, things.size());
		pool.used = things.size();
		for (size_t k = 0; k < things.size(); ++k) place(pool, k, things[k].at, things[k].yaw, things[k].size, things[k].tint);
		hideRest(pool);
	};
	want(m_pine, pines.size());
	want(m_stone, stones.size());
	fill(m_box, boxes);
	fill(m_stone, stones);
	fill(m_pine, pines);

	for (size_t k = 0; k < m_tiles.size(); ++k)
	{
		if (k >= n)
		{
			hide(m_tiles[k].id);
			continue;
		}
		const int i = int(k) - 2;
		const double x = i * kLong, y = hill.courseY(x);
		const float at[2] = {float(x), float(y)};
		float h[3];
		hill.heights(1, at, h, false);
		snowTile(i, m_tiles[k].shape);
		m_tiles[k].x = x + kLong / 2;
		m_scene.setTransform(m_tiles[k].id, {float(x), float(y), h[0]}, {});
	}
	for (size_t k = 0; k < m_ramps.size(); ++k)
	{
		if (k >= cells.size())
		{
			hide(m_ramps[k].id);
			continue;
		}
		double q[5];
		hill.kicker(cells[k], q);
		rampMesh(cells[k], m_ramps[k].shape);
		m_ramps[k].x = q[0];
		m_scene.setTransform(m_ramps[k].id, vec3({q[0], q[1], hill.height(q[0], q[1])}), {});
	}

	m_bunnies.clear();
	m_gifts.clear();
	for (int i = 0; i <= end / 10; ++i)
		for (int j = 0; j < 2; ++j)
		{
			double q[4];
			if (hill.bunny(i, j, 0, q)) m_bunnies.push_back(2 * i + j);
		}
	for (int i = 0; i <= end / 12; ++i)
	{
		double q[2];
		if (hill.gift(i, q)) m_gifts.push_back({i, q[0], q[1], hill.height(q[0], q[1])});
	}
	clear();
}

// ---- the sky, and mountains far away, around the camera wherever it is -------------------------------------------------

void Scene::skyAndMountains()
{
	std::vector<uint8_t> blank(size_t(3 * kSkyWide * kSkyHigh), 255);
	m_skyTexture = m_scene.registerTexture(blank.data(), kSkyWide, kSkyHigh, false);
	m_farTexture = m_scene.registerTexture(blank.data(), 2 * kRound, kRings, false);

	// a dome whose picture is the sky. Its normals all point to the sun: the renderer shows the picture's colours as they are
	std::vector<float> v;
	std::vector<int> t;
	const int A = 64, B = 48;
	for (int i = 0; i <= B; ++i)
		for (int j = 0; j <= A; ++j)
		{
			const double e = kPi * (double(i) / B - 0.5), a = 2 * kPi * j / A;
			vertex(v, 560.0 * Vec{std::cos(e) * std::cos(a), std::cos(e) * std::sin(a), std::sin(e)}, kSun, double(j) / A, (0.5 + double(i) / B * (kSkyHigh - 1)) / kSkyHigh);
			if (i < B && j < A)
			{
				const int q = i * (A + 1) + j, u = q + A + 1;
				t.insert(t.end(), {q, u + 1, q + 1, q, u, u + 1});  // (seen from the inside)
			}
		}
	const int dome = m_scene.registerTexturedMesh(v.data(), int(v.size() / 9), t.data(), int(t.size()), m_skyTexture);
	m_sky = m_scene.addInstance(dome, {0, 0, float(kAway)}, {}, {1, 1, 1});

	const auto r = randomFrom(8);
	const auto ring = [&r](int n) {
		std::vector<double> w(static_cast<size_t>(n));
		for (double& x : w) x = r();
		return [w, n](double a) {
			const double q = a * n, f = q - std::floor(q);
			const int i = int(std::floor(q)) % n;
			return w[size_t(i)] * (1 - f) + w[size_t((i + 1) % n)] * f;
		};
	};
	const auto p1 = ring(17), p2 = ring(41);
	std::vector<std::function<double(double)>> rough;
	for (int i = 0; i <= kRings; ++i) rough.push_back(ring(60)), rough.push_back(ring(90));
	std::vector<Vec> P;
	for (int i = 0; i <= kRings; ++i)
		for (int j = 0; j <= kRound; ++j)
		{
			const double s = double(i) / kRings, a = std::fmod(double(j) / kRound, 1), peak = 0.30 + 0.75 * p1(a) + 0.35 * p2(a);
			const double q = 9 * rough[size_t(2 * i)](a) + 5 * rough[size_t(2 * i + 1)](a), d = 130 + 200 * s;
			P.push_back({d * std::cos(2 * kPi * a), d * std::sin(2 * kPi * a), -75 + 62 * s + 34 * std::pow(s, 1.6) * peak + (q - 7) * s * (1 - 0.6 * s)});
		}
	std::vector<float> flat, real;
	t.clear();
	for (int i = 0; i < kRings; ++i)
		for (int j = 0; j < kRound; ++j)
			for (int half = 0; half < 2; ++half)  // (flat: rock and ice)
			{
				const int W = kRound + 1, o = i * W + j;
				const Vec a = P[size_t(o)], b = P[size_t(half ? o + 1 : o + W + 1)], c = P[size_t(half ? o + W + 1 : o + W)];
				Vec n = norm(cross(b - a, c - a));
				if (n[2] < 0) n = -1.0 * n;
				m_faces.push_back({n, (a[2] + b[2] + c[2]) / 3});
				const double s = (2 * j + half + 0.5) / (2 * kRound), u = (i + 0.5) / kRings;
				for (const Vec& q : {a, b, c}) t.push_back(int(flat.size() / 9)), vertex(flat, q, kSun, s, u), vertex(real, q, n);
			}
	const int far = m_scene.registerTexturedMesh(flat.data(), int(flat.size() / 9), t.data(), int(t.size()), m_farTexture, true);
	m_far = m_scene.addInstance(far, {0, 0, float(kAway)}, {}, {1, 1, 1});
	const int traced = m_scene.registerTexturedMesh(real.data(), int(real.size() / 9), t.data(), int(t.size()), -1, true);
	m_farTraced = m_scene.addInstance(traced, {0, 0, float(kAway)}, {}, {0.80f, 0.88f, 0.98f});
}

void Scene::paintSky(double storm)  // bluer at the top, a glow around the sun; mountains that fade into the haze
{
	TinyGLInstancingRenderer* r = renderer(m_scene);
	if (!r || std::fabs(storm - m_painted) < 0.01) return;
	m_painted = storm;
	const Vec fog = fogColor(storm), top = topColor(storm);
	std::vector<uint8_t> img;
	for (int y = 0; y < kSkyHigh; ++y)
		for (int x = 0; x < kSkyWide; ++x)
		{
			const double e = kPi * (double(y) / (kSkyHigh - 1) - 0.5), a = 2 * kPi * (x + 0.5) / kSkyWide;
			const Vec ray = {std::cos(e) * std::cos(a), std::cos(e) * std::sin(a), std::sin(e)};
			const Vec c = mix(fog, top, smoothstep(0, 0.55, ray[2])) + 0.10 * std::pow(std::max(dot(ray, kSun), 0.0), 24) * Vec{1.0, 0.85, 0.6};
			for (double q : c) img.push_back(byte(q));
		}
	r->update_texture(m_skyTexture, img.data(), false);
	img.clear();
	for (const Face& f : m_faces)
	{
		const Vec sky = mix({0.40, 0.44, 0.52}, {0.50, 0.57, 0.68}, f.normal[2] * 0.5 + 0.5);
		Vec c = sky + std::max(dot(f.normal, kSun), 0.0) * Vec{0.54, 0.47, 0.36};
		c = {0.84 * c[0], 0.90 * c[1], 0.98 * c[2]};
		c = mix(fog, c, 0.55 * smoothstep(-30, 12, f.high));
		for (double q : c) img.push_back(byte(q));
	}
	r->update_texture(m_farTexture, img.data(), false);
}

// ---- tracks and powder ------------------------------------------------------------------------------------------------

void Scene::clear()
{
	m_hasTrack[0] = m_hasTrack[1] = m_hasBefore = false;
	m_chase = Chase();
	m_up = m_trackNext = 0;
	m_v = {};
	for (int id : m_trackIds) hide(id);
	for (int id : m_flakeIds) hide(id);
	for (Flake& f : m_flakes) f = Flake();
}
void Scene::puff(const Vec& at, const Vec& v, double n, double spread, double wide)
{
	const auto& r = m_random;
	for (int i = 0; i < std::min(int(std::floor(n)), kFlakes); ++i)
	{
		Flake& f = m_flakes[size_t(m_flakeNext)];
		const double s = 0.3 + 0.8 * r();
		m_flakeNext = (m_flakeNext + 1) % kFlakes;
		for (size_t c = 0; c < 3; ++c)
		{
			f.at[c] = at[c] + wide * normal(r);
			f.v[c] = v[c] * s + spread * normal(r);
		}
		f.age = 0.25 * r();
		f.on = true;
	}
}
void Scene::ride(const float* L, double turn, int phase)
{
	const double dt = 0.02;
	const Vec base = {L[0], L[1], L[2]};
	const Vec moved = base - m_before;
	m_v = m_hasBefore && std::max({std::fabs(moved[0]), std::fabs(moved[1]), std::fabs(moved[2])}) < 0.4 ? 1 / dt * moved : Vec{};
	m_before = base, m_hasBefore = true;
	const double speed = std::hypot(m_v[0], m_v[1]);
	const Vec& v = m_v;
	bool up = true;
	for (int i = 0; i < 2; ++i)
	{
		const float* s = L + 7 * (i ? kSkiRight : kSkiLeft);
		Vec here{};
		double over = 1;
		for (double y : {0.0125, -0.0125})  // the ski's lower edge
		{
			const Vec e = rotate(s + 3, {-0.07, y, -0.0015}) + Vec{s[0], s[1], s[2]};
			const double o = e[2] - m_hill.height(e[0], e[1]);
			if (o < over) over = o, here = e;
		}
		if (!(over < 0.006 && phase == 0))
		{
			m_hasTrack[i] = false;
			continue;
		}
		up = false;
		const Vec last = m_trackLast[i];
		const double gone = m_hasTrack[i] ? std::hypot(here[0] - last[0], here[1] - last[1]) : 9;
		if (gone > 0.075)
		{
			if (gone < 0.4)
			{
				const int many = int(std::ceil(gone / 0.092));
				for (int m = 0; m < many; ++m)
					track(last[0] + (m + 0.5) / many * (here[0] - last[0]), last[1] + (m + 0.5) / many * (here[1] - last[1]), (here[0] - last[0]) / gone, (here[1] - last[1]) / gone);
			}
			m_trackLast[i] = here, m_hasTrack[i] = true;
		}
		const double push = std::fabs(turn) * speed;  // powder to the outside of the turn
		if (push > 1.6 && speed > 1)
		{
			const double o = -(turn > 0 ? 1 : -1) * 0.75 * push / 5 / speed;
			puff(here, {0.45 * v[0] - o * v[1], 0.45 * v[1] + o * v[0], 0.45 * v[2] + 0.55}, 1.5 * (push - 1.6) + m_random(), 0.22, 0.02);
		}
	}
	if (up)
		++m_up;
	else
	{
		if (m_up > 12) puff({base[0], base[1], base[2] - 0.11}, {0.5 * v[0], 0.5 * v[1], 0.8}, 130, 0.55, 0.05);  // a landing
		m_up = 0;
	}
	if (phase == 1 && base[2] - m_hill.height(base[0], base[1]) < 0.12)
		puff({base[0], base[1], base[2] - 0.05}, {0.4 * v[0], 0.4 * v[1], 0.4 * v[2] + 0.5}, 4 + 9 * std::min(speed, 4.0), 0.5, 0.06);
	for (Flake& f : m_flakes)
		if (f.on)
		{
			f.v[2] -= 4.0 * dt;
			f.v = (1 - 1.6 * dt) * f.v;
			f.at = f.at + dt * f.v;
			if ((f.age += dt) > 0.9) f.on = false;
		}
}
void Scene::track(double x, double y, double dx, double dy)
{
	const float xy[2] = {float(x), float(y)};
	float h[3];
	m_hill.heights(1, xy, h);
	const int k = m_trackNext;
	const Vec n = norm({-h[1], -h[2], 1}), at = Vec{x, y, h[0]} + (0.0032 + 0.0004 * (k % 3)) * n;
	const Vec d = {dx, dy, 0}, a = norm(d - dot(n, d) * n), b = cross(n, a);
	const double w = std::sqrt(std::max(1e-9, 1 + a[0] + b[1] + n[2])) / 2;
	m_scene.setTransform(m_trackIds[size_t(k)], vec3(at), {float((b[2] - n[1]) / (4 * w)), float((n[0] - a[2]) / (4 * w)), float((a[1] - b[0]) / (4 * w)), float(w)});
	m_trackNext = (k + 1) % kTracks;
}

// ---- the camera -------------------------------------------------------------------------------------------------------

double Scene::overSnow(const Vec& eye, const Vec& look, double least) const  // how much higher the eye has to be for a clear view
{
	double most = 0;
	for (double t : {0.25, 0.35, 0.5, 0.65, 0.8, 0.92, 1.0})
	{
		const Vec p = look + t * (eye - look);
		most = std::max(most, (m_hill.height(p[0], p[1]) + 0.05 + least * t * t - p[2]) / t);
	}
	return most;
}
// behind the duck, swinging around with the turn, looking into the corner; it banks a little and widens with speed
Camera Scene::follow(const float* L, double turn, int phase, double dt, double distance, double side, double height)
{
	const Vec base = {L[0], L[1], L[2]}, look = {base[0], base[1], base[2] + 0.06}, &v = m_v;
	const double speed = std::hypot(v[0], v[1]);
	const auto k = [dt](double s) { return 1 - std::exp(-dt / s); };
	Chase& c = m_chase;
	if (!c.on)
	{
		c = Chase();
		c.on = true, c.look = look, c.yaw = std::atan(m_hill.courseSlope(base[0])), c.side = side;
	}
	const Vec d = look - c.look;
	c.look = std::max({std::fabs(d[0]), std::fabs(d[1]), std::fabs(d[2])}) >= 2 ? look : c.look + k(0.045) * d;
	if (speed > 0.5 && phase == 0)
	{
		const double course = std::atan2(v[1], v[0]), ahead = std::atan(m_hill.courseSlope(base[0] + 2.2));
		c.yaw += k(0.24) * wrap(course + 0.4 * wrap(ahead - course) - c.yaw);
	}
	c.bank += k(0.25) * (0.16 * clip(turn * speed / 5, -1.3, 1.3) - c.bank);
	c.fov += k(0.5) * (40 + 3.2 * clip(speed, 0, 6) - c.fov);
	c.side += k(0.2) * wrap(side - c.side);
	const double a = c.yaw + c.side;
	const Vec f = {std::cos(a), std::sin(a), 0};
	Vec eye = c.look - distance * f + Vec{0, 0, height};
	const double now = m_hill.height(eye[0], eye[1]) + 0.07 - eye[2], ground = m_hill.height(base[0], base[1]);
	double soon = 0;
	for (double s : {0.0, 0.15, 0.3, 0.45})
	{
		Vec m = {v[0] * s, v[1] * s, 0};
		m[2] = m_hill.height(base[0] + m[0], base[1] + m[1]) - ground;
		soon = std::max(soon, overSnow(eye + m, c.look + m));
	}
	const double w = soon > c.lift ? 9 : 4;  // (a spring: no jolt where a ramp ends)
	c.rise += dt * (w * w * (soon - c.lift) - 2 * w * c.rise);
	c.lift += dt * c.rise;
	if (c.lift < now) c.lift = now, c.rise = std::max(c.rise, 0.0);
	eye[2] += c.lift;
	Camera out;
	out.eye = eye;
	out.into = c.look + 0.30 * f + Vec{0, 0, 0.05};
	out.up = {-c.bank * f[1], c.bank * f[0], 1};
	out.fov = c.fov;
	out.look = c.look;
	return out;
}

// ---- a picture --------------------------------------------------------------------------------------------------------

void Scene::light(const Picture& p)  // the path tracer's sun and sky, once: changing them starts its averaging again
{
	if (m_litFor == int(p.traced)) return;
	m_litFor = int(p.traced);
	TinyGLInstancingRenderer* r = renderer(m_scene);
	if (!r || !p.traced) return;
	const auto v = [](double x, double y, double z) { return TINY::TinyVector3f(float(x), float(y), float(z)); };
	TinyPathTracer& t = r->get_path_tracer();
	t.set_sky(v(0.22, 0.38, 0.70), v(0.55, 0.68, 0.85), v(0.60, 0.64, 0.70));
	t.set_sun(v(kSun[0], kSun[1], kSun[2]), v(1.05, 0.95, 0.80), 2.0f);
	t.set_background(v(0.10, 0.30, 0.72), v(0.10, 0.30, 0.72), v(0.55, 0.78, 0.97), v(0.55, 0.78, 0.97));
	t.exposure = 1.f;
}

void Scene::draw(const Picture& p)
{
	TinyGLInstancingRenderer* r = renderer(m_scene);
	if (!r) return;
	const Camera& cam = p.camera;
	const double aspect = double(std::max(1, p.width)) / std::max(1, p.height), x = cam.look[0], storm = p.storm;
	const double half = std::tan(cam.fov * kPi / 360), tall = std::max(half, 0.40 * half / 0.42 / aspect);  // (upright: wide enough to see the next gate)
	const Vec f = norm(cam.into - cam.eye), s = norm(cross(f, cam.up)), u = cross(s, f), &e = cam.eye;
	const float view[16] = {float(s[0]), float(u[0]), float(-f[0]), 0, float(s[1]), float(u[1]), float(-f[1]), 0, float(s[2]), float(u[2]), float(-f[2]), 0,
							float(-dot(s, e)), float(-dot(u, e)), float(dot(f, e)), 1};
	const float nearP = 0.05f, farP = 700.f;
	const float proj[16] = {float(1 / (tall * aspect)), 0, 0, 0, 0, float(1 / tall), 0, 0, 0, 0, (farP + nearP) / (nearP - farP), -1, 0, 0, 2 * farP * nearP / (nearP - farP), 0};
	m_scene.setCameraMatrices(view, proj);
	light(p);

	// the sky and the mountains
	const Vec around = {e[0], e[1], e[2]};
	const Vec fog = fogColor(storm);
	m_scene.setBackgroundColor(float(fog[0]), float(fog[1]), float(fog[2]));
	if (p.traced) hide(m_sky), hide(m_far), m_scene.setTransform(m_farTraced, vec3(around), {});
	else
	{
		paintSky(storm);
		hide(m_farTraced);
		m_scene.setTransform(m_sky, vec3(around), {});
		m_scene.setTransform(m_far, vec3(around), {});
	}

	// haze: what is far takes on its colour; and the snow's fine ridges fade (the path tracer needs neither)
	const auto hazy = [&](Vec3 c, double d) {
		const float k = p.traced ? 0.f : float(fogAt(d, storm));
		return Vec3(c.x + k * (float(fog[0]) - c.x), c.y + k * (float(fog[1]) - c.y), c.z + k * (float(fog[2]) - c.z));
	};
	const Vec3 snow = p.traced ? Vec3(0.93f, 0.965f, 1.f) : Vec3(0.935f, 0.985f, 1.05f);
	for (auto* list : {&m_tiles, &m_ramps})
		for (Tile& t : *list)
		{
			const double d = std::fabs(t.x - x);
			const int level = p.traced ? 0 : int(clip(std::floor((d - 5) / 24 * kSnowLevels), 0, kSnowLevels - 1));
			if (level != t.texture && t.shape >= 0) r->replace_texture(t.shape, m_snowTextures[size_t(level)]), t.texture = level;
			m_scene.setColor(t.id, hazy(snow, d));
		}
	for (size_t k = 0; k < m_pines.size(); ++k)
	{
		const Pine& q = m_pines[k];
		if (q.x < x - 15) continue;
		const double d = std::hypot(q.x - e[0], q.y - e[1]);
		for (size_t n = 0; n < m_pine.parts.size(); ++n)
		{
			const Vec3 c = m_pine.parts[n].color;
			m_scene.setColor(m_pine.ids[k * m_pine.parts.size() + n], hazy({c.x * q.tint.x, c.y * q.tint.y, c.z * q.tint.z}, d));
		}
	}

	// the duck, bunnies, presents, the snowball
	for (size_t k = 0; k < m_duckParts.size(); ++k)
	{
		const float* q = p.links + 7 * m_duckParts[k].link;
		m_scene.setTransform(m_duck[k], {q[0], q[1], q[2]}, {q[3], q[4], q[5], q[6]});
	}
	const auto put = [this](Pool& pool, const Vec& at, double yaw) {
		if ((pool.used + 1) * pool.parts.size() > pool.ids.size()) return;
		for (size_t n = 0; n < pool.parts.size(); ++n) m_scene.setTransform(pool.ids[pool.used * pool.parts.size() + n], vec3(at), turned(yaw));
		++pool.used;
	};
	m_bunny.used = m_gift.used = m_ball.used = 0;
	for (int k : m_bunnies)
	{
		const double cell = 10 * (k >> 1) + 5 - x;
		if (cell < -9 || cell > 60 || (p.pack && uint32_t(p.pack[3 + (k >> 5)]) >> (k & 31) & 1)) continue;
		double b[4];
		if (m_hill.bunny(k >> 1, k & 1, p.time, b)) put(m_bunny, {b[0], b[1], m_hill.height(b[0], b[1]) + b[2]}, std::atan(m_hill.courseSlope(b[0])) + b[3] * kPi / 2);
	}
	for (const Gift& g : m_gifts)
		if (p.pack && g.i > p.pack[2] && g.x - x > -5 && g.x - x < 60) put(m_gift, {g.x, g.y, g.z + 0.03 + 0.02 * std::sin(3 * p.time + g.i)}, 1.2 * p.time + g.i);
	if (p.ball) put(m_ball, {p.ball[0], p.ball[1], p.ball[2]}, 0);
	hideRest(m_bunny);
	hideRest(m_gift);
	hideRest(m_ball);

	// powder, snowfall, confetti
	for (int k = 0; k < kFlakes; ++k)
	{
		if (m_flakes[size_t(k)].on) m_scene.setTransform(m_flakeIds[size_t(k)], vec3(m_flakes[size_t(k)].at), {});
		else hide(m_flakeIds[size_t(k)]);
	}
	const double box[3] = {7.0, 7.0, 3.6}, wind[3] = {0.5 * storm, -2.2 * storm, -0.8 * storm};
	const int falling = int((0.5 + 0.5 * storm) * kFalling);
	for (int k = 0; k < kFalling; ++k)
	{
		Vec at;
		for (size_t c = 0; c < 3; ++c)
		{
			const double q = m_fall[size_t(k)].at[c] * box[c] + (m_fall[size_t(k)].v[c] + wind[c]) * p.time - cam.look[c];
			at[c] = q - box[c] * std::floor(q / box[c]) - 0.5 * box[c] + cam.look[c];
		}
		if (k < falling && dot(at - e, f) > 0.35) m_scene.setTransform(m_fallIds[size_t(k)], vec3(at), {});
		else hide(m_fallIds[size_t(k)]);
	}
	const bool cheer = p.cheer >= 0 && p.cheer < 12;
	if (cheer || m_cheering)
	{
		m_cheering = cheer;
		const double ex = m_hill.length + 5.5, y = m_hill.courseY(ex), t = p.cheer;  // (the duck skis into it)
		const Vec from = {ex, y, m_hill.height(ex, y) + 0.2};
		for (int k = 0; k < kPapers; ++k)
		{
			if (!cheer)
			{
				hide(m_paperIds[size_t(k)]);
				continue;
			}
			const Vec at = from + (1 - std::exp(-1.8 * t)) / 1.8 * m_paper[size_t(k)] - Vec{0, 0, 0.55 * t};
			const double a = 5 * t * m_paper[size_t(k)][0] + k;
			m_scene.setTransform(m_paperIds[size_t(k)], vec3(at), {float(std::sin(a / 2)), 0, 0, float(std::cos(a / 2))});
		}
	}
	m_scene.commitTransforms();
}

}  // namespace ski
}  // namespace b4
