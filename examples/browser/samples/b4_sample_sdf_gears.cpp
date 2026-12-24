// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// b4_sample_sdf_gears.cpp: Direct C++ port of metamorphysics/examples/Metamorphysics/python/sdf_gear_board.py
// using fixed-root 1-DOF ABA articulations (so contacts or mouse dragging can never pull a gear off its axle).
// - Exact sdf_gear_board.py layout: two serpentine rows per board (`Gears per Train`), extra depth layers
//   (`Copies Behind`) linked by violet twin-gear compounds, and extra vertical boards (`Copies Above`) linked
//   by gold idler gears + brackets, with dark fixed axle pegs.
// - Exact sdf_gear_board.py collision modes: Giles & Andrews 2026 SDF-DCD voxel grids or 41-hull convex prisms.
// - Exact sdf_gear_board.py circular GearDrag right-drag handle (raycast with opaque board occlusion + tooth
//   outline test) plus an optional single motorized driver on Gear 0 (with crank handle + Reverse Motor).
#include "b4_sample_common.h"

#include "imgui.h"

#include "bullet4/common/array.h"
#include "bullet4/narrowphase/sdf_collision_cuda.h"
#include "bullet4/rigidbody/gpu_articulations_cuda.h"
#include "bullet4/rigidbody/kernels/robot_dynamics_cuda.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

namespace b4
{
namespace
{
constexpr double kGearSize = 1.5;
constexpr double kGearPitch = 0.92 * kGearSize;  // 1.38
constexpr double kCopyDepth = 2.0;
constexpr double kCopyHeight = 3.0 * kGearPitch;
constexpr float kShaftRadius = 0.09f;
constexpr float kGearRadius = 0.50042f * 1.5f;
constexpr float kCellSize = 6.0f;
constexpr int kGearTeeth = 20;

void appendTri(std::vector<float>& verts9, std::vector<int>& indices, Vec3 a, Vec3 b, Vec3 c, Vec3 n)
{
	const int i0 = int(verts9.size() / 9);
	const Vec3 p[3] = {a, b, c};
	for (const auto& q : p) verts9.insert(verts9.end(), {q.x, q.y, q.z, 1.f, n.x, n.y, n.z, 0.f, 0.f});
	indices.insert(indices.end(), {i0, i0 + 1, i0 + 2});
}

void appendBox(std::vector<float>& verts9, std::vector<int>& indices, Vec3 c, Vec3 h)
{
	const Vec3 v[8] = {
		Vec3(c.x - h.x, c.y - h.y, c.z - h.z), Vec3(c.x + h.x, c.y - h.y, c.z - h.z),
		Vec3(c.x + h.x, c.y + h.y, c.z - h.z), Vec3(c.x - h.x, c.y + h.y, c.z - h.z),
		Vec3(c.x - h.x, c.y - h.y, c.z + h.z), Vec3(c.x + h.x, c.y - h.y, c.z + h.z),
		Vec3(c.x + h.x, c.y + h.y, c.z + h.z), Vec3(c.x - h.x, c.y + h.y, c.z + h.z),
	};
	auto quad = [&](int a, int b, int cc, int d, Vec3 n) {
		appendTri(verts9, indices, v[a], v[b], v[cc], n);
		appendTri(verts9, indices, v[a], v[cc], v[d], n);
	};
	quad(4, 5, 6, 7, Vec3(0, 0, 1));
	quad(1, 0, 3, 2, Vec3(0, 0, -1));
	quad(5, 1, 2, 6, Vec3(1, 0, 0));
	quad(0, 4, 7, 3, Vec3(-1, 0, 0));
	quad(7, 6, 2, 3, Vec3(0, 1, 0));
	quad(0, 1, 5, 4, Vec3(0, -1, 0));
}

void appendCylinderZ(std::vector<float>& verts9, std::vector<int>& indices, float cx, float cy, float z0, float z1,
					 float radius, int segs = 16)
{
	for (int i = 0; i < segs; ++i)
	{
		const float a0 = 2.f * kPi * float(i) / float(segs);
		const float a1 = 2.f * kPi * float(i + 1) / float(segs);
		const float c0 = std::cos(a0), s0 = std::sin(a0);
		const float c1 = std::cos(a1), s1 = std::sin(a1);
		const Vec3 b0(cx + radius * c0, cy + radius * s0, z0);
		const Vec3 b1(cx + radius * c1, cy + radius * s1, z0);
		const Vec3 t0(cx + radius * c0, cy + radius * s0, z1);
		const Vec3 t1(cx + radius * c1, cy + radius * s1, z1);
		const Vec3 n(std::cos(0.5f * (a0 + a1)), std::sin(0.5f * (a0 + a1)), 0.f);
		appendTri(verts9, indices, b0, b1, t1, n);
		appendTri(verts9, indices, b0, t1, t0, n);
		appendTri(verts9, indices, Vec3(cx, cy, z1), t0, t1, Vec3(0, 0, 1));
		appendTri(verts9, indices, Vec3(cx, cy, z0), b1, b0, Vec3(0, 0, -1));
	}
}

struct GearAsset
{
	std::vector<float> verts9;
	std::vector<int> indices;
	std::vector<std::array<float, 2>> outline;
	std::vector<float> grid;
	std::vector<float> seeds;
	int dims[3] = {107, 107, 25};
	float origin[3] = {};
	float spacing[3] = {};
	float half[3] = {0.75f, 0.75f, 0.16f};
	float mass = 1.0f;
	float inertia[3] = {0.2f, 0.2f, 0.35f};
	bool hasSdfGrid = false;

	template <typename T>
	static bool readNpy(const std::string& dir, const char* name, size_t count, std::vector<T>& out)
	{
		const std::string file = dir + "/" + name + ".npy";
		std::ifstream in(file, std::ios::binary);
		if (!in) return false;
		unsigned char hdr[10];
		if (!in.read(reinterpret_cast<char*>(hdr), 10)) return false;
		if (std::string(reinterpret_cast<char*>(hdr), 8) != std::string("\x93NUMPY\1\0", 8)) return false;
		const size_t hlen = size_t(hdr[8]) + 256u * size_t(hdr[9]);
		in.seekg(static_cast<std::streamoff>(hlen), std::ios::cur);
		out.resize(count);
		return bool(in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(count * sizeof(T))));
	}

	bool loadFromDir(const std::string& dir)
	{
		constexpr float s = float(kGearSize);
		std::vector<float> v, n, base, values, tensor, spc, vol;
		std::vector<uint32_t> idx;
		if (!readNpy(dir, "vertices", 522 * 3, v) || !readNpy(dir, "normals", 522 * 3, n) ||
			!readNpy(dir, "indices", 1200, idx) || !readNpy(dir, "seeds", 148 * 3, seeds) ||
			!readNpy(dir, "values", 107 * 25 * 107, values) || !readNpy(dir, "origin", 3, base) ||
			!readNpy(dir, "spacing", 1, spc) || !readNpy(dir, "volume", 1, vol) || !readNpy(dir, "inertia", 9, tensor))
			return false;

		indices.resize(idx.size());
		for (size_t i = 0; i < idx.size(); ++i) indices[i] = int(idx[i]);

		verts9.clear();
		outline.clear();
		half[0] = half[1] = half[2] = 0.f;
		for (size_t i = 0; i < v.size(); i += 3)
		{
			const float x = s * v[i], y = -s * v[i + 2], z = s * v[i + 1];
			verts9.insert(verts9.end(), {x, y, z, 1.f, n[i], -n[i + 2], n[i + 1], 0.f, 0.f});
			half[0] = std::max(half[0], std::fabs(x));
			half[1] = std::max(half[1], std::fabs(y));
			half[2] = std::max(half[2], std::fabs(z));
			if (std::hypot(x, y) > 0.3f * s) outline.push_back({x, y});
		}
		std::sort(outline.begin(), outline.end());
		outline.erase(std::unique(outline.begin(), outline.end()), outline.end());
		std::sort(outline.begin(), outline.end(), [](const auto& a, const auto& b) {
			return std::atan2(a[1], a[0]) < std::atan2(b[1], b[0]);
		});

		for (size_t i = 0; i < seeds.size(); i += 3)
		{
			std::swap(seeds[i + 1], seeds[i + 2]);
			seeds[i] *= s;
			seeds[i + 1] *= -s;
			seeds[i + 2] *= s;
		}
		grid.clear();
		grid.reserve(values.size());
		for (int x = 0; x < dims[0]; ++x)
			for (int y = dims[1] - 1; y >= 0; --y)
				for (int z = 0; z < dims[2]; ++z)
					grid.push_back(s * values[(x * dims[2] + z) * dims[1] + y]);

		const float delta = spc[0];
		origin[0] = s * base[0];
		origin[1] = -s * (base[2] + float(dims[1] - 1) * delta);
		origin[2] = s * base[1];
		for (int i = 0; i < 3; ++i) spacing[i] = s * delta;
		mass = vol[0] * (s * s * s);
		const int diag[3] = {0, 8, 4};
		for (int i = 0; i < 3; ++i) inertia[i] = tensor[diag[i]] * (s * s * s * s * s);
		hasSdfGrid = true;
		return true;
	}

	void buildProceduralFallback()
	{
		verts9.clear();
		indices.clear();
		outline.clear();
		hasSdfGrid = false;
		const float rRoot = 0.62f, rTip = 0.74f, hz = 0.14f;
		half[0] = half[1] = rTip;
		half[2] = hz;
		mass = 0.85f;
		inertia[0] = inertia[1] = 0.14f;
		inertia[2] = 0.25f;

		for (int t = 0; t < kGearTeeth; ++t)
		{
			const float base = 2.f * kPi * float(t) / float(kGearTeeth);
			const float step = 2.f * kPi / float(kGearTeeth);
			const float ang[5] = {base + 0.00f * step, base + 0.16f * step, base + 0.36f * step, base + 0.56f * step,
								  base + 0.76f * step};
			const float rad[5] = {rRoot, rRoot + 0.02f, rTip, rTip, rRoot + 0.02f};
			for (int k = 0; k < 5; ++k) outline.push_back({rad[k] * std::cos(ang[k]), rad[k] * std::sin(ang[k])});
		}
		const int m = int(outline.size());
		for (int i = 0; i < m; ++i)
		{
			const auto a = outline[i], b = outline[(i + 1) % m];
			appendTri(verts9, indices, Vec3(0, 0, hz), Vec3(a[0], a[1], hz), Vec3(b[0], b[1], hz), Vec3(0, 0, 1));
			appendTri(verts9, indices, Vec3(0, 0, -hz), Vec3(b[0], b[1], -hz), Vec3(a[0], a[1], -hz), Vec3(0, 0, -1));
			const float dx = b[0] - a[0], dy = b[1] - a[1], l = std::hypot(dx, dy);
			const Vec3 n(l > 1e-6f ? dy / l : 1.f, l > 1e-6f ? -dx / l : 0.f, 0.f);
			appendTri(verts9, indices, Vec3(a[0], a[1], -hz), Vec3(b[0], b[1], -hz), Vec3(b[0], b[1], hz), n);
			appendTri(verts9, indices, Vec3(a[0], a[1], -hz), Vec3(b[0], b[1], hz), Vec3(a[0], a[1], hz), n);
		}
	}

	bool contains(float x, float y) const
	{
		if (outline.empty()) return false;
		bool inside = false;
		auto a = outline.back();
		for (const auto& b : outline)
		{
			if ((a[1] > y) != (b[1] > y) && x < a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1])) inside = !inside;
			a = b;
		}
		return inside;
	}

	// Exact sdf_gear_board.py / GearGeometry.h convex decomposition: 1 root hub + 2 convex pieces per flared tooth!
	std::vector<std::vector<std::array<float, 2>>> convexPieces() const
	{
		std::vector<std::vector<std::array<float, 2>>> result;
		if (int(outline.size()) != 5 * kGearTeeth) return result;
		auto dist = [](const std::array<float, 2>& p) { return std::hypot(p[0], p[1]); };
		const auto root = std::min_element(outline.begin(), outline.end(),
										   [&](const auto& a, const auto& b) { return dist(a) < dist(b); });
		const size_t rootIdx = size_t(root - outline.begin());
		auto pt = [&](int i) { return outline[(rootIdx + size_t(i)) % outline.size()]; };
		result.emplace_back();
		for (int t = 0; t < kGearTeeth; ++t)
		{
			result[0].push_back(pt(5 * t + 0));
			result.push_back({pt(5 * t + 1), pt(5 * t + 2), pt(5 * t + 3), pt(5 * t + 4)});
			result.push_back({pt(5 * t + 4), pt(5 * t + 5), pt(5 * t + 0), pt(5 * t + 1)});
		}
		return result;
	}
};

class SdfGearsSample final : public Example
{
public:
	~SdfGearsSample() override { cleanup(); }

	void defineParams(ParamList& p) override
	{
#if defined(__EMSCRIPTEN__)
		p.addInt("Gears per Train", 10, 2, 40, true, "Two serpentine rows of gears per board (sdf_gear_board.py default 10)");
		p.addInt("Copies Behind (Z)", 0, 0, 10, true, "Extra depth layers linked by violet twin-gear shafts");
		p.addInt("Copies Above (Y)", 0, 0, 10, true, "Extra stacked boards linked by gold idler gears");
#elif defined(B4_CPU)
		p.addInt("Gears per Train", 10, 2, 60, true, "Two serpentine rows of gears per board (sdf_gear_board.py)");
		p.addInt("Copies Behind (Z)", 1, 0, 20, true, "Extra depth layers linked by violet twin-gear shafts");
		p.addInt("Copies Above (Y)", 1, 0, 20, true, "Extra stacked boards linked by gold idler gears");
#else
		p.addInt("Gears per Train", 20, 2, 80, true,
				 "Two serpentine rows of gears per board (scale up to 40 x 20 behind x 30 above = 26k+ gears!)");
		p.addInt("Copies Behind (Z)", 4, 0, 40, true, "Extra depth layers linked by violet twin-gear shafts");
		p.addInt("Copies Above (Y)", 4, 0, 40, true, "Extra stacked boards linked by gold idler gears");
#endif
#if defined(__EMSCRIPTEN__)
		p.addCombo("Collision", {"Convex Compound (41 hulls)"}, 0, true,
				   "Tooth collision: native 41-hull convex prism decomposition (SDF-DCD uses native warp fibers)");
#else
		p.addCombo("Collision", {"SDF-DCD (voxel grid)", "Convex Compound (41 hulls)"}, 0, true,
				   "Tooth collision: Giles & Andrews 2026 SDF-DCD or native 41-hull convex prism decomposition");
#endif
		p.addBool("Motorize Gear 0", true, false,
				  "Drive ONLY Gear 0 (red crank); every other gear is unmotorized and driven purely by tooth contacts");
		p.addFloat("Motor Speed (rad/s)", 1.5f, -5.0f, 5.0f, false, "Target angular velocity of motorized Gear 0");
		p.addBool("Auto-Reverse Drive", true, false,
				  "Automatically reverse Gear 0 motor direction every N seconds to showcase backlash wave propagation");
		p.addFloat("Reverse Interval (s)", 3.0f, 1.0f, 30.0f, false, "Seconds between automatic motor direction reversals");
		p.addButton("Reverse Motor", "Reverse Gear 0 motor direction immediately");
	}

	void setup(ExampleContext& ctx) override
	{
		cleanup();

		if (!m_assetLoaded)
		{
#ifdef B4_GEAR_ASSET_DIR
			m_assetLoaded = m_asset.loadFromDir(B4_GEAR_ASSET_DIR);
#endif
			if (!m_assetLoaded && !ctx.dataDir.empty())
				m_assetLoaded = m_asset.loadFromDir(ctx.dataDir + "/gear_asset");
			if (!m_assetLoaded)
			{
				m_asset.buildProceduralFallback();
				m_assetLoaded = true;
			}
		}

#if defined(__EMSCRIPTEN__)
		const int count = std::clamp(ctx.params->getInt("Gears per Train", 10), 2, 40);
		const int behind = std::clamp(ctx.params->getInt("Copies Behind (Z)", 0), 0, 10);
		const int above = std::clamp(ctx.params->getInt("Copies Above (Y)", 0), 0, 10);
#elif defined(B4_CPU)
		const int count = std::clamp(ctx.params->getInt("Gears per Train", 10), 2, 60);
		const int behind = std::clamp(ctx.params->getInt("Copies Behind (Z)", 1), 0, 20);
		const int above = std::clamp(ctx.params->getInt("Copies Above (Y)", 1), 0, 20);
#else
		const int count = std::clamp(ctx.params->getInt("Gears per Train", 20), 2, 80);
		const int behind = std::clamp(ctx.params->getInt("Copies Behind (Z)", 4), 0, 40);
		const int above = std::clamp(ctx.params->getInt("Copies Above (Y)", 4), 0, 40);
#endif
		m_count = count;
		m_behind = behind;
		m_above = above;
#if defined(__EMSCRIPTEN__)
		m_useSdf = false;
#else
		m_useSdf = (ctx.params->getInt("Collision", 0) == 0) && m_asset.hasSdfGrid;
#endif

		// Exact sdf_gear_board.py layout:
		//   - Two serpentine rows per board: row 0 left-to-right, row 1 right-to-left.
		//   - Copies (k, m) for k in 0..behind, m in 0..above; odd m flips phase so gold idlers mesh both copies.
		//   - Gold idler above top-left gear (row 0, col 0) of every copy with m < above.
		//   - Violet twin-gear compound linking each bottom copy (k, 0) to (k+1, 0), alternating col=width / col=-1.
		const int width = (count + 1) / 2;
		const double left = -0.5 * double(width - 1) * kGearPitch;
		const double top = 2.0 + 0.5 * kGearPitch;
		m_boardHalf = Vec3(float(3.9 + 0.5 * double(width - 5) * kGearPitch), 1.7f, 0.10f);

		m_boards.clear();
		m_gears.clear();
		const int numCopies = (behind + 1) * (above + 1);
		m_boards.reserve(size_t(numCopies));
		m_gears.reserve(size_t(numCopies * count + (behind + 1) * above + behind));

		for (int k = 0; k <= behind; ++k)
		{
			for (int m = 0; m <= above; ++m)
			{
				m_boards.push_back(Vec3(0.f, float(2.0 + double(m) * kCopyHeight), float(-0.38 - double(k) * kCopyDepth)));
				for (int i = 0; i < count; ++i)
				{
					const int row = (i >= width) ? 1 : 0;
					const int col = row ? (count - 1 - i) : i;
					const int parity = (row + col + m) & 1;
					m_gears.push_back(GearSpec{
						Vec3(float(left + double(col) * kGearPitch),
							 float(top - double(row) * kGearPitch + double(m) * kCopyHeight),
							 float(-double(k) * kCopyDepth)),
						parity, Kind::Train, i, 0, -1});
				}
			}
		}
		m_numTrainGears = int(m_gears.size());

		// Gold idler gears linking stacked copies vertically.
		for (int k = 0; k <= behind; ++k)
		{
			for (int m = 0; m < above; ++m)
			{
				m_gears.push_back(GearSpec{
					Vec3(float(left), float(top + kGearPitch + double(m) * kCopyHeight), float(-double(k) * kCopyDepth)),
					(m + 1) & 1, Kind::Idler, -1, 0, -1});
			}
		}
		m_numSingles = int(m_gears.size());

		// Violet twin-gear compound shafts linking depth layers k and k+1.
		for (int k = 0; k < behind; ++k)
		{
			const int col = (k & 1) ? -1 : width;
			const int parity = ((col % 2) + 2) % 2;
			m_gears.push_back(GearSpec{
				Vec3(float(left + double(col) * kGearPitch), float(top), float(-(double(k) + 0.5) * kCopyDepth)),
				parity, Kind::Compound, -1, 1, -1});
		}

		m_numBoards = int(m_boards.size());
		m_numGears = int(m_gears.size());
		m_numTwins = m_numGears - m_numSingles;
		const int numIdlers = m_numSingles - m_numTrainGears;

		const int totalBodies = m_numBoards + m_numGears;
		const bool showPegs = (m_numSingles <= 8192);
		ctx.scene->reserveInstances(totalBodies + (showPegs ? m_numSingles : 0) + numIdlers + 16);

		b4_Config cfg;
		cfg.m_maxConvexBodies = std::max(64, totalBodies + 8);
		cfg.m_maxConvexShapes = 96;
		cfg.m_maxBroadphasePairs = std::max(4096, totalBodies * 16);
		cfg.m_maxContactCapacity = std::max(1 << 15, totalBodies * 16);
		cfg.m_maxFacesPerShape = 32;
		cfg.m_maxConvexVertices = 8192;
		cfg.m_maxConvexIndices = 32768;
		cfg.m_maxConvexUniqueEdges = 8192;
		cfg.m_maxCompoundChildShapes = 256;

		cudaStreamCreate(&m_stream);
		m_bp = createBroadphase(ctx.solver->broadphase, m_stream);
		m_np = new b4_GpuNarrowPhaseCUDA(cfg, m_stream);
		m_pipeline = new b4_GpuRigidBodyPipelineCUDA(m_np, m_bp, cfg, m_stream);
		m_pipeline->setCenterOfMassOffsets(false);
		m_pipeline->setSolverType(B4_SOLVER_PGS);
		const float grav[3] = {0.f, -9.81f, 0.f};
		m_pipeline->setGravity(grav);
		m_pipeline->setBatchCellSize(kCellSize);

		const Vec3 ext(2.f * m_boardHalf.x + (behind ? float(2.0 * kGearPitch) : 0.f),
					   2.f * m_boardHalf.y + float(kCopyHeight * above),
					   2.f * m_boardHalf.z + float(kCopyDepth * behind));
		int grid[3] = {2, 2, 2};
		const float extA[3] = {ext.x, ext.y, ext.z};
		for (int i = 0; i < 3; ++i)
			while (kCellSize * float(grid[i]) < extA[i] && grid[i] < 65536) grid[i] *= 2;
		while (1LL * grid[0] * grid[1] * grid[2] > 65536)
			*std::max_element(grid, grid + 3) /= 2;
		m_pipeline->setSolverGridDimensions(grid[0], grid[1], grid[2]);
#ifndef __EMSCRIPTEN__
		m_pipeline->getArticulations()->setColouring(b4_GpuArticulationsCUDA::COLOURING_CELLS);
#endif
		m_pipeline->getArticulations()->setResponseEverySubstep(false);
#ifndef B4_CPU
		m_pipeline->setUseCudaGraph(true);
#endif
		{
			auto pgs = m_pipeline->getPgsContactSolver()->getOptions();
			pgs.substeps = 4;
			pgs.contactHertz = 60.f;
			pgs.contactDampingRatio = 10.f;
			pgs.linearSlop = 0.001f;
			pgs.warmStartTolerance = 0.025f;
			pgs.contactSpeed = 1.f;
			m_pipeline->getPgsContactSolver()->setOptions(pgs);
		}

		if (m_useSdf)
		{
			int cudaDev = 0;
#if !defined(B4_CPU) && !defined(__EMSCRIPTEN__)
			cudaGetDevice(&cudaDev);
#endif
			m_sdf = std::make_unique<b4_SdfCollisionCUDA>(totalBodies, 4 * totalBodies + 128, cudaDev);
			auto ss = m_sdf->settings();
			ss.iterations = 50;
			ss.seeds = 5;
			ss.margin = 0.012f;
			ss.contactOffset = 0.003f;
			ss.tolerance = 0.0025f;
			ss.epsilon = ss.alpha = 0.001f;
			ss.cacheReplacementThreshold = 0.008f;
			m_sdf->setSettings(ss);
		}

		// Visual shapes matching sdf_gear_board.py (+ clear indicator bar & Gear 0 motor crank).
		const int boardVis = ctx.scene->registerBox(m_boardHalf.x, m_boardHalf.y, m_boardHalf.z);
		ctx.scene->setShapeMaterial(boardVis, MaterialType::Lambertian, 0.45f);

		std::vector<float> gearV = m_asset.verts9;
		std::vector<int> gearI = m_asset.indices;
		appendBox(gearV, gearI, Vec3(0.34f, 0.f, m_asset.half[2] + 0.025f), Vec3(0.22f, 0.055f, 0.025f));
		const int gearVis = ctx.scene->registerMesh(gearV.data(), int(gearV.size() / 9), gearI.data(), int(gearI.size()));
		ctx.scene->setShapeMaterial(gearVis, MaterialType::Metal, 0.22f);

		std::vector<float> driverV = gearV;
		std::vector<int> driverI = gearI;
		appendCylinderZ(driverV, driverI, 0.f, 0.f, m_asset.half[2], m_asset.half[2] + 0.20f, 0.22f, 18);
		appendBox(driverV, driverI, Vec3(0.26f, 0.f, m_asset.half[2] + 0.16f), Vec3(0.32f, 0.09f, 0.06f));
		appendCylinderZ(driverV, driverI, 0.50f, 0.f, m_asset.half[2] + 0.18f, m_asset.half[2] + 0.65f, 0.085f, 14);
		const int driverVis =
			ctx.scene->registerMesh(driverV.data(), int(driverV.size() / 9), driverI.data(), int(driverI.size()));
		ctx.scene->setShapeMaterial(driverVis, MaterialType::Metal, 0.15f);

		int motorBezelVis = -1;
		{
			std::vector<float> mv;
			std::vector<int> mi;
			appendCylinderZ(mv, mi, 0.f, 0.f, -0.32f, -m_asset.half[2] - 0.01f, kGearRadius * 1.15f, 24);
			motorBezelVis = ctx.scene->registerMesh(mv.data(), int(mv.size() / 9), mi.data(), int(mi.size()));
			ctx.scene->setShapeMaterial(motorBezelVis, MaterialType::Metal, 0.18f);
		}

		int pegVis = -1;
		if (showPegs)
		{
			std::vector<float> pv;
			std::vector<int> pi;
			appendCylinderZ(pv, pi, 0.f, 0.f, -0.28f, 0.17f, kShaftRadius, 16);
			pegVis = ctx.scene->registerMesh(pv.data(), int(pv.size() / 9), pi.data(), int(pi.size()));
			ctx.scene->setShapeMaterial(pegVis, MaterialType::Metal, 0.35f);
		}

		int bracketVis = -1;
		if (numIdlers > 0)
		{
			bracketVis = ctx.scene->registerBox(0.3f, float(0.5 * kCopyHeight) - m_boardHalf.y + 0.1f, m_boardHalf.z);
			ctx.scene->setShapeMaterial(bracketVis, MaterialType::Lambertian, 0.45f);
		}

		auto makePrism = [&](const std::vector<std::array<float, 2>>& poly, float hz) {
			std::vector<float> verts;
			for (float z : {-hz, hz})
				for (const auto& pt : poly) verts.insert(verts.end(), {pt[0], pt[1], z});
			const float u[4] = {1, 1, 1, 1};
			return m_np->registerConvexHullShape(verts.data(), 3 * sizeof(float), int(verts.size() / 3), u);
		};
		auto makeBox = [&](float hx, float hy, float hz) {
			return makePrism({{-hx, -hy}, {hx, -hy}, {hx, hy}, {-hx, hy}}, hz);
		};

		// Static boards.
		const int boardShape = makeBox(m_boardHalf.x, m_boardHalf.y, m_boardHalf.z);
		const float boardParams[3] = {m_boardHalf.x, m_boardHalf.y, m_boardHalf.z};
		const float boardAabb[6] = {-m_boardHalf.x, -m_boardHalf.y, -m_boardHalf.z, m_boardHalf.x, m_boardHalf.y,
									m_boardHalf.z};
		const int boardSdf =
			m_sdf ? m_sdf->addShape(b4_SdfCollisionCUDA::BOX, b4_Span<const float>(boardParams, 3),
									b4_Span<const float>(boardAabb, 6), b4_Span<const float>())
				  : -1;
		for (int i = 0; i < m_numBoards; ++i)
		{
			const float p[4] = {m_boards[i].x, m_boards[i].y, m_boards[i].z, 0.f};
			const float q[4] = {0, 0, 0, 1};
			const int id = m_pipeline->registerPhysicsInstance(0.f, p, q, boardShape, 0, false);
			m_np->getInternalData()->m_bodyBufferCPU->at(id).m_frictionCoeff = std::sqrt(0.7f);
			if (m_sdf) m_sdf->setBodyShape(id, boardSdf);
			const int inst = ctx.scene->addInstance(boardVis, m_boards[i], Quat(), Vec3(0.32f, 0.35f, 0.38f));
			ctx.scene->bindBodyInstance(id, inst);
		}

		// Gear collision shape (SDF voxel grid or exact 41-hull convex decomposition).
		int gearCol = -1, gearSdf = -1;
		std::vector<int> convexParts;
		if (m_sdf)
		{
			gearSdf = m_sdf->addGrid(m_asset.grid.data(), m_asset.dims, m_asset.origin, m_asset.spacing,
									 b4_Span<const float>(m_asset.seeds.data(), m_asset.seeds.size()));
			gearCol = makeBox(m_asset.half[0] + 0.025f, m_asset.half[1] + 0.025f, m_asset.half[2] + 0.025f);
		}
		else
		{
			b4_AlignedObjectArray<b4_GpuChildShape> children;
			for (const auto& poly : m_asset.convexPieces())
			{
				convexParts.push_back(makePrism(poly, m_asset.half[2]));
				b4_GpuChildShape ch{};
				ch.m_childPosition = b4_MakeVector3(0, 0, 0);
				ch.m_childOrientation = b4_Quaternion(0, 0, 0, 1);
				ch.m_shapeIndex = convexParts.back();
				children.push_back(ch);
			}
			gearCol = m_np->registerCompoundShape(&children);
		}

		// Twin-gear compound shaft linking depth layers.
		int doubleCol = gearCol, doubleSdf = gearSdf, doubleVis = gearVis;
		const float twinH = float(0.5 * kCopyDepth);
		const float shaftMass = kPi * kShaftRadius * kShaftRadius * float(kCopyDepth);
		const float twinMass = 2.f * m_asset.mass + shaftMass;
		const float twinIx = 2.f * (m_asset.inertia[0] + m_asset.mass * twinH * twinH) +
							 shaftMass * (3.f * kShaftRadius * kShaftRadius + float(kCopyDepth * kCopyDepth)) / 12.f;
		const float twinIy = 2.f * (m_asset.inertia[1] + m_asset.mass * twinH * twinH) +
							 shaftMass * (3.f * kShaftRadius * kShaftRadius + float(kCopyDepth * kCopyDepth)) / 12.f;
		const float twinIz = 2.f * m_asset.inertia[2] + 0.5f * shaftMass * kShaftRadius * kShaftRadius;

		if (behind > 0)
		{
			const int nv = int(gearV.size() / 9);
			std::vector<float> dv;
			std::vector<int> di;
			dv.reserve(gearV.size() * 2 + 1024);
			di.reserve(gearI.size() * 2 + 512);
			for (int copy = 0; copy < 2; ++copy)
			{
				const float dz = copy ? -twinH : twinH;
				const int baseV = copy * nv;
				for (int i = 0; i < nv; ++i)
				{
					const float* v = gearV.data() + size_t(i) * 9;
					dv.insert(dv.end(), {v[0], v[1], v[2] + dz, v[3], v[4], v[5], v[6], v[7], v[8]});
				}
				for (int idx : gearI) di.push_back(baseV + idx);
			}
			appendCylinderZ(dv, di, 0.f, 0.f, -twinH, twinH, kShaftRadius, 16);
			doubleVis = ctx.scene->registerMesh(dv.data(), int(dv.size() / 9), di.data(), int(di.size()));
			ctx.scene->setShapeMaterial(doubleVis, MaterialType::Metal, 0.22f);

			b4_AlignedObjectArray<b4_GpuChildShape> ch;
			if (m_sdf)
			{
				const float q = std::sqrt(0.5f);
				const float shP[2] = {kShaftRadius, twinH};
				const float shBox[6] = {-kShaftRadius, -twinH, -kShaftRadius, kShaftRadius, twinH, kShaftRadius};
				const int shaft =
					m_sdf->addShape(b4_SdfCollisionCUDA::CYLINDER, b4_Span<const float>(shP, 2),
									b4_Span<const float>(shBox, 6), b4_Span<const float>());
				const int cShapes[3] = {gearSdf, gearSdf, shaft};
				const float cXforms[21] = {0.f, 0.f, twinH, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, -twinH, 0.f,
										   0.f, 0.f, 1.f,   0.f, 0.f, 0.f, q,   0.f, 0.f, q};
				doubleSdf = m_sdf->addCompound(b4_Span<const int>(cShapes, 3), b4_Span<const float>(cXforms, 21));
				b4_GpuChildShape c0{}, c1{}, c2{};
				c0.m_childPosition = b4_MakeVector3(0, 0, twinH);
				c0.m_childOrientation = b4_Quaternion(0, 0, 0, 1);
				c0.m_shapeIndex = gearCol;
				c1 = c0;
				c1.m_childPosition = b4_MakeVector3(0, 0, -twinH);
				c2.m_childPosition = b4_MakeVector3(0, 0, 0);
				c2.m_childOrientation = b4_Quaternion(q, 0, 0, q);
				c2.m_shapeIndex = makeBox(kShaftRadius, kShaftRadius, twinH);
				ch.push_back(c0);
				ch.push_back(c1);
				ch.push_back(c2);
			}
			else
			{
				for (float z : {twinH, -twinH})
				{
					for (int part : convexParts)
					{
						b4_GpuChildShape c{};
						c.m_childPosition = b4_MakeVector3(0, 0, z);
						c.m_childOrientation = b4_Quaternion(0, 0, 0, 1);
						c.m_shapeIndex = part;
						ch.push_back(c);
					}
				}
				std::vector<std::array<float, 2>> ring;
				for (int i = 0; i < 16; ++i)
					ring.push_back({kShaftRadius * std::cos(i * kPi / 8.f), kShaftRadius * std::sin(i * kPi / 8.f)});
				b4_GpuChildShape sh{};
				sh.m_childPosition = b4_MakeVector3(0, 0, 0);
				sh.m_childOrientation = b4_Quaternion(0, 0, 0, 1);
				sh.m_shapeIndex = makePrism(ring, twinH);
				ch.push_back(sh);
			}
			doubleCol = m_np->registerCompoundShape(&ch);
		}

		// Exact sdf_gear_board.py color palette.
		static const Vec3 kColors[10] = {
			Vec3(0.93f, 0.63f, 0.31f), Vec3(0.27f, 0.73f, 0.73f), Vec3(0.82f, 0.87f, 0.90f), Vec3(0.89f, 0.47f, 0.29f),
			Vec3(0.36f, 0.72f, 0.70f), Vec3(0.93f, 0.65f, 0.34f), Vec3(0.78f, 0.84f, 0.89f), Vec3(0.28f, 0.70f, 0.71f),
			Vec3(0.90f, 0.48f, 0.30f), Vec3(0.94f, 0.69f, 0.36f)};

		m_gearInsts.resize(size_t(m_numGears));
		b4_Array<int> singleBodies, singleColours;
		b4_Array<float> singleOrigins;
		b4_Array<int> twinBodies, twinColours;
		b4_Array<float> twinOrigins;
		std::vector<float> singleInitQ, twinInitQ;
		singleInitQ.reserve(size_t(m_numSingles));
		twinInitQ.reserve(size_t(m_numTwins));

		for (int i = 0; i < m_numGears; ++i)
		{
			auto& g = m_gears[i];
			const bool doubled = (g.kind == Kind::Compound);
			const float ang = float(double(g.parity) * double(kPi) / double(kGearTeeth));
			const Quat q = quatFromAxisAngle(Vec3(0.f, 0.f, 1.f), ang);
			const float p[4] = {g.center.x, g.center.y, g.center.z, 0.f};
			const float q4[4] = {q.x, q.y, q.z, q.w};
			const float mass = doubled ? twinMass : m_asset.mass;
			const int id = m_pipeline->registerPhysicsInstance(mass, p, q4, doubled ? doubleCol : gearCol, 0, false);
			auto* data = m_np->getInternalData();
			data->m_bodyBufferCPU->at(id).m_frictionCoeff = 0.12f;
			const float ix = doubled ? twinIx : m_asset.inertia[0];
			const float iy = doubled ? twinIy : m_asset.inertia[1];
			const float iz = doubled ? twinIz : m_asset.inertia[2];
			auto inv = b4_MakeVector3(1.f / ix, 1.f / iy, 1.f / iz);
			auto& tensor = data->m_inertiaBufferCPU->at(id);
			tensor.m_initInvInertia.setValue(inv.x, 0, 0, 0, inv.y, 0, 0, 0, inv.z);
			const b4_Matrix3x3 rot(b4_Quaternion(q.x, q.y, q.z, q.w));
			tensor.m_invInertiaWorld = rot.scaled(inv) * rot.transpose();
			if (m_sdf) m_sdf->setBodyShape(id, doubled ? doubleSdf : gearSdf);

			if (!doubled)
			{
				g.groupIdx = 0;
				g.copyIdx = int(singleInitQ.size());
				singleBodies.push_back(id);
				singleColours.push_back(g.parity);
				singleOrigins.push_back(g.center.x);
				singleOrigins.push_back(g.center.y);
				singleOrigins.push_back(g.center.z);
				singleInitQ.push_back(ang);
			}
			else
			{
				g.groupIdx = 1;
				g.copyIdx = int(twinInitQ.size());
				twinBodies.push_back(id);
				twinColours.push_back(g.parity);
				twinOrigins.push_back(g.center.x);
				twinOrigins.push_back(g.center.y);
				twinOrigins.push_back(g.center.z);
				twinInitQ.push_back(ang);
			}

			const int visMesh = (i == 0) ? driverVis : (doubled ? doubleVis : gearVis);
			const Vec3 col = (i == 0) ? Vec3(0.98f, 0.24f, 0.10f)
									  : (g.kind == Kind::Idler
											 ? Vec3(0.96f, 0.80f, 0.30f)
											 : (doubled ? Vec3(0.62f, 0.52f, 0.85f) : kColors[g.trainSlot % 10]));
			const int inst = ctx.scene->addInstance(visMesh, g.center, q, col);
			ctx.scene->bindBodyInstance(id, inst);
			m_gearInsts[i] = inst;
		}

		// Static visual pegs, Gear 0 gold motor bezel, and vertical idler brackets (follow body instances).
		if (motorBezelVis >= 0 && !m_gears.empty())
			ctx.scene->addInstance(motorBezelVis, m_gears[0].center, Quat(), Vec3(1.0f, 0.80f, 0.14f));
		if (showPegs && pegVis >= 0)
		{
			for (int i = 1; i < m_numSingles; ++i)
				ctx.scene->addInstance(pegVis, m_gears[i].center, Quat(), Vec3(0.18f, 0.20f, 0.23f));
		}
		if (bracketVis >= 0)
		{
			for (int i = m_numTrainGears; i < m_numSingles; ++i)
			{
				const Vec3 p(m_gears[i].center.x, m_gears[i].center.y, m_gears[i].center.z - 0.38f);
				ctx.scene->addInstance(bracketVis, p, Quat(), Vec3(0.32f, 0.35f, 0.38f));
			}
		}

		// Fixed-root 1-DOF revolute ABA articulation models (zero hinge drift, zero tilting).
		auto makeGearModel = [](float mass, float ix, float iy, float iz, float damping) {
			b4_GpuArticulationsCUDA::RobotModel m;
			m.floating = false;
			m.parent = {-1, 0};
			m.joint = {b4_cuda::robot::kJointBase, b4_cuda::robot::kJointRevolute};
			m.rotation = {0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f};
			m.translation = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
			m.axis = {0.f, 0.f, 1.f, 0.f, 0.f, 1.f};
			m.armature = {0.f, 0.002f};
			m.effortLimit = {-1.f, -1.f};
			m.damping = {0.f, damping};
			m.mass = {1.f, mass};
			m.com = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
			m.inertia = {1.f, 1.f, 1.f, 0.f, 0.f, 0.f, ix, iy, iz, 0.f, 0.f, 0.f};
			m.linkBody = {1};
			m.linkRotation = {0.f, 0.f, 0.f, 1.f};
			m.linkTranslation = {0.f, 0.f, 0.f};
			m.gravityScale = 0.f;
			return m;
		};

		auto* art = m_pipeline->getArticulations();
		const int singleModelId = art->addRobotModel(
			makeGearModel(m_asset.mass, m_asset.inertia[0], m_asset.inertia[1], m_asset.inertia[2], 0.015f));
		m_singleGroup = art->addRobotGroup(singleModelId, m_numSingles, singleBodies.span(), singleColours.span(),
										   singleOrigins.span());
		if (m_numTwins > 0)
		{
			const int twinModelId = art->addRobotModel(makeGearModel(twinMass, twinIx, twinIy, twinIz, 0.02f));
			m_twinGroup =
				art->addRobotGroup(twinModelId, m_numTwins, twinBodies.span(), twinColours.span(), twinOrigins.span());
		}

		if (m_singleGroup >= 0 && !singleInitQ.empty())
		{
			float* dQ = art->getRobotArray(m_singleGroup, b4_GpuArticulationsCUDA::ROBOT_Q);
			cudaMemcpyAsync(dQ, singleInitQ.data(), singleInitQ.size() * sizeof(float), cudaMemcpyHostToDevice, m_stream);
		}
		if (m_twinGroup >= 0 && !twinInitQ.empty())
		{
			float* dQ = art->getRobotArray(m_twinGroup, b4_GpuArticulationsCUDA::ROBOT_Q);
			cudaMemcpyAsync(dQ, twinInitQ.data(), twinInitQ.size() * sizeof(float), cudaMemcpyHostToDevice, m_stream);
		}

		m_np->writeAllBodiesToGpu();
		m_bp->writeAabbsToGpu();
		m_pipeline->writeAllInstancesToGpu();
		m_pipeline->prepareStages();
		ctx.scene->commitTransforms();

		m_pickedGear = -1;
		m_dragAngle = m_dragTargetAngle = 0.f;
		m_dragRadius = 0.5f;
		m_reverseTimer = 0.f;

		// Front-facing framing sized cleanly to the viewport, with a slight front-left angle showing depth layers.
		const float targetY = 2.f + 0.5f * float(kCopyHeight * above);
		const float dist = std::max(0.76f * ext.y, 0.64f * ext.x);
		ctx.scene->setCamera(Vec3(0.f, targetY, -0.10f * float(kCopyDepth * behind)), std::max(4.5f, dist), 164.f, -8.f,
							 1, 0.05f, std::max(400.f, 6.f * (dist + ext.z)));
		ctx.scene->setShadowMapWorldSize(std::max(14.f, 2.2f * std::max(ext.x, ext.y)));
	}

	void step(ExampleContext& ctx, float dt) override
	{
		if (!m_pipeline || m_singleGroup < 0) return;
		const float stepDt = std::min(dt, 1.f / 60.f);
		const int outerSubsteps = 4;
		const float subDt = stepDt / float(outerSubsteps);

		const bool drive = ctx.params->getBool("Motorize Gear 0", true);
		const bool autoRev = ctx.params->getBool("Auto-Reverse Drive", true);
		const float revPeriod = std::max(0.5f, ctx.params->getFloat("Reverse Interval (s)", 3.0f));

		if (ctx.params->consumeButton("Reverse Motor"))
		{
			const float cur = ctx.params->getFloat("Motor Speed (rad/s)", 1.5f);
			ctx.params->setFloat("Motor Speed (rad/s)", (std::fabs(cur) < 0.05f) ? -1.5f : -cur);
			m_reverseTimer = 0.f;
		}
		else if (drive && autoRev)
		{
			m_reverseTimer += stepDt;
			if (m_reverseTimer >= revPeriod)
			{
				m_reverseTimer -= revPeriod;
				const float cur = ctx.params->getFloat("Motor Speed (rad/s)", 1.5f);
				ctx.params->setFloat("Motor Speed (rad/s)", (std::fabs(cur) < 0.05f) ? -1.5f : -cur);
			}
		}
		else
		{
			m_reverseTimer = 0.f;
		}

		// Optional motor on Gear 0 ONLY (all other gears stay 100% passive).
		const float omega = ctx.params->getFloat("Motor Speed (rad/s)", 1.5f);
		auto* art = m_pipeline->getArticulations();
		{
			const float motorKd = drive ? std::max(60.f, 0.12f * float(m_numGears)) : 0.f;
			const float ctrl0[4] = {0.f, 0.f, motorKd, 0.f};
			const float vel0 = drive ? omega : 0.f;
			float* dCtrl = art->getRobotArray(m_singleGroup, b4_GpuArticulationsCUDA::ROBOT_CONTROL);
			float* dTargetVel = art->getRobotArray(m_singleGroup, b4_GpuArticulationsCUDA::ROBOT_TARGET_VELOCITY);
			cudaMemcpyAsync(dCtrl, ctrl0, sizeof(ctrl0), cudaMemcpyHostToDevice, m_stream);
			cudaMemcpyAsync(dTargetVel, &vel0, sizeof(vel0), cudaMemcpyHostToDevice, m_stream);
		}

		const int totalBodies = m_numBoards + m_numGears;
		int contacts = 0;
		for (int s = 0; s < outerSubsteps; ++s)
		{
			advanceGearDrag(subDt);
			b4_Contact4* external = nullptr;
			m_pipeline->computeAabbs();
			if (m_sdf)
				m_sdf->updateAabbs(totalBodies, m_np->getBodiesGpu(), m_pipeline->getWorldSpaceAabbsGpu(), m_stream);
			const int pairs = m_pipeline->computeOverlappingPairs();
			if (m_sdf)
			{
				contacts = m_sdf->compute(pairs, m_pipeline->getOverlappingPairsGpu(), m_np->getBodiesGpu(),
										  m_pipeline->getWorldSpaceAabbsGpu(), m_stream);
				external = static_cast<b4_Contact4*>(m_sdf->contacts());
			}
			else
			{
				contacts = m_pipeline->computeContacts();
			}
			m_pipeline->solveAndIntegrate(contacts, external, subDt);
		}

		if (!ctx.scene->syncBodiesFromGpu(m_np->getBodiesGpu(), totalBodies, m_stream))
		{
			cudaStreamSynchronize(m_stream);
			m_np->readbackAllBodiesToCpu();
			const b4_RigidBodyData* bodies = m_np->getBodiesCpu();
			for (int i = 0; i < m_numGears; ++i)
			{
				const auto& b = bodies[m_numBoards + i];
				ctx.scene->setTransform(m_gearInsts[i], Vec3(b.m_pos.x, b.m_pos.y, b.m_pos.z),
										Quat(b.m_quat.x, b.m_quat.y, b.m_quat.z, b.m_quat.w));
			}
			ctx.scene->commitTransforms();
		}

		if (m_pickedGear >= 0 && ctx.solver->showDebugLines)
		{
			const auto& g = m_gears[m_pickedGear];
			const int grp = (g.groupIdx == 0) ? m_singleGroup : m_twinGroup;
			float qVal = 0.f;
			cudaMemcpyAsync(&qVal, art->getRobotArray(grp, b4_GpuArticulationsCUDA::ROBOT_Q) + g.copyIdx, sizeof(float),
							cudaMemcpyDeviceToHost, m_stream);
			cudaStreamSynchronize(m_stream);
			const Vec3 r = quatRotate(quatFromAxisAngle(Vec3(0.f, 0.f, 1.f), qVal), m_pickLocal);
			ctx.scene->drawLine(Vec3(g.center.x + r.x, g.center.y + r.y, g.center.z + r.z), m_pickTarget,
								Vec3(0.2f, 0.95f, 0.45f), 3.f);
		}

		ctx.bodyCount = totalBodies;
		ctx.contactCount = contacts;
		char buf[180];
		std::snprintf(buf, sizeof(buf), "%d ABA gears (%d/train x %d deep x %d high) | %s | %d tooth contacts",
					  m_numGears, m_count, m_behind + 1, m_above + 1, m_useSdf ? "SDF-DCD" : "Convex (41 hulls)",
					  contacts);
		ctx.statusText = buf;
	}

	void drawGui(ExampleContext& ctx) override
	{
		ImGui::Spacing();
		ImGui::Separator();
		ImGui::TextColored(ImVec4(1.0f, 0.42f, 0.28f, 1.0f), "Motorized Gear 0: red crank on gold mount");
		if (ctx.params->getBool("Motorize Gear 0", true) && ctx.params->getBool("Auto-Reverse Drive", true))
		{
			const float period = std::max(0.5f, ctx.params->getFloat("Reverse Interval (s)", 3.0f));
			ImGui::Text("Next auto-reverse in %.1f s", std::max(0.f, period - m_reverseTimer));
		}
		ImGui::TextDisabled("%d train + %d gold idlers + %d violet Z-compounds", m_numTrainGears,
							m_numSingles - m_numTrainGears, m_numTwins);
		ImGui::TextDisabled("All gears are fixed-root 1-DOF ABA articulations.");
	}

	// Exact sdf_gear_board.py BoardPicker: opaque board occlusion + gear plane ray intersection + tooth outline test!
	bool onPick(ExampleContext&, Vec3 ro, Vec3 rd, float& hitDist) override
	{
		if (!m_pipeline || m_singleGroup < 0 || std::fabs(rd.z) < 1e-8f) return false;
		m_pipeline->getArticulations()->clearRobotPick();
		m_pickedGear = -1;

		// Nearest opaque board hit along ray.
		float blocked = 1e30f;
		for (const auto& bc : m_boards)
		{
			const float p[3] = {bc.x - ro.x, bc.y - ro.y, bc.z - ro.z};
			const float h[3] = {m_boardHalf.x, m_boardHalf.y, m_boardHalf.z};
			const float d[3] = {rd.x, rd.y, rd.z};
			float enter = 0.f, leave = blocked;
			for (int a = 0; a < 3 && enter <= leave; ++a)
			{
				if (std::fabs(d[a]) < 1e-8f)
				{
					if (std::fabs(p[a]) > h[a]) leave = -1.f;
					continue;
				}
				const float t0 = (p[a] - h[a]) / d[a], t1 = (p[a] + h[a]) / d[a];
				enter = std::max(enter, std::min(t0, t1));
				leave = std::min(leave, std::max(t0, t1));
			}
			if (enter <= leave) blocked = enter;
		}

		// Read back single gear angles once on click so tooth outline hit-test matches exact rotated teeth.
		auto* art = m_pipeline->getArticulations();
		std::vector<float> singleQ(size_t(m_numSingles), 0.f);
		cudaMemcpyAsync(singleQ.data(), art->getRobotArray(m_singleGroup, b4_GpuArticulationsCUDA::ROBOT_Q),
						singleQ.size() * sizeof(float), cudaMemcpyDeviceToHost, m_stream);
		cudaStreamSynchronize(m_stream);

		int best = -1;
		float bestT = blocked;
		float bestAngle = 0.f, bestRad = 0.5f;
		for (int i = 0; i < m_numSingles; ++i)
		{
			const auto& g = m_gears[i];
			const float t = (g.center.z - ro.z) / rd.z;
			if (t <= 0.f || t >= bestT) continue;
			const float hx = ro.x + rd.x * t - g.center.x;
			const float hy = ro.y + rd.y * t - g.center.y;
			const float rad = std::hypot(hx, hy);
			if (rad < 0.10f || rad > kGearRadius) continue;
			const float c = std::cos(-singleQ[i]), s = std::sin(-singleQ[i]);
			const float lx = c * hx - s * hy, ly = s * hx + c * hy;
			if (m_asset.contains(lx, ly))
			{
				bestT = t;
				best = i;
				bestAngle = std::atan2(hy, hx);
				bestRad = rad;
			}
		}
		if (best < 0) return false;

		const auto& g = m_gears[best];
		m_pickedGear = best;
		m_dragRadius = std::clamp(bestRad, 0.35f * kGearRadius, 0.90f * kGearRadius);
		m_dragAngle = m_dragTargetAngle = bestAngle;
		const Vec3 rel(m_dragRadius * std::cos(bestAngle), m_dragRadius * std::sin(bestAngle), 0.f);
		m_pickLocal = quatRotate(quatFromAxisAngle(Vec3(0.f, 0.f, 1.f), -singleQ[best]), rel);
		m_pickTarget = Vec3(g.center.x + rel.x, g.center.y + rel.y, g.center.z);
		const float loc[3] = {m_pickLocal.x, m_pickLocal.y, m_pickLocal.z};
		const float tgt[3] = {m_pickTarget.x, m_pickTarget.y, m_pickTarget.z};
		art->setRobotPick(m_singleGroup, g.copyIdx, 0, loc, tgt, std::max(120.f, 0.35f * float(m_numGears)), 24.f, 1.f);
		hitDist = bestT;
		return true;
	}

	void onDrag(ExampleContext&, Vec3 ro, Vec3 rd, float) override
	{
		if (m_pickedGear < 0 || std::fabs(rd.z) < 1e-8f) return;
		const auto& g = m_gears[m_pickedGear];
		const float t = (g.center.z - ro.z) / rd.z;
		if (t <= 0.f) return;
		const float dx = ro.x + rd.x * t - g.center.x;
		const float dy = ro.y + rd.y * t - g.center.y;
		if (std::hypot(dx, dy) > 0.1f) m_dragTargetAngle = std::atan2(dy, dx);
	}

	void onRelease(ExampleContext&) override
	{
		if (m_pipeline) m_pipeline->getArticulations()->clearRobotPick();
		m_pickedGear = -1;
	}

	void teardown(ExampleContext&) override { cleanup(); }

	const char* helpText() const override
	{
		return "Right-drag any gear face to turn the train (or enable Motorize Gear 0 to watch the red crank drive every board, gold idler, and violet Z-shaft).";
	}

private:
	enum class Kind
	{
		Train,
		Idler,
		Compound
	};
	struct GearSpec
	{
		Vec3 center;
		int parity;
		Kind kind;
		int trainSlot;
		int groupIdx;  // 0 = single, 1 = compound
		int copyIdx;
	};

	// Exact sdf_gear_board.py GearDrag speed-limited circular handle around the axle (prevents tooth skipping).
	void advanceGearDrag(float dt)
	{
		if (!m_pipeline || m_pickedGear < 0) return;
		const float delta = std::atan2(std::sin(m_dragTargetAngle - m_dragAngle),
									   std::cos(m_dragTargetAngle - m_dragAngle));
		m_dragAngle += std::clamp(delta, -1.25f * dt, 1.25f * dt);
		const auto& g = m_gears[m_pickedGear];
		m_pickTarget = Vec3(g.center.x + m_dragRadius * std::cos(m_dragAngle),
							g.center.y + m_dragRadius * std::sin(m_dragAngle), g.center.z);
		const float loc[3] = {m_pickLocal.x, m_pickLocal.y, m_pickLocal.z};
		const float tgt[3] = {m_pickTarget.x, m_pickTarget.y, m_pickTarget.z};
		m_pipeline->getArticulations()->setRobotPick(m_singleGroup, g.copyIdx, 0, loc, tgt,
													 std::max(120.f, 0.35f * float(m_numGears)), 24.f, 1.f);
	}

	void cleanup()
	{
		m_gearInsts.clear();
		m_gears.clear();
		m_boards.clear();
		m_sdf.reset();
		delete m_pipeline;
		delete m_np;
		delete m_bp;
		if (m_stream) cudaStreamDestroy(m_stream);
		m_pipeline = nullptr;
		m_np = nullptr;
		m_bp = nullptr;
		m_stream = nullptr;
		m_singleGroup = -1;
		m_twinGroup = -1;
		m_pickedGear = -1;
	}

	GearAsset m_asset;
	bool m_assetLoaded = false;
	bool m_useSdf = true;
	cudaStream_t m_stream = nullptr;
	b4_GpuBroadphaseInterfaceCUDA* m_bp = nullptr;
	b4_GpuNarrowPhaseCUDA* m_np = nullptr;
	b4_GpuRigidBodyPipelineCUDA* m_pipeline = nullptr;
	std::unique_ptr<b4_SdfCollisionCUDA> m_sdf;
	std::vector<Vec3> m_boards;
	Vec3 m_boardHalf;
	std::vector<GearSpec> m_gears;
	std::vector<int> m_gearInsts;
	int m_count = 20, m_behind = 4, m_above = 4;
	int m_numBoards = 0, m_numGears = 0, m_numTrainGears = 0, m_numSingles = 0, m_numTwins = 0;
	int m_singleGroup = -1, m_twinGroup = -1;
	int m_pickedGear = -1;
	Vec3 m_pickLocal, m_pickTarget;
	float m_dragAngle = 0.f, m_dragTargetAngle = 0.f, m_dragRadius = 0.5f;
	float m_reverseTimer = 0.f;
};

}  // namespace

void registerSdfGearsSample()
{
	ExampleRegistry::global().add(
		"Complex Shapes & Precision", "SDF-DCD Connected Gears",
		"Port of sdf_gear_board.py with fixed-root 1-DOF ABA gears, gold idlers, violet Z-compounds, SDF-DCD & 41-hull convex collision",
		[]() -> std::unique_ptr<Example> { return std::make_unique<SdfGearsSample>(); });
}

}  // namespace b4
