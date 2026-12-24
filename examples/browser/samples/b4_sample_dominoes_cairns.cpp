// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// b4_sample_dominoes_cairns.cpp: Massive Scale Benchmarks (zero trivial 50-box demos!).
//   1. PEEL Dominoes Ring Grid (3.2k -> 200k -> 512k -> 2.0M+ dominoes in X/Z tiled concentric rings)
//   2. Convex Stone Cairns (45 distinct lumpy convex stones/cairn -> 720 -> 11,520+ stones, 0 KB assets)
//   3. Stress Stack (scalable X x Y x Z staggered render_boxes benchmark up to 64,000+ bodies)
#include "b4_sample_common.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <random>
#include <vector>

namespace b4
{
namespace
{
// ====================================================================================================================
// 1. Massive Scale / PEEL Dominoes Ring Grid (concentric PEEL spirals tiled M x N in X/Z plane)
// ====================================================================================================================
class PeelDominoesRingGridSample final : public RigidBodySample
{
public:
	void defineParams(ParamList& p) override
	{
#if defined(__EMSCRIPTEN__)
		p.addCombo("Grid Preset", {"1x1 Spiral (800)", "1x1 PEEL Default (3,200)", "2x2 Rings (12,800)"}, 0, true,
				   "Number of concentric domino spirals tiled in the X/Z plane");
#elif defined(B4_CPU)
		p.addCombo("Grid Preset", {"1x1 PEEL Default (3,200)", "2x2 Rings (12,800)", "3x3 Rings (28,800)"}, 0, true,
				   "Number of concentric domino spirals tiled in the X/Z plane");
#else
		p.addCombo("Grid Preset",
				   {"1x1 PEEL Default (3,200)", "4x4 Rings (51,200)", "8x8 Rings (204,800)",
					"10x10 Rings (512,000)", "20x20 Rings (1,280,000+)"},
				   0, true, "Scalable PEEL domino rings in X/Z (uses LBVH/DBVH broadphase)");
#endif
		p.addFloat("Friction", 0.25f, 0.05f, 1.0f, true, "Domino friction (controls chain-reaction propagation speed)");
		p.addBool("Push Every Round", true, true, "Tip the first domino of every concentric round simultaneously");
	}

	void setup(ExampleContext& ctx) override
	{
		const int preset = ctx.params->getInt("Grid Preset", 0);
		int tilesX = 1, tilesZ = 1, rounds = 16, perCircle = 200;
		float radius = 38.f;
#if defined(__EMSCRIPTEN__)
		if (preset == 0) { rounds = 8; perCircle = 100; radius = 20.f; }
		else if (preset == 2) { tilesX = 2; tilesZ = 2; }
#elif defined(B4_CPU)
		if (preset == 1) { tilesX = 2; tilesZ = 2; }
		else if (preset == 2) { tilesX = 3; tilesZ = 3; }
#else
		if (preset == 1) { tilesX = 4; tilesZ = 4; }
		else if (preset == 2) { tilesX = 8; tilesZ = 8; }
		else if (preset == 3) { tilesX = 10; tilesZ = 10; rounds = 16; perCircle = 320; radius = 58.f; }
		else if (preset == 4) { tilesX = 20; tilesZ = 20; rounds = 16; perCircle = 200; radius = 38.f; }
#endif
		const float friction = std::sqrt(std::max(0.01f, ctx.params->getFloat("Friction", 0.25f)));
		const bool pushLine = ctx.params->getBool("Push Every Round", true);

		const int dominoesPerTile = rounds * perCircle;
		const int totalDominoes = tilesX * tilesZ * dominoesPerTile;
		const int totalBodies = totalDominoes + 2;
		ctx.scene->reserveInstances(totalBodies + 16);

		// Auto-select scalable broadphase when launching large multi-ring grids.
		SolverSettings eff = *ctx.solver;
		if (totalDominoes >= 30000)
		{
#ifdef B4_CPU
			eff.broadphase = 2;
#else
			eff.broadphase = 1;
#endif
		}
		createWorld(eff, totalBodies, std::max(1 << 17, totalDominoes * 4), 1, 16, 64, 1024, 16);
		m_pipeline->setBatchCellSize(3.0f);
		m_pipeline->setSolverGridDimensions(64, 4, 64);

		const float tileSpacing = 2.08f * radius;
		const float worldHalf = std::max(60.f, 0.55f * float(std::max(tilesX, tilesZ)) * tileSpacing + 20.f);
		addGround(*ctx.scene, worldHalf, 2.f);

		const float hx = 0.10f, hy = 1.0f, hz = 0.50f;
		int domVis = -1;
		const int domCol = addBoxShape(*ctx.scene, hx, hy, hz, domVis);

		// Precompute unit circle points for one spiral.
		std::vector<Vec3> pts(static_cast<size_t>(perCircle));
		for (int i = 0; i < perCircle; ++i)
		{
			const float a = 2.f * kPi * float(i) / float(perCircle);
			pts[i] = Vec3(radius * std::cos(a), 0.f, radius * std::sin(a));
		}
		const float shrinkFactor = 0.05f;
		auto& cpuBodies = *m_np->getInternalData()->m_bodyBufferCPU;

		for (int tx = 0; tx < tilesX; ++tx)
		{
			for (int tz = 0; tz < tilesZ; ++tz)
			{
				const float ox = (float(tx) - 0.5f * float(tilesX - 1)) * tileSpacing;
				const float oz = (float(tz) - 0.5f * float(tilesZ - 1)) * tileSpacing;
				float sc = 1.0f;
				for (int j = 0; j < rounds; ++j)
				{
					const Vec3 col = paletteColor(j + tx + tz);
					for (int i = 0; i < perCircle; ++i)
					{
						const Vec3 p0 = pts[size_t(i)];
						const Vec3 p1 = pts[size_t((i + 1) % perCircle)];
						const float dx = p1.x - p0.x, dz = p1.z - p0.z;
						const float yaw = std::atan2(-dz, dx);
						const Quat q = quatFromAxisAngle(Vec3(0.f, 1.f, 0.f), yaw);
						const Vec3 pos(ox + p0.x * sc, hy, oz + p0.z * sc);
						sc -= shrinkFactor / float(perCircle);

						const int b = addBody(*ctx.scene, 1.f, pos, q, domCol, domVis, col, 0.8f, friction, 0.02f);
						if (i == 0 && (pushLine || j == 0))
						{
							const Vec3 dir = quatRotate(q, Vec3(1.f, 0.f, 0.f));
							cpuBodies[b].m_linVel = b4_MakeFloat4(dir.x * 4.5f, 0.f, dir.z * 4.5f, 0.f);
						}
					}
				}
			}
		}

		uploadWorld(*ctx.scene);
		const float span = float(std::max(tilesX, tilesZ)) * tileSpacing;
		ctx.scene->setCamera(Vec3(0.f, 2.f, 0.f), std::max(45.f, 0.85f * span), 38.f, -34.f, 1, 0.2f,
							 std::max(800.f, 6.f * span));
		ctx.scene->setShadowMapWorldSize(std::max(90.f, 1.1f * span));
		m_totalDominoes = totalDominoes;
	}

	void step(ExampleContext& ctx, float dt) override
	{
		stepAndSync(ctx, dt);
		char buf[128];
		std::snprintf(buf, sizeof(buf), "%d PEEL dominoes (%s broadphase)", m_totalDominoes,
					  ctx.solver->broadphase == 1 ? "LBVH" : (ctx.solver->broadphase == 2 ? "DBVH" : "SAP"));
		ctx.statusText = buf;
	}

private:
	int m_totalDominoes = 0;
};

// ====================================================================================================================
// 2. Massive Scale / Convex Stone Cairns (45 distinct lumpy convex stones per cairn, 0 KB assets)
// ====================================================================================================================
class ConvexStoneCairnsSample final : public RigidBodySample
{
public:
	void defineParams(ParamList& p) override
	{
#if defined(__EMSCRIPTEN__)
		p.addCombo("Cairn Grid", {"1x1 Cairn (45 stones)", "2x2 Cairns (180 stones)", "4x4 Cairns (720 stones)"}, 0, true,
				   "Grid of 9-course tapering lumpy convex-hull stone cairns");
#elif defined(B4_CPU)
		p.addCombo("Cairn Grid", {"1x1 Cairn (45 stones)", "2x2 Cairns (180 stones)", "4x4 Cairns (720 stones)"}, 1, true,
				   "Grid of 9-course tapering lumpy convex-hull stone cairns");
#else
		p.addCombo("Cairn Grid",
				   {"1x1 Cairn (45 stones)", "4x4 Cairns (720 stones)", "8x8 Cairns (2,880 stones)",
					"16x16 Cairns (11,520 stones)"},
				   1, true, "Grid of 9-course tapering lumpy convex-hull stone cairns");
#endif
		p.addFloat("Stone Friction", 0.72f, 0.2f, 1.2f, true, "Friction coefficient between convex stones");
	}

	void setup(ExampleContext& ctx) override
	{
		const int preset = ctx.params->getInt("Cairn Grid", 1);
		int gridN = 1;
#if defined(__EMSCRIPTEN__) || defined(B4_CPU)
		if (preset == 1) gridN = 2;
		else if (preset == 2) gridN = 4;
#else
		if (preset == 1) gridN = 4;
		else if (preset == 2) gridN = 8;
		else if (preset == 3) gridN = 16;
#endif
		constexpr int kCourses = 9;
		constexpr int kStonesPerCourse = 5;
		constexpr int kStonesPerCairn = kCourses * kStonesPerCourse;  // 45 distinct convex stones!
		const int numCairns = gridN * gridN;
		const int totalStones = numCairns * kStonesPerCairn;

		ctx.scene->reserveInstances(totalStones + 16);
		createWorld(*ctx.solver, totalStones + 4, std::max(1 << 16, totalStones * 12), 1, kStonesPerCairn + 8, 64,
					1 << 14, 48);
		m_pipeline->setBatchCellSize(0.45f);
		m_pipeline->setSolverGridDimensions(32, 8, 32);
		{
			auto o = m_pipeline->getPgsContactSolver()->getOptions();
			o.linearSlop = 0.0005f;
			o.contactSpeed = 0.5f;
			m_pipeline->getPgsContactSolver()->setOptions(o);
		}

		const float spacing = 1.85f;
		const float halfFloor = std::max(8.f, 0.6f * float(gridN) * spacing + 4.f);
		addGround(*ctx.scene, halfFloor, 0.5f);

		// Procedurally generate 45 distinct flat-bottomed lumpy convex stones (14 vertices each -> crisp convex hulls).
		struct StoneProto
		{
			int colShape = -1, visShape = -1;
			Vec3 localPos;
			Quat localOrn;
			float mass = 1.f;
			int course = 0;
		};
		std::vector<StoneProto> protos;
		protos.reserve(kStonesPerCairn);

		std::mt19937 rng(2026u);
		std::uniform_real_distribution<float> jitter(-0.14f, 0.14f);
		const float unit[4] = {1, 1, 1, 1};

		float courseY = 0.f;
		for (int c = 0; c < kCourses; ++c)
		{
			const float frac = float(c) / float(kCourses - 1);
			const float ringR = 0.44f * (1.0f - 0.68f * frac);
			const float stoneH = 0.105f * (1.0f - 0.35f * frac);
			const float stoneRx = 0.19f * (1.0f - 0.42f * frac);
			const float stoneRz = 0.15f * (1.0f - 0.42f * frac);
			const float yawOff = (c & 1) ? (kPi / float(kStonesPerCourse)) : 0.f;

			for (int s = 0; s < kStonesPerCourse; ++s)
			{
				const float ang = yawOff + 2.f * kPi * float(s) / float(kStonesPerCourse);
				// Build a 12-vertex flat-topped / flat-bottomed hexagonal rock prism with organic radial wobble.
				std::vector<float> verts4;
				std::vector<float> vis9;
				std::vector<int> visIdx;
				Vec3 bot[6], top[6];
				for (int k = 0; k < 6; ++k)
				{
					const float a = 2.f * kPi * float(k) / 6.f;
					const float wb = 1.0f + jitter(rng);
					const float wt = 0.88f + jitter(rng);
					bot[k] = Vec3(stoneRx * wb * std::cos(a), -0.5f * stoneH, stoneRz * wb * std::sin(a));
					top[k] = Vec3(stoneRx * wt * std::cos(a), 0.5f * stoneH, stoneRz * wt * std::sin(a));
					verts4.insert(verts4.end(), {bot[k].x, bot[k].y, bot[k].z, 0.f});
					verts4.insert(verts4.end(), {top[k].x, top[k].y, top[k].z, 0.f});
				}
				auto addTri = [&](Vec3 a, Vec3 b, Vec3 d) {
					const Vec3 ab(b.x - a.x, b.y - a.y, b.z - a.z);
					const Vec3 ad(d.x - a.x, d.y - a.y, d.z - a.z);
					Vec3 n(ab.y * ad.z - ab.z * ad.y, ab.z * ad.x - ab.x * ad.z, ab.x * ad.y - ab.y * ad.x);
					const float l = std::sqrt(n.x * n.x + n.y * n.y + n.z * n.z);
					if (l > 1e-8f) n = Vec3(n.x / l, n.y / l, n.z / l);
					const int i0 = int(vis9.size() / 9);
					for (const Vec3& q : {a, b, d})
						vis9.insert(vis9.end(), {q.x, q.y, q.z, 1.f, n.x, n.y, n.z, 0.f, 0.f});
					visIdx.insert(visIdx.end(), {i0, i0 + 1, i0 + 2});
				};
				for (int k = 0; k < 6; ++k)
				{
					const int k1 = (k + 1) % 6;
					addTri(Vec3(0, 0.5f * stoneH, 0), top[k1], top[k]);
					addTri(Vec3(0, -0.5f * stoneH, 0), bot[k], bot[k1]);
					addTri(bot[k], top[k], top[k1]);
					addTri(bot[k], top[k1], bot[k1]);
				}

				StoneProto sp;
				sp.colShape = m_np->registerConvexHullShape(verts4.data(), 4 * sizeof(float), 12, unit);
				sp.visShape = ctx.scene->registerMesh(vis9.data(), int(vis9.size() / 9), visIdx.data(), int(visIdx.size()));
				ctx.scene->setShapeMaterial(sp.visShape, MaterialType::Lambertian, 0.65f);
				sp.localPos = Vec3(ringR * std::cos(ang), courseY + 0.5f * stoneH + 0.001f, ringR * std::sin(ang));
				sp.localOrn = quatFromAxisAngle(Vec3(0.f, 1.f, 0.f), -ang);
				sp.mass = std::max(0.15f, 8.0f * stoneRx * stoneRz * stoneH * 2400.f / 1000.f);
				sp.course = c;
				protos.push_back(sp);
			}
			courseY += stoneH;
		}

		// Natural warm sandstone/slate course palette.
		static const Vec3 kCourseCols[9] = {
			{0.85f, 0.45f, 0.25f}, {0.80f, 0.55f, 0.30f}, {0.75f, 0.65f, 0.35f},
			{0.55f, 0.70f, 0.40f}, {0.40f, 0.70f, 0.50f}, {0.35f, 0.65f, 0.70f},
			{0.40f, 0.55f, 0.85f}, {0.55f, 0.50f, 0.85f}, {0.75f, 0.50f, 0.80f},
		};
		const float fr = std::sqrt(std::max(0.05f, ctx.params->getFloat("Stone Friction", 0.72f)));

		for (const auto& sp : protos)
		{
			for (int gx = 0; gx < gridN; ++gx)
			{
				for (int gz = 0; gz < gridN; ++gz)
				{
					const float ox = (float(gx) - 0.5f * float(gridN - 1)) * spacing;
					const float oz = (float(gz) - 0.5f * float(gridN - 1)) * spacing;
					addBody(*ctx.scene, sp.mass, Vec3(ox + sp.localPos.x, sp.localPos.y, oz + sp.localPos.z),
							sp.localOrn, sp.colShape, sp.visShape, kCourseCols[sp.course % 9], 0.2f, fr, 0.02f);
				}
			}
		}

		uploadWorld(*ctx.scene);
		const float span = float(gridN) * spacing;
		ctx.scene->setCamera(Vec3(0.f, 0.45f, 0.f), std::max(2.6f, 1.25f * span), 36.f, -24.f, 1, 0.05f,
							 std::max(120.f, 8.f * span));
		ctx.scene->setShadowMapWorldSize(std::max(6.f, 1.8f * span));
		m_totalStones = totalStones;
	}

	void step(ExampleContext& ctx, float dt) override
	{
		stepAndSync(ctx, dt);
		char buf[128];
		std::snprintf(buf, sizeof(buf), "%d lumpy convex stones (45 unique hulls)", m_totalStones);
		ctx.statusText = buf;
	}

	const char* helpText() const override
	{
		return "Right-drag any bottom stone out of a cairn to trigger a convex-hull collapse!";
	}

private:
	int m_totalStones = 0;
};

// ====================================================================================================================
// 3. Massive Scale / Stress Stack (staggered X x Y x Z benchmark up to 64,000+ boxes)
// ====================================================================================================================
class StressStackSample final : public RigidBodySample
{
public:
	void defineParams(ParamList& p) override
	{
#ifdef __EMSCRIPTEN__
		p.addInt("Grid X", 8, 1, 16, true, "Boxes along X");
		p.addInt("Grid Y", 8, 1, 20, true, "Boxes along Y (height)");
		p.addInt("Grid Z", 8, 1, 16, true, "Boxes along Z");
#elif defined(B4_CPU)
		p.addInt("Grid X", 10, 1, 30, true, "Boxes along X");
		p.addInt("Grid Y", 10, 1, 30, true, "Boxes along Y (height)");
		p.addInt("Grid Z", 10, 1, 30, true, "Boxes along Z");
#else
		p.addInt("Grid X", 40, 1, 50, true, "Boxes along X (default 40x40x40 = 64,000 + floor)");
		p.addInt("Grid Y", 40, 1, 50, true, "Boxes along Y (height)");
		p.addInt("Grid Z", 40, 1, 50, true, "Boxes along Z");
#endif
		p.addFloat("Box scale", 1.0f, 0.2f, 2.0f, true);
	}

	void setup(ExampleContext& ctx) override
	{
		const int nx = ctx.params->getInt("Grid X", 40);
		const int ny = ctx.params->getInt("Grid Y", 40);
		const int nz = ctx.params->getInt("Grid Z", 40);
		const float sc = ctx.params->getFloat("Box scale", 1.0f);
		const int total = nx * ny * nz + 11;
		ctx.scene->reserveInstances(total + 16);
		createWorld(*ctx.solver, total, std::max(1 << 17, total * 16));
		m_pipeline->setBodyRegistrationMargin(0.01f * sc);
		m_pipeline->setBatchCellSize(6.f * sc);
		{
			auto o = m_pipeline->getPgsContactSolver()->getOptions();
			o.linearSlop = 0.005f * sc;
			o.warmStartTolerance = 0.05f * sc;
			m_pipeline->getPgsContactSolver()->setOptions(o);
		}
		const float span = float(std::max(nx, nz)) * 2.2f;
		const float groundHalf = std::max(400.f, 5.f * span) * sc;
		addGround(*ctx.scene, groundHalf, groundHalf);

		int boxVis = -1;
		const int boxCol = addBoxShape(*ctx.scene, sc, sc, sc, boxVis);
		const float spacingXZ = 2.2f * sc;
		const float ox = -0.5f * float(nx - 1) * spacingXZ - 0.5f * sc;
		const float oz = -0.5f * float(nz - 1) * spacingXZ - 0.5f * sc;
		const float fr = std::sqrt(0.7f);
		for (int j = 0; j < ny; ++j)
		{
			const float off = float((j + 1) & 1) * sc;
			const float y = (1.f + float(j) * 2.0f) * sc;
			for (int i = 0; i < nx; ++i)
				for (int k = 0; k < nz; ++k)
					addBody(*ctx.scene, 1.f, Vec3(ox + off + float(i) * spacingXZ, y, oz + off + float(k) * spacingXZ),
							Quat(), boxCol, boxVis, paletteColor(j), sc * 1.4f, fr, 0.f);
		}
		uploadWorld(*ctx.scene);
		const float wx = float(nx - 1) * 2.2f + 3.f, wz = float(nz - 1) * 2.2f + 3.f, h = float(ny) * 2.f;
		const float radius = 0.5f * std::sqrt(wx * wx + wz * wz + h * h) * sc;
		ctx.scene->setCamera(Vec3(0.f, 0.5f * h * sc, 0.f), std::max(10.f, 2.1f * radius), 40.f, -24.f, 1, 0.1f,
							 std::max(2000.f, 10.f * radius));
		ctx.scene->setShadowMapWorldSize(std::max(40.f, 2.2f * radius));
	}

	void step(ExampleContext& ctx, float dt) override { stepAndSync(ctx, dt); }
};

}  // namespace

void registerDominoesAndCairnsSamples()
{
	ExampleRegistry::global().add(
		"Massive Scale", "PEEL Dominoes Ring Grid",
		"Scalable concentric PEEL domino spirals tiled in X/Z (3.2k -> 200k -> 512k -> 1.28M+ bodies on LBVH/DBVH)",
		[]() -> std::unique_ptr<Example> { return std::make_unique<PeelDominoesRingGridSample>(); });
	ExampleRegistry::global().add(
		"Massive Scale", "Convex Stone Cairns",
		"45 distinct lumpy convex stones per tapering 9-course cairn, tiled up to 11,520 convex hulls",
		[]() -> std::unique_ptr<Example> { return std::make_unique<ConvexStoneCairnsSample>(); });
	ExampleRegistry::global().add(
		"Massive Scale", "Stress Stack",
		"Scalable X x Y x Z staggered render_boxes stack benchmark (64,000+ bodies on CUDA)",
		[]() -> std::unique_ptr<Example> { return std::make_unique<StressStackSample>(); });
}

}  // namespace b4
