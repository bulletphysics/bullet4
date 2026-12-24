// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// b4_sample_thin_plates.cpp: Thin Plates Stack & Multi-Table Grid (DAT + Speculative Contacts + Multi-Hull Compounds).
// Showcases Bullet 4's native b4_DatCUDA (Planar Divide and Truncate, Chen et al. SIGGRAPH 2026) with per-body auto
// speculative reach, kept compound child pairs, rest offset (1 mm), and cube-map manifold reduction (8 cells from
// ~1,000 raw nested-plate manifolds) on 33-hull or 193-hull thin concave dinner plates — both CUDA and CPU!
#include "b4_sample_common.h"

#include "imgui.h"

#include "bullet4/rigidbody/dat_cuda.h"
#include "bullet4/rigidbody/gpu_articulations_cuda.h"
#include "bullet4/shared/collidable.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <vector>

namespace b4
{
namespace
{
// Build a parametric thin concave dinner plate decomposed into convex hull wedges (zero external assets):
//   - 1 flat central circular well (thick = 4 mm, radius r0 = 0.085 m)
//   - N_rings concentric flared rim rings x N_seg angular trapezoidal wedge hulls (total = 1 + N_rings * N_seg hulls:
//     e.g., 1 + 1*32 = 33 hulls, or 1 + 3*64 = 193 hulls!).
struct PlateGeometry
{
	struct Hull
	{
		std::vector<float> verts4;  // xyzw
	};
	std::vector<Hull> hulls;
	std::vector<float> visVerts9;
	std::vector<int> visIndices;

	void build(int numRings, int numSegs)
	{
		hulls.clear();
		visVerts9.clear();
		visIndices.clear();

		const float r0 = 0.082f;   // inner flat well radius
		const float r1 = 0.145f;   // outer plate rim radius
		const float rimH = 0.022f; // total upward rim rise (22 mm)
		const float th = 0.0045f;  // plate thickness (4.5 mm thin!)

		auto addTri = [&](Vec3 a, Vec3 b, Vec3 c) {
			const Vec3 ab(b.x - a.x, b.y - a.y, b.z - a.z);
			const Vec3 ac(c.x - a.x, c.y - a.y, c.z - a.z);
			Vec3 n(ab.y * ac.z - ab.z * ac.y, ab.z * ac.x - ab.x * ac.z, ab.x * ac.y - ab.y * ac.x);
			const float l = std::sqrt(n.x * n.x + n.y * n.y + n.z * n.z);
			if (l > 1e-8f) n = Vec3(n.x / l, n.y / l, n.z / l);
			const int base = int(visVerts9.size() / 9);
			const Vec3 pts[3] = {a, b, c};
			for (const Vec3& p : pts)
				visVerts9.insert(visVerts9.end(), {p.x, p.y, p.z, 1.f, n.x, n.y, n.z, 0.f, 0.f});
			visIndices.insert(visIndices.end(), {base, base + 1, base + 2});
		};
		auto addQuad = [&](Vec3 a, Vec3 b, Vec3 c, Vec3 d) {
			addTri(a, b, c);
			addTri(a, c, d);
		};

		// 1. Center well decomposed into small hub + radial wedges (avoids a single 164 mm wide disk whose stale
		//    start-of-step normal creates phantom projection overlap whenever a stack tilts slightly together!).
		{
			const float rHub = 0.028f;
			const int hubSegs = 12;
			Hull hub;
			hub.verts4.reserve(size_t(hubSegs * 2) * 4);
			for (int i = 0; i < hubSegs; ++i)
			{
				const float a = 2.f * kPi * float(i) / float(hubSegs);
				const float ca = std::cos(a), sa = std::sin(a);
				hub.verts4.insert(hub.verts4.end(), {rHub * ca, -0.5f * th, rHub * sa, 0.f});
				hub.verts4.insert(hub.verts4.end(), {rHub * ca, 0.5f * th, rHub * sa, 0.f});
			}
			hulls.push_back(std::move(hub));

			// Annular flat well wedges from rHub to r0 (max chord ~54 mm instead of 164 mm -> 3x higher tilt headroom!).
			const int wellSegs = (numSegs >= 48) ? 16 : 12;
			for (int s = 0; s < wellSegs; ++s)
			{
				const float a0 = 2.f * kPi * float(s) / float(wellSegs);
				const float a1 = 2.f * kPi * float(s + 1) / float(wellSegs);
				const float c0 = std::cos(a0), s0 = std::sin(a0);
				const float c1 = std::cos(a1), s1 = std::sin(a1);
				Hull w;
				w.verts4 = {
					rHub * c0, -0.5f * th, rHub * s0, 0.f, r0 * c0, -0.5f * th, r0 * s0, 0.f,
					r0 * c1,   -0.5f * th, r0 * s1,   0.f, rHub * c1, -0.5f * th, rHub * s1, 0.f,
					rHub * c0,  0.5f * th, rHub * s0, 0.f, r0 * c0,  0.5f * th, r0 * s0, 0.f,
					r0 * c1,    0.5f * th, r0 * s1,   0.f, rHub * c1,  0.5f * th, rHub * s1, 0.f,
				};
				hulls.push_back(std::move(w));
			}

			// Visual center well disk (smooth 32-seg top & bottom caps).
			const int diskSegs = 32;
			for (int i = 0; i < diskSegs; ++i)
			{
				const float a0 = 2.f * kPi * float(i) / float(diskSegs);
				const float a1 = 2.f * kPi * float(i + 1) / float(diskSegs);
				const Vec3 t0(0.f, 0.5f * th, 0.f), b0(0.f, -0.5f * th, 0.f);
				const Vec3 p0t(r0 * std::cos(a0), 0.5f * th, r0 * std::sin(a0));
				const Vec3 p1t(r0 * std::cos(a1), 0.5f * th, r0 * std::sin(a1));
				const Vec3 p0b(r0 * std::cos(a0), -0.5f * th, r0 * std::sin(a0));
				const Vec3 p1b(r0 * std::cos(a1), -0.5f * th, r0 * std::sin(a1));
				addTri(t0, p1t, p0t);
				addTri(b0, p0b, p1b);
			}
		}

		// 2. Concentric rim wedge hulls (concave profile: smooth curve from well to flared lip).
		auto rimY = [&](float u) { return rimH * (0.35f * u + 0.65f * u * u); };
		for (int r = 0; r < numRings; ++r)
		{
			const float u0 = float(r) / float(numRings);
			const float u1 = float(r + 1) / float(numRings);
			const float rad0 = r0 + (r1 - r0) * u0;
			const float rad1 = r0 + (r1 - r0) * u1;
			const float y0 = rimY(u0), y1 = rimY(u1);
			for (int s = 0; s < numSegs; ++s)
			{
				const float a0 = 2.f * kPi * float(s) / float(numSegs);
				const float a1 = 2.f * kPi * float(s + 1) / float(numSegs);
				const float c0 = std::cos(a0), s0 = std::sin(a0);
				const float c1 = std::cos(a1), s1 = std::sin(a1);

				const Vec3 v00b(rad0 * c0, y0 - 0.5f * th, rad0 * s0);
				const Vec3 v10b(rad1 * c0, y1 - 0.5f * th, rad1 * s0);
				const Vec3 v11b(rad1 * c1, y1 - 0.5f * th, rad1 * s1);
				const Vec3 v01b(rad0 * c1, y0 - 0.5f * th, rad0 * s1);

				const Vec3 v00t(rad0 * c0, y0 + 0.5f * th, rad0 * s0);
				const Vec3 v10t(rad1 * c0, y1 + 0.5f * th, rad1 * s0);
				const Vec3 v11t(rad1 * c1, y1 + 0.5f * th, rad1 * s1);
				const Vec3 v01t(rad0 * c1, y0 + 0.5f * th, rad0 * s1);

				Hull h;
				h.verts4 = {
					v00b.x, v00b.y, v00b.z, 0.f, v10b.x, v10b.y, v10b.z, 0.f,
					v11b.x, v11b.y, v11b.z, 0.f, v01b.x, v01b.y, v01b.z, 0.f,
					v00t.x, v00t.y, v00t.z, 0.f, v10t.x, v10t.y, v10t.z, 0.f,
					v11t.x, v11t.y, v11t.z, 0.f, v01t.x, v01t.y, v01t.z, 0.f,
				};
				hulls.push_back(std::move(h));

				// Top surface, bottom surface, and outer rim lip.
				addQuad(v00t, v01t, v11t, v10t);
				addQuad(v00b, v10b, v11b, v01b);
				if (r == numRings - 1) addQuad(v10b, v10t, v11t, v11b);
			}
		}
	}
};

class ThinPlatesDatSample final : public RigidBodySample
{
public:
	~ThinPlatesDatSample() override { cleanupDat(); }

	void defineParams(ParamList& p) override
	{
#if defined(__EMSCRIPTEN__)
		p.addCombo("Scene Preset", {"1x4 Interactive Stack (4 plates)", "1x6 Tall Stack (6 plates)", "2x2 Tables (16 plates)"}, 0,
				   true, "Number of tables and nested thin dinner plates");
		p.addCombo("Plate Compound", {"61 Convex Hulls / plate", "113 Convex Hulls / plate"}, 0, true,
				   "Convex hull decomposition resolution per plate");
#elif defined(B4_CPU)
		p.addCombo("Scene Preset",
				   {"1x4 Interactive Stack (4 plates)", "1x8 Tall Stack (8 plates)", "2x2 Tables (16 plates)",
					"4x4 Tables (64 plates)"},
				   0, true, "Number of tables and nested thin dinner plates");
		p.addCombo("Plate Compound", {"61 Convex Hulls / plate", "209 Convex Hulls / plate"}, 0, true,
				   "Convex hull decomposition resolution per plate");
#else
		p.addCombo("Scene Preset",
				   {"1x4 Interactive Stack (4 plates)", "1x12 Tall Stack (12 plates)", "2x2 Tables (16 plates)",
					"4x4 Tables (64 plates)", "4x4 x 16 (256 plates)", "16x16 x 4 (1,024 plates)"},
				   0, true, "Number of tables and nested thin dinner plates");
		p.addCombo("Plate Compound", {"61 Convex Hulls / plate", "209 Convex Hulls / plate"}, 0, true,
				   "Convex hull decomposition resolution per plate (209 = 3 rim rings x 64 wedges + 17-hull well)");
#endif
		p.addBool("Enable DAT (Divide & Truncate)", true, false,
				  "Post-step Planar Divide and Truncate prevents thin plates from sinking into each other");
		p.addBool("Manifold Reduction (8 cells)", true, false,
				  "Collapse ~1,000 nested-plate manifolds per pair down to 8 cube-map normal cells");
		p.addFloat("Contact Safety Gap (mm)", 1.0f, 0.0f, 3.0f, false,
				   "Solver rest offset keeping plates ~1 mm apart so normal contacts stay well clear of DAT");
		p.addFloat("DAT Skin Tolerance (mm)", 0.5f, 0.0f, 1.5f, false,
				   "DAT overlap tolerance (mm, Bullet 4 default 0.5 mm) creating a 1.5 mm safety cushion and preventing zero-step deadlocks");
		p.addFloat("Speculative Reach (mm)", 12.0f, 2.0f, 25.0f, false,
				   "Base convex speculative contact reach (also sets DAT idle motion headroom)");
		p.addFloat("DAT Max Reach (mm)", 45.0f, 10.0f, 80.0f, false,
				   "Per-body motion-dependent DAT speculative reach cap");
		p.addFloat("Pick Max Force (N)", 45.0f, 5.0f, 100.0f, false,
				   "Force-capped motor pick so lifting a bottom plate is responsive without shocking the stack");
		p.addButton("Drop Disturbance Ball", "Drop a steel ball onto the center stack to stress DAT & speculative contacts");
	}

	void setup(ExampleContext& ctx) override
	{
		cleanupDat();
		const int preset = ctx.params->getInt("Scene Preset", 0);
		const int hullMode = ctx.params->getInt("Plate Compound", 0);

		int tablesX = 1, tablesZ = 1, platesPerTable = 4;
#if defined(__EMSCRIPTEN__)
		if (preset == 1) platesPerTable = 6;
		else if (preset == 2) { tablesX = 2; tablesZ = 2; platesPerTable = 4; }
		const int rings = (hullMode == 1) ? 3 : 2;
		const int segs = (hullMode == 1) ? 32 : 24;
#elif defined(B4_CPU)
		if (preset == 1) platesPerTable = 8;
		else if (preset == 2) { tablesX = 2; tablesZ = 2; platesPerTable = 4; }
		else if (preset == 3) { tablesX = 4; tablesZ = 4; platesPerTable = 4; }
		const int rings = (hullMode == 1) ? 3 : 2;
		const int segs = (hullMode == 1) ? 64 : 24;
#else
		if (preset == 1) platesPerTable = 12;
		else if (preset == 2) { tablesX = 2; tablesZ = 2; platesPerTable = 4; }
		else if (preset == 3) { tablesX = 4; tablesZ = 4; platesPerTable = 4; }
		else if (preset == 4) { tablesX = 4; tablesZ = 4; platesPerTable = 16; }
		else if (preset == 5) { tablesX = 16; tablesZ = 16; platesPerTable = 4; }
		const int rings = (hullMode == 1) ? 3 : 2;
		const int segs = (hullMode == 1) ? 64 : 24;
#endif

		PlateGeometry pg;
		pg.build(rings, segs);
		m_hullsPerPlate = int(pg.hulls.size());

		const int numTables = tablesX * tablesZ;
		const int numPlates = numTables * platesPerTable;
		const int totalBodies = 1 + numTables + numPlates + 8;  // floor + tables + plates + optional dropped balls
		const int maxShapes = m_hullsPerPlate + 16;
		const int maxVerts = std::max(1 << 15, m_hullsPerPlate * 16 + 1024);
		const int perPlateBudget = (m_hullsPerPlate > 100) ? 1024 : 256;
		const int maxContacts = std::max(4096, numPlates * perPlateBudget);
		m_maxContacts = maxContacts;

		createWorld(*ctx.solver, totalBodies, maxContacts, 1, maxShapes, std::max(512, m_hullsPerPlate * 2), maxVerts,
					64);
		// DAT reads raw body transforms (COM offsets off matches Metamorphysics World).
		m_pipeline->setCenterOfMassOffsets(false);
		m_pipeline->setUseStepGraph(false);  // DAT wraps stepSimulation cleanly with per-body reach
		m_pipeline->setUseCudaGraph(true);   // keep PGS solver CUDA graph on (avoids 40+ per-step launches)
		m_pipeline->setExactCounts(false);   // async counts avoid mid-step cudaStreamSynchronize stalls
		m_pipeline->setBatchCellSize(0.6f);
		m_pipeline->setSolverGridDimensions(32, 8, 32);

		const float spacing = 1.15f;
		const float halfSpan = std::max(4.f, 0.65f * float(std::max(tablesX, tablesZ)) * spacing + 2.5f);
		addGround(*ctx.scene, halfSpan, 0.5f);

		// Register compound plate shape (33 or 193 convex hull children!).
		const float unit[4] = {1, 1, 1, 1};
		b4_AlignedObjectArray<b4_GpuChildShape> children;
		children.reserve(m_hullsPerPlate);
		for (const auto& h : pg.hulls)
		{
			const int childCol =
				m_np->registerConvexHullShape(h.verts4.data(), 4 * sizeof(float), int(h.verts4.size() / 4), unit);
			b4_GpuChildShape ch{};
			ch.m_childPosition = b4_MakeVector3(0.f, 0.f, 0.f);
			ch.m_childOrientation = b4_Quaternion(0.f, 0.f, 0.f, 1.f);
			ch.m_shapeIndex = childCol;
			children.push_back(ch);
		}
		m_plateCol = m_np->registerCompoundShape(&children);
		m_plateVis = ctx.scene->registerMesh(pg.visVerts9.data(), int(pg.visVerts9.size() / 9), pg.visIndices.data(),
											 int(pg.visIndices.size()));
		ctx.scene->setShapeMaterial(m_plateVis, MaterialType::Lambertian, 0.08f);
		ctx.scene->setShapeCoat(m_plateVis, 0.45f, 0.03f, 0.85f);  // glazed ceramic sheen!

		int tableVis = -1;
		const float tblHx = 0.44f, tblHy = 0.035f, tblHz = 0.44f;
		m_tableCol = addBoxShape(*ctx.scene, tblHx, tblHy, tblHz, tableVis);
		ctx.scene->setShapeMaterial(tableVis, MaterialType::Lambertian, 0.35f);

		m_ballCol = addSphereShape(*ctx.scene, 0.055f, m_ballVis);
		ctx.scene->setShapeMaterial(m_ballVis, MaterialType::Metal, 0.12f);

		// Enable DAT flag on table, plate, and ground shapes!
		m_np->setCollidableFlags(m_plateCol, m_np->getCollidableFlags(m_plateCol) | B4_COLLIDABLE_DAT);
		m_np->setCollidableFlags(m_tableCol, m_np->getCollidableFlags(m_tableCol) | B4_COLLIDABLE_DAT);
		if (m_groundBody >= 0)
		{
			const int groundCol = m_np->getInternalData()->m_bodyBufferCPU->at(m_groundBody).m_collidableIdx;
			m_np->setCollidableFlags(groundCol, m_np->getCollidableFlags(groundCol) | B4_COLLIDABLE_DAT);
		}

		// Populate table grid + nested plate stacks (collision worlds isolate tables so perTable fallback is local!).
		const float tableTopY = 0.72f;
		const float fr = std::sqrt(0.45f);
		m_bodyWorlds.assign(size_t(totalBodies), 0);

		for (int tx = 0; tx < tablesX; ++tx)
		{
			for (int tz = 0; tz < tablesZ; ++tz)
			{
				const int worldId = tx * tablesZ + tz;
				const float ox = (float(tx) - 0.5f * float(tablesX - 1)) * spacing;
				const float oz = (float(tz) - 0.5f * float(tablesZ - 1)) * spacing;
				const int tb = addBody(*ctx.scene, 0.f, Vec3(ox, tableTopY - tblHy, oz), Quat(), m_tableCol, tableVis,
									   Vec3(0.42f, 0.34f, 0.28f), 0.f, fr, 0.02f);
				m_pipeline->getArticulations()->setBodyWorld(tb, worldId);
				m_bodyWorlds[tb] = worldId;

				// Arrange stacks of 4 (or all in 1 tall stack for 1x8 / 1x12).
				const int stacksPerSide = (platesPerTable >= 16) ? 2 : 1;
				const int perStack = platesPerTable / (stacksPerSide * stacksPerSide);
				for (int pIdx = 0; pIdx < platesPerTable; ++pIdx)
				{
					const int sId = pIdx / perStack;
					const int level = pIdx % perStack;
					const int sx = sId % stacksPerSide;
					const int sz = sId / stacksPerSide;
					const float px = ox + ((stacksPerSide > 1) ? ((sx ? 0.17f : -0.17f)) : 0.f);
					const float pz = oz + ((stacksPerSide > 1) ? ((sz ? 0.17f : -0.17f)) : 0.f);
					// Gentle initial clearance (~3 mm above settled 1 mm gap) so plates nest flat without rim-tilting!
					const float py = tableTopY + 0.0055f + float(level) * 0.0085f;
					const Vec3 ceramic = (level & 1) ? Vec3(0.95f, 0.94f, 0.91f) : Vec3(0.84f, 0.91f, 0.96f);
					const int pb = addBody(*ctx.scene, 0.45f, Vec3(px, py, pz), Quat(), m_plateCol, m_plateVis, ceramic,
										   0.16f, fr, 0.01f);
					m_pipeline->getArticulations()->setBodyWorld(pb, worldId);
					m_bodyWorlds[pb] = worldId;
				}
			}
		}

		// Park a reusable steel disturbance ball off to the side until the user clicks "Drop Disturbance Ball".
		m_ballBody = addBody(*ctx.scene, 1.2f, Vec3(0.f, 0.055f, halfSpan - 0.5f), Quat(), m_ballCol, m_ballVis,
							 Vec3(0.86f, 0.58f, 0.22f), 0.08f, 0.5f, 0.15f);

		uploadWorld(*ctx.scene);
		applyPlateSolverSettings(*ctx.params);

		// Initialize native Bullet 4 DAT solver over all registered bodies.
		const int nBodies = m_np->getNumRigidBodies();
		m_bodyWorlds.resize(size_t(nBodies), 0);
		m_dat = std::make_unique<b4_DatCUDA>(nBodies);
#ifndef B4_CPU
		m_dat->setUseCudaGraph(true);
#endif
		m_dat->setShapes(buildDatShapes());
		m_dat->computeRadii(reinterpret_cast<const b4_cuRigidBodyData*>(m_pipeline->getBodiesGpu()), m_stream);
		m_dat->setBodyWorlds(m_bodyWorlds.data());

		m_numPlates = numPlates;
		m_maxOverlapMm = 0.f;
		m_datProjected = 0;
		m_datScaled = 0;
		m_datStopped = 0;
		m_probeCounter = 0;
		m_motorPickUid = -1;
		m_motorPickBody = -1;

		const float span = float(std::max(tablesX, tablesZ)) * spacing;
		ctx.scene->setCamera(Vec3(0.f, tableTopY + 0.08f, 0.f), std::max(0.85f, span * 1.15f), 38.f, -26.f, 1, 0.01f,
							 120.f);
		ctx.scene->setShadowMapWorldSize(std::max(3.5f, span * 2.2f));
	}

	void step(ExampleContext& ctx, float dt) override
	{
		if (!m_pipeline || !m_dat) return;
		applyPlateSolverSettings(*ctx.params);

		if (ctx.params->consumeButton("Drop Disturbance Ball") && m_ballBody >= 0)
		{
			cudaStreamSynchronize(m_stream);
			m_np->readbackAllBodiesToCpu();
			b4_RigidBodyData rb = m_np->getBodiesCpu()[m_ballBody];
			rb.m_pos = b4_MakeFloat4(0.03f, 1.35f, 0.02f, 0.f);
			rb.m_linVel = b4_MakeFloat4(0.f, -1.8f, 0.f, 0.f);
			rb.m_angVel = b4_MakeFloat4(0.f, 0.f, 0.f, 0.f);
			cudaMemcpyAsync(m_np->getBodiesGpu() + m_ballBody, &rb, sizeof(rb), cudaMemcpyHostToDevice, m_stream);
			m_pipeline->getArticulations()->setBodyWorld(m_ballBody, 0);
		}

		const bool datOn = ctx.params->getBool("Enable DAT (Divide & Truncate)", true);
		const float baseSpec = ctx.params->getFloat("Speculative Reach (mm)", 12.0f) * 0.001f;
		const float maxReach = ctx.params->getFloat("DAT Max Reach (mm)", 45.0f) * 0.001f;
		const float datSkin = ctx.params->getFloat("DAT Skin Tolerance (mm)", 0.5f) * 0.001f;
		const float frameDt = std::min(dt, 1.f / 60.f);
		const int datSubFrames = (m_numPlates <= 16) ? 2 : 1;
		const float stepDt = frameDt / float(datSubFrames);

		const b4_cuRigidBodyData* bodiesRo = reinterpret_cast<const b4_cuRigidBodyData*>(m_pipeline->getBodiesGpu());
		for (int sf = 0; sf < datSubFrames; ++sf)
		{
			if (datOn)
			{
				m_dat->setShapes(buildDatShapes());
				m_dat->keepStart(bodiesRo, m_stream);
				m_dat->autoReachBodies(bodiesRo, stepDt, ctx.solver->gravity, baseSpec, maxReach, 2.5f / 0.85f, m_stream);
				m_np->setConvexSpeculativeBodiesGpu(m_dat->reachBodiesGpu());
			}
			else
			{
				m_np->setConvexSpeculativeBodiesGpu(nullptr);
				m_np->setSpeculativeDistances(baseSpec, baseSpec);
			}

			applySolverSettings(*ctx.solver);
			applyPlateSolverSettings(*ctx.params, datSubFrames);
			m_pipeline->stepSimulation(stepDt);

			if (datOn)
			{
				b4_DatCUDA::Settings ds;
				ds.gamma = 0.85f;
				ds.skin = datSkin;
				ds.samples = 16;
				ds.project = true;
				ds.passes = 6;
				ds.rounds = 4;
				ds.perTable = true;
				ds.isotropicFromReach = 0.5f * ds.gamma;
				ds.reachPerBody = true;
				ds.rotation = true;   // undo rotational rim-crossings on curved dishes instead of freezing
				ds.projector = 1;     // "ls" least-squares over all surrounding rim planes simultaneously
				ds.planeAxis = 1;     // "motion" flank + midpoint separating plane so nested rims tilt & slide smoothly

				b4_DatCUDA::KeptPairs kept;
				m_np->getCompoundPairsGpu(&kept.pairs, &kept.normals, &kept.kept, &kept.count, &kept.capacity);
				const int slots = std::max(1, m_maxContacts);
				m_dat->afterStep(reinterpret_cast<b4_cuRigidBodyData*>(m_pipeline->getBodiesGpu()),
								 reinterpret_cast<const b4_cuContact4Data*>(m_pipeline->getContactsGpu()),
								 m_np->getNumContactsGpuPtr(), slots, 0.f, stepDt, ds, m_stream, &kept,
								 reinterpret_cast<const b4_cuInertiaData*>(m_pipeline->getBodyInertiasGpu()));
			}
		}

		// Periodically measure exact hull overlap along contact normals (every 15 steps to avoid GPU sync spam).
		if ((++m_probeCounter % 15) == 0)
		{
			const int count = m_np->getNumContactsGpu();
			const int slots = std::min(count, std::max(1, m_maxContacts));
			if (slots > 0)
			{
				m_overlapHost.resize(size_t(slots));
				b4_DatCUDA::WorldShapes ws = buildDatShapes();
				ws.flags = nullptr;
				m_dat->setShapes(ws);
				m_dat->hullOverlaps(bodiesRo, reinterpret_cast<const b4_cuContact4Data*>(m_pipeline->getContactsGpu()),
									m_np->getNumContactsGpuPtr(), slots, m_overlapHost.data(), m_stream);
				m_dat->setShapes(buildDatShapes());
				float worst = 0.f;
				for (int i = 0; i < slots; ++i)
					if (m_overlapHost[i] > worst) worst = m_overlapHost[i];
				m_maxOverlapMm = worst * 1000.f;
			}
			else
			{
				m_maxOverlapMm = 0.f;
			}
			if (datOn)
			{
				const auto st = m_dat->takeStats(m_stream);
				m_datProjected = st.projected;
				m_datScaled = st.scaled;
				m_datStopped = st.stopped;
			}
		}

		syncScene(ctx);
		if (m_motorPickUid >= 0 && m_motorPickBody >= 0 && ctx.solver->showDebugLines)
		{
			// Async 1-body pinned readback (zero per-frame GPU sync stall while dragging).
			if (!m_pickBodyPinned)
				cudaHostAlloc((void**)&m_pickBodyPinned, sizeof(b4_RigidBodyData), cudaHostAllocDefault);
			if (!m_pickBodyEvent)
				cudaEventCreateWithFlags(&m_pickBodyEvent, cudaEventDisableTiming);
			if (m_pickBodyPinned && m_pickBodyEvent)
			{
				if (m_pickBodyEventPending && cudaEventQuery(m_pickBodyEvent) == cudaSuccess)
				{
					m_pickBodyCache = *m_pickBodyPinned;
					m_pickBodyEventPending = false;
				}
				if (!m_pickBodyEventPending)
				{
					cudaMemcpyAsync(m_pickBodyPinned, m_np->getBodiesGpu() + m_motorPickBody, sizeof(b4_RigidBodyData),
									cudaMemcpyDeviceToHost, m_stream);
					cudaEventRecord(m_pickBodyEvent, m_stream);
					m_pickBodyEventPending = true;
				}
			}
			const b4_Vector3 wa = m_pickBodyCache.m_pos + b4_QuatRotate(m_pickBodyCache.m_quat, m_motorPickLocalA);
			ctx.scene->drawLine(Vec3(wa.x, wa.y, wa.z), m_motorPickTarget, Vec3(0.2f, 0.95f, 0.45f), 3.f);
		}
		static const bool kPlatesDebug = (std::getenv("B4_PLATES_DEBUG") != nullptr);
		if (kPlatesDebug && (ctx.stepCount % 10 == 0))
		{
			cudaStreamSynchronize(m_stream);
			m_np->readbackAllBodiesToCpu();
			const b4_RigidBodyData* bd = m_np->getBodiesCpu();
			const auto st = datOn ? m_dat->takeStats(m_stream) : b4_DatCUDA::Stats{};
			std::fprintf(stderr, "[plates s=%3d] pick=%d proj=%d scale=%d stop=%d minT=%.3f ov=%.3fmm |",
						 ctx.stepCount, m_motorPickBody, st.projected, st.scaled, st.stopped, st.minT, m_maxOverlapMm);
			for (int k = 0; k < std::min(m_numPlates, 4); ++k)
			{
				const int bi = 2 + k;
				std::fprintf(stderr, " p%d:(y=%.4f vy=%+.2f)", k, bd[bi].m_pos.y, bd[bi].m_linVel.y);
			}
			if (m_ballBody >= 0)
			{
				const auto& b = bd[m_ballBody];
				std::fprintf(stderr, " ball:(%.3f,%.4f,%.3f v=%+.3f,%+.3f,%+.3f)", b.m_pos.x, b.m_pos.y, b.m_pos.z,
							 b.m_linVel.x, b.m_linVel.y, b.m_linVel.z);
			}
			std::fprintf(stderr, "\n");
		}
		char buf[220];
		std::snprintf(buf, sizeof(buf), "%d plates x %d hulls | DAT %s | gap %.1fmm | ov %.3fmm | proj=%d scale=%d",
					  m_numPlates, m_hullsPerPlate, datOn ? "ON" : "OFF",
					  ctx.params->getFloat("Contact Safety Gap (mm)", 1.0f), m_maxOverlapMm, m_datProjected,
					  m_datScaled);
		ctx.statusText = buf;
	}

	bool onPick(ExampleContext& ctx, Vec3 ro, Vec3 rd, float& hitDist) override
	{
		if (!m_pipeline || !m_np || m_groundBody < 0) return false;
		releaseMotorPick();

		const b4_Vector3 origin = b4_MakeVector3(ro.x, ro.y, ro.z);
		const b4_Vector3 dir = b4_MakeVector3(rd.x, rd.y, rd.z);
		b4_AlignedObjectArray<b4_RayInfo> rays;
		b4_AlignedObjectArray<b4_RayHit> hits;
		rays.push_back({origin, origin + dir * 2000.f});
		hits.resize(1);
		hits[0].m_hitBody = -1;
		hits[0].m_hitResult2 = -1;
		hits[0].m_hitFraction = 1.f;
		m_pipeline->castRays(rays, hits);

		const int hitBody = hits[0].m_hitBody;
		const int numBodies = m_np->getNumRigidBodies();
		if (hitBody < 0 || hitBody >= numBodies) return false;

		b4_RigidBodyData rbA = {};
		b4_RigidBodyData rbB = {};
		const b4_RigidBodyData* bodiesGpu = m_np->getBodiesGpu();
		if (bodiesGpu && hitBody < m_np->getNumBodiesGpu() && m_groundBody < m_np->getNumBodiesGpu())
		{
			cudaMemcpyAsync(&rbA, bodiesGpu + hitBody, sizeof(rbA), cudaMemcpyDeviceToHost, m_stream);
			cudaMemcpyAsync(&rbB, bodiesGpu + m_groundBody, sizeof(rbB), cudaMemcpyDeviceToHost, m_stream);
			cudaStreamSynchronize(m_stream);
		}
		else
		{
			const b4_RigidBodyData* bodies = m_np->getBodiesCpu();
			if (!bodies) return false;
			rbA = bodies[hitBody];
			rbB = bodies[m_groundBody];
		}
		if (rbA.m_invMass <= 0.f) return false;

		const b4_Vector3 hitPt = hits[0].m_hitPoint;
		const b4_Vector3 localA = b4_QuatRotate(rbA.m_quat.inverse(), hitPt - rbA.m_pos);
		const b4_Quaternion qBInv = rbB.m_quat.inverse();
		const b4_Vector3 localB = b4_QuatRotate(qBInv, hitPt - rbB.m_pos);

		const float pa[3] = {localA.x, localA.y, localA.z};
		const float pb[3] = {localB.x, localB.y, localB.z};
		const float maxForce = ctx.params->getFloat("Pick Max Force (N)", 45.0f);
		// Force-capped, critically damped 12 Hz motor spring: snappy cursor tracking without 800 N shocks.
		m_motorPickUid = m_pipeline->createMotorConstraint(hitBody, m_groundBody, pa, pb, 12.0f, 1.0f, maxForce, 0.f,
														   0.f, 0.f, 1e30f);
		if (m_motorPickUid < 0) return false;

		m_motorPickBody = hitBody;
		m_motorPickLocalA = localA;
		m_motorPickAnchorPos = rbB.m_pos;
		m_motorPickAnchorQuatInv = qBInv;
		m_motorPickTarget = Vec3(hitPt.x, hitPt.y, hitPt.z);
		m_pickBodyCache = rbA;
		m_pickBodyEventPending = false;
		hitDist = (hitPt - origin).length();
		return true;
	}

	void onDrag(ExampleContext&, Vec3 ro, Vec3 rd, float hitDist) override
	{
		if (!m_pipeline || m_motorPickUid < 0) return;
		const b4_Vector3 target =
			b4_MakeVector3(ro.x + rd.x * hitDist, ro.y + rd.y * hitDist, ro.z + rd.z * hitDist);
		m_motorPickTarget = Vec3(target.x, target.y, target.z);
		const b4_Vector3 localB = b4_QuatRotate(m_motorPickAnchorQuatInv, target - m_motorPickAnchorPos);
		const float pb[3] = {localB.x, localB.y, localB.z};
		m_pipeline->setConstraintPivotB(m_motorPickUid, pb);
	}

	void onRelease(ExampleContext&) override { releaseMotorPick(); }

	void drawGui(ExampleContext& ctx) override
	{
		ImGui::Spacing();
		ImGui::Separator();
		const float gapMm = ctx.params->getFloat("Contact Safety Gap (mm)", 1.0f);
		const float skinMm = ctx.params->getFloat("DAT Skin Tolerance (mm)", 0.5f);
		ImGui::Text("Safety Cushion (Contact -> DAT): %.2f mm", gapMm + skinMm);
		ImGui::Text("Exact SAT Hull Overlap: %.3f mm", m_maxOverlapMm);
		ImGui::TextDisabled("DAT stats (last window): proj=%d, scale=%d, stop=%d", m_datProjected, m_datScaled,
							m_datStopped);
	}

	void teardown(ExampleContext& ctx) override
	{
		releaseMotorPick();
		cleanupDat();
		RigidBodySample::teardown(ctx);
	}

	const char* helpText() const override
	{
		return "Right-drag any plate (even the bottom plate!) to lift or slide it out cleanly. Toggle DAT or drop the steel ball to stress-test.";
	}

private:
	void releaseMotorPick()
	{
		if (m_pipeline && m_motorPickUid >= 0)
			m_pipeline->removeConstraintByUid(m_motorPickUid);
		m_motorPickUid = -1;
		m_motorPickBody = -1;
		m_pickBodyEventPending = false;
	}

	void cleanupDat()
	{
		if (m_np && m_dat && m_np->getConvexSpeculativeBodiesGpu() == m_dat->reachBodiesGpu())
			m_np->setConvexSpeculativeBodiesGpu(nullptr);
		m_dat.reset();
		if (m_pickBodyEvent)
		{
			cudaEventDestroy(m_pickBodyEvent);
			m_pickBodyEvent = nullptr;
		}
		if (m_pickBodyPinned)
		{
			cudaFreeHost(m_pickBodyPinned);
			m_pickBodyPinned = nullptr;
		}
		m_pickBodyEventPending = false;
	}

	void applyPlateSolverSettings(const ParamList& p, int datSubFrames = 1)
	{
		if (!m_pipeline || !m_np) return;
		const bool datOn = p.getBool("Enable DAT (Divide & Truncate)", true);
		const float spec = p.getFloat("Speculative Reach (mm)", 12.0f) * 0.001f;
		const float restOff = p.getFloat("Contact Safety Gap (mm)", 1.0f) * 0.001f;
		const bool reduce = p.getBool("Manifold Reduction (8 cells)", true);
		m_np->setSpeculativeDistances(spec, spec);
		auto o = m_pipeline->getPgsContactSolver()->getOptions();
		o.substeps = std::max(2, o.substeps / std::max(1, datSubFrames));
		o.restOffset = restOff;
		o.contactRecycling = !datOn;  // contact recycling stays off when DAT is enabled
		o.splitPush = false;     // keep full contact stiffness so stacked plates maintain the 1 mm safety gap under lift!
		o.pushIterations = std::max(o.pushIterations, 4);   // propagate lift impulses cleanly across stacked plates
		o.relaxIterations = std::max(o.relaxIterations, 2);
		o.contactHertz = 60.f;
		o.contactDampingRatio = 2.0f;  // crisp overdamped push-out back to the 1 mm safety gap (4x faster recovery than default 10, zero bounce)
		o.contactSpeed = 1.0f;         // bounded gentle push-out speed (prevents top-plate launch)
		o.maxManifoldsPerPair = reduce ? 8 : 0;
		o.reductionCells = 4;    // 22-deg normal buckets preserve 360-deg circular rim support
		o.linearSlop = 0.0002f;
		m_pipeline->getPgsContactSolver()->setOptions(o);
	}

	b4_DatCUDA::WorldShapes buildDatShapes() const
	{
		auto* data = m_np->getInternalData();
		b4_DatCUDA::WorldShapes s;
		s.collidables = reinterpret_cast<const b4_cuCollidable*>(data->m_collidablesGPU->getDeviceBuffer());
		s.childShapes = reinterpret_cast<const b4_cuGpuChildShape*>(data->m_gpuChildShapes->getDeviceBuffer());
		s.polyhedra = reinterpret_cast<const b4_cuConvexPolyhedronData*>(data->m_convexPolyhedraGPU->getDeviceBuffer());
		s.vertices = reinterpret_cast<const b4_cuFloat4*>(data->m_convexVerticesGPU->getDeviceBuffer());
		s.flags = m_np->getCollidableFlagsGpu();
		s.faces = reinterpret_cast<const b4_cuGpuFace*>(data->m_convexFacesGPU->getDeviceBuffer());
		return s;
	}

	std::unique_ptr<b4_DatCUDA> m_dat;
	std::vector<int> m_bodyWorlds;
	std::vector<float> m_overlapHost;
	int m_plateCol = -1, m_plateVis = -1, m_tableCol = -1, m_ballCol = -1, m_ballVis = -1, m_ballBody = -1;
	int m_hullsPerPlate = 33;
	int m_numPlates = 4;
	int m_maxContacts = 1 << 16;
	float m_maxOverlapMm = 0.f;
	int m_datProjected = 0, m_datScaled = 0, m_datStopped = 0, m_probeCounter = 0;
	int m_motorPickUid = -1, m_motorPickBody = -1;
	b4_Vector3 m_motorPickLocalA = b4_MakeVector3(0.f, 0.f, 0.f);
	b4_Vector3 m_motorPickAnchorPos = b4_MakeVector3(0.f, 0.f, 0.f);
	b4_Quaternion m_motorPickAnchorQuatInv = b4_Quaternion(0.f, 0.f, 0.f, 1.f);
	Vec3 m_motorPickTarget;
	b4_RigidBodyData m_pickBodyCache = {};
	b4_RigidBodyData* m_pickBodyPinned = nullptr;
	cudaEvent_t m_pickBodyEvent = nullptr;
	bool m_pickBodyEventPending = false;
};

}  // namespace

void registerThinPlatesSample()
{
	ExampleRegistry::global().add(
		"Complex Shapes & Precision", "Thin Plates (DAT + Compounds)",
		"Thin 33/193-hull compound dinner plates with Planar Divide & Truncate (DAT), speculative contacts & manifold reduction",
		[]() -> std::unique_ptr<Example> { return std::make_unique<ThinPlatesDatSample>(); });
}

}  // namespace b4
