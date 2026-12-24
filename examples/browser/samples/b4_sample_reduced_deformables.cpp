// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Bullet 4 Example Browser: Reduced Deformables (complete port of Bullet 3 ReducedDeformableDemo).
//
// Interactive suite covering Bullet 3's ReducedDeformableDemo scenes on Bullet 4 (CUDA + CPU):
//   1. Torus Grid Benchmark (ReducedBenchmark.cpp): 3x3 deformable tori dropping onto the floor,
//      live switch between Reduced Modal (20 eigenmodes) and Full GPU FEM (Corotated / Neo-Hookean).
//   2. Springboard (Springboard.cpp): cantilevered reduced beam with 4 pinned root nodes and a
//      heavy rigid box bouncing on the free tip.
//   3. Friction Slope (FrictionSlope.cpp): tilting platform ramping 0 -> 30 deg between t=2s and t=8s.
//   4. Head-On Collide & Conservation (ReducedCollide.cpp / FreeFall.cpp / ConservationTest.cpp):
//      zero-G collision between reduced deformable cube and rigid block with live momentum readout.
//   5. Mode Visualizer (ModeVisualizer.cpp): interactive eigenmode inspector (modes 0..19) on
//      reduced_cube, reduced_torus, or reduced_beam.
#include "b4_deformable_common.h"
#include "b4_download_ui.h"

#include "imgui.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace b4
{
namespace
{
class ReducedDeformablesSample : public RigidBodySample
{
public:
	~ReducedDeformablesSample() override { cleanup(); }

	void defineParams(ParamList& p) override
	{
		p.addCombo("Scene",
				   {"Torus Grid Benchmark", "Springboard", "Friction Slope", "Head-On Collide", "Mode Visualizer"},
				   0, true, "Bullet 3 ReducedDeformableDemo scene");
		p.addCombo("Solver", {"Reduced Modal", "Full Corotated FEM", "Full Neo-Hookean FEM"}, 0, true,
				   "Compare Reduced Modal (20 modes) vs Full Bullet 4 GPU FEM");
		p.addInt("Modes", 20, 4, 40, true, "Number of elastic eigenmodes (Reduced Modal)");
		p.addFloat("Stiffness Scale", 1.0f, 0.1f, 5.0f, false, "Multiplier on modal stiffness");
		p.addFloat("Ramp Friction", 0.36f, 0.05f, 1.50f, true, "Friction coeff for Friction Slope (tan 30 deg = 0.58)");
		p.addCombo("Visualizer Mesh", {"Reduced Cube", "Reduced Torus", "Reduced Beam"}, 0, true,
				   "Mesh for Mode Visualizer scene");
		p.addInt("Visualize Mode", 0, 0, 19, false, "Active eigenmode index in Mode Visualizer");
		p.addFloat("Freq Reduction", 3.0f, 0.5f, 30.0f, false, "Slow-down factor for Mode Visualizer");
	}

	void setup(ExampleContext& ctx) override
	{
		cleanup();
		m_sceneKind = std::clamp(ctx.params->getInt("Scene", 0), 0, 4);
		m_solverKind = std::clamp(ctx.params->getInt("Solver", 0), 0, 2);
		m_numModes = std::clamp(ctx.params->getInt("Modes", 20), 4, 40);
		m_stiffMult = ctx.params->getFloat("Stiffness Scale", 1.0f);
		m_visMeshKind = std::clamp(ctx.params->getInt("Visualizer Mesh", 0), 0, 2);
		m_simTime = 0.f;
		m_accumDt = 0.f;
		m_tiltBody = -1;
		m_tiltInst = -1;
		m_momentum = Vec3(0.f, 0.f, 0.f);
		m_pickBody = -1;
		m_pickUid = -1;

		// Load the Bullet 3 reduced model(s) needed for this scene (auto-downloading from metamorphysics_web if needed)
		std::string reqFolder = "reduced_cube", reqVtk = "cube_mesh.vtk";
		if (m_sceneKind == 0 || (m_sceneKind == 4 && m_visMeshKind == 1))
		{
			reqFolder = "reduced_torus";
			reqVtk = "torus_mesh.vtk";
		}
		else if (m_sceneKind == 1 || m_sceneKind == 2 || (m_sceneKind == 4 && m_visMeshKind == 2))
		{
			reqFolder = "reduced_beam";
			reqVtk = "beam_mesh_origin.vtk";
		}
		m_waitingForAssets = false;
		m_pendingReq.clear();
		if (!ctx.offline && !def::hasBullet3ReducedModel(reqFolder, reqVtk, ctx.assetsDir, ctx.dataDir))
		{
			destroyWorld();
			m_waitingForAssets = true;
			const std::string base = "bullet3_deformables/" + reqFolder + "/";
			m_pendingReq = {base + reqVtk, base + "eigenvalues.bin", base + "M_diag_mat.bin", base + "modes.bin"};
			ctx.scene->setBackgroundColor(0.08f, 0.09f, 0.11f);
			ctx.bodyCount = 0;
			m_assetFetcher.startDownload(m_pendingReq, false, ctx.dataDir, ctx.assetsDir, false);
			ctx.statusText = "Reduced Deformables: downloading Bullet 3 modal meshes...";
			return;
		}
		m_loadedBullet3Model = def::loadBullet3ReducedModel(reqFolder, reqVtk, m_numModes, m_model, ctx.offline,
															ctx.assetsDir, ctx.dataDir);

		// Mode Visualizer doesn't need rigid bodies, just renders the live deforming eigenmode!
		if (m_sceneKind == 4)
		{
			destroyWorld();
			ctx.scene->reserveInstances(8);
			ctx.scene->addMarbleFloor(20.f, 2.f, 0.5f, 1);
			auto shifted = m_model.mesh.restPos;
			for (int i = 0; i < m_model.mesh.numNodes(); ++i) shifted[size_t(3 * i + 1)] += 2.0;
			m_surfaces.emplace_back();
			m_surfaces.back().init(*ctx.scene, shifted, m_model.mesh.surfaceTris, Vec3(0.24f, 0.72f, 0.92f), false);
			ctx.scene->setShapeCoat(m_surfaces.back().shapeId, 0.22f, 0.06f, 0.7f);
			ctx.scene->commitTransforms();
			ctx.scene->setBackgroundColor(0.58f, 0.68f, 0.80f);
			ctx.scene->setCamera(Vec3(0.f, 2.f, 0.f), 5.0f, 38.f, -18.f, 1, 0.05f, 200.f);
			ctx.bodyCount = 0;
			return;
		}

		// Determine instance layout
		struct DeformSpawn
		{
			Vec3 pos;
			Quat orn;
			Vec3 vel;
			float scale = 1.f;
			float mass = 10.f;
			float stiff = 20.f;
			float E = 10000.f;
			Vec3 color;
			std::vector<int> fixedNodes;
		};
		std::vector<DeformSpawn> spawns;

		if (m_sceneKind == 0)
		{
			// ReducedBenchmark: 3x3 tori on CUDA (2x2 on CPU/offline)
			const int grid =
#ifdef B4_CPU
				2;
#else
				ctx.offline ? 1 : 3;
#endif
			const float sp = 3.2f;
			const Quat q0 = quatFromAxisAngle(Vec3(0.f, 0.f, 1.f), 0.35f);
			for (int ix = 0; ix < grid; ++ix)
			{
				for (int iz = 0; iz < grid; ++iz)
				{
					const float ox = (float(ix) - 0.5f * float(grid - 1)) * sp;
					const float oz = (float(iz) - 0.5f * float(grid - 1)) * sp;
					spawns.push_back({Vec3(ox, 3.6f + 0.3f * float((ix + iz) % 2), oz), q0, Vec3(0, 0, 0), 1.0f, 10.f,
									  12.f, 12000.f, paletteColor(ix * grid + iz), {}});
				}
			}
		}
		else if (m_sceneKind == 1)
		{
			// Springboard: centered Z-aligned beam at y=4; pin all root nodes on the -Z face!
			def::V3 lo, hi;
			m_model.mesh.boundingBox(lo, hi);
			std::vector<int> rootNodes;
			for (int i = 0; i < m_model.mesh.numNodes(); ++i)
				if (float(m_model.mesh.restPos[size_t(3 * i + 2)]) <= lo.z + 0.05f) rootNodes.push_back(i);
			spawns.push_back({Vec3(0.f, 4.f, 0.f), Quat(), Vec3(0, 0, 0), 1.0f, 8.f, 200.f, 45000.f,
							  Vec3(0.24f, 0.72f, 0.88f), std::move(rootNodes)});
		}
		else if (m_sceneKind == 2)
		{
			// FrictionSlope: beam resting flush on tilting ramp (tilts 0 -> 30 deg between t=2s and t=8s)
			spawns.push_back({Vec3(0.f, 0.82f, 0.f), quatFromAxisAngle(Vec3(0.f, 1.f, 0.f), 0.5f * kPi),
							  Vec3(0, 0, 0), 1.0f, 8.f, 50.f, 20000.f, Vec3(0.92f, 0.52f, 0.20f), {}});
		}
		else if (m_sceneKind == 3)
		{
			// ReducedCollide: cube at (0, 3.2, 0) heading down at -4 m/s into oncoming rigid box at (0, -2, 0) +4 m/s
			spawns.push_back({Vec3(0.f, 3.2f, 0.f), Quat(), Vec3(0.f, -4.f, 0.f), 1.0f, 15.f, 100.f, 25000.f,
							  Vec3(0.30f, 0.76f, 0.54f), {}});
		}

		const int nodesPer = m_model.mesh.numNodes();
		const int totalDefNodes = int(spawns.size()) * nodesPer;
		const int maxBodies = totalDefNodes + 64;

		destroyWorld();
		m_upAxis = 1;
		b4_Config cfg;
		cfg.m_maxConvexBodies = maxBodies;
		cfg.m_maxConvexShapes = 64;
		cfg.m_maxBroadphasePairs = std::max(16384, maxBodies * 32);
		cfg.m_maxContactCapacity = std::max(1 << 16, maxBodies * 16);
		cfg.m_maxCompoundChildShapes = 64;
		cfg.m_compoundPairCapacity = 4096;

		cudaStreamCreate(&m_stream);
		m_bp = createBroadphase(ctx.solver->broadphase, m_stream);
		m_np = new b4_GpuNarrowPhaseCUDA(cfg, m_stream);
		m_pipeline = new b4_GpuRigidBodyPipelineCUDA(m_np, m_bp, cfg, m_stream);
		m_pipeline->setCenterOfMassOffsets(false);
		m_pipeline->setBatchingMode(B4_BATCHING_PARALLEL);
		m_pipeline->setSolverGridDimensions(16, 8, 16);
		const float gravY = (m_sceneKind == 3) ? 0.f : -9.81f;
		const float grav[3] = {0.f, gravY, 0.f};
		m_pipeline->setGravity(grav);
		auto o = m_pipeline->getPgsContactSolver()->getOptions();
		o.substeps = 4;
		o.pushIterations = 1;
		o.relaxIterations = 1;
		o.contactHertz = 60.f;
		o.contactDampingRatio = 2.0f;
		o.nesterov = false;
		m_pipeline->getPgsContactSolver()->setOptions(o);
#ifndef B4_CPU
		m_pipeline->setUseStepGraph(true);
#endif
		m_hasAppliedSolver = true;
		m_appliedSolver = *ctx.solver;

		ctx.scene->reserveInstances(64);

		// Ground or tilting ramp
		if (m_sceneKind == 0 || m_sceneKind == 1)
		{
			addGround(*ctx.scene, 20.f, 1.f);
			m_pipeline->setBodyCollisionFilter(m_groundBody, 1u, 0xFFFFFFFFu);
		}
		else if (m_sceneKind == 2)
		{
			const float rampFric = ctx.params->getFloat("Ramp Friction", 0.36f);
			int rampVis = -1;
			const int rampCol = addBoxShape(*ctx.scene, 8.f, 0.4f, 5.f, rampVis);
			m_tiltBody = addBody(*ctx.scene, 0.f, Vec3(0.f, 0.f, 0.f), Quat(), rampCol, rampVis,
								 Vec3(0.45f, 0.52f, 0.62f), 0.f, rampFric, 0.05f);
			m_pipeline->setBodyKinematic(m_tiltBody, true);
			m_groundBody = m_tiltBody;
			m_tiltInst = m_visuals.back().instIdx;
			m_pipeline->setBodyCollisionFilter(m_tiltBody, 1u, 0xFFFFFFFFu);
		}
		else if (m_sceneKind == 3)
		{
			// Zero-G: hidden far ground anchor for picking + oncoming dynamic rigid box!
			const int gCol = def::makeBoxConvexCol(m_np, 1.f, 0.1f, 1.f);
			const float gp[4] = {0.f, -50.f, 0.f, 0.f}, gq[4] = {0, 0, 0, 1};
			m_groundBody = m_pipeline->registerPhysicsInstance(0.f, gp, gq, gCol, 0, false);
			m_pipeline->setBodyCollisionFilter(m_groundBody, 1u, 0xFFFFFFFFu);

			int boxVis = -1;
			const int boxCol = addBoxShape(*ctx.scene, 0.5f, 0.5f, 0.5f, boxVis);
			const int rb = addBody(*ctx.scene, 10.f, Vec3(0.f, -2.0f, 0.f), Quat(), boxCol, boxVis,
								   Vec3(0.88f, 0.34f, 0.28f), 0.5f, 0.5f, 0.2f);
			m_np->getInternalData()->m_bodyBufferCPU->at(rb).m_linVel = b4_MakeFloat4(0.f, 4.f, 0.f, 0.f);
			m_pipeline->setBodyCollisionFilter(rb, 1u, 0xFFFFFFFFu);
		}

		// Springboard falling rigid box centered above the free tip (matching Springboard.cpp!)
		if (m_sceneKind == 1)
		{
			int boxVis = -1;
			const int boxCol = addBoxShape(*ctx.scene, 0.7f, 0.7f, 0.7f, boxVis);
			const int rb = addBody(*ctx.scene, 2.0f, Vec3(0.f, 7.2f, 1.25f), Quat(), boxCol, boxVis,
								   Vec3(0.92f, 0.42f, 0.24f), 0.7f, 0.6f, 0.1f);
			m_pipeline->setBodyCollisionFilter(rb, 1u, 0xFFFFFFFFu);
		}

		// Register deformable instances
		const float meanEdge = m_model.mesh.meanEdgeLength();
		const float nodeRad = std::clamp(0.28f * meanEdge, 0.04f, 0.14f);
		const int nodeCol = m_np->registerSphereShape(nodeRad);
		const int anchorSphereVis = (m_sceneKind == 1) ? ctx.scene->registerSphere(0.14f, 1) : -1;

		m_femMesh = std::make_unique<b4_DeformableMesh>(
			m_model.mesh.numNodes(), m_model.mesh.restPos.data(), m_model.mesh.numTets(), m_model.mesh.tets.data(),
			double(spawns[0].mass));
		std::vector<b4_GpuDeformableSolverCUDA::Instance> femInstances;

		for (int si = 0; si < int(spawns.size()); ++si)
		{
			const auto& sp = spawns[size_t(si)];
			const int first = m_pipeline->getNumBodies();
			const unsigned int grp = 1u << (1u + (unsigned(si) % 30u));
			const unsigned int mask = ~grp;

			// Match reduced modal M_diag_mat mass distribution when running Reduced Modal so
			// Phi^T M_actual 1 == 0 holds identically (exact linear momentum conservation!).
			double refMassSum = 0.0;
			for (float rmv : m_model.refNodalMass) refMassSum += double(rmv);
			const float rampFric = ctx.params->getFloat("Ramp Friction", 0.36f);

			std::vector<double> worldPos(static_cast<size_t>(nodesPer) * 3u);
			for (int i = 0; i < nodesPer; ++i)
			{
				const Vec3 lp(float(m_model.mesh.restPos[size_t(3 * i + 0)]) * sp.scale,
							  float(m_model.mesh.restPos[size_t(3 * i + 1)]) * sp.scale,
							  float(m_model.mesh.restPos[size_t(3 * i + 2)]) * sp.scale);
				const Vec3 rp = quatRotate(sp.orn, lp);
				const Vec3 wp(rp.x + sp.pos.x, rp.y + sp.pos.y, rp.z + sp.pos.z);
				worldPos[size_t(3 * i + 0)] = wp.x;
				worldPos[size_t(3 * i + 1)] = wp.y;
				worldPos[size_t(3 * i + 2)] = wp.z;

				const bool fixed =
					std::find(sp.fixedNodes.begin(), sp.fixedNodes.end(), i) != sp.fixedNodes.end();
				float m = 0.f;
				if (!fixed)
				{
					if (m_solverKind == 0 && refMassSum > 1e-12 && int(m_model.refNodalMass.size()) == nodesPer)
						m = float(double(sp.mass) * double(m_model.refNodalMass[size_t(i)]) / refMassSum);
					else if (m_femMesh->isValid())
						m = float(m_femMesh->masses()[size_t(i)]);
					else
						m = sp.mass / float(nodesPer);
				}
				const float p[4] = {wp.x, wp.y, wp.z, 0.f};
				const float q[4] = {0, 0, 0, 1};
				const int b = m_pipeline->registerPhysicsInstance(m, p, q, nodeCol, 0, false);
				auto& bd = m_np->getInternalData()->m_bodyBufferCPU->at(b);
				bd.m_frictionCoeff = (m_sceneKind == 2) ? rampFric : 0.75f;
				bd.m_restituitionCoeff = 0.05f;
				if (!fixed) bd.m_linVel = b4_MakeFloat4(sp.vel.x, sp.vel.y, sp.vel.z, 0.f);
				def::setFixedRotation(m_np, b);
				m_pipeline->setBodyCollisionFilter(b, grp, mask);

				if (fixed && anchorSphereVis >= 0)
					ctx.scene->addInstance(anchorSphereVis, wp, Quat(), Vec3(0.95f, 0.15f, 0.15f));
			}

			m_surfaces.emplace_back();
			m_surfaces.back().init(*ctx.scene, worldPos, m_model.mesh.surfaceTris, sp.color, false);
			ctx.scene->setShapeCoat(m_surfaces.back().shapeId, 0.18f, 0.07f, 0.7f);
			m_firstBodies.push_back(first);

			def::ReducedModalInstance rm;
			rm.init(m_model, first, sp.scale, sp.stiff * m_stiffMult, 0.02f, 0.002f, sp.pos, sp.orn,
					!sp.fixedNodes.empty());
			m_reducedInstances.push_back(std::move(rm));

			if (m_solverKind != 0 && m_femMesh->isValid())
			{
				const float E = sp.E * m_stiffMult;
				const float nu = 0.30f;
				b4_GpuDeformableSolverCUDA::Instance fi{};
				fi.mesh = m_femMesh.get();
				fi.firstBody = first;
				fi.material = (m_solverKind == 1) ? b4_GpuDeformableSolverCUDA::Corotated
												  : b4_GpuDeformableSolverCUDA::NeoHookean;
				fi.mu = E / (2.f * (1.f + nu));
				fi.lambda = E * nu / ((1.f + nu) * (1.f - 2.f * nu));
				fi.damping = 0.008f;
				femInstances.push_back(fi);
			}
		}

		if (!femInstances.empty())
		{
			m_femSolver = std::make_unique<b4_GpuDeformableSolverCUDA>(
				b4_Span<const b4_GpuDeformableSolverCUDA::Instance>(femInstances.data(), femInstances.size()),
				m_pipeline->getNumBodies(), m_stream);
		}

		uploadWorld(*ctx.scene);

		// Camera framing per scene
		ctx.scene->setBackgroundColor(0.60f, 0.70f, 0.84f);
		if (m_sceneKind == 0)
			ctx.scene->setCamera(Vec3(0.f, 1.5f, 0.f), 11.5f, 40.f, -28.f, 1, 0.05f, 250.f);
		else if (m_sceneKind == 1)
			ctx.scene->setCamera(Vec3(0.f, 3.8f, 0.f), 9.5f, 18.f, -16.f, 1, 0.05f, 250.f);
		else if (m_sceneKind == 2)
			ctx.scene->setCamera(Vec3(0.f, 1.2f, 0.f), 13.5f, 20.f, -18.f, 1, 0.05f, 250.f);
		else
			ctx.scene->setCamera(Vec3(0.f, 0.8f, 0.f), 9.0f, 35.f, -12.f, 1, 0.05f, 250.f);
		ctx.scene->setShadowMapWorldSize(18.f);
		ctx.bodyCount = m_pipeline->getNumBodies();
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
		if (m_sceneKind == 4)
		{
			// Mode Visualizer: pure analytical sinusoidal eigenmode playback
			m_simTime += std::min(dt, 0.05f);
			const int maxMode = std::max(0, m_model.numModes - 1);
			const int mIdx = std::clamp(ctx.params->getInt("Visualize Mode", 0), 0, maxMode);
			const float freqRed = std::max(0.1f, ctx.params->getFloat("Freq Reduction", 3.0f));
			const float omega = std::sqrt(std::max(1e-4f, m_model.eigenvalues[size_t(mIdx)])) / freqRed;
			const float s = m_visAmplitude * std::sin(omega * m_simTime);
			const int n = m_model.mesh.numNodes();
			std::vector<def::V3> pos(static_cast<size_t>(n));
			const float* mode = m_model.modes.data() + size_t(mIdx) * size_t(3 * n);
			for (int i = 0; i < n; ++i)
			{
				pos[size_t(i)] = {float(m_model.mesh.restPos[size_t(3 * i + 0)]) + s * mode[3 * i + 0],
								  float(m_model.mesh.restPos[size_t(3 * i + 1)]) + 2.0f + s * mode[3 * i + 1],
								  float(m_model.mesh.restPos[size_t(3 * i + 2)]) + s * mode[3 * i + 2]};
			}
			m_surfaces[0].updateFromPositions(*ctx.scene, pos);
			char buf[160];
			std::snprintf(buf, sizeof(buf), "Mode Visualizer | mode %d/%d | lambda=%.2f | sin=%.2f", mIdx, maxMode,
						  m_model.eigenvalues[size_t(mIdx)], s);
			ctx.statusText = buf;
			return;
		}

		if (!m_pipeline) return;
		const float newStiff = ctx.params->getFloat("Stiffness Scale", 1.0f);
		if (std::fabs(newStiff - m_stiffMult) > 1e-4f)
		{
			const float ratio = newStiff / std::max(1e-4f, m_stiffMult);
			for (auto& rm : m_reducedInstances) rm.stiffnessScale *= ratio;
			m_stiffMult = newStiff;
		}

		const float subDt = (m_solverKind == 0) ? (1.f / 120.f) : (1.f / 240.f);
		int subSteps = (m_solverKind == 0) ? 2 : 4;
		if (!ctx.offline)
		{
			m_accumDt += std::min(dt, 0.05f);
			subSteps = 0;
			while (m_accumDt >= subDt && subSteps < 6)
			{
				m_accumDt -= subDt;
				++subSteps;
			}
		}

		for (int s = 0; s < subSteps; ++s)
		{
			// Friction Slope tilting ramp (0 -> 30 deg between t=2s and t=8s, kinematic angular vel)
			if (m_sceneKind == 2 && m_tiltBody >= 0)
			{
				const float u = std::clamp((m_simTime - 2.0f) / 6.0f, 0.f, 1.f);
				const float ang = u * (kPi / 6.0f);
				const float omegaZ = (m_simTime >= 2.0f && m_simTime <= 8.0f) ? (kPi / 36.0f) : 0.f;
				const Quat q = quatFromAxisAngle(Vec3(0.f, 0.f, 1.f), ang);
				const float pos[3] = {0.f, 0.f, 0.f};
				const float orn[4] = {q.x, q.y, q.z, q.w};
				const float lv[3] = {0.f, 0.f, 0.f};
				const float av[3] = {0.f, 0.f, omegaZ};
				m_pipeline->setBodyPose(m_tiltBody, pos, orn);
				m_pipeline->setBodyKinematicVelocity(m_tiltBody, lv, av);
				if (m_tiltInst >= 0) ctx.scene->setTransform(m_tiltInst, Vec3(0.f, 0.f, 0.f), q);
			}

			if (m_solverKind == 0)
			{
				cudaStreamSynchronize(m_stream);
				m_np->readbackAllBodiesToCpu();
				b4_RigidBodyData* bodies = const_cast<b4_RigidBodyData*>(m_np->getBodiesCpu());
				for (const auto& rm : m_reducedInstances) rm.step(bodies, subDt);
				m_np->writeAllBodiesToGpu();
			}
			else if (m_femSolver && m_femSolver->isValid())
			{
				m_femSolver->solveVelocities(m_np->getBodiesGpu(), subDt, 16);
			}
			m_pipeline->stepSimulation(subDt);
			m_simTime += subDt;
		}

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
		for (size_t i = 0; i < m_surfaces.size(); ++i)
			m_surfaces[i].updateFromBodies(*ctx.scene, bodies, m_firstBodies[i]);

		// Compute total system linear momentum (for ConservationTest / Head-On Collide readout)
		if (m_sceneKind == 3)
		{
			double px = 0, py = 0, pz = 0;
			const int nb = m_pipeline->getNumBodies();
			for (int i = 0; i < nb; ++i)
			{
				if (bodies[i].m_invMass <= 0.f) continue;
				const double m = 1.0 / double(bodies[i].m_invMass);
				px += m * bodies[i].m_linVel.x;
				py += m * bodies[i].m_linVel.y;
				pz += m * bodies[i].m_linVel.z;
			}
			m_momentum = Vec3(float(px), float(py), float(pz));
		}

		if (m_pickUid >= 0 && m_pickBody >= 0 && ctx.solver->showDebugLines)
		{
			const auto& bd = bodies[m_pickBody];
			ctx.scene->drawLine(Vec3(bd.m_pos.x, bd.m_pos.y, bd.m_pos.z), m_pickTarget, Vec3(0.2f, 0.95f, 0.45f), 3.f);
		}

		static const char* kSceneNames[5] = {"Torus Benchmark", "Springboard", "Friction Slope", "Head-On Collide",
											 "Mode Visualizer"};
		static const char* kSolverNames[3] = {"Reduced Modal", "Corotated FEM", "Neo-Hookean FEM"};
		char buf[192];
		std::snprintf(buf, sizeof(buf), "%s (%s, %zu objs) | t=%.2fs", kSceneNames[m_sceneKind],
					  kSolverNames[m_solverKind], m_surfaces.size(), m_simTime);
		ctx.statusText = buf;
		ctx.bodyCount = m_pipeline->getNumBodies();
	}

	void drawOverlay(ExampleContext& ctx) override
	{
		if (!m_waitingForAssets) return;
		drawAssetDownloadCard(ctx, m_assetFetcher, "Reduced Deformables",
							  "Bullet 3 tetrahedral meshes & precomputed eigenmodes (~0.6 MB)", [&]() {
								  if (!m_pendingReq.empty())
									  m_assetFetcher.startDownload(m_pendingReq, false, ctx.dataDir, ctx.assetsDir,
																   false);
							  });
	}

	void drawGui(ExampleContext& ctx) override
	{
		if (m_waitingForAssets)
		{
			drawAssetDownloadSidebar(ctx, m_assetFetcher, [&]() {
				if (!m_pendingReq.empty())
					m_assetFetcher.startDownload(m_pendingReq, false, ctx.dataDir, ctx.assetsDir, false);
			});
			return;
		}
		ImGui::Spacing();
		ImGui::Separator();
		if (m_sceneKind == 4)
		{
			ImGui::SliderFloat("Mode Amplitude", &m_visAmplitude, 0.1f, 3.0f, "%.2f");
			ImGui::Text("Mesh: %d nodes, %d tets, %d modes", m_model.mesh.numNodes(), m_model.mesh.numTets(),
						m_model.numModes);
		}
		else
		{
			ImGui::Text("Deformable bodies: %zu (%d nodes each)", m_surfaces.size(), m_model.mesh.numNodes());
			if (m_sceneKind == 2)
			{
				const float deg = 30.f * std::clamp((m_simTime - 2.0f) / 6.0f, 0.f, 1.f);
				ImGui::Text("Ramp tilt angle: %.1f deg", deg);
			}
			else if (m_sceneKind == 3)
			{
				ImGui::Text("Total momentum P = (%+.2f, %+.2f, %+.2f)", m_momentum.x, m_momentum.y, m_momentum.z);
			}
			ImGui::TextDisabled("Right-drag any deformable body to pull it.");
		}
	}

	void teardown(ExampleContext& ctx) override
	{
		m_assetFetcher.cancel();
		cleanup();
		RigidBodySample::teardown(ctx);
	}

	bool onPick(ExampleContext&, Vec3 ro, Vec3 rd, float& hitDist) override
	{
		if (!m_pipeline || m_sceneKind == 4) return false;
		cudaStreamSynchronize(m_stream);
		m_np->readbackAllBodiesToCpu();
		const b4_RigidBodyData* bodies = m_np->getBodiesCpu();
		const float invD = 1.f / std::max(1e-8f, std::sqrt(rd.x * rd.x + rd.y * rd.y + rd.z * rd.z));
		const def::V3 dir{rd.x * invD, rd.y * invD, rd.z * invD};
		const def::V3 orig{ro.x, ro.y, ro.z};
		int best = -1;
		float bestDist = 1e9f;
		const int nb = m_pipeline->getNumBodies();
		for (int i = 0; i < nb; ++i)
		{
			if (bodies[i].m_invMass <= 0.f) continue;
			const def::V3 v = def::V3{bodies[i].m_pos.x, bodies[i].m_pos.y, bodies[i].m_pos.z} - orig;
			const float along = def::dot(v, dir);
			if (along <= 0.2f || along > 80.f) continue;
			if (def::length(def::cross(v, dir)) < 0.35f && along < bestDist)
			{
				bestDist = along;
				best = i;
			}
		}
		if (best < 0) return false;
		m_pickTarget = Vec3(ro.x + dir.x * bestDist, ro.y + dir.y * bestDist, ro.z + dir.z * bestDist);
		const auto& gb = bodies[m_groundBody];
		const float pivA[3] = {0, 0, 0};
		const float pivB[3] = {m_pickTarget.x - gb.m_pos.x, m_pickTarget.y - gb.m_pos.y, m_pickTarget.z - gb.m_pos.z};
		m_pickUid = m_pipeline->createPoint2PointConstraint(best, m_groundBody, pivA, pivB, 1e30f);
		m_pipeline->setPointJointSpring(m_pickUid, 250.f, 18.f);
		m_pickBody = best;
		hitDist = bestDist;
		return true;
	}

	void onDrag(ExampleContext&, Vec3 ro, Vec3 rd, float hitDist) override
	{
		if (!m_pipeline || m_pickUid < 0) return;
		const float invD = 1.f / std::max(1e-8f, std::sqrt(rd.x * rd.x + rd.y * rd.y + rd.z * rd.z));
		m_pickTarget = Vec3(ro.x + rd.x * invD * hitDist, ro.y + rd.y * invD * hitDist, ro.z + rd.z * invD * hitDist);
		const auto& gb = m_np->getBodiesCpu()[m_groundBody];
		const float pivB[3] = {m_pickTarget.x - gb.m_pos.x, m_pickTarget.y - gb.m_pos.y, m_pickTarget.z - gb.m_pos.z};
		m_pipeline->setConstraintPivotB(m_pickUid, pivB);
	}

	void onRelease(ExampleContext&) override
	{
		if (m_pipeline && m_pickUid >= 0) m_pipeline->removeConstraintByUid(m_pickUid);
		m_pickUid = -1;
		m_pickBody = -1;
	}

	const char* helpText() const override
	{
		return "Bullet 3 ReducedDeformableDemo suite: 3x3 Torus Grid Benchmark (Reduced vs Full FEM), Springboard, "
			   "Friction Slope, Head-On Collide, and Eigenmode Visualizer.";
	}

private:
	void cleanup()
	{
		m_femSolver.reset();
		m_femMesh.reset();
		m_surfaces.clear();
		m_firstBodies.clear();
		m_reducedInstances.clear();
	}

	def::ReducedModalModel m_model;
	bool m_loadedBullet3Model = false;
	bool m_waitingForAssets = false;
	std::vector<std::string> m_pendingReq;
	AssetFetcher m_assetFetcher;
	std::unique_ptr<b4_DeformableMesh> m_femMesh;
	std::unique_ptr<b4_GpuDeformableSolverCUDA> m_femSolver;
	std::vector<def::DynamicSurfaceMesh> m_surfaces;
	std::vector<int> m_firstBodies;
	std::vector<def::ReducedModalInstance> m_reducedInstances;

	int m_sceneKind = 0;
	int m_solverKind = 0;
	int m_numModes = 20;
	int m_visMeshKind = 0;
	float m_stiffMult = 1.0f;
	float m_visAmplitude = 1.0f;
	float m_simTime = 0.f;
	float m_accumDt = 0.f;

	int m_tiltBody = -1;
	int m_tiltInst = -1;
	Vec3 m_momentum{};
	int m_pickBody = -1;
	int m_pickUid = -1;
	Vec3 m_pickTarget{};
};

}  // namespace

void registerReducedDeformablesSample()
{
	ExampleRegistry::global().add(
		"Deformables", "Reduced Deformables",
		"Bullet 3 ReducedDeformableDemo suite: Torus Benchmark (Modal vs FEM), Springboard, Friction Slope, Collide, Mode Visualizer",
		[]() -> std::unique_ptr<Example> { return std::make_unique<ReducedDeformablesSample>(); });
}

}  // namespace b4
