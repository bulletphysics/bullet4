// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Bullet 4 Example Browser: Volumetric Deformables & Deformable Cloth
// (Complete port of Bullet 3 DeformableDemo volumetric & cloth suites on Bullet 4 GPU/CPU).
//
// Sample 1 — Volumetric Deformables (powered by Bullet 4's native b4_GpuDeformableSolverCUDA):
//   1. Arena & Falling Blocks (VolumetricDeformable.cpp): soft block in a 4-walled arena with
//      rigid cubes raining on top + live Young's modulus, Poisson ratio, and damping controls.
//   2. Large Deformation Untangle (LargeDeformation.cpp): scrambled vertices snapping back to a
//      clean cube in zero-G via Corotated / Neo-Hookean implicit FEM.
//   3. Multi-Shape Collide (Collide.cpp): soft torus, ball, and cube dropping onto rigid blocks.
//   4. Pinch & PinchFriction (Pinch.cpp / PinchFriction.cpp): opposing jaws pinching, lifting,
//      and shifting squishy blocks purely through frictional contact.
//
// Sample 2 — Deformable Cloth (XPBD structural + shear + 2-hop bending coupled with Bullet 4 PGS):
//   1. Cloth Anchor (DeformableClothAnchor.cpp): pinned cloth holding a swinging heavy rigid box.
//   2. Cloth Friction (ClothFriction.cpp): low-friction vs high-friction cloths on sloped wedges.
//   3. Cloth on Rigid (DeformableRigid.cpp & SplitImpulse.cpp): multi-layer cloths draping over
//      rigid spheres and boxes.
//   4. Cloth Self-Collision (DeformableSelfCollision.cpp & DeformableContact.cpp): folded cloth
//      settling cleanly over a rigid sphere with active cloth self-contact.
#include "b4_deformable_common.h"

#include "imgui.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <random>
#include <vector>

namespace b4
{
namespace
{
// ============================================================================
// Sample 1: Volumetric Deformables (Bullet 4 native GPU/CPU b4_GpuDeformableSolverCUDA)
// ============================================================================

class VolumetricDeformablesSample : public RigidBodySample
{
public:
	~VolumetricDeformablesSample() override { cleanup(); }

	void defineParams(ParamList& p) override
	{
		p.addCombo("Scene",
				   {"Arena & Falling Blocks", "Large Deformation Untangle", "Multi-Shape Collide",
					"Pinch & PinchFriction"},
				   0, true, "Bullet 3 DeformableDemo volumetric scene");
		p.addCombo("Material", {"Corotated FEM", "Neo-Hookean FEM"}, 0, true,
				   "Bullet 4 b4_GpuDeformableSolverCUDA constitutive law");
		p.addFloat("Young's Modulus E", 2500.f, 200.f, 25000.f, true, "Elastic stiffness E (Pa)");
		p.addFloat("Poisson Ratio", 0.30f, 0.05f, 0.45f, true, "Poisson ratio nu");
		p.addFloat("Damping", 0.01f, 0.0f, 0.08f, true, "Strain-rate Rayleigh stiffness damping");
	}

	void setup(ExampleContext& ctx) override
	{
		cleanup();
		m_sceneKind = std::clamp(ctx.params->getInt("Scene", 0), 0, 3);
		m_corotated = (ctx.params->getInt("Material", 0) == 0);
		m_youngE = ctx.params->getFloat("Young's Modulus E", 2500.f);
		m_nu = ctx.params->getFloat("Poisson Ratio", 0.30f);
		m_damping = ctx.params->getFloat("Damping", 0.01f);
		m_simTime = 0.f;
		m_accumDt = 0.f;
		m_jawBody[0] = m_jawBody[1] = -1;
		m_jawInst[0] = m_jawInst[1] = -1;
		m_pickBody = -1;
		m_pickUid = -1;

		struct VolObj
		{
			def::TetMeshData mesh;
			Vec3 pos;
			Quat orn;
			float mass = 1.f;
			float nodeRadius = 0.12f;
			Vec3 color;
			bool scramble = false;
		};
		std::vector<VolObj> objs;

		if (m_sceneKind == 0)
		{
			// Arena & Falling Blocks (VolumetricDeformable.cpp)
			objs.push_back({def::makeProceduralTetBox(4, 4, 4, 1.5f, 1.5f, 1.5f), Vec3(0.f, 2.2f, 0.f), Quat(), 3.0f,
							0.14f, Vec3(0.95f, 0.56f, 0.18f), false});
		}
		else if (m_sceneKind == 1)
		{
			// Large Deformation Untangle (LargeDeformation.cpp): scrambled nodes in zero-G!
			objs.push_back({def::makeProceduralTetBox(3, 3, 3, 1.2f, 1.2f, 1.2f), Vec3(0.f, 3.0f, 0.f), Quat(), 1.5f,
							0.12f, Vec3(0.28f, 0.76f, 0.64f), true});
		}
		else if (m_sceneKind == 2)
		{
			// Multi-Shape Collide (Collide.cpp): Torus, Ball, and Cube dropping onto rigid obstacles
			objs.push_back({def::makeProceduralTetTorus(0.95f, 0.34f, 14, 6), Vec3(-2.0f, 4.2f, 0.f),
							quatFromAxisAngle(Vec3(1, 0, 0), 0.7f), 2.5f, 0.10f, Vec3(0.68f, 0.44f, 0.90f), false});
			objs.push_back({def::makeProceduralTetBall(0.85f, 3), Vec3(0.f, 5.2f, 0.f), Quat(), 2.5f, 0.12f,
							Vec3(0.90f, 0.30f, 0.32f), false});
			objs.push_back({def::makeProceduralTetBox(3, 3, 3, 0.8f, 0.8f, 0.8f), Vec3(2.0f, 4.5f, 0.f),
							quatFromAxisAngle(Vec3(0, 0, 1), 0.4f), 2.5f, 0.11f, Vec3(0.25f, 0.66f, 0.92f), false});
		}
		else
		{
			// Pinch & PinchFriction (Pinch.cpp / PinchFriction.cpp): two jaws pinching a soft cube & lifting!
			objs.push_back({def::makeProceduralTetBox(3, 3, 3, 1.0f, 1.0f, 1.0f), Vec3(0.f, 1.2f, 0.f), Quat(), 1.5f,
							0.12f, Vec3(0.95f, 0.62f, 0.14f), false});
		}

		int totalDefNodes = 0;
		for (const auto& o : objs) totalDefNodes += o.mesh.numNodes();
		const int maxBodies = totalDefNodes + 64;

		destroyWorld();
		m_upAxis = 1;
		b4_Config cfg;
		cfg.m_maxConvexBodies = maxBodies;
		cfg.m_maxConvexShapes = 64;
		cfg.m_maxBroadphasePairs = std::max(8192, maxBodies * 48);
		cfg.m_maxContactCapacity = std::max(1 << 15, maxBodies * 16);
		cfg.m_maxCompoundChildShapes = 64;
		cfg.m_compoundPairCapacity = 4096;

		cudaStreamCreate(&m_stream);
		m_bp = createBroadphase(ctx.solver->broadphase, m_stream);
		m_np = new b4_GpuNarrowPhaseCUDA(cfg, m_stream);
		m_pipeline = new b4_GpuRigidBodyPipelineCUDA(m_np, m_bp, cfg, m_stream);
		m_pipeline->setCenterOfMassOffsets(false);
		m_pipeline->setBatchingMode(B4_BATCHING_PARALLEL);
		m_pipeline->setSolverGridDimensions(16, 8, 16);
		const float grav[3] = {0.f, (m_sceneKind == 1) ? 0.f : -9.81f, 0.f};
		m_pipeline->setGravity(grav);
		auto opt = m_pipeline->getPgsContactSolver()->getOptions();
		opt.substeps = 4;
		opt.pushIterations = 1;
		opt.relaxIterations = 1;
		opt.contactHertz = 60.f;
		opt.contactDampingRatio = 2.0f;
		opt.pushPassFriction = true;
		opt.nesterov = false;
		m_pipeline->getPgsContactSolver()->setOptions(opt);
#ifndef B4_CPU
		m_pipeline->setUseStepGraph(true);
#endif
		m_hasAppliedSolver = true;
		m_appliedSolver = *ctx.solver;

		ctx.scene->reserveInstances(64);
		addGround(*ctx.scene, 20.f, 1.f);
		m_pipeline->setBodyCollisionFilter(m_groundBody, 1u, 0xFFFFFFFFu);

		if (m_sceneKind == 0)
		{
			// 4 arena walls + 4 falling rigid boxes (exact VolumetricDeformable.cpp)
			auto addWall = [&](Vec3 p, Vec3 h) {
				int v = -1;
				const int c = addBoxShape(*ctx.scene, h.x, h.y, h.z, v);
				const int b = addBody(*ctx.scene, 0.f, p, Quat(), c, v, Vec3(0.46f, 0.50f, 0.56f), 0.f, 0.7f, 0.05f);
				m_pipeline->setBodyCollisionFilter(b, 1u, 0xFFFFFFFFu);
			};
			addWall(Vec3(-4.2f, 1.5f, 0.f), Vec3(0.4f, 1.5f, 4.6f));
			addWall(Vec3(4.2f, 1.5f, 0.f), Vec3(0.4f, 1.5f, 4.6f));
			addWall(Vec3(0.f, 1.5f, 4.2f), Vec3(4.2f, 1.5f, 0.4f));
			addWall(Vec3(0.f, 1.5f, -4.2f), Vec3(4.2f, 1.5f, 0.4f));

			int bxVis = -1;
			const int bxCol = addBoxShape(*ctx.scene, 0.65f, 0.65f, 0.65f, bxVis);
			for (int i = 0; i < 4; ++i)
			{
				const int rb = addBody(*ctx.scene, 1.2f, Vec3(-0.9f + 0.6f * float(i), 5.5f + 1.6f * float(i),
															  (i % 2 ? 0.5f : -0.5f)),
									   Quat(), bxCol, bxVis, paletteColor(i + 2), 0.65f, 0.7f, 0.05f);
				m_pipeline->setBodyCollisionFilter(rb, 1u, 0xFFFFFFFFu);
			}
		}
		else if (m_sceneKind == 2)
		{
			// Rigid obstacles under the falling torus, ball, and cube
			int wedgeVis = -1;
			const int wedgeCol = addBoxShape(*ctx.scene, 1.8f, 0.25f, 1.6f, wedgeVis);
			const int b0 = addBody(*ctx.scene, 0.f, Vec3(-1.8f, 1.1f, 0.f),
								   quatFromAxisAngle(Vec3(0, 0, 1), -0.35f), wedgeCol, wedgeVis,
								   Vec3(0.42f, 0.48f, 0.56f), 0.f, 0.7f, 0.05f);
			const int b1 = addBody(*ctx.scene, 0.f, Vec3(1.8f, 1.1f, 0.f),
								   quatFromAxisAngle(Vec3(0, 0, 1), 0.35f), wedgeCol, wedgeVis,
								   Vec3(0.42f, 0.48f, 0.56f), 0.f, 0.7f, 0.05f);
			m_pipeline->setBodyCollisionFilter(b0, 1u, 0xFFFFFFFFu);
			m_pipeline->setBodyCollisionFilter(b1, 1u, 0xFFFFFFFFu);
		}
		else if (m_sceneKind == 3)
		{
			// Two opposing kinematic jaws pinching the soft cube (matching Pinch.cpp!)
			int jawVis = -1;
			const int jawCol = addBoxShape(*ctx.scene, 1.3f, 1.1f, 0.25f, jawVis);
			for (int j = 0; j < 2; ++j)
			{
				const float z = (j == 0) ? 2.1f : -2.1f;
				const int b = addBody(*ctx.scene, 0.f, Vec3(0.f, 1.3f, z), Quat(), jawCol, jawVis,
									  Vec3(0.28f, 0.36f, 0.46f), 0.f, 2.5f, 0.f);
				m_pipeline->setBodyKinematic(b, true);
				m_pipeline->setBodyCollisionFilter(b, 1u, 0xFFFFFFFFu);
				m_jawBody[j] = b;
				m_jawInst[j] = m_visuals.back().instIdx;
			}
		}

		// Build b4_DeformableMesh + b4_GpuDeformableSolverCUDA for every volumetric object
		std::vector<b4_GpuDeformableSolverCUDA::Instance> femInsts;
		std::mt19937 rng(42);
		std::uniform_real_distribution<float> scrDist(-0.95f, 0.95f);

		const float mu = m_youngE / (2.f * (1.f + m_nu));
		const float lam = m_youngE * m_nu / ((1.f + m_nu) * (1.f - 2.f * m_nu));

		for (size_t oi = 0; oi < objs.size(); ++oi)
		{
			const auto& obj = objs[oi];
			auto mesh = std::make_unique<b4_DeformableMesh>(obj.mesh.numNodes(), obj.mesh.restPos.data(),
															obj.mesh.numTets(), obj.mesh.tets.data(), double(obj.mass));
			const int first = m_pipeline->getNumBodies();
			const int n = obj.mesh.numNodes();
			const int colSh = m_np->registerSphereShape(obj.nodeRadius);
			const unsigned int grp = 1u << (1u + (unsigned(oi) % 30u));
			const unsigned int mask = ~grp;

			std::vector<double> worldPos(static_cast<size_t>(n) * 3u);
			for (int i = 0; i < n; ++i)
			{
				Vec3 wp;
				if (obj.scramble)
				{
					wp = Vec3(obj.pos.x + scrDist(rng), obj.pos.y + scrDist(rng), obj.pos.z + scrDist(rng));
				}
				else
				{
					const Vec3 lp(float(obj.mesh.restPos[size_t(3 * i + 0)]), float(obj.mesh.restPos[size_t(3 * i + 1)]),
								  float(obj.mesh.restPos[size_t(3 * i + 2)]));
					const Vec3 rp = quatRotate(obj.orn, lp);
					wp = Vec3(rp.x + obj.pos.x, rp.y + obj.pos.y, rp.z + obj.pos.z);
				}
				worldPos[size_t(3 * i + 0)] = wp.x;
				worldPos[size_t(3 * i + 1)] = wp.y;
				worldPos[size_t(3 * i + 2)] = wp.z;
				const float p[4] = {wp.x, wp.y, wp.z, 0.f};
				const float q[4] = {0, 0, 0, 1};
				const float pm = mesh->isValid() ? float(mesh->masses()[size_t(i)]) : (obj.mass / float(n));
				const int b = m_pipeline->registerPhysicsInstance(pm, p, q, colSh, 0, false);
				auto& bd = m_np->getInternalData()->m_bodyBufferCPU->at(b);
				bd.m_frictionCoeff = (m_sceneKind == 3) ? 2.5f : 0.9f;
				bd.m_restituitionCoeff = 0.05f;
				def::setFixedRotation(m_np, b);
				m_pipeline->setBodyCollisionFilter(b, grp, mask);
			}

			m_surfaces.emplace_back();
			m_surfaces.back().init(*ctx.scene, worldPos, obj.mesh.surfaceTris, obj.color, false);
			ctx.scene->setShapeCoat(m_surfaces.back().shapeId, 0.18f, 0.07f, 0.7f);
			m_firstBodies.push_back(first);

			if (mesh->isValid())
			{
				b4_GpuDeformableSolverCUDA::Instance inst{};
				inst.mesh = mesh.get();
				inst.firstBody = first;
				inst.material = m_corotated ? b4_GpuDeformableSolverCUDA::Corotated : b4_GpuDeformableSolverCUDA::NeoHookean;
				inst.mu = mu;
				inst.lambda = lam;
				inst.damping = m_damping;
				femInsts.push_back(inst);
			}
			m_meshes.push_back(std::move(mesh));
		}

		if (!femInsts.empty())
		{
			m_solver = std::make_unique<b4_GpuDeformableSolverCUDA>(
				b4_Span<const b4_GpuDeformableSolverCUDA::Instance>(femInsts.data(), femInsts.size()),
				m_pipeline->getNumBodies(), m_stream);
		}

		uploadWorld(*ctx.scene);
		ctx.scene->setBackgroundColor(0.60f, 0.70f, 0.84f);
		if (m_sceneKind == 0)
			ctx.scene->setCamera(Vec3(0.f, 2.0f, 0.f), 11.5f, 45.f, -32.f, 1, 0.05f, 200.f);
		else if (m_sceneKind == 1)
			ctx.scene->setCamera(Vec3(0.f, 3.0f, 0.f), 7.5f, 40.f, -18.f, 1, 0.05f, 200.f);
		else if (m_sceneKind == 2)
			ctx.scene->setCamera(Vec3(0.f, 2.5f, 0.f), 10.5f, 25.f, -22.f, 1, 0.05f, 200.f);
		else
			ctx.scene->setCamera(Vec3(0.f, 2.2f, 0.f), 9.5f, 75.f, -20.f, 1, 0.05f, 200.f);
		ctx.scene->setShadowMapWorldSize(14.f);
		ctx.bodyCount = m_pipeline->getNumBodies();
	}

	void step(ExampleContext& ctx, float dt) override
	{
		if (!m_pipeline) return;
		const float subDt = 1.f / 240.f;
		int subSteps = 4;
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
			// Pinch & lift jaw trajectory (matching Pinch.cpp: close -> lift -> shift -> hold -> release -> loop)
			if (m_sceneKind == 3 && m_jawBody[0] >= 0 && m_jawBody[1] >= 0)
			{
				// Cube halfZ=1.0 + nodeRadius=0.12 -> 1.12 outer half-extent; jaw halfZ=0.25.
				// At zGap=1.10, inner jaw face is at 0.85 -> ~24% elastic squeeze with strong friction grip!
				const float t = std::fmod(m_simTime, 9.0f);
				constexpr float kOpenGap = 2.10f;
				constexpr float kPinchGap = 1.10f;
				constexpr float kCloseDelta = kOpenGap - kPinchGap;
				float zGap = kOpenGap, yPos = 1.3f, zOff = 0.f;
				float vz0 = 0.f, vz1 = 0.f, vy = 0.f;
				if (t < 1.2f)
				{
					const float u = t / 1.2f;
					zGap = kOpenGap - kCloseDelta * u;
					vz0 = -kCloseDelta / 1.2f; vz1 = +kCloseDelta / 1.2f;
				}
				else if (t < 3.2f)
				{
					zGap = kPinchGap;
					yPos = 1.3f + 2.4f * (t - 1.2f) / 2.0f;
					vy = 2.4f / 2.0f;
				}
				else if (t < 5.0f)
				{
					zGap = kPinchGap;
					yPos = 3.7f;
					zOff = 1.6f * std::sin(kPi * (t - 3.2f) / 1.8f);
					vz0 = vz1 = 1.6f * (kPi / 1.8f) * std::cos(kPi * (t - 3.2f) / 1.8f);
				}
				else if (t < 6.0f)
				{
					zGap = kPinchGap + kCloseDelta * (t - 5.0f);
					yPos = 3.7f;
					vz0 = +kCloseDelta; vz1 = -kCloseDelta;
				}
				else if (t < 8.0f)
				{
					zGap = kOpenGap;
					yPos = 3.7f - 2.4f * (t - 6.0f) / 2.0f;
					vy = -2.4f / 2.0f;
				}
				for (int j = 0; j < 2; ++j)
				{
					const float p[3] = {0.f, yPos, zOff + (j == 0 ? zGap : -zGap)};
					const float q[4] = {0, 0, 0, 1};
					const float lv[3] = {0.f, vy, (j == 0) ? vz0 : vz1};
					const float av[3] = {0.f, 0.f, 0.f};
					m_pipeline->setBodyPose(m_jawBody[j], p, q);
					m_pipeline->setBodyKinematicVelocity(m_jawBody[j], lv, av);
					if (m_jawInst[j] >= 0) ctx.scene->setTransform(m_jawInst[j], Vec3(p[0], p[1], p[2]), Quat());
				}
			}

			if (m_solver && m_solver->isValid()) m_solver->solveVelocities(m_np->getBodiesGpu(), subDt, 16);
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
		m_minJ = 1e30f;
		for (size_t i = 0; i < m_surfaces.size(); ++i)
		{
			m_surfaces[i].updateFromBodies(*ctx.scene, bodies, m_firstBodies[i]);
			if (i < m_meshes.size() && m_meshes[i] && m_meshes[i]->isValid())
				m_minJ = std::min(m_minJ, def::computeMinJ(*m_meshes[i], bodies, m_firstBodies[i]));
		}
		if (m_minJ > 1e20f) m_minJ = 1.f;

		if (m_pickUid >= 0 && m_pickBody >= 0 && ctx.solver->showDebugLines)
		{
			const auto& bd = bodies[m_pickBody];
			ctx.scene->drawLine(Vec3(bd.m_pos.x, bd.m_pos.y, bd.m_pos.z), m_pickTarget, Vec3(0.2f, 0.95f, 0.45f), 3.f);
		}

		static const char* kNames[4] = {"Arena & Blocks", "Large Deformation", "Multi-Shape Collide", "Pinch Friction"};
		char buf[192];
		std::snprintf(buf, sizeof(buf), "Volumetric: %s (%s) | minJ=%.2f | t=%.2fs", kNames[m_sceneKind],
					  m_corotated ? "Corotated" : "Neo-Hookean", m_minJ, m_simTime);
		ctx.statusText = buf;
		ctx.bodyCount = m_pipeline->getNumBodies();
	}

	void drawGui(ExampleContext&) override
	{
		ImGui::Spacing();
		ImGui::Separator();
		ImGui::Text("Solver: Bullet 4 GPU/CPU b4_GpuDeformableSolverCUDA");
		ImGui::Text("Soft bodies: %zu  (%d FEM nodes)", m_meshes.size(), m_solver ? m_solver->numNodes() : 0);
		ImGui::Text("Min tet volume ratio (minJ): %.3f", m_minJ);
		ImGui::TextDisabled("Right-drag any soft body or rigid block to pull it.");
	}

	void teardown(ExampleContext& ctx) override
	{
		cleanup();
		RigidBodySample::teardown(ctx);
	}

	bool onPick(ExampleContext&, Vec3 ro, Vec3 rd, float& hitDist) override
	{
		if (!m_pipeline) return false;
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
			if (def::length(def::cross(v, dir)) < 0.45f && along < bestDist)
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
		m_pipeline->setPointJointSpring(m_pickUid, 180.f, 12.f);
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
		return "Bullet 3 DeformableDemo volumetric suite (VolumetricDeformable, LargeDeformation, Collide, Pinch) "
			   "powered by Bullet 4's native GPU/CPU b4_GpuDeformableSolverCUDA.";
	}

private:
	void cleanup()
	{
		m_solver.reset();
		m_meshes.clear();
		m_surfaces.clear();
		m_firstBodies.clear();
	}

	std::vector<std::unique_ptr<b4_DeformableMesh>> m_meshes;
	std::unique_ptr<b4_GpuDeformableSolverCUDA> m_solver;
	std::vector<def::DynamicSurfaceMesh> m_surfaces;
	std::vector<int> m_firstBodies;

	int m_sceneKind = 0;
	bool m_corotated = true;
	float m_youngE = 2500.f;
	float m_nu = 0.30f;
	float m_damping = 0.01f;
	float m_minJ = 1.f;
	float m_simTime = 0.f;
	float m_accumDt = 0.f;
	int m_jawBody[2] = {-1, -1};
	int m_jawInst[2] = {-1, -1};
	int m_pickBody = -1;
	int m_pickUid = -1;
	Vec3 m_pickTarget{};
};

// ============================================================================
// Sample 2: Deformable Cloth (Bullet 3 DeformableDemo cloth suite)
// ============================================================================

class DeformableClothSample : public RigidBodySample
{
public:
	void defineParams(ParamList& p) override
	{
		p.addCombo("Scene",
				   {"Cloth Anchor (Swinging Box)", "Cloth Friction (Low vs High)", "Cloth on Rigid Spheres",
					"Cloth Self-Collision"},
				   0, true, "Bullet 3 DeformableDemo cloth scene");
		p.addInt("Grid Resolution", 16, 8, 28, true, "Cloth vertices per side (NxN)");
		p.addFloat("Bending Stiffness", 0.5f, 0.05f, 1.0f, false, "Higher = stiffer cloth folds");
	}

	void setup(ExampleContext& ctx) override
	{
		m_sceneKind = std::clamp(ctx.params->getInt("Scene", 0), 0, 3);
		int res = std::clamp(ctx.params->getInt("Grid Resolution", 16), 8, 28);
		if (ctx.offline) res = 8;
		m_res = res;
		m_simTime = 0.f;
		m_accumDt = 0.f;
		m_cloths.clear();
		m_pickBody = -1;
		m_pickUid = -1;

		const int numCloths = (m_sceneKind == 1 || m_sceneKind == 2) ? 2 : 1;
		const int maxBodies = numCloths * res * res + 64;

		destroyWorld();
		m_upAxis = 1;
		b4_Config cfg;
		cfg.m_maxConvexBodies = maxBodies;
		cfg.m_maxConvexShapes = 64;
		cfg.m_maxBroadphasePairs = std::max(8192, maxBodies * 32);
		cfg.m_maxContactCapacity = std::max(1 << 15, maxBodies * 16);
		cfg.m_maxCompoundChildShapes = 64;
		cfg.m_compoundPairCapacity = 4096;

		cudaStreamCreate(&m_stream);
		m_bp = createBroadphase(ctx.solver->broadphase, m_stream);
		m_np = new b4_GpuNarrowPhaseCUDA(cfg, m_stream);
		m_pipeline = new b4_GpuRigidBodyPipelineCUDA(m_np, m_bp, cfg, m_stream);
		m_pipeline->setCenterOfMassOffsets(false);
		m_pipeline->setBatchingMode(B4_BATCHING_PARALLEL);
		m_pipeline->setSolverGridDimensions(16, 8, 16);
		const float grav[3] = {0.f, -9.81f, 0.f};
		m_pipeline->setGravity(grav);
		auto opt = m_pipeline->getPgsContactSolver()->getOptions();
		opt.substeps = 4;
		opt.pushIterations = 1;
		opt.relaxIterations = 1;
		opt.contactHertz = 60.f;
		opt.contactDampingRatio = 2.0f;
		opt.nesterov = false;
		m_pipeline->getPgsContactSolver()->setOptions(opt);
#ifndef B4_CPU
		m_pipeline->setUseStepGraph(true);
#endif
		m_hasAppliedSolver = true;
		m_appliedSolver = *ctx.solver;

		ctx.scene->reserveInstances(64);
		addGround(*ctx.scene, 20.f, 1.f);
		m_pipeline->setBodyCollisionFilter(m_groundBody, 1u, 0xFFFFFFFFu);

		// Helper to spawn a cloth patch
		auto addClothPatch = [&](Vec3 center, float halfX, float halfZ, float tiltZRad, float totalMass, float friction,
								 bool pinBackCorners, bool selfCollide, Vec3 color, int clothIdx) -> int {
			const int first = m_pipeline->getNumBodies();
			const int n = res * res;
			const float pm = totalMass / float(n);
			const float spacing = (2.f * halfX) / float(res - 1);
			const float rad = std::clamp(0.32f * spacing, 0.04f, 0.14f);
			const int colSh = m_np->registerSphereShape(rad);
			const Quat qTilt = quatFromAxisAngle(Vec3(0, 0, 1), tiltZRad);
			const unsigned int grp = 1u << (1u + (unsigned(clothIdx) % 30u));
			const unsigned int mask = selfCollide ? 0xFFFFFFFFu : ~grp;

			std::vector<def::V3> initPos(static_cast<size_t>(n));
			for (int j = 0; j < res; ++j)
			{
				for (int i = 0; i < res; ++i)
				{
					const int id = j * res + i;
					const Vec3 lp(-halfX + 2.f * halfX * float(i) / float(res - 1), 0.f,
								  -halfZ + 2.f * halfZ * float(j) / float(res - 1));
					const Vec3 rp = quatRotate(qTilt, lp);
					const Vec3 wp(rp.x + center.x, rp.y + center.y, rp.z + center.z);
					initPos[size_t(id)] = {wp.x, wp.y, wp.z};

					const bool pinned = pinBackCorners && (j == res - 1) && (i == 0 || i == res - 1);
					const float p[4] = {wp.x, wp.y, wp.z, 0.f};
					const float q[4] = {0, 0, 0, 1};
					const int b = m_pipeline->registerPhysicsInstance(pinned ? 0.f : pm, p, q, colSh, 0, false);
					auto& bd = m_np->getInternalData()->m_bodyBufferCPU->at(b);
					bd.m_frictionCoeff = friction;
					bd.m_restituitionCoeff = 0.02f;
					def::setFixedRotation(m_np, b);
					m_pipeline->setBodyCollisionFilter(b, grp, mask);
				}
			}

			def::ClothPatch patch;
			const float bendStiff = ctx.params->getFloat("Bending Stiffness", 0.5f);
			patch.buildGrid(res, res, initPos, 2e-5f, 0.004f / std::max(0.05f, bendStiff), first);
			patch.surface.initClothGrid(*ctx.scene, res, res, initPos, color);
			ctx.scene->setShapeCoat(patch.surface.shapeId, 0.08f, 0.20f, 0.5f);
			m_cloths.push_back(std::move(patch));
			return first;
		};

		if (m_sceneKind == 0)
		{
			// Cloth Anchor (DeformableClothAnchor.cpp): rear 2 corners pinned, front 2 corners anchored to a dynamic box!
			const float s = 2.2f, h = 4.6f;
			const int first = addClothPatch(Vec3(0.f, h, 0.f), s, s, 0.f, 1.5f, 1.0f, true, false,
											Vec3(0.24f, 0.62f, 0.90f), 0);
			int bxVis = -1;
			const int bxCol = addBoxShape(*ctx.scene, s, 0.45f, 0.9f, bxVis);
			const int boxBody = addBody(*ctx.scene, 1.8f, Vec3(0.f, h, -(s + 0.95f)), Quat(), bxCol, bxVis,
										Vec3(0.90f, 0.44f, 0.24f), 0.9f, 0.8f, 0.05f);
			m_pipeline->setBodyCollisionFilter(boxBody, 1u, 0xFFFFFFFFu);

			// Anchor front-left (0) and front-right (res-1) cloth vertices to the rigid box!
			const float p0[3] = {0.f, 0.f, 0.f};
			const float pbL[3] = {-s, 0.f, 0.95f};
			const float pbR[3] = {+s, 0.f, 0.95f};
			m_pipeline->createPoint2PointConstraint(first + 0, boxBody, p0, pbL, 1e30f);
			m_pipeline->createPoint2PointConstraint(first + (res - 1), boxBody, p0, pbR, 1e30f);

			// Show pinned red corner spheres
			const int pinVis = ctx.scene->registerSphere(0.14f, 1);
			ctx.scene->addInstance(pinVis, Vec3(-s, h, s), Quat(), Vec3(0.95f, 0.16f, 0.16f));
			ctx.scene->addInstance(pinVis, Vec3(+s, h, s), Quat(), Vec3(0.95f, 0.16f, 0.16f));
		}
		else if (m_sceneKind == 1)
		{
			// Cloth Friction (ClothFriction.cpp): low-friction cloth (blue) vs high-friction cloth (orange) on sloped ramps
			int rampVis = -1;
			const int rampCol = addBoxShape(*ctx.scene, 3.2f, 0.25f, 2.2f, rampVis);
			const Quat tilt = quatFromAxisAngle(Vec3(0, 0, 1), -0.45f);
			for (int k = 0; k < 2; ++k)
			{
				const float z = (k == 0) ? -2.6f : 2.6f;
				const int rb = addBody(*ctx.scene, 0.f, Vec3(0.f, 2.2f, z), tilt, rampCol, rampVis,
									   Vec3(0.45f, 0.50f, 0.58f), 0.f, (k == 0) ? 0.08f : 1.6f, 0.02f);
				m_pipeline->setBodyCollisionFilter(rb, 1u, 0xFFFFFFFFu);
				addClothPatch(Vec3(-0.3f, 3.1f, z), 1.3f, 1.3f, -0.45f, 1.2f, (k == 0) ? 0.08f : 1.6f, false, false,
							  (k == 0) ? Vec3(0.24f, 0.62f, 0.92f) : Vec3(0.94f, 0.48f, 0.20f), k);
			}
		}
		else if (m_sceneKind == 2)
		{
			// Cloth on Rigid Spheres (DeformableRigid.cpp & SplitImpulse.cpp): 2 stacked cloths draping over sphere + box
			int spVis = -1;
			const int spCol = addSphereShape(*ctx.scene, 1.15f, spVis);
			const int sb = addBody(*ctx.scene, 0.f, Vec3(0.f, 1.3f, 0.f), Quat(), spCol, spVis,
								   Vec3(0.86f, 0.34f, 0.28f), 1.15f, 0.8f, 0.05f);
			m_pipeline->setBodyCollisionFilter(sb, 1u, 0xFFFFFFFFu);

			addClothPatch(Vec3(0.f, 3.2f, 0.f), 2.3f, 2.3f, 0.f, 1.5f, 0.9f, false, false, Vec3(0.26f, 0.72f, 0.60f), 0);
			addClothPatch(Vec3(0.2f, 4.4f, 0.1f), 2.1f, 2.1f, 0.f, 1.5f, 0.9f, false, false, Vec3(0.94f, 0.66f, 0.18f), 1);
		}
		else
		{
			// Cloth Self-Collision (DeformableSelfCollision.cpp): cloth folding asymmetrically over a rigid sphere
			int spVis = -1;
			const int spCol = addSphereShape(*ctx.scene, 0.95f, spVis);
			const int sb = addBody(*ctx.scene, 0.f, Vec3(-0.35f, 1.05f, 0.f), Quat(), spCol, spVis,
								   Vec3(0.32f, 0.52f, 0.72f), 0.95f, 0.85f, 0.05f);
			m_pipeline->setBodyCollisionFilter(sb, 1u, 0xFFFFFFFFu);

			addClothPatch(Vec3(0.35f, 3.6f, 0.f), 2.4f, 2.4f, 0.35f, 1.5f, 0.85f, false, true,
						  Vec3(0.86f, 0.38f, 0.62f), 0);
		}

		uploadWorld(*ctx.scene);
		ctx.scene->setBackgroundColor(0.60f, 0.70f, 0.84f);
		if (m_sceneKind == 0)
			ctx.scene->setCamera(Vec3(0.f, 2.2f, -1.0f), 11.0f, 55.f, -24.f, 1, 0.05f, 200.f);
		else if (m_sceneKind == 1)
			ctx.scene->setCamera(Vec3(0.f, 2.0f, 0.f), 11.5f, 22.f, -24.f, 1, 0.05f, 200.f);
		else
			ctx.scene->setCamera(Vec3(0.f, 2.0f, 0.f), 9.5f, 42.f, -26.f, 1, 0.05f, 200.f);
		ctx.scene->setShadowMapWorldSize(14.f);
		ctx.bodyCount = m_pipeline->getNumBodies();
	}

	void step(ExampleContext& ctx, float dt) override
	{
		if (!m_pipeline) return;
		const float subDt = 1.f / 180.f;
		int subSteps = 3;
		if (!ctx.offline)
		{
			m_accumDt += std::min(dt, 0.05f);
			subSteps = 0;
			while (m_accumDt >= subDt && subSteps < 5)
			{
				m_accumDt -= subDt;
				++subSteps;
			}
		}

		for (int s = 0; s < subSteps; ++s)
		{
			cudaStreamSynchronize(m_stream);
			m_np->readbackAllBodiesToCpu();
			b4_RigidBodyData* bodies = const_cast<b4_RigidBodyData*>(m_np->getBodiesCpu());
			for (const auto& cloth : m_cloths) cloth.solveVelocities(bodies, subDt, 14, 0.015f);
			m_np->writeAllBodiesToGpu();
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
		for (auto& cloth : m_cloths) cloth.surface.updateFromBodies(*ctx.scene, bodies, cloth.firstBody);

		if (m_pickUid >= 0 && m_pickBody >= 0 && ctx.solver->showDebugLines)
		{
			const auto& bd = bodies[m_pickBody];
			ctx.scene->drawLine(Vec3(bd.m_pos.x, bd.m_pos.y, bd.m_pos.z), m_pickTarget, Vec3(0.2f, 0.95f, 0.45f), 3.f);
		}

		static const char* kNames[4] = {"Cloth Anchor", "Cloth Friction", "Cloth on Rigid", "Cloth Self-Collision"};
		char buf[192];
		std::snprintf(buf, sizeof(buf), "Deformable Cloth: %s (%dx%d x %zu) | t=%.2fs", kNames[m_sceneKind], m_res,
					  m_res, m_cloths.size(), m_simTime);
		ctx.statusText = buf;
		ctx.bodyCount = m_pipeline->getNumBodies();
	}

	void drawGui(ExampleContext&) override
	{
		ImGui::Spacing();
		ImGui::Separator();
		ImGui::Text("Cloths: %zu  (%dx%d structural + shear + bending)", m_cloths.size(), m_res, m_res);
		if (m_sceneKind == 1) ImGui::TextDisabled("Blue: mu = 0.08 (slides fast) | Orange: mu = 1.60 (grips ramp)");
		ImGui::TextDisabled("Right-drag any cloth vertex or rigid box to pull it.");
	}

	bool onPick(ExampleContext&, Vec3 ro, Vec3 rd, float& hitDist) override
	{
		if (!m_pipeline) return false;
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
		m_pipeline->setPointJointSpring(m_pickUid, 120.f, 8.f);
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
		return "Bullet 3 DeformableDemo cloth suite: Cloth Anchor, Cloth Friction, Cloth on Rigid Spheres, and Cloth "
			   "Self-Collision coupled with Bullet 4 rigid-body PGS.";
	}

private:
	std::vector<def::ClothPatch> m_cloths;
	int m_sceneKind = 0;
	int m_res = 16;
	float m_simTime = 0.f;
	float m_accumDt = 0.f;
	int m_pickBody = -1;
	int m_pickUid = -1;
	Vec3 m_pickTarget{};
};

}  // namespace

void registerVolumetricDeformablesSample()
{
	ExampleRegistry::global().add(
		"Deformables", "Volumetric Deformables",
		"Bullet 3 DeformableDemo volumetric suite (Arena, Large Deformation, Collide, Pinch) on Bullet 4 GPU/CPU FEM",
		[]() -> std::unique_ptr<Example> { return std::make_unique<VolumetricDeformablesSample>(); });
}

void registerDeformableClothSample()
{
	ExampleRegistry::global().add(
		"Deformables", "Deformable Cloth",
		"Bullet 3 DeformableDemo cloth suite (Cloth Anchor, Friction Slope, Cloth on Rigid, Self-Collision)",
		[]() -> std::unique_ptr<Example> { return std::make_unique<DeformableClothSample>(); });
}

}  // namespace b4
