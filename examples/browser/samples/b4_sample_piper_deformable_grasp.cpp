// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Bullet 4 Example Browser: Piper Deformable Grasp
// (Ports Bullet 3 GraspDeformable, ReducedMotorGrasp, ReducedGrasp & Pinch using the AgileX Piper 6-DOF robot!).
//
// Full AgileX Piper 6-DOF robot arm + parallel-jaw gripper grasping, lifting, rotating, and placing
// volumetric tetrahedral deformables (Soft Cube, Reduced Modal Cube, Ball, Torus, Banana) and Soft Cloth:
//   - Bullet 4 native GPU/CPU b4_GpuDeformableSolverCUDA (Neo-Hookean / Corotated implicit PCG FEM),
//     Reduced Modal deformable solver (Bullet 3 modes.bin / procedural), and XPBD Cloth.
//   - Smooth live-deforming boundary triangle mesh rendered in both OpenGL 3 and CUDA Path Tracer.
//   - Automated pick-lift-rotate-place state machine + live Manual arm/jaw controls & material sliders.
#include "b4_deformable_common.h"
#include "b4_download_ui.h"
#include "b4_piper_rig.h"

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
constexpr float kSimDt = 1.0f / 480.0f;

inline float smooth01(float u)
{
	u = std::clamp(u, 0.f, 1.f);
	return u * u * (3.f - 2.f * u);
}

class PiperDeformableGraspSample : public RigidBodySample
{
public:
	~PiperDeformableGraspSample() override { cleanupDeformable(); }

	void defineParams(ParamList& p) override
	{
		p.addCombo("Object",
				   {"Soft Cube (FEM)", "Reduced Cube (Modal)", "Soft Ball (FEM)", "Soft Torus (FEM)",
					"Banana (FEM)", "Soft Cloth"},
				   0, true, "Deformable object placed on the table for Piper to grasp");
		p.addCombo("Material Law", {"Neo-Hookean FEM", "Corotated FEM"}, 1, true,
				   "Volumetric tetrahedral elasticity law (for FEM objects)");
		p.addFloat("Young's Modulus (kPa)", 55.0f, 10.0f, 180.0f, true, "Elastic stiffness E in kPa");
		p.addFloat("Grip Force (N)", 2.2f, 0.3f, 12.0f, false, "Jaw closing force limit");
		p.addBool("Auto Pick & Place", true, false, "Continuously run Pick -> Lift -> Swing -> Place cycle");
	}

	void setup(ExampleContext& ctx) override
	{
		cleanupDeformable();
		m_objKind = std::clamp(ctx.params->getInt("Object", 0), 0, 5);
		m_corotated = (ctx.params->getInt("Material Law", 1) == 1);
		m_youngPa = ctx.params->getFloat("Young's Modulus (kPa)", 55.0f) * 1000.0f;
		m_gripForce = ctx.params->getFloat("Grip Force (N)", 2.2f);
		m_autoCycle = ctx.params->getBool("Auto Pick & Place", true);

		m_isCloth = (m_objKind == 5);
		m_isReduced = (m_objKind == 1);
		m_simTime = 0.f;
		m_accumDt = 0.f;
		m_cycleTime = 0.f;
		m_down = 0.f;
		m_opening = 1.f;
		m_yawDeg = 0.f;
		m_objHeightCm = 0.f;
		m_minJ = 1.f;
		m_pickBody = -1;
		m_pickUid = -1;
		m_waitingForAssets = false;
		m_pendingReq.clear();

		// Ensure Piper textured robot meshes (and Bullet 3 VTK/modes for Banana or Reduced Cube) are cached first
		if (!ctx.offline)
		{
			if (!piper::PiperArmRig::hasLocalDetailAssets(ctx.assetsDir, ctx.dataDir))
			{
				m_pendingReq.push_back("piper/materials_detail.png");
				m_pendingReq.push_back("piper/table/table.png");
				for (int i = 0; i < piper::kNumLinks; ++i)
					m_pendingReq.push_back("piper/" + std::string(piper::kLinks[i].name) + "_detail.npz");
			}
			if (m_isReduced && !def::hasBullet3ReducedModel("reduced_cube", "cube_mesh.vtk", ctx.assetsDir, ctx.dataDir))
			{
				m_pendingReq.push_back("bullet3_deformables/reduced_cube/cube_mesh.vtk");
				m_pendingReq.push_back("bullet3_deformables/reduced_cube/eigenvalues.bin");
				m_pendingReq.push_back("bullet3_deformables/reduced_cube/M_diag_mat.bin");
				m_pendingReq.push_back("bullet3_deformables/reduced_cube/modes.bin");
			}
			else if (m_objKind == 4 && def::findBullet3Data("banana.vtk", ctx.assetsDir, ctx.dataDir).empty())
			{
				m_pendingReq.push_back("bullet3_deformables/banana.vtk");
			}
			if (!m_pendingReq.empty())
			{
				destroyWorld();
				m_waitingForAssets = true;
				ctx.scene->setBackgroundColor(0.08f, 0.09f, 0.11f);
				ctx.bodyCount = 0;
				m_assetFetcher.startDownload(m_pendingReq, false, ctx.dataDir, ctx.assetsDir, false);
				ctx.statusText = "Piper Deformable Grasp: downloading meshes (~4 MB)...";
				return;
			}
		}

		// Build target deformable geometry calibrated to Piper's parallel jaws:
		// inner_jaw_gap(opening) ~= 1.4 mm + 50 mm * opening (max 51.4 mm at opening=1.0).
		def::TetMeshData tetMesh;
		std::vector<def::V3> clothInitPos;
		int clothNx = 11, clothNy = 11;
		const Vec3 pickCenter(-0.35f + piper::kPickX, 0.f, piper::kTableTop);
		Vec3 objColor(0.95f, 0.55f, 0.16f);
		float nodeRadius = 0.0032f;
		float totalMass = 0.036f;
		m_closedOpening = 0.48f;  // ~25.4 mm jaw gap -> ~16% plump elastic squish on 30.4 mm collision width

		if (m_isCloth)
		{
			objColor = Vec3(0.24f, 0.62f, 0.90f);
			nodeRadius = 0.0035f;
			totalMass = 0.015f;
			m_closedOpening = 0.0f;
			const float halfW = 0.055f;
			clothInitPos.resize(static_cast<size_t>(clothNx * clothNy));
			for (int j = 0; j < clothNy; ++j)
			{
				for (int i = 0; i < clothNx; ++i)
				{
					const float u = -halfW + 2.f * halfW * float(i) / float(clothNx - 1);
					const float v = -halfW + 2.f * halfW * float(j) / float(clothNy - 1);
					const float ridge = 0.014f * std::exp(-(v * v) / (0.018f * 0.018f));
					clothInitPos[size_t(j * clothNx + i)] = {pickCenter.x + u, pickCenter.y + v,
															 pickCenter.z + nodeRadius + 0.002f + ridge};
				}
			}
		}
		else if (m_isReduced)
		{
			objColor = Vec3(0.32f, 0.78f, 0.58f);
			m_loadedObjMesh = def::loadBullet3ReducedModel("reduced_cube", "cube_mesh.vtk", 20, m_reducedModel,
														   ctx.offline, ctx.assetsDir, ctx.dataDir);
			tetMesh = m_reducedModel.mesh;
			def::V3 lo, hi;
			tetMesh.boundingBox(lo, hi);
			const float span = std::max({hi.x - lo.x, hi.y - lo.y, hi.z - lo.z, 1e-4f});
			m_reducedScale = 0.025f / span;
			tetMesh.scale(m_reducedScale, m_reducedScale, m_reducedScale);
			nodeRadius = 0.0032f;
			totalMass = 0.036f;
			m_closedOpening = 0.48f;
		}
		else
		{
			if (m_objKind == 0)
			{
				// 24 mm soft cube + 2 * 3.2 mm particle spheres = 30.4 mm outer collision width
				tetMesh = def::makeProceduralTetBox(3, 3, 3, 0.012f, 0.012f, 0.012f);
				objColor = Vec3(0.95f, 0.56f, 0.14f);
				nodeRadius = 0.0032f;
				m_closedOpening = 0.48f;
			}
			else if (m_objKind == 2)
			{
				// Smooth 64-node volumetric tet ball (27 mm + 2 * 3.2 mm = 33.4 mm collision diameter)
				tetMesh = def::makeProceduralTetBall(0.0135f, 3);
				objColor = Vec3(0.88f, 0.28f, 0.34f);
				nodeRadius = 0.0032f;
				m_closedOpening = 0.40f;
			}
			else if (m_objKind == 3)
			{
				// Flat hollow donut lying stably in XY plane (outer width 35.4 mm + 6 mm = 41.4 mm,
				// height 20.4 mm matching Piper's grip zone); jaws squish the hollow ring into an oval!
				tetMesh = def::makeProceduralTetTorus(0.0105f, 0.0072f, 12, 6);
				for (int i = 0; i < tetMesh.numNodes(); ++i)
					std::swap(tetMesh.restPos[size_t(i) * 3 + 1], tetMesh.restPos[size_t(i) * 3 + 2]);
				def::extractBoundaryTriangles(tetMesh);
				objColor = Vec3(0.62f, 0.42f, 0.88f);
				nodeRadius = 0.0030f;
				totalMass = 0.032f;
				m_closedOpening = 0.52f;
			}
			else
			{
				const std::string vtk =
					ctx.offline ? std::string() : def::findBullet3Data("banana.vtk", ctx.assetsDir, ctx.dataDir);
				if (!vtk.empty() && def::loadVtkTetMesh(vtk, tetMesh) && tetMesh.numNodes() <= 200)
				{
					m_loadedObjMesh = true;
					tetMesh.centerToOrigin();
					def::V3 lo, hi;
					tetMesh.boundingBox(lo, hi);
					const float s = 0.064f / std::max({hi.x - lo.x, hi.y - lo.y, hi.z - lo.z, 1e-4f});
					tetMesh.scale(s, s, s);
				}
				else
				{
					m_loadedObjMesh = false;
					tetMesh = def::makeProceduralTetBox(5, 2, 2, 0.032f, 0.011f, 0.011f);
				}
				objColor = Vec3(0.95f, 0.82f, 0.16f);
				nodeRadius = 0.0032f;
				totalMass = 0.032f;
				m_closedOpening = 0.38f;
			}
		}

		const int numDefNodes = m_isCloth ? (clothNx * clothNy) : tetMesh.numNodes();

		// Create Bullet 4 world
		destroyWorld();
		m_upAxis = 2;
		const int maxBodies = 32 + numDefNodes;
		b4_Config cfg;
		cfg.m_maxConvexBodies = maxBodies;
		cfg.m_maxConvexShapes = 64;
		cfg.m_maxBroadphasePairs = std::max(65536, maxBodies * 128);
		cfg.m_maxContactCapacity = std::max(1 << 16, maxBodies * 32);
		cfg.m_maxCompoundChildShapes = 64;
		cfg.m_compoundPairCapacity = 8192;
		cfg.m_maxConvexVertices = 8192;
		cfg.m_maxConvexIndices = 32768;
		cfg.m_maxConvexUniqueEdges = 8192;

		cudaStreamCreate(&m_stream);
		m_bp = createBroadphase(ctx.solver->broadphase, m_stream);
		m_np = new b4_GpuNarrowPhaseCUDA(cfg, m_stream);
		m_pipeline = new b4_GpuRigidBodyPipelineCUDA(m_np, m_bp, cfg, m_stream);
		m_pipeline->setCenterOfMassOffsets(false);
		m_pipeline->setInertiaModel(B4_INERTIA_EXACT);
		m_pipeline->setBatchingMode(B4_BATCHING_PARALLEL);
		m_pipeline->setSolverGridDimensions(8, 8, 4);
		m_pipeline->setBodyRegistrationMargin(0.005f);
		m_pipeline->setBatchCellSize(1.0f);
		const float grav[3] = {0.f, 0.f, -ctx.solver->gravity};
		m_pipeline->setGravity(grav);

		// Tight 1:1 FEM-to-contact coupling (o.substeps=1 at 480 Hz -> 8 coupled steps/frame)
		// eliminates operator-splitting creep and contact/FEM ping-pong chatter!
		auto o = m_pipeline->getPgsContactSolver()->getOptions();
		o.substeps = 1;
		o.pushIterations = 2;
		o.relaxIterations = 2;
		o.linearSlop = 0.0002f;
		o.contactSpeed = 1.0f;
		o.contactHertz = 65.f;
		o.contactDampingRatio = 2.5f;
		o.warmStartTolerance = 0.002f;
		o.jointHertz = 200.f;
		o.pushPassFriction = true;
		o.nesterov = false;
		m_pipeline->getPgsContactSolver()->setOptions(o);
		m_pipeline->setJointCouplingIterations(6);
#ifndef B4_CPU
		m_pipeline->setUseStepGraph(true);
#endif
		m_hasAppliedSolver = true;
		m_appliedSolver = *ctx.solver;

		ctx.scene->reserveInstances(64);

		// 1. Build AgileX Piper 6-DOF robot arm + wooden table
		m_piper.build(m_pipeline, m_np, *ctx.scene, ctx.assetsDir, ctx.offline, false, 1.5f, ctx.dataDir);
		m_groundBody = m_piper.floorBody;
		for (int i = 0; i < piper::kNumLinks; ++i)
			m_visuals.push_back(BodyVisual{m_piper.links[i], m_piper.linkInst[i], 0.04f, i > 0});

		// 2. Register deformable particles (group = 4, mask = ~4 so nodes collide with table & Piper, not self)
		m_firstNode = m_pipeline->getNumBodies();
		m_numNodes = numDefNodes;
		const int nodeSphere = m_np->registerSphereShape(nodeRadius);
		const float idQ[4] = {0.f, 0.f, 0.f, 1.f};

		if (m_isCloth)
		{
			const float pm = totalMass / float(numDefNodes);
			for (int i = 0; i < numDefNodes; ++i)
			{
				const float p[4] = {clothInitPos[size_t(i)].x, clothInitPos[size_t(i)].y, clothInitPos[size_t(i)].z, 0.f};
				const int b = m_pipeline->registerPhysicsInstance(pm, p, idQ, nodeSphere, 0, false);
				m_np->getInternalData()->m_bodyBufferCPU->at(b).m_frictionCoeff = 1.6f;
				m_np->getInternalData()->m_bodyBufferCPU->at(b).m_restituitionCoeff = 0.f;
				def::setFixedRotation(m_np, b);
				m_pipeline->setBodyCollisionFilter(b, 4u, ~4u);
			}
			m_cloth.buildGrid(clothNx, clothNy, clothInitPos, 1e-5f, 8e-4f, m_firstNode);
			m_cloth.surface.initClothGrid(*ctx.scene, clothNx, clothNy, clothInitPos, objColor);
		}
		else
		{
			def::V3 lo, hi;
			tetMesh.boundingBox(lo, hi);
			const float zShift = pickCenter.z + nodeRadius + 0.001f - lo.z;
			const Vec3 worldOrigin(pickCenter.x - 0.5f * (lo.x + hi.x), pickCenter.y - 0.5f * (lo.y + hi.y), zShift);

			m_femMesh = std::make_unique<b4_DeformableMesh>(
				tetMesh.numNodes(), tetMesh.restPos.data(), tetMesh.numTets(), tetMesh.tets.data(), double(totalMass));

			double refMassSum = 0.0;
			if (m_isReduced)
				for (float rmv : m_reducedModel.refNodalMass) refMassSum += double(rmv);
			const float nodeFric = (m_objKind == 2) ? 2.2f : 1.7f;

			std::vector<double> worldRestPos(tetMesh.restPos.size());
			for (int i = 0; i < numDefNodes; ++i)
			{
				const float wx = float(tetMesh.restPos[size_t(i) * 3 + 0]) + worldOrigin.x;
				const float wy = float(tetMesh.restPos[size_t(i) * 3 + 1]) + worldOrigin.y;
				const float wz = float(tetMesh.restPos[size_t(i) * 3 + 2]) + worldOrigin.z;
				worldRestPos[size_t(i) * 3 + 0] = wx;
				worldRestPos[size_t(i) * 3 + 1] = wy;
				worldRestPos[size_t(i) * 3 + 2] = wz;
				const float p[4] = {wx, wy, wz, 0.f};
				float pm = totalMass / float(numDefNodes);
				if (m_isReduced && refMassSum > 1e-12 && int(m_reducedModel.refNodalMass.size()) == numDefNodes)
					pm = float(double(totalMass) * double(m_reducedModel.refNodalMass[size_t(i)]) / refMassSum);
				else if (m_femMesh->isValid())
					pm = float(m_femMesh->masses()[size_t(i)]);
				const int b = m_pipeline->registerPhysicsInstance(pm, p, idQ, nodeSphere, 0, false);
				m_np->getInternalData()->m_bodyBufferCPU->at(b).m_frictionCoeff = nodeFric;
				m_np->getInternalData()->m_bodyBufferCPU->at(b).m_restituitionCoeff = 0.f;
				def::setFixedRotation(m_np, b);
				m_pipeline->setBodyCollisionFilter(b, 4u, ~4u);
			}
			m_surface.init(*ctx.scene, worldRestPos, tetMesh.surfaceTris, objColor, false);
			ctx.scene->setShapeCoat(m_surface.shapeId, 0.14f, 0.08f, 0.65f);

			if (m_isReduced)
			{
				// Scale modal eigenvalues by 1/L^2 (~1600x for a 25 mm cube vs 1 m rest cube!)
				m_reducedInst.init(m_reducedModel, m_firstNode, m_reducedScale, 32000.f, 2.0f, 0.0004f, worldOrigin,
								   Quat(), false);
			}
			else if (m_femMesh->isValid())
			{
				const float nu = 0.30f;
				const float mu = m_youngPa / (2.f * (1.f + nu));
				const float lam = m_youngPa * nu / ((1.f + nu) * (1.f - 2.f * nu));
				b4_GpuDeformableSolverCUDA::Instance inst{};
				inst.mesh = m_femMesh.get();
				inst.firstBody = m_firstNode;
				inst.material = m_corotated ? b4_GpuDeformableSolverCUDA::Corotated : b4_GpuDeformableSolverCUDA::NeoHookean;
				inst.mu = mu;
				inst.lambda = lam;
				inst.damping = 0.0006f;
				m_femSolver = std::make_unique<b4_GpuDeformableSolverCUDA>(
					b4_Span<const b4_GpuDeformableSolverCUDA::Instance>(&inst, 1), m_pipeline->getNumBodies(), m_stream);
			}
		}

		// Finalize world FIRST, then initialize Piper motors (drive reads back GPU poses when mirroring jaws!)
		uploadWorld(*ctx.scene);
		m_piper.drive(m_pipeline, m_np, m_stream, m_down, m_yawDeg, m_opening, m_gripForce, false);

		// Close-up camera on Piper + deformable object
		ctx.scene->setBackgroundColor(0.16f, 0.19f, 0.23f);
		ctx.scene->setCamera(Vec3(-0.14f, 0.0f, 0.72f), 0.48f, 42.f, -22.f, 2, 0.01f, 60.f);
		ctx.scene->setShadowMapWorldSize(2.8f);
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
		if (!m_pipeline) return;
		m_gripForce = ctx.params->getFloat("Grip Force (N)", m_gripForce);
		m_autoCycle = ctx.params->getBool("Auto Pick & Place", m_autoCycle);

		int subFrames = 8;
		if (!ctx.offline)
		{
			m_accumDt += std::min(dt, 1.f / 30.f);
			subFrames = 0;
			while (m_accumDt >= kSimDt && subFrames < 12)
			{
				m_accumDt -= kSimDt;
				++subFrames;
			}
		}

		// Update Piper joint/jaw motors smoothly ONCE per frame with symmetric equal-force jaws
		// (avoids 60 Hz 20N <-> 1.8N JawMirror force-chatter and cuts GPU constraint syncs by 8x).
		if (subFrames > 0)
		{
			if (m_autoCycle) advanceAutoCycle(kSimDt * float(subFrames));
			m_piper.drive(m_pipeline, m_np, m_stream, m_down, m_yawDeg, m_opening, m_gripForce, false);
		}

		for (int s = 0; s < subFrames; ++s)
		{
			// Solve deformable internal forces right before every single Bullet 4 contact & integration step
			if (m_isCloth)
			{
				cudaStreamSynchronize(m_stream);
				m_np->readbackAllBodiesToCpu();
				m_cloth.solveVelocities(const_cast<b4_RigidBodyData*>(m_np->getBodiesCpu()), kSimDt, 14, 0.012f);
				m_np->writeAllBodiesToGpu();
			}
			else if (m_isReduced)
			{
				cudaStreamSynchronize(m_stream);
				m_np->readbackAllBodiesToCpu();
				m_reducedInst.step(const_cast<b4_RigidBodyData*>(m_np->getBodiesCpu()), kSimDt);
				m_np->writeAllBodiesToGpu();
			}
			else if (m_femSolver && m_femSolver->isValid())
			{
				m_femSolver->solveVelocities(m_np->getBodiesGpu(), kSimDt, 16);
			}

			m_pipeline->stepSimulation(kSimDt);
			m_simTime += kSimDt;
		}

		// Sync Piper links & live-deforming surface triangle mesh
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

		if (m_isCloth)
			m_cloth.surface.updateFromBodies(*ctx.scene, bodies, m_firstNode);
		else
			m_surface.updateFromBodies(*ctx.scene, bodies, m_firstNode);

		// Compute deformable mean height above tabletop and min_J volume health
		double meanZ = 0.0;
		for (int i = 0; i < m_numNodes; ++i) meanZ += bodies[m_firstNode + i].m_pos.z;
		m_objHeightCm = std::max(0.f, 100.f * (float(meanZ / std::max(1, m_numNodes)) - piper::kTableTop));
		if (m_femMesh && m_femMesh->isValid()) m_minJ = def::computeMinJ(*m_femMesh, bodies, m_firstNode);

		if (m_pickUid >= 0 && m_pickBody >= 0 && ctx.solver->showDebugLines)
		{
			const auto& bd = bodies[m_pickBody];
			ctx.scene->drawLine(Vec3(bd.m_pos.x, bd.m_pos.y, bd.m_pos.z), m_pickTarget, Vec3(0.2f, 0.95f, 0.45f), 3.f);
		}

		ctx.bodyCount = m_pipeline->getNumBodies();
		char buf[192];
		if (!m_isCloth)
			std::snprintf(buf, sizeof(buf), "Piper Deformable Grasp | %s | %.1f cm up | minJ=%.2f | t=%.2fs",
						  m_phaseName, m_objHeightCm, m_minJ, m_simTime);
		else
			std::snprintf(buf, sizeof(buf), "Piper Deformable Grasp | %s | %.1f cm up | t=%.2fs", m_phaseName,
						  m_objHeightCm, m_simTime);
		ctx.statusText = buf;
	}

	void drawOverlay(ExampleContext& ctx) override
	{
		if (!m_waitingForAssets) return;
		drawAssetDownloadCard(ctx, m_assetFetcher, "Piper Deformable Grasp",
							  "AgileX Piper robot arm & deformable tetrahedral meshes (~4 MB)", [&]() {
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
		ImGui::TextColored(ImVec4(0.45f, 0.85f, 1.0f, 1.0f), "Piper Deformable Controls");
		ImGui::Text("Phase: %s  (t = %.2f s)", m_phaseName, m_simTime);
		ImGui::Text("Object height: %.1f cm above table", m_objHeightCm);
		if (!m_isCloth) ImGui::Text("Min tet volume ratio (minJ): %.3f", m_minJ);
		ImGui::Text("Nodes: %d  |  Solver: %s", m_numNodes,
					m_isCloth ? "XPBD Cloth" : (m_isReduced ? "Reduced Modal" : "Bullet 4 GPU FEM"));

		ImGui::Separator();
		ImGui::TextDisabled("Direct Pose Overrides (uncheck Auto Pick & Place)");
		if (ImGui::SliderFloat("Arm Down", &m_down, 0.f, 1.f, "%.2f")) m_autoCycle = false;
		if (ImGui::SliderFloat("Jaw Opening", &m_opening, 0.f, 1.f, "%.2f")) m_autoCycle = false;
		if (ImGui::SliderFloat("Base Yaw", &m_yawDeg, -120.f, 120.f, "%+.0f deg")) m_autoCycle = false;
		ctx.params->setBool("Auto Pick & Place", m_autoCycle);
		if (ImGui::Button("Restart Pick Cycle"))
		{
			m_cycleTime = 0.f;
			m_autoCycle = true;
			ctx.params->setBool("Auto Pick & Place", true);
		}
	}

	void teardown(ExampleContext& ctx) override
	{
		m_assetFetcher.cancel();
		cleanupDeformable();
		RigidBodySample::teardown(ctx);
	}

	bool onPick(ExampleContext&, Vec3 ro, Vec3 rd, float& hitDist) override
	{
		if (!m_pipeline) return false;
		// Pick closest deformable particle within 2.5 cm of ray
		cudaStreamSynchronize(m_stream);
		m_np->readbackAllBodiesToCpu();
		const b4_RigidBodyData* bodies = m_np->getBodiesCpu();
		const float invD = 1.f / std::max(1e-8f, std::sqrt(rd.x * rd.x + rd.y * rd.y + rd.z * rd.z));
		const def::V3 dir{rd.x * invD, rd.y * invD, rd.z * invD};
		const def::V3 orig{ro.x, ro.y, ro.z};
		int best = -1;
		float bestDist = 1e9f;
		for (int i = 0; i < m_numNodes; ++i)
		{
			const auto& b = bodies[m_firstNode + i];
			if (b.m_invMass <= 0.f) continue;
			const def::V3 v = def::V3{b.m_pos.x, b.m_pos.y, b.m_pos.z} - orig;
			const float along = def::dot(v, dir);
			if (along <= 0.05f || along > 10.f) continue;
			const float perp = def::length(def::cross(v, dir));
			if (perp < 0.022f && along < bestDist)
			{
				bestDist = along;
				best = m_firstNode + i;
			}
		}
		if (best < 0) return false;
		const float pivA[3] = {0.f, 0.f, 0.f};
		m_pickTarget = Vec3(ro.x + dir.x * bestDist, ro.y + dir.y * bestDist, ro.z + dir.z * bestDist);
		const float pivB[3] = {m_pickTarget.x, m_pickTarget.y, m_pickTarget.z + 0.025f};
		m_pickUid = m_pipeline->createPoint2PointConstraint(best, m_groundBody, pivA, pivB, 1e30f);
		m_pipeline->setPointJointSpring(m_pickUid, 80.f, 4.f);
		m_pickBody = best;
		hitDist = bestDist;
		return true;
	}

	void onDrag(ExampleContext&, Vec3 ro, Vec3 rd, float hitDist) override
	{
		if (!m_pipeline || m_pickUid < 0) return;
		const float invD = 1.f / std::max(1e-8f, std::sqrt(rd.x * rd.x + rd.y * rd.y + rd.z * rd.z));
		m_pickTarget = Vec3(ro.x + rd.x * invD * hitDist, ro.y + rd.y * invD * hitDist, ro.z + rd.z * invD * hitDist);
		const float pivB[3] = {m_pickTarget.x, m_pickTarget.y, m_pickTarget.z + 0.025f};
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
		return "Bullet 3 GraspDeformable / ReducedMotorGrasp ported to Bullet 4 with the AgileX Piper 6-DOF robot! "
			   "Pick up squishy FEM cubes, balls, tori, bananas, reduced modal blocks, or soft cloth.";
	}

private:
	void advanceAutoCycle(float dt)
	{
		// Smooth looping pick-and-place timeline (17.5 s full cycle)
		m_cycleTime = std::fmod(m_cycleTime + dt, 17.5f);
		const float t = m_cycleTime;
		const float closedOpen = m_closedOpening;
		if (t < 0.5f)
		{
			m_phaseName = "Wait";
			m_down = 0.f; m_opening = 1.f; m_yawDeg = 0.f;
		}
		else if (t < 2.5f)
		{
			m_phaseName = "Go down";
			m_down = smooth01((t - 0.5f) / 2.0f);
			m_opening = 1.f; m_yawDeg = 0.f;
		}
		else if (t < 3.6f)
		{
			m_phaseName = "Close gripper";
			m_down = 1.f;
			m_opening = 1.f - (1.f - closedOpen) * smooth01((t - 2.5f) / 1.1f);
			m_yawDeg = 0.f;
		}
		else if (t < 4.0f)
		{
			m_phaseName = "Hold squeeze";
			m_down = 1.f; m_opening = closedOpen; m_yawDeg = 0.f;
		}
		else if (t < 6.2f)
		{
			m_phaseName = "Lift up";
			m_down = 1.f - smooth01((t - 4.0f) / 2.2f);
			m_opening = closedOpen; m_yawDeg = 0.f;
		}
		else if (t < 9.5f)
		{
			m_phaseName = "Swing +55 deg";
			m_down = 0.f; m_opening = closedOpen;
			m_yawDeg = 55.f * smooth01((t - 6.2f) / 3.3f);
		}
		else if (t < 12.8f)
		{
			m_phaseName = "Swing back";
			m_down = 0.f; m_opening = closedOpen;
			m_yawDeg = 55.f * (1.f - smooth01((t - 9.5f) / 3.3f));
		}
		else if (t < 14.8f)
		{
			m_phaseName = "Lower";
			m_down = smooth01((t - 12.8f) / 2.0f);
			m_opening = closedOpen; m_yawDeg = 0.f;
		}
		else if (t < 15.8f)
		{
			m_phaseName = "Release";
			m_down = 1.f;
			m_opening = closedOpen + (1.f - closedOpen) * smooth01((t - 14.8f) / 1.0f);
			m_yawDeg = 0.f;
		}
		else
		{
			m_phaseName = "Retreat";
			m_down = 1.f - smooth01((t - 15.8f) / 1.7f);
			m_opening = 1.f; m_yawDeg = 0.f;
		}
	}

	void cleanupDeformable()
	{
		m_femSolver.reset();
		m_femMesh.reset();
		m_surface = def::DynamicSurfaceMesh{};
		m_cloth = def::ClothPatch{};
	}

	piper::PiperArmRig m_piper;
	AssetFetcher m_assetFetcher;
	std::unique_ptr<b4_DeformableMesh> m_femMesh;
	std::unique_ptr<b4_GpuDeformableSolverCUDA> m_femSolver;
	def::DynamicSurfaceMesh m_surface;
	def::ReducedModalModel m_reducedModel;
	def::ReducedModalInstance m_reducedInst;
	def::ClothPatch m_cloth;

	int m_objKind = 0;
	bool m_loadedObjMesh = true;
	bool m_waitingForAssets = false;
	std::vector<std::string> m_pendingReq;
	bool m_corotated = true;
	bool m_isCloth = false;
	bool m_isReduced = false;
	bool m_autoCycle = true;
	float m_youngPa = 28000.f;
	float m_gripForce = 4.0f;
	float m_reducedScale = 1.f;
	int m_firstNode = 0;
	int m_numNodes = 0;

	float m_simTime = 0.f;
	float m_accumDt = 0.f;
	float m_cycleTime = 0.f;
	float m_down = 0.f;
	float m_opening = 1.f;
	float m_yawDeg = 0.f;
	float m_objHeightCm = 0.f;
	float m_minJ = 1.f;
	float m_closedOpening = 0.46f;
	const char* m_phaseName = "Wait";

	int m_pickBody = -1;
	int m_pickUid = -1;
	Vec3 m_pickTarget{};
};

}  // namespace

void registerPiperDeformableGraspSample()
{
	ExampleRegistry::global().add(
		"Deformables", "Piper Deformable Grasp",
		"AgileX Piper 6-DOF robot grasping squishy FEM cubes, balls, tori, bananas, reduced modal blocks, and cloth",
		[]() -> std::unique_ptr<Example> { return std::make_unique<PiperDeformableGraspSample>(); });
}

}  // namespace b4
