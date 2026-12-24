// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// b4_sample_formula_terrain.cpp: Analytical Formula Terrain (setExternalContacts) + Anisotropic Friction Showcase.
// Demonstrates racing ski sleds (low friction along blade, strong grip across) vs isotropic boxes and spheres
// rolling and carving down an infinite analytical mountain slope (zero triangle mesh collision overhead).
#include "b4_sample_common.h"

#include "bullet4/shared/contact4_data.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

namespace b4
{
namespace
{
class FormulaTerrainSample final : public Example
{
public:
	~FormulaTerrainSample() override { cleanup(); }

	void defineParams(ParamList& p) override
	{
		p.addInt("Ski Sleds", 6, 1, 16, true, "Anisotropic-friction sleds carving smoothly down the canyon");
		p.addInt("Balls & Boxes", 18, 0, 64, true, "Isotropic spheres and boxes tumbling alongside the sleds");
		p.addFloat("Ski Glide Ratio", 0.02f, 0.005f, 0.30f, false, "Anisotropic friction ratio (along / across ski)");
		p.addFloat("Slope Steepness", 0.30f, 0.15f, 0.48f, true, "Gradient of the analytical snow slope");
		p.addButton("Launch New Wave", "Drop another wave of sleds and balls at the top");
	}

	void setup(ExampleContext& ctx) override
	{
		cleanup();
		m_hill = FormulaHill{};
		m_hill.slope = ctx.params->getFloat("Slope Steepness", 0.30f);
		m_hill.wind = 0.90f;
		m_hill.kick = 0.80f;
		m_hill.hard = 0.f;

		const int numSleds = ctx.params->getInt("Ski Sleds", 6);
		const int numMisc = ctx.params->getInt("Balls & Boxes", 18);
		const int maxBodies = std::max(128, (numSleds + numMisc) * 3 + 16);

		b4_Config cfg;
		cfg.m_maxConvexBodies = maxBodies;
		cfg.m_maxConvexShapes = 32;
		cfg.m_maxBroadphasePairs = maxBodies * 16;
		cfg.m_maxContactCapacity = maxBodies * 16;
		cfg.m_maxFacesPerShape = 32;
		cfg.m_maxConvexVertices = 4096;
		cfg.m_maxConvexIndices = 16384;
		cfg.m_maxConvexUniqueEdges = 4096;

		cudaStreamCreate(&m_stream);
		m_bp = createBroadphase(ctx.solver->broadphase, m_stream);
		m_np = new b4_GpuNarrowPhaseCUDA(cfg, m_stream);
		m_pipeline = new b4_GpuRigidBodyPipelineCUDA(m_np, m_bp, cfg, m_stream);
		m_pipeline->setBatchingMode(B4_BATCHING_PARALLEL);
		m_pipeline->setSolverGridDimensions(32, 16, 16);
		const float g[3] = {0.f, 0.f, -ctx.solver->gravity};
		m_pipeline->setGravity(g);
		{
			auto o = m_pipeline->getPgsContactSolver()->getOptions();
			o.substeps = 4;
			o.pushIterations = 2;
			o.relaxIterations = 1;
			o.maxManifoldsPerPair = 0;
			m_pipeline->getPgsContactSolver()->setOptions(o);
		}

		// Renderable visual mesh sampled from the exact same FormulaHill function (with groomed corduroy snow texture).
		const int hillMesh = m_hill.registerTerrainMesh(*ctx.scene, -4.f, 110.f, 0.45f, 9.f);
		ctx.scene->addInstance(hillMesh, Vec3(0.f, 0.f, 0.f), Quat(), Vec3(0.84f, 0.88f, 0.94f));

		// Shapes
		const float unit[4] = {1, 1, 1, 1};
		auto regBox = [&](float hx, float hy, float hz, int& vis) {
			const float v[8 * 4] = {
				-hx, -hy, -hz, 0, hx, -hy, -hz, 0, -hx, hy, -hz, 0, hx, hy, -hz, 0,
				-hx, -hy,  hz, 0, hx, -hy,  hz, 0, -hx, hy,  hz, 0, hx, hy,  hz, 0,
			};
			vis = ctx.scene->registerBox(hx, hy, hz);
			return m_np->registerConvexHullShape(v, 4 * sizeof(float), 8, unit);
		};
		m_sledCol = regBox(0.65f, 0.22f, 0.08f, m_sledVis);
		ctx.scene->setShapeMaterial(m_sledVis, MaterialType::Metal, 0.2f);
		m_boxCol = regBox(0.24f, 0.24f, 0.24f, m_boxVis);
		m_ballCol = m_np->registerSphereShape(0.25f);
		m_ballVis = ctx.scene->registerSphere(0.25f);
		ctx.scene->setShapeMaterial(m_ballVis, MaterialType::Metal, 0.15f);

		const float glideRatio = ctx.params->getFloat("Ski Glide Ratio", 0.02f);
		spawnWave(*ctx.scene, numSleds, numMisc, glideRatio);

		// Register static snow anchor body AFTER dynamic bodies (index > 0 -> -m_snowBody < 0 unambiguously static).
		int tinyVis = -1;
		const int tinyCol = regBox(0.01f, 0.01f, 0.01f, tinyVis);
		const float snowPos[4] = {0, 0, -500.f, 0}, idQ[4] = {0, 0, 0, 1};
		m_snowBody = m_pipeline->registerPhysicsInstance(0.f, snowPos, idQ, tinyCol, 0, false);
		m_np->getInternalData()->m_bodyBufferCPU->at(m_snowBody).m_frictionCoeff = 1.0f;
		m_pipeline->setBodyCollisionFilter(m_snowBody, 0u, 0u);

		m_extCap = maxBodies;
		cudaMalloc(&m_extContactsGpu, sizeof(b4_Contact4) * size_t(m_extCap));
		cudaMalloc(&m_extCountGpu, sizeof(int));
		int z = 0;
		cudaMemcpy(m_extCountGpu, &z, sizeof(int), cudaMemcpyHostToDevice);
		m_pipeline->setExternalContacts(m_extContactsGpu, m_extCap, m_extCountGpu);

		m_np->writeAllBodiesToGpu();
		m_bp->writeAabbsToGpu();
		m_pipeline->writeAllInstancesToGpu();
		ctx.scene->commitTransforms();

		float yc = 0.f, d1 = 0.f, d2 = 0.f, h0 = 0.f;
		m_hill.course(10.f, yc, d1, d2);
		m_hill.normalAt(10.f, yc, &h0);
		ctx.scene->setCamera(Vec3(12.f, yc, h0 + 0.5f), 16.f, 130.f, -24.f, 2, 0.05f, 400.f);
		ctx.scene->setLightPosition(Vec3(-40.f, -55.f, 58.f));
		ctx.scene->setShadowMapWorldSize(42.f);
	}

	void step(ExampleContext& ctx, float dt) override
	{
		if (!m_pipeline) return;
		if (ctx.params->consumeButton("Launch New Wave"))
		{
			ctx.requestRestart = true;
			return;
		}
		if (ctx.params->consumeChanged("Ski Glide Ratio"))
		{
			const float r = ctx.params->getFloat("Ski Glide Ratio", 0.02f);
			const float ax[3] = {1.f, 0.f, 0.f};
			for (const auto& b : m_bodies)
				if (b.isSled) m_pipeline->setBodyAnisotropicFriction(b.bodyIdx, ax, r);
		}

		cudaStreamSynchronize(m_stream);
		m_np->readbackAllBodiesToCpu();
		const b4_RigidBodyData* bodies = m_np->getBodiesCpu();

		// Generate analytical terrain contacts for every dynamic body (8 corners for boxes/sleds, center for balls).
		m_hostContacts.clear();
		const float margin = 0.04f;
		for (const auto& item : m_bodies)
		{
			const b4_RigidBodyData& rb = bodies[item.bodyIdx];
			const Vec3 pos(rb.m_pos.x, rb.m_pos.y, rb.m_pos.z);
			const Quat orn(rb.m_quat.x, rb.m_quat.y, rb.m_quat.z, rb.m_quat.w);

			b4_Contact4 c{};
			int nPts = 0;
			Vec3 avgN(0.f, 0.f, 0.f);
			if (item.isSphere)
			{
				float h = 0.f;
				const Vec3 n = m_hill.normalAt(pos.x, pos.y, &h);
				const float sep = (pos.z - h) * n.z - item.hx;
				if (sep < margin)
				{
					const Vec3 onH(pos.x - (item.hx + sep) * n.x, pos.y - (item.hx + sep) * n.y,
								   pos.z - (item.hx + sep) * n.z);
					c.m_worldPosB[0] = b4_MakeVector3(onH.x, onH.y, onH.z);
					c.m_worldPosB[0].w = sep;
					avgN = n;
					nPts = 1;
				}
			}
			else
			{
				struct Cand
				{
					Vec3 pt, n;
					float sep;
				};
				Cand cands[8];
				int nCand = 0;
				for (int corner = 0; corner < 8; ++corner)
				{
					const Vec3 lp((corner & 1) ? item.hx : -item.hx, (corner & 2) ? item.hy : -item.hy,
								  (corner & 4) ? item.hz : -item.hz);
					const Vec3 wp = quatRotate(orn, lp);
					const Vec3 pw(pos.x + wp.x, pos.y + wp.y, pos.z + wp.z);
					float h = 0.f;
					const Vec3 n = m_hill.normalAt(pw.x, pw.y, &h);
					const float sep = (pw.z - h) * n.z;
					if (sep < margin)
					{
						cands[nCand++] = {Vec3(pw.x - sep * n.x, pw.y - sep * n.y, pw.z - sep * n.z), n, sep};
					}
				}
				std::sort(cands, cands + nCand, [](const Cand& a, const Cand& b) { return a.sep < b.sep; });
				nPts = std::min(4, nCand);
				for (int k = 0; k < nPts; ++k)
				{
					c.m_worldPosB[k] = b4_MakeVector3(cands[k].pt.x, cands[k].pt.y, cands[k].pt.z);
					c.m_worldPosB[k].w = cands[k].sep;
					avgN.x += cands[k].n.x;
					avgN.y += cands[k].n.y;
					avgN.z += cands[k].n.z;
				}
			}

			if (nPts > 0 && int(m_hostContacts.size()) < m_extCap)
			{
				const float nLen = std::sqrt(avgN.x * avgN.x + avgN.y * avgN.y + avgN.z * avgN.z);
				if (nLen > 1e-6f) avgN = Vec3(avgN.x / nLen, avgN.y / nLen, avgN.z / nLen);
				c.m_worldNormalOnB = b4_MakeVector3(avgN.x, avgN.y, avgN.z);
				c.m_worldNormalOnB.w = float(nPts);
				c.m_bodyAPtrAndSignBit = item.bodyIdx;
				c.m_bodyBPtrAndSignBit = -m_snowBody;
				c.m_childIndexA = 0;
				c.m_childIndexB = 0;
				c.m_unused2 = 0;
				m_hostContacts.push_back(c);
			}
		}

		const int nExt = int(m_hostContacts.size());
		if (nExt > 0)
			cudaMemcpyAsync(m_extContactsGpu, m_hostContacts.data(), sizeof(b4_Contact4) * size_t(nExt),
							cudaMemcpyHostToDevice, m_stream);
		cudaMemcpyAsync(m_extCountGpu, &nExt, sizeof(int), cudaMemcpyHostToDevice, m_stream);

		m_pipeline->stepSimulation(std::min(dt, 1.f / 60.f));

		if (!ctx.scene->syncBodiesFromGpu(m_np->getBodiesGpu(), int(m_bodies.size()) + 1, m_stream))
		{
			cudaStreamSynchronize(m_stream);
			m_np->readbackAllBodiesToCpu();
			const b4_RigidBodyData* post = m_np->getBodiesCpu();
			for (const auto& item : m_bodies)
			{
				const auto& b = post[item.bodyIdx];
				ctx.scene->setTransform(item.instIdx, Vec3(b.m_pos.x, b.m_pos.y, b.m_pos.z),
										Quat(b.m_quat.x, b.m_quat.y, b.m_quat.z, b.m_quat.w));
			}
			ctx.scene->commitTransforms();
		}
		if (ctx.solver->showDebugLines)
		{
			float wa[3], wt[3];
			if (m_pipeline->getPickSegment(wa, wt, false))
				ctx.scene->drawLine(Vec3(wa[0], wa[1], wa[2]), Vec3(wt[0], wt[1], wt[2]), Vec3(0.2f, 0.95f, 0.45f),
									3.f);
		}
		ctx.bodyCount = int(m_bodies.size()) + 1;
		ctx.contactCount = nExt;
		char buf[128];
		std::snprintf(buf, sizeof(buf), "%d bodies | %d formula terrain manifolds", int(m_bodies.size()), nExt);
		ctx.statusText = buf;
	}

	bool onPick(ExampleContext&, Vec3 ro, Vec3 rd, float& hitDist) override
	{
		if (!m_pipeline) return false;
		const float o[3] = {ro.x, ro.y, ro.z}, d[3] = {rd.x, rd.y, rd.z};
		const float dist = m_pipeline->startPick(o, d, 2000.f, m_snowBody);
		if (dist <= 0.f) return false;
		hitDist = dist;
		return true;
	}
	void onDrag(ExampleContext&, Vec3 ro, Vec3 rd, float hitDist) override
	{
		if (!m_pipeline) return;
		const float o[3] = {ro.x, ro.y, ro.z}, d[3] = {rd.x, rd.y, rd.z};
		m_pipeline->dragPick(o, d, hitDist);
	}
	void onRelease(ExampleContext&) override
	{
		if (m_pipeline) m_pipeline->stopPick();
	}

	void teardown(ExampleContext&) override { cleanup(); }

	const char* helpText() const override
	{
		return "Cyan sleds use anisotropic friction (glide along blade, grip across); balls/boxes are isotropic. Right-drag to fling!";
	}

private:
	struct Item
	{
		int bodyIdx, instIdx;
		float hx, hy, hz;
		bool isSphere, isSled;
	};

	void spawnWave(ExampleScene& scene, int numSleds, int numMisc, float glideRatio)
	{
		const float skiAxis[3] = {1.f, 0.f, 0.f};
		for (int i = 0; i < numSleds; ++i)
		{
			const float x = 1.5f + float(i / 3) * 2.2f;
			float yc = 0.f, d1 = 0.f, d2 = 0.f, h = 0.f;
			m_hill.course(x, yc, d1, d2);
			const float y = yc + (float(i % 3) - 1.f) * 1.15f;
			m_hill.normalAt(x, y, &h);
			const Quat q = quatFromAxisAngle(Vec3(0.f, 0.f, 1.f), std::atan(d1) + (i % 2 ? 0.15f : -0.15f));
			const float p[4] = {x, y, h + 0.35f, 0.f}, q4[4] = {q.x, q.y, q.z, q.w};
			const int b = m_pipeline->registerPhysicsInstance(2.0f, p, q4, m_sledCol, 0, false);
			auto& bd = m_np->getInternalData()->m_bodyBufferCPU->at(b);
			bd.m_frictionCoeff = 1.4f;
			bd.m_restituitionCoeff = 0.05f;
			m_pipeline->setBodyAnisotropicFriction(b, skiAxis, glideRatio);
			const int inst = scene.addInstance(m_sledVis, Vec3(x, y, h + 0.35f), q, Vec3(0.14f, 0.78f, 0.92f));
			scene.bindBodyInstance(b, inst);
			m_bodies.push_back(Item{b, inst, 0.65f, 0.22f, 0.08f, false, true});
		}
		for (int i = 0; i < numMisc; ++i)
		{
			const float x = 2.0f + float(i % 6) * 1.6f;
			float yc = 0.f, d1 = 0.f, d2 = 0.f, h = 0.f;
			m_hill.course(x, yc, d1, d2);
			const float y = yc + (float(i / 6) - 1.0f) * 1.1f + 0.3f * std::sin(float(i) * 1.7f);
			m_hill.normalAt(x, y, &h);
			const bool ball = (i & 1) == 0;
			const float p[4] = {x, y, h + 0.9f + 0.2f * float(i % 3), 0.f}, q4[4] = {0, 0, 0, 1};
			const int b = m_pipeline->registerPhysicsInstance(1.2f, p, q4, ball ? m_ballCol : m_boxCol, 0, false);
			auto& bd = m_np->getInternalData()->m_bodyBufferCPU->at(b);
			bd.m_frictionCoeff = ball ? 0.5f : 0.75f;
			bd.m_restituitionCoeff = ball ? 0.35f : 0.08f;
			const int inst =
				scene.addInstance(ball ? m_ballVis : m_boxVis, Vec3(p[0], p[1], p[2]), Quat(), paletteColor(i));
			scene.bindBodyInstance(b, inst);
			m_bodies.push_back(Item{b, inst, ball ? 0.25f : 0.24f, 0.24f, 0.24f, ball, false});
		}
	}

	void cleanup()
	{
		m_bodies.clear();
		m_hostContacts.clear();
		if (m_extContactsGpu) cudaFree(m_extContactsGpu);
		if (m_extCountGpu) cudaFree(m_extCountGpu);
		m_extContactsGpu = nullptr;
		m_extCountGpu = nullptr;
		delete m_pipeline;
		delete m_np;
		delete m_bp;
		if (m_stream) cudaStreamDestroy(m_stream);
		m_pipeline = nullptr;
		m_np = nullptr;
		m_bp = nullptr;
		m_stream = nullptr;
	}

	FormulaHill m_hill;
	cudaStream_t m_stream = nullptr;
	b4_GpuBroadphaseInterfaceCUDA* m_bp = nullptr;
	b4_GpuNarrowPhaseCUDA* m_np = nullptr;
	b4_GpuRigidBodyPipelineCUDA* m_pipeline = nullptr;
	b4_Contact4* m_extContactsGpu = nullptr;
	int* m_extCountGpu = nullptr;
	int m_extCap = 0;
	int m_snowBody = -1;
	int m_sledCol = -1, m_sledVis = -1, m_boxCol = -1, m_boxVis = -1, m_ballCol = -1, m_ballVis = -1;
	std::vector<Item> m_bodies;
	std::vector<b4_Contact4> m_hostContacts;
};

}  // namespace

void registerFormulaTerrainSample()
{
	ExampleRegistry::global().add(
		"Complex Shapes & Precision", "Formula Terrain & Anisotropic Friction",
		"Analytical winding snow hill (setExternalContacts) comparing anisotropic ski sleds vs isotropic boxes and balls",
		[]() -> std::unique_ptr<Example> { return std::make_unique<FormulaTerrainSample>(); });
}

}  // namespace b4
