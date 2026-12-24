// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// b4_sample_nist.cpp: NIST ISO Metric Threaded Nut & Bolt Assembly (N4-N16).
#include "b4_sample_common.h"

#include "bullet4/collision/narrow_phase/convex_utility.h"
#include "bullet4/geometry/mass_properties.h"
#include "bullet4/shared/collidable.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

namespace b4
{
namespace
{
// ====================================================================================================================
// 6. Assembly / NIST Nut & Bolt (full threaded ISO nut on bolt, native + Wasm)
// ====================================================================================================================
namespace nist
{
struct V3 { double x = 0, y = 0, z = 0; };
V3 v3(double x, double y, double z) { return {x, y, z}; }
V3 operator+(V3 a, V3 b) { return v3(a.x + b.x, a.y + b.y, a.z + b.z); }
V3 operator-(V3 a, V3 b) { return v3(a.x - b.x, a.y - b.y, a.z - b.z); }
V3 operator*(V3 a, double s) { return v3(a.x * s, a.y * s, a.z * s); }
double dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
V3 cross(V3 a, V3 b) { return v3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); }
double norm(V3 a) { return std::sqrt(dot(a, a)); }
struct Q { double x = 0, y = 0, z = 0, w = 1; };
Q qmul(Q a, Q b)
{
	return {a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y, a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
			a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w, a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z};
}
Q qinv(Q q) { return {-q.x, -q.y, -q.z, q.w}; }
V3 rotate(Q q, V3 v) { const V3 u = v3(q.x, q.y, q.z), t = cross(u, v) * 2.0; return v + t * q.w + cross(u, t); }
Q qnorm(Q q) { const double n = std::sqrt(q.x*q.x + q.y*q.y + q.z*q.z + q.w*q.w); return {q.x/n, q.y/n, q.z/n, q.w/n}; }
Q rotZ(double a) { return {0, 0, std::sin(a * 0.5), std::cos(a * 0.5)}; }

Q fromColumns(const double m[3][3])
{
	Q q;
	const double t = m[0][0] + m[1][1] + m[2][2];
	if (t > 0) { const double s = std::sqrt(t + 1.0) * 2; q = {(m[2][1]-m[1][2])/s, (m[0][2]-m[2][0])/s, (m[1][0]-m[0][1])/s, 0.25*s}; }
	else if (m[0][0] > m[1][1] && m[0][0] > m[2][2]) { const double s = std::sqrt(1.0+m[0][0]-m[1][1]-m[2][2])*2; q = {0.25*s, (m[0][1]+m[1][0])/s, (m[0][2]+m[2][0])/s, (m[2][1]-m[1][2])/s}; }
	else if (m[1][1] > m[2][2]) { const double s = std::sqrt(1.0+m[1][1]-m[0][0]-m[2][2])*2; q = {(m[0][1]+m[1][0])/s, 0.25*s, (m[1][2]+m[2][1])/s, (m[0][2]-m[2][0])/s}; }
	else { const double s = std::sqrt(1.0+m[2][2]-m[0][0]-m[1][1])*2; q = {(m[0][2]+m[2][0])/s, (m[1][2]+m[2][1])/s, 0.25*s, (m[1][0]-m[0][1])/s}; }
	return qnorm(q);
}

void eigenSym(double a[3][3], double val[3], double vec[3][3])
{
	for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) vec[i][j] = (i == j) ? 1.0 : 0.0;
	for (int sweep = 0; sweep < 64; ++sweep)
	{
		if (a[0][1]*a[0][1] + a[0][2]*a[0][2] + a[1][2]*a[1][2] < 1e-30) break;
		for (int p = 0; p < 2; ++p) for (int q = p + 1; q < 3; ++q)
		{
			if (std::fabs(a[p][q]) < 1e-300) continue;
			const double th = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
			const double t = (th >= 0 ? 1.0 : -1.0) / (std::fabs(th) + std::sqrt(th*th + 1.0));
			const double c = 1.0 / std::sqrt(t*t + 1.0), s = t * c;
			for (int k = 0; k < 3; ++k) { double x = a[k][p], y = a[k][q]; a[k][p] = c*x - s*y; a[k][q] = s*x + c*y; }
			for (int k = 0; k < 3; ++k) { double x = a[p][k], y = a[q][k]; a[p][k] = c*x - s*y; a[q][k] = s*x + c*y; }
			for (int k = 0; k < 3; ++k) { double x = vec[k][p], y = vec[k][q]; vec[k][p] = c*x - s*y; vec[k][q] = s*x + c*y; }
		}
	}
	for (int i = 0; i < 3; ++i) val[i] = a[i][i];
}

using Piece = std::vector<V3>;
struct TaskData
{
	std::string name;
	double thread[9]{};
	V3 fixturePos, goalPos;
	Q fixtureQ, goalQ;
	std::vector<Piece> bolt, nut;
};

bool loadTask(const std::string& path, TaskData& t)
{
	std::ifstream in(path);
	if (!in) return false;
	std::string key;
	auto readPieces = [&](std::vector<Piece>& out) {
		int n = 0; in >> n; out.resize(size_t(n));
		for (Piece& p : out) { std::string w; int c = 0; in >> w >> c; p.resize(size_t(c)); for (V3& v : p) in >> v.x >> v.y >> v.z; }
	};
	while (in >> key)
	{
		if (key == "task") in >> t.name;
		else if (key == "thread") for (double& v : t.thread) in >> v;
		else if (key == "fixture") in >> t.fixturePos.x >> t.fixturePos.y >> t.fixturePos.z >> t.fixtureQ.x >> t.fixtureQ.y >> t.fixtureQ.z >> t.fixtureQ.w;
		else if (key == "goal") in >> t.goalPos.x >> t.goalPos.y >> t.goalPos.z >> t.goalQ.x >> t.goalQ.y >> t.goalQ.z >> t.goalQ.w;
		else if (key == "bolt") readPieces(t.bolt);
		else if (key == "nut") readPieces(t.nut);
	}
	t.fixtureQ = qnorm(t.fixtureQ);
	t.goalQ = qnorm(t.goalQ);
	return !t.bolt.empty() && !t.nut.empty();
}

int registerPiecesMesh(ExampleScene& scene, const std::vector<Piece>& pieces)
{
	std::vector<float> verts;
	std::vector<int> idx;
	for (const Piece& piece : pieces)
	{
		if (piece.size() < 4) continue;
		b4_AlignedObjectArray<b4_Vector3> pts;
		for (const V3& p : piece) pts.push_back(b4_MakeVector3((float)p.x, (float)p.y, (float)p.z));
		b4_ConvexUtility util;
		if (!util.initializePolyhedralFeatures(&pts[0], pts.size(), true)) continue;
		for (int f = 0; f < util.m_faces.size(); ++f)
		{
			const auto& face = util.m_faces[f];
			if (face.m_indices.size() < 3) continue;
			const float nx = face.m_plane[0], ny = face.m_plane[1], nz = face.m_plane[2];
			const int base = int(verts.size() / 9);
			for (int j = 0; j < face.m_indices.size(); ++j)
			{
				const auto& v = util.m_vertices[face.m_indices[j]];
				verts.insert(verts.end(), {v.x, v.y, v.z, 1.f, nx, ny, nz, 0.f, 0.f});
			}
			for (int j = 1; j + 1 < face.m_indices.size(); ++j)
				idx.insert(idx.end(), {base, base + j, base + j + 1});
		}
	}
	return scene.registerMesh(verts.data(), int(verts.size() / 9), idx.data(), int(idx.size()));
}
}  // namespace nist

class NistNutBoltSample final : public Example
{
public:
	~NistNutBoltSample() override { cleanup(); }

	void defineParams(ParamList& p) override
	{
		p.addCombo("Part", {"N4", "N8", "N12", "N16"}, 3, true, "ISO metric nut & bolt size");
		p.addBool("Screw joint", true, true, "Engage self-locking helix joint once threaded");
		p.addButton("Toggle Auto-Demo", "Run full set -> screw down -> unscrew -> lift cycle");
		p.addButton("Tighten (1 turn)", "Twist nut clockwise (or hold T)");
		p.addButton("Unscrew (1 turn)", "Twist nut counter-clockwise (or hold U)");
	}

	void setup(ExampleContext& ctx) override
	{
		cleanup();
		static const char* kParts[4] = {"N4", "N8", "N12", "N16"};
		const int partIdx = std::clamp(ctx.params->getInt("Part", 3), 0, 3);
		const std::string name = kParts[partIdx];

		std::vector<std::string> candidates;
		if (!ctx.dataDir.empty()) candidates.push_back(ctx.dataDir + "/nist_nutbolt/data/" + name + ".txt");
		candidates.push_back("/data/nist_nutbolt/" + name + ".txt");  // Emscripten preloaded FS
		const std::string srcFile = __FILE__;
		const size_t pos = srcFile.find("browser");
		if (pos != std::string::npos)
			candidates.push_back(srcFile.substr(0, pos) + "nist_nutbolt/data/" + name + ".txt");
		candidates.push_back("examples/nist_nutbolt/data/" + name + ".txt");

		bool loaded = false;
		for (const auto& path : candidates)
			if (nist::loadTask(path, m_task)) { loaded = true; break; }
		if (!loaded)
		{
			ctx.statusText = "NIST data not found (" + name + ".txt)";
			return;
		}

		b4_Config cfg;
		cfg.m_maxConvexBodies = 64;
		cfg.m_maxConvexShapes = 4096;
		cfg.m_maxBroadphasePairs = 4096;
		cfg.m_maxContactCapacity = 1 << 16;
		cfg.m_maxFacesPerShape = 64;
		cfg.m_maxConvexVertices = 1 << 17;
		cfg.m_maxConvexIndices = 1 << 20;
		cfg.m_maxConvexUniqueEdges = 1 << 17;
		cfg.m_maxCompoundChildShapes = 8192;

		cudaStreamCreate(&m_stream);
		m_bp = createBroadphase(ctx.solver ? ctx.solver->broadphase : 0, m_stream);
		m_np = new b4_GpuNarrowPhaseCUDA(cfg, m_stream);
		m_pipeline = new b4_GpuRigidBodyPipelineCUDA(m_np, m_bp, cfg, m_stream);
		const float g[3] = {0.f, 0.f, -9.81f};
		m_pipeline->setGravity(g);

		const float fr = std::sqrt(0.5f), tfr = std::sqrt(0.3f);
		auto boxPiece = [](nist::V3 lo, nist::V3 hi) {
			nist::Piece p;
			for (int i = 0; i < 8; ++i)
				p.push_back(nist::v3((i&1)?hi.x:lo.x, (i&2)?hi.y:lo.y, (i&4)?hi.z:lo.z));
			return p;
		};
		auto regPieces = [&](const std::vector<nist::Piece>& pieces) {
			std::vector<int> ids;
			for (const auto& p : pieces)
			{
				std::vector<float> v(4 * p.size());
				for (size_t i = 0; i < p.size(); ++i) { v[4*i]=(float)p[i].x; v[4*i+1]=(float)p[i].y; v[4*i+2]=(float)p[i].z; v[4*i+3]=0.f; }
				const float sc[4] = {1,1,1,1};
				ids.push_back(m_np->registerConvexHullShape(v.data(), 4 * sizeof(float), int(p.size()), sc));
			}
			if (ids.size() == 1) return ids[0];
			b4_AlignedObjectArray<b4_GpuChildShape> ch;
			for (int id : ids) { b4_GpuChildShape c; std::memset(&c, 0, sizeof(c)); c.m_childOrientation[3] = 1.f; c.m_shapeIndex = id; ch.push_back(c); }
			return m_np->registerCompoundShape(&ch);
		};
		auto addB = [&](double m, nist::V3 pos, nist::Q q, int sh, float f) {
			const float pp[4] = {(float)pos.x, (float)pos.y, (float)pos.z, 0.f};
			const float qq[4] = {(float)q.x, (float)q.y, (float)q.z, (float)q.w};
			const int b = m_pipeline->registerPhysicsInstance((float)m, pp, qq, sh, 0, false);
			m_np->getInternalData()->m_bodyBufferCPU->at(b).m_frictionCoeff = f;
			return b;
		};

		const float kBoardHalf[3] = {0.192f, 0.192f, 0.0045f};
		const float kBoardTop = 0.009f;
		const float kTableHalf[3] = {0.6f, 0.6f, 0.05f};

		m_tableBody = addB(0, nist::v3(0, 0, 0), nist::Q{}, regPieces({boxPiece(nist::v3(-kTableHalf[0], -kTableHalf[1], -2*kTableHalf[2]), nist::v3(kTableHalf[0], kTableHalf[1], 0))}), fr);
		m_boardBody = addB(0, nist::v3(0, 0, kBoardTop - kBoardHalf[2]), nist::Q{}, regPieces({boxPiece(nist::v3(-kBoardHalf[0], -kBoardHalf[1], -kBoardHalf[2]), nist::v3(kBoardHalf[0], kBoardHalf[1], kBoardHalf[2]))}), fr);

		std::vector<nist::Piece> boltColPieces;
		for (const auto& p : m_task.bolt)
		{
			double top = -1e300;
			for (const auto& v : p) top = std::max(top, (nist::rotate(m_task.fixtureQ, v) + m_task.fixturePos).z);
			if (top > kBoardTop - 0.001) boltColPieces.push_back(p);
		}
		m_boltBody = addB(0, m_task.fixturePos, m_task.fixtureQ, regPieces(boltColPieces), tfr);

		b4_MassProperties total;
		bool first = true;
		for (const auto& p : m_task.nut)
		{
			std::vector<float> pts;
			for (const auto& v : p) pts.insert(pts.end(), {(float)v.x, (float)v.y, (float)v.z});
			b4_MassProperties mp;
			if (!b4_ComputeConvexHullMass(pts.data(), 3, int(p.size()), 7850.f, mp)) continue;
			if (first) total = mp; else { b4_MassProperties s; b4_AddMass(total, mp, s); total = s; }
			first = false;
		}
		m_com = nist::v3(total.center[0], total.center[1], total.center[2]);
		double iner[3][3], vec[3][3];
		for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) iner[i][j] = total.inertia[3*i + j];
		nist::eigenSym(iner, m_moments, vec);
		const double det = vec[0][0]*(vec[1][1]*vec[2][2]-vec[1][2]*vec[2][1]) - vec[0][1]*(vec[1][0]*vec[2][2]-vec[1][2]*vec[2][0]) + vec[0][2]*(vec[1][0]*vec[2][1]-vec[1][1]*vec[2][0]);
		if (det < 0) for (int i = 0; i < 3; ++i) vec[i][2] = -vec[i][2];
		m_axes = nist::fromColumns(vec);
		std::vector<nist::Piece> nutLocal;
		m_nutRadius = 0.01;
		for (const auto& p : m_task.nut)
		{
			nist::Piece l;
			for (const auto& v : p)
			{
				const nist::V3 lv = nist::rotate(nist::qinv(m_axes), v - m_com);
				m_nutRadius = std::max(m_nutRadius, nist::norm(lv));
				l.push_back(lv);
			}
			nutLocal.push_back(l);
		}
		const int nutShape = regPieces(nutLocal);
		m_np->setCollidableFlags(nutShape, m_np->getCollidableFlags(nutShape) | B4_COLLIDABLE_NO_CONTACT_RECYCLING);
		m_nutBody = addB(total.mass, m_task.goalPos + m_com, m_axes, nutShape, tfr);
		m_np->getInternalData()->m_inertiaBufferCPU->at(m_nutBody).m_initInvInertia.setValue(
			(float)(1.0/m_moments[0]), 0, 0, 0, (float)(1.0/m_moments[1]), 0, 0, 0, (float)(1.0/m_moments[2]));
		m_np->writeAllBodiesToGpu();
		m_bp->writeAabbsToGpu();

		m_np->setSpeculativeDistances(0.001f, m_np->getSphereSpeculativeDistance());
		auto o = m_pipeline->getPgsContactSolver()->getOptions();
		o.substeps = 8;
		o.contactHertz = 120.f;
		o.linearSlop = 0.0002f;
		o.restOffset = 0.00004f;
		o.staticContactErp = 0.f;
		o.twistFriction = 0.1f;
		o.contactRecycling = true;
		o.maxManifoldsPerPair = 8;
		o.reductionCells = 8;
		o.jointHertz = 120.f;
		o.jointDampingRatio = 2.f;
		m_pipeline->getPgsContactSolver()->setOptions(o);

		// Place nut right above bolt tip at matching phase
		placeAboveTip();

		// Visuals
		const int tableVis = ctx.scene->registerBox(kTableHalf[0], kTableHalf[1], kTableHalf[2]);
		const int boardVis = ctx.scene->registerBox(kBoardHalf[0], kBoardHalf[1], kBoardHalf[2]);
		const int boltVis = nist::registerPiecesMesh(*ctx.scene, m_task.bolt);
		const int nutVis = nist::registerPiecesMesh(*ctx.scene, nutLocal);
		ctx.scene->setShapeMaterial(boltVis, MaterialType::Metal, 0.22f);
		ctx.scene->setShapeMaterial(nutVis, MaterialType::Metal, 0.16f);

		auto toVec = [](nist::V3 p) { return Vec3((float)p.x, (float)p.y, (float)p.z); };
		auto toQuat = [](nist::Q q) { return Quat((float)q.x, (float)q.y, (float)q.z, (float)q.w); };
		ctx.scene->addInstance(tableVis, Vec3(0, 0, -kTableHalf[2]), Quat(), Vec3(0.42f, 0.44f, 0.48f));
		ctx.scene->addInstance(boardVis, Vec3(0, 0, kBoardTop - kBoardHalf[2]), Quat(), Vec3(0.28f, 0.38f, 0.50f));
		ctx.scene->addInstance(boltVis, toVec(m_task.fixturePos), toQuat(m_task.fixtureQ), Vec3(0.72f, 0.75f, 0.80f));
		const auto np = bodyPose(m_nutBody);
		m_nutInst = ctx.scene->addInstance(nutVis, toVec(np.first), toQuat(np.second), Vec3(0.88f, 0.68f, 0.28f));
		ctx.scene->bindBodyInstance(m_nutBody, m_nutInst);
		ctx.scene->commitTransforms();

		const double tipZ = m_task.fixturePos.z + m_task.thread[4];
		ctx.scene->setCamera(Vec3((float)m_task.fixturePos.x, (float)m_task.fixturePos.y, float(0.5*(kBoardTop + tipZ))),
							 std::max(0.055f, float(3.2 * (tipZ - kBoardTop))), 38.f, -24.f, 2, 0.001f, 10.f);
		ctx.scene->setLightPosition(Vec3(-3.5f, -4.5f, 9.0f));
		ctx.scene->setShadowMapWorldSize(0.35f);
	}

	void step(ExampleContext& ctx, float) override
	{
		if (!m_pipeline) return;
		if (ctx.params->consumeButton("Toggle Auto-Demo"))
		{
			if (m_autoStage == 0) startAuto();
			else stopHand();
		}
		if (ctx.params->consumeButton("Tighten (1 turn)")) { m_autoStage = 0; m_pulseSteps = 120; m_pulseDir = 1.0; }
		if (ctx.params->consumeButton("Unscrew (1 turn)")) { m_autoStage = 0; m_pulseSteps = 120; m_pulseDir = -1.0; }

		double rate = 0.0;
		if (ctx.isKeyDown('t') || ctx.isKeyDown('e')) rate += 1.0;
		if (ctx.isKeyDown('u') || ctx.isKeyDown('q')) rate -= 1.0;
		if (m_pulseSteps > 0) { rate = m_pulseDir; m_pulseSteps--; }

		const float dt = (1.f / 60.f) / 2.f;
		for (int sub = 0; sub < 2; ++sub)
		{
			if (m_autoStage != 0) tickAuto(dt);
			else if (rate != 0.0)
			{
				if (!m_holding) { grabNut(partFrame().first + nist::rotate(partFrame().second, nist::v3(0, 0, m_task.thread[7])), true); m_autoKeyGrab = true; }
				m_twistRate = rate;
			}
			else if (m_autoKeyGrab) { releaseHand(); m_autoKeyGrab = false; }
			else m_twistRate = 0.0;

			handBeforeStep(dt);
			m_pipeline->stepSimulation(dt);
			readback();
		}

		if (!ctx.scene->syncBodiesFromGpu(m_np->getBodiesGpu(), 4, m_stream))
		{
			const auto np = bodyPose(m_nutBody);
			ctx.scene->setTransform(m_nutInst, Vec3((float)np.first.x, (float)np.first.y, (float)np.first.z),
									Quat((float)np.second.x, (float)np.second.y, (float)np.second.z, (float)np.second.w));
			ctx.scene->commitTransforms();
		}
		ctx.bodyCount = 4;
		ctx.contactCount = m_np->getNumContactsGpu();

		const auto pf = partFrame();
		const double seat = m_task.goalPos.z + m_task.thread[6] - 0.009;
		const double aboveMm = 1000.0 * ((pf.first.z - m_task.goalPos.z) + seat);
		char buf[128];
		std::snprintf(buf, sizeof(buf), "%s | height %.1f mm %s", m_task.name.c_str(), aboveMm,
					  aboveMm < 0.4 ? "(seated!)" : "");
		ctx.statusText = buf;

		if (m_holding && ctx.solver->showDebugLines)
		{
			const auto hp = heldPoint();
			ctx.scene->drawLine(Vec3((float)hp.x, (float)hp.y, (float)hp.z),
								Vec3((float)m_anchor.x, (float)m_anchor.y, (float)m_anchor.z),
								m_twistRate != 0 ? Vec3(1.f, 0.55f, 0.1f) : Vec3(0.2f, 0.95f, 0.45f), 3.f);
		}
	}

	void teardown(ExampleContext&) override { cleanup(); }

	bool onPick(ExampleContext&, Vec3 ro, Vec3 rd, float& hitDist) override
	{
		if (!m_pipeline) return false;
		const auto np = bodyPose(m_nutBody);
		const nist::V3 oc = nist::v3(ro.x - np.first.x, ro.y - np.first.y, ro.z - np.first.z);
		const nist::V3 d = nist::v3(rd.x, rd.y, rd.z);
		const double b = nist::dot(oc, d);
		const double r = std::max(m_nutRadius * 1.6, 0.012);
		const double disc = b*b - (nist::dot(oc, oc) - r*r);
		if (disc < 0) return false;
		const double t = -b - std::sqrt(disc);
		if (t <= 0) return false;
		hitDist = float(t);
		m_autoStage = 0;
		m_pulseSteps = 0;
		m_autoKeyGrab = false;
		grabNut(nist::v3(ro.x + rd.x * t, ro.y + rd.y * t, ro.z + rd.z * t), false);
		return true;
	}

	void onDrag(ExampleContext&, Vec3 ro, Vec3 rd, float hitDist) override
	{
		if (m_holding && m_twistRate == 0.0)
			m_anchor = nist::v3(ro.x + rd.x * hitDist, ro.y + rd.y * hitDist, ro.z + rd.z * hitDist);
	}

	void onRelease(ExampleContext&) override { if (!m_autoKeyGrab && m_autoStage == 0) releaseHand(); }

	const char* helpText() const override
	{
		return "Right-drag nut to move it. Hold T/E to tighten, U/Q to unscrew, or click 'Toggle Auto-Demo'.";
	}

private:
	void cleanup()
	{
		releaseHand();
		delete m_pipeline; delete m_np; delete m_bp;
		if (m_stream) cudaStreamDestroy(m_stream);
		m_pipeline = nullptr; m_np = nullptr; m_bp = nullptr; m_stream = nullptr;
		m_autoStage = 0; m_pulseSteps = 0; m_autoKeyGrab = false;
	}

	void readback() { cudaStreamSynchronize(m_stream); m_np->readbackAllBodiesToCpu(); }

	std::pair<nist::V3, nist::Q> bodyPose(int b) const
	{
		const auto& rb = m_np->getBodiesCpu()[b];
		return {nist::v3(rb.m_pos.x, rb.m_pos.y, rb.m_pos.z), nist::qnorm({rb.m_quat.x, rb.m_quat.y, rb.m_quat.z, rb.m_quat.w})};
	}

	std::pair<nist::V3, nist::Q> partFrame() const
	{
		const auto b = bodyPose(m_nutBody);
		const nist::Q r = nist::qmul(b.second, nist::qinv(m_axes));
		return {b.first - nist::rotate(r, m_com), r};
	}

	void placeAboveTip()
	{
		readback();
		const double P = m_task.thread[0], tip = m_task.thread[4], z0 = m_task.thread[6];
		const double tipZ = m_task.fixturePos.z + tip;
		const double k = std::ceil((tipZ + 0.002 - (m_task.goalPos.z + z0)) / P);
		const double deg = (m_task.name.size() == 2) ? 94.1803683297539 : 30.83370017170477;
		const nist::V3 orig = m_task.goalPos + nist::v3(0, 0, k * P);
		const nist::Q rot = nist::qmul(m_task.goalQ, nist::rotZ(deg * kPi / 180.0));
		b4_RigidBodyData rb = m_np->getBodiesCpu()[m_nutBody];
		const nist::V3 p = orig + nist::rotate(rot, m_com);
		const nist::Q q = nist::qnorm(nist::qmul(rot, m_axes));
		rb.m_pos.x = (float)p.x; rb.m_pos.y = (float)p.y; rb.m_pos.z = (float)p.z;
		rb.m_quat.x = (float)q.x; rb.m_quat.y = (float)q.y; rb.m_quat.z = (float)q.z; rb.m_quat.w = (float)q.w;
		rb.m_linVel.x = rb.m_linVel.y = rb.m_linVel.z = 0.f;
		rb.m_angVel.x = rb.m_angVel.y = rb.m_angVel.z = 0.f;
		cudaMemcpy(m_np->getBodiesGpu() + m_nutBody, &rb, sizeof(rb), cudaMemcpyHostToDevice);
		readback();
	}

	nist::V3 heldPoint() const
	{
		const auto b = bodyPose(m_nutBody);
		return b.first + nist::rotate(b.second, m_pivot);
	}

	void releaseHand()
	{
		if (m_handUid >= 0 && m_pipeline)
		{
			m_pipeline->removeConstraintByUid(m_handUid);
			m_pipeline->writeAllInstancesToGpu();
		}
		m_handUid = -1; m_holding = m_hinge = false; m_twistRate = 0.0;
	}

	void stopHand() { m_autoStage = 0; releaseHand(); }

	void grabNut(nist::V3 pt, bool asHinge)
	{
		releaseHand();
		const auto b = bodyPose(m_nutBody);
		m_pivot = nist::rotate(nist::qinv(b.second), pt - b.first);
		const float pa[3] = {(float)m_pivot.x, (float)m_pivot.y, (float)m_pivot.z};
		const float pb[3] = {(float)pt.x, (float)pt.y, (float)pt.z};
		if (asHinge)
		{
			const nist::V3 ax = nist::rotate(nist::qinv(b.second), nist::v3(0, 0, 1));
			const float aa[3] = {(float)ax.x, (float)ax.y, (float)ax.z}, ab[3] = {0, 0, 1};
			m_handUid = m_pipeline->createHingeConstraint(m_nutBody, m_tableBody, pa, pb, aa, ab, 1e30f);
		}
		else
			m_handUid = m_pipeline->createPoint2PointConstraint(m_nutBody, m_tableBody, pa, pb, 1e30f);
		m_pipeline->writeAllInstancesToGpu();
		m_holding = true; m_hinge = asHinge; m_anchor = pt; m_grabQ = b.second; m_angle = m_lastYaw = m_cmd = 0;
		auto o = m_pipeline->getPgsContactSolver()->getOptions();
		o.jointHertz = asHinge ? 120.f : 20.f;
		m_pipeline->getPgsContactSolver()->setOptions(o);
		const nist::V3 vert = nist::rotate(nist::qinv(b.second), nist::v3(0, 0, 1));
		const double I = m_moments[0]*vert.x*vert.x + m_moments[1]*vert.y*vert.y + m_moments[2]*vert.z*vert.z;
		m_torque = 0.05 * I * std::pow(2 * kPi * o.jointHertz, 2);
	}

	void handBeforeStep(double dt)
	{
		if (!m_holding) return;
		const nist::V3 hp = heldPoint();
		if (m_twistRate != 0.0 && !m_hinge)
		{
			const double r = m_twistRate;
			grabNut(hp, true);
			m_twistRate = r;
		}
		nist::V3 target = m_anchor;
		if (m_hinge && m_twistRate != 0.0)
		{
			const double om = 2 * kPi * 120.0;
			m_anchor = target = hp - nist::v3(0, 0, 2.0 * 9.81 / (om * om));
		}
		const float pb[3] = {(float)target.x, (float)target.y, (float)target.z};
		m_pipeline->setConstraintPivotB(m_handUid, pb);
		if (m_hinge)
		{
			const nist::Q rel = nist::qmul(bodyPose(m_nutBody).second, nist::qinv(m_grabQ));
			const double yaw = -2.0 * std::atan2(rel.z, rel.w);
			double d = std::fmod(yaw - m_lastYaw + kPi, 2 * kPi);
			if (d < 0) d += 2 * kPi;
			m_angle += d - kPi;
			m_lastYaw = yaw;
			m_cmd = std::clamp(m_cmd + 2 * kPi * m_twistRate * dt, m_angle - 0.3, m_angle + 0.3);
			const float pos = (float)m_cmd, vel = (float)(2 * kPi * m_twistRate);
			m_pipeline->setHingeMotors(1, &m_handUid, &pos, &vel, 0.2f,
									   (float)(m_torque * (m_twistRate < 0 ? 4.0 : 1.0)), true);
		}
	}

	void startAuto()
	{
		placeAboveTip();
		const double P = m_task.thread[0], tip = m_task.thread[4], z0 = m_task.thread[6], z1 = m_task.thread[7];
		const double k = std::ceil((m_task.fixturePos.z + tip + 0.002 - (m_task.goalPos.z + z0)) / P);
		m_autoP0 = m_task.goalPos + nist::v3(0, 0, k * P + z1);
		m_autoP1 = m_autoP0 - nist::v3(0, 0, k * P + 0.002);
		grabNut(m_autoP0, false);
		m_autoStage = 1; m_autoStep = 0; m_autoTotal = 120;
	}

	void tickAuto(double)
	{
		const double u = double(++m_autoStep) / double(m_autoTotal);
		if (m_autoStage == 1)
		{
			m_anchor = m_autoP0 + (m_autoP1 - m_autoP0) * std::min(1.0, 1.5 * u);
			if (m_autoStep >= m_autoTotal)
			{
				const double toGo = std::max(0.006, (partFrame().first.z - m_task.goalPos.z) + (m_task.goalPos.z + m_task.thread[6] - 0.009));
				m_autoStage = 2; m_autoStep = 0; m_autoTotal = int(std::lround((toGo / m_task.thread[0] + 1.5) * 120.0));
				m_twistRate = 1.0;
			}
		}
		else if (m_autoStage == 2 && m_autoStep >= m_autoTotal) { m_twistRate = 0.0; m_autoStage = 3; m_autoStep = 0; m_autoTotal = 72; }
		else if (m_autoStage == 3 && m_autoStep >= m_autoTotal) { m_autoStage = 4; m_autoStep = 0; m_autoTotal = 600; m_twistRate = -1.0; }
		else if (m_autoStage == 4 && m_autoStep >= m_autoTotal) { stopHand(); }
	}

	nist::TaskData m_task;
	cudaStream_t m_stream = nullptr;
	b4_GpuBroadphaseInterfaceCUDA* m_bp = nullptr;
	b4_GpuNarrowPhaseCUDA* m_np = nullptr;
	b4_GpuRigidBodyPipelineCUDA* m_pipeline = nullptr;
	int m_tableBody = -1, m_boardBody = -1, m_boltBody = -1, m_nutBody = -1, m_nutInst = -1;
	nist::V3 m_com, m_pivot, m_anchor, m_autoP0, m_autoP1;
	nist::Q m_axes, m_grabQ;
	double m_moments[3]{1, 1, 1}, m_nutRadius = 0.01, m_torque = 0, m_twistRate = 0, m_angle = 0, m_lastYaw = 0, m_cmd = 0;
	int m_handUid = -1, m_autoStage = 0, m_autoStep = 0, m_autoTotal = 1, m_pulseSteps = 0;
	double m_pulseDir = 0;
	bool m_holding = false, m_hinge = false, m_autoKeyGrab = false;
};

}  // namespace

void registerNistNutBoltSample()
{
	ExampleRegistry::global().add(
		"Complex Shapes & Precision", "NIST Nut & Bolt",
		"Threaded ISO metric nut & bolt (N4-N16) with interactive twisting hand",
		[]() -> std::unique_ptr<Example> { return std::make_unique<NistNutBoltSample>(); });
}

}  // namespace b4
