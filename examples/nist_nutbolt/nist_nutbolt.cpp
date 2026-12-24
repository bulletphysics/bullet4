// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
nist_nutbolt: the NIST assembly board's nuts on their bolts, headless, on Bullet 4's CPU or CUDA backend - a port of
metamorphysics_prev's nist_board_dat.py --check (its nut checks; the board's pegs, connectors and gears left out).

	nist_nutbolt [--tasks N4,N8,N12,N16] [--data DIR] [--phase DEG] [--threads N] [--speculative M] [--slop M]
				 [--rest-offset M] [--substeps N] [--contact-hertz HZ] [--no-screw]

Each nut (mjfit's ISO thread as convex pieces, 0.1 mm between facing flanks: export_nist_nutbolt.py) is set over its
bolt's tip at a thread phase, set onto the tip by a hand, screwed down to the board, unscrewed and lifted off. The hand
is the Python's: a soft ball joint to the table pulled toward its anchor, then, while twisting, a hinge about the
vertical whose servo turns the nut at 1 turn/s and whose anchor follows the nut down its bolt, pressing gently. The
nut passes if it reached the board, came off the bolt and its exact overlap (separating axes of the convex pieces) with
the bolt, the board and the table stayed under 0.2 mm.

The screw joint (the Python's Screw; --no-screw turns it off): once the contacts have the nut threaded - a pitch or
more down its bolt, straight, on its axis and on the helix for AGREE steps - two soft point joints between points on
the nut's axis and targets on the bolt's take it over from its contacts with the bolt. Each step the targets go to the
helix's height for the nut's turn (the turn drives the height: an ISO thread is self-locking); they start where the
nut is and blend onto the helix in 0.15 s, then the nut's contacts with its bolt go off (collision filters). Joint
friction holds the turn (more when seated); loosened near the tip, the contacts take the nut back. Not ported: DAT.
*/
#include "bullet4/broadphase/gpu_sap_broadphase_cuda.h"
#include "bullet4/collision/narrow_phase/config.h"
#include "bullet4/collision/narrow_phase/convex_utility.h"
#include "bullet4/geometry/mass_properties.h"
#include "bullet4/rigidbody/gpu_narrow_phase_cuda.h"
#include "bullet4/rigidbody/gpu_narrow_phase_internal_data_cuda.h"
#include "bullet4/rigidbody/gpu_pgs_contact_solver_cuda.h"
#include "bullet4/rigidbody/gpu_rigid_body_pipeline_cuda.h"
#include "bullet4/shared/collidable.h"

#include "demo_viewer.h"
#include "visualizer/opengl/tiny_path_tracer_panel.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace
{
// --- the physics (nist_board_dat.py's) ----------------------------------------------------------------------------
const float kFrameDt = 1.f / 60.f;
const int kStepsPerFrame = 2;  //	collision detections a frame: 120 Hz
const float kDt = kFrameDt / kStepsPerFrame;
float gSpeculative = 0.001f;  //	[m] convex speculative contact distance
const float kHoldHertz = 120.f;  //	the hand's hinge (twisting)
const float kBallHertz = 20.f;	 //	the hand's ball joint (holding, setting a part down)
int gSubsteps = 8;
float gContactHertz = 120.f, gLinearSlop = 0.0002f, gRestOffset = 0.00004f;
const float kFriction = 0.5f, kThreadFriction = 0.3f;	//	pair frictions (each body gets the square root)
const float kNutDensity = 7850.f;
// --- the hand
const float kPress = 2.f;			//	[g] while twisting, the hinge presses the part down with this times its weight
const float kSpinDamping = 6.f;		//	[1/s] the ball joint's hold takes turning off what it holds
const float kFeedForward = 1.f;		//	the ball joint's pivot leads the cursor by this share of the hold's lag
const float kFeedSmooth = 0.03f;	//	[s]
const float kHoldPush = 6.f;		//	[g] the ball joint pushes or pulls the part with at most this times its weight
const float kTwistRate = 1.f;		//	[turns/s]
const float kTwistTilt = 0.05f;		//	[rad] the twist's torque: what turns the part this far against the hold's spring
const float kTwistLoosen = 4.f;		//	loosening twists with this times the torque
const float kTwistLead = 0.3f;		//	[rad] the twist's servo aims at most this far ahead of the part
const float kTwistGain = 0.2f;		//	the servo's position gain
// --- the board
const float kBoardHalf[3] = {0.192f, 0.192f, 0.0045f};
const float kBoardTop = 0.009f;
const float kTableHalf[3] = {0.6f, 0.6f, 0.05f};
const float kLimit = 0.0002f;  //	[m] the deepest overlap the check allows
const float kGravity = 9.81f;
bool gScrew = true;
const float kPi = 3.14159265358979f;

// --- small math -----------------------------------------------------------------------------------------------------
struct V3
{
	double x = 0, y = 0, z = 0;
};
V3 v3(double x, double y, double z) { return V3{x, y, z}; }
V3 operator+(V3 a, V3 b) { return v3(a.x + b.x, a.y + b.y, a.z + b.z); }
V3 operator-(V3 a, V3 b) { return v3(a.x - b.x, a.y - b.y, a.z - b.z); }
V3 operator*(V3 a, double s) { return v3(a.x * s, a.y * s, a.z * s); }
double dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
V3 cross(V3 a, V3 b) { return v3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); }
double norm(V3 a) { return std::sqrt(dot(a, a)); }
struct Q
{
	double x = 0, y = 0, z = 0, w = 1;
};
Q qmul(Q a, Q b)
{
	return Q{a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y, a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
			 a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w, a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z};
}
Q qinv(Q q) { return Q{-q.x, -q.y, -q.z, q.w}; }
V3 rotate(Q q, V3 v)
{
	const V3 u = v3(q.x, q.y, q.z), t = cross(u, v) * 2.0;
	return v + t * q.w + cross(u, t);
}
Q qnormalize(Q q)
{
	const double n = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
	return Q{q.x / n, q.y / n, q.z / n, q.w / n};
}
Q rotZ(double angle) { return Q{0, 0, std::sin(angle / 2), std::cos(angle / 2)}; }
//	The rotation whose matrix has these columns (a proper rotation).
Q fromColumns(const double m[3][3])  // m[row][col]
{
	Q q;
	const double t = m[0][0] + m[1][1] + m[2][2];
	if (t > 0)
	{
		const double s = std::sqrt(t + 1.0) * 2;
		q = Q{(m[2][1] - m[1][2]) / s, (m[0][2] - m[2][0]) / s, (m[1][0] - m[0][1]) / s, 0.25 * s};
	}
	else if (m[0][0] > m[1][1] && m[0][0] > m[2][2])
	{
		const double s = std::sqrt(1.0 + m[0][0] - m[1][1] - m[2][2]) * 2;
		q = Q{0.25 * s, (m[0][1] + m[1][0]) / s, (m[0][2] + m[2][0]) / s, (m[2][1] - m[1][2]) / s};
	}
	else if (m[1][1] > m[2][2])
	{
		const double s = std::sqrt(1.0 + m[1][1] - m[0][0] - m[2][2]) * 2;
		q = Q{(m[0][1] + m[1][0]) / s, 0.25 * s, (m[1][2] + m[2][1]) / s, (m[0][2] - m[2][0]) / s};
	}
	else
	{
		const double s = std::sqrt(1.0 + m[2][2] - m[0][0] - m[1][1]) * 2;
		q = Q{(m[0][2] + m[2][0]) / s, (m[1][2] + m[2][1]) / s, 0.25 * s, (m[1][0] - m[0][1]) / s};
	}
	return qnormalize(q);
}

//	Eigen-decomposition of a symmetric 3x3 matrix (Jacobi): values, and vectors as the columns of vec.
void eigenSymmetric(double a[3][3], double values[3], double vec[3][3])
{
	for (int i = 0; i < 3; i++)
		for (int j = 0; j < 3; j++)
			vec[i][j] = i == j ? 1.0 : 0.0;
	for (int sweep = 0; sweep < 64; sweep++)
	{
		const double off = a[0][1] * a[0][1] + a[0][2] * a[0][2] + a[1][2] * a[1][2];
		if (off < 1e-30)
			break;
		for (int p = 0; p < 2; p++)
			for (int q = p + 1; q < 3; q++)
			{
				if (std::fabs(a[p][q]) < 1e-300)
					continue;
				const double theta = (a[q][q] - a[p][p]) / (2 * a[p][q]);
				const double t = (theta >= 0 ? 1.0 : -1.0) / (std::fabs(theta) + std::sqrt(theta * theta + 1));
				const double c = 1 / std::sqrt(t * t + 1), s = t * c;
				for (int k = 0; k < 3; k++)
				{
					const double akp = a[k][p], akq = a[k][q];
					a[k][p] = c * akp - s * akq;
					a[k][q] = s * akp + c * akq;
				}
				for (int k = 0; k < 3; k++)
				{
					const double apk = a[p][k], aqk = a[q][k];
					a[p][k] = c * apk - s * aqk;
					a[q][k] = s * apk + c * aqk;
				}
				for (int k = 0; k < 3; k++)
				{
					const double vkp = vec[k][p], vkq = vec[k][q];
					vec[k][p] = c * vkp - s * vkq;
					vec[k][q] = s * vkp + c * vkq;
				}
			}
	}
	for (int i = 0; i < 3; i++)
		values[i] = a[i][i];
}

// --- the exported data ----------------------------------------------------------------------------------------------
typedef std::vector<V3> Piece;
struct TaskData
{
	std::string name;
	double thread[9] = {};	//	P crest root head tip minor z0 z1 flat
	V3 fixturePos, goalPos;
	Q fixtureQ, goalQ;
	std::vector<Piece> bolt, nut;
};

bool loadTask(const std::string& path, TaskData& t)
{
	std::ifstream in(path);
	if (!in)
		return false;
	std::string key;
	auto pieces = [&](std::vector<Piece>& out) {
		int n = 0;
		in >> n;
		out.resize((size_t)n);
		for (Piece& p : out)
		{
			std::string word;
			int count = 0;
			in >> word >> count;
			p.resize((size_t)count);
			for (V3& v : p)
				in >> v.x >> v.y >> v.z;
		}
	};
	while (in >> key)
	{
		if (key == "task")
			in >> t.name;
		else if (key == "thread")
			for (double& v : t.thread)
				in >> v;
		else if (key == "fixture")
			in >> t.fixturePos.x >> t.fixturePos.y >> t.fixturePos.z >> t.fixtureQ.x >> t.fixtureQ.y >> t.fixtureQ.z >>
				t.fixtureQ.w;
		else if (key == "goal")
			in >> t.goalPos.x >> t.goalPos.y >> t.goalPos.z >> t.goalQ.x >> t.goalQ.y >> t.goalQ.z >> t.goalQ.w;
		else if (key == "bolt")
			pieces(t.bolt);
		else if (key == "nut")
			pieces(t.nut);
	}
	t.fixtureQ = qnormalize(t.fixtureQ);
	t.goalQ = qnormalize(t.goalQ);
	return !t.bolt.empty() && !t.nut.empty();
}

// --- the exact overlap (nist_board_dat.py's Hull and overlap) -------------------------------------------------------
struct Hull
{
	std::vector<V3> v, n, e;  //	vertices, face normals, edge directions (in the body's frame)
	V3 c;
	double r = 0;
};

Hull makeHull(const Piece& piece)
{
	Hull h;
	h.v = piece;
	b4_AlignedObjectArray<b4_Vector3> pts;
	for (const V3& p : piece)
		pts.push_back(b4_MakeVector3((float)p.x, (float)p.y, (float)p.z));
	b4_ConvexUtility util;
	util.initializePolyhedralFeatures(&pts[0], pts.size(), true);
	for (int f = 0; f < util.m_faces.size(); f++)
		h.n.push_back(v3(util.m_faces[f].m_plane[0], util.m_faces[f].m_plane[1], util.m_faces[f].m_plane[2]));
	for (int k = 0; k < util.m_uniqueEdges.size(); k++)
	{
		V3 d = v3(util.m_uniqueEdges[k].x, util.m_uniqueEdges[k].y, util.m_uniqueEdges[k].z);
		const double l = norm(d);
		if (l > 1e-12)
			h.e.push_back(d * (1.0 / l));
	}
	V3 lo = piece[0], hi = piece[0];
	for (const V3& p : piece)
	{
		lo = v3(std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z));
		hi = v3(std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z));
	}
	h.c = (lo + hi) * 0.5;
	for (const V3& p : piece)
		h.r = std::max(h.r, norm(p - h.c));
	return h;
}

struct Pose
{
	V3 p;
	Q q;
};

//	How deep two convex hulls overlap (> 0; <= 0: apart), by the separating-axis test.
double overlap(const Hull& a, const Pose& pa, const Hull& b, const Pose& pb)
{
	std::vector<V3> va(a.v.size()), vb(b.v.size());
	for (size_t i = 0; i < a.v.size(); i++)
		va[i] = rotate(pa.q, a.v[i]) + pa.p;
	for (size_t i = 0; i < b.v.size(); i++)
		vb[i] = rotate(pb.q, b.v[i]) + pb.p;
	auto along = [&](V3 axis) {
		double aMin = 1e300, aMax = -1e300, bMin = 1e300, bMax = -1e300;
		for (const V3& p : va)
		{
			const double d = dot(p, axis);
			aMin = std::min(aMin, d);
			aMax = std::max(aMax, d);
		}
		for (const V3& p : vb)
		{
			const double d = dot(p, axis);
			bMin = std::min(bMin, d);
			bMax = std::max(bMax, d);
		}
		return std::min(aMax - bMin, bMax - aMin);
	};
	double best = 1e300;
	for (const V3& n : a.n)
		if ((best = std::min(best, along(rotate(pa.q, n)))) <= 0)
			return best;
	for (const V3& n : b.n)
		if ((best = std::min(best, along(rotate(pb.q, n)))) <= 0)
			return best;
	for (const V3& ea : a.e)
		for (const V3& eb : b.e)
		{
			V3 axis = cross(rotate(pa.q, ea), rotate(pb.q, eb));
			const double l = norm(axis);
			if (l > 1e-6 && (best = std::min(best, along(axis * (1.0 / l)))) <= 0)
				return best;
		}
	return best;
}

struct Body
{
	int index = -1;
	std::vector<Hull> hulls;
	V3 centre;
	double radius = 0;
	void bound()
	{
		V3 lo = hulls[0].c, hi = hulls[0].c;
		for (const Hull& h : hulls)
		{
			lo = v3(std::min(lo.x, h.c.x), std::min(lo.y, h.c.y), std::min(lo.z, h.c.z));
			hi = v3(std::max(hi.x, h.c.x), std::max(hi.y, h.c.y), std::max(hi.z, h.c.z));
		}
		centre = (lo + hi) * 0.5;
		for (const Hull& h : hulls)
			radius = std::max(radius, norm(h.c - centre) + h.r);
	}
};

Piece box(V3 lo, V3 hi)
{
	Piece p;
	for (int i = 0; i < 8; i++)
		p.push_back(v3((i & 1) ? hi.x : lo.x, (i & 2) ? hi.y : lo.y, (i & 4) ? hi.z : lo.z));
	return p;
}

// --- the world ------------------------------------------------------------------------------------------------------
struct World
{
	cudaStream_t stream = nullptr;
	b4_GpuSapBroadphaseCUDA* bp = nullptr;
	b4_GpuNarrowPhaseCUDA* np = nullptr;
	b4_GpuRigidBodyPipelineCUDA* pipeline = nullptr;
	TaskData task;
	Body table, board, bolt, nut;
	std::vector<Piece> boltVisualPieces, nutVisualPieces;
	int nutShape = -1;
	double mass = 0, moments[3] = {};
	V3 com;	 //	the nut's centre of mass in its part frame
	Q axes;	 //	its principal axes (the body's frame in the part's)
	double time = 0, stepSeconds = 0;
	long long steps = 0;
	const b4_RigidBodyData* bodies = nullptr;

	~World()
	{
		delete pipeline;
		delete np;
		delete bp;
		if (stream)
			cudaStreamDestroy(stream);
	}

	int registerPieces(const std::vector<Piece>& pieces)
	{
		std::vector<int> ids;
		for (const Piece& p : pieces)
		{
			std::vector<float> v(4 * p.size());
			for (size_t i = 0; i < p.size(); i++)
			{
				v[4 * i] = (float)p[i].x;
				v[4 * i + 1] = (float)p[i].y;
				v[4 * i + 2] = (float)p[i].z;
				v[4 * i + 3] = 0.f;
			}
			const float scale[4] = {1.f, 1.f, 1.f, 1.f};
			ids.push_back(np->registerConvexHullShape(v.data(), 4 * sizeof(float), (int)p.size(), scale));
		}
		if (ids.size() == 1)
			return ids[0];
		b4_AlignedObjectArray<b4_GpuChildShape> children;
		for (int id : ids)
		{
			b4_GpuChildShape c;
			memset(&c, 0, sizeof(c));
			c.m_childOrientation[3] = 1.f;
			c.m_shapeIndex = id;
			children.push_back(c);
		}
		return np->registerCompoundShape(&children);
	}

	int addBody(double m, V3 pos, Q q, int shape, float friction)
	{
		const float p[4] = {(float)pos.x, (float)pos.y, (float)pos.z, 0.f};
		const float o[4] = {(float)q.x, (float)q.y, (float)q.z, (float)q.w};
		const int b = pipeline->registerPhysicsInstance((float)m, p, o, shape, 0, false);
		np->getInternalData()->m_bodyBufferCPU->at(b).m_frictionCoeff = friction;
		return b;
	}

	bool build(const TaskData& t)
	{
		task = t;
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
		cudaStreamCreate(&stream);
		bp = new b4_GpuSapBroadphaseCUDA(stream);
		np = new b4_GpuNarrowPhaseCUDA(cfg, stream);
		pipeline = new b4_GpuRigidBodyPipelineCUDA(np, bp, cfg, stream);
		const float g[3] = {0.f, 0.f, -kGravity};
		pipeline->setGravity(g);
		const float friction = std::sqrt(kFriction), threadFriction = std::sqrt(kThreadFriction);

		//	the table (body 0, the hand's anchor) and the board
		const Piece tableBox = box(v3(-kTableHalf[0], -kTableHalf[1], -2 * kTableHalf[2]), v3(kTableHalf[0], kTableHalf[1], 0));
		table.hulls.push_back(makeHull(tableBox));
		table.bound();
		table.index = addBody(0, v3(0, 0, 0), Q{}, registerPieces({tableBox}), friction);
		const Piece boardBox = box(v3(-kBoardHalf[0], -kBoardHalf[1], -kBoardHalf[2]), v3(kBoardHalf[0], kBoardHalf[1], kBoardHalf[2]));
		board.hulls.push_back(makeHull(boardBox));
		board.bound();
		board.index = addBody(0, v3(0, 0, kBoardTop - kBoardHalf[2]), Q{}, registerPieces({boardBox}), friction);

		//	the bolt (static; its head and the thread inside the board left to the board)
		std::vector<Piece> boltPieces;
		for (const Piece& p : t.bolt)
		{
			double top = -1e300;
			for (const V3& v : p)
				top = std::max(top, (rotate(t.fixtureQ, v) + t.fixturePos).z);
			if (top > kBoardTop - 0.001)
				boltPieces.push_back(p);
		}
		for (const Piece& p : boltPieces)
			bolt.hulls.push_back(makeHull(p));
		boltVisualPieces = t.bolt;  // include bolt head for visualization
		bolt.bound();
		bolt.index = addBody(0, t.fixturePos, t.fixtureQ, registerPieces(boltPieces), threadFriction);

		//	the nut: its mass properties, its pieces in its principal frame
		b4_MassProperties total;
		bool first = true;
		for (const Piece& p : t.nut)
		{
			std::vector<float> pts;
			for (const V3& v : p)
			{
				pts.push_back((float)v.x);
				pts.push_back((float)v.y);
				pts.push_back((float)v.z);
			}
			b4_MassProperties m;
			if (!b4_ComputeConvexHullMass(pts.data(), 3, (int)p.size(), kNutDensity, m))
				continue;
			if (first)
				total = m;
			else
			{
				b4_MassProperties sum;
				b4_AddMass(total, m, sum);
				total = sum;
			}
			first = false;
		}
		mass = total.mass;
		com = v3(total.center[0], total.center[1], total.center[2]);
		double inertia[3][3], vec[3][3];
		for (int i = 0; i < 3; i++)
			for (int j = 0; j < 3; j++)
				inertia[i][j] = total.inertia[3 * i + j];
		eigenSymmetric(inertia, moments, vec);
		const double det = vec[0][0] * (vec[1][1] * vec[2][2] - vec[1][2] * vec[2][1]) -
						   vec[0][1] * (vec[1][0] * vec[2][2] - vec[1][2] * vec[2][0]) +
						   vec[0][2] * (vec[1][0] * vec[2][1] - vec[1][1] * vec[2][0]);
		if (det < 0)
			for (int i = 0; i < 3; i++)
				vec[i][2] = -vec[i][2];
		axes = fromColumns(vec);
		std::vector<Piece> local;
		for (const Piece& p : t.nut)
		{
			Piece l;
			for (const V3& v : p)
				l.push_back(rotate(qinv(axes), v - com));
			local.push_back(l);
		}
		for (const Piece& p : local)
			nut.hulls.push_back(makeHull(p));
		nutVisualPieces = local;
		nut.bound();
		nutShape = registerPieces(local);
		//	(a turning nut's recycled manifolds would lag behind its thread)
		np->setCollidableFlags(nutShape, np->getCollidableFlags(nutShape) | B4_COLLIDABLE_NO_CONTACT_RECYCLING);
		//	beside the board, lying on the table
		const V3 start = v3(-kBoardHalf[0] - 0.045, 0, 0.0003 - t.thread[6]);
		nut.index = addBody(mass, start + com, axes, nutShape, threadFriction);
		auto& inertiaData = np->getInternalData()->m_inertiaBufferCPU->at(nut.index);
		inertiaData.m_initInvInertia.setValue((float)(1 / moments[0]), 0, 0, 0, (float)(1 / moments[1]), 0, 0, 0,
											  (float)(1 / moments[2]));
		np->writeAllBodiesToGpu();
		bp->writeAabbsToGpu();

		//	the settings
		np->setSpeculativeDistances(gSpeculative, np->getSphereSpeculativeDistance());
		b4_GpuPgsContactSolverCUDA::Options o = pipeline->getPgsContactSolver()->getOptions();
		o.substeps = gSubsteps;
		o.contactHertz = gContactHertz;
		o.linearSlop = gLinearSlop;
		o.restOffset = gRestOffset;
		o.staticContactErp = 0.f;
		o.twistFriction = 0.1f;
		o.contactRecycling = true;
		o.maxManifoldsPerPair = 8;
		o.reductionCells = 8;
		o.jointHertz = kHoldHertz;
		o.jointDampingRatio = 2.f;
		pipeline->getPgsContactSolver()->setOptions(o);
		readback();
		return true;
	}

	void setJointHertz(float hertz)
	{
		b4_GpuPgsContactSolverCUDA::Options o = pipeline->getPgsContactSolver()->getOptions();
		if (o.jointHertz != hertz)
		{
			o.jointHertz = hertz;
			pipeline->getPgsContactSolver()->setOptions(o);
		}
	}
	float jointHertz() const { return pipeline->getPgsContactSolver()->getOptions().jointHertz; }

	void readback()
	{
		cudaStreamSynchronize(stream);
		np->readbackAllBodiesToCpu();
		bodies = np->getBodiesCpu();
	}
	Pose pose(int b) const
	{
		const b4_RigidBodyData& rb = bodies[b];
		return Pose{v3(rb.m_pos.x, rb.m_pos.y, rb.m_pos.z), qnormalize(Q{rb.m_quat.x, rb.m_quat.y, rb.m_quat.z, rb.m_quat.w})};
	}
	void writeBody(int b, const b4_RigidBodyData& rb)
	{
		cudaMemcpy(np->getBodiesGpu() + b, &rb, sizeof(rb), cudaMemcpyHostToDevice);
	}

	//	The nut's part frame now (origin, rotation), and placing it there at rest.
	Pose partFrame() const
	{
		const Pose b = pose(nut.index);
		const Q r = qmul(b.q, qinv(axes));
		return Pose{b.p - rotate(r, com), r};
	}
	void place(V3 origin, Q rotation)
	{
		b4_RigidBodyData rb = bodies[nut.index];
		const V3 p = origin + rotate(rotation, com);
		const Q q = qnormalize(qmul(rotation, axes));
		rb.m_pos.x = (float)p.x;
		rb.m_pos.y = (float)p.y;
		rb.m_pos.z = (float)p.z;
		rb.m_quat.x = (float)q.x;
		rb.m_quat.y = (float)q.y;
		rb.m_quat.z = (float)q.z;
		rb.m_quat.w = (float)q.w;
		rb.m_linVel.x = rb.m_linVel.y = rb.m_linVel.z = 0.f;
		rb.m_angVel.x = rb.m_angVel.y = rb.m_angVel.z = 0.f;
		writeBody(nut.index, rb);
		readback();
	}

	//	The nut's deepest overlap with the other bodies [m] (exact; slow: for checks).
	double overlaps() const
	{
		const Pose pn = pose(nut.index);
		double worst = 0;
		for (const Body* other : {&bolt, &board, &table})
		{
			const Pose po = pose(other->index);
			if (norm(rotate(pn.q, nut.centre) + pn.p - rotate(po.q, other->centre) - po.p) > nut.radius + other->radius)
				continue;
			for (const Hull& ha : nut.hulls)
			{
				const V3 ca = rotate(pn.q, ha.c) + pn.p;
				for (const Hull& hb : other->hulls)
					if (norm(ca - rotate(po.q, hb.c) - po.p) <= ha.r + hb.r)
						worst = std::max(worst, overlap(ha, pn, hb, po));
			}
		}
		return worst;
	}

	//	How far the nut is from its place: (words, done).
	bool status(char* words, size_t size) const
	{
		const Pose f = partFrame();
		const V3 rel = rotate(qinv(task.goalQ), f.p - task.goalPos);
		const V3 axis = rotate(f.q, v3(0, 0, 1));
		const double tilt = std::acos(std::max(-1.0, std::min(1.0, dot(axis, rotate(task.goalQ, v3(0, 0, 1)))))) * 180 / kPi;
		const double lateral = std::hypot(rel.x, rel.y);
		const double seat = task.goalPos.z + task.thread[6] - kBoardTop;
		const double above = rel.z + seat;
		words[0] = 0;
		if (lateral < 0.0015 && tilt < 5 && above < 0.03)
		{
			if (above < 0.0003)
			{
				snprintf(words, size, "screwed down");
				return true;
			}
			snprintf(words, size, "on its bolt, %4.1f mm to go", 1000 * above);
		}
		return false;
	}
};

// --- the hand (nist_board_dat.py's Hand) ----------------------------------------------------------------------------
struct Hand
{
	World& w;
	int uid = -1;
	bool holding = false, hinge = false;
	V3 pivot, anchor, lastAnchor, anchorVelocity;
	bool haveLastAnchor = false;
	Q grabRotation;
	double angle = 0, lastYaw = 0, command = 0, torque = 0, twistRate = 0;

	explicit Hand(World& world) : w(world) {}

	V3 heldPoint() const
	{
		const Pose b = w.pose(w.nut.index);
		return b.p + rotate(b.q, pivot);
	}

	void release()
	{
		if (uid >= 0)
		{
			w.pipeline->removeConstraintByUid(uid);
			w.pipeline->writeAllInstancesToGpu();
		}
		uid = -1;
		holding = hinge = false;
		twistRate = 0;
	}

	//	upright: the hinge's axis is the nut's own (z) axis, which the hold then turns to the vertical
	void grab(V3 point, bool asHinge, bool upright = false)
	{
		release();
		const Pose b = w.pose(w.nut.index);
		pivot = rotate(qinv(b.q), point - b.p);
		const float pa[3] = {(float)pivot.x, (float)pivot.y, (float)pivot.z};
		const float pb[3] = {(float)point.x, (float)point.y, (float)point.z};
		asHinge = asHinge || upright;
		if (asHinge)
		{
			const V3 axis = upright ? rotate(qinv(w.axes), v3(0, 0, 1)) : rotate(qinv(b.q), v3(0, 0, 1));
			const float aa[3] = {(float)axis.x, (float)axis.y, (float)axis.z}, ab[3] = {0.f, 0.f, 1.f};
			uid = w.pipeline->createHingeConstraint(w.nut.index, w.table.index, pa, pb, aa, ab, 1e30f);
		}
		else
			uid = w.pipeline->createPoint2PointConstraint(w.nut.index, w.table.index, pa, pb, 1e30f);
		w.pipeline->writeAllInstancesToGpu();
		holding = true;
		hinge = asHinge;
		anchor = point;
		haveLastAnchor = false;
		anchorVelocity = V3{};
		grabRotation = b.q;
		angle = lastYaw = command = 0;
		const float hertz = asHinge ? kHoldHertz : kBallHertz;
		w.setJointHertz(hertz);
		const V3 vertical = rotate(qinv(b.q), v3(0, 0, 1));	 //	(in the principal frame)
		const double inertia = w.moments[0] * vertical.x * vertical.x + w.moments[1] * vertical.y * vertical.y +
							   w.moments[2] * vertical.z * vertical.z;
		torque = kTwistTilt * inertia * std::pow(2 * kPi * hertz, 2);
		if (hinge)
			motor(0, 0);
	}

	void regrab(bool upright = false)
	{
		const V3 point = heldPoint(), keep = anchor;
		const double rate = twistRate;
		grab(point, true, upright);
		anchor = keep;
		twistRate = rate;
	}

	void twist(double rate)
	{
		twistRate = rate;
		if (rate != 0 && holding && !hinge)
			regrab();
	}

	double turned()
	{
		const Q r = qmul(w.pose(w.nut.index).q, qinv(grabRotation));
		const double yaw = -2.0 * std::atan2(r.z, r.w);
		double d = std::fmod(yaw - lastYaw + kPi, 2 * kPi);
		if (d < 0)
			d += 2 * kPi;
		angle += d - kPi;
		lastYaw = yaw;
		return angle;
	}

	void motor(double rate, double dt)
	{
		const double t = turned();
		command = std::min(std::max(command + 2 * kPi * rate * dt, t - kTwistLead), t + kTwistLead);
		const float position = (float)command, velocity = (float)(2 * kPi * rate);
		w.pipeline->setHingeMotors(1, &uid, &position, &velocity, kTwistGain,
								   (float)(torque * (rate < 0 ? kTwistLoosen : 1.0)), true);
	}

	V3 pivotFor(V3 target, V3 held, double dt, bool follow)
	{
		const V3 last = haveLastAnchor ? lastAnchor : target;
		lastAnchor = target;
		haveLastAnchor = true;
		if (follow)
			anchorVelocity = V3{};
		else
			anchorVelocity = anchorVelocity + ((target - last) * (1.0 / dt) - anchorVelocity) * (1.0 - std::exp(-dt / kFeedSmooth));
		const double h = dt / gSubsteps;
		const double om = 2 * kPi * std::min((double)w.jointHertz(), 0.25 / h);
		const double rate = h * om * om / (1 + h * om * (2 * 2.0 + h * om));
		V3 p = target;
		const V3 d = p - held;
		const double n = norm(d), reach = kHoldPush * kGravity / (om * om);
		if (n > reach)
			p = held + d * (reach / n);
		return p + anchorVelocity * (kFeedForward / rate);
	}

	void setPivot(V3 p)
	{
		const float v[3] = {(float)p.x, (float)p.y, (float)p.z};
		w.pipeline->setConstraintPivotB(uid, v);
	}

	void beforeStep(double dt)
	{
		if (!holding)
			return;
		const V3 held = heldPoint();
		if (!hinge)
		{
			setPivot(pivotFor(anchor, held, dt, false));
			//	the ball joint's hold takes turning off what it holds
			b4_RigidBodyData rb = w.bodies[w.nut.index];
			const float k = std::exp(-kSpinDamping * (float)dt);
			rb.m_angVel.x *= k;
			rb.m_angVel.y *= k;
			rb.m_angVel.z *= k;
			w.writeBody(w.nut.index, rb);
			return;
		}
		V3 target = anchor;
		if (twistRate != 0)
		{
			const double om = 2 * kPi * w.jointHertz();
			anchor = target = held - v3(0, 0, kPress * kGravity / (om * om));
		}
		setPivot(pivotFor(target, held, dt, twistRate != 0));
		motor(twistRate, dt);
	}
};

// --- the screw joint (nist_board_dat.py's Screw) --------------------------------------------------------------------
struct Screw
{
	static constexpr double kEngageDepth = 1.0;	 //	[pitches] of thread below the bolt's tip, at least, to engage
	static constexpr double kReleaseDepth = 0.8;	 //	[pitches] loosened to less than this, the contacts take it back
	static constexpr double kMaxTilt = 4.0;		 //	[deg]
	static constexpr double kMaxOffset = 0.0003;	 //	[m] its axis from the bolt's
	static constexpr double kMaxResidual = 0.25;	 //	[pitches] off the helix
	static constexpr int kAgree = 6;				 //	steps the tests hold before engaging
	static constexpr double kBlend = 0.15;		 //	[s] the targets' move from the nut's axis onto the helix
	static constexpr float kHertz = 240.f;		 //	the joints' own softness
	static constexpr float kDamping = 1.f;
	static constexpr double kRunFriction = 0.3;	 //	the thread's friction torque, times the hand's tightening torque
	static constexpr double kSeatFriction = 2.0;	 //	the seated nut's
	static constexpr unsigned kAll = 0x7FFFFFFFu;
	enum State
	{
		CONTACT,
		BLEND,
		SCREW
	};

	World& w;
	Hand& hand;
	double P, heights[2], tipZ, seatH, torque;
	V3 gp, axis;
	Q gq;
	int uids[2] = {-1, -1};
	State state = CONTACT;
	int agree = 0, seated = -1;  //	(-1: not yet known)
	double phi = 0, lastPhi = 0, res = 0, t = 0, seatPhi = 0;
	V3 offsets[2];
	int engagements = 0;
	double screwedSeconds = 0;

	Screw(World& world, Hand& h) : w(world), hand(h)
	{
		const TaskData& task = w.task;
		P = task.thread[0];
		heights[0] = task.thread[6];
		heights[1] = task.thread[7];
		tipZ = task.fixturePos.z + task.thread[4];
		gp = task.goalPos;
		gq = task.goalQ;
		axis = rotate(gq, v3(0, 0, 1));
		seatH = kBoardTop - (gp.z + heights[0]);
		const V3 vertical = rotate(qinv(w.axes), v3(0, 0, 1));	//	(in the principal frame)
		const double inertia = w.moments[0] * vertical.x * vertical.x + w.moments[1] * vertical.y * vertical.y +
							   w.moments[2] * vertical.z * vertical.z;
		torque = kTwistTilt * inertia * std::pow(2 * kPi * kHoldHertz, 2);
		const Pose f = w.partFrame();
		for (int k = 0; k < 2; k++)
		{
			const V3 pivot = rotate(qinv(w.axes), v3(0, 0, heights[k]) - w.com);
			const V3 target = f.p + rotate(f.q, v3(0, 0, heights[k]));
			const float pa[3] = {(float)pivot.x, (float)pivot.y, (float)pivot.z};
			const float pb[3] = {(float)target.x, (float)target.y, (float)target.z};
			uids[k] = w.pipeline->createPoint2PointConstraint(w.nut.index, w.table.index, pa, pb, 1e30f);
		}
		w.pipeline->writeAllInstancesToGpu();
		for (int uid : uids)
		{
			w.pipeline->setJointSoftness(uid, kHertz, kDamping);
			w.pipeline->setConstraintEnabled(uid, false);
		}
	}

	~Screw()
	{
		release();
		for (int uid : uids)
			if (uid >= 0)
				w.pipeline->removeConstraintByUid(uid);
		w.pipeline->writeAllInstancesToGpu();
	}

	static double wrap(double a)
	{
		double d = std::fmod(a + kPi, 2 * kPi);
		if (d < 0)
			d += 2 * kPi;
		return d - kPi;
	}

	//	The nut about its bolt: its part frame, its turn phi in (-pi, pi], its tilt [deg] and its axis's offset [m].
	void coordinates(Pose& f, double& turn, double& tilt, double& offset) const
	{
		f = w.partFrame();
		const Q r = qmul(f.q, qinv(gq));
		turn = wrap(2.0 * std::atan2(r.z, r.w));
		tilt = std::acos(std::max(-1.0, std::min(1.0, dot(rotate(f.q, v3(0, 0, 1)), axis)))) * 180 / kPi;
		const V3 mid = f.p + rotate(f.q, v3(0, 0, 0.5 * (heights[0] + heights[1]))) - gp;
		offset = norm(mid - axis * dot(mid, axis));
	}

	V3 helixPoint(double h, double turn) const
	{
		const double lift = std::max(P * turn / (2 * kPi) + res, seatH);
		return gp + rotate(gq, v3(0, 0, h)) + axis * lift;
	}

	double depth(const V3& origin) const { return (tipZ - (origin.z + heights[0])) / P; }

	void setTarget(int k, V3 p)
	{
		const float v[3] = {(float)p.x, (float)p.y, (float)p.z};
		w.pipeline->setConstraintPivotB(uids[k], v);
	}

	//	Each nut on its screw collides with everything but its bolt (MuJoCo's rule).
	void updateFilters()
	{
		if (state == SCREW)
		{
			const unsigned b = 1u << 1, m = 1u << 2;
			w.pipeline->setBodyCollisionFilter(w.bolt.index, b, kAll & ~m);
			w.pipeline->setBodyCollisionFilter(w.nut.index, m, kAll & ~b);
		}
		else
		{
			w.pipeline->setBodyCollisionFilter(w.bolt.index, 1u, kAll);
			w.pipeline->setBodyCollisionFilter(w.nut.index, 1u, kAll);
		}
	}

	void friction(bool isSeated)
	{
		const float f = (float)((isSeated ? kSeatFriction : kRunFriction) * torque / 2);
		for (int uid : uids)
			w.pipeline->setJointDissipation(uid, 0.f, f);
		seated = isSeated ? 1 : 0;
	}

	void engage(const Pose& f, double turn, double residual)
	{
		phi = lastPhi = turn;
		res = residual;
		t = 0;
		seatPhi = 2 * kPi * (seatH - res) / P;
		for (int k = 0; k < 2; k++)
		{
			const V3 p = f.p + rotate(f.q, v3(0, 0, heights[k]));
			offsets[k] = p - helixPoint(heights[k], turn);
			setTarget(k, p);
			w.pipeline->setConstraintEnabled(uids[k], true);
		}
		seated = -1;
		friction(false);
		state = BLEND;
		engagements++;
		if (hand.holding && hand.hinge)
			hand.regrab(true);  //	(its hinge then keeps the nut's own axis vertical, as the screw does)
	}

	void release()
	{
		if (state == CONTACT)
			return;
		const State was = state;
		state = CONTACT;
		agree = 0;
		for (int uid : uids)
			w.pipeline->setConstraintEnabled(uid, false);
		if (was == SCREW)
			updateFilters();
	}

	void beforeStep(double dt)
	{
		Pose f;
		double turn, tilt, offset;
		coordinates(f, turn, tilt, offset);
		if (state == CONTACT)
		{
			const double h = dot(f.p - gp, axis);
			const double k = std::round(h / P - turn / (2 * kPi));
			const double turnAbs = turn + 2 * kPi * k;
			const double residual = h - P * turnAbs / (2 * kPi);
			const bool ok = depth(f.p) >= kEngageDepth && tilt <= kMaxTilt && offset <= kMaxOffset &&
							std::fabs(residual) <= kMaxResidual * P;
			agree = ok ? agree + 1 : 0;
			if (agree >= kAgree)
				engage(f, turnAbs, residual);
			return;
		}
		screwedSeconds += dt;
		phi += wrap(turn - phi);
		const double phiNext = 2 * phi - lastPhi;  //	(where this step takes it, at the last step's rate)
		lastPhi = phi;
		const bool isSeated = phiNext <= seatPhi + 1e-3;
		if ((isSeated ? 1 : 0) != seated)
			friction(isSeated);
		t += dt;
		const double x = std::min(t / kBlend, 1.0), a = x * x * (3 - 2 * x);
		for (int k = 0; k < 2; k++)
			setTarget(k, helixPoint(heights[k], phiNext) + offsets[k] * (1 - a));
		if (state == BLEND && a >= 1.0)
		{
			state = SCREW;
			updateFilters();
		}
		if (depth(f.p) < kReleaseDepth)
			release();
	}
};

void stepWorld(World& w, Hand& hand, Screw* screw = nullptr)
{
	if (screw)
		screw->beforeStep(kDt);
	hand.beforeStep(kDt);
	const auto t0 = std::chrono::steady_clock::now();
	w.pipeline->stepSimulation(kDt);
	w.readback();
	w.stepSeconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
	w.steps++;
	w.time += kDt;
}

// --- the script (nist_board_dat.py's Script and check_nut) ----------------------------------------------------------
struct Script
{
	World& w;
	Hand& hand;
	Screw* screw;
	int every;
	double worst = 0;
	Script(World& world, Hand& h, Screw* s, int e) : w(world), hand(h), screw(s), every(e) {}

	template <class Path>
	bool run(const char* label, double seconds, Path path, bool hasPath, double twist)
	{
		const int steps = std::max(1, (int)std::lround(seconds * kStepsPerFrame / kFrameDt));
		hand.twist(twist);
		const auto start = std::chrono::steady_clock::now();
		for (int i = 0; i < steps; i++)
		{
			if (hasPath && hand.holding && twist == 0)
				hand.anchor = path((i + 1.0) / steps);
			stepWorld(w, hand, screw);
			if (i % every == 0 || i == steps - 1)
				worst = std::max(worst, w.overlaps());
		}
		hand.twist(0);
		char words[64];
		const bool done = w.status(words, sizeof(words));
		std::printf("  %-28s worst overlap %6.3f mm   %-28s %-8s (%4.1f s)\n", label, 1000 * worst, words,
					!screw ? "" : screw->state == Screw::SCREW ? "screw" : screw->state == Screw::BLEND ? "blend" : "contact",
					std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
		std::fflush(stdout);
		return done;
	}
	bool run(const char* label, double seconds, double twist = 0)
	{
		return run(label, seconds, [](double) { return V3{}; }, false, twist);
	}
};

struct Result
{
	bool ok, down, off;
	double worst, msPerStep;
	int engagements;
	double screwedSeconds;
};

Result checkNut(World& w, double phaseDeg)
{
	Hand hand(w);
	Screw* screw = gScrew ? new Screw(w, hand) : nullptr;
	Script s(w, hand, screw, 24);
	const TaskData& t = w.task;
	const double P = t.thread[0], tip = t.thread[4], z0 = t.thread[6], z1 = t.thread[7];
	const V3 gp = t.goalPos;
	const double tipZ = t.fixturePos.z + tip;
	const double k = std::ceil((tipZ + 0.002 - (gp.z + z0)) / P);  //	whole pitches above its goal: in the thread's phase
	const Q start = qmul(t.goalQ, rotZ(phaseDeg * kPi / 180));
	w.place(gp + v3(0, 0, k * P), start);
	stepWorld(w, hand, screw);
	const V3 grab = gp + v3(0, 0, k * P + z1);
	hand.grab(grab, false);
	s.run("set it on the bolt", 1.0, [&](double u) { return grab - v3(0, 0, (k * P + 0.002) * std::min(1.0, 1.5 * u)); },
		  true, 0);
	const double seat = gp.z + z0 - kBoardTop;
	const double toGo = (w.partFrame().p.z - gp.z) + seat;
	const bool down = s.run("screw it down", toGo / P / kTwistRate + 1.5, kTwistRate);
	s.run("let go of the twist", 0.3);
	s.run("unscrew it", toGo / P / kTwistRate + 2.5, -kTwistRate);
	const V3 held = hand.heldPoint();
	s.run("lift it off", 1.0, [&](double u) { return held + v3(0, 0, 0.03 * u); }, true, 0);
	const bool off = w.partFrame().p.z + z0 > tipZ + 0.002;
	hand.release();
	Result r;
	r.engagements = screw ? screw->engagements : 0;
	r.screwedSeconds = screw ? screw->screwedSeconds : 0;
	delete screw;
	r.down = down;
	r.off = off;
	r.worst = s.worst;
	r.ok = down && off && s.worst < kLimit;
	r.msPerStep = 1000 * w.stepSeconds / std::max(1LL, w.steps);
	return r;
}

// --- interactive viewer ---------------------------------------------------------------------------------------------
int registerPiecesMesh(TinyGLInstancingRenderer& renderer, const std::vector<Piece>& pieces)
{
	std::vector<float> verts;
	std::vector<int> indices;
	for (const Piece& piece : pieces)
	{
		if (piece.size() < 4) continue;
		b4_AlignedObjectArray<b4_Vector3> pts;
		for (const V3& p : piece)
			pts.push_back(b4_MakeVector3((float)p.x, (float)p.y, (float)p.z));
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
				const b4_Vector3& v = util.m_vertices[face.m_indices[j]];
				verts.push_back(v.x);
				verts.push_back(v.y);
				verts.push_back(v.z);
				verts.push_back(1.f);
				verts.push_back(nx);
				verts.push_back(ny);
				verts.push_back(nz);
				verts.push_back(0.f);
				verts.push_back(0.f);
			}
			for (int j = 1; j + 1 < face.m_indices.size(); ++j)
			{
				indices.push_back(base);
				indices.push_back(base + j);
				indices.push_back(base + j + 1);
			}
		}
	}
	return renderer.register_shape(verts.data(), int(verts.size() / 9), indices.data(), int(indices.size()),
								   B3_GL_TRIANGLES, -1);
}

struct InteractiveDemo
{
	enum Stage { Idle, SetOnBolt, ScrewDown, HoldSeated, Unscrew, LiftOff };
	Stage stage = Idle;
	int step = 0, totalSteps = 1;
	V3 p0, p1;
	double toGo = 0;

	void stop(Hand& hand)
	{
		if (stage != Idle)
		{
			stage = Idle;
			hand.twist(0);
			hand.release();
		}
	}

	void start(World& w, Hand& hand, Screw* screw, double phaseDeg)
	{
		stop(hand);
		if (screw) screw->release();
		const TaskData& t = w.task;
		const double P = t.thread[0], tip = t.thread[4], z0 = t.thread[6], z1 = t.thread[7];
		const V3 gp = t.goalPos;
		const double tipZ = t.fixturePos.z + tip;
		const double k = std::ceil((tipZ + 0.002 - (gp.z + z0)) / P);
		w.place(gp + v3(0, 0, k * P), qmul(t.goalQ, rotZ(phaseDeg * kPi / 180)));
		stepWorld(w, hand, screw);
		p0 = gp + v3(0, 0, k * P + z1);
		p1 = p0 - v3(0, 0, k * P + 0.002);
		hand.grab(p0, false);
		stage = SetOnBolt;
		step = 0;
		totalSteps = std::max(1, (int)std::lround(1.0 * kStepsPerFrame / kFrameDt));
	}

	void tick(World& w, Hand& hand)
	{
		if (stage == Idle) return;
		const TaskData& t = w.task;
		const double P = t.thread[0], z0 = t.thread[6];
		const double u = double(++step) / double(totalSteps);
		if (stage == SetOnBolt)
		{
			const double s = std::min(1.0, 1.5 * u);
			hand.anchor = p0 + (p1 - p0) * s;
			if (step >= totalSteps)
			{
				const double seat = t.goalPos.z + z0 - kBoardTop;
				toGo = std::max(0.005, (w.partFrame().p.z - t.goalPos.z) + seat);
				stage = ScrewDown;
				step = 0;
				totalSteps = std::max(1, (int)std::lround((toGo / P / kTwistRate + 1.5) * kStepsPerFrame / kFrameDt));
				hand.twist(kTwistRate);
			}
		}
		else if (stage == ScrewDown)
		{
			if (step >= totalSteps)
			{
				hand.twist(0);
				stage = HoldSeated;
				step = 0;
				totalSteps = std::max(1, (int)std::lround(0.6 * kStepsPerFrame / kFrameDt));
			}
		}
		else if (stage == HoldSeated)
		{
			if (step >= totalSteps)
			{
				stage = Unscrew;
				step = 0;
				totalSteps = std::max(1, (int)std::lround((toGo / P / kTwistRate + 2.5) * kStepsPerFrame / kFrameDt));
				hand.twist(-kTwistRate);
			}
		}
		else if (stage == Unscrew)
		{
			if (step >= totalSteps)
			{
				hand.twist(0);
				p0 = hand.heldPoint();
				p1 = p0 + v3(0, 0, 0.03);
				hand.grab(p0, false);
				stage = LiftOff;
				step = 0;
				totalSteps = std::max(1, (int)std::lround(1.0 * kStepsPerFrame / kFrameDt));
			}
		}
		else if (stage == LiftOff)
		{
			hand.anchor = p0 + (p1 - p0) * u;
			if (step >= totalSteps)
			{
				hand.release();
				stage = Idle;
			}
		}
	}

	const char* name() const
	{
		switch (stage)
		{
			case SetOnBolt: return "auto: set on bolt";
			case ScrewDown: return "auto: screwing down";
			case HoldSeated: return "auto: seated";
			case Unscrew: return "auto: unscrewing";
			case LiftOff: return "auto: lifting off";
			default: return "manual";
		}
	}
};

static bool raySphereHit(const b4_Vector3& o, const b4_Vector3& d, const V3& c, double r, double& tOut)
{
	const V3 oc = v3(o.x - c.x, o.y - c.y, o.z - c.z);
	const V3 dir = v3(d.x, d.y, d.z);
	const double b = dot(oc, dir);
	const double cc = dot(oc, oc) - r * r;
	const double disc = b * b - cc;
	if (disc < 0) return false;
	const double t = -b - std::sqrt(disc);
	tOut = t > 0 ? t : (-b + std::sqrt(disc));
	return tOut > 0;
}

int runInteractive(const std::string& dataDir, const std::vector<std::string>& partList, int startIdx,
				   double phaseOpt, const ViewerOptions& vo)
{
	auto defaultPhase = [](const std::string& t) { return t.size() == 2 ? 94.1803683297539 : 30.83370017170477; };

	ViewerOptions o = vo;
	if (o.width == 1920 && o.height == 1080) { o.width = 1440; o.height = 900; }

	demo::Viewer app("Bullet 4: NIST Nut & Bolt", o, 64);
	app.set_up_axis(2);
	app.set_background_color(0.14f, 0.16f, 0.20f);
	auto& renderer = *app.m_renderer;
	const float lightPos[3] = {-0.35f, -0.45f, 0.90f};
	renderer.set_light_position(lightPos);
	renderer.set_shadow_map_world_size(0.35f);

	demo::CameraControls controls(app, true, 0.015f);
	auto& camera = *renderer.get_active_camera();
	camera.set_camera_up_axis(2);
	camera.set_camera_yaw(38.f);
	camera.set_camera_pitch(-24.f);

	int currentIdx = std::max(0, std::min(startIdx, int(partList.size()) - 1));
	std::unique_ptr<World> world;
	std::unique_ptr<Hand> hand;
	std::unique_ptr<Screw> screw;
	InteractiveDemo autoDemo;
	int instIds[4] = {-1, -1, -1, -1};  // table, board, bolt, nut

	bool paused = false;
	bool keyTighten = false, keyUnscrew = false;
	bool autoGrabForKey = false;
	bool mouseHolding = false;
	double grabDepth = 0.08;
	int pendingSwitch = -1;
	bool pendingResetTip = false;
	bool pendingResetTable = false;
	bool pendingToggleAuto = false;
	bool pendingTogglePT = false;

	auto placeAboveTip = [&](World& w, Screw* s) {
		if (s) s->release();
		const TaskData& t = w.task;
		const double P = t.thread[0], tip = t.thread[4], z0 = t.thread[6];
		const double tipZ = t.fixturePos.z + tip;
		const double k = std::ceil((tipZ + 0.002 - (t.goalPos.z + z0)) / P);
		const double deg = phaseOpt >= 0 ? phaseOpt : defaultPhase(t.name);
		w.place(t.goalPos + v3(0, 0, k * P), qmul(t.goalQ, rotZ(deg * kPi / 180)));
	};

	auto loadPart = [&](int idx) -> bool {
		TaskData t;
		if (!loadTask(dataDir + "/" + partList[idx] + ".txt", t))
		{
			std::fprintf(stderr, "Cannot load %s/%s.txt\n", dataDir.c_str(), partList[idx].c_str());
			return false;
		}
		if (hand) autoDemo.stop(*hand);
		screw.reset();
		hand.reset();
		world = std::make_unique<World>();
		world->build(t);
		hand = std::make_unique<Hand>(*world);
		if (gScrew) screw = std::make_unique<Screw>(*world, *hand);
		placeAboveTip(*world, screw.get());
		keyTighten = keyUnscrew = autoGrabForKey = mouseHolding = false;

		renderer.remove_all_instances();
		const int tableShape = app.register_cube_shape(kTableHalf[0], kTableHalf[1], kTableHalf[2], -1, 1);
		const int boardShape = app.register_cube_shape(kBoardHalf[0], kBoardHalf[1], kBoardHalf[2], -1, 1);
		const int boltShape = registerPiecesMesh(renderer, world->boltVisualPieces);
		const int nutShape = registerPiecesMesh(renderer, world->nutVisualPieces);
		renderer.set_shape_material(boltShape, TINY_MATERIAL_METAL, 0.22f, TINY::TinyVector3f(0, 0, 0));
		renderer.set_shape_material(nutShape, TINY_MATERIAL_METAL, 0.16f, TINY::TinyVector3f(0, 0, 0));

		const TINY::TinyVector3f tableColor(0.26f, 0.27f, 0.30f);
		const TINY::TinyVector3f boardColor(0.20f, 0.28f, 0.38f);
		const TINY::TinyVector3f boltColor(0.72f, 0.75f, 0.80f);
		const TINY::TinyVector3f nutColor(0.88f, 0.68f, 0.28f);
		const TINY::TinyVector3f one(1.f, 1.f, 1.f);

		auto reg = [&](int bodyIdx, int shapeId, const TINY::TinyVector3f& color, float zShift = 0.f) {
			const Pose p = world->pose(bodyIdx);
			const TINY::TinyVector3f pos((float)p.p.x, (float)p.p.y, (float)p.p.z + zShift);
			const TINY::TinyQuaternionf orn((float)p.q.x, (float)p.q.y, (float)p.q.z, (float)p.q.w);
			return renderer.register_graphics_instance(shapeId, pos, orn, color, one);
		};
		// Table box collision spans [-2*kTableHalf[2], 0], so center its cube at -kTableHalf[2].
		instIds[0] = reg(world->table.index, tableShape, tableColor, -kTableHalf[2]);
		instIds[1] = reg(world->board.index, boardShape, boardColor);
		instIds[2] = reg(world->bolt.index, boltShape, boltColor);
		instIds[3] = reg(world->nut.index, nutShape, nutColor);
		renderer.write_transforms();

		const double tipZ = t.fixturePos.z + t.thread[4];
		const double midZ = 0.5 * (kBoardTop + tipZ);
		camera.set_camera_target_position((float)t.fixturePos.x, (float)t.fixturePos.y, (float)midZ);
		const float dist = std::max(0.055f, float(3.2 * (tipZ - kBoardTop)));
		camera.set_camera_distance(dist);
		currentIdx = idx;
		return true;
	};

	if (!loadPart(currentIdx)) return 2;

	app.m_window->set_keyboard_callback2([&](int key, int down) {
		if (key == TINY_KEY_ESCAPE && down) { app.m_window->set_request_exit(); return; }
		const int lc = (key >= 0 && key < 128) ? std::tolower(key) : key;
		if (lc == 't' || lc == 'e') { keyTighten = down != 0; return; }
		if (lc == 'u' || lc == 'q') { keyUnscrew = down != 0; return; }
		if (!down) return;
		if (lc == ' ') paused = !paused;
		else if (lc == 'r') pendingResetTip = true;
		else if (lc == 'b') pendingResetTable = true;
		else if (lc == 'a') pendingToggleAuto = true;
		else if (lc == 'p') pendingTogglePT = true;
		else if (lc >= '1' && lc <= '4')
		{
			const int k = lc - '1';
			if (k < int(partList.size())) pendingSwitch = k;
		}
	});

	// Panel wraps the callbacks above so it consumes mouse/keys over itself and forwards the rest.
	TinyPathTracerPanel panel(app);
	panel.set_font_scale(1.4f);
	panel.set_choices("part", partList, currentIdx);
	panel.set_help(
		"## Mouse\n"
		"Right-drag\tGrab and move the nut (soft hand)\n"
		"Left-drag\tOrbit camera\n"
		"Middle-drag\tPan camera\n"
		"Wheel\tZoom camera\n"
		"## Nut & Bolt\n"
		"T / E (hold)\tTighten (screw nut down at 1 turn/s)\n"
		"U / Q (hold)\tUnscrew (loosen nut at 1 turn/s)\n"
		"A\tToggle auto-demo (set, screw down, unscrew, lift)\n"
		"R\tReset nut just above bolt tip\n"
		"B\tPlace nut on table beside the board\n"
		"1 - 4\tSwitch part (N4, N8, N12, N16)\n"
		"## Viewer\n"
		"P\tToggle OpenGL3 / CUDA Path Tracer\n"
		"H\tToggle this panel\n"
		"Space\tPause / resume\n"
		"Esc\tQuit\n");

	std::printf("NIST Nut & Bolt interactive viewer (%s)\n"
				"  Right-drag: grab/move nut | Hold T/U: tighten/unscrew | A: auto-demo | R: reset on bolt\n"
				"  1-4: switch N4/N8/N12/N16 | P: toggle path tracer | H: settings/help panel | Space: pause\n",
				partList[currentIdx].c_str());

	demo::FrameCapture capture(o);
	int frame = 0;
	auto lastTitle = demo::Clock::now();

	while (!app.m_window->requested_exit() && (o.steps < 0 || frame < o.steps))
	{
		const int choice = panel.take_choice();
		if (choice >= 0 && choice < int(partList.size())) pendingSwitch = choice;
		if (pendingSwitch >= 0)
		{
			if (loadPart(pendingSwitch)) panel.set_choices("part", partList, currentIdx);
			pendingSwitch = -1;
		}
		if (pendingTogglePT)
		{
			pendingTogglePT = false;
			const bool nextPt = !renderer.path_tracer_enabled();
			const char* dev = std::getenv("B4_PATHTRACER_CUDA_DEVICE");
			renderer.enable_path_tracer(nextPt, dev ? std::stoi(dev) : std::max(0, demo::eglDevice()));
			if (nextPt) renderer.get_path_tracer().scale = o.traceScale;
		}
		if (pendingResetTip)
		{
			pendingResetTip = false;
			autoDemo.stop(*hand);
			hand->release();
			mouseHolding = autoGrabForKey = false;
			placeAboveTip(*world, screw.get());
		}
		if (pendingResetTable)
		{
			pendingResetTable = false;
			autoDemo.stop(*hand);
			hand->release();
			mouseHolding = autoGrabForKey = false;
			if (screw) screw->release();
			const V3 start = v3(-kBoardHalf[0] - 0.045, 0, 0.0003 - world->task.thread[6]);
			world->place(start, Q{});
		}
		if (pendingToggleAuto)
		{
			pendingToggleAuto = false;
			if (autoDemo.stage == InteractiveDemo::Idle)
			{
				mouseHolding = autoGrabForKey = false;
				const double deg = phaseOpt >= 0 ? phaseOpt : defaultPhase(world->task.name);
				autoDemo.start(*world, *hand, screw.get(), deg);
			}
			else
			{
				autoDemo.stop(*hand);
			}
		}

		// Mouse right-drag picking of the nut
		if (controls.pickPressed)
		{
			b4_Vector3 ro, rd;
			if (controls.pressRay(ro, rd))
			{
				const Pose pn = world->pose(world->nut.index);
				const V3 nutC = rotate(pn.q, world->nut.centre) + pn.p;
				double hitT = 0;
				const double grabR = std::max(world->nut.radius * 1.6, 0.012);
				if (raySphereHit(ro, rd, nutC, grabR, hitT))
				{
					autoDemo.stop(*hand);
					autoGrabForKey = false;
					const V3 hitP = v3(ro.x + rd.x * hitT, ro.y + rd.y * hitT, ro.z + rd.z * hitT);
					// Grab near the nut's axis/top if clicked near it so it hangs cleanly.
					const V3 clamped = nutC + (hitP - nutC) * std::min(1.0, world->nut.radius / std::max(1e-6, norm(hitP - nutC)));
					hand->grab(clamped, false);
					grabDepth = hitT;
					mouseHolding = true;
				}
				else
				{
					controls.cancelPick();
				}
			}
		}
		if (mouseHolding)
		{
			if (!controls.grabbing())
			{
				mouseHolding = false;
				if (!keyTighten && !keyUnscrew) hand->release();
			}
			else if (!keyTighten && !keyUnscrew)
			{
				b4_Vector3 ro, rd;
				if (controls.ray(controls.x, controls.y, ro, rd))
				{
					hand->anchor = v3(ro.x + rd.x * grabDepth, ro.y + rd.y * grabDepth, ro.z + rd.z * grabDepth);
				}
			}
		}

		// Keyboard twisting (T/E tighten, U/Q unscrew)
		const double keyRate = (keyTighten ? kTwistRate : 0.0) - (keyUnscrew ? kTwistRate : 0.0);
		if (keyRate != 0.0)
		{
			if (autoDemo.stage != InteractiveDemo::Idle) autoDemo.stop(*hand);
			if (!hand->holding)
			{
				const Pose f = world->partFrame();
				const V3 top = f.p + rotate(f.q, v3(0, 0, world->task.thread[7]));
				hand->grab(top, true, false);
				autoGrabForKey = true;
			}
			hand->twist(keyRate);
		}
		else if (autoDemo.stage == InteractiveDemo::Idle)
		{
			if (hand->twistRate != 0.0) hand->twist(0.0);
			if (autoGrabForKey)
			{
				hand->release();
				autoGrabForKey = false;
			}
		}

		if (!paused)
		{
			for (int s = 0; s < kStepsPerFrame; ++s)
			{
				if (autoDemo.stage != InteractiveDemo::Idle) autoDemo.tick(*world, *hand);
				stepWorld(*world, *hand, screw.get());
			}
		}

		// Update nut visual transform
		{
			const Pose pn = world->pose(world->nut.index);
			renderer.write_single_instance_transform_to_cpu(
				TINY::TinyVector3f((float)pn.p.x, (float)pn.p.y, (float)pn.p.z),
				TINY::TinyQuaternionf((float)pn.q.x, (float)pn.q.y, (float)pn.q.z, (float)pn.q.w),
				instIds[3]);
			renderer.write_transforms();
		}

		renderer.update_camera(2);
		camera.set_camera_frustum_near(0.001f);
		camera.set_camera_frustum_far(10.f);
		app.render();

		// Draw virtual hand tether line when holding
		if (hand->holding && !renderer.path_tracer_enabled())
		{
			const V3 a = hand->heldPoint(), b = hand->anchor;
			const TINY::TinyVector3f pA((float)a.x, (float)a.y, (float)a.z);
			const TINY::TinyVector3f pB((float)b.x, (float)b.y, (float)b.z);
			const TINY::TinyVector3f col = hand->twistRate != 0 ? TINY::TinyVector3f(1.f, 0.55f, 0.1f)
																: TINY::TinyVector3f(0.2f, 0.95f, 0.45f);
			renderer.draw_line(pA, pB, col, 3.f);
		}

		++frame;
		capture.save(frame);

		// Update status text in title & ImGui panel (~6 Hz)
		if (demo::elapsed(lastTitle) > 0.15 || frame == 1)
		{
			lastTitle = demo::Clock::now();
			char words[64] = {};
			world->status(words, sizeof(words));
			const char* mode = !screw ? "no-screw"
							 : screw->state == Screw::SCREW ? "screw"
							 : screw->state == Screw::BLEND ? "blend"
															: "contact";
			char buf[256];
			std::snprintf(buf, sizeof(buf),
						  "NIST %s | %s | %s | %s%s  (H: panel, A: auto, T/U: twist, Right-drag: grab)",
						  world->task.name.c_str(), autoDemo.name(), mode,
						  words[0] ? words : "free", paused ? " [PAUSED]" : "");
			app.m_window->set_window_title(buf);
			std::snprintf(buf, sizeof(buf), "%s  (%s, %s)\n%s",
						  world->task.name.c_str(), mode, autoDemo.name(),
						  words[0] ? words : "free");
			panel.set_status(buf);
		}

		panel.draw();
		app.swap_buffer();
	}

	capture.finish();
	return 0;
}
}  // namespace

int main(int argc, char** argv)
{
	std::string data = std::string(__FILE__).substr(0, std::string(__FILE__).find_last_of("/\\") + 1) + "data";
	std::vector<std::string> tasks = {"N4", "N8", "N12", "N16"};
	double phase = -1;
	int threads = 0;
	bool checkMode = false;
	bool tasksSpecified = false;
	ViewerOptions viewerOpts;
	for (int i = 1; i < argc; i++)
	{
		const std::string a = argv[i];
		auto next = [&]() { return i + 1 < argc ? std::string(argv[++i]) : std::string(); };
		if (a == "--check" || a == "--headless")
			checkMode = true;
		else if (a == "--viewer")
			viewerOpts.pathTracer = (next() == "pathtracer");
		else if (a == "--scale")
			viewerOpts.traceScale = (float)std::atof(next().c_str());
		else if (a == "--width")
			viewerOpts.width = std::atoi(next().c_str());
		else if (a == "--height")
			viewerOpts.height = std::atoi(next().c_str());
		else if (a == "--steps")
			viewerOpts.steps = std::atoi(next().c_str());
		else if (a == "--screenshot")
		{
			viewerOpts.screenshot = next();
			if (viewerOpts.steps < 0) viewerOpts.steps = 2;
		}
		else if (a == "--data")
			data = next();
		else if (a == "--tasks" || a == "--task")
		{
			tasks.clear();
			tasksSpecified = true;
			std::stringstream ss(next());
			std::string t;
			while (std::getline(ss, t, ','))
				if (!t.empty())
					tasks.push_back(t);
		}
		else if (a == "--phase")
			phase = std::atof(next().c_str());
		else if (a == "--threads")
			threads = std::atoi(next().c_str());
		else if (a == "--speculative")
			gSpeculative = (float)std::atof(next().c_str());
		else if (a == "--slop")
			gLinearSlop = (float)std::atof(next().c_str());
		else if (a == "--rest-offset")
			gRestOffset = (float)std::atof(next().c_str());
		else if (a == "--substeps")
			gSubsteps = std::atoi(next().c_str());
		else if (a == "--contact-hertz")
			gContactHertz = (float)std::atof(next().c_str());
		else if (a == "--no-screw")
			gScrew = false;
		else
		{
			std::printf("usage: nist_nutbolt [--check|--headless] [--viewer tiny|pathtracer] [--task N4|N8|N12|N16]\n"
						"                    [--tasks N4,N8,N12,N16] [--data DIR] [--phase DEG] [--threads N]\n"
						"                    [--speculative M] [--slop M] [--rest-offset M] [--substeps N]\n"
						"                    [--contact-hertz HZ] [--no-screw] [--screenshot FILE.png] [--steps N]\n");
			return 2;
		}
	}
#ifdef B4_CPU
	if (threads > 0)
		mmp_cpu::setThreads(threads);
#else
	(void)threads;
#endif
	if (!checkMode)
	{
		// Interactive mode: default to N16 (largest, easiest to see) unless user picked specific task(s).
		const std::vector<std::string> allParts = {"N4", "N8", "N12", "N16"};
		int startIdx = 3;  // N16
		if (tasksSpecified && !tasks.empty())
		{
			auto it = std::find(allParts.begin(), allParts.end(), tasks[0]);
			if (it != allParts.end()) startIdx = int(it - allParts.begin());
			else return runInteractive(data, tasks, 0, phase, viewerOpts);
		}
		return runInteractive(data, allParts, startIdx, phase, viewerOpts);
	}
	//	(nist_board_dat.py's phase: numpy's default_rng(len(task)).uniform(0, 360))
	auto defaultPhase = [](const std::string& t) { return t.size() == 2 ? 94.1803683297539 : 30.83370017170477; };
	std::vector<std::pair<std::string, Result>> results;
	for (const std::string& name : tasks)
	{
		TaskData t;
		if (!loadTask(data + "/" + name + ".txt", t))
		{
			std::printf("%s: no data in %s (run export_nist_nutbolt.py)\n", name.c_str(), data.c_str());
			return 2;
		}
		World w;
		w.build(t);
		std::printf("%s (nut, %.1f g, %zu bolt pieces, %zu nut pieces):\n", name.c_str(), 1000 * w.mass,
					w.bolt.hulls.size(), w.nut.hulls.size());
		const auto t0 = std::chrono::steady_clock::now();
		Result r = checkNut(w, phase >= 0 ? phase : defaultPhase(name));
		const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
		std::printf("  -> %s, %.2f ms/step (%lld steps, %.0f s total)\n", r.ok ? "PASS" : "FAIL", r.msPerStep,
					(long long)w.steps, seconds);
		results.push_back({name, r});
	}
	std::printf("\npart  result  deepest overlap  screwed down  lifted off  ms/step  on the screw\n");
	int failed = 0;
	for (const auto& e : results)
	{
		const Result& r = e.second;
		failed += !r.ok;
		char screwWords[48] = "off";
		if (gScrew)
			snprintf(screwWords, sizeof(screwWords), "%.1f s (%d engagement%s)", r.screwedSeconds, r.engagements,
					 r.engagements == 1 ? "" : "s");
		std::printf("%-5s %-6s  %8.3f mm      %-12s  %-10s  %6.2f   %s\n", e.first.c_str(), r.ok ? "PASS" : "FAIL",
					1000 * r.worst, r.down ? "yes" : "NO", r.off ? "yes" : "NO", r.msPerStep, screwWords);
	}
	std::printf("\n%d of %zu pass (overlap limit %.2f mm)\n", (int)results.size() - failed, results.size(), 1000 * kLimit);
	return failed ? 1 : 0;
}
