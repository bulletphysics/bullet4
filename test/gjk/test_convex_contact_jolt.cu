// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
Jolt's contact generation between two convex shapes (PhysicsSystem::ProcessBodyPair -> ConvexShape::sCollideConvexVsConvex
-> ManifoldBetweenTwoFaces -> PruneContactPoints), the original (convex_contact_jolt_reference.cpp: the Jolt library,
a PhysicsSystem with two bodies and a ContactListener), against its port (bullet4/narrowphase/gjk/convex_contact_jolt.h,
convex_support.h, epa_jolt.h) on the CPU, and the port on the GPU against the port on the CPU.

	test_convex_contact_jolt [--cases N] [--seed S] [--verbose] [--no-gpu] [--workspace-threads N (4096)]

For every ordered pair of the 8 shape types (convex hull, sphere, box, capsule, tapered capsule, cylinder, tapered
cylinder, triangle), N random cases in each category:
	deep		B's center of mass moved from A's towards touching, 0 - 70% of the way (EPA)
	shallow		up to 6 cm of overlap (GJK within the convex radii, or EPA)
	touching	at the touching distance found by bisection (to 2e-5 m)
	specul.		apart by less than the speculative contact distance (0.02 m) along the direction: speculative contacts
	apart		apart by 0.021 .. 0.3 m along the direction: (mostly) no contact
	coincident	the same center of mass (Jolt's initial axis falls back to X, EPA from a 1 or 2 point simplex)
	parallel	axis aligned orientations (multiples of 90 degrees) along an axis: parallel faces, clipping
	far			shallow / speculative, 100 .. 1000 m from the origin
Shapes get Jolt's default convex radius (0.05 m) mostly, sometimes 0 and sometimes 0.1 (ScaleConvexRadius clamps it to
0.05). Hulls are built by Jolt (ConvexHullShapeSettings) and given to the port as points, planes and faces; the port
computes their convex radius (Jolt's mMaxConvexRadius reduced for thin hulls and sharp corners) and shrunk points itself
(prepareHullConvexRadius), which is checked against Jolt's GetConvexRadius.

Checked: the contact or none, the number of points, the normal, the depth and the points on A and B (world space),
bit for bit ("exact"), else the differences (max over the cases) and the cases beyond TOLERANCE ("bad"); on a
difference the CollideShapeResult (sCollideConvexVsConvex's hit, before the manifold) is compared too. The CPU port
runs the original's float operations in the original's order, so it agrees bit for bit (the reference is built with
-ffp-contract=off, so that only Jolt's explicit FMAs fuse: CMakeLists.txt).

The GPU runs every case (the port, convex_contact_gpu.cuh) three times: built with --fmad=false, as Bullet 4 builds the
GJK ports, one pair per thread with the workspace on the stack, and 4096 threads each with a ContactWorkspace in
global memory striding over the pairs; both agree with the CPU bit for bit. Built with nvcc's default --fmad=true
(test_convex_contact_jolt_fmad.cu) a * b + c fuse, the last bits differ and, where such a bit decides a branch (a
point at the edge of the clipping or of the contact distance, touching or not, EPA's convergence), the result can too:
reported, not judged.

The CPU port runs with its workspace on the stack (collideConvexVsConvex without a ContactWorkspace) and again with one
ContactWorkspace reused for every case; the two must agree bit for bit.

The run fails on a case beyond TOLERANCE (CPU against Jolt, or a --fmad=false GPU run against the CPU), a difference
between the CPU's stack and workspace runs, a hull convex radius or center of mass that differs from Jolt's, or a
manifold Jolt gave with B as body 1.
*/
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "bullet4/narrowphase/gjk/convex_contact_jolt.h"
#include "convex_contact_gpu.cuh"
#include "convex_contact_reference.h"

using namespace b4_gjk;

static const double TOLERANCE = 1e-4;  //	m (points, depth) and rad (normal): "bad" beyond this
static const char* TYPE_NAMES[NUM_SHAPE_TYPES] = {"hull", "sphere", "box", "capsule", "tcapsule", "cylinder", "tcylinder", "triangle"};
enum Category
{
	DEEP,
	SHALLOW,
	TOUCHING,
	SPECULATIVE,
	APART,
	COINCIDENT,
	PARALLEL,
	FAR,
	NUM_CATEGORIES
};
static const char* CATEGORY_NAMES[NUM_CATEGORIES] = {"deep", "shallow", "touching", "specul.", "apart", "coincident", "parallel", "far"};

//	A shape of a case: Jolt's and the port's, with the port's hull storage
struct ShapeData
{
	JoltShapeDesc desc = {};
	std::vector<float> rawPoints;
	void* jolt = nullptr;
	JoltShapeInfo info = {};
	SupportShape shape;
	std::vector<float4> points, corePoints;
	std::vector<HullFace> faces;
	std::vector<int> indices;
	bool radiusMatches = true, comMatches = true;

	~ShapeData() { jolt_contact_reference_release_shape(jolt); }
};

struct Case
{
	int typeA, typeB, category;
	std::unique_ptr<ShapeData> a, b;
	float comA[7], comB[7];	 //	center of mass poses (Jolt's, after body creation)
	JoltContact jolt;
	ContactManifold port;
	int stage;
};

//	-- random shapes --------------------------------------------------------------------------------------------------------------

struct Random
{
	std::mt19937 rng;
	double scale = 1.0;	 //	of the shapes' sizes (per case)
	explicit Random(unsigned seed) : rng(seed) {}
	double uniform(double lo, double hi) { return std::uniform_real_distribution<double>(lo, hi)(rng); }
	float length(double lo, double hi) { return float(scale * uniform(lo, hi)); }
	int integer(int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); }
	double gauss() { return std::normal_distribution<double>(0.0, 1.0)(rng); }
	float radius() { double u = uniform(0.0, 1.0); return u < 0.7 ? 0.05f : (u < 0.85 ? 0.0f : 0.1f); }
	Vec3 unitVector()
	{
		double x = gauss(), y = gauss(), z = gauss(), n = std::sqrt(x * x + y * y + z * z);
		return makeVec3(float(x / n), float(y / n), float(z / n));
	}
	Quat rotation()
	{
		double x = gauss(), y = gauss(), z = gauss(), w = gauss(), n = std::sqrt(x * x + y * y + z * z + w * w);
		return makeQuat(float(x / n), float(y / n), float(z / n), float(w / n));
	}
};

//	A rotation by a multiple of 90 degrees about each axis (axis aligned)
static Quat axisAlignedRotation(Random& r)
{
	static const float H = 0.707106781f;
	static const Quat Q[] = {makeQuat(0, 0, 0, 1), makeQuat(H, 0, 0, H), makeQuat(1, 0, 0, 0), makeQuat(0, H, 0, H),
							 makeQuat(0, 1, 0, 0), makeQuat(0, 0, H, H), makeQuat(0, 0, 1, 0), makeQuat(0.5f, 0.5f, 0.5f, 0.5f)};
	return Q[r.integer(0, 7)];
}

static std::unique_ptr<ShapeData> makeShape(int type, Random& r, bool axisAligned)
{
	std::unique_ptr<ShapeData> s(new ShapeData());
	JoltShapeDesc& d = s->desc;
	d.type = type;
	switch (type)
	{
		case SHAPE_POINT_CLOUD:
		{
			int style = axisAligned ? 0 : r.integer(0, 4);
			if (style == 0)
			{
				//	a box's corners (parallel faces)
				float e[3] = {r.length(0.1, 1.0), r.length(0.1, 1.0), r.length(0.1, 1.0)};
				for (int i = 0; i < 8; i++)
					for (int k = 0; k < 3; k++) s->rawPoints.push_back((i >> k) & 1 ? e[k] : -e[k]);
			}
			else
			{
				//	random points in (1) or on (2) an ellipsoid, off center; flat (3: the convex radius limited by the
				//	thickness); few points on a long thin one (4: sharp corners limit the convex radius)
				int n = style == 4 ? r.integer(4, 6) : r.integer(6, 30);
				double rad[3] = {r.length(0.15, 1.0), r.length(0.15, 1.0), r.length(0.15, 1.0)};
				if (style == 3) rad[r.integer(0, 2)] = r.length(0.003, 0.03);
				if (style == 4) rad[0] = r.length(0.02, 0.1), rad[1] = r.length(0.5, 1.5), rad[2] = r.length(0.1, 0.4);
				double off[3] = {r.length(-0.2, 0.2), r.length(-0.2, 0.2), r.length(-0.2, 0.2)};
				for (int i = 0; i < n; i++)
				{
					Vec3 u = r.unitVector();
					double f = style == 1 || style == 3 ? std::cbrt(r.uniform(0.2, 1.0)) : 1.0;
					s->rawPoints.push_back(float(off[0] + f * rad[0] * u.x));
					s->rawPoints.push_back(float(off[1] + f * rad[1] * u.y));
					s->rawPoints.push_back(float(off[2] + f * rad[2] * u.z));
				}
			}
			d.points = s->rawPoints.data();
			d.numPoints = int(s->rawPoints.size() / 3);
			d.convexRadius = r.uniform(0, 1) < 0.7 ? 0.05f : 0.0f;	//	ConvexHullShapeSettings' mMaxConvexRadius
			break;
		}
		case SHAPE_SPHERE:
			d.radius = r.length(0.1, 1.0);
			break;
		case SHAPE_BOX:
			for (int k = 0; k < 3; k++) d.halfExtent[k] = r.length(0.1, 1.0);
			d.convexRadius = r.radius();
			break;
		case SHAPE_CAPSULE:
			d.halfHeight = r.length(0.1, 1.0);
			d.radius = r.length(0.1, 0.6);
			break;
		case SHAPE_TAPERED_CAPSULE:
			d.halfHeight = r.length(0.2, 1.0);
			do
			{
				d.topRadius = r.length(0.1, 0.6);
				d.bottomRadius = r.length(0.1, 0.6);
			} while (d.topRadius == d.bottomRadius || std::fabs(d.topRadius - d.bottomRadius) >= 2.0f * d.halfHeight);
			break;
		case SHAPE_CYLINDER:
			d.halfHeight = r.length(0.1, 1.0);
			d.radius = r.length(0.1, 1.0);
			d.convexRadius = r.radius();
			break;
		case SHAPE_TAPERED_CYLINDER:
			d.halfHeight = r.length(0.1, 1.0);
			do
			{
				d.topRadius = r.uniform(0, 1) < 0.2 ? 0.0f : r.length(0.05, 0.8);  //	(0: a cone)
				d.bottomRadius = r.length(0.1, 0.8);
				if (r.uniform(0, 1) < 0.5) std::swap(d.topRadius, d.bottomRadius);
			} while (d.topRadius == d.bottomRadius);
			d.convexRadius = r.radius();
			break;
		case SHAPE_TRIANGLE:
		{
			//	centroid at the origin
			Vec3 v[3];
			for (int i = 0; i < 3; i++) v[i] = makeVec3(r.length(-1, 1), r.length(-1, 1), r.length(-1, 1));
			Vec3 c = (v[0] + v[1] + v[2]) / 3.0f;
			for (int i = 0; i < 3; i++)
			{
				Vec3 p = v[i] - c;
				d.vertices[3 * i] = p.x, d.vertices[3 * i + 1] = p.y, d.vertices[3 * i + 2] = p.z;
			}
			d.convexRadius = r.uniform(0, 1) < 0.7 ? 0.0f : 0.05f;
			break;
		}
	}

	s->jolt = jolt_contact_reference_create_shape(&d);
	if (s->jolt == nullptr) return nullptr;
	jolt_contact_reference_shape_info(s->jolt, &s->info, nullptr, nullptr, nullptr, nullptr, nullptr);

	//	The port's shape, made as Jolt's settings make it
	switch (type)
	{
		case SHAPE_POINT_CLOUD:
		{
			JoltShapeInfo& info = s->info;
			std::vector<float> pts(4 * info.numPoints), planes(4 * info.numFaces);
			std::vector<int> first(info.numFaces), count(info.numFaces);
			s->indices.resize(info.numIndices);
			jolt_contact_reference_shape_info(s->jolt, &info, pts.data(), planes.data(), first.data(), count.data(), s->indices.data());
			for (int i = 0; i < info.numPoints; i++) s->points.push_back(make_float4(pts[4 * i], pts[4 * i + 1], pts[4 * i + 2], 0.0f));
			for (int f = 0; f < info.numFaces; f++)
			{
				HullFace face = {};
				face.m_plane = make_float4(planes[4 * f], planes[4 * f + 1], planes[4 * f + 2], planes[4 * f + 3]);
				face.m_indexOffset = first[f];
				face.m_numIndices = count[f];
				s->faces.push_back(face);
			}
			s->shape = makePointCloud(s->points.data(), info.numPoints, s->faces.data(), info.numFaces, s->indices.data());
			s->corePoints.resize(info.numPoints);
			prepareHullConvexRadius(s->shape, s->corePoints.data(), d.convexRadius);
			s->radiusMatches = !std::memcmp(&s->shape.convexRadius, &info.convexRadius, sizeof(float));
			break;
		}
		case SHAPE_SPHERE:
			s->shape = makeSphere(d.radius);
			break;
		case SHAPE_BOX:
			s->shape = makeBox(makeVec3(d.halfExtent[0], d.halfExtent[1], d.halfExtent[2]), d.convexRadius);
			break;
		case SHAPE_CAPSULE:
			s->shape = makeCapsule(d.halfHeight, d.radius);
			break;
		case SHAPE_TAPERED_CAPSULE:
			s->shape = makeTaperedCapsule(d.halfHeight, d.topRadius, d.bottomRadius);
			break;
		case SHAPE_CYLINDER:
			s->shape = makeCylinder(d.halfHeight, d.radius, d.convexRadius);
			break;
		case SHAPE_TAPERED_CYLINDER:
			s->shape = makeTaperedCylinder(d.halfHeight, d.topRadius, d.bottomRadius, d.convexRadius);
			break;
		case SHAPE_TRIANGLE:
		{
			const float* v = d.vertices;
			s->shape = makeTriangle(makeVec3(v[0], v[1], v[2]), makeVec3(v[3], v[4], v[5]), makeVec3(v[6], v[7], v[8]), d.convexRadius);
			break;
		}
	}
	//	(a hull's points are relative to its center of mass already: the port's hull has it at its origin)
	if (type != SHAPE_POINT_CLOUD) s->comMatches = !std::memcmp(&s->shape.centerOfMass, s->info.centerOfMass, sizeof(Vec3));
	if (!s->comMatches)
		std::printf("center of mass of a %s: jolt %.9g %.9g %.9g, port %.9g %.9g %.9g\n", TYPE_NAMES[type], s->info.centerOfMass[0],
					s->info.centerOfMass[1], s->info.centerOfMass[2], s->shape.centerOfMass.x, s->shape.centerOfMass.y, s->shape.centerOfMass.z);
	return s;
}

//	-- placing B ---------------------------------------------------------------------------------------------------------------------

//	The shapes overlap (with their convex radius, to the GJK tolerance) at these center of mass poses
static bool overlapping(const SupportShape& a, Vec3 pA, Quat qA, const SupportShape& b, Vec3 pB, Quat qB)
{
	using namespace jolt;
	Mat44 t1 = Mat44::sRotationTranslation(qA, pA), t2 = Mat44::sRotationTranslation(qB, pB);
	Mat44 t21 = t1.InversedRotationTranslation() * t2;
	Support sa = GetSupportFunction(a, IncludeConvexRadius), sb = GetSupportFunction(b, IncludeConvexRadius);
	TransformedConvexObject<Support> tb(t21, sb);
	GJKClosestPointSimplex gjk;
	Vec3 v = t21.GetTranslation(), pa, pb;
	if (IsNearZero(v)) v = sAxisX();
	return gjk.GetClosestPoints(sa, tb, 1.0e-5f, FLT_MAX, v, pa, pb) == 0.0f;
}

static double boundingRadius(const SupportShape& s)
{
	jolt::AABox b = jolt::GetLocalBounds(s);
	Vec3 e = jolt::sMax(jolt::Abs(b.mMin), jolt::Abs(b.mMax));
	return std::sqrt(double(e.x) * e.x + double(e.y) * e.y + double(e.z) * e.z) + s.convexRadius;
}

//	The distance along d at which B stops overlapping A (B's center of mass at pA + t d)
static double touchingDistance(const SupportShape& a, Vec3 pA, Quat qA, const SupportShape& b, Quat qB, Vec3 d)
{
	double lo = 0.0, hi = boundingRadius(a) + boundingRadius(b) + 0.5;
	auto at = [&](double t) { return makeVec3(float(pA.x + t * d.x), float(pA.y + t * d.y), float(pA.z + t * d.z)); };
	if (!overlapping(a, pA, qA, b, at(lo), qB)) return 0.0;
	while (overlapping(a, pA, qA, b, at(hi), qB)) hi *= 2.0;
	for (int i = 0; i < 60 && hi - lo > 1e-7; i++)
	{
		double m = 0.5 * (lo + hi);
		if (overlapping(a, pA, qA, b, at(m), qB))
			lo = m;
		else
			hi = m;
	}
	return 0.5 * (lo + hi);
}

static bool makeCase(Case& c, Random& r)
{
	bool aligned = c.category == PARALLEL;
	double u = r.uniform(0, 1);
	r.scale = u < 0.15 ? r.uniform(0.03, 0.15) : (u < 0.8 ? 1.0 : r.uniform(2.0, 8.0));  //	tiny, unit, large shapes
	c.a = makeShape(c.typeA, r, aligned);
	c.b = makeShape(c.typeB, r, aligned);
	r.scale = 1.0;
	if (!c.a || !c.b) return false;

	Vec3 pA = makeVec3(float(r.uniform(-3, 3)), float(r.uniform(-3, 3)), float(r.uniform(-3, 3)));
	if (c.category == FAR)
	{
		Vec3 u = r.unitVector();
		pA = float(r.uniform(100, 1000)) * u;
	}
	Quat qA = aligned ? axisAlignedRotation(r) : r.rotation();
	Quat qB = aligned ? axisAlignedRotation(r) : (c.category == COINCIDENT && r.uniform(0, 1) < 0.3 ? qA : r.rotation());
	Vec3 d = r.unitVector();
	if (aligned)
	{
		int axis = r.integer(0, 2);
		float sign = r.uniform(0, 1) < 0.5 ? -1.0f : 1.0f;
		d = makeVec3(axis == 0 ? sign : 0.0f, axis == 1 ? sign : 0.0f, axis == 2 ? sign : 0.0f);
	}

	double t0 = touchingDistance(c.a->shape, pA, qA, c.b->shape, qB, d), t = t0;
	switch (c.category)
	{
		case DEEP: t = t0 * r.uniform(0.0, 0.7); break;
		case SHALLOW: t = t0 - r.uniform(0.0, 0.06); break;
		case TOUCHING: t = t0 + r.uniform(-2e-5, 2e-5); break;
		case SPECULATIVE: t = t0 + r.uniform(0.0005, 0.0195); break;
		case APART: t = t0 + r.uniform(0.021, 0.3); break;
		case COINCIDENT: t = 0.0; break;
		case PARALLEL: t = t0 + r.uniform(-0.03, 0.015); break;
		case FAR: t = t0 + (r.uniform(0, 1) < 0.5 ? -r.uniform(0.0, 0.04) : r.uniform(0.0, 0.019)); break;
	}
	t = std::max(t, 0.0);
	Vec3 pB = c.category == COINCIDENT ? pA : makeVec3(float(pA.x + t * d.x), float(pA.y + t * d.y), float(pA.z + t * d.z));

	float comA[7] = {pA.x, pA.y, pA.z, qA.x, qA.y, qA.z, qA.w}, comB[7] = {pB.x, pB.y, pB.z, qB.x, qB.y, qB.z, qB.w};
	jolt_contact_reference_collide(c.a->jolt, comA, c.b->jolt, comB, &c.jolt);
	std::memcpy(c.comA, c.jolt.comA, sizeof(c.comA));
	std::memcpy(c.comB, c.jolt.comB, sizeof(c.comB));
	return true;
}

static Vec3 position(const float* com) { return makeVec3(com[0], com[1], com[2]); }
static Quat rotation(const float* com) { return makeQuat(com[3], com[4], com[5], com[6]); }

//	The port: with its workspace on the stack, or in ioWorkspace (one for all the cases: nothing may carry over)
static int runPort(const Case& c, ContactManifold& m, ContactWorkspace* ioWorkspace = nullptr)
{
	if (ioWorkspace)
		return collideConvexVsConvex(c.a->shape, position(c.comA), rotation(c.comA), c.b->shape, position(c.comB), rotation(c.comB),
									 defaultContactSettings(), m, *ioWorkspace);
	return collideConvexVsConvex(c.a->shape, position(c.comA), rotation(c.comA), c.b->shape, position(c.comB), rotation(c.comB),
								 defaultContactSettings(), m);
}

//	The contact points ManifoldBetweenTwoFaces makes before pruning (the port's stages)
static int rawPointCount(const Case& c)
{
	jolt::Mat44 t1 = jolt::Mat44::sRotation(rotation(c.comA));
	jolt::Mat44 t2 = jolt::Mat44::sRotationTranslation(rotation(c.comB), position(c.comB)).PostTranslated(jolt::Neg(position(c.comA)));
	jolt::CollideResult p;
	ContactSettings s = defaultContactSettings();
	int stage = jolt::CollideConvexVsConvex(c.a->shape, c.b->shape, t1, t2, s.maxSeparationDistance, s.collisionTolerance, s.penetrationTolerance, p);
	if (stage != jolt::COLLIDE_GJK && stage != jolt::COLLIDE_EPA) return 0;
	jolt::ContactPoints p1, p2;
	p1.mSize = p2.mSize = 0;
	jolt::ManifoldBetweenTwoFaces(p.mContactPointOn1, p.mContactPointOn2, p.mPenetrationAxis, s.speculativeContactDistance + s.manifoldTolerance,
								  p.mShape1Face, p.mShape2Face, p1, p2);
	return p1.size();
}

//	-- comparison -----------------------------------------------------------------------------------------------------------------

static Vec3 vec(const float* v) { return makeVec3(v[0], v[1], v[2]); }
static double dist(Vec3 a, Vec3 b)
{
	double x = double(a.x) - b.x, y = double(a.y) - b.y, z = double(a.z) - b.z;
	return std::sqrt(x * x + y * y + z * z);
}
static bool same(const void* a, const void* b, size_t n) { return !std::memcmp(a, b, n); }

struct Diff
{
	bool exact = true, presence = false, count = false;
	double normal = 0, depth = 0, points = 0;
	bool bad() const { return presence || count || normal > TOLERANCE || depth > TOLERANCE || points > TOLERANCE; }
};

//	Two manifolds in the same form (Jolt's converted)
static ContactManifold fromJolt(const JoltContact& j)
{
	ContactManifold m;
	m.numPoints = j.numPoints;
	m.normal = j.numPoints ? vec(j.normal) : zero3();
	m.penetrationDepth = j.numPoints ? j.depth : 0.0f;
	for (int i = 0; i < j.numPoints && i < 4; i++)
	{
		m.pointsOnA[i] = vec(j.pointsOnA[i]);
		m.pointsOnB[i] = vec(j.pointsOnB[i]);
	}
	return m;
}

static Diff compare(const ContactManifold& o, const ContactManifold& p)
{
	Diff d;
	d.presence = (o.numPoints > 0) != (p.numPoints > 0);
	d.count = !d.presence && o.numPoints != p.numPoints;
	if (d.presence || d.count)
	{
		d.exact = false;
		return d;
	}
	if (o.numPoints == 0) return d;
	d.exact = same(&o.normal, &p.normal, sizeof(Vec3)) && same(&o.penetrationDepth, &p.penetrationDepth, sizeof(float));
	d.normal = dist(o.normal, p.normal);
	d.depth = std::fabs(double(o.penetrationDepth) - p.penetrationDepth);
	for (int i = 0; i < o.numPoints; i++)
	{
		d.exact &= same(&o.pointsOnA[i], &p.pointsOnA[i], sizeof(Vec3)) && same(&o.pointsOnB[i], &p.pointsOnB[i], sizeof(Vec3));
		d.points = std::max(d.points, std::max(dist(o.pointsOnA[i], p.pointsOnA[i]), dist(o.pointsOnB[i], p.pointsOnB[i])));
	}
	return d;
}

struct Stats
{
	int count = 0, contacts = 0, epa = 0, exact = 0, presence = 0, pointCount = 0, bad = 0;
	double normal = 0, depth = 0, points = 0;
	void add(const Diff& d, const ContactManifold& o, int stage)
	{
		count++;
		contacts += o.numPoints > 0;
		epa += stage == jolt::COLLIDE_EPA;
		exact += d.exact;
		presence += d.presence;
		pointCount += d.count;
		bad += d.bad();
		normal = std::max(normal, d.normal);
		depth = std::max(depth, d.depth);
		points = std::max(points, d.points);
	}
	void print(const char* name) const
	{
		std::printf("%-22s %5d %5d %4d | %5d %3d %3d %8.1e %8.1e %8.1e %3d\n", name, count, contacts, epa, exact, presence, pointCount, normal,
					depth, points, bad);
	}
};

//	On a difference: the CollideShapeResult too (sCollideConvexVsConvex's hit, relative to A's center of mass)
static void printCollideShape(const Case& c)
{
	JoltCollideShapeResult j;
	jolt_contact_reference_collide_shape(c.a->jolt, c.comA, c.b->jolt, c.comB, &j);
	jolt::Mat44 t1 = jolt::Mat44::sRotation(rotation(c.comA));
	jolt::Mat44 t2 = jolt::Mat44::sRotationTranslation(rotation(c.comB), position(c.comB)).PostTranslated(jolt::Neg(position(c.comA)));
	jolt::CollideResult p;
	ContactSettings s = defaultContactSettings();
	int stage = jolt::CollideConvexVsConvex(c.a->shape, c.b->shape, t1, t2, s.maxSeparationDistance, s.collisionTolerance, s.penetrationTolerance, p);
	bool hit = stage == jolt::COLLIDE_GJK || stage == jolt::COLLIDE_EPA;
	std::printf("      CollideShapeResult: jolt hits %d, port stage %d", j.numHits, stage);
	if (j.numHits && hit)
	{
		bool exact = same(j.point1, &p.mContactPointOn1, 12) && same(j.point2, &p.mContactPointOn2, 12) && same(j.axis, &p.mPenetrationAxis, 12) &&
					 same(&j.depth, &p.mPenetrationDepth, 4) && j.numFace1 == p.mShape1Face.size() && j.numFace2 == p.mShape2Face.size();
		for (int i = 0; exact && i < j.numFace1; i++) exact = same(j.face1[i], &p.mShape1Face[i], 12);
		for (int i = 0; exact && i < j.numFace2; i++) exact = same(j.face2[i], &p.mShape2Face[i], 12);
		std::printf(" | %s: points %.3g %.3g axis %.3g depth %.9g / %.9g faces %d/%d %d/%d", exact ? "exact" : "differ",
					dist(vec(j.point1), p.mContactPointOn1), dist(vec(j.point2), p.mContactPointOn2), dist(vec(j.axis), p.mPenetrationAxis),
					j.depth, p.mPenetrationDepth, j.numFace1, p.mShape1Face.size(), j.numFace2, p.mShape2Face.size());
	}
	std::printf("\n");
}

static void printCase(size_t i, const Case& c, const ContactManifold& o, const ContactManifold& p, const Diff& d)
{
	std::printf("  #%-6zu %-9s %-9s %-10s jolt n %d depth %.9g | port n %d depth %.9g stage %d | dn %.2g dd %.2g dp %.2g%s\n", i,
				TYPE_NAMES[c.typeA], TYPE_NAMES[c.typeB], CATEGORY_NAMES[c.category], o.numPoints, o.penetrationDepth, p.numPoints,
				p.penetrationDepth, c.stage, d.normal, d.depth, d.points, d.bad() ? "  BAD" : "");
	printCollideShape(c);
}

//	-- the GPU (convex_contact_gpu.cuh) ---------------------------------------------------------------------------------------

#ifdef __CUDACC__
std::vector<ContactManifold> runContactsGpu(const std::vector<ContactGpuPair>& inPairs, float* outKernelMs, int inWorkspaceThreads)
{
	return runContactsGpuImpl(inPairs, outKernelMs, inWorkspaceThreads);
}

//	How a manifold differs from another beyond its last bits: 0 close (normal within 1e-3, depth within 1e-4 m + 1e-5
//	relative, each point within 1e-3 m + 1e-6 relative of the nearest point of the other on that shape), 1 contact in one
//	only, 2 point counts differ, 3 normal, 4 depth, 5 points
static int looseDifference(const ContactManifold& o, const ContactManifold& p)
{
	if ((o.numPoints > 0) != (p.numPoints > 0)) return 1;
	if (o.numPoints != p.numPoints) return 2;
	if (o.numPoints == 0) return 0;
	if (dist(o.normal, p.normal) > 1e-3) return 3;
	if (std::fabs(double(o.penetrationDepth) - p.penetrationDepth) > 1e-4 + 1e-5 * std::fabs(o.penetrationDepth)) return 4;
	for (int i = 0; i < o.numPoints; i++)
	{
		double nearestA = INFINITY, nearestB = INFINITY;
		for (int j = 0; j < p.numPoints; j++)
		{
			nearestA = std::min(nearestA, dist(o.pointsOnA[i], p.pointsOnA[j]));
			nearestB = std::min(nearestB, dist(o.pointsOnB[i], p.pointsOnB[j]));
		}
		double scale = std::max(std::fabs(o.pointsOnA[i].x), std::max(std::fabs(o.pointsOnA[i].y), std::fabs(o.pointsOnA[i].z)));
		if (std::max(nearestA, nearestB) > 1e-3 + 1e-6 * scale) return 5;
	}
	return 0;
}

//	The GPU's manifolds against the CPU's: prints and returns the stats
static Stats compareGpu(const char* name, const std::vector<Case>& cases, const std::vector<ContactManifold>& cpu,
						const std::vector<ContactManifold>& dev, float ms)
{
	Stats st;
	std::vector<size_t> differ;
	for (size_t i = 0; i < cases.size(); i++)
	{
		Diff d = compare(cpu[i], dev[i]);
		st.add(d, cpu[i], cases[i].stage);
		if (!d.exact) differ.push_back(i);
	}
	std::printf("\n%s against the CPU port (%zu cases, one pair per thread, %.3f ms):\n", name, cases.size(), ms);
	std::printf("%-22s %5s %5s %4s | %5s %3s %3s %8s %8s %8s %3s\n", "", "cases", "cont.", "epa", "exact", "prs", "cnt", "normal", "depth",
				"points", "bad");
	st.print("all");
	int loose[6] = {}, looseByCategory[NUM_CATEGORIES] = {};
	for (size_t i = 0; i < cases.size(); i++)
	{
		int l = looseDifference(cpu[i], dev[i]);
		loose[l]++;
		looseByCategory[cases[i].category] += l != 0;
	}
	std::printf("not bit-identical: %zu; beyond float noise (see looseDifference): contact in one only %d, point counts %d, normal %d, "
				"depth %d, points %d; by category:",
				differ.size(), loose[1], loose[2], loose[3], loose[4], loose[5]);
	for (int cat = 0; cat < NUM_CATEGORIES; cat++) std::printf(" %s %d", CATEGORY_NAMES[cat], looseByCategory[cat]);
	std::printf("\n");
	std::stable_sort(differ.begin(), differ.end(), [&](size_t x, size_t y) { return compare(cpu[x], dev[x]).bad() > compare(cpu[y], dev[y]).bad(); });
	for (size_t j = 0; j < differ.size() && j < 8; j++)
	{
		size_t i = differ[j];
		Diff d = compare(cpu[i], dev[i]);
		std::printf("  #%-6zu %-9s %-9s %-10s cpu n %d depth %.9g | gpu n %d depth %.9g | dn %.2g dd %.2g dp %.2g%s\n", i,
					TYPE_NAMES[cases[i].typeA], TYPE_NAMES[cases[i].typeB], CATEGORY_NAMES[cases[i].category], cpu[i].numPoints,
					cpu[i].penetrationDepth, dev[i].numPoints, dev[i].penetrationDepth, d.normal, d.depth, d.points, d.bad() ? "  BAD" : "");
	}
	return st;
}
#endif

int main(int argc, char** argv)
{
	int casesPerCategory = 20;
	unsigned seed = 1;
	bool verbose = false, gpu = true;
	int workspaceThreads = 4096;
	for (int i = 1; i < argc; i++)
	{
		if (!std::strcmp(argv[i], "--cases") && i + 1 < argc)
			casesPerCategory = std::atoi(argv[++i]);
		else if (!std::strcmp(argv[i], "--seed") && i + 1 < argc)
			seed = unsigned(std::atoi(argv[++i]));
		else if (!std::strcmp(argv[i], "--verbose"))
			verbose = true;
		else if (!std::strcmp(argv[i], "--no-gpu"))
			gpu = false;
		else if (!std::strcmp(argv[i], "--workspace-threads") && i + 1 < argc)
			workspaceThreads = std::max(1, std::atoi(argv[++i]));
	}
	jolt_contact_reference_init();
	Random r(seed);

	//	The cases, and Jolt's contacts
	std::vector<Case> cases;
	int failedShapes = 0;
	for (int ta = 0; ta < NUM_SHAPE_TYPES; ta++)
		for (int tb = 0; tb < NUM_SHAPE_TYPES; tb++)
			for (int cat = 0; cat < NUM_CATEGORIES; cat++)
				for (int k = 0; k < casesPerCategory; k++)
				{
					Case c;
					c.typeA = ta, c.typeB = tb, c.category = cat;
					int tries = 0;
					while (!makeCase(c, r) && ++tries < 10) failedShapes++;
					if (tries < 10) cases.push_back(std::move(c));
				}
	std::printf("Jolt convex vs convex contacts (ProcessBodyPair, sCollideConvexVsConvex), original vs port: %zu cases\n", cases.size());

	//	Shape checks: the port's hull convex radius and the shapes' centers of mass against Jolt's
	int hulls = 0, hullRadiusDiffers = 0, hullWithRadius = 0, hullRadiusReduced = 0, comDiffers = 0, joltBody1NotA = 0, joltManifolds = 0;
	for (const Case& c : cases)
		for (const ShapeData* s : {c.a.get(), c.b.get()})
		{
			if (s->shape.type == SHAPE_POINT_CLOUD)
			{
				hulls++;
				hullRadiusDiffers += !s->radiusMatches;
				hullWithRadius += s->shape.convexRadius > 0.0f;
				hullRadiusReduced += s->shape.convexRadius < s->desc.convexRadius;
			}
			comDiffers += !s->comMatches;
		}
	for (const Case& c : cases)
	{
		joltBody1NotA += c.jolt.numManifolds > 0 && !c.jolt.body1IsA;
		joltManifolds += c.jolt.numManifolds > 1;
	}
	std::printf("hulls: %d, %d with a convex radius (%d reduced by Jolt's thickness / sharp corner limits); the port's convex radius\n"
				"differs from Jolt's on %d; the center of mass differs on %d shapes\n",
				hulls, hullWithRadius, hullRadiusReduced, hullRadiusDiffers, comDiffers);

	//	The port on the CPU
	//	The port on the CPU, with its workspace on the stack and, again, with one ContactWorkspace reused for every case: the two
	//	must be bit-identical
	std::vector<ContactManifold> original(cases.size()), cpu(cases.size());
	std::unique_ptr<ContactWorkspace> workspace(new ContactWorkspace());
	int workspaceDiffers = 0;
	for (size_t i = 0; i < cases.size(); i++)
	{
		original[i] = fromJolt(cases[i].jolt);
		cases[i].stage = runPort(cases[i], cpu[i]);
		ContactManifold m;
		int stage = runPort(cases[i], m, workspace.get());
		workspaceDiffers += stage != cases[i].stage || !compare(cpu[i], m).exact;
	}
	std::printf("CPU port with a reused ContactWorkspace against it with the workspace on the stack: %d of %zu differ\n", workspaceDiffers,
				cases.size());

	//	Per shape pair and per category
	std::vector<Diff> diffs(cases.size());
	Stats pairStats[NUM_SHAPE_TYPES][NUM_SHAPE_TYPES], categoryStats[NUM_CATEGORIES], all;
	for (size_t i = 0; i < cases.size(); i++)
	{
		const Case& c = cases[i];
		diffs[i] = compare(original[i], cpu[i]);
		pairStats[c.typeA][c.typeB].add(diffs[i], original[i], c.stage);
		categoryStats[c.category].add(diffs[i], original[i], c.stage);
		all.add(diffs[i], original[i], c.stage);
	}
	std::printf("\nCPU port against Jolt (max differences over the cases: normal, depth, points on A and B in world space)\n");
	std::printf("%-22s %5s %5s %4s | %5s %3s %3s %8s %8s %8s %3s\n", "A vs B", "cases", "cont.", "epa", "exact", "prs", "cnt", "normal", "depth",
				"points", "bad");
	for (int ta = 0; ta < NUM_SHAPE_TYPES; ta++)
		for (int tb = 0; tb < NUM_SHAPE_TYPES; tb++)
		{
			std::string name = std::string(TYPE_NAMES[ta]) + " vs " + TYPE_NAMES[tb];
			pairStats[ta][tb].print(name.c_str());
		}
	std::printf("\n");
	for (int cat = 0; cat < NUM_CATEGORIES; cat++) categoryStats[cat].print(CATEGORY_NAMES[cat]);
	all.print("all");
	int byCount[5] = {}, pruned = 0;
	for (size_t i = 0; i < cases.size(); i++)
	{
		byCount[std::min(original[i].numPoints, 4)]++;
		pruned += original[i].numPoints > 0 && rawPointCount(cases[i]) > 4;
	}
	std::printf("\nJolt's manifolds: %d without contact, %d with 1 point, %d with 2, %d with 3, %d with 4 (%d pruned from more)\n", byCount[0],
				byCount[1], byCount[2], byCount[3], byCount[4], pruned);
	std::printf("\ncont.: cases with a contact in Jolt; epa: the port's contact came from EPA; exact: bit-identical (contact or none,\n"
				"point count, normal, depth, points); prs: contact in one only; cnt: point counts differ; bad: either, or a difference\n"
				"beyond %g.\n",
				TOLERANCE);

	std::vector<size_t> order;
	for (size_t i = 0; i < cases.size(); i++)
		if (!diffs[i].exact) order.push_back(i);
	std::stable_sort(order.begin(), order.end(), [&](size_t x, size_t y) { return diffs[x].bad() > diffs[y].bad(); });
	size_t shown = verbose ? order.size() : std::min<size_t>(order.size(), 12);
	if (shown) std::printf("\nCPU port: cases that are not bit-identical (%zu, showing %zu):\n", order.size(), shown);
	for (size_t j = 0; j < shown; j++) printCase(order[j], cases[order[j]], original[order[j]], cpu[order[j]], diffs[order[j]]);

	//	The port on the GPU against the port on the CPU: built as Bullet 4 builds the GJK ports (--fmad=false), and with
	//	nvcc's default fused multiply-adds (test_convex_contact_jolt_fmad.cu: reported, not judged)
	int gpuBad = 0;
#ifdef __CUDACC__
	int devices = 0;
	if (gpu && cudaGetDeviceCount(&devices) == cudaSuccess && devices > 0)
	{
		std::vector<ContactGpuPair> pairs(cases.size());
		for (size_t i = 0; i < cases.size(); i++)
		{
			pairs[i].a = cases[i].a->shape;
			pairs[i].b = cases[i].b->shape;
			std::memcpy(pairs[i].comA, cases[i].comA, sizeof(pairs[i].comA));
			std::memcpy(pairs[i].comB, cases[i].comB, sizeof(pairs[i].comB));
		}
		float ms = 0.0f, msWorkspace = 0.0f, msFmad = 0.0f;
		std::vector<ContactManifold> dev = runContactsGpu(pairs, &ms, 0);
		std::vector<ContactManifold> devWorkspace = runContactsGpu(pairs, &msWorkspace, workspaceThreads);
		std::vector<ContactManifold> devFmad = runContactsGpuFmad(pairs, &msFmad);
		Stats st = compareGpu("GPU port (--fmad=false)", cases, cpu, dev, ms);
		std::string name = "GPU port (--fmad=false, " + std::to_string(workspaceThreads) + " threads with a ContactWorkspace (" +
						   std::to_string(sizeof(ContactWorkspace)) + " bytes) each in global memory)";
		Stats stWorkspace = compareGpu(name.c_str(), cases, cpu, devWorkspace, msWorkspace);
		gpuBad = st.bad + stWorkspace.bad;
		compareGpu("GPU port (--fmad=true, informational)", cases, cpu, devFmad, msFmad);
	}
	else
		std::printf("\nGPU: skipped\n");
#else
	(void)gpu;
	std::printf("\nGPU: not built (CPU build)\n");
#endif

	int asserts = jolt_contact_reference_assert_failures();
	std::printf("\nJolt: %d shapes failed to build (retried), %d asserts failed, %d manifolds not with A as body 1, %d cases with more than "
				"one manifold\n",
				failedShapes, asserts, joltBody1NotA, joltManifolds);

	bool failed = all.bad || gpuBad || workspaceDiffers || hullRadiusDiffers || comDiffers || joltBody1NotA;
	std::printf("\n%s\n", failed ? "FAILED" : "passed");
	return failed ? 1 : 0;
}
