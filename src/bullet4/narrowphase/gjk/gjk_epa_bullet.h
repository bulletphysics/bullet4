/*
Bullet Continuous Collision Detection and Physics Library
Copyright (c) 2003-2008 Erwin Coumans  https://bulletphysics.org

This software is provided 'as-is', without any express or implied warranty. In no event will the authors be held liable
for any damages arising from the use of this software. Permission is granted to anyone to use this software for any
purpose, including commercial applications, and to alter it and redistribute it freely, subject to the following
restrictions:

1. The origin of this software must not be misrepresented; you must not claim that you wrote the original software. If
   you use this software in a product, an acknowledgment in the product documentation would be appreciated but is not
   required.
2. Altered source versions must be plainly marked as such, and must not be misrepresented as being the original
   software.
3. This notice may not be removed or altered from any source distribution.

GJK-EPA collision solver by Nathanael Presson, 2008.

Elsevier CDROM license agreements grants nonexclusive license to use the software for any purpose, commercial or
non-commercial as long as the following credit is included identifying the original source of the software:
Parts of the source are "from the book Real-Time Collision Detection by Christer Ericson, published by Morgan Kaufmann
Publishers, (c) 2005 Elsevier Inc."

Altered: Bullet's GJK and EPA, cleaned up into one GJK and a separate EPA stage, __host__ __device__ for the GPU, for
Metamorphysics. From bullet3 src/BulletCollision/NarrowPhaseCollision (https://github.com/bulletphysics/bullet3 at
commit 63c4d67e3):

	btGjkPairDetector.cpp		getClosestPointsNonVirtual: the GJK distance loop and its termination tests
	btVoronoiSimplexSolver.cpp	the point of the simplex nearest the origin, by Voronoi regions (Ericson's), and the
								simplex reduction to the vertices it uses
	btGjkEpa2.cpp				Presson's EncloseOrigin, which grows a simplex holding the origin into a tetrahedron,
								and his EPA
	btGjkEpaPenetrationDepthSolver.cpp	EPA after GJK when the hulls overlap

PyBullet runs these as btConvexConvexAlgorithm does: btGjkPairDetector with a btVoronoiSimplexSolver runs a boolean
GJK first (libccd's, btDoSimplex), then Bullet's GJK distance, and when the hulls overlap (or that GJK degenerates)
btGjkEpaPenetrationDepthSolver, whose btGjkEpaSolver2::Penetration runs Presson's own GJK once more before EPA, for up
to nine guessed directions. Here it is one GJK, Bullet's distance loop, and EPA a stage of its own that starts from the
simplex GJK ends with:

	gjk(a, b, &simplex)		the distance, or OVERLAP; `simplex` is GJK's last simplex as support indices, all that
							the GPU keeps from one stage to the next
	epa(a, b, simplex)		the penetration of an OVERLAP from gjk: distance -depth, the normal, the witness points
	distance(a, b)			gjk alone: the MMP entry for every port (gjk_distance.h)
	signedDistance(a, b)	gjk, then epa when they overlap

Each is a template on its precision, gjk<P>(a, b) and so on, P one of
	Float32		float throughout (the default, and what MMP's GPU kernels run): answers in Result
	Float64		double throughout: the pose of B in A's frame, the support points and their searches, the simplex,
				EPA's polytope; answers in DResult. Float quaternions are normalized in double first.
	Mixed		double but for the support searches, the loop over the points, which run in float (they only pick
				the furthest point): answers in DResult
The points and poses are MMP's floats in every precision (double holds them exactly). Float's error is about two
float steps of the simplex's largest point, 1e-7 of the shapes' size and distance; double's, 1e-15; Mixed's, 1e-11
typically and up to 1e-8 where the float searches pick between points within rounding of a tie. Double arithmetic is
slow on GPUs with little FP64 (GeForce: 1/64 of float), where Mixed costs about 1.3 times float on large hulls (the
searches dominate) and 8 to 10 times on small ones. Another precision is a struct of the same typedefs, with a
Tolerances specialization for its Real and the vector functions for its Vector. The simplex that gjk hands to epa
is vertex indices in every precision, so the two can run in different ones.

Everything runs in A's frame (B's points through the relative pose), as Box3D's GJK does: Bullet subtracts the middle
of the two origins, which loses A's points' precision far from the world's origin. The shapes are MMP's point clouds,
with no margins, so the margin and shape type code (check2d, the margin offsets, the virtual support functions) is
gone, and so are the boolean GJK and the normal-flipping checks after EPA (they guard against Bullet's own GJK and EPA
disagreeing, which a single GJK feeding EPA cannot). The structures are arrays and indices, not pointers and linked
lists, and nothing recurses.

The fixes, Bullet's float build being tuned for shapes of a metre or so (its float tolerances are absolute lengths,
areas and volumes, and its double build's are 1e-12):
	-	The simplex holds each support point's vertex indices, and GJK stops when a support point is already in it
		(btVoronoiSimplexSolver::inSimplex compares support points within m_equalVertexThreshold, 1e-4 m^2: points
		1 cm apart count as the same one).
	-	The tetrahedron's degenerate test (pointOutsideOfPlane: a volume under 1e-4 m^3 in float) is relative: the
		fourth point's height over a face against its distance. A flat tetrahedron holds no origin, and its nearest
		point is found on its faces like any other's (Bullet's whole tetrahedron fails, and its GJK stops with the
		previous simplex).
	-	Touching is |v| within a few float steps of the simplex's size (Bullet's float build: |v|^2 < 1e-6, under
		1 mm, is touching).
	-	v's direction is the simplex's own geometry, a face's normal or an edge's perpendicular, as Box3D's search
		direction (Bullet: v from the barycentric coordinates, whose direction rounding swamps when |v| is much
		smaller than the simplex's points), and the triangle's regions use Ericson's triple products (Bullet: their
		Lagrange-identity form, whose rounding grows as the square of a long thin triangle's aspect).
	-	The simplex keeps the support point that GJK just added (the newest point rule: when that point lies nearer the
		origin than v, the new nearest point is made of it). Bullet's Voronoi regions can drop it when rounding puts
		the origin in a region without it, which happens when the point is far from v (a large shape near a small one:
		the gain is below float resolution), and GJK then stops early.
	-	GJK's convergence and progress tests are no finer than float resolves the simplex's points (two steps of the
		largest): its gap can never fall under 1e-6 |v| for points metres long near a gap of millimetres. A step that
		gains less is kept for the direction it brings, up to GJK_MAX_STALLS in a row; one that is farther beyond
		rounding is undone (Bullet stops at the first step that gains less than SIMD_EPSILON |v|^2, keeping the new
		simplex but the old v). GJK starts from a point of A - B instead of the axis (0, 1, 0).
	-	EPA's tolerances are relative to the polytope's size (Bullet's float build: 1e-4 m for convergence, 1e-4 m^2
		for a degenerate face, 1e-5 m for a face that a support point sees), and it also stops on a support point
		that it already holds.
	-	EPA keeps a face's plane offset apart from the origin's distance to the face. Bullet's getedgedist (the
		distance to the nearest edge, when the origin projects outside the face) took the offset's place in the tests
		of which faces a support point sees, of convexity and of convergence too, so a support point beyond a face's
		plane could leave that face in place: the polytope went non-convex, and EPA stopped short.
	-	EPA's horizon search treats a visible face that it reaches a second time as an inner edge (Bullet's reports
		an invalid hull there, ending EPA early), and it only reuses the faces it removes once the horizon is
		complete (Bullet's reuses them at once, while their neighbours may still lead to them).
	-	The witness points of EPA's nearest face come from the point of that triangle nearest the origin
		(Ericson's), so they are on the hulls where Bullet's barycentric areas are not (when the origin projects
		outside the face).
*/
#ifndef B4_GJK_EPA_BULLET_H
#define B4_GJK_EPA_BULLET_H

#include "gjk_common.h"

namespace b4_gjk
{
//	-- double precision: vectors, rotations, matrices and answers, beside gjk_common.h's float ones ------------------------

struct DVec3
{
	double x, y, z;
};

B4_GJK_HD DVec3 makeDVec3(double x, double y, double z)
{
	DVec3 v;
	v.x = x;
	v.y = y;
	v.z = z;
	return v;
}
B4_GJK_HD DVec3 operator+(DVec3 a, DVec3 b) { return makeDVec3(a.x + b.x, a.y + b.y, a.z + b.z); }
B4_GJK_HD DVec3 operator-(DVec3 a, DVec3 b) { return makeDVec3(a.x - b.x, a.y - b.y, a.z - b.z); }
B4_GJK_HD DVec3 operator-(DVec3 a) { return makeDVec3(-a.x, -a.y, -a.z); }
B4_GJK_HD DVec3 operator*(double s, DVec3 a) { return makeDVec3(s * a.x, s * a.y, s * a.z); }
B4_GJK_HD DVec3 operator*(DVec3 a, double s) { return makeDVec3(s * a.x, s * a.y, s * a.z); }
B4_GJK_HD DVec3 operator/(DVec3 a, double s) { return makeDVec3(a.x / s, a.y / s, a.z / s); }
B4_GJK_HD DVec3& operator+=(DVec3& a, DVec3 b)
{
	a = a + b;
	return a;
}
B4_GJK_HD double dot(DVec3 a, DVec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
B4_GJK_HD DVec3 cross(DVec3 a, DVec3 b) { return makeDVec3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); }
B4_GJK_HD double lengthSq(DVec3 a) { return dot(a, a); }
B4_GJK_HD double length(DVec3 a) { return sqrt(dot(a, a)); }

struct DQuat
{
	double x, y, z, w;
};

B4_GJK_HD DQuat conjugate(DQuat q)
{
	DQuat c = {-q.x, -q.y, -q.z, q.w};
	return c;
}
B4_GJK_HD DQuat operator*(DQuat a, DQuat b)
{
	DQuat q = {a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y, a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
			   a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w, a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z};
	return q;
}
B4_GJK_HD DVec3 rotate(DQuat q, DVec3 v)
{
	DVec3 u = makeDVec3(q.x, q.y, q.z);
	DVec3 t = 2. * cross(u, v);
	return v + q.w * t + cross(u, t);
}
B4_GJK_HD DVec3 invRotate(DQuat q, DVec3 v) { return rotate(conjugate(q), v); }

struct DMat3
{
	DVec3 cx, cy, cz;
};

B4_GJK_HD DMat3 matrixFromQuat(DQuat q)
{
	double xx = q.x * q.x, yy = q.y * q.y, zz = q.z * q.z;
	double xy = q.x * q.y, xz = q.x * q.z, yz = q.y * q.z;
	double wx = q.w * q.x, wy = q.w * q.y, wz = q.w * q.z;
	DMat3 m;
	m.cx = makeDVec3(1. - 2. * (yy + zz), 2. * (xy + wz), 2. * (xz - wy));
	m.cy = makeDVec3(2. * (xy - wz), 1. - 2. * (xx + zz), 2. * (yz + wx));
	m.cz = makeDVec3(2. * (xz + wy), 2. * (yz - wx), 1. - 2. * (xx + yy));
	return m;
}
B4_GJK_HD DVec3 mul(const DMat3& m, DVec3 v) { return v.x * m.cx + v.y * m.cy + v.z * m.cz; }
B4_GJK_HD DVec3 mulTranspose(const DMat3& m, DVec3 v) { return makeDVec3(dot(m.cx, v), dot(m.cy, v), dot(m.cz, v)); }

//	The index of the point furthest along a direction in the convex's own frame, in double (the first on ties).
B4_GJK_HD int supportIndex(const Convex& c, DVec3 localDirection)
{
	int best = 0;
	double bestDot = c.points[0].x * localDirection.x + c.points[0].y * localDirection.y + c.points[0].z * localDirection.z;
	for (int i = 1; i < c.count; i++)
	{
		double d = c.points[i].x * localDirection.x + c.points[i].y * localDirection.y + c.points[i].z * localDirection.z;
		if (d > bestDot)
		{
			bestDot = d;
			best = i;
		}
	}
	return best;
}

//	A query's answer in double, in the world frame (Result's fields).
struct DResult
{
	double distance;
	DVec3 pointA, pointB, normal;
	int iterations;
	int status;
};

//	Conversions between the precisions (float to double is exact).
B4_GJK_HD void convert(Vec3& to, Vec3 v) { to = v; }
B4_GJK_HD void convert(DVec3& to, DVec3 v) { to = v; }
B4_GJK_HD void convert(DVec3& to, Vec3 v) { to = makeDVec3(v.x, v.y, v.z); }
B4_GJK_HD void convert(Vec3& to, DVec3 v) { to = makeVec3((float)v.x, (float)v.y, (float)v.z); }
B4_GJK_HD void convert(Quat& to, Quat q) { to = q; }
//	(normalized in double: a float quaternion is a unit one only to float's precision, and its rotation would scale the
//	points by as much, 1e-7 of their distance from the origin)
B4_GJK_HD void convert(DQuat& to, Quat q)
{
	double s = 1. / sqrt((double)q.x * q.x + (double)q.y * q.y + (double)q.z * q.z + (double)q.w * q.w);
	DQuat d = {s * q.x, s * q.y, s * q.z, s * q.w};
	to = d;
}
B4_GJK_HD void convert(Result& to, const Result& r) { to = r; }
B4_GJK_HD void convert(DResult& to, const DResult& r) { to = r; }
B4_GJK_HD void convert(Result& to, const DResult& r)
{
	to.distance = (float)r.distance;
	convert(to.pointA, r.pointA);
	convert(to.pointB, r.pointB);
	convert(to.normal, r.normal);
	to.iterations = r.iterations;
	to.status = r.status;
}
template <typename To, typename From>
B4_GJK_HD To as(const From& v)
{
	To t;
	convert(t, v);
	return t;
}

namespace bullet
{
//	GJK: at most this many support points (btGjkPairDetector's gGjkMaxIter is 1000, a guard against invalid input).
constexpr int GJK_MAX_ITERATIONS = 64;
//	btGjkPairDetector's REL_ERROR2 (float build): GJK has converged when the support point along -v gets no nearer the
//	origin than |v|^2 (1 - REL_ERROR2) along v: a gap of 1e-6 |v| (or less than float resolves, see gjk).
constexpr float GJK_REL_ERROR2 = 1e-6f;
//	Touching: |v| within this many float steps of the simplex's largest point (Bullet: |v|^2 < REL_ERROR2).
constexpr float GJK_TOUCHING = 8.f * FLT_EPSILON;
//	A tetrahedron is flat when its fourth point's height over a face is under this fraction of its distance.
constexpr float GJK_FLAT = 1e-5f;
//	GJK stops after this many steps in a row that brought v no closer than rounding.
constexpr int GJK_MAX_STALLS = 4;

//	EPA: at most this many polytope vertices, and twice as many faces (btGjkEpa2: 128 and 256).
constexpr int EPA_MAX_VERTICES = 64;
constexpr int EPA_MAX_FACES = 2 * EPA_MAX_VERTICES;
//	EPA has converged when the support point along the nearest face's normal is within this fraction of the
//	polytope's size beyond the face (btGjkEpa2's EPA_ACCURACY, 1e-4 absolute in float).
constexpr float EPA_ACCURACY = 1e-6f;
//	A support point sees a face that it is within this fraction of the polytope's size beyond (EPA_PLANE_EPS, 1e-5).
constexpr float EPA_PLANE_EPS = 1e-6f;
//	A face is degenerate when the sine of its corner at its first vertex is under this.
constexpr float EPA_DEGENERATE = 1e-6f;

//	-- precision ------------------------------------------------------------------------------------------------------------

//	The tolerances above per scalar type: float's as above, double's as Bullet's double build has them (its 1e-12 for
//	GJK's relative error and EPA's accuracy), relative to the shapes' size as float's are.
template <typename Real>
struct Tolerances;
template <>
struct Tolerances<float>
{
	static B4_GJK_HD constexpr float epsilon() { return FLT_EPSILON; }
	static B4_GJK_HD constexpr float huge() { return FLT_MAX; }
	static B4_GJK_HD constexpr float relError2() { return GJK_REL_ERROR2; }
	static B4_GJK_HD constexpr float flat() { return GJK_FLAT; }
	static B4_GJK_HD constexpr float epaAccuracy() { return EPA_ACCURACY; }
	static B4_GJK_HD constexpr float epaPlaneEps() { return EPA_PLANE_EPS; }
	static B4_GJK_HD constexpr float epaDegenerate() { return EPA_DEGENERATE; }
};
template <>
struct Tolerances<double>
{
	static B4_GJK_HD constexpr double epsilon() { return DBL_EPSILON; }
	static B4_GJK_HD constexpr double huge() { return DBL_MAX; }
	static B4_GJK_HD constexpr double relError2() { return 1e-12; }
	static B4_GJK_HD constexpr double flat() { return 1e-10; }
	static B4_GJK_HD constexpr double epaAccuracy() { return 1e-12; }
	static B4_GJK_HD constexpr double epaPlaneEps() { return 1e-13; }
	static B4_GJK_HD constexpr double epaDegenerate() { return 1e-12; }
};

//	What a query computes in: Real and Vector for the pose of B in A's frame, the support points, the simplex, EPA's
//	polytope and the answer (Answer: Result or DResult), SupportVector for the support searches over the points, the
//	loop whose cost grows with the points (they only pick the furthest point, so a float search can feed a double GJK).
//	The points themselves are MMP's floats in every precision: double holds them exactly.
struct Float32
{
	typedef float Real;
	typedef Vec3 Vector;
	typedef Quat Rotation;
	typedef Mat3 Matrix;
	typedef Vec3 SupportVector;
	typedef Result Answer;
};
struct Float64
{
	typedef double Real;
	typedef DVec3 Vector;
	typedef DQuat Rotation;
	typedef DMat3 Matrix;
	typedef DVec3 SupportVector;
	typedef DResult Answer;
};
//	Double everywhere but the support searches.
struct Mixed
{
	typedef double Real;
	typedef DVec3 Vector;
	typedef DQuat Rotation;
	typedef DMat3 Matrix;
	typedef Vec3 SupportVector;
	typedef DResult Answer;
};

B4_GJK_HD float squareRoot(float x) { return sqrtf(x); }
B4_GJK_HD double squareRoot(double x) { return sqrt(x); }
B4_GJK_HD float maximum(float a, float b) { return fmaxf(a, b); }
B4_GJK_HD double maximum(double a, double b) { return fmax(a, b); }
B4_GJK_HD float absolute(float a) { return fabsf(a); }
B4_GJK_HD double absolute(double a) { return fabs(a); }

template <typename V>
B4_GJK_HD V vec(double x, double y, double z)
{
	V v;
	v.x = x;
	v.y = y;
	v.z = z;
	return v;
}

//	-- the pair, in A's frame ----------------------------------------------------------------------------------------------

//	A support point of A - B: w = a - b, a on A and b on B (in A's frame), and their vertex indices.
template <typename P>
struct Vertex
{
	typename P::Vector w, a, b;
	int indexA, indexB;
};

//	GJK's last simplex, by its points' vertex indices: what EPA starts from (their points follow from the pair). The
//	same in every precision, so GJK in one can hand over to EPA in another.
struct Simplex
{
	int count;
	int indexA[4], indexB[4];
};

//	A and B with B's frame in A's.
template <typename P>
struct Pair
{
	Convex A, B;
	typename P::Matrix rotation;
	typename P::Vector position;
	typename P::Rotation orientationA;
	typename P::Vector positionA;
};

template <typename P>
B4_GJK_HD Pair<P> makePair(const Convex& a, const Convex& b)
{
	typedef typename P::Rotation Rotation;
	typedef typename P::Vector Vector;
	Pair<P> p;
	p.A = a;
	p.B = b;
	p.orientationA = as<Rotation>(a.orientation);
	p.positionA = as<Vector>(a.position);
	p.rotation = matrixFromQuat(conjugate(p.orientationA) * as<Rotation>(b.orientation));
	p.position = invRotate(p.orientationA, as<Vector>(b.position) - p.positionA);
	return p;
}

template <typename P>
B4_GJK_HD typename P::Vector pointA(const Pair<P>& p, int i)
{
	return as<typename P::Vector>(localPoint(p.A, i));
}
template <typename P>
B4_GJK_HD typename P::Vector pointB(const Pair<P>& p, int i)
{
	return mul(p.rotation, as<typename P::Vector>(localPoint(p.B, i))) + p.position;
}

template <typename P>
B4_GJK_HD Vertex<P> vertexOf(const Pair<P>& p, int indexA, int indexB)
{
	Vertex<P> v;
	v.indexA = indexA;
	v.indexB = indexB;
	v.a = pointA(p, indexA);
	v.b = pointB(p, indexB);
	v.w = v.a - v.b;
	return v;
}

//	The support point of A - B along d: A's furthest point along d, B's along -d (searched in P's SupportVector).
template <typename P>
B4_GJK_HD Vertex<P> support(const Pair<P>& p, typename P::Vector d)
{
	typedef typename P::SupportVector S;
	return vertexOf(p, supportIndex(p.A, as<S>(d)), supportIndex(p.B, as<S>(mulTranspose(p.rotation, -d))));
}

//	A point of A's frame in the world.
template <typename P>
B4_GJK_HD typename P::Vector toWorld(const Pair<P>& p, typename P::Vector x)
{
	return rotate(p.orientationA, x) + p.positionA;
}

//	-- btVoronoiSimplexSolver: the point of the simplex nearest the origin ---------------------------------------------------

//	A sub-simplex's nearest point: its barycentric coordinates and the vertices it uses (bit i: vertex i).
template <typename P>
struct SubSimplex
{
	typename P::Vector closest;
	typename P::Real bc[4];
	int used;
};

template <typename P, typename Real>
B4_GJK_HD void setBarycentric(SubSimplex<P>& r, Real a, Real b, Real c, Real d)
{
	r.bc[0] = a;
	r.bc[1] = b;
	r.bc[2] = c;
	r.bc[3] = d;
}

//	The point of segment ab nearest p.
template <typename P>
B4_GJK_HD void closestPtPointSegment(typename P::Vector p, typename P::Vector a, typename P::Vector b, SubSimplex<P>& r)
{
	typedef typename P::Real Real;
	typedef typename P::Vector Vector;
	Vector diff = p - a;
	Vector v = b - a;
	Real t = dot(v, diff);
	if (t > Real(0))
	{
		Real dotVV = dot(v, v);
		if (t < dotVV)
		{
			t /= dotVV;
			r.used = 3;
		}
		else
		{
			t = Real(1);
			r.used = 2;
		}
	}
	else
	{
		t = Real(0);
		r.used = 1;
	}
	setBarycentric(r, Real(1) - t, t, Real(0), Real(0));
	r.closest = a + t * v;
}

//	Ericson's closest point on triangle abc to p (Real-Time Collision Detection 5.1.5), by Voronoi regions. The edge
//	regions' tests take the face's barycentric coordinates as the book first states them, triple products such as
//	vc = n . ((a - p) x (b - p)), n = ab x ac, and their sum as |n|^2 (Bullet: the book's Lagrange-identity form
//	vc = d1 d4 - d3 d2, a difference of products of squared lengths, whose rounding grows as the square of the
//	triangle's length over its width and puts the origin in the wrong region of long thin triangles).
template <typename P>
B4_GJK_HD void closestPtPointTriangle(typename P::Vector p, typename P::Vector a, typename P::Vector b, typename P::Vector c,
									   SubSimplex<P>& result)
{
	typedef typename P::Real Real;
	typedef typename P::Vector Vector;
	const Real zero = Real(0), one = Real(1);
	//	Check if P in vertex region outside A
	Vector ab = b - a;
	Vector ac = c - a;
	Vector ap = p - a;
	Vector n = cross(ab, ac);
	Real d1 = dot(ab, ap);
	Real d2 = dot(ac, ap);
	if (d1 <= zero && d2 <= zero)
	{
		result.closest = a;
		result.used = 1;
		setBarycentric(result, one, zero, zero, zero);
		return;
	}

	//	Check if P in vertex region outside B
	Vector bp = p - b;
	Real d3 = dot(ab, bp);
	Real d4 = dot(ac, bp);
	if (d3 >= zero && d4 <= d3)
	{
		result.closest = b;
		result.used = 2;
		setBarycentric(result, zero, one, zero, zero);
		return;
	}

	//	Check if P in edge region of AB, if so return projection of P onto AB
	Real vc = dot(n, cross(a - p, b - p));
	if (vc <= zero && d1 >= zero && d3 <= zero)
	{
		Real v = d1 / (d1 - d3);
		result.closest = a + v * ab;
		result.used = 3;
		setBarycentric(result, one - v, v, zero, zero);
		return;
	}

	//	Check if P in vertex region outside C
	Vector cp = p - c;
	Real d5 = dot(ab, cp);
	Real d6 = dot(ac, cp);
	if (d6 >= zero && d5 <= d6)
	{
		result.closest = c;
		result.used = 4;
		setBarycentric(result, zero, zero, one, zero);
		return;
	}

	//	Check if P in edge region of AC, if so return projection of P onto AC
	Real vb = dot(n, cross(c - p, a - p));
	if (vb <= zero && d2 >= zero && d6 <= zero)
	{
		Real w = d2 / (d2 - d6);
		result.closest = a + w * ac;
		result.used = 5;
		setBarycentric(result, one - w, zero, w, zero);
		return;
	}

	//	Check if P in edge region of BC, if so return projection of P onto BC
	Real va = dot(n, cross(b - p, c - p));
	if (va <= zero && (d4 - d3) >= zero && (d5 - d6) >= zero)
	{
		Real w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
		result.closest = b + w * (c - b);
		result.used = 6;
		setBarycentric(result, zero, one - w, w, zero);
		return;
	}

	//	P inside face region. Compute Q through its barycentric coordinates (u,v,w)
	Real sum = dot(n, n);  //	(va + vb + vc)
	if (!(sum > zero))
	{
		//	(a sliver that rounding leaves in no region: its nearest edge)
		SubSimplex<P> e;
		closestPtPointSegment(p, a, b, result);
		closestPtPointSegment(p, b, c, e);
		if (lengthSq(e.closest - p) < lengthSq(result.closest - p))
		{
			result = e;
			result.used <<= 1;
			setBarycentric(result, zero, e.bc[0], e.bc[1], zero);
		}
		closestPtPointSegment(p, c, a, e);
		if (lengthSq(e.closest - p) < lengthSq(result.closest - p))
		{
			result = e;
			result.used = ((e.used & 1) ? 4 : 0) | ((e.used & 2) ? 1 : 0);
			setBarycentric(result, e.bc[1], zero, e.bc[0], zero);
		}
		return;
	}
	Real denom = one / sum;
	Real v = vb * denom;
	Real w = vc * denom;
	result.closest = a + ab * v + ac * w;
	result.used = 7;
	setBarycentric(result, one - v - w, v, w, zero);
}

//	Test if point p and d lie on opposite sides of plane through abc: 1 if they do, 0 if not, -1 when d lies in the plane
//	(Bullet: d's signed volume under 1e-4 in float, absolute; here relative, against the face's and d's sizes).
template <typename P>
B4_GJK_HD int pointOutsideOfPlane(typename P::Vector p, typename P::Vector a, typename P::Vector b, typename P::Vector c,
								   typename P::Vector d)
{
	typedef typename P::Real Real;
	typedef Tolerances<Real> Tol;
	typename P::Vector normal = cross(b - a, c - a);
	Real signp = dot(p - a, normal);
	Real signd = dot(d - a, normal);
	if (signd * signd <= Tol::flat() * Tol::flat() * lengthSq(normal) * lengthSq(d - a)) return -1;
	//	Points on opposite sides if expression signs are opposite
	return signp * signd < Real(0);
}

//	The newest point rule: when GJK adds a support point w that lies nearer the origin along v than v does (it adds no
//	other), the simplex's new nearest point is nearer than v, and w is one of the points it is made of. Rounding can
//	put that nearest point in a region without w, when w is far from v and the gain is below float resolution (a large
//	shape near a small one): GJK would then drop w, see no progress and stop early. So the simplex keeps w: the parts
//	of it that hold w are the only candidates (Bullet: Ericson's routines over all the regions).

//	The point of triangle abc nearest p on the parts of it that hold c: Ericson's regions, and where rounding puts p
//	in one without c, the part that adds c to it (vertex a: edge ac, vertex b: edge bc, edge ab: the face), with c's
//	coordinate clamped to 0.
template <typename P>
B4_GJK_HD void closestPtPointTriangleNewest(typename P::Vector p, typename P::Vector a, typename P::Vector b,
											 typename P::Vector c, SubSimplex<P>& r)
{
	typedef typename P::Real Real;
	closestPtPointTriangle(p, a, b, c, r);
	if (r.used & 4) return;
	if (r.used == 3)
	{
		r.used = 7;
		r.bc[2] = Real(0);
		return;
	}
	typename P::Vector o = r.used == 1 ? a : b;
	SubSimplex<P> e;
	closestPtPointSegment(p, o, c, e);
	Real t = e.used == 1 ? Real(0) : e.bc[1];
	r.closest = o + t * (c - o);
	if (r.used == 1)
	{
		r.used = 5;
		setBarycentric(r, Real(1) - t, Real(0), t, Real(0));
	}
	else
	{
		r.used = 6;
		setBarycentric(r, Real(0), Real(1) - t, t, Real(0));
	}
}

//	The point of tetrahedron abcd nearest p, d the newest point: false when p is inside it (Ericson 5.1.6's test of the
//	four faces' planes); else the nearest over the three faces that hold d (Bullet: over the faces whose planes p lies
//	beyond, any of the four).
template <typename P>
B4_GJK_HD bool closestPtPointTetrahedronNewest(typename P::Vector p, typename P::Vector a, typename P::Vector b,
												typename P::Vector c, typename P::Vector d, SubSimplex<P>& finalResult)
{
	typedef typename P::Real Real;
	int pointOutsideABC = pointOutsideOfPlane<P>(p, a, b, c, d);
	int pointOutsideACD = pointOutsideOfPlane<P>(p, a, c, d, b);
	int pointOutsideADB = pointOutsideOfPlane<P>(p, a, d, b, c);
	int pointOutsideBDC = pointOutsideOfPlane<P>(p, b, d, c, a);
	if (!pointOutsideABC && !pointOutsideACD && !pointOutsideADB && !pointOutsideBDC)
	{
		//	inside all four halfspaces
		finalResult.closest = p;
		finalResult.used = 15;
		return false;
	}
	const typename P::Vector w[4] = {a, b, c, d};
	const int faces[3][2] = {{0, 1}, {0, 2}, {1, 2}};
	Real bestSqDist = Tolerances<Real>::huge();
	for (int f = 0; f < 3; f++)
	{
		int i = faces[f][0], j = faces[f][1];
		SubSimplex<P> t;
		closestPtPointTriangleNewest(p, w[i], w[j], d, t);
		Real sqDist = lengthSq(t.closest - p);
		if (sqDist < bestSqDist)
		{
			bestSqDist = sqDist;
			finalResult.closest = t.closest;
			finalResult.used = ((t.used & 1) << i) | (((t.used >> 1) & 1) << j) | ((t.used & 4) << 1);
			Real bc[4] = {Real(0), Real(0), Real(0), Real(0)};
			bc[i] = t.bc[0];
			bc[j] = t.bc[1];
			bc[3] = t.bc[2];
			setBarycentric(finalResult, bc[0], bc[1], bc[2], bc[3]);
		}
	}
	return true;
}

enum SolveResult
{
	SOLVED,	 //	the nearest point, and the simplex reduced to the vertices it uses
	INSIDE,	 //	the origin inside the tetrahedron
};

//	The number of bits of `used` below bit i.
B4_GJK_HD int usedBelow(int used, int i) { return (i > 0 && (used & 1)) + (i > 1 && (used & 2)) + (i > 2 && (used & 4)) + (i > 3 && (used & 8)); }

//	btVoronoiSimplexSolver::updateClosestVectorAndPoints and reduceVertices: the simplex's point nearest the origin,
//	v = sum bc[i] w[i], with the simplex reduced to the vertices that it uses (in their order) and bc to theirs. The
//	last point is the newest, and stays (the newest point rule, above). V is any vertex with the support point w
//	(Vertex<P>, or within()'s, which keeps no witness points: gjk_within.h).
template <typename P, typename V>
B4_GJK_HD int solveSimplexOf(V s[4], int& count, typename P::Real bc[4], typename P::Vector& v)
{
	typedef typename P::Real Real;
	typedef typename P::Vector Vector;
	const Vector origin = vec<Vector>(0., 0., 0.);
	SubSimplex<P> r;
	switch (count)
	{
		case 1:
			bc[0] = Real(1);
			v = s[0].w;
			return SOLVED;
		case 2:
			closestPtPointSegment(origin, s[0].w, s[1].w, r);
			if (r.used == 1) r.used = 3;  //	(the newest point stays, at coordinate 0)
			break;
		case 3:
			closestPtPointTriangleNewest(origin, s[0].w, s[1].w, s[2].w, r);
			break;
		default:
			if (!closestPtPointTetrahedronNewest(origin, s[0].w, s[1].w, s[2].w, s[3].w, r))
			{
				//	(the barycentric coordinates of the origin, for the witness points of the overlap)
				Vector a = s[0].w, b = s[1].w, c = s[2].w, d = s[3].w;
				Real volume = dot(cross(b - a, c - a), d - a);
				bc[0] = dot(cross(b, c), d) / volume;
				bc[1] = dot(cross(a, d), c) / volume;
				bc[2] = dot(cross(a, b), d) / volume;
				bc[3] = Real(1) - bc[0] - bc[1] - bc[2];
				v = origin;
				return INSIDE;
			}
			break;
	}
	//	The k-th vertex kept is the used one with k used ones before it. (Constant indices only, in loops of constant
	//	bounds that the compiler unrolls, so that a GPU thread can keep the simplex in registers: an index that is a
	//	variable puts the array in local memory.)
	V kept[4];
	Real keptBc[4];
	for (int k = 0; k < 4; k++)
	{
		kept[k] = s[k];
		keptBc[k] = bc[k];
		for (int i = k; i < 4; i++)
			if (i < count && (r.used >> i & 1) && usedBelow(r.used, i) == k)
			{
				kept[k] = s[i];
				keptBc[k] = r.bc[i];
			}
	}
	count = usedBelow(r.used, count);
	for (int k = 0; k < 4; k++) s[k] = kept[k], bc[k] = keptBc[k];
	//	(the nearest point from the kept vertices, as Bullet's m_cachedP1 - m_cachedP2)
	v = origin;
	for (int i = 0; i < 4; i++)
		if (i < count) v += bc[i] * s[i].w;
	return SOLVED;
}
template <typename P>
B4_GJK_HD int solveSimplex(Vertex<P> s[4], int& count, typename P::Real bc[4], typename P::Vector& v)
{
	return solveSimplexOf<P>(s, count, bc, v);
}

//	-- GJK ------------------------------------------------------------------------------------------------------------------

template <typename P>
B4_GJK_HD void witnessPoints(const Vertex<P> s[4], int count, const typename P::Real bc[4], typename P::Vector& pa,
							  typename P::Vector& pb)
{
	pa = pb = vec<typename P::Vector>(0., 0., 0.);
	for (int i = 0; i < count; i++)
	{
		pa += bc[i] * s[i].a;
		pb += bc[i] * s[i].b;
	}
}

//	btGjkPairDetector::getClosestPointsNonVirtual's GJK distance, in precision P (Float32, Float64 or Mixed: see
//	above). SEPARATED with the distance, the witness points and the normal from A towards B; OVERLAP (distance 0,
//	normal zero) when the last simplex holds the origin or comes within rounding of it; MAX_ITERATIONS at the limit.
//	`simplex` (optional) gets the last simplex, EPA's start.
template <typename P = Float32>
B4_GJK_HD typename P::Answer gjk(const Convex& a, const Convex& b, Simplex* simplex = nullptr)
{
	typedef typename P::Real Real;
	typedef typename P::Vector Vector;
	typedef Tolerances<Real> Tol;
	Pair<P> p = makePair<P>(a, b);
	Vertex<P> s[4], backup[4];
	Real bc[4] = {Real(1), Real(0), Real(0), Real(0)}, backupBc[4];
	int count = 0, backupCount = 0;
	int lastA = -1, lastB = -1;	 //	the last support point (Bullet's m_lastW: it may have left the simplex)

	//	v, the simplex's point nearest the origin, as its direction u (unit) and length |v| = u . s[0].w. (Bullet: v from
	//	the barycentric coordinates, whose direction rounding swamps when |v| is much smaller than the simplex's points:
	//	here u is the simplex's own geometry, a face's normal or an edge's perpendicular, as Box3D's search direction.)
	//	(Bullet starts from its cached separating axis, (0, 1, 0) on a new pair; here from a point of A - B)
	Vector u = pointA(p, 0) - pointB(p, 0);
	u = lengthSq(u) > Real(0) ? u / length(u) : vec<Vector>(1., 0., 0.);
	Real distance = Tol::huge();
	//	what the precision resolves of distances between the simplex's points: two steps of the largest point's length
	//	(gaps and progress below it are rounding)
	Real resolution = Real(0);
	int stalls = 0;	 //	steps in a row that brought v no closer than that
	int status = SEPARATED;
	int iteration = 0;
	for (;; iteration++)
	{
		if (iteration == GJK_MAX_ITERATIONS)
		{
			status = MAX_ITERATIONS;
			break;
		}
		Vertex<P> w = support(p, -u);

		//	exit 0: the new point is already in the simplex (by its vertices: exact)
		bool inSimplex = w.indexA == lastA && w.indexB == lastB;
		for (int i = 0; i < count; i++) inSimplex |= w.indexA == s[i].indexA && w.indexB == s[i].indexB;
		if (inSimplex) break;
		lastA = w.indexA;
		lastB = w.indexB;

		//	are we getting any closer ? (Bullet: |v|^2 - v . w <= |v|^2 REL_ERROR2, the gap between v and the support
		//	point along v; here from their difference, |v| = u . s[0].w, and no finer than the precision resolves it:
		//	points metres long leave a gap of their rounding however near the hulls are)
		if (count > 0 && dot(u, s[0].w - w.w) <= maximum(distance * Tol::relError2(), resolution)) break;

		for (int i = 0; i < count; i++) backup[i] = s[i], backupBc[i] = bc[i];
		backupCount = count;
		s[count++] = w;

		//	calculate the closest point to the origin (update vector v)
		Vector newV;
		if (solveSimplex(s, count, bc, newV) == INSIDE)
		{
			status = OVERLAP;
			break;
		}
		Vector direction = count == 1	? s[0].w
						   : count == 2 ? cross(s[1].w - s[0].w, cross(s[0].w, s[1].w - s[0].w))
										: cross(s[1].w - s[0].w, s[2].w - s[0].w);
		if (count == 3 && dot(direction, s[0].w) < Real(0)) direction = -direction;
		Real directionLength = length(direction);
		Real largest = Real(0);
		for (int i = 0; i < count; i++) largest = maximum(largest, lengthSq(s[i].w));
		Vector newU = directionLength > Real(0) ? direction / directionLength : vec<Vector>(0., 0., 0.);
		Real newDistance = dot(newU, s[0].w);
		if (!(newDistance > Real(8) * Tol::epsilon() * squareRoot(largest)))
		{
			status = OVERLAP;  //	touching, within rounding
			break;
		}
		//	are we getting any closer ? A step can bring v closer by less than the precision resolves, though the gap says
		//	GJK has not converged: when the support point is far from v (a large shape near a small one), the triangle's
		//	nearest point moves by about (gap |v|)^2 / (2 |v| |w - v|^2). Such a step is kept for the direction it brings,
		//	and GJK stops after GJK_MAX_STALLS of them in a row; one that is farther beyond rounding is undone. (Bullet
		//	stops at the first step that brings |v|^2 less than SIMD_EPSILON of itself closer, keeping its new simplex but
		//	its old v.)
		resolution = Real(2) * Tol::epsilon() * squareRoot(largest);
		if (newDistance > distance + Real(2) * resolution)
		{
			for (int i = 0; i < backupCount; i++) s[i] = backup[i], bc[i] = backupBc[i];
			count = backupCount;
			break;
		}
		stalls = distance - newDistance > resolution ? 0 : stalls + 1;
		distance = newDistance;
		u = newU;
		if (stalls == GJK_MAX_STALLS) break;
	}

	if (simplex)
	{
		simplex->count = count;
		for (int i = 0; i < 4; i++)
		{
			simplex->indexA[i] = i < count ? s[i].indexA : 0;
			simplex->indexB[i] = i < count ? s[i].indexB : 0;
		}
	}

	typename P::Answer r;
	Vector pa, pb;
	witnessPoints(s, count, bc, pa, pb);
	r.pointA = toWorld(p, pa);
	r.pointB = toWorld(p, pb);
	r.iterations = iteration;
	r.status = status;
	if (status == OVERLAP || count == 0)
	{
		r.status = OVERLAP;
		r.distance = Real(0);
		r.normal = vec<Vector>(0., 0., 0.);
		return r;
	}
	r.distance = length(pb - pa);
	r.normal = rotate(p.orientationA, -u);	//	(from A towards B: v = a - b points the other way)
	return r;
}

//	GJK alone (gjk_distance.h).
template <typename P = Float32>
B4_GJK_HD typename P::Answer distance(const Convex& a, const Convex& b)
{
	return gjk<P>(a, b, nullptr);
}

//	-- EPA ------------------------------------------------------------------------------------------------------------------

template <typename P>
struct EpaFace
{
	typename P::Vector n;		 //	unit outward normal
	typename P::Real offset;	 //	its plane's: n . x for x on it
	typename P::Real d;			 //	the origin's distance to the face (its plane's offset, or its nearest edge's distance
								 //	when the origin projects outside it): what picks the face nearest the origin
	unsigned char c[3];			 //	vertices, counterclockwise seen from outside
	unsigned char f[3];			 //	the face across edge i (c[i], c[i + 1])
	unsigned char e[3];			 //	which edge of f[i] that is
	unsigned char pass;			 //	the expansion that last visited it
};

enum EpaStatus
{
	EPA_VALID,
	EPA_ACCURACY_REACHED,
	EPA_TOUCHING,
	EPA_DEGENERATED,
	EPA_NON_CONVEX,
	EPA_INVALID_HULL,
	EPA_OUT_OF_FACES,
	EPA_OUT_OF_VERTICES,
	EPA_FALLBACK,
};

//	The polytope: vertices, faces, the faces in the hull (hull[slot[f]] == f) and the free ones.
template <typename P>
struct Epa
{
	typename P::Vector w[EPA_MAX_VERTICES];
	int indexA[EPA_MAX_VERTICES], indexB[EPA_MAX_VERTICES];
	int numVertices;
	EpaFace<P> faces[EPA_MAX_FACES];
	unsigned char hull[EPA_MAX_FACES], slot[EPA_MAX_FACES], stock[EPA_MAX_FACES];
	int numHull, numStock;
	typename P::Real scale;	 //	the polytope's size: its largest |w|
	int status;
};

constexpr int EPA_NO_FACE = 255;

template <typename P>
B4_GJK_HD void epaBind(Epa<P>& E, int fa, int ea, int fb, int eb)
{
	E.faces[fa].e[ea] = (unsigned char)eb;
	E.faces[fa].f[ea] = (unsigned char)fb;
	E.faces[fb].e[eb] = (unsigned char)ea;
	E.faces[fb].f[eb] = (unsigned char)fa;
}

template <typename P>
B4_GJK_HD void epaRemoveFromHull(Epa<P>& E, int face)
{
	int k = E.slot[face];
	int last = E.hull[--E.numHull];
	E.hull[k] = (unsigned char)last;
	E.slot[last] = (unsigned char)k;
}

template <typename P>
B4_GJK_HD int epaAddVertex(Epa<P>& E, const Vertex<P>& v)
{
	int i = E.numVertices++;
	E.w[i] = v.w;
	E.indexA[i] = v.indexA;
	E.indexB[i] = v.indexB;
	E.scale = maximum(E.scale, length(v.w));
	return i;
}

//	btGjkEpa2's getedgedist: when the origin projects outside edge ab of the face, its distance to that edge.
template <typename P>
B4_GJK_HD bool epaEdgeDistance(const Epa<P>& E, typename P::Vector n, int ia, int ib, typename P::Real& dist)
{
	typedef typename P::Real Real;
	typedef typename P::Vector Vector;
	Vector a = E.w[ia], b = E.w[ib];
	Vector ba = b - a;
	Vector n_ab = cross(ba, n);	 //	Outward facing edge normal direction, on triangle plane
	Real a_dot_nab = dot(a, n_ab);	//	Only care about the sign to determine inside/outside, so not normalization required
	if (a_dot_nab < Real(0))
	{
		//	Outside of edge a->b
		Real ba_l2 = lengthSq(ba);
		Real a_dot_ba = dot(a, ba);
		Real b_dot_ba = dot(b, ba);
		if (a_dot_ba > Real(0))
			dist = length(a);  //	Pick distance vertex a
		else if (b_dot_ba < Real(0))
			dist = length(b);  //	Pick distance vertex b
		else
		{
			//	Pick distance to edge a->b
			Real a_dot_b = dot(a, b);
			dist = squareRoot(maximum((lengthSq(a) * lengthSq(b) - a_dot_b * a_dot_b) / ba_l2, Real(0)));
		}
		return true;
	}
	return false;
}

//	A new face abc from the stock into the hull (EPA_NO_FACE when degenerate, or, unless forced, when the origin lies
//	beyond it: the polytope would not be convex).
template <typename P>
B4_GJK_HD int epaNewFace(Epa<P>& E, int a, int b, int c, bool forced)
{
	typedef typename P::Real Real;
	typedef typename P::Vector Vector;
	typedef Tolerances<Real> Tol;
	if (E.numStock == 0)
	{
		E.status = EPA_OUT_OF_FACES;
		return EPA_NO_FACE;
	}
	int face = E.stock[E.numStock - 1];
	EpaFace<P>& F = E.faces[face];
	F.pass = 0;
	F.c[0] = (unsigned char)a;
	F.c[1] = (unsigned char)b;
	F.c[2] = (unsigned char)c;
	Vector ab = E.w[b] - E.w[a], ac = E.w[c] - E.w[a];
	F.n = cross(ab, ac);
	Real l = length(F.n);
	if (!(l > Tol::epaDegenerate() * squareRoot(lengthSq(ab) * lengthSq(ac))))
	{
		E.status = EPA_DEGENERATED;
		return EPA_NO_FACE;
	}
	Vector n = F.n / l;
	F.offset = dot(E.w[a], F.n) / l;
	if (!(epaEdgeDistance(E, n, a, b, F.d) || epaEdgeDistance(E, n, b, c, F.d) || epaEdgeDistance(E, n, c, a, F.d)))
	{
		//	Origin projects to the interior of the triangle: use distance to triangle plane
		F.d = F.offset;
	}
	F.n = n;
	//	(the origin beyond the new face's plane: Bullet tests d, which is never negative when the origin projects
	//	outside the face)
	if (!forced && F.offset < -Tol::epaPlaneEps() * E.scale)
	{
		E.status = EPA_NON_CONVEX;
		return EPA_NO_FACE;
	}
	E.numStock--;
	E.slot[face] = (unsigned char)E.numHull;
	E.hull[E.numHull++] = (unsigned char)face;
	return face;
}

//	The hull's face nearest the origin.
template <typename P>
B4_GJK_HD int epaFindBest(const Epa<P>& E)
{
	typedef typename P::Real Real;
	int best = E.hull[0];
	Real bestD = E.faces[best].d * E.faces[best].d;
	for (int k = 1; k < E.numHull; k++)
	{
		int f = E.hull[k];
		Real d = E.faces[f].d * E.faces[f].d;
		if (d < bestD)
		{
			bestD = d;
			best = f;
		}
	}
	return best;
}

//	btGjkEpa2's expand, without the recursion: from `face`, reached across its edge `edge`, find the faces that vertex w
//	sees (each is removed: appended to `removed`, for the stock once the horizon is complete) and add a face from w to
//	each edge of the horizon, in order around it. false when a new face fails (degenerate, or not convex).
struct EpaHorizon
{
	int cf, ff, nf;	 //	the current and the first new face, and how many
};

template <typename P>
B4_GJK_HD bool epaExpand(Epa<P>& E, int pass, int w, int face, int edge, EpaHorizon& horizon, unsigned char* removed,
						  int& numRemoved)
{
	typedef typename P::Real Real;
	struct Frame
	{
		unsigned char face, edge, state;
	};
	Frame stack[EPA_MAX_FACES];
	int top = 0;
	stack[top++] = {(unsigned char)face, (unsigned char)edge, 0};
	bool result = true;
	const Real eps = Tolerances<Real>::epaPlaneEps() * E.scale;
	while (top > 0)
	{
		Frame& fr = stack[top - 1];
		EpaFace<P>& F = E.faces[fr.face];
		const int e1 = fr.edge == 2 ? 0 : fr.edge + 1;
		const int e2 = fr.edge == 0 ? 2 : fr.edge - 1;
		if (fr.state == 0)
		{
			if (F.pass == pass)
			{
				//	seen already from the other side: an inner edge (Bullet's expand returns false here)
				result = true;
				top--;
				continue;
			}
			if (dot(F.n, E.w[w]) - F.offset < -eps)
			{
				//	w does not see this face: the edge is on the horizon
				int nf = epaNewFace(E, F.c[e1], F.c[fr.edge], w, false);
				if (nf == EPA_NO_FACE)
				{
					result = false;
					top--;
					continue;
				}
				epaBind(E, nf, 0, fr.face, fr.edge);
				if (horizon.cf != EPA_NO_FACE)
					epaBind(E, horizon.cf, 1, nf, 2);
				else
					horizon.ff = nf;
				horizon.cf = nf;
				horizon.nf++;
				result = true;
				top--;
				continue;
			}
			//	w sees it: it goes, and the search goes on across its two other edges
			F.pass = (unsigned char)pass;
			fr.state = 1;
			stack[top++] = {F.f[e1], F.e[e1], 0};
			continue;
		}
		if (fr.state == 1)
		{
			if (!result)
			{
				top--;
				continue;
			}
			fr.state = 2;
			stack[top++] = {F.f[e2], F.e[e2], 0};
			continue;
		}
		if (result)
		{
			epaRemoveFromHull(E, fr.face);
			removed[numRemoved++] = fr.face;
		}
		top--;
	}
	return result;
}

template <typename V>
B4_GJK_HD auto det(V a, V b, V c) -> decltype(dot(a, b))
{
	return dot(a, cross(b, c));
}

//	btGjkEpa2's GJK::EncloseOrigin, without the recursion: grows a simplex that holds the origin into a tetrahedron by
//	support points along the axes, the normals of a segment and the normal of a triangle. true with s[0..3].
template <typename P>
B4_GJK_HD bool encloseTetrahedron(const Vertex<P> s[4])
{
	typedef typename P::Vector Vector;
	Vector a = s[0].w - s[3].w, b = s[1].w - s[3].w, c = s[2].w - s[3].w;
	typename P::Real volume = absolute(det(a, b, c));
	return volume > Tolerances<typename P::Real>::flat() * length(a) * length(b) * length(c);
}

template <typename P>
B4_GJK_HD bool encloseTriangle(const Pair<P>& p, Vertex<P> s[4])
{
	typename P::Vector n = cross(s[1].w - s[0].w, s[2].w - s[0].w);
	if (lengthSq(n) > typename P::Real(0))
	{
		s[3] = support(p, n);
		if (encloseTetrahedron(s)) return true;
		s[3] = support(p, -n);
		if (encloseTetrahedron(s)) return true;
	}
	return false;
}

template <typename P>
B4_GJK_HD bool encloseSegment(const Pair<P>& p, Vertex<P> s[4])
{
	typedef typename P::Vector Vector;
	Vector d = s[1].w - s[0].w;
	for (int i = 0; i < 3; i++)
	{
		Vector axis = vec<Vector>(i == 0 ? 1. : 0., i == 1 ? 1. : 0., i == 2 ? 1. : 0.);
		Vector q = cross(d, axis);
		if (lengthSq(q) > typename P::Real(0))
		{
			s[2] = support(p, q);
			if (encloseTriangle(p, s)) return true;
			s[2] = support(p, -q);
			if (encloseTriangle(p, s)) return true;
		}
	}
	return false;
}

template <typename P>
B4_GJK_HD bool enclosePoint(const Pair<P>& p, Vertex<P> s[4])
{
	typedef typename P::Vector Vector;
	for (int i = 0; i < 3; i++)
	{
		Vector axis = vec<Vector>(i == 0 ? 1. : 0., i == 1 ? 1. : 0., i == 2 ? 1. : 0.);
		s[1] = support(p, axis);
		if (encloseSegment(p, s)) return true;
		s[1] = support(p, -axis);
		if (encloseSegment(p, s)) return true;
	}
	return false;
}

template <typename P>
B4_GJK_HD bool encloseOrigin(const Pair<P>& p, Vertex<P> s[4], int count)
{
	switch (count)
	{
		case 1:
			return enclosePoint(p, s);
		case 2:
			return encloseSegment(p, s);
		case 3:
			return encloseTriangle(p, s);
		case 4:
			return encloseTetrahedron(s);
	}
	return false;
}

//	btGjkEpa2's EPA::Evaluate, in precision P, from GJK's last simplex (one that holds the origin: gjk's OVERLAP, in
//	any precision). OVERLAP with distance -depth, the normal from A towards B (B moved along it by the depth just
//	touches A), and the witness points, B's the depth behind A's along the normal; MAX_ITERATIONS when the polytope ran
//	out of vertices, EPA_FAILED when it could not grow (the last estimate). A simplex that cannot grow into a
//	tetrahedron (the hulls are flat, or touch) is an OVERLAP of depth 0, with no normal.
template <typename P = Float32>
B4_GJK_HD typename P::Answer epa(const Convex& a, const Convex& b, const Simplex& simplex)
{
	typedef typename P::Real Real;
	typedef typename P::Vector Vector;
	typedef Tolerances<Real> Tol;
	const Vector zero = vec<Vector>(0., 0., 0.);
	Pair<P> p = makePair<P>(a, b);
	Vertex<P> s[4];
	for (int i = 0; i < simplex.count; i++) s[i] = vertexOf(p, simplex.indexA[i], simplex.indexB[i]);

	typename P::Answer r;
	r.iterations = 0;
	if (simplex.count < 1 || !encloseOrigin(p, s, simplex.count))
	{
		//	Fallback: no volume around the origin
		r.status = OVERLAP;
		r.distance = Real(0);
		r.normal = zero;
		Vector x = simplex.count >= 1 ? s[0].a : pointA(p, 0);
		r.pointA = r.pointB = toWorld(p, x);
		return r;
	}

	Epa<P> E;
	E.numVertices = 0;
	E.numHull = 0;
	E.numStock = EPA_MAX_FACES;
	for (int i = 0; i < EPA_MAX_FACES; i++) E.stock[i] = (unsigned char)(EPA_MAX_FACES - 1 - i);
	E.scale = Real(0);
	E.status = EPA_VALID;

	//	Orient simplex
	if (det(s[0].w - s[3].w, s[1].w - s[3].w, s[2].w - s[3].w) < Real(0))
	{
		Vertex<P> t = s[0];
		s[0] = s[1];
		s[1] = t;
	}
	for (int i = 0; i < 4; i++) epaAddVertex(E, s[i]);
	//	Build initial hull
	int tetra[4] = {epaNewFace(E, 0, 1, 2, true), epaNewFace(E, 1, 0, 3, true), epaNewFace(E, 2, 1, 3, true),
					epaNewFace(E, 0, 2, 3, true)};
	int outer = EPA_NO_FACE;
	int iterations = 0;
	if (E.numHull == 4)
	{
		epaBind(E, tetra[0], 0, tetra[1], 0);
		epaBind(E, tetra[0], 1, tetra[2], 0);
		epaBind(E, tetra[0], 2, tetra[3], 0);
		epaBind(E, tetra[1], 1, tetra[3], 2);
		epaBind(E, tetra[1], 2, tetra[2], 1);
		epaBind(E, tetra[2], 2, tetra[3], 1);
		int best = epaFindBest(E);
		outer = best;
		E.status = EPA_VALID;
		int pass = 0;
		for (;; iterations++)
		{
			if (E.numVertices == EPA_MAX_VERTICES)
			{
				E.status = EPA_OUT_OF_VERTICES;
				break;
			}
			EpaFace<P>& B = E.faces[best];
			B.pass = (unsigned char)(++pass);
			Vertex<P> w = support(p, B.n);
			//	(a support point the polytope holds already: as far as it goes)
			bool known = false;
			for (int i = 0; i < E.numVertices; i++) known |= E.indexA[i] == w.indexA && E.indexB[i] == w.indexB;
			const Real wdist = dot(B.n, w.w) - B.offset;
			if (known || !(wdist > Tol::epaAccuracy() * maximum(E.scale, length(w.w))))
			{
				E.status = EPA_ACCURACY_REACHED;
				break;
			}
			int iw = epaAddVertex(E, w);
			EpaHorizon horizon = {EPA_NO_FACE, EPA_NO_FACE, 0};
			unsigned char removed[EPA_MAX_FACES];
			int numRemoved = 0;
			bool valid = true;
			for (int j = 0; j < 3 && valid; j++)
				valid &= epaExpand(E, pass, iw, B.f[j], B.e[j], horizon, removed, numRemoved);
			if (!(valid && horizon.nf >= 3))
			{
				E.status = EPA_INVALID_HULL;
				break;
			}
			epaBind(E, horizon.cf, 1, horizon.ff, 2);
			epaRemoveFromHull(E, best);
			removed[numRemoved++] = (unsigned char)best;
			for (int k = 0; k < numRemoved; k++) E.stock[E.numStock++] = removed[k];
			best = epaFindBest(E);
			outer = best;
		}
	}
	if (outer == EPA_NO_FACE)
	{
		//	(a tetrahedron with a degenerate face: no volume)
		r.status = OVERLAP;
		r.distance = Real(0);
		r.normal = zero;
		r.pointA = r.pointB = toWorld(p, s[0].a);
		return r;
	}

	//	The witness points: the nearest face's point nearest the origin
	const EpaFace<P>& F = E.faces[outer];
	SubSimplex<P> nearest;
	closestPtPointTriangle(zero, E.w[F.c[0]], E.w[F.c[1]], E.w[F.c[2]], nearest);
	Vector pa = zero, pb = zero;
	for (int i = 0; i < 3; i++)
	{
		pa += nearest.bc[i] * pointA(p, E.indexA[F.c[i]]);
		pb += nearest.bc[i] * pointB(p, E.indexB[F.c[i]]);
	}
	r.distance = -F.d;
	r.normal = rotate(p.orientationA, F.n);
	r.pointA = toWorld(p, pa);
	r.pointB = toWorld(p, pb);
	r.iterations = iterations;
	r.status = E.status == EPA_ACCURACY_REACHED ? OVERLAP
			   : E.status == EPA_OUT_OF_VERTICES ? MAX_ITERATIONS
												  : EPA_FAILED;
	return r;
}

//	GJK, then EPA when the hulls overlap: the distance, negative when they overlap.
template <typename P = Float32>
B4_GJK_HD typename P::Answer signedDistance(const Convex& a, const Convex& b)
{
	Simplex simplex;
	typename P::Answer r = gjk<P>(a, b, &simplex);
	if (r.status != OVERLAP) return r;
	typename P::Answer e = epa<P>(a, b, simplex);
	e.iterations += r.iterations;
	return e;
}

}  // namespace bullet
}  // namespace b4_gjk

#endif  //B4_GJK_EPA_BULLET_H
