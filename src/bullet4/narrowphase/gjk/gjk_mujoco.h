/*
Copyright 2025 The Newton Developers

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

	http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

Modified: ported from Python/Warp to CUDA C++ (__host__ __device__) for Metamorphysics. Source:
mujoco_warp/_src/collision_gjk.py of MuJoCo Warp (https://github.com/google-deepmind/mujoco_warp) at commit eb912f1
(mujoco-warp 3.14.0): gjk, _gjk_support, support (its MESH branch), _subdistance, _S3D, _S2D, _S1D,
_project_origin_line, _project_origin_plane, _det3, _same_sign, _linear_combine and the constants; quat_to_mat from
mujoco_warp/_src/math.py. The GJK distance only, not EPA or multicontact.

The algorithm, constants, branch structure and comments are the original's, function by function in its order, so the
two can be read side by side; the original's names are kept, without the leading underscore (reserved in C++).
Float32 throughout, as Warp's float. distance() at the bottom calls gjk as MuJoCo Warp's collision driver does for a
pair of mesh geoms. With floating-point contraction off on both sides (Warp's fuse_fp=False; the host build, or nvcc
--fmad=false) the port reproduces the original bit for bit: distance, witness points, status and iterations
(test/gjk/test_gjk_mujoco_port.py). With contraction on, as both compile by default, Warp and nvcc fuse
some products differently: float noise.

Deviations from the original:
	-	support: only the MESH branch, and of it only the exhaustive search over the vertices (the branch taken when
		geom.graphadr == -1 or geom.vertnum < 10). The hill climbing over MuJoCo's mesh graph needs
		mjModel.mesh_graph, which MMP hulls do not have; the other geom types (sphere, box, capsule, ellipsoid,
		cylinder, hfield, triangle, flex) are dropped, and with them the geomtype arguments.
	-	No geom.margin: the inflation `sp.point += dir * (0.5 * geom.margin)` is dropped (MMP hulls have no margin;
		MuJoCo's geom_margin defaults to 0, with which the line does nothing).
	-	Geom holds only what the mesh support reads: pos, rot, the vertices and their number, and the support cache
		index. The vertices are the Convex's own float4 array (w unused) rather than a slice of mjModel.mesh_vert, so
		vertadr is 0 and a cached index is the vertex's index.
	-	The support cache geom.index is kept within a query (the cached vertex wins ties, as in the original); it
		starts at -1 as MuJoCo Warp's collision pairs do, and is not returned (GJKResult.index1/index2 dropped).
	-	The bookkeeping that only EPA and multicontact read is dropped: SupportPoint.vertex_index, simplex_index1/2 and
		the GJKResult fields simplex, simplex1, simplex2, simplex_index1/2, index1, index2.
	-	mat43 is an array of four Vec3, wp.vec4 / wp.vec2 arrays of floats, wp.mat33 b4_gjk::Mat3 (by columns, the
		same products in the same order); tuples are returned through reference arguments.
	-	wp.where(n == 0, x1_0, _linear_combine(...)) evaluates both sides in Warp, the port only the chosen one
		(neither has side effects).
	-	Instrumentation, not changing the algorithm: GJKResult also counts the main loop's support evaluations
		(iterations) and records whether the loop ran out of gjk_iterations (exhausted).
*/
#ifndef B4_GJK_MUJOCO_H
#define B4_GJK_MUJOCO_H

#include "gjk_common.h"

namespace b4_gjk
{
namespace mujoco
{
//	Warp compiles Python float constants as float32.
constexpr float FLOAT_MIN = -1e30f;
constexpr float FLOAT_MAX = 1e30f;

constexpr float MINVAL = 1e-15f;
constexpr float MINVAL2 = 1e-30f;
constexpr float MAXVAL = 1e15f;
constexpr float MAXVAL2 = 1e30f;

//	(MIN_DIST2..4, MIN_EPATOL, FACE_TOL, EDGE_TOL, INTERSECT_TOL and the face bits are EPA's and multicontact's.)

//	The model options MuJoCo Warp's collision driver passes to gjk (collision_convex.py ccd_kernel_builder /
//	eval_ccd_write_contact: opt_ccd_tolerance and m.opt.ccd_iterations; types.py Option), at MuJoCo's defaults
//	(mjOption: ccd_tolerance 1e-6, ccd_iterations 35).
constexpr float CCD_TOLERANCE = 1e-6f;
constexpr int CCD_ITERATIONS = 35;

//	A geom for the support function (collision_core.py Geom), reduced to a mesh's fields.
struct Geom
{
	Vec3 pos;
	Mat3 rot;
	const float4* vert;	 //	the mesh's vertices in the geom frame (vertadr 0)
	int vertnum;
	int index;	//	support cache: the last support vertex, -1 none
};

struct SupportPoint
{
	Vec3 point;
	int cached_index;
};

struct GJKResult
{
	bool separated;
	float dist;
	Vec3 x1;
	Vec3 x2;
	int dim;
	//	(the port's own instrumentation)
	int iterations;	 //	support evaluations of the main loop
	bool exhausted;	 //	the loop ran all gjk_iterations short of convergence
};

B4_GJK_HD Vec3 vertex(const Geom& geom, int i) { return makeVec3(geom.vert[i].x, geom.vert[i].y, geom.vert[i].z); }

//	wp.sign: -1 for negative, else 1.
B4_GJK_HD float sign(float x) { return x < 0.f ? -1.f : 1.f; }

//	v[i] of a wp.vec3.
B4_GJK_HD float component(Vec3 v, int i) { return i == 0 ? v.x : (i == 1 ? v.y : v.z); }

//	math.py quat_to_mat. MuJoCo's quaternion is (w, x, y, z), MMP's (x, y, z, w).
B4_GJK_HD Mat3 quat_to_mat(Quat q)
{
	const float quat[4] = {q.w, q.x, q.y, q.z};
	float q00 = quat[0] * quat[0];
	float q01 = quat[0] * quat[1];
	float q02 = quat[0] * quat[2];
	float q03 = quat[0] * quat[3];
	float q11 = quat[1] * quat[1];
	float q12 = quat[1] * quat[2];
	float q13 = quat[1] * quat[3];
	float q22 = quat[2] * quat[2];
	float q23 = quat[2] * quat[3];
	float q33 = quat[3] * quat[3];

	//	wp.mat33(row 0, row 1, row 2), stored here by its columns
	Mat3 m;
	m.cx = makeVec3(q00 + q11 - q22 - q33, 2.f * (q12 + q03), 2.f * (q13 - q02));
	m.cy = makeVec3(2.f * (q12 - q03), q00 - q11 + q22 - q33, 2.f * (q23 + q01));
	m.cz = makeVec3(2.f * (q13 + q02), 2.f * (q23 - q01), q00 - q11 - q22 + q33);
	return m;
}

B4_GJK_HD SupportPoint support(const Geom& geom, Vec3 dir)
{
	SupportPoint sp;
	sp.point = zero3();
	sp.cached_index = -1;

	//	(wp.transpose(geom.rot) @ dir)
	Vec3 local_dir = mulTranspose(geom.rot, dir);
	//	geomtype == GeomType.MESH, geom.graphadr == -1:
	float max_dist = FLOAT_MIN;
	if (geom.index > -1)
	{
		sp.cached_index = geom.index;
		max_dist = dot(vertex(geom, geom.index), local_dir);
		sp.point = vertex(geom, geom.index);
	}
	//	exhaustive search over all vertices
	for (int i = 0; i < geom.vertnum; i++)
	{
		Vec3 vert = vertex(geom, i);
		float dist = dot(vert, local_dir);
		if (dist > max_dist)
		{
			max_dist = dist;
			sp.point = vert;
			sp.cached_index = i;  //	(geom.vertadr + i)
		}
	}

	sp.point = mul(geom.rot, sp.point) + geom.pos;
	return sp;
}

B4_GJK_HD Vec3 linear_combine(int n, const float scl[4], const Vec3 mat[4])
{
	if (n == 1)
		return scl[0] * mat[0];
	if (n == 2)
		return scl[0] * mat[0] + scl[1] * mat[1];
	if (n == 3)
		return scl[0] * mat[0] + scl[1] * mat[1] + scl[2] * mat[2];
	return scl[0] * mat[0] + scl[1] * mat[1] + scl[2] * mat[2] + scl[3] * mat[3];
}

//	(declared ahead: the original's order below)
B4_GJK_HD void S3D(float lmbda[4], Vec3 s1, Vec3 s2, Vec3 s3, Vec3 s4);
B4_GJK_HD void S2D(float lmbda[3], Vec3 s1, Vec3 s2, Vec3 s3);
B4_GJK_HD void S1D(float lmbda[2], Vec3 s1, Vec3 s2);

B4_GJK_HD void subdistance(float lmbda[4], int n, const Vec3 simplex[4])
{
	if (n == 4)
	{
		S3D(lmbda, simplex[0], simplex[1], simplex[2], simplex[3]);
		return;
	}
	if (n == 3)
	{
		float lmbda3[3];
		S2D(lmbda3, simplex[0], simplex[1], simplex[2]);
		lmbda[0] = lmbda3[0];
		lmbda[1] = lmbda3[1];
		lmbda[2] = lmbda3[2];
		lmbda[3] = 0.f;
		return;
	}
	if (n == 2)
	{
		float lmbda2[2];
		S1D(lmbda2, simplex[0], simplex[1]);
		lmbda[0] = lmbda2[0];
		lmbda[1] = lmbda2[1];
		lmbda[2] = 0.f;
		lmbda[3] = 0.f;
		return;
	}
	lmbda[0] = 1.f;
	lmbda[1] = 0.f;
	lmbda[2] = 0.f;
	lmbda[3] = 0.f;
}

B4_GJK_HD float det3(Vec3 v1, Vec3 v2, Vec3 v3) { return dot(v1, cross(v2, v3)); }

B4_GJK_HD int same_sign(float a, float b)
{
	if (a > 0.f && b > 0.f)
		return 1;
	if (a < 0.f && b < 0.f)
		return -1;
	return 0;
}

B4_GJK_HD Vec3 project_origin_line(Vec3 v1, Vec3 v2)
{
	Vec3 diff = v2 - v1;
	float scl = -(dot(v2, diff) / dot(diff, diff));
	return v2 + scl * diff;
}

//	Returns the int of the original's (wp.vec3, int) and the vec3 through p.
B4_GJK_HD int project_origin_plane(Vec3& p, Vec3 v1, Vec3 v2, Vec3 v3)
{
	Vec3 z = zero3();
	Vec3 diff21 = v2 - v1;
	Vec3 diff31 = v3 - v1;
	Vec3 diff32 = v3 - v2;

	//	n = (v1 - v2) x (v3 - v2)
	Vec3 n = cross(diff32, diff21);
	float nv = dot(n, v2);
	float nn = dot(n, n);
	if (nn == 0.f)
	{
		p = z;
		return 1;
	}
	if (nv != 0.f && nn > MINVAL)
	{
		p = (nv / nn) * n;
		return 0;
	}

	//	n = (v2 - v1) x (v3 - v1)
	n = cross(diff21, diff31);
	nv = dot(n, v1);
	nn = dot(n, n);
	if (nn == 0.f)
	{
		p = z;
		return 1;
	}
	if (nv != 0.f && nn > MINVAL)
	{
		p = (nv / nn) * n;
		return 0;
	}

	//	n = (v1 - v3) x (v2 - v3)
	n = cross(diff31, diff32);
	nv = dot(n, v3);
	nn = dot(n, n);
	p = (nv / nn) * n;
	return 0;
}

B4_GJK_HD void S3D(float lmbda[4], Vec3 s1, Vec3 s2, Vec3 s3, Vec3 s4)
{
	//	 [[ s1_x, s2_x, s3_x, s4_x ],
	//	  [ s1_y, s2_y, s3_y, s4_y ],
	//	  [ s1_z, s2_z, s3_z, s4_z ],
	//	  [ 1,    1,    1,    1    ]]
	//	we want to solve M*lambda = P, where P = [p_x, p_y, p_z, 1] with [p_x, p_y, p_z] is the
	//	origin projected onto the simplex

	//	compute cofactors to find det(M)
	float C41 = -det3(s2, s3, s4);
	float C42 = det3(s1, s3, s4);
	float C43 = -det3(s1, s2, s4);
	float C44 = det3(s1, s2, s3);

	//	NOTE: m_det = 6*SignVol(simplex) with C4i corresponding to the volume of the 3-simplex
	//	with vertices {s1, s2, s3, 0} - si
	float m_det = C41 + C42 + C43 + C44;

	int comp1 = same_sign(m_det, C41);
	int comp2 = same_sign(m_det, C42);
	int comp3 = same_sign(m_det, C43);
	int comp4 = same_sign(m_det, C44);

	//	if all signs are the same then the origin is inside the simplex
	if (comp1 && comp2 && comp3 && comp4)
	{
		lmbda[0] = C41 / m_det;
		lmbda[1] = C42 / m_det;
		lmbda[2] = C43 / m_det;
		lmbda[3] = C44 / m_det;
		return;
	}

	//	find the smallest distance, and use the corresponding barycentric coordinates
	lmbda[0] = lmbda[1] = lmbda[2] = lmbda[3] = 0.f;
	float dmin = FLOAT_MAX;

	if (!comp1)
	{
		float sublmbda[3];
		S2D(sublmbda, s2, s3, s4);
		Vec3 x = sublmbda[0] * s2 + sublmbda[1] * s3 + sublmbda[2] * s4;
		float d = dot(x, x);
		lmbda[0] = 0.f;
		lmbda[1] = sublmbda[0];
		lmbda[2] = sublmbda[1];
		lmbda[3] = sublmbda[2];
		dmin = d;
	}

	if (!comp2)
	{
		float sublmbda[3];
		S2D(sublmbda, s1, s3, s4);
		Vec3 x = sublmbda[0] * s1 + sublmbda[1] * s3 + sublmbda[2] * s4;
		float d = dot(x, x);
		if (d < dmin)
		{
			lmbda[0] = sublmbda[0];
			lmbda[1] = 0.f;
			lmbda[2] = sublmbda[1];
			lmbda[3] = sublmbda[2];
			dmin = d;
		}
	}

	if (!comp3)
	{
		float sublmbda[3];
		S2D(sublmbda, s1, s2, s4);
		Vec3 x = sublmbda[0] * s1 + sublmbda[1] * s2 + sublmbda[2] * s4;
		float d = dot(x, x);
		if (d < dmin)
		{
			lmbda[0] = sublmbda[0];
			lmbda[1] = sublmbda[1];
			lmbda[2] = 0.f;
			lmbda[3] = sublmbda[2];
			dmin = d;
		}
	}

	if (!comp4)
	{
		float sublmbda[3];
		S2D(sublmbda, s1, s2, s3);
		Vec3 x = sublmbda[0] * s1 + sublmbda[1] * s2 + sublmbda[2] * s3;
		float d = dot(x, x);
		if (d < dmin)
		{
			lmbda[0] = sublmbda[0];
			lmbda[1] = sublmbda[1];
			lmbda[2] = sublmbda[2];
			lmbda[3] = 0.f;
		}
	}
}

B4_GJK_HD void S2D(float lmbda[3], Vec3 s1, Vec3 s2, Vec3 s3)
{
	//	project origin onto affine hull of the simplex
	Vec3 p_o;
	int ret = project_origin_plane(p_o, s1, s2, s3);
	if (ret)
	{
		float v[2];
		S1D(v, s1, s2);
		lmbda[0] = v[0];
		lmbda[1] = v[1];
		lmbda[2] = 0.f;
		return;
	}

	//	Below are the minors M_i4 of the matrix M given by
	//	[[ s1_x, s2_x, s3_x, s4_x ],
	//	 [ s1_y, s2_y, s3_y, s4_y ],
	//	 [ s1_z, s2_z, s3_z, s4_z ],
	//	 [ 1,    1,    1,    1    ]]
	float M_14 = s2.y * s3.z - s2.z * s3.y - s1.y * s3.z + s1.z * s3.y + s1.y * s2.z - s1.z * s2.y;
	float M_24 = s2.x * s3.z - s2.z * s3.x - s1.x * s3.z + s1.z * s3.x + s1.x * s2.z - s1.z * s2.x;
	float M_34 = s2.x * s3.y - s2.y * s3.x - s1.x * s3.y + s1.y * s3.x + s1.x * s2.y - s1.y * s2.x;

	//	exclude the axis with the largest projection of the simplex using the computed minors
	float M_max = 0.f;
	float s1_2D[2] = {0.f, 0.f};
	float s2_2D[2] = {0.f, 0.f};
	float s3_2D[2] = {0.f, 0.f};
	float p_o_2D[2] = {0.f, 0.f};

	float mu1 = fabsf(M_14);
	float mu2 = fabsf(M_24);
	float mu3 = fabsf(M_34);

	if (mu1 >= mu2 && mu1 >= mu3)
	{
		M_max = M_14;
		s1_2D[0] = s1.y;
		s1_2D[1] = s1.z;

		s2_2D[0] = s2.y;
		s2_2D[1] = s2.z;

		s3_2D[0] = s3.y;
		s3_2D[1] = s3.z;

		p_o_2D[0] = p_o.y;
		p_o_2D[1] = p_o.z;
	}
	else if (mu2 >= mu3)
	{
		M_max = M_24;
		s1_2D[0] = s1.x;
		s1_2D[1] = s1.z;

		s2_2D[0] = s2.x;
		s2_2D[1] = s2.z;

		s3_2D[0] = s3.x;
		s3_2D[1] = s3.z;

		p_o_2D[0] = p_o.x;
		p_o_2D[1] = p_o.z;
	}
	else
	{
		M_max = M_34;
		s1_2D[0] = s1.x;
		s1_2D[1] = s1.y;

		s2_2D[0] = s2.x;
		s2_2D[1] = s2.y;

		s3_2D[0] = s3.x;
		s3_2D[1] = s3.y;

		p_o_2D[0] = p_o.x;
		p_o_2D[1] = p_o.y;
	}

	//	compute the cofactors C3i of the following matrix:
	//	[[ s1_2D[0] - p_o_2D[0], s2_2D[0] - p_o_2D[0], s3_2D[0] - p_o_2D[0] ],
	//	 [ s1_2D[1] - p_o_2D[1], s2_2D[1] - p_o_2D[1], s3_2D[1] - p_o_2D[1] ],
	//	 [ 1,                    1,                    1                    ]]

	//	C31 corresponds to the signed area of 2-simplex: (p_o_2D, s2_2D, s3_2D)
	float C31 = p_o_2D[0] * s2_2D[1] + p_o_2D[1] * s3_2D[0] + s2_2D[0] * s3_2D[1] - p_o_2D[0] * s3_2D[1] -
				p_o_2D[1] * s2_2D[0] - s3_2D[0] * s2_2D[1];

	//	C32 corresponds to the signed area of 2-simplex: (_po_2D, s1_2D, s3_2D)
	float C32 = p_o_2D[0] * s3_2D[1] + p_o_2D[1] * s1_2D[0] + s3_2D[0] * s1_2D[1] - p_o_2D[0] * s1_2D[1] -
				p_o_2D[1] * s3_2D[0] - s1_2D[0] * s3_2D[1];

	//	C33 corresponds to the signed area of 2-simplex: (p_o_2D, s1_2D, s2_2D)
	float C33 = p_o_2D[0] * s1_2D[1] + p_o_2D[1] * s2_2D[0] + s1_2D[0] * s2_2D[1] - p_o_2D[0] * s2_2D[1] -
				p_o_2D[1] * s1_2D[0] - s2_2D[0] * s1_2D[1];

	int comp1 = same_sign(M_max, C31);
	int comp2 = same_sign(M_max, C32);
	int comp3 = same_sign(M_max, C33);

	//	all the same sign, p_o is inside the 2-simplex
	if (comp1 && comp2 && comp3)
	{
		lmbda[0] = C31 / M_max;
		lmbda[1] = C32 / M_max;
		lmbda[2] = C33 / M_max;
		return;
	}

	//	find the smallest distance, and use the corresponding barycentric coordinates
	float dmin = FLOAT_MAX;
	lmbda[0] = lmbda[1] = lmbda[2] = 0.f;

	if (!comp1)
	{
		float sublmbda[2];
		S1D(sublmbda, s2, s3);
		Vec3 x = sublmbda[0] * s2 + sublmbda[1] * s3;
		float d = dot(x, x);
		lmbda[0] = 0.f;
		lmbda[1] = sublmbda[0];
		lmbda[2] = sublmbda[1];
		dmin = d;
	}

	if (!comp2)
	{
		float sublmbda[2];
		S1D(sublmbda, s1, s3);
		Vec3 x = sublmbda[0] * s1 + sublmbda[1] * s3;
		float d = dot(x, x);
		if (d < dmin)
		{
			lmbda[0] = sublmbda[0];
			lmbda[1] = 0.f;
			lmbda[2] = sublmbda[1];
			dmin = d;
		}
	}

	if (!comp3)
	{
		float sublmbda[2];
		S1D(sublmbda, s1, s2);
		Vec3 x = sublmbda[0] * s1 + sublmbda[1] * s2;
		float d = dot(x, x);
		if (d < dmin)
		{
			lmbda[0] = sublmbda[0];
			lmbda[1] = sublmbda[1];
			lmbda[2] = 0.f;
		}
	}
}

B4_GJK_HD void S1D(float lmbda[2], Vec3 s1, Vec3 s2)
{
	//	find projection of origin onto the 1-simplex:
	Vec3 p_o = project_origin_line(s1, s2);

	//	find the axis with the largest projection "shadow" of the simplex
	float mu_max = s1.x - s2.x;
	int index = 0;

	float mu = s1.y - s2.y;
	if (fabsf(mu) >= fabsf(mu_max))
	{
		mu_max = mu;
		index = 1;
	}

	mu = s1.z - s2.z;
	if (fabsf(mu) >= fabsf(mu_max))
	{
		mu_max = mu;
		index = 2;
	}

	float C1 = component(p_o, index) - component(s2, index);
	float C2 = component(s1, index) - component(p_o, index);

	//	inside the simplex
	if (same_sign(mu_max, C1) && same_sign(mu_max, C2))
	{
		lmbda[0] = C1 / mu_max;
		lmbda[1] = C2 / mu_max;
		return;
	}
	lmbda[0] = 0.f;
	lmbda[1] = 1.f;
}

B4_GJK_HD void gjk_support(SupportPoint& sp1, SupportPoint& sp2, const Geom& geom1, const Geom& geom2, Vec3 x_k,
							float x_norm, const Vec3 simplex[4], int n, bool is_discrete)
{
	Vec3 dir_neg = x_k / x_norm;

	//	tuning for discrete geoms when direction is noisy
	if (is_discrete && x_norm < 1e-4f)
	{
		if (n == 2)
		{
			Vec3 edge = simplex[1] - simplex[0];
			float edge_norm2 = dot(edge, edge);
			if (edge_norm2 > MINVAL2)
			{
				float proj = dot(dir_neg, edge) / edge_norm2;
				dir_neg = dir_neg - proj * edge;
				float dir_norm = length(dir_neg);
				if (dir_norm > MINVAL)
					dir_neg = dir_neg / dir_norm;
			}
		}
		else if (n == 3)
		{
			Vec3 e1 = simplex[1] - simplex[0];
			Vec3 e2 = simplex[2] - simplex[0];
			Vec3 normal = cross(e1, e2);
			float normal_norm = length(normal);
			if (normal_norm > MINVAL)
				dir_neg = sign(dot(dir_neg, normal)) * normal / normal_norm;
		}
	}

	sp1 = support(geom1, -dir_neg);
	sp2 = support(geom2, dir_neg);
}

//	Find distance within a tolerance between two geoms.
B4_GJK_HD GJKResult gjk(float tolerance, int gjk_iterations, Geom geom1, Geom geom2, Vec3 x1_0, Vec3 x2_0,
						 float cutoff, bool is_discrete)
{
	Vec3 simplex[4] = {zero3(), zero3(), zero3(), zero3()};
	Vec3 simplex1[4] = {zero3(), zero3(), zero3(), zero3()};
	Vec3 simplex2[4] = {zero3(), zero3(), zero3(), zero3()};
	int n = 0;
	float lmbda[4] = {1.f, 0.f, 0.f, 0.f};	//	barycentric coordinates
	int iterations = 0;

	//	for discrete geoms GJK is guaranteed to converge in a finite number of iterations
	//	so we can ignore tolerance
	//	TODO(kbayes): look into relative tolerances based off of xnorm
	float epsilon = is_discrete ? 0.f : 0.5f * tolerance * tolerance;
	float min_norm = is_discrete ? MINVAL : tolerance;

	//	set initial guess
	Vec3 x_k = x1_0 - x2_0;
	float xnorm = sqrtf(dot(x_k, x_k));
	float xnorm_prev = 0.f;

	int k = 0;
#if defined(__CUDACC__)
#pragma unroll 1
#endif
	for (; k < gjk_iterations; k++)
	{
		if (xnorm < min_norm || fabsf(xnorm_prev - xnorm) < MINVAL)
			break;

		//	compute the support point with direction tuning
		SupportPoint sp1, sp2;
		gjk_support(sp1, sp2, geom1, geom2, x_k, xnorm, simplex, n, is_discrete);
		iterations++;
		simplex1[n] = sp1.point;
		geom1.index = sp1.cached_index;

		simplex2[n] = sp2.point;
		geom2.index = sp2.cached_index;

		//	compute the kth support point
		simplex[n] = simplex1[n] - simplex2[n];

		//	stopping criteria using the Frank-Wolfe duality gap given by
		//	 |f(x_k) - f(x_min)|^2 <= < grad f(x_k), (x_k - simplex[n]) >
		if (dot(x_k, x_k - simplex[n]) < epsilon)
			break;

		//	the lower bound on distance between the two geoms is (lower / x_norm)
		//	if lower > 0, then the geoms are separated
		float lower = dot(x_k, simplex[n]);
		if (cutoff == 0.f)
		{
			if (lower > 0.f)
			{
				GJKResult result = {};
				result.separated = true;
				result.dim = 0;
				result.dist = FLOAT_MAX;
				result.iterations = iterations;
				return result;
			}
		}
		else if (cutoff < FLOAT_MAX)
		{
			if (lower > 0.f && lower >= cutoff * xnorm)
			{
				GJKResult result = {};
				result.separated = true;
				result.dim = 0;
				result.dist = FLOAT_MAX;
				result.iterations = iterations;
				return result;
			}
		}

		//	run the distance subalgorithm to compute the barycentric coordinates
		//	of the closest point to the origin in the simplex
		subdistance(lmbda, n + 1, simplex);

		//	remove vertices from the simplex no longer needed
		n = 0;
		for (int i = 0; i < 4; i++)
		{
			if (lmbda[i] == 0.f)
				continue;

			simplex[n] = simplex[i];
			simplex1[n] = simplex1[i];
			simplex2[n] = simplex2[i];
			lmbda[n] = lmbda[i];
			n += 1;
		}

		//	SHOULD NOT OCCUR
		if (n < 1)
			break;

		//	get the next iteration of x_k
		x_k = linear_combine(n, lmbda, simplex);
		xnorm_prev = xnorm;
		xnorm = sqrtf(dot(x_k, x_k));

		//	we have a tetrahedron containing the origin so return early
		if (n == 4)
			break;
	}

	GJKResult result = {};
	result.separated = false;
	result.iterations = iterations;
	//	(out of iterations: the loop never broke, and its first test would not have stopped a next pass either)
	result.exhausted = k == gjk_iterations && !(xnorm < min_norm || fabsf(xnorm_prev - xnorm) < MINVAL);

	//	compute the approximate witness points
	//	if n is zero, then there was an immediate return meaning the initial points
	//	are the witness points
	result.x1 = n == 0 ? x1_0 : linear_combine(n, lmbda, simplex1);
	result.x2 = n == 0 ? x2_0 : linear_combine(n, lmbda, simplex2);

	if (xnorm > 0.f)
	{
		Vec3 dir = x_k / xnorm;
		SupportPoint sp1 = support(geom1, -dir);
		SupportPoint sp2 = support(geom2, dir);
		result.separated = dot(x_k, sp1.point - sp2.point) > 0.f;
	}

	//	if 3-simplex and not separated, then the origin is contained in the simplex
	result.dist = n == 4 && !result.separated ? 0.f : xnorm;

	result.dim = n;
	return result;
}

/*
The distance between two convex hulls as MuJoCo Warp computes it for two mesh geoms (collision_convex.py
ccd_kernel_builder.eval_ccd_write_contact -> collision_gjk.py gjk_phase -> gjk):
	-	the geoms in the world frame: geom_xpos and geom_xmat = math.quat_to_mat(quaternion) (smooth.py
		_geom_local_to_global), here the Convex's position and orientation;
	-	the origin moved to geom1's position ("for translation invariance with numerical precision"): geom1.pos = 0,
		geom2.pos -= origin, and the witness points moved back (eval_ccd_write_contact adds origin to the contact);
	-	x1_0 and x2_0 the geoms' centers (see below; eval_ccd_write_contact passes geom1.pos and geom2.pos);
	-	tolerance opt.ccd_tolerance and gjk_iterations opt.ccd_iterations, MuJoCo's defaults 1e-6 and 35 (unused for
		discrete geoms: epsilon is 0 and min_norm MINVAL);
	-	is_discrete = _discrete_geoms(MESH, MESH) and both margins 0 (gjk_phase): true;
	-	cutoff FLOAT_MAX: gjk returns early for a separated pair only when cutoff == 0 or cutoff < FLOAT_MAX (the
		contact gap); at FLOAT_MAX it runs to the distance, as MuJoCo Warp's own gjk tests call it
		(collision_gjk_test.py, 1.0e30) and as its collision sensors do (1.0e32, also not below FLOAT_MAX).
The result: the witness points x1 and x2, the normal (x2 - x1) / |x2 - x1|; OVERLAP (distance 0, normal zero) when gjk
finds the hulls not separated (its dist is then 0 for a tetrahedron holding the origin, else |x_k| of a pair within
float noise of touching, up to some 1e-5 m apart, which gjk_phase hands to EPA only when dist <= ccd_tolerance),
MAX_ITERATIONS when the loop ran out of gjk_iterations short of convergence (its stopping test would not have stopped
it either), else SEPARATED with distance dist.

x1_0 - x2_0 is the first search direction, and gjk takes |x1_0 - x2_0| < MINVAL as overlap without a single
iteration: right for MuJoCo, whose mesh frames sit at the mesh's center of mass, inside the hull, but not for MMP's
Convex, whose frame may lie anywhere (world-space meshes at the identity, all sharing one origin, would all overlap
each other). So x1_0 and x2_0 are the means of the geoms' points, which are inside them (MMP's deviation).
*/

//	The mean of a geom's points, placed as the geom: a point inside its hull.
B4_GJK_HD Vec3 center(const Geom& geom)
{
	Vec3 c = zero3();
	for (int i = 0; i < geom.vertnum; i++)
		c = c + vertex(geom, i);
	float n = (float)geom.vertnum;
	return mul(geom.rot, makeVec3(c.x / n, c.y / n, c.z / n)) + geom.pos;
}

B4_GJK_HD Result distance(const Convex& a, const Convex& b)
{
	Geom geom1, geom2;
	geom1.pos = a.position;
	geom1.rot = quat_to_mat(a.orientation);
	geom1.vert = a.points;
	geom1.vertnum = a.count;
	geom1.index = -1;

	geom2.pos = b.position;
	geom2.rot = quat_to_mat(b.orientation);
	geom2.vert = b.points;
	geom2.vertnum = b.count;
	geom2.index = -1;

	//	Shift origin to geom1 position for translation invariance with numerical precision.
	Vec3 origin = geom1.pos;
	geom1.pos = zero3();
	geom2.pos = geom2.pos - origin;

	const bool is_discrete = true;
	GJKResult r = gjk(CCD_TOLERANCE, CCD_ITERATIONS, geom1, geom2, center(geom1), center(geom2), FLOAT_MAX, is_discrete);

	Result out = emptyResult(SEPARATED);
	out.pointA = r.x1 + origin;
	out.pointB = r.x2 + origin;
	out.iterations = r.iterations;
	if (!r.separated)
	{
		out.status = OVERLAP;
		return out;
	}
	out.distance = r.dist;
	Vec3 d = r.x2 - r.x1;
	float len = length(d);
	if (len > 0.f)
		out.normal = d / len;
	if (r.exhausted)
		out.status = MAX_ITERATIONS;
	return out;
}
}  // namespace mujoco
}  // namespace b4_gjk

#endif  //B4_GJK_MUJOCO_H
