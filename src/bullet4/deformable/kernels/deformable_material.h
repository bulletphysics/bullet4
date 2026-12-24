/*
Written by Xuchen Han <xuchenhan2015@u.northwestern.edu>

Bullet Continuous Collision Detection and Physics Library
Copyright (c) 2019 Google Inc. http://bulletphysics.org
This software is provided 'as-is', without any express or implied warranty.
In no event will the authors be held liable for any damages arising from the use of this software.
Permission is granted to anyone to use this software for any purpose,
including commercial applications, and to alter it and redistribute it freely,
subject to the following restrictions:
1. The origin of this software must not be misrepresented; you must not claim that you wrote the original
software. If you use this software in a product, an acknowledgment in the product documentation would be
appreciated but is not required.
2. Altered source versions must be plainly marked as such, and must not be misrepresented as being the
original software.
3. This notice may not be removed or altered from any source distribution.
*/
// Altered CUDA port of Bullet's btDeformableNeoHookeanForce and btDeformableCorotatedForce.
// Column matrices may use MMP's padded body vectors or the sponge example's packed float3.
#ifndef B4_DEFORMABLE_MATERIAL_H
#define B4_DEFORMABLE_MATERIAL_H

#include <cuda_runtime.h>
#include <cfloat>

namespace b4_cuda::deformable::material
{
template<class V>
__device__ inline float dot3(V a, V b)
{
	return a.x*b.x + a.y*b.y + a.z*b.z;
}

template<class V>
__device__ inline V cross3(V a, V b)
{
	V c{};
	c.x = a.y*b.z - a.z*b.y;
	c.y = a.z*b.x - a.x*b.z;
	c.z = a.x*b.y - a.y*b.x;
	return c;
}

template<class M>
__device__ inline M cofactor(M f)
{
	return {cross3(f.y, f.z), cross3(f.z, f.x), cross3(f.x, f.y)};
}

template<class M>
__device__ inline float inner(M a, M b)
{
	return dot3(a.x,b.x) + dot3(a.y,b.y) + dot3(a.z,b.z);
}

template<class V>
__device__ inline V mix(float a, V u, float b, V v)
{
	V w{};
	w.x = a*u.x + b*v.x;
	w.y = a*u.y + b*v.y;
	w.z = a*u.z + b*v.z;
	return w;
}

template<class M>
__device__ inline M combine(float a, M f, float b, M g)
{
	return {mix(a,f.x,b,g.x), mix(a,f.y,b,g.y), mix(a,f.z,b,g.z)};
}

template<class V>
__device__ inline V scale3(float s, V a)
{
	V w{};
	w.x = s * a.x;
	w.y = s * a.y;
	w.z = s * a.z;
	return w;
}

template<class M>
__device__ inline M outer3(decltype(M::x) u, decltype(M::x) v)
{
	return {scale3(v.x, u), scale3(v.y, u), scale3(v.z, u)};
}

// Exact A * B^T where columns of A are a.x, a.y, a.z and columns of B are b.x, b.y, b.z.
template<class M>
__device__ inline M mulT(M a, M b)
{
	using V = decltype(M::x);
	V c0{}, c1{}, c2{};
	c0.x = a.x.x * b.x.x + a.y.x * b.y.x + a.z.x * b.z.x;
	c0.y = a.x.y * b.x.x + a.y.y * b.y.x + a.z.y * b.z.x;
	c0.z = a.x.z * b.x.x + a.y.z * b.y.x + a.z.z * b.z.x;
	c1.x = a.x.x * b.x.y + a.y.x * b.y.y + a.z.x * b.z.y;
	c1.y = a.x.y * b.x.y + a.y.y * b.y.y + a.z.y * b.z.y;
	c1.z = a.x.z * b.x.y + a.y.z * b.y.y + a.z.z * b.z.y;
	c2.x = a.x.x * b.x.z + a.y.x * b.y.z + a.z.x * b.z.z;
	c2.y = a.x.y * b.x.z + a.y.y * b.y.z + a.z.y * b.z.z;
	c2.z = a.x.z * b.x.z + a.y.z * b.y.z + a.z.z * b.z.z;
	return {c0, c1, c2};
}

// Multiply M * v (column matrix times vector).
template<class M, class V>
__device__ inline V matVec(M m, V v)
{
	V w{};
	w.x = m.x.x * v.x + m.y.x * v.y + m.z.x * v.z;
	w.y = m.x.y * v.x + m.y.y * v.y + m.z.y * v.z;
	w.z = m.x.z * v.x + m.y.z * v.y + m.z.z * v.z;
	return w;
}

// Signed 3x3 SVD: F = U * diag(s[0], s[1], s[2]) * V^T with det(U) = det(V) = +1,
// s[0] >= s[1] >= |s[2]|, and sign(s[2]) == sign(det(F)).
// Uses cyclic Jacobi on symmetric F^T F; branch-safe for zero, rank-deficient, and inverted F.
template<class M>
__device__ inline void signedSvd(M f, M& u, float s[3], M& v)
{
	using V = decltype(M::x);
	// Symmetric G = F^T F
	float g[3][3] = {
		{dot3(f.x, f.x), dot3(f.x, f.y), dot3(f.x, f.z)},
		{0.f,            dot3(f.y, f.y), dot3(f.y, f.z)},
		{0.f,            0.f,            dot3(f.z, f.z)}
	};
	g[1][0] = g[0][1];
	g[2][0] = g[0][2];
	g[2][1] = g[1][2];

	V vc[3] = {{}, {}, {}};
	vc[0].x = 1.f;
	vc[1].y = 1.f;
	vc[2].z = 1.f;

	// 5 cyclic Jacobi sweeps diagonalize any 3x3 symmetric matrix to float precision.
	const int pairs[3][2] = {{0, 1}, {0, 2}, {1, 2}};
	for (int sweep = 0; sweep < 5; ++sweep)
	{
		for (int k = 0; k < 3; ++k)
		{
			const int p = pairs[k][0];
			const int q = pairs[k][1];
			const float gpq = g[p][q];
			if (fabsf(gpq) <= 1.e-12f * sqrtf(fmaxf(0.f, g[p][p] * g[q][q]) + 1.e-30f))
				continue;
			const float tau = (g[q][q] - g[p][p]) / (2.f * gpq);
			const float t = (tau >= 0.f ? 1.f : -1.f) / (fabsf(tau) + sqrtf(1.f + tau * tau));
			const float c = 1.f / sqrtf(1.f + t * t);
			const float sn = t * c;

			const float gpp = g[p][p] - t * gpq;
			const float gqq = g[q][q] + t * gpq;
			g[p][p] = gpp;
			g[q][q] = gqq;
			g[p][q] = g[q][p] = 0.f;
			const int r = 3 - p - q;
			const float grp = c * g[r][p] - sn * g[r][q];
			const float grq = sn * g[r][p] + c * g[r][q];
			g[r][p] = g[p][r] = grp;
			g[r][q] = g[q][r] = grq;

			const V vp = vc[p];
			const V vq = vc[q];
			vc[p] = mix(c, vp, -sn, vq);
			vc[q] = mix(sn, vp, c, vq);
		}
	}

	// Columns of B = F * V are orthogonal with lengths |sigma_i|.
	V b[3] = {matVec(f, vc[0]), matVec(f, vc[1]), matVec(f, vc[2])};
	float n2[3] = {dot3(b[0], b[0]), dot3(b[1], b[1]), dot3(b[2], b[2])};

	// Sort descending by |sigma_i| while preserving det(V) = +1 and B = F * V
	// (each swap flips one column sign on both B and V).
	const int sortPairs[3][2] = {{0, 1}, {0, 2}, {1, 2}};
	for (int k = 0; k < 3; ++k)
	{
		const int i = sortPairs[k][0], j = sortPairs[k][1];
		if (n2[i] < n2[j])
		{
			float tn = n2[i]; n2[i] = n2[j]; n2[j] = tn;
			V tb = b[i]; b[i] = b[j]; b[j] = scale3(-1.f, tb);
			V tv = vc[i]; vc[i] = vc[j]; vc[j] = scale3(-1.f, tv);
		}
	}

	v = {vc[0], vc[1], vc[2]};
	s[0] = sqrtf(fmaxf(0.f, n2[0]));
	s[1] = sqrtf(fmaxf(0.f, n2[1]));

	if (s[0] <= 1.e-10f)
	{
		// Completely collapsed to a point: any proper rotation is valid.
		u = {};
		u.x.x = u.y.y = u.z.z = 1.f;
		v = u;
		s[0] = s[1] = s[2] = 0.f;
		return;
	}

	V u0 = scale3(1.f / s[0], b[0]);
	V u1{};
	if (s[1] > 1.e-10f)
	{
		V orth = mix(1.f, b[1], -dot3(b[1], u0), u0);
		float ol2 = dot3(orth, orth);
		if (ol2 > 1.e-20f)
			u1 = scale3(1.f / sqrtf(ol2), orth);
	}
	if (dot3(u1, u1) < 0.5f)
	{
		// Rank-1 fallback: pick unit axis least aligned with u0.
		V ax{};
		if (fabsf(u0.x) <= fabsf(u0.y) && fabsf(u0.x) <= fabsf(u0.z)) ax.x = 1.f;
		else if (fabsf(u0.y) <= fabsf(u0.z)) ax.y = 1.f;
		else ax.z = 1.f;
		V cr = cross3(u0, ax);
		u1 = scale3(1.f / sqrtf(fmaxf(1.e-30f, dot3(cr, cr))), cr);
	}
	V u2 = cross3(u0, u1);
	u = {u0, u1, u2};
	s[2] = dot3(b[2], u2);
}

template<class M>
__device__ inline M polar(M f)
{
	// Fast scaled Newton polar iteration for well-conditioned positive-volume elements.
	const float det0 = dot3(f.x, cross3(f.y, f.z));
	const float ff0 = inner(f, f);
	if (det0 > 1.e-3f && ff0 > 1.e-6f && ff0 < 1.e4f)
	{
		M r = f;
		bool ok = true;
		for (int i = 0; i < 6; ++i)
		{
			M c = cofactor(r);
			float d = dot3(r.x, c.x);
			float rr = inner(r, r);
			if (!(d > 1.e-10f) || !(rr > 1.e-20f))
			{
				ok = false;
				break;
			}
			float h = sqrtf(sqrtf(inner(c, c) / rr) / d);
			if (!(h > 0.f) || !(h < 1.e10f))
			{
				ok = false;
				break;
			}
			r = combine(.5f * h, r, .5f / (h * d), c);
			if (fabsf(d - 1.f) < 2.e-6f && fabsf(inner(r, r) - 3.f) < 2.e-6f)
				return r;
		}
		if (ok)
		{
			const float dr = dot3(r.x, cross3(r.y, r.z));
			if (fabsf(dr - 1.f) < 1.e-3f && fabsf(inner(r, r) - 3.f) < 1.e-3f)
				return r;
		}
	}
	// Exact closest SO(3) rotation R = U * V^T for severely deformed, collapsed, or inverted elements.
	M u, v;
	float s[3];
	signedSvd(f, u, s, v);
	return mulT(u, v);
}

template<class M>
__device__ inline M firstPiola(M f, M c, float mu, float lambda, bool corotated)
{
	const float J = dot3(f.x, c.x);
	const float b = lambda * (J - 1.f);
	if (J > 0.f)
	{
		if (corotated)
			return combine(2.f * mu, combine(1.f, f, -1.f, polar(f)), b, c);
		// Bullet's stable Neo-Hookean form, expanded to avoid division by lambda or det(F).
		float a = mu * (1.f - 1.f / (1.f + inner(f, f)));
		return combine(a, f, b - .75f * mu, c);
	}
	// Inversion-safe C^0-continuous extension at J <= 0 (Irving-Teran-Fedkiw signed SVD frame):
	// replaces cofactor(F) with C_eff = U diag(0, 0, s0*s1) V^T and uses b_inv = lambda*(s2 - 1)
	// (which equals lambda*(J - 1) = -lambda at s2 = 0, so stress is C^0-continuous at J = 0
	// without pinching non-inverted axes or exploding as O(s^5) on scrambled meshes).
	M u, v;
	float s[3];
	signedSvd(f, u, s, v);
	const float bInv = lambda * (s[2] - 1.f);
	M cEff = outer3<M>(scale3(s[0] * s[1], u.z), v.z);
	if (corotated)
	{
		M r = mulT(u, v);
		return combine(2.f * mu, combine(1.f, f, -1.f, r), bInv, cEff);
	}
	float a = mu * (1.f - 1.f / (1.f + inner(f, f)));
	return combine(a, f, bInv - .75f * mu, cEff);
}
}
#endif
