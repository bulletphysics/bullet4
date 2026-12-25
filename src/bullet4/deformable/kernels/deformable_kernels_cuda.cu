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
// Altered port of btDeformableNeoHookeanForce and btDeformableCorotatedForce.
// The two stresses follow Bullet and the polar iteration in the MMP sponge
// example. The colored matrix-free implicit solve works on MMP body storage.
#include "deformable_kernels_cuda.h"
#include "bullet4/shared/launch.h"
#include "deformable_material.h"

namespace b4_cuda::deformable
{
namespace
{
using V = b4_cuFloat4;
using Body = b4_cuRigidBodyData;

// Each mesh is a separate Krylov system, including its stopping condition.
// Threads stride over each color and the node rows. No mesh-size limit from
// shared memory. The CPU backend parallelizes across independent meshes.
#ifdef B4_CPU
constexpr int kBlock = 1;
#else
constexpr int kBlock = 128;
#endif

__device__ V xyz(V v) { v.w = 0.f; return v; }
__device__ V mul(Matrix m, V p) { return p.x*m.x + p.y*m.y + p.z*m.z; }
using material::cofactor;
using material::inner;
using material::combine;

__device__ Matrix gradient(const Tet& t, V p0, V p1, V p2, V p3)
{
	V u = xyz(p1-p0), v = xyz(p2-p0), w = xyz(p3-p0);
	V a = t.gradient[0], b = t.gradient[1], c = t.gradient[2];
	return {a.x*u + b.x*v + c.x*w, a.y*u + b.y*v + c.y*w, a.z*u + b.z*v + c.z*w};
}

// A positive semidefinite approximation of the tangent. Rigid translations
// and infinitesimal rotations have zero strain rate even for a deformed mesh.
// K acts on the search direction without assembling any global matrix.
__device__ Matrix tangent(Matrix f, Matrix c, Matrix df, const Instance& m)
{
	const float shear = m.corotated ? m.mu : .75f*m.mu;
	const float bulk = m.corotated ? m.lambda : fmaxf(0.f, m.lambda - .625f*m.mu);
	const float det = material::dot3(f.x, c.x);
	const float ff = inner(f, f);
	if (det > 0.25f && ff >= 1.5f && ff <= 12.f)
	{
		float xy = dot(f.x,df.y) + dot(f.y,df.x);
		float yz = dot(f.y,df.z) + dot(f.z,df.y);
		float xz = dot(f.x,df.z) + dot(f.z,df.x);
		Matrix strain = {
			2.f*dot(f.x,df.x)*f.x + xy*f.y + xz*f.z,
			xy*f.x + 2.f*dot(f.y,df.y)*f.y + yz*f.z,
			xz*f.x + yz*f.y + 2.f*dot(f.z,df.z)*f.z
		};
		return combine(shear, strain, bulk*inner(c,df), c);
	}
	// Severely compressed, inverted, or heavily stretched elements:
	// compute the exact rotation-invariant, scale-bounded PSD tangent in the
	// signed SVD frame F = U diag(s0, s1, s2) V^T so stiffness never vanishes
	// at F -> 0 or explodes under extreme stretch while remaining strictly zero
	// on every rigid translation and infinitesimal rotation dF = Omega * F.
	Matrix u, v;
	float s[3];
	material::signedSvd(f, u, s, v);
	V dfv[3] = {mul(df, v.x), mul(df, v.y), mul(df, v.z)};
	V uc[3] = {u.x, u.y, u.z};
	float g[3][3];
	for (int i = 0; i < 3; ++i)
		for (int j = 0; j < 3; ++j)
			g[i][j] = material::dot3(uc[i], dfv[j]);

	float h[3][3] = {};
	for (int i = 0; i < 3; ++i)
		h[i][i] = 2.f * shear * g[i][i];

	const int pairs[3][2] = {{0, 1}, {0, 2}, {1, 2}};
	for (int k = 0; k < 3; ++k)
	{
		const int i = pairs[k][0], j = pairs[k][1];
		const float n2 = 0.5f * (s[i] * s[i] + s[j] * s[j]);
		if (n2 > 1.e-8f)
		{
			const float invN = 1.f / sqrtf(n2);
			const float a = s[i] * invN;
			const float b = s[j] * invN;
			const float t = shear * (a * g[i][j] + b * g[j][i]);
			h[i][j] = a * t;
			h[j][i] = b * t;
		}
		else
		{
			const float t = shear * (g[i][j] + g[j][i]);
			h[i][j] = t;
			h[j][i] = t;
		}
	}

	const float s2Pos = fmaxf(0.f, s[2]);
	const float cf[3] = {s[1] * s2Pos, s[0] * s2Pos, fmaxf(s[0] * s[1], 0.25f)};
	const float bulkLarge = m.corotated ? m.lambda : fmaxf(bulk, m.lambda);
	const float tr = bulkLarge * (cf[0] * g[0][0] + cf[1] * g[1][1] + cf[2] * g[2][2]);
	// Add PSD geometric bulk stiffness when heavily expanded (J > 1) so implicit step never overshoots.
	const float geomBulk = bulkLarge * fmaxf(0.f, det - 1.f);
	h[0][0] += tr * cf[0] + geomBulk * (s[1] + s2Pos) * g[0][0];
	h[1][1] += tr * cf[1] + geomBulk * (s[0] + s2Pos) * g[1][1];
	h[2][2] += tr * cf[2] + geomBulk * (s[0] + s[1]) * g[2][2];

	// Return U * H * V^T
	Matrix uh = {
		h[0][0]*u.x + h[1][0]*u.y + h[2][0]*u.z,
		h[0][1]*u.x + h[1][1]*u.y + h[2][1]*u.z,
		h[0][2]*u.x + h[1][2]*u.y + h[2][2]*u.z
	};
	return material::mulT(uh, v);
}

enum Stage { Forces, Residual, Action };

// In a color every vertex has at most one writer. Its four contributions
// sum to zero by construction. Barriers order colors deterministically.
template<Stage stage>
__device__ void accumulate(Batch batch, const Instance& m, const Body* bodies, Scratch* x, float dt)
{
	const int* offsets = batch.offsets + m.colorOffset;
	const float scale = dt * (dt + m.damping);
	__syncthreads();
	for (int k = 0; k < m.numColors; ++k)
	{
		for (int e = offsets[k] + threadIdx.x; e < offsets[k+1]; e += blockDim.x)
		{
			const Tet& t = batch.tets[e];
			const int i = t.nodes[0], j = t.nodes[1], l = t.nodes[2], r = t.nodes[3];
			Matrix p;
			if constexpr (stage == Action)
			{
				Matrix f = batch.deformation[e];
				Matrix df = gradient(t, x[i].direction, x[j].direction, x[l].direction, x[r].direction);
				p = tangent(f, cofactor(f), df, m);
			}
			else
			{
				Matrix f = gradient(t, bodies[i].m_pos, bodies[j].m_pos, bodies[l].m_pos, bodies[r].m_pos);
				Matrix c = cofactor(f);
				p = material::firstPiola(f, c, m.mu, m.lambda, m.corotated);
				if constexpr (stage == Residual)
				{
					batch.deformation[e] = f;
					Matrix dv = gradient(t, bodies[i].m_linVel, bodies[j].m_linVel,
											 bodies[l].m_linVel, bodies[r].m_linVel);
					p = combine(-dt, p, -scale, tangent(f, c, dv, m));
				}
			}
			float s = t.gradient[0].w * (stage == Forces ? -1.f : stage == Action ? scale : 1.f);
			V a = s * mul(p, t.gradient[0]);
			V b = s * mul(p, t.gradient[1]);
			V c = s * mul(p, t.gradient[2]);
			x[i].action -= a + b + c;
			x[j].action += a;
			x[l].action += b;
			x[r].action += c;
		}
		__syncthreads();
	}
}

__device__ float blockSum(float value, float* partial)
{
	const int i = threadIdx.x;
	partial[i] = value;
	__syncthreads();
	for (int stride = blockDim.x/2; stride; stride >>= 1)
	{
		if (i < stride) partial[i] += partial[i+stride];
		__syncthreads();
	}
	const float result = partial[0];
	__syncthreads();
	return result;
}

__global__ void solveKernel(Batch batch, Body* all, float dt, int iterations)
{
	__shared__ float partial[128];
	const Instance m = batch.instances[blockIdx.x];
	Body* bodies = all + m.firstBody;
	Scratch* x = batch.nodes + m.firstNode;
	for (int i = threadIdx.x; i < m.numNodes; i += blockDim.x)
		x[i].action = b4_cuMakeFloat4(0,0,0,0);
	accumulate<Residual>(batch, m, bodies, x, dt);

	// (M + dt*(dt+damping)*K) delta_v = dt*f - dt*(dt+damping)*K*v.
	// Use inverse nodal mass as preconditioner. Zero inverse mass pins a row.
	float sum = 0.f;
	for (int i = threadIdx.x; i < m.numNodes; i += blockDim.x)
	{
		Scratch& row = x[i];
		row.residual = row.action;
		row.direction = bodies[i].m_invMass * row.residual;
		sum += dot(row.residual, row.direction);
	}
	float product = blockSum(sum, partial);
	const float tolerance = fmaxf(1.e-30f, product * 1.e-10f);
	for (int k = 0; k < iterations && product > tolerance; ++k)
	{
		for (int i = threadIdx.x; i < m.numNodes; i += blockDim.x)
		{
			float inv = bodies[i].m_invMass;
			x[i].action = (inv > 0.f ? 1.f/inv : 0.f) * x[i].direction;
		}
		accumulate<Action>(batch, m, bodies, x, dt);
		sum = 0.f;
		for (int i = threadIdx.x; i < m.numNodes; i += blockDim.x)
			sum += dot(x[i].direction, x[i].action);
		float denom = blockSum(sum, partial);
		if (!(denom > 0.f)) break;
		float alpha = product / denom;
		sum = 0.f;
		for (int i = threadIdx.x; i < m.numNodes; i += blockDim.x)
		{
			Scratch& row = x[i];
			bodies[i].m_linVel += alpha * row.direction;
			row.residual -= alpha * row.action;
			sum += bodies[i].m_invMass * dot(row.residual, row.residual);
		}
		float next = blockSum(sum, partial);
		if (!(next > tolerance)) break;
		float beta = next / product;
		for (int i = threadIdx.x; i < m.numNodes; i += blockDim.x)
			x[i].direction = bodies[i].m_invMass * x[i].residual + beta * x[i].direction;
		product = next;
	}
}

__global__ void forceKernel(Batch batch, const Body* all, float* output)
{
	const Instance m = batch.instances[blockIdx.x];
	Scratch* x = batch.nodes + m.firstNode;
	for (int i = threadIdx.x; i < m.numNodes; i += blockDim.x)
		x[i].action = b4_cuMakeFloat4(0,0,0,0);
	accumulate<Forces>(batch, m, all + m.firstBody, x, 0.f);
	for (int i = threadIdx.x; i < m.numNodes; i += blockDim.x)
	{
		float* dst = output + 3 * size_t(m.firstNode + i);
		dst[0] = x[i].action.x;
		dst[1] = x[i].action.y;
		dst[2] = x[i].action.z;
	}
}
}

void solve(int count, Batch batch, b4_cuRigidBodyData* bodies, float dt, int iterations, cudaStream_t stream)
{
#ifdef __EMSCRIPTEN__
	B4_LAUNCH_COOP(solveKernel, count, 1, 0, stream)(batch, bodies, dt, iterations);
#else
	B4_LAUNCH_COOP(solveKernel, count, kBlock, 0, stream)(batch, bodies, dt, iterations);
#endif
}

void forces(int count, Batch batch, const b4_cuRigidBodyData* bodies, float* output, cudaStream_t stream)
{
#ifdef __EMSCRIPTEN__
	B4_LAUNCH_COOP(forceKernel, count, 1, 0, stream)(batch, bodies, output);
#else
	B4_LAUNCH_COOP(forceKernel, count, kBlock, 0, stream)(batch, bodies, output);
#endif
}
}
