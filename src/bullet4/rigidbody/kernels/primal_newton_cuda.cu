// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Coupled primal Newton contact solver on Bullet 4's general contact manifolds
// (boxes, spheres, capsules, convex hulls, compounds, SDFs, meshes), coupling
// maximal-coordinate rigid bodies and reduced-coordinate articulated robots.
//
// Minimize 1/2 u' M u + 1/2 sum_i D_i min(0, J_i (u + v* - v0) - h aref_i)^2,
// where u = (u_rigid, u_robots) is the velocity correction to the free
// prediction. Unknowns and CG directions are stored in impulse space (x = M u).
// PCG preconditioned by M^-1 uses each rigid body's inverse inertia and each
// robot's O(n) ABA inverse mass operator (or L^-1 D^-1 L^-T for external
// robots), needing only one M^-1 evaluation per CG iteration.

#include "bullet4/rigidbody/gpu_primal_newton_solver_cuda.h"
#include "bullet4/rigidbody/gpu_articulations_cuda.h"
#include "bullet4/parallel/cuda_graph_region_cuda.h"
#include "bullet4/rigidbody/kernels/spatial_cuda.h"
#include "dvi_solver_cuda.h"
#include "bullet4/common/status.h"
#include "bullet4/shared/quat.h"
#include "bullet4/shared/launch.h"
#include <cmath>
#include <climits>
#include <cstdlib>

namespace b4_cuda { namespace primal {
using namespace b4_cuda;
using namespace b4_cuda::joint;
using V = dvi::Velocity;
using F = b4_cuFloat4;
using Settings = b4_GpuPrimalNewtonSolverCUDA::Settings;
using ArtTables = b4_cuda::articulation::Tables;
using ArtType = b4_cuda::articulation::Type;
using ArtInstance = b4_cuda::articulation::Instance;

struct Point
{
	int a, b;
	int instA, linkA, instB, linkB;
	float mu, weight;
	F ra, rb, n, t, s;
	F worldPoint;
	F bias, gap, slope;
};

struct State
{
	float norm, previous, initial, curvature, threshold;
	float linear, quadratic, deriv, hess, alpha, lo, hi;
	bool done, solved, accepted;
};

struct Work
{
	int nb, np;
	V *x, *velocity, *gradient, *residual, *direction, *product, *step;
	State* state;
	Point* points;
	b4_RigidBodyCL* bodies;
	const BodyInertia* inertia;
	// Coupled reduced-coordinate articulations (nr == 0 when none are present).
	int nr, nd, maxBodies;
	ArtTables art;
	const int* dofOffsets;
	float *rx, *rvel, *rgrad, *rres, *rdir, *rprod, *rstep, *rminvr;
	spatial::Vec* rz;  // nr * maxBodies scratch for O(n) ABA M^-1
};

__device__ __forceinline__ bool isProxy(const Work& w, int body)
{
	return w.nr > 0 && w.art.bodyLinks && body < w.art.numBodies && w.art.bodyLinks[body].x >= 0;
}
__device__ V plus(V a, V b, float t) { return {a.linear + b.linear*t, a.angular + b.angular*t}; }
__device__ float dot(V a, V b) { return b4_cuDot3F4(a.linear,b.linear) + b4_cuDot3F4(a.angular,b.angular); }
__device__ V applyInverse(const Work& w, int i, V v)
{
	if (isProxy(w, i)) return {};
	const auto& m = w.inertia[i].m_invInertiaWorld.m_row;
	return {v.linear*w.bodies[i].m_invMass, b4_cuMakeFloat4(b4_cuDot3F4(m[0],v.angular),
		b4_cuDot3F4(m[1],v.angular), b4_cuDot3F4(m[2],v.angular))};
}
__device__ void add(F& a, F b)
{
	atomicAdd(&a.x,b.x); atomicAdd(&a.y,b.y); atomicAdd(&a.z,b.z);
}
__device__ F relative(const Point& p, V a, V b)
{
	return a.linear - b.linear + b4_cuCross3(a.angular,p.ra) - b4_cuCross3(b.angular,p.rb);
}
__device__ F project(const Point& p, F v)
{
	float n = b4_cuDot3F4(p.n,v);
	float t = p.mu*b4_cuDot3F4(p.t,v), s = p.mu*b4_cuDot3F4(p.s,v);
	return b4_cuMakeFloat4(n+t,n-t,n+s,n-s);
}

// ---------------------------------------------------------------------------
// Articulation Jacobian & O(n) ABA / LDL^T inverse-mass helpers
// ---------------------------------------------------------------------------

__device__ __forceinline__ float3 artAxisAngular(const ArtInstance& r, int dof)
{
	const float* a = r.axis + (6 * dof) * r.stride;
	return make_float3(a[0], a[r.stride], a[2 * r.stride]);
}
__device__ __forceinline__ float3 artAxisLinear(const ArtInstance& r, int dof)
{
	const float* a = r.axis + (6 * dof + 3) * r.stride;
	return make_float3(a[0], a[r.stride], a[2 * r.stride]);
}
__device__ __forceinline__ spatial::Vec artAxisAbout(const ArtInstance& r, int dof, float3 ref)
{
	const float3 w = artAxisAngular(r, dof);
	return spatial::Vec{w, spatial::add(artAxisLinear(r, dof), spatial::cross3(w, ref))};
}
__device__ __forceinline__ const int* artChainOf(const ArtTables& t, const ArtType& type, int link, int& length)
{
	const int* starts = t.pool + type.chainStart;
	const int begin = starts[link];
	length = starts[link + 1] - begin;
	return t.pool + type.chainDofs + begin;
}

// Point velocity of robot link at worldPoint from generalized velocity vector u (stride-1 or strided).
__device__ F linkPointVelocity(const ArtTables& t, int inst, int link, F worldPoint, const float* u, int stride)
{
	const ArtInstance& r = t.instances[inst];
	const ArtType& type = t.types[r.type];
	int len = 0;
	const int* chain = artChainOf(t, type, link, len);
	const float3 pRel = make_float3(worldPoint.x - r.origin.x, worldPoint.y - r.origin.y, worldPoint.z - r.origin.z);
	float3 vel = make_float3(0.f, 0.f, 0.f);
	for (int c = 0; c < len; ++c)
	{
		const int dof = chain[c];
		const float qd = u[dof * stride];
		const float3 w = artAxisAngular(r, dof);
		const float3 v = spatial::add(artAxisLinear(r, dof), spatial::cross3(w, pRel));
		vel = spatial::add(vel, spatial::scale(qd, v));
	}
	return b4_cuMakeFloat4(vel.x, vel.y, vel.z, 0.f);
}

// Scatter 3D impulse `force` applied at worldPoint on robot link into generalized impulse y (J^T force).
__device__ void scatterLinkImpulse(const ArtTables& t, int inst, int link, F worldPoint, F force, float* y)
{
	const ArtInstance& r = t.instances[inst];
	const ArtType& type = t.types[r.type];
	int len = 0;
	const int* chain = artChainOf(t, type, link, len);
	const float3 pRel = make_float3(worldPoint.x - r.origin.x, worldPoint.y - r.origin.y, worldPoint.z - r.origin.z);
	const float3 f3 = make_float3(force.x, force.y, force.z);
	for (int c = 0; c < len; ++c)
	{
		const int dof = chain[c];
		const float3 w = artAxisAngular(r, dof);
		const float3 v = spatial::add(artAxisLinear(r, dof), spatial::cross3(w, pRel));
		atomicAdd(&y[dof], spatial::dot3(v, f3));
	}
}

// Exact normal effective inverse mass n^T J M^-1 J^T n along a single link chain (zero global scratch).
__device__ float robotLinkNormalInvMass(const ArtTables& t, int inst, int link, F worldPoint, F normal)
{
	const ArtInstance& r = t.instances[inst];
	const float3 pRel = make_float3(worldPoint.x - r.origin.x, worldPoint.y - r.origin.y, worldPoint.z - r.origin.z);
	const float3 n3 = make_float3(normal.x, normal.y, normal.z);
	if (r.robot >= 0)
	{
		const robot::Robot rb = t.robot.robots[r.robot];
		const robot::Model m = t.robot.models[rb.model];
		const robot::Body* bodies = t.robot.bodies + m.firstBody;
		const float* response = rb.response;
		const float* base = response + 7 * m.numBodies;
		const float3 ref = make_float3(base[21], base[22], base[23]);
		const int baseDofs = m.floating ? 6 : 0;
		const float3 arm = spatial::sub(pRel, ref);
		spatial::Vec Z = spatial::scale(-1.f, spatial::Vec{spatial::cross3(arm, n3), n3});
		int chainBody[articulation::kMaxChain];
		float chainY[articulation::kMaxChain];
		int len = 0;
		for (int i = t.robot.links[m.firstLink + link].body; i > 0 && len < articulation::kMaxChain; i = bodies[i].parent)
		{
			const int dof = baseDofs + i - 1;
			const float* u = response + 7 * i;
			const float y = -spatial::dot(artAxisAbout(r, dof, ref), Z);
			chainBody[len] = i;
			chainY[len] = y;
			++len;
			Z = spatial::add(Z, spatial::scale(y * u[6], spatial::load(u)));
		}
		spatial::Vec a = m.floating ? spatial::scale(-1.f, spatial::choleskySolve(base, Z)) : spatial::zero();
		for (int c = len - 1; c >= 0; --c)
		{
			const int i = chainBody[c];
			const int dof = baseDofs + i - 1;
			const float* u = response + 7 * i;
			const float qdd = (chainY[c] - spatial::dot(a, spatial::load(u))) * u[6];
			a = spatial::add(a, spatial::scale(qdd, artAxisAbout(r, dof, ref)));
		}
		const float3 dv = spatial::add(a.v, spatial::cross3(a.w, arm));
		return fmaxf(0.f, spatial::dot3(n3, dv));
	}
	if (r.factor)
	{
		// External robot with M = L^T D L: L^-T preserves chain support, so J M^-1 J^T = sum_c z_c^2 / D_c.
		const ArtType& type = t.types[r.type];
		const int* parent = t.pool + type.parent;
		const int* factorIndex = t.pool + type.factorIndex;
		int len = 0;
		const int* chain = artChainOf(t, type, link, len);
		float z[articulation::kMaxChain];
		for (int c = 0; c < len && c < articulation::kMaxChain; ++c)
		{
			const int dof = chain[c];
			const float3 w = artAxisAngular(r, dof);
			const float3 v = spatial::add(artAxisLinear(r, dof), spatial::cross3(w, pRel));
			z[c] = spatial::dot3(v, n3);
		}
		for (int c = (len < articulation::kMaxChain ? len : articulation::kMaxChain) - 1; c >= 0; --c)
		{
			const int i = chain[c];
			const float zi = z[c];
			int o = factorIndex[i] + 1;
			int pIdx = c - 1;
			for (int j = parent[i]; j >= 0; j = parent[j], ++o)
			{
				while (pIdx >= 0 && chain[pIdx] > j) --pIdx;
				if (pIdx >= 0 && chain[pIdx] == j)
					z[pIdx] -= r.factor[o * r.stride] * zi;
			}
		}
		float inv = 0.f;
		for (int c = 0; c < len && c < articulation::kMaxChain; ++c)
		{
			const float d = r.factor[factorIndex[chain[c]] * r.stride];
			if (d > 1.e-15f)
				inv += (z[c] * z[c]) / d;
		}
		return fmaxf(0.f, inv);
	}
	return 0.f;
}

// Exact O(n) generalized inverse mass v = M^-1 z for robot `inst` (safe in-place when out == in).
__device__ void solveRobotInverseMass(const ArtTables& t, int inst, const float* in, float* out,
									  spatial::Vec* Z, int maxBodies)
{
	const ArtInstance& r = t.instances[inst];
	const ArtType& type = t.types[r.type];
	if (r.robot >= 0)
	{
		const robot::Robot rb = t.robot.robots[r.robot];
		const robot::Model m = t.robot.models[rb.model];
		const robot::Body* bodies = t.robot.bodies + m.firstBody;
		const float* response = rb.response;
		const float* base = response + 7 * m.numBodies;
		const float3 ref = make_float3(base[21], base[22], base[23]);
		const int baseDofs = m.floating ? 6 : 0;
		const int nb = m.numBodies;
		for (int i = 0; i < nb; ++i)
			Z[i] = spatial::zero();
		// Inward pass: leaves to root (bodies are depth-first, parent[i] < i).
		for (int i = nb - 1; i >= 1; --i)
		{
			const int dof = baseDofs + i - 1;
			const float* u = response + 7 * i;
			const float y = in[dof] - spatial::dot(artAxisAbout(r, dof, ref), Z[i]);
			out[dof] = y;
			const int p = bodies[i].parent;
			Z[p] = spatial::add(Z[p], spatial::add(Z[i], spatial::scale(y * u[6], spatial::load(u))));
		}
		// Base solve: Z[0] holds articulated bias from children; subtract base generalized impulse in[0..5].
		if (m.floating)
		{
			const spatial::Vec f0{make_float3(in[0], in[1], in[2]), make_float3(in[3], in[4], in[5])};
			const spatial::Vec Z0 = spatial::sub(Z[0], f0);
			const spatial::Vec a0 = spatial::scale(-1.f, spatial::choleskySolve(base, Z0));
			spatial::store(out, a0);
			Z[0] = a0;
		}
		else
		{
			Z[0] = spatial::zero();
		}
		// Outward pass: root to leaves; reuse Z[i] to hold body i's spatial acceleration a[i].
		for (int i = 1; i < nb; ++i)
		{
			const int dof = baseDofs + i - 1;
			const float* u = response + 7 * i;
			const spatial::Vec aParent = Z[bodies[i].parent];
			const float qdd = (out[dof] - spatial::dot(aParent, spatial::load(u))) * u[6];
			out[dof] = qdd;
			Z[i] = spatial::add(aParent, spatial::scale(qdd, artAxisAbout(r, dof, ref)));
		}
		return;
	}
	// External robot with M = L^T D L factorization.
	const int n = type.numDofs;
	if (!r.factor)
	{
		for (int i = 0; i < n; ++i) out[i] = 0.f;
		return;
	}
	const int* parent = t.pool + type.parent;
	const int* factorIndex = t.pool + type.factorIndex;
	const float* factor = r.factor;
	const int stride = r.stride;
	for (int i = 0; i < n; ++i) out[i] = in[i];
	for (int i = n - 1; i >= 0; --i)
	{
		const float yi = out[i];
		int o = factorIndex[i] + 1;
		for (int j = parent[i]; j >= 0; j = parent[j], ++o)
			out[j] -= factor[o * stride] * yi;
	}
	for (int i = 0; i < n; ++i)
	{
		const float d = factor[factorIndex[i] * stride];
		out[i] = d > 1.e-15f ? out[i] / d : 0.f;
	}
	for (int i = 0; i < n; ++i)
	{
		float xi = out[i];
		int o = factorIndex[i] + 1;
		for (int j = parent[i]; j >= 0; j = parent[j], ++o)
			xi -= factor[o * stride] * out[j];
		out[i] = xi;
	}
}

// Adapted from tiny-differentiable-simulator/src/newton/newton_kernel.h,
// nw_kbimp (REFSAFE). Keep the standalone Bullet 4 build independent of TDS.
__device__ void kbimp(const Settings& opt, float dt, float pos, float& k, float& b, float& imp)
{
	const float* sr = opt.solref;
	const float* si = opt.solimp;
	const float tc = fmaxf(sr[0],2.f*dt), dr = sr[1];
	const float low = fminf(.9999f,fmaxf(.0001f,si[0])), high = fminf(.9999f,fmaxf(.0001f,si[1]));
	const float mid = fminf(.9999f,fmaxf(.0001f,si[3])), power = si[4];
	k = sr[0] <= 0 ? -sr[0]/(high*high) : 1.f/fmaxf(1.e-15f,high*high*tc*tc*dr*dr);
	b = sr[1] <= 0 ? -sr[1]/high : 2.f/(high*tc);
	const float x = fminf(1.f,fabsf(pos)/fmaxf(1.e-15f,si[2]));
	float y = x;
	if (power > 1.f && x > 0.f && x < 1.f)
		y = x <= mid ? mid*powf(x/mid,power) : 1.f-(1.f-mid)*powf((1.f-x)/(1.f-mid),power);
	imp = si[2] <= 1.e-15f ? .5f*(low+high) : low + y*(high-low);
}

__global__ void saveVelocity(int count, const b4_RigidBodyCL* bodies, V* before)
{
	int i = blockIdx.x*blockDim.x + threadIdx.x;
	if (i < count) before[i] = {bodies[i].m_linVel,bodies[i].m_angVel};
}

__global__ void saveRobotVelocity(ArtTables art, const int* dofOffsets, float* qdBefore)
{
	int inst = blockIdx.x * blockDim.x + threadIdx.x;
	if (inst >= art.numInstances) return;
	const ArtInstance& r = art.instances[inst];
	const int n = art.types[r.type].numDofs;
	float* dst = qdBefore + dofOffsets[inst];
	for (int d = 0; d < n; ++d)
		dst[d] = r.qd[d * r.stride];
}

__global__ void prepare(Work w, const b4_cuContact4Data* contacts, const int* count, float dt,
						const V* before, const float* qdBefore, Settings opt)
{
	int i = blockIdx.x*blockDim.x + threadIdx.x;
	if (i >= w.np) return;
	auto& p = w.points[i];
	p.weight = 0.f;
	if (count && i/4 >= *count) return;
	const auto& c = contacts[i/4];
	if (i%4 >= int(c.m_worldNormalOnB.w)) return;
	int a = abs(c.m_bodyAPtrAndSignBit), b = abs(c.m_bodyBPtrAndSignBit);
	if (a == b || unsigned(a) >= unsigned(w.nb) || unsigned(b) >= unsigned(w.nb)) return;
	if (b4_cuDot3F4(c.m_worldNormalOnB,c.m_worldNormalOnB) < 1.e-16f) return;

	int instA = -1, linkA = -1, instB = -1, linkB = -1;
	if (w.nr > 0 && w.art.bodyLinks)
	{
		if (a < w.art.numBodies) { instA = w.art.bodyLinks[a].x; linkA = w.art.bodyLinks[a].y; }
		if (b < w.art.numBodies) { instB = w.art.bodyLinks[b].x; linkB = w.art.bodyLinks[b].y; }
	}
	if (instA >= 0 && instA == instB && linkA == linkB) return;

	const auto& A = w.bodies[a];
	const auto& B = w.bodies[b];
	p.a = a; p.b = b;
	p.instA = instA; p.linkA = linkA;
	p.instB = instB; p.linkB = linkB;
	p.n = b4_cuFastNormalize4(c.m_worldNormalOnB);
	F axis = fabsf(p.n.x) < .7f ? b4_cuMakeFloat4(1,0,0) : b4_cuMakeFloat4(0,1,0);
	p.t = b4_cuFastNormalize4(b4_cuCross3(p.n,axis));
	p.s = b4_cuCross3(p.n,p.t);
	float pos = c.m_worldPosB[i%4].w;
	F point = c.m_worldPosB[i%4].xyz() + p.n*(.5f*pos);
	p.worldPoint = point;
	p.ra = point-A.m_pos; p.rb = point-B.m_pos;

	float invA = instA >= 0 ? robotLinkNormalInvMass(w.art, instA, linkA, point, p.n) : A.m_invMass;
	float invB = instB >= 0 ? robotLinkNormalInvMass(w.art, instB, linkB, point, p.n) : B.m_invMass;
	float inv = invA + invB;
	if (inv <= 0.f) return;

	// The lever arms use the physical midpoint. Only the normal gap is shifted.
	pos -= opt.restOffset;
	p.mu = fminf(10.f,fmaxf(0.f,A.m_frictionCoeff*B.m_frictionCoeff));
	if (instA >= 0 && instA == instB && w.art.selfFriction >= 0.f)
		p.mu = fminf(10.f, p.mu * w.art.selfFriction);

	F vFreeA = instA >= 0
		? linkPointVelocity(w.art, instA, linkA, point, w.art.instances[instA].qd, w.art.instances[instA].stride)
		: (A.m_linVel + b4_cuCross3(A.m_angVel, p.ra));
	F vFreeB = instB >= 0
		? linkPointVelocity(w.art, instB, linkB, point, w.art.instances[instB].qd, w.art.instances[instB].stride)
		: (B.m_linVel + b4_cuCross3(B.m_angVel, p.rb));
	F vInitA = instA >= 0
		? linkPointVelocity(w.art, instA, linkA, point, qdBefore + w.dofOffsets[instA], 1)
		: (before[a].linear + b4_cuCross3(before[a].angular, p.ra));
	F vInitB = instB >= 0
		? linkPointVelocity(w.art, instB, linkB, point, qdBefore + w.dofOffsets[instB], 1)
		: (before[b].linear + b4_cuCross3(before[b].angular, p.rb));
	F free = vFreeA - vFreeB;
	F initial = vInitA - vInitB;

	float k, damping, imp;
	kbimp(opt,dt,pos,k,damping,imp);
	// A speculative gap permits closing by pos over the step. It must not
	// produce a friction force for pure tangential motion before impact.
	if (pos > 0.f)
	{
		p.mu = 0.f;
		float gap = b4_cuDot3F4(p.n,free) + pos/dt;
		p.bias = b4_cuMakeFloat4(gap,gap,gap,gap);
	}
	else
	{
		F v = project(p,initial);
		p.bias = project(p,free-initial) + v*(dt*damping);
		for (int j=0; j<4; ++j) p.bias.s[j] += dt*k*imp*pos;
	}
	// Four pyramid edges, impratio = 1. A frictionless point has one
	// normal row, represented by four equal copies at quarter weight.
	float mu2 = p.mu*p.mu;
	float iw = inv*(mu2 > 0.f ? 2.f*mu2*(1.f+mu2) : 4.f);
	p.weight = imp/fmaxf(1.e-15f,iw*(1.f-imp));
}

__device__ __forceinline__ F pointRelativeVelocity(const Work& w, const Point& p)
{
	F vA = p.instA >= 0
		? linkPointVelocity(w.art, p.instA, p.linkA, p.worldPoint, w.rvel + w.dofOffsets[p.instA], 1)
		: (w.velocity[p.a].linear + b4_cuCross3(w.velocity[p.a].angular, p.ra));
	F vB = p.instB >= 0
		? linkPointVelocity(w.art, p.instB, p.linkB, p.worldPoint, w.rvel + w.dofOffsets[p.instB], 1)
		: (w.velocity[p.b].linear + b4_cuCross3(w.velocity[p.b].angular, p.rb));
	return vA - vB;
}

enum Phase { Gradient, Hessian, Line };
template<int phase> __global__ void rows(Work w)
{
	int i = blockIdx.x*blockDim.x + threadIdx.x;
	const auto& state = *w.state;
	if (i >= w.np || state.done || (phase == Hessian && state.solved) || (phase == Line && state.accepted)) return;
	auto& p = w.points[i];
	if (!p.weight) return;
	if (phase == Line)
	{
		float g = 0.f, h = 0.f;
		for (int j=0; j<4; ++j)
		{
			float slope = p.slope.s[j], gap = p.gap.s[j]+state.alpha*slope;
			if (gap < 0.f) { g += gap*slope; h += slope*slope; }
		}
		atomicAdd(&w.state->deriv, p.weight*g);
		atomicAdd(&w.state->hess, p.weight*h);
		return;
	}
	F f = project(p, pointRelativeVelocity(w, p));
	if (phase == Gradient) p.gap = f+p.bias;
	for (int j=0; j<4; ++j)
		f.s[j] = p.gap.s[j] < 0.f ? p.weight*(phase == Gradient ? p.gap.s[j] : f.s[j]) : 0.f;
	F force = p.n*(f.x+f.y+f.z+f.w) + p.t*(p.mu*(f.x-f.y)) + p.s*(p.mu*(f.z-f.w));
	V* y = phase == Gradient ? w.gradient : w.product;
	float* ry = phase == Gradient ? w.rgrad : w.rprod;
	if (p.instA >= 0)
	{
		scatterLinkImpulse(w.art, p.instA, p.linkA, p.worldPoint, force, ry + w.dofOffsets[p.instA]);
	}
	else if (w.bodies[p.a].m_invMass > 0.f)
	{
		add(y[p.a].linear,force); add(y[p.a].angular,b4_cuCross3(p.ra,force));
	}
	if (p.instB >= 0)
	{
		scatterLinkImpulse(w.art, p.instB, p.linkB, p.worldPoint, -force, ry + w.dofOffsets[p.instB]);
	}
	else if (w.bodies[p.b].m_invMass > 0.f)
	{
		add(y[p.b].linear,-force); add(y[p.b].angular,b4_cuCross3(p.rb,-force));
	}
}

// ---------------------------------------------------------------------------
// Rigid body CG / Newton kernels
// ---------------------------------------------------------------------------

__global__ void initGradient(Work w)
{
	int i = blockIdx.x*blockDim.x + threadIdx.x;
	if (i >= w.nb || w.state->done) return;
	if (isProxy(w, i)) { w.gradient[i] = {}; w.velocity[i] = {}; return; }
	w.gradient[i] = w.x[i];
	w.velocity[i] = applyInverse(w,i,w.x[i]);
}
__global__ void initCG(Work w)
{
	int i = blockIdx.x*blockDim.x + threadIdx.x;
	if (i >= w.nb || w.state->done) return;
	if (isProxy(w, i))
	{
		w.step[i] = w.residual[i] = w.direction[i] = w.product[i] = w.velocity[i] = {};
		return;
	}
	V g = w.gradient[i], r = {-g.linear,-g.angular};
	w.step[i] = {};
	w.residual[i] = w.direction[i] = w.product[i] = r;
	w.velocity[i] = applyInverse(w,i,r);
	atomicAdd(&w.state->norm, dot(r,w.velocity[i]));
}
__global__ void checkGradient(State* s, int iteration, float tolerance)
{
	if (s->done) return;
	if (!iteration) s->initial = s->norm;
	s->done = s->norm <= fmaxf(1.e-25f,s->initial*tolerance*tolerance);
	s->threshold = fmaxf(1.e-25f,s->norm*1.e-10f);
	s->solved = s->accepted = false;
	s->curvature = s->linear = s->quadratic = s->deriv = s->hess = s->lo = 0.f;
	s->alpha = s->hi = 1.f;
}
__global__ void curvature(Work w)
{
	int i = blockIdx.x*blockDim.x + threadIdx.x;
	if (i < w.nb && !w.state->done && !w.state->solved && !isProxy(w, i))
		atomicAdd(&w.state->curvature,dot(w.velocity[i],w.product[i]));
}
__global__ void advanceCG(State* s)
{
	if (s->done || s->solved) return;
	s->previous = s->norm;
	s->norm = 0.f;
	if (!(s->curvature > 0.f)) s->solved = true;
}
__global__ void updateCG(Work w)
{
	int i = blockIdx.x*blockDim.x + threadIdx.x;
	auto& s = *w.state;
	if (i >= w.nb || s.done || s.solved || isProxy(w, i)) return;
	float a = s.previous/s.curvature;
	w.step[i] = plus(w.step[i],w.direction[i],a);
	V r = plus(w.residual[i],w.product[i],-a);
	w.residual[i] = r;
	atomicAdd(&s.norm,dot(r,applyInverse(w,i,r)));
}
__global__ void checkCG(State* s)
{
	if (s->done || s->solved) return;
	s->curvature = 0.f;
	s->solved = s->norm <= s->threshold;
}
__global__ void nextCG(Work w)
{
	int i = blockIdx.x*blockDim.x + threadIdx.x;
	const auto& s = *w.state;
	if (i >= w.nb || s.done || s.solved || isProxy(w, i)) return;
	V d = plus(w.residual[i],w.direction[i],s.norm/s.previous);
	w.direction[i] = w.product[i] = d;
	w.velocity[i] = applyInverse(w,i,d);
}
__global__ void lineMass(Work w)
{
	int i = blockIdx.x*blockDim.x + threadIdx.x;
	if (i >= w.nb || w.state->done || isProxy(w, i)) return;
	V v = applyInverse(w,i,w.step[i]);
	w.velocity[i] = v;
	atomicAdd(&w.state->linear,dot(w.x[i],v));
	atomicAdd(&w.state->quadratic,dot(w.step[i],v));
}
__global__ void lineSlope(Work w)
{
	int i = blockIdx.x*blockDim.x + threadIdx.x;
	if (i >= w.np || w.state->done) return;
	auto& p = w.points[i];
	if (p.weight) p.slope = project(p, pointRelativeVelocity(w, p));
}
// Safeguarded Newton search on the piecewise quadratic restricted to [0,1].
// A negative derivative is always safe by convexity, even at the iteration cap.
__global__ void lineStep(State* s, bool last)
{
	if (s->done || s->accepted) return;
	float g = s->linear + s->alpha*s->quadratic + s->deriv;
	if ((s->alpha == 1.f && g <= 0.f) || fabsf(g) <= 1.e-6f*s->quadratic)
	{
		s->accepted = true;
		return;
	}
	if (g > 0.f) s->hi = s->alpha; else s->lo = s->alpha;
	float a = s->alpha - g/fmaxf(1.e-30f,s->quadratic + s->hess);
	if (!(a > s->lo && a < s->hi)) a = .5f*(s->lo+s->hi);
	s->alpha = last ? s->lo : a;
	s->deriv = s->hess = 0.f;
}
__global__ void takeStep(Work w)
{
	int i = blockIdx.x*blockDim.x + threadIdx.x;
	if (i < w.nb && !w.state->done && !isProxy(w, i))
		w.x[i] = plus(w.x[i],w.step[i],w.state->alpha);
}
__global__ void apply(Work w)
{
	int i = blockIdx.x*blockDim.x + threadIdx.x;
	if (i >= w.nb || isProxy(w, i) || w.bodies[i].m_invMass <= 0.f) return;
	V dv = applyInverse(w,i,w.x[i]);
	w.bodies[i].m_linVel += dv.linear;
	w.bodies[i].m_angVel += dv.angular;
}

// ---------------------------------------------------------------------------
// Articulated robot CG / Newton kernels (1 thread per robot for M^-1, 1 per DOF for vector ops)
// ---------------------------------------------------------------------------

__global__ void initRobotGradient(Work w)
{
	int inst = blockIdx.x * blockDim.x + threadIdx.x;
	if (inst >= w.nr || w.state->done) return;
	const int off = w.dofOffsets[inst];
	const int n = w.dofOffsets[inst + 1] - off;
	for (int d = 0; d < n; ++d)
		w.rgrad[off + d] = w.rx[off + d];
	solveRobotInverseMass(w.art, inst, w.rx + off, w.rvel + off, w.rz + (size_t)inst * w.maxBodies, w.maxBodies);
}

__global__ void initRobotCG(Work w)
{
	int inst = blockIdx.x * blockDim.x + threadIdx.x;
	if (inst >= w.nr || w.state->done) return;
	const int off = w.dofOffsets[inst];
	const int n = w.dofOffsets[inst + 1] - off;
	for (int d = 0; d < n; ++d)
	{
		float r = -w.rgrad[off + d];
		w.rstep[off + d] = 0.f;
		w.rres[off + d] = w.rdir[off + d] = w.rprod[off + d] = r;
	}
	solveRobotInverseMass(w.art, inst, w.rres + off, w.rvel + off, w.rz + (size_t)inst * w.maxBodies, w.maxBodies);
	float localNorm = 0.f;
	for (int d = 0; d < n; ++d)
		localNorm += w.rres[off + d] * w.rvel[off + d];
	atomicAdd(&w.state->norm, localNorm);
}

__global__ void robotCurvature(Work w)
{
	int d = blockIdx.x * blockDim.x + threadIdx.x;
	if (d < w.nd && !w.state->done && !w.state->solved)
		atomicAdd(&w.state->curvature, w.rvel[d] * w.rprod[d]);
}

__global__ void updateRobotCG(Work w)
{
	int inst = blockIdx.x * blockDim.x + threadIdx.x;
	auto& s = *w.state;
	if (inst >= w.nr || s.done || s.solved) return;
	const int off = w.dofOffsets[inst];
	const int n = w.dofOffsets[inst + 1] - off;
	const float a = s.previous / s.curvature;
	for (int d = 0; d < n; ++d)
	{
		w.rstep[off + d] += a * w.rdir[off + d];
		w.rres[off + d] -= a * w.rprod[off + d];
	}
	// Compute M^-1 r once per CG iteration; nextRobotCG reuses rminvr by linearity:
	// M^-1(r + beta * d) = M^-1 r + beta * (M^-1 d).
	solveRobotInverseMass(w.art, inst, w.rres + off, w.rminvr + off, w.rz + (size_t)inst * w.maxBodies, w.maxBodies);
	float localNorm = 0.f;
	for (int d = 0; d < n; ++d)
		localNorm += w.rres[off + d] * w.rminvr[off + d];
	atomicAdd(&s.norm, localNorm);
}

__global__ void nextRobotCG(Work w)
{
	int d = blockIdx.x * blockDim.x + threadIdx.x;
	const auto& s = *w.state;
	if (d >= w.nd || s.done || s.solved) return;
	const float beta = s.norm / s.previous;
	const float dir = w.rres[d] + beta * w.rdir[d];
	w.rdir[d] = w.rprod[d] = dir;
	w.rvel[d] = w.rminvr[d] + beta * w.rvel[d];
}

__global__ void robotLineMass(Work w)
{
	int inst = blockIdx.x * blockDim.x + threadIdx.x;
	if (inst >= w.nr || w.state->done) return;
	const int off = w.dofOffsets[inst];
	const int n = w.dofOffsets[inst + 1] - off;
	solveRobotInverseMass(w.art, inst, w.rstep + off, w.rvel + off, w.rz + (size_t)inst * w.maxBodies, w.maxBodies);
	float lin = 0.f, quad = 0.f;
	for (int d = 0; d < n; ++d)
	{
		const float v = w.rvel[off + d];
		lin += w.rx[off + d] * v;
		quad += w.rstep[off + d] * v;
	}
	atomicAdd(&w.state->linear, lin);
	atomicAdd(&w.state->quadratic, quad);
}

__global__ void robotTakeStep(Work w)
{
	int d = blockIdx.x * blockDim.x + threadIdx.x;
	if (d < w.nd && !w.state->done)
		w.rx[d] += w.state->alpha * w.rstep[d];
}

__global__ void applyRobot(Work w)
{
	int inst = blockIdx.x * blockDim.x + threadIdx.x;
	if (inst >= w.nr) return;
	const int off = w.dofOffsets[inst];
	const int n = w.dofOffsets[inst + 1] - off;
	solveRobotInverseMass(w.art, inst, w.rx + off, w.rvel + off, w.rz + (size_t)inst * w.maxBodies, w.maxBodies);
	const ArtInstance& r = w.art.instances[inst];
	for (int d = 0; d < n; ++d)
		r.qd[d * r.stride] += w.rvel[off + d];
}

void iterate(Work w, Settings opt, cudaStream_t st)
{
	const int nb = 1+(w.nb-1)/128, np = 1+(w.np-1)/128;
	const bool hasRobots = w.nr > 0 && w.nd > 0;
	const int nrBlk = hasRobots ? 1 + (w.nr - 1) / 64 : 0;
	const int ndBlk = hasRobots ? 1 + (w.nd - 1) / 128 : 0;
	for (int j=0; j<opt.iterations; ++j)
	{
		B4_CUDA_CHECK(cudaMemsetAsync(&w.state->norm,0,sizeof(float),st));
		B4_LAUNCH(initGradient,nb,128,0,st)(w);
		if (hasRobots) B4_LAUNCH(initRobotGradient,nrBlk,64,0,st)(w);
		B4_LAUNCH(rows<Gradient>,np,128,0,st)(w);
		B4_LAUNCH(initCG,nb,128,0,st)(w);
		if (hasRobots) B4_LAUNCH(initRobotCG,nrBlk,64,0,st)(w);
		B4_LAUNCH(checkGradient,1,1,0,st)(w.state,j,opt.tolerance);
#ifdef B4_CPU
		if (w.state->done) break;
#endif
		for (int k=0; k<opt.cgIterations; ++k)
		{
			B4_LAUNCH(rows<Hessian>,np,128,0,st)(w);
			B4_LAUNCH(curvature,nb,128,0,st)(w);
			if (hasRobots) B4_LAUNCH(robotCurvature,ndBlk,128,0,st)(w);
			B4_LAUNCH(advanceCG,1,1,0,st)(w.state);
			B4_LAUNCH(updateCG,nb,128,0,st)(w);
			if (hasRobots) B4_LAUNCH(updateRobotCG,nrBlk,64,0,st)(w);
			B4_LAUNCH(checkCG,1,1,0,st)(w.state);
#ifdef B4_CPU
			if (w.state->solved) break;
#endif
			if (k+1 < opt.cgIterations)
			{
				B4_LAUNCH(nextCG,nb,128,0,st)(w);
				if (hasRobots) B4_LAUNCH(nextRobotCG,ndBlk,128,0,st)(w);
			}
		}
		B4_LAUNCH(lineMass,nb,128,0,st)(w);
		if (hasRobots) B4_LAUNCH(robotLineMass,nrBlk,64,0,st)(w);
		B4_LAUNCH(lineSlope,np,128,0,st)(w);
		for (int k=0; k<12; ++k)
		{
			B4_LAUNCH(rows<Line>,np,128,0,st)(w);
			B4_LAUNCH(lineStep,1,1,0,st)(w.state,k==11);
#ifdef B4_CPU
			if (w.state->accepted) break;
#endif
		}
		B4_LAUNCH(takeStep,nb,128,0,st)(w);
		if (hasRobots) B4_LAUNCH(robotTakeStep,ndBlk,128,0,st)(w);
	}
	B4_LAUNCH(apply,nb,128,0,st)(w);
	if (hasRobots) B4_LAUNCH(applyRobot,nrBlk,64,0,st)(w);
}
}} // namespace b4_cuda::primal
using namespace b4_cuda::primal;

struct b4_GpuPrimalNewtonSolverCUDA::Data
{
	cudaStream_t stream;
	b4_GpuArticulationsCUDA* articulations = nullptr;
	b4_CudaArray<V> vectors, before;
	b4_CudaArray<float> robotVectors, qdBefore;
	b4_CudaArray<spatial::Vec> robotScratch;
	b4_CudaArray<Point> points;
	b4_CudaArray<State> state;
	b4_CudaGraphRegionCUDA graph;
	explicit Data(cudaStream_t st)
		: stream(st), vectors(st), before(st), robotVectors(st), qdBefore(st), robotScratch(st), points(st), state(st)
	{
	}
};

b4_GpuPrimalNewtonSolverCUDA::b4_GpuPrimalNewtonSolverCUDA(cudaStream_t stream) : m_data(new Data(stream)) {}
b4_GpuPrimalNewtonSolverCUDA::~b4_GpuPrimalNewtonSolverCUDA() { delete m_data; }
void b4_GpuPrimalNewtonSolverCUDA::reset() { m_data->graph.reset(); }
void b4_GpuPrimalNewtonSolverCUDA::setArticulations(b4_GpuArticulationsCUDA* articulations)
{
	if (m_data->articulations != articulations)
	{
		m_data->articulations = articulations;
		reset();
	}
}
void b4_GpuPrimalNewtonSolverCUDA::setSettings(const Settings& s)
{
	for (auto f : s.solref)
		if (!std::isfinite(f))
		{
			b4_ReportError(B4_ERR_INVALID_ARG, "solref must be finite");
			return;
		}
	for (auto f : s.solimp)
		if (!std::isfinite(f))
		{
			b4_ReportError(B4_ERR_INVALID_ARG, "solimp must be finite");
			return;
		}
	if (!std::isfinite(s.restOffset) || s.restOffset < 0.f)
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "primal_newton rest_offset must be finite and nonnegative");
		return;
	}
	if (s.iterations < 1 || s.cgIterations < 1 || !(s.tolerance >= 0.f && s.tolerance < 1.f))
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "primal_newton needs positive iteration counts and 0 <= tolerance < 1");
		return;
	}
	if ((s.solref[0] > 0.f) != (s.solref[1] > 0.f))
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "solref must be both positive or both nonpositive");
		return;
	}
	const float* p = s.solimp;
	if (p[0]<0 || p[0]>p[1] || p[1]>1 || p[2]<0 || p[3]<=0 || p[3]>=1 || p[4]<1)
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "solimp needs 0 <= min <= max <= 1, width >= 0, 0 < midpoint < 1, power >= 1");
		return;
	}
	m_settings = s;
	reset();
}

void b4_GpuPrimalNewtonSolverCUDA::predict(const b4_GpuStepSolverArgsCUDA& a)
{
	if (!(a.timeStep > 0.f) || !std::isfinite(a.timeStep) || a.numBodies < 0 ||
		a.numContacts < 0 || a.numContacts > INT_MAX/4 || (a.numContacts && !a.contacts) || a.stream != m_data->stream)
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "Invalid primal_newton step, contact buffer or stream");
		return;
	}
	auto* b = reinterpret_cast<b4_RigidBodyCL*>(a.bodies);
	auto* in = reinterpret_cast<BodyInertia*>(a.inertias);
	if (a.numBodies && a.numContacts)
	{
		m_data->before.resize(a.numBodies,false);
		B4_LAUNCH(saveVelocity,1+(a.numBodies-1)/128,128,0,a.stream)(a.numBodies,b,m_data->before.getDeviceBuffer());
	}
	dvi::predict(a.numBodies,b,in,b4_cuMakeFloat4(a.gravity[0],a.gravity[1],a.gravity[2]),a.timeStep,a.stream);

	b4_GpuArticulationsCUDA* art = m_data->articulations;
	if (art && !art->empty())
	{
		const int totalDofs = art->getTotalDofs();
		if (totalDofs > 0)
		{
			m_data->qdBefore.resize(totalDofs, false);
			const ArtTables tbl = art->getTables();
			if (tbl.numInstances > 0)
				B4_LAUNCH(saveRobotVelocity, 1 + (tbl.numInstances - 1) / 64, 64, 0, a.stream)(
					tbl, art->getDofOffsetsGpu(), m_data->qdBefore.getDeviceBuffer());
		}
		//	(a contact's response walks its link's chain on the stack, at most kMaxChain degrees of freedom: deeper
		//	robots, which the PGS solve takes through its global-rows path, would be cut short here)
		if (art->getTables().maxDepth > articulation::kMaxChain)
		{
			static bool reported = false;
			if (!reported)
			{
				reported = true;
				b4_ReportErrorf(B4_ERR_INVALID_ARG,
								"primal_newton: robots deeper than %d bodies are not supported (use the PGS solver)",
								(int)articulation::kMaxChain);
			}
		}
		art->beginPrimalStep(a.timeStep, a.gravity, a.stream);
	}
}

void b4_GpuPrimalNewtonSolverCUDA::solveVelocities(const b4_GpuStepSolverArgsCUDA& a)
{
	if (!a.numContacts || !a.numBodies) return;
	if (a.numContacts < 0 || a.numContacts > INT_MAX/4 || !a.contacts || a.numBodies < 0 ||
		!(a.timeStep > 0.f) || !std::isfinite(a.timeStep) || a.stream != m_data->stream || int(m_data->before.size()) != a.numBodies)
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "Invalid primal_newton velocity solve, call predict first");
		return;
	}
	auto& d = *m_data;
	size_t n = a.numBodies;
	int np = 4*a.numContacts;
	d.vectors.resize(7*n,false);
	d.points.resize(np,false);
	d.state.resize(1,false);
	d.vectors.fillZeroAsync(n);
	d.state.fillZeroAsync(1);
	V* v = d.vectors.getDeviceBuffer();

	Work w{};
	w.nb = a.numBodies;
	w.np = np;
	w.x = v; w.velocity = v + n; w.gradient = v + 2*n; w.residual = v + 3*n;
	w.direction = v + 4*n; w.product = v + 5*n; w.step = v + 6*n;
	w.state = d.state.getDeviceBuffer();
	w.points = d.points.getDeviceBuffer();
	w.bodies = reinterpret_cast<b4_RigidBodyCL*>(a.bodies);
	w.inertia = reinterpret_cast<const BodyInertia*>(a.inertias);

	b4_GpuArticulationsCUDA* art = d.articulations;
	if (art && !art->empty() && art->getTotalDofs() > 0)
	{
		const ArtTables tbl = art->getTables();
		const int nd = art->getTotalDofs();
		const int maxBodies = tbl.robot.maxBodies > 0 ? tbl.robot.maxBodies : 1;
		d.robotVectors.resize(8 * (size_t)nd, false);
		d.robotVectors.fillZeroAsync(nd);
		d.robotScratch.resize((size_t)tbl.numInstances * maxBodies, false);
		float* rv = d.robotVectors.getDeviceBuffer();
		w.nr = tbl.numInstances;
		w.nd = nd;
		w.maxBodies = maxBodies;
		w.art = tbl;
		w.dofOffsets = art->getDofOffsetsGpu();
		w.rx = rv;
		w.rvel = rv + nd;
		w.rgrad = rv + 2 * nd;
		w.rres = rv + 3 * nd;
		w.rdir = rv + 4 * nd;
		w.rprod = rv + 5 * nd;
		w.rstep = rv + 6 * nd;
		w.rminvr = rv + 7 * nd;
		w.rz = d.robotScratch.getDeviceBuffer();
	}

	auto contacts = reinterpret_cast<const b4_cuContact4Data*>(a.contacts);
	B4_LAUNCH(prepare,1+(np-1)/128,128,0,a.stream)(
		w, contacts, a.gNumContacts, a.timeStep, d.before.getDeviceBuffer(),
		w.nd > 0 ? d.qdBefore.getDeviceBuffer() : nullptr, m_settings);
	// Cache only the iterative part. Geometry, dt, gravity, material and
	// contact-buffer changes are consumed by prepare outside the graph.
	unsigned long long key = 1469598103934665603ULL;
	auto mix = [&](size_t x) { key = (key ^ x)*1099511628211ULL; };
	mix(n); mix(np); mix(size_t(v)); mix(size_t(w.state)); mix(size_t(w.points));
	mix(size_t(w.bodies)); mix(size_t(w.inertia));
	mix(size_t(w.nr)); mix(size_t(w.nd)); mix(size_t(w.maxBodies));
	mix(size_t(w.rx)); mix(size_t(w.rz)); mix(size_t(w.dofOffsets));
	mix(size_t(w.art.instances)); mix(size_t(w.art.bodyLinks));
	cudaStreamCaptureStatus capture;
	B4_CUDA_CHECK(cudaStreamIsCapturing(a.stream,&capture));
	bool cache = capture == cudaStreamCaptureStatusNone && !std::getenv("B4_DISABLE_SOLVER_GRAPHS");
	if (art && !art->empty() && !art->capturable())
		cache = false;
	d.graph.runCached(a.stream,cache,key,[&] { iterate(w,m_settings,a.stream); });
}

void b4_GpuPrimalNewtonSolverCUDA::solveAndIntegrate(const b4_GpuStepSolverArgsCUDA& a)
{
	predict(a);
	solveVelocities(a);
	dvi::advancePoses(a.numBodies,reinterpret_cast<b4_RigidBodyCL*>(a.bodies),a.timeStep,a.angularDamping,a.stream);
	b4_GpuArticulationsCUDA* art = m_data->articulations;
	if (art && !art->empty())
		art->finishPrimalStep(a.timeStep, a.gravity, a.bodies, a.stream);
}
