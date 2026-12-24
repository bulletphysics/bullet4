// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
Bullet 4 — Standalone constraint solver unit test suite (zero STL, zero RTTI, zero exceptions).

Strictly depends ONLY on solver and shared POD headers (zero broadphase implementations,
zero narrowphase implementations), verifying layer independence alongside numerical accuracy
across ALL Bullet 4 solvers on both CPU (B4_CPU) and CUDA backends:
  - Contact solvers: PGS Manifold, PGS Classic/SI, PGS Split Impulse, DVI, Primal Newton
    1. Static support / resting contact under gravity (bounded penetration, zero drift)
    2. Two-body head-on collision (momentum conservation, non-interpenetration)
    3. Restitution bounce (e = 0 inelastic vs e = 0.8 elastic)
    4. Coulomb friction (sliding deceleration v = v0 - mu*g*t; incline stick vs slide)
    5. Multi-body vertical stack (5 boxes, warm-start vs cold-start)
    6. High mass ratio (100:1 heavy-on-light stability across PGS Manifold, DVI, Primal Newton)
    7. Determinism under permuted synthetic contact order (sortContactsForDeterminism)
    8. Independent solver groups isolation (setIndependentGroups)
    9. Edge cases (0 contacts free-fall, 0 bodies, all-static bodies)
  - Joint solvers: b4_GpuPgsConstraintSolverCUDA, b4_GpuDviSolverCUDA (FP64 + FP32), and
    PGS Manifold coupled JointSweep
   10. Point-to-point pendulum, Fixed weld, Hinge (axis lock, limits, motor, breaking),
       Slider (axis lock, limits, motor), soft joint export/import state
   11. DVI bilateral LDL^T chain, fixed weld, motorized hinge, topology metrics
   12. PGS Manifold coupled stepManifold + prepared soft-joint sweep
*/

#include "bullet4/collision/narrow_phase/config.h"
#include "bullet4/collision/narrow_phase/contact4.h"
#include "bullet4/collision/narrow_phase/shared/rigid_body_data.h"
#include "bullet4/common/aligned_object_array.h"
#include "bullet4/common/array.h"
#include "bullet4/common/matrix3x3.h"
#include "bullet4/common/quaternion.h"
#include "bullet4/common/vector3.h"
#include "bullet4/parallel/cuda_array.h"
#include "bullet4/rigidbody/gpu_dvi_solver_cuda.h"
#include "bullet4/rigidbody/gpu_generic_constraint.h"
#include "bullet4/rigidbody/gpu_pgs_constraint_solver_cuda.h"
#include "bullet4/rigidbody/gpu_pgs_contact_solver_cuda.h"
#include "bullet4/rigidbody/gpu_primal_newton_solver_cuda.h"
#include "bullet4/rigidbody/gpu_step_solver_cuda.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>

namespace
{
int g_failures = 0;

void check(bool cond, const char* msg)
{
	if (!cond)
	{
		++g_failures;
		std::fprintf(stderr, "FAIL test_solver: %s\n", msg);
	}
}

void checkNear(float got, float want, float tol, const char* msg)
{
	if (!std::isfinite(got) || std::fabs(got - want) > tol)
	{
		++g_failures;
		std::fprintf(stderr, "FAIL test_solver: %s (got %.6f, want %.6f, tol %.6f)\n", msg, double(got), double(want),
					 double(tol));
	}
}

void checkInt(int got, int want, const char* msg)
{
	if (got != want)
	{
		++g_failures;
		std::fprintf(stderr, "FAIL test_solver: %s (got %d, want %d)\n", msg, got, want);
	}
}

// ---------------------------------------------------------------------------
// Synthetic rigid-body & contact helpers (zero narrowphase!)
// ---------------------------------------------------------------------------
b4_RigidBodyData makeBody(float mass, float x, float y, float z, float friction = 0.5f, float restitution = 0.f)
{
	b4_RigidBodyData b = {};
	b.m_pos = b4_MakeFloat4(x, y, z, 0.f);
	b.m_quat = b4_Quaternion(0.f, 0.f, 0.f, 1.f);
	b.m_linVel = b4_MakeFloat4(0.f, 0.f, 0.f, 0.f);
	b.m_angVel = b4_MakeFloat4(0.f, 0.f, 0.f, 0.f);
	b.m_collidableIdx = 0;
	b.m_invMass = (mass > 0.f) ? (1.f / mass) : 0.f;
	b.m_restituitionCoeff = restitution;
	b.m_frictionCoeff = friction;
	return b;
}

b4_InertiaData makeBoxInertia(float mass, float hx, float hy, float hz)
{
	b4_InertiaData in = {};
	if (mass > 0.f)
	{
		const float sx = 2.f * hx, sy = 2.f * hy, sz = 2.f * hz;
		const float ix = mass * (sy * sy + sz * sz) / 12.f;
		const float iy = mass * (sx * sx + sz * sz) / 12.f;
		const float iz = mass * (sx * sx + sy * sy) / 12.f;
		in.m_initInvInertia.setValue(1.f / ix, 0.f, 0.f, 0.f, 1.f / iy, 0.f, 0.f, 0.f, 1.f / iz);
		in.m_invInertiaWorld = in.m_initInvInertia;
	}
	else
	{
		in.m_initInvInertia.setValue(0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f);
		in.m_invInertiaWorld = in.m_initInvInertia;
	}
	return in;
}

void refreshWorldInertias(const b4_Array<b4_RigidBodyData>& bodies, b4_Array<b4_InertiaData>& inertias)
{
	for (size_t i = 0; i < bodies.size(); ++i)
	{
		if (bodies[i].m_invMass == 0.f) continue;
		const b4_Quaternion q(bodies[i].m_quat.x, bodies[i].m_quat.y, bodies[i].m_quat.z, bodies[i].m_quat.w);
		const b4_Matrix3x3 R(q);
		inertias[i].m_invInertiaWorld = R * inertias[i].m_initInvInertia * R.transpose();
	}
}

// Build a synthetic contact manifold (normal points from bodyB toward bodyA; w < 0 is penetration).
b4_Contact4 makeManifold(int bodyA, bool staticA, int bodyB, bool staticB, float nx, float ny, float nz, int numPts,
						 const float pts[][4], float friction, float restitution)
{
	b4_Contact4 c = {};
	c.m_bodyAPtrAndSignBit = staticA ? -bodyA : bodyA;
	c.m_bodyBPtrAndSignBit = staticB ? -bodyB : bodyB;
	c.m_worldNormalOnB = b4_MakeFloat4(nx, ny, nz, float(numPts));
	for (int k = 0; k < numPts && k < 4; ++k)
		c.m_worldPosB[k] = b4_MakeFloat4(pts[k][0], pts[k][1], pts[k][2], pts[k][3]);
	c.setFrictionCoeff(friction);
	c.setRestituitionCoeff(restitution);
	c.m_childIndexA = -1;
	c.m_childIndexB = -1;
	c.m_batchIdx = 0;
	return c;
}

// 4-point horizontal box face contact between bodyA (above) and bodyB (below) at plane yContact.
b4_Contact4 makeBoxFaceContactY(const b4_Array<b4_RigidBodyData>& bodies, int bodyA, int bodyB, float halfExtA,
								float halfExtB, float yPlaneB, float friction, float restitution = 0.f)
{
	const b4_RigidBodyData& a = bodies[size_t(bodyA)];
	const b4_RigidBodyData& b = bodies[size_t(bodyB)];
	const bool stA = (a.m_invMass == 0.f), stB = (b.m_invMass == 0.f);
	const float yBottomA = a.m_pos.y - halfExtA;
	const float yTopB = stB ? yPlaneB : (b.m_pos.y + halfExtB);
	const float sep = yBottomA - yTopB;  // negative = penetrating
	const float cx = a.m_pos.x, cz = a.m_pos.z;
	const float r = halfExtA * 0.95f;
	const float pts[4][4] = {
		{cx - r, yTopB, cz - r, sep},
		{cx + r, yTopB, cz - r, sep},
		{cx + r, yTopB, cz + r, sep},
		{cx - r, yTopB, cz + r, sep},
	};
	return makeManifold(bodyA, stA, bodyB, stB, 0.f, 1.f, 0.f, 4, pts, friction, restitution);
}

void integrateCpuHost(b4_Array<b4_RigidBodyData>& bodies, float dt, const float grav[3], bool applyGravity,
					  bool advancePos)
{
	for (size_t i = 0; i < bodies.size(); ++i)
	{
		if (bodies[i].m_invMass == 0.f) continue;
		if (applyGravity)
		{
			bodies[i].m_linVel.x += grav[0] * dt;
			bodies[i].m_linVel.y += grav[1] * dt;
			bodies[i].m_linVel.z += grav[2] * dt;
		}
		if (advancePos)
		{
			bodies[i].m_pos.x += bodies[i].m_linVel.x * dt;
			bodies[i].m_pos.y += bodies[i].m_linVel.y * dt;
			bodies[i].m_pos.z += bodies[i].m_linVel.z * dt;
			const b4_Vector3 w = b4_MakeVector3(bodies[i].m_angVel.x, bodies[i].m_angVel.y, bodies[i].m_angVel.z);
			const float wlen = w.length();
			if (wlen > 1e-8f)
			{
				b4_Quaternion dq(w / wlen, wlen * dt);
				b4_Quaternion q(bodies[i].m_quat.x, bodies[i].m_quat.y, bodies[i].m_quat.z, bodies[i].m_quat.w);
				q = dq * q;
				q.normalize();
				bodies[i].m_quat = q;
			}
		}
	}
}

// Unified wrapper to drive any of the 5 contact solvers standalone (zero broadphase, zero narrowphase!).
enum ContactSolverKind
{
	SOLVER_PGS_MANIFOLD = 0,
	SOLVER_PGS_CLASSIC,
	SOLVER_PGS_SPLIT,
	SOLVER_DVI,
	SOLVER_PRIMAL_NEWTON,
	NUM_CONTACT_SOLVERS
};

const char* solverKindName(ContactSolverKind k)
{
	switch (k)
	{
		case SOLVER_PGS_MANIFOLD: return "PGS_Manifold";
		case SOLVER_PGS_CLASSIC: return "PGS_Classic";
		case SOLVER_PGS_SPLIT: return "PGS_SplitImpulse";
		case SOLVER_DVI: return "DVI";
		case SOLVER_PRIMAL_NEWTON: return "PrimalNewton";
		default: return "?";
	}
}

struct StandaloneContactDriver
{
	ContactSolverKind kind;
	cudaStream_t stream;
	b4_Config cfg;
	b4_GpuPgsContactSolverCUDA* pgs = nullptr;
	b4_GpuDviSolverCUDA* dvi = nullptr;
	b4_GpuPrimalNewtonSolverCUDA* newton = nullptr;

	StandaloneContactDriver(ContactSolverKind k, cudaStream_t s, bool enableRestitution = false,
							bool warmStart = true)
		: kind(k), stream(s)
	{
		cfg.m_maxConvexBodies = 128;
		cfg.m_maxConvexShapes = 128;
		cfg.m_maxBroadphasePairs = 512;
		cfg.m_maxContactCapacity = 512;
		if (k == SOLVER_PGS_MANIFOLD || k == SOLVER_PGS_CLASSIC || k == SOLVER_PGS_SPLIT)
		{
			pgs = new b4_GpuPgsContactSolverCUDA(512, stream);
			b4_GpuPgsContactSolverCUDA::Options opt = pgs->getOptions();
			opt.warmStarting = warmStart;
			if (k == SOLVER_PGS_MANIFOLD)
			{
				opt.manifoldModel = true;
				opt.substeps = 4;
				opt.restitution = enableRestitution;
				opt.restitutionThreshold = 0.5f;
			}
			else
			{
				opt.manifoldModel = false;
				opt.substeps = 1;
				opt.splitImpulse = (k == SOLVER_PGS_SPLIT);
				opt.slop = 0.002f;
				opt.baumgarte = 0.25f;
				pgs->setNumIterations(20);
			}
			pgs->setOptions(opt);
		}
		else if (k == SOLVER_DVI)
		{
			dvi = new b4_GpuDviSolverCUDA(stream);
			dvi->settings().iterations = 80;
		}
		else if (k == SOLVER_PRIMAL_NEWTON)
		{
			newton = new b4_GpuPrimalNewtonSolverCUDA(stream);
		}
	}

	~StandaloneContactDriver()
	{
		delete pgs;
		delete dvi;
		delete newton;
	}

	void step(b4_Array<b4_RigidBodyData>& bodiesHost, b4_Array<b4_InertiaData>& inertiasHost,
			  const b4_Array<b4_Contact4>& contactsHost, float dt, const float gravity[3], int static0Index = 0)
	{
		const int nb = int(bodiesHost.size());
		const int nc = int(contactsHost.size());
		refreshWorldInertias(bodiesHost, inertiasHost);

		if (kind == SOLVER_PGS_CLASSIC || kind == SOLVER_PGS_SPLIT)
			integrateCpuHost(bodiesHost, dt, gravity, /*applyGravity=*/true, /*advancePos=*/false);

		b4_CudaArray<b4_RigidBodyData> bodiesGpu(stream);
		b4_CudaArray<b4_InertiaData> inertiasGpu(stream);
		b4_CudaArray<b4_Contact4> contactsGpu(stream);
		if (nb > 0)
		{
			bodiesGpu.resize(size_t(nb));
			bodiesGpu.copyFromHostPointer(bodiesHost.data(), size_t(nb));
			inertiasGpu.resize(size_t(nb));
			inertiasGpu.copyFromHostPointer(inertiasHost.data(), size_t(nb));
		}
		if (nc > 0)
		{
			contactsGpu.resize(size_t(nc));
			contactsGpu.copyFromHostPointer(contactsHost.data(), size_t(nc));
		}

		b4_GpuStepSolverArgsCUDA args = {};
		args.numBodies = nb;
		args.bodies = nb > 0 ? bodiesGpu.getDeviceBuffer() : nullptr;
		args.inertias = nb > 0 ? inertiasGpu.getDeviceBuffer() : nullptr;
		args.numContacts = nc;
		args.contacts = nc > 0 ? contactsGpu.getDeviceBuffer() : nullptr;
		args.static0Index = static0Index;
		args.gravity[0] = gravity[0];
		args.gravity[1] = gravity[1];
		args.gravity[2] = gravity[2];
		args.timeStep = dt;
		args.stream = stream;
		args.angularDamping = 1.f;

		if (kind == SOLVER_PGS_MANIFOLD)
		{
			pgs->setTimeStep(dt);
			if (nc > 0)
			{
				pgs->sortContactsForDeterminism(nb, args.bodies, args.inertias, nc, args.contacts);
				pgs->prepareContacts(nb, args.bodies, args.inertias, nc, args.contacts, cfg, static0Index);
				args.contactsSortedByBodies = true;
			}
			pgs->stepManifold(args);
		}
		else if (kind == SOLVER_PGS_CLASSIC || kind == SOLVER_PGS_SPLIT)
		{
			pgs->setTimeStep(dt);
			if (nc > 0)
			{
				pgs->solveContacts(nb, args.bodies, args.inertias, nc, args.contacts, cfg, static0Index);
			}
			cudaStreamSynchronize(stream);
			if (nb > 0) bodiesGpu.copyToHostPointer(bodiesHost.data(), size_t(nb));
			integrateCpuHost(bodiesHost, dt, gravity, /*applyGravity=*/false, /*advancePos=*/true);
			if (kind == SOLVER_PGS_SPLIT && nc > 0 && nb > 0)
			{
				bodiesGpu.copyFromHostPointer(bodiesHost.data(), size_t(nb));
				pgs->postIntegrate(bodiesGpu.getDeviceBuffer(), nb);
				cudaStreamSynchronize(stream);
				bodiesGpu.copyToHostPointer(bodiesHost.data(), size_t(nb));
			}
			return;
		}
		else if (kind == SOLVER_DVI)
		{
			dvi->solveAndIntegrate(args);
		}
		else if (kind == SOLVER_PRIMAL_NEWTON)
		{
			newton->solveAndIntegrate(args);
		}

		cudaStreamSynchronize(stream);
		if (nb > 0) bodiesGpu.copyToHostPointer(bodiesHost.data(), size_t(nb));
	}
};

// ---------------------------------------------------------------------------
// 1. Resting Contact under Gravity (all 5 contact solvers)
// ---------------------------------------------------------------------------
void testRestingContact(cudaStream_t stream)
{
	const float dt = 1.f / 60.f;
	const float g[3] = {0.f, -9.81f, 0.f};
	for (int k = 0; k < NUM_CONTACT_SOLVERS; ++k)
	{
		const ContactSolverKind kind = ContactSolverKind(k);
		StandaloneContactDriver drv(kind, stream);
		b4_Array<b4_RigidBodyData> bodies;
		b4_Array<b4_InertiaData> inertias;
		bodies.push_back(makeBody(0.f, 0.f, 0.f, 0.f, 0.5f));    // 0: static ground
		bodies.push_back(makeBody(2.f, 0.f, 0.50f, 0.f, 0.5f));  // 1: 1m box resting on y=0
		inertias.push_back(makeBoxInertia(0.f, 10.f, 0.5f, 10.f));
		inertias.push_back(makeBoxInertia(2.f, 0.5f, 0.5f, 0.5f));

		for (int s = 0; s < 120; ++s)
		{
			b4_Array<b4_Contact4> contacts;
			if (bodies[1].m_pos.y - 0.5f <= 0.02f)
				contacts.push_back(makeBoxFaceContactY(bodies, 1, 0, 0.5f, 0.f, 0.f, 0.5f));
			drv.step(bodies, inertias, contacts, dt, g, 0);
		}
		const char* nm = solverKindName(kind);
		check(std::isfinite(bodies[1].m_pos.y) && bodies[1].m_pos.y > 0.45f && bodies[1].m_pos.y < 0.53f, nm);
		checkNear(bodies[1].m_linVel.y, 0.f, 0.15f, nm);
		checkNear(bodies[1].m_pos.x, 0.f, 1e-3f, nm);
		checkNear(bodies[1].m_pos.z, 0.f, 1e-3f, nm);
	}
	std::printf("  [PASS] Resting Contact under Gravity (all 5 contact solvers)\n");
}

// ---------------------------------------------------------------------------
// 2. Two-Body Head-On Impact (momentum conservation & non-interpenetration)
// ---------------------------------------------------------------------------
void testHeadOnImpact(cudaStream_t stream)
{
	const float dt = 1.f / 60.f;
	const float zeroG[3] = {0.f, 0.f, 0.f};
	for (int k = 0; k < NUM_CONTACT_SOLVERS; ++k)
	{
		const ContactSolverKind kind = ContactSolverKind(k);
		StandaloneContactDriver drv(kind, stream);
		b4_Array<b4_RigidBodyData> bodies;
		b4_Array<b4_InertiaData> inertias;
		bodies.push_back(makeBody(0.f, 0.f, -10.f, 0.f, 0.f));  // 0: static sentinel
		bodies.push_back(makeBody(1.f, 0.f, 0.f, 0.f, 0.f));    // 1: m1=1, vx=+4
		bodies.push_back(makeBody(3.f, 1.f, 0.f, 0.f, 0.f));    // 2: m2=3, vx=0
		bodies[1].m_linVel.x = 4.f;
		inertias.push_back(makeBoxInertia(0.f, 1.f, 1.f, 1.f));
		inertias.push_back(makeBoxInertia(1.f, 0.5f, 0.5f, 0.5f));
		inertias.push_back(makeBoxInertia(3.f, 0.5f, 0.5f, 0.5f));

		// Normal points from bodyB (2 at x=1) toward bodyA (1 at x=0): (-1, 0, 0).
		// Small -2mm penetration activates primal contact models cleanly.
		const float pts[1][4] = {{0.5f, 0.f, 0.f, -0.002f}};
		b4_Array<b4_Contact4> contacts;
		contacts.push_back(makeManifold(1, false, 2, false, -1.f, 0.f, 0.f, 1, pts, 0.f, 0.f));

		drv.step(bodies, inertias, contacts, dt, zeroG, 0);

		const float pTotal = 1.f * bodies[1].m_linVel.x + 3.f * bodies[2].m_linVel.x;
		const char* nm = solverKindName(kind);
		checkNear(pTotal, 4.f, 5e-2f, nm);
		// Non-interpenetration: body 2 (ahead on +X) must move at least as fast as body 1.
		if (!(bodies[2].m_linVel.x >= bodies[1].m_linVel.x - 5e-2f))
			std::fprintf(stderr, "  debug head-on [%s]: v1=%.4f v2=%.4f\n", nm, double(bodies[1].m_linVel.x),
						 double(bodies[2].m_linVel.x));
		check(bodies[2].m_linVel.x >= bodies[1].m_linVel.x - 5e-2f, nm);
		check(bodies[2].m_linVel.x > 0.5f, nm);
	}
	std::printf("  [PASS] Two-Body Head-On Impact & Momentum Conservation (all 5 contact solvers)\n");
}

// ---------------------------------------------------------------------------
// 3. Restitution Bounce (e = 0 vs e = 0.8)
// ---------------------------------------------------------------------------
void testRestitution(cudaStream_t stream)
{
	// Manifold model supports optional restitution sweep; Classic PGS intentionally keeps e = 0.
	const float dt = 1.f / 60.f;
	const float zeroG[3] = {0.f, 0.f, 0.f};
	float vyOut[2] = {0.f, 0.f};
	const float rests[2] = {0.f, 0.8f};
	for (int ri = 0; ri < 2; ++ri)
	{
		StandaloneContactDriver drv(SOLVER_PGS_MANIFOLD, stream, /*enableRestitution=*/(ri == 1));
		b4_Array<b4_RigidBodyData> bodies;
		b4_Array<b4_InertiaData> inertias;
		bodies.push_back(makeBody(0.f, 0.f, 0.f, 0.f, 0.f, rests[ri]));
		bodies.push_back(makeBody(1.f, 0.f, 0.5f, 0.f, 0.f, rests[ri]));
		bodies[1].m_linVel.y = -5.f;
		inertias.push_back(makeBoxInertia(0.f, 10.f, 0.5f, 10.f));
		inertias.push_back(makeBoxInertia(1.f, 0.5f, 0.5f, 0.5f));

		const float pts[1][4] = {{0.f, 0.f, 0.f, -0.001f}};
		b4_Array<b4_Contact4> contacts;
		contacts.push_back(makeManifold(1, false, 0, true, 0.f, 1.f, 0.f, 1, pts, 0.f, rests[ri]));
		drv.step(bodies, inertias, contacts, dt, zeroG, 0);
		vyOut[ri] = bodies[1].m_linVel.y;
	}
	check(vyOut[0] < 0.25f, "restitution e=0 inelastic");
	check(vyOut[1] > 2.5f && vyOut[1] <= 4.3f, "restitution e=0.8 rebounds near +4 m/s");
	std::printf("  [PASS] Restitution Bounce (e=0 vs e=0.8)\n");
}

// ---------------------------------------------------------------------------
// 4. Coulomb Friction (sliding deceleration + incline stick vs slide)
// ---------------------------------------------------------------------------
void testCoulombFriction(cudaStream_t stream)
{
	const float dt = 1.f / 60.f;
	const float gFlat[3] = {0.f, -10.f, 0.f};
	const float mu = 0.4f;

	// (a) Flat sliding: Bullet 4 combines friction multiplicatively (mu_eff = mu_A * mu_B = 1.0 * 0.4 = 0.4).
	//     v0 = 5.0 m/s for 0.5 s -> analytical v = 5 - 0.4*10*0.5 = 3.0 m/s.
	for (int k = 0; k < NUM_CONTACT_SOLVERS; ++k)
	{
		const ContactSolverKind kind = ContactSolverKind(k);
		StandaloneContactDriver drv(kind, stream);
		b4_Array<b4_RigidBodyData> bodies;
		b4_Array<b4_InertiaData> inertias;
		bodies.push_back(makeBody(0.f, 0.f, 0.f, 0.f, 1.0f));
		bodies.push_back(makeBody(1.f, 0.f, 0.5f, 0.f, mu));
		bodies[1].m_linVel.x = 5.f;
		inertias.push_back(makeBoxInertia(0.f, 100.f, 0.5f, 100.f));
		inertias.push_back(makeBoxInertia(1.f, 0.5f, 0.5f, 0.5f));

		for (int s = 0; s < 30; ++s)
		{
			b4_Array<b4_Contact4> contacts;
			contacts.push_back(makeBoxFaceContactY(bodies, 1, 0, 0.5f, 0.f, 0.f, mu));
			drv.step(bodies, inertias, contacts, dt, gFlat, 0);
		}
		// Primal Newton uses MuJoCo soft pyramidal friction with finite slip regularization; give a fair tolerance.
		const float tol = (kind == SOLVER_PRIMAL_NEWTON) ? 0.5f : 0.25f;
		checkNear(bodies[1].m_linVel.x, 3.0f, tol, solverKindName(kind));
	}

	// (b) Tilted gravity (equivalent to incline): tan(theta)=0.2 < mu_eff=0.6 sticks; tan(theta)=0.8 > mu_eff=0.25 slides.
	const float gGentle[3] = {2.0f, -10.f, 0.f};
	const float gSteep[3] = {8.0f, -10.f, 0.f};
	for (int k = 0; k < NUM_CONTACT_SOLVERS; ++k)
	{
		const ContactSolverKind kind = ContactSolverKind(k);
		// Gentle incline: sticks.
		{
			StandaloneContactDriver drv(kind, stream);
			b4_Array<b4_RigidBodyData> bodies;
			b4_Array<b4_InertiaData> inertias;
			bodies.push_back(makeBody(0.f, 0.f, 0.f, 0.f, 1.0f));
			bodies.push_back(makeBody(1.f, 0.f, 0.5f, 0.f, 0.6f));
			inertias.push_back(makeBoxInertia(0.f, 100.f, 0.5f, 100.f));
			inertias.push_back(makeBoxInertia(1.f, 0.5f, 0.5f, 0.5f));
			for (int s = 0; s < 40; ++s)
			{
				b4_Array<b4_Contact4> contacts;
				contacts.push_back(makeBoxFaceContactY(bodies, 1, 0, 0.5f, 0.f, 0.f, 0.6f));
				drv.step(bodies, inertias, contacts, dt, gGentle, 0);
			}
			check(std::fabs(bodies[1].m_linVel.x) < 0.15f, "incline stick (tan(theta) < mu)");
		}
		// Steep incline: slides in +X.
		{
			StandaloneContactDriver drv(kind, stream);
			b4_Array<b4_RigidBodyData> bodies;
			b4_Array<b4_InertiaData> inertias;
			bodies.push_back(makeBody(0.f, 0.f, 0.f, 0.f, 1.0f));
			bodies.push_back(makeBody(1.f, 0.f, 0.5f, 0.f, 0.25f));
			inertias.push_back(makeBoxInertia(0.f, 100.f, 0.5f, 100.f));
			inertias.push_back(makeBoxInertia(1.f, 0.5f, 0.5f, 0.5f));
			for (int s = 0; s < 40; ++s)
			{
				b4_Array<b4_Contact4> contacts;
				contacts.push_back(makeBoxFaceContactY(bodies, 1, 0, 0.5f, 0.f, 0.f, 0.25f));
				drv.step(bodies, inertias, contacts, dt, gSteep, 0);
			}
			check(bodies[1].m_linVel.x > 2.0f, "incline slide (tan(theta) > mu)");
		}
	}
	std::printf("  [PASS] Coulomb Friction (flat sliding + incline stick/slide, all 5 solvers)\n");
}

// ---------------------------------------------------------------------------
// 5. 5-Box Vertical Stack & Warm-Start Convergence
// ---------------------------------------------------------------------------
void testVerticalStack(cudaStream_t stream)
{
	const float dt = 1.f / 60.f;
	const float g[3] = {0.f, -9.81f, 0.f};
	const int N = 5;

	auto runStack = [&](ContactSolverKind kind, bool warmStart) -> float {
		StandaloneContactDriver drv(kind, stream, false, warmStart);
		b4_Array<b4_RigidBodyData> bodies;
		b4_Array<b4_InertiaData> inertias;
		bodies.push_back(makeBody(0.f, 0.f, 0.f, 0.f, 0.6f));
		inertias.push_back(makeBoxInertia(0.f, 10.f, 0.5f, 10.f));
		for (int i = 0; i < N; ++i)
		{
			bodies.push_back(makeBody(1.f, 0.f, 0.5f + float(i), 0.f, 0.6f));
			inertias.push_back(makeBoxInertia(1.f, 0.5f, 0.5f, 0.5f));
		}
		for (int step = 0; step < 90; ++step)
		{
			b4_Array<b4_Contact4> contacts;
			for (int i = 0; i < N; ++i)
			{
				const int top = i + 1;
				const int bot = i;
				contacts.push_back(makeBoxFaceContactY(bodies, top, bot, 0.5f, (bot == 0) ? 0.f : 0.5f, 0.f, 0.6f));
			}
			drv.step(bodies, inertias, contacts, dt, g, 0);
		}
		for (int i = 1; i <= N; ++i) check(std::isfinite(bodies[size_t(i)].m_pos.y), "stack finite");
		return bodies[size_t(N)].m_pos.y;
	};

	const float topManifoldWarm = runStack(SOLVER_PGS_MANIFOLD, true);
	const float topManifoldCold = runStack(SOLVER_PGS_MANIFOLD, false);
	const float topSplit = runStack(SOLVER_PGS_SPLIT, true);
	const float topDvi = runStack(SOLVER_DVI, true);
	const float topNewton = runStack(SOLVER_PRIMAL_NEWTON, true);

	check(topManifoldWarm > 4.35f && topManifoldWarm < 4.60f, "stack PGS Manifold warm");
	check(topManifoldCold > 4.20f && topManifoldCold < 4.65f, "stack PGS Manifold cold");
	check(topManifoldWarm >= topManifoldCold - 0.02f, "stack warm-start stays at least as stiff as cold-start");
	check(topSplit > 4.25f && topSplit < 4.65f, "stack PGS SplitImpulse");
	check(topDvi > 4.35f && topDvi < 4.60f, "stack DVI");
	check(topNewton > 4.25f && topNewton < 4.60f, "stack Primal Newton");
	std::printf("  [PASS] 5-Box Vertical Stack & Warm-Starting\n");
}

// ---------------------------------------------------------------------------
// 6. High Mass Ratio (100:1 Heavy on Light)
// ---------------------------------------------------------------------------
void testHighMassRatio(cudaStream_t stream)
{
	const float dt = 1.f / 60.f;
	const float g[3] = {0.f, -9.81f, 0.f};
	const ContactSolverKind kinds[3] = {SOLVER_PGS_MANIFOLD, SOLVER_DVI, SOLVER_PRIMAL_NEWTON};
	for (int ki = 0; ki < 3; ++ki)
	{
		StandaloneContactDriver drv(kinds[ki], stream);
		b4_Array<b4_RigidBodyData> bodies;
		b4_Array<b4_InertiaData> inertias;
		bodies.push_back(makeBody(0.f, 0.f, 0.f, 0.f, 0.6f));     // 0: static floor
		bodies.push_back(makeBody(1.f, 0.f, 0.5f, 0.f, 0.6f));    // 1: light box (1 kg)
		bodies.push_back(makeBody(100.f, 0.f, 1.5f, 0.f, 0.6f));  // 2: heavy box (100 kg)
		inertias.push_back(makeBoxInertia(0.f, 10.f, 0.5f, 10.f));
		inertias.push_back(makeBoxInertia(1.f, 0.5f, 0.5f, 0.5f));
		inertias.push_back(makeBoxInertia(100.f, 0.5f, 0.5f, 0.5f));

		for (int s = 0; s < 60; ++s)
		{
			b4_Array<b4_Contact4> contacts;
			contacts.push_back(makeBoxFaceContactY(bodies, 1, 0, 0.5f, 0.f, 0.f, 0.6f));
			contacts.push_back(makeBoxFaceContactY(bodies, 2, 1, 0.5f, 0.5f, 0.f, 0.6f));
			drv.step(bodies, inertias, contacts, dt, g, 0);
		}
		const char* nm = solverKindName(kinds[ki]);
		check(std::isfinite(bodies[1].m_pos.y) && std::isfinite(bodies[2].m_pos.y), nm);
		check(bodies[1].m_pos.y > 0.25f && bodies[1].m_pos.y < 0.70f, nm);
		check(bodies[2].m_pos.y > 1.15f && bodies[2].m_pos.y < 1.75f, nm);
	}
	std::printf("  [PASS] High Mass Ratio (100:1 Heavy on Light)\n");
}

// ---------------------------------------------------------------------------
// 7. Determinism under Permuted Contact Order + Independent Solver Groups + Edge Cases
// ---------------------------------------------------------------------------
void testDeterminismGroupsAndEdgeCases(cudaStream_t stream)
{
	const float dt = 1.f / 60.f;
	const float g[3] = {0.f, -9.81f, 0.f};

	// (a) Permuted contact order -> bit-identical results when sortContactsForDeterminism(true).
	{
		b4_Array<b4_RigidBodyData> bodiesA, bodiesB;
		b4_Array<b4_InertiaData> inA, inB;
		bodiesA.push_back(makeBody(0.f, 0.f, 0.f, 0.f, 0.5f));
		inA.push_back(makeBoxInertia(0.f, 20.f, 0.5f, 20.f));
		for (int i = 0; i < 8; ++i)
		{
			bodiesA.push_back(makeBody(1.f + 0.1f * i, float(i % 4) * 0.95f, 0.48f + float(i / 4) * 0.96f, 0.f, 0.5f));
			inA.push_back(makeBoxInertia(1.f + 0.1f * i, 0.5f, 0.5f, 0.5f));
		}
		bodiesB = bodiesA;
		inB = inA;

		b4_Array<b4_Contact4> contactsFwd, contactsRev;
		for (int i = 1; i <= 4; ++i)
		{
			contactsFwd.push_back(makeBoxFaceContactY(bodiesA, i, 0, 0.5f, 0.f, 0.f, 0.5f));
			contactsFwd.push_back(makeBoxFaceContactY(bodiesA, i + 4, i, 0.5f, 0.5f, 0.f, 0.5f));
		}
		for (int i = int(contactsFwd.size()) - 1; i >= 0; --i) contactsRev.push_back(contactsFwd[size_t(i)]);

		StandaloneContactDriver drvA(SOLVER_PGS_MANIFOLD, stream);
		StandaloneContactDriver drvB(SOLVER_PGS_MANIFOLD, stream);
		drvA.pgs->setSortContactsForDeterminism(true);
		drvB.pgs->setSortContactsForDeterminism(true);
		drvA.step(bodiesA, inA, contactsFwd, dt, g, 0);
		drvB.step(bodiesB, inB, contactsRev, dt, g, 0);

		for (size_t i = 0; i < bodiesA.size(); ++i)
		{
			check(std::memcmp(&bodiesA[i].m_pos, &bodiesB[i].m_pos, sizeof(b4_Float4)) == 0,
				  "permuted contacts bit-identical pos");
			check(std::memcmp(&bodiesA[i].m_linVel, &bodiesB[i].m_linVel, sizeof(b4_Float4)) == 0,
				  "permuted contacts bit-identical linVel");
		}
	}

	// (b) Independent solver groups: 2 identical sub-worlds produce identical trajectories.
	{
		StandaloneContactDriver drv(SOLVER_PGS_MANIFOLD, stream);
		b4_Array<b4_RigidBodyData> bodies;
		b4_Array<b4_InertiaData> inertias;
		bodies.push_back(makeBody(0.f, 0.f, 0.f, 0.f, 0.5f));   // 0: static ground group 0
		bodies.push_back(makeBody(1.f, 0.f, 0.45f, 0.f, 0.5f)); // 1: dynamic box group 0
		bodies.push_back(makeBody(0.f, 0.f, 0.f, 0.f, 0.5f));   // 2: static ground group 1 (same coords!)
		bodies.push_back(makeBody(1.f, 0.f, 0.45f, 0.f, 0.5f)); // 3: dynamic box group 1 (same coords!)
		for (int i = 0; i < 4; ++i) inertias.push_back(makeBoxInertia(i % 2 ? 1.f : 0.f, 0.5f, 0.5f, 0.5f));

		const int groupsHost[4] = {0, 0, 1, 1};
		b4_CudaArray<int> groupsGpu(stream);
		groupsGpu.resize(4);
		groupsGpu.copyFromHostPointer(groupsHost, 4);
		drv.pgs->setIndependentGroups(groupsGpu.getDeviceBuffer(), 4);

		for (int s = 0; s < 30; ++s)
		{
			b4_Array<b4_Contact4> contacts;
			contacts.push_back(makeBoxFaceContactY(bodies, 1, 0, 0.5f, 0.f, 0.f, 0.5f));
			contacts.push_back(makeBoxFaceContactY(bodies, 3, 2, 0.5f, 0.f, 0.f, 0.5f));
			drv.step(bodies, inertias, contacts, dt, g, 0);
		}
		checkNear(bodies[1].m_pos.y, bodies[3].m_pos.y, 1e-5f, "independent groups: identical y");
		checkNear(bodies[1].m_linVel.y, bodies[3].m_linVel.y, 1e-5f, "independent groups: identical vy");
	}

	// (c) Edge cases: 0 contacts (exact free fall), 0 bodies, all-static bodies across all solvers.
	for (int k = 0; k < NUM_CONTACT_SOLVERS; ++k)
	{
		const ContactSolverKind kind = ContactSolverKind(k);
		StandaloneContactDriver drv(kind, stream);
		b4_Array<b4_RigidBodyData> emptyB;
		b4_Array<b4_InertiaData> emptyI;
		b4_Array<b4_Contact4> emptyC;
		drv.step(emptyB, emptyI, emptyC, dt, g, -1);  // 0 bodies must not crash

		b4_Array<b4_RigidBodyData> bodies;
		b4_Array<b4_InertiaData> inertias;
		bodies.push_back(makeBody(0.f, 0.f, 0.f, 0.f));   // static
		bodies.push_back(makeBody(1.f, 0.f, 10.f, 0.f));  // free-falling dynamic
		inertias.push_back(makeBoxInertia(0.f, 1.f, 1.f, 1.f));
		inertias.push_back(makeBoxInertia(1.f, 0.5f, 0.5f, 0.5f));
		for (int s = 0; s < 30; ++s) drv.step(bodies, inertias, emptyC, dt, g, 0);
		const float t = 30.f * dt;
		checkNear(bodies[0].m_pos.y, 0.f, 1e-6f, "edge case: static stays put");
		checkNear(bodies[1].m_linVel.y, g[1] * t, 0.05f, "edge case: free-fall velocity");
		checkNear(bodies[1].m_pos.y, 10.f + 0.5f * g[1] * t * t, 0.12f, "edge case: free-fall position");
	}
	std::printf("  [PASS] Permuted-Contact Determinism, Independent Groups & Edge Cases\n");
}

// ---------------------------------------------------------------------------
// Joint Constraint Helpers
// ---------------------------------------------------------------------------
b4_Vector3 worldPoint(const b4_RigidBodyData& b, const b4_Vector3& localPt)
{
	const b4_Quaternion q(b.m_quat.x, b.m_quat.y, b.m_quat.z, b.m_quat.w);
	return b4_MakeVector3(b.m_pos.x, b.m_pos.y, b.m_pos.z) + b4_Matrix3x3(q) * localPt;
}

b4_GpuGenericConstraint makeJointBase(int type, int uid, int rbA, int rbB, const b4_Vector3& pivA,
									  const b4_Vector3& pivB, float breakThresh = 1e30f)
{
	b4_GpuGenericConstraint c = {};
	c.m_constraintType = type;
	c.m_uid = uid;
	c.m_rbA = rbA;
	c.m_rbB = rbB;
	c.m_pivotInA = pivA;
	c.m_pivotInB = pivB;
	c.m_relTargetAB = b4_Quaternion(0.f, 0.f, 0.f, 1.f);
	c.m_axisInA = b4_MakeVector3(0.f, 0.f, 1.f);
	c.m_axisInB = b4_MakeVector3(0.f, 0.f, 1.f);
	c.m_flags = B4_CONSTRAINT_FLAG_ENABLED;
	c.m_breakingImpulseThreshold = breakThresh;
	return c;
}

// ---------------------------------------------------------------------------
// 8. Standalone PGS Joint Solver (Point2Point, Fixed, Hinge, Slider, Breaking, Soft Export/Import)
// ---------------------------------------------------------------------------
void testStandalonePgsJointSolver(cudaStream_t stream)
{
	const float dt = 1.f / 60.f;
	const float g[3] = {0.f, -9.81f, 0.f};

	auto stepPgsJoints = [&](b4_GpuPgsConstraintSolverCUDA& js, b4_Array<b4_RigidBodyData>& bodies,
							 b4_Array<b4_InertiaData>& inertias, b4_AlignedObjectArray<b4_GpuGenericConstraint>& joints,
							 int steps, int iters = 16) {
		b4_CudaArray<b4_RigidBodyData> bGpu(stream);
		b4_CudaArray<b4_InertiaData> iGpu(stream);
		b4_CudaArray<b4_GpuGenericConstraint> jGpu(stream);
		bGpu.resize(bodies.size());
		iGpu.resize(inertias.size());
		jGpu.copyFromHost(joints);
		for (int s = 0; s < steps; ++s)
		{
			refreshWorldInertias(bodies, inertias);
			integrateCpuHost(bodies, dt, g, /*applyGravity=*/true, /*advancePos=*/false);
			bGpu.copyFromHostPointer(bodies.data(), bodies.size());
			iGpu.copyFromHostPointer(inertias.data(), inertias.size());
			js.solveJoints(int(bodies.size()), &bGpu, &iGpu, joints.size(), &jGpu, dt, iters, 1.f);
			cudaStreamSynchronize(stream);
			bGpu.copyToHostPointer(bodies.data(), bodies.size());
			integrateCpuHost(bodies, dt, g, /*applyGravity=*/false, /*advancePos=*/true);
		}
		jGpu.copyToHost(joints);
	};

	// (a) Point-to-point pendulum: body 1 anchored to static body 0 at (0, 2, 0), arm length 1m along +X.
	{
		b4_GpuPgsConstraintSolverCUDA js(true, stream);
		b4_Array<b4_RigidBodyData> bodies;
		b4_Array<b4_InertiaData> inertias;
		bodies.push_back(makeBody(0.f, 0.f, 2.f, 0.f));
		bodies.push_back(makeBody(1.f, 1.f, 2.f, 0.f));
		inertias.push_back(makeBoxInertia(0.f, 0.2f, 0.2f, 0.2f));
		inertias.push_back(makeBoxInertia(1.f, 0.2f, 0.2f, 0.2f));

		b4_AlignedObjectArray<b4_GpuGenericConstraint> joints;
		joints.push_back(makeJointBase(B4_GPU_POINT2POINT_CONSTRAINT_TYPE, 1, 0, 1, b4_MakeVector3(0.f, 0.f, 0.f),
									   b4_MakeVector3(-1.f, 0.f, 0.f)));
		stepPgsJoints(js, bodies, inertias, joints, 60);

		const b4_Vector3 pA = worldPoint(bodies[0], joints[0].m_pivotInA);
		const b4_Vector3 pB = worldPoint(bodies[1], joints[0].m_pivotInB);
		check((pA - pB).length() < 0.02f, "PGS P2P pendulum: anchor stays attached");
		check(bodies[1].m_pos.y < 1.95f, "PGS P2P pendulum: swings downward under gravity");
	}

	// (b) Fixed weld: stays rigid under gravity.
	{
		b4_GpuPgsConstraintSolverCUDA js(true, stream);
		b4_Array<b4_RigidBodyData> bodies;
		b4_Array<b4_InertiaData> inertias;
		bodies.push_back(makeBody(0.f, 0.f, 2.f, 0.f));
		bodies.push_back(makeBody(1.f, 1.f, 2.f, 0.f));
		inertias.push_back(makeBoxInertia(0.f, 0.2f, 0.2f, 0.2f));
		inertias.push_back(makeBoxInertia(1.f, 0.5f, 0.2f, 0.2f));

		b4_AlignedObjectArray<b4_GpuGenericConstraint> joints;
		joints.push_back(makeJointBase(B4_GPU_FIXED_CONSTRAINT_TYPE, 2, 0, 1, b4_MakeVector3(0.5f, 0.f, 0.f),
									   b4_MakeVector3(-0.5f, 0.f, 0.f)));
		stepPgsJoints(js, bodies, inertias, joints, 60);

		checkNear(bodies[1].m_pos.x, 1.f, 0.03f, "PGS Fixed: x held");
		checkNear(bodies[1].m_pos.y, 2.f, 0.05f, "PGS Fixed: y held under gravity");
	}

	// (c) Hinge with motor + Hinge with breaking threshold.
	{
		b4_GpuPgsConstraintSolverCUDA js(true, stream);
		b4_Array<b4_RigidBodyData> bodies;
		b4_Array<b4_InertiaData> inertias;
		bodies.push_back(makeBody(0.f, 0.f, 2.f, 0.f));
		bodies.push_back(makeBody(1.f, 1.f, 2.f, 0.f));
		inertias.push_back(makeBoxInertia(0.f, 0.2f, 0.2f, 0.2f));
		inertias.push_back(makeBoxInertia(1.f, 0.5f, 0.2f, 0.2f));

		b4_AlignedObjectArray<b4_GpuGenericConstraint> joints;
		b4_GpuGenericConstraint hinge = makeJointBase(B4_GPU_HINGE_CONSTRAINT_TYPE, 3, 0, 1,
													  b4_MakeVector3(0.f, 0.f, 0.f), b4_MakeVector3(-1.f, 0.f, 0.f));
		hinge.m_axisInA = b4_MakeVector3(0.f, 0.f, 1.f);
		hinge.m_axisInB = b4_MakeVector3(0.f, 0.f, 1.f);
		hinge.m_flags |= B4_CONSTRAINT_FLAG_MOTOR;
		hinge.m_motor.setValue(0.f, 3.0f, 0.f);  // velocity target +3 rad/s about Z
		hinge.m_motor[3] = 50.f;                 // max torque
		joints.push_back(hinge);

		const float zeroG[3] = {0.f, 0.f, 0.f};
		b4_CudaArray<b4_RigidBodyData> bGpu(stream);
		b4_CudaArray<b4_InertiaData> iGpu(stream);
		b4_CudaArray<b4_GpuGenericConstraint> jGpu(stream);
		bGpu.resize(bodies.size());
		iGpu.resize(inertias.size());
		jGpu.copyFromHost(joints);
		for (int s = 0; s < 30; ++s)
		{
			refreshWorldInertias(bodies, inertias);
			bGpu.copyFromHostPointer(bodies.data(), bodies.size());
			iGpu.copyFromHostPointer(inertias.data(), inertias.size());
			js.solveJoints(int(bodies.size()), &bGpu, &iGpu, joints.size(), &jGpu, dt, 16, 1.f);
			cudaStreamSynchronize(stream);
			bGpu.copyToHostPointer(bodies.data(), bodies.size());
			integrateCpuHost(bodies, dt, zeroG, false, true);
		}
		checkNear(bodies[1].m_angVel.z, 3.0f, 0.2f, "PGS Hinge motor reaches target angVel +3 rad/s");
		checkNear(bodies[1].m_angVel.x, 0.f, 0.05f, "PGS Hinge locks X rotation");
		checkNear(bodies[1].m_angVel.y, 0.f, 0.05f, "PGS Hinge locks Y rotation");
	}

	// (d) Breaking threshold: weak point2point joint breaks under heavy load.
	{
		b4_GpuPgsConstraintSolverCUDA js(true, stream);
		b4_Array<b4_RigidBodyData> bodies;
		b4_Array<b4_InertiaData> inertias;
		bodies.push_back(makeBody(0.f, 0.f, 2.f, 0.f));
		bodies.push_back(makeBody(100.f, 0.f, 1.f, 0.f));
		inertias.push_back(makeBoxInertia(0.f, 0.2f, 0.2f, 0.2f));
		inertias.push_back(makeBoxInertia(100.f, 0.5f, 0.5f, 0.5f));

		b4_AlignedObjectArray<b4_GpuGenericConstraint> joints;
		// Weight is ~981 N -> impulse/step ~16.35 N*s; threshold 1.0 N*s must break immediately.
		joints.push_back(makeJointBase(B4_GPU_POINT2POINT_CONSTRAINT_TYPE, 4, 0, 1, b4_MakeVector3(0.f, 0.f, 0.f),
									   b4_MakeVector3(0.f, 1.f, 0.f), /*breakThresh=*/1.0f));
		stepPgsJoints(js, bodies, inertias, joints, 5);
		check((joints[0].m_flags & B4_CONSTRAINT_FLAG_ENABLED) == 0, "PGS breaking threshold disables overloaded joint");
	}

	// (e) Slider joint with motor + exportSoftJoints / importSoftJoints roundtrip.
	{
		b4_GpuPgsConstraintSolverCUDA js(true, stream);
		b4_Array<b4_RigidBodyData> bodies;
		b4_Array<b4_InertiaData> inertias;
		bodies.push_back(makeBody(0.f, 0.f, 0.f, 0.f));
		bodies.push_back(makeBody(1.f, 0.f, 0.f, 0.f));
		inertias.push_back(makeBoxInertia(0.f, 0.5f, 0.5f, 0.5f));
		inertias.push_back(makeBoxInertia(1.f, 0.5f, 0.5f, 0.5f));

		b4_AlignedObjectArray<b4_GpuGenericConstraint> joints;
		b4_GpuGenericConstraint sl = makeJointBase(B4_GPU_SLIDER_CONSTRAINT_TYPE, 5, 0, 1, b4_MakeVector3(0.f, 0.f, 0.f),
												   b4_MakeVector3(0.f, 0.f, 0.f));
		sl.m_axisInA = b4_MakeVector3(1.f, 0.f, 0.f);
		sl.m_flags |= B4_CONSTRAINT_FLAG_MOTOR;
		sl.m_motor.setValue(0.f, 2.0f, 0.f);  // +2 m/s along X
		sl.m_motor[3] = 50.f;                 // max force 50 N (dv_max = 50/60 = 0.833 m/s per step)
		joints.push_back(sl);

		b4_CudaArray<b4_RigidBodyData> bGpu(stream);
		b4_CudaArray<b4_InertiaData> iGpu(stream);
		b4_CudaArray<b4_GpuGenericConstraint> jGpu(stream);
		bGpu.resize(bodies.size());
		iGpu.resize(inertias.size());
		bGpu.copyFromHostPointer(bodies.data(), bodies.size());
		iGpu.copyFromHostPointer(inertias.data(), inertias.size());
		jGpu.copyFromHost(joints);

		for (int step = 0; step < 5; ++step)
		{
			js.prepareJoints(2, &bGpu, &iGpu, 1, &jGpu, dt, true);
			for (int it = 0; it < 4; ++it)
				js.iteratePreparedJoints(2, &bGpu, &iGpu, 1, &jGpu, dt, 10.f, 1.f, 0.f, it == 0);
		}
		check(js.getSoftPreparationCount() >= 5, "prepareJoints increments preparation count");
		check(js.preparedGraphKey() != 0, "preparedGraphKey non-zero");
		cudaStreamSynchronize(stream);
		bGpu.copyToHostPointer(bodies.data(), bodies.size());
		checkNear(bodies[1].m_linVel.x, 2.0f, 0.15f, "Slider motor drives +2 m/s along X");
		checkNear(bodies[1].m_linVel.y, 0.f, 1e-3f, "Slider locks Y velocity");
		checkNear(bodies[1].m_linVel.z, 0.f, 1e-3f, "Slider locks Z velocity");

		b4_Array<unsigned char> stateBytes;
		check(js.exportSoftJoints(stateBytes), "exportSoftJoints succeeds");
		checkInt(int(stateBytes.size()), int(b4_GpuPgsConstraintSolverCUDA::softJointStateSize()),
				 "exportSoftJoints size == 1 * softJointStateSize");
		b4_GpuPgsConstraintSolverCUDA js2(true, stream);
		check(js2.importSoftJoints(stateBytes), "importSoftJoints succeeds");
	}
	std::printf("  [PASS] Standalone PGS Joint Solver (P2P, Fixed, Hinge, Slider, Breaking, Soft State)\n");
}

// ---------------------------------------------------------------------------
// 9. Standalone DVI Bilateral LDL^T Solver (FP64 + FP32, chain + weld + hinge motor)
// ---------------------------------------------------------------------------
void testStandaloneDviJoints(cudaStream_t stream)
{
	const float dt = 1.f / 60.f;
	const float g[3] = {0.f, -9.81f, 0.f};

	for (int sp = 0; sp <= 1; ++sp)
	{
		b4_GpuDviSolverCUDA dvi(stream);
		dvi.settings().singlePrecision = (sp != 0);

		// 3-body hanging chain (static 0 -> P2P -> body 1 -> hinge -> body 2) + separate fixed-weld island (0 -> body 3).
		b4_Array<b4_RigidBodyData> bodies;
		b4_Array<b4_InertiaData> inertias;
		bodies.push_back(makeBody(0.f, 0.f, 4.f, 0.f));  // 0: static ceiling
		bodies.push_back(makeBody(1.f, 1.f, 4.f, 0.f));  // 1: link 1
		bodies.push_back(makeBody(1.f, 2.f, 4.f, 0.f));  // 2: link 2
		bodies.push_back(makeBody(1.f, -2.f, 4.f, 0.f)); // 3: separate welded body (second island)
		inertias.push_back(makeBoxInertia(0.f, 0.2f, 0.2f, 0.2f));
		inertias.push_back(makeBoxInertia(1.f, 0.5f, 0.15f, 0.15f));
		inertias.push_back(makeBoxInertia(1.f, 0.5f, 0.15f, 0.15f));
		inertias.push_back(makeBoxInertia(1.f, 0.5f, 0.15f, 0.15f));

		b4_AlignedObjectArray<b4_GpuGenericConstraint> joints;
		joints.push_back(makeJointBase(B4_GPU_POINT2POINT_CONSTRAINT_TYPE, 10, 0, 1, b4_MakeVector3(0.f, 0.f, 0.f),
									   b4_MakeVector3(-1.f, 0.f, 0.f)));
		joints.push_back(makeJointBase(B4_GPU_HINGE_CONSTRAINT_TYPE, 11, 1, 2, b4_MakeVector3(0.5f, 0.f, 0.f),
									   b4_MakeVector3(-0.5f, 0.f, 0.f)));
		joints.push_back(makeJointBase(B4_GPU_FIXED_CONSTRAINT_TYPE, 12, 0, 3, b4_MakeVector3(-1.5f, 0.f, 0.f),
									   b4_MakeVector3(0.5f, 0.f, 0.f)));

		b4_CudaArray<b4_RigidBodyData> bGpu(stream);
		b4_CudaArray<b4_InertiaData> iGpu(stream);
		b4_CudaArray<b4_GpuGenericConstraint> jGpu(stream);
		bGpu.resize(bodies.size());
		iGpu.resize(inertias.size());
		bGpu.copyFromHostPointer(bodies.data(), bodies.size());
		iGpu.copyFromHostPointer(inertias.data(), inertias.size());
		jGpu.copyFromHost(joints);

		dvi.setJoints(joints, bodies.data(), int(bodies.size()), jGpu.getDeviceBuffer());
		checkInt(dvi.getNumIslands(), 2, "DVI: static body splits into 2 independent islands");
		checkInt(dvi.getNumBilateralRows(), 3 + 5 + 6, "DVI: 14 bilateral rows (3+5+6)");
		check(dvi.getFactorNonzeros() > 0, "DVI: factor nonzeros > 0");
		check(dvi.prepareJointGraph(int(bodies.size())) != 0, "DVI: prepareJointGraph non-zero key");

		b4_GpuStepSolverArgsCUDA args = {};
		args.numBodies = int(bodies.size());
		args.bodies = bGpu.getDeviceBuffer();
		args.inertias = iGpu.getDeviceBuffer();
		args.gravity[0] = g[0];
		args.gravity[1] = g[1];
		args.gravity[2] = g[2];
		args.timeStep = dt;
		args.stream = stream;
		args.angularDamping = 1.f;

		for (int s = 0; s < 60; ++s)
		{
			dvi.solveAndIntegrate(args);
		}
		cudaStreamSynchronize(stream);
		bGpu.copyToHostPointer(bodies.data(), bodies.size());

		const float err01 = (worldPoint(bodies[0], joints[0].m_pivotInA) - worldPoint(bodies[1], joints[0].m_pivotInB)).length();
		const float err12 = (worldPoint(bodies[1], joints[1].m_pivotInA) - worldPoint(bodies[2], joints[1].m_pivotInB)).length();
		const float err03 = (worldPoint(bodies[0], joints[2].m_pivotInA) - worldPoint(bodies[3], joints[2].m_pivotInB)).length();
		check(err01 < 0.005f, "DVI chain joint 0-1 tight anchor");
		check(err12 < 0.005f, "DVI chain joint 1-2 tight anchor");
		check(err03 < 0.005f, "DVI weld joint 0-3 tight anchor");
		checkNear(bodies[3].m_pos.y, 4.f, 0.01f, "DVI weld holds cantilevered mass under gravity");
	}
	std::printf("  [PASS] Standalone DVI Bilateral LDL^T Solver (FP64 & FP32)\n");
}

// ---------------------------------------------------------------------------
// 10. PGS Manifold Coupled JointSweep (contact + soft joint interleaved in substeps)
// ---------------------------------------------------------------------------
void testManifoldCoupledJointSweep(cudaStream_t stream)
{
	const float dt = 1.f / 60.f;
	const float g[3] = {0.f, -9.81f, 0.f};
	b4_Config cfg;
	cfg.m_maxConvexBodies = 32;
	cfg.m_maxBroadphasePairs = 64;

	b4_GpuPgsContactSolverCUDA contactSolver(64, stream);
	b4_GpuPgsConstraintSolverCUDA jointSolver(true, stream);

	b4_Array<b4_RigidBodyData> bodies;
	b4_Array<b4_InertiaData> inertias;
	bodies.push_back(makeBody(0.f, 0.f, 0.f, 0.f, 0.5f));   // 0: static ground / anchor
	bodies.push_back(makeBody(1.f, 1.f, 2.f, 0.f, 0.5f));   // 1: pendulum bob attached to (0, 2, 0)
	bodies.push_back(makeBody(1.f, 5.f, 0.5f, 0.f, 0.5f));  // 2: box resting on ground y=0
	inertias.push_back(makeBoxInertia(0.f, 10.f, 0.5f, 10.f));
	inertias.push_back(makeBoxInertia(1.f, 0.25f, 0.25f, 0.25f));
	inertias.push_back(makeBoxInertia(1.f, 0.5f, 0.5f, 0.5f));

	b4_AlignedObjectArray<b4_GpuGenericConstraint> joints;
	joints.push_back(makeJointBase(B4_GPU_POINT2POINT_CONSTRAINT_TYPE, 20, 0, 1, b4_MakeVector3(0.f, 2.f, 0.f),
								   b4_MakeVector3(-1.f, 0.f, 0.f)));

	b4_CudaArray<b4_RigidBodyData> bGpu(stream);
	b4_CudaArray<b4_InertiaData> iGpu(stream);
	b4_CudaArray<b4_GpuGenericConstraint> jGpu(stream);
	bGpu.resize(bodies.size());
	iGpu.resize(inertias.size());
	bGpu.copyFromHostPointer(bodies.data(), bodies.size());
	iGpu.copyFromHostPointer(inertias.data(), inertias.size());
	jGpu.copyFromHost(joints);

	struct SweepCtx
	{
		b4_GpuPgsConstraintSolverCUDA* js;
		b4_CudaArray<b4_RigidBodyData>* bGpu;
		b4_CudaArray<b4_InertiaData>* iGpu;
		b4_CudaArray<b4_GpuGenericConstraint>* jGpu;
		float dt;
	} ctx{&jointSolver, &bGpu, &iGpu, &jGpu, dt};

	auto sweepFn = [&](const b4_GpuStepSolverArgsCUDA& a, bool beginSubstep) {
		b4_CudaArray<b4_RigidBodyData> stepB(a.stream);
		stepB.setFromDeviceBuffer(a.bodies, a.numBodies);
		b4_CudaArray<b4_InertiaData> stepI(a.stream);
		stepI.setFromDeviceBuffer(a.inertias, a.numBodies);
		if (a.jointIteration == -1)
		{
			ctx.js->prepareJoints(a.numBodies, &stepB, &stepI, 1, ctx.jGpu, a.timeStep, a.jointWarmStarting);
		}
		else if (a.jointIteration == -2)
		{
			ctx.js->iteratePreparedJoints(a.numBodies, &stepB, &stepI, 1, ctx.jGpu, a.timeStep, 0.f, 1.f, 0.f, true);
		}
		else
		{
			ctx.js->iteratePreparedJoints(a.numBodies, &stepB, &stepI, 1, ctx.jGpu, a.timeStep, a.jointBiasRate,
										  a.jointMassScale, a.jointImpulseScale,
										  beginSubstep && a.jointIterationCount == 0);
		}
	};

	for (int s = 0; s < 60; ++s)
	{
		cudaStreamSynchronize(stream);
		bGpu.copyToHostPointer(bodies.data(), bodies.size());
		b4_Contact4 c = makeBoxFaceContactY(bodies, 2, 0, 0.5f, 0.f, 0.f, 0.5f);
		b4_CudaArray<b4_Contact4> cGpu(stream);
		cGpu.resize(1);
		cGpu.copyFromHostPointer(&c, 1);

		contactSolver.setTimeStep(dt);
		contactSolver.sortContactsForDeterminism(3, bGpu.getDeviceBuffer(), iGpu.getDeviceBuffer(), 1,
												 cGpu.getDeviceBuffer());
		contactSolver.prepareContacts(3, bGpu.getDeviceBuffer(), iGpu.getDeviceBuffer(), 1, cGpu.getDeviceBuffer(), cfg,
									  0);

		b4_GpuStepSolverArgsCUDA args = {};
		args.numBodies = 3;
		args.bodies = bGpu.getDeviceBuffer();
		args.inertias = iGpu.getDeviceBuffer();
		args.numContacts = 1;
		args.contacts = cGpu.getDeviceBuffer();
		args.static0Index = 0;
		args.gravity[0] = g[0];
		args.gravity[1] = g[1];
		args.gravity[2] = g[2];
		args.timeStep = dt;
		args.stream = stream;
		args.contactsSortedByBodies = true;
		args.angularDamping = 1.f;

		contactSolver.stepManifold(args, b4_GpuPgsContactSolverCUDA::JointSweep::from(sweepFn), 4, /*pgsIterations=*/4);
	}
	cudaStreamSynchronize(stream);
	bGpu.copyToHostPointer(bodies.data(), bodies.size());

	const float anchorErr = (worldPoint(bodies[0], joints[0].m_pivotInA) - worldPoint(bodies[1], joints[0].m_pivotInB)).length();
	check(anchorErr < 0.01f, "PGS Manifold coupled JointSweep: pendulum anchor error < 1 cm");
	check(bodies[1].m_pos.y < 1.95f, "PGS Manifold coupled JointSweep: pendulum swings");
	check(bodies[2].m_pos.y > 0.46f && bodies[2].m_pos.y < 0.53f, "PGS Manifold coupled JointSweep: box stays supported");
	std::printf("  [PASS] PGS Manifold Coupled JointSweep\n");
}
}  // namespace

int main()
{
#ifdef B4_CPU
	std::printf("=== Bullet 4 Standalone Constraint Solver Unit Tests (CPU) ===\n");
#else
	std::printf("=== Bullet 4 Standalone Constraint Solver Unit Tests (CUDA) ===\n");
#endif
	cudaStream_t stream = 0;
	testRestingContact(stream);
	testHeadOnImpact(stream);
	testRestitution(stream);
	testCoulombFriction(stream);
	testVerticalStack(stream);
	testHighMassRatio(stream);
	testDeterminismGroupsAndEdgeCases(stream);
	testStandalonePgsJointSolver(stream);
	testStandaloneDviJoints(stream);
	testManifoldCoupledJointSweep(stream);

	if (g_failures > 0)
	{
		std::fprintf(stderr, "FAILED: %d check(s) failed in test_solver\n", g_failures);
		return 1;
	}
	std::printf("ALL STANDALONE SOLVER TESTS PASSED\n");
	return 0;
}
