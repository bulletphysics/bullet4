// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
Hello world for the Metamorphysics rigid body pipeline.

Builds the same scene as the ExampleBrowser's "OpenCL (experimental) > Box-Box"
example - a ground plane and a num_x * num_y * num_z stack of dynamic boxes -
steps the simulation on the GPU and prints the box positions. No rendering.

The pieces, in the order they are wired up:

  b4_GpuNarrowPhaseCUDA        owns collision shapes and rigid body state on the GPU
  b4_GpuSapBroadphaseCUDA      GPU sweep-and-prune, produces overlapping pairs
  b4_GpuRigidBodyPipelineCUDA  drives a step: AABBs -> broadphase -> narrowphase
                              -> contact solver -> integrate (the PGS
                              manifold model by default, which does both)

Usage: HelloWorldCUDA [num_x [num_y [num_z]]] [options]
       --steps N        number of simulation steps (default 300)
       --print-every N  print every N steps (default 30)
       --print-all      print every box instead of a sample plus statistics
       --profile        time each stage/kernel and print the zone hierarchy at the end
       --profile-tables --profile, plus the flat end-to-end and per-zone tables
       --no-determinism-sort  skip the contact sort the solver does to make its
                              result independent of narrowphase emission order
       --solver pgs|dvi           solver (default pgs)
*/
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <algorithm>
#include <chrono>
#include <vector>

#include "bullet4/parallel/cuda_array.h"
#include "bullet4/broadphase/gpu_sap_broadphase_cuda.h"
#include "bullet4/narrowphase/convex_hull_contact_cuda.h"
#include "bullet4/narrowphase/kernels/sat_clip_hull_contacts_cuda.h"
#include "bullet4/rigidbody/gpu_narrow_phase_cuda.h"
#include "bullet4/rigidbody/gpu_rigid_body_pipeline_cuda.h"
#include "bullet4/rigidbody/gpu_pgs_contact_solver_cuda.h"
#include "bullet4/rigidbody/gpu_dvi_solver_cuda.h"

#include "bullet4/collision/narrow_phase/config.h"
#include "bullet4/collision/narrow_phase/shared/rigid_body_data.h"

#include "bullet4/rigidbody/solver_cuda.h"

#include "profile_zones.h"

namespace
{
//	The unit cube the Box-Box example uses for both the ground and the boxes
//	(examples/OpenGLWindow/ShapeData.h's cube_vertices, corners at +/-1). The
//	renderer's copy repeats corners per face for normals and texture
//	coordinates; only the 8 distinct corners matter to the collision shape,
//	since registerConvexHullShape builds the convex hull of whatever it is given.
const float g_unitCube[8][4] = {
	{-1, -1, -1, 0}, {1, -1, -1, 0}, {1, 1, -1, 0}, {-1, 1, -1, 0},
	{-1, -1, 1, 0}, {1, -1, 1, 0}, {1, 1, 1, 0}, {-1, 1, 1, 0},
};

//	Registers a box collision shape: the unit cube scaled uniformly.
//
//	Boxes are registered as convex hulls rather than as a dedicated box shape
//	because the GPU narrowphase's convex path is convex-convex SAT. The ground is
//	a box too, not a plane: registerPlaneShape works (primitiveContactsKernel
//	handles plane-vs-convex), but the Box-Box example uses a 400-unit static box
//	sunk so its top face lies at y == 0, and this reproduces that scene.
int registerBoxShape(b4_GpuNarrowPhaseCUDA& narrowphase, float halfExtent)
{
	const float scaling[4] = {halfExtent, halfExtent, halfExtent, 1.f};
	return narrowphase.registerConvexHullShape(&g_unitCube[0][0], 4 * sizeof(float), 8, scaling);
}

struct Options
{
	int numX = 30;
	int numY = 30;
	int numZ = 30;
	int numSteps = 300;
	int printEvery = 30;
	bool printAll = false;
	bool profile = false;
	bool profileTables = false;
	bool determinismSort = true;
	b4_BatchingModeCUDA batchingMode = B4_BATCHING_PARALLEL;
	b4_SolverTypeCUDA solver = B4_SOLVER_PGS;
};

///	Maps a --batching argument to the enum. Returns false for an unknown name.
bool parseBatchingMode(const char* name, b4_BatchingModeCUDA& out)
{
	if (!std::strcmp(name, "parallel")) { out = B4_BATCHING_PARALLEL; return true; }
	if (!std::strcmp(name, "serial")) { out = B4_BATCHING_SERIAL_PORT; return true; }
	if (!std::strcmp(name, "legacy")) { out = B4_BATCHING_LEGACY_RACY; return true; }
	return false;
}

const char* batchingModeName(b4_BatchingModeCUDA mode)
{
	switch (mode)
	{
		case B4_BATCHING_PARALLEL: return "parallel (CreateBatchesFast)";
		case B4_BATCHING_SERIAL_PORT: return "serial (Bullet's CreateBatchesNew)";
		case B4_BATCHING_LEGACY_RACY: return "legacy (Bullet's CreateBatches - racy and lossy)";
	}
	return "?";
}


//	Drain callback for the profiler: the pipeline runs on the default stream.
//	(not while work is captured into a CUDA graph: a wait there would break the capture)
void drainCuda()
{
	if (!b4_CapturingRef())
		cudaStreamSynchronize(0);
}

void usage(const char* argv0);

bool parseArgs(int argc, char** argv, Options& opt)
{
	int positional = 0;
	for (int i = 1; i < argc; i++)
	{
		const char* a = argv[i];
		if (!std::strcmp(a, "--help") || !std::strcmp(a, "-h"))
		{
			usage(argv[0]);
			std::exit(0);
		}

		if (!std::strcmp(a, "--print-all"))
		{
			opt.printAll = true;
			continue;
		}
		if (!std::strcmp(a, "--profile"))
		{
			opt.profile = true;
			continue;
		}
		if (!std::strcmp(a, "--profile-tables"))
		{
			opt.profile = opt.profileTables = true;
			continue;
		}
		if (!std::strcmp(a, "--no-determinism-sort"))
		{
			opt.determinismSort = false;
			continue;
		}
		if (!std::strcmp(a, "--solver") && i + 1 < argc)
		{
			const char* name = argv[++i];
			if (!std::strcmp(name, "pgs"))
				opt.solver = B4_SOLVER_PGS;
			else if (!std::strcmp(name, "dvi"))
				opt.solver = B4_SOLVER_DVI;
			else
			{
				std::fprintf(stderr, "--solver must be pgs or dvi\n");
				return false;
			}
			continue;
		}
		if (!std::strcmp(a, "--batching") && i + 1 < argc)
		{
			if (!parseBatchingMode(argv[++i], opt.batchingMode))
			{
				std::fprintf(stderr, "--batching must be parallel, serial or legacy\n");
				return false;
			}
			continue;
		}
		if ((!std::strcmp(a, "--steps") || !std::strcmp(a, "--print-every")) && i + 1 < argc)
		{
			const int value = std::atoi(argv[++i]);
			if (value <= 0)
			{
				std::fprintf(stderr, "%s needs a positive value\n", a);
				return false;
			}
			(!std::strcmp(a, "--steps") ? opt.numSteps : opt.printEvery) = value;
			continue;
		}
		if (a[0] == '-')
		{
			std::fprintf(stderr, "unknown option: %s\n", a);
			return false;
		}

		//	Positional: num_x, then num_y, then num_z. Omitted ones keep their default.
		const int value = std::atoi(a);
		if (value <= 0)
		{
			std::fprintf(stderr, "grid size must be positive: %s\n", a);
			return false;
		}
		switch (positional++)
		{
			case 0: opt.numX = value; break;
			case 1: opt.numY = value; break;
			case 2: opt.numZ = value; break;
			default:
				std::fprintf(stderr, "too many positional arguments\n");
				return false;
		}
	}
	return true;
}

void usage(const char* argv0)
{
	std::printf(
		"Usage: %s [num_x [num_y [num_z]]] [options]\n"
		"\n"
		"  num_x num_y num_z  size of the box grid (default 30 30 30)\n"
		"  --steps N          number of simulation steps (default 300)\n"
		"  --print-every N    print every N steps (default 30)\n"
		"  --print-all        print every box; the default prints a sample plus\n"
		"                     min/max/mean height, which is more readable for\n"
		"                     large grids\n"
		"  --profile          time each pipeline stage and kernel, and print the\n"
		"                     zone hierarchy at the end. Adds a GPU sync around\n"
		"                     every stage, so the reported step time goes up\n"
		"  --profile-tables   --profile, plus the flat end-to-end and per-zone\n"
		"                     tables\n"
		"  --solver S         pgs (default) or dvi (sparse direct\n"
		"                     joints and projected friction-cone Jacobi)\n"
		"  --batching MODE    which constraint-batching kernel to use:\n"
		"                       parallel  the parallel replacement (default)\n"
		"                       serial    Bullet's CreateBatchesNew, one thread\n"
		"                                 per work group\n"
		"                       legacy    Bullet's CreateBatches, which drops and\n"
		"                                 duplicates constraints; for comparison only\n"
		"  --no-determinism-sort\n"
		"                     skip the contact sort the solver does to make its\n"
		"                     result independent of the order the narrowphase\n"
		"                     emitted contacts in. Faster, but runs stop being\n"
		"                     bit-for-bit reproducible\n",
		argv0);
}

void printBodyLine(int index, const b4_RigidBodyData& body)
{
	std::printf("    box %-7d pos = (%9.4f, %9.4f, %9.4f)   linVel = (%7.3f, %7.3f, %7.3f)\n",
				index, body.m_pos.x, body.m_pos.y, body.m_pos.z,
				body.m_linVel.x, body.m_linVel.y, body.m_linVel.z);
}

void printState(int step, float time, b4_GpuNarrowPhaseCUDA& narrowphase, const std::vector<int>& boxBodies,
				const Options& opt)
{
	//	Body state lives on the GPU; pull it back to read positions.
	narrowphase.readbackAllBodiesToCpu();
	const b4_RigidBodyData* bodies = narrowphase.getBodiesCpu();
	const int numBoxes = (int)boxBodies.size();

	std::printf("step %4d (t = %6.2fs)\n", step, time);

	if (opt.printAll)
	{
		for (int i = 0; i < numBoxes; i++)
			printBodyLine(i, bodies[boxBodies[i]]);
		std::printf("\n");
		return;
	}

	//	A sample of the boxes, plus statistics over all of them.
	const int numSamples = std::min(numBoxes, 4);
	for (int s = 0; s < numSamples; s++)
	{
		//	Spread the samples through the grid rather than taking the first few,
		//	which all sit in the bottom layer.
		const int i = (numSamples == 1) ? 0 : (int)((long long)s * (numBoxes - 1) / (numSamples - 1));
		printBodyLine(i, bodies[boxBodies[i]]);
	}

	double sumY = 0.0;
	float minY = bodies[boxBodies[0]].m_pos.y;
	float maxY = minY;
	int belowGround = 0;
	for (int i = 0; i < numBoxes; i++)
	{
		const float y = bodies[boxBodies[i]].m_pos.y;
		sumY += y;
		minY = std::min(minY, y);
		maxY = std::max(maxY, y);
		if (y < 0.f)
			belowGround++;
	}
	std::printf("    all %d box%s: y min %.4f, max %.4f, mean %.4f%s\n\n",
				numBoxes, numBoxes == 1 ? "" : "es", minY, maxY, sumY / numBoxes,
				belowGround ? "  [WARNING: some fell through the ground]" : "");
}

}  // namespace

int main(int argc, char** argv)
{
	Options opt;
	if (!parseArgs(argc, argv, opt))
	{
		usage(argv[0]);
		return 1;
	}

	const long long numBoxesRequested = (long long)opt.numX * opt.numY * opt.numZ;
	if (numBoxesRequested > 4000000)
	{
		std::fprintf(stderr, "refusing to create %lld boxes\n", numBoxesRequested);
		return 1;
	}
	const int numBoxes = (int)numBoxesRequested;

	//	--- configuration -----------------------------------------------------
	//	Sized the way GpuRigidBodyDemo::initPhysics does it for this scene.
	b4_Config config;
	config.m_maxConvexBodies = std::max(config.m_maxConvexBodies, numBoxes + 10);
	config.m_maxConvexShapes = config.m_maxConvexBodies;
	const int maxPairsPerBody = 16;
	config.m_maxBroadphasePairs = maxPairsPerBody * config.m_maxConvexBodies;
	config.m_maxContactCapacity = config.m_maxBroadphasePairs;

	//	--- world -------------------------------------------------------------
	b4_GpuNarrowPhaseCUDA narrowphase(config);
	b4_GpuSapBroadphaseCUDA broadphase;
	b4_GpuRigidBodyPipelineCUDA pipeline(&narrowphase, &broadphase, config);

	const float gravity[3] = {0.f, -9.8f, 0.f};
	pipeline.setGravity(gravity);
	pipeline.setSortContactsForDeterminism(opt.determinismSort);
	pipeline.setBatchingMode(opt.batchingMode);
	//	Before registering bodies: the inertia they get follows the solver.
	pipeline.setSolverType(opt.solver);

	const float noRotation[4] = {0.f, 0.f, 0.f, 1.f};

	//	Ground plane, as in GpuConvexPlaneScene::createStaticEnvironment: a cube
	//	scaled by 400 and sunk by 400, so its top face is the plane y == 0.
	//	Registering it first makes it body 0, the index the solver treats as the
	//	static body.
	{
		const int groundShape = registerBoxShape(narrowphase, 400.f);
		const float groundPosition[4] = {0.f, -400.f, 0.f, 0.f};
		const float staticMass = 0.f;
		pipeline.registerPhysicsInstance(staticMass, groundPosition, noRotation, groundShape, 0, false);
	}

	//	The box grid, laid out exactly as GpuConvexScene::createDynamicsObjects2:
	//
	//	    position = (((j+1) & 1) + i*2.2,  1 + j*2.0,  ((j+1) & 1) + k*2.2)
	//
	//	The boxes have half extent 1, so 2.2 leaves a 0.2 gap within a layer and
	//	2.0 stacks the layers exactly touching. The ((j+1) & 1) term shifts every
	//	other layer by one unit in x and z, offsetting them like brickwork.
	//
	//	A single collision shape is shared by all of them, which is what the
	//	example does with gUseInstancedCollisionShapes = true.
	std::vector<int> boxBodies;
	boxBodies.reserve(numBoxes);
	{
		const int boxShape = registerBoxShape(narrowphase, 1.f);
		const float boxMass = 1.f;

		for (int i = 0; i < opt.numX; i++)
		{
			for (int j = 0; j < opt.numY; j++)
			{
				for (int k = 0; k < opt.numZ; k++)
				{
					const float offset = (float)((j + 1) & 1);
					const float position[4] = {offset + i * 2.2f, 1.f + j * 2.f, offset + k * 2.2f, 0.f};
					boxBodies.push_back(
						pipeline.registerPhysicsInstance(boxMass, position, noRotation, boxShape, 0, false));
				}
			}
		}
	}

	//	Nothing is on the GPU until this point: registerPhysicsInstance was called
	//	with writeInstanceToGpu = false, so upload everything in one go.
	narrowphase.writeAllBodiesToGpu();
	broadphase.writeAabbsToGpu();

	//	--- simulate ----------------------------------------------------------
	const float timeStep = 1.f / 60.f;

	std::printf("Metamorphysics hello world: Box-Box scene, %d x %d x %d = %d dynamic boxes\n",
				opt.numX, opt.numY, opt.numZ, numBoxes);
	std::printf("%d steps at %g Hz%s\n", opt.numSteps, 1.f / timeStep,
				opt.determinismSort ? "" : ", determinism sort OFF");
	if (opt.solver == B4_SOLVER_PGS)
	{
		const auto& o = pipeline.getPgsContactSolver()->getOptions();
		if (o.manifoldModel)
			std::printf("solver: pgs (%d sub-steps, %d relax, %g Hz), shape inertia", o.substeps, o.relaxIterations,
						o.contactHertz);
		else
			std::printf("solver: pgs (classic, %d iterations), shape inertia", pipeline.getNumSolverIterations());
	}
	else
	{
		const auto& s = pipeline.getDviSolver()->settings();
		std::printf("solver: dvi (%d Jacobi iterations, %d coupling sweeps), shape inertia",
			s.iterations, s.couplingIterations);
	}
	std::printf("; batching: %s\n", batchingModeName(opt.batchingMode));
	if (opt.profile)
	{
		std::printf("profiling on: every stage is GPU-synchronised, so the step time below is\n"
					"inflated - run without --profile for a representative number\n");
		b4_cuda_example::ProfileCollector::get().install(&drainCuda);
	}
	std::printf("\n");

	double totalStepSeconds = 0.0;

	for (int step = 0; step <= opt.numSteps; step++)
	{
		if (step % opt.printEvery == 0 || step == opt.numSteps)
			printState(step, step * timeStep, narrowphase, boxBodies, opt);

		if (step < opt.numSteps)
		{
			const auto begin = std::chrono::steady_clock::now();
			pipeline.stepSimulation(timeStep);
			totalStepSeconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
		}
	}

	std::printf("%d steps in %.3f s (%.2f ms/step, %d box%s)\n", opt.numSteps, totalStepSeconds,
				1000.0 * totalStepSeconds / opt.numSteps, numBoxes, numBoxes == 1 ? "" : "es");

	if (opt.profile)
	{
		b4_cuda_example::ProfileCollector::get().dump("CUDA", opt.numSteps, totalStepSeconds, "step", true, opt.profileTables);
		b4_cuda_example::ProfileCollector::get().uninstall();
	}

	return 0;
}
