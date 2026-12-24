// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>

#include "viewer_options.h"

struct Options : ViewerOptions
{
	int x = 40, y = 40, z = 40;
	int warmup = 20, substeps = 1, solverSubsteps = 4, iterations = 4;
	int pushIterations = 1, relaxIterations = 1;
	bool nesterov = false;
	int grid[3] = {32, 16, 32};
	std::string gpus = "0", solver = "pgs";
	std::map<int, std::string> moves;
	float halo = 5;
	bool peer = true;
	float scale = 1, cell = 0, orbit = 0;
	bool headless = false, picking = true, classic = false, sort = true;
	bool pushFriction = false, persistent = false;
#ifdef B4_CPU
	bool cpuSync = true;
	std::string batching = "serial";
#else
	bool cpuSync = false;
	std::string batching = "parallel";
#endif
	std::string broadphase = "auto", inertia = "exact";

	int boxes() const { return x * y * z; }
	float ground() const { return scale * std::max(400.f, 11.f * std::max(x, z)); }
	float dt() const { return 1.f / fps / substeps; }
};

inline void usage()
{
	std::puts(R"(render_boxes [num_x [num_y [num_z]]] [options]   (default 40 40 40)
  --steps N                     Frames to simulate (-1 runs until close)
  --headless --warmup N         Benchmark without a window (240 frames, 20 warmup)
  --profile [--profile-tables]  Synchronized timings for stages and kernels
  --sim-fps F --substeps N      Simulated Hz and full steps per frame (60, 1)
  --scale S                     Scale lengths, keeping gravity and mass fixed
  --broadphase auto|sap|lbvh    Auto uses LBVH from 250000 boxes
  --batch-cell-size S           Solver cell width before scaling (>= sqrt(12))
  --solver NAME                 pgs (default), dvi or primal_newton
  --solver-grid X Y Z           Powers of two, default 32 16 32
  --batching parallel|serial|legacy
  --solver-substeps N           Manifold PGS substeps (4)
  --push-iterations N           Biased PGS sweeps per substep (1)
  --relax-iterations N          Unbiased PGS sweeps per substep (1)
  --nesterov                    PGS momentum from sweep 3 within a phase, fixed iteration count
  --pgs-classic --solver-iterations N   Classic PGS, default 4 iterations
  --inertia exact|aabb
  --no-determinism-sort
  --[no-]push-pass-friction --[no-]persistent-contacts
  --width W --height H          Window size (1024 x 768)
  --viewer tiny|pathtracer      TinyOpenGL3App rasterizer or CUDA path tracer
  --pathtracer-scale S          Path tracing resolution relative to the window
  --vsync | --no-vsync          Display synchronization (off)
  --orbit DEG_PER_SEC           Rotate the camera in simulated time
  --no-picking                  Disable right-dragging boxes
  --screenshot FILE.png         Save the final frame (default frame 2)
  --capture DIR EVERY           Save every Nth frame to DIR/frame_NNNN.png
  --video FILE.mp4 --video-frames N   Record up to N frames via ffmpeg (600)
  Left-drag orbits, middle-drag pans, wheel or Ctrl+right-drag zooms.)");
#ifdef B4_CPU
	std::puts("  --cpu                         This build uses the CPU backend.");
#else
	std::puts("  --gpus 0|1|0,1|all            CUDA device(s), split along X (default 0)\n"
			  "  --halo S --no-p2p             Width copied on each side (5), disable peer access\n"
			  "  --move-at 30:1,60:0+1         Switch GPU(s) before these frames, or press M\n"
			  "  --cpu-sync                    Read back poses and upload through OpenGL");
#endif
}

inline Options parseOptions(int argc, char** argv)
{
	Options o;
	int* dimensions[] = {&o.x, &o.y, &o.z};
	int dim = 0;
	for (int i = 1; i < argc; ++i)
	{
		const std::string arg = argv[i];
		Argument a{arg, i, argc, argv};
		if (arg == "--help" || arg == "-h") { usage(); std::exit(0); }
		else if (arg == "--headless") o.headless = true;
		else if (arg == "--warmup") o.warmup = a.integer(a.next(), 0);
		else if (arg == "--steps") o.steps = a.integer(a.next(), -1);
		else if (arg == "--sim-fps") o.fps = a.number();
		else if (arg == "--substeps") o.substeps = a.integer(a.next());
		else if (arg == "--scale") o.scale = a.number();
		else if (arg == "--broadphase") o.broadphase = a.next();
		else if (arg == "--batch-cell-size") o.cell = a.number();
		else if (arg == "--solver") o.solver = a.next();
		else if (arg == "--solver-grid") for (int& v : o.grid) v = a.integer(a.next(), 2);
		else if (arg == "--batching") o.batching = a.next();
		else if (arg == "--pgs-classic") o.classic = true;
		else if (arg == "--solver-substeps") o.solverSubsteps = a.integer(a.next());
		else if (arg == "--push-iterations") o.pushIterations = a.integer(a.next(), 0);
		else if (arg == "--relax-iterations") o.relaxIterations = a.integer(a.next(), 0);
		else if (arg == "--nesterov") o.nesterov = true;
		else if (arg == "--solver-iterations") o.iterations = a.integer(a.next());
		else if (arg == "--inertia") o.inertia = a.next();
		else if (arg == "--no-determinism-sort") o.sort = false;
		else if (arg == "--push-pass-friction" || arg == "--no-push-pass-friction") o.pushFriction = arg == "--push-pass-friction";
		else if (arg == "--persistent-contacts" || arg == "--no-persistent-contacts") o.persistent = arg == "--persistent-contacts";
		else if (o.parse(a)) continue;
		else if (arg == "--cpu-sync") o.cpuSync = true;
#ifdef B4_CPU
		else if (arg == "--cpu") continue;
#else
		else if (arg == "--cpu") throw std::invalid_argument("build examples/Metamorphysics/cpp with -DMMP_CPU=ON for CPU physics");
		else if (arg == "--gpus") o.gpus = a.next();
		else if (arg == "--halo") o.halo = a.number();
		else if (arg == "--no-p2p") o.peer = false;
		else if (arg == "--move-at")
		{
			std::string moves = a.next();
			while (!moves.empty())
			{
				auto sep = moves.find(':');
				if (sep == std::string::npos) throw std::invalid_argument("expected --move-at FRAME:GPU,...");
				auto comma = moves.find(',', sep);
				o.moves[a.integer(moves.substr(0, sep), 0)] = moves.substr(sep + 1, comma - sep - 1);
				if (comma == std::string::npos) break;
				moves.erase(0, comma + 1);
			}
		}
#endif
		else if (arg == "--no-picking") o.picking = false;
		else if (arg == "--orbit") o.orbit = a.number(false);
		else if (dim < 3 && arg[0] != '-') *dimensions[dim++] = a.integer(arg);
		else throw std::invalid_argument("unexpected argument " + arg + " (see --help)");
	}

	if (o.solver != "pgs" && o.solver != "dvi" && o.solver != "primal_newton")
		throw std::invalid_argument("--solver must be pgs, dvi or primal_newton");
	if (o.classic && o.solver != "pgs")
		throw std::invalid_argument("--pgs-classic requires --solver pgs");
	if ((o.classic || o.solver != "pgs") && (o.pushIterations != 1 || o.relaxIterations != 1))
		throw std::invalid_argument("--push-iterations and --relax-iterations require manifold PGS");
	if (o.nesterov && o.solver != "pgs")
		throw std::invalid_argument("--nesterov requires --solver pgs");
	if (o.nesterov && (o.classic ? o.iterations : std::max(o.pushIterations, o.relaxIterations)) < 3)
		throw std::invalid_argument("--nesterov needs at least 3 sweeps in one phase, e.g. --push-iterations 8 or --pgs-classic --solver-iterations 8");
	// Capacity and pair counts in the physics pipeline use signed ints.
	if (o.x > (std::numeric_limits<int>::max() / 16 - 11) / o.y / o.z)
		throw std::invalid_argument("box grid exceeds the physics pipeline's capacity");
	int cells = 1;
	for (int v : o.grid)
	{
		if ((v & (v - 1)) || v > 65536 / cells)
			throw std::invalid_argument("solver-grid needs powers of two >= 2 with at most 65536 cells");
		cells *= v;
	}
	if (o.broadphase == "auto") o.broadphase = o.boxes() >= 250000 ? "lbvh" : "sap";
	if (o.broadphase != "sap" && o.broadphase != "lbvh")
		throw std::invalid_argument("expected --broadphase auto, sap or lbvh");
	if (!o.cell) o.cell = o.boxes() >= 500000 ? 12.f : 6.f;
	if (o.cell < std::sqrt(12.f)) throw std::invalid_argument("batch-cell-size must cover the box diagonal (sqrt(12))");
	if (!std::isfinite(o.ground()) || !std::isfinite(o.cell * o.scale) || !std::isfinite(o.dt()) || o.dt() <= 0)
		throw std::invalid_argument("invalid scaled scene size or timestep");
	if (o.batching != "parallel" && o.batching != "serial" && o.batching != "legacy")
		throw std::invalid_argument("expected --batching parallel, serial or legacy");
	if (o.inertia == "auto" || o.inertia == "box")  // former names
		o.inertia = "exact";
	if (o.inertia != "exact" && o.inertia != "aabb")
		throw std::invalid_argument("expected --inertia exact or aabb");
	o.limitFrames(o.headless, 2);
	return o;
}
