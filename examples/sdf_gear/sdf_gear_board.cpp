// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Native Metamorphysics SDF gear board, rendered with TinyOpenGL3App.
#include "GearViewer.h"
#include <limits>

namespace gears
{
void usage()
{
	std::puts(R"(sdf_gear_board [gears [behind [above]]] [options]   (default 10 0 0)
  gears                         Gears per two-row train
  behind, above                 Extra layers and rows of linked boards
  --collision sdf|convex        Voxel field or convex tooth prisms
  --substeps N                  Collision refreshes per 60 Hz frame (4)
  --joint-iterations N          Joint and contact coupling passes (2)
  --steps N                     Frame limit, -1 runs until close
  --headless                    Time idle physics, default 240 measured frames
  --check                       Test drag and release with and without contacts
  --profile [--profile-tables]  Synchronized timings by stage and kernel
  --viewer tiny|pathtracer      TinyOpenGL3App rasterizer or CUDA path tracer
  --pathtracer-scale S          Path tracing resolution relative to the window
  --width W --height H          Window size (1440 x 1000)
  --vsync | --no-vsync          Display synchronization (off)
  --screenshot FILE.png         Save the last frame (default frame 1)
  --capture DIR EVERY           Write every Nth frame to DIR/frame_NNNN.png
  --video FILE.mp4 --video-frames N   Record up to N frames via ffmpeg (600)
  Right-drag a gear face to turn it. Left-drag orbits, middle-drag pans, wheel zooms.)");
#ifndef B4_CPU
	std::puts("  --device N                    CUDA device (0)\n"
			  "  --move-at 30:1,60:0           Switch devices before these frames, or press M\n"
			  "  --cpu-sync                    Upload poses through host memory\n"
			  "  --profile-gpu                 Time zones with CUDA events");
#endif
}

Options parseOptions(int argc, char** argv)
{
	Options o;
	int* dimensions[] = {&o.count,&o.behind,&o.above};
	int dim = 0;
	for (int i = 1; i < argc; ++i)
	{
		const std::string arg = argv[i];
		Argument a{arg,i,argc,argv};
		if (arg == "--help" || arg == "-h") { usage(); std::exit(0); }
		if (o.parse(a)) continue;
		if (arg == "--headless") o.headless = true;
		else if (arg == "--check") o.check = true;
		else if (arg == "--steps") o.steps = a.integer(a.next(),-1);
		else if (arg == "--substeps") o.substeps = a.integer(a.next());
		else if (arg == "--joint-iterations") o.iterations = a.integer(a.next());
		else if (arg == "--collision")
		{
			const auto value = a.next();
			if (value != "sdf" && value != "convex") throw std::invalid_argument("expected --collision sdf or convex");
			o.convex = value == "convex";
		}
		else if (arg == "--device") o.device = a.integer(a.next(),0);
		else if (arg == "--cpu-sync") o.cpuSync = true;
#ifndef B4_CPU
		else if (arg == "--profile-gpu") o.profile = o.gpuProfile = true;
		else if (arg == "--move-at")
		{
			std::string moves = a.next();
			for (;;)
			{
				auto sep = moves.find(':'), comma = moves.find(',');
				if (sep == std::string::npos || comma < sep) throw std::invalid_argument("expected --move-at FRAME:GPU,...");
				int frame = a.integer(moves.substr(0,sep),0);
				auto device = moves.substr(sep+1,comma-sep-1);
				if (device.compare(0,5,"cuda:") == 0) device.erase(0,5);
				o.moves[frame] = a.integer(device,0);
				if (comma == std::string::npos) break;
				moves.erase(0,comma+1);
			}
		}
#endif
		else if (dim < 3 && !arg.empty() && arg[0] != '-')
		{
			*dimensions[dim] = a.integer(arg,dim == 0 ? 1 : 0);
			++dim;
		}
		else throw std::invalid_argument("unexpected argument " + arg + " (see --help)");
	}
	if (o.count < 2 && o.above) throw std::invalid_argument("copies above require at least two gears");
	// Include the board, an idler and a compound per copy in the capacity bound.
	if (o.count + 3LL > (std::numeric_limits<int>::max()/16-11) / (1LL+o.behind) / (1LL+o.above))
		throw std::invalid_argument("gear layout exceeds the physics pipeline's capacity");
	o.limitFrames(o.headless || o.check, 1);
	return o;
}

// Replay the same handle gesture twice. With collisions off only the picked
// gear should turn, even though all the hinges are still being solved.
void checkScene(Board& b, bool collisions)
{
	const auto& o = b.options;
	const auto& layout = b.layout;
	const int n = int(layout.gears.size());
	auto angle = [](const b4_RigidBodyData& body) {
		return 2*std::atan2(double(body.m_quat.z), double(body.m_quat.w));
	};
	std::vector<double> previous(n), total(n), driven;
	for (int i = 0; i < 30; ++i)
		for (int step = 0; step < o.substeps; ++step) b.step(collisions);
	const auto* bodies = b.readback() + layout.body(0);
	for (int i = 0; i < n; ++i)
	{
		previous[i] = angle(bodies[i]);
		if (std::abs(std::remainder(previous[i]-layout.gears[i].angle(), 2*pi)) > .025)
			throw std::runtime_error("unforced gear rotated");
	}

	GearDrag drag;
	drag.start(b, 0, .4);
	float maxDrift = 0;
	int peak = 0;
	for (int frame = 0; frame < 300; ++frame)
	{
		if (frame < 240) drag.target = .4 + .9*(1-std::cos(pi*frame/239));
		else if (frame == 240) drag.release(b);
		for (int step = 0; step < o.substeps; ++step)
		{
			drag.advance(b);
			b.step(collisions);
			peak = std::max(peak, b.contacts);
		}
		bodies = b.readback() + layout.body(0);
		for (int i = 0; i < n; ++i)
		{
			const auto& q = bodies[i].m_quat;
			float drift = (bodies[i].m_pos - layout.gears[i].center).length();
			if (!std::isfinite(drift) || !std::isfinite(q.x) || !std::isfinite(q.y) ||
				!std::isfinite(q.z) || !std::isfinite(q.w))
				throw std::runtime_error("non-finite gear state");
			if (std::hypot(q.x,q.y) > .015) throw std::runtime_error("gear tilted off its axle");
			maxDrift = std::max(maxDrift,drift);
			double a = angle(bodies[i]);
			total[i] += std::remainder(a-previous[i], 2*pi);
			previous[i] = a;
		}
		if (frame == 239) driven = total;
	}
	std::printf("Rotation after drag (degrees):");
	for (int i = 0; i < o.count; ++i) std::printf(" %.1f", driven[i]*180/pi);
	std::printf("\nMax axle drift %.2f mm, peak manifolds %d\n", maxDrift*1000, peak);
	if (maxDrift > .015) throw std::runtime_error("hinge drift exceeded 15 mm");
	if (driven[0] < 1.2) throw std::runtime_error("mouse handle failed to turn the first gear");
	if (!collisions)
	{
		for (int i = 1; i < n; ++i)
			if (std::abs(driven[i]) > .025) throw std::runtime_error("unpicked gear turned without contacts");
		std::printf("PASS: %d other gears stayed still without contacts\n", n-1);
		return;
	}

	auto sign = [&](int i) { return layout.gears[i].parity ? -1 : 1; };
	for (int i = 1; i < o.count; ++i)
	{
		auto delta = layout.gears[i].center - layout.gears[0].center;
		double hops = std::round((std::abs(delta.x)+std::abs(delta.y))/pitch);
		if (!peak || sign(i)*driven[i] <= 0 || std::abs(sign(i)*driven[i]-driven[0]) > std::max(.3,.03*hops))
			throw std::runtime_error("tooth contacts failed to turn gear " + std::to_string(i));
	}
	auto link = [&](int i, const char* name) {
		std::printf("%s %.1f degrees\n", name, driven[i]*180/pi);
		if (sign(i)*driven[i] < .5*driven[0]) throw std::runtime_error(std::string("failed link: ") + name);
	};
	if (o.above)
	{
		link(layout.trains, "idler");
		link(2*o.count-1, "copy above");
	}
	if (o.behind)
	{
		link(layout.singles, "compound");
		link((o.above+1)*o.count+(o.count+1)/2-1, "layer behind");
	}
	int turned = 0;
	for (int i = 0; i < n; ++i)
	{
		if (sign(i)*total[i] < -.05) throw std::runtime_error("gear turned the wrong way after release");
		if (sign(i)*total[i] > .1) ++turned;
	}
	std::printf("PASS: %d of %d turned the right way, none the wrong way\n", turned,n);
}

void benchmark(Board& b)
{
	const auto& o = b.options;
	auto advance = [&]() {
		for (int i = 0; i < o.substeps; ++i) b.step();
	};
	for (int frame = 0; frame < 20; ++frame) advance();
	b.synchronize();
	demo::startTiming(o,b.stream.handle,o.gpuProfile);
	auto start = demo::Clock::now();
	for (int frame = 0; frame < o.steps; ++frame) advance();
	b.synchronize();
	double seconds = demo::elapsed(start);
	demo::finishProfile(o,o.steps,seconds,"sdf_gear_board headless");
	auto* bodies = b.readback();
	for (int i = 0; i < b.layout.bodies(); ++i)
		if (!std::isfinite(bodies[i].m_pos.length2())) throw std::runtime_error("non-finite body position");
	if (o.steps) std::printf("%.3f ms/frame, %.1f frames/s (%d substeps/frame, idle)\n",
							 1000*seconds/o.steps, o.steps/seconds, o.substeps);
}

void runViewer(std::unique_ptr<Board>& b, int devices)
{
	const auto& o = b->options;
	const auto& l = b->layout;
	const auto& shape = b->shape;
	std::string title = "Metamorphysics - SDF gears";
	if (o.pathTracer) title += " | path tracer";
	demo::Viewer app(title, o, l.bodies() + l.singles + (l.singles-l.trains) + 16);
	Instances instances(app,*b);
	Picker mouse(app);
	demo::FrameCapture capture(o);
	auto updateTitle = [&]() {
#ifdef B4_CPU
		std::string label = title + " | CPU";
#else
		std::string label = title + " | GPU " + std::to_string(b->device);
#endif
		if (mouse.drag.index >= 0) label += " | Dragging gear " + std::to_string(mouse.drag.index + 1);
		app.m_window->set_window_title(label.c_str());
	};
	updateTitle();
	std::puts("Right-drag a gear face to turn it. Left-drag orbits, middle-drag pans, wheel zooms. Esc exits.");
	demo::startTiming(o,b->stream.handle,o.gpuProfile);
	auto& profile = demo::ProfileCollector::get();
	auto start = demo::Clock::now();
	int frame = 0;
	while (!app.m_window->requested_exit() && (o.steps < 0 || frame < o.steps))
	{
#ifndef B4_CPU
		auto move = o.moves.find(frame);
		int device = move == o.moves.end() ? b->device : move->second;
		if (mouse.cycle) device = (device+1)%devices;
		mouse.cycle = false;
		if (device != b->device)
		{
			mouse.cancelPick();
			mouse.drag.release(*b);
			const auto* data = b->readback();
			std::vector<b4_RigidBodyData> state(data,data+l.bodies());
			if (o.gpuProfile)
			{
				profile.flush();
				demo::profileStream = nullptr;
			}
			b.reset();
			check(cudaSetDevice(device));
			b = std::make_unique<Board>(o,l,shape,device,state.data());
			if (o.gpuProfile) demo::profileStream = b->stream.handle;
			updateTitle();
			std::printf("Frame %d moved to GPU %d\n",frame,device);
		}
#endif
		const int previousGear = mouse.drag.index;
		mouse.update(*b);
		if (mouse.drag.index != previousGear) updateTitle();
		for (int i = 0; i < o.substeps; ++i)
		{
			mouse.drag.advance(*b);
			b->step();
		}
		profile.enterZone("Transform sync and drawing");
		instances.sync(*b);
		app.m_renderer->update_camera(1);
		app.render();
		capture.save(++frame);
		app.swap_buffer();
		check(cudaSetDevice(b->device));
		profile.leaveZone();
	}
	mouse.drag.release(*b);
	b->synchronize();
	const double seconds = demo::elapsed(start);
	capture.finish();
	demo::finishProfile(o,frame,seconds,"sdf_gear_board");
	if (frame) std::printf("%d frames in %.2f s (%.1f fps)\n",frame,seconds,frame/seconds);
}

int run(const Options& o)
{
	int devices = 1;
#ifndef B4_CPU
	check(cudaGetDeviceCount(&devices));
#endif
	if (o.device >= devices) throw std::invalid_argument("requested device is unavailable");
	for (auto move : o.moves)
		if (move.second >= devices) throw std::invalid_argument("requested move device is unavailable");
	check(cudaSetDevice(o.device));
	Layout layout(o);
	Geometry shape;
	std::printf("%d train gears (%d per train x %d deep x %d high), %d idlers, %d compounds\n",
				layout.trains,o.count,o.behind+1,o.above+1,layout.singles-layout.trains,o.behind);
	std::printf("%s collision, PGS, %d joint iterations, grid (%d, %d, %d)\n",
				o.convex ? "convex" : "SDF",o.iterations,layout.grid[0],layout.grid[1],layout.grid[2]);
	auto b = std::make_unique<Board>(o,layout,shape,o.device);
	if (o.check)
	{
		checkScene(*b,true);
		b.reset();
		Board control(o,layout,shape,o.device);
		checkScene(control,false);
	}
	else if (o.headless) benchmark(*b);
	else runViewer(b,devices);
	return 0;
}
} // namespace gears

int main(int argc, char** argv)
{
	try
	{
		return gears::run(gears::parseOptions(argc,argv));
	}
	catch (const std::exception& e)
	{
		std::fprintf(stderr,"sdf_gear_board: %s\n",e.what());
		return 1;
	}
}
