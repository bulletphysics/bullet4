// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The native G1 box tower example. TDS reads the URDF and draws its STL
// meshes. Metamorphysics solves the articulated and rigid contacts together.
#include "G1Viewer.h"
#include <limits>
#include <thread>

namespace g1
{
void usage()
{
	std::puts(R"(tds_g1_boxes [options]
  --num-worlds N --spacing M    Independent copies (16), spaced 2.5 metres apart
  --fall                        Release joint position control after five seconds
  --no-ball --no-tower          Omit the ball or the stack of eight boxes
  --feet-only                   Only the eight foot spheres collide (aba)
  --backend aba|tds_bake        Built-in dynamics (default) or baked TDS kernels
  --[no-]response-every-substep Update contact responses at each ABA substep
  --persistent-contacts         Use persistent manifolds
  --no-sort                     Skip deterministic contact ordering
  --headless --frames N         Benchmark 360 frames by default, -1 runs forever
  --profile [--profile-tables]  Print synchronized stage timings
  --steps N                     Limit the number of viewer or headless frames
  --width W --height H          Window size (1280 x 800)
  --no-shadows --show-proxies   Disable shadows or overlay collision shapes
  --viewer tiny|pathtracer      Rasterizer (default) or CUDA path tracer
  --pathtracer-scale S          Path tracer resolution relative to the window
  --screenshot FILE.png --screenshot-frame N   Save frame N (120) and exit
  --capture DIR EVERY           Save every Nth frame to a directory
  --video FILE.mp4 --video-frames N   Record up to N frames via ffmpeg
  --no-realtime --vsync         Remove the 60 Hz viewer cap or enable vsync
  Right-drag picks, left-drag looks around, middle-drag pans and wheel zooms.
  WASD flies, Q/E descends/ascends, Shift speeds up, Esc exits.)");
#ifndef B4_CPU
	std::puts("  --device N --move-at 30:1,60:0   Choose and switch CUDA devices (M cycles)\n"
			  "  --cpu-sync                    Upload transforms through host memory\n"
			  "  --profile-gpu                 Time zones with CUDA events");
#endif
}

Options parseOptions(int argc, char** argv)
{
	Options o;
	bool explicitShot = false;
	for (int i=1; i<argc; ++i)
	{
		const std::string arg = argv[i];
		Argument a{arg,i,argc,argv};
		if (arg=="--help" || arg=="-h") { usage(); std::exit(0); }
		if (o.parse(a)) continue;
		if (arg=="--num-worlds") o.worlds = a.integer(a.next());
		else if (arg=="--spacing") o.spacing = a.number();
		else if (arg=="--frames") o.frames = a.integer(a.next(),-1);
		else if (arg=="--steps") o.steps = a.integer(a.next(),-1);
		else if (arg=="--screenshot-frame") { o.shot = a.integer(a.next()); explicitShot = true; }
		else if (arg=="--fall") o.fall = true;
		else if (arg=="--no-ball") o.ball = false;
		else if (arg=="--no-tower") o.tower = false;
		else if (arg=="--feet-only") o.feetOnly = true;
		else if (arg=="--headless") o.headless = true;
		else if (arg=="--no-shadows") o.shadows = false;
		else if (arg=="--show-proxies") o.proxies = true;
		else if (arg=="--no-sort") o.sort = false;
		else if (arg=="--no-realtime") o.realtime = false;
		else if (arg=="--persistent-contacts") o.persistent = true;
		else if (arg=="--response-every-substep" || arg=="--no-response-every-substep")
			o.response = arg=="--response-every-substep";
		else if (arg=="--backend")
		{
			auto backend = a.next();
			if (backend=="aba") o.external = false;
			else if (backend=="tds_bake") o.external = true;
			else throw std::invalid_argument("expected --backend aba or tds_bake");
		}
#ifndef B4_CPU
		else if (arg=="--profile-gpu") o.profile = o.gpuProfile = true;
		else if (arg=="--cpu-sync") o.cpuSync = true;
		else if (arg=="--device") o.device = a.integer(a.next(),0);
		else if (arg=="--move-at")
		{
			std::string moves = a.next();
			for (;;)
			{
				auto sep = moves.find(':'), comma = moves.find(',');
				if (sep == std::string::npos || comma<sep) throw std::invalid_argument("expected --move-at FRAME:GPU,...");
				int frame = a.integer(moves.substr(0,sep),0);
				auto device = moves.substr(sep+1,comma-sep-1);
				if (device.compare(0,5,"cuda:")==0) device.erase(0,5);
				o.moves[frame] = device=="cuda" ? 0 : a.integer(device,0);
				if (comma==std::string::npos) break;
				moves.erase(0,comma+1);
			}
		}
#endif
		else throw std::invalid_argument("unexpected argument " + arg + " (see --help)");
	}
	if (o.worlds > (std::numeric_limits<int>::max()/32-16)/53 || !std::isfinite(o.side()))
		throw std::invalid_argument("scene exceeds the physics pipeline's capacity");
	if (o.feetOnly && o.external) throw std::invalid_argument("--feet-only requires --backend aba");
	if (!o.screenshot.empty() && (o.steps<0 || explicitShot)) o.steps = o.shot;
	if (o.headless && o.steps<0) o.steps = o.frames;
	if (o.headless && o.steps<0)
	{
		if (!o.video.empty() || !o.screenshot.empty() || !o.capture.empty())
			throw std::invalid_argument("frame capture requires a viewer");
	}
	else o.limitFrames(o.headless,o.shot);
	if (!o.screenshot.empty() && o.steps==0) throw std::invalid_argument("screenshot requires at least one frame");
	return o;
}

struct Scene
{
	Visualizer viz;
	TinyOpenGL3App& app;
	Graphics graphics;
	Mouse mouse;
	std::unique_ptr<Transforms> transforms;
	demo::FrameCapture capture;

	Scene(const Options& o, World& w)
		: viz(o.width,o.height,"Metamorphysics - G1 boxes",true,demo::eglDevice()>=0 ? 2 : 0,
			  demo::eglDevice(),o.worlds*(w.model.visuals+9+(o.proxies ? 52 : 0))+16,8*1024*1024),
		  app(viz.m_opengl_app), graphics(viz,w), mouse(app), capture(o)
	{
		attach(w);
		std::puts("Right-drag picks, left-drag looks around, middle-drag pans, wheel zooms. WASD/QE fly. Esc exits.");
	}

	void attach(World& w)
	{
		transforms = std::make_unique<Transforms>(graphics,w);
		std::string title = "Metamorphysics - G1 boxes | " + std::to_string(w.o.worlds) + " robots";
		title += " | ";
		title += w.o.backendName();
#ifdef B4_CPU
		title += " | CPU";
#else
		title += " | GPU " + std::to_string(w.device);
#endif
		app.m_window->set_window_title(title.c_str());
	}

	void detach(World& w)
	{
		mouse.cancelPick();
		mouse.release(w);
		transforms.reset();
	}

	void render(int frame)
	{
		transforms->sync();
		app.m_renderer->update_camera(2);
		app.draw_grid(DrawGridData(2));
		demo::renderScene(*app.m_renderer);
		capture.save(frame);
		app.swap_buffer();
		check(cudaSetDevice(transforms->w.device));
	}
};

void run(const Options& o)
{
	int devices = 1;
#ifndef B4_CPU
	check(cudaGetDeviceCount(&devices));
#endif
	if (o.device >= devices) throw std::invalid_argument("requested device is unavailable");
	for (auto move : o.moves)
		if (move.second >= devices) throw std::invalid_argument("requested move device is unavailable");
	check(cudaSetDevice(o.device));

	Model model;
	std::printf("Unitree G1: %d links, %d visuals, %.3f kg. %d world%s, %s dynamics, %d substeps at 360 Hz.\n",
				model.links(),model.visuals,model.mass,o.worlds,o.worlds==1 ? "" : "s",o.backendName(),substeps);
	auto w = std::make_unique<World>(o,model,o.device);
	std::unique_ptr<Scene> scene;
	if (!o.headless) scene = std::make_unique<Scene>(o,*w);

	demo::startTiming(o,w->stream.handle,o.gpuProfile);
	auto& profile = demo::ProfileCollector::get();
	const auto start = demo::Clock::now();
	auto last = start, timed = start;
	int frame = 0;
	const int warmup = o.headless && o.steps>10 ? 10 : 0;
	while ((o.steps<0 || frame<o.steps) && (!scene || !scene->app.m_window->requested_exit()))
	{
#ifndef B4_CPU
		auto move = o.moves.find(frame);
		int device = move==o.moves.end() ? w->device : move->second;
		if (scene && scene->mouse.cycle)
		{
			device = (device+1)%devices;
			scene->mouse.cycle = false;
		}
		if (device != w->device)
		{
			if (scene) scene->detach(*w);
			auto state = w->save();
			if (o.gpuProfile)
			{
				profile.flush();
				demo::profileStream = nullptr;
			}
			w.reset();
			check(cudaSetDevice(device));
			w = std::make_unique<World>(o,model,device,&state);
			if (o.gpuProfile) demo::profileStream = w->stream.handle;
			if (scene) scene->attach(*w);
			std::printf("Frame %d moved to GPU %d\n",frame,device);
		}
#endif
		if (scene)
		{
			scene->mouse.fly(demo::elapsed(last));
			last = demo::Clock::now();
			scene->mouse.update(*w);
		}
		profile.enterZone("step");
		w->step(frame);
		profile.leaveZone();
		++frame;
		if (scene)
		{
			profile.enterZone("render");
			scene->render(frame);
			profile.leaveZone();
			if (o.realtime)
				std::this_thread::sleep_until(start+std::chrono::duration<double>(frame/60.));
		}
		if (frame==warmup)
		{
			w->sync();
			timed = demo::Clock::now();
		}
		if (frame%60==0) w->report(frame);
	}
	w->sync();
	const double seconds = demo::elapsed(start);
	if (frame > warmup)
		std::printf("%d frames of %.4f s, %d robot%s: %.2f ms per frame\n",
					frame,dt,o.worlds,o.worlds==1 ? "" : "s",1000*demo::elapsed(timed)/(frame-warmup));
	demo::finishProfile(o,frame,seconds,"tds_g1_boxes");
	if (scene)
	{
		scene->detach(*w);
		scene->capture.finish();
	}
}
} // namespace g1

int main(int argc, char** argv)
{
	try
	{
		g1::run(g1::parseOptions(argc,argv));
		return 0;
	}
	catch (const std::exception& e)
	{
		std::fprintf(stderr,"tds_g1_boxes: %s\n",e.what());
		return 1;
	}
}
