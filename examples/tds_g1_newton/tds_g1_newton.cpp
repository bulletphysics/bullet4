// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Unitree G1 humanoids in TDS's Newton engine (tiny-differentiable-simulator/src/newton): MuJoCo's primal Newton
// solver, soft contacts and implicitfast integrator in float32, one source for the CPU and CUDA. The CPU runs a world
// per thread with one lane; CUDA runs a world per warp, compiled at run time by NVRTC with the model built in. The same
// kernel is tds_bake's coop engine in Python. TDS reads the URDF (with hands: 43 joints) and draws its STL meshes.
#include "demo_viewer.h"
#include "opengl_urdf_visualizer.h"
#include "math/tiny/tiny_double_utils.h"
#include "math/tiny/tiny_algebra.hpp"
#include "urdf/urdf_parser.hpp"
#include "newton/newton_urdf.hpp"
#include "newton/newton_cpu.hpp"
#include "newton/newton_cuda.hpp"

#include <cctype>
#include <cmath>
#include <fstream>
#include <memory>
#include <thread>

namespace g1n
{
using Algebra = TinyAlgebra<double, TINY::DoubleUtils>;
namespace nw = tds::newton;
constexpr int substeps = 6;  // 360 Hz physics, 60 Hz frames
constexpr float kp = 1000, kv = 10, standHeight = .793f;

struct Options : ViewerOptions
{
	int worlds = 16, frames = 360, device = 0, threads = 0, pushAt = 90, fallAt = -1;
	float spacing = 2.5f;
	bool cuda = true, body = false, headless = false, realtime = true, shadows = true, proxies = false, check = false;
	std::string dump;
	float side() const { return spacing*std::ceil(std::sqrt(float(worlds))); }
};

void usage()
{
	std::puts(R"(tds_g1_newton [options]
  --num-worlds N --spacing M    Independent copies (16), drawn 2.5 metres apart
  --backend cuda|cpu            One warp per world through NVRTC (default), or CPU threads
  --threads N                   CPU threads (0: all cores)
  --contacts feet|body          The eight foot spheres (default), or also the corners of every collision box
  --push-at F --fall-at F       Push every robot at frame F (90, -1: never); release control at frame F (-1)
  --check                       Run both backends for 60 frames from the same states and compare
  --dump FILE                   Write the initial states and qpos per frame (compare_mujoco.py reads it)
  --headless --frames N         Benchmark 360 frames, -1 runs forever
  --steps N                     Limit the number of viewer or headless frames
  --width W --height H          Window size
  --no-shadows --show-proxies   Disable shadows or overlay the contact spheres
  --screenshot FILE.png         Save the last frame
  --video FILE.mp4 --video-frames N   Record up to N frames via ffmpeg
  --no-realtime --vsync         Remove the 60 Hz viewer cap or enable vsync
  --device N                    CUDA device
  P pushes, F releases or restores joint control. Left-drag looks around, middle-drag pans, wheel zooms.
  WASD flies, Q/E descends/ascends, Shift speeds up, Esc exits.)");
}

Options parseOptions(int argc, char** argv)
{
	Options o;
	for (int i = 1; i < argc; ++i)
	{
		const std::string arg = argv[i];
		Argument a{arg,i,argc,argv};
		if (arg=="--help" || arg=="-h") { usage(); std::exit(0); }
		if (o.parse(a)) continue;
		if (arg=="--num-worlds") o.worlds = a.integer(a.next());
		else if (arg=="--spacing") o.spacing = a.number();
		else if (arg=="--frames") o.frames = a.integer(a.next(),-1);
		else if (arg=="--steps") o.steps = a.integer(a.next(),-1);
		else if (arg=="--threads") o.threads = a.integer(a.next(),0);
		else if (arg=="--device") o.device = a.integer(a.next(),0);
		else if (arg=="--push-at") o.pushAt = a.integer(a.next(),-1);
		else if (arg=="--fall-at") o.fallAt = a.integer(a.next(),-1);
		else if (arg=="--headless") o.headless = true;
		else if (arg=="--no-realtime") o.realtime = false;
		else if (arg=="--no-shadows") o.shadows = false;
		else if (arg=="--show-proxies") o.proxies = true;
		else if (arg=="--check") o.check = true;
		else if (arg=="--dump") o.dump = a.next();
		else if (arg=="--backend")
		{
			const auto b = a.next();
			if (b!="cuda" && b!="cpu") throw std::invalid_argument("expected --backend cuda or cpu");
			o.cuda = b=="cuda";
		}
		else if (arg=="--contacts")
		{
			const auto c = a.next();
			if (c!="feet" && c!="body") throw std::invalid_argument("expected --contacts feet or body");
			o.body = c=="body";
		}
		else throw std::invalid_argument("unexpected argument " + arg + " (see --help)");
	}
	if (o.headless && o.steps<0) o.steps = o.frames;
	else o.limitFrames(o.headless,120);
	return o;
}

// The robot: TDS's URDF structures and the engine model built from them
struct Robot
{
	tds::UrdfStructures<Algebra> urdf;
	nw::Model model;

	explicit Robot(const Options& o)
	{
		const std::string path = G1_ASSET_DIR "/g1_29dof_with_hand_rev_1_0.urdf";
		std::ifstream input(path);
		std::string xml((std::istreambuf_iterator<char>(input)),{});
		tds::NullLogger logger;
		if (xml.empty() || !tds::UrdfParser<Algebra>::load_urdf_from_string(xml,0,logger,urdf))
			throw std::runtime_error("cannot read G1 URDF " + path);
		nw::UrdfOptions u;
		u.base_pos[2] = standHeight;
		u.armature = .01;
		u.kp = kp;
		u.kv = kv;
		u.opt.timestep = 1./(60*substeps);
		u.opt.tolerance = 1e-6;  // float32: MuJoCo's 1e-8 only spends iterations
		if (o.body)
		{
			u.box_corner_radius = .002;  // box-plane contacts are corner contacts
			u.opt.max_contacts = 64;
		}
		model = nw::build(nw::from_urdf(urdf,u,xml));
	}
	const tds::UrdfLink<Algebra>& link(int i) const { return i ? urdf.links[i-1] : urdf.base_links[0]; }
	int links() const { return int(urdf.links.size())+1; }
};

// The state of all worlds on the host (rows of stride n) and one backend that steps it
struct Sim
{
	const nw::Model& m;
	int n;
	std::vector<float> qpos, qvel, ctrl, ws, stand;
	std::unique_ptr<nw::CpuEngine> cpu;
	std::unique_ptr<nw::CudaEngine> gpu;
	std::unique_ptr<nw::CudaBatch> batch;
	bool limp = false, dirty = true;

	Sim(const nw::Model& model, int worlds, bool cuda, int device, int threads) : m(model), n(worlds)
	{
		qpos.resize(size_t(m.nq)*n);
		qvel.assign(size_t(m.nv)*n,0.f);
		ws.assign(size_t(m.nv)*n,0.f);
		ctrl.assign(size_t(m.nu)*n,0.f);
		for (int i = 0; i < n; ++i)
			for (int k = 0; k < m.nq; ++k) qpos[size_t(k)*n+i] = float(m.qpos0[k]);
		stand = ctrl;
		if (cuda)
		{
			gpu = std::make_unique<nw::CudaEngine>(m,device,1);
			batch = std::make_unique<nw::CudaBatch>(*gpu,n);
		}
		else cpu = std::make_unique<nw::CpuEngine>(m,threads);
	}
	const char* name() const { return gpu ? "CUDA" : "CPU"; }

	void push(int frame)
	{
		download();
		for (int i = 0; i < n; ++i)  // a shove from behind or the side, a different one per robot
		{
			const float a = 2.4f*i+.1f*frame;
			qvel[size_t(0)*n+i] += .9f*std::cos(a);
			qvel[size_t(1)*n+i] += .9f*std::sin(a);
		}
		dirty = true;
	}
	void setLimp(bool on)
	{
		limp = on;
		if (!limp) { ctrl = stand; dirty = true; }
	}
	void step()
	{
		if (limp)  // the targets follow the joints: only the damping kv resists
		{
			download();
			for (int a = 0; a < m.nu; ++a)
				for (int i = 0; i < n; ++i) ctrl[size_t(a)*n+i] = qpos[size_t(m.act_qpos[a])*n+i];
			dirty = true;
		}
		if (gpu)
		{
			if (dirty) batch->upload(qpos.data(),qvel.data(),ctrl.data());
			dirty = false;
			batch->step(substeps);
			synced = false;
		}
		else cpu->step(n,qpos.data(),qvel.data(),ws.data(),ctrl.data(),nullptr,substeps);
	}
	void download()  // the device state into qpos and qvel
	{
		if (gpu && !synced) batch->download(qpos.data(),qvel.data());
		synced = true;
	}
	void sync() { if (batch) batch->synchronize(); }
	float pelvis(int i) { return qpos[size_t(2)*n+i]; }
	bool synced = true;
};

struct Pose
{
	float p[3] = {0,0,0}, q[4] = {1,0,0,0};  // w x y z
	Pose operator*(const Pose& c) const
	{
		Pose r;
		const float w = q[0], x = q[1], y = q[2], z = q[3];
		const float* v = c.p;
		const float t[3] = {2*(y*v[2]-z*v[1]),2*(z*v[0]-x*v[2]),2*(x*v[1]-y*v[0])};
		r.p[0] = p[0]+v[0]+w*t[0]+y*t[2]-z*t[1];
		r.p[1] = p[1]+v[1]+w*t[1]+z*t[0]-x*t[2];
		r.p[2] = p[2]+v[2]+w*t[2]+x*t[1]-y*t[0];
		const float* b = c.q;
		r.q[0] = w*b[0]-x*b[1]-y*b[2]-z*b[3];
		r.q[1] = w*b[1]+x*b[0]+y*b[3]-z*b[2];
		r.q[2] = w*b[2]-x*b[3]+y*b[0]+z*b[1];
		r.q[3] = w*b[3]+x*b[2]-y*b[1]+z*b[0];
		return r;
	}
};

inline Pose urdfPose(const Algebra::Vector3& xyz, const Algebra::Vector3& rpy)
{
	Pose p;
	double q[4];
	nw::detail::rpy_quat(rpy[0],rpy[1],rpy[2],q);
	for (int k = 0; k < 3; ++k) p.p[k] = float(xyz[k]);
	for (int k = 0; k < 4; ++k) p.q[k] = float(q[k]);
	return p;
}

using Visualizer = OpenGLUrdfVisualizer<Algebra>;

struct Scene
{
	struct Instance { int id, world, link; Pose local; };
	Visualizer viz;
	TinyOpenGL3App& app;
	demo::CameraControls controls;
	demo::FrameCapture capture;
	nw::CpuEngine fk;  // forward kinematics for drawing
	std::vector<Instance> instances;
	std::vector<Pose> links;  // per world and link
	std::vector<float> column, xpos, xquat;
	bool keys[128]{}, pushKey = false, fallKey = false;
	const Options& o;
	const Robot& robot;

	Scene(const Options& opt, const Robot& r)
		: viz(opt.width,opt.height,"TDS Newton - G1",true,demo::eglDevice()>=0 ? 2 : 0,demo::eglDevice(),
			  opt.worlds*256+16,8*1024*1024),
		  app(viz.m_opengl_app), controls(app,false,.1f), capture(opt), fk(r.model,1), o(opt), robot(r)
	{
		auto& renderer = *app.m_renderer;
		demo::setupViewer(app,o);
		app.set_background_color(.6f,.7f,.85f);
		renderer.set_shadows(o.shadows);
		renderer.set_shadow_map_world_size(std::max(3.f,o.side()));
		auto& camera = *renderer.get_active_camera();
		camera.set_camera_up_axis(2);
		camera.set_camera_distance(std::max(3.2f,1.2f*o.side()));
		camera.set_camera_target_position(.2f,0,.7f);
		camera.set_camera_pitch(-20);
		camera.set_camera_yaw(40);
		controls.lookFromEye = true;
		auto keyboard = app.m_window->get_keyboard_callback();
		app.m_window->set_keyboard_callback2([this,keyboard](int key, int down) {
			if (key>=0 && key<128)
			{
				const int k = std::tolower(key);
				if (k=='p' && down && !keys[k]) pushKey = true;
				if (k=='f' && down && !keys[k]) fallKey = true;
				keys[k] = down;
			}
			if (keyboard) keyboard(key,down);
		});
		auto add = [&](int shape, demo::Vec color, demo::Vec size, int world, int link, Pose local, float alpha) {
			int id = renderer.register_graphics_instance(shape,demo::Vec(local.p[0],local.p[1],local.p[2]),
														 demo::Quat(local.q[1],local.q[2],local.q[3],local.q[0]),color,size,alpha,false);
			if (id < 0) throw std::runtime_error("graphics instance limit reached");
			instances.push_back({id,world,link,local});
		};
		// TDS loads each binary STL once; every copy reuses its mesh
		for (int l = 0; l < robot.links(); ++l)
			for (auto& v : robot.link(l).urdf_visual_shapes)
			{
				const auto& mesh = v.geometry.mesh;
				const auto& rgb = robot.urdf.materials.at(v.material_name).material_rgb;
				std::vector<int> ids;
				std::vector<demo::Vec> colors;
				if (!viz.load_stl_shapes(G1_ASSET_DIR "/" + mesh.file_name,ids,colors,
										 demo::Vec(mesh.scale[0],mesh.scale[1],mesh.scale[2]),demo::Vec(rgb[0],rgb[1],rgb[2])))
					throw std::runtime_error("missing G1 mesh " + mesh.file_name);
				for (int i = 0; i < o.worlds; ++i)
					add(ids.at(0),colors.at(0),demo::Vec(1,1,1),i,l,urdfPose(v.origin_xyz,v.origin_rpy),1);
			}
		if (o.proxies)
		{
			const unsigned char white[] = {255,255,255};
			int sphere = app.register_graphics_unit_sphere_shape(SPHERE_LOD_MEDIUM,renderer.register_texture(white,1,1));
			for (const auto& c : robot.model.cand)  // in the moving body's frame: link = -1 - body
				for (int i = 0; i < o.worlds; ++i)
				{
					Pose local;
					for (int k = 0; k < 3; ++k) local.p[k] = float(c.pos[k]);
					const float d = std::max(.012f,2*float(c.radius));
					add(sphere,demo::Vec(1,.3,.3),demo::Vec(d,d,d),i,-1-c.body,local,.6f);
				}
		}
		int cube = app.register_cube_shape(1,1,1,-1,4);
		const float half = .5f*o.side()+15;
		add(cube,demo::Vec(.55,.55,.55),demo::Vec(half,half,.01),-1,0,Pose{{0,0,-.01f}},1);
		renderer.rebuild_graphics_instances();
		renderer.write_transforms();
		std::puts("P pushes, F releases joint control. Left-drag looks around, middle-drag pans, wheel zooms. WASD/QE fly. Esc exits.");
	}

	Pose origin(int world) const
	{
		const int cols = int(std::ceil(std::sqrt(float(o.worlds))));
		Pose p;
		p.p[0] = o.spacing*(world%cols-.5f*(cols-1));
		p.p[1] = o.spacing*(world/cols-.5f*(cols-1));
		return p;
	}

	void fly(double seconds)
	{
		auto& camera = controls.camera;
		const int side = keys['d']-keys['a'], forward = keys['w']-keys['s'], up = keys['e']-keys['q'];
		if (!side && !forward && !up) return;
		const float step = float(std::min(.1,seconds))*(app.m_window->is_modifier_key_pressed(TINY_KEY_SHIFT) ? 10 : 2);
		auto view = camera.get_camera_view_matrix2();
		demo::Vec target;
		camera.get_camera_target_position(target);
		for (int i = 0; i < 3; ++i) target[i] += step*(side*view[i*4]-forward*view[i*4+2]);
		camera.set_camera_target_position(target[0],target[1],target[2]+up*step);
	}

	void render(Sim& sim, int frame)
	{
		const nw::Model& m = robot.model;
		sim.download();
		const int nl = robot.links();
		links.resize(size_t(o.worlds)*nl);
		column.resize(m.nq);
		xpos.resize(3*m.nb);
		xquat.resize(4*m.nb);
		std::vector<Pose> bodies(size_t(o.worlds)*m.nb);
		for (int i = 0; i < o.worlds; ++i)
		{
			for (int k = 0; k < m.nq; ++k) column[k] = sim.qpos[size_t(k)*sim.n+i];
			fk.kinematics(column.data(),xpos.data(),xquat.data());
			const Pose base = origin(i);
			for (int b = 0; b < m.nb; ++b)
			{
				Pose pb;
				for (int k = 0; k < 3; ++k) pb.p[k] = xpos[3*b+k];
				for (int k = 0; k < 4; ++k) pb.q[k] = xquat[4*b+k];
				bodies[size_t(i)*m.nb+b] = base*pb;
			}
			for (int l = 0; l < nl; ++l)  // spec bodies are the URDF links in order
			{
				Pose rel;
				for (int k = 0; k < 3; ++k) rel.p[k] = float(m.spec_pos[3*l+k]);
				for (int k = 0; k < 4; ++k) rel.q[k] = float(m.spec_quat[4*l+k]);
				links[size_t(i)*nl+l] = bodies[size_t(i)*m.nb+m.spec_body[l]]*rel;
			}
		}
		auto& renderer = *app.m_renderer;
		for (auto& v : instances)
		{
			if (v.world < 0) continue;
			const Pose p = (v.link >= 0 ? links[size_t(v.world)*nl+v.link] : bodies[size_t(v.world)*m.nb-1-v.link])*v.local;
			renderer.write_single_instance_transform_to_cpu(demo::Vec(p.p[0],p.p[1],p.p[2]),demo::Quat(p.q[1],p.q[2],p.q[3],p.q[0]),v.id);
		}
		renderer.write_transforms();
		app.m_renderer->update_camera(2);
		app.draw_grid(DrawGridData(2));
		demo::renderScene(renderer);
		capture.save(frame);
		app.swap_buffer();
	}
};

void report(Sim& s, int frame)
{
	s.download();
	float sum = 0, low = 1e9f;
	for (int i = 0; i < s.n; ++i) { sum += s.pelvis(i); low = std::min(low,s.pelvis(i)); }
	std::printf("t %5.1f s: pelvis height %.3f (lowest %.3f)%s\n",frame/60.,sum/s.n,low,s.limp ? ", joints released" : "");
}

// Both backends from the same states: CPU threads and CUDA warps run one source, in a different summation order
int check(const Robot& r, const Options& o)
{
	Sim a(r.model,o.worlds,false,o.device,o.threads), b(r.model,o.worlds,true,o.device,0);
	double worst = 0;
	for (int f = 1; f <= 60; ++f)
	{
		if (f==o.pushAt) { a.push(f); b.push(f); }
		a.step();
		b.step();
		b.download();
		for (size_t k = 0; k < a.qpos.size(); ++k) worst = std::max(worst,double(std::fabs(a.qpos[k]-b.qpos[k])));
	}
	std::printf("CPU and CUDA after 60 frames (%d worlds): max |qpos| difference %.2e\n",o.worlds,worst);
	if (worst > 1e-2) { std::puts("CPU and CUDA disagree"); return 1; }
	std::puts("CPU and CUDA agree");
	return 0;
}

int run(const Options& o)
{
	Robot robot(o);
	std::printf("Unitree G1: %s\n",robot.model.summary().c_str());
	if (o.check) return check(robot,o);
	Sim sim(robot.model,o.worlds,o.cuda,o.device,o.threads);
	std::printf("%d world%s, %s backend%s, %d substeps at %d Hz\n",o.worlds,o.worlds==1 ? "" : "s",sim.name(),
				sim.gpu ? (" on " + sim.gpu->driver().device_name()).c_str() : (" with " + std::to_string(sim.cpu->threads()) + " threads").c_str(),
				substeps,60*substeps);
	std::ofstream dump;
	if (!o.dump.empty())
	{
		dump.open(o.dump,std::ios::binary);
		const int hdr[5] = {o.worlds,o.steps,robot.model.nq,robot.model.nv,robot.model.nu};
		dump.write((const char*)hdr,sizeof(hdr));
	}
	std::unique_ptr<Scene> scene;
	if (!o.headless) scene = std::make_unique<Scene>(o,robot);
	const auto start = demo::Clock::now();
	auto last = start, timed = start;
	int frame = 0;
	const int warmup = o.headless && o.steps>10 ? 10 : 0;
	while ((o.steps<0 || frame<o.steps) && (!scene || !scene->app.m_window->requested_exit()))
	{
		if (frame==o.pushAt || (scene && scene->pushKey)) sim.push(frame);
		if (frame==o.fallAt || (scene && scene->fallKey)) sim.setLimp(!sim.limp);
		if (scene)
		{
			scene->pushKey = scene->fallKey = false;
			scene->fly(demo::elapsed(last));
			last = demo::Clock::now();
		}
		if (dump.is_open() && frame==0)  // the initial state, after a push at frame 0
		{
			sim.download();
			dump.write((const char*)sim.qvel.data(),sim.qvel.size()*4);
			dump.write((const char*)sim.ctrl.data(),sim.ctrl.size()*4);
			dump.write((const char*)sim.qpos.data(),sim.qpos.size()*4);
		}
		sim.step();
		++frame;
		if (dump.is_open())
		{
			sim.download();
			dump.write((const char*)sim.qpos.data(),sim.qpos.size()*4);
		}
		if (scene)
		{
			scene->render(sim,frame);
			if (o.realtime) std::this_thread::sleep_until(start+std::chrono::duration<double>(frame/60.));
		}
		if (frame==warmup)
		{
			sim.sync();
			timed = demo::Clock::now();
		}
		if (frame%60==0) report(sim,frame);
	}
	sim.sync();
	if (frame > warmup)
	{
		const double ms = 1000*demo::elapsed(timed)/(frame-warmup);
		std::printf("%d frames, %d robot%s: %.3f ms per frame, %.2f M physics steps/s\n",frame,o.worlds,
					o.worlds==1 ? "" : "s",ms,1e-3*o.worlds*substeps/ms);
	}
	if (dump.is_open())
	{
		std::ofstream names(o.dump + ".names");
		for (int b = 0; b < robot.model.nb; ++b)
			names << robot.model.body_name[b] << " " << robot.model.body_qposadr[b] << " " << robot.model.body_dofadr[b] << " "
				  << robot.model.jnt_type[b] << "\n";
	}
	if (scene) scene->capture.finish();
	return 0;
}
} // namespace g1n

int main(int argc, char** argv)
{
	try
	{
		return g1n::run(g1n::parseOptions(argc,argv));
	}
	catch (const std::exception& e)
	{
		std::fprintf(stderr,"tds_g1_newton: %s\n",e.what());
		return 1;
	}
}
