// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "G1World.h"
#include "demo_viewer.h"
#include "opengl_urdf_visualizer.h"
#include "bullet4/collision/narrow_phase/raycast_info.h"
#include <cctype>

namespace g1
{
using Visualizer = OpenGLUrdfVisualizer<Algebra>;

struct Instance
{
	int id, body, link;
	Pose local;
};

struct Graphics : demo::InstanceBuffer
{
	std::vector<Instance> instances;

	Graphics(Visualizer& viz, World& w) : InstanceBuffer(viz.m_opengl_app)
	{
		const auto& o = w.o;
		auto& app = viz.m_opengl_app;
		demo::setupViewer(app,o);
		app.set_background_color(.6f,.7f,.85f);
		glClear(GL_COLOR_BUFFER_BIT);
		renderer.set_shadows(o.shadows);
		renderer.set_shadow_map_world_size(std::max(3.f,o.side()));
		auto& camera = *renderer.get_active_camera();
		camera.set_camera_up_axis(2);
		camera.set_camera_distance(std::max(3.2f,1.2f*o.side()));
		camera.set_camera_target_position(.2f,0,.7f);
		camera.set_camera_pitch(-20);
		camera.set_camera_yaw(40);

		// TDS loads each binary STL once. Reuse its mesh across all copies.
		struct Visual { int link, shape; Pose pose; demo::Vec color; };
		std::vector<Visual> visuals;
		for (int i = 0; i < w.model.links(); ++i)
			for (auto& v : w.model.link(i).urdf_visual_shapes)
			{
				const auto& mesh = v.geometry.mesh;
				const auto& rgb = w.model.urdf.materials.at(v.material_name).material_rgb;
				std::vector<int> ids;
				std::vector<demo::Vec> colors;
				if (!viz.load_stl_shapes(G1_ASSET_DIR "/" + mesh.file_name,ids,colors,
					demo::Vec(mesh.scale[0],mesh.scale[1],mesh.scale[2]),demo::Vec(rgb[0],rgb[1],rgb[2])))
					throw std::runtime_error("missing G1 mesh " + mesh.file_name);
				visuals.push_back({i,ids.at(0),{vec(v.origin_xyz),rotation(v.origin_rpy)},colors.at(0)});
			}
		int cube = app.register_cube_shape(1,1,1,-1,4);
		// TinyOpenGL3App's unit sphere has diameter one. Use a solid texture
		// so its default green checkerboard doesn't tint the ball or the feet.
		const unsigned char white[] = {255,255,255};
		int sphere = app.register_graphics_unit_sphere_shape(SPHERE_LOD_MEDIUM,renderer.register_texture(white,1,1));
		auto add = [&](int shape, demo::Vec color, demo::Vec size, int body, int link, Pose local, float alpha = 1.f) {
			int id = renderer.register_graphics_instance(shape,demo::Vec(0,0,0),demo::Quat(0,0,0,1),
														color,size,alpha,false);
			if (id < 0) throw std::runtime_error("graphics instance limit reached");
			instances.push_back({id,body,link,local});
		};
		auto robotPart = [&](int shape, int link, demo::Vec color, demo::Vec size, Pose local, float alpha) {
			for (int i = 0; i < o.worlds; ++i)
			{
				int flat = i*w.model.links()+link;
				// External TDS has one collision body per link. ABA also supplies
				// the poses of links without proxies, including --feet-only.
				add(shape,color,size,o.external ? w.linkBodies[flat] : -1,flat,local,alpha);
			}
		};
		for (auto& v : visuals) robotPart(v.shape,v.link,v.color,demo::Vec(1,1,1),v.pose,1);
		float half = .5f*o.side()+15;
		add(cube,demo::Vec(.55,.55,.55),demo::Vec(half,half,.01),0,-1,{b4_MakeVector3(0,0,-.01f)});
		for (auto& p : w.props)
		{
			if (p.level < 0)
				add(sphere,demo::Vec(.9,.2,.2),demo::Vec(2*ballRadius,2*ballRadius,2*ballRadius),p.id,-1,{});
			else
			{
				auto h = boxHalf();
				add(cube,p.level%2 ? demo::Vec(.95,.6,.2) : demo::Vec(.3,.6,.95),
					demo::Vec(h.x,h.y,h.z),p.id,-1,{});
			}
		}
		if (o.proxies)
			for (int i = 0; i < w.model.links(); ++i)
			{
				if (!w.model.collides(i,o.feetOnly)) continue;
				for (auto& c : w.model.link(i).urdf_collision_shapes)
				{
					bool ball = c.geometry.geom_type==tds::TINY_SPHERE_TYPE;
					float diameter = 2*c.geometry.sphere.radius;
					auto h = ball ? b4_MakeVector3(diameter,diameter,diameter) : .5f*vec(c.geometry.box.extents);
					robotPart(ball?sphere:cube,i,demo::Vec(1,.3,.3),demo::Vec(h.x,h.y,h.z),
							  {vec(c.origin_xyz),rotation(c.origin_rpy)},.45f);
				}
			}
		finishRegistration(o.cpuSync);
		check(cudaSetDevice(w.device));
	}

	void hostUpload(World& w)
	{
		w.narrow.readbackAllBodiesToCpu();
		auto bodies = w.narrow.getBodiesCpu();
		std::vector<float> links;
		if (!w.o.external) links = w.read(Art::ROBOT_LINKS);
		for (auto& v : instances)
		{
			Pose pose;
			if (v.body >= 0) pose = {bodies[v.body].m_pos,bodies[v.body].m_quat};
			else
			{
				auto* a = links.data()+7*v.link;
				pose = {w.origin(v.link/w.model.links())+b4_MakeVector3(a[0],a[1],a[2]),Quat(a[3],a[4],a[5],a[6])};
			}
			pose = pose * v.local;
			const auto& p = pose.pos;
			const auto& q = pose.q;
			renderer.write_single_instance_transform_to_cpu(demo::Vec(p.x,p.y,p.z),demo::Quat(q.x,q.y,q.z,q.w),v.id);
		}
		renderer.write_transforms();
	}
};

// Rebuilt on a device switch because the link pointers belong to the old GPU.
struct Transforms
{
	Graphics& g;
	World& w;
#ifndef B4_CPU
	b4_CudaArray<b4_cuda::RobotVisual> robots;
	b4_CudaArray<b4_cuda::RenderLink> bodies;
	b4_CudaArray<float4> staging;
#endif

	Transforms(Graphics& graphics, World& world) : g(graphics), w(world)
	{
#ifndef B4_CPU
		if (!g.buffer) return;
		auto* links = w.o.external ? nullptr : w.robots.getRobotArray(w.group,Art::ROBOT_LINKS);
		std::vector<b4_cuda::RobotVisual> rv;
		std::vector<b4_cuda::RenderLink> rb;
		for (auto& v : g.instances)
		{
			int slot = g.renderer.get_internal_instance_index(v.id);
			const auto& p = v.local.pos;
			const auto& q = v.local.q;
			float4 pos = make_float4(p.x,p.y,p.z,0), orn = make_float4(q.x,q.y,q.z,q.w);
			if (v.body >= 0) rb.push_back({v.body,slot+1,{0,0},pos,orn});
			else
			{
				auto origin = w.origin(v.link/w.model.links());
				rv.push_back({links+7*v.link,slot,0,make_float4(origin.x,origin.y,0,0),pos,orn});
			}
		}
		robots.resize(rv.size());
		if (!rv.empty()) robots.copyFromHostPointer(rv.data(),rv.size());
		bodies.resize(rb.size());
		bodies.copyFromHostPointer(rb.data(),rb.size());
		if (w.device != g.glDevice) staging.resize(2*g.instances.size());
#endif
	}

	~Transforms() { cudaSetDevice(w.device); }

	void sync()
	{
#ifndef B4_CPU
		if (g.buffer)
		{
			auto write = [&](float4* pos, float4* orn) {
				if (robots.size()) b4_cuda::SyncRobotVisualsToVbo(robots.getDeviceBuffer(),pos,orn,
													robots.size(),0,w.stream.handle);
				b4_cuda::SyncLinkedTransformsToVbo(w.narrow.getBodiesGpu(),bodies.getDeviceBuffer(),
													pos,orn,bodies.size(),0,w.stream.handle);
			};
			if (w.device == g.glDevice)
			{
				Graphics::Mapping mapped(g,w.stream.handle);
				write(mapped.pos,mapped.orn);
			}
			else
			{
				auto* data = staging.getDeviceBuffer();
				write(data,data+g.instances.size());
				w.sync();
				check(cudaSetDevice(g.glDevice));
				{
					Graphics::Mapping mapped(g,nullptr);
					check(cudaMemcpyPeer(mapped.pos,g.glDevice,data,w.device,staging.size()*sizeof(float4)));
				}
				check(cudaSetDevice(w.device));
			}
			return;
		}
#endif
		g.hostUpload(w);
	}
};

struct Mouse : demo::CameraControls
{
	int constraint = -1, robot = -1, link = -1;
	float distance = 0;
	Vec local;
	bool cycle = false;
	bool keys[128]{};

	explicit Mouse(TinyOpenGL3App& app) : CameraControls(app,true,.1f)
	{
		lookFromEye = true;
		auto keyboard = window.get_keyboard_callback();
		window.set_keyboard_callback2([this,keyboard](int key, int down) {
			if (key>=0 && key<128)
			{
				int k = std::tolower(key);
				if (k=='m' && down && !keys[k]) cycle = true;
				keys[k] = down;
			}
			if (keyboard) keyboard(key,down);
		});
	}

	void fly(double seconds)
	{
		int side = keys['d']-keys['a'], forward = keys['w']-keys['s'], up = keys['e']-keys['q'];
		if (!side && !forward && !up) return;
		float step = float(std::min(.1,seconds))*(window.is_modifier_key_pressed(TINY_KEY_SHIFT) ? 10 : 2);
		auto view = camera.get_camera_view_matrix2();
		demo::Vec target;
		camera.get_camera_target_position(target);
		for (int i=0; i<3; ++i) target[i] += step*(side*view[i*4]-forward*view[i*4+2]);
		camera.set_camera_target_position(target[0],target[1],target[2]+up*step);
	}

	void release(World& w)
	{
		if (robot>=0) w.robots.clearRobotPick();
		if (constraint>=0) w.pipeline.removeConstraintByUid(constraint);
		robot = link = constraint = -1;
	}

	void update(World& w)
	{
		if (!grabbing() || pickPressed) release(w);
		if (!grabbing()) return;
		Vec eye,dir;
		if (pickPressed)
		{
			if (!pressRay(eye,dir)) { cancelPick(); return; }
			b4_AlignedObjectArray<b4_RayInfo> rays;
			b4_AlignedObjectArray<b4_RayHit> hits;
			rays.push_back({eye,eye+dir*10000.f});
			hits.resize(1);
			auto& hit = hits[0];
			hit.m_hitBody = hit.m_hitResult2 = -1;
			hit.m_hitFraction = 1;
			w.pipeline.castRays(rays,hits);
			const int id = hit.m_hitBody;
			if (id<=0) { cancelPick(); return; }
			b4_RigidBodyData body;
			w.narrow.getInternalData()->m_bodyBufferGPU->copyToHostPointer(&body,1,id);
			distance = (hit.m_hitPoint-eye).length();
			local = b4_QuatRotate(body.m_quat.inverse(),hit.m_hitPoint-body.m_pos);
			const int copy = w.worlds.at(id);
			auto first = w.linkBodies.begin()+copy*w.model.links();
			auto end = first+w.model.links();
			auto it = std::find(first,end,id);
			if (it != end)
			{
				if (w.o.external) { cancelPick(); return; }
				robot = copy;
				link = int(it-first);
			}
			else
			{
				constraint = w.pipeline.createPoint2PointConstraint(id,0,&local.x,&hit.m_hitPoint.x,1e30f);
				w.pipeline.writeAllInstancesToGpu();
			}
		}
		if (!ray(x,y,eye,dir)) return;
		const auto target = eye+dir*distance;
		if (robot>=0) w.robots.setRobotPick(w.group,robot,link,&local.x,&target.x,20*9.81f*w.model.mass);
		else if (constraint>=0) w.pipeline.setConstraintPivotB(constraint,&target.x);
	}
};
} // namespace g1
