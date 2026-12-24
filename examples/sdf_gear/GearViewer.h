// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "GearBoard.h"
#include "demo_viewer.h"

namespace gears
{
using demo::Vec;
using demo::Quat;
using demo::check;

struct Instances : demo::InstanceBuffer
{
	int registerMesh(const Mesh& mesh)
	{
		return renderer.register_shape(mesh.vertices.data(), int(mesh.vertices.size()/9),
									   mesh.indices.data(), int(mesh.indices.size()));
	}

	Instances(TinyOpenGL3App& app, const Board& b) : InstanceBuffer(app)
	{
		const auto& l = b.layout;
		const auto& o = b.options;
		app.set_background_color(.12f,.14f,.17f);
		glClear(GL_COLOR_BUFFER_BIT); // The window already cleared frame one with its default color.
		auto& camera = *renderer.get_active_camera();
		camera.set_camera_up_axis(1);
		camera.set_camera_target_position(0, 2 + height*o.above/2, 0);
		// Leave a margin at the nearer edge of the tilted board.
		camera.set_camera_distance(std::max(3.2*l.extent.y/3.4, 5.*o.height/o.width*l.extent.x/7.8));
		camera.set_camera_pitch(-7);
		camera.set_camera_yaw(172);

		const Vec colors[] = {{.93,.63,.31}, {.27,.73,.73}, {.82,.87,.90}, {.89,.47,.29}, {.36,.72,.70},
							  {.93,.65,.34}, {.78,.84,.89}, {.28,.70,.71}, {.90,.48,.30}, {.94,.69,.36}};
		const Vec backing(.32,.35,.38), unit(1,1,1);
		auto instance = [&](int mesh, const b4_Vector3& p, double a, const Vec& color, const Vec& scale) {
			return renderer.register_graphics_instance(mesh, Vec(p.x,p.y,p.z),
				Quat(0,0,std::sin(a/2),std::cos(a/2)), color, scale, 1, false);
		};

		int cube = app.register_cube_shape(1,1,1,-1,4);
		for (auto& pos : l.boards)
			ids.push_back(instance(cube, pos, 0, backing, Vec(l.boardHalf.x,l.boardHalf.y,l.boardHalf.z)));
		int gear = registerMesh(b.shape.gear);
		for (int i = 0; i < l.singles; ++i)
		{
			const auto& g = l.gears[i];
			auto color = i < l.trains ? colors[i % o.count % 10] : Vec(.96,.80,.30);
			ids.push_back(instance(gear, g.center, g.angle(), color, unit));
		}
		if (o.behind)
		{
			Mesh shaft;
			shaft.append(b.shape.gear, depth/2);
			shaft.append(b.shape.gear,-depth/2);
			shaft.cylinder(-depth/2,depth/2);
			int compound = registerMesh(shaft);
			for (int i = l.singles; i < int(l.gears.size()); ++i)
			{
				const auto& g = l.gears[i];
				ids.push_back(instance(compound, g.center, g.angle(), Vec(.62,.52,.85), unit));
			}
		}
		// These static decorations follow the body transforms in the VBO.
		Mesh peg;
		peg.cylinder(-.28f,.17f);
		int pin = registerMesh(peg);
		for (int i = 0; i < l.singles; ++i)
			instance(pin, l.gears[i].center, 0, Vec(.18,.20,.23), unit);
		if (o.above)
		{
			int bracket = app.register_cube_shape(1,1,1,-1,4);
			for (int i = l.trains; i < l.singles; ++i)
				instance(bracket, l.gears[i].center + b4_MakeVector3(0,0,-.38f), 0,
						 backing, Vec(.3,height/2-l.boardHalf.y+.1,l.boardHalf.z));
		}
		finishRegistration(o.cpuSync);
		// Registering the GL buffer can switch to a different CUDA device.
		check(cudaSetDevice(b.device));
	}

	void sync(Board& b)
	{
#ifndef B4_CPU
		const int n = b.layout.bodies();
		if (buffer && glDevice == b.device)
		{
			Mapping mapped(*this,b.stream.handle);
			b4_cuda::SyncBodyTransformsToVbo(b.narrow.getBodiesGpu(), mapped.pos, mapped.orn, n, 0, b.stream.handle);
			return;
		}
		if (buffer)
		{
			// Keep positions and orientations separate across the static pegs.
			b.packed.resize(2*n);
			auto* src = b.packed.getDeviceBuffer();
			b4_cuda::SyncBodyTransformsToVbo(b.narrow.getBodiesGpu(), src, src+n, n, 0, b.stream.handle);
			b.synchronize();
			check(cudaSetDevice(glDevice));
			{
				Mapping mapped(*this,nullptr);
				check(cudaMemcpyPeer(mapped.pos,glDevice,src,b.device,n*sizeof(float4)));
				check(cudaMemcpyPeer(mapped.orn,glDevice,src+n,b.device,n*sizeof(float4)));
			}
			check(cudaSetDevice(b.device));
			return;
		}
#endif
		upload(b.readback());
	}
};

// Picking tests the gear plane against its tooth outline. An opaque board
// between the camera and a gear must block that gear even through tooth gaps.
inline float nearestBoard(const Layout& l, const b4_Vector3& origin, const b4_Vector3& dir)
{
	float nearest = INFINITY;
	for (auto center : l.boards)
	{
		auto p = center - origin;
		float enter = 0, leave = nearest;
		for (int axis = 0; axis < 3 && enter <= leave; ++axis)
		{
			const float h = l.boardHalf[axis];
			if (std::abs(dir[axis]) < 1e-8f)
			{
				if (std::abs(p[axis]) > h) leave = -1;
				continue;
			}
			float a = (p[axis]-h)/dir[axis], b = (p[axis]+h)/dir[axis];
			enter = std::max(enter, std::min(a,b));
			leave = std::min(leave, std::max(a,b));
		}
		if (enter <= leave) nearest = enter;
	}
	return nearest;
}

struct Picker : demo::CameraControls
{
	GearDrag drag;
	float faceZ = 0;
	bool cycle = false;

	explicit Picker(TinyOpenGL3App& app) : CameraControls(app)
	{
#ifndef B4_CPU
		auto keyboard = window.get_keyboard_callback();
		window.set_keyboard_callback2([this, keyboard](int key, int state) {
			if ((key == 'm' || key == 'M') && state) cycle = true;
			else if (keyboard) keyboard(key, state);
		});
#endif
	}

	void pick(Board& b, const b4_Vector3& origin, const b4_Vector3& dir)
	{
		const auto& l = b.layout;
		const auto* bodies = b.readback() + l.body(0);
		float nearest = nearestBoard(l,origin,dir), r = 0;
		int hit = -1;
		for (int i = 0; i < int(l.gears.size()); ++i)
		{
			const auto& body = bodies[i];
			// Intersect the visible face, which can project well away from
			// the gear's midplane at an oblique view. A shaft has two gears.
			const bool compound = i >= l.singles;
			for (int end = 0; end < (compound ? 2 : 1); ++end)
			{
				float offset = compound ? (end ? -depth/2 : depth/2) : 0;
				float z = body.m_pos.z + offset - std::copysign(b.shape.half[2],dir.z);
				float t = (z-origin.z)/dir.z;
				if (t < 0 || t >= nearest) continue;
				auto p = b4_QuatRotate(body.m_quat.inverse(), origin+t*dir-body.m_pos);
				float distance = std::hypot(p.x,p.y);
				if (distance < shaftRadius || distance > radius || !b.shape.contains(p.x,p.y)) continue;
				hit = i;
				nearest = t;
				faceZ = z;
				r = distance;
			}
		}
		if (hit < 0) { cancelPick(); return; }
		auto delta = origin + nearest*dir - l.gears[hit].center;
		drag.start(b, hit, std::atan2(delta.y,delta.x), r);
	}

	void update(Board& b)
	{
		if (!grabbing() || pickPressed) drag.release(b);
		if (!grabbing()) return;
		b4_Vector3 origin, dir;
		if (pickPressed)
		{
			if (!pressRay(origin,dir) || std::abs(dir.z) < 1e-8f) { cancelPick(); return; }
			pick(b,origin,dir);
		}
		if (drag.uid < 0 || !ray(x,y,origin,dir) || std::abs(dir.z) < 1e-8f) return;
		auto center = b.layout.gears[drag.index].center;
		float t = (faceZ-origin.z)/dir.z;
		auto p = origin+t*dir-center;
		if (t >= 0 && std::hypot(p.x,p.y) > .1) drag.target = std::atan2(p.y,p.x);
	}
};
} // namespace gears
