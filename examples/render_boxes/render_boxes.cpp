// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Metamorphysics Box-Box scene rendered with TinyOpenGL3App.
#include "BoxWorld.h"
#include "demo_viewer.h"

namespace
{
using namespace demo;
using boxes::World;

void benchmark(World& world)
{
	const auto& o = world.options;
	for (int i = 0; i < o.warmup; ++i) { world.moveIfRequested(); world.advance(); }
	world.synchronize();
	std::vector<double> samples;
	startProfile(o);
	auto start = Clock::now();
	for (int i = 0; i < o.steps; ++i)
	{
		auto before = Clock::now();
		world.moveIfRequested();
		world.advance();
		world.synchronize();
		samples.push_back(1000 * elapsed(before));
	}
	finishProfile(o, o.steps, elapsed(start), "render_boxes");
	if (!samples.empty())
	{
		std::sort(samples.begin(), samples.end());
		auto percentile = [&](double p) {
			double index = p * (samples.size() - 1);
			size_t lo = size_t(index);
			return samples[lo] + (samples[size_t(std::ceil(index))] - samples[lo]) * (index - lo);
		};
		double sum = 0;
		for (double ms : samples) sum += ms;
		std::printf("%d measured frames after %d warmup: %.3f ms/frame, %.2f physics frames/s; median %.3f, p95 %.3f ms\n",
					o.steps, o.warmup, sum / o.steps, 1000.0 * o.steps / sum, percentile(.5), percentile(.95));
	}
}

struct Instances : InstanceBuffer
{
#ifndef B4_CPU
	int generation = 0;
	std::vector<std::unique_ptr<b4_CudaArray<int>>> slots;
	b4_CudaArray<float4> staging;
#endif

	Instances(TinyOpenGL3App& app, const Options& o) : InstanceBuffer(app)
	{
		auto& camera = *renderer.get_active_camera();
		float wx = (o.x - 1) * 2.2f + 3, wz = (o.z - 1) * 2.2f + 3, h = o.y * 2.f;
		float radius = 0.5f * std::sqrt(wx * wx + wz * wz + h * h);
		camera.set_camera_up_axis(1);
		camera.set_camera_target_position(wx * .5f * o.scale, h * .5f * o.scale, wz * .5f * o.scale);
		camera.set_camera_distance(o.scale * std::max(8.f, 2.1f * radius));
		camera.set_camera_pitch(-25);
		camera.set_camera_yaw(35);
		camera.set_camera_frustum_near(camera.get_camera_frustum_near() * o.scale);
		camera.set_camera_frustum_far(std::max(camera.get_camera_frustum_far(), 4 * radius) * o.scale);

		const int cube = app.register_cube_shape(1, 1, 1, -1, 4);
		const Vec palette[] = {{.9f,.3f,.3f}, {.3f,.9f,.3f}, {.3f,.7f,.9f}, {.9f,.85f,.3f}};
		ids.reserve(o.boxes() + 1);
		for (int i = 0; i <= o.boxes(); ++i)
		{
			const float size = i ? o.scale : o.ground();
			ids.push_back(renderer.register_graphics_instance(cube, Vec(0,0,0), Quat(0,0,0,1),
				i ? palette[i & 3] : Vec(.35f,.35f,.4f), Vec(size,size,size), 1, false));
		}
		finishRegistration(o.cpuSync);
	}

	void sync(World& world)
	{
#ifndef B4_CPU
		if (buffer)
		{
			check(cudaSetDevice(glDevice));
			if (generation != world.generation)
			{
				slots.clear();
				for (auto& part : world.parts)
				{
					if (world.parts.size() > 1)
					{
						auto table = std::make_unique<b4_CudaArray<int>>(nullptr, part->ids.size());
						table->copyFromHostPointer(part->ids.data(), part->ids.size());
						slots.push_back(std::move(table));
					}
					if (part->device != glDevice)
					{
						staging.reserve(2 * part->ids.size());
						part->select();
						part->packed.resize(2 * part->ids.size());
						check(cudaSetDevice(glDevice));
					}
				}
				generation = world.generation;
			}
			auto& first = *world.parts.front();
			auto stream = first.device == glDevice ? first.stream.handle : nullptr;
			Mapping mapping(*this, stream);
			auto* pos = mapping.pos;
			auto* orn = mapping.orn;
			for (size_t i = 0; i < world.parts.size(); ++i)
			{
				auto& part = *world.parts[i];
				int n = int(part.ids.size());
				if (part.device == glDevice)
				{
					// When GL is not the first simulation device, finish this slab before
					// the default GL stream scatters to the same shared slots.
					if (!stream) part.synchronize();
					if (world.parts.size() == 1)
						b4_cuda::SyncBodyTransformsToVbo(part.narrow.getBodiesGpu(), pos, orn, n, 0, stream);
					else
						b4_cuda::PackTransforms(part.narrow.getBodiesGpu(), slots[i]->getDeviceBuffer(), pos, orn, n, 0, stream);
				}
				else
				{
					part.select();
					auto* src = part.packed.getDeviceBuffer();
					b4_cuda::SyncBodyTransformsToVbo(part.narrow.getBodiesGpu(), src, src + n, n, 0, part.stream.handle);
					part.synchronize();
					check(cudaSetDevice(glDevice));
					auto* dst = world.parts.size() == 1 ? pos : staging.getDeviceBuffer();
					check(cudaMemcpyPeerAsync(dst, glDevice, src, part.device, 2 * n * sizeof(float4), stream));
					if (world.parts.size() > 1)
						b4_cuda::ScatterTransforms(dst, dst + n, slots[i]->getDeviceBuffer(), pos, orn, n, 0, stream);
					// The next physics frame may reuse the remote packed buffer.
					check(cudaStreamSynchronize(stream));
				}
			}
			return;
		}
#endif
		upload(world.readback());
	}
};

struct Mouse : CameraControls
{
	World& world;
	float distance = 0;
	int picked = -1;

	Mouse(TinyOpenGL3App& app, World& scene)
		: CameraControls(app, scene.options.picking, scene.options.scale), world(scene)
	{
#ifndef B4_CPU
		auto keyboard = window.get_keyboard_callback();
		window.set_keyboard_callback2([this, keyboard](int key, int state) {
			if ((key == 'm' || key == 'M') && state) world.cycle = true;
			else if (keyboard) keyboard(key, state);
		});
#endif
	}

	void update()
	{
		if (!grabbing() || pickPressed)
		{
			if (picked >= 0)
				for (auto& part : world.parts)
				{
					if (part->constraint < 0) continue;
					part->select();
					part->pipeline.removeConstraintByUid(part->constraint);
					part->constraint = -1;
				}
			picked = -1;
			if (!grabbing()) return;
		}
		b4_Vector3 origin, direction;
		if (pickPressed)
		{
			if (!pressRay(origin, direction)) { cancelPick(); return; }
			b4_AlignedObjectArray<b4_RayInfo> rays;
			b4_AlignedObjectArray<b4_RayHit> hits;
			rays.push_back({origin, origin + direction * (10000 * world.options.scale)});
			hits.resize(1);
			float nearest = 1;
			b4_Vector3 point;
			for (auto& part : world.parts)
			{
				part->select();
				auto& hit = hits[0];
				hit.m_hitBody = hit.m_hitResult2 = -1;
				hit.m_hitFraction = 1;
				part->pipeline.castRays(rays, hits);
				if (hit.m_hitBody >= 0 && hit.m_hitFraction < nearest)
				{
					nearest = hit.m_hitFraction;
					picked = part->ids[hit.m_hitBody];
					point = hit.m_hitPoint;
				}
			}
			if (picked <= 0) { cancelPick(); return; }
			distance = (point - origin).length();
			const auto anchor = point + b4_MakeVector3(0, world.options.ground(), 0);
			// A boundary box needs the drag constraint on both copies.
			for (auto& part : world.parts)
			{
				auto it = std::find(part->ids.begin(), part->ids.end(), picked);
				if (it == part->ids.end()) continue;
				part->select();
				int id = int(it - part->ids.begin());
				b4_RigidBodyData body;
				part->narrow.getInternalData()->m_bodyBufferGPU->copyToHostPointer(&body, 1, id);
				const auto local = b4_QuatRotate(body.m_quat.inverse(), point - body.m_pos);
				part->constraint = part->pipeline.createPoint2PointConstraint(id, 0, &local.x, &anchor.x, 1e30f);
				part->pipeline.writeAllInstancesToGpu();
			}
		}
		if (picked > 0 && ray(x, y, origin, direction))
		{
			auto point = origin + direction * distance;
			point.y += world.options.ground();
			for (auto& part : world.parts)
			{
				if (part->constraint < 0) continue;
				part->select();
				part->pipeline.setConstraintPivotB(part->constraint, &point.x);
			}
		}
	}
};

void runViewer(World& world)
{
	const auto& o = world.options;
	std::string title = "Metamorphysics - Box-Box, " + std::to_string(o.boxes() + 1) + " bodies";
	if (o.pathTracer) title += " | path tracer";
	Viewer app(title, o, o.boxes() + 17);
	Instances instances(app, o);
	auto updateTitle = [&]() {
		std::string label = title;
#ifdef B4_CPU
		label += " | CPU";
#else
		for (int device : world.devices) label += " | GPU " + std::to_string(device);
#endif
		app.m_window->set_window_title(label.c_str());
	};
	updateTitle();
	Mouse mouse(app, world);
	FrameCapture capture(o);
	std::puts("Left-drag to orbit, middle-drag to pan, wheel to zoom, right-drag to pull a box. Esc exits.");
	int frame = 0;
	double stepSeconds = 0;
	startProfile(o);
	auto& profile = ProfileCollector::get();
	auto started = Clock::now();
	while (!app.m_window->requested_exit())
	{
		auto before = Clock::now();
		if (o.steps != 0)
		{
			profile.enterZone("Picking");
			if (world.moveIfRequested())
			{
				updateTitle();
				mouse.cancelPick();
				mouse.picked = -1;
			}
			mouse.update();
			profile.leaveZone();
			profile.enterZone("Physics");
			world.advance();
			profile.leaveZone();
			++frame;
		}
		profile.enterZone("Transform sync");
		instances.sync(world);
		profile.leaveZone();
		stepSeconds += elapsed(before);

		profile.enterZone("Render submission");
		app.m_renderer->update_camera(1);
		app.draw_grid(DrawGridData(1));
		app.render();
		profile.leaveZone();
		profile.enterZone("Swap buffers");
		capture.save(frame);
		app.swap_buffer();
		profile.leaveZone();
		if (frame == 1) b4_ResetCudaReadbackCounters();
		if (frame == o.steps) break;
		if (o.orbit)
		{
			auto* camera = app.m_renderer->get_active_camera();
			camera->set_camera_yaw(camera->get_camera_yaw() + o.orbit / o.fps);
		}
	}
	world.synchronize();
	double wall = elapsed(started);
	capture.finish();
	finishProfile(o, frame, wall, "render_boxes");
	if (frame)
		std::printf("%d frames in %.2f s (%.2f fps); step+sync %.3f ms/frame\n",
					frame, wall, frame / wall, 1000 * stepSeconds / frame);
#ifndef B4_CPU
	if (frame > 1)
		std::printf("device-to-host per frame: %.1f copies, %.0f bytes\n",
					double(b4_GetCudaReadbackCalls()) / (frame - 1), double(b4_GetCudaReadbackBytes()) / (frame - 1));
#endif
}
} // namespace

int main(int argc, char** argv)
{
	try
	{
		auto o = parseOptions(argc, argv);
#ifdef B4_CPU
		std::puts("simulating on: CPU");
#endif
		std::printf("%d x %d x %d = %d boxes + ground, scale %g, %s, cell %g, grid (%d, %d, %d)\n",
					o.x, o.y, o.z, o.boxes(), o.scale, o.broadphase.c_str(), o.cell * o.scale, o.grid[0], o.grid[1], o.grid[2]);
		if (o.solver != "pgs")
			std::printf("%s, %g Hz, %d steps/frame, dt = %g s\n", o.solver.c_str(), o.fps, o.substeps, o.dt());
		else
		{
			if (o.classic) std::printf("PGS classic, %d iterations", o.iterations);
			else std::printf("PGS, %d substeps, %d push, %d relax", o.solverSubsteps, o.pushIterations, o.relaxIterations);
			std::printf("%s, %s batching, %g Hz, %d steps/frame, dt = %g s\n",
					o.nesterov ? ", Nesterov" : "", o.batching.c_str(), o.fps, o.substeps, o.dt());
		}
		World world(o);
		if (o.headless) benchmark(world);
		else runViewer(world);
		world.report();
		return 0;
	}
	catch (const std::exception& e)
	{
		std::fprintf(stderr, "render_boxes: %s\n", e.what());
		return 1;
	}
}
