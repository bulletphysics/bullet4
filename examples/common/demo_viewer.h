// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "viewer_options.h"
#include "demo_physics.h"
#include "profile_zones.h"
#include "bullet4/collision/narrow_phase/shared/rigid_body_data.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <csignal>
#include <filesystem>
#include <memory>
#include <vector>

#include "visualizer/opengl/tiny_opengl3_app.h"
#include "visualizer/opengl/tiny_path_tracer.h"
#include "visualizer/opengl/tiny_gl_instance_renderer_internal_data.h"
#include "stb_image/stb_image_write.h"
#ifndef B4_CPU
#include <cuda_gl_interop.h>
#include "render_sync_cuda.h"
#endif

namespace demo
{
using Clock = std::chrono::steady_clock;
using Vec = TINY::TinyVector3f;
using Quat = TINY::TinyQuaternionf;
namespace fs = std::filesystem;

inline double elapsed(Clock::time_point start)
{
	return std::chrono::duration<double>(Clock::now() - start).count();
}


using b4_cuda_example::ProfileCollector;

inline void startProfile(const ViewerOptions& options)
{
	if (!options.profile) return;
	ProfileCollector::get().install([]() {
		if (!b4_Capturing()) cudaDeviceSynchronize();
	});
}

inline void finishProfile(const ViewerOptions& o, int frames, double seconds, const char* label)
{
	if (!o.profile) return;
	auto& profile = ProfileCollector::get();
	if (frames) profile.dump(label, frames, seconds, "frame", true, o.tables);
	profile.uninstall();
}


#ifndef B4_CPU
// ProfileCollector calls these on the thread that steps the simulation. Record
// markers on that same stream, including inside a captured CUDA graph.
inline thread_local cudaStream_t profileStream = nullptr;

inline bool capturing()
{
	cudaStreamCaptureStatus status;
	check(cudaStreamIsCapturing(profileStream, &status));
	return status != cudaStreamCaptureStatusNone;
}

inline void* mark()
{
	cudaEvent_t event;
	check(cudaEventCreate(&event));
	if (capturing()) check(cudaEventRecordWithFlags(event,profileStream,cudaEventRecordExternal));
	else check(cudaEventRecord(event,profileStream));
	return event;
}

inline int gpuElapsed(void* from, void* to, double* seconds, bool wait)
{
	auto start = static_cast<cudaEvent_t>(from), end = static_cast<cudaEvent_t>(to);
	if (wait) check(cudaEventSynchronize(end));
	float ms;
	auto result = cudaEventElapsedTime(&ms,start,end);
	if (result == cudaErrorNotReady && !wait) return 0;
	check(result);
	*seconds = ms*.001;
	return 1;
}
#endif

inline void startTiming(const ViewerOptions& options, cudaStream_t stream, bool gpuProfile)
{
#ifndef B4_CPU
	if (gpuProfile)
	{
		profileStream = stream;
		static const b4_cuda_example::GpuMarkers markers = {
			mark, gpuElapsed, [](void* e) { cudaEventDestroy(static_cast<cudaEvent_t>(e)); }, capturing};
		demo::ProfileCollector::get().install(nullptr,nullptr,&markers);
		return;
	}
#endif
	startProfile(options);
}

inline int eglDevice()
{
	const char* device = std::getenv("B4_VIEWER_EGL_DEVICE");
	if (!device) return -1;
#ifdef TINY_USE_EGL
	return std::stoi(device);
#else
	throw std::runtime_error("this TinyOpenGL3App build has no EGL support");
#endif
}


inline void setupViewer(TinyOpenGL3App& app, const ViewerOptions& o)
{
	if (!app.set_vsync(o.vsync)) std::fprintf(stderr, "Could not set the requested vsync mode\n");
	if (o.pathTracer)
	{
		const char* device = std::getenv("B4_PATHTRACER_CUDA_DEVICE");
		app.m_renderer->enable_path_tracer(true, device ? std::stoi(device) : std::max(0, eglDevice()));
		app.m_renderer->get_path_tracer().scale = o.traceScale;
	}
}

inline void renderScene(TinyGLInstancingRenderer& renderer)
{
	bool tracing = renderer.path_tracer_enabled();
	renderer.render_scene();
	if (tracing && !renderer.path_tracer_enabled())
		throw std::runtime_error(renderer.get_path_tracer().last_error());
}

struct Viewer : TinyOpenGL3App
{
	Viewer(const std::string& title, const ViewerOptions& o, int capacity)
		: TinyOpenGL3App(title.c_str(), o.width, o.height, true, eglDevice() >= 0 ? 2 : 0,
						 eglDevice(), capacity, 1024 * 1024)
	{
		m_renderer->init();
		set_up_axis(1);
		setupViewer(*this,o);
	}

	void render() { renderScene(*m_renderer); }
};

// Register body instances first, in body order. Extra graphics (e.g. pegs)
// share the VBO but are never overwritten by transform synchronization.
struct InstanceBuffer
{
	TinyGLInstancingRenderer& renderer;
	std::vector<int> ids;
#ifndef B4_CPU
	cudaGraphicsResource_t buffer = nullptr;
	int glDevice = 0;
#endif

	explicit InstanceBuffer(TinyOpenGL3App& app) : renderer(*app.m_renderer) {}
	InstanceBuffer(const InstanceBuffer&) = delete;
	InstanceBuffer& operator=(const InstanceBuffer&) = delete;

	void finishRegistration(bool cpuSync)
	{
		renderer.rebuild_graphics_instances();
		renderer.write_transforms();
		for (int i = 0; i < int(ids.size()); ++i)
			if (renderer.get_internal_instance_index(ids[i]) != i)
				throw std::runtime_error("renderer reordered body instances");

#ifndef B4_CPU
		// Use the linked CUDA runtime and the simulation stream. TinyOpenGL3App's
		// legacy cuda_map_vbo() dynamically loads a fixed toolkit path on Linux.
		if (!cpuSync)
		{
			unsigned int count = 0;
			auto result = cudaGLGetDevices(&count, &glDevice, 1, cudaGLDeviceListCurrentFrame);
			if (result == cudaSuccess && count)
			{
				check(cudaSetDevice(glDevice));
				result = cudaGraphicsGLRegisterBuffer(&buffer, renderer.get_internal_data()->m_vbo,
													  cudaGraphicsRegisterFlagsNone);
			}
			if (result != cudaSuccess || !count)
			{
				std::fprintf(stderr, "CUDA/OpenGL registration failed (%s), using CPU sync\n", cudaGetErrorString(result));
				cudaGetLastError();
				buffer = nullptr;
			}
		}
		std::printf("transform sync: %s\n", buffer ? "CUDA/OpenGL interop" : "CPU read-back");
#endif
	}

	~InstanceBuffer()
	{
#ifndef B4_CPU
		if (buffer)
		{
			cudaSetDevice(glDevice);
			cudaGraphicsUnregisterResource(buffer);
		}
#endif
	}

#ifndef B4_CPU
	struct Mapping
	{
		cudaGraphicsResource_t buffer;
		cudaStream_t stream;
		float4 *pos, *orn;
		Mapping(InstanceBuffer& owner, cudaStream_t s) : buffer(owner.buffer), stream(s)
		{
			check(cudaGraphicsMapResources(1, &buffer, stream));
			void* base = nullptr;
			size_t bytes = 0;
			auto result = cudaGraphicsResourceGetMappedPointer(&base, &bytes, buffer);
			// TinyGLInstancingRenderer packs vec4[N] positions and then quaternions after the vertices.
			const auto* data = owner.renderer.get_internal_data();
			const size_t offset = data->m_maxShapeCapacityInBytes;
			const size_t count = data->m_totalNumInstances;
			if (result != cudaSuccess || bytes < offset + 2 * count * sizeof(float4))
			{
				cudaGraphicsUnmapResources(1, &buffer, stream);
				check(result);
				throw std::runtime_error("instance buffer too small");
			}
			pos = reinterpret_cast<float4*>(static_cast<char*>(base) + offset);
			orn = pos + count;
		}
		~Mapping() { cudaGraphicsUnmapResources(1, &buffer, stream); }
		Mapping(const Mapping&) = delete;
		Mapping& operator=(const Mapping&) = delete;
	};
#endif
	void upload(const b4_RigidBodyData* bodies)
	{
		for (size_t i = 0; i < ids.size(); ++i)
		{
			const auto& p = bodies[i].m_pos;
			const auto& q = bodies[i].m_quat;
			renderer.write_single_instance_transform_to_cpu(Vec(p.x,p.y,p.z), Quat(q.x,q.y,q.z,q.w), ids[i]);
		}
		renderer.write_transforms();
	}
};


struct CameraControls
{
	TinyWindowInterface& window;
	TinyGLInstancingRenderer& renderer;
	TinyCamera& camera;
	enum class Gesture { Idle, Orbit, Pan, Zoom, Pick };
	Gesture gesture = Gesture::Idle;
	float x = 0, y = 0, pressX = 0, pressY = 0;
	bool pickPressed = false, lookFromEye = false;
	float minDistance;

	CameraControls(TinyOpenGL3App& app, bool picking = true, float scale = 1)
		: window(*app.m_window), renderer(*app.m_renderer), camera(*renderer.get_active_camera()), minDistance(scale)
	{
		window.set_mouse_button_callback2([this, picking](int button, int down, float mx, float my) {
			// TinyOpenGL3App reports left, middle, right as 0, 1, 2.
			// A right press takes over even if the previous button is still down.
			if (button == 2)
			{
				if (!down)
				{
					if (grabbing() || gesture == Gesture::Zoom) gesture = Gesture::Idle;
					pickPressed = false;
					return;
				}
				const bool zoom = window.is_modifier_key_pressed(TINY_KEY_CONTROL) ||
								  window.is_modifier_key_pressed(TINY_KEY_ALT);
				gesture = zoom ? Gesture::Zoom : (picking ? Gesture::Pick : Gesture::Idle);
				// A single event pump can deliver the press and several moves.
				pressX = mx;
				pressY = my;
				pickPressed = grabbing();
			}
			else
			{
				if (grabbing() || gesture == Gesture::Zoom || (button != 0 && button != 1)) return;
				const auto action = button == 0 ? Gesture::Orbit : Gesture::Pan;
				if (!down)
				{
					if (gesture == action) gesture = Gesture::Idle;
					return;
				}
				gesture = action;
			}
			x = mx;
			y = my;
		});
		window.set_mouse_move_callback2([this](float mx, float my) {
			float dx = mx - x, dy = my - y;
			x = mx;
			y = my;
			if (gesture == Gesture::Orbit)
			{
				Vec eye;
				if (lookFromEye) camera.get_camera_position(eye);
				camera.set_camera_yaw(camera.get_camera_yaw() + dx * (lookFromEye ? -.4f : .4f));
				camera.set_camera_pitch(std::clamp(camera.get_camera_pitch() - dy * .4f, -89.f, 89.f));
				if (lookFromEye)
				{
					Vec moved, target;
					camera.get_camera_position(moved);
					camera.get_camera_target_position(target);
					target += eye - moved;
					camera.set_camera_target_position(target[0],target[1],target[2]);
				}
			}
			else if (gesture == Gesture::Pan && renderer.get_screen_height() > 0)
			{
				auto view = camera.get_camera_view_matrix2();
				auto proj = camera.get_camera_projection_matrix2();
				float scale = 2 * camera.get_camera_distance() / (proj[5] * renderer.get_screen_height());
				Vec target;
				camera.get_camera_target_position(target);
				for (int i = 0; i < 3; ++i) target[i] += (dy * view[4*i+1] - dx * view[4*i]) * scale;
				camera.set_camera_target_position(target[0], target[1], target[2]);
			}
			else if (gesture == Gesture::Zoom) dolly(std::exp(-(dx + dy) * .005f));
		});
		window.set_wheel_callback2([this](float, float dy) {
			if (dy == 0.f) return;
			const float steps = std::clamp((std::fabs(dy) >= 50.f) ? (dy * 0.01f) : (dy * 0.1f), -3.f, 3.f);
			dolly(std::pow(1.1f, -steps));
		});
	}

	~CameraControls()
	{
		window.set_keyboard_callback2(nullptr);
		window.set_mouse_button_callback2(nullptr);
		window.set_mouse_move_callback2(nullptr);
		window.set_wheel_callback2(nullptr);
	}

	void dolly(float factor)
	{
		camera.set_camera_distance(std::max(minDistance, factor * camera.get_camera_distance()));
	}


	bool grabbing() const { return gesture == Gesture::Pick; }

	void cancelPick()
	{
		if (grabbing()) gesture = Gesture::Idle;
		pickPressed = false;
	}

	bool pressRay(b4_Vector3& origin, b4_Vector3& direction)
	{
		pickPressed = false;
		return ray(pressX, pressY, origin, direction);
	}

	bool ray(float mx, float my, b4_Vector3& origin, b4_Vector3& direction) const
	{
		const int w = renderer.get_screen_width(), h = renderer.get_screen_height();
		if (w < 1 || h < 1) return false;

		// Invert the camera's symmetric perspective using the view matrix rows.
		auto view = camera.get_camera_view_matrix2();
		auto proj = camera.get_camera_projection_matrix2();
		const float u = (2 * mx / w - 1) / proj[0], v = (1 - 2 * my / h) / proj[5];
		Vec eye;
		camera.get_camera_position(eye);
		direction = b4_MakeVector3(0, 0, 0);
		for (int i = 0; i < 3; ++i) direction[i] = view[4*i]*u + view[4*i+1]*v - view[4*i+2];
		origin = b4_MakeVector3(eye[0], eye[1], eye[2]) + direction * camera.get_camera_frustum_near();
		direction.normalize();

		return true;
	}
};

// Read the actual back buffer once, before swapping, even when a screenshot and
// a movie frame coincide. Normal rendering never reads pixels back.
class FrameCapture
{
	const ViewerOptions& options;
	std::vector<unsigned char> pixels;
	FILE* pipe = nullptr;
	int width = 0, height = 0;

	void startVideo()
	{
		auto path = fs::absolute(options.video);
		if (path.extension() != ".mp4" || fs::exists(path))
			throw std::invalid_argument("--video requires a new .mp4 file");
		fs::create_directories(path.parent_path());
		std::string file;
#ifdef _WIN32
		if (path.string().find_first_of("\"%!\r\n") != std::string::npos)
			throw std::invalid_argument("unsupported character in video path");
		file = "\"" + path.string() + "\"";
#else
		file = "'";
		for (char c : path.string()) file += c == '\'' ? "'\\''" : std::string(1, c);
		file += "'";
		std::signal(SIGPIPE, SIG_IGN);
#endif
		const auto command = "ffmpeg -nostdin -loglevel error -n -f rawvideo -pix_fmt rgba -s " +
			std::to_string(width) + "x" + std::to_string(height) + " -framerate " + std::to_string(options.fps) +
			" -i pipe:0 -an -vf \"vflip,pad=ceil(iw/2)*2:ceil(ih/2)*2\" -c:v libx264 -preset veryfast"
			" -crf 20 -pix_fmt yuv420p -movflags +faststart " + file;
#ifdef _WIN32
		pipe = _popen(command.c_str(), "wb");
#else
		pipe = popen(command.c_str(), "w");
#endif
		if (!pipe) throw std::runtime_error("cannot start ffmpeg");
	}

	int closeVideo()
	{
		FILE* output = pipe;
		pipe = nullptr;
		if (!output) return 0;
#ifdef _WIN32
		return _pclose(output);
#else
		return pclose(output);
#endif
	}

public:
	explicit FrameCapture(const ViewerOptions& o) : options(o) {}
	~FrameCapture() { closeVideo(); }
	void finish()
	{
		if (closeVideo() != 0) throw std::runtime_error("ffmpeg failed");
	}

	void save(int frame)
	{
		bool last = !options.screenshot.empty() && frame == options.steps;
		bool capture = !options.capture.empty() && frame % options.captureEvery == 0;
		if (!last && !capture && options.video.empty()) return;
		GLint viewport[4];
		glGetIntegerv(GL_VIEWPORT, viewport);
		if (pipe && (width != viewport[2] || height != viewport[3]))
			throw std::runtime_error("keep the window size fixed while recording");
		width = viewport[2];
		height = viewport[3];
		if (width <= 0 || height <= 0) throw std::runtime_error("empty viewport");
		pixels.resize(size_t(width) * height * 4);
		glReadPixels(viewport[0], viewport[1], width, height, GL_RGBA, GL_UNSIGNED_BYTE, pixels.data());
		auto png = [&](const fs::path& path) {
			if (path.has_parent_path()) fs::create_directories(path.parent_path());
			stbi_flip_vertically_on_write(1);
			if (!stbi_write_png(path.string().c_str(), width, height, 4, pixels.data(), width * 4))
				throw std::runtime_error("cannot write " + path.string());
		};
		if (capture)
		{
			char name[32];
			std::snprintf(name, sizeof(name), "frame_%04d.png", frame);
			png(fs::path(options.capture) / name);
		}
		if (last)
		{
			png(options.screenshot);
			std::printf("wrote %s\n", options.screenshot.c_str());
		}
		if (!options.video.empty())
		{
			if (!pipe) startVideo();
			if (std::fwrite(pixels.data(), 1, pixels.size(), pipe) != pixels.size())
				throw std::runtime_error("ffmpeg stopped recording");
		}
	}
};

} // namespace demo
