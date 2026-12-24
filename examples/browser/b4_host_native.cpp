// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef __EMSCRIPTEN__

#include "b4_browser.h"
#include "b4_marble_texture.h"

#include "imgui.h"
#include "imgui_impl_opengl3.h"
#include "stb_image/stb_image_write.h"
#include "visualizer/opengl/tiny_common_callbacks.h"
#include "visualizer/opengl/tiny_gl_instance_renderer_internal_data.h"
#include "visualizer/opengl/tiny_gl_instancing_renderer.h"
#include "visualizer/opengl/tiny_open_sans_compressed.h"
#include "visualizer/opengl/tiny_opengl3_app.h"
#include "visualizer/opengl/tiny_opengl_include.h"
#include "visualizer/opengl/tiny_path_tracer.h"
#include "visualizer/opengl/tiny_shape_data.h"

#ifndef B4_CPU
#include <cuda_gl_interop.h>
#include <cuda_runtime.h>
#include "render_sync_cuda.h"
#endif

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <set>
#include <vector>

namespace b4
{
namespace
{
ImGuiKey tinyKeyToImGui(int key)
{
	switch (key)
	{
		case TINY_KEY_TAB: return ImGuiKey_Tab;
		case TINY_KEY_LEFT_ARROW: return ImGuiKey_LeftArrow;
		case TINY_KEY_RIGHT_ARROW: return ImGuiKey_RightArrow;
		case TINY_KEY_UP_ARROW: return ImGuiKey_UpArrow;
		case TINY_KEY_DOWN_ARROW: return ImGuiKey_DownArrow;
		case TINY_KEY_PAGE_UP: return ImGuiKey_PageUp;
		case TINY_KEY_PAGE_DOWN: return ImGuiKey_PageDown;
		case TINY_KEY_HOME: return ImGuiKey_Home;
		case TINY_KEY_END: return ImGuiKey_End;
		case TINY_KEY_INSERT: return ImGuiKey_Insert;
		case TINY_KEY_DELETE: return ImGuiKey_Delete;
		case TINY_KEY_BACKSPACE: return ImGuiKey_Backspace;
		case ' ': return ImGuiKey_Space;
		case TINY_KEY_RETURN: return ImGuiKey_Enter;
		case TINY_KEY_ESCAPE: return ImGuiKey_Escape;
		case TINY_KEY_SHIFT: return ImGuiMod_Shift;
		case TINY_KEY_CONTROL: return ImGuiMod_Ctrl;
		case TINY_KEY_ALT: return ImGuiMod_Alt;
		default: break;
	}
	if (key >= 'a' && key <= 'z') return ImGuiKey(ImGuiKey_A + (key - 'a'));
	if (key >= 'A' && key <= 'Z') return ImGuiKey(ImGuiKey_A + (key - 'A'));
	if (key >= '0' && key <= '9') return ImGuiKey(ImGuiKey_0 + (key - '0'));
	switch (key)
	{
		case '-': return ImGuiKey_Minus;
		case '.': return ImGuiKey_Period;
		case ',': return ImGuiKey_Comma;
		case '/': return ImGuiKey_Slash;
		case '[': return ImGuiKey_LeftBracket;
		case ']': return ImGuiKey_RightBracket;
		default: return ImGuiKey_None;
	}
}

struct QueuedLine
{
	Vec3 a, b, color;
	float width;
};

struct OverlayStick
{
	Vec3 a, b, color;
	float width;
	float outlineWidth;
	float outlineAlpha;
};

class NativeScene final : public ExampleScene
{
public:
	TinyOpenGL3App* app = nullptr;
	int upAxis = 1;
	float nearPlane = 0.01f;
	float farPlane = 500.f;
	float cameraFovDeg = 0.f;  // 0 = TinyCamera default projection
	bool ownCamera = false;    // setCameraMatrices
	float ownView[16] = {}, ownProjection[16] = {};
	bool ptWasUsed = false;
	std::vector<QueuedLine> lines;
	std::vector<OverlayStick> overlaySticks;
	std::function<void()> onCameraReset;

	~NativeScene() override { releaseCudaInterop(); }

	void releaseCudaInterop()
	{
#ifndef B4_CPU
		if (m_vboResource)
		{
			cudaSetDevice(m_glDevice);
			cudaGraphicsUnregisterResource(m_vboResource);
			m_vboResource = nullptr;
		}
		if (m_linksGpu)
		{
			cudaFree(m_linksGpu);
			m_linksGpu = nullptr;
			m_linksCapacity = 0;
		}
		m_vboHandle = 0;
		m_linksCount = 0;
		m_directSync = false;
		m_cudaLinksDirty = true;
		m_cudaTried = false;
#endif
	}

	void clear() override
	{
		lines.clear();
		overlaySticks.clear();
		m_bodyBindings.clear();
		m_instancesDirty = false;
		m_customLightSet = false;
		cameraFovDeg = 0.f;
		ownCamera = false;
		if (onCameraReset) onCameraReset();
		releaseCudaInterop();
		if (app && app->m_renderer)
		{
			app->m_renderer->remove_all_instances();
			app->m_renderer->write_transforms();
			app->m_renderer->set_shadow_map_world_size(25.f);
			applyDefaultLight(upAxis);
			if (app->m_renderer->path_tracer_enabled() || ptWasUsed)
			{
				ptWasUsed = true;
				auto& pt = app->m_renderer->get_path_tracer();
				pt.tonemap = TINY_TONEMAP_ACES;
				pt.exposure = 1.f;
				pt.contrast = 1.f;
				pt.saturation = 1.f;
				pt.firefly_clamp = 6.f;
				pt.taa_blend = 0.1f;
				pt.denoise_passes = 4;
				pt.specular_bounces = 8;
				pt.sun_scale = 1.f;
				pt.sky_scale = 1.f;
				pt.lamp_scale = 1.f;
				pt.environment_rotation = 0.f;
				pt.disable_background();
				pt.disable_lamp();
				pt.set_default_lights();
				pt.reset();
			}
		}
	}

	void applyDefaultLight(int axis)
	{
		if (!app || !app->m_renderer) return;
		// Elevated front-top key light matched to the active up-axis so floors are well-lit and cast crisp shadows.
		const float lpY[3] = {35.f, 55.f, 40.f};
		const float lpZ[3] = {35.f, -25.f, 55.f};
		app->m_renderer->set_light_position(axis == 2 ? lpZ : lpY);
	}

	int registerBox(float hx, float hy, float hz) override
	{
		return app ? app->register_cube_shape(hx, hy, hz, -1, 1) : -1;
	}

	int registerSphere(float radius, int lod) override
	{
		if (!app || !app->m_renderer) return -1;
		(void)lod;
		std::vector<float> v;
		std::vector<int> idx;
		tiny_build_uv_sphere(radius, 20, 28, v, idx);
		const int id = registerMesh(v.data(), int(v.size() / 9), idx.data(), int(idx.size()));
		if (id >= 0 && std::fabs(radius - 0.5f) < 1e-4f) app->m_renderer->set_shape_sphere(id, true);
		return id;
	}

	int registerCapsule(float radius, float halfHeight, int axis) override
	{
		if (!app || !app->m_renderer) return -1;
		std::vector<float> v;
		std::vector<int> idx;
		tiny_build_uv_sphere(radius, 20, 28, v, idx);
		const int n = int(v.size() / 9);
		for (int i = 0; i < n; ++i) v[i * 9 + axis] += (v[i * 9 + axis] > 0.f) ? halfHeight : -halfHeight;
		return registerMesh(v.data(), n, idx.data(), int(idx.size()));
	}

	int registerCylinder(float radius, float halfHeight, int axis) override
	{
		if (!app || !app->m_renderer) return -1;
		std::vector<float> v;
		std::vector<int> idx;
		tiny_build_uv_sphere(radius, 20, 28, v, idx);
		const int n = int(v.size() / 9);
		for (int i = 0; i < n; ++i) v[i * 9 + axis] = (v[i * 9 + axis] > 0.f) ? halfHeight : -halfHeight;
		return registerMesh(v.data(), n, idx.data(), int(idx.size()));
	}

	int registerMesh(const float* verts9, int numVerts, const int* indices, int numIndices) override
	{
		if (!app || !app->m_renderer) return -1;
		return app->m_renderer->register_shape(verts9, numVerts, indices, numIndices, B3_GL_TRIANGLES, -1);
	}

	void updateMesh(int shapeId, const float* verts9) override
	{
		if (!app || !app->m_renderer || shapeId < 0 || !verts9) return;
		app->m_renderer->update_shape(shapeId, verts9);
	}

	int registerTexture(const unsigned char* rgb, int width, int height, bool flipY) override
	{
		if (!app || !app->m_renderer || !rgb || width <= 0 || height <= 0) return -1;
		return app->m_renderer->register_texture(rgb, width, height, flipY);
	}

	int registerTexturedBox(float hx, float hy, float hz, int textureIndex, float textureScaling) override
	{
		return app ? app->register_cube_shape(hx, hy, hz, textureIndex, textureScaling) : -1;
	}

	int registerTexturedMesh(const float* verts9, int numVerts, const int* indices, int numIndices, int textureIndex,
							 bool doubleSided) override
	{
		if (!app || !app->m_renderer) return -1;
		return app->m_renderer->register_shape(verts9, numVerts, indices, numIndices, B3_GL_TRIANGLES, textureIndex,
											   doubleSided);
	}

	int registerMarbleTexture(int size) override
	{
		if (!app || !app->m_renderer) return -1;
		if (m_marbleTexId >= 0) return m_marbleTexId;
		const int sz = std::clamp(size, 64, 1024);
		const auto rgb = generateMarbleTextureRGB(sz, 42u);
		m_marbleTexId = app->m_renderer->register_texture(rgb.data(), sz, sz, false);
		return m_marbleTexId;
	}

	void setShapeMaterial(int shapeId, MaterialType material, float param) override
	{
		if (!app || !app->m_renderer || shapeId < 0) return;
		app->m_renderer->set_shape_material(shapeId, int(material), param, TINY::TinyVector3f(0.f, 0.f, 0.f));
	}

	void setShapeCoat(int shapeId, float reflectance, float fuzz, float grazing) override
	{
		if (!app || !app->m_renderer || shapeId < 0) return;
		app->m_renderer->set_shape_coat(shapeId, reflectance, fuzz, grazing);
	}

	void ensureInstancesBuilt()
	{
		if (m_instancesDirty && app && app->m_renderer)
		{
			app->m_renderer->rebuild_graphics_instances();
			m_instancesDirty = false;
		}
	}

	int addInstance(int shapeId, Vec3 pos, Quat quat, Vec3 color, Vec3 scale, float opacity) override
	{
		if (!app || !app->m_renderer || shapeId < 0) return -1;
		m_instancesDirty = true;
		return app->m_renderer->register_graphics_instance(
			shapeId, TINY::TinyVector3f(pos.x, pos.y, pos.z), TINY::TinyQuaternionf(quat.x, quat.y, quat.z, quat.w),
			TINY::TinyVector3f(color.x, color.y, color.z), TINY::TinyVector3f(scale.x, scale.y, scale.z), opacity,
			false);
	}

	int instanceCount() const override { return app && app->m_renderer ? app->m_renderer->get_total_num_instances() : 0; }
	int instanceCapacity() const override { return app && app->m_renderer ? app->m_renderer->get_instance_capacity() : 0; }
	bool reserveInstances(int count) override
	{
		return app && app->m_renderer && app->m_renderer->reserve_instances(count);
	}

	void setTransform(int instanceId, Vec3 pos, Quat quat) override
	{
		if (!app || !app->m_renderer || instanceId < 0) return;
		ensureInstancesBuilt();
		app->m_renderer->write_single_instance_transform_to_cpu(
			TINY::TinyVector3f(pos.x, pos.y, pos.z), TINY::TinyQuaternionf(quat.x, quat.y, quat.z, quat.w), instanceId);
	}

	void setColor(int instanceId, Vec3 color, float opacity) override
	{
		if (!app || !app->m_renderer || instanceId < 0) return;
		ensureInstancesBuilt();
		float rgba[4] = {color.x, color.y, color.z, opacity};
		app->m_renderer->write_single_instance_color_to_cpu(rgba, instanceId);
	}

	void commitTransforms() override
	{
		if (!app || !app->m_renderer) return;
		ensureInstancesBuilt();
		app->m_renderer->write_transforms();
	}

	void bindBodyInstance(int bodyIndex, int instanceId) override
	{
		if (bodyIndex < 0 || instanceId < 0) return;
		m_bodyBindings.push_back({bodyIndex, instanceId});
#ifndef B4_CPU
		m_cudaLinksDirty = true;
#endif
	}

	bool hasCudaGlInterop() const override
	{
#ifndef B4_CPU
		return m_vboResource != nullptr;
#else
		return false;
#endif
	}

	int getInternalInstanceSlot(int instanceId) const override
	{
		if (!app || !app->m_renderer || instanceId < 0) return -1;
		return app->m_renderer->get_internal_instance_index(instanceId);
	}

	bool writeInstanceVboFromGpu(
		const std::function<bool(uint64_t posPtr, uint64_t ornPtr, int totalInstances)>& writer,
		void* cudaStream) override
	{
#ifndef B4_CPU
		if (!app || !app->m_renderer || !writer) return false;
		auto& r = *app->m_renderer;
		cudaStream_t stream = static_cast<cudaStream_t>(cudaStream);
		if (m_instancesDirty)
		{
			r.rebuild_graphics_instances();
			m_instancesDirty = false;
			r.write_transforms();
		}
		const int vboVersion = r.get_internal_data()->m_vboVersion;
		const GLuint vbo = r.get_internal_data()->m_vbo;
		if (!m_vboResource || vbo != m_vboHandle || vboVersion != m_vboVersion)
		{
			r.write_transforms();
			if (m_vboResource)
			{
				cudaSetDevice(m_glDevice);
				cudaGraphicsUnregisterResource(m_vboResource);
				m_vboResource = nullptr;
			}
			unsigned int count = 0;
			cudaError_t err = cudaGLGetDevices(&count, &m_glDevice, 1, cudaGLDeviceListCurrentFrame);
			if (err == cudaSuccess && count > 0)
			{
				cudaSetDevice(m_glDevice);
				err = cudaGraphicsGLRegisterBuffer(&m_vboResource, vbo, cudaGraphicsRegisterFlagsNone);
			}
			if (err != cudaSuccess || count == 0)
			{
				cudaGetLastError();
				m_vboResource = nullptr;
				m_vboVersion = vboVersion;
				return false;
			}
			m_vboHandle = vbo;
			m_vboVersion = vboVersion;
		}
		if (!m_vboResource) return false;
		if (cudaGraphicsMapResources(1, &m_vboResource, stream) != cudaSuccess)
		{
			cudaGetLastError();
			return false;
		}
		void* base = nullptr;
		size_t bytes = 0;
		const auto* data = r.get_internal_data();
		const size_t offset = size_t(data->m_maxShapeCapacityInBytes);
		const size_t totalInst = size_t(data->m_totalNumInstances);
		bool ok = false;
		if (cudaGraphicsResourceGetMappedPointer(&base, &bytes, m_vboResource) == cudaSuccess &&
			bytes >= offset + 2 * totalInst * sizeof(float4))
		{
			float4* posVbo = reinterpret_cast<float4*>(static_cast<char*>(base) + offset);
			float4* ornVbo = posVbo + totalInst;
			ok = writer(reinterpret_cast<uint64_t>(posVbo), reinterpret_cast<uint64_t>(ornVbo), int(totalInst));
		}
		cudaGraphicsUnmapResources(1, &m_vboResource, stream);
		return ok;
#else
		(void)writer;
		(void)cudaStream;
		return false;
#endif
	}

	bool syncBodiesFromGpu(const void* bodiesGpu, int numBodies, void* cudaStream) override
	{
#ifndef B4_CPU
		if (!app || !app->m_renderer || !bodiesGpu || numBodies <= 0 || m_bodyBindings.empty()) return false;
		auto& r = *app->m_renderer;
		cudaStream_t stream = static_cast<cudaStream_t>(cudaStream);

		const int vboVersion = r.get_internal_data()->m_vboVersion;  // (it changes when the buffer grows)
		if (m_cudaLinksDirty || vboVersion != m_vboVersion)
		{
			if (m_instancesDirty)
			{
				r.rebuild_graphics_instances();
				m_instancesDirty = false;
			}
			r.write_transforms();

			const GLuint vbo = r.get_internal_data()->m_vbo;
			if (!m_vboResource || vbo != m_vboHandle || vboVersion != m_vboVersion)
			{
				if (m_vboResource)
				{
					cudaSetDevice(m_glDevice);
					cudaGraphicsUnregisterResource(m_vboResource);
					m_vboResource = nullptr;
				}
				unsigned int count = 0;
				cudaError_t err = cudaGLGetDevices(&count, &m_glDevice, 1, cudaGLDeviceListCurrentFrame);
				if (err == cudaSuccess && count > 0)
				{
					cudaSetDevice(m_glDevice);
					err = cudaGraphicsGLRegisterBuffer(&m_vboResource, vbo, cudaGraphicsRegisterFlagsNone);
				}
				if (err != cudaSuccess || count == 0)
				{
					if (!m_cudaTried)
						std::fprintf(stderr, "CUDA/OpenGL interop unavailable (%s), falling back to CPU sync\n",
									 cudaGetErrorString(err));
					cudaGetLastError();
					m_vboResource = nullptr;
					m_vboVersion = vboVersion;
					m_cudaTried = true;
					m_cudaLinksDirty = false;
					return false;
				}
				m_vboHandle = vbo;
				m_vboVersion = vboVersion;
				if (!m_cudaTried) std::printf("transform sync: CUDA/OpenGL zero-copy interop\n");
				m_cudaTried = true;
			}

			// Check if bindings are 1:1 identity (body i -> VBO slot i), else build GPU scatter RenderLink list.
			bool identity = (int(m_bodyBindings.size()) == numBodies);
			std::vector<b4_cuda::RenderLink> hostLinks;
			hostLinks.reserve(m_bodyBindings.size());
			for (size_t i = 0; i < m_bodyBindings.size(); ++i)
			{
				const int b = m_bodyBindings[i].first;
				const int inst = m_bodyBindings[i].second;
				const int slot = r.get_internal_instance_index(inst);
				if (slot < 0) continue;
				if (b != int(i) || slot != b) identity = false;
				b4_cuda::RenderLink link{};
				link.m_body = b;
				link.m_slot = slot + 1;  // 1-based slot index for SyncLinkedTransformsToVbo
				link.m_localPosition = make_float4(0.f, 0.f, 0.f, 0.f);
				link.m_localOrientation = make_float4(0.f, 0.f, 0.f, 1.f);
				hostLinks.push_back(link);
			}
			m_directSync = identity;
			m_linksCount = int(hostLinks.size());
			if (!m_directSync && m_linksCount > 0)
			{
				if (m_linksCount > m_linksCapacity)
				{
					if (m_linksGpu) cudaFree(m_linksGpu);
					m_linksCapacity = std::max(m_linksCount, m_linksCapacity * 2);
					if (cudaMalloc(&m_linksGpu, size_t(m_linksCapacity) * sizeof(b4_cuda::RenderLink)) != cudaSuccess)
					{
						cudaGetLastError();
						m_linksGpu = nullptr;
						m_linksCapacity = 0;
						return false;
					}
				}
				cudaMemcpyAsync(m_linksGpu, hostLinks.data(), size_t(m_linksCount) * sizeof(b4_cuda::RenderLink),
								cudaMemcpyHostToDevice, stream);
			}
			m_cudaLinksDirty = false;
		}

		if (!m_vboResource) return false;
		if (cudaGraphicsMapResources(1, &m_vboResource, stream) != cudaSuccess)
		{
			cudaGetLastError();
			return false;
		}
		void* base = nullptr;
		size_t bytes = 0;
		const auto* data = r.get_internal_data();
		const size_t offset = size_t(data->m_maxShapeCapacityInBytes);
		const size_t totalInst = size_t(data->m_totalNumInstances);
		bool ok = false;
		if (cudaGraphicsResourceGetMappedPointer(&base, &bytes, m_vboResource) == cudaSuccess &&
			bytes >= offset + 2 * totalInst * sizeof(float4))
		{
			float4* posVbo = reinterpret_cast<float4*>(static_cast<char*>(base) + offset);
			float4* ornVbo = posVbo + totalInst;
			if (m_directSync)
				b4_cuda::SyncBodyTransformsToVbo(bodiesGpu, posVbo, ornVbo, numBodies, 0, stream);
			else if (m_linksGpu && m_linksCount > 0)
				b4_cuda::SyncLinkedTransformsToVbo(bodiesGpu, m_linksGpu, posVbo, ornVbo, m_linksCount, 0, stream);
			ok = true;
		}
		cudaGraphicsUnmapResources(1, &m_vboResource, stream);
		return ok;
#else
		(void)bodiesGpu;
		(void)numBodies;
		(void)cudaStream;
		return false;
#endif
	}

private:
	std::vector<std::pair<int, int>> m_bodyBindings;
	bool m_instancesDirty = false;
	bool m_customLightSet = false;
	int m_marbleTexId = -1;
	int m_vboVersion = 0;
#ifndef B4_CPU
	cudaGraphicsResource_t m_vboResource = nullptr;
	GLuint m_vboHandle = 0;
	int m_glDevice = 0;
	b4_cuda::RenderLink* m_linksGpu = nullptr;
	int m_linksCapacity = 0;
	int m_linksCount = 0;
	bool m_directSync = false;
	bool m_cudaLinksDirty = true;
	bool m_cudaTried = false;
#endif

public:

	void drawLine(Vec3 a, Vec3 b, Vec3 color, float width) override { lines.push_back({a, b, color, width}); }
	void clearOverlaySticks() override { overlaySticks.clear(); }
	void addOverlayStick(Vec3 a, Vec3 b, Vec3 color, float width, float outlineWidth, float outlineAlpha) override
	{
		overlaySticks.push_back({a, b, color, width, outlineWidth, outlineAlpha});
	}

	void setCamera(Vec3 target, float distance, float yawDeg, float pitchDeg, int axis, float nearP,
				   float farP) override
	{
		upAxis = axis;
		nearPlane = nearP;
		farPlane = farP;
		if (!app || !app->m_renderer) return;
		app->set_up_axis(axis);
		if (onCameraReset) onCameraReset();
		if (!m_customLightSet) applyDefaultLight(axis);
		if (TinyCamera* cam = app->m_renderer->get_active_camera())
		{
			cam->set_camera_up_axis(axis);
			cam->set_camera_target_position(target.x, target.y, target.z);
			cam->set_camera_distance(distance);
			cam->set_camera_yaw(yawDeg);
			cam->set_camera_pitch(pitchDeg);
			cam->set_camera_frustum_near(nearP);
			cam->set_camera_frustum_far(farP);
		}
	}

	void setCameraTarget(Vec3 target) override
	{
		if (!app || !app->m_renderer) return;
		if (TinyCamera* cam = app->m_renderer->get_active_camera())
			cam->set_camera_target_position(target.x, target.y, target.z);
	}

	void shiftCameraTarget(Vec3 delta) override
	{
		if (!app || !app->m_renderer) return;
		if (TinyCamera* cam = app->m_renderer->get_active_camera())
		{
			double pos[3] = {0.0, 0.0, 0.0};
			cam->get_camera_target_position(pos);
			cam->set_camera_target_position(float(pos[0]) + delta.x, float(pos[1]) + delta.y, float(pos[2]) + delta.z);
		}
	}

	void orbitCameraYaw(float deltaDeg) override
	{
		if (!app || !app->m_renderer) return;
		if (TinyCamera* cam = app->m_renderer->get_active_camera())
			cam->set_camera_yaw(cam->get_camera_yaw() + deltaDeg);
	}

	void setBackgroundColor(float r, float g, float b) override
	{
		if (app) app->set_background_color(r, g, b);
	}

	void setCameraFov(float fovDeg) override { cameraFovDeg = fovDeg; }

	void setCameraMatrices(const float view[16], const float projection[16]) override
	{
		ownCamera = true;
		std::copy(view, view + 16, ownView);
		std::copy(projection, projection + 16, ownProjection);
	}

	void setLightPosition(Vec3 pos) override
	{
		m_customLightSet = true;
		if (app && app->m_renderer)
		{
			float lp[3] = {pos.x, pos.y, pos.z};
			app->m_renderer->set_light_position(lp);
			if (app->m_renderer->path_tracer_enabled())
			{
				const float len = std::sqrt(pos.x * pos.x + pos.y * pos.y + pos.z * pos.z);
				if (len > 1e-5f)
				{
					auto& pt = app->m_renderer->get_path_tracer();
					pt.set_sky({0.22f, 0.35f, 0.62f}, {0.52f, 0.62f, 0.76f}, {0.18f, 0.21f, 0.26f});
					pt.set_sun({pos.x / len, pos.y / len, pos.z / len}, {1.20f, 1.12f, 0.96f}, 1.3f, 8.f);
				}
			}
		}
	}

	void setShadowMapWorldSize(float worldSize) override
	{
		if (app && app->m_renderer) app->m_renderer->set_shadow_map_world_size(worldSize);
	}

	TinyOpenGL3App* nativeApp() override { return app; }
};

class NativeHost final : public BrowserHost
{
public:
	~NativeHost() override { shutdown(); }

	bool init(const BrowserOptions& opts) override
	{
		m_headless = opts.headless;
		m_traceScale = opts.traceScale;
		m_autoScale = opts.autoScale && opts.traceScale >= 1.f;
		m_targetFps = std::max(1.f, opts.targetFps);
#ifdef __APPLE__
		m_minScale = std::clamp(std::min(opts.minTraceScale, 0.25f), 0.1f, 1.f);
#else
		m_minScale = std::clamp(opts.minTraceScale, 0.1f, 1.f);
#endif
		if (m_headless) return true;

		int windowType = 0;
		int renderDevice = -1;
		if (const char* egl = std::getenv("B4_VIEWER_EGL_DEVICE"))
		{
			windowType = 2;
			renderDevice = std::atoi(egl);
		}
		m_eglDevice = renderDevice;

		m_app = std::make_unique<TinyOpenGL3App>(opts.title.c_str(), opts.width, opts.height, true, windowType,
												 renderDevice, std::max(1, opts.maxInstances), 256 * 1024 * 1024);
		m_vsync = opts.vsync;
		m_app->set_vsync(m_vsync);
		m_app->m_renderer->init();
		m_app->set_vsync(m_vsync);
		m_app->set_background_color(0.74f, 0.83f, 0.93f);
		m_scene.app = m_app.get();
		m_scene.onCameraReset = [this]() { m_flyVel = Vec3(0.f, 0.f, 0.f); };
#ifndef B4_CPU
		// Pin the process's active CUDA device to the GPU owning the OpenGL context so every
		// example's stream & physics buffers live on the same GPU as the OpenGL VBO (zero-copy!).
		{
			unsigned int glCount = 0;
			int glDev = 0;
			if (cudaGLGetDevices(&glCount, &glDev, 1, cudaGLDeviceListCurrentFrame) == cudaSuccess && glCount > 0)
			{
				cudaSetDevice(glDev);
				m_eglDevice = glDev;
			}
			else
			{
				cudaGetLastError();
			}
		}
#endif
		{
			const char* envDev = std::getenv("B4_PATHTRACER_CUDA_DEVICE");
			const int ptDev = envDev ? std::atoi(envDev) : std::max(0, m_eglDevice);
			m_app->m_renderer->enable_path_tracer(false, ptDev);
		}

		// Dear ImGui 1.92.7 setup with compressed Open Sans + dynamic font atlas.
		m_imguiCtx = ImGui::CreateContext();
		ImGui::SetCurrentContext(m_imguiCtx);
		ImGuiIO& io = ImGui::GetIO();
		io.IniFilename = nullptr;
		io.Fonts->AddFontFromMemoryCompressedBase85TTF(OpenSans_compressed_data_base85, 14.f);
		m_glReady = ImGui_ImplOpenGL3_Init("#version 330 core");

		installCallbacks();
		return true;
	}

	void shutdown() override
	{
		if (m_app && m_app->m_window)
		{
			m_app->m_window->set_keyboard_callback2(nullptr);
			m_app->m_window->set_mouse_move_callback2(nullptr);
			m_app->m_window->set_mouse_button_callback2(nullptr);
			m_app->m_window->set_wheel_callback2(nullptr);
		}
		if (m_imguiCtx)
		{
			ImGui::SetCurrentContext(m_imguiCtx);
			if (m_glReady) ImGui_ImplOpenGL3_Shutdown();
			ImGui::DestroyContext(m_imguiCtx);
			m_imguiCtx = nullptr;
			m_glReady = false;
		}
		m_scene.releaseCudaInterop();
		m_scene.app = nullptr;
		m_app.reset();
	}

	bool shouldClose() const override
	{
		if (m_headless) return m_closeRequested;
		return m_closeRequested || !m_app || !m_app->m_window || m_app->m_window->requested_exit();
	}

	void requestClose() override
	{
		m_closeRequested = true;
		if (m_app && m_app->m_window) m_app->m_window->set_request_exit();
	}

	ExampleScene& scene() override { return m_scene; }

	void beginFrame(float dt) override
	{
		if (m_headless || !m_imguiCtx) return;
		ImGui::SetCurrentContext(m_imguiCtx);
		ImGuiIO& io = ImGui::GetIO();
		io.DisplaySize = ImVec2(float(width()), float(height()));
		const float fb = dpiScale();
		io.DisplayFramebufferScale = ImVec2(fb, fb);
		io.DeltaTime = std::clamp(dt, 1e-4f, 0.2f);
		ImGui_ImplOpenGL3_NewFrame();
		ImGui::NewFrame();
	}

	void updateFlyCamera(float dt, bool allowFly) override
	{
		if (m_headless || !m_app || !m_app->m_renderer) return;
		TinyCamera* cam = m_app->m_renderer->get_active_camera();
		if (!cam) return;

		bool typing = false;
		if (m_imguiCtx)
		{
			ImGui::SetCurrentContext(m_imguiCtx);
			typing = ImGui::GetIO().WantTextInput;
		}

		float fwdIn = 0.f, rightIn = 0.f, upIn = 0.f;
		m_allowFlyLast = allowFly && !typing;
		if (m_allowFlyLast)
		{
			if (isKeyDown('w')) fwdIn += 1.f;
			if (isKeyDown('s')) fwdIn -= 1.f;
			if (isKeyDown('d')) rightIn += 1.f;
			if (isKeyDown('a')) rightIn -= 1.f;
			if (isKeyDown('e')) upIn += 1.f;
			if (isKeyDown('q')) upIn -= 1.f;
		}
		const bool hasInput = (fwdIn != 0.f || rightIn != 0.f || upIn != 0.f);
		const float speed2 = m_flyVel.x * m_flyVel.x + m_flyVel.y * m_flyVel.y + m_flyVel.z * m_flyVel.z;
		if (!hasInput && speed2 < 1e-8f)
		{
			m_flyVel = Vec3(0.f, 0.f, 0.f);
			return;
		}

		Vec3 targetVel(0.f, 0.f, 0.f);
		if (hasInput)
		{
			auto view = cam->get_camera_view_matrix2();
			// Column-major view matrix: row 0 = right, row 1 = cam up, row 2 = -forward.
			const Vec3 right(view[0], view[4], view[8]);
			const Vec3 fwd(-view[2], -view[6], -view[10]);
			const Vec3 worldUp = (m_scene.upAxis == 2) ? Vec3(0.f, 0.f, 1.f) : Vec3(0.f, 1.f, 0.f);

			Vec3 dir(fwd.x * fwdIn + right.x * rightIn + worldUp.x * upIn,
					 fwd.y * fwdIn + right.y * rightIn + worldUp.y * upIn,
					 fwd.z * fwdIn + right.z * rightIn + worldUp.z * upIn);
			const float len = std::sqrt(dir.x * dir.x + dir.y * dir.y + dir.z * dir.z);
			if (len > 1e-6f)
			{
				dir.x /= len;
				dir.y /= len;
				dir.z /= len;
			}
			float speed = std::max(0.25f, cam->get_camera_distance() * 0.85f);
			if (m_app->m_window)
			{
				if (m_app->m_window->is_modifier_key_pressed(TINY_KEY_SHIFT)) speed *= 3.0f;
				if (m_app->m_window->is_modifier_key_pressed(TINY_KEY_CONTROL) ||
					m_app->m_window->is_modifier_key_pressed(TINY_KEY_ALT))
					speed *= 0.25f;
			}
			targetVel = Vec3(dir.x * speed, dir.y * speed, dir.z * speed);
		}

		const float stepDt = std::clamp(dt, 1e-4f, 0.1f);
		const float k = hasInput ? (1.f - std::exp(-11.f * stepDt)) : (1.f - std::exp(-7.5f * stepDt));
		m_flyVel.x += (targetVel.x - m_flyVel.x) * k;
		m_flyVel.y += (targetVel.y - m_flyVel.y) * k;
		m_flyVel.z += (targetVel.z - m_flyVel.z) * k;

		double pos[3] = {0.0, 0.0, 0.0};
		cam->get_camera_target_position(pos);
		cam->set_camera_target_position(float(pos[0]) + m_flyVel.x * stepDt, float(pos[1]) + m_flyVel.y * stepDt,
										float(pos[2]) + m_flyVel.z * stepDt);
	}

	void activeProjectionMatrix(float proj[16]) const
	{
		if (m_scene.cameraFovDeg > 0.f)
		{
			const float aspect = float(std::max(1, width())) / float(std::max(1, height()));
			const float f = 1.f / std::tan(0.5f * m_scene.cameraFovDeg * 3.14159265358979323846f / 180.f);
			const float nearP = m_scene.nearPlane;
			const float farP = m_scene.farPlane;
			const float p[16] = {f / aspect, 0.f, 0.f, 0.f,
								 0.f,        f,   0.f, 0.f,
								 0.f,        0.f, (farP + nearP) / (nearP - farP), -1.f,
								 0.f,        0.f, (2.f * farP * nearP) / (nearP - farP), 0.f};
			std::memcpy(proj, p, sizeof(p));
			return;
		}
		if (m_app && m_app->m_renderer)
		{
			if (TinyCamera* cam = m_app->m_renderer->get_active_camera())
			{
				cam->get_camera_projection_matrix(proj);
				return;
			}
		}
		std::memset(proj, 0, 16 * sizeof(float));
		proj[0] = proj[5] = proj[10] = proj[15] = 1.f;
	}

	void drawOverlaySticksToImGui()
	{
		if (m_scene.overlaySticks.empty() || !m_imguiCtx || !m_app || !m_app->m_renderer) return;
		TinyCamera* cam = m_app->m_renderer->get_active_camera();
		if (!cam) return;
		const float W = float(std::max(1, width()));
		const float H = float(std::max(1, height()));
		float V[16], P[16];
		cam->get_camera_view_matrix(V);
		activeProjectionMatrix(P);
		const float nearZ = -std::max(1e-3f, m_scene.nearPlane);

		auto toCam = [&](Vec3 p, float out[3]) {
			out[0] = V[0] * p.x + V[4] * p.y + V[8] * p.z + V[12];
			out[1] = V[1] * p.x + V[5] * p.y + V[9] * p.z + V[13];
			out[2] = V[2] * p.x + V[6] * p.y + V[10] * p.z + V[14];
		};
		auto project = [&](const float c[3], ImVec2& sp) -> bool {
			const float clipW = P[3] * c[0] + P[7] * c[1] + P[11] * c[2] + P[15];
			if (clipW <= 1e-6f) return false;
			const float clipX = P[0] * c[0] + P[4] * c[1] + P[8] * c[2] + P[12];
			const float clipY = P[1] * c[0] + P[5] * c[1] + P[9] * c[2] + P[13];
			sp.x = 0.5f * (clipX / clipW + 1.f) * W;
			sp.y = 0.5f * (1.f - clipY / clipW) * H;
			return true;
		};

		struct Seg2D
		{
			ImVec2 p, q;
			const OverlayStick* s;
		};
		std::vector<Seg2D> segs;
		segs.reserve(m_scene.overlaySticks.size());
		for (const auto& st : m_scene.overlaySticks)
		{
			float ca[3], cb[3];
			toCam(st.a, ca);
			toCam(st.b, cb);
			if (ca[2] > nearZ && cb[2] > nearZ) continue;
			if (ca[2] > nearZ)
			{
				const float t = (nearZ - ca[2]) / (cb[2] - ca[2]);
				ca[0] += t * (cb[0] - ca[0]);
				ca[1] += t * (cb[1] - ca[1]);
				ca[2] = nearZ;
			}
			else if (cb[2] > nearZ)
			{
				const float t = (nearZ - cb[2]) / (ca[2] - cb[2]);
				cb[0] += t * (ca[0] - cb[0]);
				cb[1] += t * (ca[1] - cb[1]);
				cb[2] = nearZ;
			}
			ImVec2 pa, pb;
			if (project(ca, pa) && project(cb, pb)) segs.push_back({pa, pb, &st});
		}
		if (segs.empty()) return;

		ImGui::SetCurrentContext(m_imguiCtx);
		ImDrawList* dl = ImGui::GetBackgroundDrawList();
		// Pass 1: soft dark edge (exact match to MimicKit tools/side_by_side.py)
		for (const auto& seg : segs)
		{
			if (seg.s->outlineWidth <= 0.f || seg.s->outlineAlpha <= 0.f) continue;
			const ImU32 dark = IM_COL32(14, 20, 28, int(std::clamp(seg.s->outlineAlpha, 0.f, 1.f) * 255.f));
			dl->AddLine(seg.p, seg.q, dark, seg.s->outlineWidth);
			const float r = 0.5f * seg.s->outlineWidth;
			dl->AddCircleFilled(seg.p, r, dark, 12);
			dl->AddCircleFilled(seg.q, r, dark, 12);
		}
		// Pass 2: crisp white bones + round joint caps
		for (const auto& seg : segs)
		{
			const ImU32 col = IM_COL32(int(std::clamp(seg.s->color.x, 0.f, 1.f) * 255.f),
									   int(std::clamp(seg.s->color.y, 0.f, 1.f) * 255.f),
									   int(std::clamp(seg.s->color.z, 0.f, 1.f) * 255.f), 255);
			dl->AddLine(seg.p, seg.q, col, seg.s->width);
			const float r = 0.5f * seg.s->width;
			dl->AddCircleFilled(seg.p, r, col, 12);
			dl->AddCircleFilled(seg.q, r, col, 12);
		}
	}

	void renderScene(bool showGrid) override
	{
		if (m_headless || !m_app || !m_app->m_renderer)
		{
			m_scene.lines.clear();
			return;
		}
		auto& r = *m_app->m_renderer;
		m_scene.ensureInstancesBuilt();
		r.update_camera(m_scene.upAxis);
		if (TinyCamera* cam = r.get_active_camera())
		{
			cam->set_camera_frustum_near(m_scene.nearPlane);
			cam->set_camera_frustum_far(m_scene.farPlane);
		}
		if (m_scene.cameraFovDeg > 0.f)
		{
			float proj[16];
			activeProjectionMatrix(proj);
			r.set_projection_matrix(proj);
		}
		if (m_scene.ownCamera)
		{
			r.set_view_matrix(m_scene.ownView);
			r.set_projection_matrix(m_scene.ownProjection);
		}
		r.render_scene();
		if (m_autoScale && pathTracerEnabled()) followFrameRate(m_app->m_renderer->get_path_tracer().gpu_ms());
		// Draw reference grid and debug lines (rays, contacts, AABBs, pick tethers) on top of
		// both OpenGL 3 and CUDA Path Tracer (TinyPathTracer writes GL depth so lines depth-test cleanly).
		glEnable(GL_DEPTH_TEST);
		glDepthFunc(GL_LEQUAL);
		if (showGrid)
		{
			DrawGridData gd(m_scene.upAxis);
			gd.gridSize = 15;
			m_app->draw_grid(gd);
		}
		for (const auto& l : m_scene.lines)
		{
			r.draw_line(TINY::TinyVector3f(l.a.x, l.a.y, l.a.z), TINY::TinyVector3f(l.b.x, l.b.y, l.b.z),
						TINY::TinyVector3f(l.color.x, l.color.y, l.color.z), l.width);
		}
		m_scene.lines.clear();
		drawOverlaySticksToImGui();
	}

	void endFrame(const std::string& screenshotPath) override
	{
		if (m_headless || !m_app) return;
		if (m_imguiCtx && m_glReady)
		{
			ImGui::SetCurrentContext(m_imguiCtx);
			ImGui::Render();
			ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
		}
		if (!screenshotPath.empty()) saveScreenshot(screenshotPath);
		m_app->swap_buffer();
		flushPendingDrag();
	}

	bool saveScreenshot(const std::string& path)
	{
		if (m_headless || !m_app) return false;
		GLint vp[4] = {0, 0, 0, 0};
		glGetIntegerv(GL_VIEWPORT, vp);
		const int w = vp[2], h = vp[3];
		if (w <= 0 || h <= 0) return false;
		std::vector<unsigned char> px(size_t(w) * size_t(h) * 4);
		glPixelStorei(GL_PACK_ALIGNMENT, 1);
		glReadPixels(vp[0], vp[1], w, h, GL_RGBA, GL_UNSIGNED_BYTE, px.data());
		// Flip vertically for PNG
		const size_t row = size_t(w) * 4;
		std::vector<unsigned char> tmp(row);
		for (int y = 0; y < h / 2; ++y)
		{
			unsigned char* top = px.data() + size_t(y) * row;
			unsigned char* bot = px.data() + size_t(h - 1 - y) * row;
			std::memcpy(tmp.data(), top, row);
			std::memcpy(top, bot, row);
			std::memcpy(bot, tmp.data(), row);
		}
		const int ok = stbi_write_png(path.c_str(), w, h, 4, px.data(), int(row));
		if (ok) std::printf("Saved screenshot: %s (%dx%d)\n", path.c_str(), w, h);
		return ok != 0;
	}

	int width() const override { return (m_app && m_app->m_window) ? m_app->m_window->get_width() : 0; }
	int height() const override { return (m_app && m_app->m_window) ? m_app->m_window->get_height() : 0; }
	float dpiScale() const override { return (m_app && m_app->m_window) ? m_app->m_window->get_retina_scale() : 1.f; }

	bool isKeyDown(int key) const override
	{
		const int lc = (key >= 0 && key < 128) ? std::tolower(key) : key;
		return m_keysDown.count(lc) > 0 || m_keysDown.count(key) > 0;
	}

	bool supportsPathTracer() const override { return !m_headless && m_app != nullptr; }

	bool pathTracerEnabled() const override
	{
		return m_app && m_app->m_renderer && m_app->m_renderer->path_tracer_enabled();
	}

	void setPathTracerEnabled(bool enabled) override
	{
		if (!m_app || !m_app->m_renderer) return;
		const char* envDev = std::getenv("B4_PATHTRACER_CUDA_DEVICE");
		const int dev = envDev ? std::atoi(envDev) : std::max(0, m_eglDevice);
		m_app->m_renderer->enable_path_tracer(enabled, dev);
		if (enabled)
		{
			m_scene.ptWasUsed = true;
			m_app->m_renderer->get_path_tracer().scale = m_traceScale;
		}
#ifdef __APPLE__
		m_gpuSkip = 2;  // Metal waits synchronously for its command buffer, so gpu_ms() is fresh immediately
#else
		m_gpuSkip = 4;
#endif
		m_gpuN = 0;
		m_gpuSum = 0.f;
		m_gpuUpCooldown = 0;
	}

	float traceScale() const override { return pathTracerEnabled() ? m_app->m_renderer->get_path_tracer().scale : 1.f; }
	bool autoScale() const override { return m_autoScale; }
	void setAutoScale(bool enabled) override
	{
		m_autoScale = enabled;
		m_gpuN = 0;
		m_gpuSum = 0.f;
		if (!enabled && pathTracerEnabled()) m_app->m_renderer->get_path_tracer().scale = m_traceScale;
	}

	// Every 20 frames (or a quarter second): fewer pixels if they take longer than the frame rate allows, more if they
	// fit with comfortable headroom. Hysteresis + cooldown after stepping down prevents PT Scale from flickering.
	void followFrameRate(float ms)
	{
		if (m_gpuSkip > 0) --m_gpuSkip;
		if (m_gpuUpCooldown > 0) --m_gpuUpCooldown;
		if (m_gpuSkip > 0 || ms <= 0.f) return;
		m_gpuMs[m_gpuN++] = ms;
		m_gpuSum += ms;
		if (m_gpuN < 20 && (m_gpuN < 3 || m_gpuSum < 250.f)) return;
		const int n = m_gpuN;
		m_gpuN = 0;
		m_gpuSum = 0.f;
		std::sort(m_gpuMs, m_gpuMs + n);
		const float t = m_gpuMs[3 * n / 4], budget = 0.85f * 1000.f / m_targetFps;  // (the rest: the example's step)
		float& scale = m_app->m_renderer->get_path_tracer().scale;
		float s = scale;
		if (t > 1.15f * budget)
		{
			s *= std::sqrt(budget / t);
			m_gpuUpCooldown = 90;  // wait ~1.5s before trying to step back up
		}
		else if (t < 0.60f * budget && m_gpuUpCooldown == 0)
		{
			s *= std::min(1.25f, std::sqrt(0.80f * budget / t));
		}
		s = std::clamp(std::floor(s * 20.f + 0.01f) / 20.f, m_minScale, 1.f);
		if (s == scale) return;
		scale = s;
#ifdef __APPLE__
		m_gpuSkip = 2;  // Metal gpu_ms() reflects the current frame directly
#else
		m_gpuSkip = 12;  // (gpu_ms is a few frames old)
#endif
	}

	void drawPathTracerSettingsGui() override
	{
		if (!pathTracerEnabled()) return;
		TinyPathTracer& t = m_app->m_renderer->get_path_tracer();
		if (!t.last_error().empty()) ImGui::TextWrapped("PT error: %s", t.last_error().c_str());
		bool follow = m_autoScale;
		if (ImGui::Checkbox("Auto upscale", &follow)) setAutoScale(follow);
		if (ImGui::IsItemHovered())
			ImGui::SetTooltip("Traces fewer pixels when the GPU cannot keep up with %.0f FPS, and upscales over time (T)", m_targetFps);
		if (ImGui::SliderFloat("PT Scale", &t.scale, 0.25f, 1.f, "%.2f"))
		{
			m_traceScale = t.scale;
			m_autoScale = false;
		}
		ImGui::SliderFloat("Exposure", &t.exposure, 0.05f, 10.f, "%.2f", ImGuiSliderFlags_Logarithmic);
		const char* tonemaps[] = {"Clamp", "ACES", "Reinhard"};
		ImGui::Combo("Tonemap", &t.tonemap, tonemaps, 3);
		ImGui::Checkbox("Denoise", &t.denoise);
		ImGui::SameLine();
		ImGui::Checkbox("TAA", &t.taa);
		ImGui::SameLine();
		ImGui::Checkbox("Converge", &t.converge);
		static const char* kViews[TINY_PT_VIEW_COUNT] = {
			"Image", "Albedo", "Normals", "Depth", "Diffuse", "Reflections",
			"Noisy", "History", "Noise Est", "Materials", "Clear Coats"};
		ImGui::Combo("Buffer view", &t.view, kViews, TINY_PT_VIEW_COUNT);
	}

	bool vsync() const override { return m_vsync; }
	void setVsync(bool enabled) override
	{
		m_vsync = enabled;
		if (m_app) m_app->set_vsync(m_vsync);
	}
	bool mouseLook() const override { return m_mouseLook; }
	void setMouseLook(bool enabled) override { m_mouseLook = enabled; }

	void setCallbacks(Callbacks cb) override { m_cb = std::move(cb); }

private:
	enum class Gesture
	{
		Idle,
		Orbit,
		Pan,
		Zoom,
		Pick
	};

	bool screenRay(float mx, float my, Vec3& origin, Vec3& dir) const
	{
		if (!m_app || !m_app->m_renderer) return false;
		const int w = m_app->m_renderer->get_screen_width();
		const int h = m_app->m_renderer->get_screen_height();
		if (w < 1 || h < 1) return false;
		TinyCamera* cam = m_app->m_renderer->get_active_camera();
		if (!cam) return false;
		auto view = cam->get_camera_view_matrix2();
		float proj[16];
		activeProjectionMatrix(proj);
		const float u = (2.f * mx / float(w) - 1.f) / proj[0];
		const float v = (1.f - 2.f * my / float(h)) / proj[5];
		TINY::TinyVector3f eye;
		cam->get_camera_position(eye);
		float d[3] = {0.f, 0.f, 0.f};
		for (int i = 0; i < 3; ++i) d[i] = view[4 * i] * u + view[4 * i + 1] * v - view[4 * i + 2];
		const float nearP = cam->get_camera_frustum_near();
		origin = Vec3(eye[0] + d[0] * nearP, eye[1] + d[1] * nearP, eye[2] + d[2] * nearP);
		const float len = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
		if (len < 1e-8f) return false;
		dir = Vec3(d[0] / len, d[1] / len, d[2] / len);
		return true;
	}

	void dolly(float factor)
	{
		if (!m_app || !m_app->m_renderer) return;
		if (TinyCamera* cam = m_app->m_renderer->get_active_camera())
		{
			const float minDist = std::max(0.015f, m_scene.nearPlane * 3.f);
			const float maxDist = std::max(500.f, m_scene.farPlane * 0.9f);
			cam->set_camera_distance(std::clamp(cam->get_camera_distance() * factor, minDist, maxDist));
		}
	}

	void installCallbacks()
	{
		TinyWindowInterface* w = m_app->m_window;
		if (!w) return;

		w->set_keyboard_callback2([this](int key, int down) {
			const int lc = (key >= 0 && key < 128) ? std::tolower(key) : key;
			if (!down) m_keysDown.erase(lc);

			if (m_imguiCtx)
			{
				ImGui::SetCurrentContext(m_imguiCtx);
				ImGuiIO& io = ImGui::GetIO();
				const ImGuiKey ik = tinyKeyToImGui(key);
				if (ik != ImGuiKey_None) io.AddKeyEvent(ik, down != 0);
				if (io.WantTextInput)
				{
					if (down && key >= 32 && key < 127) io.AddInputCharacter(unsigned(key));
					if (key != TINY_KEY_ESCAPE) return;
				}
			}
			if (down) m_keysDown.insert(lc);
			if (m_cb.onKey) m_cb.onKey(key, down != 0);
		});

		w->set_mouse_move_callback2([this](float mx, float my) {
			const float dx = mx - m_mouseX;
			const float dy = my - m_mouseY;
			m_mouseX = mx;
			m_mouseY = my;

			if (m_imguiCtx)
			{
				ImGui::SetCurrentContext(m_imguiCtx);
				ImGui::GetIO().AddMousePosEvent(mx, my);
				if (m_gesture == Gesture::Idle && ImGui::GetIO().WantCaptureMouse) return;
			}
			if (m_gesture == Gesture::Idle && m_cb.onMouse) m_cb.onMouse(mx, my, -1, 0);

			TinyCamera* cam = m_app->m_renderer->get_active_camera();
			if (!cam) return;

			if (m_gesture == Gesture::Orbit)
			{
				const bool activeFlyKeys =
					m_allowFlyLast && (isKeyDown('w') || isKeyDown('a') || isKeyDown('s') || isKeyDown('d') ||
									   isKeyDown('q') || isKeyDown('e'));
				if (m_mouseLook || activeFlyKeys)
				{
					// First-person mouse look: pivot around camera eye, keeping eye fixed in space.
					TINY::TinyVector3f eyeBefore;
					cam->get_camera_position(eyeBefore);
					const float dist = cam->get_camera_distance();
					cam->set_camera_yaw(cam->get_camera_yaw() - dx * 0.25f);
					cam->set_camera_pitch(std::clamp(cam->get_camera_pitch() - dy * 0.25f, -89.f, 89.f));
					float fwd[3] = {0.f, 0.f, 1.f};
					cam->get_camera_forward_vector(fwd);
					cam->set_camera_target_position(eyeBefore[0] + fwd[0] * dist, eyeBefore[1] + fwd[1] * dist,
													eyeBefore[2] + fwd[2] * dist);
				}
				else
				{
					cam->set_camera_yaw(cam->get_camera_yaw() + dx * 0.35f);
					cam->set_camera_pitch(std::clamp(cam->get_camera_pitch() - dy * 0.35f, -89.f, 89.f));
				}
			}
			else if (m_gesture == Gesture::Pan && m_app->m_renderer->get_screen_height() > 0)
			{
				auto view = cam->get_camera_view_matrix2();
				float proj[16];
				activeProjectionMatrix(proj);
				const float scale = 2.f * cam->get_camera_distance() /
									(proj[5] * float(m_app->m_renderer->get_screen_height()));
				TINY::TinyVector3f target;
				cam->get_camera_target_position(target);
				for (int i = 0; i < 3; ++i) target[i] += (dy * view[4 * i + 1] - dx * view[4 * i]) * scale;
				cam->set_camera_target_position(target[0], target[1], target[2]);
			}
			else if (m_gesture == Gesture::Zoom)
			{
				dolly(std::exp(-(dx + dy) * 0.005f));
			}
			else if (m_gesture == Gesture::Pick && m_cb.onDrag)
			{
				// Coalesce high-rate X11 MotionNotify packets to 1 onDrag per frame (flushed right after swap_buffer).
				m_dragPending = true;
				m_dragX = mx;
				m_dragY = my;
			}
		});

		w->set_mouse_button_callback2([this](int button, int down, float mx, float my) {
			m_mouseX = mx;
			m_mouseY = my;
			if (m_imguiCtx)
			{
				ImGui::SetCurrentContext(m_imguiCtx);
				ImGuiIO& io = ImGui::GetIO();
				io.AddMousePosEvent(mx, my);
				// TinyOpenGL3App: left=0, middle=1, right=2; ImGui: left=0, right=1, middle=2
				const int ib = (button == 1) ? 2 : (button == 2 ? 1 : button);
				if (ib >= 0 && ib < 5) io.AddMouseButtonEvent(ib, down != 0);
				if (down && io.WantCaptureMouse) return;
			}
			if (m_gesture == Gesture::Idle && m_cb.onMouse && m_cb.onMouse(mx, my, button, down ? 1 : -1)) return;

			if (button == 2)  // Right button -> pick (or zoom with Ctrl/Alt)
			{
				if (!down)
				{
					m_dragPending = false;
					if (m_gesture == Gesture::Pick && m_cb.onRelease) m_cb.onRelease();
					m_gesture = Gesture::Idle;
					return;
				}
				const bool modZoom = m_app->m_window->is_modifier_key_pressed(TINY_KEY_CONTROL) ||
									 m_app->m_window->is_modifier_key_pressed(TINY_KEY_ALT);
				if (modZoom)
				{
					m_gesture = Gesture::Zoom;
					return;
				}
				Vec3 ro, rd;
				float hitDist = 0.f;
				if (m_cb.onPick && screenRay(mx, my, ro, rd) && m_cb.onPick(ro, rd, hitDist))
				{
					m_pickDist = hitDist;
					m_gesture = Gesture::Pick;
					m_dragPending = false;
				}
				else
				{
					m_gesture = Gesture::Zoom;
				}
			}
			else if (button == 0 || button == 1)
			{
				if (!down)
				{
					if (m_gesture == Gesture::Orbit || m_gesture == Gesture::Pan) m_gesture = Gesture::Idle;
					return;
				}
				if (m_gesture == Gesture::Idle) m_gesture = (button == 0) ? Gesture::Orbit : Gesture::Pan;
			}
		});

		w->set_wheel_callback2([this](float dx, float dy) {
			// Normalize platform wheel scales to notch units: X11=10, Win32=6, macOS=10 (or fractional trackpad),
			// Wayland=100.
			auto wheelSteps = [](float v) -> float {
				if (v == 0.f) return 0.f;
				const float s = (std::fabs(v) >= 50.f) ? (v * 0.01f) : (v * 0.1f);
				return std::clamp(s, -3.f, 3.f);
			};
			const float sx = wheelSteps(dx);
			const float sy = wheelSteps(dy);
			if (m_imguiCtx)
			{
				ImGui::SetCurrentContext(m_imguiCtx);
				ImGuiIO& io = ImGui::GetIO();
				if (io.WantCaptureMouse)
				{
					if (sx != 0.f || sy != 0.f) io.AddMouseWheelEvent(sx, sy);
					return;
				}
			}
			if (sy == 0.f) return;
			if (m_gesture == Gesture::Pick)
			{
				m_pickDist = std::max(0.05f, m_pickDist * std::pow(1.08f, sy));
				m_dragPending = true;
				m_dragX = m_mouseX;
				m_dragY = m_mouseY;
			}
			else
			{
				dolly(std::pow(1.12f, -sy));
			}
		});
	}

	void flushPendingDrag()
	{
		if (!m_dragPending || m_gesture != Gesture::Pick || !m_cb.onDrag) return;
		m_dragPending = false;
		Vec3 ro, rd;
		if (screenRay(m_dragX, m_dragY, ro, rd)) m_cb.onDrag(ro, rd, m_pickDist);
	}

	bool m_headless = false;
	bool m_closeRequested = false;
	bool m_vsync = true;
	int m_eglDevice = -1;
	float m_traceScale = 1.f;
	bool m_autoScale = true;
	float m_targetFps = 60.f, m_minScale = 0.33f;
	float m_gpuMs[20] = {};
	float m_gpuSum = 0.f;
	int m_gpuN = 0, m_gpuSkip = 4, m_gpuUpCooldown = 0;
	std::unique_ptr<TinyOpenGL3App> m_app;
	NativeScene m_scene;
	ImGuiContext* m_imguiCtx = nullptr;
	bool m_glReady = false;
	Callbacks m_cb;
	Gesture m_gesture = Gesture::Idle;
	float m_mouseX = 0.f, m_mouseY = 0.f;
	float m_pickDist = 1.f;
	bool m_dragPending = false;
	float m_dragX = 0.f, m_dragY = 0.f;
	Vec3 m_flyVel{0.f, 0.f, 0.f};
	bool m_mouseLook = true;
	bool m_allowFlyLast = true;
	std::set<int> m_keysDown;
};

}  // namespace

std::unique_ptr<BrowserHost> createBrowserHost() { return std::make_unique<NativeHost>(); }

}  // namespace b4

#endif  // !__EMSCRIPTEN__
