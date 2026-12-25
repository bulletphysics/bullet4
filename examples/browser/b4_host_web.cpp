// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifdef __EMSCRIPTEN__

#include "b4_browser.h"
#include "b4_marble_texture.h"

#include "imgui.h"
#include "imgui_impl_opengl3.h"
#include "visualizer/opengl/tiny_open_sans_compressed.h"
#include "visualizer/opengl/tiny_shape_data.h"

#include <GLES3/gl3.h>
#include <emscripten.h>
#include <emscripten/html5.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace b4
{
namespace
{
constexpr float kPi = 3.14159265358979323846f;

struct Mat4
{
	float m[16]{};  // column-major
	static Mat4 identity()
	{
		Mat4 r;
		r.m[0] = r.m[5] = r.m[10] = r.m[15] = 1.f;
		return r;
	}
};

Mat4 mul(const Mat4& a, const Mat4& b)
{
	Mat4 r;
	for (int c = 0; c < 4; ++c)
		for (int row = 0; row < 4; ++row)
			r.m[c * 4 + row] = a.m[0 * 4 + row] * b.m[c * 4 + 0] + a.m[1 * 4 + row] * b.m[c * 4 + 1] +
							   a.m[2 * 4 + row] * b.m[c * 4 + 2] + a.m[3 * 4 + row] * b.m[c * 4 + 3];
	return r;
}

Vec3 vsub(Vec3 a, Vec3 b) { return Vec3(a.x - b.x, a.y - b.y, a.z - b.z); }
Vec3 vadd(Vec3 a, Vec3 b) { return Vec3(a.x + b.x, a.y + b.y, a.z + b.z); }
Vec3 vmul(Vec3 a, float s) { return Vec3(a.x * s, a.y * s, a.z * s); }
float vdot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
Vec3 vcross(Vec3 a, Vec3 b) { return Vec3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); }
Vec3 vnorm(Vec3 a)
{
	const float l = std::sqrt(vdot(a, a));
	return l > 1e-8f ? vmul(a, 1.f / l) : Vec3(0.f, 0.f, 1.f);
}

Mat4 makeLookAt(Vec3 eye, Vec3 target, Vec3 up)
{
	const Vec3 f = vnorm(vsub(target, eye));
	const Vec3 s = vnorm(vcross(f, up));
	const Vec3 u = vcross(s, f);
	Mat4 r = Mat4::identity();
	r.m[0] = s.x;  r.m[4] = s.y;  r.m[8]  = s.z;  r.m[12] = -vdot(s, eye);
	r.m[1] = u.x;  r.m[5] = u.y;  r.m[9]  = u.z;  r.m[13] = -vdot(u, eye);
	r.m[2] = -f.x; r.m[6] = -f.y; r.m[10] = -f.z; r.m[14] =  vdot(f, eye);
	return r;
}

Mat4 makePerspectiveFromTanHalf(float tanHalfY, float aspect, float zn, float zf)
{
	Mat4 r;
	const float f = 1.f / std::max(tanHalfY, 1e-4f);
	r.m[0] = f / std::max(aspect, 1e-4f);
	r.m[5] = f;
	r.m[10] = (zf + zn) / (zn - zf);
	r.m[11] = -1.f;
	r.m[14] = (2.f * zf * zn) / (zn - zf);
	return r;
}

Mat4 makeOrtho(float l, float r_, float b, float t, float zn, float zf)
{
	Mat4 r = Mat4::identity();
	r.m[0] = 2.f / (r_ - l);
	r.m[5] = 2.f / (t - b);
	r.m[10] = -2.f / (zf - zn);
	r.m[12] = -(r_ + l) / (r_ - l);
	r.m[13] = -(t + b) / (t - b);
	r.m[14] = -(zf + zn) / (zf - zn);
	return r;
}

GLuint compileShader(GLenum type, const char* src)
{
	GLuint s = glCreateShader(type);
	glShaderSource(s, 1, &src, nullptr);
	glCompileShader(s);
	GLint ok = 0;
	glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
	if (!ok)
	{
		char log[1024];
		glGetShaderInfoLog(s, sizeof(log), nullptr, log);
		std::fprintf(stderr, "WebGL2 shader error: %s\n", log);
	}
	return s;
}

GLuint linkProgram(const char* vs, const char* fs)
{
	GLuint v = compileShader(GL_VERTEX_SHADER, vs);
	GLuint f = compileShader(GL_FRAGMENT_SHADER, fs);
	GLuint p = glCreateProgram();
	glAttachShader(p, v);
	glAttachShader(p, f);
	glLinkProgram(p);
	glDeleteShader(v);
	glDeleteShader(f);
	return p;
}

const char* kMeshVS = R"(#version 300 es
precision highp float;
layout(location=0) in vec4 aPos;
layout(location=1) in vec3 aNorm;
layout(location=2) in vec4 iPos;
layout(location=3) in vec4 iQuat;
layout(location=4) in vec4 iColor;
layout(location=5) in vec4 iScale;
layout(location=6) in vec2 aUv;

uniform mat4 uViewProj;
uniform mat4 uLightVP;

out vec3 vWorldPos;
out vec3 vWorldNorm;
out vec4 vColor;
out vec4 vLightSpace;
out vec2 vUv;

vec3 qrot(vec4 q, vec3 v) {
  vec3 t = 2.0 * cross(q.xyz, v);
  return v + q.w * t + cross(q.xyz, t);
}

void main() {
  vec3 wp = iPos.xyz + qrot(iQuat, aPos.xyz * iScale.xyz);
  vec3 wn = normalize(qrot(iQuat, aNorm / max(abs(iScale.xyz), vec3(1e-5))));
  vWorldPos = wp;
  vWorldNorm = wn;
  vColor = iColor;
  vLightSpace = uLightVP * vec4(wp, 1.0);
  vUv = aUv;
  gl_Position = uViewProj * vec4(wp, 1.0);
}
)";

const char* kMeshFS = R"(#version 300 es
precision highp float;
in vec3 vWorldPos;
in vec3 vWorldNorm;
in vec4 vColor;
in vec4 vLightSpace;
in vec2 vUv;

uniform vec3 uLightDir;
uniform vec3 uEyePos;
uniform sampler2D uShadowMap;
uniform sampler2D uDiffuseTex;
uniform int uUseShadow;
uniform int uUseTex;
uniform float uRoughness;
uniform float uMetallic;

out vec4 oColor;

float calcShadow(vec4 ls, float ndl) {
  if (uUseShadow == 0) return 1.0;
  vec3 p = ls.xyz / ls.w * 0.5 + 0.5;
  if (p.x < 0.0 || p.x > 1.0 || p.y < 0.0 || p.y > 1.0 || p.z > 1.0) return 1.0;
  float bias = max(0.0025 * (1.0 - ndl), 0.0008);
  vec2 texel = vec2(1.0 / 2048.0);
  float lit = 0.0;
  for (int x = -1; x <= 1; ++x)
    for (int y = -1; y <= 1; ++y) {
      float d = texture(uShadowMap, p.xy + vec2(x, y) * texel).r;
      lit += (p.z - bias <= d) ? 1.0 : 0.35;
    }
  return lit / 9.0;
}

void main() {
  vec3 N = normalize(vWorldNorm);
  if (!gl_FrontFacing) N = -N;
  vec3 L = normalize(uLightDir);
  vec3 V = normalize(uEyePos - vWorldPos);
  vec3 H = normalize(L + V);
  float ndl = max(dot(N, L), 0.0);
  float shininess = mix(128.0, 14.0, clamp(uRoughness, 0.0, 1.0));
  float specScale = mix(0.45, 0.72, clamp(uMetallic, 0.0, 1.0));
  float spec = pow(max(dot(N, H), 0.0), shininess) * specScale;
  float fresnel = pow(1.0 - max(dot(N, V), 0.0), 4.0) * (1.0 - clamp(uRoughness, 0.0, 1.0)) * 0.28;
  float sh = calcShadow(vLightSpace, ndl);
  float hemi = 0.5 + 0.5 * N.y;
  vec3 ambient = mix(vec3(0.36, 0.40, 0.46), vec3(0.56, 0.62, 0.70), hemi);
  vec3 albedo = vColor.rgb;
  if (uUseTex != 0) albedo *= texture(uDiffuseTex, vUv).rgb;
  vec3 specTint = mix(vec3(0.92, 0.96, 1.0), albedo, clamp(uMetallic, 0.0, 1.0));
  vec3 col = albedo * (ambient + 0.68 * ndl * sh) + specTint * (spec * sh + fresnel);
  oColor = vec4(col, vColor.a);
}
)";

const char* kShadowVS = R"(#version 300 es
precision highp float;
layout(location=0) in vec4 aPos;
layout(location=2) in vec4 iPos;
layout(location=3) in vec4 iQuat;
layout(location=5) in vec4 iScale;
uniform mat4 uLightVP;
vec3 qrot(vec4 q, vec3 v) {
  vec3 t = 2.0 * cross(q.xyz, v);
  return v + q.w * t + cross(q.xyz, t);
}
void main() {
  vec3 wp = iPos.xyz + qrot(iQuat, aPos.xyz * iScale.xyz);
  gl_Position = uLightVP * vec4(wp, 1.0);
}
)";

const char* kShadowFS = R"(#version 300 es
precision highp float;
void main() {}
)";

const char* kLineVS = R"(#version 300 es
precision highp float;
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aCol;
uniform mat4 uViewProj;
out vec3 vCol;
void main() {
  vCol = aCol;
  gl_Position = uViewProj * vec4(aPos, 1.0);
}
)";

const char* kLineFS = R"(#version 300 es
precision highp float;
in vec3 vCol;
out vec4 oColor;
void main() { oColor = vec4(vCol, 1.0); }
)";

struct WebTextureCPU
{
	int width = 0;
	int height = 0;
	std::vector<unsigned char> rgba;
};

struct WebShape
{
	GLuint vao = 0, vbo = 0, ibo = 0, instVbo = 0;
	int numVerts = 0;
	int numIndices = 0;
	int textureIndex = -1;
	bool doubleSided = false;
	float roughness = 0.35f;
	float metallic = 0.0f;
	int ptMaterial = 0;  // 0=Lambertian, 1=Metal, 2=Dielectric, 3=Emissive
	float ptParam = 0.f;
	float coat = 0.f;
	float coatFuzz = 0.f;
	float coatGrazing = 0.f;
	std::vector<float> verts9;
	std::vector<int> indices;
	std::vector<int> instanceIds;
	bool dirty = true;
};

struct WebInstance
{
	int shapeId = -1;
	float pos[4]{0, 0, 0, 0};
	float quat[4]{0, 0, 0, 1};
	float color[4]{1, 1, 1, 1};
	float scale[4]{1, 1, 1, 1};
};

class WebScene final : public ExampleScene
{
public:
	GLuint meshProg = 0, shadowProg = 0, lineProg = 0;
	GLuint shadowFbo = 0, shadowTex = 0;
	GLuint lineVao = 0, lineVbo = 0;

	std::vector<WebShape> shapes;
	std::vector<WebInstance> instances;
	std::vector<GLuint> textures;
	std::vector<WebTextureCPU> texturesCpu;
	int marbleTexId = -1;
	std::vector<float> lineVerts;  // x,y,z, r,g,b
	bool ptStructureDirty = true;
	bool ptInstancesDirty = true;
	std::vector<float> ptInstBuf;

	static constexpr float kDefaultFovDeg = 90.f;  // matches TinyCamera b3CreateFrustum(-near, +near)
	Vec3 camTarget{0, 2, 0};
	float camDist = 18.f;
	float camYaw = 35.f;
	float camPitch = -22.f;
	float camFovDeg = kDefaultFovDeg;
	int upAxis = 1;
	float nearPlane = 0.05f;
	float farPlane = 400.f;
	float bgColor[3]{0.70f, 0.79f, 0.90f};
	Vec3 lightPos{-30.f, 60.f, 40.f};
	float shadowWorldSize = 25.f;

	void initGl()
	{
		meshProg = linkProgram(kMeshVS, kMeshFS);
		shadowProg = linkProgram(kShadowVS, kShadowFS);
		lineProg = linkProgram(kLineVS, kLineFS);

		glGenFramebuffers(1, &shadowFbo);
		glGenTextures(1, &shadowTex);
		glBindTexture(GL_TEXTURE_2D, shadowTex);
		glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT24, 2048, 2048, 0, GL_DEPTH_COMPONENT, GL_UNSIGNED_INT, nullptr);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
		glBindFramebuffer(GL_FRAMEBUFFER, shadowFbo);
		glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, shadowTex, 0);
		glBindFramebuffer(GL_FRAMEBUFFER, 0);

		glGenVertexArrays(1, &lineVao);
		glGenBuffers(1, &lineVbo);
		glBindVertexArray(lineVao);
		glBindBuffer(GL_ARRAY_BUFFER, lineVbo);
		glEnableVertexAttribArray(0);
		glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 6 * sizeof(float), (void*)0);
		glEnableVertexAttribArray(1);
		glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 6 * sizeof(float), (void*)(3 * sizeof(float)));
		glActiveTexture(GL_TEXTURE0);
		glBindVertexArray(0);
	}

	void clear() override
	{
		for (auto& s : shapes)
		{
			if (s.vao) glDeleteVertexArrays(1, &s.vao);
			if (s.vbo) glDeleteBuffers(1, &s.vbo);
			if (s.ibo) glDeleteBuffers(1, &s.ibo);
			if (s.instVbo) glDeleteBuffers(1, &s.instVbo);
		}
		shapes.clear();
		instances.clear();
		for (GLuint t : textures)
			if (t) glDeleteTextures(1, &t);
		textures.clear();
		texturesCpu.clear();
		marbleTexId = -1;
		lineVerts.clear();
		camFovDeg = kDefaultFovDeg;
		ptStructureDirty = true;
		ptInstancesDirty = true;
	}

	int registerTexture(const unsigned char* rgb, int width, int height, bool flipY) override
	{
		if (!rgb || width <= 0 || height <= 0) return -1;
		GLuint tex = 0;
		glGenTextures(1, &tex);
		glBindTexture(GL_TEXTURE_2D, tex);
		glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
		WebTextureCPU cpuTex;
		cpuTex.width = width;
		cpuTex.height = height;
		cpuTex.rgba.resize(size_t(width) * size_t(height) * 4u);
		if (flipY)
		{
			const size_t row = size_t(width) * 3u;
			std::vector<unsigned char> flipped(row * size_t(height));
			for (int y = 0; y < height; ++y)
				std::memcpy(&flipped[size_t(y) * row], &rgb[size_t(height - 1 - y) * row], row);
			glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB8, width, height, 0, GL_RGB, GL_UNSIGNED_BYTE, flipped.data());
			for (size_t p = 0, np = size_t(width) * size_t(height); p < np; ++p)
			{
				cpuTex.rgba[4 * p + 0] = flipped[3 * p + 0];
				cpuTex.rgba[4 * p + 1] = flipped[3 * p + 1];
				cpuTex.rgba[4 * p + 2] = flipped[3 * p + 2];
				cpuTex.rgba[4 * p + 3] = 255;
			}
		}
		else
		{
			glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB8, width, height, 0, GL_RGB, GL_UNSIGNED_BYTE, rgb);
			for (size_t p = 0, np = size_t(width) * size_t(height); p < np; ++p)
			{
				cpuTex.rgba[4 * p + 0] = rgb[3 * p + 0];
				cpuTex.rgba[4 * p + 1] = rgb[3 * p + 1];
				cpuTex.rgba[4 * p + 2] = rgb[3 * p + 2];
				cpuTex.rgba[4 * p + 3] = 255;
			}
		}
		glGenerateMipmap(GL_TEXTURE_2D);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
		textures.push_back(tex);
		texturesCpu.push_back(std::move(cpuTex));
		ptStructureDirty = true;
		return int(textures.size()) - 1;
	}

	int registerMarbleTexture(int size) override
	{
		if (marbleTexId >= 0) return marbleTexId;
		const int sz = std::clamp(size, 64, 512);
		const auto rgb = generateMarbleTextureRGB(sz, 42u);
		marbleTexId = registerTexture(rgb.data(), sz, sz, false);
		return marbleTexId;
	}

	int registerTexturedMesh(const float* verts9, int numVerts, const int* indices, int numIndices, int textureIndex,
							 bool doubleSided) override
	{
		WebShape s;
		s.numVerts = numVerts;
		s.numIndices = numIndices;
		s.textureIndex = textureIndex;
		s.doubleSided = doubleSided;
		glGenVertexArrays(1, &s.vao);
		glGenBuffers(1, &s.vbo);
		glGenBuffers(1, &s.ibo);
		glGenBuffers(1, &s.instVbo);

		glBindVertexArray(s.vao);
		glBindBuffer(GL_ARRAY_BUFFER, s.vbo);
		glBufferData(GL_ARRAY_BUFFER, GLsizeiptr(size_t(numVerts) * 9 * sizeof(float)), verts9, GL_STATIC_DRAW);
		glEnableVertexAttribArray(0);
		glVertexAttribPointer(0, 4, GL_FLOAT, GL_FALSE, 9 * sizeof(float), (void*)0);
		glEnableVertexAttribArray(1);
		glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 9 * sizeof(float), (void*)(4 * sizeof(float)));
		glEnableVertexAttribArray(6);
		glVertexAttribPointer(6, 2, GL_FLOAT, GL_FALSE, 9 * sizeof(float), (void*)(7 * sizeof(float)));

		glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, s.ibo);
		glBufferData(GL_ELEMENT_ARRAY_BUFFER, GLsizeiptr(size_t(numIndices) * sizeof(int)), indices, GL_STATIC_DRAW);

		glBindBuffer(GL_ARRAY_BUFFER, s.instVbo);
		const GLsizei stride = 16 * sizeof(float);
		for (int k = 0; k < 4; ++k)
		{
			glEnableVertexAttribArray(2 + k);
			glVertexAttribPointer(2 + k, 4, GL_FLOAT, GL_FALSE, stride, (void*)(size_t(k) * 4 * sizeof(float)));
			glVertexAttribDivisor(2 + k, 1);
		}
		glBindVertexArray(0);
		if (verts9 && numVerts > 0) s.verts9.assign(verts9, verts9 + size_t(numVerts) * 9u);
		if (indices && numIndices > 0) s.indices.assign(indices, indices + size_t(numIndices));
		shapes.push_back(std::move(s));
		ptStructureDirty = true;
		return int(shapes.size()) - 1;
	}

	void updateMesh(int shapeId, const float* verts9) override
	{
		if (shapeId < 0 || shapeId >= int(shapes.size()) || !verts9) return;
		auto& s = shapes[shapeId];
		if (!s.vbo || s.numVerts <= 0) return;
		glBindBuffer(GL_ARRAY_BUFFER, s.vbo);
		glBufferSubData(GL_ARRAY_BUFFER, 0, GLsizeiptr(size_t(s.numVerts) * 9 * sizeof(float)), verts9);
		s.verts9.assign(verts9, verts9 + size_t(s.numVerts) * 9u);
		ptStructureDirty = true;
	}

	int registerMesh(const float* verts9, int numVerts, const int* indices, int numIndices) override
	{
		return registerTexturedMesh(verts9, numVerts, indices, numIndices, -1, false);
	}

	int registerTexturedBox(float hx, float hy, float hz, int textureIndex, float textureScaling) override
	{
		const int n = int(sizeof(cube_vertices_textured) / (9 * sizeof(float)));
		std::vector<float> v(size_t(n) * 9);
		for (int i = 0; i < n; ++i)
		{
			v[i * 9 + 0] = cube_vertices_textured[i * 9 + 0] * hx;
			v[i * 9 + 1] = cube_vertices_textured[i * 9 + 1] * hy;
			v[i * 9 + 2] = cube_vertices_textured[i * 9 + 2] * hz;
			for (int k = 3; k < 7; ++k) v[i * 9 + k] = cube_vertices_textured[i * 9 + k];
			v[i * 9 + 7] = cube_vertices_textured[i * 9 + 7] * textureScaling;
			v[i * 9 + 8] = cube_vertices_textured[i * 9 + 8] * textureScaling;
		}
		return registerTexturedMesh(v.data(), n, cube_indices, int(sizeof(cube_indices) / sizeof(int)), textureIndex,
									false);
	}

	int registerBox(float hx, float hy, float hz) override { return registerTexturedBox(hx, hy, hz, -1, 1.f); }

	int registerSphere(float radius, int /*lod*/) override
	{
		std::vector<float> v;
		std::vector<int> idx;
		tiny_build_uv_sphere(radius, 18, 24, v, idx);
		return registerMesh(v.data(), int(v.size() / 9), idx.data(), int(idx.size()));
	}

	int registerCapsule(float radius, float halfHeight, int axis) override
	{
		std::vector<float> v;
		std::vector<int> idx;
		tiny_build_uv_sphere(radius, 18, 24, v, idx);
		const int n = int(v.size() / 9);
		for (int i = 0; i < n; ++i)
			v[i * 9 + axis] += (v[i * 9 + axis] > 0.f) ? halfHeight : -halfHeight;
		return registerMesh(v.data(), n, idx.data(), int(idx.size()));
	}

	int registerCylinder(float radius, float halfHeight, int axis) override
	{
		std::vector<float> v;
		std::vector<int> idx;
		tiny_build_uv_sphere(radius, 18, 24, v, idx);
		const int n = int(v.size() / 9);
		for (int i = 0; i < n; ++i)
			v[i * 9 + axis] = (v[i * 9 + axis] > 0.f) ? halfHeight : -halfHeight;
		return registerMesh(v.data(), n, idx.data(), int(idx.size()));
	}

	void setShapeMaterial(int shapeId, MaterialType mat, float param) override
	{
		if (shapeId < 0 || shapeId >= int(shapes.size())) return;
		auto& s = shapes[shapeId];
		s.metallic = (mat == MaterialType::Metal) ? 0.85f : 0.0f;
		s.roughness = std::clamp(param, 0.04f, 1.0f);
		s.ptMaterial = int(mat);
		s.ptParam = param;
		ptStructureDirty = true;
	}

	void setShapeCoat(int shapeId, float reflectance, float fuzz, float grazing) override
	{
		if (shapeId < 0 || shapeId >= int(shapes.size())) return;
		auto& s = shapes[shapeId];
		if (reflectance > 0.1f) s.roughness = std::min(s.roughness, std::clamp(0.08f + fuzz, 0.04f, 0.25f));
		s.coat = reflectance;
		s.coatFuzz = fuzz;
		s.coatGrazing = grazing;
		ptStructureDirty = true;
	}

	int addInstance(int shapeId, Vec3 pos, Quat quat, Vec3 color, Vec3 scale, float opacity) override
	{
		if (shapeId < 0 || shapeId >= int(shapes.size())) return -1;
		WebInstance ins;
		ins.shapeId = shapeId;
		ins.pos[0] = pos.x; ins.pos[1] = pos.y; ins.pos[2] = pos.z;
		ins.quat[0] = quat.x; ins.quat[1] = quat.y; ins.quat[2] = quat.z; ins.quat[3] = quat.w;
		ins.color[0] = color.x; ins.color[1] = color.y; ins.color[2] = color.z; ins.color[3] = opacity;
		ins.scale[0] = scale.x; ins.scale[1] = scale.y; ins.scale[2] = scale.z;
		const int id = int(instances.size());
		instances.push_back(ins);
		shapes[shapeId].instanceIds.push_back(id);
		shapes[shapeId].dirty = true;
		ptStructureDirty = true;
		return id;
	}

	void setTransform(int id, Vec3 pos, Quat quat) override
	{
		if (id < 0 || id >= int(instances.size())) return;
		auto& ins = instances[id];
		ins.pos[0] = pos.x; ins.pos[1] = pos.y; ins.pos[2] = pos.z;
		ins.quat[0] = quat.x; ins.quat[1] = quat.y; ins.quat[2] = quat.z; ins.quat[3] = quat.w;
		shapes[ins.shapeId].dirty = true;
		ptInstancesDirty = true;
	}

	void setColor(int id, Vec3 color, float opacity) override
	{
		if (id < 0 || id >= int(instances.size())) return;
		auto& ins = instances[id];
		ins.color[0] = color.x; ins.color[1] = color.y; ins.color[2] = color.z; ins.color[3] = opacity;
		shapes[ins.shapeId].dirty = true;
		ptStructureDirty = true;
	}

	void commitTransforms() override
	{
		for (auto& s : shapes)
		{
			if (!s.dirty || s.instanceIds.empty()) continue;
			std::vector<float> buf(s.instanceIds.size() * 16);
			for (size_t i = 0; i < s.instanceIds.size(); ++i)
			{
				const auto& ins = instances[s.instanceIds[i]];
				std::memcpy(&buf[i * 16 + 0], ins.pos, 16);
				std::memcpy(&buf[i * 16 + 4], ins.quat, 16);
				std::memcpy(&buf[i * 16 + 8], ins.color, 16);
				std::memcpy(&buf[i * 16 + 12], ins.scale, 16);
			}
			glBindBuffer(GL_ARRAY_BUFFER, s.instVbo);
			glBufferData(GL_ARRAY_BUFFER, GLsizeiptr(buf.size() * sizeof(float)), buf.data(), GL_DYNAMIC_DRAW);
			s.dirty = false;
		}
	}

	void drawLine(Vec3 a, Vec3 b, Vec3 color, float) override
	{
		lineVerts.insert(lineVerts.end(), {a.x, a.y, a.z, color.x, color.y, color.z,
										   b.x, b.y, b.z, color.x, color.y, color.z});
	}

	void setCamera(Vec3 target, float distance, float yawDeg, float pitchDeg, int axis, float nearP,
				   float farP) override
	{
		camTarget = target;
		camDist = distance;
		camYaw = yawDeg;
		camPitch = pitchDeg;
		upAxis = axis;
		nearPlane = nearP;
		farPlane = farP;
	}

	void setCameraFov(float fovDeg) override
	{
		camFovDeg = (fovDeg > 0.f) ? std::clamp(fovDeg, 10.f, 120.f) : kDefaultFovDeg;
	}

	void setCameraTarget(Vec3 target) override { camTarget = target; }

	void shiftCameraTarget(Vec3 delta) override
	{
		camTarget.x += delta.x;
		camTarget.y += delta.y;
		camTarget.z += delta.z;
	}

	void orbitCameraYaw(float deltaDeg) override { camYaw += deltaDeg; }

	void setBackgroundColor(float r, float g, float b) override
	{
		if (std::fabs(bgColor[0] - r) > 1e-4f || std::fabs(bgColor[1] - g) > 1e-4f || std::fabs(bgColor[2] - b) > 1e-4f)
			ptStructureDirty = true;
		bgColor[0] = r;
		bgColor[1] = g;
		bgColor[2] = b;
	}
	void setLightPosition(Vec3 pos) override
	{
		if (std::fabs(lightPos.x - pos.x) > 1e-4f || std::fabs(lightPos.y - pos.y) > 1e-4f ||
			std::fabs(lightPos.z - pos.z) > 1e-4f)
			ptStructureDirty = true;
		lightPos = pos;
	}
	void setShadowMapWorldSize(float s) override { shadowWorldSize = s; }

	Vec3 eyePosition() const
	{
		const float yaw = camYaw * kPi / 180.f;
		const float pitch = camPitch * kPi / 180.f;
		Vec3 back;
		if (upAxis == 2)
			back = Vec3(std::cos(pitch) * std::sin(yaw), -std::cos(pitch) * std::cos(yaw), -std::sin(pitch));
		else
			back = Vec3(-std::cos(pitch) * std::sin(yaw), -std::sin(pitch), -std::cos(pitch) * std::cos(yaw));
		return vadd(camTarget, vmul(back, camDist));
	}

	Vec3 upVec() const { return upAxis == 2 ? Vec3(0, 0, 1) : Vec3(0, 1, 0); }

	float effectiveTanHalf(float aspect) const
	{
		float th = std::tan(camFovDeg * 0.5f * kPi / 180.f);
		// On portrait mobile screens (aspect < 1), widen vertical FOV so horizontal framing keeps full robots in view.
		if (aspect < 1.f) th /= std::max(aspect, 0.56f);
		return th;
	}

	void packPtInstances()
	{
		ptInstBuf.resize(instances.size() * 16u);
		for (size_t i = 0; i < instances.size(); ++i)
		{
			const auto& ins = instances[i];
			float* dst = &ptInstBuf[i * 16u];
			dst[0] = float(ins.shapeId);
			dst[1] = ins.pos[0]; dst[2] = ins.pos[1]; dst[3] = ins.pos[2];
			dst[4] = ins.quat[0]; dst[5] = ins.quat[1]; dst[6] = ins.quat[2]; dst[7] = ins.quat[3];
			dst[8] = ins.scale[0]; dst[9] = ins.scale[1]; dst[10] = ins.scale[2];
			dst[11] = ins.color[0]; dst[12] = ins.color[1]; dst[13] = ins.color[2]; dst[14] = ins.color[3];
			dst[15] = 0.f;
		}
	}

	void renderPathTracer(int cssW, int cssH, int fbW, int fbH, bool showGrid)
	{
		bool moved = false;
		if (ptStructureDirty)
		{
			packPtInstances();
			EM_ASM({
				if (window.B4PT) window.B4PT.beginScene($0, $1, $2, $3, $4, $5, $6);
			}, upAxis, bgColor[0], bgColor[1], bgColor[2], lightPos.x, lightPos.y, lightPos.z);
			for (const auto& t : texturesCpu)
			{
				EM_ASM({
					if (window.B4PT) window.B4PT.addTexture($0, $1, $2);
				}, t.rgba.data(), t.width, t.height);
			}
			for (const auto& s : shapes)
			{
				EM_ASM({
					if (window.B4PT) window.B4PT.addShape($0, $1, $2, $3, $4, $5, $6, $7, $8, $9);
				}, s.verts9.empty() ? nullptr : s.verts9.data(), int(s.verts9.size() / 9),
				   s.indices.empty() ? nullptr : s.indices.data(), int(s.indices.size()), s.textureIndex,
				   s.ptMaterial, s.ptParam, s.coat, s.coatFuzz, s.coatGrazing);
			}
			EM_ASM({
				if (window.B4PT) window.B4PT.finishScene($0, $1);
			}, ptInstBuf.empty() ? nullptr : ptInstBuf.data(), int(instances.size()));
			ptStructureDirty = false;
			ptInstancesDirty = false;
			moved = true;
		}
		else if (ptInstancesDirty)
		{
			packPtInstances();
			EM_ASM({
				if (window.B4PT) window.B4PT.updateInstances($0, $1);
			}, ptInstBuf.empty() ? nullptr : ptInstBuf.data(), int(instances.size()));
			ptInstancesDirty = false;
			moved = true;
		}

		const Vec3 eye = eyePosition();
		const Vec3 up = upVec();
		const float aspect = float(std::max(cssW, 1)) / float(std::max(cssH, 1));
		const float fovYDeg = 2.f * std::atan(effectiveTanHalf(aspect)) * 180.f / kPi;
		EM_ASM({
			if (window.B4PT) window.B4PT.render($0, $1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12);
		}, eye.x, eye.y, eye.z, camTarget.x, camTarget.y, camTarget.z, up.x, up.y, up.z, fovYDeg, cssW, cssH,
		   moved ? 1 : 0);

		// Transparent WebGL2 overlay pass (Dear ImGui + optional grid/debug lines composited over #pt-canvas)
		glViewport(0, 0, fbW, fbH);
		glClearColor(0.f, 0.f, 0.f, 0.f);
		glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
		if (showGrid)
		{
			const Vec3 gc(0.32f, 0.35f, 0.40f);
			for (int i = -15; i <= 15; ++i)
			{
				const float f = float(i);
				if (upAxis == 2)
				{
					drawLine(Vec3(f, -15, 0), Vec3(f, 15, 0), gc, 1.f);
					drawLine(Vec3(-15, f, 0), Vec3(15, f, 0), gc, 1.f);
				}
				else
				{
					drawLine(Vec3(f, 0, -15), Vec3(f, 0, 15), gc, 1.f);
					drawLine(Vec3(-15, 0, f), Vec3(15, 0, f), gc, 1.f);
				}
			}
		}
		if (!lineVerts.empty())
		{
			const Mat4 view = makeLookAt(eye, camTarget, up);
			const Mat4 proj = makePerspectiveFromTanHalf(effectiveTanHalf(aspect), aspect, nearPlane, farPlane);
			const Mat4 vp = mul(proj, view);
			glUseProgram(lineProg);
			glUniformMatrix4fv(glGetUniformLocation(lineProg, "uViewProj"), 1, GL_FALSE, vp.m);
			glBindVertexArray(lineVao);
			glBindBuffer(GL_ARRAY_BUFFER, lineVbo);
			glBufferData(GL_ARRAY_BUFFER, GLsizeiptr(lineVerts.size() * sizeof(float)), lineVerts.data(),
						 GL_DYNAMIC_DRAW);
			glDrawArrays(GL_LINES, 0, GLsizei(lineVerts.size() / 6));
			lineVerts.clear();
			glBindVertexArray(0);
		}
	}

	void render(int fbW, int fbH, bool showGrid)
	{
		commitTransforms();
		const Vec3 eye = eyePosition();
		const Mat4 view = makeLookAt(eye, camTarget, upVec());
		const float aspect = float(fbW) / float(std::max(fbH, 1));
		const Mat4 proj = makePerspectiveFromTanHalf(effectiveTanHalf(aspect), aspect, nearPlane, farPlane);
		const Mat4 vp = mul(proj, view);

		const Vec3 lDir = vnorm(lightPos);
		const Vec3 lEye = vadd(camTarget, vmul(lDir, shadowWorldSize * 1.5f));
		const Vec3 lUp = std::fabs(vdot(lDir, upVec())) > 0.95f ? Vec3(1, 0, 0) : upVec();
		const Mat4 lvp = mul(makeOrtho(-shadowWorldSize, shadowWorldSize, -shadowWorldSize, shadowWorldSize,
									   shadowWorldSize * 0.05f, shadowWorldSize * 4.f),
							 makeLookAt(lEye, camTarget, lUp));

		// Shadow pass
		glEnable(GL_DEPTH_TEST);
		glViewport(0, 0, 2048, 2048);
		glBindFramebuffer(GL_FRAMEBUFFER, shadowFbo);
		glClear(GL_DEPTH_BUFFER_BIT);
		glUseProgram(shadowProg);
		glUniformMatrix4fv(glGetUniformLocation(shadowProg, "uLightVP"), 1, GL_FALSE, lvp.m);
		for (const auto& s : shapes)
		{
			if (s.instanceIds.empty()) continue;
			glBindVertexArray(s.vao);
			glDrawElementsInstanced(GL_TRIANGLES, s.numIndices, GL_UNSIGNED_INT, nullptr, GLsizei(s.instanceIds.size()));
		}
		glBindFramebuffer(GL_FRAMEBUFFER, 0);

		// Main pass
		glViewport(0, 0, fbW, fbH);
		glClearColor(bgColor[0], bgColor[1], bgColor[2], 1.f);
		glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

		glUseProgram(meshProg);
		glUniformMatrix4fv(glGetUniformLocation(meshProg, "uViewProj"), 1, GL_FALSE, vp.m);
		glUniformMatrix4fv(glGetUniformLocation(meshProg, "uLightVP"), 1, GL_FALSE, lvp.m);
		glUniform3f(glGetUniformLocation(meshProg, "uLightDir"), lDir.x, lDir.y, lDir.z);
		glUniform3f(glGetUniformLocation(meshProg, "uEyePos"), eye.x, eye.y, eye.z);
		glUniform1i(glGetUniformLocation(meshProg, "uUseShadow"), 1);
		glActiveTexture(GL_TEXTURE0);
		glBindTexture(GL_TEXTURE_2D, shadowTex);
		glUniform1i(glGetUniformLocation(meshProg, "uShadowMap"), 0);
		glUniform1i(glGetUniformLocation(meshProg, "uDiffuseTex"), 1);

		const GLint locUseTex = glGetUniformLocation(meshProg, "uUseTex");
		const GLint locRough = glGetUniformLocation(meshProg, "uRoughness");
		const GLint locMetal = glGetUniformLocation(meshProg, "uMetallic");
		for (const auto& s : shapes)
		{
			if (s.instanceIds.empty()) continue;
			if (s.doubleSided)
				glDisable(GL_CULL_FACE);
			else
				glEnable(GL_CULL_FACE);
			if (s.textureIndex >= 0 && s.textureIndex < int(textures.size()))
			{
				glActiveTexture(GL_TEXTURE1);
				glBindTexture(GL_TEXTURE_2D, textures[s.textureIndex]);
				glUniform1i(locUseTex, 1);
			}
			else
			{
				glUniform1i(locUseTex, 0);
			}
			glUniform1f(locRough, s.roughness);
			glUniform1f(locMetal, s.metallic);
			glBindVertexArray(s.vao);
			glDrawElementsInstanced(GL_TRIANGLES, s.numIndices, GL_UNSIGNED_INT, nullptr, GLsizei(s.instanceIds.size()));
		}
		glDisable(GL_CULL_FACE);

		// Grid + debug lines
		if (showGrid)
		{
			const Vec3 gc(0.32f, 0.35f, 0.40f);
			for (int i = -15; i <= 15; ++i)
			{
				const float f = float(i);
				if (upAxis == 2)
				{
					drawLine(Vec3(f, -15, 0), Vec3(f, 15, 0), gc, 1.f);
					drawLine(Vec3(-15, f, 0), Vec3(15, f, 0), gc, 1.f);
				}
				else
				{
					drawLine(Vec3(f, 0, -15), Vec3(f, 0, 15), gc, 1.f);
					drawLine(Vec3(-15, 0, f), Vec3(15, 0, f), gc, 1.f);
				}
			}
		}

		if (!lineVerts.empty())
		{
			glUseProgram(lineProg);
			glUniformMatrix4fv(glGetUniformLocation(lineProg, "uViewProj"), 1, GL_FALSE, vp.m);
			glBindVertexArray(lineVao);
			glBindBuffer(GL_ARRAY_BUFFER, lineVbo);
			glBufferData(GL_ARRAY_BUFFER, GLsizeiptr(lineVerts.size() * sizeof(float)), lineVerts.data(), GL_DYNAMIC_DRAW);
			glDrawArrays(GL_LINES, 0, GLsizei(lineVerts.size() / 6));
			lineVerts.clear();
		}
		glActiveTexture(GL_TEXTURE0);
		glBindVertexArray(0);
	}
};

class WebHost final : public BrowserHost
{
public:
	~WebHost() override { shutdown(); }

	bool init(const BrowserOptions&) override
	{
		EmscriptenWebGLContextAttributes attrs;
		emscripten_webgl_init_context_attributes(&attrs);
		attrs.majorVersion = 2;
		attrs.minorVersion = 0;
		attrs.alpha = EM_TRUE;
		attrs.premultipliedAlpha = EM_TRUE;
		attrs.depth = EM_TRUE;
		attrs.antialias = EM_TRUE;
		m_ctx = emscripten_webgl_create_context("#canvas", &attrs);
		if (m_ctx <= 0)
		{
			std::fprintf(stderr, "WebHost: failed to create WebGL2 context\n");
			return false;
		}
		emscripten_webgl_make_context_current(m_ctx);
		updateCanvasSize();
		m_scene.initGl();

		m_imguiCtx = ImGui::CreateContext();
		ImGui::SetCurrentContext(m_imguiCtx);
		ImGuiIO& io = ImGui::GetIO();
		io.IniFilename = nullptr;
		io.Fonts->AddFontFromMemoryCompressedBase85TTF(OpenSans_compressed_data_base85, 14.f);
		ImGui_ImplOpenGL3_Init("#version 300 es");

		emscripten_set_mousedown_callback("#canvas", this, EM_TRUE, onMouseDown);
		emscripten_set_mouseup_callback(EMSCRIPTEN_EVENT_TARGET_WINDOW, this, EM_TRUE, onMouseUp);
		emscripten_set_mousemove_callback(EMSCRIPTEN_EVENT_TARGET_WINDOW, this, EM_TRUE, onMouseMove);
		emscripten_set_wheel_callback("#canvas", this, EM_TRUE, onWheel);
		emscripten_set_keydown_callback(EMSCRIPTEN_EVENT_TARGET_WINDOW, this, EM_TRUE, onKeyDown);
		emscripten_set_keyup_callback(EMSCRIPTEN_EVENT_TARGET_WINDOW, this, EM_TRUE, onKeyUp);
		return true;
	}

	void shutdown() override
	{
		m_scene.clear();
		if (m_imguiCtx)
		{
			ImGui::SetCurrentContext(m_imguiCtx);
			ImGui_ImplOpenGL3_Shutdown();
			ImGui::DestroyContext(m_imguiCtx);
			m_imguiCtx = nullptr;
		}
	}

	bool shouldClose() const override { return m_close; }
	void requestClose() override { m_close = true; }
	ExampleScene& scene() override { return m_scene; }

	void beginFrame(float dt) override
	{
		updateCanvasSize();
		ImGui::SetCurrentContext(m_imguiCtx);
		ImGuiIO& io = ImGui::GetIO();
		io.DisplaySize = ImVec2(float(m_cssW), float(m_cssH));
		io.DisplayFramebufferScale = ImVec2(m_dpr, m_dpr);
		io.DeltaTime = std::clamp(dt, 1e-4f, 0.2f);
		ImGui_ImplOpenGL3_NewFrame();
		ImGui::NewFrame();
	}

	void renderScene(bool showGrid) override
	{
		const bool ptActive =
			EM_ASM_INT({ return (window.B4PT && window.B4PT.isEnabled() && window.B4PT.isReady()) ? 1 : 0; }) != 0;
		if (ptActive && !m_scene.instances.empty())
		{
			m_scene.renderPathTracer(m_cssW, m_cssH, m_fbW, m_fbH, showGrid);
		}
		else
		{
			if (ptActive) EM_ASM({ if (window.B4PT) window.B4PT.setCanvasVisible(0); });
			m_scene.render(m_fbW, m_fbH, showGrid);
		}
	}

	bool supportsPathTracer() const override
	{
		return EM_ASM_INT({ return (window.B4PT && window.B4PT.isSupported()) ? 1 : 0; }) != 0;
	}

	bool pathTracerEnabled() const override
	{
		return EM_ASM_INT({ return (window.B4PT && window.B4PT.isEnabled()) ? 1 : 0; }) != 0;
	}

	void setPathTracerEnabled(bool enabled) override
	{
		EM_ASM({ if (window.B4PT) window.B4PT.setEnabled($0); }, enabled ? 1 : 0);
		if (enabled) m_scene.ptStructureDirty = true;
	}

	void drawPathTracerSettingsGui() override
	{
		const bool ready = EM_ASM_INT({ return (window.B4PT && window.B4PT.isReady()) ? 1 : 0; }) != 0;
		if (!ready)
		{
			ImGui::TextDisabled("Compiling WebGPU path tracer shaders...");
			return;
		}
		float scale = float(EM_ASM_DOUBLE({ return window.B4PT ? window.B4PT.getScale() : 0.75; }));
		if (ImGui::SliderFloat("Render Scale", &scale, 0.33f, 1.0f, "%.2f"))
			EM_ASM({ if (window.B4PT) window.B4PT.setScale($0); }, scale);
		float exp = float(EM_ASM_DOUBLE({ return window.B4PT ? window.B4PT.getExposure() : 0.9; }));
		if (ImGui::SliderFloat("Exposure", &exp, 0.2f, 2.5f, "%.2f"))
			EM_ASM({ if (window.B4PT) window.B4PT.setExposure($0); }, exp);
		int tm = EM_ASM_INT({ return window.B4PT ? window.B4PT.getTonemap() : 1; });
		const char* tms[] = {"Clamp", "ACES", "Reinhard"};
		if (ImGui::Combo("Tonemap", &tm, tms, 3))
			EM_ASM({ if (window.B4PT) window.B4PT.setTonemap($0); }, tm);
		bool den = EM_ASM_INT({ return window.B4PT ? window.B4PT.getDenoise() : 1; }) != 0;
		if (ImGui::Checkbox("Denoiser (SVGF)", &den))
			EM_ASM({ if (window.B4PT) window.B4PT.setDenoise($0); }, den ? 1 : 0);
		ImGui::SameLine();
		bool taa = EM_ASM_INT({ return window.B4PT ? window.B4PT.getTaa() : 1; }) != 0;
		if (ImGui::Checkbox("TAA", &taa))
			EM_ASM({ if (window.B4PT) window.B4PT.setTaa($0); }, taa ? 1 : 0);
		ImGui::SameLine();
		bool sharc = EM_ASM_INT({ return window.B4PT ? window.B4PT.getSharc() : 1; }) != 0;
		if (ImGui::Checkbox("SHARC GI", &sharc))
			EM_ASM({ if (window.B4PT) window.B4PT.setSharc($0); }, sharc ? 1 : 0);
	}

	void endFrame(const std::string&) override
	{
		ImGui::SetCurrentContext(m_imguiCtx);
		ImGui::Render();
		ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
	}

	int width() const override { return m_cssW; }
	int height() const override { return m_cssH; }
	float dpiScale() const override { return m_dpr; }
	bool isKeyDown(int key) const override { return m_keys.count(std::tolower(key)) > 0; }
	bool mouseLook() const override { return m_mouseLook; }
	void setMouseLook(bool enabled) override { m_mouseLook = enabled; }

	void setCallbacks(Callbacks cb) override { m_cb = std::move(cb); }

private:
	void updateCanvasSize()
	{
		double cssW = 1280, cssH = 720;
		emscripten_get_element_css_size("#canvas", &cssW, &cssH);
		m_dpr = float(std::min(emscripten_get_device_pixel_ratio(), 2.0));
		m_cssW = std::max(1, int(cssW));
		m_cssH = std::max(1, int(cssH));
		const int fbW = std::max(1, int(cssW * m_dpr));
		const int fbH = std::max(1, int(cssH * m_dpr));
		if (fbW != m_fbW || fbH != m_fbH)
		{
			m_fbW = fbW;
			m_fbH = fbH;
			emscripten_set_canvas_element_size("#canvas", m_fbW, m_fbH);
		}
	}

	bool screenRay(float mx, float my, Vec3& origin, Vec3& dir) const
	{
		const Vec3 eye = m_scene.eyePosition();
		const Vec3 f = vnorm(vsub(m_scene.camTarget, eye));
		const Vec3 s = vnorm(vcross(f, m_scene.upVec()));
		const Vec3 u = vcross(s, f);
		const float aspect = float(m_cssW) / float(std::max(m_cssH, 1));
		const float tanHalf = m_scene.effectiveTanHalf(aspect);
		const float ndcX = (2.f * mx / float(std::max(m_cssW, 1)) - 1.f) * aspect * tanHalf;
		const float ndcY = (1.f - 2.f * my / float(std::max(m_cssH, 1))) * tanHalf;
		dir = vnorm(vadd(vadd(f, vmul(s, ndcX)), vmul(u, ndcY)));
		origin = vadd(eye, vmul(dir, m_scene.nearPlane));
		return true;
	}

	static EM_BOOL onMouseDown(int, const EmscriptenMouseEvent* e, void* ud)
	{
		auto* self = static_cast<WebHost*>(ud);
		const float mx = float(e->targetX), my = float(e->targetY);
		self->m_mouseX = mx;
		self->m_mouseY = my;
		ImGui::SetCurrentContext(self->m_imguiCtx);
		ImGuiIO& io = ImGui::GetIO();
		io.AddMousePosEvent(mx, my);
		// DOM: left=0, middle=1, right=2; ImGui: left=0, right=1, middle=2
		const int ib = (e->button == 1) ? 2 : (e->button == 2 ? 1 : 0);
		io.AddMouseButtonEvent(ib, true);
		if (io.WantCaptureMouse) return EM_TRUE;

		if (e->button == 2)
		{
			Vec3 ro, rd;
			float hit = 0.f;
			if (self->m_cb.onPick && self->screenRay(mx, my, ro, rd) && self->m_cb.onPick(ro, rd, hit))
			{
				self->m_pickDist = hit;
				self->m_gesture = 3;
			}
		}
		else if (e->button == 0)
			self->m_gesture = 1;
		else if (e->button == 1)
			self->m_gesture = 2;
		return EM_TRUE;
	}

	static EM_BOOL onMouseUp(int, const EmscriptenMouseEvent* e, void* ud)
	{
		auto* self = static_cast<WebHost*>(ud);
		ImGui::SetCurrentContext(self->m_imguiCtx);
		const int ib = (e->button == 1) ? 2 : (e->button == 2 ? 1 : 0);
		ImGui::GetIO().AddMouseButtonEvent(ib, false);
		if (self->m_gesture == 3 && self->m_cb.onRelease) self->m_cb.onRelease();
		self->m_gesture = 0;
		return EM_FALSE;
	}

	static EM_BOOL onMouseMove(int, const EmscriptenMouseEvent* e, void* ud)
	{
		auto* self = static_cast<WebHost*>(ud);
		const float mx = float(e->targetX), my = float(e->targetY);
		const float dx = mx - self->m_mouseX, dy = my - self->m_mouseY;
		self->m_mouseX = mx;
		self->m_mouseY = my;
		ImGui::SetCurrentContext(self->m_imguiCtx);
		ImGui::GetIO().AddMousePosEvent(mx, my);
		if (self->m_gesture == 0 && ImGui::GetIO().WantCaptureMouse) return EM_FALSE;

		if (self->m_gesture == 1)
		{
			if (self->m_mouseLook)
			{
				const Vec3 eyeBefore = self->m_scene.eyePosition();
				self->m_scene.camYaw -= dx * 0.25f;
				self->m_scene.camPitch = std::clamp(self->m_scene.camPitch - dy * 0.25f, -89.f, 89.f);
				const Vec3 eyeAfter = self->m_scene.eyePosition();
				self->m_scene.camTarget = vadd(self->m_scene.camTarget, vsub(eyeBefore, eyeAfter));
			}
			else
			{
				self->m_scene.camYaw += dx * 0.35f;
				self->m_scene.camPitch = std::clamp(self->m_scene.camPitch - dy * 0.35f, -89.f, 89.f);
			}
		}
		else if (self->m_gesture == 2)
		{
			const Vec3 eye = self->m_scene.eyePosition();
			const Vec3 f = vnorm(vsub(self->m_scene.camTarget, eye));
			const Vec3 right = vnorm(vcross(f, self->m_scene.upVec()));
			const Vec3 up = vcross(right, f);
			const float scale = self->m_scene.camDist * 0.002f;
			self->m_scene.camTarget = vadd(self->m_scene.camTarget, vadd(vmul(right, -dx * scale), vmul(up, dy * scale)));
		}
		else if (self->m_gesture == 3 && self->m_cb.onDrag)
		{
			Vec3 ro, rd;
			if (self->screenRay(mx, my, ro, rd)) self->m_cb.onDrag(ro, rd, self->m_pickDist);
		}
		return EM_FALSE;
	}

	static EM_BOOL onWheel(int, const EmscriptenWheelEvent* e, void* ud)
	{
		auto* self = static_cast<WebHost*>(ud);
		ImGui::SetCurrentContext(self->m_imguiCtx);
		// Normalize DOM deltaMode (0=pixel, 1=line, 2=page) to approximate CSS pixels.
		const float unit = (e->deltaMode == 1) ? 24.f : (e->deltaMode == 2 ? 240.f : 1.f);
		const float dyPx = std::clamp(float(e->deltaY) * unit, -200.f, 200.f);
		if (ImGui::GetIO().WantCaptureMouse)
		{
			ImGui::GetIO().AddMouseWheelEvent(0.f, -dyPx / 48.f);
			return EM_TRUE;
		}
		const float factor = std::exp(dyPx * 0.0018f);
		self->m_scene.camDist = std::clamp(self->m_scene.camDist * factor, 0.02f, 500.f);
		return EM_TRUE;
	}

	static int domKeyCode(const EmscriptenKeyboardEvent* e)
	{
		if (std::strcmp(e->key, "Escape") == 0) return 27;
		if (std::strcmp(e->key, "Tab") == 0) return 9;
		if (std::strcmp(e->key, "Backspace") == 0) return 8;
		if (std::strcmp(e->key, "Enter") == 0) return 13;
		if (std::strcmp(e->key, "ArrowLeft") == 0) return kKeyLeft;
		if (std::strcmp(e->key, "ArrowRight") == 0) return kKeyRight;
		if (std::strcmp(e->key, "ArrowUp") == 0) return kKeyUp;
		if (std::strcmp(e->key, "ArrowDown") == 0) return kKeyDown;
		if (std::strcmp(e->key, "Shift") == 0) return kKeyShift;
		if (e->key[0] && !e->key[1]) return static_cast<unsigned char>(e->key[0]);
		return 0;
	}

	static EM_BOOL onKeyDown(int, const EmscriptenKeyboardEvent* e, void* ud)
	{
		auto* self = static_cast<WebHost*>(ud);
		const int k = domKeyCode(e);
		if (k) self->m_keys.insert((k >= 0 && k < 128) ? std::tolower(k) : k);
		ImGui::SetCurrentContext(self->m_imguiCtx);
		ImGuiIO& io = ImGui::GetIO();
		if (k == 8) io.AddKeyEvent(ImGuiKey_Backspace, true);
		else if (k == 13) io.AddKeyEvent(ImGuiKey_Enter, true);
		else if (k == 27) io.AddKeyEvent(ImGuiKey_Escape, true);
		if (io.WantTextInput)
		{
			if (k >= 32 && k < 127) io.AddInputCharacter(unsigned(k));
			return EM_TRUE;
		}
		if (k && self->m_cb.onKey) self->m_cb.onKey(k, true);
		return (k == 9 || k == ' ' || (k >= kKeyLeft && k <= kKeyDown)) ? EM_TRUE : EM_FALSE;
	}

	static EM_BOOL onKeyUp(int, const EmscriptenKeyboardEvent* e, void* ud)
	{
		auto* self = static_cast<WebHost*>(ud);
		const int k = domKeyCode(e);
		if (k) self->m_keys.erase((k >= 0 && k < 128) ? std::tolower(k) : k);
		ImGui::SetCurrentContext(self->m_imguiCtx);
		if (k == 8) ImGui::GetIO().AddKeyEvent(ImGuiKey_Backspace, false);
		else if (k == 13) ImGui::GetIO().AddKeyEvent(ImGuiKey_Enter, false);
		else if (k == 27) ImGui::GetIO().AddKeyEvent(ImGuiKey_Escape, false);
		if (k && self->m_cb.onKey) self->m_cb.onKey(k, false);
		return EM_FALSE;
	}

	EMSCRIPTEN_WEBGL_CONTEXT_HANDLE m_ctx = 0;
	WebScene m_scene;
	ImGuiContext* m_imguiCtx = nullptr;
	Callbacks m_cb;
	int m_cssW = 1280, m_cssH = 720, m_fbW = 1280, m_fbH = 720;
	float m_dpr = 1.f;
	int m_gesture = 0;  // 0 idle, 1 orbit, 2 pan, 3 pick
	bool m_mouseLook = true;
	float m_mouseX = 0.f, m_mouseY = 0.f, m_pickDist = 1.f;
	bool m_close = false;
	std::set<int> m_keys;
};

}  // namespace

std::unique_ptr<BrowserHost> createBrowserHost() { return std::make_unique<WebHost>(); }

}  // namespace b4

#endif  // __EMSCRIPTEN__
