// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Bullet 4 zero-physics-dependency native binary I/O (.b4) — Newton Physics aligned schema
// Pure FlatBuffers + 64B-aligned SoA (Transform/SpatialVector == wp.transform/wp.spatial_vector) + embedded .bfbs DNA.
#pragma once

#include "b4_scene_generated.h"

#include <cstddef>
#include <cstdint>
#include <ostream>
#include <string>
#include <vector>

namespace b4
{
namespace io
{

// Owns or memory-maps a 64-byte aligned .b4 FlatBuffer with zero physics-engine dependencies.
class SceneBuffer
{
public:
	SceneBuffer() = default;
	~SceneBuffer();
	SceneBuffer(const SceneBuffer&) = delete;
	SceneBuffer& operator=(const SceneBuffer&) = delete;
	SceneBuffer(SceneBuffer&& other) noexcept;
	SceneBuffer& operator=(SceneBuffer&& other) noexcept;

	bool loadFromFile(const std::string& path, std::string* errOut = nullptr);
	bool loadFromMemory(const uint8_t* data, size_t size, std::string* errOut = nullptr);
	void reset();

	const uint8_t* data() const { return m_data; }
	size_t size() const { return m_size; }
	bool valid() const { return m_data != nullptr && m_size >= 8; }
	bool isMapped() const { return m_mapped; }

	const SceneFile* root() const { return valid() ? GetSceneFile(m_data) : nullptr; }

private:
	uint8_t* m_data = nullptr;
	size_t m_size = 0;
	bool m_mapped = false;
	bool m_alignedAlloc = false;
};

struct WriterTexture
{
	std::string name;
	int32_t width = 0;
	int32_t height = 0;
	int32_t channels = 3;
	TextureCodec codec = TextureCodec::RawRGB;
	std::vector<uint8_t> pixels;
	bool flipY = false;
};

struct WriterMaterial
{
	std::string name;
	MaterialKind kind = MaterialKind::Lambertian;
	Vec4 albedo{1.f, 1.f, 1.f, 1.f};
	float roughness = 0.35f;
	float metallic = 0.0f;
	int32_t textureIndex = -1;
	float textureScale = 1.0f;
	float clearcoat = 0.0f;
	float clearcoatRoughness = 0.05f;
	float opacity = 1.0f;
};

struct WriterLight
{
	std::string name;
	LightKind kind = LightKind::Directional;
	Vec3 position{10.f, 20.f, 10.f};
	Vec3 direction{-0.4f, -0.8f, -0.4f};
	Vec3 color{1.f, 1.f, 1.f};
	float intensity = 1.0f;
	bool castShadows = true;
};

struct WriterSky
{
	Vec3 zenith{0.09f, 0.15f, 0.29f};
	Vec3 horizon{0.32f, 0.39f, 0.52f};
	Vec3 ground{0.18f, 0.21f, 0.24f};
	Vec3 background{0.74f, 0.83f, 0.93f};
	float exposure = 1.0f;
};

struct WriterGeoShape
{
	std::string label;
	GeoType geoType = GeoType::Box;
	Vec3 halfExtents{0.5f, 0.5f, 0.5f};
	float radius = 0.5f;
	float halfHeight = 0.5f;
	int32_t upAxis = 1;
	int32_t materialIndex = -1;
	bool doubleSided = false;
	std::vector<Vec3> vertices;
	std::vector<Vec3> normals;
	std::vector<float> uvs;
	std::vector<int32_t> indices;
};

struct WriterStateFrame
{
	double simTime = 0.0;
	uint64_t stepIndex = 0;
	std::vector<Transform> bodyQ;
	std::vector<SpatialVector> bodyQd;
	std::vector<float> jointQ;
	std::vector<float> jointQd;
	std::vector<Vec3> rigidContactPoint0;
	std::vector<Vec3> rigidContactNormal;
	std::vector<float> rigidContactDepth;
	std::vector<int32_t> rigidContactShape0;
	std::vector<int32_t> rigidContactShape1;
	std::vector<float> obsState;
	std::vector<float> action;
	float reward = 0.f;
};

#ifndef B4_IO_ENGINE_VERSION
#define B4_IO_ENGINE_VERSION "4.0.0-alpha"
#endif

// High-level writer producing 64-byte-aligned Newton-compatible .b4 files with embedded .bfbs DNA.
struct SceneWriterData
{
	std::string name = "Untitled Bullet 4 Scene";
	std::string description;
	std::string sourceEngine = std::string("bullet4-") + B4_IO_ENGINE_VERSION;
	int32_t worldCount = 1;
	int32_t upAxis = 1;
	Vec3 gravity{0.f, -9.81f, 0.f};

	bool marbleFloor = true;
	float floorHalfExtent = 40.f;
	float floorTilePeriod = 4.f;
	Vec3 backgroundColor{0.74f, 0.83f, 0.93f};
	Vec3 lightPosition{10.f, 20.f, 10.f};
	float shadowMapWorldSize = 25.f;

	Vec3 camTarget{0.f, 1.5f, 0.f};
	float camDistance = 12.f;
	float camYaw = 38.f;
	float camPitch = -24.f;

	std::string solverName = "pgs";
	std::string broadphase = "sap";
	int32_t substeps = 4;
	float dt = 1.f / 60.f;

	std::vector<WriterTexture> textures;
	std::vector<WriterMaterial> materials;
	std::vector<WriterLight> lights;
	bool hasSky = false;
	WriterSky sky;
	std::vector<WriterGeoShape> shapes;

	// Batched SoA ModelData (Newton naming: body_q, body_qd, body_mass, shape_index, shape_material_mu, ...)
	std::vector<Transform> bodyQ;
	std::vector<SpatialVector> bodyQd;
	std::vector<float> bodyMass;
	std::vector<Vec3> bodyCom;
	std::vector<int32_t> bodyWorld;
	std::vector<int32_t> shapeIndex;
	std::vector<float> shapeMaterialMu;
	std::vector<float> shapeMaterialRestitution;
	std::vector<Vec3> shapeColor;
	std::vector<Vec3> shapeScale;
	uint64_t gpuLayoutHash = 0;
	std::vector<GpuRigidBodyData> gpuBodies;

	// Optional recorded StateFrames
	std::vector<WriterStateFrame> states;
	float fps = 60.f;
	std::string taskDescription;
	std::string robotType;

	bool embedSchemaDna = true;
};

std::vector<uint8_t> serializeScene(const SceneWriterData& data);
bool saveSceneToFile(const std::string& path, const SceneWriterData& data, std::string* errOut = nullptr);

// Human-readable introspection of any .b4 file (including embedded .bfbs DNA inspection) with ZERO physics engine!
void inspectScene(const SceneBuffer& buf, std::ostream& out, bool dumpDna = false, int bodyIndex = -1,
				  int frameIndex = -1);

}  // namespace io
}  // namespace b4
