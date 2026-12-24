// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "b4_scene_io.h"
#include "b4_scene_bfbs_generated.h"

#include "flatbuffers/reflection_generated.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>

#if defined(_MSC_VER)
#include <malloc.h>
#endif

#if defined(__linux__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#define B4_IO_HAS_MMAP 1
#else
#define B4_IO_HAS_MMAP 0
#endif

namespace b4
{
namespace io
{
namespace
{
uint8_t* allocAligned64(size_t size)
{
	const size_t padded = (size + 63u) & ~size_t(63u);
#if defined(_MSC_VER)
	return static_cast<uint8_t*>(_aligned_malloc(std::max<size_t>(64u, padded), 64u));
#else
	void* ptr = nullptr;
	if (posix_memalign(&ptr, 64u, std::max<size_t>(64u, padded)) != 0) return nullptr;
	return static_cast<uint8_t*>(ptr);
#endif
}

void freeAligned64(uint8_t* ptr)
{
	if (!ptr) return;
#if defined(_MSC_VER)
	_aligned_free(ptr);
#else
	std::free(ptr);
#endif
}

const char* baseTypeName(reflection::BaseType bt)
{
	switch (bt)
	{
		case reflection::None: return "none";
		case reflection::UType: return "utype";
		case reflection::Bool: return "bool";
		case reflection::Byte: return "int8";
		case reflection::UByte: return "uint8";
		case reflection::Short: return "int16";
		case reflection::UShort: return "uint16";
		case reflection::Int: return "int32";
		case reflection::UInt: return "uint32";
		case reflection::Long: return "int64";
		case reflection::ULong: return "uint64";
		case reflection::Float: return "float32";
		case reflection::Double: return "float64";
		case reflection::String: return "string";
		case reflection::Vector: return "vector";
		case reflection::Obj: return "object";
		case reflection::Union: return "union";
		case reflection::Array: return "array";
		case reflection::Vector64: return "vector64";
		default: return "unknown";
	}
}
}  // namespace

SceneBuffer::~SceneBuffer() { reset(); }

SceneBuffer::SceneBuffer(SceneBuffer&& other) noexcept
	: m_data(other.m_data), m_size(other.m_size), m_mapped(other.m_mapped), m_alignedAlloc(other.m_alignedAlloc)
{
	other.m_data = nullptr;
	other.m_size = 0;
	other.m_mapped = false;
	other.m_alignedAlloc = false;
}

SceneBuffer& SceneBuffer::operator=(SceneBuffer&& other) noexcept
{
	if (this != &other)
	{
		reset();
		m_data = other.m_data;
		m_size = other.m_size;
		m_mapped = other.m_mapped;
		m_alignedAlloc = other.m_alignedAlloc;
		other.m_data = nullptr;
		other.m_size = 0;
		other.m_mapped = false;
		other.m_alignedAlloc = false;
	}
	return *this;
}

void SceneBuffer::reset()
{
	if (m_data)
	{
#if B4_IO_HAS_MMAP
		if (m_mapped) munmap(m_data, m_size);
#endif
		if (m_alignedAlloc) freeAligned64(m_data);
	}
	m_data = nullptr;
	m_size = 0;
	m_mapped = false;
	m_alignedAlloc = false;
}

bool SceneBuffer::loadFromMemory(const uint8_t* data, size_t size, std::string* errOut)
{
	reset();
	if (!data || size < 8)
	{
		if (errOut) *errOut = "Buffer too small to be a valid .b4 FlatBuffer";
		return false;
	}
	uint8_t* copy = allocAligned64(size);
	if (!copy)
	{
		if (errOut) *errOut = "Failed to allocate 64B-aligned scene buffer";
		return false;
	}
	std::memcpy(copy, data, size);
	flatbuffers::Verifier verifier(copy, size);
	if (!SceneFileBufferHasIdentifier(copy) || !VerifySceneFileBuffer(verifier))
	{
		freeAligned64(copy);
		if (errOut) *errOut = "Invalid .b4 file identifier or FlatBuffers verification failed";
		return false;
	}
	m_data = copy;
	m_size = size;
	m_alignedAlloc = true;
	return true;
}

bool SceneBuffer::loadFromFile(const std::string& path, std::string* errOut)
{
	reset();
#if B4_IO_HAS_MMAP
	const int fd = ::open(path.c_str(), O_RDONLY);
	if (fd < 0)
	{
		if (errOut) *errOut = "Cannot open file: " + path;
		return false;
	}
	struct stat st{};
	if (::fstat(fd, &st) != 0 || st.st_size < 8)
	{
		::close(fd);
		if (errOut) *errOut = "File is empty or unreadable: " + path;
		return false;
	}
	const size_t sz = static_cast<size_t>(st.st_size);
	void* ptr = ::mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0);
	::close(fd);
	if (ptr == MAP_FAILED)
	{
		if (errOut) *errOut = "mmap failed for: " + path;
		return false;
	}
	auto* bytes = static_cast<uint8_t*>(ptr);
	flatbuffers::Verifier verifier(bytes, sz);
	if (!SceneFileBufferHasIdentifier(bytes) || !VerifySceneFileBuffer(verifier))
	{
		::munmap(ptr, sz);
		if (errOut) *errOut = "Invalid .b4 identifier or FlatBuffers verification failed: " + path;
		return false;
	}
	m_data = bytes;
	m_size = sz;
	m_mapped = true;
	return true;
#else
	std::FILE* fp = std::fopen(path.c_str(), "rb");
	if (!fp)
	{
		if (errOut) *errOut = "Cannot open file: " + path;
		return false;
	}
	std::fseek(fp, 0, SEEK_END);
	const long sz = std::ftell(fp);
	std::fseek(fp, 0, SEEK_SET);
	if (sz < 8)
	{
		std::fclose(fp);
		if (errOut) *errOut = "File too small: " + path;
		return false;
	}
	std::vector<uint8_t> tmp(static_cast<size_t>(sz));
	const size_t rd = std::fread(tmp.data(), 1, tmp.size(), fp);
	std::fclose(fp);
	if (rd != tmp.size())
	{
		if (errOut) *errOut = "Short read on: " + path;
		return false;
	}
	return loadFromMemory(tmp.data(), tmp.size(), errOut);
#endif
}

template <typename T>
flatbuffers::Offset<flatbuffers::Vector<const T*>> createAlignedStructVec(flatbuffers::FlatBufferBuilder& fbb,
																		  const std::vector<T>& v)
{
	if (v.empty()) return 0;
	fbb.ForceVectorAlignment(v.size(), sizeof(T), 64);
	return fbb.CreateVectorOfStructs(v.data(), v.size());
}

template <typename T>
flatbuffers::Offset<flatbuffers::Vector<T>> createAlignedScalarVec(flatbuffers::FlatBufferBuilder& fbb,
																   const std::vector<T>& v)
{
	if (v.empty()) return 0;
	fbb.ForceVectorAlignment(v.size(), sizeof(T), 64);
	return fbb.CreateVector(v.data(), v.size());
}

std::vector<uint8_t> serializeScene(const SceneWriterData& d)
{
	flatbuffers::FlatBufferBuilder fbb(64 * 1024);
	fbb.ForceDefaults(false);

	// Textures
	std::vector<flatbuffers::Offset<Texture>> texOffsets;
	texOffsets.reserve(d.textures.size());
	for (const auto& t : d.textures)
	{
		auto nameOff = t.name.empty() ? 0 : fbb.CreateString(t.name);
		auto pixOff = createAlignedScalarVec(fbb, t.pixels);
		TextureBuilder tb(fbb);
		if (!nameOff.IsNull()) tb.add_name(nameOff);
		tb.add_width(t.width);
		tb.add_height(t.height);
		tb.add_channels(t.channels);
		tb.add_codec(t.codec);
		if (!pixOff.IsNull()) tb.add_pixels(pixOff);
		tb.add_flip_y(t.flipY);
		texOffsets.push_back(tb.Finish());
	}
	auto texturesVec = texOffsets.empty() ? 0 : fbb.CreateVector(texOffsets);

	// Materials
	std::vector<flatbuffers::Offset<Material>> matOffsets;
	matOffsets.reserve(d.materials.size());
	for (const auto& m : d.materials)
	{
		auto nameOff = m.name.empty() ? 0 : fbb.CreateString(m.name);
		MaterialBuilder mb(fbb);
		if (!nameOff.IsNull()) mb.add_name(nameOff);
		mb.add_kind(m.kind);
		mb.add_albedo(&m.albedo);
		mb.add_roughness(m.roughness);
		mb.add_metallic(m.metallic);
		mb.add_texture_index(m.textureIndex);
		mb.add_texture_scale(m.textureScale);
		mb.add_clearcoat(m.clearcoat);
		mb.add_clearcoat_roughness(m.clearcoatRoughness);
		mb.add_opacity(m.opacity);
		matOffsets.push_back(mb.Finish());
	}
	auto materialsVec = matOffsets.empty() ? 0 : fbb.CreateVector(matOffsets);

	// Lights & Sky
	std::vector<flatbuffers::Offset<Light>> lightOffsets;
	lightOffsets.reserve(d.lights.size());
	for (const auto& l : d.lights)
	{
		auto nameOff = l.name.empty() ? 0 : fbb.CreateString(l.name);
		LightBuilder lb(fbb);
		if (!nameOff.IsNull()) lb.add_name(nameOff);
		lb.add_kind(l.kind);
		lb.add_position(&l.position);
		lb.add_direction(&l.direction);
		lb.add_color(&l.color);
		lb.add_intensity(l.intensity);
		lb.add_cast_shadows(l.castShadows);
		lightOffsets.push_back(lb.Finish());
	}
	auto lightsVec = lightOffsets.empty() ? 0 : fbb.CreateVector(lightOffsets);

	flatbuffers::Offset<SkyConfig> skyOff = 0;
	if (d.hasSky)
	{
		SkyConfigBuilder skb(fbb);
		skb.add_zenith(&d.sky.zenith);
		skb.add_horizon(&d.sky.horizon);
		skb.add_ground(&d.sky.ground);
		skb.add_background(&d.sky.background);
		skb.add_exposure(d.sky.exposure);
		skyOff = skb.Finish();
	}

	// GeoShapes
	std::vector<flatbuffers::Offset<GeoShape>> shapeOffsets;
	shapeOffsets.reserve(d.shapes.size());
	for (const auto& s : d.shapes)
	{
		auto labelOff = s.label.empty() ? 0 : fbb.CreateString(s.label);
		auto vertsOff = createAlignedStructVec(fbb, s.vertices);
		auto normsOff = createAlignedStructVec(fbb, s.normals);
		auto uvsOff = createAlignedScalarVec(fbb, s.uvs);
		auto idxOff = createAlignedScalarVec(fbb, s.indices);
		GeoShapeBuilder sb(fbb);
		if (!labelOff.IsNull()) sb.add_label(labelOff);
		sb.add_geo_type(s.geoType);
		sb.add_half_extents(&s.halfExtents);
		sb.add_radius(s.radius);
		sb.add_half_height(s.halfHeight);
		sb.add_up_axis(s.upAxis);
		sb.add_material_index(s.materialIndex);
		sb.add_double_sided(s.doubleSided);
		if (!vertsOff.IsNull()) sb.add_vertices(vertsOff);
		if (!normsOff.IsNull()) sb.add_normals(normsOff);
		if (!uvsOff.IsNull()) sb.add_uvs(uvsOff);
		if (!idxOff.IsNull()) sb.add_indices(idxOff);
		shapeOffsets.push_back(sb.Finish());
	}
	auto shapesVec = shapeOffsets.empty() ? 0 : fbb.CreateVector(shapeOffsets);

	// Batched SoA ModelData (Newton naming)
	flatbuffers::Offset<ModelData> modelOff = 0;
	if (!d.bodyQ.empty())
	{
		auto bqOff = createAlignedStructVec(fbb, d.bodyQ);
		auto bqdOff = createAlignedStructVec(fbb, d.bodyQd);
		auto massOff = createAlignedScalarVec(fbb, d.bodyMass);
		auto comOff = createAlignedStructVec(fbb, d.bodyCom);
		auto bwOff = createAlignedScalarVec(fbb, d.bodyWorld);
		auto sidOff = createAlignedScalarVec(fbb, d.shapeIndex);
		auto muOff = createAlignedScalarVec(fbb, d.shapeMaterialMu);
		auto restOff = createAlignedScalarVec(fbb, d.shapeMaterialRestitution);
		auto colOff = createAlignedStructVec(fbb, d.shapeColor);
		auto sclOff = createAlignedStructVec(fbb, d.shapeScale);
		auto gpuOff = createAlignedStructVec(fbb, d.gpuBodies);

		ModelDataBuilder mb(fbb);
		mb.add_body_count(static_cast<uint32_t>(d.bodyQ.size()));
		if (!bqOff.IsNull()) mb.add_body_q(bqOff);
		if (!bqdOff.IsNull()) mb.add_body_qd(bqdOff);
		if (!massOff.IsNull()) mb.add_body_mass(massOff);
		if (!comOff.IsNull()) mb.add_body_com(comOff);
		if (!bwOff.IsNull()) mb.add_body_world(bwOff);
		if (!sidOff.IsNull()) mb.add_shape_index(sidOff);
		if (!muOff.IsNull()) mb.add_shape_material_mu(muOff);
		if (!restOff.IsNull()) mb.add_shape_material_restitution(restOff);
		if (!colOff.IsNull()) mb.add_shape_color(colOff);
		if (!sclOff.IsNull()) mb.add_shape_scale(sclOff);
		if (d.gpuLayoutHash != 0) mb.add_gpu_layout_hash(d.gpuLayoutHash);
		if (!gpuOff.IsNull()) mb.add_gpu_bodies(gpuOff);
		modelOff = mb.Finish();
	}

	// Optional StateFrames
	std::vector<flatbuffers::Offset<StateFrame>> stateOffsets;
	stateOffsets.reserve(d.states.size());
	for (const auto& f : d.states)
	{
		auto bqOff = createAlignedStructVec(fbb, f.bodyQ);
		auto bqdOff = createAlignedStructVec(fbb, f.bodyQd);
		auto jqOff = createAlignedScalarVec(fbb, f.jointQ);
		auto jqdOff = createAlignedScalarVec(fbb, f.jointQd);
		auto cpOff = createAlignedStructVec(fbb, f.rigidContactPoint0);
		auto cnOff = createAlignedStructVec(fbb, f.rigidContactNormal);
		auto cdOff = createAlignedScalarVec(fbb, f.rigidContactDepth);
		auto cs0Off = createAlignedScalarVec(fbb, f.rigidContactShape0);
		auto cs1Off = createAlignedScalarVec(fbb, f.rigidContactShape1);
		auto obsOff = createAlignedScalarVec(fbb, f.obsState);
		auto actOff = createAlignedScalarVec(fbb, f.action);

		StateFrameBuilder fb(fbb);
		fb.add_sim_time(f.simTime);
		fb.add_step_index(f.stepIndex);
		if (!bqOff.IsNull()) fb.add_body_q(bqOff);
		if (!bqdOff.IsNull()) fb.add_body_qd(bqdOff);
		if (!jqOff.IsNull()) fb.add_joint_q(jqOff);
		if (!jqdOff.IsNull()) fb.add_joint_qd(jqdOff);
		if (!cpOff.IsNull()) fb.add_rigid_contact_point0(cpOff);
		if (!cnOff.IsNull()) fb.add_rigid_contact_normal(cnOff);
		if (!cdOff.IsNull()) fb.add_rigid_contact_depth(cdOff);
		if (!cs0Off.IsNull()) fb.add_rigid_contact_shape0(cs0Off);
		if (!cs1Off.IsNull()) fb.add_rigid_contact_shape1(cs1Off);
		if (!obsOff.IsNull()) fb.add_obs_state(obsOff);
		if (!actOff.IsNull()) fb.add_action(actOff);
		fb.add_reward(f.reward);
		stateOffsets.push_back(fb.Finish());
	}
	auto statesVec = stateOffsets.empty() ? 0 : fbb.CreateVector(stateOffsets);

	// Camera & Solver metadata
	CameraPresetBuilder cb(fbb);
	cb.add_target(&d.camTarget);
	cb.add_distance(d.camDistance);
	cb.add_yaw_deg(d.camYaw);
	cb.add_pitch_deg(d.camPitch);
	cb.add_up_axis(d.upAxis);
	auto camOff = cb.Finish();

	auto solNameOff = fbb.CreateString(d.solverName);
	auto bpOff = fbb.CreateString(d.broadphase);
	SolverConfigBuilder solb(fbb);
	solb.add_solver_name(solNameOff);
	solb.add_broadphase(bpOff);
	solb.add_substeps(d.substeps);
	solb.add_dt(d.dt);
	solb.add_gravity(&d.gravity);
	solb.add_up_axis(d.upAxis);
	auto solverOff = solb.Finish();

	auto nameOff = fbb.CreateString(d.name);
	auto descOff = d.description.empty() ? 0 : fbb.CreateString(d.description);
	auto srcOff = fbb.CreateString(d.sourceEngine);
	auto taskOff = d.taskDescription.empty() ? 0 : fbb.CreateString(d.taskDescription);
	auto robotOff = d.robotType.empty() ? 0 : fbb.CreateString(d.robotType);

	flatbuffers::Offset<flatbuffers::Vector<uint8_t>> dnaOff = 0;
	if (d.embedSchemaDna) dnaOff = fbb.CreateVector(SceneFileBinarySchema::data(), SceneFileBinarySchema::size());

	SceneFileBuilder sfb(fbb);
	sfb.add_format_major(1);
	sfb.add_format_minor(0);
	sfb.add_name(nameOff);
	if (!descOff.IsNull()) sfb.add_description(descOff);
	sfb.add_source_engine(srcOff);
	sfb.add_world_count(d.worldCount);
	sfb.add_up_axis(d.upAxis);
	sfb.add_gravity(&d.gravity);
	sfb.add_marble_floor(d.marbleFloor);
	sfb.add_floor_half_extent(d.floorHalfExtent);
	sfb.add_floor_tile_period(d.floorTilePeriod);
	sfb.add_background_color(&d.backgroundColor);
	sfb.add_light_position(&d.lightPosition);
	sfb.add_shadow_map_world_size(d.shadowMapWorldSize);
	sfb.add_camera(camOff);
	sfb.add_solver(solverOff);
	if (!texturesVec.IsNull()) sfb.add_textures(texturesVec);
	if (!materialsVec.IsNull()) sfb.add_materials(materialsVec);
	if (!shapesVec.IsNull()) sfb.add_shapes(shapesVec);
	if (!modelOff.IsNull()) sfb.add_model(modelOff);
	if (!statesVec.IsNull()) sfb.add_states(statesVec);
	sfb.add_fps(d.fps);
	if (!taskOff.IsNull()) sfb.add_task_description(taskOff);
	if (!robotOff.IsNull()) sfb.add_robot_type(robotOff);
	if (!dnaOff.IsNull()) sfb.add_schema_bfbs(dnaOff);
	if (!lightsVec.IsNull()) sfb.add_lights(lightsVec);
	if (!skyOff.IsNull()) sfb.add_sky(skyOff);

	auto root = sfb.Finish();
	fbb.Finish(root, SceneFileIdentifier());

	const uint8_t* ptr = fbb.GetBufferPointer();
	const size_t sz = fbb.GetSize();
	return std::vector<uint8_t>(ptr, ptr + sz);
}

bool saveSceneToFile(const std::string& path, const SceneWriterData& data, std::string* errOut)
{
	const auto bytes = serializeScene(data);
	std::FILE* fp = std::fopen(path.c_str(), "wb");
	if (!fp)
	{
		if (errOut) *errOut = "Cannot open file for writing: " + path;
		return false;
	}
	const size_t wr = std::fwrite(bytes.data(), 1, bytes.size(), fp);
	std::fclose(fp);
	if (wr != bytes.size())
	{
		if (errOut) *errOut = "Short write to: " + path;
		return false;
	}
	return true;
}

void inspectScene(const SceneBuffer& buf, std::ostream& out, bool dumpDna, int bodyIndex, int frameIndex)
{
	const SceneFile* s = buf.root();
	if (!s)
	{
		out << "Invalid or empty .b4 buffer\n";
		return;
	}
	const uintptr_t baseAddr = reinterpret_cast<uintptr_t>(buf.data());
	auto checkAlign = [&](const void* p) -> std::string {
		if (!p) return "null";
		const size_t off = static_cast<size_t>(reinterpret_cast<uintptr_t>(p) - baseAddr);
		const bool a64 = (reinterpret_cast<uintptr_t>(p) % 64u) == 0u;
		char tmp[64];
		std::snprintf(tmp, sizeof(tmp), "off=%zu (%s)", off, a64 ? "64B-aligned" : "unaligned");
		return tmp;
	};

	out << "=== Bullet 4 Scene File (.b4 / FlatBuffers B4F0, Newton-Aligned) ===\n";
	out << "  File size    : " << buf.size() << " bytes (" << (buf.isMapped() ? "mmap zero-copy" : "heap 64B-aligned")
		<< ")\n";
	out << "  Format ver   : " << s->format_major() << "." << s->format_minor() << "\n";
	out << "  Name         : " << (s->name() ? s->name()->c_str() : "(unnamed)") << "\n";
	if (s->description()) out << "  Description  : " << s->description()->c_str() << "\n";
	out << "  Source engine: " << (s->source_engine() ? s->source_engine()->c_str() : "unknown") << "\n";
	out << "  Worlds       : " << s->world_count() << " | Up axis: " << (s->up_axis() == 2 ? "Z-up" : "Y-up") << "\n";
	if (s->gravity())
		out << "  Gravity      : (" << s->gravity()->x() << ", " << s->gravity()->y() << ", " << s->gravity()->z()
			<< ")\n";
	out << "  Marble floor : " << (s->marble_floor() ? "yes" : "no") << " (half=" << s->floor_half_extent()
		<< ", period=" << s->floor_tile_period() << ")\n";
	if (s->task_description()) out << "  Task         : " << s->task_description()->c_str() << "\n";
	if (s->robot_type()) out << "  Robot type   : " << s->robot_type()->c_str() << "\n";

	// Textures, Materials, Lights
	const size_t nTex = s->textures() ? s->textures()->size() : 0;
	if (nTex > 0)
	{
		out << "\nTextures (" << nTex << "):\n";
		for (size_t i = 0; i < nTex; ++i)
		{
			const Texture* t = s->textures()->Get(static_cast<flatbuffers::uoffset_t>(i));
			out << "  [" << i << "] " << EnumNameTextureCodec(t->codec());
			if (t->name()) out << " \"" << t->name()->c_str() << "\"";
			out << " " << t->width() << "x" << t->height() << "x" << t->channels();
			if (t->pixels())
				out << " bytes=" << t->pixels()->size() << " [" << checkAlign(t->pixels()->data()) << "]";
			out << "\n";
		}
	}
	const size_t nMat = s->materials() ? s->materials()->size() : 0;
	if (nMat > 0)
	{
		out << "\nMaterials (" << nMat << "):\n";
		for (size_t i = 0; i < nMat; ++i)
		{
			const Material* m = s->materials()->Get(static_cast<flatbuffers::uoffset_t>(i));
			out << "  [" << i << "] " << EnumNameMaterialKind(m->kind());
			if (m->name()) out << " \"" << m->name()->c_str() << "\"";
			out << " rough=" << m->roughness() << " metal=" << m->metallic() << " coat=" << m->clearcoat()
				<< " tex=" << m->texture_index() << " scale=" << m->texture_scale() << "\n";
		}
	}
	const size_t nLights = s->lights() ? s->lights()->size() : 0;
	if (nLights > 0)
	{
		out << "\nLights (" << nLights << "):\n";
		for (size_t i = 0; i < nLights; ++i)
		{
			const Light* l = s->lights()->Get(static_cast<flatbuffers::uoffset_t>(i));
			out << "  [" << i << "] " << EnumNameLightKind(l->kind()) << " intensity=" << l->intensity();
			if (l->position())
				out << " pos=(" << l->position()->x() << ", " << l->position()->y() << ", " << l->position()->z()
					<< ")";
			out << "\n";
		}
	}

	// GeoShapes
	const size_t nShapes = s->shapes() ? s->shapes()->size() : 0;
	out << "\nGeoShapes (" << nShapes << "):\n";
	for (size_t i = 0; i < nShapes; ++i)
	{
		const GeoShape* sh = s->shapes()->Get(static_cast<flatbuffers::uoffset_t>(i));
		out << "  [" << i << "] GeoType::" << EnumNameGeoType(sh->geo_type());
		if (sh->label()) out << " \"" << sh->label()->c_str() << "\"";
		if (sh->geo_type() == GeoType::Box && sh->half_extents())
			out << " half=(" << sh->half_extents()->x() << ", " << sh->half_extents()->y() << ", "
				<< sh->half_extents()->z() << ")";
		else if (sh->geo_type() == GeoType::Sphere)
			out << " r=" << sh->radius();
		else if (sh->geo_type() == GeoType::Capsule || sh->geo_type() == GeoType::Cylinder)
			out << " r=" << sh->radius() << " hh=" << sh->half_height() << " axis=" << sh->up_axis();
		if (sh->vertices())
			out << " verts=" << sh->vertices()->size() << " [" << checkAlign(sh->vertices()->data()) << "]";
		if (sh->indices()) out << " tris=" << (sh->indices()->size() / 3);
		out << "\n";
	}

	// Batched SoA ModelData
	if (const ModelData* m = s->model())
	{
		out << "\nModelData (Newton-aligned SoA, body_count=" << m->body_count() << "):\n";
		if (m->body_q())
			out << "  body_q            : Transform[" << m->body_q()->size() << "]  " << checkAlign(m->body_q()->data())
				<< "\n";
		if (m->body_qd())
			out << "  body_qd           : SpatialVector[" << m->body_qd()->size() << "]  "
				<< checkAlign(m->body_qd()->data()) << "\n";
		if (m->body_mass())
			out << "  body_mass         : f32[" << m->body_mass()->size() << "]  " << checkAlign(m->body_mass()->data())
				<< "\n";
		if (m->shape_index())
			out << "  shape_index       : i32[" << m->shape_index()->size() << "]  "
				<< checkAlign(m->shape_index()->data()) << "\n";
		if (m->shape_material_mu())
			out << "  shape_material_mu : f32[" << m->shape_material_mu()->size() << "]  "
				<< checkAlign(m->shape_material_mu()->data()) << "\n";
		if (m->shape_color())
			out << "  shape_color       : Vec3[" << m->shape_color()->size() << "]  "
				<< checkAlign(m->shape_color()->data()) << "\n";
		if (m->gpu_bodies())
			out << "  gpu_bodies        : GpuRigidBodyData[" << m->gpu_bodies()->size() << "] hash=0x" << std::hex
				<< m->gpu_layout_hash() << std::dec << "  " << checkAlign(m->gpu_bodies()->data()) << "\n";

		if (bodyIndex >= 0 && m->body_q() && static_cast<size_t>(bodyIndex) < m->body_q()->size())
		{
			const auto idx = static_cast<flatbuffers::uoffset_t>(bodyIndex);
			const Transform* tf = m->body_q()->Get(idx);
			out << "\n  -- Body[" << bodyIndex << "] --\n";
			out << "    body_q.p   = (" << tf->p().x() << ", " << tf->p().y() << ", " << tf->p().z() << ")\n";
			out << "    body_q.q   = (" << tf->q().x() << ", " << tf->q().y() << ", " << tf->q().z() << ", "
				<< tf->q().w() << ")\n";
			if (m->body_mass() && idx < m->body_mass()->size())
				out << "    body_mass  = " << m->body_mass()->Get(idx) << "\n";
			if (m->shape_index() && idx < m->shape_index()->size())
				out << "    shape_idx  = " << m->shape_index()->Get(idx) << "\n";
		}
	}

	// StateFrames
	const size_t nStates = s->states() ? s->states()->size() : 0;
	out << "\nStateFrames: " << nStates << " (fps=" << s->fps() << ")\n";
	if (nStates > 0)
	{
		const StateFrame* f0 = s->states()->Get(0);
		const StateFrame* fLast = s->states()->Get(static_cast<flatbuffers::uoffset_t>(nStates - 1));
		out << "  Time span    : " << f0->sim_time() << "s .. " << fLast->sim_time() << "s\n";
		if (f0->body_q()) out << "  body_q/frame : " << f0->body_q()->size() << " (7x f32 Transform)\n";
		if (f0->obs_state()) out << "  obs_state dim: " << f0->obs_state()->size() << "\n";
		if (f0->action()) out << "  action dim   : " << f0->action()->size() << "\n";
		if (frameIndex >= 0 && static_cast<size_t>(frameIndex) < nStates)
		{
			const StateFrame* f = s->states()->Get(static_cast<flatbuffers::uoffset_t>(frameIndex));
			out << "  -- StateFrame[" << frameIndex << "] t=" << f->sim_time() << "s step=" << f->step_index()
				<< " rigid_contacts=" << (f->rigid_contact_point0() ? f->rigid_contact_point0()->size() : 0)
				<< " reward=" << f->reward() << " --\n";
		}
	}

	// Embedded .bfbs DNA inspection
	if (s->schema_bfbs() && s->schema_bfbs()->size() > 0)
	{
		const auto* dnaBytes = s->schema_bfbs()->data();
		const size_t dnaSize = s->schema_bfbs()->size();
		out << "\nEmbedded DNA (.bfbs): " << dnaSize << " bytes";
		flatbuffers::Verifier dnaVer(dnaBytes, dnaSize);
		if (reflection::VerifySchemaBuffer(dnaVer))
		{
			const reflection::Schema* schema = reflection::GetSchema(dnaBytes);
			out << " (VERIFIED, root=" << schema->root_table()->name()->c_str()
				<< ", objects=" << schema->objects()->size() << ", enums=" << schema->enums()->size() << ")\n";
			if (dumpDna)
			{
				for (const reflection::Object* obj : *schema->objects())
				{
					out << "  " << (obj->is_struct() ? "struct " : "table  ") << obj->name()->c_str();
					if (obj->is_struct()) out << " (size=" << obj->bytesize() << ", align=" << obj->minalign() << ")";
					out << " {\n";
					for (const reflection::Field* fld : *obj->fields())
					{
						out << "    " << std::left << std::setw(26) << fld->name()->c_str() << " : "
							<< baseTypeName(fld->type()->base_type());
						if (fld->type()->base_type() == reflection::Vector)
							out << "<" << baseTypeName(fld->type()->element()) << ">";
						out << "  (id=" << fld->id() << ", off=" << fld->offset() << ")\n";
					}
					out << "  }\n";
				}
			}
		}
		else
		{
			out << " (verification failed)\n";
		}
	}
	else
	{
		out << "\nEmbedded DNA (.bfbs): none\n";
	}
}

}  // namespace io
}  // namespace b4
