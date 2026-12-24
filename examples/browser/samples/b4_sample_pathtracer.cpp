// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// b4_sample_pathtracer.cpp: Native C++/CUDA Path Tracer showcase in Bullet 4's Example Browser.
//
// Faithful C++/CUDA port of all 11 scenes from pathtracer_demo.py (TinyPathTracer / TDS):
//   - Built-in procedural (instant, zero download): Marble Atrium, Hotel Lobby, Chess Set (Wood / Glass & Gold)
//   - Cached or background-downloaded with live ImGui progress bar (sharing ~/.cache/tinyopengl3/casual-effects):
//     Cornell Box 2026 (glTF + 4K EXR), Holiday Still Life (glTF from local repo or GitHub),
//     Cornell Box (6 variants), Crytek Sponza, Mori Knob, Fireplace Room, Living Room, Amazon Bistro (1.4 GB).
#include "b4_example.h"

#include "imgui.h"

#ifndef __EMSCRIPTEN__
#include "b4_pt_loaders.h"
#include "b4_pt_procedural.h"
#include "visualizer/tiny_obj_shapes.h"
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace b4
{
namespace
{
#ifndef __EMSCRIPTEN__

constexpr const char* kArchiveBase = "https://casual-effects.com/g3d/data10";
constexpr const char* kCornell2026Base = "https://boksajak.github.io/files/cornell_box_2026";
constexpr const char* kHolidayGithubUrl =
	"https://raw.githubusercontent.com/bulletphysics/tiny-differentiable-simulator/tiled/src/visualizer/webgpu/assets/"
	"holiday/holiday.gltf";

static const std::vector<std::string> kCornellVariants = {
	"CornellBox-Sphere", "CornellBox-Original", "CornellBox-Empty",
	"CornellBox-Glossy", "CornellBox-Mirror",   "CornellBox-Water",
};
static const std::vector<std::string> kCornell2026Views = {"front", "wide", "detail", "caustics"};

enum class PtSceneKind
{
	Cornell2026,
	Atrium,
	Hotel,
	Chess,
	Holiday,
	ObjArchive
};

struct PtSceneSpec
{
	std::string id;
	std::string displayName;
	std::string shortDesc;
	std::string credit;
	PtSceneKind kind = PtSceneKind::Atrium;
	std::string archivePath;
	std::vector<std::string> zips;
	std::string objFile;
	bool requireConfirmDownload = false;
	std::string downloadSizeHint;

	pt::PtCameraDesc camera;
	int tonemap = TINY_TONEMAP_ACES;
	float exposure = 1.0f;
	float contrast = 1.0f;
	float saturation = 1.0f;
	bool hasSky = false;
	float skyZenith[3] = {0, 0, 0};
	float skyHorizon[3] = {0, 0, 0};
	float skyGround[3] = {0, 0, 0};
	bool hasSun = false;
	float sunDir[3] = {0, 1, 0};
	float sunRad[3] = {1, 1, 1};
	float sunAngle = 1.5f;
	float sunDiskScale = 8.f;
	bool hasLampSphere = false;
	float lampSpherePos[3] = {0, 0, 0};
	float lampSphereRad = 1.f;
	float lampSphereEmit[3] = {1, 1, 1};
	bool lampSeen = false;
	std::string lampFrom;
	float lampScale = 1.f;
	std::string overrideMatName;
	int overrideMatKind = TINY_MATERIAL_METAL;
	float overrideMatAlbedo[3] = {0.8f, 0.36f, 0.12f};
	float overrideMatParam = 0.15f;

	// Optional TinyPathTracer overrides (-1 = keep default)
	int specularBounces = -1;
	int denoisePasses = -1;
	float fireflyClamp = -1.f;
	float taaBlend = -1.f;
};

PtSceneSpec makeSphereSunChessSpec()
{
	PtSceneSpec s;
	s.id = "chess";
	s.displayName = "Chess Set";
	s.shortDesc = "Procedural wood/glass/gold chess set from NVIDIA Warp-OptiX (Apache-2.0, built-in)";
	s.credit = "Procedural chess set, (c) 2026 NVIDIA, Apache-2.0 (warp-optix)";
	s.kind = PtSceneKind::Chess;
	s.camera = {{-0.5346f, -2.4204f, -1.7962f}, 17.113f, -138.84f, -36.45f, 40.0f};
	s.tonemap = TINY_TONEMAP_REINHARD;
	s.exposure = 0.68f;
	s.contrast = 1.08f;
	s.saturation = 1.1f;
	s.hasSky = true;
	s.skyZenith[0] = 0.288f; s.skyZenith[1] = 0.407f; s.skyZenith[2] = 0.688f;
	s.skyHorizon[0] = 0.897f; s.skyHorizon[1] = 0.996f; s.skyHorizon[2] = 1.035f;
	s.skyGround[0] = 0.776f; s.skyGround[1] = 0.796f; s.skyGround[2] = 0.825f;
	s.hasLampSphere = true;
	s.lampSpherePos[0] = -3.0f; s.lampSpherePos[1] = 7.0f; s.lampSpherePos[2] = 2.0f;
	s.lampSphereRad = 1.8f;
	s.lampSphereEmit[0] = 35.0f; s.lampSphereEmit[1] = 30.45f; s.lampSphereEmit[2] = 24.5f;
	s.lampSeen = true;
	// sphere_as_sun((4, 5, -3), 1.2, (10.5, 12.75, 15.0), (0, 0.2, 0))
	const float dx = 4.0f, dy = 4.8f, dz = -3.0f;
	const float dist = std::sqrt(dx * dx + dy * dy + dz * dz);
	const float ratio = 1.2f / dist;
	s.hasSun = true;
	s.sunDir[0] = dx; s.sunDir[1] = dy; s.sunDir[2] = dz;
	s.sunRad[0] = 10.5f * ratio * ratio;
	s.sunRad[1] = 12.75f * ratio * ratio;
	s.sunRad[2] = 15.0f * ratio * ratio;
	s.sunAngle = std::asin(ratio) * 180.f / pt::kPi;
	s.sunDiskScale = 1.f / (ratio * ratio);
	return s;
}

const std::vector<PtSceneSpec>& allPathTracerSpecs()
{
	static std::vector<PtSceneSpec> specs;
	if (!specs.empty()) return specs;

	{
		PtSceneSpec s;
		s.id = "cornell2026";
		s.displayName = "Cornell Box 2026";
		s.shortDesc = "Jakub Boksansky's slatted pendant + 4K EXR studio lighting (CC0, 93 MB download)";
		s.credit = "Cornell Box 2026, Jakub Boksansky (Cornell University original), CC0";
		s.kind = PtSceneKind::Cornell2026;
		s.downloadSizeHint = "~93 MB";
		s.tonemap = TINY_TONEMAP_CLAMP;
		s.exposure = 0.48f;
		s.contrast = 1.18f;
		s.saturation = 0.85f;
		s.specularBounces = 14;
		s.denoisePasses = 2;
		s.fireflyClamp = 20.f;
		s.taaBlend = 0.14f;
		specs.push_back(std::move(s));
	}
	{
		PtSceneSpec s;
		s.id = "atrium";
		s.displayName = "Marble Atrium";
		s.shortDesc = "Procedural marble atrium with skylight coffers & faceted calcite sculpture (built-in)";
		s.credit = "Procedural marble atrium, reconstructed from the reference image";
		s.kind = PtSceneKind::Atrium;
		s.camera = {{6.89365f, 4.03107f, -11.94016f}, 14.f, 150.f, 10.f, 58.7155f};
		s.tonemap = TINY_TONEMAP_CLAMP;
		s.exposure = 1.0f;
		specs.push_back(std::move(s));
	}
	{
		PtSceneSpec s;
		s.id = "hotel";
		s.displayName = "Hotel Lobby";
		s.shortDesc = "Polished Calacatta marble lobby, brass chandelier & crystal glass sphere (built-in)";
		s.credit = "Hotel lobby variation of the procedural atrium";
		s.kind = PtSceneKind::Hotel;
		s.camera = {{6.983f, 3.077f, -12.095f}, 14.f, 150.f, 4.5f, 58.7155f};
		s.tonemap = TINY_TONEMAP_ACES;
		s.exposure = 0.93f;
		specs.push_back(std::move(s));
	}
	specs.push_back(makeSphereSunChessSpec());
	{
		PtSceneSpec s;
		s.id = "holiday";
		s.displayName = "Holiday Still Life";
		s.shortDesc = "Holiday glTF still life + Stanford bunny (local or 5.2 MB GitHub download)";
		s.credit = "Holiday still life; Stanford bunny from NVIDIA Warp (Apache-2.0)";
		s.kind = PtSceneKind::Holiday;
		s.downloadSizeHint = "~5.2 MB";
		s.camera = {{0.f, 1.98f, 0.f}, 9.1f, 180.f, -4.8f, 38.f};
		s.tonemap = TINY_TONEMAP_ACES;
		s.exposure = 1.0f;
		s.lampSeen = true;
		s.specularBounces = 14;
		s.denoisePasses = 3;
		s.fireflyClamp = 20.f;
		specs.push_back(std::move(s));
	}
	{
		PtSceneSpec s;
		s.id = "cornell";
		s.displayName = "Cornell Box";
		s.shortDesc = "Classic Cornell Box archive with 6 selectable variants (CC BY 3.0)";
		s.credit = "Cornell Box, (c) 2009 Morgan McGuire (Cornell University data), CC BY 3.0";
		s.kind = PtSceneKind::ObjArchive;
		s.archivePath = "common/model/CornellBox";
		s.zips = {"CornellBox.zip"};
		s.objFile = "CornellBox-Sphere.obj";
		s.downloadSizeHint = "~0.5 MB";
		s.camera = {{0.f, 0.8f, 0.f}, 3.0f, 180.f, 0.f, 39.f};
		s.lampFrom = "light";
		s.tonemap = TINY_TONEMAP_CLAMP;
		s.exposure = 2.5f;
		specs.push_back(std::move(s));
	}
	{
		PtSceneSpec s;
		s.id = "sponza";
		s.displayName = "Crytek Sponza";
		s.shortDesc = "Crytek Sponza courtyard atrium (~78 MB archive download, CC BY 3.0)";
		s.credit = "Crytek Sponza, (c) 2010 Frank Meinl, Crytek, CC BY 3.0";
		s.kind = PtSceneKind::ObjArchive;
		s.archivePath = "common/model/crytek_sponza";
		s.zips = {"sponza.zip"};
		s.objFile = "sponza.obj";
		s.downloadSizeHint = "~78 MB";
		s.camera = {{-1200.f, 330.f, 150.f}, 2050.f, -80.f, 7.f, 62.f};
		s.hasSun = true;
		s.sunDir[0] = 0.35f; s.sunDir[1] = 0.92f; s.sunDir[2] = 0.18f;
		s.sunRad[0] = 3.2f; s.sunRad[1] = 3.0f; s.sunRad[2] = 2.7f;
		s.sunAngle = 0.8f;
		s.hasSky = true;
		s.skyZenith[0] = 0.75f; s.skyZenith[1] = 1.0f; s.skyZenith[2] = 1.5f;
		s.skyHorizon[0] = 1.2f; s.skyHorizon[1] = 1.28f; s.skyHorizon[2] = 1.4f;
		s.skyGround[0] = 0.5f; s.skyGround[1] = 0.45f; s.skyGround[2] = 0.4f;
		s.tonemap = TINY_TONEMAP_ACES;
		s.exposure = 2.0f;
		specs.push_back(std::move(s));
	}
	{
		PtSceneSpec s;
		s.id = "mori_knob";
		s.displayName = "Mori Knob";
		s.shortDesc = "Yasutoshi Mori copper/material test knob (~2.5 MB download, CC BY 3.0)";
		s.credit = "Mori Knob, (c) Yasutoshi Mori, CC BY 3.0";
		s.kind = PtSceneKind::ObjArchive;
		s.archivePath = "common/model/mori_knob";
		s.zips = {"mori_knob.zip"};
		s.objFile = "testObj.obj";
		s.downloadSizeHint = "~2.5 MB";
		s.camera = {{0.f, 0.f, 0.f}, 1.75f, 15.f, -35.f, 38.f};
		s.lampFrom = "Material";
		s.lampScale = 12.f;
		s.hasSky = true;
		s.skyZenith[0] = s.skyZenith[1] = s.skyZenith[2] = 0.55f;
		s.skyHorizon[0] = s.skyHorizon[1] = s.skyHorizon[2] = 0.65f;
		s.skyGround[0] = s.skyGround[1] = s.skyGround[2] = 0.30f;
		s.overrideMatName = "OuterMat";
		s.overrideMatKind = TINY_MATERIAL_METAL;
		s.overrideMatAlbedo[0] = 0.80f; s.overrideMatAlbedo[1] = 0.36f; s.overrideMatAlbedo[2] = 0.12f;
		s.overrideMatParam = 0.15f;
		s.tonemap = TINY_TONEMAP_ACES;
		s.exposure = 1.2f;
		specs.push_back(std::move(s));
	}
	{
		PtSceneSpec s;
		s.id = "fireplace_room";
		s.displayName = "Fireplace Room";
		s.shortDesc = "Interior fireplace room lit through emissive window (~9 MB download, CC BY 3.0)";
		s.credit = "Fireplace Room, (c) Wig42 (blendswap.com), CC BY 3.0";
		s.kind = PtSceneKind::ObjArchive;
		s.archivePath = "research/model/fireplace_room";
		s.zips = {"fireplace_room.zip"};
		s.objFile = "fireplace_room.obj";
		s.downloadSizeHint = "~9 MB";
		s.camera = {{0.f, 1.2f, -1.0f}, 5.06f, -71.6f, -1.1f, 60.f};
		s.tonemap = TINY_TONEMAP_ACES;
		s.exposure = 1.0f;
		specs.push_back(std::move(s));
	}
	{
		PtSceneSpec s;
		s.id = "living_room";
		s.displayName = "Living Room";
		s.shortDesc = "Interior living room lit by bay windows (~14 MB download, CC BY 3.0)";
		s.credit = "Living Room, (c) 2012 Jay-Artist (blendswap.com), CC BY 3.0";
		s.kind = PtSceneKind::ObjArchive;
		s.archivePath = "research/model/living_room";
		s.zips = {"living_room.zip"};
		s.objFile = "living_room.obj";
		s.downloadSizeHint = "~14 MB";
		s.camera = {{0.2f, 1.3f, 1.0f}, 6.06f, -172.4f, -1.9f, 60.f};
		s.tonemap = TINY_TONEMAP_ACES;
		s.exposure = 1.0f;
		specs.push_back(std::move(s));
	}
	{
		PtSceneSpec s;
		s.id = "bistro";
		s.displayName = "Amazon Bistro";
		s.shortDesc = "Amazon Lumberyard Bistro exterior (~1.4 GB archive download, CC BY 4.0)";
		s.credit = "Amazon Lumberyard Bistro, (c) 2017 Amazon Lumberyard, CC BY 4.0";
		s.kind = PtSceneKind::ObjArchive;
		s.archivePath = "research/model/bistro";
		s.zips = {"Exterior.zip", "BuildingTextures", "OtherTextures", "PropTextures"};
		s.objFile = "Exterior/exterior.obj";
		s.requireConfirmDownload = true;
		s.downloadSizeHint = "~1.4 GB";
		s.camera = {{-300.f, 120.f, 120.f}, 850.f, 84.f, -24.f, 55.f};
		s.hasSun = true;
		s.sunDir[0] = -0.5f; s.sunDir[1] = 0.7f; s.sunDir[2] = -0.5f;
		s.sunRad[0] = 3.0f; s.sunRad[1] = 2.85f; s.sunRad[2] = 2.6f;
		s.sunAngle = 0.6f;
		s.hasSky = true;
		s.skyZenith[0] = 0.9f; s.skyZenith[1] = 1.2f; s.skyZenith[2] = 1.7f;
		s.skyHorizon[0] = 1.3f; s.skyHorizon[1] = 1.4f; s.skyHorizon[2] = 1.5f;
		s.skyGround[0] = 0.45f; s.skyGround[1] = 0.42f; s.skyGround[2] = 0.4f;
		s.tonemap = TINY_TONEMAP_ACES;
		s.exposure = 1.1f;
		specs.push_back(std::move(s));
	}
	return specs;
}

std::string findLocalHolidayGltf(const ExampleContext& ctx)
{
	namespace fs = std::filesystem;
	std::vector<fs::path> cands;
	cands.push_back(fs::path(pt::casualEffectsCacheDir()) / "holiday" / "holiday.gltf");
	if (!ctx.dataDir.empty())
	{
		cands.push_back(fs::path(ctx.dataDir) / ".." / ".." / "metamorphysics" / "examples" / "python" / "assets" /
						"holiday" / "holiday.gltf");
		cands.push_back(fs::path(ctx.dataDir) / ".." / ".." / "tiny-differentiable-simulator" / "src" / "visualizer" /
						"webgpu" / "assets" / "holiday" / "holiday.gltf");
	}
	if (const char* home = std::getenv("HOME"); home && home[0])
	{
		cands.push_back(fs::path(home) / "dev" / "metamorphysics" / "examples" / "python" / "assets" / "holiday" /
						"holiday.gltf");
		cands.push_back(fs::path(home) / "dev" / "tiny-differentiable-simulator" / "src" / "visualizer" / "webgpu" /
						"assets" / "holiday" / "holiday.gltf");
	}
	std::error_code ec;
	for (const auto& p : cands)
		if (fs::is_regular_file(p, ec) && fs::file_size(p, ec) > 0) return fs::weakly_canonical(p, ec).string();
	return {};
}

bool isSpecCached(const PtSceneSpec& spec, const ExampleContext& ctx)
{
	namespace fs = std::filesystem;
	std::error_code ec;
	if (spec.kind == PtSceneKind::Atrium || spec.kind == PtSceneKind::Hotel || spec.kind == PtSceneKind::Chess)
		return true;
	if (spec.kind == PtSceneKind::Holiday) return !findLocalHolidayGltf(ctx).empty();
	const fs::path dir = fs::path(pt::casualEffectsCacheDir()) / spec.id;
	if (spec.kind == PtSceneKind::Cornell2026)
	{
		return fs::is_regular_file(dir / "Cornell_Box_2026_Slatted_Pendant.gltf", ec) &&
			   fs::is_regular_file(dir / "Cornell_Striped_Studio_4K.exr", ec);
	}
	return fs::exists(dir / ".complete", ec) || fs::is_regular_file(dir / spec.objFile, ec);
}

class PathTracerShowcaseSample final : public Example
{
public:
	explicit PathTracerShowcaseSample(const PtSceneSpec& spec) : m_spec(spec) {}

	void defineParams(ParamList& p) override
	{
		if (m_spec.kind == PtSceneKind::Cornell2026)
		{
			p.addCombo("Camera", kCornell2026Views, 0, false, "Cornell Box 2026 published reference views (F cycles)");
			p.addFloat("Env Rotation", 0.0f, -180.0f, 180.0f, false, "Studio 4K EXR rotation around Y (deg)");
			p.addFloat("Sky Scale", 1.0f, 0.0f, 4.0f, false, "Environment map radiance multiplier");
		}
		else if (m_spec.id == "cornell")
		{
			p.addCombo("Variant", kCornellVariants, 0, true, "Cornell Box OBJ variant");
		}
		else if (m_spec.kind == PtSceneKind::Chess)
		{
			p.addCombo("Pieces", {"Wood", "Glass & Gold"}, 0, true, "Wood grain or crystal glass & polished gold pieces");
		}
		p.addButton("Reset Camera", "Restore this scene's reference camera framing");
	}

	void setup(ExampleContext& ctx) override
	{
		m_downloader.stop();
		m_loaded = false;
		m_awaitConfirm = false;
		m_error.clear();
		m_instCount = 0;
		m_cornellCams.clear();
		m_holidayMeta = pt::PtHolidayMeta{};
		m_studioEnvId = -1;
		m_lastCornellCam = 0;
		m_lastEnvRot = 0.f;
		m_lastSkyScale = 1.f;
		m_activeCam = m_spec.camera;

		ctx.preferPathTracer = true;
		ctx.defaultFlyCamera = true;
		ctx.scene->setBackgroundColor(0.08f, 0.09f, 0.11f);

		if (ctx.offline || !ctx.scene->nativeApp() || !ctx.scene->nativeApp()->m_renderer)
		{
			ctx.statusText = m_spec.displayName + " (headless/offline)";
			return;
		}

		if (isSpecCached(m_spec, ctx))
		{
			loadIntoRenderer(ctx);
		}
		else if (m_spec.requireConfirmDownload)
		{
			m_awaitConfirm = true;
			applyCamera(ctx, m_activeCam);
			ctx.statusText = m_spec.displayName + " (" + m_spec.downloadSizeHint + ") — click Download to fetch";
		}
		else
		{
			applyCamera(ctx, m_activeCam);
			startDownload(ctx);
		}
	}

	void step(ExampleContext& ctx, float) override { pollState(ctx); }

	void pollState(ExampleContext& ctx)
	{
		if (ctx.offline || !ctx.scene->nativeApp() || !ctx.scene->nativeApp()->m_renderer) return;

		if (!m_loaded && m_downloader.state() == pt::PtAsyncDownloader::State::Ready)
		{
			m_downloader.stop();
			loadIntoRenderer(ctx);
		}
		else if (!m_loaded && m_downloader.state() == pt::PtAsyncDownloader::State::Failed)
		{
			std::string h, d;
			float f = 0.f;
			m_downloader.snapshot(h, d, f);
			m_error = h + (d.empty() ? "" : (": " + d));
		}

		if (ctx.params->consumeButton("Reset Camera"))
		{
			if (m_spec.kind == PtSceneKind::Cornell2026)
			{
				const int ci = std::clamp(ctx.params->getInt("Camera", 0), 0, int(kCornell2026Views.size()) - 1);
				auto it = m_cornellCams.find(kCornell2026Views[size_t(ci)]);
				if (it != m_cornellCams.end()) m_activeCam = it->second;
			}
			applyCamera(ctx, m_activeCam);
		}

		auto& r = *ctx.scene->nativeApp()->m_renderer;
		if (m_loaded && m_spec.kind == PtSceneKind::Cornell2026)
		{
			const int ci = std::clamp(ctx.params->getInt("Camera", 0), 0, int(kCornell2026Views.size()) - 1);
			if (ci != m_lastCornellCam)
			{
				m_lastCornellCam = ci;
				auto it = m_cornellCams.find(kCornell2026Views[size_t(ci)]);
				if (it != m_cornellCams.end())
				{
					m_activeCam = it->second;
					applyCamera(ctx, m_activeCam);
				}
			}
			auto& pt = r.get_path_tracer();
			const float rot = ctx.params->getFloat("Env Rotation", 0.f);
			if (std::fabs(rot - m_lastEnvRot) > 1e-4f)
			{
				m_lastEnvRot = rot;
				pt.environment_rotation = rot;
			}
			const float sc = ctx.params->getFloat("Sky Scale", 1.f);
			if (std::fabs(sc - m_lastSkyScale) > 1e-4f)
			{
				m_lastSkyScale = sc;
				pt.sky_scale = sc;
			}
		}

		if (m_loaded)
		{
			ctx.bodyCount = m_instCount;
			if (r.path_tracer_enabled())
			{
				auto& pt = r.get_path_tracer();
				const int avg = pt.averaged_frames();
				char buf[160];
				if (avg > 0)
					std::snprintf(buf, sizeof(buf), "%s | %dx%d (%.2fx) | avg %df", m_spec.displayName.c_str(),
								  pt.trace_width(), pt.trace_height(), pt.scale, avg);
				else
					std::snprintf(buf, sizeof(buf), "%s | %dx%d (%.2fx)", m_spec.displayName.c_str(),
								  pt.trace_width(), pt.trace_height(), pt.scale);
				ctx.statusText = buf;
			}
			else
			{
				ctx.statusText = m_spec.displayName + " (OpenGL 3 — press P for Path Tracer)";
			}
		}
		else if (m_downloader.state() == pt::PtAsyncDownloader::State::Running)
		{
			std::string h, d;
			float f = -1.f;
			m_downloader.snapshot(h, d, f);
			ctx.statusText = h + (d.empty() ? "" : (" — " + d));
		}
		else if (!m_error.empty())
		{
			ctx.statusText = m_spec.displayName + ": " + m_error;
		}
	}

	void drawGui(ExampleContext& ctx) override
	{
		pollState(ctx);
		ImGui::Spacing();
		ImGui::Separator();
		ImGui::TextWrapped("%s", m_spec.credit.c_str());

		if (!m_loaded && m_awaitConfirm)
		{
			ImGui::Spacing();
			const std::string btn = "Download " + m_spec.displayName + " (" + m_spec.downloadSizeHint + ")";
			if (ImGui::Button(btn.c_str(), ImVec2(-1.f, 0.f)))
			{
				m_awaitConfirm = false;
				startDownload(ctx);
			}
		}
		else if (!m_loaded && !m_error.empty())
		{
			ImGui::TextColored(ImVec4(0.95f, 0.42f, 0.38f, 1.f), "%s", m_error.c_str());
			if (ImGui::Button("Retry Download", ImVec2(-1.f, 0.f)))
			{
				m_error.clear();
				startDownload(ctx);
			}
		}
		else if (m_loaded && m_spec.kind != PtSceneKind::Atrium && m_spec.kind != PtSceneKind::Hotel &&
				 m_spec.kind != PtSceneKind::Chess)
		{
			ImGui::TextDisabled("Cached in ~/.cache/tinyopengl3/casual-effects");
		}

		// Centered viewport loading/download card (matches pathtracer_demo.py::draw_progress & online WebGPU viewer)
		const bool downloading = (m_downloader.state() == pt::PtAsyncDownloader::State::Running);
		if (!m_loaded && (downloading || m_awaitConfirm || !m_error.empty()))
		{
			const ImGuiIO& io = ImGui::GetIO();
			const float cardW = std::clamp(io.DisplaySize.x * 0.42f, 360.f, 720.f);
			ImGui::SetNextWindowPos(ImVec2(io.DisplaySize.x * 0.5f, io.DisplaySize.y * 0.5f), ImGuiCond_Always,
									ImVec2(0.5f, 0.5f));
			ImGui::SetNextWindowSize(ImVec2(cardW, 0.f), ImGuiCond_Always);
			ImGui::SetNextWindowBgAlpha(0.94f);
			const ImGuiWindowFlags flags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
										   ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_AlwaysAutoResize;
			if (ImGui::Begin("##pt_download_card", nullptr, flags))
			{
				ImGui::TextColored(ImVec4(0.42f, 0.78f, 1.0f, 1.f), "%s", m_spec.displayName.c_str());
				ImGui::PushStyleColor(ImGuiCol_Text, ImGui::GetStyleColorVec4(ImGuiCol_TextDisabled));
				ImGui::TextWrapped("%s", m_spec.credit.c_str());
				ImGui::PopStyleColor();
				ImGui::Spacing();
				ImGui::Separator();
				ImGui::Spacing();
				if (downloading)
				{
					std::string h, d;
					float f = -1.f;
					m_downloader.snapshot(h, d, f);
					ImGui::TextWrapped("%s", h.c_str());
					ImGui::Spacing();
					if (f >= 0.f)
					{
						ImGui::ProgressBar(f, ImVec2(-1.f, 0.f));
					}
					else
					{
						const float pulse = -float(ImGui::GetTime()) * 0.45f;
						ImGui::ProgressBar(pulse, ImVec2(-1.f, 0.f), "Working...");
					}
					if (!d.empty()) ImGui::TextDisabled("%s", d.c_str());
					ImGui::Spacing();
					if (ImGui::Button("Cancel"))
					{
						m_downloader.stop();
						m_awaitConfirm = true;
					}
				}
				else if (m_awaitConfirm)
				{
					ImGui::TextWrapped("Asset pack (%s) is not cached locally yet. Download once to "
									   "~/.cache/tinyopengl3/casual-effects?",
									   m_spec.downloadSizeHint.c_str());
					ImGui::Spacing();
					const std::string btn = "Download " + m_spec.displayName + " (" + m_spec.downloadSizeHint + ")";
					if (ImGui::Button(btn.c_str(), ImVec2(-1.f, 0.f)))
					{
						m_awaitConfirm = false;
						startDownload(ctx);
					}
				}
				else if (!m_error.empty())
				{
					ImGui::TextColored(ImVec4(0.95f, 0.42f, 0.38f, 1.f), "%s", m_error.c_str());
					ImGui::Spacing();
					if (ImGui::Button("Retry Download", ImVec2(-1.f, 0.f)))
					{
						m_error.clear();
						startDownload(ctx);
					}
				}
			}
			ImGui::End();
		}
	}

	void onKey(ExampleContext& ctx, int key, bool down) override
	{
		if (!down || !m_loaded) return;
		if ((key == 'f' || key == 'F') && m_spec.kind == PtSceneKind::Cornell2026)
		{
			const int next = (m_lastCornellCam + 1) % int(kCornell2026Views.size());
			ctx.params->setInt("Camera", next);
			m_lastCornellCam = next;
			auto it = m_cornellCams.find(kCornell2026Views[size_t(next)]);
			if (it != m_cornellCams.end())
			{
				m_activeCam = it->second;
				applyCamera(ctx, m_activeCam);
			}
		}
	}

	void teardown(ExampleContext&) override { m_downloader.stop(); }

	const char* helpText() const override
	{
		return "C++/CUDA Path Tracer showcase (exact port of pathtracer_demo.py). WASD/QE + left-drag to fly; "
			   "Renderer & View panel adjusts Exposure, Tonemap, Denoiser, TAA & AOV Buffers; F cycles Cornell 2026 views.";
	}

private:
	void applyCamera(ExampleContext& ctx, const pt::PtCameraDesc& cam)
	{
		const float nearP = std::max(1e-3f, cam.distance * 0.01f);
		ctx.scene->setCamera(Vec3(cam.target[0], cam.target[1], cam.target[2]), cam.distance, cam.yaw, cam.pitch, 1,
							 nearP, nearP * 1e4f);
		ctx.scene->setCameraFov(cam.fov);
	}

	void startDownload(ExampleContext& ctx)
	{
		namespace fs = std::filesystem;
		const fs::path cache = fs::path(pt::casualEffectsCacheDir());
		const fs::path dir = cache / m_spec.id;
		std::vector<pt::DownloadTaskItem> items;
		std::string marker;

		if (m_spec.kind == PtSceneKind::Cornell2026)
		{
			items.push_back({std::string(kCornell2026Base) + "/Cornell_Box_2026_Slatted_Pendant.gltf",
							 (dir / "Cornell_Box_2026_Slatted_Pendant.gltf").string(),
							 "Cornell Box 2026 (1/2): Slatted Pendant glTF", false});
			items.push_back({std::string(kCornell2026Base) + "/Cornell_Striped_Studio_4K.exr",
							 (dir / "Cornell_Striped_Studio_4K.exr").string(),
							 "Cornell Box 2026 (2/2): Studio 4K EXR", false});
		}
		else if (m_spec.kind == PtSceneKind::Holiday)
		{
			items.push_back({kHolidayGithubUrl, (dir / "holiday.gltf").string(),
							 "Holiday Still Life (GitHub): holiday.gltf", false});
		}
		else if (m_spec.kind == PtSceneKind::ObjArchive)
		{
			const bool multi = m_spec.zips.size() > 1;
			for (size_t i = 0; i < m_spec.zips.size(); ++i)
			{
				const std::string& z = m_spec.zips[i];
				std::string sub = z;
				if (sub.size() > 4 && sub.compare(sub.size() - 4, 4, ".zip") == 0) sub.resize(sub.size() - 4);
				const fs::path targetDir = multi ? (dir / sub) : dir;
				const std::string lbl =
					m_spec.displayName + (multi ? (" (" + std::to_string(i + 1) + "/" +
												   std::to_string(m_spec.zips.size()) + "): " + z)
												: (": " + z));
				items.push_back({std::string(kArchiveBase) + "/" + m_spec.archivePath + "/" + z, targetDir.string(),
								 lbl, true});
			}
			marker = (dir / ".complete").string();
		}

		if (items.empty())
		{
			loadIntoRenderer(ctx);
			return;
		}
		m_downloader.start(std::move(items), marker);
	}

	void loadIntoRenderer(ExampleContext& ctx)
	{
		TinyOpenGL3App* app = ctx.scene->nativeApp();
		if (!app || !app->m_renderer) return;
		auto& r = *app->m_renderer;
		auto& tracer = r.get_path_tracer();

		// Reset PathTracer state cleanly before configuring this scene
		tracer.tonemap = TINY_TONEMAP_ACES;
		tracer.exposure = 1.f;
		tracer.contrast = 1.f;
		tracer.saturation = 1.f;
		tracer.firefly_clamp = 6.f;
		tracer.taa_blend = 0.1f;
		tracer.denoise_passes = 4;
		tracer.specular_bounces = 8;
		tracer.sun_scale = 1.f;
		tracer.sky_scale = 1.f;
		tracer.lamp_scale = 1.f;
		tracer.environment_rotation = 0.f;
		tracer.disable_background();
		tracer.disable_lamp();
		tracer.disable_sun();
		tracer.set_sky({0.f, 0.f, 0.f}, {0.f, 0.f, 0.f}, {0.f, 0.f, 0.f});

		std::vector<TinyObjShape> objShapes;
		bool ok = false;

		if (m_spec.kind == PtSceneKind::Atrium)
		{
			m_instCount = pt::buildAtriumScene(*app, false);
			ok = m_instCount > 0;
		}
		else if (m_spec.kind == PtSceneKind::Hotel)
		{
			m_instCount = pt::buildAtriumScene(*app, true);
			ok = m_instCount > 0;
		}
		else if (m_spec.kind == PtSceneKind::Chess)
		{
			const bool glassPieces = (ctx.params->getInt("Pieces", 0) == 1);
			m_instCount = pt::buildChessScene(*app, glassPieces);
			ok = m_instCount > 0;
		}
		else if (m_spec.kind == PtSceneKind::Holiday)
		{
			const std::string path = findLocalHolidayGltf(ctx);
			if (!path.empty())
			{
				ok = pt::loadEmbeddedGltfScene(r, path, m_instCount, nullptr, &m_holidayMeta);
				if (ok && m_holidayMeta.valid) m_activeCam = m_holidayMeta.camera;
			}
		}
		else if (m_spec.kind == PtSceneKind::Cornell2026)
		{
			const std::string dir = pt::casualEffectsCacheDir() + "/cornell2026";
			const std::string exrPath = dir + "/Cornell_Striped_Studio_4K.exr";
			// Reuse the already-registered 4K EXR environment on this TinyPathTracer instance across reloads.
			static std::map<std::pair<const TinyPathTracer*, std::string>, int> s_envCache;
			const auto envKey = std::make_pair(&tracer, exrPath);
			auto itEnv = s_envCache.find(envKey);
			if (itEnv != s_envCache.end())
			{
				m_studioEnvId = itEnv->second;
			}
			else
			{
				std::vector<float> exrRgb;
				int exrW = 0, exrH = 0;
				if (pt::decodeExrRgb(exrPath, exrRgb, exrW, exrH))
				{
					m_studioEnvId = tracer.register_environment(exrRgb.data(), exrW, exrH);
					s_envCache[envKey] = m_studioEnvId;
				}
			}
			ok = pt::loadEmbeddedGltfScene(r, dir + "/Cornell_Box_2026_Slatted_Pendant.gltf", m_instCount,
										   &m_cornellCams, nullptr);
			if (ok)
			{
				const int ci = std::clamp(ctx.params->getInt("Camera", 0), 0, int(kCornell2026Views.size()) - 1);
				m_lastCornellCam = ci;
				auto it = m_cornellCams.find(kCornell2026Views[size_t(ci)]);
				if (it != m_cornellCams.end()) m_activeCam = it->second;
			}
		}
		else if (m_spec.kind == PtSceneKind::ObjArchive)
		{
			const std::string cache = pt::casualEffectsCacheDir();
			std::string objName = m_spec.objFile;
			if (m_spec.id == "cornell")
			{
				const int vi = std::clamp(ctx.params->getInt("Variant", 0), 0, int(kCornellVariants.size()) - 1);
				objName = kCornellVariants[size_t(vi)] + ".obj";
			}
			const std::string objPath = cache + "/" + m_spec.id + "/" + objName;
			objShapes = tiny_load_obj_shapes(r, objPath, true, cache);
			for (const auto& s : objShapes)
			{
				float col[3] = {s.color[0], s.color[1], s.color[2]};
				if (!m_spec.overrideMatName.empty() && s.material_name == m_spec.overrideMatName)
				{
					r.set_shape_material(s.shape, m_spec.overrideMatKind, m_spec.overrideMatParam,
										 TINY::TinyVector3f(0.f, 0.f, 0.f));
					for (int c = 0; c < 3; ++c) col[c] = pt::linearToSrgb(m_spec.overrideMatAlbedo[c]);
				}
				r.register_graphics_instance(s.shape, TINY::TinyVector3f(0, 0, 0), TINY::TinyQuaternionf(0, 0, 0, 1),
											 TINY::TinyVector3f(col[0], col[1], col[2]), TINY::TinyVector3f(1, 1, 1),
											 1.f, false);
			}
			r.rebuild_graphics_instances();
			r.write_transforms();
			m_instCount = int(objShapes.size());
			ok = !objShapes.empty();
		}

		if (!ok)
		{
			m_error = "Failed to load scene assets.";
			m_loaded = false;
			return;
		}

		// Apply exact per-scene Path Tracer settings & lights
		if (m_spec.specularBounces >= 0) tracer.specular_bounces = m_spec.specularBounces;
		if (m_spec.denoisePasses >= 0) tracer.denoise_passes = m_spec.denoisePasses;
		if (m_spec.fireflyClamp >= 0.f) tracer.firefly_clamp = m_spec.fireflyClamp;
		if (m_spec.taaBlend >= 0.f) tracer.taa_blend = m_spec.taaBlend;
		tracer.tonemap = m_spec.tonemap;
		tracer.exposure = (m_spec.kind == PtSceneKind::Holiday && m_holidayMeta.valid) ? m_holidayMeta.exposure
																					   : m_spec.exposure;
		tracer.contrast = m_spec.contrast;
		tracer.saturation = m_spec.saturation;

		if (m_spec.kind == PtSceneKind::Cornell2026 && m_studioEnvId >= 0)
		{
			tracer.set_environment(m_studioEnvId);
			tracer.environment_rotation = ctx.params->getFloat("Env Rotation", 0.f);
			tracer.sky_scale = ctx.params->getFloat("Sky Scale", 1.f);
		}
		else if (m_spec.hasSky)
		{
			tracer.set_sky({m_spec.skyZenith[0], m_spec.skyZenith[1], m_spec.skyZenith[2]},
						   {m_spec.skyHorizon[0], m_spec.skyHorizon[1], m_spec.skyHorizon[2]},
						   {m_spec.skyGround[0], m_spec.skyGround[1], m_spec.skyGround[2]});
		}

		if (m_spec.hasSun)
		{
			tracer.set_sun({m_spec.sunDir[0], m_spec.sunDir[1], m_spec.sunDir[2]},
						   {m_spec.sunRad[0], m_spec.sunRad[1], m_spec.sunRad[2]}, m_spec.sunAngle,
						   m_spec.sunDiskScale);
		}

		if (!m_spec.lampFrom.empty() && !objShapes.empty())
		{
			bool found = false;
			float lo[3] = {1e30f, 1e30f, 1e30f}, hi[3] = {-1e30f, -1e30f, -1e30f};
			float emit[3] = {1.f, 1.f, 1.f};
			for (const auto& s : objShapes)
			{
				if (s.material_name != m_spec.lampFrom) continue;
				if (!found)
				{
					for (int c = 0; c < 3; ++c) emit[c] = s.emission[c] * m_spec.lampScale;
					found = true;
				}
				for (int c = 0; c < 3; ++c)
				{
					lo[c] = std::min(lo[c], s.bounds_min[c]);
					hi[c] = std::max(hi[c], s.bounds_max[c]);
				}
				r.set_shape_material(s.shape, TINY_MATERIAL_EMISSIVE, 0.f,
									 TINY::TinyVector3f(emit[0], emit[1], emit[2]));
			}
			if (found)
			{
				tracer.set_lamp({lo[0], lo[1], lo[2]}, {hi[0] - lo[0], 0.f, 0.f}, {0.f, 0.f, hi[2] - lo[2]},
								{emit[0], emit[1], emit[2]}, false);
			}
		}
		else if (m_spec.kind == PtSceneKind::Holiday && m_holidayMeta.hasLamp)
		{
			tracer.set_lamp({m_holidayMeta.lampCorner[0], m_holidayMeta.lampCorner[1], m_holidayMeta.lampCorner[2]},
							{m_holidayMeta.lampU[0], m_holidayMeta.lampU[1], m_holidayMeta.lampU[2]},
							{m_holidayMeta.lampV[0], m_holidayMeta.lampV[1], m_holidayMeta.lampV[2]},
							{m_holidayMeta.lampRad[0], m_holidayMeta.lampRad[1], m_holidayMeta.lampRad[2]},
							m_spec.lampSeen);
		}
		else if (m_spec.hasLampSphere)
		{
			tracer.set_lamp_sphere({m_spec.lampSpherePos[0], m_spec.lampSpherePos[1], m_spec.lampSpherePos[2]},
								   m_spec.lampSphereRad,
								   {m_spec.lampSphereEmit[0], m_spec.lampSphereEmit[1], m_spec.lampSphereEmit[2]},
								   m_spec.lampSeen);
		}

		tracer.reset();
		applyCamera(ctx, m_activeCam);
		m_loaded = true;
		ctx.bodyCount = m_instCount;
	}

	PtSceneSpec m_spec;
	pt::PtAsyncDownloader m_downloader;
	bool m_loaded = false;
	bool m_awaitConfirm = false;
	std::string m_error;
	int m_instCount = 0;
	pt::PtCameraDesc m_activeCam;
	std::map<std::string, pt::PtCameraDesc> m_cornellCams;
	pt::PtHolidayMeta m_holidayMeta;
	int m_studioEnvId = -1;
	int m_lastCornellCam = 0;
	float m_lastEnvRot = 0.f;
	float m_lastSkyScale = 1.f;
};

#endif  // !__EMSCRIPTEN__

}  // namespace

void registerPathTracerSamples()
{
#ifndef __EMSCRIPTEN__
	for (const auto& spec : allPathTracerSpecs())
	{
		ExampleRegistry::global().add("Path Tracer", spec.displayName, spec.shortDesc,
									  [spec]() -> std::unique_ptr<Example> {
										  return std::make_unique<PathTracerShowcaseSample>(spec);
									  });
	}
#endif
}

}  // namespace b4
