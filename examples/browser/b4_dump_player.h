// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Physics-free .b4 FlatBuffers scene & StateFrame dump viewer for Bullet 4 Studio Browser.
// Zero dependency on Bullet 4 physics, CUDA, Newton, or MuJoCo — reads .b4 via zero-copy mmap.
#pragma once

#include "b4_example.h"
#include "b4_scene_io.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace b4
{

class DumpPlayerExample final : public Example
{
public:
	explicit DumpPlayerExample(std::string filePath) : m_path(std::move(filePath)) {}

	void defineParams(ParamList& p) override
	{
		m_err.clear();
		if (!m_buf.loadFromFile(m_path, &m_err)) return;
		const io::SceneFile* s = m_buf.root();
		const int nFrames = (s && s->states()) ? int(s->states()->size()) : 0;
		if (nFrames > 1)
		{
			p.addInt("Frame", 0, 0, nFrames - 1, false, "Scrub recorded StateFrame (zero physics)");
			p.addFloat("Playback Speed", 1.f, 0.1f, 4.f, false, "Replay playback speed multiplier");
			p.addBool("Loop", true, false, "Loop recorded episode");
		}
		p.addBool("Draw Contacts", true, false, "Overlay recorded rigid_contact_point0 & rigid_contact_normal");
		p.addFloat("Normal Length", 0.35f, 0.05f, 1.5f, false, "Length of recorded contact normal arrows");
	}

	void setup(ExampleContext& ctx) override
	{
		m_instances.clear();
		m_frameFloat = 0.f;

		if (!m_buf.valid() && !m_buf.loadFromFile(m_path, &m_err))
		{
			ctx.statusText = "Failed to load .b4: " + m_err;
			return;
		}
		const io::SceneFile* s = m_buf.root();
		if (!s) return;

		if (s->sky() && s->sky()->background())
		{
			const auto* bg = s->sky()->background();
			if (bg->x() > 0.f || bg->y() > 0.f || bg->z() > 0.f) ctx.scene->setBackgroundColor(bg->x(), bg->y(), bg->z());
		}
		else if (s->background_color())
		{
			const auto* bg = s->background_color();
			if (bg->x() > 0.f || bg->y() > 0.f || bg->z() > 0.f) ctx.scene->setBackgroundColor(bg->x(), bg->y(), bg->z());
		}
		if (s->lights() && s->lights()->size() > 0 && s->lights()->Get(0)->position())
		{
			const auto* lp = s->lights()->Get(0)->position();
			ctx.scene->setLightPosition(Vec3(lp->x(), lp->y(), lp->z()));
		}
		else if (s->light_position())
		{
			const auto* lp = s->light_position();
			if (lp->x() != 0.f || lp->y() != 0.f || lp->z() != 0.f)
				ctx.scene->setLightPosition(Vec3(lp->x(), lp->y(), lp->z()));
		}
		if (s->shadow_map_world_size() > 0.f) ctx.scene->setShadowMapWorldSize(s->shadow_map_world_size());

		if (s->marble_floor())
		{
			ctx.scene->addMarbleFloor(s->floor_half_extent() > 0.f ? s->floor_half_extent() : 40.f,
									  s->floor_tile_period() > 0.f ? s->floor_tile_period() : 4.f, 0.5f, s->up_axis());
		}

		// Upload embedded .b4 textures to Desktop GL3 / Path Tracer or WebGL2
		std::vector<int> gpuTextures;
		if (s->textures())
		{
			gpuTextures.reserve(s->textures()->size());
			for (const io::Texture* t : *s->textures())
			{
				int tid = -1;
				if (t->codec() == io::TextureCodec::MarbleProcedural)
				{
					tid = ctx.scene->registerMarbleTexture(t->width() > 0 ? t->width() : 512);
				}
				else if (t->pixels() && t->width() > 0 && t->height() > 0)
				{
					const size_t nPix = size_t(t->width()) * size_t(t->height());
					if (t->channels() == 3 && t->pixels()->size() >= nPix * 3u)
					{
						tid = ctx.scene->registerTexture(t->pixels()->data(), t->width(), t->height(), t->flip_y());
					}
					else if (t->channels() == 4 && t->pixels()->size() >= nPix * 4u)
					{
						std::vector<unsigned char> rgb(nPix * 3u);
						const uint8_t* src = t->pixels()->data();
						for (size_t i = 0; i < nPix; ++i)
						{
							rgb[3u * i + 0] = src[4u * i + 0];
							rgb[3u * i + 1] = src[4u * i + 1];
							rgb[3u * i + 2] = src[4u * i + 2];
						}
						tid = ctx.scene->registerTexture(rgb.data(), t->width(), t->height(), t->flip_y());
					}
				}
				gpuTextures.push_back(tid);
			}
		}

		// Register visual GeoShapes with bound PBR materials, textures, UVs, and normals
		std::vector<int> visShapes;
		if (s->shapes())
		{
			visShapes.reserve(s->shapes()->size());
			for (const io::GeoShape* sh : *s->shapes())
			{
				const io::Material* mat = nullptr;
				if (s->materials() && sh->material_index() >= 0 && sh->material_index() < int(s->materials()->size()))
					mat = s->materials()->Get(static_cast<flatbuffers::uoffset_t>(sh->material_index()));
				const int gpuTex = (mat && mat->texture_index() >= 0 && mat->texture_index() < int(gpuTextures.size()))
									   ? gpuTextures[mat->texture_index()]
									   : -1;
				const float texScale = (mat && mat->texture_scale() > 0.f) ? mat->texture_scale() : 1.f;

				int id = -1;
				switch (sh->geo_type())
				{
					case io::GeoType::Box:
					{
						const float hx = sh->half_extents() ? sh->half_extents()->x() : 0.5f;
						const float hy = sh->half_extents() ? sh->half_extents()->y() : 0.5f;
						const float hz = sh->half_extents() ? sh->half_extents()->z() : 0.5f;
						id = (gpuTex >= 0) ? ctx.scene->registerTexturedBox(hx, hy, hz, gpuTex, texScale)
										   : ctx.scene->registerBox(hx, hy, hz);
						break;
					}
					case io::GeoType::Sphere:
					case io::GeoType::Ellipsoid:
						id = ctx.scene->registerSphere(sh->radius() > 0.f ? sh->radius() : 0.5f);
						break;
					case io::GeoType::Capsule:
						id = ctx.scene->registerCapsule(sh->radius() > 0.f ? sh->radius() : 0.25f,
														sh->half_height() > 0.f ? sh->half_height() : 0.5f,
														sh->up_axis());
						break;
					case io::GeoType::Cylinder:
						id = ctx.scene->registerCylinder(sh->radius() > 0.f ? sh->radius() : 0.25f,
														 sh->half_height() > 0.f ? sh->half_height() : 0.5f,
														 sh->up_axis());
						break;
					case io::GeoType::ConvexMesh:
					case io::GeoType::Mesh:
					{
						if (sh->vertices() && sh->indices() && sh->indices()->size() >= 3)
						{
							const auto* verts = sh->vertices();
							const auto* norms = sh->normals();
							const auto* uvs = sh->uvs();
							const auto* idxs = sh->indices();
							const bool hasPerVertNorm = norms && norms->size() == verts->size();
							const bool hasPerVertUv = uvs && uvs->size() >= verts->size() * 2u;
							const size_t nTris = idxs->size() / 3;
							std::vector<float> v9(nTris * 3 * 9, 0.f);
							std::vector<int> seqIdx(nTris * 3);
							for (size_t t = 0; t < nTris; ++t)
							{
								const int idx3[3] = {
									idxs->Get(static_cast<flatbuffers::uoffset_t>(3 * t + 0)),
									idxs->Get(static_cast<flatbuffers::uoffset_t>(3 * t + 1)),
									idxs->Get(static_cast<flatbuffers::uoffset_t>(3 * t + 2)),
								};
								const auto* a = verts->Get(static_cast<flatbuffers::uoffset_t>(idx3[0]));
								const auto* b = verts->Get(static_cast<flatbuffers::uoffset_t>(idx3[1]));
								const auto* c = verts->Get(static_cast<flatbuffers::uoffset_t>(idx3[2]));
								const float ux = b->x() - a->x(), uy = b->y() - a->y(), uz = b->z() - a->z();
								const float vx = c->x() - a->x(), vy = c->y() - a->y(), vz = c->z() - a->z();
								float fnx = uy * vz - uz * vy;
								float fny = uz * vx - ux * vz;
								float fnz = ux * vy - uy * vx;
								const float len = std::sqrt(fnx * fnx + fny * fny + fnz * fnz);
								if (len > 1e-8f)
								{
									fnx /= len;
									fny /= len;
									fnz /= len;
								}
								const io::Vec3* triV[3] = {a, b, c};
								for (int k = 0; k < 3; ++k)
								{
									const size_t dst = (3 * t + k) * 9;
									const auto vi = static_cast<flatbuffers::uoffset_t>(idx3[k]);
									v9[dst + 0] = triV[k]->x();
									v9[dst + 1] = triV[k]->y();
									v9[dst + 2] = triV[k]->z();
									v9[dst + 3] = 1.f;
									if (hasPerVertNorm)
									{
										const auto* vn = norms->Get(vi);
										v9[dst + 4] = vn->x();
										v9[dst + 5] = vn->y();
										v9[dst + 6] = vn->z();
									}
									else
									{
										v9[dst + 4] = fnx;
										v9[dst + 5] = fny;
										v9[dst + 6] = fnz;
									}
									if (hasPerVertUv)
									{
										v9[dst + 7] = uvs->Get(2 * vi + 0) * texScale;
										v9[dst + 8] = uvs->Get(2 * vi + 1) * texScale;
									}
									seqIdx[3 * t + k] = int(3 * t + k);
								}
							}
							id = ctx.scene->registerTexturedMesh(v9.data(), int(nTris * 3), seqIdx.data(),
																 int(seqIdx.size()), gpuTex, sh->double_sided());
						}
						break;
					}
					default:
						id = ctx.scene->registerBox(0.35f, 0.35f, 0.35f);
						break;
				}
				if (id >= 0)
				{
					MaterialType mt = MaterialType::Lambertian;
					float rough = 0.35f;
					if (mat)
					{
						if (mat->kind() == io::MaterialKind::Metal || mat->metallic() > 0.5f)
							mt = MaterialType::Metal;
						else if (mat->kind() == io::MaterialKind::Dielectric)
							mt = MaterialType::Dielectric;
						else if (mat->kind() == io::MaterialKind::Emissive)
							mt = MaterialType::Emissive;
						rough = mat->roughness();
					}
					ctx.scene->setShapeMaterial(id, mt, rough);
					if (mat && mat->clearcoat() > 0.f)
						ctx.scene->setShapeCoat(id, mat->clearcoat(), mat->clearcoat_roughness(), 0.93f);
				}
				visShapes.push_back(id);
			}
		}

		// Spawn body instances from batched Newton-aligned ModelData
		if (const io::ModelData* m = s->model())
		{
			const uint32_t n = m->body_count();
			m_instances.reserve(n);
			for (uint32_t i = 0; i < n; ++i)
			{
				const int sid = (m->shape_index() && i < m->shape_index()->size()) ? m->shape_index()->Get(i) : 0;
				const int vis = (sid >= 0 && sid < int(visShapes.size())) ? visShapes[sid] : -1;
				Vec3 pos(0.f, 0.f, 0.f);
				Quat quat;
				if (m->body_q() && i < m->body_q()->size())
				{
					const auto* tf = m->body_q()->Get(i);
					pos = Vec3(tf->p().x(), tf->p().y(), tf->p().z());
					quat = Quat(tf->q().x(), tf->q().y(), tf->q().z(), tf->q().w());
				}
				Vec3 col(0.30f, 0.64f, 0.92f);
				if (m->shape_color() && i < m->shape_color()->size())
				{
					const auto* c = m->shape_color()->Get(i);
					col = Vec3(c->x(), c->y(), c->z());
				}
				Vec3 scl(1.f, 1.f, 1.f);
				if (m->shape_scale() && i < m->shape_scale()->size())
				{
					const auto* sc = m->shape_scale()->Get(i);
					scl = Vec3(sc->x(), sc->y(), sc->z());
				}
				const int inst = (vis >= 0) ? ctx.scene->addInstance(vis, pos, quat, col, scl) : -1;
				m_instances.push_back(inst);
			}
			ctx.bodyCount = int(n);
		}

		if (const io::CameraPreset* cam = s->camera())
		{
			const Vec3 tgt = cam->target() ? Vec3(cam->target()->x(), cam->target()->y(), cam->target()->z())
										   : Vec3(0.f, 1.8f, 0.f);
			ctx.scene->setCamera(tgt, cam->distance() > 0.f ? cam->distance() : 12.f, cam->yaw_deg(), cam->pitch_deg(),
								 cam->up_axis(), cam->near_plane(), cam->far_plane());
		}
		else
		{
			ctx.scene->setCamera(Vec3(0.f, 1.8f, 0.f), 12.f, 38.f, -24.f, s->up_axis());
		}

		applyFrame(ctx, 0);
		ctx.scene->commitTransforms();
	}

	void step(ExampleContext& ctx, float dt) override
	{
		const io::SceneFile* s = m_buf.root();
		if (!s) return;
		const int nFrames = s->states() ? int(s->states()->size()) : 0;
		if (nFrames <= 0)
		{
			updateStatus(ctx, -1, 0);
			return;
		}

		int frameIdx = ctx.params->getInt("Frame", 0);
		if (ctx.params->consumeChanged("Frame"))
		{
			m_frameFloat = float(frameIdx);
		}
		else if (nFrames > 1)
		{
			const float fps = (s->fps() > 1.f) ? s->fps() : 60.f;
			const float speed = ctx.params->getFloat("Playback Speed", 1.f);
			m_frameFloat += dt * fps * speed;
			if (ctx.params->getBool("Loop", true))
				m_frameFloat = std::fmod(m_frameFloat, float(nFrames));
			else
				m_frameFloat = std::min(m_frameFloat, float(nFrames - 1));
			frameIdx = std::clamp(int(m_frameFloat), 0, nFrames - 1);
			ctx.params->setInt("Frame", frameIdx);
		}

		applyFrame(ctx, frameIdx);
		ctx.scene->commitTransforms();
	}

	const char* helpText() const override
	{
		return "Physics-free .b4 FlatBuffers dump/replay viewer (Newton-aligned ModelData/StateFrame, mmap zero-copy).";
	}

private:
	void applyFrame(ExampleContext& ctx, int frameIdx)
	{
		const io::SceneFile* s = m_buf.root();
		if (!s || !s->states() || frameIdx < 0 || frameIdx >= int(s->states()->size()))
		{
			updateStatus(ctx, -1, 0);
			return;
		}
		const io::StateFrame* f = s->states()->Get(static_cast<flatbuffers::uoffset_t>(frameIdx));
		if (f->body_q())
		{
			const size_t n = std::min(m_instances.size(), size_t(f->body_q()->size()));
			for (size_t i = 0; i < n; ++i)
			{
				if (m_instances[i] < 0) continue;
				const auto* tf = f->body_q()->Get(static_cast<flatbuffers::uoffset_t>(i));
				ctx.scene->setTransform(m_instances[i], Vec3(tf->p().x(), tf->p().y(), tf->p().z()),
										Quat(tf->q().x(), tf->q().y(), tf->q().z(), tf->q().w()));
			}
		}

		const int nContacts = f->rigid_contact_point0() ? int(f->rigid_contact_point0()->size()) : 0;
		ctx.contactCount = nContacts;
		if (nContacts > 0 && ctx.params->getBool("Draw Contacts", true) && f->rigid_contact_normal())
		{
			const float scale = ctx.params->getFloat("Normal Length", 0.35f);
			const int stride = std::max(1, nContacts / 400);
			for (int i = 0; i < nContacts; i += stride)
			{
				const auto* cp = f->rigid_contact_point0()->Get(static_cast<flatbuffers::uoffset_t>(i));
				const auto* cn = f->rigid_contact_normal()->Get(static_cast<flatbuffers::uoffset_t>(i));
				const float d = (f->rigid_contact_depth() && i < int(f->rigid_contact_depth()->size()))
									? f->rigid_contact_depth()->Get(static_cast<flatbuffers::uoffset_t>(i))
									: 0.f;
				const float pen = std::clamp(-d * 25.f, 0.f, 1.f);
				const Vec3 col(0.2f + 0.8f * pen, 0.92f - 0.65f * pen, 0.15f);
				ctx.scene->drawLine(Vec3(cp->x(), cp->y(), cp->z()),
									Vec3(cp->x() + cn->x() * scale, cp->y() + cn->y() * scale,
										 cp->z() + cn->z() * scale),
									col, 2.5f);
			}
		}
		updateStatus(ctx, frameIdx, int(s->states()->size()));
	}

	void updateStatus(ExampleContext& ctx, int frameIdx, int totalFrames)
	{
		const io::SceneFile* s = m_buf.root();
		const size_t dnaKb = (s && s->schema_bfbs()) ? (s->schema_bfbs()->size() / 1024u) : 0u;
		char buf[220];
		if (totalFrames > 0 && frameIdx >= 0)
		{
			const double t = s->states()->Get(static_cast<flatbuffers::uoffset_t>(frameIdx))->sim_time();
			std::snprintf(buf, sizeof(buf), "ZERO-PHYSICS .b4 REPLAY (%s)\nframe %d/%d | t=%.2fs | DNA=%zuKB",
						  m_buf.isMapped() ? "mmap" : "mem", frameIdx + 1, totalFrames, t, dnaKb);
		}
		else
		{
			std::snprintf(buf, sizeof(buf), "ZERO-PHYSICS .b4 SNAPSHOT (%s)\n%zu bytes | DNA=%zuKB",
						  m_buf.isMapped() ? "mmap" : "mem", m_buf.size(), dnaKb);
		}
		ctx.statusText = buf;
	}

	std::string m_path;
	std::string m_err;
	io::SceneBuffer m_buf;
	std::vector<int> m_instances;
	float m_frameFloat = 0.f;
};

}  // namespace b4
