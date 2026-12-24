// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// What the game looks like, drawn with the browser's own renderers (OpenGL 3 or the path tracer): the hill and everything
// on it, the duck, bunnies, presents, tracks, powder, snowfall, confetti, the sky and the camera that follows.
// The meshes, sizes, colours and the camera are those of scene.js; light and shadows are the renderer's.
#pragma once

#include "../../b4_example.h"
#include "ski_sim.h"

#include <array>
#include <functional>
#include <vector>

namespace b4
{
struct ModelBundle;

namespace ski
{
using Vec = std::array<double, 3>;

std::function<double()> randomFrom(uint32_t seed);  // scene.js's own random numbers: 0..1

struct Camera
{
	Vec eye{}, into{}, up{{0, 0, 1}}, look{};
	double fov = 44;
};

class Scene
{
public:
	Scene(ExampleScene& scene, const ModelBundle& models);
	void newHill(const Hill& hill);
	void sameHill(const Hill& hill) { m_hill = hill, clear(); }
	void clear();  // tracks, powder and the camera
	void puff(const Vec& at, const Vec& v, double n, double spread = 0.35, double wide = 0.03);
	void ride(const float* links, double turn, int phase);  // after every simulated step
	Camera follow(const float* links, double turn, int phase, double dt, double distance, double side, double height);

	struct Picture
	{
		const float* links = nullptr;
		Camera camera;
		double time = 0;
		const int* pack = nullptr;
		const float* ball = nullptr;  // null: none in the air
		double storm = 0;             // 0..1
		double cheer = -1;            // seconds since the finish; < 0: not there yet
		int width = 1280, height = 720;
		bool traced = false;
	};
	void draw(const Picture& picture);

private:
	struct Part  // the triangles of one colour (and link)
	{
		int shape = -1, link = 0;
		Vec3 color;
	};
	struct Pool  // so many copies of a mesh; those that are not needed wait out of sight
	{
		std::vector<Part> parts;
		std::vector<int> ids;  // parts.size() for each copy
		size_t used = 0;
	};
	struct Pine
	{
		double x, y, z;
		Vec3 tint;
	};
	std::vector<Part> split(const ModelBundle& models, const char* mesh, bool byLink = false);
	void want(Pool& pool, size_t copies);
	void place(Pool& pool, size_t k, const Vec& at, double yaw, const Vec& size, Vec3 tint);
	void hide(int id);
	void hideRest(Pool& pool);
	void snowTextures();
	void snowTile(int i, int shape);
	void rampMesh(int cell, int shape);
	void rampIndices();
	void skyAndMountains();
	void paintSky(double storm);
	void track(double x, double y, double dx, double dy);
	double overSnow(const Vec& eye, const Vec& look, double least = 0.13) const;
	void light(const Picture& p);

	ExampleScene& m_scene;
	Hill m_hill;
	std::function<double()> m_random = randomFrom(0);

	// the hill
	std::vector<double> m_side;  // the snow's columns: how far from the middle line
	std::vector<int> m_snowIndex, m_rampIndex;
	std::vector<double> m_rampSide;
	std::vector<double> m_along;
	struct Tile
	{
		int shape, id, texture;
		double x;
	};
	std::vector<Tile> m_tiles, m_ramps;
	std::vector<int> m_snowTextures;
	Pool m_pine, m_stone, m_box;
	std::vector<Pine> m_pines;
	std::vector<int> m_bunnies;
	struct Gift
	{
		int i;
		double x, y, z;
	};
	std::vector<Gift> m_gifts;

	// what moves
	std::vector<Part> m_duckParts;
	std::vector<int> m_duck;
	Pool m_bunny, m_gift, m_ball;
	std::vector<int> m_trackIds, m_flakeIds, m_fallIds, m_paperIds;
	struct Flake
	{
		Vec at{}, v{};
		double age = 9;
		bool on = false;
	};
	std::vector<Flake> m_flakes;
	struct Falling
	{
		Vec at, v;
	};
	std::vector<Falling> m_fall;
	std::vector<Vec> m_paper;
	int m_flakeNext = 0, m_trackNext = 0, m_up = 0;
	bool m_hasTrack[2] = {}, m_hasBefore = false, m_cheering = false;
	Vec m_trackLast[2] = {}, m_before{}, m_v{};

	// the sky and far away
	int m_sky = -1, m_far = -1, m_farTraced = -1, m_skyTexture = -1, m_farTexture = -1;
	struct Face
	{
		Vec normal;
		double high;
	};
	std::vector<Face> m_faces;
	double m_painted = -1;
	int m_litFor = -1;

	// the camera
	struct Chase
	{
		bool on = false;
		Vec look{};
		double yaw = 0, bank = 0, fov = 44, lift = 0, rise = 0, side = 0;
	} m_chase;
};

}  // namespace ski
}  // namespace b4
