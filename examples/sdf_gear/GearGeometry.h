// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace gears
{
constexpr double pi = 3.14159265358979323846;
constexpr double pitch = 1.38, depth = 2., height = 3*pitch;
constexpr float shaftRadius = .09f, radius = .50042f*1.5f;
constexpr int teeth = 20;
using Point = std::array<float, 2>;

// CMake extracts the repository's gear.npz. Its arrays are little-endian,
// contiguous NPY v1.0. Reject different layouts before using the asset.
template <typename T>
std::vector<T> readArray(const char* name, const char* shape, size_t count)
{
	static_assert(sizeof(T) == 4);
	const std::string file = std::string(GEAR_ASSET_DIR) + "/" + name + ".npy";
	std::ifstream input(file, std::ios::binary);
	unsigned char prefix[10];
	if (!input.read(reinterpret_cast<char*>(prefix), sizeof(prefix)) ||
		std::string(reinterpret_cast<char*>(prefix), 8) != std::string("\x93NUMPY\1\0", 8))
		throw std::runtime_error("missing or invalid gear array: " + file);
	std::string header(prefix[8] + 256*prefix[9], '\0');
	const uint32_t endian = 1;
	const std::string dtype = std::is_same_v<T, float> ? "<f4" : "<u4";
	if (!input.read(header.data(), header.size()) || *reinterpret_cast<const unsigned char*>(&endian) != 1 ||
		header.find("'descr': '" + dtype + "'") == std::string::npos ||
		header.find("'fortran_order': False") == std::string::npos ||
		header.find(std::string("'shape': ") + shape) == std::string::npos)
		throw std::runtime_error("unexpected gear array layout: " + file);
	std::vector<T> data(count);
	if (!input.read(reinterpret_cast<char*>(data.data()), count*sizeof(T)) || input.peek() != EOF)
		throw std::runtime_error("wrong gear array length: " + file);
	return data;
}

struct Mesh
{
	std::vector<float> vertices; // TinyOpenGL3App: xyz, w, normal xyz, uv
	std::vector<int> indices;

	void append(const Mesh& other, float z)
	{
		const int base = int(vertices.size()/9);
		for (int i : other.indices) indices.push_back(base + i);
		vertices.insert(vertices.end(), other.vertices.begin(), other.vertices.end());
		for (size_t i = 9*base+2; i < vertices.size(); i += 9) vertices[i] += z;
	}

	void cylinder(float z0, float z1)
	{
		constexpr int sides = 16;
		auto face = [&](Point a, float az, Point b, float bz, Point c, float cz, float nx, float ny, float nz) {
			const int i = int(vertices.size()/9);
			vertices.insert(vertices.end(), {a[0],a[1],az,1,nx,ny,nz,0,0,
				b[0],b[1],bz,1,nx,ny,nz,0,0, c[0],c[1],cz,1,nx,ny,nz,0,0});
			indices.insert(indices.end(), {i,i+1,i+2});
		};
		auto point = [](double angle) -> Point {
			return {float(shaftRadius*std::cos(angle)), float(shaftRadius*std::sin(angle))};
		};
		for (int i = 0; i < sides; ++i)
		{
			const auto a = point(2*pi*i/sides), b = point(2*pi*(i+1)/sides);
			const double mid = 2*pi*(i+.5)/sides;
			const float x = std::cos(mid), y = std::sin(mid);
			face(a,z0, b,z0, b,z1, x,y,0);
			face(a,z0, b,z1, a,z1, x,y,0);
			face({},z1, a,z1, b,z1, 0,0,1);
			face({},z0, b,z0, a,z0, 0,0,-1);
		}
	}
};

struct Geometry
{
	Mesh gear;
	std::vector<Point> outline;
	std::vector<float> grid, seeds;
	int dims[3] = {107,107,25};
	float origin[3], spacing[3], half[3] = {};
	float mass, inertia[3];

	Geometry()
	{
		constexpr float s = 1.5f;
		auto v = readArray<float>("vertices", "(522, 3)", 522*3);
		auto n = readArray<float>("normals", "(522, 3)", 522*3);
		auto indices = readArray<uint32_t>("indices", "(1200,)", 1200);
		for (auto index : indices)
		{
			if (index >= v.size()/3) throw std::runtime_error("gear vertex index out of bounds");
			gear.indices.push_back(int(index));
		}
		// Rotate the original asset into the XY plane: (x,y,z) -> (x,-z,y).
		for (size_t i = 0; i < v.size(); i += 3)
		{
			const float x = s*v[i], y = -s*v[i+2], z = s*v[i+1];
			gear.vertices.insert(gear.vertices.end(), {x,y,z,1,n[i],-n[i+2],n[i+1],0,0});
			half[0] = std::max(half[0], std::abs(x));
			half[1] = std::max(half[1], std::abs(y));
			half[2] = std::max(half[2], std::abs(z));
			if (std::hypot(x,y) > .3f*s) outline.push_back({x,y});
		}
		std::sort(outline.begin(), outline.end());
		outline.erase(std::unique(outline.begin(), outline.end()), outline.end());
		std::sort(outline.begin(), outline.end(), [](Point a, Point b) {
			return std::atan2(a[1],a[0]) < std::atan2(b[1],b[0]);
		});

		seeds = readArray<float>("seeds", "(148, 3)", 148*3);
		for (size_t i = 0; i < seeds.size(); i += 3)
		{
			std::swap(seeds[i+1], seeds[i+2]);
			seeds[i] *= s;
			seeds[i+1] *= -s;
			seeds[i+2] *= s;
		}
		auto values = readArray<float>("values", "(107, 25, 107)", 107*25*107);
		grid.reserve(values.size());
		for (int x = 0; x < dims[0]; ++x)
			for (int y = dims[1]-1; y >= 0; --y)
				for (int z = 0; z < dims[2]; ++z)
					grid.push_back(s*values[(x*dims[2]+z)*dims[1]+y]);
		auto base = readArray<float>("origin", "(3,)", 3);
		double delta = readArray<float>("spacing", "()", 1)[0];
		origin[0] = s*base[0];
		origin[1] = -s*(base[2] + (dims[1]-1)*delta);
		origin[2] = s*base[1];
		for (auto& d : spacing) d = s*delta;
		mass = readArray<float>("volume", "()", 1)[0]*(s*s*s);
		auto tensor = readArray<float>("inertia", "(3, 3)", 9);
		const int diagonal[] = {0,8,4};
		for (int i = 0; i < 3; ++i) inertia[i] = tensor[diagonal[i]]*(s*s*s*s*s);
	}

	bool contains(float x, float y) const
	{
		bool inside = false;
		Point a = outline.back();
		for (auto b : outline)
		{
			if ((a[1] > y) != (b[1] > y) && x < a[0] + (y-a[1])*(b[0]-a[0])/(b[1]-a[1]))
				inside = !inside;
			a = b;
		}
		return inside;
	}

	// This asset has five outline vertices per tooth. The root polygon is
	// the hub. Split each flared tooth along the chord between its shoulders.
	std::vector<std::vector<Point>> pieces() const
	{
		auto distance = [](Point p) { return std::hypot(p[0],p[1]); };
		auto root = std::min_element(outline.begin(), outline.end(), [&](Point a, Point b) {
			return distance(a) < distance(b);
		});
		if (outline.size() != 5*teeth) throw std::runtime_error("unexpected gear outline");
		std::vector<std::vector<Point>> result(1);
		for (int t = 0; t < teeth; ++t)
		{
			auto point = [&](int i) { return outline[(root-outline.begin() + 5*t + i) % outline.size()]; };
			result[0].push_back(point(0));
			result.push_back({point(1),point(2),point(3),point(4)});
			result.push_back({point(4),point(5),point(0),point(1)});
		}
		return result;
	}
};
} // namespace gears
