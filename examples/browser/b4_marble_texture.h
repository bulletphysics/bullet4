// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Shared procedural Microduck light-blue marble floor texture generator (Native OpenGL3 + WebAssembly/WebGL2).
// Exact port of metamorphysics.ai/microduck: 8x8 checks in #ADC7EF and #DEF6FF with tiling noise & #3975B6 veins.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace b4
{
namespace detail
{
inline std::vector<float> generateMarbleTilingNoise(int size, uint32_t& rngState, float falloff)
{
	auto nextRand = [&]() -> float {
		rngState += 0x6d2b79f5u;
		uint32_t t = rngState;
		t = (t ^ (t >> 15)) * (t | 1u);
		t ^= t + ((t ^ (t >> 7)) * (t | 61u));
		return float(t ^ (t >> 14)) / 4294967296.f;
	};
	std::vector<float> out(size_t(size) * size_t(size), 0.f);
	float amp = 1.f;
	for (int cells = 2; cells <= 128 && cells <= size; cells *= 2, amp *= falloff)
	{
		std::vector<float> lat(size_t(cells) * size_t(cells));
		for (float& v : lat) v = nextRand() * 2.f - 1.f;
		const float step = float(cells) / float(size);
		for (int y = 0; y < size; ++y)
		{
			const float fy = float(y) * step;
			const int y0 = int(fy) % cells;
			const float ty = fy - std::floor(fy);
			const float sy = ty * ty * (3.f - 2.f * ty);
			const int r0 = y0 * cells;
			const int r1 = ((y0 + 1) % cells) * cells;
			for (int x = 0; x < size; ++x)
			{
				const float fx = float(x) * step;
				const int x0 = int(fx) % cells;
				const float tx = fx - std::floor(fx);
				const float sx = tx * tx * (3.f - 2.f * tx);
				const int x1 = (x0 + 1) % cells;
				const float a = lat[r0 + x0] + (lat[r0 + x1] - lat[r0 + x0]) * sx;
				const float b = lat[r1 + x0] + (lat[r1 + x1] - lat[r1 + x0]) * sx;
				out[size_t(y) * size + x] += amp * (a + (b - a) * sy);
			}
		}
	}
	double sumSq = 0.0;
	for (float v : out) sumSq += double(v) * double(v);
	const float invStd = (sumSq > 1e-12) ? float(1.0 / std::sqrt(sumSq / double(out.size()))) : 1.f;
	for (float& v : out) v *= invStd;
	return out;
}
}  // namespace detail

inline std::vector<unsigned char> generateMarbleTextureRGB(int size = 512, uint32_t seed = 42u)
{
	uint32_t st = seed;
	const auto layers = detail::generateMarbleTilingNoise(size, st, 0.55f);
	const auto grain = detail::generateMarbleTilingNoise(size, st, 0.70f);
	std::vector<unsigned char> rgb(size_t(size) * size_t(size) * 3u);
	const int check = std::max(1, size / 8);
	// Exact original Microduck marble palette: PyBullet blue (#ADC7EF), ice blue (#DEF6FF), mineral vein (#3975B6)
	constexpr float kBlue[3] = {173.f, 199.f, 239.f};  // #ADC7EF
	constexpr float kIce[3] = {222.f, 246.f, 255.f};   // #DEF6FF
	constexpr float kVein[3] = {57.f, 117.f, 182.f};   // #3975B6
	constexpr float kTwoPi = 6.2831853071795864769f;
	for (int y = 0; y < size; ++y)
	{
		const float v = float(y) / float(size);
		for (int x = 0; x < size; ++x)
		{
			const size_t i = size_t(y) * size + x;
			const float u = float(x) / float(size);
			const float L = layers[i];
			const float G = grain[i];
			const bool blue = (((x / check) + (y / check)) & 1) == 0;
			const float* base = blue ? kBlue : kIce;
			const float band = std::sin(kTwoPi * (3.f * u + v) + 2.5f * L + 0.48f * G);
			const float seam = std::sin(kTwoPi * (u - 4.f * v) + 2.3f * L - 0.65f * G);
			const float density = 0.34f * std::exp(-8.f * std::fabs(band)) + 0.16f * std::exp(-17.f * std::fabs(seam));
			const float glow = 36.f * std::exp(-19.f * std::fabs(band - 0.22f));
			for (int c = 0; c < 3; ++c)
			{
				float s = base[c] + 8.f * L + 4.f * G;
				s += (kVein[c] - s) * density + glow;
				rgb[3u * i + c] = static_cast<unsigned char>(std::clamp(int(std::lround(s)), 0, 255));
			}
		}
	}
	return rgb;
}

}  // namespace b4
