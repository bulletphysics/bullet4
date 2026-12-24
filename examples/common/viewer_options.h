// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <charconv>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>

struct Argument
{
	const std::string& arg;
	int& i;
	int argc;
	char** argv;

	std::string next() const
	{
		if (++i >= argc) throw std::invalid_argument("missing value for " + arg);
		return argv[i];
	}
	int integer(const std::string& value, int minimum = 1) const
	{
		int n;
		auto end = value.data() + value.size();
		auto result = std::from_chars(value.data(), end, n);
		if (result.ec != std::errc() || result.ptr != end || n < minimum)
			throw std::invalid_argument("invalid integer for " + arg + " (minimum " + std::to_string(minimum) + ")");
		return n;
	}
	float number(bool positive = true) const
	{
		const auto value = next();
		char* end;
		float f = std::strtof(value.c_str(), &end);
		if (value.empty() || *end || !std::isfinite(f) || (positive && f <= 0))
			throw std::invalid_argument("invalid number for " + arg);
		return f;
	}
};

struct ViewerOptions
{
	int width = 1024, height = 768, steps = -1, captureEvery = 1, videoFrames = 600;
	float fps = 60, traceScale = 1;
	bool vsync = false, pathTracer = false, profile = false, tables = false;
	std::string screenshot, capture, video;

	bool parse(const Argument& a)
	{
		const auto& arg = a.arg;
		if (arg == "--profile") profile = true;
		else if (arg == "--profile-tables") profile = tables = true;
		else if (arg == "--screen-width" || arg == "--width") width = a.integer(a.next());
		else if (arg == "--screen-height" || arg == "--height") height = a.integer(a.next());
		else if (arg == "--vsync" || arg == "--no-vsync") vsync = arg == "--vsync";
		else if (arg == "--screenshot") screenshot = a.next();
		else if (arg == "--capture") { capture = a.next(); captureEvery = a.integer(a.next()); }
		else if (arg == "--video") video = a.next();
		else if (arg == "--video-frames") videoFrames = a.integer(a.next());
		else if (arg == "--pathtracer-scale") traceScale = a.number();
		else if (arg == "--viewer")
		{
			const auto value = a.next();
			if (value != "tiny" && value != "pathtracer")
				throw std::invalid_argument("expected --viewer tiny or pathtracer");
			pathTracer = value == "pathtracer";
		}
		else return false;
		return true;
	}

	void limitFrames(bool headless, int screenshotFrame)
	{
		if (headless && (!screenshot.empty() || !capture.empty() || !video.empty()))
			throw std::invalid_argument("frame capture requires a viewer");
		if (steps < 0 && headless) steps = 240;
		if (steps < 0 && !screenshot.empty()) steps = screenshotFrame;
		if (!video.empty() && (steps < 0 || steps > videoFrames)) steps = videoFrames;
	}
};
