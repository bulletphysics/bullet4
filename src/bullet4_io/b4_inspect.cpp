// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Zero-physics CLI inspector for Bullet 4 .b4 FlatBuffers scene & replay dump files.
#include "b4_scene_io.h"

#include <cstdlib>
#include <iostream>
#include <string>

int main(int argc, char** argv)
{
	if (argc < 2)
	{
		std::cerr << "Usage: b4_inspect <scene.b4> [--dna] [--body N] [--frame F]\n";
		return 1;
	}
	std::string path;
	bool dumpDna = false;
	int bodyIdx = -1;
	int frameIdx = -1;
	for (int i = 1; i < argc; ++i)
	{
		std::string arg = argv[i];
		if (arg == "--dna")
			dumpDna = true;
		else if (arg == "--body" && i + 1 < argc)
			bodyIdx = std::atoi(argv[++i]);
		else if (arg == "--frame" && i + 1 < argc)
			frameIdx = std::atoi(argv[++i]);
		else if (path.empty())
			path = arg;
	}
	if (path.empty())
	{
		std::cerr << "Missing input .b4 file path.\n";
		return 1;
	}

	b4::io::SceneBuffer buf;
	std::string err;
	if (!buf.loadFromFile(path, &err))
	{
		std::cerr << "Error: " << err << "\n";
		return 1;
	}
	b4::io::inspectScene(buf, std::cout, dumpDna, bodyIdx, frameIdx);
	return 0;
}
