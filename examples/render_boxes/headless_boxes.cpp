// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Build and step the same box world as render_boxes without a window.
#include "BoxWorld.h"

int main()
{
	try
	{
		Options options;
		options.x = options.y = options.z = 4;
		options.headless = true;
		options.cell = 5.f;
		boxes::World world(options);
		for (int i = 0; i < 60; ++i)
			world.advance();
		world.synchronize();
		world.report();
		return 0;
	}
	catch (const std::exception& error)
	{
		std::fprintf(stderr, "headless_boxes: %s\n", error.what());
		return 1;
	}
}
