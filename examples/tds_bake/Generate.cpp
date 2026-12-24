// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Keep CppAD's large template instantiations out of the command-line frontend.
#include "bake/world_codegen.hpp"

void generateWorld(const std::string& world, const std::string& directory, int segmentKB)
{
	auto spec = tds::WorldSpec::from_json(world);
	if (spec.bodies.empty() || !(spec.dt>0) || spec.substeps<1)
		throw std::invalid_argument("a world needs bodies, a positive timestep and at least one substep");
	tds::KernelCodegen::Options options;
	options.max_segment_kb = segmentKB;
	tds::generate_world_kernels(spec,directory,options);
}
