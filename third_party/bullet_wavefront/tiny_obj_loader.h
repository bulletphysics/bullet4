//
// Copyright 2012-2013, Syoyo Fujita.
//
// Licensed under 2-clause BSD liecense.
//
// Geometry-only adaptation for Metamorphysics. See README.md and LICENSE.txt.
#pragma once

#include <istream>
#include <vector>

namespace bt_tinyobj
{
struct mesh_t
{
    std::vector<float> vertices;  // 'v'(xyz), in file order
    std::vector<int> indices;     // Zero-based triangles
};

mesh_t LoadObj(std::istream& input);
}  // namespace bt_tinyobj
