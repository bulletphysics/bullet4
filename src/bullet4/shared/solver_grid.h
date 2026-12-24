// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef B4_CUDA_SOLVER_GRID_H
#define B4_CUDA_SOLVER_GRID_H

#include "cuda_math.h"

// Uniform half-open cells on both sides of the origin. Subtracting one world
// unit before scaling negative positions creates a gap when cells are small:
// nearby contacts can then land two cells apart, share a colour, and race while
// writing the same body. Floor in cell coordinates keeps adjacent cells adjacent.
// Rendering and all contact/joint batchers must use this same conversion.
B4_CUDA_HD b4_cuInt4 b4_cuSolverGridCoordinates(b4_cuFloat4 p, float scale)
{
	b4_cuInt4 cell;
	cell.x = (int)floorf(p.x * scale);
	cell.y = (int)floorf(p.y * scale);
	cell.z = (int)floorf(p.z * scale);
	cell.w = 0;
	return cell;
}

B4_CUDA_HD b4_cuInt4 b4_cuSolverGridCell(b4_cuFloat4 p, float scale, b4_cuInt4 split)
{
	b4_cuInt4 cell = b4_cuSolverGridCoordinates(p, scale);
	cell.x &= split.x - 1;
	cell.y &= split.y - 1;
	cell.z &= split.z - 1;
	cell.w = cell.x + cell.y * split.x + cell.z * split.x * split.y;
	return cell;
}

#endif
