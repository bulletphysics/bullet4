// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef B4_CONVEX_HULL_UTILS_CUDA_H
#define B4_CONVEX_HULL_UTILS_CUDA_H

// Host-side preparation shared by the CUDA narrowphase and Python's mesh helper.
#include "bullet4/collision/narrow_phase/convex_utility.h"
#include "bullet4/common/status.h"
#include <cmath>

inline bool b4_BuildConvexHullCUDA(b4_ConvexUtility& hull, const float* vertices,
	int strideInBytes, int numVertices, const float* scaling)
{
	if (!vertices || !scaling || numVertices < 3 || strideInBytes < 3 * int(sizeof(float)) ||
		strideInBytes % sizeof(float))
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "a convex hull needs at least three xyz vertices");
		return false;
	}
	b4_AlignedObjectArray<b4_Vector3> points;
	for (int i = 0; i < numVertices; ++i)
	{
		const float* v = vertices + i * (strideInBytes / sizeof(float));
		b4_Vector3 p = b4_MakeVector3(v[0] * scaling[0], v[1] * scaling[1], v[2] * scaling[2]);
		for (int j = 0; j < 3; ++j)
			if (!std::isfinite(p[j]))
			{
				b4_ReportError(B4_ERR_INVALID_ARG, "convex hull vertices and scaling must be finite");
				return false;
			}
		points.push_back(p);
	}

	// Reject points and collinear lines before the hull utility normalizes edges.
	// Work in doubles relative to the first point to avoid overflow and to make
	// the tolerance independent of the input's units. Coplanar 2D polygons (e.g.
	// flat boxes, triangles, flat meshes made dynamic) are thickened symmetrically
	// along their plane normal by a small margin so they form a valid thin prism.
	double edge[3] = {}, normal[3] = {}, maxLength2 = 0, maxArea2 = 0, maxVolume = 0;
	for (int i = 1; i < numVertices; ++i)
	{
		double d[3], length2 = 0;
		for (int j = 0; j < 3; ++j) { d[j] = double(points[i][j]) - points[0][j]; length2 += d[j] * d[j]; }
		if (length2 > maxLength2) { maxLength2 = length2; for (int j = 0; j < 3; ++j) edge[j] = d[j]; }
	}
	for (int i = 1; i < numVertices; ++i)
	{
		double d[3], cross[3], area2 = 0;
		for (int j = 0; j < 3; ++j) d[j] = double(points[i][j]) - points[0][j];
		for (int j = 0; j < 3; ++j) { cross[j] = edge[(j+1)%3]*d[(j+2)%3] - edge[(j+2)%3]*d[(j+1)%3]; area2 += cross[j]*cross[j]; }
		if (area2 > maxArea2) { maxArea2 = area2; for (int j = 0; j < 3; ++j) normal[j] = cross[j]; }
	}
	for (int i = 1; i < numVertices; ++i)
	{
		double volume = 0;
		for (int j = 0; j < 3; ++j) volume += normal[j] * (double(points[i][j]) - points[0][j]);
		maxVolume = b4_Max(maxVolume, std::abs(volume));
	}
	if (maxLength2 == 0 || maxArea2 == 0)
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "convex hull vertices must span at least a 2D area");
		return false;
	}
	if (maxVolume <= 1e-7 * std::sqrt(maxArea2 * maxLength2))
	{
		const double invNorm = 1.0 / std::sqrt(maxArea2);
		const double halfThick = b4_Max(1e-3, 1e-4 * std::sqrt(maxLength2));
		const b4_Vector3 offset = b4_MakeVector3(float(normal[0] * invNorm * halfThick),
												 float(normal[1] * invNorm * halfThick),
												 float(normal[2] * invNorm * halfThick));
		const int origCount = points.size();
		points.reserve(origCount * 2);
		for (int i = 0; i < origCount; ++i)
		{
			const b4_Vector3 p = points[i];
			points[i] = p + offset;
			points.push_back(p - offset);
		}
	}
	if (!hull.initializePolyhedralFeatures(&points[0], points.size(), true) ||
		hull.m_vertices.size() < 4 || hull.m_faces.size() < 4)
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "could not construct a 3D convex hull");
		return false;
	}
	return true;
}

#endif
