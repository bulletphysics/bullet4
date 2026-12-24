// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "bullet4/geometry/mass_properties.h"

#include "bullet4/common/array.h"
#include "bullet4/geometry/convex_hull_computer.h"

#include <math.h>

namespace
{
const double kPi = 3.14159265358979323846;

void clear(b4_MassProperties& m)
{
	m = b4_MassProperties();
}

//	Rotation matrix of a unit quaternion (x, y, z, w), row-major.
void rotationMatrix(const float q[4], double r[9])
{
	const double x = q[0], y = q[1], z = q[2], w = q[3];
	const double n = x * x + y * y + z * z + w * w;
	const double s = n > 0.0 ? 2.0 / n : 0.0;
	r[0] = 1.0 - s * (y * y + z * z);
	r[1] = s * (x * y - w * z);
	r[2] = s * (x * z + w * y);
	r[3] = s * (x * y + w * z);
	r[4] = 1.0 - s * (x * x + z * z);
	r[5] = s * (y * z - w * x);
	r[6] = s * (x * z - w * y);
	r[7] = s * (y * z + w * x);
	r[8] = 1.0 - s * (x * x + y * y);
}
}  // namespace

void b4_ComputeSphereMass(float radius, float density, b4_MassProperties& out)
{
	clear(out);
	const double r = radius;
	out.mass = (float)(density * 4.0 / 3.0 * kPi * r * r * r);
	const float i = (float)(0.4 * out.mass * r * r);
	out.inertia[0] = out.inertia[4] = out.inertia[8] = i;
}

void b4_ComputeCapsuleMass(float radius, float halfHeight, float density, b4_MassProperties& out)
{
	clear(out);
	//	a cylinder of height h on z and two hemispheres, whose centroids sit 3r/8 beyond its ends
	const double r = radius, h = 2.0 * halfHeight;
	const double mc = density * kPi * r * r * h;
	const double ms = density * 4.0 / 3.0 * kPi * r * r * r;
	out.mass = (float)(mc + ms);
	const double izz = 0.5 * mc * r * r + 0.4 * ms * r * r;
	const double ixx = mc * (0.25 * r * r + h * h / 12.0) + ms * (0.4 * r * r + 0.25 * h * h + 0.375 * h * r);
	out.inertia[0] = out.inertia[4] = (float)ixx;
	out.inertia[8] = (float)izz;
}

bool b4_ComputePolyhedronMass(const float* vertices, int vertexStride, int numVertices, const int* faceStart,
							  const int* faceIndices, int numFaces, const float* faceNormals, int normalStride,
							  float density, b4_MassProperties& out)
{
	clear(out);
	if (!vertices || numVertices < 4 || numFaces < 4 || !faceStart || !faceIndices)
		return false;
	//	about the vertices' mean, for precision away from the origin
	double ref[3] = {0.0, 0.0, 0.0};
	for (int i = 0; i < numVertices; i++)
		for (int k = 0; k < 3; k++)
			ref[k] += vertices[i * vertexStride + k];
	for (int k = 0; k < 3; k++)
		ref[k] /= numVertices;

	double volume = 0.0, first[3] = {0.0, 0.0, 0.0}, second[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
	for (int f = 0; f < numFaces; f++)
	{
		const int begin = faceStart[f], count = faceStart[f + 1] - begin;
		if (count < 3)
			continue;
		double a[3];
		for (int k = 0; k < 3; k++)
			a[k] = vertices[faceIndices[begin] * vertexStride + k] - ref[k];
		for (int j = 1; j + 1 < count; j++)
		{
			double b[3], c[3];
			for (int k = 0; k < 3; k++)
			{
				b[k] = vertices[faceIndices[begin + j] * vertexStride + k] - ref[k];
				c[k] = vertices[faceIndices[begin + j + 1] * vertexStride + k] - ref[k];
			}
			if (faceNormals)
			{
				//	wound to agree with the face's outward normal
				const double e1[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]};
				const double e2[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
				const double n[3] = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2],
									 e1[0] * e2[1] - e1[1] * e2[0]};
				const float* fn = faceNormals + f * normalStride;
				if (n[0] * fn[0] + n[1] * fn[1] + n[2] * fn[2] < 0.0)
					for (int k = 0; k < 3; k++)
					{
						const double t = b[k];
						b[k] = c[k];
						c[k] = t;
					}
			}
			//	the tetrahedron (ref, a, b, c): det / 6 its signed volume
			const double det = a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) +
							   a[2] * (b[0] * c[1] - b[1] * c[0]);
			volume += det / 6.0;
			const double sum[3] = {a[0] + b[0] + c[0], a[1] + b[1] + c[1], a[2] + b[2] + c[2]};
			for (int k = 0; k < 3; k++)
				first[k] += det / 24.0 * sum[k];
			//	its second moment: det / 120 (a a^T + b b^T + c c^T + s s^T)
			for (int r = 0; r < 3; r++)
				for (int q = 0; q < 3; q++)
					second[3 * r + q] += det / 120.0 * (a[r] * a[q] + b[r] * b[q] + c[r] * c[q] + sum[r] * sum[q]);
		}
	}
	if (volume < 0.0)  //	wound inward throughout
	{
		volume = -volume;
		for (int k = 0; k < 3; k++)
			first[k] = -first[k];
		for (int k = 0; k < 9; k++)
			second[k] = -second[k];
	}
	if (!(volume > 0.0))
		return false;
	const double c[3] = {first[0] / volume, first[1] / volume, first[2] / volume};
	//	second moment about the centroid, then inertia = trace(C) I - C, all at the density
	double cc[9];
	for (int r = 0; r < 3; r++)
		for (int q = 0; q < 3; q++)
			cc[3 * r + q] = second[3 * r + q] - volume * c[r] * c[q];
	const double trace = cc[0] + cc[4] + cc[8];
	out.mass = (float)(density * volume);
	for (int k = 0; k < 3; k++)
		out.center[k] = (float)(c[k] + ref[k]);
	for (int r = 0; r < 3; r++)
		for (int q = 0; q < 3; q++)
			out.inertia[3 * r + q] = (float)(density * ((r == q ? trace : 0.0) - cc[3 * r + q]));
	return true;
}

void b4_TransformMass(const b4_MassProperties& in, const float position[3], const float orientation[4],
					  b4_MassProperties& out)
{
	double r[9];
	rotationMatrix(orientation, r);
	b4_MassProperties m;
	m.mass = in.mass;
	for (int i = 0; i < 3; i++)
		m.center[i] = (float)(r[3 * i] * in.center[0] + r[3 * i + 1] * in.center[1] + r[3 * i + 2] * in.center[2] +
							  position[i]);
	//	R I R^T
	double ri[9];
	for (int i = 0; i < 3; i++)
		for (int j = 0; j < 3; j++)
			ri[3 * i + j] = r[3 * i] * in.inertia[j] + r[3 * i + 1] * in.inertia[3 + j] + r[3 * i + 2] * in.inertia[6 + j];
	for (int i = 0; i < 3; i++)
		for (int j = 0; j < 3; j++)
			m.inertia[3 * i + j] = (float)(ri[3 * i] * r[3 * j] + ri[3 * i + 1] * r[3 * j + 1] + ri[3 * i + 2] * r[3 * j + 2]);
	out = m;
}

void b4_InertiaAboutPoint(const b4_MassProperties& m, const float point[3], float inertia[9])
{
	const double d[3] = {(double)m.center[0] - point[0], (double)m.center[1] - point[1], (double)m.center[2] - point[2]};
	const double d2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
	for (int i = 0; i < 3; i++)
		for (int j = 0; j < 3; j++)
			inertia[3 * i + j] = (float)(m.inertia[3 * i + j] + m.mass * ((i == j ? d2 : 0.0) - d[i] * d[j]));
}

void b4_AddMass(const b4_MassProperties& a, const b4_MassProperties& b, b4_MassProperties& out)
{
	b4_MassProperties m;
	m.mass = a.mass + b.mass;
	if (!(m.mass > 0.f))
	{
		out = m;
		return;
	}
	for (int k = 0; k < 3; k++)
		m.center[k] = (float)(((double)a.mass * a.center[k] + (double)b.mass * b.center[k]) / m.mass);
	float ia[9], ib[9];
	b4_InertiaAboutPoint(a, m.center, ia);
	b4_InertiaAboutPoint(b, m.center, ib);
	for (int k = 0; k < 9; k++)
		m.inertia[k] = ia[k] + ib[k];
	out = m;
}

void b4_ScaleMass(b4_MassProperties& m, float mass)
{
	if (!(m.mass > 0.f))
		return;
	const float s = mass / m.mass;
	m.mass = mass;
	for (int k = 0; k < 9; k++)
		m.inertia[k] *= s;
}

bool b4_ComputeConvexHullMass(const float* points, int strideFloats, int numPoints, float density,
							  b4_MassProperties& out, float* surfaceArea)
{
	clear(out);
	if (surfaceArea)
		*surfaceArea = 0.f;
	if (!points || numPoints < 4)
		return false;
	b4_ConvexHullComputer hull;
	hull.compute(points, (int)(strideFloats * sizeof(float)), numPoints, 0.f, 0.f);
	const int nv = hull.vertices.size(), nf = hull.faces.size();
	if (nv < 4 || nf < 4)
		return false;
	b4_Array<int> faceStart, faceIndices;
	double area = 0.0;
	for (int f = 0; f < nf; f++)
	{
		faceStart.push_back((int)faceIndices.size());
		const b4_ConvexHullComputer::Edge* first = &hull.edges[hull.faces[f]];
		const b4_ConvexHullComputer::Edge* e = first;
		double n[3] = {0.0, 0.0, 0.0};
		do
		{
			const int src = e->getSourceVertex(), dst = e->getTargetVertex();
			faceIndices.push_back(src);
			const b4_Vector3& a = hull.vertices[src];
			const b4_Vector3& b = hull.vertices[dst];
			n[0] += (double)a.y * b.z - (double)a.z * b.y;
			n[1] += (double)a.z * b.x - (double)a.x * b.z;
			n[2] += (double)a.x * b.y - (double)a.y * b.x;
			e = e->getNextEdgeOfFace();
		} while (e != first);
		area += 0.5 * sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
	}
	faceStart.push_back((int)faceIndices.size());
	if (surfaceArea)
		*surfaceArea = (float)area;
	//	(the faces are counter-clockwise from outside; a wrong guess is fixed by the volume's sign)
	return b4_ComputePolyhedronMass(&hull.vertices[0].x, 4, nv, faceStart.data(), faceIndices.data(), nf, nullptr, 0,
									density, out);
}
