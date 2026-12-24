// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "bullet4/extras/debug/debug_draw_data.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

namespace
{
struct V3
{
	float x, y, z;
};

V3 v3(float x, float y, float z)
{
	V3 v;
	v.x = x;
	v.y = y;
	v.z = z;
	return v;
}
V3 load(const float* p) { return v3(p[0], p[1], p[2]); }
V3 unitAxis(int i, float length = 1.f) { return v3(i == 0 ? length : 0.f, i == 1 ? length : 0.f, i == 2 ? length : 0.f); }
V3 add(V3 a, V3 b) { return v3(a.x + b.x, a.y + b.y, a.z + b.z); }
V3 sub(V3 a, V3 b) { return v3(a.x - b.x, a.y - b.y, a.z - b.z); }
V3 scale(V3 a, float s) { return v3(a.x * s, a.y * s, a.z * s); }
float dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
V3 cross(V3 a, V3 b) { return v3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); }
float len(V3 a) { return sqrtf(dot(a, a)); }
V3 normalize(V3 a)
{
	const float l = len(a);
	return l > 1e-20f ? scale(a, 1.f / l) : v3(0.f, 0.f, 0.f);
}

V3 rotate(const float* q, V3 v)
{
	const V3 u = v3(q[0], q[1], q[2]);
	const V3 t = scale(cross(u, v), 2.f);
	return add(add(v, scale(t, q[3])), cross(u, t));
}

V3 transform(const b4_QueryPose& pose, V3 v) { return add(load(pose.position), rotate(pose.orientation, v)); }

void perpendiculars(V3 n, V3& t1, V3& t2)
{
	if (fabsf(n.x) > 0.57f)
		t1 = normalize(v3(n.y, -n.x, 0.f));
	else
		t1 = normalize(v3(0.f, n.z, -n.y));
	t2 = cross(n, t1);
}

void storeV(float* out, V3 v)
{
	out[0] = v.x;
	out[1] = v.y;
	out[2] = v.z;
}
}  // namespace

void b4_DebugDrawData::clear()
{
	lines.clear();
	points.clear();
	texts.clear();
}

void b4_DebugDrawData::addLine(const float from[3], const float to[3], const float color[3])
{
	b4_DebugLine l;
	memcpy(l.from, from, sizeof(l.from));
	memcpy(l.to, to, sizeof(l.to));
	memcpy(l.color, color, sizeof(l.color));
	lines.push_back(l);
}

void b4_DebugDrawData::addPoint(const float position[3], const float color[3], float size)
{
	b4_DebugPoint p;
	memcpy(p.position, position, sizeof(p.position));
	memcpy(p.color, color, sizeof(p.color));
	p.size = size;
	points.push_back(p);
}

void b4_DebugDrawData::addText(const float position[3], const float color[3], const char* format, ...)
{
	b4_DebugText t;
	memcpy(t.position, position, sizeof(t.position));
	memcpy(t.color, color, sizeof(t.color));
	va_list args;
	va_start(args, format);
	vsnprintf(t.text, sizeof(t.text), format, args);
	va_end(args);
	texts.push_back(t);
}

void b4_DebugDrawData::addArrow(const float from[3], const float to[3], const float color[3], float headSize)
{
	addLine(from, to, color);
	const V3 a = load(from), b = load(to);
	const V3 d = sub(b, a);
	const float l = len(d);
	if (!(l > 1e-9f))
		return;
	const V3 n = scale(d, 1.f / l);
	V3 t1, t2;
	perpendiculars(n, t1, t2);
	const float h = headSize < 0.5f * l ? headSize : 0.5f * l;
	const V3 base = sub(b, scale(n, h));
	float p[3];
	const V3 wings[4] = {t1, scale(t1, -1.f), t2, scale(t2, -1.f)};
	for (int i = 0; i < 4; i++)
	{
		storeV(p, add(base, scale(wings[i], 0.5f * h)));
		addLine(to, p, color);
	}
}

void b4_DebugDrawData::addAxes(const b4_QueryPose& pose, float length)
{
	static const float kAxisColor[3][3] = {{1.f, 0.2f, 0.2f}, {0.2f, 1.f, 0.2f}, {0.3f, 0.4f, 1.f}};
	for (int i = 0; i < 3; i++)
	{
		float to[3];
		storeV(to, transform(pose, unitAxis(i, length)));
		addLine(pose.position, to, kAxisColor[i]);
	}
}

void b4_DebugDrawData::addCircle(const float center[3], const float axis[3], float radius, const float color[3],
								 int segments)
{
	if (segments < 3)
		segments = 3;
	V3 t1, t2;
	perpendiculars(normalize(load(axis)), t1, t2);
	const V3 c = load(center);
	float prev[3], cur[3];
	storeV(prev, add(c, scale(t1, radius)));
	for (int i = 1; i <= segments; i++)
	{
		const float a = 6.28318531f * (float)i / (float)segments;
		storeV(cur, add(c, add(scale(t1, radius * cosf(a)), scale(t2, radius * sinf(a)))));
		addLine(prev, cur, color);
		memcpy(prev, cur, sizeof(prev));
	}
}

void b4_DebugDrawData::addShape(const b4_QueryShape& shape, const b4_QueryPose& pose, const float color[3],
								int segments)
{
	float c[3], ax[3], from[3], to[3];
	switch (shape.type)
	{
		case B4_QUERY_SHAPE_SPHERE:
		{
			for (int i = 0; i < 3; i++)
			{
				storeV(ax, rotate(pose.orientation, unitAxis(i)));
				addCircle(pose.position, ax, shape.radius, color, segments);
			}
			break;
		}
		case B4_QUERY_SHAPE_CAPSULE:
		{
			const float r = shape.radius, h = shape.halfHeight;
			storeV(ax, rotate(pose.orientation, v3(0.f, 0.f, 1.f)));
			for (int end = -1; end <= 1; end += 2)
			{
				storeV(c, transform(pose, v3(0.f, 0.f, (float)end * h)));
				addCircle(c, ax, r, color, segments);
				//	the cap's two half circles, in the xz and yz planes
				for (int plane = 0; plane < 2; plane++)
				{
					const int half = segments / 2 > 2 ? segments / 2 : 2;
					V3 prev = v3(0.f, 0.f, 0.f);
					for (int i = 0; i <= half; i++)
					{
						const float a = 3.14159265f * (float)i / (float)half;
						const float u = r * cosf(a), w = (float)end * r * sinf(a);
						const V3 local = plane == 0 ? v3(u, 0.f, (float)end * h + w) : v3(0.f, u, (float)end * h + w);
						const V3 p = transform(pose, local);
						if (i > 0)
						{
							storeV(from, prev);
							storeV(to, p);
							addLine(from, to, color);
						}
						prev = p;
					}
				}
			}
			for (int i = 0; i < 4; i++)
			{
				const float a = 1.57079633f * (float)i;
				const float x = r * cosf(a), y = r * sinf(a);
				storeV(from, transform(pose, v3(x, y, -h)));
				storeV(to, transform(pose, v3(x, y, h)));
				addLine(from, to, color);
			}
			break;
		}
		case B4_QUERY_SHAPE_HULL:
		{
			b4_HullReport hull;
			if (b4_BuildHullReport(shape.vertices, shape.numVertices, true, hull))
				addHull(hull, pose, color, 0.f);
			else
				for (int i = 0; i < shape.numVertices; i++)
				{
					storeV(c, transform(pose, load(shape.vertices + 3 * i)));
					addPoint(c, color, 4.f);
				}
			break;
		}
		case B4_QUERY_SHAPE_MESH:
		{
			for (int t = 0; t < shape.numTriangles; t++)
				for (int e = 0; e < 3; e++)
				{
					const int i0 = shape.indices[3 * t + e], i1 = shape.indices[3 * t + (e + 1) % 3];
					storeV(from, transform(pose, load(shape.vertices + 3 * i0)));
					storeV(to, transform(pose, load(shape.vertices + 3 * i1)));
					addLine(from, to, color);
				}
			break;
		}
	}
}

void b4_DebugDrawData::addHull(const b4_HullReport& hull, const b4_QueryPose& pose, const float color[3],
							   float normalLength)
{
	float from[3], to[3];
	for (size_t e = 0; e + 1 < hull.edges.size(); e += 2)
	{
		storeV(from, transform(pose, load(&hull.vertices[3 * hull.edges[e]])));
		storeV(to, transform(pose, load(&hull.vertices[3 * hull.edges[e + 1]])));
		addLine(from, to, color);
	}
	if (!(normalLength > 0.f))
		return;
	for (size_t f = 0; f + 1 < hull.faceStart.size(); f++)
	{
		V3 centre = v3(0.f, 0.f, 0.f);
		const int b = hull.faceStart[f], n = hull.faceStart[f + 1] - b;
		if (n <= 0)
			continue;
		for (int j = 0; j < n; j++)
			centre = add(centre, load(&hull.vertices[3 * hull.faceVertices[b + j]]));
		centre = scale(centre, 1.f / (float)n);
		storeV(from, transform(pose, centre));
		storeV(to, transform(pose, add(centre, scale(load(&hull.facePlanes[4 * f]), normalLength))));
		addArrow(from, to, b4_DebugColors::kNormal, 0.2f * normalLength);
	}
}

void b4_DebugDrawData::addManifold(const b4_ShapeManifold& m, float normalLength, bool labels)
{
	for (int k = 0; k < m.numPoints; k++)
	{
		const b4_ShapeContactPoint& p = m.points[k];
		addPoint(p.pointOnA, b4_DebugColors::kPointOnA, 7.f);
		addPoint(p.pointOnB, b4_DebugColors::kPointOnB, 7.f);
		addLine(p.pointOnA, p.pointOnB, p.separation < 0.f ? b4_DebugColors::kPenetrating : b4_DebugColors::kSpeculative);
		if (labels)
			addText(p.pointOnB, p.separation < 0.f ? b4_DebugColors::kPenetrating : b4_DebugColors::kSpeculative,
					"%.4f", p.separation);
	}
	if (m.numPoints > 0 && normalLength > 0.f)
	{
		V3 centre = v3(0.f, 0.f, 0.f);
		for (int k = 0; k < m.numPoints; k++)
			centre = add(centre, load(m.points[k].pointOnB));
		centre = scale(centre, 1.f / (float)m.numPoints);
		float from[3], to[3];
		storeV(from, centre);
		storeV(to, add(centre, scale(load(m.normal), normalLength)));
		addArrow(from, to, b4_DebugColors::kNormal, 0.25f * normalLength);
	}
}

void b4_DebugDrawData::addManifolds(const b4_Array<b4_ShapeManifold>& manifolds, float normalLength, bool labels)
{
	for (size_t i = 0; i < manifolds.size(); i++)
		addManifold(manifolds[i], normalLength, labels);
}

void b4_DebugDrawData::addDistance(const b4_ShapeDistanceResult& r, bool label)
{
	addPoint(r.pointA, b4_DebugColors::kPointOnA, 7.f);
	addPoint(r.pointB, b4_DebugColors::kPointOnB, 7.f);
	addLine(r.pointA, r.pointB, r.distance < 0.f ? b4_DebugColors::kPenetrating : b4_DebugColors::kSpeculative);
	if (label)
	{
		float mid[3];
		storeV(mid, scale(add(load(r.pointA), load(r.pointB)), 0.5f));
		addText(mid, b4_DebugColors::kNormal, "d %.4f  it %d", r.distance, r.iterations);
	}
}

b4_QueryPose b4_DebugDrawData::poseAt(const b4_QuerySweep& sweep, float t)
{
	b4_QueryPose p;
	for (int i = 0; i < 3; i++)
		p.position[i] = sweep.start.position[i] + t * (sweep.end.position[i] - sweep.start.position[i]);
	const float* a = sweep.start.orientation;
	float b[4] = {sweep.end.orientation[0], sweep.end.orientation[1], sweep.end.orientation[2],
				  sweep.end.orientation[3]};
	float d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
	if (d < 0.f)
	{
		for (int i = 0; i < 4; i++)
			b[i] = -b[i];
		d = -d;
	}
	float wa = 1.f - t, wb = t;
	if (d < 0.9995f)
	{
		const float theta = acosf(d);
		const float s = 1.f / sinf(theta);
		wa = sinf((1.f - t) * theta) * s;
		wb = sinf(t * theta) * s;
	}
	float n = 0.f;
	for (int i = 0; i < 4; i++)
	{
		p.orientation[i] = wa * a[i] + wb * b[i];
		n += p.orientation[i] * p.orientation[i];
	}
	n = n > 1e-20f ? 1.f / sqrtf(n) : 0.f;
	for (int i = 0; i < 4; i++)
		p.orientation[i] *= n;
	if (n == 0.f)
		p.orientation[3] = 1.f;
	return p;
}

void b4_DebugDrawData::addTimeOfImpact(const b4_QueryShape& shapeA, const b4_QuerySweep& sweepA,
									   const b4_QueryShape& shapeB, const b4_QuerySweep& sweepB,
									   const b4_TimeOfImpactResult& result, const b4_Array<b4_TimeOfImpactStep>* trace,
									   int segments)
{
	addShape(shapeA, sweepA.start, b4_DebugColors::kTrace, segments);
	addShape(shapeA, sweepA.end, b4_DebugColors::kTrace, segments);
	addShape(shapeB, poseAt(sweepB, result.t), b4_DebugColors::kShapeB, segments);
	if (trace)
		for (size_t i = 0; i < trace->size(); i++)
		{
			const b4_TimeOfImpactStep& s = (*trace)[i];
			addLine(s.pointA, s.pointB, b4_DebugColors::kTrace);
			addPoint(s.pointA, b4_DebugColors::kPointOnA, 4.f);
			addText(s.pointA, b4_DebugColors::kTrace, "%d: t %.3f", (int)i, s.t);
		}
	const bool hit = result.state == B4_TOI_HIT || result.state == B4_TOI_OVERLAPPED;
	addShape(shapeA, poseAt(sweepA, result.t), hit ? b4_DebugColors::kHit : b4_DebugColors::kShapeA, segments);
	if (hit)
	{
		addPoint(result.point, b4_DebugColors::kHit, 8.f);
		float to[3];
		storeV(to, sub(load(result.point), scale(load(result.normal), 0.3f)));  //	the normal on B faces A
		addArrow(result.point, to, b4_DebugColors::kNormal, 0.06f);
	}
}
