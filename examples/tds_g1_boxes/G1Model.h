// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "demo_physics.h"
#include "bullet4/rigidbody/gpu_articulations_cuda.h"
#include "bullet4/rigidbody/gpu_narrow_phase_cuda.h"
#include "bullet4/rigidbody/gpu_narrow_phase_internal_data_cuda.h"
#include "math/tiny/tiny_double_utils.h"
#include "math/tiny/tiny_algebra.hpp"
#include "urdf/urdf_parser.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <numeric>

namespace g1
{
using Algebra = TinyAlgebra<double, TINY::DoubleUtils>;
using Art = b4_GpuArticulationsCUDA;
using Vec = b4_Vector3;
using Quat = b4_Quaternion;
using demo::check;

inline Vec vec(const Algebra::Vector3& v) { return b4_MakeVector3(v[0],v[1],v[2]); }

inline Quat rotation(const Algebra::Vector3& rpy)
{
	const double r = rpy[0]/2, p = rpy[1]/2, y = rpy[2]/2;
	return Quat(0,0,std::sin(y),std::cos(y)) * Quat(0,std::sin(p),0,std::cos(p)) *
		   Quat(std::sin(r),0,0,std::cos(r));
}

struct Pose
{
	Vec pos = b4_MakeVector3(0,0,0);
	Quat q = Quat(0,0,0,1);
	Pose operator*(const Pose& child) const
	{
		return {pos + b4_QuatRotate(q,child.pos), q * child.q};
	}
};

inline void corners(std::vector<Vec>& points, const Vec& half, const Pose& pose = {})
{
	for (int i = 0; i < 8; ++i)
	{
		Vec p = b4_MakeVector3(i&1 ? half.x : -half.x, i&2 ? half.y : -half.y, i&4 ? half.z : -half.z);
		points.push_back(pose.pos + b4_QuatRotate(pose.q,p));
	}
}

inline int hull(b4_GpuNarrowPhaseCUDA& narrow, const std::vector<Vec>& vertices)
{
	const float unit[] = {1,1,1,1};
	int id = narrow.registerConvexHullShape(&vertices[0].x, sizeof(Vec), int(vertices.size()), unit);
	if (id < 0) throw std::runtime_error("cannot register convex hull");
	return id;
}

// The two waist links have only visual meshes. Take support vertices
// of their binary STLs in the same directions as robots.py.
inline std::vector<Vec> visualHull(const tds::UrdfVisual<Algebra>& v)
{
	const auto& mesh = v.geometry.mesh;
	const std::string path = G1_ASSET_DIR "/" + mesh.file_name;
	std::ifstream input(path,std::ios::binary);
	input.seekg(80);
	uint32_t count = 0;
	if (!input.read(reinterpret_cast<char*>(&count),4) || !count)
		throw std::runtime_error("invalid STL " + path);
	std::vector<Vec> vertices;
	const auto q = rotation(v.origin_rpy);
	for (uint32_t t = 0; t < count; ++t)
	{
		float f[12];
		if (!input.read(reinterpret_cast<char*>(f),sizeof(f)) || !input.ignore(2))
			throw std::runtime_error("truncated STL " + path);
		for (int i : {3,6,9})
			vertices.push_back(vec(v.origin_xyz) + b4_QuatRotate(q,b4_MakeVector3(
				f[i]*mesh.scale[0],f[i+1]*mesh.scale[1],f[i+2]*mesh.scale[2])));
	}
	std::vector<bool> used(vertices.size());
	auto sample = [&](double x, double y, double z) {
		double best = -INFINITY;
		size_t index = 0;
		for (size_t i = 0; i < vertices.size(); ++i)
		{
			auto& p = vertices[i];
			double dot = p.x*x + p.y*y + p.z*z;
			if (dot > best) { best = dot; index = i; }
		}
		used[index] = true;
	};
	for (int i = 0; i < 128; ++i)
	{
		double z = 1-(2*i+1)/128., r = std::sqrt(1-z*z);
		double angle = 3.141592653589793*(1+std::sqrt(5.))*(i+.5);
		sample(r*std::cos(angle),r*std::sin(angle),z);
	}
	for (int sign : {-1,1})
	{
		sample(sign,0,0);
		sample(0,sign,0);
		sample(0,0,sign);
	}
	std::vector<Vec> points;
	for (size_t i = 0; i < vertices.size(); ++i)
		if (used[i]) points.push_back(vertices[i]);
	return points;
}

// The repository G1 has already folded fixed joints into their parents.
// TDS indexes the root as -1. Metamorphysics uses body and link 0 for it.
struct Model
{
	tds::UrdfStructures<Algebra> urdf;
	Art::RobotModel dynamics;
	std::vector<Pose> standing;
	std::vector<std::string> joints;
	int visuals = 0;
	float mass = 0;

	int links() const { return int(standing.size()); }
	const tds::UrdfLink<Algebra>& link(int i) const { return i ? urdf.links[i-1] : urdf.base_links[0]; }
	int joint(const std::string& name) const
	{
		auto it = std::find(joints.begin(),joints.end(),name);
		if (it == joints.end()) throw std::runtime_error("missing G1 joint " + name);
		return int(it-joints.begin());
	}

	Model()
	{
		const std::string path = G1_ASSET_DIR "/g1_29dof_with_hand_rev_1_0.urdf";
		std::ifstream input(path);
		tds::NullLogger logger;
		std::string xml((std::istreambuf_iterator<char>(input)),{});
		if (xml.empty() || !tds::UrdfParser<Algebra>::load_urdf_from_string(xml,0,logger,urdf) ||
			urdf.base_links.size()!=1 || urdf.joints.size()!=urdf.links.size())
			throw std::runtime_error("cannot read G1 URDF " + path);

		auto& d = dynamics;
		d.basePosition[2] = .793f;
		auto append = [](b4_Array<float>& dst, const auto& v) {
			for (int k = 0; k < 3; ++k) dst.push_back(v[k]);
		};
		auto appendVals = [](b4_Array<float>& dst, std::initializer_list<float> vals) {
			for (float x : vals) dst.push_back(x);
		};
		for (int i = 0; i <= int(urdf.links.size()); ++i)
		{
			auto& l = link(i);
			auto& inertia = l.urdf_inertial;
			const int p = i ? l.parent_index+1 : -1;
			if (i && (p < 0 || p >= i)) throw std::runtime_error("invalid G1 link order");
			Pose local;
			Vec axis = b4_MakeVector3(1,0,0);
			if (i)
			{
				const auto& j = urdf.joints[i-1];
				if (j.joint_type != tds::JOINT_REVOLUTE_AXIS)
					throw std::runtime_error("unexpected joint type in " + j.joint_name);
				joints.push_back(j.joint_name);
				local = {vec(j.joint_origin_xyz), rotation(j.joint_origin_rpy)};
				axis = vec(j.joint_axis_xyz);
				axis.normalize();
				standing.push_back(standing[p] * local);
			}
			else standing.push_back({b4_MakeVector3(0,0,d.basePosition[2])});
			d.parent.push_back(p);
			d.joint.push_back(i ? b4_cuda::robot::kJointRevolute : b4_cuda::robot::kJointBase);
			appendVals(d.rotation,{local.q.x,local.q.y,local.q.z,local.q.w});
			append(d.translation,local.pos);
			append(d.axis,axis);
			d.armature.push_back(i ? .01f : 0);
			d.effortLimit.push_back(-1);
			d.mass.push_back(inertia.mass);
			mass += inertia.mass;
			append(d.com,inertia.origin_xyz);
			// All G1 inertial frames are aligned with their links.
			if (vec(inertia.origin_rpy).length2() > 0) throw std::runtime_error("unexpected rotated G1 inertia");
			append(d.inertia,inertia.inertia_xxyyzz);
			append(d.inertia,inertia.inertia_xyxzyz);
			d.linkBody.push_back(i);
			appendVals(d.linkRotation,{0,0,0,1});
			appendVals(d.linkTranslation,{0,0,0});
			visuals += int(l.urdf_visual_shapes.size());
		}
	}

	bool collides(int i, bool feetOnly) const
	{
		const auto& name = link(i).link_name;
		return !feetOnly || name=="left_ankle_roll_link" || name=="right_ankle_roll_link";
	}

	// Merge the oriented boxes on each link into one hull. Keep the four
	// contact spheres on each foot as separate children of its compound.
	int collision(int i, b4_GpuNarrowPhaseCUDA& narrow) const
	{
		std::vector<Vec> points;
		b4_AlignedObjectArray<b4_GpuChildShape> children;
		for (const auto& c : link(i).urdf_collision_shapes)
		{
			const auto& g = c.geometry;
			Pose local{vec(c.origin_xyz),rotation(c.origin_rpy)};
			if (g.geom_type == tds::TINY_BOX_TYPE) corners(points,.5f*vec(g.box.extents),local);
			else if (g.geom_type == tds::TINY_SPHERE_TYPE)
			{
				b4_GpuChildShape child{};
				child.m_childPosition = local.pos;
				child.m_childOrientation = local.q;
				child.m_shapeIndex = narrow.registerSphereShape(g.sphere.radius);
				children.push_back(child);
			}
			else throw std::runtime_error("unexpected G1 collision shape");
		}
		if (link(i).urdf_collision_shapes.empty()) return hull(narrow,visualHull(link(i).urdf_visual_shapes.at(0)));
		if (!points.empty() && children.size()==0) return hull(narrow,points);
		if (points.empty() && children.size()) return narrow.registerCompoundShape(&children);
		throw std::runtime_error("unexpected G1 colliders on " + link(i).link_name);
	}
};
} // namespace g1
