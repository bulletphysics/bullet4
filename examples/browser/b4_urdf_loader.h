// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// b4_urdf_loader.h: Lightweight zero-dependency C++17 URDF XML -> b4_GpuArticulationsCUDA::RobotModel loader.
// Parses links (mass, CoM, 3x3 inertia), revolute/continuous/prismatic/fixed joints, origins (xyz + rpy),
// axes, limits, damping, and orders bodies depth-first for Bullet 4's native Featherstone ABA engine.
#pragma once

#include "bullet4/rigidbody/gpu_articulations_cuda.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace b4
{
struct UrdfRobot
{
	b4_GpuArticulationsCUDA::RobotModel model;
	std::vector<std::string> linkNames;
	std::vector<std::string> jointNames;  // aligned with bodies (index 0 = base)
	std::map<std::string, int> linkIndexByName;
	std::map<std::string, int> jointDofByName;
};

namespace urdf_detail
{
inline void rpyToQuat(float r, float p, float y, float q[4])
{
	const float cr = std::cos(0.5f * r), sr = std::sin(0.5f * r);
	const float cp = std::cos(0.5f * p), sp = std::sin(0.5f * p);
	const float cy = std::cos(0.5f * y), sy = std::sin(0.5f * y);
	q[0] = sr * cp * cy - cr * sp * sy;
	q[1] = cr * sp * cy + sr * cp * sy;
	q[2] = cr * cp * sy - sr * sp * cy;
	q[3] = cr * cp * cy + sr * sp * sy;
}

inline std::string getAttr(const std::string& tag, const std::string& name)
{
	const std::string pat1 = name + "=\"";
	size_t p = tag.find(pat1);
	char quote = '"';
	if (p == std::string::npos)
	{
		const std::string pat2 = name + "='";
		p = tag.find(pat2);
		quote = '\'';
		if (p == std::string::npos) return "";
	}
	const size_t v0 = p + name.size() + 2;
	const size_t v1 = tag.find(quote, v0);
	return (v1 == std::string::npos) ? "" : tag.substr(v0, v1 - v0);
}

inline void parseVec3(const std::string& s, float out[3], float def0 = 0.f, float def1 = 0.f, float def2 = 0.f)
{
	out[0] = def0;
	out[1] = def1;
	out[2] = def2;
	if (s.empty()) return;
	std::istringstream iss(s);
	iss >> out[0] >> out[1] >> out[2];
}

inline float parseFloat(const std::string& s, float defVal)
{
	return s.empty() ? defVal : std::strtof(s.c_str(), nullptr);
}

struct ParsedLink
{
	std::string name;
	float mass = 0.01f;
	float com[3] = {0, 0, 0};
	float inertia[6] = {1e-5f, 1e-5f, 1e-5f, 0, 0, 0};  // ixx, iyy, izz, ixy, ixz, iyz
};

struct ParsedJoint
{
	std::string name;
	std::string type;
	std::string parent;
	std::string child;
	float xyz[3] = {0, 0, 0};
	float rpy[3] = {0, 0, 0};
	float axis[3] = {0, 0, 1};
	float lower = 1.f, upper = -1.f;
	float effort = -1.f;
	float damping = 0.f;
};

inline std::string stripComments(const std::string& xml)
{
	std::string out;
	out.reserve(xml.size());
	size_t i = 0;
	while (i < xml.size())
	{
		const size_t c0 = xml.find("<!--", i);
		if (c0 == std::string::npos)
		{
			out.append(xml, i, std::string::npos);
			break;
		}
		out.append(xml, i, c0 - i);
		const size_t c1 = xml.find("-->", c0 + 4);
		if (c1 == std::string::npos) break;
		i = c1 + 3;
	}
	return out;
}

}  // namespace urdf_detail

inline bool loadUrdfFromString(const std::string& rawXml, UrdfRobot& out, bool floatingBase = true,
							   float defaultArmature = 0.0f, float defaultDamping = 0.0f)
{
	using namespace urdf_detail;
	out = UrdfRobot{};
	const std::string xml = stripComments(rawXml);

	std::map<std::string, ParsedLink> links;
	std::vector<std::string> linkOrder;
	std::vector<ParsedJoint> joints;

	auto findTagBlock = [&](const std::string& src, const std::string& tagName, size_t& pos, std::string& openTag,
							std::string& inner) -> bool {
		const std::string needle = "<" + tagName;
		while (pos < src.size())
		{
			const size_t p = src.find(needle, pos);
			if (p == std::string::npos) return false;
			const size_t after = p + needle.size();
			if (after < src.size() && src[after] != ' ' && src[after] != '\t' && src[after] != '\n' &&
				src[after] != '\r' && src[after] != '>' && src[after] != '/')
			{
				pos = after;
				continue;
			}
			const size_t gt = src.find('>', after);
			if (gt == std::string::npos) return false;
			openTag = src.substr(p, gt - p + 1);
			if (gt > 0 && src[gt - 1] == '/')
			{
				inner.clear();
				pos = gt + 1;
				return true;
			}
			const std::string closeNeedle = "</" + tagName + ">";
			const size_t cl = src.find(closeNeedle, gt + 1);
			if (cl == std::string::npos) return false;
			inner = src.substr(gt + 1, cl - (gt + 1));
			pos = cl + closeNeedle.size();
			return true;
		}
		return false;
	};

	// Parse <link> elements
	size_t pos = 0;
	std::string openTag, inner;
	while (findTagBlock(xml, "link", pos, openTag, inner))
	{
		ParsedLink lk;
		lk.name = getAttr(openTag, "name");
		if (lk.name.empty()) continue;
		size_t ip = 0;
		std::string iOpen, iInner;
		if (findTagBlock(inner, "inertial", ip, iOpen, iInner))
		{
			size_t sp = 0;
			std::string sOpen, sInner;
			if (findTagBlock(iInner, "origin", sp, sOpen, sInner)) parseVec3(getAttr(sOpen, "xyz"), lk.com);
			sp = 0;
			if (findTagBlock(iInner, "mass", sp, sOpen, sInner))
				lk.mass = std::max(1e-5f, parseFloat(getAttr(sOpen, "value"), lk.mass));
			sp = 0;
			if (findTagBlock(iInner, "inertia", sp, sOpen, sInner))
			{
				lk.inertia[0] = std::max(1e-8f, parseFloat(getAttr(sOpen, "ixx"), lk.inertia[0]));
				lk.inertia[1] = std::max(1e-8f, parseFloat(getAttr(sOpen, "iyy"), lk.inertia[1]));
				lk.inertia[2] = std::max(1e-8f, parseFloat(getAttr(sOpen, "izz"), lk.inertia[2]));
				lk.inertia[3] = parseFloat(getAttr(sOpen, "ixy"), 0.f);
				lk.inertia[4] = parseFloat(getAttr(sOpen, "ixz"), 0.f);
				lk.inertia[5] = parseFloat(getAttr(sOpen, "iyz"), 0.f);
			}
		}
		if (links.find(lk.name) == links.end()) linkOrder.push_back(lk.name);
		links[lk.name] = lk;
	}

	// Parse <joint> elements
	pos = 0;
	while (findTagBlock(xml, "joint", pos, openTag, inner))
	{
		ParsedJoint jt;
		jt.name = getAttr(openTag, "name");
		jt.type = getAttr(openTag, "type");
		size_t sp = 0;
		std::string sOpen, sInner;
		if (findTagBlock(inner, "parent", sp, sOpen, sInner)) jt.parent = getAttr(sOpen, "link");
		sp = 0;
		if (findTagBlock(inner, "child", sp, sOpen, sInner)) jt.child = getAttr(sOpen, "link");
		sp = 0;
		if (findTagBlock(inner, "origin", sp, sOpen, sInner))
		{
			parseVec3(getAttr(sOpen, "xyz"), jt.xyz);
			parseVec3(getAttr(sOpen, "rpy"), jt.rpy);
		}
		sp = 0;
		if (findTagBlock(inner, "axis", sp, sOpen, sInner)) parseVec3(getAttr(sOpen, "xyz"), jt.axis, 0, 0, 1);
		sp = 0;
		if (findTagBlock(inner, "limit", sp, sOpen, sInner))
		{
			const std::string lo = getAttr(sOpen, "lower");
			const std::string hi = getAttr(sOpen, "upper");
			if (!lo.empty() && !hi.empty())
			{
				jt.lower = parseFloat(lo, 1.f);
				jt.upper = parseFloat(hi, -1.f);
			}
			const std::string ef = getAttr(sOpen, "effort");
			if (!ef.empty()) jt.effort = parseFloat(ef, -1.f);
		}
		sp = 0;
		if (findTagBlock(inner, "dynamics", sp, sOpen, sInner))
			jt.damping = parseFloat(getAttr(sOpen, "damping"), 0.f);
		if (!jt.parent.empty() && !jt.child.empty()) joints.push_back(jt);
	}

	if (links.empty()) return false;

	// Find root link (no incoming joint).
	std::map<std::string, int> childToJoint;
	std::map<std::string, std::vector<int>> parentToJoints;
	for (int i = 0; i < int(joints.size()); ++i)
	{
		childToJoint[joints[i].child] = i;
		parentToJoints[joints[i].parent].push_back(i);
	}
	std::string rootName;
	for (const auto& name : linkOrder)
	{
		if (childToJoint.find(name) == childToJoint.end())
		{
			rootName = name;
			break;
		}
	}
	if (rootName.empty()) rootName = linkOrder.front();

	// Build depth-first RobotModel.
	auto& m = out.model;
	m.floating = floatingBase;
	int dofCounter = 0;

	std::function<void(const std::string&, int, const ParsedJoint*)> dfs = [&](const std::string& lname, int parentBody,
																			   const ParsedJoint* inJoint) {
		const auto lit = links.find(lname);
		if (lit == links.end()) return;
		const ParsedLink& lk = lit->second;
		const int bodyIdx = int(m.parent.size());

		out.linkNames.push_back(lname);
		out.linkIndexByName[lname] = bodyIdx;
		out.jointNames.push_back(inJoint ? inJoint->name : "base");

		m.parent.push_back(parentBody);
		int jtype = b4_cuda::robot::kJointBase;
		if (inJoint)
		{
			if (inJoint->type == "revolute" || inJoint->type == "continuous")
				jtype = b4_cuda::robot::kJointRevolute;
			else if (inJoint->type == "prismatic")
				jtype = b4_cuda::robot::kJointPrismatic;
			else
				jtype = b4_cuda::robot::kJointFixed;
		}
		m.joint.push_back(jtype);
		if (inJoint && (jtype == b4_cuda::robot::kJointRevolute || jtype == b4_cuda::robot::kJointPrismatic))
			out.jointDofByName[inJoint->name] = dofCounter++;

		float q[4] = {0, 0, 0, 1};
		if (inJoint) rpyToQuat(inJoint->rpy[0], inJoint->rpy[1], inJoint->rpy[2], q);
		for (int k = 0; k < 4; ++k) m.rotation.push_back(q[k]);
		for (int k = 0; k < 3; ++k) m.translation.push_back(inJoint ? inJoint->xyz[k] : 0.f);
		for (int k = 0; k < 3; ++k) m.axis.push_back(inJoint ? inJoint->axis[k] : (k == 2 ? 1.f : 0.f));
		m.armature.push_back(inJoint ? defaultArmature : 0.f);
		m.effortLimit.push_back(inJoint ? inJoint->effort : -1.f);
		m.lowerLimit.push_back(inJoint ? inJoint->lower : 1.f);
		m.upperLimit.push_back(inJoint ? inJoint->upper : -1.f);
		m.damping.push_back(inJoint ? std::max(inJoint->damping, defaultDamping) : 0.f);
		m.mass.push_back(lk.mass);
		for (int k = 0; k < 3; ++k) m.com.push_back(lk.com[k]);
		for (int k = 0; k < 6; ++k) m.inertia.push_back(lk.inertia[k]);

		// Link proxy matches body frame (identity transform in body frame).
		m.linkBody.push_back(bodyIdx);
		m.linkRotation.push_back(0.f);
		m.linkRotation.push_back(0.f);
		m.linkRotation.push_back(0.f);
		m.linkRotation.push_back(1.f);
		m.linkTranslation.push_back(0.f);
		m.linkTranslation.push_back(0.f);
		m.linkTranslation.push_back(0.f);

		auto pit = parentToJoints.find(lname);
		if (pit != parentToJoints.end())
		{
			for (int ji : pit->second) dfs(joints[ji].child, bodyIdx, &joints[ji]);
		}
	};

	dfs(rootName, -1, nullptr);
	return !m.parent.empty();
}

inline bool loadUrdfFromFile(const std::string& path, UrdfRobot& out, bool floatingBase = true,
							 float defaultArmature = 0.0f, float defaultDamping = 0.0f)
{
	std::ifstream in(path);
	if (!in) return false;
	std::ostringstream ss;
	ss << in.rdbuf();
	return loadUrdfFromString(ss.str(), out, floatingBase, defaultArmature, defaultDamping);
}

}  // namespace b4
