// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Resolve the fields that the TDS world generator expects as explicit
// per-joint values and URDF files, including primitive bodies in world JSON.
#include <nlohmann/json.hpp>
#include <tinyxml2.h>
#include <cmath>
#include <iomanip>
#include <regex>
#include <sstream>

namespace bake
{
using Json = nlohmann::json;

inline void resolveJoints(Json& body)
{
	auto path = body.at("urdf").get<std::string>();
	tinyxml2::XMLDocument doc;
	if (doc.LoadFile(path.c_str())!=tinyxml2::XML_SUCCESS ||
		!doc.FirstChildElement("robot") || !doc.FirstChildElement("robot")->FirstChildElement("link"))
		throw std::invalid_argument("invalid robot URDF "+path);
	Json efforts = Json::object(), ranges = Json::object();
	auto* robot = doc.FirstChildElement("robot");
	for (auto* j = robot->FirstChildElement("joint"); j; j = j->NextSiblingElement("joint"))
	{
		auto* limit = j->FirstChildElement("limit");
		if (!limit || !j->Attribute("name")) continue;
		auto name = j->Attribute("name");
		double effort = limit->DoubleAttribute("effort");
		if (effort>0) efforts[name] = effort;
		if ((j->Attribute("type","revolute") || j->Attribute("type","prismatic")) &&
			limit->Attribute("lower") && limit->Attribute("upper"))
		{
			double lo = limit->DoubleAttribute("lower"), hi = limit->DoubleAttribute("upper");
			if (lo<=hi) ranges[name] = {lo,hi};
		}
	}
	if (!body.contains("control")) body["control"] = {{"mode","pd"}};
	auto& c = body.at("control");
	if (c.contains("effort_limits") && c.at("effort_limits")=="urdf") c["effort_limits"] = efforts;
	if (c.contains("stops") && c.at("stops")=="urdf") c["stops"] = ranges;
	if (c.contains("joint_limits") && !c.at("joint_limits").is_null())
	{
		const auto& limits = c.at("joint_limits");
		if (limits.contains("ranges") && limits.at("ranges")!="urdf") ranges = limits.at("ranges");
		for (auto& [joint,range] : ranges.items())
		{
			double kp = limits.value("kp",0.), kd = limits.value("kd",0.);
			if (limits.contains("gains"))
				for (auto& [pattern,gain] : limits.at("gains").items())
					if (std::regex_match(joint,std::regex(pattern)))
					{
						kp = gain.at(0);
						kd = gain.at(1);
						break;
					}
			if (kp>0 || kd>0) c["limits"][joint] = {range.at(0),range.at(1),kp,kd};
		}
		c.erase("joint_limits");
	}
}

// WorldSpec takes a URDF for every body. Keep the generated link name and
// filename independent of the user's body name, which can contain punctuation.
inline std::string primitive(const Json& body)
{
	const auto& s = body.at("shape");
	const auto& type = s.at("type");
	double m = body.value("mass",1.);
	if (m<=0) m = 1;
	auto positive = [](double n) {
		if (!(n>0)) throw std::invalid_argument("shape dimensions must be positive");
		return n;
	};
	std::ostringstream shape, xml;
	shape << std::setprecision(17);
	double xx,yy,zz;
	if (type=="box")
	{
		auto& size = s.at("size");
		double x = positive(size.at(0)), y = positive(size.at(1)), z = positive(size.at(2));
		xx = m*(y*y+z*z)/12;
		yy = m*(x*x+z*z)/12;
		zz = m*(x*x+y*y)/12;
		shape << "<box size='" << x << " " << y << " " << z << "'/>";
	}
	else if (type=="sphere")
	{
		double r = positive(s.at("radius"));
		xx = yy = zz = .4*m*r*r;
		shape << "<sphere radius='" << r << "'/>";
	}
	else if (type=="capsule")
	{
		double r = positive(s.at("radius")), h = positive(s.at("length"));
		xx = yy = m*(3*r*r+(h+2*r)*(h+2*r))/12;
		zz = .5*m*r*r;
		shape << "<capsule radius='" << r << "' length='" << h << "'/>";
	}
	else throw std::invalid_argument("expected a box, sphere or capsule");
	auto color = body.value("color",std::vector<double>{.8,.8,.8,1.});
	if (color.size()==3) color.push_back(1);
	if (color.size()!=4) throw std::invalid_argument("expected RGB or RGBA");
	xml << std::setprecision(17) << "<robot name='primitive'><material name='color'><color rgba='"
		<< color[0] << " " << color[1] << " " << color[2] << " " << color[3]
		<< "'/></material><link name='base'><inertial><mass value='" << m
		<< "'/><inertia ixx='" << xx << "' ixy='0' ixz='0' iyy='" << yy << "' iyz='0' izz='" << zz
		<< "'/></inertial><visual><geometry>" << shape.str()
		<< "</geometry><material name='color'/></visual><collision><geometry>" << shape.str()
		<< "</geometry></collision></link></robot>\n";
	return xml.str();
}
} // namespace bake
