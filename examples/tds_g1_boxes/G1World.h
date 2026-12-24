// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "G1Model.h"
#ifdef G1_TDS_MANIFEST
#include "TdsBackend.h"
#endif
#include "viewer_options.h"
#include "bullet4/broadphase/gpu_sap_broadphase_cuda.h"
#include "bullet4/rigidbody/gpu_pgs_contact_solver_cuda.h"
#include "bullet4/rigidbody/gpu_rigid_body_pipeline_cuda.h"
#include "bullet4/shared/collidable.h"
#include <map>
#include <memory>

namespace g1
{
constexpr float dt = 1.f/60, kp = 1000, kd = 10, ballRadius = .1f;
constexpr int substeps = 6;
inline Vec boxHalf() { return b4_MakeVector3(.06f,.1f,.06f); }

struct Options : ViewerOptions
{
	int worlds = 16, frames = 360, shot = 120, device = 0;
	float spacing = 2.5f;
	bool headless = false, fall = false, ball = true, tower = true, feetOnly = false;
	bool shadows = true, proxies = false, sort = true, persistent = false, response = false;
	bool cpuSync = false, realtime = true, external = false, gpuProfile = false;
	std::map<int,int> moves;
	Options() { width = 1280; height = 800; }
	const char* backendName() const { return external ? "tds_bake" : "ABA"; }
	int columns() const { return int(std::ceil(std::sqrt(double(worlds)))); }
	float side() const { return columns()*spacing; }
};

struct Prop
{
	int id, level; // -1 for a ball
	Vec start;
};

struct State
{
	std::vector<b4_RigidBodyData> bodies;
	std::vector<float> q, qd;
	double time = 0;
};

inline float armFraction(int frame)
{
	if (frame <= 90) return 0;
	if (frame < 162) return (frame-90)/72.f;
	if (frame <= 192) return 1;
	return std::max(0.f,(252-frame)/60.f);
}

struct World
{
	const Options& o;
	const Model& model;
	int device;
	demo::Stream stream;
	b4_Config config;
	b4_GpuNarrowPhaseCUDA narrow;
	b4_GpuSapBroadphaseCUDA broad;
#ifdef G1_TDS_MANIFEST
	std::unique_ptr<External> external;
#endif
	b4_GpuRigidBodyPipelineCUDA pipeline;
	Art& robots;
	std::vector<float> origins;
	std::vector<int> linkBodies, worlds;
	std::vector<Prop> props;
	int group = -1;

	static b4_Config configure(const Options& o, const Model& model)
	{
		b4_Config c;
		const int links = o.feetOnly ? 2 : model.links();
		c.m_maxConvexBodies = 16 + (links + 8*o.tower + o.ball)*o.worlds;
		c.m_maxConvexShapes = 96;
		c.m_maxFacesPerShape = 40;
		c.m_maxContactCapacity = c.m_maxBroadphasePairs = 32*c.m_maxConvexBodies;
		c.m_compoundPairCapacity = std::max(c.m_compoundPairCapacity,c.m_maxBroadphasePairs);
		return c;
	}

	World(const Options& options, const Model& m, int gpu, const State* state = nullptr)
		: o(options), model(m), device(gpu), config(configure(o,m)), narrow(config,stream.handle),
		  broad(stream.handle), pipeline(&narrow,&broad,config,stream.handle), robots(*pipeline.getArticulations())
	{
		const float gravity[] = {0,0,-9.81f};
		pipeline.setGravity(gravity);
		pipeline.setInertiaModel(B4_INERTIA_SHAPE);
		pipeline.setSolverType(B4_SOLVER_PGS);
		pipeline.setSortContactsForDeterminism(o.sort);
		int cells = 8;
		while (cells < 64 && cells*6 < o.side()) cells *= 2;
		pipeline.setSolverGridDimensions(cells,cells,2);
		pipeline.setBatchCellSize(std::max(6.f,o.side()/cells));
		auto* solver = pipeline.getPgsContactSolver();
		auto settings = solver->getOptions();
		settings.substeps = substeps;
		settings.persistentContacts = o.persistent;
		solver->setOptions(settings);
		robots.setSelfCollision(false);
		robots.setResponseEverySubstep(o.response);
		narrow.setSpeculativeDistances(narrow.getConvexSpeculativeDistance(), B4_CU_SPHERE_SPECULATIVE_DISTANCE);

		auto add = [&](int world, float mass, const Pose& pose, int shape, float friction) {
			if (shape < 0) throw std::runtime_error("invalid collision shape");
			int id = pipeline.registerPhysicsInstance(mass,&pose.pos.x,&pose.q.x,shape,0,false);
			if (id != int(worlds.size())) throw std::runtime_error("body registration failed");
			worlds.push_back(world);
			auto& body = narrow.getInternalData()->m_bodyBufferCPU->at(id);
			body.m_frictionCoeff = friction;
			return id;
		};
		add(-1,0,{},narrow.registerPlaneShape(b4_MakeVector3(0,0,1),0),1);
		std::vector<int> shapes(m.links(),-1);
		for (int l = 0; l < m.links(); ++l)
			if (m.collides(l,o.feetOnly)) shapes[l] = m.collision(l,narrow);
		const int cols = o.columns(), rows = (o.worlds+cols-1)/cols;
		for (int i = 0; i < o.worlds; ++i)
		{
			Vec p = b4_MakeVector3((i%cols-.5f*(cols-1))*o.spacing, (i/cols-.5f*(rows-1))*o.spacing, 0);
			origins.insert(origins.end(),{p.x,p.y,p.z});
			for (int l = 0; l < m.links(); ++l)
			{
				auto pose = m.standing[l];
				pose.pos += p;
				linkBodies.push_back(shapes[l]<0 ? -1 : add(i,1,pose,shapes[l],1));
			}
		}

		std::vector<Vec> vertices;
		corners(vertices,boxHalf());
		int box = hull(narrow,vertices), sphere = narrow.registerSphereShape(ballRadius);
		for (int i = 0; i < o.worlds; ++i)
		{
			if (o.tower)
				for (int k = 0; k < 8; ++k)
				{
					Vec p = origin(i) + b4_MakeVector3(.42f,0,boxHalf().z*(2*k+1));
					props.push_back({add(i,.5f,{p},box,.6f), k, p});
				}
			if (o.ball)
			{
				Vec p = origin(i) + b4_MakeVector3(-1.5f,.05f,1.2f);
				int id = add(i,1,{p},sphere,.6f);
				narrow.getInternalData()->m_bodyBufferCPU->at(id).m_linVel = b4_MakeVector3(4,0,0);
				props.push_back({id,-1,p});
			}
		}
		if (state)
			for (auto& prop : props)
				narrow.getInternalData()->m_bodyBufferCPU->at(prop.id) = state->bodies.at(prop.id);
		narrow.writeAllBodiesToGpu();
		broad.writeAabbsToGpu();
		if (o.external)
		{
#ifdef G1_TDS_MANIFEST
			external = std::make_unique<External>(m,robots,o.worlds,stream.handle,linkBodies,origins,
												state ? &state->q : nullptr);
#else
			throw std::invalid_argument("--backend tds_bake needs -DMMP_G1_TDS=ON at configure time");
#endif
		}
		else
		{
			group = robots.addRobotGroup(robots.addRobotModel(m.dynamics),o.worlds,
				b4_Span<const int>(linkBodies.data(),linkBodies.size()),{},
				b4_Span<const float>(origins.data(),origins.size()));
			reset(state);
		}
		robots.setBodyWorlds(worlds.data(),int(worlds.size()));
		pipeline.syncArticulations();
	}

	~World()
	{
		cudaSetDevice(device);
		cudaStreamSynchronize(stream.handle);
	}

	Vec origin(int i) const { return b4_MakeVector3(origins[3*i],origins[3*i+1],0); }
	void sync() { check(cudaStreamSynchronize(stream.handle)); }
	void step(int frame)
	{
#ifdef G1_TDS_MANIFEST
		if (external) external->control(armFraction(frame),o.fall && frame>=300);
#endif
		pipeline.stepSimulation(dt);
	}

	std::vector<float> read(int array)
	{
		int stride;
		auto* src = robots.getRobotArray(group,array,&stride);
		std::vector<float> values(size_t(o.worlds)*stride);
		check(cudaMemcpyAsync(values.data(),src,values.size()*sizeof(float),cudaMemcpyDeviceToHost,stream.handle));
		sync();
		return values;
	}

	State save()
	{
		narrow.readbackAllBodiesToCpu();
		auto* bodies = narrow.getBodiesCpu();
#ifdef G1_TDS_MANIFEST
		if (external) return {{bodies,bodies+worlds.size()}, external->read(0,99), {}};
#endif
		return {{bodies,bodies+worlds.size()}, read(Art::ROBOT_Q), read(Art::ROBOT_QD), robots.getRobotTime()};
	}

	void reset(const State* state)
	{
		const int n = int(model.joints.size());
		auto upload = [&](int array, const std::vector<float>& values) {
			int stride;
			auto* dst = robots.getRobotArray(group,array,&stride);
			if (values.size()!=size_t(stride)*o.worlds) throw std::runtime_error("G1 state size mismatch");
			check(cudaMemcpyAsync(dst,values.data(),values.size()*sizeof(float),cudaMemcpyHostToDevice,stream.handle));
			sync();
		};
		if (state)
		{
			upload(Art::ROBOT_Q,state->q);
			upload(Art::ROBOT_QD,state->qd);
			robots.setRobotTime(state->time);
		}
		else
		{
			std::vector<float> q(o.worlds*(7+n));
			for (int i = 0; i < o.worlds; ++i)
			{
				q[i*(7+n)+2] = model.dynamics.basePosition[2];
				q[i*(7+n)+6] = 1;
			}
			upload(Art::ROBOT_Q,q);
		}
		std::vector<float> control(o.worlds*4*n);
		for (int i = 0; i < o.worlds*n; ++i)
		{
			control[4*i+1] = kp;
			control[4*i+2] = kd;
		}
		upload(Art::ROBOT_CONTROL,control);

		// Play one interpolated control table on the device for every copy.
		std::vector<int> joints, channels;
		std::vector<float> table;
		for (auto name : {"left_shoulder_pitch_joint","right_shoulder_pitch_joint","left_elbow_joint","right_elbow_joint"})
		{
			joints.push_back(model.joint(name));
			channels.push_back(0);
		}
		if (o.fall)
			for (int j = 0; j < n; ++j)
			{
				joints.insert(joints.end(),{j,j});
				channels.insert(channels.end(),{1,2});
			}
		const int rows = o.fall ? 302 : 253;
		for (int f = 0; f < rows; ++f)
		{
			float t = armFraction(f);
			table.insert(table.end(),{-.9f*t,-.9f*t,t,t});
			if (o.fall)
				for (int j = 0; j < n; ++j)
					table.insert(table.end(),{f<300 ? kp : 0.f, f<300 ? kd : 1.f});
		}
		robots.setRobotTrajectory(group,b4_Span<const float>(table.data(),table.size()),rows,
			b4_Span<const int>(joints.data(),joints.size()),
			b4_Span<const int>(channels.data(),channels.size()),dt,b4_Span<const float>{0.f},-1);
	}

	void report(int frame)
	{
		std::vector<float> q;
#ifdef G1_TDS_MANIFEST
		if (external) q = external->read(6,1);
		else
#endif
			q = read(Art::ROBOT_Q);
		float minZ = INFINITY;
		double total = 0;
		for (int i = 0; i < o.worlds; ++i)
		{
			float z = o.external ? q[i] : q[i*(q.size()/o.worlds)+2];
			if (!std::isfinite(z)) throw std::runtime_error("non-finite pelvis height");
			total += z;
			minZ = std::min(minZ,z);
		}
		int moved = 0, contacts, sides, overflow;
		if (o.tower)
		{
			narrow.readbackAllBodiesToCpu();
			for (auto& p : props)
				if (p.level >= 0 && (narrow.getBodiesCpu()[p.id].m_pos-p.start).length() > .05f) ++moved;
		}
		robots.readTotals(&contacts,&sides,&overflow);
		if (overflow) throw std::runtime_error("articulated contact capacity exceeded");
		std::printf("t %4.1f s: pelvis height %.3f (min %.3f), boxes knocked %.1f of %d, %d manifolds with robot links\n",
					frame/60.,total/o.worlds,minZ,double(moved)/o.worlds,o.tower ? 8 : 0,contacts);
		std::fflush(stdout);
	}
};
} // namespace g1
