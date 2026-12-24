// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "demo_physics.h"
#include "GearGeometry.h"
#include "viewer_options.h"
#include "profile_zones.h"
#include "bullet4/broadphase/gpu_sap_broadphase_cuda.h"
#include "bullet4/narrowphase/sdf_collision_cuda.h"
#include "bullet4/rigidbody/gpu_narrow_phase_cuda.h"
#include "bullet4/rigidbody/gpu_narrow_phase_internal_data_cuda.h"
#include "bullet4/rigidbody/gpu_pgs_contact_solver_cuda.h"
#include "bullet4/rigidbody/gpu_rigid_body_pipeline_cuda.h"
#include "bullet4/rigidbody/gpu_joint_solver_cuda.h"

#include <map>
#include <memory>

namespace gears
{
struct Options : ViewerOptions
{
	int count = 10, behind = 0, above = 0, substeps = 4, iterations = 2, device = 0;
	bool convex = false, headless = false, check = false, cpuSync = false, gpuProfile = false;
	std::map<int, int> moves;
	Options() { width = 1440; height = 1000; }
	float dt() const { return 1.f / (60 * double(substeps)); }
};

struct Gear
{
	b4_Vector3 center;
	int board, parity;
	double angle() const { return parity * pi / teeth; }
};

struct Layout
{
	std::vector<b4_Vector3> boards;
	std::vector<Gear> gears;
	b4_Vector3 boardHalf, extent;
	int trains, singles;
	std::array<int, 3> grid = {2, 2, 2};

	int body(int i) const { return int(boards.size()) + i; }
	int bodies() const { return body(int(gears.size())); }

	explicit Layout(const Options& o)
	{
		const int columns = (o.count+1)/2;
		const double left = -.5*(columns-1)*pitch;
		const double top = 2 + .5*pitch;
		boardHalf = b4_MakeVector3(3.9 + .5*(columns-5)*pitch, 1.7, .1);
		extent = 2*boardHalf + b4_MakeVector3(o.behind ? 2*pitch : 0, height*o.above, depth*o.behind);
		for (int i = 0; i < 3; ++i)
			while (6.*grid[i] < extent[i] && grid[i] < 65536) grid[i] *= 2;
		while (1LL*grid[0]*grid[1]*grid[2] > 65536)
			*std::max_element(grid.begin(),grid.end()) /= 2;

		// Two serpentine rows. Flipping phase on alternate boards lets each
		// vertical idler mesh with both copies.
		for (int k = 0; k <= o.behind; ++k)
			for (int m = 0; m <= o.above; ++m)
			{
				const int board = int(boards.size());
				boards.push_back(b4_MakeVector3(0, 2 + m*height, -.38 - k*depth));
				for (int i = 0; i < o.count; ++i)
				{
					const int row = i >= columns, col = row ? o.count-1-i : i;
					gears.push_back({b4_MakeVector3(left+col*pitch, top-row*pitch+m*height, -k*depth),
									 board, (row+col+m)&1});
				}
			}
		trains = int(gears.size());
		for (int k = 0; k <= o.behind; ++k)
			for (int m = 0; m < o.above; ++m)
				gears.push_back({b4_MakeVector3(left, top+pitch+m*height, -k*depth), k*(o.above+1)+m, (m+1)&1});
		singles = int(gears.size());
		// Alternate ends so successive shafts do not occupy the same space.
		for (int k = 0; k < o.behind; ++k)
		{
			int col = k%2 ? -1 : columns;
			gears.push_back({b4_MakeVector3(left+col*pitch, top, -(k+.5)*depth), k*(o.above+1), col&1});
		}
	}
};

struct Board
{
	const Options& options;
	const Layout& layout;
	const Geometry& shape;
	int device;
	demo::Stream stream;
	b4_Config config;
	b4_GpuNarrowPhaseCUDA narrow;
	b4_GpuSapBroadphaseCUDA broad;
	b4_GpuRigidBodyPipelineCUDA pipeline;
	std::unique_ptr<b4_SdfCollisionCUDA> sdf;
	b4_CudaArray<float4> packed;
	int contacts = 0;

	static b4_Config configure(const Layout& layout, bool convex)
	{
		b4_Config cfg = demo::configFor(layout.bodies()-1);
		if (convex)
		{
			cfg.m_maxConvexShapes = 64;
			cfg.m_maxFacesPerShape = 24; // 20-sided hub plus the end caps
		}
		return cfg;
	}

	Board(const Options& o, const Layout& l, const Geometry& g, int gpu, const b4_RigidBodyData* state = nullptr)
		: options(o), layout(l), shape(g), device(gpu), config(configure(l, o.convex)),
		  narrow(config,stream.handle), broad(stream.handle), pipeline(&narrow,&broad,config,stream.handle)
	{
		const float gravity[] = {0, -9.81f, 0};
		pipeline.setSolverType(B4_SOLVER_PGS);
		pipeline.setGravity(gravity);
		pipeline.setBatchCellSize(6);
		pipeline.setSolverGridDimensions(l.grid[0],l.grid[1],l.grid[2]);
		pipeline.setUseCudaGraph(true);
		pipeline.setJointCouplingIterations(1);
		auto* solver = pipeline.getPgsContactSolver();
		auto pgs = solver->getOptions();
		pgs.substeps = 4;
		pgs.contactHertz = 60;
		pgs.contactDampingRatio = 10;
		pgs.linearSlop = .001f;
		pgs.warmStartTolerance = .025f;
		pgs.contactSpeed = 1;
		pgs.angularDamping = .08f;
		pgs.jointHertz = 120;
		pgs.jointDampingRatio = 1;
		solver->setOptions(pgs);
		if (!o.convex)
		{
			sdf = std::make_unique<b4_SdfCollisionCUDA>(l.bodies(), 4*l.bodies()+128, device);
			auto settings = sdf->settings();
			settings.iterations = 50;
			settings.seeds = 5;
			settings.margin = .012f;
			settings.contactOffset = .003f;
			settings.tolerance = .0025f;
			settings.epsilon = settings.alpha = .001f;
			settings.cacheReplacementThreshold = .008f;
			sdf->setSettings(settings);
		}

		const auto& half = l.boardHalf;
		int boardShape = box(half.x, half.y, half.z);
		int boardSdf = sdf ? sdf->addShape(b4_SdfCollisionCUDA::BOX, {half.x,half.y,half.z},
			{-half.x,-half.y,-half.z,half.x,half.y,half.z}, {}) : -1;
		for (auto& pos : l.boards)
		{
			const float identity[] = {0,0,0,1};
			int id = pipeline.registerPhysicsInstance(0, &pos.x, identity, boardShape, 0, false);
			if (id < 0) throw std::runtime_error("board registration failed");
			narrow.getInternalData()->m_bodyBufferCPU->at(id).m_frictionCoeff = std::sqrt(.7f);
			if (sdf) sdf->setBodyShape(id,boardSdf);
		}

		int gearShape, gearSdf = -1;
		std::vector<int> pieces;
		if (sdf)
		{
			gearSdf = sdf->addGrid(g.grid.data(),g.dims,g.origin,g.spacing,b4_Span<const float>(g.seeds.data(),g.seeds.size()));
			gearShape = box(g.half[0]+.025f, g.half[1]+.025f, g.half[2]+.025f);
		}
		else
		{
			b4_AlignedObjectArray<b4_GpuChildShape> children;
			for (const auto& polygon : g.pieces())
			{
				pieces.push_back(prism(polygon,g.half[2]));
				children.push_back(child(pieces.back(),0));
			}
			gearShape = narrow.registerCompoundShape(&children);
		}
		for (int i = 0; i < l.singles; ++i)
			addGear(i, gearShape, gearSdf, g.mass, g.inertia, state);

		if (o.behind)
		{
			b4_AlignedObjectArray<b4_GpuChildShape> children;
			constexpr float h = depth/2;
			int compoundSdf = -1;
			if (sdf)
			{
				const float q = std::sqrt(.5f);
				const int shaft = sdf->addShape(b4_SdfCollisionCUDA::CYLINDER, {shaftRadius,h},
					{-shaftRadius,-h,-shaftRadius,shaftRadius,h,shaftRadius},{});
				compoundSdf = sdf->addCompound(b4_Span<const int>{gearSdf,gearSdf,shaft},
					b4_Span<const float>{0.f,0.f,h,0.f,0.f,0.f,1.f, 0.f,0.f,-h,0.f,0.f,0.f,1.f, 0.f,0.f,0.f,q,0.f,0.f,q});
				children.push_back(child(gearShape, h));
				children.push_back(child(gearShape,-h));
				children.push_back(child(box(shaftRadius,shaftRadius,h),0,b4_Quaternion(q,0,0,q)));
			}
			else
			{
				for (float z : {h,-h})
					for (int part : pieces) children.push_back(child(part,z));
				std::vector<Point> ring;
				for (int i = 0; i < 16; ++i)
					ring.push_back({float(shaftRadius*std::cos(i*pi/8)),float(shaftRadius*std::sin(i*pi/8))});
				children.push_back(child(prism(ring,h),0));
			}
			int compound = narrow.registerCompoundShape(&children);
			const float shaftMass = pi*shaftRadius*shaftRadius*depth;
			float inertia[3];
			for (int i = 0; i < 2; ++i)
				inertia[i] = 2*(g.inertia[i] + g.mass*h*h) + shaftMass*(3*shaftRadius*shaftRadius+depth*depth)/12;
			inertia[2] = 2*g.inertia[2] + .5f*shaftMass*shaftRadius*shaftRadius;
			for (int i = l.singles; i < int(l.gears.size()); ++i)
				addGear(i, compound, compoundSdf, 2*g.mass+shaftMass, inertia, state);
		}
		narrow.writeAllBodiesToGpu();
		broad.writeAabbsToGpu();
	}

	~Board()
	{
		cudaSetDevice(device);
		cudaStreamSynchronize(stream.handle);
	}

	static b4_GpuChildShape child(int shape, float z, b4_Quaternion q = b4_Quaternion(0,0,0,1))
	{
		b4_GpuChildShape c{};
		c.m_childPosition = b4_MakeVector3(0,0,z);
		c.m_childOrientation = q;
		c.m_shapeIndex = shape;
		return c;
	}

	int prism(const std::vector<Point>& polygon, float h)
	{
		std::vector<float> vertices;
		for (float z : {-h,h})
			for (auto p : polygon) vertices.insert(vertices.end(), {p[0],p[1],z});
		const float unit[] = {1,1,1,1};
		return narrow.registerConvexHullShape(vertices.data(), 3*sizeof(float), int(vertices.size()/3), unit);
	}

	int box(float x, float y, float z)
	{
		return prism({{-x,-y},{x,-y},{x,y},{-x,y}},z);
	}

	void addGear(int i, int proxy, int field, float mass, const float* inertia, const b4_RigidBodyData* state)
	{
		const auto& gear = layout.gears[i];
		const int id = layout.body(i);
		const auto pos = state ? state[id].m_pos : gear.center;
		const auto q = state ? state[id].m_quat : b4_Quaternion(0,0,std::sin(gear.angle()/2),std::cos(gear.angle()/2));
		if (pipeline.registerPhysicsInstance(mass, &pos.x, &q.x, proxy, 0, false) != id)
			throw std::runtime_error("gear registration failed");
		auto* data = narrow.getInternalData();
		auto& body = data->m_bodyBufferCPU->at(id);
		body.m_frictionCoeff = .12f;
		if (state)
		{
			body.m_linVel = state[id].m_linVel;
			body.m_angVel = state[id].m_angVel;
		}
		auto inv = b4_MakeVector3(1/inertia[0], 1/inertia[1], 1/inertia[2]);
		auto& tensor = data->m_inertiaBufferCPU->at(id);
		tensor.m_initInvInertia.setValue(inv.x,0,0,0,inv.y,0,0,0,inv.z);
		const b4_Matrix3x3 rotation(q);
		tensor.m_invInertiaWorld = rotation.scaled(inv) * rotation.transpose();
		if (sdf) sdf->setBodyShape(id,field);
		const float zero[] = {0,0,0}, axis[] = {0,0,1};
		const auto anchor = gear.center - layout.boards[gear.board];
		int hinge = pipeline.createHingeConstraint(id,gear.board,zero,&anchor.x,axis,axis,1e30f);
		pipeline.setJointSolver(hinge,B4_JOINT_SOLVER_PGS,options.iterations);
	}

	void step(bool collisions = true)
	{
		auto& profiler = b4_cuda_example::ProfileCollector::get();
		profiler.enterZone(sdf ? "SDF tooth contacts" : "Convex tooth contacts");
		b4_Contact4* external = nullptr;
		contacts = 0;
		if (collisions)
		{
			pipeline.computeAabbs();
			if (sdf)
				sdf->updateAabbs(layout.bodies(), narrow.getBodiesGpu(), pipeline.getWorldSpaceAabbsGpu(), stream.handle);
			int pairs = pipeline.computeOverlappingPairs();
			if (sdf)
			{
				contacts = sdf->compute(pairs,pipeline.getOverlappingPairsGpu(),narrow.getBodiesGpu(),
										pipeline.getWorldSpaceAabbsGpu(),stream.handle);
				external = static_cast<b4_Contact4*>(sdf->contacts());
			}
			else contacts = pipeline.computeContacts();
		}
		profiler.leaveZone();
		profiler.enterZone("Hinges and PGS");
		pipeline.solveJoints(options.dt());
		pipeline.solveAndIntegrate(contacts, external, options.dt());
		profiler.leaveZone();
	}

	void synchronize() { demo::check(cudaStreamSynchronize(stream.handle)); }
	const b4_RigidBodyData* readback()
	{
		narrow.readbackAllBodiesToCpu();
		return narrow.getBodiesCpu();
	}
};

// The mouse and the headless check use the same speed-limited point constraint.
struct GearDrag
{
	int uid = -1, index = -1;
	double angle = 0, target = 0, length = 0;

	b4_Vector3 point(const Board& board) const
	{
		return board.layout.gears[index].center +
			b4_MakeVector3(length*std::cos(angle), length*std::sin(angle), 0);
	}

	void start(Board& b, int i, double a, double r = .7*radius)
	{
		release(b);
		index = i;
		angle = target = a;
		length = std::clamp(r, .35*radius, .9*radius);
		const int id = b.layout.body(i), base = b.layout.gears[i].board;
		b4_RigidBodyData body;
		b.narrow.getInternalData()->m_bodyBufferGPU->copyToHostPointer(&body, 1, id);
		const auto pivot = b4_QuatRotate(body.m_quat.inverse(), point(b)-body.m_pos);
		const auto anchor = point(b) - b.layout.boards[base];
		uid = b.pipeline.createPoint2PointConstraint(id,base,&pivot.x,&anchor.x,1e30f);
		b.pipeline.setJointSolver(uid,B4_JOINT_SOLVER_PGS,b.options.iterations);
		b.pipeline.writeAllInstancesToGpu();
	}

	void advance(Board& b)
	{
		if (uid < 0) return;
		const double limit = 1.25*b.options.dt();
		angle += std::clamp(std::remainder(target-angle, 2*pi), -limit, limit);
		const auto anchor = point(b) - b.layout.boards[b.layout.gears[index].board];
		b.pipeline.setConstraintPivotB(uid,&anchor.x);
	}

	void release(Board& b)
	{
		if (uid >= 0) b.pipeline.removeConstraintByUid(uid);
		uid = index = -1;
	}
};
} // namespace gears
