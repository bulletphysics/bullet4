// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "RenderBoxesOptions.h"
#include "demo_physics.h"
#include <memory>
#include <numeric>
#include <vector>

#include "bullet4/broadphase/gpu_parallel_linear_bvh_broadphase_cuda.h"
#include "bullet4/broadphase/gpu_sap_broadphase_cuda.h"
#include "bullet4/narrowphase/kernels/sat_clip_hull_contacts_cuda.h"
#include "bullet4/rigidbody/gpu_narrow_phase_cuda.h"
#include "bullet4/rigidbody/gpu_narrow_phase_internal_data_cuda.h"
#include "bullet4/rigidbody/gpu_pgs_contact_solver_cuda.h"
#include "bullet4/rigidbody/gpu_rigid_body_pipeline_cuda.h"
#include "bullet4/collision/narrow_phase/raycast_info.h"

#ifndef B4_CPU
#include "seam_exchange_cuda.h"
#endif

namespace boxes
{
using demo::check;
using demo::Stream;
using demo::configFor;

// The global body index is one-based, with Z varying fastest.
inline b4_Vector3 initialPosition(const Options& o, int id)
{
	if (id == 0) return b4_MakeVector3(0, -o.ground(), 0);
	const int row = (id - 1) / o.z;
	const int i = row / o.y, j = row % o.y, k = (id - 1) % o.z;
	const int offset = (j + 1) & 1;
	return b4_MakeVector3((offset + i*2.2) * o.scale, (1 + j*2.0) * o.scale, (offset + k*2.2) * o.scale);
}

struct Band
{
	int first = 0, count = 0;
	double cut = 0;
	bool left = false;
	b4_CudaArray<unsigned char> owners;
	b4_CudaArray<b4_RigidBodyData> scratch;
	cudaEvent_t copied = nullptr;
	~Band() { if (copied) cudaEventDestroy(copied); }
};

// Each GPU simulates a slab, with duplicate bodies near the neighbouring cuts.
// The shared ranges are contiguous and ordered identically on both devices.
struct Slab
{
	int device;
	std::vector<int> ids;
	int constraint = -1;
	Stream stream;
	b4_Config config;
	b4_GpuNarrowPhaseCUDA narrow;
	std::unique_ptr<b4_GpuBroadphaseInterfaceCUDA> broad;
	b4_GpuRigidBodyPipelineCUDA pipeline;
	Band lower, upper;
	b4_CudaArray<float4> packed;
	cudaEvent_t stepped = nullptr;

	Slab(const Options& o, int gpu, std::vector<int> members, const b4_RigidBodyData* previous)
		: device(gpu), ids(std::move(members)), config(configFor(int(ids.size()) - 1)), narrow(config, stream.handle),
		  broad(o.broadphase == "lbvh" ? b4_GpuParallelLinearBvhBroadphaseCUDA::CreateFunc(stream.handle)
									   : new b4_GpuSapBroadphaseCUDA(stream.handle)),
		  pipeline(&narrow, broad.get(), config, stream.handle)
	{
		const float gravity[] = {0, -9.8f, 0};
		pipeline.setGravity(gravity);
		pipeline.setSolverType(o.solver == "primal_newton" ? B4_SOLVER_PRIMAL_NEWTON :
							   o.solver == "dvi" ? B4_SOLVER_DVI : B4_SOLVER_PGS);
		pipeline.setBodyRegistrationMargin(0.01f * o.scale);
		pipeline.setBatchCellSize(o.cell * o.scale);
		pipeline.setSolverGridDimensions(o.grid[0], o.grid[1], o.grid[2]);
		pipeline.setBatchingMode(o.batching == "parallel" ? B4_BATCHING_PARALLEL :
								 o.batching == "serial" ? B4_BATCHING_SERIAL_PORT : B4_BATCHING_LEGACY_RACY);
		pipeline.setSortContactsForDeterminism(o.sort);
		pipeline.setNumSolverIterations(o.iterations);
		pipeline.setInertiaModel(o.inertia == "aabb" ? B4_INERTIA_AABB : B4_INERTIA_EXACT);

		auto* solver = pipeline.getPgsContactSolver();
		auto pgs = solver->getOptions();
		pgs.manifoldModel = pgs.warmStarting = !o.classic;
		pgs.substeps = o.classic ? 1 : o.solverSubsteps;
		pgs.pushIterations = o.pushIterations;
		pgs.relaxIterations = o.relaxIterations;
		pgs.nesterov = o.nesterov;
		pgs.linearSlop = 0.005f * o.scale;
		pgs.warmStartTolerance = 0.05f * o.scale;
		pgs.pushPassFriction = o.pushFriction;
		pgs.persistentContacts = o.persistent;
		solver->setOptions(pgs);

		auto cube = [&](float half) {
			const float vertices[8][4] = {
				{-1,-1,-1,0}, {1,-1,-1,0}, {1,1,-1,0}, {-1,1,-1,0},
				{-1,-1, 1,0}, {1,-1, 1,0}, {1,1, 1,0}, {-1,1, 1,0}};
			const float scale[] = {half, half, half, 1};
			return narrow.registerConvexHullShape(vertices[0], sizeof(vertices[0]), 8, scale);
		};
		int floor = cube(o.ground());
		int box = cube(o.scale);
		for (int id : ids)
		{
			auto pos = previous ? previous[id].m_pos : initialPosition(o, id);
			auto orn = previous ? previous[id].m_quat : b4_Quaternion(0, 0, 0, 1);
			int local = pipeline.registerPhysicsInstance(id ? 1 : 0, &pos.x, &orn.x, id ? box : floor, 0, false);
			if (local < 0) throw std::runtime_error("box registration failed");
			auto& body = narrow.getInternalData()->m_bodyBufferCPU->at(local);
			body.m_frictionCoeff = std::sqrt(0.7f);
			if (previous)
			{
				body.m_linVel = previous[id].m_linVel;
				body.m_angVel = previous[id].m_angVel;
			}
		}
		narrow.writeAllBodiesToGpu();
		broad->writeAabbsToGpu();
		pipeline.setUseStepGraph(!o.profile);
		check(cudaEventCreateWithFlags(&stepped, cudaEventDisableTiming));
	}

	~Slab()
	{
		cudaSetDevice(device);
		cudaStreamSynchronize(stream.handle);
		cudaEventDestroy(stepped);
	}

	void select() const { check(cudaSetDevice(device)); }
	void synchronize() { select(); check(cudaStreamSynchronize(stream.handle)); }

#ifndef B4_CPU
	void prepare(Band& band, int first, int count, double cut, bool left, int other, bool peer)
	{
		if (!count) return;
		select();
		int available;
		check(cudaDeviceCanAccessPeer(&available, device, other));
		if (peer && available)
		{
			auto result = cudaDeviceEnablePeerAccess(other, 0);
			if (result == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
			else check(result);
		}
		band.first = first;
		band.count = count;
		band.cut = cut;
		band.left = left;
		band.scratch.resize(count);
		band.owners.resize(count);
		std::vector<unsigned char> owned(count);
		for (int i = 0; i < count; ++i)
			owned[i] = (narrow.getBodiesCpu()[first+i].m_pos.x < cut) == left;
		band.owners.copyFromHostPointer(owned.data(), count);
		check(cudaEventCreateWithFlags(&band.copied, cudaEventDisableTiming));
	}

	void pull(Band& band, Slab& other, Band& from)
	{
		if (!band.count) return;
		select();
		check(cudaStreamWaitEvent(stream.handle, other.stepped));
		check(cudaMemcpyPeerAsync(band.scratch.getDeviceBuffer(), device, other.narrow.getBodiesGpu() + from.first,
								  other.device, band.count * sizeof(b4_RigidBodyData), stream.handle));
		check(cudaEventRecord(band.copied, stream.handle));
	}

	void merge(Band& band, Band& other)
	{
		if (!band.count) return;
		select();
		// Neither side can overwrite its records until the other has read them.
		check(cudaStreamWaitEvent(stream.handle, other.copied));
		b4_cuda::SeamMerge(reinterpret_cast<unsigned char*>(narrow.getBodiesGpu() + band.first),
			reinterpret_cast<unsigned char*>(band.scratch.getDeviceBuffer()), band.owners.getDeviceBuffer(),
			band.count, sizeof(b4_RigidBodyData), offsetof(b4_RigidBodyData, m_pos), band.cut, stream.handle, band.left);
	}
#endif
};

inline std::vector<int> devicesFor(std::string spec)
{
#ifdef B4_CPU
	return {0};
#else
	int count;
	check(cudaGetDeviceCount(&count));
	if (spec == "cuda") spec = "0";
	if (spec == "both") spec = "0,1";
	if (spec.compare(0, 5, "cuda:") == 0) spec.erase(0, 5);
	std::vector<int> result;
	if (spec == "all")
	{
		result.resize(count);
		std::iota(result.begin(), result.end(), 0);
	}
	else
	{
		for (size_t begin = 0;;)
		{
			size_t sep = spec.find_first_of("+,", begin);
			const char* end = spec.data() + std::min(sep, spec.size());
			int gpu;
			auto parsed = std::from_chars(spec.data() + begin, end, gpu);
			if (parsed.ec != std::errc() || parsed.ptr != end || gpu < 0 || gpu >= count)
				throw std::invalid_argument("invalid GPU selection: " + spec);
			result.push_back(gpu);
			if (sep == std::string::npos) break;
			begin = sep + 1;
		}
		std::sort(result.begin(), result.end());
		result.erase(std::unique(result.begin(), result.end()), result.end());
	}
	if (result.empty()) throw std::runtime_error("no CUDA devices found");
	return result;
#endif
}

struct World
{
	const Options& options;
	std::vector<std::unique_ptr<Slab>> parts;
	std::vector<b4_RigidBodyData> gathered;
	std::vector<int> devices;
	int tick = 0, generation = 0;
	bool cycle = false;

	explicit World(const Options& o) : options(o)
	{
		for (auto& move : o.moves) devicesFor(move.second);
		build(devicesFor(o.gpus), nullptr);
	}

	void build(const std::vector<int>& targets, const b4_RigidBodyData* previous)
	{
		const int n = options.boxes(), k = int(targets.size());
		std::vector<std::vector<int>> members(k, std::vector<int>{0});
		std::vector<double> cuts;
		std::vector<std::vector<int>> shared(k - 1);
		if (k == 1)
		{
			members[0].resize(n + 1);
			std::iota(members[0].begin(), members[0].end(), 0);
		}
		else
		{
			const double halo = options.halo * options.scale;
			auto x = [&](int id) -> float {
				return previous ? previous[id].m_pos.x : initialPosition(options, id).x;
			};
			std::vector<float> sorted;
			sorted.reserve(n);
			for (int id = 1; id <= n; ++id) sorted.push_back(x(id));
			std::sort(sorted.begin(), sorted.end());
			for (int i = 1; i < k; ++i)
			{
				double t = double(n - 1) * i / k;
				int lo = int(t);
				double cut = sorted[lo] + (t - lo) * (sorted[int(std::ceil(t))] - sorted[lo]);
				if (!cuts.empty() && cut - cuts.back() <= 2 * halo)
					throw std::invalid_argument("scene too narrow for this many GPUs and halo width");
				cuts.push_back(cut);
			}
			for (int id = 1; id <= n; ++id)
			{
				double p = x(id);
				int side = int(std::upper_bound(cuts.begin(), cuts.end(), p) - cuts.begin());
				if (side && p - cuts[side - 1] < halo) shared[side - 1].push_back(id);
				else if (side < k - 1 && cuts[side] - p < halo) shared[side].push_back(id);
				else members[side].push_back(id);
			}
			for (int i = 0; i + 1 < k; ++i)
			{
				auto& ids = shared[i];
				members[i].insert(members[i].end(), ids.begin(), ids.end());
				members[i+1].insert(members[i+1].begin()+1, ids.begin(), ids.end());
			}
		}
		parts.clear();
		devices = targets;
		for (int i = 0; i < k; ++i)
		{
			check(cudaSetDevice(devices[i]));
			parts.emplace_back(std::make_unique<Slab>(options, devices[i], std::move(members[i]), previous));
#ifndef B4_CPU
			cudaDeviceProp properties;
			check(cudaGetDeviceProperties(&properties, devices[i]));
			std::printf("GPU %d (%s): %zu boxes including shared bodies\n", devices[i], properties.name, parts[i]->ids.size()-1);
#endif
		}
#ifndef B4_CPU
		for (int i = 0; i + 1 < k; ++i)
		{
			Slab& a = *parts[i];
			Slab& b = *parts[i+1];
			int count = int(shared[i].size());
			a.prepare(a.upper, int(a.ids.size()) - count, count, cuts[i], true, b.device, options.peer);
			b.prepare(b.lower, 1, count, cuts[i], false, a.device, options.peer);
			std::printf("GPU %d / GPU %d: cut at x=%g, %d shared boxes\n", a.device, b.device, cuts[i], count);
		}
#endif
		++generation;
	}

	bool moveIfRequested()
	{
		auto move = options.moves.find(tick++);
		if (!cycle && move == options.moves.end()) return false;
		std::vector<int> next;
		if (cycle)
		{
			cycle = false;
			auto all = devicesFor("all");
			if (devices.size() > 1) next = {0};
			else if (devices.front() + 1 < int(all.size())) next = {devices.front() + 1};
			else next = all;
		}
		else next = devicesFor(move->second);
		if (next == devices) return false;
		std::printf("Moving simulation at frame %d\n", tick - 1);
		auto* state = readback();
		// A single device's readback belongs to that slab, which build() replaces.
		if (parts.size() == 1) gathered.assign(state, state + options.boxes() + 1);
		build(next, gathered.data());
		return true;
	}

	void advance()
	{
		for (int s = 0; s < options.substeps; ++s)
		{
			for (auto& p : parts)
			{
				p->select();
				p->pipeline.stepSimulation(options.dt());
				if (parts.size() > 1) check(cudaEventRecord(p->stepped, p->stream.handle));
			}
#ifndef B4_CPU
			for (size_t i = 1; i < parts.size(); ++i)
			{
				Slab& a = *parts[i-1];
				Slab& b = *parts[i];
				a.pull(a.upper, b, b.lower);
				b.pull(b.lower, a, a.upper);
				a.merge(a.upper, b.lower);
				b.merge(b.lower, a.upper);
			}
#endif
		}
	}

	void synchronize()
	{
		for (auto& part : parts) part->synchronize();
	}

	const b4_RigidBodyData* readback()
	{
		if (parts.size() > 1) gathered.resize(options.boxes()+1);
		for (auto& part : parts)
		{
			part->select();
			part->narrow.readbackAllBodiesToCpu();
			auto* bodies = part->narrow.getBodiesCpu();
			if (parts.size() == 1) return bodies;
			for (size_t i = 0; i < part->ids.size(); ++i) gathered[part->ids[i]] = bodies[i];
		}
		return gathered.data();
	}

	void report()
	{
		auto* bodies = readback();
		int contacts = 0, strays = 0;
		size_t bytes = 0;
		for (auto& part : parts)
		{
			part->select();
			contacts += part->narrow.getNumContactsGpu();
			bytes += 2 * part->upper.count * sizeof(b4_RigidBodyData);
			if (parts.size() == 1) continue;
			for (size_t j = 1 + part->lower.count; j < part->ids.size() - part->upper.count; ++j)
			{
				float x = bodies[part->ids[j]].m_pos.x;
				double half = 0.5 * options.halo * options.scale;
				if ((part->lower.count && std::abs(x - part->lower.cut) < half) ||
					(part->upper.count && std::abs(x - part->upper.cut) < half)) ++strays;
			}
		}
		if (parts.size() > 1)
			std::printf("seam exchange: %.2f MB/frame, strays: %d\n", bytes * 1e-6 * options.substeps, strays);
		float low = bodies[1].m_pos.y, high = low;
		double sum = 0, speedSquared = 0;
		int below = 0;
		for (int i = 1; i <= options.boxes(); ++i)
		{
			const auto& p = bodies[i].m_pos;
			if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z))
				throw std::runtime_error("non-finite box position");
			low = std::min(low, p.y);
			high = std::max(high, p.y);
			sum += p.y;
			const auto& v = bodies[i].m_linVel;
			speedSquared += double(v.x) * v.x + double(v.y) * v.y + double(v.z) * v.z;
			below += p.y < 0;
		}
		std::printf("box height: min %.3f max %.3f mean %.3f; centres below floor: %d; contacts %d\n",
					low, high, sum / options.boxes(), below, contacts);
		if (!std::isfinite(speedSquared)) throw std::runtime_error("non-finite box velocities");
		std::printf("final RMS box speed: %.6f m/s\n", std::sqrt(speedSquared / options.boxes()));
	}
};

} // namespace boxes
