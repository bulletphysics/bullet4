// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
b4_DatSdfCUDA: the SDF DAT's host side over the kernels of kernels/b4_DatSdfKernelsCUDA.cu and
kernels/b4_DatKernelsCUDA.cu, launch for launch in the order of the Warp prototype they were ported from (its
_after_motion, _resolve_levels and the convex DAT's resolve, b4_DatCUDA) - but with no count read back: where the
prototype read a count to size a launch or to skip one, the launch covers the room and reads the count on the device,
or is gated (b4_DatSdfKernelsCUDA.h).
*/
//	(first: b4_CudaArray's b4_Scalar.h defines the b4_Sin and b4_Cos that b4_CudaMath.h would make macros)
#include "bullet4/parallel/async_counts_cuda.h"
#include "bullet4/parallel/cuda_graph_region_cuda.h"

#include "dat_sdf_cuda.h"

#include "bullet4/common/array.h"
#include "bullet4/common/status.h"
#include "kernels/dat_kernels_cuda.h"
#include "kernels/dat_sdf_kernels_cuda.h"

#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstring>

namespace
{
bool check(cudaError_t e, const char* what)
{
	if (e != cudaSuccess)
	{
		b4_ReportErrorf(B4_ERR_CUDA, "b4_DatSdfCUDA: %s: %s", what, cudaGetErrorString(e));
		return false;
	}
	return true;
}

template <class T>
void alloc(T*& p, size_t n)
{
	check(cudaMalloc(reinterpret_cast<void**>(&p), std::max<size_t>(n, 1) * sizeof(T)), "cudaMalloc");
}

template <class T>
void allocZero(T*& p, size_t n)
{
	alloc(p, n);
	check(cudaMemset(p, 0, std::max<size_t>(n, 1) * sizeof(T)), "cudaMemset");
}

template <class T>
void release(T*& p)
{
	if (p)
	{
		if (b4_Capturing())
			b4_DeferFreeCUDA(p);  //	(a graph being captured may still use it)
		else
			cudaFree(p);
	}
	p = nullptr;
}

template <class T>
void zero(T* p, size_t n, cudaStream_t stream)
{
	if (n)
		check(cudaMemsetAsync(p, 0, n * sizeof(T), stream), "cudaMemsetAsync");
}

//	xyz triples as float4s (w unused), uploaded
b4_cuFloat4* uploadPoints(const float* xyz, int n)
{
	b4_Array<b4_cuFloat4> v((size_t)std::max(n, 1));
	for (int i = 0; i < n; i++)
		v[(size_t)i] = b4_cuMakeFloat4(xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2], 0.f);
	b4_cuFloat4* p = nullptr;
	alloc(p, v.size());
	check(cudaMemcpy(p, v.data(), v.size() * sizeof(b4_cuFloat4), cudaMemcpyHostToDevice), "upload points");
	return p;
}

//	(FNV-1a over a step's inputs: a CUDA graph of afterStep's launches holds while they are the same)
struct Key
{
	unsigned long long h = 1469598103934665603ull;
	template <class T>
	Key& operator<<(const T& v)
	{
		unsigned char bytes[sizeof(T)];
		std::memcpy(bytes, &v, sizeof(T));
		for (unsigned char c : bytes)
			h = (h ^ c) * 1099511628211ull;
		return *this;
	}
};

constexpr int kMaxRounds = 8;
constexpr int kInitialRoom = 1 << 20;  //	point pairs (168 MB) before any count says how many a step finds
}  // namespace

struct b4_DatSdfCUDA::Impl
{
	using Step = b4_cuda::dat::sdf::Step;

	int numBodies = 0, device = 0, worlds = 0;
	b4_cuda::dat::sdf::Shapes shapes{};
	float* grid = nullptr;
	b4_cuFloat4 *points = nullptr, *tablePoints = nullptr, *measure = nullptr;
	int* cand = nullptr;
	int numMeasure = 0;

	//	per body: the convex DAT's (pos0 ... isoBody: the bound) and the SDF DAT's
	b4_cuda::dat::BodyBuffers b{};
	b4_cuda::dat::sdf::Bodies sb{};
	b4_cuFloat4 *pos0 = nullptr, *quat0 = nullptr, *candPos = nullptr, *candQuat = nullptr, *candVel = nullptr,
				 *fbPos = nullptr, *fbQuat = nullptr, *endPos = nullptr, *endQuat = nullptr, *fbVel = nullptr,
				 *active = nullptr;
	float *bodyT = nullptr, *lastMotion = nullptr, *radius = nullptr, *bound = nullptr, *jump = nullptr,
		  *motion = nullptr, *partner = nullptr, *partnerPrev = nullptr, *worldMotion = nullptr;
	unsigned long long* bodyKey = nullptr;
	int *projected = nullptr, *fallback = nullptr, *level = nullptr, *nActive = nullptr, *lsEmax = nullptr,
		*bodyWorld = nullptr, *roundsFailed = nullptr, *unresolved = nullptr, *worldFailed = nullptr, *hold = nullptr;
	long long* lsSums = nullptr;

	//	per candidate pair, and per side of one (2 a pair) and group of a side's samples
	b4_cuda::dat::sdf::Candidates cand_{};
	int *nearFlags = nullptr, *nearScan = nullptr, *near = nullptr;
	float *budget = nullptr, *pairMin = nullptr, *spent = nullptr;
	long long* candUp = nullptr;
	b4_cuda::dat::sdf::Sides sides{};
	int group = 0;      //	the sides' masks are laid out for this group size,
	int checkRoom = 0;  //	and this many checked pairs (sides.room)
	int reservedChecks = 0;

	//	point pairs: the convex DAT's pairs and plane sides, over 2 points per pair; room for `room`
	int room = 0, reserved = 0;
	b4_cuda::dat::PairBuffers pairs{};
	b4_cuda::dat::PlaneBuffers planes{};
	b4_cuFloat4* pts = nullptr;

	void* scratch = nullptr;
	size_t scratchBytes = 0;

	//	accumulated until takeStats (but the failures, per step)
	struct Counters
	{
		int failures[kMaxRounds];
		int stats[5];
		float minT;
		int reasons[2];
		int dropped;         //	point pairs past their room
		int droppedChecks;   //	checked pairs past the sides' room
	};
	Counters* counters = nullptr;
	Step* step = nullptr;  //	this step's device ints

	struct Found
	{
		int found, checked;
	};
	b4_AsyncCountsCUDA<Found> found;  //	the point pairs steps found, read back without waiting
	b4_CudaGraphRegionCUDA graph;
	bool useGraph = true;
	cudaStream_t inner[3] = {};  //	the conditional bodies' captures, a stream per depth (runIf)

	//	(the point pairs' points as the convex kernels' vertices: a run per side, no shapes - placePlanes and
	//	planeExcess read only the runs)
	b4_cuda::dat::Hulls pointHulls() const { return {nullptr, nullptr, nullptr, pts, nullptr}; }

	//	The sides' masks and offsets for samples in groups of `g` (a group's bits in one mask), for `checks` checked
	//	pairs (at most every candidate pair, and as many as an int counts the groups of).
	void layoutSides(int g, int checks)
	{
		const int per = b4_cuda::dat::sdf::groups(shapes, g);
		checks = (int)std::min<long long>(std::min(checks, shapes.numCand), INT_MAX / (2LL * std::max(per, 1)));
		if (g == group && checks <= checkRoom)
			return;
		checks = std::max(checks, checkRoom);
		const long long groups = 2LL * checks * per;
		release(sides.masks);
		release(sides.offset);
		alloc(sides.masks, (size_t)groups);
		alloc(sides.offset, (size_t)groups);
		group = g;
		checkRoom = checks;
		sides.room = checks;
	}
	//	Room for n point pairs (at least).
	void growPairs(int n)
	{
		if (n <= room)
			return;
		freePairs();
		room = n;
		alloc(pairs.body, 8 * (size_t)room);
		alloc(pairs.n, room);
		alloc(pairs.overlap, room);
		alloc(pairs.share, room);
		alloc(pts, 2 * (size_t)room);
		alloc(planes.body, 2 * (size_t)room);
		alloc(planes.n, 2 * (size_t)room);
		alloc(planes.limit, 2 * (size_t)room);
		alloc(planes.start, 2 * (size_t)room);
		alloc(planes.end, 2 * (size_t)room);
		alloc(planes.child, 2 * (size_t)room);
		alloc(planes.excess, 2 * (size_t)room);
	}
	//	The room the found counts of earlier steps (and reservePointPairs) ask for, grown before the launches.
	void followCounts(int g)
	{
		int most = reserved, checks = reservedChecks;
		found.poll([&](const Found& f) {
			most = std::max(most, f.found);
			checks = std::max(checks, f.checked);
		});
		if (most > room)
			growPairs((int)std::min<long long>((long long)most + most / 2 + 1024, INT_MAX / 8));
		layoutSides(g, checks > checkRoom ? checks + checks / 2 + 64 : checkRoom);
	}
	void freePairs()
	{
		release(pairs.body);
		release(pairs.n);
		release(pairs.overlap);
		release(pairs.share);
		release(pts);
		release(planes.body);
		release(planes.n);
		release(planes.limit);
		release(planes.start);
		release(planes.end);
		release(planes.child);
		release(planes.excess);
		room = 0;
	}
	~Impl()
	{
		freePairs();
		for (b4_cuFloat4** p : {&points, &tablePoints, &measure, &pos0, &quat0, &candPos, &candQuat, &candVel,
								 &fbPos, &fbQuat, &endPos, &endQuat, &fbVel, &active})
			release(*p);
		for (float** p : {&grid, &bodyT, &lastMotion, &radius, &bound, &jump, &motion, &partner, &partnerPrev,
						  &worldMotion, &budget, &pairMin, &spent})
			release(*p);
		for (int** p : {&cand, &projected, &fallback, &level, &nActive, &lsEmax, &unresolved, &worldFailed,
						&bodyWorld, &roundsFailed, &hold, &nearFlags, &nearScan, &near, &sides.count, &sides.scan})
			release(*p);
		release(sides.masks);
		release(sides.offset);
		release(bodyKey);
		release(lsSums);
		release(candUp);
		release(scratch);
		release(counters);
		release(step);
		for (cudaStream_t& st : inner)
			if (st)
				cudaStreamDestroy(st);
	}

	void launches(b4_cuRigidBodyData* bodies, float dt, const Settings& s, cudaStream_t stream);
	void resolveLevels(b4_cuRigidBodyData* bodies, const Settings& s, cudaStream_t stream);
	void resolveRounds(b4_cuRigidBodyData* bodies, float dt, const Settings& s, cudaStream_t stream);
};

b4_DatSdfCUDA::b4_DatSdfCUDA(int numBodies, const Shapes& s, const float* radius) : m_impl(new Impl)
{
	Impl& m = *m_impl;
	if (s.nx < 2 || s.ny < 2 || s.nz < 2)
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "b4_DatSdfCUDA: the grid needs at least 2 values a side");
		return;
	}
	if (s.numTablePoints > s.numPoints)
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "b4_DatSdfCUDA: more table samples than plate samples");
		return;
	}
	check(cudaGetDevice(&m.device), "cudaGetDevice");
	m.numBodies = numBodies;
	m.worlds = std::max(s.worlds, 1);
	const size_t gridValues = (size_t)s.nx * s.ny * s.nz;
	alloc(m.grid, gridValues);
	check(cudaMemcpy(m.grid, s.grid, gridValues * sizeof(float), cudaMemcpyHostToDevice), "upload the grid");
	m.points = uploadPoints(s.points, s.numPoints);
	m.tablePoints = uploadPoints(s.tablePoints, s.numTablePoints);
	m.measure = uploadPoints(s.measure, s.numMeasure);
	m.numMeasure = s.numMeasure;
	alloc(m.cand, 2 * (size_t)s.numCand);
	if (s.numCand)
		check(cudaMemcpy(m.cand, s.cand, 2 * (size_t)s.numCand * sizeof(int), cudaMemcpyHostToDevice),
			  "upload the candidates");
	m.shapes = {m.grid, s.nx, s.ny, s.nz, s.origin[0], s.origin[1], s.origin[2], s.voxel, s.half[0], s.half[1],
				s.half[2], m.points, s.numPoints, m.tablePoints, s.numTablePoints, m.cand, s.numCand,
				s.firstPlate, std::max(s.perWorld, 1), s.plateRadius};

	const size_t n = numBodies;
	for (b4_cuFloat4** p : {&m.pos0, &m.quat0, &m.candPos, &m.candQuat, &m.candVel, &m.fbPos, &m.fbQuat,
							 &m.endPos, &m.endQuat, &m.fbVel})
		allocZero(*p, n);
	allocZero(m.active, 2 * n);
	for (float** p : {&m.bodyT, &m.lastMotion, &m.radius, &m.bound, &m.jump, &m.motion, &m.partner,
					  &m.partnerPrev})
		allocZero(*p, n);
	for (int** p : {&m.projected, &m.fallback, &m.level, &m.nActive, &m.lsEmax, &m.hold})
		allocZero(*p, n);
	allocZero(m.bodyKey, n);
	allocZero(m.lsSums, 9 * n);  //	(zero between pushes: lsApply clears what it applied)
	allocZero(m.worldMotion, m.worlds);
	allocZero(m.unresolved, m.worlds);
	allocZero(m.worldFailed, m.worlds);
	allocZero(m.roundsFailed, m.worlds);  //	(the convex DAT's rounds: per table, a body still fell back in the last)
	{
		b4_Array<int> world(std::max<size_t>(n, 1), 0);  //	a table's own index, a plate's table
		for (int b = 0; b < numBodies; b++)
			world[(size_t)b] = b < s.firstPlate ? b : (b - s.firstPlate) / std::max(s.perWorld, 1);
		for (int b = 0; b < numBodies; b++)
			if (world[(size_t)b] >= m.worlds)
			{
				b4_ReportError(B4_ERR_INVALID_ARG, "b4_DatSdfCUDA: more bodies than worlds x perWorld plates");
				return;
			}
		alloc(m.bodyWorld, world.size());
		check(cudaMemcpy(m.bodyWorld, world.data(), world.size() * sizeof(int), cudaMemcpyHostToDevice),
			  "upload worlds");
	}
	if (n)
		check(cudaMemcpy(m.radius, radius, n * sizeof(float), cudaMemcpyHostToDevice), "upload radii");

	const size_t c = s.numCand;
	for (int** p : {&m.nearFlags, &m.nearScan, &m.near})
		allocZero(*p, c);
	allocZero(m.pairMin, c);
	allocZero(m.spent, c);
	allocZero(m.candUp, c);
	alloc(m.budget, c);
	const b4_Array<float> unknown(std::max<size_t>(c, 1), -1.0e30f);  //	(no budget yet)
	check(cudaMemcpy(m.budget, unknown.data(), unknown.size() * sizeof(float), cudaMemcpyHostToDevice),
		  "upload budgets");
	allocZero(m.sides.count, 2 * c);
	allocZero(m.sides.scan, 2 * c);

	alloc(m.counters, 1);
	Impl::Counters host{};
	host.minT = 1.f;
	check(cudaMemcpy(m.counters, &host, sizeof(Impl::Counters), cudaMemcpyHostToDevice), "upload counters");
	allocZero(m.step, 1);
	m.scratchBytes = std::max<size_t>(std::max(b4_cuda::dat::sdf::scanBytes(std::max<int>(int(c), 1)),
											   b4_cuda::dat::sdf::scanBytes(std::max<int>(int(2 * c), 1))),
									  1);
	check(cudaMalloc(&m.scratch, m.scratchBytes), "cudaMalloc");
	m.growPairs(kInitialRoom);
	m.reservedChecks = std::min(s.numCand, std::max(1024, 64 * m.worlds));  //	(then as the counts say)
#ifndef B4_CPU
	for (cudaStream_t& st : m.inner)
		check(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "cudaStreamCreate");
#endif

	m.b = {m.pos0, m.quat0, m.bodyT, m.candPos, m.candQuat, m.candVel, m.bodyKey, m.projected,
		   m.lastMotion, m.fallback, m.fbPos, m.fbQuat, m.radius, m.bound, m.bodyWorld, m.roundsFailed};
	m.sb = {m.bound, m.jump, m.motion, m.partner, m.partnerPrev, m.endPos, m.endQuat, m.level, m.fbVel,
			m.active, m.nActive, m.lsSums, m.lsEmax, m.worldMotion, m.unresolved, m.worldFailed, m.hold};
	m.cand_ = {m.nearFlags, m.nearScan, m.near, m.budget, m.pairMin, m.spent, m.candUp};
}

b4_DatSdfCUDA::~b4_DatSdfCUDA() { delete m_impl; }

int b4_DatSdfCUDA::numBodies() const { return m_impl->numBodies; }
int b4_DatSdfCUDA::numCand() const { return m_impl->shapes.numCand; }
int b4_DatSdfCUDA::device() const { return m_impl->device; }

void b4_DatSdfCUDA::keepStart(const b4_cuRigidBodyData* bodies, cudaStream_t stream)
{
	b4_cuda::dat::keepStart(m_impl->numBodies, bodies, m_impl->b, stream);
}

void b4_DatSdfCUDA::setUseCudaGraph(bool on)
{
	m_impl->useGraph = on;
	if (!on)
		m_impl->graph.reset();
}
unsigned long long b4_DatSdfCUDA::graphCaptures() const { return m_impl->graph.getNumCaptures(); }
unsigned long long b4_DatSdfCUDA::graphReplays() const { return m_impl->graph.getNumReplays(); }

void b4_DatSdfCUDA::reservePointPairs(int count)
{
	if (count < 0)
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "b4_DatSdfCUDA::reservePointPairs: a negative count");
		return;
	}
	m_impl->reserved = std::max(m_impl->reserved, count);
	m_impl->growPairs(count);
}
int b4_DatSdfCUDA::pointPairRoom() const { return m_impl->room; }

void b4_DatSdfCUDA::afterStep(b4_cuRigidBodyData* bodies, float dt, const Settings& s, cudaStream_t stream)
{
	Impl& m = *m_impl;
	//	everything allocated before the launches (a CUDA graph holds them; none may allocate)
	const int group = std::max(1, std::min(32, s.group));
	m.followCounts(group);
	Key key;
	key << bodies << dt << s.gamma << s.skin << s.samples << s.slack << s.floor << s.clearance << s.shareLo
		<< s.tableMotion << s.partnerScale << s.partnerHops << group << s.maxReach << s.cap << s.tol << s.levels
		<< s.maxLevels << s.levelPasses << s.activeSet << s.projector << s.lsWeighted << s.project << s.passes
		<< s.rounds << s.displacement << s.motionHistory << s.perTable << m.room << m.pairs.body << m.planes.body
		<< m.pts << m.sides.masks << m.sides.offset << m.checkRoom;
	m.graph.runCached(stream, m.useGraph, key.h, [&]() { m.launches(bodies, dt, s, stream); });
	//	(outside the graph, which a replay would leave writing the same record)
	using Counts = b4_AsyncCountsCUDA<Impl::Found>;
	m.found.issue(stream, {Counts::field(offsetof(Impl::Found, found), &m.step->found),
						   Counts::field(offsetof(Impl::Found, checked), &m.step->checked)});
}

//	cull "motion": bounds from the step's motion, the pairs whose budgets ran out checked, their samples within reach
//	paired, and the levels - each part only where the one before left something to do (runIf: in the CUDA graph a
//	conditional node; the CPU engine, the gate read).
void b4_DatSdfCUDA::Impl::launches(b4_cuRigidBodyData* bodies, float dt, const Settings& s, cudaStream_t stream)
{
	using namespace b4_cuda::dat::sdf;
	const int n = numBodies, c = shapes.numCand;
	const int fp = shapes.firstPlate, per = shapes.perWorld;
	zero(step, 1, stream);
	zero(worldMotion, worlds, stream);
	bodyMotion(n, bodies, b, sb, fp, per, step, stream);
	zero(partner, n, stream);
	if (s.partnerScale != 0.f)  //	(hops through the stack, double-buffered)
		for (int hop = 0; hop < std::max(1, s.partnerHops); hop++)
		{
			if (n)
				check(cudaMemcpyAsync(partnerPrev, partner, n * sizeof(float), cudaMemcpyDeviceToDevice, stream),
					  "copy");
			partnerMotion(shapes, cand_, sb, stream);
		}
	bodyBounds(n, bodies, b, sb, s.slack, s.floor, s.cap, s.tableMotion, s.partnerScale, fp, per, step, stream);
	pairBudget(shapes, b, sb, cand_, s.clearance, s.maxReach, stream);
	inclusiveScan(scratch, scratchBytes, nearFlags, nearScan, c, stream);
	compactCount(c, nearFlags, nearScan, near, &step->checked, stream);
	zero(hold, n, stream);
#ifdef B4_CPU
	if (step->checked > checkRoom)  //	(the count is on the host already: room for every checked pair)
		layoutSides(group, step->checked + step->checked / 2 + 64);
#endif
	holdPastRoom(shapes, cand_, sb, sides, step, &counters->droppedChecks, stream);
	runIf(stream, &step->checked, inner[0], [&](cudaStream_t st) {
		zero(candUp, c, st);
		zero(sides.count, 2 * (size_t)c, st);
		sideEval(group, shapes, b, sb, cand_, s.clearance, s.maxReach, step, sides, st);
		inclusiveScan(scratch, scratchBytes, sides.count, sides.scan, 2 * c, st);
		pairTotal(2 * c, sides, room, step, &counters->dropped, st);
#ifdef B4_CPU
		//	(the count is on the host already: room for every point pair, none held)
		if (step->found > room)
		{
			counters->dropped -= step->found - room;  //	(pairTotal counted them)
			growPairs((int)std::min<long long>((long long)step->found + step->found / 2 + 1024, INT_MAX / 8));
			step->pairs = step->found;
		}
#endif
		writeSides(group, shapes, bodies, b, sb, cand_, sides, step, room, s.skin, s.gamma, s.samples, s.clearance,
				   s.shareLo, pairs, pts, st);
	});
	resolveGate(step, stream);
	runIf(stream, &step->resolve, inner[0], [&](cudaStream_t st) {
		if (s.levels)
			resolveLevels(bodies, s, st);
		else
			resolveRounds(bodies, dt, s, st);
	});
	startPoses(n, bodies, sb, stream);
}

//	the convex DAT's resolve (b4_DatCUDA) over the point pairs: rounds of planes, pushes off the most-crossed one, a
//	check, and the fallback of the bodies still across; then the bodies' poses and velocities. A round after the first
//	runs only where the round before left bodies falling back (failures[r - 1], on the device).
void b4_DatSdfCUDA::Impl::resolveRounds(b4_cuRigidBodyData* bodies, float dt, const Settings& s, cudaStream_t stream)
{
	using namespace b4_cuda::dat;
	const int n = numBodies;
	const Hulls h = pointHulls();
	const int* gate = &step->resolve;
	const int* count = &step->pairs;
	const int rounds = s.project ? std::max(1, std::min(s.rounds, kMaxRounds)) : 0;
	zero(fallback, n, stream);
	zero(counters->failures, kMaxRounds, stream);
	zero(roundsFailed, worlds, stream);
	sdf::applyHold(n, bodies, sb, gate, stream);
	for (int r = 0; r < rounds; r++)
	{
		auto round = [&](cudaStream_t st) {
			const int* roundGate = r == 0 ? gate : counters->failures + (r - 1);
			startCandidates(n, bodies, b, st, roundGate);
			placePlanes(room, pairs, bodies, b, h, s.skin, planes, st, roundGate, count);
			for (int p = 0; p < s.passes; p++)
			{
				planeExcess(2 * room, planes, h, b, st, roundGate, count);
				projectBodies(n, planes, bodies, h, b, st, roundGate);
			}
			planeExcess(2 * room, planes, h, b, st, roundGate, count);  //	(left in bodyKey: still across)
			markFallback(n, bodies, b, 0.f, 1, counters->failures, r, rounds - 1, st, roundGate);
		};
		if (r == 0)
			round(stream);
		else
			sdf::runIf(stream, counters->failures + (r - 1), inner[1], round);
	}
	applyTruncation(n, bodies, b, 0.f, 1, dt, s.project ? 0 : 1, counters->failures, std::max(rounds - 1, 0),
					(s.displacement && !s.project) ? 1 : 0, counters->stats, &counters->minT, s.motionHistory ? 1 : 0,
					s.perTable ? 1 : 0, stream, gate);
}

//	The first round (every body pushed out of its planes at once); if a body fails it, the levels - each level pushed
//	out of the ones below, fixed where they ended - then the bodies' poses. The levels only where a body failed the
//	first round (step->levels), each level up to the top one (step->level[k]).
void b4_DatSdfCUDA::Impl::resolveLevels(b4_cuRigidBodyData* bodies, const Settings& s, cudaStream_t stream)
{
	using namespace b4_cuda::dat;
	const int n = numBodies, fp = shapes.firstPlate, per = shapes.perWorld;
	const Hulls h = pointHulls();
	const int* gate = &step->resolve;
	const int* count = &step->pairs;
	zero(fallback, n, stream);
	zero(counters->failures, kMaxRounds, stream);
	zero(unresolved, worlds, stream);
	sdf::applyHold(n, bodies, sb, gate, stream);
	sdf::holdFast(n, bodies, b, sb, gate, stream);
	if (s.activeSet)
		zero(nActive, n, stream);
	const bool ls = s.projector == 1 || s.projector == 2;
	const bool mix = s.projector == 2;
	bool lastLs = false;  //	("mix": least squares, then the most-crossed plane, alternating)
	int pushes = 0;
	auto push = [&](const int* g, cudaStream_t st) {
		bool useLs = ls;
		if (mix)
		{
			lastLs = pushes == 0 ? true : !lastLs;
			useLs = lastLs;
		}
		pushes++;
		if (useLs)
		{
			sdf::lsAccumulate(room, planes, pts, b, sb, s.lsWeighted ? 1 : 0, g, count, st);
			sdf::lsApply(n, b, sb, g, st);
		}
		else
		{
			planeExcess(2 * room, planes, h, b, st, g, count);
			if (s.activeSet)
				sdf::projectActive(n, planes, b, sb, g, st);
			else
				projectBodies(n, planes, bodies, h, b, st, g);
		}
	};
	startCandidates(n, bodies, b, stream, gate);
	placePlanes(room, pairs, bodies, b, h, s.skin, planes, stream, gate, count);
	for (int p = 0; p < s.passes; p++)
		push(gate, stream);
	sdf::clearKeys(n, b, gate, stream);
	sdf::planeCheck(room, planes, pts, b, s.tol, gate, count, stream);
	zero(worldFailed, worlds, stream);
	sdf::markFailed(n, bodies, b, sb, counters->failures, fp, per, gate, stream);
	sdf::levelGates(counters->failures, step, stream);
	sdf::copyIf(worlds, unresolved, worldFailed, &step->copy, stream);
	const int* levels = &step->levels;
	const int cap = std::min(std::max(1, s.maxLevels) + 1, sdf::kMaxLevelGates);  //	(past maxLevels: one last)
	sdf::runIf(stream, levels, inner[1], [&](cudaStream_t ls) {
		sdf::levelInit(n, bodies, b, sb, levels, ls);
		for (int i = 0; i < cap; i++)
			sdf::levelRelax(shapes, cand_, bodies, b, sb, step, levels, ls);
		sdf::levelMax(n, bodies, sb, cap, step, levels, ls);
		sdf::levelKGates(cap, step, ls);
		for (int k = 1; k <= cap; k++)
		{
			const int* g = &step->level[k];
			sdf::runIf(ls, g, inner[2], [&](cudaStream_t ks) {
				sdf::levelStart(n, bodies, b, sb, k, s.activeSet ? 1 : 0, g, ks);
				sdf::placePlanesLevel(room, pairs, bodies, b, sb, pts, s.skin, k, planes, g, count, ks);
				for (int p = 0; p < s.levelPasses; p++)
					push(g, ks);
				sdf::clearKeys(n, b, g, ks);
				sdf::planeCheck(room, planes, pts, b, s.tol, g, count, ks);
				sdf::levelFix(n, bodies, b, sb, k, counters->reasons, fp, per, g, ks);
			});
		}
	});
	sdf::applyLevels(n, bodies, b, sb, counters->stats, &counters->minT, fp, per, gate, stream);
}

b4_DatSdfCUDA::Stats b4_DatSdfCUDA::takeStats(cudaStream_t stream)
{
	Impl& m = *m_impl;
	Impl::Counters host{};
	check(cudaMemcpyAsync(&host, m.counters, sizeof(Impl::Counters), cudaMemcpyDeviceToHost, stream),
		  "read back the stats");
	check(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
	Stats out;
	out.projected = host.stats[0];
	out.scaled = host.stats[1];
	out.isotropic = host.stats[2];
	out.stopped = host.stats[3];
	out.allBack = host.stats[4];
	out.minT = host.minT;
	out.dropped = host.dropped;
	out.droppedChecks = host.droppedChecks;
	Impl::Counters reset = host;
	std::fill(reset.stats, reset.stats + 5, 0);
	reset.minT = 1.f;
	reset.dropped = 0;
	reset.droppedChecks = 0;
	check(cudaMemcpyAsync(m.counters, &reset, sizeof(Impl::Counters), cudaMemcpyHostToDevice, stream),
		  "reset the stats");
	check(cudaStreamSynchronize(stream), "cudaStreamSynchronize");  //	(reset is on this stack)
	return out;
}

b4_DatSdfCUDA::Readout b4_DatSdfCUDA::readout(cudaStream_t stream)
{
	Impl& m = *m_impl;
	Impl::Step host{};
	check(cudaMemcpyAsync(&host, m.step, sizeof(Impl::Step), cudaMemcpyDeviceToHost, stream), "read back");
	check(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
	Readout out;
	out.checkedPairs = host.checked;
	out.pointPairs = host.found;
	out.room = m.room;
	out.held = host.held;
	out.lastMotionMax = 1.0e-6 * host.motionUm;
	return out;
}

void b4_DatSdfCUDA::autoMargin(double lo, double hi, double scale, float* margin, cudaStream_t stream)
{
	b4_cuda::dat::sdf::autoMargin(m_impl->step, lo, hi, scale, margin, stream);
}

void b4_DatSdfCUDA::clearances(const b4_cuRigidBodyData* bodies, float* out, cudaStream_t stream)
{
	Impl& m = *m_impl;
	const int c = m.shapes.numCand;
	if (c <= 0)
		return;
	float* dev = nullptr;
	alloc(dev, c);
	if (dev)
	{
		const b4_Array<float> far((size_t)c, 1.0e30f);
		check(cudaMemcpyAsync(dev, far.data(), c * sizeof(float), cudaMemcpyHostToDevice, stream), "upload");
		b4_cuda::dat::sdf::clearances(m.shapes, m.measure, m.numMeasure, bodies, dev, stream);
		check(cudaMemcpyAsync(out, dev, c * sizeof(float), cudaMemcpyDeviceToHost, stream), "read back");
		check(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
		release(dev);
	}
}
