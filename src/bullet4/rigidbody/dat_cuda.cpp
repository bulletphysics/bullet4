// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
b4_DatCUDA: DAT's host side (a World's step around its pipeline's, or a mixed world's step, b4_SdfStepCUDA) over the kernels of
kernels/b4_DatKernelsCUDA.cu.
*/
//	(first: b4_CudaArray's b4_Scalar.h defines the b4_Sin and b4_Cos that b4_CudaMath.h would make macros)
#include "bullet4/parallel/cuda_graph_region_cuda.h"

#include "dat_cuda.h"

#include "bullet4/common/status.h"
#include "kernels/dat_kernels_cuda.h"

#include <algorithm>
#include <cstring>

namespace
{
bool check(cudaError_t e, const char* what)
{
	if (e != cudaSuccess)
	{
		b4_ReportErrorf(B4_ERR_CUDA, "b4_DatCUDA: %s: %s", what, cudaGetErrorString(e));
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
void release(T*& p)
{
	if (p)
		cudaFree(p);
	p = nullptr;
}

constexpr int kMaxRounds = 8;
constexpr int kKeptRoom = b4_cuda::dat::kKeptSortRoom;  //	kept pairs found crossing in a step at most (past it: Stats::keptDropped)
}  // namespace

struct b4_DatCUDA::Impl
{
	int numBodies = 0, device = 0;
	b4_cuda::dat::Hulls hulls{};

	b4_cuda::dat::BodyBuffers b{};
	b4_cuFloat4 *pos0 = nullptr, *quat0 = nullptr, *candPos = nullptr, *candQuat = nullptr, *candVel = nullptr,
				 *fbPos = nullptr, *fbQuat = nullptr, *candAngVel = nullptr;
	float *bodyT = nullptr, *lastMotion = nullptr, *radius = nullptr, *isoBody = nullptr;
	unsigned long long* bodyKey = nullptr;
	int *projected = nullptr, *fallback = nullptr, *bodyWorld = nullptr, *worldFailed = nullptr;
	long long* lsSums = nullptr;  //	projector "ls"'s (kLsSums a body, zeroed when made; allocated when first used)
	int numWorlds = 1;
	bool perBody = false;
	const b4_cuGpuFace* faces = nullptr;  //	(setShapes'; in hulls.faces where Settings::planeAxis)

	//	pairs and plane sides, for `slots` manifolds
	int slots = 0;
	b4_cuda::dat::PairBuffers pairs{};
	b4_cuda::dat::PlaneBuffers planes{};

	//	the kept compound pairs found crossing (afterStep's KeptPairs), as manifolds: room (fixed, so the launches are the
	//	same every step), count, whether the last look found any (the gate of the pass after it), a bit per pair
	b4_cuContact4Data* extra = nullptr;
	b4_cuContact4Data* extraScratch = nullptr;  //	(sortKept's)
	int extraCapacity = 0;
	int* extraCount = nullptr;
	int* found = nullptr;
	unsigned* added = nullptr;
	int addedWords = 0;

	float* reach = nullptr;   //	autoReach's (a World reads it: set_convex_reach_ptr)
	float* reachBodies = nullptr;  //	autoReachBodies': one per body
	int* isoMask = nullptr;   //	Settings::isotropicFromReach's bodies; nullptr: all
	b4_CudaGraphRegionCUDA graph;  //	afterStep's launches
	bool useGraph = false;

	//	failures per round, stats, the smallest scale, the motion; one block, read back at once
	struct Counters
	{
		int failures[kMaxRounds];
		int stats[5];
		float minT;
		float motion;
		int keptDropped;  //	kept pairs past the room (not checked)
		float reachMax;   //	the largest reach autoReach set
	};
	Counters* counters = nullptr;
	Counters host{};

	void growPairs(int n)
	{
		if (n <= slots)
			return;
		freePairs();
		slots = std::max(n, 2 * slots);
		alloc(pairs.body, 8 * (size_t)slots);
		alloc(pairs.n, slots);
		alloc(pairs.overlap, slots);
		alloc(pairs.share, slots);
		alloc(planes.body, 2 * (size_t)slots);
		alloc(planes.n, 2 * (size_t)slots);
		alloc(planes.limit, 2 * (size_t)slots);
		alloc(planes.start, 2 * (size_t)slots);
		alloc(planes.end, 2 * (size_t)slots);
		alloc(planes.child, 2 * (size_t)slots);
		alloc(planes.excess, 2 * (size_t)slots);
		alloc(planes.worst, 2 * (size_t)slots);
	}
	//	room for the failures of `worlds` collision worlds (Settings::perTable)
	void growWorlds(int worlds)
	{
		if (worlds <= numWorlds)
			return;
		release(worldFailed);
		alloc(worldFailed, worlds);
		numWorlds = worlds;
		b.worldFailed = worldFailed;
	}
	void freePairs()
	{
		release(pairs.body);
		release(pairs.n);
		release(pairs.overlap);
		release(pairs.share);
		release(planes.body);
		release(planes.n);
		release(planes.limit);
		release(planes.start);
		release(planes.end);
		release(planes.child);
		release(planes.excess);
		release(planes.worst);
	}
	~Impl()
	{
		freePairs();
		for (b4_cuFloat4** p : {&pos0, &quat0, &candPos, &candQuat, &candVel, &fbPos, &fbQuat, &candAngVel})
			release(*p);
		for (float** p : {&bodyT, &lastMotion, &radius, &isoBody})
			release(*p);
		release(bodyKey);
		release(lsSums);
		release(projected);
		release(fallback);
		release(bodyWorld);
		release(worldFailed);
		release(counters);
		release(extra);
		release(extraScratch);
		release(extraCount);
		release(found);
		release(added);
		release(reach);
		release(reachBodies);
		release(isoMask);
	}

	//	The truncation against `manifolds` manifolds (*gCount used) and the kept pairs found so far (extraSlots of
	//	room, *extraCount used; their pairs after the manifolds'): the rounds of planes and pushes, then the bodies'
	//	poses and velocities. gate: a device int, the pass skipped where it is 0 (nullptr: always). A round after the
	//	first runs only where the round before left bodies falling back (failures[r - 1], on the device): the same
	//	launches every step, no read-back.
	void pass(b4_cuRigidBodyData* bodies, const b4_cuContact4Data* contacts, const int* gCount, int manifolds,
			  int extraSlots, float isotropic, float dt, const b4_DatCUDA::Settings& s, cudaStream_t stream,
			  const int* gate, int perBodyFlag)
	{
#ifdef B4_CPU
		if (gate && *gate <= 0)
			return;
		const int liveManifolds =
			(manifolds > 0 && gCount) ? std::min(std::max(*gCount, 0), manifolds) : std::max(manifolds, 0);
		const int liveExtra =
			(extraSlots > 0 && extraCount) ? std::min(std::max(*extraCount, 0), extraSlots) : std::max(extraSlots, 0);
		const int n = numBodies;
		const int total = liveManifolds + liveExtra;  //	(contiguous on CPU: zero empty slots in the loops below)
		if (liveManifolds > 0)
			b4_cuda::dat::truncatePairs(liveManifolds, gCount, contacts, bodies, b, hulls, s.skin, s.gamma, s.samples,
										 pairs, stream, gate);
		if (liveExtra > 0)
		{
			const b4_cuda::dat::PairBuffers after = {pairs.body + 8 * (size_t)liveManifolds, pairs.n + liveManifolds,
													  pairs.overlap + liveManifolds, pairs.share + liveManifolds};
			b4_cuda::dat::truncatePairs(liveExtra, extraCount, extra, bodies, b, hulls, s.skin, s.gamma, s.samples,
										 after, stream, gate);
		}
		const int rounds = s.project ? std::max(1, std::min(s.rounds, kMaxRounds)) : 0;
		check(cudaMemsetAsync(fallback, 0, std::max(n, 1) * sizeof(int), stream), "cudaMemsetAsync");
		check(cudaMemsetAsync(counters->failures, 0, sizeof(host.failures), stream), "cudaMemsetAsync");
		check(cudaMemsetAsync(worldFailed, 0, numWorlds * sizeof(int), stream), "cudaMemsetAsync");
		for (int r = 0; r < rounds; r++)
		{
			const int* roundGate = r == 0 ? gate : counters->failures + (r - 1);
			if (roundGate && *roundGate <= 0)
				break;
			b4_cuda::dat::startCandidates(n, bodies, b, stream, roundGate);
			if (total > 0)
			{
				b4_cuda::dat::placePlanes(total, pairs, bodies, b, hulls, s.skin, planes, stream, roundGate);
				bool converged = false;
				for (int p = 0; p < s.passes; p++)
				{
					if (b.lsSums)  //	(projector "ls": every crossed plane of a body at once)
					{
						b4_cuda::dat::lsAccumulate(2 * total, planes, bodies, hulls, b, stream, roundGate);
						bool anyCrossed = false;
						for (int bi = 0; bi < n; ++bi)
						{
							if (b.lsSums[(size_t)bi * b4_cuda::dat::kLsSums + b4_cuda::dat::kLsMaxExcessOffset] > 0)
							{
								anyCrossed = true;
								break;
							}
						}
						if (!anyCrossed)
						{
							//	Zero planes crossed: lsProject, remaining passes, and trailing planeExcess are no-ops.
							converged = true;
							break;
						}
						b4_cuda::dat::lsProject(n, bodies, b, stream, roundGate);
					}
					else
					{
						b4_cuda::dat::planeExcess(2 * total, planes, hulls, b, stream, roundGate);
						bool anyCrossed = false;
						for (int bi = 0; bi < n; ++bi)
						{
							if (b.bodyKey[bi] != 0ull)
							{
								anyCrossed = true;
								break;
							}
						}
						if (!anyCrossed)
						{
							converged = true;
							break;
						}
						b4_cuda::dat::projectBodies(n, planes, bodies, hulls, b, stream, roundGate);
					}
				}
				//	(left in bodyKey: still across)
				if (!converged)
					b4_cuda::dat::planeExcess(2 * total, planes, hulls, b, stream, roundGate);
			}
			b4_cuda::dat::markFallback(n, bodies, b, isotropic, perBodyFlag, counters->failures, r, rounds - 1,
										stream, roundGate);
		}
		b4_cuda::dat::applyTruncation(n, bodies, b, isotropic, perBodyFlag, dt, s.project ? 0 : 1, counters->failures,
									   std::max(rounds - 1, 0), (s.displacement && !s.project) ? 1 : 0, counters->stats,
									   &counters->minT, s.motionHistory ? 1 : 0, s.perTable ? 1 : 0, stream, gate);
#else
		const int n = numBodies;
		const int total = manifolds + extraSlots;  //	(the pairs' room is grown before: afterStep)
		const int* liveCount = (extraSlots == 0) ? gCount : nullptr;
		if (manifolds > 0)
			b4_cuda::dat::truncatePairs(manifolds, gCount, contacts, bodies, b, hulls, s.skin, s.gamma, s.samples,
										 pairs, stream, gate);
		if (extraSlots > 0)
		{
			const b4_cuda::dat::PairBuffers after = {pairs.body + 8 * (size_t)manifolds, pairs.n + manifolds,
													  pairs.overlap + manifolds, pairs.share + manifolds};
			b4_cuda::dat::truncatePairs(extraSlots, extraCount, extra, bodies, b, hulls, s.skin, s.gamma, s.samples,
										 after, stream, gate);
		}
		//	_resolve: the rounds of planes and pushes, then the bodies' poses and velocities
		const int rounds = s.project ? std::max(1, std::min(s.rounds, kMaxRounds)) : 0;
		check(cudaMemsetAsync(fallback, 0, std::max(n, 1) * sizeof(int), stream), "cudaMemsetAsync");
		check(cudaMemsetAsync(counters->failures, 0, sizeof(host.failures), stream), "cudaMemsetAsync");
		check(cudaMemsetAsync(worldFailed, 0, numWorlds * sizeof(int), stream), "cudaMemsetAsync");
		for (int r = 0; r < rounds; r++)
		{
			const int* roundGate = r == 0 ? gate : counters->failures + (r - 1);
			b4_cuda::dat::startCandidates(n, bodies, b, stream, roundGate);
			if (total > 0)
			{
				b4_cuda::dat::placePlanes(total, pairs, bodies, b, hulls, s.skin, planes, stream, roundGate, liveCount);
				for (int p = 0; p < s.passes; p++)
				{
					if (b.lsSums)  //	(projector "ls": every crossed plane of a body at once)
					{
						b4_cuda::dat::lsAccumulate(2 * total, planes, bodies, hulls, b, stream, roundGate, liveCount);
						b4_cuda::dat::lsProject(n, bodies, b, stream, roundGate);
					}
					else
					{
						b4_cuda::dat::planeExcess(2 * total, planes, hulls, b, stream, roundGate, liveCount);
						b4_cuda::dat::projectBodies(n, planes, bodies, hulls, b, stream, roundGate);
					}
				}
				//	(left in bodyKey: still across)
				b4_cuda::dat::planeExcess(2 * total, planes, hulls, b, stream, roundGate, liveCount);
			}
			b4_cuda::dat::markFallback(n, bodies, b, isotropic, perBodyFlag, counters->failures, r, rounds - 1,
										stream, roundGate);
		}
		b4_cuda::dat::applyTruncation(n, bodies, b, isotropic, perBodyFlag, dt, s.project ? 0 : 1, counters->failures,
									   std::max(rounds - 1, 0), (s.displacement && !s.project) ? 1 : 0, counters->stats,
									   &counters->minT, s.motionHistory ? 1 : 0, s.perTable ? 1 : 0, stream, gate);
#endif
	}
};

b4_DatCUDA::b4_DatCUDA(int numBodies) : m_impl(new Impl)
{
	init(numBodies);
}

void b4_DatCUDA::init(int numBodies)
{
	Impl& m = *m_impl;
	{
		check(cudaGetDevice(&m.device), "cudaGetDevice");
		m.numBodies = numBodies;
		const size_t n = numBodies;
		for (b4_cuFloat4** p : {&m.pos0, &m.quat0, &m.candPos, &m.candQuat, &m.candVel, &m.fbPos, &m.fbQuat,
								 &m.candAngVel})
		{
			alloc(*p, n);
			check(cudaMemset(*p, 0, std::max<size_t>(n, 1) * sizeof(b4_cuFloat4)), "cudaMemset");
		}
		for (float** p : {&m.bodyT, &m.lastMotion, &m.radius, &m.isoBody})
		{
			alloc(*p, n);
			check(cudaMemset(*p, 0, std::max<size_t>(n, 1) * sizeof(float)), "cudaMemset");
		}
		alloc(m.bodyKey, n);
		alloc(m.projected, n);
		alloc(m.fallback, n);
		check(cudaMemset(m.bodyKey, 0, std::max<size_t>(n, 1) * sizeof(unsigned long long)), "cudaMemset");
		check(cudaMemset(m.fallback, 0, std::max<size_t>(n, 1) * sizeof(int)), "cudaMemset");
		alloc(m.worldFailed, 1);  //	(m.bodyWorld: none until set, all in one)
		alloc(m.counters, 1);
		m.host = Impl::Counters{};
		m.host.minT = 1.f;
		check(cudaMemcpy(m.counters, &m.host, sizeof(Impl::Counters), cudaMemcpyHostToDevice), "upload counters");
		alloc(m.reach, 1);
		check(cudaMemset(m.reach, 0, sizeof(float)), "cudaMemset");
		alloc(m.reachBodies, n);
		check(cudaMemset(m.reachBodies, 0, std::max<size_t>(n, 1) * sizeof(float)), "cudaMemset");
		m.b = {m.pos0, m.quat0, m.bodyT, m.candPos, m.candQuat, m.candVel, m.bodyKey, m.projected,
			   m.lastMotion, m.fallback, m.fbPos, m.fbQuat, m.radius, m.isoBody, nullptr, m.worldFailed};
	}
}

b4_DatCUDA::~b4_DatCUDA() { delete m_impl; }

int b4_DatCUDA::numBodies() const { return m_impl->numBodies; }

void b4_DatCUDA::setShapes(const WorldShapes& shapes)
{
	m_impl->hulls = {shapes.collidables, shapes.childShapes, shapes.polyhedra, shapes.vertices, shapes.flags, nullptr};
	m_impl->faces = shapes.faces;
}

void b4_DatCUDA::computeRadii(const b4_cuRigidBodyData* bodies, cudaStream_t stream)
{
	Impl& m = *m_impl;
	if (!m.hulls.collidables)
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "b4_DatCUDA::computeRadii: setShapes first");
		return;
	}
	b4_cuda::dat::bodyRadii(m.numBodies, bodies, m.hulls, m.radius, stream);
}
int b4_DatCUDA::device() const { return m_impl->device; }

void b4_DatCUDA::keepStart(const b4_cuRigidBodyData* bodies, cudaStream_t stream)
{
	b4_cuda::dat::keepStart(m_impl->numBodies, bodies, m_impl->b, stream);
}

float b4_DatCUDA::maxMotion(const b4_cuRigidBodyData* bodies, float dt, float gravity, cudaStream_t stream)
{
	Impl& m = *m_impl;
	float* motion = &m.counters->motion;
	check(cudaMemsetAsync(motion, 0, sizeof(float), stream), "cudaMemsetAsync");
	b4_cuda::dat::maxMotion(m.numBodies, bodies, m.b, dt, gravity, motion, stream);
	float out = 0.f;
	check(cudaMemcpyAsync(&out, motion, sizeof(float), cudaMemcpyDeviceToHost, stream), "read back the motion");
	check(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
	return out;
}

void b4_DatCUDA::autoReach(const b4_cuRigidBodyData* bodies, float dt, float gravity, float base, float maxReach,
							float scale, cudaStream_t stream)
{
	Impl& m = *m_impl;
	float* motion = &m.counters->motion;
	check(cudaMemsetAsync(motion, 0, sizeof(float), stream), "cudaMemsetAsync");
	b4_cuda::dat::maxMotion(m.numBodies, bodies, m.b, dt, gravity, motion, stream);
	b4_cuda::dat::reach(motion, base, maxReach, scale, m.reach, &m.counters->reachMax, stream);
}

const float* b4_DatCUDA::reachGpu() const { return m_impl->reach; }

void b4_DatCUDA::autoReachBodies(const b4_cuRigidBodyData* bodies, float dt, float gravity, float base,
								  float maxReach, float scale, cudaStream_t stream, const float* baseBodies)
{
	Impl& m = *m_impl;
	b4_cuda::dat::bodyReach(m.numBodies, bodies, m.b, dt, gravity, base, maxReach, scale, m.reachBodies,
							 &m.counters->reachMax, stream, baseBodies);
}

const float* b4_DatCUDA::reachBodiesGpu() const { return m_impl->reachBodies; }

void b4_DatCUDA::setIsotropicMask(const int* mask)
{
	Impl& m = *m_impl;
	if (!mask)
	{
		release(m.isoMask);
		return;
	}
	if (!m.isoMask)
		alloc(m.isoMask, m.numBodies);
	if (m.numBodies)
		check(cudaMemcpy(m.isoMask, mask, m.numBodies * sizeof(int), cudaMemcpyHostToDevice), "upload the mask");
}

void b4_DatCUDA::setUseCudaGraph(bool on)
{
	m_impl->useGraph = on;
	if (!on)
		m_impl->graph.reset();
}

unsigned long long b4_DatCUDA::graphCaptures() const { return m_impl->graph.getNumCaptures(); }
unsigned long long b4_DatCUDA::graphReplays() const { return m_impl->graph.getNumReplays(); }

namespace
{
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
}  // namespace

void b4_DatCUDA::afterStep(b4_cuRigidBodyData* bodies, const b4_cuContact4Data* contacts, const int* gCount,
							int slots, float isotropic, float dt, const Settings& s, cudaStream_t stream,
							const KeptPairs* kept, const b4_cuInertiaData* inertias)
{
	Impl& m = *m_impl;
	//	(rotation: the push turns bodies too, by their inertias; else the angular buffers stay out of the kernels)
	const bool rotation = s.rotation && inertias != nullptr;
	m.b.inertias = rotation ? inertias : nullptr;
	m.b.candAngVel = rotation ? m.candAngVel : nullptr;
	//	(projector "ls": its sums, zero between passes, made before any launch - a CUDA graph may hold them)
	const bool ls = s.project && s.projector == 1;
	if (ls && !m.lsSums)
	{
		const size_t count = (size_t)std::max(m.numBodies, 1) * b4_cuda::dat::kLsSums;
		alloc(m.lsSums, count);
		check(cudaMemset(m.lsSums, 0, count * sizeof(long long)), "cudaMemset");
	}
	m.b.lsSums = ls ? m.lsSums : nullptr;
	m.hulls.faces = (s.planeAxis == 1) ? m.faces : nullptr;
	const bool withKept = kept && kept->capacity > 0 && kept->pairs && kept->normals && kept->kept && kept->count;
	//	everything allocated before the launches (a CUDA graph holds them; none may allocate)
	const int words = withKept ? (kept->capacity + 31) / 32 : 0;
	if (withKept)
	{
		if (words > m.addedWords)
		{
			release(m.added);
			alloc(m.added, words);
			m.addedWords = words;
		}
		if (!m.extra)
		{
			m.extraCapacity = kKeptRoom;
			alloc(m.extra, m.extraCapacity);
			alloc(m.extraScratch, m.extraCapacity);
			alloc(m.extraCount, 1);
			alloc(m.found, 1);
		}
	}
	m.growPairs(std::max(slots + (withKept ? m.extraCapacity : 0), 1));
	const bool isoReach = s.isotropicFromReach > 0.f;
	const int perBodyFlag = (m.perBody || isoReach) ? 1 : 0;

	auto launches = [&]() {
		if (isoReach)
			b4_cuda::dat::isotropicFromReach(m.numBodies, s.reachPerBody ? m.reachBodies : m.reach, s.reachPerBody ? 1 : 0,
											  s.isotropicFromReach, m.isoMask, m.isoBody, stream);
		if (withKept)
		{
#ifdef B4_CPU
			const int liveKept = std::min(kept->capacity, std::max(*kept->count, 0));
			const int liveWords = (liveKept + 31) / 32;
			if (liveWords > 0)
				check(cudaMemsetAsync(m.added, 0, (size_t)liveWords * sizeof(unsigned), stream), "cudaMemsetAsync");
#else
			check(cudaMemsetAsync(m.added, 0, words * sizeof(unsigned), stream), "cudaMemsetAsync");
#endif
			check(cudaMemsetAsync(m.extraCount, 0, sizeof(int), stream), "cudaMemsetAsync");
		}
		m.pass(bodies, contacts, gCount, slots, 0, isotropic, dt, s, stream, nullptr, perBodyFlag);
		if (!withKept)
			return;
		//	the kept pairs still crossing after it: planes for them too, and the step truncated again against them
		//	all (at the poses it ended at: the pairs that hold stay put); a pair that crosses after that is looked
		//	for once more. Each pass runs only where its look found a pair (m.found, on the device).
		const float tol = std::max(s.skin, 1.0e-6f);
		for (int again = 0; again < 2; again++)
		{
			check(cudaMemsetAsync(m.found, 0, sizeof(int), stream), "cudaMemsetAsync");
			b4_cuda::dat::keptPairs(kept->capacity, kept->count, kept->pairs,
									 reinterpret_cast<const b4_cuFloat4*>(kept->normals), kept->kept, bodies, m.hulls,
									 tol, m.added, m.extra, m.extraCount, m.extraCapacity, m.found,
									 &m.counters->keptDropped, stream);
#ifdef B4_CPU
			if (*m.found == 0)
				break;
#endif
			b4_cuda::dat::sortKept(m.extraCapacity, m.extraCount, m.found, m.extra, m.extraScratch, stream);
			m.pass(bodies, contacts, gCount, slots, m.extraCapacity, isotropic, dt, s, stream, m.found, perBodyFlag);
		}
	};
	if (!m.useGraph)
	{
		launches();
		return;
	}
	Key key;
	key << bodies << contacts << gCount << slots << isotropic << dt << s.gamma << s.skin << s.samples << s.project
		<< rotation << m.b.inertias << m.b.lsSums
		<< s.passes << s.rounds << s.displacement << s.motionHistory << s.perTable << s.isotropicFromReach
		<< s.reachPerBody << m.reachBodies
		<< withKept << perBodyFlag << m.slots << m.pairs.body << m.planes.body << m.isoMask << m.numWorlds
		<< m.hulls.collidables << m.hulls.childShapes << m.hulls.polyhedra << m.hulls.vertices << m.hulls.flags
		<< m.hulls.faces
		<< m.b.bodyWorld;
	if (withKept)
		key << kept->pairs << kept->normals << kept->kept << kept->count << kept->capacity << m.added << m.extra << m.extraScratch;
	m.graph.runCached(stream, true, key.h, launches);
}

b4_DatCUDA::Stats b4_DatCUDA::takeStats(cudaStream_t stream)
{
	Impl& m = *m_impl;
	check(cudaMemcpyAsync(&m.host, m.counters, sizeof(Impl::Counters), cudaMemcpyDeviceToHost, stream),
		  "read back the stats");
	check(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
	Stats out;
	out.projected = m.host.stats[0];
	out.scaled = m.host.stats[1];
	out.isotropic = m.host.stats[2];
	out.stopped = m.host.stats[3];
	out.allBack = m.host.stats[4];
	out.minT = m.host.minT;
	out.keptDropped = m.host.keptDropped;
	out.reachMax = m.host.reachMax;
	Impl::Counters reset = m.host;
	std::fill(reset.stats, reset.stats + 5, 0);
	reset.minT = 1.f;
	reset.keptDropped = 0;
	reset.reachMax = 0.f;
	check(cudaMemcpyAsync(m.counters, &reset, sizeof(Impl::Counters), cudaMemcpyHostToDevice, stream),
		  "reset the stats");
	check(cudaStreamSynchronize(stream), "cudaStreamSynchronize");  //	(reset is on this stack)
	return out;
}

void b4_DatCUDA::hullOverlaps(const b4_cuRigidBodyData* bodies, const b4_cuContact4Data* contacts, const int* gCount,
							   int slots, float* out, cudaStream_t stream)
{
	if (slots <= 0)
		return;
	float* overlap = nullptr;
	alloc(overlap, slots);
	if (overlap)
	{
		b4_cuda::dat::hullOverlaps(slots, gCount, contacts, bodies, m_impl->hulls, overlap, stream);
		check(cudaMemcpyAsync(out, overlap, slots * sizeof(float), cudaMemcpyDeviceToHost, stream),
			  "read back the overlaps");
		check(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
		release(overlap);
	}
}

void b4_DatCUDA::setIsotropicPerBody(const float* bounds)
{
	Impl& m = *m_impl;
	m.perBody = bounds != nullptr;
	if (bounds && m.numBodies)
		check(cudaMemcpy(m.isoBody, bounds, m.numBodies * sizeof(float), cudaMemcpyHostToDevice), "upload bounds");
}

void b4_DatCUDA::setBodyWorlds(const int* worlds)
{
	Impl& m = *m_impl;
	const int n = m.numBodies;
	int most = 0;
	for (int b = 0; b < n; b++)
	{
		if (worlds[b] < 0)
		{
			b4_ReportError(B4_ERR_INVALID_ARG, "b4_DatCUDA::setBodyWorlds: a negative world");
			return;
		}
		most = std::max(most, worlds[b]);
	}
	m.growWorlds(most + 1);
	if (!m.bodyWorld)
		alloc(m.bodyWorld, n);
	if (n)
		check(cudaMemcpy(m.bodyWorld, worlds, n * sizeof(int), cudaMemcpyHostToDevice), "upload worlds");
	m.b.bodyWorld = m.bodyWorld;
}

void b4_DatCUDA::setBodyWorldsGpu(const int* worlds, int numWorlds)
{
	Impl& m = *m_impl;
	m.growWorlds(std::max(numWorlds, 1));
	m.b.bodyWorld = worlds;
}
