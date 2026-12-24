// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
b4_SdfStepCUDA: the step of an SDF (or mixed) world, with DAT (b4_SdfStepCUDA.h).
*/
//	(first: b4_CudaArray's b4_Scalar.h defines the b4_Sin and b4_Cos that b4_CudaMath.h would make macros)
#include "bullet4/parallel/async_counts_cuda.h"
#include "bullet4/parallel/cuda_array.h"

#include "sdf_step_cuda.h"

#include "bullet4/narrowphase/sdf_collision_cuda.h"
#include "dat_sdf_shapes_cuda.h"
#include "gpu_articulations_cuda.h"
#include "gpu_narrow_phase_cuda.h"
#include "gpu_narrow_phase_internal_data_cuda.h"
#include "gpu_rigid_body_pipeline_cuda.h"
#include "kernels/dat_sdf_kernels_cuda.h"

#include "bullet4/common/array.h"
#include "bullet4/common/logging.h"
#include "bullet4/common/status.h"

#include <algorithm>
#include <cstring>

namespace
{
bool check(cudaError_t e, const char* what)
{
	if (e != cudaSuccess)
	{
		b4_ReportErrorf(B4_ERR_CUDA, "b4_SdfStepCUDA: %s: %s", what, cudaGetErrorString(e));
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
	{
		if (b4_Capturing())
			b4_DeferFreeCUDA(p);  //	(the step being captured may still use it)
		else
			cudaFree(p);
	}
	p = nullptr;
}

enum Kind
{
	kTable = 0,
	kConvex = 1,
	kSdf = 2
};
}  // namespace

struct b4_SdfStepCUDA::Impl
{
	b4_GpuRigidBodyPipelineCUDA* pipeline = nullptr;
	b4_GpuNarrowPhaseCUDA* np = nullptr;
	b4_SdfCollisionCUDA* collider = nullptr;
	cudaStream_t stream = 0;
	int n = 0, device = 0;
	bool isMixed = false;
	int sdfMixed = 1;
	b4_Array<int> hostKinds;

	//	a mixed world's: the kinds, the collider's boxes, the pair split (room for `splitRoom` pairs), the merged
	//	contacts
	int* kinds = nullptr;
	float* sdfAabbs = nullptr;
	int splitRoom = 0;
	int *flags = nullptr, *scan = nullptr, *convexPairs = nullptr, *sdfPairs = nullptr, *splitCounts = nullptr;
	void* scratch = nullptr;
	size_t scratchBytes = 0;
	b4_cuContact4Data* merged = nullptr;
	int mergedRoom = 0;
	int* mergedCount = nullptr;
	int lastCapacity = 0;
	const b4_cuContact4Data* lastContacts = nullptr;
	const int* lastCount = nullptr;

	//	DAT
	DatOptions options;
	b4_DatSdfCUDA* sdfDat = nullptr;  // owned
	double shapesReach = 0.0;
	int reservedPairs = 0;
	b4_DatCUDA* convexDat = nullptr;  // owned (a mixed world's)
	b4_Array<int> isoMask;                //	its isotropic bound's bodies: those that can have convex-owned pairs
	bool reachSet = false, convexGraph = true, perBodyIso = false;
	float lastIso = -1.f;

	bool autoMargin = false;
	double marginLo = 0.0, marginHi = 0.0;
	float* margin = nullptr;

	//	the step's graph (as b4_GpuRigidBodyPipelineCUDA::captureStep), and the steps in flight
	bool useGraph = false, lastSynced = true, graphFailed = false;  //	(setUseCudaGraph: off by default)
	int captureFailures = 0;
	//	(two executable graphs: a step that launches something more now and then - every 8th step of the world's stages
	//	does - would otherwise make the regular one anew twice, into that step's shape and back)
	cudaGraphExec_t execs[2] = {nullptr, nullptr};
	int lastExec = 0;
	unsigned long long captured = 0, instantiated = 0, uncaptured = 0;
	cudaEvent_t ends[8] = {};
	long long steps = 0;

	~Impl()
	{
		for (cudaGraphExec_t& e : execs)
			if (e)
				cudaGraphExecDestroy(e);
		for (cudaEvent_t& e : ends)
			if (e)
				cudaEventDestroy(e);
		if (collider && collider->marginGpu() == margin)
			collider->setMarginGpu(nullptr);
		restoreReach();
		delete convexDat;
		convexDat = nullptr;
		delete sdfDat;
		sdfDat = nullptr;
		for (int** p : {&kinds, &flags, &scan, &convexPairs, &sdfPairs, &splitCounts, &mergedCount})
			release(*p);
		release(sdfAabbs);
		release(scratch);
		release(merged);
		release(margin);
	}

	b4_cuRigidBodyData* bodies() const { return reinterpret_cast<b4_cuRigidBodyData*>(pipeline->getBodiesGpu()); }

	//	The world's shapes where its narrowphase keeps them (every pair checked: the convex-owned contacts only)
	b4_DatCUDA::WorldShapes worldShapes() const
	{
		auto* data = np->getInternalData();
		b4_DatCUDA::WorldShapes s;
		s.collidables = reinterpret_cast<const b4_cuCollidable*>(data->m_collidablesGPU->getDeviceBuffer());
		s.childShapes = reinterpret_cast<const b4_cuGpuChildShape*>(data->m_gpuChildShapes->getDeviceBuffer());
		s.polyhedra = reinterpret_cast<const b4_cuConvexPolyhedronData*>(data->m_convexPolyhedraGPU->getDeviceBuffer());
		s.vertices = reinterpret_cast<const b4_cuFloat4*>(data->m_convexVerticesGPU->getDeviceBuffer());
		s.flags = nullptr;
		return s;
	}
	void restoreReach()
	{
		if (convexDat && np && np->getConvexSpeculativeGpu() == convexDat->reachGpu())
			np->setConvexSpeculativeGpu(nullptr);
		reachSet = false;
	}

	void growSplit(int pairs)
	{
		if (pairs <= splitRoom)
			return;
		for (int** p : {&flags, &scan, &convexPairs, &sdfPairs})
			release(*p);
		release(scratch);
		splitRoom = std::max(pairs, 2 * splitRoom);
		alloc(flags, splitRoom);
		alloc(scan, splitRoom);
		alloc(convexPairs, 4 * (size_t)splitRoom);
		alloc(sdfPairs, 4 * (size_t)splitRoom);
		scratchBytes = std::max<size_t>(b4_cuda::dat::sdf::scanBytes(splitRoom), 1);
		check(cudaMalloc(&scratch, scratchBytes), "cudaMalloc");
	}
	void growMerged(int contacts)
	{
		if (contacts <= mergedRoom)
			return;
		release(merged);
		mergedRoom = int(contacts * 1.5) + 1024;
		alloc(merged, mergedRoom);
	}

	//	The world's narrowphase on pairs of the caller's, their count on the device (World.compute_contacts_device).
	int computeContactsDevice(const int* pairs, int numPairs, const int* pairCount)
	{
		if (numPairs == 0)
		{
			check(cudaMemsetAsync(const_cast<int*>(np->getNumContactsGpuPtr()), 0, sizeof(int), stream), "memset");
			return 0;
		}
		np->setDeviceOnlyCounts(true);
		struct Restore
		{
			b4_GpuNarrowPhaseCUDA* np;
			~Restore() { np->setDeviceOnlyCounts(false); }
		} restore{np};
		return pipeline->computeContacts(reinterpret_cast<b4_Int4*>(const_cast<int*>(pairs)), numPairs, pairCount);
	}

	//	The collision and the solve: the contacts' capacity.
	int collideAndSolve(float dt)
	{
		using namespace b4_cuda::dat::sdf;
		b4_cuRigidBodyData* b = bodies();
		pipeline->computeAabbs();
		float* aabbs = reinterpret_cast<float*>(pipeline->getWorldSpaceAabbsGpu());
		int capacity = 0;
		if (isMixed)
		{
			//	the broadphase's boxes cover both shapes; the pairs split by owner
			check(cudaMemcpyAsync(sdfAabbs, aabbs, (size_t)n * 8 * sizeof(float), cudaMemcpyDeviceToDevice, stream),
				  "copy the boxes");
			collider->updateAabbs(n, b, sdfAabbs, stream, true);
			unionAabbs(n, aabbs, sdfAabbs, nullptr, stream);
			const int pairs = pipeline->computeOverlappingPairsDevice(0);
			const int sdfRoom = std::min(pairs, collider->pairCapacity());
			growSplit(std::max(pairs, 1));
			splitPairs(pairs, pipeline->getPairCountGpu(), reinterpret_cast<const int*>(pipeline->getOverlappingPairsGpu()),
					   kinds, sdfMixed, flags, scan, scratch, scratchBytes, convexPairs, splitCounts, sdfPairs,
					   splitCounts + 1, sdfRoom, splitCounts + 2, stream);
			const int nc = computeContactsDevice(convexPairs, pairs, splitCounts);
			const int ns = collider->computeDevice(sdfRoom, splitCounts + 1, sdfPairs, b, sdfAabbs, stream);
			growMerged(nc + ns);
			mergeContacts(nc, np->getNumContactsGpuPtr(),
						  reinterpret_cast<const b4_cuContact4Data*>(pipeline->getContactsGpu()), ns,
						  collider->contactCountGpu(), reinterpret_cast<const b4_cuContact4Data*>(collider->contacts()),
						  merged, mergedCount, stream);
			capacity = nc + ns;
			lastContacts = merged;
			lastCount = mergedCount;
		}
		else
		{
			collider->updateAabbs(n, b, aabbs, stream);
			const int pairs = pipeline->computeOverlappingPairsDevice(collider->pairCapacity());
			capacity = collider->computeDevice(pairs, pipeline->getPairCountGpu(), pipeline->getOverlappingPairsGpu(), b,
											   aabbs, stream);
			lastContacts = reinterpret_cast<const b4_cuContact4Data*>(collider->contacts());
			lastCount = collider->contactCountGpu();
		}
		pipeline->solveJoints(dt, 4);
		pipeline->solveAndIntegrate(capacity,
									reinterpret_cast<b4_Contact4*>(const_cast<b4_cuContact4Data*>(lastContacts)), dt,
									lastCount);
		lastCapacity = capacity;
		return capacity;
	}

	//	collideAndSolve captured into a CUDA graph and launched (the executable graph updated when only parameters
	//	changed); false: the capture failed, and nothing ran.
	bool captureStep(float dt)
	{
		if (!check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed), "cudaStreamBeginCapture"))
			return false;
		b4_CapturedStreamRef() = stream;
		collideAndSolve(dt);
		b4_CapturedStreamRef() = 0;
		cudaGraph_t graph = nullptr;
		const cudaError_t err = cudaStreamEndCapture(stream, &graph);
		if (err != cudaSuccess || !graph)
		{
			//	(something in it waited for the stream after all: the next step runs as it is, and capture is tried
			//	again after a step that did not wait - given up after a few failures)
			cudaGetLastError();
			lastSynced = true;
			if (++captureFailures >= 3)
			{
				b4_Error("b4_SdfStepCUDA: steps could not be captured into a CUDA graph (%s); no more are captured\n",
						  cudaGetErrorString(err));
				graphFailed = true;
			}
			return false;
		}
		captureFailures = 0;
		++captured;
		//	the executable graph of the same launches, updated with this step's parameters (the last one used first);
		//	else one made anew in the other's place
		int use = -1;
		for (int k = 0; k < 2 && use < 0; k++)
		{
			const int slot = (lastExec + k) % 2;
			if (!execs[slot])
				continue;
			cudaGraphExecUpdateResultInfo info;
			std::memset(&info, 0, sizeof(info));
			if (cudaGraphExecUpdate(execs[slot], graph, &info) == cudaSuccess && info.result == cudaGraphExecUpdateSuccess)
				use = slot;
			else
				cudaGetLastError();  //	(the launches changed, not just their parameters)
		}
		if (use < 0)
		{
			use = execs[lastExec] ? (lastExec + 1) % 2 : lastExec;  //	(the one not used last)
			if (execs[use])
				check(cudaGraphExecDestroy(execs[use]), "cudaGraphExecDestroy");
			execs[use] = nullptr;
			check(cudaGraphInstantiate(&execs[use], graph, 0), "cudaGraphInstantiate");
			++instantiated;
		}
		lastExec = use;
		check(cudaGraphLaunch(execs[use], stream), "cudaGraphLaunch");
		check(cudaGraphDestroy(graph), "cudaGraphDestroy");
		return true;
	}

	//	The SDF DAT's settings from the options (as the Python driver computed them).
	b4_DatSdfCUDA::Settings sdfSettings() const
	{
		const DatOptions& o = options;
		b4_DatSdfCUDA::Settings s;
		s.gamma = (float)o.gamma;
		s.skin = (float)o.skin;
		s.samples = o.samples;
		s.project = o.project;
		s.passes = o.passes;
		s.rounds = std::max(1, std::min(o.rounds, 8));
		s.displacement = o.displacement && !o.project;
		s.motionHistory = o.motionHistory;
		s.perTable = o.perTable;
		s.slack = (float)o.slack;
		s.floor = (float)o.floor;
		s.clearance = (float)o.clearance;
		s.shareLo = (float)o.shareLo;
		s.tableMotion = (float)o.tableMotion;
		s.partnerScale = (float)o.partnerScale;
		s.partnerHops = o.partnerHops;
		s.group = o.group;
		s.maxReach = (float)shapesReach;
		s.cap = (float)(0.45 * shapesReach);
		s.tol = (float)std::max(1.0e-6, 0.75 * o.clearance);
		s.levels = o.levels;
		s.maxLevels = o.maxLevels;
		s.levelPasses = o.levelPasses;
		s.activeSet = o.activeSet;
		s.projector = o.projector;
		s.lsWeighted = o.lsWeighted;
		return s;
	}

	//	A mixed world's convex DAT: made on first use over the world's shapes and bodies, its isotropic bound on the
	//	bodies that can have convex-owned pairs.
	b4_DatCUDA& convex()
	{
		if (!convexDat)
		{
			convexDat = new b4_DatCUDA(n);
			convexDat->setShapes(worldShapes());
			convexDat->computeRadii(bodies(), stream);
			//	(a body bounded if some other body is one with which its pair is convex-owned)
			int count[3] = {0, 0, 0};
			for (int k : hostKinds)
				count[k]++;
			auto convexOwned = [&](int a, int b) {
				const bool mixed = (a == kConvex && b == kSdf) || (a == kSdf && b == kConvex);
				return !(mixed ? sdfMixed != 0 : (a == kSdf || b == kSdf));
			};
			isoMask.assign(n, 0);
			for (int b = 0; b < n; b++)
				for (int other = 0; other < 3; other++)
					if (count[other] - (hostKinds[b] == other ? 1 : 0) > 0 && convexOwned(hostKinds[b], other))
						isoMask[b] = 1;
			convexDat->setIsotropicMask(isoMask.data());
			convexGraph = !options.cudaGraph;  //	(set below)
			lastIso = -1.f;
			perBodyIso = false;
		}
		return *convexDat;
	}

	void beforeStep(float dt)
	{
		const DatOptions& o = options;
		b4_cuRigidBodyData* b = bodies();
		if (isMixed)
		{
			b4_DatCUDA& d = convex();
			if (convexGraph != o.cudaGraph)
			{
				d.setUseCudaGraph(o.cudaGraph);
				convexGraph = o.cudaGraph;
			}
			d.setShapes(worldShapes());  //	(pointers: where the world's arrays are now)
			d.keepStart(b, stream);
			if (o.autoReach)
			{
				//	the coming step's reach on the device, read by the narrowphase from there
				d.autoReach(b, dt, (float)o.gravity, np->getConvexSpeculativeDistance(), (float)o.maxReach,
							(float)(2.5 / o.gamma), stream);
				if (np->getConvexSpeculativeGpu() != d.reachGpu())
					np->setConvexSpeculativeGpu(d.reachGpu());
				reachSet = true;
			}
			else
				restoreReach();
		}
		sdfDat->keepStart(b, stream);
	}

	void afterStep(float dt)
	{
		const DatOptions& o = options;
		b4_cuRigidBodyData* b = bodies();
		if (isMixed)
		{
			b4_DatCUDA& d = convex();
			float isotropic = 0.f;
			b4_DatCUDA::Settings s;
			s.gamma = (float)o.gamma;
			s.skin = (float)o.skin;
			s.samples = o.samples;
			s.project = o.project;
			s.passes = o.passes;
			s.rounds = o.project ? std::max(1, std::min(o.rounds, 8)) : 0;
			s.displacement = o.displacement && !o.project;
			s.motionHistory = o.motionHistory;
			s.perTable = o.perTable;
			if (reachSet)  //	(the bound from the reach on the device)
				s.isotropicFromReach = o.isotropic ? (float)(0.5 * o.gamma) : 0.f;
			else
			{
				const double reach = o.isotropic ? (double)np->getConvexSpeculativeDistance() : 0.0;
				isotropic = o.isotropic ? (float)(0.5 * o.gamma * reach) : 0.f;
				if (isotropic != lastIso || !perBodyIso)  //	(per body: 0 on the bodies without convex-owned pairs)
				{
					b4_Array<float> bounds((size_t)n, 0.f);
					for (int i = 0; i < n; i++)
						bounds[(size_t)i] = isoMask[(size_t)i] ? isotropic : 0.f;
					d.setIsotropicPerBody(bounds.data());
					lastIso = isotropic;
					perBodyIso = true;
				}
			}
			auto* articulations = pipeline->getArticulations();
			d.setBodyWorldsGpu(articulations->getBodyWorldsGpu(), articulations->getNumBodyWorlds());
			b4_DatCUDA::KeptPairs kept;
			if (o.keptPairs)
				np->getCompoundPairsGpu(&kept.pairs, &kept.normals, &kept.kept, &kept.count, &kept.capacity);
			d.afterStep(b, reinterpret_cast<const b4_cuContact4Data*>(pipeline->getContactsGpu()),
						np->getNumContactsGpuPtr(), np->getNumContactSlots(), isotropic, dt, s, stream,
						o.keptPairs ? &kept : nullptr);
		}
		sdfDat->setUseCudaGraph(o.cudaGraph);
		sdfDat->afterStep(b, dt, sdfSettings(), stream);
		if (autoMargin)
			sdfDat->autoMargin(marginLo, marginHi, 2.5 / o.gamma, margin, stream);
	}
};

b4_SdfStepCUDA::b4_SdfStepCUDA(b4_GpuRigidBodyPipelineCUDA* pipeline, b4_SdfCollisionCUDA* collider,
								 const int* kinds, bool sdfMixed)
	: m_impl(new Impl)
{
	Impl& m = *m_impl;
	if (!pipeline || !collider)
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "b4_SdfStepCUDA: a pipeline and a collider");
		return;
	}
	check(cudaGetDevice(&m.device), "cudaGetDevice");
	m.pipeline = pipeline;
	m.np = pipeline->getNarrowphase();
	m.collider = collider;
	m.stream = pipeline->getStream();
	m.n = m.np->getNumRigidBodies();
	if (m.n <= 0 || m.n > collider->maxBodies())
	{
		b4_ReportErrorf(B4_ERR_INVALID_ARG, "b4_SdfStepCUDA: the world's bodies (%d) are not the collider's (at most %d)",
						m.n, collider->maxBodies());
		m.n = 0;
		return;
	}
	m.isMixed = kinds != nullptr;
	m.sdfMixed = sdfMixed ? 1 : 0;
	if (m.isMixed)
	{
		m.hostKinds.append(kinds, (size_t)m.n);
		for (int k : m.hostKinds)
			if (k < kTable || k > kSdf)
			{
				b4_ReportError(B4_ERR_INVALID_ARG, "b4_SdfStepCUDA: kinds are 0 (table), 1 (convex) or 2 (SDF)");
				m.n = 0;
				return;
			}
		alloc(m.kinds, m.n);
		check(cudaMemcpy(m.kinds, kinds, m.n * sizeof(int), cudaMemcpyHostToDevice), "upload the kinds");
		alloc(m.sdfAabbs, 8 * (size_t)m.n);
		alloc(m.splitCounts, 3);
		check(cudaMemset(m.splitCounts, 0, 3 * sizeof(int)), "cudaMemset");
		alloc(m.mergedCount, 1);
		check(cudaMemset(m.mergedCount, 0, sizeof(int)), "cudaMemset");
		m.growMerged(1);
	}
}

b4_SdfStepCUDA::~b4_SdfStepCUDA() { delete m_impl; }

int b4_SdfStepCUDA::numBodies() const { return m_impl->n; }
bool b4_SdfStepCUDA::mixed() const { return m_impl->isMixed; }
b4_GpuRigidBodyPipelineCUDA* b4_SdfStepCUDA::pipeline() const { return m_impl->pipeline; }

void b4_SdfStepCUDA::setDatShapes(const b4_DatSdfShapesCUDA& shapes, double maxReach)
{
	Impl& m = *m_impl;
	if ((int)shapes.radii().size() != m.n)
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "b4_SdfStepCUDA::setDatShapes: the shapes are for another number of bodies");
		return;
	}
	check(cudaStreamSynchronize(m.stream), "cudaStreamSynchronize");  //	(the old DAT's buffers may still be read)
	delete m.sdfDat;
	m.sdfDat = new b4_DatSdfCUDA(m.n, shapes.shapes(), shapes.radii().data());
	if (m.reservedPairs)
		m.sdfDat->reservePointPairs(m.reservedPairs);
	m.shapesReach = maxReach;
}

bool b4_SdfStepCUDA::hasDatShapes() const { return m_impl->sdfDat != nullptr; }

void b4_SdfStepCUDA::setDat(const DatOptions& options)
{
	Impl& m = *m_impl;
	if (options.enabled && !m.sdfDat)
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "b4_SdfStepCUDA::setDat: DAT needs its shapes first (setDatShapes)");
		return;
	}
	if (options.group < 1 || options.group > 32)
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "b4_SdfStepCUDA::setDat: group is 1 to 32");
		return;
	}
	if (!(options.gamma > 0))
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "b4_SdfStepCUDA::setDat: gamma must be positive");
		return;
	}
	const bool was = m.options.enabled;
	m.options = options;
	if (was && !options.enabled)
		m.restoreReach();  //	(the reach set by hand again)
	if (m.autoMargin && m.collider)
		m.collider->setMarginGpu(options.enabled ? m.margin : nullptr);
}

const b4_SdfStepCUDA::DatOptions& b4_SdfStepCUDA::dat() const { return m_impl->options; }

void b4_SdfStepCUDA::setAutoMargin(bool on, double lo, double hi)
{
	Impl& m = *m_impl;
	m.autoMargin = on;
	m.marginLo = lo;
	m.marginHi = hi;
	if (on)
	{
		if (!m.margin)
			alloc(m.margin, 1);
		const float start = (float)lo;  //	(until DAT's first step says otherwise)
		check(cudaMemcpy(m.margin, &start, sizeof(float), cudaMemcpyHostToDevice), "upload the margin");
		m.collider->setMarginGpu(m.options.enabled ? m.margin : nullptr);
	}
	else if (m.collider->marginGpu() == m.margin)
		m.collider->setMarginGpu(nullptr);
}

void b4_SdfStepCUDA::setUseCudaGraph(bool on)
{
	Impl& m = *m_impl;
	m.useGraph = on;
	if (!on)
		for (cudaGraphExec_t& e : m.execs)
			if (e)
			{
				cudaGraphExecDestroy(e);
				e = nullptr;
			}
}

void b4_SdfStepCUDA::reservePointPairs(int count)
{
	Impl& m = *m_impl;
	m.reservedPairs = std::max(m.reservedPairs, count);
	if (m.sdfDat)
		m.sdfDat->reservePointPairs(count);
}

int b4_SdfStepCUDA::step(float dt)
{
	Impl& m = *m_impl;
	if (m.np->getNumRigidBodies() != m.n)
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "b4_SdfStepCUDA::step: the world's body count changed; make a new step");
		return 0;
	}
	//	at most stepsInFlight steps queued: wait for the end of the one that many back (as stepSimulation)
	const int inFlight = std::min(b4_AsyncCountsCUDA<int>::stepsInFlight(), 8);
	if (m.steps >= inFlight && m.ends[m.steps % inFlight])
		check(cudaEventSynchronize(m.ends[m.steps % inFlight]), "cudaEventSynchronize");
	b4_FreeDeferredCUDA(m.stream);
	const bool dat = m.options.enabled && m.sdfDat;
	if (dat)
		m.beforeStep(dt);
	m.collider->reserveContacts(m.collider->pairCapacity());  //	(the collider's contacts: no allocation in a capture)
	//	(the robots' tables, if they changed - a trajectory played - uploaded before a capture, which cannot wait)
	m.pipeline->prepareStages();
	const bool capture = m.useGraph && !m.graphFailed && !m.lastSynced && m.pipeline->stagesCapturable();
	if (!capture || !m.captureStep(dt))
	{
		const unsigned long long syncs = b4_HostSyncsRef();
		m.collideAndSolve(dt);
		m.lastSynced = b4_HostSyncsRef() != syncs;
		++m.uncaptured;
	}
	if (dat)
		m.afterStep(dt);
	cudaEvent_t& end = m.ends[m.steps % inFlight];
	if (!end)
		check(cudaEventCreateWithFlags(&end, cudaEventDisableTiming), "cudaEventCreate");
	check(cudaEventRecord(end, m.stream), "cudaEventRecord");
	++m.steps;
	return m.lastCapacity;
}

const b4_cuContact4Data* b4_SdfStepCUDA::contacts() const { return m_impl->lastContacts; }
const int* b4_SdfStepCUDA::contactCountGpu() const { return m_impl->lastCount; }

b4_SdfStepCUDA::Counts b4_SdfStepCUDA::counts()
{
	Impl& m = *m_impl;
	Counts c;
	check(cudaStreamSynchronize(m.stream), "cudaStreamSynchronize");
	auto read = [&](const int* p) {
		int v = 0;
		if (p)
			check(cudaMemcpy(&v, p, sizeof(int), cudaMemcpyDeviceToHost), "read back");
		return v;
	};
	c.contacts = read(m.lastCount);
	if (m.isMixed)
	{
		c.convexPairs = read(m.splitCounts);
		c.sdfPairs = read(m.splitCounts + 1);
		c.sdfDropped = read(m.splitCounts + 2);
		c.convexManifolds = read(m.np->getNumContactsGpuPtr());
		c.sdfContacts = read(m.collider->contactCountGpu());
	}
	else
		c.sdfContacts = c.contacts;
	return c;
}

b4_DatCUDA::Stats b4_SdfStepCUDA::takeConvexStats()
{
	Impl& m = *m_impl;
	return m.convexDat ? m.convexDat->takeStats(m.stream) : b4_DatCUDA::Stats();
}

b4_DatSdfCUDA::Stats b4_SdfStepCUDA::takeSdfStats()
{
	Impl& m = *m_impl;
	return m.sdfDat ? m.sdfDat->takeStats(m.stream) : b4_DatSdfCUDA::Stats();
}

b4_DatSdfCUDA::Readout b4_SdfStepCUDA::readout()
{
	Impl& m = *m_impl;
	return m.sdfDat ? m.sdfDat->readout(m.stream) : b4_DatSdfCUDA::Readout();
}

void b4_SdfStepCUDA::clearances(float* out)
{
	Impl& m = *m_impl;
	if (!m.sdfDat)
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "b4_SdfStepCUDA::clearances: no DAT shapes");
		return;
	}
	m.sdfDat->clearances(m.bodies(), out, m.stream);
}

int b4_SdfStepCUDA::numCand() const { return m_impl->sdfDat ? m_impl->sdfDat->numCand() : 0; }

void b4_SdfStepCUDA::graphCounts(unsigned long long* captured, unsigned long long* instantiated,
								  unsigned long long* uncaptured, unsigned long long* datReplays) const
{
	const Impl& m = *m_impl;
	*captured = m.captured;
	*instantiated = m.instantiated;
	*uncaptured = m.uncaptured;
	*datReplays = (m.sdfDat ? m.sdfDat->graphReplays() : 0) + (m.convexDat ? m.convexDat->graphReplays() : 0);
}
