// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
See b4_GpuArticulationsCUDA.h.
*/
#include "gpu_articulations_cuda.h"

#include "bullet4/collision/narrow_phase/shared/rigid_body_data.h"
#include "bullet4/common/sort.h"
#include "bullet4/common/status.h"
#include "solver_cuda.h"
#include "solver_warm_state_cuda.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>


using namespace b4_cuda::articulation;
namespace pgs = b4_cuda::pgsmanifold;
namespace rb = b4_cuda::robot;

namespace
{
//	Grows a scratch array to at least n elements, geometrically, without
//	keeping its contents.
template <typename T>
T* grow(b4_CudaArray<T>& array, size_t n)
{
	if (n > array.capacity())
		array.reserve(n + n / 2 + 256, false);
	array.resize(n, false);
	return array.getDeviceBuffer();
}

template <typename T>
void upload(b4_CudaArray<T>& array, const b4_Array<T>& host)
{
	array.resize(host.size(), false);
	if (!host.empty())
		array.copyFromHostPointer(host.data(), host.size(), 0, false);
}

template <typename T>
void upload(b4_CudaArray<T>& array, b4_Span<const T> host)
{
	array.resize(host.size(), false);
	if (!host.empty())
		array.copyFromHostPointer(host.data(), host.size(), 0, false);
}

const b4_cuRigidBodyData* cu(const b4_RigidBodyData* bodies)
{
	return reinterpret_cast<const b4_cuRigidBodyData*>(bodies);
}

b4_cuFloat4 float4Of(const float* v, int n, float w = 0.f)
{
	return b4_cuMakeFloat4(v[0], v[1], v[2], n > 3 ? v[3] : w);
}

bool requireSize(size_t size, size_t expected, const char* what)
{
	if (size != expected)
	{
		b4_ReportErrorf(B4_ERR_INVALID_ARG, "%s has %zu values, expected %zu", what, size, expected);
		return false;
	}
	return true;
}
}  // namespace

b4_GpuArticulationsCUDA::b4_GpuArticulationsCUDA(cudaStream_t stream)
	: m_stream(stream),
	  m_typesGpu(stream),
	  m_poolGpu(stream),
	  m_fpoolGpu(stream),
	  m_limitRows(stream),
	  m_limitCounts(stream),
	  m_instancesGpu(stream),
	  m_proxiesGpu(stream),
	  m_bodyLinksGpu(stream),
	  m_bodyWorldsGpu(stream),
	  m_bodyFiltersGpu(stream),
	  m_counts(stream),
	  m_scanned(stream),
	  m_manifolds(stream),
	  m_sides(stream),
	  m_rangeStart(stream),
	  m_rangeEnd(stream),
	  m_rows(stream),
	  m_sideDofs(stream),
	  m_records(stream),
	  m_temp(stream),
	  m_modelsGpu(stream),
	  m_robotBodiesGpu(stream),
	  m_robotLinksGpu(stream),
	  m_robotLoopsGpu(stream),
	  m_robotPoolGpu(stream),
	  m_robotsGpu(stream),
	  m_trajectoriesGpu(stream),
	  m_clock(stream),
	  m_factorsT(stream),
	  m_axesT(stream),
	  m_coupled(stream),
	  m_responseOut(stream),
	  m_ikRobots(stream),
	  m_ikTargets(stream),
	  m_ikInputs(stream),
	  m_ikOutputs(stream),
	  m_ikScratch(stream),
	  m_dofOffsetsGpu(stream)
{
	for (int i = 0; i < 2; ++i)
	{
		m_keys[i].setStream(stream);
		m_values[i].setStream(stream);
	}
	for (auto& a : m_canon)
		a.setStream(stream);
	m_overflow.setStream(stream);
	m_total.setStream(stream);
	m_claims.setStream(stream);
	m_used.setStream(stream);
	m_colours.setStream(stream);
	m_serial.setStream(stream);
	m_colourStats.setStream(stream);
	m_clock.resizeAndZeroAsync(1);
}

//	COLOURING_CELLS: the rigid contacts' scheduler, with its own buffers, and the
//	robots' manifolds as its records.
struct b4_GpuArticulationsCUDA::CellScheduling
{
	b4_SolverCUDA batcher;
	b4_CudaArray<b4_Contact4> records;
	explicit CellScheduling(cudaStream_t stream) : batcher(1024, stream), records(stream) {}
};

b4_GpuArticulationsCUDA::~b4_GpuArticulationsCUDA()
{
	delete m_cells;
	for (RobotGroup* g : m_groups)
		delete g;
}

void b4_GpuArticulationsCUDA::setColouring(int colouring)
{
	if (colouring < COLOURING_FIXED || colouring > COLOURING_CELLS)
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "colouring: COLOURING_FIXED, COLOURING_DYNAMIC or COLOURING_CELLS");
		return;
	}
	m_colouring = colouring;
}

void b4_GpuArticulationsCUDA::setSolverGrid(const b4_cuInt4& grid, float cellSize)
{
	//	(outside the step's capture: a new grid resizes the scheduler's arrays, waiting
	//	for the stream)
	m_grid = grid;
	m_cellSize = cellSize;
	if (m_colouring != COLOURING_CELLS)
		return;
	if (!m_cells)
		m_cells = new CellScheduling(m_stream);
	m_cells->batcher.setGridDimensions(grid.x, grid.y, grid.z);
}

//	maxChain: kMaxChain for an external engine's robots (their rows in factor coordinates take a lane per chain
//	entry); the built-in robots' (addRobotModel) chains may be longer, up to kMaxDofs (the global-rows path).
int b4_GpuArticulationsCUDA::addType(b4_Span<const int> parent, b4_Span<const int> factorIndex,
									  const b4_Array<b4_Array<int> >& linkDofs, int maxChain)
{
	const int n = (int)parent.size();
	if ((int)factorIndex.size() != n)
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "parent and factor_index must have one entry per degree of freedom");
		return -1;
	}
	if (n > kMaxDofs)
	{
		b4_ReportErrorf(B4_ERR_INVALID_ARG, "a robot has at most %d degrees of freedom", (int)kMaxDofs);
		return -1;
	}
	if (linkDofs.empty())
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "a robot needs at least one link (its base)");
		return -1;
	}
	for (int i = 0; i < n; ++i)
		if (parent[(size_t)i] >= i || parent[(size_t)i] < -1)
		{
			b4_ReportError(B4_ERR_INVALID_ARG, "each degree of freedom's parent must come before it (or be -1)");
			return -1;
		}
	for (const auto& chain : linkDofs)
	{
		if ((int)chain.size() > maxChain)
		{
			b4_ReportErrorf(B4_ERR_INVALID_ARG, "a link is moved by more than %d degrees of freedom", maxChain);
			return -1;
		}
		for (size_t k = 0; k < chain.size(); ++k)
		{
			if (chain[k] < 0 || chain[k] >= n || (k > 0 && chain[k] <= chain[k - 1]))
			{
				b4_ReportError(B4_ERR_INVALID_ARG, "link chains must list degrees of freedom in increasing order");
				return -1;
			}
		}
	}
	Type type;
	type.numDofs = n;
	type.numLinks = (int)linkDofs.size();
	type.parent = (int)m_pool.size();
	m_pool.append(parent.data(), parent.size());
	type.factorIndex = (int)m_pool.size();
	m_pool.append(factorIndex.data(), factorIndex.size());
	//	(D(i) at factorIndex[i], then L(i, j) of its ancestors j, nearest first: solveFactor)
	type.factorSize = 0;
	b4_Array<int> depthOf((size_t)n, 0);
	int maxDepthOf = 0;
	for (int i = 0; i < n; ++i)
	{
		depthOf[(size_t)i] = parent[(size_t)i] >= 0 ? depthOf[(size_t)parent[(size_t)i]] + 1 : 0;
		maxDepthOf = std::max(maxDepthOf, depthOf[(size_t)i]);
		type.factorSize = std::max(type.factorSize, factorIndex[(size_t)i] + 1 + depthOf[(size_t)i]);
	}
	//	the degrees of freedom by depth (each in index order), for prepareRows' solve a level at a time
	type.numLevels = n ? maxDepthOf + 1 : 0;
	type.levels = (int)m_pool.size();
	for (int d = 0; d < type.numLevels; ++d)
		for (int i = 0; i < n; ++i)
			if (depthOf[(size_t)i] == d)
				m_pool.push_back(i);
	type.levelStart = (int)m_pool.size();
	{
		int start = 0;
		for (int d = 0; d < type.numLevels; ++d)
		{
			m_pool.push_back(start);
			for (int v : depthOf)
				if (v == d)
					++start;
		}
		m_pool.push_back(start);
	}
	type.chainStart = (int)m_pool.size();
	int start = 0;
	for (const auto& chain : linkDofs)
	{
		m_maxChain = std::max(m_maxChain, (int)chain.size());
		m_pool.push_back(start);
		start += (int)chain.size();
	}
	m_pool.push_back(start);
	type.chainDofs = (int)m_pool.size();
	for (const auto& chain : linkDofs)
		m_pool.append(chain.data(), chain.size());
	//	A link and its ancestors (whose chain of degrees of freedom is a prefix of
	//	its own, equal for links fixed to each other) do not collide even with
	//	self-collision, as Bullet's URDF_USE_SELF_COLLISION_EXCLUDE_ALL_PARENTS:
	//	robots' shapes often overlap a few joints up the chain.
	type.adjacent = (int)m_pool.size();
	const int numLinks = (int)linkDofs.size();
	for (int a = 0; a < numLinks; ++a)
	{
		for (int b = 0; b < numLinks; ++b)
		{
			const auto& ca = linkDofs[(size_t)a].size() <= linkDofs[(size_t)b].size() ? linkDofs[(size_t)a] : linkDofs[(size_t)b];
			const auto& cb = linkDofs[(size_t)a].size() <= linkDofs[(size_t)b].size() ? linkDofs[(size_t)b] : linkDofs[(size_t)a];
			m_pool.push_back(std::equal(ca.begin(), ca.end(), cb.begin()) ? 1 : 0);
		}
	}
	type.numCouplings = 0;
	type.numLimits = 0;
	type.limitDofs = type.limitQ = type.limitRange = 0;
	m_types.push_back(type);
	m_typeLinkDofs.push_back(linkDofs);
	m_typeExclusions.emplace_back();
	m_typeParentRule.push_back(0);
	m_maxDofs = std::max(m_maxDofs, n);
	m_dirty = true;
	return (int)m_types.size() - 1;
}

void b4_GpuArticulationsCUDA::applyParentOnlyRule(int typeIndex, b4_Span<const int> linkBodies)
{
	const Type& type = m_types[(size_t)typeIndex];
	const auto& chains = m_typeLinkDofs[(size_t)typeIndex];
	const int n = type.numLinks;
	//	(a's chain a prefix of b's: a is b's ancestor, or fixed to it if they are equal)
	const auto prefix = [&](int a, int b) {
		return chains[(size_t)a].size() <= chains[(size_t)b].size() &&
			   std::equal(chains[(size_t)a].begin(), chains[(size_t)a].end(), chains[(size_t)b].begin());
	};
	//	each link with shapes: its nearest ancestor with shapes (the longest chain that is a strict prefix of its own)
	b4_Array<int> nearest((size_t)n, -1);
	for (int b = 0; b < n; ++b)
	{
		if (linkBodies[(size_t)b] < 0)
			continue;
		for (int a = 0; a < n; ++a)
			if (linkBodies[(size_t)a] >= 0 && chains[(size_t)a].size() < chains[(size_t)b].size() && prefix(a, b) &&
				(nearest[(size_t)b] < 0 || chains[(size_t)a].size() > chains[(size_t)nearest[(size_t)b]].size()))
				nearest[(size_t)b] = a;
	}
	for (int a = 0; a < n; ++a)
		for (int b = 0; b < n; ++b)
		{
			const bool fixed = chains[(size_t)a].size() == chains[(size_t)b].size() && prefix(a, b);
			m_pool[(size_t)(type.adjacent + a * n + b)] = fixed || nearest[(size_t)a] == b || nearest[(size_t)b] == a ? 1 : 0;
		}
	for (const auto& p : m_typeExclusions[(size_t)typeIndex])
	{
		m_pool[(size_t)(type.adjacent + p.x * n + p.y)] = 1;
		m_pool[(size_t)(type.adjacent + p.y * n + p.x)] = 1;
	}
	m_dirty = true;
}

int b4_GpuArticulationsCUDA::addInstance(int type, float* qd, const float* factor, const float* axis,
										  const float* links, int stride, b4_Span<const int> linkBodies,
										  int colour, const float origin[3])
{
	const int index = newInstance(type, linkBodies, colour, origin);
	if (index < 0)
		return -1;
	setInstanceArrays(index, qd, factor, axis, links, stride);
	return index;
}

int b4_GpuArticulationsCUDA::newInstance(int type, b4_Span<const int> linkBodies, int colour,
										  const float origin[3])
{
	if (type < 0 || type >= (int)m_types.size())
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "invalid articulation type");
		return -1;
	}
	if ((int)linkBodies.size() != m_types[(size_t)type].numLinks)
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "link_bodies needs one body (or -1) per link of the type");
		return -1;
	}
	if (colour < 0)
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "colour must not be negative");
		return -1;
	}
	for (int l = 0; l < (int)linkBodies.size(); ++l)
	{
		if (linkBodies[(size_t)l] >= 0 && m_proxyBodies.contains(linkBodies[(size_t)l]))
		{
			b4_ReportErrorf(B4_ERR_INVALID_ARG, "body %d is already a robot link", linkBodies[(size_t)l]);
			return -1;
		}
		for (int k = 0; k < l; ++k)
			if (linkBodies[(size_t)l] >= 0 && linkBodies[(size_t)k] == linkBodies[(size_t)l])
			{
				b4_ReportErrorf(B4_ERR_INVALID_ARG, "body %d is the body of two links", linkBodies[(size_t)l]);
				return -1;
			}
	}
	if (m_selfCollisionParentOnly && !m_typeParentRule[(size_t)type])
	{
		applyParentOnlyRule(type, linkBodies);
		m_typeParentRule[(size_t)type] = 1;
	}
	Instance r;
	r.qd = nullptr;
	r.factor = nullptr;
	r.axis = nullptr;
	r.links = nullptr;
	r.q = nullptr;
	r.stride = 1;
	r.type = type;
	r.colour = colour;
	r.robot = -1;
	r.origin = b4_cuMakeFloat4(origin[0], origin[1], origin[2], 0.f);
	m_instances.push_back(r);
	const int index = (int)m_instances.size() - 1;
	++m_pairFilterVersion;
	for (int l = 0; l < (int)linkBodies.size(); ++l)
	{
		if (linkBodies[(size_t)l] < 0)
			continue;
		m_proxyBodies.insert(linkBodies[(size_t)l], 1);
		Proxy p;
		p.body = linkBodies[(size_t)l];
		p.instance = index;
		p.link = l;
		p.pad = 0;
		m_proxies.push_back(p);
	}
	m_numColours = std::max(m_numColours, colour + 1);
	m_dirty = true;
	return index;
}

void b4_GpuArticulationsCUDA::setInstancePositions(int instance, const float* q)
{
	if (instance < 0 || instance >= (int)m_instances.size())
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "invalid articulation");
		return;
	}
	if (m_instances[(size_t)instance].robot >= 0)
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "a robot with built-in dynamics has its own positions");
		return;
	}
	m_instances[(size_t)instance].q = q;
	m_dirty = true;
}

void b4_GpuArticulationsCUDA::setTypeLimits(int typeIndex, b4_Span<const int> dofs,
											  b4_Span<const int> positionIndex, b4_Span<const float> lower,
											  b4_Span<const float> upper)
{
	if (typeIndex < 0 || typeIndex >= (int)m_types.size())
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "invalid articulation type");
		return;
	}
	const int n = (int)dofs.size();
	if ((int)positionIndex.size() != n || (int)lower.size() != n || (int)upper.size() != n)
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "set_articulation_type_limits: one position index, lower and upper per limit");
		return;
	}
	Type& type = m_types[(size_t)typeIndex];
	for (int k = 0; k < n; ++k)
		if (dofs[(size_t)k] < 0 || dofs[(size_t)k] >= type.numDofs || positionIndex[(size_t)k] < 0 ||
			!(lower[(size_t)k] <= upper[(size_t)k]))
		{
			b4_ReportError(B4_ERR_INVALID_ARG, "set_articulation_type_limits: a degree of freedom, position or range is invalid");
			return;
		}
	type.numLimits = n;
	type.limitDofs = (int)m_pool.size();
	m_pool.append(dofs.data(), dofs.size());
	type.limitQ = (int)m_pool.size();
	m_pool.append(positionIndex.data(), positionIndex.size());
	type.limitRange = (int)m_fpool.size();
	m_fpool.append(lower.data(), lower.size());
	m_fpool.append(upper.data(), upper.size());
	//	each limit's chain, root first (Type::limitChains)
	b4_Array<int> starts{0}, chains;
	for (int k = 0; k < n; ++k)
	{
		b4_Array<int> chain;
		for (int j = dofs[(size_t)k]; j >= 0; j = m_pool[(size_t)(type.parent + j)])
			chain.push_back(j);
		for (size_t idx = chain.size(); idx-- > 0;)
			chains.push_back(chain[idx]);
		starts.push_back((int)chains.size());
	}
	type.limitChains = (int)m_pool.size();
	m_pool.append(starts.data(), starts.size());
	m_pool.append(chains.data(), chains.size());
	m_dirty = true;
}

void b4_GpuArticulationsCUDA::setLimitRows(bool on, float gap, float erp)
{
	if (!(gap >= 0.f) || !(erp >= 0.f && erp <= 1.f))
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "set_joint_limit_rows: gap >= 0 and 0 <= erp <= 1");
		return;
	}
	m_limitRowsOn = on;
	m_limitGap = gap;
	m_limitErp = erp;
	m_dirty = true;
}

void b4_GpuArticulationsCUDA::buildLimitRows(cudaStream_t stream)
{
	const Tables t = tables();
	if (t.limitRowsOn)
		b4_cuda::articulation::limitRows(t, stream);
}

void b4_GpuArticulationsCUDA::setInstanceArrays(int instance, float* qd, const float* factor, const float* axis,
												 const float* links, int stride)
{
	if (instance < 0 || instance >= (int)m_instances.size())
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "invalid articulation");
		return;
	}
	if (!qd || !factor || !axis || !links || stride <= 0)
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "an articulation needs its four arrays and a positive stride");
		return;
	}
	Instance& r = m_instances[(size_t)instance];
	if (r.robot >= 0)
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "a robot with built-in dynamics has its own arrays");
		return;
	}
	r.qd = qd;
	r.factor = factor;
	r.axis = axis;
	r.links = links;
	r.stride = stride;
	m_dirty = true;
}

void b4_GpuArticulationsCUDA::setInstanceOrigin(int instance, const float origin[3])
{
	if (instance < 0 || instance >= (int)m_instances.size())
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "invalid articulation");
		return;
	}
	m_instances[(size_t)instance].origin = b4_cuMakeFloat4(origin[0], origin[1], origin[2], 0.f);
	m_dirty = true;
}

void b4_GpuArticulationsCUDA::getInstanceOrigin(int instance, float origin[3]) const
{
	if (instance < 0 || instance >= (int)m_instances.size())
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "invalid articulation");
		return;
	}
	const b4_cuFloat4& o = m_instances[(size_t)instance].origin;
	origin[0] = o.x;
	origin[1] = o.y;
	origin[2] = o.z;
}

void b4_GpuArticulationsCUDA::setInstanceColour(int instance, int colour)
{
	if (instance < 0 || instance >= (int)m_instances.size() || colour < 0)
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "invalid articulation or colour");
		return;
	}
	m_instances[(size_t)instance].colour = colour;
	m_numColours = 1;
	for (const Instance& r : m_instances)
		m_numColours = std::max(m_numColours, r.colour + 1);
	m_dirty = true;
}

void b4_GpuArticulationsCUDA::setBodyWorld(int body, int world)
{
	if (body < 0)
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "invalid body");
		return;
	}
	if ((int)m_bodyWorlds.size() <= body)
		m_bodyWorlds.resize((size_t)(body + 1), -1);
	m_bodyWorlds[(size_t)body] = world < 0 ? -1 : world;
	m_haveWorlds = true;
	m_dirty = true;
	++m_pairFilterVersion;
}

void b4_GpuArticulationsCUDA::setBodyWorlds(const int* worlds, int count)
{
	m_bodyWorlds.clear();
	if (count > 0)
		m_bodyWorlds.append(worlds, (size_t)count);
	for (int& w : m_bodyWorlds)
		w = w < 0 ? -1 : w;
	m_haveWorlds = count > 0;
	m_dirty = true;
	++m_pairFilterVersion;
}

const int* b4_GpuArticulationsCUDA::getBodyWorldsGpu()
{
	return m_haveWorlds && m_bodyWorldsGpu.size() > 0 ? m_bodyWorldsGpu.getDeviceBuffer() : nullptr;
}

int b4_GpuArticulationsCUDA::getNumBodyWorlds() const
{
	int most = 0;
	for (int w : m_bodyWorlds)
		most = std::max(most, w);
	return most + 1;
}

void b4_GpuArticulationsCUDA::setBodyCollisionFilters(const int* contype, const int* conaffinity, int count)
{
	m_bodyFilters.resize(count);
	for (int b = 0; b < count; ++b)
		m_bodyFilters[b] = b4_cuInt2{contype[b], conaffinity[b]};
	m_haveFilters = count > 0;
	m_dirty = true;
	++m_pairFilterVersion;
}

int b4_GpuArticulationsCUDA::addRobotModel(const RobotModel& d)
{
	const int nb = (int)d.parent.size();
	if (nb < 1)
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "a robot model needs at least its base");
		return -1;
	}
	if (!requireSize(d.joint.size(), nb, "joint") ||
		!requireSize(d.rotation.size(), 4 * (size_t)nb, "rotation") ||
		!requireSize(d.translation.size(), 3 * (size_t)nb, "translation") ||
		!requireSize(d.axis.size(), 3 * (size_t)nb, "axis") ||
		!requireSize(d.armature.size(), nb, "armature") ||
		!requireSize(d.effortLimit.size(), nb, "effort_limit"))
		return -1;
	if (!d.lowerLimit.empty() || !d.upperLimit.empty())
	{
		if (!requireSize(d.lowerLimit.size(), nb, "lower_limit") ||
			!requireSize(d.upperLimit.size(), nb, "upper_limit"))
			return -1;
	}
	if (!d.topSpeed.empty() && !requireSize(d.topSpeed.size(), nb, "top_speed"))
		return -1;
	if (!requireSize(d.mass.size(), nb, "mass") ||
		!requireSize(d.com.size(), 3 * (size_t)nb, "com") ||
		!requireSize(d.inertia.size(), 6 * (size_t)nb, "inertia"))
		return -1;
	const int nl = (int)d.linkBody.size();
	if (nl < 1)
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "a robot model needs at least one link");
		return -1;
	}
	if (!requireSize(d.linkRotation.size(), 4 * (size_t)nl, "link_rotation") ||
		!requireSize(d.linkTranslation.size(), 3 * (size_t)nl, "link_translation"))
		return -1;
	if (d.parent[0] != -1 || d.joint[0] != rb::kJointBase)
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "body 0 must be the base (parent -1, joint 0)");
		return -1;
	}
	const int baseDofs = d.floating ? 6 : 0;
	const int numDofs = baseDofs + nb - 1;
	if (numDofs > kMaxDofs)
	{
		b4_ReportErrorf(B4_ERR_INVALID_ARG, "a robot has at most %d degrees of freedom", (int)kMaxDofs);
		return -1;
	}
	//	(the robot dynamics' capacity, a warp a robot: robot::kMaxBodies. Chains deeper than kMaxChain take the
	//	contact solve's global-rows path and the responses' scratch, Tables::rowScratch / responseScratch.)
	if (nb > rb::kMaxBodies)
	{
		b4_ReportErrorf(B4_ERR_INVALID_ARG, "a robot has at most %d bodies", (int)rb::kMaxBodies);
		return -1;
	}
	b4_Array<int> depth((size_t)nb, 0);
	int maxDepth = 0;
	for (int i = 1; i < nb; ++i)
	{
		const int p = d.parent[(size_t)i];
		if (p < 0 || p >= i)
		{
			b4_ReportError(B4_ERR_INVALID_ARG, "each body's parent must come before it");
			return -1;
		}
		if (d.joint[(size_t)i] < rb::kJointRevolute || d.joint[(size_t)i] > rb::kJointBallAxis)
		{
			b4_ReportError(B4_ERR_INVALID_ARG, "bodies after the base need a revolute (1) or prismatic (2) joint, or a ball joint's first (3) or next (4) axis");
			return -1;
		}
		//	depth-first: the parent is on the path to the previous body
		int j = i - 1;
		while (j >= 0 && j != p)
			j = d.parent[(size_t)j];
		if (j != p)
		{
			b4_ReportError(B4_ERR_INVALID_ARG, "the bodies must be in depth-first order");
			return -1;
		}
		depth[(size_t)i] = depth[(size_t)p] + 1;
		maxDepth = std::max(maxDepth, depth[(size_t)i]);
	}
	for (int l = 0; l < nl; ++l)
		if (d.linkBody[(size_t)l] < 0 || d.linkBody[(size_t)l] >= nb)
		{
			b4_ReportError(B4_ERR_INVALID_ARG, "invalid link_body");
			return -1;
		}
	//	Ball joints (b4_RobotDynamicsCUDA.h): each axis the only child of the one before, at its pose, the axes
	//	orthonormal, and all but the last body without mass or links; the joints' positions in q.
	b4_Array<int> positionIndex((size_t)nb, 0), ballAxes((size_t)nb, 0), ballAxis((size_t)nb, 0), ballParent((size_t)nb, 0);
	b4_Array<int> numChildren((size_t)nb, 0), numLinksOf((size_t)nb, 0);
	for (int i = 1; i < nb; ++i)
		++numChildren[(size_t)d.parent[(size_t)i]];
	for (int l = 0; l < nl; ++l)
		++numLinksOf[(size_t)d.linkBody[(size_t)l]];
	b4_Array<float> axes(d.axis);
	int numPositions = d.floating ? 7 : 0;
	for (int i = 1; i < nb; ++i)
	{
		const int p = d.parent[(size_t)i];
		if (d.joint[(size_t)i] == rb::kJointBallAxis)
		{
			if ((d.joint[(size_t)p] != rb::kJointBall && d.joint[(size_t)p] != rb::kJointBallAxis) || p != i - 1 ||
				ballAxis[(size_t)p] >= 2)
			{
				b4_ReportError(B4_ERR_INVALID_ARG, "a ball joint's next axis (4) follows its first (3) or next axis, as the body before it, and a ball has at most three axes");
				return -1;
			}
			const float* r = &d.rotation[(size_t)(4 * i)];
			const float* t = &d.translation[(size_t)(3 * i)];
			if (std::fabs(t[0]) + std::fabs(t[1]) + std::fabs(t[2]) > 1e-6f ||
				std::fabs(r[0]) + std::fabs(r[1]) + std::fabs(r[2]) > 1e-6f)
			{
				b4_ReportError(B4_ERR_INVALID_ARG, "a ball joint's next axis (4) has no translation and no rotation");
				return -1;
			}
			if (numChildren[(size_t)p] != 1 || numLinksOf[(size_t)p] != 0 || d.mass[(size_t)p] != 0.f)
			{
				b4_ReportError(B4_ERR_INVALID_ARG, "a ball joint's bodies before its last have one child (its next axis), no links and no mass");
				return -1;
			}
			for (int k = 0; k < 6; ++k)
				if (d.inertia[(size_t)(6 * p + k)] != 0.f)
				{
					b4_ReportError(B4_ERR_INVALID_ARG, "a ball joint's bodies before its last have no inertia");
					return -1;
				}
			ballAxis[(size_t)i] = ballAxis[(size_t)p] + 1;
			ballParent[(size_t)i] = ballParent[(size_t)p];
			positionIndex[(size_t)i] = positionIndex[(size_t)p];
		}
		else if (d.joint[(size_t)i] == rb::kJointBall)
		{
			ballParent[(size_t)i] = p;
			positionIndex[(size_t)i] = numPositions;
			numPositions += 4;
		}
		else
			positionIndex[(size_t)i] = numPositions++;
		if (d.joint[(size_t)i] == rb::kJointBall || d.joint[(size_t)i] == rb::kJointBallAxis)
		{
			float* a = &axes[(size_t)(3 * i)];
			const float length = std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
			if (!(length > 1e-6f))
			{
				b4_ReportError(B4_ERR_INVALID_ARG, "a ball joint's axis is zero");
				return -1;
			}
			for (int k = 0; k < 3; ++k)
				a[k] /= length;
			for (int j = i - ballAxis[(size_t)i]; j < i; ++j)
			{
				const float* b = &axes[(size_t)(3 * j)];
				if (std::fabs(a[0] * b[0] + a[1] * b[1] + a[2] * b[2]) > 1e-4f)
				{
					b4_ReportError(B4_ERR_INVALID_ARG, "a ball joint's axes are orthogonal");
					return -1;
				}
			}
		}
	}
	for (int i = nb - 1; i >= 1; --i)
		if (d.joint[(size_t)i] == rb::kJointBall || d.joint[(size_t)i] == rb::kJointBallAxis)
			ballAxes[(size_t)i] = (i + 1 < nb && d.joint[(size_t)(i + 1)] == rb::kJointBallAxis && d.parent[(size_t)(i + 1)] == i)
							  ? ballAxes[(size_t)(i + 1)]
							  : ballAxis[(size_t)i] + 1;
	if (!d.damping.empty() && !requireSize(d.damping.size(), nb, "damping"))
		return -1;
	b4_Array<int> couplings;  // the followers of coupling constraints
	if (!d.coupled.empty())
	{
		if (!requireSize(d.coupled.size(), nb, "coupled") ||
			!requireSize(d.couplingStiffness.size(), nb, "coupling_stiffness") ||
			!requireSize(d.couplingDamping.size(), nb, "coupling_damping"))
			return -1;
		if (!d.couplingMultiplier.empty() && !requireSize(d.couplingMultiplier.size(), nb, "coupling_multiplier"))
			return -1;
		if (!d.couplingOffset.empty() && !requireSize(d.couplingOffset.size(), nb, "coupling_offset"))
			return -1;
		if (!d.couplingConstraint.empty() && !requireSize(d.couplingConstraint.size(), nb, "coupling_constraint"))
			return -1;
		for (int i = 0; i < nb; ++i)
		{
			const int ci = d.coupled[(size_t)i];
			if (ci < 0 || ci >= nb || (ci > 0 && (i == 0 || ci == i)))
			{
				b4_ReportError(B4_ERR_INVALID_ARG, "coupled: another body's index (> 0) for bodies after the base, or 0");
				return -1;
			}
			if (ci > 0 && (ballAxes[(size_t)i] > 0 || ballAxes[(size_t)ci] > 0))
			{
				b4_ReportError(B4_ERR_INVALID_ARG, "coupled: ball joints cannot be coupled");
				return -1;
			}
			if (ci > 0 && !d.couplingMultiplier.empty() && !std::isfinite(d.couplingMultiplier[(size_t)i]))
			{
				b4_ReportError(B4_ERR_INVALID_ARG, "coupling_multiplier: finite");
				return -1;
			}
			if (ci > 0 && !d.couplingOffset.empty() && !std::isfinite(d.couplingOffset[(size_t)i]))
			{
				b4_ReportError(B4_ERR_INVALID_ARG, "coupling_offset: finite");
				return -1;
			}
			if (ci > 0 && !d.couplingConstraint.empty() && d.couplingConstraint[(size_t)i] != 0)
			{
				if (!(d.couplingDamping[(size_t)i] >= 0.f) || std::isnan(d.couplingStiffness[(size_t)i]))
				{
					b4_ReportError(B4_ERR_INVALID_ARG, "a coupling constraint's damping is >= 0 (and its stiffness a number, <= 0: rigid)");
					return -1;
				}
				couplings.push_back(i);
			}
		}
	}
	else if (!d.couplingMultiplier.empty() || !d.couplingOffset.empty() || !d.couplingConstraint.empty())
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "coupling_multiplier, coupling_offset and coupling_constraint need coupled");
		return -1;
	}
	//	the loop closures, their anchors and (unit) axes in their links' frames
	const int numLoops = (int)d.loopRows.size();
	if (!requireSize(d.loopLinks.size(), 2 * (size_t)numLoops, "loop_links") ||
		!requireSize(d.loopFrames.size(), 12 * (size_t)numLoops, "loop_frames"))
		return -1;
	b4_Array<rb::Loop> loops;
	int numLoopRows = 0;
	for (int c = 0; c < numLoops; ++c)
	{
		const int a = d.loopLinks[(size_t)(2 * c)], b = d.loopLinks[(size_t)(2 * c + 1)];
		if (a < 0 || a >= nl || b < 0 || b >= nl || a == b)
		{
			b4_ReportError(B4_ERR_INVALID_ARG, "loop_links: two different links of the model per loop");
			return -1;
		}
		if (d.loopRows[(size_t)c] != 2 && d.loopRows[(size_t)c] != 3 && d.loopRows[(size_t)c] != 5)
		{
			b4_ReportError(B4_ERR_INVALID_ARG, "loop_rows: 2 (a planar loop's hinge), 3 (a point joint) or 5 (a hinge) per loop");
			return -1;
		}
		const float* f = &d.loopFrames[12 * (size_t)c];
		for (int k = 0; k < 12; ++k)
			if (!std::isfinite(f[k]))
			{
				b4_ReportError(B4_ERR_INVALID_ARG, "loop_frames: finite");
				return -1;
			}
		rb::Loop loop{};
		loop.linkA = a;
		loop.linkB = b;
		loop.numRows = d.loopRows[(size_t)c];
		loop.anchorA = float4Of(f, 3);
		loop.anchorB = float4Of(f + 3, 3);
		float loopAxes[2][3];
		for (int s = 0; s < 2; ++s)
		{
			const float* v = f + 6 + 3 * s;
			const float length = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
			if (loop.numRows != 3 && !(length > 1e-6f))
			{
				b4_ReportError(B4_ERR_INVALID_ARG, "loop_frames: a hinge's axes are not zero");
				return -1;
			}
			for (int k = 0; k < 3; ++k)
				loopAxes[s][k] = length > 1e-6f ? v[k] / length : (k == 0 ? 1.f : 0.f);
		}
		loop.axisA = float4Of(loopAxes[0], 3);
		loop.axisB = float4Of(loopAxes[1], 3);
		loops.push_back(loop);
		numLoopRows += loop.numRows;
	}
	if (!requireSize(d.excludedLinkPairs.size() % 2, 0, "excluded_link_pairs (2 links per pair)"))
		return -1;
	for (int k : d.excludedLinkPairs)
		if (k < 0 || k >= nl)
		{
			b4_ReportError(B4_ERR_INVALID_ARG, "excluded_link_pairs: links of the model");
			return -1;
		}
	if (!(d.stopErp >= 0.f && d.stopErp <= 1.f) || !(d.stopTolerance >= 0.f) ||
		(d.stopErp > 0.f && !(d.stopCfm > 0.f && d.stopCfm < 1.f)))
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "a robot model's stops: ERP in [0, 1], CFM in (0, 1) and tolerance >= 0");
		return -1;
	}

	rb::Model m{};
	m.numBodies = nb;
	m.numLinks = nl;
	m.numDofs = numDofs;
	m.numPositions = numPositions;
	m.floating = d.floating ? 1 : 0;
	m.firstBody = (int)m_robotBodies.size();
	m.firstLink = (int)m_robotLinks.size();
	m.maxDepth = maxDepth;
	m.basePosition = float4Of(d.basePosition, 3);
	m.baseRotation = float4Of(d.baseRotation, 4);
	m.gravityScale = d.gravityScale;
	m.stopErp = d.stopErp;
	m.stopCfm = d.stopCfm;
	m.stopTolerance = d.stopTolerance;
	m.stopSplit = d.stopSplit ? 1 : 0;
	m.speedStop = d.speedStop ? 1 : 0;
	m.pdClampImplicit = d.pdClampImplicit ? 1 : 0;
	//	the coupling constraints' followers
	m.numCouplings = (int)couplings.size();
	m.couplings = (int)m_robotPool.size();
	m_robotPool.append(couplings.data(), couplings.size());
	m.numLoops = numLoops;
	m.firstLoop = (int)m_robotLoops.size();
	m.numLoopRows = numLoopRows;
	m_robotLoops.append(loops.data(), loops.size());
	//	the bodies by depth, and each body's children
	m.levelStart = (int)m_robotPool.size();
	b4_Array<int> count((size_t)(m.maxDepth + 2), 0);
	for (int i = 0; i < nb; ++i)
		++count[(size_t)(depth[(size_t)i] + 1)];
	for (int k = 1; k < (int)count.size(); ++k)
		count[(size_t)k] += count[(size_t)(k - 1)];
	m_robotPool.append(count.data(), count.size());
	m.levelBodies = (int)m_robotPool.size();
	b4_Array<int> byLevel((size_t)nb);
	b4_Array<int> next;
	next.append(count.data(), count.size() - 1);
	for (int i = 0; i < nb; ++i)
		byLevel[(size_t)(next[(size_t)depth[(size_t)i]]++)] = i;
	m_robotPool.append(byLevel.data(), byLevel.size());
	m.childStart = (int)m_robotPool.size();
	b4_Array<int> childStart((size_t)(nb + 1), 0), children;
	for (int i = 0; i < nb; ++i)
	{
		childStart[(size_t)i] = (int)children.size();
		for (int c = i + 1; c < nb; ++c)
			if (d.parent[(size_t)c] == i)
				children.push_back(c);
	}
	childStart[(size_t)nb] = (int)children.size();
	m_robotPool.append(childStart.data(), childStart.size());
	m.children = (int)m_robotPool.size();
	m_robotPool.append(children.data(), children.size());
	if (children.empty())
		m_robotPool.push_back(0);

	for (int i = 0; i < nb; ++i)
	{
		rb::Body b{};
		b.parent = d.parent[(size_t)i];
		b.joint = d.joint[(size_t)i];
		b.depth = depth[(size_t)i];
		b.rotation = float4Of(&d.rotation[(size_t)(4 * i)], 4);
		b.translation = float4Of(&d.translation[(size_t)(3 * i)], 3, d.effortLimit[(size_t)i]);
		b.axis = float4Of(&axes[(size_t)(3 * i)], 3, d.armature[(size_t)i]);
		b.positionIndex = positionIndex[(size_t)i];
		b.ballAxes = ballAxes[(size_t)i];
		b.ballAxis = ballAxis[(size_t)i];
		b.ballParent = ballParent[(size_t)i];
		b.com = float4Of(&d.com[(size_t)(3 * i)], 3, d.mass[(size_t)i]);
		b.inertia = float4Of(&d.inertia[(size_t)(6 * i)], 3);
		b.inertiaOff = float4Of(&d.inertia[(size_t)(6 * i + 3)], 3);
		const bool range = !d.lowerLimit.empty();
		b.limits = b4_cuMakeFloat4(range ? d.lowerLimit[(size_t)i] : 1.f, range ? d.upperLimit[(size_t)i] : -1.f,
									d.topSpeed.empty() ? 0.f : d.topSpeed[(size_t)i], d.damping.empty() ? 0.f : d.damping[(size_t)i]);
		b.coupling = b4_cuMakeFloat4(1.f, 0.f, 0.f, 0.f);
		if (!d.coupled.empty() && d.coupled[(size_t)i] > 0)
		{
			b.coupled = d.coupled[(size_t)i];
			b.inertia.w = d.couplingStiffness[(size_t)i];
			b.inertiaOff.w = d.couplingDamping[(size_t)i];
			b.coupling = b4_cuMakeFloat4(d.couplingMultiplier.empty() ? 1.f : d.couplingMultiplier[(size_t)i],
										  d.couplingOffset.empty() ? 0.f : d.couplingOffset[(size_t)i],
										  d.couplingConstraint.empty() || !d.couplingConstraint[(size_t)i] ? 0.f : 1.f, 0.f);
		}
		m_robotBodies.push_back(b);
	}
	for (int l = 0; l < nl; ++l)
	{
		rb::Link link{};
		link.body = d.linkBody[(size_t)l];
		link.rotation = float4Of(&d.linkRotation[(size_t)(4 * l)], 4);
		link.translation = float4Of(&d.linkTranslation[(size_t)(3 * l)], 3);
		m_robotLinks.push_back(link);
	}

	//	The contact solver's type: the tree of degrees of freedom (the floating
	//	base's six in a chain) and each link's chain.
	b4_Array<int> dofParent((size_t)numDofs), factorIndex((size_t)numDofs, 0);
	for (int k = 0; k < baseDofs; ++k)
		dofParent[(size_t)k] = k - 1;
	for (int i = 1; i < nb; ++i)
		dofParent[(size_t)(baseDofs + i - 1)] = d.parent[(size_t)i] > 0 ? baseDofs + d.parent[(size_t)i] - 1 : baseDofs - 1;
	b4_Array<b4_Array<int> > linkDofs((size_t)nl);
	for (int l = 0; l < nl; ++l)
	{
		b4_Array<int>& chain = linkDofs[(size_t)l];
		for (int i = d.linkBody[(size_t)l]; i > 0; i = d.parent[(size_t)i])
			chain.push_back(baseDofs + i - 1);
		for (int k = baseDofs - 1; k >= 0; --k)
			chain.push_back(k);
		std::reverse(chain.begin(), chain.end());
	}
	const int typeId = addType(dofParent.span(), factorIndex.span(), linkDofs, kMaxDofs);
	if (typeId < 0)
		return -1;
	m_modelTypes.push_back(typeId);
	//	(the contact passes' check whether a robot has rows beside its manifolds, see solveRobot)
	m_types[(size_t)m_modelTypes.back()].numCouplings = m.numCouplings + m.numLoopRows;
	//	links joined by a loop, and the excluded pairs, never collide (self-collision's filter: as ancestors)
	{
		const Type& type = m_types[(size_t)m_modelTypes.back()];
		const auto exclude = [&](int a, int b) {
			m_pool[(size_t)(type.adjacent + a * type.numLinks + b)] = 1;
			m_pool[(size_t)(type.adjacent + b * type.numLinks + a)] = 1;
			m_typeExclusions[(size_t)m_modelTypes.back()].push_back(b4_cuInt2{a, b});  // (kept by the parent-only rule)
		};
		for (const rb::Loop& loop : loops)
			exclude(loop.linkA, loop.linkB);
		for (size_t k = 0; k + 1 < d.excludedLinkPairs.size(); k += 2)
			exclude(d.excludedLinkPairs[k], d.excludedLinkPairs[k + 1]);
	}
	m_models.push_back(m);
	m_maxDepth = std::max(m_maxDepth, m.maxDepth);
	m_maxBodies = std::max(m_maxBodies, nb);
	m_dirty = true;
	return (int)m_models.size() - 1;
}

int b4_GpuArticulationsCUDA::addRobotGroup(int model, int count, b4_Span<const int> linkBodies,
											b4_Span<const int> colours, b4_Span<const float> origins)
{
	if (model < 0 || model >= (int)m_models.size())
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "invalid robot model");
		return -1;
	}
	if (count < 1)
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "a group needs at least one robot");
		return -1;
	}
	const rb::Model& m = m_models[(size_t)model];
	if (!requireSize(linkBodies.size(), (size_t)count * m.numLinks, "link_bodies"))
		return -1;
	if (!colours.empty() && !requireSize(colours.size(), count, "colours"))
		return -1;
	if (!requireSize(origins.size(), 3 * (size_t)count, "origins"))
		return -1;
	RobotGroup* g = new RobotGroup();
	g->model = model;
	g->count = count;
	g->firstInstance = (int)m_instances.size();
	g->firstRobot = (int)m_robots.size();
	g->perRobot[ROBOT_Q] = m.numPositions;
	g->perRobot[ROBOT_QD] = m.numDofs;
	g->perRobot[ROBOT_QDD] = m.numDofs;
	g->perRobot[ROBOT_CONTROL] = 4 * (m.numBodies - 1);
	g->perRobot[ROBOT_AXIS] = 6 * m.numDofs;
	g->perRobot[ROBOT_LINKS] = 7 * m.numLinks;
	g->perRobot[ROBOT_BODIES] = 7 * m.numBodies;
	g->perRobot[ROBOT_RESPONSE] = rb::responseFloats(m.numBodies);
	g->perRobot[ROBOT_STOPS] = m.numDofs;
	g->perRobot[ROBOT_PUSH] = m.numDofs;
	g->perRobot[ROBOT_MASS_SCALE] = m.numBodies;
	g->perRobot[ROBOT_MAX_SPEED] = m.numBodies - 1;
	g->perRobot[ROBOT_TARGET_VELOCITY] = m.numBodies - 1;
	g->perRobot[ROBOT_COUPLING] = m.numCouplings * rb::couplingFloats(m.numDofs);
	g->perRobot[ROBOT_LOOP] = m.numLoopRows * rb::loopRowFloats(m.numDofs) + rb::loopBlockFloats(m.numLoopRows);
	for (int a = 0; a < kNumRobotArrays; ++a)
	{
		g->arrays[a].setStream(m_stream);
		const size_t n = (size_t)count * std::max(1, g->perRobot[a]);
		g->arrays[a].resize(n, false);
		g->arrays[a].fillZeroAsync(n);
	}
	{
		//	(the model's masses: a factor of 1 for every body)
		const b4_Array<float> ones((size_t)count * g->perRobot[ROBOT_MASS_SCALE], 1.f);
		g->arrays[ROBOT_MASS_SCALE].copyFromHostPointer(ones.data(), ones.size(), 0, false);
		//	(and no maximum speeds)
		const b4_Array<float> unlimited((size_t)count * std::max(1, g->perRobot[ROBOT_MAX_SPEED]),
										 std::numeric_limits<float>::infinity());
		g->arrays[ROBOT_MAX_SPEED].copyFromHostPointer(unlimited.data(), unlimited.size(), 0, false);
	}
	//	the base at the origin, unrotated, and the ball joints unrotated
	b4_Array<int> unit;
	if (m.floating)
		unit.push_back(6);
	for (int i = 1; i < m.numBodies; ++i)
	{
		const rb::Body& b = m_robotBodies[(size_t)(m.firstBody + i)];
		if (b.joint == rb::kJointBall)
			unit.push_back(b.positionIndex + 3);
	}
	if (!unit.empty())
	{
		b4_Array<float> q((size_t)count * g->perRobot[ROBOT_Q], 0.f);
		for (int i = 0; i < count; ++i)
			for (int k : unit)
				q[(size_t)i * g->perRobot[ROBOT_Q] + (size_t)k] = 1.f;
		g->arrays[ROBOT_Q].copyFromHostPointer(q.data(), q.size(), 0, false);
	}
	B4_CUDA_CHECK(cudaStreamSynchronize(m_stream));
	const int type = m_modelTypes[(size_t)model];
	for (int i = 0; i < count; ++i)
	{
		const b4_Span<const int> bodies(linkBodies.data() + (size_t)i * m.numLinks, (size_t)m.numLinks);
		const int instance = newInstance(type, bodies, colours.empty() ? 0 : colours[(size_t)i], &origins[3 * (size_t)i]);
		if (instance < 0)
		{
			delete g;
			return -1;
		}
		rb::Robot r{};
		r.instance = instance;
		r.model = model;
		r.trajectory = -1;
		r.copy = i;
		float* arrays[kNumRobotArrays];
		for (int a = 0; a < kNumRobotArrays; ++a)
			arrays[a] = g->arrays[a].getDeviceBuffer() + (size_t)i * g->perRobot[a];
		r.q = arrays[ROBOT_Q];
		r.qd = arrays[ROBOT_QD];
		r.qdd = arrays[ROBOT_QDD];
		r.control = arrays[ROBOT_CONTROL];
		r.axis = arrays[ROBOT_AXIS];
		r.links = arrays[ROBOT_LINKS];
		r.bodies = arrays[ROBOT_BODIES];
		r.response = arrays[ROBOT_RESPONSE];
		r.stops = arrays[ROBOT_STOPS];
		r.push = arrays[ROBOT_PUSH];
		r.massScale = arrays[ROBOT_MASS_SCALE];
		r.maxSpeed = arrays[ROBOT_MAX_SPEED];
		r.targetVelocity = arrays[ROBOT_TARGET_VELOCITY];
		r.coupling = arrays[ROBOT_COUPLING];
		r.loop = arrays[ROBOT_LOOP];
		Instance& in = m_instances[(size_t)instance];
		in.qd = r.qd;
		in.axis = r.axis;
		in.links = r.links;
		in.stride = 1;
		in.robot = (int)m_robots.size();
		m_robots.push_back(r);
	}
	m_haveCouplings = m_haveCouplings || m.numCouplings > 0 || m.numLoops > 0;
	m_haveLoops = m_haveLoops || m.numLoops > 0;
	m_groups.push_back(g);
	rb::Trajectory none{};
	none.numRows = 0;
	m_trajectories.push_back(none);
	m_dirty = true;
	return (int)m_groups.size() - 1;
}

void b4_GpuArticulationsCUDA::setRobotTrajectory(int group, b4_Span<const float> table, int numRows,
												  b4_Span<const int> joints, b4_Span<const int> channels,
												  float rowDt, b4_Span<const float> startTimes, float loopStart)
{
	if (group < 0 || group >= (int)m_groups.size())
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "invalid robot group");
		return;
	}
	RobotGroup& g = *m_groups[(size_t)group];
	const int numColumns = (int)joints.size();
	const int numJoints = m_models[(size_t)g.model].numBodies - 1;
	const size_t one = (size_t)numRows * numColumns;
	if (numRows < 1 || numColumns < 1 || (table.size() != one && table.size() != one * g.count))
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "a trajectory needs a table of rows x columns (or one per robot), at least 1 x 1");
		return;
	}
	if (startTimes.size() != 1 && startTimes.size() != (size_t)g.count)
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "a trajectory needs a start time, or one per robot");
		return;
	}
	if (!requireSize(channels.size(), numColumns, "channels"))
		return;
	if (!(rowDt > 0.f))
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "a trajectory's rows need a positive time step");
		return;
	}
	b4_Array<int> column(rb::kNumChannels * (size_t)std::max(numJoints, 1), -1);
	for (int k = 0; k < numColumns; ++k)
	{
		if (joints[(size_t)k] < 0 || joints[(size_t)k] >= numJoints || channels[(size_t)k] < 0 ||
			channels[(size_t)k] >= rb::kNumChannels)
		{
			b4_ReportError(B4_ERR_INVALID_ARG, "invalid joint or channel of a trajectory column");
			return;
		}
		column[(size_t)(rb::kNumChannels * joints[(size_t)k] + channels[(size_t)k])] = k;
	}
	g.table.setStream(m_stream);
	g.column.setStream(m_stream);
	g.starts.setStream(m_stream);
	::upload(g.table, table);
	::upload(g.column, column);
	b4_Array<float> zeroStarts((size_t)g.count, 0.f);
	::upload(g.starts, zeroStarts);
	if (startTimes.size() > 1)
		::upload(g.starts, startTimes);
	rb::Trajectory& t = m_trajectories[(size_t)group];
	t.table = g.table.getDeviceBuffer();
	t.column = g.column.getDeviceBuffer();
	t.startTimes = startTimes.size() > 1 ? g.starts.getDeviceBuffer() : nullptr;
	t.numRows = numRows;
	t.numColumns = numColumns;
	t.rowDt = rowDt;
	t.startTime = startTimes[0];
	t.loopStart = loopStart;
	t.copyStride = table.size() == one ? 0 : (int)one;
	for (int i = 0; i < g.count; ++i)
		m_robots[(size_t)(g.firstRobot + i)].trajectory = group;
	B4_CUDA_CHECK(cudaStreamSynchronize(m_stream));
	m_dirty = true;
}

void b4_GpuArticulationsCUDA::updateRobotTrajectory(int group, b4_Span<const int> copies,
													 b4_Span<const float> tables,
													 b4_Span<const float> startTimes)
{
	if (group < 0 || group >= (int)m_groups.size())
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "invalid robot group");
		return;
	}
	RobotGroup& g = *m_groups[(size_t)group];
	rb::Trajectory& t = m_trajectories[(size_t)group];
	if (m_robots[(size_t)g.firstRobot].trajectory != group || t.copyStride <= 0 || !t.startTimes)
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "update_robot_trajectory: the group plays no table per robot (with a start each)");
		return;
	}
	const size_t stride = (size_t)t.copyStride, n = copies.size();
	if (tables.size() != n * stride)
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "update_robot_trajectory: a table of the group's rows x columns per robot");
		return;
	}
	if (startTimes.size() != 1 && startTimes.size() != n)
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "update_robot_trajectory: a start time, or one per robot");
		return;
	}
	for (size_t k = 0; k < n; ++k)
	{
		const int c = copies[k];
		if (c < 0 || c >= g.count)
		{
			b4_ReportError(B4_ERR_INVALID_ARG, "update_robot_trajectory: no such robot in the group");
			return;
		}
		g.table.copyFromHostPointer(tables.data() + k * stride, stride, (size_t)c * stride, false);
		g.starts.copyFromHostPointer(&startTimes[startTimes.size() > 1 ? k : 0], 1, (size_t)c, false);
	}
	B4_CUDA_CHECK(cudaStreamSynchronize(m_stream));
}

void b4_GpuArticulationsCUDA::clearRobotTrajectory(int group)
{
	if (group < 0 || group >= (int)m_groups.size())
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "invalid robot group");
		return;
	}
	const RobotGroup& g = *m_groups[(size_t)group];
	for (int i = 0; i < g.count; ++i)
		m_robots[(size_t)(g.firstRobot + i)].trajectory = -1;
	m_dirty = true;
}

void b4_GpuArticulationsCUDA::setRobotTime(double time)
{
	m_time = time;
	const float t = (float)time;
	m_clock.copyFromHostPointer(&t, 1, 0, true);
}

int b4_GpuArticulationsCUDA::getRobotGroupSize(int group) const
{
	if (group < 0 || group >= (int)m_groups.size())
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "invalid robot group");
		return -1;
	}
	return m_groups[(size_t)group]->count;
}

int b4_GpuArticulationsCUDA::getRobotGroupModel(int group) const
{
	if (group < 0 || group >= (int)m_groups.size())
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "invalid robot group");
		return -1;
	}
	return m_groups[(size_t)group]->model;
}

int b4_GpuArticulationsCUDA::getRobotGroupFirstInstance(int group) const
{
	if (group < 0 || group >= (int)m_groups.size())
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "invalid robot group");
		return -1;
	}
	return m_groups[(size_t)group]->firstInstance;
}

float* b4_GpuArticulationsCUDA::getRobotArray(int group, int array, int* perRobot) const
{
	if (group < 0 || group >= (int)m_groups.size())
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "invalid robot group");
		return nullptr;
	}
	if (array < 0 || array >= kNumRobotArrays)
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "invalid robot array");
		return nullptr;
	}
	if (perRobot)
		*perRobot = m_groups[(size_t)group]->perRobot[array];
	return m_groups[(size_t)group]->arrays[array].getDeviceBuffer();
}

void b4_GpuArticulationsCUDA::getRobotModelInfo(int model, int* numBodies, int* numLinks, int* numDofs,
												 bool* floating) const
{
	if (model < 0 || model >= (int)m_models.size())
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "invalid robot model");
		return;
	}
	const rb::Model& m = m_models[(size_t)model];
	*numBodies = m.numBodies;
	*numLinks = m.numLinks;
	*numDofs = m.numDofs;
	*floating = m.floating != 0;
}

int b4_GpuArticulationsCUDA::getRobotModelPositions(int model) const
{
	if (model < 0 || model >= (int)m_models.size())
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "invalid robot model");
		return -1;
	}
	return m_models[(size_t)model].numPositions;
}

rb::Tables b4_GpuArticulationsCUDA::robotTables() const
{
	rb::Tables t;
	t.robots = m_robotsGpu.getDeviceBuffer();
	t.numRobots = (int)m_robots.size();
	t.maxBodies = m_maxBodies;
	t.models = m_modelsGpu.getDeviceBuffer();
	t.bodies = m_robotBodiesGpu.getDeviceBuffer();
	t.links = m_robotLinksGpu.getDeviceBuffer();
	t.loops = m_robotLoopsGpu.getDeviceBuffer();
	t.pool = m_robotPoolGpu.getDeviceBuffer();
	t.trajectories = m_trajectoriesGpu.getDeviceBuffer();
	t.clock = m_clock.getDeviceBuffer();
	t.splitPush = m_splitPush ? 1 : 0;
	return t;
}

void b4_GpuArticulationsCUDA::runRobots(int flags, float h, const float gravity[3], cudaStream_t stream,
										 float offset)
{
	if (m_robots.empty())
		return;
	rb::step(robotTables(), flags, h, make_float3(gravity[0], gravity[1], gravity[2]), offset, stream);
}

void b4_GpuArticulationsCUDA::computeRobotDynamics(float h, const float gravity[3])
{
	runRobots(rb::KINEMATICS | rb::DYNAMICS | rb::RESPONSE | rb::AXES | rb::LINKS, h, gravity, m_stream);
	B4_CUDA_CHECK(cudaStreamSynchronize(m_stream));
}

void b4_GpuArticulationsCUDA::robotResponse(int instance, int link, const float direction[3], const float point[3],
											 bool twist, float* out)
{
	if (instance < 0 || instance >= (int)m_instances.size() || m_instances[(size_t)instance].robot < 0)
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "not a robot with built-in dynamics");
		return;
	}
	const Type& type = m_types[(size_t)m_instances[(size_t)instance].type];
	if (link < 0 || link >= type.numLinks)
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "invalid link");
		return;
	}
	float* device = grow(m_responseOut, type.numDofs);
	testResponse(tables(), instance, link, twist, make_float3(direction[0], direction[1], direction[2]),
				 make_float3(point[0], point[1], point[2]), device, m_stream);
	m_responseOut.copyToHostPointer(out, type.numDofs, 0, true);
}

void b4_GpuArticulationsCUDA::solveRobotIk(int group, b4_Span<const int> copies, int numTargets,
											b4_Span<const rb::IkTarget> targets, const float* seeds,
											const float* references, const float* lower, const float* upper,
											const rb::IkSettings& settings, bool writeTargets, float* q,
											float* results)
{
	if (group < 0 || group >= (int)m_groups.size())
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "invalid robot group");
		return;
	}
	if (m_dirty)
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "solve_robot_ik needs the robots on the device: finalize and sync (or step) first");
		return;
	}
	const RobotGroup& g = *m_groups[(size_t)group];
	const rb::Model& m = m_models[(size_t)g.model];
	if (m.numPositions != rb::positionFloats(m.numBodies, m.floating != 0))
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "solve_robot_ik: robots with ball joints are not supported");
		return;
	}
	const int numProblems = (int)copies.size();
	const int numJoints = m.numBodies - 1;
	if (numTargets < 1)
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "inverse kinematics needs at least one target");
		return;
	}
	if (!requireSize(targets.size(), (size_t)numProblems * numTargets, "targets"))
		return;
	if (numProblems == 0)
		return;
	b4_Array<int> robots((size_t)numProblems);
	b4_Array<rb::IkTarget> local;
	local.append(targets.data(), targets.size());
	for (int p = 0; p < numProblems; ++p)
	{
		if (copies[(size_t)p] < 0 || copies[(size_t)p] >= g.count)
		{
			b4_ReportError(B4_ERR_INVALID_ARG, "invalid copy");
			return;
		}
		robots[(size_t)p] = g.firstRobot + copies[(size_t)p];
		const b4_cuFloat4& origin = m_instances[(size_t)m_robots[(size_t)robots[(size_t)p]].instance].origin;
		int rows = 0;
		for (int k = 0; k < numTargets; ++k)
		{
			rb::IkTarget& t = local[(size_t)p * numTargets + (size_t)k];
			if (t.link < 0 || t.link >= m.numLinks)
			{
				b4_ReportError(B4_ERR_INVALID_ARG, "invalid target link");
				return;
			}
			t.position.x -= origin.x;
			t.position.y -= origin.y;
			t.position.z -= origin.z;
			rows += t.orientation ? 6 : 3;
		}
		if (rows > rb::kIkMaxRows)
		{
			b4_ReportErrorf(B4_ERR_INVALID_ARG, "at most %d rows (3 per target, 6 with its orientation)", rb::kIkMaxRows);
			return;
		}
	}
	::upload(m_ikRobots, robots);
	::upload(m_ikTargets, local);
	//	the per-joint inputs, one after the other
	const size_t perArray = (size_t)numProblems * numJoints;
	const float* inputs[4] = {seeds, references, lower, upper};
	b4_Array<float> packed;
	size_t offsets[4];
	for (int a = 0; a < 4; ++a)
	{
		offsets[a] = packed.size();
		if (inputs[a])
			packed.append(inputs[a], perArray);
	}
	::upload(m_ikInputs, packed);
	const float* in = m_ikInputs.getDeviceBuffer();
	float* out = grow(m_ikOutputs, perArray + 4 * (size_t)numProblems);
	const int stride = rb::ikScratchFloats(m.numBodies, numJoints, 6 * numTargets);
	rb::IkBatch batch;
	batch.numProblems = numProblems;
	batch.numTargets = numTargets;
	batch.numJoints = numJoints;
	batch.numBodies = m.numBodies;
	batch.robots = m_ikRobots.getDeviceBuffer();
	batch.targets = m_ikTargets.getDeviceBuffer();
	batch.seeds = seeds ? in + offsets[0] : nullptr;
	batch.references = references ? in + offsets[1] : nullptr;
	batch.lower = lower ? in + offsets[2] : nullptr;
	batch.upper = upper ? in + offsets[3] : nullptr;
	batch.q = out;
	batch.results = out + perArray;
	batch.scratch = grow(m_ikScratch, (size_t)numProblems * stride);
	batch.writeTargets = writeTargets ? 1 : 0;
	rb::solveIk(robotTables(), batch, settings, m_stream);
	B4_CUDA_CHECK(cudaGetLastError());
	if (q)
		m_ikOutputs.copyToHostPointer(q, perArray, 0, true);
	if (results)
		m_ikOutputs.copyToHostPointer(results, 4 * (size_t)numProblems, perArray, true);
}

Tables b4_GpuArticulationsCUDA::tables() const
{
	Tables t;
	//	(its padding too: the tables are kernel parameters, and a step's CUDA graph is the same from one step to the
	//	next only if their bytes are)
	memset(&t, 0, sizeof(t));
	t.types = m_typesGpu.getDeviceBuffer();
	t.pool = m_poolGpu.getDeviceBuffer();
	t.instances = m_instancesGpu.getDeviceBuffer();
	t.numInstances = (int)m_instances.size();
	t.bodyLinks = m_bodyLinksGpu.getDeviceBuffer();
	t.numBodies = m_numBodies;
	t.proxies = m_proxiesGpu.getDeviceBuffer();
	t.numProxies = (int)m_proxies.size();
	t.maxDofs = (m_maxDofs + 3) & ~3;
	t.maxDepth = m_maxDepth;
	t.maxFactor = 0;
	for (const Type& type : m_types)
		t.maxFactor = std::max(t.maxFactor, type.factorSize);
	t.factorsT = m_factorsT.size() ? const_cast<float*>(m_factorsT.getDeviceBuffer()) : nullptr;
	t.axesT = t.factorsT && m_axesT.size() ? m_axesT.getDeviceBuffer() : nullptr;
	t.maxLimits = 0;
	for (const Type& type : m_types)
		t.maxLimits = std::max(t.maxLimits, type.numLimits);
	t.limitRowsOn = m_limitRowsOn && t.maxLimits > 0 && m_limitRows.size() ? 1 : 0;
	t.limitRowFloats = limitRowFloats();
	t.limitGap = m_limitGap;
	t.limitErp = m_limitErp;
	t.fpool = m_fpoolGpu.size() ? m_fpoolGpu.getDeviceBuffer() : nullptr;
	t.limitRows = t.limitRowsOn ? m_limitRows.getDeviceBuffer() : nullptr;
	t.limitCounts = t.limitRowsOn ? m_limitCounts.getDeviceBuffer() : nullptr;
	t.selfFriction = m_selfCollisionFriction;
	t.coupled = m_coupled.size() && m_coupled.size() >= m_instances.size() ? m_coupled.getDeviceBuffer() : nullptr;
	t.fusedPushes = t.coupled && m_colouring != COLOURING_CELLS ? m_fusedPushes : 0;
	t.factorRows = t.fusedPushes > 0 && t.factorsT && m_factorRows ? 1 : 0;
	//	(the rows hold the longest chain of the robots, a multiple of 4: a fraction of kMaxChain's memory for most
	//	robots; longer than kMaxChain for deep robots, whose solve takes the global-rows path)
	t.chainStride = (std::max(m_maxChain, 1) + 3) & ~3;
	t.rowScratch = m_rowScratchWarps > 0 ? m_rowScratch.getDeviceBuffer() : nullptr;
	t.rowScratchWarps = m_rowScratchWarps;
	t.rowScratchFloats = m_rowScratchFloats;
	t.responseScratch = m_responseScratchFloats > 0 ? m_responseScratch.getDeviceBuffer() : nullptr;
	t.responseScratchFloats = m_responseScratchFloats;
	t.rowStride = kRows * (t.chainStride + t.maxDofs);
	t.robot = robotTables();
	t.pick = m_pick;
	t.colours = m_colouring == COLOURING_DYNAMIC && m_colours.size() >= m_instances.size() ? m_colours.getDeviceBuffer()
																						   : nullptr;
	return t;
}

void b4_GpuArticulationsCUDA::setRobotPick(int group, int copy, int link, const float local[3], const float target[3],
											 float maxForce, float hertz, float dampingRatio)
{
	if (group < 0 || group >= (int)m_groups.size() || copy < 0 || copy >= m_groups[(size_t)group]->count)
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "invalid robot");
		return;
	}
	const RobotGroup& g = *m_groups[(size_t)group];
	if (link < 0 || link >= m_models[(size_t)g.model].numLinks)
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "invalid link");
		return;
	}
	const int instance = m_robots[g.firstRobot + copy].instance;
	if (instance != m_pick.instance || link != m_pick.link)
	{
		//	a new grab: no impulses yet
		m_pickImpulse.setStream(m_stream);
		m_pickImpulse.resizeAndZeroAsync(3);
	}
	m_pick.instance = instance;
	m_pick.link = link;
	m_pick.local = b4_cuMakeFloat4(local[0], local[1], local[2], 0.f);
	for (int k = 0; k < 3; ++k)
		m_pickTarget[k] = target[k];
	m_pickMaxForce = maxForce;
	m_pickHertz = hertz;
	m_pickDampingRatio = dampingRatio;
}

void b4_GpuArticulationsCUDA::clearRobotPick() { m_pick.instance = -1; }

void b4_GpuArticulationsCUDA::preparePick(const pgs::Params& params, cudaStream_t stream)
{
	if (m_pick.instance < 0)
		return;
	//	the target in the robot's frame, the push passes' softness for the sub-step,
	//	and the rows at the link's pose
	const b4_cuFloat4 origin = m_instances[m_pick.instance].origin;
	m_pick.target = b4_cuMakeFloat4(m_pickTarget[0] - origin.x, m_pickTarget[1] - origin.y, m_pickTarget[2] - origin.z,
									 0.f);
	const float omega = 2.f * 3.14159265f * m_pickHertz;
	const float a1 = 2.f * m_pickDampingRatio + params.h * omega;
	const float a2 = params.h * omega * a1;
	const float a3 = 1.f / (1.f + a2);
	m_pick.biasRate = omega / a1;
	m_pick.massScale = a2 * a3;
	m_pick.impulseScale = a3;
	m_pick.maxImpulse = m_pickMaxForce * params.h;
	const Tables t0 = tables();
	m_pickRows.setStream(stream);
	m_pick.rows = grow(m_pickRows, b4_cuda::articulation::pickRowFloats(t0.chainStride, t0.maxDofs, t0.maxDepth));
	if (m_pickImpulse.size() != 3)
	{
		m_pickImpulse.setStream(stream);
		m_pickImpulse.resizeAndZeroAsync(3);
	}
	m_pick.impulse = m_pickImpulse.getDeviceBuffer();
	b4_cuda::articulation::pickRows(tables(), stream);
}

void b4_GpuArticulationsCUDA::upload(int numBodies, int skipBody, const b4_RigidBodyData* bodies)
{
	m_skipBody = skipBody;
	if (!m_dirty && numBodies == m_numBodies)
		return;
	m_numBodies = numBodies;
	++m_version;
	int dynamic = 0;
	for (int i = 0; i < numBodies; ++i)
		if (bodies[i].m_invMass != 0.f)
			++dynamic;
	m_onlyLinksAreDynamic = dynamic == (int)m_proxies.size();
	for (const Proxy& p : m_proxies)
		if (p.body >= numBodies)
		{
			b4_ReportErrorf(B4_ERR_INVALID_ARG, "robot link body %d does not exist", p.body);
			return;
		}
	::upload(m_typesGpu, m_types);
	::upload(m_poolGpu, m_pool);
	if (!m_fpool.empty())
		::upload(m_fpoolGpu, m_fpool);
	{
		//	(the limit rows: each instance's room for its type's limits, Tables::limitRows)
		int maxLimits = 0;
		for (const Type& type : m_types)
			maxLimits = std::max(maxLimits, type.numLimits);
		const int rowFloats = limitRowFloats();
		const size_t floats = m_limitRowsOn && maxLimits ? (size_t)m_instances.size() * maxLimits * rowFloats : 0;
		if (floats != m_limitRows.size())
		{
			m_limitRows.resize(floats);
			if (floats)
				m_limitRows.fillZeroAsync(floats);  // (a row not built yet has no effect: its effective mass 0)
		}
		const size_t counts = floats ? m_instances.size() : 0;
		if (counts != m_limitCounts.size())
		{
			m_limitCounts.resize(counts);
			if (counts)
				m_limitCounts.fillZeroAsync(counts);
		}
	}
	::upload(m_instancesGpu, m_instances);
	{
		//	(room for the external robots' factors, a robot after another: Tables::factorsT; B4_FACTORS_T=0: none)
		static const bool transpose = !(getenv("B4_FACTORS_T") && atoi(getenv("B4_FACTORS_T")) == 0);
		bool external = false;
		for (const Instance& r : m_instances)
			external = external || (r.robot < 0 && r.factor);
		int maxFactor = 0;
		for (const Type& type : m_types)
			maxFactor = std::max(maxFactor, type.factorSize);
		m_factorsT.resize(transpose && external ? (size_t)m_instances.size() * maxFactor : 0);
		//	(and their axes: Tables::axesT, 6 maxDofs floats a robot)
		m_axesT.resize(transpose && external ? (size_t)m_instances.size() * 6 * ((m_maxDofs + 3) & ~3) : 0);
	}
	m_coupled.resize(m_instances.size());  // Tables::coupled
	::upload(m_proxiesGpu, m_proxies);
	b4_Array<b4_cuInt2> bodyLinks((size_t)numBodies);
	for (b4_cuInt2& b : bodyLinks)
		b.x = b.y = -1;
	for (const Proxy& p : m_proxies)
	{
		bodyLinks[(size_t)p.body].x = p.instance;
		bodyLinks[(size_t)p.body].y = p.link;
	}
	::upload(m_bodyLinksGpu, bodyLinks);
	b4_Array<int> dofOffsets(m_instances.size() + 1);
	int totalDofs = 0;
	for (size_t i = 0; i < m_instances.size(); ++i)
	{
		dofOffsets[i] = totalDofs;
		totalDofs += m_types[(size_t)m_instances[i].type].numDofs;
	}
	dofOffsets[m_instances.size()] = totalDofs;
	m_totalDofs = totalDofs;
	::upload(m_dofOffsetsGpu, dofOffsets);
	::upload(m_modelsGpu, m_models);
	::upload(m_robotBodiesGpu, m_robotBodies);
	::upload(m_robotLinksGpu, m_robotLinks);
	::upload(m_robotLoopsGpu, m_robotLoops);
	::upload(m_robotPoolGpu, m_robotPool);
	::upload(m_robotsGpu, m_robots);
	::upload(m_trajectoriesGpu, m_trajectories);
	b4_Array<int> worlds((size_t)numBodies, -1);
	for (int b = 0; b < numBodies && b < (int)m_bodyWorlds.size(); ++b)
		worlds[(size_t)b] = m_bodyWorlds[(size_t)b];
	::upload(m_bodyWorldsGpu, worlds);
	if (m_haveFilters)
	{
		//	(bodies without a filter collide with all)
		b4_Array<b4_cuInt2> filters((size_t)numBodies, b4_cuInt2{-1, -1});
		for (int b = 0; b < numBodies && b < (int)m_bodyFilters.size(); ++b)
			filters[(size_t)b] = m_bodyFilters[(size_t)b];
		::upload(m_bodyFiltersGpu, filters);
	}
	grow(m_rangeStart, m_instances.size());
	grow(m_rangeEnd, m_instances.size());
	//	Robots deeper than kMaxChain: the responses' outward paths do not fit a thread's stack (Tables::rowScratch,
	//	responseScratch). A path is maxDepth + 1 spatial vectors; each robot one for its coupling rows and one per
	//	loop row; prepareRows a buffer of kRows (7 B + 8) floats (or an external robot's) per warp, for at most
	//	kRowScratchWarps warps (fewer for very large robots, within kRowScratchBytes).
	m_rowScratchWarps = 0;
	m_rowScratchFloats = 0;
	m_responseScratchFloats = 0;
	if (m_maxDepth > kMaxChain)
	{
		const int kRowScratchWarps = 1024;
		const size_t kRowScratchBytes = (size_t)256 << 20;
		int maxLoopRows = 0;
		for (const rb::Model& m : m_models)
			maxLoopRows = std::max(maxLoopRows, m.numLoopRows);
		m_responseScratchFloats = (maxLoopRows + 1) * b4_cuda::articulation::responsePathFloats(m_maxDepth);
		grow(m_responseScratch, std::max<size_t>(1, m_robots.size()) * (size_t)m_responseScratchFloats);
		int maxFactor = 0;
		for (const Type& type : m_types)
			maxFactor = std::max(maxFactor, type.factorSize);
		m_rowScratchFloats = std::max(kRows * (7 * m_maxBodies + 8), kRows * 8 + maxFactor + kRows * ((m_maxDofs + 3) & ~3));
		const size_t fit = kRowScratchBytes / ((size_t)m_rowScratchFloats * sizeof(float));
		m_rowScratchWarps = (int)std::max<size_t>(4, std::min<size_t>(kRowScratchWarps, fit)) & ~3;
		grow(m_rowScratch, (size_t)m_rowScratchWarps * m_rowScratchFloats);
	}
	B4_CUDA_CHECK(cudaStreamSynchronize(m_stream));
	m_dirty = false;
}

bool b4_GpuArticulationsCUDA::filtersPairs() const
{
	return m_skipBody >= 0 && (m_haveWorlds || m_haveFilters || !m_proxies.empty());
}

bool b4_GpuArticulationsCUDA::needsPairFilter() const
{
	//	links of one robot that could collide
	b4_Array<int> links(m_instances.size(), 0);
	for (const Proxy& p : m_proxies)
		if (++links[(size_t)p.instance] > 1)
			return true;
	if (m_haveFilters)
		return true;
	//	bodies in different worlds
	int world = -1;
	for (int w : m_bodyWorlds)
	{
		if (w < 0)
			continue;
		if (world >= 0 && w != world)
			return true;
		world = w;
	}
	return false;
}

void b4_GpuArticulationsCUDA::filterPairs(b4_cuInt4* pairs, int numPairs, const int* gNumPairs, cudaStream_t stream)
{
	if (!filtersPairs() || numPairs <= 0)
		return;
	Tables t = tables();
	if (m_proxies.empty())
		t.bodyLinks = nullptr;
	b4_cuda::articulation::filterPairs(numPairs, pairs, gNumPairs,
										m_haveWorlds ? m_bodyWorldsGpu.getDeviceBuffer() : nullptr,
										m_haveFilters ? m_bodyFiltersGpu.getDeviceBuffer() : nullptr, t, m_selfCollision,
										m_skipBody, stream);
}

void b4_GpuArticulationsCUDA::syncProxies(b4_RigidBodyData* bodies, cudaStream_t stream)
{
	//	the built-in robots' link poses from their positions
	const float none[3] = {0.f, 0.f, 0.f};
	runRobots(rb::KINEMATICS | rb::AXES | rb::LINKS, 0.f, none, stream);
	b4_cuda::articulation::syncProxies(tables(), reinterpret_cast<b4_cuRigidBodyData*>(bodies), stream);
}

void b4_GpuArticulationsCUDA::beginPrimalStep(float dt, const float gravity[3], cudaStream_t stream)
{
	call(BEGIN_STEP, 0);
	call(PREDICT, 0);
	if (!m_robots.empty())
		runRobots(rb::KINEMATICS | rb::DYNAMICS | rb::APPLY_QDD | rb::RESPONSE | rb::AXES, dt, gravity, stream);
}

void b4_GpuArticulationsCUDA::finishPrimalStep(float dt, const float gravity[3], b4_RigidBodyData* bodies,
												cudaStream_t stream)
{
	call(ADVANCE, 0);
	if (!m_robots.empty())
	{
		if (m_haveLoops)
		{
			runRobots(rb::INTEGRATE | rb::KINEMATICS | rb::LINKS, dt, gravity, stream);
			b4_cuda::articulation::loopPositions(tables(), stream);
			runRobots(rb::KINEMATICS | rb::AXES | rb::LINKS, dt, gravity, stream);
		}
		else
			runRobots(rb::INTEGRATE | rb::KINEMATICS | rb::AXES | rb::LINKS, dt, gravity, stream);
		rb::advanceClock(m_clock.getDeviceBuffer(), dt, stream);
	}
	m_time += dt;
	b4_cuda::articulation::syncProxiesWithVelocities(tables(), reinterpret_cast<b4_cuRigidBodyData*>(bodies), stream);
	call(END_SUBSTEP, 0);
	call(END_STEP, 0);
}

void b4_GpuArticulationsCUDA::call(int event, int substep)
{
	if (m_callback)
		m_callback(event, substep);
}

namespace
{
void gravityOf(const pgs::Params& p, float g[3])
{
	g[0] = p.gravity.x;
	g[1] = p.gravity.y;
	g[2] = p.gravity.z;
}
}  // namespace

void b4_GpuArticulationsCUDA::beginStep(const pgs::Params& params, cudaStream_t stream)
{
	m_splitPush = params.splitPush != 0;
	call(BEGIN_STEP, 0);
	//	The articulated body algorithm at the step's start: the responses (and
	//	axes) for the contact rows, and the first sub-step's velocities, which
	//	nothing reads before PREDICT(0).
	float g[3];
	gravityOf(params, g);
	runRobots(rb::KINEMATICS | rb::DYNAMICS | rb::APPLY_QDD | rb::RESPONSE | rb::AXES, params.h, g, stream);
	preparePick(params, stream);
	//	(the coupling constraints' and the loop closures' rows, from the responses)
	if (m_haveCouplings)
		b4_cuda::articulation::couplingRows(tables(), stream);
	if (m_haveLoops)
		b4_cuda::articulation::loopRows(tables(), stream);
}

void b4_GpuArticulationsCUDA::prepareContacts(int numContacts, const int* gNumContacts,
											   pgs::ContactConstraint* constraints, const b4_RigidBodyData* bodies,
											   pgs::BodyMass* masses, cudaStream_t stream, const b4_cuContact4Data* contacts)
{
	const Tables t = tables();
	m_numContacts = 0;
	//	(no robot shares a manifold with anything that moves until buildManifolds finds one: Tables::coupled)
	if (t.coupled)
		m_coupled.fillZeroAsync(t.numInstances);
	//	(the factors and axes transposed once a step, contacts or not: the joint limit rows, prepareRows, the passes in
	//	factor coordinates and endStep's link velocities read them; the limit rows come after buildManifolds, which
	//	says which robots are in factor coordinates)
	const bool transposed = t.factorsT != nullptr;
	if (transposed)
		transposeFactors(t, stream);
	if (numContacts > 0 && t.numInstances > 0)
	{
		//	No counts come to the host: the launches are sized by numContacts (the
		//	manifolds and the sort, with sentinel keys; with gNumContacts a capacity)
		//	and by the sides' capacity, and the kernels read the totals on the device. The capacity follows the
		//	totals, read back without waiting (a step late), with room to grow; a
		//	manifold beyond it is left to the rigid passes for that step.
		const int n = numContacts;
		pollTotals();
		long long* counts = grow(m_counts, n);
		long long* scanned = grow(m_scanned, n);
		classify(n, gNumContacts, constraints, t, counts, stream);
		size_t bytes = inclusiveSum(nullptr, 0, counts, scanned, n, stream);
		inclusiveSum(grow(m_temp, bytes), bytes, counts, scanned, n, stream);
		//	the totals at a fixed address, for a captured sub-step loop
		long long* total = grow(m_total, 1);
		B4_CUDA_CHECK(cudaMemcpyAsync(total, scanned + n - 1, sizeof(long long), cudaMemcpyDeviceToDevice, stream));
		if (m_firstTotals.needed())
		{
			//	(for the first capacity)
			long long first = 0;
			B4_CUDA_CHECK(cudaMemcpyAsync(&first, total, sizeof(long long), cudaMemcpyDeviceToHost, stream));
			B4_CUDA_CHECK(cudaStreamSynchronize(stream));
			++b4_HostSyncsRef();
			m_lastSides = (int)(first >> 32);
			m_lastManifolds = (int)(first & 0xffffffffLL);
			m_firstTotals.read(first);
		}
		//	(half again the last count, read a step late: the rows are most of the robots' memory in a large world)
		m_sideCapacity = std::max(m_sideCapacity, m_lastSides + m_lastSides / 2 + 1024);
		const int sideCapacity = m_sideCapacity;
		Manifold* manifolds = grow(m_manifolds, n);
		Side* sides = grow(m_sides, sideCapacity);
		unsigned int* keys[2] = {grow(m_keys[0], n), grow(m_keys[1], n)};
		unsigned int* values[2] = {grow(m_values[0], n), grow(m_values[1], n)};
		int* overflow = grow(m_overflow, 1);
		m_overflow.fillZeroAsync(1);
		buildManifolds(n, constraints, t, counts, scanned, sideCapacity, manifolds, sides, keys[0], values[0], overflow,
					   stream);
		//	the robots' manifolds by owner, the others (key numInstances) last
		int endBit = 1;
		while (endBit < 32 && (1u << endBit) <= (unsigned)t.numInstances)
			++endBit;
		if (m_canonicalOrder && contacts && endBit + kCanonicalShift <= 32)
		{
			//	within each robot in a canonical order: stably by the other side (body, child shape), then by
			//	(owner, own link, own child shape); the batching's order no longer shows
			unsigned int* other = grow(m_canon[0], n);
			unsigned int* composite = grow(m_canon[1], n);
			unsigned int* iota = grow(m_canon[2], n);
			unsigned int* order = grow(m_canon[3], n);
			unsigned int* scratch = grow(m_canon[4], n);
			canonicalKeys(n, constraints, contacts, manifolds, sides, t, keys[0], values[0], other, composite, iota, stream);
			bytes = sortPairs(nullptr, 0, other, scratch, iota, order, n, 32, stream);
			sortPairs(grow(m_temp, bytes), bytes, other, scratch, iota, order, n, 32, stream);
			gatherCanonical(n, order, composite, values[0], keys[0], scratch, stream);
			const int compositeBits = endBit + kCanonicalShift;
			bytes = sortPairs(nullptr, 0, keys[0], keys[1], scratch, values[1], n, compositeBits, stream);
			sortPairs(grow(m_temp, bytes), bytes, keys[0], keys[1], scratch, values[1], n, compositeBits, stream);
			ownersOfComposite(n, keys[1], stream);
		}
		else
		{
			bytes = sortPairs(nullptr, 0, keys[0], keys[1], values[0], values[1], n, endBit, stream);
			sortPairs(grow(m_temp, bytes), bytes, keys[0], keys[1], values[0], values[1], n, endBit, stream);
		}
		m_rangeStart.fillZeroAsync(t.numInstances);
		m_rangeEnd.fillZeroAsync(t.numInstances);
		findRanges(n, t.numInstances, keys[1], m_rangeStart.getDeviceBuffer(), m_rangeEnd.getDeviceBuffer(), stream);
		float* rows = grow(m_rows, (size_t)sideCapacity * t.rowStride);
		int* sideDofs = grow(m_sideDofs, (size_t)sideCapacity * t.chainStride);
		prepareRows(sideCapacity, total, sides, constraints, cu(bodies), t, rows, sideDofs, stream, transposed);
		assemble(n, total, manifolds, sides, constraints, masses, t, rows, stream);
		buildRecords(n, keys[1], values[1], manifolds, sides, constraints, t, grow(m_records, n), stream);
		//	the totals, for the next step's capacity and the statistics
		using AsyncCounts = b4_AsyncCountsCUDA<Totals>;
		m_cellsPrepared = false;
		if (m_colouring == COLOURING_CELLS && m_cells && m_cellSize > 0.f)
		{
			//	the robots' manifolds (the first *total of the records, at most one per side) into the
			//	solver grid's cells and batches, as the rigid contacts
			b4_SolverCUDA& batcher = m_cells->batcher;
			//	(a power of two: the scheduler's buffers and launches change only when it doubles, not with
			//	every growth of the sides' capacity - each change makes a new executable step graph)
			int capacity = 1024;
			while (capacity < sideCapacity)
				capacity *= 2;
			const int sortSize = B4_NEXTMULTIPLEOF(capacity, 512);
			batcher.m_sortDataBuffer->resize(sortSize);
			m_cells->records.resize(capacity);
			const int* count = (const int*)total;  // (the manifolds: the low half)
			cellRecords(sortSize, count, m_records.getDeviceBuffer(), constraints, masses, cu(bodies), t.numInstances,
						1.f / m_cellSize, m_grid, reinterpret_cast<b4_cuContact4Data*>(m_cells->records.getDeviceBuffer()),
						reinterpret_cast<b4_cuInt2*>(batcher.m_sortDataBuffer->getDeviceBuffer()), stream);
			batcher.sortAndBatch(&m_cells->records, capacity, -1, count, capacity);
			m_cellsPrepared = true;
		}
		if (m_colouring == COLOURING_DYNAMIC)
		{
			//	this step's colours, from the records
			const int numInstances = t.numInstances;
			grow(m_claims, (size_t)numInstances + m_numBodies);
			grow(m_used, (size_t)numInstances + m_numBodies);
			grow(m_colours, numInstances);
			grow(m_serial, numInstances);
			int* stats = grow(m_colourStats, kColourStats);
			const Tables coloured = tables();
			colourRobots(coloured, m_records.getDeviceBuffer(), m_rangeStart.getDeviceBuffer(),
						 m_rangeEnd.getDeviceBuffer(), constraints, masses, m_colourPasses, m_claims.getDeviceBuffer(),
						 m_used.getDeviceBuffer(), m_colours.getDeviceBuffer(), m_serial.getDeviceBuffer(), stats,
						 stream);
			m_totals.issue(stream, {AsyncCounts::field(offsetof(Totals, total), (const long long*)total),
									AsyncCounts::field(offsetof(Totals, overflow), (const int*)overflow),
									AsyncCounts::field(offsetof(Totals, colours), (const int*)stats),
									AsyncCounts::field(offsetof(Totals, serial), (const int*)stats + 1)});
		}
		else
		{
			m_totals.issue(stream, {AsyncCounts::field(offsetof(Totals, total), (const long long*)total),
									AsyncCounts::field(offsetof(Totals, overflow), (const int*)overflow)});
		}
		m_numContacts = n;
		m_usedSideCapacity = sideCapacity;
	}
	else if (solvesWithoutContacts() && t.numInstances > 0)
	{
		//	(no manifolds to solve, but the pick or coupling constraints: empty ranges)
		grow(m_rangeStart, t.numInstances);
		grow(m_rangeEnd, t.numInstances);
		m_rangeStart.fillZeroAsync(t.numInstances);
		m_rangeEnd.fillZeroAsync(t.numInstances);
		m_cellsPrepared = false;
		if (m_colouring == COLOURING_DYNAMIC)
		{
			//	(all in colour 0, none serial)
			grow(m_colours, t.numInstances);
			grow(m_serial, t.numInstances);
			grow(m_colourStats, kColourStats);
			m_colours.fillZeroAsync(t.numInstances);
			m_colourStats.fillZeroAsync(kColourStats);
		}
	}
	if (t.limitRowsOn)
		limitRows(t, stream);
	//	after the rigid contacts are prepared, which use the proxies' masses
	freezeProxies(t, masses, stream);
	m_stepConstraints = constraints;
	m_stepBodies = bodies;
	m_stepMasses = masses;
}

bool b4_GpuArticulationsCUDA::capturable() const
{
	//	(an external engine runs its kernels from host callbacks, which can be
	//	recorded only if it says so)
	return !m_callback || m_callbackCapturable;
}

unsigned long long b4_GpuArticulationsCUDA::captureKey() const
{
	unsigned long long h = 1469598103934665603ULL;
	const auto mix = [&h](unsigned long long v) {
		h ^= v;
		h *= 1099511628211ULL;
	};
	for (const void* ptr :
		 {(const void*)m_typesGpu.getDeviceBuffer(), (const void*)m_poolGpu.getDeviceBuffer(),
		  (const void*)m_instancesGpu.getDeviceBuffer(), (const void*)m_proxiesGpu.getDeviceBuffer(),
		  (const void*)m_bodyLinksGpu.getDeviceBuffer(), (const void*)m_modelsGpu.getDeviceBuffer(),
		  (const void*)m_robotBodiesGpu.getDeviceBuffer(), (const void*)m_robotLinksGpu.getDeviceBuffer(),
		  (const void*)m_robotLoopsGpu.getDeviceBuffer(),
		  (const void*)m_robotPoolGpu.getDeviceBuffer(), (const void*)m_robotsGpu.getDeviceBuffer(),
		  (const void*)m_trajectoriesGpu.getDeviceBuffer(), (const void*)m_clock.getDeviceBuffer(),
		  (const void*)m_total.getDeviceBuffer(), (const void*)m_manifolds.getDeviceBuffer(),
		  (const void*)m_sides.getDeviceBuffer(), (const void*)m_rows.getDeviceBuffer(),
		  (const void*)m_sideDofs.getDeviceBuffer(), (const void*)m_records.getDeviceBuffer(),
		  (const void*)m_rangeStart.getDeviceBuffer(), (const void*)m_rangeEnd.getDeviceBuffer(),
		  (const void*)m_stepConstraints, (const void*)m_stepBodies, (const void*)m_stepMasses,
		  (const void*)m_colours.getDeviceBuffer(), (const void*)m_serial.getDeviceBuffer(),
		  (const void*)m_colourStats.getDeviceBuffer()})
		mix((uintptr_t)ptr);
	if (m_cells)
	{
		const b4_SolverCUDA& b = m_cells->batcher;
		for (const void* ptr : {(const void*)b.m_contactBuffer2->getDeviceBuffer(),
								(const void*)b.m_numConstraints->getDeviceBuffer(),
								(const void*)b.m_offsets->getDeviceBuffer(), (const void*)b.m_batchSizes.getDeviceBuffer(),
								(const void*)b.m_sortDataBuffer->getDeviceBuffer(),
								(const void*)m_cells->records.getDeviceBuffer()})
			mix((uintptr_t)ptr);
		mix((unsigned)b.m_gridDimensions.x | (unsigned)b.m_gridDimensions.y << 10 |
			(unsigned long long)b.m_gridDimensions.z << 20);
	}
	for (int v : {(int)m_instances.size(), (int)m_proxies.size(), (int)m_robots.size(), m_numBodies, m_maxDofs,
				  m_onlyLinksAreDynamic ? 1 : 0,
				  m_maxBodies, m_numColours, m_responseEverySubstep ? 1 : 0, m_usedSideCapacity,
				  m_colouring, m_cellsPrepared ? 1 : 0, m_colourPasses, (int)m_callbackVersion,
				  (int)m_manifolds.capacity(), m_numContacts > 0 ? 1 : 0, m_haveCouplings ? 1 : 0, m_fusedPushes,
				  m_factorRows ? 1 : 0})
		mix((unsigned)v);
	mix((uintptr_t)m_coupled.getDeviceBuffer());
	//	(a graph of the sub-steps bakes the pick in)
	const unsigned char* pick = reinterpret_cast<const unsigned char*>(&m_pick);
	for (size_t i = 0; i < sizeof(m_pick); ++i)
		mix(pick[i]);
	return h;
}

void b4_GpuArticulationsCUDA::pollTotals()
{
	m_totals.poll([this](const Totals& totals) {
		m_lastManifolds = (int)(totals.total & 0xffffffffLL);
		m_lastSides = (int)(totals.total >> 32);
		m_overflows += totals.overflow;
		if (m_colouring == COLOURING_DYNAMIC)
		{
			//	(the passes follow the most colours used, so that robots are solved
			//	serially only in the step in which more colours appear)
			m_lastColours = totals.colours;
			m_lastSerial = totals.serial;
			m_colourPasses = std::max(m_colourPasses, std::min(totals.colours, (int)kMaxColours));
		}
	});
}

void b4_GpuArticulationsCUDA::readTotals(int* manifolds, int* sides, int* overflows)
{
	//	(the last step's, without taking the counts the next steps' capacities follow)
	B4_CUDA_CHECK(cudaStreamSynchronize(m_stream));
	pollTotals();
	*manifolds = m_lastManifolds;
	*sides = m_lastSides;
	*overflows = m_overflows;
	m_totals.peek([&](const Totals& totals) {
		*manifolds = (int)(totals.total & 0xffffffffLL);
		*sides = (int)(totals.total >> 32);
		*overflows += totals.overflow;
	});
}

void b4_GpuArticulationsCUDA::prepareRobotRows(cudaStream_t stream)
{
	if (m_numContacts <= 0)
		return;
	//	(sized by the capacities, not the contact count, so that the sub-step loop
	//	can be replayed from a graph)
	const Tables t = tables();
	const long long* total = m_total.getDeviceBuffer();
	const bool transposed = t.factorsT != nullptr;
	if (transposed)
		transposeFactors(t, stream);
	if (t.limitRowsOn)
		limitRows(t, stream);
	prepareRows(m_usedSideCapacity, total, m_sides.getDeviceBuffer(), m_stepConstraints, cu(m_stepBodies), t,
				m_rows.getDeviceBuffer(), m_sideDofs.getDeviceBuffer(), stream, transposed);
	assemble((int)m_manifolds.capacity(), total, m_manifolds.getDeviceBuffer(), m_sides.getDeviceBuffer(),
			 m_stepConstraints, m_stepMasses, t, m_rows.getDeviceBuffer(), stream);
}

void b4_GpuArticulationsCUDA::predict(int substep, const pgs::Params& params, cudaStream_t stream)
{
	call(PREDICT, substep);
	if (substep == 0 || m_robots.empty())
		return;  // (the first sub-step's velocities are beginStep's)
	float g[3];
	gravityOf(params, g);
	//	(the poses and axes of the previous sub-step's advance)
	int flags = rb::DYNAMICS | rb::APPLY_QDD;
	if (m_responseEverySubstep)
		flags |= rb::RESPONSE;
	runRobots(flags, params.h, g, stream, substep * params.h);
	if (m_responseEverySubstep)
	{
		prepareRobotRows(stream);
		if (m_haveCouplings)
			b4_cuda::articulation::couplingRows(tables(), stream);
		if (m_haveLoops)
			b4_cuda::articulation::loopRows(tables(), stream);
	}
	//	(the pick's rows at the link's pose of this sub-step)
	if (m_pick.instance >= 0)
		b4_cuda::articulation::pickRows(tables(), stream);
}

void b4_GpuArticulationsCUDA::solvePass(pgs::Pass pass, pgs::ContactConstraint* constraints,
										 const pgs::BodyMass* masses, pgs::BodyState* states, const pgs::Params& params,
										 cudaStream_t stream)
{
	if (m_numContacts <= 0 && !solvesWithoutContacts())
		return;
	const Tables t = tables();
	if (m_colouring == COLOURING_CELLS)
	{
		//	the eight colours of cells, as the rigid passes, then the pick and the coupling constraints
		if (m_cellsPrepared)
		{
			const b4_SolverCUDA& b = m_cells->batcher;
			const b4_cuContact4Data* batched =
				reinterpret_cast<const b4_cuContact4Data*>(b.m_contactBuffer2->getDeviceBuffer());
			for (int colour = 0; colour < 8; ++colour)
				b4_cuda::articulation::solveCells(pass, colour, t, batched, b.m_numConstraints->getDeviceBuffer(),
												   b.m_offsets->getDeviceBuffer(), b.m_batchSizes.getDeviceBuffer(),
												   b.m_gridDimensions, m_records.getDeviceBuffer(),
												   m_sideDofs.getDeviceBuffer(), m_rows.getDeviceBuffer(), constraints,
												   masses, states, params, stream);
		}
		if (solvesWithoutContacts())
			b4_cuda::articulation::solveRowsOnly(pass, t, params, stream);
		return;
	}
	//	(the robots that share nothing that moves: the warm start and all push passes now, Tables::fusedPushes; and
	//	those in factor coordinates their relax pass, Tables::factorRows)
	const bool relax = pass == b4_cuda::pgsmanifold::PASS_RELAX;
	if (t.fusedPushes > 0 &&
		(pass == b4_cuda::pgsmanifold::PASS_WARM_START || pass == b4_cuda::pgsmanifold::PASS_WARM_PUSH ||
		 (relax && t.factorRows)))
		b4_cuda::articulation::solveIsolated(t, m_records.getDeviceBuffer(), m_sideDofs.getDeviceBuffer(),
											  m_rangeStart.getDeviceBuffer(), m_rangeEnd.getDeviceBuffer(),
											  m_rows.getDeviceBuffer(), constraints, masses, states, params, relax,
											  stream);
	const int passes = m_colouring == COLOURING_DYNAMIC ? m_colourPasses : m_numColours;
	for (int colour = 0; colour < passes; ++colour)
		b4_cuda::articulation::solvePass(pass, colour, t, m_records.getDeviceBuffer(), m_sideDofs.getDeviceBuffer(),
										  m_rangeStart.getDeviceBuffer(), m_rangeEnd.getDeviceBuffer(),
										  m_rows.getDeviceBuffer(), constraints, masses, states, params, stream);
	if (m_colouring == COLOURING_DYNAMIC)
	{
		//	(the serial robots take the fused pass as its two)
		const bool fused = pass == b4_cuda::pgsmanifold::PASS_WARM_PUSH;
		for (const b4_cuda::pgsmanifold::Pass p :
			 {fused ? b4_cuda::pgsmanifold::PASS_WARM_START : pass, fused ? b4_cuda::pgsmanifold::PASS_PUSH : pass})
		{
			b4_cuda::articulation::solveSerial(p, t, m_records.getDeviceBuffer(), m_sideDofs.getDeviceBuffer(),
												m_rangeStart.getDeviceBuffer(), m_rangeEnd.getDeviceBuffer(),
												m_rows.getDeviceBuffer(), constraints, masses, states,
												m_serial.getDeviceBuffer(), m_colourStats.getDeviceBuffer(), params,
												stream);
			if (!fused)
				break;
		}
	}
}

bool b4_GpuArticulationsCUDA::robotPairCandidates(b4_Span<const int> proxyBodies,
												   b4_Array<b4_cuInt2>& pairs) const
{
	pairs.clear();
	if (!m_haveWorlds)
		return false;
	if (!m_onlyLinksAreDynamic || m_proxies.empty())
	{
		// Small independent scenes often occupy exactly the same coordinates.
		// Sweeping all copies first can exhaust the pair buffer before filterPairs
		// sees it. Build the SAP candidates per world once per topology change.
		// Keep shared bodies (-1) in every world, testing shared/shared only once.
		// The usual GPU filter still handles link exclusions and collision masks.
		b4_HashMap<int, b4_Array<int>> buckets;
		b4_Array<int> shared;
		for (int b : proxyBodies)
		{
			if (b < 0)
				continue;
			const int w = b < (int)m_bodyWorlds.size() ? m_bodyWorlds[(size_t)b] : -1;
			b4_Array<int>& bucket = w < 0 ? shared : buckets[w];
			bucket.push_back(b);
			// Bound memory and setup work. Use the sweep for large scenes.
			if (bucket.size() > (w < 0 ? 16u : 64u))
				return false;
		}
		if (buckets.size() < 2)
			return false;
		auto add = [&](int a, int b) {
			pairs.push_back(b4_cuInt2{std::min(a, b), std::max(a, b)});
		};
		for (size_t i = 0; i < shared.size(); ++i)
			for (size_t j = 0; j < i; ++j)
				add(shared[i], shared[j]);
		b4_Array<int> worldKeys;
		worldKeys.reserve(buckets.size());
		for (const auto& entry : buckets)
			worldKeys.push_back(entry.key);
		b4_Sort(worldKeys.begin(), worldKeys.end());
		for (int w : worldKeys)
		{
			const b4_Array<int>& local = *buckets.find(w);
			for (size_t i = 0; i < local.size(); ++i)
			{
				for (size_t j = 0; j < i; ++j)
					add(local[i], local[j]);
				for (int b : shared)
					add(local[i], b);
			}
		}
		return !pairs.empty();
	}
	//	each robot's link bodies, and its world: all its links in it, no other robot's
	b4_Array<b4_Array<int>> links(m_instances.size());
	b4_Array<int> worldOf(m_instances.size(), -2);
	b4_Array<char> isLink((size_t)m_numBodies, 0);
	b4_HashMap<int, int> robotOfWorld;
	for (const Proxy& p : m_proxies)
	{
		if (p.instance < 0 || p.instance >= (int)m_instances.size() || p.body < 0 || p.body >= m_numBodies)
			return false;
		const int w = p.body < (int)m_bodyWorlds.size() ? m_bodyWorlds[(size_t)p.body] : -1;
		if (w < 0 || (worldOf[(size_t)p.instance] != -2 && worldOf[(size_t)p.instance] != w))
			return false;
		worldOf[(size_t)p.instance] = w;
		//	(a world shared with another robot: they can touch)
		const int* owner = robotOfWorld.insertIfAbsent(w, p.instance);
		if (*owner != p.instance)
			return false;
		links[(size_t)p.instance].push_back(p.body);
		isLink[(size_t)p.body] = 1;
	}
	b4_Array<int> others;
	for (int b : proxyBodies)
		if (b >= 0 && (b >= m_numBodies || !isLink[(size_t)b]))
			others.push_back(b);
	if (others.size() > 16)
		return false;
	//	without the pairs filterPairs always rejects, as MuJoCo Warp's pair list leaves out the excluded ones:
	//	bodies in different worlds, by their contype and conaffinity, and links of a robot that do not collide
	//	with each other (without self-collision, or one an ancestor of the other)
	auto world = [&](int b) { return b < (int)m_bodyWorlds.size() ? m_bodyWorlds[(size_t)b] : -1; };
	auto rejected = [&](int a, int b) {
		const int wa = world(a), wb = world(b);
		if (wa >= 0 && wb >= 0 && wa != wb)
			return true;
		if (m_haveFilters)
		{
			const b4_cuInt2 none{-1, -1};
			const b4_cuInt2 fa = a < (int)m_bodyFilters.size() ? m_bodyFilters[(size_t)a] : none;
			const b4_cuInt2 fb = b < (int)m_bodyFilters.size() ? m_bodyFilters[(size_t)b] : none;
			if (((fa.x & fb.y) | (fb.x & fa.y)) == 0)
				return true;
		}
		return false;
	};
	auto add = [&](int a, int b) {
		if (rejected(a, b))
			return;
		b4_cuInt2 p;
		p.x = std::min(a, b);
		p.y = std::max(a, b);
		pairs.push_back(p);
	};
	b4_Array<int> linkOf((size_t)m_numBodies, -1);
	for (const Proxy& p : m_proxies)
		linkOf[(size_t)p.body] = p.link;
	for (size_t r = 0; r < links.size(); ++r)
	{
		const b4_Array<int>& l = links[r];
		const Type& type = m_types[(size_t)m_instances[r].type];
		for (size_t i = 0; i < l.size(); ++i)
		{
			for (size_t j = i + 1; m_selfCollision && j < l.size(); ++j)
				if (!m_pool[(size_t)(type.adjacent + linkOf[(size_t)l[i]] * type.numLinks + linkOf[(size_t)l[j]])])
					add(l[i], l[j]);
			for (int o : others)
				add(l[i], o);
		}
	}
	return true;
}

void b4_GpuArticulationsCUDA::robotAggregates(int numBodies, b4_Array<int>& bodyRobot,
											   b4_Array<b4_cuInt2>& selfPairs) const
{
	bodyRobot.assign((size_t)std::max(numBodies, 0), -1);
	selfPairs.clear();
	b4_Array<b4_Array<b4_cuInt2> > links(m_instances.size());  // each robot's (link, body)
	for (const Proxy& p : m_proxies)
	{
		if (p.body < 0 || p.body >= numBodies || p.instance < 0 || p.instance >= (int)m_instances.size())
			continue;
		bodyRobot[(size_t)p.body] = p.instance;
		links[(size_t)p.instance].push_back(b4_cuInt2{p.link, p.body});
	}
	if (!m_selfCollision)
		return;
	for (size_t r = 0; r < links.size(); ++r)
	{
		const Type& type = m_types[(size_t)m_instances[r].type];
		const auto& l = links[r];
		for (size_t i = 0; i < l.size(); ++i)
			for (size_t j = i + 1; j < l.size(); ++j)
				if (!m_pool[(size_t)(type.adjacent + l[i].x * type.numLinks + l[j].x)])
				{
					b4_cuInt2 pair;
					pair.x = l[i].y;
					pair.y = l[j].y;
					selfPairs.push_back(pair);
				}
	}
}

void b4_GpuArticulationsCUDA::setFusedPushes(int pushes, bool factorRows)
{
	static const bool off = getenv("B4_FUSED_PUSHES") && atoi(getenv("B4_FUSED_PUSHES")) == 0;
	static const bool factorOff = getenv("B4_FACTOR_ROWS") && atoi(getenv("B4_FACTOR_ROWS")) == 0;
#ifdef B4_CPU
	pushes = 0;  //	(the CPU engine's passes are serialsolve's)
#endif
	m_fusedPushes = off ? 0 : std::max(pushes, 0);
	m_factorRows = m_fusedPushes > 0 && factorRows && !factorOff;
}

bool b4_GpuArticulationsCUDA::canFuseWarmStart() const
{
	static const bool off = getenv("B4_FUSED_WARM_START") && atoi(getenv("B4_FUSED_WARM_START")) == 0;
	return !off && m_colouring != COLOURING_CELLS && getNumColourPasses() == 1;
}

void b4_GpuArticulationsCUDA::advance(int substep, const pgs::Params& params, const b4_RigidBodyData* bodies,
									   pgs::BodyState* states, cudaStream_t stream)
{
	call(ADVANCE, substep);
	float g[3];
	gravityOf(params, g);
	if (m_haveLoops)
	{
		//	(the loops' post-stabilization between the integration and the poses, see loopPositions)
		runRobots(rb::INTEGRATE | rb::KINEMATICS | rb::LINKS, params.h, g, stream);
		b4_cuda::articulation::loopPositions(tables(), stream);
		runRobots(rb::KINEMATICS | rb::AXES | rb::LINKS, params.h, g, stream);
	}
	else
		runRobots(rb::INTEGRATE | rb::KINEMATICS | rb::AXES | rb::LINKS, params.h, g, stream);
	updateProxies(tables(), cu(bodies), states, false, stream);
	if (m_responseEverySubstep && m_responseBeforeRelax)
	{
		//	(the relax pass's rows at the integrated configuration, see setResponseBeforeRelax: the responses only - qd
		//	is the contact passes' - and the rows from them)
		runRobots(rb::DYNAMICS | rb::RESPONSE, params.h, g, stream, substep * params.h);
		prepareRobotRows(stream);
		if (m_haveCouplings)
			b4_cuda::articulation::couplingRows(tables(), stream);
		if (m_haveLoops)
			b4_cuda::articulation::loopRows(tables(), stream);
		if (m_pick.instance >= 0)
			b4_cuda::articulation::pickRows(tables(), stream);
	}
}

void b4_GpuArticulationsCUDA::endSubstep(int substep)
{
	call(END_SUBSTEP, substep);
}

void b4_GpuArticulationsCUDA::endStep(const pgs::Params& params, const b4_RigidBodyData* bodies,
									   pgs::BodyState* states, cudaStream_t stream)
{
	if (!m_robots.empty())
		rb::advanceClock(m_clock.getDeviceBuffer(), params.dt, stream);
	m_time += params.dt;
	//	the proxies' velocities after the last relax pass, for finalizeBodies
	updateProxies(tables(), cu(bodies), states, true, stream);
	call(END_STEP, 0);
}

void b4_GpuArticulationsCUDA::exportWarmState(b4_SolverWarmStateCUDA& state) const
{
	B4_CUDA_CHECK(cudaStreamSynchronize(m_stream));
	b4_Array<unsigned char>& time = state.bytes["robots.time"];
	time.resize(sizeof(double));
	memcpy(time.data(), &m_time, sizeof(double));
	if (m_clock.size() == 1)
	{
		b4_Array<unsigned char>& clock = state.bytes["robots.clock"];
		clock.resize(sizeof(float));
		m_clock.copyToHostPointer(reinterpret_cast<float*>(clock.data()), 1, 0, true);
	}
	if (m_pick.instance >= 0 && m_pickImpulse.size() == 3)
	{
		b4_Array<unsigned char>& impulse = state.bytes["robots.pick_impulse"];
		impulse.resize(3 * sizeof(float));
		m_pickImpulse.copyToHostPointer(reinterpret_cast<float*>(impulse.data()), 3, 0, true);
	}
}

void b4_GpuArticulationsCUDA::importWarmState(const b4_SolverWarmStateCUDA& state)
{
	const b4_Array<unsigned char>* time = state.find("robots.time");
	if (time && time->size() == sizeof(double))
		memcpy(&m_time, time->data(), sizeof(double));
	const b4_Array<unsigned char>* clock = state.find("robots.clock");
	if (clock && clock->size() == sizeof(float))
	{
		m_clock.resize(1);
		m_clock.copyFromHostPointer(reinterpret_cast<const float*>(clock->data()), 1, 0, true);
	}
	const b4_Array<unsigned char>* impulse = state.find("robots.pick_impulse");
	if (impulse && impulse->size() == 3 * sizeof(float) && m_pick.instance >= 0)
	{
		m_pickImpulse.setStream(m_stream);
		m_pickImpulse.resize(3);
		m_pickImpulse.copyFromHostPointer(reinterpret_cast<const float*>(impulse->data()), 3, 0, true);
	}
}
