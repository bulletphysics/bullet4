// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "gpu_deformable_solver_cuda.h"
#include "bullet4/common/sort.h"
#include "bullet4/common/status.h"
#include "bullet4/parallel/cuda_array.h"
#include "kernels/deformable_kernels_cuda.h"

#include <cmath>
#include <cstdint>
#include <limits>

namespace
{
namespace fem = b4_cuda::deformable;

struct Vec3d
{
	double v[3];
	double& operator[](int i) { return v[i]; }
	double operator[](int i) const { return v[i]; }
};

Vec3d cross3(const Vec3d& a, const Vec3d& b)
{
	return {{a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}};
}

double dot3(const Vec3d& a, const Vec3d& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

template <class T>
void upload(b4_CudaArray<T>& dst, const b4_Array<T>& src)
{
	dst.resize(src.size(), false);
	dst.copyFromHostPointer(src.data(), src.size());
}

bool checkedCount(size_t n, int& out)
{
	if (n > size_t(std::numeric_limits<int>::max()))
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "Deformable batch exceeds index range");
		return false;
	}
	out = int(n);
	return true;
}

struct BodyRange
{
	int first;
	int last;
};
}  // namespace

b4_DeformableMesh::b4_DeformableMesh(int n, const double* x, int count, const int* ids, double mass)
{
	if (n < 4 || count < 1 || !x || !ids || !std::isfinite(mass) || mass <= 0.)
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "Expected a tetrahedral mesh with positive mass");
		return;
	}
	m_masses.assign(size_t(n), 0.);
	m_elements.reserve(size_t(count));
	// Static hypergraph coloring once per topology. Grow the bit sets on demand
	// so there is no maximum vertex degree or atomic overflow pass.
	b4_Array<b4_Array<uint64_t>> used;
	used.resize(size_t(n));
	double total = 0.;
	for (int t = 0; t < count; ++t)
	{
		Element e{};
		for (int i = 0; i < 4; ++i)
		{
			e.nodes[i] = ids[4 * size_t(t) + i];
			if (e.nodes[i] < 0 || e.nodes[i] >= n)
			{
				b4_ReportError(B4_ERR_INVALID_ARG, "Invalid tetrahedron index");
				m_masses.clear();
				m_elements.clear();
				m_colors.clear();
				return;
			}
		}
		Vec3d d[3];
		double longest2 = 0.;
		for (int i = 0; i < 3; ++i)
		{
			for (int k = 0; k < 3; ++k)
				d[i][k] = x[3 * size_t(e.nodes[i + 1]) + k] - x[3 * size_t(e.nodes[0]) + k];
			const double len2 = dot3(d[i], d[i]);
			if (len2 > longest2)
				longest2 = len2;
		}
		double det = dot3(d[0], cross3(d[1], d[2]));
		if (!std::isfinite(det) || std::fabs(det) <= 1.e-10 * longest2 * std::sqrt(longest2))
		{
			b4_ReportError(B4_ERR_INVALID_ARG, "Degenerate tetrahedron");
			m_masses.clear();
			m_elements.clear();
			m_colors.clear();
			return;
		}
		if (det < 0.)
		{
			int tmpIdx = e.nodes[1];
			e.nodes[1] = e.nodes[2];
			e.nodes[2] = tmpIdx;
			Vec3d tmpVec = d[0];
			d[0] = d[1];
			d[1] = tmpVec;
			det = -det;
		}
		for (int i = 0; i < 3; ++i)
		{
			Vec3d g = cross3(d[(i + 1) % 3], d[(i + 2) % 3]);
			for (int k = 0; k < 3; ++k)
				e.inverse[3 * k + i] = g[k] / det;
		}
		e.volume = det / 6.;
		if (!std::isfinite(float(e.volume)) || float(e.volume) <= 0.)
		{
			b4_ReportError(B4_ERR_INVALID_ARG, "Rest volume outside float range");
			m_masses.clear();
			m_elements.clear();
			m_colors.clear();
			return;
		}
		total += e.volume;
		for (int v : e.nodes)
			m_masses[size_t(v)] += e.volume;
		m_elements.push_back(e);

		size_t word = 0;
		uint64_t available;
		for (;; ++word)
		{
			available = ~uint64_t(0);
			for (int v : e.nodes)
				if (word < used[size_t(v)].size())
					available &= ~used[size_t(v)][word];
			if (available)
				break;
		}
		int bit = 0;
		while (!(available & (uint64_t(1) << bit)))
			++bit;
		for (int v : e.nodes)
		{
			if (used[size_t(v)].size() <= word)
				used[size_t(v)].resize(word + 1, uint64_t(0));
			used[size_t(v)][word] |= uint64_t(1) << bit;
		}
		size_t color = 64 * word + size_t(bit);
		if (color == m_colors.size())
			m_colors.emplace_back();
		m_colors[color].push_back(t);
	}
	for (double& m : m_masses)
	{
		m *= .25 * mass / total;
		if (!(float(m) > 0.f) || !std::isfinite(float(m)))
		{
			b4_ReportError(B4_ERR_INVALID_ARG, "Every node must have a finite positive incident mass");
			m_masses.clear();
			m_elements.clear();
			m_colors.clear();
			return;
		}
	}
	m_valid = true;
}

struct b4_GpuDeformableSolverCUDA::Data
{
	cudaStream_t stream;
	b4_CudaArray<fem::Tet> tets;
	b4_CudaArray<fem::Instance> instances;
	b4_CudaArray<int> offsets;
	b4_CudaArray<fem::Scratch> nodes;
	b4_CudaArray<fem::Matrix> deformation;

	explicit Data(cudaStream_t s) : stream(s), tets(s), instances(s), offsets(s), nodes(s), deformation(s) {}
	fem::Batch batch()
	{
		return {instances.getDeviceBuffer(), tets.getDeviceBuffer(), offsets.getDeviceBuffer(),
				deformation.getDeviceBuffer(), nodes.getDeviceBuffer()};
	}
};

b4_GpuDeformableSolverCUDA::b4_GpuDeformableSolverCUDA(b4_Span<const Instance> instances, int numBodies,
													   cudaStream_t stream)
	: m_data(new Data(stream))
{
	if (instances.empty() || numBodies < 1)
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "Empty deformable batch");
		return;
	}
	b4_Array<BodyRange> ranges;
	b4_Array<int> offsets;
	b4_Array<fem::Instance> models;
	b4_Array<fem::Tet> tets;
	size_t nodes = 0;
	for (const auto& b : instances)
	{
		if (!b.mesh || !b.mesh->isValid() || (b.material != Corotated && b.material != NeoHookean) ||
			!std::isfinite(b.mu) || !std::isfinite(b.lambda) || !std::isfinite(b.damping) ||
			b.mu < 0.f || b.lambda < 0.f || b.damping < 0.f)
		{
			b4_ReportError(B4_ERR_INVALID_ARG, "Invalid deformable material");
			return;
		}
		int count = 0, nodesInt = 0, offsetsInt = 0, colorsInt = 0;
		if (!checkedCount(b.mesh->masses().size(), count))
			return;
		if (b.firstBody < 0 || b.firstBody > numBodies - count)
		{
			b4_ReportError(B4_ERR_INVALID_ARG, "Deformable nodes outside native body buffer");
			return;
		}
		if (!checkedCount(nodes, nodesInt) || !checkedCount(offsets.size(), offsetsInt) ||
			!checkedCount(b.mesh->colors().size(), colorsInt))
			return;
		ranges.push_back(BodyRange{b.firstBody, b.firstBody + count});
		models.push_back({b.firstBody, count, nodesInt, offsetsInt, colorsInt, b.material == Corotated,
						  b.mu, b.lambda, b.damping});
		nodes += size_t(count);
		for (const auto& color : b.mesh->colors())
		{
			int tetOff = 0;
			if (!checkedCount(tets.size(), tetOff))
				return;
			offsets.push_back(tetOff);
			for (int i : color)
			{
				const auto& e = b.mesh->elements()[size_t(i)];
				fem::Tet tet;
				for (int j = 0; j < 4; ++j)
					tet.nodes[j] = e.nodes[j];
				for (int j = 0; j < 3; ++j)
					tet.gradient[j] = b4_cuMakeFloat4(float(e.inverse[j]), float(e.inverse[j + 3]),
													  float(e.inverse[j + 6]), j == 0 ? float(e.volume) : 0.f);
				tets.push_back(tet);
			}
		}
		int tetEnd = 0;
		if (!checkedCount(tets.size(), tetEnd))
			return;
		offsets.push_back(tetEnd);
	}
	b4_Sort(ranges.begin(), ranges.end(),
			[](const BodyRange& a, const BodyRange& b) { return a.first != b.first ? a.first < b.first : a.last < b.last; });
	for (size_t i = 1; i < ranges.size(); ++i)
		if (ranges[i].first < ranges[i - 1].last)
		{
			b4_ReportError(B4_ERR_INVALID_ARG, "Deformable body ranges overlap");
			return;
		}
	int unused = 0;
	if (!checkedCount(nodes, unused) || !checkedCount(offsets.size(), unused))
		return;
	auto& d = *m_data;
	upload(d.tets, tets);
	upload(d.instances, models);
	upload(d.offsets, offsets);
	d.nodes.resize(nodes, false);
	d.deformation.resize(tets.size(), false);
	m_valid = true;
}

b4_GpuDeformableSolverCUDA::~b4_GpuDeformableSolverCUDA() { delete m_data; }
int b4_GpuDeformableSolverCUDA::numNodes() const { return int(m_data->nodes.size()); }

void b4_GpuDeformableSolverCUDA::solveVelocities(void* bodies, float dt, int iterations)
{
	if (!m_valid || !bodies || !(dt > 0.f) || !std::isfinite(dt) || iterations < 1)
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "Expected bodies, positive timestep and positive iteration count");
		return;
	}
	auto& d = *m_data;
	fem::solve(int(d.instances.size()), d.batch(), static_cast<b4_cuRigidBodyData*>(bodies), dt, iterations, d.stream);
}

void b4_GpuDeformableSolverCUDA::computeForces(const void* bodies, float* output)
{
	if (!m_valid || !bodies || !output)
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "Missing deformable force buffer");
		return;
	}
	auto& d = *m_data;
	fem::forces(int(d.instances.size()), d.batch(), static_cast<const b4_cuRigidBodyData*>(bodies), output, d.stream);
}
