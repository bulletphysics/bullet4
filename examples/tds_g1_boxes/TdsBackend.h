// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "G1Model.h"
#include "TdsKernels.h"
#include <nlohmann/json.hpp>

namespace g1
{
// The TDS batch owns the link poses, generalized velocities and mass factors.
// Its arrays are component-major, with consecutive entries for all the copies.
struct External
{
	b4_CudaArray<float> storage;
	TdsKernels batch{};
	std::vector<float> controls;
	std::array<int,4> arms;
	float previousTarget = -1;
	bool released = false;

	External(const Model& model, Art& robots, int n, cudaStream_t stream, const std::vector<int>& bodies,
			 const std::vector<float>& origins, const std::vector<float>* saved) : storage(stream)
	{
		std::ifstream file(G1_TDS_MANIFEST);
		auto manifest = nlohmann::json::parse(file);
		const auto& meta = manifest.at("metadata");
		const auto& body = meta.at("bodies").at(0);
		if (manifest.at("name")!="g1_external" || meta.at("solver")!="external" ||
			meta.at("state_dim")!=99 || meta.at("velocity_dim")!=49 || meta.at("factor_dim")!=589 ||
			meta.at("control_dim")!=129 || meta.at("num_links")!=44 || meta.at("substeps")!=6 ||
			std::abs(meta.at("dt").get<double>()-1./360)>1e-8)
			throw std::runtime_error("incompatible TDS g1_external kernels");
		int scratch = 1;
		for (auto& f : manifest.at("functions"))
		{
			scratch = std::max(scratch,f.at("scratch_dim").get<int>());
			if (f.at("segments") != (f.at("name")=="articulation" ? 2 : 1))
				throw std::runtime_error("unsupported TDS kernel segmentation");
		}
		storage.resize((99+129+49+589+294+308+99+scratch)*n);
		auto* data = storage.getDeviceBuffer();
		auto take = [&](int size) { auto p = data; data += size*n; return p; };
		batch = {n,stream,take(99),take(129),take(49),take(589),take(294),take(308),take(99),take(scratch)};
		auto repeat = [n](const std::vector<float>& values) {
			std::vector<float> result;
			for (float v : values) result.insert(result.end(),n,v);
			return result;
		};
		auto state = saved ? *saved : repeat(meta.at("default_state").get<std::vector<float>>());
		controls = repeat(meta.at("default_control").get<std::vector<float>>());
		if (int(state.size()) != 99*n || int(controls.size()) != 129*n)
			throw std::runtime_error("invalid TDS state or controls");
		check(cudaMemcpyAsync(batch.state,state.data(),state.size()*sizeof(float),cudaMemcpyHostToDevice,stream));
		check(cudaStreamSynchronize(stream));
		batch.poses();
		std::vector<int> order;
		for (auto& name : body.at("links"))
		{
			int i = 0;
			while (i < model.links() && name!=model.link(i).link_name) ++i;
			if (i==model.links()) throw std::runtime_error("TDS G1 link mismatch");
			order.push_back(i);
		}
		const int type = robots.addType(body.at("parent").get<std::vector<int>>(),
			body.at("factor_index").get<std::vector<int>>(),body.at("link_dofs").get<std::vector<std::vector<int>>>());
		for (int i=0; i<n; ++i)
		{
			std::vector<int> proxies;
			for (int l : order) proxies.push_back(bodies.at(i*model.links()+l));
			robots.addInstance(type,batch.velocity+i,batch.factor+i,batch.axis+i,batch.links+i,n,proxies,0,&origins[3*i]);
		}
		int k = 0;
		for (auto name : {"left_shoulder_pitch_joint","right_shoulder_pitch_joint","left_elbow_joint","right_elbow_joint"})
		{
			const auto& a = body.at("actuators");
			auto it = std::find_if(a.begin(),a.end(),[&](auto& j){return j.at("joint")==name;});
			if (it == a.end()) throw std::runtime_error("missing TDS arm actuator");
			arms[k++] = int(it-a.begin());
		}
		robots.setCallback([this](int event,int) {
			switch (event)
			{
				case Art::BEGIN_STEP: batch.articulate(); break;
				case Art::PREDICT: batch.predict(); break;
				case Art::ADVANCE:
					batch.advance();
					check(cudaMemcpyAsync(batch.state,batch.next,99*batch.count*sizeof(float),
										  cudaMemcpyDeviceToDevice,batch.stream));
					break;
				case Art::END_SUBSTEP:
					check(cudaMemcpyAsync(batch.state+50*batch.count,batch.velocity,49*batch.count*sizeof(float),
										  cudaMemcpyDeviceToDevice,batch.stream));
					break;
			}
		},true);
	}

	void control(float t, bool fall)
	{
		if (t==previousTarget && released==fall) return;
		previousTarget = t;
		released = fall;
		for (int j=0; j<4; ++j)
			std::fill_n(controls.data()+arms[j]*batch.count,batch.count,j<2 ? -.9f*t : t);
		if (fall)
		{
			std::fill_n(controls.data()+43*batch.count,43*batch.count,0.f);
			std::fill_n(controls.data()+86*batch.count,43*batch.count,1.f);
		}
		check(cudaMemcpyAsync(batch.control,controls.data(),controls.size()*sizeof(float),
							  cudaMemcpyHostToDevice,batch.stream));
	}

	std::vector<float> read(int offset, int size)
	{
		std::vector<float> result(size*batch.count);
		check(cudaMemcpyAsync(result.data(),batch.state+offset*batch.count,result.size()*sizeof(float),
							  cudaMemcpyDeviceToHost,batch.stream));
		check(cudaStreamSynchronize(batch.stream));
		return result;
	}
};
} // namespace g1
