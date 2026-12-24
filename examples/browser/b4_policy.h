// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// b4_policy.h: Tiny zero-dependency C++17 MLP policy inference helper (CPU, CUDA host, & WebAssembly).
// Supports:
//  1) Live weight transfer directly from extras/mmp_ppo (mmp_ppo_get_params + mmp_ppo_get_norm)
//  2) Live metamorphysics_web/docs/data/policy.bin (raw padded float32 weights + obs mean/std)
//  3) Compact .b4pol binary format (FP16 or FP32 actor weights + optional running obs normalizer)
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace b4
{
class MlpPolicy
{
public:
	enum class Activation : int
	{
		Elu = 0,
		Relu = 1,
		Tanh = 2,
	};

	struct Layer
	{
		int inDim = 0;
		int outDim = 0;
		std::vector<float> weight;  // row-major (inDim x outDim)
		std::vector<float> bias;    // (outDim)
	};

	void clear()
	{
		m_obsDim = 0;
		m_actDim = 0;
		m_layers.clear();
		m_obsMean.clear();
		m_obsStd.clear();
		m_useNorm = false;
	}

	bool valid() const { return !m_layers.empty() && m_obsDim > 0 && m_actDim > 0; }
	int obsDim() const { return m_obsDim; }
	int actDim() const { return m_actDim; }
	Activation activation() const { return m_act; }
	const std::vector<Layer>& layers() const { return m_layers; }
	bool useNorm() const { return m_useNorm; }
	const std::vector<float>& obsMean() const { return m_obsMean; }
	const std::vector<float>& obsStd() const { return m_obsStd; }

	// Load raw padded MMP_PPO actor buffer (same format as metamorphysics_web/docs/data/policy.bin):
	// Layers are padded to 64-float boundaries, followed by obsMean[obsDim] and obsStd[obsDim].
	bool loadRawPadded(const float* data, size_t numFloats, int obsDim, int actDim,
					   const std::vector<int>& hiddenDims, int inAlign = 4, int outCols = 0,
					   Activation act = Activation::Elu, bool hasNorm = true)
	{
		clear();
		if (!data || obsDim <= 0 || actDim <= 0 || hiddenDims.empty()) return false;
		auto pad64 = [](size_t n) { return (n + 63u) & ~size_t(63u); };
		const int inPad = (obsDim + inAlign - 1) / inAlign * inAlign;
		const int ap = (actDim + 3) / 4 * 4;
		const int lastOut = (outCols > 0) ? outCols : (2 * ap);

		std::vector<int> sizes;
		sizes.push_back(inPad);
		for (int h : hiddenDims) sizes.push_back(h);
		sizes.push_back(lastOut);

		size_t needed = 0;
		for (size_t l = 0; l + 1 < sizes.size(); ++l)
			needed += pad64(size_t(sizes[l]) * sizes[l + 1]) + pad64(size_t(sizes[l + 1]));
		const size_t totalNeeded = needed + (hasNorm ? size_t(2 * obsDim) : 0u);
		if (numFloats < totalNeeded) return false;

		m_obsDim = obsDim;
		m_actDim = actDim;
		m_act = act;
		m_inPad = inPad;
		m_layers.resize(sizes.size() - 1);

		size_t off = 0;
		for (size_t l = 0; l + 1 < sizes.size(); ++l)
		{
			Layer& lay = m_layers[l];
			lay.inDim = sizes[l];
			lay.outDim = sizes[l + 1];
			lay.weight.assign(data + off, data + off + size_t(lay.inDim) * lay.outDim);
			off += pad64(size_t(lay.inDim) * lay.outDim);
			lay.bias.assign(data + off, data + off + size_t(lay.outDim));
			off += pad64(size_t(lay.outDim));
		}

		if (hasNorm)
		{
			m_obsMean.assign(data + off, data + off + obsDim);
			m_obsStd.assign(data + off + obsDim, data + off + 2 * obsDim);
			m_useNorm = true;
		}
		return true;
	}

	// Copy actor weights & running normalizer directly out of a flat mmp_ppo parameter dump.
	bool loadFromMmpPpo(const std::vector<float>& flatParams, const std::vector<long long>& layoutOffsets,
						int obsDim, int obsPadA, int actDim, int actorOutDim, const std::vector<int>& hiddenDims,
						const float* norm3O = nullptr, int rawObsRow = 0, double normCount = 0.0,
						Activation act = Activation::Elu)
	{
		clear();
		if (flatParams.empty() || obsDim <= 0 || actDim <= 0 || hiddenDims.empty()) return false;
		std::vector<int> sizes;
		sizes.push_back(obsPadA);
		for (int h : hiddenDims) sizes.push_back(h);
		sizes.push_back(actorOutDim);
		if (layoutOffsets.size() < 2 * (sizes.size() - 1)) return false;

		m_obsDim = obsDim;
		m_actDim = actDim;
		m_inPad = obsPadA;
		m_act = act;
		m_layers.resize(sizes.size() - 1);
		for (size_t l = 0; l + 1 < sizes.size(); ++l)
		{
			Layer& lay = m_layers[l];
			lay.inDim = sizes[l];
			lay.outDim = sizes[l + 1];
			const size_t wo = static_cast<size_t>(layoutOffsets[2 * l]);
			const size_t bo = static_cast<size_t>(layoutOffsets[2 * l + 1]);
			if (wo + size_t(lay.inDim) * lay.outDim > flatParams.size()) return false;
			if (bo + size_t(lay.outDim) > flatParams.size()) return false;
			lay.weight.assign(flatParams.begin() + wo, flatParams.begin() + wo + size_t(lay.inDim) * lay.outDim);
			lay.bias.assign(flatParams.begin() + bo, flatParams.begin() + bo + size_t(lay.outDim));
		}
		if (norm3O && rawObsRow >= obsDim && normCount > 0.0)
		{
			m_obsMean.assign(norm3O, norm3O + obsDim);
			m_obsStd.assign(norm3O + 2 * size_t(rawObsRow), norm3O + 2 * size_t(rawObsRow) + obsDim);
			m_useNorm = true;
		}
		return true;
	}

	// Evaluate deterministic actor mean on a single observation vector -> actions[actDim].
	void eval(const float* obs, float* outActions, float normEps = 1.0e-2f, float obsClip = 0.0f) const
	{
		if (!valid() || !obs || !outActions) return;
		m_bufA.assign(size_t(m_inPad), 0.0f);
		for (int i = 0; i < m_obsDim; ++i)
		{
			float v = m_useNorm ? (obs[i] - m_obsMean[i]) / (m_obsStd[i] + normEps) : obs[i];
			if (obsClip > 0.0f) v = std::clamp(v, -obsClip, obsClip);
			m_bufA[i] = v;
		}

		const float* cur = m_bufA.data();
		for (size_t l = 0; l < m_layers.size(); ++l)
		{
			const Layer& lay = m_layers[l];
			std::vector<float>& dst = (l & 1u) ? m_bufA : m_bufB;
			dst.assign(lay.bias.begin(), lay.bias.end());
			const int inD = lay.inDim;
			const int outD = lay.outDim;
			for (int i = 0; i < inD; ++i)
			{
				const float s = cur[i];
				if (s == 0.0f) continue;
				const float* wRow = lay.weight.data() + size_t(i) * outD;
				for (int j = 0; j < outD; ++j) dst[j] += s * wRow[j];
			}
			const bool hidden = (l + 1 < m_layers.size());
			if (hidden)
			{
				for (int j = 0; j < outD; ++j)
				{
					const float v = dst[j];
					if (m_act == Activation::Relu)
						dst[j] = v > 0.0f ? v : 0.0f;
					else if (m_act == Activation::Tanh)
						dst[j] = std::tanh(v);
					else
						dst[j] = v > 0.0f ? v : std::expm1(v);
				}
			}
			cur = dst.data();
		}
		for (int k = 0; k < m_actDim; ++k) outActions[k] = cur[k];
	}

	// IEEE-754 binary16 -> float32 helper (for compact .b4pol weights).
	static float fp16ToFp32(uint16_t h)
	{
		const uint32_t s = uint32_t(h & 0x8000u) << 16;
		uint32_t e = (h >> 10) & 0x1Fu;
		uint32_t m = h & 0x03FFu;
		uint32_t bits = 0;
		if (e == 0)
		{
			if (m == 0)
				bits = s;
			else
			{
				e = 127 - 14;
				while ((m & 0x0400u) == 0)
				{
					m <<= 1;
					--e;
				}
				m &= 0x03FFu;
				bits = s | (e << 23) | (m << 13);
			}
		}
		else if (e == 31)
		{
			bits = s | 0x7F800000u | (m << 13);
		}
		else
		{
			bits = s | ((e + 112u) << 23) | (m << 13);
		}
		float out = 0.0f;
		std::memcpy(&out, &bits, sizeof(out));
		return out;
	}

private:
	int m_obsDim = 0;
	int m_actDim = 0;
	int m_inPad = 0;
	Activation m_act = Activation::Elu;
	std::vector<Layer> m_layers;
	std::vector<float> m_obsMean;
	std::vector<float> m_obsStd;
	bool m_useNorm = false;
	mutable std::vector<float> m_bufA;
	mutable std::vector<float> m_bufB;
};

}  // namespace b4
