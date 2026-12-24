// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// b4_download_ui.h: Centered viewport download card matching PathTracerShowcaseSample
// so asset-backed samples show a clean progress screen instead of blocky fallback geometry.
#pragma once

#include "../b4_asset_cache.h"

#include "imgui.h"

#include <algorithm>
#include <cstdio>
#include <string>

namespace b4
{
template <typename RetryFn>
inline void drawAssetDownloadCard(ExampleContext& ctx, AssetFetcher& fetcher, const char* title, const char* subtitle,
								  RetryFn&& onRetry)
{
	const auto st = fetcher.state();
	if (st == AssetFetcher::State::Ready)
	{
		ctx.requestRestart = true;
		return;
	}
	if (st != AssetFetcher::State::Downloading && st != AssetFetcher::State::Failed) return;

	const ImGuiIO& io = ImGui::GetIO();
	const float vx = (ctx.viewWidth > 1.f) ? ctx.viewX : 0.f;
	const float vy = (ctx.viewHeight > 1.f) ? ctx.viewY : 0.f;
	const float vw = (ctx.viewWidth > 1.f) ? ctx.viewWidth : io.DisplaySize.x;
	const float vh = (ctx.viewHeight > 1.f) ? ctx.viewHeight : io.DisplaySize.y;
	const float cardW = std::clamp(vw * 0.50f, 360.f, 720.f);

	ImGui::SetNextWindowPos(ImVec2(vx + vw * 0.5f, vy + vh * 0.5f), ImGuiCond_Always, ImVec2(0.5f, 0.5f));
	ImGui::SetNextWindowSize(ImVec2(cardW, 0.f), ImGuiCond_Always);
	ImGui::SetNextWindowBgAlpha(0.94f);
	const ImGuiWindowFlags flags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
								   ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_AlwaysAutoResize;
	if (ImGui::Begin("##b4_asset_download_card", nullptr, flags))
	{
		ImGui::TextColored(ImVec4(0.42f, 0.78f, 1.0f, 1.f), "%s", title);
		if (subtitle && subtitle[0])
		{
			ImGui::PushStyleColor(ImGuiCol_Text, ImGui::GetStyleColorVec4(ImGuiCol_TextDisabled));
			ImGui::TextWrapped("%s", subtitle);
			ImGui::PopStyleColor();
		}
		ImGui::Spacing();
		ImGui::Separator();
		ImGui::Spacing();

		const std::string msg = fetcher.statusMessage();
		if (st == AssetFetcher::State::Downloading)
		{
			ImGui::TextWrapped("%s", msg.empty() ? "Downloading visual assets..." : msg.c_str());
			ImGui::Spacing();
			const int total = fetcher.totalFiles();
			const int done = fetcher.completedFiles();
			const float frac = fetcher.progress();
			if (total > 1 && done > 0)
			{
				char ov[64];
				std::snprintf(ov, sizeof(ov), "%d / %d files", done, total);
				ImGui::ProgressBar(frac, ImVec2(-1.f, 0.f), ov);
			}
			else
			{
				const float pulse = -float(ImGui::GetTime()) * 0.45f;
				const uint64_t bytes = fetcher.activeFileBytes();
				if (bytes >= (100u * 1024u))
				{
					char ov[64];
					std::snprintf(ov, sizeof(ov), "%.1f MB downloaded...", double(bytes) / (1024.0 * 1024.0));
					ImGui::ProgressBar(pulse, ImVec2(-1.f, 0.f), ov);
				}
				else
				{
					ImGui::ProgressBar(pulse, ImVec2(-1.f, 0.f), "Downloading...");
				}
			}
			ImGui::Spacing();
			ImGui::TextDisabled("Cached automatically in %s", AssetFetcher::cacheRoot(ctx.assetsDir).c_str());
		}
		else
		{
			ImGui::TextColored(ImVec4(0.95f, 0.42f, 0.38f, 1.f), "%s",
							   msg.empty() ? "Asset download failed." : msg.c_str());
			ImGui::Spacing();
			if (ImGui::Button("Retry Download", ImVec2(-1.f, 0.f))) onRetry();
		}
	}
	ImGui::End();
}

template <typename RetryFn>
inline void drawAssetDownloadSidebar(ExampleContext& ctx, AssetFetcher& fetcher, RetryFn&& onRetry)
{
	const auto st = fetcher.state();
	if (st == AssetFetcher::State::Ready)
	{
		ctx.requestRestart = true;
		return;
	}
	ImGui::Spacing();
	ImGui::Separator();
	if (st == AssetFetcher::State::Downloading)
	{
		ImGui::TextColored(ImVec4(0.42f, 0.78f, 1.0f, 1.f), "Downloading visual assets...");
		ImGui::TextWrapped("%s", fetcher.statusMessage().c_str());
	}
	else if (st == AssetFetcher::State::Failed)
	{
		ImGui::TextColored(ImVec4(0.95f, 0.42f, 0.38f, 1.f), "%s", fetcher.statusMessage().c_str());
		if (ImGui::Button("Retry Download", ImVec2(-1.f, 0.f))) onRetry();
	}
}
}  // namespace b4
