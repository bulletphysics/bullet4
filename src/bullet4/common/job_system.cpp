// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "bullet4/common/job_system.h"

#include <atomic>

namespace
{
std::atomic<b4_JobSystem*> g_externalJobSystem{nullptr};

struct StageAdapterCtx
{
	b4_StageBlockFn fn;
	void* userData;
	int stageIndex;
};

void runStageRange(int start, int end, int workerIndex, void* raw)
{
	const StageAdapterCtx* ctx = static_cast<const StageAdapterCtx*>(raw);
	for (int b = start; b < end; ++b)
	{
		ctx->fn(ctx->userData, ctx->stageIndex, b, workerIndex);
	}
}
}  // namespace

void b4_JobSystem::runStages(int numStages, const int* blocksPerStage, b4_StageBlockFn fn, void* userData)
{
	for (int s = 0; s < numStages; ++s)
	{
		const int n = blocksPerStage[s];
		if (n <= 0)
			continue;
		if (n == 1)
		{
			fn(userData, s, 0, 0);
			continue;
		}
		StageAdapterCtx ctx{fn, userData, s};
		parallelFor(n, 1, runStageRange, &ctx);
	}
}

void b4_SetJobSystem(b4_JobSystem* jobSystem)
{
	g_externalJobSystem.store(jobSystem, std::memory_order_release);
}

b4_JobSystem* b4_GetJobSystem()
{
	return g_externalJobSystem.load(std::memory_order_acquire);
}
