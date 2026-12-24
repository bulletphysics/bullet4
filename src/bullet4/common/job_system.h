// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef B4_COMMON_JOB_SYSTEM_H
#define B4_COMMON_JOB_SYSTEM_H

/// Pluggable multi-core CPU job system interface for Bullet 4 (zero-STL, zero-exception).
///
/// Engines with their own thread pool / task scheduler (enkiTS, TBB, Jolt JobSystem,
/// Unreal TaskGraph, OpenMP, etc.) can implement b4_JobSystem and call b4_SetJobSystem(...)
/// so Bullet 4's CPU backend shares their existing worker threads with zero oversubscription.
/// Passing nullptr (the default) uses Bullet 4's built-in low-latency spin-wait pool.
using b4_ParallelForFn = void (*)(int start, int end, int workerIndex, void* userData);
using b4_StageBlockFn = void (*)(void* userData, int stageIndex, int blockIndex, int workerIndex);

class b4_JobSystem
{
public:
	virtual ~b4_JobSystem() {}

	/// Maximum number of concurrent workers available (must be >= 1).
	virtual int getWorkerCount() const = 0;

	/// Execute fn(start, end, workerIndex, userData) covering [0, count) in chunks of at least
	/// `grain` items. Must block until all chunks have completed. The calling thread should
	/// participate as a worker to avoid idle waiting.
	virtual void parallelFor(int count, int grain, b4_ParallelForFn fn, void* userData) = 0;

	/// Optional multi-stage persistent wave runner: runs `numStages` barrier-separated stages
	/// sequentially, parallelizing stage `s`'s `blocksPerStage[s]` blocks across workers.
	/// Default implementation delegates each stage with >1 block to parallelFor().
	virtual void runStages(int numStages, const int* blocksPerStage, b4_StageBlockFn fn, void* userData);
};

/// Install a process-wide external CPU job system (not owned; must outlive Bullet 4 usage).
/// Pass nullptr to restore Bullet 4's built-in spin-wait thread pool.
void b4_SetJobSystem(b4_JobSystem* jobSystem);

/// Returns the currently installed external CPU job system, or nullptr if using the built-in pool.
b4_JobSystem* b4_GetJobSystem();

#endif  // B4_COMMON_JOB_SYSTEM_H
