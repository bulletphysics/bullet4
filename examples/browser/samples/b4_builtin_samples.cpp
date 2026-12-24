// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Built-in Bullet 4 Example Browser sample registry (CUDA, multi-threaded CPU, and WebAssembly).
// Explicit deterministic registration order keeps Robotics samples near the top, after the ski game that starts first (native; WebAssembly: Wuji Hand 2)
// and prevents static-library linkers from stripping self-registered translation units.
#include "b4_example.h"

namespace b4
{
#ifdef B4_HAVE_MICRODUCK_SKI
void registerMicroduckSkiSample();
#endif
void registerWujiHandSample();
void registerNvidiaDexSample();
void registerPiperImGuiSample();
void registerSpongeRubSample();
void registerMimicKitDeepMimicSample();
void registerPiperDeformableGraspSample();
void registerReducedDeformablesSample();
void registerVolumetricDeformablesSample();
void registerDeformableClothSample();
#ifdef B4_HAVE_MMP_PPO
void registerCartPoleSample();
#endif
void registerThinPlatesSample();
void registerSdfGearsSample();
void registerNistNutBoltSample();
void registerFormulaTerrainSample();
void registerDominoesAndCairnsSamples();
void registerPathTracerSamples();

void registerBuiltinExamples()
{
	static bool registered = false;
	if (registered) return;
	registered = true;

	// 0. The game of metamorphysics.ai (Default Startup, native builds)
#ifdef B4_HAVE_MICRODUCK_SKI
	registerMicroduckSkiSample();
#endif

	// 1. Robotics / Train & Enjoy
	registerWujiHandSample();
	registerNvidiaDexSample();
	registerPiperImGuiSample();
	registerSpongeRubSample();
	registerMimicKitDeepMimicSample();
#ifdef B4_HAVE_MMP_PPO
	registerCartPoleSample();
#endif

	// 2. Deformables (Bullet 3 ReducedDeformableDemo & DeformableDemo ports + Piper Grasp)
	registerPiperDeformableGraspSample();
	registerReducedDeformablesSample();
	registerVolumetricDeformablesSample();
	registerDeformableClothSample();

	// 2. Complex Shapes, Thin Plates (DAT + Speculative + Compounds) & SDF-DCD
	registerThinPlatesSample();
	registerSdfGearsSample();
	registerNistNutBoltSample();
	registerFormulaTerrainSample();

	// 3. Massive Scale Benchmarks (PEEL Dominoes Ring Grid, Convex Stone Cairns, Stress Stack)
	registerDominoesAndCairnsSamples();

	// 4. CUDA Path Tracer Showcase (built-in procedural + cached/downloadable archives)
	registerPathTracerSamples();
}

}  // namespace b4
