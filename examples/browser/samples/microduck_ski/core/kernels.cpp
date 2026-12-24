// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// tds_bake's generated CPU kernels of the duck, in float, on the freestanding <cmath> (shim/)
#ifdef _MSC_VER
#pragma fp_contract(off)
#endif
#define TDS_KERNELS_FLOAT
#include "gen/kernels_cpu.cpp"
