// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0



#ifndef B4_INERTIA_H
#define B4_INERTIA_H

#include "bullet4/common/shared/mat3x3.h"

struct b4_Inertia
{
	b4_Mat3x3 m_invInertiaWorld;
	b4_Mat3x3 m_initInvInertia;
};

#endif  //B4_INERTIA_H