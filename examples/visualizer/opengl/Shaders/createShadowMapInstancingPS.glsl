#version 330
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

precision highp float;


layout(location = 0) out float fragmentdepth;

void main(void)
{
	fragmentdepth = gl_FragCoord.z;
}
