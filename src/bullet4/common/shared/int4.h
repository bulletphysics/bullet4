// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef B4_INT4_H
#define B4_INT4_H

#ifdef __cplusplus

#include "bullet4/common/scalar.h"

B4_ATTRIBUTE_ALIGNED16(struct)
b4_UnsignedInt4
{
	B4_DECLARE_ALIGNED_ALLOCATOR();

	union {
		struct
		{
			unsigned int x, y, z, w;
		};
		struct
		{
			unsigned int s[4];
		};
	};
};

B4_ATTRIBUTE_ALIGNED16(struct)
b4_Int4
{
	B4_DECLARE_ALIGNED_ALLOCATOR();

	union {
		struct
		{
			int x, y, z, w;
		};
		struct
		{
			int s[4];
		};
	};
};

B4_FORCE_INLINE b4_Int4 b4_MakeInt4(int x, int y, int z, int w = 0)
{
	b4_Int4 v;
	v.s[0] = x;
	v.s[1] = y;
	v.s[2] = z;
	v.s[3] = w;
	return v;
}

B4_FORCE_INLINE b4_UnsignedInt4 b4_MakeUnsignedInt4(unsigned int x, unsigned int y, unsigned int z, unsigned int w = 0)
{
	b4_UnsignedInt4 v;
	v.s[0] = x;
	v.s[1] = y;
	v.s[2] = z;
	v.s[3] = w;
	return v;
}

#else

#define b4_UnsignedInt4 uint4
#define b4_Int4 int4
#define b4_MakeInt4 (int4)
#define b4_MakeUnsignedInt4 (uint4)

#endif  //__cplusplus

#endif  //B4_INT4_H
