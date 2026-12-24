/*
Copyright (c) 2003-2013 Gino van den Bergen / Erwin Coumans  http://bulletphysics.org

This software is provided 'as-is', without any express or implied warranty.
In no event will the authors be held liable for any damages arising from the use of this software.
Permission is granted to anyone to use this software for any purpose, 
including commercial applications, and to alter it and redistribute it freely, 
subject to the following restrictions:

1. The origin of this software must not be misrepresented; you must not claim that you wrote the original software. If you use this software in a product, an acknowledgment in the product documentation would be appreciated but is not required.
2. Altered source versions must be plainly marked as such, and must not be misrepresented as being the original software.
3. This notice may not be removed or altered from any source distribution.
*/

#ifndef B4_GEN_MINMAX_H
#define B4_GEN_MINMAX_H

#include "scalar.h"

template <class T>
B4_FORCE_INLINE const T& b4_Min(const T& a, const T& b)
{
	return a < b ? a : b;
}

template <class T>
B4_FORCE_INLINE const T& b4_Max(const T& a, const T& b)
{
	return a > b ? a : b;
}

template <class T>
B4_FORCE_INLINE const T& b4_Clamped(const T& a, const T& lb, const T& ub)
{
	return a < lb ? lb : (ub < a ? ub : a);
}

template <class T>
B4_FORCE_INLINE void b4_SetMin(T& a, const T& b)
{
	if (b < a)
	{
		a = b;
	}
}

template <class T>
B4_FORCE_INLINE void b4_SetMax(T& a, const T& b)
{
	if (a < b)
	{
		a = b;
	}
}

template <class T>
B4_FORCE_INLINE void b4_Clamp(T& a, const T& lb, const T& ub)
{
	if (a < lb)
	{
		a = lb;
	}
	else if (ub < a)
	{
		a = ub;
	}
}

#endif  //B4_GEN_MINMAX_H
