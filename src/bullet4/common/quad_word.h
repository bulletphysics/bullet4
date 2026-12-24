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

#ifndef B4_SIMD_QUADWORD_H
#define B4_SIMD_QUADWORD_H

#include "scalar.h"
#include "min_max.h"

#if defined(__CELLOS_LV2) && defined(__SPU__)
#include <altivec.h>
#endif

/**@brief The b4_QuadWord class is base class for b4_Vector3 and b4_Quaternion. 
 * Some issues under PS3 Linux with IBM 2.1 SDK, gcc compiler prevent from using aligned quadword.
 */
#ifndef USE_LIBSPE2
B4_ATTRIBUTE_ALIGNED16(class)
b4_QuadWord
#else
class b4_QuadWord
#endif
{
protected:
#if defined(__SPU__) && defined(__CELLOS_LV2__)
	union {
		vec_float4 mVec128;
		b4_Scalar m_floats[4];
	};

public:
	vec_float4 get128() const
	{
		return mVec128;
	}

#else  //__CELLOS_LV2__ __SPU__

#if defined(B4_USE_SSE) || defined(B4_USE_NEON)
public:
	union {
		b4_SimdFloat4 mVec128;
		b4_Scalar m_floats[4];
		struct
		{
			b4_Scalar x, y, z, w;
		};
	};

public:
	B4_FORCE_INLINE b4_SimdFloat4 get128() const
	{
		return mVec128;
	}
	B4_FORCE_INLINE void set128(b4_SimdFloat4 v128)
	{
		mVec128 = v128;
	}
#else
public:
	union {
		b4_Scalar m_floats[4];
		struct
		{
			b4_Scalar x, y, z, w;
		};
	};
#endif  // B4_USE_SSE

#endif  //__CELLOS_LV2__ __SPU__

public:
#if defined(B4_USE_SSE) || defined(B4_USE_NEON)

	// Set Vector
	B4_FORCE_INLINE b4_QuadWord(const b4_SimdFloat4 vec)
	{
		mVec128 = vec;
	}

	// Copy constructor
	B4_FORCE_INLINE b4_QuadWord(const b4_QuadWord& rhs)
	{
		mVec128 = rhs.mVec128;
	}

	// Assignment Operator
	B4_FORCE_INLINE b4_QuadWord&
	operator=(const b4_QuadWord& v)
	{
		mVec128 = v.mVec128;

		return *this;
	}

#endif

	/**@brief Return the x value */
	B4_FORCE_INLINE const b4_Scalar& getX() const { return m_floats[0]; }
	/**@brief Return the y value */
	B4_FORCE_INLINE const b4_Scalar& getY() const { return m_floats[1]; }
	/**@brief Return the z value */
	B4_FORCE_INLINE const b4_Scalar& getZ() const { return m_floats[2]; }
	/**@brief Set the x value */
	B4_FORCE_INLINE void setX(b4_Scalar _x) { m_floats[0] = _x; };
	/**@brief Set the y value */
	B4_FORCE_INLINE void setY(b4_Scalar _y) { m_floats[1] = _y; };
	/**@brief Set the z value */
	B4_FORCE_INLINE void setZ(b4_Scalar _z) { m_floats[2] = _z; };
	/**@brief Set the w value */
	B4_FORCE_INLINE void setW(b4_Scalar _w) { m_floats[3] = _w; };
	/**@brief Return the x value */

	//B4_FORCE_INLINE b4_Scalar&       operator[](int i)       { return (&m_floats[0])[i];	}
	//B4_FORCE_INLINE const b4_Scalar& operator[](int i) const { return (&m_floats[0])[i]; }
	///operator b4_Scalar*() replaces operator[], using implicit conversion. We added operator != and operator == to avoid pointer comparisons.
	B4_FORCE_INLINE operator b4_Scalar*() { return &m_floats[0]; }
	B4_FORCE_INLINE operator const b4_Scalar*() const { return &m_floats[0]; }

	B4_FORCE_INLINE bool operator==(const b4_QuadWord& other) const
	{
#ifdef B4_USE_SSE
		return (0xf == _mm_movemask_ps((__m128)_mm_cmpeq_ps(mVec128, other.mVec128)));
#else
		return ((m_floats[3] == other.m_floats[3]) &&
				(m_floats[2] == other.m_floats[2]) &&
				(m_floats[1] == other.m_floats[1]) &&
				(m_floats[0] == other.m_floats[0]));
#endif
	}

	B4_FORCE_INLINE bool operator!=(const b4_QuadWord& other) const
	{
		return !(*this == other);
	}

	/**@brief Set x,y,z and zero w 
   * @param x Value of x
   * @param y Value of y
   * @param z Value of z
   */
	B4_FORCE_INLINE void setValue(const b4_Scalar& _x, const b4_Scalar& _y, const b4_Scalar& _z)
	{
		m_floats[0] = _x;
		m_floats[1] = _y;
		m_floats[2] = _z;
		m_floats[3] = 0.f;
	}

	/*		void getValue(b4_Scalar *m) const 
		{
			m[0] = m_floats[0];
			m[1] = m_floats[1];
			m[2] = m_floats[2];
		}
*/
	/**@brief Set the values 
   * @param x Value of x
   * @param y Value of y
   * @param z Value of z
   * @param w Value of w
   */
	B4_FORCE_INLINE void setValue(const b4_Scalar& _x, const b4_Scalar& _y, const b4_Scalar& _z, const b4_Scalar& _w)
	{
		m_floats[0] = _x;
		m_floats[1] = _y;
		m_floats[2] = _z;
		m_floats[3] = _w;
	}
	/**@brief No initialization constructor */
	B4_FORCE_INLINE b4_QuadWord()
	//	:m_floats[0](b4_Scalar(0.)),m_floats[1](b4_Scalar(0.)),m_floats[2](b4_Scalar(0.)),m_floats[3](b4_Scalar(0.))
	{
	}

	/**@brief Three argument constructor (zeros w)
   * @param x Value of x
   * @param y Value of y
   * @param z Value of z
   */
	B4_FORCE_INLINE b4_QuadWord(const b4_Scalar& _x, const b4_Scalar& _y, const b4_Scalar& _z)
	{
		m_floats[0] = _x, m_floats[1] = _y, m_floats[2] = _z, m_floats[3] = 0.0f;
	}

	/**@brief Initializing constructor
   * @param x Value of x
   * @param y Value of y
   * @param z Value of z
   * @param w Value of w
   */
	B4_FORCE_INLINE b4_QuadWord(const b4_Scalar& _x, const b4_Scalar& _y, const b4_Scalar& _z, const b4_Scalar& _w)
	{
		m_floats[0] = _x, m_floats[1] = _y, m_floats[2] = _z, m_floats[3] = _w;
	}

	/**@brief Set each element to the max of the current values and the values of another b4_QuadWord
   * @param other The other b4_QuadWord to compare with 
   */
	B4_FORCE_INLINE void setMax(const b4_QuadWord& other)
	{
#ifdef B4_USE_SSE
		mVec128 = _mm_max_ps(mVec128, other.mVec128);
#elif defined(B4_USE_NEON)
		mVec128 = vmaxq_f32(mVec128, other.mVec128);
#else
		b4_SetMax(m_floats[0], other.m_floats[0]);
		b4_SetMax(m_floats[1], other.m_floats[1]);
		b4_SetMax(m_floats[2], other.m_floats[2]);
		b4_SetMax(m_floats[3], other.m_floats[3]);
#endif
	}
	/**@brief Set each element to the min of the current values and the values of another b4_QuadWord
   * @param other The other b4_QuadWord to compare with 
   */
	B4_FORCE_INLINE void setMin(const b4_QuadWord& other)
	{
#ifdef B4_USE_SSE
		mVec128 = _mm_min_ps(mVec128, other.mVec128);
#elif defined(B4_USE_NEON)
		mVec128 = vminq_f32(mVec128, other.mVec128);
#else
		b4_SetMin(m_floats[0], other.m_floats[0]);
		b4_SetMin(m_floats[1], other.m_floats[1]);
		b4_SetMin(m_floats[2], other.m_floats[2]);
		b4_SetMin(m_floats[3], other.m_floats[3]);
#endif
	}
};

#endif  //B4_SIMD_QUADWORD_H
