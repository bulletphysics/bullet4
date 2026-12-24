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

#ifndef B4_SIMD__QUATERNION_H_
#define B4_SIMD__QUATERNION_H_

#include "vector3.h"
#include "quad_word.h"

#ifdef B4_USE_SSE

const __m128 B4_ATTRIBUTE_ALIGNED16(b4_vOnes) = {1.0f, 1.0f, 1.0f, 1.0f};

#endif

#if defined(B4_USE_SSE) || defined(B4_USE_NEON)

const b4_SimdFloat4 B4_ATTRIBUTE_ALIGNED16(b4_vQInv) = {-0.0f, -0.0f, -0.0f, +0.0f};
const b4_SimdFloat4 B4_ATTRIBUTE_ALIGNED16(b4_vPPPM) = {+0.0f, +0.0f, +0.0f, -0.0f};

#endif

/**@brief The b4_Quaternion implements quaternion to perform linear algebra rotations in combination with b4_Matrix3x3, b4_Vector3 and b4_Transform. */
class b4_Quaternion : public b4_QuadWord
{
public:
	/**@brief No initialization constructor */
	b4_Quaternion() {}

#if (defined(B4_USE_SSE_IN_API) && defined(B4_USE_SSE)) || defined(B4_USE_NEON)
	// Set Vector
	B4_FORCE_INLINE b4_Quaternion(const b4_SimdFloat4 vec)
	{
		mVec128 = vec;
	}

	// Copy constructor
	B4_FORCE_INLINE b4_Quaternion(const b4_Quaternion& rhs)
	{
		mVec128 = rhs.mVec128;
	}

	// Assignment Operator
	B4_FORCE_INLINE b4_Quaternion&
	operator=(const b4_Quaternion& v)
	{
		mVec128 = v.mVec128;

		return *this;
	}

#endif

	//		template <typename b4_Scalar>
	//		explicit Quaternion(const b4_Scalar *v) : Tuple4<b4_Scalar>(v) {}
	/**@brief Constructor from scalars */
	b4_Quaternion(const b4_Scalar& _x, const b4_Scalar& _y, const b4_Scalar& _z, const b4_Scalar& _w)
		: b4_QuadWord(_x, _y, _z, _w)
	{
		//b4_Assert(!((_x==1.f) && (_y==0.f) && (_z==0.f) && (_w==0.f)));
	}
	/**@brief Axis angle Constructor
   * @param axis The axis which the rotation is around
   * @param angle The magnitude of the rotation around the angle (Radians) */
	b4_Quaternion(const b4_Vector3& _axis, const b4_Scalar& _angle)
	{
		setRotation(_axis, _angle);
	}
	/**@brief Constructor from Euler angles
   * @param yaw Angle around Y unless B4_EULER_DEFAULT_ZYX defined then Z
   * @param pitch Angle around X unless B4_EULER_DEFAULT_ZYX defined then Y
   * @param roll Angle around Z unless B4_EULER_DEFAULT_ZYX defined then X */
	b4_Quaternion(const b4_Scalar& yaw, const b4_Scalar& pitch, const b4_Scalar& roll)
	{
#ifndef B4_EULER_DEFAULT_ZYX
		setEuler(yaw, pitch, roll);
#else
		setEulerZYX(yaw, pitch, roll);
#endif
	}
	/**@brief Set the rotation using axis angle notation 
   * @param axis The axis around which to rotate
   * @param angle The magnitude of the rotation in Radians */
	void setRotation(const b4_Vector3& axis1, const b4_Scalar& _angle)
	{
		b4_Vector3 axis = axis1;
		axis.safeNormalize();
		
		b4_Scalar d = axis.length();
		b4_Assert(d != b4_Scalar(0.0));
		if (d < B4_EPSILON)
		{
			setValue(0, 0, 0, 1);
		}
		else
		{
			b4_Scalar s = b4_Sin(_angle * b4_Scalar(0.5)) / d;
			setValue(axis.getX() * s, axis.getY() * s, axis.getZ() * s,
				b4_Cos(_angle * b4_Scalar(0.5)));
		}
	}
	/**@brief Set the quaternion using Euler angles
   * @param yaw Angle around Y
   * @param pitch Angle around X
   * @param roll Angle around Z */
	void setEuler(const b4_Scalar& yaw, const b4_Scalar& pitch, const b4_Scalar& roll)
	{
		b4_Scalar halfYaw = b4_Scalar(yaw) * b4_Scalar(0.5);
		b4_Scalar halfPitch = b4_Scalar(pitch) * b4_Scalar(0.5);
		b4_Scalar halfRoll = b4_Scalar(roll) * b4_Scalar(0.5);
		b4_Scalar cosYaw = b4_Cos(halfYaw);
		b4_Scalar sinYaw = b4_Sin(halfYaw);
		b4_Scalar cosPitch = b4_Cos(halfPitch);
		b4_Scalar sinPitch = b4_Sin(halfPitch);
		b4_Scalar cosRoll = b4_Cos(halfRoll);
		b4_Scalar sinRoll = b4_Sin(halfRoll);
		setValue(cosRoll * sinPitch * cosYaw + sinRoll * cosPitch * sinYaw,
				 cosRoll * cosPitch * sinYaw - sinRoll * sinPitch * cosYaw,
				 sinRoll * cosPitch * cosYaw - cosRoll * sinPitch * sinYaw,
				 cosRoll * cosPitch * cosYaw + sinRoll * sinPitch * sinYaw);
	}

	/**@brief Set the quaternion using euler angles 
   * @param yaw Angle around Z
   * @param pitch Angle around Y
   * @param roll Angle around X */
	void setEulerZYX(const b4_Scalar& yawZ, const b4_Scalar& pitchY, const b4_Scalar& rollX)
	{
		b4_Scalar halfYaw = b4_Scalar(yawZ) * b4_Scalar(0.5);
		b4_Scalar halfPitch = b4_Scalar(pitchY) * b4_Scalar(0.5);
		b4_Scalar halfRoll = b4_Scalar(rollX) * b4_Scalar(0.5);
		b4_Scalar cosYaw = b4_Cos(halfYaw);
		b4_Scalar sinYaw = b4_Sin(halfYaw);
		b4_Scalar cosPitch = b4_Cos(halfPitch);
		b4_Scalar sinPitch = b4_Sin(halfPitch);
		b4_Scalar cosRoll = b4_Cos(halfRoll);
		b4_Scalar sinRoll = b4_Sin(halfRoll);
		setValue(sinRoll * cosPitch * cosYaw - cosRoll * sinPitch * sinYaw,   //x
				 cosRoll * sinPitch * cosYaw + sinRoll * cosPitch * sinYaw,   //y
				 cosRoll * cosPitch * sinYaw - sinRoll * sinPitch * cosYaw,   //z
				 cosRoll * cosPitch * cosYaw + sinRoll * sinPitch * sinYaw);  //formerly yzx
		normalize();
	}

	/**@brief Get the euler angles from this quaternion
	   * @param yaw Angle around Z
	   * @param pitch Angle around Y
	   * @param roll Angle around X */
	void getEulerZYX(b4_Scalar& yawZ, b4_Scalar& pitchY, b4_Scalar& rollX) const
	{
		b4_Scalar squ;
		b4_Scalar sqx;
		b4_Scalar sqy;
		b4_Scalar sqz;
		b4_Scalar sarg;
		sqx = m_floats[0] * m_floats[0];
		sqy = m_floats[1] * m_floats[1];
		sqz = m_floats[2] * m_floats[2];
		squ = m_floats[3] * m_floats[3];
		rollX = b4_Atan2(2 * (m_floats[1] * m_floats[2] + m_floats[3] * m_floats[0]), squ - sqx - sqy + sqz);
		sarg = b4_Scalar(-2.) * (m_floats[0] * m_floats[2] - m_floats[3] * m_floats[1]);
		pitchY = sarg <= b4_Scalar(-1.0) ? b4_Scalar(-0.5) * B4_PI : (sarg >= b4_Scalar(1.0) ? b4_Scalar(0.5) * B4_PI : b4_Asin(sarg));
		yawZ = b4_Atan2(2 * (m_floats[0] * m_floats[1] + m_floats[3] * m_floats[2]), squ + sqx - sqy - sqz);
	}

	/**@brief Add two quaternions
   * @param q The quaternion to add to this one */
	B4_FORCE_INLINE b4_Quaternion& operator+=(const b4_Quaternion& q)
	{
#if defined(B4_USE_SSE_IN_API) && defined(B4_USE_SSE)
		mVec128 = _mm_add_ps(mVec128, q.mVec128);
#elif defined(B4_USE_NEON)
		mVec128 = vaddq_f32(mVec128, q.mVec128);
#else
		m_floats[0] += q.getX();
		m_floats[1] += q.getY();
		m_floats[2] += q.getZ();
		m_floats[3] += q.m_floats[3];
#endif
		return *this;
	}

	/**@brief Subtract out a quaternion
   * @param q The quaternion to subtract from this one */
	b4_Quaternion& operator-=(const b4_Quaternion& q)
	{
#if defined(B4_USE_SSE_IN_API) && defined(B4_USE_SSE)
		mVec128 = _mm_sub_ps(mVec128, q.mVec128);
#elif defined(B4_USE_NEON)
		mVec128 = vsubq_f32(mVec128, q.mVec128);
#else
		m_floats[0] -= q.getX();
		m_floats[1] -= q.getY();
		m_floats[2] -= q.getZ();
		m_floats[3] -= q.m_floats[3];
#endif
		return *this;
	}

	/**@brief Scale this quaternion
   * @param s The scalar to scale by */
	b4_Quaternion& operator*=(const b4_Scalar& s)
	{
#if defined(B4_USE_SSE_IN_API) && defined(B4_USE_SSE)
		__m128 vs = _mm_load_ss(&s);  //	(S 0 0 0)
		vs = b4_pshufd_ps(vs, 0);     //	(S S S S)
		mVec128 = _mm_mul_ps(mVec128, vs);
#elif defined(B4_USE_NEON)
		mVec128 = vmulq_n_f32(mVec128, s);
#else
		m_floats[0] *= s;
		m_floats[1] *= s;
		m_floats[2] *= s;
		m_floats[3] *= s;
#endif
		return *this;
	}

	/**@brief Multiply this quaternion by q on the right
   * @param q The other quaternion 
   * Equivilant to this = this * q */
	b4_Quaternion& operator*=(const b4_Quaternion& q)
	{
#if defined(B4_USE_SSE_IN_API) && defined(B4_USE_SSE)
		__m128 vQ2 = q.get128();

		__m128 A1 = b4_pshufd_ps(mVec128, B4_SHUFFLE(0, 1, 2, 0));
		__m128 B1 = b4_pshufd_ps(vQ2, B4_SHUFFLE(3, 3, 3, 0));

		A1 = A1 * B1;

		__m128 A2 = b4_pshufd_ps(mVec128, B4_SHUFFLE(1, 2, 0, 1));
		__m128 B2 = b4_pshufd_ps(vQ2, B4_SHUFFLE(2, 0, 1, 1));

		A2 = A2 * B2;

		B1 = b4_pshufd_ps(mVec128, B4_SHUFFLE(2, 0, 1, 2));
		B2 = b4_pshufd_ps(vQ2, B4_SHUFFLE(1, 2, 0, 2));

		B1 = B1 * B2;  //	A3 *= B3

		mVec128 = b4_splat_ps(mVec128, 3);  //	A0
		mVec128 = mVec128 * vQ2;            //	A0 * B0

		A1 = A1 + A2;                  //	AB12
		mVec128 = mVec128 - B1;        //	AB03 = AB0 - AB3
		A1 = _mm_xor_ps(A1, b4_vPPPM);  //	change sign of the last element
		mVec128 = mVec128 + A1;        //	AB03 + AB12

#elif defined(B4_USE_NEON)

		float32x4_t vQ1 = mVec128;
		float32x4_t vQ2 = q.get128();
		float32x4_t A0, A1, B1, A2, B2, A3, B3;
		float32x2_t vQ1zx, vQ2wx, vQ1yz, vQ2zx, vQ2yz, vQ2xz;

		{
			float32x2x2_t tmp;
			tmp = vtrn_f32(vget_high_f32(vQ1), vget_low_f32(vQ1));  // {z x}, {w y}
			vQ1zx = tmp.val[0];

			tmp = vtrn_f32(vget_high_f32(vQ2), vget_low_f32(vQ2));  // {z x}, {w y}
			vQ2zx = tmp.val[0];
		}
		vQ2wx = vext_f32(vget_high_f32(vQ2), vget_low_f32(vQ2), 1);

		vQ1yz = vext_f32(vget_low_f32(vQ1), vget_high_f32(vQ1), 1);

		vQ2yz = vext_f32(vget_low_f32(vQ2), vget_high_f32(vQ2), 1);
		vQ2xz = vext_f32(vQ2zx, vQ2zx, 1);

		A1 = vcombine_f32(vget_low_f32(vQ1), vQ1zx);                     // X Y  z x
		B1 = vcombine_f32(vdup_lane_f32(vget_high_f32(vQ2), 1), vQ2wx);  // W W  W X

		A2 = vcombine_f32(vQ1yz, vget_low_f32(vQ1));
		B2 = vcombine_f32(vQ2zx, vdup_lane_f32(vget_low_f32(vQ2), 1));

		A3 = vcombine_f32(vQ1zx, vQ1yz);  // Z X Y Z
		B3 = vcombine_f32(vQ2yz, vQ2xz);  // Y Z x z

		A1 = vmulq_f32(A1, B1);
		A2 = vmulq_f32(A2, B2);
		A3 = vmulq_f32(A3, B3);                           //	A3 *= B3
		A0 = vmulq_lane_f32(vQ2, vget_high_f32(vQ1), 1);  //	A0 * B0

		A1 = vaddq_f32(A1, A2);  //	AB12 = AB1 + AB2
		A0 = vsubq_f32(A0, A3);  //	AB03 = AB0 - AB3

		//	change the sign of the last element
		A1 = (b4_SimdFloat4)veorq_s32((int32x4_t)A1, (int32x4_t)b4_vPPPM);
		A0 = vaddq_f32(A0, A1);  //	AB03 + AB12

		mVec128 = A0;
#else
		setValue(
			m_floats[3] * q.getX() + m_floats[0] * q.m_floats[3] + m_floats[1] * q.getZ() - m_floats[2] * q.getY(),
			m_floats[3] * q.getY() + m_floats[1] * q.m_floats[3] + m_floats[2] * q.getX() - m_floats[0] * q.getZ(),
			m_floats[3] * q.getZ() + m_floats[2] * q.m_floats[3] + m_floats[0] * q.getY() - m_floats[1] * q.getX(),
			m_floats[3] * q.m_floats[3] - m_floats[0] * q.getX() - m_floats[1] * q.getY() - m_floats[2] * q.getZ());
#endif
		return *this;
	}
	/**@brief Return the dot product between this quaternion and another
   * @param q The other quaternion */
	b4_Scalar dot(const b4_Quaternion& q) const
	{
#if defined(B4_USE_SSE_IN_API) && defined(B4_USE_SSE)
		__m128 vd;

		vd = _mm_mul_ps(mVec128, q.mVec128);

		__m128 t = _mm_movehl_ps(vd, vd);
		vd = _mm_add_ps(vd, t);
		t = _mm_shuffle_ps(vd, vd, 0x55);
		vd = _mm_add_ss(vd, t);

		return _mm_cvtss_f32(vd);
#elif defined(B4_USE_NEON)
		float32x4_t vd = vmulq_f32(mVec128, q.mVec128);
		float32x2_t x = vpadd_f32(vget_low_f32(vd), vget_high_f32(vd));
		x = vpadd_f32(x, x);
		return vget_lane_f32(x, 0);
#else
		return m_floats[0] * q.getX() +
			   m_floats[1] * q.getY() +
			   m_floats[2] * q.getZ() +
			   m_floats[3] * q.m_floats[3];
#endif
	}

	/**@brief Return the length squared of the quaternion */
	b4_Scalar length2() const
	{
		return dot(*this);
	}

	/**@brief Return the length of the quaternion */
	b4_Scalar length() const
	{
		return b4_Sqrt(length2());
	}

	/**@brief Normalize the quaternion 
   * Such that x^2 + y^2 + z^2 +w^2 = 1 */
	b4_Quaternion& normalize()
	{
#if defined(B4_USE_SSE_IN_API) && defined(B4_USE_SSE)
		__m128 vd;

		vd = _mm_mul_ps(mVec128, mVec128);

		__m128 t = _mm_movehl_ps(vd, vd);
		vd = _mm_add_ps(vd, t);
		t = _mm_shuffle_ps(vd, vd, 0x55);
		vd = _mm_add_ss(vd, t);

		vd = _mm_sqrt_ss(vd);
		vd = _mm_div_ss(b4_vOnes, vd);
		vd = b4_pshufd_ps(vd, 0);  // splat
		mVec128 = _mm_mul_ps(mVec128, vd);

		return *this;
#else
		return *this /= length();
#endif
	}

	/**@brief Return a scaled version of this quaternion
   * @param s The scale factor */
	B4_FORCE_INLINE b4_Quaternion
	operator*(const b4_Scalar& s) const
	{
#if defined(B4_USE_SSE_IN_API) && defined(B4_USE_SSE)
		__m128 vs = _mm_load_ss(&s);  //	(S 0 0 0)
		vs = b4_pshufd_ps(vs, 0x00);  //	(S S S S)

		return b4_Quaternion(_mm_mul_ps(mVec128, vs));
#elif defined(B4_USE_NEON)
		return b4_Quaternion(vmulq_n_f32(mVec128, s));
#else
		return b4_Quaternion(getX() * s, getY() * s, getZ() * s, m_floats[3] * s);
#endif
	}

	/**@brief Return an inversely scaled versionof this quaternion
   * @param s The inverse scale factor */
	b4_Quaternion operator/(const b4_Scalar& s) const
	{
		b4_Assert(s != b4_Scalar(0.0));
		return *this * (b4_Scalar(1.0) / s);
	}

	/**@brief Inversely scale this quaternion
   * @param s The scale factor */
	b4_Quaternion& operator/=(const b4_Scalar& s)
	{
		b4_Assert(s != b4_Scalar(0.0));
		return *this *= b4_Scalar(1.0) / s;
	}

	/**@brief Return a normalized version of this quaternion */
	b4_Quaternion normalized() const
	{
		return *this / length();
	}
	/**@brief Return the angle between this quaternion and the other 
   * @param q The other quaternion */
	b4_Scalar angle(const b4_Quaternion& q) const
	{
		b4_Scalar s = b4_Sqrt(length2() * q.length2());
		b4_Assert(s != b4_Scalar(0.0));
		return b4_Acos(dot(q) / s);
	}
	/**@brief Return the angle of rotation represented by this quaternion */
	b4_Scalar getAngle() const
	{
		b4_Scalar s = b4_Scalar(2.) * b4_Acos(m_floats[3]);
		return s;
	}

	/**@brief Return the axis of the rotation represented by this quaternion */
	b4_Vector3 getAxis() const
	{
		b4_Scalar s_squared = 1.f - m_floats[3] * m_floats[3];

		if (s_squared < b4_Scalar(10.) * B4_EPSILON)  //Check for divide by zero
			return b4_MakeVector3(1.0, 0.0, 0.0);     // Arbitrary
		b4_Scalar s = 1.f / b4_Sqrt(s_squared);
		return b4_MakeVector3(m_floats[0] * s, m_floats[1] * s, m_floats[2] * s);
	}

	/**@brief Return the inverse of this quaternion */
	b4_Quaternion inverse() const
	{
#if defined(B4_USE_SSE_IN_API) && defined(B4_USE_SSE)
		return b4_Quaternion(_mm_xor_ps(mVec128, b4_vQInv));
#elif defined(B4_USE_NEON)
		return b4_Quaternion((b4_SimdFloat4)veorq_s32((int32x4_t)mVec128, (int32x4_t)b4_vQInv));
#else
		return b4_Quaternion(-m_floats[0], -m_floats[1], -m_floats[2], m_floats[3]);
#endif
	}

	/**@brief Return the sum of this quaternion and the other 
   * @param q2 The other quaternion */
	B4_FORCE_INLINE b4_Quaternion
	operator+(const b4_Quaternion& q2) const
	{
#if defined(B4_USE_SSE_IN_API) && defined(B4_USE_SSE)
		return b4_Quaternion(_mm_add_ps(mVec128, q2.mVec128));
#elif defined(B4_USE_NEON)
		return b4_Quaternion(vaddq_f32(mVec128, q2.mVec128));
#else
		const b4_Quaternion& q1 = *this;
		return b4_Quaternion(q1.getX() + q2.getX(), q1.getY() + q2.getY(), q1.getZ() + q2.getZ(), q1.m_floats[3] + q2.m_floats[3]);
#endif
	}

	/**@brief Return the difference between this quaternion and the other 
   * @param q2 The other quaternion */
	B4_FORCE_INLINE b4_Quaternion
	operator-(const b4_Quaternion& q2) const
	{
#if defined(B4_USE_SSE_IN_API) && defined(B4_USE_SSE)
		return b4_Quaternion(_mm_sub_ps(mVec128, q2.mVec128));
#elif defined(B4_USE_NEON)
		return b4_Quaternion(vsubq_f32(mVec128, q2.mVec128));
#else
		const b4_Quaternion& q1 = *this;
		return b4_Quaternion(q1.getX() - q2.getX(), q1.getY() - q2.getY(), q1.getZ() - q2.getZ(), q1.m_floats[3] - q2.m_floats[3]);
#endif
	}

	/**@brief Return the negative of this quaternion 
   * This simply negates each element */
	B4_FORCE_INLINE b4_Quaternion operator-() const
	{
#if defined(B4_USE_SSE_IN_API) && defined(B4_USE_SSE)
		return b4_Quaternion(_mm_xor_ps(mVec128, b4_vMzeroMask));
#elif defined(B4_USE_NEON)
		return b4_Quaternion((b4_SimdFloat4)veorq_s32((int32x4_t)mVec128, (int32x4_t)b4_vMzeroMask));
#else
		const b4_Quaternion& q2 = *this;
		return b4_Quaternion(-q2.getX(), -q2.getY(), -q2.getZ(), -q2.m_floats[3]);
#endif
	}
	/**@todo document this and it's use */
	B4_FORCE_INLINE b4_Quaternion farthest(const b4_Quaternion& qd) const
	{
		b4_Quaternion diff, sum;
		diff = *this - qd;
		sum = *this + qd;
		if (diff.dot(diff) > sum.dot(sum))
			return qd;
		return (-qd);
	}

	/**@todo document this and it's use */
	B4_FORCE_INLINE b4_Quaternion nearest(const b4_Quaternion& qd) const
	{
		b4_Quaternion diff, sum;
		diff = *this - qd;
		sum = *this + qd;
		if (diff.dot(diff) < sum.dot(sum))
			return qd;
		return (-qd);
	}

	/**@brief Return the quaternion which is the result of Spherical Linear Interpolation between this and the other quaternion
   * @param q The other quaternion to interpolate with 
   * @param t The ratio between this and q to interpolate.  If t = 0 the result is this, if t=1 the result is q.
   * Slerp interpolates assuming constant velocity.  */
	b4_Quaternion slerp(const b4_Quaternion& q, const b4_Scalar& t) const
	{
		b4_Scalar magnitude = b4_Sqrt(length2() * q.length2());
		b4_Assert(magnitude > b4_Scalar(0));

		b4_Scalar product = dot(q) / magnitude;
		if (b4_Fabs(product) < b4_Scalar(1))
		{
			// Take care of long angle case see http://en.wikipedia.org/wiki/Slerp
			const b4_Scalar sign = (product < 0) ? b4_Scalar(-1) : b4_Scalar(1);

			const b4_Scalar theta = b4_Acos(sign * product);
			const b4_Scalar s1 = b4_Sin(sign * t * theta);
			const b4_Scalar d = b4_Scalar(1.0) / b4_Sin(theta);
			const b4_Scalar s0 = b4_Sin((b4_Scalar(1.0) - t) * theta);

			return b4_Quaternion(
				(m_floats[0] * s0 + q.getX() * s1) * d,
				(m_floats[1] * s0 + q.getY() * s1) * d,
				(m_floats[2] * s0 + q.getZ() * s1) * d,
				(m_floats[3] * s0 + q.m_floats[3] * s1) * d);
		}
		else
		{
			return *this;
		}
	}

	static const b4_Quaternion& getIdentity()
	{
		static const b4_Quaternion identityQuat(b4_Scalar(0.), b4_Scalar(0.), b4_Scalar(0.), b4_Scalar(1.));
		return identityQuat;
	}

	B4_FORCE_INLINE const b4_Scalar& getW() const { return m_floats[3]; }
};

/**@brief Return the product of two quaternions */
B4_FORCE_INLINE b4_Quaternion
operator*(const b4_Quaternion& q1, const b4_Quaternion& q2)
{
#if defined(B4_USE_SSE_IN_API) && defined(B4_USE_SSE)
	__m128 vQ1 = q1.get128();
	__m128 vQ2 = q2.get128();
	__m128 A0, A1, B1, A2, B2;

	A1 = b4_pshufd_ps(vQ1, B4_SHUFFLE(0, 1, 2, 0));  // X Y  z x     //      vtrn
	B1 = b4_pshufd_ps(vQ2, B4_SHUFFLE(3, 3, 3, 0));  // W W  W X     // vdup vext

	A1 = A1 * B1;

	A2 = b4_pshufd_ps(vQ1, B4_SHUFFLE(1, 2, 0, 1));  // Y Z  X Y     // vext
	B2 = b4_pshufd_ps(vQ2, B4_SHUFFLE(2, 0, 1, 1));  // z x  Y Y     // vtrn vdup

	A2 = A2 * B2;

	B1 = b4_pshufd_ps(vQ1, B4_SHUFFLE(2, 0, 1, 2));  // z x Y Z      // vtrn vext
	B2 = b4_pshufd_ps(vQ2, B4_SHUFFLE(1, 2, 0, 2));  // Y Z x z      // vext vtrn

	B1 = B1 * B2;  //	A3 *= B3

	A0 = b4_splat_ps(vQ1, 3);  //	A0
	A0 = A0 * vQ2;             //	A0 * B0

	A1 = A1 + A2;  //	AB12
	A0 = A0 - B1;  //	AB03 = AB0 - AB3

	A1 = _mm_xor_ps(A1, b4_vPPPM);  //	change sign of the last element
	A0 = A0 + A1;                  //	AB03 + AB12

	return b4_Quaternion(A0);

#elif defined(B4_USE_NEON)

	float32x4_t vQ1 = q1.get128();
	float32x4_t vQ2 = q2.get128();
	float32x4_t A0, A1, B1, A2, B2, A3, B3;
	float32x2_t vQ1zx, vQ2wx, vQ1yz, vQ2zx, vQ2yz, vQ2xz;

	{
		float32x2x2_t tmp;
		tmp = vtrn_f32(vget_high_f32(vQ1), vget_low_f32(vQ1));  // {z x}, {w y}
		vQ1zx = tmp.val[0];

		tmp = vtrn_f32(vget_high_f32(vQ2), vget_low_f32(vQ2));  // {z x}, {w y}
		vQ2zx = tmp.val[0];
	}
	vQ2wx = vext_f32(vget_high_f32(vQ2), vget_low_f32(vQ2), 1);

	vQ1yz = vext_f32(vget_low_f32(vQ1), vget_high_f32(vQ1), 1);

	vQ2yz = vext_f32(vget_low_f32(vQ2), vget_high_f32(vQ2), 1);
	vQ2xz = vext_f32(vQ2zx, vQ2zx, 1);

	A1 = vcombine_f32(vget_low_f32(vQ1), vQ1zx);                     // X Y  z x
	B1 = vcombine_f32(vdup_lane_f32(vget_high_f32(vQ2), 1), vQ2wx);  // W W  W X

	A2 = vcombine_f32(vQ1yz, vget_low_f32(vQ1));
	B2 = vcombine_f32(vQ2zx, vdup_lane_f32(vget_low_f32(vQ2), 1));

	A3 = vcombine_f32(vQ1zx, vQ1yz);  // Z X Y Z
	B3 = vcombine_f32(vQ2yz, vQ2xz);  // Y Z x z

	A1 = vmulq_f32(A1, B1);
	A2 = vmulq_f32(A2, B2);
	A3 = vmulq_f32(A3, B3);                           //	A3 *= B3
	A0 = vmulq_lane_f32(vQ2, vget_high_f32(vQ1), 1);  //	A0 * B0

	A1 = vaddq_f32(A1, A2);  //	AB12 = AB1 + AB2
	A0 = vsubq_f32(A0, A3);  //	AB03 = AB0 - AB3

	//	change the sign of the last element
	A1 = (b4_SimdFloat4)veorq_s32((int32x4_t)A1, (int32x4_t)b4_vPPPM);
	A0 = vaddq_f32(A0, A1);  //	AB03 + AB12

	return b4_Quaternion(A0);

#else
	return b4_Quaternion(
		q1.getW() * q2.getX() + q1.getX() * q2.getW() + q1.getY() * q2.getZ() - q1.getZ() * q2.getY(),
		q1.getW() * q2.getY() + q1.getY() * q2.getW() + q1.getZ() * q2.getX() - q1.getX() * q2.getZ(),
		q1.getW() * q2.getZ() + q1.getZ() * q2.getW() + q1.getX() * q2.getY() - q1.getY() * q2.getX(),
		q1.getW() * q2.getW() - q1.getX() * q2.getX() - q1.getY() * q2.getY() - q1.getZ() * q2.getZ());
#endif
}

B4_FORCE_INLINE b4_Quaternion
operator*(const b4_Quaternion& q, const b4_Vector3& w)
{
#if defined(B4_USE_SSE_IN_API) && defined(B4_USE_SSE)
	__m128 vQ1 = q.get128();
	__m128 vQ2 = w.get128();
	__m128 A1, B1, A2, B2, A3, B3;

	A1 = b4_pshufd_ps(vQ1, B4_SHUFFLE(3, 3, 3, 0));
	B1 = b4_pshufd_ps(vQ2, B4_SHUFFLE(0, 1, 2, 0));

	A1 = A1 * B1;

	A2 = b4_pshufd_ps(vQ1, B4_SHUFFLE(1, 2, 0, 1));
	B2 = b4_pshufd_ps(vQ2, B4_SHUFFLE(2, 0, 1, 1));

	A2 = A2 * B2;

	A3 = b4_pshufd_ps(vQ1, B4_SHUFFLE(2, 0, 1, 2));
	B3 = b4_pshufd_ps(vQ2, B4_SHUFFLE(1, 2, 0, 2));

	A3 = A3 * B3;  //	A3 *= B3

	A1 = A1 + A2;                  //	AB12
	A1 = _mm_xor_ps(A1, b4_vPPPM);  //	change sign of the last element
	A1 = A1 - A3;                  //	AB123 = AB12 - AB3

	return b4_Quaternion(A1);

#elif defined(B4_USE_NEON)

	float32x4_t vQ1 = q.get128();
	float32x4_t vQ2 = w.get128();
	float32x4_t A1, B1, A2, B2, A3, B3;
	float32x2_t vQ1wx, vQ2zx, vQ1yz, vQ2yz, vQ1zx, vQ2xz;

	vQ1wx = vext_f32(vget_high_f32(vQ1), vget_low_f32(vQ1), 1);
	{
		float32x2x2_t tmp;

		tmp = vtrn_f32(vget_high_f32(vQ2), vget_low_f32(vQ2));  // {z x}, {w y}
		vQ2zx = tmp.val[0];

		tmp = vtrn_f32(vget_high_f32(vQ1), vget_low_f32(vQ1));  // {z x}, {w y}
		vQ1zx = tmp.val[0];
	}

	vQ1yz = vext_f32(vget_low_f32(vQ1), vget_high_f32(vQ1), 1);

	vQ2yz = vext_f32(vget_low_f32(vQ2), vget_high_f32(vQ2), 1);
	vQ2xz = vext_f32(vQ2zx, vQ2zx, 1);

	A1 = vcombine_f32(vdup_lane_f32(vget_high_f32(vQ1), 1), vQ1wx);  // W W  W X
	B1 = vcombine_f32(vget_low_f32(vQ2), vQ2zx);                     // X Y  z x

	A2 = vcombine_f32(vQ1yz, vget_low_f32(vQ1));
	B2 = vcombine_f32(vQ2zx, vdup_lane_f32(vget_low_f32(vQ2), 1));

	A3 = vcombine_f32(vQ1zx, vQ1yz);  // Z X Y Z
	B3 = vcombine_f32(vQ2yz, vQ2xz);  // Y Z x z

	A1 = vmulq_f32(A1, B1);
	A2 = vmulq_f32(A2, B2);
	A3 = vmulq_f32(A3, B3);  //	A3 *= B3

	A1 = vaddq_f32(A1, A2);  //	AB12 = AB1 + AB2

	//	change the sign of the last element
	A1 = (b4_SimdFloat4)veorq_s32((int32x4_t)A1, (int32x4_t)b4_vPPPM);

	A1 = vsubq_f32(A1, A3);  //	AB123 = AB12 - AB3

	return b4_Quaternion(A1);

#else
	return b4_Quaternion(
		q.getW() * w.getX() + q.getY() * w.getZ() - q.getZ() * w.getY(),
		q.getW() * w.getY() + q.getZ() * w.getX() - q.getX() * w.getZ(),
		q.getW() * w.getZ() + q.getX() * w.getY() - q.getY() * w.getX(),
		-q.getX() * w.getX() - q.getY() * w.getY() - q.getZ() * w.getZ());
#endif
}

B4_FORCE_INLINE b4_Quaternion
operator*(const b4_Vector3& w, const b4_Quaternion& q)
{
#if defined(B4_USE_SSE_IN_API) && defined(B4_USE_SSE)
	__m128 vQ1 = w.get128();
	__m128 vQ2 = q.get128();
	__m128 A1, B1, A2, B2, A3, B3;

	A1 = b4_pshufd_ps(vQ1, B4_SHUFFLE(0, 1, 2, 0));  // X Y  z x
	B1 = b4_pshufd_ps(vQ2, B4_SHUFFLE(3, 3, 3, 0));  // W W  W X

	A1 = A1 * B1;

	A2 = b4_pshufd_ps(vQ1, B4_SHUFFLE(1, 2, 0, 1));
	B2 = b4_pshufd_ps(vQ2, B4_SHUFFLE(2, 0, 1, 1));

	A2 = A2 * B2;

	A3 = b4_pshufd_ps(vQ1, B4_SHUFFLE(2, 0, 1, 2));
	B3 = b4_pshufd_ps(vQ2, B4_SHUFFLE(1, 2, 0, 2));

	A3 = A3 * B3;  //	A3 *= B3

	A1 = A1 + A2;                  //	AB12
	A1 = _mm_xor_ps(A1, b4_vPPPM);  //	change sign of the last element
	A1 = A1 - A3;                  //	AB123 = AB12 - AB3

	return b4_Quaternion(A1);

#elif defined(B4_USE_NEON)

	float32x4_t vQ1 = w.get128();
	float32x4_t vQ2 = q.get128();
	float32x4_t A1, B1, A2, B2, A3, B3;
	float32x2_t vQ1zx, vQ2wx, vQ1yz, vQ2zx, vQ2yz, vQ2xz;

	{
		float32x2x2_t tmp;

		tmp = vtrn_f32(vget_high_f32(vQ1), vget_low_f32(vQ1));  // {z x}, {w y}
		vQ1zx = tmp.val[0];

		tmp = vtrn_f32(vget_high_f32(vQ2), vget_low_f32(vQ2));  // {z x}, {w y}
		vQ2zx = tmp.val[0];
	}
	vQ2wx = vext_f32(vget_high_f32(vQ2), vget_low_f32(vQ2), 1);

	vQ1yz = vext_f32(vget_low_f32(vQ1), vget_high_f32(vQ1), 1);

	vQ2yz = vext_f32(vget_low_f32(vQ2), vget_high_f32(vQ2), 1);
	vQ2xz = vext_f32(vQ2zx, vQ2zx, 1);

	A1 = vcombine_f32(vget_low_f32(vQ1), vQ1zx);                     // X Y  z x
	B1 = vcombine_f32(vdup_lane_f32(vget_high_f32(vQ2), 1), vQ2wx);  // W W  W X

	A2 = vcombine_f32(vQ1yz, vget_low_f32(vQ1));
	B2 = vcombine_f32(vQ2zx, vdup_lane_f32(vget_low_f32(vQ2), 1));

	A3 = vcombine_f32(vQ1zx, vQ1yz);  // Z X Y Z
	B3 = vcombine_f32(vQ2yz, vQ2xz);  // Y Z x z

	A1 = vmulq_f32(A1, B1);
	A2 = vmulq_f32(A2, B2);
	A3 = vmulq_f32(A3, B3);  //	A3 *= B3

	A1 = vaddq_f32(A1, A2);  //	AB12 = AB1 + AB2

	//	change the sign of the last element
	A1 = (b4_SimdFloat4)veorq_s32((int32x4_t)A1, (int32x4_t)b4_vPPPM);

	A1 = vsubq_f32(A1, A3);  //	AB123 = AB12 - AB3

	return b4_Quaternion(A1);

#else
	return b4_Quaternion(
		+w.getX() * q.getW() + w.getY() * q.getZ() - w.getZ() * q.getY(),
		+w.getY() * q.getW() + w.getZ() * q.getX() - w.getX() * q.getZ(),
		+w.getZ() * q.getW() + w.getX() * q.getY() - w.getY() * q.getX(),
		-w.getX() * q.getX() - w.getY() * q.getY() - w.getZ() * q.getZ());
#endif
}

/**@brief Calculate the dot product between two quaternions */
B4_FORCE_INLINE b4_Scalar
b4_Dot(const b4_Quaternion& q1, const b4_Quaternion& q2)
{
	return q1.dot(q2);
}

/**@brief Return the length of a quaternion */
B4_FORCE_INLINE b4_Scalar
b4_Length(const b4_Quaternion& q)
{
	return q.length();
}

/**@brief Return the angle between two quaternions*/
B4_FORCE_INLINE b4_Scalar
b4_Angle(const b4_Quaternion& q1, const b4_Quaternion& q2)
{
	return q1.angle(q2);
}

/**@brief Return the inverse of a quaternion*/
B4_FORCE_INLINE b4_Quaternion
b4_Inverse(const b4_Quaternion& q)
{
	return q.inverse();
}

/**@brief Return the result of spherical linear interpolation betwen two quaternions 
 * @param q1 The first quaternion
 * @param q2 The second quaternion 
 * @param t The ration between q1 and q2.  t = 0 return q1, t=1 returns q2 
 * Slerp assumes constant velocity between positions. */
B4_FORCE_INLINE b4_Quaternion
b4_Slerp(const b4_Quaternion& q1, const b4_Quaternion& q2, const b4_Scalar& t)
{
	return q1.slerp(q2, t);
}

B4_FORCE_INLINE b4_Quaternion
b4_QuatMul(const b4_Quaternion& rot0, const b4_Quaternion& rot1)
{
	return rot0 * rot1;
}

B4_FORCE_INLINE b4_Quaternion
b4_QuatNormalized(const b4_Quaternion& orn)
{
	return orn.normalized();
}

B4_FORCE_INLINE b4_Vector3
b4_QuatRotate(const b4_Quaternion& rotation, const b4_Vector3& v)
{
	b4_Quaternion q = rotation * v;
	q *= rotation.inverse();
#if defined(B4_USE_SSE_IN_API) && defined(B4_USE_SSE)
	return b4_MakeVector3(_mm_and_ps(q.get128(), b4_vFFF0fMask));
#elif defined(B4_USE_NEON)
	return b4_MakeVector3((float32x4_t)vandq_s32((int32x4_t)q.get128(), b4_vFFF0Mask));
#else
	return b4_MakeVector3(q.getX(), q.getY(), q.getZ());
#endif
}

B4_FORCE_INLINE b4_Quaternion
b4_ShortestArcQuat(const b4_Vector3& v0, const b4_Vector3& v1)  // Game Programming Gems 2.10. make sure v0,v1 are normalized
{
	b4_Vector3 c = v0.cross(v1);
	b4_Scalar d = v0.dot(v1);

	if (d < -1.0 + B4_EPSILON)
	{
		b4_Vector3 n, unused;
		b4_PlaneSpace1(v0, n, unused);
		return b4_Quaternion(n.getX(), n.getY(), n.getZ(), 0.0f);  // just pick any vector that is orthogonal to v0
	}

	b4_Scalar s = b4_Sqrt((1.0f + d) * 2.0f);
	b4_Scalar rs = 1.0f / s;

	return b4_Quaternion(c.getX() * rs, c.getY() * rs, c.getZ() * rs, s * 0.5f);
}

B4_FORCE_INLINE b4_Quaternion
b4_ShortestArcQuatNormalize2(b4_Vector3& v0, b4_Vector3& v1)
{
	v0.normalize();
	v1.normalize();
	return b4_ShortestArcQuat(v0, v1);
}

#endif  //B4_SIMD__QUATERNION_H_
