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

#ifndef B4_TRANSFORM_H
#define B4_TRANSFORM_H

#include "matrix3x3.h"

#ifdef B4_USE_DOUBLE_PRECISION
#define b4_TransformData b4_TransformDoubleData
#else
#define b4_TransformData b4_TransformFloatData
#endif

/**@brief The b4_Transform class supports rigid transforms with only translation and rotation and no scaling/shear.
 *It can be used in combination with b4_Vector3, b4_Quaternion and b4_Matrix3x3 linear algebra classes. */
B4_ATTRIBUTE_ALIGNED16(class)
b4_Transform
{
	///Storage for the rotation
	b4_Matrix3x3 m_basis;
	///Storage for the translation
	b4_Vector3 m_origin;

public:
	/**@brief No initialization constructor */
	b4_Transform() {}
	/**@brief Constructor from b4_Quaternion (optional b4_Vector3 )
   * @param q Rotation from quaternion 
   * @param c Translation from Vector (default 0,0,0) */
	explicit B4_FORCE_INLINE b4_Transform(const b4_Quaternion& q,
										 const b4_Vector3& c = b4_MakeVector3(b4_Scalar(0), b4_Scalar(0), b4_Scalar(0)))
		: m_basis(q),
		  m_origin(c)
	{
	}

	/**@brief Constructor from b4_Matrix3x3 (optional b4_Vector3)
   * @param b Rotation from Matrix 
   * @param c Translation from Vector default (0,0,0)*/
	explicit B4_FORCE_INLINE b4_Transform(const b4_Matrix3x3& b,
										 const b4_Vector3& c = b4_MakeVector3(b4_Scalar(0), b4_Scalar(0), b4_Scalar(0)))
		: m_basis(b),
		  m_origin(c)
	{
	}
	/**@brief Copy constructor */
	B4_FORCE_INLINE b4_Transform(const b4_Transform& other)
		: m_basis(other.m_basis),
		  m_origin(other.m_origin)
	{
	}
	/**@brief Assignment Operator */
	B4_FORCE_INLINE b4_Transform& operator=(const b4_Transform& other)
	{
		m_basis = other.m_basis;
		m_origin = other.m_origin;
		return *this;
	}

	/**@brief Set the current transform as the value of the product of two transforms
   * @param t1 Transform 1
   * @param t2 Transform 2
   * This = Transform1 * Transform2 */
	B4_FORCE_INLINE void mult(const b4_Transform& t1, const b4_Transform& t2)
	{
		m_basis = t1.m_basis * t2.m_basis;
		m_origin = t1(t2.m_origin);
	}

	/*		void multInverseLeft(const b4_Transform& t1, const b4_Transform& t2) {
			b4_Vector3 v = t2.m_origin - t1.m_origin;
			m_basis = b4_MultTransposeLeft(t1.m_basis, t2.m_basis);
			m_origin = v * t1.m_basis;
		}
		*/

	/**@brief Return the transform of the vector */
	B4_FORCE_INLINE b4_Vector3 operator()(const b4_Vector3& x) const
	{
		return x.dot3(m_basis[0], m_basis[1], m_basis[2]) + m_origin;
	}

	/**@brief Return the transform of the vector */
	B4_FORCE_INLINE b4_Vector3 operator*(const b4_Vector3& x) const
	{
		return (*this)(x);
	}

	/**@brief Return the transform of the b4_Quaternion */
	B4_FORCE_INLINE b4_Quaternion operator*(const b4_Quaternion& q) const
	{
		return getRotation() * q;
	}

	/**@brief Return the basis matrix for the rotation */
	B4_FORCE_INLINE b4_Matrix3x3& getBasis() { return m_basis; }
	/**@brief Return the basis matrix for the rotation */
	B4_FORCE_INLINE const b4_Matrix3x3& getBasis() const { return m_basis; }

	/**@brief Return the origin vector translation */
	B4_FORCE_INLINE b4_Vector3& getOrigin() { return m_origin; }
	/**@brief Return the origin vector translation */
	B4_FORCE_INLINE const b4_Vector3& getOrigin() const { return m_origin; }

	/**@brief Return a quaternion representing the rotation */
	b4_Quaternion getRotation() const
	{
		b4_Quaternion q;
		m_basis.getRotation(q);
		return q;
	}

	/**@brief Set from an array 
   * @param m A pointer to a 15 element array (12 rotation(row major padded on the right by 1), and 3 translation */
	void setFromOpenGLMatrix(const b4_Scalar* m)
	{
		m_basis.setFromOpenGLSubMatrix(m);
		m_origin.setValue(m[12], m[13], m[14]);
	}

	/**@brief Fill an array representation
   * @param m A pointer to a 15 element array (12 rotation(row major padded on the right by 1), and 3 translation */
	void getOpenGLMatrix(b4_Scalar * m) const
	{
		m_basis.getOpenGLSubMatrix(m);
		m[12] = m_origin.getX();
		m[13] = m_origin.getY();
		m[14] = m_origin.getZ();
		m[15] = b4_Scalar(1.0);
	}

	/**@brief Set the translational element
   * @param origin The vector to set the translation to */
	B4_FORCE_INLINE void setOrigin(const b4_Vector3& origin)
	{
		m_origin = origin;
	}

	B4_FORCE_INLINE b4_Vector3 invXform(const b4_Vector3& inVec) const;

	/**@brief Set the rotational element by b4_Matrix3x3 */
	B4_FORCE_INLINE void setBasis(const b4_Matrix3x3& basis)
	{
		m_basis = basis;
	}

	/**@brief Set the rotational element by b4_Quaternion */
	B4_FORCE_INLINE void setRotation(const b4_Quaternion& q)
	{
		m_basis.setRotation(q);
	}

	/**@brief Set this transformation to the identity */
	void setIdentity()
	{
		m_basis.setIdentity();
		m_origin.setValue(b4_Scalar(0.0), b4_Scalar(0.0), b4_Scalar(0.0));
	}

	/**@brief Multiply this Transform by another(this = this * another) 
   * @param t The other transform */
	b4_Transform& operator*=(const b4_Transform& t)
	{
		m_origin += m_basis * t.m_origin;
		m_basis *= t.m_basis;
		return *this;
	}

	/**@brief Return the inverse of this transform */
	b4_Transform inverse() const
	{
		b4_Matrix3x3 inv = m_basis.transpose();
		return b4_Transform(inv, inv * -m_origin);
	}

	/**@brief Return the inverse of this transform times the other transform
   * @param t The other transform 
   * return this.inverse() * the other */
	b4_Transform inverseTimes(const b4_Transform& t) const;

	/**@brief Return the product of this transform and the other */
	b4_Transform operator*(const b4_Transform& t) const;

	/**@brief Return an identity transform */
	static const b4_Transform& getIdentity()
	{
		static const b4_Transform identityTransform(b4_Matrix3x3::getIdentity());
		return identityTransform;
	}

	void serialize(struct b4_TransformData & dataOut) const;

	void serializeFloat(struct b4_TransformFloatData & dataOut) const;

	void deSerialize(const struct b4_TransformData& dataIn);

	void deSerializeDouble(const struct b4_TransformDoubleData& dataIn);

	void deSerializeFloat(const struct b4_TransformFloatData& dataIn);
};

B4_FORCE_INLINE b4_Vector3
b4_Transform::invXform(const b4_Vector3& inVec) const
{
	b4_Vector3 v = inVec - m_origin;
	return (m_basis.transpose() * v);
}

B4_FORCE_INLINE b4_Transform
b4_Transform::inverseTimes(const b4_Transform& t) const
{
	b4_Vector3 v = t.getOrigin() - m_origin;
	return b4_Transform(m_basis.transposeTimes(t.m_basis),
					   v * m_basis);
}

B4_FORCE_INLINE b4_Transform
	b4_Transform::operator*(const b4_Transform& t) const
{
	return b4_Transform(m_basis * t.m_basis,
					   (*this)(t.m_origin));
}

/**@brief Test if two transforms have all elements equal */
B4_FORCE_INLINE bool operator==(const b4_Transform& t1, const b4_Transform& t2)
{
	return (t1.getBasis() == t2.getBasis() &&
			t1.getOrigin() == t2.getOrigin());
}

///for serialization
struct b4_TransformFloatData
{
	b4_Matrix3x3FloatData m_basis;
	b4_Vector3FloatData m_origin;
};

struct b4_TransformDoubleData
{
	b4_Matrix3x3DoubleData m_basis;
	b4_Vector3DoubleData m_origin;
};

B4_FORCE_INLINE void b4_Transform::serialize(b4_TransformData& dataOut) const
{
	m_basis.serialize(dataOut.m_basis);
	m_origin.serialize(dataOut.m_origin);
}

B4_FORCE_INLINE void b4_Transform::serializeFloat(b4_TransformFloatData& dataOut) const
{
	m_basis.serializeFloat(dataOut.m_basis);
	m_origin.serializeFloat(dataOut.m_origin);
}

B4_FORCE_INLINE void b4_Transform::deSerialize(const b4_TransformData& dataIn)
{
	m_basis.deSerialize(dataIn.m_basis);
	m_origin.deSerialize(dataIn.m_origin);
}

B4_FORCE_INLINE void b4_Transform::deSerializeFloat(const b4_TransformFloatData& dataIn)
{
	m_basis.deSerializeFloat(dataIn.m_basis);
	m_origin.deSerializeFloat(dataIn.m_origin);
}

B4_FORCE_INLINE void b4_Transform::deSerializeDouble(const b4_TransformDoubleData& dataIn)
{
	m_basis.deSerializeDouble(dataIn.m_basis);
	m_origin.deSerializeDouble(dataIn.m_origin);
}

#endif  //B4_TRANSFORM_H
