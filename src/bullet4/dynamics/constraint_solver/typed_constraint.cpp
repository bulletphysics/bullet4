/*
Bullet Continuous Collision Detection and Physics Library
Copyright (c) 2003-2006 Erwin Coumans  https://bulletphysics.org

This software is provided 'as-is', without any express or implied warranty.
In no event will the authors be held liable for any damages arising from the use of this software.
Permission is granted to anyone to use this software for any purpose, 
including commercial applications, and to alter it and redistribute it freely, 
subject to the following restrictions:

1. The origin of this software must not be misrepresented; you must not claim that you wrote the original software. If you use this software in a product, an acknowledgment in the product documentation would be appreciated but is not required.
2. Altered source versions must be plainly marked as such, and must not be misrepresented as being the original software.
3. This notice may not be removed or altered from any source distribution.
*/

#include "typed_constraint.h"
//#include "bullet4/common/b4_Serializer.h"

#define B4_DEFAULT_DEBUGDRAW_SIZE b4_Scalar(0.3f)

b4_TypedConstraint::b4_TypedConstraint(b4_TypedConstraintType type, int rbA, int rbB)
	: b4_TypedObject(type),
	  m_userConstraintType(-1),
	  m_userConstraintPtr((void*)-1),
	  m_breakingImpulseThreshold(B4_INFINITY),
	  m_isEnabled(true),
	  m_needsFeedback(false),
	  m_overrideNumSolverIterations(-1),
	  m_rbA(rbA),
	  m_rbB(rbB),
	  m_appliedImpulse(b4_Scalar(0.)),
	  m_dbgDrawSize(B4_DEFAULT_DEBUGDRAW_SIZE),
	  m_jointFeedback(0)
{
}

b4_Scalar b4_TypedConstraint::getMotorFactor(b4_Scalar pos, b4_Scalar lowLim, b4_Scalar uppLim, b4_Scalar vel, b4_Scalar timeFact)
{
	if (lowLim > uppLim)
	{
		return b4_Scalar(1.0f);
	}
	else if (lowLim == uppLim)
	{
		return b4_Scalar(0.0f);
	}
	b4_Scalar lim_fact = b4_Scalar(1.0f);
	b4_Scalar delta_max = vel / timeFact;
	if (delta_max < b4_Scalar(0.0f))
	{
		if ((pos >= lowLim) && (pos < (lowLim - delta_max)))
		{
			lim_fact = (lowLim - pos) / delta_max;
		}
		else if (pos < lowLim)
		{
			lim_fact = b4_Scalar(0.0f);
		}
		else
		{
			lim_fact = b4_Scalar(1.0f);
		}
	}
	else if (delta_max > b4_Scalar(0.0f))
	{
		if ((pos <= uppLim) && (pos > (uppLim - delta_max)))
		{
			lim_fact = (uppLim - pos) / delta_max;
		}
		else if (pos > uppLim)
		{
			lim_fact = b4_Scalar(0.0f);
		}
		else
		{
			lim_fact = b4_Scalar(1.0f);
		}
	}
	else
	{
		lim_fact = b4_Scalar(0.0f);
	}
	return lim_fact;
}

void b4_AngularLimit::set(b4_Scalar low, b4_Scalar high, b4_Scalar _softness, b4_Scalar _biasFactor, b4_Scalar _relaxationFactor)
{
	m_halfRange = (high - low) / 2.0f;
	m_center = b4_NormalizeAngle(low + m_halfRange);
	m_softness = _softness;
	m_biasFactor = _biasFactor;
	m_relaxationFactor = _relaxationFactor;
}

void b4_AngularLimit::test(const b4_Scalar angle)
{
	m_correction = 0.0f;
	m_sign = 0.0f;
	m_solveLimit = false;

	if (m_halfRange >= 0.0f)
	{
		b4_Scalar deviation = b4_NormalizeAngle(angle - m_center);
		if (deviation < -m_halfRange)
		{
			m_solveLimit = true;
			m_correction = -(deviation + m_halfRange);
			m_sign = +1.0f;
		}
		else if (deviation > m_halfRange)
		{
			m_solveLimit = true;
			m_correction = m_halfRange - deviation;
			m_sign = -1.0f;
		}
	}
}

b4_Scalar b4_AngularLimit::getError() const
{
	return m_correction * m_sign;
}

void b4_AngularLimit::fit(b4_Scalar& angle) const
{
	if (m_halfRange > 0.0f)
	{
		b4_Scalar relativeAngle = b4_NormalizeAngle(angle - m_center);
		if (!b4_Equal(relativeAngle, m_halfRange))
		{
			if (relativeAngle > 0.0f)
			{
				angle = getHigh();
			}
			else
			{
				angle = getLow();
			}
		}
	}
}

b4_Scalar b4_AngularLimit::getLow() const
{
	return b4_NormalizeAngle(m_center - m_halfRange);
}

b4_Scalar b4_AngularLimit::getHigh() const
{
	return b4_NormalizeAngle(m_center + m_halfRange);
}
