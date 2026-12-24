// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "bullet4/extras/vehicle/raycast_vehicle.h"

#include "bullet4/collision/narrow_phase/raycast_info.h"
#include "bullet4/collision/narrow_phase/shared/rigid_body_data.h"
#include "bullet4/common/aligned_object_array.h"
#include "bullet4/common/quaternion.h"
#include "bullet4/rigidbody/gpu_rigid_body_pipeline_cuda.h"

#include <cmath>

namespace
{
const float kPi = 3.14159265358979323846f;
const float kTwoPi = 2.f * kPi;
const int kMaxDriveWheels = 4;

inline float clampf(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }
inline float maxf(float a, float b) { return a > b ? a : b; }
inline float minf(float a, float b) { return a < b ? a : b; }
inline bool isFinite3(const b4_Vector3& v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }

inline b4_Vector3 safeNormalized(const b4_Vector3& v, const b4_Vector3& fallback)
{
	const float l2 = v.length2();
	if (l2 > 1e-12f)
		return v * (1.f / b4_Sqrt(l2));
	return fallback;
}

inline b4_Vector3 negated(const b4_Vector3& v) { return b4_MakeVector3(-v.x, -v.y, -v.z); }

///	Inverse effective mass of the chassis at arm r along the unit direction d.
inline float chassisInvMassAlong(const b4_VehicleChassisState& c, const b4_Vector3& r, const b4_Vector3& d)
{
	const b4_Vector3 rxd = r.cross(d);
	return c.m_invMass + rxd.dot(c.m_invInertiaWorld * rxd);
}

inline b4_Vector3 chassisPointVelocity(const b4_VehicleChassisState& c, const b4_Vector3& r)
{
	return c.m_linVel + c.m_angVel.cross(r);
}

inline void applyChassisImpulse(b4_VehicleChassisState& c, const b4_Vector3& r, const b4_Vector3& impulse)
{
	c.m_linVel += impulse * c.m_invMass;
	c.m_angVel += c.m_invInertiaWorld * r.cross(impulse);
}

inline b4_Vector3 restCenterLocal(const b4_WheelConfig& cfg)
{
	return cfg.m_connectionPointLocal + cfg.m_suspensionDirLocal * cfg.m_suspensionRestLength;
}

///	PhysX smoothingFunction1: lateral stiffness vs normalised load, saturating at K = 3.
inline float latStiffnessSmoothing(float K)
{
	if (K <= 0.f)
		return 0.f;
	if (K >= 3.f)
		return 1.f;
	return K - K * K / 3.f + K * K * K / 27.f;
}

///	Limited-slip torque split between two wheels (or axles), as PhysX's splitTorque: when the faster one turns
///	more than `bias` times faster than the slower one, torque moves to the slower one.
void splitTorque(float w1, float w2, float bias, float defaultSplit, float& t1, float& t2)
{
	t1 = defaultSplit;
	t2 = 1.f - defaultSplit;
	const float a1 = b4_Fabs(w1);
	const float a2 = b4_Fabs(w2);
	if (w1 * w2 <= 0.f || (a1 < 1e-3f && a2 < 1e-3f))
		return;
	const float wMax = maxf(a1, a2);
	const float wMin = minf(a1, a2);
	const float delta = wMax - bias * wMin;
	const float deltaTorque = delta > 0.f ? delta / wMax : 0.f;
	const float f1 = (a1 >= a2) ? defaultSplit * (1.f - deltaTorque) : defaultSplit * (1.f + deltaTorque);
	const float f2 = (a1 >= a2) ? (1.f - defaultSplit) * (1.f + deltaTorque) : (1.f - defaultSplit) * (1.f - deltaTorque);
	const float sum = f1 + f2;
	if (sum > 1e-6f)
	{
		t1 = f1 / sum;
		t2 = f2 / sum;
	}
}

inline bool rayHitValid(const b4_RayHit& h) { return h.m_hitBody >= 0 && h.m_hitFraction < 1.f; }

inline b4_Vector3 toVector3(const b4_Float4& v) { return b4_MakeVector3(v.x, v.y, v.z); }
}  // namespace

///////////////////////////////////////////////////////////////////////////////

b4_RaycastVehicle::b4_RaycastVehicle(int chassisBodyIndex) : m_chassisBody(chassisBodyIndex) {}

int b4_RaycastVehicle::addWheel(const b4_WheelConfig& config)
{
	m_configs.push_back(config);
	b4_WheelState st;
	st.m_suspensionLength = config.m_suspensionRestLength;
	st.m_localPos = restCenterLocal(config);
	st.m_worldPos = st.m_localPos;
	m_states.push_back(st);
	m_work.push_back(WheelWork());
	if (m_configs.size() == 1)
		computeAxes();
	return (int)m_configs.size() - 1;
}

void b4_RaycastVehicle::setWheelConfig(int wheelIndex, const b4_WheelConfig& config)
{
	if (wheelIndex < 0 || wheelIndex >= getNumWheels())
		return;
	m_configs[(size_t)wheelIndex] = config;
	if (wheelIndex == 0)
		computeAxes();
}

void b4_RaycastVehicle::setSteering(int wheelIndex, float steerAngleRad)
{
	if (wheelIndex >= 0 && wheelIndex < (int)m_states.size())
		m_states[(size_t)wheelIndex].m_steerAngle = steerAngleRad;
}

void b4_RaycastVehicle::setEngineForce(int wheelIndex, float force)
{
	if (wheelIndex >= 0 && wheelIndex < (int)m_states.size())
		m_states[(size_t)wheelIndex].m_engineForce = force;
}

void b4_RaycastVehicle::setBrake(int wheelIndex, float force)
{
	if (wheelIndex >= 0 && wheelIndex < (int)m_states.size())
		m_states[(size_t)wheelIndex].m_brakeForce = force;
}

void b4_RaycastVehicle::computeAxes()
{
	if (m_configs.empty())
		return;
	const b4_WheelConfig& c = m_configs[0];
	m_upLocal = safeNormalized(negated(c.m_suspensionDirLocal), b4_MakeVector3(0.f, 1.f, 0.f));
	m_forwardLocal = safeNormalized(m_upLocal.cross(c.m_axleLocal), b4_MakeVector3(0.f, 0.f, -1.f));
}

float b4_RaycastVehicle::maxCompression(int i) const
{
	const b4_WheelConfig& cfg = m_configs[(size_t)i];
	return cfg.m_maxCompression >= 0.f ? cfg.m_maxCompression : maxf(cfg.m_suspensionRestLength, 0.f);
}

float b4_RaycastVehicle::wheelMOI(int i) const
{
	const b4_WheelConfig& cfg = m_configs[(size_t)i];
	if (cfg.m_wheelMOI > 0.f)
		return cfg.m_wheelMOI;
	return maxf(0.5f * cfg.m_wheelMass * cfg.m_wheelRadius * cfg.m_wheelRadius, 1e-3f);
}

bool b4_RaycastVehicle::setupDrive4W(const b4_VehicleDriveConfig& config)
{
	if (getNumWheels() < kMaxDriveWheels)
		return false;
	m_drive = config;
	if (m_drive.m_numGears < B4_VEHICLE_GEAR_FIRST + 1)
		m_drive.m_numGears = B4_VEHICLE_GEAR_FIRST + 1;
	if (m_drive.m_numGears > B4_VEHICLE_MAX_GEARS)
		m_drive.m_numGears = B4_VEHICLE_MAX_GEARS;
	if (m_drive.m_numTorqueCurvePoints < 1)
		m_drive.m_numTorqueCurvePoints = 1;
	if (m_drive.m_numTorqueCurvePoints > 8)
		m_drive.m_numTorqueCurvePoints = 8;
	m_drive.m_engineMOI = maxf(m_drive.m_engineMOI, 1e-3f);
	m_drive.m_engineMaxOmega = maxf(m_drive.m_engineMaxOmega, 1e-3f);
	m_hasDrive = true;
	m_currentGear = m_targetGear = B4_VEHICLE_GEAR_FIRST;
	m_gearSwitchTimer = 0.f;
	m_timeSinceShift = 0.f;
	m_engineOmega = 0.f;
	return true;
}

void b4_RaycastVehicle::setDriveInputs(float accel, float brake, float handbrake, float steer)
{
	m_accel = std::isfinite(accel) ? clampf(accel, 0.f, 1.f) : 0.f;
	m_brake = std::isfinite(brake) ? clampf(brake, 0.f, 1.f) : 0.f;
	m_handBrake = std::isfinite(handbrake) ? clampf(handbrake, 0.f, 1.f) : 0.f;
	m_steer = std::isfinite(steer) ? clampf(steer, -1.f, 1.f) : 0.f;
	m_steerInputSet = true;
}

void b4_RaycastVehicle::forceGearChange(int gear)
{
	const int numGears = m_hasDrive ? m_drive.m_numGears : B4_VEHICLE_GEAR_FIRST + 1;
	gear = gear < 0 ? 0 : (gear >= numGears ? numGears - 1 : gear);
	m_currentGear = m_targetGear = gear;
	m_gearSwitchTimer = 0.f;
	m_timeSinceShift = 0.f;
}

void b4_RaycastVehicle::setTargetGear(int gear)
{
	const int numGears = m_hasDrive ? m_drive.m_numGears : B4_VEHICLE_GEAR_FIRST + 1;
	m_targetGear = gear < 0 ? 0 : (gear >= numGears ? numGears - 1 : gear);
}

bool b4_RaycastVehicle::isInAir() const
{
	if (m_states.empty())
		return true;
	for (size_t i = 0; i < m_states.size(); ++i)
		if (m_states[i].m_inContact)
			return false;
	return true;
}

void b4_RaycastVehicle::setToRestState()
{
	for (size_t i = 0; i < m_states.size(); ++i)
	{
		b4_WheelState& st = m_states[i];
		st.m_omega = 0.f;
		st.m_rotationAngle = 0.f;
		st.m_longSlip = st.m_latSlip = 0.f;
		st.m_longForce = st.m_latForce = 0.f;
		st.m_inContact = false;  // no jounce speed across a reset (the next update re-casts)
		if (i < m_work.size())
			m_work[i].hasAnchor = false;
		if (m_configs[i].m_maxSteer != 0.f)
			st.m_steerAngle = 0.f;
	}
	m_accel = m_brake = m_handBrake = m_steer = 0.f;
	m_engineOmega = 0.f;
	m_currentGear = m_targetGear = B4_VEHICLE_GEAR_FIRST;
	m_gearSwitchTimer = 0.f;
	m_timeSinceShift = 0.f;
	m_forwardSpeed = m_sidewaysSpeed = 0.f;
}

float b4_RaycastVehicle::engineTorqueFactor(float x) const
{
	const int n = m_drive.m_numTorqueCurvePoints;
	const float* X = m_drive.m_torqueCurveX;
	const float* Y = m_drive.m_torqueCurveY;
	if (x <= X[0])
		return Y[0];
	for (int i = 1; i < n; ++i)
	{
		if (x <= X[i])
		{
			const float dx = X[i] - X[i - 1];
			const float t = dx > 1e-6f ? (x - X[i - 1]) / dx : 1.f;
			return Y[i - 1] + (Y[i] - Y[i - 1]) * t;
		}
	}
	return Y[n - 1];
}

void b4_RaycastVehicle::computeDiffRatios(const float* w, float* a, float* t) const
{
	for (int i = 0; i < kMaxDriveWheels; ++i)
		a[i] = t[i] = 0.f;
	const b4_VehicleDriveConfig& d = m_drive;
	const float fr = clampf(d.m_frontRearSplit, 0.f, 1.f);
	const float fl = clampf(d.m_frontLeftRightSplit, 0.f, 1.f);
	const float rl = clampf(d.m_rearLeftRightSplit, 0.f, 1.f);
	switch (d.m_differential)
	{
		case B4_VEHICLE_DIFF_LS_4WD:
		case B4_VEHICLE_DIFF_OPEN_4WD:
		{
			a[0] = fr * fl;
			a[1] = fr * (1.f - fl);
			a[2] = (1.f - fr) * rl;
			a[3] = (1.f - fr) * (1.f - rl);
			if (d.m_differential == B4_VEHICLE_DIFF_OPEN_4WD)
			{
				for (int i = 0; i < kMaxDriveWheels; ++i)
					t[i] = a[i];
			}
			else
			{
				float tf0, tf1, tr0, tr1, tF, tR;
				splitTorque(w[0], w[1], d.m_frontBias, fl, tf0, tf1);
				splitTorque(w[2], w[3], d.m_rearBias, rl, tr0, tr1);
				splitTorque(w[0] + w[1], w[2] + w[3], d.m_centreBias, fr, tF, tR);
				t[0] = tF * tf0;
				t[1] = tF * tf1;
				t[2] = tR * tr0;
				t[3] = tR * tr1;
			}
		}
		break;
		case B4_VEHICLE_DIFF_LS_FRONTWD:
		case B4_VEHICLE_DIFF_OPEN_FRONTWD:
			a[0] = fl;
			a[1] = 1.f - fl;
			if (d.m_differential == B4_VEHICLE_DIFF_LS_FRONTWD)
				splitTorque(w[0], w[1], d.m_frontBias, fl, t[0], t[1]);
			else
			{
				t[0] = a[0];
				t[1] = a[1];
			}
			break;
		case B4_VEHICLE_DIFF_LS_REARWD:
		case B4_VEHICLE_DIFF_OPEN_REARWD:
		default:
			a[2] = rl;
			a[3] = 1.f - rl;
			if (d.m_differential == B4_VEHICLE_DIFF_LS_REARWD)
				splitTorque(w[2], w[3], d.m_rearBias, rl, t[2], t[3]);
			else
			{
				t[2] = a[2];
				t[3] = a[3];
			}
			break;
	}
}

void b4_RaycastVehicle::computeSteerAngles()
{
	if (!m_steerInputSet)
		return;
	const int numW = getNumWheels();
	for (int i = 0; i < numW; ++i)
	{
		const b4_WheelConfig& cfg = m_configs[(size_t)i];
		if (cfg.m_maxSteer != 0.f)
			m_states[(size_t)i].m_steerAngle = m_steer * cfg.m_maxSteer;
	}

	//	Ackermann correction of the front pair (PhysX computeAckermannSteerAngles, with the inner wheel taken from
	//	the wheel positions): the inner wheel keeps the input angle, the outer one turns less.
	if (!m_hasDrive || numW < kMaxDriveWheels || m_steer == 0.f || m_drive.m_ackermannAccuracy <= 0.f)
		return;
	const b4_WheelConfig& c0 = m_configs[B4_VEHICLE_FRONT_LEFT];
	const b4_WheelConfig& c1 = m_configs[B4_VEHICLE_FRONT_RIGHT];
	if (c0.m_maxSteer == 0.f || c1.m_maxSteer == 0.f)
		return;
	const b4_Vector3 p0 = restCenterLocal(c0);
	const b4_Vector3 p1 = restCenterLocal(c1);
	const b4_Vector3 p2 = restCenterLocal(m_configs[B4_VEHICLE_REAR_LEFT]);
	const b4_Vector3 p3 = restCenterLocal(m_configs[B4_VEHICLE_REAR_RIGHT]);
	const b4_Vector3 side = safeNormalized(m_upLocal.cross(m_forwardLocal), b4_MakeVector3(1.f, 0.f, 0.f));
	const float axleSeparation = b4_Fabs(((p0 + p1) * 0.5f - (p2 + p3) * 0.5f).dot(m_forwardLocal));
	const float width = b4_Fabs((p0 - p1).dot(side));
	if (axleSeparation < 1e-3f || width < 1e-3f)
		return;
	const float delta = m_steer * c0.m_maxSteer;
	const float inner = minf(b4_Fabs(delta), 0.5f * kPi - 1e-3f);
	const float tanInner = b4_Sin(inner) / b4_Cos(inner);
	if (tanInner < 1e-6f)
		return;
	const float outerPerfect = b4_Atan(axleSeparation / (width + axleSeparation / tanInner));
	const float outer = inner + clampf(m_drive.m_ackermannAccuracy, 0.f, 1.f) * (outerPerfect - inner);
	const float sign = delta > 0.f ? 1.f : -1.f;
	//	A positive angle turns towards `side`: the inner wheel is the one further along it.
	const bool wheel0Inner = (p0.dot(side) > p1.dot(side)) == (sign > 0.f);
	m_states[B4_VEHICLE_FRONT_LEFT].m_steerAngle = sign * (wheel0Inner ? inner : outer);
	m_states[B4_VEHICLE_FRONT_RIGHT].m_steerAngle = sign * (wheel0Inner ? outer : inner);
}

void b4_RaycastVehicle::updateGearbox(float dt)
{
	if (!m_hasDrive)
		return;
	if (m_gearSwitchTimer > 0.f)
	{
		m_gearSwitchTimer -= dt;
		if (m_gearSwitchTimer <= 0.f)
		{
			m_gearSwitchTimer = 0.f;
			m_currentGear = m_targetGear;
		}
	}
	m_timeSinceShift += dt;

	//	Automatic gearbox (PxVehicleAutoBoxData): up above m_autoBoxUpRatio of max omega, down below the down ratio,
	//	at most once per latency; reverse is only left through forceGearChange (auto-reverse).
	if (m_drive.m_useAutoGears && m_currentGear == m_targetGear && m_gearSwitchTimer <= 0.f)
	{
		const float normOmega = m_engineOmega / m_drive.m_engineMaxOmega;
		if (m_currentGear == B4_VEHICLE_GEAR_NEUTRAL)
		{
			if (m_accel > 0.f)
				m_targetGear = B4_VEHICLE_GEAR_FIRST;
		}
		else if (m_currentGear >= B4_VEHICLE_GEAR_FIRST && m_timeSinceShift >= m_drive.m_autoBoxLatency)
		{
			if (m_currentGear + 1 < m_drive.m_numGears && normOmega > m_drive.m_autoBoxUpRatio)
				m_targetGear = m_currentGear + 1;
			else if (m_currentGear > B4_VEHICLE_GEAR_FIRST && normOmega < m_drive.m_autoBoxDownRatio)
				m_targetGear = m_currentGear - 1;
		}
	}

	if (m_targetGear != m_currentGear && m_gearSwitchTimer <= 0.f)
	{
		m_timeSinceShift = 0.f;
		if (m_drive.m_gearSwitchTime > 0.f)
			m_gearSwitchTimer = m_drive.m_gearSwitchTime;
		else
			m_currentGear = m_targetGear;
	}
}

void b4_RaycastVehicle::buildSuspensionRays(const b4_VehicleChassisState& chassis, b4_RayInfo* rays,
											b4_RayHit* hits) const
{
	const b4_Matrix3x3 R(chassis.m_orn);
	const int numW = getNumWheels();
	for (int i = 0; i < numW; ++i)
	{
		const b4_WheelConfig& cfg = m_configs[(size_t)i];
		const b4_Vector3 dir = safeNormalized(R * cfg.m_suspensionDirLocal, b4_MakeVector3(0.f, -1.f, 0.f));
		const float maxComp = maxCompression(i);
		const float radius = cfg.m_wheelRadius;
		const b4_Vector3 restCenter = chassis.m_comPos + R * restCenterLocal(cfg);
		//	PhysX: from the wheel centre at max compression plus one radius, down to max droop minus one radius.
		const b4_Vector3 from = restCenter - dir * (maxComp + radius);
		const float rayLen = maxComp + cfg.m_maxDroop + 2.f * radius;
		const b4_Vector3 to = from + dir * rayLen;
		rays[i].m_from = b4_MakeVector3(from.x, from.y, from.z);
		rays[i].m_to = b4_MakeVector3(to.x, to.y, to.z);
		b4_RayHit& h = hits[i];
		h.m_hitFraction = 1.f;
		h.m_hitBody = -1;
		h.m_hitResult1 = -1;
		h.m_hitResult2 = m_chassisBody;  // skip the chassis
		h.m_hitPoint = b4_MakeVector3(0.f, 0.f, 0.f);
		h.m_hitNormal = b4_MakeVector3(0.f, 0.f, 0.f);
	}
}

void b4_RaycastVehicle::updateWheelTransforms(const b4_Vector3& comPos, const b4_Quaternion& orn)
{
	const b4_Matrix3x3 R(orn);
	const int numW = getNumWheels();
	for (int i = 0; i < numW; ++i)
	{
		const b4_WheelConfig& cfg = m_configs[(size_t)i];
		b4_WheelState& st = m_states[(size_t)i];
		const b4_Vector3 upL = safeNormalized(negated(cfg.m_suspensionDirLocal), b4_MakeVector3(0.f, 1.f, 0.f));
		const b4_Vector3 axleL = safeNormalized(cfg.m_axleLocal, b4_MakeVector3(1.f, 0.f, 0.f));
		const b4_Vector3 fwdL = safeNormalized(upL.cross(axleL), b4_MakeVector3(0.f, 0.f, -1.f));
		const float maxComp = maxCompression(i);

		float camber = cfg.m_camberAtRest;
		if (st.m_jounce >= 0.f && maxComp > 0.f)
			camber += (cfg.m_camberAtMaxCompression - cfg.m_camberAtRest) * minf(st.m_jounce / maxComp, 1.f);
		else if (st.m_jounce < 0.f && cfg.m_maxDroop > 0.f)
			camber += (cfg.m_camberAtMaxDroop - cfg.m_camberAtRest) * minf(-st.m_jounce / cfg.m_maxDroop, 1.f);
		st.m_camberAngle = camber;

		st.m_localPos = restCenterLocal(cfg) + upL * st.m_jounce;
		const b4_Quaternion qSteer(upL, st.m_steerAngle);
		const b4_Quaternion qCamber(fwdL, camber);
		const b4_Quaternion qSpin(negated(axleL), st.m_rotationAngle);
		st.m_localOrn = qSteer * qCamber * qSpin;
		st.m_localOrn.normalize();
		st.m_worldPos = comPos + R * st.m_localPos;
		st.m_worldOrn = orn * st.m_localOrn;
		st.m_worldOrn.normalize();
	}
}

void b4_RaycastVehicle::updateWithHits(b4_VehicleChassisState& ch, const b4_VehicleWheelHit* hits, float dt)
{
	const int numW = getNumWheels();
	if (dt <= 0.f || numW == 0 || !hits)
		return;
	if (m_work.size() != m_configs.size())
		m_work.resize(m_configs.size());

	const b4_VehicleChassisState input = ch;
	const float gMag = m_sim.m_gravity.length();
	const b4_Matrix3x3 R(ch.m_orn);
	const b4_Vector3 zero = b4_MakeVector3(0.f, 0.f, 0.f);
	computeSteerAngles();

	// --- 1. suspension: jounce from the rays, spring + damper (+ anti-roll), applied once per update ---------
	for (int i = 0; i < numW; ++i)
	{
		const b4_WheelConfig& cfg = m_configs[(size_t)i];
		b4_WheelState& st = m_states[(size_t)i];
		WheelWork& w = m_work[(size_t)i];
		const float maxComp = maxCompression(i);
		const float radius = cfg.m_wheelRadius;
		const float rayLen = maxComp + cfg.m_maxDroop + 2.f * radius;
		const b4_Vector3 dirW = safeNormalized(R * cfg.m_suspensionDirLocal, b4_MakeVector3(0.f, -1.f, 0.f));
		const b4_Vector3 upW = negated(dirW);
		const b4_VehicleWheelHit& h = hits[i];

		const bool prevContact = st.m_inContact;
		const float prevJounce = st.m_jounce;
		bool contact = h.m_body >= 0 && h.m_fraction < 1.f && std::isfinite(h.m_fraction);
		float jounce = -cfg.m_maxDroop;
		b4_Vector3 n = upW;
		if (contact)
		{
			//	The ray starts maxComp + radius above the rest centre; the wheel centre is one radius above the hit.
			jounce = maxComp + 2.f * radius - h.m_fraction * rayLen;
			n = safeNormalized(h.m_normal, upW);
			if (jounce < -cfg.m_maxDroop || n.dot(upW) <= 1e-3f)
			{
				contact = false;  // beyond max droop, or a wall / back face
				jounce = -cfg.m_maxDroop;
				n = upW;
			}
			else if (jounce > maxComp)
				jounce = maxComp;  // bottomed out: the chassis shape takes over
		}

		st.m_inContact = contact;
		st.m_jounce = jounce;
		st.m_suspensionLength = cfg.m_suspensionRestLength - jounce;
		st.m_hitBody = contact ? h.m_body : -1;
		if (contact)
		{
			st.m_hitPoint = h.m_point;
			st.m_hitNormal = n;
		}

		w.contact = contact;
		w.n = n;
		w.nDotUp = n.dot(upW);
		w.groundVel = contact ? h.m_groundVelocity : zero;
		if (cfg.m_useForceAppPoint)
			w.r = R * cfg.m_forceAppPointLocal;
		else if (contact)
			w.r = h.m_point - ch.m_comPos;
		else
			w.r = R * (restCenterLocal(cfg) + cfg.m_suspensionDirLocal * (cfg.m_maxDroop + radius));
		w.spring = 0.f;
		if (contact)
		{
			float F = cfg.m_sprungMass * gMag + cfg.m_suspensionStiffness * jounce;
			//	Damper: jounce speed from the previous update (PhysX), so a resting car sits exactly at zero
			//	jounce; on the first contact, the chassis velocity along the suspension relative to the ground.
			//	Scaled as an implicit damper on that velocity, so stiff dampers cannot overshoot.
			float compressionSpeed;
			if (prevContact)
				compressionSpeed = (jounce - prevJounce) / dt;
			else
				compressionSpeed = (chassisPointVelocity(ch, w.r) - w.groundVel).dot(dirW);
			const float k = chassisInvMassAlong(ch, w.r, dirW);
			F += cfg.m_suspensionDamping * compressionSpeed / (1.f + cfg.m_suspensionDamping * dt * k);
			w.spring = F;
		}
	}

	if (m_hasDrive && numW >= kMaxDriveWheels)
	{
		const float stiffness[2] = {m_drive.m_antiRollStiffnessFront, m_drive.m_antiRollStiffnessRear};
		for (int bar = 0; bar < 2; ++bar)
		{
			const int a = bar * 2;
			const int b = a + 1;
			if (stiffness[bar] <= 0.f)
				continue;
			const float F = stiffness[bar] * (m_states[(size_t)a].m_jounce - m_states[(size_t)b].m_jounce);
			if (m_work[(size_t)a].contact)
				m_work[(size_t)a].spring += F;
			if (m_work[(size_t)b].contact)
				m_work[(size_t)b].spring -= F;
		}
	}

	for (int i = 0; i < numW; ++i)
	{
		const b4_WheelConfig& cfg = m_configs[(size_t)i];
		b4_WheelState& st = m_states[(size_t)i];
		WheelWork& w = m_work[(size_t)i];
		w.load = 0.f;
		w.cLong = w.cLat = 0.f;
		st.m_suspensionForce = 0.f;
		st.m_tireLoad = 0.f;
		if (!w.contact)
			continue;
		const float F = maxf(w.spring, 0.f);
		const float load = F * w.nDotUp;
		applyChassisImpulse(ch, w.r, w.n * (load * dt));
		st.m_suspensionForce = F;
		st.m_tireLoad = load;

		const float restLoad = cfg.m_sprungMass > 0.f ? cfg.m_sprungMass * gMag : load;
		w.load = (cfg.m_sprungMass > 0.f) ? minf(load, m_sim.m_maxNormalisedTireLoad * restLoad) : load;
		w.cLong = cfg.m_longStiffnessPerUnitGravity * gMag;
		const float normLoad = restLoad > 1e-6f ? load / restLoad : 0.f;
		const float latStiffX = maxf(cfg.m_latStiffX, 1e-3f);
		w.cLat = restLoad * cfg.m_latStiffY * latStiffnessSmoothing(3.f * normLoad / latStiffX);
	}

	// --- 2. tire frames (chassis orientation and steering are constant over the update) -------------------
	for (int i = 0; i < numW; ++i)
	{
		const b4_WheelConfig& cfg = m_configs[(size_t)i];
		const b4_WheelState& st = m_states[(size_t)i];
		WheelWork& w = m_work[(size_t)i];
		const b4_Vector3 upL = safeNormalized(negated(cfg.m_suspensionDirLocal), b4_MakeVector3(0.f, 1.f, 0.f));
		const b4_Vector3 axleW = R * b4_QuatRotate(b4_Quaternion(upL, st.m_steerAngle), cfg.m_axleLocal);
		const b4_Vector3 fwdFallback = R * safeNormalized(upL.cross(cfg.m_axleLocal), m_forwardLocal);
		w.fwd = safeNormalized(w.n.cross(axleW), fwdFallback);
		w.lat = safeNormalized(w.n.cross(w.fwd), R * cfg.m_axleLocal);
		w.radius = maxf(cfg.m_wheelRadius, 1e-3f);
		w.invI = 1.f / wheelMOI(i);
		w.kLong = chassisInvMassAlong(ch, w.r, w.fwd);
		w.kLat = chassisInvMassAlong(ch, w.r, w.lat);
		w.mu = maxf(cfg.m_frictionSlip, 0.f);
		w.brakeTorque = maxf(0.f, m_brake * cfg.m_maxBrakeTorque + m_handBrake * cfg.m_maxHandBrakeTorque +
									  st.m_brakeForce * w.radius);
		w.driveTorque = st.m_engineForce * w.radius;

		//	Resting tire anchor (static ground only; moving ground keeps the plain velocity constraint).
		w.biasLong = w.biasLat = 0.f;
		const float sticky = m_sim.m_stickySpeed;
		if (w.contact && w.groundVel.length2() < 1e-8f && m_sim.m_stickyAnchorCorrection > 0.f)
		{
			const b4_Vector3 vc = chassisPointVelocity(ch, w.r);
			const b4_Vector3 p = ch.m_comPos + w.r;
			if (b4_Fabs(vc.dot(w.fwd)) < sticky && b4_Fabs(vc.dot(w.lat)) < sticky &&
				b4_Fabs(st.m_omega * w.radius) < sticky)
			{
				b4_Vector3 e = w.hasAnchor ? p - w.anchor : zero;
				if (!w.hasAnchor || e.length2() > 0.05f * 0.05f)  // new rest, or pushed away: re-anchor
				{
					w.anchor = p;
					w.hasAnchor = true;
					e = zero;
				}
				const float beta = m_sim.m_stickyAnchorCorrection / dt;
				w.biasLong = beta * e.dot(w.fwd);
				w.biasLat = beta * e.dot(w.lat);
			}
			else
				w.hasAnchor = false;
		}
		else
			w.hasAnchor = false;
	}

	// --- 3. sub-steps: engine, clutch, differential, brakes and tires as soft constraints -----------------
	const int numSub = m_sim.m_substeps < 1 ? 1 : (m_sim.m_substeps > 64 ? 64 : m_sim.m_substeps);
	const int numIter = m_sim.m_solverIterations < 1 ? 1 : m_sim.m_solverIterations;
	const float h = dt / (float)numSub;
	const bool drive = m_hasDrive && numW >= kMaxDriveWheels;
	const bool switching = m_gearSwitchTimer > 0.f;
	float G = 0.f;
	if (drive && !switching && m_currentGear != B4_VEHICLE_GEAR_NEUTRAL && m_currentGear < m_drive.m_numGears)
		G = m_drive.m_gearRatios[m_currentGear] * m_drive.m_finalRatio;
	const float invIe = 1.f / m_drive.m_engineMOI;

	for (int sub = 0; sub < numSub; ++sub)
	{
		float a[kMaxDriveWheels] = {0.f, 0.f, 0.f, 0.f};
		float t[kMaxDriveWheels] = {0.f, 0.f, 0.f, 0.f};
		if (drive)
		{
			const float torque = m_accel * m_drive.m_enginePeakTorque *
								 engineTorqueFactor(m_engineOmega / m_drive.m_engineMaxOmega);
			const float damping = m_drive.m_engineDampingFullThrottle * m_accel +
								  (1.f - m_accel) * (G != 0.f ? m_drive.m_engineDampingZeroThrottleClutchEngaged
															  : m_drive.m_engineDampingZeroThrottleClutchDisengaged);
			m_engineOmega = (m_engineOmega + h * torque * invIe) / (1.f + h * damping * invIe);
			float omega[kMaxDriveWheels];
			for (int i = 0; i < kMaxDriveWheels; ++i)
				omega[i] = m_states[(size_t)i].m_omega;
			computeDiffRatios(omega, a, t);
		}

		for (int i = 0; i < numW; ++i)
		{
			WheelWork& w = m_work[(size_t)i];
			m_states[(size_t)i].m_omega += h * w.driveTorque * w.invI;
			w.accLong = w.accLat = w.accBrake = 0.f;
			w.sticky = false;
			if (w.contact)
			{
				const b4_Vector3 vc = chassisPointVelocity(ch, w.r) - w.groundVel;
				const float vLong = vc.dot(w.fwd);
				const float wheelSpeed = m_states[(size_t)i].m_omega * w.radius;
				//	Sticky tires: rigid (still friction-capped) when nearly at rest, and for braked locked wheels
				//	below the slip denominator, where the slip model would let a parked car creep downhill.
				const bool locked = b4_Fabs(wheelSpeed) < m_sim.m_stickySpeed;
				w.stickyLat = b4_Fabs(vLong) < m_sim.m_stickySpeed;
				w.sticky = locked && (w.stickyLat || (w.brakeTorque > 0.f &&
													  b4_Fabs(vLong) < m_sim.m_minLongSlipDenominator));
				const float bLong = w.cLong / maxf(b4_Fabs(vLong), m_sim.m_minLongSlipDenominator);
				const float bLat = w.cLat / maxf(b4_Fabs(vLong), m_sim.m_minLatSlipDenominator);
				w.gammaLong = w.sticky ? 0.f : (bLong > 0.f ? 1.f / (bLong * h) : -1.f);
				w.gammaLat = w.stickyLat ? 0.f : (bLat > 0.f ? 1.f / (bLat * h) : -1.f);
			}
		}

		const float clutchGamma = m_drive.m_clutchStrength > 0.f ? 1.f / (m_drive.m_clutchStrength * h) : -1.f;
		float clutchAcc = 0.f;
		for (int it = 0; it < numIter; ++it)
		{
			//	Clutch: engine speed vs gear ratio * differential-weighted wheel speed.
			if (drive && G != 0.f && clutchGamma >= 0.f)
			{
				float wheelAve = 0.f;
				float k = invIe;
				for (int i = 0; i < kMaxDriveWheels; ++i)
				{
					wheelAve += a[i] * m_states[(size_t)i].m_omega;
					k += G * G * a[i] * t[i] * m_work[(size_t)i].invI;
				}
				const float c = m_engineOmega - G * wheelAve;
				const float d = -(c + clutchGamma * clutchAcc) / (k + clutchGamma);
				clutchAcc += d;
				m_engineOmega += d * invIe;
				for (int i = 0; i < kMaxDriveWheels; ++i)
					m_states[(size_t)i].m_omega -= d * G * t[i] * m_work[(size_t)i].invI;
			}

			for (int i = 0; i < numW; ++i)
			{
				WheelWork& w = m_work[(size_t)i];
				b4_WheelState& st = m_states[(size_t)i];

				//	Brake: friction torque on the wheel spin, bounded by the brake torque. While it holds (not
				//	saturated) the wheel is locked, so the tire below sees the chassis alone: a light wheel between
				//	brake and tire would otherwise pass almost nothing to the chassis per iteration.
				w.brakeHolding = false;
				if (w.brakeTorque > 0.f)
				{
					const float maxB = w.brakeTorque * h;
					const float wanted = w.accBrake - st.m_omega / w.invI;
					const float newAcc = clampf(wanted, -maxB, maxB);
					st.m_omega += (newAcc - w.accBrake) * w.invI;
					w.accBrake = newAcc;
					w.brakeHolding = newAcc == wanted;
				}
				if (!w.contact || w.load <= 0.f)
					continue;

				//	Tire: longitudinal slip velocity (wheel vs ground) and lateral velocity as soft constraints
				//	(stiffness from the slip model), clamped together to the friction circle.
				const b4_Vector3 vc = chassisPointVelocity(ch, w.r) - w.groundVel;
				const float vLong = vc.dot(w.fwd) + w.biasLong;
				const float vLat = vc.dot(w.lat) + w.biasLat;
				float newLong = w.accLong;
				float newLat = w.accLat;
				if (w.gammaLong >= 0.f)
				{
					const float s = st.m_omega * w.radius - vLong;
					const float k = (w.brakeHolding ? 0.f : w.radius * w.radius * w.invI) + w.kLong;
					newLong += (s - w.gammaLong * w.accLong) / (k + w.gammaLong);
				}
				if (w.gammaLat >= 0.f)
					newLat += -(vLat + w.gammaLat * w.accLat) / (w.kLat + w.gammaLat);
				const float maxF = w.mu * w.load * h;
				const float len2 = newLong * newLong + newLat * newLat;
				if (len2 > maxF * maxF)
				{
					const float scale = maxF / b4_Sqrt(len2);
					newLong *= scale;
					newLat *= scale;
				}
				const float dLong = newLong - w.accLong;
				const float dLat = newLat - w.accLat;
				w.accLong = newLong;
				w.accLat = newLat;
				st.m_omega -= dLong * w.radius * w.invI;
				applyChassisImpulse(ch, w.r, w.fwd * dLong + w.lat * dLat);
			}
		}

		if (drive)
			m_engineOmega = clampf(m_engineOmega, 0.f, m_drive.m_engineMaxOmega);
		for (int i = 0; i < numW; ++i)
		{
			b4_WheelState& st = m_states[(size_t)i];
			WheelWork& w = m_work[(size_t)i];
			if (w.brakeTorque > 0.f)  // last brake pass: a holding brake leaves the wheel at rest
			{
				const float maxB = w.brakeTorque * h;
				const float newAcc = clampf(w.accBrake - st.m_omega / w.invI, -maxB, maxB);
				st.m_omega += (newAcc - w.accBrake) * w.invI;
				w.accBrake = newAcc;
			}
			st.m_longForce = w.accLong / h;
			st.m_latForce = w.accLat / h;
			float angle = st.m_rotationAngle + st.m_omega * h;
			if (angle >= kTwoPi || angle < 0.f)
				angle -= kTwoPi * std::floor(angle / kTwoPi);
			st.m_rotationAngle = angle;
		}
	}

	// --- 4. reporting, gearbox, transforms ------------------------------------------------------------------
	for (int i = 0; i < numW; ++i)
	{
		b4_WheelState& st = m_states[(size_t)i];
		const WheelWork& w = m_work[(size_t)i];
		if (!w.contact)
		{
			st.m_longSlip = st.m_latSlip = 0.f;
			st.m_longForce = st.m_latForce = 0.f;
			continue;
		}
		const b4_Vector3 vc = chassisPointVelocity(ch, w.r) - w.groundVel;
		const float vLong = vc.dot(w.fwd);
		const float vLat = vc.dot(w.lat);
		st.m_longSlip = (st.m_omega * w.radius - vLong) / maxf(b4_Fabs(vLong), m_sim.m_minLongSlipDenominator);
		st.m_latSlip = b4_Atan2(vLat, maxf(b4_Fabs(vLong), m_sim.m_minLatSlipDenominator));
	}

	//	Never hand a broken state back to the host.
	bool finite = isFinite3(ch.m_linVel) && isFinite3(ch.m_angVel) && std::isfinite(m_engineOmega);
	for (int i = 0; i < numW && finite; ++i)
		finite = std::isfinite(m_states[(size_t)i].m_omega) && std::isfinite(m_states[(size_t)i].m_rotationAngle);
	if (!finite)
	{
		ch = input;
		m_engineOmega = 0.f;
		for (int i = 0; i < numW; ++i)
		{
			m_states[(size_t)i].m_omega = 0.f;
			if (!std::isfinite(m_states[(size_t)i].m_rotationAngle))
				m_states[(size_t)i].m_rotationAngle = 0.f;
		}
	}

	updateGearbox(dt);
	m_forwardSpeed = ch.m_linVel.dot(R * m_forwardLocal);
	m_sidewaysSpeed = ch.m_linVel.dot(R * m_upLocal.cross(m_forwardLocal));
	updateWheelTransforms(ch.m_comPos, ch.m_orn);
}

void b4_RaycastVehicle::castRaysFiltered(b4_GpuRigidBodyPipelineCUDA& pipeline, b4_AlignedObjectArray<b4_RayInfo>& rays,
										 b4_AlignedObjectArray<b4_RayHit>& hits, b4_VehicleRayFilterFn filter,
										 void* filterUser, int maxRecasts)
{
	const int n = rays.size();
	if (n <= 0)
		return;
	if (hits.size() != n)
		hits.resize(n);

	b4_AlignedObjectArray<int> skip;  // the body each ray skipped originally (the chassis)
	skip.resize(n);
	for (int i = 0; i < n; ++i)
		skip[i] = hits[i].m_hitResult2;

	//	(wheels do not ride on sensors: Jolt's VehicleCollisionTester skips them too)
	b4_RayCastOptions wheelRays;
	wheelRays.m_filter.m_flags = B4_QUERY_FLAG_SKIP_SENSORS;
	pipeline.castRays(rays, hits, wheelRays);

	b4_AlignedObjectArray<b4_RayInfo> subRays;
	b4_AlignedObjectArray<b4_RayHit> subHits;
	b4_AlignedObjectArray<int> subIndex;
	for (int pass = 0;; ++pass)
	{
		subRays.resize(0);
		subHits.resize(0);
		subIndex.resize(0);
		for (int i = 0; i < n; ++i)
		{
			b4_RayHit& h = hits[i];
			if (!rayHitValid(h))
				continue;
			const bool rejected = h.m_hitBody == skip[i] || (filter && !filter(h.m_hitBody, filterUser));
			if (!rejected)
				continue;
			if (pass >= maxRecasts)
			{
				h.m_hitFraction = 1.f;
				h.m_hitBody = -1;
				continue;
			}
			const b4_Vector3 from = toVector3(rays[i].m_from);
			const b4_Vector3 to = toVector3(rays[i].m_to);
			const b4_Vector3 start = from + (to - from) * h.m_hitFraction;
			b4_RayInfo r;
			r.m_from = b4_MakeVector3(start.x, start.y, start.z);
			r.m_to = rays[i].m_to;
			b4_RayHit sh;
			sh.m_hitFraction = 1.f;
			sh.m_hitBody = -1;
			sh.m_hitResult1 = -1;
			sh.m_hitResult2 = h.m_hitBody;  // pass through the rejected body
			sh.m_hitPoint = b4_MakeVector3(0.f, 0.f, 0.f);
			sh.m_hitNormal = b4_MakeVector3(0.f, 0.f, 0.f);
			subRays.push_back(r);
			subHits.push_back(sh);
			subIndex.push_back(i);
		}
		if (subRays.size() == 0)
			break;
		pipeline.castRays(subRays, subHits, wheelRays);
		for (int k = 0; k < subRays.size(); ++k)
		{
			const int i = subIndex[k];
			const float base = hits[i].m_hitFraction;
			const b4_RayHit& sh = subHits[k];
			if (rayHitValid(sh))
			{
				hits[i] = sh;
				hits[i].m_hitFraction = base + sh.m_hitFraction * (1.f - base);
			}
			else
			{
				hits[i].m_hitFraction = 1.f;
				hits[i].m_hitBody = -1;
			}
			hits[i].m_hitResult2 = skip[i];
		}
	}
}

void b4_RaycastVehicle::update(b4_GpuRigidBodyPipelineCUDA& pipeline, float dt)
{
	const int numW = getNumWheels();
	if (dt <= 0.f || numW == 0 || m_chassisBody < 0 || m_chassisBody >= pipeline.getNumBodies())
		return;

	b4_RigidBodyData chassis;
	b4_InertiaData inertia;
	B4_CUDA_CHECK(cudaMemcpyAsync(&chassis, pipeline.getBodiesGpu() + m_chassisBody, sizeof(b4_RigidBodyData),
								  cudaMemcpyDeviceToHost, pipeline.getStream()));
	B4_CUDA_CHECK(cudaMemcpyAsync(&inertia, pipeline.getBodyInertiasGpu() + m_chassisBody, sizeof(b4_InertiaData),
								  cudaMemcpyDeviceToHost, pipeline.getStream()));
	B4_CUDA_CHECK(cudaStreamSynchronize(pipeline.getStream()));
	if (chassis.m_invMass <= 0.f)
		return;

	b4_VehicleChassisState state;
	state.m_comPos = toVector3(chassis.m_pos);
	state.m_orn = chassis.m_quat;
	state.m_linVel = toVector3(chassis.m_linVel);
	state.m_angVel = toVector3(chassis.m_angVel);
	state.m_invMass = chassis.m_invMass;
	state.m_invInertiaWorld = inertia.m_invInertiaWorld;

	m_rays.resize(numW);
	m_hits.resize(numW);
	buildSuspensionRays(state, &m_rays[0], &m_hits[0]);
	castRaysFiltered(pipeline, m_rays, m_hits, m_rayFilter, m_rayFilterUser, m_sim.m_maxRayRecasts);

	//	Velocity of the bodies under the wheels (one read per distinct body).
	m_wheelHits.resize((size_t)numW);
	int cachedBody = -1;
	b4_RigidBodyData ground;
	for (int i = 0; i < numW; ++i)
	{
		const b4_RayHit& h = m_hits[i];
		b4_VehicleWheelHit& wh = m_wheelHits[(size_t)i];
		wh = b4_VehicleWheelHit();
		if (!rayHitValid(h))
			continue;
		wh.m_fraction = h.m_hitFraction;
		wh.m_body = h.m_hitBody;
		wh.m_point = toVector3(h.m_hitPoint);
		wh.m_normal = toVector3(h.m_hitNormal);
		if (h.m_hitBody < pipeline.getNumBodies())
		{
			if (h.m_hitBody != cachedBody)
			{
				B4_CUDA_CHECK(cudaMemcpyAsync(&ground, pipeline.getBodiesGpu() + h.m_hitBody,
											  sizeof(b4_RigidBodyData), cudaMemcpyDeviceToHost,
											  pipeline.getStream()));
				B4_CUDA_CHECK(cudaStreamSynchronize(pipeline.getStream()));
				cachedBody = h.m_hitBody;
			}
			wh.m_groundVelocity =
				toVector3(ground.m_linVel) + toVector3(ground.m_angVel).cross(wh.m_point - toVector3(ground.m_pos));
		}
	}

	updateWithHits(state, m_wheelHits.data(), dt);

	//	Write back only the velocities (m_linVel, m_angVel are adjacent in b4_RigidBodyData).
	chassis.m_linVel = b4_MakeFloat4(state.m_linVel.x, state.m_linVel.y, state.m_linVel.z, 0.f);
	chassis.m_angVel = b4_MakeFloat4(state.m_angVel.x, state.m_angVel.y, state.m_angVel.z, 0.f);
	const size_t velOffset = (size_t)(reinterpret_cast<const char*>(&chassis.m_linVel) -
									  reinterpret_cast<const char*>(&chassis));
	B4_CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<char*>(pipeline.getBodiesGpu() + m_chassisBody) + velOffset,
								  &chassis.m_linVel, 2 * sizeof(b4_Float4), cudaMemcpyHostToDevice,
								  pipeline.getStream()));
	B4_CUDA_CHECK(cudaStreamSynchronize(pipeline.getStream()));
}
