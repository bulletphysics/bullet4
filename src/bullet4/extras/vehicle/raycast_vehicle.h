// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef B4_EXTRAS_RAYCAST_VEHICLE_H
#define B4_EXTRAS_RAYCAST_VEHICLE_H

#include "bullet4/collision/narrow_phase/raycast_info.h"
#include "bullet4/common/aligned_object_array.h"
#include "bullet4/common/array.h"
#include "bullet4/common/matrix3x3.h"
#include "bullet4/common/quaternion.h"
#include "bullet4/common/vector3.h"

class b4_GpuRigidBodyPipelineCUDA;

///	Per-body filter for the suspension rays: return false to let a ray pass through `bodyIndex` (same signature as
///	b4_QueryFilterFn in bullet4/query/spatial_query_cuda.h). The chassis body is always skipped.
typedef bool (*b4_VehicleRayFilterFn)(int bodyIndex, void* userData);

///	One wheel. Positions and directions are in the chassis frame: origin at the chassis centre of mass, axes of the
///	chassis body. Forward = (-m_suspensionDirLocal) x m_axleLocal; a positive spin rolls the wheel forward. The wheel
///	centre at rest is m_connectionPointLocal + m_suspensionDirLocal * m_suspensionRestLength.
struct b4_WheelConfig
{
	b4_Vector3 m_connectionPointLocal = b4_MakeVector3(0.f, 0.f, 0.f);
	b4_Vector3 m_suspensionDirLocal = b4_MakeVector3(0.f, -1.f, 0.f);
	b4_Vector3 m_axleLocal = b4_MakeVector3(1.f, 0.f, 0.f);
	float m_suspensionRestLength = 0.4f;
	float m_wheelRadius = 0.35f;
	float m_suspensionStiffness = 20000.f;	// N/m
	float m_suspensionDamping = 2500.f;		// N/(m/s)
	float m_frictionSlip = 1.2f;			// tire friction coefficient (PhysX tire/surface friction multiplier)
	bool m_isSteerable = false;
	bool m_isDriven = false;

	//	Suspension travel (PxVehicleSuspensionData). The jounce (compression) is measured up from the rest position.
	float m_maxCompression = -1.f;	// < 0: m_suspensionRestLength (the wheel can rise up to the connection point)
	float m_maxDroop = 0.f;			// travel below the rest position
	float m_sprungMass = 0.f;		// spring preload = m_sprungMass * |gravity| (PhysX); 0 = plain spring
	float m_camberAtRest = 0.f;		// rad about the forward axis; visual only (wheel transform)
	float m_camberAtMaxCompression = 0.f;
	float m_camberAtMaxDroop = 0.f;

	//	Wheel (PxVehicleWheelData)
	float m_wheelMass = 20.f;
	float m_wheelMOI = 0.f;			// <= 0: 0.5 * mass * radius^2
	float m_maxBrakeTorque = 0.f;	// N*m at brake input 1
	float m_maxHandBrakeTorque = 0.f;
	float m_maxSteer = 0.f;			// rad at steer input 1 (about the up axis, -m_suspensionDirLocal)

	//	Tire (PxVehicleTireData)
	float m_longStiffnessPerUnitGravity = 1000.f;	// longitudinal stiffness = this * |gravity| N per unit slip
	float m_latStiffX = 2.f;						// normalised load at which the lateral stiffness saturates
	float m_latStiffY = 17.95f;						// lateral stiffness per unit rest load, per radian of slip

	//	Where suspension and tire forces act (PhysX suspension/tire force application point); else the contact.
	bool m_useForceAppPoint = false;
	b4_Vector3 m_forceAppPointLocal = b4_MakeVector3(0.f, 0.f, 0.f);
};

struct b4_WheelState
{
	bool m_inContact = false;
	float m_suspensionLength = 0.4f;	// connection point -> wheel centre
	float m_steerAngle = 0.f;
	float m_engineForce = 0.f;			// per-wheel drive force at the contact (setEngineForce)
	float m_brakeForce = 0.f;			// per-wheel brake force at the contact (setBrake)
	b4_Vector3 m_hitPoint = b4_MakeVector3(0.f, 0.f, 0.f);
	b4_Vector3 m_hitNormal = b4_MakeVector3(0.f, 1.f, 0.f);

	int m_hitBody = -1;
	float m_jounce = 0.f;				// compression from rest, in [-maxDroop, maxCompression]
	float m_suspensionForce = 0.f;		// N (spring + damper + anti-roll, before projection)
	float m_tireLoad = 0.f;				// N along the contact normal
	float m_omega = 0.f;				// spin, rad/s (> 0 rolls forward)
	float m_rotationAngle = 0.f;		// accumulated spin, rad, in [0, 2pi)
	float m_camberAngle = 0.f;
	float m_longSlip = 0.f;				// (omega*r - v) / max(|v|, minLongSlipDenominator)
	float m_latSlip = 0.f;				// atan(v_lateral / max(|v|, minLatSlipDenominator))
	float m_longForce = 0.f;			// tire forces of the last sub-step, N
	float m_latForce = 0.f;
	b4_Vector3 m_localPos = b4_MakeVector3(0.f, 0.f, 0.f);	// wheel centre and orientation in the chassis frame
	b4_Quaternion m_localOrn = b4_Quaternion(0.f, 0.f, 0.f, 1.f);
	b4_Vector3 m_worldPos = b4_MakeVector3(0.f, 0.f, 0.f);	// ... and in the world, at the last update
	b4_Quaternion m_worldOrn = b4_Quaternion(0.f, 0.f, 0.f, 1.f);
};

///	Vehicle-wide simulation settings.
struct b4_VehicleSimConfig
{
	b4_Vector3 m_gravity = b4_MakeVector3(0.f, -9.81f, 0.f);	// sprung-mass preload and tire stiffness
	int m_substeps = 4;						// tire/drivetrain sub-steps per update (PhysX setSubStepCount)
	int m_solverIterations = 6;				// sequential-impulse passes per sub-step
	float m_minLongSlipDenominator = 4.f;	// m/s (PhysX default)
	float m_minLatSlipDenominator = 1.f;	// m/s
	float m_stickySpeed = 0.2f;				// m/s; slower tires grip rigidly (no creep on slopes)
	float m_stickyAnchorCorrection = 0.3f;	// share of a resting tire's drift from its anchor removed per update
	float m_maxNormalisedTireLoad = 3.f;	// tire load clamp for friction, in units of the rest load
	int m_maxRayRecasts = 4;				// passes through bodies rejected by the ray filter
};

///	Wheel order of the 4-wheel drive model (PxVehicleDrive4WWheelOrder).
enum b4_VehicleWheelOrder
{
	B4_VEHICLE_FRONT_LEFT = 0,
	B4_VEHICLE_FRONT_RIGHT = 1,
	B4_VEHICLE_REAR_LEFT = 2,
	B4_VEHICLE_REAR_RIGHT = 3,
};

///	Same order as PxVehicleDifferential4WData::Enum and PEEL's PintVehicleDifferential.
enum b4_VehicleDifferentialType
{
	B4_VEHICLE_DIFF_LS_4WD = 0,
	B4_VEHICLE_DIFF_LS_FRONTWD,
	B4_VEHICLE_DIFF_LS_REARWD,
	B4_VEHICLE_DIFF_OPEN_4WD,
	B4_VEHICLE_DIFF_OPEN_FRONTWD,
	B4_VEHICLE_DIFF_OPEN_REARWD,
};

///	Gear indices (PxVehicleGearsData): reverse, neutral, then the forward gears.
enum b4_VehicleGear
{
	B4_VEHICLE_GEAR_REVERSE = 0,
	B4_VEHICLE_GEAR_NEUTRAL = 1,
	B4_VEHICLE_GEAR_FIRST = 2,
	B4_VEHICLE_MAX_GEARS = 32,
};

///	Engine, gearbox, clutch, differential and steering of a 4-wheel drive (PxVehicleDriveSimData4W defaults).
struct b4_VehicleDriveConfig
{
	float m_engineMOI = 1.f;				// kg*m^2
	float m_enginePeakTorque = 500.f;		// N*m
	float m_engineMaxOmega = 600.f;			// rad/s
	int m_numTorqueCurvePoints = 3;			// torque factor vs normalised engine speed (x ascending in [0,1])
	float m_torqueCurveX[8] = {0.f, 0.33f, 1.f, 0.f, 0.f, 0.f, 0.f, 0.f};
	float m_torqueCurveY[8] = {0.8f, 1.f, 0.8f, 0.f, 0.f, 0.f, 0.f, 0.f};
	float m_engineDampingFullThrottle = 0.15f;
	float m_engineDampingZeroThrottleClutchEngaged = 2.f;
	float m_engineDampingZeroThrottleClutchDisengaged = 0.35f;

	int m_numGears = 7;						// including reverse and neutral
	float m_gearRatios[B4_VEHICLE_MAX_GEARS] = {-4.f, 0.f, 4.f, 2.f, 1.5f, 1.1f, 1.f};
	float m_finalRatio = 4.f;
	float m_gearSwitchTime = 0.5f;			// s spent in neutral while changing gear
	bool m_useAutoGears = true;
	float m_autoBoxUpRatio = 0.65f;			// shift up above this normalised engine speed
	float m_autoBoxDownRatio = 0.5f;		// shift down below it
	float m_autoBoxLatency = 2.f;			// s between automatic shifts

	float m_clutchStrength = 10.f;			// kg*m^2/s

	b4_VehicleDifferentialType m_differential = B4_VEHICLE_DIFF_LS_4WD;
	float m_frontRearSplit = 0.45f;
	float m_frontLeftRightSplit = 0.5f;
	float m_rearLeftRightSplit = 0.5f;
	float m_centreBias = 1.3f;
	float m_frontBias = 1.3f;
	float m_rearBias = 1.3f;

	float m_ackermannAccuracy = 1.f;		// front wheels: 0 = parallel steering, 1 = ideal Ackermann
	float m_antiRollStiffnessFront = 0.f;	// N/m on the jounce difference of wheels 0/1
	float m_antiRollStiffnessRear = 0.f;	// ... and of wheels 2/3
};

///	Chassis rigid-body state for updateWithHits (world space; position = centre of mass).
struct b4_VehicleChassisState
{
	b4_Vector3 m_comPos = b4_MakeVector3(0.f, 0.f, 0.f);
	b4_Quaternion m_orn = b4_Quaternion(0.f, 0.f, 0.f, 1.f);
	b4_Vector3 m_linVel = b4_MakeVector3(0.f, 0.f, 0.f);
	b4_Vector3 m_angVel = b4_MakeVector3(0.f, 0.f, 0.f);
	float m_invMass = 0.f;
	b4_Matrix3x3 m_invInertiaWorld = b4_Matrix3x3(0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f);
};

///	Result of one suspension ray, for updateWithHits.
struct b4_VehicleWheelHit
{
	float m_fraction = 1.f;		// along the ray of buildSuspensionRays; >= 1 or m_body < 0: no contact
	int m_body = -1;
	b4_Vector3 m_point = b4_MakeVector3(0.f, 0.f, 0.f);
	b4_Vector3 m_normal = b4_MakeVector3(0.f, 1.f, 0.f);
	b4_Vector3 m_groundVelocity = b4_MakeVector3(0.f, 0.f, 0.f);	// of the hit body at m_point
};

///	Raycast vehicle controller built purely on top of b4_GpuRigidBodyPipelineCUDA::castRays (modular extra, zero
///	overhead in the core rigidbody solver). Wheels are not bodies: suspension and tire forces are applied to the
///	chassis as velocity changes, the ground is not pushed back. With setupDrive4W it models a PhysX
///	PxVehicleDrive4W: sprung-mass suspension with compression/droop limits, slip-based tires with a friction
///	circle, engine torque curve, automatic gearbox, clutch, open/limited-slip differentials, brakes, handbrake,
///	Ackermann steering and anti-roll bars. Tires, brakes, clutch and differential are solved implicitly (soft
///	constraints, sequential impulses) over sub-steps, so they stay stable at 60 Hz and hold the car on slopes.
class b4_RaycastVehicle
{
public:
	explicit b4_RaycastVehicle(int chassisBodyIndex);

	int addWheel(const b4_WheelConfig& config);
	void setSteering(int wheelIndex, float steerAngleRad);
	void setEngineForce(int wheelIndex, float force);
	void setBrake(int wheelIndex, float force);

	///	One step: reads the chassis from the pipeline, casts the suspension rays (castRaysFiltered with the ray
	///	filter), and writes the new chassis velocity to the device. Call between pipeline steps.
	void update(b4_GpuRigidBodyPipelineCUDA& pipeline, float dt);

	int getNumWheels() const { return (int)m_configs.size(); }
	const b4_WheelState& getWheelState(int i) const { return m_states[(size_t)i]; }

	// --- configuration ---------------------------------------------------------------------------------

	void setChassisBodyIndex(int chassisBodyIndex) { m_chassisBody = chassisBodyIndex; }
	int getChassisBodyIndex() const { return m_chassisBody; }
	void setWheelConfig(int wheelIndex, const b4_WheelConfig& config);
	const b4_WheelConfig& getWheelConfig(int i) const { return m_configs[(size_t)i]; }
	void setSimConfig(const b4_VehicleSimConfig& config) { m_sim = config; }
	const b4_VehicleSimConfig& getSimConfig() const { return m_sim; }
	///	Filter for the suspension rays besides the chassis (e.g. trailers or other parts of the vehicle).
	void setRayFilter(b4_VehicleRayFilterFn fn, void* userData)
	{
		m_rayFilter = fn;
		m_rayFilterUser = userData;
	}

	///	Engine + gearbox + clutch + differential driving wheels 0..3 in b4_VehicleWheelOrder. False with < 4 wheels.
	bool setupDrive4W(const b4_VehicleDriveConfig& config);
	bool hasDrive() const { return m_hasDrive; }
	const b4_VehicleDriveConfig& getDriveConfig() const { return m_drive; }

	// --- driving -----------------------------------------------------------------------------------------

	///	Analog inputs (already smoothed): accel, brake, handbrake in [0,1], steer in [-1,1]. A positive steer turns
	///	towards up x forward (+X for Y up and +Z forward). Steer sets the angle of each wheel with m_maxSteer != 0
	///	(Ackermann-corrected for wheels 0/1 with a drive); brake/handbrake use m_maxBrakeTorque/m_maxHandBrakeTorque.
	void setDriveInputs(float accel, float brake, float handbrake, float steer);
	float getAccelInput() const { return m_accel; }
	float getBrakeInput() const { return m_brake; }
	float getHandBrakeInput() const { return m_handBrake; }
	float getSteerInput() const { return m_steer; }

	///	Immediate gear change, no switch time (PxVehicleDriveDynData::forceGearChange, e.g. auto-reverse).
	void forceGearChange(int gear);
	///	Gear change through the gearbox (switch time in neutral).
	void setTargetGear(int gear);
	int getCurrentGear() const { return m_currentGear; }
	int getTargetGear() const { return m_targetGear; }
	void setUseAutoGears(bool use) { m_drive.m_useAutoGears = use; }
	bool getUseAutoGears() const { return m_drive.m_useAutoGears; }
	float getEngineRotationSpeed() const { return m_engineOmega; }	// rad/s

	///	Chassis velocity (at the last update) along the forward axis, and along up x forward.
	float getForwardSpeed() const { return m_forwardSpeed; }
	float getSidewaysSpeed() const { return m_sidewaysSpeed; }
	bool isInAir() const;

	///	Wheels and engine at rest, inputs cleared, first gear (PxVehicleDrive4W::setToRestState + forceGearChange).
	void setToRestState();

	///	Chassis-frame axes: up = -suspension direction of wheel 0, forward = up x axle of wheel 0.
	b4_Vector3 getUpLocal() const { return m_upLocal; }
	b4_Vector3 getForwardLocal() const { return m_forwardLocal; }

	// --- split update, for hosts that own the chassis state (e.g. a host mirror of the bodies) -------------
	//
	//	buildSuspensionRays, cast the rays (castRaysFiltered or the host's own ray cast), then updateWithHits, which
	//	changes chassis.m_linVel/m_angVel for the host to write back. update() is these three steps.

	int getNumSuspensionRays() const { return getNumWheels(); }
	///	One ray per wheel; hits[i] is initialised as a miss that skips the chassis body (b4_RayHit::m_hitResult2).
	void buildSuspensionRays(const b4_VehicleChassisState& chassis, b4_RayInfo* rays, b4_RayHit* hits) const;
	void updateWithHits(b4_VehicleChassisState& chassis, const b4_VehicleWheelHit* hits, float dt);
	///	Recomputes the wheel transforms (m_localPos/m_worldPos...) for a chassis pose without stepping.
	void updateWheelTransforms(const b4_Vector3& comPos, const b4_Quaternion& orn);

	///	castRays, then every ray whose hit `filter` rejects is cast again from that hit, skipping that body (at most
	///	maxRecasts times). Hit fractions stay relative to the original rays.
	static void castRaysFiltered(b4_GpuRigidBodyPipelineCUDA& pipeline, b4_AlignedObjectArray<b4_RayInfo>& rays,
								 b4_AlignedObjectArray<b4_RayHit>& hits, b4_VehicleRayFilterFn filter,
								 void* filterUser, int maxRecasts = 4);

private:
	void computeAxes();
	float maxCompression(int i) const;
	float wheelMOI(int i) const;
	void computeSteerAngles();
	void computeDiffRatios(const float* omega, float* aveContrib, float* torqueRatio) const;
	void updateGearbox(float dt);
	float engineTorqueFactor(float normalisedOmega) const;

	int m_chassisBody;
	b4_Array<b4_WheelConfig> m_configs;
	b4_Array<b4_WheelState> m_states;
	b4_VehicleSimConfig m_sim;
	b4_VehicleDriveConfig m_drive;
	bool m_hasDrive = false;
	bool m_steerInputSet = false;

	float m_accel = 0.f;
	float m_brake = 0.f;
	float m_handBrake = 0.f;
	float m_steer = 0.f;

	int m_currentGear = B4_VEHICLE_GEAR_FIRST;
	int m_targetGear = B4_VEHICLE_GEAR_FIRST;
	float m_gearSwitchTimer = 0.f;	// > 0 while changing gear (in neutral)
	float m_timeSinceShift = 0.f;
	float m_engineOmega = 0.f;

	float m_forwardSpeed = 0.f;
	float m_sidewaysSpeed = 0.f;
	b4_Vector3 m_upLocal = b4_MakeVector3(0.f, 1.f, 0.f);
	b4_Vector3 m_forwardLocal = b4_MakeVector3(0.f, 0.f, -1.f);

	b4_VehicleRayFilterFn m_rayFilter = nullptr;
	void* m_rayFilterUser = nullptr;

	//	Per-wheel solver data of updateWithHits.
	struct WheelWork
	{
		b4_Vector3 r = b4_MakeVector3(0.f, 0.f, 0.f);	// centre of mass -> force point
		b4_Vector3 n = b4_MakeVector3(0.f, 1.f, 0.f);	// contact normal
		b4_Vector3 fwd = b4_MakeVector3(0.f, 0.f, 1.f);	// tire longitudinal / lateral directions
		b4_Vector3 lat = b4_MakeVector3(1.f, 0.f, 0.f);
		b4_Vector3 groundVel = b4_MakeVector3(0.f, 0.f, 0.f);
		float nDotUp = 1.f;
		float spring = 0.f;
		float load = 0.f;
		float cLong = 0.f;
		float cLat = 0.f;
		float radius = 1.f;
		float invI = 1.f;
		float kLong = 0.f;
		float kLat = 0.f;
		float mu = 0.f;
		float brakeTorque = 0.f;
		float driveTorque = 0.f;
		float gammaLong = -1.f;	// constraint softness; < 0: inactive
		float gammaLat = -1.f;
		float accLong = 0.f;	// impulses accumulated over a sub-step
		float accLat = 0.f;
		float accBrake = 0.f;
		bool contact = false;
		bool sticky = false;
		bool stickyLat = false;
		bool brakeHolding = false;	// brake not saturated: the wheel is locked to the chassis
		//	Resting tire on static ground: where it came to rest, and the velocity bias pulling it back there
		//	(cancels the drift the next step's gravity causes before the tires act again). Kept across updates.
		b4_Vector3 anchor = b4_MakeVector3(0.f, 0.f, 0.f);
		bool hasAnchor = false;
		float biasLong = 0.f;
		float biasLat = 0.f;
	};
	b4_Array<WheelWork> m_work;

	//	update() scratch, kept to avoid per-step allocations
	b4_AlignedObjectArray<b4_RayInfo> m_rays;
	b4_AlignedObjectArray<b4_RayHit> m_hits;
	b4_Array<b4_VehicleWheelHit> m_wheelHits;
};

#endif  // B4_EXTRAS_RAYCAST_VEHICLE_H
