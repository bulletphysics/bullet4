// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of bullet4/rigidbody/b4_GpuRigidBodyPipelineInternalData.h
Originally written by Erwin Coumans.

The DBVT broadphase members of the original are dropped along with the gUseDbvt
path; see b4_GpuRigidBodyPipelineCUDA.h.
*/
#ifndef B4_GPU_RIGIDBODY_PIPELINE_INTERNAL_DATA_CUDA_H
#define B4_GPU_RIGIDBODY_PIPELINE_INTERNAL_DATA_CUDA_H

#include "bullet4/broadphase/sap_aabb_cuda.h"
#include "bullet4/parallel/cuda_array.h"
#include "bullet4/parallel/cuda_graph_region_cuda.h"

#include "bullet4/collision/narrow_phase/config.h"
#include "bullet4/collision/narrow_phase/contact4.h"
#include "bullet4/collision/narrow_phase/shared/collidable.h"
#include "bullet4/common/aligned_object_array.h"
#include "bullet4/common/array.h"
#include "bullet4/common/hash_map.h"
#include "bullet4/dynamics/constraint_solver/typed_constraint.h"
#include "bullet4/rigidbody/gpu_generic_constraint.h"
#include "bullet4/rigidbody/kernels/dvi_solver_cuda.h"
#include "bullet4/rigidbody/gpu_pgs_constraint_solver_cuda.h"
#include "bullet4/shared/body_properties.h"

struct b4_JointKeyCUDA
{
	int first;
	int second;
	bool operator==(const b4_JointKeyCUDA& o) const { return first == o.first && second == o.second; }
	bool operator!=(const b4_JointKeyCUDA& o) const { return !(*this == o); }
	bool operator<(const b4_JointKeyCUDA& o) const
	{
		return first < o.first || (first == o.first && second < o.second);
	}
};

struct b4_JointSolverBatchCUDA
{
	b4_AlignedObjectArray<b4_GpuGenericConstraint> host;
	b4_CudaArray<b4_GpuGenericConstraint> device;
	b4_CudaArray<int> indices;
	b4_CudaArray<b4_cuda::dvi::Velocity> correction, input;
	b4_GpuPgsConstraintSolverCUDA pgs;
	explicit b4_JointSolverBatchCUDA(cudaStream_t stream)
		: device(stream), indices(stream), correction(stream), input(stream), pgs(true, stream) {}
};

struct b4_GpuRigidBodyPipelineInternalDataCUDA
{
	cudaStream_t m_stream;

	class b4_PgsJacobiSolver* m_solver;
	class b4_GpuPgsConstraintSolverCUDA* m_gpuSolver;
	class b4_GpuPgsContactSolverCUDA* m_solver2;
	class b4_GpuRaycastCUDA* m_raycaster;

	class b4_GpuBroadphaseInterfaceCUDA* m_broadphaseSap;
	//	Only the bodies that can move (with the BVH broadphase; see b4_GpuActiveBodiesCUDA).
	class b4_GpuActiveBodiesCUDA* m_activeBodies = nullptr;
	bool m_trackActiveBodies = false;

	b4_CudaArray<b4_SapAabbCUDA>* m_allAabbsGPU;
	b4_AlignedObjectArray<b4_SapAabbCUDA> m_allAabbsCPU;
	b4_CudaArray<b4_cuInt4>* m_overlappingPairsGPU;

	b4_CudaArray<b4_GpuGenericConstraint>* m_gpuConstraints;

	///	Set when m_cpuConstraints has changed and m_gpuConstraints has not caught
	///	up yet. solveJoints() uploads on demand; see the note there.
	bool m_constraintsDirty;
	b4_AlignedObjectArray<b4_GpuGenericConstraint> m_cpuConstraints;
	// Stable UIDs are not array indices after removal (which swaps the last row).
	b4_HashMap<int, int> m_constraintIndices;

	b4_AlignedObjectArray<b4_TypedConstraint*> m_joints;
	int m_constraintUid;
	//	Constraint-based mouse picking state (startPick / dragPick / stopPick).
	int m_pickUid = -1;
	int m_pickBody = -1;
	int m_pickAnchorBody = -1;
	b4_Vector3 m_pickLocalA = b4_MakeVector3(0, 0, 0);
	b4_Vector3 m_pickTarget = b4_MakeVector3(0, 0, 0);
	b4_Vector3 m_pickAnchorPos = b4_MakeVector3(0, 0, 0);
	b4_Quaternion m_pickAnchorQuatInv = b4_Quaternion(0, 0, 0, 1);
	mutable b4_RigidBodyData m_pickBodyCache = {};
	mutable b4_RigidBodyData* m_pickBodyPinned = nullptr;
	mutable cudaEvent_t m_pickBodyEvent = nullptr;
	mutable bool m_pickBodyCacheValid = false;
	mutable bool m_pickBodyEventPending = false;
	///	Set by computeOverlappingPairs(), consumed by computeContacts().
	int m_numPairs;
	///	How many pairs the narrowphase's launch grids are sized for. Quantized and
	///	only ever grown, so the grids stay identical from step to step even as the
	///	pair count moves - which is what a captured CUDA graph requires.
	int m_pairsLaunchCapacity;
	///	Whether the broadphase's pair count is a capacity (in a step, with the count
	///	on the device).
	bool m_pairsAreCapacity = false;
	///	The robots' version (+1) the broadphase's candidate pairs were made for, 0: none yet.
	unsigned m_robotPairsVersion = 0;
	///	And the broadphase's proxies (b4_GpuSapBroadphaseCUDA::getProxyVersion) they were made for.
	unsigned m_robotPairsProxyVersion = 0;
	///	Set by batchContacts(), consumed by solveBatchedContacts().
	bool m_contactsPrepared;
	///	The ends of the last steps, for at most that many steps in flight (see
	///	stepSimulation).
	cudaEvent_t m_stepEnds[8] = {};
	long long m_numSteps = 0;
	///	The whole step's CUDA graph (see stepSimulation).
	cudaGraphExec_t m_stepExec = nullptr;
	bool m_lastStepSynced = true;
	bool m_stepGraphFailed = false;
	bool m_useStepGraph = true;
	//	every step's narrowphase counts on the device (setDeviceOnlyCounts): capturable by the caller
	bool m_deviceOnlyCounts = false;
	unsigned long long m_stepCaptures = 0;
	unsigned long long m_stepInstantiations = 0;
	///	The prepared contacts' count on the device (the narrowphase's), or 0.
	const int* m_preparedNumContactsGpu = nullptr;
	const int* m_externalContactCountGpu = nullptr;
	class b4_GpuNarrowPhaseCUDA* m_narrowphase;
	b4_Vector3 m_gravity;

	///	Multiplicative angular damping applied once per step, as in the original
	///	(0.99). See b4_GpuRigidBodyPipelineCUDA::setAngularDamping.
	float m_angularDamping;

	b4_Config m_config;

	///	The solve + integrate tail of a step, replayed from a CUDA graph. It is the
	///	only part of the step with no device-to-host copies in it, which is what
	///	makes it capturable; see b4_CudaGraphRegionCUDA.
	b4_CudaGraphRegionCUDA m_solveGraph;
	bool m_useCudaGraph = true;

	///	Solves and integrates each step when set (not owned); 0 means PGS +
	///	integrate. See b4_GpuStepSolverCUDA.h.
	class b4_GpuStepSolverCUDA* m_stepSolver = nullptr;
	class b4_GpuPrimalNewtonSolverCUDA* m_newton = nullptr; // owned
	class b4_GpuDviSolverCUDA* m_dvi = nullptr;  // owned
	class b4_GpuArticulationsCUDA* m_articulations = nullptr;  // owned, created when first used
	float m_bodyRegistrationMargin = 0.01f;               // initial AABB padding, also used by Bullet inertia
	int m_inertiaModel = 0;                               // b4_InertiaModelCUDA
	//	Center of mass offsets: bodies are simulated at their center of mass and posed in their body frame (as PhysX,
	//	Jolt, Box3D and MuJoCo); see b4_GpuRigidBodyPipelineCUDA::setCenterOfMassOffsets.
	bool m_comOffsets = true;
	b4_AlignedObjectArray<b4_Vector3> m_bodyLocalCenter;  // per body, in its body frame (zero: centered)
	b4_AlignedObjectArray<int> m_bodyBaseCollidable;      // per body, its collidable as given (before re-centering)
	struct RecenteredCollidable
	{
		int base;
		float center[3];
		int collidable;
	};
	b4_AlignedObjectArray<RecenteredCollidable> m_recenteredCollidables;  // cache: (base, center) -> collidable
	int m_comProxiesChecked = 0;  // robot link bodies already kept centered (prepareArticulations)
	//	Centers found at registration, applied at the next step (applyCenterOfMassOffsets): by then robot links are
	//	known, and a re-centered copy takes no collidable slot a later registration needs.
	b4_AlignedObjectArray<int> m_pendingCenterBodies;
	b4_AlignedObjectArray<b4_Vector3> m_pendingCenters;
	bool m_warnedNoRoomForCenter = false;
	b4_HashMap<int, b4_JointKeyCUDA> m_jointAssignments; // UID -> solver, iterations
	b4_HashMap<int, class b4_GpuJointSolverCUDA*> m_jointBackends;
	b4_HashMap<b4_JointKeyCUDA, b4_JointSolverBatchCUDA*> m_jointBatches;  // owned
	b4_Array<int> m_jointRoutingKey;
	int m_jointCouplingIterations = 4;  // B4_JOINT_COUPLING_ITERATIONS=n sets another default (8 before 2026-12-21)
	b4_CudaArray<int>* m_bodySolverGroups = nullptr;  // owned
	b4_Array<int> m_bodySolverGroupsHost;
	int m_numSolverGroups = 0;
	//	the articulations' pair filter version the solver groups were last checked against (validateSolverGroups)
	unsigned m_solverGroupsFilterVersion = 0;
	//	contacts of the caller's solved with the narrowphase's in every step (setExternalContacts), and the buffer
	//	the two are put together in, with its count on the device
	const b4_Contact4* m_externalContacts = nullptr;
	int m_externalCapacity = 0;
	const int* m_externalCountGpu = nullptr;
	b4_CudaArray<b4_Contact4>* m_combinedContacts = nullptr;  // owned
	b4_CudaArray<int>* m_combinedCountGpu = nullptr;          // owned
	b4_BatchingModeCUDA m_jointBatchingMode = B4_BATCHING_PARALLEL;
	///	Soft joints' warm starts imported (importWarmState) for the batches the next step makes, by batch key.
	b4_HashMap<b4_JointKeyCUDA, b4_Array<unsigned char>> m_pendingSoftJoints;

	//	Optional per-body simulation properties (kinematic, rollingResistance, tangentVelocity,
	//	collision group/mask, sensor, disabled) & disabled collision pair set. Allocated lazily.
	b4_Array<b4_BodyProperties> m_bodyPropsHost;
	b4_CudaArray<b4_BodyProperties>* m_bodyPropsGpu = nullptr;  // owned
	bool m_bodyPropsDirty = false;
	int m_bodyPropsVersion = 0;  //	bumped at each upload of the properties (for caches built from them)
	bool m_queryAabbsStale = false;  //	a step moved the bodies after computing their AABBs (refreshQueryAabbs)
	b4_Array<int> m_bodyEnvHost;                    //	setBodyEnvironments: one per body (empty: none set)
	b4_CudaArray<int>* m_bodyEnvGpu = nullptr;      //	owned
	bool m_bodyEnvDirty = false;
	bool m_hasSolverBodyProps = false;  // true only when kinematic/rolling/conveyor/damping/gravity/dof/disabled set (keeps CPU SIMD8 fast for filter/sensor-only!)

	b4_Array<unsigned long long> m_filterPairsHost;
	b4_CudaArray<unsigned long long>* m_filterPairsGpu = nullptr;  // owned
	bool m_filterPairsDirty = false;

	//	Sensor & contact events (opt-in)
	bool m_enableContactEvents = false;
	float m_hitSpeedThreshold = 1.0f;
	b4_CudaArray<b4_ContactEvent>* m_sensorEventsGpu = nullptr;  // owned
	b4_CudaArray<int>* m_sensorEventCountGpu = nullptr;          // owned
	b4_Array<b4_ContactEvent> m_sensorEventsHost;
	b4_Array<b4_ContactEvent> m_contactBeginEventsHost;
	b4_Array<b4_ContactEvent> m_contactPersistEventsHost;
	b4_Array<b4_ContactEvent> m_contactEndEventsHost;
	b4_Array<b4_ContactEvent> m_contactHitEventsHost;
	b4_HashMap<unsigned long long, b4_ContactEvent> m_prevContactPairs;

	//	Madrona-inspired stable-slot generational handles, free-list & dynamic motion-type/mutation support
	b4_Array<unsigned int> m_bodyGenerations;
	b4_Array<int> m_freeBodySlots;
	b4_Array<float> m_savedDynamicMass;
	b4_Array<b4_Matrix3x3> m_savedLocalInvInertia;
	b4_Array<b4_BodyMutationCmd> m_pendingMutations;

	//	Per-triangle surface tangent velocities (concave conveyor meshes, lazy)
	b4_Array<b4_cuFloat4> m_triTangentVelsHost;
	b4_Array<int> m_bodyTriTangentOffsetsHost;
	b4_Array<int> m_bodyTriTangentCountsHost;
	b4_CudaArray<b4_cuFloat4>* m_triTangentVelsGpu = nullptr;   // owned
	b4_CudaArray<int>* m_bodyTriTangentOffsetsGpu = nullptr;    // owned
	b4_CudaArray<int>* m_bodyTriTangentCountsGpu = nullptr;     // owned
	bool m_triTangentDirty = false;

	//	Swept TOI CCD (opt-in per bullet body)
	b4_Array<int> m_bulletBodies;
	b4_Array<float> m_bulletThresholds;

	//	Sleeping (opt-in)
	bool m_enableSleeping = false;
	bool m_exactCounts = false;  // setExactCounts: size every step by this step's counts (no capacity lag)
	float m_sleepLinThreshold = 0.08f;
	float m_sleepAngThreshold = 0.10f;
	float m_timeToSleep = 0.5f;
	int m_awakeBodyCount = 0;
	b4_Array<float> m_sleepTimers;

	//	Double-precision world origin offset (large worlds)
	double m_worldOriginOffset[3] = {0.0, 0.0, 0.0};
};

#endif  //B4_GPU_RIGIDBODY_PIPELINE_INTERNAL_DATA_CUDA_H
