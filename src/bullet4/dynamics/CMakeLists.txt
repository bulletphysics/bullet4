# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


INCLUDE_DIRECTORIES(
	${BULLET_PHYSICS_SOURCE_DIR}/src
)

SET(b4_Dynamics_SRCS
	cpu_rigid_body_pipeline.cpp
	ConstraintSolver/fixed_constraint.cpp
	ConstraintSolver/generic6_dof_constraint.cpp
	ConstraintSolver/pgs_jacobi_solver.cpp
	ConstraintSolver/point2_point_constraint.cpp
	ConstraintSolver/typed_constraint.cpp
)

SET(b4_Dynamics_HDRS
	  cpu_rigid_body_pipeline.h
	ConstraintSolver/contact_solver_info.h
	ConstraintSolver/fixed_constraint.h
	ConstraintSolver/generic6_dof_constraint.h
	ConstraintSolver/jacobian_entry.h
	ConstraintSolver/pgs_jacobi_solver.h
	ConstraintSolver/point2_point_constraint.h
	ConstraintSolver/solver_body.h
	ConstraintSolver/solver_constraint.h
	ConstraintSolver/typed_constraint.h
	shared/contact_constraint4.h
	shared/convert_constraint4.h
	shared/inertia.h
	shared/integrate_transforms.h
)

ADD_LIBRARY(b4_Dynamics ${b4_Dynamics_SRCS} ${b4_Dynamics_HDRS})
if (BUILD_SHARED_LIBS)
  target_link_libraries(b4_Dynamics b4_Collision)
endif ()
SET_TARGET_PROPERTIES(b4_Dynamics PROPERTIES VERSION ${BULLET_VERSION})
SET_TARGET_PROPERTIES(b4_Dynamics PROPERTIES SOVERSION ${BULLET_VERSION})

IF (INSTALL_LIBS)
	IF (NOT INTERNAL_CREATE_DISTRIBUTABLE_MSVC_PROJECTFILES)
		#FILES_MATCHING requires CMake 2.6
		IF (${CMAKE_MAJOR_VERSION}.${CMAKE_MINOR_VERSION} GREATER 2.5)
			IF (APPLE AND BUILD_SHARED_LIBS AND FRAMEWORK)
				INSTALL(TARGETS b4_Dynamics DESTINATION .)
			ELSE (APPLE AND BUILD_SHARED_LIBS AND FRAMEWORK)
				INSTALL(TARGETS b4_Dynamics
					RUNTIME DESTINATION bin
					LIBRARY DESTINATION lib${LIB_SUFFIX}
					ARCHIVE DESTINATION lib${LIB_SUFFIX})
				INSTALL(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
DESTINATION ${INCLUDE_INSTALL_DIR} FILES_MATCHING PATTERN "*.h"  PATTERN
".svn" EXCLUDE PATTERN "CMakeFiles" EXCLUDE)
			ENDIF (APPLE AND BUILD_SHARED_LIBS AND FRAMEWORK)
		ENDIF (${CMAKE_MAJOR_VERSION}.${CMAKE_MINOR_VERSION} GREATER 2.5)

		IF (APPLE AND BUILD_SHARED_LIBS AND FRAMEWORK)
			SET_TARGET_PROPERTIES(b4_Dynamics PROPERTIES FRAMEWORK true)
			SET_TARGET_PROPERTIES(b4_Dynamics PROPERTIES PUBLIC_HEADER "${b4_Dynamics_HDRS}")
		ENDIF (APPLE AND BUILD_SHARED_LIBS AND FRAMEWORK)
	ENDIF (NOT INTERNAL_CREATE_DISTRIBUTABLE_MSVC_PROJECTFILES)
ENDIF (INSTALL_LIBS)
