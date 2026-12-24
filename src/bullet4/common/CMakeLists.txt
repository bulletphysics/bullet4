# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


INCLUDE_DIRECTORIES(
	${BULLET_PHYSICS_SOURCE_DIR}/src
)

SET(b4_Common_SRCS
	aligned_allocator.cpp
	vector3.cpp
	logging.cpp
)

SET(b4_Common_HDRS
	aligned_allocator.h
	aligned_object_array.h
	array.h
	deterministic_math.h
	hash_map.h
	intrinsics.h
	sort.h
	span.h
	status.h
	temp_allocator.h
	hash_map.h
	logging.h
	matrix3x3.h
	min_max.h
	pool_allocator.h
	quad_word.h
	quaternion.h
	random.h
	scalar.h
	stack_alloc.h
	transform.h
	transform_util.h
	vector3.h
	shared/float4.h
	shared/int2.h
	shared/int4.h
	shared/mat3x3.h
	shared/platform_definitions.h
	shared/quat.h
)

ADD_LIBRARY(b4_Common ${b4_Common_SRCS} ${b4_Common_HDRS})
SET_TARGET_PROPERTIES(b4_Common PROPERTIES VERSION ${BULLET_VERSION})
SET_TARGET_PROPERTIES(b4_Common PROPERTIES SOVERSION ${BULLET_VERSION})

IF (INSTALL_LIBS)
	IF (NOT INTERNAL_CREATE_DISTRIBUTABLE_MSVC_PROJECTFILES)
		#FILES_MATCHING requires CMake 2.6
		IF (${CMAKE_MAJOR_VERSION}.${CMAKE_MINOR_VERSION} GREATER 2.5)
			IF (APPLE AND BUILD_SHARED_LIBS AND FRAMEWORK)
				INSTALL(TARGETS b4_Common DESTINATION .)
			ELSE (APPLE AND BUILD_SHARED_LIBS AND FRAMEWORK)
				INSTALL(TARGETS b4_Common
					RUNTIME DESTINATION bin
					LIBRARY DESTINATION lib${LIB_SUFFIX}
					ARCHIVE DESTINATION lib${LIB_SUFFIX})
				INSTALL(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
DESTINATION ${INCLUDE_INSTALL_DIR} FILES_MATCHING PATTERN "*.h"  PATTERN
".svn" EXCLUDE PATTERN "CMakeFiles" EXCLUDE)
			ENDIF (APPLE AND BUILD_SHARED_LIBS AND FRAMEWORK)
		ENDIF (${CMAKE_MAJOR_VERSION}.${CMAKE_MINOR_VERSION} GREATER 2.5)

		IF (APPLE AND BUILD_SHARED_LIBS AND FRAMEWORK)
			SET_TARGET_PROPERTIES(b4_Common PROPERTIES FRAMEWORK true)
			SET_TARGET_PROPERTIES(b4_Common PROPERTIES PUBLIC_HEADER "${b4_Common_HDRS}")
		ENDIF (APPLE AND BUILD_SHARED_LIBS AND FRAMEWORK)
	ENDIF (NOT INTERNAL_CREATE_DISTRIBUTABLE_MSVC_PROJECTFILES)
ENDIF (INSTALL_LIBS)
