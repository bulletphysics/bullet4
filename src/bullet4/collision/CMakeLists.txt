# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


INCLUDE_DIRECTORIES(
	${BULLET_PHYSICS_SOURCE_DIR}/src
)

SET(b4_Collision_SRCS
	BroadPhaseCollision/dynamic_bvh.cpp
	BroadPhaseCollision/dynamic_bvh_broadphase.cpp
	BroadPhaseCollision/overlapping_pair_cache.cpp
	NarrowPhaseCollision/convex_utility.cpp
	NarrowPhaseCollision/cpu_narrow_phase.cpp
)

SET(b4_CollisionBroadPhase_HDRS
	BroadPhaseCollision/broadphase_callback.h
	BroadPhaseCollision/dynamic_bvh.h
	BroadPhaseCollision/dynamic_bvh_broadphase.h
	BroadPhaseCollision/overlapping_pair.h
	BroadPhaseCollision/overlapping_pair_cache.h
)
SET(b4_CollisionBroadPhaseShared_HDRS
	BroadPhaseCollision/shared/aabb.h
)

SET(b4_CollisionNarrowPhase_HDRS
	NarrowPhaseCollision/config.h
	NarrowPhaseCollision/contact4.h
	NarrowPhaseCollision/convex_utility.h
	NarrowPhaseCollision/cpu_narrow_phase.h
	NarrowPhaseCollision/raycast_info.h
	NarrowPhaseCollision/rigid_body_cl.h
)
SET(b4_CollisionNarrowPhaseShared_HDRS

	NarrowPhaseCollision/shared/bvh_subtree_info_data.h
	NarrowPhaseCollision/shared/bvh_traversal.h
	NarrowPhaseCollision/shared/clip_faces.h
	NarrowPhaseCollision/shared/collidable.h
	NarrowPhaseCollision/shared/contact4_data.h
	NarrowPhaseCollision/shared/contact_convex_convex_sat.h
	NarrowPhaseCollision/shared/contact_sphere_sphere.h
	NarrowPhaseCollision/shared/convex_polyhedron_data.h
	NarrowPhaseCollision/shared/find_concave_sat_axis.h
	NarrowPhaseCollision/shared/find_separating_axis.h
	NarrowPhaseCollision/shared/new_contact_reduction.h
	NarrowPhaseCollision/shared/quantized_bvh_node_data.h
	NarrowPhaseCollision/shared/reduce_contacts.h
	NarrowPhaseCollision/shared/rigid_body_data.h
	NarrowPhaseCollision/shared/update_aabbs.h
)

SET(b4_Collision_HDRS
	${b4_CollisionBroadPhase_HDRS}
	${b4_CollisionBroadPhaseShared_HDRS}
	${b4_CollisionNarrowPhaseShared_HDRS}
	${b4_CollisionNarrowPhase_HDRS}
)

ADD_LIBRARY(b4_Collision ${b4_Collision_SRCS} ${b4_Collision_HDRS})
if (BUILD_SHARED_LIBS)
  target_link_libraries(b4_Collision b4_Geometry)
endif ()
SET_TARGET_PROPERTIES(b4_Collision PROPERTIES VERSION ${BULLET_VERSION})
SET_TARGET_PROPERTIES(b4_Collision PROPERTIES SOVERSION ${BULLET_VERSION})

IF (INSTALL_LIBS)
	IF (NOT INTERNAL_CREATE_DISTRIBUTABLE_MSVC_PROJECTFILES)
		#FILES_MATCHING requires CMake 2.6
		IF (${CMAKE_MAJOR_VERSION}.${CMAKE_MINOR_VERSION} GREATER 2.5)
			IF (APPLE AND BUILD_SHARED_LIBS AND FRAMEWORK)
				INSTALL(TARGETS b4_Collision DESTINATION .)
			ELSE (APPLE AND BUILD_SHARED_LIBS AND FRAMEWORK)
				INSTALL(TARGETS b4_Collision
					RUNTIME DESTINATION bin
					LIBRARY DESTINATION lib${LIB_SUFFIX}
					ARCHIVE DESTINATION lib${LIB_SUFFIX})
				INSTALL(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
DESTINATION ${INCLUDE_INSTALL_DIR} FILES_MATCHING PATTERN "*.h"  PATTERN
".svn" EXCLUDE PATTERN "CMakeFiles" EXCLUDE)
			ENDIF (APPLE AND BUILD_SHARED_LIBS AND FRAMEWORK)
		ENDIF (${CMAKE_MAJOR_VERSION}.${CMAKE_MINOR_VERSION} GREATER 2.5)

		IF (APPLE AND BUILD_SHARED_LIBS AND FRAMEWORK)
			SET_TARGET_PROPERTIES(b4_Collision PROPERTIES FRAMEWORK true)
			SET_TARGET_PROPERTIES(b4_Collision PROPERTIES PUBLIC_HEADER "${b4_Collision_HDRS}")
			# Have to list out sub-directories manually:
			#todo
			#SET_PROPERTY(SOURCE ${b4_CollisionBroadPhase_HDRS} PROPERTY MACOSX_PACKAGE_LOCATION Headers/BroadPhaseCollision)

		ENDIF (APPLE AND BUILD_SHARED_LIBS AND FRAMEWORK)
	ENDIF (NOT INTERNAL_CREATE_DISTRIBUTABLE_MSVC_PROJECTFILES)
ENDIF (INSTALL_LIBS)
