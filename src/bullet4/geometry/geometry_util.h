/*
Copyright (c) 2003-2006 Gino van den Bergen / Erwin Coumans  https://bulletphysics.org

This software is provided 'as-is', without any express or implied warranty.
In no event will the authors be held liable for any damages arising from the use of this software.
Permission is granted to anyone to use this software for any purpose, 
including commercial applications, and to alter it and redistribute it freely, 
subject to the following restrictions:

1. The origin of this software must not be misrepresented; you must not claim that you wrote the original software. If you use this software in a product, an acknowledgment in the product documentation would be appreciated but is not required.
2. Altered source versions must be plainly marked as such, and must not be misrepresented as being the original software.
3. This notice may not be removed or altered from any source distribution.
*/

#ifndef B4_GEOMETRY_UTIL_H
#define B4_GEOMETRY_UTIL_H

#include "bullet4/common/vector3.h"
#include "bullet4/common/aligned_object_array.h"

///The b4_GeometryUtil helper class provides a few methods to convert between plane equations and vertices.
class b4_GeometryUtil
{
public:
	static void getPlaneEquationsFromVertices(b4_AlignedObjectArray<b4_Vector3>& vertices, b4_AlignedObjectArray<b4_Vector3>& planeEquationsOut);

	static void getVerticesFromPlaneEquations(const b4_AlignedObjectArray<b4_Vector3>& planeEquations, b4_AlignedObjectArray<b4_Vector3>& verticesOut);

	static bool isInside(const b4_AlignedObjectArray<b4_Vector3>& vertices, const b4_Vector3& planeNormal, b4_Scalar margin);

	static bool isPointInsidePlanes(const b4_AlignedObjectArray<b4_Vector3>& planeEquations, const b4_Vector3& point, b4_Scalar margin);

	static bool areVerticesBehindPlane(const b4_Vector3& planeNormal, const b4_AlignedObjectArray<b4_Vector3>& vertices, b4_Scalar margin);
};

#endif  //B4_GEOMETRY_UTIL_H
