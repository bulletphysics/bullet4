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

#include "geometry_util.h"

/*
  Make sure this dummy function never changes so that it
  can be used by probes that are checking whether the
  library is actually installed.
*/
extern "C"
{
	void b4_BulletMathProbe();

	void b4_BulletMathProbe() {}
}

bool b4_GeometryUtil::isPointInsidePlanes(const b4_AlignedObjectArray<b4_Vector3>& planeEquations, const b4_Vector3& point, b4_Scalar margin)
{
	int numbrushes = planeEquations.size();
	for (int i = 0; i < numbrushes; i++)
	{
		const b4_Vector3& N1 = planeEquations[i];
		b4_Scalar dist = b4_Scalar(N1.dot(point)) + b4_Scalar(N1[3]) - margin;
		if (dist > b4_Scalar(0.))
		{
			return false;
		}
	}
	return true;
}

bool b4_GeometryUtil::areVerticesBehindPlane(const b4_Vector3& planeNormal, const b4_AlignedObjectArray<b4_Vector3>& vertices, b4_Scalar margin)
{
	int numvertices = vertices.size();
	for (int i = 0; i < numvertices; i++)
	{
		const b4_Vector3& N1 = vertices[i];
		b4_Scalar dist = b4_Scalar(planeNormal.dot(N1)) + b4_Scalar(planeNormal[3]) - margin;
		if (dist > b4_Scalar(0.))
		{
			return false;
		}
	}
	return true;
}

bool notExist(const b4_Vector3& planeEquation, const b4_AlignedObjectArray<b4_Vector3>& planeEquations);

bool notExist(const b4_Vector3& planeEquation, const b4_AlignedObjectArray<b4_Vector3>& planeEquations)
{
	int numbrushes = planeEquations.size();
	for (int i = 0; i < numbrushes; i++)
	{
		const b4_Vector3& N1 = planeEquations[i];
		if (planeEquation.dot(N1) > b4_Scalar(0.999))
		{
			return false;
		}
	}
	return true;
}

void b4_GeometryUtil::getPlaneEquationsFromVertices(b4_AlignedObjectArray<b4_Vector3>& vertices, b4_AlignedObjectArray<b4_Vector3>& planeEquationsOut)
{
	const int numvertices = vertices.size();
	// brute force:
	for (int i = 0; i < numvertices; i++)
	{
		const b4_Vector3& N1 = vertices[i];

		for (int j = i + 1; j < numvertices; j++)
		{
			const b4_Vector3& N2 = vertices[j];

			for (int k = j + 1; k < numvertices; k++)
			{
				const b4_Vector3& N3 = vertices[k];

				b4_Vector3 planeEquation, edge0, edge1;
				edge0 = N2 - N1;
				edge1 = N3 - N1;
				b4_Scalar normalSign = b4_Scalar(1.);
				for (int ww = 0; ww < 2; ww++)
				{
					planeEquation = normalSign * edge0.cross(edge1);
					if (planeEquation.length2() > b4_Scalar(0.0001))
					{
						planeEquation.normalize();
						if (notExist(planeEquation, planeEquationsOut))
						{
							planeEquation[3] = -planeEquation.dot(N1);

							//check if inside, and replace supportingVertexOut if needed
							if (areVerticesBehindPlane(planeEquation, vertices, b4_Scalar(0.01)))
							{
								planeEquationsOut.push_back(planeEquation);
							}
						}
					}
					normalSign = b4_Scalar(-1.);
				}
			}
		}
	}
}

void b4_GeometryUtil::getVerticesFromPlaneEquations(const b4_AlignedObjectArray<b4_Vector3>& planeEquations, b4_AlignedObjectArray<b4_Vector3>& verticesOut)
{
	const int numbrushes = planeEquations.size();
	// brute force:
	for (int i = 0; i < numbrushes; i++)
	{
		const b4_Vector3& N1 = planeEquations[i];

		for (int j = i + 1; j < numbrushes; j++)
		{
			const b4_Vector3& N2 = planeEquations[j];

			for (int k = j + 1; k < numbrushes; k++)
			{
				const b4_Vector3& N3 = planeEquations[k];

				b4_Vector3 n2n3;
				n2n3 = N2.cross(N3);
				b4_Vector3 n3n1;
				n3n1 = N3.cross(N1);
				b4_Vector3 n1n2;
				n1n2 = N1.cross(N2);

				if ((n2n3.length2() > b4_Scalar(0.0001)) &&
					(n3n1.length2() > b4_Scalar(0.0001)) &&
					(n1n2.length2() > b4_Scalar(0.0001)))
				{
					//point P out of 3 plane equations:

					//	d1 ( N2 * N3 ) + d2 ( N3 * N1 ) + d3 ( N1 * N2 )
					//P =  -------------------------------------------------------------------------
					//   N1 . ( N2 * N3 )

					b4_Scalar quotient = (N1.dot(n2n3));
					if (b4_Fabs(quotient) > b4_Scalar(0.000001))
					{
						quotient = b4_Scalar(-1.) / quotient;
						n2n3 *= N1[3];
						n3n1 *= N2[3];
						n1n2 *= N3[3];
						b4_Vector3 potentialVertex = n2n3;
						potentialVertex += n3n1;
						potentialVertex += n1n2;
						potentialVertex *= quotient;

						//check if inside, and replace supportingVertexOut if needed
						if (isPointInsidePlanes(planeEquations, potentialVertex, b4_Scalar(0.01)))
						{
							verticesOut.push_back(potentialVertex);
						}
					}
				}
			}
		}
	}
}
