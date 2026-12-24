// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
See b4_RobotIkCUDA.h.

One thread per problem: the kinematics of a chain are serial, and a problem's
matrices are small (J J^T has at most kIkMaxRows rows). The bodies' poses and J
live in the problem's scratch in global memory (their sizes are the model's), J J^T
and its factor in local memory.
*/
#include "robot_ik_cuda.h"

#include <cfloat>

#include "spatial_cuda.h"
#include "bullet4/shared/launch.h"

namespace b4_cuda
{
namespace robot
{
namespace
{
using namespace spatial;

struct Quat
{
	float3 v;
	float s;
};

__device__ __forceinline__ float3 v3(const b4_cuFloat4& a) { return make_float3(a.x, a.y, a.z); }
__device__ __forceinline__ Quat quatOf(const b4_cuFloat4& a) { return Quat{make_float3(a.x, a.y, a.z), a.w}; }
__device__ __forceinline__ float3 load3(const float* p) { return make_float3(p[0], p[1], p[2]); }
__device__ __forceinline__ Quat loadQuat(const float* p) { return Quat{make_float3(p[0], p[1], p[2]), p[3]}; }
__device__ __forceinline__ Quat mulQuat(const Quat& a, const Quat& b)
{
	return Quat{add(add(scale(a.s, b.v), scale(b.s, a.v)), cross3(a.v, b.v)), a.s * b.s - dot3(a.v, b.v)};
}
__device__ __forceinline__ Quat conjugate(const Quat& q) { return Quat{scale(-1.f, q.v), q.s}; }
__device__ __forceinline__ Quat normalize(const Quat& q)
{
	const float lengthSq = dot3(q.v, q.v) + q.s * q.s;
	if (lengthSq < 1000.f * FLT_MIN)
		return Quat{make_float3(0.f, 0.f, 0.f), 1.f};
	const float s = rsqrtf(lengthSq);
	return Quat{scale(s, q.v), s * q.s};
}
__device__ __forceinline__ float3 rotate(const Quat& q, float3 v)
{
	const float3 t = scale(2.f, cross3(q.v, v));
	return add(add(v, scale(q.s, t)), cross3(q.v, t));
}

//	A body's pose in the scratch: position (3), pad, quaternion (4).
__device__ __forceinline__ void storePose(float* p, float3 position, const Quat& o)
{
	p[0] = position.x;
	p[1] = position.y;
	p[2] = position.z;
	p[3] = 0.f;
	p[4] = o.v.x;
	p[5] = o.v.y;
	p[6] = o.v.z;
	p[7] = o.s;
}

//	Forward kinematics of the joints q, as b4_RobotDynamicsCUDA's (in the robot's
//	frame, not about a reference point): the bodies are in depth-first order, so
//	each one's parent is done before it.
__device__ void kinematics(const Model& m, const Body* bodies, const float* robotQ, const float* q, float* poses)
{
	if (m.floating)
		storePose(poses, load3(robotQ), normalize(loadQuat(robotQ + 3)));
	else
		storePose(poses, v3(m.basePosition), quatOf(m.baseRotation));
	for (int i = 1; i < m.numBodies; ++i)
	{
		const Body& b = bodies[i];
		const float* parent = poses + 8 * b.parent;
		const Quat parentQuat = loadQuat(parent + 4);
		const Quat jointQuat = mulQuat(parentQuat, quatOf(b.rotation));
		float3 position = add(load3(parent), rotate(parentQuat, v3(b.translation)));
		const float3 axis = v3(b.axis);
		Quat o = jointQuat;
		if (b.joint == kJointRevolute)
		{
			float sn, cs;
			sincosf(0.5f * q[i - 1], &sn, &cs);
			o = mulQuat(jointQuat, Quat{scale(sn, axis), cs});
		}
		else
			position = add(position, scale(q[i - 1], rotate(jointQuat, axis)));
		storePose(poses + 8 * i, position, o);
	}
}

//	The rotation vector of a unit quaternion (the shorter way).
__device__ __forceinline__ float3 rotationVector(Quat q)
{
	if (q.s < 0.f)
		q = Quat{scale(-1.f, q.v), -q.s};
	const float sinHalf = sqrtf(dot3(q.v, q.v));
	if (sinHalf < 1e-7f)
		return scale(2.f, q.v);
	return scale(2.f * atan2f(sinHalf, q.s) / sinHalf, q.v);
}

//	Solves A z = b for the symmetric positive semidefinite A (n x n, row-major) of
//	J J^T: by its Cholesky factor (damped: A + lambda^2 I is positive definite), or
//	by its eigenvalues (cyclic Jacobi), whose inverses above a tolerance give the
//	pseudo-inverse A^+ - J^T (J J^T)^+ is J^+, as TDS's pseudo_inverse(J).
struct Solver
{
	float a[kIkMaxRows * kIkMaxRows];  // the factor L, or the eigenvectors V (columns)
	float d[kIkMaxRows];               // the eigenvalues' inverses (0: none)
	int n;
	bool pinv;

	__device__ void factor(float* m, int rows, bool pseudoInverse)
	{
		n = rows;
		pinv = pseudoInverse;
		if (!pinv)
		{
			//	in place, the lower triangle
			for (int j = 0; j < n; ++j)
			{
				float s = m[j * n + j];
				for (int k = 0; k < j; ++k)
					s -= m[j * n + k] * m[j * n + k];
				const float pivot = sqrtf(fmaxf(s, 1e-20f));
				m[j * n + j] = pivot;
				for (int i = j + 1; i < n; ++i)
				{
					float t = m[i * n + j];
					for (int k = 0; k < j; ++k)
						t -= m[i * n + k] * m[j * n + k];
					m[i * n + j] = t / pivot;
				}
			}
			for (int i = 0; i < n * n; ++i)
				a[i] = m[i];
			return;
		}
		for (int i = 0; i < n; ++i)
			for (int j = 0; j < n; ++j)
				a[i * n + j] = i == j ? 1.f : 0.f;
		for (int sweep = 0; sweep < 32; ++sweep)
		{
			float off = 0.f, diagonal = 0.f;
			for (int i = 0; i < n; ++i)
			{
				diagonal += m[i * n + i] * m[i * n + i];
				for (int j = i + 1; j < n; ++j)
					off += m[i * n + j] * m[i * n + j];
			}
			if (off <= 1e-14f * diagonal || off < 1e-30f)
				break;
			for (int p = 0; p < n; ++p)
				for (int q = p + 1; q < n; ++q)
				{
					const float apq = m[p * n + q];
					if (fabsf(apq) < 1e-30f)
						continue;
					//	A <- P^T A P zeroes A(p, q): P = [c s; -s c] in the plane p, q
					const float theta = (m[q * n + q] - m[p * n + p]) / (2.f * apq);
					const float t = copysignf(1.f, theta) / (fabsf(theta) + sqrtf(theta * theta + 1.f));
					const float c = rsqrtf(t * t + 1.f), s = t * c;
					for (int k = 0; k < n; ++k)
					{
						const float kp = m[k * n + p], kq = m[k * n + q];
						m[k * n + p] = c * kp - s * kq;
						m[k * n + q] = s * kp + c * kq;
					}
					for (int k = 0; k < n; ++k)
					{
						const float pk = m[p * n + k], qk = m[q * n + k];
						m[p * n + k] = c * pk - s * qk;
						m[q * n + k] = s * pk + c * qk;
					}
					for (int k = 0; k < n; ++k)
					{
						const float kp = a[k * n + p], kq = a[k * n + q];
						a[k * n + p] = c * kp - s * kq;
						a[k * n + q] = s * kp + c * kq;
					}
				}
		}
		float largest = 0.f;
		for (int i = 0; i < n; ++i)
			largest = fmaxf(largest, m[i * n + i]);
		const float tolerance = fmaxf(1e-5f * largest, 1e-12f);
		for (int i = 0; i < n; ++i)
			d[i] = m[i * n + i] > tolerance ? 1.f / m[i * n + i] : 0.f;
	}

	__device__ void solve(const float* b, float* z) const
	{
		if (!pinv)
		{
			for (int i = 0; i < n; ++i)
			{
				float s = b[i];
				for (int k = 0; k < i; ++k)
					s -= a[i * n + k] * z[k];
				z[i] = s / a[i * n + i];
			}
			for (int i = n - 1; i >= 0; --i)
			{
				float s = z[i];
				for (int k = i + 1; k < n; ++k)
					s -= a[k * n + i] * z[k];
				z[i] = s / a[i * n + i];
			}
			return;
		}
		//	z = V D^+ V^T b
		float y[kIkMaxRows];
		for (int j = 0; j < n; ++j)
		{
			float s = 0.f;
			for (int i = 0; i < n; ++i)
				s += a[i * n + j] * b[i];
			y[j] = s * d[j];
		}
		for (int i = 0; i < n; ++i)
		{
			float s = 0.f;
			for (int j = 0; j < n; ++j)
				s += a[i * n + j] * y[j];
			z[i] = s;
		}
	}
};

__global__ void ikKernel(Tables t, IkBatch batch, IkSettings settings)
{
	const int p = blockIdx.x * blockDim.x + threadIdx.x;
	if (p >= batch.numProblems)
		return;
	const Robot r = t.robots[batch.robots[p]];
	const Model m = t.models[r.model];
	const Body* bodies = t.bodies + m.firstBody;
	const Link* links = t.links + m.firstLink;
	const int nj = batch.numJoints;
	const int qBase = m.floating ? 7 : 0;
	const IkTarget* targets = batch.targets + (size_t)p * batch.numTargets;
	float* q = batch.q + (size_t)p * nj;
	float* poses = batch.scratch + (size_t)p * ikScratchFloats(batch.numBodies, nj, 6 * batch.numTargets);
	float* J = poses + 8 * batch.numBodies;  // rows x nj, row-major
	float* delta = J + 6 * batch.numTargets * nj;
	float* pull = delta + nj;

	int rows = 0;
	for (int k = 0; k < batch.numTargets; ++k)
		rows += targets[k].orientation ? 6 : 3;
	for (int j = 0; j < nj; ++j)
		q[j] = batch.seeds ? batch.seeds[(size_t)p * nj + j] : r.q[qBase + j];
	const float* reference = batch.references ? batch.references + (size_t)p * nj : nullptr;
	const bool factorFor = settings.method != IK_JACOBIAN_TRANSPOSE || (reference && settings.nullspace);
	const bool pinv = settings.method == IK_PSEUDO_INVERSE;
	const float damping = settings.method == IK_DAMPED_LEAST_SQUARES
							  ? settings.lambda * settings.lambda
							  : (pinv ? 0.f : fmaxf(settings.lambda * settings.lambda, 1e-6f));

	Solver solver;
	float e[kIkMaxRows], z[kIkMaxRows];
	float residual = -1.f;
	int status = IK_FAILED;
	int iter = 0;
	for (; iter < settings.maxIterations; ++iter)
	{
		kinematics(m, bodies, r.q, q, poses);
		//	J and e of the targets' rows
		for (int i = 0; i < rows * nj; ++i)
			J[i] = 0.f;
		for (int k = 0, row = 0; k < batch.numTargets; ++k)
		{
			const IkTarget& target = targets[k];
			const Link& link = links[target.link];
			const float* pose = poses + 8 * link.body;
			const Quat bodyQuat = loadQuat(pose + 4);
			const Quat linkQuat = normalize(mulQuat(bodyQuat, quatOf(link.rotation)));
			const float3 linkPos = add(load3(pose), rotate(bodyQuat, v3(link.translation)));
			const float3 x = add(linkPos, rotate(linkQuat, v3(target.bodyPoint)));
			const float3 d = sub(v3(target.position), x);
			e[row] = d.x;
			e[row + 1] = d.y;
			e[row + 2] = d.z;
			if (target.orientation)
			{
				const float3 w = rotationVector(mulQuat(normalize(quatOf(target.rotation)), conjugate(linkQuat)));
				e[row + 3] = w.x;
				e[row + 4] = w.y;
				e[row + 5] = w.z;
			}
			//	the joints that move the link: its body's and its ancestors'
			for (int i = link.body; i > 0; i = bodies[i].parent)
			{
				const float* bp = poses + 8 * i;
				const float3 a = rotate(loadQuat(bp + 4), v3(bodies[i].axis));
				const int c = i - 1;
				const bool revolute = bodies[i].joint == kJointRevolute;
				const float3 linear = revolute ? cross3(a, sub(x, load3(bp))) : a;
				J[row * nj + c] = linear.x;
				J[(row + 1) * nj + c] = linear.y;
				J[(row + 2) * nj + c] = linear.z;
				if (target.orientation && revolute)
				{
					J[(row + 3) * nj + c] = a.x;
					J[(row + 4) * nj + c] = a.y;
					J[(row + 5) * nj + c] = a.z;
				}
			}
			row += target.orientation ? 6 : 3;
		}
		float sq = 0.f;
		for (int i = 0; i < rows; ++i)
			sq += e[i] * e[i];
		residual = sqrtf(sq);
		//	abort if we are getting "close"
		if (residual < settings.targetTolerance)
		{
			status = IK_REACHED;
			break;
		}

		if (factorFor)
		{
			float A[kIkMaxRows * kIkMaxRows];
			for (int i = 0; i < rows; ++i)
				for (int k = 0; k <= i; ++k)
				{
					float s = 0.f;
					for (int j = 0; j < nj; ++j)
						s += J[i * nj + j] * J[k * nj + j];
					A[i * rows + k] = A[k * rows + i] = s;
				}
			for (int i = 0; i < rows; ++i)
				A[i * rows + i] += damping;
			solver.factor(A, rows, pinv);
		}
		if (settings.method == IK_JACOBIAN_TRANSPOSE)
			for (int i = 0; i < rows; ++i)
				z[i] = e[i];
		else
			solver.solve(e, z);
		//	delta = J^T z
		for (int j = 0; j < nj; ++j)
		{
			float s = 0.f;
			for (int i = 0; i < rows; ++i)
				s += J[i * nj + j] * z[i];
			delta[j] = s;
		}

		float stepSq = 0.f;
		for (int j = 0; j < nj; ++j)
		{
			q[j] += settings.alpha * delta[j];
			stepSq += delta[j] * delta[j];
		}
		if (reference)
		{
			//	keep the joints close to the reference, in J's null space with nullspace
			for (int j = 0; j < nj; ++j)
				pull[j] = settings.referenceWeight * (reference[j] - q[j]);
			if (settings.nullspace)
			{
				float jv[kIkMaxRows], y[kIkMaxRows];
				for (int i = 0; i < rows; ++i)
				{
					float s = 0.f;
					for (int j = 0; j < nj; ++j)
						s += J[i * nj + j] * pull[j];
					jv[i] = s;
				}
				solver.solve(jv, y);
				for (int j = 0; j < nj; ++j)
				{
					float s = 0.f;
					for (int i = 0; i < rows; ++i)
						s += J[i * nj + j] * y[i];
					pull[j] -= s;
				}
			}
			for (int j = 0; j < nj; ++j)
				q[j] += pull[j];
		}
		if (settings.clamp)
			for (int j = 0; j < nj; ++j)
			{
				float lower = bodies[j + 1].limits.x, upper = bodies[j + 1].limits.y;
				if (batch.lower)
					lower = batch.lower[(size_t)p * nj + j];
				if (batch.upper)
					upper = batch.upper[(size_t)p * nj + j];
				if (lower <= upper)
					q[j] = fminf(fmaxf(q[j], lower), upper);
			}
		if (stepSq < settings.stepTolerance * settings.stepTolerance)
		{
			status = IK_CONVERGED;
			break;
		}
	}
	if (batch.writeTargets)
		for (int j = 0; j < nj; ++j)
			r.control[4 * j] = q[j];
	if (batch.results)
	{
		float* out = batch.results + 4 * (size_t)p;
		out[0] = (float)iter;
		out[1] = (float)status;
		out[2] = residual;
		out[3] = (float)rows;
	}
}

}  // namespace

void solveIk(const Tables& tables, const IkBatch& batch, const IkSettings& settings, cudaStream_t stream)
{
	if (batch.numProblems <= 0)
		return;
	const int threads = 64;
	B4_LAUNCH(ikKernel, (batch.numProblems + threads - 1) / threads, threads, 0, stream)(tables, batch, settings);
}

}  // namespace robot
}  // namespace b4_cuda
