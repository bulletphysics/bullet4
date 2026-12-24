// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
Soft Step joint updates following Box3D's prepare / warm-start / solve / relax
schedule (Erin Catto, MIT, https://github.com/erincatto/box3d,
f8c4fe83dfe97aeb4037bd46600ad138df02efbc). This implementation adapts Bullet's
joint frames and position servos; it is not a byte-for-byte port of Box3D joints.
The upstream MIT notice is retained in BOX3D_LICENSE.txt.
Included in b4_JointSolverCUDA.cu's device namespace.
*/
struct SoftJointAxis
{
    b4_cuFloat4 n, a, b;
    float rhs;
};

// A row's angular axes times the bodies' inverse world inertias. A block computes them once, for its rows, in
// registers: its effective mass and its impulses' applications use them.
struct SoftJointInertia
{
    b4_cuFloat4 a, b;
};

__device__ void softJointGeometry(const b4_GpuGenericConstraint& c, const b4_RigidBodyCL& a,
                                 const b4_RigidBodyCL& b, SoftJointAxis* j, float bias, float invH)
{
    const auto zero = b4_cuMakeFloat4(0,0,0,0);
    for (int k=0; k<6; ++k) j[k] = {zero,zero,zero,0.f};
    const auto ra = qtRotate(a.m_quat,c.m_pivotInA), rb = qtRotate(b.m_quat,c.m_pivotInB);
    const auto d = b.m_pos + rb - a.m_pos - ra;
    if (c.m_constraintType != B4_GPU_SLIDER_CONSTRAINT_TYPE)
        for (int k=0; k<3; ++k)
        {
            auto n=zero; n.s[k]=1.f;
            j[k] = {n,cross3(ra,n),-cross3(rb,n),bias*d.s[k]};
        }
    if (c.m_constraintType == B4_GPU_FIXED_CONSTRAINT_TYPE || c.m_constraintType == B4_GPU_SLIDER_CONSTRAINT_TYPE)
    {
        b4_cuFloat4 axis; float angle;
        // Fixed and slider: m_relTargetAB is body-relative (qA^-1 * qB; createFixedConstraint converts the public
        // qA * qB^-1 once), so the target qB = qA * R stays valid when the pair rotates together.
        const auto target = qtMul(a.m_quat,c.m_relTargetAB);
        calculateDiffAxisAngleQuaternion(b.m_quat,target,&axis,&angle);
        const int start = c.m_constraintType == B4_GPU_SLIDER_CONSTRAINT_TYPE ? 0 : 3;
        for (int k=0; k<3; ++k)
        {
            auto n=zero; n.s[k]=1.f;
            j[start+k] = {zero,n,-n,-bias*angle*axis.s[k]};
        }
    }
    if (c.m_constraintType == B4_GPU_HINGE_CONSTRAINT_TYPE || c.m_constraintType == B4_GPU_SLIDER_CONSTRAINT_TYPE)
    {
        const auto axis = fastNormalize4(qtRotate(a.m_quat,c.m_axisInA));
        b4_cuFloat4 lp,lq;
        jointPlaneSpace(c.m_axisInA,&lp,&lq);
        const auto p=qtRotate(a.m_quat,lp), q=qtRotate(a.m_quat,lq);
        if (c.m_constraintType == B4_GPU_HINGE_CONSTRAINT_TYPE)
        {
            const auto error = cross3(axis,fastNormalize4(qtRotate(b.m_quat,c.m_axisInB)));
            j[3]={zero,p,-p,bias*dot3F4(error,p)};
            j[4]={zero,q,-q,bias*dot3F4(error,q)};
            const auto rel=qtMul(qtMul(qtInvert(a.m_quat),b.m_quat),qtInvert(c.m_relTargetAB));
            const float relSign=rel.w<0.f?-1.f:1.f;  // q and -q are the same rotation
            const float angle=2.f*atan2f(relSign*dot3F4(rel,c.m_axisInA),relSign*rel.w);
            const float errorAngle=atan2f(sinf(c.m_motor.x-angle),cosf(c.m_motor.x-angle));
            j[5]={zero,-axis,axis,c.m_motor.y+c.m_motor.z*invH*errorAngle};
        }
        else
        {
            for (int k=3; k<6; ++k)
            {
                auto n=k==3?p:k==4?q:-axis;
                j[k]={n,cross3(ra+d,n),-cross3(rb,n),bias*dot3F4(d,n)};
            }
            j[5].rhs=c.m_motor.y+c.m_motor.z*invH*(c.m_motor.x-dot3F4(d,axis));
        }
    }
}

__device__ __forceinline__ SoftJointInertia softJointInertia(const SoftJointAxis& j, const Matrix3x3& ia,
                                                            const Matrix3x3& ib)
{
    return {b4_cuMtMul1(ia,j.a),b4_cuMtMul1(ib,j.b)};
}

__device__ void softApply(const SoftJointAxis& j, const SoftJointInertia& m, float impulse, b4_RigidBodyCL& a,
                         b4_RigidBodyCL& b)
{
    if (a.m_invMass) { a.m_linVel += j.n*(a.m_invMass*impulse); a.m_angVel += m.a*impulse; }
    if (b.m_invMass) { b.m_linVel -= j.n*(b.m_invMass*impulse); b.m_angVel += m.b*impulse; }
}

// Small dense blocks: 3D anchor/orientation blocks and 2D perpendicular
// blocks. Recompute geometry-dependent effective mass in place. gamma adds
// soft-constraint compliance (impulse per unit velocity^-1): with it the block
// solves J v + gamma*lambda = rhs, the implicit viscous form used for damping. m: the rows' inertia products.
// (The row count a template argument: the loops unroll, the block stays in registers.)
template<int count>
__device__ void softBlockSolve(const SoftJointAxis* j, const SoftJointInertia* m, const float* lambda,
                              const b4_RigidBodyCL& a, const b4_RigidBodyCL& b, float gamma, float* delta)
{
    float k[3][3] = {}, rhs[3] = {};
    for (int u=0; u<count; ++u)
    {
        rhs[u]=j[u].rhs-dot3F4(j[u].n,a.m_linVel-b.m_linVel)-dot3F4(j[u].a,a.m_angVel)-dot3F4(j[u].b,b.m_angVel)-
            gamma*lambda[u];
        for (int v=0; v<count; ++v)
            k[u][v]=(a.m_invMass+b.m_invMass)*dot3F4(j[u].n,j[v].n)+
                dot3F4(j[u].a,m[v].a)+dot3F4(j[u].b,m[v].b);
        k[u][u]+=gamma;
    }
    // LDL^T solve of the positive semidefinite block. Locked/static axes
    // contribute zero rather than a NaN when the effective mass is singular.
    float diag[3]={};
    for (int u=0; u<count; ++u)
    {
        for (int v=0; v<u; ++v)
        {
            float x=k[u][v];
            for (int z=0; z<v; ++z) x-=k[u][z]*diag[z]*k[v][z];
            k[u][v]=diag[v]>1e-12f?x/diag[v]:0.f;
        }
        float x=k[u][u];
        for (int z=0; z<u; ++z) x-=k[u][z]*k[u][z]*diag[z];
        diag[u]=x;
        for (int v=0; v<u; ++v) rhs[u]-=k[u][v]*rhs[v];
    }
    for (int u=count-1; u>=0; --u)
    {
        delta[u]=diag[u]>1e-12f?rhs[u]/diag[u]:0.f;
        for (int v=u+1; v<count; ++v) delta[u]-=k[v][u]*delta[v];
    }
}

template<int count>
__device__ void softJointBlock(const SoftJointAxis* j, float* lambda,
                              b4_RigidBodyCL& a, b4_RigidBodyCL& b, const Matrix3x3& ia,
                              const Matrix3x3& ib, float massScale, float impulseScale, float limit)
{
    SoftJointInertia m[count];
    for (int u=0; u<count; ++u) m[u]=softJointInertia(j[u],ia,ib);
    float delta[3]={};
    softBlockSolve<count>(j,m,lambda,a,b,0.f,delta);
    for (int u=0; u<count; ++u)
    {
        float next=fminf(limit,fmaxf(-limit,lambda[u]+massScale*delta[u]-impulseScale*lambda[u]));
        softApply(j[u],m[u],next-lambda[u],a,b);
        lambda[u]=next;
    }
}

// Dissipation of a point joint's relative rotation, solved like the soft step's
// contacts: friction is a rigid zero-relative-spin block whose accumulated
// impulse is clamped to a ball of radius friction torque * h; damping is a
// zero-stiffness soft constraint, gamma = 1/(h*c), so its converged impulse is
// -c*h*(w_a-w_b) evaluated implicitly (unconditionally stable for any c).
__device__ void softAngularBlock(const SoftJointAxis* j, float* lambda, b4_RigidBodyCL& a, b4_RigidBodyCL& b,
                                const Matrix3x3& ia, const Matrix3x3& ib, float gamma, float limit)
{
    SoftJointInertia m[3];
    for (int u=0; u<3; ++u) m[u]=softJointInertia(j[u],ia,ib);
    float delta[3]={};
    softBlockSolve<3>(j,m,lambda,a,b,gamma,delta);
    float next[3]={lambda[0]+delta[0],lambda[1]+delta[1],lambda[2]+delta[2]};
    const float norm=sqrtf(next[0]*next[0]+next[1]*next[1]+next[2]*next[2]);
    const float scale=norm>limit?limit/norm:1.f;
    for (int u=0; u<3; ++u)
    {
        next[u]*=scale;
        softApply(j[u],m[u],next[u]-lambda[u],a,b);
        lambda[u]=next[u];
    }
}

__device__ void pointJointAngularAxes(SoftJointAxis* w)
{
    const auto zero = b4_cuMakeFloat4(0,0,0,0);
    for (int k=0; k<3; ++k) { auto n=zero; n.s[k]=1.f; w[k]={zero,n,-n,0.f}; }
}

__device__ __forceinline__ void softJointUnilateral(const SoftJointAxis& j, float& lambda,
                                                    b4_RigidBodyCL& a, b4_RigidBodyCL& b, const Matrix3x3& ia,
                                                    const Matrix3x3& ib, float loLimit, float hiLimit,
                                                    float massScale = 1.f, float impulseScale = 0.f)
{
    const SoftJointInertia m = softJointInertia(j, ia, ib);
    const float k = (a.m_invMass + b.m_invMass) * dot3F4(j.n, j.n) + dot3F4(j.a, m.a) + dot3F4(j.b, m.b);
    if (k <= 1e-12f)
        return;
    const float rhs = j.rhs - dot3F4(j.n, a.m_linVel - b.m_linVel) - dot3F4(j.a, a.m_angVel) - dot3F4(j.b, b.m_angVel);
    const float delta = rhs / k;
    const float next = fminf(hiLimit, fmaxf(loLimit, lambda + massScale * delta - impulseScale * lambda));
    softApply(j, m, next - lambda, a, b);
    lambda = next;
}

__device__ __forceinline__ void softSpringParams(float hertz, float dampingRatio, float h,
                                                 float& outBiasRate, float& outMassScale, float& outImpulseScale)
{
    const float omega = 6.28318531f * fminf(hertz, 0.25f / h);
    const float a1 = 2.f * dampingRatio + h * omega;
    const float a2 = h * omega * a1;
    const float a3 = 1.f / (1.f + a2);
    outBiasRate = omega / a1;
    outMassScale = a2 * a3;
    outImpulseScale = a3;
}

// A D6 with friction / damping on its relative spin in m_motor.x, .y (setJointDissipation): not a motor, wheel or
// angular drive, whose m_motor means something else.
__device__ __forceinline__ bool softD6Dissipative(const b4_GpuGenericConstraint& c)
{
    return !(c.m_flags & (B4_CONSTRAINT_FLAG_MOTOR | B4_CONSTRAINT_FLAG_ANGULAR_DRIVE)) && !((int)c.m_limit.w & 0xC0) &&
           (c.m_motor.x > 0.f || c.m_motor.y > 0.f);
}

__global__ void prepareSoftJointsImpl(int n, b4_GpuGenericConstraint* constraints, SoftJointState* states,
                                     bool clear, bool warmStarting, float h)
{
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    const auto& c=constraints[i]; auto& s=states[i];
    bool reset=clear || !warmStarting || !(c.m_flags & B4_CONSTRAINT_FLAG_ENABLED);
    // A gear's / rack's travel (slots 6-11) is its position error, not a warm start: it outlives steps without warm
    // starting, and restarts from the current pose only with a new state (clear) or while the joint is disabled.
    const bool keepTravel=(c.m_constraintType==B4_GPU_GEAR_CONSTRAINT_TYPE ||
        c.m_constraintType==B4_GPU_RACK_AND_PINION_CONSTRAINT_TYPE) && !clear &&
        (c.m_flags & B4_CONSTRAINT_FLAG_ENABLED) && (s.flags & B4_SOFT_STATE_TRAVEL);
    if (reset) for (int k=0;k<(keepTravel?6:12);++k) s.impulse[k]=0.f;
    if (c.m_constraintType==B4_GPU_D6_CONSTRAINT_TYPE && (c.m_flags & B4_CONSTRAINT_FLAG_D6_LIMITS) &&
        !((int)c.m_limit.w & 0xC0))
    {
        // Per-axis limits (solveSoftD6Limits): keep each bound's impulse on its side of zero, drop those of DOFs no
        // longer limited (a locked DOF's slot 0-5 is its lock's). The cone's is slot 4's, an upper bound.
        const int locked=(int)c.m_limit.w, limited=(int)c.m_limit.z;
        const bool cone=(limited&0x30)==0x30;
        for (int k=0;k<6;++k)
        {
            float& lo=s.impulse[k]; float& hi=s.impulse[6+k];
            if (!((limited>>k)&1)) { if (!((locked>>k)&1)) lo=0.f; hi=0.f; }
            else if (k<3) { lo=fminf(lo,0.f); hi=fmaxf(hi,0.f); }  // linear: a positive impulse closes the gap
            else if (cone && k>3) { lo=k==4?fminf(lo,0.f):0.f; hi=0.f; }
            else { lo=fmaxf(lo,0.f); hi=fminf(hi,0.f); }
        }
    }
    if (c.m_constraintType==B4_GPU_POINT2POINT_CONSTRAINT_TYPE)
    {
        // Keep warm-started friction/motor inside this step's cone; drop disabled terms.
        const bool hasSphMotor = (c.m_flags & B4_CONSTRAINT_FLAG_MOTOR) != 0;
        const float limit = (hasSphMotor ? c.m_motor.w : c.m_motor.y) * h;
        const float norm=sqrtf(s.impulse[3]*s.impulse[3]+s.impulse[4]*s.impulse[4]+s.impulse[5]*s.impulse[5]);
        const float scale=limit>0.f ? (norm>limit?limit/norm:1.f) : 0.f;
        for (int k=3;k<6;++k) s.impulse[k]*=scale;
        if (hasSphMotor || !(c.m_motor.x>0.f)) for (int k=6;k<9;++k) s.impulse[k]=0.f;
        if (!(c.m_flags & B4_CONSTRAINT_FLAG_LIMIT)) for (int k=9;k<12;++k) s.impulse[k]=0.f;
    }
    {
        // D6 friction (dissipation 0-2) inside this step's ball, damping (3-5); none of either: zero.
        const bool d6=c.m_constraintType==B4_GPU_D6_CONSTRAINT_TYPE && softD6Dissipative(c);
        const float friction=d6 ? c.m_motor.y : 0.f, damping=d6 ? c.m_motor.x : 0.f;
        const float limit=friction*h;
        if (reset || !(limit>0.f)) for (int k=0;k<3;++k) s.dissipation[k]=0.f;  // (assigned: a new state is unset)
        else
        {
            const float norm=sqrtf(s.dissipation[0]*s.dissipation[0]+s.dissipation[1]*s.dissipation[1]+
                                   s.dissipation[2]*s.dissipation[2]);
            const float scale=norm>limit ? limit/norm : 1.f;
            for (int k=0;k<3;++k) s.dissipation[k]*=scale;
        }
        if (reset || !(damping>0.f)) for (int k=3;k<6;++k) s.dissipation[k]=0.f;
    }
    if (c.m_constraintType==B4_GPU_D6_CONSTRAINT_TYPE && (c.m_flags & B4_CONSTRAINT_FLAG_ANGULAR_DRIVE))
    {
        // Angular drive rows (0 twist, 1-2 swing): inside this step's torque limits; a group switched off: zero.
        const int modes=(int)c.m_axisInA.w;
        for (int k=0;k<3;++k)
        {
            const bool on=((modes>>(k==0 ? 0 : 2))&3)!=0;
            const float limit=(k==0 ? c.m_limit.x : c.m_limit.y)*h;
            s.impulse[k]=on ? fminf(limit,fmaxf(-limit,s.impulse[k])) : 0.f;
        }
    }
    if ((c.m_constraintType==B4_GPU_HINGE_CONSTRAINT_TYPE || c.m_constraintType==B4_GPU_SLIDER_CONSTRAINT_TYPE) &&
        (reset || !(c.m_flags & B4_CONSTRAINT_FLAG_MOTOR) || !(s.flags & B4_CONSTRAINT_FLAG_MOTOR))) s.impulse[5]=0.f;
    if (c.m_constraintType==B4_GPU_HINGE_CONSTRAINT_TYPE || c.m_constraintType==B4_GPU_SLIDER_CONSTRAINT_TYPE)
    {
        s.impulse[5]=fminf(c.m_motor.w*h,fmaxf(-c.m_motor.w*h,s.impulse[5]));
        if (!(c.m_flags & B4_CONSTRAINT_FLAG_LIMIT)) { s.impulse[6]=0.f; s.impulse[7]=0.f; }
        if (!(c.m_flags & B4_CONSTRAINT_FLAG_SPRING)) { s.impulse[8]=0.f; }
    }
    s.flags=c.m_flags|(keepTravel?B4_SOFT_STATE_TRAVEL:0);
}

__device__ void solveSoftDistanceJoint(b4_GpuGenericConstraint& c, SoftJointState& state,
                                       b4_RigidBodyCL& a, b4_RigidBodyCL& b,
                                       const Matrix3x3& ia, const Matrix3x3& ib,
                                       float h, float biasRate, float massScale, float impulseScale, bool warmStart)
{
    const auto ra = qtRotate(a.m_quat, c.m_pivotInA);
    const auto rb = qtRotate(b.m_quat, c.m_pivotInB);
    const auto d = b.m_pos + rb - a.m_pos - ra;
    const float lenSq = dot3F4(d, d);
    const float len = lenSq > 1e-12f ? sqrtf(lenSq) : 0.f;
    const auto dir = len > 1e-6f ? d * (1.f / len) : b4_cuMakeFloat4(0.f, 1.f, 0.f, 0.f);
    // Row along dir: (vA + wA x rA - vB - wB x rB) . dir = -d(len)/dt
    // So +impulse pushes A along +dir (decreasing len) and B along -dir (decreasing len).
    SoftJointAxis ax = {dir, cross3(ra, dir), -cross3(rb, dir), 0.f};

    const bool hasSpring = (c.m_flags & B4_CONSTRAINT_FLAG_SPRING) && c.m_spring.x > 0.f;
    const bool hasLimit = (c.m_flags & B4_CONSTRAINT_FLAG_LIMIT) != 0;
    const bool hasMotor = (c.m_flags & B4_CONSTRAINT_FLAG_MOTOR) && c.m_motor.w > 0.f;
    const float restLen = c.m_limit.z;
    const float minLen = c.m_limit.x;
    const float maxLen = c.m_limit.y;

    if (warmStart)
    {
        const SoftJointInertia m = softJointInertia(ax, ia, ib);
        if (hasSpring || !hasLimit)
            softApply(ax, m, state.impulse[0], a, b);
        if (hasLimit)
        {
            softApply(ax, m, state.impulse[1], a, b);
            softApply(ax, m, state.impulse[2], a, b);
        }
        if (hasMotor)
            softApply(ax, m, state.impulse[3], a, b);
        return;
    }

    if (hasSpring)
    {
        // (a spring keeps its softness in every pass, relax included, as in Box2D v3 / Box3D)
        float sb = 0.f, sms = 1.f, sis = 0.f;
        softSpringParams(c.m_spring.x, c.m_spring.y, h, sb, sms, sis);
        ax.rhs = sb * (len - restLen);
        softJointUnilateral(ax, state.impulse[0], a, b, ia, ib, -B4_JOINT_INFINITY, B4_JOINT_INFINITY, sms, sis);
    }
    else if (!hasLimit)
    {
        ax.rhs = biasRate * (len - restLen);
        softJointUnilateral(ax, state.impulse[0], a, b, ia, ib, -B4_JOINT_INFINITY, B4_JOINT_INFINITY, massScale, impulseScale);
    }

    if (hasLimit)
    {
        // Min length: prevent len < minLen (need negative impulse to push apart)
        const float errMin = len - minLen;
        ax.rhs = errMin < 0.f ? (biasRate * errMin) : (errMin / h);
        softJointUnilateral(ax, state.impulse[1], a, b, ia, ib, -B4_JOINT_INFINITY, 0.f, massScale, impulseScale);

        // Max length: prevent len > maxLen (need positive impulse to pull together)
        const float errMax = len - maxLen;
        ax.rhs = errMax > 0.f ? (biasRate * errMax) : (errMax / h);
        softJointUnilateral(ax, state.impulse[2], a, b, ia, ib, 0.f, B4_JOINT_INFINITY, massScale, impulseScale);
    }

    if (hasMotor)
    {
        // Target speed along len: d(len)/dt = c.m_motor.y -> -(vA-vB).dir = c.m_motor.y -> ax.rhs = -c.m_motor.y
        ax.rhs = -c.m_motor.y;
        const float maxImp = c.m_motor.w * h;
        softJointUnilateral(ax, state.impulse[3], a, b, ia, ib, -maxImp, maxImp, 1.f, 0.f);
    }
}

// --- Gear / rack-and-pinion and D6 per-axis limits (PEEL: PhysX PxGearJoint, PxRackAndPinionJoint, PxD6Joint) ---

// The D6 limits' solve is a call on a GPU (solveSoftD6LimitsJoint), not inlined: inlined into the D6 solve, its
// registers raised every joint kernel's (129 -> 150), costing occupancy in scenes without it.
#ifdef B4_CPU
#define B4_SOFT_JOINT_CALL
#else
#define B4_SOFT_JOINT_CALL __noinline__
#endif

// A body's rotation about its own axis (body frame): the twist of its swing-twist decomposition, so a rotation by t
// about that axis adds t (mod 2 pi) whatever the swing. Sign canonical: in [-pi, pi].
__device__ __forceinline__ float softTwistAngle(Quaternion q, b4_cuFloat4 axisLocal)
{
    const float sign = q.w < 0.f ? -1.f : 1.f;  // q and -q are the same rotation
    return 2.f * atan2f(sign * dot3F4(q, axisLocal), sign * q.w);
}

__device__ __forceinline__ float softWrapAngle(float x)  // to [-pi, pi)
{
    return x - 6.28318531f * floorf(x * 0.159154943f + 0.5f);
}

// A gear's or rack's row, J v = linA.vA + angA.wA + linB.vB + angB.wB: unlike a SoftJointAxis the bodies' linear
// parts are independent (a rack's row has none on the pinion).
struct SoftCouplingRow
{
    b4_cuFloat4 linA, angA, linB, angB;
};

__device__ __forceinline__ void softCouplingApply(const SoftCouplingRow& j, b4_cuFloat4 ma, b4_cuFloat4 mb,
                                                  float impulse, b4_RigidBodyCL& a, b4_RigidBodyCL& b)
{
    if (a.m_invMass) { a.m_linVel += j.linA * (a.m_invMass * impulse); a.m_angVel += ma * impulse; }
    if (b.m_invMass) { b.m_linVel += j.linB * (b.m_invMass * impulse); b.m_angVel += mb * impulse; }
}

// Gear: C = ratio*thetaA + thetaB, J = (0, ratio*axisA, 0, axisB), so wB.axisB = -ratio * wA.axisA.
// Rack and pinion (A the pinion): C = thetaA - ratio*xB, J = (0, axisA, -ratio*axisB, 0), xB the rack's travel.
// theta: a body's rotation about its own axis (m_axisInA/B, body frame). C is PhysX's virtual-angle error: the
// warm-start pass (once per sub-step) adds the sub-step's travel, so full turns and non-integer ratios do not slip;
// it starts at 0 from the pose the joint's state first sees (impulse[6..11], B4_SOFT_STATE_TRAVEL).
__device__ void solveSoftCouplingJoint(b4_GpuGenericConstraint& c, SoftJointState& state, b4_RigidBodyCL& a,
                                       b4_RigidBodyCL& b, const Matrix3x3& ia, const Matrix3x3& ib, float biasRate,
                                       float massScale, float impulseScale, bool warmStart)
{
    const auto zero = b4_cuMakeFloat4(0.f, 0.f, 0.f, 0.f);
    const bool rack = c.m_constraintType == B4_GPU_RACK_AND_PINION_CONSTRAINT_TYPE;
    const float ratio = c.m_limit.x;
    const auto axisA = fastNormalize4(qtRotate(a.m_quat, c.m_axisInA));
    const auto axisB = fastNormalize4(qtRotate(b.m_quat, c.m_axisInB));
    const SoftCouplingRow j = {zero, rack ? axisA : axisA * ratio, rack ? axisB * -ratio : zero, rack ? zero : axisB};
    const auto ma = b4_cuMtMul1(ia, j.angA), mb = b4_cuMtMul1(ib, j.angB);
    if (warmStart)
    {
        const float thetaA = softTwistAngle(a.m_quat, c.m_axisInA);
        const float thetaB = rack ? 0.f : softTwistAngle(b.m_quat, c.m_axisInB);
        if (state.flags & B4_SOFT_STATE_TRAVEL)
        {
            const float dA = softWrapAngle(thetaA - state.impulse[6]);
            const auto dx = b.m_pos - b4_cuMakeFloat4(state.impulse[8], state.impulse[9], state.impulse[10], b.m_pos.w);
            state.impulse[11] += rack ? dA - ratio * dot3F4(dx, axisB) : ratio * dA + softWrapAngle(thetaB - state.impulse[7]);
        }
        else
        {
            state.impulse[11] = 0.f;
            state.flags |= B4_SOFT_STATE_TRAVEL;
        }
        state.impulse[6] = thetaA;
        state.impulse[7] = thetaB;
        state.impulse[8] = b.m_pos.x;
        state.impulse[9] = b.m_pos.y;
        state.impulse[10] = b.m_pos.z;
        softCouplingApply(j, ma, mb, state.impulse[0], a, b);
        return;
    }
    const float k = a.m_invMass * dot3F4(j.linA, j.linA) + b.m_invMass * dot3F4(j.linB, j.linB) +
                    dot3F4(j.angA, ma) + dot3F4(j.angB, mb);
    if (k <= 1e-12f)
        return;
    const float jv = dot3F4(j.linA, a.m_linVel) + dot3F4(j.angA, a.m_angVel) + dot3F4(j.linB, b.m_linVel) +
                     dot3F4(j.angB, b.m_angVel);
    const float lambda = state.impulse[0];
    const float next = lambda + massScale * (-biasRate * state.impulse[11] - jv) / k - impulseScale * lambda;
    softCouplingApply(j, ma, mb, next - lambda, a, b);
    state.impulse[0] = next;
    if (fabsf(next) >= c.m_breakingImpulseThreshold)
        c.m_flags = 0;
}

// A pair of limit rows on one coordinate, sharing the row r: s = +1 when a positive impulse increases the
// coordinate (angular rows {0, -n, n}), -1 when it decreases it (linear rows). Bounds beyond +-1e18 (PEEL's
// +-FLT_MAX) have no row. Violated: pushed back at biasRate; otherwise speculative (approach speed <= gap/h).
__device__ __forceinline__ void softLimitPair(SoftJointAxis r, float s, float coord, float lower, float upper,
                                              float& loImpulse, float& hiImpulse, b4_RigidBodyCL& a,
                                              b4_RigidBodyCL& b, const Matrix3x3& ia, const Matrix3x3& ib, float h,
                                              float biasRate, float massScale, float impulseScale)
{
    if (lower > -1e18f)
    {
        const float e = coord - lower;
        r.rhs = -s * (e > 0.f ? e / h : biasRate * e);
        softJointUnilateral(r, loImpulse, a, b, ia, ib, s > 0.f ? 0.f : -B4_JOINT_INFINITY,
                            s > 0.f ? B4_JOINT_INFINITY : 0.f, massScale, impulseScale);
    }
    if (upper < 1e18f)
    {
        const float e = upper - coord;
        r.rhs = s * (e > 0.f ? e / h : biasRate * e);
        softJointUnilateral(r, hiImpulse, a, b, ia, ib, s > 0.f ? -B4_JOINT_INFINITY : 0.f,
                            s > 0.f ? 0.f : B4_JOINT_INFINITY, massScale, impulseScale);
    }
}

// A D6's per-axis limits (B4_CONSTRAINT_FLAG_D6_LIMITS), PhysX D6 conventions in joint frame A (qA*frameInA; joint
// frame B is qB*relTargetAB^-1*frameInA, the two coincide at the rest pose): linear [lower, upper] along A's X, Y, Z
// (anchor B relative to anchor A); twist [lower, upper] about X; swing about Y and Z, an elliptical cone when both
// are limited, or one swing limited (the other locked: its angle, up to +-pi; the other free: PhysX's dual cone,
// up to +-pi/2). Lower-bound impulses in the DOF's slot 0-5 (the cone's in 4), upper in 6-11; the warm start
// applies a coordinate's two together along its current axis, prepareSoftJoints keeps each on its side of zero.
__device__ void solveSoftD6Limits(const b4_GpuGenericConstraint& c, SoftJointState& state, b4_RigidBodyCL& a,
                                  b4_RigidBodyCL& b, const Matrix3x3& ia, const Matrix3x3& ib,
                                  const b4_cuFloat4* linAxes, b4_cuFloat4 ra, b4_cuFloat4 rb, b4_cuFloat4 d, float h,
                                  float biasRate, float massScale, float impulseScale, bool warmStart)
{
    const int limited = (int)c.m_limit.z, locked = (int)c.m_limit.w;
    const auto zero = b4_cuMakeFloat4(0.f, 0.f, 0.f, 0.f);
    for (int k = 0; k < 3; ++k)
    {
        if (!((limited >> k) & 1))
            continue;
        const auto n = linAxes[k];
        const SoftJointAxis r = {n, cross3(ra, n), -cross3(rb, n), 0.f};
        if (warmStart)
            softApply(r, softJointInertia(r, ia, ib), state.impulse[k] + state.impulse[6 + k], a, b);
        else
            softLimitPair(r, -1.f, dot3F4(d, n), c.m_axisInA.s[k], c.m_axisInB.s[k], state.impulse[k],
                          state.impulse[6 + k], a, b, ia, ib, h, biasRate, massScale, impulseScale);
    }
    if (!(limited & 0x38))
        return;
    // Joint frame B in joint frame A, sign canonical, = swing * twist (twist about X; swing.x = 0, swing.w >= 0).
    const Quaternion qFA = qtMul(a.m_quat, c.m_frameInA);
    const Quaternion qFB = qtMul(qtMul(b.m_quat, qtInvert(c.m_relTargetAB)), c.m_frameInA);
    auto rel = qtMul(qtInvert(qFA), qFB);
    if (rel.w < 0.f)
        rel = rel * -1.f;  // q and -q are the same rotation
    const float tn = sqrtf(rel.x * rel.x + rel.w * rel.w);
    const Quaternion twist = tn > 1e-9f ? b4_cuMakeFloat4(rel.x / tn, 0.f, 0.f, rel.w / tn) : b4_cuMakeFloat4(0.f, 0.f, 0.f, 1.f);
    const Quaternion swing = qtMul(rel, qtInvert(twist));
    const auto unitX = b4_cuMakeFloat4(1.f, 0.f, 0.f, 0.f), unitY = b4_cuMakeFloat4(0.f, 1.f, 0.f, 0.f);
    const auto unitZ = b4_cuMakeFloat4(0.f, 0.f, 1.f, 0.f);
    if (limited & 8)
    {
        const auto axis = qtRotate(qFB, unitX);  // B's twist axis, as PhysX's
        const SoftJointAxis r = {zero, -axis, axis, 0.f};
        if (warmStart)
            softApply(r, softJointInertia(r, ia, ib), state.impulse[3] + state.impulse[9], a, b);
        else
            softLimitPair(r, 1.f, 2.f * atan2f(twist.x, twist.w), c.m_axisInA.w, c.m_axisInB.w, state.impulse[3],
                          state.impulse[9], a, b, ia, ib, h, biasRate, massScale, impulseScale);
    }
    const bool limY = (limited & 16) != 0, limZ = (limited & 32) != 0;
    if (limY && limZ)
    {
        // Elliptical cone: the swing's rotation vector phi*(cy, cz) (about A's Y, Z) stays within the ellipse
        // F = |(phi*cy/swingY, phi*cz/swingZ)| <= 1. The row's coordinate is the distance past the ellipse along its
        // normal, (F - 1)/|grad F|: a swing sliding along the cone toward its narrow side is held too (along the
        // swing's own axis it was not, by up to 3% of the angle). Its rate, for the relative angular velocity w (in
        // A's frame): the gradient's radial part (along the swing axis u = (0, cy, cz)) moves at w.u, its tangential
        // part (t = (0, -cz, cy)) at phi*w.(X + cot(phi)*t); that axis is normal to B's X, so it adds no twist.
        const float sl = sqrtf(swing.y * swing.y + swing.z * swing.z);
        if (sl < 1e-6f)
        {
            if (warmStart)
                state.impulse[4] = 0.f;  // (no swing direction to apply it along)
            return;
        }
        const float phi = 2.f * atan2f(sl, swing.w);
        const float cy = swing.y / sl, cz = swing.z / sl;
        const float iy = 1.f / c.m_limit.x, iz = 1.f / c.m_limit.y;
        const float vy = phi * cy * iy, vz = phi * cz * iz;  // scaled to the unit circle
        const float f = sqrtf(vy * vy + vz * vz);
        const float gy = vy * iy, gz = vz * iz, gl = sqrtf(gy * gy + gz * gz);  // grad F * F
        const float gr = (gy * cy + gz * cz) / gl, gt = (gz * cy - gy * cz) / gl;
        const float tangential = gt * phi * cosf(phi) / fmaxf(sinf(phi), 0.05f);
        const auto axis = qtRotate(qFA, b4_cuMakeFloat4(gt * phi, gr * cy - tangential * cz, gr * cz + tangential * cy, 0.f));
        const SoftJointAxis r = {zero, -axis, axis, 0.f};
        float noLower = 0.f;
        if (warmStart)
            softApply(r, softJointInertia(r, ia, ib), state.impulse[4], a, b);
        else
            softLimitPair(r, 1.f, (f - 1.f) * f / gl, -2e18f, 0.f, noLower, state.impulse[4], a, b, ia, ib, h,
                          biasRate, massScale, impulseScale);
    }
    else if (limY || limZ)
    {
        const int k = limY ? 4 : 5;
        const float maxAngle = limY ? c.m_limit.x : c.m_limit.y;
        b4_cuFloat4 axis;
        float angle;
        if ((locked >> (limY ? 5 : 4)) & 1)
        {
            // the other swing locked: this swing's (tan-quarter) angle about A's Y or Z, up to +-pi
            axis = qtRotate(qFA, limY ? unitY : unitZ);
            angle = 4.f * atan2f(limY ? swing.y : swing.z, 1.f + swing.w);
        }
        else
        {
            // the other swing free: B's X out of A's XY plane (Y limited) or XZ plane (Z limited), up to +-pi/2
            const auto bX = qtRotate(qFB, unitX);
            const auto aN = qtRotate(qFA, limY ? unitZ : unitY);
            const auto n = limY ? cross3(aN, bX) : cross3(bX, aN);
            const float nl = sqrtf(dot3F4(n, n));
            axis = nl > 1e-6f ? n * (1.f / nl) : qtRotate(qFA, limY ? unitY : unitZ);
            angle = asinf(fminf(1.f, fmaxf(-1.f, limY ? -dot3F4(aN, bX) : dot3F4(aN, bX))));
        }
        const SoftJointAxis r = {zero, -axis, axis, 0.f};
        if (warmStart)
            softApply(r, softJointInertia(r, ia, ib), state.impulse[k] + state.impulse[6 + k], a, b);
        else
            softLimitPair(r, 1.f, angle, -maxAngle, maxAngle, state.impulse[k], state.impulse[6 + k], a, b, ia, ib, h,
                          biasRate, massScale, impulseScale);
    }
}

__device__ void solveSoftD6Joint(b4_GpuGenericConstraint& c, SoftJointState& state,
                                 b4_RigidBodyCL& a, b4_RigidBodyCL& b,
                                 const Matrix3x3& ia, const Matrix3x3& ib,
                                 float h, float biasRate, float massScale, float impulseScale, bool warmStart)
{
    const auto zero = b4_cuMakeFloat4(0.f, 0.f, 0.f, 0.f);
    const int dofMask = (int)c.m_limit.w;
    const auto ra = qtRotate(a.m_quat, c.m_pivotInA);
    const auto rb = qtRotate(b.m_quat, c.m_pivotInB);
    const auto d = b.m_pos + rb - a.m_pos - ra;

    const Quaternion qFrameA = qtMul(a.m_quat, c.m_frameInA);
    b4_cuFloat4 linAxes[3];
    linAxes[0] = qtRotate(qFrameA, b4_cuMakeFloat4(1.f, 0.f, 0.f, 0.f));
    linAxes[1] = qtRotate(qFrameA, b4_cuMakeFloat4(0.f, 1.f, 0.f, 0.f));
    linAxes[2] = qtRotate(qFrameA, b4_cuMakeFloat4(0.f, 0.f, 1.f, 0.f));

    // Angular error relative to target rotation qA * relTargetAB
    b4_cuFloat4 rotAxis;
    float rotAngle;
    const Quaternion targetQ = qtMul(a.m_quat, c.m_relTargetAB);
    calculateDiffAxisAngleQuaternion(b.m_quat, targetQ, &rotAxis, &rotAngle);
    const auto angErrVec = rotAxis * (-rotAngle);

    SoftJointAxis rows[6];
    for (int k = 0; k < 3; ++k)
    {
        const auto n = linAxes[k];
        rows[k] = {n, cross3(ra, n), -cross3(rb, n), dot3F4(d, n)};
        rows[3 + k] = {zero, n, -n, dot3F4(angErrVec, n)};
    }

    const bool isMotor = (c.m_flags & B4_CONSTRAINT_FLAG_MOTOR) != 0;
    const bool hasSusp = (dofMask & (1 << 6)) != 0;
    const bool hasSpin = (dofMask & (1 << 7)) != 0;
    const float maxLinImp = (isMotor && c.m_motor.x > 0.f) ? c.m_motor.x * h : B4_JOINT_INFINITY;
    const float maxAngImp = (isMotor && c.m_motor.w > 0.f) ? c.m_motor.w * h : B4_JOINT_INFINITY;

    float linB = biasRate, linMS = massScale, linIS = impulseScale;
    if (c.m_spring.x > 0.f)  // (springs keep their softness in every pass, relax included)
        softSpringParams(c.m_spring.x, c.m_spring.y, h, linB, linMS, linIS);
    float angB = biasRate, angMS = massScale, angIS = impulseScale;
    if (c.m_spring.z > 0.f)
        softSpringParams(c.m_spring.z, c.m_spring.w, h, angB, angMS, angIS);

    const auto suspAxis = hasSusp ? fastNormalize4(qtRotate(a.m_quat, c.m_axisInA)) : zero;
    const SoftJointAxis suspRow = {suspAxis, cross3(ra + d, suspAxis), -cross3(rb, suspAxis), 0.f};
    const auto spinAxis = hasSpin ? fastNormalize4(qtRotate(a.m_quat, c.m_axisInB)) : zero;
    const SoftJointAxis spinRow = {zero, -spinAxis, spinAxis, c.m_motor.y};

    if (warmStart)
    {
        for (int k = 0; k < 6; ++k)
        {
            if (dofMask & (1 << k))
                softApply(rows[k], softJointInertia(rows[k], ia, ib), state.impulse[k], a, b);
        }
        if (hasSusp)
        {
            const SoftJointInertia m = softJointInertia(suspRow, ia, ib);
            softApply(suspRow, m, state.impulse[6], a, b);
            softApply(suspRow, m, state.impulse[7], a, b);
            softApply(suspRow, m, state.impulse[8], a, b);
        }
        if (hasSpin)
            softApply(spinRow, softJointInertia(spinRow, ia, ib), state.impulse[9], a, b);
        return;
    }

    for (int k = 0; k < 3; ++k)
    {
        if (dofMask & (1 << k))
        {
            SoftJointAxis r = rows[k];
            r.rhs = linB * rows[k].rhs;
            softJointUnilateral(r, state.impulse[k], a, b, ia, ib, -maxLinImp, maxLinImp, linMS, linIS);
        }
    }
    for (int k = 0; k < 3; ++k)
    {
        if (dofMask & (1 << (3 + k)))
        {
            SoftJointAxis r = rows[3 + k];
            r.rhs = angB * rows[3 + k].rhs;
            softJointUnilateral(r, state.impulse[3 + k], a, b, ia, ib, -maxAngImp, maxAngImp, angMS, angIS);
        }
    }
    if (hasSusp)
    {
        const float tr = dot3F4(d, suspAxis);
        if ((c.m_flags & B4_CONSTRAINT_FLAG_SPRING) && c.m_spring.x > 0.f)
        {
            SoftJointAxis r = suspRow;
            r.rhs = linB * (tr - c.m_limit.z);
            softJointUnilateral(r, state.impulse[8], a, b, ia, ib, -B4_JOINT_INFINITY, B4_JOINT_INFINITY, linMS, linIS);
        }
        if (c.m_flags & B4_CONSTRAINT_FLAG_LIMIT)
        {
            SoftJointAxis r = suspRow;
            const float errLo = tr - c.m_limit.x;
            r.rhs = errLo < 0.f ? (biasRate * errLo) : (errLo / h);
            softJointUnilateral(r, state.impulse[6], a, b, ia, ib, -B4_JOINT_INFINITY, 0.f, massScale, impulseScale);

            const float errHi = tr - c.m_limit.y;
            r.rhs = errHi > 0.f ? (biasRate * errHi) : (errHi / h);
            softJointUnilateral(r, state.impulse[7], a, b, ia, ib, 0.f, B4_JOINT_INFINITY, massScale, impulseScale);
        }
    }
    if (hasSpin && c.m_motor.w > 0.f)
    {
        const float maxSpinImp = c.m_motor.w * h;
        softJointUnilateral(spinRow, state.impulse[9], a, b, ia, ib, -maxSpinImp, maxSpinImp, 1.f, 0.f);
    }
}

// A D6's per-axis limits (B4_CONSTRAINT_FLAG_D6_LIMITS; not on a wheel, whose suspension and spin rows use the same
// fields and slots), after its own rows have written the bodies' velocities back: a call of its own on a GPU, so
// nothing of the D6 solve is live across it (B4_SOFT_JOINT_CALL).
__device__ B4_SOFT_JOINT_CALL void solveSoftD6LimitsJoint(int id, b4_RigidBodyCL* bodies, const BodyInertia* inertias,
    b4_GpuGenericConstraint* constraints, SoftJointState* states, float h, float biasRate, float massScale,
    float impulseScale, bool warmStart)
{
    const auto& c = constraints[id];
    auto a = bodies[c.m_rbA], b = bodies[c.m_rbB];
    const auto ia = inertias[c.m_rbA].m_invInertiaWorld, ib = inertias[c.m_rbB].m_invInertiaWorld;
    const auto ra = qtRotate(a.m_quat, c.m_pivotInA);
    const auto rb = qtRotate(b.m_quat, c.m_pivotInB);
    const auto d = b.m_pos + rb - a.m_pos - ra;
    const Quaternion qFrameA = qtMul(a.m_quat, c.m_frameInA);
    b4_cuFloat4 linAxes[3];
    linAxes[0] = qtRotate(qFrameA, b4_cuMakeFloat4(1.f, 0.f, 0.f, 0.f));
    linAxes[1] = qtRotate(qFrameA, b4_cuMakeFloat4(0.f, 1.f, 0.f, 0.f));
    linAxes[2] = qtRotate(qFrameA, b4_cuMakeFloat4(0.f, 0.f, 1.f, 0.f));
    solveSoftD6Limits(c, states[id], a, b, ia, ib, linAxes, ra, rb, d, h, biasRate, massScale, impulseScale, warmStart);
    if (a.m_invMass) { bodies[c.m_rbA].m_linVel=a.m_linVel; bodies[c.m_rbA].m_angVel=a.m_angVel; }
    if (b.m_invMass) { bodies[c.m_rbB].m_linVel=b.m_linVel; bodies[c.m_rbB].m_angVel=b.m_angVel; }
}

// A D6's friction / damping on the bodies' relative spin (setJointDissipation, softD6Dissipative), as the point
// joint's: friction a rigid zero-spin block whose impulse stays in a ball of friction torque * h, damping an implicit
// zero-stiffness block. Solved before the D6's own rows, so those have the last word (solveSoftD6SpinJoint).
__device__ __forceinline__ void solveSoftD6DissipationJoint(int id, b4_RigidBodyCL* bodies,
    const BodyInertia* inertias, const b4_GpuGenericConstraint* constraints, SoftJointState* states, float h,
    bool warmStart)
{
    const auto& c = constraints[id];
    auto& state = states[id];
    auto a = bodies[c.m_rbA], b = bodies[c.m_rbB];
    const auto ia = inertias[c.m_rbA].m_invInertiaWorld, ib = inertias[c.m_rbB].m_invInertiaWorld;
    const float damping = c.m_motor.x, friction = c.m_motor.y;
    SoftJointAxis w[3];
    pointJointAngularAxes(w);
    if (warmStart)
    {
        if (friction > 0.f)
            for (int k = 0; k < 3; ++k) softApply(w[k], softJointInertia(w[k], ia, ib), state.dissipation[k], a, b);
        if (damping > 0.f)
            for (int k = 0; k < 3; ++k) softApply(w[k], softJointInertia(w[k], ia, ib), state.dissipation[3 + k], a, b);
    }
    else
    {
        if (friction > 0.f) softAngularBlock(w, state.dissipation, a, b, ia, ib, 0.f, friction * h);
        if (damping > 0.f) softAngularBlock(w, state.dissipation + 3, a, b, ia, ib, 1.f / (h * damping), B4_JOINT_INFINITY);
    }
    if (a.m_invMass) { bodies[c.m_rbA].m_linVel=a.m_linVel; bodies[c.m_rbA].m_angVel=a.m_angVel; }
    if (b.m_invMass) { bodies[c.m_rbB].m_linVel=b.m_linVel; bodies[c.m_rbB].m_angVel=b.m_angVel; }
}

// An angular drive (B4_CONSTRAINT_FLAG_ANGULAR_DRIVE: Jolt's swing-twist / six-DOF motors, PhysX's D6 drives): rows
// about joint frame B's X (twist, slot 0) and Y, Z (swing, 1 and 2), J v = (wB - wA) . axis, each limited to its
// group's torque * h. Position: a spring (its own hertz / damping ratio in every pass) closing the rotation from
// joint frame B to the target, 2 (q^-1 target).xyz about B's axes as Jolt's (the angles' sign is right when they are
// large); with velocity as well, toward the target velocity; velocity alone: a rigid row to it.
__device__ __forceinline__ void solveSoftAngularDriveJoint(int id, b4_RigidBodyCL* bodies,
    const BodyInertia* inertias, const b4_GpuGenericConstraint* constraints, SoftJointState* states, float h,
    bool warmStart)
{
    const auto& c = constraints[id];
    auto& state = states[id];
    const int modes = (int)c.m_axisInA.w;
    if (!(modes & 15))
        return;
    auto a = bodies[c.m_rbA], b = bodies[c.m_rbB];
    const auto ia = inertias[c.m_rbA].m_invInertiaWorld, ib = inertias[c.m_rbB].m_invInertiaWorld;
    const auto zero = b4_cuMakeFloat4(0.f, 0.f, 0.f, 0.f);
    const Quaternion qFA = qtMul(a.m_quat, c.m_frameInA);
    const Quaternion qFB = qtMul(qtMul(b.m_quat, qtInvert(c.m_relTargetAB)), c.m_frameInA);
    // joint frame B's axis k in world space (made per row: the three together cost registers)
    const auto axisOf = [&](int k) {
        b4_cuFloat4 e = zero;
        e.s[k] = 1.f;
        return qtRotate(qFB, e);
    };
    if (warmStart)
    {
        for (int k = 0; k < 3; ++k)
        {
            if (state.impulse[k] == 0.f)
                continue;
            const auto axis = axisOf(k);
            const SoftJointAxis r = {zero, -axis, axis, 0.f};
            softApply(r, softJointInertia(r, ia, ib), state.impulse[k], a, b);
        }
    }
    else
    {
        b4_cuFloat4 err = zero;  // rotation (about B's axes) that takes joint frame B to the target
        if (modes & 5)
        {
            const Quaternion q = qtMul(qtInvert(qFA), qFB);
            Quaternion target = c.m_axisInB;
            if (q.x * target.x + q.y * target.y + q.z * target.z + q.w * target.w < 0.f)
                target = target * -1.f;  // the shortest way there
            const Quaternion diff = qtMul(qtInvert(q), target);
            err = b4_cuMakeFloat4(2.f * diff.x, 2.f * diff.y, 2.f * diff.z, 0.f);
        }
        for (int k = 0; k < 3; ++k)
        {
            const int group = (modes >> (k == 0 ? 0 : 2)) & 3;  // 1 position, 2 velocity
            if (!group)
                continue;
            const float hertz = k == 0 ? c.m_spring.x : c.m_spring.z;
            const float zeta = k == 0 ? c.m_spring.y : c.m_spring.w;
            const float maxImp = (k == 0 ? c.m_limit.x : c.m_limit.y) * h;
            const auto axis = axisOf(k);
            SoftJointAxis r = {zero, -axis, axis, (group & 2) ? c.m_axisInA.s[k] : 0.f};
            float massScale = 1.f, impulseScale = 0.f;
            if (group & 1)
            {
                if (!(hertz > 0.f))
                    continue;  // a position drive without stiffness does nothing (as Jolt's)
                float biasRate;
                softSpringParams(hertz, zeta, h, biasRate, massScale, impulseScale);
                r.rhs += biasRate * err.s[k];
            }
            softJointUnilateral(r, state.impulse[k], a, b, ia, ib, -maxImp, maxImp, massScale, impulseScale);
        }
    }
    if (a.m_invMass) { bodies[c.m_rbA].m_linVel=a.m_linVel; bodies[c.m_rbA].m_angVel=a.m_angVel; }
    if (b.m_invMass) { bodies[c.m_rbB].m_linVel=b.m_linVel; bodies[c.m_rbB].m_angVel=b.m_angVel; }
}

// A D6's rows on the bodies' relative spin: an angular drive's (which has no others), or friction / damping. One
// call on a GPU, made before solveSoftJoint loads the bodies: two call sites cost the all-colours kernel registers.
__device__ B4_SOFT_JOINT_CALL void solveSoftD6SpinJoint(int id, b4_RigidBodyCL* bodies, const BodyInertia* inertias,
    const b4_GpuGenericConstraint* constraints, SoftJointState* states, float h, bool warmStart)
{
    if (constraints[id].m_flags & B4_CONSTRAINT_FLAG_ANGULAR_DRIVE)
        solveSoftAngularDriveJoint(id, bodies, inertias, constraints, states, h, warmStart);
    else
        solveSoftD6DissipationJoint(id, bodies, inertias, constraints, states, h, warmStart);
}

// Shared by the spatial schedule and the single-joint schedule. Both use the
// same geometry, accumulated impulses, motor limits and breaking checks.
__device__ void solveSoftJoint(int id, b4_RigidBodyCL* bodies, const BodyInertia* inertias,
    b4_GpuGenericConstraint* constraints, SoftJointState* states,
    float h, float biasRate, float massScale, float impulseScale, bool warmStart, bool dissipationOnly)
{
    auto& c=constraints[id]; auto& state=states[id];
    if (!(c.m_flags&B4_CONSTRAINT_FLAG_ENABLED)) return;
    // A D6's friction / damping first (as the point joint's), so its own rows have the last word, or an angular drive
    // (no other rows); called before the bodies are loaded, so none of them is live across the call.
    if (c.m_constraintType == B4_GPU_D6_CONSTRAINT_TYPE)
    {
        const bool drive = (c.m_flags & B4_CONSTRAINT_FLAG_ANGULAR_DRIVE) != 0;
        if (drive ? !dissipationOnly : softD6Dissipative(c))
            solveSoftD6SpinJoint(id, bodies, inertias, constraints, states, h, warmStart);
        if (drive)
            return;
    }
    // A joint's own softness (m_springStiffness = -hertz, m_springDamping = the damping ratio) in place of the world's
    // joint_hertz: setJointSoftness's in the push pass only (the relax pass, biasRate 0, stays rigid), a point-joint
    // spring's (setPointJointSpring) in every pass, as Box3D's springs.
    if (c.m_springStiffness<0.f && (biasRate>0.f || (c.m_flags & B4_CONSTRAINT_FLAG_POINT_SPRING)))
    {
        const float omega=6.28318531f*fminf(-c.m_springStiffness,.25f/h), a1=2.f*c.m_springDamping+h*omega;
        const float a2=h*omega*a1, a3=1.f/(1.f+a2);
        biasRate=omega/a1; massScale=a2*a3; impulseScale=a3;
    }
    auto a=bodies[c.m_rbA], b=bodies[c.m_rbB];
    const auto ia=inertias[c.m_rbA].m_invInertiaWorld, ib=inertias[c.m_rbB].m_invInertiaWorld;

    if (c.m_constraintType == B4_GPU_SOFT_DISTANCE_CONSTRAINT_TYPE)
    {
        if (!dissipationOnly)
            solveSoftDistanceJoint(c, state, a, b, ia, ib, h, biasRate, massScale, impulseScale, warmStart);
        if (a.m_invMass) { bodies[c.m_rbA].m_linVel=a.m_linVel; bodies[c.m_rbA].m_angVel=a.m_angVel; }
        if (b.m_invMass) { bodies[c.m_rbB].m_linVel=b.m_linVel; bodies[c.m_rbB].m_angVel=b.m_angVel; }
        return;
    }
    if (c.m_constraintType == B4_GPU_D6_CONSTRAINT_TYPE)
    {
        // (friction / damping were solved first, above)
        if (!dissipationOnly)
            solveSoftD6Joint(c, state, a, b, ia, ib, h, biasRate, massScale, impulseScale, warmStart);
        if (a.m_invMass) { bodies[c.m_rbA].m_linVel=a.m_linVel; bodies[c.m_rbA].m_angVel=a.m_angVel; }
        if (b.m_invMass) { bodies[c.m_rbB].m_linVel=b.m_linVel; bodies[c.m_rbB].m_angVel=b.m_angVel; }
        if (!dissipationOnly && (c.m_flags & B4_CONSTRAINT_FLAG_D6_LIMITS) && !((int)c.m_limit.w & 0xC0))
            solveSoftD6LimitsJoint(id, bodies, inertias, constraints, states, h, biasRate, massScale, impulseScale,
                                   warmStart);
        return;
    }
    if (c.m_constraintType == B4_GPU_GEAR_CONSTRAINT_TYPE || c.m_constraintType == B4_GPU_RACK_AND_PINION_CONSTRAINT_TYPE)
    {
        if (!dissipationOnly)
            solveSoftCouplingJoint(c, state, a, b, ia, ib, biasRate, massScale, impulseScale, warmStart);
        if (a.m_invMass) { bodies[c.m_rbA].m_linVel=a.m_linVel; bodies[c.m_rbA].m_angVel=a.m_angVel; }
        if (b.m_invMass) { bodies[c.m_rbB].m_linVel=b.m_linVel; bodies[c.m_rbB].m_angVel=b.m_angVel; }
        return;
    }

    SoftJointAxis j[6]; softJointGeometry(c,a,b,j,biasRate,1.f/h);
    const bool driven=c.m_constraintType==B4_GPU_HINGE_CONSTRAINT_TYPE || c.m_constraintType==B4_GPU_SLIDER_CONSTRAINT_TYPE;
    const bool point=c.m_constraintType==B4_GPU_POINT2POINT_CONSTRAINT_TYPE;
    const bool hasLimit = (c.m_flags & B4_CONSTRAINT_FLAG_LIMIT) != 0;
    const bool hasSpring = (c.m_flags & B4_CONSTRAINT_FLAG_SPRING) && c.m_spring.x > 0.f;
    // dissipationOnly: a point joint whose anchor rows another solver (DVI) owns;
    // only its angular friction/damping blocks are solved here.
    const int count=dissipationOnly?0:point?3:driven?5:6;
    const bool hasSphMotor = point && (c.m_flags & B4_CONSTRAINT_FLAG_MOTOR) != 0 && c.m_motor.w > 0.f;
    const float damping = (point && !hasSphMotor) ? c.m_motor.x : 0.f;
    const float friction = (point && !hasSphMotor) ? c.m_motor.y : 0.f;
    SoftJointAxis w[3];
    if (damping>0.f || friction>0.f || hasSphMotor)
    {
        pointJointAngularAxes(w);
        if (hasSphMotor)
        {
            const auto targetW = qtRotate(a.m_quat, c.m_motor);
            for (int k = 0; k < 3; ++k) w[k].rhs = -targetW.s[k];
        }
    }
    if (warmStart)
    {
        for (int k=0;k<count;++k) softApply(j[k],softJointInertia(j[k],ia,ib),state.impulse[k],a,b);
        if (!dissipationOnly && driven && (c.m_flags&B4_CONSTRAINT_FLAG_MOTOR))
            softApply(j[5],softJointInertia(j[5],ia,ib),state.impulse[5],a,b);
        if (!dissipationOnly && driven && hasLimit)
        {
            softApply(j[5],softJointInertia(j[5],ia,ib),state.impulse[6],a,b);
            softApply(j[5],softJointInertia(j[5],ia,ib),state.impulse[7],a,b);
        }
        if (!dissipationOnly && driven && hasSpring)
            softApply(j[5],softJointInertia(j[5],ia,ib),state.impulse[8],a,b);
        if (friction>0.f || hasSphMotor) for (int k=0;k<3;++k) softApply(w[k],softJointInertia(w[k],ia,ib),state.impulse[3+k],a,b);
        if (damping>0.f) for (int k=0;k<3;++k) softApply(w[k],softJointInertia(w[k],ia,ib),state.impulse[6+k],a,b);
        // Point-joint swing/twist limits: their accumulators (9, 10, 11) carry over from the previous sub-step, so
        // re-apply them along this sub-step's axes; otherwise the unilateral clamps below act on impulses that were
        // never applied and a limit can pull instead of push.
        if (!dissipationOnly && point && hasLimit)
        {
            const auto zero4 = b4_cuMakeFloat4(0.f, 0.f, 0.f, 0.f);
            const auto aRef = dot3F4(c.m_axisInA, c.m_axisInA) > 0.5f ? c.m_axisInA : b4_cuMakeFloat4(0.f, 1.f, 0.f, 0.f);
            const auto bRef = dot3F4(c.m_axisInB, c.m_axisInB) > 0.5f ? c.m_axisInB : b4_cuMakeFloat4(0.f, 1.f, 0.f, 0.f);
            const auto axisA = fastNormalize4(qtRotate(a.m_quat, aRef));
            const auto axisB = fastNormalize4(qtRotate(b.m_quat, bRef));
            if (c.m_limit.x > 0.f)
            {
                const auto crossAB = cross3(axisA, axisB);
                const float cLen = sqrtf(dot3F4(crossAB, crossAB));
                if (cLen > 1e-5f && state.impulse[9] != 0.f)
                {
                    const auto swingAxis = crossAB * (1.f / cLen);
                    SoftJointAxis sr = {zero4, -swingAxis, swingAxis, 0.f};
                    softApply(sr, softJointInertia(sr, ia, ib), state.impulse[9], a, b);
                }
                else
                    state.impulse[9] = 0.f;
            }
            if (c.m_limit.y < c.m_limit.z && (state.impulse[10] != 0.f || state.impulse[11] != 0.f))
            {
                SoftJointAxis tr = {zero4, -axisA, axisA, 0.f};
                const auto k = softJointInertia(tr, ia, ib);
                softApply(tr, k, state.impulse[10], a, b);
                softApply(tr, k, state.impulse[11], a, b);
            }
        }
    }
    else
    {
        // Dissipation / 3D spherical motor first, so the hard anchor rows have the last word.
        if (hasSphMotor) softAngularBlock(w,state.impulse+3,a,b,ia,ib,0.f,c.m_motor.w*h);
        else if (friction>0.f) softAngularBlock(w,state.impulse+3,a,b,ia,ib,0.f,friction*h);
        if (damping>0.f) softAngularBlock(w,state.impulse+6,a,b,ia,ib,1.f/(h*damping),B4_JOINT_INFINITY);
        if (!dissipationOnly)
        {
            if (driven && (c.m_flags&B4_CONSTRAINT_FLAG_MOTOR))
                softJointBlock<1>(j+5,state.impulse+5,a,b,ia,ib,1,0,c.m_motor.w*h);
            if (driven && (hasLimit || hasSpring))
            {
                float coord = 0.f;
                if (c.m_constraintType == B4_GPU_HINGE_CONSTRAINT_TYPE)
                {
                    const auto rel = qtMul(qtMul(qtInvert(a.m_quat), b.m_quat), qtInvert(c.m_relTargetAB));
                    const float relSign = rel.w < 0.f ? -1.f : 1.f;  // q and -q are the same rotation
                    coord = 2.f * atan2f(relSign * dot3F4(rel, c.m_axisInA), relSign * rel.w);
                }
                else
                {
                    const auto ra = qtRotate(a.m_quat, c.m_pivotInA), rb = qtRotate(b.m_quat, c.m_pivotInB);
                    const auto d = b.m_pos + rb - a.m_pos - ra;
                    const auto axis = fastNormalize4(qtRotate(a.m_quat, c.m_axisInA));
                    coord = dot3F4(d, axis);
                }
                if (hasSpring)
                {
                    float sb = 0.f, sms = 1.f, sis = 0.f;  // (spring softness in every pass)
                    softSpringParams(c.m_spring.x, c.m_spring.y, h, sb, sms, sis);
                    SoftJointAxis sr = j[5];
                    sr.rhs = sb * (c.m_limit.z - coord);
                    softJointUnilateral(sr, state.impulse[8], a, b, ia, ib, -B4_JOINT_INFINITY, B4_JOINT_INFINITY, sms, sis);
                }
                if (hasLimit)
                {
                    // j[5] increases coord with +impulse: lower limit needs impulse >= 0, upper limit <= 0
                    const float loErr = c.m_limit.x - coord;
                    SoftJointAxis lr = j[5];
                    lr.rhs = loErr > 0.f ? (biasRate * loErr) : (loErr / h);
                    softJointUnilateral(lr, state.impulse[6], a, b, ia, ib, 0.f, B4_JOINT_INFINITY, massScale, impulseScale);

                    const float hiErr = c.m_limit.y - coord;
                    SoftJointAxis hr = j[5];
                    hr.rhs = hiErr < 0.f ? (biasRate * hiErr) : (hiErr / h);
                    softJointUnilateral(hr, state.impulse[7], a, b, ia, ib, -B4_JOINT_INFINITY, 0.f, massScale, impulseScale);
                }
            }
            if (point && (hasLimit || hasSpring))
            {
                const auto zero = b4_cuMakeFloat4(0.f, 0.f, 0.f, 0.f);
                const auto aRef = dot3F4(c.m_axisInA, c.m_axisInA) > 0.5f ? c.m_axisInA : b4_cuMakeFloat4(0.f, 1.f, 0.f, 0.f);
                const auto bRef = dot3F4(c.m_axisInB, c.m_axisInB) > 0.5f ? c.m_axisInB : b4_cuMakeFloat4(0.f, 1.f, 0.f, 0.f);
                const auto axisA = fastNormalize4(qtRotate(a.m_quat, aRef));
                const auto axisB = fastNormalize4(qtRotate(b.m_quat, bRef));
                // Swing cone limit: m_limit.x > 0
                if (hasLimit && c.m_limit.x > 0.f)
                {
                    const float cosA = fminf(1.f, fmaxf(-1.f, dot3F4(axisA, axisB)));
                    const float swing = acosf(cosA);
                    const auto crossAB = cross3(axisA, axisB);
                    const float cLen = sqrtf(dot3F4(crossAB, crossAB));
                    if (cLen > 1e-5f)
                    {
                        const auto swingAxis = crossAB * (1.f / cLen);
                        // +swing increases dot(wB-wA, swingAxis) -> row {0, -swingAxis, swingAxis} has J*v = dot(wB-wA, swingAxis)
                        const float err = c.m_limit.x - swing;
                        SoftJointAxis sr = {zero, -swingAxis, swingAxis, err < 0.f ? (biasRate * err) : (err / h)};
                        softJointUnilateral(sr, state.impulse[9], a, b, ia, ib, -B4_JOINT_INFINITY, 0.f, massScale, impulseScale);
                    }
                }
                // Twist limits: m_limit.y < m_limit.z
                if (hasLimit && c.m_limit.y < c.m_limit.z)
                {
                    const auto relQ = qtMul(qtMul(qtInvert(a.m_quat), b.m_quat), qtInvert(c.m_relTargetAB));
                    const float twistProj = dot3F4(relQ, aRef);
                    const float twistSign = relQ.w < 0.f ? -1.f : 1.f;  // q and -q are the same rotation
                    const float twistAngle = 2.f * atan2f(twistSign * twistProj, twistSign * relQ.w);
                    SoftJointAxis trLo = {zero, -axisA, axisA, 0.f};
                    const float loErr = c.m_limit.y - twistAngle;
                    trLo.rhs = loErr > 0.f ? (biasRate * loErr) : (loErr / h);
                    softJointUnilateral(trLo, state.impulse[10], a, b, ia, ib, 0.f, B4_JOINT_INFINITY, massScale, impulseScale);

                    SoftJointAxis trHi = {zero, -axisA, axisA, 0.f};
                    const float hiErr = c.m_limit.z - twistAngle;
                    trHi.rhs = hiErr < 0.f ? (biasRate * hiErr) : (hiErr / h);
                    softJointUnilateral(trHi, state.impulse[11], a, b, ia, ib, -B4_JOINT_INFINITY, 0.f, massScale, impulseScale);
                }
                if (hasSpring)
                {
                    b4_cuFloat4 rotAxis;
                    float rotAngle;
                    const Quaternion targetQ = qtMul(a.m_quat, c.m_relTargetAB);
                    calculateDiffAxisAngleQuaternion(b.m_quat, targetQ, &rotAxis, &rotAngle);
                    float sb = 0.f, sms = 1.f, sis = 0.f;  // (spring softness in every pass)
                    softSpringParams(c.m_spring.x, c.m_spring.y, h, sb, sms, sis);
                    if (fabsf(rotAngle) > 1e-6f)
                    {
                        SoftJointAxis sr = {zero, rotAxis, -rotAxis, -sb * rotAngle};
                        // (its own accumulator: slot 9 is the swing limit's; the spring row's axis changes every
                        // iteration, so it is not warm-started)
                        float springImpulse = 0.f;
                        softJointUnilateral(sr, springImpulse, a, b, ia, ib, -B4_JOINT_INFINITY, B4_JOINT_INFINITY, sms, sis);
                    }
                }
            }
            if (c.m_constraintType==B4_GPU_HINGE_CONSTRAINT_TYPE)
            {
                softJointBlock<2>(j+3,state.impulse+3,a,b,ia,ib,massScale,impulseScale,B4_JOINT_INFINITY);
                softJointBlock<3>(j,state.impulse,a,b,ia,ib,massScale,impulseScale,B4_JOINT_INFINITY);
            }
            else
            {
                if (count==6) softJointBlock<3>(j+3,state.impulse+3,a,b,ia,ib,massScale,impulseScale,B4_JOINT_INFINITY);
                softJointBlock<3>(j,state.impulse,a,b,ia,ib,massScale,impulseScale,B4_JOINT_INFINITY);
                if (count==5) softJointBlock<2>(j+3,state.impulse+3,a,b,ia,ib,massScale,impulseScale,B4_JOINT_INFINITY);
            }
            for (int k=0;k<(driven?6:count);++k)
                if (fabsf(state.impulse[k])>=c.m_breakingImpulseThreshold) c.m_flags=0;
        }
    }
    if (a.m_invMass) { bodies[c.m_rbA].m_linVel=a.m_linVel; bodies[c.m_rbA].m_angVel=a.m_angVel; }
    if (b.m_invMass) { bodies[c.m_rbB].m_linVel=b.m_linVel; bodies[c.m_rbB].m_angVel=b.m_angVel; }
}

__global__ void solveSingleSoftJointImpl(b4_RigidBodyCL* bodies, const BodyInertia* inertias,
    b4_GpuGenericConstraint* constraints, SoftJointState* states,
    float h, float biasRate, float massScale, float impulseScale, bool warmStart, bool dissipationOnly)
{
    if (threadIdx.x == 0)
        solveSoftJoint(0,bodies,inertias,constraints,states,h,biasRate,massScale,impulseScale,warmStart,dissipationOnly);
}

// The cell a launch's group solves: of a colour of the 2x2x2 checkerboard, the overflow cell (colour 8), or of a
// body group (colour < 0).
__device__ __forceinline__ int softJointCell(int group, b4_cuInt4 split, int colour)
{
    int cell=split.x*split.y*split.z;
    if (colour<0) cell=group;
    else if (colour<8)
    {
        int z=(group/(split.x*split.y/4))*2+((colour&4)>>2);
        int rem=group%(split.x*split.y/4);
        int y=(rem/(split.x/2))*2+((colour&2)>>1);
        int x=(rem%(split.x/2))*2+(colour&1);
        cell=x+y*split.x+z*split.x*split.y;
    }
    return cell;
}

template<int Width>
__global__ void solveSoftJointCellsImpl(b4_RigidBodyCL* bodies, const BodyInertia* inertias,
    b4_GpuGenericConstraint* constraints, SoftJointState* states, const b4_cuContact4Data* records,
    const unsigned int* counts, const unsigned int* offsets, const int* batches,
    b4_cuInt4 split, int colour, float h, float biasRate, float massScale, float impulseScale, bool warmStart,
    bool dissipationOnly)
{
    const int cell=softJointCell(blockIdx.x,split,colour);
    int index=offsets[cell]+threadIdx.x, end=offsets[cell]+counts[cell];
    for (int batch=0; batch<batches[cell]; ++batch)
    {
        for (;index<end && records[index].m_batchIdx==batch;index+=Width)
        {
            int id=records[index].m_childIndexA;
            solveSoftJoint(id,bodies,inertias,constraints,states,h,biasRate,massScale,impulseScale,warmStart,dissipationOnly);
        }
        if (Width==32) __syncwarp(); else __syncthreads();
    }
}

#ifndef B4_CPU
// Collect non-empty spatial cells per checkerboard colour (0..8) once per step in parallel
// across all SMs so solveSoftJointAllColoursImpl never scans empty grid cells.
__global__ void collectSoftJointActiveCellsImpl(const unsigned int* counts, b4_cuInt4 split,
    int* activeCells, int* activeCounts, int maxPerColour)
{
    const int gridCells = split.x * split.y * split.z;
    const int totalCells = gridCells + 1;
    const int cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= totalCells || counts[cell] == 0)
        return;
    int colour = 8;
    if (cell < gridCells)
    {
        const int xy = split.x * split.y;
        const int z = cell / xy;
        const int rem = cell - z * xy;
        const int y = rem / split.x;
        const int x = rem - y * split.x;
        colour = (x & 1) | ((y & 1) << 1) | ((z & 1) << 2);
    }
    const int pos = atomicAdd(&activeCounts[colour], 1);
    if (pos < maxPerColour)
        activeCells[colour * maxPerColour + pos] = cell;
}

// A graph colour of soft joints (b4_GpuPgsConstraintSolverCUDA's joint colouring, B4_SOFT_JOINT_COLOURS): joints of
// one colour share no dynamic body, so each runs on a thread of its own, in parallel; the colours run one after the
// other. ids: the colour's joints (indices into constraints / states).
__global__ void solveSoftJointListImpl(const int* ids, int count, b4_RigidBodyCL* bodies,
    const BodyInertia* inertias, b4_GpuGenericConstraint* constraints, SoftJointState* states,
    float h, float biasRate, float massScale, float impulseScale, bool warmStart, bool dissipationOnly)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        solveSoftJoint(ids[i], bodies, inertias, constraints, states, h, biasRate, massScale, impulseScale, warmStart,
                       dissipationOnly);
}

// All graph colours of a few soft joints in one 256-thread block (one launch a pass): a colour's joints spread over the
// threads, a barrier between colours (__syncthreads orders the block's global writes).
__global__ __launch_bounds__(256, 1) void solveSoftJointColoursFusedImpl(const int* ids, const int* offsets, int numColours,
    b4_RigidBodyCL* bodies, const BodyInertia* inertias, b4_GpuGenericConstraint* constraints, SoftJointState* states,
    float h, float biasRate, float massScale, float impulseScale, bool warmStart, bool dissipationOnly)
{
    for (int colour = 0; colour < numColours; ++colour)
    {
        const int last = offsets[colour + 1];
        for (int i = offsets[colour] + (int)threadIdx.x; i < last; i += (int)blockDim.x)
            solveSoftJoint(ids[i], bodies, inertias, constraints, states, h, biasRate, massScale, impulseScale,
                           warmStart, dissipationOnly);
        __syncthreads();
    }
}

// Fused all-9-colours soft joint pass in a single 8-warp (256-thread) block over the
// pre-collected non-empty cells: cells of the same colour share no dynamic bodies and run
// in parallel across the 8 warps, while empty colours are skipped in O(1).
__global__ __launch_bounds__(256, 1) void solveSoftJointAllColoursImpl(b4_RigidBodyCL* bodies,
    const BodyInertia* inertias, b4_GpuGenericConstraint* constraints, SoftJointState* states,
    const b4_cuContact4Data* records, const unsigned int* counts, const unsigned int* offsets,
    const int* batches, const int* activeCells, const int* activeCounts, int maxPerColour,
    float h, float biasRate, float massScale, float impulseScale, bool warmStart, bool dissipationOnly)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    for (int colour = 0; colour < 9; ++colour)
    {
        const int nCells = min(activeCounts[colour], maxPerColour);
        if (nCells == 0)
            continue;
        for (int k = warp; k < nCells; k += 8)
        {
            const int c = activeCells[colour * maxPerColour + k];
            int index = offsets[c] + lane;
            const int end = offsets[c] + counts[c];
            const int nBatches = batches[c];
            for (int batch = 0; batch < nBatches; ++batch)
            {
                for (; index < end && records[index].m_batchIdx == batch; index += 32)
                {
                    int id = records[index].m_childIndexA;
                    solveSoftJoint(id, bodies, inertias, constraints, states, h, biasRate, massScale,
                                   impulseScale, warmStart, dissipationOnly);
                }
                __syncwarp();
            }
        }
        __syncthreads();
    }
}
#endif

#ifdef B4_CPU
// The CPU backend's: a cell to a thread, its joints in the records' order - batch after batch, as above. A batch's
// joints share no body, so they are solved the same, in the same order, as by the threads above (which on a CPU are
// fibers, switching at every batch).
__device__ __forceinline__ void solveSoftJointCellSerial(int cell, b4_RigidBodyCL* bodies, const BodyInertia* inertias,
    b4_GpuGenericConstraint* constraints, SoftJointState* states, const b4_cuContact4Data* records,
    const unsigned int* counts, const unsigned int* offsets, const int* batches, float h, float biasRate,
    float massScale, float impulseScale, bool warmStart, bool dissipationOnly)
{
    const int end=offsets[cell]+counts[cell], numBatches=batches[cell];
    for (int index=offsets[cell]; index<end && records[index].m_batchIdx<numBatches; ++index)
        solveSoftJoint(records[index].m_childIndexA,bodies,inertias,constraints,states,h,biasRate,massScale,
            impulseScale,warmStart,dissipationOnly);
}

__global__ void solveSoftJointCellsSerialImpl(b4_RigidBodyCL* bodies, const BodyInertia* inertias,
    b4_GpuGenericConstraint* constraints, SoftJointState* states, const b4_cuContact4Data* records,
    const unsigned int* counts, const unsigned int* offsets, const int* batches,
    b4_cuInt4 split, int colour, int numGroups, float h, float biasRate, float massScale, float impulseScale,
    bool warmStart, bool dissipationOnly)
{
    const int group=blockIdx.x*blockDim.x+threadIdx.x;
    if (group>=numGroups) return;
    solveSoftJointCellSerial(softJointCell(group,split,colour),bodies,inertias,constraints,states,records,counts,
        offsets,batches,h,biasRate,massScale,impulseScale,warmStart,dissipationOnly);
}
#endif
