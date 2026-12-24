// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// C+ keeps all 22 hand actions. Only the seven arm references are filtered.
// adr[4] blends in slower motion. adr[5] is training-only planner guidance
// in C and the probability of a teacher-driven episode in D.
D void guarded_arm(B b, int i, const float* action) {
  float blend = b.adr[4], rate = .5f - .25f * blend;
  V wrist = b.pos(arm_lids[8], i);
  float speed = 1.40f + blend * (.33f - 1.40f);
  // An optional slower preset scales both arm ceilings. All hand rates
  // and the physics and policy clocks stay unchanged.
  rate *= b.adr[6];
  speed *= b.adr[6];
  // Use robot proprioception and nominal work surface for low-speed approach.
  // No privileged peg or board coordinates in the deployed controller.
  float low = clamp((.455f - wrist.z) / .105f, 0.f, 1.f);
  float down = speed * (1.f - .70f * blend * low);
  float vel[7];
  V v = {};
#ifndef VISION
  const float* path = hover_refs + 115 * int(b.X(249,i));
  float phase = clamp((b.X(1,i)+1.f) / (60.f*path[2]),0.f,1.f);
  int segment = min(int(phase*15),14);
  float mix = b.adr[5] * clamp((1.f-phase)*4,0.f,1.f) * clamp((wrist.z-.465f)*15,0.f,1.f);
#endif
  for(int j=0; j<7; ++j) {
    float lim = velocity[j] * rate;
    float vj = clamp(6.f*action[j], -lim, lim);
#ifndef VISION
    const float* k = path + 3 + 7*segment + j;
    float demo = k[0] + (k[7]-k[0])*(15*phase-segment);
    float follow = 15.f*(k[7]-k[0])/path[2] + 4.f*(demo-b.U(j,i));
    vj += mix * (clamp(follow,-lim,lim)-vj);
#endif
    // Smooth the velocity references, including reversals. Bound the final
    // Cartesian command below. The torque drives may still lag or overshoot.
    float prev = b.X(242+j,i);
    vel[j] = vj + .52f * blend * (prev - vj);
    V axis = rot(b.rotq(jlinks[j],i),j%2 ? V{0,1,0}:V{0,0,1});
    v = v + cross(axis, wrist-b.pos(jlinks[j],i))*vel[j];
  }
#ifdef FIRM_CONTACT
  // Avoid winding up the servo against the table. In joint space, project
  // outward commands for low links and attenuate a fast incoming wrist.
  V measured = {};
  for(int j=0;j<7;++j){
    V axis=rot(b.rotq(jlinks[j],i),j%2 ? V{0,1,0}:V{0,0,1});
    measured=measured+cross(axis,wrist-b.pos(jlinks[j],i))*b.S(36+j,i);
  }
  float brake=clamp((len(measured)-.27f)/.14f,0.f,.88f);
  if(dot(measured,v)>0) speed*=1.f-brake;
  // Do not allow commands to drive the elbow down alongside the table.
  V elbow=b.pos(jlinks[3],i);
  if(elbow.z<.48f) {
    float dz=0,denom=.001f,g[3];
    for(int j=0;j<3;++j) {
      V axis=rot(b.rotq(jlinks[j],i), j==1?V{0,1,0}:V{0,0,1});
      g[j]=cross(axis,elbow-b.pos(jlinks[j],i)).z;
      dz+=g[j]*vel[j];
      denom+=g[j]*g[j];
    }
    float lift=clamp(3.f*(.405f-elbow.z),-.22f,.15f);
    for(int j=0;j<3;++j) {
      float next=clamp(vel[j]+fmaxf(0.f,lift-dz)*g[j]/denom,-rate*velocity[j],rate*velocity[j]);
      V axis=rot(b.rotq(jlinks[j],i), j==1?V{0,1,0}:V{0,0,1});
      v=v+cross(axis,wrist-b.pos(jlinks[j],i))*(next-vel[j]);
      vel[j]=next;
    }
  }
#endif
#ifdef ARM_LAG_LIMIT
  // Limit reference windup against an obstruction. Allow motion that
  // unloads the joint. The softer wrist servos have longer tracking lags.
  v = {};
  for (int j = 0; j < 7; ++j) {
    float lag = b.U(j,i) - b.S(j,i);
    float limit = ARM_LAG_LIMIT * (j < 4 ? 1.f : j == 4 ? 1.5f : j == 5 ? 2.f : 4.f);
    if (lag * vel[j] > 0.f)
      vel[j] *= clamp((limit - fabsf(lag)) / (.20f * limit), 0.f, 1.f);
    V axis = rot(b.rotq(jlinks[j],i),j%2 ? V{0,1,0}:V{0,0,1});
    v = v + cross(axis,wrist-b.pos(jlinks[j],i))*vel[j];
  }
#endif
  float scale = fminf(1.f, speed / fmaxf(len(v),1.e-6f));
  if (v.z<0) scale = fminf(scale, down / -v.z);
  for(int j=0;j<7;++j) {
    float ref = b.U(j,i);
    float next = clamp(ref + scale * vel[j] / 60.f,lower[j],upper[j]);
    b.X(242+j,i) = (next-ref)*60.f;
    b.U(j,i) = next;
  }
  b.X(250,i)=wrist.x;
  b.X(251,i)=wrist.y;
  b.X(252,i)=wrist.z;
}

