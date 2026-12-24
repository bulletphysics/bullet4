// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0


#ifdef PEG_GUARDED
// The palm has no finger ancestors. Use a bounded, damped correction in
// the seven arm coordinates, leaving all physical velocities to TDS. The
// normal points from the peg toward the palm. Never displace the fixture.
__global__ void separate_palm(B b) {
  int i=blockIdx.x;
  V center=b.get(b.s,33,i),p=b.pos(lids[0],i);
  if(sq(p-center)>.29f*.29f)return;
  Q obj=b.quat(b.s,29,i),hand=b.rotq(lids[0],i);
  Shape shape=b.shape(i);
  PegPlane h={.01f,{0,0,1},{}};
#ifdef __CUDACC__
  int lane=threadIdx.x;
  #pragma unroll 1
  for(int k=lane;k<PALM_SAMPLES;k+=32) {
    V a=p+rot(hand,read3(palm_probes+3*k));
    V x=rot(conjq(obj),a-center);
    if(fabsf(x.x)>.027f || fabsf(x.y)>.0105f || fabsf(x.z)>.076f)continue;
    V n;
    float gap=shape.distance(x,n);
    if(sq(n)>.5f)h.test(gap,rot(obj,n),a);
  }
  // Use remaining finger overlap only after local joint correction.
  // A finger at a joint limit can require moving the common parent.
  h.d+=.00065f;
  if(lane<5){
    int k=256+7*lane;
    h.test(b.X(k,i)+.002f,b.get(b.x,k+1,i),b.get(b.x,k+4,i));
  }
  h.reduce();
  float excess=-h.d-b.adr[7];
  if(excess<=0.f)return;
  float g=0.f;
  if(lane<7)g=dot(h.n,finger_jac(b,i,lane,h.r));
  float sum=g*g;
  for(int step=16;step;step>>=1)sum+=__shfl_xor_sync(DAT_MASK,sum,step);
  if(lane<7){
    float x=b.S(lane,i);
    float dx=clamp(g*fminf(excess,.002f)/(.0009f+sum),-.0035f,.0035f);
    b.S(lane,i)=clamp(x+dx,fminf(x,lower[lane]),fmaxf(x,upper[lane]));
  }
#else
  for(int k=0;k<PALM_SAMPLES;++k) {
    V a=p+rot(hand,read3(palm_probes+3*k));
    V x=rot(conjq(obj),a-center);
    if(fabsf(x.x)>.027f || fabsf(x.y)>.0105f || fabsf(x.z)>.076f)continue;
    V n;
    float gap=shape.distance(x,n);
    if(sq(n)>.5f)h.test(gap,rot(obj,n),a);
  }
  h.d+=.00065f;
  for(int lane=0;lane<5;++lane){
    int k=256+7*lane;
    h.test(b.X(k,i)+.002f,b.get(b.x,k+1,i),b.get(b.x,k+4,i));
  }
  float excess=-h.d-b.adr[7];
  if(excess<=0.f)return;
  float g[7], sum=0.f;
  for(int lane=0;lane<7;++lane){
    g[lane]=dot(h.n,finger_jac(b,i,lane,h.r));
    sum+=g[lane]*g[lane];
  }
  for(int lane=0;lane<7;++lane){
    float x=b.S(lane,i);
    float dx=clamp(g[lane]*fminf(excess,.002f)/(.0009f+sum),-.0035f,.0035f);
    b.S(lane,i)=clamp(x+dx,fminf(x,lower[lane]),fmaxf(x,upper[lane]));
  }
#endif
}
#endif


#ifdef PEG_GUARDED
// Last resort after compliant split correction. If a joint limit, slot or
// opposing digit blocks the correction, divide the *coupled* motion once.
// Validate actual FK at the midpoint. Fall back to the preceding pose on
// a second violation. Velocities and physical impulses remain those of TDS.
constexpr int HAND_START=291, HAND_GAPS=327, HAND_FRACTION=348;
__global__ void capture_hand(B b){
  int i=blockIdx.x;
#ifdef __CUDACC__
  for(int j=threadIdx.x;j<36;j+=32)b.X(HAND_START+j,i)=b.S(j,i);
#else
  for(int j=0;j<36;++j)b.X(HAND_START+j,i)=b.S(j,i);
#endif
}
template<bool midpoint, bool report=false>
__global__ void hand_clearance(B b) {
  int i=blockIdx.x,k=blockIdx.y;
  if(midpoint && b.X(HAND_FRACTION,i)==1.f)return;
  bool palm=k==20;
  int link=palm?lids[0]:probe_links[k];
  V center=b.get(b.s,33,i),p=b.pos(link,i);
  float gap=.01f;
#ifdef __CUDACC__
  int lane=threadIdx.x;
  if(sq(p-center)<(palm?.24f*.24f:.18f*.18f)){
    Q obj=conjq(b.quat(b.s,29,i)),hand=b.rotq(link,i);
    Shape shape=b.shape(i);
    const float* points=palm?palm_probes:gripper_probes+3*PAD_PROBES*k;
    V rel=rot(obj,p-center);
    Q orientation=mul(obj,hand);
    #pragma unroll 1
    for(int j=lane;j<(palm?PALM_SAMPLES:PAD_PROBES);j+=32){
      V x=rel+rot(orientation,read3(points+3*j));
      if(fabsf(x.x)>.027f || fabsf(x.y)>.0105f || fabsf(x.z)>.076f)continue;
      V n;
      gap=fminf(gap,shape.distance(x,n));
    }
    for(int step=16;step;step>>=1)gap=fminf(gap,__shfl_down_sync(DAT_MASK,gap,step));
  }
  if(!lane) {
    if(report)b.X(256+k,i)=gap;
    else b.X(HAND_GAPS+k,i)=gap+(palm?.0016f:.00255f);
  }
#else
  if(sq(p-center)<(palm?.24f*.24f:.18f*.18f)){
    Q obj=conjq(b.quat(b.s,29,i)),hand=b.rotq(link,i);
    Shape shape=b.shape(i);
    const float* points=palm?palm_probes:gripper_probes+3*PAD_PROBES*k;
    V rel=rot(obj,p-center);
    Q orientation=mul(obj,hand);
    for(int j=0;j<(palm?PALM_SAMPLES:PAD_PROBES);++j){
      V x=rel+rot(orientation,read3(points+3*j));
      if(fabsf(x.x)>.027f || fabsf(x.y)>.0105f || fabsf(x.z)>.076f)continue;
      V n;
      gap=fminf(gap,shape.distance(x,n));
    }
  }
  if(report)b.X(256+k,i)=gap;
  else b.X(HAND_GAPS+k,i)=gap+(palm?.0016f:.00255f);
#endif
}
template<bool midpoint>
__global__ void divide_hand(B b) {
  int i=blockIdx.x;
  if(midpoint && b.X(HAND_FRACTION,i)==1.f)return;
#ifdef __CUDACC__
  int lane=threadIdx.x;
  bool blocked=__any_sync(DAT_MASK,lane<21 && b.X(HAND_GAPS+lane,i)<-b.adr[7]);
  if(midpoint && !blocked){
    V p=b.get(b.s,33,i);
    PegPlane h=peg_planes(b,i,p,b.quat(b.s,29,i),board_near(p-board_location(b,i)));
    blocked=h.d < -b.adr[7]-.000001f;
  }
  float t=midpoint ? 0.f:.5f;
  if(!lane)b.X(HAND_FRACTION,i)=blocked?t:(midpoint?.5f:1.f);
  if(!blocked)return;
  if(lane<29){
    float q=b.X(HAND_START+lane,i);
    b.S(lane,i)=q+t*(b.S(lane,i)-q);
  }
  if(lane<3){
    float p=b.X(HAND_START+33+lane,i);
    b.S(33+lane,i)=p+t*(b.S(33+lane,i)-p);
  }
  if(!lane){
    Q a=b.quat(b.x,HAND_START+29,i),z=b.quat(b.s,29,i);
    if(dot(xyz(a),xyz(z))+a.w*z.w<0)z={-z.x,-z.y,-z.z,-z.w};
    Q q=midpoint?a:peg_mix(a,z,t);
    b.S(29,i)=q.x;b.S(30,i)=q.y;b.S(31,i)=q.z;b.S(32,i)=q.w;
  }
#else
  bool blocked=false;
  for(int lane=0;lane<21;++lane) if(b.X(HAND_GAPS+lane,i)<-b.adr[7]) blocked=true;
  if(midpoint && !blocked){
    V p=b.get(b.s,33,i);
    PegPlane h=peg_planes(b,i,p,b.quat(b.s,29,i),board_near(p-board_location(b,i)));
    blocked=h.d < -b.adr[7]-.000001f;
  }
  float t=midpoint ? 0.f:.5f;
  b.X(HAND_FRACTION,i)=blocked?t:(midpoint?.5f:1.f);
  if(!blocked)return;
  for(int lane=0;lane<29;++lane){
    float q=b.X(HAND_START+lane,i);
    b.S(lane,i)=q+t*(b.S(lane,i)-q);
  }
  for(int lane=0;lane<3;++lane){
    float p=b.X(HAND_START+33+lane,i);
    b.S(33+lane,i)=p+t*(b.S(33+lane,i)-p);
  }
  {
    Q a=b.quat(b.x,HAND_START+29,i),z=b.quat(b.s,29,i);
    if(dot(xyz(a),xyz(z))+a.w*z.w<0)z={-z.x,-z.y,-z.z,-z.w};
    Q q=midpoint?a:peg_mix(a,z,t);
    b.S(29,i)=q.x;b.S(30,i)=q.y;b.S(31,i)=q.z;b.S(32,i)=q.w;
  }
#endif
}
#endif

// Allow pad compression, then project only the finger's joint coordinates
// away from the peg. Never move the peg through a hard fixture for the hand.
// The coupled TDS solve remains responsible for friction and grasp forces.
__global__ void limit_pad_compression(B b) {
  int i=blockIdx.x,digit=blockIdx.y;
  V center=b.get(b.s,33,i);
  Q obj=b.quat(b.s,29,i);
  int start=first_joint(digit),end=end_joint(digit,2);
  Shape shape=b.shape(i);
  PegPlane h={.01f,{0,0,1},{}};
  int link_end=start;
#ifdef __CUDACC__
  int lane=threadIdx.x;
  #pragma unroll 1
  for(int part=0;part<4;++part) {
    int idx=part==3?15+digit:3*digit+part;
    int link=probe_links[idx];
    V p=b.pos(link,i);
    if(sq(p-center)>.18f*.18f)continue;
    Q q=b.rotq(link,i);
    #pragma unroll 1
    for(int j=lane;j<PAD_PROBES;j+=32) {
      V a=p+rot(q,read3(gripper_probes+3*(idx*PAD_PROBES+j)));
      V x=rot(conjq(obj),a-center);
      if(fabsf(x.x)>.027f || fabsf(x.y)>.0105f || fabsf(x.z)>.076f)continue;
      V n;
      float gap=shape.distance(x,n);
      if(gap<h.d && sq(n)>.5f){
        h={gap,rot(obj,n),a};
        link_end=end_joint(digit,min(part,2));
      }
    }
  }
  float original=h.d;
  h.reduce();
#ifdef PEG_GUARDED
  if(!lane){
    int k=256+7*digit;
    b.X(k,i)=h.d;
    b.X(k+1,i)=h.n.x;b.X(k+2,i)=h.n.y;b.X(k+3,i)=h.n.z;
    b.X(k+4,i)=h.r.x;b.X(k+5,i)=h.r.y;b.X(k+6,i)=h.r.z;
  }
#endif
  float excess=-h.d-.00145f-b.adr[7];
  if(excess<=0.f)return;
  int owner=__ffs(__ballot_sync(DAT_MASK,h.d==original))-1;
  link_end=__shfl_sync(DAT_MASK,link_end,owner);
  int j=start+lane;
  float g=0.f,qd=0.f,inv=0.f;
  if(j<link_end && j<end){
    g=dot(h.n,finger_jac(b,i,j,h.r));
    qd=b.S(36+j,i);
    inv=1.f/(.0001f+rotor[j]+b.params[(4+j)*b.N+i]+
                 (b.U(58+j,i)+b.U(29+j,i)/120.f)/120.f);
  }
  float sum=g*g*inv, speed=g*qd;
  for(int step=16;step;step>>=1){
    sum+=__shfl_xor_sync(DAT_MASK,sum,step);
    speed+=__shfl_xor_sync(DAT_MASK,speed,step);
  }
  if(j<link_end && j<end && sum>.0001f) {
    float x=b.S(j,i),dir=g*inv/sum;
    float dx=clamp(.85f*excess*dir,-.055f,.055f);
    b.S(j,i)=clamp(x+dx,fminf(x,lower[j]),fmaxf(x,upper[j]));
#ifndef GRIP_SPLIT
    b.S(36+j,i)=qd+clamp(-fminf(0.f,speed)*dir,-6.f,6.f);
#endif
  }
#else
  for(int part=0;part<4;++part) {
    int idx=part==3?15+digit:3*digit+part;
    int link=probe_links[idx];
    V p=b.pos(link,i);
    if(sq(p-center)>.18f*.18f)continue;
    Q q=b.rotq(link,i);
    for(int j=0;j<PAD_PROBES;++j) {
      V a=p+rot(q,read3(gripper_probes+3*(idx*PAD_PROBES+j)));
      V x=rot(conjq(obj),a-center);
      if(fabsf(x.x)>.027f || fabsf(x.y)>.0105f || fabsf(x.z)>.076f)continue;
      V n;
      float gap=shape.distance(x,n);
      if(gap<h.d && sq(n)>.5f){
        h={gap,rot(obj,n),a};
        link_end=end_joint(digit,min(part,2));
      }
    }
  }
#ifdef PEG_GUARDED
  {
    int k=256+7*digit;
    b.X(k,i)=h.d;
    b.X(k+1,i)=h.n.x;b.X(k+2,i)=h.n.y;b.X(k+3,i)=h.n.z;
    b.X(k+4,i)=h.r.x;b.X(k+5,i)=h.r.y;b.X(k+6,i)=h.r.z;
  }
#endif
  float excess=-h.d-.00145f-b.adr[7];
  if(excess<=0.f)return;
  int count=min(link_end,end)-start;
  if(count<=0)return;
  float g[8], qd[8], inv[8], sum=0.f, speed=0.f;
  for(int u=0;u<count;++u){
    int j=start+u;
    g[u]=dot(h.n,finger_jac(b,i,j,h.r));
    qd[u]=b.S(36+j,i);
    inv[u]=1.f/(.0001f+rotor[j]+b.params[(4+j)*b.N+i]+
                  (b.U(58+j,i)+b.U(29+j,i)/120.f)/120.f);
    sum+=g[u]*g[u]*inv[u];
    speed+=g[u]*qd[u];
  }
  if(sum>.0001f) {
    for(int u=0;u<count;++u){
      int j=start+u;
      float x=b.S(j,i),dir=g[u]*inv[u]/sum;
      float dx=clamp(.85f*excess*dir,-.055f,.055f);
      b.S(j,i)=clamp(x+dx,fminf(x,lower[j]),fmaxf(x,upper[j]));
#ifndef GRIP_SPLIT
      b.S(36+j,i)=qd[u]+clamp(-fminf(0.f,speed)*dir,-6.f,6.f);
#endif
    }
  }
#endif
}
