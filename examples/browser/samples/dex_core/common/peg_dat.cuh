// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Static-fixture specialization of MMP's planar Divide and Truncate.
// One warp owns a peg. Keep the unconstrained rotation and tangential
// movement if a translation can separate all violated planes. If opposed
// planes trap the shape, truncate to the last admissible pose instead.
// Start poses are captured by collide() before the coupled TDS solve.
constexpr unsigned DAT_MASK = 0xffffffffu;
// Clip an edge against a finite rectangle in the support frame. Return
// its lowest point over the footprint, including a midpoint cut by an edge.
D bool clipped_low(V a,V end,V center,float c,float s,float sx,float sy,V& point) {
  V base=a+center,d=end-a;
  float x=base.x*c+base.y*s, y=base.y*c-base.x*s;
  float u=d.x*c+d.y*s, v=d.y*c-d.x*s;
  float lo=0,hi=1;
  if(fabsf(u)<1e-9f) { if(fabsf(x)>sx)return false; }
  else {
    float f=(-sx-x)/u, g=(sx-x)/u;
    lo=fmaxf(lo,fminf(f,g));hi=fminf(hi,fmaxf(f,g));
  }
  if(fabsf(v)<1e-9f) { if(fabsf(y)>sy)return false; }
  else {
    float f=(-sy-y)/v, g=(sy-y)/v;
    lo=fmaxf(lo,fminf(f,g));hi=fminf(hi,fmaxf(f,g));
  }
  point=a+d*(d.z>=0 ? lo:hi);
  return lo<=hi;
}
// Some randomized poses start inside the board. Do not let a scale-back
// fallback lock an infeasible starting pose. Keep the XY, orientation and RNG.
D float safe_drop(V p,Q q,V board) {
  V rel=p-board;
  if(fabsf(rel.x)>.196f || fabsf(rel.y)>.196f)return p.z;
  float lift=0;
  #pragma unroll 1
  for(int k=0;k<PEG_EDGES;++k){
    V a=rot(q,read3(peg_edges+6*k)),b=rot(q,read3(peg_edges+6*k+3)),r;
    if(clipped_low(a,b,rel,1,0,.1153f,.1153f,r))
      lift=fmaxf(lift,.02530f-rel.z-r.z);
  }
  return p.z+lift;
}
struct PegPlane {
  float d;
  V n, r;
  D void test(float gap, V normal, V offset) {
    if (gap < d) { d = gap; n = normal; r = offset; }
  }
  D void reduce() {
#ifdef __CUDACC__
    float best = d;
    for (int j=16;j;j>>=1) best=fminf(best,__shfl_xor_sync(DAT_MASK,best,j));
    int k=__ffs(__ballot_sync(DAT_MASK,best==d))-1;
    d=best;
    n={__shfl_sync(DAT_MASK,n.x,k),__shfl_sync(DAT_MASK,n.y,k),__shfl_sync(DAT_MASK,n.z,k)};
    r={__shfl_sync(DAT_MASK,r.x,k),__shfl_sync(DAT_MASK,r.y,k),__shfl_sync(DAT_MASK,r.z,k)};
#endif
  }
};
D Q peg_mix(Q a, Q b, float t) {
  Q q={a.x+t*(b.x-a.x),a.y+t*(b.y-a.y),a.z+t*(b.z-a.z),a.w+t*(b.w-a.w)};
  float m=rsqrtf(fmaxf(1.e-20f,dot(xyz(q),xyz(q))+q.w*q.w));
  return {q.x*m,q.y*m,q.z*m,q.w*m};
}
D bool board_near(V rel) {
  return fabsf(rel.x)<.198f && fabsf(rel.y)<.198f && fabsf(rel.z)<.108f;
}
D void board_sample(PegPlane& hit, B b, V board_rel, V r) {
  V x=board_rel+r, n;
  if(fabsf(x.x)>.116f || fabsf(x.y)>.116f || fabsf(x.z)>.026f)return;
  float d=board_distance(b,x,n);
  hit.test(d-.00034f,n,r);
}
#ifdef PEG_GUARDED
// The peg samples alone can miss a sharp corner of the board touching a
// flat part of a prong. Check the opposite direction as well. The circle
// and rounded rectangle conservatively enclose the two polygonal prongs.
D void rim_point(PegPlane& hit, V x, V r, Q q) {
  if(fabsf(x.x)>.0267f || fabsf(x.y)>.0102f || fabsf(x.z)>.0753f)return;
  V normal;
  float d;
  if(x.x>=0.f){
    V a={x.x-.0165f,x.y,0};
    d=len(a)-.0099f;
    normal=unit(a);
  }else{
    float a=x.x+.0165f,b=x.y;
    float dx=fabsf(a)-.00594f,dy=fabsf(b)-.00594f;
    V l={copysignf(fmaxf(dx,0.f),a),copysignf(fmaxf(dy,0.f),b),0};
    d=len(l)+fminf(fmaxf(dx,dy),0.f)-.00396f;
    normal=(dx>0 || dy>0) ? unit(l) :
           dx>dy ? V{copysignf(1.f,a),0,0} : V{0,copysignf(1.f,b),0};
  }
  float cap=fabsf(x.z)-.075f;
  if(cap>d){ d=cap; normal={0,0,copysignf(1.f,x.z)}; }
  // Bridge the two contours on the rear half of the peg.
  float side=fmaxf(fabsf(x.x)-.0165f,fabsf(x.y)-.0099f);
  float web=fmaxf(side,fmaxf(x.z,-.075f-x.z));
  if(web<d){
    d=web;
    if(web==side)normal=fabsf(x.x)-.0165f>fabsf(x.y)-.0099f ?
      V{copysignf(1.f,x.x),0,0} : V{0,copysignf(1.f,x.y),0};
    else normal={0,0,x.z>-.0375f ? 1.f:-1.f};
  }
  // With <=0.4 mm rim spacing allow for the midpoint of each segment.
  hit.test(d-.00022f,rot(q,normal)*-1.f,r);
}
__device__ __noinline__ void reverse_rim(PegPlane& hit,V u,Q q) {
  if(fabsf(u.z)>.106f)return;
#ifdef __CUDACC__
  const int k0 = threadIdx.x, ks = 32;
#else
  const int k0 = 0, ks = 1;
#endif
  for(int k=k0;k<RIM_EDGES;k+=ks){
    V r=read3(board_rim+6*k)-u;
    if(sq(r)>.086f*.086f)continue;
    V x=rot(conjq(q),r);
    if(fabsf(x.x)>.032f || fabsf(x.y)>.0155f || fabsf(x.z)>.081f)continue;
    V d=read3(board_rim+6*k+3)-u-r;
    V e=rot(conjq(q),d);
    int m=1+int(len(d)*2500.f);
    #pragma unroll 1
    for(int j=0;j<m;++j){
      float t=float(j)/m;
      rim_point(hit,x+e*t,r+d*t,q);
    }
    rim_point(hit,x+e,r+d,q);
  }
}
#endif
// Peg93 is two polygonal extrusions with a web only on the rear half.
// Probe both rims, the web, the long edges and their intersections with
// the board slab. The SDF is positive in the holes, including below the rim.
__device__ __noinline__ PegPlane peg_planes(B b,int i,V p,Q q,bool fixture) {
  PegPlane hit={1.f,{0,0,1},{}};
  V z=rot(q,{0,0,1}), u=p-board_location(b,i);
  bool bench=p.z-b.X(2,i)<.081f;
#ifdef __CUDACC__
  const int k0 = threadIdx.x, ks = 32;
#else
  const int k0 = 0, ks = 1;
#endif
  for (int k=k0; k<PEG_RAILS; k+=ks) {
    V a=read3(peg_rails+3*k);
    V base=rot(q,{a.x,a.y,0});
    V lo=base-z*.075f, hi=base+z*a.z;
    if(bench) {
      if(on_table(b,i,p+lo)) hit.test(p.z+lo.z-b.X(2,i)-.000025f,{0,0,1},lo);
      if(on_table(b,i,p+hi)) hit.test(p.z+hi.z-b.X(2,i)-.000025f,{0,0,1},hi);
    }
    if(!fixture) continue;
    V m=u+base;
    if(fminf(lo.z,hi.z)+u.z>.026f || fmaxf(lo.z,hi.z)+u.z<-.026f)continue;
    // Restrict the axial samples to the part of the rail inside the slab.
    float t0=-.075f,t1=a.z;
    if(fabsf(z.z)>.0001f){
      float f=(-.02505f-m.z)/z.z,g=(.02505f-m.z)/z.z;
      t0=clamp(fminf(f,g),-.075f,a.z);
      t1=clamp(fmaxf(f,g),-.075f,a.z);
    }
    // Check lateral clearance on both lip planes. A rail may just
    // clip a wall between the depth stations during a tilted descent.
    if(fabsf(z.z)>.5f) {
      for(int side=-1;side<=1;side+=2){
        float t=(side*.02498f-m.z)/z.z;
        if(t<-.075f || t>a.z)continue;
        V r=base+z*t,x=u+r,n;
        float d=board_distance(b,{x.x,x.y,0},n);
        if(d>-.001f && d<.00034f)hit.test(d-.00034f,n,r);
      }
    }
    int steps=min(80,1+int((t1-t0)*540.f));
    #pragma unroll 1
    for(int s=0;s<=steps;++s)
      board_sample(hit,b,u,base+z*(t0+(t1-t0)*(float(s)/steps)));
  }
  V rel=p-V{b.X(3,i),b.X(4,i),b.X(2,i)};
  float c=b.X(5,i),s=b.X(6,i);
  if(bench && (fabsf(c*rel.x+s*rel.y)>.286f || fabsf(c*rel.y-s*rel.x)>.529f)) {
    for(int k=k0;k<PEG_EDGES;k+=ks){
      V a=rot(q,read3(peg_edges+6*k)),z=rot(q,read3(peg_edges+6*k+3)),r;
      if(clipped_low(a,z,rel,c,s,.36751f,.61001f,r))hit.test(rel.z+r.z-.000025f,{0,0,1},r);
    }
  }
#ifdef PEG_GUARDED
  if(fixture)reverse_rim(hit,u,q);
#endif
  hit.reduce();
  return hit;
}
// Test hook for mesh regression cases. Only writes the pre-solve scratch.
__global__ void probe_peg_planes(B b) {
  int i=blockIdx.x;
  V p=b.get(b.s,33,i);
  Q q=b.quat(b.s,29,i);
  PegPlane h=peg_planes(b,i,p,q,true);
  if(threadIdx.x==0) {
    b.X(256,i)=h.d;
    b.X(257,i)=h.n.x;b.X(258,i)=h.n.y;b.X(259,i)=h.n.z;
    b.X(260,i)=h.r.x;b.X(261,i)=h.r.y;b.X(262,i)=h.r.z;
  }
}
// Remove inward normal speed at the material point. Include angular
// inertia, so a rotating tip can stop without killing tangential motion.
D void stop_peg(B b,int i,Q q,PegPlane h,V& v,V& w) {
  V a=cross(h.r,h.n);
  float vn=dot(h.n,v)+dot(a,w);
  if(vn>=0)return;
  V l=rot(conjq(q),a), inertia=b.get(b.params,1,i);
  V dw=rot(q,{l.x/inertia.x,l.y/inertia.y,l.z/inertia.z});
  float inv=1.f/b.params[i];
  float j=-vn/(inv+dot(a,dw));
  v=v+h.n*(j*inv);
  w=w+dw*j;
}
__global__ void truncate_peg(B b) {
  int i=blockIdx.x;
  V p0=b.get(b.x,256,i), p1=b.get(b.s,33,i);
  Q q0=b.quat(b.x,259,i), q1=b.quat(b.s,29,i);
  if(dot(xyz(q0),xyz(q1))+q0.w*q1.w<0)q1={-q1.x,-q1.y,-q1.z,-q1.w};
  V v=b.get(b.s,68,i),w=b.get(b.s,65,i);
  V r0=p0-board_location(b,i), r1=p1-board_location(b,i), delta=p1-p0;
  float span=len(delta)+.167f*len(xyz(mul(conjq(q0),q1)));
  bool fixture= fminf(r0.z,r1.z)<.108f && fminf(r0.x,r1.x)<.198f &&
     fmaxf(r0.x,r1.x)>-.198f && fminf(r0.y,r1.y)<.198f && fmaxf(r0.y,r1.y)>-.198f;
  if(!fixture && fminf(p0.z,p1.z)-b.X(2,i)>.081f) return;
  // Resolve the path in short slices near slot walls. A very large
  // proposal loses its excess travel instead of tunnelling in one step.
  int slices=fixture?1+int(fminf(4095.f,span*500.f)):1;
  int count=min(slices,24);
  V p=p0,shift={};
  Q q=q0;
  float allowance=b.adr[7];  // metres of permitted compression during transfer
  bool touched=false;
  for(int s=1;s<=count;++s) {
    float t=float(s)/slices;
    V target=p0+delta*t+shift;
    Q proposal=peg_mix(q0,q1,t);
    bool board=fixture && board_near(target-board_location(b,i));
    PegPlane hit=peg_planes(b,i,target,proposal,board);
    if(hit.d < -allowance) {
      touched=true;
      V before=target;
      for(int loop=0;loop<5 && hit.d < -allowance;++loop) {
        V step=hit.n*(.000025f-allowance-hit.d);
        target=target+step;
        stop_peg(b,i,proposal,hit,v,w);
        if(!board)break;
        hit=peg_planes(b,i,target,proposal,true);
      }
      if(board && (hit.d < -allowance || sq(target-before) > .004f*.004f)) {
        // Opposed normals or too much displacement. Bisect only this
        // slice, keeping the most recent feasible position and rotation.
        float low=0, high=1;
        for(int it=0;it<6;++it) {
          float mid=.5f*(low+high);
          PegPlane h=peg_planes(b,i,p+(before-p)*mid,peg_mix(q,proposal,mid),true);
          if(h.d < -allowance) high=mid; else low=mid;
        }
        p=p+(before-p)*low;
        q=peg_mix(q,proposal,low);
        break;
      }
      shift=shift+(target-before);
    }
    p=target;
    q=proposal;
  }
  if(threadIdx.x==0 && (touched || slices>count)) {
    b.S(29,i)=q.x;b.S(30,i)=q.y;b.S(31,i)=q.z;b.S(32,i)=q.w;
    b.S(33,i)=p.x;b.S(34,i)=p.y;b.S(35,i)=p.z;
    b.S(65,i)=w.x;b.S(66,i)=w.y;b.S(67,i)=w.z;
    b.S(68,i)=v.x;b.S(69,i)=v.y;b.S(70,i)=v.z;
  }
}
