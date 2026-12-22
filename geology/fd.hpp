#pragma once
#include <vector>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <chrono>
#include <stdexcept>
using namespace std;
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif
using V=vector<float>;
template<class F> inline void slices(int n,F f){
#ifdef __APPLE__
 dispatch_apply_f(n,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),&f,[](void *ctx,size_t i){(*static_cast<F*>(ctx))(int(i));});
#else
 #pragma omp parallel for schedule(static)
 for(int i=0;i<n;i++) f(i);
#endif
}
double now(){return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count();}
template<class T>void put(ostream& s,const vector<T>& v){
 s.write((const char*)v.data(),sizeof(T)*v.size());if(!s)throw runtime_error("write failed");
}
template<class T>void get(istream& s,vector<T>& v){
 s.read((char*)v.data(),sizeof(T)*v.size());if(!s)throw runtime_error("input truncated");
}
// The six stiffness entries used below are C11, C12, C33, C13, C66, C44
// in GPa, followed by density in kg/m^3. C12 is derived from C11 and C66.
struct Rock{float a,b,c,f,h,l,r;};
struct FD{
 int r,n,nz,p,w,h,d,m,N,sx,sy,sz,block,H,end;
 double dx,dt,hz;char source;
 V A,B,C,F,XY,XZ,YZ,ix,iy,iz,g,P,Q,R,L,M,O;
 vector<pair<int,float>> src;
 // The exposed edge is three active samples thick because the composed
 // staggered stencil spans three offsets. Use local axial P, SH, SV speeds.
 struct Edge { int i,step; float ax,ay,az; };
 vector<Edge> edges;
 FD(bool patch=false,bool halfTime=false,int buffer=0,bool outgoing=true){
  ifstream inp("case.txt");
  if(!(inp>>r>>sx>>sy>>sz>>hz>>source)||r<1||r>3)throw runtime_error("case.txt");
  dx=32./r;dt=.0025/r;block=16*r;H=320*r;end=800*r;
  n=96*r;nz=80*r;p=16*r;
  if(patch){n=48*r;dx=8./r;dt=.000625/r;H=200*r;end=480*r;block=8*r;}
  if(halfTime){dt*=.5;block*=2;H*=2;end*=2;}
  if(sx<0||sy<0||sz<0||sx*r>=n||sy*r>=n||sz*r>=nz||!(hz>0)||string("xyze").find(source)==string::npos)
     throw runtime_error("invalid source");
  const int thickness=p;
  p+=buffer*r;
  w=n+2*p;h=nz+p;d=w*w;m=d*h;N=3*m;
  sx=(p+sx*r);sy=(p+sy*r);sz*=r;
  Rock rock[10];
  // For these ten materials the angular sweep in cases3d.py checks
  // the vertical S lower bound and horizontal P upper bound used below.
  for(auto &q:rock){
   double vp,vs,rho,e,de,ga;
   if(!(inp>>vp>>vs>>rho>>e>>de>>ga))throw runtime_error("bad material");
   double c=vp*vp*rho*1e-9,l=vs*vs*rho*1e-9,a=c*(1+2*e),t=l*(1+2*ga),f=sqrt((c-l)*(c-l+2*de*c))-l;
   if(!(rho>0&&l>0&&c>l&&t>0&&(a-t)*c>f*f))throw runtime_error("indefinite stiffness");
   q={float(a),float(a-2*t),float(c),float(f),float(t),float(l),float(rho)};
   if((!(patch&&r==1)&&vs/(dx*2.78*hz)<6)||sqrt(a*1e9/rho)*dt/dx*sqrt(3.)*7/6>=1)throw runtime_error("sampling or Courant screen failed");
  }
  for(V* v:{&A,&B,&C,&F,&XY,&XZ,&YZ,&ix,&iy,&iz,&g,&P,&Q,&R,&L,&M,&O})v->resize(m);
  vector<unsigned char> ids(n*n*nz),id(m);
  ifstream is("rock.bin",ios::binary);get(is,ids);
  if(*max_element(ids.begin(),ids.end())>=10)throw runtime_error("rock id");
  bool layered=false;
  for(size_t i=n*n;i<ids.size();++i){
    const Rock& a=rock[ids[i]];
    const Rock& b=rock[ids[i-n*n]];
    if(a.a!=b.a || a.c!=b.c || a.f!=b.f || a.l!=b.l || a.h!=b.h || a.r!=b.r){layered=true;break;}
  }
  if(!layered)throw runtime_error("expected internal vertical material contrasts");
  for(int z=0,i=0;z<h;z++)for(int y=0;y<w;y++)for(int x=0;x<w;x++,i++)
   id[i]=ids[clamp(x-p,0,n-1)+n*(clamp(y-p,0,n-1)+n*min(z,nz-1))];
  // Extend the nearest physical lithology through the padding. The duration
  // scaling keeps damping per second fixed under a grid or time refinement.
  auto ramp=[&](int i){double v=max(0.,1.-i/double(thickness));return v*v*v;};
  double scale=1e9*dt*dt/(dx*dx);
  array<vector<Edge>,46> level;
  for(int z=0;z<h;z++)for(int y=2;y<w-2;y++)for(int x=2;x<w-2;x++){
    int i=z*d+y*w+x;
    if(z>=h-2)continue;
    auto &t=rock[id[i]];
    auto avg=[&](int a,int b,bool horiz){
     auto s=[&](int j){auto& v=rock[id[j]];return horiz?v.h:v.l;};
     return 4.f/(1/s(i)+1/s(i+a)+1/s(i+b)+1/s(i+a+b));};
    A[i]=t.a;B[i]=t.b;C[i]=t.c;F[i]=t.f;
    if(!z){A[i]-=t.f*t.f/t.c;B[i]-=t.f*t.f/t.c;C[i]=F[i]=0;}
    XY[i]=avg(1,w,true);XZ[i]=avg(1,d,false);YZ[i]=avg(w,d,false);
    ix[i]=2*scale/(t.r+rock[id[i+1]].r);iy[i]=2*scale/(t.r+rock[id[i+w]].r);iz[i]=2*scale/(t.r+rock[id[i+d]].r);
    if(outgoing){
      g[i]=1;
      // Match the first outgoing sample in physical coordinates under refinement.
      const int left=4*r+1,right=5*r;
      int bx=max({0,left-x,right-(w-1-x)});
      int by=max({0,left-y,right-(w-1-y)});
      int bz=max(0,right-(h-1-z));
      if(bx+by+bz){
        // Edges and corners step diagonally inwards. Process the inner
        // layers first to ensure each neighbor already has its new value.
        const int n=(bx>0)+(by>0)+(bz>0);
        const int step=(bx?(x<left?1:-1):0)+(by?(y<left?w:-w):0)-(bz?d:0);
        auto ratio=[&](double stiffness){
            double c=sqrt(1e9*stiffness/t.r/n)*dt/dx;
            return float((c-1)/(c+1));};
        level[bx+by+bz].push_back({i,step,ratio(bx?t.a:by?t.h:t.l),
                                  ratio(by?t.a:bx?t.h:t.l),ratio(bz?t.c:t.l)});
      }
    }else g[i]=exp((halfTime?-.10:-.20)/r*(ramp(min(x,w-1-x))+ramp(min(y,w-1-y))+ramp(h-1-z)));
    double X=(x-sx)*dx,Y=(y-sy)*dx,Z=(z-sz)*dx;
    if(X*X+Y*Y+Z*Z<(patch?120*120:500*500)){
     for(int j=0;j<3;j++)if(source=='e'||source=="xyz"[j]){
      const double s=patch?12.:72.,a=X+(j==0)*dx*.5,b=Y+(j==1)*dx*.5,c=Z+(j==2)*dx*.5;
      double u=exp(-.5*(a*a+b*b+c*c)/(s*s));
      if(source=='e')u*=(j==0?a:j==1?b:c)/s;
      src.emplace_back(i+j*m,u*dt*dt*1e4*(j==0?ix:j==1?iy:iz)[i]/scale*2300);
     }
    }
  }
  for(const auto &group:level)edges.insert(edges.end(),group.begin(),group.end());
 }
 // D+ maps integer to half nodes. D- maps half nodes back.
 static inline float plusD(const float *u,int i,int j){return 1.125f*(u[i+j]-u[i])-(1.f/24)*(u[i+2*j]-u[i-j]);}
 static inline float minusD(const float *u,int i,int j){return 1.125f*(u[i]-u[i-j])-(1.f/24)*(u[i+j]-u[i-2*j]);}
 // Top row uses plane stress and half-volume tangential masses. Vertical
 // derivatives next to z=0 use a two-point closure and its negative transpose.
 template<bool accel=false>void apply(const V &u,V &out){
  const float *X=u.data(),*Y=X+m,*Z=Y+m;
  slices(h-2,[&](int z){
   for(int y=2;y<w-2;y++)for(int i=z*d+y*w+2;i<z*d+(y+1)*w-2;i++){
    float a=minusD(X,i,1),b=minusD(Y,i,w),c=z>1?minusD(Z,i,d):z?Z[i]-Z[i-d]:0;
    P[i]=A[i]*a+B[i]*b+F[i]*c; Q[i]=B[i]*a+A[i]*b+F[i]*c; R[i]=C[i]*c+F[i]*(a+b);
    L[i]=XY[i]*(plusD(X,i,w)+plusD(Y,i,1));
    M[i]=XZ[i]*((z?plusD(X,i,d):X[i+d]-X[i])+plusD(Z,i,1));
    O[i]=YZ[i]*((z?plusD(Y,i,d):Y[i+d]-Y[i])+plusD(Z,i,w));
   }
  });
  slices(h-2,[&](int z){
   for(int y=2;y<w-2;y++)for(int i=z*d+y*w+2;i<z*d+(y+1)*w-2;i++){
    float a,b,c;
    if(z>=3){a=minusD(M.data(),i,d);b=minusD(O.data(),i,d);c=plusD(R.data(),i,d);}
    else{
     auto near=[&](const V &s){return z==0?2*(s[i]-s[i+d]/24):z==1?1.125f*s[i]-s[i-d]-s[i+d]/24:1.125f*(s[i]-s[i-d])-s[i+d]/24;};
     a=near(M);b=near(O);
     c=z==0?R[i+d]-R[i+2*d]/24:z==1?1.125f*R[i+d]-R[i]-R[i+2*d]/24:1.125f*(R[i+d]-R[i])-R[i+2*d]/24;
    }
    float fx=ix[i]*(plusD(P.data(),i,1)+minusD(L.data(),i,w)+a);
    float fy=iy[i]*(plusD(Q.data(),i,w)+minusD(L.data(),i,1)+b);
    float fz=iz[i]*(minusD(M.data(),i,1)+minusD(O.data(),i,w)+c);
    if(accel){out[i]=fx;out[i+m]=fy;out[i+2*m]=fz;}
    else{float t=g[i];out[i]=t*(2*X[i]+fx-t*out[i]);out[i+m]=t*(2*Y[i]+fy-t*out[i+m]);out[i+2*m]=t*(2*Z[i]+fz-t*out[i+2*m]);}
   }
  });
 }
 void steps(V &u,V &prev,int start,int len){
  for(int k=start;k<start+len;k++){
   apply(u,prev);
   if(k<H){double t=k*dt*hz*M_PI,a=t*t;float pulse=(1-2*a)*exp(-a);
    if(abs(pulse)>1.e-10)for(auto [j,v]:src)prev[j]+=v*pulse;}
   for(const auto &edge:edges){
    int i=edge.i,j=i+edge.step;
    prev[i]=u[j]+edge.ax*(prev[j]-u[i]);
    prev[m+i]=u[m+j]+edge.ay*(prev[m+j]-u[m+i]);
    prev[2*m+i]=u[2*m+j]+edge.az*(prev[2*m+j]-u[2*m+i]);
   }
   swap(u,prev);
  }
 }
 int idx(int x,int y,int z)const{return p+x+w*(p+y)+z*d;}
 float uz(const V &u,int i)const{return .5f*(u[2*m+i]+u[2*m+i-d]);}
};
