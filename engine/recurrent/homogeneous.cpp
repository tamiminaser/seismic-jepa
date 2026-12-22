// Homogeneous specialization of scale/src/fd.hpp. Keep setup, source,
// traction-free surface and absorbing edges identical to the matching reference grid.
#include "fd.hpp"
#include <iomanip>

struct Uniform : FD {
    Uniform() : FD() {
        if(r>2) throw runtime_error("uniform benchmark expects 32 or 16 m resolution");
        // A single material index suffices. Retain the reference setup cost.
        vector<unsigned char> ids(n*n*nz);
        ifstream is("rock.bin",ios::binary);
        get(is,ids);
        if(!all_of(ids.begin(),ids.end(),[&](unsigned char j){return j==ids[0];}))
            throw runtime_error("uniform benchmark requires one rock");
    }
    void advance(const V &u, V &out) {
        const float *X=u.data(), *Y=X+m, *Z=Y+m;
        float *p0=P.data(), *q0=Q.data(), *r0=R.data(), *l0=L.data(), *m0=M.data(), *o0=O.data();
        const int j=w, k=d, size=m, depth=h;
        const int ref=idx(0,0,1);
        const float shear=XY[ref], vert=XZ[ref], inv=ix[ref];
        slices(depth-2,[&](int z) {
            const int t=z*k+2*j+2;
            const float a0=A[t], b0=B[t], c0=C[t], f0=F[t];
            float *__restrict pp=p0, *__restrict qq=q0, *__restrict rr=r0;
            float *__restrict ll=l0, *__restrict mm=m0, *__restrict oo=o0;
            for(int y=2;y<j-2;++y) {
                #ifdef __clang__
                #pragma clang loop vectorize(enable)
                #else
                #pragma omp simd
                #endif
                for(int i=z*k+y*j+2;i<z*k+(y+1)*j-2;++i) {
                    float a=minusD(X,i,1),b=minusD(Y,i,j);
                    float c=z>1?minusD(Z,i,k):z?Z[i]-Z[i-k]:0;
                    pp[i]=a0*a+b0*b+f0*c;
                    qq[i]=b0*a+a0*b+f0*c;
                    rr[i]=c0*c+f0*(a+b);
                    ll[i]=shear*(plusD(X,i,j)+plusD(Y,i,1));
                    mm[i]=vert*((z?plusD(X,i,k):X[i+k]-X[i])+plusD(Z,i,1));
                    oo[i]=vert*((z?plusD(Y,i,k):Y[i+k]-Y[i])+plusD(Z,i,j));
                }
            }
        });
        // The ghost layers on each absorbing face are overwritten
        // by the outgoing recurrence. Skip their discarded acceleration.
        const int lo=4*r+1, hi=5*r;
        slices(depth-hi,[&](int z) {
            update(z,j,k,lo,hi,inv,X,Y,Z,p0,q0,r0,l0,m0,o0,
                   out.data(),out.data()+size,out.data()+2*size);
        });
    }
    static __attribute__((noinline)) void update(
            int z,int j,int k,int lo,int hi,float inv,
            const float *X,const float *Y,const float *Z,
            const float *p0,const float *q0,const float *r0,
            const float *l0,const float *m0,const float *o0,
            float *__restrict vx,float *__restrict vy,float *__restrict vz) {
            for(int y=lo;y<j-hi;++y) {
                #ifdef __clang__
                #pragma clang loop vectorize(enable)
                #else
                #pragma omp simd
                #endif
                for(int i=z*k+y*j+lo;i<z*k+(y+1)*j-hi;++i) {
                    float a,b,c;
                    if(z>=3) {
                        a=minusD(m0,i,k); b=minusD(o0,i,k); c=plusD(r0,i,k);
                    } else {
                        auto near=[&](const float *s) {
                            return z==0?2*(s[i]-s[i+k]/24):
                                   z==1?1.125f*s[i]-s[i-k]-s[i+k]/24:
                                   1.125f*(s[i]-s[i-k])-s[i+k]/24;
                        };
                        a=near(m0); b=near(o0);
                        c=z==0?r0[i+k]-r0[i+2*k]/24:
                          z==1?1.125f*r0[i+k]-r0[i]-r0[i+2*k]/24:
                          1.125f*(r0[i+k]-r0[i])-r0[i+2*k]/24;
                    }
                    float fx=inv*(plusD(p0,i,1)+minusD(l0,i,j)+a);
                    float fy=inv*(plusD(q0,i,j)+minusD(l0,i,1)+b);
                    float fz=inv*(minusD(m0,i,1)+minusD(o0,i,j)+c);
                    vx[i]=2*X[i]+fx-vx[i];
                    vy[i]=2*Y[i]+fy-vy[i];
                    vz[i]=2*Z[i]+fz-vz[i];
                }
            }
    }
 void steps(V &u,V &prev,int start,int len){
  for(int k=start;k<start+len;k++){
   advance(u,prev);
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
};
using Mechanism=array<double,12>;
void solve(Uniform& a,const Mechanism& m,V& line,V& vol){
    a.src.clear();
    double scale=1e9*a.dt*a.dt/(a.dx*a.dx);
    for(int k=0;k<a.h-2;k++)for(int j=2;j<a.w-2;j++)for(int i=2;i<a.w-2;i++){
        double X=(i-a.sx)*a.dx,Y=(j-a.sy)*a.dx,Z=(k-a.sz)*a.dx;
        if(X*X+Y*Y+Z*Z>=500*500)continue;
        int t=k*a.d+j*a.w+i;
        for(int l=0;l<3;l++){
            double x=X+a.dx*.5*(l==0),y=Y+a.dx*.5*(l==1),z=Z+a.dx*.5*(l==2);
            double q=m[l]+(x*m[3+3*l]+y*m[4+3*l]+z*m[5+3*l])/72;
            if(q==0)continue;
            q*=exp(-.5*(x*x+y*y+z*z)/(72*72));
            a.src.emplace_back(t+l*a.m,q*a.dt*a.dt*1e4*(l==0?a.ix:l==1?a.iy:a.iz)[t]/scale*2300);
        }
    }
    V u(a.N),v(a.N);int o=0;
    for(int k=0;k<140;k++){
        a.steps(u,v,k*8*a.r-a.H,8*a.r);
        for(int j=0;j<96;j++)line[k*96+j]=a.uz(u,a.idx(j*a.r,48*a.r,5*a.r));
        if(k%2)for(int z=2;z<80;z+=2)for(int y=0;y<96;y+=2)for(int x=0;x<96;x+=2){
            int t=a.idx(x*a.r,y*a.r,z*a.r);
            vol[o++]=.5f*(u[t]+u[t-1]);vol[o++]=.5f*(u[t+a.m]+u[t+a.m-a.w]);vol[o++]=a.uz(u,t);
        }
    }
}
int main(int argc,char**argv)try{
    if(argc<2)throw runtime_error("expected fine + output stem, or refined");
    string mode=argv[1],out=argc>2?argv[2]:"check";
    Mechanism source;
    ifstream file("force.txt");for(auto& x:source)if(!(file>>x)||!isfinite(x))throw runtime_error("force.txt");
    V line(140*96),vol(70*39*48*48*3);
    double start=now();
    Uniform a;
    if(!(mode=="fine" && a.r==1 && argc==3) && !(mode=="refined" && a.r==2 && argc==2))
        throw runtime_error("expect fine + stem at 32 m, or refined at 16 m");
    solve(a,source,line,vol);
    double time=now()-start;
    for(auto *v:{&line,&vol})for(auto x:*v)if(!isfinite(x))throw runtime_error("invalid sample");
    if(out!="-"){
        ofstream l(out+".line",ios::binary),u(out+".vol",ios::binary);
        put(l,line);put(u,vol);
    }
    cout<<setprecision(12)<<time<<endl;
    return 0;
}catch(exception&e){cerr<<e.what()<<endl;return 1;}
