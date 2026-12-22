// Same staggered FD, source and samples as transfer/src/run.cpp. The driver
// retains physical coordinates under mesh refinement and can continue a shot.
#include "fd.hpp"
#include <iomanip>
using Mechanism = array<double,12>;

void inject(FD &a, const Mechanism &m) {
    a.src.clear();
    double scale = 1e9*a.dt*a.dt/(a.dx*a.dx);
    for(int k=0;k<a.h-2;k++) for(int j=2;j<a.w-2;j++) for(int i=2;i<a.w-2;i++) {
        double X=(i-a.sx)*a.dx,Y=(j-a.sy)*a.dx,Z=(k-a.sz)*a.dx;
        if(X*X+Y*Y+Z*Z>=500*500) continue;
        int t=k*a.d+j*a.w+i;
        for(int l=0;l<3;l++) {
            double x=X+a.dx*.5*(l==0),y=Y+a.dx*.5*(l==1),z=Z+a.dx*.5*(l==2);
            double q=m[l]+(x*m[3+3*l]+y*m[4+3*l]+z*m[5+3*l])/72;
            if(q==0) continue;
            q*=exp(-.5*(x*x+y*y+z*z)/(72*72));
            a.src.emplace_back(t+l*a.m,q*a.dt*a.dt*1e4*(l==0?a.ix:l==1?a.iy:a.iz)[t]/scale*2300);
        }
    }
}

int main(int argc,char** argv) try {
    if(argc!=2) throw runtime_error("expected extended, halfdt or refined");
    string kind=argv[1];
    if(kind!="extended" && kind!="halfdt" && kind!="refined") throw runtime_error("bad mode");
    Mechanism source;
    ifstream file("force.txt");
    for(auto& x:source) if(!(file>>x)||!isfinite(x)) throw runtime_error("force.txt");
    FD a(false,kind=="halfdt");
    if(a.r!=(kind=="refined"?2:1)) throw runtime_error("inconsistent refinement in case.txt");
    inject(a,source);
    int count=kind=="extended"?200:140;
    int stride=a.H/40; // 20 ms in steps, with H steps in 0.8 s
    V u(a.N),v(a.N),line(96),frame(39*48*48*3);
    ofstream traces("check.line",ios::binary),frames("check.vol",ios::binary);
    for(int k=0;k<count;k++) {
        a.steps(u,v,k*stride-a.H,stride);
        for(int j=0;j<96;j++) line[j]=a.uz(u,a.idx(j*a.r,48*a.r,5*a.r));
        put(traces,line);
        if(k%2) {
            int o=0;
            for(int z=2;z<80;z+=2) for(int y=0;y<96;y+=2) for(int x=0;x<96;x+=2) {
                int t=a.idx(x*a.r,y*a.r,z*a.r);
                frame[o++]=.5f*(u[t]+u[t-1]);
                frame[o++]=.5f*(u[t+a.m]+u[t+a.m-a.w]);
                frame[o++]=a.uz(u,t);
            }
            put(frames,frame);
        }
    }
} catch(exception& e) {
    cerr<<e.what()<<endl;
    return 1;
}
