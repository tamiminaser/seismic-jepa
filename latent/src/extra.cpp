// Independent R1 check with two delayed Ricker pulses. Delays are off
// both the FD and the reduced time grids. No calibration data are read here.
#include "output.hpp"
static double ricker(double x) {
    x*=M_PI; return (1-2*x*x)*exp(-x*x);
}
int main() try {
    FD a;
    V u(a.N),v(a.N),line(96);
    ofstream obs("doublet-line.f32",ios::binary),xyz("doublet-volume.f32",ios::binary);
    for(int k=-320;k<800;k++){
        a.apply(u,v);
        double t=k*a.dt;
        float pulse=ricker((t-.037)*1.7)-.55*ricker((t-.217)*1.8);
        if(k<a.H) for(auto [j,g]:a.src)v[j]+=pulse*g;
        for(auto e:a.edges){
            int i=e.i,j=i+e.step;
            v[i]=u[j]+e.ax*(v[j]-u[i]);
            v[a.m+i]=u[a.m+j]+e.ay*(v[a.m+j]-u[a.m+i]);
            v[2*a.m+i]=u[2*a.m+j]+e.az*(v[2*a.m+j]-u[2*a.m+i]);
        }
        swap(u,v);
        if((k+1)%8==0){
            for(int j=0;j<96;j++)line[j]=a.uz(u,a.idx(j,48,5));
            put(obs,line);
            if((k+1)%16==0)observations(a,u,xyz);
        }
    }
    return 0;
}catch(exception &e){cerr<<e.what()<<endl;return 1;}
