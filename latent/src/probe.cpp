// One offline response per fixed source footprint. Only this calibration
// and the independent reference use the original fine spatial solver.
#include "output.hpp"
int main() try {
    FD a;
    V u(a.N), v(a.N), line(96);
    ofstream receivers("probe-line.f32",ios::binary), volume("probe-vol.f32",ios::binary);
    const double sigma=.08;
    double t=now(), solve=0;
    for(int k=-320;k<1120;k++){
        double begin=now();
        // Same step as FD::steps, replacing only the source-time function.
        a.apply(u,v);
        double q=k*a.dt/sigma;
        float pulse=exp(-.5*q*q);
        if(pulse>1.e-12) for(auto [j,g]:a.src)v[j]+=pulse*g;
        for(const auto &edge:a.edges){
            int i=edge.i,j=i+edge.step;
            v[i]=u[j]+edge.ax*(v[j]-u[i]);
            v[a.m+i]=u[a.m+j]+edge.ay*(v[a.m+j]-u[a.m+i]);
            v[2*a.m+i]=u[2*a.m+j]+edge.az*(v[2*a.m+j]-u[2*a.m+i]);
        }
        swap(u,v);
        solve+=now()-begin;
        if((k+1)>=-192 && (k+1)%8==0){
            for(int j=0;j<96;j++)line[j]=a.uz(u,a.idx(j,48,5));
            put(receivers,line);
            observations(a,u,volume);
        }
    }
    cout<<"probe done "<<solve<<" total "<<(now()-t)<<endl;
    ofstream timing("probe.seconds");timing<<solve<<' '<<(now()-t)<<'\n';
    return 0;
}catch(exception &e){cerr<<e.what()<<endl;return 1;}
