#include "portable.hpp"
#include "core.hpp"
#include <iomanip>
using Mechanism=array<double,12>;
void solve(FD& a,const Mechanism& m,V& line,V& vol){
    a.src.clear();
    double scale=1e9*a.dt*a.dt/(32*32);
    for(int k=0;k<a.h-2;k++)for(int j=2;j<a.w-2;j++)for(int i=2;i<a.w-2;i++){
        double X=(i-a.sx)*32,Y=(j-a.sy)*32,Z=(k-a.sz)*32;
        if(X*X+Y*Y+Z*Z>=500*500)continue;
        int t=k*a.d+j*a.w+i;
        for(int l=0;l<3;l++){
            double x=X+16*(l==0),y=Y+16*(l==1),z=Z+16*(l==2);
            double q=m[l]+(x*m[3+3*l]+y*m[4+3*l]+z*m[5+3*l])/72;
            if(q==0)continue;
            q*=exp(-.5*(x*x+y*y+z*z)/(72*72));
            a.src.emplace_back(t+l*a.m,q*a.dt*a.dt*1e4*(l==0?a.ix:l==1?a.iy:a.iz)[t]/scale*2300);
        }
    }
    V u(a.N),v(a.N);int o=0;
    for(int k=0;k<140;k++){
        a.steps(u,v,k*8-a.H,8);
        for(int j=0;j<96;j++)line[k*96+j]=a.uz(u,a.idx(j,48,5));
        if(k%2)for(int z=2;z<80;z+=2)for(int y=0;y<96;y+=2)for(int x=0;x<96;x+=2){
            int t=a.idx(x,y,z);
            vol[o++]=.5f*(u[t]+u[t-1]);vol[o++]=.5f*(u[t+a.m]+u[t+a.m-a.w]);vol[o++]=a.uz(u,t);
        }
    }
}
int main(int argc,char**argv)try{
    if(argc<3)throw runtime_error("argument mode, output stem");
    string mode=argv[1],out=argv[2];
    Mechanism source;
    ifstream file("force.txt");for(auto& x:source)if(!(file>>x)||!isfinite(x))throw runtime_error("force.txt");
    V line(Portable::L),vol(Portable::VOLUME);
    double start=now();
    if(mode=="fine"){
        FD a;solve(a,source,line,vol);
    }else if(mode=="base"||mode=="fixed"){
        Portable::Coeff coeff{};
        if(mode=="base"){
            ifstream w("../../../latent/results/portable.txt");
            for(auto& c:coeff)if(!(w>>c))throw runtime_error("base coefficients");
        }
        Portable p(coeff,source.data());p.run(line,vol);
    }else if(mode=="predict"){
        if(argc!=15)throw runtime_error("12 weights required");
        Latent::Coeff coeff;for(int i=0;i<12;i++)coeff[i]=stod(argv[i+3]);
        Latent p(coeff,source.data());p.run(line,vol);
    }else throw runtime_error("unknown method");
    double time=now()-start;
    for(auto *v:{&line,&vol})for(auto x:*v)if(!isfinite(x))throw runtime_error("invalid sample");
    if(out!="-"){
        ofstream l(out+".line",ios::binary),u(out+".vol",ios::binary);
        put(l,line);put(u,vol);
    }
    cout<<setprecision(12)<<time<<endl;
    return 0;
}catch(exception&e){cerr<<e.what()<<endl;return 1;}
