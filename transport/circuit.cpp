// A passive lattice of learned rotations. No derivative or stress time step.
// Each channel is paired once locally, once across a face, then locally again.
// In particular the readout is absent from this circuit.
#include <array>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <vector>
#include <stdexcept>
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif
using namespace std;
template<class F> void parallel(int n,F f) {
#ifdef __APPLE__
    dispatch_apply_f(n,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),&f,
                 [](void*p,size_t i){(*static_cast<F*>(p))(int(i));});
#else
    #pragma omp parallel for schedule(static)
    for(int i=0;i<n;i++) f(i);
#endif
}
constexpr int P=8,L=48+2*P,D=L*L,H=40+P,N=H*D;
constexpr int X=48,Y=48,Z=39,S=3*X*Y*Z;
constexpr float DX=64;
using V=vector<float>;
struct Media { double a,b,c,f,l,n,r; };
struct Injection {int i;float val;};
struct Couple {
    V sa,ca,sb,cb;
    Couple():sa(N),ca(N,1),sb(N),cb(N,1){}
};
struct Circuit {
    V p[3],q[3],h[3],gain[3],mask;
    Couple pairings[2][3][3];
    V x,y,z; vector<Injection> ports;
    vector<Injection> src;
    int steps;
    double dt,hz;
    double read,tilt;
    static int id(int a,int b,int c){return a+P+(b+P)*L+c*D;}
    Circuit(int ticks, const vector<double>& w):mask(N,1),x(N),y(N),z(N),steps(ticks),dt(.04/ticks) {
        for(auto a:{p,q,h,gain})for(int i=0;i<3;i++)a[i].resize(N);
        array<double,12> force;
        ifstream f("force.txt");
        for(auto &v:force)if(!(f>>v)||!isfinite(v))throw runtime_error("force");
        int r,sx,sy,sz;char t;
        ifstream g("case.txt");
        if(!(g>>r>>sx>>sy>>sz>>hz>>t)||r!=1||hz<1.3||hz>2.35)throw runtime_error("input");
        Media rocks[10];
        for(auto &a:rocks) {
            double vp,vs,rho,e,d,b;
            if(!(g>>vp>>vs>>rho>>e>>d>>b))throw runtime_error("rock");
            double scale=rho/2300,c=vp*vp*scale,u=vs*vs*scale,n=u*(1+2*b),aa=c*(1+2*e);
            a={aa,aa-2*n,c,sqrt((c-u)*(c-u+2*c*d))-u,u,n,scale};
        }
        vector<unsigned char> labels(96*96*80);
        if(!ifstream("rock.bin",ios::binary).read((char*)labels.data(),labels.size())||
          *max_element(labels.begin(),labels.end())>9)throw runtime_error("labels");
        auto rock=[&](int i,int j,int k){return rocks[labels[clamp(i,0,95)+96*clamp(j,0,95)+9216*clamp(k,0,79)]];};
        vector<Media> m(N);
        read=-.046875+.022*w[8];
        tilt=.035*w[9];
        for(int i=0;i<N;i++) {
            int a=i%L,b=i%D/L,c=i/D;
            int u=2*(a-P),v=2*(b-P),d=c*2;
            Media e=rock(u,v,d);
            Media avg={};
            for(int k=-1;k<=1;k++)for(int l=-1;l<=1;l++)for(int j=-1;j<=1;j++){
                auto mat=rock(u+j,v+l,d+k);
                double f=(j?.25:.5)*(l?.25:.5)*(k?.25:.5);
                avg.a+=f*mat.a;avg.b+=f*mat.b;avg.c+=f*mat.c;avg.f+=f*mat.f;
                avg.l+=f*mat.l;avg.n+=f*mat.n;avg.r+=f*mat.r;
            }
            auto mix=[&](double r,double t,int j){return r+(.4+.36*w[j])*(t-r);};
            m[i]={mix(e.a,avg.a,4),mix(e.b,avg.b,4),mix(e.c,avg.c,4),mix(e.f,avg.f,4),
                  mix(e.l,avg.l,5),mix(e.n,avg.n,5),mix(e.r,avg.r,6)};
            // A passive collar outside the sampled volume. No top attenuation.
            double dist=max({0, P-a,a-(P+47),P-b,b-(P+47),c-39})/double(P);
            mask[i]=exp(-dt*(9+8*w[7])*dist*dist);
        }
        constexpr int delta[3]={1,L,D};
        for(int i=0;i<N;i++){
            int k=i/D;
            auto a=m[i];
            double ax=sqrt((a.a+a.b)/2-a.f*a.f/a.c),ay=sqrt((a.a-a.b)/2),az=k?a.f/sqrt(a.c):0;
            double norm=sqrt(ax*ax+ay*ay+az*az);
            x[i]=ax/norm;y[i]=ay/norm;z[i]=az/norm;
            if(i%L==L-1||i%D/L==L-1||k==H-1)continue;
            for(int j=0;j<3;j++){
                double mass=.5*(a.r+m[i+delta[j]].r);
                if(!k&&j!=2)mass*=.5;
                gain[j][i]=1/sqrt(mass);
                double dr[3]={double((i%L-P)*2-sx)*32,double((i%D/L-P)*2-sy)*32,double((2*k-sz)*32)};
                dr[j]+=32;
                double r2=0,f=force[j];
                for(int l=0;l<3;l++){r2+=dr[l]*dr[l]/(72*72);f+=force[3+3*j+l]*dr[l]/72;}
                if(r2<48&&f!=0)src.push_back({j*N+i,float(f*exp(-.5*r2)*1e4*gain[j][i]*
                           (1+tilt*(r2-3))*(!k&&j!=2?.5:1))});
            }
        }
        for(int axis=0;axis<3;axis++)for(int j=0;j<3;j++){
            int col=delta[axis],step=j==axis?-col:col;
            for(int band=0;band<=1;band++){
            auto &g=pairings[band][axis][j];
            for(int i=0;i<N;i++){
                int k=i/D;
                if(i%L==0||i%L>=L-2||i%D/L==0||i%D/L>=L-2||k>=H-2)continue;
                if(!k&&axis==2&&j==2)continue;
                auto a=m[i];
                double strength;
                if(j==axis){
                    strength=axis==2?a.c:(!k?.5*(a.a-a.f*a.f/a.c):a.a);
                }else{
                    auto s=[&](int l){return (axis==2||j==2)?m[l].l:m[l].n;};
                    auto b=delta[j];
                    double hm=4/(1/s(i)+1/s(i+b)+1/s(i+col)+1/s(i+col+b));
                    double am=.25*(s(i)+s(i+b)+s(i+col)+s(i+col+b));
                    strength=hm+(.08+.22*w[12])*(am-hm);
                    if(k==0&&axis!=2&&j!=2)strength*=.5;
                }
                double gate=1+.015*w[j==axis?(axis==2?1:0):(axis==2||j==2?2:3)];
                gate+=.01*w[10]*(sqrt(a.c/a.r)/3200-1);
                if(k<=1)gate+=.015*w[11];
                double s=sqrt(strength)*dt/DX*gain[j][i]*gate;
                if(s>=.998||!isfinite(s))throw runtime_error("angle beyond available range");
                int pos=axis==0?i%L:axis==1?(i%D/L):i/D;
                if (!band && ((pos==(axis==2?H:L)-3)||(pos==1&&axis!=2))) {
                    int point=i+(pos==1?min(step,0):max(step,0));
                    ports.push_back({j*N+point,float(exp(-(1+.25*w[14])*s))});
                }
                // The optional outer band has a learned signed response and a 3x lever arm.
                bool outside=(pos<2||pos>(axis==2?H:L)-4);
                double shape=j==axis?.022+.015*w[13]:.035+.024*w[15];
                if(axis==2 && pos<3)shape=0;
                if(outside)shape=0;
                if(band==1 && !shape)continue;
                s*=band==0?1+3*shape:-shape*gain[j][i-step]/gain[j][i];
                if(!isfinite(s)||abs(s)>=.999)throw runtime_error("band angle too high for this material and time step");
                double angle=(j==axis?-1:1)*.5*asin(s);
                g.sa[i]=sin(angle);g.ca[i]=cos(angle);
            }
            for(int i=0;i<N;i++)if(g.sa[i]!=0){
                int b=band?-step:0,d=band?2*step:step;
                int adj=i+d-b;
                double arg=-g.sa[i]*gain[j][i+d]/(gain[j][i+b]*((adj>=0&&adj<N)?g.ca[adj]:1));
                g.sb[i]=2*arg/(1+arg*arg);
                g.cb[i]=(1-arg*arg)/(1+arg*arg);
            }
        }
    }
    }
    template<int axis,int j,int band> void couple(){
        constexpr int off=(axis==0?1:axis==1?L:D)*(axis==j?-1:1);
        constexpr int jump=band?off*2:off;
        constexpr int shift=band?-off:0;
        auto &g=pairings[band][axis][j];
        float *a=p[j].data(),*b=h[(3-axis-j+3)%3].data();
        if(axis==j)b=hTemp.data();
        parallel(16,[&](int l){
            int lo=max(N*l/16,-shift),hi=min(N*(l+1)/16,N-shift);
            for(int i=lo;i<hi;i++){
                float v;
                if constexpr(axis!=j)v=b[i];
                else if constexpr(axis==2)v=q[2][i];
                else v=x[i]*q[0][i]+(axis==0?y[i]:-y[i])*q[1][i]+z[i]*q[2][i];
                b[i]=g.ca[i]*v-g.sa[i]*a[i+shift];a[i+shift]=g.ca[i]*a[i+shift]+g.sa[i]*v;
            }
        });
        parallel(16,[&](int l){
            int lo=max({N*l/16,-jump,-shift}),hi=min({N*(l+1)/16,N-jump,N-shift});
            for(int i=lo;i<hi;i++){
                float u=a[i+jump],v=b[i];
                b[i]=g.cb[i]*v-g.sb[i]*u;
                a[i+jump]=g.cb[i]*u+g.sb[i]*v;
            }
        });
        parallel(16,[&](int l){
            int lo=max(N*l/16,-shift),hi=min(N*(l+1)/16,N-shift);
            for(int i=lo;i<hi;i++){
                float v=g.ca[i]*b[i]-g.sa[i]*a[i+shift];
                a[i+shift]=g.ca[i]*a[i+shift]+g.sa[i]*b[i];
                if constexpr(axis!=j)b[i]=v;
                else if constexpr(axis==2)q[2][i]=v;
                else {
                    float t=axis==0?y[i]:-y[i];
                    float delta=v-(x[i]*q[0][i]+t*q[1][i]+z[i]*q[2][i]);
                    q[0][i]+=x[i]*delta;q[1][i]+=t*delta;q[2][i]+=z[i]*delta;
                }
            }
        });
    }
    V hTemp=V(N);
    template<int axis,int band> void move(){
        couple<axis,0,band>();couple<axis,1,band>();couple<axis,2,band>();
    }
    void tick(int j,double f){
        auto add=[&](){if(f!=0)for(auto &a:src)p[a.i/N][a.i%N]+=f*a.val;};
        add();
        if(j%2==0){move<0,0>();move<1,0>();move<2,0>();move<0,1>();move<1,1>();move<2,1>();}
        else{move<2,1>();move<1,1>();move<0,1>();move<2,0>();move<1,0>();move<0,0>();}
        add();
        for(auto &a:ports)p[a.i/N][a.i%N]*=a.val;
        parallel(24,[&](int k){
            int j=k/8,b=k%8;
            for(int i=N*b/8;i<N*(b+1)/8;i++){
                p[j][i]*=mask[i];q[j][i]*=mask[i];h[j][i]*=mask[i];
            }
        });
    }
    float sample(int i,int j,int stride)const{
        auto a=[&](int t){return p[j][t]*gain[j][t];};
        if(stride==D&&i<2*D)return .5f*(a(i)+a(i-D));
        return (.5f-read)*(a(i)+a(i-stride))+read*(a(i+stride)+a(i-2*stride));
    }
    double energy()const{
        double val=0;
        for(auto &m:{p,q,h})for(int j=0;j<3;j++)for(float v:m[j])val+=double(v)*v;
        return val;
    }
    void evolve(V&vol,V&line,int n,bool check){
        double peak=0,last=0,increase=0;
        for(int i=0;i<n;i++){
            double t=(i+.5)*dt-.8,theta=t*hz*acos(-1.);
            // Exact time primitive of the Ricker acceleration.
            tick(i,abs(t)<.8?.5*dt*t*exp(-theta*theta):0.);
            if(check&&i%steps==steps-1){
                double e=energy();peak=max(peak,e);
                if(i>=40*steps)increase=max(increase,e-last);
                last=e;
            }
            if(i>=70*steps)continue;
            if((i+1)%(steps/2)==0){
                for(int a=0;a<48;a++){
                    int index=id(a,24,2),t=(i/(steps/2))*96+2*a;
                    auto v=[&](int k){return p[2][k]*gain[2][k];};
                    line[t]=v(index);
                    line[t+1]=(9*(v(index)+v(index+1))-v(index-1)-v(index+2))/16;
                }
            }
            if((i+1)%steps==0){
                parallel(39,[&](int k){
                    int o=(i/steps)*S+k*X*Y*3;
                    for(int b=0;b<Y;b++)for(int a=0;a<X;a++){
                        int t=id(a,b,k+1),idx=o+3*(a+X*b);
                        vol[idx]=sample(t,0,1);vol[idx+1]=sample(t,1,L);vol[idx+2]=sample(t,2,D);
                    }
                });
            }
        }
        if(check)cerr<<"peak "<<peak<<" tail/peak "<<last/peak<<" max rise/peak "<<increase/peak<<endl;
    }
};
int main(int argc,char**argv)try{
    if(argc!=20)throw runtime_error("stem, ticks, check and 16 weights expected");
    int ticks=stoi(argv[2]),check=stoi(argv[3]);
    if(ticks<4||ticks>16||ticks%2)throw runtime_error("ticks");
    vector<double> w;
    for(int i=4;i<argc;i++)w.push_back(stod(argv[i]));
    for(double a:w)if(!isfinite(a)||abs(a)>1)throw runtime_error("weights must lie in [-1,1]");
    V vol(70*S),line(140*96);
    auto t=chrono::steady_clock::now();
    Circuit model(ticks,w);
    double init=chrono::duration<double>(chrono::steady_clock::now()-t).count();
    model.evolve(vol,line,ticks*(check?140:70),check);
    double sec=chrono::duration<double>(chrono::steady_clock::now()-t).count();
    string out=argv[1];
    if(out!="-"){
        for(auto a:{pair<string,V*>{".vol",&vol},{".line",&line}}){
            for(float y:*a.second)if(!isfinite(y))throw runtime_error("nonfinite");
            if(!ofstream(out+a.first,ios::binary).write((char*)a.second->data(),a.second->size()*4))throw runtime_error("write");
        }
    }
    cout<<init<<" "<<sec<<endl;
}catch(const exception&e){cerr<<e.what()<<endl;return 1;}
