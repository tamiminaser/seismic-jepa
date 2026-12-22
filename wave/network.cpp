// Standalone fused recurrent network. Only model weights, material IDs,
// VTI table and forcing are read. No PDE library or trajectory is linked.
#include <algorithm>
#include <array>
#include <vector>
#include <fstream>
#include <iostream>
#include <cmath>
#include <chrono>
#include <string>
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif
using namespace std;
using Vec=vector<float>;
template<class F> void parallel(int n, F f){
#ifdef __APPLE__
    dispatch_apply_f(n,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),&f,
                   [](void*p,size_t i){(*static_cast<F*>(p))(int(i));});
#else
    #pragma omp parallel for schedule(static)
    for(int i=0;i<n;i++) f(i);
#endif
}
constexpr int W=73,H=96,P=12,D=W*W,N=D*H;
constexpr double dt=.004;
constexpr int L=140*96,V=70*39*48*48*3;
struct Port{int i,j;float x,y,z;};
struct Atom{int i;float value;};
struct Gate{float a,b,c,f,g,u,r;};
struct Kernel{
    float a,b,c;
    template<int s> inline float operator()(const float*x,int i) const {
        return a*(x[i+s]-x[i])+b*(x[i+2*s]-x[i-s])+c*(x[i+3*s]-x[i-2*s]);
    }
};
struct Graph{
    // Two frames of vector codes, recurrent common and differential modes,
    // six transient edge groups, ten material gates.
    Vec u,v,c0,c1,q0,q1,q2,q3,q4,q5,ga,gb,gc,gf,gd,ge,gg,mx,my,mz;
    vector<Port> exterior;
    vector<Atom> drive;
    Kernel n,s;
    float lambda,eta,xi,read,readz;
    double hz;
    static int id(int x,int y,int z){return x+P+W*(y+P)+D*z;}
    Graph(const vector<double>&w){
        n={float(w[0]),float(w[1]),float(w[2])};
        s={float(w[3]),float(w[4]),float(w[5])};
        lambda=w[6];eta=w[7];xi=w[8];read=w[9];readz=w[10];
        if(!(lambda>0 && lambda<1))throw runtime_error("invalid pole");
        for(Vec*a:{&u,&v})a->resize(3*N);
        for(Vec*a:{&c0,&c1,&q0,&q1,&q2,&q3,&q4,&q5,&ga,&gb,&gc,&gf,&gd,&ge,&gg,&mx,&my,&mz})a->resize(N);
        array<double,12> src;
        ifstream f("force.txt");
        for(auto&x:src)if(!(f>>x)||!isfinite(x))throw runtime_error("bad mechanism");
        ifstream in("case.txt");
        int r,ox,oy,oz;char tag;
        if(!(in>>r>>ox>>oy>>oz>>hz>>tag)||r!=1||!(hz>=1.3&&hz<=2.35))throw runtime_error("bad source");
        Gate rocks[10];
        for(auto&t:rocks){
            double vp,vs,rho,eps,del,gamma;
            if(!(in>>vp>>vs>>rho>>eps>>del>>gamma))throw runtime_error("bad medium");
            double scale=1e-9*rho;
            double c=scale*vp*vp,u=scale*vs*vs,a=c*(1+2*eps),g=u*(1+2*gamma);
            t={float(a),float(a-2*g),float(c),float(sqrt((c-u)*(c-u+2*c*del))-u),float(g),float(u),float(rho)};
        }
        vector<unsigned char> labels(96*96*80);
        if(!ifstream("rock.bin",ios::binary).read((char*)labels.data(),labels.size())||
          *max_element(labels.begin(),labels.end())>=10)throw runtime_error("bad lithology");
        auto at=[&](int x,int y,int z){
            return rocks[labels[clamp(x,0,95)+96*clamp(y,0,95)+9216*min(79,z)]];
        };
        // Nonlinear local patch embedding. A contrast-dependent harmonic
        // branch and a low-pass branch, preserving constant materials.
        vector<Gate> m(N);
        for(int i=0;i<N;i++){
            int x=2*(i%W-P),y=2*(i%D/W-P),z=i/D;
            auto a=at(x,y,z);
            Gate avg={};double contrast=0;
            for(int b=-1;b<=1;b++)for(int j=-1;j<=1;j++){
                Gate g=at(x+j,y+b,z);float h=(b?.25:.5)*(j?.25:.5);
                avg.a+=g.a*h;avg.b+=g.b*h;avg.c+=g.c*h;avg.f+=g.f*h;
                avg.g+=g.g*h;avg.u+=g.u*h;avg.r+=g.r*h;
                contrast+=h*abs(g.a-a.a)/(g.a+a.a);
            }
            auto mix=[&](float u,float v,int k){
                return float(u+(v-u)*clamp(w[k]+w[16]*contrast,0.,1.));};
            m[i]={mix(a.a,avg.a,11),mix(a.b,avg.b,11),mix(a.c,avg.c,12),mix(a.f,avg.f,12),
                  mix(a.g,avg.g,13),mix(a.u,avg.u,14),mix(a.r,avg.r,15)};
        }
        vector<Port> ports[16];
        constexpr double scale=1e9*dt*dt/(32*32);
        for(int z=0;z<H-2;z++)for(int y=2;y<W-2;y++)for(int x=2;x<W-2;x++){
            int i=z*D+y*W+x,X=2*(x-P),Y=2*(y-P);
            auto a=m[i];
            auto pool=[&](int j,int k,bool xy,double weight){
                auto get=[&](int t){return xy?m[t].g:m[t].u;};
                double b=get(i),c=get(i+j),d=get(i+k),e=get(i+j+k);
                double h=4/(1/b+1/c+1/d+1/e);
                return h+weight*(.25*(b+c+d+e)-h);
            };
            // Gate the sum, difference, vertical and three transverse modes.
            double var=dt*dt*1.e9*a.a/(1024*a.r);
            ga[i]=(.5*(a.a+a.b)-(z?0:a.f*a.f/a.c))*(1+w[17]*var);
            gb[i]=.5*(a.a-a.b)*(1+w[18]*var);
            gc[i]=z?a.c:0;gf[i]=z?a.f:0;
            gd[i]=pool(1,W,true,w[19])*(1+w[18]*var);
            ge[i]=pool(1,D,false,w[20])*(1+w[21]);
            gg[i]=pool(W,D,false,w[20])*(1+w[21]);
            auto mass=[&](int j,double mid){return scale*((1-w[22])*2/(a.r+m[i+j].r)+w[22]/mid);};
            mx[i]=mass(1,at(X+1,Y,z).r);my[i]=mass(W,at(X,Y+1,z).r);
            mz[i]=2*scale/(a.r+m[i+D].r);
            // Characteristic termination on the five padded sides.
            int bx=max({0,7-x,x-65}),by=max({0,7-y,y-65}),bz=max(0,z-90);
            if(bx+by+bz){
                int j=i+(bx?(x<7?1:-1):0)+(by?(y<7?W:-W):0)-(bz?D:0);
                double dist=32*sqrt(4.*(bx>0)+4.*(by>0)+(bz>0));
                auto port=[&](double g){double t=sqrt(1e9*g/a.r)*dt/dist;return float((t-1)/(t+1));};
                ports[bx+by+bz].push_back({i,j,port(bx?a.a:by?a.g:a.u),
                    port(by?a.a:bx?a.g:a.u),port(bz?a.c:a.u)});
            }
            double px=(X-ox)*32,py=(Y-oy)*32,pz=(z-oz)*32;
            if(px*px+py*py+pz*pz<250000)for(int j=0;j<3;j++){
                double dx=px+32*(j==0),dy=py+32*(j==1),dz=pz+16*(j==2);
                double amp=src[j]+(dx*src[3+3*j]+dy*src[4+3*j]+dz*src[5+3*j])/72;
                double t=(dx*dx+dy*dy)/(72*72);
                double a0=exp(-.5*(t+dz*dz/(72*72)))*amp*(1+w[23]*(t-2));
                if(a0)drive.push_back({i+j*N,float(a0*dt*dt*1e4*2300*(j==0?mx:j==1?my:mz)[i]/scale)});
            }
        }
        for(auto&p:ports)exterior.insert(exterior.end(),p.begin(),p.end());
    }
    // Depth is uncompressed. Fixed energy-paired vertical connections.
    inline static float depth(const float*p,int i){
        return 1.125f*(p[i+D]-p[i])-(p[i+2*D]-p[i-D])/24;
    }
    void tick(double injection){
        const float *x=u.data(),*y=x+N,*z=y+N;
        parallel(H-2,[&](int k){
            for(int j=4;j<W-4;j++)for(int i=k*D+j*W+4;i<k*D+(j+1)*W-4;i++){
                float a=n.operator()<1>(x,i-1),b=n.operator()<W>(y,i-W);
                float h=a+b,g=a-b,o=k>=2?depth(z,i-D):k?z[i]-z[i-D]:0;
                float h0=h-c0[i],h1=g-c1[i];
                c0[i]+=lambda*h0;c1[i]+=lambda*h1;
                float sum=ga[i]*(h+eta*h0)+gf[i]*o;
                float dif=gb[i]*(g+xi*h1);
                q0[i]=sum+dif;q1[i]=sum-dif;q2[i]=gc[i]*o+gf[i]*h;
                q3[i]=gd[i]*(s.operator()<W>(x,i)+s.operator()<1>(y,i));
                q4[i]=ge[i]*((k?depth(x,i):x[i+D]-x[i])+s.operator()<1>(z,i));
                q5[i]=gg[i]*((k?depth(y,i):y[i+D]-y[i])+s.operator()<W>(z,i));
            }
        });
        parallel(H-2,[&](int k){
            for(int j=3;j<W-3;j++)for(int i=k*D+j*W+3;i<k*D+(j+1)*W-3;i++){
                float a,b,c;
                if(k>=3){
                    a=depth(q4.data(),i-D);b=depth(q5.data(),i-D);c=depth(q2.data(),i);
                }else{
                    auto top=[&](const Vec&p){return k==0?2*(p[i]-p[i+D]/24):k==1?
                        1.125f*p[i]-p[i-D]-p[i+D]/24:1.125f*(p[i]-p[i-D])-p[i+D]/24;};
                    a=top(q4);b=top(q5);
                    c=k==0?q2[i+D]-q2[i+2*D]/24:k==1?1.125f*q2[i+D]-q2[i]-q2[i+2*D]/24:
                      1.125f*(q2[i+D]-q2[i])-q2[i+2*D]/24;
                }
                v[i]=2*x[i]-v[i]+mx[i]*(n.operator()<1>(q0.data(),i)+s.operator()<W>(q3.data(),i-W)+a);
                v[i+N]=2*y[i]-v[i+N]+my[i]*(n.operator()<W>(q1.data(),i)+s.operator()<1>(q3.data(),i-1)+b);
                v[i+2*N]=2*z[i]-v[i+2*N]+mz[i]*(s.operator()<1>(q4.data(),i-1)+s.operator()<W>(q5.data(),i-W)+c);
            }
        });
        if(injection)for(auto e:drive)v[e.i]+=e.value*injection;
        for(auto p:exterior){
            int i=p.i,j=p.j;
            v[i]=u[j]+p.x*(v[j]-u[i]);
            v[i+N]=u[j+N]+p.y*(v[j+N]-u[i+N]);
            v[i+2*N]=u[j+2*N]+p.z*(v[j+2*N]-u[i+2*N]);
        }
        swap(u,v);
    }
};
// Integrate the latent increments only at requested output locations.
// No decoder values participate in any tick. A leaky differentiator
// on the drive avoids drift from float32 cancellation at very low frequency.
int main(int argc,char**argv)try{
    if(argc!=27)throw runtime_error("output stem, step count and 24 weights required");
    int count=stoi(argv[2]);if(count<700||count>3500) throw runtime_error("bad duration");
    vector<double> w;
    for(int i=3;i<argc;i++){
        double a=stod(argv[i]);if(!isfinite(a))throw runtime_error("nonfinite weight");w.push_back(a);
    }
    Vec vol(V),line(L),out(39*48*48*3),trace(96);
    auto start=chrono::steady_clock::now();
    Graph g(w);
    constexpr float alpha=.93f;
    auto pulse=[&](int i){
        double p=(i-200)*dt*g.hz*3.141592653589793;
        return i<400?(1-2*p*p)*exp(-p*p):0.;
    };
    double peak=0,endpeak=0;
    for(int j=0;j<count;j++){
        g.tick(pulse(j)-alpha*pulse(j-1));
        auto vert=[&](int i){
            return (.5f-g.readz)*(g.u[i+2*N]+g.u[i-D+2*N])+g.readz*(g.u[i+D+2*N]+g.u[i-2*D+2*N]);};
        auto xout=[&](int i,int h){
            return (.5f-g.read)*(g.u[i]+g.u[i-h])+g.read*(g.u[i+h]+g.u[i-2*h]);};
        for(int x=0;x<48;x++){
            int i=Graph::id(x,24,5);
            trace[2*x]=alpha*trace[2*x]+vert(i);
            trace[2*x+1]=alpha*trace[2*x+1]+(9*(vert(i)+vert(i+1))-vert(i-1)-vert(i+2))/16;
        }
        if(j<700&&(j+1)%5==0)copy(trace.begin(),trace.end(),line.begin()+j/5*96);
        if(j<700){
            parallel(39,[&](int k){
                int offset=k*48*48*3;
                for(int y=0;y<48;y++)for(int x=0;x<48;x++){
                    int i=Graph::id(x,y,2+2*k),t=offset+3*(48*y+x);
                    out[t]=alpha*out[t]+xout(i,1);
                    out[t+1]=alpha*out[t+1]+xout(i+N,W);
                    out[t+2]=alpha*out[t+2]+vert(i);
                }
            });
            if((j+1)%10==0)copy(out.begin(),out.end(),vol.begin()+j/10*out.size());
        }
        if(count>700 && ((j+1)%50==0||j+1==count)){
            double e=0;for(float a:g.u)e+=double(a)*a;
            if(!isfinite(e))throw runtime_error("diverged");
            if(j<700)peak=max(peak,e);
            else endpeak=max(endpeak,e);
        }
    }
    double t=chrono::duration<double>(chrono::steady_clock::now()-start).count();
    string stem=argv[1];
    for(const auto&r:{pair<const char*,Vec*>{".vol",&vol},{".line",&line}}){
        for(float a:*r.second)if(!isfinite(a))throw runtime_error("nonfinite prediction");
        if(stem!="-"&&!ofstream(stem+r.first,ios::binary).write((char*)r.second->data(),r.second->size()*4))
            throw runtime_error("cannot save");
    }
    cout<<t<<" "<<(peak?sqrt(endpeak/peak):0)<<endl;
}catch(const exception&e){cerr<<e.what()<<endl;return 1;}
