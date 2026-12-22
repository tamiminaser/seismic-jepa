#pragma once
#include "fd.hpp"

// Projected VTI update on x/y macro-cells adapted from latent/src/portable.hpp.
// The stored states are compressed face moments at two times and an internal
// horizontal dilatation coordinate. No lift to the fine state in the loop.
// Static geology and source projections are compiled once per input model.
class Latent {
public:
    static constexpr int w=69, h=96, d=w*w, m=d*h, N=3*m, p=10;
    static constexpr int L=140*96, VOLUME=70*39*48*48*3;
    static constexpr double dt=.004;
    using Coeff = array<double,12>;
private:
    struct Edge {int i,step; float ax,ay,az;};
    vector<Edge> edges;
    vector<pair<int,float>> src;
    V A,B,C,F,XY,XZ,YZ,ix,iy,iz,P,Q,R,M,O,S;
    double hz;
    float beta,relaxation;
    V history;
    static int pos(int x,int y,int z) {return x+p+w*(y+p)+z*d;}
    static float vertical(const V &u,int i) {return .5f*(u[i+2*m]+u[i+2*m-d]);}
    static float stagger(const float *u, int i,int t) {
        // Match the first two moments of averaging samples at +/- 16 m
        // using values at +/- 32 and +/- 96 m.
        return (35*(u[i]+u[i-t])-3*(u[i+t]+u[i-2*t]))/64;
    }
    static void sample(const V &u,float *line,float *volume) {
        for(int x=0;x<48;x++){
            int i=pos(x,24,5);
            line[2*x]=vertical(u,i);
            line[2*x+1]=(9*(vertical(u,i)+vertical(u,i+1))-vertical(u,i-1)-vertical(u,i+2))/16;
        }
        if(!volume)return;
        for(int z=2;z<80;z+=2)for(int y=0;y<48;y++)for(int x=0;x<48;x++){
            int i=pos(x,y,z);
            *volume++=stagger(u.data(),i,1);
            *volume++=stagger(u.data()+m,i,w);
            *volume++=vertical(u,i);
        }
    }
    // Horizontal derivatives include dz/dx. Preserve the first moment
    // and use minus-transpose pairs throughout the homogeneous interior.
    inline float plus(const float *u,int i,int j)const{
        return (.5f+3*beta)*(u[i+j]-u[i])-beta*(u[i+2*j]-u[i-j]);
    }
    inline float minus(const float *u,int i,int j)const{return plus(u,i-j,j);}
    static inline float verticalPlus(const float *u,int i) {
        return 1.125f*(u[i+d]-u[i])-(u[i+2*d]-u[i-d])/24;
    }
    void step(const V &u,V &v,int k){
        const float *X=u.data(),*Y=X+m,*Z=Y+m;
        slices(h-2,[&](int z){
            for(int y=2;y<w-2;y++)for(int i=z*d+y*w+2;i<z*d+(y+1)*w-2;i++){
                float a=minus(X,i,1),b=minus(Y,i,w);
                float c=z>1?verticalPlus(Z,i-d):z?Z[i]-Z[i-d]:0;
                // A causal, zero-DC internal mode, shared by the two horizontal stresses.
                const float difference=(a+b)-history[i];
                history[i]+=.16f*difference;
                const float memory=relaxation*A[i]*difference;
                P[i]=A[i]*a+B[i]*b+F[i]*c+memory;
                Q[i]=B[i]*a+A[i]*b+F[i]*c+memory;
                R[i]=C[i]*c+F[i]*(a+b);
                S[i]=XY[i]*(plus(X,i,w)+plus(Y,i,1));
                M[i]=XZ[i]*((z?verticalPlus(X,i):X[i+d]-X[i])+plus(Z,i,1));
                O[i]=YZ[i]*((z?verticalPlus(Y,i):Y[i+d]-Y[i])+plus(Z,i,w));
            }
        });
        slices(h-2,[&](int z){
            for(int y=2;y<w-2;y++)for(int i=z*d+y*w+2;i<z*d+(y+1)*w-2;i++){
                float a,b,c;
                if(z>=3){
                    a=verticalPlus(M.data(),i-d);b=verticalPlus(O.data(),i-d);c=verticalPlus(R.data(),i);
                }else{
                    auto near=[&](const V &s){
                        return z==0?2*(s[i]-s[i+d]/24):z==1?1.125f*s[i]-s[i-d]-s[i+d]/24:1.125f*(s[i]-s[i-d])-s[i+d]/24;
                    };
                    a=near(M);b=near(O);
                    c=z==0?R[i+d]-R[i+2*d]/24:z==1?1.125f*R[i+d]-R[i]-R[i+2*d]/24:1.125f*(R[i+d]-R[i])-R[i+2*d]/24;
                }
                float fx=ix[i]*(plus(P.data(),i,1)+minus(S.data(),i,w)+a);
                float fy=iy[i]*(plus(Q.data(),i,w)+minus(S.data(),i,1)+b);
                float fz=iz[i]*(minus(M.data(),i,1)+minus(O.data(),i,w)+c);
                v[i]=2*X[i]+fx-v[i];v[i+m]=2*Y[i]+fy-v[i+m];v[i+2*m]=2*Z[i]+fz-v[i+2*m];
            }
        });
        if(k<200){
            double t=k*dt*hz*M_PI,a=t*t;
            float pulse=(1-2*a)*exp(-a);
            if(abs(pulse)>1.e-10)for(auto &s:src)v[s.first]+=s.second*pulse;
        }
        for(const auto &e:edges){
            int i=e.i,j=i+e.step;
            v[i]=u[j]+e.ax*(v[j]-u[i]);
            v[i+m]=u[j+m]+e.ay*(v[j+m]-u[i+m]);
            v[i+2*m]=u[j+2*m]+e.az*(v[j+2*m]-u[i+2*m]);
        }
    }
public:
    explicit Latent(Coeff weights={}, const double *moment=nullptr){
        if(!moment)throw runtime_error("missing source mechanism");
        for(auto x:weights)if(!isfinite(x)||abs(x)>1.000001)throw runtime_error("outside trust region");
        beta=.5*(1./24+.008*(.17152527861876354+weights[0]));
        relaxation=.0025f*weights[1];
        history.resize(m);
        ifstream input("case.txt");
        int r,sx,sy,sz;char kind;
        if(!(input>>r>>sx>>sy>>sz>>hz>>kind)||r!=1||(moment ? (hz<1.3||hz>2.35) : (hz<1.6||hz>1.8))||string("xyze").find(kind)==string::npos)
            throw runtime_error("invalid portable shot");
        array<Rock,10> rock;
        for(auto &q:rock){
            double vp,vs,rho,e,de,ga;
            if(!(input>>vp>>vs>>rho>>e>>de>>ga))throw runtime_error("material table");
            double c=vp*vp*rho*1e-9,l=vs*vs*rho*1e-9,a=c*(1+2*e),t=l*(1+2*ga),f=sqrt((c-l)*(c-l+2*de*c))-l;
            double indicator=sqrt(a*1e9/rho)*dt/32*hypot(7./6,sqrt(2.)*(.5+4*beta));
            if(!(rho>0&&l>0&&c>l&&t>0&&(a-t)*c>f*f&&indicator<1))throw runtime_error("invalid stiffness or Courant number");
            q={float(a),float(a-2*t),float(c),float(f),float(t),float(l),float(rho)};
        }
        vector<unsigned char> ids(96*96*80);
        ifstream material("rock.bin",ios::binary);get(material,ids);
        if(*max_element(ids.begin(),ids.end())>=rock.size())throw runtime_error("material ID");
        for(auto *v:{&A,&B,&C,&F,&XY,&XZ,&YZ,&ix,&iy,&iz,&P,&Q,&R,&M,&O,&S})v->resize(m);
        // Centers, filter moments and fine lithology at the three projected faces.
        const double center=.94141430802179293;
        vector<Rock> reduced(m);
        auto fine=[&](int x,int y,int z)->const Rock&{
            return rock[ids[clamp(x,0,95)+96*(clamp(y,0,95)+96*clamp(z,0,79))]];
        };
        for(int z=0,i=0;z<h;z++)for(int y=0;y<w;y++)for(int x=0;x<w;x++,i++){
            auto &u=reduced[i];
            for(int b=-1;b<=1;b++)for(int a=-1;a<=1;a++){
                int j=clamp(2*(x-p)+a,0,95)+96*(clamp(2*(y-p)+b,0,95)+96*min(z,79));
                auto &v=rock[ids[j]];
                float wt=(a?.25:.5)*(b?.25:.5);
                u.a+=wt*v.a;u.b+=wt*v.b;u.c+=wt*v.c;u.f+=wt*v.f;
                u.h+=wt*v.h;u.l+=wt*v.l;u.r+=wt*v.r;
            }
            auto v=fine(2*(x-p),2*(y-p),z);
            auto mix=[&](float avg,float mid,double delta){
                return float(avg+(center+.44*delta)*(mid-avg));
            };
            u.a=mix(u.a,v.a,weights[2]);u.b=mix(u.b,v.b,weights[2]);
            u.c=mix(u.c,v.c,weights[3]);u.f=mix(u.f,v.f,weights[3]);
            u.h=mix(u.h,v.h,weights[4]);u.l=mix(u.l,v.l,weights[5]);
            u.r=mix(u.r,v.r,weights[6]);
            if(!(u.r>0&&u.l>0&&u.h>0&&(u.a+u.b)*u.c>2*u.f*u.f&&u.a>u.b))
                throw runtime_error("nonpositive projected stiffness");
        }
        array<vector<Edge>,10> layers;
        double scale=1e9*dt*dt/(32*32);
        for(int z=0;z<h-2;z++)for(int y=2;y<w-2;y++)for(int x=2;x<w-2;x++){
            int i=x+y*w+z*d;
            auto &t=reduced[i];
            auto shear=[&](int a,int b,bool xy){
                auto s=[&](int pos){return xy?reduced[pos].h:reduced[pos].l;};
                double hm=4./(1/s(i)+1/s(i+a)+1/s(i+b)+1/s(i+a+b));
                double am=.25*(s(i)+s(i+a)+s(i+b)+s(i+a+b));
                return hm+weights[xy?7:8]*(am-hm);
            };
            A[i]=t.a;B[i]=t.b;C[i]=t.c;F[i]=t.f;
            if(!z){A[i]-=t.f*t.f/t.c;B[i]-=t.f*t.f/t.c;C[i]=F[i]=0;}
            XY[i]=shear(1,w,true);XZ[i]=shear(1,d,false);YZ[i]=shear(w,d,false);
            ix[i]=2*scale/(t.r+reduced[i+1].r);
            iy[i]=2*scale/(t.r+reduced[i+w].r);
            iz[i]=2*scale/(t.r+reduced[i+d].r);
            // Subcell inertia at the physical centroid of each wide face.
            const int xx=2*(x-p),yy=2*(y-p);
            auto mass=[&](float v,float density){
                return float((1-weights[9])*v+weights[9]*scale/density);
            };
            ix[i]=mass(ix[i],fine(xx+1,yy,z).r);
            iy[i]=mass(iy[i],fine(xx,yy+1,z).r);
            if(!(ix[i]>0&&iy[i]>0&&XY[i]>0&&XZ[i]>0&&YZ[i]>0))throw runtime_error("invalid projected face");
            // Horizontal shear contrast and time discretization corrections.
            double courant=(t.a*1.e9/t.r)*(dt*dt)/(32*32);
            const float change=1.f+.03f*weights[10]*courant;
            A[i]*=change;B[i]*=change;XY[i]*=change;
            const float sv=1.f+.012f*weights[11];
            XZ[i]*=sv;YZ[i]*=sv;
            int bx=max({0,5-x,x-63}),by=max({0,5-y,y-63}),bz=max(0,z-90);
            if(bx+by+bz){
                int step=(bx?(x<5?1:-1):0)+(by?(y<5?w:-w):0)-(bz?d:0);
                double length=32*sqrt(4.*(bx>0)+4.*(by>0)+(bz>0));
                auto mur=[&](double stiffness){
                    double s=sqrt(1e9*stiffness/t.r)*dt/length;
                    return float((s-1)/(s+1));
                };
                layers.at(bx+by+bz).push_back({i,step,mur(bx?t.a:by?t.h:t.l),mur(by?t.a:bx?t.h:t.l),mur(bz?t.c:t.l)});
            }
            double X=(2*(x-p)-sx)*32,Y=(2*(y-p)-sy)*32,Z=(z-sz)*32;
            if(X*X+Y*Y+Z*Z<500*500){
                for(int j=0;j<3;j++)if(moment||kind=='e'||kind=="xyz"[j]){
                    double a=X+(j==0)*32,b=Y+(j==1)*32,c=Z+(j==2)*16;
                    double u=exp(-.5*(a*a+b*b+c*c)/(72*72));
                    if(moment)u*=moment[j]+(moment[3+3*j]*a+moment[4+3*j]*b+moment[5+3*j]*c)/72;
                    else if(kind=='e')u*=(j==0?a:j==1?b:c)/72;
                    src.emplace_back(i+j*m,u*dt*dt*1e4*(j==0?ix:j==1?iy:iz)[i]/scale*2300);
                }
            }
        }
        for(auto &layer:layers)edges.insert(edges.end(),layer.begin(),layer.end());
    }
    void run(V &line,V &volume){
        if(line.size()!=L || (!volume.empty()&&volume.size()!=VOLUME))
            throw runtime_error("portable output dimensions");
        V u(N),v(N);fill(history.begin(),history.end(),0.f);
        for(int i=0;i<140;i++){
            for(int stepIndex=0;stepIndex<5;stepIndex++){
                step(u,v,-200+i*5+stepIndex);swap(u,v);
            }
            float *frame=!volume.empty()&&i%2?volume.data()+(i/2)*(VOLUME/70):nullptr;
            sample(u,line.data()+96*i,frame);
        }
    }
};
