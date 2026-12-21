// Run inside a native sector reference directory, passing the POD basis path.
// These short checks do not establish long-time stability or bound reflections.
#include "jepa.hpp"
#include <random>

namespace {
void require(bool ok, const char *message) {
    if (!ok) throw runtime_error(message);
}

struct Material { double vp, vs, rho, eps, delta, gamma; };

// Independent, unpadded inputs for the analytical checks.
struct Model {
    array<Material,10> rocks;
    vector<unsigned char> id;
    int n;
    explicit Model(const FD &a) : id(a.n*a.n*a.nz), n(a.n) {
        ifstream input("case.txt");
        string header;
        getline(input,header);
        for (auto &t: rocks)
            input >> t.vp >> t.vs >> t.rho >> t.eps >> t.delta >> t.gamma;
        require(bool(input),"invalid materials");
        ifstream raw("rock.bin",ios::binary);
        get(raw,id);
    }
    int index(int x,int y,int z) const { return x+n*(y+n*z); }
    const Material &at(int i) const { return rocks.at(id.at(i)); }
};

void check_source(FD &a, const Model &model, V &u, V &v) {
    // One step at the Ricker maximum from rest. Check the Gaussian and its
    // sign on each staggered component using independent face densities.
    a.steps(u,v,0,1);
    const int stride[]={1,model.n,model.n*model.n};
    double peak=0, error=0;
    for (int z=-4;z<=4;++z) for (int y=-4;y<=4;++y) for (int x=-4;x<=4;++x) {
        int X=a.sx-a.p+x, Y=a.sy-a.p+y, Z=a.sz+z;
        int i=model.index(X,Y,Z);
        for (int c=0;c<3;++c) {
            double rho=.5*(model.at(i).rho + model.at(i+stride[c]).rho);
            double r[]={double(x),double(y),double(z)};
            r[c]+=.5;
            const double scale=a.dx/72.;
            double g=exp(-.5*scale*scale*(r[0]*r[0]+r[1]*r[1]+r[2]*r[2]));
            double polarity=a.source=='e' ? r[c]*scale : double(a.source=="xyz"[c]);
            double expected=a.dt*a.dt*2.3e7*g*polarity/rho;
            peak=max(peak,abs(expected));
            double value=u[a.idx(X,Y,Z)+c*a.m];
            require(isfinite(value),"nonfinite source");
            error=max(error,abs(value-expected));
        }
    }
    require(peak>0 && error<peak*1.e-6,"staggered force, sign or density");
    cout<<"source "<<a.source<<" relative peak discrepancy "<<error/peak<<'\n';
}

void check_reciprocity(FD &a, const V &u, const V &v, V &ku, V &kv) {
    // Only the raw spatial operator has this symmetry. The one-way overwrite
    // in steps() is a separate radiation condition, tested independently.
    a.apply<true>(u,ku);
    a.apply<true>(v,kv);
    auto work=[&](const V &x,const V &y) {
        double sum=0;
        for (int i=0;i<a.m;i++) if (a.g[i]) {
            // Half tangential mass at z=0. Vertical displacement is staggered.
            sum+=(i<a.d?.5:1.)*(double(x[i])*y[i]/a.ix[i]
                                  +double(x[i+a.m])*y[i+a.m]/a.iy[i])
                  +double(x[i+2*a.m])*y[i+2*a.m]/a.iz[i];
        }
        return sum;
    };
    double e=work(u,ku), f=work(v,kv);
    require(e<0 && f<0,"sign of raw restoring force");
    double rel=abs(work(u,kv)-work(v,ku))/sqrt(e*f);
    require(rel<2.e-6,"mass-weighted raw stiffness reciprocity");
    cout<<"raw stiffness reciprocity "<<rel<<'\n';
}

void check_edges(FD &a, const Model &model, V &u, V &v, const V &ku, V &old) {
    // The native mesh has two inactive guard cells and three outgoing layers
    // on each lateral face and the base. A diagonal step handles intersections.
    old=v;
    a.steps(u,v,a.H,1);  // u is the new field, v the original displacement.
    vector<unsigned char> seen(a.m,0);
    for (const auto &e: a.edges) {
        require(e.i>=0 && e.i<a.m && !seen[e.i],"invalid or duplicate outgoing node");
        seen[e.i]=1;
    }
    for (const auto &e: a.edges) {
        int j=e.i+e.step;
        require(j>=0 && j<a.m && a.g[j] && !seen[j],"outgoing dependency order");
        seen[e.i]=0;
    }
    size_t count=0;
    double worst=0;
    for (int i=0;i<a.m;i++) {
        int x=i%a.w, y=(i/a.w)%a.w, z=i/a.d;
        bool active=x>=2 && x<a.w-2 && y>=2 && y<a.w-2 && z<a.h-2;
        require(a.g[i]==float(active),"unexpected taper or guard cell");
        if (z==0 && active)
            require(a.C[i]==0 && a.F[i]==0 && a.R[i]==0,"top normal traction");
        if (!active) {
            for (int c=0;c<3;c++) require(u[i+c*a.m]==0,"nonzero guard node");
            continue;
        }
        int sx=int(x<5)-int(x>=a.w-5), sy=int(y<5)-int(y>=a.w-5);
        int sz=-int(z>=a.h-5), axes=abs(sx)+abs(sy)+abs(sz);
        if (!axes) {
            for (int c=0;c<3;c++) {
                int k=i+c*a.m;
                require(abs(u[k]-(2*v[k]+ku[k]-old[k]))<3.e-6,"interior time update");
            }
            continue;
        }
        ++count;
        int offset=sx+a.w*sy+a.d*sz;
        auto &r=model.at(model.index(clamp(x-a.p,0,a.n-1),clamp(y-a.p,0,a.n-1),
                                    min(z,a.nz-1)));
        double ph=r.vp*sqrt(1+2*r.eps), sh=r.vs*sqrt(1+2*r.gamma);
        double speed[]={sx?ph:sy?sh:r.vs,sy?ph:sx?sh:r.vs,sz?r.vp:r.vs};
        for (int c=0;c<3;c++) {
            int k=i+c*a.m, j=k+offset;
            double courant=speed[c]*a.dt/(a.dx*sqrt(double(axes)));
            double expected=v[j]+(courant-1)/(courant+1)*(u[j]-v[k]);
            require(isfinite(u[k]),"nonfinite outgoing step");
            worst=max(worst,abs(u[k]-expected));
        }
    }
    require(count==a.edges.size() && worst<3.e-6,"outgoing faces, edges and corners");
    cout<<"outgoing nodes "<<count<<", maximum one-step discrepancy "<<worst<<'\n';
}

void check_top(FD &a, const Model &model, V &u, V &ku) {
    // Unit horizontal strain plus an infinitesimal rigid rotation about Y.
    // At the top, eliminating normal traction leaves a biaxial plane stress.
    int x=a.n/2, y=a.n/2, center=a.idx(x,y,0);
    fill(u.begin(),u.end(),0);
    for (int z=0;z<=3;z++) for (int j=-4;j<=4;j++) for (int i=-4;i<=4;i++) {
        int node=center+i+j*a.w+z*a.d;
        u[node]=i+.5+z;
        u[node+2*a.m]=-i;
    }
    a.apply<true>(u,ku);
    auto &r=model.at(model.index(x,y,0));
    double c=r.rho*r.vp*r.vp*1.e-9, l=r.rho*r.vs*r.vs*1.e-9;
    double f=sqrt((c-l)*(c-l+2*r.delta*c))-l;
    double p=c*(1+2*r.eps)-f*f/c, q=p-2*l*(1+2*r.gamma);
    require(abs(a.P[center]-p)<1.e-6*p && abs(a.Q[center]-q)<1.e-6*p,
            "surface plane-stress reduction");
    require(a.R[center]==0 && a.M[center]==0 && a.O[center]==0,
            "flat-top stress and rigid rotation");
    cout<<"flat top plane stress and rigid rotation passed\n";
}

void check_symbol(FD &a, const Model &model, V &u, V &ku) {
    // Find a homogeneous VTI subvolume in the real material grid. A four-cell
    // margin covers the composed stencil and staggered material averages.
    int center=-1, material=-1;
    for (int z=7;z<a.nz-4 && center<0;z+=3)
    for (int y=4;y<a.n-4 && center<0;y+=5)
    for (int x=4;x<a.n-4 && center<0;x+=5) {
        int id=model.id[model.index(x,y,z)];
        if (!model.rocks[id].eps) continue;
        bool same=true;
        for (int k=z-4;k<=z+4 && same;k++) for (int j=y-4;j<=y+4 && same;j++)
        for (int i=x-4;i<=x+4;i++) if (model.id[model.index(i,j,k)]!=id) same=false;
        if (same) { center=a.idx(x,y,z); material=id; }
    }
    require(center>=0,"no homogeneous VTI test region");
    auto &r=model.rocks[material];
    double C=r.vp*r.vp, L=r.vs*r.vs, A=C*(1+2*r.eps), H=L*(1+2*r.gamma);
    double coupling=sqrt((C-L)*(C-L+2*r.delta*C));
    // Axis-aligned modes have eight cells per wavelength. The oblique case
    // exercises the off-diagonal terms in the discrete Christoffel matrix.
    double k=M_PI/4, directions[][3]={{k,0,0},{0,k,0},{0,0,k},{.48*k,-.64*k,.6*k}};
    const double amplitude[]={1.,-.7,.85};
    fill(u.begin(),u.end(),0);
    double worst=0;
    for (auto &q:directions) {
        for (int z=-4;z<=4;z++) for (int y=-4;y<=4;y++) for (int x=-4;x<=4;x++)
        for (int c=0;c<3;c++)
            u[center+x+y*a.w+z*a.d+c*a.m]=amplitude[c]*cos(q[0]*x+q[1]*y+q[2]*z+q[c]/2);
        a.apply<true>(u,ku);
        auto symbol=[](double t){return (27*sin(t/2)-sin(3*t/2))/12;};
        double x=symbol(q[0]), y=symbol(q[1]), z=symbol(q[2]);
        double G[3][3]={{A*x*x+H*y*y+L*z*z,(A-H)*x*y,coupling*x*z},
                        {(A-H)*x*y,H*x*x+A*y*y+L*z*z,coupling*y*z},
                        {coupling*x*z,coupling*y*z,L*(x*x+y*y)+C*z*z}};
        for (int c=0;c<3;c++) {
            double expected=0;
            for (int j=0;j<3;j++) expected-=G[c][j]*amplitude[j];
            expected*=pow(a.dt/a.dx,2)*cos(q[c]/2);
            double actual=ku[center+c*a.m];
            require(isfinite(actual),"nonfinite plane-wave response");
            worst=max(worst,abs(actual-expected));
        }
    }
    require(worst<2.e-7,"axial or oblique VTI propagation symbol");
    cout<<"VTI P/S spatial symbol maximum absolute discrepancy "<<worst<<'\n';
}
// Exercise the inference path directly on each training context, independently
// of the eight propagated response columns used in the regression.
void check_loss(FD &a,const char *basis,const char *weights) {
    ifstream states("state.bin",ios::binary),file(weights);
    array<float,8> w;
    for(float &t:w) require(bool(file>>t) && isfinite(t),"missing fitted coefficients");
    Predictor p(a,basis);
    V u(a.N),v(a.N),z(p.n),b(p.n),target(p.n),decoded(a.N),projection(a.N);
    cout.precision(16);
    for(int k=0;k<4;k++){
        get(states,u);get(states,v);
        p.paircode(u,v,z,b);
        p.lift(z,u,w.data());p.lift(b,v,w.data()+4);
        p.advance(u,v,z,b);
        // Fetch the target only once the prediction has been made.
        get(states,u);get(states,v);
        for(int i=0;i<a.N;i++)v[i]=u[i]-v[i];
        for(int field=0;field<2;field++){
            const V &exact=field?v:u;
            V &forecast=field?b:z;
            p.encode(exact,target);
            p.decode(target,projection);
            p.decode(forecast,decoded);
            const double scale=dot(target,target);
            require(isfinite(scale) && scale>0,"zero target norm");
            add(forecast,target,-1);
            add(projection,exact,-1);
            add(decoded,exact,-1);
            cout<<dot(forecast,forecast)/scale<<' '<<dot(projection,projection)/scale
                <<' '<<dot(decoded,decoded)/scale<<' ';
        }
        cout<<'\n';
    }
}
}

int main(int argc,char **argv) try {
    require(argc==2 || (argc==4 && string(argv[1])=="--loss"),"pass the POD basis file or --loss basis weights");
    FD a;
    require(a.r==1 && a.w==POD::a && a.h==POD::b,"use a standard sector directory");
    if(argc==4) {check_loss(a,argv[2],argv[3]); return 0;}
    Model model(a);
    V u(a.N),v(a.N),ku(a.N),kv(a.N);
    check_source(a,model,u,v);
    mt19937 rng(918);
    normal_distribution<float> sample;
    for (int i=0;i<a.N;i++) if (a.g[i%a.m]) { u[i]=sample(rng); v[i]=sample(rng); }
    check_reciprocity(a,u,v,ku,kv);
    POD p(argv[1]);
    V coeff(p.n),rec(p.n);
    p.encode(u,coeff); p.decode(coeff,kv); p.encode(kv,rec); add(rec,coeff,-1);
    double rel=sqrt(dot(rec,rec)/dot(coeff,coeff));
    require(rel<2.e-6,"POD round trip");
    cout<<"POD round trip "<<rel<<'\n';
    check_edges(a,model,u,v,ku,kv);
    check_top(a,model,u,ku);
    check_symbol(a,model,u,ku);
    return 0;
} catch (const exception &e) {
    cerr<<"check failed: "<<e.what()<<'\n';
    return 1;
}
