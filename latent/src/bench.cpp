// Whole shots with identical 96-station and 3-C volume output. No writing
// or error accumulation in the timed region. Native X,Y,Z stagger is retained.
#include "jepa.hpp"
#include "portable.hpp"
#include <iomanip>
#include <memory>
using A3=array<double,3>;
const string root="../../../";
static void sample(FD &a,const V &u,int step,V &line,V &vol){
    for(int j=0;j<96;j++)line[(step-1)*96+j]=a.uz(u,a.idx(j,48,5));
    if(step%2 || vol.empty())return;
    int o=(step/2-1)*Portable::VOLUME/70;
    for(int k=2;k<80;k+=2)for(int j=0;j<96;j+=2)for(int i=0;i<96;i+=2){
        int t=a.idx(i,j,k);
        vol[o++]=.5f*(u[t]+u[t-1]);
        vol[o++]=.5f*(u[t+a.m]+u[t+a.m-a.w]);
        vol[o++]=a.uz(u,t);
    }
}
static double simulate(string method,const A3 &fitted,V &line,V &vol){
    double t=now();
    if(method=="portable" || method=="base"){
        Portable p(method=="portable"?fitted:A3{});
        p.run(line,vol);
    }else{
        FD a;
        V u(a.N),v(a.N);
        bool old=method=="hybrid";
        for(int i=1;i<=(old?80:140);i++){
            a.steps(u,v,(i-1)*8-a.H,8);
            sample(a,u,i,line,vol);
        }
        if(old){
            Predictor p(a,root+"scale/results/basis.bin");
            float w[8];ifstream file(root+"scale/results/weights.txt");
            for(auto &x:w)if(!(file>>x))throw runtime_error("weights");
            V x(p.n),y(p.n);
            p.paircode(u,v,x,y);
            p.lift(x,u,w);
            for(int i=82;i<=140;i+=2){
                p.lift(y,v,w+4);
                for(int j=0;j<a.N;j++)v[j]=u[j]-v[j];
                // Same sixteen substeps as Predictor::advance. Read step
                // eight without feeding the observation into the predictor.
                a.steps(u,v,a.H,8);sample(a,u,i-1,line,vol);
                a.steps(u,v,a.H+8,8);p.paircode(u,v,x,y);
                p.lift(x,u,w);sample(a,u,i,line,vol);
            }
        }
    }
    return now()-t;
}
static void match(const string &path,const V &x){
    V y(x.size());ifstream fin(path,ios::binary);get(fin,y);
    if(y!=x)throw runtime_error("benchmark mismatch "+path);
}
int main() try{
    A3 fitted;
    ifstream f(root+"latent/results/portable.txt");
    for(auto &c:fitted)if(!(f>>c))throw runtime_error("missing fitted reduced weights");
    cout<<setprecision(12);
    string order[]={"fd","portable","hybrid","base"};
    V line(Portable::L),vol(Portable::VOLUME);
    // Rotate the three main methods, also time the untrained coarse control.
    {FD a;V u(a.N),v(a.N);a.steps(u,v,0,16);}
    for(int rep=0;rep<3;rep++)for(int j=0;j<4;j++){
        const string &key=order[j<3?(j+rep)%3:3];
        double elapsed=simulate(key,fitted,line,vol);
        if(key!="hybrid"){
            string p=key=="base"?"portable-base":"portable-fitted";
            match(key=="fd"?"line.f32":p+".line",line);
            match(key=="fd"?"volume.f32":p+".vol",vol);
        }else if(rep==0){
            ofstream q("hybrid.line",ios::binary),r("hybrid.vol",ios::binary);
            put(q,line);put(r,vol);
        }else{match("hybrid.line",line);match("hybrid.vol",vol);}
        cout<<rep<<' '<<key<<' '<<elapsed<<endl;
    }
    return 0;
}catch(exception&e){cerr<<e.what()<<endl;return 1;}
