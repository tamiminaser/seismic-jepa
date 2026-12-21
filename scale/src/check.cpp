#include "jepa.hpp"
#include <random>
#include <cassert>
int main(int argc,char**argv){
 if(argc!=2)return 1;
 FD a; POD p(argv[1]); V u(a.N),v(a.N),ku(a.N),kv(a.N);
 std::mt19937 rng(918);
 std::normal_distribution<float> sample;
 size_t active=0;
 for(int i=0;i<a.m;i++){
  int x=i%a.w,y=(i/a.w)%a.w,z=i/a.d;
  bool inside=x>=a.p&&x<a.p+a.n&&y>=a.p&&y<a.p+a.n&&z<a.nz;
  if(inside){assert(a.g[i]==1);active++;}
  else assert(a.g[i]<1);
  if(z==0)assert(!a.F[i]&&!a.C[i]);
  if(a.g[i])for(int j=i;j<a.N;j+=a.m){u[j]=sample(rng);v[j]=sample(rng);}
 }
 assert(active==size_t(a.n)*a.n*a.nz);
 a.apply<true>(u,ku);a.apply<true>(v,kv);
 auto massdot=[&](const V&x,const V&y){
  double sum=0;
  for(int i=0;i<a.m;i++)if(a.g[i]){
   sum+=(i<a.d?.5:1.)*(double(x[i])*y[i]/a.ix[i]+double(x[i+a.m])*y[i+a.m]/a.iy[i])
        +double(x[i+2*a.m])*y[i+2*a.m]/a.iz[i];
  }
  return sum;
 };
 double e=massdot(u,ku);
 double rel=abs(massdot(u,kv)-massdot(v,ku))/sqrt(e*massdot(v,kv));
 cout<<"reciprocity "<<rel<<endl;assert(e<0&&rel<2e-6);
 V coeff(p.n),rec(p.n);
 p.encode(u,coeff);p.decode(coeff,v);p.encode(v,rec);add(rec,coeff,-1);
 rel=sqrt(dot(rec,rec)/dot(coeff,coeff));cout<<"POD round trip "<<rel<<endl;assert(rel<2.e-6);
 // Apply the actual 3D operator to a vertical travelling SH mode, away from all edges.
 int m=a.m; fill(u.begin(),u.end(),0);
 for(int i=0;i<m;i++){a.XZ[i]=1; a.ix[i]=.01f;
  u[i]=cos((M_PI/4)*(i/a.d));}
 a.apply<true>(u,ku);
 int j=a.idx(36,36,24);
 double exact=-.04*pow(1.125*sin(M_PI/8)-sin(3*M_PI/8)/24,2);
 cout<<"SH symbol at 8 points "<<ku[j]<<" expected "<<exact<<endl;
 assert(abs(ku[j]-exact)<1.e-7);
}
