#pragma once
#include "output.hpp"
// A padded displacement is [component, z, y, x]. Contract one axis at a time
// against the POD factors. Each column of a factor is a retained line mode.
// No dense three-dimensional projection matrix is materialized.
struct POD{
 static constexpr int a=128,b=96,m=a*a*b,R=48,S=36,q=R*R*S,N=m*3,n=q*3;
 V X,Y,Z,temp,tmp,lat;
 POD(string file):X(a*R),Y(a*R),Z(b*S),temp(3*b*a*R),tmp(3*b*R*R),lat(n){
  ifstream f(file,ios::binary);get(f,X);get(f,Y);get(f,Z);
 }
 static void mul(int l,int o,int k,const float* u,const float* v,float* w,bool t=false,bool r=false){
  cblas_sgemm(CblasRowMajor,t?CblasTrans:CblasNoTrans,r?CblasTrans:CblasNoTrans,l,o,k,1,u,t?l:k,v,r?k:o,0,w,o);
 }
 void encode(const V &u,V &y){
  mul(3*b*a,R,a,u.data(),X.data(),temp.data());
  for(int i=0;i<3*b;i++)mul(R,R,a,Y.data(),temp.data()+i*a*R,tmp.data()+i*R*R,true);
  for(int i=0;i<3;i++)mul(S,R*R,b,Z.data(),tmp.data()+i*b*R*R,y.data()+i*q,true);
 }
 void decode(const V &y,V &u){
  for(int i=0;i<3;i++)mul(b,R*R,S,Z.data(),y.data()+i*q,tmp.data()+i*b*R*R);
  for(int i=0;i<3*b;i++)mul(a,R,R,Y.data(),tmp.data()+i*R*R,temp.data()+i*a*R);
  mul(3*b*a,a,R,temp.data(),X.data(),u.data(),false,true);
 }
 // In-place omitted-space projection Q = I - D E.
 void remove(V &u,V &scratch){
  encode(u,lat);decode(lat,scratch);
  for(int i=0;i<N;i++)u[i]-=scratch[i];
 }
};
void add(V& x,const V& y,float a=1){for(size_t i=0;i<x.size();i++)x[i]+=a*y[i];}
double dot(const V& x,const V& y){
 double r=0;for(size_t i=0;i<x.size();i++)r+=double(x[i])*y[i];return r;
}
struct Predictor: POD{
 FD &a0;
 V acc,buf,tmp2,inv;
 Predictor(FD& f,string file):POD(file),a0(f),acc(N),buf(N),tmp2(N),inv(N){
  if(f.r!=1)throw runtime_error("trained grid required");
  for(int i=0;i<m;i++){
   if(!f.g[i])continue;
   float alpha=.21f;
   inv[i]=alpha/(f.ix[i]*(f.A[i]+f.XY[i]+f.XZ[i]));
   inv[i+m]=alpha/(f.iy[i]*(f.A[i]+f.XY[i]+f.YZ[i]));
   inv[i+2*m]=alpha/(f.iz[i]*(f.C[i]+f.XZ[i]+f.YZ[i]));
  }
  mask_terminal(inv);
 }
 // Three outgoing rows have no physical force update. The undamped
 // stiffness kernel alone would take derivatives across the termination.
 // Mask its row outputs before projection, and exclude these rows from M.
 void mask_terminal(V& x) const{
  for(const auto &e:a0.edges)x[e.i]=x[e.i+m]=x[e.i+2*m]=0.f;
 }
 // Four projected, diagonally scaled elastic relaxation increments.
 // apply<true> returns -K times its input. The two removals implement Q M Q.
 // Only the first iteration reads x, so lift can safely accumulate into x.
 template<class F> void features(const V& x,F emit){
  for(int j=0;j<4;j++){
   a0.apply<true>(j?buf:x,acc);
   mask_terminal(acc);
   remove(acc,tmp2);
   for(int i=0;i<N;i++)acc[i]*=inv[i];
   remove(acc,tmp2);
   if(!j)buf=acc;else add(buf,acc);
   emit(j,buf);
  }
 }
 void lift(const V& x,V& u,const float* theta){
  decode(x,u);
  if(theta)features(u,[&](int j,const V& h){add(u,h,theta[j]);});
 }
 void paircode(V &u,V &v,V &y,V &z){
  encode(u,y);
  for(int i=0;i<N;i++)v[i]=u[i]-v[i];
  encode(v,z);
 }
 // v enters as the backward difference. Convert it to previous displacement,
 // take 16 source-free steps and convert the resulting pair back to coefficients.
 void advance(V &u,V &v,V &y,V &z){
  for(int i=0;i<N;i++)v[i]=u[i]-v[i];
  a0.steps(u,v,a0.H,a0.block);
  paircode(u,v,y,z);
 }
 void train(){
  ifstream in("state.bin",ios::binary);ofstream out("gram.txt");
  out.precision(16);
  V u(N),v(N),x(n),y(n),xt(n),yt(n),c(N),e(N);
  for(int k=0;k<4;k++){
   double start=now();
   get(in,u);get(in,v);paircode(u,v,x,y);
   get(in,u);get(in,v);paircode(u,v,xt,yt);
   // Column zero is the uncorrected prediction minus the encoded target.
   // The other columns are the eight independent responses. This is exact
   // in linear elasticity for the one-block objective with fixed inputs.
   vector<V> X(9,V(n)),Y(9,V(n));
   decode(x,u);decode(y,v);c=u;e=v;
   advance(c,e,X[0],Y[0]);add(X[0],xt,-1);add(Y[0],yt,-1);
   for(int side=0;side<2;side++)features(side?v:u,[&](int j,const V& h){
    int col=1+side*4+j;
    fill(c.begin(),c.end(),0);fill(e.begin(),e.end(),0);(side?e:c)=h;
    advance(c,e,X[col],Y[col]);
   });
   double u2=dot(xt,xt),v2=dot(yt,yt);
   for(int i=0;i<9;i++)for(int j=0;j<9;j++)out<<.5*(dot(X[i],X[j])/u2+dot(Y[i],Y[j])/v2)<<" ";
   out<<endl;
   cout<<"pair "<<k<<" in "<<now()-start<<endl;
  }
 }
};
