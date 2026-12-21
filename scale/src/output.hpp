#pragma once
#include "fd.hpp"
// Common node-centred samples for the grid study. Native samples for forecast errors.
void observations(FD &a,const V &u,ostream &s){
 V v;v.reserve(3*48*48*39);
 for(int k=2;k<80;k+=2)for(int j=0;j<96;j+=2)for(int i=0;i<96;i+=2){
   int t=a.idx(i*a.r,j*a.r,k*a.r);
   v.push_back(.5f*(u[t]+u[t-1]));v.push_back(.5f*(u[t+a.m]+u[t+a.m-a.w]));v.push_back(a.uz(u,t));
 }
 put(s,v);
}
void section(FD &a,const V &u,ostream &s){
 V v;
 for(int z=1;z<80;z++)for(int x=0;x<96;x++)v.push_back(a.uz(u,a.idx(x*a.r,a.sy-a.p,z*a.r)));
 for(int x=0;x<96;x++)v.push_back(a.uz(u,a.idx(x*a.r,48*a.r,5*a.r)));
 put(s,v);
}
void reference(FD &a,string mode){
 V u(a.N),v(a.N);double t=now();
 ofstream states("state.bin",ios::binary),fields("fields.bin",ios::binary),line("ref.bin",ios::binary),sample("common.bin",ios::binary);
 int start=a.H;
 // Omit early samples only where the source amplitude is negligible.
 a.steps(u,v,-start,2*start);
 double t0=now();
 cout<<"context "<<t0-t<<endl;
 ofstream clocklog("reference.txt");
 for(int k=0;k<=30;k++){
  if(mode=="train"){
   if(k%6<2){put(states,u);put(states,v);}
   if(k==19)break;
  }else{
   if(!k&&a.r==1&&mode=="ref"){put(states,u);put(states,v);}
   if(k&&a.r==1&&mode=="ref")put(fields,u);
   section(a,u,line);observations(a,u,sample);
  }
  if(k<30)a.steps(u,v,start+k*a.block,a.block);
  if(!isfinite(u[a.idx(a.n/2,a.n/2,a.nz/2)]))throw runtime_error("unstable");
 }
 clocklog<<now()-t0<<endl;
 cout<<"done "<<now()-t<<endl;
}
