#pragma once
#include "jepa.hpp"
// Native three-component errors on physical nodes and collocated vertical receiver line.
struct Sums {
 double norm=0,err=0,line=0,miss=0,maxFrame=0,last=0;
 void addFrame(FD &a,const V &u,const V &b){
  double s=0,e=0;
  for(int z=0;z<a.nz;z++)for(int y=0;y<a.n;y++)for(int l=0;l<3;l++){
   int j=a.idx(0,y,z)+l*a.m;
   for(int i=j;i<j+a.n;i++){
    double t=u[i],d=t-b[i];s+=t*t;e+=d*d;
   }
  }
  for(int x=0;x<a.n;x++){
   int k=a.idx(x,48,5); double t=a.uz(u,k),d=t-a.uz(b,k);line+=t*t;miss+=d*d;
  }
  norm+=s;err+=e;last=sqrt(e/s);maxFrame=max(last,maxFrame);
  if(!(isfinite(last)&&isfinite(line)))throw runtime_error("nonfinite forecast");
 }
 void write(ostream &out){out<<sqrt(err/norm)<<" "<<sqrt(miss/line)<<" "<<last<<" "<<maxFrame<<endl;}
};
void predict(FD& a,Predictor &p,string name,const float* weights){
 ifstream in("state.bin",ios::binary),ref("fields.bin",ios::binary);
 ofstream sect(name+".bin",ios::binary),plain(name+"-linear.bin",ios::binary);
 ofstream curve(name+".curve"),stats(name+".score"),cmp(name+"-common.bin",ios::binary);
 V u(a.N),v(a.N),target(a.N),flat(a.N),x(p.n),y(p.n),xt(p.n);
 get(in,u);get(in,v);
 p.paircode(u,v,x,y);
 curve.precision(12);
 Sums lin,detail; double time=0,lat=0,truth=0;
 p.lift(x,u,weights);
 for(int k=1;k<=30;k++){
  double t=now();
  p.lift(y,v,weights?weights+4:nullptr);p.advance(u,v,x,y);
  p.lift(x,u,weights);time+=now()-t;
  // Target is read only for scoring. The recurrence consumes x and y.
  // Both reconstructions here describe the same predicted displacement code.
  get(ref,target);p.decode(x,flat);
  lin.addFrame(a,target,flat);detail.addFrame(a,target,u);
  section(a,u,sect);section(a,flat,plain);
  if(name=="learned")observations(a,u,cmp);
  p.encode(target,xt);truth+=dot(xt,xt);add(xt,x,-1);lat+=dot(xt,xt);
  curve<<k<<" "<<lin.last<<" "<<detail.last<<endl;
  if(k%10==0)cout<<name<<" "<<k<<" "<<time<<" "<<lin.last<<" "<<detail.last<<endl;
 }
 stats.precision(12);
 lin.write(stats);detail.write(stats);
 stats<<sqrt(lat/truth)<<" "<<time<<endl;
}
