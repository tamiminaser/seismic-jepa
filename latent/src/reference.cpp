// Records are written only for the offline development/evaluation stage.
#include "output.hpp"
int main(int argc,char**argv) try{
  bool train=argc==2 && string(argv[1])=="train";
  FD a;
  V u(a.N),v(a.N),line(96);
  ofstream obs("line.f32",ios::binary),xyz("volume.f32",ios::binary),pair;
  if(!train) pair.open("restart.f32",ios::binary);
  // -0.8 s to 2.0 s. First receiver sample at -0.78 s, first volume at -0.76 s.
  for(int k=1;k<=140;k++){
    a.steps(u,v,-a.H+(k-1)*8,8);
    for(int j=0;j<96;j++)line[j]=a.uz(u,a.idx(j,48,5));
    put(obs,line);
    if(k%2==0)observations(a,u,xyz);
    if(!train && k==80){put(pair,u);put(pair,v);}
  }
  return 0;
}catch(exception &e){cerr<<e.what()<<endl;return 1;}
