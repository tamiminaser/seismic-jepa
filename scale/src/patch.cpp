// A local 3-D direct-solver test. The 8 m run is a deliberate under-resolution control.
#include "fd.hpp"
int main(){
 FD a(true);
 V u(a.N),prev(a.N);
 ofstream f("patch.bin",ios::binary);
 a.steps(u,prev,-a.H,a.H);
 for(int k=0;k<=60;k++){
  V line;
  for(int x=0;x<48;x++)line.push_back(a.uz(u,a.idx(x*a.r,24*a.r,5*a.r)));
  put(f,line);
  if(k<60)a.steps(u,prev,k*a.block,a.block);
 }
}
