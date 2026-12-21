#include "eval.hpp"
int main(int argc,char**argv){
 try{
  if(argc<2)throw runtime_error("use run.py");
  string mode=argv[1];
  FD a(false,mode=="time");
  if(mode=="train"||mode=="ref"||mode=="time"){reference(a,mode);return 0;}
  if(argc<3)throw runtime_error("basis path missing");
  Predictor p(a,argv[2]);
  if(mode=="gram"){p.train();return 0;}
  float w[8]={1,1,1,1,1,1,1,1};
  if(mode=="learned"){
   if(argc<4)throw runtime_error("weights missing");
   ifstream f(argv[3]);for(auto &x:w)if(!(f>>x))throw runtime_error("invalid weights");
  }else if(mode!="fixed"&&mode!="zero")throw runtime_error("unknown mode");
  predict(a,p,mode,mode=="zero"?nullptr:w);
 }catch(const exception& e){cerr<<e.what()<<endl;return 1;}
}
