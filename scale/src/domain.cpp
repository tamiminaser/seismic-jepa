// Direct-solver check with a longer undamped continuation of the same exterior.
#include "output.hpp"
int main(int argc,char** argv){
 if(argc!=3)return 1;
 const int buffer=stoi(argv[1]);
 if(buffer<0||buffer>96)return 1;
 FD a(false,false,buffer,stoi(argv[2])==1);
 reference(a,"audit");
}
