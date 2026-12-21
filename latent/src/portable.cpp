#include "portable.hpp"
#include <iomanip>
int main(int argc,char **argv) try {
    if(argc!=5)throw runtime_error("Usage: portable prefix derivative center shear");
    string path=argv[1];
    Portable::Coeff w{stod(argv[2]),stod(argv[3]),stod(argv[4])};
    V line(Portable::L),vol(Portable::VOLUME);
    double a=now();
    Portable physics(w);
    double b=now();
    physics.run(line,vol);
    double c=now();
    for(const auto *v:{&line,&vol})
        if(!all_of(v->begin(),v->end(),[](float x){return isfinite(x);}))
            throw runtime_error("nonfinite reduced-grid field");
    ofstream out(path+".line",ios::binary),out2(path+".vol",ios::binary);
    put(out,line);put(out2,vol);
    cout<<setprecision(10)<<b-a<<" "<<c-b<<"\n";
    return 0;
}catch(exception &e){cerr<<e.what()<<'\n';return 1;}
