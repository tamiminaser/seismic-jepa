#include "portable.hpp"
#include <iomanip>

int main() try {
    array<double,12> mechanism;
    ifstream source("force.txt");
    for (double& x:mechanism)
        if (!(source>>x) || !isfinite(x)) throw runtime_error("invalid force.txt");
    V line(Portable::L), volume(Portable::VOLUME);
    const double start=now();
    Portable solver(mechanism);
    solver.run(line,volume);
    const double seconds=now()-start;
    for (auto p:{&line,&volume})
        for (float x:*p) if(!isfinite(x)) throw runtime_error("non-finite displacement");
    ofstream l("coarse.line",ios::binary), v("coarse.vol",ios::binary);
    put(l,line); put(v,volume);
    l.close(); v.close();
    if (!l || !v) throw runtime_error("output write failed");
    cout<<setprecision(12)<<seconds<<endl;
    return 0;
} catch (const exception& e) {
    cerr<<e.what()<<endl;
    return 1;
}
