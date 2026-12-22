// Offline training bank. Reuse the optimized homogeneous 32 m FD kernel.
#define main baseline_main
#include "../recurrent/homogeneous.cpp"
#undef main
int main() try {
    Mechanism m;
    ifstream file("force.txt");
    for(auto& x:m) if(!(file>>x)) throw runtime_error("force");
    Uniform a;
    a.src.clear();
    for(int k=0;k<a.h-2;k++)for(int j=2;j<a.w-2;j++)for(int i=2;i<a.w-2;i++){
        double X=(i-a.sx)*32,Y=(j-a.sy)*32,Z=(k-a.sz)*32;
        if(X*X+Y*Y+Z*Z>=500*500)continue;
        int t=k*a.d+j*a.w+i;
        for(int l=0;l<3;l++){
            double x=X+16*(l==0),y=Y+16*(l==1),z=Z+16*(l==2);
            double q=m[l]*exp(-.5*(x*x+y*y+z*z)/(72*72));
            a.src.emplace_back(t+l*a.m,q*a.dt*a.dt*1e4);
        }
    }
    V u(a.N),v(a.N),frame(39*56*56*3),gather(4*96);
    ofstream vol("train.vol",ios::binary),line("train.line",ios::binary);
    for(int k=0;k<160;k++){
        a.steps(u,v,k*8-a.H,8);
        int j=0;
        for(int b:{47,48})for(int x=0;x<96;x++){
            gather[j++]=a.uz(u,a.idx(x,b,5));
            gather[j++]=a.uz(u,a.idx(b,x,5));
        }
        put(line,gather);
        if(k%2){
            int o=0;
            for(int z=2;z<80;z+=2)for(int y=-8;y<104;y+=2)for(int x=-8;x<104;x+=2){
                int t=a.idx(x,y,z);
                frame[o++]=.5f*(u[t]+u[t-1]);frame[o++]=.5f*(u[t+a.m]+u[t+a.m-a.w]);frame[o++]=a.uz(u,t);
            }
            put(vol,frame);
        }
    }
    return 0;
} catch(exception&e){cerr<<e.what()<<endl;return 1;}
