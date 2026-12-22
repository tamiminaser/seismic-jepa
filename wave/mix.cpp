// Gather 3D neighbors and apply a fitted 430x10 matrix. No physical stencil.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>
#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif
using namespace std;
extern "C" int predict(const int*idx,const float*medium,const float*aux,
    const float*src,const float*pulse,const float*weights,float*hist,float limit,int reset){
    constexpr int n=20*24*24,c=10,B=256,d=430;
    vector<float> scratch(B*d);
    for(int step=0;step<70;step++){
        if(reset && step%reset<2)continue;
        float* state=hist+(step+1)*n*c;
        float* out=state+n*c;
        for(int begin=0;begin<n;begin+=B){
            int m=min(B,n-begin);
            for(int j=0;j<m;j++){
                int i=j+begin;
                float*row=scratch.data()+j*d;
                auto z=state+i*c;
                memcpy(row,z,4*c);memcpy(row+c,z-n*c,4*c);
                for(int h=0;h<26;h++)memcpy(row+(2+h)*c,state+idx[26*i+h]*c,4*c);
                for(int h=0;h<8*c;h++)row[28*c+h]=row[h]*medium[i];
                for(int h=0;h<6;h++)for(int q=0;q<c;q++)row[(36+h)*c+q]=aux[6*i+h]*z[q];
                for(int q=0;q<c;q++)row[42*c+q]=src[i*c+q]*pulse[step];
            }
            cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,m,c,d,1.f,
                  scratch.data(),d,weights,c,0.f,out+begin*c,c);
        }
        for(int i=0;i<n*c;i++)if(!(abs(out[i])<limit))return 1;
    }
    return 0;
}
