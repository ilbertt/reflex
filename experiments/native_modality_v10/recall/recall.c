#include "recall.h"
struct recall_model {float weights[1154][32],bias[32],cutoff;};
extern const struct recall_model v10_recall;
int v10_signature(const float features[1154],float signature[32]){
    if(!features||!signature)return 1;
    for(int k=0;k<32;k++)signature[k]=v10_recall.bias[k];
    for(int j=0;j<1154;j++){
        float f=features[j];
        if(f)for(int k=0;k<32;k++)signature[k]+=f*v10_recall.weights[j][k];
    }
    float energy=0;
    for(int k=0;k<32;k++)energy+=signature[k]*signature[k];
    if(!(energy>1e-12f))return 1;
    float scale=1.f/__builtin_sqrtf(energy);
    for(int k=0;k<32;k++)signature[k]*=scale;
    return 0;
}
float v10_cosine(const float a[32],const float b[32]){
    float dot=0;
    for(int i=0;i<32;i++)dot+=a[i]*b[i];
    return dot;
}
int v10_similar(const float a[32],const float b[32]){
    return v10_cosine(a,b)>=v10_recall.cutoff;
}
