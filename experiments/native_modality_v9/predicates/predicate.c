#include "v9.h"
#include "lm.h"
extern const unsigned char v9_pred_weights[];
int v9_features(const char *);
const float *v9_hidden(void);
int v9_length(void);
int v9_predicate(const char *text,int rows[12][4]){
    int objs[V9_MAX_OBJECTS][4];
    int count=v9_objects(text,objs,V9_MAX_OBJECTS);
    if(count<0||v9_features(text))return 0;
    const int *header=(const int*)v9_pred_weights;
    if(header[0]!=32||header[1]>1024||header[2]>512)return 0;
    const int *sizes=header+4,*opts=sizes+32;
    const float *random=(const float*)(opts+header[1]),*coef=random+288*128;
    const float *features=v9_hidden();
    int n=v9_length(),d=lm_dim();
    float x[417]={0},y[512]={0};
    for(int j=0;j<96;j++){
        float peak=-2,mean=0,v=0;
        for(int i=0;i<n;i++){
            v=features[i*d+(2*j+1)*d/192];v/=1+(v<0?-v:v);
            if(v>peak)peak=v;
            mean+=v;
        }
        x[j]=v;x[96+j]=mean/n;x[192+j]=peak;
    }
    float mag=0;
    for(int j=0;j<128;j++){
        float v=0;
        for(int k=0;k<288;k++)v+=x[k]*random[k*128+j];
        if(v<0)v=0;
        x[288+j]=v;mag+=v*v;
    }
    float rms;__asm__("sqrtss %1,%0":"=x"(rms):"x"(mag));
    for(int j=0;j<128;j++)x[288+j]=.2f*x[288+j]/(rms>1e-8f?rms:1e-8f);
    x[416]=1;
    for(int j=0;j<header[2];j++)for(int k=0;k<417;k++)y[j]+=x[k]*coef[k*header[2]+j];
    int nc=0,no=0;
    for(int j=0;j<32;j++){
        int best=0;
        if(sizes[j]>1){
            for(int i=1;i<sizes[j];i++)if(y[nc+i]>y[nc+best])best=i;
            nc+=sizes[j];
        }
        int val=opts[no+best];no+=sizes[j];
        if(j%4==0 && val==-111)return j/4;
        if(j%4==1 && rows[j/4][0]==2 && val<=-100){
            int which=-100-val,typ=which/8,idx=which%8,found=0;
            for(int i=0;i<count;i++)if(objs[i][0]==typ&&objs[i][2]>=0 && idx--==0){val=objs[i][1];found=1;break;}
            if(!found)return 0;
        }
        rows[j/4][j%4]=val;
    }
    return 8;
}
