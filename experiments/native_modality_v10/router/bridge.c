#include "v9.h"
#include "lm.h"
#include "perf.h"
#include "decode.h"
extern const struct {unsigned compact;float cutoff;} v10_router;
extern const float *v10_compact_features(const char *);
extern int v10_validate(int,int,const struct v10_program *);
static unsigned long long counters[8];
static int feedback;
static int ids[128];
static float states[128*1024],last[1024],pooled[288],confidence_out[2];
static unsigned long long stamp(void){
    unsigned a,d;
    __asm__ volatile("lfence;rdtsc":"=a"(a),"=d"(d)::"memory");
    return ((unsigned long long)d<<32)|a;
}
void v10_feedback(int status){feedback=status;}
void v10_profile(unsigned long long *out){for(int i=0;i<8;i++)out[i]=counters[i];}
void v10_clear_context(void){lm_clear_cache();feedback=0;}
const float *v10_stage(int stage,unsigned *n){
    if(stage==1){*n=288;return pooled;}
    if(stage==2){*n=2;return confidence_out;}
    *n=0;return 0;
}
static int slow(const char *text,const int objects[][4],int count,struct v10_program *out){
    unsigned long long a=stamp();
    int n=lm_encode(text,ids,128);
    unsigned long long b=stamp();counters[2]=b-a;
    if(n<=0 || n>lm_context() || lm_dim()>1024)return 5;
    counters[6]=n;counters[7]=1;
    if(lm_forward(ids,n,last,states))return 1;
    unsigned long long c=stamp();counters[3]=c-b;
    v10_pool_qwen(states,n,lm_dim(),pooled);
    int status=v10_decode(0,pooled,288,objects,count,out,confidence_out+1);
    counters[4]=stamp()-c;
    return status;
}
int v10_request(const char *text,int mode,int slot,int revision,struct v10_program *out,int *route){
    for(int i=0;i<8;i++)counters[i]=0;
    confidence_out[0]=confidence_out[1]=-1;
    out->n=0;*route=2;
    int objects[V9_MAX_OBJECTS][4];
    int count=v9_objects(text,objects,V9_MAX_OBJECTS);
    if(count<0)return 5;
    if(mode==1 || feedback){*route=feedback?3:2;return slow(text,objects,count,out);}
    unsigned long long a=stamp();
    const float *f=v10_compact_features(text);
    unsigned long long b=stamp();counters[0]=b-a;
    int status=f?v10_decode(v10_router.compact,f,1154,objects,count,out,confidence_out):1;
    unsigned long long c=stamp();counters[1]=c-b;
    if(mode==2){*route=1;return status;}
    if(mode==4){*route=3;return status;}
    int eligible=!status && confidence_out[0]>=v10_router.cutoff &&
                 (out->n==0 || v10_validate(slot,revision,out)==0);
    counters[5]=stamp()-c;
    if(eligible){*route=1;return 0;}
    *route=2;out->n=0;return slow(text,objects,count,out);
}
