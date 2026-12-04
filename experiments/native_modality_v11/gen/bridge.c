#include "generator.h"
#include "lm.h"
#include "v9.h"
extern const float *v10_compact_features(const char *);
void v10_pool_qwen(const float *,int,int,float *);

struct feedback {int slot,rev,n,examples[3][6];};
static unsigned long long stats[6];
static float states[128*1024],last[1024],pooled[288];
static unsigned long long now(void){
    unsigned a,d;__asm__ volatile("lfence;rdtsc":"=a"(a),"=d"(d)::"memory");
    return ((unsigned long long)d<<32)|a;
}
void v11_gen_profile(unsigned long long out[6]){for(int j=0;j<6;j++)out[j]=stats[j];}
static int accepts(const struct v10_program *p,void *opaque){
    struct feedback *f=opaque;
    for(int j=0;j<f->n;j++){
        int *e=f->examples[j],result=0;
        int code=v10_trial(f->slot,f->rev,p,e[0],e[1],e[2],e[3],&result);
        stats[4]++;
        if(code!=e[4]||(!code&&result!=e[5]))return 0;
    }
    return 1;
}
int v11_generate(const char *text,int slot,int wave,struct v11_candidate *out,int cap){
    for(int i=0;i<6;i++)stats[i]=0;
    unsigned long long start=now();
    int objects[V9_MAX_OBJECTS][4];
    int count=v9_objects(text,objects,V9_MAX_OBJECTS);
    if(count<0)return 0;
    const float *compact=v10_compact_features(text);
    stats[0]=1;
    if(!compact)return 0;
    if(wave){
        int ids[128],n=lm_encode(text,ids,128);
        if(n<1||n>128||lm_dim()>1024)return 0;
        stats[1]=1;stats[2]=n;
        if(lm_forward(ids,n,last,states))return 0;
        v10_pool_qwen(states,n,lm_dim(),pooled);
    }
    struct feedback f={.slot=slot,.rev=v10_revision(slot)};
    if(wave)f.n=v11_observations(f.examples);
    if(f.n<0||f.n>3)return 0;
    int n=v11_from_features(wave,compact,pooled,objects,count,slot!=0&&v10_revision(0)>0,
                            out,cap,f.n?accepts:0,&f);
    stats[3]=now()-start;stats[5]=v11_attempts();return n;
}
