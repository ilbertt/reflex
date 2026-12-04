#include "v9.h"
#include "lm.h"
#include "perf.h"
#include "decode.h"
#include "recall.h"
#include "workspace.h"

extern const struct {unsigned compact;float cutoff;} v10_router;
extern const float *v10_compact_features(const char *);
static unsigned long long counters[8];
static int feedback;
static int ids[128];
static float states[128*1024],last[1024],pooled[288],confidence_out[2];
struct remembered {
    char text[V10_LINE+1];
    float signature[32];
    int revision,ready;
};
static struct remembered memo[V10_SLOTS];
static int trials;
static unsigned long long stamp(void){
    unsigned a,d;
    __asm__ volatile("lfence;rdtsc":"=a"(a),"=d"(d)::"memory");
    return ((unsigned long long)d<<32)|a;
}
void v10_feedback(int status){feedback=status;}
void v10_profile(unsigned long long *out){for(int i=0;i<8;i++)out[i]=counters[i];}
void v10_clear_context(void){
    lm_clear_cache();feedback=0;
    for(int i=0;i<V10_SLOTS;i++)memo[i].revision=0;
}
void v10_committed(int slot,int revision,const char *text){
    struct remembered *m=&memo[slot];int i=0;
    while(i<V10_LINE && text[i]){m->text[i]=text[i];i++;}
    m->text[i]=0;m->revision=revision;m->ready=0;
}
const float *v10_stage(int stage,unsigned *n){
    if(stage==1){*n=288;return pooled;}
    if(stage==2){*n=2;return confidence_out;}
    *n=0;return 0;
}
static int slow(const char *text,int arm,const int objects[][4],int count,struct v10_program *out){
    unsigned long long a=stamp();
    int n=lm_encode(text,ids,128);
    unsigned long long b=stamp();counters[2]=b-a;
    if(n<=0 || n>lm_context() || lm_dim()>1024)return 5;
    counters[6]=n;counters[7]=1;
    if(lm_forward(ids,n,last,states))return 1;
    unsigned long long c=stamp();counters[3]=c-b;
    v10_pool_qwen(states,n,lm_dim(),pooled);
    int status=v10_decode(arm,pooled,288,objects,count,out,confidence_out+1);
    counters[4]=stamp()-c;
    return status;
}
static int explicit_integer(const int row[4]){
    return row[0]==V9_INT && row[2]>=0;
}
static int same_numbers(const int objects[][4],int count,const char *earlier){
    int original[V9_MAX_OBJECTS][4];
    int n=v9_objects(earlier,original,V9_MAX_OBJECTS),j=0;
    if(n<0)return 0;
    for(int i=0;i<count;i++)if(explicit_integer(objects[i])){
        while(j<n&&!explicit_integer(original[j]))j++;
        if(j>=n||original[j++][1]!=objects[i][1])return 0;
    }
    while(j<n&&!explicit_integer(original[j]))j++;
    return j==n;
}
static int examples(int slot,int revision,const float *features,const int objects[][4],int count,struct v10_program *out){
    struct v10_program choices[5];
    int labels[3][5],size=v10_examples(slot,labels);
    int limit=v10_candidates(v10_router.compact,features,1154,objects,count,slot!=0 && v10_revision(0)>0,choices);
    for(int k=0;k<limit;k++){
        if(!choices[k].n){if(!size){out->n=0;return 0;}continue;}
        if(v10_validate(slot,revision,&choices[k]))continue;
        int fits=1;
        for(int i=0;i<size;i++){
            int result=0;trials++;
            int status=v10_trial(slot,revision,&choices[k],labels[i][0],labels[i][1],labels[i][2],labels[i][3],&result);
            if(status||result!=labels[i][4]){fits=0;break;}
        }
        if(fits){*out=choices[k];return 0;}
    }
    out->n=0;return V10_CLARIFY;
}
int v10_request(const char *text,int mode,int slot,int revision,struct v10_program *out,int *route){
    for(int i=0;i<8;i++)counters[i]=0;
    confidence_out[0]=confidence_out[1]=-1;trials=0;
    out->n=0;*route=2;
    int objects[V9_MAX_OBJECTS][4];
    int count=v9_objects(text,objects,V9_MAX_OBJECTS);
    if(count<0)return 5;
    if(mode==1 || mode==7 || feedback){
        *route=feedback?3:2;
        return slow(text,mode==7?3:0,objects,count,out);
    }
    unsigned long long a=stamp();
    struct remembered *m=&memo[slot];
    int check=mode==5 && m->revision==revision && v10_verified_current(slot) && same_numbers(objects,count,m->text);
    if(check && !m->ready){
        const float *anchor=v10_compact_features(m->text);
        if(anchor && !v10_signature(anchor,m->signature))m->ready=1;
    }
    const float *f=v10_compact_features(text);
    unsigned long long b=stamp();counters[0]=b-a;
    if(check && m->ready && f){
        float query[32];
        if(!v10_signature(f,query)&&v10_similar(m->signature,query)){
            *out=*v10_current_program(slot);*route=0;counters[5]=stamp()-b;return 0;
        }
    }
    if(mode==6){
        *route=1;int status=f?examples(slot,revision,f,objects,count,out):1;
        counters[1]=stamp()-b;return status;
    }
    int status=f?v10_decode(v10_router.compact,f,1154,objects,count,out,confidence_out):1;
    unsigned long long c=stamp();counters[1]=c-b;
    if(mode==2){*route=1;return status;}
    if(mode==4){*route=3;return status;}
    int eligible=!status && confidence_out[0]>=v10_router.cutoff &&
                 (out->n==0 || v10_validate(slot,revision,out)==0);
    counters[5]=stamp()-c;
    if(eligible){*route=1;return 0;}
    *route=2;out->n=0;return slow(text,0,objects,count,out);
}
