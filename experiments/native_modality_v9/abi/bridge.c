#include "v9.h"
#include "lm.h"
#include "head.h"

#define MAX_CONTEXT 128
#define MAX_DIM 1024
static int token_ids[MAX_CONTEXT], ends[MAX_CONTEXT], n_tokens;
static float hidden[MAX_CONTEXT*MAX_DIM],last[MAX_DIM], token_trace[MAX_CONTEXT];
static unsigned long long costs[8];
static unsigned long long clock9(void){
    unsigned lo,hi;
    __asm__ volatile("lfence; rdtsc":"=a"(lo),"=d"(hi)::"memory");
    return ((unsigned long long)hi<<32)|lo;
}
int v9_features(const char *text){
    if(lm_dim()>MAX_DIM||lm_dim()<1)return V9_QUOTA;
    unsigned long long a=clock9();
    n_tokens=lm_encode(text,token_ids,MAX_CONTEXT);
    unsigned long long b=clock9();
    if(n_tokens<=0||n_tokens>lm_context()||n_tokens>MAX_CONTEXT){n_tokens=0;return V9_QUOTA;}
    for(int i=0;i<n_tokens;i++){ends[i]=lm_offset(i);token_trace[i]=(float)token_ids[i];}
    int err=lm_forward(token_ids,n_tokens,last,hidden);
    unsigned long long c=clock9();
    costs[1]=b-a;costs[2]=c-b;costs[4]=(unsigned)n_tokens;
    return err?V9_MALFORMED:V9_OK;
}
const float *v9_hidden(void){return hidden;}
int v9_length(void){return n_tokens;}
int v9_generate(const char *text,const struct v9_state *s,int feedback,struct v9_action *out){
    for(int j=0;j<8;j++)costs[j]=0;
    unsigned long long a=clock9();
    out->n=0;out->revision=s->revision;
    out->count=v9_objects(text,out->objects,V9_MAX_OBJECTS);
    costs[0]=clock9()-a;
    if(out->count<0){out->count=0;return V9_QUOTA;}
    int err=v9_features(text);
    if(err)return err;
    int rows[2][3]={{0}};
    unsigned long long begin=clock9();
#ifdef V9_LEGAL
    int n=v9_score_legal(hidden,n_tokens,lm_dim(),ends,&out->objects[0][0],out->count,s->value,feedback,(unsigned)s->active,rows);
#else
    int n=v9_score(hidden,n_tokens,lm_dim(),ends,&out->objects[0][0],out->count,s->value,feedback,rows);
#endif
    if(n<1||n>2)return V9_MALFORMED;
    for(int i=0;i<n;i++)out->rows[i]=(struct v9_row){rows[i][0],rows[i][1],rows[i][2]};
    out->n=n;costs[3]=clock9()-begin;costs[5]=1;costs[6]=(unsigned)out->count;costs[7]=(unsigned)n;
    return 0;
}
const float *v9_stage(int id,unsigned *n){
    if(id==0){*n=n_tokens;return token_trace;}
    if(id==1){*n=n_tokens?lm_dim():0;return last;}
    if(id==2){*n=n_tokens?lm_dim():0;return n_tokens?lm_prenorm(n_tokens-1):0;}
    if(id==3){*n=n_tokens?lm_ffn_width():0;return n_tokens?lm_ffn_input(n_tokens-1):0;}
    if(id>=10 && id<20)return v9_head_stage(id-10,n);
    if(id>=20 && id<30){int count=0;const float *v=lm_tap(id-20,&count);*n=count;return v;}
    *n=0;return 0;
}
void v9_profile(unsigned long long *out){for(int i=0;i<8;i++)out[i]=costs[i];}
