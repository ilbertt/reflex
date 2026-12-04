/* Reuse the published, bit-tested quantizer, SIMD kernels, K/V storage and tokenizer ABI. */
#define lm_forward v9_unmodified_forward
#include "../../native_modality_v9/infer/lm.c"
#undef lm_forward
#include "perf.h"
#if defined(V10_ROW_BLOCK) && defined(__x86_64__)
#include "rowblock.h"
#define mat mat_block4
#endif

static unsigned long long counters[V10_COUNTERS];
static unsigned long long stamp(void){
#if defined(__x86_64__)
    unsigned lo,hi;
    __asm__ volatile("lfence; rdtsc":"=a"(lo),"=d"(hi)::"memory");
    return ((unsigned long long)hi<<32)|lo;
#elif defined(__aarch64__)
    unsigned long long counter;
    __asm__ volatile("isb\n\tmrs %0,cntvct_el0":"=r"(counter)::"memory");
    return counter;
#else
#error "Reference counter requires x86-64 or AArch64"
#endif
}
void lm_profile(unsigned long long *out){
    for(int i=0;i<V10_COUNTERS;i++)out[i]=counters[i];
}
#ifdef V10_PROFILE
#define MEASURE(bucket, work) do {unsigned long long start_=stamp();work;counters[bucket]+=stamp()-start_;} while(0)
#else
#define MEASURE(bucket, work) do {work;} while(0)
#endif

/* A standalone diagnostic digest. Called ONLY on request outside all timing intervals. */
static unsigned long long digest(const float *v,unsigned n){
    const unsigned char *p=(const unsigned char *)v;
    unsigned long long h=14695981039346656037ull;
    for(unsigned i=0;i<n*sizeof(float);i++){h^=p[i];h*=1099511628211ull;}
    return h;
}
void lm_digest(unsigned long long *out){
    out[0]=digest(&state[0][0],seen*LM_D);
    out[1]=digest(&pre[0][0],seen*LM_D);
    out[2]=digest(&ffn[0][0],seen*LM_H);
    out[3]=digest(first_block,LM_D);
    out[4]=digest(first_queries,LM_D);
    out[5]=digest(first_keys,LM_KV);
}
/* Only states produced by these immutable backbone tensors belong to this cache.
   A changed graph revision or controller head still gets a fresh numerical decision. */
static int previous_ids[LM_CONTEXT];
#ifdef V10_COLD_DEFAULT
static int reuse_enabled;
#else
static int reuse_enabled=1;
#endif
void lm_reuse(int enabled){reuse_enabled=enabled!=0;}
void lm_clear_cache(void){seen=0;}

int lm_forward(const int *ids,int n,float *last,float *tokens){
    for(int i=0;i<V10_COUNTERS;i++) counters[i]=0;
    if(!ids||!last||n<=0||n>LM_CONTEXT)return 1;
    for(int i=0;i<n;i++)if(ids[i]<0||ids[i]>=LM_V)return 2;
    unsigned long long start=stamp();
    int first=0;
    if(reuse_enabled){
        while(first<n && first<seen && ids[first]==previous_ids[first])first++;
        /* Only the last layer-zero diagnostic taps are stored. On strict truncation,
           re-evaluate the new final token to restore all three exactly. */
        if(first==n && n<seen) first--;
    }
    counters[8]=first;counters[9]=n;
    const signed char *embedding=(const signed char *)(lm_weights+lm_embedding.q);
    const float *es=floats(lm_embedding.s);
    MEASURE(7,for(int t=first;t<n;t++)for(int j=0;j<LM_D;j++)
        state[t][j]=es[ids[t]]*embedding[(unsigned)ids[t]*LM_D+j]);
    for(int l=0;l<LM_L;l++){
        const struct lm_layer *w=lm_layers+l;
        for(int t=first;t<n;t++){
            float *x=state[t];float scale;
            MEASURE(6,rms(x,floats(w->rms_a),normed));
            MEASURE(4,scale=quantize(normed,LM_D));
            MEASURE(1,
                mat(w->q,LM_D,LM_D,scale,q,LM_QWEN?floats(w->qb):0);
                mat(w->k,LM_KV,LM_D,scale,cache_k[l][t],LM_QWEN?floats(w->kb):0);
                mat(w->v,LM_KV,LM_D,scale,cache_v[l][t],LM_QWEN?floats(w->vb):0));
            MEASURE(5,
                rotate(q,LM_D,t);rotate(cache_k[l][t],LM_KV,t);
                if(l==0 && t==n-1){
                    for(int j=0;j<LM_D;j++)first_queries[j]=q[j];
                    for(int j=0;j<LM_KV;j++)first_keys[j]=cache_k[l][t][j];
                }
                attention(l,t));
            MEASURE(4,scale=quantize(context,LM_D));
            MEASURE(2,mat(w->o,LM_D,LM_D,scale,tmp,0));
            for(int j=0;j<LM_D;j++)x[j]+=tmp[j];
            MEASURE(6,rms(x,floats(w->rms_f),normed));
            MEASURE(4,scale=quantize(normed,LM_D));
            MEASURE(3,
                mat(w->gate,LM_H,LM_D,scale,gated,0);
                mat(w->up,LM_H,LM_D,scale,up,0));
            MEASURE(6,for(int j=0;j<LM_H;j++){
                float a=gated[j];float e=exp_negative(a>=0?-a:a);
                gated[j]=a*(a>=0?1.f:e)/(1.f+e)*up[j];
            });
            if(l==LM_L-1)for(int j=0;j<LM_H;j++)ffn[t][j]=gated[j];
            MEASURE(4,scale=quantize(gated,LM_H));
            MEASURE(3,mat(w->down,LM_D,LM_H,scale,tmp,0));
            for(int j=0;j<LM_D;j++)x[j]+=tmp[j];
            if(l==0&&t==n-1)for(int j=0;j<LM_D;j++)first_block[j]=x[j];
        }
    }
    MEASURE(7,for(int t=first;t<n;t++){
        for(int j=0;j<LM_D;j++)pre[t][j]=state[t][j];
        rms(pre[t],floats(LM_FINAL),state[t]);
    });
    if(tokens)for(int t=0;t<n;t++)for(int j=0;j<LM_D;j++)tokens[t*LM_D+j]=state[t][j];
    for(int j=0;j<LM_D;j++)last[j]=state[n-1][j];
    for(int t=first;t<n;t++) previous_ids[t]=ids[t];
    seen=n;
    counters[0]=stamp()-start;
    return 0;
}
