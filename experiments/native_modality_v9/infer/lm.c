/* Qwen2/Llama W8A8 causal decoder. All tensor addresses come from the verified model export.
   Only the four-byte floats used for norms, row scales and biases remain unquantized. */
#include "lm.h"
struct lm_mat {unsigned q,s;};
struct lm_layer {unsigned rms_a,rms_f,qb,kb,vb;struct lm_mat q,k,v,o,gate,up,down;};
#define LM_NEED_LAYOUT
#include "lm_layout.h"

#if defined(__x86_64__)
#include <tmmintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif

static float cache_k[LM_L][LM_CONTEXT][LM_KV],cache_v[LM_L][LM_CONTEXT][LM_KV];
static float state[LM_CONTEXT][LM_D],pre[LM_CONTEXT][LM_D],ffn[LM_CONTEXT][LM_H];
static float normed[LM_D],q[LM_D],context[LM_D],tmp[LM_D],gated[LM_H],up[LM_H],att[LM_CONTEXT];
static float first_block[LM_D],first_queries[LM_D],first_keys[LM_KV];
static signed char a8[LM_H] __attribute__((aligned(32)));
static unsigned char absolute8[LM_H] __attribute__((aligned(32)));
static int seen;
static const float *floats(unsigned offset) {return (const float *)(lm_weights+offset);}
int lm_dim(void){return LM_D;}
int lm_ffn_width(void){return LM_H;}
int lm_context(void){return LM_CONTEXT;}
float lm_rms_eps(void){return LM_EPS;}
const float *lm_prenorm(int pos){return (pos>=0&&pos<seen)?pre[pos]:0;}
const float *lm_ffn_input(int pos){return (pos>=0&&pos<seen)?ffn[pos]:0;}
const float *lm_final_norm(void){return floats(LM_FINAL);}
const float *lm_tap(int stage,int *count){
    *count=LM_D;
    if(stage==0)return first_block;
    if(stage==1)return first_queries;
    if(stage==2){*count=LM_KV;return first_keys;}
    if(stage==3&&seen){*count=LM_H;return ffn[seen-1];}
    if(stage==4&&seen)return pre[seen-1];
    *count=0;return 0;
}
static float root(float x){
#if defined(__x86_64__)
    float y;__asm__("sqrtss %1,%0":"=x"(y):"x"(x));return y;
#else
    return __builtin_sqrtf(x);
#endif
}
static float exp_negative(float x){
    if(x < -85)return 0;
    int e=(int)(x*1.4426950408889634f-.5f);
    float r=x-e*.6931471805599453f;
    float p=1+r*(1+r*(.5f+r*(1.f/6+r*(1.f/24+r*(1.f/120+r*(1.f/720+r/5040))))));
    union {unsigned u;float f;} s;s.u=(unsigned)(e+127)<<23;
    return s.f*p;
}
static void rms(const float *x,const float *w,float *out){
    float sum=0;
    for(int j=0;j<LM_D;j++)sum+=x[j]*x[j];
    float inv=1.f/root(sum/LM_D+LM_EPS);
    for(int j=0;j<LM_D;j++)out[j]=x[j]*inv*w[j];
}
static int nearest(float x){
    int i=(int)x; float rem=x-i;
    if(rem>.5f || (rem==.5f && (i&1)))i++;
    if(rem<-.5f || (rem==-.5f && (i&1)))i--;
    return i;
}
static float quantize(const float *x,int n){
    float hi=0;
    for(int i=0;i<n;i++){float u=x[i]<0?-x[i]:x[i];if(u>hi)hi=u;}
    float scale=hi?hi/127.f:1.f;
    for(int i=0;i<n;i++){
        int v=nearest(x[i]/scale);
        v=v<-127?-127:(v>127?127:v);
        a8[i]=(signed char)v;absolute8[i]=(unsigned char)(v<0?-v:v);
    }
    return scale;
}
#if defined(__x86_64__)
__attribute__((target("ssse3")))
static void mat(const struct lm_mat m,int rows,int cols,float scale,float *out,const float *bias){
    const signed char *weights=(const signed char *)(lm_weights+m.q);
    const float *ws=floats(m.s);
    __m128i ones=_mm_set1_epi16(1);
    // 0..127 times -127..127 keeps adjacent pmaddubsw pairs inside signed 16 bits.
    for(int i=0;i<rows;i++){
        __m128i acc=_mm_setzero_si128();
        const signed char *row=weights+(unsigned)i*cols;
        for(int j=0;j<cols;j+=16){
            __m128i w=_mm_loadu_si128((const __m128i *)(row+j));
            __m128i x=_mm_load_si128((const __m128i *)(a8+j));
            __m128i ax=_mm_load_si128((const __m128i *)(absolute8+j));
            __m128i partial=_mm_maddubs_epi16(ax,_mm_sign_epi8(w,x));
            acc=_mm_add_epi32(acc,_mm_madd_epi16(partial,ones));
        }
        acc=_mm_add_epi32(acc,_mm_shuffle_epi32(acc,0x4e));
        acc=_mm_add_epi32(acc,_mm_shuffle_epi32(acc,0xb1));
        out[i]=(float)_mm_cvtsi128_si32(acc)*scale*ws[i]+(bias?bias[i]:0.f);
    }
}
#else
static void mat(const struct lm_mat m,int rows,int cols,float scale,float *out,const float *bias){
    const signed char *weights=(const signed char *)(lm_weights+m.q);
    const float *ws=floats(m.s);
    for(int i=0;i<rows;i++){
        const signed char *row=weights+(unsigned)i*cols;
        int sum=0;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
        int32x4_t acc=vdupq_n_s32(0);
        for(int j=0;j<cols;j+=16)acc=vdotq_s32(acc,vld1q_s8(a8+j),vld1q_s8(row+j));
        sum=vaddvq_s32(acc);
#else
        for(int j=0;j<cols;j++)sum+=(int)a8[j]*row[j];
#endif
        out[i]=(float)sum*scale*ws[i]+(bias?bias[i]:0.f);
    }
}
#endif
static void rotate(float *v,int n,int pos){
    const float *c=floats(LM_COS)+pos*(LM_HD/2),*s=floats(LM_SIN)+pos*(LM_HD/2);
    for(int head=0;head<n;head+=LM_HD)for(int j=0;j<LM_HD/2;j++){
        float a=v[head+j], b=v[head+j+LM_HD/2];
        v[head+j]=a*c[j]-b*s[j];
        v[head+j+LM_HD/2]=b*c[j]+a*s[j];
    }
}
static void attention(int l,int pos){
    for(int h=0;h<LM_HEADS;h++){
        int offset=(h/(LM_HEADS/LM_KV_HEADS))*LM_HD;
        const float *query=q+h*LM_HD;
        float peak=-3e38f,total=0;
        for(int t=0;t<=pos;t++){
            float sum=0;const float *key=cache_k[l][t]+offset;
            for(int j=0;j<LM_HD;j++)sum+=query[j]*key[j];
            att[t]=sum/root((float)LM_HD);if(att[t]>peak)peak=att[t];
        }
        for(int t=0;t<=pos;t++){att[t]=exp_negative(att[t]-peak);total+=att[t];}
        for(int j=0;j<LM_HD;j++)context[h*LM_HD+j]=0;
        for(int t=0;t<=pos;t++){
            float prob=att[t]/total;
            for(int j=0;j<LM_HD;j++)context[h*LM_HD+j]+=prob*cache_v[l][t][offset+j];
        }
    }
}
int lm_forward(const int *ids,int n,float *last,float *tokens){
    if(!ids||!last||n<=0||n>LM_CONTEXT)return 1;
    for(int i=0;i<n;i++)if(ids[i]<0||ids[i]>=LM_V)return 2;
    const signed char *embedding=(const signed char*)(lm_weights+lm_embedding.q);
    const float *es=floats(lm_embedding.s);
    for(int t=0;t<n;t++)for(int j=0;j<LM_D;j++)state[t][j]=es[ids[t]]*embedding[(unsigned)ids[t]*LM_D+j];
    for(int l=0;l<LM_L;l++){
        const struct lm_layer *w=lm_layers+l;
        for(int t=0;t<n;t++){
            float *x=state[t];
            rms(x,floats(w->rms_a),normed);
            float sc=quantize(normed,LM_D);
            mat(w->q,LM_D,LM_D,sc,q,LM_QWEN?floats(w->qb):0);
            mat(w->k,LM_KV,LM_D,sc,cache_k[l][t],LM_QWEN?floats(w->kb):0);
            mat(w->v,LM_KV,LM_D,sc,cache_v[l][t],LM_QWEN?floats(w->vb):0);
            rotate(q,LM_D,t);rotate(cache_k[l][t],LM_KV,t);
            if(l==0 && t==n-1){
                for(int j=0;j<LM_D;j++)first_queries[j]=q[j];
                for(int j=0;j<LM_KV;j++)first_keys[j]=cache_k[l][t][j];
            }
            attention(l,t);
            sc=quantize(context,LM_D);mat(w->o,LM_D,LM_D,sc,tmp,0);
            for(int j=0;j<LM_D;j++)x[j]+=tmp[j];
            rms(x,floats(w->rms_f),normed);
            sc=quantize(normed,LM_D);mat(w->gate,LM_H,LM_D,sc,gated,0);
            mat(w->up,LM_H,LM_D,sc,up,0);
            for(int j=0;j<LM_H;j++){
                float a=gated[j],e=exp_negative(a>=0?-a:a);
                gated[j]=a*(a>=0?1.f:e)/(1.f+e)*up[j];
            }
            if(l==LM_L-1)for(int j=0;j<LM_H;j++)ffn[t][j]=gated[j];
            sc=quantize(gated,LM_H);mat(w->down,LM_D,LM_H,sc,tmp,0);
            for(int j=0;j<LM_D;j++)x[j]+=tmp[j];
            if(l==0&&t==n-1)for(int j=0;j<LM_D;j++)first_block[j]=x[j];
        }
    }
    for(int t=0;t<n;t++){
        for(int j=0;j<LM_D;j++)pre[t][j]=state[t][j];
        rms(pre[t],floats(LM_FINAL),state[t]);
        if(tokens)for(int j=0;j<LM_D;j++)tokens[t*LM_D+j]=state[t][j];
    }
    for(int j=0;j<LM_D;j++)last[j]=state[n-1][j];
    seen=n;
    return 0;
}
float lm_vocab_logit(const float *hidden,int id){
    if(!hidden||id<0||id>=LM_V)return 0;
    const signed char *e=(const signed char*)(lm_weights+lm_embedding.q)+(unsigned)id*LM_D;
    float sum=0,sc=floats(lm_embedding.s)[id];
    for(int j=0;j<LM_D;j++)sum+=hidden[j]*((float)e[j]*sc);
    return sum;
}
