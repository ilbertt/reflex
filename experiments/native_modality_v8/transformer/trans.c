/* A bounded FP32 TinyStories Llama forward pass and numerical action projection. */
#include "trans.h"
#include "trans_tables.h"

enum { D=64, H=172, L=5, VOC=512, KV=32, CONTEXT=128, INPUT=256 };
struct model {
    int config[7];
    float embed[VOC][D], attention_norm[L][D];
    float q[L][D][D], k[L][KV][D], v[L][KV][D], o[L][D][D];
    float feed_norm[L][D], w1[L][H][D], w2[L][D][H], w3[L][H][D];
    float final_norm[D], cosine[512][4], sine[512][4];
};
extern const struct model trans_weights;
extern const float trans_head[D+1][12];
static float keys[L][CONTEXT][KV], values[L][CONTEXT][KV];
static float final[D], lm[VOC], scores[12], token_trace[CONTEXT];
static int token_count;

static int lookup(int pair) {
    int lo=0, hi=(int)(sizeof(merge_key)/sizeof(merge_key[0]));
    while(lo<hi) {
        int mid=(lo+hi)/2;
        if(merge_key[mid]==pair) return merge_id[mid];
        if(merge_key[mid]<pair) lo=mid+1; else hi=mid;
    }
    return -1;
}

static int tokenize(const char *s, int *ids) {
    int n=0;
    ids[n++]=1;
    if (*s) ids[n++]=char_ids[32];
    while (*s) {
        unsigned c=(unsigned char)*s++;
        if(c<32 || c>126 || n>=INPUT+2) return -1;
        ids[n++]=char_ids[c];
    }
    for (;;) {
        int best=-1, position=-1;
        for(int i=0;i<n-1;i++) {
            int k=lookup(ids[i]*VOC+ids[i+1]);
            if(k>=0 && (best<0 || piece_score[k]>piece_score[best])) {
                best=k;
                position=i;
            }
        }
        if(best<0) return n;
        ids[position]=best;
        for(int i=position+1;i<n-1;i++) ids[i]=ids[i+1];
        n--;
    }
}

static float dot(const float *a,const float *b,int n) {
    float sum=0;
    for(int i=0;i<n;i++) sum+=a[i]*b[i];
    return sum;
}
static void mat(const float *weights,int rows,int cols,const float *x,float *y) {
    for(int i=0;i<rows;i++) y[i]=dot(weights+i*cols,x,cols);
}
/* All arguments here are non-positive. Range reduction and a bounded Taylor polynomial
   avoid a guest libm and are checked against NumPy's independently evaluated logits. */
static float neg_exp(float x) {
    if(x < -85.0f) return 0;
    int e=(int)(x*1.4426950408889634f-0.5f);
    float r=x-e*0.6931471805599453f;
    float p=1+r*(1+r*(0.5f+r*(1.0f/6+r*(1.0f/24+r*(1.0f/120+r/720)))));
    union {unsigned bits;float f;} scale;
    scale.bits=(unsigned)(e+127)<<23;
    return scale.f*p;
}
static void normalize(const float *x,const float *weight,float *out) {
    float mean=dot(x,x,D)/D+1e-5f;
    float rms;
    __asm__("sqrtss %1,%0":"=x"(rms):"x"(mean));
    float inv=1.0f/rms;
    for(int i=0;i<D;i++) out[i]=x[i]*inv*weight[i];
}
static void rotate(float *vec,int n,int pos) {
    for(int i=0;i<n;i+=2) {
        int p=(i%8)/2;
        float c=trans_weights.cosine[pos][p],s=trans_weights.sine[pos][p];
        float a=vec[i],b=vec[i+1];
        vec[i]=a*c-b*s;
        vec[i+1]=a*s+b*c;
    }
}
static void forward(int id,int pos,int last) {
    float x[D],norm[D],q[D],combined[D],project[D],a[H],b[H],att[CONTEXT];
    for(int d=0;d<D;d++) x[d]=trans_weights.embed[id][d];
    for(int l=0;l<L;l++) {
        normalize(x,trans_weights.attention_norm[l],norm);
        mat(&trans_weights.q[l][0][0],D,D,norm,q);
        mat(&trans_weights.k[l][0][0],KV,D,norm,keys[l][pos]);
        mat(&trans_weights.v[l][0][0],KV,D,norm,values[l][pos]);
        rotate(q,D,pos);
        rotate(keys[l][pos],KV,pos);
        for(int h=0;h<8;h++) {
            int offset=(h/2)*8;
            float peak=-3e38f,total=0;
            for(int t=0;t<=pos;t++) {
                att[t]=dot(q+h*8,keys[l][t]+offset,8)*0.3535533905932738f;
                if(att[t]>peak) peak=att[t];
            }
            for(int t=0;t<=pos;t++) {att[t]=neg_exp(att[t]-peak);total+=att[t];}
            for(int j=0;j<8;j++) {
                float sum=0;
                for(int t=0;t<=pos;t++) sum+=(att[t]/total)*values[l][t][offset+j];
                combined[h*8+j]=sum;
            }
        }
        mat(&trans_weights.o[l][0][0],D,D,combined,project);
        for(int j=0;j<D;j++) x[j]+=project[j];
        normalize(x,trans_weights.feed_norm[l],norm);
        mat(&trans_weights.w1[l][0][0],H,D,norm,a);
        mat(&trans_weights.w3[l][0][0],H,D,norm,b);
        for(int j=0;j<H;j++) {
            float e=neg_exp(a[j]>=0?-a[j]:a[j]);
            float sigmoid=(a[j]>=0?1.0f:e)/(1+e);
            a[j]=a[j]*sigmoid*b[j];
        }
        mat(&trans_weights.w2[l][0][0],D,H,a,project);
        for(int j=0;j<D;j++) x[j]+=project[j];
    }
    if(last) {
        normalize(x,trans_weights.final_norm,final);
        mat(&trans_weights.embed[0][0],VOC,D,final,lm);
        for(int i=0;i<12;i++) {
            scores[i]=trans_head[D][i];
            for(int j=0;j<D;j++) scores[i]+=final[j]*trans_head[j][i];
        }
    }
}
static int argmax(const float *p,int n) {
    int best=0;
    for(int i=1;i<n;i++) if(p[i]>p[best]) best=i;
    return best;
}
int v8_transform(const char *text,int revision,struct v8_output *out) {
    int ids[INPUT+2];
    static const int nodes[]={2,8,11}, literals[]={1,2,3,7,17,29,41,73,91};
    out->n=0;
    token_count=tokenize(text,ids);
    if(token_count<1 || token_count>CONTEXT) {token_count=0;return 2;}
    for(int i=0;i<token_count;i++) {
        token_trace[i]=(float)ids[i];
        forward(ids[i],i,i==token_count-1);
    }
    out->packets[0]=(struct v8_packet){2,{8,revision}};
    out->packets[1]=(struct v8_packet){3,{9,nodes[argmax(scores,3)],literals[argmax(scores+3,9)]}};
    out->packets[2]=(struct v8_packet){1,{10}};
    out->n=3;
    return 0;
}
const float *v8_transform_stage(int stage,unsigned *n) {
    switch(stage) {
    case 0:*n=D;return final;
    case 1:*n=VOC;return lm;
    case 2:*n=12;return scores;
    case 3:*n=(unsigned)token_count;return token_trace;
    default:*n=0;return 0;
    }
}
