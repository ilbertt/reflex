/* One ranker is active per decision, in both the CPU replay and guest. */
#include "policy.h"
#include "operands.h"

static int guide = 1;
static int seed_index;

int v14_guide(int mode) {
    if ((unsigned)mode >= 2) return 0;
    guide = mode;
    return 1;
}

int v14_seed(int index) {
    if ((unsigned)index >= 3) return 0;
    seed_index = index;
    return 1;
}

static float scale(int x){
    unsigned u=x<0?0u-(unsigned)x:(unsigned)x;
    int bits=0;while(u){u>>=1;bits++;}
    return (x<0?-bits:bits)/32.f;
}
/* V13 graph and mutation summary, unchanged for the matched refit. */
static void legacy_graph(const struct v10_program *p, const struct v12_family *f, float *out) {
    for(int i=0;i<p->n;i++){
        const int *r=p->rows[i];int op=r[0];
        if(op<1||op>12)continue;
        out[48+op-1]+=1.f/8;
        if(i==p->n-1)out[60+op-1]=1;
        if(op==V10_CALL&&(unsigned)r[1]<4)out[72+r[1]]=1;
        if(op==V10_IMM)out[76]+=scale(r[1]);
        if(op>=V10_ADD)out[77]+=(float)(i-r[op==V10_CALL?2:1])/64;
    }
    out[78]=p->n/16.f;
    if(f){
        if((unsigned)f->method<12)out[79+f->method]=1;
        out[91]=(f->node+1)/16.f;out[92]=(f->other+1)/16.f;
        out[93]=scale(f->left_rank);out[94]=scale(f->right_rank);
        out[95]=f->left_source/16.f;out[96]=f->right_source/16.f;
    }
}

void v13_features(const char *text,const struct v10_program *p,const struct v12_family *f,
                  const struct v12_label *lab,int n,int control,float *out){
    for(int i=0;i<GUIDE_FEATURES;i++)out[i]=0;
    unsigned h=2166136261u;int len=0;
    for(;;text++){
        unsigned ch=(unsigned char)*text;
        if(ch>='A'&&ch<='Z')ch+=32;
        if((ch>='a'&&ch<='z')||(ch>='0'&&ch<='9')){
            h=(h^ch)*16777619u;len++;
        }else if(len){
            int bin=h%48;if(control==2)bin=(bin+19)%48;
            out[bin]=1;len=0;h=2166136261u;
        }
        if(!ch)break;
    }
    if (guide == 1) v14_operands(p, f, out + 48);
    else legacy_graph(p, f, out);
    out[97]=n/3.f;
    for(int i=0;i<n&&i<3;i++){
        int j=98+8*i,v[]={lab[i].q.x,lab[i].q.y,lab[i].q.acc,lab[i].q.last,lab[i].q.kind,lab[i].q.next,lab[i].r.status,lab[i].r.value};
        for(int k=0;k<8;k++)out[j+(control==3?(k+3)%8:k)]=scale(v[k]);
    }
}

#ifndef REFLEX14_FEATURES_ONLY
#ifndef REFLEX14_WEIGHTS
#define REFLEX14_WEIGHTS "weights.h"
#endif
#include REFLEX14_WEIGHTS

float v13_score(const char *text, const struct v10_program *p, const struct v12_family *f,
                const struct v12_label *lab, int n, int control) {
    float x[GUIDE_FEATURES];
    v13_features(text, p, f, lab, n, control, x);
    const int index = guide * 3 + seed_index;
    float score = guide_b2[index];
    for (int h = 0; h < GUIDE_HIDDEN; ++h) {
        float a = guide_b1[index][h];
        for (int j = 0; j < GUIDE_FEATURES; ++j) a += x[j] * guide_w1[index][h][j];
        if (a > 0) score += a * guide_w2[index][h];
    }
    return score;
}
#endif
