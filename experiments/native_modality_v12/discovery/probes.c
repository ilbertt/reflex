/* Runtime input analysis for unknown tasks. No expected output or executable is supplied. */
#include "discovery.h"
#include <limits.h>
static unsigned advance(unsigned *state){unsigned x=*state;x^=x<<13;x^=x>>17;x^=x<<5;return *state=x;}
static int sameq(const struct v11_probe *a,const struct v11_probe *b){
    return a->x==b->x && a->y==b->y && a->acc==b->acc && a->last==b->last &&
           a->kind==b->kind && (!a->kind||a->next==b->next);
}
static const struct v11_probe fixed[]={
    {1,2,0,0,0,0},{-2,3,7,5,0,0},{0,0,0,0,0,0},{2,2,-3,7,0,0},
    {-3,-3,-3,5,0,0},{1,-2,1,-2,0,0},{-1,2,0,-3,1,3},{2,3,0,1,2,-1},
    {INT_MAX,1,-1,1,0,0},{INT_MIN,-1,1,-1,0,0},{INT_MAX,-1,1,0,0},{INT_MIN,1,-1,0,0},
    {INT_MAX,INT_MAX,-INT_MAX,1,0,0},{INT_MIN,INT_MAX,1,-1,0,0},
    {46341,46341,-1,1,0,0},{-46341,46340,1,-1,0,0},
    {INT_MAX,0,INT_MIN,INT_MAX,2,-1},{1,-1,INT_MAX,INT_MIN,1,-1},
    {0,-1,-1,0,2,0},{-1,0,0,-1,1,-1},{7,0,7,-7,1,7},{3,0,0,3,2,3}
};
static int risk(const struct v10_program *p,const struct v11_probe *q){
    int arith=0,mul=0,cmp=0,state=0;
    for(int k=0;k<p->n;k++){
        int op=p->rows[k][0];arith+=op>=V10_ADD&&op<=V10_MUL;mul+=op==V10_MUL;
        cmp+=op==V10_LT||op==V10_EQ;state+=(op==V10_LAST||op==V10_ACC||op==V10_CALL);
    }
    int extreme=q->x==INT_MIN||q->x==INT_MAX||q->y==INT_MIN||q->y==INT_MAX;
    int score=(q->kind&&state?5:0)+(extreme&&arith>1?12:extreme&&arith?3:0)+
        (mul&&(q->x==46341||q->x==-46341)?11:0)+(cmp&&q->x==q->y?10:0);
    for(int i=0;i<p->n;i++)if(p->rows[i][0]==V10_IMM && (q->x==p->rows[i][1]||q->y==p->rows[i][1]))score+=cmp?11:2;
    return score;
}
static struct v11_probe make(int i,const int *imm,int ni,unsigned *rng){
    int fixed_count=sizeof(fixed)/sizeof(*fixed);
    if(i<fixed_count)return fixed[i];
    int j=i-fixed_count;
    if(ni&&j<24){
        int v=imm[(j/3)%ni],d=j%3-1;
        if(!((v==INT_MIN&&d<0)||(v==INT_MAX&&d>0)))v+=d;
        if(j/3%3==0)return (struct v11_probe){v,v,3,-2,0,0};
        if(j/3%3==1)return (struct v11_probe){v,-2,v,1,1,v};
        return (struct v11_probe){1,v,-1,v,2,v};
    }
    int vals[5];for(int k=0;k<5;k++)vals[k]=(int)(advance(rng)%41)-20;
    int kind=j%3;return (struct v11_probe){vals[0],vals[1],vals[2],vals[3],kind,kind?vals[4]:0};
}
int v12_choose(const struct v11_candidate *pool,int count,const int *live,int nlive,
    const struct v11_probe *asked,int nasked,int budget,int allow_challenge,
    v11_probe_fn observe,void *ctx,struct v11_probe *query,struct v11_search_stats *s,int *review){
    if(!pool||!live||!observe||!s||!review||!query||count>48||nlive<1||nlive>count||
        nasked<0||nasked>3||budget<1||budget>32)return -1;
    *s=(struct v11_search_stats){0,0,0,nlive*(nlive-1)/2,0};*review=0;
    int imm[32],ni=0;
    for(int i=0;i<nlive;i++){
        if((unsigned)live[i]>=(unsigned)count)return -1;
        const struct v10_program *p=&pool[live[i]].p;
        for(int k=0;k<p->n&&ni<32;k++)if(p->rows[k][0]==V10_IMM){
            int x=p->rows[k][1],seen=0;for(int z=0;z<ni;z++)if(imm[z]==x)seen=1;
            if(!seen)imm[ni++]=x;
        }
    }
    struct v11_probe prior[32],hard={0};unsigned rng=0x5e00602du+13*nasked;
    int best_risk=-1,split_risk=-1;
    for(int i=0;s->probes<budget&&i<256;i++){
        struct v11_probe q=make(i,imm,ni,&rng);int duplicate=0;
        for(int k=0;k<nasked;k++)if(sameq(&q,&asked[k]))duplicate=1;
        for(int k=0;k<s->probes;k++)if(sameq(&q,&prior[k]))duplicate=1;
        if(duplicate)continue;
        prior[s->probes++]=q;
        struct v11_result labels[48];int bins[48]={0},distinct=0,equal=0;
        for(int n=0;n<nlive;n++){
            struct v11_result got={0};s->executions++;
            if(observe(ctx,live[n],&q,&got))return -1;
            if(got.status)got.value=0;
            int k=0;while(k<distinct&&(labels[k].status!=got.status||labels[k].value!=got.value))k++;
            if(k==distinct)labels[distinct++]=got;
            equal+=bins[k]++;
        }
        int uncertain=risk(&pool[live[0]].p,&q),separated=s->live_pairs-equal;
        if(uncertain>best_risk){best_risk=uncertain;hard=q;}
        if(separated && (separated>s->separated_pairs || (separated==s->separated_pairs&&uncertain>split_risk))){
            *query=q;s->separated_pairs=separated;s->distinct=distinct;split_risk=uncertain;
        }
    }
    if(s->separated_pairs)return 1;
    if(allow_challenge&&best_risk>=0){*query=hard;*review=1;s->distinct=1;return 1;}
    return 0;
}
