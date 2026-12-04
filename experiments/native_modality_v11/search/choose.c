/* Generate queries from the current numerical hypotheses. No expected output enters this module. */
#include "../v11.h"
#include <limits.h>

static unsigned step(unsigned *s){
    unsigned x=*s;x^=x<<13;x^=x>>17;x^=x<<5;return *s=x;
}
static int same(const struct v11_probe *a,const struct v11_probe *b){
    return a->x==b->x && a->y==b->y && a->acc==b->acc && a->last==b->last &&
           a->kind==b->kind && (!a->kind || a->next==b->next);
}
static unsigned magnitude(int x){return x<0?(unsigned)(-(x+1))+1u:(unsigned)x;}
static unsigned burden(struct v11_probe p){
    unsigned long long sum=(unsigned long long)magnitude(p.x)+magnitude(p.y)+magnitude(p.acc)+magnitude(p.last);
    if(p.kind)sum+=8ull+magnitude(p.next);
    return sum>0xfffffffeu?0xfffffffeu:(unsigned)sum;
}
static int near(int x,int delta){
    if((x==INT_MAX && delta>0)||(x==INT_MIN && delta<0))return x;
    return x+delta;
}
static struct v11_probe probe(int i,int method,unsigned *seed,const int *imm,int ni){
    static const struct v11_probe simple[]={
        {1,2,0,0,0,0},{-2,3,7,5,0,0},{0,-1,1,3,0,0},{3,0,-1,-2,0,0},
        {2,2,0,1,0,0},{1,0,-3,7,0,0},{-1,2,0,-3,1,3},{2,3,0,1,2,-1},
        {INT_MAX,1,0,0,0,0},{INT_MIN,-1,0,0,0,0},{46341,3,0,1,0,0},
        {-46341,1,2,-3,0,0}};
    if(method!=0 && i<12)return simple[i];
    if(method!=0 && ni && i>=12 && i<24){
        int v=near(imm[((i-12)/3)%ni],i%3-1);
        switch(((i-12)/3)%4){
        case 0:return (struct v11_probe){v,-2,3,1,0,0};
        case 1:return (struct v11_probe){1,v,-1,2,0,0};
        case 2:return (struct v11_probe){v,v,0,-1,1,3};
        default:return (struct v11_probe){v,2,1,-1,2,-2};
        }
    }
    int a[5];for(int j=0;j<5;j++)a[j]=(int)(step(seed)%33)-16;
    int k=(i%4)>=2 ? 0 : (i%2)+1;
    return (struct v11_probe){a[0],a[1],a[2],a[3],k,k?a[4]:0};
}
int v11_choose(const struct v11_candidate *c,int n,const int *alive,int live,int method,int budget,
               const struct v11_probe *asked,int na,v11_probe_fn test,void *ctx,
               struct v11_probe *out,struct v11_search_stats *st){
    if(!c||!alive||!out||!st||!test||live<0||live>n||n>V11_CANDIDATES||
       na<0||na>V11_QUESTIONS||(!asked&&na)||budget<1||budget>64||method<0||method>2)return -1;
    *st=(struct v11_search_stats){0,0,0,live*(live-1)/2,0};
    int imm[32],ni=0;
    for(int i=0;i<live;i++){
        if(alive[i]<0||alive[i]>=n || c[alive[i]].p.n<0 || c[alive[i]].p.n>16)return -1;
        const struct v10_program *p=&c[alive[i]].p;
        for(int j=0;j<p->n&&ni<32;j++)if(p->rows[j][0]==V10_IMM){
            int v=p->rows[j][1],seen=0;
            for(int k=0;k<ni;k++)if(imm[k]==v)seen=1;
            if(!seen)imm[ni++]=v;
        }
    }
    if(live<2)return 0;
    struct v11_probe tried[64];
    unsigned seed=0x9e3779b9u+0x10001u*(unsigned)na,best_cost=0xffffffffu;
    for(int i=0;st->probes<budget && i<256;i++){
        struct v11_probe q=probe(i,method,&seed,imm,ni);
        int duplicate=0;
        for(int j=0;j<na;j++)if(same(&q,asked+j))duplicate=1;
        for(int j=0;j<st->probes;j++)if(same(&q,tried+j))duplicate=1;
        if(duplicate)continue;
        tried[st->probes++]=q;
        struct v11_result labels[V11_CANDIDATES];
        int counts[V11_CANDIDATES]={0},distinct=0,equal_pairs=0;
        for(int j=0;j<live;j++){
            struct v11_result v={0,0};
            int failed=test(ctx,alive[j],&q,&v);st->executions++;
            if(failed)return -1;
            if(v.status)v.value=0;
            int k=0;while(k<distinct && (labels[k].status!=v.status||labels[k].value!=v.value))k++;
            if(k==distinct)labels[distinct++]=v;
            equal_pairs+=counts[k]++;
        }
        int separated=st->live_pairs-equal_pairs;
        if(separated && (!st->separated_pairs || (method==2 && (separated>st->separated_pairs ||
                        (separated==st->separated_pairs && burden(q)<best_cost))))){
            *out=q;st->separated_pairs=separated;st->distinct=distinct;best_cost=burden(q);
        }
    }
    return st->separated_pairs>0;
}
