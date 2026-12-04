/* Host-only checked numerical execution for the search callback. The guest uses actual CPL3 trials. */
#include "../v11.h"
#include <limits.h>
static int evaluate(const struct v10_program *p,const int *f,const struct v10_program *other,int *out){
    if(!p||p->n<1||p->n>16)return 3;
    int v[16];
    for(int i=0;i<p->n;i++){
        const int *r=p->rows[i];int op=r[0],a=r[1],b=r[2],c=r[3];long long x;
        if(op>=1&&op<=4)x=f[op-1];
        else if(op==5)x=a;
        else if(op==12){
            if(!other||a!=0||b<0||b>=i||c<0||c>=i)return 4;
            int obs[4]={v[b],v[c],0,0},ret=0;int status=evaluate(other,obs,0,&ret);
            if(status)return status;
            x=ret;
        }else{
            if(a<0||a>=i||b<0||b>=i)return 4;
            switch(op){
            case 6:x=(long long)v[a]+v[b];break;
            case 7:x=(long long)v[a]-v[b];break;
            case 8:x=(long long)v[a]*v[b];break;
            case 9:x=v[a]<v[b];break;
            case 10:x=v[a]==v[b];break;
            case 11:if(c<0||c>=i)return 4;x=v[a]?v[b]:v[c];break;
            default:return 3;
            }
        }
        if(x<INT_MIN||x>INT_MAX)return 6;
        v[i]=(int)x;
    }
    *out=v[p->n-1];return 0;
}
struct context{const struct v11_candidate *c;const struct v10_program *other;};
static int observe(void *ctx,int i,const struct v11_probe *q,struct v11_result *r){
    struct context *s=ctx;int obs[4]={q->x,q->y,q->acc,q->last};
    r->status=evaluate(&s->c[i].p,obs,s->other,&r->value);
    if(!r->status&&q->kind){
        obs[0]=q->next;obs[q->kind==1?2:3]=r->value;
        r->status=evaluate(&s->c[i].p,obs,s->other,&r->value);
    }
    if(r->status)r->value=0;
    return 0;
}
int v11_host_choose(const struct v11_candidate *c,int n,const int *ids,int live,int method,int budget,
                    const struct v11_probe *asked,int na,const struct v10_program *other,
                    struct v11_probe *out,struct v11_search_stats *st){
    struct context ctx={c,other};
    return v11_choose(c,n,ids,live,method,budget,asked,na,observe,&ctx,out,st);
}
