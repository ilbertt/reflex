/* Compile the identical typed numerical constructors and beam archive for directed search.
   The original entry points remain separately linked for exact legacy controls. */
#define v12_propose v13_legacy_propose
#define v12_origin v13_origin
#define v12_ancestor v13_ancestor
#include "../../native_modality_v12/discovery/engine.c"
#undef v12_propose
#undef v12_origin
#undef v12_ancestor
#include "policy.h"
#include "platform.h"

struct action {struct v11_candidate c;struct v12_family f;float score;};
static int in_history(const struct v10_program *p,int t){
    for(int j=0;j<t;j++)if(history[j].n&&same(history+j,p))return 1;
    return 0;
}
static int emit_action(int t,int wave,int primitive,const struct v11_candidate *roots,int nr,
                       const struct ranked *elite,int ne,const int *lit,int nl,int mask,
                       unsigned *rng,struct action *a){
    a->c=(struct v11_candidate){.rank=t+1+rank_offset,.source=primitive?10:9};
    a->f=(struct v12_family){0};
    if(primitive){
        int arity=4+nl;
        int idx=(!wave&&t<arity)?t:arity+(draw(rng)%(unsigned)((wave?6:3)*arity*arity));
        a->f.method=11;a->f.node=idx;
        return grammar(&a->c.p,idx,lit,nl,mask,rng);
    }
    if(!nr)return 0;
    const struct v11_candidate *lhs=roots+draw(rng)%(unsigned)nr,*rhs=roots+draw(rng)%(unsigned)nr;
    if(ne&&t%3)lhs=&elite[draw(rng)%(unsigned)ne].c;
    a->f=(struct v12_family){t%11,lhs->source,lhs->rank,rhs->source,rhs->rank,-1,-1};
    return mutate(&a->c.p,lhs,rhs,&a->f,lit,nl,mask,rng);
}
int v13_propose(int mode,int control,const char *key,int wave,const struct v11_candidate *roots,int nr,
                const int *lit,int nl,int mask,const struct v12_label *lab,int nlab,v12_observe run,
                struct v11_candidate *out,int cap,struct v12_cost *work){
    *work=(struct v12_cost){0};attempted=0;rank_offset=wave?MAX_TRIES:0;
    unsigned rng=0x70b354f9u,replace_rng=0x411d23u;
    int count=0,ne=0,stale=0,multistart=mode==0&&control==4;
    struct ranked elite[ELITE];struct action queue[4];
    for(int i=0;i<nr&&!v13_stopped();i++){
        int exact;unsigned long long error;
        if(!grade(&roots[i].p,lab,nlab,run,0,work,&exact,&error))continue;
        retain(elite,&ne,roots[i],exact,error);
        if(nlab&&wave&&roots[i].source<=3&&exact==nlab&&
           (roots[i].source!=1||roots[i].rank>16)&&count<8&&!seen(out,count,&roots[i].p))out[count++]=roots[i];
    }
    int t=0,mixed=mode==3&&control==5;
    int proposed[2]={0},selected[2]={0},hits[2]={0};
    while(t<MAX_TRIES&&(count<cap||multistart)&&!v13_stopped()){
        int n=0,limit=multistart?1:4;
        /* Smoothed label-match yield. Keep at least one quarter of the draft slots
           for each source even when the other source has explained every label. */
        int grammar_yield=(1+hits[1])*(2+selected[0]);
        int edit_yield=(1+hits[0])*(2+selected[1]);
        int grammar_quarters=grammar_yield>edit_yield?3:grammar_yield<edit_yield?1:2;
        while(t<MAX_TRIES&&n<limit&&!v13_stopped()){
            int k=t++;work->attempts++;attempted=t;history[k].n=0;
            if(multistart&&k%128==0)rng=0x70b354f9u+0x9e3779b9u*(unsigned)(k/128);
            int primitive=(mode==0&&(!wave||!nr||k%4==0))||(mixed&&k%4<grammar_quarters);
            struct action *a=&queue[n];
            if(!emit_action(k,wave,primitive,roots,nr,elite,ne,lit,nl,mask,&rng,a)||
               !typed(&a->c.p,mask)||seen(roots,nr,&a->c.p)||in_history(&a->c.p,k))continue;
            history[k]=a->c.p;origins[k]=a->f;work->valid++;proposed[a->f.method==11]++;n++;
        }
        if(!n)continue;
        int best=0;int neural=mode>=2&&control!=1&&(mode==2||stale<3||(stale%3==0));
        int grammar=-1,edit=-1,score_count=0;
        for(int i=0;i<n;i++){
            if(queue[i].f.method==11){if(grammar<0)grammar=i;}
            else if(edit<0)edit=i;
        }
        if(mixed){
            int turn=(selected[0]+selected[1]+2)%4;
            int take_grammar=grammar>=0&&(edit<0||turn<grammar_quarters);
            neural=!take_grammar;best=take_grammar?grammar:edit;
        }
        u64 start=ticks();
        for(int i=0;i<n&&neural;i++){
            if(mixed&&queue[i].f.method==11)continue;
            queue[i].score=v13_score(key,&queue[i].c.p,&queue[i].f,lab,nlab,control);
            if(queue[i].score>queue[best].score)best=i;
            score_count++;
        }
        u64 policy_ticks=neural?ticks()-start:0;
        if(v13_tracing())for(int i=0;i<n;i++){
            const struct action *a=&queue[i];
            int option[]={t,i,n,best,neural,a->c.source,a->c.rank,a->f.method,a->f.left_source,a->f.left_rank,
                          a->f.right_source,a->f.right_rank,a->f.node,a->f.other,neural&&(!mixed||a->f.method!=11)?(int)(a->score*1024):0,a->c.p.n};
            vals("ACTION_OPTION",option,16);
            for(int j=0;j<a->c.p.n;j++)vals("OPTION_ROW",a->c.p.rows[j],4);
        }
        v13_policy_charge(policy_ticks,score_count,neural);
        struct action *a=&queue[best];int exact;unsigned long long error;
        if(!grade(&a->c.p,lab,nlab,run,0,work,&exact,&error))continue;
        retain(elite,&ne,a->c,exact,error);
        int hit=exact==nlab;stale=hit?0:stale+1;
        int family=a->f.method==11;selected[family]++;hits[family]+=hit;
        int receipt[]={a->c.rank,n,best,neural,a->f.method,a->f.left_source,a->f.left_rank,
                       a->f.right_source,a->f.right_rank,a->f.node,a->f.other,hit,nlab,stale,
                       neural?(int)(a->score*1024):0};
        vals("SEARCH_ACTION",receipt,15);
        if(!hit)continue;
        work->complete++;
        if(count<cap)out[count++]=a->c;
        else{
            unsigned k=draw(&replace_rng)%(unsigned)work->complete;
            if(k<(unsigned)cap)out[k]=a->c;
        }
    }
    int allocation[]={mode,control,proposed[0],proposed[1],selected[0],selected[1],hits[0],hits[1]};
    vals("SOURCE_ALLOCATION",allocation,8);
    return count;
}
static int equal_obs(struct v11_result a,struct v11_result b){
    return a.status==b.status && (a.status||a.value==b.value);
}
/* Try reachable changes to the common survivor's actual graph. The alternative must
   explain every answer already supplied, and every live candidate must agree at the new input. */
int v13_witness(const struct v11_candidate *pool,const int *alive,int n,const struct v12_label *lab,
                int nl,int mask,v12_observe run,struct v11_probe *q,int maxprobes,int adaptive){
    if(n<1||maxprobes<1)return 0;
    const struct v11_candidate *base=pool+alive[0];unsigned rng=0xc9a017u+nl;
    struct v11_probe probes[32];int used=0,lits[18]={0,1},nli=2;
    for(int j=0;j<base->p.n&&nli<18;j++)if(base->p.rows[j][0]==V10_IMM)lits[nli++]=base->p.rows[j][1];
    static const int bound[][6]={{0,0,-1,1,0,0},{1,1,7,-4,0,0},{-1,2,7,-5,1,3},
       {2,-1,-5,7,2,-3},{INT_MAX,1,-1,1,0,0},{INT_MIN,-1,1,-1,0,0},
       {INT_MAX,INT_MAX,-INT_MAX,1,0,0},{INT_MIN,INT_MAX,1,-1,0,0},{46341,46341,-1,1,0,0},
       {INT_MAX,0,INT_MIN,INT_MAX,2,-1},{1,-1,INT_MAX,INT_MIN,1,-1},{-2,3,7,5,0,0}};
    for(int i=0;i<32&&used<maxprobes;i++){
        struct v11_probe p;
        if(i<12)memcpy(&p,bound[i],sizeof(p));
        else if(i<12+nli){int v=lits[i-12];p=(struct v11_probe){v,v,3,-2,0,0};}
        else p=(struct v11_probe){(int)(draw(&rng)%31)-15,(int)(draw(&rng)%31)-15,5,-2,0,0};
        int repeat=0;
        for(int j=0;j<nl;j++)if(!memcmp(&p,&lab[j].q,sizeof(p)))repeat=1;
        for(int j=0;j<used;j++)if(!memcmp(&p,&probes[j],sizeof(p)))repeat=1;
        if(!repeat)probes[used++]=p;
    }
    struct v11_result agreed[32];int consensus[32]={0};
    for(int i=0;i<used&&!v13_stopped();i++){
        if(run(0,&base->p,probes+i,agreed+i))continue;
        consensus[i]=1;
        for(int j=1;j<n;j++){
            struct v11_result got={0};
            if(run(0,&pool[alive[j]].p,probes+i,&got)||!equal_obs(got,agreed[i])){consensus[i]=0;break;}
        }
    }
    int families[]={4,3,1,2,9,0,10,5,6,7,8};
    for(int k=0;k<(adaptive?24:48)&&!v13_stopped();k++){
        struct v12_family f={.method=families[k%11]};struct v10_program alt={0};
        const struct v11_candidate *donor=pool+alive[draw(&rng)%(unsigned)n];
        if(!mutate(&alt,base,donor,&f,lits,nli,mask,&rng)||!typed(&alt,mask)||same(&alt,&base->p))continue;
        int consistent=1;
        for(int j=0;j<nl;j++){
            struct v11_result got={0};
            if(run(0,&alt,&lab[j].q,&got)||!equal_obs(got,lab[j].r)){consistent=0;break;}
        }
        if(!consistent)continue;
        for(int i=0;i<used&&!v13_stopped();i++)if(consensus[i]){
            struct v11_result got={0};
            if(run(0,&alt,probes+i,&got)||equal_obs(got,agreed[i]))continue;
            *q=probes[i];
            int receipt[]={alive[0],n,f.method,f.node,f.other,i,agreed[i].status,agreed[i].value,got.status,got.value,nl,alt.n};
            vals("COUNTERFACT",receipt,12);
            for(int j=0;j<alt.n;j++)vals("COUNTERFACT_ROW",alt.rows[j],4);
            return 1;
        }
    }
    return 0;
}
