/* Version space, typed human answers and committed object memory. No reference evaluator. */
#include "session.h"
enum level { ABSENT, GENERATED, EXAMPLE_TESTED, CONFIRMED, INVALIDATED, SUPERSEDED };
enum stage { IDLE, WAITING, ACCEPTABLE, EXHAUSTED };
struct label {struct v11_probe q;struct v11_result r;};
struct record {
    int level,revision,nlabels,source,rank,dependency[V10_SLOTS],dependency_last[V10_SLOTS];
    char key[V10_LINE+1];
    struct v10_program p;
    struct label labels[V11_QUESTIONS];
};
static struct record live[V10_SLOTS],history[V10_SLOTS];
static struct {
    int slot,revision,phase,n,wave,winner,nlabels,issued,asked_valid,stage;
    int review,review_asked;
    int dep[V10_SLOTS],dep_last[V10_SLOTS],survivors[V11_CANDIDATES],remaining;
    u64 calls,cycles;
    char key[V10_LINE+1];
    struct label labels[V11_QUESTIONS];
    struct v11_probe next;
    struct v11_candidate c[V11_CANDIDATES];
} draft;
static struct v11_candidate incoming[32];
static int verbose,forwards,reuses,review_mode;
extern void v11_gen_profile(u64 *) __attribute__((weak));

static void copytext(char *out,const char *text){
    unsigned n=0;while(text[n] && n<V10_LINE){out[n]=text[n];n++;}out[n]=0;
}
static void emit_labels(const struct label *q,int n){
    for(int i=0;i<n;i++){
        int r[]={i,q[i].q.x,q[i].q.y,q[i].q.acc,q[i].q.last,q[i].q.kind,q[i].q.next,q[i].r.status,q[i].r.value};
        vals("CONSTRAINT",r,9);
    }
}
static int uses_last(int s){
    const struct v10_program *p=v10_current_program(s);
    if(p)for(int i=0;i<p->n;i++)if(p->rows[i][0]==V10_LAST)return 1;
    return 0;
}
int v11_allowed(int s){
    if((unsigned)s>=V10_SLOTS || live[s].level!=CONFIRMED || live[s].revision!=v10_revision(s))return 0;
    for(int j=0;j<V10_SLOTS;j++)if(live[s].dependency[j] &&
        (live[s].dependency[j]!=v10_revision(j) || live[j].level!=CONFIRMED || (uses_last(j) && live[s].dependency_last[j]!=v11_last(j))))return 0;
    return 1;
}
static int dep_check(const struct v10_program *p,int capture){
    if(p->n<1||p->n>V10_ROWS)return QUOTA;
    for(int i=0;i<p->n;i++)if(p->rows[i][0]==V10_CALL){
        int j=p->rows[i][1];
        if((unsigned)j>=V10_SLOTS||j==draft.slot||!v11_allowed(j))return HANDLE;
        if(!capture && draft.dep[j]!=v10_revision(j))return STALE;
        if(!capture && uses_last(j) && draft.dep_last[j]!=v11_last(j))return STALE;
    }
    return OK;
}
static int same_result(struct v11_result a,struct v11_result b){
    return a.status==b.status && (a.status==V10_OVERFLOW || a.value==b.value);
}
static int isolated(const struct v10_program *p,const struct v11_probe *q,struct v11_result *r){
    int s=draft.slot,rev=draft.revision,a=0;
    if(v10_revision(s)!=rev || dep_check(p,0))return -1;
    int status=v10_trial(s,rev,p,q->x,q->y,q->acc,q->last,&a);
    if(!status && q->kind){
        int acc=q->kind==1?a:q->acc;
        int last=q->kind==2?a:q->last;
        status=v10_trial(s,rev,p,q->next,q->y,acc,last,&a);
    }
    r->status=status;r->value=status?0:a;
    return status==OK || status==V10_OVERFLOW?0:-1;
}
static int probe(void *ctx,int id,const struct v11_probe *q,struct v11_result *r){
    (void)ctx;
    if((unsigned)id>=(unsigned)draft.n)return -1;
    u64 start=ticks();
    int status=isolated(&draft.c[id].p,q,r);
    u64 cost=ticks()-start;
    draft.calls++;draft.cycles+=cost;
    if(verbose){
        int v[]={id,q->x,q->y,q->acc,q->last,q->kind,q->next,r->status,r->value,status};
        vals("TRIAL",v,10);value64("TRIAL_TICKS",cost);
    }
    return status;
}
static int matches(int id){
    for(int j=0;j<draft.nlabels;j++){
        struct v11_result got={0};
        if(probe(0,id,&draft.labels[j].q,&got)||!same_result(got,draft.labels[j].r))return 0;
    }
    return !dep_check(&draft.c[id].p,0);
}
int v11_observations(int out[3][6]){
    int count=0;
    for(int i=0;i<draft.nlabels;i++){
        const struct label *l=&draft.labels[i];
        if(l->q.kind==0){
            int r[]={l->q.x,l->q.y,l->q.acc,l->q.last,l->r.status,l->r.value};
            memcpy(out[count++],r,sizeof(r));
        }
    }
    return count;
}
static void generate(int wave){
    int cap=wave?32:16;
    memset(incoming,0,sizeof(incoming));
    u64 begin=ticks();
    int n=v11_generate(draft.key,draft.slot,wave,incoming,cap);
    u64 cost=ticks()-begin,stats[6]={0};
    if(v11_gen_profile)v11_gen_profile(stats);
    forwards+=(int)stats[1];
    int g[]={wave,n,cap,(int)stats[0],(int)stats[1],(int)stats[2]};
    vals("GENERATE",g,6);value64("GEN_TICKS",cost);
    int work[]={(int)stats[4],(int)stats[5]};vals("GEN_WORK",work,2);
    draft.wave=wave;
    if(n<0||n>cap)return;
    for(int i=0;i<n && draft.n<V11_CANDIDATES;i++){
        const struct v11_candidate *c=&incoming[i];
        int rc=dep_check(&c->p,1);
        if(!rc)rc=v10_validate(draft.slot,draft.revision,&c->p);
        int duplicate=-1;
        if(!rc)for(int j=0;j<draft.n;j++)if(draft.c[j].p.n==c->p.n &&
            !memcmp(draft.c[j].p.rows,c->p.rows,(unsigned)c->p.n*sizeof(c->p.rows[0]))){duplicate=j;break;}
        if(rc || duplicate>=0){int skip[]={wave,i,c->source,c->rank,rc,duplicate};vals("SKIP",skip,6);continue;}
        int index=draft.n++;draft.c[index]=*c;
        int receipt[]={index,c->source,c->rank,c->p.n};vals("CANDIDATE",receipt,4);
        for(int j=0;j<c->p.n;j++)vals("ROW",c->p.rows[j],4);
    }
}
static int abstain(int reason){
    draft.stage=EXHAUSTED;draft.winner=-1;draft.asked_valid=0;
    vals("ABSTAIN",&reason,1);return V10_CLARIFY;
}
static int advance(void){
    if(draft.revision!=v10_revision(draft.slot))return abstain(STALE);
    draft.winner=-1;draft.asked_valid=0;
    for(;;){
        draft.remaining=0;
        for(int i=0;i<draft.n;i++)if(matches(i))draft.survivors[draft.remaining++]=i;
        if(draft.remaining || draft.wave==1)break;
        generate(1);
    }
    vals("SURVIVORS",draft.survivors,draft.remaining);
    if(!draft.remaining)return abstain(HANDLE);
    struct v11_probe asked[V11_QUESTIONS],q={2,3,7,5,0,0};
    struct v11_search_stats stats={0};
    for(int i=0;i<draft.nlabels;i++)asked[i]=draft.labels[i].q;
    int found=0;
    if(draft.remaining>1)
        found=v11_choose(draft.c,draft.n,draft.survivors,draft.remaining,2,32,asked,draft.nlabels,probe,0,&q,&stats);
    int st[]={stats.probes,stats.executions,stats.separated_pairs,stats.live_pairs,stats.distinct};
    vals("SEARCH",st,5);value64("CUMULATIVE_TRIAL_TICKS",draft.cycles);
    if(found<0)return abstain(MALFORMED);
    int review=draft.review && !draft.review_asked && !found && draft.nlabels>0 &&
               draft.issued<V11_QUESTIONS && draft.nlabels<V11_QUESTIONS;
    if(review){
        q=(struct v11_probe){-3,5,11,-7,0,0};
        for(int i=0;i<draft.nlabels;i++){
            if(!memcmp(&asked[i],&q,sizeof(q))){
                q=(struct v11_probe){4,-2,7,-5,2,-3};break;
            }
        }
        draft.review_asked=1;
        vals("REVIEW_PROBE",&draft.nlabels,1);
    }
    if(found || draft.nlabels==0 || review){
        if(draft.issued>=V11_QUESTIONS||draft.nlabels>=V11_QUESTIONS)return abstain(QUOTA);
        if(!found && !review)q=(struct v11_probe){2,3,7,5,0,0};
        draft.next=q;draft.asked_valid=1;draft.stage=WAITING;draft.issued++;
        int out[]={draft.nlabels,q.x,q.y,q.acc,q.last,q.kind,q.next};vals("QUESTION",out,7);
    }else{
        int w=draft.survivors[0];
        draft.winner=w;draft.stage=ACCEPTABLE;
        int out[]={w,draft.c[w].source,draft.c[w].rank,draft.nlabels};vals("READY",out,4);
    }
    return OK;
}
static void begin(int slot,const char *text,int inherit){
    memset(&draft,0,sizeof(draft));draft.slot=slot;draft.revision=v10_revision(slot);draft.winner=-1;
    draft.review=review_mode;
    copytext(draft.key,text);
    for(int i=0;i<V10_SLOTS;i++){draft.dep[i]=v10_revision(i);draft.dep_last[i]=v11_last(i);}
    if(inherit){
        draft.nlabels=live[slot].nlabels;
        memcpy(draft.labels,live[slot].labels,(unsigned)draft.nlabels*sizeof(struct label));
    }
}
static int replay_record(int slot,const struct record *rec){
    for(int j=0;j<V10_SLOTS;j++)if(rec->dependency[j] &&
       (rec->dependency[j]!=v10_revision(j)||!v11_allowed(j)||(uses_last(j) && rec->dependency_last[j]!=v11_last(j))))return 0;
    int rev=v10_revision(slot);
    for(int j=0;j<rec->nlabels;j++){
        const struct label *l=&rec->labels[j];struct v11_result got={0};
        int val=0;
        int rc=v10_trial(slot,rev,&rec->p,l->q.x,l->q.y,l->q.acc,l->q.last,&val);
        if(!rc&&l->q.kind)rc=v10_trial(slot,rev,&rec->p,l->q.next,l->q.y,
            l->q.kind==1?val:l->q.acc,l->q.kind==2?val:l->q.last,&val);
        got.status=rc;got.value=rc?0:val;
        if((rc!=OK&&rc!=V10_OVERFLOW)||!same_result(got,l->r))return 0;
    }
    return 1;
}
int v11_start(int slot,const char *text,int replace){
    if(!text||!*text||strlen(text)>V10_LINE)return MALFORMED;
    if(!replace && v11_allowed(slot)&&equal(text,live[slot].key) && replay_record(slot,&live[slot])){
        memset(&draft,0,sizeof(draft));reuses++;
        int r[]={slot,v10_revision(slot)};vals("REUSE",r,2);return OK;
    }
    begin(slot,text,!replace && live[slot].nlabels);
    generate(0);return advance();
}
static void invalidate(int s){
    if(live[s].level==CONFIRMED){
        live[s].level=INVALIDATED;v11_deactivate(s);live[s].revision=v10_revision(s);
        int row[]={s,live[s].revision};vals("INVALIDATED",row,2);
    }
}
static int to_draft(int s){
    if(draft.stage!=IDLE && draft.slot==s)return OK;
    if(live[s].level!=CONFIRMED && live[s].level!=INVALIDATED)return HANDLE;
    begin(s,live[s].key,1);
    generate(0);return OK;
}
static void check_contradiction(int s,const struct label *l){
    // Changing the purpose via /replace starts a separate constraint set.
    if(live[s].level==CONFIRMED && equal(draft.key,live[s].key)){
        struct v11_result res={0};
        if(isolated(&live[s].p,&l->q,&res)||!same_result(res,l->r)){
            invalidate(s);draft.revision=v10_revision(s);
            for(int j=0;j<V10_SLOTS;j++)draft.dep[j]=v10_revision(j);
        }
    }
    if(live[s].level==INVALIDATED && equal(draft.key,live[s].key)){
        live[s].nlabels=draft.nlabels;
        memcpy(live[s].labels,draft.labels,(unsigned)draft.nlabels*sizeof(struct label));
    }
}
int v11_answer(int s,int index,int status,int value,int correcting){
    if(status!=OK&&status!=V10_OVERFLOW)return TYPE;
    if(correcting){
        int rc=to_draft(s);if(rc)return rc;
        if(index<0||index>=draft.nlabels)return HANDLE;
        draft.labels[index].r=(struct v11_result){status,status?0:value};
        check_contradiction(s,draft.labels+index);
    } else{
        if(draft.stage!=WAITING || draft.slot!=s || !draft.asked_valid)return STALE;
        if(draft.nlabels>=V11_QUESTIONS)return QUOTA;
        int i=draft.nlabels++;
        draft.labels[i]=(struct label){draft.next,{status,status?0:value}};
        check_contradiction(s,draft.labels+i);
    }
    return advance();
}
int v11_constraint(int s,const struct v11_probe *q,int status,int value){
    if(status!=OK && status!=V10_OVERFLOW)return TYPE;
    if(q->kind<0||q->kind>2)return TYPE;
    int rc=to_draft(s);if(rc)return rc;
    for(int i=0;i<draft.nlabels;i++)if(!memcmp(q,&draft.labels[i].q,sizeof(*q)))return v11_answer(s,i,status,value,1);
    if(draft.nlabels>=V11_QUESTIONS)return QUOTA;
    int i=draft.nlabels++;
    draft.labels[i]=(struct label){*q,{status,status?0:value}};
    check_contradiction(s,draft.labels+i);
    return advance();
}
int v11_confirm(int s){
    if(draft.stage!=ACCEPTABLE || draft.slot!=s || !draft.nlabels || draft.winner<0)return STALE;
    int id=draft.winner;
    if(draft.revision!=v10_revision(s) || !matches(id))return abstain(STALE);
    struct record candidate={0};
    candidate.level=CONFIRMED;candidate.nlabels=draft.nlabels;candidate.p=draft.c[id].p;
    candidate.source=draft.c[id].source;candidate.rank=draft.c[id].rank;
    memcpy(candidate.labels,draft.labels,(unsigned)draft.nlabels*sizeof(struct label));
    copytext(candidate.key,draft.key);
    for(int i=0;i<candidate.p.n;i++)if(candidate.p.rows[i][0]==V10_CALL){
        int j=candidate.p.rows[i][1];candidate.dependency[j]=v10_revision(j);candidate.dependency_last[j]=v11_last(j);
    }
    int rc=v10_install(s,draft.revision,&candidate.p);
    if(rc)return rc;
    if(live[s].level){history[s]=live[s];if(history[s].level==CONFIRMED)history[s].level=SUPERSEDED;}
    candidate.revision=v10_revision(s);live[s]=candidate;
    int a[]={s,candidate.revision,id,candidate.nlabels};vals("INSTALL",a,4);
    memset(&draft,0,sizeof(draft));return OK;
}
int v11_rollback(int s){
    if(history[s].level!=SUPERSEDED||!replay_record(s,&history[s]))return STALE;
    if(live[s].level==INVALIDATED && equal(live[s].key,history[s].key))return STALE;
    struct record old=history[s];
    int rc=v10_install(s,v10_revision(s),&old.p);
    if(rc)return rc;
    history[s]=live[s];
    if(history[s].level==CONFIRMED)history[s].level=SUPERSEDED;
    old.revision=v10_revision(s);old.level=CONFIRMED;live[s]=old;
    memset(&draft,0,sizeof(draft));
    int row[]={s,old.revision};vals("ROLLBACK",row,2);return OK;
}
int v11_revoke(int s){
    if(live[s].level!=CONFIRMED)return HANDLE;
    invalidate(s);memset(&draft,0,sizeof(draft));return OK;
}
void v11_memory(int s){
    int row[]={s,live[s].level,live[s].revision,live[s].nlabels,live[s].source,live[s].rank,
               history[s].level,history[s].revision,v11_allowed(s)};
    vals("MEMORY_OBJECT",row,9);emit_labels(live[s].labels,live[s].nlabels);
    int d[]={draft.slot,draft.stage,draft.n,draft.remaining,draft.nlabels,draft.issued,draft.winner,
             draft.stage==IDLE?ABSENT:(draft.nlabels?EXAMPLE_TESTED:GENERATED)};
    vals("DRAFT",d,8);
    if(draft.stage!=IDLE && draft.slot==s)emit_labels(draft.labels,draft.nlabels);
}
void v11_reset(void){
    memset(&draft,0,sizeof(draft));memset(live,0,sizeof(live));memset(history,0,sizeof(history));forwards=0;reuses=0;review_mode=0;
    if(v11_reset_model)v11_reset_model();
}
void v11_cancel(int s){if(draft.slot==s)memset(&draft,0,sizeof(draft));}
void v11_trace(int on){verbose=!!on;}
int v11_forwards(void){return forwards;}
int v11_reuses(void){return reuses;}

void v11_storage(void){
    int a[]={sizeof(live),sizeof(history),sizeof(draft),sizeof(incoming)}; vals("V11_STORAGE",a,4);
}

void v11_review(int enabled){review_mode=!!enabled;vals("REVIEW",&review_mode,1);}
