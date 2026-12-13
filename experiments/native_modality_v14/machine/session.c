/* Version space, typed human answers and committed object memory. No reference evaluator. */
#include "session.h"
#include "discovery.h"
#include "notebook.h"
#include "../guidance/policy.h"
enum level { ABSENT, GENERATED, EXAMPLE_TESTED, CONFIRMED, INVALIDATED, SUPERSEDED };
enum stage { IDLE, WAITING, ACCEPTABLE, EXHAUSTED };

struct record {
    int level,revision,nlabels,source,rank,dependency[V10_SLOTS],dependency_last[V10_SLOTS];
    char key[V10_LINE+1];
    struct v10_program p;
    struct v12_label labels[V11_QUESTIONS];
};
static struct record live[V10_SLOTS],history[V10_SLOTS];
static struct {
    int slot,revision,phase,n,wave,winner,nlabels,issued,asked_valid,stage;
    int review,review_asked,policy;
    int dep[V10_SLOTS],dep_last[V10_SLOTS],survivors[V11_CANDIDATES],remaining;
    u64 calls,cycles;
    char key[V10_LINE+1];
    struct v12_label labels[V11_QUESTIONS];
    struct v11_probe next;
    struct v11_candidate c[V11_CANDIDATES];
} draft;
static struct v11_candidate incoming[32];
static int verbose,forwards,reuses,review_mode,policy_mode=5,suppress_labels;
static struct v11_candidate roots[96];
static int compact_only;
int v14_compact(int mode){
    if((unsigned)mode>1)return MALFORMED;
    compact_only=mode;vals("COMPACT",&mode,1);return OK;
}
static int synth_mode=-1,ask_mode=3,control_mode,limit_exec=10000,limit_ms;
static struct {
    u64 active,resumed,policy,verify;
    int executions,expired,scores,decisions,guided,ordered;
} meter;
static u64 active_time(void){return meter.active+(meter.resumed?ticks()-meter.resumed:0);}
static void start_clock(void){if(synth_mode>=0&&!meter.resumed)meter.resumed=ticks();}
static void stop_clock(void){if(meter.resumed){meter.active+=ticks()-meter.resumed;meter.resumed=0;}}
int v13_stopped(void){
    if(synth_mode<0)return 0;
    if(limit_ms&&active_time()>=(u64)limit_ms*tsc_ms)meter.expired|=2;
    return meter.expired;
}
int v13_tracing(void){return verbose;}
int v13_commit_guard(void){return meter.resumed?v13_stopped():0;}
extern int v13_install(int,int,const struct v10_program *);
static int charge(void){
    if(synth_mode<0)return 1;
    if(meter.executions>=limit_exec)meter.expired|=1;
    if(v13_stopped())return 0;
    meter.executions++;return 1;
}
void v13_policy_charge(u64 elapsed,int scores,int neural){
    meter.policy+=elapsed;meter.scores+=scores;meter.decisions++;
    if(neural)meter.guided++;else meter.ordered++;
}
static int checking;
int v14_trial_charge(void){return !checking||charge();}
static int callable_mask(void){
    if(synth_mode>=0&&v12_memo_mode()<2)return 0;
    int mask=0;for(int j=0;j<V10_SLOTS;j++)if(j!=draft.slot&&v11_allowed(j))mask|=1<<j;
    return mask;
}
extern int v11_parent(int,int,struct v10_program *) __attribute__((weak));
extern int v9_objects(const char *,int (*)[4],int) __attribute__((weak));
extern void v11_gen_profile(u64 *) __attribute__((weak));

static void copytext(char *out,const char *text){
    unsigned n=0;while(text[n] && n<V10_LINE){out[n]=text[n];n++;}out[n]=0;
}
static void emit_labels(const struct v12_label *q,int n){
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
        if(synth_mode>=0&&v12_memo_mode()<2)return HANDLE;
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
    if(!charge())return -1;
    int status=v10_trial(s,rev,p,q->x,q->y,q->acc,q->last,&a);
    if(!status && q->kind){
        if(!charge())return -1;
        int acc=q->kind==1?a:q->acc;
        int last=q->kind==2?a:q->last;
        status=v10_trial(s,rev,p,q->next,q->y,acc,last,&a);
    }
    r->status=status;r->value=status?0:a;
    return status==OK || status==V10_OVERFLOW?0:-1;
}
static int probe(void *ctx,int id,const struct v11_probe *q,struct v11_result *r){
    (void)ctx;
    if((unsigned)id>=(unsigned)draft.n || (draft.policy>=2 && draft.calls>=10000))return -1;
    u64 start=ticks();
    int status=isolated(&draft.c[id].p,q,r);
    u64 cost=ticks()-start;
    draft.calls++;draft.cycles+=cost;meter.verify+=cost;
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
    if(suppress_labels)return 0;
    int count=0;
    for(int i=0;i<draft.nlabels;i++){
        const struct v12_label *l=&draft.labels[i];
        if(l->q.kind==0){
            int r[]={l->q.x,l->q.y,l->q.acc,l->q.last,l->r.status,l->r.value};
            memcpy(out[count++],r,sizeof(r));
        }
    }
    return count;
}
static int repair_trial(void *unused,const struct v10_program *p,const struct v11_probe *q,struct v11_result *ret){
    (void)unused;
    if(draft.calls>=10000)return -1;
    u64 t=ticks();int rc=isolated(p,q,ret);draft.calls++;u64 elapsed=ticks()-t;draft.cycles+=elapsed;meter.verify+=elapsed;
    return rc;
}
/* Extract explicit integer parameters with the same lexical capability as
   neural heads. Digit-bearing spans take precedence over spelled numbers
   (which often describe arity). No prompt or operator matching. */
int v14_parameters(int *out,int cap){
    int obs[48][4],obj=v9_objects?v9_objects(draft.key,obs,48):0,n=0;
    for(int pass=0;pass<2;pass++)for(int j=0;j<obj&&n<cap;j++)if(obs[j][0]==1&&obs[j][2]>=0){
        int digits=0,seen=0;
        for(int i=obs[j][2];i<obs[j][3];i++)if(draft.key[i]>='0'&&draft.key[i]<='9')digits=1;
        if(digits==pass)continue;
        for(int i=0;i<n;i++)if(out[i]==obs[j][1])seen=1;
        if(!seen)out[n++]=obs[j][1];
    }
    return n;
}
/* Rank only well-typed proposals. Canonicalize handles by first use even
   under the legacy head. Exact caller slot indices never enter these scores. */
int v14_rank_memory(const struct v11_candidate *pool,int count,int *order,int phase,int wave){
    for(int i=0;i<count;i++)order[i]=i;
    if(v12_memo_mode()!=4||synth_mode<2||control_mode==1||!count||count>128)return 0;
    float score[128];int n=0;
    u64 t=ticks();
    for(;n<count&&!v13_stopped();n++){
        struct v10_program p=pool[n].p;
        int handles[V10_SLOTS]={0},next=0;
        for(int j=0;j<p.n;j++)if(p.rows[j][0]==V10_CALL){
            int s=p.rows[j][1];
            if(!handles[s])handles[s]=++next;
            p.rows[j][1]=handles[s]-1;
        }
        score[n]=v13_score(draft.key,&p,0,draft.labels,draft.nlabels,control_mode);
        int j=n;
        while(j&&score[order[j-1]]<score[n]){order[j]=order[j-1];j--;}
        order[j]=n;
    }
    u64 elapsed=ticks()-t;
    v13_policy_charge(elapsed,n,1);
    int meta[]={phase,wave,n,draft.nlabels};vals("MEMORY_POLICY",meta,4);
    value64("MEMORY_TICKS",elapsed);
    for(int j=0;j<n;j++){
        int i=order[j];
        int row[]={phase,wave,i,n,j,(int)(score[i]*1024),pool[i].source,pool[i].rank};
        vals("MEMORY_OPTION",row,8);
        if(verbose)for(int r=0;r<pool[i].p.n;r++)vals("MEMORY_ROW",pool[i].p.rows[r],4);
    }
    return 1;
}
int v14_match_route(const struct v10_program *p){
    for(int i=0;i<draft.nlabels;i++){
        struct v11_result got={0};
        if(repair_trial(0,p,&draft.labels[i].q,&got)||!same_result(got,draft.labels[i].r))return 0;
    }
    return 1;
}
static void generate(int wave){
    int cap=wave?32:16,policy=draft.policy,n=0;u64 begin=ticks(),stats[6]={0},head=0;
    struct v12_cost work={0};
    memset(incoming,0,sizeof(incoming));
    if(v13_stopped()){draft.wave=wave;return;}
    if(wave&&compact_only&&policy<3){n=0;}
    else if(policy<3 || (!wave&&policy!=6)){
        u64 start=ticks();n=v11_generate(draft.key,draft.slot,wave,incoming,cap);head=ticks()-start;
        if(v11_gen_profile)v11_gen_profile(stats);
    }else{
        int nr=0;
        for(int i=0;i<draft.n && nr<96;i++)roots[nr++]=draft.c[i];
        if(wave&&policy!=6&&!compact_only){
            /* Fetch fresh direct numeric heads, without asking the v11 emitter to
               enumerate repairs or evaluate an unreported semantic feedback budget. */
            suppress_labels=1;
            u64 start=ticks();v11_generate(draft.key,draft.slot,1,incoming,1);head=ticks()-start;
            suppress_labels=0;
            if(v11_gen_profile)v11_gen_profile(stats);
            if(v11_parent)for(int r=1;r<=32;r++)for(int src=2;src<=3&&nr<96;src++){
                struct v10_program code={0};
                if(v11_parent(src,r,&code)&&code.n)roots[nr++]=(struct v11_candidate){code,src,r};
            }
        }
        int lit[32]={0,1},nl=2,obs[48][4],obj=v9_objects?v9_objects(draft.key,obs,48):0;
        for(int j=0;j<obj&&nl<32;j++)if(obs[j][0]==1&&obs[j][2]>=0){
            int seen=0;for(int z=0;z<nl;z++)if(lit[z]==obs[j][1])seen=1;
            if(!seen)lit[nl++]=obs[j][1];
        }
        int mask=callable_mask();
        if(synth_mode>=2||(synth_mode==0&&control_mode==4))
            n=v13_propose(synth_mode,control_mode,draft.key,wave,roots,nr,lit,nl,mask,draft.labels,draft.nlabels,repair_trial,incoming,cap,&work);
        else n=v12_propose(policy,wave,roots,nr,lit,nl,mask,draft.labels,draft.nlabels,repair_trial,0,incoming,cap,&work);
        int cost[]={policy,wave,work.attempts,work.valid,work.trials,work.complete,n};
        vals("CONSTRUCTION",cost,7);
    }
    if(((synth_mode>=0&&v12_memo_mode()>=3)||(synth_mode<0&&policy>=2&&policy<=5&&v12_memo_mode()==3)))n=v12_augment(draft.slot,wave,incoming,n,cap);
    forwards+=(int)stats[1];
    int g[]={wave,n,cap,(int)stats[0],(int)stats[1],(int)stats[2]};
    vals("GENERATE",g,6);value64("GEN_TICKS",ticks()-begin);value64("HEAD_TICKS",head);
    int model_work[]={(int)stats[4],(int)stats[5]};vals("GEN_WORK",model_work,2);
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
        struct v12_family origin;
        if(c->source>=7&&c->source<=10&&((synth_mode>=2||(synth_mode==0&&control_mode==4))?v13_origin(c->rank,&origin):v12_origin(c->rank,&origin))){
            int o[]={index,c->source,c->rank,origin.method,origin.left_source,origin.left_rank,
                origin.right_source,origin.right_rank,origin.node,origin.other};vals("ORIGIN",o,10);
        }
        int receipt[]={index,c->source,c->rank,c->p.n};vals("CANDIDATE",receipt,4);
        for(int j=0;j<c->p.n;j++)vals("ROW",c->p.rows[j],4);
    }
}
static void final_work(void){
    int work[]={draft.policy,(int)draft.calls,draft.issued,draft.n};
    if(synth_mode>=0){
        v13_stopped();stop_clock();
        int cap[]={meter.executions,limit_exec,limit_ms,meter.expired};
        vals("BUDGET_WORK",cap,4);value64("ACTIVE_TICKS",meter.active);
        value64("VERIFY_TICKS",meter.verify);value64("POLICY_TICKS",meter.policy);
        value64("OVERSHOOT_TICKS",limit_ms&&meter.active>(u64)limit_ms*tsc_ms?meter.active-(u64)limit_ms*tsc_ms:0);
        int a[]={meter.scores,meter.decisions,meter.guided,meter.ordered};vals("ACTION_COUNTS",a,4);
    }
    vals("FINAL_WORK",work,4);value64("FINAL_TRIAL_TICKS",draft.cycles);
}
static int abstain(int reason){
    final_work();
    draft.stage=EXHAUSTED;draft.winner=-1;draft.asked_valid=0;
    vals("ABSTAIN",&reason,1);return V10_CLARIFY;
}
static void survivors(void){
    draft.remaining=0;
    for(int i=0;i<draft.n;i++)if(matches(i))draft.survivors[draft.remaining++]=i;
}
static int search(struct v11_probe *q,const struct v11_probe *asked,int budget,int challenge,
                  struct v11_search_stats *s,int *review){
    if(budget<1)return 0;
    if(synth_mode>=0)return v12_choose(draft.c,draft.n,draft.survivors,draft.remaining,asked,draft.nlabels,
            budget,challenge&&ask_mode==2,probe,0,q,s,review);
    if(draft.policy==2 || draft.policy==5 || draft.policy==6)
        return v12_choose(draft.c,draft.n,draft.survivors,draft.remaining,asked,draft.nlabels,
            budget,challenge,probe,0,q,s,review);
    if(draft.remaining<2)return 0;
    return v11_choose(draft.c,draft.n,draft.survivors,draft.remaining,2,budget,asked,draft.nlabels,probe,0,q,s);
}
static int advance(void){
    if(v13_stopped())return abstain(QUOTA);
    if(draft.revision!=v10_revision(draft.slot))return abstain(STALE);
    draft.winner=-1;draft.asked_valid=0;
    for(;;){
        survivors();
        if(draft.remaining || draft.wave==1)break;
        generate(1);
    }
    vals("SURVIVORS",draft.survivors,draft.remaining);
    if(!draft.remaining)return abstain(HANDLE);
    struct v11_probe asked[V11_QUESTIONS],q={2,3,7,5,0,0};
    struct v11_search_stats stats={0};
    for(int i=0;i<draft.nlabels;i++)asked[i]=draft.labels[i].q;
    int want_review=!draft.review_asked && draft.nlabels>0 && draft.issued<V11_QUESTIONS &&
        draft.nlabels<V11_QUESTIONS;
    int structural=(draft.policy==3||draft.policy==5||draft.policy==6) && !draft.wave && draft.nlabels>0;
    int review=0,expanded=0;
    /* Reserve probe capacity and a reply for a witnessed shared assumption. */
    int counter=synth_mode>=0&&want_review&&ask_mode>=3;
    int split_limit=counter?16:32;
    int found=search(&q,asked,structural?split_limit/2:split_limit,!structural&&want_review,&stats,&review);
    if(found<0)return abstain(MALFORMED);
    if(!found && structural){
        /* Split one 32-probe decision across the original and expanded populations. */
        int used=stats.probes,trials=stats.executions;
        generate(1);expanded=1;survivors();vals("SURVIVORS",draft.survivors,draft.remaining);
        if(!draft.remaining)return abstain(HANDLE);
        stats=(struct v11_search_stats){0};
        found=search(&q,asked,split_limit-used,want_review,&stats,&review);
        stats.probes+=used;stats.executions+=trials;
    }
    int st[]={stats.probes,stats.executions,stats.separated_pairs,stats.live_pairs,stats.distinct};
    vals("SEARCH",st,5);value64("CUMULATIVE_TRIAL_TICKS",draft.cycles);
    if(found<0)return abstain(MALFORMED);
    if(v13_stopped())return abstain(QUOTA);
    int reserve=ask_mode==3&&(draft.issued==2||!found);
    int adaptive=ask_mode==4&&!found;
    if(counter&&(reserve||adaptive)){
        if(v13_witness(draft.c,draft.survivors,draft.remaining,draft.labels,draft.nlabels,callable_mask(),repair_trial,&q,32-stats.probes,adaptive)){
            found=review=1;
        }
    }
    if(v13_stopped())return abstain(QUOTA);
    if(((synth_mode<0&&draft.policy<2&&draft.review)||(synth_mode>=0&&ask_mode==1)) && !found && want_review){
        review=1;q=(struct v11_probe){-3,5,11,-7,0,0};
        for(int i=0;i<draft.nlabels;i++){
            if(!memcmp(&asked[i],&q,sizeof(q))){q=(struct v11_probe){4,-2,7,-5,2,-3};break;}
        }
    }
    if(review){draft.review_asked=1;vals("REVIEW_PROBE",&draft.nlabels,1);}
    if(draft.policy>=2){
        int cost[]={draft.policy,draft.nlabels,(int)draft.calls,expanded,review};vals("DISCOVERY_WORK",cost,5);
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
    stop_clock();return OK;
}
static void begin(int slot,const char *text,int inherit){
    memset(&draft,0,sizeof(draft));draft.slot=slot;draft.revision=v10_revision(slot);draft.winner=-1;
    draft.review=review_mode;draft.policy=policy_mode;
    copytext(draft.key,text);
    for(int i=0;i<V10_SLOTS;i++){draft.dep[i]=v10_revision(i);draft.dep_last[i]=v11_last(i);}
    if(inherit){
        draft.nlabels=live[slot].nlabels;
        memcpy(draft.labels,live[slot].labels,(unsigned)draft.nlabels*sizeof(struct v12_label));
    }
}
static int replay_record(int slot,const struct record *rec){
    for(int j=0;j<V10_SLOTS;j++)if(rec->dependency[j] &&
       (rec->dependency[j]!=v10_revision(j)||!v11_allowed(j)||(uses_last(j) && rec->dependency_last[j]!=v11_last(j))))return 0;
    int rev=v10_revision(slot);
    for(int j=0;j<rec->nlabels;j++){
        const struct v12_label *l=&rec->labels[j];struct v11_result got={0};
        int val=0;
        u64 start=ticks();
        if(meter.resumed&&!charge())return 0;
        int rc=v10_trial(slot,rev,&rec->p,l->q.x,l->q.y,l->q.acc,l->q.last,&val);
        if(!rc&&l->q.kind){
            if(meter.resumed&&!charge())return 0;
            rc=v10_trial(slot,rev,&rec->p,l->q.next,l->q.y,l->q.kind==1?val:l->q.acc,l->q.kind==2?val:l->q.last,&val);
        }
        if(meter.resumed)meter.verify+=ticks()-start;
        got.status=rc;got.value=rc?0:val;
        if((rc!=OK&&rc!=V10_OVERFLOW)||!same_result(got,l->r))return 0;
    }
    return 1;
}
int v11_start(int slot,const char *text,int replace){
    if(!text||!*text||strlen(text)>V10_LINE)return MALFORMED;
    memset(&meter,0,sizeof(meter));start_clock();
    if(!replace && v12_memo_mode()>0 && v11_allowed(slot)&&equal(text,live[slot].key) && (v12_memo_mode()==1 || replay_record(slot,&live[slot]))){
        memset(&draft,0,sizeof(draft));reuses++;
        int r[]={slot,v10_revision(slot)};vals("REUSE",r,2);if(synth_mode>=0)final_work();return OK;
    }
    begin(slot,text,!replace && live[slot].nlabels && (synth_mode<0||v12_memo_mode()>=2));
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
static void check_contradiction(int s,const struct v12_label *l){
    // Changing the purpose via /replace starts a separate constraint set.
    if(live[s].level==CONFIRMED && equal(draft.key,live[s].key)){
        struct v11_result res={0};
        int failed=isolated(&live[s].p,&l->q,&res);
        if(v13_stopped())return;
        if(failed||!same_result(res,l->r)){
            v12_note_rejection(s,&l->q,&res,&l->r);
            /* The accepted definition and all callers remain live until the
               operator confirms a candidate consistent with every dependent. */
        }
    }
}
int v11_answer(int s,int index,int status,int value,int correcting){
    if(status!=OK&&status!=V10_OVERFLOW)return TYPE;
    start_clock();
    if(correcting){
        int rc=to_draft(s);if(rc)return rc;
        if(index<0||index>=draft.nlabels)return HANDLE;
        draft.labels[index].r=(struct v11_result){status,status?0:value};
        check_contradiction(s,draft.labels+index);
    } else{
        if(draft.stage!=WAITING || draft.slot!=s || !draft.asked_valid)return STALE;
        if(draft.nlabels>=V11_QUESTIONS)return QUOTA;
        int i=draft.nlabels++;
        draft.labels[i]=(struct v12_label){draft.next,{status,status?0:value}};
        check_contradiction(s,draft.labels+i);
    }
    return advance();
}
int v11_constraint(int s,const struct v11_probe *q,int status,int value){
    if(status!=OK && status!=V10_OVERFLOW)return TYPE;
    if(q->kind<0||q->kind>2)return TYPE;
    start_clock();
    int rc=to_draft(s);if(rc)return rc;
    for(int i=0;i<draft.nlabels;i++)if(!memcmp(q,&draft.labels[i].q,sizeof(*q)))return v11_answer(s,i,status,value,1);
    if(draft.nlabels>=V11_QUESTIONS)return QUOTA;
    int i=draft.nlabels++;
    draft.labels[i]=(struct v12_label){*q,{status,status?0:value}};
    check_contradiction(s,draft.labels+i);
    return advance();
}
static int replace_checked(int s,int expected,struct record *candidate,int timed);
int v11_confirm(int s){
    if(draft.stage!=ACCEPTABLE || draft.slot!=s || !draft.nlabels || draft.winner<0)return STALE;
    start_clock();if(v13_stopped())return abstain(QUOTA);
    int id=draft.winner;
    if(draft.revision!=v10_revision(s) || !matches(id))return abstain(STALE);
    struct record candidate={0};
    candidate.level=CONFIRMED;candidate.nlabels=draft.nlabels;candidate.p=draft.c[id].p;
    candidate.source=draft.c[id].source;candidate.rank=draft.c[id].rank;
    memcpy(candidate.labels,draft.labels,(unsigned)draft.nlabels*sizeof(struct v12_label));
    copytext(candidate.key,draft.key);
    for(int i=0;i<candidate.p.n;i++)if(candidate.p.rows[i][0]==V10_CALL){
        int j=candidate.p.rows[i][1];candidate.dependency[j]=v10_revision(j);candidate.dependency_last[j]=v11_last(j);
    }
    if(v13_stopped())return abstain(QUOTA);
    int rc=replace_checked(s,draft.revision,&candidate,synth_mode>=0);
    if(rc)return abstain(rc);
    final_work();
    int a[]={s,candidate.revision,id,candidate.nlabels};vals("INSTALL",a,4);
    memset(&draft,0,sizeof(draft));return OK;
}
int v11_rollback(int s){
    if(history[s].level!=SUPERSEDED||!replay_record(s,&history[s]))return STALE;
    if(live[s].level==INVALIDATED && equal(live[s].key,history[s].key))return STALE;
    struct record old=history[s];
    old.level=CONFIRMED;
    int rc=replace_checked(s,v10_revision(s),&old,0);
    if(rc)return rc;
    memset(&draft,0,sizeof(draft));
    int row[]={s,old.revision};vals("ROLLBACK",row,2);return OK;
}
int v11_revoke(int s){
    if(live[s].level!=CONFIRMED)return HANDLE;
    if(v14_uses_op(s))return STALE;
    for(int i=0;i<V10_SLOTS;i++)if(live[i].level==CONFIRMED&&live[i].dependency[s])return STALE;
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
    memset(&draft,0,sizeof(draft));memset(live,0,sizeof(live));memset(history,0,sizeof(history));forwards=0;reuses=0;review_mode=0;policy_mode=5;
    compact_only=0;synth_mode=-1;ask_mode=3;control_mode=0;limit_ms=0;limit_exec=10000;memset(&meter,0,sizeof(meter));
    if(v11_reset_model)v11_reset_model();
}
void v11_cancel(int s){if(draft.slot==s)memset(&draft,0,sizeof(draft));}
void v11_trace(int on){verbose=!!on;}
int v11_forwards(void){return forwards;}
int v11_reuses(void){return reuses;}

void v11_storage(void){
    int a[]={sizeof(live),sizeof(history),sizeof(draft),sizeof(incoming)}; vals("V11_STORAGE",a,4);
}

void v11_review(int enabled){synth_mode=-1;policy_mode=review_mode=!!enabled;vals("REVIEW",&review_mode,1);}
int v12_discover(int policy){
    if((unsigned)policy>6)return MALFORMED;
    synth_mode=-1;policy_mode=policy;review_mode=policy==1;
    vals("DISCOVER",&policy_mode,1);return OK;
}
int v13_synth(int mode){
    if((unsigned)mode>3)return MALFORMED;
    synth_mode=mode;policy_mode=mode?5:6;
    vals("SYNTH",&mode,1);return OK;
}
int v13_limits(int exec,int ms){
    if(exec<0||exec>10000||ms<0||ms>600000)return MALFORMED;
    limit_exec=exec?exec:10000;limit_ms=ms;
    int a[]={limit_exec,ms};vals("LIMITS",a,2);return OK;
}
int v13_ask(int mode){
    if((unsigned)mode>4)return MALFORMED;
    ask_mode=mode;vals("ASK",&mode,1);return OK;
}
int v13_control(int mode){
    if((unsigned)mode>5)return MALFORMED;
    control_mode=mode;vals("CONTROL",&mode,1);return OK;
}
void v13_cancel_work(void){if(synth_mode>=0&&draft.stage!=IDLE)final_work();}
#include "notebook_memory.inc"
extern void v10_snapshot(int restore);
/* No event dispatch while staged. The saved code pages and metadata are
   restored before returning to the terminal on any conflict or overrun.
   Preserve observed counterexamples even if the tentative edit is rejected. */
static struct record saved_live[V10_SLOTS];
static int replace_checked(int s,int expected,struct record *candidate,int timed){
    if(expected>=2147483646)return QUOTA;
    v10_snapshot(0);memcpy(saved_live,live,sizeof(live));
    int rc=timed?v13_install(s,expected,&candidate->p):v10_install(s,expected,&candidate->p);
    checking=timed;
    if(!rc){
        candidate->revision=v10_revision(s);live[s]=*candidate;
        for(int i=0;i<V10_SLOTS;i++){
            if(live[i].level!=CONFIRMED||!live[i].dependency[s])continue;
            rc=retry_dependent(i);
            int a[]={i,rc,v10_revision(i),live[i].nlabels};vals("OP_RECHECK",a,4);
            if(rc)break;
        }
    }
    if(!rc)rc=v14_recheck_cells();
    checking=0;
    if(timed&&v13_commit_guard())rc=QUOTA;
    if(rc){
        v10_snapshot(1);memcpy(live,saved_live,sizeof(live));
        int a[]={s,rc,v10_revision(s)};vals("EDIT_REJECTED",a,3);return rc;
    }
    history[s]=saved_live[s];
    if(history[s].level==CONFIRMED)history[s].level=SUPERSEDED;
    v14_publish_cells();
    return OK;
}
#include "snapshot.inc"
