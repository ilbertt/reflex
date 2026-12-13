#include "notebook.h"

static int memory_mode=2;
int v12_memo_mode(void){return memory_mode;}
int v12_set_memo(int mode){
    if((unsigned)mode>4)return MALFORMED;
    memory_mode=mode;vals("MEMORY_MODE",&mode,1);return OK;
}

static int leaf(int s){
    if(!v11_allowed(s))return 0;
    const struct v10_program *p=v10_current_program(s);
    for(int i=0;i<p->n;i++)if(p->rows[i][0]==V10_CALL)return 0;
    return p->n>0;
}
static int similarity(const struct v10_program *a,const struct v10_program *b){
    int score=0;
    for(int i=0;i<a->n;i++)for(int j=0;j<b->n;j++)if(a->rows[i][0]==b->rows[j][0]){
        score+=1+(a->rows[i][0]>=V10_ADD);break;
    }
    return score;
}
static struct v11_candidate proposals[32];
static int add_proposal(int slot,int n,int limit,const struct v10_program *p,int source,int rank){
    if(n==limit||v10_validate(slot,v10_revision(slot),p))return n;
    for(int i=0;i<n;i++)if(proposals[i].p.n==p->n&&!memcmp(proposals[i].p.rows,p->rows,(unsigned)p->n*16))return n;
    proposals[n]=(struct v11_candidate){*p,source,rank};return n+1;
}
static int splice(int slot,int n,int limit,int obj,const struct v10_program *seed,int field,int rank){
    if(seed->n<1||seed->n>V10_ROWS-3)return n;
    struct v10_program p={.n=3,.rows={{V10_X},{V10_Y},{V10_CALL,obj,0,1}}};
    int map[V10_ROWS],replaced=0;
    for(int i=0;i<seed->n;i++){
        int op=seed->rows[i][0];
        if(op==field){map[i]=2;replaced=1;continue;}
        int *r=p.rows[p.n];memcpy(r,seed->rows[i],16);
        if(op>=V10_ADD&&op<=V10_SELECT){
            r[1]=map[r[1]];r[2]=map[r[2]];if(op==V10_SELECT)r[3]=map[r[3]];
        }else if(op==V10_CALL){r[2]=map[r[2]];r[3]=map[r[3]];}
        map[i]=p.n++;
    }
    if(!replaced || map[seed->n-1]!=p.n-1)return n;
    return add_proposal(slot,n,limit,&p,13,rank);
}
extern int v14_parameters(int *,int);
extern int v14_match_route(const struct v10_program *);
extern int v13_stopped(void);
extern int v14_rank_memory(const struct v11_candidate *,int,int *,int,int);
enum { ROUTES=128 };
static struct v11_candidate pool[ROUTES];
static int order[ROUTES];
static int offer(int slot,int n,const struct v10_program *p,int source,int rank){
    if(n>=ROUTES||v10_validate(slot,v10_revision(slot),p))return n;
    pool[n]=(struct v11_candidate){*p,source,rank};
    return n+1;
}
/* Ranking changes which hypotheses reach the verifier within a finite
   admission cap. Fixed-order memory uses precisely the same typed pools. */
static int admit(int slot,int wave,int n,int limit,int size,int phase){
    if(!size||n==limit||v13_stopped())return n;
    v14_rank_memory(pool,size,order,phase,wave);
    for(int i=0;i<size&&n<limit&&!v13_stopped();i++){
        const struct v11_candidate *c=pool+order[i];
        if(!wave||v14_match_route(&c->p))
            n=add_proposal(slot,n,limit,&c->p,c->source,c->rank);
    }
    return n;
}
/* A(B(x,y),k), A(k,B(x,y)), or a single A(x,k)/A(k,x).
   The second wave also routes results through checked stateful consumers. */
static int parameterized(int slot,int wave,int *objects,int k,int n,int limit){
    int literals[4],nl=v14_parameters(literals,4),m=0;
    for(int pass=0;pass<2&&m<ROUTES;pass++)for(int l=0;l<nl&&m<ROUTES;l++)
    for(int side=0;side<2&&m<ROUTES;side++)for(int i=0;i<k&&m<ROUTES;i++)
    for(int j=0;j<k&&m<ROUTES;j++){
        if(v13_stopped())return n;
        if(!pass&&i==j)continue;
        if(pass&&i!=j)continue;
        struct v10_program p={3,{{V10_X},{V10_Y},{V10_IMM,literals[l]}}};
        if(!pass){
            int *r=p.rows[p.n++];
            r[0]=V10_CALL;r[1]=objects[i];r[2]=0;r[3]=1;
        }
        int result=pass?0:3;
        int *r=p.rows[p.n++];
        r[0]=V10_CALL;r[1]=objects[j];r[2]=side?2:result;r[3]=side?result:2;
        m=offer(slot,m,&p,12,1000+1000*wave+m);
        if(!wave)continue;
        for(int field=V10_ACC;field<=V10_LAST&&m<ROUTES;field++)
        for(int op=V10_ADD;op<=V10_MUL&&m<ROUTES;op++)
        for(int swap=0;swap<=(op==V10_SUB)&&m<ROUTES;swap++){
            struct v10_program q=p;
            int value=q.n-1,state=q.n++;
            q.rows[state][0]=field;
            int *z=q.rows[q.n++];z[0]=op;z[1]=swap?value:state;z[2]=swap?state:value;
            m=offer(slot,m,&q,13,2000+m);
        }
    }
    return admit(slot,wave,n,limit,m,2);
}
int v12_augment(int slot,int wave,struct v11_candidate *out,int count,int cap){
    if(memory_mode<3 || !out || count<0 || count>cap || cap>32)return count;
    int objects[V10_SLOTS],priority[V10_SLOTS],k=0;
    for(int s=0;s<V10_SLOTS;s++)if(s!=slot&&leaf(s)){
        const struct v10_program *p=v10_current_program(s);
        int score=count?similarity(p,&out[0].p):0,j=k++;
        /* Use graph bytes to break ties without depending on slot names. */
        while(j&&(priority[j-1]<score||(priority[j-1]==score&&
              memcmp(&pool[j-1].p,p,sizeof(*p))>0))){
            pool[j]=pool[j-1];priority[j]=priority[j-1];j--;
        }
        pool[j]=(struct v11_candidate){*p,0,s};priority[j]=score;
    }
    if(!k)return count;
    v14_rank_memory(pool,k,order,0,wave);
    for(int i=0;i<k;i++)objects[i]=pool[order[i]].rank;
    int n=0,limit=cap/2,m=0;
    if(k==1){
        for(int field=V10_ACC;field<=V10_LAST;field++){
            for(int op=V10_ADD;op<=V10_MUL;op++){
                struct v10_program p={5,{{V10_X},{V10_Y},{V10_CALL,objects[0],0,1},{field},{op,3,2}}};
                m=offer(slot,m,&p,13,300+field*16+op);
            }
        }
        n=admit(slot,wave,n,limit,m,1);
    }
    n=parameterized(slot,wave,objects,k,n,limit);
    m=0;
    for(int pattern=0;pattern<4&&n<limit;pattern++)for(int a=0;a<k;a++)for(int b=0;b<k;b++){
        if(a==b&&k>1)continue;
        int left=pattern==2?0:2,right=pattern==0?1:pattern==1?0:2;
        struct v10_program p={4,{{V10_X},{V10_Y},{V10_CALL,objects[a],0,1},{V10_CALL,objects[b],left,right}}};
        m=offer(slot,m,&p,12,1+pattern*16+a*4+b);
    }
    n=admit(slot,wave,n,limit,m,3);
    for(int i=0;i<count&&n<limit&&!v13_stopped();i++){
        if(v10_validate(slot,v10_revision(slot),&out[i].p))continue;
        for(int j=0;j<k&&n<limit;j++)for(int field=1;field<=2&&n<limit;field++)
            n=splice(slot,n,limit,objects[j],&out[i].p,field,1+i*8+j*2+field-1);
    }
    int keep=count<cap-n?count:cap-n;
    for(int i=0;i<n;i++)out[keep+i]=proposals[i];
    int row[]={slot,wave,count,keep,n};vals("COMPOSITION",row,5);
    return keep+n;
}

static struct cell_counterexample bad[NB_CELLS];
static struct data pads[NB_PADS];
static int subscriptions[NB_CELLS];
int v13_subscribe(int id){
    int revision=v12_cell_rev(id);
    if(revision<1)return STALE;
    subscriptions[id]=revision;
    int receipt[]={id,revision};vals("ON_APPEND",receipt,2);
    return OK;
}
static struct cell cells[NB_CELLS],previous[NB_CELLS],pending[NB_CELLS];
extern void v12_clear_errors(void);
extern void v12_revalidate_slots(void);
void v12_reset_notebook(void){
    t14_reset();v14_drop();
    memset(subscriptions,0,sizeof(subscriptions));memset(pads,0,sizeof(pads));memset(cells,0,sizeof(cells));memset(previous,0,sizeof(previous));
    memset(bad,0,sizeof(bad));memset(pending,0,sizeof(pending));v12_clear_errors();memory_mode=2;
}
int v12_get(int pad){
    if((unsigned)pad>=NB_PADS||!pads[pad].revision)return HANDLE;
    int r[]={pad,pads[pad].revision,pads[pad].paired?3:2,pads[pad].n};vals("DATA",r,4);vals("I32S",pads[pad].v,pads[pad].n);
    if(pads[pad].source){int p[]={pad,pads[pad].source-1,pads[pad].xcol,pads[pad].ycol,pads[pad].source_rev};vals("PROJECTION",p,5);}
    if(pads[pad].paired)vals("RECORD_Y",pads[pad].ys,pads[pad].n);
    return OK;
}
int v12_put(int pad,const int *values,int n){
    if((unsigned)pad>=NB_PADS||n<0||n>NB_VALUES)return HANDLE;
    struct data *d=pads+pad;if(d->revision==2147483647)return QUOTA;
    if(d->source)return STALE;
    memcpy(d->v,values,(unsigned)n*sizeof(int));d->n=n;d->paired=0;d->revision++;
    return v12_get(pad);
}
static void notify(int pad);
int v13_record(int pad,int append,int x,int y){
    if((unsigned)pad>=NB_PADS)return HANDLE;
    struct data *d=pads+pad;
    if(d->revision==2147483647)return QUOTA;
    if(d->source)return STALE;
    if(append){
        if(!d->paired)return TYPE;
        if(d->n==NB_VALUES)return QUOTA;
        d->v[d->n]=x;d->ys[d->n++]=y;
    }else{
        memset(d->v,0,sizeof(d->v));memset(d->ys,0,sizeof(d->ys));d->n=0;d->paired=1;
    }
    d->revision++;
    v12_get(pad);
    if(append)notify(pad);
    return OK;
}
static void notify(int pad){
    struct data *d=pads+pad;
    for(int id=0;id<NB_CELLS;id++){
        if(!subscriptions[id] || cells[id].plan.pad!=pad)continue;
        if(subscriptions[id]!=v12_cell_rev(id)){
            int stale[]={id,subscriptions[id],STALE,0,0,0,d->revision,0,v11_forwards()};
            vals("CELL_EVENT",stale,9);
        }else v12_eval(id,1);
    }
}
#include "projection.inc"
static int usable(struct recipe p){
    return (unsigned)p.pad<NB_PADS && pads[p.pad].revision && v11_allowed(p.op) &&
           (p.gate==-1||v11_allowed(p.gate))&&(unsigned)p.carry<=1;
}
static int evaluate(struct recipe p,const struct data *d,int last,int *out,int *called){
    if(!usable(p))return STALE;
    const struct v10_program *op=v10_current_program(p.op);
    const struct v10_program *gate=p.gate<0?0:v10_current_program(p.gate);
    int acc=p.carry?last:0;*called=0;
    for(int i=0;i<d->n;i++){
        if(gate){
            if(!v14_trial_charge())return QUOTA;
            int yes=0,rc=v10_trial(p.gate,v10_revision(p.gate),gate,d->v[i],d->paired?d->ys[i]:p.y,acc,last,&yes);
            if(rc)return rc;
            if(!yes)continue;
        }
        if(!v14_trial_charge())return QUOTA;
        int next=0,rc=v10_trial(p.op,v10_revision(p.op),op,d->v[i],d->paired?d->ys[i]:p.y,acc,last,&next);
        (*called)++;
        if(rc)return rc;
        acc=next;
    }
    *out=acc;return OK;
}
static void pins(struct cell *c){
    c->pin=v10_revision(c->plan.op);c->op_last=v11_last(c->plan.op);
    c->gate_pin=c->plan.gate<0?0:v10_revision(c->plan.gate);
    c->gate_last=c->plan.gate<0?0:v11_last(c->plan.gate);
}
static int needs_check(const struct cell *c){
    return !usable(c->plan)||c->pin!=v10_revision(c->plan.op)||
           (c->plan.gate>=0 && c->gate_pin!=v10_revision(c->plan.gate))||c->level==CELL_INVALID;
}
static int recheck(struct cell *c){
    int result=0,n=0;
    int rc=evaluate(c->plan,&c->confirmed.inputs,c->confirmed.last,&result,&n);
    c->last_failure_status=rc;c->last_failure_value=result;
    if((rc!=OK&&rc!=V10_OVERFLOW)||rc!=c->confirmed.status||(!rc&&result!=c->confirmed.value))return STALE;
    pins(c);return OK;
}
void v12_revalidate(void){
    v12_revalidate_slots();
    for(int i=0;i<NB_CELLS;i++){
        struct cell *c=cells+i;
        if(!c->level||!needs_check(c))continue;
        int rc=recheck(c);
        if(rc&&c->level==CELL_INVALID)continue;
        c->level=rc?CELL_INVALID:CELL_CONFIRMED;
        if(c->revision<2147483647)c->revision++;
        int r[]={i,rc,c->revision,c->last_failure_status,c->last_failure_value,c->confirmed.status,c->confirmed.value};
        vals("CELL_RECHECK",r,7);
    }
}
int v12_bind(int id,int pad,int slot,int gate,int y,int carry){
    struct recipe p={pad,slot,gate,y,carry};
    if((unsigned)id>=NB_CELLS||!usable(p))return HANDLE;
    struct cell c={.plan=p,.level=CELL_GENERATED,.revision=cells[id].revision,.last=cells[id].last};
    pins(&c);c.confirmed.inputs.revision=pads[pad].revision;pending[id]=c;
    int r[]={id,c.revision,pad,slot,gate,y,carry,c.pin,c.gate_pin};vals("CELL_DRAFT",r,9);return OK;
}
static int pending_ready(int id){
    if((unsigned)id>=NB_CELLS||pending[id].level!=CELL_GENERATED)return HANDLE;
    struct cell *c=pending+id;
    return c->revision==cells[id].revision && c->last==cells[id].last &&
           c->confirmed.inputs.revision==pads[c->plan.pad].revision && !needs_check(c)?OK:STALE;
}
int v12_preview(int id){
    int rc=pending_ready(id);if(rc)return rc;
    struct cell *c=pending+id;int v=0,n=0;
    rc=evaluate(c->plan,pads+c->plan.pad,cells[id].last,&v,&n);
    int r[]={id,rc,v,n};vals("CELL_PREVIEW",r,4);return rc;
}
int v12_accept(int id,int status,int value){
    int rc=pending_ready(id);if(rc)return rc;
    struct cell c=pending[id],*old=cells+id;
    if(old->revision==2147483647)return QUOTA;
    int v=0,n=0;rc=evaluate(c.plan,pads+c.plan.pad,old->last,&v,&n);
    if((rc!=OK&&rc!=V10_OVERFLOW)||rc!=status||(!rc&&v!=value)){
        bad[id]=(struct cell_counterexample){1,pads[c.plan.pad].revision,c.plan.op,c.pin,c.plan.gate,c.gate_pin,old->last,rc,v,status,value};
        int r[]={id,rc,v,status,value};vals("CELL_COUNTEREXAMPLE",r,5);return V10_CLARIFY;
    }
    c.confirmed=(struct observation){pads[c.plan.pad],old->last,status,status?0:value};
    c.last=old->last;c.level=CELL_CONFIRMED;c.revision=old->revision+1;
    previous[id]=*old;*old=c;pending[id].level=0;
    int r[]={id,c.revision,c.confirmed.inputs.revision,n};vals("CELL_CONFIRMED",r,4);return OK;
}
int v12_cell_rev(int id){
    return (unsigned)id<NB_CELLS&&cells[id].level==CELL_CONFIRMED&&!needs_check(cells+id)?cells[id].revision:-1;
}
int v12_data_rev(int id){
    return v12_cell_rev(id)<0?-1:pads[cells[id].plan.pad].revision;
}
int v12_eval(int id,int event){
    if(v12_cell_rev(id)<0)return STALE;
    struct cell *c=cells+id;
    int result=0,called=0,last=c->last,rc=evaluate(c->plan,pads+c->plan.pad,last,&result,&called);
    if(!rc)c->last=result;
    int a[]={id,c->revision,rc,result,last,c->last,pads[c->plan.pad].revision,called,v11_forwards()};
    vals(event?"CELL_EVENT":"CELL_RESULT",a,9);return rc;
}
int v12_undo(int id){
    if((unsigned)id>=NB_CELLS||previous[id].level!=CELL_CONFIRMED)return HANDLE;
    struct cell old=previous[id];
    int rc=recheck(&old);if(rc)return rc;
    if(cells[id].revision==2147483647)return QUOTA;
    old.revision=cells[id].revision+1;old.last=cells[id].last;previous[id]=cells[id];cells[id]=old;
    pending[id].level=0;return v12_info(id);
}
int v12_info(int id){
    if((unsigned)id>=NB_CELLS)return HANDLE;
    struct cell *c=cells+id;
    int r[]={id,c->level,c->revision,c->plan.pad,c->plan.op,c->plan.gate,c->plan.y,c->plan.carry,
             c->pin,c->gate_pin,c->last,c->confirmed.inputs.revision,c->confirmed.status,c->confirmed.value,
             previous[id].revision,pending[id].level};
    vals("CELL_META",r,16);
    if(bad[id].present){
        const struct cell_counterexample *e=bad+id;
        int z[]={id,e->data_rev,e->op,e->op_rev,e->gate,e->gate_rev,e->last,e->observed_status,e->observed,e->expected_status,e->expected};
        vals("CELL_REJECTED",z,11);
    }
    if(c->level){vals("CELL_EVIDENCE",c->confirmed.inputs.v,c->confirmed.inputs.n);
        if(c->confirmed.inputs.paired)vals("CELL_EVIDENCE_Y",c->confirmed.inputs.ys,c->confirmed.inputs.n);}
    return OK;
}

#include "cell_snapshot.inc"
