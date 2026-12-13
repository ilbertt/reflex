/* Included by session.c. Revalidation uses the same protected candidate runner as clarification. */
struct nb_counterexample {
    int revision;
    struct v11_probe q;
    struct v11_result observed,expected;
};
static struct nb_counterexample errors[V10_SLOTS][4];
static int nerrors[V10_SLOTS];
void v12_clear_errors(void){memset(errors,0,sizeof(errors));memset(nerrors,0,sizeof(nerrors));}
void v12_note_rejection(int s,const struct v11_probe *q,const struct v11_result *got,const struct v11_result *expected){
    if(nerrors[s]==4){for(int i=1;i<4;i++)errors[s][i-1]=errors[s][i];nerrors[s]--;}
    struct nb_counterexample e={v10_revision(s),*q,*got,*expected};
    if(nerrors[s]&&!memcmp(&e,errors[s]+nerrors[s]-1,sizeof(e)))return;
    errors[s][nerrors[s]++]=e;
}
void v12_metadata(int s){
    struct record *r=live+s;
    int reads=0,ops=0,deps=0;
    for(int i=0;i<r->p.n;i++){
        int op=r->p.rows[i][0];ops|=1<<op;
        if(op>=V10_X&&op<=V10_LAST)reads|=1<<(op-1);
        if(op==V10_CALL)deps|=1<<r->p.rows[i][1];
    }
    /* types 1=i32; commit side effect 1=update LAST on successful invocation.
       scope bit 1=kernel typed/checked, 2=empirical examples, 4=user confirmation.
       formal_intent=0: static typing and bounded examples do not prove semantic intent. */
    int scope=r->level?1:0;if(r->nlabels)scope|=2;if(r->level==CONFIRMED)scope|=4;
    int row[]={s,r->revision,r->level,1,1,reads,1,deps,r->source,r->rank,scope,0,nerrors[s],ops};
    vals("OP_META",row,14);
    for(int i=0;i<r->p.n;i++)vals("OP_ROW",r->p.rows[i],4);
    int resource[]={s,r->p.n,V10_ROWS,64,4096,1,r->nlabels};
    vals("OP_BOUNDS",resource,7);
    for(int i=0;i<V10_SLOTS;i++)if(r->dependency[i]){
        int pin[]={s,i,r->dependency[i],r->dependency_last[i],v10_revision(i),v11_last(i)};
        vals("OP_PIN",pin,6);
    }
    for(int i=0;i<nerrors[s];i++){
        const struct nb_counterexample *e=errors[s]+i;
        int v[]={s,e->revision,e->q.x,e->q.y,e->q.acc,e->q.last,e->q.kind,e->q.next,
                 e->observed.status,e->observed.value,e->expected.status,e->expected.value};
        vals("COUNTEREXAMPLE",v,12);
    }
}
static int retry_dependent(int s){
    if(live[s].level!=CONFIRMED||v11_allowed(s))return 0;
    struct record r=live[s];
    int changed=0;
    for(int j=0;j<V10_SLOTS;j++)if(r.dependency[j]){
        if(!v11_allowed(j))return STALE;
        if(r.dependency[j]!=v10_revision(j)||(uses_last(j)&&r.dependency_last[j]!=v11_last(j)))changed=1;
        r.dependency[j]=v10_revision(j);r.dependency_last[j]=v11_last(j);
    }
    if(!changed)return STALE;
    for(int i=0;i<r.nlabels;i++){
        const struct v12_label *l=r.labels+i;
        int answer=0;
        if(!v14_trial_charge())return QUOTA;
        int rc=v10_trial(s,v10_revision(s),&r.p,l->q.x,l->q.y,l->q.acc,l->q.last,&answer);
        if(!rc&&l->q.kind&&!v14_trial_charge())return QUOTA;
        if(!rc && l->q.kind)rc=v10_trial(s,v10_revision(s),&r.p,l->q.next,l->q.y,
            l->q.kind==1?answer:l->q.acc,l->q.kind==2?answer:l->q.last,&answer);
        struct v11_result actual={rc,rc?0:answer};
        if((rc!=OK&&rc!=V10_OVERFLOW)||!same_result(actual,l->r)){
            v12_note_rejection(s,&l->q,&actual,&l->r);return STALE;
        }
    }
    int rc=v10_install(s,v10_revision(s),&r.p);
    if(!rc){r.revision=v10_revision(s);live[s]=r;}
    return rc;
}
void v12_revalidate_slots(void){
    for(int i=0;i<V10_SLOTS;i++){
        if(live[i].level!=CONFIRMED||v11_allowed(i))continue;
        int rc=retry_dependent(i);
        int row[]={i,rc,v10_revision(i),live[i].nlabels};vals("OP_RECHECK",row,4);
    }
}
