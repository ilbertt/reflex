#include "lower19.inc"
#include "student19.inc"

static void show19(const struct graph19 *g,const struct r16_program *p){
    for(int i=0;i<g->n;i++)vals("ACTION19",g->rows[i],6);
    if(p)for(int i=0;i<p->n;i++)vals("ROW19",p->rows[i],4);
}

static int command19(const char *s){
    const char *q=after(s,"/object ");
    int v[11];
    if(q){
        if(!numbers(&q,v,1)||*q||(unsigned)v[0]>1)return MALFORMED;
        struct graph19 *g=pool16.graphs+v[0];
        int meta[]={v[0],g->version,g->generation,g->n};
        vals("GRAPH19",meta,4);
        if(g->version)show19(g,&pool16.jobs[v[0]].p);
        return OK;
    }
    int mode=0;
    q=after(s,"/new19 ");
    if(!q){mode=1;q=after(s,"/change19 ");}
    if(!q){mode=2;q=after(s,"/rebind19 ");}
    if(!q)return -1;
    target16=-1;
    if(!numbers(&q,v,mode==2?11:8)||(mode==2?*q!=0:*q==0)||
       (unsigned)v[0]>1||(unsigned)v[1]>2||!t14_get(0))return MALFORMED;
    const struct graph19 *base=pool16.graphs+v[0];
    if(base->generation==2147483647)return QUOTA;
    memset(&draft16,0,sizeof(draft16));memset(&draft19,0,sizeof(draft19));
    draft16.column=v[1];draft16.revision=t14_get(0)->version;
    int rc=0,updates=0,edits=0,pointers=0;
    u64 t=ticks();
    if(mode==2){
        /* Mechanism-only editor. The live acceptance driver never calls it. */
        if(!base->version||base->confirm[6]!=v[1])return STALE;
        if((unsigned)v[8]>=(unsigned)base->n||(unsigned)v[9]>3)return MALFORMED;
        draft19=*base;
        draft19.rows[v[8]][v[9]]=v[10];
        updates=1;
    }else{
        int model[]={sizeof(struct model19),D19,L19,K19,H19};
        vals("MODEL19",model,5);
        rc=predict19(q,&draft19,mode?base:0,&updates,&pointers);
        infer_jobs++;
    }
    u64 inferred=ticks()-t;t=ticks();
    draft19.version=1;draft19.generation=base->generation+1;
    memcpy(draft19.confirm,v+2,6*sizeof(int));
    draft19.confirm[6]=v[1];draft19.confirm[7]=3;
    int invalid=rc?1:lower19(&draft19,&draft16.p);
    int prior_ok=!mode||(base->version&&base->confirm[6]==v[1]);
    int ok=!invalid&&matches19(&draft16.p,&draft19);
    if(mode!=2&&!rc&&prior_ok&&!ok){
        for(int i=0;i<draft19.n;i++)vals("BEFORE19",draft19.rows[i],6);
        for(int k=0;k<3;k++){
            int pair[2]={0};
            int err=invalid||probe19(&draft16.p,k,pair);
            int sample[]={k,err,pair[0],pair[1]};
            vals("EFFECT19",sample,4);
        }
        edits=correct19(&draft19,&draft16.p,invalid);
        invalid=lower19(&draft19,&draft16.p);
        ok=!invalid&&matches19(&draft16.p,&draft19);
    }
    if(!prior_ok|| (mode==1&&(!updates||(base->n==draft19.n&&
       !memcmp(base->rows,draft19.rows,sizeof(base->rows))))))ok=0;
    int meta[]={v[0],v[1],mode,draft19.n,rc,invalid,infer_jobs,updates,pointers,edits,ok};
    u64 checked=ticks()-t;
    show19(&draft19,invalid?0:&draft16.p);
    vals("NATIVE19",meta,11);
    value64("INFER19",inferred);value64("CHECK19",checked);
    if(!ok){say("PASS19 No verified draft\n");return V10_CLARIFY;}
    draft16.decision[0]=MARK19;
    draft16.decision[1]=draft19.generation;
    draft16.decision[2]=(int)hash19(&draft19);
    draft16.decision[3]=(int)checksum17(&draft16.p);
    target16=v[0];
    say("G19 3 checks passed. /admit answer  or  /cancel\n");
    return OK;
}
