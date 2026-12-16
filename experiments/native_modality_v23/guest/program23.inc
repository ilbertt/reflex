/* One numerical proposal. No examples, compiled targets or prior graph in the decoder. */
enum { V23=48, T23=12, D23=3 };
struct layer23 { float weight[W17][2*W17],bias[W17]; };
struct model23 {
    unsigned magic,version,width,limit;
    float scale[B17],words[B17][W17],pos[T23+1][W17],prev[V23][W17];
    struct layer23 layers[D23];
    float op[V23][W17],bias[V23];
};
extern const struct model23 student23;
extern const unsigned char student23_end[];
#include "encode23.inc"

static float history23[D23][5][W17];
static int emit23(const struct model23 *m,const char *s,int *tape,int *count){
    float prompt[W17],h[W17],next[W17];
    *count=0;
    if(encode23(m,s,prompt))return 1;
    for(int n=0;n<=T23;n++){
        const float *prev=m->prev[n?tape[n-1]:0];
        for(int j=0;j<W17;j++)h[j]=prompt[j]+m->pos[n][j]+prev[j];
        for(int b=0;b<D23;b++){
            const struct layer23 *layer=m->layers+b;
            int past=n-(1<<b);
            memcpy(history23[b][n%5],h,sizeof(h));
            for(int j=0;j<W17;j++){
                const float *w=layer->weight[j];
                float v=dot17(h,w);
                if(past>=0)v+=dot17(history23[b][past%5],w+W17);
                v+=layer->bias[j];
                next[j]=h[j]+(v>0?v:0);
            }
            memcpy(h,next,sizeof(h));
        }
        int op=best17(h,m->op,m->bias,0,V23-1);
        if(!op)return 0;
        if(n==T23)return 2;
        tape[(*count)++]=op;
    }
    return 2;
}

/* Index 0 is the input reference. Every expression operation allocates
   its own scalar. Only explicit RETURN with both operands may commit. */
static int graph23(const int *tape,int n,struct graph19 *g){
    int stack[T23],depth=0,id=0;
    memset(g,0,sizeof(*g));
    if(n<3||n>T23)return 3;
    g->rows[0][0]=22;g->rows[0][2]=1;
    g->rows[1][0]=23;
    g->rows[2][0]=24;g->rows[2][2]=1;
    g->n=3;
    for(int j=0;j<n;j++){
        int op=tape[j],*r=g->rows[g->n++];
        if(op==28){
            if(j!=n-1||depth!=2)return 3;
            r[0]=4;r[1]=stack[1];
            r=g->rows[g->n++];
            r[0]=13;r[1]=stack[0];
            return 0;
        }
        if(op==1)r[0]=3;
        else if(op==2)r[0]=2;
        else if(op>=32&&op<48){r[0]=5;r[2]=op-32;}
        else if(op>=10&&op<=14){
            if(depth<2)return 3;
            r[0]=op-4;r[3]=stack[--depth];r[2]=stack[--depth];
        }else return 3;
        r[1]=++id;stack[depth++]=id;
    }
    return 3;
}

static int command23(const char *s){
    const char *q=after(s,"/stack23 ");
    if(!q)return -1;
    target16=-1;pending21=0;
    const struct model23 *m=&student23;
    if((unsigned long)student23_end-(unsigned long)m!=sizeof(*m)||
       m->magic!=0x53333252u||m->version!=1||m->width!=W17||m->limit!=T23)
        return MALFORMED;
    /* Worker, column, change, three result/state pairs, six challenge triples. */
    int a[9+3*PROBES21];
    if(!numbers(&q,a,9+3*PROBES21)||!*q||(unsigned)a[0]>1||
       (unsigned)a[1]>2||(unsigned)a[2]>1||!t14_get(0))return MALFORMED;
    const struct graph19 *base=pool16.graphs+a[0];
    if(base->generation==2147483647)return STALE;
    int blocked=a[2]?(!base->version||base->confirm[6]!=a[1]):pool16.jobs[a[0]].installed;
    memset(&draft16,0,sizeof(draft16));
    draft16.column=a[1];draft16.revision=t14_get(0)->version;
    int tape[T23],n,patch[3]={0};
    struct graph19 proposal={0};
    u64 start=ticks();
    int rc=emit23(m,q,tape,&n);
    infer_jobs++;
    u64 inference=ticks()-start;
    for(int i=0;i<n;i++)vals("TOKEN23",tape+i,1);
    start=ticks();
    if(!rc)rc=graph23(tape,n,&proposal);
    for(int i=0;i<proposal.n;i++)vals("DIRECT23",proposal.rows[i],6);
    int valid=!rc&&!lower19(&proposal,&draft16.p);
    int hits=0;
    if(valid){
        for(int i=0;i<3+PROBES21;i++){
            int r[4]={i,0,0,0};
            if(i<3){
                r[1]=probe19(&draft16.p,i,r+2);
                hits+=!r[1]&&!memcmp(r+2,a+3+2*i,8);
            }else{
                observe21(&draft16.p,i-3,r+1);
                hits+=!memcmp(r+1,a+9+3*(i-3),12);
            }
            vals("PROBE23",r,4);
        }
    }
    int ok=!blocked&&valid&&hits==3+PROBES21;
    if(ok){
        if(a[2])ok=!splice20(base,&proposal,patch);
        else draft19=proposal;
    }
    int receipt[]={infer_jobs,rc,proposal.n,valid,hits,ok,blocked};
    vals("NATIVE23",receipt,7);
    value64("INFER23",inference);value64("VERIFY23",ticks()-start);
    if(!ok){say("G23 Stack proposal rejected\n");return V10_CLARIFY;}
    if(a[2])vals("SPLICE23",patch,3);
    draft19.version=1;draft19.generation=base->generation+1;
    memcpy(draft19.confirm,a+3,6*sizeof(int));
    draft19.confirm[6]=a[1];draft19.confirm[7]=3;
    draft16.decision[0]=MARK19;
    draft16.decision[1]=draft19.generation;
    draft16.decision[2]=(int)hash19(&draft19);
    draft16.decision[3]=(int)checksum17(&draft16.p);
    target16=a[0];pending21=1;
    scope21[0]=a[0];scope21[1]=a[1];scope21[2]=draft19.generation;scope21[3]=draft16.decision[2];
    vals("SCOPE21",scope21,4);
    show19(&draft19,&draft16.p);
    say("G23 Verify worker, then /admit answer slot col generation hash or /cancel\n");
    return OK;
}
