#include "regions20.inc"
#ifdef CUT20_FIXTURE
static int interrupt20;
static void cut20(int phase){
    if(phase==interrupt20){
        vals("CUT20",&phase,1);
        for(;;)__asm__ volatile("cli; hlt");
    }
}
#else
static void cut20(int phase){(void)phase;}
#endif

/* Independent resident MLP. Its only outputs are numerical region scores. */
struct model20 {
    unsigned magic,version,width,choices;
    float scale[D19],words[D19][W17],bias[W17],head[CHOICES20][W17],offset[CHOICES20];
};
extern const struct model20 student20;
extern const unsigned char student20_end[];
static int guide20(const char *s,float *score){
    const struct model20 *m=&student20;
    if((unsigned long)student20_end-(unsigned long)m!=sizeof(*m)||
       m->magic!=0x53303252u||m->version!=1||m->width!=W17||m->choices!=CHOICES20)return 1;
    float bag[D19]={0},x[W17];
    int i=0;
    while(s[i]){
        if(i>=1024)return 1;
        if(!char17(s[i])){i++;continue;}
        unsigned h=2166136261u;
        while(char17(s[i])){
            if(i>=1024)return 1;
            h=hash17(h,char17(s[i++]));
        }
        bag[(h^(h>>16))%D19]++;
    }
    float norm=0;
    for(int k=0;k<D19;k++){
        bag[k]*=m->scale[k];
        norm+=bag[k]*bag[k];
    }
    norm=norm>0?__builtin_sqrtf(norm):1;
    memcpy(x,m->bias,sizeof(x));
    for(int k=0;k<D19;k++)if(bag[k]){
        for(int j=0;j<W17;j++)x[j]+=m->words[k][j]*(bag[k]/norm);
    }
    for(int j=0;j<W17;j++)if(x[j]<0)x[j]=0;
    for(int j=0;j<CHOICES20;j++)score[j]=dot17(x,m->head[j])+m->offset[j];
    return 0;
}

/* Rank all finite assignments. With guidance off, prefer simpler programs.
   Break ties by the canonical mixed-radix encoding in either mode. */
static int candidates20[LIMIT20];
static void order20(const float *score){
    float top[LIMIT20];
    for(int id=0;id<SPACE20;id++){
        int v[8],offset=0;
        decode20(id,v);
        float s=0;
        for(int k=0;k<8;k++){
            s+=score?score[offset+v[k]]:-(float)(v[k]!=0);
            offset+=arity20[k];
        }
        if(id>=LIMIT20&&s<=top[LIMIT20-1])continue;
        int i=id<LIMIT20?id:LIMIT20-1;
        while(i>0&&top[i-1]<s){
            top[i]=top[i-1];candidates20[i]=candidates20[i-1];i--;
        }
        top[i]=s;candidates20[i]=id;
    }
}

static int boundary20(const int *row){return row[0]==22||row[0]==23;}
/* Replace the differing interval, rounded out to full blocks. No raw row
   references survive validation unless they bind in the new graph. */
static int splice20(const struct graph19 *base,const struct graph19 *candidate,int *patch){
    int i=0,lo=0,tail=0;
    while(i<base->n&&i<candidate->n&&!memcmp(base->rows[i],candidate->rows[i],24))i++;
    if(i==base->n&&i==candidate->n)return 1;
    if(i==base->n||i==candidate->n)lo=i;
    else{
        lo=i;
        while(lo>0&&(!boundary20(base->rows[lo])||!boundary20(candidate->rows[lo])))lo--;
    }
    for(i=1;i<=base->n-lo&&i<=candidate->n-lo;i++){
        const int *row=base->rows[base->n-i];
        if(memcmp(row,candidate->rows[candidate->n-i],24))break;
        if(boundary20(row))tail=i;
    }
    int old=base->n-lo-tail,fresh=candidate->n-lo-tail;
    patch[0]=lo;patch[1]=old;patch[2]=fresh;
    draft19=*base;
    memset(draft19.rows+lo,0,(N19-lo)*24);
    cut20(2);
    memcpy(draft19.rows+lo,candidate->rows+lo,24*fresh);
    memcpy(draft19.rows+lo+fresh,base->rows+lo+old,24*tail);
    draft19.n=candidate->n;
    return memcmp(draft19.rows,candidate->rows,sizeof(draft19.rows))!=0;
}

static int command20(const char *s){
    const char *q=after(s,"/seek20 ");
    int a[10]; /* worker, column, change, neural, 3 visible pairs */
#ifdef CUT20_FIXTURE
    const char *arg=after(s,"/fault20 ");
    if(arg){
        if(!numbers(&arg,a,1)||*arg||(unsigned)a[0]>6)return MALFORMED;
        interrupt20=a[0];return OK;
    }
#endif
    if(!q)return -1;
    target16=-1;
    if(!numbers(&q,a,10)||!*q||(unsigned)a[0]>1||(unsigned)a[1]>2||
       (unsigned)a[2]>1||(unsigned)a[3]>1||!t14_get(0))return MALFORMED;
    const struct graph19 *base=pool16.graphs+a[0];
    if(base->generation==2147483647)return QUOTA;
    int change=a[2],neural=a[3];
    memset(&draft16,0,sizeof(draft16));memset(&draft19,0,sizeof(draft19));
    draft16.column=a[1];draft16.revision=t14_get(0)->version;
    u64 t=ticks();
    float logits[CHOICES20];
    if(neural){
        if(guide20(q,logits))return MALFORMED;
        infer_jobs++;
    }
    u64 inference=ticks()-t;t=ticks();
    order20(neural?logits:0);
    int matched=-1,queries=0,invalid=0,patch[3]={0};
    int blocked=change&&(!base->version||base->confirm[6]!=a[1]);
    for(int i=0;i<LIMIT20&&!blocked;i++){
        int key=candidates20[i],v[8],trace[11]={key};
        struct graph19 g;
        decode20(key,v);
        int bad=build20(&g,v);
        cut20(1);
        if(!bad){
            if(change)bad=splice20(base,&g,patch);
            else draft19=g;
        }
        if(!bad)bad=lower19(&draft19,&draft16.p);
        cut20(3);
        if(bad){
            trace[1]=-1;invalid++;
        }else for(int k=0;k<3;k++){
            int *r=trace+2+3*k;
            r[0]=probe19(&draft16.p,k,r+1);
            queries++;
            if(!r[0]&&!memcmp(r+1,a+4+2*k,8))trace[1]++;
            if(k==1)cut20(4);
        }
        vals("TRIAL20",trace,11);
        if(trace[1]==3){
            matched=key;
            vals("VECTOR20",v,8);
            if(change)vals("SPLICE20",patch,3);
            break;
        }
    }
    u64 search=ticks()-t;
    int receipt[]={change,neural,infer_jobs,SPACE20,LIMIT20,queries,invalid,matched,blocked};
    vals("NATIVE20",receipt,9);
    value64("INFER20",inference);value64("SEARCH20",search);
    if(matched<0){say("G20 No verified draft\n");return V10_CLARIFY;}
    draft19.version=1;draft19.generation=base->generation+1;
    memcpy(draft19.confirm,a+4,6*sizeof(int));
    draft19.confirm[6]=a[1];draft19.confirm[7]=3;
    draft16.decision[0]=MARK19;
    draft16.decision[1]=draft19.generation;
    draft16.decision[2]=(int)hash19(&draft19);
    draft16.decision[3]=(int)checksum17(&draft16.p);
    target16=a[0];
    show19(&draft19,&draft16.p);
    say("G20 3 checks passed. /admit answer  or  /cancel\n");
    return OK;
}
