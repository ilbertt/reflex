/* Request to elementary numeric rows. No language projection or runtime host. */
enum { K21=32, M21=1024, TOP21=96, MAX21=512, PROBES21=6 };
struct model21 {
    unsigned magic,version,width,bank;
    float scale[D19],word[D19][W17],bias[W17];
    float head[N19+1][K21][W17],offset[N19+1][K21];
    int vocab[N19+1][K21][4],memory[M21][N19][4];
};
extern const struct model21 student21;
extern const unsigned char student21_end[];
static struct graph19 direct21;
static int order21[TOP21];

static void read21(int index,struct graph19 *g){
    memset(g,0,sizeof(*g));
    for(int n=0;n<N19;n++){
        const int *row=student21.memory[index][n];
        if(!row[0])break;
        memcpy(g->rows[n],row,16);g->n++;
    }
}

static void propose21(const char *s){
    const struct model21 *m=&student21;
    float bag[D19]={0},x[W17];
    while(*s){
        if(!char17(*s)){s++;continue;}
        unsigned h=2166136261u;
        while(char17(*s))h=hash17(h,char17(*s++));
        bag[(h^(h>>16))%D19]++;
    }
    float norm=0;
    for(int k=0;k<D19;k++){
        bag[k]*=m->scale[k];norm+=bag[k]*bag[k];
    }
    norm=norm>0?__builtin_sqrtf(norm):1;
    memcpy(x,m->bias,sizeof(x));
    for(int k=0;k<D19;k++)if(bag[k])
        for(int j=0;j<W17;j++)x[j]+=m->word[k][j]*(bag[k]/norm);
    for(int j=0;j<W17;j++)if(x[j]<0)x[j]=0;
    memset(&direct21,0,sizeof(direct21));
    for(int n=0;n<=N19;n++){
        int key=best17(x,m->head[n],m->offset[n],0,K21-1);
        if(!key)return;
        if(n==N19||!m->vocab[n][key][0]){
            direct21.n=0;return;
        }
        memcpy(direct21.rows[n],m->vocab[n][key],16);
        direct21.n++;
    }
}

static int distance21(const struct graph19 *g,int neural){
    if(!neural)return g->n;
    int delta=g->n-direct21.n;
    int cost=delta<0?-delta:delta;
    cost*=4;
    for(int i=0;i<g->n&&i<direct21.n;i++)
        for(int j=0;j<4;j++)cost+=(g->rows[i][j]!=direct21.rows[i][j])*(j==0?3:1);
    return cost;
}

static void rank21(int neural){
    int best[TOP21];
    for(int i=0;i<(int)student21.bank;i++){
        struct graph19 g;
        read21(i,&g);
        int score=distance21(&g,neural);
        if(i>=TOP21&&score>=best[TOP21-1])continue;
        int k=i<TOP21?i:TOP21-1;
        while(k>0&&best[k-1]>score){
            order21[k]=order21[k-1];best[k]=best[k-1];k--;
        }
        order21[k]=i;best[k]=score;
    }
}

/* Extra visible inputs challenge behavior missed by the three stored probes.
   Cases 6 and 7 are unlabeled disagreement tests, never correctness oracles. */
static void observe21(const struct r16_program *p,int i,int *reply){
    static const int xs[8][4]={{-1},{1,1,1},{2147483647,1,-1},{0,-3,2,2},
        {3,-2,4,5},{(-2147483647-1),0},{-4,0,2,-2},{2,2,2,2}};
    static const int sizes[8]={1,3,3,4,4,2,4,4};
    static const int state[8]={-1,1,3,2,-2,0,0,2};
    int copy[4],steps=0;
    memcpy(copy,xs[i],sizeof(copy));
    reply[1]=0;reply[2]=state[i];
    reply[0]=r16_run(p,copy,sizes[i],reply+2,4096,reply+1,&steps);
    if(memcmp(copy,xs[i],sizeof(copy)))reply[0]=-1;
}

struct trial21 {
    int *args,change,chosen,disagree,valid,queries,survivors,count,initial,screened;
    int signatures[6],splice[3],best;
    struct graph19 answer,start;
    const struct graph19 *base;
};

static void check21(struct trial21 *t,const struct graph19 *g,int src,int loc,int value){
    int line[15]={t->count++,src,loc,value,-1};
    int patch[3]={0};
    if(t->change){
        if(splice20(t->base,g,patch))goto end;
    }else draft19=*g;
    if(lower19(&draft19,&draft16.p))goto end;
    t->valid++;
    line[4]=0;
    for(int j=0;j<3;j++){
        int *r=line+5+j*3;
        r[0]=probe19(&draft16.p,j,r+1);
        t->queries++;
        if(!r[0]&&!memcmp(r+1,t->args+4+j*2,8))line[4]++;
    }
    if(line[4]==3){
        t->initial++;
        for(int j=0;j<PROBES21;j++){
            int r[3];
            observe21(&draft16.p,j,r);t->queries++;
            if(memcmp(r,t->args+10+j*3,12))break;
            line[4]++;
        }
    }
    if(line[4]>t->best){
        t->best=line[4];t->start=*g;
    }
    if(line[4]==3+PROBES21){
        int sig[6];
        t->survivors++;
        for(int i=0;i<2;i++){
            observe21(&draft16.p,i+PROBES21,sig+i*3);t->queries++;
        }
        if(t->chosen<0){
            t->chosen=line[0];t->answer=draft19;
            memcpy(t->splice,patch,sizeof(patch));
            memcpy(t->signatures,sig,sizeof(sig));
        }else if(memcmp(sig,t->signatures,sizeof(sig)))t->disagree=1;
        if((sig[0]&&sig[0]!=R16_OVERFLOW)||(sig[3]&&sig[3]!=R16_OVERFLOW))t->disagree=1;
    }
end:
    line[14]=t->disagree;
    vals("TRIAL21",line,15);
}

/* For each promising executable draft, substitute elementary SSA operations,
   constants and branch destinations. Lower every edit before observation. */
static void edits21(struct trial21 *t,const struct graph19 *source,int id,int budget){
    int end=t->count+budget;
    if(end>MAX21)end=MAX21;
    struct graph19 g=*source;
    for(int n=g.n-1;n>=0&&t->count<end;n--){
        int *r=g.rows[n],op=r[0];
        if(op>=6&&op<=10){
            for(int k=6;k<=10&&t->count<end;k++)if(k!=op){
                r[0]=k;check21(t,&g,id,n,k);
            }
        }else if(op==5){
            for(int k=-1;k<=2&&t->count<end;k++)if(k!=source->rows[n][2]){
                r[2]=k;check21(t,&g,id,n,k);
            }
        }else if(op==15&&r[2]!=r[3]){
            int tmp=r[2];r[2]=r[3];r[3]=tmp;
            check21(t,&g,id,n,15);
        }
        memcpy(r,source->rows[n],24);
    }
}

/* Scope the confirmation to the exact worker, generation and candidate.
   Legacy drafts retain their original one-integer confirmation. */
static int scope21[4],pending21;
static int approve21(const char **q,int *a){
    if(!pending21)return numbers(q,a,1)&&!**q;
    int scope[4];
    return target16==scope21[0]&&draft16.column==scope21[1]&&
           draft19.generation==scope21[2]&&(int)hash19(&draft19)==scope21[3]&&
           pool16.graphs[target16].generation==scope21[2]-1&&
           numbers(q,a,1)&&numbers(q,scope,4)&&!**q&&!memcmp(scope21,scope,sizeof(scope));
}

static int command21(const char *s){
    const char *q=after(s,"/learn21 ");
    if(!q){
        if(target16<0||after(s,"/seek20 ")||after(s,"/task ")||after(s,"/new19 ")||
           after(s,"/change19 ")||after(s,"/rebind19 ")||after(s,"/program ")||after(s,"/graph "))
            pending21=0;
        return -1;
    }
    pending21=0;
    target16=-1;
    const struct model21 *m=&student21;
    if((unsigned long)student21_end-(unsigned long)m!=sizeof(*m)||
       m->magic!=0x53313252u||m->version!=1||m->width!=W17||!m->bank||m->bank>M21)
        return MALFORMED;
    int a[10+3*PROBES21];
    if(!numbers(&q,a,10+3*PROBES21)||!*q||(unsigned)a[0]>1||
       (unsigned)a[1]>2||(unsigned)a[2]>1||(unsigned)a[3]>1||!t14_get(0))return MALFORMED;
    const struct graph19 *base=pool16.graphs+a[0];
    if(base->generation==2147483647)return QUOTA;
    memset(&draft16,0,sizeof(draft16));memset(&draft19,0,sizeof(draft19));
    draft16.column=a[1];draft16.revision=t14_get(0)->version;
    struct trial21 t={.args=a,.base=base,.chosen=-1,.best=-1,.change=a[2]};
    int neural=a[3],blocked=a[2]?(!base->version||base->confirm[6]!=a[1]):pool16.jobs[a[0]].installed;
    u64 start=ticks();
    if(neural){
        propose21(q);infer_jobs++;
        for(int i=0;i<direct21.n;i++)vals("DIRECT21",direct21.rows[i],6);
    }
    u64 inference=ticks()-start;start=ticks();
    if(!blocked){
        if(neural)check21(&t,&direct21,-1,-1,0);
        rank21(neural);
        for(int i=0;i<TOP21&&i<(int)m->bank;i++){
            struct graph19 g;
            read21(order21[i],&g);
            check21(&t,&g,order21[i],-1,0);
        }
        struct graph19 best=t.start;
        if(t.best>=0)edits21(&t,&best,-2,48);
        for(int i=0;i<TOP21&&i<(int)m->bank&&t.count<MAX21;i++){
            struct graph19 g;
            read21(order21[i],&g);
            edits21(&t,&g,order21[i],8);
        }
    }
    int ok=t.chosen>=0&&!t.disagree;
    int receipt[]={t.change,neural,infer_jobs,t.count,t.valid,t.queries,
        t.chosen,blocked,t.disagree,t.initial,t.survivors,ok};
    vals("NATIVE21",receipt,12);
    value64("INFER21",inference);value64("SEARCH21",ticks()-start);
    if(!ok){say("G21 No unambiguous draft\n");return V10_CLARIFY;}
    draft19=t.answer;
    if(lower19(&draft19,&draft16.p))return MALFORMED;
    if(t.change)vals("SPLICE21",t.splice,3);
    draft19.version=1;draft19.generation=base->generation+1;
    memcpy(draft19.confirm,a+4,6*sizeof(int));
    draft19.confirm[6]=a[1];draft19.confirm[7]=3;
    draft16.decision[0]=MARK19;
    draft16.decision[1]=draft19.generation;
    draft16.decision[2]=(int)hash19(&draft19);
    draft16.decision[3]=(int)checksum17(&draft16.p);
    target16=a[0];pending21=1;
    scope21[0]=a[0];scope21[1]=a[1];scope21[2]=draft19.generation;scope21[3]=draft16.decision[2];
    vals("SCOPE21",scope21,4);
    show19(&draft19,&draft16.p);
    say("G21 Verify this worker, then /admit answer slot col generation hash or /cancel\n");
    return OK;
}
