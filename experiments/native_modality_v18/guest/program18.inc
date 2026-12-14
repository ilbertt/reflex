/* Included following program.inc. Symbolic action head, resident inference only. */
enum { N18=48, D18=1024, H18=122 };
struct model18 {
    unsigned magic,version,width,limit;
    float scale[D18],words[D18][W17],position[N18+1][W17];
    float layer[W17][W17],bias[W17],head[H18][W17],offset[H18];
};
extern const struct model18 student18;
extern const unsigned char student18_end[];
struct graph18 {int n,row[N18][6];};

static int predict18(const char *s,struct graph18 *g){
    const struct model18 *m=&student18;
    if((unsigned long)student18_end-(unsigned long)m!=sizeof(*m)||
       m->magic!=0x53383152u||m->version!=1||m->width!=W17||m->limit!=N18)return 1;
    float bag[D18]={0},x[W17]={0},a[W17],z[W17];
    int i=0;
    while(s[i]){
        if(i>=1024)return 1;
        if(!char17(s[i])){i++;continue;}
        unsigned h=2166136261u;
        while(char17(s[i])){
            if(i>=1024)return 1;
            h=hash17(h,char17(s[i++]));
        }
        bag[(h^(h>>16))%D18]++;
    }
    float norm=0;
    for(int k=0;k<D18;k++){
        bag[k]*=m->scale[k];
        norm+=bag[k]*bag[k];
    }
    if(!(norm>0))return 1;
    norm=__builtin_sqrtf(norm);
    for(int k=0;k<D18;k++)if(bag[k]){
        for(int j=0;j<W17;j++)x[j]+=m->words[k][j]*(bag[k]/norm);
    }
    for(int t=0;t<=N18;t++){
        for(int j=0;j<W17;j++){
            float v=x[j]+m->position[t][j];
            a[j]=v>0?v:0;
        }
        for(int j=0;j<W17;j++){
            float v=dot17(a,m->layer[j])+m->bias[j];
            z[j]=v>0?v:0;
        }
        int op=best17(z,m->head,m->offset,0,25);
        if(!op)return 0;
        if(t==N18)return 2;
        int *row=g->row[g->n++];
        row[0]=op;
        for(int j=0;j<3;j++){
            int base=26+32*j;
            row[j+1]=best17(z,m->head,m->offset,base,base+31)-base;
        }
    }
    return 2;
}

/* Subset: one function, scalar and input-array parameters, up to 15
   definitions per block. Map definition order to local registers. */
struct edge18 {int n,reg[15],kind[15];};
struct label18 {int present,pc,count,kind[15];};
static int put18(struct r16_program *p,int op,int a,int b,int c){
    if(p->n>=L17)return 1;
    int *r=p->rows[p->n++];
    r[0]=op;r[1]=a;r[2]=b;r[3]=c;
    return 0;
}
static int edge18(struct r16_program *p,struct edge18 *e,const struct label18 *to,int label){
    if(!to->present||e->n!=to->count)return 1;
    for(int i=0;i<e->n;i++){
        if(e->kind[i]!=to->kind[i])return 1;
        if(e->reg[i]==i)e->reg[i]=-1;
    }
    for(;;){
        int next=-1,cycle=-1;
        for(int i=0;i<e->n;i++)if(e->reg[i]>=0){
            int used=0;
            for(int j=0;j<e->n;j++)if(e->reg[j]==i)used=1;
            if(!used){next=i;break;}
            cycle=i;
        }
        if(next>=0){
            if(put18(p,R16_MOV,next,e->reg[next],0))return 1;
            e->reg[next]=-1;
        }else if(cycle>=0){
            if(put18(p,R16_MOV,15,cycle,0))return 1;
            for(int j=0;j<e->n;j++)if(e->reg[j]==cycle)e->reg[j]=15;
        }else break;
    }
    return put18(p,R16_JMP,label,0,0);
}

static int lower18(const struct graph18 *g,struct r16_program *p){
    struct label18 labels[32]={0};
    if(g->n<4||g->n>N18)return 1;
    for(int i=0;i<g->n;i++){
        const int *r=g->row[i];
        if((unsigned)r[0]>25||(unsigned)r[1]>=32||(unsigned)r[2]>=32||
           (unsigned)r[3]>=32||r[4]||r[5])return 1;
    }
    const int *first=g->row[0];
    if(first[0]!=22||first[1]||first[2]!=1||first[3]||
       g->row[1][0]!=23||g->row[1][1])return 1;
    for(int i=1;i<g->n;i++)if(g->row[i][0]==23){
        struct label18 *d=labels+g->row[i][1];
        if(d->present)return 1;
        d->present=1;
        for(int j=i+1;j<g->n&&g->row[j][0]==24;j++){
            if(d->count>=15||g->row[j][2]>1)return 1;
            d->kind[d->count++]=g->row[j][2];
        }
    }
    if(labels[0].count!=1||labels[0].kind[0]!=1)return 1;
    int regs[32],kinds[32],used=0,ended=1,params=0;
    struct edge18 args[2]={0};
    for(int i=1;i<g->n;i++){
        const int *r=g->row[i];
        int op=r[0],a=r[1],b=r[2],c=r[3];
        if(op==23){
            if(!ended||b||c)return 1;
            labels[a].pc=p->n;used=0;ended=0;params=1;
            for(int j=0;j<32;j++){regs[j]=-1;kinds[j]=-1;}
            args[0].n=args[1].n=0;
            continue;
        }
        if(ended)return 1;
        if(op==24){
            if(!params||regs[a]>=0||used>=15||c)return 1;
            regs[a]=used++;kinds[a]=b;
            continue;
        }
        params=0;
        if(op==25){
            if(a>1||c||regs[b]<0||args[a].n>=15)return 1;
            int k=args[a].n++;
            args[a].reg[k]=regs[b];args[a].kind[k]=kinds[b];
            continue;
        }
        if(op==14||op==15){
            int zero=a;
            if(op==15){
                if(kinds[a]!=0||put18(p,R16_JZ,regs[a],0,0))return 1;
                int pc=p->n-1;
                if(edge18(p,args+1,labels+c,c))return 1;
                p->rows[pc][2]=p->n;
                zero=b;
            }else if(b||c||args[1].n)return 1;
            if(edge18(p,args,labels+zero,zero))return 1;
            ended=1;continue;
        }
        if(args[0].n||args[1].n)return 1;
        if(op==13||op==4){
            if(kinds[a]!=0||b||c||put18(p,op,regs[a],0,0))return 1;
            ended=op==13;continue;
        }
        if(op==19){
            if(kinds[a]!=1||kinds[b]!=0||kinds[c]!=0||
               put18(p,op,regs[a],regs[b],regs[c]))return 1;
            continue;
        }
        if(regs[a]>=0||used>=15)return 1;
        int x=0,y=0,kind=0;
        if(op==1||op==3){if(b||c)return 1;kind=op==1;}
        else if(op==5){if(c)return 1;x=b;}
        else if(op==2||op==11){
            if(c||regs[b]<0||(op==2&&kinds[b]!=1))return 1;
            x=regs[b];kind=op==2?0:kinds[b];
        }else if((op>=6&&op<=10)||op==18||op==20||op==21){
            if(kinds[b]!=(op==18)||kinds[c]!=0)return 1;
            x=regs[b];y=regs[c];
        }else return 1;
        regs[a]=used++;kinds[a]=kind;
        if(put18(p,op,regs[a],x,y))return 1;
    }
    if(!ended)return 1;
    for(int i=0;i<p->n;i++)if(p->rows[i][0]==R16_JMP){
        int *dst=p->rows[i]+1;
        *dst=labels[*dst].pc;
    }
    return r16_validate(p);
}

static int command18(const char *s){
    const char *q=after(s,"/graph ");
    if(!q)return -1;
    target16=-1;
    int v[2];
    if(!numbers(&q,v,2)||!q[0]||(unsigned)v[0]>1||(unsigned)v[1]>2||
       !t14_get(0))return MALFORMED;
    memset(&draft16,0,sizeof(draft16));
    draft16.column=v[1];draft16.revision=t14_get(0)->version;
    struct graph18 g={0};
    u64 t=ticks();
    int rc=predict18(q,&g);
    u64 elapsed=ticks()-t;
    infer_jobs++;
    t=ticks();
    int invalid=rc?1:lower18(&g,&draft16.p);
    u64 validation=ticks()-t;
    for(int i=0;i<g.n;i++)vals("ACTION18",g.row[i],6);
    if(!invalid)for(int i=0;i<draft16.p.n;i++)vals("ROW18",draft16.p.rows[i],4);
    int meta[]={v[0],v[1],g.n,draft16.p.n,rc,invalid,infer_jobs};
    vals("NATIVE18",meta,7);value64("INFER18",elapsed);value64("VALIDATE18",validation);
    if(invalid){say("PASS18 Invalid symbolic draft\n");return V10_CLARIFY;}
    draft16.decision[0]=MARK17;draft16.decision[1]=draft16.p.n;
    draft16.decision[2]=(int)checksum17(&draft16.p);
    target16=v[0];
    say("CHECK18 2 -3 4 0   STATE 5   /admit answer  or  /cancel\n");
    return OK;
}
