/* Numeric G18 subset. Keep labels local to their function. Local registers are
   allocated in definition order. Register 15 is the parallel-copy temporary. */
enum { N19=96, MARK19=-19 };
static struct graph19 draft19;
static int lower19(const struct graph19 *g,struct r16_program *p){
    int entries[32],types[32],fn=-1;
    struct label18 labels[32];
    if(g->n<4||g->n>N19)return 1;
    memset(p,0,sizeof(*p));
    for(int i=0;i<32;i++)entries[i]=types[i]=-1;
    for(int i=0;i<g->n;i++){
        const int *r=g->rows[i];
        if((unsigned)r[0]>25||(unsigned)r[1]>=32||(unsigned)r[3]>=32||
           (r[0]!=5&&(unsigned)r[2]>=32)||r[4]||r[5])return 1;
        if(r[0]==22){
            if(types[r[1]]!=-1||r[2]>1||r[3])return 1;
            types[r[1]]=r[2];
        }
    }
    if(g->rows[0][0]!=22||g->rows[0][1]||types[0]!=1)return 1;
    for(int i=0;i<g->n;){
        if(g->rows[i][0]!=22)return 1;
        fn=g->rows[i++][1];
        entries[fn]=p->n;
        if(i>=g->n||g->rows[i][0]!=23||g->rows[i][1])return 1;
        memset(labels,0,sizeof(labels));
        int end=i;
        for(;end<g->n&&g->rows[end][0]!=22;end++){
            const int *r=g->rows[end];
            if(r[0]!=23)continue;
            struct label18 *d=labels+r[1];
            if(d->present)return 1;
            d->present=1;
            for(int j=end+1;j<g->n&&g->rows[j][0]==24;j++){
                if(d->count>=15||g->rows[j][2]>1)return 1;
                d->kind[d->count++]=g->rows[j][2];
            }
        }
        if(labels[0].count!=1||labels[0].kind[0]!=types[fn])return 1;
        int regs[32],kinds[32],used=0,ended=1,params=0;
        struct edge18 args[2]={0};
        for(;i<end;i++){
            const int *r=g->rows[i];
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
                    if(kinds[a]!=0||put19(p,R16_JZ,regs[a],0,0))return 1;
                    int pc=p->n-1;
                    if(edge19(p,args+1,labels+c,c))return 1;
                    p->rows[pc][2]=p->n;
                    zero=b;
                }else if(b||c||args[1].n)return 1;
                if(edge19(p,args,labels+zero,zero))return 1;
                ended=1;continue;
            }
            if(args[0].n||args[1].n)return 1;
            if(op==13||op==4){
                if(kinds[a]!=0||b||c||put19(p,op,regs[a],0,0))return 1;
                ended=op==13;continue;
            }
            if(op==19){
                if(kinds[a]!=1||kinds[b]!=0||kinds[c]!=0||
                   put19(p,op,regs[a],regs[b],regs[c]))return 1;
                continue;
            }
            if(regs[a]>=0||used>=15)return 1;
            int x=0,y=0,kind=0;
            if(op==1||op==3){if(b||c)return 1;kind=op==1;}
            else if(op==5){if(c)return 1;x=b;}
            else if(op==2||op==11){
                if(c||regs[b]<0||(op==2&&kinds[b]!=1))return 1;
                x=regs[b];kind=op==2?0:kinds[b];
            }else if(op==12){
                if(types[b]<0||types[b]!=kinds[c])return 1;
                x=b;y=regs[c];
            }else if((op>=6&&op<=10)||op==18||op==20||op==21){
                if(kinds[b]!=(op==18)||kinds[c]!=0)return 1;
                x=regs[b];y=regs[c];
            }else return 1;
            regs[a]=used++;kinds[a]=kind;
            if(put19(p,op,regs[a],x,y))return 1;
        }
        if(!ended)return 1;
        for(int j=entries[fn];j<p->n;j++)if(p->rows[j][0]==R16_JMP){
            int *dst=p->rows[j]+1;
            *dst=labels[*dst].pc;
        }
    }
    for(int i=0;i<p->n;i++)if(p->rows[i][0]==R16_CALL){
        int *callee=p->rows[i]+2;
        *callee=entries[*callee];
    }
    return r16_validate(p);
}

/* Check three visible examples. User verifies the pair (result, state) in
   each case. The workspace contract forbids modifying the supplied column. */
static int probe19(const struct r16_program *p,int index,int *pair){
    static const int samples[3][4]={{2,-3,4,0},{},{3,6,0,-1}};
    static const int sizes[]={4,0,4},initial[]={5,-2,1};
    int xs[4],used;
    memcpy(xs,samples[index],sizeof(xs));
    pair[0]=0;pair[1]=initial[index];
    int rc=r16_run(p,xs,sizes[index],pair+1,4096,pair,&used);
    return rc||memcmp(xs,samples[index],sizeof(xs));
}
static int matches19(const struct r16_program *p,const struct graph19 *g){
    for(int k=0;k<3;k++){
        int pair[2];
        if(probe19(p,k,pair)||memcmp(g->confirm+2*k,pair,sizeof(pair)))return 0;
    }
    return 1;
}
static unsigned hash19(const struct graph19 *g){
    const unsigned char *p=(const unsigned char *)g;
    unsigned h=2166136261u;
    for(unsigned i=0;i<sizeof(*g);i++)h=hash17(h,p[i]);
    return h;
}
static int check19(const struct worker16 *j,const struct graph19 *g){
    static const struct graph19 empty;
    if(j->decision[0]!=MARK19)return memcmp(g,&empty,sizeof(*g))!=0;
    struct r16_program p;
    if(j->installed!=1||g->version!=1||g->generation<1||
       j->decision[1]!=g->generation||(unsigned)j->decision[2]!=hash19(g)||
       (unsigned)j->decision[3]!=checksum17(&j->p)||j->answer!=g->confirm[0]||
       g->confirm[6]!=j->column||g->confirm[7]!=3||lower19(g,&p)||
       memcmp(&p,&j->p,sizeof(p))||!matches19(&p,g))return 1;
    for(int i=g->n;i<N19;i++)
        for(int k=0;k<6;k++)if(g->rows[i][k])return 1;
    return 0;
}
