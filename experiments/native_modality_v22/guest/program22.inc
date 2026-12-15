/* One learned autoregressive graph. Input replies never reach the proposal. */
enum { O22=26,A22=40,OFF22=8,L22=4 };
struct layer22 { float weight[W17][2*W17],bias[W17]; };
struct model22 {
    unsigned magic,version,width,limit;
    float scale[B17],words[B17][W17],pos[N19+1][W17];
    float prev[O22+3*A22][W17],condition[O22][W17];
    struct layer22 layers[L22];
    float op[O22][W17],op_bias[O22],arg[3*A22][W17],arg_bias[3*A22];
};
extern const struct model22 student22;
extern const unsigned char student22_end[];
#include "encode22.inc"

/* History for four dilated causal layers, each delay at most eight. */
static float history22[L22][9][W17];
static const char *const role22[O22]={
    "", "D","DR","D","S","DI","DSS","DSS","DSS","DSS","DSS",
    "DV","DFV","S","L","SLL","DSK","R","DRS","RSS","DSS","DSS","FK","L","DK","EV"
};
static int legal22(int op,int previous,int entry,int count,const int *kind){
    if(previous<0)return op==22;
    if(previous==22)return op==23;
    if(previous==23&&entry)return op==24;
    if(previous>=13&&previous<=15)return !op||op==22||op==23;
    if(previous==25&&op!=25&&op!=14&&op!=15)return 0;
    if(!op||op==22||op==23||op==16||op==17||op==19)return 0;
    if(op==24&&(entry||(previous!=23&&previous!=24)))return 0;
    if(role22[op][0]=='D'&&count>=15)return 0;
    for(const char *r=role22[op];*r;r++){
        if(*r!='V'&&*r!='R'&&*r!='S')continue;
        int found=0;
        for(int k=0;k<count;k++)found|=(*r=='V'||kind[k]==(*r=='R'));
        if(!found)return 0;
    }
    return 1;
}

static int argument22(const struct model22 *m,const float *x,int port,char role,
                      int count,const int *kind){
    int answer=-1,found=0;
    float top=0;
    for(int a=role=='I'?-OFF22:0;a<32;a++){
        if((role=='V'||role=='R'||role=='S')&&
           (a>=count||(role!='V'&&kind[a]!=(role=='R'))))continue;
        if((role=='E'||role=='K')&&a>1)continue;
        int slot=port*A22+OFF22+a;
        float s=dot17(x,m->arg[slot])+m->arg_bias[slot];
        if(!found||s>top){answer=a;top=s;found=1;}
    }
    return answer;
}

static int propose22(const struct model22 *m,const char *s,struct graph19 *g){
    float prompt[W17],h[W17],next[W17];
    int count=0,kind[15]={0},owner=-1,block=-1,signature=0;
    const int start[4]={0};
    memset(g,0,sizeof(*g));
    if(encode22(m,s,prompt))return 1;
    for(int n=0;n<=N19;n++){
        const int *p=n?g->rows[n-1]:start;
        for(int j=0;j<W17;j++){
            float v=m->prev[p[0]][j];
            for(int k=0;k<3;k++)v+=m->prev[O22+k*A22+OFF22+p[k+1]][j];
            h[j]=prompt[j]+m->pos[n][j]+.5f*v;
        }
        for(int b=0;b<L22;b++){
            const struct layer22 *layer=m->layers+b;
            int prev=n-(1<<b);
            memcpy(history22[b][n%9],h,sizeof(h));
            for(int j=0;j<W17;j++){
                const float *w=layer->weight[j];
                float v=dot17(h,w);
                if(prev>=0)v+=dot17(history22[b][prev%9],w+W17);
                v+=layer->bias[j];
                next[j]=h[j]+(v>0?v:0);
            }
            memcpy(h,next,sizeof(h));
        }
        float top=0;
        int op=-1;
        for(int k=0;k<O22;k++)if(legal22(k,n?p[0]:-1,block==0,count,kind)){
            float score=dot17(h,m->op[k])+m->op_bias[k];
            if(op<0||score>top){op=k;top=score;}
        }
        if(!op)return 0;
        if(op<0||n==N19)return 2;
        int *r=g->rows[n];
        r[0]=op;
        for(int j=0;j<W17;j++){
            float v=h[j]+m->condition[op][j];
            next[j]=v>0?v:0;
        }
        if(op==22){
            if(++owner>=32)return 3;
            block=-1;count=0;
            signature=owner?argument22(m,next,1,'K',count,kind):1;
            r[1]=owner;r[2]=signature;
        }else if(op==23){
            if(++block>=32)return 3;
            count=0;r[1]=block;
        }else{
            for(int j=0;role22[op][j];j++){
                char role=role22[op][j];
                if(role=='D')r[j+1]=count;
                else if(op==24&&block==0)r[j+1]=signature;
                else r[j+1]=argument22(m,next,j,role,count,kind);
            }
            if(role22[op][0]=='D'){
                kind[count]=(op==1)?1:(op==11?kind[r[2]]:op==24?r[2]:0);
                count++;
            }
        }
        g->n++;
    }
    return 2;
}

static int command22(const char *s){
    const char *q=after(s,"/direct22 ");
    if(!q)return -1;
    target16=-1;pending21=0;
    const struct model22 *m=&student22;
    if((unsigned long)student22_end-(unsigned long)m!=sizeof(*m)||
       m->magic!=0x53323252u||m->version!=1||m->width!=W17||m->limit!=N19)
        return MALFORMED;
    /* Slot and column, three initial pairs, six status/result/state triples. */
    int a[8+3*PROBES21];
    if(!numbers(&q,a,8+3*PROBES21)||!*q||(unsigned)a[0]>1||
       (unsigned)a[1]>2||!t14_get(0))return MALFORMED;
    const struct graph19 *base=pool16.graphs+a[0];
    if(pool16.jobs[a[0]].installed||base->generation==2147483647)return STALE;
    memset(&draft16,0,sizeof(draft16));
    draft16.column=a[1];draft16.revision=t14_get(0)->version;
    u64 start=ticks();
    int rc=propose22(m,q,&draft19);
    infer_jobs++;
    u64 inference=ticks()-start;
    for(int i=0;i<draft19.n;i++)vals("DIRECT22",draft19.rows[i],6);
    start=ticks();
    int valid=!rc&&!lower19(&draft19,&draft16.p);
    int hits=0;
    if(valid){
        for(int i=0;i<3+PROBES21;i++){
            int r[4]={i,0,0,0};
            if(i<3){
                r[1]=probe19(&draft16.p,i,r+2);
                hits+=!r[1]&&!memcmp(r+2,a+2+2*i,8);
            }else{
                observe21(&draft16.p,i-3,r+1);
                hits+=!memcmp(r+1,a+8+3*(i-3),12);
            }
            vals("PROBE22",r,4);
        }
    }
    int ok=valid&&hits==3+PROBES21;
    int receipt[]={infer_jobs,rc,draft19.n,valid,hits,ok};
    vals("NATIVE22",receipt,6);
    value64("INFER22",inference);value64("VERIFY22",ticks()-start);
    if(!ok){say("G22 Direct proposal rejected\n");return V10_CLARIFY;}
    draft19.version=1;draft19.generation=base->generation+1;
    memcpy(draft19.confirm,a+2,6*sizeof(int));
    draft19.confirm[6]=a[1];draft19.confirm[7]=3;
    draft16.decision[0]=MARK19;
    draft16.decision[1]=draft19.generation;
    draft16.decision[2]=(int)hash19(&draft19);
    draft16.decision[3]=(int)checksum17(&draft16.p);
    target16=a[0];pending21=1;
    scope21[0]=a[0];scope21[1]=a[1];scope21[2]=draft19.generation;scope21[3]=draft16.decision[2];
    vals("SCOPE21",scope21,4);
    show19(&draft19,&draft16.p);
    say("G22 Verify worker, then /admit answer slot col generation hash or /cancel\n");
    return OK;
}
