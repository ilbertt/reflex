/* COM2 numerical extensions. No text is ever decoded into an operation. */
static int valid26(const struct state26 *u){
    if((unsigned)u->allocated>255||u->receipt<0||u->committed<0)return 0;
    for(int j=0;j<4;j++){
        if(!l25_plain(u->names[j],16))return 0;
        const int *p=u->objective[j];
        if((unsigned)p[0]>255||(unsigned)p[1]>256||!!p[0]!=!!p[1])return 0;
        const unsigned char *text=(const unsigned char *)(p+2);
        for(int i=0;i<256;i++){
            if(i<p[1]?(text[i]<32||text[i]>126):text[i]!=0)return 0;
        }
    }
    return 1;
}

static int row26(struct l25_data *s,int i,const int *w,int n){
    if(i<0||i>s->rows||i>=256||!s->cols)return 4;
    int k=0;
    for(int j=0;j<s->cols;j++){
        int type=s->col[j].type;
        if(k>=n)return 1;
        if(type==2){
            if(k+16>n||l25_string(s->text[i][j],16,w+k))return 1;
            k+=16;s->row[i][j]=i*6+j+1;
        }else{
            if(type==3&&!l25_date(w[k]))return 1;
            s->row[i][j]=w[k++];
        }
    }
    if(k!=n)return 1;
    if(i==s->rows)s->rows++;
    int todo=0;
    for(int j=0;j<4;j++)if(s->fn[j].event==1)todo|=1<<j;
    return l25_run(s,todo,1);
}

static int mutate26(struct l25_data *s,int op,const int *w,int n){
    struct state26 *u=&s->unit;
    if(op==39){
        if(n!=17||!w[0]||!w[1])return 1;
        int j=l25_find(s,w[0]);
        if(j<0||l25_string(u->names[j],16,w+1))return 1;
        for(int k=0;k<4;k++)if(j!=k&&!memcmp(u->names[j],u->names[k],16))return 2;
        return 0;
    }
    if(op==24)return row26(s,s->rows,w,n);
    if(op==25){
        if(n<2||w[0]>=0||w[0]<-s->rows)return 4;
        return row26(s,-1-w[0],w+1,n-1);
    }
    if(op==38){
        if(n<2||n>258||w[0]<401||w[0]>404||(unsigned)w[1]>255||
           !!w[1]!=(n>2))return 1;
        int *p=u->objective[w[0]-401];
        p[0]=w[1];p[1]=n-2;
        unsigned char *text=(unsigned char *)(p+2);
        memset(text,0,256);
        for(int i=2;i<n;i++){
            if(w[i]<32||w[i]>126)return 1;
            text[i-2]=(unsigned char)w[i];
        }
        return 0;
    }
    if(!n||w[0]<301||w[0]>308)return 4;
    int i=w[0]-301,bit=1<<i;
    if(op==26){
        if(n!=1||(u->allocated&bit))return 2;
        u->allocated|=bit;u->cell[i]=0;return 0;
    }
    if(!(u->allocated&bit))return 2;
    if(op==27&&n==2){u->cell[i]=w[1];return 0;}
    if(op==28&&n==2&&w[1]>=301&&w[1]<=308){
        int j=w[1]-301;
        if(!(u->allocated&(1<<j)))return 2;
        u->cell[i]=u->cell[j];return 0;
    }
    if(op==29&&n==1){u->cell[i]=0;u->allocated&=~bit;return 0;}
    return 1;
}

/* One selected operation, evaluated by the same R16 lowering as a graph.
   No definition, result or focus is published by a one-shot evaluation. */
static int scalar26(int op,const int *args,int n,int *result,int *used){
    if(op<7||op>20||n!=(op==18?3:op==17||op>=19?1:2))return 1;
    struct l25_fn f={.steps=n+2};
    for(int i=0;i<n;i++){f.tape[i][0]=2;f.tape[i][1]=args[i];}
    f.tape[n][0]=op;f.tape[n+1][0]=22;
    struct r16_program p;
    if(l25_compile(&l25_current,&f,&p,1))return 1;
    int state=0;
    return r16_run(&p,0,0,&state,128,result,used);
}

/* Two isolated cooperative jobs. Each grant advances only one selected
   worker. No scheduler or discretionary retry is hidden inside a grant. */
static int control26(int op,struct worker26 *j,const int *w,int n){
    if(op==32){
        if(n!=4||w[0]<7||w[0]>16||w[3]<1||w[3]>4096)return 1;
        if(j->phase>=1&&j->phase<=3)return 2;
        *j=(struct worker26){.phase=1,.op=w[0],.value=w[1],.operand=w[2],.remaining=w[3]};
        return 0;
    }
    if(n||j->phase<1||j->phase>3)return 2;
    if(op==34&&j->phase==2){j->phase=3;return 0;}
    if(op==35&&j->phase==3){j->phase=2;return 0;}
    if(op==36){j->phase=6;j->remaining=0;return 0;}
    if(op!=33||j->phase==3)return 2;
    int args[]={j->value,j->operand},out=0,used=0;
    j->error=scalar26(j->op,args,2,&out,&used);
    j->fuel+=used;
    if(j->error){j->phase=5;return 0;}
    j->value=out;j->completed++;
    j->phase=--j->remaining?2:4;
    return 0;
}

static int immediate26(const int *w,int n,int *out){
    int op=w[0];
    out[0]=2;
    if(w[1]!=l25_current.rev||w[2]!=l25_tx)return 1;
    if(op==31&&n>=4){
        out[1]=out[2]=0;
        out[0]=scalar26(w[3],w+4,n-4,out+1,out+2);
        return 3;
    }
    if(op==37&&n==3){
        out[0]=0;
        memcpy(out+1,jobs26,sizeof jobs26);
        return 17;
    }
    if(l25_tx||n<4||w[3]<201||w[3]>202)return 1;
    struct worker26 *j=&jobs26[w[3]-201];
    out[0]=control26(op,j,w+4,n-4);
    memcpy(out+1,j,sizeof *j);
    return 9;
}
