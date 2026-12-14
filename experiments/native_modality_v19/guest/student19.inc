/* A portable numerical graph generator and a single-site correction head.
   The only byte-string input is the human request. There is no tokenizer,
   language-vocabulary projection, executable bank or text-generation API. */
enum { D19=1024, L19=48, K19=16, H19=122, R19=W17+H19+12 };
struct model19 {
    unsigned magic,version,width,limit;
    float scale[D19],words[D19][W17],position[L19+1][W17];
    float layer[W17][W17],bias[W17],head[H19][W17],offset[H19];
    float query[K19*3][W17],qb[K19*3],key[L19+1][K19],tag[26][K19];
    float fix[W17][R19],fb[W17],score[H19+1][W17],sb[H19+1];
};
extern const struct model19 student19;
extern const unsigned char student19_end[];
static const char role19[26][4]={
    "","D","DR","D","S","DI","DSS","DSS","DSS","DSS","DSS","DV",
    "DFV","S","L","SLL","DSK","R","DRS","RSS","DSS","DSS","FK","L","DK","EV"
};
struct live19 {int size,kind[15],pc[15],op[15];};
static float hidden19[L19+1][W17];
static int fits19(char role,int type){
    return role=='V'||(role=='S'&&type==0)||(role=='R'&&type==1);
}
static int advance19(struct live19 *live,const int *r,int t){
    int op=r[0];
    if(op==22||op==23)live->size=0;
    if(role19[op][0]!='D')return 0;
    int pos=live->size;
    if(pos>=15||r[1]!=pos)return 1;
    if(op==11&&(unsigned)r[2]>=(unsigned)pos)return 1;
    int kind=op==24?r[2]:op==11?live->kind[r[2]]:op==1;
    if((unsigned)kind>1)return 1;
    live->kind[pos]=kind;
    live->pc[pos]=t;
    live->op[pos]=op;
    live->size++;
    return 0;
}
static int pointer19(const struct live19 *live,const float *z,int port,char role){
    const struct model19 *m=&student19;
    float q[K19];
    for(int k=0;k<K19;k++){
        int i=port*K19+k;
        q[k]=dot17(z,m->query[i])+m->qb[i];
    }
    int winner=-1;float top=0;
    for(int i=0;i<live->size;i++){
        if(!fits19(role,live->kind[i]))continue;
        float score=0;
        for(int k=0;k<K19;k++)score+=q[k]*(m->key[live->pc[i]][k]+m->tag[live->op[i]][k]);
        if(winner<0||score>top){winner=i;top=score;}
    }
    return winner;
}
static int predict19(const char *s,struct graph19 *g,const struct graph19 *base,
                     int *updates,int *pointers){
    const struct model19 *m=&student19;
    if((unsigned long)student19_end-(unsigned long)m!=sizeof(*m)||
       m->magic!=0x53393152u||m->version!=1||m->width!=W17||m->limit!=L19)return 1;
    float bag[D19]={0},x[W17]={0};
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
    if(!(norm>0))return 1;
    norm=__builtin_sqrtf(norm);
    for(int k=0;k<D19;k++)if(bag[k]){
        for(int j=0;j<W17;j++)x[j]+=m->words[k][j]*(bag[k]/norm);
    }
    struct live19 live={0};
    if(base)*g=*base;
    for(int t=0;t<=L19;t++){
        float a[W17],*z=hidden19[t];
        for(int j=0;j<W17;j++){
            float v=x[j]+m->position[t][j];
            a[j]=v>0?v:0;
        }
        for(int j=0;j<W17;j++){
            float v=dot17(a,m->layer[j])+m->bias[j];
            z[j]=v>0?v:0;
        }
        int op=best17(z,m->head,m->offset,0,25);
        if(!op){
            if(base&&t<base->n){
                for(int n=base->n-1;n>=t;n--){
                    int del[]={28,n,0};
                    vals("EDIT19",del,3);(*updates)++;
                    memset(g->rows[n],0,sizeof(g->rows[n]));
                }
            }
            g->n=t;
            return 0;
        }
        if(t==L19||op==16||op==17)return 2;
        int r[6]={op,0,0,0,0,0};
        for(int j=0;j<3;j++){
            char role=role19[op][j];
            if(!role)break;
            if(role=='D')r[j+1]=live.size;
            else if(role=='S'||role=='R'||role=='V'){
                int ptr=pointer19(&live,z,j,role);
                if(ptr<0)return 3;
                r[j+1]=ptr;
                (*pointers)++;
                int receipt[]={t,j+1,live.pc[ptr],live.op[ptr],live.kind[ptr],ptr};
                vals("PTR19",receipt,6);
            }else{
                int start=26+32*j;
                r[j+1]=best17(z,m->head,m->offset,start,start+31)-start;
            }
        }
        if(advance19(&live,r,t))return 4;
        if(base&&t<base->n&&!memcmp(base->rows[t],r,sizeof(r)))continue;
        if(base){
            int cmd[]={t<base->n?27:26,t,0,op,r[1],r[2],r[3],0,0};
            vals("EDIT19",cmd,9);
            (*updates)++;
        }
        memcpy(g->rows[t],r,sizeof(r));
        if(t>=g->n)g->n=t+1;
    }
    return 2;
}
static float number19(int x){
    return x<-16?-1.0f:x>16?1.0f:(float)x/16.0f;
}
static int correct19(struct graph19 *g,const struct r16_program *p,int invalid){
    if(invalid||!g->n||g->n>L19)return 0;
    const struct model19 *m=&student19;
    float effect[12];
    for(int k=0;k<3;k++){
        int pair[2];
        if(probe19(p,k,pair))return 0;
        for(int j=0;j<2;j++){
            effect[2*k+j]=number19(pair[j]);
            effect[6+2*k+j]=number19(g->confirm[2*k+j]);
        }
    }
    const int offset[]={0,26,58,90};
    int row=-1,field=-1,replacement=-1;
    float top=0;
    struct live19 live={0};
    for(int t=0;t<g->n;t++){
        const int *r=g->rows[t];
        float h[W17];
        for(int j=0;j<W17;j++){
            const float *w=m->fix[j];
            float v=m->fb[j]+dot17(hidden19[t],w)/8.0f;
            for(int f=0;f<4;f++){
                if((unsigned)r[f]>=(f?32u:26u))return 0;
                v+=w[W17+offset[f]+r[f]];
            }
            for(int n=0;n<12;n++)v+=w[W17+H19+n]*effect[n];
            h[j]=v>0?v:0;
        }
        float site=dot17(h,m->score[0])+m->sb[0];
        if(row<0||site>top){
            int candidate=-1,col=-1;float best=0;
            for(int f=0;f<4;f++){
                char role=f?role19[r[0]][f-1]:'O';
                if(!role||role=='D')continue;
                for(int v=0;v<(f?32:26);v++){
                    if(v==r[f])continue;
                    if(!f&&!(r[0]>=6&&r[0]<=10&&v>=6&&v<=10))continue;
                    if((role=='V'||role=='R'||role=='S')&&
                       (v>=live.size||!fits19(role,live.kind[v])))continue;
                    int k=1+offset[f]+v;
                    float score=dot17(h,m->score[k])+m->sb[k];
                    if(candidate<0||score>best){candidate=v;col=f;best=score;}
                }
            }
            if(candidate>=0){row=t;field=col;replacement=candidate;top=site;}
        }
        if(advance19(&live,r,t))return 0;
    }
    if(row<0)return 0;
    int *r=g->rows[row];
    r[field]=replacement;
    int edit[]={field?29:27,row,field,replacement,r[1],r[2],r[3],0,0};
    vals("FIX19",edit,field?4:9);
    return 1;
}
