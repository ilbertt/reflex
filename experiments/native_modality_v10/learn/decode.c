/* Native output logits choose each numerical symbol. The stack supplies only operand addressing. */
#include "decode.h"
extern const unsigned char v10_foundation_head[],v10_compact_head[],v10_distill_head[];
#ifdef V10_LINK_HEAD
extern const unsigned char v10_link_head[];
#endif

void v10_pool_qwen(const float *s,int n,int d,float out[288]){
    for(int j=0;j<96;j++){
        float mean=0,peak=-2,value=0;
        int idx=(2*j+1)*d/192;
        for(int i=0;i<n;i++){
            value=s[i*d+idx];
            value/=1+(value<0?-value:value);
            mean+=value;
            if(value>peak)peak=value;
        }
        out[j]=value;out[96+j]=mean/n;out[192+j]=peak;
    }
}

static const int *project(int arm,const float *features,int width,float logits[400]){
    const unsigned char *heads[]={v10_foundation_head,v10_compact_head,v10_distill_head
#ifdef V10_LINK_HEAD
        ,v10_link_head
#endif
    };
    if(arm<0||(unsigned)arm>=sizeof(heads)/sizeof(heads[0])||!features)return 0;
    const int *header=(const int*)heads[arm];
    if(header[0]!=0x57313052||header[1]!=width||width>1154||width<1||header[2]!=128||
       header[3]!=17||header[4]>400||header[5]>400||header[4]<1||header[5]<1)return 0;
    const int *sizes=header+6,*opts=sizes+header[3];
    const float *random=(const float*)(opts+header[4]),*coef=random+width*128;
    int logits_count=header[5];
    float hidden[128]={0},sumsq=0;
    for(int i=0;i<width;i++)for(int j=0;j<128;j++)hidden[j]+=features[i]*random[i*128+j];
    for(int j=0;j<128;j++){if(hidden[j]<0)hidden[j]=0;sumsq+=hidden[j]*hidden[j];}
    float inv;
#if defined(__i386__) || defined(__x86_64__)
    __asm__("sqrtss %1,%0":"=x"(inv):"x"(sumsq));
#else
    inv=__builtin_sqrtf(sumsq);
#endif
    float scale=.4f/(inv>1e-8f?inv:1e-8f);
    for(int i=0;i<width;i++)for(int j=0;j<logits_count;j++)logits[j]+=features[i]*coef[i*logits_count+j];
    for(int i=0;i<128;i++)for(int j=0;j<logits_count;j++)logits[j]+=hidden[i]*scale*coef[(width+i)*logits_count+j];
    for(int j=0;j<logits_count;j++)logits[j]+=coef[(width+128)*logits_count+j];
    return header;
}

int v10_decode(int arm,const float *features,int width,const int objects[][4],int count,
               struct v10_program *out,float *confidence){
    if(!confidence||!out||count<0||count>48)return 1;
    float logits[400]={0};const int *header=project(arm,features,width,logits);
    if(!header)return 1;
    const int *sizes=header+6,*opts=sizes+header[3];
    int logits_count=header[5];
    int stack[16],depth=0,cursor=0,label=0;
    out->n=0;*confidence=1e20f;
    for(int k=0;k<17;k++){
        if(sizes[k]<1||label+sizes[k]>header[4])return 1;
        int best=0;
        if(sizes[k]>1){
            if(cursor+sizes[k]>logits_count)return 1;
            float top=-1e30f,next=-1e30f;
            for(int j=0;j<sizes[k];j++){
                float x=logits[cursor+j];
                if(x>top){next=top;top=x;best=j;}else if(x>next)next=x;
            }
            if(top-next<*confidence)*confidence=top-next;
            cursor+=sizes[k];
        }
        int sym=opts[label+best];label+=sizes[k];
        if(!sym){if(depth==1)return 0;break;}
        if(sym==13){if(!out->n)return 0;break;}
        if(out->n==16)break;
        int *row=out->rows[out->n];row[0]=sym;row[1]=row[2]=row[3]=0;
        if(sym==14 || sym>=32){
            row[0]=5;
            if(sym!=14){
                int ordinal=sym-(sym>=96?96:32),found=0;
                for(int i=0;i<count;i++)if(objects[i][0]==1&&objects[i][2]>=0 && ordinal--==0){
                    if(sym>=96 && objects[i][1]==(-2147483647-1))break;
                    row[1]=sym>=96?-objects[i][1]:objects[i][1];found=1;break;
                }
                if(!found)break;
            }
        }else if(sym>=6&&sym<=12){
            int arity=sym==11?3:2;
            if(depth<arity)break;
            depth-=arity;
            for(int j=0;j<arity;j++)row[(sym==12?2:1)+j]=stack[depth+j];
        }else if(sym<1||sym>4)break;
        stack[depth++]=out->n++;
    }
    out->n=0;*confidence=-1;
    return 2;
}

/* Bounded beam search. A path is a postfix tape and an integer/Boolean type stack.
   The compiler remains the authority for reference, type, resource and isolation checks. */
struct path {
    double score;
    unsigned short bools;
    unsigned char depth,n;
    unsigned char sym[17];
};

static int precedes(const struct path *a,const struct path *b){
    if(a->score!=b->score)return a->score>b->score;
    int length=a->n<b->n?a->n:b->n;
    for(int i=0;i<length;i++)if(a->sym[i]!=b->sym[i])return a->sym[i]<b->sym[i];
    return a->n<b->n;
}

static int literal(int symbol,const int bank[48],int count,int *v){
    if(symbol==14){*v=0;return 1;}
    int index=symbol-(symbol>=96?96:32);
    if(index<0||index>=count||(symbol>=96&&bank[index]==(-2147483647-1)))return 0;
    *v=symbol>=96?-bank[index]:bank[index];
    return 1;
}

static int extend(struct path *p,int sym,const int bank[48],int count,int call){
    int depth=p->depth,type=0,arity=0;
    if(sym==14 || sym>=32){
        int ignored;if(!literal(sym,bank,count,&ignored))return 0;
    }else if(sym>=6&&sym<=12){
        if(sym==12&&!call)return 0;
        arity=sym==11?3:2;
        if(depth<arity)return 0;
        unsigned top=(p->bools>>(depth-arity))&((1u<<arity)-1);
        if(sym==11){
            if(top!=1 && top!=7)return 0;
            type=top==7;
        }else{
            if(top)return 0;
            type=sym==9||sym==10;
        }
    }else if(sym<1||sym>4)return 0;
    depth-=arity;
    p->bools=(unsigned short)((p->bools&((1u<<depth)-1))|((unsigned)type<<depth));
    p->depth=(unsigned char)(depth+1);
    p->sym[p->n++]=(unsigned char)sym;
    return 1;
}

static void from_path(const struct path *p,const int bank[48],int count,struct v10_program *out){
    int stack[16],depth=0;
    out->n=0;
    for(int i=0;i<p->n;i++){
        int s=p->sym[i];
        if(s==0||s==13)break;
        int *r=out->rows[out->n];
        r[0]=s;r[1]=r[2]=r[3]=0;
        if(s==14 || s>=32){
            r[0]=5;literal(s,bank,count,&r[1]);
        }else if(s>=6){
            int arity=s==11?3:2;depth-=arity;
            for(int j=0;j<arity;j++)r[(s==12?2:1)+j]=stack[depth+j];
        }
        stack[depth++]=out->n++;
    }
}

static int same_program(const struct v10_program *a,const struct v10_program *b){
    if(a->n!=b->n)return 0;
    for(int i=0;i<a->n;i++)for(int j=0;j<4;j++)if(a->rows[i][j]!=b->rows[i][j])return 0;
    return 1;
}

static void insert_live(struct path *live,int *n,const struct path *path){
    int at=0;
    while(at<*n&&!precedes(path,live+at))at++;
    if(at==32)return;
    if(*n<32)(*n)++;
    for(int j=*n-1;j>at;j--)live[j]=live[j-1];
    live[at]=*path;
}

static void insert_final(const struct path *p,const int bank[48],int count,
                         struct path best[5],struct v10_program out[5],int *n){
    struct v10_program program={0};
    from_path(p,bank,count,&program);
    int duplicate=-1;
    for(int i=0;i<*n;i++)if(same_program(out+i,&program)){duplicate=i;break;}
    if(duplicate>=0){
        if(!precedes(p,best+duplicate))return;
        for(int i=duplicate;i+1<*n;i++){best[i]=best[i+1];out[i]=out[i+1];}
        (*n)--;
    }
    int at=0;
    while(at<*n&&!precedes(p,best+at))at++;
    if(at>=5)return;
    if(*n<5)(*n)++;
    for(int i=*n-1;i>at;i--){best[i]=best[i-1];out[i]=out[i-1];}
    best[at]=*p;out[at]=program;
}

int v10_candidates(int arm,const float *features,int width,const int objects[][4],int count,
                   int has_object0,struct v10_program out[5]){
    if(!out||count<0||count>48)return 0;
    float logits[400]={0};
    const int *h=project(arm,features,width,logits);
    if(!h)return 0;
    const int *sizes=h+6,*opts=sizes+17;
    int bank[48],nvalues=0,lp[18]={0},sp[18]={0};
    double pad[18]={0};
    int fills[18]={0};
    for(int i=0;i<count;i++)if(objects[i][0]==1&&objects[i][2]>=0)bank[nvalues++]=objects[i][1];
    for(int i=0;i<17;i++){
        lp[i+1]=lp[i]+sizes[i];sp[i+1]=sp[i]+(sizes[i]>1?sizes[i]:0);
        if(sizes[i]<1||lp[i+1]>h[4]||sp[i+1]>h[5])return 0;
    }
    fills[17]=1;
    for(int i=16;i>=0;i--)for(int j=0;j<sizes[i];j++)if(opts[lp[i]+j]==0 && fills[i+1]){
        fills[i]=1;pad[i]=pad[i+1]+(sizes[i]>1?logits[sp[i]+j]:0);
    }
    struct path beam[32]={0},next[32],best[5];
    int live=1,used=0;
    for(int i=0;i<17&&live;i++){
        int nn=0;
        for(int b=0;b<live;b++)for(int j=0;j<sizes[i];j++){
            int sym=opts[lp[i]+j];
            struct path p=beam[b];
            p.score+=sizes[i]>1?logits[sp[i]+j]:0;
            if(sym==0||sym==13){
                if(fills[i+1] && ((sym==0&&p.depth==1&&p.bools==0)||(sym==13&&i==0))){
                    p.sym[p.n++]=(unsigned char)sym;p.score+=pad[i+1];
                    insert_final(&p,bank,nvalues,best,out,&used);
                }
            }else if(i<16 && extend(&p,sym,bank,nvalues,has_object0)){
                insert_live(next,&nn,&p);
            }
        }
        for(int b=0;b<nn;b++)beam[b]=next[b];
        live=nn;
    }
    return used;
}
