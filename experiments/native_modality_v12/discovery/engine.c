/* Quota-limited typed SSA variation and counterexample-guided beam search. */
#include "discovery.h"
#include <limits.h>

enum {MAX_TRIES=768, ELITE=12, MAX_ROOTS=96};
static struct v10_program history[MAX_TRIES];
static struct v12_family origins[MAX_TRIES];
static int attempted,rank_offset;
int v12_origin(int rank,struct v12_family *out){
    rank-=rank_offset;
    if(rank<1||rank>attempted||!out)return 0;
    *out=origins[rank-1];return 1;
}
int v12_ancestor(int rank,struct v10_program *out){
    rank-=rank_offset;
    if(rank<1||rank>attempted||!out||!history[rank-1].n)return 0;
    *out=history[rank-1];return 1;
}
static unsigned draw(unsigned *state){
    unsigned x=*state;x^=x<<13;x^=x>>17;x^=x<<5;return *state=x;
}
static int same(const struct v10_program *p,const struct v10_program *q){
    if(p->n!=q->n)return 0;
    for(int i=0;i<p->n;i++)for(int j=0;j<4;j++)if(p->rows[i][j]!=q->rows[i][j])return 0;
    return 1;
}
static int put(struct v10_program *p,int op,int a,int b,int c){
    if(p->n>=V10_ROWS||(a<0&&op!=V10_IMM)||b<0||c<0)return -1;
    int i=p->n++;p->rows[i][0]=op;p->rows[i][1]=a;p->rows[i][2]=b;p->rows[i][3]=c;
    return i;
}
static int ref_count(int op){return op<=V10_IMM?0:op==V10_SELECT?3:2;}
static int ref_start(int op){return op==V10_CALL?2:1;}
static int typed(const struct v10_program *p,int mask){
    int t[V10_ROWS];
    if(p->n<=0||p->n>V10_ROWS)return 0;
    for(int i=0;i<p->n;i++){
        const int *r=p->rows[i];int op=r[0];
        if(op<V10_X||op>V10_CALL)return 0;
        if(op<=V10_IMM){if(r[2]||r[3]||(op<V10_IMM&&r[1]))return 0;t[i]=0;continue;}
        int start=ref_start(op),n=ref_count(op);
        for(int j=start;j<start+n;j++)if((unsigned)r[j]>=(unsigned)i)return 0;
        if(op==V10_SELECT){if(!t[r[1]]||t[r[2]]!=t[r[3]])return 0;t[i]=t[r[2]];}
        else {
            if(t[r[start]]||t[r[start+1]])return 0;
            if(op==V10_CALL){if((unsigned)r[1]>=4||!(mask&(1<<r[1])))return 0;}
            else if(r[3])return 0;
            t[i]=op==V10_LT||op==V10_EQ;
        }
    }
    return !t[p->n-1];
}
static int node(const struct v10_program *p,int which,int lo,int hi){
    int found[V10_ROWS],n=0;
    for(int i=0;i<p->n;i++)if(p->rows[i][0]>=lo&&p->rows[i][0]<=hi)found[n++]=i;
    return n?found[(unsigned)which%(unsigned)n]:-1;
}
static int copy_node(struct v10_program *out,const struct v10_program *p,int i,int mapped[V10_ROWS]){
    if(i<0||i>=p->n)return -1;
    if(mapped[i])return mapped[i]-1;
    int r[4];for(int j=0;j<4;j++)r[j]=p->rows[i][j];
    int s=ref_start(r[0]),end=s+ref_count(r[0]);
    for(int j=s;j<end;j++){
        if(r[j]>=i)return -1;
        r[j]=copy_node(out,p,r[j],mapped);
        if(r[j]<0)return -1;
    }
    int at=put(out,r[0],r[1],r[2],r[3]);
    if(at>=0)mapped[i]=at+1;
    return at;
}
static int leaf(struct v10_program *p,int v,const int *lit,int n){
    v=(unsigned)v%(unsigned)(4+n);
    return v<4?put(p,v+1,0,0,0):put(p,V10_IMM,lit[v-4],0,0);
}
static int slot(int mask,unsigned index){
    for(int n=0;n<4;n++){int j=(index+n)%4;if(mask&(1<<j))return j;}
    return -1;
}
static int grammar(struct v10_program *p,int index,const int *lit,int n,int mask,unsigned *rng){
    int arity=4+n,depth=index<arity?0:index<arity+3*arity*arity?1:2;
    if(!depth)return leaf(p,index,lit,n)>=0;
    int idx=index-arity;
    int op=V10_ADD+(idx%3);
    int a=leaf(p,(idx/3)%arity,lit,n),b=leaf(p,(idx/(3*arity))%arity,lit,n);
    int out=put(p,op,a,b,0);
    if(depth==2){
        int c=leaf(p,(int)draw(rng),lit,n),j=slot(mask,draw(rng));
        int kind=draw(rng)%5;
        if(kind<3)out=put(p,V10_ADD+kind,out,c,0);
        else if(kind==3&&j>=0)out=put(p,V10_CALL,j,out,c);
        else {int cond=put(p,V10_LT+(draw(rng)%2),a,b,0);out=put(p,V10_SELECT,cond,out,c);}
    }
    return out>=0;
}
static int mutate(struct v10_program *out,const struct v11_candidate *lhs,const struct v11_candidate *rhs,
        struct v12_family *f,const int *lit,int n,int mask,unsigned *rng){
    const struct v10_program *a=&lhs->p,*b=&rhs->p;
    const unsigned u=draw(rng),v=draw(rng),w=draw(rng);
    int method=f->method,i=f->node=-1,j=f->other=-1,am[V10_ROWS]={0},bm[V10_ROWS]={0};
    *out=*a;
    if(method==0){ /* Rebind a leaf or a parameter to a typed input. */
        i=node(a,u,1,5);if(i<0)return 0;
        struct v10_program l={0};leaf(&l,v,lit,n);
        for(int k=0;k<4;k++)out->rows[i][k]=l.rows[0][k];
    }else if(method==1){ /* Switch a calculation or comparison primitive at fixed arity. */
        i=node(a,u,V10_ADD,V10_EQ);if(i<0)return 0;
        int op=a->rows[i][0];out->rows[i][0]=op<=V10_MUL?V10_ADD+(op-V10_ADD+1+v%2)%3:(op==V10_EQ?V10_LT:V10_EQ);
    }else if(method==2){ /* Reorder operands, selector values, or arguments of an installed call. */
        i=node(a,u,V10_ADD,V10_CALL);if(i<0)return 0;
        int start=a->rows[i][0]>=V10_SELECT?2:1;int *r=out->rows[i],tmp=r[start];r[start]=r[start+1];r[start+1]=tmp;
    }else if(method==3){ /* Complement strict comparison with both operands reversed. */
        i=node(a,u,V10_LT,V10_LT);if(i<0)return 0;
        int *r=out->rows[i],tmp=r[1];r[1]=r[2];r[2]=tmp;int uses=0;
        for(int k=i+1;k<out->n;k++)if(out->rows[k][0]==V10_SELECT&&out->rows[k][1]==i){
            int *s=out->rows[k];tmp=s[2];s[2]=s[3];s[3]=tmp;uses++;
        }
        if(!uses)return 0;
    }else if(method==4){ /* Rotate one binary expression around a child. */
        i=node(a,u,V10_ADD,V10_MUL);if(i<0)return 0;
        int side=1+v%2;int *r=out->rows[i];j=r[side];
        if(a->rows[j][0]<V10_ADD||a->rows[j][0]>V10_MUL)return 0;
        int other=r[3-side];int *child=out->rows[j];
        if(other>=j)return 0;
        int branch=1+w%2,old=child[branch];child[branch]=other;r[3-side]=old;
    }else if(method==5){ /* Substitute a reachable donor fragment, rebuilding backward refs. */
        i=u%(unsigned)a->n;j=v%(unsigned)b->n;out->n=0;
        int donor=copy_node(out,b,j,bm);if(donor<0)return 0;
        am[i]=donor+1;if(copy_node(out,a,a->n-1,am)<0)return 0;
    }else if(method==6){ /* Remove one numerical layer, including a select branch. */
        i=node(a,u,V10_ADD,V10_SELECT);if(i<0)return 0;
        j=a->rows[i][(a->rows[i][0]==V10_SELECT?2:1)+v%2];
        out->n=0;int left=copy_node(out,a,j,am);if(left<0)return 0;
        am[i]=left+1;if(copy_node(out,a,a->n-1,am)<0)return 0;
    }else if(method==7){ /* Compose existing expression subgraphs. */
        i=a->n-1;j=v%(unsigned)b->n;
        int other=copy_node(out,b,j,bm);if(other<0)return 0;
        if(put(out,V10_ADD+w%3,i,other,0)<0)return 0;
    }else if(method==8){ /* Condition on compatible leaves; branch to already generated values. */
        i=node(a,u,1,5);j=node(a,v,1,5);if(i<0||j<0)return 0;
        int alt=(w&1)?i:j,cmp=put(out,V10_LT+(w>>1)%2,i,j,0);
        if(cmp<0||put(out,V10_SELECT,cmp,(w&4)?alt:a->n-1,(w&4)?a->n-1:alt)<0)return 0;
    }else if(method==9){ /* Substitute a verified object, or call it on numerical expressions. */
        int callee=slot(mask,w);if(callee<0)return 0;
        i=node(a,u,V10_CALL,V10_CALL);
        if(i>=0)out->rows[i][1]=callee;
        else {i=a->n-1;j=node(a,v,1,5);if(j<0||put(out,V10_CALL,callee,i,j)<0)return 0;}
    }else{ /* Substitute a same-typed backward edge. */
        i=node(a,u,V10_ADD,V10_CALL);if(i<1)return 0;
        int op=a->rows[i][0],arg=ref_start(op)+v%(unsigned)ref_count(op);
        j=w%(unsigned)i;out->rows[i][arg]=j;
    }
    f->node=i;f->other=j;return 1;
}
struct ranked {struct v11_candidate c;int exact;unsigned long long error;};
static int grade(const struct v10_program *p,const struct v12_label *lab,int n,v12_observe test,
        void *ctx,struct v12_cost *work,int *exact,unsigned long long *error){
    *exact=0;*error=0;
    for(int k=0;k<n;k++){
        if(work->trials>=2304)return 0;
        work->trials++;struct v11_result got={0};
        if(test(ctx,p,&lab[k].q,&got))return 0;
        if(got.status!=lab[k].r.status){*error+=4294967296ull;continue;}
        long long diff=(long long)got.value-lab[k].r.value;
        if(got.status==6||!diff)(*exact)++;else *error+=diff<0?-diff:diff;
    }
    return 1;
}
static void retain(struct ranked *e,int *used,struct v11_candidate c,int exact,unsigned long long error){
    for(int j=0;j<*used;j++)if(same(&c.p,&e[j].c.p))return;
    int pos=0;
    while(pos<*used && (e[pos].exact>exact || (e[pos].exact==exact && e[pos].error<=error)))pos++;
    if(pos==ELITE)return;
    if(*used<ELITE)(*used)++;
    for(int j=*used-1;j>pos;j--)e[j]=e[j-1];
    e[pos]=(struct ranked){c,exact,error};
}
static int seen(const struct v11_candidate *bank,int n,const struct v10_program *p){
    for(int j=0;j<n;j++)if(same(&bank[j].p,p))return 1;
    return 0;
}
int v12_propose(int policy,int wave,const struct v11_candidate *roots,int nroots,const int *lit,int nlits,
        int mask,const struct v12_label *labels,int nlabels,v12_observe test,void *ctx,
        struct v11_candidate *out,int cap,struct v12_cost *work){
    if(!work||!out||nroots<0||nroots>MAX_ROOTS||(!roots&&nroots)||nlabels<0||nlabels>3||
       (nlabels&&(!labels||!test))||nlits<0||nlits>32||(!lit&&nlits)||cap<1||cap>32)return 0;
    *work=(struct v12_cost){0};attempted=0;rank_offset=policy==6&&wave?MAX_TRIES:0;
    unsigned rng=0x70b354f9u;int count=0,nrank=0,adaptive=(policy>=4&&nlabels);
    struct ranked elite[ELITE];
    /* Do not hide extra models or calls behind the deterministic control. Inputs and
       punctuation-free typed literal values are its entire request representation. */
    if(adaptive){
        for(int i=0;i<nroots;i++){
            int exact;unsigned long long err;
            if(grade(&roots[i].p,labels,nlabels,test,ctx,work,&exact,&err)){
                retain(elite,&nrank,roots[i],exact,err);
                if(roots[i].source<=3&&wave && exact==nlabels &&
                   (roots[i].source!=1||roots[i].rank>16) && count<8 && count<cap && !seen(out,count,&roots[i].p))
                    out[count++]=roots[i];
            }
        }
    }else if(wave){
        for(int i=0;i<nroots && count<8 && count<cap;i++)if(roots[i].source>1&&roots[i].source<=3&&!seen(out,count,&roots[i].p))
            out[count++]=roots[i];
    }
    for(int t=0;t<MAX_TRIES&&count<cap;t++){
        struct v12_family f={0};struct v11_candidate c={0};
        c.rank=t+1+rank_offset;attempted++;work->attempts++;history[t].n=0;
        int primitive=policy==6&&(!wave||!nroots||t%4==0);
        if(primitive){
            int arity=4+nlits;
            int idx=(!wave&&t<arity)?t:arity+(draw(&rng)%(unsigned)(wave?6*arity*arity:3*arity*arity));
            f.method=11;c.source=10;f.node=idx;
            if(!grammar(&c.p,idx,lit,nlits,mask,&rng))continue;
        }else{
            if(!nroots)break;
            int ia=draw(&rng)%(unsigned)nroots,ib=draw(&rng)%(unsigned)nroots;
            const struct v11_candidate *a=&roots[ia],*b=&roots[ib];
            if(adaptive&&nrank&&t%3!=0)a=&elite[draw(&rng)%(unsigned)nrank].c;
            f.method=t%11;f.left_source=a->source;f.left_rank=a->rank;f.right_source=b->source;f.right_rank=b->rank;
            c.source=policy==6?10:adaptive?9:f.method>=4&&f.method!=10?8:7;
            if(!mutate(&c.p,a,b,&f,lit,nlits,mask,&rng))continue;
        }
        if(!typed(&c.p,mask)||seen(roots,nroots,&c.p)||seen(out,count,&c.p))continue;
        int dup=0;
        for(int j=0;j<t;j++)if(history[j].n&&same(&c.p,history+j)){dup=1;break;}
        if(dup)continue;
        history[t]=c.p;origins[t]=f;work->valid++;
        if(adaptive){
            int exact;unsigned long long err;
            if(!grade(&c.p,labels,nlabels,test,ctx,work,&exact,&err))continue;
            retain(elite,&nrank,c,exact,err);
            if(exact<nlabels)continue;
        }
        work->complete++;out[count++]=c;
    }
    return count;
}
