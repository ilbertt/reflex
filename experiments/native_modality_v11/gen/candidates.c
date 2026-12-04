/* Use v10's exact projection, type-stack, lexical IDs, deterministic ties and row lowering. */
#define v10_decode v11_internal_decode
#define v10_candidates v11_internal_candidates
#define v10_pool_qwen v11_internal_pool
#include "../../native_modality_v10/learn/decode.c"
#include "generator.h"

enum {WIDTH=128,TOP=32,ATTEMPTS=768};
static struct v10_program base[3][TOP];
static struct path frontier[WIDTH],layer[WIDTH],finished[TOP];
static int attempts;
static int sizes[3],origin[ATTEMPTS][6];

int v11_attempts(void){return attempts;}
int v11_parent(int source,int rank,struct v10_program *out){
    if(!out||source<1||source>3||rank<1||rank>sizes[source-1])return 0;
    *out=base[source-1][rank-1];return 1;
}
int v11_edit_origin(int attempt,int out[6]){
    if(!out||attempt<1||attempt>attempts)return 0;
    for(int k=0;k<6;k++)out[k]=origin[attempt-1][k];
    return 1;
}

static void insert_path(struct path *paths,int *count,int cap,const struct path *p){
    if(*count==cap && !precedes(p,paths+cap-1))return;
    int pos=*count;
    if(pos<cap)(*count)++;
    else pos--;
    while(pos>0 && precedes(p,&paths[pos-1])){
        paths[pos]=paths[pos-1];pos--;
    }
    paths[pos]=*p;
}

static int ranked(int arm,const float *x,int width,const int objects[][4],int count,
                  int caller,struct v10_program *out){
    float logits[400]={0};
    const int *h=project(arm,x,width,logits);
    if(!h)return 0;
    const int *sizes=h+6,*opts=sizes+h[3];
    int bank[48],values=0,labels[18]={0},scores[18]={0},suffix[18]={0};
    double pad[18]={0};
    for(int i=0;i<count;i++)if(objects[i][0]==1 && objects[i][2]>=0)bank[values++]=objects[i][1];
    for(int i=0;i<17;i++){
        labels[i+1]=labels[i]+sizes[i];scores[i+1]=scores[i]+(sizes[i]>1?sizes[i]:0);
        if(sizes[i]<1||labels[i+1]>h[4]||scores[i+1]>h[5])return 0;
    }
    suffix[17]=1;
    for(int i=16;i>=0;i--)for(int j=0;j<sizes[i];j++)
        if(opts[labels[i]+j]==0 && suffix[i+1]){
            suffix[i]=1;pad[i]=pad[i+1]+(sizes[i]>1?logits[scores[i]+j]:0);
        }
    frontier[0]=(struct path){0};
    int live=1,used=0;
    for(int i=0;i<17&&live;i++){
        int next=0;
        for(int b=0;b<live;b++)for(int j=0;j<sizes[i];j++){
            int s=opts[labels[i]+j];struct path p=frontier[b];
            p.score+=sizes[i]>1?logits[scores[i]+j]:0;
            if(s==0||s==13){
                if(!suffix[i+1]||!((s==0&&p.depth==1&&!p.bools)||(s==13&&i==0)))continue;
                p.sym[p.n++]=(unsigned char)s;p.score+=pad[i+1];
                if(used==TOP&&!precedes(&p,finished+TOP-1))continue;
                struct v10_program proposal={0};from_path(&p,bank,values,&proposal);
                int duplicate=-1;
                for(int k=0;k<used;k++)if(same_program(out+k,&proposal)){duplicate=k;break;}
                if(duplicate>=0){
                    if(!precedes(&p,finished+duplicate))continue;
                    for(int k=duplicate;k+1<used;k++){finished[k]=finished[k+1];out[k]=out[k+1];}
                    used--;
                }
                int at=used;
                if(at<TOP)used++;else at--;
                while(at>0&&precedes(&p,finished+at-1)){
                    finished[at]=finished[at-1];out[at]=out[at-1];at--;
                }
                finished[at]=p;out[at]=proposal;
            }else if(i<16 && extend(&p,s,bank,values,caller))insert_path(layer,&next,WIDTH,&p);
        }
        live=next;for(int k=0;k<live;k++)frontier[k]=layer[k];
    }
    return used;
}

/* Subtree graft: preserve donor instruction IDs and literals, remap only backward
   numeric references to the new object. No arithmetic symbol or value is invented. */
static int emit_tree(struct v10_program *dst,const struct v10_program *host,int root,
        int replace,const struct v10_program *donor,int from,int depth){
    if(depth>16||root<0||root>=host->n)return -1;
    if(root==replace)return emit_tree(dst,donor,from,-1,donor,from,depth);
    int row[4];for(int j=0;j<4;j++)row[j]=host->rows[root][j];
    int start=row[0]==12?2:1,arity=row[0]<6?0:row[0]==11?3:2;
    for(int j=start;j<start+arity;j++){
        int mapped=emit_tree(dst,host,row[j],replace,donor,from,depth+1);
        if(mapped<0)return -1;
        row[j]=mapped;
    }
    if(dst->n>=16)return -1;
    int at=dst->n++;
    for(int j=0;j<4;j++)dst->rows[at][j]=row[j];
    return at;
}

static int types(const struct v10_program *p,int t[16]){
    if(p->n<1||p->n>16)return 0;
    for(int i=0;i<p->n;i++){
        const int *r=p->rows[i];int op=r[0],a=r[1],b=r[2],c=r[3];
        if(op>=1&&op<=5){if((op!=5&&a)||b||c)return 0;t[i]=0;continue;}
        if(op==12){
            if(a||b<0||b>=i||c<0||c>=i||t[b]||t[c])return 0;
            t[i]=0;continue;
        }
        if(op<6||op>11||a<0||b<0||a>=i||b>=i)return 0;
        if(op==11){if(c<0||c>=i||!t[a]||t[b]!=t[c])return 0;t[i]=t[b];}
        else {if(c||t[a]||t[b])return 0;t[i]=(op==9||op==10);}
    }
    return !t[p->n-1];
}

static int add(struct v11_candidate *out,int n,int cap,const struct v10_program *p,
               int source,int rank,v11_accept accept,void *ctx){
    if(n>=cap||!p->n)return n;
    for(int i=0;i<n;i++)if(same_program(&out[i].p,p))return n;
    if(accept && !accept(p,ctx))return n;
    out[n]=(struct v11_candidate){*p,source,rank};
    return n+1;
}

static unsigned draw(unsigned *seed){
    unsigned x=*seed;x^=x<<13;x^=x>>17;x^=x<<5;*seed=x;return x;
}

int v11_from_features(int wave,const float *compact,const float *qwen,
    const int objects[][4],int count,int caller,struct v11_candidate *out,int cap,
    v11_accept accept,void *ctx){
    if(!compact||!out||count<0||count>48||cap<1||cap>48)return 0;
    attempts=0;
    sizes[0]=ranked(2,compact,1154,objects,count,caller,base[0]);
    sizes[1]=0;sizes[2]=0;
    int n=0;
    if(!wave){
        for(int i=0;i<sizes[0]&&n<cap;i++)n=add(out,n,cap,base[0]+i,1,i+1,0,ctx);
        return n;
    }
    if(!qwen)return 0;
    sizes[1]=ranked(0,qwen,288,objects,count,caller,base[1]);
    if(caller)sizes[2]=ranked(3,qwen,288,objects,count,caller,base[2]);
    for(int rank=0;rank<TOP&&n<(cap+1)/2;rank++){
        if(rank<sizes[1])n=add(out,n,(cap+1)/2,&base[1][rank],2,rank+1,accept,ctx);
        if(rank<sizes[2])n=add(out,n,(cap+1)/2,&base[2][rank],3,rank+1,accept,ctx);
    }
    const struct v10_program *parents[3*TOP];int parent_source[3*TOP],parent_rank[3*TOP],m=0;
    for(int rank=0;rank<16;rank++)for(int arm=0;arm<3;arm++)
        if(rank<sizes[arm]&&base[arm][rank].n){
            parent_source[m]=arm+1;parent_rank[m]=rank+1;parents[m++]=base[arm]+rank;
        }
    unsigned seed=0x65be91adu;
    for(int step=0;step<ATTEMPTS && m && n<cap;step++){
        int left=draw(&seed)%(unsigned)m,right=draw(&seed)%(unsigned)m;
        const struct v10_program *a=parents[left],*b=parents[right];
        int i=draw(&seed)%(unsigned)a->n,j=draw(&seed)%(unsigned)b->n;
        int *trace=origin[step];
        trace[0]=parent_source[left];trace[1]=parent_rank[left];trace[2]=i;
        trace[3]=parent_source[right];trace[4]=parent_rank[right];trace[5]=j;
        struct v10_program p={0};int t[16];
        attempts++;
        if(step%2==0){
            p=*a;
            for(int k=0;k<4;k++)p.rows[i][k]=b->rows[j][k];
        }else if(emit_tree(&p,a,a->n-1,i,b,j,0)<0)continue;
        if(!types(&p,t))continue;
        int duplicate=0;
        for(int k=0;k<m;k++)if(same_program(parents[k],&p)){duplicate=1;break;}
        if(!duplicate)n=add(out,n,cap,&p,step%2==0?4:5,step+1,accept,ctx);
    }
    for(int rank=0;rank<TOP && n<cap;rank++)for(int arm=1;arm<=2;arm++)
        if(rank<sizes[arm])n=add(out,n,cap,&base[arm][rank],arm+1,rank+1,accept,ctx);
    return n;
}
