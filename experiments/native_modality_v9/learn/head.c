/* Native ID and typed-pointer prediction. The deployed parser cannot see training labels. */
#include "head.h"
#include "lm.h"
enum { P=96, S=64, R=4, C=48, H=96, Q=48, META=22, STATE=11, OP=7, FIELDS=5 };
struct parameters {
    unsigned magic,mode,dim,ffn;
    float wa[S][R], wb[R][P];
    float context[H][3*P+STATE], context_b[H];
    float operation[2*OP][H],operation_b[2*OP];
    float field[2*FIELDS][H],field_b[2*FIELDS];
    float key[Q][2*P+META],key_b[Q];
    float query[2*Q][H],query_b[2*Q];
};
extern const struct parameters v9_head_weights;
static float features[128][P],op[2*OP],field[2*FIELDS],pointer[2*C];
static int latest_count;
static float absolute(float x){return x<0?-x:x;}
static float root(float x){return __builtin_sqrtf(x);}
static int coordinate(int full,int slice,int pos){return ((2*pos+1)*full)/(2*slice);}
static int maximum(const float *x,int n){
    int best=0;
    for(int i=1;i<n;i++) if(x[i]>x[best]) best=i;
    return best;
}
static void linear(const float *w,const float *bias,const float *x,int rows,int cols,float *y,int relu){
    for(int i=0;i<rows;i++){
        float sum=bias[i];
        for(int j=0;j<cols;j++)sum+=w[i*cols+j]*x[j];
        y[i]=relu && sum<0?0:sum;
    }
}
const float *v9_head_stage(int id,unsigned *n){
    if(id==0){*n=2*OP;return op;}
    if(id==1){*n=2*FIELDS;return field;}
    if(id==2){*n=2*latest_count;return pointer;}
    *n=0;return 0;
}
int v9_score(const float *states,int n,int d,const int *ends,const int *objects,
             int count,const int *state,int feedback,int out[2][3]){
    const struct parameters *w=&v9_head_weights;
    if(w->magic!=0x39484544u || !states || n<1 || n>128 || count<0 || count>C || (unsigned)d!=w->dim ||
       (unsigned)lm_ffn_width()!=w->ffn) return 0;
    float ctx[3*P+STATE]={0}, h[H], query[2*Q];
    for(int j=0;j<P;j++)ctx[2*P+j]=-2;
    for(int i=0;i<n;i++){
        float low[R]={0},delta[P],den=1;
        const float *pre=lm_prenorm(i),*ff=lm_ffn_input(i);
        if(w->mode==1){
            float sum=0;
            for(int j=0;j<d;j++)sum+=pre[j]*pre[j];
            for(int j=0;j<S;j++) {
                float v=ff[coordinate((int)w->ffn,S,j)];
                for(int k=0;k<R;k++)low[k]+=v*w->wa[j][k];
            }
            float correction=0;
            for(int j=0;j<P;j++){
                delta[j]=0;
                for(int k=0;k<R;k++)delta[j]+=low[k]*w->wb[k][j];
                correction+=delta[j]*(2*pre[coordinate(d,P,j)]+delta[j]);
            }
            den=root((sum+correction)/d+lm_rms_eps());
        }
        for(int j=0;j<P;j++){
            int coord=coordinate(d,P,j);
            float x=w->mode==1?(pre[coord]+delta[j])*lm_final_norm()[coord]/den:states[i*d+coord];
            x=x/(1+absolute(x));
            features[i][j]=x;
            if(i==n-1)ctx[j]=x;
            ctx[P+j]+=x;
            if(ctx[2*P+j]<x)ctx[2*P+j]=x;
        }
    }
    for(int j=0;j<P;j++)ctx[P+j]/=n;
    float *f=ctx+3*P;
    if(feedback){
        const int scales[5]={1,30,100,20,3};
        for(int j=0;j<5;j++)f[j]=(float)state[j]/(absolute((float)state[j])+scales[j]);
        if(state[0]>=1 && state[0]<=3)f[4+state[0]]=1;
    }
    f[8]=feedback==1;f[9]=feedback<0;f[10]=1;
    linear(&w->context[0][0],w->context_b,ctx,H,3*P+STATE,h,1);
    linear(&w->operation[0][0],w->operation_b,h,2*OP,H,op,0);
    linear(&w->field[0][0],w->field_b,h,2*FIELDS,H,field,0);
    linear(&w->query[0][0],w->query_b,h,2*Q,H,query,0);
    latest_count=count;
    for(int i=0;i<count;i++){
        const int *obj=objects+4*i;
        int type=obj[0],value=obj[1],present=obj[2]>=0 && obj[3]>obj[2];
        int at=0;
        if(present)while(at<n-1 && ends[at]<obj[3])at++;
        int next=at+2<n?at+2:n-1;
        float packed[2*P+META]={0},key[Q];
        if(present)for(int j=0;j<P;j++){packed[j]=features[at][j];packed[P+j]=features[next][j];}
        f=packed+2*P;
        if(type>=1 && type<=8)f[type-1]=1;
        if(type>=3 && type<=6 && value>=0 && value<=7)f[8+value]=1;
        f[16]=present;f[17]=present&&n>1?(float)at/(n-1):0;f[18]=value<0;f[19]=value==0;
        f[20]=type==1||type==2||type==7||type==8;f[21]=1;
        linear(&w->key[0][0],w->key_b,packed,Q,2*P+META,key,1);
        for(int s=0;s<2;s++){
            float score=0;
            for(int j=0;j<Q;j++)score+=query[s*Q+j]*key[j];
            pointer[s*count+i]=score*0.14433756729740643f;
        }
    }
    int rows=0;
    for(int s=0;s<2;s++){
        int kind=maximum(op+s*OP,OP);
        if(kind==6)break;
        out[rows][0]=kind;
        if(kind==0||kind==4){out[rows][1]=0;out[rows][2]=-1;return rows+1;}
        out[rows][1]=maximum(field+s*FIELDS,FIELDS);
        out[rows][2]=count?maximum(pointer+s*count,count):-1;
        rows++;
    }
    return rows;
}

struct option {float score; int op, field, arg;};
static int legal(int kind,int f,const int *o,unsigned mask){
    if((kind==3)!=(f==4))return 0;
    if((kind==2||kind==5)&&(f==0||f==4||!(mask&(1u<<f))))return 0;
    int type=o[0],value=o[1];
    if(type==5)return value>=0 && value<5 && (mask&(1u<<value)) &&
                      (value==f || ((value==1||value==2)&&(f==1||f==2)));
    if(f==0)return type==3;
    if(f==1||f==2)return type==2;
    if(f==3)return type==1||type==7;
    return type==4;
}
int v9_score_legal(const float *states,int n,int d,const int *ends,const int *objects,
                   int count,const int *state,int feedback,unsigned active,int out[2][3]){
    if(n<1||n>128||count<1||count>C||(unsigned)d!=v9_head_weights.dim)return 0;
    v9_score(states,n,d,ends,objects,count,state,feedback,out);
    struct option options[2][32];
    int used[2]={0};
    for(int s=0;s<2;s++){
        const float *f=field+s*FIELDS,*p=pointer+s*count;
        float max_f=f[maximum(f,FIELDS)],max_p=p[maximum(p,count)];
        for(int k=0;k<OP;k++){
            if(k==0||k==4||k==6){
                if((k==6)==(s==1))options[s][used[s]++]=(struct option){op[s*OP+k],k,0,-1};
                continue;
            }
            for(int j=0;j<FIELDS;j++){
                int best=-1;
                for(int i=0;i<count;i++)if(legal(k,j,objects+4*i,active)&&(best<0||p[i]>p[best]))best=i;
                if(best<0)continue;
                float score=op[s*OP+k]+(f[j]-max_f)+(p[best]-max_p);
                options[s][used[s]++]=(struct option){score,k,j,best};
            }
        }
    }
    int rows=0;float best=-1e30f;
    for(int i=0;i<used[0];i++)for(int j=0;j<used[1];j++){
        const struct option *a=&options[0][i],*b=&options[1][j];
        if(b->op!=6&&(a->op==0||a->op==4||a->field==b->field))continue;
        float weight=a->score+b->score;
        if(weight<=best)continue;
        best=weight;
        out[0][0]=a->op;out[0][1]=a->field;out[0][2]=a->arg;
        rows=1;
        if(b->op!=6){out[1][0]=b->op;out[1][1]=b->field;out[1][2]=b->arg;rows++;}
    }
    return rows;
}
