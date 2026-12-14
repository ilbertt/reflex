#ifndef REFLEX_STUDENT17
#define REFLEX_STUDENT17
/* Numerical forward model: learned next opcode (0=STOP), then operands
   conditioned on that opcode. Only the request enters as characters. */
#include "abi/vm.h"
enum { W17=96, B17=4096, L17=40, O17=22, A17=80 };
struct model17 {
    unsigned magic,version,width,limit;
    float scale[B17],words[B17][W17],position[L17+1][W17];
    float previous[O17+3*A17][W17],condition[O17][W17];
    float layer[W17][W17],bias[W17];
    float op[O17][W17],op_bias[O17];
    float fields[3*A17][W17],field_bias[3*A17];
};
_Static_assert(sizeof(float)==4 && sizeof(unsigned)==4,"32-bit weights");

static unsigned hash17(unsigned h,unsigned char c){return (h^c)*16777619u;}
static unsigned bin17(unsigned h){return (h^(h>>16))&(B17-1);}
static unsigned char char17(unsigned char c){
    if(c>='A'&&c<='Z')c+='a'-'A';
    return ((c>='a'&&c<='z')||(c>='0'&&c<='9'))?c:0;
}
static int encode17(const struct model17 *m,const char *s,float *x){
    float counts[B17]={0};
    unsigned char word[1026];
    int i=0,has=0;
    unsigned next=0;
    while(s[i]){
        if(!char17(s[i])){if(++i>1024)return 1;continue;}
        unsigned h=hash17(2166136261u,'W'),b=hash17(2166136261u,'B');
        int n=1;word[0]='^';
        while(char17(s[i])){
            if(i>=1024)return 1;
            unsigned char c=char17(s[i++]);
            word[n++]=c;
            h=hash17(h,c);b=hash17(b,c);next=hash17(next,c);
        }
        word[n++]='$';
        counts[bin17(h)]+=4;
        if(has)counts[bin17(next)]++;
        next=hash17(b,' ');has=1;
        for(int j=0;j+3<=n;j++){
            h=hash17(2166136261u,'C');
            for(int k=0;k<4&&j+k<n;k++){
                h=hash17(h,word[j+k]);
                if(k>=2)counts[bin17(h)]++;
            }
        }
    }
    float norm=0;
    for(int i=0;i<B17;i++){
        counts[i]*=m->scale[i];
        norm+=counts[i]*counts[i];
    }
    if(!has||!(norm>0))return 1;
    norm=__builtin_sqrtf(norm);
    for(int j=0;j<W17;j++)x[j]=0;
    for(int i=0;i<B17;i++)if(counts[i]){
        float v=counts[i]/norm;
        for(int j=0;j<W17;j++)x[j]+=m->words[i][j]*v;
    }
    return 0;
}
static float dot17(const float *a,const float *b){
    float v=0;
    for(int i=0;i<W17;i++)v+=a[i]*b[i];
    return v;
}
static int best17(const float *v,const float w[][W17],const float *bias,int lo,int hi){
    int best=lo;
    float top=dot17(v,w[lo])+bias[lo];
    for(int i=lo+1;i<=hi;i++){
        float y=dot17(v,w[i])+bias[i];
        if(y>top){top=y;best=i;}
    }
    return best;
}
static int arg17(const struct model17 *m,const float *v,int op,int j){
    int lo=0,hi=15;
    switch(op){
    case R16_INPUT:case R16_GET_STATE:case R16_SET_STATE:case R16_RET:case R16_FREE:
        if(j>0)return 0;
        break;
    case R16_LEN:case R16_MOV:
        if(j==2)return 0;
        break;
    case R16_IMM:
        if(j==2)return 0;
        if(j==1){lo=-16;hi=63;}
        break;
    case R16_CALL:if(j==1)hi=L17-1;break;
    case R16_JMP:if(j>0)return 0;hi=L17-1;break;
    case R16_JZ:if(j==2)return 0;if(j==1)hi=L17-1;break;
    case R16_ALLOC:if(j==2){lo=1;hi=2;}break;
    }
    int start=j*A17+16;
    return best17(v,m->fields,m->field_bias,start+lo,start+hi)-start;
}
/* Zero returns a numerically terminated sequence. Validation is separate. */
static int emit17(const struct model17 *m,unsigned long bytes,const char *prompt,
                  struct r16_program *p,int *passes){
    *passes=0;p->n=0;
    if(bytes!=sizeof(*m)||m->magic!=0x53373152u||m->version!=1||
       m->width!=W17||m->limit!=L17)return 1;
    float request[W17],hidden[W17],a[W17];
    if(encode17(m,prompt,request))return 1;
    static const int start[4]={0};
    for(int step=0;step<=L17;step++){
        const int *last=step?p->rows[step-1]:start;
        for(int j=0;j<W17;j++){
            float prev=m->previous[last[0]][j];
            for(int k=0;k<3;k++)prev+=m->previous[O17+k*A17+last[k+1]+16][j];
            float v=m->position[step][j]+request[j]+0.5f*prev;
            a[j]=v>0?v:0;
        }
        for(int j=0;j<W17;j++)hidden[j]=dot17(a,m->layer[j])+m->bias[j];
        for(int j=0;j<W17;j++)a[j]=hidden[j]>0?hidden[j]:0;
        int op=best17(a,m->op,m->op_bias,0,O17-1);
        (*passes)++;
        if(!op)return 0;
        if(step==L17)return 2;
        for(int j=0;j<W17;j++){
            float v=hidden[j]+m->condition[op][j];
            a[j]=v>0?v:0;
        }
        int *row=p->rows[p->n++];
        row[0]=op;
        for(int j=0;j<3;j++)row[j+1]=arg17(m,a,op,j);
    }
    return 2;
}
#endif
