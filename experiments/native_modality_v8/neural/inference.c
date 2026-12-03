/* Freestanding v7 encoder, typed numerical readout and graph-conditioned editor. */
#include "internal.h"
#include "weights.h"
static float term_state[WORD_LIMIT][64], maxpool[64], hidden[1539];
static float logits[256], projected[273], number_scores[NUMBER_LIMIT*3], node_features[32][256];
static int n_hidden,n_logits,n_pointer_scores;
unsigned long long v8_cycles[3];
static unsigned long long ticks(void){
#if defined(__i386__) || defined(__x86_64__)
    unsigned lo,hi;
    __asm__ volatile("rdtsc":"=a"(lo),"=d"(hi)::"memory");
    return ((unsigned long long)hi<<32)|lo;
#elif defined(__aarch64__)
    unsigned long long t;
    __asm__ volatile("mrs %0,cntvct_el0":"=r"(t)::"memory");return t;
#else
    return 0;
#endif
}
const float *v8_stage(int stage,unsigned *n){
    switch(stage){
        case 0:*n=1024;return v8_sentence;
        case 1:*n=1154;return hidden;
        case 2:*n=(unsigned)n_hidden;return hidden;
        case 3:*n=(unsigned)n_logits;return logits;
        case 4:*n=(unsigned)n_pointer_scores;return number_scores;
        default:*n=0;return 0;
    }
}
static float dot(const float *a,const float *b,int n){
    float out=0;for(int i=0;i<n;i++)out+=a[i]*b[i];return out;
}
/* Row-major X @ W; iterate nonzero input rows. Exact zeros skip only zero products. */
static void linear(const float *input,const float *weights,int rows,int cols,float *out){
    for(int col=0;col<cols;col++)out[col]=0;
    for(int row=0;row<rows;row++){
        float x=input[row];if(x==0)continue;
        const float *w=weights+row*cols;
        for(int col=0;col<cols;col++)out[col]+=x*w[col];
    }
}
static void relu(float *v,int n){for(int i=0;i<n;i++)if(v[i]<0)v[i]=0;}
static void language(int revision){
    for(int i=0;i<1024;i++)hidden[i]=v8_sentence[i];
    for(int o=0;o<64;o++){
        hidden[1024+o]=C_SENT_BIAS[o]+dot(v8_sentence,C_SENT_WEIGHT+1024*o,1024);
        for(int t=0;t<v8_ntokens;t++)
            term_state[t][o]=C_TERM_BIAS[o]+dot(v8_tokens[t],C_TERM_WEIGHT+128*o,128);
    }
    normalize(hidden+1024,64,1.e-6f,.35f);
    for(int t=0;t<v8_ntokens;t++)for(int o=0;o<64;o++){
        float conv=0;
        for(int k=0;k<3;k++){
            int pos=t+k-1; if(pos<0||pos>=v8_ntokens)continue;
            const float *w=C_WINDOW_WEIGHT+o*64*3+k;
            float acc=0;
            for(int j=0;j<64;j++)acc+=term_state[pos][j]*w[j*3];
            conv+=acc;
        }
        float val=(term_state[t][o]+conv)+C_WINDOW_BIAS[o];
        if(!t||val>maxpool[o])maxpool[o]=val;
    }
    normalize(maxpool,64,1.e-6f,.2f);
    for(int i=0;i<64;i++)hidden[1088+i]=maxpool[i];
    hidden[1152]=.6f*revision;hidden[1153]=.6f*(1-revision);
}
static void backbone(int edit){
    int width=edit?256:384;
    float *out=hidden+1154;
    linear(hidden,edit?E_PROJECTION:C_PROJECTION,1154,width,out);
    relu(out,width);normalize(out,width,1.e-6f,.4f);
    n_hidden=1154+width+1;hidden[n_hidden-1]=1;
    n_logits=edit?6:C_LOGITS;
    linear(hidden,edit?E_INTENT:C_READOUT,n_hidden,n_logits,logits);
}
static void pointers(int edit,int *chosen){
    int proj=edit?192:272,heads=edit?2:3;
    n_pointer_scores=v8_nnumbers*heads;
    for(int i=0;i<v8_nnumbers;i++){
        linear(v8_number_features[i],edit?E_LITERAL_PROJ:C_PTR_PROJECTION,2049,proj,projected);
        relu(projected,proj);projected[proj]=1;
        float *scores=number_scores+heads*i;
        linear(projected,edit?E_LITERAL:C_PTR_WEIGHTS,proj+1,heads,scores);
        for(int j=0;j<heads;j++)if(!i||scores[j]>number_scores[heads*chosen[j]+j])chosen[j]=i;
    }
}
static int argmax(const float *scores,int n){
    int best=0;for(int i=1;i<n;i++)if(scores[i]>scores[best])best=i;return best;
}
static int construct(int revision,struct v8_output *out){
    int selected[3]={0,0,0};pointers(0,selected);
    int score=0,label=0,pred[145];
    for(int i=0;i<145;i++){
        int n=C_LENGTHS[i],idx=n==1?0:argmax(logits+score,n);
        pred[i]=C_LABELS[label+idx];label+=n;if(n>1)score+=n;
    }
    for(int i=0;i<145;i+=5){
        if(pred[i]==-999)break;
        struct v8_packet *p=&out->packets[out->n];p->n=0;
        for(int j=i;j<i+5;j++){
            int v=pred[j];if(v==-999)break;
            if(v==-998){
                if(!v8_nnumbers)return 3;
                int head=0;while(head<3&&C_PTR_CELLS[head]!=j)head++;
                if(head==3)return 1;
                v=v8_numbers[selected[head]];
            }else if(v==-997)v=revision;
            else if(-900<v&&v<=-893)v=100+v+900;
            p->a[p->n++]=v;
        }
        out->n++;
    }
    return 0;
}
static int key2(int a,int b){return (a*131+b)%256;}
static int key3(int a,int b,int c){return key2(key2(a,b),c);}
static int key4(int a,int b,int c,int d){return key2(key3(a,b,c),d);}
static int key5(int a,int b,int c,int d,int e){return key2(key4(a,b,c,d),e);}
static int key6(int a,int b,int c,int d,int e,int f){return key2(key5(a,b,c,d,e),f);}
static int addresses(const struct v8_graph *g,int *result){
    if(!g||g->n<1||g->n>32)return 1;
    for(int n=0;n<g->n;n++){
        const struct v8_packet *node=g->nodes+n;
        if(node->n<2||node->n>5)return 1;
        if(node->a[0]>2)for(int slot=1;slot<node->n;slot++)
            if(node->a[slot]<1||node->a[slot]>n)return 1;
        for(int i=0;i<256;i++)node_features[n][i]=0;
    }
    for(int slot=0;slot<4;slot++){
        int handle=g->returns[slot];if(handle<1||handle>g->n)return 1;
        node_features[handle-1][key2(1,slot+1)]++;
    }
    for(int p=0;p<g->n;p++){
        const struct v8_packet *parent=g->nodes+p;
        int op=parent->a[0];if(op<=2)continue;
        for(int s=1;s<parent->n;s++){
            float *row=node_features[parent->a[s]-1];
            row[key3(2,op,s)]++;
            for(int j=1;j<parent->n;j++)if(j!=s){
                const struct v8_packet *sib=g->nodes+parent->a[j]-1;
                row[key6(3,op,s,j,sib->a[0],sib->a[0]==2?sib->a[1]:0)]++;
            }
            for(int q=p+1;q<g->n;q++){
                const struct v8_packet *user=g->nodes+q;
                if(user->a[0]>2)for(int j=1;j<user->n;j++)if(user->a[j]==p+1)
                    row[key5(4,op,s,user->a[0],j)]++;
            }
            for(int j=0;j<4;j++)if(g->returns[j]==p+1)row[key5(4,op,s,0,j+1)]++;
        }
    }
    int found=0; float best[3]={0,0,0};
    for(int n=0;n<g->n;n++)if(g->nodes[n].a[0]==1){
        float scores[3];linear(node_features[n],E_NODES,256,3,scores);
        for(int j=0;j<3;j++)if(!found||scores[j]>best[j]){best[j]=scores[j];result[j]=n+1;}
        found=1;
    }
    return !found;
}
static int edit_graph(const struct v8_graph *prior,int revision,struct v8_output *o){
    int chosen[3]={0,0,0},handles[3];pointers(1,chosen);
    if(addresses(prior,handles))return 1;
    o->packets[0]=(struct v8_packet){2,{8,revision}};o->n=1;
    for(int j=0;j<3;j++)if(logits[j]>.5f){
        if(j&&!v8_nnumbers){o->n=0;return 3;}
        int value=j?v8_numbers[chosen[j-1]]:argmax(logits+3,3)+1;
        o->packets[o->n++]=(struct v8_packet){3,{9,handles[j],value}};
    }
    o->packets[o->n++]=(struct v8_packet){1,{10}};return 0;
}
int v8_infer(const char *ascii,int edit,int revision,const struct v8_graph *prior,struct v8_output *out){
    if(!ascii||!out)return 1;
    out->n=0;n_hidden=n_logits=n_pointer_scores=0;
    if(edit!=0&&edit!=1)return 4;
    unsigned long long a=ticks();
    int status=v8_encode(ascii);
    unsigned long long b=ticks();
    if(status)return status;
    language(edit?1:revision);backbone(edit);
    unsigned long long c=ticks();
    status=edit?edit_graph(prior,revision,out):construct(revision,out);
    unsigned long long d=ticks();
    v8_cycles[0]=b-a;v8_cycles[1]=c-b;v8_cycles[2]=d-c;
    return status;
}
