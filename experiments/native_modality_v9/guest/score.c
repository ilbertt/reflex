/* Compile the active bounded field blocks to native x86-64.
   The only memory base available to these closed instructions is the user data slot in RDI. */
#include "platform.h"
#include "v9.h"

enum {CONSTANT=1,FIELD,EQ,LE,LAND,LOR,SELECT};
struct node {int op,a,b,c;};
struct builder {struct node nodes[64];int count;unsigned pos;u8 code[4096];};
static struct builder graph;
static int node(int op,int a,int b,int c) {
    if(graph.count>=64)return -1;
    graph.nodes[graph.count]=(struct node){op,a,b,c};
    return graph.count++;
}
static int constant(int value){return node(CONSTANT,value,0,0);}
static int field(int index){return node(FIELD,index,0,0);}
static int binary(int op,int a,int b){return node(op,a,b,0);}
static int select3(int cond,int a,int b){return node(SELECT,cond,a,b);}
static void byte(unsigned v){graph.code[graph.pos++]=(u8)v;}
static void word(unsigned n){for(int i=0;i<4;i++){byte(n);n>>=8;}}
static void mem(int instruction,int offset) {byte(instruction);byte(0x87);word(offset);}
static int val(int n){return (int)__builtin_offsetof(struct slot,values)+4*n;}
static void load(int n){mem(0x8b,val(n));}
static void cmp(int n){mem(0x3b,val(n));}
int compile_policy(const struct v9_state *s) {
    if(s->active & ~31)return MALFORMED;
    graph.count=0;graph.pos=0;
    int no=constant(0),yes=constant(1),off=constant(-1);
    int cls=field(0),resource=field(1),age=field(2),event=field(3);
    int subs=no;
    const int base_events[]={1,2,3,6};
    for(unsigned i=0;i<4;i++)
        subs=binary(LOR,subs,binary(EQ,event,constant(base_events[i])));
    if(s->active&(1<<V9_EVENT)) subs=binary(LOR,subs,binary(EQ,event,constant(s->value[V9_EVENT])));
    if(!s->active)subs=no;
    int preferred=(s->active&(1<<V9_PREFERRED))?binary(EQ,cls,constant(s->value[V9_PREFERRED])):no;
    int gate=(s->active&(1<<V9_THRESHOLD))?binary(LE,resource,constant(s->value[V9_THRESHOLD])):yes;
    int floor=(s->active&(1<<V9_BATCH))?constant(s->value[V9_BATCH]):no;
    int cutoff=(s->active&(1<<V9_DEADLINE))?constant(s->value[V9_DEADLINE]):off;
    int expired=(s->active&(1<<V9_DEADLINE))?binary(LE,cutoff,age):no;
    int allowed=binary(LOR,binary(LOR,expired,preferred),binary(LAND,gate,binary(LE,floor,age)));
    int wake=select3(gate,floor,cutoff);
    if(s->active&(1<<V9_DEADLINE))wake=select3(binary(LE,cutoff,wake),cutoff,wake);
    int result[]={binary(LAND,subs,allowed),binary(LAND,subs,preferred),no,
                  select3(binary(LAND,subs,binary(EQ,allowed,no)),wake,off)};
    for(int k=0;k<4;k++)if(result[k]<0)return QUOTA;
    for(int i=0;i<graph.count;i++) {
        struct node n=graph.nodes[i];
        if(n.op==CONSTANT){byte(0xb8);word((unsigned)n.a);}
        else if(n.op==FIELD)mem(0x8b,4*n.a);
        else {
            if(n.a<0||n.a>=i||n.b<0||n.b>=i || (n.op==SELECT && (n.c<0||n.c>=i)))return TYPE;
            load(n.a);
            if(n.op==EQ||n.op==LE){
                cmp(n.b);byte(0x0f);byte(n.op==EQ?0x94:0x9e);byte(0xc0);
                byte(0x0f);byte(0xb6);byte(0xc0);
            } else if(n.op==LAND || n.op==LOR) mem(n.op==LAND?0x23:0x0b,val(n.b));
            else if(n.op==SELECT) {
                byte(0x85);byte(0xc0);load(n.c);
                byte(0x0f);mem(0x45,val(n.b));
            } else return TYPE;
        }
        mem(0x89,val(i));
    }
    for(int i=0;i<4;i++){load(result[i]);mem(0x89,(int)__builtin_offsetof(struct slot,results)+4*i);}
    byte(0xcd);byte(0x80);
    return seal_code(graph.code,graph.pos);
}
int score(const int fields[4],int result[4]) {
    memcpy(user_data.fields,fields,4*sizeof(int));
    int status=run_code();
    if(status){result[0]=result[1]=result[2]=0;result[3]=-1;return status;}
    memcpy(result,user_data.results,4*sizeof(int));return 0;
}

/* The secondary object accepts learned row order, operators, immediates and backward
   input edges independently. No topology or meaning is selected by the validator. */
int seal_predicate(const u8 *,unsigned);
int compile_predicate(const int rows[12][4],int n) {
    enum { P_FIELD=1,P_IMM,P_EQ,P_LE,P_LT,P_AND,P_OR,P_NOT };
    if(n<1||n>12)return QUOTA;
    int types[12]={0};
    graph.pos=0;
    for(int i=0;i<n;i++){
        int op=rows[i][0],a=rows[i][1],b=rows[i][2];
        if(rows[i][3])return MALFORMED;
        if(op==P_FIELD) {
            if(a<0||a>3||b)return HANDLE;
            mem(0x8b,4*a);types[i]=1;
        }else if(op==P_IMM){
            if(b)return MALFORMED;
            byte(0xb8);word((unsigned)a);types[i]=1;
        }else{
            if(op<P_EQ||op>P_NOT)return MALFORMED;
            if(a<0||a>=i||b<0||(op==P_NOT?b!=0:b>=i))return HANDLE;
            int expect=op<=P_LT?1:2;
            if(types[a]!=expect||(op!=P_NOT&&types[b]!=expect))return TYPE;
            load(a);
            if(op<=P_LT) {
                cmp(b);byte(0x0f);byte(op==P_EQ?0x94:op==P_LE?0x9e:0x9c);byte(0xc0);
                byte(0x0f);byte(0xb6);byte(0xc0);
            }else if(op==P_NOT){byte(0x83);byte(0xf0);byte(1);}
            else mem(op==P_AND?0x23:0x0b,val(b));
            types[i]=2;
        }
        mem(0x89,val(i));
    }
    if(types[n-1]!=2)return TYPE;
    load(n-1);mem(0x89,(int)__builtin_offsetof(struct slot,results));byte(0xcd);byte(0x80);
    return seal_predicate(graph.code,graph.pos);
}
