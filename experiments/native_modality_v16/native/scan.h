/* Numerical action lowering. The same compiler runs in the guest and in
   offline embedding experiments. No text input, interpreter or model calls. */
#ifndef SCAN16_H
#define SCAN16_H
#include "abi/vm.h"
static int valid16(const int *d){
    return (unsigned)d[0]<4&&(unsigned)d[1]<5&&(unsigned)d[2]<3&&(unsigned)d[3]<2;
}
static void row16(struct r16_program *p,int op,int a,int b,int c){
    int *v=p->rows[p->n++];v[0]=op;v[1]=a;v[2]=b;v[3]=c;
}
/* A separately materialized unary leaf takes its operand in register zero. */
static void unary16(struct r16_program *p,int id,int dst,int src){
    if(id==1)row16(p,R16_MUL,dst,src,src);
    else if(id==2)row16(p,R16_SUB,dst,8,src);
    else row16(p,R16_MOV,dst,src,0);
}
static int leaf16(struct r16_program *p,int id){
    if((unsigned)id>=3)return 1;
    p->n=0;unary16(p,id,1,0);row16(p,R16_RET,1,0,0);return 0;
}
static int lower16(struct r16_program *p,const int *d,const struct r16_program *library){
    if(!valid16(d))return 1;
    p->n=0;
    /* r0 input, r1 length, r2 one, r3 index, r4 carry, r5 predicate,
       r6 element, r7 transformed, r8 zero, r9 seen, r10 divisor */
#define E(op,a,b,c) row16(p,R16_##op,a,b,c)
    E(LEN,1,0,0);E(IMM,2,1,0);
    if(d[3]){E(GET_STATE,4,0,0);E(IMM,9,1,0);}
    int head=p->n;
    E(LT,5,3,1);int end=p->n;E(JZ,5,0,0);E(LOAD,6,0,3);
    switch(d[1]){
    case 1:E(LT,5,8,6);break;
    case 2:E(LT,5,6,8);break;
    case 3:E(EQ,5,6,8);break;
    case 4:E(IMM,10,2,0);E(MOD,5,6,10);E(EQ,5,5,8);break;
    }
    int skip=p->n;
    if(d[1])E(JZ,5,0,0);
    int call=p->n;
    if(library)E(CALL,7,0,6);
    else unary16(p,d[2],7,6);
    if(d[0]<2)E(ADD,4,4,d[0]?2:7);
    else{
        E(JZ,9,p->n+3,0);
        E(LT,5,d[0]==2?7:4,d[0]==2?4:7);
        E(JZ,5,p->n+3,0);
        E(MOV,4,7,0);E(IMM,9,1,0);
    }
    if(d[1])p->rows[skip][2]=p->n;
    E(ADD,3,3,2);E(JMP,head,0,0);p->rows[end][2]=p->n;
    if(d[3])E(SET_STATE,4,0,0);
    E(RET,4,0,0);
    if(library){
        const struct r16_program *l=&library[d[2]];
        if(l->n!=2)return 1;
        p->rows[call][2]=p->n;
        for(int i=0;i<2;i++){
            const int *r=l->rows[i];row16(p,r[0],r[1],r[2],r[3]);
        }
    }
#undef E
    return r16_validate(p);
}
#endif
