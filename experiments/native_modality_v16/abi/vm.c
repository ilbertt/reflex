#include "vm.h"

_Static_assert(sizeof(int)==4 && __INT_MAX__==2147483647,"requires i32");
_Static_assert(sizeof(long long)>=8,"requires at least i64 intermediates");
_Static_assert(sizeof(struct r16_program)==1540,"ABI padding");

static int reg(int i) {return (unsigned)i<R16_REGS;}
static int target(int pc,int n) {return (unsigned)pc<(unsigned)n;}

int r16_validate(const struct r16_program *p) {
    if(!p||p->n<1||p->n>R16_ROWS)return R16_MALFORMED;
    for(int pc=0;pc<p->n;pc++){
        const int *row=p->rows[pc];
        int a=row[1],b=row[2],c=row[3];
        if(row[0]==R16_JMP){
            if(!target(a,p->n)||b||c)return R16_MALFORMED;
            continue;
        }
        if(!reg(a))return R16_MALFORMED;
        switch(row[0]){
        case R16_INPUT: case R16_GET_STATE: case R16_SET_STATE:
        case R16_RET: case R16_FREE:
            if(b||c)return R16_MALFORMED;
            break;
        case R16_LEN: case R16_MOV:
            if(!reg(b)||c)return R16_MALFORMED;
            break;
        case R16_IMM:
            if(c)return R16_MALFORMED;
            break;
        case R16_JZ:
            if(!target(b,p->n)||c)return R16_MALFORMED;
            break;
        case R16_CALL:
            if(!target(b,p->n)||!reg(c))return R16_MALFORMED;
            break;
        case R16_ALLOC:
            if(!reg(b)||(c!=R16_I32&&c!=R16_U8))return R16_MALFORMED;
            break;
        case R16_ADD: case R16_SUB: case R16_MUL:
        case R16_DIV: case R16_MOD: case R16_LT: case R16_EQ:
        case R16_LOAD: case R16_STORE:
            if(!reg(b)||!reg(c))return R16_MALFORMED;
            break;
        default: return R16_MALFORMED;
        }
    }
    return R16_OK;
}

/* A nonzero stamp denotes a capability, never an address. Only INPUT and
   ALLOC can create references. MOV and CALL preserve both words together. */
struct value {int data, stamp;};
struct array {int stamp, n, kind, cells[R16_VALUES];};
struct frame {struct value r[R16_REGS]; int resume, dst;};

static struct value scalar(int x) {return (struct value){x,0};}

static int check_ref(const struct array *heap,struct value v) {
    if(!v.stamp)return R16_TYPE;
    if((unsigned)v.data>R16_SLOTS || heap[v.data].stamp!=v.stamp)return R16_STALE;
    return R16_OK;
}

static int binary(int op,struct value x,struct value y,struct value *out) {
    if(x.stamp||y.stamp)return R16_TYPE;
    long long a=x.data,b=y.data,v;
    switch(op){
    case R16_ADD:v=a+b;break;
    case R16_SUB:v=a-b;break;
    case R16_MUL:v=a*b;break;
    case R16_LT:v=a<b;break;
    case R16_EQ:v=a==b;break;
    case R16_DIV:if(!b)return R16_ZERO;v=a/b;break;
    case R16_MOD:if(!b)return R16_ZERO;v=a%b;break;
    default:return R16_MALFORMED;
    }
    if(v<-2147483648LL||v>2147483647LL)return R16_OVERFLOW;
    *out=scalar((int)v);
    return R16_OK;
}

static void enter(struct frame *f,struct value argument) {
    f->r[0]=argument;
    for(int i=1;i<R16_REGS;i++)f->r[i]=scalar(0);
}

int r16_run(const struct r16_program *p,int *values,int n,
            int *state,int fuel,int *out,int *used) {
    if(!used)return R16_MALFORMED;
    *used=0;
    if((unsigned)n>R16_VALUES||(!values&&n)||!state||!out||
       fuel<1||fuel>R16_MAX_FUEL||r16_validate(p))return R16_MALFORMED;
    struct array heap[R16_SLOTS+1];
    struct frame stack[R16_DEPTH];
    int pc=0,depth=0,stamp=1,staged=*state;
    for(int i=1;i<=R16_SLOTS;i++)heap[i].stamp=0;
    heap[0].stamp=1;heap[0].n=n;heap[0].kind=R16_I32;
    for(int i=0;i<n;i++)heap[0].cells[i]=values[i];
    const struct value input={0,1};
    enter(stack,input);
    while(*used<fuel){
        if(!target(pc,p->n))return R16_MALFORMED;
        const int *row=p->rows[pc++];
        int op=row[0],a=row[1],b=row[2],c=row[3],rc;
        struct frame *f=stack+depth;
        struct value *r=f->r;
        (*used)++;
        switch(op){
        case R16_INPUT:r[a]=input;break;
        case R16_LEN:
            rc=check_ref(heap,r[b]);
            if(rc)return rc;
            r[a]=scalar(heap[r[b].data].n);
            break;
        case R16_GET_STATE:r[a]=scalar(staged);break;
        case R16_SET_STATE:
            if(r[a].stamp)return R16_TYPE;
            staged=r[a].data;break;
        case R16_IMM:r[a]=scalar(b);break;
        case R16_ADD: case R16_SUB: case R16_MUL:
        case R16_DIV: case R16_MOD: case R16_LT: case R16_EQ:
            rc=binary(op,r[b],r[c],r+a);
            if(rc)return rc;
            break;
        case R16_MOV:
            if(r[b].stamp&&check_ref(heap,r[b]))return R16_STALE;
            r[a]=r[b];break;
        case R16_CALL:
            if(depth+1>=R16_DEPTH)return R16_STACK;
            if(r[c].stamp&&check_ref(heap,r[c]))return R16_STALE;
            f->resume=pc;f->dst=a;
            enter(stack+(++depth),r[c]);pc=b;
            break;
        case R16_RET:
            if(r[a].stamp)return R16_TYPE;
            if(!depth){
                for(int i=0;i<n;i++)values[i]=heap[0].cells[i];
                *state=staged;*out=r[a].data;
                return R16_OK;
            }
            f=stack+(--depth);
            f->r[f->dst]=r[a];pc=f->resume;
            break;
        case R16_JMP:pc=a;break;
        case R16_JZ:
            if(r[a].stamp)return R16_TYPE;
            if(!r[a].data)pc=b;
            break;
        case R16_ALLOC:{
            if(r[b].stamp)return R16_TYPE;
            int len=r[b].data,id=1;
            if((unsigned)len>R16_VALUES)return R16_BOUNDS;
            while(id<=R16_SLOTS&&heap[id].stamp)id++;
            if(id>R16_SLOTS)return R16_EXHAUSTED;
            struct array *v=heap+id;
            v->n=len;v->kind=c;v->stamp=++stamp;
            for(int j=0;j<len;j++)v->cells[j]=0;
            r[a]=(struct value){id,stamp};
            break;
        }
        case R16_FREE:
            rc=check_ref(heap,r[a]);
            if(rc)return rc;
            if(!r[a].data)return R16_TYPE;
            heap[r[a].data].stamp=0;
            break;
        case R16_LOAD: case R16_STORE:{
            struct value ref=r[op==R16_LOAD?b:a],idx=r[op==R16_LOAD?c:b];
            rc=check_ref(heap,ref);
            if(rc)return rc;
            if(idx.stamp)return R16_TYPE;
            struct array *v=heap+ref.data;
            if((unsigned)idx.data>=(unsigned)v->n)return R16_BOUNDS;
            if(op==R16_LOAD)r[a]=scalar(v->cells[idx.data]);
            else {
                if(r[c].stamp)return R16_TYPE;
                if(v->kind==R16_U8&&(unsigned)r[c].data>255)return R16_BOUNDS;
                v->cells[idx.data]=r[c].data;
            }
            break;
        }
        default:return R16_MALFORMED;
        }
    }
    return R16_FUEL;
}
