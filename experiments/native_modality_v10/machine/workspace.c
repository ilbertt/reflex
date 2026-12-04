/* Each persistent object owns validated SSA, sealed-image bytes and its last
   committed value in supervisor memory. A single user RX slot is activated
   on demand. A mode switch scrubs the previous object's transient workspace. */
#include "platform.h"
#include "workspace.h"

struct object {
    int revision, last, evaluated, called[V10_SLOTS];
    unsigned size;
    struct v10_program program;
    unsigned char image[4096];
    char cache_key[V10_LINE+1];
};
static struct object objects[V10_SLOTS], staged;
static int active_slot=-1;
void v10_drop_code(void);
const void *v10_object_page(void){return &objects[V10_SLOTS-1];}
static int patches[64], patch_count;
static unsigned cursor;
static int temporaries;
enum { INTEGER=1, BOOLEAN=2 };

const struct v10_program *v10_current_program(int slot) {
    return (unsigned)slot<V10_SLOTS ? &objects[slot].program : 0;
}
int v10_revision(int slot) {
    return (unsigned)slot<V10_SLOTS ? objects[slot].revision : -1;
}
static int dependencies(const struct object *o) {
    for(int s=0;s<V10_SLOTS;s++) if(o->called[s] && o->called[s]!=objects[s].revision) return STALE;
    return OK;
}
static void emit(unsigned n){staged.image[cursor++]=(unsigned char)n;}
static void word(unsigned n){for(int i=0;i<4;i++){emit(n);n>>=8;}}
static void mem(unsigned opcode,int offset){emit(opcode);emit(0x87);word((unsigned)offset);}
static int address(int i){return (int)__builtin_offsetof(struct slot,values)+4*i;}
static void load(int i){mem(0x8b,address(i));}
static void imm(int i){emit(0xb8);word((unsigned)i);}
static int valid_arg(int a,int n){return (unsigned)a<(unsigned)n;}
static void overflow_check(void){
    emit(0x0f);emit(0x80);
    patches[patch_count++]=(int)cursor;
    word(0);
}
/* All dynamic operand addresses are compiler-allocated offsets in a private
   numerical slot. One CALL level is inlined with immutable revision pins. */
static int lower(const struct v10_program *p,int own,int parent,int left,int right,int *result) {
    if(p->n<1||p->n>V10_ROWS)return QUOTA;
    int refs[V10_ROWS],types[V10_ROWS];
    for(int i=0;i<p->n;i++) {
        const int *row=p->rows[i];
        int op=row[0],a=row[1],b=row[2],c=row[3],type=INTEGER;
        if(cursor+64>sizeof(staged.image)||temporaries>=64)return QUOTA;
        if(op>=V10_X&&op<=V10_LAST) {
            if(a||b||c)return MALFORMED;
            if(parent>=0 && op==V10_X)load(left);
            else if(parent>=0 && op==V10_Y)load(right);
            else if(parent>=0 && op==V10_ACC)imm(0);
            else if(parent>=0 && op==V10_LAST)mem(0x8b,4*(4+own));
            else mem(0x8b,4*(op-1));
        } else if(op==V10_IMM) {
            if(b||c)return MALFORMED;
            imm(a);
        } else if(op==V10_CALL) {
            if(parent>=0 || (unsigned)a>=V10_SLOTS || a==own || !objects[a].revision ||
               !valid_arg(b,i)||!valid_arg(c,i))return HANDLE;
            if(types[b]!=INTEGER||types[c]!=INTEGER)return TYPE;
            int dep=dependencies(&objects[a]);
            if(dep)return dep;
            int value;
            int code=lower(&objects[a].program,a,own,refs[b],refs[c],&value);
            if(code)return code;
            staged.called[a]=objects[a].revision;
            refs[i]=value;types[i]=INTEGER;
            continue;
        } else {
            if(op<V10_ADD || op>V10_SELECT)return MALFORMED;
            if(!valid_arg(a,i)||!valid_arg(b,i))return HANDLE;
            if(op==V10_SELECT) {
                if(!valid_arg(c,i))return HANDLE;
                if(types[a]!=BOOLEAN || types[b]!=types[c])return TYPE;
                type=types[b];
                load(refs[a]);emit(0x85);emit(0xc0);
                load(refs[c]);emit(0x0f);mem(0x45,address(refs[b]));
            } else {
                if(c)return MALFORMED;
                if(types[a]!=INTEGER||types[b]!=INTEGER)return TYPE;
                load(refs[a]);
                if(op==V10_ADD || op==V10_SUB || op==V10_MUL) {
                    if(op==V10_MUL){emit(0x0f);mem(0xaf,address(refs[b]));}
                    else mem(op==V10_ADD?0x03:0x2b,address(refs[b]));
                    overflow_check();
                } else {
                    mem(0x3b,address(refs[b]));
                    emit(0x0f);emit(op==V10_LT?0x9c:0x94);emit(0xc0);
                    emit(0x0f);emit(0xb6);emit(0xc0);
                    type=BOOLEAN;
                }
            }
        }
        refs[i]=temporaries++;types[i]=type;
        mem(0x89,address(refs[i]));
    }
    if(types[p->n-1]!=INTEGER)return TYPE;
    *result=refs[p->n-1];
    return OK;
}
static void finish(int value) {
    load(value);mem(0x89,(int)__builtin_offsetof(struct slot,results));emit(0xcd);emit(0x80);
    if(patch_count) {
        for(int i=0;i<patch_count;i++) {
            int disp=(int)cursor-(patches[i]+4);
            memcpy(staged.image+patches[i],&disp,4);
        }
        imm(V10_OVERFLOW);mem(0x89,(int)__builtin_offsetof(struct slot,results)+4);
        emit(0xcd);emit(0x80);
    }
}
static int prepare(int slot,int expected,const struct v10_program *p) {
    if((unsigned)slot>=V10_SLOTS || !p)return HANDLE;
    struct object *old=&objects[slot];
    if(expected!=old->revision)return STALE;
    if(!p->n)return V10_CLARIFY;
    if(old->revision==2147483647)return QUOTA;
    memset(&staged,0,sizeof(staged));
    patch_count=0;cursor=0;temporaries=0;
    int value;
    int status=lower(p,slot,-1,0,0,&value);
    if(status)return status;
    if(cursor+32>sizeof(staged.image))return QUOTA;
    finish(value);
    staged.program.n=p->n;
    memcpy(staged.program.rows,p->rows,(unsigned)p->n*sizeof(p->rows[0]));
    staged.size=cursor;staged.revision=old->revision+1;staged.last=old->last;
    return OK;
}
int v10_validate(int slot,int expected,const struct v10_program *p) {
    return prepare(slot,expected,p);
}
int v10_verified_current(int slot) {
    return (unsigned)slot<V10_SLOTS && objects[slot].evaluated && !dependencies(&objects[slot]);
}
int v10_install(int slot,int expected,const struct v10_program *p) {
    int status=prepare(slot,expected,p);
    if(status)return status;
    status=seal_code(staged.image,staged.size);
    if(status)return status;
    objects[slot]=staged;active_slot=slot;
    return OK;
}
int v10_cache_hit(int slot,const char *text) {
    if((unsigned)slot>=V10_SLOTS || !text || !*text)return 0;
    const struct object *o=&objects[slot];
    return v10_verified_current(slot) && equal(text,o->cache_key);
}
void v10_remember(int slot,const char *text) {
    if((unsigned)slot>=V10_SLOTS)return;
    uptr n=strlen(text);
    if(n<=V10_LINE)memcpy(objects[slot].cache_key,text,n+1);
}
static int evaluate(const struct object *o,const int *v,int count,int y,int acc,int last,int *result) {
    memset(user_stack,0,(uptr)user_stack_top-(uptr)user_stack);
    memset(&user_data,0,sizeof(user_data));
    user_data.fields[1]=y;user_data.fields[3]=last;
    for(int s=0;s<V10_SLOTS;s++)user_data.fields[4+s]=o->called[s]?objects[s].last:0;
    for(int j=0;j<count;j++) {
        user_data.fields[0]=v[j];user_data.fields[2]=acc;user_data.results[1]=0;
        int status=run_code();
        if(status)return status==2?QUOTA:TYPE;
        if(user_data.results[1])return V10_OVERFLOW;
        acc=user_data.results[0];
    }
    *result=acc;
    return OK;
}
int v10_run(int slot,const int *v,int count,int y,int fold,int *result) {
    if((unsigned)slot>=V10_SLOTS || !objects[slot].revision)return HANDLE;
    if(count<1||count>64||(!fold&&count!=1))return QUOTA;
    struct object *o=&objects[slot];
    int status=dependencies(o);
    if(status)return status;
    if(active_slot!=slot) {
        status=seal_code(o->image,o->size);
        if(status)return status;
        active_slot=slot;
    }
    status=evaluate(o,v,count,y,0,o->last,result);
    if(!status){o->last=*result;o->evaluated=1;}
    return status;
}
int v10_trial(int slot,int expected,const struct v10_program *p,int x,int y,int acc,int last,int *result) {
    int status=prepare(slot,expected,p);
    if(status)return status;
    status=seal_code(staged.image,staged.size);
    if(status)return status;
    status=evaluate(&staged,&x,1,y,acc,last,result);
    if(active_slot>=0)seal_code(objects[active_slot].image,objects[active_slot].size);
    else v10_drop_code();
    memset(&user_data,0,sizeof(user_data));
    memset(user_stack,0,(uptr)user_stack_top-(uptr)user_stack);
    return status;
}
void v10_state(int slot) {
    const struct object *o=&objects[slot];
    int row[]={slot,o->revision,o->last,o->program.n,(int)o->size};
    vals("STATE",row,5);
}
void v10_reset(void) {
    v10_drop_code();
    memset(objects,0,sizeof(objects));memset(&user_data,0,sizeof(user_data));
    memset(user_stack,0,(uptr)user_stack_top-(uptr)user_stack);
    active_slot=-1;
}

/* Only the fixed, guest-local conformance harness may access this backup. */
static struct object saved[V10_SLOTS];
static int saved_slot;
void v10_snapshot(int restore) {
    if(!restore){memcpy(saved,objects,sizeof(saved));saved_slot=active_slot;return;}
    memcpy(objects,saved,sizeof(saved));active_slot=-1;
    if((unsigned)saved_slot<V10_SLOTS && objects[saved_slot].revision) {
        seal_code(objects[saved_slot].image,objects[saved_slot].size);
        active_slot=saved_slot;
    } else v10_drop_code();
    memset(saved,0,sizeof(saved));
}


void v10_storage(void) {
    unsigned used=0,rows=0,bytes=0,keys=0;
    for(int i=0;i<V10_SLOTS;i++) if(objects[i].revision) {
        used++;rows+=objects[i].program.n;bytes+=objects[i].size;keys+=strlen(objects[i].cache_key);
    }
    unsigned reserved=sizeof(objects);
    int v[]={V10_SLOTS,(int)used,(int)rows,(int)bytes,(int)keys,(int)reserved,
             (int)sizeof(staged),(int)sizeof(saved)};
    vals("STORAGE",v,8);
}
