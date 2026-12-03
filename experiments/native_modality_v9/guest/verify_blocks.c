/* Explicit hardware conformance panels; entered only by the diagnostic /check command. */
#include "platform.h"
#include "v9.h"
int compile_policy(const struct v9_state *);
int score(const int *,int *);

static void reference(const struct v9_state *s,const int f[4],int out[4]) {
    const int *v=s->value;
    int event=f[3];
    int bound=event==1||event==2||event==3||event==6||((s->active&16)&&event==v[4]);
    int preferred=(s->active&1)&&f[0]==v[0];
    int floor=(s->active&2)?v[1]:0;
    int cutoff=(s->active&4)?v[2]:-1;
    int quiet=!(s->active&8)||f[1]<=v[3];
    int eligible=preferred||(f[2]>=floor&&quiet)||(cutoff>=0&&f[2]>=cutoff);
    int wait=quiet?floor:cutoff;
    if(cutoff>=0 && wait>cutoff)wait=cutoff;
    if(!bound||!s->active){out[0]=out[1]=out[2]=0;out[3]=-1;return;}
    out[0]=eligible;out[1]=preferred;out[2]=0;out[3]=eligible?-1:wait;
}
void verify_blocks(const struct v9_state *restore){
    int checks=0,passed=0,failures=0;
    for(int mask=0;mask<32;mask++){
        struct v9_state test={19,mask,{2,13,31,-1,7}};
        if(compile_policy(&test)){failures++;continue;}
        const int pressure[]={-2,-1,0},ages[]={0,12,13,30,31,32};
        for(int event=1;event<=7;event++)for(int cls=1;cls<=3;cls++)
        for(int p=0;p<3;p++)for(int i=0;i<6;i++) {
            int f[]={cls,pressure[p],ages[i],event},observed[4],expected[4];
            reference(&test,f,expected);checks++;
            if(!score(f,observed)&&!memcmp(expected,observed,sizeof(expected)))passed++;
        }
    }
    int ok=compile_policy(restore)==OK;
    int r[]={32,checks,passed,failures,ok};vals("BLOCK_CHECK",r,5);
}
static int trial(const struct v9_state *before,struct v9_action *a,int wanted) {
    struct v9_state out=*before;
    int status=v9_apply(before,a,&out);
    return status==wanted && (wanted==0 || !memcmp(&out,before,sizeof(out)));
}
void verify_transactions(void) {
    struct v9_state src={9,1<<V9_DEADLINE,{0,0,31,0,0}};
    struct v9_action a={.revision=9,.n=1,.count=1,.rows={{V9_SET,V9_THRESHOLD,0}},.objects={{V9_INT,-2,0,0}}};
    struct v9_state next;
    int ok=0,count=0;
    ok+=v9_apply(&src,&a,&next)==OK && next.revision==10 && next.value[V9_THRESHOLD]==-2;count++;
    a.rows[0]=(struct v9_row){V9_SET,V9_BATCH,0};a.objects[0][0]=V9_FIELD;a.objects[0][1]=V9_DEADLINE;
    ok+=v9_apply(&src,&a,&next)==OK && next.value[V9_BATCH]==31 && src.value[V9_BATCH]==0;count++;
    a.objects[0][1]=V9_BATCH;ok+=trial(&src,&a,V9_HANDLE);count++;
    a.revision=8;ok+=trial(&src,&a,V9_STALE);count++;a.revision=9;
    a.objects[0][0]=V9_MS;a.objects[0][1]=-1;ok+=trial(&src,&a,V9_QUOTA);count++;
    a.objects[0][1]=60001;ok+=trial(&src,&a,V9_QUOTA);count++;
    a.objects[0][1]=0;ok+=trial(&src,&a,OK);count++;
    a.objects[0][1]=60000;ok+=trial(&src,&a,OK);count++;
    a.objects[0][0]=V9_EVENTREF;ok+=trial(&src,&a,V9_TYPE);count++;
    a.objects[0][0]=V9_MS;a.objects[0][1]=19;
    a.rows[1]=(struct v9_row){V9_BIND,V9_EVENT,2};a.n=2;ok+=trial(&src,&a,V9_HANDLE);count++;
    a.n=1;a.rows[0].op=V9_REJECT;ok+=trial(&src,&a,V9_DECLINED);count++;
    a.rows[0].op=V9_INSPECT;ok+=v9_apply(&src,&a,&next)==OK&&!memcmp(&src,&next,sizeof(src));count++;
    a.rows[0]=(struct v9_row){V9_SUB,V9_DEADLINE,0};
    ok+=v9_apply(&src,&a,&next)==OK&&next.value[V9_DEADLINE]==12;count++;
    int r[]={count,ok};vals("TRANSACTION_CHECK",r,2);
}
