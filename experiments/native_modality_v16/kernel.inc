/* V16 jobs consume capabilities, never addresses. One event is one bounded
   VM invocation. Only the trusted dispatch boundary publishes a result. */
#include "native/readout.h"
struct worker16 {
    int installed,column,pending,completed,state,result,status,fuel;
    int revision,answer,decision[4],alarm;
    struct r16_program p;
};
struct pool16 {
    int paused,preference,phase;
    struct worker16 jobs[2];
};
static struct pool16 pool16;
static struct worker16 draft16;
static int target16=-1,infer_jobs,infer_policy,inject16[2];
static u64 next16,redraw16;
_Static_assert(sizeof(pool16)<=8192*4,"context storage");

static void jobs_init(void){
    memset(&pool16,0,sizeof(pool16));target16=-1;
    infer_jobs=infer_policy=inject16[0]=inject16[1]=0;
    next16=redraw16=0;
}
static int example16(const struct worker16 *j,int *value){
    int xs[]={2,-3,4,0},state=5,used;
    return r16_run(&j->p,xs,4,&state,4096,value,&used);
}
void jobs_pack(int *p){memcpy(p,&pool16,sizeof(pool16));}
int jobs_check(const int *p,int table_version){
    struct pool16 q;memcpy(&q,p,sizeof(q));
    if((unsigned)q.paused>1||(unsigned)q.preference>2||(unsigned)q.phase>3)return MALFORMED;
    for(int i=0;i<2;i++){
        struct worker16 *j=q.jobs+i;
        if(!j->installed){
            static const struct worker16 zero;
            if(memcmp(j,&zero,sizeof(zero)))return MALFORMED;
            continue;
        }
        if(table_version<=0||j->revision!=table_version)return STALE;
        if(j->installed!=1||(unsigned)j->column>2||(unsigned)j->pending>100000||
           j->completed<1||j->revision<1||(unsigned)j->alarm>60000||
           (unsigned)j->status>9||(unsigned)j->fuel>4096)return MALFORMED;
        struct r16_program fresh={0};int answer;
        if(lower16(&fresh,j->decision,0)||memcmp(&fresh,&j->p,sizeof(fresh))||
           example16(j,&answer)||answer!=j->answer)return STALE;
    }
    return OK;
}
void jobs_unpack(const int *p){jobs_init();memcpy(&pool16,p,sizeof(pool16));}
static int work16(struct worker16 *j,int fail){
    const struct t14_table *t=t14_get(0);
    if(!t||!j->installed)return HANDLE;
    int xs[64],answer=0,st=j->state,used=0;
    for(int i=0;i<t->count;i++)xs[i]=t->rows[i].field[j->column];
    static const struct r16_program spin={1,{{R16_JMP,0,0,0}}};
    int rc=r16_run(fail?&spin:&j->p,xs,t->count,&st,4096,&answer,&used);
    if(j->completed==2147483647)rc=R16_EXHAUSTED;
    j->fuel=used;j->status=rc;
    if(rc){j->pending=0;return rc;}
    j->state=st;j->result=answer;j->completed++;
    return 0;
}
static int weight16(int i){return pool16.preference==i+1?3:1;}
static int step_job16(void){
    int total=weight16(0)+weight16(1);
    int id=(pool16.phase%total)>=weight16(0);
    if(!pool16.jobs[id].pending)id^=1;
    struct worker16 *j=pool16.jobs+id;
    if(!j->pending)return 0;
    pool16.phase=(pool16.phase+1)%total;
    j->pending--;work16(j,inject16[id]);inject16[id]=0;
    return 1;
}
static void jobs_after(void){
    const struct t14_table *t=t14_get(0);
    if(!t)return;
    for(int i=0;i<2;i++){
        struct worker16 *j=pool16.jobs+i;
        if(j->installed&&j->revision!=t->version){
            j->revision=t->version;
            if(j->pending<100000)j->pending++;
        }
    }
}
static void jobs_poll(void){
    if(pool16.paused)return;
    u64 now=ticks();
    if(now<next16)return;
    next16=now+tsc_ms;
    for(int i=0;i<2;i++){
        struct worker16 *j=pool16.jobs+i;
        if(j->alarm&&!--j->alarm&&j->pending<100000)j->pending++;
    }
    if(step_job16()&&visible&&now>=redraw16){
        redraw16=now+50*tsc_ms;
        render15();
    }
}
static void jobs_paint(void){
    d_rect(51,15,144,26,PN_BG);
    d_text(55,19,"REFLEX / 16",PN_INK,2);
    if(!pool16.jobs[0].installed&&!pool16.jobs[1].installed)return;
    d_rect(0,566,800,34,PN_CARD);
    d_text(12,578,pool16.paused?"PAUSED":"ACTIVE",PN_DIM,1);
    for(int i=0;i<2;i++){
        struct worker16 *j=pool16.jobs+i;
        if(!j->installed)continue;
        int x=86+i*354;
        d_text(x,578,i?"B":"A",PN_MINT,1);
        d_num(x+15,574,j->result,PN_INK,2);
        d_text(x+161,578,"WAIT",PN_DIM,1);d_num(x+194,578,j->pending,PN_HOT,1);
        d_text(x+242,578,"WT",PN_DIM,1);d_num(x+263,578,weight16(i),PN_MINT,1);
        if(j->status)d_text(x+279,578,"FAULT",PN_BAD,1);
    }
}
static int jobs_command(char *s){
    const char *q;int v[3];
    if(equal(s,"/reset")){jobs_init();return -1;}
    if(equal(s,"/cancel")){target16=-1;return -1;}
    if(equal(s,"/pause")){pool16.paused=1;return OK;}
    if(equal(s,"/resume")){pool16.paused=0;return OK;}
    if(equal(s,"/jobs")){
        for(int i=0;i<2;i++){
            struct worker16 *j=pool16.jobs+i;
            int a[]={i,j->installed,j->column,j->pending,j->completed,j->state,
                     j->result,j->status,j->fuel,weight16(i)};
            vals("JOB16",a,10);
        }
        int a[]={pool16.paused,pool16.preference,infer_policy,infer_jobs,sizeof(pool16)};
        vals("SCHED16",a,5);return OK;
    }
    if((q=after(s,"/task "))){
        target16=-1;
        if(!numbers(&q,v,2)||!q[0]||(unsigned)v[0]>1||(unsigned)v[1]>2||!t14_get(0))return MALFORMED;
        int d[5];u64 begin=ticks();predict16(q,d);infer_jobs++;
        value64("INFER16",ticks()-begin);
        memset(&draft16,0,sizeof(draft16));
        draft16.column=v[1];draft16.revision=t14_get(0)->version;
        memcpy(draft16.decision,d,sizeof(draft16.decision));
        if(lower16(&draft16.p,d,0))return MALFORMED;
        target16=v[0];vals("DRAFT16",d,4);
        say("CHECK16 2 -3 4 0   STATE 5   /admit answer\n");return OK;
    }
    if((q=after(s,"/admit "))){
        if(target16<0||!numbers(&q,v,1)||*q)return MALFORMED;
        int id=target16;target16=-1;
        if(!t14_get(0)||t14_get(0)->version!=draft16.revision||
           pool16.jobs[id].pending||pool16.jobs[id].alarm)return STALE;
        if(example16(&draft16,&draft16.answer)||draft16.answer!=v[0])return V10_CLARIFY;
        draft16.installed=1;draft16.state=pool16.jobs[id].state;
        if(work16(&draft16,0))return V10_CLARIFY;
        pool16.jobs[id]=draft16;inject16[id]=0;
        int a[]={id,draft16.result,draft16.p.n};vals("ACTIVE16",a,3);return OK;
    }
    if((q=after(s,"/policy "))){
        if(!*q)return MALFORMED;
        int d[5];predict16(q,d);infer_policy++;
        pool16.preference=d[4];pool16.phase=0;
        vals("POLICY16",&pool16.preference,1);return OK;
    }
    if((q=after(s,"/batch "))){
        if(!pool16.paused||!numbers(&q,v,1)||*q||(unsigned)v[0]>10000)return MALFORMED;
        for(int i=0;i<v[0];i++)if(!step_job16())break;
        return OK;
    }
    const char *ops[]={"/queue ","/alarm ","/canceljob ","/fail ","/send "};
    for(int op=0;op<5;op++)if((q=after(s,ops[op]))){
        if(!numbers(&q,v,(op==2||op==3)?1:2)||*q||(unsigned)v[0]>1)return MALFORMED;
        struct worker16 *j=pool16.jobs+v[0];
        if(!j->installed)return HANDLE;
        if(op==0){
            if(v[1]<1||v[1]>100000-j->pending)return QUOTA;
            j->pending+=v[1];j->status=0;
        }else if(op==1){
            if((unsigned)v[1]>60000)return QUOTA;
            j->alarm=v[1];
        }else if(op==2){j->pending=j->alarm=inject16[v[0]]=0;}
        else if(op==3)inject16[v[0]]=1;
        else{
            if((unsigned)v[1]>1||v[0]==v[1]||j->status)return MALFORMED;
            struct worker16 *other=pool16.jobs+v[1];
            if(!other->installed||other->pending)return STALE;
            other->state=j->result;other->pending=1;
        }
        return OK;
    }
    return -1;
}
