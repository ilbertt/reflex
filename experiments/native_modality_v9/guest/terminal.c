#include "platform.h"
#include "v9.h"
#define INPUT_CAP 1024
int compile_policy(const struct v9_state *);
int score(const int *,int *);
void verify_blocks(const struct v9_state *);
void verify_transactions(void);
extern const float *v9_stage(int,unsigned *) __attribute__((weak));
extern void v9_profile(u64 *) __attribute__((weak));
static struct v9_state installed;
static int calls,callback_count,pending,timer_age,initial_age;
static u64 birth,armed_at;
static char input[INPUT_CAP+1];
static void done(int);
static int echo,predicate_revision;
extern int v9_predicate(const char *,int rows[12][4]) __attribute__((weak));
int compile_predicate(const int rows[12][4],int);
int run_predicate(const int *,int *);
void reset_predicate(void);
static void predicate_request(const char *text){
    if(!v9_predicate){done(HANDLE);return;}
    int rows[12][4]={{0}};
    calls++;
    u64 begin=ticks();
    int n=v9_predicate(text,rows);
    u64 inferred=ticks();
    int status=n<=0?V9_DECLINED:compile_predicate(rows,n);
    u64 compiled=ticks();
    if(!status)predicate_revision++;
    for(int i=0;i<n&&i<12;i++)vals("PREDROW",rows[i],4);
    int receipt[]={status,predicate_revision,n};vals("PREDCOMMIT",receipt,3);
    say("TIMING ");number(inferred-begin);uart_put(' ');number(compiled-inferred);uart_put(' ');number(compiled-begin);uart_put('\n');
    done(status);
}
static void state(void) {
    int a[7]={installed.revision,installed.active};
    memcpy(a+2,installed.value,5*sizeof(int));vals("STATE",a,7);
}
static void done(int status){int row[]={status,installed.revision,calls};vals("DONE",row,3);}
static const char *after(const char *text,const char *prefix) {
    while(*prefix && *text==*prefix){prefix++;text++;}return *prefix?0:text;
}
static void restart_timer(int retain) {
    u64 now=ticks();
    if(!retain||!pending) birth=now;
    int age=(int)((now-birth)/tsc_ms); if(age>60000)age=60000;
    int f[]={2,2,age,1},d[4];u64 begin=ticks();int status=score(f,d);u64 cycles=ticks()-begin;
    vals("FIELDS",f,4);vals("ACTION",d,4);value64("EXEC",cycles);
    initial_age=age;timer_age=-1;pending=!status&&!d[0];
    if(pending&&d[3]>age&&d[3]-age<=60000){armed_at=ticks();timer_age=d[3];}
}
static void callback(void) {
    if(timer_age<0 || ticks()-armed_at<(u64)(timer_age-initial_age)*tsc_ms)return;
    int age=(int)((ticks()-birth)/tsc_ms);
    int f[]={2,2,age,2},d[4];u64 begin=ticks();
    score(f,d);u64 end=ticks();
    int r[]={installed.revision,++callback_count,age,d[0],d[1],d[2],d[3],calls};
    say("EVENT");for(int i=0;i<8;i++){uart_put(' ');number(r[i]);}
    uart_put(' ');number((long long)(end-begin));uart_put(' ');number((long long)(end-armed_at));uart_put('\n');
    timer_age=-1;pending=!d[0];
    if(pending&&d[3]>age&&d[3]-age<=60000){initial_age=age;armed_at=end;timer_age=d[3];}
}
static int ints(const char *p,int *out,int n) {
    for(int i=0;i<n;i++) {
        while(*p==' ')p++;
        int sign=1;
        if(*p=='-'){sign=-1;p++;}
        if(*p<'0'||*p>'9')return 0;
        long long val=0;
        do{val=val*10+*p++-'0';if(val>2147483647LL+(sign<0))return 0;}while(*p>='0'&&*p<='9');
        out[i]=(int)(val*sign);
    }
    while(*p==' ')p++;
    return !*p;
}
static void test(void) {
    int prior[4],after_test[4],fields[]={2,2,3,1};
    score(fields,prior);check_protection();score(fields,after_test);
    int intact=memcmp(prior,after_test,sizeof(prior))==0;
    vals("RESTORED",&intact,1);
}
static void stage(const char *p) {
    int id;unsigned n=0;if(!ints(p,&id,1)||id<0||id>64){done(MALFORMED);return;}
    const float *data=v9_stage?v9_stage(id,&n):0;
    if(!data)n=0;
    if(n>200000){done(QUOTA);return;}
    say("STAGE ");number(id);uart_put(' ');number(n);
    for(unsigned i=0;i<n;i++){u32 bits;memcpy(&bits,data+i,4);uart_put(' ');number(bits);}uart_put('\n');done(OK);
}
static const char *request(const char *p,int interactive) {
    int feedback=0,status=MALFORMED;
    for(int pass=0;pass<(interactive?2:1);pass++){
        struct v9_action action={0};
        struct v9_state next=installed;
        u64 start=ticks();
        int produced=v9_generate(p,&installed,feedback,&action);
        u64 inferred=ticks();calls++;
        int info[]={pass,feedback,produced,action.revision,action.n,action.count};vals("INFERENCE",info,6);
        for(int i=0;i<action.count&&i<V9_MAX_OBJECTS;i++){
            int obj[5]={i};memcpy(obj+1,action.objects[i],4*sizeof(int));vals("OBJECT",obj,5);
        }
        for(int i=0;i<action.n&&i<V9_MAX_ROWS;i++)vals("ROW",(int*)&action.rows[i],3);
        int inspect=!produced&&action.n==1&&action.rows[0].op==V9_INSPECT;
        status=produced?produced:v9_apply(&installed,&action,&next);
        u64 validated=ticks(),compiled=validated;
        if(!status&&!inspect){
            status=compile_policy(&next);compiled=ticks();
            if(!status)installed=next;
        }
        say("TIMING ");number(inferred-start);uart_put(' ');number(compiled-validated);uart_put(' ');number(compiled-start);uart_put('\n');
        if(v9_profile){u64 costs[8]={0};v9_profile(costs);say("MODEL_PROFILE");for(unsigned i=0;i<8;i++){uart_put(' ');number(costs[i]);}uart_put('\n');}
        state();int observation[]={status,inspect,installed.revision,installed.active};vals("OBS",observation,4);
        if(!status&&!inspect){restart_timer(1);break;}
        if(status==V9_DECLINED||produced)break;
        feedback=inspect?1:-status;
    }
    done(status);return p;
}
static void dispatch(char *line) {
    const char *p;
    if(equal(line,"/inspect")){page_report();state();done(0);}
    else if(equal(line,"/check")){verify_blocks(&installed);verify_transactions();state();done(0);}
    else if((p=after(line,"/predicate ")))predicate_request(p);
    else if((p=after(line,"/check "))){
        int f[4],answer=0;if(!ints(p,f,4)){done(MALFORMED);return;}
        int status=run_predicate(f,&answer);
        vals("FIELDS",f,4);if(!status)vals("PREDICATE",&answer,1);done(status);
    }
    else if(equal(line,"/test")){test();done(0);}
    else if(equal(line,"/echo")){echo=!echo;done(0);}
    else if(equal(line,"/event")){restart_timer(0);done(0);}
    else if(equal(line,"/reset")){memset(&installed,0,sizeof(installed));predicate_revision=0;reset_predicate();compile_policy(&installed);pending=0;timer_age=-1;state();done(0);}
    #ifdef V9_LAB_FIXTURE
    else if((p=after(line,"/fixture "))){
        int n;if(!ints(p,&n,1)||n<0||n>3){done(MALFORMED);return;}
        struct v9_state fixture={1,31,{n==2?2:1,20,80,10,n==3?7:4}};
        if(!n)memset(&fixture,0,sizeof(fixture));
        int status=compile_policy(&fixture);
        if(!status){installed=fixture;pending=0;timer_age=-1;}
        state();done(status);
    }
#endif
    else if((p=after(line,"/probe "))){
        int f[4],d[4];if(!ints(p,f,4)){done(MALFORMED);return;}
        int status=score(f,d);vals("FIELDS",f,4);vals("ACTION",d,4);done(status);
    }else if((p=after(line,"/stage ")))stage(p);
    else if((p=after(line,"/one ")))request(p,0);
    else if((p=after(line,"/interactive ")))request(p,1);
    else if(line[0]=='/')done(MALFORMED);
    else request(line,1);
}
void guest_main(void) {
    platform_init();
    if(compile_policy(&installed)!=0){say("BOOT compiler failed\n");return;}
    say("REFLEX9 READY ");number(tsc_ms);uart_put('\n');
    timer_age=-1;int len=0,bad=0,cr=0;unsigned losses=rx_lost;
    while(1){
        callback();
        if(rx_lost!=losses){losses=rx_lost;bad=1;}
        if(rx_begin==rx_end){__asm__ volatile("sti; hlt; cli":::"memory");continue;}
        char ch=(char)rx_bytes[rx_begin++&2047];
        if(ch=='\n'&&cr){cr=0;continue;}cr=ch=='\r';
        if(ch=='\r'||ch=='\n'){
            if(echo) say("\r\n");
            __asm__ volatile("sti":::"memory");
            if(bad)done(MALFORMED);else if(len){input[len]=0;dispatch(input);}
            __asm__ volatile("cli":::"memory");bad=0;len=0;
        }else if(ch==8||ch==127){if(len&&!bad){len--;if(echo)say("\b \b");}}
        else if(ch>=32&&ch<127&&len<INPUT_CAP){input[len++]=ch;if(echo)uart_put(ch);}
        else bad=1;
    }
}
