#include "platform.h"
#include "workspace.h"

static char input[V10_LINE+1];
static int slot, mode=3, echo, requests, forwards, cache_hits, executions;
static int example_count, example_rows[3][5];
int v10_examples(int index,int out[3][5]) {
    if(index!=slot)return 0;
    memcpy(out,example_rows,(unsigned)example_count*sizeof(example_rows[0]));
    return example_count;
}
static struct { int armed,slot,version,x,y; u64 due; } timer;
extern const float *v10_stage(int stage,unsigned *count) __attribute__((weak));
void v10_pages(void);
void v10_storage(void);
void v10_workspace_protection(void);
extern void v10_clear_context(void) __attribute__((weak));
static void done(int rc) {
    int r[]={rc,slot,v10_revision(slot),requests,forwards,cache_hits,executions};
    vals("DONE",r,7);
}
static const char *after(const char *s,const char *prefix) {
    while(*prefix && *prefix==*s){prefix++;s++;}
    return !*prefix?s:0;
}
static int integers(const char *s,int *out,int limit) {
    int n=0;
    for(;;) {
        while(*s==' ')s++;
        if(!*s)return n;
        if(n==limit)return -1;
        int minus=*s=='-';
        if(minus||*s=='+')s++;
        if(*s<'0'||*s>'9')return -1;
        long long val=0;
        do {
            val=val*10+(*s++-'0');
            if(val>2147483647LL+minus)return -1;
        } while(*s>='0'&&*s<='9');
        if(*s&&*s!=' ')return -1;
        out[n++]=(int)(minus?-val:val);
    }
}
static void run(int s,const int *values,int n,int y,int fold,int event) {
    u64 t=ticks();int answer=0;
    int rc=v10_run(s,values,n,y,fold,&answer);
    u64 end=ticks();
    if(rc==0)executions+=n;
    int row[]={rc,s,v10_revision(s),answer,n,fold,forwards};
    vals(event?"EVENT":"RESULT",row,7);
    value64("EXEC",end-t);
    if(!event){v10_state(s);done(rc);}
}
static void deliver(void) {
    if(!timer.armed||ticks()<timer.due)return;
    timer.armed=0;
    if(v10_revision(timer.slot)!=timer.version) {
        int row[]={STALE,timer.slot,timer.version,0,0,0,forwards};vals("EVENT",row,7);
    } else run(timer.slot,&timer.x,1,timer.y,0,1);
}
static int cacheable(int mode_id) { return mode_id==3; }
static void request(const char *text,int selected) {
    int rc=MALFORMED,version=v10_revision(slot);
    u64 start=ticks();
    requests++;
    if(cacheable(selected)&&v10_cache_hit(slot,text)) {
        cache_hits++;
        int route=0;vals("ROUTE",&route,1);value64("TOTAL",ticks()-start);
        v10_state(slot);done(0);return;
    }
    int feedback=0;
    for(int pass=0;pass<2;pass++) {
        struct v10_program draft={0};int route=-1;
        if(v10_feedback)v10_feedback(feedback);
        u64 t=ticks();
        int produced=v10_request(text,selected,slot,version,&draft,&route);
        u64 inferred=ticks();
        u64 profile[8]={0};
        if(v10_profile)v10_profile(profile);
        forwards+=(int)profile[7];
        int info[]={pass,feedback,produced,draft.n};vals("INFERENCE",info,4);vals("ROUTE",&route,1);
        for(int i=0;i<draft.n&&i<V10_ROWS;i++)vals("ROW",draft.rows[i],4);
        say("PROFILE");
        for(int i=0;i<8;i++){uart_put(' ');number((long long)profile[i]);}
        uart_put('\n');
        u64 installing=ticks();
        if(produced)rc=produced;
        else if(selected==5 && route==0) {
            const struct v10_program *cur=v10_current_program(slot);
            int match=v10_verified_current(slot) && cur->n==draft.n &&
                      memcmp(cur->rows,draft.rows,(unsigned)cur->n*sizeof(cur->rows[0]))==0;
            rc=match?0:STALE;
            if(match)cache_hits++;
        } else rc=v10_install(slot,version,&draft);
        u64 ended=ticks();
        int receipt[]={rc,slot,v10_revision(slot)};vals("INSTALL",receipt,3);
        say("TIMING ");number((long long)(inferred-t));uart_put(' ');number((long long)(ended-installing));uart_put('\n');
        if(rc==0){
            if(v10_committed && v10_revision(slot)!=version)v10_committed(slot,v10_revision(slot),text);
            if(cacheable(selected))v10_remember(slot,text);
            break;
        }
        if(pass || (selected!=4 && !((selected==0||selected==3||selected==5)&&route==3)))break;
        feedback=(route==3 && !produced && !draft.n)?1:-rc;
    }
    value64("TOTAL",ticks()-start);v10_state(slot);done(rc);
}
static void dispatch(char *s) {
    const char *p; int v[64];
    if(equal(s,"/inspect")) {
        page_report();v10_pages();v10_storage();for(int i=0;i<V10_SLOTS;i++)v10_state(i);done(0);
    }else if(equal(s,"/test")){
        check_protection();v10_workspace_protection();v10_workspace_check();v10_pages();done(0);
    }else if(equal(s,"/reset")){
        v10_reset();timer.armed=0;slot=0;mode=3;example_count=0;
        if(v10_clear_context)v10_clear_context();
        v10_state(slot);done(0);
    }else if(equal(s,"/echo")){echo=!echo;done(0);}
    else if((p=after(s,"/stage "))){
        if(integers(p,v,1)!=1||!v10_stage){done(HANDLE);return;}
        unsigned n=0;const float *data=v10_stage(v[0],&n);
        if(!data||n>65536){done(HANDLE);return;}
        say("STAGE ");number(v[0]);uart_put(' ');number(n);
        for(unsigned i=0;i<n;i++){u32 bits;memcpy(&bits,data+i,4);uart_put(' ');number(bits);}
        uart_put('\n');done(0);
    }else if((p=after(s,"/mode "))){
        if(integers(p,v,1)!=1||(unsigned)v[0]>7){done(MALFORMED);return;}
        mode=v[0];vals("MODE",&mode,1);done(0);
    }else if((p=after(s,"/use "))){
        if(integers(p,v,1)!=1||(unsigned)v[0]>=V10_SLOTS){done(HANDLE);return;}
        if(slot!=v[0])example_count=0;
        slot=v[0];v10_state(slot);done(0);
    }else if(equal(s,"/examples-clear")){
        example_count=0;done(0);
    }else if((p=after(s,"/example "))){
        if(integers(p,v,5)!=5){done(MALFORMED);return;}
        if(example_count>=3){done(QUOTA);return;}
        memcpy(example_rows[example_count++],v,sizeof(example_rows[0]));
        int receipt[]={slot,example_count};vals("EXAMPLES",receipt,2);done(0);
    }else if((p=after(s,"/run "))){
        if(integers(p,v,2)!=2){done(MALFORMED);return;}
        run(slot,v,1,v[1],0,0);
    }else if((p=after(s,"/fold "))){
        int n=integers(p,v,64);
        if(n<=0){done(MALFORMED);return;}
        run(slot,v,n,0,1,0);
    }else if((p=after(s,"/after "))){
        if(integers(p,v,3)!=3||v[0]<1||v[0]>60000){done(MALFORMED);return;}
        if(!v10_revision(slot)){done(HANDLE);return;}
        timer.slot=slot;timer.version=v10_revision(slot);timer.x=v[1];timer.y=v[2];
        timer.due=ticks()+tsc_ms*v[0];timer.armed=1;
        int armed[]={slot,timer.version,v[0]};vals("TIMER",armed,3);done(0);
    }else if(s[0]=='/'){done(MALFORMED);}
    else request(s,mode);
}
void guest_main(void) {
    platform_init();
    say("REFLEX10 READY ");number(tsc_ms);uart_put('\n');
    int len=0,bad=0,cr=0;unsigned losses=rx_lost;
    for(;;) {
        deliver();
        if(rx_lost!=losses){losses=rx_lost;bad=1;}
        if(rx_begin==rx_end){__asm__ volatile("sti; hlt; cli":::"memory");continue;}
        char ch=(char)rx_bytes[rx_begin++&2047];
        if(ch=='\n'&&cr){cr=0;continue;}
        cr=ch=='\r';
        if(ch=='\r'||ch=='\n'){
            if(echo)say("\r\n");
            __asm__ volatile("sti":::"memory");
            if(bad)done(MALFORMED);else if(len){input[len]=0;dispatch(input);}
            __asm__ volatile("cli":::"memory");
            bad=0;len=0;
        }else if(ch==8||ch==127){if(len&&!bad){len--;if(echo)say("\b \b");}}
        else if(ch>=32&&ch<127&&len<V10_LINE){input[len++]=ch;if(echo)uart_put(ch);}
        else bad=1;
    }
}
