#include "session.h"
static char input[V10_LINE+1];
static int slot,echo,requests,executions;
static struct { int armed,slot,version,x,y; u64 due; } timer;
void v10_pages(void);
void v10_storage(void);
void v10_workspace_protection(void);
int v10_examples(int index,int out[3][5]){(void)index;(void)out;return 0;}
static void done(int rc){
    int r[]={rc,slot,v10_revision(slot),requests,v11_forwards(),v11_reuses(),executions}; vals("DONE",r,7);
}
static const char *after(const char *s,const char *prefix){
    while(*prefix && *prefix==*s){prefix++;s++;}return !*prefix?s:0;
}
static int read_int(const char **cursor,int *value){
    const char *s=*cursor;while(*s==' ')s++;
    int minus=*s=='-';if(minus||*s=='+')s++;
    if(*s<'0'||*s>'9')return 0;
    long long n=0;
    do{
        n=n*10+(*s++-'0'); if(n>2147483647LL+minus)return 0;
    }while(*s>='0'&&*s<='9');
    if(*s&&*s!=' ')return 0;
    while(*s==' ')s++;
    *cursor=s;*value=(int)(minus?-n:n);return 1;
}
static int numbers(const char **s,int *out,int n){
    for(int i=0;i<n;i++)if(!read_int(s,out+i))return 0;
    return 1;
}
static int label(const char *s,int *status,int *value){
    if(equal(s,"overflow")){*status=V10_OVERFLOW;*value=0;return 1;}
    *status=OK;return read_int(&s,value)&&!*s;
}
static void run(int s,const int *values,int n,int y,int fold,int event){
    u64 t=ticks();int answer=0;
    int rc=v11_allowed(s)?v10_run(s,values,n,y,fold,&answer):HANDLE;
    u64 end=ticks();
    if(rc==0)executions+=n;
    int row[]={rc,s,v10_revision(s),answer,n,fold,v11_forwards()};
    vals(event?"EVENT":"RESULT",row,7);
    if(!event){value64("EXEC",end-t);v10_state(s);done(rc);}
}
static void deliver(void){
    if(!timer.armed||ticks()<timer.due)return;
    timer.armed=0;
    if(v10_revision(timer.slot)!=timer.version||!v11_allowed(timer.slot)){
        int row[]={STALE,timer.slot,timer.version,0,0,0,v11_forwards()};vals("EVENT",row,7);
    }else run(timer.slot,&timer.x,1,timer.y,0,1);
}
static void dispatch(char *s){
    const char *p;int v[64],status=0,value=0,rc=MALFORMED;
    if(equal(s,"/inspect")){
        page_report();v10_pages();v10_storage();v11_storage();for(int i=0;i<V10_SLOTS;i++)v10_state(i);rc=OK;
    }else if(equal(s,"/test")){
        check_protection();v10_workspace_protection();v10_workspace_check();v10_pages();rc=OK;
    }else if(equal(s,"/memory")){v11_memory(slot);rc=OK;}
    else if(equal(s,"/reset")){v10_reset();v11_reset();timer.armed=0;slot=0;requests=0;executions=0;v10_state(slot);rc=OK;}
    else if(equal(s,"/echo")){echo=!echo;rc=OK;}
    else if((p=after(s,"/use "))){
        if(numbers(&p,v,1)&&!*p&&(unsigned)v[0]<V10_SLOTS){if(slot!=v[0])v11_cancel(slot);slot=v[0];v10_state(slot);rc=OK;}
    }else if((p=after(s,"/trace "))){
        if(numbers(&p,v,1)&&!*p &&(unsigned)v[0]<=1){v11_trace(v[0]);rc=OK;}
    }else if((p=after(s,"/review "))){
        if(numbers(&p,v,1)&&!*p&&(unsigned)v[0]<=1){v11_review(v[0]);rc=OK;}
    }else if(equal(s,"/cancel")||equal(s,"/unknown")){
        v11_cancel(slot);rc=equal(s,"/unknown")?V10_CLARIFY:OK;
        if(rc)vals("ABSTAIN",&rc,1);
    }else if(equal(s,"/confirm"))rc=v11_confirm(slot);
    else if(equal(s,"/rollback"))rc=v11_rollback(slot);
    else if(equal(s,"/revoke"))rc=v11_revoke(slot);
    else if((p=after(s,"/answer "))){
        if(label(p,&status,&value))rc=v11_answer(slot,-1,status,value,0);
    }else if((p=after(s,"/correct "))){
        if(numbers(&p,v,1)&&label(p,&status,&value))rc=v11_answer(slot,v[0],status,value,1);
    }else if((p=after(s,"/constraint "))){
        if(numbers(&p,v,6)&&label(p,&status,&value)){
            struct v11_probe q={v[0],v[1],v[2],v[3],v[4],v[5]};
            rc=v11_constraint(slot,&q,status,value);
        }
    }else if((p=after(s,"/run "))){
        if(numbers(&p,v,2)&&!*p){run(slot,v,1,v[1],0,0);return;}
    }else if((p=after(s,"/fold "))){
        int n=0;while(n<64 && read_int(&p,v+n))n++;
        if(n&&!*p){run(slot,v,n,0,1,0);return;}
    }else if((p=after(s,"/after "))){
        if(numbers(&p,v,3)&&!*p&&v[0]>=1&&v[0]<=60000){
            if(!v11_allowed(slot))rc=HANDLE;
            else{
                timer.slot=slot;timer.version=v10_revision(slot);timer.x=v[1];timer.y=v[2];
                timer.due=ticks()+tsc_ms*v[0];timer.armed=1;
                int a[]={slot,timer.version,v[0]};vals("TIMER",a,3);rc=OK;
            }
        }
    }else if((p=after(s,"/replace "))||s[0]!='/'){
        u64 t=ticks();requests++;rc=v11_start(slot,p?p:s,p!=0);value64("TOTAL",ticks()-t);
    }
    done(rc);
}
void guest_main(void) {
    platform_init();
    say("REFLEX11 READY ");number(tsc_ms);uart_put('\n');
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
