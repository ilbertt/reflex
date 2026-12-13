#include "notebook.h"
#include "../guidance/policy.h"
static struct {int armed,id,revision,data_revision;u64 due;} cell_timer;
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
    if(rc==0){executions+=n;v12_revalidate();}
    int row[]={rc,s,v10_revision(s),answer,n,fold,v11_forwards()};
    vals(event?"EVENT":"RESULT",row,7);
    if(!event){value64("EXEC",end-t);v10_state(s);done(rc);}
}
static void deliver(void){
    if(cell_timer.armed && ticks()>=cell_timer.due){
        cell_timer.armed=0;
        if(v12_cell_rev(cell_timer.id)!=cell_timer.revision || v12_data_rev(cell_timer.id)!=cell_timer.data_revision){
            int r[]={cell_timer.id,cell_timer.revision,STALE,0,0,0,cell_timer.data_revision,0,v11_forwards()};
            vals("CELL_EVENT",r,9);
        }else v12_eval(cell_timer.id,1);
    }
    if(!timer.armed||ticks()<timer.due)return;
    timer.armed=0;
    if(v10_revision(timer.slot)!=timer.version||!v11_allowed(timer.slot)){
        int row[]={STALE,timer.slot,timer.version,0,0,0,v11_forwards()};vals("EVENT",row,7);
    }else run(timer.slot,&timer.x,1,timer.y,0,1);
}
static void dispatch(char *s){
    const char *p;int v[65],status=0,value=0,rc=MALFORMED;
    int old_slot=slot,old_rev=v10_revision(slot);
    if(v14_loading()&&!after(s,"/block ")&&!equal(s,"/restore"))v14_drop();
    if(equal(s,"/help")){
        say("Slots 0..3. /use slot, enter a request or /replace request, /answer n|overflow, /confirm, /memory, /rollback\n");
        say("/table id type type type (1 signed, 2 hundredths, 3 day, 4 key), /row id x y z, /export id\n");
        say("/import id revision type type type count, /entry id x y z, /commit-table id, /abort-table id\n");
        say("/project id pad xcol ycol, /bind cell pad op gate|-1 y carry, /preview cell, /accept cell result\n");
        say("/eval cell, /cell cell, /onappend cell, /undo-cell cell, /get pad, /save, /inspect, /test\n");
        rc=OK;
    }else if(equal(s,"/save"))rc=v14_save();
    else if((p=after(s,"/load "))){
        if(numbers(&p,v,2)&&!*p)rc=v14_begin(v[0],v[1]);
    }else if((p=after(s,"/block ")))rc=v14_block(p);
    else if(equal(s,"/restore")){
        rc=v14_restore();
        if(!rc){timer.armed=0;cell_timer.armed=0;slot=0;old_slot=-1;}
    }else if((p=after(s,"/table "))){
        if(numbers(&p,v,4)&&!*p)rc=v14_create(v[0],v+1);
    }else if((p=after(s,"/row "))){
        if(numbers(&p,v,4)&&!*p)rc=v14_append(v[0],v+1);
    }else if((p=after(s,"/import "))){
        if(numbers(&p,v,6)&&!*p)rc=v14_import(v[0],v[1],v+2,v[5]);
    }else if((p=after(s,"/entry "))){
        if(numbers(&p,v,4)&&!*p)rc=v14_table_status(t14_push(v[0],v+1));
    }else if((p=after(s,"/commit-table "))){
        if(numbers(&p,v,1)&&!*p)rc=v14_commit(v[0]);
    }else if((p=after(s,"/abort-table "))){
        if(numbers(&p,v,1)&&!*p)rc=v14_table_status(t14_abort(v[0]));
    }else if((p=after(s,"/export "))){
        if(numbers(&p,v,1)&&!*p)rc=v14_export(v[0]);
    }else if(equal(s,"/tables")){
        for(int i=0;i<T14_TABLES;i++)v14_export(i);
        rc=OK;
    }else if((p=after(s,"/project "))){
        if(numbers(&p,v,4)&&!*p)rc=v14_project(v[0],v[1],v[2],v[3]);
    }else if((p=after(s,"/guide "))){
        if(numbers(&p,v,1)&&!*p&&v14_guide(v[0])){vals("GUIDE",v,1);rc=OK;}
    }else if((p=after(s,"/seed "))){
        if(numbers(&p,v,1)&&!*p&&v14_seed(v[0])){vals("SEED",v,1);rc=OK;}
    }else if((p=after(s,"/compact "))){
        if(numbers(&p,v,1)&&!*p)rc=v14_compact(v[0]);
    }else if(equal(s,"/inspect")){
        page_report();v10_pages();v10_storage();v11_storage();for(int i=0;i<V10_SLOTS;i++)v10_state(i);rc=OK;
    }else if(equal(s,"/test")){
        check_protection();v10_workspace_protection();v10_workspace_check();v10_pages();rc=OK;
    }else if(equal(s,"/memory")){v11_memory(slot);v12_metadata(slot);rc=OK;}
    else if(equal(s,"/reset")){v10_reset();v11_reset();v12_reset_notebook();timer.armed=0;cell_timer.armed=0;slot=0;requests=0;executions=0;v10_state(slot);rc=OK;}
    else if(equal(s,"/echo")){echo=!echo;rc=OK;}
    else if((p=after(s,"/use "))){
        if(numbers(&p,v,1)&&!*p&&(unsigned)v[0]<V10_SLOTS){if(slot!=v[0])v11_cancel(slot);slot=v[0];v10_state(slot);rc=OK;}
    }else if((p=after(s,"/records "))){
        if(numbers(&p,v,1)&&!*p)rc=v13_record(v[0],0,0,0);
    }else if((p=after(s,"/append "))){
        if(numbers(&p,v,3)&&!*p)rc=v13_record(v[0],1,v[1],v[2]);
    }else if((p=after(s,"/onappend "))){
        if(numbers(&p,v,1)&&!*p)rc=v13_subscribe(v[0]);
    }else if((p=after(s,"/control "))){
        if(numbers(&p,v,1)&&!*p)rc=v13_control(v[0]);
    }else if((p=after(s,"/synth "))){
        if(numbers(&p,v,1)&&!*p)rc=v13_synth(v[0]);
    }else if((p=after(s,"/limits "))){
        if(numbers(&p,v,2)&&!*p)rc=v13_limits(v[0],v[1]);
    }else if((p=after(s,"/ask "))){
        if(numbers(&p,v,1)&&!*p)rc=v13_ask(v[0]);
    }else if((p=after(s,"/discover "))){
        if(numbers(&p,v,1)&&!*p)rc=v12_discover(v[0]);
    }else if((p=after(s,"/memo "))){
        if(numbers(&p,v,1)&&!*p)rc=v12_set_memo(v[0]);
    }else if((p=after(s,"/put "))){
        int n=0;while(n<65 && read_int(&p,v+n))n++;
        if(n&&!*p)rc=v12_put(v[0],v+1,n-1);
    }else if((p=after(s,"/get "))){
        if(numbers(&p,v,1)&&!*p)rc=v12_get(v[0]);
    }else if((p=after(s,"/bind "))){
        if(numbers(&p,v,6)&&!*p)rc=v12_bind(v[0],v[1],v[2],v[3],v[4],v[5]);
    }else if((p=after(s,"/preview "))){
        if(numbers(&p,v,1)&&!*p)rc=v12_preview(v[0]);
    }else if((p=after(s,"/accept "))){
        if(numbers(&p,v,1)&&label(p,&status,&value))rc=v12_accept(v[0],status,value);
    }else if((p=after(s,"/eval "))){
        if(numbers(&p,v,1)&&!*p)rc=v12_eval(v[0],0);
    }else if((p=after(s,"/undo-cell "))){
        if(numbers(&p,v,1)&&!*p)rc=v12_undo(v[0]);
    }else if((p=after(s,"/cell "))){
        if(numbers(&p,v,1)&&!*p)rc=v12_info(v[0]);
    }else if((p=after(s,"/tick "))){
        if(numbers(&p,v,2)&&!*p&&v[1]>=1&&v[1]<=60000){
            if(v12_cell_rev(v[0])<0)rc=STALE;
            else{
                cell_timer.armed=1;cell_timer.id=v[0];cell_timer.revision=v12_cell_rev(v[0]);
                cell_timer.data_revision=v12_data_rev(v[0]);cell_timer.due=ticks()+tsc_ms*v[1];
                int r[]={v[0],cell_timer.revision,cell_timer.data_revision,v[1]};vals("CELL_TIMER",r,4);rc=OK;
            }
        }
    }else if((p=after(s,"/trace "))){
        if(numbers(&p,v,1)&&!*p &&(unsigned)v[0]<=1){v11_trace(v[0]);rc=OK;}
    }else if((p=after(s,"/review "))){
        if(numbers(&p,v,1)&&!*p&&(unsigned)v[0]<=1){v11_review(v[0]);rc=OK;}
    }else if(equal(s,"/cancel")||equal(s,"/unknown")){
        if(equal(s,"/unknown"))v13_cancel_work();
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
    }else if((p=after(s,"/probe "))){
        if(numbers(&p,v,4)&&!*p){
            int result=0;
            rc=v11_allowed(slot)?v10_trial(slot,v10_revision(slot),v10_current_program(slot),v[0],v[1],v[2],v[3],&result):HANDLE;
            int row[]={slot,v10_revision(slot),v[0],v[1],v[2],v[3],rc,rc?0:result};
            vals("PROBE_RESULT",row,8);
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
    if(old_slot==slot && old_rev!=v10_revision(slot))v12_revalidate();
    done(rc);
}
void guest_main(void) {
    platform_init();
    say("REFLEX14 READY ");number(tsc_ms);uart_put('\n');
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
            if(bad){v14_drop();done(MALFORMED);}else if(len){input[len]=0;dispatch(input);}
            __asm__ volatile("cli":::"memory");
            bad=0;len=0;
        }else if(ch==8||ch==127){if(len&&!bad){len--;if(echo)say("\b \b");}}
        else if(ch>=32&&ch<127&&len<V10_LINE){input[len++]=ch;if(echo)uart_put(ch);}
        else bad=1;
    }
}
