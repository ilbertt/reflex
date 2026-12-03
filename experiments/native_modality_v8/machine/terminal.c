#include "neural.h"
// Reuse only the UART/PIC/PIT mechanisms and interrupt entries referenced below.
// Unreferenced v7 transport functions are discarded by the linker.
#define main v7_unused_binary_entry
#include "../../native_modality_v7/guest/kernel.c"
#undef main
void page_report(int *);
int conformance(int *);
int apply_output(const struct v8_output *,int);
const struct v8_graph *installed_graph(void);
#ifdef V8_TRANSFORM
#include "trans.h"
#endif
#ifdef V8_QUANTITIES
#include "quantity.h"
static char normalized[V8_INPUT+1];
#endif
static char line[V8_INPUT+1];
static int calls,transform_stage,last_constructor;
static struct v8_output output;
static u64 ticks_per_ms,armed_at;
static int job_pending;
static u64 job_start;
static const int arrival[11]={2,0,2,1,1,0,0,0,1,1,1};

static u64 ticks(void) {
    u32 a,d;
    __asm__ volatile("lfence; rdtsc":"=a"(a),"=d"(d)::"memory");
    return (u64)d<<32|a;
}
static void putc8(char c) {
    while(!(inb(COM1+5)&32)) {}
    outb(COM1,c);
}
static void say(const char *s) { while(*s) putc8(*s++); }
static void decimal(u32 x) {
    char b[11]; int n=0;
    do { b[n++]=(char)('0'+x%10);x/=10; } while(x);
    while(n) putc8(b[--n]);
}
static void integer(int x) { if(x<0) {putc8('-');decimal(-(u32)x);} else decimal((u32)x); }
static void u64word(u64 x) {
    const char digits[]="0123456789abcdef";
    say(" 0x");
    for(int i=60;i>=0;i-=4) putc8(digits[(x>>i)&15]);
}
static void values(const char *name,const int *p,int n) {
    say(name);for(int i=0;i<n;i++) {putc8(' ');integer(p[i]);} putc8('\n');
}
static int equal(const char *a,const char *b) {
    while(*a && *a==*b) {a++;b++;}
    return *a==*b;
}
static const char *after(const char *a,const char *prefix) {
    while(*prefix && *a==*prefix) {a++;prefix++;}
    return *prefix?0:a;
}
static u64 calibrate(void) {
    // PIT channel 2, one 20 ms reference interval; channel 0 remains available for IRQs.
    u8 port=inb(0x61);
    outb(0x61,port&~3);
    outb(0x43,0xb0);
    u32 divisor=23864;
    outb(0x42,divisor&255); outb(0x42,divisor>>8);
    u64 t=ticks(); outb(0x61,(port&~2)|1);
    while(!(inb(0x61)&32)) {}
    u32 elapsed=(u32)(ticks()-t);
    outb(0x61,port);
    return elapsed/20;
}
static void done(int status) {
    int a[]={status,revision(),calls}; values("DONE",a,3);
}
static void emit_timer(void) {
    due=0;
    timer_events++;
    timer_fields[8]=2;
    timer_fields[6]+=timer_duration;
    int d[4];
    u64 before=ticks();
    decide(timer_fields,d);
    u64 ended=ticks();
    if(d[0]) job_pending=0;
    int info[]={revision(),(int)timer_events,timer_fields[6],d[0],d[1],d[2],d[3],calls};
    say("EVENT");
    for(unsigned i=0;i<SIZE(info);i++) {putc8(' ');integer(info[i]);}
    u64word(ended-before);u64word(ended-armed_at);putc8('\n');
}
static void trigger(int retain) {
    int age=0;
    u64 now=ticks();
    if(retain && job_pending) {
        u64 delta=now-job_start;
        while(delta>=ticks_per_ms && age<60000) {delta-=ticks_per_ms;age++;}
    } else {
        job_start=now;
        job_pending=1;
    }
    armed=due=0;outb(0x21,0xef);
    copy(timer_fields,arrival,sizeof(arrival));
    timer_fields[6]=age;
    int d[4]; u64 start=ticks();
    decide(timer_fields,d);
    u64 elapsed=ticks()-start;
    if(d[0]) job_pending=0;
    else if(d[3]>age && d[3]-age<=MAX_TIMER_MS) {
        remaining=timer_duration=d[3]-age;
        armed=1;armed_at=ticks();start_slice();
    }
    values("FIELDS",timer_fields,11);values("ACTION",d,4);
    say("EXEC");u64word(elapsed);putc8('\n');
}
static void inspect(void) {
    int info[15];
    page_report(info);
    values("MEMORY",info,15);
}
static void selftest(void) {
    int checks[12],rev=revision();
    conformance(checks);
    struct frame f={.n=2,.a={1,rev}};
    step(&f);
    for(int i=0;i<33;i++) {
        f.n=3; f.a[0]=2;f.a[1]=1;f.a[2]=0;step(&f);
    }
    checks[6]=f.a[0];
    f.n=1;f.a[0]=5;step(&f);checks[7]=f.a[0];
    f.n=1;f.a[0]=7;step(&f);
    f.n=2;f.a[0]=1;f.a[1]=rev+1;step(&f);checks[8]=f.a[0];
    struct v8_output bad={.n=3,.packets={{2,{8,rev}},{3,{9,33,1}},{1,{10}}}};
    checks[9]=apply_output(&bad,1);
    checks[10]=revision()==rev;checks[11]=(int)overruns;
    values("TEST",checks,12);
}
static void stage(int id) {
    unsigned n=0;
    const float *data=0;
#ifdef V8_TRANSFORM
    if(transform_stage) data=v8_transform_stage(id,&n);
    else
#endif
    data=v8_stage(id,&n);
    say("STAGE ");integer(id);putc8(' ');decimal(data?n:0);
    if(data) for(unsigned i=0;i<n;i++) {
        unsigned bits;
        copy(&bits,data+i,4);putc8(' ');decimal(bits);
    }
    putc8('\n');
}
static void request(char *input) {
    if(equal(input,"/inspect")) {inspect();done(0);return;}
    if(equal(input,"/test")) {selftest();done(0);return;}
    if(equal(input,"/event")) {trigger(0);done(0);return;}
    if(after(input,"/stage ") && input[7]>='0' && input[7]<='4' && !input[8]) {
        stage(input[7]-'0');done(0);return;
    }
    int edit=revision()!=0, preview=0, override=revision(), trans=0;
    const char *prompt=input,*p;
    if((p=after(input,"/new "))) {prompt=p;edit=0;}
    else if((p=after(input,"/preview0 "))) {prompt=p;preview=1;edit=0;override=0;}
    else if((p=after(input,"/preview1 "))) {prompt=p;preview=1;edit=0;override=1;}
    else if((p=after(input,"/peek "))) {prompt=p;preview=1;edit=1;}
#ifdef V8_TRANSFORM
    else if((p=after(input,"/transform "))) {prompt=p;edit=1;trans=1;}
#endif
    else if(input[0]=='/') {done(MALFORMED);return;}
    if(!*prompt) {done(MALFORMED);return;}
    u64 begin=ticks();
#ifdef V8_QUANTITIES
    if(!edit) {
        if(!v8_normalize_quantities(prompt,normalized,sizeof(normalized))) {done(QUOTA);return;}
        prompt=normalized;
    }
#endif
    transform_stage=trans;
    calls++;
    int status;
    output.n=0;
#ifdef V8_TRANSFORM
    if(trans) status=v8_transform(prompt,override,&output);
    else
#endif
    status=v8_infer(prompt,edit,override,installed_graph(),&output);
    u64 predicted=ticks();
    int accepted=0,cost_status=status;
    if(!status && !preview) {
        status=apply_output(&output,edit);
        accepted=status==OK;
    }
    u64 installed=ticks();
    for(int i=0;i<output.n && i<48;i++)
        values("PACKET",output.packets[i].a,output.packets[i].n);
    values("INFERENCE",&cost_status,1);
    say("TIMING");
    for(int i=0;i<3;i++) u64word(trans?0:v8_cycles[i]);
    u64word(installed-predicted);u64word(installed-begin);putc8('\n');
    if(accepted) {
        int keep=edit && job_pending && last_constructor;
        last_constructor=1;
        trigger(keep);
    }
    done(status);
}
void main8(void) {
    interrupts();memory_init();
    ticks_per_ms=calibrate();if(!ticks_per_ms) stop();
    if(open_v7()!=OK) stop();
    say("REFLEX8 READY");u64word(ticks_per_ms);putc8('\n');
    unsigned len=0;int invalid=0,cr=0;
    for(;;) {
        if(due) emit_timer();
        if(input_start==input_end) {
            idle_count++;__asm__ volatile("sti; hlt; cli":::"memory");continue;
        }
        char c=(char)input[(input_start++)%SIZE(input)];
        if(c=='\n' && cr) {cr=0;continue;}
        cr=c=='\r';
        if(c=='\n'||cr) {
            line[len]=0;
            if(invalid) done(MALFORMED);else if(len) request(line);
            len=0;invalid=0;
        } else if((c==8||c==127) && !invalid) {
            if(len) len--;
        } else if(c>=32 && c<127 && len<V8_INPUT) line[len++]=c;
        else invalid=1;
    }
}
