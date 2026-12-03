#include "platform.h"

#define PAGE 4096
#define PRESENT 1ULL
#define WRITE 2ULL
#define USER 4ULL
#define NX (1ULL<<63)
#define ALIGNED __attribute__((aligned(PAGE)))

extern u32 boot_magic,boot_info;
extern u64 gdt[];
extern char trap_stack_top[];
extern void return_trap(void),general_trap(void),invalid_trap(void),divide_trap(void),page_trap(void);
extern void fatal_trap(void),clock_irq(void),serial_irq9(void);
extern int enter_user(void *,void *);
static u64 pml4[512] ALIGNED,pdpt[512] ALIGNED,pd[1024] ALIGNED,pt[1024*512] ALIGNED;
static u64 high_pd[512] ALIGNED,high_pt[512] ALIGNED,high_marker[512] ALIGNED;

static u8 backup[PAGE];
u8 code_page[PAGE] ALIGNED;
static u8 predicate_code[PAGE] ALIGNED;
static struct slot predicate_data ALIGNED;
static unsigned predicate_size;
struct slot user_data __attribute__((section(".userstack"),aligned(4096)));
volatile u64 jiffies;
u64 tsc_ms,deadline_tsc,last_address;
u32 last_vector,last_error,last_ring;
volatile u32 rx_begin,rx_end,rx_lost;
u8 rx_bytes[2048];
static u32 generated_bytes,usable_upper_kib;

void *memcpy(void *dst,const void *src,uptr n) {
    u8 *d=dst; const u8 *s=src; for(uptr i=0;i<n;i++) d[i]=s[i]; return dst;
}
void *memmove(void *dst,const void *src,uptr n) {
    u8 *d=dst;const u8 *s=src;
    if((uptr)d>(uptr)s && (uptr)d-(uptr)s<n) {while(n) {--n;d[n]=s[n];}}
    else memcpy(d,s,n);
    return dst;
}
void *memset(void *dst,int v,uptr n) { u8 *d=dst;while(n--) *d++=(u8)v;return dst;}
int memcmp(const void *a,const void *b,uptr n) {
    const u8 *x=a,*y=b;while(n--) {if(*x!=*y)return *x-*y;x++;y++;}return 0;
}
uptr strlen(const char *s) {uptr n=0;while(s[n])n++;return n;}
int equal(const char *a,const char *b) {while(*a&&*a==*b){a++;b++;}return *a==*b;}
static inline void out(u16 p,u8 v) {__asm__ volatile("outb %0,%1"::"a"(v),"Nd"(p));}
static inline u8 in(u16 p) {u8 v;__asm__ volatile("inb %1,%0":"=a"(v):"Nd"(p));return v;}
u64 ticks(void) {u32 a,d;__asm__ volatile("lfence; rdtsc":"=a"(a),"=d"(d)::"memory");return ((u64)d<<32)|a;}
void uart_put(char c) {while(!(in(0x3fd)&32)){} out(0x3f8,(u8)c);}
void say(const char *s) {while(*s)uart_put(*s++);}
static void unsigned_num(u64 v) {
    char t[21]; int i=0; do{t[i++]=(char)('0'+v%10);v/=10;}while(v);while(i)uart_put(t[--i]);
}
void number(long long v) {if(v<0){uart_put('-');unsigned_num(0-(u64)v);}else unsigned_num((u64)v);}
void vals(const char *name,const int *p,int n) {
    say(name);for(int i=0;i<n;i++) {uart_put(' ');number(p[i]);}uart_put('\n');
}
void value64(const char *name,u64 v) {say(name);uart_put(' ');unsigned_num(v);uart_put('\n');}

static void uart_init(void) {
    out(0x3f9,0);out(0x3fb,0x80);out(0x3f8,1);out(0x3f9,0);
    out(0x3fb,3);out(0x3fa,0xc7);out(0x3fc,11);
}
static u64 calibrate(void) {
    u8 port=in(0x61);
    out(0x61,port&~3);out(0x43,0xb0);
    unsigned div=23864;
    out(0x42,(u8)div);out(0x42,(u8)(div>>8));
    u64 t=ticks();out(0x61,(port&~2)|1);
    while(!(in(0x61)&32)) {}
    u64 elapsed=ticks()-t;out(0x61,port);return elapsed/20;
}
static struct __attribute__((packed)) {u16 low,sel;u8 ist,type;u16 mid;u32 high,z;} idt[256];
static struct __attribute__((packed)) {u32 z;u64 rsp[3],z2,ist[7],z3;u16 z4,iomap;} tss;
static void gate(unsigned n,void (*fn)(void),u8 type) {
    uptr a=(uptr)fn;idt[n].low=a;idt[n].sel=8;idt[n].type=type;idt[n].mid=a>>16;idt[n].high=a>>32;
}
static void traps(void) {
    tss.rsp[0]=(uptr)trap_stack_top;tss.iomap=sizeof(tss);
    uptr a=(uptr)&tss;
    gdt[5]=(sizeof(tss)-1) | ((a&0xffffffULL)<<16) | (0x89ULL<<40) | ((a&0xff000000ULL)<<32);
    gdt[6]=a>>32;
    u16 sel=40;__asm__ volatile("ltr %0"::"r"(sel));
    for(unsigned i=0;i<256;i++)gate(i,fatal_trap,0x8e);
    gate(0,divide_trap,0x8e);gate(6,invalid_trap,0x8e);gate(13,general_trap,0x8e);
    gate(14,page_trap,0x8e);gate(0x80,return_trap,0xee);gate(32,clock_irq,0x8e);gate(36,serial_irq9,0x8e);
    struct __attribute__((packed)) {u16 len;uptr ptr;} desc={sizeof(idt)-1,(uptr)idt};
    __asm__ volatile("lidt %0"::"m"(desc));
}
static u64 *entry(const void *p){return &pt[(uptr)p/PAGE];}
static void map(void) {
    for(uptr p=(uptr)text_start;p<(uptr)image_end;p+=PAGE) {
        u64 flags=PRESENT|WRITE|NX;
        if(p<(uptr)text_end) flags=PRESENT;
        else if((p>=(uptr)ro_start&&p<(uptr)ro_end)||(p>=(uptr)weights_start&&p<(uptr)weights_end))
            flags=PRESENT|NX;
        pt[p/PAGE]=p|flags;
    }
    *entry(code_page)=(uptr)code_page|PRESENT|NX;
    *entry(&user_data)=(uptr)&user_data|PRESENT|WRITE|USER|NX;
    *entry(user_stack)=(uptr)user_stack|PRESENT|WRITE|USER|NX;
    pml4[0]=(uptr)pdpt|7;
    pdpt[0]=(uptr)pd|7; pdpt[1]=(uptr)(pd+512)|7;
    for(unsigned i=0;i<((uptr)image_end+0x1fffff)/0x200000;i++)pd[i]=(uptr)(pt+i*512)|7;
    // A read-only supervisor alias above 4 GiB checks effective 64-bit addressing.
    high_marker[0]=0x5239464d4d553634ULL;
    pdpt[4]=(uptr)high_pd|3;high_pd[0]=(uptr)high_pt|3;high_pt[0]=(uptr)high_marker|PRESENT|NX;
    __asm__ volatile("mov %0,%%cr3"::"r"((uptr)pml4):"memory");
}
void platform_init(void) {
    uart_init();
    if(boot_magic!=0x2badb002 || !boot_info) {say("BOOT invalid multiboot information\n");fatal_trap();}
    const u32 *mb=(const u32 *)(uptr)boot_info;
    usable_upper_kib=mb[2];
#ifdef V9_FIRMWARE_LAYOUT
    /* EFI can place ACPI NVS between low RAM extents. A single mem_upper field
       therefore cannot certify a displaced, contiguous half-gigabyte model. */
    if(!(mb[0]&(1u<<6)) || mb[11]>65536 || mb[12]>=0x7fff0000u) {
        say("BOOT missing supported firmware memory map\n");fatal_trap();
    }
    const u8 *record=(const u8 *)(uptr)mb[12];
    unsigned rem=mb[11],cover=0,conflict=0;
    const u64 low=(uptr)text_start,high=(uptr)image_end;
    while(rem>=24){
        u32 size,type;u64 base,len;
        memcpy(&size,record,4);
        if(size<20 || size>rem-4){conflict=1;break;}
        memcpy(&base,record+4,8);memcpy(&len,record+12,8);memcpy(&type,record+20,4);
        if(len && base+len>=base){
            if(type==1 && base<=low && base+len>=high) cover=1;
            if(type!=1 && base<high && base+len>low)conflict=1;
        }
        record+=size+4;rem-=size+4;
    }
    if(!cover||conflict||rem){say("BOOT firmware map cannot cover image safely\n");fatal_trap();}
#else
    if(!(mb[0]&1) || (u64)usable_upper_kib*1024+1048576<(uptr)image_end) {say("BOOT insufficient low RAM\n");fatal_trap();}
#endif
    map();traps();
    tsc_ms=calibrate();if(!tsc_ms){say("BOOT clock failure\n");fatal_trap();}
    out(0x20,0x11);out(0xa0,0x11);out(0x21,0x20);out(0xa1,0x28);
    out(0x21,4);out(0xa1,2);out(0x21,1);out(0xa1,1);
    out(0x21,0xee);out(0xa1,0xff);
    out(0x43,0x34);out(0x40,1193&255);out(0x40,1193>>8);
    out(0x3f9,1);
}
static int perms(const void *a) {u64 flags=*entry(a);return (flags&7)|((flags&NX)?8:0);}
static void set_page(void *page,u64 value) {
    *entry(page)=value;
    __asm__ volatile("invlpg (%0)"::"r"(page):"memory");
}
static int code_perm(u64 flags) {
    if(flags!=(PRESENT|WRITE|NX) && flags!=(PRESENT|USER))return TYPE;
    *entry(code_page)=(uptr)code_page|flags;
    __asm__ volatile("invlpg (%0)"::"r"(code_page):"memory");
    return OK;
}
int seal_code(const u8 *src,unsigned n) {
    if(!n || n>PAGE)return QUOTA;
    code_perm(PRESENT|WRITE|NX);memset(code_page,0,PAGE);memcpy(code_page,src,n);code_perm(PRESENT|USER);
    generated_bytes=n;return 0;
}
int run_code(void) {
    if(!generated_bytes)return HANDLE;
    // Interrupts are restored to the caller's prior state even on a recovered CPL3 fault.
    u64 flags;
    __asm__ volatile("pushfq; pop %0; cli":"=r"(flags)::"memory");
    deadline_tsc=ticks()+tsc_ms*50;
    int status=enter_user(code_page,&user_data);
    if(flags&512)__asm__ volatile("sti":::"memory");
    return status;
}
int seal_predicate(const u8 *bytes,unsigned n) {
    if(!n || n>PAGE)return QUOTA;
    set_page(predicate_code,(uptr)predicate_code|PRESENT|WRITE|NX);
    memset(predicate_code,0,PAGE);memcpy(predicate_code,bytes,n);
    set_page(predicate_code,(uptr)predicate_code|PRESENT|NX);
    predicate_size=n;return 0;
}
int run_predicate(const int f[4],int *answer) {
    if(!predicate_size)return HANDLE;
    u64 flags;
    __asm__ volatile("pushfq; pop %0; cli":"=r"(flags)::"memory");
    memcpy(predicate_data.fields,f,4*sizeof(int));
    u64 code_old=*entry(code_page),data_old=*entry(&user_data);
    set_page(code_page,(uptr)code_page|PRESENT|NX);
    set_page(&user_data,(uptr)&user_data|PRESENT|WRITE|NX);
    set_page(predicate_code,(uptr)predicate_code|PRESENT|USER);
    set_page(&predicate_data,(uptr)&predicate_data|PRESENT|WRITE|NX|USER);
    deadline_tsc=ticks()+tsc_ms*50;
    int status=enter_user(predicate_code,&predicate_data);
    set_page(&predicate_data,(uptr)&predicate_data|PRESENT|WRITE|NX);
    set_page(predicate_code,(uptr)predicate_code|PRESENT|NX);
    set_page(&user_data,data_old);set_page(code_page,code_old);
    if(flags&512)__asm__ volatile("sti":::"memory");
    if(!status)*answer=predicate_data.results[0];
    return status;
}
void reset_predicate(void){predicate_size=0;}
void page_report(void) {
    int wx=0;
    for(uptr p=(uptr)text_start;p<(uptr)image_end;p+=PAGE)
        if((*entry((void*)p)&(WRITE|NX))==WRITE)wx++;
    int info[]={64,perms(weights_start),perms(scratch_start),perms(text_start),perms(code_page),perms(&user_data),
        (int)last_ring,wx,(int)(text_end-text_start),(int)(weights_end-weights_start),(int)(scratch_end-scratch_start),
        (int)(image_end-text_start),(int)generated_bytes,(int)usable_upper_kib,(int)rx_lost,
        *(volatile u64 *)(uptr)0x100000000ULL==0x5239464d4d553634ULL};
    vals("MEMORY",info,sizeof(info)/sizeof(info[0]));
}
void check_protection(void) {
    // Whitelisted diagnostic operations on fixed test addresses. No user-supplied bytes or addresses.
    u8 rw[12]={0x48,0xb8};
    uptr protected_addrs[]={(uptr)weights_start,(uptr)scratch_start,(uptr)text_start,(uptr)idt,(uptr)&predicate_data,(uptr)code_page};
    u64 old=*entry(code_page);unsigned bytes=generated_bytes;memcpy(backup,code_page,PAGE);
    int flags[11]={0};
    for(unsigned i=0;i<6;i++) {
        memcpy(rw+2,&protected_addrs[i],8);
        rw[10]=(i==0||i==5)?0x89:0x8b;rw[11]=0x00;
        seal_code(rw,sizeof(rw));int status=run_code();
        flags[i]=(status==1&&last_ring==3&&last_address==protected_addrs[i])?(int)last_error:-1;
    }
    // NX probe enters only the dedicated user stack test address.
    deadline_tsc=ticks()+50*tsc_ms;
    int nx=enter_user(user_stack,&user_data);
    flags[6]=(nx==1&&last_address==(uptr)user_stack)?(int)last_error:-1;
    flags[7]=code_perm(PRESENT|WRITE|USER);
    const u8 invalid[]={0x0f,0x0b};
    seal_code(invalid,2);flags[8]=run_code()==1?(int)last_vector:-1;
    // Finite diagnostic delay must be interrupted before normal return by IRQ0.
    const u8 finite[]={0xb9,0,0,0,1,0xf3,0x90,0xff,0xc9,0x75,0xfa,0xcd,0x80};
    seal_code(finite,sizeof(finite));flags[9]=run_code();
    code_perm(PRESENT|WRITE|NX);memcpy(code_page,backup,PAGE);*entry(code_page)=old;
    __asm__ volatile("invlpg (%0)"::"r"(code_page):"memory");generated_bytes=bytes;
    flags[10]=perms(code_page);vals("TEST",flags,11);
}
