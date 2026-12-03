#include "service.h"

#define P 1
#define W 2
#define U 4
#define NX (1ull<<63)
#define TABLES 128
static u64 pdpt[4] ALIGN_PAGE, pd[512] ALIGN_PAGE, pt[512*TABLES] ALIGN_PAGE;
u8 code_page[PAGE] ALIGN_PAGE;
union data_page { struct user_data values; u8 bytes[PAGE]; };
static union data_page data_storage ALIGN_PAGE;
extern struct user_data user_data __attribute__((alias("data_storage")));
extern u8 text_start[],text_end[],ro_start[],ro_end[];
extern u8 weights_start[],weights_end[],scratch_start[],scratch_end[];
extern u8 image_end[],user_stack[];
static u8 backup[PAGE];
volatile u32 last_ring,last_pf,last_fault_address,last_fault_vector;

void copy(void *dst,const void *src,u32 n) { u8 *d=dst; const u8 *s=src; while(n--) *d++=*s++; }
void clear(void *dst,u32 n) { u8 *d=dst; while(n--) *d++=0; }
void *memcpy(void *dst,const void *src,u32 n) { copy(dst,src,n); return dst; }
void *memset(void *dst,int value,u32 n) { u8 *d=dst; while(n--) *d++=(u8)value; return dst; }

static u64 *entry(const void *p) { return &pt[(u32)p/PAGE]; }

void memory_init(void) {
    for(u32 p=(u32)text_start;p<(u32)image_end;p+=PAGE) {
        u64 flags=P|W|NX;
        if(p<(u32)text_end) flags=P;
        else if((p>=(u32)ro_start && p<(u32)ro_end) ||
                (p>=(u32)weights_start && p<(u32)weights_end)) flags=P|NX;
        pt[p/PAGE]=p|flags;
    }
    *entry(&user_data)=(u32)&user_data|P|W|U|NX;
    *entry(user_stack)=(u32)user_stack|P|W|U|NX;
    *entry(code_page)=(u32)code_page|P|NX;
    pdpt[0]=(u32)pd|P;
    for(u32 i=0;i<((u32)image_end+0x1fffff)/0x200000;i++)
        pd[i]=(u32)&pt[512*i]|P|W|U;
    u32 x,lo,hi;
    __asm__ volatile("mov %%cr4,%0":"=r"(x));
    x|=32;
    __asm__ volatile("mov %0,%%cr4"::"r"(x):"memory");
    __asm__ volatile("mov %0,%%cr3"::"r"((u32)pdpt):"memory");
    __asm__ volatile("rdmsr":"=a"(lo),"=d"(hi):"c"(0xc0000080));
    __asm__ volatile("wrmsr"::"c"(0xc0000080),"a"(lo|0x800),"d"(hi):"memory");
    __asm__ volatile("mov %%cr0,%0":"=r"(x));
    x|=0x80010000;
    __asm__ volatile("mov %0,%%cr0"::"r"(x):"memory");
}

static int code_permissions(u64 flags) {
    if(flags!=(P|W|NX) && flags!=(P|U)) return TYPE;
    *entry(code_page)=(u32)code_page|flags;
    __asm__ volatile("invlpg (%0)"::"r"(code_page):"memory");
    return OK;
}
void publish_code(const u8 *src,u32 n) {
    if(n>PAGE) stop();
    code_permissions(P|W|NX);
    clear(code_page,PAGE);
    copy(code_page,src,n);
    code_permissions(P|U);
}
static int flags(const void *addr) {
    u64 v=*entry(addr);
    return (v&7) | ((v&NX)?8:0);
}
void page_report(int *v) {
    v[0]=flags(weights_start); v[1]=flags(scratch_start); v[2]=flags(text_start);
    v[3]=flags(code_page); v[4]=flags(&user_data); v[5]=last_ring;
    v[6]=0;
    for(u32 i=0;i<(u32)image_end/PAGE;i++)
        if((pt[i]&(P|W|NX))==(P|W)) v[6]++;
    v[7]=text_end-text_start; v[8]=weights_end-weights_start;
    v[9]=scratch_end-scratch_start; v[10]=image_end-text_start; v[11]=last_code_size;
    v[12]=evaluations; v[13]=timer_events; v[14]=idle_count;
}
// Built-in, fixed access checks. No supplied address, instruction or test data reaches the probe.
extern int guarded_run(void *);
extern u8 time_fixture[],time_fixture_end[];
int conformance(int *out) {
    u64 prior=*entry(code_page);
    copy(backup,code_page,PAGE);
    const u8 *targets[]={weights_start,scratch_start,text_start,user_stack,code_page};
    for(int i=0;i<5;i++) {
        const u8 *target=targets[i];
        u8 check[7]={0xa3,0,0,0,0,0xcd,0x80};
        if(i==1||i==2) check[0]=0xa1;
        u32 address=(u32)target;
        copy(check+1,&address,4);
        publish_code(check,sizeof(check));
        last_pf=last_fault_address=0;
        int denied=guarded_run(i==3?(void *)target:(void *)code_page);
        out[i]=(denied && last_fault_address==address && last_ring==3)?(int)last_pf:-1;
    }
    publish_code(time_fixture,time_fixture_end-time_fixture);
    out[6]=guarded_run(code_page);
    const u8 fault_fixture[]={0x0f,0x0b}; // UD2, fixed diagnostic only
    publish_code(fault_fixture,sizeof(fault_fixture));
    out[13]=guarded_run(code_page);
    out[14]=last_fault_vector;
    publish_code(backup,PAGE);
    *entry(code_page)=prior;
    __asm__ volatile("invlpg (%0)"::"r"(code_page):"memory");
    out[5]=code_permissions(P|W|U);
    return 15;
}
