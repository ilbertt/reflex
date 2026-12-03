#include "machine.h"

#define P 1
#define W 2
#define U 4
#define NX (1ull << 63)
static u64 pdpt[4] ALIGN_PAGE, pd[512] ALIGN_PAGE, pt[512] ALIGN_PAGE;
u8 code_page[PAGE] ALIGN_PAGE;
union data_page {
    struct user_data values;
    u8 bytes[PAGE];
};
static union data_page data_storage ALIGN_PAGE;
extern struct user_data user_data __attribute__((alias("data_storage")));
static u8 probe_ro[PAGE] ALIGN_PAGE;
static u8 probe_private[PAGE] ALIGN_PAGE;
extern u8 text_start[], text_end[], ro_start[], ro_end[], user_stack[], image_end[];
volatile u32 last_ring, last_pf, last_fault_address;

void clear(void *ptr, u32 n) {
    u8 *p = ptr;
    while (n--)
        *p++ = 0;
}
void copy(void *dst, const void *src, u32 n) {
    u8 *d = dst;
    const u8 *s = src;
    while (n--)
        *d++ = *s++;
}
static u64 *entry(void *addr) { return &pt[(u32)addr / PAGE]; }
static void map(void *addr, u64 perm) {
    *entry(addr) = (u32)addr | perm;
    __asm__ volatile("invlpg (%0)" ::"r"(addr) : "memory");
}
static u32 cr0(void) {
    u32 x;
    __asm__("mov %%cr0,%0" : "=r"(x));
    return x;
}
static u32 cr4(void) {
    u32 x;
    __asm__("mov %%cr4,%0" : "=r"(x));
    return x;
}
static u32 efer(void) {
    u32 lo, hi;
    __asm__ volatile("rdmsr" : "=a"(lo), "=d"(hi) : "c"(0xc0000080));
    return lo;
}
void memory_init(void) {
    // Map only the linked image. User pages are individually granted at the leaf.
    for (u32 p = (u32)text_start; p < (u32)image_end; p += PAGE) {
        u64 flags = P | W | NX;
        if (p < (u32)text_end)
            flags = P;
        else if (p >= (u32)ro_start && p < (u32)ro_end)
            flags = P | NX;
        pt[p / PAGE] = p | flags;
    }
    *entry(&user_data) = (u32)&user_data | P | W | U | NX;
    *entry(user_stack) = (u32)user_stack | P | W | U | NX;
    *entry(probe_ro) = (u32)probe_ro | P | U | NX;
    *entry(probe_private) = (u32)probe_private | P | W | NX;
    pdpt[0] = (u32)pd | P;
    pd[0] = (u32)pt | P | W | U;
    u32 config = cr4() | 32;
    __asm__ volatile("mov %0,%%cr4" ::"r"(config) : "memory");
    __asm__ volatile("mov %0,%%cr3" ::"r"((u32)pdpt) : "memory");
    __asm__ volatile("wrmsr" ::"c"(0xc0000080), "a"(efer() | 0x800), "d"(0) : "memory");
    config = cr0() | 0x80010000;
    __asm__ volatile("mov %0,%%cr0" ::"r"(config) : "memory");
}

void publish_code(const u8 *src, u32 n) {
    if (n > PAGE)
        stop();
    // Interrupts are masked and no guest thread runs during either transition.
    map(code_page, P | W | NX);
    clear(code_page, PAGE);
    copy(code_page, src, n);
    map(code_page, P | U); // RX, no writable alias
}
static i32 flags(void *addr) {
    u64 v = *entry(addr);
    return (v & 7) | ((v & NX) ? 8 : 0);
}
void memory_report(i32 *a) {
    a[0] = !!(cr0() & (1u << 31));
    a[1] = !!(cr0() & (1u << 16));
    a[2] = !!(cr4() & 32);
    a[3] = !!(efer() & 0x800);
    a[4] = flags(code_page);
    a[5] = flags(&user_data);
    a[6] = flags(text_start);
    a[7] = flags(probe_private);
    a[8] = last_ring;
    a[9] = evaluations;
    a[10] = timer_events;
    a[11] = idle_count;
    a[12] = last_code_size;
    a[13] = (u32)image_end - (u32)text_start;
    a[14] = (u32)text_end - (u32)text_start;
    a[15] = 0;
    for (u32 i = 0; i < 512; i++)
        if ((pt[i] & (P | W | NX)) == (P | W))
            a[15]++;
}
static u8 backup[PAGE];
int permission_probes(i32 *a) {
    // Fixed, built-in conformance checks address dedicated test pages only.
    copy(backup, code_page, PAGE);
    for (u32 i = 0; i < 3; i++) {
        void *target = (i == 0)   ? (void *)probe_ro
                       : (i == 1) ? (void *)probe_private
                                  : (void *)user_stack;
        u8 check[8] = {0xa3, 0, 0, 0, 0, 0xcd, 0x80, 0}; // mov [abs],eax ; int 128
        if (i == 1)
            check[0] = 0xa1;
        u32 addr = (u32)target;
        copy(check + 1, &addr, 4);
        publish_code(check, 7);
        last_pf = 0;
        last_fault_address = 0;
        int denied = enter_user(i == 2 ? target : code_page);
        a[i] = denied && last_fault_address == addr && last_ring == 3 ? (i32)last_pf : -1;
    }
    publish_code(backup, PAGE);
    return 3;
}
