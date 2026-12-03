#ifndef REFLEX9_PLATFORM_H
#define REFLEX9_PLATFORM_H
typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;
typedef unsigned long uptr;
_Static_assert(sizeof(void *)==8, "long-mode payload required");
enum { OK=0, MALFORMED=1, STALE=2, TYPE=3, HANDLE=4, QUOTA=5 };
extern char text_start[],text_end[],ro_start[],ro_end[],weights_start[],weights_end[];
extern char scratch_start[],scratch_end[],image_end[],user_stack[],user_stack_top[];
extern u8 code_page[4096];
extern volatile u64 jiffies;
extern u64 tsc_ms;
extern unsigned last_ring;
extern volatile unsigned rx_begin,rx_end,rx_lost;
extern unsigned char rx_bytes[2048];
void say(const char *);
void number(long long);
void vals(const char *,const int *,int);
void value64(const char *,u64);
void *memcpy(void *,const void *,uptr);
void *memmove(void *,const void *,uptr);
void *memset(void *,int,uptr);
int memcmp(const void *,const void *,uptr);
uptr strlen(const char *);
int equal(const char *,const char *);
u64 ticks(void);
void platform_init(void);
void page_report(void);
int seal_code(const u8 *,unsigned);
int run_code(void);
void check_protection(void);
void uart_put(char);
struct slot {int fields[16],values[64],results[8];};
extern struct slot user_data;
#endif
