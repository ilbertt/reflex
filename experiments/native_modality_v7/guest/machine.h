typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef signed int i32;
typedef unsigned long long u64;
#define PAGE 4096
#define ALIGN_PAGE __attribute__((aligned(PAGE)))
#define SIZE(a) (sizeof(a) / sizeof((a)[0]))
#define FRAME_MAGIC 0x37584652
enum { OK, MALFORMED, STALE, TYPE, HANDLE, QUOTA };
enum { STEP = 1, DECIDE, ARM, CANCEL, INSPECT, PROBE, HELLO, TIMER_RESULT, OPEN_V7, OBSERVE };
struct frame {
    i32 magic, op, seq, n, a[28];
};
struct user_data {
    i32 fields[11], values[33], results[4];
};
extern struct user_data user_data;
extern u8 code_page[PAGE];
extern volatile u32 last_ring, last_pf, last_fault_address;
extern u32 evaluations, timer_events, idle_count, last_code_size;
void memory_init(void);
void memory_report(i32 *a);
int permission_probes(i32 *a);
void publish_code(const u8 *src, u32 n);
int enter_user(void *start);
void step(struct frame *f);
void decide(i32 *fields, i32 *results);
int revision(void);
int field_count(void);
int result_count(void);
int open_v7(void);
void clear(void *obj, u32 n);
void copy(void *dst, const void *src, u32 n);
void stop(void);
