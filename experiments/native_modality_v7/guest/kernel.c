#include "machine.h"

#define COM1 0x3f8
#define MAX_TIMER_MS 60000
static inline void outb(u16 port, u8 byte) {
    __asm__ volatile("outb %0,%1" ::"a"(byte), "Nd"(port));
}
static inline u8 inb(u16 port) {
    u8 b;
    __asm__ volatile("inb %1,%0" : "=a"(b) : "Nd"(port));
    return b;
}
void stop(void) {
    for (;;)
        __asm__ volatile("cli; hlt");
}
static void transmit(const struct frame *f) {
    const u8 *p = (const u8 *)f;
    for (u32 i = 0; i < sizeof(*f); i++) {
        while (!(inb(COM1 + 5) & 32)) {
        }
        outb(COM1, p[i]);
    }
}
static u8 input[512];
static volatile u32 input_start, input_end, overruns;
void serial_irq(void) {
    while (inb(COM1 + 5) & 1) {
        u8 b = inb(COM1);
        if (input_end - input_start < SIZE(input))
            input[(input_end++) % SIZE(input)] = b;
        else
            overruns++;
    }
    outb(0x20, 0x20);
}
extern void fatal(void), denied(void), completed(void), timer_interrupt(void),
    serial_interrupt(void);
extern u64 gdt[];
extern u8 trap_stack_top[];
struct gate {
    u16 low, cs;
    u8 zero, attr;
    u16 high;
} __attribute__((packed));
static struct gate idt[256];
struct idtr {
    u16 len;
    u32 base;
} __attribute__((packed));
static u32 tss[26];
static void gate(int index, void (*fn)(void), u8 attr) {
    u32 address = (u32)fn;
    idt[index] = (struct gate){address, 8, 0, attr, address >> 16};
}
static void interrupts(void) {
    for (int i = 0; i < 256; i++)
        gate(i, fatal, 0x8e);
    gate(14, denied, 0x8e);
    gate(32, timer_interrupt, 0x8e);
    gate(36, serial_interrupt, 0x8e);
    gate(128, completed, 0xee);
    struct idtr descriptor = {sizeof(idt) - 1, (u32)idt};
    __asm__ volatile("lidt %0" ::"m"(descriptor));
    tss[1] = (u32)trap_stack_top;
    tss[2] = 16;
    tss[25] = sizeof(tss) << 16;
    u32 address = (u32)tss;
    gdt[5] = (sizeof(tss) - 1) | ((u64)(address & 0xffffff) << 16) | (0x89ull << 40) |
             ((u64)(address >> 24) << 56);
    __asm__ volatile("ltr %0" ::"r"((u16)40));
    // Remap the legacy programmable interrupt controller. Enable UART receive only.
    outb(0x20, 0x11);
    outb(0xa0, 0x11);
    outb(0x21, 32);
    outb(0xa1, 40);
    outb(0x21, 4);
    outb(0xa1, 2);
    outb(0x21, 1);
    outb(0xa1, 1);
    outb(0x21, 0xef);
    outb(0xa1, 0xff);
    outb(COM1 + 1, 0);
    outb(COM1 + 3, 0x80);
    outb(COM1, 1);
    outb(COM1 + 1, 0);
    outb(COM1 + 3, 3);
    outb(COM1 + 2, 7);
    outb(COM1 + 4, 0xb);
    outb(COM1 + 1, 1);
}
static volatile int armed, due;
static u32 remaining;
static i32 timer_fields[11], timer_seq, timer_duration;
u32 timer_events, idle_count;

static void start_slice(void) {
    u32 slice = remaining > 50 ? 50 : remaining;
    remaining -= slice;
    u32 ticks = (slice * 1193182 + 999) / 1000;
    outb(0x43, 0x30);
    outb(0x40, ticks & 255);
    outb(0x40, ticks >> 8);
    outb(0x21, 0xee);
}
void timer_irq(void) {
    // Latch channel 0 status. Ignore an already-pending IRQ from an older arm.
    outb(0x43, 0xe2);
    u8 status = inb(0x40);
    if (armed && (status & 0x80)) {
        if (remaining)
            start_slice();
        else {
            armed = 0;
            due = 1;
            outb(0x21, 0xef);
        }
    }
    outb(0x20, 0x20);
}
static void signal_due(void) {
    due = 0;
    struct frame f = {FRAME_MAGIC, TIMER_RESULT, timer_seq, 7, {0}};
    timer_fields[8] =
        2; // The source is hardware; callers cannot substitute a different event kind.
    f.a[0] = ++timer_events;
    f.a[1] = timer_duration;
    f.a[2] = revision();
    if (result_count() == 4) {
        timer_fields[6] +=
            timer_duration; // Checked age + delay equals the generated absolute wake age.
        decide(timer_fields, f.a + 3);
        f.a[7] = timer_fields[6];
        f.a[8] = idle_count;
        f.n = 9;
    } else {
        decide(timer_fields, f.a + 3);
        f.a[6] = idle_count;
    }
    transmit(&f);
}
static void handle(struct frame *f) {
    int n = f->n;
    if (f->magic != FRAME_MAGIC || n < 0 || n > 28) {
        f->magic = FRAME_MAGIC;
        goto malformed;
    }
    switch (f->op) {
    case STEP:
        step(f);
        break;
    case DECIDE:
        if (n != field_count())
            goto malformed;
        decide(f->a, f->a + 1);
        f->a[0] = OK;
        f->n = 1 + result_count();
        break;
    case ARM:
        if (result_count() != 3 || n != 10 || f->a[0] < 1 || f->a[0] > MAX_TIMER_MS)
            goto malformed;
        if (armed || due) {
            f->n = 1;
            f->a[0] = STALE;
            break;
        }
        timer_duration = remaining = f->a[0];
        timer_seq = f->seq;
        copy(timer_fields, f->a + 1, 9 * sizeof(i32));
        armed = 1;
        start_slice();
        f->n = 1;
        f->a[0] = OK;
        break;
    case OPEN_V7:
        if (n)
            goto malformed;
        f->n = 1;
        f->a[0] = (armed || due) ? STALE : open_v7();
        break;
    case OBSERVE: {
        if (n != 11 || result_count() != 4 || f->a[6] < 0)
            goto malformed;
        i32 result[4];
        decide(f->a, result);
        i32 age = f->a[6], wake = result[3], handle = 0;
        if (!result[0] && wake != -1) {
            if (wake <= age || wake - age > MAX_TIMER_MS) {
                f->n = 1;
                f->a[0] = QUOTA;
                break;
            }
            if (armed || due) {
                f->n = 1;
                f->a[0] = STALE;
                break;
            }
            timer_duration = remaining = wake - age;
            timer_seq = handle = f->seq;
            copy(timer_fields, f->a, sizeof(timer_fields));
            armed = 1;
            start_slice();
        }
        f->a[0] = OK;
        copy(f->a + 1, result, sizeof(result));
        f->a[5] = handle;
        f->n = 6;
        break;
    }
    case CANCEL:
        if (n != 1)
            goto malformed;
        f->n = 1;
        if (!armed || f->a[0] != timer_seq) {
            f->a[0] = STALE;
            break;
        }
        armed = 0;
        outb(0x21, 0xef);
        f->a[0] = OK;
        break;
    case INSPECT:
        if (n)
            goto malformed;
        memory_report(f->a);
        f->n = 17;
        f->a[16] = overruns;
        break;
    case PROBE:
        if (n)
            goto malformed;
        f->n = permission_probes(f->a);
        break;
    default:
        goto malformed;
    }
    return;
malformed:
    f->a[0] = MALFORMED;
    f->n = 1;
}
void main(void) {
    interrupts();
    memory_init();
    const struct frame hello = {FRAME_MAGIC, HELLO, 0, 2, {1, 32}};
    transmit(&hello);
    struct frame request;
    u32 used = 0;
    for (;;) {
        if (due)
            signal_due();
        if (input_start != input_end) {
            ((u8 *)&request)[used++] = input[(input_start++) % SIZE(input)];
            if (used == sizeof(request)) {
                handle(&request);
                for (int i = request.n; i < 28; i++)
                    request.a[i] = 0;
                transmit(&request);
                used = 0;
            }
        } else {
            idle_count++;
            __asm__ volatile("sti; hlt; cli" ::: "memory");
        }
    }
}
