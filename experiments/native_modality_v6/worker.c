/* Trusted standalone interpreter for bounded byte-buffer instructions. All input is data. */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <signal.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>
#if defined(__linux__)
#include <stddef.h>
#include <linux/audit.h>
#include <linux/filter.h>
#include <linux/seccomp.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#elif defined(__APPLE__)
#include <sandbox.h>
extern const char kSBXProfilePureComputation[];
#endif

enum { MAX_BYTES = 1048576, MAX_OPS = 16, MAX_ROUNDS = 65536 };
enum { INVALID = 31, FUEL = 32, OUTPUT = 33, ISOLATION = 34, IO = 35 };
enum { SAMPLE = 1, XOR = 2, FNV64 = 3, AFFINE = 4 };
static uint8_t bytes[MAX_BYTES];
static uint32_t ops[MAX_OPS][4];

static void read_all(void *data, size_t n) {
    char *p = data;
    while (n) {
        ssize_t got = read(0, p, n);
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) _exit(INVALID);
        p += got; n -= (size_t)got;
    }
}
static void write_all(const void *data, size_t n) {
    const char *p = data;
    while (n) {
        ssize_t done = write(1, p, n);
        if (done < 0 && errno == EINTR) continue;
        if (done <= 0) _exit(IO);
        p += done; n -= (size_t)done;
    }
}
static void limit(int kind, rlim_t maximum) {
    struct rlimit existing;
    if (getrlimit(kind,&existing) != 0) _exit(ISOLATION);
    if (existing.rlim_max < maximum) maximum = existing.rlim_max;
    struct rlimit r = { maximum, maximum };
    if (setrlimit(kind, &r) != 0) _exit(ISOLATION);
}
static uint64_t micros(struct timeval t) {
    return (uint64_t)t.tv_sec*1000000+(uint64_t)t.tv_usec;
}
static uint64_t now_ns(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t)) _exit(IO);
    return (uint64_t)t.tv_sec*1000000000+t.tv_nsec;
}
static void protect(int stats_fd) {
#if defined(__linux__)
#if defined(__x86_64__)
#define HOST_ARCH AUDIT_ARCH_X86_64
#elif defined(__aarch64__)
#define HOST_ARCH AUDIT_ARCH_AARCH64
#else
#error unsupported CPU
#endif
#define ALLOW_NR(n) BPF_JUMP(BPF_JMP|BPF_JEQ|BPF_K,(n),0,1),BPF_STMT(BPF_RET|BPF_K,SECCOMP_RET_ALLOW)
    /* Input has already been read. Only inherited descriptors and accounting remain. */
    struct sock_filter allow[] = {
        BPF_STMT(BPF_LD|BPF_W|BPF_ABS,offsetof(struct seccomp_data,arch)),
        BPF_JUMP(BPF_JMP|BPF_JEQ|BPF_K,HOST_ARCH,1,0),
        BPF_STMT(BPF_RET|BPF_K,SECCOMP_RET_KILL_PROCESS),
        BPF_STMT(BPF_LD|BPF_W|BPF_ABS,offsetof(struct seccomp_data,nr)),
        /* The only permitted read is the already-open self-accounting descriptor. */
        BPF_JUMP(BPF_JMP|BPF_JEQ|BPF_K,SYS_read,0,4),
        BPF_STMT(BPF_LD|BPF_W|BPF_ABS,offsetof(struct seccomp_data,args[0])),
        BPF_JUMP(BPF_JMP|BPF_JEQ|BPF_K,(uint32_t)stats_fd,0,1),
        BPF_STMT(BPF_RET|BPF_K,SECCOMP_RET_ALLOW),
        BPF_STMT(BPF_RET|BPF_K,SECCOMP_RET_KILL_PROCESS),
        ALLOW_NR(SYS_write), ALLOW_NR(SYS_getrusage), ALLOW_NR(SYS_clock_gettime),
        ALLOW_NR(SYS_rt_sigreturn), ALLOW_NR(SYS_exit), ALLOW_NR(SYS_exit_group),
        BPF_STMT(BPF_RET|BPF_K,SECCOMP_RET_KILL_PROCESS)
    };
    struct sock_fprog f = { (unsigned short)(sizeof allow / sizeof *allow), allow };
    if (prctl(PR_SET_NO_NEW_PRIVS,1,0,0,0) || prctl(PR_SET_SECCOMP,SECCOMP_MODE_FILTER,&f)) _exit(ISOLATION);
#elif defined(__APPLE__)
    (void)stats_fd;
    /* Fixed Apple sandbox profile. Output goes to the preopened anonymous descriptor. */
    if (sandbox_init(kSBXProfilePureComputation,SANDBOX_NAMED,NULL) != 0) _exit(ISOLATION);
#else
#error unsupported OS
#endif
}

int main(void) {
#if defined(__linux__)
    /* If the owner exits abruptly, even a stopped worker must release its resources. */
    if (prctl(PR_SET_PDEATHSIG,SIGKILL,0,0,0) || getppid()==1) _exit(ISOLATION);
#endif
    uint32_t h[8];
    read_all(h,sizeof h);
    uint32_t count=h[1], n=h[2], cpu=h[3], wall=h[4], mem=h[5], capacity=h[6];
    if (h[0]!=0x36574652 || count<1 || count>MAX_OPS || n>MAX_BYTES ||
        cpu<1 || cpu>10000 || wall<1 || wall>60000 || mem<1048576 ||
        mem>536870912 || capacity>MAX_BYTES || h[7]!=0) _exit(INVALID);
    limit(RLIMIT_CORE,0);
    limit(RLIMIT_CPU,(cpu+999)/1000+1);
    limit(RLIMIT_FSIZE,(rlim_t)capacity+48);
#if defined(__linux__)
    limit(RLIMIT_AS,mem);
#else
    /* Darwin rejects a process data cap here. Static guest storage and the parent RSS watchdog apply. */
#endif
    read_all(ops,(size_t)count*sizeof ops[0]);
    read_all(bytes,n);
    uint32_t uid=(uint32_t)geteuid();
    if (uid==0 || getuid()==0) _exit(ISOLATION);
    struct itimerval timer = { {0,0}, {cpu/1000,(cpu%1000)*1000} };
    if (setitimer(ITIMER_PROF,&timer,NULL)) _exit(ISOLATION);
    timer.it_value.tv_sec=wall/1000; timer.it_value.tv_usec=(wall%1000)*1000;
    if (setitimer(ITIMER_REAL,&timer,NULL)) _exit(ISOLATION);
    uint64_t start=now_ns();
    int stats_fd=-1;
#if defined(__linux__)
    stats_fd=open("/proc/self/status",O_RDONLY|O_CLOEXEC);
    if (stats_fd<0) _exit(IO);
#endif
    protect(stats_fd);
    uint64_t work=0;
    for (uint32_t pc=0; pc<count; pc++) {
        uint32_t *ins=ops[pc], code=ins[0], a=ins[1], b=ins[2], c=ins[3];
        work+=(uint64_t)n*(code==FNV64 ? a:1);
        if (work>268435456) _exit(FUEL);
        if (code==SAMPLE) {
            if (!a || !b || !c || (uint64_t)a*b!=n || c>MAX_BYTES) _exit(INVALID);
            uint32_t j=0;
            for (uint32_t y=0;y<b;y+=c)
                for (uint32_t x=0;x<a;x+=c) bytes[j++]=bytes[y*a+x];
            n=j;
        } else if (code==XOR || code==AFFINE) {
            if (a>255 || b>255 || c || (code==XOR && b)) _exit(INVALID);
            for (uint32_t j=0;j<n;j++)
                bytes[j]=(uint8_t)(code==XOR ? bytes[j]^a : bytes[j]*a+b);
        } else if (code==FNV64) {
            if (!a || a>MAX_ROUNDS || b || c) _exit(INVALID);
            uint64_t value=UINT64_C(14695981039346656037);
            for (uint32_t round=0;round<a;round++)
                for (uint32_t j=0;j<n;j++) value=(value^bytes[j])*UINT64_C(1099511628211);
            /* Protocol is little-endian on both supported target architectures. */
            memcpy(bytes,&value,sizeof value); n=sizeof value;
        } else _exit(INVALID);
    }
    if (n>capacity) _exit(OUTPUT);
    struct rusage usage;
    if (getrusage(RUSAGE_SELF,&usage)) _exit(IO);
    uint32_t meta[4]={0x36524f57,n,uid,1};
    uint64_t times[4]={1000*(micros(usage.ru_utime)+micros(usage.ru_stime)),(uint64_t)usage.ru_maxrss,now_ns()-start,(uint64_t)usage.ru_maxrss};
#ifdef __linux__
    times[1]*=1024;
    /* getrusage.ru_maxrss is a process-lifetime value. VmHWM belongs to this
       particular exec image (and excludes the launcher's fork-before-exec mm). */
    char info[8192];
    ssize_t nread=read(stats_fd,info,sizeof info-1);
    if (nread<=0) _exit(IO);
    info[nread]='\0';
    char *val=strstr(info,"\nVmHWM:");
    if (val==NULL) _exit(IO);
    val+=7;
    while (*val==' ' || *val=='\t') val++;
    uint64_t kib=0;
    while (*val>='0' && *val<='9') kib=kib*10+(unsigned)(*val++-'0');
    times[3]=kib*1024;
#endif
    write_all(meta,sizeof meta);write_all(times,sizeof times);write_all(bytes,n);
    _exit(0);
}
