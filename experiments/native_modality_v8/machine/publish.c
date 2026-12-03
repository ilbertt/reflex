#include "neural.h"
#define decide legacy_untimed_decide
#include "../../native_modality_v7/guest/policy.c"
#undef decide

static struct v8_graph committed;
static struct v8_output next;
static int committed_events;
#ifdef V8_MEASURE_COMPILER
unsigned long long compile_ticks;
static unsigned long long compile_clock(void) {
    unsigned lo, hi;
    __asm__ volatile("lfence; rdtsc":"=a"(lo),"=d"(hi)::"memory");
    return ((unsigned long long)hi << 32) | lo;
}
#endif

const struct v8_graph *installed_graph(void) { return &committed; }

static int send_row(const struct v8_packet *row) {
    if (row->n < 1 || row->n > 6) return MALFORMED;
    struct frame f = {.n = row->n};
    copy(f.a, row->a, row->n * sizeof(int));
#ifdef V8_MEASURE_COMPILER
    // COMMIT synchronously lowers the draft SSA, publishes RX, and advances the revision.
    if (row->a[0] == COMMIT) {
        unsigned long long before = compile_clock();
        step(&f);
        compile_ticks = compile_clock() - before;
        return f.a[0];
    }
#endif
    step(&f);
    return f.a[0];
}

static int patch_rows(const struct v8_output *out) {
    if (!revision() || out->n < 3 || out->n > 5) return MALFORMED;
    if (out->packets[0].n != 2 || out->packets[0].a[0] != 8 ||
        out->packets[0].a[1] != revision()) return STALE;
    if (out->packets[out->n-1].n != 1 || out->packets[out->n-1].a[0] != 10)
        return MALFORMED;
    next.n = 0;
    next.packets[next.n++] = (struct v8_packet){2,{BEGIN,revision()}};
    for (int j=0; j<committed.n; j++) {
        struct v8_packet *dst = &next.packets[next.n++];
        dst->n = committed.nodes[j].n + 1;
        dst->a[0] = ADD_NODE;
        copy(dst->a+1,committed.nodes[j].a,committed.nodes[j].n*sizeof(int));
    }
    unsigned seen = 0;
    for (int j=1; j<out->n-1; j++) {
        const struct v8_packet *p=&out->packets[j];
        int h=p->a[1];
        if (p->n!=3 || p->a[0]!=9 || h<1 || h>committed.n ||
            committed.nodes[h-1].a[0]!=CONST || (seen & (1u<<(h-1)))) return HANDLE;
        seen |= 1u<<(h-1);
        next.packets[h].a[2]=p->a[2];
    }
    struct v8_packet save={5,{SAVE}};
    copy(save.a+1,committed.returns,4*sizeof(int));
    next.packets[next.n++]=save;
    for (int k=1; k<=7; k++) if (committed_events&(1<<k))
        next.packets[next.n++]=(struct v8_packet){2,{BIND,100+k}};
    next.packets[next.n++]=(struct v8_packet){1,{COMMIT}};
    return OK;
}

int apply_output(const struct v8_output *out, int edit) {
    if (edit) {
        int status=patch_rows(out);
        if (status) return status;
        out=&next;
    }
    if (out->n<3 || out->n>48 || out->packets[0].a[0]!=BEGIN ||
        out->packets[out->n-1].a[0]!=COMMIT) return MALFORMED;
    for (int i=1;i<out->n-1;i++) {
        int op=out->packets[i].a[0];
        if (op!=ADD_NODE && op!=BIND && op!=SAVE) return MALFORMED;
    }
    for (int i=0;i<out->n;i++) {
        int status=send_row(&out->packets[i]);
        if (status) {
            const struct v8_packet abort={1,{ABORT}};
            send_row(&abort);
            return status;
        }
    }
    committed.n=draft.n;
    committed_events=active_events;
    copy(committed.returns,draft.ret,sizeof(committed.returns));
    for (int i=1;i<=draft.n;i++) {
        struct node n=draft.nodes[i];
        committed.nodes[i-1]=(struct v8_packet){arity[n.op]+1,{n.op,n.a,n.b,n.c}};
    }
    return OK;
}


int guarded_run(void *address);
unsigned execution_refusals;
void decide(i32 *fields, i32 *results) {
    int event=fields[8];
    clear(results,4*sizeof(i32));
    results[3]=-1;
    if(event<1 || event>7 || !(active_events&(1<<event))) return;
    copy(user_data.fields,fields,11*sizeof(i32));
    int status=guarded_run(code_page);
    if(status) {
        execution_refusals++;
        return;
    }
    copy(results,user_data.results,4*sizeof(i32));
    evaluations++;
}
