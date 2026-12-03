#include "machine.h"

enum { BEGIN = 1, ADD_NODE, SAVE, BIND, COMMIT, DISCOVER, ABORT };
enum { CONST = 1, FIELD, EQ, LT, LE, AND, OR, NOT, SELECT, SUM };
enum { INT = 1, BOOL };
struct node {
    int op, a, b, c, type;
};
struct program {
    struct node nodes[33];
    int n, ret[4], events;
};
static struct program draft;
static int editing, poisoned, active_events, generation;
static int lifecycle;
int field_count(void) { return lifecycle ? 11 : 9; }
int result_count(void) { return lifecycle ? 4 : 3; }
int open_v7(void) {
    if (generation || editing || lifecycle)
        return STALE;
    lifecycle = 1;
    return OK;
}
static const int arity[] = {0, 1, 1, 2, 2, 2, 2, 2, 1, 3, 2};
static u8 staging[PAGE];
static u32 pos;
u32 last_code_size, evaluations;

static void byte(u8 x) {
    if (pos == PAGE)
        stop();
    staging[pos++] = x;
}
static void word(u32 x) {
    for (int i = 0; i < 4; i++) {
        byte(x & 255);
        x >>= 8;
    }
}
static void load_eax(i32 *address) {
    byte(0xa1);
    word((u32)address);
}
static void store_eax(i32 *address) {
    byte(0xa3);
    word((u32)address);
}
static void compile(void) {
    pos = 0;
    for (int i = 1; i <= draft.n; i++) {
        struct node n = draft.nodes[i];
        if (n.op == CONST) {
            byte(0xb8);
            word(n.a);
        } else if (n.op == FIELD)
            load_eax(&user_data.fields[n.a - 1]);
        else {
            load_eax(&user_data.values[n.a]);
            switch (n.op) {
            case EQ:
            case LT:
            case LE:
                byte(0x3b);
                byte(0x05);
                word((u32)&user_data.values[n.b]);
                byte(0x0f);
                byte(n.op == EQ ? 0x94 : n.op == LT ? 0x9c : 0x9e);
                byte(0xc0);
                byte(0x0f);
                byte(0xb6);
                byte(0xc0);
                break;
            case AND:
            case OR:
                byte(n.op == AND ? 0x23 : 0x0b);
                byte(0x05);
                word((u32)&user_data.values[n.b]);
                break;
            case NOT:
                byte(0x83);
                byte(0xf0);
                byte(1);
                break;
            case SELECT:
                byte(0x85);
                byte(0xc0); // test eax,eax
                load_eax(&user_data.values[n.c]);
                byte(0x0f);
                byte(0x45);
                byte(0x05);
                word((u32)&user_data.values[n.b]);
                break;
            case SUM:
                byte(0x89);
                byte(0xc2); // mov edx,eax
                byte(0xc1);
                byte(0xfa);
                byte(31); // sar edx,31
                byte(0x81);
                byte(0xf2);
                word(0x7fffffff);
                byte(0x03);
                byte(0x05);
                word((u32)&user_data.values[n.b]);
                byte(0x0f);
                byte(0x40);
                byte(0xc2);
                break; // cmovo eax,edx
            default:
                stop();
            }
        }
        store_eax(&user_data.values[i]);
    }
    for (int i = 0; i < result_count(); i++) {
        load_eax(&user_data.values[draft.ret[i]]);
        store_eax(&user_data.results[i]);
    }
    byte(0xcd);
    byte(0x80);
    publish_code(staging, pos);
    last_code_size = pos;
}
static int add_node(int *args, int count) {
    int op = args[0];
    if (op < 1 || op > SUM || count != 1 + arity[op])
        return MALFORMED;
    int a = args[1], b = 0, c = 0, t = INT;
    if (op == CONST) {
        if (a < -65535 || a > 65535)
            return MALFORMED;
    } else if (op == FIELD) {
        if (a < 1 || a > field_count())
            return HANDLE;
    } else {
        for (int i = 1; i < count; i++)
            if (args[i] < 1 || args[i] > draft.n)
                return HANDLE;
        int ta = draft.nodes[a].type;
        int tb = 0;
        if (count > 2) {
            b = args[2];
            tb = draft.nodes[b].type;
        }
        if (op == SELECT) {
            c = args[3];
            if (ta != BOOL || tb != draft.nodes[c].type)
                return TYPE;
            t = tb;
        } else if (op == EQ) {
            if (ta != tb)
                return TYPE;
            t = BOOL;
        } else if (op == LT || op == LE || op == SUM) {
            if (ta != INT || tb != INT)
                return TYPE;
            t = op == SUM ? INT : BOOL;
        } else {
            if (ta != BOOL || (op != NOT && tb != BOOL))
                return TYPE;
            t = BOOL;
        }
    }
    draft.nodes[++draft.n] = (struct node){op, a, b, c, t};
    return OK;
}
static int action(struct frame *f, int *out, int *len) {
    int *a = f->a + 1, n = f->n - 1;
    if (n < 0 || n > 5)
        return MALFORMED;
    switch (f->a[0]) {
    case DISCOVER:
        if (n)
            return MALFORMED;
        static const int payload[] = {1, 0, 2, 2, 0, 3, 2};
        out[1] = 7;
        for (int k = 1; k <= 7; k++) {
            int i = 2 + 3 * (k - 1);
            out[i] = 100 + k;
            out[i + 1] = k;
            out[i + 2] = lifecycle ? k : payload[k - 1];
        }
        out[23] = generation;
        *len = 24;
        return OK;
    case ABORT:
        if (n)
            return MALFORMED;
        editing = 0;
        poisoned = 0;
        return OK;
    case BEGIN:
        if (n != 1 || editing)
            return MALFORMED;
        if (a[0] != generation)
            return STALE;
        clear(&draft, sizeof(draft));
        editing = 1;
        poisoned = 0;
        return OK;
    default:
        if (!editing || poisoned)
            return MALFORMED;
    }
    switch (f->a[0]) {
    case ADD_NODE: {
        if (n < 2 || draft.ret[0])
            return MALFORMED;
        if (draft.n == 32)
            return QUOTA;
        int status = add_node(a, n);
        if (status == OK) {
            out[1] = draft.n;
            out[2] = draft.nodes[draft.n].type;
            *len = 3;
        }
        return status;
    }
    case SAVE:
        if (n != result_count() || draft.ret[0])
            return MALFORMED;
        for (int j = 0; j < n; j++)
            if (a[j] < 1 || a[j] > draft.n)
                return HANDLE;
        for (int j = 0; j < n; j++)
            if (draft.nodes[a[j]].type != ((j & 1) ? INT : BOOL))
                return TYPE;
        copy(draft.ret, a, n * sizeof(int));
        return OK;
    case BIND: {
        if (n != 1 || !draft.ret[0])
            return MALFORMED;
        if (a[0] < 101 || a[0] > 107)
            return HANDLE;
        int mask = 1 << (a[0] - 100);
        if (draft.events & mask)
            return MALFORMED;
        draft.events |= mask;
        return OK;
    }
    case COMMIT:
        if (n || !draft.ret[0] || !draft.events)
            return MALFORMED;
        if (generation == 0x7fffffff)
            return QUOTA;
        compile();
        active_events = draft.events;
        generation++;
        editing = 0;
        return OK;
    default:
        return MALFORMED;
    }
}
void step(struct frame *f) {
    int out[28] = {0}, n = 1;
    out[0] = action(f, out, &n);
    if (out[0] != OK && editing)
        poisoned = 1;
    copy(f->a, out, n * sizeof(int));
    f->n = n;
}
int revision(void) { return generation; }
void decide(i32 *fields, i32 *results) {
    int event = fields[8];
    if (event < 1 || event > 7 || !(active_events & (1 << event))) {
        clear(results, 3 * sizeof(i32));
        if (lifecycle)
            results[3] = -1;
        return;
    }
    copy(user_data.fields, fields, field_count() * sizeof(i32));
    if (enter_user(code_page) != 0)
        stop(); // trusted emitter invariant
    copy(results, user_data.results, result_count() * sizeof(i32));
    evaluations++;
}
