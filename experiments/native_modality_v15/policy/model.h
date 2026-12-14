#ifndef REFLEX15_MODEL_H
#define REFLEX15_MODEL_H

/* Read-only sparse embedding rows in ascending fingerprint order. */
typedef unsigned long long p15_key;
struct p15_feature { p15_key key; unsigned char axis; short row[8]; };
#include "weights.h"

static int p15_fold(int c) {
    return (c >= 'A' && c <= 'Z') ? c + 32 : c;
}

static int p15_word(int c) {
    return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9');
}

static p15_key p15_mix(p15_key h, int c) {
    return (h ^ (unsigned)c) * 1099511628211ULL;
}

static void p15_add(int hidden[6][8], int mask, p15_key hash, int weight) {
    int count = sizeof(p15_embed)/sizeof(p15_embed[0]);
    int lo = 0, hi = count;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (p15_embed[mid].key < hash) lo = mid + 1;
        else hi = mid;
    }
    for (int i = lo; i < count && p15_embed[i].key == hash; ++i) {
        const struct p15_feature *f = &p15_embed[i];
        if (mask & (1 << f->axis))
            for (int j = 0; j < 8; ++j) hidden[f->axis][j] += weight*f->row[j];
    }
}

/* Truncated ASCII human input only. Output is always numeric. */
static void p15_infer(const char *s, int mask, int logits[6][3]) {
    int hidden[6][8] = {{0}};
    p15_key keys[3] = {0};
    int used = 0;
    for (int i = 0; i < 1024 && s[i];) {
        int c = p15_fold(s[i]);
        int word = p15_word(c);
        if (!word && c != '+' && c != '-' && c != '*') { ++i; continue; }
        if (used < 3) ++used;
        for (int n = used - 1; n > 0; --n) keys[n] = p15_mix(keys[n-1], ' ');
        keys[0] = 14695981039346656037ULL;
        do {
            for (int n = 0; n < used; ++n) keys[n] = p15_mix(keys[n], c);
            ++i;
            if (i == 1024 || !word) break;
            c = p15_fold(s[i]);
        } while (p15_word(c));
        for (int n = 0; n < used; ++n) p15_add(hidden, mask, keys[n], 1+2*n);
    }
    for (int a = 0; a < 6; ++a) if (mask & (1 << a)) {
        for (int i = 0; i < 3; ++i) {
            long long z = 0;
            for (int j = 0; j < 8; ++j) if (hidden[a][j] > 0)
                z += (long long)hidden[a][j]*p15_out[a][i][j];
            /* Exact floor at negative values, independent of signed shift. */
            logits[a][i] = (int)((z - (z < 0 ? 255 : 0)) / 256) + (i == (a == 5) ? 24 : 0);
        }
    }
}

/* No fit, no shared weights. A small fixed word-matching control. */
static int p15_has(const char *s, const char *term) {
    for (int i = 0; i < 1024 && s[i]; ++i) {
        if (i && p15_word(p15_fold(s[i-1]))) continue;
        int j = 0;
        while (term[j] && i+j < 1024 && p15_fold(s[i+j]) == term[j]) ++j;
        if (!term[j] && (i+j == 1024 || !p15_word(p15_fold(s[i+j])))) return 1;
    }
    return 0;
}

static void p15_lexical(const char *s, int logits[6][3]) {
    static const struct { const char *phrase; int axis, label; } cues[] = {
        {"plus",0,0},{"add",0,0},{"sum",0,0},
        {"minus",0,1},{"subtract",0,1},{"difference",0,1},{"less",0,1},{"net",0,1},
        {"times",0,2},{"multiply",0,2},{"product",0,2},{"price",0,2},{"*",0,2},
        {"sum",1,0},{"total",1,0},{"add",1,0},{"negative",1,1},{"deduct",1,1},
        {"debit",1,1},{"subtract each",1,1},{"subtract from",1,1},
        {"reverse",2,1},{"second minus",2,1},{"y minus",2,1},{"b minus",2,1},
        {"first from",2,1},{"x from",2,1},{"a from",2,1},
        {"all",3,0},{"flagged",3,1},{"marked",3,1},{"selected",3,1},{"nonzero",3,1},
        {"active",3,1},{"unflagged",3,2},{"unmarked",3,2},{"zero",3,2},{"inactive",3,2}
    };
    for (int a = 0; a < 4; ++a)
        for (int j = 0; j < 3; ++j) logits[a][j] = j == 0 ? 24 : 0;
    for (unsigned i = 0; i < sizeof(cues)/sizeof(cues[0]); ++i)
        if (p15_has(s, cues[i].phrase)) logits[cues[i].axis][cues[i].label] += 256;
}

static void p15_order(int logits[6][3], int plans[36][5], int scores[36]) {
    int count = 0;
    for (int a = 0; a < 3; ++a)
    for (int b = 0; b < 2; ++b)
    for (int x = 0; x < 2; ++x)
    for (int g = 0; g < 3; ++g) {
        int score = logits[0][a] + logits[1][b] + logits[2][x] + logits[3][g];
        int i = count++;
        while (i > 0 && score > scores[i-1]) {
            scores[i] = scores[i-1];
            for (int j = 0; j < 5; ++j) plans[i][j] = plans[i-1][j];
            --i;
        }
        scores[i] = score;
        plans[i][0] = a; plans[i][1] = b; plans[i][2] = x; plans[i][3] = 1-x; plans[i][4] = g;
    }
}

static void p15_display(int logits[6][3], int *style, int *event) {
    int best = 0;
    for (int j = 1; j < 3; ++j)
        if (logits[4][j] > logits[4][best]) best = j;
    *style = best;
    *event = logits[5][1] > logits[5][0];
}

static inline void p15_rank(const char *request, int neural, int plans[36][5], int scores[36]) {
    int logits[6][3];
    if (neural) p15_infer(request, 15, logits);
    else p15_lexical(request, logits);
    p15_order(logits, plans, scores);
}

static inline void p15_view(const char *request, int *style, int *event) {
    int logits[6][3];
    p15_infer(request, 48, logits);
    p15_display(logits, style, event);
}

static inline void p15_both(const char *request, int plans[36][5], int scores[36],
                            int *style, int *event) {
    int logits[6][3];
    p15_infer(request, 63, logits);
    p15_order(logits, plans, scores);
    p15_display(logits, style, event);
}
#endif
