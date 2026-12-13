/* One bounded forward pass over the guest's numerical SSA. The caller
   validates programs before admission. All indexing is also bounded here. */
#include "operands.h"

struct producer {
    float source[5]; /* X, Y, ACC, LAST, signed immediate */
    int predicate;
    int depth;
    int uses;
};

static float size_code(int x) {
    unsigned magnitude = x < 0 ? 0u - (unsigned)x : (unsigned)x;
    int bits = 0;
    while (magnitude) {
        ++bits;
        magnitude >>= 1;
    }
    return (x < 0 ? -bits : bits) / 32.f;
}

void v14_operands(const struct v10_program *p, const struct v12_family *f,
                  float out[V14_OPERANDS]) {
    for (int j = 0; j < V14_OPERANDS; ++j) out[j] = 0;
    if (!p || p->n < 1 || p->n > V10_ROWS) return;
    struct producer nodes[V10_ROWS] = {0};
    unsigned called = 0;
    for (int i = 0; i < p->n; ++i) {
        const int *row = p->rows[i];
        const int op = row[0], root = i == p->n - 1;
        struct producer *node = &nodes[i];
        if (op < V10_X || op > V10_CALL) return;
        if (op <= V10_IMM) {
            /* Distinguish zero from an absent literal. A leaf result uses port zero. */
            float x = 1.f;
            if (op == V10_IMM)
                x = size_code(row[1]) + (row[1] < 0 ? -0.125f : 0.125f);
            node->source[op - 1] = x;
            if (root) out[14 + op - 1] = x;
            continue;
        }
        out[op - V10_ADD] += 1.f / 8;
        if (root) out[7 + op - V10_ADD] = 1.f;
        if (op == V10_CALL) {
            if ((unsigned)row[1] >= V10_SLOTS) return;
            unsigned bit = 1u << row[1];
            if (!(called & bit)) out[36] += 0.25f;
            called |= bit;
        }
        node->predicate = op == V10_LT || op == V10_EQ;
        const int start = op == V10_CALL ? 2 : 1;
        const int arity = op == V10_SELECT ? 3 : 2;
        for (int port = 0; port < arity; ++port) {
            const int ref = row[start + port];
            if ((unsigned)ref >= (unsigned)i) return;
            struct producer *input = &nodes[ref];
            if (op == V10_SELECT && port == 1) node->predicate = input->predicate;
            if (input->depth >= node->depth) node->depth = input->depth + 1;
            if (++input->uses == 2) out[37] += 1.f / 16;

            /* Ordered path weights propagate state through internal expressions.
               Root arguments have separate vectors, without attenuation. */
            float weight = 0.5f / (float)(1u << port);
            for (int k = 0; k < 5; ++k) {
                node->source[k] += input->source[k] * weight;
                if (root) out[14 + 5 * port + k] = input->source[k];
            }
            /* Predicate producers have a negative code. Pool the typed
               operator pair separately for each consumer port over all rows. */
            float code = p->rows[ref][0] / (input->predicate ? -16.f : 16.f);
            if (root) out[29 + port] = code;
            out[32 + port] += code * ((op - V10_ADD + 1) / 64.f);
        }
    }
    out[35] = nodes[p->n - 1].depth / 16.f;
    out[38] = p->n / 16.f;
    if (f) {
        /* Source/rank are search ancestry, never object handles. The two
           edit coordinates refer to the parents before the transformation. */
        unsigned method = (unsigned)f->method < 12 ? (unsigned)f->method + 1 : 0;
        for (int j = 0; j < 4; ++j) out[39 + j] = (float)((method >> j) & 1);
        out[43] = f->left_source / 16.f;
        out[44] = size_code(f->left_rank);
        out[45] = f->right_source / 16.f;
        out[46] = size_code(f->right_rank);
        out[47] = f->method == 11 ? size_code(f->node) : (f->node + 1.f) / 16.f;
        out[48] = (f->other + 1.f) / 16.f;
    }
}
