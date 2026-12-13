#include <limits.h>
#include "operands.h"

#define CHECK(x) do { if (!(x)) return __LINE__; } while (0)

static int identical(const float *a, const float *b) {
    for (int i = 0; i < V14_OPERANDS; ++i)
        if (a[i] != b[i]) return 0;
    return 1;
}

int main(void) {
    float guard[V14_OPERANDS + 2], *a = guard + 1, b[V14_OPERANDS];
    for (int i = 0; i < V14_OPERANDS + 2; ++i) guard[i] = -999;
    struct v10_program p = {3, {{V10_X}, {V10_LAST}, {V10_SUB,0,1}}};
    v14_operands(&p, 0, a);
    CHECK(guard[0] == -999 && guard[V14_OPERANDS + 1] == -999);
    for (int j = 0; j < V14_OPERANDS; ++j) CHECK(a[j] != -999);
    CHECK(a[14] == 1 && a[22] == 1 && a[17] == 0 && a[19] == 0);
    p.rows[2][1] = 1;
    p.rows[2][2] = 0;
    v14_operands(&p, 0, b);
    CHECK(b[17] == 1 && b[19] == 1 && !identical(a, b));

    /* Same root opcode, input multiset and two-level shape, opposite inner edges. */
    p = (struct v10_program){5, {{V10_X}, {V10_ACC}, {V10_SUB,0,1}, {V10_Y}, {V10_MUL,2,3}}};
    v14_operands(&p, 0, a);
    p.rows[2][1] = 1;
    p.rows[2][2] = 0;
    v14_operands(&p, 0, b);
    CHECK(a[14] == 0.5f && b[14] == 0.25f && b[16] == 0.5f);
    CHECK(a[35] == 2.f/16 && a[37] == 0);
    p.rows[4][2] = 1;
    v14_operands(&p, 0, b);
    CHECK(b[37] == 1.f/16);

    p = (struct v10_program){4, {{V10_X}, {V10_Y}, {V10_LT,0,1}, {V10_SELECT,2,0,1}}};
    v14_operands(&p, 0, a);
    CHECK(a[29] < 0 && a[30] > 0 && a[31] > 0 && a[19] == 1 && a[25] == 1);
    p.rows[3][2] = 1;
    p.rows[3][3] = 0;
    v14_operands(&p, 0, b);
    CHECK(b[20] == 1 && b[24] == 1);

    p = (struct v10_program){5, {{V10_X}, {V10_Y}, {V10_CALL,0,0,1},
                                 {V10_CALL,1,1,0}, {V10_ADD,2,3}}};
    v14_operands(&p, 0, a);
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            p.rows[2][1] = i;
            p.rows[3][1] = j;
            v14_operands(&p, 0, b);
            CHECK(identical(a, b) == (i != j));
            CHECK(b[36] == (i == j ? 0.25f : 0.5f));
        }
    }

    p = (struct v10_program){3, {{V10_IMM,INT_MIN}, {V10_IMM,INT_MAX}, {V10_ADD,0,1}}};
    v14_operands(&p, 0, a);
    CHECK(a[18] == -1.125f && a[23] == 35.f/32);
    struct v12_family f = {7, 9, 44, 2, 4, 2, 0};
    v14_operands(&p, &f, b);
    CHECK(!identical(a, b) && b[42] == 1 && b[43] == 9.f/16 && b[44] == 6.f/32);
    CHECK(b[45] == 2.f/16 && b[46] == 3.f/32 && b[47] == 3.f/16 && b[48] == 1.f/16);
    return 0;
}
