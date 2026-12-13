#include "table.h"

static struct t14_table image[T14_TABLES];

static void zero_image(void)
{
    int i;
    int r;
    int f;

    for (i = 0; i < T14_TABLES; i++) {
        image[i].version = 0;
        image[i].count = 0;
        for (f = 0; f < 3; f++) {
            image[i].types[f] = 0;
        }
        for (r = 0; r < T14_ROWS; r++) {
            image[i].rows[r].field[0] = 0;
            image[i].rows[r].field[1] = 0;
            image[i].rows[r].field[2] = 0;
        }
    }
}

static int row_is(const struct t14_row *row, int a, int b, int c)
{
    return row->field[0] == a && row->field[1] == b && row->field[2] == c;
}

static int tail_clear(const struct t14_table *t)
{
    int i;

    for (i = t->count; i < T14_ROWS; i++) {
        if (t->rows[i].field[0] != 0 || t->rows[i].field[1] != 0 ||
            t->rows[i].field[2] != 0) {
            return 0;
        }
    }
    return 1;
}

static int test_basic(void)
{
    const struct t14_table *p;
    int types[3];
    int bad[3];
    int row[3];

    t14_reset();
    if (t14_get(-1) != 0 || t14_get(4) != 0 || t14_get(0) != 0) {
        return 1;
    }
    row[0] = 0;
    row[1] = 0;
    row[2] = 0;
    if (t14_append(0, row) != 4) {
        return 2;
    }
    if (t14_commit(0) != 1 || t14_abort(0) != 1 || t14_push(0, row) != 1) {
        return 3;
    }
    types[0] = 1;
    types[1] = 2;
    types[2] = 5;
    if (t14_create(0, types) != 1 || t14_get(0) != 0) {
        return 4;
    }
    if (t14_create(-1, types) != 1 || t14_create(0, 0) != 1) {
        return 5;
    }
    types[2] = 3;
    if (t14_create(0, types) != 0) {
        return 6;
    }
    p = t14_get(0);
    if (p == 0 || p->version != 1 || p->count != 0) {
        return 7;
    }
    if (p->types[0] != 1 || p->types[1] != 2 || p->types[2] != 3) {
        return 8;
    }
    if (!tail_clear(p) || t14_create(0, types) != 1) {
        return 9;
    }
    /* Negative day is invalid and must not publish. */
    row[0] = 1;
    row[1] = -150;
    row[2] = -1;
    if (t14_append(0, row) != 1) {
        return 10;
    }
    p = t14_get(0);
    if (p->count != 0 || p->version != 1) {
        return 11;
    }
    /* Exact signed fixed-point hundredths: -150 and later -1. */
    row[2] = 0;
    if (t14_append(0, row) != 0) {
        return 12;
    }
    row[0] = -2147483647 - 1;
    row[1] = -1;
    row[2] = 2147483647;
    if (t14_append(0, row) != 0) {
        return 13;
    }
    p = t14_get(0);
    if (p == 0 || p->version != 3 || p->count != 2) {
        return 14;
    }
    if (!row_is(&p->rows[0], 1, -150, 0)) {
        return 15;
    }
    if (!row_is(&p->rows[1], -2147483647 - 1, -1, 2147483647)) {
        return 16;
    }
    if (!tail_clear(p)) {
        return 17;
    }
    if (t14_append(1, row) != 4 || t14_get(1) != 0) {
        return 18;
    }
    bad[0] = 4;
    bad[1] = 3;
    bad[2] = 2;
    if (t14_create(1, bad) != 0) {
        return 19;
    }
    row[0] = -1;
    row[1] = 0;
    row[2] = 0;
    if (t14_append(1, row) != 1) {
        return 20;
    }
    row[0] = 0;
    row[1] = 0;
    row[2] = -50;
    if (t14_append(1, row) != 0) {
        return 21;
    }
    p = t14_get(1);
    if (p == 0 || p->version != 2 || p->count != 1) {
        return 22;
    }
    if (!row_is(&p->rows[0], 0, 0, -50)) {
        return 23;
    }
    p = t14_get(0);
    if (p->version != 3 || p->count != 2) {
        return 24;
    }
    if (!row_is(&p->rows[0], 1, -150, 0)) {
        return 25;
    }
    if (t14_append(0, 0) != 1 || t14_get(0)->count != 2) {
        return 26;
    }
    return 0;
}

static int test_quota(void)
{
    const struct t14_table *p;
    int types[3];
    int row[3];
    int i;

    t14_reset();
    types[0] = 1;
    types[1] = 2;
    types[2] = 3;
    if (t14_create(2, types) != 0) {
        return 30;
    }
    for (i = 0; i < T14_ROWS; i++) {
        row[0] = i;
        row[1] = -i;
        row[2] = i;
        if (t14_append(2, row) != 0) {
            return 31;
        }
    }
    p = t14_get(2);
    if (p == 0 || p->count != T14_ROWS || p->version != 1 + T14_ROWS) {
        return 32;
    }
    if (!row_is(&p->rows[0], 0, 0, 0) || !row_is(&p->rows[63], 63, -63, 63)) {
        return 33;
    }
    row[0] = 1;
    row[1] = 1;
    row[2] = 1;
    if (t14_append(2, row) != 3) {
        return 34;
    }
    p = t14_get(2);
    if (p->count != T14_ROWS || p->version != 1 + T14_ROWS) {
        return 35;
    }
    if (!row_is(&p->rows[63], 63, -63, 63)) {
        return 36;
    }
    if (t14_begin(2, p->version, types, T14_ROWS + 1) != 3) {
        return 37;
    }
    if (t14_push(2, row) != 1) {
        return 38;
    }
    return 0;
}

static int test_atomic(void)
{
    const struct t14_table *p;
    int types[3];
    int neu[3];
    int row[3];
    int alt[3];

    t14_reset();
    types[0] = 1;
    types[1] = 1;
    types[2] = 1;
    if (t14_create(0, types) != 0) {
        return 40;
    }
    row[0] = 1;
    row[1] = 2;
    row[2] = 3;
    if (t14_append(0, row) != 0) {
        return 41;
    }
    if (t14_begin(0, 1, types, 1) != 2) {
        return 42;
    }
    if (t14_begin(0, 2, types, 2) != 0) {
        return 43;
    }
    alt[0] = 4;
    alt[1] = 5;
    alt[2] = 6;
    if (t14_push(0, alt) != 0 || t14_commit(0) != 1) {
        return 44;
    }
    p = t14_get(0);
    if (p->version != 2 || p->count != 1 || !row_is(&p->rows[0], 1, 2, 3)) {
        return 45;
    }
    if (t14_abort(0) != 0 || t14_commit(0) != 1) {
        return 46;
    }
    if (t14_begin(0, 2, types, 1) != 0) {
        return 47;
    }
    if (t14_push(0, alt) != 0 || t14_push(0, alt) != 3) {
        return 48;
    }
    p = t14_get(0);
    if (p->version != 2 || !row_is(&p->rows[0], 1, 2, 3)) {
        return 49;
    }
    if (t14_commit(0) != 0) {
        return 50;
    }
    p = t14_get(0);
    if (p->version != 3 || p->count != 1 || !row_is(&p->rows[0], 4, 5, 6)) {
        return 51;
    }
    if (!tail_clear(p)) {
        return 52;
    }
    neu[0] = 2;
    neu[1] = 3;
    neu[2] = 4;
    if (t14_begin(0, 3, neu, 2) != 0 || t14_begin(0, 3, neu, 2) != 1) {
        return 53;
    }
    alt[0] = -1;
    alt[1] = -1;
    alt[2] = 1;
    if (t14_push(0, alt) != 1) {
        return 54;
    }
    alt[1] = 0;
    if (t14_push(0, alt) != 0) {
        return 55;
    }
    alt[0] = 8;
    alt[1] = 9;
    alt[2] = 10;
    if (t14_push(0, alt) != 0 || t14_commit(0) != 0) {
        return 56;
    }
    p = t14_get(0);
    if (p->version != 4 || p->count != 2) {
        return 57;
    }
    if (p->types[0] != 2 || p->types[1] != 3 || p->types[2] != 4) {
        return 58;
    }
    if (!row_is(&p->rows[0], -1, 0, 1) || !row_is(&p->rows[1], 8, 9, 10)) {
        return 59;
    }
    if (!tail_clear(p)) {
        return 60;
    }
    if (t14_begin(0, 4, neu, 0) != 0 || t14_push(0, alt) != 3) {
        return 61;
    }
    if (t14_commit(0) != 0) {
        return 62;
    }
    p = t14_get(0);
    if (p->version != 5 || p->count != 0 || !tail_clear(p)) {
        return 63;
    }
    /* Absent import, create racing the open stage, then a clean import. */
    types[0] = 1;
    types[1] = 2;
    types[2] = 3;
    if (t14_begin(3, 1, types, 1) != 2) {
        return 64;
    }
    if (t14_begin(3, 0, types, 1) != 0) {
        return 65;
    }
    if (t14_create(3, types) != 0 || t14_commit(3) != 2) {
        return 66;
    }
    p = t14_get(3);
    if (p == 0 || p->version != 1 || p->count != 0 || !tail_clear(p)) {
        return 67;
    }
    if (t14_abort(3) != 0 || t14_begin(3, 1, types, 1) != 0) {
        return 68;
    }
    row[0] = -5;
    row[1] = -5;
    row[2] = -1;
    if (t14_push(3, row) != 1) {
        return 69;
    }
    row[2] = 0;
    if (t14_push(3, row) != 0) {
        return 70;
    }
    p = t14_get(3);
    if (p == 0 || p->version != 1 || p->count != 0) {
        return 71;
    }
    if (t14_commit(3) != 0) {
        return 72;
    }
    p = t14_get(3);
    if (p->version != 2 || p->count != 1 || !row_is(&p->rows[0], -5, -5, 0)) {
        return 73;
    }
    return 0;
}

/* Stale commit must preserve every previously published row. */
static int test_stale(void)
{
    const struct t14_table *p;
    int types[3];
    int row[3];
    int staged[3];

    t14_reset();
    types[0] = 1;
    types[1] = 2;
    types[2] = 3;
    if (t14_create(0, types) != 0 || t14_create(1, types) != 0) {
        return 80;
    }
    row[0] = 10;
    row[1] = -150;
    row[2] = 1;
    if (t14_append(0, row) != 0) {
        return 81;
    }
    row[0] = 11;
    row[1] = -1;
    row[2] = 2;
    if (t14_append(0, row) != 0) {
        return 82;
    }
    if (t14_begin(0, 3, types, 1) != 0) {
        return 83;
    }
    row[0] = 1;
    row[1] = 2;
    row[2] = 3;
    if (t14_append(1, row) != 0) {
        return 84;
    }
    staged[0] = 99;
    staged[1] = 98;
    staged[2] = 0;
    if (t14_push(0, staged) != 0) {
        return 85;
    }
    row[0] = 12;
    row[1] = 25;
    row[2] = 3;
    if (t14_append(0, row) != 0) {
        return 86;
    }
    if (t14_commit(0) != 2 || t14_commit(0) != 2) {
        return 87;
    }
    p = t14_get(0);
    if (p == 0 || p->version != 4 || p->count != 3) {
        return 88;
    }
    if (!row_is(&p->rows[0], 10, -150, 1)) {
        return 89;
    }
    if (!row_is(&p->rows[1], 11, -1, 2)) {
        return 90;
    }
    if (!row_is(&p->rows[2], 12, 25, 3) || !tail_clear(p)) {
        return 91;
    }
    p = t14_get(1);
    if (p == 0 || p->count != 1 || !row_is(&p->rows[0], 1, 2, 3)) {
        return 92;
    }
    if (t14_abort(0) != 0) {
        return 93;
    }
    p = t14_get(0);
    if (p->version != 4 || p->count != 3) {
        return 94;
    }
    if (!row_is(&p->rows[0], 10, -150, 1) || !row_is(&p->rows[2], 12, 25, 3)) {
        return 95;
    }
    return 0;
}

/* Invalid restore must not replace any live table or drop a pending stage. */
static int test_restore(void)
{
    const struct t14_table *p;
    int types[3];
    int row[3];

    t14_reset();
    types[0] = 1;
    types[1] = 2;
    types[2] = 4;
    if (t14_create(0, types) != 0) {
        return 100;
    }
    row[0] = 5;
    row[1] = -100;
    row[2] = 7;
    if (t14_append(0, row) != 0) {
        return 101;
    }
    types[0] = 3;
    types[1] = 3;
    types[2] = 3;
    if (t14_create(1, types) != 0) {
        return 102;
    }
    row[0] = 1;
    row[1] = 2;
    row[2] = 3;
    if (t14_append(1, row) != 0) {
        return 103;
    }
    types[0] = 1;
    types[1] = 1;
    types[2] = 1;
    if (t14_create(2, types) != 0) {
        return 104;
    }
    row[0] = 40;
    row[1] = 41;
    row[2] = 42;
    if (t14_append(2, row) != 0) {
        return 105;
    }
    row[0] = 43;
    row[1] = 44;
    row[2] = 45;
    if (t14_append(2, row) != 0) {
        return 106;
    }
    types[0] = 1;
    types[1] = 2;
    types[2] = 4;
    if (t14_begin(0, 2, types, 1) != 0) {
        return 107;
    }
    row[0] = 8;
    row[1] = -2;
    row[2] = 9;
    if (t14_push(0, row) != 0) {
        return 108;
    }
    zero_image();
    image[0].version = 9;
    image[0].count = 1;
    image[0].types[0] = 1;
    image[0].types[1] = 1;
    image[0].types[2] = 1;
    image[0].rows[0].field[0] = 1;
    image[0].rows[0].field[1] = 1;
    image[0].rows[0].field[2] = 1;
    image[1].version = 1;
    image[1].count = 1;
    image[1].types[0] = 3;
    image[1].types[1] = 3;
    image[1].types[2] = 3;
    image[1].rows[0].field[0] = 1;
    image[1].rows[0].field[1] = 2;
    image[1].rows[0].field[2] = -3;
    if (t14_restore(0) != 1 || t14_restore(image) != 1) {
        return 109;
    }
    p = t14_get(0);
    if (p == 0 || p->version != 2 || p->count != 1) {
        return 110;
    }
    if (!row_is(&p->rows[0], 5, -100, 7)) {
        return 111;
    }
    p = t14_get(1);
    if (p == 0 || p->version != 2 || !row_is(&p->rows[0], 1, 2, 3)) {
        return 112;
    }
    p = t14_get(2);
    if (p == 0 || p->version != 3 || p->count != 2) {
        return 113;
    }
    if (!row_is(&p->rows[0], 40, 41, 42) || !row_is(&p->rows[1], 43, 44, 45)) {
        return 114;
    }
    if (t14_get(3) != 0 || t14_commit(0) != 0) {
        return 115;
    }
    p = t14_get(0);
    if (p->version != 3 || p->count != 1 || !row_is(&p->rows[0], 8, -2, 9)) {
        return 116;
    }
    if (t14_get(1)->version != 2 || t14_get(2)->count != 2) {
        return 117;
    }
    zero_image();
    image[0].version = 1;
    image[0].count = 0;
    image[0].types[0] = 1;
    image[0].types[1] = 1;
    image[0].types[2] = 1;
    image[0].rows[5].field[1] = 1;
    if (t14_restore(image) != 1) {
        return 118;
    }
    p = t14_get(0);
    if (p == 0 || !row_is(&p->rows[0], 8, -2, 9) || p->version != 3) {
        return 119;
    }
    if (t14_get(2)->rows[1].field[0] != 43) {
        return 120;
    }
    zero_image();
    image[3].version = -1;
    if (t14_restore(image) != 1 || t14_get(0)->version != 3) {
        return 121;
    }
    if (t14_begin(1, 2, types, 1) != 0) {
        return 122;
    }
    row[0] = 1;
    row[1] = -5;
    row[2] = 1;
    if (t14_push(1, row) != 0) {
        return 123;
    }
    zero_image();
    image[0].version = 41;
    image[0].count = 1;
    image[0].types[0] = 2;
    image[0].types[1] = 2;
    image[0].types[2] = 2;
    image[0].rows[0].field[0] = -1;
    image[0].rows[0].field[1] = 1;
    image[0].rows[0].field[2] = 100;
    image[2].version = 7;
    image[2].count = 2;
    image[2].types[0] = 1;
    image[2].types[1] = 2;
    image[2].types[2] = 3;
    image[2].rows[0].field[0] = -4;
    image[2].rows[0].field[1] = -199;
    image[2].rows[0].field[2] = 0;
    image[2].rows[1].field[0] = 2147483647;
    image[2].rows[1].field[1] = -2147483647 - 1;
    image[2].rows[1].field[2] = 1;
    image[3].version = 1;
    image[3].count = 0;
    image[3].types[0] = 4;
    image[3].types[1] = 4;
    image[3].types[2] = 4;
    if (t14_restore(image) != 0) {
        return 124;
    }
    p = t14_get(0);
    if (p == 0 || p->version != 41 || p->count != 1) {
        return 125;
    }
    if (!row_is(&p->rows[0], -1, 1, 100)) {
        return 126;
    }
    if (t14_get(1) != 0) {
        return 127;
    }
    p = t14_get(2);
    if (p == 0 || p->version != 7 || p->count != 2) {
        return 128;
    }
    if (!row_is(&p->rows[0], -4, -199, 0)) {
        return 129;
    }
    if (!row_is(&p->rows[1], 2147483647, -2147483647 - 1, 1)) {
        return 130;
    }
    p = t14_get(3);
    if (p == 0 || p->version != 1 || p->count != 0 || p->types[0] != 4) {
        return 131;
    }
    if (!tail_clear(p) || t14_push(1, row) != 1 || t14_commit(1) != 1) {
        return 132;
    }
    if (t14_abort(1) != 1 || t14_get(0)->version != 41) {
        return 133;
    }
    zero_image();
    image[1].types[0] = 1;
    if (t14_restore(image) != 1) {
        return 134;
    }
    p = t14_get(0);
    if (p == 0 || p->version != 41 || !row_is(&p->rows[0], -1, 1, 100)) {
        return 135;
    }
    if (t14_get(2) == 0 || t14_get(2)->version != 7) {
        return 136;
    }
    return 0;
}

static int test_overflow(void)
{
    const struct t14_table *p;
    int types[3];
    int row[3];
    int tmin;

    tmin = -2147483647 - 1;
    t14_reset();
    zero_image();
    image[0].version = 2147483646;
    image[0].count = 1;
    image[0].types[0] = 2;
    image[0].types[1] = 2;
    image[0].types[2] = 2;
    image[0].rows[0].field[0] = -1;
    image[0].rows[0].field[1] = 1;
    image[0].rows[0].field[2] = -100;
    if (t14_restore(image) != 0) {
        return 140;
    }
    types[0] = 2;
    types[1] = 2;
    types[2] = 2;
    if (t14_begin(0, 2147483646, types, 1) != 0) {
        return 141;
    }
    row[0] = 2147483647;
    row[1] = tmin;
    row[2] = -1;
    if (t14_push(0, row) != 0 || t14_commit(0) != 0) {
        return 142;
    }
    p = t14_get(0);
    if (p == 0 || p->version != 2147483647 || p->count != 1) {
        return 143;
    }
    if (!row_is(&p->rows[0], 2147483647, tmin, -1)) {
        return 144;
    }
    if (t14_begin(0, 2147483647, types, 1) != 0) {
        return 145;
    }
    row[0] = 0;
    row[1] = 0;
    row[2] = 0;
    if (t14_push(0, row) != 0 || t14_commit(0) != 1) {
        return 146;
    }
    p = t14_get(0);
    if (p->version != 2147483647 || !row_is(&p->rows[0], 2147483647, tmin, -1)) {
        return 147;
    }
    row[0] = 3;
    row[1] = 3;
    row[2] = 3;
    if (t14_append(0, row) != 1) {
        return 148;
    }
    p = t14_get(0);
    if (p->version != 2147483647 || p->count != 1) {
        return 149;
    }
    if (!row_is(&p->rows[0], 2147483647, tmin, -1)) {
        return 150;
    }
    zero_image();
    image[0].version = -5;
    if (t14_restore(image) != 1) {
        return 151;
    }
    p = t14_get(0);
    if (p == 0 || p->version != 2147483647) {
        return 152;
    }
    if (!row_is(&p->rows[0], 2147483647, tmin, -1)) {
        return 153;
    }
    if (t14_abort(0) != 0) {
        return 154;
    }
    if (t14_append(0, row) != 1 || t14_get(0)->version != 2147483647) {
        return 155;
    }
    if (t14_get(0)->version < 0 || t14_get(0)->count != 1) {
        return 156;
    }
    return 0;
}

static int test_reset(void)
{
    int types[3];
    int row[3];
    int id;

    types[0] = 1;
    types[1] = 2;
    types[2] = 3;
    row[0] = 1;
    row[1] = -1;
    row[2] = 1;
    if (t14_begin(0, 2147483647, types, 1) != 0) {
        return 160;
    }
    t14_reset();
    for (id = 0; id < T14_TABLES; id++) {
        if (t14_get(id) != 0) {
            return 161;
        }
    }
    if (t14_commit(0) != 1 || t14_push(0, row) != 1 || t14_append(0, row) != 4) {
        return 162;
    }
    if (t14_create(3, types) != 0) {
        return 163;
    }
    if (t14_get(3) == 0 || t14_get(3)->version != 1) {
        return 164;
    }
    t14_reset();
    if (t14_get(3) != 0) {
        return 165;
    }
    return 0;
}

int main(void)
{
    int rc;

    rc = test_basic();
    if (rc != 0) {
        return rc;
    }
    rc = test_quota();
    if (rc != 0) {
        return rc;
    }
    rc = test_atomic();
    if (rc != 0) {
        return rc;
    }
    rc = test_stale();
    if (rc != 0) {
        return rc;
    }
    rc = test_restore();
    if (rc != 0) {
        return rc;
    }
    rc = test_overflow();
    if (rc != 0) {
        return rc;
    }
    rc = test_reset();
    if (rc != 0) {
        return rc;
    }
    return 0;
}
