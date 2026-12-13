#include "table.h"

/* Codes: 0 success, 1 invalid, 2 stale, 3 quota, 4 absent.
   Version 0 is absent. Publishing mutations use version+1 and never wrap. */

#define T14_OK 0
#define T14_INVALID 1
#define T14_STALE 2
#define T14_QUOTA 3
#define T14_ABSENT 4
#define T14_VER_MAX 2147483647

struct t14_stage {
    int active;
    int expected;
    int declared;
    int pushed;
    int types[3];
    struct t14_row rows[T14_ROWS];
};

static struct t14_table g_live[T14_TABLES];
static struct t14_stage g_stage[T14_TABLES];

static int id_ok(int id)
{
    return id >= 0 && id < T14_TABLES;
}

static int field_ok(int type, int value)
{
    if (type == 1 || type == 2) {
        return 1;
    }
    if (type == 3 || type == 4) {
        return value >= 0;
    }
    return 0;
}

static int types_ok(const int types[3])
{
    int i;

    if (types == 0) {
        return 0;
    }
    for (i = 0; i < 3; i++) {
        if (types[i] < 1 || types[i] > 4) {
            return 0;
        }
    }
    return 1;
}

static int row_ok(const int types[3], const int row[3])
{
    int i;

    if (row == 0) {
        return 0;
    }
    for (i = 0; i < 3; i++) {
        if (!field_ok(types[i], row[i])) {
            return 0;
        }
    }
    return 1;
}

static void clear_rows(struct t14_row *rows, int n)
{
    int i;
    int j;

    for (i = 0; i < n; i++) {
        for (j = 0; j < 3; j++) {
            rows[i].field[j] = 0;
        }
    }
}

static void clear_live(struct t14_table *t)
{
    int i;

    t->version = 0;
    t->count = 0;
    for (i = 0; i < 3; i++) {
        t->types[i] = 0;
    }
    clear_rows(t->rows, T14_ROWS);
}

static void clear_stage(struct t14_stage *s)
{
    int i;

    s->active = 0;
    s->expected = 0;
    s->declared = 0;
    s->pushed = 0;
    for (i = 0; i < 3; i++) {
        s->types[i] = 0;
    }
    clear_rows(s->rows, T14_ROWS);
}

static int table_ok(const struct t14_table *t)
{
    int i;
    int j;

    if (t->version < 0 || t->count < 0 || t->count > T14_ROWS) {
        return 0;
    }
    if (t->version == 0) {
        if (t->count != 0) {
            return 0;
        }
        for (i = 0; i < 3; i++) {
            if (t->types[i] != 0) {
                return 0;
            }
        }
        for (i = 0; i < T14_ROWS; i++) {
            for (j = 0; j < 3; j++) {
                if (t->rows[i].field[j] != 0) {
                    return 0;
                }
            }
        }
        return 1;
    }
    for (i = 0; i < 3; i++) {
        if (t->types[i] < 1 || t->types[i] > 4) {
            return 0;
        }
    }
    for (i = 0; i < t->count; i++) {
        if (!row_ok(t->types, t->rows[i].field)) {
            return 0;
        }
    }
    for (i = t->count; i < T14_ROWS; i++) {
        for (j = 0; j < 3; j++) {
            if (t->rows[i].field[j] != 0) {
                return 0;
            }
        }
    }
    return 1;
}

void t14_reset(void)
{
    int i;

    for (i = 0; i < T14_TABLES; i++) {
        clear_live(&g_live[i]);
        clear_stage(&g_stage[i]);
    }
}

const struct t14_table *t14_get(int id)
{
    if (!id_ok(id) || g_live[id].version == 0) {
        return 0;
    }
    return &g_live[id];
}

int t14_create(int id, const int types[3])
{
    struct t14_table *t;
    int i;

    if (!id_ok(id) || !types_ok(types)) {
        return T14_INVALID;
    }
    t = &g_live[id];
    if (t->version != 0) {
        return T14_INVALID;
    }
    clear_rows(t->rows, T14_ROWS);
    t->count = 0;
    for (i = 0; i < 3; i++) {
        t->types[i] = types[i];
    }
    t->version = 1;
    return T14_OK;
}

int t14_append(int id, const int row[3])
{
    struct t14_table *t;

    if (!id_ok(id)) {
        return T14_INVALID;
    }
    t = &g_live[id];
    if (t->version == 0) {
        return T14_ABSENT;
    }
    if (!row_ok(t->types, row)) {
        return T14_INVALID;
    }
    if (t->count >= T14_ROWS) {
        return T14_QUOTA;
    }
    if (t->version >= T14_VER_MAX) {
        return T14_INVALID;
    }
    t->rows[t->count].field[0] = row[0];
    t->rows[t->count].field[1] = row[1];
    t->rows[t->count].field[2] = row[2];
    t->count = t->count + 1;
    t->version = t->version + 1;
    return T14_OK;
}

int t14_begin(int id, int expected_version, const int types[3], int count)
{
    struct t14_stage *s;
    int i;

    if (!id_ok(id) || !types_ok(types) || count < 0) {
        return T14_INVALID;
    }
    if (count > T14_ROWS) {
        return T14_QUOTA;
    }
    s = &g_stage[id];
    if (s->active) {
        return T14_INVALID;
    }
    if (g_live[id].version != expected_version) {
        return T14_STALE;
    }
    clear_stage(s);
    s->active = 1;
    s->expected = expected_version;
    s->declared = count;
    s->pushed = 0;
    for (i = 0; i < 3; i++) {
        s->types[i] = types[i];
    }
    return T14_OK;
}

int t14_push(int id, const int row[3])
{
    struct t14_stage *s;

    if (!id_ok(id)) {
        return T14_INVALID;
    }
    s = &g_stage[id];
    if (!s->active) {
        return T14_INVALID;
    }
    if (!row_ok(s->types, row)) {
        return T14_INVALID;
    }
    if (s->pushed >= s->declared) {
        return T14_QUOTA;
    }
    s->rows[s->pushed].field[0] = row[0];
    s->rows[s->pushed].field[1] = row[1];
    s->rows[s->pushed].field[2] = row[2];
    s->pushed = s->pushed + 1;
    return T14_OK;
}

int t14_commit(int id)
{
    struct t14_stage *s;
    struct t14_table *t;
    int i;
    int j;
    int new_version;

    if (!id_ok(id)) {
        return T14_INVALID;
    }
    s = &g_stage[id];
    if (!s->active) {
        return T14_INVALID;
    }
    t = &g_live[id];
    if (t->version != s->expected) {
        return T14_STALE;
    }
    if (s->pushed != s->declared) {
        return T14_INVALID;
    }
    if (s->expected >= T14_VER_MAX) {
        return T14_INVALID;
    }
    for (i = 0; i < s->declared; i++) {
        if (!row_ok(s->types, s->rows[i].field)) {
            return T14_INVALID;
        }
    }
    new_version = s->expected + 1;
    t->count = s->declared;
    for (i = 0; i < 3; i++) {
        t->types[i] = s->types[i];
    }
    for (i = 0; i < s->declared; i++) {
        for (j = 0; j < 3; j++) {
            t->rows[i].field[j] = s->rows[i].field[j];
        }
    }
    clear_rows(t->rows + s->declared, T14_ROWS - s->declared);
    t->version = new_version;
    clear_stage(s);
    return T14_OK;
}

int t14_abort(int id)
{
    if (!id_ok(id)) {
        return T14_INVALID;
    }
    if (!g_stage[id].active) {
        return T14_INVALID;
    }
    clear_stage(&g_stage[id]);
    return T14_OK;
}

int t14_restore(const struct t14_table all[T14_TABLES])
{
    int i;
    int j;
    int r;

    if (all == 0) {
        return T14_INVALID;
    }
    for (i = 0; i < T14_TABLES; i++) {
        if (!table_ok(&all[i])) {
            return T14_INVALID;
        }
    }
    for (i = 0; i < T14_TABLES; i++) {
        g_live[i].count = all[i].count;
        for (j = 0; j < 3; j++) {
            g_live[i].types[j] = all[i].types[j];
        }
        for (r = 0; r < T14_ROWS; r++) {
            for (j = 0; j < 3; j++) {
                g_live[i].rows[r].field[j] = all[i].rows[r].field[j];
            }
        }
        g_live[i].version = all[i].version;
    }
    for (i = 0; i < T14_TABLES; i++) {
        clear_stage(&g_stage[i]);
    }
    return T14_OK;
}
