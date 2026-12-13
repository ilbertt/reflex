#ifndef T14_TABLE_H
#define T14_TABLE_H

#define T14_TABLES 4
#define T14_ROWS 64

struct t14_row {
    int field[3];
};

struct t14_table {
    int version;
    int count;
    int types[3];
    struct t14_row rows[T14_ROWS];
};

void t14_reset(void);
const struct t14_table *t14_get(int id);
int t14_create(int id, const int types[3]);
int t14_append(int id, const int row[3]);
int t14_begin(int id, int expected_version, const int types[3], int count);
int t14_push(int id, const int row[3]);
int t14_commit(int id);
int t14_abort(int id);
int t14_restore(const struct t14_table all[T14_TABLES]);

#endif
