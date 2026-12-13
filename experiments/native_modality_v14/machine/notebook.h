#ifndef REFLEX12_NOTEBOOK_H
#define REFLEX12_NOTEBOOK_H
#include "session.h"
#include "table.h"
#define NB_PADS 4
#define NB_CELLS 4
#define NB_VALUES 64
void v13_cancel_work(void);
int v13_control(int mode);
int v13_subscribe(int cell);
int v13_record(int pad,int append,int x,int y);
int v13_synth(int mode);
int v13_limits(int exec,int ms);
int v13_ask(int max);
int v12_discover(int mode);
int v12_memo_mode(void);
int v12_set_memo(int mode);
int v12_augment(int slot,int wave,struct v11_candidate *out,int n,int cap);
void v12_note_rejection(int slot,const struct v11_probe *q,const struct v11_result *got,const struct v11_result *expected);
void v12_reset_notebook(void);
void v12_metadata(int slot);
void v12_revalidate(void);
int v12_put(int pad,const int *values,int n);
int v12_get(int pad);
int v12_bind(int id,int pad,int slot,int gate,int y,int carry);
int v12_preview(int id);
int v12_accept(int id,int status,int value);
int v12_eval(int id,int event);
int v12_undo(int id);
int v12_info(int id);
int v12_cell_rev(int id);
int v12_data_rev(int id);
enum { CELL_EMPTY, CELL_GENERATED, CELL_CONFIRMED, CELL_INVALID };
struct data {
    int revision,n,paired,v[NB_VALUES],ys[NB_VALUES];
    int source,xcol,ycol,source_rev; /* source = table id plus one, zero for manual data */
};
struct recipe {int pad,op,gate,y,carry;};
struct observation {struct data inputs;int last,status,value;};
struct cell {
    struct recipe plan;
    struct observation confirmed;
    int level,revision,pin,gate_pin,op_last,gate_last,last;
    int last_failure_status,last_failure_value;
};
struct cell_counterexample {int present,data_rev,op,op_rev,gate,gate_rev,last,observed_status,observed,expected_status,expected;};
struct notebook {
    struct data pads[NB_PADS];
    struct cell cells[NB_CELLS],previous[NB_CELLS];
    struct cell_counterexample bad[NB_CELLS];
    int subscriptions[NB_CELLS];
    struct t14_table tables[T14_TABLES];
};
int v14_create(int id,const int types[3]);
int v14_import(int id,int rev,const int types[3],int count);
int v14_commit(int id);
int v14_append(int id,const int row[3]);
int v14_export(int id);
int v14_project(int table,int pad,int x,int y);
int v14_table_status(int rc);
int v14_recheck_cells(void);
void v14_publish_cells(void);
int v14_uses_op(int slot);
int v14_trial_charge(void);
void v14_pack(struct notebook *out);
int v14_unpack(const struct notebook *in);
int v14_save(void);
int v14_begin(int bytes,int crc);
int v14_block(const char *hex);
int v14_restore(void);
void v14_drop(void);
int v14_loading(void);
int v14_compact(int mode);
#endif
