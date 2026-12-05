#ifndef REFLEX12_NOTEBOOK_H
#define REFLEX12_NOTEBOOK_H
#include "session.h"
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
#endif
