#ifndef REFLEX11_SESSION_H
#define REFLEX11_SESSION_H
#include "platform.h"
#include "v11.h"
int v11_deactivate(int slot);
int v11_last(int slot);
void v11_reset(void);
int v11_start(int slot,const char *text,int replace);
int v11_answer(int slot,int index,int status,int value,int correcting);
int v11_constraint(int slot,const struct v11_probe *q,int status,int value);
int v11_confirm(int slot);
int v11_rollback(int slot);
int v11_revoke(int slot);
int v11_allowed(int slot);
void v11_cancel(int slot);
void v11_memory(int slot);
void v11_storage(void);
void v11_trace(int on);
void v11_review(int enabled);
int v11_forwards(void);
int v11_reuses(void);
void v11_reset_model(void) __attribute__((weak));
#endif
