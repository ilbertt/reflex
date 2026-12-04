#ifndef REFLEX10_WORKSPACE_H
#define REFLEX10_WORKSPACE_H

#define V10_SLOTS 4
#define V10_ROWS 16
#define V10_LINE 1024
#ifndef REFLEX10_PROGRAM_DEFINED
#define REFLEX10_PROGRAM_DEFINED
struct v10_program { int n; int rows[V10_ROWS][4]; };
#endif
enum v10_op { V10_X=1, V10_Y, V10_ACC, V10_LAST, V10_IMM, V10_ADD, V10_SUB, V10_MUL, V10_LT, V10_EQ, V10_SELECT, V10_CALL };
enum { V10_OVERFLOW=6, V10_CLARIFY=7 };

int v10_request(const char *text,int route_mode,int slot,int revision,struct v10_program *out,int *route);
void v10_committed(int slot,int revision,const char *text) __attribute__((weak));
void v10_feedback(int status) __attribute__((weak));
void v10_profile(unsigned long long out[8]) __attribute__((weak));
const struct v10_program *v10_current_program(int slot);
int v10_revision(int slot);
int v10_validate(int slot,int expected,const struct v10_program *p);
int v10_verified_current(int slot);
int v10_install(int slot,int expected,const struct v10_program *p);
int v10_examples(int slot,int out[3][5]);
int v10_trial(int slot,int expected,const struct v10_program *p,int x,int y,int acc,int last,int *result);
int v10_run(int slot,const int *values,int count,int y,int fold,int *result);
void v10_state(int slot);
void v10_reset(void);
int v10_cache_hit(int slot,const char *text);
void v10_remember(int slot,const char *text);
void v10_workspace_check(void);
#endif
