#ifndef REFLEX9_ABI_H
#define REFLEX9_ABI_H
enum {V9_INSPECT=0,V9_SET=1,V9_ADD=2,V9_BIND=3,V9_REJECT=4,V9_SUB=5};
enum {V9_PREFERRED=0,V9_BATCH=1,V9_DEADLINE=2,V9_THRESHOLD=3,V9_EVENT=4};
enum {V9_INT=1,V9_MS=2,V9_CLASS=3,V9_EVENTREF=4,V9_FIELD=5,V9_POLICY=6,V9_MIB=7,V9_US=8};
enum {V9_OK=0,V9_MALFORMED=1,V9_STALE=2,V9_TYPE=3,V9_HANDLE=4,V9_QUOTA=5,V9_DECLINED=6};
enum {V9_MAX_OBJECTS=48,V9_MAX_ROWS=2};
struct v9_state {int revision,active,value[5];};
struct v9_row {int op,field,arg;};
struct v9_action {int revision,n,count; struct v9_row rows[2]; int objects[V9_MAX_OBJECTS][4];};
int v9_objects(const char *text,int out[][4],int capacity);
int v9_generate(const char *text,const struct v9_state *s,int feedback,struct v9_action *out);
int v9_apply(const struct v9_state *s,const struct v9_action *action,struct v9_state *next);
#endif
