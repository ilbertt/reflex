#ifndef REFLEX_V8_NEURAL_H
#define REFLEX_V8_NEURAL_H
#define V8_INPUT 1024
struct v8_packet { int n; int a[6]; };
struct v8_graph { int n; struct v8_packet nodes[32]; int returns[4]; };
struct v8_output { int n; struct v8_packet packets[48]; };
/* nodes[] entries contain op then operands, without ADD; graph references start at one.
   edit=0 emits full native packets; edit=1 emits START, SET_CONST, END editor packets.
   status 0 succeeds, 1 invalid input/graph, 2 capacity, 3 unresolved literal, 4 unsupported mode.
   Failed literal binding retains the same partial packet prefix as the v7 host, never publish it. */
int v8_infer(const char *ascii, int edit, int revision, const struct v8_graph *prior, struct v8_output *out);
/* Returns a live diagnostic tensor, or null if unavailable. Stage IDs 0 sentence counts,
   1 normalized language input, 2 projected hidden, 3 logits, 4 per-quantity pointer scores. */
const float *v8_stage(int stage, unsigned *n);
extern unsigned long long v8_cycles[3]; /* encoding, neural readout, decoding (incl pointers) */
#endif
