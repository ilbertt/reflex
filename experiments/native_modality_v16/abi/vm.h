#ifndef REFLEX16_VM_H
#define REFLEX16_VM_H

/* R16 v1. The container selects this schema before dispatch. All fields are
   little-endian 32-bit words. Unused operands are zero. */
enum { R16_VERSION=1, R16_ROWS=96, R16_REGS=16, R16_VALUES=64,
       R16_DEPTH=16, R16_SLOTS=8, R16_MAX_FUEL=1000000 };
enum r16_op {
    R16_INPUT=1, R16_LEN, R16_GET_STATE, R16_SET_STATE,
    R16_IMM, R16_ADD, R16_SUB, R16_MUL, R16_LT, R16_EQ, R16_MOV,
    R16_CALL, R16_RET, R16_JMP, R16_JZ,
    R16_ALLOC, R16_FREE, R16_LOAD, R16_STORE, R16_DIV, R16_MOD
};
enum r16_error {
    R16_OK=0, R16_MALFORMED, R16_STALE, R16_TYPE, R16_BOUNDS, R16_FUEL,
    R16_OVERFLOW, R16_STACK, R16_EXHAUSTED, R16_ZERO
};
enum r16_type { R16_SCALAR=0, R16_I32=1, R16_U8=2 };

struct r16_program { int n; int rows[R16_ROWS][4]; };

/* Validate all active rows, including unreachable ones. */
int r16_validate(const struct r16_program *p);

/* Separate non-overlapping C buffers, values may be null only when n==0.
   On any failure only *used is updated. Registers begin at scalar zero,
   except register zero which holds the input reference. */
int r16_run(const struct r16_program *p, int *values, int n,
            int *state, int fuel, int *out, int *used);
#endif
