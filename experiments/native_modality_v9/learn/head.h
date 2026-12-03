#ifndef REFLEX9_HEAD_H
#define REFLEX9_HEAD_H
/* Strides: states[n][d], candidates[count][4] = {type,value,start_byte,end_byte}.
   token_ends are exclusive source-byte offsets. state is five live, signed field values.
   feedback = 0 for no returned observation, 1 for an inspection; negative for a refusal.
   The caller validates every numerical action, and interprets zero-based operand handles. */
int v9_score(const float *states, int n, int d, const int *token_ends,
             const int *candidates, int count, const int *state, int feedback, int out[2][3]);
const float *v9_head_stage(int id, unsigned *n);
#endif
