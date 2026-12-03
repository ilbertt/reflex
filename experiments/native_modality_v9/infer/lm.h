#ifndef REFLEX9_LM_H
#define REFLEX9_LM_H
/* Raw printable ASCII, no injected BOS or chat wrapper. Token offsets exclude the end byte. */
int lm_encode(const char *text, int *ids, int cap);
int lm_offset(int position);
int lm_forward(const int *ids,int count,float *last,float *token_states);
const float *lm_prenorm(int pos);
const float *lm_ffn_input(int pos);
const float *lm_final_norm(void);
float lm_rms_eps(void);
int lm_dim(void);
int lm_ffn_width(void);
int lm_context(void);
float lm_vocab_logit(const float *hidden,int id);
const float *lm_tap(int stage, int *count);
extern const unsigned char lm_weights[],lm_vocab[];
#endif
