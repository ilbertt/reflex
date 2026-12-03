#ifndef REFLEX_V8_SERVICE
#define REFLEX_V8_SERVICE
#include "../../native_modality_v7/guest/machine.h"
#include "neural.h"
void main8(void);
void page_report(int *out);
int conformance(int *out);
int apply_output(const struct v8_output *out, int edit);
const struct v8_graph *installed_graph(void);
#endif
