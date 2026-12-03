#ifndef REFLEX_TRANSFORM_H
#define REFLEX_TRANSFORM_H
#include "neural.h"
int v8_transform(const char *text, int revision, struct v8_output *out);
const float *v8_transform_stage(int stage, unsigned *n);
#endif
