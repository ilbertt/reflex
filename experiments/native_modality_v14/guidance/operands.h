#ifndef REFLEX14_OPERANDS_H
#define REFLEX14_OPERANDS_H
#include "policy.h"

enum { V14_OPERANDS = 49 };
void v14_operands(const struct v10_program *p, const struct v12_family *f,
                  float out[V14_OPERANDS]);

#endif
