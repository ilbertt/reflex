#ifndef REFLEX14_POLICY_H
#define REFLEX14_POLICY_H
#include "../../native_modality_v13/guidance/policy.h"

/* Process-local selection of a fixed compiled checkpoint. Reject invalid
   values without changing the prior selection. */
int v14_guide(int mode);
int v14_seed(int index);

#endif
