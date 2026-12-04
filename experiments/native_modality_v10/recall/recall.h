#ifndef REFLEX10_RECALL_H
#define REFLEX10_RECALL_H
int v10_signature(const float features[1154],float signature[32]);
int v10_similar(const float first[32],const float second[32]);
float v10_cosine(const float first[32],const float second[32]);
#endif
