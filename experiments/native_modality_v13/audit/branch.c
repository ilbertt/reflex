/* Host-only diagnostic bridge to the frozen numerical operators. Never linked into a guest. */
#include "../../native_modality_v12/discovery/engine.c"

int v13_oracle_step(const struct v10_program *parent, const struct v10_program *donor,
                    int family, unsigned seed, const int *literals, int count,
                    int callable, struct v10_program *result) {
    if (family < 0 || family > 10 || !seed || count < 0 || count > 32 ||
        !typed(parent, callable) || !typed(donor, callable)) return 0;
    struct v11_candidate left = {.p = *parent}, right = {.p = *donor};
    struct v12_family change = {.method = family};
    return mutate(result, &left, &right, &change, literals, count, callable, &seed)
        && typed(result, callable);
}
