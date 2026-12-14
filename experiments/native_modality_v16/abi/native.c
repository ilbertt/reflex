/* Independent host-only comparison. Never linked into the guest or the
   numerical generation path. This uses libc qsort rather than R16 sorting. */
#include <stdlib.h>

static int compare_i32(const void *p, const void *q) {
    int a=*(const int *)p,b=*(const int *)q;
    return (a>b)-(a<b);
}

void native_order(int *input, int n) {
    qsort(input,(size_t)n,sizeof(*input),compare_i32);
}

int native_find(const int *input, int n, int needle) {
    for(int i=0;i<n;i++)if(input[i]==needle)return i;
    return -1;
}

long long native_total(const int *input, int n, int above) {
    long long total=0;
    for(int i=0;i<n;i++)if(input[i]>above)total+=(long long)input[i];
    return total;
}
