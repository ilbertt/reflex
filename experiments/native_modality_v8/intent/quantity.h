#ifndef REFLEX_V8_QUANTITY_H
#define REFLEX_V8_QUANTITY_H

/* Exact input measurement normalization, shared by both new training conditions. */
static inline int v8_q_lower(int c) { return c >= 'A' && c <= 'Z' ? c + 32 : c; }
static inline int v8_q_alpha(int c) { return v8_q_lower(c) >= 'a' && v8_q_lower(c) <= 'z'; }
static inline int v8_q_word(int c) {
    return v8_q_alpha(c) || (c >= '0' && c <= '9') || c == '_' || c == 39 || c == '-';
}
static inline int v8_q_space(int c) { return c == 32 || c == 9; }
static inline int v8_q_match(const char *p, const char *q, unsigned n) {
    unsigned i = 0;
    while (i < n && q[i] && v8_q_lower(p[i]) == q[i]) i++;
    return i == n && q[i] == 0;
}
static inline int v8_normalize_quantities(const char *src, char *out, unsigned capacity) {
    static const char *const numbers[] = {"zero","one","two","three","four","five","six","seven",
        "eight","nine","ten","eleven","twelve","thirteen","fourteen","fifteen","sixteen",
        "seventeen","eighteen","nineteen","twenty","thirty","forty","fifty","sixty","seventy",
        "eighty","ninety","hundred","thousand","million","minus","negative","point"};
    static const char *const units[] = {"ms","milliseconds","millisecond","s","sec","secs","seconds","second","mib"};
    unsigned pos=0, len=0;
    while (src[pos]) {
        unsigned end=pos, u, ue, prev, start;
        int n=-1, good=0;
        if ((pos==0 || (!v8_q_word(src[pos-1]) && src[pos-1]!='.')) && v8_q_alpha(src[pos])) {
            while (v8_q_alpha(src[end])) end++;
            if (v8_q_space(src[end])) {
                for (int i=0;i<20;i++) if (v8_q_match(src+pos,numbers[i],end-pos)) n=i;
                u=end;
                while (v8_q_space(src[u])) u++;
                ue=u;
                while (v8_q_alpha(src[ue])) ue++;
                if (!v8_q_word(src[ue])) for (unsigned j=0;j<sizeof(units)/sizeof(*units);j++)
                    if (v8_q_match(src+u,units[j],ue-u)) good=1;
                prev=pos;
                while (prev && v8_q_space(src[prev-1])) prev--;
                start=prev;
                while (start && v8_q_alpha(src[start-1])) start--;
                if (prev<pos && prev>start)
                    for (unsigned j=0;j<sizeof(numbers)/sizeof(*numbers);j++)
                        if (v8_q_match(src+start,numbers[j],prev-start)) good=0;
            }
        }
        if (n>=0 && good) {
            if (len+1+(n>=10)>=capacity) return 0;
            if (n>=10) out[len++]='1';
            out[len++]=(char)('0'+n%10);
            pos=end;
        } else {
            if (len+1>=capacity) return 0;
            out[len++]=src[pos++];
        }
    }
    if (len>=capacity) return 0;
    out[len]=0;
    return 1;
}
#endif
