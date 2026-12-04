/* Four independent output rows reuse a single load of the quantized activation vector.
   Every row still reduces exact int32 sums, then applies the public row and activation scales. */
__attribute__((target("ssse3")))
static void mat_block4(struct lm_mat m,int rows,int cols,float scale,float *out,const float *bias){
    const signed char *weights=(const signed char *)(lm_weights+m.q);
    const float *row_scale=floats(m.s);
    const __m128i ones=_mm_set1_epi16(1);
    /* All exported Qwen matrices are multiples of four rows. */
    if(rows%4){mat(m,rows,cols,scale,out,bias);return;}
    for(int i=0;i<rows;i+=4){
        __m128i acc[4]={_mm_setzero_si128(),_mm_setzero_si128(),_mm_setzero_si128(),_mm_setzero_si128()};
        const signed char *base=weights+(unsigned)i*cols;
        for(int j=0;j<cols;j+=16){
            __m128i x=_mm_load_si128((const __m128i *)(a8+j));
            __m128i magnitude=_mm_load_si128((const __m128i *)(absolute8+j));
            for(int k=0;k<4;k++){
                __m128i w=_mm_loadu_si128((const __m128i *)(base+k*cols+j));
                __m128i pairs=_mm_maddubs_epi16(magnitude,_mm_sign_epi8(w,x));
                acc[k]=_mm_add_epi32(acc[k],_mm_madd_epi16(pairs,ones));
            }
        }
        for(int k=0;k<4;k++){
            __m128i s=_mm_add_epi32(acc[k],_mm_shuffle_epi32(acc[k],0x4e));
            s=_mm_add_epi32(s,_mm_shuffle_epi32(s,0xb1));
            out[i+k]=(float)_mm_cvtsi128_si32(s)*scale*row_scale[i+k]+(bias?bias[i+k]:0.f);
        }
    }
}
