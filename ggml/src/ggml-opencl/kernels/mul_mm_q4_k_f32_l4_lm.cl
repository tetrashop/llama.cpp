#pragma OPENCL EXTENSION cl_khr_fp16 : enable

// Q4_K × F32 batch GEMM  (SOA flat format, local-memory tiling)
//
// Weight layout (SOA, 4 separate buffers per super-block of 256 elements):
//   src0_qs     — 128 bytes/block: nibble pairs for 8 scale-groups of 32 elements each
//     qs[   0..31]: lo nibble = element   0..31 (sg=0), hi nibble = element  32..63 (sg=1)
//     qs[  32..63]: lo nibble = element  64..95 (sg=2), hi nibble = element  96..127 (sg=3)
//     qs[  64..95]: lo nibble = element 128..159 (sg=4), hi nibble = element 160..191 (sg=5)
//     qs[ 96..127]: lo nibble = element 192..223 (sg=6), hi nibble = element 224..255 (sg=7)
//   src0_scales — 12 bytes/block: packed 6-bit scale/min pairs (get_scale_min_k4 layout)
//   src0_d      — 1 half/block:   super-block scale
//   src0_dmin   — 1 half/block:   super-block min-scale
//
// Dequantization:  w[k] = d * scale[sg(k)] * nibble[k]  -  dmin * smin[sg(k)]
//
// Tile sizes:  BM=BN=64, BK=32, TM=4, TN=8, LOAD_VEC_A=8, 128 threads per work-group.
// BK=32 aligns with one Q4_K scale-group (32 elements each), so each BK step uses
// exactly one (scale, smin) pair — no cross-group mixing inside a tile load.

#define LOAD_VEC_A 8
#define LOAD_VEC_B 4

#define BM 64
#define BN 64
#define BK 32
#define TM 4
#define TN 8

#define QK_K         256
#define K_SCALE_SIZE 12

kernel void kernel_mul_mm_q4_k_f32_l4_lm(
    global uchar  * src0_qs,      // nibbles:     128 bytes per super-block
    global uchar  * src0_scales,  // scales/mins: 12 bytes per super-block
    global half   * src0_d,       // super-block scale: 1 half per super-block
    global half   * src0_dmin,    // super-block min:   1 half per super-block
    global float4 * src1,         // activations (F32), shape [ne10=ne00][ne11][ne12][ne13]
    ulong           offset1,
    global float  * dst,
    ulong           offsetd,
    int ne00,           // K  (weight columns, must be divisible by QK_K=256)
    int ne01,           // M  (weight rows)
    int ne02,           // batch dim of weights
    int ne11,           // N  (activation tokens)
    int ne12,           // batch dim of activations
    int stride_b,       // = ne10 = ne00
    int stride_d,       // = ne01
    int batch_stride_b, // = ne10 * ne11
    int batch_stride_d, // = ne0  * ne1
    int r2,
    int r3
) {
    src1 = (global float4*)((global char*)src1 + offset1);
    dst  = (global float *)((global char*)dst  + offsetd);

    local float buf_a[BM * BK];
    local float buf_b[BN * BK];

    const int batch_idx = get_global_id(2);
    const int i13 = batch_idx / ne12;
    const int i12 = batch_idx % ne12;
    const int i03 = i13 / r3;
    const int i02 = i12 / r2;
    const int batch_idx_a = i03 * ne02 + i02;

    const int ir  = get_group_id(0);
    const int ic  = get_group_id(1);
    const int tid = get_local_id(0);

    const int th_r = tid % (BM / TM);  // 0..15
    const int th_c = tid / (BM / TM);  // 0..7

    // Loading roles: each thread loads LOAD_VEC_A elements of A and LOAD_VEC_B of B.
    const int loadr_a = tid % (BK / LOAD_VEC_A);  // 0..3  (which 8-element chunk in BK)
    const int loadc_a = tid / (BK / LOAD_VEC_A);  // 0..31 (which row in BM)
    const int loadr_b = tid % (BK / LOAD_VEC_B);  // 0..7
    const int loadc_b = tid / (BK / LOAD_VEC_B);  // 0..15

    // Number of rows covered per load iteration.
    const int loadstride_a = get_local_size(0) * LOAD_VEC_A / BK;  // 128*8/32 = 32
    const int loadstride_b = get_local_size(0) * LOAD_VEC_B / BK;  // 128*4/32 = 16

    int pos_b = (batch_idx * batch_stride_b + ic * BN * stride_b) / LOAD_VEC_B;

    const int nb = ne00 / QK_K;  // super-blocks per weight row

    float sums[TM * TN];
    float cache_a[TM];
    float cache_b[TN];

    for (int i = 0; i < TM * TN; i++) sums[i] = 0.0f;

    for (int block = 0; block < ne00; block += BK) {
        // Which super-block and which scale-group within it this BK step covers.
        const int ib_in_row   = block / QK_K;       // super-block index along K
        const int sg          = (block / BK) % 8;   // scale-group 0..7 (32 elem each)
        // Byte offset into qs[0..127] for this thread's 8 elements.
        const int qs_byte_off = (sg / 2) * 32 + loadr_a * 8;
        const int nibble_hi   = sg & 1;             // 0 = lo nibble, 1 = hi nibble

        // Scale extraction helper: sg-4 must be clamped to avoid OOB in speculative eval.
        // On GPUs both branches of a ternary may be evaluated; use sg_m4 as safe index.
        const int sg_m4 = sg < 4 ? sg : sg - 4;    // always in {0..3}

        // ---- Load tile of A (weight matrix) ----
        for (int l = 0; l < BM; l += loadstride_a) {
            const int row = ir * BM + loadc_a + l;
            if (row < ne01) {
                // Flat super-block index (across batch, rows, and K).
                ulong bi = (ulong)batch_idx_a * ne01 * nb
                         + (ulong)row * nb
                         + ib_in_row;

                uchar8 q = vload8(0, src0_qs + bi * 128 + qs_byte_off);
                uchar8 nibbles = nibble_hi ? (q >> (uchar8)4) : (q & (uchar8)0x0F);

                // Decode scale and min for this scale-group (get_scale_min_k4 layout).
                global uchar * sc = src0_scales + bi * K_SCALE_SIZE;
                float scale = sg < 4 ? (float)(sc[sg]   & 63)
                                     : (float)((sc[sg + 4] & 0x0F) | ((sc[sg_m4] >> 6) << 4));
                float smin  = sg < 4 ? (float)(sc[sg + 4] & 63)
                                     : (float)((sc[sg + 4] >>   4) | ((sc[sg]   >> 6) << 4));
                float dall   = (float)vload_half(0, src0_d    + bi);
                float dmin_v = (float)vload_half(0, src0_dmin + bi);
                float ds = dall   * scale;
                float dm = dmin_v * smin;

                // Dequantize: w[k] = d*scale*q[k] - dmin*smin
                buf_a[(loadr_a * 8 + 0) * BM + loadc_a + l] = ds * (float)nibbles.s0 - dm;
                buf_a[(loadr_a * 8 + 1) * BM + loadc_a + l] = ds * (float)nibbles.s1 - dm;
                buf_a[(loadr_a * 8 + 2) * BM + loadc_a + l] = ds * (float)nibbles.s2 - dm;
                buf_a[(loadr_a * 8 + 3) * BM + loadc_a + l] = ds * (float)nibbles.s3 - dm;
                buf_a[(loadr_a * 8 + 4) * BM + loadc_a + l] = ds * (float)nibbles.s4 - dm;
                buf_a[(loadr_a * 8 + 5) * BM + loadc_a + l] = ds * (float)nibbles.s5 - dm;
                buf_a[(loadr_a * 8 + 6) * BM + loadc_a + l] = ds * (float)nibbles.s6 - dm;
                buf_a[(loadr_a * 8 + 7) * BM + loadc_a + l] = ds * (float)nibbles.s7 - dm;
            } else {
                buf_a[(loadr_a * 8 + 0) * BM + loadc_a + l] = 0.0f;
                buf_a[(loadr_a * 8 + 1) * BM + loadc_a + l] = 0.0f;
                buf_a[(loadr_a * 8 + 2) * BM + loadc_a + l] = 0.0f;
                buf_a[(loadr_a * 8 + 3) * BM + loadc_a + l] = 0.0f;
                buf_a[(loadr_a * 8 + 4) * BM + loadc_a + l] = 0.0f;
                buf_a[(loadr_a * 8 + 5) * BM + loadc_a + l] = 0.0f;
                buf_a[(loadr_a * 8 + 6) * BM + loadc_a + l] = 0.0f;
                buf_a[(loadr_a * 8 + 7) * BM + loadc_a + l] = 0.0f;
            }
        }

        // ---- Load tile of B (activation matrix, F32) ----
        for (int l = 0; l < BN; l += loadstride_b) {
            if (ic * BN + loadc_b + l < ne11) {
                int idx = pos_b + (loadc_b + l) * stride_b / LOAD_VEC_B + loadr_b;
                buf_b[(loadr_b * LOAD_VEC_B + 0) * BN + loadc_b + l] = src1[idx].s0;
                buf_b[(loadr_b * LOAD_VEC_B + 1) * BN + loadc_b + l] = src1[idx].s1;
                buf_b[(loadr_b * LOAD_VEC_B + 2) * BN + loadc_b + l] = src1[idx].s2;
                buf_b[(loadr_b * LOAD_VEC_B + 3) * BN + loadc_b + l] = src1[idx].s3;
            } else {
                buf_b[(loadr_b * LOAD_VEC_B + 0) * BN + loadc_b + l] = 0.0f;
                buf_b[(loadr_b * LOAD_VEC_B + 1) * BN + loadc_b + l] = 0.0f;
                buf_b[(loadr_b * LOAD_VEC_B + 2) * BN + loadc_b + l] = 0.0f;
                buf_b[(loadr_b * LOAD_VEC_B + 3) * BN + loadc_b + l] = 0.0f;
            }
        }

        barrier(CLK_LOCAL_MEM_FENCE);

        pos_b += BK / LOAD_VEC_B;

        // ---- Compute tile product ----
        for (int i = 0; i < BK; i++) {
            for (int j = 0; j < TM; j++) {
                cache_a[j] = buf_a[i * BM + th_r * TM + j];
            }
            for (int j = 0; j < TN; j++) {
                cache_b[j] = buf_b[i * BN + th_c * TN + j];
            }
            for (int cc = 0; cc < TN; cc++) {
                for (int cr = 0; cr < TM; cr++) {
                    sums[cc * TM + cr] = mad(cache_a[cr], cache_b[cc], sums[cc * TM + cr]);
                }
            }
        }

        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // ---- Write output ----
    const int dr      = ir * BM + th_r * TM;
    const int dc      = ic * BN + th_c * TN;
    const int offsets = batch_idx * batch_stride_d;

    for (int cc = 0; cc < TN; cc++) {
        for (int cr = 0; cr < TM; cr++) {
            if (dr + cr < ne01 && dc + cc < ne11) {
                dst[offsets + (dc + cc) * stride_d + dr + cr] = sums[cc * TM + cr];
            }
        }
    }
}
