#include "common.h"
#include "dequantize.h"
#include "fa_common.metal"

// TODO: this is quite ugly. in the future these types will be hardcoded in the kernel, but for now keep them as
//       template to be able to explore different combinations

#define FA_TYPES \
    half,  \
    half,  \
    half,  \
    float, \
    float, \
    float

#define FA_TYPES_BF \
    bfloat, \
    bfloat, \
    bfloat, \
    float,  \
    float,  \
    half

#define FA_TYPES_F32 \
    half,  \
    float, \
    float, \
    float, \
    float, \
    float

typedef decltype(kernel_flash_attn_ext<FA_TYPES, half4x4, 1, dequantize_f16, half4x4, 1, dequantize_f16, 64, 64>) flash_attn_ext_t;

template [[host_name("kernel_flash_attn_ext_f16_dk32_dv32"  )]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  32,  32>;
template [[host_name("kernel_flash_attn_ext_f16_dk40_dv40"  )]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  40,  40>;
template [[host_name("kernel_flash_attn_ext_f16_dk48_dv48"  )]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  48,  48>;
template [[host_name("kernel_flash_attn_ext_f16_dk64_dv64"  )]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  64,  64>;
template [[host_name("kernel_flash_attn_ext_f16_dk72_dv72"  )]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  72,  72>;
template [[host_name("kernel_flash_attn_ext_f16_dk80_dv80"  )]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  80,  80>;
template [[host_name("kernel_flash_attn_ext_f16_dk96_dv96"  )]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  96,  96>;
template [[host_name("kernel_flash_attn_ext_f16_dk96_dv64"  )]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  96,  64>;
template [[host_name("kernel_flash_attn_ext_f16_dk112_dv112")]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  112, 112>;
template [[host_name("kernel_flash_attn_ext_f16_dk128_dv128")]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  128, 128>;
template [[host_name("kernel_flash_attn_ext_f16_dk128_dv96" )]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  128, 96>;
template [[host_name("kernel_flash_attn_ext_f16_dk192_dv192")]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  192, 192>;
template [[host_name("kernel_flash_attn_ext_f16_dk192_dv128")]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  192, 128>;
template [[host_name("kernel_flash_attn_ext_f16_dk256_dv256")]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  256, 256>;
template [[host_name("kernel_flash_attn_ext_f16_dk320_dv256")]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  320, 256>;
template [[host_name("kernel_flash_attn_ext_f16_dk512_dv512")]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  512, 512>;
template [[host_name("kernel_flash_attn_ext_f16_dk576_dv512")]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  576, 512>;

#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_flash_attn_ext_bf16_dk32_dv32"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 32,  32>;
template [[host_name("kernel_flash_attn_ext_bf16_dk40_dv40"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 40,  40>;
template [[host_name("kernel_flash_attn_ext_bf16_dk48_dv48"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 48,  48>;
template [[host_name("kernel_flash_attn_ext_bf16_dk64_dv64"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 64,  64>;
template [[host_name("kernel_flash_attn_ext_bf16_dk72_dv72"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 72,  72>;
template [[host_name("kernel_flash_attn_ext_bf16_dk80_dv80"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 80,  80>;
template [[host_name("kernel_flash_attn_ext_bf16_dk96_dv96"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 96,  96>;
template [[host_name("kernel_flash_attn_ext_bf16_dk96_dv64"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 96,  64>;
template [[host_name("kernel_flash_attn_ext_bf16_dk112_dv112")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 112, 112>;
template [[host_name("kernel_flash_attn_ext_bf16_dk128_dv128")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 128, 128>;
template [[host_name("kernel_flash_attn_ext_bf16_dk128_dv96" )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 128, 96>;
template [[host_name("kernel_flash_attn_ext_bf16_dk192_dv192")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 192, 192>;
template [[host_name("kernel_flash_attn_ext_bf16_dk192_dv128")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 192, 128>;
template [[host_name("kernel_flash_attn_ext_bf16_dk256_dv256")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 256, 256>;
template [[host_name("kernel_flash_attn_ext_bf16_dk320_dv256")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 320, 256>;
template [[host_name("kernel_flash_attn_ext_bf16_dk512_dv512")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 512, 512>;
template [[host_name("kernel_flash_attn_ext_bf16_dk576_dv512")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 576, 512>;
#endif

#undef FA_TYPES
#undef FA_TYPES_BF
#undef FA_TYPES_F32

// Each 8x8 fragment contributes a half2 to every SIMD lane. Interleave
// four consecutive fragments so a lane can fetch them together.
static inline uint mference_attn_lane(uint index, ushort lane) {
    return (index/4*32 + lane)*4 + index%4;
}

// One SIMD group per 8x8 fragment. K is transposed into dot-product
// order. V follows the output group's 64-key accumulation order.
template<ushort D, ushort S>
kernel void kernel_mference_attn_pack(
        device const half * k [[buffer(0)]],
        device const half * v [[buffer(1)]],
        device half2 * pk     [[buffer(2)]],
        device half2 * pv     [[buffer(3)]],
        uint3 tg    [[threadgroup_position_in_grid]],
        uint3 grid  [[threadgroups_per_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg   [[simdgroup_index_in_threadgroup]]) {
    constexpr ushort D8 = D/8, OUT = D8/8;
    const ushort fm = (lane/16)*4 + (lane/2)%4;
    const ushort fn = ((lane/8)%2)*4 + (lane%2)*2;
    const uint d = tg.x*8 + sg, c = tg.y;
    const uint base = tg.z*grid.y*D8;
    // MiniCPM5's Q8_0 prepass places complete heads consecutively.
    const uint head_stride = D == 128 && S == D ? grid.y*8*D : D;
    const uint offset = tg.z*head_stride + c*8*S + d*8;

    const uint ki = base + c*D8 + d;
    pk[mference_attn_lane(ki, lane)] = half2(k[offset + fn*S + fm], k[offset + (fn+1)*S + fm]);
    const uint vi = base + (c/8)*8*D8 + (d/OUT)*D8 + (c%8)*OUT + d%OUT;
    pv[mference_attn_lane(vi, lane)] = ((device const half2 *)(v + offset + fm*S))[fn/2];
}

typedef decltype(kernel_mference_attn_pack<512, 512>) mference_attn_pack_t;
template [[host_name("kernel_flash_attn_ext_f16_gemma_pack_d512")]] kernel mference_attn_pack_t kernel_mference_attn_pack<512, 512>;
template [[host_name("kernel_flash_attn_ext_f16_gemma_pack_d256")]] kernel mference_attn_pack_t kernel_mference_attn_pack<256, 2048>;
template [[host_name("kernel_flash_attn_ext_f16_minicpm_pack_f16")]] kernel mference_attn_pack_t kernel_mference_attn_pack<128, 256>;
template [[host_name("kernel_flash_attn_ext_f16_k2_pack_f16")]]      kernel mference_attn_pack_t kernel_mference_attn_pack<128, 1024>;
template [[host_name("kernel_flash_attn_ext_f16_minicpm_pack_q8")]] kernel mference_attn_pack_t kernel_mference_attn_pack<128, 128>;

// Eight query rows per head. Share each K/V tile across NH heads, using
// eight SIMD groups to cover all 64 keys. Keep FP32 output fragments live
// across blocks and preserve the generic kernel's softmax reduction order.
// D is the head width, S the token stride in halves, GQA the number of
// query heads per KV head (zero for the single KV head).
#define MF_FA_UNROLL _Pragma("clang loop unroll(full)")
template<ushort D, ushort S, ushort NH, ushort GQA, bool LANES = false>
kernel void kernel_mference_attn(
        constant ggml_metal_kargs_flash_attn_ext & a [[buffer(0)]],
        device const char * q    [[buffer(1)]],
        device const half * k    [[buffer(2)]],
        device const half * v    [[buffer(3)]],
        device const char * mask [[buffer(4)]],
        device const char * blk  [[buffer(7)]],
        device float2 * dst      [[buffer(8)]],
        uint3 tg    [[threadgroup_position_in_grid]],
        ushort tid  [[thread_index_in_threadgroup]],
        ushort sg   [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    constexpr ushort SG = 8, C = 64, Q = 8;
    constexpr ushort ROWS = Q*NH, OUT = D/8/SG, NR = ROWS/SG;
    const uint start = tg.x*Q;
    const uint head = tg.y*NH;
    // Each SIMD matrix lane owns two adjacent columns in one row.
    const ushort fm = (lane/16)*4 + (lane/2)%4;
    const ushort fn = ((lane/8)%2)*4 + (lane%2)*2;
    threadgroup half4 tile[ROWS*D/4];
    threadgroup float scores[ROWS*C];
    threadgroup float scales[ROWS];

    if (LANES) {
        // Q, K and V use the same four-fragment lane order.
        MF_FA_UNROLL for (ushort i = 0; i < NH*(D/8)/SG; ++i) {
            const ushort z = i*SG + sg;
            const ushort h = z/(D/8), d = z%(D/8);
            half2 value = 0;
            if (start + fm < uint(a.ne01)) {
                const auto ptr = (device const float2 *)(q + (start+fm)*a.nb01 + (head+h)*a.nb02);
                value = half2(ptr[d*4 + fn/2]);
            }
            ((threadgroup half2 *)tile)[mference_attn_lane(z, lane)] = value;
        }
    } else {
        // Stage Q as a sequence of 8x8 tiles, avoiding a full head stride.
        MF_FA_UNROLL for (ushort i = 0; i < ROWS*D/4/(SG*32); ++i) {
            const ushort index = tid + i*(SG*32);
            const ushort h = index/(Q*D/4), r = (index/(D/4))%Q, d = index%(D/4);
            const uint token = start + r;
            half4 value = 0;
            if (token < uint(a.ne01)) {
                value = half4(((device const float4 *)(q + token*a.nb01 + (head+h)*a.nb02))[d]);
            }
            tile[h*(Q*D/4) + (d/2)*16 + r*2 + d%2] = value;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 out[NH][OUT];
    MF_FA_UNROLL for (ushort h = 0; h < NH; ++h) {
        MF_FA_UNROLL for (ushort j = 0; j < OUT; ++j) {
            out[h][j] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }
    }
    float maxes[NR], sums[NR];
    MF_FA_UNROLL for (ushort p = 0; p < NR; ++p) {
        maxes[p] = -FLT_MAX/2;
        sums[p] = 0.0f;
    }

    const uint kv_head = GQA == 0 ? 0 : head/max(GQA, ushort(1));
    const uint offset = kv_head*D*(S == D ? uint(a.ne11) : 1u);
    const uint blocks = uint(a.ne11)/C;
    blk += tg.x*blocks;
    for (uint b = 0; b < blocks; ++b) {
        const char kind = blk[b];
        if (kind == 0) {
            continue; // entire tile masked
        }
        simdgroup_float8x8 dots[NH];
        MF_FA_UNROLL for (ushort h = 0; h < NH; ++h) {
            dots[h] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }
        const uint group = (kv_head*uint(a.ne11) + b*C + sg*8)*(D/2);
        device const half * pk = k + offset + (b*C + sg*8)*S;
        MF_FA_UNROLL for (ushort d = 0; d < D/8; ++d) {
            simdgroup_half8x8 qm[NH], km;
            if (LANES) {
                const half2 key = ((device const half2 *)k)[group + mference_attn_lane(d, lane)];
                km.thread_elements()[0] = key.x;
                km.thread_elements()[1] = key.y;
                MF_FA_UNROLL for (ushort h = 0; h < NH; ++h) {
                    const half2 query = ((threadgroup const half2 *)tile)[mference_attn_lane(h*(D/8) + d, lane)];
                    qm[h].thread_elements()[0] = query.x;
                    qm[h].thread_elements()[1] = query.y;
                }
            } else {
                simdgroup_load(km, pk + d*8, S, 0, true);
                MF_FA_UNROLL for (ushort h = 0; h < NH; ++h) {
                    simdgroup_load(qm[h], (threadgroup const half *)tile + h*Q*D + d*64, 8);
                }
            }
            MF_FA_UNROLL for (ushort h = 0; h < NH; ++h) {
                simdgroup_multiply_accumulate(dots[h], qm[h], km, dots[h]);
            }
        }

        // Wait for all groups to consume the previous block's probabilities.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        MF_FA_UNROLL for (ushort h = 0; h < NH; ++h) {
            simdgroup_store(dots[h], scores + h*Q*C + sg*8, C);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        MF_FA_UNROLL for (ushort p = 0; p < NR; ++p) {
            const ushort r = sg + p*SG;
            threadgroup float2 * row = (threadgroup float2 *)(scores + r*C);
            float2 pair = row[lane]*a.scale;
            if (kind != 2) { // mixed tile, including arbitrary cached-prefix masks
                const uint token = start + r%Q;
                pair += token < uint(a.ne31)
                      ? float2(((device const half2 *)(mask + token*a.nb31))[b*32 + lane])
                      : float2(-65504.0f);
            }
            const float m = maxes[p];
            maxes[p] = simd_max(max(m, max(pair.x, pair.y)));
            const float ms = exp(m - maxes[p]);
            const float2 vs = exp(pair - maxes[p]);
            sums[p] = sums[p]*ms + simd_sum(vs.x + vs.y);
            row[lane] = vs;
            if (lane == 0) {
                scales[r] = ms;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        MF_FA_UNROLL for (ushort h = 0; h < NH; ++h) {
            const float m = scales[h*Q + fm];
            MF_FA_UNROLL for (ushort j = 0; j < OUT; ++j) {
                out[h][j].thread_elements()[0] *= m;
                out[h][j].thread_elements()[1] *= m;
            }
        }
        device const half * pv = v + offset + b*C*S + sg*OUT*8;
        MF_FA_UNROLL for (ushort c = 0; c < C/8; ++c) {
            simdgroup_float8x8 probability[NH];
            MF_FA_UNROLL for (ushort h = 0; h < NH; ++h) {
                simdgroup_load(probability[h], scores + h*Q*C + c*8, C);
            }
            MF_FA_UNROLL for (ushort j = 0; j < OUT; ++j) {
                simdgroup_half8x8 mv;
                if (LANES) {
                    const half2 value = ((device const half2 *)v)[group + mference_attn_lane(c*OUT + j, lane)];
                    mv.thread_elements()[0] = value.x;
                    mv.thread_elements()[1] = value.y;
                } else {
                    simdgroup_load(mv, pv + c*8*S + j*8, S);
                }
                MF_FA_UNROLL for (ushort h = 0; h < NH; ++h) {
                    simdgroup_multiply_accumulate(out[h][j], probability[h], mv, out[h][j]);
                }
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
        MF_FA_UNROLL for (ushort p = 0; p < NR; ++p) {
            scales[sg + p*SG] = sums[p] == 0.0f ? 0.0f : 1.0f/sums[p];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (start + fm < uint(a.ne01)) {
        MF_FA_UNROLL for (ushort h = 0; h < NH; ++h) {
            const float norm = scales[h*Q + fm];
            device float2 * o = dst + ((start + fm)*uint(a.ne1) + head+h)*(D/2) + sg*OUT*4 + fn/2;
            MF_FA_UNROLL for (ushort j = 0; j < OUT; ++j) {
                o[j*4] = float2(out[h][j].thread_elements()[0], out[h][j].thread_elements()[1])*norm;
            }
        }
    }
}
#undef MF_FA_UNROLL

typedef decltype(kernel_mference_attn<512, 512, 2, 0>) mference_attn_t;
template [[host_name("kernel_flash_attn_ext_f16_gemma_global_h2")]]    kernel mference_attn_t kernel_mference_attn<512,  512, 2,  0>;
template [[host_name("kernel_flash_attn_ext_f16_gemma_local_h2")]]     kernel mference_attn_t kernel_mference_attn<256, 2048, 2,  2>;
template [[host_name("kernel_flash_attn_ext_f16_minicpm_h4")]]         kernel mference_attn_t kernel_mference_attn<128,  256, 4, 16>;
template [[host_name("kernel_flash_attn_ext_f16_minicpm_packed_h4")]]  kernel mference_attn_t kernel_mference_attn<128,  128, 4, 16>;
template [[host_name("kernel_flash_attn_ext_f16_minicpm_lanes_h2")]] kernel mference_attn_t kernel_mference_attn<128, 256, 2, 16, true>;
template [[host_name("kernel_flash_attn_ext_f16_k2_h4")]]            kernel mference_attn_t kernel_mference_attn<128, 1024, 4, 4>;
template [[host_name("kernel_flash_attn_ext_f16_k2_packed_h4")]]     kernel mference_attn_t kernel_mference_attn<128,  128, 4, 4>;
template [[host_name("kernel_flash_attn_ext_f16_k2_lanes_h2")]]      kernel mference_attn_t kernel_mference_attn<128, 1024, 2, 4, true>;
template [[host_name("kernel_flash_attn_ext_f16_gemma_lanes_d512")]] kernel mference_attn_t kernel_mference_attn<512, 512, 2, 0, true>;
template [[host_name("kernel_flash_attn_ext_f16_gemma_lanes_d256")]] kernel mference_attn_t kernel_mference_attn<256, 2048, 2, 2, true>;
