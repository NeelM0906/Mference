#include "common.h"
#include "dequantize.h"

// The simdgroup Q4_K/Q5_K/Q6_K kernels already convert each activation
// to half. Stage the same conversion once for all output row blocks.
kernel void kernel_mul_mm_cast_f32_f16(
        constant uint       & n16,
        device const float4 * src,
        device       half4  * dst,
        uint gid [[thread_position_in_grid]]) {
    if (gid >= n16) {
        return;
    }
    for (uint i = 4*gid; i < 4*gid + 4; ++i) {
        dst[i] = half4(src[i]);
    }
}

// Pack a 32x64 tile into eight 32x8 blocks, contiguous along K for
// each 32-row strip. Each lane gets four half pairs per block. Store W
// transposed and X as-is, keeping the original dequantization and casts.
template<bool weights, typename Q, void (*unpack)(device const Q *, short, thread half4x4 &)>
kernel void kernel_mul_mm_pack(
        constant uint2     & shape,
        device const uchar * src,
        device half2x4     * dst,
        uint group [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint K = shape.x;
    threadgroup half4x4 storage[128];
    threadgroup half * tile = (threadgroup half *) storage;
    const uint row = (group/(K/64))*32 + tid/4;
    const uint k = (group%(K/64))*64 + (tid%4)*16;

    half4x4 v;
    if (weights) {
        constexpr ushort count = is_same<Q, block_q8_0>::value ? 32 : 256;
        unpack((device const Q *) src + row*(K/count) + k/count, (k/16)%(count/16), v);
    } else {
        v = half4x4(*(device const float4x4 *)((device const float *) src + min(row, shape.y - 1)*K + k));
    }

    storage[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Let Metal select the lane map for both staging and multiplication.
    FOR_UNROLL (short p = 0; p < 2; ++p) {
        const ushort j = 2*sg + p;
        half2x4 data;
        FOR_UNROLL (short i = 0; i < 4; ++i) {
            simdgroup_half8x8 block8;
            simdgroup_load(block8, tile + 8*i*64 + j*8, 64, 0, weights);
            data[i/2][(i%2)*2 + 0] = block8.thread_elements()[0];
            data[i/2][(i%2)*2 + 1] = block8.thread_elements()[1];
        }
        dst[(group*8 + j)*32 + lane] = data;
    }
}

typedef decltype(kernel_mul_mm_pack<true, block_q4_K, dequantize_q4_K>) kernel_mul_mm_pack_t;
template [[host_name("kernel_mul_mm_pack_q4_K")]] kernel kernel_mul_mm_pack_t kernel_mul_mm_pack<true,  block_q4_K, dequantize_q4_K>;
template [[host_name("kernel_mul_mm_pack_q5_K")]] kernel kernel_mul_mm_pack_t kernel_mul_mm_pack<true,  block_q5_K, dequantize_q5_K>;
template [[host_name("kernel_mul_mm_pack_q6_K")]] kernel kernel_mul_mm_pack_t kernel_mul_mm_pack<true,  block_q6_K, dequantize_q6_K>;
template [[host_name("kernel_mul_mm_pack_q8_0")]] kernel kernel_mul_mm_pack_t kernel_mul_mm_pack<true,  block_q8_0, dequantize_q8_0>;
template [[host_name("kernel_mul_mm_pack_f32_rows")]]  kernel kernel_mul_mm_pack_t kernel_mul_mm_pack<false, block_q4_K, dequantize_q4_K>;

// Each SIMD group computes 32 rows by 8*N tokens. A partial token strip
// needs only its populated 8-token fragments. K order and float accumulation
// are the same for every width.
template<ushort N>
inline void mul_mm_packed_strip(
        uint K, uint M, uint tokens, uint row, uint col, ushort lane,
        device const half2x4 * a, device const half2x4 * b,
        device float * output, threadgroup float * tail) {
    simdgroup_float8x8 acc[4*N];
    FOR_UNROLL (short i = 0; i < 4*N; ++i) {
        acc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    }

    for (uint k = 0; k < K/8; k += 4) {
        FOR_UNROLL (short j = 0; j < 4; ++j) {
            const half2x4 wa = a[(k + j)*32];
            const half2x4 xb = b[(k + j)*32];
            simdgroup_half8x8 ma[4], mb[N];
            FOR_UNROLL (short i = 0; i < 4; ++i) {
                ma[i].thread_elements()[0] = wa[i/2][2*(i%2) + 0];
                ma[i].thread_elements()[1] = wa[i/2][2*(i%2) + 1];
            }
            FOR_UNROLL (short i = 0; i < N; ++i) {
                mb[i].thread_elements()[0] = xb[i/2][2*(i%2) + 0];
                mb[i].thread_elements()[1] = xb[i/2][2*(i%2) + 1];
            }
            FOR_UNROLL (short i = 0; i < 4*N; ++i) {
                simdgroup_multiply_accumulate(acc[i], mb[i/4], ma[i%4], acc[i]);
            }
        }
    }

    FOR_UNROLL (short i = 0; i < 4*N; ++i) {
        const uint t = col + 8*(i/4);
        const uint m = row + 8*(i%4);
        if (t + 8 <= tokens) {
            simdgroup_store(acc[i], output + m + t*M, M, 0, false);
        } else {
            simdgroup_store(acc[i], tail, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            FOR_UNROLL (short z = 0; z < 2; ++z) {
                const ushort id = lane + z*32;
                if (t + id/8 < tokens) {
                    output[(t + id/8)*M + m + id%8] = tail[id];
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void kernel_mul_mm_packed_f16_rows(
        constant ggml_metal_kargs_mul_mm & args,
        device const half2x4 * weights,
        device const half2x4 * input,
        device float         * output,
        uint2 group [[threadgroup_position_in_grid]],
        uint2 grid [[threadgroups_per_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort groups [[simdgroups_per_threadgroup]]) {
    // Two rows of the existing 64x64 grid cover 128 rows. Give all four
    // SIMD groups the same 32-token strip to keep their workloads balanced.
    // A final unpaired row retains the two-by-two mapping.
    const uint K = args.ne00;
    const uint M = args.ne0;
    const uint tokens = args.ne1;
    uint row, col;
    if (groups == 1) {
        // Distribute short prompts in independent 32-row strips.
        row = group.y*32;
        col = group.x*32;
    } else if ((group.y/2)*2 + 1 < grid.y) {
        // Lay out active groups consecutively. When the last 64-token
        // tile has at most 32 tokens, all unused groups land at the end.
        const uint strips = (tokens + 31)/32;
        const uint block = group.y*grid.x + group.x;
        if (block >= (grid.y/2)*strips) {
            return;
        }
        row = (block/strips)*128 + sg*32;
        col = (block%strips)*32;
    } else {
        row = group.y*64 + (sg%2)*32;
        col = group.x*64 + (sg/2)*32;
        if (col >= tokens) {
            return;
        }
    }

    device const half2x4 * a = weights + row*(K/8) + lane;
    device const half2x4 * b = input   + col*(K/8) + lane;
    threadgroup float storage[4*64];
    threadgroup float * tail = storage + sg*64;
    switch ((tokens - col + 7)/8) {
        case 1:  mul_mm_packed_strip<1>(K, M, tokens, row, col, lane, a, b, output, tail); break;
        case 2:  mul_mm_packed_strip<2>(K, M, tokens, row, col, lane, a, b, output, tail); break;
        case 3:  mul_mm_packed_strip<3>(K, M, tokens, row, col, lane, a, b, output, tail); break;
        default: mul_mm_packed_strip<4>(K, M, tokens, row, col, lane, a, b, output, tail); break;
    }
}

// One SIMD group dequantizes 8 or 16 rows and reuses the packed activations.
// Each lane still writes 16 half values. Half as many rows expose twice
// as many groups and advance twice as far in K with the same FP32 sums.
template<typename Q, void (*decode)(device const Q *, short, thread half4x4 &), ushort R, ushort N>
inline void mul_mm_short_strip(
    uint K, uint M, uint T, uint m, uint t, ushort lane,
    device const Q *qw, device const half2x4 *x, device float *output,
    threadgroup half4x4 *stage, threadgroup float *tmp) {
    constexpr ushort step = 64/R;
    simdgroup_float8x8 acc[R*N];
    FOR_UNROLL (short i = 0; i < R*N; ++i) {
        acc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    }
    for (uint k = 0; k < K; k += step) {
        half4x4 v;
        decode(qw + (k/256), (k/16)%16 + (lane%(4/R)), v);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        stage[lane] = v;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        FOR_UNROLL (short h = 0; h < step/8; ++h) {
            simdgroup_half8x8 a[R], b[N];
            FOR_UNROLL (short i = 0; i < R; ++i) {
                simdgroup_load(a[i], (threadgroup half *)stage + i*8*step + h*8, step, 0, true);
            }
            FOR_UNROLL (short z = 0; z < (N+3)/4; ++z) {
                const half2x4 data = x[((t/32+z)*(K/8)+(k/8+h))*32+lane];
                FOR_UNROLL (short i = 0; i < 4; ++i) {
                    if (z*4+i < N) {
                        b[z*4+i].thread_elements()[0] = data[i/2][2*(i%2)];
                        b[z*4+i].thread_elements()[1] = data[i/2][2*(i%2)+1];
                    }
                }
            }
            FOR_UNROLL (short i = 0; i < R*N; ++i) {
                simdgroup_multiply_accumulate(acc[i], b[i/R], a[i%R], acc[i]);
            }
        }
    }
    FOR_UNROLL (short i = 0; i < R*N; ++i) {
        const uint cy = t+8*(i/R), cx = m+8*(i%R);
        if (cy+8 <= T) {
            simdgroup_store(acc[i], output+uint64_t(cy)*M+cx, M, 0, false);
        } else if (cy < T) {
            simdgroup_store(acc[i], tmp, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            FOR_UNROLL (short z = 0; z < 2; ++z) {
                const uint id = lane+z*32;
                if (cy + id/8 < T) {
                    output[uint64_t(cy + id/8)*M + cx + id%8] = tmp[id];
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

template<typename Q, void (*decode)(device const Q *, short, thread half4x4 &), ushort C, ushort R = 2>
kernel void kernel_mul_mm_short(
    constant ggml_metal_kargs_mul_mm &args, device const uchar *weight,
    device const half2x4 *x, device float *output,
    uint2 gp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]) {
    const uint K = args.ne00, M = args.ne0, T = args.ne1;
    static_assert(R == 1 || R == 2, "invalid row tile");
    const uint m = gp.y*(8*R), t = gp.x*C;
    threadgroup half4x4 stage[32];
    threadgroup float tmp[64];
    device const Q *qw = (device const Q *)weight + uint64_t(m+lane/(4/R))*(K/256);
    switch (min(uint(C/8), (T-t+7)/8)) {
        case 1: mul_mm_short_strip<Q, decode, R, 1>(K, M, T, m, t, lane, qw, x, output, stage, tmp); break;
        case 2: mul_mm_short_strip<Q, decode, R, 2>(K, M, T, m, t, lane, qw, x, output, stage, tmp); break;
        case 3: mul_mm_short_strip<Q, decode, R, 3>(K, M, T, m, t, lane, qw, x, output, stage, tmp); break;
        case 4: mul_mm_short_strip<Q, decode, R, 4>(K, M, T, m, t, lane, qw, x, output, stage, tmp); break;
        case 5: mul_mm_short_strip<Q, decode, R, 5>(K, M, T, m, t, lane, qw, x, output, stage, tmp); break;
        case 6: mul_mm_short_strip<Q, decode, R, 6>(K, M, T, m, t, lane, qw, x, output, stage, tmp); break;
        case 7: mul_mm_short_strip<Q, decode, R, 7>(K, M, T, m, t, lane, qw, x, output, stage, tmp); break;
        case 8: mul_mm_short_strip<Q, decode, R, 8>(K, M, T, m, t, lane, qw, x, output, stage, tmp); break;
    }
}

typedef decltype(kernel_mul_mm_short<block_q4_K, dequantize_q4_K, 32>) mul_mm_short_t;
template [[host_name("kernel_mul_mm_short_q4_K")]] kernel mul_mm_short_t kernel_mul_mm_short<block_q4_K, dequantize_q4_K, 64>;
template [[host_name("kernel_mul_mm_short_down_q4_K")]] kernel mul_mm_short_t kernel_mul_mm_short<block_q4_K, dequantize_q4_K, 32>;
template [[host_name("kernel_mul_mm_short_down_q6_K")]] kernel mul_mm_short_t kernel_mul_mm_short<block_q6_K, dequantize_q6_K, 32>;
template [[host_name("kernel_mul_mm_short_q5_K")]] kernel mul_mm_short_t kernel_mul_mm_short<block_q5_K, dequantize_q5_K, 64>;
template [[host_name("kernel_mul_mm_short_down_q5_K")]] kernel mul_mm_short_t kernel_mul_mm_short<block_q5_K, dequantize_q5_K, 32>;
template [[host_name("kernel_mul_mm_short_8_q4_K")]] kernel mul_mm_short_t kernel_mul_mm_short<block_q4_K, dequantize_q4_K, 64, 1>;
template [[host_name("kernel_mul_mm_short_8_q5_K")]] kernel mul_mm_short_t kernel_mul_mm_short<block_q5_K, dequantize_q5_K, 64, 1>;
template [[host_name("kernel_mul_mm_short_8_q6_K")]] kernel mul_mm_short_t kernel_mul_mm_short<block_q6_K, dequantize_q6_K, 64, 1>;

// The low-bit codebook formats use their vector unpackers.
template [[host_name("kernel_mul_mm_short_iq1_s")]]   kernel mul_mm_short_t kernel_mul_mm_short<block_iq1_s,   unpack_iq1_s,   64>;
template [[host_name("kernel_mul_mm_short_iq2_xxs")]] kernel mul_mm_short_t kernel_mul_mm_short<block_iq2_xxs, unpack_iq2_xxs, 64>;
template [[host_name("kernel_mul_mm_short_iq2_xs")]]  kernel mul_mm_short_t kernel_mul_mm_short<block_iq2_xs,  unpack_iq2_xs,  64>;
template [[host_name("kernel_mul_mm_short_iq2_s")]]   kernel mul_mm_short_t kernel_mul_mm_short<block_iq2_s,   unpack_iq2_s,   64>;
template [[host_name("kernel_mul_mm_short_iq3_xxs")]] kernel mul_mm_short_t kernel_mul_mm_short<block_iq3_xxs, unpack_iq3_xxs, 64>;
template [[host_name("kernel_mul_mm_short_iq3_s")]]   kernel mul_mm_short_t kernel_mul_mm_short<block_iq3_s,   unpack_iq3_s,   64>;
template [[host_name("kernel_mul_mm_short_8_iq1_s")]]   kernel mul_mm_short_t kernel_mul_mm_short<block_iq1_s,   unpack_iq1_s,   64, 1>;
template [[host_name("kernel_mul_mm_short_8_iq2_xxs")]] kernel mul_mm_short_t kernel_mul_mm_short<block_iq2_xxs, unpack_iq2_xxs, 64, 1>;
template [[host_name("kernel_mul_mm_short_8_iq2_xs")]]  kernel mul_mm_short_t kernel_mul_mm_short<block_iq2_xs,  unpack_iq2_xs,  64, 1>;
template [[host_name("kernel_mul_mm_short_8_iq2_s")]]   kernel mul_mm_short_t kernel_mul_mm_short<block_iq2_s,   unpack_iq2_s,   64, 1>;
template [[host_name("kernel_mul_mm_short_8_iq3_xxs")]] kernel mul_mm_short_t kernel_mul_mm_short<block_iq3_xxs, unpack_iq3_xxs, 64, 1>;
template [[host_name("kernel_mul_mm_short_8_iq3_s")]]   kernel mul_mm_short_t kernel_mul_mm_short<block_iq3_s,   unpack_iq3_s,   64, 1>;

// Share one unpacked tile of 32 rows between up to 128 tokens. Each of the
// four SIMD groups multiplies its own 32-token strip, read from the packed
// activations. The weights go straight to the lane order of an 8x8 product,
// where lane l holds K = 4*(l/16) + (l/2)%4 of the rows 4*((l/8)%2) + 2*(l%2)
// and the next (mul_mv_mma_lane_fm in mul_mv_mma.metal), so each step of
// eight K takes one vector load per operand. K order, half operands and FP32
// sums are those of kernel_mul_mm. A strip computes only its populated
// 8-token fragments, and a SIMD group past the last token only unpacks.
template<typename Q, void (*unpack)(device const Q *, short, thread half4x4 &)>
kernel void kernel_mul_mm_wide(
        constant ggml_metal_kargs_mul_mm & args,
        device const uchar   * weights,
        device const half2x4 * input,
        device float         * output,
        uint2 group [[threadgroup_position_in_grid]],
        ushort tid  [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg   [[simdgroup_index_in_threadgroup]]) {
    const uint K = args.ne00, M = args.ne0, T = args.ne1;
    const uint m = group.y*32, t = group.x*128 + sg*32;
    const ushort live = t < T ? (min(T - t, 32u) + 7)/8 : 0;
    threadgroup half2x4 tile[256];
    threadgroup float edges[4*64];
    threadgroup float * edge = edges + sg*64;

    // Every thread unpacks 16 of the 64 weights a row contributes per step.
    const ushort row = tid/4, part = tid%4;
    device const Q * w = (device const Q *) weights + uint64_t(m + row)*(K/256);
    const uint64_t x_base = uint64_t(t)*(K/8) + lane;
    threadgroup half * to = (threadgroup half *) tile +
        8*(64*part + 8*((row/4)%2) + (row/2)%2) + 2*(row/8) + row%2;

    simdgroup_float8x8 acc[16];
    FOR_UNROLL (ushort i = 0; i < 16; ++i) {
        acc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    }

    for (uint k = 0; k < K; k += 64) {
        half4x4 v;
        unpack(w + k/256, (k/16)%16 + part, v);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        FOR_UNROLL (ushort i = 0; i < 16; ++i) {
            *(to + 256*(i/8) + 128*((i/4)%2) + 16*(i%4)) = v[i/4][i%4];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Both barriers stay outside, every SIMD group has to reach them.
        if (live > 0) {
            device const half2x4 * x = input + x_base + uint64_t(k)*4;
            FOR_UNROLL (ushort h = 0; h < 8; ++h) {
                const half2x4 wa = tile[h*32 + lane];
                const half2x4 xb = x[h*32];
                simdgroup_half8x8 a[4], b[4];
                FOR_UNROLL (ushort i = 0; i < 4; ++i) {
                    a[i].thread_elements()[0] = wa[i/2][2*(i%2) + 0];
                    a[i].thread_elements()[1] = wa[i/2][2*(i%2) + 1];
                    b[i].thread_elements()[0] = xb[i/2][2*(i%2) + 0];
                    b[i].thread_elements()[1] = xb[i/2][2*(i%2) + 1];
                }
                if (live == 4) {
                    FOR_UNROLL (ushort i = 0; i < 16; ++i) {
                        simdgroup_multiply_accumulate(acc[i], b[i/4], a[i%4], acc[i]);
                    }
                } else {
                    FOR_UNROLL (ushort f = 0; f < 3; ++f) {
                        if (f < live) {
                            FOR_UNROLL (ushort i = 0; i < 4; ++i) {
                                simdgroup_multiply_accumulate(acc[4*f + i], b[f], a[i], acc[4*f + i]);
                            }
                        }
                    }
                }
            }
        }
    }

    FOR_UNROLL (ushort i = 0; i < 16; ++i) {
        const uint ct = t + 8*(i/4), cm = m + 8*(i%4);
        if (ct + 8 <= T) {
            simdgroup_store(acc[i], output + uint64_t(ct)*M + cm, M, 0, false);
        } else if (ct < T) {
            simdgroup_store(acc[i], edge, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            FOR_UNROLL (ushort z = 0; z < 2; ++z) {
                const ushort id = lane + z*32;
                if (ct + id/8 < T) {
                    output[uint64_t(ct + id/8)*M + cm + id%8] = edge[id];
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

typedef decltype(kernel_mul_mm_wide<block_iq3_s, unpack_iq3_s>) mul_mm_wide_t;
template [[host_name("kernel_mul_mm_wide_iq1_s")]]   kernel mul_mm_wide_t kernel_mul_mm_wide<block_iq1_s,   unpack_iq1_s>;
template [[host_name("kernel_mul_mm_wide_iq2_xxs")]] kernel mul_mm_wide_t kernel_mul_mm_wide<block_iq2_xxs, unpack_iq2_xxs>;
template [[host_name("kernel_mul_mm_wide_iq2_xs")]]  kernel mul_mm_wide_t kernel_mul_mm_wide<block_iq2_xs,  unpack_iq2_xs>;
template [[host_name("kernel_mul_mm_wide_iq2_s")]]   kernel mul_mm_wide_t kernel_mul_mm_wide<block_iq2_s,   unpack_iq2_s>;
template [[host_name("kernel_mul_mm_wide_iq3_xxs")]] kernel mul_mm_wide_t kernel_mul_mm_wide<block_iq3_xxs, unpack_iq3_xxs>;
template [[host_name("kernel_mul_mm_wide_iq3_s")]]   kernel mul_mm_wide_t kernel_mul_mm_wide<block_iq3_s,   unpack_iq3_s>;

constant bool    FC_mul_mm_bc_inp       [[function_constant(FC_MUL_MM + 0)]];
constant bool    FC_mul_mm_bc_out       [[function_constant(FC_MUL_MM + 1)]];
constant short   FC_mul_mm_ne12         [[function_constant(FC_MUL_MM + 2)]];
constant short   FC_mul_mm_ne13         [[function_constant(FC_MUL_MM + 3)]];
constant short   FC_mul_mm_r2           [[function_constant(FC_MUL_MM + 4)]];
constant short   FC_mul_mm_r3           [[function_constant(FC_MUL_MM + 5)]];
constant int32_t FC_mul_mm_id_map0_ne02 [[function_constant(FC_MUL_MM + 7)]];

// each block_q contains 16*nl weights

// token-tile height of kernel_mul_mm (src1 rows per threadgroup): 32 (default, upstream) or 64.
// A tuning-table knob (ggml-metal-tuning): 64 halves the per-flop cost of the weight
// dequantization and of the threadgroup loads, at twice the accumulator registers.
constant short   FC_mul_mm_nr1_         [[function_constant(FC_MUL_MM + 8)]];
constant short   FC_mul_mm_nr1 = is_function_constant_defined(FC_mul_mm_nr1_) ? FC_mul_mm_nr1_ : 32;

// grid order of kernel_mul_mm_id: false (default, upstream) = (entry tile, weight-row block),
// true = (weight-row block, entry tile). Tile-major keeps a tile's src1 rows and its expert's
// weights cache-resident across the row blocks that run next to each other; it matters once
// src1 (down: [K, n_expert_used, n_tokens] f32) outgrows the system cache. Exact: only the
// order in which threadgroups run changes.
constant bool    FC_mul_mm_id_tm_       [[function_constant(FC_MUL_MM + 9)]];
constant bool    FC_mul_mm_id_tm = is_function_constant_defined(FC_mul_mm_id_tm_) ? FC_mul_mm_id_tm_ : false;

template<
    typename S0, typename S1,
    typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread typename value_type_4x4<S0>::type &),
    typename T0, typename T1>
kernel void kernel_mul_mm(
        constant ggml_metal_kargs_mul_mm & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    using S0_4x4 = typename value_type_4x4<S0>::type;
    using S0_8x8 = typename value_type_8x8<S0>::type;
    using S1_2x4 = typename value_type_2x4<S1>::type;
    using S1_8x8 = typename value_type_8x8<S1>::type;
    using T0_4x4 = typename value_type_4x4<T0>::type;
    using T1_2x4 = typename value_type_2x4<T1>::type;

    constexpr int NR0 = 64;
    const     int NR1 = FC_mul_mm_nr1;   // 32 or 64

    constexpr int NK  = 32;
    constexpr int NL0 = NK/16;
    constexpr int NL1 = NK/8;

    // per simdgroup: NMB 8x8 blocks of src1 rows (NR1/2 rows), NMC = 4*NMB accumulators
    const short NMB = NR1/16;
    const short NMC = 4*NMB;
    const short NBY = NR1/8;             // 8-row blocks of src1 per K chunk in sb

    threadgroup S0 * sa = (threadgroup S0 *)(shmem);
    threadgroup S1 * sb = (threadgroup S1 *)(shmem + NR0*NK*sizeof(S0));

    const int im = tgpig.z;
    const int r0 = tgpig.y*NR0;
    const int r1 = tgpig.x*NR1;

    const short nr0 = (args.ne0 - r0 < NR0) ? (args.ne0 - r0) : NR0;
    const short nr1 = (args.ne1 - r1 < NR1) ? (args.ne1 - r1) : NR1;

    // a thread shouldn't load data outside of the matrix
    const short lr0 = ((short)tiitg/NL0) < nr0 ? ((short)tiitg/NL0) : nr0 - 1; // 0 .. 63
    const short lr1a = ((short)tiitg/NL1);                                     // 0 .. 31
    const short lr1 = lr1a < nr1 ? lr1a : nr1 - 1;
    const short lr1b = (lr1a + 32) < nr1 ? (lr1a + 32) : nr1 - 1;            // NR1 == 64 only

    const short il0 = (tiitg % NL0);

    short il = il0;

    const int i12 = im % FC_mul_mm_ne12;
    const int i13 = im / FC_mul_mm_ne12;

    const uint64_t offset0 = (i12/FC_mul_mm_r2)*args.nb02 + (i13/FC_mul_mm_r3)*args.nb03;
    const short    offset1 = il0/nl;

    device const block_q * x = (device const block_q *)(src0 + args.nb01*(r0 + lr0) + offset0) + offset1;

    const short iy = 8*(tiitg % NL1);

    device const T1 * y = (device const T1 *)(src1
        + args.nb13*i13
        + args.nb12*i12
        + args.nb11*(r1 + lr1)
        + args.nb10*iy);

    device const T1 * y2 = (device const T1 *)(src1
        + args.nb13*i13
        + args.nb12*i12
        + args.nb11*(r1 + lr1b)
        + args.nb10*iy);

    S0_8x8 ma[4];
    S1_8x8 mb[4];

    simdgroup_float8x8 mc[16];

    for (short i = 0; i < NMC; i++){
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    }

    for (int loop_k = 0; loop_k < args.ne00; loop_k += NK) {
        // load data and store to threadgroup memory
        if (is_same<T0_4x4, block_q>::value && FC_mul_mm_bc_inp) {
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // no need for dequantization
            for (short i = 0; i < 16; i++) {
                const short sx = 2*il0 + i/8;
                const short sy = (tiitg/NL0)/8;

                const short lx = (tiitg/NL0)%8;
                const short ly = i%8;

                const short ib = 8*sx + sy;

                *(sa + 64*ib + 8*ly + lx) = loop_k + 16*il + i < args.ne00 ? (S0) *((device T0 *) x + i) : 0;
            }
        } else {
            S0_4x4 temp_a;
            dequantize_func(x, il, temp_a);

            threadgroup_barrier(mem_flags::mem_threadgroup);

            FOR_UNROLL (short i = 0; i < 16; i++) {
                const short sx = 2*il0 + i/8;
                const short sy = (tiitg/NL0)/8;

                const short lx = (tiitg/NL0)%8;
                const short ly = i%8;

                const short ib = 8*sx + sy;

                *(sa + 64*ib + 8*ly + lx) = temp_a[i/4][i%4];
            }
        }

        for (short h = 0; h < NR1/32; ++h) {
            device const T1 * yh = h == 0 ? y : y2;

            const short sx = (tiitg%NL1);
            const short sy = (tiitg/NL1)/8 + 4*h;
            const short ly = (tiitg/NL1)%8;
            const short ib = NBY*sx + sy;

            if (FC_mul_mm_bc_inp) {
                for (short i = 0; i < 8; ++i) {
                    *(sb + 64*ib + 8*ly + i) = loop_k + iy + i < args.ne00 ? (S1) *((device T1 *) yh + i) : 0;
                }
            } else {
                *(threadgroup S1_2x4 *)(sb + 64*ib + 8*ly) = (S1_2x4)(*((device T1_2x4 *) yh));
            }
        }

        il = (il + 2 < nl) ? il + 2 : il % 2;
        x  = (il < 2) ? x + (2 + nl - 1)/nl : x;

        y  += NK;
        y2 += NK;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // load matrices from threadgroup memory and conduct outer products
        threadgroup const S0 * lsma = (sa + 4*64*(sgitg%2));
        threadgroup const S1 * lsmb = (sb + NMB*64*(sgitg/2));

        FOR_UNROLL (short ik = 0; ik < NK/8; ik++) {
            simdgroup_barrier(mem_flags::mem_none);

            FOR_UNROLL (short i = 0; i < 4; i++) {
                simdgroup_load(ma[i], lsma + 64*i, 8, 0, false);
            }

            simdgroup_barrier(mem_flags::mem_none);

            for (short i = 0; i < NMB; i++) {
                simdgroup_load(mb[i], lsmb + 64*i, 8, 0, false);
            }

            simdgroup_barrier(mem_flags::mem_none);

            for (short i = 0; i < NMC; i++){
                simdgroup_multiply_accumulate(mc[i], mb[i/4], ma[i%4], mc[i]);
            }

            lsma += 8*64;
            lsmb += NBY*64;
        }
    }

    if (!FC_mul_mm_bc_out || (r0 + NR0 <= args.ne0 && r1 + NR1 <= args.ne1)) {
        // if no bounds checks on the output are needed, we can directly write to device memory
        device float * C = (device float *) dst +
            (r0 + 32*(sgitg &  1)) + \
            (uint64_t) (r1 + (NR1/2)*(sgitg >> 1))*args.ne0 + (uint64_t) im*args.ne1*args.ne0;

        for (short i = 0; i < NMC; i++) {
            simdgroup_store(mc[i], C + 8*(i%4) + (uint64_t) 8*args.ne0*(i/4), args.ne0, 0, false);
        }
    } else {
        // block is smaller than 64xNR1, we should avoid writing data outside of the matrix
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup float * temp_str = ((threadgroup float *) shmem) + 32*(sgitg&1) + ((NR1/2)*(sgitg >> 1))*NR0;

        for (short i = 0; i < NMC; i++) {
            simdgroup_store(mc[i], temp_str + 8*(i%4) + 8*NR0*(i/4), NR0, 0, false);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgitg == 0) {
            for (int j = tiitg; j < nr1; j += 32) {
                device float  * D  = (device float  *) dst + r0 + (uint64_t) (r1 + j)*args.ne0 + (uint64_t) im*args.ne1*args.ne0;
                device float4 * D4 = (device float4 *) D;

                threadgroup float  * C  = ((threadgroup float *) shmem) + j*NR0;
                threadgroup float4 * C4 = (threadgroup float4 *) C;

                int i = 0;
                for (; i < nr0/4; i++) {
                    *(D4 + i) = *(C4 + i);
                }

                i *= 4;
                for (; i < nr0; i++) {
                    *(D + i) = *(C + i);
                }
            }
        }
    }
}

// One thread per expert, striding over route slots instead of scanning
// every slot once per expert. Temporary order within one expert may vary.
// The original route position determines both the activation and the
// destination, including for duplicate IDs. Skipped IDs stay on the
// existing zeroing path. A single threadgroup owns the whole histogram.
template<uint width>
kernel void kernel_mul_mm_id_histogram_impl(
        constant ggml_metal_kargs_mul_mm_id_map0 & args,
        device const char * ids,
        device uint * tiles,
        device int * routes,
        threadgroup atomic_uint * counts [[threadgroup(0)]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort nt [[threads_per_threadgroup]]) {
    const uint total = uint(args.ne21)*args.ne20;
    atomic_store_explicit(counts + tid, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < total; i += nt) {
        const int expert = ((device const int *)(ids + args.nb21*(i/args.ne20)))[i%args.ne20];
        if (uint(expert) < nt) {
            atomic_fetch_add_explicit(counts + expert, 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        uint base = 0, tile = 0;
        for (uint e = 0; e < nt; ++e) {
            const uint n = atomic_load_explicit(counts + e, memory_order_relaxed);
            atomic_store_explicit(counts + e, base, memory_order_relaxed);
            for (uint j = 0; j < n; j += width) {
                tiles[1 + 3*tile    ] = e;
                tiles[1 + 3*tile + 1] = base + j;
                tiles[1 + 3*tile + 2] = min(n - j, width);
                ++tile;
            }
            base += n;
        }
        tiles[0] = tile;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < total; i += nt) {
        const int expert = ((device const int *)(ids + args.nb21*(i/args.ne20)))[i%args.ne20];
        if (uint(expert) < nt) {
            const uint slot = atomic_fetch_add_explicit(counts + expert, 1u, memory_order_relaxed);
            routes[slot] = int(i);
        }
    }
}

typedef decltype(kernel_mul_mm_id_histogram_impl<32>) mul_mm_id_histogram_t;
template [[host_name("kernel_mul_mm_id_histogram")]]          kernel mul_mm_id_histogram_t kernel_mul_mm_id_histogram_impl<32>;
template [[host_name("kernel_mul_mm_id_histogram_minicpm")]] kernel mul_mm_id_histogram_t kernel_mul_mm_id_histogram_impl<64>;

// One SIMD group covers 16 or 32 output rows. MiniCPM5's 16-of-160
// routing fills 64-entry tiles. Swift-Qwen4 uses 8 of 256 experts and
// often has only a few tokens per expert. Avoid empty matrix products
// by selecting the smallest 8/16/32-entry strip that fits. All widths
// preserve the original dequantizer, half conversion and FP32 K order.
template<ushort K, ushort N, typename Q, void (*unpack)(device const Q *, short, thread half4x4 &), ushort DK = 32>
inline void mul_mm_id_routed_prefill(
        device const Q * weights,
        device const half * inputs,
        device const uint * tile,
        device const int * routes,
        device float * outputs,
        threadgroup half * scratch,
        uint column, ushort tid, ushort lane, ushort sg) {
    constexpr ushort M = K == 512 ? 2048 : 512;
    constexpr ushort top = is_same<Q, block_q4_K>::value ? 16 : 8;
    constexpr ushort R = N <= 16 ? N / 8 : N / 16;
    // Both layouts unpack 2,048 weights per group and visit K in the same order.
    constexpr ushort W = 2048/DK;
    constexpr ushort C = N <= 16 ? W/32 : W/16;
    constexpr ushort step = N*DK/128;
    constexpr ushort parts = step > 8 ? step/8 : 1;
    using X = typename conditional<step == 2, half2, typename conditional<step == 4, half4, half2x4>::type>::type;
    const ushort count = tile[2];
    routes += tile[1];
    const ushort wl = tid/(DK/16), ws = 16*(tid%(DK/16));
    const ushort xl = tid/(128/N), xs = (tid%(128/N))*step;
    const int route = routes[min(xl, ushort(count - 1))];
    device const half * x = inputs + (K == 512 ? route : route/top)*K + xs;
    device const Q * w = weights + (tile[0]*M + column + wl)*(K/256);
    const ushort gx = N <= 16 ? 0 : (sg/2)*(N/2), gw = (sg%(W/(8*C)))*8*C;
    threadgroup half * left = scratch;
    threadgroup half * right = scratch + 2048;
    simdgroup_float8x8 acc[C*R];
    FOR_UNROLL (ushort i = 0; i < C*R; i++) {
        acc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    }

    for (ushort k = 0; k < K; k += DK) {
        half4x4 f;
        unpack(w + k/256, (k%256 + ws)/16, f);
        X b[parts];
        FOR_UNROLL (ushort j = 0; j < parts; j++) {
            b[j] = *(device const X *)(x + k + 8*j);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        FOR_UNROLL (ushort i = 0; i < 16; i++) {
            // Keep lane address arithmetic in 16 bits. The weight tile has 2048 elements.
            const ushort offset = ((ws+i)/8)*W*8 + (wl/8)*64 + 8*(i%8) + wl%8;
            left[offset] = f[i/4][i%4];
        }
        FOR_UNROLL (ushort j = 0; j < parts; j++) {
            *(threadgroup X *)(right + (xs/8 + j)*N*8 + xl*8 + xs%8) = b[j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (gx < count) {
            FOR_UNROLL (ushort j = 0; j < DK/8; j++) {
                simdgroup_half8x8 a[C], d[R];
                FOR_UNROLL (ushort i = 0; i < C; i++) {
                    simdgroup_load(a[i], left + j*W*8 + gw*8 + i*64, 8, 0, false);
                }
                FOR_UNROLL (ushort i = 0; i < R; i++) {
                    simdgroup_load(d[i], right + j*N*8 + gx*8 + i*64, 8, 0, false);
                }
                FOR_UNROLL (ushort i = 0; i < C*R; i++) {
                    simdgroup_multiply_accumulate(acc[i], d[i/C], a[i%C], acc[i]);
                }
            }
        }
    }

    const ushort u = 4*(lane/16) + (lane/2)%4;
    const ushort v = 4*((lane/8)%2) + 2*(lane%2);
    FOR_UNROLL (ushort j = 0; j < R; j++) {
        const ushort t = gx + 8*j + u;
        if (t < count) {
            device float * dest = outputs + routes[t]*M + column + gw + v;
            FOR_UNROLL (ushort i = 0; i < C; i++) {
                *(device float2 *)(dest + 8*i) = float2(acc[j*C+i].thread_elements()[0], acc[j*C+i].thread_elements()[1]);
            }
        }
    }
}


template<ushort K, typename Q, void (*unpack)(device const Q *, short, thread half4x4 &)>
kernel void kernel_mul_mm_id_routed_prefill(
        constant ggml_metal_kargs_mul_mm_id & args,
        device const Q * weights,
        device const half * inputs,
        device const uint * tiles,
        device const int * routes,
        device float * outputs,
        threadgroup half * scratch [[threadgroup(0)]],
        uint2 group [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    if (group.y >= tiles[0]) {
        return;
    }
    device const uint * tile = tiles + 1 + 3*group.y;
    const bool mini = is_same<Q, block_q4_K>::value;
    if (!mini && tile[2] <= 8) {
        mul_mm_id_routed_prefill<K, 8, Q, unpack>(weights, inputs, tile, routes, outputs, scratch, group.x*64, tid, lane, sg);
    } else if (!mini && tile[2] <= 16) {
        mul_mm_id_routed_prefill<K, 16, Q, unpack>(weights, inputs, tile, routes, outputs, scratch, group.x*64, tid, lane, sg);
    } else if (!mini || tile[2] <= 32) {
        mul_mm_id_routed_prefill<K, 32, Q, unpack>(weights, inputs, tile, routes, outputs, scratch, group.x*64, tid, lane, sg);
    } else {
        mul_mm_id_routed_prefill<K, 64, Q, unpack>(weights, inputs, tile, routes, outputs, scratch, group.x*64, tid, lane, sg);
    }
}

typedef decltype(kernel_mul_mm_id_routed_prefill<2048, block_q4_K, dequantize_q4_K>) mul_mm_id_routed_q4_K_t;
template [[host_name("kernel_mul_mm_id_q4_K_minicpm_up")]] kernel mul_mm_id_routed_q4_K_t kernel_mul_mm_id_routed_prefill<2048, block_q4_K, dequantize_q4_K>;
template [[host_name("kernel_mul_mm_id_q4_K_minicpm_down")]] kernel mul_mm_id_routed_q4_K_t kernel_mul_mm_id_routed_prefill<512, block_q4_K, dequantize_q4_K>;
typedef decltype(kernel_mul_mm_id_routed_prefill<2048, block_iq2_s, dequantize_iq2_s>) mul_mm_id_routed_iq2_s_t;
template [[host_name("kernel_mul_mm_id_iq2_s_swift_up")]] kernel mul_mm_id_routed_iq2_s_t kernel_mul_mm_id_routed_prefill<2048, block_iq2_s, dequantize_iq2_s>;
typedef decltype(kernel_mul_mm_id_routed_prefill<512, block_iq3_s, dequantize_iq3_s>) mul_mm_id_routed_iq3_s_t;
template [[host_name("kernel_mul_mm_id_iq3_s_swift_down")]] kernel mul_mm_id_routed_iq3_s_t kernel_mul_mm_id_routed_prefill<512, block_iq3_s, dequantize_iq3_s>;
typedef decltype(kernel_mul_mm_id_routed_prefill<2048, block_iq3_xxs, dequantize_iq3_xxs>) mul_mm_id_routed_iq3_xxs_t;
template [[host_name("kernel_mul_mm_id_iq3_xxs_swift_up")]] kernel mul_mm_id_routed_iq3_xxs_t kernel_mul_mm_id_routed_prefill<2048, block_iq3_xxs, dequantize_iq3_xxs>;
template [[host_name("kernel_mul_mm_id_iq3_xxs_swift_down")]] kernel mul_mm_id_routed_iq3_xxs_t kernel_mul_mm_id_routed_prefill<512, block_iq3_xxs, dequantize_iq3_xxs>;

// Each group writes the same 64 columns as the original Swift projection.
// Below 17 routes, trade half the columns for twice the K per iteration.
// The first barrier of the next slab precedes every overwrite of scratch.
kernel void kernel_mul_mm_id_iq2_s_swift_up_k64_paired(
        constant ggml_metal_kargs_mul_mm_id & args,
        device const block_iq2_s * weights,
        device const half * inputs,
        device const uint * tiles,
        device const int * routes,
        device float * outputs,
        threadgroup half * scratch [[threadgroup(0)]],
        uint2 group [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    if (group.y >= tiles[0]) {
        return;
    }
    device const uint * tile = tiles + 1 + 3*group.y;
    const uint column = group.x*64;
    if (tile[2] <= 16) {
        for (uint i = 0; i < 64; i += 32) {
            if (tile[2] <= 8) {
                mul_mm_id_routed_prefill<2048, 8, block_iq2_s, dequantize_iq2_s, 64>(weights, inputs, tile, routes, outputs, scratch, column + i, tid, lane, sg);
            } else {
                mul_mm_id_routed_prefill<2048, 16, block_iq2_s, dequantize_iq2_s, 64>(weights, inputs, tile, routes, outputs, scratch, column + i, tid, lane, sg);
            }
        }
    } else {
        mul_mm_id_routed_prefill<2048, 32, block_iq2_s, dequantize_iq2_s>(weights, inputs, tile, routes, outputs, scratch, column, tid, lane, sg);
    }
}

template<short ne20> // n_expert_used
kernel void kernel_mul_mm_id_map0(
        constant ggml_metal_kargs_mul_mm_id_map0 & args,
        device  const char * src2,
        device        char * htpe,
        device        char * hids,
        threadgroup   char * shmem [[threadgroup(0)]],
        ushort tpitg[[thread_position_in_threadgroup]],
        ushort   ntg[[threads_per_threadgroup]]) {
    const short ide = tpitg; // expert id

    // per expert: entry count (pass 1), replaced by the base offset of the slice (pass 2)
    threadgroup uint32_t * cnt = (threadgroup uint32_t *) (shmem);
    threadgroup uint32_t * bas = cnt + FC_mul_mm_id_map0_ne02;

    // staging of the ids of ntg tokens
    threadgroup uint16_t * sids = (threadgroup uint16_t *) (bas + FC_mul_mm_id_map0_ne02);

    // pass 1: count the entries of this expert - every occurrence of this expert within the
    // ids is an entry (duplicate ids produce multiple entries for the same token)
    uint32_t n_all = 0;

    for (int i21 = 0; i21 < args.ne21; i21 += ntg) { // n_tokens
        if (i21 + tpitg < args.ne21) {
            device const int32_t * src2_i32 = (device const int32_t *) (src2 + (i21 + tpitg)*args.nb21);

            // 0xFFFF marks a skipped slot, it never matches an expert since ne02 fits in a threadgroup
            FOR_UNROLL (short i20 = 0; i20 < ne20; i20++) {
                const int32_t id = src2_i32[i20];
                sids[tpitg*ne20 + i20] = id == -1 ? 0xFFFF : (uint16_t) id;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (short t = 0; t < ntg; t++) {
            if (i21 + t >= args.ne21) {
                break;
            }

            threadgroup const uint16_t * sids_t = sids + t*ne20;

            FOR_UNROLL (short i20 = 0; i20 < ne20; i20++) {
                n_all += sids_t[i20] == ide;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    cnt[ide] = n_all;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // exclusive prefix sum over the counts: the entries of this expert start at bas[ide] -
    // every slice is padded by one entry for the uniform dummy store of pass 2 - and emit the
    // entry tile descriptors of kernel_mul_mm_id: (expert, first entry, valid rows) per tile
    if (tpitg == 0) {
        constexpr uint32_t NTILE = 32; // must match NR1 of kernel_mul_mm_id

        uint32_t base = 0;
        uint32_t tile = 0;

        device uint32_t * tpe_u32 = (device uint32_t *) (htpe);

        for (int e = 0; e < FC_mul_mm_id_map0_ne02; ++e) {
            const uint32_t n = cnt[e];

            bas[e] = base;

            for (uint32_t k = 0; k < n; k += NTILE) {
                tpe_u32[1 + 3*tile    ] = e;
                tpe_u32[1 + 3*tile + 1] = base + k;
                tpe_u32[1 + 3*tile + 2] = n - k < NTILE ? n - k : NTILE;

                tile++;
            }

            base += n + 1;
        }

        tpe_u32[0] = tile;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // pass 2: write the entries of this expert into its slice of the compact list
    device int32_t * ids_i32 = (device int32_t *) (hids);

    uint32_t ient = bas[ide];

    for (int i21 = 0; i21 < args.ne21; i21 += ntg) { // n_tokens
        if (i21 + tpitg < args.ne21) {
            device const int32_t * src2_i32 = (device const int32_t *) (src2 + (i21 + tpitg)*args.nb21);

            FOR_UNROLL (short i20 = 0; i20 < ne20; i20++) {
                sids[tpitg*ne20 + i20] = src2_i32[i20];
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (short t = 0; t < ntg; t++) {
            if (i21 + t >= args.ne21) {
                break;
            }

            threadgroup const uint16_t * sids_t = sids + t*ne20;

            short first = -1;
            short n_ents = 0;

            FOR_UNROLL (short i20 = 0; i20 < ne20; i20++) {
                const short hit = sids_t[i20] == ide;

                first = hit && first < 0 ? i20 : first;
                n_ents += hit;
            }

            // one store per token for every thread, regardless of the match - conditional
            // stores of the divergent lanes are very slow - the dummy value of the tokens
            // without a match lands on the padding slot of this slice and is never read
            ids_i32[ient] = first >= 0 ? (i21 + t)*ne20 + first : 0;

            if (n_ents > 1) {
                // duplicate ids: the remaining matches of this token
                short j = 1;

                FOR_UNROLL (short i20 = 0; i20 < ne20; i20++) {
                    if (sids_t[i20] == ide && i20 != first) {
                        ids_i32[ient + j] = (i21 + t)*ne20 + i20;
                        j += 1;
                    }
                }
            }

            ient += n_ents;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// kernel_mul_mm_id only writes the rows that an expert owns, so the skipped rows are zeroed here
kernel void kernel_mul_mm_id_zero(
        constant ggml_metal_kargs_mul_mm_id_zero & args,
        device const char * src2,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int i20 = tgpig.x; // slot
    const int i21 = tgpig.y; // token

    const int32_t id = ((device const int32_t *) (src2 + i21*args.nb21))[i20];

    if (id != -1) {
        return;
    }

    device float * dst_row = (device float *) (dst + i20*args.nb1 + i21*args.nb2);

    for (int i0 = tpitg.x; i0 < args.ne0; i0 += ntg.x) {
        dst_row[i0] = 0.0f;
    }
}

typedef decltype(kernel_mul_mm_id_map0<1>) kernel_mul_mm_id_map0_t;

template [[host_name("kernel_mul_mm_id_map0_ne20_1" )]] kernel kernel_mul_mm_id_map0_t kernel_mul_mm_id_map0<1>;
template [[host_name("kernel_mul_mm_id_map0_ne20_2" )]] kernel kernel_mul_mm_id_map0_t kernel_mul_mm_id_map0<2>;
template [[host_name("kernel_mul_mm_id_map0_ne20_4" )]] kernel kernel_mul_mm_id_map0_t kernel_mul_mm_id_map0<4>;
template [[host_name("kernel_mul_mm_id_map0_ne20_5" )]] kernel kernel_mul_mm_id_map0_t kernel_mul_mm_id_map0<5>;
template [[host_name("kernel_mul_mm_id_map0_ne20_6" )]] kernel kernel_mul_mm_id_map0_t kernel_mul_mm_id_map0<6>;
template [[host_name("kernel_mul_mm_id_map0_ne20_8" )]] kernel kernel_mul_mm_id_map0_t kernel_mul_mm_id_map0<8>;
template [[host_name("kernel_mul_mm_id_map0_ne20_9" )]] kernel kernel_mul_mm_id_map0_t kernel_mul_mm_id_map0<9>;
template [[host_name("kernel_mul_mm_id_map0_ne20_10")]] kernel kernel_mul_mm_id_map0_t kernel_mul_mm_id_map0<10>;
template [[host_name("kernel_mul_mm_id_map0_ne20_16")]] kernel kernel_mul_mm_id_map0_t kernel_mul_mm_id_map0<16>;
template [[host_name("kernel_mul_mm_id_map0_ne20_22")]] kernel kernel_mul_mm_id_map0_t kernel_mul_mm_id_map0<22>;

// A partial expert tile with at most eight entries fits in one 8-wide
// activation fragment. Each SIMD group owns sixteen output columns.
// Keep K in the same ordered groups of eight as kernel_mul_mm_id.
inline void mul_mm_id_q4_short(
        constant ggml_metal_kargs_mul_mm_id & args,
        device const char * src0,
        device const char * src1,
        device const int * ids,
        device float * dst,
        uint expert, uint r0, short count, ushort lane, ushort sg) {
    // Same 8x8 fragment ownership as mul_mv_mma.metal.
    const short fm = ((lane/4) & 4) + ((lane/2) % 4);
    const short fn = ((lane/4) & 2)*2 + (lane % 2)*2;
    const uint row = r0 + 16*sg + fm;
    device const block_q4_K * weights[2];
    device const float * inputs[2];
    uint offsets[2];
    simdgroup_float8x8 acc[2];
    FOR_UNROLL (short i = 0; i < 2; ++i) {
        weights[i] = (device const block_q4_K *)(src0 + expert*args.nb02 + (row + 8*i)*args.nb01);
        const uint id = ids[min(short(count - 1), short(fn + i))];
        offsets[i] = id*args.ne0 + row;
        inputs[i] = (device const float *)(src1 + (id/args.ne20)*args.nb12
                                               + ((id%args.ne20)%args.ne11)*args.nb11) + fm;
        acc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    }

    for (int k = 0; k < args.ne00; k += 64) {
        simdgroup_half8x8 x[8];
        FOR_UNROLL (short step = 0; step < 8; ++step) {
            x[step].thread_elements()[0] = half(inputs[0][k + 8*step]);
            x[step].thread_elements()[1] = half(inputs[1][k + 8*step]);
        }

        FOR_UNROLL (short i = 0; i < 2; ++i) {
            device const block_q4_K * b = weights[i] + k/QK_K;
            const short g = (k/64)%4;
            const uchar2 lo = get_scale_min_k4_just2(2*g, 0, b->scales);
            const uchar2 hi = get_scale_min_k4_just2(2*g, 1, b->scales);
            const float dl = float(b->d)*lo.x,      ml = float(b->dmin)*lo.y;
            const float dh = float(b->d/16.h)*hi.x, mh = float(b->dmin)*hi.y;

            half2 v[8];
            FOR_UNROLL (short j = 0; j < 4; ++j) {
                const uchar2 q = *(device const uchar2 *)(b->qs + 32*g + fn + 8*j);
                v[j]     = half2(dl*float2(q & uchar2(0x0f)) - ml);
                v[4 + j] = half2(dh*float2(q & uchar2(0xf0)) - mh);
            }
            FOR_UNROLL (short j = 0; j < 8; ++j) {
                simdgroup_half8x8 w;
                w.thread_elements()[0] = v[j].x;
                w.thread_elements()[1] = v[j].y;
                simdgroup_multiply_accumulate(acc[i], w, x[j], acc[i]);
            }
        }
    }
    FOR_UNROLL (short i = 0; i < 2; ++i) {
        if (fn + i < count) {
            dst[offsets[i]    ] = acc[0].thread_elements()[i];
            dst[offsets[i] + 8] = acc[1].thread_elements()[i];
        }
    }
}

template<typename S0, typename S1, typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread typename value_type_4x4<S0>::type &), typename T0, typename T1, bool short_tiles = false>
kernel void kernel_mul_mm_id(
        constant ggml_metal_kargs_mul_mm_id & args,
        device const char * src0,
        device const char * src1,
        device const char * htpe,
        device const char * hids,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    using S0_4x4 = typename value_type_4x4<S0>::type;
    using S0_8x8 = typename value_type_8x8<S0>::type;
    using S1_2x4 = typename value_type_2x4<S1>::type;
    using S1_8x8 = typename value_type_8x8<S1>::type;
    using T0_4x4 = typename value_type_4x4<T0>::type;
    using T1_2x4 = typename value_type_2x4<T1>::type;

    constexpr int NR0 = 64;
    constexpr int NR1 = 32;

    constexpr int NK  = 32;
    constexpr int NL0 = NK/16;
    constexpr int NL1 = NK/8;

    threadgroup S0 * sa = (threadgroup S0 *)(shmem);
    threadgroup S1 * sb = (threadgroup S1 *)(shmem + NR0*NK*sizeof(S0));


    const int tile = FC_mul_mm_id_tm ? tgpig.y : tgpig.x;     // entry tile, described by the prepass
    const int r0   = (FC_mul_mm_id_tm ? tgpig.x : tgpig.y)*NR0;

    device const uint32_t * tpe_u32 = (device const uint32_t *) (htpe);
    device const int32_t  * ids_i32 = (device const int32_t  *) (hids);

    // the prepass emits one (expert, first entry, valid rows) descriptor per tile that has
    // work - the grid is sized by a static upper bound, so the tail early exits
    if (tile >= (int) tpe_u32[0]) {
        return;
    }

    const int im  = tpe_u32[1 + 3*tile];     // expert
    const int idb = tpe_u32[1 + 3*tile + 1]; // first entry of this tile in hids

    // number of entries in this tile, always <= NR1
    const short nr1 = (short) ((tpe_u32[1 + 3*tile + 2] < NR1) ? tpe_u32[1 + 3*tile + 2] : NR1);

    if (short_tiles && nr1 <= 8) {
        mul_mm_id_q4_short(args, src0, src1, ids_i32 + idb, (device float *)dst, im, r0, nr1, tiisg, sgitg);
        return;
    }

    // if this block is of 64x32 shape or smaller
    const short nr0 = (args.ne0 - r0 < NR0) ? (args.ne0 - r0) : NR0;

    // a thread shouldn't load data outside of the matrix
    const short lr0 = ((short)tiitg/NL0) < nr0 ? ((short)tiitg/NL0) : nr0 - 1; // 0 .. 63

    const short il0 = (tiitg % NL0);

    const short i13 = 0;

    const uint64_t offset0 = im*args.nb02 + i13*args.nb03;
    const short    offset1 = il0/nl;

    const short iy = 8*(tiitg % NL1);

    // skip the upper half of the token tile when the expert did not fill it
    constexpr short NR1H = NR1/2;

    S0_8x8 ma[4];
    S1_8x8 mb[2];

    simdgroup_float8x8 mc[8];

    const short lr1 = ((short)tiitg/NL1) < nr1 ? ((short)tiitg/NL1) : nr1 - 1; // 0 .. 31

    short il = il0;

    const int id = ids_i32[idb + lr1];

    const short i11 = (id % args.ne20) % args.ne11;
    const int   i12 = (id / args.ne20);

    device const block_q * x = (device const block_q *)(src0 + args.nb01*(r0 + lr0) + offset0) + offset1;

    device const T1 * y = (device const T1 *)(src1
        + args.nb13*i13
        + args.nb12*i12
        + args.nb11*i11
        + args.nb10*iy);

    const bool has_hi = nr1 > NR1H;

    for (short i = 0; i < 8; i++){
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    }

    // simdgroups 2,3 own rows NR1H..NR1-1
    const bool sg_active = has_hi || sgitg < 2;

    for (int loop_k = 0; loop_k < args.ne00; loop_k += NK) {
        // load data and store to threadgroup memory
        if (is_same<T0_4x4, block_q>::value && FC_mul_mm_bc_inp) {
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // no need for dequantization
            for (short i = 0; i < 16; i++) {
                const short sx = 2*il0 + i/8;
                const short sy = (tiitg/NL0)/8;

              //const short lx = i%8;
              //const short ly = (tiitg/NL0)%8;
                const short lx = (tiitg/NL0)%8;
                const short ly = i%8;

                const short ib = 8*sx + sy;

                *(sa + 64*ib + 8*ly + lx) = loop_k + 16*il + i < args.ne00 ? (S0) *((device T0 *) x + i) : (S0) 0;
            }
        } else {
            S0_4x4 temp_a;
            dequantize_func(x, il, temp_a);

            threadgroup_barrier(mem_flags::mem_threadgroup);

            FOR_UNROLL (short i = 0; i < 16; i++) {
                const short sx = 2*il0 + i/8;
                const short sy = (tiitg/NL0)/8;

              //const short lx = i%8;
              //const short ly = (tiitg/NL0)%8;
                const short lx = (tiitg/NL0)%8;
                const short ly = i%8;

                const short ib = 8*sx + sy;

                // NOTE: this is massively slower.. WTF?
                //sa[64*ib + 8*ly + lx] = temp_a[i/4][i%4];

                *(sa + 64*ib + 8*ly + lx) = temp_a[i/4][i%4];
            }
        }

        if (FC_mul_mm_bc_inp) {
            for (short i = 0; i < 8; ++i) {
                const short sx = (tiitg%NL1);
                const short sy = (tiitg/NL1)/8;

                const short lx = i;
                const short ly = (tiitg/NL1)%8;
              //const short lx = (tiitg/NL1)%8;
              //const short ly = i;

                const short ib = 4*sx + sy;

                *(sb + 64*ib + 8*ly + lx) = loop_k + iy + i < args.ne00 ? (S1) *((device T1 *) y + i) : 0;
            }
        } else {
            const short sx = (tiitg%NL1);
            const short sy = (tiitg/NL1)/8;

          //const short dx = sx;
          //const short dy = sy;

            const short ly = (tiitg/NL1)%8;

            const short ib = 4*sx + sy;

            *(threadgroup S1_2x4 *)(sb + 64*ib + 8*ly) = (S1_2x4)(*((device T1_2x4 *) y));
        }

        il = (il + 2 < nl) ? il + 2 : il % 2;
        x  = (il < 2) ? x + (2 + nl - 1)/nl : x;

        y += NK;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active) {
            // load matrices from threadgroup memory and conduct outer products
            threadgroup const S0 * lsma = (sa + 4*64*(sgitg%2));
            threadgroup const S1 * lsmb = (sb + 2*64*(sgitg/2));

            FOR_UNROLL (short ik = 0; ik < NK/8; ik++) {
                simdgroup_barrier(mem_flags::mem_none);

                FOR_UNROLL (short i = 0; i < 4; i++) {
                    simdgroup_load(ma[i], lsma + 64*i, 8, 0, false);
                }

                simdgroup_barrier(mem_flags::mem_none);

                FOR_UNROLL (short i = 0; i < 2; i++) {
                    simdgroup_load(mb[i], lsmb + 64*i, 8, 0, false);
                }

                simdgroup_barrier(mem_flags::mem_none);

                FOR_UNROLL (short i = 0; i < 8; i++){
                    simdgroup_multiply_accumulate(mc[i], mb[i/4], ma[i%4], mc[i]);
                }

                lsma += 8*64;
                lsmb += 4*64;
            }
        }
    }

    // block is smaller than 64x32, we should avoid writing data outside of the matrix
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_active) {
        threadgroup float * temp_str = ((threadgroup float *) shmem) + 32*(sgitg&1) + (16*(sgitg >> 1))*NR0;

        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc[i], temp_str + 8*(i%4) + 8*NR0*(i/4), NR0, 0, false);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short j = sgitg; j < nr1; j += 4) {
        const int id = ids_i32[idb + j];

        const short ide = id % args.ne20;
        const int   idt = id / args.ne20;

        device float  * D  = (device float  *) dst + r0 + (uint64_t) ide*args.ne0 + (uint64_t) idt*args.ne1*args.ne0;
        device float4 * D4 = (device float4 *) D;

        threadgroup float  * C  = (threadgroup float  *) shmem + j*NR0;
        threadgroup float4 * C4 = (threadgroup float4 *) C;

        int i = tiisg;
        for (; i < nr0/4; i += 32) {
            *(D4 + i) = *(C4 + i);
        }

        i = (4*(nr0/4)) + tiisg;
        for (; i < nr0; i += 32) {
            *(D + i) = *(C + i);
        }
    }
}

// matrix-matrix multiplication
//

typedef decltype(kernel_mul_mm<half, half, float4x4, 1, dequantize_f32, float, float>) mul_mm_t;

template [[host_name("kernel_mul_mm_f32_f32")]] kernel mul_mm_t kernel_mul_mm<half, half, float4x4, 1, dequantize_f32, float, float>;
template [[host_name("kernel_mul_mm_f16_f32")]] kernel mul_mm_t kernel_mul_mm<half, half, half4x4,  1, dequantize_f16, half,  float>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mm_f32_f32_prec_bf16")]] kernel mul_mm_t kernel_mul_mm<bfloat, bfloat, float4x4, 1, dequantize_f32, float, float>;
#endif

#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mm_f16_f32_prec_bf16")]]     kernel mul_mm_t kernel_mul_mm<bfloat, bfloat, half4x4,       1,     dequantize_f16,     half,  float>;
template [[host_name("kernel_mul_mm_q1_0_f32_prec_bf16")]]    kernel mul_mm_t kernel_mul_mm<bfloat, bfloat, block_q1_0,    8,     dequantize_q1_0,    float, float>;
template [[host_name("kernel_mul_mm_q2_0_f32_prec_bf16")]]    kernel mul_mm_t kernel_mul_mm<bfloat, bfloat, block_q2_0,    4,     dequantize_q2_0,    float, float>;
template [[host_name("kernel_mul_mm_q4_0_f32_prec_bf16")]]    kernel mul_mm_t kernel_mul_mm<bfloat, bfloat, block_q4_0,    2,     dequantize_q4_0,    float, float>;
template [[host_name("kernel_mul_mm_q4_1_f32_prec_bf16")]]    kernel mul_mm_t kernel_mul_mm<bfloat, bfloat, block_q4_1,    2,     dequantize_q4_1,    float, float>;
template [[host_name("kernel_mul_mm_q5_0_f32_prec_bf16")]]    kernel mul_mm_t kernel_mul_mm<bfloat, bfloat, block_q5_0,    2,     dequantize_q5_0,    float, float>;
template [[host_name("kernel_mul_mm_q5_1_f32_prec_bf16")]]    kernel mul_mm_t kernel_mul_mm<bfloat, bfloat, block_q5_1,    2,     dequantize_q5_1,    float, float>;
template [[host_name("kernel_mul_mm_q8_0_f32_prec_bf16")]]    kernel mul_mm_t kernel_mul_mm<bfloat, bfloat, block_q8_0,    2,     dequantize_q8_0,    float, float>;
template [[host_name("kernel_mul_mm_mxfp4_f32_prec_bf16")]]   kernel mul_mm_t kernel_mul_mm<bfloat, bfloat, block_mxfp4,   2,     dequantize_mxfp4,   float, float>;
template [[host_name("kernel_mul_mm_nvfp4_f32_prec_bf16")]]   kernel mul_mm_t kernel_mul_mm<bfloat, bfloat, block_nvfp4,   4,     dequantize_nvfp4,   float, float>;
template [[host_name("kernel_mul_mm_q2_K_f32_prec_bf16")]]    kernel mul_mm_t kernel_mul_mm<bfloat, bfloat, block_q2_K,    QK_NL, dequantize_q2_K,    float, float>;
template [[host_name("kernel_mul_mm_q3_K_f32_prec_bf16")]]    kernel mul_mm_t kernel_mul_mm<bfloat, bfloat, block_q3_K,    QK_NL, dequantize_q3_K,    float, float>;
template [[host_name("kernel_mul_mm_q4_K_f32_prec_bf16")]]    kernel mul_mm_t kernel_mul_mm<bfloat, bfloat, block_q4_K,    QK_NL, dequantize_q4_K,    float, float>;
template [[host_name("kernel_mul_mm_q5_K_f32_prec_bf16")]]    kernel mul_mm_t kernel_mul_mm<bfloat, bfloat, block_q5_K,    QK_NL, dequantize_q5_K,    float, float>;
template [[host_name("kernel_mul_mm_q6_K_f32_prec_bf16")]]    kernel mul_mm_t kernel_mul_mm<bfloat, bfloat, block_q6_K,    QK_NL, dequantize_q6_K,    float, float>;
template [[host_name("kernel_mul_mm_iq2_xxs_f32_prec_bf16")]] kernel mul_mm_t kernel_mul_mm<bfloat, bfloat, block_iq2_xxs, QK_NL, dequantize_iq2_xxs, float, float>;
template [[host_name("kernel_mul_mm_iq2_xs_f32_prec_bf16")]]  kernel mul_mm_t kernel_mul_mm<bfloat, bfloat, block_iq2_xs,  QK_NL, dequantize_iq2_xs,  float, float>;
template [[host_name("kernel_mul_mm_iq3_xxs_f32_prec_bf16")]] kernel mul_mm_t kernel_mul_mm<bfloat, bfloat, block_iq3_xxs, QK_NL, dequantize_iq3_xxs, float, float>;
template [[host_name("kernel_mul_mm_iq3_s_f32_prec_bf16")]]   kernel mul_mm_t kernel_mul_mm<bfloat, bfloat, block_iq3_s,   QK_NL, dequantize_iq3_s,   float, float>;
template [[host_name("kernel_mul_mm_iq2_s_f32_prec_bf16")]]   kernel mul_mm_t kernel_mul_mm<bfloat, bfloat, block_iq2_s,   QK_NL, dequantize_iq2_s,   float, float>;
template [[host_name("kernel_mul_mm_iq1_s_f32_prec_bf16")]]   kernel mul_mm_t kernel_mul_mm<bfloat, bfloat, block_iq1_s,   QK_NL, dequantize_iq1_s,   float, float>;
template [[host_name("kernel_mul_mm_iq1_m_f32_prec_bf16")]]   kernel mul_mm_t kernel_mul_mm<bfloat, bfloat, block_iq1_m,   QK_NL, dequantize_iq1_m,   float, float>;
template [[host_name("kernel_mul_mm_iq4_nl_f32_prec_bf16")]]  kernel mul_mm_t kernel_mul_mm<bfloat, bfloat, block_iq4_nl,  2,     dequantize_iq4_nl,  float, float>;
template [[host_name("kernel_mul_mm_iq4_xs_f32_prec_bf16")]]  kernel mul_mm_t kernel_mul_mm<bfloat, bfloat, block_iq4_xs,  QK_NL, dequantize_iq4_xs,  float, float>;
template [[host_name("kernel_mul_mm_tq2_0_f32_prec_bf16")]]   kernel mul_mm_t kernel_mul_mm<bfloat, bfloat, block_tq2_0,   QK_NL, dequantize_tq2_0,   float, float>;
#endif
template [[host_name("kernel_mul_mm_f32_f32_prec_f32")]]     kernel mul_mm_t kernel_mul_mm<float, float, float4x4,      1,     dequantize_f32,     float, float>;
template [[host_name("kernel_mul_mm_f16_f32_prec_f32")]]     kernel mul_mm_t kernel_mul_mm<float, float, half4x4,       1,     dequantize_f16,     half,  float>;
template [[host_name("kernel_mul_mm_q1_0_f32_prec_f32")]]    kernel mul_mm_t kernel_mul_mm<float, float, block_q1_0,    8,     dequantize_q1_0,    float, float>;
template [[host_name("kernel_mul_mm_q2_0_f32_prec_f32")]]    kernel mul_mm_t kernel_mul_mm<float, float, block_q2_0,    4,     dequantize_q2_0,    float, float>;
template [[host_name("kernel_mul_mm_q4_0_f32_prec_f32")]]    kernel mul_mm_t kernel_mul_mm<float, float, block_q4_0,    2,     dequantize_q4_0,    float, float>;
template [[host_name("kernel_mul_mm_q4_1_f32_prec_f32")]]    kernel mul_mm_t kernel_mul_mm<float, float, block_q4_1,    2,     dequantize_q4_1,    float, float>;
template [[host_name("kernel_mul_mm_q5_0_f32_prec_f32")]]    kernel mul_mm_t kernel_mul_mm<float, float, block_q5_0,    2,     dequantize_q5_0,    float, float>;
template [[host_name("kernel_mul_mm_q5_1_f32_prec_f32")]]    kernel mul_mm_t kernel_mul_mm<float, float, block_q5_1,    2,     dequantize_q5_1,    float, float>;
template [[host_name("kernel_mul_mm_q8_0_f32_prec_f32")]]    kernel mul_mm_t kernel_mul_mm<float, float, block_q8_0,    2,     dequantize_q8_0,    float, float>;
template [[host_name("kernel_mul_mm_mxfp4_f32_prec_f32")]]   kernel mul_mm_t kernel_mul_mm<float, float, block_mxfp4,   2,     dequantize_mxfp4,   float, float>;
template [[host_name("kernel_mul_mm_nvfp4_f32_prec_f32")]]   kernel mul_mm_t kernel_mul_mm<float, float, block_nvfp4,   4,     dequantize_nvfp4,   float, float>;
template [[host_name("kernel_mul_mm_q2_K_f32_prec_f32")]]    kernel mul_mm_t kernel_mul_mm<float, float, block_q2_K,    QK_NL, dequantize_q2_K,    float, float>;
template [[host_name("kernel_mul_mm_q3_K_f32_prec_f32")]]    kernel mul_mm_t kernel_mul_mm<float, float, block_q3_K,    QK_NL, dequantize_q3_K,    float, float>;
template [[host_name("kernel_mul_mm_q4_K_f32_prec_f32")]]    kernel mul_mm_t kernel_mul_mm<float, float, block_q4_K,    QK_NL, dequantize_q4_K,    float, float>;
template [[host_name("kernel_mul_mm_q5_K_f32_prec_f32")]]    kernel mul_mm_t kernel_mul_mm<float, float, block_q5_K,    QK_NL, dequantize_q5_K,    float, float>;
template [[host_name("kernel_mul_mm_q6_K_f32_prec_f32")]]    kernel mul_mm_t kernel_mul_mm<float, float, block_q6_K,    QK_NL, dequantize_q6_K,    float, float>;
template [[host_name("kernel_mul_mm_iq2_xxs_f32_prec_f32")]] kernel mul_mm_t kernel_mul_mm<float, float, block_iq2_xxs, QK_NL, dequantize_iq2_xxs, float, float>;
template [[host_name("kernel_mul_mm_iq2_xs_f32_prec_f32")]]  kernel mul_mm_t kernel_mul_mm<float, float, block_iq2_xs,  QK_NL, dequantize_iq2_xs,  float, float>;
template [[host_name("kernel_mul_mm_iq3_xxs_f32_prec_f32")]] kernel mul_mm_t kernel_mul_mm<float, float, block_iq3_xxs, QK_NL, dequantize_iq3_xxs, float, float>;
template [[host_name("kernel_mul_mm_iq3_s_f32_prec_f32")]]   kernel mul_mm_t kernel_mul_mm<float, float, block_iq3_s,   QK_NL, dequantize_iq3_s,   float, float>;
template [[host_name("kernel_mul_mm_iq2_s_f32_prec_f32")]]   kernel mul_mm_t kernel_mul_mm<float, float, block_iq2_s,   QK_NL, dequantize_iq2_s,   float, float>;
template [[host_name("kernel_mul_mm_iq1_s_f32_prec_f32")]]   kernel mul_mm_t kernel_mul_mm<float, float, block_iq1_s,   QK_NL, dequantize_iq1_s,   float, float>;
template [[host_name("kernel_mul_mm_iq1_m_f32_prec_f32")]]   kernel mul_mm_t kernel_mul_mm<float, float, block_iq1_m,   QK_NL, dequantize_iq1_m,   float, float>;
template [[host_name("kernel_mul_mm_iq4_nl_f32_prec_f32")]]  kernel mul_mm_t kernel_mul_mm<float, float, block_iq4_nl,  2,     dequantize_iq4_nl,  float, float>;
template [[host_name("kernel_mul_mm_iq4_xs_f32_prec_f32")]]  kernel mul_mm_t kernel_mul_mm<float, float, block_iq4_xs,  QK_NL, dequantize_iq4_xs,  float, float>;
template [[host_name("kernel_mul_mm_tq2_0_f32_prec_f32")]]   kernel mul_mm_t kernel_mul_mm<float, float, block_tq2_0,   QK_NL, dequantize_tq2_0,   float, float>;

#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mm_bf16_f32_prec_f32")]] kernel mul_mm_t kernel_mul_mm<float,  float,  bfloat4x4, 1, dequantize_bf16, bfloat, float>;
template [[host_name("kernel_mul_mm_bf16_f32")]]          kernel mul_mm_t kernel_mul_mm<bfloat, bfloat, bfloat4x4, 1, dequantize_bf16, bfloat, float>;
template [[host_name("kernel_mul_mm_bf16_bf16")]]         kernel mul_mm_t kernel_mul_mm<bfloat, bfloat, bfloat4x4, 1, dequantize_bf16, bfloat, bfloat>;
#endif
template [[host_name("kernel_mul_mm_q1_0_f32")]]    kernel mul_mm_t kernel_mul_mm<half, half, block_q1_0,    8,     dequantize_q1_0,    float, float>;
template [[host_name("kernel_mul_mm_q2_0_f32")]]    kernel mul_mm_t kernel_mul_mm<half, half, block_q2_0,    4,     dequantize_q2_0,    float, float>;
template [[host_name("kernel_mul_mm_q4_0_f32")]]    kernel mul_mm_t kernel_mul_mm<half, half, block_q4_0,    2,     dequantize_q4_0,    float, float>;
template [[host_name("kernel_mul_mm_q4_1_f32")]]    kernel mul_mm_t kernel_mul_mm<half, half, block_q4_1,    2,     dequantize_q4_1,    float, float>;
template [[host_name("kernel_mul_mm_q5_0_f32")]]    kernel mul_mm_t kernel_mul_mm<half, half, block_q5_0,    2,     dequantize_q5_0,    float, float>;
template [[host_name("kernel_mul_mm_q5_1_f32")]]    kernel mul_mm_t kernel_mul_mm<half, half, block_q5_1,    2,     dequantize_q5_1,    float, float>;
template [[host_name("kernel_mul_mm_q8_0_f32")]]    kernel mul_mm_t kernel_mul_mm<half, half, block_q8_0,    2,     dequantize_q8_0,    float, float>;
template [[host_name("kernel_mul_mm_mxfp4_f32")]]   kernel mul_mm_t kernel_mul_mm<half, half, block_mxfp4,   2,     dequantize_mxfp4,   float, float>;
template [[host_name("kernel_mul_mm_nvfp4_f32")]]   kernel mul_mm_t kernel_mul_mm<half, half, block_nvfp4,   4,     dequantize_nvfp4,   float, float>;
template [[host_name("kernel_mul_mm_q2_K_f32")]]    kernel mul_mm_t kernel_mul_mm<half, half, block_q2_K,    QK_NL, dequantize_q2_K,    float, float>;
template [[host_name("kernel_mul_mm_q3_K_f32")]]    kernel mul_mm_t kernel_mul_mm<half, half, block_q3_K,    QK_NL, dequantize_q3_K,    float, float>;
template [[host_name("kernel_mul_mm_q4_K_f32")]]    kernel mul_mm_t kernel_mul_mm<half, half, block_q4_K,    QK_NL, dequantize_q4_K,    float, float>;
template [[host_name("kernel_mul_mm_q5_K_f32")]]    kernel mul_mm_t kernel_mul_mm<half, half, block_q5_K,    QK_NL, dequantize_q5_K,    float, float>;
template [[host_name("kernel_mul_mm_q6_K_f32")]]    kernel mul_mm_t kernel_mul_mm<half, half, block_q6_K,    QK_NL, dequantize_q6_K,    float, float>;
template [[host_name("kernel_mul_mm_iq2_xxs_f32")]] kernel mul_mm_t kernel_mul_mm<half, half, block_iq2_xxs, QK_NL, dequantize_iq2_xxs, float, float>;
template [[host_name("kernel_mul_mm_iq2_xs_f32")]]  kernel mul_mm_t kernel_mul_mm<half, half, block_iq2_xs,  QK_NL, dequantize_iq2_xs,  float, float>;
template [[host_name("kernel_mul_mm_iq3_xxs_f32")]] kernel mul_mm_t kernel_mul_mm<half, half, block_iq3_xxs, QK_NL, dequantize_iq3_xxs, float, float>;
template [[host_name("kernel_mul_mm_iq3_s_f32")]]   kernel mul_mm_t kernel_mul_mm<half, half, block_iq3_s,   QK_NL, dequantize_iq3_s,   float, float>;
template [[host_name("kernel_mul_mm_iq2_s_f32")]]   kernel mul_mm_t kernel_mul_mm<half, half, block_iq2_s,   QK_NL, dequantize_iq2_s,   float, float>;
template [[host_name("kernel_mul_mm_iq1_s_f32")]]   kernel mul_mm_t kernel_mul_mm<half, half, block_iq1_s,   QK_NL, dequantize_iq1_s,   float, float>;
template [[host_name("kernel_mul_mm_iq1_m_f32")]]   kernel mul_mm_t kernel_mul_mm<half, half, block_iq1_m,   QK_NL, dequantize_iq1_m,   float, float>;
template [[host_name("kernel_mul_mm_iq4_nl_f32")]]  kernel mul_mm_t kernel_mul_mm<half, half, block_iq4_nl,  2,     dequantize_iq4_nl,  float, float>;
template [[host_name("kernel_mul_mm_iq4_xs_f32")]]  kernel mul_mm_t kernel_mul_mm<half, half, block_iq4_xs,  QK_NL, dequantize_iq4_xs,  float, float>;
template [[host_name("kernel_mul_mm_tq2_0_f32")]]   kernel mul_mm_t kernel_mul_mm<half, half, block_tq2_0,   QK_NL, dequantize_tq2_0,   float, float>;

template [[host_name("kernel_mul_mm_f32_f16")]]     kernel mul_mm_t kernel_mul_mm<half, half, float4x4,      1,     dequantize_f32,     float, half>;
template [[host_name("kernel_mul_mm_f16_f16")]]     kernel mul_mm_t kernel_mul_mm<half, half, half4x4,       1,     dequantize_f16,     half,  half>;
template [[host_name("kernel_mul_mm_q1_0_f16")]]    kernel mul_mm_t kernel_mul_mm<half, half, block_q1_0,    8,     dequantize_q1_0,    float, half>;
template [[host_name("kernel_mul_mm_q2_0_f16")]]    kernel mul_mm_t kernel_mul_mm<half, half, block_q2_0,    4,     dequantize_q2_0,    float, half>;
template [[host_name("kernel_mul_mm_q4_0_f16")]]    kernel mul_mm_t kernel_mul_mm<half, half, block_q4_0,    2,     dequantize_q4_0,    float, half>;
template [[host_name("kernel_mul_mm_q4_1_f16")]]    kernel mul_mm_t kernel_mul_mm<half, half, block_q4_1,    2,     dequantize_q4_1,    float, half>;
template [[host_name("kernel_mul_mm_q5_0_f16")]]    kernel mul_mm_t kernel_mul_mm<half, half, block_q5_0,    2,     dequantize_q5_0,    float, half>;
template [[host_name("kernel_mul_mm_q5_1_f16")]]    kernel mul_mm_t kernel_mul_mm<half, half, block_q5_1,    2,     dequantize_q5_1,    float, half>;
template [[host_name("kernel_mul_mm_q8_0_f16")]]    kernel mul_mm_t kernel_mul_mm<half, half, block_q8_0,    2,     dequantize_q8_0,    float, half>;
template [[host_name("kernel_mul_mm_mxfp4_f16")]]   kernel mul_mm_t kernel_mul_mm<half, half, block_mxfp4,   2,     dequantize_mxfp4,   float, half>;
template [[host_name("kernel_mul_mm_nvfp4_f16")]]   kernel mul_mm_t kernel_mul_mm<half, half, block_nvfp4,   4,     dequantize_nvfp4,   float, half>;
template [[host_name("kernel_mul_mm_q2_K_f16")]]    kernel mul_mm_t kernel_mul_mm<half, half, block_q2_K,    QK_NL, dequantize_q2_K,    float, half>;
template [[host_name("kernel_mul_mm_q3_K_f16")]]    kernel mul_mm_t kernel_mul_mm<half, half, block_q3_K,    QK_NL, dequantize_q3_K,    float, half>;
template [[host_name("kernel_mul_mm_q4_K_f16")]]    kernel mul_mm_t kernel_mul_mm<half, half, block_q4_K,    QK_NL, dequantize_q4_K,    float, half>;
template [[host_name("kernel_mul_mm_q5_K_f16")]]    kernel mul_mm_t kernel_mul_mm<half, half, block_q5_K,    QK_NL, dequantize_q5_K,    float, half>;
template [[host_name("kernel_mul_mm_q6_K_f16")]]    kernel mul_mm_t kernel_mul_mm<half, half, block_q6_K,    QK_NL, dequantize_q6_K,    float, half>;
template [[host_name("kernel_mul_mm_iq2_xxs_f16")]] kernel mul_mm_t kernel_mul_mm<half, half, block_iq2_xxs, QK_NL, dequantize_iq2_xxs, float, half>;
template [[host_name("kernel_mul_mm_iq2_xs_f16")]]  kernel mul_mm_t kernel_mul_mm<half, half, block_iq2_xs,  QK_NL, dequantize_iq2_xs,  float, half>;
template [[host_name("kernel_mul_mm_iq3_xxs_f16")]] kernel mul_mm_t kernel_mul_mm<half, half, block_iq3_xxs, QK_NL, dequantize_iq3_xxs, float, half>;
template [[host_name("kernel_mul_mm_iq3_s_f16")]]   kernel mul_mm_t kernel_mul_mm<half, half, block_iq3_s,   QK_NL, dequantize_iq3_s,   float, half>;
template [[host_name("kernel_mul_mm_iq2_s_f16")]]   kernel mul_mm_t kernel_mul_mm<half, half, block_iq2_s,   QK_NL, dequantize_iq2_s,   float, half>;
template [[host_name("kernel_mul_mm_iq1_s_f16")]]   kernel mul_mm_t kernel_mul_mm<half, half, block_iq1_s,   QK_NL, dequantize_iq1_s,   float, half>;
template [[host_name("kernel_mul_mm_iq1_m_f16")]]   kernel mul_mm_t kernel_mul_mm<half, half, block_iq1_m,   QK_NL, dequantize_iq1_m,   float, half>;
template [[host_name("kernel_mul_mm_iq4_nl_f16")]]  kernel mul_mm_t kernel_mul_mm<half, half, block_iq4_nl,  2,     dequantize_iq4_nl,  float, half>;
template [[host_name("kernel_mul_mm_iq4_xs_f16")]]  kernel mul_mm_t kernel_mul_mm<half, half, block_iq4_xs,  QK_NL, dequantize_iq4_xs,  float, half>;
template [[host_name("kernel_mul_mm_tq2_0_f16")]]   kernel mul_mm_t kernel_mul_mm<half, half, block_tq2_0,   QK_NL, dequantize_tq2_0,   float, half>;

//
// indirect matrix-matrix multiplication
//

typedef decltype(kernel_mul_mm_id<half, half, float4x4, 1, dequantize_f32, float, float>) mul_mm_id;

template [[host_name("kernel_mul_mm_id_f32_f32")]]     kernel mul_mm_id kernel_mul_mm_id<half, half, float4x4, 1, dequantize_f32, float, float>;
template [[host_name("kernel_mul_mm_id_f16_f32")]]     kernel mul_mm_id kernel_mul_mm_id<half, half, half4x4,  1, dequantize_f16, half,  float>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mm_id_bf16_f32")]]    kernel mul_mm_id kernel_mul_mm_id<bfloat, bfloat, bfloat4x4, 1, dequantize_bf16, bfloat, float>;
#endif
template [[host_name("kernel_mul_mm_id_q1_0_f32")]]    kernel mul_mm_id kernel_mul_mm_id<half, half, block_q1_0, 8, dequantize_q1_0, float, float>;
template [[host_name("kernel_mul_mm_id_q2_0_f32")]]    kernel mul_mm_id kernel_mul_mm_id<half, half, block_q2_0, 4, dequantize_q2_0, float, float>;
template [[host_name("kernel_mul_mm_id_q4_0_f32")]]    kernel mul_mm_id kernel_mul_mm_id<half, half, block_q4_0, 2, dequantize_q4_0, float, float>;
template [[host_name("kernel_mul_mm_id_q4_1_f32")]]    kernel mul_mm_id kernel_mul_mm_id<half, half, block_q4_1, 2, dequantize_q4_1, float, float>;
template [[host_name("kernel_mul_mm_id_q5_0_f32")]]    kernel mul_mm_id kernel_mul_mm_id<half, half, block_q5_0, 2, dequantize_q5_0, float, float>;
template [[host_name("kernel_mul_mm_id_q5_1_f32")]]    kernel mul_mm_id kernel_mul_mm_id<half, half, block_q5_1, 2, dequantize_q5_1, float, float>;
template [[host_name("kernel_mul_mm_id_q8_0_f32")]]    kernel mul_mm_id kernel_mul_mm_id<half, half, block_q8_0, 2, dequantize_q8_0, float, float>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mm_id_mxfp4_f32")]]   kernel mul_mm_id kernel_mul_mm_id<bfloat, bfloat, block_mxfp4, 2, dequantize_mxfp4, float, float>;
template [[host_name("kernel_mul_mm_id_nvfp4_f32")]]   kernel mul_mm_id kernel_mul_mm_id<bfloat, bfloat, block_nvfp4, 4, dequantize_nvfp4, float, float>;
#else
template [[host_name("kernel_mul_mm_id_mxfp4_f32")]]   kernel mul_mm_id kernel_mul_mm_id<half, half, block_mxfp4, 2, dequantize_mxfp4, float, float>;
template [[host_name("kernel_mul_mm_id_nvfp4_f32")]]   kernel mul_mm_id kernel_mul_mm_id<half, half, block_nvfp4, 4, dequantize_nvfp4, float, float>;
#endif
template [[host_name("kernel_mul_mm_id_q2_K_f32")]]    kernel mul_mm_id kernel_mul_mm_id<half, half, block_q2_K,    QK_NL, dequantize_q2_K,    float, float>;
template [[host_name("kernel_mul_mm_id_q3_K_f32")]]    kernel mul_mm_id kernel_mul_mm_id<half, half, block_q3_K,    QK_NL, dequantize_q3_K,    float, float>;
template [[host_name("kernel_mul_mm_id_q4_K_f32")]]    kernel mul_mm_id kernel_mul_mm_id<half, half, block_q4_K,    QK_NL, dequantize_q4_K,    float, float>;
template [[host_name("kernel_mul_mm_id_q4_K_f32_minicpm")]]    kernel mul_mm_id kernel_mul_mm_id<half, half, block_q4_K,    QK_NL, dequantize_q4_K,    float, float, true>;
template [[host_name("kernel_mul_mm_id_q5_K_f32")]]    kernel mul_mm_id kernel_mul_mm_id<half, half, block_q5_K,    QK_NL, dequantize_q5_K,    float, float>;
template [[host_name("kernel_mul_mm_id_q6_K_f32")]]    kernel mul_mm_id kernel_mul_mm_id<half, half, block_q6_K,    QK_NL, dequantize_q6_K,    float, float>;
template [[host_name("kernel_mul_mm_id_iq2_xxs_f32")]] kernel mul_mm_id kernel_mul_mm_id<half, half, block_iq2_xxs, QK_NL, dequantize_iq2_xxs, float, float>;
template [[host_name("kernel_mul_mm_id_iq2_xs_f32")]]  kernel mul_mm_id kernel_mul_mm_id<half, half, block_iq2_xs,  QK_NL, dequantize_iq2_xs,  float, float>;
template [[host_name("kernel_mul_mm_id_iq3_xxs_f32")]] kernel mul_mm_id kernel_mul_mm_id<half, half, block_iq3_xxs, QK_NL, dequantize_iq3_xxs, float, float>;
template [[host_name("kernel_mul_mm_id_iq3_s_f32")]]   kernel mul_mm_id kernel_mul_mm_id<half, half, block_iq3_s,   QK_NL, dequantize_iq3_s,   float, float>;
template [[host_name("kernel_mul_mm_id_iq2_s_f32")]]   kernel mul_mm_id kernel_mul_mm_id<half, half, block_iq2_s,   QK_NL, dequantize_iq2_s,   float, float>;
template [[host_name("kernel_mul_mm_id_iq1_s_f32")]]   kernel mul_mm_id kernel_mul_mm_id<half, half, block_iq1_s,   QK_NL, dequantize_iq1_s,   float, float>;
template [[host_name("kernel_mul_mm_id_iq1_m_f32")]]   kernel mul_mm_id kernel_mul_mm_id<half, half, block_iq1_m,   QK_NL, dequantize_iq1_m,   float, float>;
template [[host_name("kernel_mul_mm_id_iq4_nl_f32")]]  kernel mul_mm_id kernel_mul_mm_id<half, half, block_iq4_nl,  2,     dequantize_iq4_nl,  float, float>;
template [[host_name("kernel_mul_mm_id_iq4_xs_f32")]]  kernel mul_mm_id kernel_mul_mm_id<half, half, block_iq4_xs,  QK_NL, dequantize_iq4_xs,  float, float>;
template [[host_name("kernel_mul_mm_id_tq2_0_f32")]]   kernel mul_mm_id kernel_mul_mm_id<half, half, block_tq2_0,   QK_NL, dequantize_tq2_0,   float, float>;

#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mm_id_f32_f32_prec_bf16")]] kernel mul_mm_id kernel_mul_mm_id<bfloat, bfloat, float4x4, 1, dequantize_f32, float, float>;
#endif

#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mm_id_f16_f32_prec_bf16")]]     kernel mul_mm_id kernel_mul_mm_id<bfloat, bfloat, half4x4,       1,     dequantize_f16,     half,  float>;
template [[host_name("kernel_mul_mm_id_q1_0_f32_prec_bf16")]]    kernel mul_mm_id kernel_mul_mm_id<bfloat, bfloat, block_q1_0,    8,     dequantize_q1_0,    float, float>;
template [[host_name("kernel_mul_mm_id_q2_0_f32_prec_bf16")]]    kernel mul_mm_id kernel_mul_mm_id<bfloat, bfloat, block_q2_0,    4,     dequantize_q2_0,    float, float>;
template [[host_name("kernel_mul_mm_id_q4_0_f32_prec_bf16")]]    kernel mul_mm_id kernel_mul_mm_id<bfloat, bfloat, block_q4_0,    2,     dequantize_q4_0,    float, float>;
template [[host_name("kernel_mul_mm_id_q4_1_f32_prec_bf16")]]    kernel mul_mm_id kernel_mul_mm_id<bfloat, bfloat, block_q4_1,    2,     dequantize_q4_1,    float, float>;
template [[host_name("kernel_mul_mm_id_q5_0_f32_prec_bf16")]]    kernel mul_mm_id kernel_mul_mm_id<bfloat, bfloat, block_q5_0,    2,     dequantize_q5_0,    float, float>;
template [[host_name("kernel_mul_mm_id_q5_1_f32_prec_bf16")]]    kernel mul_mm_id kernel_mul_mm_id<bfloat, bfloat, block_q5_1,    2,     dequantize_q5_1,    float, float>;
template [[host_name("kernel_mul_mm_id_q8_0_f32_prec_bf16")]]    kernel mul_mm_id kernel_mul_mm_id<bfloat, bfloat, block_q8_0,    2,     dequantize_q8_0,    float, float>;
template [[host_name("kernel_mul_mm_id_q2_K_f32_prec_bf16")]]    kernel mul_mm_id kernel_mul_mm_id<bfloat, bfloat, block_q2_K,    QK_NL, dequantize_q2_K,    float, float>;
template [[host_name("kernel_mul_mm_id_q3_K_f32_prec_bf16")]]    kernel mul_mm_id kernel_mul_mm_id<bfloat, bfloat, block_q3_K,    QK_NL, dequantize_q3_K,    float, float>;
template [[host_name("kernel_mul_mm_id_q4_K_f32_prec_bf16")]]    kernel mul_mm_id kernel_mul_mm_id<bfloat, bfloat, block_q4_K,    QK_NL, dequantize_q4_K,    float, float>;
template [[host_name("kernel_mul_mm_id_q5_K_f32_prec_bf16")]]    kernel mul_mm_id kernel_mul_mm_id<bfloat, bfloat, block_q5_K,    QK_NL, dequantize_q5_K,    float, float>;
template [[host_name("kernel_mul_mm_id_q6_K_f32_prec_bf16")]]    kernel mul_mm_id kernel_mul_mm_id<bfloat, bfloat, block_q6_K,    QK_NL, dequantize_q6_K,    float, float>;
template [[host_name("kernel_mul_mm_id_iq2_xxs_f32_prec_bf16")]] kernel mul_mm_id kernel_mul_mm_id<bfloat, bfloat, block_iq2_xxs, QK_NL, dequantize_iq2_xxs, float, float>;
template [[host_name("kernel_mul_mm_id_iq2_xs_f32_prec_bf16")]]  kernel mul_mm_id kernel_mul_mm_id<bfloat, bfloat, block_iq2_xs,  QK_NL, dequantize_iq2_xs,  float, float>;
template [[host_name("kernel_mul_mm_id_iq3_xxs_f32_prec_bf16")]] kernel mul_mm_id kernel_mul_mm_id<bfloat, bfloat, block_iq3_xxs, QK_NL, dequantize_iq3_xxs, float, float>;
template [[host_name("kernel_mul_mm_id_iq3_s_f32_prec_bf16")]]   kernel mul_mm_id kernel_mul_mm_id<bfloat, bfloat, block_iq3_s,   QK_NL, dequantize_iq3_s,   float, float>;
template [[host_name("kernel_mul_mm_id_iq2_s_f32_prec_bf16")]]   kernel mul_mm_id kernel_mul_mm_id<bfloat, bfloat, block_iq2_s,   QK_NL, dequantize_iq2_s,   float, float>;
template [[host_name("kernel_mul_mm_id_iq1_s_f32_prec_bf16")]]   kernel mul_mm_id kernel_mul_mm_id<bfloat, bfloat, block_iq1_s,   QK_NL, dequantize_iq1_s,   float, float>;
template [[host_name("kernel_mul_mm_id_iq1_m_f32_prec_bf16")]]   kernel mul_mm_id kernel_mul_mm_id<bfloat, bfloat, block_iq1_m,   QK_NL, dequantize_iq1_m,   float, float>;
template [[host_name("kernel_mul_mm_id_iq4_nl_f32_prec_bf16")]]  kernel mul_mm_id kernel_mul_mm_id<bfloat, bfloat, block_iq4_nl,  2,     dequantize_iq4_nl,  float, float>;
template [[host_name("kernel_mul_mm_id_iq4_xs_f32_prec_bf16")]]  kernel mul_mm_id kernel_mul_mm_id<bfloat, bfloat, block_iq4_xs,  QK_NL, dequantize_iq4_xs,  float, float>;
template [[host_name("kernel_mul_mm_id_tq2_0_f32_prec_bf16")]]   kernel mul_mm_id kernel_mul_mm_id<bfloat, bfloat, block_tq2_0,   QK_NL, dequantize_tq2_0,   float, float>;
#endif

template [[host_name("kernel_mul_mm_id_f32_f32_prec_f32")]]    kernel mul_mm_id kernel_mul_mm_id<float, float, float4x4,      1,     dequantize_f32,     float, float>;
template [[host_name("kernel_mul_mm_id_f16_f32_prec_f32")]]    kernel mul_mm_id kernel_mul_mm_id<float, float, half4x4,       1,     dequantize_f16,     half,  float>;
template [[host_name("kernel_mul_mm_id_q1_0_f32_prec_f32")]]   kernel mul_mm_id kernel_mul_mm_id<float, float, block_q1_0,    8,     dequantize_q1_0,    float, float>;
template [[host_name("kernel_mul_mm_id_q2_0_f32_prec_f32")]]   kernel mul_mm_id kernel_mul_mm_id<float, float, block_q2_0,    4,     dequantize_q2_0,    float, float>;
template [[host_name("kernel_mul_mm_id_q4_0_f32_prec_f32")]]   kernel mul_mm_id kernel_mul_mm_id<float, float, block_q4_0,    2,     dequantize_q4_0,    float, float>;
template [[host_name("kernel_mul_mm_id_q4_1_f32_prec_f32")]]   kernel mul_mm_id kernel_mul_mm_id<float, float, block_q4_1,    2,     dequantize_q4_1,    float, float>;
template [[host_name("kernel_mul_mm_id_q5_0_f32_prec_f32")]]   kernel mul_mm_id kernel_mul_mm_id<float, float, block_q5_0,    2,     dequantize_q5_0,    float, float>;
template [[host_name("kernel_mul_mm_id_q5_1_f32_prec_f32")]]   kernel mul_mm_id kernel_mul_mm_id<float, float, block_q5_1,    2,     dequantize_q5_1,    float, float>;
template [[host_name("kernel_mul_mm_id_q8_0_f32_prec_f32")]]   kernel mul_mm_id kernel_mul_mm_id<float, float, block_q8_0,    2,     dequantize_q8_0,    float, float>;
template [[host_name("kernel_mul_mm_id_mxfp4_f32_prec_f32")]]  kernel mul_mm_id kernel_mul_mm_id<float, float, block_mxfp4,   2,     dequantize_mxfp4,   float, float>;
template [[host_name("kernel_mul_mm_id_nvfp4_f32_prec_f32")]]  kernel mul_mm_id kernel_mul_mm_id<float, float, block_nvfp4,   4,     dequantize_nvfp4,   float, float>;
template [[host_name("kernel_mul_mm_id_q2_K_f32_prec_f32")]]   kernel mul_mm_id kernel_mul_mm_id<float, float, block_q2_K,    QK_NL, dequantize_q2_K,    float, float>;
template [[host_name("kernel_mul_mm_id_q3_K_f32_prec_f32")]]   kernel mul_mm_id kernel_mul_mm_id<float, float, block_q3_K,    QK_NL, dequantize_q3_K,    float, float>;
template [[host_name("kernel_mul_mm_id_q4_K_f32_prec_f32")]]   kernel mul_mm_id kernel_mul_mm_id<float, float, block_q4_K,    QK_NL, dequantize_q4_K,    float, float>;
template [[host_name("kernel_mul_mm_id_q5_K_f32_prec_f32")]]   kernel mul_mm_id kernel_mul_mm_id<float, float, block_q5_K,    QK_NL, dequantize_q5_K,    float, float>;
template [[host_name("kernel_mul_mm_id_q6_K_f32_prec_f32")]]   kernel mul_mm_id kernel_mul_mm_id<float, float, block_q6_K,    QK_NL, dequantize_q6_K,    float, float>;
template [[host_name("kernel_mul_mm_id_iq2_xxs_f32_prec_f32")]]kernel mul_mm_id kernel_mul_mm_id<float, float, block_iq2_xxs, QK_NL, dequantize_iq2_xxs, float, float>;
template [[host_name("kernel_mul_mm_id_iq2_xs_f32_prec_f32")]] kernel mul_mm_id kernel_mul_mm_id<float, float, block_iq2_xs,  QK_NL, dequantize_iq2_xs,  float, float>;
template [[host_name("kernel_mul_mm_id_iq3_xxs_f32_prec_f32")]]kernel mul_mm_id kernel_mul_mm_id<float, float, block_iq3_xxs, QK_NL, dequantize_iq3_xxs, float, float>;
template [[host_name("kernel_mul_mm_id_iq3_s_f32_prec_f32")]]  kernel mul_mm_id kernel_mul_mm_id<float, float, block_iq3_s,   QK_NL, dequantize_iq3_s,   float, float>;
template [[host_name("kernel_mul_mm_id_iq2_s_f32_prec_f32")]]  kernel mul_mm_id kernel_mul_mm_id<float, float, block_iq2_s,   QK_NL, dequantize_iq2_s,   float, float>;
template [[host_name("kernel_mul_mm_id_iq1_s_f32_prec_f32")]]  kernel mul_mm_id kernel_mul_mm_id<float, float, block_iq1_s,   QK_NL, dequantize_iq1_s,   float, float>;
template [[host_name("kernel_mul_mm_id_iq1_m_f32_prec_f32")]]  kernel mul_mm_id kernel_mul_mm_id<float, float, block_iq1_m,   QK_NL, dequantize_iq1_m,   float, float>;
template [[host_name("kernel_mul_mm_id_iq4_nl_f32_prec_f32")]] kernel mul_mm_id kernel_mul_mm_id<float, float, block_iq4_nl,  2,     dequantize_iq4_nl,  float, float>;
template [[host_name("kernel_mul_mm_id_iq4_xs_f32_prec_f32")]] kernel mul_mm_id kernel_mul_mm_id<float, float, block_iq4_xs,  QK_NL, dequantize_iq4_xs,  float, float>;
template [[host_name("kernel_mul_mm_id_tq2_0_f32_prec_f32")]]  kernel mul_mm_id kernel_mul_mm_id<float, float, block_tq2_0,   QK_NL, dequantize_tq2_0,   float, float>;

#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mm_id_bf16_f32_prec_f32")]] kernel mul_mm_id kernel_mul_mm_id<float, float, bfloat4x4, 1, dequantize_bf16, bfloat, float>;
#endif

template [[host_name("kernel_mul_mm_id_f32_f16")]]     kernel mul_mm_id kernel_mul_mm_id<half, half, float4x4,   1, dequantize_f32,  float, half>;
template [[host_name("kernel_mul_mm_id_f16_f16")]]     kernel mul_mm_id kernel_mul_mm_id<half, half, half4x4,    1, dequantize_f16,  half,  half>;
template [[host_name("kernel_mul_mm_id_q1_0_f16")]]    kernel mul_mm_id kernel_mul_mm_id<half, half, block_q1_0, 8, dequantize_q1_0, float, half>;
template [[host_name("kernel_mul_mm_id_q2_0_f16")]]    kernel mul_mm_id kernel_mul_mm_id<half, half, block_q2_0, 4, dequantize_q2_0, float, half>;
template [[host_name("kernel_mul_mm_id_q4_0_f16")]]    kernel mul_mm_id kernel_mul_mm_id<half, half, block_q4_0, 2, dequantize_q4_0, float, half>;
template [[host_name("kernel_mul_mm_id_q4_1_f16")]]    kernel mul_mm_id kernel_mul_mm_id<half, half, block_q4_1, 2, dequantize_q4_1, float, half>;
template [[host_name("kernel_mul_mm_id_q5_0_f16")]]    kernel mul_mm_id kernel_mul_mm_id<half, half, block_q5_0, 2, dequantize_q5_0, float, half>;
template [[host_name("kernel_mul_mm_id_q5_1_f16")]]    kernel mul_mm_id kernel_mul_mm_id<half, half, block_q5_1, 2, dequantize_q5_1, float, half>;
template [[host_name("kernel_mul_mm_id_q8_0_f16")]]    kernel mul_mm_id kernel_mul_mm_id<half, half, block_q8_0, 2, dequantize_q8_0, float, half>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mm_id_mxfp4_f16")]]   kernel mul_mm_id kernel_mul_mm_id<bfloat, bfloat, block_mxfp4, 2, dequantize_mxfp4, float, half>;
template [[host_name("kernel_mul_mm_id_nvfp4_f16")]]   kernel mul_mm_id kernel_mul_mm_id<bfloat, bfloat, block_nvfp4, 4, dequantize_nvfp4, float, half>;
#else
template [[host_name("kernel_mul_mm_id_mxfp4_f16")]]   kernel mul_mm_id kernel_mul_mm_id<half, half, block_mxfp4, 2, dequantize_mxfp4, float, half>;
template [[host_name("kernel_mul_mm_id_nvfp4_f16")]]   kernel mul_mm_id kernel_mul_mm_id<half, half, block_nvfp4, 4, dequantize_nvfp4, float, half>;
#endif
template [[host_name("kernel_mul_mm_id_q2_K_f16")]]    kernel mul_mm_id kernel_mul_mm_id<half, half, block_q2_K,    QK_NL, dequantize_q2_K,    float, half>;
template [[host_name("kernel_mul_mm_id_q3_K_f16")]]    kernel mul_mm_id kernel_mul_mm_id<half, half, block_q3_K,    QK_NL, dequantize_q3_K,    float, half>;
template [[host_name("kernel_mul_mm_id_q4_K_f16")]]    kernel mul_mm_id kernel_mul_mm_id<half, half, block_q4_K,    QK_NL, dequantize_q4_K,    float, half>;
template [[host_name("kernel_mul_mm_id_q5_K_f16")]]    kernel mul_mm_id kernel_mul_mm_id<half, half, block_q5_K,    QK_NL, dequantize_q5_K,    float, half>;
template [[host_name("kernel_mul_mm_id_q6_K_f16")]]    kernel mul_mm_id kernel_mul_mm_id<half, half, block_q6_K,    QK_NL, dequantize_q6_K,    float, half>;
template [[host_name("kernel_mul_mm_id_iq2_xxs_f16")]] kernel mul_mm_id kernel_mul_mm_id<half, half, block_iq2_xxs, QK_NL, dequantize_iq2_xxs, float, half>;
template [[host_name("kernel_mul_mm_id_iq2_xs_f16")]]  kernel mul_mm_id kernel_mul_mm_id<half, half, block_iq2_xs,  QK_NL, dequantize_iq2_xs,  float, half>;
template [[host_name("kernel_mul_mm_id_iq3_xxs_f16")]] kernel mul_mm_id kernel_mul_mm_id<half, half, block_iq3_xxs, QK_NL, dequantize_iq3_xxs, float, half>;
template [[host_name("kernel_mul_mm_id_iq3_s_f16")]]   kernel mul_mm_id kernel_mul_mm_id<half, half, block_iq3_s,   QK_NL, dequantize_iq3_s,   float, half>;
template [[host_name("kernel_mul_mm_id_iq2_s_f16")]]   kernel mul_mm_id kernel_mul_mm_id<half, half, block_iq2_s,   QK_NL, dequantize_iq2_s,   float, half>;
template [[host_name("kernel_mul_mm_id_iq1_s_f16")]]   kernel mul_mm_id kernel_mul_mm_id<half, half, block_iq1_s,   QK_NL, dequantize_iq1_s,   float, half>;
template [[host_name("kernel_mul_mm_id_iq1_m_f16")]]   kernel mul_mm_id kernel_mul_mm_id<half, half, block_iq1_m,   QK_NL, dequantize_iq1_m,   float, half>;
template [[host_name("kernel_mul_mm_id_iq4_nl_f16")]]  kernel mul_mm_id kernel_mul_mm_id<half, half, block_iq4_nl,  2,     dequantize_iq4_nl,  float, half>;
template [[host_name("kernel_mul_mm_id_iq4_xs_f16")]]  kernel mul_mm_id kernel_mul_mm_id<half, half, block_iq4_xs,  QK_NL, dequantize_iq4_xs,  float, half>;
template [[host_name("kernel_mul_mm_id_tq2_0_f16")]]   kernel mul_mm_id kernel_mul_mm_id<half, half, block_tq2_0,   QK_NL, dequantize_tq2_0,   float, half>;
