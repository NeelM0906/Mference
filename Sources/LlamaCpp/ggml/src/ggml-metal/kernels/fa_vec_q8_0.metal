#include "common.h"
#include "dequantize.h"
#include "fa_vec_common.metal"

#define FA_TYPES \
    half, \
    half, \
    half, \
    float, \
    float, \
    float

#define FA_TYPES_F32 \
    half, \
    float, \
    float, \
    float, \
    float, \
    float

typedef decltype(kernel_flash_attn_ext_vec<FA_TYPES, half4, 1, dequantize_f16_t4, half4, 1, dequantize_f16_t4, 128, 128, 4>) flash_attn_ext_vec_t;

template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk32_dv32")]]   kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 32, 32, 4>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk32_dv32_q2_ne4")]]   kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 32, 32, 4, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk32_dv32_q4_ne4")]]   kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 32, 32, 4, 4>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk64_dv64")]]   kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 64, 64, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk64_dv64_q1_ne4")]]   kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 64, 64, 4, 1>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk64_dv64_q2_ne2")]]   kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 64, 64, 2, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk64_dv64_q2_ne4")]]   kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 64, 64, 4, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk64_dv64_q4_ne2")]]   kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 64, 64, 2, 4>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk64_dv64_q4_ne4")]]   kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 64, 64, 4, 4>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk96_dv96")]]   kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 96, 96, 4>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk96_dv96_q2_ne4")]]   kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 96, 96, 4, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk96_dv96_q4_ne4")]]   kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 96, 96, 4, 4>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk96_dv64")]]   kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 96, 64, 4>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk96_dv64_q2_ne4")]]   kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 96, 64, 4, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk96_dv64_q4_ne4")]]   kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 96, 64, 4, 4>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk128_dv128")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 128, 128, 1>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk128_dv128_q1_ne2")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 128, 128, 2, 1>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk128_dv128_q1_ne4")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 128, 128, 4, 1>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk128_dv128_q2_ne1")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 128, 128, 1, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk128_dv128_q2_ne2")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 128, 128, 2, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk128_dv128_q2_ne4")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 128, 128, 4, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk128_dv128_q4_ne1")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 128, 128, 1, 4>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk128_dv128_q4_ne2")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 128, 128, 2, 4>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk128_dv128_q4_ne4")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 128, 128, 4, 4>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk128_dv96")]]   kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 128, 96, 4>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk128_dv96_q2_ne4")]]   kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 128, 96, 4, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk128_dv96_q4_ne4")]]   kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 128, 96, 4, 4>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk192_dv192")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 192, 192, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk192_dv192_q1_ne4")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 192, 192, 4, 1>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk192_dv192_q2_ne2")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 192, 192, 2, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk192_dv192_q2_ne4")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 192, 192, 4, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk192_dv192_q4_ne2")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 192, 192, 2, 4>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk192_dv192_q4_ne4")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 192, 192, 4, 4>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk192_dv128")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 192, 128, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk192_dv128_q1_ne4")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 192, 128, 4, 1>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk192_dv128_q2_ne2")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 192, 128, 2, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk192_dv128_q2_ne4")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 192, 128, 4, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk192_dv128_q4_ne2")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 192, 128, 2, 4>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk192_dv128_q4_ne4")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 192, 128, 4, 4>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk256_dv256")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 256, 256, 1>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk256_dv256_q1_ne2")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 256, 256, 2, 1>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk256_dv256_q1_ne4")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 256, 256, 4, 1>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk256_dv256_q2_ne1")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 256, 256, 1, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk256_dv256_q2_ne2")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 256, 256, 2, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk256_dv256_q2_ne4")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 256, 256, 4, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk256_dv256_q4_ne1")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 256, 256, 1, 4>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk256_dv256_q4_ne2")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 256, 256, 2, 4>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk256_dv256_q4_ne4")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 256, 256, 4, 4>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk320_dv256")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 320, 256, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk320_dv256_q1_ne4")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 320, 256, 4, 1>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk320_dv256_q2_ne2")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 320, 256, 2, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk320_dv256_q2_ne4")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 320, 256, 4, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk320_dv256_q4_ne2")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 320, 256, 2, 4>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk320_dv256_q4_ne4")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 320, 256, 4, 4>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk512_dv512")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 512, 512, 1>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk512_dv512_q1_ne2")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 512, 512, 2, 1>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk512_dv512_q1_ne4")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 512, 512, 4, 1>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk512_dv512_q2_ne1")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 512, 512, 1, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk512_dv512_q2_ne2")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 512, 512, 2, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk512_dv512_q2_ne4")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 512, 512, 4, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk512_dv512_q4_ne1")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 512, 512, 1, 4>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk512_dv512_q4_ne2")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 512, 512, 2, 4>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk512_dv512_q4_ne4")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 512, 512, 4, 4>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk576_dv512")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 576, 512, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk576_dv512_q1_ne4")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 576, 512, 4, 1>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk576_dv512_q2_ne2")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 576, 512, 2, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk576_dv512_q2_ne4")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 576, 512, 4, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk576_dv512_q4_ne2")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 576, 512, 2, 4>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk576_dv512_q4_ne4")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 576, 512, 4, 4>;

#undef FA_TYPES
#undef FA_TYPES_F32

// MiniCPM5 single-token Q8_0 attention. Load each 32-key tile for 2
// adjacent query heads. The generic NE=4 path uses four groups of eight
// lanes, half4 dequantization and four independent weighted value sums.
template<ushort HK>
kernel void kernel_mference_attn_vec_q8(
        constant ggml_metal_kargs_flash_attn_ext_vec & a [[buffer(0)]],
        device const float4 * q      [[buffer(1)]],
        device const block_q8_0 * k  [[buffer(2)]],
        device const block_q8_0 * v  [[buffer(3)]],
        device const half * mask     [[buffer(4)]],
        device float4 * dst          [[buffer(7)]],
        threadgroup float4 * tmp     [[threadgroup(0)]],
        uint3 tg    [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg   [[simdgroup_index_in_threadgroup]]) {
    constexpr ushort NH = 2, T = 32, GQA = 32 / HK, STRIDE = HK * 4;
    const int nsg = FC_flash_attn_ext_vec_nsg;
    const uint head = tg.y*NH, group = tg.z;
    const ushort tx = lane%8, ty = lane/8;
    const uint offset = (head/GQA)*4; // GQA query heads per KV head, four blocks per head
    device float2 * meta = (device float2 *)(dst + 32*32*T);
    half4 query[NH][4];
    float4 out[NH];
    float m[NH], s[NH];
    FOR_UNROLL (ushort h = 0; h < NH; ++h) {
        m[h] = -FLT_MAX/2;
        s[h] = 0.0f;
        FOR_UNROLL (ushort i = 0; i < 4; ++i) {
            query[h][i] = half4(q[(head+h)*T + i*8 + tx]);
        }
        out[h] = 0.0f;
    }
    for (uint start = (group*nsg + sg)*T; start < uint(a.ne11); start += nsg*1024u) {
        const half bias = mask[start + lane];
        if (simd_max(bias) <= -MAXHALF) {
            continue;
        }
        device const block_q8_0 * pk = k + offset + start*STRIDE;
        device const block_q8_0 * pv = v + offset + start*STRIDE;
        float score[NH];
        FOR_UNROLL (ushort h = 0; h < NH; ++h) {
            score[h] = 0.0f;
        }
        #pragma clang loop unroll_count(2)
        for (ushort c = 0; c < 8; ++c) {
            float sums[NH];
            FOR_UNROLL (ushort h = 0; h < NH; ++h) {
                sums[h] = 0.0f;
            }
            FOR_UNROLL (ushort i = 0; i < 4; ++i) {
                half4 key;
                dequantize_q8_0_t4(pk + (4*c+ty)*STRIDE + i, tx, key);
                FOR_UNROLL (ushort h = 0; h < NH; ++h) {
                    sums[h] += dot(float4(key), float4(query[h][i]));
                }
            }
            FOR_UNROLL (ushort h = 0; h < NH; ++h) {
                float x = sums[h];
                x += simd_shuffle_down(x, 4);
                x += simd_shuffle_down(x, 2);
                x += simd_shuffle_down(x, 1);
                const float y = simd_shuffle(x, (lane%4)*8);
                score[h] = select(score[h], y, lane/4 == c);
            }
        }
        float p[NH];
        float4 lo[NH][4];
        FOR_UNROLL (ushort h = 0; h < NH; ++h) {
            const float x = fma(score[h], a.scale, float(bias));
            const float old = m[h];
            m[h] = simd_max(max(old, x));
            const float ms = exp(old - m[h]);
            p[h] = exp(x - m[h]);
            s[h] = s[h]*ms + simd_sum(p[h]);
            // The original threadgroup store rounds before the addition.
            // Keep that FP32 boundary when the partial stays in registers.
            out[h] = simd_shuffle(out[h]*ms, lane);
            FOR_UNROLL (ushort i = 0; i < 4; ++i) {
                lo[h][i] = 0.0f;
            }
        }
        #pragma clang loop unroll_count(8)
        for (ushort c = 0; c < 8; ++c) {
            FOR_UNROLL (ushort i = 0; i < 4; ++i) {
                half4 value;
                dequantize_q8_0_t4(pv + (4*c+i)*STRIDE + ty, tx, value);
                FOR_UNROLL (ushort h = 0; h < NH; ++h) {
                    const float4 weight = float4(simd_shuffle(p[h], 4*c+i));
                    lo[h][i] = fma(float4(value), weight, lo[h][i]);
                }
            }
        }
        // NE=4 reduces lanes with shuffle offsets 16 then 8.
        FOR_UNROLL (ushort h = 0; h < NH; ++h) {
            const float4 even = lo[h][0] + simd_shuffle(lo[h][2], lane);
            const float4 odd  = lo[h][1] + simd_shuffle(lo[h][3], lane);
            out[h] += simd_shuffle(even + simd_shuffle(odd, lane), lane);
        }
    }

    // Same ordered partials and merge tree as the paired F16 reducer.
    if (nsg > 1) {
        threadgroup float2 * sm = (threadgroup float2 *)(tmp + nsg*NH*T);
        for (ushort r = nsg/2; r > 0; r /= 2) {
            if (sg >= r && sg < 2*r) {
                FOR_UNROLL (ushort h = 0; h < NH; ++h) {
                    if (lane == 0) {
                        sm[sg*NH + h] = float2(s[h], m[h]);
                    }
                    tmp[(sg*NH + h)*T + lane] = out[h];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg < r) {
                FOR_UNROLL (ushort h = 0; h < NH; ++h) {
                    const float2 b = sm[(sg+r)*NH + h];
                    const float mx = max(m[h], b.y);
                    const float a0 = exp(m[h] - mx), a1 = exp(b.y - mx);
                    s[h] = fma(b.x, a1, s[h]*a0);
                    m[h] = mx;
                    const float4 other = tmp[((sg+r)*NH + h)*T + lane];
                    out[h] = fma(other, float4(a1), out[h]*a0);
                }
            }
        }
    }
    if (sg == 0) {
        FOR_UNROLL (ushort h = 0; h < NH; ++h) {
            if (lane == 0) {
                meta[(head+h)*32 + group] = float2(s[h], m[h]);
            }
            dst[((head+h)*32 + group)*T + lane] = out[h];
        }
    }
}

typedef decltype(kernel_mference_attn_vec_q8<2>) mference_attn_vec_q8_t;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_minicpm_h2")]] kernel mference_attn_vec_q8_t kernel_mference_attn_vec_q8<2>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_k2_h2")]]      kernel mference_attn_vec_q8_t kernel_mference_attn_vec_q8<8>;

// Swift-Qwen4 sparse prefill. Four queries share each pair of K/V loads.
// Keep the vector kernel's two dot products, SIMD sum and ascending
// 32-key softmax updates for every head. No change to QSA selection.
template<bool Q8>
static inline float4 mference_qsa_value(device const char * data, uint row, ushort lane, ushort i) {
    if (Q8) {
        half4 x;
        dequantize_q8_0_t4((device const block_q8_0 *)data + row*8 + 4*i + lane/8, lane%8, x);
        return float4(x);
    }
    return float4(((device const half4 *)data)[row*64 + 32*i + lane]);
}

template<bool Q8, ushort UK, ushort UV>
kernel void kernel_mference_attn_qsa(
        constant ggml_metal_kargs_flash_attn_ext_vec & a [[buffer(0)]],
        device const float4 * q [[buffer(1)]],
        device const char * k [[buffer(2)]],
        device const char * v [[buffer(3)]],
        device const half * mask [[buffer(4)]],
        device float4 * dst [[buffer(7)]],
        device const int * ids [[buffer(8)]],
        uint3 tg [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr ushort NH = 4;
    const uint token = tg.x;
    const uint head = tg.y*NH;
    const uint kv_head = head/8;
    const uint row = token*16 + head;
    mask += token*uint(a.nb31/2);
    ids += token*uint(a.n_kv_max_padded);
    half4 query[NH][2];
    float4 out[NH][2];
    float m[NH], s[NH];
    FOR_UNROLL (ushort h = 0; h < NH; ++h) {
        m[h] = -FLT_MAX/2;
        s[h] = 0.0f;
        FOR_UNROLL (ushort i = 0; i < 2; ++i) {
            query[h][i] = half4(q[(row+h)*64 + 32*i + lane]);
            out[h][i] = 0.0f;
        }
    }
    for (uint b = sg*32; b < uint(a.n_kv_max_padded); b += 128) {
        const int index = ids[b + lane];
        // The indexer pads a sorted row with -1. No later block can be
        // populated once its first index is padding.
        const int first = simd_shuffle(index, 0);
        if (first < 0) {
            break;
        }
        const half bias = index < 0 ? -MAXHALF : mask[index];
        if (simd_max(bias) <= -MAXHALF) {
            continue;
        }
        // Feed inactive lanes an existing row, then give them zero
        // weight. Never gather an unselected or negative cache offset.
        const uint source = uint(index < 0 ? first : index)*2 + kv_head;
        float score[NH];
        FOR_UNROLL (ushort h = 0; h < NH; ++h) {
            score[h] = 0.0f;
        }
        #pragma clang loop unroll_count(UK)
        for (ushort c = 0; c < 32; ++c) {
            const uint pos = simd_shuffle(source, c);
            const float4 k0 = mference_qsa_value<Q8>(k, pos, lane, 0);
            const float4 k1 = mference_qsa_value<Q8>(k, pos, lane, 1);
            FOR_UNROLL (ushort h = 0; h < NH; ++h) {
                const float x = simd_sum(dot(k0, float4(query[h][0])) + dot(k1, float4(query[h][1])));
                score[h] = select(score[h], x, lane == c);
            }
        }
        float p[NH];
        float4 lo[NH][2];
        FOR_UNROLL (ushort h = 0; h < NH; ++h) {
            const float x = fma(index < 0 ? 0.0f : score[h], a.scale, float(bias));
            const float old = m[h];
            m[h] = simd_max(max(old, x));
            const float ms = exp(old - m[h]);
            p[h] = exp(x - m[h]);
            s[h] = s[h]*ms + simd_sum(p[h]);
            // Round each rescale before the next value addition.
            FOR_UNROLL (ushort i = 0; i < 2; ++i) {
                out[h][i] = simd_shuffle(out[h][i]*ms, lane);
                lo[h][i] = 0.0f;
            }
            if (index < 0) {
                p[h] = 0.0f;
            }
        }
        #pragma clang loop unroll_count(UV)
        for (ushort c = 0; c < 32; ++c) {
            const uint pos = simd_shuffle(source, c);
            const float4 v0 = mference_qsa_value<Q8>(v, pos, lane, 0);
            const float4 v1 = mference_qsa_value<Q8>(v, pos, lane, 1);
            FOR_UNROLL (ushort h = 0; h < NH; ++h) {
                const float weight = simd_shuffle(p[h], c);
                lo[h][0] += v0*weight;
                lo[h][1] += v1*weight;
            }
        }
        FOR_UNROLL (ushort h = 0; h < NH; ++h) {
            out[h][0] += lo[h][0];
            out[h][1] += lo[h][1];
        }
    }
    // Each of the three donor SIMD groups owns disjoint slots. Groups
    // 0 and 1 merge 2 and 3 before group 0 merges the updated group 1.
    threadgroup float2 state[3*NH];
    threadgroup float4 parts[3*NH*64];
    for (ushort r = 2; r > 0; r /= 2) {
        if (sg >= r && sg < 2*r) {
            FOR_UNROLL (ushort h = 0; h < NH; ++h) {
                const ushort pos = (sg-1)*NH + h;
                if (lane == 0) {
                    state[pos] = float2(s[h], m[h]);
                }
                FOR_UNROLL (ushort i = 0; i < 2; ++i) {
                    parts[pos*64 + i*32 + lane] = out[h][i];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < r) {
            FOR_UNROLL (ushort h = 0; h < NH; ++h) {
                const ushort pos = (sg+r-1)*NH + h;
                const float2 other = state[pos];
                const float mx = max(m[h], other.y);
                const float a0 = exp(m[h] - mx), a1 = exp(other.y - mx);
                s[h] = fma(other.x, a1, s[h]*a0);
                m[h] = mx;
                FOR_UNROLL (ushort i = 0; i < 2; ++i) {
                    const float4 value = parts[pos*64 + i*32 + lane];
                    out[h][i] = fma(value, float4(a1), out[h][i]*a0);
                }
            }
        }
    }
    if (sg == 0) {
        FOR_UNROLL (ushort h = 0; h < NH; ++h) {
            const float norm = s[h] == 0.0f ? 0.0f : 1.0f/s[h];
            FOR_UNROLL (ushort i = 0; i < 2; ++i) {
                dst[(row+h)*64 + i*32 + lane] = out[h][i]*norm;
            }
        }
    }
}

typedef decltype(kernel_mference_attn_qsa<false, 2, 4>) mference_attn_qsa_t;
template [[host_name("kernel_flash_attn_ext_vec_f16_swift_h4")]]  kernel mference_attn_qsa_t kernel_mference_attn_qsa<false, 2, 4>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_swift_h4")]] kernel mference_attn_qsa_t kernel_mference_attn_qsa<true,  1, 2>;

// Expand each Q8_0 block once into interleaved F16 rows. The host only
// dispatches complete threadgroups in already allocated vector scratch.
[[host_name("kernel_flash_attn_ext_vec_q8_0_swift_stage")]]
kernel void kernel_mference_attn_qsa_stage(
        device const block_q8_0 * k [[buffer(0)]],
        device const block_q8_0 * v [[buffer(1)]],
        device half4 * dk [[buffer(2)]],
        device half4 * dv [[buffer(3)]],
        uint tid [[thread_position_in_grid]]) {
    half4 key, value;
    dequantize_q8_0_t4(k + tid/8, tid%8, key);
    dequantize_q8_0_t4(v + tid/8, tid%8, value);
    dk[tid] = key;
    dv[tid] = value;
}
