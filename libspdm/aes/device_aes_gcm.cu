// =============================================================================
// device_aes_gcm.cu   — 并行 GHASH 优化版
//
// 核心改动：
//   * 新增 d_compute_h_powers()        在 setup 时预算 H^1..H^N 到 shared memory
//   * 新增 d_ghash_data_parallel()     32 线程协同的 GHASH（"Aggregated GHASH"）
//   * d_gcm_setup_parallel()           取代旧 d_gcm_setup
//   * d_gcm_compute_tag_parallel()     取代旧 d_gcm_compute_tag
//   * device_aes_gcm_encrypt/decrypt   切换到上述并行路径
//
// 算法原理（标准 GHASH 累加链展开）：
//   Y_n = X_1·H^n + X_2·H^(n-1) + ... + X_n·H^1     （'+' 即 GF(2) 上 XOR）
//
// 把数据按 N=32 块为一组处理：
//   组首块吸收当前 acc：input_0 = block_0 XOR Y_old
//   thread tid 算 partial_tid = input_tid · H^(N - tid)
//   然后 32 个 partial 在 shared memory 做 5 轮 tree-XOR 归约 → 新 Y_old
//
// 这样把原本 O(num_blocks) 串行的 GHASH 变成 O(num_blocks/N) 并行，加速 ~32×。
// =============================================================================

#include "device_aes_gcm.cuh"
#include <stdint.h>
#include <string.h>


// =============================================================================
// Section 1 – CPU-side key expansion (Standard FIPS-197 AES-128)
// =============================================================================

static const uint8_t h_sbox[256] = {
    0x63,0x7c,0x77,0x7b,0xf2,0x6b,0x6f,0xc5,0x30,0x01,0x67,0x2b,0xfe,0xd7,0xab,0x76,
    0xca,0x82,0xc9,0x7d,0xfa,0x59,0x47,0xf0,0xad,0xd4,0xa2,0xaf,0x9c,0xa4,0x72,0xc0,
    0xb7,0xfd,0x93,0x26,0x36,0x3f,0xf7,0xcc,0x34,0xa5,0xe5,0xf1,0x71,0xd8,0x31,0x15,
    0x04,0xc7,0x23,0xc3,0x18,0x96,0x05,0x9a,0x07,0x12,0x80,0xe2,0xeb,0x27,0xb2,0x75,
    0x09,0x83,0x2c,0x1a,0x1b,0x6e,0x5a,0xa0,0x52,0x3b,0xd6,0xb3,0x29,0xe3,0x2f,0x84,
    0x53,0xd1,0x00,0xed,0x20,0xfc,0xb1,0x5b,0x6a,0xcb,0xbe,0x39,0x4a,0x4c,0x58,0xcf,
    0xd0,0xef,0xaa,0xfb,0x43,0x4d,0x33,0x85,0x45,0xf9,0x02,0x7f,0x50,0x3c,0x9f,0xa8,
    0x51,0xa3,0x40,0x8f,0x92,0x9d,0x38,0xf5,0xbc,0xb6,0xda,0x21,0x10,0xff,0xf3,0xd2,
    0xcd,0x0c,0x13,0xec,0x5f,0x97,0x44,0x17,0xc4,0xa7,0x7e,0x3d,0x64,0x5d,0x19,0x73,
    0x60,0x81,0x4f,0xdc,0x22,0x2a,0x90,0x88,0x46,0xee,0xb8,0x14,0xde,0x5e,0x0b,0xdb,
    0xe0,0x32,0x3a,0x0a,0x49,0x06,0x24,0x5c,0xc2,0xd3,0xac,0x62,0x91,0x95,0xe4,0x79,
    0xe7,0xc8,0x37,0x6d,0x8d,0xd5,0x4e,0xa9,0x6c,0x56,0xf4,0xea,0x65,0x7a,0xae,0x08,
    0xba,0x78,0x25,0x2e,0x1c,0xa6,0xb4,0xc6,0xe8,0xdd,0x74,0x1f,0x4b,0xbd,0x8b,0x8a,
    0x70,0x3e,0xb5,0x66,0x48,0x03,0xf6,0x0e,0x61,0x35,0x57,0xb9,0x86,0xc1,0x1d,0x9e,
    0xe1,0xf8,0x98,0x11,0x69,0xd9,0x8e,0x94,0x9b,0x1e,0x87,0xe9,0xce,0x55,0x28,0xdf,
    0x8c,0xa1,0x89,0x0d,0xbf,0xe6,0x42,0x68,0x41,0x99,0x2d,0x0f,0xb0,0x54,0xbb,0x16
};

static const uint32_t h_rcon[11] = {
    0x00000000u,0x01000000u,0x02000000u,0x04000000u,0x08000000u,
    0x10000000u,0x20000000u,0x40000000u,0x80000000u,0x1b000000u,0x36000000u
};

void aes128_expand_key_std(const uint8_t key[16], uint32_t rk[AES128_RK_WORDS])
{
    for (int i = 0; i < 4; ++i) {
        rk[i] = ((uint32_t)key[4*i  ] << 24)
               |((uint32_t)key[4*i+1] << 16)
               |((uint32_t)key[4*i+2] <<  8)
               | (uint32_t)key[4*i+3];
    }
    for (int i = 4; i < AES128_RK_WORDS; ++i) {
        uint32_t t = rk[i - 1];
        if ((i & 3) == 0) {
            t = (t << 8) | (t >> 24);
            t = ((uint32_t)h_sbox[(t >> 24) & 0xff] << 24)
              | ((uint32_t)h_sbox[(t >> 16) & 0xff] << 16)
              | ((uint32_t)h_sbox[(t >>  8) & 0xff] <<  8)
              |  (uint32_t)h_sbox[(t       ) & 0xff];
            t ^= h_rcon[i >> 2];
        }
        rk[i] = rk[i - 4] ^ t;
    }
}

// =============================================================================
// Section 1b – Device-side AES-128 key expansion
// =============================================================================

static __constant__ uint8_t d_sbox[256] = {
    0x63,0x7c,0x77,0x7b,0xf2,0x6b,0x6f,0xc5,0x30,0x01,0x67,0x2b,0xfe,0xd7,0xab,0x76,
    0xca,0x82,0xc9,0x7d,0xfa,0x59,0x47,0xf0,0xad,0xd4,0xa2,0xaf,0x9c,0xa4,0x72,0xc0,
    0xb7,0xfd,0x93,0x26,0x36,0x3f,0xf7,0xcc,0x34,0xa5,0xe5,0xf1,0x71,0xd8,0x31,0x15,
    0x04,0xc7,0x23,0xc3,0x18,0x96,0x05,0x9a,0x07,0x12,0x80,0xe2,0xeb,0x27,0xb2,0x75,
    0x09,0x83,0x2c,0x1a,0x1b,0x6e,0x5a,0xa0,0x52,0x3b,0xd6,0xb3,0x29,0xe3,0x2f,0x84,
    0x53,0xd1,0x00,0xed,0x20,0xfc,0xb1,0x5b,0x6a,0xcb,0xbe,0x39,0x4a,0x4c,0x58,0xcf,
    0xd0,0xef,0xaa,0xfb,0x43,0x4d,0x33,0x85,0x45,0xf9,0x02,0x7f,0x50,0x3c,0x9f,0xa8,
    0x51,0xa3,0x40,0x8f,0x92,0x9d,0x38,0xf5,0xbc,0xb6,0xda,0x21,0x10,0xff,0xf3,0xd2,
    0xcd,0x0c,0x13,0xec,0x5f,0x97,0x44,0x17,0xc4,0xa7,0x7e,0x3d,0x64,0x5d,0x19,0x73,
    0x60,0x81,0x4f,0xdc,0x22,0x2a,0x90,0x88,0x46,0xee,0xb8,0x14,0xde,0x5e,0x0b,0xdb,
    0xe0,0x32,0x3a,0x0a,0x49,0x06,0x24,0x5c,0xc2,0xd3,0xac,0x62,0x91,0x95,0xe4,0x79,
    0xe7,0xc8,0x37,0x6d,0x8d,0xd5,0x4e,0xa9,0x6c,0x56,0xf4,0xea,0x65,0x7a,0xae,0x08,
    0xba,0x78,0x25,0x2e,0x1c,0xa6,0xb4,0xc6,0xe8,0xdd,0x74,0x1f,0x4b,0xbd,0x8b,0x8a,
    0x70,0x3e,0xb5,0x66,0x48,0x03,0xf6,0x0e,0x61,0x35,0x57,0xb9,0x86,0xc1,0x1d,0x9e,
    0xe1,0xf8,0x98,0x11,0x69,0xd9,0x8e,0x94,0x9b,0x1e,0x87,0xe9,0xce,0x55,0x28,0xdf,
    0x8c,0xa1,0x89,0x0d,0xbf,0xe6,0x42,0x68,0x41,0x99,0x2d,0x0f,0xb0,0x54,0xbb,0x16
};

static __constant__ uint32_t d_rcon[11] = {
    0x00000000u,0x01000000u,0x02000000u,0x04000000u,0x08000000u,
    0x10000000u,0x20000000u,0x40000000u,0x80000000u,0x1b000000u,0x36000000u
};

__device__ void d_aes128_expand_key(const uint8_t key[16], uint32_t rk[44])
{
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        rk[i] = ((uint32_t)key[4*i    ] << 24)
               |((uint32_t)key[4*i + 1] << 16)
               |((uint32_t)key[4*i + 2] <<  8)
               | (uint32_t)key[4*i + 3];
    }
    #pragma unroll
    for (int i = 4; i < 44; ++i) {
        uint32_t t = rk[i - 1];
        if ((i & 3) == 0) {
            t = (t << 8) | (t >> 24);
            t = ((uint32_t)d_sbox[(t >> 24) & 0xffu] << 24)
              | ((uint32_t)d_sbox[(t >> 16) & 0xffu] << 16)
              | ((uint32_t)d_sbox[(t >>  8) & 0xffu] <<  8)
              |  (uint32_t)d_sbox[(t       ) & 0xffu];
            t ^= d_rcon[i >> 2];
        }
        rk[i] = rk[i - 4] ^ t;
    }
}

// =============================================================================
// Section 2 – AES T-table (Te0)
// =============================================================================

static __constant__ uint32_t d_Te0[256] = {
    0xc66363a5u,0xf87c7c84u,0xee777799u,0xf67b7b8du,0xfff2f20du,0xd66b6bbdu,
    0xde6f6fb1u,0x91c5c554u,0x60303050u,0x02010103u,0xce6767a9u,0x562b2b7du,
    0xe7fefe19u,0xb5d7d762u,0x4dababe6u,0xec76769au,0x8fcaca45u,0x1f82829du,
    0x89c9c940u,0xfa7d7d87u,0xeffafa15u,0xb25959ebu,0x8e4747c9u,0xfbf0f00bu,
    0x41adadecu,0xb3d4d467u,0x5fa2a2fdu,0x45afafeau,0x239c9cbfu,0x53a4a4f7u,
    0xe4727296u,0x9bc0c05bu,0x75b7b7c2u,0xe1fdfd1cu,0x3d9393aeu,0x4c26266au,
    0x6c36365au,0x7e3f3f41u,0xf5f7f702u,0x83cccc4fu,0x6834345cu,0x51a5a5f4u,
    0xd1e5e534u,0xf9f1f108u,0xe2717193u,0xabd8d873u,0x62313153u,0x2a15153fu,
    0x0804040cu,0x95c7c752u,0x46232365u,0x9dc3c35eu,0x30181828u,0x379696a1u,
    0x0a05050fu,0x2f9a9ab5u,0x0e070709u,0x24121236u,0x1b80809bu,0xdfe2e23du,
    0xcdebeb26u,0x4e272769u,0x7fb2b2cdu,0xea75759fu,0x1209091bu,0x1d83839eu,
    0x582c2c74u,0x341a1a2eu,0x361b1b2du,0xdc6e6eb2u,0xb45a5aeeu,0x5ba0a0fbu,
    0xa45252f6u,0x763b3b4du,0xb7d6d661u,0x7db3b3ceu,0x5229297bu,0xdde3e33eu,
    0x5e2f2f71u,0x13848497u,0xa65353f5u,0xb9d1d168u,0x00000000u,0xc1eded2cu,
    0x40202060u,0xe3fcfc1fu,0x79b1b1c8u,0xb65b5bedu,0xd46a6abeu,0x8dcbcb46u,
    0x67bebed9u,0x7239394bu,0x944a4adeu,0x984c4cd4u,0xb05858e8u,0x85cfcf4au,
    0xbbd0d06bu,0xc5efef2au,0x4faaaae5u,0xedfbfb16u,0x864343c5u,0x9a4d4dd7u,
    0x66333355u,0x11858594u,0x8a4545cfu,0xe9f9f910u,0x04020206u,0xfe7f7f81u,
    0xa05050f0u,0x783c3c44u,0x259f9fbau,0x4ba8a8e3u,0xa25151f3u,0x5da3a3feu,
    0x804040c0u,0x058f8f8au,0x3f9292adu,0x219d9dbcu,0x70383848u,0xf1f5f504u,
    0x63bcbcdfu,0x77b6b6c1u,0xafdada75u,0x42212163u,0x20101030u,0xe5ffff1au,
    0xfdf3f30eu,0xbfd2d26du,0x81cdcd4cu,0x180c0c14u,0x26131335u,0xc3ecec2fu,
    0xbe5f5fe1u,0x359797a2u,0x884444ccu,0x2e171739u,0x93c4c457u,0x55a7a7f2u,
    0xfc7e7e82u,0x7a3d3d47u,0xc86464acu,0xba5d5de7u,0x3219192bu,0xe6737395u,
    0xc06060a0u,0x19818198u,0x9e4f4fd1u,0xa3dcdc7fu,0x44222266u,0x542a2a7eu,
    0x3b9090abu,0x0b888883u,0x8c4646cau,0xc7eeee29u,0x6bb8b8d3u,0x2814143cu,
    0xa7dede79u,0xbc5e5ee2u,0x160b0b1du,0xaddbdb76u,0xdbe0e03bu,0x64323256u,
    0x743a3a4eu,0x140a0a1eu,0x924949dbu,0x0c06060au,0x4824246cu,0xb85c5ce4u,
    0x9fc2c25du,0xbdd3d36eu,0x43acacefu,0xc46262a6u,0x399191a8u,0x319595a4u,
    0xd3e4e437u,0xf279798bu,0xd5e7e732u,0x8bc8c843u,0x6e373759u,0xda6d6db7u,
    0x018d8d8cu,0xb1d5d564u,0x9c4e4ed2u,0x49a9a9e0u,0xd86c6cb4u,0xac5656fau,
    0xf3f4f407u,0xcfeaea25u,0xca6565afu,0xf47a7a8eu,0x47aeaee9u,0x10080818u,
    0x6fbabad5u,0xf0787888u,0x4a25256fu,0x5c2e2e72u,0x381c1c24u,0x57a6a6f1u,
    0x73b4b4c7u,0x97c6c651u,0xcbe8e823u,0xa1dddd7cu,0xe874749cu,0x3e1f1f21u,
    0x964b4bddu,0x61bdbddcu,0x0d8b8b86u,0x0f8a8a85u,0xe0707090u,0x7c3e3e42u,
    0x71b5b5c4u,0xcc6666aau,0x904848d8u,0x06030305u,0xf7f6f601u,0x1c0e0e12u,
    0xc26161a3u,0x6a35355fu,0xae5757f9u,0x69b9b9d0u,0x17868691u,0x99c1c158u,
    0x3a1d1d27u,0x279e9eb9u,0xd9e1e138u,0xebf8f813u,0x2b9898b3u,0x22111133u,
    0xd26969bbu,0xa9d9d970u,0x078e8e89u,0x339494a7u,0x2d9b9bb6u,0x3c1e1e22u,
    0x15878792u,0xc9e9e920u,0x87cece49u,0xaa5555ffu,0x50282878u,0xa5dfdf7au,
    0x038c8c8fu,0x59a1a1f8u,0x09898980u,0x1a0d0d17u,0x65bfbfdau,0xd7e6e631u,
    0x844242c6u,0xd06868b8u,0x824141c3u,0x299999b0u,0x5a2d2d77u,0x1e0f0f11u,
    0x7bb0b0cbu,0xa85454fcu,0x6dbbbbd6u,0x2c16163au
};

// =============================================================================
// Section 3 – Single-block AES-128 encrypt
// =============================================================================

#define D_ROR32(x,n)  (((x) >> (n)) | ((x) << (32u - (n))))
#define D_LOAD_BE32(p) \
    (((uint32_t)(p)[0] << 24) | ((uint32_t)(p)[1] << 16) | \
     ((uint32_t)(p)[2] <<  8) |  (uint32_t)(p)[3])
#define D_STORE_BE32(p, v) \
    (p)[0] = (uint8_t)((v) >> 24); \
    (p)[1] = (uint8_t)((v) >> 16); \
    (p)[2] = (uint8_t)((v) >>  8); \
    (p)[3] = (uint8_t)((v)      )

__device__
void d_aes128_ecb_encrypt(
    const uint32_t* __restrict__ rk,
    const uint8_t   in[16],
    uint8_t         out[16])
{
    uint32_t s0 = D_LOAD_BE32(in +  0) ^ rk[0];
    uint32_t s1 = D_LOAD_BE32(in +  4) ^ rk[1];
    uint32_t s2 = D_LOAD_BE32(in +  8) ^ rk[2];
    uint32_t s3 = D_LOAD_BE32(in + 12) ^ rk[3];
    uint32_t t0, t1, t2, t3;

    #pragma unroll
    for (int r = 1; r < 10; ++r) {
        t0 =  d_Te0[ s0 >> 24        ]
            ^ D_ROR32(d_Te0[(s1 >> 16) & 0xffu],  8)
            ^ D_ROR32(d_Te0[(s2 >>  8) & 0xffu], 16)
            ^ D_ROR32(d_Te0[ s3        & 0xffu], 24)
            ^ rk[4*r    ];
        t1 =  d_Te0[ s1 >> 24        ]
            ^ D_ROR32(d_Te0[(s2 >> 16) & 0xffu],  8)
            ^ D_ROR32(d_Te0[(s3 >>  8) & 0xffu], 16)
            ^ D_ROR32(d_Te0[ s0        & 0xffu], 24)
            ^ rk[4*r + 1];
        t2 =  d_Te0[ s2 >> 24        ]
            ^ D_ROR32(d_Te0[(s3 >> 16) & 0xffu],  8)
            ^ D_ROR32(d_Te0[(s0 >>  8) & 0xffu], 16)
            ^ D_ROR32(d_Te0[ s1        & 0xffu], 24)
            ^ rk[4*r + 2];
        t3 =  d_Te0[ s3 >> 24        ]
            ^ D_ROR32(d_Te0[(s0 >> 16) & 0xffu],  8)
            ^ D_ROR32(d_Te0[(s1 >>  8) & 0xffu], 16)
            ^ D_ROR32(d_Te0[ s2        & 0xffu], 24)
            ^ rk[4*r + 3];
        s0 = t0; s1 = t1; s2 = t2; s3 = t3;
    }

    t0 = ((uint32_t)d_sbox[ s0 >> 24        ] << 24)
       | ((uint32_t)d_sbox[(s1 >> 16) & 0xffu] << 16)
       | ((uint32_t)d_sbox[(s2 >>  8) & 0xffu] <<  8)
       |  (uint32_t)d_sbox[ s3        & 0xffu];
    t0 ^= rk[40];
    t1 = ((uint32_t)d_sbox[ s1 >> 24        ] << 24)
       | ((uint32_t)d_sbox[(s2 >> 16) & 0xffu] << 16)
       | ((uint32_t)d_sbox[(s3 >>  8) & 0xffu] <<  8)
       |  (uint32_t)d_sbox[ s0        & 0xffu];
    t1 ^= rk[41];
    t2 = ((uint32_t)d_sbox[ s2 >> 24        ] << 24)
       | ((uint32_t)d_sbox[(s3 >> 16) & 0xffu] << 16)
       | ((uint32_t)d_sbox[(s0 >>  8) & 0xffu] <<  8)
       |  (uint32_t)d_sbox[ s1        & 0xffu];
    t2 ^= rk[42];
    t3 = ((uint32_t)d_sbox[ s3 >> 24        ] << 24)
       | ((uint32_t)d_sbox[(s0 >> 16) & 0xffu] << 16)
       | ((uint32_t)d_sbox[(s1 >>  8) & 0xffu] <<  8)
       |  (uint32_t)d_sbox[ s2        & 0xffu];
    t3 ^= rk[43];

    D_STORE_BE32(out +  0, t0);
    D_STORE_BE32(out +  4, t1);
    D_STORE_BE32(out +  8, t2);
    D_STORE_BE32(out + 12, t3);
}

#undef D_ROR32
#undef D_LOAD_BE32
#undef D_STORE_BE32


// =============================================================================
// Section 4 – GF(2^128) multiplication for GHASH (NIST bit-reflected)
// =============================================================================
//
// 注意：GCM 规范（NIST SP 800-38D）使用位反射多项式表示 —— 数据是大端字节，
// 但 bit 0（高位）对应 GF(2^128) 的最高次系数。所以乘法循环用 RIGHT shift，
// 规约多项式是 0xE100000000000000（即 x^128 + x^7 + x^2 + x + 1 的反射）。
// 这个实现是对的，不要换成 0x87 + 左移那一套（那是非反射形式，与 GCM 不兼容）。
// =============================================================================

// （非 static，外部 kernel 可复用）
__device__
void d_gf128_mul(uint8_t res[16], const uint8_t a[16], const uint8_t b[16])
{
    uint64_t Z_hi = 0, Z_lo = 0;

    uint64_t V_hi = ((uint64_t)a[ 0] << 56) | ((uint64_t)a[ 1] << 48) |
                    ((uint64_t)a[ 2] << 40) | ((uint64_t)a[ 3] << 32) |
                    ((uint64_t)a[ 4] << 24) | ((uint64_t)a[ 5] << 16) |
                    ((uint64_t)a[ 6] <<  8) | ((uint64_t)a[ 7]);
    uint64_t V_lo = ((uint64_t)a[ 8] << 56) | ((uint64_t)a[ 9] << 48) |
                    ((uint64_t)a[10] << 40) | ((uint64_t)a[11] << 32) |
                    ((uint64_t)a[12] << 24) | ((uint64_t)a[13] << 16) |
                    ((uint64_t)a[14] <<  8) | ((uint64_t)a[15]);

    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        uint8_t bb = b[i];
        #pragma unroll
        for (int j = 7; j >= 0; --j) {
            uint64_t mask = -((uint64_t)((bb >> j) & 1));
            Z_hi ^= (V_hi & mask);
            Z_lo ^= (V_lo & mask);

            uint64_t carry_mask = -((uint64_t)(V_lo & 1));
            V_lo = (V_lo >> 1) | (V_hi << 63);
            V_hi = (V_hi >> 1) ^ (0xE100000000000000ULL & carry_mask);
        }
    }

    res[ 0] = (uint8_t)(Z_hi >> 56); res[ 1] = (uint8_t)(Z_hi >> 48);
    res[ 2] = (uint8_t)(Z_hi >> 40); res[ 3] = (uint8_t)(Z_hi >> 32);
    res[ 4] = (uint8_t)(Z_hi >> 24); res[ 5] = (uint8_t)(Z_hi >> 16);
    res[ 6] = (uint8_t)(Z_hi >>  8); res[ 7] = (uint8_t)(Z_hi      );
    res[ 8] = (uint8_t)(Z_lo >> 56); res[ 9] = (uint8_t)(Z_lo >> 48);
    res[10] = (uint8_t)(Z_lo >> 40); res[11] = (uint8_t)(Z_lo >> 32);
    res[12] = (uint8_t)(Z_lo >> 24); res[13] = (uint8_t)(Z_lo >> 16);
    res[14] = (uint8_t)(Z_lo >>  8); res[15] = (uint8_t)(Z_lo      );
}


// =============================================================================
// Section 5 – Internal device helpers
// =============================================================================

// ---------------------------------------------------------------------------
// 5a. 单块 GHASH 更新: acc = (acc XOR block) * H
// ---------------------------------------------------------------------------
static __forceinline__ __device__
void d_ghash_update(uint8_t acc[16], const uint8_t block[16], const uint8_t H[16])
{
    uint8_t tmp[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) tmp[i] = acc[i] ^ block[i];
    d_gf128_mul(acc, tmp, H);
}

// ---------------------------------------------------------------------------
// 5b. 串行 GHASH（用于 AAD 与 length block 这些短数据）
// ---------------------------------------------------------------------------
static __device__
void d_ghash_data_serial(uint8_t acc[16], const uint8_t* data, uint32_t len, const uint8_t H[16])
{
    uint32_t full = len >> 4;
    uint32_t rem  = len &  15u;

    for (uint32_t i = 0; i < full; ++i)
        d_ghash_update(acc, data + i * 16u, H);

    if (rem) {
        uint8_t pad[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
        for (uint32_t i = 0; i < rem; ++i) pad[i] = data[full * 16u + i];
        d_ghash_update(acc, pad, H);
    }
}

// ---------------------------------------------------------------------------
// 5c. CTR counter block: ctr = nonce[0..11] || big-endian-32(val)
// ---------------------------------------------------------------------------
__device__
void d_make_ctr_block(uint8_t ctr[16], const uint8_t nonce[12], uint32_t val)
{
    #pragma unroll
    for (int i = 0; i < 12; ++i) ctr[i] = nonce[i];
    ctr[12] = (uint8_t)(val >> 24);
    ctr[13] = (uint8_t)(val >> 16);
    ctr[14] = (uint8_t)(val >>  8);
    ctr[15] = (uint8_t)(val      );
}

// ---------------------------------------------------------------------------
// 5d. 协同 CTR encrypt/decrypt
// ---------------------------------------------------------------------------
static __device__
void d_ctr_process_parallel(
    uint8_t*        inout,
    uint32_t        data_len,
    const uint32_t* d_rk,
    const uint8_t   nonce[12],
    int             tid,
    int             nthreads)
{
    if (data_len == 0) return;
    uint32_t num_blocks = (data_len + 15u) >> 4;

    for (uint32_t blk = (uint32_t)tid; blk < num_blocks; blk += (uint32_t)nthreads)
    {
        uint8_t ctr_block[16];
        d_make_ctr_block(ctr_block, nonce, blk + 2u);

        uint8_t ks[16];
        d_aes128_ecb_encrypt(d_rk, ctr_block, ks);

        uint32_t base  = blk << 4;
        uint32_t blen  = min(16u, data_len - base);

        #pragma unroll 1
        for (uint32_t i = 0; i < blen; ++i)
            inout[base + i] ^= ks[i];
    }
}

// ---------------------------------------------------------------------------
// 5e. Warp 同步辅助
// ---------------------------------------------------------------------------
static __forceinline__ __device__
void d_warp_sync()
{
    const uint32_t mask =
        (AES_GCM_NUM_THREADS >= 32)
            ? 0xffffffffu
            : (1u << AES_GCM_NUM_THREADS) - 1u;
    __syncwarp(mask);
}


// =============================================================================
// Section 6 – Shared memory layout accessors
// =============================================================================
//   smem[0  .. 15]                          H
//   smem[16 .. 31]                          J0
//   smem[32 .. 47]                          ghash_acc
//   smem[48 .. 63]                          tmp (EK(J0), scratch)
//   smem[64 .. 64+N*16-1]                   partials[N]   (warp 归约 scratch)
//   smem[64+N*16 .. 64+2*N*16-1]            H_powers[N]   (H^1..H^N)
// =============================================================================
#define SMEM_H(s)         ((s) +  0)
#define SMEM_J0(s)        ((s) + 16)
#define SMEM_GHASH(s)     ((s) + 32)
#define SMEM_TMP(s)       ((s) + 48)
#define SMEM_PARTIALS(s)  ((s) + 64)
#define SMEM_HPOWERS(s)   ((s) + 64 + (AES_GCM_NUM_THREADS) * 16)


// =============================================================================
// Section 7 – Parallel GHASH (新增的核心)
// =============================================================================

// ---------------------------------------------------------------------------
// 7a. 在 shared memory 中预算 H^1..H^N
//     N=AES_GCM_NUM_THREADS。由 thread 0 顺序计算 N-1 次乘法。
//     时间成本一次性，相对处理几 KB 以上的数据可忽略。
// ---------------------------------------------------------------------------
static __forceinline__ __device__
void d_compute_h_powers(uint8_t* H_powers, const uint8_t H[16])
{
    // H^1
    #pragma unroll
    for (int j = 0; j < 16; ++j) H_powers[j] = H[j];

    // H^k = H^(k-1) * H, k = 2..N
    #pragma unroll 1
    for (int k = 2; k <= AES_GCM_NUM_THREADS; ++k) {
        d_gf128_mul(H_powers + (k - 1) * 16,
                    H_powers + (k - 2) * 16,
                    H);
    }
}

// ---------------------------------------------------------------------------
// 7b. 并行 GHASH：所有 N 个线程协同处理一段连续数据
//
// 算法（"Aggregated GHASH"）：
//   把数据按 N=32 个 16-byte block 一组处理。设 acc 为当前累加器：
//     acc_new = (acc_old XOR X_0) * H^N
//             ⊕ X_1 * H^(N-1)
//             ⊕ ...
//             ⊕ X_{N-1} * H^1
//
// 每个 thread tid 算 one 个 partial：
//     partial_tid = (X_tid + (tid==0 ? acc : 0)) * H^(N - tid)
//
// 之后做 5 轮 warp 内 tree XOR 归约，结果写回 acc。
//
// 尾部不足 N 块的部分由 thread 0 串行处理（最多 N-1 个完整块 + 1 个不满块）。
// ---------------------------------------------------------------------------
// （非 static，外部 kernel 可复用做 Phase 1 chunk aggregate）
__device__
void d_ghash_data_parallel(
    uint8_t*        acc,           // [16] 当前 GHASH 累加器（在 shared memory 里）
    const uint8_t*  data,          // device memory，输入字节
    uint32_t        len,
    const uint8_t*  H_powers,      // [N*16] 预算的 H^1..H^N
    uint8_t*        partials,      // [N*16] warp 归约 scratch
    int             tid)
{
    if (len == 0) return;

    constexpr int N = AES_GCM_NUM_THREADS;
    const uint32_t full_blocks = len >> 4;
    const uint32_t rem         = len & 15u;
    const uint32_t num_groups  = full_blocks / (uint32_t)N;

    // 主循环：每次吃 N 个 block
    for (uint32_t g = 0; g < num_groups; ++g) {
        // 本线程在本组负责的 block 索引
        const uint8_t* src = data + (g * (uint32_t)N + (uint32_t)tid) * 16u;

        uint8_t input_block[16];
        if (tid == 0) {
            // 组首块吸收当前 acc
            #pragma unroll
            for (int k = 0; k < 16; ++k) input_block[k] = src[k] ^ acc[k];
        } else {
            #pragma unroll
            for (int k = 0; k < 16; ++k) input_block[k] = src[k];
        }

        // 选用对应的 H 幂次：
        //   tid=0     -> H^N    = H_powers[N-1]
        //   tid=1     -> H^(N-1)= H_powers[N-2]
        //   ...
        //   tid=N-1   -> H^1    = H_powers[0]
        const uint8_t* H_pow = H_powers + (N - 1 - tid) * 16;

        uint8_t partial[16];
        d_gf128_mul(partial, input_block, H_pow);

        // 把 partial 写到我的归约槽
        uint8_t* my_slot = partials + tid * 16;
        #pragma unroll
        for (int k = 0; k < 16; ++k) my_slot[k] = partial[k];

        d_warp_sync();

        // Tree XOR 归约：log2(N) 轮，每轮线程数减半
        #pragma unroll
        for (int s = N / 2; s > 0; s >>= 1) {
            if (tid < s) {
                uint8_t* a = partials + tid * 16;
                const uint8_t* b = partials + (tid + s) * 16;
                #pragma unroll
                for (int k = 0; k < 16; ++k) a[k] ^= b[k];
            }
            d_warp_sync();
        }

        // 归约结果在 partials[0..15]，写回 acc
        if (tid == 0) {
            #pragma unroll
            for (int k = 0; k < 16; ++k) acc[k] = partials[k];
        }
        d_warp_sync();
    }

    // 尾部：剩余不满 N 块的整块，以及最后可能的不满 16 字节的块
    // 由 thread 0 串行处理（最多 N-1 块 + 1 块）
    if (tid == 0) {
        const uint32_t handled = num_groups * (uint32_t)N;
        for (uint32_t i = handled; i < full_blocks; ++i) {
            d_ghash_update(acc, data + i * 16u, H_powers /* = H^1 */);
        }
        if (rem) {
            uint8_t pad[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
            for (uint32_t i = 0; i < rem; ++i)
                pad[i] = data[full_blocks * 16u + i];
            d_ghash_update(acc, pad, H_powers /* = H^1 */);
        }
    }
    d_warp_sync();
}


// =============================================================================
// Section 8 – Core GCM logic (shared by encrypt/decrypt)
// =============================================================================

// ---------------------------------------------------------------------------
// 8a. Setup：H = AES_K(0^128), J0 = nonce||1, 预计算 H_powers
//     由 thread 0 完成，调用方在外面同步。
// ---------------------------------------------------------------------------
static __device__
void d_gcm_setup_parallel(
    uint8_t*        smem,
    const uint32_t* d_rk,
    const uint8_t*  nonce,
    int             tid)
{
    if (tid == 0) {
        // H = AES_K(0^128)
        const uint8_t zeros[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
        d_aes128_ecb_encrypt(d_rk, zeros, SMEM_H(smem));

        // J0 = nonce || 0x00000001
        d_make_ctr_block(SMEM_J0(smem), nonce, 1u);

        // 累加器置 0
        #pragma unroll
        for (int i = 0; i < 16; ++i) SMEM_GHASH(smem)[i] = 0;

        // 预计算 H^1..H^N
        d_compute_h_powers(SMEM_HPOWERS(smem), SMEM_H(smem));
    }
    d_warp_sync();
}

// ---------------------------------------------------------------------------
// 8b. 计算最终 tag：GHASH(H, AAD, C, len_block) XOR EK(J0)
//
// AAD 用串行 GHASH（AAD 通常很短）；密文部分用并行 GHASH。
// 长度块（16 字节）和最后的 EK(J0) 异或由 thread 0 完成。
// ---------------------------------------------------------------------------
static __device__
void d_gcm_compute_tag_parallel(
    uint8_t*        smem,
    const uint8_t*  aad,
    uint32_t        aad_len,
    const uint8_t*  ctext,
    uint32_t        ctext_len,
    const uint32_t* d_rk,
    int             tid)
{
    uint8_t* H        = SMEM_H(smem);
    uint8_t* J0       = SMEM_J0(smem);
    uint8_t* S        = SMEM_GHASH(smem);
    uint8_t* tmp      = SMEM_TMP(smem);
    uint8_t* H_powers = SMEM_HPOWERS(smem);
    uint8_t* partials = SMEM_PARTIALS(smem);

    // --- GHASH over AAD（串行，thread 0） ---
    if (tid == 0 && aad_len > 0) {
        d_ghash_data_serial(S, aad, aad_len, H);
    }
    d_warp_sync();

    // --- GHASH over ciphertext（并行，所有线程） ---
    if (ctext_len > 0) {
        d_ghash_data_parallel(S, ctext, ctext_len, H_powers, partials, tid);
    }

    // --- length block 与最终 tag 合成（thread 0） ---
    if (tid == 0) {
        uint8_t len_block[16];
        uint64_t la = (uint64_t)aad_len   * 8u;
        uint64_t lc = (uint64_t)ctext_len * 8u;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            len_block[    i] = (uint8_t)(la >> (56u - 8u * (uint32_t)i));
            len_block[8 + i] = (uint8_t)(lc >> (56u - 8u * (uint32_t)i));
        }
        d_ghash_update(S, len_block, H);

        // EK(J0)
        d_aes128_ecb_encrypt(d_rk, J0, tmp);

        // Tag = S XOR EK(J0)
        #pragma unroll
        for (int i = 0; i < 16; ++i) S[i] ^= tmp[i];
    }
    d_warp_sync();
}


// =============================================================================
// Section 9 – Public device API
// =============================================================================

__device__ void device_aes_gcm_encrypt(
    uint8_t*        d_inout,
    uint32_t        data_len,
    const uint8_t*  d_aad,
    uint32_t        aad_len,
    const uint32_t* d_rk,
    const uint8_t*  nonce,
    int             tid,
    uint8_t*        smem,
    uint8_t*        smem_tag)
{
    // Phase 1: 计算 H, J0, H_powers
    d_gcm_setup_parallel(smem, d_rk, nonce, tid);

    // Phase 2: CTR 加密（并行）
    d_ctr_process_parallel(d_inout, data_len, d_rk, nonce,
                           tid, AES_GCM_NUM_THREADS);
    d_warp_sync();

    // Phase 3: GHASH 计算 tag（密文部分并行）
    d_gcm_compute_tag_parallel(smem, d_aad, aad_len,
                               d_inout, data_len, d_rk, tid);

    // Phase 4: 把 tag 拷贝到调用方缓冲
    if (tid == 0) {
        const uint8_t* tag_src = SMEM_GHASH(smem);
        #pragma unroll
        for (int i = 0; i < 16; ++i) smem_tag[i] = tag_src[i];
    }
    d_warp_sync();
}


__device__ void device_aes_gcm_decrypt(
    uint8_t*        d_inout,
    uint32_t        data_len,
    const uint8_t*  d_aad,
    uint32_t        aad_len,
    const uint32_t* d_rk,
    const uint8_t*  nonce,
    const uint8_t*  d_tag_expected,
    int             tid,
    uint8_t*        smem,
    bool*           smem_ok)
{
    // Phase 1: 计算 H, J0, H_powers
    d_gcm_setup_parallel(smem, d_rk, nonce, tid);

    // Phase 2: GHASH 必须先在 ciphertext 上执行（CTR 是 in-place 修改）
    d_gcm_compute_tag_parallel(smem, d_aad, aad_len,
                               d_inout, data_len, d_rk, tid);

    // Phase 3: CTR 解密
    d_ctr_process_parallel(d_inout, data_len, d_rk, nonce,
                           tid, AES_GCM_NUM_THREADS);
    d_warp_sync();

    // Phase 4: 常数时间 tag 比对
    if (tid == 0) {
        const uint8_t* computed = SMEM_GHASH(smem);
        if (d_tag_expected == nullptr) {
            *smem_ok = false;
        } else {
            uint8_t diff = 0;
            #pragma unroll
            for (int i = 0; i < 16; ++i)
                diff |= (computed[i] ^ d_tag_expected[i]);
            *smem_ok = (diff == 0);
        }
    }
    d_warp_sync();
}


// =============================================================================
// Section 10 – Public: tag-only 计算（配合外部 CTR kernel 的流水使用）
// =============================================================================

__device__ void device_aes_gcm_compute_tag_only(
    const uint8_t*  d_ciphertext,
    uint32_t        data_len,
    const uint8_t*  d_aad,
    uint32_t        aad_len,
    const uint32_t* d_rk,
    const uint8_t*  nonce,
    int             tid,
    uint8_t*        smem,
    uint8_t*        smem_tag)
{
    // Phase 1: 计算 H, J0, H_powers
    d_gcm_setup_parallel(smem, d_rk, nonce, tid);

    // Phase 2: 并行 GHASH on ciphertext + length block + EK(J0) XOR
    d_gcm_compute_tag_parallel(smem, d_aad, aad_len,
                               d_ciphertext, data_len, d_rk, tid);

    // Phase 3: 把 tag 拷到调用方缓冲（thread 0）
    if (tid == 0) {
        const uint8_t* tag_src = SMEM_GHASH(smem);
        #pragma unroll
        for (int i = 0; i < 16; ++i) smem_tag[i] = tag_src[i];
    }
    d_warp_sync();
}


// =============================================================================
// Section 11 – CPU helpers（hook init 预计算 H 幂次时用）
// =============================================================================

extern "C" void gf128_mul_cpu(uint8_t res[16], const uint8_t a[16], const uint8_t b[16])
{
    uint64_t Z_hi = 0, Z_lo = 0;
    uint64_t V_hi = 0, V_lo = 0;
    for (int i = 0; i < 8; ++i) V_hi = (V_hi << 8) | a[i];
    for (int i = 8; i < 16; ++i) V_lo = (V_lo << 8) | a[i];

    for (int i = 0; i < 16; ++i) {
        uint8_t bb = b[i];
        for (int j = 7; j >= 0; --j) {
            uint64_t mask = (uint64_t)0 - (uint64_t)((bb >> j) & 1);
            Z_hi ^= (V_hi & mask);
            Z_lo ^= (V_lo & mask);
            uint64_t carry = (uint64_t)0 - (uint64_t)(V_lo & 1);
            V_lo = (V_lo >> 1) | (V_hi << 63);
            V_hi = (V_hi >> 1) ^ (0xE100000000000000ULL & carry);
        }
    }
    for (int i = 0; i < 8; ++i) res[i]   = (uint8_t)(Z_hi >> (56 - 8*i));
    for (int i = 0; i < 8; ++i) res[8+i] = (uint8_t)(Z_lo >> (56 - 8*i));
}

// CPU AES-128 加密单块（直接用 OpenSSL 也行，但为了不引入依赖，自带一个 T-table 版）
extern "C" void aes128_encrypt_block_cpu(
    const uint32_t rk[AES128_RK_WORDS],
    const uint8_t in[16], uint8_t out[16])
{
    // 复用同样的 T-table，在 host 端就要用 host 副本
    static const uint32_t Te0_h[256] = {
        0xc66363a5u,0xf87c7c84u,0xee777799u,0xf67b7b8du,0xfff2f20du,0xd66b6bbdu,
        0xde6f6fb1u,0x91c5c554u,0x60303050u,0x02010103u,0xce6767a9u,0x562b2b7du,
        0xe7fefe19u,0xb5d7d762u,0x4dababe6u,0xec76769au,0x8fcaca45u,0x1f82829du,
        0x89c9c940u,0xfa7d7d87u,0xeffafa15u,0xb25959ebu,0x8e4747c9u,0xfbf0f00bu,
        0x41adadecu,0xb3d4d467u,0x5fa2a2fdu,0x45afafeau,0x239c9cbfu,0x53a4a4f7u,
        0xe4727296u,0x9bc0c05bu,0x75b7b7c2u,0xe1fdfd1cu,0x3d9393aeu,0x4c26266au,
        0x6c36365au,0x7e3f3f41u,0xf5f7f702u,0x83cccc4fu,0x6834345cu,0x51a5a5f4u,
        0xd1e5e534u,0xf9f1f108u,0xe2717193u,0xabd8d873u,0x62313153u,0x2a15153fu,
        0x0804040cu,0x95c7c752u,0x46232365u,0x9dc3c35eu,0x30181828u,0x379696a1u,
        0x0a05050fu,0x2f9a9ab5u,0x0e070709u,0x24121236u,0x1b80809bu,0xdfe2e23du,
        0xcdebeb26u,0x4e272769u,0x7fb2b2cdu,0xea75759fu,0x1209091bu,0x1d83839eu,
        0x582c2c74u,0x341a1a2eu,0x361b1b2du,0xdc6e6eb2u,0xb45a5aeeu,0x5ba0a0fbu,
        0xa45252f6u,0x763b3b4du,0xb7d6d661u,0x7db3b3ceu,0x5229297bu,0xdde3e33eu,
        0x5e2f2f71u,0x13848497u,0xa65353f5u,0xb9d1d168u,0x00000000u,0xc1eded2cu,
        0x40202060u,0xe3fcfc1fu,0x79b1b1c8u,0xb65b5bedu,0xd46a6abeu,0x8dcbcb46u,
        0x67bebed9u,0x7239394bu,0x944a4adeu,0x984c4cd4u,0xb05858e8u,0x85cfcf4au,
        0xbbd0d06bu,0xc5efef2au,0x4faaaae5u,0xedfbfb16u,0x864343c5u,0x9a4d4dd7u,
        0x66333355u,0x11858594u,0x8a4545cfu,0xe9f9f910u,0x04020206u,0xfe7f7f81u,
        0xa05050f0u,0x783c3c44u,0x259f9fbau,0x4ba8a8e3u,0xa25151f3u,0x5da3a3feu,
        0x804040c0u,0x058f8f8au,0x3f9292adu,0x219d9dbcu,0x70383848u,0xf1f5f504u,
        0x63bcbcdfu,0x77b6b6c1u,0xafdada75u,0x42212163u,0x20101030u,0xe5ffff1au,
        0xfdf3f30eu,0xbfd2d26du,0x81cdcd4cu,0x180c0c14u,0x26131335u,0xc3ecec2fu,
        0xbe5f5fe1u,0x359797a2u,0x884444ccu,0x2e171739u,0x93c4c457u,0x55a7a7f2u,
        0xfc7e7e82u,0x7a3d3d47u,0xc86464acu,0xba5d5de7u,0x3219192bu,0xe6737395u,
        0xc06060a0u,0x19818198u,0x9e4f4fd1u,0xa3dcdc7fu,0x44222266u,0x542a2a7eu,
        0x3b9090abu,0x0b888883u,0x8c4646cau,0xc7eeee29u,0x6bb8b8d3u,0x2814143cu,
        0xa7dede79u,0xbc5e5ee2u,0x160b0b1du,0xaddbdb76u,0xdbe0e03bu,0x64323256u,
        0x743a3a4eu,0x140a0a1eu,0x924949dbu,0x0c06060au,0x4824246cu,0xb85c5ce4u,
        0x9fc2c25du,0xbdd3d36eu,0x43acacefu,0xc46262a6u,0x399191a8u,0x319595a4u,
        0xd3e4e437u,0xf279798bu,0xd5e7e732u,0x8bc8c843u,0x6e373759u,0xda6d6db7u,
        0x018d8d8cu,0xb1d5d564u,0x9c4e4ed2u,0x49a9a9e0u,0xd86c6cb4u,0xac5656fau,
        0xf3f4f407u,0xcfeaea25u,0xca6565afu,0xf47a7a8eu,0x47aeaee9u,0x10080818u,
        0x6fbabad5u,0xf0787888u,0x4a25256fu,0x5c2e2e72u,0x381c1c24u,0x57a6a6f1u,
        0x73b4b4c7u,0x97c6c651u,0xcbe8e823u,0xa1dddd7cu,0xe874749cu,0x3e1f1f21u,
        0x964b4bddu,0x61bdbddcu,0x0d8b8b86u,0x0f8a8a85u,0xe0707090u,0x7c3e3e42u,
        0x71b5b5c4u,0xcc6666aau,0x904848d8u,0x06030305u,0xf7f6f601u,0x1c0e0e12u,
        0xc26161a3u,0x6a35355fu,0xae5757f9u,0x69b9b9d0u,0x17868691u,0x99c1c158u,
        0x3a1d1d27u,0x279e9eb9u,0xd9e1e138u,0xebf8f813u,0x2b9898b3u,0x22111133u,
        0xd26969bbu,0xa9d9d970u,0x078e8e89u,0x339494a7u,0x2d9b9bb6u,0x3c1e1e22u,
        0x15878792u,0xc9e9e920u,0x87cece49u,0xaa5555ffu,0x50282878u,0xa5dfdf7au,
        0x038c8c8fu,0x59a1a1f8u,0x09898980u,0x1a0d0d17u,0x65bfbfdau,0xd7e6e631u,
        0x844242c6u,0xd06868b8u,0x824141c3u,0x299999b0u,0x5a2d2d77u,0x1e0f0f11u,
        0x7bb0b0cbu,0xa85454fcu,0x6dbbbbd6u,0x2c16163au
    };
    static const uint8_t sbox_h[256] = {
        0x63,0x7c,0x77,0x7b,0xf2,0x6b,0x6f,0xc5,0x30,0x01,0x67,0x2b,0xfe,0xd7,0xab,0x76,
        0xca,0x82,0xc9,0x7d,0xfa,0x59,0x47,0xf0,0xad,0xd4,0xa2,0xaf,0x9c,0xa4,0x72,0xc0,
        0xb7,0xfd,0x93,0x26,0x36,0x3f,0xf7,0xcc,0x34,0xa5,0xe5,0xf1,0x71,0xd8,0x31,0x15,
        0x04,0xc7,0x23,0xc3,0x18,0x96,0x05,0x9a,0x07,0x12,0x80,0xe2,0xeb,0x27,0xb2,0x75,
        0x09,0x83,0x2c,0x1a,0x1b,0x6e,0x5a,0xa0,0x52,0x3b,0xd6,0xb3,0x29,0xe3,0x2f,0x84,
        0x53,0xd1,0x00,0xed,0x20,0xfc,0xb1,0x5b,0x6a,0xcb,0xbe,0x39,0x4a,0x4c,0x58,0xcf,
        0xd0,0xef,0xaa,0xfb,0x43,0x4d,0x33,0x85,0x45,0xf9,0x02,0x7f,0x50,0x3c,0x9f,0xa8,
        0x51,0xa3,0x40,0x8f,0x92,0x9d,0x38,0xf5,0xbc,0xb6,0xda,0x21,0x10,0xff,0xf3,0xd2,
        0xcd,0x0c,0x13,0xec,0x5f,0x97,0x44,0x17,0xc4,0xa7,0x7e,0x3d,0x64,0x5d,0x19,0x73,
        0x60,0x81,0x4f,0xdc,0x22,0x2a,0x90,0x88,0x46,0xee,0xb8,0x14,0xde,0x5e,0x0b,0xdb,
        0xe0,0x32,0x3a,0x0a,0x49,0x06,0x24,0x5c,0xc2,0xd3,0xac,0x62,0x91,0x95,0xe4,0x79,
        0xe7,0xc8,0x37,0x6d,0x8d,0xd5,0x4e,0xa9,0x6c,0x56,0xf4,0xea,0x65,0x7a,0xae,0x08,
        0xba,0x78,0x25,0x2e,0x1c,0xa6,0xb4,0xc6,0xe8,0xdd,0x74,0x1f,0x4b,0xbd,0x8b,0x8a,
        0x70,0x3e,0xb5,0x66,0x48,0x03,0xf6,0x0e,0x61,0x35,0x57,0xb9,0x86,0xc1,0x1d,0x9e,
        0xe1,0xf8,0x98,0x11,0x69,0xd9,0x8e,0x94,0x9b,0x1e,0x87,0xe9,0xce,0x55,0x28,0xdf,
        0x8c,0xa1,0x89,0x0d,0xbf,0xe6,0x42,0x68,0x41,0x99,0x2d,0x0f,0xb0,0x54,0xbb,0x16
    };

    #define ROR32(x,n)  (((x) >> (n)) | ((x) << (32 - (n))))
    #define LOAD_BE32(p) (((uint32_t)(p)[0]<<24)|((uint32_t)(p)[1]<<16)|((uint32_t)(p)[2]<<8)|(uint32_t)(p)[3])
    #define STORE_BE32(p,v) do{(p)[0]=(uint8_t)((v)>>24);(p)[1]=(uint8_t)((v)>>16);(p)[2]=(uint8_t)((v)>>8);(p)[3]=(uint8_t)(v);}while(0)

    uint32_t s0 = LOAD_BE32(in+0)  ^ rk[0];
    uint32_t s1 = LOAD_BE32(in+4)  ^ rk[1];
    uint32_t s2 = LOAD_BE32(in+8)  ^ rk[2];
    uint32_t s3 = LOAD_BE32(in+12) ^ rk[3];
    uint32_t t0,t1,t2,t3;
    for (int r = 1; r < 10; ++r) {
        t0 = Te0_h[s0>>24] ^ ROR32(Te0_h[(s1>>16)&0xff],8)  ^ ROR32(Te0_h[(s2>>8)&0xff],16) ^ ROR32(Te0_h[s3&0xff],24) ^ rk[4*r];
        t1 = Te0_h[s1>>24] ^ ROR32(Te0_h[(s2>>16)&0xff],8)  ^ ROR32(Te0_h[(s3>>8)&0xff],16) ^ ROR32(Te0_h[s0&0xff],24) ^ rk[4*r+1];
        t2 = Te0_h[s2>>24] ^ ROR32(Te0_h[(s3>>16)&0xff],8)  ^ ROR32(Te0_h[(s0>>8)&0xff],16) ^ ROR32(Te0_h[s1&0xff],24) ^ rk[4*r+2];
        t3 = Te0_h[s3>>24] ^ ROR32(Te0_h[(s0>>16)&0xff],8)  ^ ROR32(Te0_h[(s1>>8)&0xff],16) ^ ROR32(Te0_h[s2&0xff],24) ^ rk[4*r+3];
        s0=t0; s1=t1; s2=t2; s3=t3;
    }
    t0 = ((uint32_t)sbox_h[s0>>24]<<24) | ((uint32_t)sbox_h[(s1>>16)&0xff]<<16) | ((uint32_t)sbox_h[(s2>>8)&0xff]<<8) | sbox_h[s3&0xff]; t0 ^= rk[40];
    t1 = ((uint32_t)sbox_h[s1>>24]<<24) | ((uint32_t)sbox_h[(s2>>16)&0xff]<<16) | ((uint32_t)sbox_h[(s3>>8)&0xff]<<8) | sbox_h[s0&0xff]; t1 ^= rk[41];
    t2 = ((uint32_t)sbox_h[s2>>24]<<24) | ((uint32_t)sbox_h[(s3>>16)&0xff]<<16) | ((uint32_t)sbox_h[(s0>>8)&0xff]<<8) | sbox_h[s1&0xff]; t2 ^= rk[42];
    t3 = ((uint32_t)sbox_h[s3>>24]<<24) | ((uint32_t)sbox_h[(s0>>16)&0xff]<<16) | ((uint32_t)sbox_h[(s1>>8)&0xff]<<8) | sbox_h[s2&0xff]; t3 ^= rk[43];
    STORE_BE32(out+0,t0);
    STORE_BE32(out+4,t1);
    STORE_BE32(out+8,t2);
    STORE_BE32(out+12,t3);

    #undef ROR32
    #undef LOAD_BE32
    #undef STORE_BE32
}
