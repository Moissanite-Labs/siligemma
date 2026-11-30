// SPDX-License-Identifier: Apache-2.0
// SiliGemma-3.0: Gemma-4-E4B-it Bare-Metal .slgb v4 (2-Tier 4.5 bpw U-1 + 8.5 bpw Farkas)
// Static Arena, Sloane Had.16.3, H_16/H_32 x Had.16.3 3bK/3bV KV, SECDED(72,64),
// IRIS Multi-Step Watchdog, & Hardened 100 Hz NVML Telemetry.
// Pure C++20 header (compiles standalone under g++ -std=c++20 AND nvcc -arch=sm_86).

#ifndef SILIGEMMA_V3_ARENA_HPP
#define SILIGEMMA_V3_ARENA_HPP

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace sg3 {

// ----------------------------------------------------------------------------
// 1. Pinned Gemma-4-E4B-it Text Architectural & .slgb v4 Wire Constants
// ----------------------------------------------------------------------------

static constexpr char     SLGB_V4_MAGIC[8]           = {'S', 'L', 'G', 'B', 'v', '4', '\0', '\0'};
static constexpr uint32_t SLGB_V4_VERSION            = 4u;
static constexpr uint32_t GEMMA4_BOS_TOKEN_ID        = 2u;
static constexpr uint32_t GEMMA4_EOS_TOKEN_ID_0      = 1u;
static constexpr uint32_t GEMMA4_EOS_TOKEN_ID_1      = 106u;
static constexpr uint32_t GEMMA4_PAD_TOKEN_ID        = 0u;
static constexpr uint32_t GEMMA4_VOCAB_SIZE          = 262144u;
static constexpr uint32_t GEMMA4_HIDDEN_SIZE         = 2560u;
static constexpr uint32_t GEMMA4_INTERM_SIZE         = 10240u;
static constexpr uint32_t GEMMA4_NUM_LAYERS          = 42u;
static constexpr uint32_t GEMMA4_NUM_KV_LAYERS       = 24u;
static constexpr uint32_t GEMMA4_NUM_KV_SHARED       = 18u;
static constexpr uint32_t GEMMA4_FIRST_SHARED_LAYER  = 24u;
static constexpr uint32_t GEMMA4_KV_STORE_SLIDING    = 22u;
static constexpr uint32_t GEMMA4_KV_STORE_FULL       = 23u;
static constexpr uint32_t GEMMA4_NUM_ATTN_HEADS      = 8u;
static constexpr uint32_t GEMMA4_NUM_KV_HEADS        = 2u;
static constexpr uint32_t GEMMA4_SLIDING_HEAD_DIM    = 256u;
static constexpr uint32_t GEMMA4_GLOBAL_HEAD_DIM     = 512u;
static constexpr uint32_t GEMMA4_SLIDING_WINDOW      = 512u;
static constexpr uint32_t GEMMA4_PLE_DIM             = 256u;
static constexpr float    GEMMA4_FINAL_SOFTCAP       = 30.0f;
static constexpr float    GEMMA4_RMS_NORM_EPS        = 1.0e-6f;
static constexpr float    GEMMA4_PLE_TOK_SCALE       = 16.0f;  // sqrt(256)

static constexpr uint32_t SLGB_V4_TOTAL_LINEARS      = 344u;   // 24*9 + 18*7 + 1 (ple_mod) + 1 (embed/lm)
static constexpr uint32_t NORM_SCALAR_PARAMS_FP32    = 560170u;
static constexpr uint64_t SLGB_V4_REF_W64            = 305561600ULL;
static constexpr uint64_t SLGB_V4_REF_SC             = 145121280ULL;
static constexpr uint32_t PLE_DMA_BYTES_PER_TOKEN    = 21504u; // 42 * 256 * 2 B

// Exact 49/16 = 3.0625 bpw (256/49 = 5.22449x vs BF16) H_M x Had.16.3 3bK/3bV KV sizes
static constexpr uint32_t KV_SLID_3B_HEAD_BYTES      = 98u;    // 96 B (256*3b) + 2 B fp16 scale
static constexpr uint32_t KV_FULL_3B_HEAD_BYTES      = 196u;   // 192 B (512*3b) + 4 B fp32 scale

static constexpr uint64_t PLE_STAGE_BYTES            = 2ULL * 16ULL * static_cast<uint64_t>(PLE_DMA_BYTES_PER_TOKEN);
static constexpr uint64_t ACTIVATION_SCRATCH_BYTES   = 25165824ULL; // 24 MiB P7 static workspace
static constexpr uint64_t CANARY_TELEMETRY_BYTES     = 65536ULL;
static constexpr double   MAX_128K_BF16_KV_MIB       = 5300.0;
static constexpr double   MAX_128K_3B3B_KV_MIB       = 3500.0;

static constexpr uint64_t KV_D_SEED_BASE             = 233101ULL;
static constexpr uint64_t KV_S_SEED_BASE             = 233201ULL;

// Sloane Had.16.3 row & column negative sign bitmasks (16x16 orthogonal Hadamard * 0.25)
static constexpr uint16_t kHad163RowNegMask[16] = {
    0x0000u, 0xaaaau, 0xccccu, 0x6666u, 0xf0f0u, 0x5a5au, 0x3c3cu, 0x9696u,
    0xff00u, 0x17e8u, 0x8b74u, 0x639cu, 0x2dd2u, 0xc53au, 0x59a6u, 0xb14eu
};
static constexpr uint16_t kHad163ColNegMask[16] = {
    0x0000u, 0xf0aau, 0xccccu, 0xaa66u, 0x3cf0u, 0x665au, 0x963cu, 0x5a96u,
    0xff00u, 0x0faau, 0x33ccu, 0x5566u, 0xc3f0u, 0x995au, 0x693cu, 0xa596u
};

// Optimal 3-bit N(0,1) Lloyd-Max centroids (Max 1960, exact zero calibration leakage)
static constexpr float kKvLloydMax3Bit[8] = {
    -2.1519927f, -1.3439093f, -0.7560053f, -0.2450942f,
     0.2450942f,  0.7560053f,  1.3439093f,  2.1519927f
};

enum class KVMode : uint32_t {
    FP32 = 0u,
    BF16 = 1u,
    HAD163_3B3B = 2u,
};

enum RoleId : uint32_t {
    ROLE_Q_PROJ   = 0u,
    ROLE_K_PROJ   = 1u,
    ROLE_V_PROJ   = 2u,
    ROLE_O_PROJ   = 3u,
    ROLE_GATE     = 4u,
    ROLE_UP       = 5u,
    ROLE_DOWN     = 6u,
    ROLE_PLE_GATE = 7u,
    ROLE_PLE_PROJ = 8u,
    ROLE_PLE_MOD  = 9u,
    ROLE_EMBED    = 10u,
};

// ----------------------------------------------------------------------------
// 2. Wire-Exact .slgb v4 Binary Structures (116 B Header, 36 B Linear Desc)
// ----------------------------------------------------------------------------

#pragma pack(push, 1)
struct SlgbV4Header {
    char     magic[8];
    uint32_t version;
    uint32_t num_layers;
    uint32_t hidden_size;
    uint32_t interm_size;
    uint32_t ple_dim;
    uint32_t vocab_size;
    uint32_t num_linears;
    uint32_t rot_mode;
    uint32_t group_size;
    uint32_t header_crc32;
    uint64_t total_w64;
    uint64_t total_sc;
    uint64_t total_norms;
    uint64_t payload_crc32;
    uint64_t farkas_upgraded;
    uint64_t payload_bytes;
    float    emb_scale;
    float    ple_proj_scale;
    float    ple_in_scale;
    float    softcap;
    uint32_t reserved;
};
static_assert(sizeof(SlgbV4Header) == 116u, "SlgbV4Header must be exactly 116 B");

struct SlgbV4LinearDesc {
    int32_t  layer_idx;
    uint32_t role_id;
    uint32_t rows;
    uint32_t cols;
    uint32_t bits;     // 4 (4.5 bpw U-1) or 8 (8.5 bpw Farkas)
    uint64_t w64_off;  // offset in uint64_t words (and uint8_t ECC bytes)
    uint64_t sc_off;   // offset in uint16_t fp16 scales
};
static_assert(sizeof(SlgbV4LinearDesc) == 36u, "SlgbV4LinearDesc must be exactly 36 B");
#pragma pack(pop)

struct RuntimeLayerDesc {
    uint32_t layer_idx;
    uint32_t is_full_attn;
    uint32_t is_kv_shared;
    uint32_t kv_slot;
    uint32_t head_dim;
    uint32_t interm_size;
    int32_t  sliding_window;
    float    layer_scalar;
    uint64_t off_in_nw;
    uint64_t off_qn_w;
    uint64_t off_kn_w;
    uint64_t off_pa_nw;
    uint64_t off_pf_nw;
    uint64_t off_pff_nw;
    uint64_t off_ppl_nw;
    int32_t  lin_q;
    int32_t  lin_k;
    int32_t  lin_v;
    int32_t  lin_o;
    int32_t  lin_gate;
    int32_t  lin_up;
    int32_t  lin_down;
    int32_t  lin_ple_gate;
    int32_t  lin_ple_proj;
};

struct alignas(64) HoloSphereRazorCanary64 {
    uint64_t iris_state;
    uint64_t checksum;
    uint32_t sec_cnt;
    uint32_t ded_cnt;
    uint32_t poisoned;
    uint32_t step_ctr;
    uint32_t kv_oob_cnt;
    uint32_t i8_sec_cnt;
    uint32_t iris_runtime_crc_u32;
    uint32_t iris_mismatch_count_u32;
    uint32_t last_syndrome_u32;
    uint32_t reserved_u32[3];
};
static_assert(sizeof(HoloSphereRazorCanary64) == 64u, "HoloSphereRazorCanary64 must be 64 B");

enum class WatchdogAction : uint32_t {
    CONTINUE = 0u,
    SAFE_HALT_DED_ROLLBACK = 2u,
    SAFE_HALT_BOS_CONTRACT = 4u,
    SAFE_HALT_KV_OOB = 5u,
};

// ----------------------------------------------------------------------------
// 3. Static Arena Layout (Exact Accounting with one_layer_kv * batch_cap)
// ----------------------------------------------------------------------------

constexpr uint64_t align_up_n(uint64_t n, uint64_t align) noexcept {
    return (n + (align - 1ULL)) & ~(align - 1ULL);
}

struct E4BV4ArenaLayout {
    uint32_t t_max;
    uint32_t batch_cap;
    KVMode   kv_mode;
    uint64_t total_w64;
    uint64_t total_sc;

    uint64_t off_p1_w64;
    uint64_t sz_p1_w64;
    uint64_t off_p1_sc;
    uint64_t sz_p1_sc;
    uint64_t off_p1_ecc8;
    uint64_t sz_p1_ecc8;
    uint64_t off_p3_norms_f32;
    uint64_t sz_p3_norms_f32;
    uint64_t off_p5_kv_ring;
    uint64_t sz_p5_kv_ring;
    uint64_t off_p6_ple_stage;
    uint64_t sz_p6_ple_stage;
    uint64_t off_p7_act_scratch;
    uint64_t sz_p7_act_scratch;
    uint64_t off_p8_canary_telem;
    uint64_t sz_p8_canary_telem;
    uint64_t total_arena_bytes;
};

constexpr uint64_t kv_single_tensor_bytes(uint32_t t_slot, uint32_t hd, KVMode mode) noexcept {
    const uint64_t vec_bytes =
        (mode == KVMode::HAD163_3B3B)
            ? static_cast<uint64_t>(hd == GEMMA4_GLOBAL_HEAD_DIM ? KV_FULL_3B_HEAD_BYTES : KV_SLID_3B_HEAD_BYTES)
            : (static_cast<uint64_t>(hd) * ((mode == KVMode::BF16) ? 2ULL : 4ULL));
    return align_up_n(static_cast<uint64_t>(t_slot) * static_cast<uint64_t>(GEMMA4_NUM_KV_HEADS) * vec_bytes, 256ULL);
}

constexpr E4BV4ArenaLayout compute_e4b_v4_arena_layout(
    uint32_t t_max,
    uint32_t batch_cap,
    KVMode kv_mode,
    uint64_t total_w64 = SLGB_V4_REF_W64,
    uint64_t total_sc = SLGB_V4_REF_SC
) noexcept {
    E4BV4ArenaLayout lay{};
    lay.t_max = t_max;
    lay.batch_cap = batch_cap;
    lay.kv_mode = kv_mode;
    lay.total_w64 = total_w64;
    lay.total_sc = total_sc;

    uint64_t cur = 0ULL;
    lay.off_p1_w64 = cur;
    lay.sz_p1_w64 = align_up_n(total_w64 * 8ULL, 256ULL);
    cur += lay.sz_p1_w64;

    lay.off_p1_sc = cur;
    lay.sz_p1_sc = align_up_n(total_sc * 2ULL, 256ULL);
    cur += lay.sz_p1_sc;

    lay.off_p1_ecc8 = cur;
    lay.sz_p1_ecc8 = align_up_n(total_w64, 256ULL);
    cur += lay.sz_p1_ecc8;

    lay.off_p3_norms_f32 = cur;
    lay.sz_p3_norms_f32 = align_up_n(
        (static_cast<uint64_t>(NORM_SCALAR_PARAMS_FP32) + (GEMMA4_SLIDING_HEAD_DIM / 2u) + (GEMMA4_GLOBAL_HEAD_DIM / 2u)) * 4ULL,
        256ULL);
    cur += lay.sz_p3_norms_f32;

    uint64_t kv_total = 0ULL;
    for (uint32_t l = 0u; l < GEMMA4_NUM_KV_LAYERS; ++l) {
        const bool is_full = ((l % 6u) == 5u);
        const uint32_t hd = is_full ? GEMMA4_GLOBAL_HEAD_DIM : GEMMA4_SLIDING_HEAD_DIM;
        const uint32_t t_slot = is_full ? t_max : (t_max < GEMMA4_SLIDING_WINDOW ? t_max : GEMMA4_SLIDING_WINDOW);
        const uint64_t one_tensor = kv_single_tensor_bytes(t_slot, hd, kv_mode);
        const uint64_t one_layer_kv = 2ULL * one_tensor;
        kv_total += one_layer_kv * static_cast<uint64_t>(batch_cap);
    }
    lay.off_p5_kv_ring = cur;
    lay.sz_p5_kv_ring = align_up_n(kv_total, 256ULL);
    cur += lay.sz_p5_kv_ring;

    lay.off_p6_ple_stage = cur;
    lay.sz_p6_ple_stage = PLE_STAGE_BYTES;
    cur = align_up_n(cur + lay.sz_p6_ple_stage, 256ULL);

    lay.off_p7_act_scratch = cur;
    lay.sz_p7_act_scratch = ACTIVATION_SCRATCH_BYTES;
    cur = align_up_n(cur + lay.sz_p7_act_scratch, 256ULL);

    lay.off_p8_canary_telem = cur;
    lay.sz_p8_canary_telem = CANARY_TELEMETRY_BYTES;
    cur = align_up_n(cur + lay.sz_p8_canary_telem, 256ULL);

    lay.total_arena_bytes = cur;
    return lay;
}

static constexpr E4BV4ArenaLayout kArena128K_BF16_KV =
    compute_e4b_v4_arena_layout(131072u, 1u, KVMode::BF16);
static constexpr E4BV4ArenaLayout kArena128K_3B3B_KV =
    compute_e4b_v4_arena_layout(131072u, 1u, KVMode::HAD163_3B3B);

static_assert(kArena128K_BF16_KV.sz_p5_kv_ring == 2168455168ULL, "128K BF16 KV must be 2,168,455,168 B");
static_assert(kArena128K_3B3B_KV.sz_p5_kv_ring == 415055872ULL, "128K 3bK/3bV KV must be 415,055,872 B");
static_assert(kArena128K_BF16_KV.total_arena_bytes <= 5300ULL * 1024ULL * 1024ULL, "128K BF16 arena <= 5,300 MiB");
static_assert(kArena128K_3B3B_KV.total_arena_bytes <= 3500ULL * 1024ULL * 1024ULL, "128K 3bK/3bV arena <= 3,500 MiB");

// ----------------------------------------------------------------------------
// 4. IEEE CRC-32, Hamming(72,64) SECDED, IRIS Hash, & SplitMix64 KV Signs
// ----------------------------------------------------------------------------

inline uint32_t crc32_ieee_update(uint32_t crc, const void* data, size_t nbytes) noexcept {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(data);
    uint32_t c = ~crc;
    for (size_t i = 0; i < nbytes; ++i) {
        c ^= static_cast<uint32_t>(p[i]);
        for (int b = 0; b < 8; ++b) {
            const uint32_t mask = static_cast<uint32_t>(-static_cast<int32_t>(c & 1u));
            c = (c >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~c;
}

inline uint32_t compute_slgb_v4_header_crc32(SlgbV4Header hdr) noexcept {
    hdr.header_crc32 = 0u;
    return crc32_ieee_update(0u, &hdr, sizeof(hdr));
}

inline uint32_t secded72_encode64_cpu(uint64_t data64) noexcept {
    const uint32_t w0 = static_cast<uint32_t>(data64 & 0xFFFFFFFFULL);
    const uint32_t w1 = static_cast<uint32_t>(data64 >> 32);
    uint32_t p7 = 0u;
    p7 |= (static_cast<uint32_t>(__builtin_popcount((w0 & 0x56aaad5bu) ^ (w1 & 0xab555555u))) & 1u) << 0;
    p7 |= (static_cast<uint32_t>(__builtin_popcount((w0 & 0x9b33366du) ^ (w1 & 0xcd999999u))) & 1u) << 1;
    p7 |= (static_cast<uint32_t>(__builtin_popcount((w0 & 0xe3c3c78eu) ^ (w1 & 0xf1e1e1e1u))) & 1u) << 2;
    p7 |= (static_cast<uint32_t>(__builtin_popcount((w0 & 0x03fc07f0u) ^ (w1 & 0x01fe01feu))) & 1u) << 3;
    p7 |= (static_cast<uint32_t>(__builtin_popcount((w0 & 0x03fff800u) ^ (w1 & 0x01fffe00u))) & 1u) << 4;
    p7 |= (static_cast<uint32_t>(__builtin_popcount((w0 & 0xfc000000u) ^ (w1 & 0x01ffffffu))) & 1u) << 5;
    p7 |= (static_cast<uint32_t>(__builtin_popcount(w1 & 0xfe000000u)) & 1u) << 6;
    const uint32_t pall = static_cast<uint32_t>(__builtin_popcount(w0 ^ w1 ^ p7)) & 1u;
    return p7 | (pall << 7);
}

inline int secded72_check64_heal_cpu(uint64_t& data64, uint32_t ecc8, uint32_t& out_syn) noexcept {
    uint32_t w0 = static_cast<uint32_t>(data64 & 0xFFFFFFFFULL);
    uint32_t w1 = static_cast<uint32_t>(data64 >> 32);
    uint32_t syn = ecc8 & 0x7Fu;
    syn ^= (static_cast<uint32_t>(__builtin_popcount((w0 & 0x56aaad5bu) ^ (w1 & 0xab555555u))) & 1u) << 0;
    syn ^= (static_cast<uint32_t>(__builtin_popcount((w0 & 0x9b33366du) ^ (w1 & 0xcd999999u))) & 1u) << 1;
    syn ^= (static_cast<uint32_t>(__builtin_popcount((w0 & 0xe3c3c78eu) ^ (w1 & 0xf1e1e1e1u))) & 1u) << 2;
    syn ^= (static_cast<uint32_t>(__builtin_popcount((w0 & 0x03fc07f0u) ^ (w1 & 0x01fe01feu))) & 1u) << 3;
    syn ^= (static_cast<uint32_t>(__builtin_popcount((w0 & 0x03fff800u) ^ (w1 & 0x01fffe00u))) & 1u) << 4;
    syn ^= (static_cast<uint32_t>(__builtin_popcount((w0 & 0xfc000000u) ^ (w1 & 0x01ffffffu))) & 1u) << 5;
    syn ^= (static_cast<uint32_t>(__builtin_popcount(w1 & 0xfe000000u)) & 1u) << 6;
    const uint32_t perr = static_cast<uint32_t>(__builtin_popcount(w0 ^ w1 ^ (ecc8 & 0xFFu))) & 1u;
    out_syn = syn;
    if ((syn | perr) == 0u) return 0;
    if (perr == 1u) {
        if (syn == 0u || (syn & (syn - 1u)) == 0u) return 1;
        if (syn > 71u) return 2;
        const uint32_t p2_le = 32u - static_cast<uint32_t>(__builtin_clz(syn));
        const uint32_t bit = syn - 1u - p2_le;
        if (bit < 32u) w0 ^= (1u << bit);
        else w1 ^= (1u << (bit - 32u));
        data64 = static_cast<uint64_t>(w0) | (static_cast<uint64_t>(w1) << 32);
        return 1;
    }
    return 2;
}

inline uint64_t iris_mix_u64_cpu(uint64_t s, uint64_t val) noexcept {
    s ^= val + 0x9E3779B97F4A7C15ULL + (s << 6) + (s >> 2);
    s *= 0xBF58476D1CE4E5B9ULL;
    s ^= (s >> 31);
    return s;
}

inline uint64_t iris_hash_host_cpu(const float* h_in, int B, int D) noexcept {
    uint64_t acc = 0ULL;
    const int n = B * D;
    for (int i = 0; i < n; ++i) {
        uint32_t u = 0u;
        std::memcpy(&u, &h_in[i], 4);
        acc ^= uint64_t(u) * 0x9E3779B97F4A7C15ULL + uint64_t(i);
    }
    return acc;
}

inline uint64_t iris_advance_state_cpu(
    uint64_t prev_state,
    uint64_t h_hash,
    uint32_t ded_cnt = 0u,
    uint32_t step_ctr = 0u,
    uint32_t kv_oob_cnt = 0u
) noexcept {
    uint64_t st = iris_mix_u64_cpu(prev_state, h_hash);
    st = iris_mix_u64_cpu(st, uint64_t(ded_cnt));
    st = iris_mix_u64_cpu(st, (uint64_t(step_ctr) << 32) | uint64_t(kv_oob_cnt));
    return st;
}

inline uint32_t iris_crc32_fold_cpu(uint64_t st) noexcept {
    return static_cast<uint32_t>(st ^ (st >> 32));
}

inline WatchdogAction evaluate_canary_watchdog(
    const HoloSphereRazorCanary64& can,
    uint32_t expected_iris_crc,
    bool check_iris
) noexcept {
    if (can.kv_oob_cnt > 0u) return WatchdogAction::SAFE_HALT_KV_OOB;
    if (can.poisoned > 0u || can.ded_cnt > 0u) return WatchdogAction::SAFE_HALT_DED_ROLLBACK;
    if (check_iris && can.iris_runtime_crc_u32 != expected_iris_crc) {
        return WatchdogAction::SAFE_HALT_DED_ROLLBACK;
    }
    if (can.iris_mismatch_count_u32 > 0u) return WatchdogAction::SAFE_HALT_DED_ROLLBACK;
    return WatchdogAction::CONTINUE;
}

inline WatchdogAction record_iris_watchdog_result(
    HoloSphereRazorCanary64& can,
    uint32_t expected_iris_crc,
    bool check_iris
) noexcept {
    if (check_iris && can.iris_runtime_crc_u32 != expected_iris_crc) {
        can.iris_mismatch_count_u32 += 1u;
        can.poisoned = 1u;
    }
    return evaluate_canary_watchdog(can, expected_iris_crc, check_iris);
}

inline uint64_t splitmix64_next(uint64_t& state) noexcept {
    state += 0x9E3779B97F4A7C15ULL;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

inline void generate_kv_sign_masks_cpu(
    uint64_t seed_base,
    uint32_t layer_idx,
    uint32_t is_val,
    uint32_t hd,
    uint32_t out_words[16]
) noexcept {
    for (int i = 0; i < 16; ++i) out_words[i] = 0u;
    uint64_t st = seed_base + uint64_t(layer_idx) * 131ULL + uint64_t(is_val) * 9973ULL + uint64_t(hd) * 17ULL;
    const uint32_t n_u32 = hd >> 5;
    for (uint32_t w = 0u; w < n_u32; ++w) {
        out_words[w] = static_cast<uint32_t>(splitmix64_next(st) & 0xFFFFFFFFULL);
    }
}

inline void hm_had163_fwd_cpu(
    const float* x,
    float* y,
    int hd,
    const uint32_t d_mask[16],
    const uint32_t s_mask[16]
) noexcept {
    const int m_h = hd >> 4;
    const float inv_s = (hd == 256) ? 0.0625f : 0.04419417382415922f;
    float t1[512];
    float t2[512];
    for (int i = 0; i < hd; ++i) {
        t1[i] = (((d_mask[i >> 5] >> (i & 31)) & 1u) != 0u) ? -x[i] : x[i];
    }
    for (int blk = 0; blk < m_h; ++blk) {
        for (int r = 0; r < 16; ++r) {
            const uint16_t rm = kHad163RowNegMask[r];
            float acc = 0.0f;
            for (int c = 0; c < 16; ++c) {
                const float v = t1[blk * 16 + c];
                acc += (((rm >> c) & 1u) != 0u) ? -v : v;
            }
            const int d = blk * 16 + r;
            t2[d] = (((s_mask[d >> 5] >> (d & 31)) & 1u) != 0u) ? -acc : acc;
        }
    }
    for (int blk = 0; blk < m_h; ++blk) {
        for (int r = 0; r < 16; ++r) {
            float acc = 0.0f;
            for (int c = 0; c < m_h; ++c) {
                const float v = t2[c * 16 + r];
                acc += ((__builtin_popcount(static_cast<unsigned int>(blk & c)) & 1) != 0) ? -v : v;
            }
            y[blk * 16 + r] = acc * inv_s;
        }
    }
}

inline void hm_had163_inv_cpu(
    const float* y,
    float* x,
    int hd,
    const uint32_t d_mask[16],
    const uint32_t s_mask[16]
) noexcept {
    const int m_h = hd >> 4;
    const float inv_s = (hd == 256) ? 0.0625f : 0.04419417382415922f;
    float t1[512];
    for (int blk = 0; blk < m_h; ++blk) {
        for (int r = 0; r < 16; ++r) {
            float acc = 0.0f;
            for (int c = 0; c < m_h; ++c) {
                const float v = y[c * 16 + r];
                acc += ((__builtin_popcount(static_cast<unsigned int>(blk & c)) & 1) != 0) ? -v : v;
            }
            const int d = blk * 16 + r;
            t1[d] = (((s_mask[d >> 5] >> (d & 31)) & 1u) != 0u) ? -acc : acc;
        }
    }
    for (int blk = 0; blk < m_h; ++blk) {
        for (int r = 0; r < 16; ++r) {
            const uint16_t cm = kHad163ColNegMask[r];
            float acc = 0.0f;
            for (int c = 0; c < 16; ++c) {
                const float v = t1[blk * 16 + c];
                acc += (((cm >> c) & 1u) != 0u) ? -v : v;
            }
            const int d = blk * 16 + r;
            const float xv = (((d_mask[d >> 5] >> (d & 31)) & 1u) != 0u) ? -acc : acc;
            x[d] = xv * inv_s;
        }
    }
}

inline void had163_16_cpu(const float in16[16], float out16[16], bool transpose = false) noexcept {
    const uint16_t* masks = transpose ? kHad163ColNegMask : kHad163RowNegMask;
    for (int r = 0; r < 16; ++r) {
        float acc = 0.0f;
        const uint16_t m = masks[r];
        for (int c = 0; c < 16; ++c) acc += ((m >> c) & 1u) ? -in16[c] : in16[c];
        out16[r] = acc * 0.25f;
    }
}

// ----------------------------------------------------------------------------
// 5. Hardened 100 Hz NVML Energy & Throttle Monitor (Mutex + Thread Join Guard)
// ----------------------------------------------------------------------------

struct NvmlSampleWindow {
    double avg_power_w = 0.0;
    double peak_power_w = 0.0;
    double min_power_w = 0.0;
    double energy_j = 0.0;
    double energy_wh = 0.0;
    double duration_s = 0.0;
    double effective_hz = 0.0;
    double temp_mean_c = 0.0;
    double temp_max_c = 0.0;
    uint64_t throttle_mask = 0ULL;
    uint64_t unknown_bits = 0ULL;
    uint32_t sample_count = 0u;
    bool telemetry_complete = false;
    bool valid = false;
};

class NvmlSampler100Hz {
public:
    static constexpr uint64_t KNOWN_THROTTLE_MASK = 0x00000000000001FFULL;

    NvmlSampler100Hz() = default;
    ~NvmlSampler100Hz() { shutdown(); }

    bool init(int gpu_index = 0) {
        std::lock_guard<std::mutex> lk(mu_);
        if (ready_) return true;
        handle_ = dlopen("libnvidia-ml.so.1", RTLD_LAZY);
        if (!handle_) return false;
        using InitFn = int (*)();
        using ShutFn = int (*)();
        using DevFn = int (*)(unsigned int, void**);
        using PowFn = int (*)(void*, unsigned int*);
        using TmpFn = int (*)(void*, int, unsigned int*);
        using ThrFn = int (*)(void*, unsigned long long*);
        fn_init_ = reinterpret_cast<InitFn>(dlsym(handle_, "nvmlInit_v2"));
        fn_shut_ = reinterpret_cast<ShutFn>(dlsym(handle_, "nvmlShutdown"));
        fn_dev_ = reinterpret_cast<DevFn>(dlsym(handle_, "nvmlDeviceGetHandleByIndex_v2"));
        fn_pow_ = reinterpret_cast<PowFn>(dlsym(handle_, "nvmlDeviceGetPowerUsage"));
        fn_tmp_ = reinterpret_cast<TmpFn>(dlsym(handle_, "nvmlDeviceGetTemperature"));
        fn_thr_ = reinterpret_cast<ThrFn>(dlsym(handle_, "nvmlDeviceGetCurrentClocksThrottleReasons"));
        if (!fn_init_ || !fn_dev_ || !fn_pow_ || !fn_tmp_) {
            dlclose(handle_);
            handle_ = nullptr;
            return false;
        }
        if (fn_init_() != 0) {
            dlclose(handle_);
            handle_ = nullptr;
            return false;
        }
        inited_ = true;
        if (fn_dev_(static_cast<unsigned int>(gpu_index), &dev_) != 0 || !dev_) {
            if (fn_shut_) { (void)fn_shut_(); }
            inited_ = false;
            dlclose(handle_);
            handle_ = nullptr;
            return false;
        }
        ready_ = true;
        return true;
    }

    bool start() {
        std::lock_guard<std::mutex> lk(mu_);
        if (!ready_ || worker_.joinable()) return false;
        stop_flag_.store(false, std::memory_order_release);
        samples_t_mw_.clear();
        temp_sum_c_ = 0.0;
        temp_cnt_ = 0u;
        peak_c_ = 0.0;
        throttle_or_ = 0ULL;
        t0_ = std::chrono::steady_clock::now();
        worker_ = std::thread([this]() {
            auto next_tick = t0_;
            while (!stop_flag_.load(std::memory_order_acquire)) {
                unsigned int mw = 0u, tc = 0u;
                unsigned long long thr = 0ULL;
                const auto now = std::chrono::steady_clock::now();
                const double t_s = std::chrono::duration<double>(now - t0_).count();
                const bool got_p = (fn_pow_(dev_, &mw) == 0 && mw > 0u);
                const bool got_t = (fn_tmp_(dev_, 0, &tc) == 0 && tc > 0u);
                const bool got_thr = (fn_thr_ != nullptr && fn_thr_(dev_, &thr) == 0);
                {
                    std::lock_guard<std::mutex> g(mu_);
                    if (got_p) samples_t_mw_.emplace_back(t_s, mw);
                    if (got_t) {
                        const double td = static_cast<double>(tc);
                        temp_sum_c_ += td;
                        temp_cnt_ += 1u;
                        peak_c_ = std::max(peak_c_, td);
                    }
                    if (got_thr) throttle_or_ |= static_cast<uint64_t>(thr);
                }
                next_tick += std::chrono::milliseconds(10);
                const auto after = std::chrono::steady_clock::now();
                if (next_tick <= after) next_tick = after + std::chrono::milliseconds(10);
                std::this_thread::sleep_until(next_tick);
            }
        });
        return true;
    }

    NvmlSampleWindow stop() {
        NvmlSampleWindow out{};
        if (!ready_) return out;
        stop_flag_.store(true, std::memory_order_release);
        if (worker_.joinable()) worker_.join();
        const auto t1 = std::chrono::steady_clock::now();
        std::lock_guard<std::mutex> lk(mu_);
        out.duration_s = std::chrono::duration<double>(t1 - t0_).count();
        if (samples_t_mw_.empty() || out.duration_s <= 0.0 || temp_cnt_ == 0u) return out;
        out.sample_count = static_cast<uint32_t>(samples_t_mw_.size());
        out.effective_hz = static_cast<double>(out.sample_count) / out.duration_s;
        out.temp_max_c = peak_c_;
        out.temp_mean_c = temp_sum_c_ / static_cast<double>(temp_cnt_);
        out.throttle_mask = throttle_or_;
        out.unknown_bits = throttle_or_ & ~KNOWN_THROTTLE_MASK;
        double pmin = 1.0e9, pmax = 0.0;
        for (const auto& s : samples_t_mw_) {
            const double w = static_cast<double>(s.second) * 1.0e-3;
            pmin = std::min(pmin, w);
            pmax = std::max(pmax, w);
        }
        out.min_power_w = pmin;
        out.peak_power_w = pmax;
        if (samples_t_mw_.size() >= 2u) {
            double e_j = 0.0;
            const double first_w = static_cast<double>(samples_t_mw_.front().second) * 1.0e-3;
            const double last_w = static_cast<double>(samples_t_mw_.back().second) * 1.0e-3;
            if (samples_t_mw_.front().first > 0.0) e_j += first_w * samples_t_mw_.front().first;
            for (size_t i = 1u; i < samples_t_mw_.size(); ++i) {
                const double dt = std::max(0.0, samples_t_mw_[i].first - samples_t_mw_[i - 1u].first);
                const double p0 = static_cast<double>(samples_t_mw_[i - 1u].second) * 1.0e-3;
                const double p1 = static_cast<double>(samples_t_mw_[i].second) * 1.0e-3;
                e_j += 0.5 * (p0 + p1) * dt;
            }
            if (out.duration_s > samples_t_mw_.back().first) e_j += last_w * (out.duration_s - samples_t_mw_.back().first);
            out.energy_j = e_j;
            out.avg_power_w = e_j / out.duration_s;
        } else {
            out.avg_power_w = static_cast<double>(samples_t_mw_[0].second) * 1.0e-3;
            out.energy_j = out.avg_power_w * out.duration_s;
        }
        out.energy_wh = out.energy_j / 3600.0;
        out.telemetry_complete = (out.sample_count >= 10u)
                              && (out.effective_hz >= 95.0 && out.effective_hz <= 500.0)
                              && (out.temp_mean_c > 0.0 && out.temp_mean_c <= out.temp_max_c && out.temp_max_c <= 115.0)
                              && (out.avg_power_w >= 1.0 && out.avg_power_w <= 600.0)
                              && (out.duration_s > 0.0 && out.duration_s <= 86400.0)
                              && (out.unknown_bits == 0ULL);
        out.valid = out.telemetry_complete;
        return out;
    }

    void shutdown() {
        stop_flag_.store(true, std::memory_order_release);
        if (worker_.joinable()) worker_.join();
        std::lock_guard<std::mutex> lk(mu_);
        if (inited_ && fn_shut_) { (void)fn_shut_(); }
        inited_ = false;
        ready_ = false;
        dev_ = nullptr;
        if (handle_) { dlclose(handle_); handle_ = nullptr; }
    }

private:
    std::mutex mu_;
    void* handle_ = nullptr;
    void* dev_ = nullptr;
    int (*fn_init_)() = nullptr;
    int (*fn_shut_)() = nullptr;
    int (*fn_dev_)(unsigned int, void**) = nullptr;
    int (*fn_pow_)(void*, unsigned int*) = nullptr;
    int (*fn_tmp_)(void*, int, unsigned int*) = nullptr;
    int (*fn_thr_)(void*, unsigned long long*) = nullptr;
    bool inited_ = false;
    bool ready_ = false;
    std::atomic<bool> stop_flag_{false};
    std::thread worker_;
    std::vector<std::pair<double, unsigned int>> samples_t_mw_;
    double temp_sum_c_ = 0.0;
    uint32_t temp_cnt_ = 0u;
    double peak_c_ = 0.0;
    uint64_t throttle_or_ = 0ULL;
    std::chrono::steady_clock::time_point t0_{};
};

inline bool parse_uint64_strict_field(const char* begin, const char* end, uint64_t& out_val) noexcept {
    if (!begin || !end || begin >= end) return false;
    while (begin < end && (*begin == ' ' || *begin == '\t' || *begin == '\n' || *begin == '\r')) ++begin;
    while (end > begin && (end[-1] == ' ' || end[-1] == '\t' || end[-1] == '\n' || end[-1] == '\r')) --end;
    if (begin >= end) return false;
    for (const char* p = begin; p < end; ++p) {
        if (*p < '0' || *p > '9') return false;
    }
    std::string tmp(begin, static_cast<size_t>(end - begin));
    errno = 0;
    char* ep = nullptr;
    const unsigned long long v = std::strtoull(tmp.c_str(), &ep, 10);
    if (errno == ERANGE || ep != tmp.c_str() + tmp.size()) return false;
    out_val = static_cast<uint64_t>(v);
    return true;
}

inline bool parse_safetensors_ple_offsets(
    const std::string& hdr,
    uint64_t hlen,
    uint64_t file_size,
    uint64_t& out_ple_base_offset
) noexcept {
    if (hlen == 0ULL || hlen > file_size || 8ULL > file_size - hlen) return false;
    const std::string needle = "\"model.language_model.embed_tokens_per_layer.weight\"";
    const size_t pos = hdr.find(needle);
    if (pos == std::string::npos) return false;
    const size_t off_pos = hdr.find("\"data_offsets\"", pos);
    if (off_pos == std::string::npos) return false;
    const size_t lb = hdr.find('[', off_pos);
    const size_t cm = (lb != std::string::npos) ? hdr.find(',', lb) : std::string::npos;
    const size_t rb = (cm != std::string::npos) ? hdr.find(']', cm) : std::string::npos;
    if (lb == std::string::npos || cm == std::string::npos || rb == std::string::npos) return false;
    uint64_t d0 = 0ULL, d1 = 0ULL;
    if (!parse_uint64_strict_field(hdr.c_str() + lb + 1, hdr.c_str() + cm, d0)) return false;
    if (!parse_uint64_strict_field(hdr.c_str() + cm + 1, hdr.c_str() + rb, d1)) return false;
    const uint64_t exp_bytes = uint64_t(GEMMA4_VOCAB_SIZE) * uint64_t(GEMMA4_NUM_LAYERS * GEMMA4_PLE_DIM) * 2ULL;
    const uint64_t data_base = 8ULL + hlen;
    if (d1 <= d0 || (d1 - d0) != exp_bytes || d1 > file_size - data_base) return false;
    out_ple_base_offset = data_base + d0;
    return true;
}

inline int run_arena_cpu_selftest() {
    // 1. IEEE CRC-32 + SlgbV4Header CRC-32 check
    const char crc_vec[9] = {'1', '2', '3', '4', '5', '6', '7', '8', '9'};
    if (crc32_ieee_update(0u, crc_vec, 9u) != 0xCBF43926u) return 1;
    SlgbV4Header hdr{};
    std::memcpy(hdr.magic, SLGB_V4_MAGIC, sizeof(SLGB_V4_MAGIC));
    hdr.version = SLGB_V4_VERSION;
    hdr.num_layers = GEMMA4_NUM_LAYERS;
    hdr.hidden_size = GEMMA4_HIDDEN_SIZE;
    hdr.interm_size = GEMMA4_INTERM_SIZE;
    hdr.ple_dim = GEMMA4_PLE_DIM;
    hdr.vocab_size = GEMMA4_VOCAB_SIZE;
    hdr.num_linears = SLGB_V4_TOTAL_LINEARS;
    hdr.rot_mode = 1u;
    hdr.group_size = 32u;
    hdr.total_w64 = SLGB_V4_REF_W64;
    hdr.total_sc = SLGB_V4_REF_SC;
    hdr.total_norms = NORM_SCALAR_PARAMS_FP32;
    hdr.farkas_upgraded = 118ULL;
    hdr.header_crc32 = compute_slgb_v4_header_crc32(hdr);
    if (hdr.header_crc32 == 0u || compute_slgb_v4_header_crc32(hdr) != hdr.header_crc32) return 1;

    // 2. SECDED(72,64) clean + all 64 data-bit SEC + 8 ECC-bit SEC + DED pairs
    const uint64_t sample = 0x123456789ABCDEF0ULL;
    const uint32_t ecc = secded72_encode64_cpu(sample);
    uint64_t w = sample;
    uint32_t syn = 99u;
    if (secded72_check64_heal_cpu(w, ecc, syn) != 0 || syn != 0u) return 1;
    for (int b = 0; b < 64; ++b) {
        w = sample ^ (1ULL << b);
        if (secded72_check64_heal_cpu(w, ecc, syn) != 1 || w != sample || syn == 0u) return 1;
    }
    for (int eb = 0; eb < 8; ++eb) {
        w = sample;
        if (secded72_check64_heal_cpu(w, ecc ^ (1u << eb), syn) != 1 || w != sample) return 1;
    }
    const int ded_pairs[3][2] = {{0, 1}, {3, 44}, {17, 63}};
    for (const auto& pr : ded_pairs) {
        w = sample ^ (1ULL << pr[0]) ^ (1ULL << pr[1]);
        if (secded72_check64_heal_cpu(w, ecc, syn) != 2) return 1;
    }

    // 3. Sloane Had.16.3 exact orthogonality
    float x16[16], y16[16], z16[16];
    for (int i = 0; i < 16; ++i) x16[i] = std::sin(0.31f * float(i + 1));
    had163_16_cpu(x16, y16, false);
    had163_16_cpu(y16, z16, true);
    for (int i = 0; i < 16; ++i) if (std::fabs(x16[i] - z16[i]) > 1e-5f) return 1;

    // 4. H_16 x Had.16.3 (d=256) and H_32 x Had.16.3 (d=512) exact orthogonality
    for (int hd : {256, 512}) {
        uint32_t dm[16], sm[16];
        generate_kv_sign_masks_cpu(KV_D_SEED_BASE, 5u, 0u, static_cast<uint32_t>(hd), dm);
        generate_kv_sign_masks_cpu(KV_S_SEED_BASE, 5u, 0u, static_cast<uint32_t>(hd), sm);
        std::vector<float> xin(static_cast<size_t>(hd)), yrot(static_cast<size_t>(hd)), xrec(static_cast<size_t>(hd));
        for (int i = 0; i < hd; ++i) xin[static_cast<size_t>(i)] = std::cos(0.13f * float(i + 1)) * 2.5f;
        hm_had163_fwd_cpu(xin.data(), yrot.data(), hd, dm, sm);
        hm_had163_inv_cpu(yrot.data(), xrec.data(), hd, dm, sm);
        double max_err = 0.0;
        for (int i = 0; i < hd; ++i) {
            max_err = std::max(max_err, std::fabs(double(xin[static_cast<size_t>(i)]) - double(xrec[static_cast<size_t>(i)])));
        }
        if (!(max_err <= 1e-5)) return 1;
    }

    // 5. IRIS state hash + Watchdog state machine checks
    const float h_vec[8] = {1.0f, -0.5f, 0.25f, 2.0f, -1.5f, 0.75f, -0.125f, 3.0f};
    const uint64_t ist = iris_advance_state_cpu(0ULL, iris_hash_host_cpu(h_vec, 1, 8), 0u, 1u, 0u);
    const uint32_t icrc = iris_crc32_fold_cpu(ist);
    HoloSphereRazorCanary64 can{};
    can.iris_runtime_crc_u32 = icrc;
    if (evaluate_canary_watchdog(can, icrc, true) != WatchdogAction::CONTINUE) return 1;
    if (record_iris_watchdog_result(can, icrc ^ 1u, true) != WatchdogAction::SAFE_HALT_DED_ROLLBACK) return 1;
    if (can.iris_mismatch_count_u32 != 1u || can.poisoned != 1u) return 1;
    HoloSphereRazorCanary64 can_oob{};
    can_oob.iris_runtime_crc_u32 = icrc;
    can_oob.kv_oob_cnt = 1u;
    if (evaluate_canary_watchdog(can_oob, icrc, true) != WatchdogAction::SAFE_HALT_KV_OOB) return 1;

    // 6. Arena layout & batch_cap scaling + NVML throttle mask / lifecycle check
    const E4BV4ArenaLayout lay_b1  = compute_e4b_v4_arena_layout(256u, 1u, KVMode::HAD163_3B3B);
    const E4BV4ArenaLayout lay_b16 = compute_e4b_v4_arena_layout(256u, 16u, KVMode::HAD163_3B3B);
    if (lay_b16.sz_p5_kv_ring != 16ULL * lay_b1.sz_p5_kv_ring) return 1;
    if ((NvmlSampler100Hz::KNOWN_THROTTLE_MASK & (1ULL << 8)) == 0ULL) return 1;
    if ((NvmlSampler100Hz::KNOWN_THROTTLE_MASK & (1ULL << 9)) != 0ULL) return 1;
    if ((NvmlSampler100Hz::KNOWN_THROTTLE_MASK & (1ULL << 10)) != 0ULL) return 1;
    {
        NvmlSampler100Hz nvml;
        if (nvml.start()) return 1;
        const NvmlSampleWindow w_empty = nvml.stop();
        if (w_empty.valid || w_empty.telemetry_complete) return 1;
        nvml.shutdown();
    }

    // 7. Overflow-safe & ERANGE-safe safetensors PLE offset parser checks
    const uint64_t ple_bytes = uint64_t(GEMMA4_VOCAB_SIZE) * uint64_t(GEMMA4_NUM_LAYERS * GEMMA4_PLE_DIM) * 2ULL;
    const std::string ok_hdr =
        "{\"model.language_model.embed_tokens_per_layer.weight\":{\"dtype\":\"BF16\",\"shape\":[262144,10752],\"data_offsets\":[64," +
        std::to_string(64ULL + ple_bytes) + "]}}";
    uint64_t parsed_off = 0ULL;
    if (!parse_safetensors_ple_offsets(ok_hdr, ok_hdr.size(), 8ULL + ok_hdr.size() + 64ULL + ple_bytes, parsed_off)) return 1;
    if (parsed_off != 8ULL + ok_hdr.size() + 64ULL) return 1;

    const std::string erange_hdr =
        "{\"model.language_model.embed_tokens_per_layer.weight\":{\"data_offsets\":[0,999999999999999999999999]}}";
    if (parse_safetensors_ple_offsets(erange_hdr, erange_hdr.size(), 1ULL << 40, parsed_off)) return 1;

    const uint64_t wrap_d1 = UINT64_MAX;
    const uint64_t wrap_d0 = wrap_d1 - ple_bytes;
    const std::string wrap_hdr =
        "{\"model.language_model.embed_tokens_per_layer.weight\":{\"data_offsets\":[" +
        std::to_string(wrap_d0) + "," + std::to_string(wrap_d1) + "]}}";
    if (parse_safetensors_ple_offsets(wrap_hdr, wrap_hdr.size(), 1024ULL, parsed_off)) return 1;

    const std::string neg_hdr =
        "{\"model.language_model.embed_tokens_per_layer.weight\":{\"data_offsets\":[-1," +
        std::to_string(ple_bytes - 1ULL) + "]}}";
    if (parse_safetensors_ple_offsets(neg_hdr, neg_hdr.size(), 1ULL << 40, parsed_off)) return 1;

    std::printf("CPU_SELFTEST_PASS bf16_128k_mib=%.2f kv3b3b_128k_mib=%.2f\n",
                double(kArena128K_BF16_KV.total_arena_bytes) / (1024.0 * 1024.0),
                double(kArena128K_3B3B_KV.total_arena_bytes) / (1024.0 * 1024.0));
    return 0;
}

}  // namespace sg3

#endif  // SILIGEMMA_V3_ARENA_HPP
