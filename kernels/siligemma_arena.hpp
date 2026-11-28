// SPDX-License-Identifier: Apache-2.0
// SiliGemma 1.0: SiliGemma-Native Form B Static Arena, Zero-Anchor Wire
// Layout, Canonical 0-ULP Reduction Trees, IRIS/SECDED Telemetry, & CPU Reference.
//
// Pure C++20 header (compiles standalone under g++ -std=c++20 AND under nvcc -arch=sm_86).
// Zero third-party Python/PyTorch/transformers/cuBLAS anchors.

#ifndef SILIGEMMA_ARENA_HPP
#define SILIGEMMA_ARENA_HPP

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <thread>
#include <utility>
#include <vector>

namespace siligemma {

// ----------------------------------------------------------------------------
// 1. Pinned Gemma-4-E2B-it Form B Architectural & Wire Constants
// ----------------------------------------------------------------------------

static constexpr uint32_t SLGB_MAGIC                 = 0x534C4734u;  // "SLG4"
static constexpr uint32_t SLGB_VERSION               = 1u;
static constexpr uint32_t GEMMA4_BOS_TOKEN_ID        = 2u;
static constexpr uint32_t GEMMA4_EOS_TOKEN_ID_0      = 1u;
static constexpr uint32_t GEMMA4_EOS_TOKEN_ID_1      = 106u;
static constexpr uint32_t GEMMA4_PAD_TOKEN_ID        = 0u;
static constexpr uint32_t GEMMA4_VOCAB_SIZE          = 262144u;
static constexpr uint32_t GEMMA4_HIDDEN_SIZE         = 1536u;
static constexpr uint32_t GEMMA4_NUM_LAYERS          = 35u;
static constexpr uint32_t GEMMA4_NUM_KV_SHARED       = 20u;
static constexpr uint32_t GEMMA4_FIRST_SHARED_LAYER  = 15u;          // L15..L34 reuse L13/L14
static constexpr uint32_t GEMMA4_KV_STORE_SLIDING    = 13u;
static constexpr uint32_t GEMMA4_KV_STORE_FULL       = 14u;
static constexpr uint32_t GEMMA4_NUM_ATTN_HEADS      = 8u;
static constexpr uint32_t GEMMA4_NUM_KV_HEADS        = 1u;
static constexpr uint32_t GEMMA4_SLIDING_HEAD_DIM    = 256u;
static constexpr uint32_t GEMMA4_GLOBAL_HEAD_DIM     = 512u;
static constexpr uint32_t GEMMA4_SLIDING_WINDOW      = 512u;
static constexpr uint32_t GEMMA4_INTERMEDIATE_LO     = 6144u;        // L0..14
static constexpr uint32_t GEMMA4_INTERMEDIATE_HI     = 12288u;       // L15..34
static constexpr uint32_t GEMMA4_PLE_DIM             = 256u;
static constexpr float    GEMMA4_FINAL_SOFTCAP       = 30.0f;
static constexpr float    GEMMA4_RMS_NORM_EPS        = 1.0e-6f;
static constexpr float    GEMMA4_ROPE_THETA_SLIDING  = 10000.0f;
static constexpr float    GEMMA4_ROPE_THETA_FULL     = 1000000.0f;
static constexpr float    GEMMA4_FULL_PARTIAL_ROTARY = 0.25f;
static constexpr uint32_t GEMMA4_FULL_ROTATED_PAIRS  = 64u;
static constexpr uint32_t GEMMA4_FULL_NOPE_PAIRS     = 192u;
static constexpr uint32_t GEMMA4_SLID_ROTATED_PAIRS  = 128u;

static constexpr uint32_t LIVE_LINEAR_COUNT          = 276u;
static constexpr uint32_t DEAD_KV_TENSORS_OMITTED    = 60u;          // 20 x (k_proj, v_proj, k_norm)
static constexpr uint64_t LIVE_LINEAR_PARAMS         = 1876819968ULL;
static constexpr uint64_t DEAD_KV_PARAMS_ABSENT      = 18880512ULL;
static constexpr uint32_t NORM_SCALAR_PARAMS_FP32    = 285987u;
static constexpr uint64_t EMBED_TOKENS_PARAMS        = 402653184ULL;
static constexpr uint64_t EMBED_TOKENS_BF16_BYTES    = 805306368ULL;
static constexpr uint64_t LM_HEAD_SHADOW_G32_BYTES   = 226492416ULL;
static constexpr uint64_t PLE_HOST_PINNED_PARAMS     = 2348810240ULL;
static constexpr uint64_t PLE_HOST_PINNED_BYTES      = 4697620480ULL;
static constexpr uint32_t PLE_DMA_BYTES_PER_TOKEN    = 17920u;       // 35 * 256 * 2 B

static constexpr uint64_t WIRE_BYTES_G32_45BPW       = 1055711232ULL;
static constexpr uint64_t WIRE_BYTES_G128_4125BPW    = 967735296ULL;

// Hub & U-4 Loop Constants
static constexpr uint32_t HUB_STEER_START_LAYER      = 10u;
static constexpr uint32_t HUB_STEER_END_LAYER        = 14u;
static constexpr uint32_t LOOP_START_LAYER           = 25u;
static constexpr uint32_t LOOP_END_LAYER             = 33u;
static constexpr uint32_t LOOP_NUM_LAYERS            = 9u;           // L25..L33
static constexpr uint32_t LOOP_NUM_GATES             = 3u;           // q, mlp, ple
static constexpr uint32_t LOOP_GATE_RANK             = 16u;
static constexpr uint32_t LOOP_CONTROLLER_PARAMS     = 2695680u;
static constexpr uint64_t LOOP_CONTROLLER_BF16_BYTES = 5391360ULL;
static constexpr uint64_t LOOP_SEGMENT_LINEAR_PARAMS = 579600384ULL;
static constexpr uint64_t LOOP_SEGMENT_G32_BYTES     = 326025216ULL;
static constexpr uint64_t LOOP_SEGMENT_G128_BYTES    = 298856448ULL;
static constexpr uint32_t MAX_LOOP_PASSES            = 3u;

// Contraction & Safety Thresholds (Riccati Decoupling, Step-Ratio Bound, IRIS Canary)
static constexpr double   RICCATI_RHO_LIMIT          = 0.6180;       // rho < 0.6180 (G3 <= 2)
static constexpr float    S164_STEP_RATIO_LIMIT      = 1.5f;         // s_p < 1.5
static constexpr float    LOOP_EXIT_COS_MIN          = 0.75f;
static constexpr uint32_t IRIS_WEYL_MIX              = 0x9E3779B9u;
static constexpr uint32_t LORA_WOODBURY_RANK         = 4u;
static constexpr uint32_t WOODBURY_DIM               = 8u;
static constexpr size_t   WOODBURY_CONST_BYTES       = 256u;         // 8x8 FP32 = 256 B
static constexpr int32_t  BATCH_ENVELOPE_MAX         = 16;

// Exact Arena Partition Constants
static constexpr uint64_t KV_RING_SLIDING_BYTES      = 6291456ULL;   // 12 * 512 * 2 * 256 * 2
static constexpr uint64_t PLE_STAGE_BYTES            = 573440ULL;    // 2 * 16 * 17,920 B
static constexpr uint64_t ACTIVATION_SCRATCH_BYTES   = 20217856ULL;  // P7 B=16 static workspace
static constexpr uint64_t CANARY_TELEMETRY_BYTES     = 65536ULL;     // P8 64 KiB Canary+Telemetry

// ----------------------------------------------------------------------------
// 2. IRIS + [16, 11, 4] 64-Byte Telemetry Canary & Watchdog ABI
// ----------------------------------------------------------------------------

// Unified IRIS + Hamming(72,64) / [16, 11, 4] 64-Byte Telemetry Canary & Watchdog ABI
struct alignas(64) HoloSphereRazorCanary64 {
    uint64_t iris_state;               // [0..7]   Rolling 64-bit IRIS digest
    uint64_t checksum;                 // [8..15]  iris_state ^ uint64_t(poisoned)
    uint32_t sec_cnt;                  // [16..19] Tier-1 1-bit SEC healed count (non-fatal)
    uint32_t ded_cnt;                  // [20..23] Tier-2 2-bit DED fatal count
    uint32_t poisoned;                 // [24..27] Fatal poison flag (DED / IRIS ONLY, never SEC!)
    uint32_t step_ctr;                 // [28..31] Monotonic token/graph epoch
    uint32_t u4_passes;                // [32..35] Active U-4 loop passes
    uint32_t wb_applied;               // [36..39] Woodbury hub apply counter
    uint32_t iris_runtime_crc_u32;     // [40..43] Full 32-bit folded IRIS runtime state CRC
    uint32_t iris_mismatch_count_u32;  // [44..47] Runtime trace mismatch counter
    uint32_t last_syndrome_u32;        // [48..51] Last SECDED syndrome observed
    uint32_t reserved_u32[3];          // [52..63] Reserved zero padding
};
static_assert(sizeof(HoloSphereRazorCanary64) == 64u, "HoloSphereRazorCanary64 must be 64 B");
static_assert(offsetof(HoloSphereRazorCanary64, iris_state) == 0u, "iris_state offset");
static_assert(offsetof(HoloSphereRazorCanary64, checksum) == 8u, "checksum offset");
static_assert(offsetof(HoloSphereRazorCanary64, sec_cnt) == 16u, "sec_cnt offset");
static_assert(offsetof(HoloSphereRazorCanary64, ded_cnt) == 20u, "ded_cnt offset");
static_assert(offsetof(HoloSphereRazorCanary64, poisoned) == 24u, "poisoned offset");
static_assert(offsetof(HoloSphereRazorCanary64, iris_runtime_crc_u32) == 40u, "iris_crc offset");

enum class WatchdogAction : uint32_t {
    CONTINUE = 0u,
    RAMP_SLEW_CAPPED = 1u,
    SAFE_HALT_DED_ROLLBACK = 2u,
    SAFE_HALT_DEADLINE_OVERRUN = 3u,
    SAFE_HALT_BOS_CONTRACT = 4u,
    SAFE_HALT_RICCATI_INSTABILITY = 5u,
};

enum class LinearRole : uint32_t {
    Q_PROJ = 0u,
    K_PROJ = 1u,
    V_PROJ = 2u,
    O_PROJ = 3u,
    GATE_PROJ = 4u,
    UP_PROJ = 5u,
    DOWN_PROJ = 6u,
    PLE_GATE = 7u,
    PLE_PROJ = 8u,
    GLOBAL_PLE_MODEL_PROJ = 9u,
};

enum class ValidationError : int32_t {
    OK = 0,
    ERR_BAD_MAGIC = -101,
    ERR_BAD_VERSION = -102,
    ERR_BOS_NOT_2 = -103,
    ERR_EMPTY_TOKENS = -104,
    ERR_BAD_TOPOLOGY = -105,
    ERR_BAD_GROUP_SIZE = -106,
    ERR_BAD_LINEAR_COUNT = -107,
    ERR_DEAD_KV_PRESENT = -108,
    ERR_MISSING_STORE_KV = -109,
    ERR_BAD_WIRE_BYTES = -110,
    ERR_BAD_KV_SOURCE = -111,
    ERR_BAD_DIMS = -112,
    ERR_DED_SAFE_HALT = -113,
    ERR_IRIS_MISMATCH = -114,
    ERR_RICCATI_RHO_GE_LIMIT = -115,
    ERR_S164_STEP_DIVERGENCE = -116,
    ERR_LOOP_K_INVALID = -117,
    ERR_BAD_TOKEN_ID = -118,
    ERR_BAD_CRC32 = -119,
    ERR_BAD_FILE_SIZE = -120,
};

constexpr uint32_t crc32_ieee_update(uint32_t crc, uint8_t byte) noexcept {
    crc ^= static_cast<uint32_t>(byte);
    for (int k = 0; k < 8; ++k) {
        const uint32_t mask = static_cast<uint32_t>(-static_cast<int32_t>(crc & 1u));
        crc = (crc >> 1) ^ (0xEDB88320u & mask);
    }
    return crc;
}

inline uint32_t crc32_ieee(const void* data, size_t len) noexcept {
    const auto* p = reinterpret_cast<const uint8_t*>(data);
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0u; i < len; ++i) {
        crc = crc32_ieee_update(crc, p[i]);
    }
    return crc ^ 0xFFFFFFFFu;
}

// ----------------------------------------------------------------------------
// 3. Binary Header, Zero-Anchor Descriptor Table, & Static Arena Layout
// ----------------------------------------------------------------------------

struct alignas(64) SlgbHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t bos_token_id;
    uint32_t eos_token_ids[2];
    uint32_t pad_token_id;
    uint32_t vocab_size;
    uint16_t hidden_size;
    uint16_t num_layers;
    uint16_t num_kv_shared_layers;
    uint16_t group_size;
    uint16_t num_live_linears;
    uint16_t num_dead_kv_omitted;
    float    final_logit_softcapping;
    float    rms_norm_eps;
    uint64_t total_wire_bytes;
    uint32_t flags;
    uint32_t header_crc32;
};
static_assert(sizeof(SlgbHeader) == 64u, "SlgbHeader must be 64 B");

struct alignas(16) SiliGemmaLinearDesc {
    uint64_t words_byte_offset;
    uint64_t scales_byte_offset;
    int32_t  out_dim;
    int32_t  in_dim;
    int32_t  group_size;
    uint32_t layer_idx;       // 0..34, or 0xFFFFFFFFu for global PLE projection
    uint32_t role_id;
    uint32_t flags;           // bit0: L10..14 hub steerable, bit1: L25..33 loop segment
};

struct SiliGemmaLayerDesc {
    uint32_t layer_idx;
    uint32_t is_full_attn;
    uint32_t is_kv_shared;
    uint32_t kv_source_layer;
    uint32_t head_dim;
    uint32_t intermediate_size;
    int32_t  linear_idx[9];        // Q,K,V,O,GATE,UP,DOWN,PLE_GATE,PLE_PROJ (-1 when absent)
    int32_t  norm_offsets_f32[8];  // in,post_a,pre_f,post_f,post_p,q_norm,k_norm(-1 if shared),scalar
};

constexpr uint64_t align_up_n(uint64_t n, uint64_t align) noexcept {
    return (n + (align - 1ULL)) & ~(align - 1ULL);
}

struct SiliGemmaArenaLayout {
    uint32_t t_max;
    uint32_t group_size;
    bool     with_lm_head_shadow;

    // Partition offsets & sizes inside single contiguous cudaMalloc slab
    uint64_t off_p1_wire_weights;
    uint64_t sz_p1_wire_weights;
    uint64_t off_p2_embed_bf16;
    uint64_t sz_p2_embed_bf16;
    uint64_t off_p2_lm_shadow;
    uint64_t sz_p2_lm_shadow;
    uint64_t off_p3_norms_f32;
    uint64_t sz_p3_norms_f32;
    uint64_t off_p4_loop_ctrl_bf16;
    uint64_t sz_p4_loop_ctrl_bf16;
    uint64_t off_p5_zed_kv_ring;
    uint64_t sz_p5_zed_kv_ring;
    uint64_t off_p6_ple_stage;
    uint64_t sz_p6_ple_stage;
    uint64_t off_p7_act_scratch;
    uint64_t sz_p7_act_scratch;
    uint64_t off_p8_canary_telem;
    uint64_t sz_p8_canary_telem;
    uint64_t total_arena_bytes;

    // P5 zed sub-layout: L0..14 producers only; L15..34 & K=2,3 reserve 0 B
    uint64_t kv_ring_sliding_offsets[15];
    uint64_t kv_ring_full_offsets[3];   // L4, L9, L14

    // P7 scratch sub-offsets (relative to off_p7_act_scratch)
    uint64_t sub_h_cur_f32;
    uint64_t sub_h_tmp_f32;
    uint64_t sub_h_pre24_f32;
    uint64_t sub_loop_prev_bf16;
    uint64_t sub_q_f32;
    uint64_t sub_k_f32;
    uint64_t sub_v_f32;
    uint64_t sub_ffn_gate_f32;
    uint64_t sub_ffn_up_f32;
    uint64_t sub_ple_proj_bf16;
    uint64_t sub_x_q8_i32;
    uint64_t sub_x_sc_f32;
    uint64_t sub_u4_f4;
    uint64_t sub_m_inv_tmp_f32;
    uint64_t sub_logits_f32;
    uint64_t sub_tok_in_i32;
    uint64_t sub_tok_out_i32;
    uint64_t sub_argmax_score_f32;
    uint64_t p7_used_bytes;
};

constexpr SiliGemmaArenaLayout compute_siligemma_arena_layout_v2(
    uint32_t t_max,
    uint32_t group_size,
    bool with_embed_bf16,
    bool with_lm_head_shadow
) noexcept {
    SiliGemmaArenaLayout lay{};
    lay.t_max = t_max;
    lay.group_size = group_size;
    lay.with_lm_head_shadow = with_lm_head_shadow;

    uint64_t cur = 0ULL;

    // Partition 1: 276 live A_16-BlockH4 linears
    lay.off_p1_wire_weights = cur;
    lay.sz_p1_wire_weights = (group_size == 128u) ? WIRE_BYTES_G128_4125BPW : WIRE_BYTES_G32_45BPW;
    cur = align_up_n(cur + lay.sz_p1_wire_weights, 256ULL);

    // Partition 2: Tied BF16 embed_tokens + optional 4.5 bpw lm_head/embed shadow
    lay.off_p2_embed_bf16 = cur;
    lay.sz_p2_embed_bf16 = with_embed_bf16 ? EMBED_TOKENS_BF16_BYTES : 0ULL;
    cur = align_up_n(cur + lay.sz_p2_embed_bf16, 256ULL);

    lay.off_p2_lm_shadow = cur;
    lay.sz_p2_lm_shadow = (with_lm_head_shadow && group_size == 32u) ? LM_HEAD_SHADOW_G32_BYTES : 0ULL;
    cur = align_up_n(cur + lay.sz_p2_lm_shadow, 256ULL);

    // Partition 3: FP32 norms & layer_scalars (285,987 params -> 1,144,064 B aligned)
    lay.off_p3_norms_f32 = cur;
    lay.sz_p3_norms_f32 = align_up_n(uint64_t(NORM_SCALAR_PARAMS_FP32) * sizeof(float), 256ULL);
    cur = align_up_n(cur + lay.sz_p3_norms_f32, 256ULL);

    // Partition 4: U-4 r=16 BF16 L25..33 loop controllers (5,391,360 B)
    lay.off_p4_loop_ctrl_bf16 = cur;
    lay.sz_p4_loop_ctrl_bf16 = LOOP_CONTROLLER_BF16_BYTES;
    cur = align_up_n(cur + lay.sz_p4_loop_ctrl_bf16, 256ULL);

    // Partition 5: zed Static KV Ring (4096 B aligned; L0..14 only, 0 B for L15..34 & K=2,3)
    lay.off_p5_zed_kv_ring = cur;
    uint64_t kv_off = 0ULL;
    int full_slot = 0;
    for (uint32_t l = 0u; l < GEMMA4_FIRST_SHARED_LAYER; ++l) {
        if ((l % 5u) == 4u) {
            lay.kv_ring_full_offsets[full_slot++] = kv_off;
            lay.kv_ring_sliding_offsets[l] = 0ULL;
            kv_off += uint64_t(t_max) * 2ULL * uint64_t(GEMMA4_GLOBAL_HEAD_DIM) * 2ULL;
        } else {
            lay.kv_ring_sliding_offsets[l] = kv_off;
            kv_off += uint64_t(GEMMA4_SLIDING_WINDOW) * 2ULL * uint64_t(GEMMA4_SLIDING_HEAD_DIM) * 2ULL;
        }
    }
    lay.sz_p5_zed_kv_ring = align_up_n(kv_off, 256ULL);
    cur = align_up_n(cur + lay.sz_p5_zed_kv_ring, 256ULL);

    // Partition 6: Double-Buffered Async PLE DMA Staging (2 x 16 x 17,920 B = 573,440 B)
    lay.off_p6_ple_stage = cur;
    lay.sz_p6_ple_stage = PLE_STAGE_BYTES;
    cur = align_up_n(cur + lay.sz_p6_ple_stage, 256ULL);

    // Partition 7: Activations, u[4]/x_q8, U-4 frames, & Logits (B=16 envelope)
    lay.off_p7_act_scratch = cur;
    lay.sz_p7_act_scratch = ACTIVATION_SCRATCH_BYTES;
    uint64_t s = 0ULL;
    lay.sub_h_cur_f32        = s; s += align_up_n(16ULL * 1536ULL * 4ULL, 256ULL);
    lay.sub_h_tmp_f32        = s; s += align_up_n(16ULL * 1536ULL * 4ULL, 256ULL);
    lay.sub_h_pre24_f32      = s; s += align_up_n(16ULL * 1536ULL * 4ULL, 256ULL);
    lay.sub_loop_prev_bf16   = s; s += align_up_n(9ULL * 16ULL * 1536ULL * 2ULL, 256ULL);
    lay.sub_q_f32            = s; s += align_up_n(16ULL * 4096ULL * 4ULL, 256ULL);
    lay.sub_k_f32            = s; s += align_up_n(16ULL * 512ULL * 4ULL, 256ULL);
    lay.sub_v_f32            = s; s += align_up_n(16ULL * 512ULL * 4ULL, 256ULL);
    lay.sub_ffn_gate_f32     = s; s += align_up_n(16ULL * 12288ULL * 4ULL, 256ULL);
    lay.sub_ffn_up_f32       = s; s += align_up_n(16ULL * 12288ULL * 4ULL, 256ULL);
    lay.sub_ple_proj_bf16    = s; s += align_up_n(16ULL * 8960ULL * 2ULL, 256ULL);
    lay.sub_x_q8_i32         = s; s += align_up_n(16ULL * (12288ULL / 4ULL) * 4ULL, 256ULL);
    lay.sub_x_sc_f32         = s; s += align_up_n(16ULL * (12288ULL / 32ULL) * 4ULL, 256ULL);
    lay.sub_u4_f4            = s; s += align_up_n(16ULL * sizeof(float) * 4ULL, 256ULL);
    lay.sub_m_inv_tmp_f32    = s; s += align_up_n(64ULL * sizeof(float), 256ULL);
    lay.sub_logits_f32       = s; s += align_up_n(16ULL * uint64_t(GEMMA4_VOCAB_SIZE) * 4ULL, 256ULL);
    lay.sub_tok_in_i32       = s; s += 256ULL;
    lay.sub_tok_out_i32      = s; s += 256ULL;
    lay.sub_argmax_score_f32 = s; s += 256ULL;
    lay.p7_used_bytes        = s;
    cur = align_up_n(cur + lay.sz_p7_act_scratch, 256ULL);

    // Partition 8: HoloSphereRazorCanary64 + Telemetry Slab
    lay.off_p8_canary_telem = cur;
    lay.sz_p8_canary_telem = CANARY_TELEMETRY_BYTES;
    cur += lay.sz_p8_canary_telem;

    lay.total_arena_bytes = cur;
    return lay;
}

constexpr SiliGemmaArenaLayout compute_siligemma_arena_layout(
    uint32_t t_max,
    uint32_t group_size,
    bool with_lm_head_shadow
) noexcept {
    return compute_siligemma_arena_layout_v2(t_max, group_size, true, with_lm_head_shadow);
}

// Compile-time verification against pinned arena exact byte budgets
static constexpr SiliGemmaArenaLayout kArena16K = compute_siligemma_arena_layout(16384u, 32u, false);
static constexpr SiliGemmaArenaLayout kArena64KShadow = compute_siligemma_arena_layout(65536u, 32u, true);
static constexpr SiliGemmaArenaLayout kArena128K = compute_siligemma_arena_layout(131072u, 32u, false);
static constexpr SiliGemmaArenaLayout kArena128K_FormB_G32 = compute_siligemma_arena_layout_v2(131072u, 32u, false, true);
static constexpr uint64_t WEIGHT_ECC72_BYTES = 142467072ULL; // 71,233,536 g32 uint4 groups * 2 B Hamming(72,64) ECC

static_assert(kArena16K.sz_p5_zed_kv_ring == 106954752ULL, "T=16384 KV ring bytes must equal PREREG");
static_assert(kArena64KShadow.sz_p5_zed_kv_ring == 408944640ULL, "T=65536 KV ring bytes must equal PREREG");
static_assert(kArena128K.sz_p5_zed_kv_ring == 811597824ULL, "T=131072 KV ring bytes must equal PREREG");
static_assert(kArena16K.p7_used_bytes <= kArena16K.sz_p7_act_scratch, "P7 workspace must fit in 20,217,856 B");
static_assert(kArena16K.total_arena_bytes == 1995364608ULL, "16K arena must match PREREG exact byte count");
static_assert(kArena64KShadow.total_arena_bytes == 2523846912ULL, "64K+shadow arena must match PREREG exact byte count");
static_assert(kArena128K.total_arena_bytes == 2700007680ULL, "128K BF16-embed arena must match exact byte count");
static_assert(kArena128K_FormB_G32.total_arena_bytes == 2121193728ULL, "128K Form-B 4.5bpw arena must equal 2022.93 MiB");
static_assert(kArena128K_FormB_G32.total_arena_bytes + WEIGHT_ECC72_BYTES == 2263660800ULL, "128K Form-B + Hamming(72,64) ECC <= 2457.6 MiB");

// ----------------------------------------------------------------------------
// 4. Zero-Anchor Descriptor Builder & Fail-Closed Validation
// ----------------------------------------------------------------------------

inline uint64_t linear_wire_words_bytes(int32_t out_dim, int32_t in_dim) noexcept {
    // 16 nibbles per uint64_t (8 B / 16 weights) regardless of group_size
    return uint64_t(out_dim) * uint64_t(in_dim / 16) * sizeof(uint64_t);
}

inline uint64_t linear_wire_scales_bytes(int32_t out_dim, int32_t in_dim, int32_t group_size) noexcept {
    return uint64_t(out_dim) * uint64_t(in_dim / group_size) * sizeof(uint16_t);
}

inline uint32_t compute_slgb_header_crc32(const SlgbHeader& hdr_in) noexcept {
    SlgbHeader hdr = hdr_in;
    hdr.header_crc32 = 0u;
    return crc32_ieee(&hdr, sizeof(hdr));
}

inline uint64_t expected_slgb_file_bytes(const SlgbHeader& hdr) noexcept {
    const uint64_t hdr_bytes = sizeof(SlgbHeader)
        + static_cast<uint64_t>(GEMMA4_NUM_LAYERS) * sizeof(SiliGemmaLayerDesc)
        + static_cast<uint64_t>(LIVE_LINEAR_COUNT) * sizeof(SiliGemmaLinearDesc);
    uint64_t off = align_up_n(hdr_bytes, 256ULL);
    off = align_up_n(off + hdr.total_wire_bytes, 256ULL);
    off += EMBED_TOKENS_BF16_BYTES;
    if (hdr.flags & 1u) {
        off = align_up_n(off, 256ULL);
        off += LM_HEAD_SHADOW_G32_BYTES;
    }
    off = align_up_n(off, 256ULL);
    off += static_cast<uint64_t>(NORM_SCALAR_PARAMS_FP32) * sizeof(float);
    if (hdr.flags & 2u) {
        off = align_up_n(off, 256ULL);
        off += LOOP_CONTROLLER_BF16_BYTES;
    }
    return off;
}

inline ValidationError build_gemma4_descriptor_table(
    uint32_t group_size,
    SlgbHeader& hdr,
    std::array<SiliGemmaLayerDesc, GEMMA4_NUM_LAYERS>& layers,
    std::vector<SiliGemmaLinearDesc>& linears,
    uint32_t flags = 0u
) {
    if (group_size != 32u && group_size != 128u) {
        return ValidationError::ERR_BAD_GROUP_SIZE;
    }
    if (flags > 3u || (group_size == 128u && (flags & 1u) != 0u)) {
        return ValidationError::ERR_BAD_TOPOLOGY;
    }

    linears.clear();
    linears.reserve(LIVE_LINEAR_COUNT);

    uint64_t total_params = 0ULL;
    uint64_t total_words_bytes = 0ULL;
    uint64_t total_scales_bytes = 0ULL;
    int32_t norm_cursor = 0;

    auto push_linear = [&](uint32_t l_idx, LinearRole role, int32_t m, int32_t k, uint32_t l_flags) -> int32_t {
        const int32_t idx = static_cast<int32_t>(linears.size());
        SiliGemmaLinearDesc d{};
        d.words_byte_offset = total_words_bytes;
        d.scales_byte_offset = total_scales_bytes;
        d.out_dim = m;
        d.in_dim = k;
        d.group_size = static_cast<int32_t>(group_size);
        d.layer_idx = l_idx;
        d.role_id = static_cast<uint32_t>(role);
        d.flags = l_flags;
        total_words_bytes += linear_wire_words_bytes(m, k);
        total_scales_bytes += linear_wire_scales_bytes(m, k, static_cast<int32_t>(group_size));
        total_params += uint64_t(m) * uint64_t(k);
        linears.push_back(d);
        return idx;
    };

    for (uint32_t l = 0u; l < GEMMA4_NUM_LAYERS; ++l) {
        SiliGemmaLayerDesc& ly = layers[l];
        ly.layer_idx = l;
        ly.is_full_attn = ((l % 5u) == 4u) ? 1u : 0u;
        ly.is_kv_shared = (l >= GEMMA4_FIRST_SHARED_LAYER) ? 1u : 0u;
        ly.kv_source_layer = ly.is_kv_shared ? (ly.is_full_attn ? GEMMA4_KV_STORE_FULL : GEMMA4_KV_STORE_SLIDING) : l;
        ly.head_dim = ly.is_full_attn ? GEMMA4_GLOBAL_HEAD_DIM : GEMMA4_SLIDING_HEAD_DIM;
        ly.intermediate_size = ly.is_kv_shared ? GEMMA4_INTERMEDIATE_HI : GEMMA4_INTERMEDIATE_LO;
        for (int i = 0; i < 9; ++i) ly.linear_idx[i] = -1;
        for (int i = 0; i < 8; ++i) ly.norm_offsets_f32[i] = -1;

        uint32_t l_flags = 0u;
        if (l >= HUB_STEER_START_LAYER && l <= HUB_STEER_END_LAYER) l_flags |= 1u;
        if (l >= LOOP_START_LAYER && l <= LOOP_END_LAYER) l_flags |= 2u;

        const int32_t H = static_cast<int32_t>(GEMMA4_HIDDEN_SIZE);
        const int32_t Q_DIM = static_cast<int32_t>(GEMMA4_NUM_ATTN_HEADS * ly.head_dim);
        const int32_t KV_DIM = static_cast<int32_t>(GEMMA4_NUM_KV_HEADS * ly.head_dim);
        const int32_t FF = static_cast<int32_t>(ly.intermediate_size);
        const int32_t PLE = static_cast<int32_t>(GEMMA4_PLE_DIM);

        ly.linear_idx[0] = push_linear(l, LinearRole::Q_PROJ, Q_DIM, H, l_flags);
        if (!ly.is_kv_shared) {
            ly.linear_idx[1] = push_linear(l, LinearRole::K_PROJ, KV_DIM, H, l_flags);
            ly.linear_idx[2] = push_linear(l, LinearRole::V_PROJ, KV_DIM, H, l_flags);
        }
        // L15..34 k_proj & v_proj stay -1 (physically absent from wire format!)
        ly.linear_idx[3] = push_linear(l, LinearRole::O_PROJ, H, Q_DIM, l_flags);
        ly.linear_idx[4] = push_linear(l, LinearRole::GATE_PROJ, FF, H, l_flags);
        ly.linear_idx[5] = push_linear(l, LinearRole::UP_PROJ, FF, H, l_flags);
        ly.linear_idx[6] = push_linear(l, LinearRole::DOWN_PROJ, H, FF, l_flags);
        ly.linear_idx[7] = push_linear(l, LinearRole::PLE_GATE, PLE, H, l_flags);
        ly.linear_idx[8] = push_linear(l, LinearRole::PLE_PROJ, H, PLE, l_flags);

        // Norm offsets: 5*1536 + q_norm + optional k_norm + scalar
        for (int n = 0; n < 5; ++n) {
            ly.norm_offsets_f32[n] = norm_cursor;
            norm_cursor += H;
        }
        ly.norm_offsets_f32[5] = norm_cursor;
        norm_cursor += static_cast<int32_t>(ly.head_dim);
        if (!ly.is_kv_shared) {
            ly.norm_offsets_f32[6] = norm_cursor;
            norm_cursor += static_cast<int32_t>(ly.head_dim);
        }
        ly.norm_offsets_f32[7] = norm_cursor;
        norm_cursor += 1;
    }

    // 276th live linear: global per_layer_model_projection [35*256=8960, 1536]
    push_linear(0xFFFFFFFFu, LinearRole::GLOBAL_PLE_MODEL_PROJ,
                static_cast<int32_t>(GEMMA4_NUM_LAYERS * GEMMA4_PLE_DIM),
                static_cast<int32_t>(GEMMA4_HIDDEN_SIZE), 0u);
    norm_cursor += static_cast<int32_t>(GEMMA4_HIDDEN_SIZE); // final model.norm
    norm_cursor += static_cast<int32_t>(GEMMA4_PLE_DIM);     // per_layer_projection_norm

    // Convert relative scales offset to absolute byte offsets after contiguous words slab
    for (auto& d : linears) {
        d.scales_byte_offset += total_words_bytes;
    }

    if (linears.size() != LIVE_LINEAR_COUNT || total_params != LIVE_LINEAR_PARAMS) {
        return ValidationError::ERR_BAD_LINEAR_COUNT;
    }
    if (static_cast<uint32_t>(norm_cursor) != NORM_SCALAR_PARAMS_FP32) {
        return ValidationError::ERR_BAD_TOPOLOGY;
    }

    const uint64_t wire_bytes = total_words_bytes + total_scales_bytes;
    const uint64_t expected_wire = (group_size == 32u) ? WIRE_BYTES_G32_45BPW : WIRE_BYTES_G128_4125BPW;
    if (wire_bytes != expected_wire) {
        return ValidationError::ERR_BAD_WIRE_BYTES;
    }

    std::memset(&hdr, 0, sizeof(hdr));
    hdr.magic = SLGB_MAGIC;
    hdr.version = SLGB_VERSION;
    hdr.bos_token_id = GEMMA4_BOS_TOKEN_ID;
    hdr.eos_token_ids[0] = GEMMA4_EOS_TOKEN_ID_0;
    hdr.eos_token_ids[1] = GEMMA4_EOS_TOKEN_ID_1;
    hdr.pad_token_id = GEMMA4_PAD_TOKEN_ID;
    hdr.vocab_size = GEMMA4_VOCAB_SIZE;
    hdr.hidden_size = static_cast<uint16_t>(GEMMA4_HIDDEN_SIZE);
    hdr.num_layers = static_cast<uint16_t>(GEMMA4_NUM_LAYERS);
    hdr.num_kv_shared_layers = static_cast<uint16_t>(GEMMA4_NUM_KV_SHARED);
    hdr.group_size = static_cast<uint16_t>(group_size);
    hdr.num_live_linears = static_cast<uint16_t>(LIVE_LINEAR_COUNT);
    hdr.num_dead_kv_omitted = static_cast<uint16_t>(DEAD_KV_TENSORS_OMITTED);
    hdr.final_logit_softcapping = GEMMA4_FINAL_SOFTCAP;
    hdr.rms_norm_eps = GEMMA4_RMS_NORM_EPS;
    hdr.total_wire_bytes = wire_bytes;
    hdr.flags = flags;
    hdr.header_crc32 = compute_slgb_header_crc32(hdr);
    return ValidationError::OK;
}

inline ValidationError validate_runtime_contract(
    const SlgbHeader& hdr,
    const std::array<SiliGemmaLayerDesc, GEMMA4_NUM_LAYERS>& layers,
    const std::vector<SiliGemmaLinearDesc>& linears,
    const uint32_t* tokens,
    size_t n_tokens,
    bool require_crc32 = false
) noexcept {
    if (hdr.magic != SLGB_MAGIC) return ValidationError::ERR_BAD_MAGIC;
    if (hdr.version != SLGB_VERSION) return ValidationError::ERR_BAD_VERSION;
    if (hdr.bos_token_id != GEMMA4_BOS_TOKEN_ID) return ValidationError::ERR_BOS_NOT_2;
    if (tokens == nullptr || n_tokens == 0u) return ValidationError::ERR_EMPTY_TOKENS;
    if (tokens[0] != GEMMA4_BOS_TOKEN_ID) return ValidationError::ERR_BOS_NOT_2;
    for (size_t i = 0u; i < n_tokens; ++i) {
        if (tokens[i] >= hdr.vocab_size) return ValidationError::ERR_BAD_TOKEN_ID;
    }
    if (hdr.hidden_size != GEMMA4_HIDDEN_SIZE || hdr.num_layers != GEMMA4_NUM_LAYERS ||
        hdr.num_kv_shared_layers != GEMMA4_NUM_KV_SHARED || hdr.vocab_size != GEMMA4_VOCAB_SIZE ||
        hdr.eos_token_ids[0] != GEMMA4_EOS_TOKEN_ID_0 || hdr.eos_token_ids[1] != GEMMA4_EOS_TOKEN_ID_1 ||
        hdr.pad_token_id != GEMMA4_PAD_TOKEN_ID || hdr.final_logit_softcapping != GEMMA4_FINAL_SOFTCAP ||
        hdr.rms_norm_eps != GEMMA4_RMS_NORM_EPS || hdr.flags > 3u) {
        return ValidationError::ERR_BAD_TOPOLOGY;
    }
    if (require_crc32 && hdr.header_crc32 == 0u) {
        return ValidationError::ERR_BAD_CRC32;
    }
    if (hdr.header_crc32 != 0u && hdr.header_crc32 != compute_slgb_header_crc32(hdr)) {
        return ValidationError::ERR_BAD_CRC32;
    }
    if (hdr.group_size != 32u && hdr.group_size != 128u) return ValidationError::ERR_BAD_GROUP_SIZE;
    if (hdr.group_size == 128u && (hdr.flags & 1u) != 0u) return ValidationError::ERR_BAD_TOPOLOGY;
    if (hdr.num_live_linears != LIVE_LINEAR_COUNT || linears.size() != LIVE_LINEAR_COUNT ||
        hdr.num_dead_kv_omitted != DEAD_KV_TENSORS_OMITTED) {
        return ValidationError::ERR_BAD_LINEAR_COUNT;
    }
    const uint64_t expected_wire = (hdr.group_size == 32u) ? WIRE_BYTES_G32_45BPW : WIRE_BYTES_G128_4125BPW;
    if (hdr.total_wire_bytes != expected_wire) return ValidationError::ERR_BAD_WIRE_BYTES;

    std::array<uint8_t, LIVE_LINEAR_COUNT> linear_seen{};
    int32_t expected_norm_cursor = 0;
    for (uint32_t l = 0u; l < GEMMA4_NUM_LAYERS; ++l) {
        const auto& ly = layers[l];
        if (ly.layer_idx != l) return ValidationError::ERR_BAD_TOPOLOGY;
        const bool expected_full = ((l % 5u) == 4u);
        if ((ly.is_full_attn != 0u) != expected_full) return ValidationError::ERR_BAD_TOPOLOGY;
        const bool expected_shared = (l >= GEMMA4_FIRST_SHARED_LAYER);
        if ((ly.is_kv_shared != 0u) != expected_shared) return ValidationError::ERR_BAD_TOPOLOGY;
        const uint32_t exp_hd = expected_full ? GEMMA4_GLOBAL_HEAD_DIM : GEMMA4_SLIDING_HEAD_DIM;
        const uint32_t exp_ff = expected_shared ? GEMMA4_INTERMEDIATE_HI : GEMMA4_INTERMEDIATE_LO;
        if (ly.head_dim != exp_hd || ly.intermediate_size != exp_ff) return ValidationError::ERR_BAD_DIMS;
        if (expected_shared) {
            if (ly.linear_idx[1] >= 0 || ly.linear_idx[2] >= 0 || ly.norm_offsets_f32[6] >= 0) {
                return ValidationError::ERR_DEAD_KV_PRESENT;
            }
            const uint32_t exp_src = expected_full ? GEMMA4_KV_STORE_FULL : GEMMA4_KV_STORE_SLIDING;
            if (ly.kv_source_layer != exp_src) return ValidationError::ERR_BAD_KV_SOURCE;
        } else {
            if (ly.linear_idx[1] < 0 || ly.linear_idx[2] < 0 || ly.norm_offsets_f32[6] < 0) {
                return ValidationError::ERR_MISSING_STORE_KV;
            }
            if (ly.kv_source_layer != l) return ValidationError::ERR_BAD_KV_SOURCE;
        }
        for (int n = 0; n < 8; ++n) {
            if (expected_shared && n == 6) continue;
            const int32_t noff = ly.norm_offsets_f32[n];
            const uint32_t nspan = (n < 5) ? GEMMA4_HIDDEN_SIZE : ((n < 7) ? exp_hd : 1u);
            if (noff != expected_norm_cursor ||
                static_cast<uint64_t>(noff) + static_cast<uint64_t>(nspan) > NORM_SCALAR_PARAMS_FP32) {
                return ValidationError::ERR_BAD_DIMS;
            }
            expected_norm_cursor += static_cast<int32_t>(nspan);
        }
        const int32_t H = static_cast<int32_t>(GEMMA4_HIDDEN_SIZE);
        const int32_t Q_DIM = static_cast<int32_t>(GEMMA4_NUM_ATTN_HEADS * exp_hd);
        const int32_t KV_DIM = static_cast<int32_t>(GEMMA4_NUM_KV_HEADS * exp_hd);
        const int32_t FF = static_cast<int32_t>(exp_ff);
        const int32_t PLE = static_cast<int32_t>(GEMMA4_PLE_DIM);
        const int32_t exp_out[9] = {Q_DIM, KV_DIM, KV_DIM, H, FF, FF, H, PLE, H};
        const int32_t exp_in[9] = {H, H, H, Q_DIM, H, H, FF, H, PLE};
        for (int r = 0; r < 9; ++r) {
            if (expected_shared && (r == 1 || r == 2)) continue;
            const int32_t idx = ly.linear_idx[r];
            if (idx < 0 || static_cast<size_t>(idx) >= LIVE_LINEAR_COUNT) {
                return ValidationError::ERR_BAD_LINEAR_COUNT;
            }
            if (linear_seen[static_cast<size_t>(idx)] != 0u) {
                return ValidationError::ERR_BAD_TOPOLOGY;
            }
            linear_seen[static_cast<size_t>(idx)] = 1u;
            const auto& ld = linears[static_cast<size_t>(idx)];
            if (ld.layer_idx != l || ld.role_id != static_cast<uint32_t>(r)) {
                return ValidationError::ERR_BAD_TOPOLOGY;
            }
            if (ld.out_dim != exp_out[r] || ld.in_dim != exp_in[r]) {
                return ValidationError::ERR_BAD_DIMS;
            }
        }
    }
    size_t global_ple_cnt = 0u;
    std::array<std::pair<uint64_t, uint64_t>, LIVE_LINEAR_COUNT * 2u> wire_spans{};
    for (size_t i = 0u; i < linears.size(); ++i) {
        const auto& d = linears[i];
        if (d.in_dim <= 0 || d.out_dim <= 0 || (d.in_dim % 128) != 0 || (d.out_dim % 16) != 0 ||
            d.group_size != static_cast<int32_t>(hdr.group_size)) {
            return ValidationError::ERR_BAD_DIMS;
        }
        const uint64_t wb = linear_wire_words_bytes(d.out_dim, d.in_dim);
        const uint64_t sb = linear_wire_scales_bytes(d.out_dim, d.in_dim, d.group_size);
        if (wb == 0ULL || sb == 0ULL ||
            d.words_byte_offset > hdr.total_wire_bytes || wb > (hdr.total_wire_bytes - d.words_byte_offset) ||
            d.scales_byte_offset > hdr.total_wire_bytes || sb > (hdr.total_wire_bytes - d.scales_byte_offset) ||
            d.scales_byte_offset < (d.words_byte_offset + wb)) {
            return ValidationError::ERR_BAD_WIRE_BYTES;
        }
        wire_spans[2u * i] = {d.words_byte_offset, d.words_byte_offset + wb};
        wire_spans[2u * i + 1u] = {d.scales_byte_offset, d.scales_byte_offset + sb};
        if (linear_seen[i] == 0u) {
            if (d.layer_idx != 0xFFFFFFFFu ||
                d.role_id != static_cast<uint32_t>(LinearRole::GLOBAL_PLE_MODEL_PROJ) ||
                d.out_dim != static_cast<int32_t>(GEMMA4_NUM_LAYERS * GEMMA4_PLE_DIM) ||
                d.in_dim != static_cast<int32_t>(GEMMA4_HIDDEN_SIZE)) {
                return ValidationError::ERR_BAD_TOPOLOGY;
            }
            ++global_ple_cnt;
        }
    }
    if (global_ple_cnt != 1u) return ValidationError::ERR_BAD_TOPOLOGY;
    std::sort(wire_spans.begin(), wire_spans.end());
    for (size_t i = 1u; i < wire_spans.size(); ++i) {
        if (wire_spans[i].first < wire_spans[i - 1u].second) {
            return ValidationError::ERR_BAD_WIRE_BYTES;
        }
    }
    return ValidationError::OK;
}

inline ValidationError validate_slgb_file_layout(
    const SlgbHeader& hdr,
    const std::array<SiliGemmaLayerDesc, GEMMA4_NUM_LAYERS>& layers,
    const std::vector<SiliGemmaLinearDesc>& linears,
    uint64_t actual_file_size,
    bool require_crc32 = true
) {
    const uint32_t dummy_tok[1] = {GEMMA4_BOS_TOKEN_ID};
    const ValidationError base_err = validate_runtime_contract(hdr, layers, linears, dummy_tok, 1u, require_crc32);
    if (base_err != ValidationError::OK) return base_err;
    if (require_crc32 && hdr.header_crc32 == 0u) return ValidationError::ERR_BAD_CRC32;
    if (hdr.header_crc32 != 0u && hdr.header_crc32 != compute_slgb_header_crc32(hdr)) {
        return ValidationError::ERR_BAD_CRC32;
    }
    if (actual_file_size != expected_slgb_file_bytes(hdr)) return ValidationError::ERR_BAD_FILE_SIZE;

    SlgbHeader exp_hdr{};
    std::array<SiliGemmaLayerDesc, GEMMA4_NUM_LAYERS> exp_layers{};
    std::vector<SiliGemmaLinearDesc> exp_linears;
    const ValidationError build_err = build_gemma4_descriptor_table(
        static_cast<uint32_t>(hdr.group_size), exp_hdr, exp_layers, exp_linears, hdr.flags
    );
    if (build_err != ValidationError::OK) return build_err;
    if (!require_crc32 && hdr.header_crc32 == 0u) {
        exp_hdr.header_crc32 = 0u;
    }
    if (std::memcmp(&hdr, &exp_hdr, sizeof(SlgbHeader)) != 0) return ValidationError::ERR_BAD_TOPOLOGY;
    if (std::memcmp(layers.data(), exp_layers.data(), sizeof(exp_layers)) != 0) return ValidationError::ERR_BAD_TOPOLOGY;
    if (linears.size() != exp_linears.size() ||
        std::memcmp(linears.data(), exp_linears.data(), exp_linears.size() * sizeof(SiliGemmaLinearDesc)) != 0) {
        return ValidationError::ERR_BAD_WIRE_BYTES;
    }
    return ValidationError::OK;
}

// ----------------------------------------------------------------------------
// 5. Pure-CPU C++20 Reference Primitives (0-ULP Trees, SECDED, IRIS, Riccati)
// ----------------------------------------------------------------------------

inline size_t next_power_of_two(size_t n) noexcept {
    if (n <= 1u) return 1u;
    size_t p = 1u;
    while (p < n) p <<= 1u;
    return p;
}

// 0-ULP Fixed-Shape 4-Warp XOR Butterfly + Sum Reduction (matches tree_reduce_128_sm86 bit-for-bit)
inline float tree_reduce_128_cpu(std::array<float, 128>& tile) noexcept {
    float warps[4];
    for (int w = 0; w < 4; ++w) {
        float lane[32];
        for (int i = 0; i < 32; ++i) lane[i] = tile[static_cast<size_t>(w * 32 + i)];
        for (int stride = 1; stride <= 16; stride <<= 1) {
            float nxt[32];
            for (int i = 0; i < 32; ++i) nxt[i] = lane[i] + lane[i ^ stride];
            for (int i = 0; i < 32; ++i) lane[i] = nxt[i];
        }
        warps[w] = lane[0];
    }
    tile[0] = (warps[0] + warps[1]) + (warps[2] + warps[3]);
    return tile[0];
}

// Block-128 hierarchical canonical tree matching CUDA canonical_sum_sq_d128 & tree_reduce_128_sm86 (0-ULP)
// for all Gemma-4 hidden widths D <= 12288 (CUDA kernel smem_blk[96]); recurses on CPU for larger arrays.
inline float canonical_tree_sum_block128_f32(const float* data, size_t n) {
    if (n == 0u || data == nullptr) return 0.0f;
    const size_t n_blocks = (n + 127u) / 128u;
    if (n_blocks <= 128u) {
        std::array<float, 128> outer{};
        outer.fill(0.0f);
        std::array<float, 128> tile{};
        for (size_t b = 0u; b < n_blocks; ++b) {
            tile.fill(0.0f);
            const size_t base = b * 128u;
            const size_t lim = (base + 128u <= n) ? 128u : (n - base);
            for (size_t t = 0u; t < lim; ++t) tile[t] = data[base + t];
            outer[b] = tree_reduce_128_cpu(tile);
        }
        return tree_reduce_128_cpu(outer);
    }
    std::vector<float> outer_vec(n_blocks, 0.0f);
    std::array<float, 128> tile{};
    for (size_t b = 0u; b < n_blocks; ++b) {
        tile.fill(0.0f);
        const size_t base = b * 128u;
        const size_t lim = (base + 128u <= n) ? 128u : (n - base);
        for (size_t t = 0u; t < lim; ++t) tile[t] = data[base + t];
        outer_vec[b] = tree_reduce_128_cpu(tile);
    }
    return canonical_tree_sum_block128_f32(outer_vec.data(), n_blocks);
}

inline float canonical_tree_sum_f32(const float* data, size_t n) {
    return canonical_tree_sum_block128_f32(data, n);
}

inline void canonical_tree_rmsnorm_f32(
    const float* x,
    const float* gamma,
    float* out,
    size_t d_model,
    float eps = GEMMA4_RMS_NORM_EPS
) {
    if (d_model == 0u) return;
    std::vector<float> sq(d_model, 0.0f);
    for (size_t i = 0u; i < d_model; ++i) sq[i] = x[i] * x[i];
    const float sum_sq = canonical_tree_sum_block128_f32(sq.data(), d_model);
    const float inv_rms = 1.0f / std::sqrt(sum_sq / static_cast<float>(d_model) + eps);
    for (size_t i = 0u; i < d_model; ++i) {
        out[i] = (x[i] * inv_rms) * (gamma != nullptr ? gamma[i] : 1.0f);
    }
}

inline void h4_apply_4_f32(const float in[4], float out[4]) noexcept {
    const float s01 = in[0] + in[1];
    const float d01 = in[0] - in[1];
    const float s23 = in[2] + in[3];
    const float d23 = in[2] - in[3];
    out[0] = 0.5f * (s01 + s23);
    out[1] = 0.5f * (d01 + d23);
    out[2] = 0.5f * (s01 - s23);
    out[3] = 0.5f * (d01 - d23);
}

inline uint32_t a16_encode_data11_cpu(uint32_t data11) noexcept {
    static constexpr int kDataPos[11] = {3, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15};
    static constexpr uint32_t kMasks[4] = {0xAAAAu, 0xCCCCu, 0xF0F0u, 0xFF00u};
    static constexpr uint32_t kPbits[4] = {1u, 2u, 4u, 8u};
    uint32_t odd16 = 0u;
    for (int i = 0; i < 11; ++i) {
        if ((data11 >> i) & 1u) odd16 |= (1u << kDataPos[i]);
    }
    for (int p = 0; p < 4; ++p) {
        if ((__builtin_popcount(odd16 & kMasks[p]) & 1) != 0) odd16 |= (1u << kPbits[p]);
    }
    if ((__builtin_popcount(odd16) & 1) != 0) odd16 |= 1u;
    return odd16;
}

inline uint32_t a16_secded_syndrome_cpu(uint64_t w64) noexcept {
    const uint32_t w0 = static_cast<uint32_t>(w64);
    const uint32_t w1 = static_cast<uint32_t>(w64 >> 32);
    // Exact match to GPU 1-LOP3 (0x28: (a ^ b) & c) + 5-POPC
    const uint32_t px = (w0 ^ w1) & 0x11111111u;
    const uint32_t p0 = static_cast<uint32_t>(__builtin_popcount(px)) & 1u;
    const uint32_t s0 = static_cast<uint32_t>(__builtin_popcount(px & 0x10101010u)) & 1u;
    const uint32_t s1 = static_cast<uint32_t>(__builtin_popcount(px & 0x11001100u)) & 1u;
    const uint32_t s2 = static_cast<uint32_t>(__builtin_popcount(px & 0x11110000u)) & 1u;
    const uint32_t s3 = static_cast<uint32_t>(__builtin_popcount(w1 & 0x11111111u)) & 1u;
    return p0 | (s0 << 1) | (s1 << 2) | (s2 << 3) | (s3 << 4);
}

inline uint32_t iris_mix_word_cpu(uint32_t state, uint32_t word) noexcept {
    uint32_t x = state ^ (word + IRIS_WEYL_MIX + (state << 6) + (state >> 2));
    x ^= (x >> 16);
    x *= 0x85EBCA6Bu;
    x ^= (x >> 13);
    x *= 0xC2B2AE35u;
    x ^= (x >> 16);
    return x;
}

inline uint32_t float_bits_u32(float v) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

inline float gelu_pytorch_tanh_cpu(float g) noexcept {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCoeff = 0.044715f;
    const float inner = kSqrt2OverPi * (g + kCoeff * g * g * g);
    return 0.5f * g * (1.0f + std::tanh(inner));
}

// Pure-CPU C++20 reference for fused Sandwich-RMSNorm + Block-H4 + A_16 GEMV (g=32 or g=128)
inline void sandwich_h4_a16_gemv_ref(
    const float* x_in,
    const float* rms_gamma,
    const uint64_t* w_packed_u64,
    const float* w_scales_f32,
    float* y_out,
    int out_dim,
    int in_dim,
    int group_size,
    float eps = GEMMA4_RMS_NORM_EPS
) {
    std::vector<float> x_norm(static_cast<size_t>(in_dim), 0.0f);
    canonical_tree_rmsnorm_f32(x_in, rms_gamma, x_norm.data(), static_cast<size_t>(in_dim), eps);
    std::vector<float> x_rot(static_cast<size_t>(in_dim), 0.0f);
    for (int i = 0; i < in_dim; i += 4) {
        h4_apply_4_f32(&x_norm[static_cast<size_t>(i)], &x_rot[static_cast<size_t>(i)]);
    }
    const int n_blk16 = in_dim / 16;
    const int n_grp_w = in_dim / group_size;
    const int blk_per_grp = group_size / 16;
    for (int row = 0; row < out_dim; ++row) {
        std::array<float, 128> acc_lanes{};
        acc_lanes.fill(0.0f);
        const uint64_t* r_u64 = w_packed_u64 + static_cast<size_t>(row) * static_cast<size_t>(n_blk16);
        const float* r_sc = w_scales_f32 + static_cast<size_t>(row) * static_cast<size_t>(n_grp_w);
        for (int blk = 0; blk < n_blk16; ++blk) {
            const uint64_t w64 = r_u64[blk];
            const float sc = r_sc[blk / blk_per_grp];
            float dot16 = 0.0f;
            for (int j = 0; j < 16; ++j) {
                const int32_t nib = static_cast<int32_t>((w64 >> (4 * j)) & 0xFu);
                const int32_t w_i = (nib << 28) >> 28;
                dot16 += static_cast<float>(w_i) * x_rot[static_cast<size_t>(blk * 16 + j)];
            }
            acc_lanes[static_cast<size_t>(blk & 127)] += dot16 * sc;
        }
        y_out[row] = tree_reduce_128_cpu(acc_lanes);
    }
}

inline ValidationError evaluate_riccati_loop_guard(
    const float* prev_exit,
    const float* cur_exit,
    const float* prev_delta,
    size_t dim,
    uint32_t pass_idx,
    double& out_rho_hat,
    float& out_step_ratio,
    float& out_cos
) {
    if (pass_idx < 1u || pass_idx > MAX_LOOP_PASSES) return ValidationError::ERR_LOOP_K_INVALID;
    if (prev_exit == nullptr || cur_exit == nullptr || dim == 0u) return ValidationError::ERR_BAD_DIMS;
    if (pass_idx >= 3u && prev_delta == nullptr) return ValidationError::ERR_BAD_DIMS;

    std::vector<float> sq_prev(dim, 0.0f), sq_cur(dim, 0.0f), sq_diff(dim, 0.0f), dot_pc(dim, 0.0f);
    std::vector<float> sq_pdelta(dim, 0.0f);
    for (size_t i = 0u; i < dim; ++i) {
        const float a = prev_exit[i];
        const float b = cur_exit[i];
        const float d = b - a;
        sq_prev[i] = a * a;
        sq_cur[i] = b * b;
        sq_diff[i] = d * d;
        dot_pc[i] = a * b;
        if (prev_delta != nullptr) sq_pdelta[i] = prev_delta[i] * prev_delta[i];
    }
    const float n_prev = std::sqrt(canonical_tree_sum_block128_f32(sq_prev.data(), dim));
    const float n_cur = std::sqrt(canonical_tree_sum_block128_f32(sq_cur.data(), dim));
    const float n_diff = std::sqrt(canonical_tree_sum_block128_f32(sq_diff.data(), dim));
    const float dot_val = canonical_tree_sum_block128_f32(dot_pc.data(), dim);

    out_step_ratio = n_diff / (n_prev + 1.0e-6f);
    if (n_prev > 0.0f && n_cur > 0.0f) {
        const double denom = static_cast<double>(n_prev) * static_cast<double>(n_cur);
        double raw_cos = static_cast<double>(dot_val) / denom;
        if (raw_cos > 1.0) raw_cos = 1.0;
        if (raw_cos < -1.0) raw_cos = -1.0;
        out_cos = static_cast<float>(raw_cos);
    } else if (n_prev == 0.0f && n_cur == 0.0f) {
        out_cos = 1.0f;
    } else {
        out_cos = 0.0f;
    }

    out_rho_hat = 0.0;
    if (prev_delta != nullptr) {
        const float n_pd = std::sqrt(canonical_tree_sum_block128_f32(sq_pdelta.data(), dim));
        if (n_pd > 1.0e-12f) {
            out_rho_hat = static_cast<double>(n_diff) / static_cast<double>(n_pd);
        } else if (n_diff <= 1.0e-12f) {
            out_rho_hat = 0.0;
        } else {
            out_rho_hat = (0.0 / 0.0);
        }
        if (!std::isfinite(out_rho_hat) || out_rho_hat >= RICCATI_RHO_LIMIT) {
            return ValidationError::ERR_RICCATI_RHO_GE_LIMIT;
        }
    }

    if (!std::isfinite(out_cos) || !std::isfinite(out_step_ratio) ||
        out_step_ratio >= S164_STEP_RATIO_LIMIT || out_cos < LOOP_EXIT_COS_MIN) {
        return ValidationError::ERR_S164_STEP_DIVERGENCE;
    }
    return ValidationError::OK;
}

inline uint8_t secded72_encode_cpu(uint64_t w64) noexcept {
    const uint32_t w0 = static_cast<uint32_t>(w64);
    const uint32_t w1 = static_cast<uint32_t>(w64 >> 32);
    static constexpr uint32_t kLo[7] = {
        0x56aaad5bu, 0x9b33366du, 0xe3c3c78eu, 0x03fc07f0u, 0x03fff800u, 0xfc000000u, 0x00000000u
    };
    static constexpr uint32_t kHi[7] = {
        0xab555555u, 0xcd999999u, 0xf1e1e1e1u, 0x01fe01feu, 0x01fffe00u, 0x01ffffffu, 0xfe000000u
    };
    uint32_t p7 = 0u;
    for (int k = 0; k < 7; ++k) {
        const uint32_t pk = static_cast<uint32_t>(__builtin_popcount(w0 & kLo[k]) + __builtin_popcount(w1 & kHi[k])) & 1u;
        p7 |= (pk << k);
    }
    const uint32_t pall = static_cast<uint32_t>(__builtin_popcount(w0) + __builtin_popcount(w1) + __builtin_popcount(p7)) & 1u;
    return static_cast<uint8_t>(p7 | (pall << 7));
}

// Returns 0=clean, 1=SEC healed in-place, 2=DED uncorrectable
inline int secded72_decode_heal_cpu(uint64_t& w64, uint8_t ecc8) noexcept {
    const uint32_t w0 = static_cast<uint32_t>(w64);
    const uint32_t w1 = static_cast<uint32_t>(w64 >> 32);
    static constexpr uint32_t kLo[7] = {
        0x56aaad5bu, 0x9b33366du, 0xe3c3c78eu, 0x03fc07f0u, 0x03fff800u, 0xfc000000u, 0x00000000u
    };
    static constexpr uint32_t kHi[7] = {
        0xab555555u, 0xcd999999u, 0xf1e1e1e1u, 0x01fe01feu, 0x01fffe00u, 0x01ffffffu, 0xfe000000u
    };
    uint32_t syn = static_cast<uint32_t>(ecc8 & 0x7Fu);
    for (int k = 0; k < 7; ++k) {
        const uint32_t pk = static_cast<uint32_t>(__builtin_popcount(w0 & kLo[k]) + __builtin_popcount(w1 & kHi[k])) & 1u;
        syn ^= (pk << k);
    }
    const uint32_t perr = static_cast<uint32_t>(__builtin_popcount(w0) + __builtin_popcount(w1) + __builtin_popcount(ecc8)) & 1u;
    if (syn == 0u && perr == 0u) return 0;
    if (perr == 1u) {
        if (syn == 0u || (syn & (syn - 1u)) == 0u) return 1;
        if (syn > 71u) return 2;
        const uint32_t p2_le = 32u - static_cast<uint32_t>(__builtin_clz(syn));
        const uint32_t bit = syn - 1u - p2_le;
        w64 ^= (1ULL << bit);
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
        std::memcpy(&u, &h_in[i], sizeof(u));
        acc ^= static_cast<uint64_t>(u) * 0x9E3779B97F4A7C15ULL + static_cast<uint64_t>(i);
    }
    return acc;
}

inline uint64_t iris_advance_state_cpu(
    uint64_t st,
    uint64_t h_hash,
    uint32_t sec_cnt = 0u,
    uint32_t ded_cnt = 0u,
    uint32_t step_ctr = 0u,
    uint32_t u4_passes = 0u
) noexcept {
    (void)sec_cnt;  // Healed 1-bit SEC is non-fatal and must not perturb the IRIS CRC chain.
    st = iris_mix_u64_cpu(st, h_hash);
    st = iris_mix_u64_cpu(st, static_cast<uint64_t>(ded_cnt));
    st = iris_mix_u64_cpu(st, (static_cast<uint64_t>(step_ctr) << 32) | static_cast<uint64_t>(u4_passes));
    return st;
}

inline uint32_t iris_crc32_fold_cpu(uint64_t st) noexcept {
    return static_cast<uint32_t>(st ^ (st >> 32));
}

inline WatchdogAction evaluate_canary_watchdog(
    const HoloSphereRazorCanary64& canary,
    uint32_t expected_iris_crc,
    bool check_iris
) noexcept {
    if (canary.ded_cnt > 0u || canary.poisoned != 0u) return WatchdogAction::SAFE_HALT_DED_ROLLBACK;
    if (check_iris && canary.iris_runtime_crc_u32 != expected_iris_crc) {
        return WatchdogAction::SAFE_HALT_DED_ROLLBACK;
    }
    if (canary.iris_mismatch_count_u32 > 0u) return WatchdogAction::SAFE_HALT_DED_ROLLBACK;
    return WatchdogAction::CONTINUE;
}

inline WatchdogAction record_iris_watchdog_result(
    HoloSphereRazorCanary64& canary,
    uint32_t expected_iris_crc,
    bool check_iris
) noexcept {
    if (check_iris && canary.iris_runtime_crc_u32 != expected_iris_crc) {
        ++canary.iris_mismatch_count_u32;
        canary.poisoned = 1u;
        canary.checksum = canary.iris_state ^ static_cast<uint64_t>(canary.poisoned);
    }
    return evaluate_canary_watchdog(canary, expected_iris_crc, check_iris);
}

}  // namespace siligemma


namespace s184b {

using siligemma::HoloSphereRazorCanary64;
using siligemma::WatchdogAction;
using siligemma::evaluate_canary_watchdog;

// Core model geometry (google/gemma-4-E2B-it text decoder)
constexpr uint32_t SLGB_MAGIC = 0x534C4734u; // "SLG4"
constexpr uint32_t SLGB_VERSION = 2u;
constexpr int NUM_LAYERS = 35;
constexpr int NUM_KV_LAYERS = 15;       // L0..L14 write KV; L15..L34 share L13 (sliding) / L14 (full)
constexpr int FIRST_SHARED_LAYER = 15;
constexpr int LAST_SLIDING_KV_LAYER = 13;
constexpr int LAST_FULL_KV_LAYER = 14;
constexpr int HIDDEN_SIZE = 1536;
constexpr int INTERM_BASE = 6144;
constexpr int INTERM_WIDE = 12288;      // double-wide MLP on shared-KV layers L15..L34
constexpr int NUM_HEADS = 8;
constexpr int NUM_KV_HEADS = 1;
constexpr int HEAD_DIM_SLIDE = 256;
constexpr int HEAD_DIM_FULL = 512;
constexpr int SLIDING_WINDOW = 512;
constexpr int PLE_DIM = 256;
constexpr int VOCAB_SIZE = 262144;
constexpr int GROUP_SIZE_G32 = 32;
constexpr int GROUP_SIZE_G128 = 128;
constexpr float RMS_NORM_EPS = 1.0e-6f;
constexpr float FINAL_LOGIT_SOFTCAP = 30.0f;

// Verified weight inventory & exact wire byte constants
constexpr int LIVE_LINEAR_COUNT = 276;         // 35*7 + 15*2 + 1 (per_layer_model_projection)
constexpr int DEAD_KV_TENSORS_OMITTED = 60;    // L15..L34 (k_proj, v_proj, k_norm) + v_norm absent
constexpr uint64_t WIRE_BYTES_G32_45BPW = 1055711232ULL;
constexpr uint64_t WIRE_BYTES_G128_4125BPW = 967735296ULL;
constexpr uint64_t WIRE_BYTES_LM_HEAD_G32 = 226492416ULL;
constexpr uint64_t WIRE_BYTES_LM_HEAD_BF16 = 805306368ULL;

// Preserved Static Arena Partitions (bytes)
constexpr uint64_t kArena16K = 1995364608ULL;
constexpr uint64_t kArena64KShadow = 2523846912ULL;  // P5 KV = 408,944,640 B (fits FP32 KV up to B=16 T=1024 = 402,653,184 B!)
constexpr uint64_t kArena128K = 2700007680ULL;       // BF16-embed 128K layout = 2574.93 MiB (2,700,007,680 B)
constexpr uint64_t kArena128KFormBG32 = 2121193728ULL; // Form-B 4.5bpw 128K layout = 2022.93 MiB (+135.87 MiB ECC72 = 2158.80 MiB <= 2457.6 MiB)
constexpr uint64_t ARENA_P5_SHADOW_BYTES = 408944640ULL;
constexpr uint64_t ARENA_P5_128K_BF16_BYTES = 811597824ULL;
constexpr uint64_t ARENA_P7_SCRATCH_BYTES = 20217856ULL;
constexpr double   MAX_128K_VRAM_MIB = 2457.6;

// U-4 Loop Controller & Woodbury Hub Steering Constants
constexpr int U4_LOOP_START = 25;
constexpr int U4_LOOP_END = 33;          // L25..L33 inclusive = 9 layers -> K=2 total 44L
constexpr int U4_RANK = 16;
constexpr int WOODBURY_RANK = 8;
constexpr int WOODBURY_HUB_START = 10;
constexpr int WOODBURY_HUB_END = 14;     // L10..L14 20x shared_KV hub

enum LinearId : uint32_t {
    LIN_Q = 0,
    LIN_K = 1,
    LIN_V = 2,
    LIN_O = 3,
    LIN_GATE = 4,
    LIN_UP = 5,
    LIN_DOWN = 6,
    LIN_PLE_GATE = 7,
    LIN_PLE_PROJ = 8,
    LIN_PLE_MODEL_PROJ = 9,
    LIN_LM_HEAD_G32 = 10
};

struct SlgbRuntimeLinearDesc {
    uint32_t layer_idx;
    uint32_t kind;
    uint32_t out_features;
    uint32_t in_features;
    uint64_t offset_u4;   // element offset (uint4) into bulk packed weights
    uint64_t offset_sc;   // element offset (__half / uint32_t sc+ecc) into bulk scales
};

struct SlgbRuntimeLayerDesc {
    uint32_t layer_idx;
    uint32_t is_full_attn;
    uint32_t is_kv_shared;
    uint32_t kv_slot;          // 0..14 for non-shared or reused slot (13 sliding, 14 full)
    uint32_t head_dim;
    uint32_t interm_size;
    int32_t sliding_window;    // 0 if full, 512 if sliding
    float layer_scalar;
    uint64_t off_in_nw;        // FP32 element offset into scalar/norm pool
    uint64_t off_qn_w;
    uint64_t off_kn_w;         // UINT64_MAX if shared
    uint64_t off_pa_nw;
    uint64_t off_pf_nw;
    uint64_t off_pff_nw;
    uint64_t off_ppl_nw;
    uint32_t lin_q;
    uint32_t lin_k;            // UINT32_MAX if shared
    uint32_t lin_v;            // UINT32_MAX if shared
    uint32_t lin_o;
    uint32_t lin_gate;
    uint32_t lin_up;
    uint32_t lin_down;
    uint32_t lin_ple_gate;
    uint32_t lin_ple_proj;
    uint32_t pad_;
};
static_assert(sizeof(SlgbRuntimeLinearDesc) == 32, "SlgbRuntimeLinearDesc must stay 32 bytes");
static_assert(sizeof(SlgbRuntimeLayerDesc) == 128, "SlgbRuntimeLayerDesc must stay 128 bytes");

struct SlgbRuntimeHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t num_layers;
    uint32_t num_kv_layers;
    uint32_t hidden_size;
    uint32_t vocab_size;
    uint32_t ple_dim;
    uint32_t num_linears;       // 276 (+ optional lm_head g32 => 277)
    uint32_t has_lm_head_g32;
    uint32_t has_lm_head_bf16;
    uint32_t has_ple_embed_bf16;
    uint32_t has_u4_loop;
    uint64_t total_u4_count;
    uint64_t total_sc_count;
    uint64_t total_norm_f32_count;
    uint64_t u4_gate_f32_count;
    float embed_scale;
    float ple_model_proj_scale;
    float ple_input_scale;
    float softcap;
};
static_assert(sizeof(SlgbRuntimeHeader) == 96, "SlgbRuntimeHeader must stay 96 bytes");

// Exact canonical 128-lane tree reduction matching CUDA `tree_reduce_128_sm86` to 0-ULP!
inline float canonical_tree_reduce_128_cpu(const float* xs) {
    std::array<float, 128> tile{};
    for (int i = 0; i < 128; ++i) tile[static_cast<size_t>(i)] = xs[i];
    return siligemma::tree_reduce_128_cpu(tile);
}

// Exact CPU Hamming(16,11) SECDED syndrome check matching device `secded_syn`!
inline uint32_t secded_syn_cpu(uint64_t w64) {
    const uint32_t w0 = static_cast<uint32_t>(w64);
    const uint32_t w1 = static_cast<uint32_t>(w64 >> 32);
    const uint32_t px = (w0 ^ w1) & 0x11111111u;
    const uint32_t p0 = static_cast<uint32_t>(__builtin_popcount(px)) & 1u;
    const uint32_t s0 = static_cast<uint32_t>(__builtin_popcount(px & 0x10101010u)) & 1u;
    const uint32_t s1 = static_cast<uint32_t>(__builtin_popcount(px & 0x11001100u)) & 1u;
    const uint32_t s2 = static_cast<uint32_t>(__builtin_popcount(px & 0x11110000u)) & 1u;
    const uint32_t s3 = static_cast<uint32_t>(__builtin_popcount(w1 & 0x11111111u)) & 1u;
    return p0 | (s0 << 1) | (s1 << 2) | (s2 << 3) | (s3 << 4);
}

// IRIS 64-bit mixing step matching GPU `iris_canary_finalize_sm86`
inline uint64_t iris_mix_u64(uint64_t state, uint64_t val) {
    state ^= val + 0x9E3779B97F4A7C15ULL + (state << 6) + (state >> 2);
    state *= 0xBF58476D1CE4E5B9ULL;
    state ^= (state >> 31);
    return state;
}

// Encode a 64-bit word (16 4-bit nibbles) so SECDED syndrome == 0, adjusting parity nibbles {0,1,2,4,8} minimally.
inline uint64_t encode_secded_w64_cpu(uint64_t w64) {
    uint32_t w0 = static_cast<uint32_t>(w64);
    uint32_t w1 = static_cast<uint32_t>(w64 >> 32);
    auto nib_bit0 = [](uint32_t word, int idx) -> uint32_t { return (word >> (4 * idx)) & 1u; };
    auto set_nib_bit0 = [](uint32_t& word, int idx, uint32_t b) {
        const uint32_t shift = static_cast<uint32_t>(4 * idx);
        if ((word & (1u << shift)) != (b << shift)) {
            int32_t nib = static_cast<int32_t>((word >> shift) & 0xFu);
            int32_t sv = (nib << 28) >> 28; // signed [-8..7]
            sv = (sv < 7) ? (sv + 1) : (sv - 1);
            word = (word & ~(0xFu << shift)) | (static_cast<uint32_t>(sv & 0xF) << shift);
        }
    };
    // Solve s3 first via w1 nibble 0 (position 8):
    uint32_t s3_rest = 0u;
    for (int i = 1; i < 8; ++i) s3_rest ^= nib_bit0(w1, i);
    set_nib_bit0(w1, 0, s3_rest);
    auto px_bit = [&](int i) -> uint32_t { return nib_bit0(w0, i) ^ nib_bit0(w1, i); };
    // Solve s2 via w0 nibble 4:
    uint32_t target_b4 = nib_bit0(w1, 4) ^ px_bit(5) ^ px_bit(6) ^ px_bit(7);
    set_nib_bit0(w0, 4, target_b4);
    // Solve s1 via w0 nibble 2:
    uint32_t target_b2 = nib_bit0(w1, 2) ^ px_bit(3) ^ px_bit(6) ^ px_bit(7);
    set_nib_bit0(w0, 2, target_b2);
    // Solve s0 via w0 nibble 1:
    uint32_t target_b1 = nib_bit0(w1, 1) ^ px_bit(3) ^ px_bit(5) ^ px_bit(7);
    set_nib_bit0(w0, 1, target_b1);
    // Solve p0 via w0 nibble 0:
    uint32_t target_b0 = nib_bit0(w1, 0);
    for (int i = 1; i < 8; ++i) target_b0 ^= px_bit(i);
    set_nib_bit0(w0, 0, target_b0);
    return static_cast<uint64_t>(w0) | (static_cast<uint64_t>(w1) << 32);
}

// Compute exact 8x8 Woodbury-Cayley inverse (I + M)^{-1} where M = 0.5 * U^T V (or A) in FP64 -> float32
inline bool invert_8x8_cpu(const float M_in[64], float inv_out[64]) {
    double a[8][16];
    for (int r = 0; r < 8; ++r) {
        for (int c = 0; c < 8; ++c) {
            a[r][c] = static_cast<double>(M_in[r * 8 + c]);
            a[r][c + 8] = (r == c) ? 1.0 : 0.0;
        }
    }
    for (int col = 0; col < 8; ++col) {
        int piv = col;
        double best = std::fabs(a[col][col]);
        for (int r = col + 1; r < 8; ++r) {
            double v = std::fabs(a[r][col]);
            if (v > best) { best = v; piv = r; }
        }
        if (best < 1e-12) return false;
        if (piv != col) {
            for (int c = 0; c < 16; ++c) std::swap(a[col][c], a[piv][c]);
        }
        const double inv_d = 1.0 / a[col][col];
        for (int c = 0; c < 16; ++c) a[col][c] *= inv_d;
        for (int r = 0; r < 8; ++r) {
            if (r == col) continue;
            const double f = a[r][col];
            for (int c = 0; c < 16; ++c) a[r][c] -= f * a[col][c];
        }
    }
    for (int r = 0; r < 8; ++r)
        for (int c = 0; c < 8; ++c)
            inv_out[r * 8 + c] = static_cast<float>(a[r][c + 8]);
    return true;
}

inline void fwht4_cpu(float* x, int n) {
    for (int i = 0; i < n; i += 4) {
        const float x0 = x[i + 0], x1 = x[i + 1], x2 = x[i + 2], x3 = x[i + 3];
        const float a0 = x0 + x1, a1 = x0 - x1, a2 = x2 + x3, a3 = x2 - x3;
        x[i + 0] = (a0 + a2) * 0.5f;
        x[i + 1] = (a1 + a3) * 0.5f;
        x[i + 2] = (a0 - a2) * 0.5f;
        x[i + 3] = (a1 - a3) * 0.5f;
    }
}

// ---------------------------------------------------------------------------
// SiliGemma V2 Pillar 2 & Telemetry Additions (Goodfire, LoopCD, Double-GS, NVML)
// ---------------------------------------------------------------------------

static constexpr int GOODFIRE_OUTLIER_COUNT = 4;
static constexpr std::array<int32_t, 4> GOODFIRE_OUTLIER_DIMS = {438, 1295, 221, 850};
static constexpr double S97_ORTH_LEAK_LIMIT = 1.0e-6;
static constexpr double V2_B1_K1_TARGET_TOKS = 150.0;
static constexpr double V2_B16_K1_TARGET_TOKS = 870.0;

inline bool is_goodfire_outlier_dim(int d) {
    for (int i = 0; i < GOODFIRE_OUTLIER_COUNT; ++i) {
        if (GOODFIRE_OUTLIER_DIMS[static_cast<size_t>(i)] == d) return true;
    }
    return false;
}

inline void loopcd_hidden_extrap_cpu(float* h_r, const float* h_b, float w, int D) {
    for (int d = 0; d < D; ++d) {
        if (!is_goodfire_outlier_dim(d)) {
            h_r[d] = h_r[d] + w * (h_r[d] - h_b[d]);
        }
    }
}

inline void p233c_clean_halt_metrics_cpu(
    const float* h_1, const float* h_2, int D, float& out_sr_clean, float& out_cos_clean
) {
    double n1 = 0.0, n2 = 0.0, nd = 0.0, dot = 0.0;
    for (int d = 0; d < D; ++d) {
        if (is_goodfire_outlier_dim(d)) continue;
        const double a = static_cast<double>(h_1[d]);
        const double b = static_cast<double>(h_2[d]);
        const double diff = b - a;
        n1 += a * a;
        n2 += b * b;
        nd += diff * diff;
        dot += a * b;
    }
    out_sr_clean = static_cast<float>(std::sqrt(nd / std::max(n1, 1.0e-12)));
    out_cos_clean = static_cast<float>(dot / std::sqrt(std::max(n1 * n2, 1.0e-24)));
}

// Double Gram-Schmidt orthogonal projection out of Q_keep [r_keep x D] (orthonormal rows)
inline void double_gs_project_cpu(
    const float* z_in, const float* q_keep_rows, int r_keep, int D, float* z_out, double* out_leak_after_1 = nullptr, double* out_leak_after_2 = nullptr
) {
    std::vector<double> buf(static_cast<size_t>(D));
    for (int d = 0; d < D; ++d) buf[static_cast<size_t>(d)] = static_cast<double>(z_in[d]);

    auto run_pass = [&]() {
        std::vector<double> coeff(static_cast<size_t>(r_keep), 0.0);
        for (int r = 0; r < r_keep; ++r) {
            const float* q = q_keep_rows + static_cast<size_t>(r) * D;
            double s = 0.0;
            for (int d = 0; d < D; ++d) s += buf[static_cast<size_t>(d)] * static_cast<double>(q[d]);
            coeff[static_cast<size_t>(r)] = s;
        }
        for (int r = 0; r < r_keep; ++r) {
            const float* q = q_keep_rows + static_cast<size_t>(r) * D;
            const double c = coeff[static_cast<size_t>(r)];
            for (int d = 0; d < D; ++d) buf[static_cast<size_t>(d)] -= c * static_cast<double>(q[d]);
        }
    };

    auto measure_leak = [&]() -> double {
        double zn = 0.0, pn = 0.0;
        for (int d = 0; d < D; ++d) zn += buf[static_cast<size_t>(d)] * buf[static_cast<size_t>(d)];
        for (int r = 0; r < r_keep; ++r) {
            const float* q = q_keep_rows + static_cast<size_t>(r) * D;
            double s = 0.0;
            for (int d = 0; d < D; ++d) s += buf[static_cast<size_t>(d)] * static_cast<double>(q[d]);
            pn += s * s;
        }
        return std::sqrt(pn / std::max(zn, 1.0e-24));
    };

    run_pass();
    if (out_leak_after_1) *out_leak_after_1 = measure_leak();
    run_pass();
    if (out_leak_after_2) *out_leak_after_2 = measure_leak();
    for (int d = 0; d < D; ++d) z_out[d] = static_cast<float>(buf[static_cast<size_t>(d)]);
}

struct NvmlSampleWindow {
    bool valid = false;
    double avg_power_w = 0.0;
    double peak_temp_c = 0.0;
    double duration_s = 0.0;
    double energy_wh = 0.0;
    double energy_j = 0.0;
    double effective_hz = 0.0;
    uint32_t sample_count = 0u;
};

class NvmlSampler100Hz {
public:
    NvmlSampler100Hz() = default;
    ~NvmlSampler100Hz() { shutdown(); }

    bool init(int gpu_index = 0) {
        if (ready_) return true;
        handle_ = dlopen("libnvidia-ml.so.1", RTLD_LAZY);
        if (!handle_) return false;
        using InitFn = int (*)();
        using ShutFn = int (*)();
        using DevFn = int (*)(unsigned int, void**);
        using PowFn = int (*)(void*, unsigned int*);
        using TmpFn = int (*)(void*, int, unsigned int*);
        fn_init_ = reinterpret_cast<InitFn>(dlsym(handle_, "nvmlInit_v2"));
        fn_shut_ = reinterpret_cast<ShutFn>(dlsym(handle_, "nvmlShutdown"));
        fn_dev_ = reinterpret_cast<DevFn>(dlsym(handle_, "nvmlDeviceGetHandleByIndex_v2"));
        fn_pow_ = reinterpret_cast<PowFn>(dlsym(handle_, "nvmlDeviceGetPowerUsage"));
        fn_tmp_ = reinterpret_cast<TmpFn>(dlsym(handle_, "nvmlDeviceGetTemperature"));
        if (!fn_init_ || !fn_dev_ || !fn_pow_ || !fn_tmp_) return false;
        if (fn_init_() != 0) return false;
        if (fn_dev_(static_cast<unsigned int>(gpu_index), &dev_) != 0 || !dev_) return false;
        ready_ = true;
        return true;
    }

    bool start() {
        if (!ready_ || worker_.joinable()) return false;
        stop_flag_.store(false, std::memory_order_release);
        samples_t_mw_.clear();
        peak_c_ = 0.0;
        t0_ = std::chrono::steady_clock::now();
        worker_ = std::thread([this]() {
            auto next_tick = t0_;
            while (!stop_flag_.load(std::memory_order_acquire)) {
                unsigned int mw = 0, tc = 0;
                const auto now = std::chrono::steady_clock::now();
                const double t_s = std::chrono::duration<double>(now - t0_).count();
                if (fn_pow_(dev_, &mw) == 0 && mw > 0) {
                    samples_t_mw_.emplace_back(t_s, mw);
                }
                if (fn_tmp_(dev_, 0, &tc) == 0) {
                    peak_c_ = std::max(peak_c_, static_cast<double>(tc));
                }
                next_tick += std::chrono::milliseconds(10);
                const auto after = std::chrono::steady_clock::now();
                if (next_tick <= after) {
                    next_tick = after + std::chrono::milliseconds(10);
                }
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
        out.duration_s = std::chrono::duration<double>(t1 - t0_).count();
        if (samples_t_mw_.empty() || out.duration_s <= 0.0) return out;
        out.sample_count = static_cast<uint32_t>(samples_t_mw_.size());
        out.effective_hz = static_cast<double>(out.sample_count) / out.duration_s;
        out.peak_temp_c = peak_c_;
        if (samples_t_mw_.size() >= 2u) {
            double e_j = 0.0;
            const double first_w = static_cast<double>(samples_t_mw_.front().second) * 1.0e-3;
            const double last_w = static_cast<double>(samples_t_mw_.back().second) * 1.0e-3;
            if (samples_t_mw_.front().first > 0.0) {
                e_j += first_w * samples_t_mw_.front().first;
            }
            for (size_t i = 1u; i < samples_t_mw_.size(); ++i) {
                const double dt = std::max(0.0, samples_t_mw_[i].first - samples_t_mw_[i - 1u].first);
                const double p0 = static_cast<double>(samples_t_mw_[i - 1u].second) * 1.0e-3;
                const double p1 = static_cast<double>(samples_t_mw_[i].second) * 1.0e-3;
                e_j += 0.5 * (p0 + p1) * dt;
            }
            if (out.duration_s > samples_t_mw_.back().first) {
                e_j += last_w * (out.duration_s - samples_t_mw_.back().first);
            }
            out.energy_j = e_j;
            out.avg_power_w = e_j / out.duration_s;
        } else {
            out.avg_power_w = static_cast<double>(samples_t_mw_[0].second) * 1.0e-3;
            out.energy_j = out.avg_power_w * out.duration_s;
        }
        out.energy_wh = out.energy_j / 3600.0;
        out.valid = (out.sample_count >= 10u);
        return out;
    }

    void shutdown() {
        if (worker_.joinable()) {
            stop_flag_.store(true, std::memory_order_release);
            worker_.join();
        }
        if (ready_ && fn_shut_) fn_shut_();
        if (handle_) { dlclose(handle_); handle_ = nullptr; }
        ready_ = false;
    }

private:
    void* handle_ = nullptr;
    void* dev_ = nullptr;
    int (*fn_init_)() = nullptr;
    int (*fn_shut_)() = nullptr;
    int (*fn_dev_)(unsigned int, void**) = nullptr;
    int (*fn_pow_)(void*, unsigned int*) = nullptr;
    int (*fn_tmp_)(void*, int, unsigned int*) = nullptr;
    bool ready_ = false;
    std::atomic<bool> stop_flag_{false};
    std::thread worker_;
    std::vector<std::pair<double, unsigned int>> samples_t_mw_;
    double peak_c_ = 0.0;
    std::chrono::steady_clock::time_point t0_{};
};

} // namespace s184b

#endif  // SILIGEMMA_ARENA_HPP
