#ifndef SILIGEMMA_V3_KERNELS_SM86_CU
#define SILIGEMMA_V3_KERNELS_SM86_CU
// Bare-metal Ampere sm_86 kernels for SiliGemma-3.0 (Gemma-4-E4B-it .slgb v4).
// Supports 2-tier (4.5 bpw U-1 + 8.5 bpw Farkas) linears + BF16/FP32 KV +
// H_16 x Had.16.3 (d=256) & H_32 x Had.16.3 (d=512) 3bK/3bV KV compression:
//   - <= 48 registers, 0 B stack frame, 0 B spill, 0 LDL/STL in SASS.
//   - Exact 22-bit radix-128 dp4a22 (B=1) + FP16-pair mma.sync.m16n8k16 (B=16).
//   - Inline Hamming(72,64) SECDED on 100% of 4-bit AND 8-bit words + IRIS canary.

#include "siligemma_v3_arena.hpp"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace sg3 {

__constant__ uint16_t d_had163_row_neg[16] = {
    0x0000u, 0xaaaau, 0xccccu, 0x6666u, 0xf0f0u, 0x5a5au, 0x3c3cu, 0x9696u,
    0xff00u, 0x17e8u, 0x8b74u, 0x639cu, 0x2dd2u, 0xc53au, 0x59a6u, 0xb14eu
};

__constant__ uint16_t d_had163_col_neg[16] = {
    0x0000u, 0xf0aau, 0xccccu, 0xaa66u, 0x3cf0u, 0x665au, 0x963cu, 0x5a96u,
    0xff00u, 0x0faau, 0x33ccu, 0x5566u, 0xc3f0u, 0x995au, 0x693cu, 0xa596u
};

__constant__ float c_kv_cent3[8] = {
    -2.1519927f, -1.3439093f, -0.7560053f, -0.2450942f,
     0.2450942f,  0.7560053f,  1.3439093f,  2.1519927f
};

__constant__ uint32_t c_kv_k_dmask[GEMMA4_NUM_KV_LAYERS][16];
__constant__ uint32_t c_kv_k_smask[GEMMA4_NUM_KV_LAYERS][16];
__constant__ uint32_t c_kv_v_dmask[GEMMA4_NUM_KV_LAYERS][16];
__constant__ uint32_t c_kv_v_smask[GEMMA4_NUM_KV_LAYERS][16];

__device__ __forceinline__ int32_t dp4a_s32(int32_t a, int32_t b, int32_t c) {
    int32_t d;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

template<int ROT_MODE, bool DEQUANT_COL = false>
__device__ __forceinline__ float apply_rot_warp(float xv, int lane) {
    if constexpr (ROT_MODE == 0) {
        const float v1 = __shfl_xor_sync(0xFFFFFFFFu, xv, 1); xv = ((lane & 1) == 0) ? (xv + v1) : (v1 - xv);
        const float v2 = __shfl_xor_sync(0xFFFFFFFFu, xv, 2); xv = ((lane & 2) == 0) ? (xv + v2) : (v2 - xv);
        return xv * 0.5f;
    } else {
        const int base = lane & 16;
        const uint16_t m = DEQUANT_COL ? d_had163_col_neg[lane & 15] : d_had163_row_neg[lane & 15];
        float acc = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float v = __shfl_sync(0xFFFFFFFFu, xv, base | j);
            acc += ((m >> j) & 1u) ? -v : v;
        }
        return acc * 0.25f;
    }
}

__device__ __forceinline__ int secded72_check32_heal_dev(uint32_t& w0, uint32_t& w1, uint32_t ecc8, uint32_t& out_syn) {
    uint32_t syn = ecc8 & 0x7Fu;
    syn ^= (static_cast<uint32_t>(__popc((w0 & 0x56aaad5bu) ^ (w1 & 0xab555555u))) & 1u) << 0;
    syn ^= (static_cast<uint32_t>(__popc((w0 & 0x9b33366du) ^ (w1 & 0xcd999999u))) & 1u) << 1;
    syn ^= (static_cast<uint32_t>(__popc((w0 & 0xe3c3c78eu) ^ (w1 & 0xf1e1e1e1u))) & 1u) << 2;
    syn ^= (static_cast<uint32_t>(__popc((w0 & 0x03fc07f0u) ^ (w1 & 0x01fe01feu))) & 1u) << 3;
    syn ^= (static_cast<uint32_t>(__popc((w0 & 0x03fff800u) ^ (w1 & 0x01fffe00u))) & 1u) << 4;
    syn ^= (static_cast<uint32_t>(__popc((w0 & 0xfc000000u) ^ (w1 & 0x01ffffffu))) & 1u) << 5;
    syn ^= (static_cast<uint32_t>(__popc(w1 & 0xfe000000u)) & 1u) << 6;
    const uint32_t perr = static_cast<uint32_t>(__popc(w0 ^ w1 ^ (ecc8 & 0xFFu))) & 1u;
    out_syn = syn;
    if (__builtin_expect((syn | perr) == 0u, 1)) return 0;
    if (perr == 1u) {
        if (syn == 0u || (syn & (syn - 1u)) == 0u) return 1;
        if (syn > 71u) return 2;
        const uint32_t p2_le = 32u - static_cast<uint32_t>(__clz(syn));
        const uint32_t bit = syn - 1u - p2_le;
        if (bit < 32u) w0 ^= (1u << bit);
        else w1 ^= (1u << (bit - 32u));
        return 1;
    }
    return 2;
}

template<bool IS_I8 = false>
__device__ __forceinline__ void record_u4_secded72(uint4& w128, uint32_t ecc16, HoloSphereRazorCanary64* can) {
    uint32_t syn0 = 0u, syn1 = 0u;
    const int st0 = secded72_check32_heal_dev(w128.x, w128.y, ecc16 & 0xFFu, syn0);
    const int st1 = secded72_check32_heal_dev(w128.z, w128.w, (ecc16 >> 8) & 0xFFu, syn1);
    const int any = st0 | st1;
    if (__builtin_expect(__ballot_sync(0xFFFFFFFFu, any != 0) != 0u, 0)) {
        if (any != 0 && can != nullptr) {
            if (st0 == 1) { atomicAdd(&can->sec_cnt, 1u); if constexpr (IS_I8) atomicAdd(&can->i8_sec_cnt, 1u); }
            else if (st0 == 2) { atomicAdd(&can->ded_cnt, 1u); atomicOr(&can->poisoned, 1u); }
            if (st1 == 1) { atomicAdd(&can->sec_cnt, 1u); if constexpr (IS_I8) atomicAdd(&can->i8_sec_cnt, 1u); }
            else if (st1 == 2) { atomicAdd(&can->ded_cnt, 1u); atomicOr(&can->poisoned, 1u); }
            atomicExch(&can->last_syndrome_u32, (syn1 << 8) | syn0);
        }
    }
}

__device__ __forceinline__ float tree_reduce_128_sm86(float val, float* smem) {
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    val += __shfl_xor_sync(0xFFFFFFFFu, val, 1);
    val += __shfl_xor_sync(0xFFFFFFFFu, val, 2);
    val += __shfl_xor_sync(0xFFFFFFFFu, val, 4);
    val += __shfl_xor_sync(0xFFFFFFFFu, val, 8);
    val += __shfl_xor_sync(0xFFFFFFFFu, val, 16);
    if (lane == 0) smem[wid] = val;
    __syncthreads();
    if (wid == 0) {
        const float w = (lane < 4) ? smem[lane] : 0.0f;
        const float w0 = __shfl_sync(0xFFFFFFFFu, w, 0);
        const float w1 = __shfl_sync(0xFFFFFFFFu, w, 1);
        const float w2 = __shfl_sync(0xFFFFFFFFu, w, 2);
        const float w3 = __shfl_sync(0xFFFFFFFFu, w, 3);
        if (lane == 0) smem[0] = (w0 + w1) + (w2 + w3);
    }
    __syncthreads();
    const float out = smem[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ float tree_reduce_256_sm86(float val, float* smem) {
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    val += __shfl_xor_sync(0xFFFFFFFFu, val, 1);
    val += __shfl_xor_sync(0xFFFFFFFFu, val, 2);
    val += __shfl_xor_sync(0xFFFFFFFFu, val, 4);
    val += __shfl_xor_sync(0xFFFFFFFFu, val, 8);
    val += __shfl_xor_sync(0xFFFFFFFFu, val, 16);
    if (lane == 0) smem[wid] = val;
    __syncthreads();
    if (wid == 0) {
        float s = (lane < 8) ? smem[lane] : 0.0f;
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
        if (lane == 0) smem[0] = s;
    }
    __syncthreads();
    const float out = smem[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ float gelu_tanh_f32(float x) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}

__device__ __forceinline__ void warp_quant22_smem_write(
    float xv, int g, int wid, int lane, int8_t (*sm_b)[3][32],
    int4* hm_b, int2* lo_b, float* sc_b, int32_t* sq_b
) {
    float amax = fabsf(xv);
    #pragma unroll
    for (int m = 16; m >= 1; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, m));
    const float sc = fmaxf(amax / 2064384.0f, 1e-12f);
    const int32_t q = __float2int_rn(xv / sc);
    const int32_t q_hi = (q >= 0) ? ((q + 8192) >> 14) : -((-q + 8192) >> 14);
    const int32_t r1 = q - (q_hi * 16384);
    const int32_t q_md = (r1 >= 0) ? ((r1 + 64) >> 7) : -((-r1 + 64) >> 7);
    const int32_t q_lo = r1 - (q_md * 128);
    int32_t qsum = q;
    #pragma unroll
    for (int m = 16; m >= 1; m >>= 1) qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, m);
    if (lane == 0) { sc_b[g] = sc; sq_b[g] = qsum; }
    const int dst_slot = (lane & ~7) | ((lane & 1) << 2) | ((lane >> 1) & 3);
    sm_b[wid][0][dst_slot] = static_cast<int8_t>(q_hi);
    sm_b[wid][1][dst_slot] = static_cast<int8_t>(q_md);
    sm_b[wid][2][dst_slot] = static_cast<int8_t>(q_lo);
    __syncwarp();
    if ((lane & 7) == 0) {
        const int j = lane >> 3;
        const int32_t* p0 = reinterpret_cast<const int32_t*>(&sm_b[wid][0][j * 8]);
        const int32_t* p1 = reinterpret_cast<const int32_t*>(&sm_b[wid][1][j * 8]);
        const int32_t* p2 = reinterpret_cast<const int32_t*>(&sm_b[wid][2][j * 8]);
        hm_b[g * 4 + j] = make_int4(p0[0], p0[1], p1[0], p1[1]);
        lo_b[g * 4 + j] = make_int2(p2[0], p2[1]);
    }
}

__global__ __launch_bounds__(128, 8)
void tree_reduce_probe_sm86(const float* __restrict__ in128, float* __restrict__ out1) {
    __shared__ float smem[4];
    const float s = tree_reduce_128_sm86(in128[threadIdx.x], smem);
    if (threadIdx.x == 0) out1[0] = s;
}

template<int ROT_MODE>
__global__ __launch_bounds__(128, 10)
void embed_lookup_g32_v4_sm86(
    const uint4* __restrict__ w_u4, const uint32_t* __restrict__ w_sc_ecc,
    const int32_t* __restrict__ token_ids, float* __restrict__ out,
    HoloSphereRazorCanary64* can, float scale, int B, int D
) {
    const int b = blockIdx.y, wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = blockIdx.x * 4 + wid, n_grp = D >> 5;
    const bool act = (b < B && g < n_grp);
    const int tok = act ? token_ids[b] : 0;
    const int64_t idx = int64_t(tok) * n_grp + g;
    uint4 wv = act ? __ldg(&w_u4[idx]) : make_uint4(0u, 0u, 0u, 0u);
    const uint32_t se = act ? __ldg(&w_sc_ecc[idx]) : 0u;
    record_u4_secded72<false>(wv, se >> 16, can);
    if (!act) return;
    const uint16_t sc_u16 = static_cast<uint16_t>(se & 0xFFFFu);
    const float sc = __half2float(*reinterpret_cast<const __half*>(&sc_u16));
    const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
    const int nib = static_cast<int>((words[lane >> 3] >> ((lane & 7) * 4)) & 0xFu);
    const float xv = float((nib ^ 8) - 8) * sc;
    out[int64_t(b) * D + g * 32 + lane] = apply_rot_warp<ROT_MODE, true>(xv, lane) * scale;
}

__global__ __launch_bounds__(256, 6)
void stageA_norm_res_v2_sm86(
    const float* __restrict__ val_part, int n_sp,
    const float* res_in, const float* __restrict__ nw_post, float scalar_post,
    const float* __restrict__ nw_pre, float* res_out,
    float* __restrict__ scr_out, int D, float eps
) {
    __shared__ float smem[8];
    const int tid = threadIdx.x;
    float ss_post = 0.0f;
    for (int d = tid; d < D; d += 256) {
        float v = 0.0f;
        for (int sp = 0; sp < n_sp; ++sp) v += __ldg(&val_part[int64_t(sp) * D + d]);
        scr_out[d] = v;
        if (nw_post) ss_post = fmaf(v, v, ss_post);
    }
    const float inv_post = nw_post ? float(1.0 / sqrt(double(tree_reduce_256_sm86(ss_post, smem)) / double(D) + double(eps))) : 1.0f;
    float ss_pre = 0.0f;
    for (int d = tid; d < D; d += 256) {
        const float v = nw_post ? (scr_out[d] * inv_post * __ldg(&nw_post[d])) : scr_out[d];
        const float h = (res_in ? (__ldg(&res_in[d]) + v) : v) * scalar_post;
        if (res_out) res_out[d] = h;
        scr_out[d] = h;
        if (nw_pre) ss_pre = fmaf(h, h, ss_pre);
    }
    if (nw_pre) {
        const float inv_pre = float(1.0 / sqrt(double(tree_reduce_256_sm86(ss_pre, smem)) / double(D) + double(eps)));
        for (int d = tid; d < D; d += 256) scr_out[d] = scr_out[d] * inv_pre * __ldg(&nw_pre[d]);
    }
}

template<int ROT_MODE>
__global__ __launch_bounds__(128, 10)
void stageB_parallel_rot_q22_sm86(
    const float* __restrict__ wb_in,
    int4* __restrict__ x_hm4, int2* __restrict__ x_lo2, float* __restrict__ x_sc, int32_t* __restrict__ x_sumq,
    int B, int D
) {
    __shared__ int8_t sm_b[4][3][32];
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, b = blockIdx.y, g = blockIdx.x * 4 + wid, n_grp = D >> 5;
    if (g >= n_grp || b >= B) return;
    const float xv = apply_rot_warp<ROT_MODE, false>(__ldg(&wb_in[int64_t(b) * D + g * 32 + lane]), lane);
    warp_quant22_smem_write(
        xv, g, wid, lane, sm_b,
        x_hm4 + int64_t(b) * (D >> 3), x_lo2 + int64_t(b) * (D >> 3),
        x_sc + int64_t(b) * n_grp, x_sumq + int64_t(b) * n_grp);
}

__global__ __launch_bounds__(128, 10)
void ple_combine_tok_ctx_sm86(
    const float* __restrict__ ctx_raw, const float* __restrict__ ple_nw, const float* __restrict__ tok_ple,
    float* __restrict__ ple_out, float scale_ctx, float scale_in, int B, int L, int P, float eps
) {
    __shared__ float smem[4];
    const int l = blockIdx.x, b = blockIdx.y, tid = threadIdx.x;
    const int64_t off = (int64_t(b) * L + l) * P;
    float ss = 0.0f;
    for (int p = tid; p < P; p += 128) {
        const float v = ctx_raw[off + p] * scale_ctx;
        ss = fmaf(v, v, ss);
    }
    const float inv = float(1.0 / sqrt(double(tree_reduce_128_sm86(ss, smem)) / double(P) + double(eps)));
    for (int p = tid; p < P; p += 128) {
        const float cn = (ctx_raw[off + p] * scale_ctx) * inv * ple_nw[p];
        ple_out[off + p] = (cn + tok_ple[off + p]) * scale_in;
    }
}

// ----------------------------------------------------------------------------
// B=1 4-bit (4.5 bpw U-1) GEMV Kernels (.slgb v4 Packed uint32_t sc_ecc)
// ----------------------------------------------------------------------------

template<int TPR, int SPLIT_K>
__global__ __launch_bounds__(128, 10)
void gemv_b1_dp4a22_v4_sm86(
    const int4* __restrict__ x_hm4, const int2* __restrict__ x_lo2,
    const float* __restrict__ x_sc, const int32_t* __restrict__ x_sumq,
    const uint4* __restrict__ w_u4, const uint32_t* __restrict__ w_sc_ecc,
    float* __restrict__ y_part, HoloSphereRazorCanary64* can,
    float softcap, int M, int K
) {
    constexpr int RPC = 128 / TPR;
    const int tid = threadIdx.x, r_loc = tid / TPR, lane_r = tid & (TPR - 1), row = blockIdx.x * RPC + r_loc, sp = blockIdx.y;
    const bool act_row = (row < M);
    const int n_grp = K >> 5, g_per_sp = (n_grp + SPLIT_K - 1) / SPLIT_K;
    const int g_beg = sp * g_per_sp, g_end = min(n_grp, g_beg + g_per_sp);
    const int64_t rbase = act_row ? (int64_t(row) * n_grp) : 0LL;
    float acc = 0.0f;
    #pragma unroll 1
    for (int g0 = g_beg; g0 < g_end; g0 += TPR) {
        const int g = g0 + lane_r;
        const bool act = act_row && (g < g_end);
        uint4 w128 = act ? __ldg(&w_u4[rbase + g]) : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t se = act ? __ldg(&w_sc_ecc[rbase + g]) : 0u;
        record_u4_secded72<false>(w128, se >> 16, can);
        if (act) {
            const uint16_t sc_u16 = static_cast<uint16_t>(se & 0xFFFFu);
            const float sc = __half2float(*reinterpret_cast<const __half*>(&sc_u16)) * __ldg(&x_sc[g]);
            int32_t i_hi = 0, i_md = 0, i_lo = 0;
            const uint32_t ws[4] = {w128.x, w128.y, w128.z, w128.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t wu = ws[j] ^ 0x88888888u;
                const int32_t w_ev = static_cast<int32_t>(wu & 0x0F0F0F0Fu);
                const int32_t w_od = static_cast<int32_t>((wu >> 4) & 0x0F0F0F0Fu);
                const int4 hm = __ldg(&x_hm4[g * 4 + j]);
                const int2 lo = __ldg(&x_lo2[g * 4 + j]);
                i_hi = dp4a_s32(w_ev, hm.x, i_hi); i_hi = dp4a_s32(w_od, hm.y, i_hi);
                i_md = dp4a_s32(w_ev, hm.z, i_md); i_md = dp4a_s32(w_od, hm.w, i_md);
                i_lo = dp4a_s32(w_ev, lo.x, i_lo); i_lo = dp4a_s32(w_od, lo.y, i_lo);
            }
            acc = fmaf(float(i_hi * 16384 + i_md * 128 + i_lo - 8 * __ldg(&x_sumq[g])), sc, acc);
        }
    }
    #pragma unroll
    for (int m = TPR >> 1; m >= 1; m >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, m);
    if (act_row && lane_r == 0) {
        if constexpr (SPLIT_K == 1) y_part[row] = (softcap > 0.0f) ? (softcap * tanhf(acc / softcap)) : acc;
        else y_part[int64_t(sp) * M + row] = acc;
    }
}

template<int TPR, int SPLIT_K, int MAX_GRP>
__global__ __launch_bounds__(128, 10)
void gemv_b1_dp4a22_2row_smem_sk_v4_sm86(
    const int4* __restrict__ x_hm4, const int2* __restrict__ x_lo2,
    const float* __restrict__ x_sc, const int32_t* __restrict__ x_sumq,
    const uint4* __restrict__ w_u4, const uint32_t* __restrict__ w_sc_ecc,
    float* __restrict__ y_part, HoloSphereRazorCanary64* can, float softcap, int M, int K
) {
    __shared__ int4 sm_hm[MAX_GRP * 4];
    __shared__ int2 sm_lo[MAX_GRP * 4];
    __shared__ float sm_xsc[MAX_GRP];
    __shared__ int32_t sm_sq8[MAX_GRP];
    constexpr int RPC = (128 / TPR) * 2;
    const int tid = threadIdx.x, pair_id = tid / TPR, lane_r = tid & (TPR - 1);
    const int base_row = blockIdx.x * RPC + pair_id * 2, sp = blockIdx.y, n_grp = K >> 5;
    const int g_per_sp = (SPLIT_K == 1) ? n_grp : ((n_grp + SPLIT_K - 1) / SPLIT_K);
    const int g_beg = (SPLIT_K == 1) ? 0 : (sp * g_per_sp);
    const int g_end = (SPLIT_K == 1) ? n_grp : min(n_grp, g_beg + g_per_sp);
    const int g_cnt = (g_end > g_beg) ? (g_end - g_beg) : 0;
    if (g_cnt > MAX_GRP) {
        if (tid == 0 && can) { atomicAdd(&can->ded_cnt, 1u); atomicOr(&can->poisoned, 1u); }
        return;
    }
    for (int i = tid; i < g_cnt * 4; i += 128) {
        sm_hm[i] = __ldg(&x_hm4[g_beg * 4 + i]);
        sm_lo[i] = __ldg(&x_lo2[g_beg * 4 + i]);
    }
    if (tid < g_cnt) {
        sm_xsc[tid] = __ldg(&x_sc[g_beg + tid]);
        sm_sq8[tid] = 8 * __ldg(&x_sumq[g_beg + tid]);
    }
    __syncthreads();

    const bool act0 = (base_row < M), act1 = ((base_row + 1) < M);
    const int64_t r0 = act0 ? (int64_t(base_row) * n_grp) : 0LL;
    const int64_t r1 = act1 ? (int64_t(base_row + 1) * n_grp) : 0LL;
    float acc[2] = {0.0f, 0.0f};
    #pragma unroll 1
    for (int gl0 = 0; gl0 < g_cnt; gl0 += TPR) {
        const int gl = gl0 + lane_r;
        const bool in_g = (gl < g_cnt);
        const int g = g_beg + gl;
        uint4 w0 = (act0 && in_g) ? __ldg(&w_u4[r0 + g]) : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t se0 = (act0 && in_g) ? __ldg(&w_sc_ecc[r0 + g]) : 0u;
        uint4 w1 = (act1 && in_g) ? __ldg(&w_u4[r1 + g]) : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t se1 = (act1 && in_g) ? __ldg(&w_sc_ecc[r1 + g]) : 0u;
        record_u4_secded72<false>(w0, se0 >> 16, can);
        record_u4_secded72<false>(w1, se1 >> 16, can);
        if (in_g) {
            const uint32_t wwords[2][4] = {{w0.x, w0.y, w0.z, w0.w}, {w1.x, w1.y, w1.z, w1.w}};
            const bool acts[2] = {act0, act1};
            int32_t ih[2] = {0, 0}, im[2] = {0, 0}, il[2] = {0, 0};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int4 hm = sm_hm[gl * 4 + j];
                const int2 lo = sm_lo[gl * 4 + j];
                #pragma unroll
                for (int r = 0; r < 2; ++r) {
                    if (acts[r]) {
                        const uint32_t u = wwords[r][j] ^ 0x88888888u;
                        const int32_t we = static_cast<int32_t>(u & 0x0F0F0F0Fu);
                        const int32_t wo = static_cast<int32_t>((u >> 4) & 0x0F0F0F0Fu);
                        ih[r] = dp4a_s32(we, hm.x, ih[r]); ih[r] = dp4a_s32(wo, hm.y, ih[r]);
                        im[r] = dp4a_s32(we, hm.z, im[r]); im[r] = dp4a_s32(wo, hm.w, im[r]);
                        il[r] = dp4a_s32(we, lo.x, il[r]); il[r] = dp4a_s32(wo, lo.y, il[r]);
                    }
                }
            }
            const float xs = sm_xsc[gl];
            const int32_t xsq8 = sm_sq8[gl];
            if (act0) {
                const uint16_t s0 = static_cast<uint16_t>(se0 & 0xFFFFu);
                acc[0] = fmaf(float(ih[0] * 16384 + im[0] * 128 + il[0] - xsq8), __half2float(*reinterpret_cast<const __half*>(&s0)) * xs, acc[0]);
            }
            if (act1) {
                const uint16_t s1 = static_cast<uint16_t>(se1 & 0xFFFFu);
                acc[1] = fmaf(float(ih[1] * 16384 + im[1] * 128 + il[1] - xsq8), __half2float(*reinterpret_cast<const __half*>(&s1)) * xs, acc[1]);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        float a = acc[r];
        #pragma unroll
        for (int m = TPR >> 1; m >= 1; m >>= 1) a += __shfl_xor_sync(0xFFFFFFFFu, a, m);
        if (lane_r == 0 && (base_row + r) < M) {
            if constexpr (SPLIT_K == 1) y_part[base_row + r] = (softcap > 0.0f) ? (softcap * tanhf(a / softcap)) : a;
            else y_part[int64_t(sp) * M + base_row + r] = a;
        }
    }
}

__global__ __launch_bounds__(128, 10)
void gemv_b1_qkv_fused_2row_smem_v4_sm86(
    const int4* __restrict__ x_hm4, const int2* __restrict__ x_lo2,
    const float* __restrict__ x_sc, const int32_t* __restrict__ x_sumq,
    const uint4* __restrict__ wq_u4, const uint32_t* __restrict__ wq_se, int Mq, float* __restrict__ yq,
    const uint4* __restrict__ wk_u4, const uint32_t* __restrict__ wk_se, int Mk, float* __restrict__ yk,
    const uint4* __restrict__ wv_u4, const uint32_t* __restrict__ wv_se, int Mv, float* __restrict__ yv,
    HoloSphereRazorCanary64* can, int K
) {
    __shared__ int4 sm_hm[320];
    __shared__ int2 sm_lo[320];
    __shared__ float sm_xsc[80];
    __shared__ int32_t sm_sq8[80];
    const int tid = threadIdx.x, n_grp = K >> 5;
    if (n_grp > 80) {
        if (tid == 0 && can) { atomicAdd(&can->ded_cnt, 1u); atomicOr(&can->poisoned, 1u); }
        return;
    }
    const int q_ctas = (Mq + 31) / 32, k_ctas = (Mk + 31) / 32;
    const uint4* w_u4; const uint32_t* w_se; float* y_out; int M_loc, loc_cta;
    if (blockIdx.x < q_ctas) { w_u4 = wq_u4; w_se = wq_se; y_out = yq; M_loc = Mq; loc_cta = blockIdx.x; }
    else if (blockIdx.x < q_ctas + k_ctas) { w_u4 = wk_u4; w_se = wk_se; y_out = yk; M_loc = Mk; loc_cta = blockIdx.x - q_ctas; }
    else { w_u4 = wv_u4; w_se = wv_se; y_out = yv; M_loc = Mv; loc_cta = blockIdx.x - q_ctas - k_ctas; }

    for (int i = tid; i < n_grp * 4; i += 128) { sm_hm[i] = __ldg(&x_hm4[i]); sm_lo[i] = __ldg(&x_lo2[i]); }
    if (tid < n_grp) { sm_xsc[tid] = __ldg(&x_sc[tid]); sm_sq8[tid] = 8 * __ldg(&x_sumq[tid]); }
    __syncthreads();

    const int pair_id = tid >> 3, lane_r = tid & 7, base_row = loc_cta * 32 + pair_id * 2;
    const bool act0 = (base_row < M_loc), act1 = ((base_row + 1) < M_loc);
    const int64_t r0 = act0 ? (int64_t(base_row) * n_grp) : 0LL;
    const int64_t r1 = act1 ? (int64_t(base_row + 1) * n_grp) : 0LL;
    float acc[2] = {0.0f, 0.0f};
    #pragma unroll 1
    for (int g0 = 0; g0 < n_grp; g0 += 8) {
        const int g = g0 + lane_r;
        const bool in_g = (g < n_grp);
        uint4 w0 = (act0 && in_g) ? __ldg(&w_u4[r0 + g]) : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t se0 = (act0 && in_g) ? __ldg(&w_se[r0 + g]) : 0u;
        uint4 w1 = (act1 && in_g) ? __ldg(&w_u4[r1 + g]) : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t se1 = (act1 && in_g) ? __ldg(&w_se[r1 + g]) : 0u;
        record_u4_secded72<false>(w0, se0 >> 16, can);
        record_u4_secded72<false>(w1, se1 >> 16, can);
        if (in_g) {
            const uint32_t wwords[2][4] = {{w0.x, w0.y, w0.z, w0.w}, {w1.x, w1.y, w1.z, w1.w}};
            const bool acts[2] = {act0, act1};
            int32_t ih[2] = {0, 0}, im[2] = {0, 0}, il[2] = {0, 0};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int4 hm = sm_hm[g * 4 + j];
                const int2 lo = sm_lo[g * 4 + j];
                #pragma unroll
                for (int r = 0; r < 2; ++r) {
                    if (acts[r]) {
                        const uint32_t u = wwords[r][j] ^ 0x88888888u;
                        const int32_t we = static_cast<int32_t>(u & 0x0F0F0F0Fu);
                        const int32_t wo = static_cast<int32_t>((u >> 4) & 0x0F0F0F0Fu);
                        ih[r] = dp4a_s32(we, hm.x, ih[r]); ih[r] = dp4a_s32(wo, hm.y, ih[r]);
                        im[r] = dp4a_s32(we, hm.z, im[r]); im[r] = dp4a_s32(wo, hm.w, im[r]);
                        il[r] = dp4a_s32(we, lo.x, il[r]); il[r] = dp4a_s32(wo, lo.y, il[r]);
                    }
                }
            }
            const float xs = sm_xsc[g];
            const int32_t xsq8 = sm_sq8[g];
            if (act0) {
                const uint16_t s0 = static_cast<uint16_t>(se0 & 0xFFFFu);
                acc[0] = fmaf(float(ih[0] * 16384 + im[0] * 128 + il[0] - xsq8), __half2float(*reinterpret_cast<const __half*>(&s0)) * xs, acc[0]);
            }
            if (act1) {
                const uint16_t s1 = static_cast<uint16_t>(se1 & 0xFFFFu);
                acc[1] = fmaf(float(ih[1] * 16384 + im[1] * 128 + il[1] - xsq8), __half2float(*reinterpret_cast<const __half*>(&s1)) * xs, acc[1]);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        float a = acc[r];
        #pragma unroll
        for (int m = 4; m >= 1; m >>= 1) a += __shfl_xor_sync(0xFFFFFFFFu, a, m);
        if (lane_r == 0 && (base_row + r) < M_loc) y_out[base_row + r] = a;
    }
}

template<int ROT_MODE>
__global__ __launch_bounds__(256, 5)
void gemv_b1_geglu_rot_q22_smem_v4_sm86(
    const int4* __restrict__ x_hm4, const int2* __restrict__ x_lo2,
    const float* __restrict__ x_sc, const int32_t* __restrict__ x_sumq,
    const uint4* __restrict__ wg_u4, const uint32_t* __restrict__ wg_se,
    const uint4* __restrict__ wu_u4, const uint32_t* __restrict__ wu_se,
    int4* __restrict__ out_hm4, int2* __restrict__ out_lo2,
    float* __restrict__ out_sc, int32_t* __restrict__ out_sumq,
    HoloSphereRazorCanary64* can, int M, int K
) {
    __shared__ int4 sm_hm[320];
    __shared__ int2 sm_lo[320];
    __shared__ float sm_xsc[80];
    __shared__ int32_t sm_sq8[80];
    __shared__ float smem_act[32];
    __shared__ int8_t sm_b[1][3][32];
    const int tid = threadIdx.x, r_loc = tid >> 3, lane_r = tid & 7, g_out = blockIdx.x;
    const int row = g_out * 32 + r_loc, n_grp = K >> 5;
    if (n_grp > 80) {
        if (tid == 0 && can) { atomicAdd(&can->ded_cnt, 1u); atomicOr(&can->poisoned, 1u); }
        return;
    }
    for (int i = tid; i < n_grp * 4; i += 256) { sm_hm[i] = __ldg(&x_hm4[i]); sm_lo[i] = __ldg(&x_lo2[i]); }
    if (tid < n_grp) { sm_xsc[tid] = __ldg(&x_sc[tid]); sm_sq8[tid] = 8 * __ldg(&x_sumq[tid]); }
    __syncthreads();
    const bool act_row = (row < M);
    const int64_t rbase = act_row ? (int64_t(row) * n_grp) : 0LL;

    float acc_g = 0.0f, acc_u = 0.0f;
    #pragma unroll 1
    for (int g0 = 0; g0 < n_grp; g0 += 8) {
        const int g = g0 + lane_r;
        const bool act = act_row && (g < n_grp);
        uint4 wg = act ? __ldg(&wg_u4[rbase + g]) : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t seg = act ? __ldg(&wg_se[rbase + g]) : 0u;
        uint4 wu = act ? __ldg(&wu_u4[rbase + g]) : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t seu = act ? __ldg(&wu_se[rbase + g]) : 0u;
        record_u4_secded72<false>(wg, seg >> 16, can);
        record_u4_secded72<false>(wu, seu >> 16, can);
        if (act) {
            const float xs = sm_xsc[g];
            const int32_t xsq8 = sm_sq8[g];
            auto dot_acc = [&](const uint4& w, uint16_t su16, float& acc) {
                const float sc = __half2float(*reinterpret_cast<const __half*>(&su16)) * xs;
                int32_t i_hi = 0, i_md = 0, i_lo = 0;
                const uint32_t ws[4] = {w.x, w.y, w.z, w.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int4 hm = sm_hm[g * 4 + j];
                    const int2 lo = sm_lo[g * 4 + j];
                    const uint32_t u = ws[j] ^ 0x88888888u;
                    const int32_t we = static_cast<int32_t>(u & 0x0F0F0F0Fu);
                    const int32_t wo = static_cast<int32_t>((u >> 4) & 0x0F0F0F0Fu);
                    i_hi = dp4a_s32(we, hm.x, i_hi); i_hi = dp4a_s32(wo, hm.y, i_hi);
                    i_md = dp4a_s32(we, hm.z, i_md); i_md = dp4a_s32(wo, hm.w, i_md);
                    i_lo = dp4a_s32(we, lo.x, i_lo); i_lo = dp4a_s32(wo, lo.y, i_lo);
                }
                acc = fmaf(float(i_hi * 16384 + i_md * 128 + i_lo - xsq8), sc, acc);
            };
            dot_acc(wg, static_cast<uint16_t>(seg & 0xFFFFu), acc_g);
            dot_acc(wu, static_cast<uint16_t>(seu & 0xFFFFu), acc_u);
        }
    }
    #pragma unroll
    for (int m = 4; m >= 1; m >>= 1) {
        acc_g += __shfl_xor_sync(0xFFFFFFFFu, acc_g, m);
        acc_u += __shfl_xor_sync(0xFFFFFFFFu, acc_u, m);
    }
    if (lane_r == 0) smem_act[r_loc] = act_row ? (gelu_tanh_f32(acc_g) * acc_u) : 0.0f;
    __syncthreads();
    if (tid < 32 && (g_out * 32 + tid) < M) {
        const float xv = apply_rot_warp<ROT_MODE, false>(smem_act[tid], tid);
        warp_quant22_smem_write(xv, g_out, 0, tid, sm_b, out_hm4, out_lo2, out_sc, out_sumq);
    }
}

// ----------------------------------------------------------------------------
// B=1 8-bit (8.5 bpw Farkas) GEMV Kernels (100% SECDED72 + Overflow-Safe dp4a22)
// ----------------------------------------------------------------------------

template<int TPR, int SPLIT_K>
__global__ __launch_bounds__(128, 10)
void gemv_b1_dp4a22_i8_v4_sm86(
    const int4* __restrict__ x_hm4, const int2* __restrict__ x_lo2,
    const float* __restrict__ x_sc,
    const uint4* __restrict__ w_u4, const uint16_t* __restrict__ w_sc, const uint32_t* __restrict__ w_ecc32,
    float* __restrict__ y_part, HoloSphereRazorCanary64* can,
    float softcap, int M, int K
) {
    constexpr int RPC = 128 / TPR;
    const int tid = threadIdx.x, r_loc = tid / TPR, lane_r = tid & (TPR - 1), row = blockIdx.x * RPC + r_loc, sp = blockIdx.y;
    const bool act_row = (row < M);
    const int n_grp = K >> 5, g_per_sp = (n_grp + SPLIT_K - 1) / SPLIT_K;
    const int g_beg = sp * g_per_sp, g_end = min(n_grp, g_beg + g_per_sp);
    const int64_t rbase = act_row ? (int64_t(row) * n_grp) : 0LL;
    float acc = 0.0f;
    #pragma unroll 1
    for (int g0 = g_beg; g0 < g_end; g0 += TPR) {
        const int g = g0 + lane_r;
        const bool act = act_row && (g < g_end);
        const int64_t idx = rbase + g;
        uint4 wa = act ? __ldg(&w_u4[idx * 2LL + 0LL]) : make_uint4(0u, 0u, 0u, 0u);
        uint4 wb = act ? __ldg(&w_u4[idx * 2LL + 1LL]) : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t e32 = act ? __ldg(&w_ecc32[idx]) : 0u;
        record_u4_secded72<true>(wa, e32 & 0xFFFFu, can);
        record_u4_secded72<true>(wb, e32 >> 16, can);
        if (act) {
            const uint16_t sc_u16 = __ldg(&w_sc[idx]);
            const float sc = __half2float(*reinterpret_cast<const __half*>(&sc_u16)) * __ldg(&x_sc[g]);
            int32_t i_hi = 0, i_md = 0, i_lo = 0;
            const uint32_t wl[4] = {wa.x, wa.z, wb.x, wb.z};
            const uint32_t wh[4] = {wa.y, wa.w, wb.y, wb.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int32_t w_ev = static_cast<int32_t>(__byte_perm(wl[j], wh[j], 0x6420u));
                const int32_t w_od = static_cast<int32_t>(__byte_perm(wl[j], wh[j], 0x7531u));
                const int4 hm = __ldg(&x_hm4[g * 4 + j]);
                const int2 lo = __ldg(&x_lo2[g * 4 + j]);
                i_hi = dp4a_s32(w_ev, hm.x, i_hi); i_hi = dp4a_s32(w_od, hm.y, i_hi);
                i_md = dp4a_s32(w_ev, hm.z, i_md); i_md = dp4a_s32(w_od, hm.w, i_md);
                i_lo = dp4a_s32(w_ev, lo.x, i_lo); i_lo = dp4a_s32(w_od, lo.y, i_lo);
            }
            const float dot_q = fmaf(float(i_hi), 16384.0f, float(i_md * 128 + i_lo));
            acc = fmaf(dot_q, sc, acc);
        }
    }
    #pragma unroll
    for (int m = TPR >> 1; m >= 1; m >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, m);
    if (act_row && lane_r == 0) {
        if constexpr (SPLIT_K == 1) y_part[row] = (softcap > 0.0f) ? (softcap * tanhf(acc / softcap)) : acc;
        else y_part[int64_t(sp) * M + row] = acc;
    }
}

template<int TPR, int SPLIT_K, int MAX_GRP>
__global__ __launch_bounds__(128, 10)
void gemv_b1_dp4a22_i8_2row_smem_sk_v4_sm86(
    const int4* __restrict__ x_hm4, const int2* __restrict__ x_lo2,
    const float* __restrict__ x_sc,
    const uint4* __restrict__ w_u4, const uint16_t* __restrict__ w_sc, const uint32_t* __restrict__ w_ecc32,
    float* __restrict__ y_part, HoloSphereRazorCanary64* can, float softcap, int M, int K
) {
    __shared__ int4 sm_hm[MAX_GRP * 4];
    __shared__ int2 sm_lo[MAX_GRP * 4];
    __shared__ float sm_xsc[MAX_GRP];
    constexpr int RPC = (128 / TPR) * 2;
    const int tid = threadIdx.x, pair_id = tid / TPR, lane_r = tid & (TPR - 1);
    const int base_row = blockIdx.x * RPC + pair_id * 2, sp = blockIdx.y, n_grp = K >> 5;
    const int g_per_sp = (SPLIT_K == 1) ? n_grp : ((n_grp + SPLIT_K - 1) / SPLIT_K);
    const int g_beg = (SPLIT_K == 1) ? 0 : (sp * g_per_sp);
    const int g_end = (SPLIT_K == 1) ? n_grp : min(n_grp, g_beg + g_per_sp);
    const int g_cnt = (g_end > g_beg) ? (g_end - g_beg) : 0;
    if (g_cnt > MAX_GRP) {
        if (tid == 0 && can) { atomicAdd(&can->ded_cnt, 1u); atomicOr(&can->poisoned, 1u); }
        return;
    }
    for (int i = tid; i < g_cnt * 4; i += 128) {
        sm_hm[i] = __ldg(&x_hm4[g_beg * 4 + i]);
        sm_lo[i] = __ldg(&x_lo2[g_beg * 4 + i]);
    }
    if (tid < g_cnt) sm_xsc[tid] = __ldg(&x_sc[g_beg + tid]);
    __syncthreads();

    const bool act0 = (base_row < M), act1 = ((base_row + 1) < M);
    const int64_t r0 = act0 ? (int64_t(base_row) * n_grp) : 0LL;
    const int64_t r1 = act1 ? (int64_t(base_row + 1) * n_grp) : 0LL;
    float acc0 = 0.0f, acc1 = 0.0f;
    #pragma unroll 1
    for (int gl0 = 0; gl0 < g_cnt; gl0 += TPR) {
        const int gl = gl0 + lane_r;
        const bool in_g = (gl < g_cnt);
        const int g = g_beg + gl;
        const float xs = in_g ? sm_xsc[gl] : 0.0f;
        // Row 0
        {
            const bool a = act0 && in_g;
            const int64_t idx = r0 + g;
            uint4 wa = a ? __ldg(&w_u4[idx * 2LL + 0LL]) : make_uint4(0u, 0u, 0u, 0u);
            uint4 wb = a ? __ldg(&w_u4[idx * 2LL + 1LL]) : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t e32 = a ? __ldg(&w_ecc32[idx]) : 0u;
            record_u4_secded72<true>(wa, e32 & 0xFFFFu, can);
            record_u4_secded72<true>(wb, e32 >> 16, can);
            if (a) {
                const uint16_t s0 = __ldg(&w_sc[idx]);
                const float sc = __half2float(*reinterpret_cast<const __half*>(&s0)) * xs;
                int32_t ih = 0, im = 0, il = 0;
                const uint32_t wl[4] = {wa.x, wa.z, wb.x, wb.z};
                const uint32_t wh[4] = {wa.y, wa.w, wb.y, wb.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int32_t we = static_cast<int32_t>(__byte_perm(wl[j], wh[j], 0x6420u));
                    const int32_t wo = static_cast<int32_t>(__byte_perm(wl[j], wh[j], 0x7531u));
                    const int4 hm = sm_hm[gl * 4 + j];
                    const int2 lo = sm_lo[gl * 4 + j];
                    ih = dp4a_s32(we, hm.x, ih); ih = dp4a_s32(wo, hm.y, ih);
                    im = dp4a_s32(we, hm.z, im); im = dp4a_s32(wo, hm.w, im);
                    il = dp4a_s32(we, lo.x, il); il = dp4a_s32(wo, lo.y, il);
                }
                acc0 = fmaf(fmaf(float(ih), 16384.0f, float(im * 128 + il)), sc, acc0);
            }
        }
        // Row 1
        {
            const bool a = act1 && in_g;
            const int64_t idx = r1 + g;
            uint4 wa = a ? __ldg(&w_u4[idx * 2LL + 0LL]) : make_uint4(0u, 0u, 0u, 0u);
            uint4 wb = a ? __ldg(&w_u4[idx * 2LL + 1LL]) : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t e32 = a ? __ldg(&w_ecc32[idx]) : 0u;
            record_u4_secded72<true>(wa, e32 & 0xFFFFu, can);
            record_u4_secded72<true>(wb, e32 >> 16, can);
            if (a) {
                const uint16_t s1 = __ldg(&w_sc[idx]);
                const float sc = __half2float(*reinterpret_cast<const __half*>(&s1)) * xs;
                int32_t ih = 0, im = 0, il = 0;
                const uint32_t wl[4] = {wa.x, wa.z, wb.x, wb.z};
                const uint32_t wh[4] = {wa.y, wa.w, wb.y, wb.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int32_t we = static_cast<int32_t>(__byte_perm(wl[j], wh[j], 0x6420u));
                    const int32_t wo = static_cast<int32_t>(__byte_perm(wl[j], wh[j], 0x7531u));
                    const int4 hm = sm_hm[gl * 4 + j];
                    const int2 lo = sm_lo[gl * 4 + j];
                    ih = dp4a_s32(we, hm.x, ih); ih = dp4a_s32(wo, hm.y, ih);
                    im = dp4a_s32(we, hm.z, im); im = dp4a_s32(wo, hm.w, im);
                    il = dp4a_s32(we, lo.x, il); il = dp4a_s32(wo, lo.y, il);
                }
                acc1 = fmaf(fmaf(float(ih), 16384.0f, float(im * 128 + il)), sc, acc1);
            }
        }
    }
    #pragma unroll
    for (int m = TPR >> 1; m >= 1; m >>= 1) {
        acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, m);
        acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, m);
    }
    if (lane_r == 0) {
        if (act0) {
            if constexpr (SPLIT_K == 1) y_part[base_row] = (softcap > 0.0f) ? (softcap * tanhf(acc0 / softcap)) : acc0;
            else y_part[int64_t(sp) * M + base_row] = acc0;
        }
        if (act1) {
            if constexpr (SPLIT_K == 1) y_part[base_row + 1] = (softcap > 0.0f) ? (softcap * tanhf(acc1 / softcap)) : acc1;
            else y_part[int64_t(sp) * M + base_row + 1] = acc1;
        }
    }
}

template<int ROT_MODE>
__global__ __launch_bounds__(128, 10)
void fused_geglu_from_buf_rot_q22_sm86(
    const float* __restrict__ gate_in, const float* __restrict__ up_in,
    int4* __restrict__ out_hm4, int2* __restrict__ out_lo2,
    float* __restrict__ out_sc, int32_t* __restrict__ out_sumq, int M
) {
    __shared__ int8_t sm_b[4][3][32];
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, g = blockIdx.x * 4 + wid, n_grp = M >> 5;
    if (g >= n_grp) return;
    const int idx = g * 32 + lane;
    const float v = gelu_tanh_f32(__ldg(&gate_in[idx])) * __ldg(&up_in[idx]);
    const float xv = apply_rot_warp<ROT_MODE, false>(v, lane);
    warp_quant22_smem_write(xv, g, wid, lane, sm_b, out_hm4, out_lo2, out_sc, out_sumq);
}

template<int ROT_MODE>
__global__ __launch_bounds__(256, 6)
void fused_ple_act_256_rot_q22_sm86(
    const float* __restrict__ pg, int n_sp, const float* __restrict__ ple_in,
    int4* __restrict__ x_hm4, int2* __restrict__ x_lo2, float* __restrict__ x_sc, int32_t* __restrict__ x_sumq,
    int B, int P
) {
    __shared__ int8_t sm_b[8][3][32];
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, b = blockIdx.x;
    if (b >= B || tid >= P) return;
    float av = 0.0f;
    for (int sp = 0; sp < n_sp; ++sp) av += __ldg(&pg[(int64_t(sp) * B + b) * P + tid]);
    const float xv = apply_rot_warp<ROT_MODE, false>(gelu_tanh_f32(av) * __ldg(&ple_in[int64_t(b) * P + tid]), lane);
    warp_quant22_smem_write(
        xv, wid, wid, lane, sm_b,
        x_hm4 + int64_t(b) * (P >> 3), x_lo2 + int64_t(b) * (P >> 3),
        x_sc + int64_t(b) * (P >> 5), x_sumq + int64_t(b) * (P >> 5));
}

// ----------------------------------------------------------------------------
// B=16 HMMA Tensor Core Kernels (4-bit U-1 & 8-bit Farkas)
// ----------------------------------------------------------------------------

__device__ __forceinline__ void mma_m16n8k16_f16(float* d, const uint32_t* a, const uint32_t* b, const float* c) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                 : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3])
                 : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]),"f"(c[0]),"f"(c[1]),"f"(c[2]),"f"(c[3]));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t* reg, uint32_t smem_addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(reg[0]),"=r"(reg[1]),"=r"(reg[2]),"=r"(reg[3]) : "r"(smem_addr));
}

__device__ __forceinline__ void ldmatrix_x2_trans(uint32_t* reg, uint32_t smem_addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(reg[0]),"=r"(reg[1]) : "r"(smem_addr));
}

__device__ __forceinline__ void decode8_to_h2(uint32_t w32, uint32_t* out_u32_4) {
    const uint32_t wu = w32 ^ 0x88888888u;
    const __half2 h_m1032 = __floats2half2_rn(-1032.0f, -1032.0f);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t byte = (wu >> (i * 8)) & 0xFFu;
        const uint32_t p = 0x64006400u | (byte & 0xFu) | ((byte >> 4) << 16);
        const __half2 r = __hadd2(*reinterpret_cast<const __half2*>(&p), h_m1032);
        out_u32_4[i] = *reinterpret_cast<const uint32_t*>(&r);
    }
}

__device__ __forceinline__ void decode4_i8_to_h2(uint32_t w32, uint32_t& h01, uint32_t& h23) {
    // Exact IEEE-754 FP16 magic-bias decode for all int8_t in [-128, +127]:
    // (s ^ 0x80) = s + 128 in [0, 255]; 0x6400 | u = 1024 + u; + (-1152) = s exact.
    const uint32_t u = w32 ^ 0x80808080u;
    const __half2 h_m1152 = __floats2half2_rn(-1152.0f, -1152.0f);
    const uint32_t p0 = __byte_perm(u, 0x00000064u, 0x4140u);
    const uint32_t p1 = __byte_perm(u, 0x00000064u, 0x4342u);
    const __half2 r0 = __hadd2(*reinterpret_cast<const __half2*>(&p0), h_m1152);
    const __half2 r1 = __hadd2(*reinterpret_cast<const __half2*>(&p1), h_m1152);
    h01 = *reinterpret_cast<const uint32_t*>(&r0);
    h23 = *reinterpret_cast<const uint32_t*>(&r1);
}

__global__ __launch_bounds__(128, 10)
void norm_b16_smem_stageA_sm86(
    const float* __restrict__ val_part, int n_sp,
    const float* res_in, const float* __restrict__ nw_post, float scalar_post,
    const float* __restrict__ nw_pre, float* res_out,
    float* __restrict__ norm_out, int B, int D, float eps
) {
    __shared__ float sm_h[2560];
    __shared__ float smem[4];
    const int b = blockIdx.x, tid = threadIdx.x;
    const float* rb = res_in ? (res_in + int64_t(b) * D) : nullptr;
    float* ro = res_out ? (res_out + int64_t(b) * D) : nullptr;
    float* no = norm_out + int64_t(b) * D;
    float inv_post = 1.0f;
    if (nw_post) {
        float ss = 0.0f;
        for (int d = tid; d < D; d += 128) {
            float v = 0.0f;
            for (int sp = 0; sp < n_sp; ++sp) v += val_part[(int64_t(sp) * B + b) * D + d];
            sm_h[d] = v; ss = fmaf(v, v, ss);
        }
        inv_post = float(1.0 / sqrt(double(tree_reduce_128_sm86(ss, smem)) / double(D) + double(eps)));
    }
    float ss_pre = 0.0f;
    for (int d = tid; d < D; d += 128) {
        float v;
        if (nw_post) v = sm_h[d] * inv_post * nw_post[d];
        else { v = 0.0f; for (int sp = 0; sp < n_sp; ++sp) v += val_part[(int64_t(sp) * B + b) * D + d]; }
        const float h = (rb ? (rb[d] + v) : v) * scalar_post;
        if (ro) ro[d] = h;
        sm_h[d] = h;
        if (nw_pre) ss_pre = fmaf(h, h, ss_pre);
    }
    const float inv_pre = nw_pre ? float(1.0 / sqrt(double(tree_reduce_128_sm86(ss_pre, smem)) / double(D) + double(eps))) : 1.0f;
    for (int d = tid; d < D; d += 128) no[d] = nw_pre ? (sm_h[d] * inv_pre * nw_pre[d]) : sm_h[d];
}

template<int ROT_MODE>
__global__ __launch_bounds__(128, 10)
void rot_fp16split_b16_coalesced_sm86(
    const float* __restrict__ norm_in, __half* __restrict__ x_hi_T, __half* __restrict__ x_lo_T, int B, int D
) {
    __shared__ uint16_t sm_hi[32][16];
    __shared__ uint16_t sm_lo[32][16];
    const int g = blockIdx.x, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, idx = g * 32 + lane;
    for (int b = wid; b < 16; b += 4) {
        uint16_t u_hi = 0u, u_lo = 0u;
        if (b < B) {
            const float xv = apply_rot_warp<ROT_MODE, false>(__ldg(&norm_in[int64_t(b) * D + idx]), lane);
            const __half h0 = __float2half(xv);
            const __half h1 = __float2half(xv - __half2float(h0));
            u_hi = *reinterpret_cast<const uint16_t*>(&h0); u_lo = *reinterpret_cast<const uint16_t*>(&h1);
        }
        sm_hi[lane][b] = u_hi; sm_lo[lane][b] = u_lo;
    }
    __syncthreads();
    if (tid < 64) {
        const int r = tid >> 1, c8 = (tid & 1) * 8, k = g * 32 + r;
        *reinterpret_cast<uint4*>(x_hi_T + int64_t(k) * 16 + c8) = *reinterpret_cast<const uint4*>(&sm_hi[r][c8]);
        *reinterpret_cast<uint4*>(x_lo_T + int64_t(k) * 16 + c8) = *reinterpret_cast<const uint4*>(&sm_lo[r][c8]);
    }
}

template<int ROT_MODE>
__global__ __launch_bounds__(128, 10)
void fused_geglu_or_ple_b16_rot_fp16split_v2_sm86(
    const float* __restrict__ a_in, int n_sp, const float* __restrict__ b_in,
    __half* __restrict__ x_hi_T, __half* __restrict__ x_lo_T, int B, int D, int b_stride, int b_offset
) {
    __shared__ uint16_t sm_hi[32][16];
    __shared__ uint16_t sm_lo[32][16];
    const int g = blockIdx.x, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, idx = g * 32 + lane;
    for (int b = wid; b < 16; b += 4) {
        uint16_t u_hi = 0u, u_lo = 0u;
        if (b < B) {
            float av = 0.0f;
            for (int sp = 0; sp < n_sp; ++sp) av += __ldg(&a_in[(int64_t(sp) * B + b) * D + idx]);
            const float bv = __ldg(&b_in[int64_t(b) * b_stride + b_offset + idx]);
            const float xv = apply_rot_warp<ROT_MODE, false>(gelu_tanh_f32(av) * bv, lane);
            const __half h0 = __float2half(xv);
            const __half h1 = __float2half(xv - __half2float(h0));
            u_hi = *reinterpret_cast<const uint16_t*>(&h0); u_lo = *reinterpret_cast<const uint16_t*>(&h1);
        }
        sm_hi[lane][b] = u_hi; sm_lo[lane][b] = u_lo;
    }
    __syncthreads();
    if (tid < 64) {
        const int r = tid >> 1, c8 = (tid & 1) * 8, k = g * 32 + r;
        *reinterpret_cast<uint4*>(x_hi_T + int64_t(k) * 16 + c8) = *reinterpret_cast<const uint4*>(&sm_hi[r][c8]);
        *reinterpret_cast<uint4*>(x_lo_T + int64_t(k) * 16 + c8) = *reinterpret_cast<const uint4*>(&sm_lo[r][c8]);
    }
}

template<int SPLIT_K>
__global__ __launch_bounds__(128, 10)
void gemm_b16_hmma_64x16_k64_sk_v4_sm86(
    const __half* __restrict__ x_hi_T, const __half* __restrict__ x_lo_T,
    const uint4* __restrict__ w_u4, const uint32_t* __restrict__ w_sc_ecc,
    float* __restrict__ y_part, HoloSphereRazorCanary64* can, float softcap, int B, int M, int K
) {
    __shared__ __half smem_wf16[64][72];
    __shared__ float smem_sc[64][2];
    __shared__ __half smem_x_hi[64][24];
    __shared__ __half smem_x_lo[64][24];
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, wm = wid >> 1, wn = wid & 1;
    const int cta_row0 = blockIdx.x * 64, n_grp = K >> 5, sp = blockIdx.y;
    const int g_per_sp = ((n_grp + SPLIT_K - 1) / SPLIT_K + 1) & ~1;
    const int g_beg = sp * g_per_sp, g_end = min(n_grp, g_beg + g_per_sp);
    float acc0[4] = {0,0,0,0}, acc1[4] = {0,0,0,0};
    #pragma unroll 1
    for (int g0 = g_beg; g0 < g_end; g0 += 2) {
        const int r_loc = tid >> 1, g_loc = tid & 1, r_glob = cta_row0 + r_loc, g_glob = g0 + g_loc;
        const bool act = (r_glob < M) && (g_glob < g_end);
        const int64_t idx = act ? (int64_t(r_glob) * n_grp + g_glob) : 0LL;
        uint4 wv = act ? __ldg(&w_u4[idx]) : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t se = act ? __ldg(&w_sc_ecc[idx]) : 0u;
        record_u4_secded72<false>(wv, se >> 16, can);
        const uint16_t sc_u16 = static_cast<uint16_t>(se & 0xFFFFu);
        smem_sc[r_loc][g_loc] = act ? __half2float(*reinterpret_cast<const __half*>(&sc_u16)) : 0.0f;
        uint32_t h0[4], h1[4], h2[4], h3[4];
        decode8_to_h2(wv.x, h0); decode8_to_h2(wv.y, h1); decode8_to_h2(wv.z, h2); decode8_to_h2(wv.w, h3);
        uint32_t* dst = reinterpret_cast<uint32_t*>(&smem_wf16[r_loc][g_loc * 32]);
        dst[0]=h0[0]; dst[1]=h0[1]; dst[2]=h0[2]; dst[3]=h0[3];
        dst[4]=h1[0]; dst[5]=h1[1]; dst[6]=h1[2]; dst[7]=h1[3];
        dst[8]=h2[0]; dst[9]=h2[1]; dst[10]=h2[2]; dst[11]=h2[3];
        dst[12]=h3[0]; dst[13]=h3[1]; dst[14]=h3[2]; dst[15]=h3[3];
        const int kl = tid >> 1, b8 = (tid & 1) * 8, k_glob = g0 * 32 + kl;
        if (k_glob < min(K, g_end * 32)) {
            *reinterpret_cast<uint4*>(&smem_x_hi[kl][b8]) = __ldg(reinterpret_cast<const uint4*>(x_hi_T + int64_t(k_glob) * 16 + b8));
            *reinterpret_cast<uint4*>(&smem_x_lo[kl][b8]) = __ldg(reinterpret_cast<const uint4*>(x_lo_T + int64_t(k_glob) * 16 + b8));
        }
        __syncthreads();
        #pragma unroll
        for (int gl = 0; gl < 2; ++gl) {
            if (g0 + gl >= g_end) break;
            float ga0[4] = {0,0,0,0}, ga1[4] = {0,0,0,0};
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int ko = gl * 32 + ks * 16;
                uint32_t ra0[4], ra1[4], rbh[2], rbl[2];
                ldmatrix_x4(ra0, static_cast<uint32_t>(__cvta_generic_to_shared(&smem_wf16[wm * 32 +  0 + (lane & 15)][ko + ((lane >> 4) * 8)])));
                ldmatrix_x4(ra1, static_cast<uint32_t>(__cvta_generic_to_shared(&smem_wf16[wm * 32 + 16 + (lane & 15)][ko + ((lane >> 4) * 8)])));
                const int br = ko + (lane & 15);
                ldmatrix_x2_trans(rbh, static_cast<uint32_t>(__cvta_generic_to_shared(&smem_x_hi[br][wn * 8])));
                ldmatrix_x2_trans(rbl, static_cast<uint32_t>(__cvta_generic_to_shared(&smem_x_lo[br][wn * 8])));
                mma_m16n8k16_f16(ga0, ra0, rbh, ga0); mma_m16n8k16_f16(ga0, ra0, rbl, ga0);
                mma_m16n8k16_f16(ga1, ra1, rbh, ga1); mma_m16n8k16_f16(ga1, ra1, rbl, ga1);
            }
            const int mr = wm * 32 + (lane >> 2);
            const float s0 = smem_sc[mr + 0][gl], s1 = smem_sc[mr + 8][gl], s2 = smem_sc[mr + 16][gl], s3 = smem_sc[mr + 24][gl];
            acc0[0] = fmaf(ga0[0], s0, acc0[0]); acc0[1] = fmaf(ga0[1], s0, acc0[1]);
            acc0[2] = fmaf(ga0[2], s1, acc0[2]); acc0[3] = fmaf(ga0[3], s1, acc0[3]);
            acc1[0] = fmaf(ga1[0], s2, acc1[0]); acc1[1] = fmaf(ga1[1], s2, acc1[1]);
            acc1[2] = fmaf(ga1[2], s3, acc1[2]); acc1[3] = fmaf(ga1[3], s3, acc1[3]);
        }
        __syncthreads();
    }
    const int r0 = cta_row0 + wm * 32 + (lane >> 2), c0 = wn * 8 + (lane & 3) * 2;
    const int64_t sp_off = int64_t(sp) * B * M;
    auto st2 = [&](int r, float v0, float v1) {
        if (r < M) {
            if constexpr (SPLIT_K == 1) {
                if (c0 + 0 < B) y_part[sp_off + int64_t(c0 + 0) * M + r] = (softcap > 0.0f) ? (softcap * tanhf(v0 / softcap)) : v0;
                if (c0 + 1 < B) y_part[sp_off + int64_t(c0 + 1) * M + r] = (softcap > 0.0f) ? (softcap * tanhf(v1 / softcap)) : v1;
            } else {
                if (c0 + 0 < B) y_part[sp_off + int64_t(c0 + 0) * M + r] = v0;
                if (c0 + 1 < B) y_part[sp_off + int64_t(c0 + 1) * M + r] = v1;
            }
        }
    };
    st2(r0 + 0, acc0[0], acc0[1]); st2(r0 + 8, acc0[2], acc0[3]);
    st2(r0 + 16, acc1[0], acc1[1]); st2(r0 + 24, acc1[2], acc1[3]);
}

template<int SPLIT_K>
__global__ __launch_bounds__(128, 10)
void gemm_b16_hmma_i8_64x16_k64_sk_v4_sm86(
    const __half* __restrict__ x_hi_T, const __half* __restrict__ x_lo_T,
    const uint4* __restrict__ w_u4, const uint16_t* __restrict__ w_sc, const uint32_t* __restrict__ w_ecc32,
    float* __restrict__ y_part, HoloSphereRazorCanary64* can, float softcap, int B, int M, int K
) {
    __shared__ __half smem_wf16[64][72];
    __shared__ float smem_sc[64][2];
    __shared__ __half smem_x_hi[64][24];
    __shared__ __half smem_x_lo[64][24];
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, wm = wid >> 1, wn = wid & 1;
    const int cta_row0 = blockIdx.x * 64, n_grp = K >> 5, sp = blockIdx.y;
    const int g_per_sp = ((n_grp + SPLIT_K - 1) / SPLIT_K + 1) & ~1;
    const int g_beg = sp * g_per_sp, g_end = min(n_grp, g_beg + g_per_sp);
    float acc0[4] = {0,0,0,0}, acc1[4] = {0,0,0,0};
    #pragma unroll 1
    for (int g0 = g_beg; g0 < g_end; g0 += 2) {
        const int r_loc = tid >> 1, g_loc = tid & 1, r_glob = cta_row0 + r_loc, g_glob = g0 + g_loc;
        const bool act = (r_glob < M) && (g_glob < g_end);
        const int64_t idx = act ? (int64_t(r_glob) * n_grp + g_glob) : 0LL;
        const uint32_t e32 = act ? __ldg(&w_ecc32[idx]) : 0u;
        const uint16_t sc_u16 = act ? __ldg(&w_sc[idx]) : 0u;
        uint4 wa = act ? __ldg(&w_u4[idx * 2LL + 0LL]) : make_uint4(0u, 0u, 0u, 0u);
        uint4 wb = act ? __ldg(&w_u4[idx * 2LL + 1LL]) : make_uint4(0u, 0u, 0u, 0u);
        smem_sc[r_loc][g_loc] = act ? __half2float(*reinterpret_cast<const __half*>(&sc_u16)) : 0.0f;
        uint32_t* dst = reinterpret_cast<uint32_t*>(&smem_wf16[r_loc][g_loc * 32]);
        record_u4_secded72<true>(wa, e32 & 0xFFFFu, can);
        decode4_i8_to_h2(wa.x, dst[0], dst[1]);
        decode4_i8_to_h2(wa.y, dst[2], dst[3]);
        decode4_i8_to_h2(wa.z, dst[4], dst[5]);
        decode4_i8_to_h2(wa.w, dst[6], dst[7]);
        record_u4_secded72<true>(wb, e32 >> 16, can);
        decode4_i8_to_h2(wb.x, dst[8], dst[9]);
        decode4_i8_to_h2(wb.y, dst[10], dst[11]);
        decode4_i8_to_h2(wb.z, dst[12], dst[13]);
        decode4_i8_to_h2(wb.w, dst[14], dst[15]);
        const int kl = tid >> 1, b8 = (tid & 1) * 8, k_glob = g0 * 32 + kl;
        if (k_glob < min(K, g_end * 32)) {
            *reinterpret_cast<uint4*>(&smem_x_hi[kl][b8]) = __ldg(reinterpret_cast<const uint4*>(x_hi_T + int64_t(k_glob) * 16 + b8));
            *reinterpret_cast<uint4*>(&smem_x_lo[kl][b8]) = __ldg(reinterpret_cast<const uint4*>(x_lo_T + int64_t(k_glob) * 16 + b8));
        }
        __syncthreads();
        #pragma unroll
        for (int gl = 0; gl < 2; ++gl) {
            if (g0 + gl >= g_end) break;
            float ga0[4] = {0,0,0,0}, ga1[4] = {0,0,0,0};
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int ko = gl * 32 + ks * 16;
                uint32_t ra0[4], ra1[4], rbh[2], rbl[2];
                ldmatrix_x4(ra0, static_cast<uint32_t>(__cvta_generic_to_shared(&smem_wf16[wm * 32 +  0 + (lane & 15)][ko + ((lane >> 4) * 8)])));
                ldmatrix_x4(ra1, static_cast<uint32_t>(__cvta_generic_to_shared(&smem_wf16[wm * 32 + 16 + (lane & 15)][ko + ((lane >> 4) * 8)])));
                const int br = ko + (lane & 15);
                ldmatrix_x2_trans(rbh, static_cast<uint32_t>(__cvta_generic_to_shared(&smem_x_hi[br][wn * 8])));
                ldmatrix_x2_trans(rbl, static_cast<uint32_t>(__cvta_generic_to_shared(&smem_x_lo[br][wn * 8])));
                mma_m16n8k16_f16(ga0, ra0, rbh, ga0); mma_m16n8k16_f16(ga0, ra0, rbl, ga0);
                mma_m16n8k16_f16(ga1, ra1, rbh, ga1); mma_m16n8k16_f16(ga1, ra1, rbl, ga1);
            }
            const int mr = wm * 32 + (lane >> 2);
            const float s0 = smem_sc[mr + 0][gl], s1 = smem_sc[mr + 8][gl], s2 = smem_sc[mr + 16][gl], s3 = smem_sc[mr + 24][gl];
            acc0[0] = fmaf(ga0[0], s0, acc0[0]); acc0[1] = fmaf(ga0[1], s0, acc0[1]);
            acc0[2] = fmaf(ga0[2], s1, acc0[2]); acc0[3] = fmaf(ga0[3], s1, acc0[3]);
            acc1[0] = fmaf(ga1[0], s2, acc1[0]); acc1[1] = fmaf(ga1[1], s2, acc1[1]);
            acc1[2] = fmaf(ga1[2], s3, acc1[2]); acc1[3] = fmaf(ga1[3], s3, acc1[3]);
        }
        __syncthreads();
    }
    const int r0 = cta_row0 + wm * 32 + (lane >> 2), c0 = wn * 8 + (lane & 3) * 2;
    const int64_t sp_off = int64_t(sp) * B * M;
    auto st2 = [&](int r, float v0, float v1) {
        if (r < M) {
            if constexpr (SPLIT_K == 1) {
                if (c0 + 0 < B) y_part[sp_off + int64_t(c0 + 0) * M + r] = (softcap > 0.0f) ? (softcap * tanhf(v0 / softcap)) : v0;
                if (c0 + 1 < B) y_part[sp_off + int64_t(c0 + 1) * M + r] = (softcap > 0.0f) ? (softcap * tanhf(v1 / softcap)) : v1;
            } else {
                if (c0 + 0 < B) y_part[sp_off + int64_t(c0 + 0) * M + r] = v0;
                if (c0 + 1 < B) y_part[sp_off + int64_t(c0 + 1) * M + r] = v1;
            }
        }
    };
    st2(r0 + 0, acc0[0], acc0[1]); st2(r0 + 8, acc0[2], acc0[3]);
    st2(r0 + 16, acc1[0], acc1[1]); st2(r0 + 24, acc1[2], acc1[3]);
}

__global__ __launch_bounds__(128, 10)
void gemm_b16_hmma_64x16_k64_pair_v4_sm86(
    const __half* __restrict__ x_hi_T, const __half* __restrict__ x_lo_T,
    const uint4* __restrict__ w0_u4, const uint32_t* __restrict__ w0_se, float* __restrict__ y0,
    const uint4* __restrict__ w1_u4, const uint32_t* __restrict__ w1_se, float* __restrict__ y1,
    HoloSphereRazorCanary64* can, int B, int M_each, int K
) {
    __shared__ __half smem_wf16[64][72];
    __shared__ float smem_sc[64][2];
    __shared__ __half smem_x_hi[64][24];
    __shared__ __half smem_x_lo[64][24];
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, wm = wid >> 1, wn = wid & 1;
    const int cta_row0 = blockIdx.x * 64, n_grp = K >> 5;
    const uint4* w_u4 = (blockIdx.y == 0) ? w0_u4 : w1_u4;
    const uint32_t* w_se = (blockIdx.y == 0) ? w0_se : w1_se;
    float* y_out = (blockIdx.y == 0) ? y0 : y1;
    float acc0[4] = {0,0,0,0}, acc1[4] = {0,0,0,0};
    #pragma unroll 1
    for (int g0 = 0; g0 < n_grp; g0 += 2) {
        const int r_loc = tid >> 1, g_loc = tid & 1, r_glob = cta_row0 + r_loc, g_glob = g0 + g_loc;
        const bool act = (r_glob < M_each) && (g_glob < n_grp);
        const int64_t idx = act ? (int64_t(r_glob) * n_grp + g_glob) : 0LL;
        uint4 wv = act ? __ldg(&w_u4[idx]) : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t se = act ? __ldg(&w_se[idx]) : 0u;
        record_u4_secded72<false>(wv, se >> 16, can);
        const uint16_t sc_u16 = static_cast<uint16_t>(se & 0xFFFFu);
        smem_sc[r_loc][g_loc] = act ? __half2float(*reinterpret_cast<const __half*>(&sc_u16)) : 0.0f;
        uint32_t h0[4], h1[4], h2[4], h3[4];
        decode8_to_h2(wv.x, h0); decode8_to_h2(wv.y, h1); decode8_to_h2(wv.z, h2); decode8_to_h2(wv.w, h3);
        uint32_t* dst = reinterpret_cast<uint32_t*>(&smem_wf16[r_loc][g_loc * 32]);
        dst[0]=h0[0]; dst[1]=h0[1]; dst[2]=h0[2]; dst[3]=h0[3];
        dst[4]=h1[0]; dst[5]=h1[1]; dst[6]=h1[2]; dst[7]=h1[3];
        dst[8]=h2[0]; dst[9]=h2[1]; dst[10]=h2[2]; dst[11]=h2[3];
        dst[12]=h3[0]; dst[13]=h3[1]; dst[14]=h3[2]; dst[15]=h3[3];
        const int kl = tid >> 1, b8 = (tid & 1) * 8, k_glob = g0 * 32 + kl;
        if (k_glob < K) {
            *reinterpret_cast<uint4*>(&smem_x_hi[kl][b8]) = __ldg(reinterpret_cast<const uint4*>(x_hi_T + int64_t(k_glob) * 16 + b8));
            *reinterpret_cast<uint4*>(&smem_x_lo[kl][b8]) = __ldg(reinterpret_cast<const uint4*>(x_lo_T + int64_t(k_glob) * 16 + b8));
        }
        __syncthreads();
        #pragma unroll
        for (int gl = 0; gl < 2; ++gl) {
            if (g0 + gl >= n_grp) break;
            float ga0[4] = {0,0,0,0}, ga1[4] = {0,0,0,0};
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int ko = gl * 32 + ks * 16;
                uint32_t ra0[4], ra1[4], rbh[2], rbl[2];
                ldmatrix_x4(ra0, static_cast<uint32_t>(__cvta_generic_to_shared(&smem_wf16[wm * 32 +  0 + (lane & 15)][ko + ((lane >> 4) * 8)])));
                ldmatrix_x4(ra1, static_cast<uint32_t>(__cvta_generic_to_shared(&smem_wf16[wm * 32 + 16 + (lane & 15)][ko + ((lane >> 4) * 8)])));
                const int br = ko + (lane & 15);
                ldmatrix_x2_trans(rbh, static_cast<uint32_t>(__cvta_generic_to_shared(&smem_x_hi[br][wn * 8])));
                ldmatrix_x2_trans(rbl, static_cast<uint32_t>(__cvta_generic_to_shared(&smem_x_lo[br][wn * 8])));
                mma_m16n8k16_f16(ga0, ra0, rbh, ga0); mma_m16n8k16_f16(ga0, ra0, rbl, ga0);
                mma_m16n8k16_f16(ga1, ra1, rbh, ga1); mma_m16n8k16_f16(ga1, ra1, rbl, ga1);
            }
            const int mr = wm * 32 + (lane >> 2);
            const float s0 = smem_sc[mr + 0][gl], s1 = smem_sc[mr + 8][gl], s2 = smem_sc[mr + 16][gl], s3 = smem_sc[mr + 24][gl];
            acc0[0] = fmaf(ga0[0], s0, acc0[0]); acc0[1] = fmaf(ga0[1], s0, acc0[1]);
            acc0[2] = fmaf(ga0[2], s1, acc0[2]); acc0[3] = fmaf(ga0[3], s1, acc0[3]);
            acc1[0] = fmaf(ga1[0], s2, acc1[0]); acc1[1] = fmaf(ga1[1], s2, acc1[1]);
            acc1[2] = fmaf(ga1[2], s3, acc1[2]); acc1[3] = fmaf(ga1[3], s3, acc1[3]);
        }
        __syncthreads();
    }
    const int r0 = cta_row0 + wm * 32 + (lane >> 2), c0 = wn * 8 + (lane & 3) * 2;
    auto st2 = [&](int r, float v0, float v1) {
        if (r < M_each) {
            if (c0 + 0 < B) y_out[int64_t(c0 + 0) * M_each + r] = v0;
            if (c0 + 1 < B) y_out[int64_t(c0 + 1) * M_each + r] = v1;
        }
    };
    st2(r0 + 0, acc0[0], acc0[1]); st2(r0 + 8, acc0[2], acc0[3]);
    st2(r0 + 16, acc1[0], acc1[1]); st2(r0 + 24, acc1[2], acc1[3]);
}

__global__ __launch_bounds__(128, 10)
void gemm_b16_hmma_64x16_k64_qkv_v4_sm86(
    const __half* __restrict__ x_hi_T, const __half* __restrict__ x_lo_T,
    const uint4* __restrict__ wq_u4, const uint32_t* __restrict__ wq_se, int Mq, float* __restrict__ yq,
    const uint4* __restrict__ wk_u4, const uint32_t* __restrict__ wk_se, int Mk, float* __restrict__ yk,
    const uint4* __restrict__ wv_u4, const uint32_t* __restrict__ wv_se, int Mv, float* __restrict__ yv,
    HoloSphereRazorCanary64* can, int B, int K
) {
    __shared__ __half smem_wf16[64][72];
    __shared__ float smem_sc[64][2];
    __shared__ __half smem_x_hi[64][24];
    __shared__ __half smem_x_lo[64][24];
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, wm = wid >> 1, wn = wid & 1;
    const int q_blks = (Mq + 63) / 64, k_blks = (Mk + 63) / 64;
    const uint4* w_u4; const uint32_t* w_se; float* y_out; int M_loc, loc_blk;
    if (blockIdx.x < q_blks) { w_u4 = wq_u4; w_se = wq_se; y_out = yq; M_loc = Mq; loc_blk = blockIdx.x; }
    else if (blockIdx.x < q_blks + k_blks) { w_u4 = wk_u4; w_se = wk_se; y_out = yk; M_loc = Mk; loc_blk = blockIdx.x - q_blks; }
    else { w_u4 = wv_u4; w_se = wv_se; y_out = yv; M_loc = Mv; loc_blk = blockIdx.x - q_blks - k_blks; }
    const int cta_row0 = loc_blk * 64, n_grp = K >> 5;
    float acc0[4] = {0,0,0,0}, acc1[4] = {0,0,0,0};
    #pragma unroll 1
    for (int g0 = 0; g0 < n_grp; g0 += 2) {
        const int r_loc = tid >> 1, g_loc = tid & 1, r_glob = cta_row0 + r_loc, g_glob = g0 + g_loc;
        const bool act = (r_glob < M_loc) && (g_glob < n_grp);
        const int64_t idx = act ? (int64_t(r_glob) * n_grp + g_glob) : 0LL;
        uint4 wv = act ? __ldg(&w_u4[idx]) : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t se = act ? __ldg(&w_se[idx]) : 0u;
        record_u4_secded72<false>(wv, se >> 16, can);
        const uint16_t sc_u16 = static_cast<uint16_t>(se & 0xFFFFu);
        smem_sc[r_loc][g_loc] = act ? __half2float(*reinterpret_cast<const __half*>(&sc_u16)) : 0.0f;
        uint32_t h0[4], h1[4], h2[4], h3[4];
        decode8_to_h2(wv.x, h0); decode8_to_h2(wv.y, h1); decode8_to_h2(wv.z, h2); decode8_to_h2(wv.w, h3);
        uint32_t* dst = reinterpret_cast<uint32_t*>(&smem_wf16[r_loc][g_loc * 32]);
        dst[0]=h0[0]; dst[1]=h0[1]; dst[2]=h0[2]; dst[3]=h0[3];
        dst[4]=h1[0]; dst[5]=h1[1]; dst[6]=h1[2]; dst[7]=h1[3];
        dst[8]=h2[0]; dst[9]=h2[1]; dst[10]=h2[2]; dst[11]=h2[3];
        dst[12]=h3[0]; dst[13]=h3[1]; dst[14]=h3[2]; dst[15]=h3[3];
        const int kl = tid >> 1, b8 = (tid & 1) * 8, k_glob = g0 * 32 + kl;
        if (k_glob < K) {
            *reinterpret_cast<uint4*>(&smem_x_hi[kl][b8]) = __ldg(reinterpret_cast<const uint4*>(x_hi_T + int64_t(k_glob) * 16 + b8));
            *reinterpret_cast<uint4*>(&smem_x_lo[kl][b8]) = __ldg(reinterpret_cast<const uint4*>(x_lo_T + int64_t(k_glob) * 16 + b8));
        }
        __syncthreads();
        #pragma unroll
        for (int gl = 0; gl < 2; ++gl) {
            if (g0 + gl >= n_grp) break;
            float ga0[4] = {0,0,0,0}, ga1[4] = {0,0,0,0};
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int ko = gl * 32 + ks * 16;
                uint32_t ra0[4], ra1[4], rbh[2], rbl[2];
                ldmatrix_x4(ra0, static_cast<uint32_t>(__cvta_generic_to_shared(&smem_wf16[wm * 32 +  0 + (lane & 15)][ko + ((lane >> 4) * 8)])));
                ldmatrix_x4(ra1, static_cast<uint32_t>(__cvta_generic_to_shared(&smem_wf16[wm * 32 + 16 + (lane & 15)][ko + ((lane >> 4) * 8)])));
                const int br = ko + (lane & 15);
                ldmatrix_x2_trans(rbh, static_cast<uint32_t>(__cvta_generic_to_shared(&smem_x_hi[br][wn * 8])));
                ldmatrix_x2_trans(rbl, static_cast<uint32_t>(__cvta_generic_to_shared(&smem_x_lo[br][wn * 8])));
                mma_m16n8k16_f16(ga0, ra0, rbh, ga0); mma_m16n8k16_f16(ga0, ra0, rbl, ga0);
                mma_m16n8k16_f16(ga1, ra1, rbh, ga1); mma_m16n8k16_f16(ga1, ra1, rbl, ga1);
            }
            const int mr = wm * 32 + (lane >> 2);
            const float s0 = smem_sc[mr + 0][gl], s1 = smem_sc[mr + 8][gl], s2 = smem_sc[mr + 16][gl], s3 = smem_sc[mr + 24][gl];
            acc0[0] = fmaf(ga0[0], s0, acc0[0]); acc0[1] = fmaf(ga0[1], s0, acc0[1]);
            acc0[2] = fmaf(ga0[2], s1, acc0[2]); acc0[3] = fmaf(ga0[3], s1, acc0[3]);
            acc1[0] = fmaf(ga1[0], s2, acc1[0]); acc1[1] = fmaf(ga1[1], s2, acc1[1]);
            acc1[2] = fmaf(ga1[2], s3, acc1[2]); acc1[3] = fmaf(ga1[3], s3, acc1[3]);
        }
        __syncthreads();
    }
    const int r0 = cta_row0 + wm * 32 + (lane >> 2), c0 = wn * 8 + (lane & 3) * 2;
    auto st2 = [&](int r, float v0, float v1) {
        if (r < M_loc) {
            if (c0 + 0 < B) y_out[int64_t(c0 + 0) * M_loc + r] = v0;
            if (c0 + 1 < B) y_out[int64_t(c0 + 1) * M_loc + r] = v1;
        }
    };
    st2(r0 + 0, acc0[0], acc0[1]); st2(r0 + 8, acc0[2], acc0[3]);
    st2(r0 + 16, acc1[0], acc1[1]); st2(r0 + 24, acc1[2], acc1[3]);
}

// ----------------------------------------------------------------------------
// Guarded BF16 / FP32 KV Write & Attention Kernels (pos < 0 || pos >= T_ctx_cap)
// ----------------------------------------------------------------------------

__global__ __launch_bounds__(128, 11)
void qkv_norm_rope_kv_write_v4_sm86(
    float* __restrict__ q_buf, const float* __restrict__ k_proj, const float* __restrict__ v_proj,
    const float* __restrict__ q_norm_w, const float* __restrict__ k_norm_w, const float* __restrict__ inv_freq,
    void* __restrict__ k_cache, void* __restrict__ v_cache, const int32_t* __restrict__ d_pos,
    HoloSphereRazorCanary64* can,
    int B, int n_heads, int n_kv_heads, int hd, int T_cap, int T_ctx_cap, float eps, int is_shared, int kv_is_bf16
) {
    __shared__ float smem[512 + 4];
    const int slot = blockIdx.x, b = blockIdx.y, tid = threadIdx.x, half_hd = hd >> 1, pos = d_pos[b];
    if (pos < 0 || pos >= T_ctx_cap) {
        if (tid == 0 && can) { atomicAdd(&can->kv_oob_cnt, 1u); atomicOr(&can->poisoned, 1u); }
        return;
    }
    if (slot < n_heads) {
        float* qh = q_buf + (int64_t(b) * n_heads + slot) * hd;
        float ss = 0.0f;
        for (int d = tid; d < hd; d += 128) { const float v = qh[d]; smem[4 + d] = v; ss = fmaf(v, v, ss); }
        const float inv = float(1.0 / sqrt(double(tree_reduce_128_sm86(ss, smem)) / double(hd) + double(eps)));
        for (int i = tid; i < half_hd; i += 128) {
            const float x0 = smem[4 + i] * inv * q_norm_w[i], x1 = smem[4 + i + half_hd] * inv * q_norm_w[i + half_hd];
            float sn = 0.0f, cs = 1.0f;
            const float f = inv_freq[i];
            if (f != 0.0f) sincosf(float(pos) * f, &sn, &cs);
            qh[i] = fmaf(x0, cs, -x1 * sn);
            qh[i + half_hd] = fmaf(x1, cs, x0 * sn);
        }
    } else if (!is_shared && slot == n_heads) {
        const int ts = pos % T_cap;
        for (int kv = 0; kv < n_kv_heads; ++kv) {
            const float* kp = k_proj + (int64_t(b) * n_kv_heads + kv) * hd;
            const int64_t k_off = ((int64_t(b) * T_cap + ts) * n_kv_heads + kv) * hd;
            float ss = 0.0f;
            for (int d = tid; d < hd; d += 128) { const float v = kp[d]; smem[4 + d] = v; ss = fmaf(v, v, ss); }
            const float inv = float(1.0 / sqrt(double(tree_reduce_128_sm86(ss, smem)) / double(hd) + double(eps)));
            for (int i = tid; i < half_hd; i += 128) {
                const float x0 = smem[4 + i] * inv * k_norm_w[i], x1 = smem[4 + i + half_hd] * inv * k_norm_w[i + half_hd];
                float sn = 0.0f, cs = 1.0f;
                const float f = inv_freq[i];
                if (f != 0.0f) sincosf(float(pos) * f, &sn, &cs);
                const float k0 = fmaf(x0, cs, -x1 * sn), k1 = fmaf(x1, cs, x0 * sn);
                if (kv_is_bf16) {
                    uint16_t* kd = reinterpret_cast<uint16_t*>(k_cache) + k_off;
                    const __nv_bfloat16 b0 = __float2bfloat16(k0), b1 = __float2bfloat16(k1);
                    kd[i] = *reinterpret_cast<const uint16_t*>(&b0);
                    kd[i + half_hd] = *reinterpret_cast<const uint16_t*>(&b1);
                } else {
                    float* kd = reinterpret_cast<float*>(k_cache) + k_off;
                    kd[i] = k0; kd[i + half_hd] = k1;
                }
            }
            __syncthreads();
        }
    } else if (!is_shared && slot == n_heads + 1) {
        const int ts = pos % T_cap;
        for (int kv = 0; kv < n_kv_heads; ++kv) {
            const float* vp = v_proj + (int64_t(b) * n_kv_heads + kv) * hd;
            const int64_t v_off = ((int64_t(b) * T_cap + ts) * n_kv_heads + kv) * hd;
            float ss = 0.0f;
            for (int d = tid; d < hd; d += 128) { const float v = vp[d]; smem[4 + d] = v; ss = fmaf(v, v, ss); }
            const float inv = float(1.0 / sqrt(double(tree_reduce_128_sm86(ss, smem)) / double(hd) + double(eps)));
            for (int d = tid; d < hd; d += 128) {
                const float vv = smem[4 + d] * inv;
                if (kv_is_bf16) {
                    const __nv_bfloat16 b0 = __float2bfloat16(vv);
                    reinterpret_cast<uint16_t*>(v_cache)[v_off + d] = *reinterpret_cast<const uint16_t*>(&b0);
                } else {
                    reinterpret_cast<float*>(v_cache)[v_off + d] = vv;
                }
            }
            __syncthreads();
        }
    }
}

template<int SPLIT_T>
__global__ __launch_bounds__(128, 10)
void attention_kv_split_v4_sm86(
    const float* __restrict__ q_buf, const void* __restrict__ k_cache, const void* __restrict__ v_cache,
    float* __restrict__ out_part, float* __restrict__ m_part, float* __restrict__ l_part,
    const int32_t* __restrict__ d_pos, HoloSphereRazorCanary64* can,
    int B, int n_heads, int n_kv_heads, int hd, int T_cap, int T_ctx_cap, int sliding_win, int kv_is_bf16
) {
    __shared__ float smem_q[512], smem_m[4], smem_l[4], smem_v[4][512];
    const int h = blockIdx.x, b = blockIdx.y % B, sp = blockIdx.y / B;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int kv_h = h / (n_heads / n_kv_heads), pos = d_pos[b];
    if (pos < 0 || pos >= T_ctx_cap) {
        if (tid == 0 && can) { atomicAdd(&can->kv_oob_cnt, 1u); atomicOr(&can->poisoned, 1u); }
        return;
    }
    const int t0 = (sliding_win > 0 && pos + 1 > sliding_win) ? (pos + 1 - sliding_win) : 0;
    const int t_per = ((pos + 1 - t0) + SPLIT_T - 1) / SPLIT_T;
    const int t_beg = t0 + sp * t_per, t_end = min(pos + 1, t_beg + t_per);

    const float* qh = q_buf + (int64_t(b) * n_heads + h) * hd;
    for (int d = tid; d < hd; d += 128) smem_q[d] = __ldg(&qh[d]);
    __syncthreads();

    float ov[16];
    #pragma unroll
    for (int s = 0; s < 16; ++s) ov[s] = 0.0f;
    float wm = -1e30f, wl = 0.0f;
    const int t_stride = n_kv_heads * hd;

    for (int t = t_beg + wid; t < t_end; t += 4) {
        const int ts = t % T_cap;
        const int64_t kv_off = (int64_t(b) * T_cap + ts) * t_stride + int64_t(kv_h) * hd;
        float dot = 0.0f;
        #pragma unroll
        for (int s = 0; s < 16; ++s) {
            const int d = s * 32 + lane;
            if (d < hd) {
                float kv;
                if (kv_is_bf16) {
                    const uint16_t kb = __ldg(reinterpret_cast<const uint16_t*>(k_cache) + kv_off + d);
                    kv = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&kb));
                } else {
                    kv = __ldg(reinterpret_cast<const float*>(k_cache) + kv_off + d);
                }
                dot = fmaf(smem_q[d], kv, dot);
            }
        }
        #pragma unroll
        for (int m = 16; m >= 1; m >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, m);
        const float mn = fmaxf(wm, dot), al = (wl > 0.0f) ? expf(wm - mn) : 0.0f, p = expf(dot - mn);
        wl = wl * al + p; wm = mn;
        #pragma unroll
        for (int s = 0; s < 16; ++s) {
            const int d = s * 32 + lane;
            if (d < hd) {
                float vv;
                if (kv_is_bf16) {
                    const uint16_t vb = __ldg(reinterpret_cast<const uint16_t*>(v_cache) + kv_off + d);
                    vv = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&vb));
                } else {
                    vv = __ldg(reinterpret_cast<const float*>(v_cache) + kv_off + d);
                }
                ov[s] = fmaf(p, vv, ov[s] * al);
            }
        }
    }
    if (lane == 0) { smem_m[wid] = wm; smem_l[wid] = wl; }
    __syncthreads();
    float ma = smem_m[0];
    #pragma unroll
    for (int w = 1; w < 4; ++w) ma = fmaxf(ma, smem_m[w]);
    float la = 0.0f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) if (smem_l[w] > 0.0f) la += smem_l[w] * expf(smem_m[w] - ma);
    const float ms = (wl > 0.0f) ? expf(wm - ma) : 0.0f;
    #pragma unroll
    for (int s = 0; s < 16; ++s) { const int d = s * 32 + lane; if (d < hd) smem_v[wid][d] = ov[s] * ms; }
    __syncthreads();

    if constexpr (SPLIT_T == 1) {
        float* oh = out_part + (int64_t(b) * n_heads + h) * hd;
        const float inv_l = (la > 0.0f) ? (1.0f / la) : 0.0f;
        for (int d = tid; d < hd; d += 128) oh[d] = ((smem_v[0][d] + smem_v[1][d]) + (smem_v[2][d] + smem_v[3][d])) * inv_l;
    } else {
        float* oh = out_part + ((int64_t(sp) * B + b) * n_heads + h) * hd;
        for (int d = tid; d < hd; d += 128) oh[d] = (smem_v[0][d] + smem_v[1][d]) + (smem_v[2][d] + smem_v[3][d]);
        if (tid == 0) { m_part[(sp * B + b) * n_heads + h] = ma; l_part[(sp * B + b) * n_heads + h] = la; }
    }
}

template<int SPLIT_T, int ROT_MODE>
__global__ __launch_bounds__(128, 10)
void attention_merge_rot_q22_fast_sm86(
    const float* __restrict__ out_part, const float* __restrict__ m_part, const float* __restrict__ l_part,
    int4* __restrict__ x_hm4, int2* __restrict__ x_lo2, float* __restrict__ x_sc, int32_t* __restrict__ x_sumq,
    int B, int n_heads, int hd
) {
    __shared__ int8_t sm_b[4][3][32];
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, b = blockIdx.y, g = blockIdx.x * 4 + wid;
    const int D = n_heads * hd, n_grp = D >> 5;
    if (g >= n_grp || b >= B) return;
    const int idx = g * 32 + lane, h = idx / hd;
    float ma = -1e30f;
    #pragma unroll 1
    for (int sp = 0; sp < SPLIT_T; ++sp) {
        const float ls = __ldg(&l_part[(sp * B + b) * n_heads + h]);
        if (ls > 0.0f) ma = fmaxf(ma, __ldg(&m_part[(sp * B + b) * n_heads + h]));
    }
    double la = 0.0, acc = 0.0;
    #pragma unroll 1
    for (int sp = 0; sp < SPLIT_T; ++sp) {
        const float ls = __ldg(&l_part[(sp * B + b) * n_heads + h]);
        if (ls > 0.0f) {
            const float ms = __ldg(&m_part[(sp * B + b) * n_heads + h]);
            const double w = static_cast<double>(expf(ms - ma));
            la += static_cast<double>(ls) * w;
            acc += w * static_cast<double>(__ldg(&out_part[(int64_t(sp) * B + b) * D + idx]));
        }
    }
    const float xv = apply_rot_warp<ROT_MODE, false>((la > 0.0) ? static_cast<float>(acc / la) : 0.0f, lane);
    warp_quant22_smem_write(
        xv, g, wid, lane, sm_b,
        x_hm4 + int64_t(b) * (D >> 3), x_lo2 + int64_t(b) * (D >> 3),
        x_sc + int64_t(b) * n_grp, x_sumq + int64_t(b) * n_grp);
}

// ----------------------------------------------------------------------------
// H_16 x Had.16.3 (d=256, 98 B/head) & H_32 x Had.16.3 (d=512, 196 B/head)
// 3bK/3bV Compressed KV Kernels (Exact 49/16 = 3.0625 bpw, Zero Spill!)
// ----------------------------------------------------------------------------

__device__ __forceinline__ uint32_t quant3_index_dev(float yn) {
    uint32_t q = 0u;
    #pragma unroll
    for (uint32_t i = 0u; i < 7u; ++i) {
        q += (yn >= 0.5f * (c_kv_cent3[i] + c_kv_cent3[i + 1u])) ? 1u : 0u;
    }
    return q;
}

template<int HD>
__device__ __forceinline__ void hm_had163_fwd_smem_dev(
    float* sm_rot, uint32_t tid, const uint32_t* d_mask, const uint32_t* s_mask
) {
    constexpr int P = HD / 256;
    constexpr int M_H = HD / 16;
    constexpr float INV_S = (HD == 256) ? 0.0625f : 0.04419417382415922f;
    #pragma unroll
    for (int p = 0; p < P; ++p) {
        const uint32_t d = static_cast<uint32_t>(p * 256) + tid;
        if (((d_mask[d >> 5] >> (d & 31u)) & 1u) != 0u) sm_rot[d] = -sm_rot[d];
    }
    __syncthreads();
    float a[P];
    #pragma unroll
    for (int p = 0; p < P; ++p) {
        const uint32_t d = static_cast<uint32_t>(p * 256) + tid;
        const uint32_t blk = d >> 4, r = d & 15u;
        const uint16_t rm = d_had163_row_neg[r];
        float acc = 0.0f;
        #pragma unroll 4
        for (uint32_t c = 0u; c < 16u; ++c) {
            const float v = sm_rot[blk * 16u + c];
            acc += (((rm >> c) & 1u) != 0u) ? -v : v;
        }
        a[p] = (((s_mask[d >> 5] >> (d & 31u)) & 1u) != 0u) ? -acc : acc;
    }
    __syncthreads();
    #pragma unroll
    for (int p = 0; p < P; ++p) sm_rot[static_cast<uint32_t>(p * 256) + tid] = a[p];
    __syncthreads();
    float y[P];
    #pragma unroll
    for (int p = 0; p < P; ++p) {
        const uint32_t d = static_cast<uint32_t>(p * 256) + tid;
        const uint32_t blk = d >> 4, r = d & 15u;
        float acc = 0.0f;
        #pragma unroll 4
        for (uint32_t c = 0u; c < M_H; ++c) {
            const float v = sm_rot[c * 16u + r];
            acc += ((__popc(blk & c) & 1) != 0) ? -v : v;
        }
        y[p] = acc * INV_S;
    }
    __syncthreads();
    #pragma unroll
    for (int p = 0; p < P; ++p) sm_rot[static_cast<uint32_t>(p * 256) + tid] = y[p];
    __syncthreads();
}

template<int HD>
__device__ __forceinline__ void hm_had163_inv_smem_dev(
    float* sm_rot, uint32_t tid, const uint32_t* d_mask, const uint32_t* s_mask
) {
    constexpr int P = HD / 256;
    constexpr int M_H = HD / 16;
    constexpr float INV_S = (HD == 256) ? 0.0625f : 0.04419417382415922f;
    float a[P];
    #pragma unroll
    for (int p = 0; p < P; ++p) {
        const uint32_t d = static_cast<uint32_t>(p * 256) + tid;
        const uint32_t blk = d >> 4, r = d & 15u;
        float acc = 0.0f;
        #pragma unroll 4
        for (uint32_t c = 0u; c < M_H; ++c) {
            const float v = sm_rot[c * 16u + r];
            acc += ((__popc(blk & c) & 1) != 0) ? -v : v;
        }
        a[p] = (((s_mask[d >> 5] >> (d & 31u)) & 1u) != 0u) ? -acc : acc;
    }
    __syncthreads();
    #pragma unroll
    for (int p = 0; p < P; ++p) sm_rot[static_cast<uint32_t>(p * 256) + tid] = a[p];
    __syncthreads();
    float x[P];
    #pragma unroll
    for (int p = 0; p < P; ++p) {
        const uint32_t d = static_cast<uint32_t>(p * 256) + tid;
        const uint32_t blk = d >> 4, r = d & 15u;
        const uint16_t cm = d_had163_col_neg[r];
        float acc = 0.0f;
        #pragma unroll 4
        for (uint32_t c = 0u; c < 16u; ++c) {
            const float v = sm_rot[blk * 16u + c];
            acc += (((cm >> c) & 1u) != 0u) ? -v : v;
        }
        const float xv = (((d_mask[d >> 5] >> (d & 31u)) & 1u) != 0u) ? -acc : acc;
        x[p] = xv * INV_S;
    }
    __syncthreads();
    #pragma unroll
    for (int p = 0; p < P; ++p) sm_rot[static_cast<uint32_t>(p * 256) + tid] = x[p];
    __syncthreads();
}

template<int HD>
__device__ __forceinline__ void quantize_pack_3b_head_dev(
    float* sm_rot, uint8_t* sm_q, float* sm_w, uint32_t tid, uint8_t* dst_head
) {
    constexpr int P = HD / 256;
    constexpr int N_G8 = HD / 8;
    float y2_part = 0.0f;
    #pragma unroll
    for (int p = 0; p < P; ++p) {
        const float yv = sm_rot[p * 256 + tid];
        y2_part = fmaf(yv, yv, y2_part);
    }
    const float y2 = tree_reduce_256_sm86(y2_part, sm_w);
    float s = fmaxf(sqrtf(y2 / static_cast<float>(HD)), 1.0e-8f);
    #pragma unroll 1
    for (int it = 0; it < 2; ++it) {
        float num_p = 0.0f, den_p = 0.0f;
        #pragma unroll
        for (int p = 0; p < P; ++p) {
            const float yv = sm_rot[p * 256 + tid];
            const float cv = c_kv_cent3[quant3_index_dev(yv / fmaxf(s, 1.0e-8f))];
            num_p = fmaf(yv, cv, num_p);
            den_p = fmaf(cv, cv, den_p);
        }
        const float num = tree_reduce_256_sm86(num_p, sm_w);
        const float den = fmaxf(tree_reduce_256_sm86(den_p, sm_w), 1.0e-8f);
        s = fmaxf(num / den, 1.0e-8f);
    }
    float s_q = (y2 > 0.0f) ? s : 0.0f;
    if constexpr (HD == 256) {
        const __half h_sc = __float2half(s_q);
        const uint16_t sc_u16 = *reinterpret_cast<const uint16_t*>(&h_sc);
        s_q = __half2float(h_sc);
        if (tid == 0u) *reinterpret_cast<uint16_t*>(dst_head + 96) = sc_u16;
    } else {
        if (tid == 0u) *reinterpret_cast<float*>(dst_head + 192) = s_q;
    }
    const float inv_sq = (s_q > 0.0f) ? (1.0f / s_q) : 0.0f;
    #pragma unroll
    for (int p = 0; p < P; ++p) {
        const uint32_t d = static_cast<uint32_t>(p * 256) + tid;
        sm_q[d] = static_cast<uint8_t>(quant3_index_dev(sm_rot[d] * inv_sq));
    }
    __syncthreads();
    if (tid < static_cast<uint32_t>(N_G8)) {
        const uint32_t g = tid * 8u;
        const uint32_t b24 = static_cast<uint32_t>(sm_q[g + 0u])
            | (static_cast<uint32_t>(sm_q[g + 1u]) << 3)
            | (static_cast<uint32_t>(sm_q[g + 2u]) << 6)
            | (static_cast<uint32_t>(sm_q[g + 3u]) << 9)
            | (static_cast<uint32_t>(sm_q[g + 4u]) << 12)
            | (static_cast<uint32_t>(sm_q[g + 5u]) << 15)
            | (static_cast<uint32_t>(sm_q[g + 6u]) << 18)
            | (static_cast<uint32_t>(sm_q[g + 7u]) << 21);
        dst_head[tid * 3u + 0u] = static_cast<uint8_t>(b24 & 0xFFu);
        dst_head[tid * 3u + 1u] = static_cast<uint8_t>((b24 >> 8) & 0xFFu);
        dst_head[tid * 3u + 2u] = static_cast<uint8_t>((b24 >> 16) & 0xFFu);
    }
    __syncthreads();
}

template<int HD>
__global__ __launch_bounds__(256, 6)
void qkv_norm_rope_kv_write_3b3b_sm86(
    float* __restrict__ q_buf, const float* __restrict__ k_proj, const float* __restrict__ v_proj,
    const float* __restrict__ q_norm_w, const float* __restrict__ k_norm_w, const float* __restrict__ inv_freq,
    uint8_t* __restrict__ k_cache, uint8_t* __restrict__ v_cache, const int32_t* __restrict__ d_pos,
    HoloSphereRazorCanary64* can,
    int B, int n_heads, int n_kv_heads, int kv_slot, int T_cap, int T_ctx_cap, float eps, int is_shared
) {
    __shared__ float sm_rot[HD];
    __shared__ float sm_w[8];
    __shared__ uint8_t sm_q[HD];
    constexpr int HALF_HD = HD / 2;
    constexpr uint32_t HEAD_BYTES = (HD == 256) ? KV_SLID_3B_HEAD_BYTES : KV_FULL_3B_HEAD_BYTES;
    const int slot = blockIdx.x, b = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const int pos = d_pos[b];
    if (pos < 0 || pos >= T_ctx_cap) {
        if (tid == 0u && can) { atomicAdd(&can->kv_oob_cnt, 1u); atomicOr(&can->poisoned, 1u); }
        return;
    }
    if (slot < n_heads) {
        float* qh = q_buf + (int64_t(b) * n_heads + slot) * HD;
        float ss = 0.0f;
        for (int d = int(tid); d < HD; d += 256) { const float v = qh[d]; sm_rot[d] = v; ss = fmaf(v, v, ss); }
        const float inv = float(1.0 / sqrt(double(tree_reduce_256_sm86(ss, sm_w)) / double(HD) + double(eps)));
        for (int i = int(tid); i < HALF_HD; i += 256) {
            const float x0 = sm_rot[i] * inv * q_norm_w[i], x1 = sm_rot[i + HALF_HD] * inv * q_norm_w[i + HALF_HD];
            float sn = 0.0f, cs = 1.0f;
            const float f = inv_freq[i];
            if (f != 0.0f) sincosf(float(pos) * f, &sn, &cs);
            qh[i] = fmaf(x0, cs, -x1 * sn);
            qh[i + HALF_HD] = fmaf(x1, cs, x0 * sn);
        }
    } else if (!is_shared && slot == n_heads) {
        const int ts = pos % T_cap;
        for (int kv = 0; kv < n_kv_heads; ++kv) {
            const float* kp = k_proj + (int64_t(b) * n_kv_heads + kv) * HD;
            float ss = 0.0f;
            for (int d = int(tid); d < HD; d += 256) { const float v = kp[d]; sm_rot[d] = v; ss = fmaf(v, v, ss); }
            const float inv = float(1.0 / sqrt(double(tree_reduce_256_sm86(ss, sm_w)) / double(HD) + double(eps)));
            __syncthreads();
            for (int i = int(tid); i < HALF_HD; i += 256) {
                const float x0 = sm_rot[i] * inv * k_norm_w[i], x1 = sm_rot[i + HALF_HD] * inv * k_norm_w[i + HALF_HD];
                float sn = 0.0f, cs = 1.0f;
                const float f = inv_freq[i];
                if (f != 0.0f) sincosf(float(pos) * f, &sn, &cs);
                sm_rot[i] = fmaf(x0, cs, -x1 * sn);
                sm_rot[i + HALF_HD] = fmaf(x1, cs, x0 * sn);
            }
            __syncthreads();
            hm_had163_fwd_smem_dev<HD>(sm_rot, tid, c_kv_k_dmask[kv_slot], c_kv_k_smask[kv_slot]);
            const int64_t k_off = ((int64_t(b) * T_cap + ts) * n_kv_heads + kv) * int64_t(HEAD_BYTES);
            quantize_pack_3b_head_dev<HD>(sm_rot, sm_q, sm_w, tid, k_cache + k_off);
        }
    } else if (!is_shared && slot == n_heads + 1) {
        const int ts = pos % T_cap;
        for (int kv = 0; kv < n_kv_heads; ++kv) {
            const float* vp = v_proj + (int64_t(b) * n_kv_heads + kv) * HD;
            float ss = 0.0f;
            for (int d = int(tid); d < HD; d += 256) { const float v = vp[d]; sm_rot[d] = v; ss = fmaf(v, v, ss); }
            const float inv = float(1.0 / sqrt(double(tree_reduce_256_sm86(ss, sm_w)) / double(HD) + double(eps)));
            __syncthreads();
            for (int d = int(tid); d < HD; d += 256) sm_rot[d] = sm_rot[d] * inv;
            __syncthreads();
            hm_had163_fwd_smem_dev<HD>(sm_rot, tid, c_kv_v_dmask[kv_slot], c_kv_v_smask[kv_slot]);
            const int64_t v_off = ((int64_t(b) * T_cap + ts) * n_kv_heads + kv) * int64_t(HEAD_BYTES);
            quantize_pack_3b_head_dev<HD>(sm_rot, sm_q, sm_w, tid, v_cache + v_off);
        }
    }
}

template<int SPLIT_T, int HD>
__global__ __launch_bounds__(256, 6)
void attention_kv_3b3b_split_sm86(
    const float* __restrict__ q_buf, const uint8_t* __restrict__ k_cache, const uint8_t* __restrict__ v_cache,
    float* __restrict__ out_part, float* __restrict__ m_part, float* __restrict__ l_part,
    const int32_t* __restrict__ d_pos, HoloSphereRazorCanary64* can,
    int B, int n_heads, int n_kv_heads, int kv_slot, int T_cap, int T_ctx_cap, int sliding_win
) {
    __shared__ float sm_rot[HD];
    __shared__ float sm_w[8];
    constexpr int P = HD / 256;
    constexpr uint32_t HEAD_BYTES = (HD == 256) ? KV_SLID_3B_HEAD_BYTES : KV_FULL_3B_HEAD_BYTES;
    const int h = blockIdx.x, b = blockIdx.y % B, sp = blockIdx.y / B;
    const uint32_t tid = threadIdx.x;
    const int kv_h = h / (n_heads / n_kv_heads), pos = d_pos[b];
    if (pos < 0 || pos >= T_ctx_cap) {
        if (tid == 0u && can) { atomicAdd(&can->kv_oob_cnt, 1u); atomicOr(&can->poisoned, 1u); }
        return;
    }
    const int t0 = (sliding_win > 0 && pos + 1 > sliding_win) ? (pos + 1 - sliding_win) : 0;
    const int t_per = ((pos + 1 - t0) + SPLIT_T - 1) / SPLIT_T;
    const int t_beg = t0 + sp * t_per, t_end = min(pos + 1, t_beg + t_per);

    const float* qh = q_buf + (int64_t(b) * n_heads + h) * HD;
    #pragma unroll
    for (int p = 0; p < P; ++p) sm_rot[p * 256 + tid] = __ldg(&qh[p * 256 + tid]);
    __syncthreads();
    hm_had163_fwd_smem_dev<HD>(sm_rot, tid, c_kv_k_dmask[kv_slot], c_kv_k_smask[kv_slot]);
    float q_rot[P], ov[P];
    #pragma unroll
    for (int p = 0; p < P; ++p) { q_rot[p] = sm_rot[p * 256 + tid]; ov[p] = 0.0f; }

    float wm = -1e30f, wl = 0.0f;
    const int64_t b_stride = int64_t(T_cap) * n_kv_heads * int64_t(HEAD_BYTES);
    const uint8_t* kc_b = k_cache + int64_t(b) * b_stride;
    const uint8_t* vc_b = v_cache + int64_t(b) * b_stride;

    #pragma unroll 1
    for (int t = t_beg; t < t_end; ++t) {
        const int ts = t % T_cap;
        const int64_t off = (int64_t(ts) * n_kv_heads + kv_h) * int64_t(HEAD_BYTES);
        const uint8_t* kp = kc_b + off;
        float sc_k;
        if constexpr (HD == 256) {
            const uint16_t u16 = __ldg(reinterpret_cast<const uint16_t*>(kp + 96));
            sc_k = __half2float(*reinterpret_cast<const __half*>(&u16));
        } else {
            sc_k = __ldg(reinterpret_cast<const float*>(kp + 192));
        }
        float dot_p = 0.0f;
        #pragma unroll
        for (int p = 0; p < P; ++p) {
            const uint32_t d = static_cast<uint32_t>(p * 256) + tid;
            const uint32_t g8 = d >> 3, sh3 = (d & 7u) * 3u;
            const uint32_t b24 = static_cast<uint32_t>(__ldg(&kp[g8 * 3u]))
                | (static_cast<uint32_t>(__ldg(&kp[g8 * 3u + 1u])) << 8)
                | (static_cast<uint32_t>(__ldg(&kp[g8 * 3u + 2u])) << 16);
            dot_p = fmaf(q_rot[p], c_kv_cent3[(b24 >> sh3) & 7u] * sc_k, dot_p);
        }
        const float dot = tree_reduce_256_sm86(dot_p, sm_w);
        const float mn = fmaxf(wm, dot), al = (wl > 0.0f) ? expf(wm - mn) : 0.0f, p_cur = expf(dot - mn);
        wl = wl * al + p_cur; wm = mn;

        const uint8_t* vp = vc_b + off;
        float sc_v;
        if constexpr (HD == 256) {
            const uint16_t u16 = __ldg(reinterpret_cast<const uint16_t*>(vp + 96));
            sc_v = __half2float(*reinterpret_cast<const __half*>(&u16));
        } else {
            sc_v = __ldg(reinterpret_cast<const float*>(vp + 192));
        }
        #pragma unroll
        for (int p = 0; p < P; ++p) {
            const uint32_t d = static_cast<uint32_t>(p * 256) + tid;
            const uint32_t g8 = d >> 3, sh3 = (d & 7u) * 3u;
            const uint32_t b24 = static_cast<uint32_t>(__ldg(&vp[g8 * 3u]))
                | (static_cast<uint32_t>(__ldg(&vp[g8 * 3u + 1u])) << 8)
                | (static_cast<uint32_t>(__ldg(&vp[g8 * 3u + 2u])) << 16);
            ov[p] = fmaf(p_cur, c_kv_cent3[(b24 >> sh3) & 7u] * sc_v, ov[p] * al);
        }
    }

    if constexpr (SPLIT_T == 1) {
        const float inv_l = (wl > 0.0f) ? (1.0f / wl) : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int p = 0; p < P; ++p) sm_rot[p * 256 + tid] = ov[p] * inv_l;
        __syncthreads();
        hm_had163_inv_smem_dev<HD>(sm_rot, tid, c_kv_v_dmask[kv_slot], c_kv_v_smask[kv_slot]);
        float* oh = out_part + (int64_t(b) * n_heads + h) * HD;
        #pragma unroll
        for (int p = 0; p < P; ++p) oh[p * 256 + tid] = sm_rot[p * 256 + tid];
    } else {
        float* oh = out_part + ((int64_t(sp) * B + b) * n_heads + h) * HD;
        #pragma unroll
        for (int p = 0; p < P; ++p) oh[p * 256 + tid] = ov[p];
        if (tid == 0u) { m_part[(sp * B + b) * n_heads + h] = wm; l_part[(sp * B + b) * n_heads + h] = wl; }
    }
}

template<int SPLIT_T, int HD>
__global__ __launch_bounds__(256, 6)
void attention_merge_3b3b_f32_sm86(
    const float* __restrict__ out_part, const float* __restrict__ m_part, const float* __restrict__ l_part,
    float* __restrict__ out_f32, int B, int n_heads, int kv_slot
) {
    __shared__ float sm_rot[HD];
    constexpr int P = HD / 256;
    const int h = blockIdx.x, b = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    float ma = -1e30f;
    #pragma unroll
    for (int sp = 0; sp < SPLIT_T; ++sp) {
        if (l_part[(sp * B + b) * n_heads + h] > 0.0f) ma = fmaxf(ma, m_part[(sp * B + b) * n_heads + h]);
    }
    double la = 0.0, acc[P];
    #pragma unroll
    for (int p = 0; p < P; ++p) acc[p] = 0.0;
    #pragma unroll
    for (int sp = 0; sp < SPLIT_T; ++sp) {
        const float ls = l_part[(sp * B + b) * n_heads + h];
        if (ls > 0.0f) {
            const double w = static_cast<double>(expf(m_part[(sp * B + b) * n_heads + h] - ma));
            la += static_cast<double>(ls) * w;
            const float* src = out_part + ((int64_t(sp) * B + b) * n_heads + h) * HD;
            #pragma unroll
            for (int p = 0; p < P; ++p) acc[p] += w * static_cast<double>(src[p * 256 + tid]);
        }
    }
    #pragma unroll
    for (int p = 0; p < P; ++p) sm_rot[p * 256 + tid] = (la > 0.0) ? static_cast<float>(acc[p] / la) : 0.0f;
    __syncthreads();
    hm_had163_inv_smem_dev<HD>(sm_rot, tid, c_kv_v_dmask[kv_slot], c_kv_v_smask[kv_slot]);
    float* dst = out_f32 + (int64_t(b) * n_heads + h) * HD;
    #pragma unroll
    for (int p = 0; p < P; ++p) dst[p * 256 + tid] = sm_rot[p * 256 + tid];
}

template<int HD>
__global__ __launch_bounds__(256, 6)
void selftest_hm_had163_roundtrip_sm86(
    const float* __restrict__ x_in, float* __restrict__ y_rot_out, float* __restrict__ x_rec_out, int kv_slot
) {
    __shared__ float sm_rot[HD];
    constexpr int P = HD / 256;
    const uint32_t tid = threadIdx.x;
    #pragma unroll
    for (int p = 0; p < P; ++p) sm_rot[p * 256 + tid] = x_in[p * 256 + tid];
    __syncthreads();
    hm_had163_fwd_smem_dev<HD>(sm_rot, tid, c_kv_k_dmask[kv_slot], c_kv_k_smask[kv_slot]);
    #pragma unroll
    for (int p = 0; p < P; ++p) y_rot_out[p * 256 + tid] = sm_rot[p * 256 + tid];
    hm_had163_inv_smem_dev<HD>(sm_rot, tid, c_kv_k_dmask[kv_slot], c_kv_k_smask[kv_slot]);
    #pragma unroll
    for (int p = 0; p < P; ++p) x_rec_out[p * 256 + tid] = sm_rot[p * 256 + tid];
}

// ----------------------------------------------------------------------------
// Argmax, IRIS Finalizer & Synthetic 128K Prefill Helpers
// ----------------------------------------------------------------------------

__global__ __launch_bounds__(128, 10)
void parallel_argmax_stage1_sm86(const float* __restrict__ logits, float* __restrict__ blk_val, int32_t* __restrict__ blk_idx, int V) {
    __shared__ float sv[4];
    __shared__ int32_t si[4];
    const int b = blockIdx.y;
    const float* lb = logits + int64_t(b) * V;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, start = blockIdx.x * 1024 + tid;
    float mv = -1e38f;
    int32_t mi = 0;
    for (int i = start; i < V; i += gridDim.x * 1024) {
        for (int u = 0; u < 8; ++u) {
            const int j = i + u * 128;
            if (j < V) { const float v = lb[j]; if (v > mv) { mv = v; mi = j; } }
        }
    }
    #pragma unroll
    for (int m = 16; m >= 1; m >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, mv, m);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, mi, m);
        if (ov > mv) { mv = ov; mi = oi; }
    }
    if (lane == 0) { sv[wid] = mv; si[wid] = mi; }
    __syncthreads();
    if (wid == 0 && lane < 4) {
        mv = sv[lane]; mi = si[lane];
        for (int m = 2; m >= 1; m >>= 1) {
            const float ov = __shfl_xor_sync(0xFu, mv, m);
            const int32_t oi = __shfl_xor_sync(0xFu, mi, m);
            if (ov > mv) { mv = ov; mi = oi; }
        }
        if (lane == 0) {
            const int out_idx = b * gridDim.x + blockIdx.x;
            blk_val[out_idx] = mv;
            blk_idx[out_idx] = mi;
        }
    }
}

__global__ __launch_bounds__(128, 10)
void parallel_argmax_stage2_sm86(const float* __restrict__ bv, const int32_t* __restrict__ bi, int32_t* __restrict__ out, int N) {
    __shared__ float sv[4];
    __shared__ int32_t si[4];
    const int b = blockIdx.y;
    const float* bvb = bv + int64_t(b) * N;
    const int32_t* bib = bi + int64_t(b) * N;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    float mv = -1e38f;
    int32_t mi = 0;
    for (int i = tid; i < N; i += 128) {
        const float v = bvb[i];
        if (v > mv) { mv = v; mi = bib[i]; }
    }
    #pragma unroll
    for (int m = 16; m >= 1; m >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, mv, m);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, mi, m);
        if (ov > mv) { mv = ov; mi = oi; }
    }
    if (lane == 0) { sv[wid] = mv; si[wid] = mi; }
    __syncthreads();
    if (wid == 0 && lane < 4) {
        mv = sv[lane]; mi = si[lane];
        for (int m = 2; m >= 1; m >>= 1) {
            const float ov = __shfl_xor_sync(0xFu, mv, m);
            const int32_t oi = __shfl_xor_sync(0xFu, mi, m);
            if (ov > mv) { mv = ov; mi = oi; }
        }
        if (lane == 0) out[b] = mi;
    }
}

__global__ __launch_bounds__(128, 8)
void iris_canary_finalize_sm86(const float* __restrict__ h_in, HoloSphereRazorCanary64* can, int B, int D) {
    __shared__ uint64_t sm_h[4];
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    uint64_t acc = 0ULL;
    for (int i = tid; i < B * D; i += 128) {
        const float v = h_in[i];
        uint32_t u; memcpy(&u, &v, 4);
        acc ^= uint64_t(u) * 0x9E3779B97F4A7C15ULL + uint64_t(i);
    }
    for (int m = 16; m >= 1; m >>= 1) acc ^= __shfl_xor_sync(0xFFFFFFFFu, acc, m);
    if (lane == 0) sm_h[wid] = acc;
    __syncthreads();
    if (tid == 0) {
        const uint64_t h = sm_h[0] ^ sm_h[1] ^ sm_h[2] ^ sm_h[3];
        uint64_t st = can->iris_state;
        auto mix = [](uint64_t s, uint64_t val) {
            s ^= val + 0x9E3779B97F4A7C15ULL + (s << 6) + (s >> 2);
            s *= 0xBF58476D1CE4E5B9ULL;
            s ^= (s >> 31);
            return s;
        };
        st = mix(st, h);
        st = mix(st, uint64_t(can->ded_cnt));
        st = mix(st, (uint64_t(can->step_ctr) << 32) | uint64_t(can->kv_oob_cnt));
        if (can->ded_cnt != 0u || can->kv_oob_cnt != 0u || can->iris_mismatch_count_u32 != 0u) can->poisoned = 1u;
        can->iris_state = st;
        can->iris_runtime_crc_u32 = static_cast<uint32_t>(st ^ (st >> 32));
        can->checksum = st ^ uint64_t(can->poisoned);
    }
}

__global__ __launch_bounds__(128, 10)
void fill_kv_pattern_bf16_sm86(uint16_t* __restrict__ dst_u16, uint64_t n_elems) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 128ULL + static_cast<uint64_t>(threadIdx.x);
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * 128ULL;
    for (uint64_t i = idx; i < n_elems; i += stride) {
        dst_u16[i] = ((i & 1ULL) == 0ULL) ? 0x3A80u : 0xBA00u;
    }
}

__global__ __launch_bounds__(128, 10)
void fill_kv_pattern_3b3b_sm86(uint8_t* __restrict__ dst_u8, uint64_t n_bytes) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 128ULL + static_cast<uint64_t>(threadIdx.x);
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * 128ULL;
    for (uint64_t i = idx; i < n_bytes; i += stride) {
        // 0x3A/0x3B ensures valid 3-bit codes AND strictly finite small FP16 (0.78..0.90) / FP32 (7e-4..3e-3) scales
        dst_u8[i] = ((i & 1ULL) == 0ULL) ? 0x3Au : 0x3Bu;
    }
}

// Explicit non-template instantiation symbols for standalone kernel-obj / kernel-so SASS auditing
__global__ __launch_bounds__(128, 10)
void sg3_export_audit_4b_b1_sm86(
    const int4* x_hm4, const int2* x_lo2, const float* x_sc, const int32_t* x_sq,
    const uint4* w_u4, const uint32_t* w_se,
    float* y, HoloSphereRazorCanary64* can, int M, int K
) {
    const int row = blockIdx.x * 16 + (threadIdx.x >> 3), lane_r = threadIdx.x & 7, n_grp = K >> 5;
    float acc = 0.0f;
    for (int g = lane_r; g < n_grp; g += 8) {
        const bool act = (row < M);
        const int64_t idx = act ? (int64_t(row) * n_grp + g) : 0LL;
        uint4 w128 = act ? __ldg(&w_u4[idx]) : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t se = act ? __ldg(&w_se[idx]) : 0u;
        record_u4_secded72<false>(w128, se >> 16, can);
        if (act) {
            const uint16_t su = static_cast<uint16_t>(se & 0xFFFFu);
            const float sc = __half2float(*reinterpret_cast<const __half*>(&su)) * __ldg(&x_sc[g]);
            int32_t ih = 0, im = 0, il = 0;
            const uint32_t ws[4] = {w128.x, w128.y, w128.z, w128.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t wu = ws[j] ^ 0x88888888u;
                const int32_t we = int32_t(wu & 0x0F0F0F0Fu), wo = int32_t((wu >> 4) & 0x0F0F0F0Fu);
                const int4 hm = __ldg(&x_hm4[g * 4 + j]); const int2 lo = __ldg(&x_lo2[g * 4 + j]);
                ih = dp4a_s32(we, hm.x, ih); ih = dp4a_s32(wo, hm.y, ih);
                im = dp4a_s32(we, hm.z, im); im = dp4a_s32(wo, hm.w, im);
                il = dp4a_s32(we, lo.x, il); il = dp4a_s32(wo, lo.y, il);
            }
            acc = fmaf(float(ih * 16384 + im * 128 + il - 8 * __ldg(&x_sq[g])), sc, acc);
        }
    }
    for (int m = 4; m >= 1; m >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, m);
    if (row < M && lane_r == 0) y[row] = acc;
}

__global__ __launch_bounds__(128, 10)
void sg3_export_audit_8b_b1_sm86(
    const int4* x_hm4, const int2* x_lo2, const float* x_sc,
    const uint4* w_u4, const uint16_t* w_sc, const uint32_t* w_ecc32,
    float* y, HoloSphereRazorCanary64* can, int M, int K
) {
    const int row = blockIdx.x * 16 + (threadIdx.x >> 3), lane_r = threadIdx.x & 7, n_grp = K >> 5;
    float acc = 0.0f;
    for (int g = lane_r; g < n_grp; g += 8) {
        const bool act = (row < M);
        const int64_t idx = act ? (int64_t(row) * n_grp + g) : 0LL;
        uint4 wa = act ? __ldg(&w_u4[idx * 2LL + 0LL]) : make_uint4(0u, 0u, 0u, 0u);
        uint4 wb = act ? __ldg(&w_u4[idx * 2LL + 1LL]) : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t e32 = act ? __ldg(&w_ecc32[idx]) : 0u;
        record_u4_secded72<true>(wa, e32 & 0xFFFFu, can);
        record_u4_secded72<true>(wb, e32 >> 16, can);
        if (act) {
            const uint16_t su = __ldg(&w_sc[idx]);
            const float sc = __half2float(*reinterpret_cast<const __half*>(&su)) * __ldg(&x_sc[g]);
            int32_t ih = 0, im = 0, il = 0;
            const uint32_t wl[4] = {wa.x, wa.z, wb.x, wb.z};
            const uint32_t wh[4] = {wa.y, wa.w, wb.y, wb.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int32_t we = int32_t(__byte_perm(wl[j], wh[j], 0x6420u));
                const int32_t wo = int32_t(__byte_perm(wl[j], wh[j], 0x7531u));
                const int4 hm = __ldg(&x_hm4[g * 4 + j]); const int2 lo = __ldg(&x_lo2[g * 4 + j]);
                ih = dp4a_s32(we, hm.x, ih); ih = dp4a_s32(wo, hm.y, ih);
                im = dp4a_s32(we, hm.z, im); im = dp4a_s32(wo, hm.w, im);
                il = dp4a_s32(we, lo.x, il); il = dp4a_s32(wo, lo.y, il);
            }
            acc = fmaf(fmaf(float(ih), 16384.0f, float(im * 128 + il)), sc, acc);
        }
    }
    for (int m = 4; m >= 1; m >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, m);
    if (row < M && lane_r == 0) y[row] = acc;
}

template __global__ void embed_lookup_g32_v4_sm86<1>(const uint4*, const uint32_t*, const int32_t*, float*, HoloSphereRazorCanary64*, float, int, int);
template __global__ void stageB_parallel_rot_q22_sm86<1>(const float*, int4*, int2*, float*, int32_t*, int, int);
template __global__ void gemv_b1_dp4a22_v4_sm86<8, 1>(const int4*, const int2*, const float*, const int32_t*, const uint4*, const uint32_t*, float*, HoloSphereRazorCanary64*, float, int, int);
template __global__ void gemv_b1_dp4a22_2row_smem_sk_v4_sm86<8, 1, 80>(const int4*, const int2*, const float*, const int32_t*, const uint4*, const uint32_t*, float*, HoloSphereRazorCanary64*, float, int, int);
template __global__ void gemv_b1_dp4a22_2row_smem_sk_v4_sm86<32, 1, 80>(const int4*, const int2*, const float*, const int32_t*, const uint4*, const uint32_t*, float*, HoloSphereRazorCanary64*, float, int, int);
template __global__ void gemv_b1_dp4a22_i8_v4_sm86<16, 5>(const int4*, const int2*, const float*, const uint4*, const uint16_t*, const uint32_t*, float*, HoloSphereRazorCanary64*, float, int, int);
template __global__ void gemv_b1_dp4a22_i8_2row_smem_sk_v4_sm86<8, 1, 80>(const int4*, const int2*, const float*, const uint4*, const uint16_t*, const uint32_t*, float*, HoloSphereRazorCanary64*, float, int, int);
template __global__ void gemv_b1_dp4a22_i8_2row_smem_sk_v4_sm86<16, 5, 16>(const int4*, const int2*, const float*, const uint4*, const uint16_t*, const uint32_t*, float*, HoloSphereRazorCanary64*, float, int, int);
template __global__ void gemv_b1_dp4a22_i8_2row_smem_sk_v4_sm86<32, 1, 80>(const int4*, const int2*, const float*, const uint4*, const uint16_t*, const uint32_t*, float*, HoloSphereRazorCanary64*, float, int, int);
template __global__ void gemv_b1_geglu_rot_q22_smem_v4_sm86<1>(const int4*, const int2*, const float*, const int32_t*, const uint4*, const uint32_t*, const uint4*, const uint32_t*, int4*, int2*, float*, int32_t*, HoloSphereRazorCanary64*, int, int);
template __global__ void fused_geglu_from_buf_rot_q22_sm86<1>(const float*, const float*, int4*, int2*, float*, int32_t*, int);
template __global__ void fused_ple_act_256_rot_q22_sm86<1>(const float*, int, const float*, int4*, int2*, float*, int32_t*, int, int);
template __global__ void rot_fp16split_b16_coalesced_sm86<1>(const float*, __half*, __half*, int, int);
template __global__ void fused_geglu_or_ple_b16_rot_fp16split_v2_sm86<1>(const float*, int, const float*, __half*, __half*, int, int, int, int);
template __global__ void gemm_b16_hmma_64x16_k64_sk_v4_sm86<1>(const __half*, const __half*, const uint4*, const uint32_t*, float*, HoloSphereRazorCanary64*, float, int, int, int);
template __global__ void gemm_b16_hmma_64x16_k64_sk_v4_sm86<2>(const __half*, const __half*, const uint4*, const uint32_t*, float*, HoloSphereRazorCanary64*, float, int, int, int);
template __global__ void gemm_b16_hmma_64x16_k64_sk_v4_sm86<4>(const __half*, const __half*, const uint4*, const uint32_t*, float*, HoloSphereRazorCanary64*, float, int, int, int);
template __global__ void gemm_b16_hmma_64x16_k64_sk_v4_sm86<8>(const __half*, const __half*, const uint4*, const uint32_t*, float*, HoloSphereRazorCanary64*, float, int, int, int);
template __global__ void gemm_b16_hmma_i8_64x16_k64_sk_v4_sm86<1>(const __half*, const __half*, const uint4*, const uint16_t*, const uint32_t*, float*, HoloSphereRazorCanary64*, float, int, int, int);
template __global__ void gemm_b16_hmma_i8_64x16_k64_sk_v4_sm86<2>(const __half*, const __half*, const uint4*, const uint16_t*, const uint32_t*, float*, HoloSphereRazorCanary64*, float, int, int, int);
template __global__ void gemm_b16_hmma_i8_64x16_k64_sk_v4_sm86<4>(const __half*, const __half*, const uint4*, const uint16_t*, const uint32_t*, float*, HoloSphereRazorCanary64*, float, int, int, int);
template __global__ void gemm_b16_hmma_i8_64x16_k64_sk_v4_sm86<8>(const __half*, const __half*, const uint4*, const uint16_t*, const uint32_t*, float*, HoloSphereRazorCanary64*, float, int, int, int);
template __global__ void attention_kv_split_v4_sm86<1>(const float*, const void*, const void*, float*, float*, float*, const int32_t*, HoloSphereRazorCanary64*, int, int, int, int, int, int, int, int);
template __global__ void attention_kv_split_v4_sm86<16>(const float*, const void*, const void*, float*, float*, float*, const int32_t*, HoloSphereRazorCanary64*, int, int, int, int, int, int, int, int);
template __global__ void attention_merge_rot_q22_fast_sm86<16, 1>(const float*, const float*, const float*, int4*, int2*, float*, int32_t*, int, int, int);
template __global__ void qkv_norm_rope_kv_write_3b3b_sm86<256>(float*, const float*, const float*, const float*, const float*, const float*, uint8_t*, uint8_t*, const int32_t*, HoloSphereRazorCanary64*, int, int, int, int, int, int, float, int);
template __global__ void qkv_norm_rope_kv_write_3b3b_sm86<512>(float*, const float*, const float*, const float*, const float*, const float*, uint8_t*, uint8_t*, const int32_t*, HoloSphereRazorCanary64*, int, int, int, int, int, int, float, int);
template __global__ void attention_kv_3b3b_split_sm86<1, 256>(const float*, const uint8_t*, const uint8_t*, float*, float*, float*, const int32_t*, HoloSphereRazorCanary64*, int, int, int, int, int, int, int);
template __global__ void attention_kv_3b3b_split_sm86<1, 512>(const float*, const uint8_t*, const uint8_t*, float*, float*, float*, const int32_t*, HoloSphereRazorCanary64*, int, int, int, int, int, int, int);
template __global__ void attention_kv_3b3b_split_sm86<16, 256>(const float*, const uint8_t*, const uint8_t*, float*, float*, float*, const int32_t*, HoloSphereRazorCanary64*, int, int, int, int, int, int, int);
template __global__ void attention_kv_3b3b_split_sm86<16, 512>(const float*, const uint8_t*, const uint8_t*, float*, float*, float*, const int32_t*, HoloSphereRazorCanary64*, int, int, int, int, int, int, int);
template __global__ void attention_merge_3b3b_f32_sm86<16, 256>(const float*, const float*, const float*, float*, int, int, int);
template __global__ void attention_merge_3b3b_f32_sm86<16, 512>(const float*, const float*, const float*, float*, int, int, int);
template __global__ void selftest_hm_had163_roundtrip_sm86<256>(const float*, float*, float*, int);
template __global__ void selftest_hm_had163_roundtrip_sm86<512>(const float*, float*, float*, int);

}  // namespace sg3

#endif  // SILIGEMMA_V3_KERNELS_SM86_CU
