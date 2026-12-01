// SPDX-License-Identifier: Apache-2.0
// SiliGemma-3.0: Gemma-4-E4B-it Bare-Metal sm_86 .slgb v4 2-Tier Runtime,
// H_16/H_32 x Had.16.3 3bK/3bV KV Engine, 128K Arena, 27/27 Live IRIS,
// Live 4b/8b DED Rollback, Passkey Batch Runner, & 100 Hz NVML Benchmark.

#include "siligemma_v3_arena.hpp"
#include "siligemma_v3_kernels_sm86.cu"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

using namespace sg3;

#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while (0)

namespace {

bool parse_int_strict(const std::string& s, int min_v, int max_v, int& out) {
    if (s.empty()) return false;
    char* endp = nullptr;
    long v = std::strtol(s.c_str(), &endp, 10);
    if (!endp || *endp != '\0') return false;
    if (v < min_v || v > max_v) return false;
    out = static_cast<int>(v);
    return true;
}

std::vector<int> parse_csv_ints(const std::string& s, int max_val = static_cast<int>(GEMMA4_VOCAB_SIZE) - 1) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (tok.empty()) continue;
        int val = 0;
        if (!parse_int_strict(tok, 0, max_val, val)) {
            std::fprintf(stderr, "Invalid integer in CSV: %s\n", tok.c_str());
            std::exit(2);
        }
        out.push_back(val);
    }
    return out;
}

bool mul_u64_safe(uint64_t a, uint64_t b, uint64_t& out) {
    if (a != 0ULL && b > (std::numeric_limits<uint64_t>::max() / a)) return false;
    out = a * b;
    return true;
}

bool add_u64_safe(uint64_t a, uint64_t b, uint64_t& out) {
    if (a > (std::numeric_limits<uint64_t>::max() - b)) return false;
    out = a + b;
    return true;
}

// Strict O_NOFOLLOW ancestor walk + pre-read fstat(S_ISREG) regular-file open
int open_regular_nofollow_fd(const std::string& path, uint64_t& out_size, dev_t& out_dev, ino_t& out_ino) {
    if (path.empty()) return -1;
    // Reject symlinks on every path component
    std::vector<std::string> parts;
    size_t i = 0;
    bool is_abs = (path[0] == '/');
    while (i < path.size()) {
        while (i < path.size() && path[i] == '/') ++i;
        size_t j = i;
        while (j < path.size() && path[j] != '/') ++j;
        if (j > i) parts.push_back(path.substr(i, j - i));
        i = j;
    }
    if (parts.empty()) return -1;
    int dir_fd = ::open(is_abs ? "/" : ".", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dir_fd < 0) return -1;
    for (size_t k = 0; k + 1 < parts.size(); ++k) {
        int next_fd = ::openat(dir_fd, parts[k].c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
        ::close(dir_fd);
        if (next_fd < 0) return -1;
        dir_fd = next_fd;
    }
    int fd = ::openat(dir_fd, parts.back().c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
    ::close(dir_fd);
    if (fd < 0) return -1;
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
        ::close(fd);
        return -1;
    }
    out_size = static_cast<uint64_t>(st.st_size);
    out_dev = st.st_dev;
    out_ino = st.st_ino;
    return fd;
}

bool verify_post_read_stat(int fd, uint64_t exp_size, dev_t exp_dev, ino_t exp_ino) {
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) return false;
    return static_cast<uint64_t>(st.st_size) == exp_size && st.st_dev == exp_dev && st.st_ino == exp_ino;
}

bool read_exact_fd(int fd, void* dst, size_t nbytes, uint32_t* crc_acc = nullptr) {
    uint8_t* p = reinterpret_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < nbytes) {
        const ssize_t r = ::read(fd, p + done, std::min<size_t>(nbytes - done, 16u * 1024u * 1024u));
        if (r <= 0) return false;
        if (crc_acc) *crc_acc = crc32_ieee_update(*crc_acc, p + done, static_cast<size_t>(r));
        done += static_cast<size_t>(r);
    }
    return true;
}

bool pread_exact_fd(int fd, void* dst, size_t nbytes, uint64_t offset) {
    uint8_t* p = reinterpret_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < nbytes) {
        const ssize_t r = ::pread(fd, p + done, nbytes - done, static_cast<off_t>(offset + done));
        if (r <= 0) return false;
        done += static_cast<size_t>(r);
    }
    return true;
}

// On-demand exact BF16 PLE row reader from google/gemma-4-E4B-it model.safetensors
struct SafetensorsPleReader {
    int fd = -1;
    uint64_t file_size = 0ULL;
    dev_t dev_id = 0;
    ino_t ino_id = 0;
    uint64_t ple_base_offset = 0ULL;
    std::unordered_map<int32_t, std::vector<float>> cache;

    bool open_sf(const std::string& path) {
        close_sf();
        // Resolve symlink target cleanly ONLY for HF snapshot->blobs symlink, then validate real regular file
        char resolved[4096];
        const char* rp = ::realpath(path.c_str(), resolved);
        if (!rp) return false;
        fd = open_regular_nofollow_fd(std::string(rp), file_size, dev_id, ino_id);
        if (fd < 0 || file_size < 16ULL) { close_sf(); return false; }
        uint64_t hlen = 0ULL;
        if (!pread_exact_fd(fd, &hlen, 8u, 0ULL) || hlen == 0ULL || hlen > (64ULL << 20) || 8ULL + hlen > file_size) {
            close_sf();
            return false;
        }
        std::string hdr(static_cast<size_t>(hlen), '\0');
        if (!pread_exact_fd(fd, hdr.data(), static_cast<size_t>(hlen), 8ULL)) {
            close_sf();
            return false;
        }
        if (!parse_safetensors_ple_offsets(hdr, hlen, file_size, ple_base_offset)) {
            close_sf();
            return false;
        }
        return true;
    }

    bool get_ple_row(int32_t tok_id, float* dst_f32) {
        if (fd < 0 || tok_id < 0 || tok_id >= int32_t(GEMMA4_VOCAB_SIZE)) return false;
        constexpr size_t N = size_t(GEMMA4_NUM_LAYERS) * GEMMA4_PLE_DIM;
        auto it = cache.find(tok_id);
        if (it != cache.end()) {
            std::memcpy(dst_f32, it->second.data(), N * sizeof(float));
            return true;
        }
        std::vector<uint16_t> raw(N);
        const uint64_t off = ple_base_offset + uint64_t(tok_id) * uint64_t(PLE_DMA_BYTES_PER_TOKEN);
        if (!pread_exact_fd(fd, raw.data(), N * sizeof(uint16_t), off)) return false;
        std::vector<float> vals(N);
        for (size_t i = 0; i < N; ++i) {
            const uint32_t u = static_cast<uint32_t>(raw[i]) << 16;
            float f = 0.0f;
            std::memcpy(&f, &u, 4);
            vals[i] = f * GEMMA4_PLE_TOK_SCALE;
        }
        std::memcpy(dst_f32, vals.data(), N * sizeof(float));
        if (cache.size() < 4096u) cache.emplace(tok_id, std::move(vals));
        return true;
    }

    void close_sf() {
        if (fd >= 0) { ::close(fd); fd = -1; }
        cache.clear();
    }

    ~SafetensorsPleReader() { close_sf(); }
};

void upload_kv_sign_masks_to_gpu() {
    uint32_t kd[GEMMA4_NUM_KV_LAYERS][16];
    uint32_t ks[GEMMA4_NUM_KV_LAYERS][16];
    uint32_t vd[GEMMA4_NUM_KV_LAYERS][16];
    uint32_t vs[GEMMA4_NUM_KV_LAYERS][16];
    for (uint32_t l = 0u; l < GEMMA4_NUM_KV_LAYERS; ++l) {
        const uint32_t hd = ((l % 6u) == 5u) ? GEMMA4_GLOBAL_HEAD_DIM : GEMMA4_SLIDING_HEAD_DIM;
        generate_kv_sign_masks_cpu(KV_D_SEED_BASE, l, 0u, hd, kd[l]);
        generate_kv_sign_masks_cpu(KV_S_SEED_BASE, l, 0u, hd, ks[l]);
        generate_kv_sign_masks_cpu(KV_D_SEED_BASE, l, 1u, hd, vd[l]);
        generate_kv_sign_masks_cpu(KV_S_SEED_BASE, l, 1u, hd, vs[l]);
    }
    CUDA_CHECK(cudaMemcpyToSymbol(c_kv_k_dmask, kd, sizeof(kd)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_kv_k_smask, ks, sizeof(ks)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_kv_v_dmask, vd, sizeof(vd)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_kv_v_smask, vs, sizeof(vs)));
}

int run_cpu_selftest() {
    return sg3::run_arena_cpu_selftest();
}

struct SelftestFaultSummary {
    int b1_sec_pass = 0;
    int b16_sec_pass = 0;
    int ecc_sec_pass = 0;
    int i8_b1_sec_pass = 0;
    int i8_b16_sec_pass = 0;
    int ded_rollback_pass = 0;
    int iris_pass = 0;
    bool kv_oob_trap_pass = false;
    double h16_rt_max_err = 0.0;
    double h32_rt_max_err = 0.0;
    double i8_b1_max_err = 0.0;
    double i8_b16_max_err = 0.0;
    bool last_syndrome_nonzero = false;
};

int run_gpu_selftest(SelftestFaultSummary* out_faults = nullptr) {
    upload_kv_sign_masks_to_gpu();

    // 1. Deterministic 0-ULP tree_reduce_128 probe
    float h_in[128], o1 = 0.0f, o2 = 0.0f;
    for (int i = 0; i < 128; ++i) h_in[i] = std::sin(0.37f * float(i + 1)) * 7.25f;
    float *d_in = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, sizeof(h_in)));
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in, sizeof(h_in), cudaMemcpyHostToDevice));
    tree_reduce_probe_sm86<<<1, 128>>>(d_in, d_out); CUDA_CHECK(cudaMemcpy(&o1, d_out, 4, cudaMemcpyDeviceToHost));
    tree_reduce_probe_sm86<<<1, 128>>>(d_in, d_out); CUDA_CHECK(cudaMemcpy(&o2, d_out, 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_in)); CUDA_CHECK(cudaFree(d_out));
    if (std::memcmp(&o1, &o2, 4) != 0) return 1;

    // 2. H_16 x Had.16.3 (d=256) & H_32 x Had.16.3 (d=512) GPU roundtrip orthogonality
    double h16_err = 0.0, h32_err = 0.0;
    {
        float hx[512], hy_gpu[512], hx_gpu[512], hy_cpu[512];
        for (int i = 0; i < 512; ++i) hx[i] = std::cos(0.19f * float(i + 1)) * 3.0f;
        float *dx = nullptr, *dy = nullptr, *dr = nullptr;
        CUDA_CHECK(cudaMalloc(&dx, 512 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dy, 512 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dr, 512 * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(dx, hx, 512 * sizeof(float), cudaMemcpyHostToDevice));
        uint32_t dm[16], sm[16];
        // d=256 (slot 0)
        selftest_hm_had163_roundtrip_sm86<256><<<1, 256>>>(dx, dy, dr, 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(hy_gpu, dy, 256 * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hx_gpu, dr, 256 * sizeof(float), cudaMemcpyDeviceToHost));
        generate_kv_sign_masks_cpu(KV_D_SEED_BASE, 0u, 0u, 256u, dm);
        generate_kv_sign_masks_cpu(KV_S_SEED_BASE, 0u, 0u, 256u, sm);
        hm_had163_fwd_cpu(hx, hy_cpu, 256, dm, sm);
        for (int i = 0; i < 256; ++i) {
            h16_err = std::max(h16_err, std::fabs(double(hx_gpu[i]) - double(hx[i])));
            h16_err = std::max(h16_err, std::fabs(double(hy_gpu[i]) - double(hy_cpu[i])));
        }
        // d=512 (slot 5)
        selftest_hm_had163_roundtrip_sm86<512><<<1, 256>>>(dx, dy, dr, 5);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(hy_gpu, dy, 512 * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hx_gpu, dr, 512 * sizeof(float), cudaMemcpyDeviceToHost));
        generate_kv_sign_masks_cpu(KV_D_SEED_BASE, 5u, 0u, 512u, dm);
        generate_kv_sign_masks_cpu(KV_S_SEED_BASE, 5u, 0u, 512u, sm);
        hm_had163_fwd_cpu(hx, hy_cpu, 512, dm, sm);
        for (int i = 0; i < 512; ++i) {
            h32_err = std::max(h32_err, std::fabs(double(hx_gpu[i]) - double(hx[i])));
            h32_err = std::max(h32_err, std::fabs(double(hy_gpu[i]) - double(hy_cpu[i])));
        }
        CUDA_CHECK(cudaFree(dx)); CUDA_CHECK(cudaFree(dy)); CUDA_CHECK(cudaFree(dr));
        if (!(h16_err <= 1e-5 && h32_err <= 1e-5)) return 1;
    }

    // 3. Synthetic 4-bit AND 8-bit B=1 / B=16 exactness + SECDED SEC/DED rollback + KV OOB trap
    constexpr int M = 64, K = 128, N_GRP = K / 32, B16 = 16;
    std::vector<float> hx1(K), hx16(B16 * K);
    for (int k = 0; k < K; ++k) hx1[k] = std::sin(0.11f * float(k + 1));
    for (int b = 0; b < B16; ++b)
        for (int k = 0; k < K; ++k)
            hx16[size_t(b) * K + k] = std::sin(0.07f * float(b + 1) + 0.13f * float(k + 1));

    // Rotate x for B=1 and B=16 reference dot products
    auto rot_vec = [](const float* in, std::vector<float>& out) {
        out.resize(K);
        for (int blk = 0; blk < K / 16; ++blk) had163_16_cpu(in + blk * 16, out.data() + blk * 16, false);
    };
    std::vector<float> hx1_rot; rot_vec(hx1.data(), hx1_rot);
    std::vector<std::vector<float>> hx16_rot(B16);
    for (int b = 0; b < B16; ++b) rot_vec(hx16.data() + size_t(b) * K, hx16_rot[b]);

    // Build 4-bit weights (M x K) with packed uint32_t sc_ecc = (ecc16 << 16) | sc_u16
    std::vector<uint4> hw4(M * N_GRP);
    std::vector<uint32_t> hse4(M * N_GRP);
    for (int r = 0; r < M; ++r) {
        for (int g = 0; g < N_GRP; ++g) {
            uint32_t ws[4] = {0, 0, 0, 0};
            for (int i = 0; i < 32; ++i) {
                int q = ((r * 7 + g * 5 + i * 3) % 15) - 7;
                ws[i >> 3] |= (static_cast<uint32_t>(q & 0xF) << ((i & 7) * 4));
            }
            const int idx = r * N_GRP + g;
            hw4[idx] = make_uint4(ws[0], ws[1], ws[2], ws[3]);
            const uint32_t e0 = secded72_encode64_cpu(uint64_t(ws[0]) | (uint64_t(ws[1]) << 32));
            const uint32_t e1 = secded72_encode64_cpu(uint64_t(ws[2]) | (uint64_t(ws[3]) << 32));
            const uint32_t e16 = e0 | (e1 << 8);
            const __half hsc = __float2half(0.0625f);
            const uint16_t sc_u16 = *reinterpret_cast<const uint16_t*>(&hsc);
            hse4[idx] = (e16 << 16) | static_cast<uint32_t>(sc_u16);
        }
    }

    // Build 8-bit Farkas weights (M x K) and exact FP64 CPU reference
    std::vector<uint4> hw8(M * N_GRP * 2);
    std::vector<uint16_t> hsc8(M * N_GRP);
    std::vector<uint32_t> hecc8(M * N_GRP);
    std::vector<double> ref_i8_b1(M, 0.0), ref_i8_b16(B16 * M, 0.0);
    for (int r = 0; r < M; ++r) {
        for (int g = 0; g < N_GRP; ++g) {
            uint32_t ws[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            const __half hsc = __float2half(0.015625f);
            const double sc_d = double(__half2float(hsc));
            const int idx = r * N_GRP + g;
            hsc8[idx] = *reinterpret_cast<const uint16_t*>(&hsc);
            for (int i = 0; i < 32; ++i) {
                int q = ((r * 19 + g * 29 + i * 11) % 253) - 126;
                ws[i >> 2] |= (static_cast<uint32_t>(q & 0xFF) << ((i & 3) * 8));
                ref_i8_b1[r] += double(q) * sc_d * double(hx1_rot[g * 32 + i]);
                for (int b = 0; b < B16; ++b) ref_i8_b16[b * M + r] += double(q) * sc_d * double(hx16_rot[b][g * 32 + i]);
            }
            hw8[idx * 2 + 0] = make_uint4(ws[0], ws[1], ws[2], ws[3]);
            hw8[idx * 2 + 1] = make_uint4(ws[4], ws[5], ws[6], ws[7]);
            const uint32_t e0 = secded72_encode64_cpu(uint64_t(ws[0]) | (uint64_t(ws[1]) << 32));
            const uint32_t e1 = secded72_encode64_cpu(uint64_t(ws[2]) | (uint64_t(ws[3]) << 32));
            const uint32_t e2 = secded72_encode64_cpu(uint64_t(ws[4]) | (uint64_t(ws[5]) << 32));
            const uint32_t e3 = secded72_encode64_cpu(uint64_t(ws[6]) | (uint64_t(ws[7]) << 32));
            hecc8[idx] = e0 | (e1 << 8) | (e2 << 16) | (e3 << 24);
        }
    }

    float *d_x1 = nullptr, *d_x16 = nullptr, *d_xsc = nullptr, *d_y1 = nullptr, *d_y16 = nullptr;
    int4* d_xhm = nullptr; int2* d_xlo = nullptr; int32_t* d_xsq = nullptr;
    __half *d_xhi = nullptr, *d_xlo_h = nullptr;
    uint4 *d_w4 = nullptr, *d_w8 = nullptr;
    uint16_t *d_sc8 = nullptr;
    uint32_t *d_se4 = nullptr, *d_ecc8 = nullptr;
    HoloSphereRazorCanary64* d_can = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x1, K * 4)); CUDA_CHECK(cudaMalloc(&d_x16, B16 * K * 4));
    CUDA_CHECK(cudaMalloc(&d_xhm, (K / 8) * sizeof(int4))); CUDA_CHECK(cudaMalloc(&d_xlo, (K / 8) * sizeof(int2)));
    CUDA_CHECK(cudaMalloc(&d_xsc, N_GRP * 4)); CUDA_CHECK(cudaMalloc(&d_xsq, N_GRP * 4));
    CUDA_CHECK(cudaMalloc(&d_xhi, K * 16 * 2)); CUDA_CHECK(cudaMalloc(&d_xlo_h, K * 16 * 2));
    CUDA_CHECK(cudaMalloc(&d_y1, M * 4)); CUDA_CHECK(cudaMalloc(&d_y16, B16 * M * 4));
    CUDA_CHECK(cudaMalloc(&d_w4, hw4.size() * sizeof(uint4)));
    CUDA_CHECK(cudaMalloc(&d_se4, hse4.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_w8, hw8.size() * sizeof(uint4)));
    CUDA_CHECK(cudaMalloc(&d_sc8, hsc8.size() * 2)); CUDA_CHECK(cudaMalloc(&d_ecc8, hecc8.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_can, sizeof(HoloSphereRazorCanary64)));

    CUDA_CHECK(cudaMemcpy(d_x1, hx1.data(), K * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x16, hx16.data(), B16 * K * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w4, hw4.data(), hw4.size() * sizeof(uint4), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_se4, hse4.data(), hse4.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w8, hw8.data(), hw8.size() * sizeof(uint4), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sc8, hsc8.data(), hsc8.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ecc8, hecc8.data(), hecc8.size() * 4, cudaMemcpyHostToDevice));

    stageB_parallel_rot_q22_sm86<1><<<N_GRP / 4, 128>>>(d_x1, d_xhm, d_xlo, d_xsc, d_xsq, 1, K);
    rot_fp16split_b16_coalesced_sm86<1><<<N_GRP, 128>>>(d_x16, d_xhi, d_xlo_h, B16, K);
    CUDA_CHECK(cudaDeviceSynchronize());

    SelftestFaultSummary fs{};
    fs.h16_rt_max_err = h16_err;
    fs.h32_rt_max_err = h32_err;

    // 3a. Clean 4-bit B=1 & B=16 baselines
    std::vector<float> y4_b1_clean(M), y4_b16_clean(B16 * M), y_tmp(B16 * M);
    HoloSphereRazorCanary64 hcan{};
    CUDA_CHECK(cudaMemset(d_can, 0, sizeof(hcan)));
    gemv_b1_dp4a22_2row_smem_sk_v4_sm86<8, 1, 80><<<M / 32, 128>>>(d_xhm, d_xlo, d_xsc, d_xsq, d_w4, d_se4, d_y1, d_can, 0.0f, M, K);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(y4_b1_clean.data(), d_y1, M * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&hcan, d_can, sizeof(hcan), cudaMemcpyDeviceToHost));
    if (hcan.sec_cnt != 0u || hcan.ded_cnt != 0u) return 1;

    CUDA_CHECK(cudaMemset(d_can, 0, sizeof(hcan)));
    gemm_b16_hmma_64x16_k64_sk_v4_sm86<1><<<M / 64, 128>>>(d_xhi, d_xlo_h, d_w4, d_se4, d_y16, d_can, 0.0f, B16, M, K);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(y4_b16_clean.data(), d_y16, B16 * M * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&hcan, d_can, sizeof(hcan), cudaMemcpyDeviceToHost));
    if (hcan.sec_cnt != 0u || hcan.ded_cnt != 0u) return 1;

    // 3b. 4-bit B=1 SEC (3/3) + ECC SEC (1/1) + DED rollback (3/3)
    const int sec_bits[3] = {1, 21, 55};
    for (int t = 0; t < 3; ++t) {
        auto hw_bad = hw4;
        if (sec_bits[t] < 32) hw_bad[t * N_GRP].x ^= (1u << sec_bits[t]);
        else hw_bad[t * N_GRP].y ^= (1u << (sec_bits[t] - 32));
        CUDA_CHECK(cudaMemcpy(d_w4, hw_bad.data(), hw4.size() * sizeof(uint4), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_can, 0, sizeof(hcan)));
        gemv_b1_dp4a22_2row_smem_sk_v4_sm86<8, 1, 80><<<M / 32, 128>>>(d_xhm, d_xlo, d_xsc, d_xsq, d_w4, d_se4, d_y1, d_can, 0.0f, M, K);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(y_tmp.data(), d_y1, M * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&hcan, d_can, sizeof(hcan), cudaMemcpyDeviceToHost));
        float md = 0.0f; for (int i = 0; i < M; ++i) md = std::max(md, std::fabs(y_tmp[i] - y4_b1_clean[i]));
        if (hcan.sec_cnt == 1u && hcan.ded_cnt == 0u && md == 0.0f) fs.b1_sec_pass++;
        if (hcan.last_syndrome_u32 != 0u) fs.last_syndrome_nonzero = true;
    }
    CUDA_CHECK(cudaMemcpy(d_w4, hw4.data(), hw4.size() * sizeof(uint4), cudaMemcpyHostToDevice));
    {
        auto hse_bad = hse4; hse_bad[0] ^= (0x01u << 16);
        CUDA_CHECK(cudaMemcpy(d_se4, hse_bad.data(), hse4.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_can, 0, sizeof(hcan)));
        gemv_b1_dp4a22_2row_smem_sk_v4_sm86<8, 1, 80><<<M / 32, 128>>>(d_xhm, d_xlo, d_xsc, d_xsq, d_w4, d_se4, d_y1, d_can, 0.0f, M, K);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(y_tmp.data(), d_y1, M * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&hcan, d_can, sizeof(hcan), cudaMemcpyDeviceToHost));
        float md = 0.0f; for (int i = 0; i < M; ++i) md = std::max(md, std::fabs(y_tmp[i] - y4_b1_clean[i]));
        if (hcan.sec_cnt == 1u && hcan.ded_cnt == 0u && md == 0.0f) fs.ecc_sec_pass++;
        CUDA_CHECK(cudaMemcpy(d_se4, hse4.data(), hse4.size() * 4, cudaMemcpyHostToDevice));
    }
    const int tile_rows[4] = {0, 17, 35, 63};
    const int tile_grps[4] = {0, 1, 2, 3};
    const int tile_bits[4] = {3, 19, 41, 58};
    for (int t = 0; t < 4; ++t) {
        auto hw_bad = hw4;
        const int idx = tile_rows[t] * N_GRP + tile_grps[t];
        if (tile_bits[t] < 32) hw_bad[idx].x ^= (1u << tile_bits[t]);
        else hw_bad[idx].y ^= (1u << (tile_bits[t] - 32));
        CUDA_CHECK(cudaMemcpy(d_w4, hw_bad.data(), hw4.size() * sizeof(uint4), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_can, 0, sizeof(hcan)));
        gemm_b16_hmma_64x16_k64_sk_v4_sm86<1><<<M / 64, 128>>>(d_xhi, d_xlo_h, d_w4, d_se4, d_y16, d_can, 0.0f, B16, M, K);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(y_tmp.data(), d_y16, B16 * M * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&hcan, d_can, sizeof(hcan), cudaMemcpyDeviceToHost));
        float md = 0.0f; for (int i = 0; i < B16 * M; ++i) md = std::max(md, std::fabs(y_tmp[i] - y4_b16_clean[i]));
        if (hcan.sec_cnt == 1u && hcan.ded_cnt == 0u && md == 0.0f) fs.b16_sec_pass++;
    }
    CUDA_CHECK(cudaMemcpy(d_w4, hw4.data(), hw4.size() * sizeof(uint4), cudaMemcpyHostToDevice));
    for (int t = 0; t < 3; ++t) {
        auto hw_bad = hw4;
        hw_bad[t * N_GRP].x ^= (1u << 2) | (1u << 17);
        CUDA_CHECK(cudaMemcpy(d_w4, hw_bad.data(), hw4.size() * sizeof(uint4), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_can, 0, sizeof(hcan)));
        gemv_b1_dp4a22_2row_smem_sk_v4_sm86<8, 1, 80><<<M / 32, 128>>>(d_xhm, d_xlo, d_xsc, d_xsq, d_w4, d_se4, d_y1, d_can, 0.0f, M, K);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(&hcan, d_can, sizeof(hcan), cudaMemcpyDeviceToHost));
        if (hcan.ded_cnt >= 1u && hcan.poisoned == 1u) {
            CUDA_CHECK(cudaMemcpy(d_w4, hw4.data(), hw4.size() * sizeof(uint4), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(d_can, 0, sizeof(hcan)));
            gemv_b1_dp4a22_2row_smem_sk_v4_sm86<8, 1, 80><<<M / 32, 128>>>(d_xhm, d_xlo, d_xsc, d_xsq, d_w4, d_se4, d_y1, d_can, 0.0f, M, K);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(y_tmp.data(), d_y1, M * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(&hcan, d_can, sizeof(hcan), cudaMemcpyDeviceToHost));
            float md = 0.0f; for (int i = 0; i < M; ++i) md = std::max(md, std::fabs(y_tmp[i] - y4_b1_clean[i]));
            if (hcan.ded_cnt == 0u && hcan.poisoned == 0u && md == 0.0f) fs.ded_rollback_pass++;
        }
    }
    CUDA_CHECK(cudaMemcpy(d_w4, hw4.data(), hw4.size() * sizeof(uint4), cudaMemcpyHostToDevice));

    // 3c. Clean 8-bit Farkas B=1 & B=16 exactness vs FP64 CPU reference + SECDED SEC (3/3 & 4/4)
    std::vector<float> y8_b1_clean(M), y8_b16_clean(B16 * M);
    CUDA_CHECK(cudaMemset(d_can, 0, sizeof(hcan)));
    gemv_b1_dp4a22_i8_2row_smem_sk_v4_sm86<8, 1, 80><<<M / 32, 128>>>(d_xhm, d_xlo, d_xsc, d_w8, d_sc8, d_ecc8, d_y1, d_can, 0.0f, M, K);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(y8_b1_clean.data(), d_y1, M * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&hcan, d_can, sizeof(hcan), cudaMemcpyDeviceToHost));
    if (hcan.sec_cnt != 0u || hcan.ded_cnt != 0u) return 1;
    for (int r = 0; r < M; ++r) fs.i8_b1_max_err = std::max(fs.i8_b1_max_err, std::fabs(double(y8_b1_clean[r]) - ref_i8_b1[r]));
    if (!(fs.i8_b1_max_err <= 1e-4)) return 1;

    CUDA_CHECK(cudaMemset(d_can, 0, sizeof(hcan)));
    gemm_b16_hmma_i8_64x16_k64_sk_v4_sm86<1><<<M / 64, 128>>>(d_xhi, d_xlo_h, d_w8, d_sc8, d_ecc8, d_y16, d_can, 0.0f, B16, M, K);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(y8_b16_clean.data(), d_y16, B16 * M * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&hcan, d_can, sizeof(hcan), cudaMemcpyDeviceToHost));
    if (hcan.sec_cnt != 0u || hcan.ded_cnt != 0u) return 1;
    for (int i = 0; i < B16 * M; ++i) fs.i8_b16_max_err = std::max(fs.i8_b16_max_err, std::fabs(double(y8_b16_clean[i]) - ref_i8_b16[i]));
    if (!(fs.i8_b16_max_err <= 1e-3)) return 1;

    for (int t = 0; t < 3; ++t) {
        auto hw_bad = hw8;
        hw_bad[(t * N_GRP) * 2 + (t & 1)].z ^= (1u << (t * 7 + 3));
        CUDA_CHECK(cudaMemcpy(d_w8, hw_bad.data(), hw8.size() * sizeof(uint4), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_can, 0, sizeof(hcan)));
        gemv_b1_dp4a22_i8_2row_smem_sk_v4_sm86<8, 1, 80><<<M / 32, 128>>>(d_xhm, d_xlo, d_xsc, d_w8, d_sc8, d_ecc8, d_y1, d_can, 0.0f, M, K);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(y_tmp.data(), d_y1, M * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&hcan, d_can, sizeof(hcan), cudaMemcpyDeviceToHost));
        float md = 0.0f; for (int i = 0; i < M; ++i) md = std::max(md, std::fabs(y_tmp[i] - y8_b1_clean[i]));
        if (hcan.sec_cnt == 1u && hcan.i8_sec_cnt == 1u && hcan.ded_cnt == 0u && md == 0.0f) fs.i8_b1_sec_pass++;
    }
    CUDA_CHECK(cudaMemcpy(d_w8, hw8.data(), hw8.size() * sizeof(uint4), cudaMemcpyHostToDevice));
    for (int t = 0; t < 4; ++t) {
        auto hw_bad = hw8;
        const int idx = tile_rows[t] * N_GRP + tile_grps[t];
        hw_bad[idx * 2 + (t & 1)].w ^= (1u << (tile_bits[t] & 31));
        CUDA_CHECK(cudaMemcpy(d_w8, hw_bad.data(), hw8.size() * sizeof(uint4), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_can, 0, sizeof(hcan)));
        gemm_b16_hmma_i8_64x16_k64_sk_v4_sm86<1><<<M / 64, 128>>>(d_xhi, d_xlo_h, d_w8, d_sc8, d_ecc8, d_y16, d_can, 0.0f, B16, M, K);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(y_tmp.data(), d_y16, B16 * M * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&hcan, d_can, sizeof(hcan), cudaMemcpyDeviceToHost));
        float md = 0.0f; for (int i = 0; i < B16 * M; ++i) md = std::max(md, std::fabs(y_tmp[i] - y8_b16_clean[i]));
        if (hcan.sec_cnt == 1u && hcan.i8_sec_cnt == 1u && hcan.ded_cnt == 0u && md == 0.0f) fs.i8_b16_sec_pass++;
    }
    CUDA_CHECK(cudaMemcpy(d_w8, hw8.data(), hw8.size() * sizeof(uint4), cudaMemcpyHostToDevice));

    // 3d. IRIS trap + KV OOB trap
    CUDA_CHECK(cudaMemset(d_can, 0, sizeof(hcan)));
    iris_canary_finalize_sm86<<<1, 128>>>(d_y1, d_can, 1, M);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(&hcan, d_can, sizeof(hcan), cudaMemcpyDeviceToHost));
    const uint32_t exp_crc = iris_crc32_fold_cpu(iris_advance_state_cpu(0ULL, iris_hash_host_cpu(y8_b1_clean.data(), 1, M)));
    if (hcan.iris_runtime_crc_u32 == exp_crc &&
        record_iris_watchdog_result(hcan, exp_crc ^ 0xA5A5u, true) == WatchdogAction::SAFE_HALT_DED_ROLLBACK) {
        fs.iris_pass = 1;
    }
    {
        int32_t* d_bad_pos = nullptr;
        int32_t bad_p = 131072;
        CUDA_CHECK(cudaMalloc(&d_bad_pos, sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(d_bad_pos, &bad_p, sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_can, 0, sizeof(hcan)));
        qkv_norm_rope_kv_write_3b3b_sm86<512><<<dim3(1, 1), 256>>>(
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, d_bad_pos, d_can, 1, 8, 2, 5, 131072, 131072, 1e-6f, 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(&hcan, d_can, sizeof(hcan), cudaMemcpyDeviceToHost));
        fs.kv_oob_trap_pass = (hcan.kv_oob_cnt >= 1u && hcan.poisoned == 1u);
        CUDA_CHECK(cudaFree(d_bad_pos));
    }

    // 3e. Full 262K batched argmax regression test (must find digit token id > 236000!)
    {
        constexpr int TEST_B = 4, TEST_V = int(GEMMA4_VOCAB_SIZE);
        std::vector<float> h_lg(size_t(TEST_B) * TEST_V, -5.0f);
        const int32_t exp_ids[TEST_B] = {236770, 236800, 131073, 262143};
        for (int b = 0; b < TEST_B; ++b) h_lg[size_t(b) * TEST_V + size_t(exp_ids[b])] = 12.5f;
        float *d_lg = nullptr, *d_bv = nullptr; int32_t *d_bi = nullptr, *d_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_lg, h_lg.size() * 4u));
        CUDA_CHECK(cudaMalloc(&d_bv, size_t(TEST_B) * 128u * 4u));
        CUDA_CHECK(cudaMalloc(&d_bi, size_t(TEST_B) * 128u * 4u));
        CUDA_CHECK(cudaMalloc(&d_out, size_t(TEST_B) * 4u));
        CUDA_CHECK(cudaMemcpy(d_lg, h_lg.data(), h_lg.size() * 4u, cudaMemcpyHostToDevice));
        parallel_argmax_stage1_sm86<<<dim3(128, TEST_B), 128>>>(d_lg, d_bv, d_bi, TEST_V);
        parallel_argmax_stage2_sm86<<<dim3(1, TEST_B), 128>>>(d_bv, d_bi, d_out, 128);
        CUDA_CHECK(cudaDeviceSynchronize());
        int32_t got_ids[TEST_B] = {0, 0, 0, 0};
        CUDA_CHECK(cudaMemcpy(got_ids, d_out, sizeof(got_ids), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(d_lg)); CUDA_CHECK(cudaFree(d_bv)); CUDA_CHECK(cudaFree(d_bi)); CUDA_CHECK(cudaFree(d_out));
        for (int b = 0; b < TEST_B; ++b) if (got_ids[b] != exp_ids[b]) return 1;
    }

    CUDA_CHECK(cudaFree(d_x1)); CUDA_CHECK(cudaFree(d_x16));
    CUDA_CHECK(cudaFree(d_xhm)); CUDA_CHECK(cudaFree(d_xlo)); CUDA_CHECK(cudaFree(d_xsc)); CUDA_CHECK(cudaFree(d_xsq));
    CUDA_CHECK(cudaFree(d_xhi)); CUDA_CHECK(cudaFree(d_xlo_h)); CUDA_CHECK(cudaFree(d_y1)); CUDA_CHECK(cudaFree(d_y16));
    CUDA_CHECK(cudaFree(d_w4)); CUDA_CHECK(cudaFree(d_se4));
    CUDA_CHECK(cudaFree(d_w8)); CUDA_CHECK(cudaFree(d_sc8)); CUDA_CHECK(cudaFree(d_ecc8));
    CUDA_CHECK(cudaFree(d_can));

    if (out_faults) *out_faults = fs;
    const bool ok = (fs.b1_sec_pass == 3 && fs.b16_sec_pass == 4 && fs.ecc_sec_pass == 1 &&
                     fs.i8_b1_sec_pass == 3 && fs.i8_b16_sec_pass == 4 &&
                     fs.ded_rollback_pass == 3 && fs.iris_pass == 1 && fs.kv_oob_trap_pass);
    std::printf("GPU_SELFTEST_%s h16=%.2e h32=%.2e i8_b1=%.2e i8_b16=%.2e sec=%d/%d i8sec=%d/%d ded=%d oob=%d\n",
                ok ? "PASS" : "FAIL", fs.h16_rt_max_err, fs.h32_rt_max_err, fs.i8_b1_max_err, fs.i8_b16_max_err,
                fs.b1_sec_pass, fs.b16_sec_pass, fs.i8_b1_sec_pass, fs.i8_b16_sec_pass, fs.ded_rollback_pass,
                fs.kv_oob_trap_pass ? 1 : 0);
    return ok ? 0 : 1;
}

// ----------------------------------------------------------------------------
// Bare-Metal .slgb v4 Model Runtime
// ----------------------------------------------------------------------------

struct E4BV4Model {
    SlgbV4Header hdr{};
    std::vector<SlgbV4LinearDesc> linears;
    std::vector<RuntimeLayerDesc> layers;
    int32_t lin_ple_mod = -1;
    int32_t lin_embed = -1;
    size_t ple_norm_off = 0u;
    size_t final_norm_off = 0u;

    std::vector<float> inv_freq_slide;
    std::vector<float> inv_freq_full;
    std::vector<float> norms_f32;
    std::vector<uint64_t> lin_pack_off;

    uint64_t* d_w64 = nullptr;
    uint32_t* d_sc_ecc4 = nullptr;
    uint16_t* d_sc8 = nullptr;
    uint32_t* d_ecc32_8 = nullptr;
    float*    d_norms = nullptr;
    float*    d_inv_slide = nullptr;
    float*    d_inv_full = nullptr;

    uint8_t*  d_p5 = nullptr;
    size_t    p5_bytes = 0u;
    void*     d_k_slots[GEMMA4_NUM_KV_LAYERS]{};
    void*     d_v_slots[GEMMA4_NUM_KV_LAYERS]{};
    int       slot_t_cap[GEMMA4_NUM_KV_LAYERS]{};
    int       t_ctx_cap = 0;
    int       max_b = 0;
    KVMode    kv_mode = KVMode::BF16;

    uint8_t*  d_p7 = nullptr;
    float*    d_hid = nullptr;
    float*    d_scr = nullptr;
    float*    d_tmp1 = nullptr;
    float*    d_tmp2 = nullptr;
    float*    d_tmp3 = nullptr;
    float*    d_op = nullptr;
    float*    d_m = nullptr;
    float*    d_l = nullptr;
    int4*     d_xhm = nullptr;
    int2*     d_xlo = nullptr;
    float*    d_xsc = nullptr;
    int32_t*  d_xsq = nullptr;
    int4*     d_xhm2 = nullptr;
    int2*     d_xlo2 = nullptr;
    float*    d_xsc2 = nullptr;
    int32_t*  d_xsq2 = nullptr;
    __half*   d_xhi_T = nullptr;
    __half*   d_xlo_T = nullptr;
    float*    d_tok_ple = nullptr;
    float*    d_ple_in = nullptr;
    float*    d_logits = nullptr;
    float*    d_amax_v = nullptr;
    int32_t*  d_amax_i = nullptr;
    int32_t*  d_argmax_out = nullptr;
    int32_t*  d_pos = nullptr;
    int32_t*  d_tok_ids = nullptr;
    HoloSphereRazorCanary64* d_can = nullptr;

    void bind_p7_slices(int B_cap) {
        size_t off = 0u;
        auto alloc = [&](size_t bytes) -> uint8_t* {
            off = (off + 255u) & ~size_t(255u);
            if (off + bytes > ACTIVATION_SCRATCH_BYTES) {
                std::fprintf(stderr, "FATAL: P7 scratch overflow (%zu > %llu)\n", off + bytes, (unsigned long long)ACTIVATION_SCRATCH_BYTES);
                std::exit(3);
            }
            uint8_t* p = d_p7 + off;
            off += bytes;
            return p;
        };
        const size_t B = static_cast<size_t>(std::max(1, B_cap));
        d_hid    = reinterpret_cast<float*>(alloc(B * GEMMA4_HIDDEN_SIZE * 4u));
        d_scr    = reinterpret_cast<float*>(alloc(B * GEMMA4_HIDDEN_SIZE * 4u));
        // tmp1 holds up to 8 * B * 2560 or B * 10752 or 16 * B * 4096 split-K/T
        d_tmp1   = reinterpret_cast<float*>(alloc(std::max<size_t>(16u * B * 4096u, B * GEMMA4_INTERM_SIZE) * 4u));
        d_tmp2   = reinterpret_cast<float*>(alloc(B * GEMMA4_INTERM_SIZE * 4u));
        d_tmp3   = reinterpret_cast<float*>(alloc(B * 4096u * 4u));
        d_op     = reinterpret_cast<float*>(alloc(16u * B * 4096u * 4u));
        d_m      = reinterpret_cast<float*>(alloc(16u * B * GEMMA4_NUM_ATTN_HEADS * 4u));
        d_l      = reinterpret_cast<float*>(alloc(16u * B * GEMMA4_NUM_ATTN_HEADS * 4u));
        d_xhm    = reinterpret_cast<int4*>(alloc((GEMMA4_INTERM_SIZE / 8u) * sizeof(int4)));
        d_xlo    = reinterpret_cast<int2*>(alloc((GEMMA4_INTERM_SIZE / 8u) * sizeof(int2)));
        d_xsc    = reinterpret_cast<float*>(alloc((GEMMA4_INTERM_SIZE / 32u) * 4u));
        d_xsq    = reinterpret_cast<int32_t*>(alloc((GEMMA4_INTERM_SIZE / 32u) * 4u));
        d_xhm2   = reinterpret_cast<int4*>(alloc((GEMMA4_INTERM_SIZE / 8u) * sizeof(int4)));
        d_xlo2   = reinterpret_cast<int2*>(alloc((GEMMA4_INTERM_SIZE / 8u) * sizeof(int2)));
        d_xsc2   = reinterpret_cast<float*>(alloc((GEMMA4_INTERM_SIZE / 32u) * 4u));
        d_xsq2   = reinterpret_cast<int32_t*>(alloc((GEMMA4_INTERM_SIZE / 32u) * 4u));
        d_xhi_T  = reinterpret_cast<__half*>(alloc(GEMMA4_INTERM_SIZE * 16u * 2u));
        d_xlo_T  = reinterpret_cast<__half*>(alloc(GEMMA4_INTERM_SIZE * 16u * 2u));
        d_tok_ple = reinterpret_cast<float*>(alloc(B * GEMMA4_NUM_LAYERS * GEMMA4_PLE_DIM * 4u));
        d_ple_in  = reinterpret_cast<float*>(alloc(B * GEMMA4_NUM_LAYERS * GEMMA4_PLE_DIM * 4u));
        d_amax_v  = reinterpret_cast<float*>(alloc(B * 256u * 4u));
        d_amax_i  = reinterpret_cast<int32_t*>(alloc(B * 256u * 4u));
        d_argmax_out = reinterpret_cast<int32_t*>(alloc(B * 4u));
        d_pos     = reinterpret_cast<int32_t*>(alloc(B * 4u));
        d_tok_ids = reinterpret_cast<int32_t*>(alloc(B * 4u));
        d_can     = reinterpret_cast<HoloSphereRazorCanary64*>(alloc(sizeof(HoloSphereRazorCanary64)));
    }

    void rebind_kv_arena(int arena_max_b, int arena_t_cap, KVMode mode) {
        if (d_p5) { CUDA_CHECK(cudaFree(d_p5)); d_p5 = nullptr; }
        max_b = arena_max_b;
        t_ctx_cap = arena_t_cap;
        kv_mode = mode;
        size_t total = 0u;
        for (uint32_t l = 0u; l < GEMMA4_NUM_KV_LAYERS; ++l) {
            const uint32_t hd = layers[l].head_dim;
            const int tc = layers[l].is_full_attn ? arena_t_cap : std::min<int>(arena_t_cap, int(GEMMA4_SLIDING_WINDOW));
            slot_t_cap[l] = tc;
            const size_t one = static_cast<size_t>(kv_single_tensor_bytes(static_cast<uint32_t>(tc), hd, mode));
            total += 2u * one * static_cast<size_t>(arena_max_b);
        }
        p5_bytes = (total + 255u) & ~size_t(255u);
        CUDA_CHECK(cudaMalloc(&d_p5, p5_bytes));
        CUDA_CHECK(cudaMemset(d_p5, 0, p5_bytes));
        size_t off = 0u;
        for (uint32_t l = 0u; l < GEMMA4_NUM_KV_LAYERS; ++l) {
            const uint32_t hd = layers[l].head_dim;
            const size_t one = static_cast<size_t>(kv_single_tensor_bytes(static_cast<uint32_t>(slot_t_cap[l]), hd, mode)) * static_cast<size_t>(arena_max_b);
            d_k_slots[l] = static_cast<void*>(d_p5 + off); off += one;
            d_v_slots[l] = static_cast<void*>(d_p5 + off); off += one;
        }
    }

    bool load(const std::string& path, int arena_max_b, int arena_t_cap, KVMode mode, bool verify_only = false, uint64_t* out_secded_checked = nullptr) {
        uint64_t file_size = 0ULL; dev_t dev_id = 0; ino_t ino_id = 0;
        const int fd = open_regular_nofollow_fd(path, file_size, dev_id, ino_id);
        if (fd < 0) return false;
        auto close_guard = [&]() { ::close(fd); };
        if (file_size < sizeof(SlgbV4Header)) { close_guard(); return false; }
        if (!read_exact_fd(fd, &hdr, sizeof(hdr), nullptr)) { close_guard(); return false; }
        if (std::memcmp(hdr.magic, SLGB_V4_MAGIC, 8u) != 0 || hdr.version != SLGB_V4_VERSION) {
            std::fprintf(stderr, "Invalid .slgb v4 magic/version\n"); close_guard(); return false;
        }
        if (hdr.header_crc32 != compute_slgb_v4_header_crc32(hdr)) {
            std::fprintf(stderr, ".slgb v4 header CRC32 mismatch\n"); close_guard(); return false;
        }
        if (hdr.num_layers != GEMMA4_NUM_LAYERS || hdr.hidden_size != GEMMA4_HIDDEN_SIZE ||
            hdr.interm_size != GEMMA4_INTERM_SIZE || hdr.ple_dim != GEMMA4_PLE_DIM ||
            hdr.vocab_size != GEMMA4_VOCAB_SIZE || hdr.num_linears != SLGB_V4_TOTAL_LINEARS ||
            hdr.rot_mode != 1u || hdr.group_size != 32u || hdr.total_norms != NORM_SCALAR_PARAMS_FP32 ||
            hdr.reserved != 0u || hdr.total_w64 == 0ULL || hdr.total_sc == 0ULL ||
            !std::isfinite(hdr.emb_scale) || hdr.emb_scale <= 0.0f ||
            !std::isfinite(hdr.ple_proj_scale) || hdr.ple_proj_scale <= 0.0f ||
            !std::isfinite(hdr.ple_in_scale) || hdr.ple_in_scale <= 0.0f ||
            !std::isfinite(hdr.softcap) || hdr.softcap <= 0.0f) {
            std::fprintf(stderr, "Invalid .slgb v4 header invariants\n"); close_guard(); return false;
        }
        uint64_t meta_len = 0ULL, t_lin = 0ULL, t_w = 0ULL, t_s = 0ULL, layout_sum = 0ULL, exp_fsize = 0ULL;
        const uint64_t rope_norm_bytes = uint64_t(GEMMA4_SLIDING_HEAD_DIM / 2u + GEMMA4_GLOBAL_HEAD_DIM / 2u + hdr.total_norms) * 4ULL;
        if (!mul_u64_safe(hdr.num_linears, sizeof(SlgbV4LinearDesc), t_lin) ||
            !add_u64_safe(t_lin, rope_norm_bytes, meta_len) ||
            !mul_u64_safe(hdr.total_w64, 8ULL, t_w) ||
            !mul_u64_safe(hdr.total_sc, 2ULL, t_s) ||
            !add_u64_safe(meta_len, t_w, layout_sum) ||
            !add_u64_safe(layout_sum, t_s, layout_sum) ||
            !add_u64_safe(layout_sum, hdr.total_w64, layout_sum) ||
            layout_sum != hdr.payload_bytes ||
            !add_u64_safe(sizeof(SlgbV4Header), hdr.payload_bytes, exp_fsize) ||
            exp_fsize != file_size) {
            std::fprintf(stderr, ".slgb v4 byte layout / size mismatch\n"); close_guard(); return false;
        }

        uint32_t payload_crc = 0u;
        linears.resize(hdr.num_linears);
        inv_freq_slide.resize(GEMMA4_SLIDING_HEAD_DIM / 2u);
        inv_freq_full.resize(GEMMA4_GLOBAL_HEAD_DIM / 2u);
        norms_f32.resize(hdr.total_norms);
        std::vector<uint64_t> h_w64(hdr.total_w64);
        std::vector<uint16_t> h_sc(hdr.total_sc);
        std::vector<uint8_t>  h_ecc(hdr.total_w64);

        if (!read_exact_fd(fd, linears.data(), linears.size() * sizeof(SlgbV4LinearDesc), &payload_crc) ||
            !read_exact_fd(fd, inv_freq_slide.data(), inv_freq_slide.size() * 4u, &payload_crc) ||
            !read_exact_fd(fd, inv_freq_full.data(), inv_freq_full.size() * 4u, &payload_crc) ||
            !read_exact_fd(fd, norms_f32.data(), norms_f32.size() * 4u, &payload_crc) ||
            !read_exact_fd(fd, h_w64.data(), h_w64.size() * 8u, &payload_crc) ||
            !read_exact_fd(fd, h_sc.data(), h_sc.size() * 2u, &payload_crc) ||
            !read_exact_fd(fd, h_ecc.data(), h_ecc.size(), &payload_crc)) {
            std::fprintf(stderr, "Truncated .slgb v4 payload read\n"); close_guard(); return false;
        }
        const bool stat_ok = verify_post_read_stat(fd, file_size, dev_id, ino_id);
        close_guard();
        if (!stat_ok) { std::fprintf(stderr, ".slgb v4 post-read fstat changed\n"); return false; }
        if (static_cast<uint64_t>(payload_crc) != hdr.payload_crc32) {
            std::fprintf(stderr, ".slgb v4 payload CRC32 mismatch: got=0x%08x exp=0x%08llx\n",
                         payload_crc, (unsigned long long)hdr.payload_crc32);
            return false;
        }
        for (float v : inv_freq_slide) if (!std::isfinite(v)) return false;
        for (float v : inv_freq_full) if (!std::isfinite(v)) return false;
        for (float v : norms_f32) if (!std::isfinite(v)) return false;

        // Validate all 344 linear descriptors & bind layer table
        layers.assign(GEMMA4_NUM_LAYERS, RuntimeLayerDesc{});
        for (uint32_t l = 0u; l < GEMMA4_NUM_LAYERS; ++l) {
            auto& L = layers[l];
            L.layer_idx = l;
            L.is_full_attn = ((l % 6u) == 5u) ? 1u : 0u;
            L.is_kv_shared = (l >= GEMMA4_FIRST_SHARED_LAYER) ? 1u : 0u;
            L.head_dim = L.is_full_attn ? GEMMA4_GLOBAL_HEAD_DIM : GEMMA4_SLIDING_HEAD_DIM;
            L.interm_size = GEMMA4_INTERM_SIZE;
            L.kv_slot = L.is_kv_shared ? (L.is_full_attn ? GEMMA4_KV_STORE_FULL : GEMMA4_KV_STORE_SLIDING) : l;
            L.sliding_window = L.is_full_attn ? -1 : int32_t(GEMMA4_SLIDING_WINDOW);
            L.lin_q = L.lin_k = L.lin_v = L.lin_o = L.lin_gate = L.lin_up = L.lin_down = L.lin_ple_gate = L.lin_ple_proj = -1;
        }
        size_t nc = 0u;
        for (uint32_t l = 0u; l < GEMMA4_NUM_LAYERS; ++l) {
            auto& L = layers[l];
            const uint32_t hd = L.head_dim;
            L.off_in_nw = nc; nc += GEMMA4_HIDDEN_SIZE;
            L.off_qn_w  = nc; nc += hd;
            L.off_pa_nw = nc; nc += GEMMA4_HIDDEN_SIZE;
            L.off_pf_nw = nc; nc += GEMMA4_HIDDEN_SIZE;
            L.off_pff_nw = nc; nc += GEMMA4_HIDDEN_SIZE;
            L.off_ppl_nw = nc; nc += GEMMA4_HIDDEN_SIZE;
            if (!L.is_kv_shared) { L.off_kn_w = nc; nc += hd; }
            L.layer_scalar = norms_f32[nc++];
        }
        ple_norm_off = nc; nc += GEMMA4_PLE_DIM;
        final_norm_off = nc; nc += GEMMA4_HIDDEN_SIZE;
        if (nc != norms_f32.size()) { std::fprintf(stderr, "Norm cursor mismatch\n"); return false; }

        uint64_t w_cur = 0ULL, s_cur = 0ULL, cnt_8b = 0ULL;
        lin_ple_mod = -1; lin_embed = -1;
        for (uint32_t i = 0u; i < hdr.num_linears; ++i) {
            const auto& d = linears[i];
            if ((d.bits != 4u && d.bits != 8u) || d.rows == 0u || d.cols == 0u || (d.cols % 32u) != 0u) return false;
            if (d.w64_off != w_cur || d.sc_off != s_cur) return false;
            const uint64_t need_w = (uint64_t(d.rows) * uint64_t(d.cols)) / (d.bits == 4u ? 16ULL : 8ULL);
            const uint64_t need_s = uint64_t(d.rows) * uint64_t(d.cols / 32u);
            w_cur += need_w; s_cur += need_s;
            if (d.bits == 8u) cnt_8b++;
            if (d.layer_idx == -1) {
                if (d.role_id == ROLE_PLE_MOD && d.rows == GEMMA4_NUM_LAYERS * GEMMA4_PLE_DIM && d.cols == GEMMA4_HIDDEN_SIZE) lin_ple_mod = int32_t(i);
                else if (d.role_id == ROLE_EMBED && d.rows == GEMMA4_VOCAB_SIZE && d.cols == GEMMA4_HIDDEN_SIZE && d.bits == 4u) lin_embed = int32_t(i);
                else return false;
            } else if (d.layer_idx >= 0 && d.layer_idx < int32_t(GEMMA4_NUM_LAYERS)) {
                auto& L = layers[static_cast<size_t>(d.layer_idx)];
                const uint32_t qd = GEMMA4_NUM_ATTN_HEADS * L.head_dim;
                const uint32_t kvd = GEMMA4_NUM_KV_HEADS * L.head_dim;
                if (d.role_id == ROLE_Q_PROJ && d.rows == qd && d.cols == GEMMA4_HIDDEN_SIZE) L.lin_q = int32_t(i);
                else if (d.role_id == ROLE_K_PROJ && !L.is_kv_shared && d.rows == kvd && d.cols == GEMMA4_HIDDEN_SIZE) L.lin_k = int32_t(i);
                else if (d.role_id == ROLE_V_PROJ && !L.is_kv_shared && d.rows == kvd && d.cols == GEMMA4_HIDDEN_SIZE) L.lin_v = int32_t(i);
                else if (d.role_id == ROLE_O_PROJ && d.rows == GEMMA4_HIDDEN_SIZE && d.cols == qd) L.lin_o = int32_t(i);
                else if (d.role_id == ROLE_GATE && d.rows == GEMMA4_INTERM_SIZE && d.cols == GEMMA4_HIDDEN_SIZE) L.lin_gate = int32_t(i);
                else if (d.role_id == ROLE_UP && d.rows == GEMMA4_INTERM_SIZE && d.cols == GEMMA4_HIDDEN_SIZE) L.lin_up = int32_t(i);
                else if (d.role_id == ROLE_DOWN && d.rows == GEMMA4_HIDDEN_SIZE && d.cols == GEMMA4_INTERM_SIZE) L.lin_down = int32_t(i);
                else if (d.role_id == ROLE_PLE_GATE && d.rows == GEMMA4_PLE_DIM && d.cols == GEMMA4_HIDDEN_SIZE) L.lin_ple_gate = int32_t(i);
                else if (d.role_id == ROLE_PLE_PROJ && d.rows == GEMMA4_HIDDEN_SIZE && d.cols == GEMMA4_PLE_DIM) L.lin_ple_proj = int32_t(i);
                else return false;
            } else {
                return false;
            }
        }
        if (w_cur != hdr.total_w64 || s_cur != hdr.total_sc || cnt_8b != hdr.farkas_upgraded || lin_ple_mod < 0 || lin_embed < 0) return false;
        for (uint32_t l = 0u; l < GEMMA4_NUM_LAYERS; ++l) {
            const auto& L = layers[l];
            if (L.lin_q < 0 || L.lin_o < 0 || L.lin_gate < 0 || L.lin_up < 0 || L.lin_down < 0 || L.lin_ple_gate < 0 || L.lin_ple_proj < 0) return false;
            if (!L.is_kv_shared && (L.lin_k < 0 || L.lin_v < 0)) return false;
        }

        if (verify_only) {
            // Verify 100% of SECDED(72,64) words on CPU
            uint64_t bad_ecc = 0ULL;
            for (uint64_t k = 0ULL; k < hdr.total_w64; ++k) {
                if (secded72_encode64_cpu(h_w64[k]) != static_cast<uint32_t>(h_ecc[k])) {
                    bad_ecc++;
                    break;
                }
            }
            if (out_secded_checked) *out_secded_checked = hdr.total_w64;
            if (bad_ecc != 0ULL) {
                std::fprintf(stderr, "SECDED72 mismatch in .slgb v4 verify!\n");
                return false;
            }
            return true;
        }

        // Pack 4-bit (sc_u16 + ecc16 -> uint32_t d_sc_ecc4) and 8-bit (sc_u16 + ecc32) with ZERO extra VRAM!
        lin_pack_off.assign(hdr.num_linears, 0ULL);
        uint64_t n_grp4 = 0ULL, n_grp8 = 0ULL;
        for (uint32_t i = 0u; i < hdr.num_linears; ++i) {
            const auto& d = linears[i];
            const uint64_t ng = uint64_t(d.rows) * uint64_t(d.cols / 32u);
            if (d.bits == 4u) { lin_pack_off[i] = n_grp4; n_grp4 += ng; }
            else { lin_pack_off[i] = n_grp8; n_grp8 += ng; }
        }
        if (n_grp4 * 4ULL + n_grp8 * 6ULL != hdr.total_sc * 2ULL + hdr.total_w64) {
            std::fprintf(stderr, "Packed sc/ecc byte invariant mismatch\n");
            return false;
        }
        std::vector<uint32_t> h_se4(n_grp4);
        std::vector<uint16_t> h_sc8(n_grp8);
        std::vector<uint32_t> h_e32_8(n_grp8);
        for (uint32_t i = 0u; i < hdr.num_linears; ++i) {
            const auto& d = linears[i];
            const uint64_t ng = uint64_t(d.rows) * uint64_t(d.cols / 32u);
            const uint64_t po = lin_pack_off[i];
            if (d.bits == 4u) {
                for (uint64_t g = 0ULL; g < ng; ++g) {
                    const uint32_t sc_u16 = static_cast<uint32_t>(h_sc[d.sc_off + g]);
                    const uint32_t e0 = static_cast<uint32_t>(h_ecc[d.w64_off + g * 2ULL + 0ULL]);
                    const uint32_t e1 = static_cast<uint32_t>(h_ecc[d.w64_off + g * 2ULL + 1ULL]);
                    h_se4[po + g] = sc_u16 | (e0 << 16) | (e1 << 24);
                }
            } else {
                for (uint64_t g = 0ULL; g < ng; ++g) {
                    h_sc8[po + g] = h_sc[d.sc_off + g];
                    const uint32_t e0 = static_cast<uint32_t>(h_ecc[d.w64_off + g * 4ULL + 0ULL]);
                    const uint32_t e1 = static_cast<uint32_t>(h_ecc[d.w64_off + g * 4ULL + 1ULL]);
                    const uint32_t e2 = static_cast<uint32_t>(h_ecc[d.w64_off + g * 4ULL + 2ULL]);
                    const uint32_t e3 = static_cast<uint32_t>(h_ecc[d.w64_off + g * 4ULL + 3ULL]);
                    h_e32_8[po + g] = e0 | (e1 << 8) | (e2 << 16) | (e3 << 24);
                }
            }
        }

        // Upload to GPU AFTER full header + payload CRC32 + shape validation
        upload_kv_sign_masks_to_gpu();
        CUDA_CHECK(cudaMalloc(&d_w64, h_w64.size() * 8u));
        CUDA_CHECK(cudaMalloc(&d_sc_ecc4, h_se4.size() * 4u));
        CUDA_CHECK(cudaMalloc(&d_sc8, h_sc8.size() * 2u));
        CUDA_CHECK(cudaMalloc(&d_ecc32_8, h_e32_8.size() * 4u));
        CUDA_CHECK(cudaMalloc(&d_norms, norms_f32.size() * 4u));
        CUDA_CHECK(cudaMalloc(&d_inv_slide, inv_freq_slide.size() * 4u));
        CUDA_CHECK(cudaMalloc(&d_inv_full, inv_freq_full.size() * 4u));
        CUDA_CHECK(cudaMemcpy(d_w64, h_w64.data(), h_w64.size() * 8u, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sc_ecc4, h_se4.data(), h_se4.size() * 4u, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sc8, h_sc8.data(), h_sc8.size() * 2u, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ecc32_8, h_e32_8.data(), h_e32_8.size() * 4u, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_norms, norms_f32.data(), norms_f32.size() * 4u, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_inv_slide, inv_freq_slide.data(), inv_freq_slide.size() * 4u, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_inv_full, inv_freq_full.data(), inv_freq_full.size() * 4u, cudaMemcpyHostToDevice));

        CUDA_CHECK(cudaMalloc(&d_p7, ACTIVATION_SCRATCH_BYTES));
        CUDA_CHECK(cudaMemset(d_p7, 0, ACTIVATION_SCRATCH_BYTES));
        bind_p7_slices(arena_max_b);
        CUDA_CHECK(cudaMalloc(&d_logits, size_t(std::max(1, arena_max_b)) * GEMMA4_VOCAB_SIZE * 4u));
        rebind_kv_arena(arena_max_b, arena_t_cap, mode);
        return true;
    }

    void free_all() {
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_w64); cf(d_sc_ecc4); cf(d_sc8); cf(d_ecc32_8); cf(d_norms); cf(d_inv_slide); cf(d_inv_full);
        cf(d_p5); cf(d_p7); cf(d_logits);
    }

    // Dispatch any linear (bits in {4, 8}) for B=1
    template<int TPR, int SPLIT_K, int MAX_GRP>
    void emit_linear_b1(cudaStream_t st, int32_t lin_idx, const int4* xhm, const int2* xlo, const float* xsc, const int32_t* xsq, float* y_out, float softcap) {
        const auto& ld = linears[static_cast<size_t>(lin_idx)];
        const uint4* w_ptr = reinterpret_cast<const uint4*>(d_w64 + ld.w64_off);
        const uint64_t po = lin_pack_off[static_cast<size_t>(lin_idx)];
        constexpr int RPC = (128 / TPR) * 2;
        const dim3 grid((int(ld.rows) + RPC - 1) / RPC, SPLIT_K);
        if (ld.bits == 4u) {
            gemv_b1_dp4a22_2row_smem_sk_v4_sm86<TPR, SPLIT_K, MAX_GRP><<<grid, 128, 0, st>>>(
                xhm, xlo, xsc, xsq, w_ptr, d_sc_ecc4 + po, y_out, d_can, softcap, int(ld.rows), int(ld.cols));
        } else {
            gemv_b1_dp4a22_i8_2row_smem_sk_v4_sm86<TPR, SPLIT_K, MAX_GRP><<<grid, 128, 0, st>>>(
                xhm, xlo, xsc, w_ptr, d_sc8 + po, d_ecc32_8 + po, y_out, d_can, softcap, int(ld.rows), int(ld.cols));
        }
    }

    template<int TPR, int SPLIT_K>
    void emit_linear_b1_nosmem(cudaStream_t st, int32_t lin_idx, const int4* xhm, const int2* xlo, const float* xsc, const int32_t* xsq, float* y_out, float softcap) {
        const auto& ld = linears[static_cast<size_t>(lin_idx)];
        const uint4* w_ptr = reinterpret_cast<const uint4*>(d_w64 + ld.w64_off);
        const uint64_t po = lin_pack_off[static_cast<size_t>(lin_idx)];
        constexpr int RPC = 128 / TPR;
        const dim3 grid((int(ld.rows) + RPC - 1) / RPC, SPLIT_K);
        if (ld.bits == 4u) {
            gemv_b1_dp4a22_v4_sm86<TPR, SPLIT_K><<<grid, 128, 0, st>>>(
                xhm, xlo, xsc, xsq, w_ptr, d_sc_ecc4 + po, y_out, d_can, softcap, int(ld.rows), int(ld.cols));
        } else {
            gemv_b1_dp4a22_i8_v4_sm86<TPR, SPLIT_K><<<grid, 128, 0, st>>>(
                xhm, xlo, xsc, w_ptr, d_sc8 + po, d_ecc32_8 + po, y_out, d_can, softcap, int(ld.rows), int(ld.cols));
        }
    }

    template<int SPLIT_K>
    void emit_linear_b16(cudaStream_t st, int32_t lin_idx, const __half* xhi, const __half* xlo, float* y_out, float softcap, int B) {
        const auto& ld = linears[static_cast<size_t>(lin_idx)];
        const uint4* w_ptr = reinterpret_cast<const uint4*>(d_w64 + ld.w64_off);
        const uint64_t po = lin_pack_off[static_cast<size_t>(lin_idx)];
        const dim3 grid((int(ld.rows) + 63) / 64, SPLIT_K);
        if (ld.bits == 4u) {
            gemm_b16_hmma_64x16_k64_sk_v4_sm86<SPLIT_K><<<grid, 128, 0, st>>>(
                xhi, xlo, w_ptr, d_sc_ecc4 + po, y_out, d_can, softcap, B, int(ld.rows), int(ld.cols));
        } else {
            gemm_b16_hmma_i8_64x16_k64_sk_v4_sm86<SPLIT_K><<<grid, 128, 0, st>>>(
                xhi, xlo, w_ptr, d_sc8 + po, d_ecc32_8 + po, y_out, d_can, softcap, B, int(ld.rows), int(ld.cols));
        }
    }

    void emit_embed_and_ple(cudaStream_t st, int B) {
        const auto& llm = linears[static_cast<size_t>(lin_embed)];
        embed_lookup_g32_v4_sm86<1><<<dim3((GEMMA4_HIDDEN_SIZE >> 5) / 4, B), 128, 0, st>>>(
            reinterpret_cast<const uint4*>(d_w64 + llm.w64_off), d_sc_ecc4 + lin_pack_off[static_cast<size_t>(lin_embed)],
            d_tok_ids, d_hid, d_can, hdr.emb_scale, B, GEMMA4_HIDDEN_SIZE);
        if (B <= 1) {
            stageA_norm_res_v2_sm86<<<1, 256, 0, st>>>(d_hid, 1, nullptr, nullptr, 1.0f, nullptr, nullptr, d_scr, GEMMA4_HIDDEN_SIZE, GEMMA4_RMS_NORM_EPS);
            stageB_parallel_rot_q22_sm86<1><<<(GEMMA4_HIDDEN_SIZE >> 5) / 4, 128, 0, st>>>(d_scr, d_xhm, d_xlo, d_xsc, d_xsq, 1, GEMMA4_HIDDEN_SIZE);
            emit_linear_b1<8, 1, 80>(st, lin_ple_mod, d_xhm, d_xlo, d_xsc, d_xsq, d_tmp1, 0.0f);
        } else {
            norm_b16_smem_stageA_sm86<<<B, 128, 0, st>>>(d_hid, 1, nullptr, nullptr, 1.0f, nullptr, nullptr, d_scr, B, GEMMA4_HIDDEN_SIZE, GEMMA4_RMS_NORM_EPS);
            rot_fp16split_b16_coalesced_sm86<1><<<GEMMA4_HIDDEN_SIZE >> 5, 128, 0, st>>>(d_scr, d_xhi_T, d_xlo_T, B, GEMMA4_HIDDEN_SIZE);
            emit_linear_b16<1>(st, lin_ple_mod, d_xhi_T, d_xlo_T, d_tmp1, 0.0f, B);
        }
        ple_combine_tok_ctx_sm86<<<dim3(GEMMA4_NUM_LAYERS, B), 128, 0, st>>>(
            d_tmp1, d_norms + ple_norm_off, d_tok_ple, d_ple_in, hdr.ple_proj_scale, hdr.ple_in_scale, B, GEMMA4_NUM_LAYERS, GEMMA4_PLE_DIM, GEMMA4_RMS_NORM_EPS);
    }

    void emit_single_layer(
        cudaStream_t st, int l, int B, int use_split_t,
        float& prev_scalar, const float*& prev_post_ple_nw, int& prev_active, int& prev_n_sp
    ) {
        const auto& L = layers[static_cast<size_t>(l)];
        const int hd = int(L.head_dim);
        const int interm = int(L.interm_size);
        const int kv_ro = int(L.is_kv_shared);
        const int sw = L.sliding_window;
        const float* inv_f = L.is_full_attn ? d_inv_full : d_inv_slide;
        void* kc = d_k_slots[L.kv_slot];
        void* vc = d_v_slots[L.kv_slot];
        const int q_dim = GEMMA4_NUM_ATTN_HEADS * hd;
        const int kv_dim = GEMMA4_NUM_KV_HEADS * hd;

        if (B <= 1) {
            auto norm_b1 = [&](const float* vp, int nsp, const float* rin, const float* nwp, float scp, const float* nwpre, float* rout) {
                stageA_norm_res_v2_sm86<<<1, 256, 0, st>>>(vp, nsp, rin, nwp, scp, nwpre, rout, d_scr, GEMMA4_HIDDEN_SIZE, GEMMA4_RMS_NORM_EPS);
                stageB_parallel_rot_q22_sm86<1><<<(GEMMA4_HIDDEN_SIZE >> 5) / 4, 128, 0, st>>>(d_scr, d_xhm, d_xlo, d_xsc, d_xsq, 1, GEMMA4_HIDDEN_SIZE);
            };
            norm_b1(prev_active ? d_tmp1 : d_hid, prev_active ? prev_n_sp : 1,
                    prev_active ? d_hid : nullptr, prev_active ? prev_post_ple_nw : nullptr, prev_active ? prev_scalar : 1.0f,
                    d_norms + L.off_in_nw, d_hid);

            const auto& lq = linears[static_cast<size_t>(L.lin_q)];
            if (!kv_ro) {
                const auto& lk = linears[static_cast<size_t>(L.lin_k)];
                const auto& lv = linears[static_cast<size_t>(L.lin_v)];
                if (lq.bits == 4u && lk.bits == 4u && lv.bits == 4u) {
                    const int n_ctas = (q_dim + 31) / 32 + (kv_dim + 31) / 32 + (kv_dim + 31) / 32;
                    gemv_b1_qkv_fused_2row_smem_v4_sm86<<<n_ctas, 128, 0, st>>>(
                        d_xhm, d_xlo, d_xsc, d_xsq,
                        reinterpret_cast<const uint4*>(d_w64 + lq.w64_off), d_sc_ecc4 + lin_pack_off[static_cast<size_t>(L.lin_q)], q_dim, d_tmp1,
                        reinterpret_cast<const uint4*>(d_w64 + lk.w64_off), d_sc_ecc4 + lin_pack_off[static_cast<size_t>(L.lin_k)], kv_dim, d_tmp2,
                        reinterpret_cast<const uint4*>(d_w64 + lv.w64_off), d_sc_ecc4 + lin_pack_off[static_cast<size_t>(L.lin_v)], kv_dim, d_tmp3,
                        d_can, GEMMA4_HIDDEN_SIZE);
                } else if (lq.bits == 4u && lk.bits == 4u) {
                    const int n_ctas = (q_dim + 31) / 32 + (kv_dim + 31) / 32;
                    gemv_b1_qkv_fused_2row_smem_v4_sm86<<<n_ctas, 128, 0, st>>>(
                        d_xhm, d_xlo, d_xsc, d_xsq,
                        reinterpret_cast<const uint4*>(d_w64 + lq.w64_off), d_sc_ecc4 + lin_pack_off[static_cast<size_t>(L.lin_q)], q_dim, d_tmp1,
                        reinterpret_cast<const uint4*>(d_w64 + lk.w64_off), d_sc_ecc4 + lin_pack_off[static_cast<size_t>(L.lin_k)], kv_dim, d_tmp2,
                        nullptr, nullptr, 0, nullptr,
                        d_can, GEMMA4_HIDDEN_SIZE);
                    emit_linear_b1<32, 1, 80>(st, L.lin_v, d_xhm, d_xlo, d_xsc, d_xsq, d_tmp3, 0.0f);
                } else {
                    emit_linear_b1<8, 1, 80>(st, L.lin_q, d_xhm, d_xlo, d_xsc, d_xsq, d_tmp1, 0.0f);
                    emit_linear_b1<32, 1, 80>(st, L.lin_k, d_xhm, d_xlo, d_xsc, d_xsq, d_tmp2, 0.0f);
                    emit_linear_b1<32, 1, 80>(st, L.lin_v, d_xhm, d_xlo, d_xsc, d_xsq, d_tmp3, 0.0f);
                }
            } else {
                emit_linear_b1<8, 1, 80>(st, L.lin_q, d_xhm, d_xlo, d_xsc, d_xsq, d_tmp1, 0.0f);
            }

            if (kv_mode == KVMode::HAD163_3B3B) {
                if (hd == 256) {
                    qkv_norm_rope_kv_write_3b3b_sm86<256><<<dim3(GEMMA4_NUM_ATTN_HEADS + (kv_ro ? 0 : 2), 1), 256, 0, st>>>(
                        d_tmp1, d_tmp2, d_tmp3, d_norms + L.off_qn_w, kv_ro ? nullptr : (d_norms + L.off_kn_w), inv_f,
                        static_cast<uint8_t*>(kc), static_cast<uint8_t*>(vc), d_pos, d_can,
                        1, GEMMA4_NUM_ATTN_HEADS, GEMMA4_NUM_KV_HEADS, int(L.kv_slot), slot_t_cap[L.kv_slot], t_ctx_cap, GEMMA4_RMS_NORM_EPS, kv_ro);
                    if (use_split_t) {
                        attention_kv_3b3b_split_sm86<16, 256><<<dim3(GEMMA4_NUM_ATTN_HEADS, 16), 256, 0, st>>>(
                            d_tmp1, static_cast<const uint8_t*>(kc), static_cast<const uint8_t*>(vc), d_op, d_m, d_l, d_pos, d_can,
                            1, GEMMA4_NUM_ATTN_HEADS, GEMMA4_NUM_KV_HEADS, int(L.kv_slot), slot_t_cap[L.kv_slot], t_ctx_cap, sw);
                        attention_merge_3b3b_f32_sm86<16, 256><<<dim3(GEMMA4_NUM_ATTN_HEADS, 1), 256, 0, st>>>(
                            d_op, d_m, d_l, d_tmp2, 1, GEMMA4_NUM_ATTN_HEADS, int(L.kv_slot));
                    } else {
                        attention_kv_3b3b_split_sm86<1, 256><<<dim3(GEMMA4_NUM_ATTN_HEADS, 1), 256, 0, st>>>(
                            d_tmp1, static_cast<const uint8_t*>(kc), static_cast<const uint8_t*>(vc), d_tmp2, nullptr, nullptr, d_pos, d_can,
                            1, GEMMA4_NUM_ATTN_HEADS, GEMMA4_NUM_KV_HEADS, int(L.kv_slot), slot_t_cap[L.kv_slot], t_ctx_cap, sw);
                    }
                } else {
                    qkv_norm_rope_kv_write_3b3b_sm86<512><<<dim3(GEMMA4_NUM_ATTN_HEADS + (kv_ro ? 0 : 2), 1), 256, 0, st>>>(
                        d_tmp1, d_tmp2, d_tmp3, d_norms + L.off_qn_w, kv_ro ? nullptr : (d_norms + L.off_kn_w), inv_f,
                        static_cast<uint8_t*>(kc), static_cast<uint8_t*>(vc), d_pos, d_can,
                        1, GEMMA4_NUM_ATTN_HEADS, GEMMA4_NUM_KV_HEADS, int(L.kv_slot), slot_t_cap[L.kv_slot], t_ctx_cap, GEMMA4_RMS_NORM_EPS, kv_ro);
                    if (use_split_t) {
                        attention_kv_3b3b_split_sm86<16, 512><<<dim3(GEMMA4_NUM_ATTN_HEADS, 16), 256, 0, st>>>(
                            d_tmp1, static_cast<const uint8_t*>(kc), static_cast<const uint8_t*>(vc), d_op, d_m, d_l, d_pos, d_can,
                            1, GEMMA4_NUM_ATTN_HEADS, GEMMA4_NUM_KV_HEADS, int(L.kv_slot), slot_t_cap[L.kv_slot], t_ctx_cap, sw);
                        attention_merge_3b3b_f32_sm86<16, 512><<<dim3(GEMMA4_NUM_ATTN_HEADS, 1), 256, 0, st>>>(
                            d_op, d_m, d_l, d_tmp2, 1, GEMMA4_NUM_ATTN_HEADS, int(L.kv_slot));
                    } else {
                        attention_kv_3b3b_split_sm86<1, 512><<<dim3(GEMMA4_NUM_ATTN_HEADS, 1), 256, 0, st>>>(
                            d_tmp1, static_cast<const uint8_t*>(kc), static_cast<const uint8_t*>(vc), d_tmp2, nullptr, nullptr, d_pos, d_can,
                            1, GEMMA4_NUM_ATTN_HEADS, GEMMA4_NUM_KV_HEADS, int(L.kv_slot), slot_t_cap[L.kv_slot], t_ctx_cap, sw);
                    }
                }
                stageB_parallel_rot_q22_sm86<1><<<dim3((q_dim >> 5) / 4, 1), 128, 0, st>>>(d_tmp2, d_xhm, d_xlo, d_xsc, d_xsq, 1, q_dim);
            } else {
                const int is_bf16 = (kv_mode == KVMode::BF16) ? 1 : 0;
                qkv_norm_rope_kv_write_v4_sm86<<<dim3(GEMMA4_NUM_ATTN_HEADS + (kv_ro ? 0 : 2), 1), 128, 0, st>>>(
                    d_tmp1, d_tmp2, d_tmp3, d_norms + L.off_qn_w, kv_ro ? nullptr : (d_norms + L.off_kn_w), inv_f,
                    kc, vc, d_pos, d_can, 1, GEMMA4_NUM_ATTN_HEADS, GEMMA4_NUM_KV_HEADS, hd, slot_t_cap[L.kv_slot], t_ctx_cap, GEMMA4_RMS_NORM_EPS, kv_ro, is_bf16);
                if (use_split_t) {
                    attention_kv_split_v4_sm86<16><<<dim3(GEMMA4_NUM_ATTN_HEADS, 16), 128, 0, st>>>(
                        d_tmp1, kc, vc, d_op, d_m, d_l, d_pos, d_can, 1, GEMMA4_NUM_ATTN_HEADS, GEMMA4_NUM_KV_HEADS, hd, slot_t_cap[L.kv_slot], t_ctx_cap, sw, is_bf16);
                    attention_merge_rot_q22_fast_sm86<16, 1><<<dim3((q_dim >> 5) / 4, 1), 128, 0, st>>>(
                        d_op, d_m, d_l, d_xhm, d_xlo, d_xsc, d_xsq, 1, GEMMA4_NUM_ATTN_HEADS, hd);
                } else {
                    attention_kv_split_v4_sm86<1><<<dim3(GEMMA4_NUM_ATTN_HEADS, 1), 128, 0, st>>>(
                        d_tmp1, kc, vc, d_tmp2, nullptr, nullptr, d_pos, d_can, 1, GEMMA4_NUM_ATTN_HEADS, GEMMA4_NUM_KV_HEADS, hd, slot_t_cap[L.kv_slot], t_ctx_cap, sw, is_bf16);
                    stageB_parallel_rot_q22_sm86<1><<<dim3((q_dim >> 5) / 4, 1), 128, 0, st>>>(d_tmp2, d_xhm, d_xlo, d_xsc, d_xsq, 1, q_dim);
                }
            }

            emit_linear_b1<8, 4, 48>(st, L.lin_o, d_xhm, d_xlo, d_xsc, d_xsq, d_tmp1, 0.0f);
            norm_b1(d_tmp1, 4, d_hid, d_norms + L.off_pa_nw, 1.0f, d_norms + L.off_pf_nw, d_hid);

            const auto& lg = linears[static_cast<size_t>(L.lin_gate)];
            const auto& lu = linears[static_cast<size_t>(L.lin_up)];
            if (lg.bits == 4u && lu.bits == 4u) {
                gemv_b1_geglu_rot_q22_smem_v4_sm86<1><<<interm / 32, 256, 0, st>>>(
                    d_xhm, d_xlo, d_xsc, d_xsq,
                    reinterpret_cast<const uint4*>(d_w64 + lg.w64_off), d_sc_ecc4 + lin_pack_off[static_cast<size_t>(L.lin_gate)],
                    reinterpret_cast<const uint4*>(d_w64 + lu.w64_off), d_sc_ecc4 + lin_pack_off[static_cast<size_t>(L.lin_up)],
                    d_xhm2, d_xlo2, d_xsc2, d_xsq2, d_can, interm, GEMMA4_HIDDEN_SIZE);
            } else {
                emit_linear_b1<8, 1, 80>(st, L.lin_gate, d_xhm, d_xlo, d_xsc, d_xsq, d_tmp1, 0.0f);
                emit_linear_b1<8, 1, 80>(st, L.lin_up,   d_xhm, d_xlo, d_xsc, d_xsq, d_tmp2, 0.0f);
                fused_geglu_from_buf_rot_q22_sm86<1><<<(interm >> 5) / 4, 128, 0, st>>>(
                    d_tmp1, d_tmp2, d_xhm2, d_xlo2, d_xsc2, d_xsq2, interm);
            }
            emit_linear_b1<8, 8, 48>(st, L.lin_down, d_xhm2, d_xlo2, d_xsc2, d_xsq2, d_tmp1, 0.0f);
            norm_b1(d_tmp1, 8, d_hid, d_norms + L.off_pff_nw, 1.0f, nullptr, d_hid);

            emit_linear_b1<16, 5, 16>(st, L.lin_ple_gate, d_xhm, d_xlo, d_xsc, d_xsq, d_tmp1, 0.0f);
            fused_ple_act_256_rot_q22_sm86<1><<<1, 256, 0, st>>>(
                d_tmp1, 5, d_ple_in + l * GEMMA4_PLE_DIM, d_xhm, d_xlo, d_xsc, d_xsq, 1, GEMMA4_PLE_DIM);
            emit_linear_b1<8, 1, 48>(st, L.lin_ple_proj, d_xhm, d_xlo, d_xsc, d_xsq, d_tmp1, 0.0f);
            prev_n_sp = 1;
        } else {
            auto norm_b16 = [&](const float* vp, int nsp, const float* rin, const float* nwp, float scp, const float* nwpre, float* rout, int D) {
                norm_b16_smem_stageA_sm86<<<B, 128, 0, st>>>(vp, nsp, rin, nwp, scp, nwpre, rout, d_scr, B, D, GEMMA4_RMS_NORM_EPS);
                rot_fp16split_b16_coalesced_sm86<1><<<D >> 5, 128, 0, st>>>(d_scr, d_xhi_T, d_xlo_T, B, D);
            };
            norm_b16(prev_active ? d_tmp1 : d_hid, prev_active ? prev_n_sp : 1,
                     prev_active ? d_hid : nullptr, prev_active ? prev_post_ple_nw : nullptr, prev_active ? prev_scalar : 1.0f,
                     d_norms + L.off_in_nw, d_hid, GEMMA4_HIDDEN_SIZE);

            const auto& lq = linears[static_cast<size_t>(L.lin_q)];
            if (!kv_ro) {
                const auto& lk = linears[static_cast<size_t>(L.lin_k)];
                const auto& lv = linears[static_cast<size_t>(L.lin_v)];
                if (lq.bits == 4u && lk.bits == 4u && lv.bits == 4u) {
                    const int nblks = (q_dim + 63) / 64 + 2 * ((kv_dim + 63) / 64);
                    gemm_b16_hmma_64x16_k64_qkv_v4_sm86<<<nblks, 128, 0, st>>>(
                        d_xhi_T, d_xlo_T,
                        reinterpret_cast<const uint4*>(d_w64 + lq.w64_off), d_sc_ecc4 + lin_pack_off[static_cast<size_t>(L.lin_q)], q_dim, d_tmp1,
                        reinterpret_cast<const uint4*>(d_w64 + lk.w64_off), d_sc_ecc4 + lin_pack_off[static_cast<size_t>(L.lin_k)], kv_dim, d_tmp2,
                        reinterpret_cast<const uint4*>(d_w64 + lv.w64_off), d_sc_ecc4 + lin_pack_off[static_cast<size_t>(L.lin_v)], kv_dim, d_tmp3,
                        d_can, B, GEMMA4_HIDDEN_SIZE);
                } else if (lq.bits == 4u && lk.bits == 4u) {
                    const int nblks = (q_dim + 63) / 64 + (kv_dim + 63) / 64;
                    gemm_b16_hmma_64x16_k64_qkv_v4_sm86<<<nblks, 128, 0, st>>>(
                        d_xhi_T, d_xlo_T,
                        reinterpret_cast<const uint4*>(d_w64 + lq.w64_off), d_sc_ecc4 + lin_pack_off[static_cast<size_t>(L.lin_q)], q_dim, d_tmp1,
                        reinterpret_cast<const uint4*>(d_w64 + lk.w64_off), d_sc_ecc4 + lin_pack_off[static_cast<size_t>(L.lin_k)], kv_dim, d_tmp2,
                        nullptr, nullptr, 0, nullptr,
                        d_can, B, GEMMA4_HIDDEN_SIZE);
                    emit_linear_b16<1>(st, L.lin_v, d_xhi_T, d_xlo_T, d_tmp3, 0.0f, B);
                } else {
                    emit_linear_b16<1>(st, L.lin_q, d_xhi_T, d_xlo_T, d_tmp1, 0.0f, B);
                    if (lk.bits == 4u && lv.bits == 4u) {
                        gemm_b16_hmma_64x16_k64_pair_v4_sm86<<<dim3((kv_dim + 63) / 64, 2), 128, 0, st>>>(
                            d_xhi_T, d_xlo_T,
                            reinterpret_cast<const uint4*>(d_w64 + lk.w64_off), d_sc_ecc4 + lin_pack_off[static_cast<size_t>(L.lin_k)], d_tmp2,
                            reinterpret_cast<const uint4*>(d_w64 + lv.w64_off), d_sc_ecc4 + lin_pack_off[static_cast<size_t>(L.lin_v)], d_tmp3,
                            d_can, B, kv_dim, GEMMA4_HIDDEN_SIZE);
                    } else {
                        emit_linear_b16<1>(st, L.lin_k, d_xhi_T, d_xlo_T, d_tmp2, 0.0f, B);
                        emit_linear_b16<1>(st, L.lin_v, d_xhi_T, d_xlo_T, d_tmp3, 0.0f, B);
                    }
                }
            } else {
                emit_linear_b16<1>(st, L.lin_q, d_xhi_T, d_xlo_T, d_tmp1, 0.0f, B);
            }

            if (kv_mode == KVMode::HAD163_3B3B) {
                if (hd == 256) {
                    qkv_norm_rope_kv_write_3b3b_sm86<256><<<dim3(GEMMA4_NUM_ATTN_HEADS + (kv_ro ? 0 : 2), B), 256, 0, st>>>(
                        d_tmp1, d_tmp2, d_tmp3, d_norms + L.off_qn_w, kv_ro ? nullptr : (d_norms + L.off_kn_w), inv_f,
                        static_cast<uint8_t*>(kc), static_cast<uint8_t*>(vc), d_pos, d_can,
                        B, GEMMA4_NUM_ATTN_HEADS, GEMMA4_NUM_KV_HEADS, int(L.kv_slot), slot_t_cap[L.kv_slot], t_ctx_cap, GEMMA4_RMS_NORM_EPS, kv_ro);
                    attention_kv_3b3b_split_sm86<1, 256><<<dim3(GEMMA4_NUM_ATTN_HEADS, B), 256, 0, st>>>(
                        d_tmp1, static_cast<const uint8_t*>(kc), static_cast<const uint8_t*>(vc), d_tmp2, nullptr, nullptr, d_pos, d_can,
                        B, GEMMA4_NUM_ATTN_HEADS, GEMMA4_NUM_KV_HEADS, int(L.kv_slot), slot_t_cap[L.kv_slot], t_ctx_cap, sw);
                } else {
                    qkv_norm_rope_kv_write_3b3b_sm86<512><<<dim3(GEMMA4_NUM_ATTN_HEADS + (kv_ro ? 0 : 2), B), 256, 0, st>>>(
                        d_tmp1, d_tmp2, d_tmp3, d_norms + L.off_qn_w, kv_ro ? nullptr : (d_norms + L.off_kn_w), inv_f,
                        static_cast<uint8_t*>(kc), static_cast<uint8_t*>(vc), d_pos, d_can,
                        B, GEMMA4_NUM_ATTN_HEADS, GEMMA4_NUM_KV_HEADS, int(L.kv_slot), slot_t_cap[L.kv_slot], t_ctx_cap, GEMMA4_RMS_NORM_EPS, kv_ro);
                    attention_kv_3b3b_split_sm86<1, 512><<<dim3(GEMMA4_NUM_ATTN_HEADS, B), 256, 0, st>>>(
                        d_tmp1, static_cast<const uint8_t*>(kc), static_cast<const uint8_t*>(vc), d_tmp2, nullptr, nullptr, d_pos, d_can,
                        B, GEMMA4_NUM_ATTN_HEADS, GEMMA4_NUM_KV_HEADS, int(L.kv_slot), slot_t_cap[L.kv_slot], t_ctx_cap, sw);
                }
            } else {
                const int is_bf16 = (kv_mode == KVMode::BF16) ? 1 : 0;
                qkv_norm_rope_kv_write_v4_sm86<<<dim3(GEMMA4_NUM_ATTN_HEADS + (kv_ro ? 0 : 2), B), 128, 0, st>>>(
                    d_tmp1, d_tmp2, d_tmp3, d_norms + L.off_qn_w, kv_ro ? nullptr : (d_norms + L.off_kn_w), inv_f,
                    kc, vc, d_pos, d_can, B, GEMMA4_NUM_ATTN_HEADS, GEMMA4_NUM_KV_HEADS, hd, slot_t_cap[L.kv_slot], t_ctx_cap, GEMMA4_RMS_NORM_EPS, kv_ro, is_bf16);
                attention_kv_split_v4_sm86<1><<<dim3(GEMMA4_NUM_ATTN_HEADS, B), 128, 0, st>>>(
                    d_tmp1, kc, vc, d_tmp2, nullptr, nullptr, d_pos, d_can, B, GEMMA4_NUM_ATTN_HEADS, GEMMA4_NUM_KV_HEADS, hd, slot_t_cap[L.kv_slot], t_ctx_cap, sw, is_bf16);
            }
            rot_fp16split_b16_coalesced_sm86<1><<<q_dim >> 5, 128, 0, st>>>(d_tmp2, d_xhi_T, d_xlo_T, B, q_dim);
            emit_linear_b16<4>(st, L.lin_o, d_xhi_T, d_xlo_T, d_tmp1, 0.0f, B);
            norm_b16(d_tmp1, 4, d_hid, d_norms + L.off_pa_nw, 1.0f, d_norms + L.off_pf_nw, d_hid, GEMMA4_HIDDEN_SIZE);

            const auto& lg = linears[static_cast<size_t>(L.lin_gate)];
            const auto& lu = linears[static_cast<size_t>(L.lin_up)];
            if (lg.bits == 4u && lu.bits == 4u) {
                gemm_b16_hmma_64x16_k64_pair_v4_sm86<<<dim3((interm + 63) / 64, 2), 128, 0, st>>>(
                    d_xhi_T, d_xlo_T,
                    reinterpret_cast<const uint4*>(d_w64 + lg.w64_off), d_sc_ecc4 + lin_pack_off[static_cast<size_t>(L.lin_gate)], d_tmp1,
                    reinterpret_cast<const uint4*>(d_w64 + lu.w64_off), d_sc_ecc4 + lin_pack_off[static_cast<size_t>(L.lin_up)], d_tmp2,
                    d_can, B, interm, GEMMA4_HIDDEN_SIZE);
            } else {
                emit_linear_b16<1>(st, L.lin_gate, d_xhi_T, d_xlo_T, d_tmp1, 0.0f, B);
                emit_linear_b16<1>(st, L.lin_up,   d_xhi_T, d_xlo_T, d_tmp2, 0.0f, B);
            }
            fused_geglu_or_ple_b16_rot_fp16split_v2_sm86<1><<<interm >> 5, 128, 0, st>>>(d_tmp1, 1, d_tmp2, d_xhi_T, d_xlo_T, B, interm, interm, 0);
            emit_linear_b16<4>(st, L.lin_down, d_xhi_T, d_xlo_T, d_tmp1, 0.0f, B);
            norm_b16(d_tmp1, 4, d_hid, d_norms + L.off_pff_nw, 1.0f, nullptr, d_hid, GEMMA4_HIDDEN_SIZE);

            emit_linear_b16<8>(st, L.lin_ple_gate, d_xhi_T, d_xlo_T, d_tmp2, 0.0f, B);
            fused_geglu_or_ple_b16_rot_fp16split_v2_sm86<1><<<GEMMA4_PLE_DIM >> 5, 128, 0, st>>>(
                d_tmp2, 8, d_ple_in, d_xhi_T, d_xlo_T, B, GEMMA4_PLE_DIM, GEMMA4_NUM_LAYERS * GEMMA4_PLE_DIM, l * GEMMA4_PLE_DIM);
            emit_linear_b16<2>(st, L.lin_ple_proj, d_xhi_T, d_xlo_T, d_tmp1, 0.0f, B);
            prev_n_sp = 2;
        }
        prev_scalar = L.layer_scalar;
        prev_post_ple_nw = d_norms + L.off_ppl_nw;
        prev_active = 1;
    }

    void emit_step(cudaStream_t st, int B, int use_split_t, bool compute_logits = true) {
        emit_embed_and_ple(st, B);
        float prev_scalar = 1.0f;
        const float* prev_post_ple_nw = nullptr;
        int prev_active = 0, prev_n_sp = 1;
        for (int l = 0; l < int(GEMMA4_NUM_LAYERS); ++l) {
            emit_single_layer(st, l, B, use_split_t, prev_scalar, prev_post_ple_nw, prev_active, prev_n_sp);
        }
        if (B <= 1) {
            stageA_norm_res_v2_sm86<<<1, 256, 0, st>>>(
                d_tmp1, prev_n_sp, d_hid, prev_post_ple_nw, prev_scalar,
                d_norms + final_norm_off, d_hid, d_scr, GEMMA4_HIDDEN_SIZE, GEMMA4_RMS_NORM_EPS);
            if (compute_logits) {
                stageB_parallel_rot_q22_sm86<1><<<(GEMMA4_HIDDEN_SIZE >> 5) / 4, 128, 0, st>>>(d_scr, d_xhm, d_xlo, d_xsc, d_xsq, 1, GEMMA4_HIDDEN_SIZE);
                emit_linear_b1<8, 1, 80>(st, lin_embed, d_xhm, d_xlo, d_xsc, d_xsq, d_logits, hdr.softcap);
                parallel_argmax_stage1_sm86<<<dim3(128, 1), 128, 0, st>>>(d_logits, d_amax_v, d_amax_i, GEMMA4_VOCAB_SIZE);
                parallel_argmax_stage2_sm86<<<dim3(1, 1), 128, 0, st>>>(d_amax_v, d_amax_i, d_argmax_out, 128);
            }
        } else {
            norm_b16_smem_stageA_sm86<<<B, 128, 0, st>>>(
                d_tmp1, prev_n_sp, d_hid, prev_post_ple_nw, prev_scalar,
                d_norms + final_norm_off, d_hid, d_scr, B, GEMMA4_HIDDEN_SIZE, GEMMA4_RMS_NORM_EPS);
            if (compute_logits) {
                rot_fp16split_b16_coalesced_sm86<1><<<GEMMA4_HIDDEN_SIZE >> 5, 128, 0, st>>>(d_scr, d_xhi_T, d_xlo_T, B, GEMMA4_HIDDEN_SIZE);
                emit_linear_b16<1>(st, lin_embed, d_xhi_T, d_xlo_T, d_logits, hdr.softcap, B);
                parallel_argmax_stage1_sm86<<<dim3(128, B), 128, 0, st>>>(d_logits, d_amax_v, d_amax_i, GEMMA4_VOCAB_SIZE);
                parallel_argmax_stage2_sm86<<<dim3(1, B), 128, 0, st>>>(d_amax_v, d_amax_i, d_argmax_out, 128);
            }
        }
        iris_canary_finalize_sm86<<<1, 128, 0, st>>>(d_hid, d_can, B, GEMMA4_HIDDEN_SIZE);
    }
};

struct BenchConfig {
    bool cpu_selftest = false;
    bool gpu_selftest = false;
    bool verify_only = false;
    bool allow_no_bos_test = false;
    std::string slgb_path;
    std::string out_json_path;
    std::string dump_logits_path;
    std::string ple_tok_bin;
    std::string ple_sf_path;
    std::string eval_passkey_in;
    std::string eval_passkey_out;
    std::string prompt_ids_str = "2,107,236743";
    std::string kv_mode_str = "bf16";
    int dump_b = 1;
};

KVMode parse_kv_mode(const std::string& s) {
    if (s == "fp32") return KVMode::FP32;
    if (s == "bf16") return KVMode::BF16;
    if (s == "3b3b" || s == "had163_3b3b") return KVMode::HAD163_3B3B;
    std::fprintf(stderr, "Invalid --kv-mode: %s\n", s.c_str());
    std::exit(2);
}

BenchConfig parse_args(int argc, char** argv) {
    BenchConfig c{};
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "Missing value for %s\n", flag); std::exit(2); }
            return argv[++i];
        };
        if (a == "--cpu-selftest") c.cpu_selftest = true;
        else if (a == "--selftest-gpu") c.gpu_selftest = true;
        else if (a == "--verify") {
            c.verify_only = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') c.slgb_path = argv[++i];
        }
        else if (a == "--allow-no-bos-test") c.allow_no_bos_test = true;
        else if (a == "--run-slgb") c.slgb_path = need("--run-slgb");
        else if (a == "--out-json") c.out_json_path = need("--out-json");
        else if (a == "--dump-logits") c.dump_logits_path = need("--dump-logits");
        else if (a == "--ple-tok-bin") c.ple_tok_bin = need("--ple-tok-bin");
        else if (a == "--ple-sf-path") c.ple_sf_path = need("--ple-sf-path");
        else if (a == "--eval-passkey-in") c.eval_passkey_in = need("--eval-passkey-in");
        else if (a == "--eval-passkey-out") c.eval_passkey_out = need("--eval-passkey-out");
        else if (a == "--prompt-ids") c.prompt_ids_str = need("--prompt-ids");
        else if (a == "--kv-mode") c.kv_mode_str = need("--kv-mode");
        else if (a == "--dump-b") { if (!parse_int_strict(need("--dump-b"), 1, 16, c.dump_b)) std::exit(2); }
        else { std::fprintf(stderr, "Unknown arg: %s\n", a.c_str()); std::exit(2); }
    }
    return c;
}

struct GraphPerf {
    double med_ms = 0.0;
    double toks = 0.0;
    double avg_power_w = 0.0;
    double peak_power_w = 0.0;
    double min_power_w = 0.0;
    double nvml_window_toks = 0.0;
    double nvml_window_duration_s = 0.0;
    double energy_j = 0.0;
    double energy_j_per_tok = 0.0;
    double energy_tok_per_j = 0.0;
    double energy_wh_run = 0.0;
    double temp_mean_c = 0.0;
    double temp_max_c = 0.0;
    double nvml_hz = 0.0;
    uint64_t throttle_mask = 0ULL;
    uint64_t unknown_bits = 0ULL;
    uint32_t nvml_samples = 0u;
    uint32_t nvml_steps = 0u;
    uint32_t batch = 1u;
    bool telemetry_complete = false;
};

}  // namespace

int main(int argc, char** argv) {
    const BenchConfig cfg = parse_args(argc, argv);
    if (cfg.cpu_selftest) return run_cpu_selftest();

    if (cfg.verify_only) {
        if (cfg.slgb_path.empty()) { std::fprintf(stderr, "--verify requires path\n"); return 2; }
        E4BV4Model m;
        uint64_t secded_cnt = 0ULL;
        if (!m.load(cfg.slgb_path, 1, 4, KVMode::BF16, true, &secded_cnt)) {
            std::fprintf(stderr, "SLGB_V4_VERIFY_FAIL\n");
            return 1;
        }
        std::printf("SLGB_V4_VERIFY_PASS linears=%u farkas_8b=%llu secded72=%llu payload_crc=0x%08llx\n",
                    m.hdr.num_linears, (unsigned long long)m.hdr.farkas_upgraded,
                    (unsigned long long)secded_cnt, (unsigned long long)m.hdr.payload_crc32);
        return 0;
    }

    SelftestFaultSummary fault_summary{};
    if (cfg.gpu_selftest) return run_gpu_selftest(&fault_summary);
    if (cfg.slgb_path.empty()) {
        std::fprintf(stderr, "Usage: %s [--cpu-selftest | --selftest-gpu | --verify <path> | --run-slgb <path> ...]\n", argv[0]);
        return 1;
    }

    // Check BOS contract on prompt-ids
    const std::vector<int> prompt_ids = parse_csv_ints(cfg.prompt_ids_str);
    if (prompt_ids.empty() || prompt_ids[0] != int(GEMMA4_BOS_TOKEN_ID)) {
        if (cfg.allow_no_bos_test) {
            std::printf("BOS_FAIL_CLOSED_VERIFIED first_tok=%d expected=2\n", prompt_ids.empty() ? -1 : prompt_ids[0]);
            return 0;
        }
        std::fprintf(stderr, "BOS_GATE_FAIL: prompt must start with bos_token_id=2\n");
        return 2;
    }

    // Passkey batched evaluation mode (native bare-metal sm_86 CUDA!)
    if (!cfg.eval_passkey_in.empty()) {
        if (cfg.eval_passkey_out.empty() || cfg.ple_sf_path.empty()) {
            std::fprintf(stderr, "--eval-passkey-in requires --eval-passkey-out and --ple-sf-path\n");
            return 2;
        }
        SafetensorsPleReader ple_reader;
        if (!ple_reader.open_sf(cfg.ple_sf_path)) {
            std::fprintf(stderr, "Failed opening safetensors PLE reader: %s\n", cfg.ple_sf_path.c_str());
            return 1;
        }
        uint64_t in_size = 0ULL; dev_t in_dev = 0; ino_t in_ino = 0;
        const int ifd = open_regular_nofollow_fd(cfg.eval_passkey_in, in_size, in_dev, in_ino);
        if (ifd < 0) return 1;
        int32_t hdr_pk[3] = {0, 0, 0};
        if (!read_exact_fd(ifd, hdr_pk, sizeof(hdr_pk))) { ::close(ifd); return 1; }
        const int n_items = hdr_pk[0], max_new = hdr_pk[1], batch_sz = hdr_pk[2];
        if (n_items <= 0 || max_new <= 0 || max_new > 64 || batch_sz <= 0 || batch_sz > 16) { ::close(ifd); return 2; }
        std::vector<std::vector<int32_t>> items(static_cast<size_t>(n_items));
        int max_plen = 0;
        for (int i = 0; i < n_items; ++i) {
            int32_t plen = 0;
            if (!read_exact_fd(ifd, &plen, 4u) || plen <= 0 || plen > 8192) { ::close(ifd); return 2; }
            items[static_cast<size_t>(i)].resize(static_cast<size_t>(plen));
            if (!read_exact_fd(ifd, items[static_cast<size_t>(i)].data(), size_t(plen) * 4u)) { ::close(ifd); return 2; }
            if (items[static_cast<size_t>(i)][0] != int32_t(GEMMA4_BOS_TOKEN_ID)) { ::close(ifd); return 2; }
            max_plen = std::max(max_plen, plen);
        }
        ::close(ifd);

        const KVMode mode = parse_kv_mode(cfg.kv_mode_str);
        E4BV4Model model;
        if (!model.load(cfg.slgb_path, batch_sz, max_plen + max_new + 4, mode, false)) return 1;
        cudaStream_t st = nullptr;
        CUDA_CHECK(cudaStreamCreate(&st));
        const size_t per_tok_ple = size_t(GEMMA4_NUM_LAYERS) * GEMMA4_PLE_DIM;
        std::vector<int32_t> all_gen(size_t(n_items) * size_t(max_new), 0);
        std::vector<float> h_step_ple(size_t(batch_sz) * per_tok_ple);
        std::vector<int32_t> h_pos(size_t(batch_sz), 0), h_tok(size_t(batch_sz), 2), h_next(size_t(batch_sz), 0);

        for (int b0 = 0; b0 < n_items; b0 += batch_sz) {
            // Group only items of identical prompt length in this batch
            const int b_rem = std::min(batch_sz, n_items - b0);
            int plen = int(items[static_cast<size_t>(b0)].size());
            int B = 1;
            while (B < b_rem && int(items[static_cast<size_t>(b0 + B)].size()) == plen) ++B;
            // Adjust loop step if mixed lengths occur
            CUDA_CHECK(cudaMemset(model.d_p5, 0, model.p5_bytes));
            CUDA_CHECK(cudaMemset(model.d_can, 0, sizeof(HoloSphereRazorCanary64)));
            // Prefill positions 0..plen-1 (only compute full vocab logits on final prompt token!)
            for (int p = 0; p < plen; ++p) {
                for (int b = 0; b < B; ++b) {
                    h_pos[b] = p;
                    h_tok[b] = items[static_cast<size_t>(b0 + b)][static_cast<size_t>(p)];
                    if (!ple_reader.get_ple_row(h_tok[b], h_step_ple.data() + size_t(b) * per_tok_ple)) return 1;
                }
                CUDA_CHECK(cudaMemcpyAsync(model.d_pos, h_pos.data(), size_t(B) * 4u, cudaMemcpyHostToDevice, st));
                CUDA_CHECK(cudaMemcpyAsync(model.d_tok_ids, h_tok.data(), size_t(B) * 4u, cudaMemcpyHostToDevice, st));
                CUDA_CHECK(cudaMemcpyAsync(model.d_tok_ple, h_step_ple.data(), size_t(B) * per_tok_ple * 4u, cudaMemcpyHostToDevice, st));
                model.emit_step(st, B, (B == 1) ? 1 : 0, (p == plen - 1));
            }
            CUDA_CHECK(cudaMemcpyAsync(h_next.data(), model.d_argmax_out, size_t(B) * 4u, cudaMemcpyDeviceToHost, st));
            CUDA_CHECK(cudaStreamSynchronize(st));
            for (int b = 0; b < B; ++b) all_gen[size_t(b0 + b) * size_t(max_new) + 0u] = h_next[b];

            for (int g = 1; g < max_new; ++g) {
                for (int b = 0; b < B; ++b) {
                    h_pos[b] = plen + g - 1;
                    h_tok[b] = h_next[b];
                    if (!ple_reader.get_ple_row(h_tok[b], h_step_ple.data() + size_t(b) * per_tok_ple)) return 1;
                }
                CUDA_CHECK(cudaMemcpyAsync(model.d_pos, h_pos.data(), size_t(B) * 4u, cudaMemcpyHostToDevice, st));
                CUDA_CHECK(cudaMemcpyAsync(model.d_tok_ids, h_tok.data(), size_t(B) * 4u, cudaMemcpyHostToDevice, st));
                CUDA_CHECK(cudaMemcpyAsync(model.d_tok_ple, h_step_ple.data(), size_t(B) * per_tok_ple * 4u, cudaMemcpyHostToDevice, st));
                model.emit_step(st, B, (B == 1) ? 1 : 0, true);
                CUDA_CHECK(cudaMemcpyAsync(h_next.data(), model.d_argmax_out, size_t(B) * 4u, cudaMemcpyDeviceToHost, st));
                CUDA_CHECK(cudaStreamSynchronize(st));
                for (int b = 0; b < B; ++b) all_gen[size_t(b0 + b) * size_t(max_new) + size_t(g)] = h_next[b];
            }
            HoloSphereRazorCanary64 hcan{};
            CUDA_CHECK(cudaMemcpy(&hcan, model.d_can, sizeof(hcan), cudaMemcpyDeviceToHost));
            if (hcan.ded_cnt != 0u || hcan.kv_oob_cnt != 0u || hcan.poisoned != 0u) {
                std::fprintf(stderr, "PASSKEY SAFE_HALT ded=%u oob=%u poisoned=%u\n", hcan.ded_cnt, hcan.kv_oob_cnt, hcan.poisoned);
                return 3;
            }
            if (B < batch_sz) b0 += (B - batch_sz);
        }

        std::ofstream of(cfg.eval_passkey_out, std::ios::binary | std::ios::trunc);
        if (!of.good()) return 1;
        of.write(reinterpret_cast<const char*>(all_gen.data()), static_cast<std::streamsize>(all_gen.size() * 4u));
        of.close();
        model.free_all();
        CUDA_CHECK(cudaStreamDestroy(st));
        std::printf("PASSKEY_EVAL_DONE items=%d max_new=%d kv=%s\n", n_items, max_new, cfg.kv_mode_str.c_str());
        return 0;
    }

    // Dump-logits parity mode
    if (!cfg.dump_logits_path.empty()) {
        const KVMode mode = parse_kv_mode(cfg.kv_mode_str);
        const int B = cfg.dump_b;
        if (prompt_ids.size() % size_t(B) != 0u) return 2;
        const int n_steps = int(prompt_ids.size()) / B;
        for (int b = 0; b < B; ++b) {
            if (prompt_ids[size_t(b) * size_t(n_steps)] != int(GEMMA4_BOS_TOKEN_ID)) {
                std::fprintf(stderr, "BOS_GATE_FAIL: batch row %d != 2\n", b);
                return 2;
            }
        }
        E4BV4Model model;
        if (!model.load(cfg.slgb_path, B, std::max(512, n_steps + 4), mode, false)) return 1;

        std::vector<float> ple_all;
        SafetensorsPleReader ple_reader;
        const size_t per_tok_ple = size_t(GEMMA4_NUM_LAYERS) * GEMMA4_PLE_DIM;
        if (!cfg.ple_tok_bin.empty()) {
            uint64_t p_sz = 0ULL; dev_t p_dev = 0; ino_t p_ino = 0;
            const int pfd = open_regular_nofollow_fd(cfg.ple_tok_bin, p_sz, p_dev, p_ino);
            if (pfd < 0 || p_sz != size_t(n_steps) * size_t(B) * per_tok_ple * 4u) return 2;
            ple_all.resize(size_t(p_sz / 4u));
            const bool okp = read_exact_fd(pfd, ple_all.data(), static_cast<size_t>(p_sz));
            ::close(pfd);
            if (!okp) return 1;
        } else if (!cfg.ple_sf_path.empty()) {
            if (!ple_reader.open_sf(cfg.ple_sf_path)) return 1;
        }

        cudaStream_t st = nullptr;
        CUDA_CHECK(cudaStreamCreate(&st));
        CUDA_CHECK(cudaMemset(model.d_p5, 0, model.p5_bytes));
        CUDA_CHECK(cudaMemset(model.d_can, 0, sizeof(HoloSphereRazorCanary64)));
        std::ofstream lf(cfg.dump_logits_path, std::ios::binary | std::ios::trunc);
        if (!lf.good()) return 1;
        std::vector<float> h_logits(size_t(B) * GEMMA4_VOCAB_SIZE);
        std::vector<float> h_hid(size_t(B) * GEMMA4_HIDDEN_SIZE);
        std::vector<float> h_step_ple(size_t(B) * per_tok_ple, 0.0f);
        uint64_t exp_st = 0ULL;
        for (int s = 0; s < n_steps; ++s) {
            std::vector<int32_t> hpos(size_t(B), s), htok(size_t(B), 2);
            for (int b = 0; b < B; ++b) {
                htok[b] = prompt_ids[size_t(b) * size_t(n_steps) + size_t(s)];
                if (!ple_all.empty()) {
                    const float* src = ple_all.data() + (size_t(b) * size_t(n_steps) + size_t(s)) * per_tok_ple;
                    std::memcpy(h_step_ple.data() + size_t(b) * per_tok_ple, src, per_tok_ple * 4u);
                } else if (ple_reader.fd >= 0) {
                    if (!ple_reader.get_ple_row(htok[b], h_step_ple.data() + size_t(b) * per_tok_ple)) return 1;
                }
            }
            CUDA_CHECK(cudaMemcpyAsync(model.d_pos, hpos.data(), size_t(B) * 4u, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(model.d_tok_ids, htok.data(), size_t(B) * 4u, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(model.d_tok_ple, h_step_ple.data(), h_step_ple.size() * 4u, cudaMemcpyHostToDevice, st));
            model.emit_step(st, B, (B == 1) ? 1 : 0, true);
            CUDA_CHECK(cudaMemcpyAsync(h_logits.data(), model.d_logits, h_logits.size() * 4u, cudaMemcpyDeviceToHost, st));
            CUDA_CHECK(cudaMemcpyAsync(h_hid.data(), model.d_hid, h_hid.size() * 4u, cudaMemcpyDeviceToHost, st));
            CUDA_CHECK(cudaStreamSynchronize(st));
            HoloSphereRazorCanary64 hcan{};
            CUDA_CHECK(cudaMemcpy(&hcan, model.d_can, sizeof(hcan), cudaMemcpyDeviceToHost));
            exp_st = iris_advance_state_cpu(exp_st, iris_hash_host_cpu(h_hid.data(), B, GEMMA4_HIDDEN_SIZE));
            if (record_iris_watchdog_result(hcan, iris_crc32_fold_cpu(exp_st), true) != WatchdogAction::CONTINUE) {
                std::fprintf(stderr, "DUMP_LOGITS IRIS/DED FAIL step=%d\n", s);
                return 3;
            }
            for (float v : h_logits) if (!std::isfinite(v)) return 3;
            lf.write(reinterpret_cast<const char*>(h_logits.data()), static_cast<std::streamsize>(h_logits.size() * 4u));
        }
        lf.close();
        model.free_all();
        CUDA_CHECK(cudaStreamDestroy(st));
        std::printf("DUMP_LOGITS_DONE steps=%d B=%d kv=%s\n", n_steps, B, cfg.kv_mode_str.c_str());
        return 0;
    }

    // Full Benchmark + 27/27 Live IRIS + 1,000-step 0 B Alloc + 128K BF16 & 3bK/3bV + Live 4b/8b DED Rollback + 100 Hz NVML
    if (run_gpu_selftest(&fault_summary) != 0) return 1;

    E4BV4Model model;
    if (!model.load(cfg.slgb_path, 16, 256, KVMode::BF16, false)) {
        std::fprintf(stderr, "Failed loading .slgb v4: %s\n", cfg.slgb_path.c_str());
        return 1;
    }
    cudaStream_t st = nullptr;
    CUDA_CHECK(cudaStreamCreate(&st));
    NvmlSampler100Hz nvml;
    if (!nvml.init(0)) {
        std::fprintf(stderr, "FATAL: NVML unavailable\n");
        return 3;
    }

    auto check_watchdog = [&](const char* label, uint32_t exp_crc) {
        HoloSphereRazorCanary64 hcan{};
        CUDA_CHECK(cudaMemcpy(&hcan, model.d_can, sizeof(hcan), cudaMemcpyDeviceToHost));
        if (record_iris_watchdog_result(hcan, exp_crc, true) != WatchdogAction::CONTINUE) {
            std::fprintf(stderr, "SAFE_HALT on %s: ded=%u oob=%u poisoned=%u got=0x%08x exp=0x%08x\n",
                         label, hcan.ded_cnt, hcan.kv_oob_cnt, hcan.poisoned, hcan.iris_runtime_crc_u32, exp_crc);
            std::exit(3);
        }
    };

    auto run_graph_bench = [&](const char* arm_name, int B, int T_ctx, int split_t, int iters, double nvml_target_s) -> GraphPerf {
        std::vector<int32_t> hpos(size_t(B), T_ctx - 1), htok(size_t(B), 2);
        CUDA_CHECK(cudaMemcpy(model.d_pos, hpos.data(), size_t(B) * 4u, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(model.d_tok_ids, htok.data(), size_t(B) * 4u, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(model.d_can, 0, sizeof(HoloSphereRazorCanary64)));

        cudaGraph_t graph; cudaGraphExec_t exec;
        CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        model.emit_step(st, B, split_t, true);
        CUDA_CHECK(cudaStreamEndCapture(st, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
        const int n_warm = (B == 1) ? 32 : 8;
        for (int w = 0; w < n_warm; ++w) CUDA_CHECK(cudaGraphLaunch(exec, st));
        CUDA_CHECK(cudaStreamSynchronize(st));

        CUDA_CHECK(cudaMemset(model.d_can, 0, sizeof(HoloSphereRazorCanary64)));
        CUDA_CHECK(cudaGraphLaunch(exec, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        std::vector<float> h_gold(size_t(B) * GEMMA4_HIDDEN_SIZE);
        CUDA_CHECK(cudaMemcpy(h_gold.data(), model.d_hid, h_gold.size() * 4u, cudaMemcpyDeviceToHost));
        const uint64_t h_gold_iris = iris_hash_host_cpu(h_gold.data(), B, GEMMA4_HIDDEN_SIZE);
        check_watchdog((std::string(arm_name) + "_gold").c_str(), iris_crc32_fold_cpu(iris_advance_state_cpu(0ULL, h_gold_iris)));
        CUDA_CHECK(cudaMemset(model.d_can, 0, sizeof(HoloSphereRazorCanary64)));

        cudaEvent_t e0, e1; CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
        std::vector<double> ms_list;
        const int reps = 15;
        for (int r = 0; r < reps; ++r) {
            CUDA_CHECK(cudaEventRecord(e0, st));
            for (int i = 0; i < iters; ++i) CUDA_CHECK(cudaGraphLaunch(exec, st));
            CUDA_CHECK(cudaEventRecord(e1, st)); CUDA_CHECK(cudaEventSynchronize(e1));
            float ms = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
            ms_list.push_back(double(ms) / double(iters));
        }
        std::sort(ms_list.begin(), ms_list.end());
        GraphPerf p{};
        p.batch = static_cast<uint32_t>(B);
        p.med_ms = ms_list[ms_list.size() / 2];
        p.toks = (1000.0 * double(B)) / p.med_ms;

        const int steps_nvml = std::max(24, int(std::ceil(nvml_target_s / (p.med_ms * 1.0e-3))));
        p.nvml_steps = static_cast<uint32_t>(steps_nvml);
        CUDA_CHECK(cudaStreamSynchronize(st));
        if (!nvml.start()) std::exit(3);
        for (int s = 0; s < steps_nvml; ++s) CUDA_CHECK(cudaGraphLaunch(exec, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        const NvmlSampleWindow nw = nvml.stop();
        if (!nw.valid || !nw.telemetry_complete) {
            std::fprintf(stderr, "FATAL: NVML invalid on %s (samples=%u hz=%.1f unk=%llu)\n",
                         arm_name, nw.sample_count, nw.effective_hz, (unsigned long long)nw.unknown_bits);
            std::exit(3);
        }
        const double total_toks = double(steps_nvml) * double(B);
        p.avg_power_w = nw.avg_power_w;
        p.peak_power_w = nw.peak_power_w;
        p.min_power_w = nw.min_power_w;
        p.nvml_window_duration_s = nw.duration_s;
        p.nvml_window_toks = total_toks / nw.duration_s;
        p.energy_j = nw.energy_j;
        p.energy_j_per_tok = p.avg_power_w / p.nvml_window_toks;
        p.energy_tok_per_j = p.nvml_window_toks / p.avg_power_w;
        p.energy_wh_run = nw.energy_wh;
        p.temp_mean_c = nw.temp_mean_c;
        p.temp_max_c = nw.temp_max_c;
        p.nvml_hz = nw.effective_hz;
        p.throttle_mask = nw.throttle_mask;
        p.unknown_bits = nw.unknown_bits;
        p.nvml_samples = nw.sample_count;
        p.telemetry_complete = nw.telemetry_complete;

        uint64_t st_exp = 0ULL;
        for (int k = 0; k < reps * iters + steps_nvml; ++k) st_exp = iris_advance_state_cpu(st_exp, h_gold_iris);
        check_watchdog((std::string(arm_name) + "_replay").c_str(), iris_crc32_fold_cpu(st_exp));
        CUDA_CHECK(cudaEventDestroy(e0)); CUDA_CHECK(cudaEventDestroy(e1));
        CUDA_CHECK(cudaGraphExecDestroy(exec)); CUDA_CHECK(cudaGraphDestroy(graph));
        return p;
    };

    // 1. BF16-KV throughput arms (2.4s NVML windows -> >= 230 samples @ ~100 Hz)
    const GraphPerf p_b1_bf16  = run_graph_bench("b1_k1_bf16_t128",  1,  128, 1, 12, 2.4);
    const GraphPerf p_b16_bf16 = run_graph_bench("b16_k1_bf16_t128", 16, 128, 0,  4, 2.4);

    // 2. 27/27 Live Multi-Step IRIS verification (pos = 0..26)
    int iris_live_pass = 0;
    {
        CUDA_CHECK(cudaMemset(model.d_p5, 0, model.p5_bytes));
        CUDA_CHECK(cudaMemset(model.d_can, 0, sizeof(HoloSphereRazorCanary64)));
        uint64_t exp_st = 0ULL;
        std::vector<float> h_hid(GEMMA4_HIDDEN_SIZE);
        for (int step = 0; step < 27; ++step) {
            int32_t hp = step, ht = (step == 0) ? 2 : (100 + step * 7);
            CUDA_CHECK(cudaMemcpy(model.d_pos, &hp, 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(model.d_tok_ids, &ht, 4, cudaMemcpyHostToDevice));
            model.emit_step(st, 1, 1, true);
            CUDA_CHECK(cudaMemcpyAsync(h_hid.data(), model.d_hid, h_hid.size() * 4u, cudaMemcpyDeviceToHost, st));
            CUDA_CHECK(cudaStreamSynchronize(st));
            HoloSphereRazorCanary64 hcan{};
            CUDA_CHECK(cudaMemcpy(&hcan, model.d_can, sizeof(hcan), cudaMemcpyDeviceToHost));
            exp_st = iris_advance_state_cpu(exp_st, iris_hash_host_cpu(h_hid.data(), 1, GEMMA4_HIDDEN_SIZE));
            if (record_iris_watchdog_result(hcan, iris_crc32_fold_cpu(exp_st), true) == WatchdogAction::CONTINUE) {
                iris_live_pass++;
            }
        }
        if (iris_live_pass != 27) { std::fprintf(stderr, "FATAL: live IRIS %d/27\n", iris_live_pass); return 3; }
    }

    // 3. 1,000-step 0 B dynamic VRAM allocation check
    int64_t dynamic_vram_delta = 0;
    {
        size_t fb = 0, fa = 0, tm = 0;
        int32_t pos_g = 0, tok_g = 2;
        CUDA_CHECK(cudaMemcpy(model.d_pos, &pos_g, 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(model.d_tok_ids, &tok_g, 4, cudaMemcpyHostToDevice));
        cudaGraph_t graph; cudaGraphExec_t exec;
        CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        model.emit_step(st, 1, 1, true);
        CUDA_CHECK(cudaStreamEndCapture(st, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
        CUDA_CHECK(cudaGraphLaunch(exec, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        CUDA_CHECK(cudaMemGetInfo(&fb, &tm));
        CUDA_CHECK(cudaMemset(model.d_can, 0, sizeof(HoloSphereRazorCanary64)));
        for (int step = 0; step < 1000; ++step) {
            int32_t adv_pos = step % 128;
            CUDA_CHECK(cudaMemcpyAsync(model.d_pos, &adv_pos, 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaGraphLaunch(exec, st));
        }
        CUDA_CHECK(cudaStreamSynchronize(st));
        CUDA_CHECK(cudaMemGetInfo(&fa, &tm));
        dynamic_vram_delta = int64_t(fb) - int64_t(fa);
        HoloSphereRazorCanary64 hcan{};
        CUDA_CHECK(cudaMemcpy(&hcan, model.d_can, sizeof(hcan), cudaMemcpyDeviceToHost));
        if (hcan.ded_cnt != 0u || hcan.kv_oob_cnt != 0u || hcan.poisoned != 0u) return 3;
        CUDA_CHECK(cudaGraphExecDestroy(exec)); CUDA_CHECK(cudaGraphDestroy(graph));
    }

    // 4. H_16/H_32 x Had.16.3 3bK/3bV compressed-KV throughput arms
    model.rebind_kv_arena(16, 256, KVMode::HAD163_3B3B);
    const GraphPerf p_b1_3b3b  = run_graph_bench("b1_k1_3b3b_t128",  1,  128, 1, 12, 2.4);
    const GraphPerf p_b16_3b3b = run_graph_bench("b16_k1_3b3b_t128", 16, 128, 0,  4, 2.4);

    // 5. Live 128K Static Arena Check: BF16-KV (pos=131068..131071 + pos=131072 OOB rejected)
    auto verify_128k_arena = [&](KVMode mode, const char* tag, double& out_exact_mib, double& out_dev_mib, bool& out_oob_rej) {
        model.rebind_kv_arena(1, 131072, mode);
        if (mode == KVMode::BF16) {
            fill_kv_pattern_bf16_sm86<<<256, 128, 0, st>>>(reinterpret_cast<uint16_t*>(model.d_p5), model.p5_bytes / 2ULL);
        } else {
            fill_kv_pattern_3b3b_sm86<<<256, 128, 0, st>>>(model.d_p5, model.p5_bytes);
        }
        CUDA_CHECK(cudaStreamSynchronize(st));
        std::vector<float> h_log(GEMMA4_VOCAB_SIZE), h_log_prev(GEMMA4_VOCAB_SIZE), h_hid(GEMMA4_HIDDEN_SIZE);
        uint64_t ist = 0ULL;
        CUDA_CHECK(cudaMemset(model.d_can, 0, sizeof(HoloSphereRazorCanary64)));
        for (int pos_128 = 131068; pos_128 <= 131071; ++pos_128) {
            int tok_128 = 2 + (pos_128 - 131068);
            CUDA_CHECK(cudaMemcpy(model.d_pos, &pos_128, 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(model.d_tok_ids, &tok_128, 4, cudaMemcpyHostToDevice));
            model.emit_step(st, 1, 1, true);
            CUDA_CHECK(cudaStreamSynchronize(st));
            CUDA_CHECK(cudaMemcpy(h_log.data(), model.d_logits, GEMMA4_VOCAB_SIZE * 4u, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_hid.data(), model.d_hid, GEMMA4_HIDDEN_SIZE * 4u, cudaMemcpyDeviceToHost));
            for (float v : h_log) if (!std::isfinite(v)) { std::fprintf(stderr, "NaN in 128K %s\n", tag); std::exit(3); }
            if (pos_128 == 131070) h_log_prev = h_log;
            ist = iris_advance_state_cpu(ist, iris_hash_host_cpu(h_hid.data(), 1, GEMMA4_HIDDEN_SIZE));
            check_watchdog(tag, iris_crc32_fold_cpu(ist));
        }
        double diff = 0.0;
        for (size_t i = 0; i < GEMMA4_VOCAB_SIZE; ++i) diff += std::fabs(double(h_log[i]) - double(h_log_prev[i]));
        if (!(diff > 0.0)) { std::fprintf(stderr, "128K %s zero diff\n", tag); std::exit(3); }

        size_t fmem = 0, tmem = 0;
        CUDA_CHECK(cudaMemGetInfo(&fmem, &tmem));
        out_dev_mib = double(tmem - fmem) / (1024.0 * 1024.0);
        const size_t exact_b = model.hdr.total_w64 * 8ULL + model.hdr.total_sc * 2ULL + model.hdr.total_w64 +
                               (model.norms_f32.size() + model.inv_freq_slide.size() + model.inv_freq_full.size()) * 4ULL +
                               model.p5_bytes + ACTIVATION_SCRATCH_BYTES + PLE_STAGE_BYTES + CANARY_TELEMETRY_BYTES;
        out_exact_mib = double(exact_b) / (1024.0 * 1024.0);

        // Exercise pos=131072 OOB rejection trap
        int32_t oob_pos = 131072, oob_tok = 2;
        CUDA_CHECK(cudaMemcpy(model.d_pos, &oob_pos, 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(model.d_tok_ids, &oob_tok, 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(model.d_can, 0, sizeof(HoloSphereRazorCanary64)));
        model.emit_step(st, 1, 1, false);
        CUDA_CHECK(cudaStreamSynchronize(st));
        HoloSphereRazorCanary64 hcan_oob{};
        CUDA_CHECK(cudaMemcpy(&hcan_oob, model.d_can, sizeof(hcan_oob), cudaMemcpyDeviceToHost));
        out_oob_rej = (hcan_oob.kv_oob_cnt >= 1u && hcan_oob.poisoned == 1u);
    };

    double bf16_128k_exact_mib = 0.0, bf16_128k_dev_mib = 0.0;
    double kv3b_128k_exact_mib = 0.0, kv3b_128k_dev_mib = 0.0;
    bool bf16_oob_rej = false, kv3b_oob_rej = false;
    verify_128k_arena(KVMode::BF16, "128k_bf16", bf16_128k_exact_mib, bf16_128k_dev_mib, bf16_oob_rej);
    verify_128k_arena(KVMode::HAD163_3B3B, "128k_3b3b", kv3b_128k_exact_mib, kv3b_128k_dev_mib, kv3b_oob_rej);

    // 6. Live Pre-Commit DED Rollback on BOTH a 4-bit linear AND an 8-bit Farkas linear
    model.rebind_kv_arena(1, 16, KVMode::BF16);
    auto test_live_ded = [&](uint64_t word_idx) -> bool {
        int32_t pos0 = 0, tok0 = 2;
        CUDA_CHECK(cudaMemcpy(model.d_pos, &pos0, 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(model.d_tok_ids, &tok0, 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(model.d_p5, 0, model.p5_bytes));
        CUDA_CHECK(cudaMemset(model.d_can, 0, sizeof(HoloSphereRazorCanary64)));
        model.emit_step(st, 1, 1, true);
        CUDA_CHECK(cudaStreamSynchronize(st));
        std::vector<float> h_clean(GEMMA4_VOCAB_SIZE);
        CUDA_CHECK(cudaMemcpy(h_clean.data(), model.d_logits, GEMMA4_VOCAB_SIZE * 4u, cudaMemcpyDeviceToHost));
        HoloSphereRazorCanary64 c_clean{};
        CUDA_CHECK(cudaMemcpy(&c_clean, model.d_can, sizeof(c_clean), cudaMemcpyDeviceToHost));

        uint64_t orig_w = 0ULL;
        CUDA_CHECK(cudaMemcpy(&orig_w, model.d_w64 + word_idx, 8u, cudaMemcpyDeviceToHost));
        uint64_t bad_w = orig_w ^ 0x0000001000040000ULL; // 2-bit DED fault
        CUDA_CHECK(cudaMemcpy(model.d_w64 + word_idx, &bad_w, 8u, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(model.d_p5, 0, model.p5_bytes));
        CUDA_CHECK(cudaMemset(model.d_can, 0, sizeof(HoloSphereRazorCanary64)));
        model.emit_step(st, 1, 1, true);
        CUDA_CHECK(cudaStreamSynchronize(st));
        HoloSphereRazorCanary64 c_ded{};
        CUDA_CHECK(cudaMemcpy(&c_ded, model.d_can, sizeof(c_ded), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(model.d_w64 + word_idx, &orig_w, 8u, cudaMemcpyHostToDevice));
        if (c_ded.ded_cnt < 1u || c_ded.poisoned != 1u ||
            evaluate_canary_watchdog(c_ded, c_clean.iris_runtime_crc_u32, false) != WatchdogAction::SAFE_HALT_DED_ROLLBACK) {
            return false;
        }
        CUDA_CHECK(cudaMemset(model.d_p5, 0, model.p5_bytes));
        CUDA_CHECK(cudaMemset(model.d_can, 0, sizeof(HoloSphereRazorCanary64)));
        model.emit_step(st, 1, 1, true);
        CUDA_CHECK(cudaStreamSynchronize(st));
        std::vector<float> h_rec(GEMMA4_VOCAB_SIZE);
        CUDA_CHECK(cudaMemcpy(h_rec.data(), model.d_logits, GEMMA4_VOCAB_SIZE * 4u, cudaMemcpyDeviceToHost));
        HoloSphereRazorCanary64 c_rec{};
        CUDA_CHECK(cudaMemcpy(&c_rec, model.d_can, sizeof(c_rec), cudaMemcpyDeviceToHost));
        float md = 0.0f;
        for (size_t i = 0; i < GEMMA4_VOCAB_SIZE; ++i) md = std::max(md, std::fabs(h_rec[i] - h_clean[i]));
        return c_rec.ded_cnt == 0u && c_rec.poisoned == 0u &&
               c_rec.iris_runtime_crc_u32 == c_clean.iris_runtime_crc_u32 && md == 0.0f;
    };
    // Find first 4-bit linear and first 8-bit Farkas linear
    uint64_t w_idx_4b = model.linears[static_cast<size_t>(model.layers[0].lin_q)].w64_off;
    uint64_t w_idx_8b = model.linears[static_cast<size_t>(model.lin_ple_mod)].w64_off;
    const bool live_ded_4b = test_live_ded(w_idx_4b);
    const bool live_ded_8b = test_live_ded(w_idx_8b);
    const bool live_ded_ok = live_ded_4b && live_ded_8b;

    HoloSphereRazorCanary64 hcan_fin{};
    CUDA_CHECK(cudaMemcpy(&hcan_fin, model.d_can, sizeof(hcan_fin), cudaMemcpyDeviceToHost));

    model.free_all();
    CUDA_CHECK(cudaStreamDestroy(st));
    nvml.shutdown();

    if (!cfg.out_json_path.empty()) {
        std::ofstream jf(cfg.out_json_path, std::ios::trunc);
        if (!jf.good()) return 1;
        jf << std::setprecision(12);
        auto write_arm = [&](const char* name, const GraphPerf& p, bool comma) {
            jf << "    \"" << name << "\": {"
               << "\"batch\": " << p.batch << ", "
               << "\"ms\": " << p.med_ms << ", "
               << "\"toks\": " << p.toks << ", "
               << "\"nvml_steps\": " << p.nvml_steps << ", "
               << "\"nvml_avg_power_w\": " << p.avg_power_w << ", "
               << "\"nvml_peak_power_w\": " << p.peak_power_w << ", "
               << "\"nvml_min_power_w\": " << p.min_power_w << ", "
               << "\"nvml_window_toks\": " << p.nvml_window_toks << ", "
               << "\"nvml_window_duration_s\": " << p.nvml_window_duration_s << ", "
               << "\"energy_j\": " << p.energy_j << ", "
               << "\"energy_j_per_tok\": " << p.energy_j_per_tok << ", "
               << "\"energy_tok_per_j\": " << p.energy_tok_per_j << ", "
               << "\"energy_wh_run\": " << p.energy_wh_run << ", "
               << "\"gpu_temp_mean_c\": " << p.temp_mean_c << ", "
               << "\"gpu_temp_max_c\": " << p.temp_max_c << ", "
               << "\"nvml_hz\": " << p.nvml_hz << ", "
               << "\"nvml_samples\": " << p.nvml_samples << ", "
               << "\"throttle_mask\": " << p.throttle_mask << ", "
               << "\"unknown_bits\": " << p.unknown_bits << ", "
               << "\"telemetry_complete\": " << (p.telemetry_complete ? "true" : "false")
               << "}" << (comma ? "," : "") << "\n";
        };
        jf << "{\n"
           << "  \"energy_power_status\": \"UNCONTROLLED_LAPTOP_NOT_CLAIMED\",\n"
           << "  \"rot_mode\": " << model.hdr.rot_mode << ",\n"
           << "  \"slgb_v4_total_w64\": " << model.hdr.total_w64 << ",\n"
           << "  \"slgb_v4_total_sc\": " << model.hdr.total_sc << ",\n"
           << "  \"slgb_v4_farkas_8b_linears\": " << model.hdr.farkas_upgraded << ",\n"
           << "  \"b1_k1_bf16_t128_toks\": " << p_b1_bf16.toks << ",\n"
           << "  \"b16_k1_bf16_t128_toks\": " << p_b16_bf16.toks << ",\n"
           << "  \"b1_k1_3b3b_t128_toks\": " << p_b1_3b3b.toks << ",\n"
           << "  \"b16_k1_3b3b_t128_toks\": " << p_b16_3b3b.toks << ",\n"
           << "  \"dynamic_vram_delta_bytes_1k\": " << dynamic_vram_delta << ",\n"
           << "  \"arena_128k_bf16_exact_mib\": " << bf16_128k_exact_mib << ",\n"
           << "  \"arena_128k_bf16_dev_mib\": " << bf16_128k_dev_mib << ",\n"
           << "  \"arena_128k_bf16_layout_mib\": " << (double(kArena128K_BF16_KV.total_arena_bytes) / (1024.0 * 1024.0)) << ",\n"
           << "  \"arena_128k_bf16_pos131072_rejected\": " << (bf16_oob_rej ? "true" : "false") << ",\n"
           << "  \"arena_128k_3b3b_exact_mib\": " << kv3b_128k_exact_mib << ",\n"
           << "  \"arena_128k_3b3b_dev_mib\": " << kv3b_128k_dev_mib << ",\n"
           << "  \"arena_128k_3b3b_layout_mib\": " << (double(kArena128K_3B3B_KV.total_arena_bytes) / (1024.0 * 1024.0)) << ",\n"
           << "  \"arena_128k_3b3b_pos131072_rejected\": " << (kv3b_oob_rej ? "true" : "false") << ",\n"
           << "  \"iris_live_steps_passed\": " << iris_live_pass << ",\n"
           << "  \"secded_clean_sec_cnt\": " << hcan_fin.sec_cnt << ",\n"
           << "  \"secded_clean_ded_cnt\": " << hcan_fin.ded_cnt << ",\n"
           << "  \"iris_clean_poisoned\": " << hcan_fin.poisoned << ",\n"
           << "  \"live_ded_rollback_4b\": " << (live_ded_4b ? "true" : "false") << ",\n"
           << "  \"live_ded_rollback_8b\": " << (live_ded_8b ? "true" : "false") << ",\n"
           << "  \"live_ded_rollback_passed\": " << (live_ded_ok ? "true" : "false") << ",\n"
           << "  \"selftest_fault_counts\": {"
           << "\"b1_sec\": " << fault_summary.b1_sec_pass << ", "
           << "\"b16_sec\": " << fault_summary.b16_sec_pass << ", "
           << "\"ecc_sec\": " << fault_summary.ecc_sec_pass << ", "
           << "\"i8_b1_sec\": " << fault_summary.i8_b1_sec_pass << ", "
           << "\"i8_b16_sec\": " << fault_summary.i8_b16_sec_pass << ", "
           << "\"ded_rollback\": " << fault_summary.ded_rollback_pass << ", "
           << "\"iris_trap\": " << fault_summary.iris_pass << ", "
           << "\"kv_oob_trap\": " << (fault_summary.kv_oob_trap_pass ? "true" : "false") << ", "
           << "\"h16_rt_max_err\": " << fault_summary.h16_rt_max_err << ", "
           << "\"h32_rt_max_err\": " << fault_summary.h32_rt_max_err << ", "
           << "\"i8_b1_max_err\": " << fault_summary.i8_b1_max_err << ", "
           << "\"i8_b16_max_err\": " << fault_summary.i8_b16_max_err << ", "
           << "\"last_syndrome_nonzero\": " << (fault_summary.last_syndrome_nonzero ? "true" : "false")
           << "},\n"
           << "  \"nvml_arms\": {\n";
        write_arm("b1_k1_bf16_t128",  p_b1_bf16,  true);
        write_arm("b16_k1_bf16_t128", p_b16_bf16, true);
        write_arm("b1_k1_3b3b_t128",  p_b1_3b3b,  true);
        write_arm("b16_k1_3b3b_t128", p_b16_3b3b, false);
        jf << "  }\n}\n";
    }
    std::printf("BENCH_DONE b1_bf16=%.2f b16_bf16=%.2f b1_3b3b=%.2f b16_3b3b=%.2f 128k_bf16=%.2f 128k_3b3b=%.2f iris=%d/27 dyn=%lld ded=%d\n",
                p_b1_bf16.toks, p_b16_bf16.toks, p_b1_3b3b.toks, p_b16_3b3b.toks,
                bf16_128k_exact_mib, kv3b_128k_exact_mib, iris_live_pass, (long long)dynamic_vram_delta, live_ded_ok ? 1 : 0);
    return (live_ded_ok && bf16_oob_rej && kv3b_oob_rej && dynamic_vram_delta == 0) ? 0 : 3;
}
