// Wave 3B Streaming C++20/CUDA BF16 Teacher Oracle & Exact Adjoint Costate Calculator
// Target: microsoft/phi-4 (14B BF16: H=5120, INTER=17920, NQ=40, NKV=10, HD=128, ROT=128,
//         ROPE_THETA=250000.0, SCALE=1.0, LAYERS=40, V=100352, untied lm_head)
// Executes on 8 GB RTX 2080 (sm_75) in < 2.2 GiB VRAM by streaming 1 layer at a time from host RAM.
// Zero Python on progress/eval hotpath (Rule 05); rejects /tmp and /var/tmp out_dirs (Rule 06/S83).
//
// Build (dl380-gen10 native Xeon Gold 6240 + RTX 2080 sm_75):
//   nvcc -O3 -std=c++20 -arch=sm_75 -Xcompiler -march=cascadelake -Iinclude -lcublas -o phi4_14b_bf16_teacher cuda/phi4_14b_bf16_teacher.cu

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "glint_hanid_prior_v1.h"
#include "safetensors_c.h"

namespace fs = std::filesystem;

#define CUDA_CHECK(call)                                                                 \
    do {                                                                                 \
        cudaError_t err__ = (call);                                                      \
        if (err__ != cudaSuccess) {                                                      \
            std::fprintf(stderr, "CUDA ERROR %s:%d: %s\n", __FILE__, __LINE__,           \
                         cudaGetErrorString(err__));                                     \
            std::exit(10);                                                               \
        }                                                                                \
    } while (0)

#define CUBLAS_CHECK(call)                                                               \
    do {                                                                                 \
        cublasStatus_t st__ = (call);                                                    \
        if (st__ != CUBLAS_STATUS_SUCCESS) {                                             \
            std::fprintf(stderr, "CUBLAS ERROR %s:%d: status=%d\n", __FILE__, __LINE__,  \
                         static_cast<int>(st__));                                        \
            std::exit(11);                                                               \
        }                                                                                \
    } while (0)

namespace {

static constexpr float GLINT_PARENT[16] = {
    -1.0f,
    -0.6961928009986877f,
    -0.5250730514526367f,
    -0.39491748809814453f,
    -0.28444138169288635f,
    -0.18477343022823334f,
    -0.09105003625154495f,
    0.0f,
    0.07958029955625534f,
    0.16093020141124725f,
    0.24611230194568634f,
    0.33791524171829224f,
    0.44070982933044434f,
    0.5626170039176941f,
    0.7229568362236023f,
    1.0f,
};

__constant__ float d_GLINT_PARENT[16];

static inline bool is_forbidden_tmp(const std::string& p) {
    if (glint_is_forbidden_tmp_cstr(p.c_str()) != 0) {
        return true;
    }
    std::error_code ec;
    const std::string ns = fs::path(p).lexically_normal().string();
    if (glint_is_forbidden_tmp_cstr(ns.c_str()) != 0) {
        return true;
    }
    const fs::path abs_p = fs::weakly_canonical(fs::path(p), ec);
    if (!ec && glint_is_forbidden_tmp_cstr(abs_p.string().c_str()) != 0) {
        return true;
    }
    return false;
}

struct Phi4Config {
    int H = 5120;
    int INTER = 17920;
    int NQ = 40;
    int NKV = 10;
    int HD = 128;
    int ROT = 128;
    int QKV = 7680;
    int LAYERS = 40;
    int V = 100352;
    float EPS = 1e-5f;
    double ROPE_THETA = 250000.0;
    int V_CHUNK = 16384;
    int max_pos = 95;
};

struct MultiShardSet {
    std::vector<SafeTensors> shards;
    std::unordered_map<std::string, const TensorEntry*> by_name;

    bool open_path(const std::string& dir_or_file) {
        close_all();
        std::error_code ec;
        if (!fs::exists(dir_or_file, ec)) return false;
        std::vector<std::string> files;
        if (fs::is_regular_file(dir_or_file, ec)) {
            files.push_back(dir_or_file);
        } else {
            for (const auto& entry : fs::directory_iterator(dir_or_file, ec)) {
                if (!entry.is_regular_file(ec)) continue;
                std::string name = entry.path().filename().string();
                if (name.size() > 12 && name.substr(name.size() - 12) == ".safetensors") {
                    files.push_back(entry.path().string());
                }
            }
            std::sort(files.begin(), files.end());
        }
        if (files.empty()) return false;
        shards.resize(files.size());
        for (size_t i = 0; i < files.size(); ++i) {
            if (safetensors_open(&shards[i], files[i].c_str()) != 0) {
                shards.resize(i);
                close_all();
                return false;
            }
            for (int j = 0; j < shards[i].n_entries; ++j) {
                by_name[shards[i].entries[j].name] = &shards[i].entries[j];
            }
        }
        return true;
    }

    const TensorEntry* find(const std::string& key) const {
        auto it = by_name.find(key);
        return (it == by_name.end()) ? nullptr : it->second;
    }

    const uint16_t* req_bf16(const std::string& key) const {
        const TensorEntry* e = find(key);
        if (!e || std::strcmp(e->dtype, "BF16") != 0) {
            std::fprintf(stderr, "ERROR: missing BF16 tensor %s\n", key.c_str());
            std::exit(12);
        }
        return static_cast<const uint16_t*>(e->data);
    }

    const uint8_t* req_u8(const std::string& key) const {
        const TensorEntry* e = find(key);
        if (!e || std::strcmp(e->dtype, "U8") != 0) {
            std::fprintf(stderr, "ERROR: missing U8 tensor %s\n", key.c_str());
            std::exit(12);
        }
        return static_cast<const uint8_t*>(e->data);
    }

    const float* req_f32(const std::string& key) const {
        const TensorEntry* e = find(key);
        if (!e || std::strcmp(e->dtype, "F32") != 0) {
            std::fprintf(stderr, "ERROR: missing F32 tensor %s\n", key.c_str());
            std::exit(12);
        }
        return static_cast<const float*>(e->data);
    }

    void close_all() {
        for (auto& s : shards) safetensors_close(&s);
        shards.clear();
        by_name.clear();
    }

    ~MultiShardSet() { close_all(); }
};

// -------------------- CUDA Kernels --------------------

__global__ void k_bf16_to_f32(const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, int64_t n) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __bfloat162float(src[i]);
}

__global__ void k_f32_to_bf16(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int64_t n) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16(src[i]);
}

__global__ void k_add_bf16(const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b, __nv_bfloat16* __restrict__ out, int64_t n) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2bfloat16(__bfloat162float(a[i]) + __bfloat162float(b[i]));
}

__global__ void k_add_f32(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out, int64_t n) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

__global__ void k_rms_norm_fwd(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    float* __restrict__ inv_rms_out,
    int H,
    float eps
) {
    int row = blockIdx.x;
    const __nv_bfloat16* xr = x + static_cast<int64_t>(row) * H;
    __nv_bfloat16* yr = y + static_cast<int64_t>(row) * H;

    float s = 0.0f;
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        float v = __bfloat162float(xr[d]);
        s += v * v;
    }
    __shared__ float sh[256];
    sh[threadIdx.x] = s;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) sh[threadIdx.x] += sh[threadIdx.x + stride];
        __syncthreads();
    }
    float inv_rms = rsqrtf(sh[0] / static_cast<float>(H) + eps);
    if (threadIdx.x == 0 && inv_rms_out) inv_rms_out[row] = inv_rms;
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        float v = __bfloat162float(xr[d]) * inv_rms * __bfloat162float(w[d]);
        yr[d] = __float2bfloat16(v);
    }
}

__global__ void k_rms_norm_bwd(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const float* __restrict__ inv_rms_buf,
    const float* __restrict__ dy,
    float* __restrict__ dx,
    int H
) {
    int row = blockIdx.x;
    const __nv_bfloat16* xr = x + static_cast<int64_t>(row) * H;
    const float* dyr = dy + static_cast<int64_t>(row) * H;
    float* dxr = dx + static_cast<int64_t>(row) * H;
    float inv_rms = inv_rms_buf[row];

    float dot_vu = 0.0f;
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        float u = __bfloat162float(xr[d]) * inv_rms;
        float v = dyr[d] * __bfloat162float(w[d]);
        dot_vu += v * u;
    }
    __shared__ float sh[256];
    sh[threadIdx.x] = dot_vu;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) sh[threadIdx.x] += sh[threadIdx.x + stride];
        __syncthreads();
    }
    float mean_vu = sh[0] / static_cast<float>(H);
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        float u = __bfloat162float(xr[d]) * inv_rms;
        float v = dyr[d] * __bfloat162float(w[d]);
        dxr[d] = inv_rms * (v - u * mean_vu);
    }
}

__global__ void k_swiglu_fwd(
    const __nv_bfloat16* __restrict__ gate_up,
    __nv_bfloat16* __restrict__ out,
    int INTER
) {
    int row = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= INTER) return;
    const __nv_bfloat16* r = gate_up + static_cast<int64_t>(row) * (2 * INTER);
    float g = __bfloat162float(r[i]);
    float u = __bfloat162float(r[INTER + i]);
    float sig = 1.0f / (1.0f + expf(-g));
    out[static_cast<int64_t>(row) * INTER + i] = __float2bfloat16(g * sig * u);
}

__global__ void k_swiglu_bwd(
    const __nv_bfloat16* __restrict__ gate_up,
    const float* __restrict__ d_out,
    float* __restrict__ d_gate_up,
    int INTER
) {
    int row = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= INTER) return;
    const __nv_bfloat16* r = gate_up + static_cast<int64_t>(row) * (2 * INTER);
    float* dr = d_gate_up + static_cast<int64_t>(row) * (2 * INTER);
    float dout = d_out[static_cast<int64_t>(row) * INTER + i];
    float g = __bfloat162float(r[i]);
    float u = __bfloat162float(r[INTER + i]);
    float sig = 1.0f / (1.0f + expf(-g));
    float silu = g * sig;
    float dsilu_dg = sig * (1.0f + g * (1.0f - sig));
    dr[i] = dout * u * dsilu_dg;
    dr[INTER + i] = dout * silu;
}

__global__ void k_rope_split_qkv_fwd(
    const __nv_bfloat16* __restrict__ qkv, // [B*S, (NQ + 2*NKV)*HD]
    __nv_bfloat16* __restrict__ q_rot,     // [B*S, NQ, HD]
    __nv_bfloat16* __restrict__ k_rot,     // [B*S, NKV, HD]
    __nv_bfloat16* __restrict__ v_out,     // [B*S, NKV, HD]
    int S, int B, int NQ, int NKV, int HD, int ROT, double rope_theta
) {
    int row = blockIdx.y; // 0 .. B*S - 1
    int pos = row % S;
    int total_h = NQ + 2 * NKV;
    int h = blockIdx.x;
    int d = threadIdx.x; // 0 .. HD - 1
    if (h >= total_h || d >= HD) return;

    int QKV = total_h * HD;
    const __nv_bfloat16* src_row = qkv + static_cast<int64_t>(row) * QKV;

    if (h >= NQ + NKV) {
        int hkv = h - (NQ + NKV);
        v_out[(static_cast<int64_t>(row) * NKV + hkv) * HD + d] = src_row[h * HD + d];
        return;
    }

    int half_rot = ROT / 2;
    float val = __bfloat162float(src_row[h * HD + d]);
    float out_v = val;
    if (d < ROT) {
        int j = (d < half_rot) ? d : (d - half_rot);
        double freq = 1.0 / pow(rope_theta, static_cast<double>(2 * j) / static_cast<double>(ROT));
        double ang = static_cast<double>(pos) * freq;
        float c = static_cast<float>(cos(ang));
        float s = static_cast<float>(sin(ang));
        if (d < half_rot) {
            float v_hi = __bfloat162float(src_row[h * HD + d + half_rot]);
            out_v = val * c - v_hi * s;
        } else {
            float v_lo = __bfloat162float(src_row[h * HD + d - half_rot]);
            out_v = val * c + v_lo * s;
        }
    }

    if (h < NQ) {
        q_rot[(static_cast<int64_t>(row) * NQ + h) * HD + d] = __float2bfloat16(out_v);
    } else {
        int hkv = h - NQ;
        k_rot[(static_cast<int64_t>(row) * NKV + hkv) * HD + d] = __float2bfloat16(out_v);
    }
}

__global__ void k_rope_merge_qkv_bwd(
    const float* __restrict__ dq_rot, // [S, NQ, HD]
    const float* __restrict__ dk_rot, // [S, NKV, HD]
    const float* __restrict__ dv,     // [S, NKV, HD]
    float* __restrict__ d_qkv,        // [S, (NQ + 2*NKV)*HD]
    int S, int NQ, int NKV, int HD, int ROT, double rope_theta
) {
    int pos = blockIdx.y;
    int h = blockIdx.x;
    int d = threadIdx.x;
    int total_h = NQ + 2 * NKV;
    if (pos >= S || h >= total_h || d >= HD) return;
    int QKV = total_h * HD;
    float* dst = d_qkv + static_cast<int64_t>(pos) * QKV + h * HD;

    if (h >= NQ + NKV) {
        int hkv = h - (NQ + NKV);
        dst[d] = dv[(static_cast<int64_t>(pos) * NKV + hkv) * HD + d];
        return;
    }

    const float* src = (h < NQ)
        ? (dq_rot + (static_cast<int64_t>(pos) * NQ + h) * HD)
        : (dk_rot + (static_cast<int64_t>(pos) * NKV + (h - NQ)) * HD);

    float out_v = src[d];
    int half_rot = ROT / 2;
    if (d < ROT) {
        int j = (d < half_rot) ? d : (d - half_rot);
        double freq = 1.0 / pow(rope_theta, static_cast<double>(2 * j) / static_cast<double>(ROT));
        double ang = static_cast<double>(pos) * freq;
        float c = static_cast<float>(cos(ang));
        float s = static_cast<float>(sin(ang));
        if (d < half_rot) {
            out_v = src[d] * c + src[d + half_rot] * s;
        } else {
            out_v = src[d] * c - src[d - half_rot] * s;
        }
    }
    dst[d] = out_v;
}

__global__ void k_causal_gqa_fwd(
    const __nv_bfloat16* __restrict__ q_rot, // [B*S, NQ, HD]
    const __nv_bfloat16* __restrict__ k_rot, // [B*S, NKV, HD]
    const __nv_bfloat16* __restrict__ v,     // [B*S, NKV, HD]
    __nv_bfloat16* __restrict__ attn_out,    // [B*S, NQ, HD]
    float* __restrict__ probs_out,           // [B, NQ, S, S] optional (nullptr when fwd-only)
    int S, int NQ, int NKV, int HD
) {
    int b = blockIdx.z;
    int hq = blockIdx.y;
    int t = blockIdx.x;
    int d = threadIdx.x; // assumes blockDim.x == HD (128)
    int hkv = hq / (NQ / NKV);
    float scale = rsqrtf(static_cast<float>(HD));

    // Shared memory holds scores for s in [0..t] (max S <= 128)
    extern __shared__ float smem[];
    float* scores = smem; // size S

    const __nv_bfloat16* qt = q_rot + (static_cast<int64_t>(b * S + t) * NQ + hq) * HD;
    float q_val = __bfloat162float(qt[d]);

    // Compute dot(q_t, k_s) for s = 0..t sequentially across s using warp/block reduction?
    // Even cleaner: 128 threads, each thread computes 4 partial sums or iterate s=0..t with warp shuffle!
    // Since HD=128 (4 warps), use 4-warp reduction per s!
    __shared__ float warp_red[4];
    int wid = d >> 5;
    int lane = d & 31;
    int n_warps = (HD + 31) >> 5;

    float max_sc = -1e30f;
    for (int s = 0; s <= t; ++s) {
        const __nv_bfloat16* ks = k_rot + (static_cast<int64_t>(b * S + s) * NKV + hkv) * HD;
        float prod = q_val * __bfloat162float(ks[d]);
        for (int off = 16; off > 0; off >>= 1) {
            float other = __shfl_down_sync(0xFFFFFFFFu, prod, off);
            if (lane + off < 32 && (wid * 32 + lane + off) < HD) prod += other;
        }
        if (lane == 0) warp_red[wid] = prod;
        __syncthreads();
        if (d == 0) {
            float total = 0.0f;
            for (int w = 0; w < n_warps; ++w) total += warp_red[w];
            float sum = total * scale;
            scores[s] = sum;
            if (sum > max_sc) max_sc = sum;
        }
        __syncthreads();
    }

    __shared__ float denom_sh;
    if (d == 0) {
        float denom = 0.0f;
        for (int s = 0; s <= t; ++s) {
            float p = expf(scores[s] - max_sc);
            scores[s] = p;
            denom += p;
        }
        denom_sh = denom;
    }
    __syncthreads();

    float inv_denom = 1.0f / denom_sh;
    float acc = 0.0f;
    for (int s = 0; s <= t; ++s) {
        float p = scores[s] * inv_denom;
        if (probs_out && d == 0) {
            probs_out[((static_cast<int64_t>(b) * NQ + hq) * S + t) * S + s] = p;
        }
        const __nv_bfloat16* vs = v + (static_cast<int64_t>(b * S + s) * NKV + hkv) * HD;
        acc += p * __bfloat162float(vs[d]);
    }
    if (probs_out && d == 0) {
        for (int s = t + 1; s < S; ++s) {
            probs_out[((static_cast<int64_t>(b) * NQ + hq) * S + t) * S + s] = 0.0f;
        }
    }
    attn_out[(static_cast<int64_t>(b * S + t) * NQ + hq) * HD + d] = __float2bfloat16(acc);
}

// Backward attention for B=1:
// Pass 1: per (hq, t), compute d_score[hq, t, s] and accumulate dq_rot[t, hq, d]
__global__ void k_causal_gqa_bwd_qd(
    const __nv_bfloat16* __restrict__ k_rot,     // [S, NKV, HD]
    const __nv_bfloat16* __restrict__ v,         // [S, NKV, HD]
    const float* __restrict__ probs,             // [NQ, S, S]
    const float* __restrict__ d_attn_out,        // [S, NQ, HD]
    float* __restrict__ d_score,                 // [NQ, S, S]
    float* __restrict__ dq_rot,                  // [S, NQ, HD]
    int S, int NQ, int NKV, int HD
) {
    int hq = blockIdx.y;
    int t = blockIdx.x;
    int d = threadIdx.x;
    int hkv = hq / (NQ / NKV);
    float scale = rsqrtf(static_cast<float>(HD));

    extern __shared__ float smem[];
    float* dprob = smem; // size S

    float da = d_attn_out[(static_cast<int64_t>(t) * NQ + hq) * HD + d];
    __shared__ float warp_red[4];
    int wid = d >> 5;
    int lane = d & 31;
    int n_warps = (HD + 31) >> 5;

    float dot_p = 0.0f;
    for (int s = 0; s <= t; ++s) {
        const __nv_bfloat16* vs = v + (static_cast<int64_t>(s) * NKV + hkv) * HD;
        float prod = da * __bfloat162float(vs[d]);
        for (int off = 16; off > 0; off >>= 1) {
            float other = __shfl_down_sync(0xFFFFFFFFu, prod, off);
            if (lane + off < 32 && (wid * 32 + lane + off) < HD) prod += other;
        }
        if (lane == 0) warp_red[wid] = prod;
        __syncthreads();
        if (d == 0) {
            float dp = 0.0f;
            for (int w = 0; w < n_warps; ++w) dp += warp_red[w];
            dprob[s] = dp;
            float p = probs[(static_cast<int64_t>(hq) * S + t) * S + s];
            dot_p += p * dp;
        }
        __syncthreads();
    }

    __shared__ float dot_p_sh;
    if (d == 0) dot_p_sh = dot_p;
    __syncthreads();

    float dq_acc = 0.0f;
    for (int s = 0; s <= t; ++s) {
        float p = probs[(static_cast<int64_t>(hq) * S + t) * S + s];
        float ds = p * (dprob[s] - dot_p_sh) * scale;
        if (d == 0) d_score[(static_cast<int64_t>(hq) * S + t) * S + s] = ds;
        const __nv_bfloat16* ks = k_rot + (static_cast<int64_t>(s) * NKV + hkv) * HD;
        dq_acc += ds * __bfloat162float(ks[d]);
    }
    if (d == 0) {
        for (int s = t + 1; s < S; ++s) d_score[(static_cast<int64_t>(hq) * S + t) * S + s] = 0.0f;
    }
    dq_rot[(static_cast<int64_t>(t) * NQ + hq) * HD + d] = dq_acc;
}

// Pass 2: per (hkv, s), accumulate dk_rot and dv across all hq in group and t >= s
__global__ void k_causal_gqa_bwd_kv(
    const __nv_bfloat16* __restrict__ q_rot,     // [S, NQ, HD]
    const float* __restrict__ probs,             // [NQ, S, S]
    const float* __restrict__ d_attn_out,        // [S, NQ, HD]
    const float* __restrict__ d_score,           // [NQ, S, S]
    float* __restrict__ dk_rot,                  // [S, NKV, HD]
    float* __restrict__ dv,                      // [S, NKV, HD]
    int S, int NQ, int NKV, int HD
) {
    int hkv = blockIdx.y;
    int s = blockIdx.x;
    int d = threadIdx.x;
    int gqa = NQ / NKV;
    int hq0 = hkv * gqa;

    float dk_acc = 0.0f;
    float dv_acc = 0.0f;
    for (int g = 0; g < gqa; ++g) {
        int hq = hq0 + g;
        for (int t = s; t < S; ++t) {
            float ds = d_score[(static_cast<int64_t>(hq) * S + t) * S + s];
            float p  = probs[(static_cast<int64_t>(hq) * S + t) * S + s];
            float qv = __bfloat162float(q_rot[(static_cast<int64_t>(t) * NQ + hq) * HD + d]);
            float da = d_attn_out[(static_cast<int64_t>(t) * NQ + hq) * HD + d];
            dk_acc += ds * qv;
            dv_acc += p * da;
        }
    }
    dk_rot[(static_cast<int64_t>(s) * NKV + hkv) * HD + d] = dk_acc;
    dv[(static_cast<int64_t>(s) * NKV + hkv) * HD + d] = dv_acc;
}

// Dequantize nearest_pin_v1 row-major [N, K/2] + absmax [N*K/64] -> BF16 [N, K] on GPU
__global__ void k_dequant_pin1_to_bf16(
    const uint8_t* __restrict__ hole_rm,
    const float* __restrict__ absmax,
    __nv_bfloat16* __restrict__ w_bf16,
    int N, int K
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t NK = static_cast<int64_t>(N) * K;
    if (idx >= NK) return;
    uint8_t hb = hole_rm[idx >> 1];
    uint8_t h = (idx & 1) ? ((hb >> 4) & 0x0Fu) : (hb & 0x0Fu);
    float w = d_GLINT_PARENT[h] * absmax[idx >> 6];
    w_bf16[idx] = __float2bfloat16(w);
}

// Dequantize pin_v2_ri006_kmajor U8 [K, N/2] + s_row [N] -> F32 [N, K] (row-major) for cublasSgemm or add to W_hole
__global__ void k_dequant_ri006_to_nk_f32(
    const uint8_t* __restrict__ kmaj,
    const float* __restrict__ s_row,
    float* __restrict__ delta_nk,
    int N, int K
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t NK = static_cast<int64_t>(N) * K;
    if (idx >= NK) return;
    int r = static_cast<int>(idx / K);
    int c = static_cast<int>(idx - static_cast<int64_t>(r) * K);
    uint8_t kb = kmaj[static_cast<int64_t>(c) * (N >> 1) + (r >> 1)];
    uint8_t u = (r & 1) ? ((kb >> 4) & 0x0Fu) : (kb & 0x0Fu);
    int q = static_cast<int>(u) - 8;
    delta_nk[idx] = static_cast<float>(q) * s_row[r];
}

// Apply top-k_keep channels of RI-006 correction in-place during nonlinear forward evaluation:
// Reads x [M, K] BF16, top_idx [M, k_keep] (sorted or selected channels), adds corr [M, N] to out [M, N] BF16.
// Wait: we can mask x into x_mask [M, K] BF16 and run cublasGemmEx(delta_nk_bf16, x_mask)!
__global__ void k_add_ri006_to_wh_bf16(
    const uint8_t* __restrict__ hole_rm,
    const float* __restrict__ absmax,
    const uint8_t* __restrict__ kmaj,
    const float* __restrict__ s_row,
    __nv_bfloat16* __restrict__ delta_bf16,
    int N, int K
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t NK = static_cast<int64_t>(N) * K;
    if (idx >= NK) return;
    int r = static_cast<int>(idx / K);
    int c = static_cast<int>(idx - static_cast<int64_t>(r) * K);
    uint8_t kb = kmaj[static_cast<int64_t>(c) * (N >> 1) + (r >> 1)];
    uint8_t u = (r & 1) ? ((kb >> 4) & 0x0Fu) : (kb & 0x0Fu);
    int q = static_cast<int>(u) - 8;
    delta_bf16[idx] = __float2bfloat16(static_cast<float>(q) * s_row[r]);
}

// Per-row top-k selection (for small k <= K, using partial mask or scoring) -> simpler: score sc[m, c] = |x[m, c]| * col_l2[c],
// find k_keep-th threshold via binary search on log/linear value or host/CUDA?
// Even simpler & exact: copy x [M, K] BF16 to host? No! M = 384 (12*32) or M = 1140 (12*95) -> 1140 * 17920 * 2 B = 39 MB!
// Better: on GPU, 1 block per row m (1140 blocks x 256 threads): compute score_c in shared/global, or copy scores to host?
// Wait: binary search on threshold T per row on GPU! 28 iterations of counting >= T in 1 block per row gives EXACT top-k_keep threshold in ~0.05 ms with 0 sort buffers!!
__global__ void k_select_topk_mask_row(
    const __nv_bfloat16* __restrict__ x, // [M, K]
    const float* __restrict__ col_l2,    // [K]
    __nv_bfloat16* __restrict__ x_mask,  // [M, K]
    int M, int K, int k_keep
) {
    int m = blockIdx.x;
    if (m >= M) return;
    const __nv_bfloat16* xr = x + static_cast<int64_t>(m) * K;
    __nv_bfloat16* xm = x_mask + static_cast<int64_t>(m) * K;

    if (k_keep >= K) {
        for (int c = threadIdx.x; c < K; c += blockDim.x) xm[c] = xr[c];
        return;
    }
    if (k_keep <= 0) {
        for (int c = threadIdx.x; c < K; c += blockDim.x) xm[c] = __float2bfloat16(0.0f);
        return;
    }

    __shared__ int sh_cnt[256];
    __shared__ int sh_scan[256];

    /* Exact 31-bit IEEE-754 ordered-uint32 radix bisection on non-negative score |x[m, c]| * col_l2[c]:
     * Zero float-midpoint rounding drift across full FP32 dynamic range, and exact == thr tie quota (0 low-index tie theft). */
    uint32_t thr = 0u;
    for (int bi = 30; bi >= 0; --bi) {
        const uint32_t cand = thr | (1u << bi);
        int cnt = 0;
        for (int c = threadIdx.x; c < K; c += blockDim.x) {
            const float sc = fabsf(__bfloat162float(xr[c])) * col_l2[c];
            const uint32_t key = __float_as_uint(sc) & 0x7FFFFFFFu;
            if (key >= cand) ++cnt;
        }
        sh_cnt[threadIdx.x] = cnt;
        __syncthreads();
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (threadIdx.x < s) sh_cnt[threadIdx.x] += sh_cnt[threadIdx.x + s];
            __syncthreads();
        }
        if (sh_cnt[0] >= k_keep) thr = cand;
        __syncthreads();
    }

    int gt_cnt = 0;
    for (int c = threadIdx.x; c < K; c += blockDim.x) {
        const float sc = fabsf(__bfloat162float(xr[c])) * col_l2[c];
        const uint32_t key = __float_as_uint(sc) & 0x7FFFFFFFu;
        if (key > thr) ++gt_cnt;
    }
    sh_cnt[threadIdx.x] = gt_cnt;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) sh_cnt[threadIdx.x] += sh_cnt[threadIdx.x + s];
        __syncthreads();
    }
    int rem_ties = k_keep - sh_cnt[0];
    if (rem_ties < 0) rem_ties = 0;
    __syncthreads();

    /* Deterministic parallel tile prefix-sum tie allocation strictly on key == thr (in ascending channel order). */
    for (int c0 = 0; c0 < K; c0 += blockDim.x) {
        const int c = c0 + threadIdx.x;
        uint32_t key = 0u;
        __nv_bfloat16 xv = __float2bfloat16(0.0f);
        if (c < K) {
            xv = xr[c];
            const float sc = fabsf(__bfloat162float(xv)) * col_l2[c];
            key = __float_as_uint(sc) & 0x7FFFFFFFu;
        }
        const int is_eq = (c < K && key == thr) ? 1 : 0;
        sh_scan[threadIdx.x] = is_eq;
        __syncthreads();
        for (int off = 1; off < blockDim.x; off <<= 1) {
            const int add = (threadIdx.x >= off) ? sh_scan[threadIdx.x - off] : 0;
            __syncthreads();
            sh_scan[threadIdx.x] += add;
            __syncthreads();
        }
        if (c < K) {
            const int eq_rank = sh_scan[threadIdx.x] - is_eq;
            const bool keep = (key > thr) || (is_eq != 0 && eq_rank < rem_ties);
            xm[c] = keep ? xv : __float2bfloat16(0.0f);
        }
        const int tile_eq = sh_scan[blockDim.x - 1];
        rem_ties = (rem_ties > tile_eq) ? (rem_ties - tile_eq) : 0;
        __syncthreads();
    }
}

// Running top-2 reduction over vocab tile logits [M_eval, v_len]
__global__ void k_update_top2_tile(
    const float* __restrict__ tile_logits, // [M_eval, v_len]
    int v_offset,
    int v_len,
    float* __restrict__ best1_val,
    int* __restrict__ best1_idx,
    float* __restrict__ best2_val,
    int* __restrict__ best2_idx,
    const int* __restrict__ target_y1, // optional [M_eval] for fold_headroom
    float* __restrict__ target_z1,     // optional [M_eval]
    float* __restrict__ max_rival      // optional [M_eval]
) {
    int m = blockIdx.x;
    const float* row = tile_logits + static_cast<int64_t>(m) * v_len;

    float v1 = -1e30f, v2 = -1e30f;
    int i1 = -1, i2 = -1;
    float mr = -1e30f;
    float tz1 = 0.0f;
    int ty1 = target_y1 ? target_y1[m] : -1;

    for (int j = threadIdx.x; j < v_len; j += blockDim.x) {
        float z = row[j];
        int gidx = v_offset + j;
        if (z > v1) {
            v2 = v1; i2 = i1;
            v1 = z;  i1 = gidx;
        } else if (z > v2) {
            v2 = z;  i2 = gidx;
        }
        if (target_y1) {
            if (gidx == ty1) tz1 = z;
            else if (z > mr) mr = z;
        }
    }

    __shared__ float sv1[256], sv2[256], smr[256], stz[256];
    __shared__ int si1[256], si2[256];
    sv1[threadIdx.x] = v1; si1[threadIdx.x] = i1;
    sv2[threadIdx.x] = v2; si2[threadIdx.x] = i2;
    smr[threadIdx.x] = mr; stz[threadIdx.x] = tz1;
    __syncthreads();

    if (threadIdx.x == 0) {
        float g1 = best1_val[m], g2 = best2_val[m];
        int gi1 = best1_idx[m], gi2 = best2_idx[m];
        float gmr = max_rival ? max_rival[m] : -1e30f;
        for (int t = 0; t < blockDim.x; ++t) {
            float cvals[2] = {sv1[t], sv2[t]};
            int cidxs[2] = {si1[t], si2[t]};
            for (int k = 0; k < 2; ++k) {
                if (cidxs[k] < 0) continue;
                if (cvals[k] > g1) {
                    g2 = g1; gi2 = gi1;
                    g1 = cvals[k]; gi1 = cidxs[k];
                } else if (cvals[k] > g2 && cidxs[k] != gi1) {
                    g2 = cvals[k]; gi2 = cidxs[k];
                }
            }
            if (target_y1) {
                if (smr[t] > gmr) gmr = smr[t];
                if (ty1 >= v_offset && ty1 < v_offset + v_len && stz[t] != 0.0f) {
                    target_z1[m] = stz[t];
                }
            }
        }
        best1_val[m] = g1; best1_idx[m] = gi1;
        best2_val[m] = g2; best2_idx[m] = gi2;
        if (max_rival) max_rival[m] = gmr;
        // Exact check for target_z1 if ty1 was in this tile and literally 0.0
        if (target_y1 && ty1 >= v_offset && ty1 < v_offset + v_len) {
            target_z1[m] = row[ty1 - v_offset];
        }
    }
}

// Compute unit-projected costate curves c_{j,m} and L2 norms
__global__ void k_mul_row_elem(const float* __restrict__ proj, const float* __restrict__ x, float* __restrict__ c_out, int B, int K) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < static_cast<int64_t>(B) * K) {
        c_out[idx] = proj[idx] * x[idx];
    }
}

// -------------------- Streaming Engine --------------------

static inline int cdiv(int a, int b) { return (a + b - 1) / b; }

static std::vector<std::vector<int>> load_prompt_file(const std::string& path, int expected_rows, int expected_cols_min, int vocab_size) {
    std::ifstream ifs(path);
    if (!ifs) {
        std::fprintf(stderr, "ERROR: cannot open token file %s\n", path.c_str());
        std::exit(13);
    }
    std::vector<std::vector<int>> rows;
    std::string line;
    while (std::getline(ifs, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        std::istringstream iss(line);
        std::vector<int> row;
        int tok;
        while (iss >> tok) {
            if (tok < 0 || tok >= vocab_size) {
                std::fprintf(stderr, "ERROR: token %d out of [0, %d) in %s\n", tok, vocab_size, path.c_str());
                std::exit(13);
            }
            row.push_back(tok);
        }
        if (!row.empty()) rows.push_back(std::move(row));
    }
    if (static_cast<int>(rows.size()) != expected_rows) {
        std::fprintf(stderr, "ERROR: expected %d rows in %s, got %zu\n", expected_rows, path.c_str(), rows.size());
        std::exit(13);
    }
    for (int i = 0; i < expected_rows; ++i) {
        if (static_cast<int>(rows[i].size()) < expected_cols_min) {
            std::fprintf(stderr, "ERROR: row %d in %s has %zu < %d tokens\n", i, path.c_str(), rows[i].size(), expected_cols_min);
            std::exit(13);
        }
    }
    return rows;
}

struct RollResult {
    std::vector<int> top1;          // [12 * 32]
    std::vector<int> top2;          // [12 * 32]
    std::vector<int> m100;          // [12 * 32]
    std::vector<float> fold_hr;     // [12 * 32] if target_y1 provided
};

class StreamingPhi4Engine {
public:
    Phi4Config cfg;
    cublasHandle_t cublas = nullptr;
    const MultiShardSet& bf16_shards;
    const MultiShardSet* pin1_shards = nullptr;
    const MultiShardSet* pin2_shards = nullptr;

    // Reusable 1-layer device weight buffers (max 1 layer = ~650 MiB BF16)
    __nv_bfloat16 *d_w_qkv = nullptr, *d_w_o = nullptr, *d_w_gu = nullptr, *d_w_dn = nullptr;
    __nv_bfloat16 *d_in_norm = nullptr, *d_post_norm = nullptr, *d_fnorm = nullptr;
    // Optional RI-006 delta buffer (1 linear at a time during Pareto eval, max = gate_up [35840, 5120] BF16 = 350 MiB)
    __nv_bfloat16 *d_delta_bf16 = nullptr, *d_x_mask = nullptr;
    float *d_col_l2 = nullptr;

    // Reusable lm_head tile buffer [V_CHUNK, H] BF16 = 160 MiB
    __nv_bfloat16* d_lm_tile = nullptr;
    float* d_tile_logits = nullptr; // [384, V_CHUNK] = 24 MiB

    // Batch forward activations (B*S <= 12*95 = 1140)
    static constexpr int MAX_BS = 12 * 95;
    static constexpr int MAX_EVAL = 12 * 32;
    __nv_bfloat16 *d_x = nullptr, *d_xn = nullptr, *d_qkv = nullptr, *d_qrot = nullptr, *d_krot = nullptr;
    __nv_bfloat16 *d_v = nullptr, *d_attn_out = nullptr, *d_o_out = nullptr, *d_gu = nullptr, *d_dn_in = nullptr, *d_dn_out = nullptr;
    __nv_bfloat16 *d_eval_h = nullptr;
    float *d_b1v = nullptr, *d_b2v = nullptr, *d_tz1 = nullptr, *d_mr = nullptr;
    int *d_b1i = nullptr, *d_b2i = nullptr, *d_ty1 = nullptr;

    // Host buffers for embed gather
    std::vector<uint16_t> h_emb_gather;
    const uint16_t* h_embed_tokens = nullptr;
    const uint16_t* h_lm_head = nullptr;

    StreamingPhi4Engine(const Phi4Config& c, const MultiShardSet& b, const MultiShardSet* p1 = nullptr, const MultiShardSet* p2 = nullptr)
        : cfg(c), bf16_shards(b), pin1_shards(p1), pin2_shards(p2) {
        CUBLAS_CHECK(cublasCreate(&cublas));
        CUDA_CHECK(cudaMemcpyToSymbol(d_GLINT_PARENT, GLINT_PARENT, sizeof(GLINT_PARENT)));

        h_embed_tokens = bf16_shards.req_bf16("model.embed_tokens.weight");
        h_lm_head = bf16_shards.req_bf16("lm_head.weight");

        CUDA_CHECK(cudaMalloc(&d_w_qkv, static_cast<size_t>(cfg.QKV) * cfg.H * 2));
        CUDA_CHECK(cudaMalloc(&d_w_o,   static_cast<size_t>(cfg.H) * cfg.H * 2));
        CUDA_CHECK(cudaMalloc(&d_w_gu,  static_cast<size_t>(2 * cfg.INTER) * cfg.H * 2));
        CUDA_CHECK(cudaMalloc(&d_w_dn,  static_cast<size_t>(cfg.H) * cfg.INTER * 2));
        CUDA_CHECK(cudaMalloc(&d_in_norm,   static_cast<size_t>(cfg.H) * 2));
        CUDA_CHECK(cudaMalloc(&d_post_norm, static_cast<size_t>(cfg.H) * 2));
        CUDA_CHECK(cudaMalloc(&d_fnorm,     static_cast<size_t>(cfg.H) * 2));
        CUDA_CHECK(cudaMemcpy(d_fnorm, bf16_shards.req_bf16("model.norm.weight"), static_cast<size_t>(cfg.H) * 2, cudaMemcpyHostToDevice));

        CUDA_CHECK(cudaMalloc(&d_lm_tile,     static_cast<size_t>(cfg.V_CHUNK) * cfg.H * 2));
        CUDA_CHECK(cudaMalloc(&d_tile_logits, static_cast<size_t>(MAX_EVAL) * cfg.V_CHUNK * sizeof(float)));

        CUDA_CHECK(cudaMalloc(&d_x,        static_cast<size_t>(MAX_BS) * cfg.H * 2));
        CUDA_CHECK(cudaMalloc(&d_xn,       static_cast<size_t>(MAX_BS) * cfg.H * 2));
        CUDA_CHECK(cudaMalloc(&d_qkv,      static_cast<size_t>(MAX_BS) * cfg.QKV * 2));
        CUDA_CHECK(cudaMalloc(&d_qrot,     static_cast<size_t>(MAX_BS) * cfg.NQ * cfg.HD * 2));
        CUDA_CHECK(cudaMalloc(&d_krot,     static_cast<size_t>(MAX_BS) * cfg.NKV * cfg.HD * 2));
        CUDA_CHECK(cudaMalloc(&d_v,        static_cast<size_t>(MAX_BS) * cfg.NKV * cfg.HD * 2));
        CUDA_CHECK(cudaMalloc(&d_attn_out, static_cast<size_t>(MAX_BS) * cfg.NQ * cfg.HD * 2));
        CUDA_CHECK(cudaMalloc(&d_o_out,    static_cast<size_t>(MAX_BS) * cfg.H * 2));
        CUDA_CHECK(cudaMalloc(&d_gu,       static_cast<size_t>(MAX_BS) * 2 * cfg.INTER * 2));
        CUDA_CHECK(cudaMalloc(&d_dn_in,    static_cast<size_t>(MAX_BS) * cfg.INTER * 2));
        CUDA_CHECK(cudaMalloc(&d_dn_out,   static_cast<size_t>(MAX_BS) * cfg.H * 2));
        CUDA_CHECK(cudaMalloc(&d_eval_h,   static_cast<size_t>(MAX_EVAL) * cfg.H * 2));

        CUDA_CHECK(cudaMalloc(&d_b1v, MAX_EVAL * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_b2v, MAX_EVAL * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_b1i, MAX_EVAL * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_b2i, MAX_EVAL * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_ty1, MAX_EVAL * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_tz1, MAX_EVAL * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_mr,  MAX_EVAL * sizeof(float)));

        if (pin2_shards) {
            CUDA_CHECK(cudaMalloc(&d_delta_bf16, static_cast<size_t>(2 * cfg.INTER) * cfg.H * 2));
            CUDA_CHECK(cudaMalloc(&d_x_mask,     static_cast<size_t>(MAX_BS) * cfg.INTER * 2));
            CUDA_CHECK(cudaMalloc(&d_col_l2,     static_cast<size_t>(cfg.INTER) * sizeof(float)));
        }
    }

    ~StreamingPhi4Engine() {
        cudaFree(d_w_qkv); cudaFree(d_w_o); cudaFree(d_w_gu); cudaFree(d_w_dn);
        cudaFree(d_in_norm); cudaFree(d_post_norm); cudaFree(d_fnorm);
        cudaFree(d_lm_tile); cudaFree(d_tile_logits);
        cudaFree(d_x); cudaFree(d_xn); cudaFree(d_qkv); cudaFree(d_qrot); cudaFree(d_krot);
        cudaFree(d_v); cudaFree(d_attn_out); cudaFree(d_o_out); cudaFree(d_gu); cudaFree(d_dn_in); cudaFree(d_dn_out);
        cudaFree(d_eval_h);
        cudaFree(d_b1v); cudaFree(d_b2v); cudaFree(d_b1i); cudaFree(d_b2i);
        cudaFree(d_ty1); cudaFree(d_tz1); cudaFree(d_mr);
        if (d_delta_bf16) cudaFree(d_delta_bf16);
        if (d_x_mask) cudaFree(d_x_mask);
        if (d_col_l2) cudaFree(d_col_l2);
        if (cublas) cublasDestroy(cublas);
    }

    void gemm_bf16(int M, int N, int K, const __nv_bfloat16* X, const __nv_bfloat16* W, __nv_bfloat16* Y, float beta = 0.0f) {
        float alpha = 1.0f;
        CUBLAS_CHECK(cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            N, M, K,
            &alpha,
            W, CUDA_R_16BF, K,
            X, CUDA_R_16BF, K,
            &beta,
            Y, CUDA_R_16BF, N,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT
        ));
    }

    void gemm_bf16_to_f32(int M, int N, int K, const __nv_bfloat16* X, const __nv_bfloat16* W, float* Y) {
        float alpha = 1.0f, beta = 0.0f;
        CUBLAS_CHECK(cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            N, M, K,
            &alpha,
            W, CUDA_R_16BF, K,
            X, CUDA_R_16BF, K,
            &beta,
            Y, CUDA_R_32F, N,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT
        ));
    }

    // Load 1 layer weights into d_w_* (either exact BF16, or nearest_pin_v1 W_hole)
    void load_layer_weights(int lyr, bool use_pin1) {
        const std::string pfx = "model.layers." + std::to_string(lyr) + ".";
        CUDA_CHECK(cudaMemcpy(d_in_norm,   bf16_shards.req_bf16(pfx + "input_layernorm.weight"),          static_cast<size_t>(cfg.H) * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_post_norm, bf16_shards.req_bf16(pfx + "post_attention_layernorm.weight"), static_cast<size_t>(cfg.H) * 2, cudaMemcpyHostToDevice));

        const char* suffixes[4] = {"self_attn.qkv_proj.weight", "self_attn.o_proj.weight", "mlp.gate_up_proj.weight", "mlp.down_proj.weight"};
        int Ns[4] = {cfg.QKV, cfg.H, 2 * cfg.INTER, cfg.H};
        int Ks[4] = {cfg.H, cfg.H, cfg.H, cfg.INTER};
        __nv_bfloat16* dsts[4] = {d_w_qkv, d_w_o, d_w_gu, d_w_dn};

        if (!use_pin1) {
            for (int c = 0; c < 4; ++c) {
                size_t bytes = static_cast<size_t>(Ns[c]) * Ks[c] * 2;
                CUDA_CHECK(cudaMemcpy(dsts[c], bf16_shards.req_bf16(pfx + suffixes[c]), bytes, cudaMemcpyHostToDevice));
            }
        } else {
            // Reuse d_w_gu temporarily as staging for packed u8/absmax? Better allocate small host->device or use d_delta_bf16 as staging!
            for (int c = 0; c < 4; ++c) {
                std::string wk = pfx + suffixes[c];
                size_t u8_b = static_cast<size_t>(Ns[c]) * Ks[c] / 2;
                size_t am_b = (static_cast<size_t>(Ns[c]) * Ks[c] / 64) * sizeof(float);
                uint8_t* d_u8 = reinterpret_cast<uint8_t*>(d_delta_bf16);
                float* d_am = reinterpret_cast<float*>(d_u8 + ((u8_b + 63) & ~size_t(63)));
                CUDA_CHECK(cudaMemcpy(d_u8, pin1_shards->req_u8(wk), u8_b, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_am, pin1_shards->req_f32(wk + ".absmax"), am_b, cudaMemcpyHostToDevice));
                int64_t nk = static_cast<int64_t>(Ns[c]) * Ks[c];
                k_dequant_pin1_to_bf16<<<static_cast<int>((nk + 255) / 256), 256>>>(d_u8, d_am, dsts[c], Ns[c], Ks[c]);
            }
            CUDA_CHECK(cudaGetLastError());
        }
    }

    // Apply selective top-k RI-006 correction onto Y = X @ W_hole^T
    void apply_ri006_corr(int lyr, int cls_id, int M, int N, int K, int k_keep, const __nv_bfloat16* X, __nv_bfloat16* Y) {
        if (k_keep <= 0 || !pin2_shards) return;
        const char* suffixes[4] = {"self_attn.qkv_proj.weight", "self_attn.o_proj.weight", "mlp.gate_up_proj.weight", "mlp.down_proj.weight"};
        std::string wk = "model.layers." + std::to_string(lyr) + "." + suffixes[cls_id];

        size_t u8_b = static_cast<size_t>(K) * (N / 2);
        size_t sr_b = static_cast<size_t>(N) * sizeof(float);
        // Safe: use d_lm_tile (160 MiB) as temporary u8 + s_row scratch since lm_head tiles aren't active during layers!
        uint8_t* d_km = reinterpret_cast<uint8_t*>(d_lm_tile);
        float* d_sr = reinterpret_cast<float*>(d_km + ((u8_b + 63) & ~size_t(63)));
        CUDA_CHECK(cudaMemcpy(d_km, pin2_shards->req_u8(wk + ".ri006_kmajor"), u8_b, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sr, pin2_shards->req_f32(wk + ".ri006_s_row"), sr_b, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_col_l2, pin2_shards->req_f32(wk + ".ri006_col_l2"), static_cast<size_t>(K) * sizeof(float), cudaMemcpyHostToDevice));

        int64_t nk = static_cast<int64_t>(N) * K;
        k_add_ri006_to_wh_bf16<<<static_cast<int>((nk + 255) / 256), 256>>>(nullptr, nullptr, d_km, d_sr, d_delta_bf16, N, K);
        k_select_topk_mask_row<<<M, 256>>>(X, d_col_l2, d_x_mask, M, K, k_keep);
        gemm_bf16(M, N, K, d_x_mask, d_delta_bf16, Y, 1.0f);
    }

    // Batch forward over 12 sequences of length 95 (eval positions 63..94 -> 12*32 = 384 positions)
    RollResult forward_batch_12x95(
        const std::vector<std::vector<int>>& seqs, // [12][95]
        bool use_pin1,
        const int* k_keep_160, // nullptr unless applying RI-006
        const int* target_y1_384 = nullptr
    ) {
        const int B = 12;
        const int S = 95;
        const int BS = B * S; // 1140

        h_emb_gather.resize(static_cast<size_t>(BS) * cfg.H);
        for (int b = 0; b < B; ++b) {
            for (int t = 0; t < S; ++t) {
                int tok = seqs[b][t];
                std::memcpy(
                    h_emb_gather.data() + static_cast<size_t>(b * S + t) * cfg.H,
                    h_embed_tokens + static_cast<size_t>(tok) * cfg.H,
                    static_cast<size_t>(cfg.H) * 2
                );
            }
        }
        CUDA_CHECK(cudaMemcpy(d_x, h_emb_gather.data(), static_cast<size_t>(BS) * cfg.H * 2, cudaMemcpyHostToDevice));

        for (int l = 0; l < cfg.LAYERS; ++l) {
            load_layer_weights(l, use_pin1);

            k_rms_norm_fwd<<<BS, 256>>>(d_x, d_in_norm, d_xn, nullptr, cfg.H, cfg.EPS);
            gemm_bf16(BS, cfg.QKV, cfg.H, d_xn, d_w_qkv, d_qkv);
            if (k_keep_160) apply_ri006_corr(l, 0, BS, cfg.QKV, cfg.H, k_keep_160[l * 4 + 0], d_xn, d_qkv);

            dim3 g_rope(cfg.NQ + 2 * cfg.NKV, BS);
            k_rope_split_qkv_fwd<<<g_rope, cfg.HD>>>(d_qkv, d_qrot, d_krot, d_v, S, B, cfg.NQ, cfg.NKV, cfg.HD, cfg.ROT, cfg.ROPE_THETA);

            dim3 g_attn(S, cfg.NQ, B);
            k_causal_gqa_fwd<<<g_attn, cfg.HD, S * sizeof(float)>>>(d_qrot, d_krot, d_v, d_attn_out, nullptr, S, cfg.NQ, cfg.NKV, cfg.HD);

            gemm_bf16(BS, cfg.H, cfg.H, d_attn_out, d_w_o, d_o_out);
            if (k_keep_160) apply_ri006_corr(l, 1, BS, cfg.H, cfg.H, k_keep_160[l * 4 + 1], d_attn_out, d_o_out);
            k_add_bf16<<<cdiv(BS * cfg.H, 256), 256>>>(d_x, d_o_out, d_x, static_cast<int64_t>(BS) * cfg.H);

            k_rms_norm_fwd<<<BS, 256>>>(d_x, d_post_norm, d_xn, nullptr, cfg.H, cfg.EPS);
            gemm_bf16(BS, 2 * cfg.INTER, cfg.H, d_xn, d_w_gu, d_gu);
            if (k_keep_160) apply_ri006_corr(l, 2, BS, 2 * cfg.INTER, cfg.H, k_keep_160[l * 4 + 2], d_xn, d_gu);

            dim3 g_sw(cdiv(cfg.INTER, 256), BS);
            k_swiglu_fwd<<<g_sw, 256>>>(d_gu, d_dn_in, cfg.INTER);

            gemm_bf16(BS, cfg.H, cfg.INTER, d_dn_in, d_w_dn, d_dn_out);
            if (k_keep_160) apply_ri006_corr(l, 3, BS, cfg.H, cfg.INTER, k_keep_160[l * 4 + 3], d_dn_in, d_dn_out);
            k_add_bf16<<<cdiv(BS * cfg.H, 256), 256>>>(d_x, d_dn_out, d_x, static_cast<int64_t>(BS) * cfg.H);
        }

        // Gather eval positions t = 63..94 -> [12 * 32 = 384, H]
        for (int b = 0; b < B; ++b) {
            CUDA_CHECK(cudaMemcpy(
                d_eval_h + static_cast<size_t>(b * 32) * cfg.H,
                d_x + static_cast<size_t>(b * S + 63) * cfg.H,
                static_cast<size_t>(32) * cfg.H * 2,
                cudaMemcpyDeviceToDevice
            ));
        }
        k_rms_norm_fwd<<<MAX_EVAL, 256>>>(d_eval_h, d_fnorm, d_eval_h, nullptr, cfg.H, cfg.EPS);

        std::vector<float> init_neg(MAX_EVAL, -1e30f);
        std::vector<int> init_idx(MAX_EVAL, -1);
        CUDA_CHECK(cudaMemcpy(d_b1v, init_neg.data(), MAX_EVAL * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_b2v, init_neg.data(), MAX_EVAL * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_b1i, init_idx.data(), MAX_EVAL * sizeof(int),   cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_b2i, init_idx.data(), MAX_EVAL * sizeof(int),   cudaMemcpyHostToDevice));
        if (target_y1_384) {
            CUDA_CHECK(cudaMemcpy(d_ty1, target_y1_384, MAX_EVAL * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_mr, init_neg.data(), MAX_EVAL * sizeof(float), cudaMemcpyHostToDevice));
        }

        for (int v0 = 0; v0 < cfg.V; v0 += cfg.V_CHUNK) {
            int vlen = std::min(cfg.V_CHUNK, cfg.V - v0);
            CUDA_CHECK(cudaMemcpy(
                d_lm_tile,
                h_lm_head + static_cast<size_t>(v0) * cfg.H,
                static_cast<size_t>(vlen) * cfg.H * 2,
                cudaMemcpyHostToDevice
            ));
            gemm_bf16_to_f32(MAX_EVAL, vlen, cfg.H, d_eval_h, d_lm_tile, d_tile_logits);
            k_update_top2_tile<<<MAX_EVAL, 256>>>(
                d_tile_logits, v0, vlen,
                d_b1v, d_b1i, d_b2v, d_b2i,
                target_y1_384 ? d_ty1 : nullptr,
                target_y1_384 ? d_tz1 : nullptr,
                target_y1_384 ? d_mr  : nullptr
            );
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> b1v(MAX_EVAL), b2v(MAX_EVAL), tz1(MAX_EVAL), mr(MAX_EVAL);
        std::vector<int> b1i(MAX_EVAL), b2i(MAX_EVAL);
        CUDA_CHECK(cudaMemcpy(b1v.data(), d_b1v, MAX_EVAL * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(b2v.data(), d_b2v, MAX_EVAL * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(b1i.data(), d_b1i, MAX_EVAL * sizeof(int),   cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(b2i.data(), d_b2i, MAX_EVAL * sizeof(int),   cudaMemcpyDeviceToHost));
        if (target_y1_384) {
            CUDA_CHECK(cudaMemcpy(tz1.data(), d_tz1, MAX_EVAL * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(mr.data(),  d_mr,  MAX_EVAL * sizeof(float), cudaMemcpyDeviceToHost));
        }

        RollResult rr;
        rr.top1 = std::move(b1i);
        rr.top2 = std::move(b2i);
        rr.m100.resize(MAX_EVAL);
        if (target_y1_384) rr.fold_hr.resize(MAX_EVAL);
        for (int i = 0; i < MAX_EVAL; ++i) {
            rr.m100[i] = static_cast<int>((b1v[i] - b2v[i]) * 100.0f);
            if (target_y1_384) rr.fold_hr[i] = tz1[i] - mr[i];
        }
        return rr;
    }
};

// -------------------- Exact Streaming BF16 Backward Pass --------------------

struct LayerCheckpoint {
    std::vector<uint16_t> x_in;       // [S, H]
    std::vector<uint16_t> xn1;        // [S, H]
    std::vector<float>    inv_rms1;   // [S]
    std::vector<uint16_t> q_rot;      // [S, NQ * HD]
    std::vector<uint16_t> k_rot;      // [S, NKV * HD]
    std::vector<uint16_t> v;          // [S, NKV * HD]
    std::vector<float>    probs;      // [NQ, S, S]
    std::vector<uint16_t> attn_out;   // [S, H]
    std::vector<uint16_t> x_mid;      // [S, H]
    std::vector<uint16_t> xn2;        // [S, H]
    std::vector<float>    inv_rms2;   // [S]
    std::vector<uint16_t> gate_up;    // [S, 2*INTER]
    std::vector<uint16_t> down_in;    // [S, INTER]
};

struct BwdScratch {
    float *d_dx = nullptr, *d_dx_res = nullptr, *d_dyn = nullptr, *d_dqkv = nullptr;
    float *d_dq = nullptr, *d_dk = nullptr, *d_dv = nullptr, *d_dscore = nullptr, *d_probs = nullptr;
    float *d_dattn = nullptr, *d_dgu = nullptr, *d_ddn_in = nullptr, *d_inv_rms = nullptr, *d_wf32 = nullptr;

    explicit BwdScratch(const Phi4Config& cfg) {
        CUDA_CHECK(cudaMalloc(&d_dx,      static_cast<size_t>(cfg.max_pos) * cfg.H * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_dx_res,  static_cast<size_t>(cfg.max_pos) * cfg.H * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_dyn,     static_cast<size_t>(cfg.max_pos) * cfg.H * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_dqkv,    static_cast<size_t>(cfg.max_pos) * cfg.QKV * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_dq,      static_cast<size_t>(cfg.max_pos) * cfg.NQ * cfg.HD * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_dk,      static_cast<size_t>(cfg.max_pos) * cfg.NKV * cfg.HD * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_dv,      static_cast<size_t>(cfg.max_pos) * cfg.NKV * cfg.HD * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_dscore,  static_cast<size_t>(cfg.NQ) * cfg.max_pos * cfg.max_pos * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_probs,   static_cast<size_t>(cfg.NQ) * cfg.max_pos * cfg.max_pos * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_dattn,   static_cast<size_t>(cfg.max_pos) * cfg.H * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_dgu,     static_cast<size_t>(cfg.max_pos) * 2 * cfg.INTER * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ddn_in,  static_cast<size_t>(cfg.max_pos) * cfg.INTER * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_inv_rms, static_cast<size_t>(cfg.max_pos) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_wf32,    static_cast<size_t>(2 * cfg.INTER) * cfg.H * sizeof(float)));
    }

    ~BwdScratch() {
        cudaFree(d_dx); cudaFree(d_dx_res); cudaFree(d_dyn); cudaFree(d_dqkv);
        cudaFree(d_dq); cudaFree(d_dk); cudaFree(d_dv); cudaFree(d_dscore); cudaFree(d_probs);
        cudaFree(d_dattn); cudaFree(d_dgu); cudaFree(d_ddn_in); cudaFree(d_inv_rms); cudaFree(d_wf32);
    }
};

static void run_exact_backward_for_binding_pos(
    StreamingPhi4Engine& eng,
    BwdScratch& bwd,
    const std::vector<int>& seq_prefix, // length S <= 95
    int y1,
    int y2,
    int b_idx,
    int B_bind,
    std::vector<std::vector<float>>& X_bind, // [160][B_bind * K_j]
    std::vector<std::vector<float>>& G_bind  // [160][B_bind * N_j]
) {
    const auto& cfg = eng.cfg;
    const int S = static_cast<int>(seq_prefix.size());
    std::vector<LayerCheckpoint> ckpts(static_cast<size_t>(cfg.LAYERS));
    float *d_dx = bwd.d_dx, *d_dx_res = bwd.d_dx_res, *d_dyn = bwd.d_dyn, *d_dqkv = bwd.d_dqkv;
    float *d_dq = bwd.d_dq, *d_dk = bwd.d_dk, *d_dv = bwd.d_dv, *d_dscore = bwd.d_dscore, *d_probs = bwd.d_probs;
    float *d_dattn = bwd.d_dattn, *d_dgu = bwd.d_dgu, *d_ddn_in = bwd.d_ddn_in, *d_inv_rms = bwd.d_inv_rms, *d_wf32 = bwd.d_wf32;

    // Gather embeddings [S, H]
    eng.h_emb_gather.resize(static_cast<size_t>(S) * cfg.H);
    for (int t = 0; t < S; ++t) {
        std::memcpy(
            eng.h_emb_gather.data() + static_cast<size_t>(t) * cfg.H,
            eng.h_embed_tokens + static_cast<size_t>(seq_prefix[t]) * cfg.H,
            static_cast<size_t>(cfg.H) * 2
        );
    }
    CUDA_CHECK(cudaMemcpy(eng.d_x, eng.h_emb_gather.data(), static_cast<size_t>(S) * cfg.H * 2, cudaMemcpyHostToDevice));

    auto save_bf16 = [](std::vector<uint16_t>& host_v, const __nv_bfloat16* dev_p, size_t elems) {
        host_v.resize(elems);
        CUDA_CHECK(cudaMemcpy(host_v.data(), dev_p, elems * 2, cudaMemcpyDeviceToHost));
    };

    // Forward pass saving checkpoints per layer
    for (int l = 0; l < cfg.LAYERS; ++l) {
        auto& ck = ckpts[static_cast<size_t>(l)];
        eng.load_layer_weights(l, false);

        save_bf16(ck.x_in, eng.d_x, static_cast<size_t>(S) * cfg.H);
        k_rms_norm_fwd<<<S, 256>>>(eng.d_x, eng.d_in_norm, eng.d_xn, d_inv_rms, cfg.H, cfg.EPS);
        save_bf16(ck.xn1, eng.d_xn, static_cast<size_t>(S) * cfg.H);
        ck.inv_rms1.resize(S);
        CUDA_CHECK(cudaMemcpy(ck.inv_rms1.data(), d_inv_rms, S * sizeof(float), cudaMemcpyDeviceToHost));

        eng.gemm_bf16(S, cfg.QKV, cfg.H, eng.d_xn, eng.d_w_qkv, eng.d_qkv);
        dim3 g_rope(cfg.NQ + 2 * cfg.NKV, S);
        k_rope_split_qkv_fwd<<<g_rope, cfg.HD>>>(eng.d_qkv, eng.d_qrot, eng.d_krot, eng.d_v, S, 1, cfg.NQ, cfg.NKV, cfg.HD, cfg.ROT, cfg.ROPE_THETA);
        save_bf16(ck.q_rot, eng.d_qrot, static_cast<size_t>(S) * cfg.NQ * cfg.HD);
        save_bf16(ck.k_rot, eng.d_krot, static_cast<size_t>(S) * cfg.NKV * cfg.HD);
        save_bf16(ck.v,     eng.d_v,    static_cast<size_t>(S) * cfg.NKV * cfg.HD);

        dim3 g_attn(S, cfg.NQ, 1);
        k_causal_gqa_fwd<<<g_attn, cfg.HD, S * sizeof(float)>>>(eng.d_qrot, eng.d_krot, eng.d_v, eng.d_attn_out, d_probs, S, cfg.NQ, cfg.NKV, cfg.HD);
        ck.probs.resize(static_cast<size_t>(cfg.NQ) * S * S);
        CUDA_CHECK(cudaMemcpy(ck.probs.data(), d_probs, ck.probs.size() * sizeof(float), cudaMemcpyDeviceToHost));
        save_bf16(ck.attn_out, eng.d_attn_out, static_cast<size_t>(S) * cfg.H);

        eng.gemm_bf16(S, cfg.H, cfg.H, eng.d_attn_out, eng.d_w_o, eng.d_o_out);
        k_add_bf16<<<cdiv(S * cfg.H, 256), 256>>>(eng.d_x, eng.d_o_out, eng.d_x, static_cast<int64_t>(S) * cfg.H);

        save_bf16(ck.x_mid, eng.d_x, static_cast<size_t>(S) * cfg.H);
        k_rms_norm_fwd<<<S, 256>>>(eng.d_x, eng.d_post_norm, eng.d_xn, d_inv_rms, cfg.H, cfg.EPS);
        save_bf16(ck.xn2, eng.d_xn, static_cast<size_t>(S) * cfg.H);
        ck.inv_rms2.resize(S);
        CUDA_CHECK(cudaMemcpy(ck.inv_rms2.data(), d_inv_rms, S * sizeof(float), cudaMemcpyDeviceToHost));

        eng.gemm_bf16(S, 2 * cfg.INTER, cfg.H, eng.d_xn, eng.d_w_gu, eng.d_gu);
        save_bf16(ck.gate_up, eng.d_gu, static_cast<size_t>(S) * 2 * cfg.INTER);

        dim3 g_sw(cdiv(cfg.INTER, 256), S);
        k_swiglu_fwd<<<g_sw, 256>>>(eng.d_gu, eng.d_dn_in, cfg.INTER);
        save_bf16(ck.down_in, eng.d_dn_in, static_cast<size_t>(S) * cfg.INTER);

        eng.gemm_bf16(S, cfg.H, cfg.INTER, eng.d_dn_in, eng.d_w_dn, eng.d_dn_out);
        k_add_bf16<<<cdiv(S * cfg.H, 256), 256>>>(eng.d_x, eng.d_dn_out, eng.d_x, static_cast<int64_t>(S) * cfg.H);
    }

    // Final norm forward at last token (to get inv_rms_final and x_final_pre)
    // Copy d_x[S-1] -> eng.d_xn, run k_rms_norm_fwd on row 0
    k_rms_norm_fwd<<<S, 256>>>(eng.d_x, eng.d_fnorm, eng.d_xn, d_inv_rms, cfg.H, cfg.EPS);

    // Terminal gradient d_h_last = lm_head[y1] - lm_head[y2] at t = S-1, zero elsewhere
    std::vector<float> h_d_final(static_cast<size_t>(S) * cfg.H, 0.0f);
    const uint16_t* row1 = eng.h_lm_head + static_cast<size_t>(y1) * cfg.H;
    const uint16_t* row2 = eng.h_lm_head + static_cast<size_t>(y2) * cfg.H;
    for (int d = 0; d < cfg.H; ++d) {
        uint32_t u1 = static_cast<uint32_t>(row1[d]) << 16;
        uint32_t u2 = static_cast<uint32_t>(row2[d]) << 16;
        float f1, f2;
        std::memcpy(&f1, &u1, 4);
        std::memcpy(&f2, &u2, 4);
        h_d_final[static_cast<size_t>(S - 1) * cfg.H + d] = f1 - f2;
    }
    CUDA_CHECK(cudaMemcpy(d_dyn, h_d_final.data(), h_d_final.size() * sizeof(float), cudaMemcpyHostToDevice));
    k_rms_norm_bwd<<<S, 256>>>(eng.d_x, eng.d_fnorm, d_inv_rms, d_dyn, d_dx, cfg.H);

    auto record_xg = [&](int lin_id, const std::vector<uint16_t>& x_host, int K, const float* d_grad_y, int N) {
        // Record x[S-1] and g[S-1]
        float* x_dst = X_bind[static_cast<size_t>(lin_id)].data() + static_cast<size_t>(b_idx) * K;
        const uint16_t* xr = x_host.data() + static_cast<size_t>(S - 1) * K;
        for (int c = 0; c < K; ++c) {
            uint32_t u = static_cast<uint32_t>(xr[c]) << 16;
            std::memcpy(&x_dst[c], &u, 4);
        }
        float* g_dst = G_bind[static_cast<size_t>(lin_id)].data() + static_cast<size_t>(b_idx) * N;
        CUDA_CHECK(cudaMemcpy(g_dst, d_grad_y + static_cast<size_t>(S - 1) * N, static_cast<size_t>(N) * sizeof(float), cudaMemcpyDeviceToHost));
    };

    auto bwd_linear = [&](const __nv_bfloat16* d_w_bf16, int N, int K, const float* d_dy, float* d_dx_out) {
        int64_t nk = static_cast<int64_t>(N) * K;
        k_bf16_to_f32<<<static_cast<int>((nk + 255) / 256), 256>>>(d_w_bf16, d_wf32, nk);
        float alpha = 1.0f, beta = 0.0f;
        // dX[S, K] = dY[S, N] @ W[N, K]  => col-major: dX_cm[K, S] = W_cm[K, N] @ dY_cm[N, S]
        CUBLAS_CHECK(cublasSgemm(cublasHandle_t(eng.cublas), CUBLAS_OP_N, CUBLAS_OP_N, K, S, N, &alpha, d_wf32, K, d_dy, N, &beta, d_dx_out, K));
    };

    // Reverse sweep layers 39 -> 0
    for (int l = cfg.LAYERS - 1; l >= 0; --l) {
        const auto& ck = ckpts[static_cast<size_t>(l)];
        eng.load_layer_weights(l, false);

        // Save d_dx (gradient wrt x_out) for residual
        CUDA_CHECK(cudaMemcpy(d_dx_res, d_dx, static_cast<size_t>(S) * cfg.H * sizeof(float), cudaMemcpyDeviceToDevice));

        // 1. down_proj backward: linear l*4 + 3 (K=INTER, N=H)
        record_xg(l * 4 + 3, ck.down_in, cfg.INTER, d_dx, cfg.H);
        bwd_linear(eng.d_w_dn, cfg.H, cfg.INTER, d_dx, d_ddn_in);

        // 2. SwiGLU backward
        CUDA_CHECK(cudaMemcpy(eng.d_gu, ck.gate_up.data(), ck.gate_up.size() * 2, cudaMemcpyHostToDevice));
        dim3 g_sw(cdiv(cfg.INTER, 256), S);
        k_swiglu_bwd<<<g_sw, 256>>>(eng.d_gu, d_ddn_in, d_dgu, cfg.INTER);

        // 3. gate_up_proj backward: linear l*4 + 2 (K=H, N=2*INTER)
        record_xg(l * 4 + 2, ck.xn2, cfg.H, d_dgu, 2 * cfg.INTER);
        bwd_linear(eng.d_w_gu, 2 * cfg.INTER, cfg.H, d_dgu, d_dyn);

        // 4. post_attention_layernorm backward + residual add -> d_dx (wrt x_mid)
        CUDA_CHECK(cudaMemcpy(eng.d_x, ck.x_mid.data(), ck.x_mid.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_inv_rms, ck.inv_rms2.data(), S * sizeof(float), cudaMemcpyHostToDevice));
        k_rms_norm_bwd<<<S, 256>>>(eng.d_x, eng.d_post_norm, d_inv_rms, d_dyn, d_dx, cfg.H);
        k_add_f32<<<cdiv(S * cfg.H, 256), 256>>>(d_dx, d_dx_res, d_dx, static_cast<int64_t>(S) * cfg.H);

        // Save d_dx (wrt x_mid) for attention residual
        CUDA_CHECK(cudaMemcpy(d_dx_res, d_dx, static_cast<size_t>(S) * cfg.H * sizeof(float), cudaMemcpyDeviceToDevice));

        // 5. o_proj backward: linear l*4 + 1 (K=H, N=H)
        record_xg(l * 4 + 1, ck.attn_out, cfg.H, d_dx, cfg.H);
        bwd_linear(eng.d_w_o, cfg.H, cfg.H, d_dx, d_dattn);

        // 6. Causal GQA backward
        CUDA_CHECK(cudaMemcpy(eng.d_qrot, ck.q_rot.data(), ck.q_rot.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(eng.d_krot, ck.k_rot.data(), ck.k_rot.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(eng.d_v,    ck.v.data(),     ck.v.size() * 2,     cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_probs,    ck.probs.data(), ck.probs.size() * sizeof(float), cudaMemcpyHostToDevice));

        dim3 g_qd(S, cfg.NQ);
        k_causal_gqa_bwd_qd<<<g_qd, cfg.HD, S * sizeof(float)>>>(eng.d_krot, eng.d_v, d_probs, d_dattn, d_dscore, d_dq, S, cfg.NQ, cfg.NKV, cfg.HD);
        dim3 g_kv(S, cfg.NKV);
        k_causal_gqa_bwd_kv<<<g_kv, cfg.HD>>>(eng.d_qrot, d_probs, d_dattn, d_dscore, d_dk, d_dv, S, cfg.NQ, cfg.NKV, cfg.HD);

        // 7. RoPE inverse + merge into d_qkv
        dim3 g_rm(cfg.NQ + 2 * cfg.NKV, S);
        k_rope_merge_qkv_bwd<<<g_rm, cfg.HD>>>(d_dq, d_dk, d_dv, d_dqkv, S, cfg.NQ, cfg.NKV, cfg.HD, cfg.ROT, cfg.ROPE_THETA);

        // 8. qkv_proj backward: linear l*4 + 0 (K=H, N=QKV)
        record_xg(l * 4 + 0, ck.xn1, cfg.H, d_dqkv, cfg.QKV);
        bwd_linear(eng.d_w_qkv, cfg.QKV, cfg.H, d_dqkv, d_dyn);

        // 9. input_layernorm backward + residual add -> d_dx (wrt x_in)
        CUDA_CHECK(cudaMemcpy(eng.d_x, ck.x_in.data(), ck.x_in.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_inv_rms, ck.inv_rms1.data(), S * sizeof(float), cudaMemcpyHostToDevice));
        k_rms_norm_bwd<<<S, 256>>>(eng.d_x, eng.d_in_norm, d_inv_rms, d_dyn, d_dx, cfg.H);
        k_add_f32<<<cdiv(S * cfg.H, 256), 256>>>(d_dx, d_dx_res, d_dx, static_cast<int64_t>(S) * cfg.H);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
}

// -------------------- Helpers: Logging, KKT, Self-Test --------------------

static void write_teacher_log(
    const std::string& out_path,
    const std::string& tag,
    const RollResult& rr
) {
    std::ofstream ofs(out_path);
    if (!ofs) {
        std::fprintf(stderr, "ERROR: cannot write %s\n", out_path.c_str());
        std::exit(14);
    }
    ofs << "TEACHER cuda_bf16_streaming_sm75 arch phi4_14b source " << tag << "\n";
    for (int p = 0; p < 12; ++p) {
        ofs << "MOJO_MARGIN prompt " << p << " m100";
        for (int s = 0; s < 32; ++s) ofs << " " << rr.m100[p * 32 + s];
        ofs << "\n";
    }
    for (int p = 0; p < 12; ++p) {
        ofs << "MOJO_ROLL prompt " << p << " tokens";
        for (int s = 0; s < 32; ++s) ofs << " " << rr.top1[p * 32 + s];
        ofs << "\n";
    }
}

static double binom_tail_cdf(int n, int k, double p) {
    if (p <= 0.0) return 1.0;
    if (p >= 1.0) return (k >= n) ? 1.0 : 0.0;
    double log_1mp = std::log1p(-p);
    double log_p = std::log(p);
    double sum = 0.0;
    double log_binom = 0.0;
    for (int i = 0; i <= k; ++i) {
        if (i > 0) log_binom += std::log(static_cast<double>(n - i + 1)) - std::log(static_cast<double>(i));
        double term = std::exp(log_binom + i * log_p + (n - i) * log_1mp);
        sum += term;
    }
    return sum;
}

static double ucb95_binomial(int n, int k) {
    if (n <= 0 || k >= n) return 1.0;
    double lo = 0.0, hi = 1.0;
    for (int it = 0; it < 52; ++it) {
        double mid = 0.5 * (lo + hi);
        if (binom_tail_cdf(n, k, mid) > 0.05) lo = mid;
        else hi = mid;
    }
    return hi;
}

static int run_self_test() {
    // Verify CUDA RMSNorm + RoPE + SwiGLU + Causal GQA backward against central finite differences on realistic HD=128 block (H=128, INTER=256, NQ=2, NKV=1, HD=128, ROT=128, S=5)
    CUDA_CHECK(cudaMemcpyToSymbol(d_GLINT_PARENT, GLINT_PARENT, sizeof(GLINT_PARENT)));
    const int S = 5, H = 128, INTER = 256, NQ = 2, NKV = 1, HD = 128, ROT = 128;
    const int QKV = (NQ + 2 * NKV) * HD;
    const float eps = 1e-5f;
    const double theta = 250000.0;

    auto fill_rand = [](std::vector<float>& v, uint32_t seed, float scale) {
        uint32_t s = seed;
        for (auto& x : v) {
            s = s * 1664525u + 1013904223u;
            x = (static_cast<float>((s >> 8) & 0xFFFFu) / 32768.0f - 1.0f) * scale;
        }
    };

    std::vector<float> h_x(S * H), h_w1(H), h_w2(H), h_wqkv(QKV * H), h_wo(H * H), h_wgu(2 * INTER * H), h_wdn(H * INTER), h_dir(H);
    fill_rand(h_x, 11, 0.5f);
    fill_rand(h_w1, 22, 1.0f);
    fill_rand(h_w2, 33, 1.0f);
    fill_rand(h_wqkv, 44, 0.05f);
    fill_rand(h_wo, 55, 0.05f);
    fill_rand(h_wgu, 66, 0.05f);
    fill_rand(h_wdn, 77, 0.05f);
    fill_rand(h_dir, 88, 1.0f);

    cublasHandle_t h;
    CUBLAS_CHECK(cublasCreate(&h));

    // Allocate device F32 and BF16 buffers to test backward kernels
    __nv_bfloat16 *dx_b, *dw1, *dw2, *dxn, *dqkv_b, *dq_b, *dk_b, *dv_b, *da_b, *dgu_b, *ddni_b;
    float *dw_qkv, *dw_o, *dw_gu, *dw_dn, *dinv1, *dinv2, *dprobs;
    float *dx_f, *ddx, *ddres, *ddyn, *ddqkv, *ddq, *ddk, *ddv, *ddscore, *dda, *ddgu, *dddni;
    CUDA_CHECK(cudaMalloc(&dx_b, S * H * 2));
    CUDA_CHECK(cudaMalloc(&dw1, H * 2)); CUDA_CHECK(cudaMalloc(&dw2, H * 2));
    CUDA_CHECK(cudaMalloc(&dxn, S * H * 2));
    CUDA_CHECK(cudaMalloc(&dqkv_b, S * QKV * 2));
    CUDA_CHECK(cudaMalloc(&dq_b, S * NQ * HD * 2));
    CUDA_CHECK(cudaMalloc(&dk_b, S * NKV * HD * 2));
    CUDA_CHECK(cudaMalloc(&dv_b, S * NKV * HD * 2));
    CUDA_CHECK(cudaMalloc(&da_b, S * H * 2));
    CUDA_CHECK(cudaMalloc(&dgu_b, S * 2 * INTER * 2));
    CUDA_CHECK(cudaMalloc(&ddni_b, S * INTER * 2));

    CUDA_CHECK(cudaMalloc(&dw_qkv, QKV * H * 4));
    CUDA_CHECK(cudaMalloc(&dw_o, H * H * 4));
    CUDA_CHECK(cudaMalloc(&dw_gu, 2 * INTER * H * 4));
    CUDA_CHECK(cudaMalloc(&dw_dn, H * INTER * 4));
    CUDA_CHECK(cudaMalloc(&dinv1, S * 4)); CUDA_CHECK(cudaMalloc(&dinv2, S * 4));
    CUDA_CHECK(cudaMalloc(&dprobs, NQ * S * S * 4));

    CUDA_CHECK(cudaMalloc(&dx_f, S * H * 4));
    CUDA_CHECK(cudaMalloc(&ddx, S * H * 4));
    CUDA_CHECK(cudaMalloc(&ddres, S * H * 4));
    CUDA_CHECK(cudaMalloc(&ddyn, S * H * 4));
    CUDA_CHECK(cudaMalloc(&ddqkv, S * QKV * 4));
    CUDA_CHECK(cudaMalloc(&ddq, S * NQ * HD * 4));
    CUDA_CHECK(cudaMalloc(&ddk, S * NKV * HD * 4));
    CUDA_CHECK(cudaMalloc(&ddv, S * NKV * HD * 4));
    CUDA_CHECK(cudaMalloc(&ddscore, NQ * S * S * 4));
    CUDA_CHECK(cudaMalloc(&dda, S * H * 4));
    CUDA_CHECK(cudaMalloc(&ddgu, S * 2 * INTER * 4));
    CUDA_CHECK(cudaMalloc(&dddni, S * INTER * 4));

    auto to_bf16_dev = [&](const std::vector<float>& src, __nv_bfloat16* dst) {
        CUDA_CHECK(cudaMemcpy(dx_f, src.data(), src.size() * 4, cudaMemcpyHostToDevice));
        k_f32_to_bf16<<<cdiv(static_cast<int>(src.size()), 256), 256>>>(dx_f, dst, src.size());
    };
    // Keep weights F32 for clean FD test (note BF16 kernels read BF16 activations, so use float->bf16->float input to match quantization)
    to_bf16_dev(h_w1, dw1); to_bf16_dev(h_w2, dw2);
    CUDA_CHECK(cudaMemcpy(dw_qkv, h_wqkv.data(), h_wqkv.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dw_o,   h_wo.data(),   h_wo.size() * 4,   cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dw_gu,  h_wgu.data(),  h_wgu.size() * 4,  cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dw_dn,  h_wdn.data(),  h_wdn.size() * 4,  cudaMemcpyHostToDevice));

    // Helper F32-cast-through-BF16 forward returning dot(x_out[S-1], h_dir)
    float *d_tmp1, *d_tmp2, *d_tmp3;
    CUDA_CHECK(cudaMalloc(&d_tmp1, S * 2 * INTER * 4));
    CUDA_CHECK(cudaMalloc(&d_tmp2, S * 2 * INTER * 4));
    CUDA_CHECK(cudaMalloc(&d_tmp3, S * H * 4));

    auto eval_block = [&](const std::vector<float>& x_in, bool save_for_bwd) -> float {
        CUDA_CHECK(cudaMemcpy(dx_f, x_in.data(), x_in.size() * 4, cudaMemcpyHostToDevice));
        k_f32_to_bf16<<<cdiv(S * H, 256), 256>>>(dx_f, dx_b, S * H);
        k_rms_norm_fwd<<<S, 256>>>(dx_b, dw1, dxn, dinv1, H, eps);
        k_bf16_to_f32<<<cdiv(S * H, 256), 256>>>(dxn, d_tmp1, S * H);
        float alpha = 1.0f, beta = 0.0f;
        CUBLAS_CHECK(cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, QKV, S, H, &alpha, dw_qkv, H, d_tmp1, H, &beta, d_tmp2, QKV));
        k_f32_to_bf16<<<cdiv(S * QKV, 256), 256>>>(d_tmp2, dqkv_b, S * QKV);

        k_rope_split_qkv_fwd<<<dim3(NQ + 2 * NKV, S), HD>>>(dqkv_b, dq_b, dk_b, dv_b, S, 1, NQ, NKV, HD, ROT, theta);
        k_causal_gqa_fwd<<<dim3(S, NQ, 1), HD, S * sizeof(float)>>>(dq_b, dk_b, dv_b, da_b, dprobs, S, NQ, NKV, HD);

        k_bf16_to_f32<<<cdiv(S * H, 256), 256>>>(da_b, d_tmp1, S * H);
        CUBLAS_CHECK(cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, H, S, H, &alpha, dw_o, H, d_tmp1, H, &beta, d_tmp2, H));
        k_add_f32<<<cdiv(S * H, 256), 256>>>(dx_f, d_tmp2, d_tmp3, S * H);
        k_f32_to_bf16<<<cdiv(S * H, 256), 256>>>(d_tmp3, dx_b, S * H); // x_mid

        k_rms_norm_fwd<<<S, 256>>>(dx_b, dw2, dxn, dinv2, H, eps);
        k_bf16_to_f32<<<cdiv(S * H, 256), 256>>>(dxn, d_tmp1, S * H);
        CUBLAS_CHECK(cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, 2 * INTER, S, H, &alpha, dw_gu, H, d_tmp1, H, &beta, d_tmp2, 2 * INTER));
        k_f32_to_bf16<<<cdiv(S * 2 * INTER, 256), 256>>>(d_tmp2, dgu_b, S * 2 * INTER);
        k_swiglu_fwd<<<dim3(cdiv(INTER, 256), S), 256>>>(dgu_b, ddni_b, INTER);
        k_bf16_to_f32<<<cdiv(S * INTER, 256), 256>>>(ddni_b, d_tmp1, S * INTER);
        CUBLAS_CHECK(cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, H, S, INTER, &alpha, dw_dn, INTER, d_tmp1, INTER, &beta, d_tmp2, H));
        k_add_f32<<<cdiv(S * H, 256), 256>>>(d_tmp3, d_tmp2, d_tmp1, S * H);

        std::vector<float> out(S * H);
        CUDA_CHECK(cudaMemcpy(out.data(), d_tmp1, S * H * 4, cudaMemcpyDeviceToHost));
        double obj = 0.0;
        for (int d = 0; d < H; ++d) obj += out[(S - 1) * H + d] * h_dir[d];
        (void)save_for_bwd;
        return static_cast<float>(obj);
    };

    eval_block(h_x, true);
    // Run exact backward from d_out[S-1] = h_dir
    std::vector<float> h_dout(S * H, 0.0f);
    for (int d = 0; d < H; ++d) h_dout[(S - 1) * H + d] = h_dir[d];
    CUDA_CHECK(cudaMemcpy(ddx, h_dout.data(), S * H * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ddres, ddx, S * H * 4, cudaMemcpyDeviceToDevice));
    float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, INTER, S, H, &alpha, dw_dn, INTER, ddx, H, &beta, dddni, INTER));
    k_swiglu_bwd<<<dim3(cdiv(INTER, 256), S), 256>>>(dgu_b, dddni, ddgu, INTER);
    CUBLAS_CHECK(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, H, S, 2 * INTER, &alpha, dw_gu, H, ddgu, 2 * INTER, &beta, ddyn, H));
    // dx_b still holds x_mid
    k_rms_norm_bwd<<<S, 256>>>(dx_b, dw2, dinv2, ddyn, ddx, H);
    k_add_f32<<<cdiv(S * H, 256), 256>>>(ddx, ddres, ddx, S * H);
    CUDA_CHECK(cudaMemcpy(ddres, ddx, S * H * 4, cudaMemcpyDeviceToDevice));

    CUBLAS_CHECK(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, H, S, H, &alpha, dw_o, H, ddx, H, &beta, dda, H));
    k_causal_gqa_bwd_qd<<<dim3(S, NQ), HD, S * sizeof(float)>>>(dk_b, dv_b, dprobs, dda, ddscore, ddq, S, NQ, NKV, HD);
    k_causal_gqa_bwd_kv<<<dim3(S, NKV), HD>>>(dq_b, dprobs, dda, ddscore, ddk, ddv, S, NQ, NKV, HD);
    k_rope_merge_qkv_bwd<<<dim3(NQ + 2 * NKV, S), HD>>>(ddq, ddk, ddv, ddqkv, S, NQ, NKV, HD, ROT, theta);
    CUBLAS_CHECK(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, H, S, QKV, &alpha, dw_qkv, H, ddqkv, QKV, &beta, ddyn, H));

    CUDA_CHECK(cudaMemcpy(dx_f, h_x.data(), S * H * 4, cudaMemcpyHostToDevice));
    k_f32_to_bf16<<<cdiv(S * H, 256), 256>>>(dx_f, dx_b, S * H);
    k_rms_norm_bwd<<<S, 256>>>(dx_b, dw1, dinv1, ddyn, ddx, H);
    k_add_f32<<<cdiv(S * H, 256), 256>>>(ddx, ddres, ddx, S * H);

    std::vector<float> bwd_gx(S * H);
    CUDA_CHECK(cudaMemcpy(bwd_gx.data(), ddx, S * H * 4, cudaMemcpyDeviceToHost));

    // Verify directional derivatives on the strongest-gradient coordinate at each position:
    //   - pos t=0 (causal attention path)
    //   - pos t=2 (causal attention + RoPE path)
    //   - pos t=S-1 (residual + RMSNorm + attention + SwiGLU MLP path)
    const int pos_list[3] = {0, 2, S - 1};
    const char* probe_names[3] = {"pos_t0_attn", "pos_t2_attn_rope", "pos_last_full"};
    const float step = 0.08f;
    double worst_rel = 0.0;
    for (int k = 0; k < 3; ++k) {
        int base = pos_list[k] * H;
        int best_idx = base;
        float best_abs = -1.0f;
        for (int d = 0; d < H; ++d) {
            float av = std::fabs(bwd_gx[base + d]);
            if (av > best_abs) { best_abs = av; best_idx = base + d; }
        }
        std::vector<float> x_plus = h_x, x_minus = h_x;
        x_plus[best_idx] += step;
        x_minus[best_idx] -= step;
        double fd = (eval_block(x_plus, false) - eval_block(x_minus, false)) / (2.0 * step);
        double ad = bwd_gx[best_idx];
        double rel = std::fabs(fd - ad) / std::max(1e-4, std::fabs(fd) + std::fabs(ad));
        if (rel > worst_rel) worst_rel = rel;
        std::printf("  [%s] coord=%d fd=%.6f ad=%.6f rel=%.4f\n", probe_names[k], best_idx, fd, ad, rel);
    }

    cublasDestroy(h);
    cudaFree(dx_b); cudaFree(dw1); cudaFree(dw2); cudaFree(dxn); cudaFree(dqkv_b);
    cudaFree(dq_b); cudaFree(dk_b); cudaFree(dv_b); cudaFree(da_b); cudaFree(dgu_b); cudaFree(ddni_b);
    cudaFree(dw_qkv); cudaFree(dw_o); cudaFree(dw_gu); cudaFree(dw_dn);
    cudaFree(dinv1); cudaFree(dinv2); cudaFree(dprobs);
    cudaFree(dx_f); cudaFree(ddx); cudaFree(ddres); cudaFree(ddyn); cudaFree(ddqkv);
    cudaFree(ddq); cudaFree(ddk); cudaFree(ddv); cudaFree(ddscore); cudaFree(dda);
    cudaFree(ddgu); cudaFree(dddni); cudaFree(d_tmp1); cudaFree(d_tmp2); cudaFree(d_tmp3);

    if (worst_rel > 0.05) {
        std::fprintf(stderr, "SELF_TEST_FAIL: worst_rel=%.4f\n", worst_rel);
        return 2;
    }

    // Verify GLINT-I9: exact ordered-uint32 radix top-k tie-break (zero [0.999*lo, thresh] low-index tie-theft!)
    {
        const int KT = 300;
        const int k_keep = 4;
        std::vector<__nv_bfloat16> hx(KT, __float2bfloat16(1.0f));
        std::vector<float> hcl(KT, 0.1f);
        // Low indices 0..15 sit at 0.9995 * 10.0 = 9.995 (MUST NOT steal tie slots!)
        for (int c = 0; c < 16; ++c) hcl[c] = 9.995f;
        // Strictly above threshold at index 280 (score 20.0)
        hcl[280] = 20.0f;
        // 4 exact ties at indices 50, 120, 200, 290 (score 10.0); rem_ties = 3 -> MUST select 50, 120, 200, and 280!
        hcl[50] = 10.0f; hcl[120] = 10.0f; hcl[200] = 10.0f; hcl[290] = 10.0f;

        __nv_bfloat16 *d_tx = nullptr, *d_tm = nullptr;
        float *d_tcl = nullptr;
        CUDA_CHECK(cudaMalloc(&d_tx, KT * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_tm, KT * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_tcl, KT * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_tx, hx.data(), KT * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_tcl, hcl.data(), KT * sizeof(float), cudaMemcpyHostToDevice));
        k_select_topk_mask_row<<<1, 256>>>(d_tx, d_tcl, d_tm, 1, KT, k_keep);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<__nv_bfloat16> hm(KT);
        CUDA_CHECK(cudaMemcpy(hm.data(), d_tm, KT * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        cudaFree(d_tcl); cudaFree(d_tm); cudaFree(d_tx);

        int kept_cnt = 0;
        for (int c = 0; c < KT; ++c) {
            if (__bfloat162float(hm[c]) != 0.0f) ++kept_cnt;
        }
        const bool exact_kept =
            (kept_cnt == 4) &&
            (__bfloat162float(hm[50]) != 0.0f) &&
            (__bfloat162float(hm[120]) != 0.0f) &&
            (__bfloat162float(hm[200]) != 0.0f) &&
            (__bfloat162float(hm[280]) != 0.0f) &&
            (__bfloat162float(hm[0]) == 0.0f) &&
            (__bfloat162float(hm[290]) == 0.0f);
        if (!exact_kept) {
            std::fprintf(stderr, "SELF_TEST_FAIL: k_select_topk_mask_row tie-break mismatch (kept=%d)\n", kept_cnt);
            return 2;
        }
    }

    // Verify canonical path guard and Schema M4 CausalBitLedgerRecord64 (glint--bf16-teacher-costate = 0x2ae66833)
    const std::string p_vt = std::string("/") + "var/" + "tmp/x";
    const std::string p_dt = std::string("//") + "tmp/x";
    const std::string p_tr = std::string("a/../") + "b";
    if (!is_forbidden_tmp(p_vt) || !is_forbidden_tmp(p_dt) || !is_forbidden_tmp(p_tr)) {
        std::fprintf(stderr, "SELF_TEST_FAIL: path validator failed\n");
        return 2;
    }
    glint::m4_cpu::Stride64ClockAccumulator m4_clk;
    m4_clk.begin_step();
    const uint64_t active_clk = m4_clk.finish();
    CausalBitLedgerRecord64 m4{};
    m4.overhead_structural_bits     = static_cast<uint64_t>(2 * H * 16);
    m4.payload_useful_bits_moved    = static_cast<uint64_t>((QKV * H + H * H + 2 * INTER * H + H * INTER) * 16);
    m4.physical_line_or_sector_bits = ((m4.payload_useful_bits_moved + 255ULL) >> 8u) * 256ULL;
    m4.speculative_or_pruned_bits   = 0ULL;
    m4.committed_bits_generated     = static_cast<uint64_t>(S * H * 32);
    m4.active_clocks_delta          = active_clk;
    m4.mechanism_id_hash32          = glint_fnv1a32_cstr(GLINT_M4_MECH_BF16_TEACHER_STR);
    m4.stage_gate_id                = 70u;
    m4.route_polarity_code          = GLINT_M4_POLARITY_POS;
    m4.clock_and_plane_flags        = m4_clk.plane_flags(GLINT_M4_FLAG_GPU_32B_SECTOR);
    m4.atms_pruned_branch_count     = 296u;
    uint8_t wire64[64]{};
    CausalBitLedgerRecord64 m4_dec{};
    if (glint_causal_bit_ledger_encode_le(&m4, wire64) != GLINT_PRIOR_OK ||
        glint_causal_bit_ledger_decode_le(wire64, 64u, &m4_dec) != GLINT_PRIOR_OK ||
        m4_dec.mechanism_id_hash32 != GLINT_M4_HASH_BF16_TEACHER) {
        std::fprintf(stderr, "SELF_TEST_FAIL: M4 teacher ledger failed\n");
        return 2;
    }

    std::printf("PHI4_TEACHER_SELF_TEST worst_rel=%.4f topk_tie_exact=1 m4_crc32c=0x%08x PASS=1\n",
                worst_rel, m4_dec.record_crc32c);
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    const char* env_model = std::getenv("GLINT_MODEL_DIR");
    const char* env_pin1  = std::getenv("GLINT_PIN1_PATH");
    const char* env_pin2  = std::getenv("GLINT_PIN2_PATH");
    const char* env_stage = std::getenv("GLINT_STAGE_DIR");
    const char* env_out   = std::getenv("GLINT_OUT_DIR");
    std::string mode = "all"; // forced | costates | all | selfprefix
    std::string model_dir = env_model ? env_model : "";
    std::string pin1_path = env_pin1 ? env_pin1 : "";
    std::string pin2_path = env_pin2 ? env_pin2 : "";
    std::string stage_dir = env_stage ? env_stage : "";
    std::string out_dir   = env_out ? env_out : "";
    std::string freerun_log, eval_tokens_path, out_log;
    int roll_offset = 0;
    int max_bind = 60;
    bool self_test = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--model-dir" && i + 1 < argc) model_dir = argv[++i];
        else if (a == "--pin1" && i + 1 < argc) pin1_path = argv[++i];
        else if (a == "--pin2" && i + 1 < argc) pin2_path = argv[++i];
        else if (a == "--stage-dir" && i + 1 < argc) stage_dir = argv[++i];
        else if (a == "--out-dir" && i + 1 < argc) out_dir = argv[++i];
        else if (a == "--freerun-log" && i + 1 < argc) freerun_log = argv[++i];
        else if (a == "--eval-tokens" && i + 1 < argc) eval_tokens_path = argv[++i];
        else if (a == "--out-log" && i + 1 < argc) out_log = argv[++i];
        else if (a == "--roll-offset" && i + 1 < argc) roll_offset = std::atoi(argv[++i]);
        else if (a == "--max-bind" && i + 1 < argc) max_bind = std::atoi(argv[++i]);
        else if (a == "--self-test") self_test = true;
        else if (a == "-h" || a == "--help") {
            std::printf("Usage: %s [--self-test] [--mode forced|costates|all|selfprefix] [--model-dir <d>] [--pin1 <f>] [--pin2 <f>] [--stage-dir <d>] [--out-dir <d>]\n", argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "ERROR: unknown argument '%s'\n", a.c_str());
            return 2;
        }
    }

    if (self_test) return run_self_test();

    if (model_dir.empty()) {
        std::fprintf(stderr, "ERROR: explicit --model-dir (or GLINT_MODEL_DIR) is required\n");
        return 2;
    }
    if (mode != "selfprefix" && (out_dir.empty() || stage_dir.empty())) {
        std::fprintf(stderr, "ERROR: explicit --stage-dir and --out-dir (or GLINT_STAGE_DIR / GLINT_OUT_DIR) are required\n");
        return 2;
    }
    if ((mode == "costates" || mode == "all") && (pin1_path.empty() || pin2_path.empty())) {
        std::fprintf(stderr, "ERROR: costates/all mode requires --pin1 and --pin2 (or GLINT_PIN1_PATH / GLINT_PIN2_PATH)\n");
        return 2;
    }
    if (is_forbidden_tmp(model_dir) ||
        (!out_dir.empty() && is_forbidden_tmp(out_dir)) ||
        (!stage_dir.empty() && is_forbidden_tmp(stage_dir)) ||
        (!pin1_path.empty() && is_forbidden_tmp(pin1_path)) ||
        (!pin2_path.empty() && is_forbidden_tmp(pin2_path)) ||
        (!out_log.empty() && is_forbidden_tmp(out_log))) {
        std::fprintf(stderr, "ERROR: Rule 06/S83 forbids system-temp or '..' traversal paths\n");
        return 2;
    }

    std::error_code ec;
    fs::create_directories(out_dir, ec);

    Phi4Config cfg;
    MultiShardSet bf16_shards;
    if (!bf16_shards.open_path(model_dir)) {
        std::fprintf(stderr, "ERROR: cannot open BF16 model in %s\n", model_dir.c_str());
        return 3;
    }

    if (mode == "selfprefix") {
        if (freerun_log.empty() || eval_tokens_path.empty() || out_log.empty()) {
            std::fprintf(stderr, "ERROR: selfprefix mode requires --freerun-log, --eval-tokens, --out-log\n");
            return 2;
        }
        // Parse eval_tokens (flat >= 12 * (roll_offset + 64) or 12 rows of >= 64)
        std::vector<int> flat_eval;
        {
            std::ifstream ifs(eval_tokens_path);
            int tok;
            while (ifs >> tok) flat_eval.push_back(tok);
        }
        int stride = (static_cast<int>(flat_eval.size()) >= 2048) ? 128 : (static_cast<int>(flat_eval.size()) / 12);
        std::vector<std::vector<int>> fr_rolls(12);
        {
            std::ifstream ifs(freerun_log);
            std::string line;
            while (std::getline(ifs, line)) {
                std::istringstream iss(line);
                std::string k0, k1, k3;
                int p;
                if ((iss >> k0 >> k1 >> p >> k3) && k0 == "MOJO_ROLL" && k1 == "prompt" && p >= 0 && p < 12) {
                    int tok;
                    while (iss >> tok) fr_rolls[p].push_back(tok);
                }
            }
        }
        std::vector<std::vector<int>> seqs(12);
        for (int p = 0; p < 12; ++p) {
            if (static_cast<int>(fr_rolls[p].size()) < 31) {
                std::fprintf(stderr, "ERROR: freerun log %s missing prompt %d\n", freerun_log.c_str(), p);
                return 4;
            }
            for (int t = 0; t < 64; ++t) seqs[p].push_back(flat_eval[p * stride + roll_offset + t]);
            for (int t = 0; t < 31; ++t) seqs[p].push_back(fr_rolls[p][t]);
        }
        StreamingPhi4Engine eng(cfg, bf16_shards);
        RollResult rr = eng.forward_batch_12x95(seqs, false, nullptr);
        write_teacher_log(out_log, freerun_log, rr);
        std::printf("SELFPREFIX_TEACHER_14B_DONE out=%s\n", out_log.c_str());
        return 0;
    }

    const char* SET_NAMES[3] = {"A", "B", "C"};
    std::vector<std::vector<std::vector<int>>> set_seqs(3);
    for (int s = 0; s < 3; ++s) {
        auto ev = load_prompt_file(stage_dir + "/eval_" + SET_NAMES[s] + "_phi4_14b.txt", 12, 64, cfg.V);
        auto fr = load_prompt_file(stage_dir + "/force_" + SET_NAMES[s] + "_phi4_14b.txt", 12, 32, cfg.V);
        set_seqs[s].resize(12);
        for (int p = 0; p < 12; ++p) {
            set_seqs[s][p].reserve(95);
            for (int t = 0; t < 64; ++t) set_seqs[s][p].push_back(ev[p][t]);
            for (int t = 0; t < 31; ++t) set_seqs[s][p].push_back(fr[p][t]);
        }
    }

    MultiShardSet pin1_shards, pin2_shards;
    bool need_pins = (mode == "costates" || mode == "all");
    if (need_pins) {
        if (!pin1_shards.open_path(pin1_path) || !pin2_shards.open_path(pin2_path)) {
            std::fprintf(stderr, "ERROR: cannot open pin1=%s or pin2=%s\n", pin1_path.c_str(), pin2_path.c_str());
            return 3;
        }
    }

    StreamingPhi4Engine eng(cfg, bf16_shards, need_pins ? &pin1_shards : nullptr, need_pins ? &pin2_shards : nullptr);

    // Check live VRAM footprint
    size_t v_free = 0, v_tot = 0;
    CUDA_CHECK(cudaMemGetInfo(&v_free, &v_tot));
    std::printf("TEACHER_14B_VRAM_INIT used_MiB=%.1f free_MiB=%.1f total_MiB=%.1f\n",
                static_cast<double>(v_tot - v_free) / (1024.0 * 1024.0),
                static_cast<double>(v_free) / (1024.0 * 1024.0),
                static_cast<double>(v_tot) / (1024.0 * 1024.0));
    std::fflush(stdout);

    // Step 1: Forced BF16 Teacher on Sets A, B, C (Ring-3 T4+W3 active clocks, zero inner std::chrono)
    glint::m4_cpu::Stride64ClockAccumulator teacher_clk;
    const uint64_t layer_bf16_bits = static_cast<uint64_t>(
        (static_cast<int64_t>(cfg.QKV) * cfg.H +
         static_cast<int64_t>(cfg.H) * cfg.H +
         static_cast<int64_t>(2 * cfg.INTER) * cfg.H +
         static_cast<int64_t>(cfg.H) * cfg.INTER) * 16LL);
    uint64_t m4_teacher_payload_bits = 0ULL;
    uint64_t m4_teacher_overhead_bits = 0ULL;
    uint64_t m4_teacher_committed_bits = 0ULL;

    RollResult teacher_rr[3];
    for (int s = 0; s < 3; ++s) {
        teacher_clk.begin_step();
        teacher_rr[s] = eng.forward_batch_12x95(set_seqs[s], false, nullptr);
        m4_teacher_payload_bits += static_cast<uint64_t>(cfg.LAYERS) * layer_bf16_bits;
        m4_teacher_overhead_bits += static_cast<uint64_t>(cfg.LAYERS * 2 * cfg.H * 16);
        m4_teacher_committed_bits += 384ULL * 96ULL;
        std::string tlog = out_dir + "/" + SET_NAMES[s] + "_teacher_14b.log";
        write_teacher_log(tlog, std::string("force_") + SET_NAMES[s] + "_phi4_14b.txt", teacher_rr[s]);
        int n_dec = 0;
        for (int m : teacher_rr[s].m100) if (m > 50) ++n_dec;
        std::printf("FORCED_BF16_TEACHER set=%s decided=%d/384 log=%s\n",
                    SET_NAMES[s], n_dec, tlog.c_str());
        std::fflush(stdout);
    }

    if (mode == "forced") return 0;

    // Step 2: nearest_pin_v1 fold-only (0% plug) vs BF16 Teacher -> isolate binding positions
    struct BindPos {
        int set_idx;
        int prompt;
        int step;
        int y1;
        int y2;
        int tm100;
        int y_fold;
        float fold_hr;
        int is_flip;
    };
    std::vector<BindPos> binds;
    int fold_dec_flips = 0, total_dec = 0;

    for (int s = 0; s < 3; ++s) {
        RollResult frr = eng.forward_batch_12x95(set_seqs[s], true, nullptr, teacher_rr[s].top1.data());
        for (int p = 0; p < 12; ++p) {
            for (int st = 0; st < 32; ++st) {
                int idx = p * 32 + st;
                int tm = teacher_rr[s].m100[idx];
                if (tm > 50) {
                    ++total_dec;
                    int y1 = teacher_rr[s].top1[idx];
                    int y2 = teacher_rr[s].top2[idx];
                    int yf = frr.top1[idx];
                    float hr = frr.fold_hr[idx];
                    int fl = (yf != y1) ? 1 : 0;
                    fold_dec_flips += fl;
                    if (fl == 1 || hr < 0.50f) {
                        binds.push_back({s, p, st, y1, y2, tm, yf, hr, fl});
                    }
                }
            }
        }
    }
    std::printf("FOLD_ONLY_VS_TEACHER decided=%d flips=%d binding_candidates=%zu\n",
                total_dec, fold_dec_flips, binds.size());

    // Prioritize flips first, then smallest fold headroom, capped at max_bind if huge
    std::sort(binds.begin(), binds.end(), [](const BindPos& a, const BindPos& b) {
        if (a.is_flip != b.is_flip) return a.is_flip > b.is_flip;
        return a.fold_hr < b.fold_hr;
    });
    if (static_cast<int>(binds.size()) > max_bind && max_bind > 0) {
        binds.resize(static_cast<size_t>(max_bind));
    }

    {
        std::ofstream bofs(out_dir + "/binding_positions_ABC.tsv");
        bofs << "bind_idx\tset\tprompt\tstep\ty_teacher_top1\ty_teacher_top2\tteacher_m100\ty_fold\tfold_headroom\tis_fold_flip\n";
        for (size_t i = 0; i < binds.size(); ++i) {
            const auto& bp = binds[i];
            bofs << i << "\t" << SET_NAMES[bp.set_idx] << "\t" << bp.prompt << "\t" << bp.step << "\t"
                 << bp.y1 << "\t" << bp.y2 << "\t" << bp.tm100 << "\t" << bp.y_fold << "\t"
                 << bp.fold_hr << "\t" << bp.is_flip << "\n";
        }
    }

    if (binds.empty()) {
        std::fprintf(stderr, "ERROR: zero binding positions isolated (cannot calibrate costates)\n");
        return 5;
    }

    // Step 3: Exact Streaming BF16 Backward Pass across B_bind positions
    const int n_lin = cfg.LAYERS * 4; // 160
    const int B_bind = static_cast<int>(binds.size());
    const int K_of[4] = {cfg.H, cfg.H, cfg.H, cfg.INTER};
    const int N_of[4] = {cfg.QKV, cfg.H, 2 * cfg.INTER, cfg.H};
    const int RB_of[4] = {cfg.QKV / 2, cfg.H / 2, cfg.INTER, cfg.H / 2};
    const char* CNAME[4] = {"qkv", "o", "gate_up", "down"};
    const char* CSUFF[4] = {"self_attn.qkv_proj.weight", "self_attn.o_proj.weight", "mlp.gate_up_proj.weight", "mlp.down_proj.weight"};

    std::vector<std::vector<float>> X_bind(n_lin), G_bind(n_lin);
    for (int j = 0; j < n_lin; ++j) {
        X_bind[j].resize(static_cast<size_t>(B_bind) * K_of[j % 4]);
        G_bind[j].resize(static_cast<size_t>(B_bind) * N_of[j % 4]);
    }

    std::printf("BACKWARD_SWEEP_BEGIN B_bind=%d layers=%d linears=%d\n", B_bind, cfg.LAYERS, n_lin);
    std::fflush(stdout);
    {
        BwdScratch bwd(cfg);
        for (int b = 0; b < B_bind; ++b) {
            teacher_clk.begin_step();
            const auto& bp = binds[static_cast<size_t>(b)];
            int seq_len = 63 + bp.step + 1;
            std::vector<int> pref(set_seqs[bp.set_idx][bp.prompt].begin(), set_seqs[bp.set_idx][bp.prompt].begin() + seq_len);
            run_exact_backward_for_binding_pos(eng, bwd, pref, bp.y1, bp.y2, b, B_bind, X_bind, G_bind);
            m4_teacher_payload_bits += 2ULL * static_cast<uint64_t>(cfg.LAYERS) * layer_bf16_bits;
            m4_teacher_overhead_bits += 2ULL * static_cast<uint64_t>(cfg.LAYERS * 2 * cfg.H * 16);
            if (((b + 1) % 10) == 0 || b + 1 == B_bind) {
                std::printf("BACKWARD_PROGRESS %d/%d\n", b + 1, B_bind);
                std::fflush(stdout);
            }
        }
    }

    // Step 4: Compute exact c_{j,m}, g_{l,c}, and c_var_curves[j, 0..100] on GPU (1 linear at a time)
    std::vector<double> grad_y_rms(n_lin, 0.0), g_costate(n_lin, 0.0), c_l1_mean(n_lin, 0.0);
    std::vector<std::vector<double>> c_var_curves(n_lin, std::vector<double>(101, 0.0));

    float *d_delta_f32 = nullptr, *d_g_f32 = nullptr, *d_x_f32 = nullptr, *d_proj = nullptr, *d_c = nullptr;
    CUDA_CHECK(cudaMalloc(&d_delta_f32, static_cast<size_t>(2 * cfg.INTER) * cfg.H * sizeof(float))); // 700 MiB
    CUDA_CHECK(cudaMalloc(&d_g_f32,     static_cast<size_t>(B_bind) * (2 * cfg.INTER) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_x_f32,     static_cast<size_t>(B_bind) * cfg.INTER * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_proj,      static_cast<size_t>(B_bind) * cfg.INTER * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_c,         static_cast<size_t>(B_bind) * cfg.INTER * sizeof(float)));

    for (int j = 0; j < n_lin; ++j) {
        int lyr = j / 4;
        int cid = j % 4;
        int K_j = K_of[cid];
        int N_j = N_of[cid];
        std::string wk = "model.layers." + std::to_string(lyr) + "." + CSUFF[cid];

        size_t u8_b = static_cast<size_t>(K_j) * (N_j / 2);
        uint8_t* d_km = reinterpret_cast<uint8_t*>(eng.d_lm_tile);
        float* d_sr = reinterpret_cast<float*>(d_km + ((u8_b + 63) & ~size_t(63)));
        const float* h_cl2 = pin2_shards.req_f32(wk + ".ri006_col_l2");
        CUDA_CHECK(cudaMemcpy(d_km, pin2_shards.req_u8(wk + ".ri006_kmajor"), u8_b, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sr, pin2_shards.req_f32(wk + ".ri006_s_row"), static_cast<size_t>(N_j) * sizeof(float), cudaMemcpyHostToDevice));

        int64_t nk = static_cast<int64_t>(N_j) * K_j;
        k_dequant_ri006_to_nk_f32<<<static_cast<int>((nk + 255) / 256), 256>>>(d_km, d_sr, d_delta_f32, N_j, K_j);

        CUDA_CHECK(cudaMemcpy(d_g_f32, G_bind[j].data(), static_cast<size_t>(B_bind) * N_j * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_x_f32, X_bind[j].data(), static_cast<size_t>(B_bind) * K_j * sizeof(float), cudaMemcpyHostToDevice));

        // proj[B, K] = G[B, N] @ Delta[N, K] => col-major: proj_cm[K, B] = Delta_cm[K, N] @ G_cm[N, B]
        float alpha = 1.0f, beta = 0.0f;
        CUBLAS_CHECK(cublasSgemm(eng.cublas, CUBLAS_OP_N, CUBLAS_OP_N, K_j, B_bind, N_j, &alpha, d_delta_f32, K_j, d_g_f32, N_j, &beta, d_proj, K_j));
        k_mul_row_elem<<<cdiv(B_bind * K_j, 256), 256>>>(d_proj, d_x_f32, d_c, B_bind, K_j);

        std::vector<float> h_proj(static_cast<size_t>(B_bind) * K_j);
        std::vector<float> h_c(static_cast<size_t>(B_bind) * K_j);
        CUDA_CHECK(cudaMemcpy(h_proj.data(), d_proj, h_proj.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_c.data(),    d_c,    h_c.size() * sizeof(float),    cudaMemcpyDeviceToHost));

        double sum_gy_sq = 0.0, sum_unit_sq = 0.0, sum_c_l1 = 0.0;
        for (int b = 0; b < B_bind; ++b) {
            for (int n = 0; n < N_j; ++n) {
                double gv = G_bind[j][static_cast<size_t>(b) * N_j + n];
                sum_gy_sq += gv * gv;
            }
            for (int k = 0; k < K_j; ++k) {
                double pv = h_proj[static_cast<size_t>(b) * K_j + k];
                double cl = std::max(1e-12, static_cast<double>(h_cl2[k]));
                double uv = pv / cl;
                sum_unit_sq += uv * uv;
                sum_c_l1 += std::fabs(h_c[static_cast<size_t>(b) * K_j + k]);
            }
        }
        grad_y_rms[j] = std::sqrt(sum_gy_sq / B_bind);
        g_costate[j]  = std::sqrt(sum_unit_sq / (static_cast<double>(B_bind) * K_j));
        c_l1_mean[j]  = sum_c_l1 / B_bind;

        std::vector<int> ord(K_j);
        for (int b = 0; b < B_bind; ++b) {
            const float* xb = X_bind[j].data() + static_cast<size_t>(b) * K_j;
            const float* cb = h_c.data() + static_cast<size_t>(b) * K_j;
            for (int k = 0; k < K_j; ++k) ord[k] = k;
            std::sort(ord.begin(), ord.end(), [&](int a, int c_i) {
                return (std::fabs(xb[a]) * h_cl2[a]) > (std::fabs(xb[c_i]) * h_cl2[c_i]);
            });
            std::vector<double> pref_c(K_j + 1, 0.0);
            for (int k = 0; k < K_j; ++k) pref_c[k + 1] = pref_c[k] + cb[ord[k]];
            double tot_c = pref_c[K_j];
            for (int pct = 0; pct <= 100; ++pct) {
                int kk = static_cast<int>(std::llround(pct * static_cast<double>(K_j) / 100.0));
                if (kk < 0) kk = 0;
                if (kk > K_j) kk = K_j;
                double rem = tot_c - pref_c[kk];
                c_var_curves[j][pct] += rem * rem;
            }
        }
        for (int pct = 0; pct <= 100; ++pct) c_var_curves[j][pct] /= B_bind;
    }

    cudaFree(d_delta_f32); cudaFree(d_g_f32); cudaFree(d_x_f32); cudaFree(d_proj); cudaFree(d_c);

    // Write costates_160_linears.tsv
    {
        std::ofstream cofs(out_dir + "/costates_160_linears.tsv");
        cofs << "linear_id\tlayer\tclass_id\tclass_name\tK_in\tN_out\trow_bytes\tgrad_y_l2_rms\tg_costate_logit_per_unit\tc_abs_sum_mean\tomitted_var_s0\tomitted_var_s25\n";
        char line[512];
        for (int j = 0; j < n_lin; ++j) {
            int lyr = j / 4, cid = j % 4;
            std::snprintf(line, sizeof(line),
                          "%d\t%d\t%d\t%s\t%d\t%d\t%d\t%.8e\t%.8e\t%.8e\t%.8e\t%.8e\n",
                          j, lyr, cid, CNAME[cid], K_of[cid], N_of[cid], RB_of[cid],
                          grad_y_rms[j], g_costate[j], c_l1_mean[j],
                          c_var_curves[j][0], c_var_curves[j][25]);
            cofs << line;
        }
    }

    // Step 5: KKT Interior Profiles & 40-layer Nonlinear Pareto Sweep
    constexpr double S_FLOOR = 0.08;
    constexpr double S_CAP   = 0.75;
    double total_full_bytes = 0.0;
    std::vector<double> full_lin_bytes(n_lin);
    for (int j = 0; j < n_lin; ++j) {
        full_lin_bytes[j] = static_cast<double>(K_of[j % 4]) * RB_of[j % 4];
        total_full_bytes += full_lin_bytes[j];
    }

    auto solve_kkt = [&](double target_share) -> std::vector<double> {
        const int G = 135;
        std::vector<double> grid_s(G);
        for (int g = 0; g < G; ++g) grid_s[g] = S_FLOOR + (S_CAP - S_FLOOR) * g / static_cast<double>(G - 1);

        std::vector<std::vector<double>> E_grid(n_lin, std::vector<double>(G));
        for (int j = 0; j < n_lin; ++j) {
            double running_min = 1e300;
            for (int g = 0; g < G; ++g) {
                double pct_f = grid_s[g] * 100.0;
                int p0 = std::min(99, std::max(0, static_cast<int>(std::floor(pct_f))));
                double frac = pct_f - p0;
                double raw = c_var_curves[j][p0] * (1.0 - frac) + c_var_curves[j][p0 + 1] * frac;
                if (raw < running_min) running_min = raw;
                double reg = 0.05 * c_var_curves[j][0] * (1.0 - grid_s[g]) * (1.0 - grid_s[g]);
                E_grid[j][g] = running_min + reg;
            }
        }

        double lo_lam = 1e-18, hi_lam = 1e-2;
        std::vector<double> s_pick(n_lin);
        for (int it = 0; it < 64; ++it) {
            double mid_lam = std::sqrt(lo_lam * hi_lam);
            double active_b = 0.0;
            for (int j = 0; j < n_lin; ++j) {
                int best_g = 0;
                double best_obj = 1e300;
                for (int g = 0; g < G; ++g) {
                    double obj = E_grid[j][g] + mid_lam * full_lin_bytes[j] * grid_s[g];
                    if (obj < best_obj) { best_obj = obj; best_g = g; }
                }
                s_pick[j] = grid_s[best_g];
                active_b += s_pick[j] * full_lin_bytes[j];
            }
            if (active_b / total_full_bytes > target_share) lo_lam = mid_lam;
            else hi_lam = mid_lam;
        }
        return s_pick;
    };

    struct ProfileDef { std::string name; double target; bool uniform; };
    std::vector<ProfileDef> cands = {
        {"gfold_interior_s16", 0.16, false},
        {"gfold_interior_s20", 0.20, false},
        {"gfold_interior_s25", 0.25, false},
        {"gfold_interior_s30", 0.30, false},
        {"gfold_interior_s35", 0.35, false},
        {"gfold_interior_s42", 0.42, false},
        {"gfold_interior_s55", 0.55, false},
        {"uniform_control_s25", 0.25, true},
    };

    std::ofstream pofs(out_dir + "/pareto_frontier_wave3b.tsv");
    pofs << "profile\tmean_byte_share\tactive_MB_per_tok\tn_decided_ABC\tdflips\tv_D0p125\teps95_D0p125\tv_D0p250\teps95_D0p250\tv_D0p375\teps95_D0p375\tv_D0p500\teps95_D0p500\n";

    std::vector<int> best_k_cols;
    std::vector<double> best_s_real;
    std::string best_prof;
    int best_flips = std::numeric_limits<int>::max();
    double best_share = 1e9;

    for (const auto& cd : cands) {
        std::vector<double> s_vec = cd.uniform ? std::vector<double>(n_lin, cd.target) : solve_kkt(cd.target);
        std::vector<int> k_cols(n_lin);
        std::vector<double> s_real(n_lin);
        int64_t active_bytes = 0;
        for (int j = 0; j < n_lin; ++j) {
            int K_j = K_of[j % 4];
            int k_lo = static_cast<int>(std::ceil(S_FLOOR * K_j));
            int k_hi = static_cast<int>(std::floor(S_CAP * K_j));
            int k_r  = static_cast<int>(std::llround(s_vec[j] * K_j));
            k_cols[j] = std::max(k_lo, std::min(k_hi, k_r));
            s_real[j] = static_cast<double>(k_cols[j]) / K_j;
            active_bytes += static_cast<int64_t>(k_cols[j]) * RB_of[j % 4];
        }
        double mean_sh = static_cast<double>(active_bytes) / total_full_bytes;

        int n_dec = 0, dflips = 0, v12 = 0, v25 = 0, v38 = 0, v50 = 0;
        for (int s = 0; s < 3; ++s) {
            RollResult rr = eng.forward_batch_12x95(set_seqs[s], true, k_cols.data());
            for (int i = 0; i < 384; ++i) {
                if (teacher_rr[s].m100[i] > 50) {
                    ++n_dec;
                    bool fl = (rr.top1[i] != teacher_rr[s].top1[i]);
                    int am = rr.m100[i];
                    if (fl) ++dflips;
                    if (fl || am < 12) ++v12;
                    if (fl || am < 25) ++v25;
                    if (fl || am < 38) ++v38;
                    if (fl || am < 50) ++v50;
                }
            }
        }

        pofs << cd.name << "\t" << mean_sh << "\t" << (static_cast<double>(active_bytes) / 1e6) << "\t"
             << n_dec << "\t" << dflips << "\t"
             << v12 << "\t" << ucb95_binomial(n_dec, v12) << "\t"
             << v25 << "\t" << ucb95_binomial(n_dec, v25) << "\t"
             << v38 << "\t" << ucb95_binomial(n_dec, v38) << "\t"
             << v50 << "\t" << ucb95_binomial(n_dec, v50) << "\n";
        std::printf("PARETO %-20s share=%.4f flips=%d/%d v25=%d eps95=%.4f\n",
                    cd.name.c_str(), mean_sh, dflips, n_dec, v25, ucb95_binomial(n_dec, v25));
        std::fflush(stdout);

        if (!cd.uniform) {
            bool better = (v25 == 0 && (best_flips > 0 || mean_sh < best_share)) ||
                          (best_flips > 0 && (dflips < best_flips || (dflips == best_flips && mean_sh < best_share)));
            if (best_prof.empty() || better) {
                best_flips = (v25 == 0) ? 0 : std::max(1, dflips);
                best_share = mean_sh;
                best_k_cols = k_cols;
                best_s_real = s_real;
                best_prof = cd.name;
            }
        }
    }

    // Write flight_calibration_160.tsv (compatible with verify_flight_calibration_generic)
    const std::string cal_path = out_dir + "/flight_calibration_160.tsv";
    {
        std::ofstream fofs(cal_path);
        fofs << "linear_id\tlayer\tclass_id\tclass_name\tK_in\tN_out\trow_bytes\tg_costate\ts_floor\ts_ref\ts_cap\tk_cols_ref\tactive_bytes_ref\n";
        char line[512];
        for (int j = 0; j < n_lin; ++j) {
            int lyr = j / 4, cid = j % 4;
            int64_t ab = static_cast<int64_t>(best_k_cols[j]) * RB_of[cid];
            std::snprintf(line, sizeof(line),
                          "%d\t%d\t%d\t%s\t%d\t%d\t%d\t%.8e\t%.4f\t%.6f\t%.4f\t%d\t%lld\n",
                          j, lyr, cid, CNAME[cid], K_of[cid], N_of[cid], RB_of[cid],
                          std::max(1e-12, g_costate[j]), S_FLOOR, best_s_real[j], S_CAP,
                          best_k_cols[j], static_cast<long long>(ab));
            fofs << line;
        }
    }
    uint32_t pruned_cols_selected = 0u;
    for (int j = 0; j < n_lin; ++j) {
        int K_j = K_of[j % 4];
        if (!best_k_cols.empty() && K_j > best_k_cols[j]) {
            pruned_cols_selected += static_cast<uint32_t>(K_j - best_k_cols[j]);
        }
    }
    CausalBitLedgerRecord64 teacher_m4{};
    teacher_m4.overhead_structural_bits     = m4_teacher_overhead_bits;
    teacher_m4.payload_useful_bits_moved    = m4_teacher_payload_bits;
    teacher_m4.physical_line_or_sector_bits = ((m4_teacher_payload_bits + 255ULL) >> 8u) * 256ULL;
    teacher_m4.speculative_or_pruned_bits   = 0ULL;
    teacher_m4.committed_bits_generated     = m4_teacher_committed_bits + static_cast<uint64_t>(n_lin) * 64ULL;
    teacher_m4.active_clocks_delta          = teacher_clk.finish();
    teacher_m4.mechanism_id_hash32          = glint_fnv1a32_cstr(GLINT_M4_MECH_BF16_TEACHER_STR);
    teacher_m4.stage_gate_id                = 70u;
    teacher_m4.route_polarity_code          = GLINT_M4_POLARITY_POS;
    teacher_m4.clock_and_plane_flags        = teacher_clk.plane_flags(GLINT_M4_FLAG_GPU_32B_SECTOR | GLINT_M4_FLAG_COW_ZERO_BASE_COPY);
    teacher_m4.atms_pruned_branch_count     = pruned_cols_selected;
    uint8_t raw_tm4[64]{};
    if (glint_causal_bit_ledger_encode_le(&teacher_m4, raw_tm4) != GLINT_PRIOR_OK ||
        glint_causal_bit_ledger_decode_le(raw_tm4, 64u, &teacher_m4) != GLINT_PRIOR_OK) {
        std::fprintf(stderr, "ERROR: Schema M4 teacher CausalBitLedgerRecord64 validation failed\n");
        return 8;
    }
    {
        std::ofstream m4f(out_dir + "/phi4_teacher_costate_m4.bin", std::ios::binary | std::ios::trunc);
        m4f.write(reinterpret_cast<const char*>(raw_tm4), 64);
    }

    std::printf("WAVE3B_COSTATES_COMPLETE selected_profile=%s byte_share=%.4f m4_crc32c=0x%08x m4_clocks=%llu calib=%s\n",
                best_prof.c_str(), best_share, teacher_m4.record_crc32c,
                static_cast<unsigned long long>(teacher_m4.active_clocks_delta), cal_path.c_str());
    return 0;
}
