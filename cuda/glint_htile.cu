/* GLINT H-TILE S3 — K-contiguous packed loads, smem tiles, cp.async D=2,
 * hoisted group-64 absmax staging (eliminating 8.0x sector-strided inner kk reloads),
 * and G2_WARP_LEADER_GATE_SHMEM Schema M4 CausalBitLedgerRecord64 instrumentation
 * (lane == 0 PTX %clock64, #pragma unroll 1 __match_any_sync 32B GDDR6 sector count,
 *  128 B __shared__ CTA epilogue, 0 global atomics, <= 38 sm_86 regs, 0 spills;
 *  glint--htile-unfold-mma = 0x1f1e34ea).
 *
 * Tile: M=16 N=16 K=64. Block 16x16 = 256 threads. Ampere sm_86 / Turing sm_75.
 */
#include "../include/glint_meta.h"
#include "../include/glint_htile_load.h"
#include "../include/glint_htile.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <string.h>

static __constant__ float d_cells[16][16];

static int load_cells() {
    static int once = 0;
    if (once)
        return 0;
    float host_cells[16][16];
    memcpy(host_cells, GLINT_CELLS, sizeof(host_cells));
    if (cudaMemcpyToSymbol(d_cells, host_cells, sizeof(host_cells)) != cudaSuccess)
        return -1;
    once = 1;
    return 0;
}

#define TN 16
#define TM 16
#define TK 64
#define STAGES 2
#define HOLE_B (TK / 2) /* 32 */
static_assert(TK % 2 == 0, "even K");
static_assert(HOLE_B % 16 == 0, "16B cp.async");

__device__ __forceinline__ void cp16(void *smem, const void *gmem) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    unsigned sm = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(sm), "l"(gmem));
#else
    *reinterpret_cast<uint4 *>(smem) = *reinterpret_cast<const uint4 *>(gmem);
#endif
}

__device__ __forceinline__ void cp_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;");
#endif
}

__device__ __forceinline__ void cp_wait(int n) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    if (n == 0)
        asm volatile("cp.async.wait_group 0;");
    else
        asm volatile("cp.async.wait_group 1;");
#else
    (void)n;
#endif
    __syncthreads();
}

/* cp.async 16 B needs a 16-byte-aligned global address, not just an aligned index:
 * a caller may pass a pointer into a larger buffer (e.g. a whole uploaded shard). */
__device__ __forceinline__ bool aligned16(const void *p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

__device__ __forceinline__ uint32_t count_warp_unique_32b_sectors(uint32_t active_mask, uint32_t lane, const void *ptr) {
    uint32_t is_ldr = 0u;
    if ((active_mask & (1u << lane)) != 0u) {
        const uint64_t sec_id = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr) >> 5u);
        const uint32_t peers = __match_any_sync(active_mask, sec_id);
        const uint32_t ldr = static_cast<uint32_t>(__ffs(static_cast<int>(peers)) - 1);
        is_ldr = (lane == ldr) ? 1u : 0u;
    }
    return static_cast<uint32_t>(__popc(__ballot_sync(0xFFFFFFFFu, is_ldr != 0u)));
}

__device__ __forceinline__ void load_k_tile(
    int s, int n0, int m0, int k0, int N, int M, int K, int blocksize, int fast_grp,
    const uint8_t *hole, const uint8_t *plug, const float *absmax, const __nv_bfloat16 *x,
    uint8_t sh_h[STAGES][TN][HOLE_B],
    uint8_t sh_p[STAGES][TN][HOLE_B],
    __nv_bfloat16 sh_x[STAGES][TM][TK],
    float sh_am[STAGES][TN],
    bool track_m4,
    uint32_t *s_acc32,
    uint32_t *sh_m4_nib)
{
    const uint32_t tid = static_cast<uint32_t>(threadIdx.y * blockDim.x + threadIdx.x); /* 0..255 */
    const uint32_t lane = tid & 31u;
    const uint32_t wid = tid >> 5u;

    /* hole (wid == 0) & plug (wid == 1): 16 rows x 32 B = 512 B -> 32 x 16B */
    if (wid <= 1u) {
        const uint8_t *src = (wid == 0u) ? hole : plug;
        uint8_t (*dst)[HOLE_B] = (wid == 0u) ? sh_h[s] : sh_p[s];
        const int row = static_cast<int>(lane >> 1u);
        const int off = static_cast<int>((lane & 1u) << 4u);
        const int n = n0 + row;
        const int k = k0 + 2 * off;
        const int64_t i = static_cast<int64_t>(n) * K + k;
        const uint8_t *gptr = src + (i >> 1);
        const bool fast16 = (n < N && k + 32 <= K && (i & 1) == 0 && aligned16(gptr));
        if (fast16) {
            cp16(&dst[row][off], gptr);
        } else {
            #pragma unroll 1
            for (int b = 0; b < 16; ++b)
                dst[row][off + b] = glint_packed_tile_byte(src, n, N, K, k + 2 * b);
        }
        if (track_m4) {
            const bool active = (n < N && k < K);
            const uint32_t amask = __ballot_sync(0xFFFFFFFFu, active);
            const uint32_t nsec = count_warp_unique_32b_sectors(amask, lane, gptr);
            if (lane == 0u) {
                const int valid_k = (k + 32 <= K) ? 32 : ((K > k) ? (K - k) : 0);
                sh_m4_nib[wid] += static_cast<uint32_t>(__popc(amask)) * static_cast<uint32_t>(valid_k);
                s_acc32[8u + wid] += nsec;
            }
        }
    } else if (wid == 2u) {
        /* Hoisted group absmax staging: wid == 2, lane < 16 stages 1 scale per N-row per TK=64 tile!
         * Eliminates the 64x inner-kk strided reload (8.0x GDDR6 sector waste per kk step). */
        const int row = static_cast<int>(lane);
        const int n = n0 + row;
        const bool active_am = (fast_grp != 0) && (row < TN) && (n < N) && (k0 < K);
        const float *am_ptr = active_am ? (absmax + ((static_cast<int64_t>(n) * K + k0) / blocksize)) : absmax;
        if (row < TN) {
            sh_am[s][row] = active_am ? (*am_ptr) : 0.0f;
        }
        if (track_m4) {
            const uint32_t amask = __ballot_sync(0xFFFFFFFFu, active_am);
            const uint32_t nsec = count_warp_unique_32b_sectors(amask, lane, am_ptr);
            if (lane == 0u) {
                s_acc32[wid] += static_cast<uint32_t>(__popc(amask)); /* Constitutive FP32 scale metadata (S27 O) */
                s_acc32[8u + wid] += nsec;
            }
        }
    } else if (wid >= 4u) {
        /* X: 16x64 bf16 = 2048 B -> 128 x 16B across wid 4..7 (tid 128..255) */
        const int c = static_cast<int>(tid - 128u); /* 0..127 */
        const int elem = c * 8;
        const int row = elem / TK;
        const int col = elem % TK;
        const int m = m0 + row;
        const int k = k0 + col;
        const int64_t i = static_cast<int64_t>(m) * K + k;
        const __nv_bfloat16 *xptr = x + i;
        if (m < M && k + 8 <= K && aligned16(xptr)) {
            cp16(&sh_x[s][row][col], xptr);
        } else {
            #pragma unroll 1
            for (int e = 0; e < 8; ++e)
                sh_x[s][row][col + e] = glint_x_tile_element(x, m, M, K, k + e);
        }
        if (track_m4) {
            const bool active = (m < M && k < K);
            const uint32_t amask = __ballot_sync(0xFFFFFFFFu, active);
            const uint32_t nsec = count_warp_unique_32b_sectors(amask, lane, xptr);
            if (lane == 0u) {
                const int valid_e = (k + 8 <= K) ? 8 : ((K > k) ? (K - k) : 0);
                sh_m4_nib[wid] += static_cast<uint32_t>(__popc(amask)) * static_cast<uint32_t>(valid_e * 4);
                s_acc32[8u + wid] += nsec;
            }
        }
    }
    cp_commit();
}

__global__
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 800)
__launch_bounds__(256, 6)
#else
__launch_bounds__(256, 4)
#endif
void glint_htile_s3_f32(
    const uint8_t *__restrict__ hole,
    const uint8_t *__restrict__ plug,
    const float *__restrict__ absmax,
    const __nv_bfloat16 *__restrict__ x,
    float *__restrict__ y,
    int M, int N, int K, int blocksize,
    CausalBitLedgerRecord64 *__restrict__ d_m4_out = nullptr)
{
    const int n0 = blockIdx.x * TN;
    const int m0 = blockIdx.y * TM;
    const int tn = threadIdx.x;
    const int tm = threadIdx.y;
    const uint32_t linear_tid = static_cast<uint32_t>(tm * TN + tn);
    const uint32_t lane = linear_tid & 31u;
    const bool track_m4 = (d_m4_out != nullptr);
    const int fast_grp = ((blocksize >= TK) && ((blocksize % TK) == 0) && ((K % blocksize) == 0)) ? 1 : 0;

    __shared__ __align__(16) uint8_t sh_h[STAGES][TN][HOLE_B];
    __shared__ __align__(16) uint8_t sh_p[STAGES][TN][HOLE_B];
    __shared__ __align__(16) __nv_bfloat16 sh_x[STAGES][TM][TK];
    __shared__ __align__(16) float sh_am[STAGES][TN];
    __shared__ uint64_t s_epilogue[16]; /* Exact 128 B CTA __shared__ M4 epilogue */
    __shared__ uint32_t sh_m4_nib[8];
    uint32_t *s_acc32 = reinterpret_cast<uint32_t *>(s_epilogue);

    if (track_m4 && lane == 0u) {
        const uint32_t wid0 = linear_tid >> 5u;
        s_acc32[wid0] = 0u;
        s_acc32[8u + wid0] = 0u;
        sh_m4_nib[wid0] = 0u;
        s_epilogue[8u + wid0] = glint::m4_gpu::read_sm_clock64();
    }

    float acc = 0.f;
    if (K > 0) {
        int load_stage = 0;
        int cur = 0;
        #pragma unroll 1
        for (int k_load = 0, k_comp = -TK; k_comp < K; k_load += TK, k_comp += TK) {
            if (k_load < K) {
                load_k_tile(load_stage, n0, m0, k_load, N, M, K, blocksize, fast_grp, hole, plug, absmax, x,
                            sh_h, sh_p, sh_x, sh_am, track_m4, s_acc32, sh_m4_nib);
                load_stage ^= 1;
            }
            if (k_comp >= 0) {
                cp_wait(k_load < K ? 1 : 0);
                if ((m0 + tm) < M && (n0 + tn) < N) {
                    const int kk_lim = (k_comp + TK <= K) ? TK : (K - k_comp);
                    if (fast_grp != 0) {
                        const float am = sh_am[cur][tn];
                        #pragma unroll 1
                        for (int kk = 0; kk < kk_lim; ++kk) {
                            const uint8_t hb = sh_h[cur][tn][kk >> 1];
                            const uint8_t pb = sh_p[cur][tn][kk >> 1];
                            const uint8_t h = (kk & 1) ? (uint8_t)((hb >> 4) & 15) : (uint8_t)(hb & 15);
                            const uint8_t p = (kk & 1) ? (uint8_t)((pb >> 4) & 15) : (uint8_t)(pb & 15);
                            acc += d_cells[h][p] * am * __bfloat162float(sh_x[cur][tm][kk]);
                        }
                    } else {
                        const int n = n0 + tn;
                        const int64_t i_base = (int64_t)n * K + k_comp;
                        int64_t g_cur = i_base / blocksize;
                        int rem_grp = static_cast<int>((g_cur + 1) * blocksize - i_base);
                        float am = absmax[g_cur];
                        if (track_m4 && tm == 0) {
                            const uint32_t m_am = __ballot_sync(0xFFFFFFFFu, true);
                            if (lane == 0u) s_acc32[linear_tid >> 5u] += static_cast<uint32_t>(__popc(m_am));
                        }
                        #pragma unroll 1
                        for (int kk = 0; kk < kk_lim; ++kk) {
                            if (rem_grp == 0) {
                                ++g_cur;
                                am = absmax[g_cur];
                                rem_grp = blocksize;
                            }
                            --rem_grp;
                            const uint8_t hb = sh_h[cur][tn][kk >> 1];
                            const uint8_t pb = sh_p[cur][tn][kk >> 1];
                            const uint8_t h = (kk & 1) ? (uint8_t)((hb >> 4) & 15) : (uint8_t)(hb & 15);
                            const uint8_t p = (kk & 1) ? (uint8_t)((pb >> 4) & 15) : (uint8_t)(pb & 15);
                            acc += d_cells[h][p] * am * __bfloat162float(sh_x[cur][tm][kk]);
                        }
                    }
                }
                __syncthreads();
                cur ^= 1;
            }
        }
    }

    const bool out_valid = ((m0 + tm) < M && (n0 + tn) < N);
    if (out_valid) {
        y[(int64_t)(m0 + tm) * N + (n0 + tn)] = acc;
    }

    if (track_m4) {
        const uint32_t out_mask = __ballot_sync(0xFFFFFFFFu, out_valid);
        uint32_t w_scales = 0u;
        uint32_t w_nibbles = 0u;
        uint32_t w_sectors = 0u;
        uint64_t w_m4_5 = 0ULL;
        uint64_t w_clocks = 0ULL;
        if (lane == 0u) {
            const uint32_t wid0 = linear_tid >> 5u;
            w_scales = s_acc32[wid0];
            w_nibbles = sh_m4_nib[wid0];
            w_sectors = s_acc32[8u + wid0];
            const uint64_t t0 = s_epilogue[8u + wid0];
            w_m4_5 = static_cast<uint64_t>(__popc(out_mask)) * 32ULL;
            const uint64_t t1 = glint::m4_gpu::read_sm_clock64();
            w_clocks = (t1 >= t0) ? (t1 - t0) : 0ULL;
        }
        __syncthreads();
        const uint32_t cta_id = blockIdx.y * gridDim.x + blockIdx.x;
        const int8_t pol = (M > 0 && N > 0 && K > 0) ? GLINT_M4_POLARITY_POS : GLINT_M4_POLARITY_ZERO;
        glint::m4_gpu::emit_cta_m4_epilogue_128b(
            s_epilogue,
            linear_tid,
            256u,
            static_cast<uint64_t>(w_scales) << 5u,
            static_cast<uint64_t>(w_nibbles) << 2u,
            static_cast<uint64_t>(w_sectors) << 8u,
            0ULL,
            w_m4_5,
            w_clocks,
            0u,
            GLINT_M4_HASH_HTILE_UNFOLD,
            60u,
            pol,
            d_m4_out,
            cta_id);
    }
}

extern "C" int launch_glint_htile_s3_f32_m4(
    const uint8_t *d_hole, const uint8_t *d_plug, const float *d_absmax,
    const __nv_bfloat16 *d_x, float *d_y,
    int M, int N, int K, int blocksize,
    cudaStream_t stream,
    CausalBitLedgerRecord64 *d_m4_out)
{
    if (!d_hole || !d_plug || !d_absmax || !d_x || !d_y)
        return -1;
    if (blocksize <= 0)
        return -2;
    if (load_cells() != 0)
        return -4;
    dim3 blk(TN, TM);
    dim3 grid((N + TN - 1) / TN, (M + TM - 1) / TM);
    glint_htile_s3_f32<<<grid, blk, 0, stream>>>(d_hole, d_plug, d_absmax, d_x, d_y, M, N, K, blocksize, d_m4_out);
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

extern "C" int launch_glint_htile_s3_f32_stream(
    const uint8_t *d_hole, const uint8_t *d_plug, const float *d_absmax,
    const __nv_bfloat16 *d_x, float *d_y,
    int M, int N, int K, int blocksize, cudaStream_t stream)
{
    return launch_glint_htile_s3_f32_m4(d_hole, d_plug, d_absmax, d_x, d_y, M, N, K, blocksize, stream, nullptr);
}

extern "C" int launch_glint_htile_s3_f32(
    const uint8_t *d_hole, const uint8_t *d_plug, const float *d_absmax,
    const __nv_bfloat16 *d_x, float *d_y,
    int M, int N, int K, int blocksize)
{
    return launch_glint_htile_s3_f32_m4(d_hole, d_plug, d_absmax, d_x, d_y, M, N, K, blocksize, 0, nullptr);
}
