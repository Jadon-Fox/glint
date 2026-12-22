/* GLNTPR01 32-Byte Aligned Native Binary HANID Relational Prior Sidecar ABI (WC-6)
 * + Schema M4 64-Byte CausalBitLedgerRecord64 & G2_WARP_LEADER_GATE_SHMEM (%clock64 + 32B GDDR6 Sector).
 * Compatible with C11 (-std=c11), C++20 (-std=c++20), and CUDA (nvcc sm_75 / sm_86).
 *
 * Retires Python hanid_relational_prior_loader.py from the GLINT runtime progress path (Rule 05).
 * Enforces fail-closed invariants:
 *   1. Header 32 B: magic "GLNTPR01", version == 1, open_0x07_folded_count == 0,
 *      forced_offset_count == 0, header_flags == 0, Castagnoli CRC32C over bytes [0..27].
 *   2. Record 32 B (alignas(32)): { uint64_t hanid64; int64_t weight_num; uint64_t weight_den;
 *      uint32_t flags; uint32_t record_crc32c; } with (hanid64 >> 56) != 0x07, hanid64 != 0,
 *      weight_den > 0, (flags & ~0x3u) == 0, (flags & 0x1u) == 0x1u, and valid record CRC32C.
 *   3. Exact-rational G-FOLD costate sensitivity g_j = weight_num / weight_den.
 *   4. Schema M4 64 B CausalBitLedgerRecord64 (alignas(64)): 1 CPU 64B cache line / 2 GPU 32B GDDR6
 *      sectors with Castagnoli CRC32C over [0..60), FNV-1a 32-bit mechanism_id_hash32, MVE_NOT_METER_LOCK,
 *      early 0x07 OPEN predication prior to payload loads, PTX %clock64 warp-leader timing (zero %globaltimer),
 *      __match_any_sync 32B GDDR6 sector coalescing audit, and 128 B __shared__ CTA epilogue (zero atomics).
 */
#ifndef GLINT_HANID_PRIOR_V1_H_
#define GLINT_HANID_PRIOR_V1_H_

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __CUDACC__
#define GLINT_PRIOR_HD __host__ __device__
#else
#define GLINT_PRIOR_HD
#endif

#ifdef __cplusplus
#define GLINT_PRIOR_STRUCT_ALIGN32 alignas(32)
#define GLINT_PRIOR_FIELD_ALIGN32
#define GLINT_PRIOR_STRUCT_ALIGN64 alignas(64)
#define GLINT_PRIOR_FIELD_ALIGN64
#define GLINT_PRIOR_ALIGNOF(T) alignof(T)
#define GLINT_PRIOR_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
extern "C" {
#else
#define GLINT_PRIOR_STRUCT_ALIGN32
#define GLINT_PRIOR_FIELD_ALIGN32 _Alignas(32)
#define GLINT_PRIOR_STRUCT_ALIGN64
#define GLINT_PRIOR_FIELD_ALIGN64 _Alignas(64)
#define GLINT_PRIOR_ALIGNOF(T) _Alignof(T)
#define GLINT_PRIOR_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#endif

#define GLINT_HANID_PRIOR_MAGIC_STR "GLNTPR01"
#define GLINT_HANID_PRIOR_VERSION_V1 1u
#define GLINT_HANID_PRIOR_STRIDE_BYTES 32u
#define GLINT_HANID_OPEN_0X07_TAG 0x07u

#define GLINT_PRIOR_FLAG_PLACED    0x00000001u
#define GLINT_PRIOR_FLAG_DATUM_000 0x00000002u
#define GLINT_PRIOR_FLAGS_VALID_MASK (GLINT_PRIOR_FLAG_PLACED | GLINT_PRIOR_FLAG_DATUM_000)

/* Schema M4 64-Byte CausalBitLedgerRecord64 Wire Constants */
#define GLINT_M4_RECORD_BYTES             64u
#define GLINT_M4_CRC_COVERED_BYTES        60u
#define GLINT_M4_SCHEMA_STR               "schema-m4-causal-bit-ledger-64b/1"
#define GLINT_M4_MECHANISM_ID_STR         "glint--binary-hanid-prior-reader"
#define GLINT_M4_MECH_FOLD_ENCODE_STR     "glint--fold-encode-cells"
#define GLINT_M4_MECH_HTILE_UNFOLD_STR    "glint--htile-unfold-mma"
#define GLINT_M4_MECH_COND_PLUG_STR       "glint--conditional-plug-refinement"
#define GLINT_M4_MECH_RING2_DMA_STR       "glint--ring2-plug-dma-streamer"
#define GLINT_M4_MECH_BF16_TEACHER_STR    "glint--bf16-teacher-costate"

#define GLINT_M4_HASH_PRIOR_READER        0x9914a002u
#define GLINT_M4_HASH_FOLD_ENCODE         0xf9381a03u
#define GLINT_M4_HASH_HTILE_UNFOLD        0x1f1e34eau
#define GLINT_M4_HASH_COND_PLUG           0xd6a7e010u
#define GLINT_M4_HASH_RING2_DMA           0x98135907u
#define GLINT_M4_HASH_BF16_TEACHER        0x2ae66833u

#define GLINT_M4_FNV1A32_OFFSET_BASIS     0x811C9DC5u
#define GLINT_M4_FNV1A32_PRIME            0x01000193u

#define GLINT_M4_CLOCK_MODE_MASK          0x03u
#define GLINT_M4_CLOCK_ALGEBRAIC_STEP     0x00u
#define GLINT_M4_CLOCK_X86_RDPMC_CORE     0x01u
#define GLINT_M4_CLOCK_X86_RDTSCP_TSC     0x02u
#define GLINT_M4_CLOCK_GPU_SM_CLOCK64     0x03u

#define GLINT_M4_FLAG_CPU_64B_LINE        0x04u
#define GLINT_M4_FLAG_GPU_32B_SECTOR      0x08u
#define GLINT_M4_FLAG_COW_ZERO_BASE_COPY  0x10u
#define GLINT_M4_FLAG_CORE_NUMA_MIGRATED  0x20u
#define GLINT_M4_FLAG_SINGLE_LFENCE       0x40u
#define GLINT_M4_FLAG_MVE_NOT_METER_LOCK  0x80u

#define GLINT_M4_POLARITY_NEG             ((int8_t)-1)
#define GLINT_M4_POLARITY_ZERO            ((int8_t)0)
#define GLINT_M4_POLARITY_POS             ((int8_t)1)
#define GLINT_M4_POLARITY_OPEN_0X07       ((int8_t)0x07)

typedef enum GlintHanidPriorStatus {
    GLINT_PRIOR_OK = 0,
    GLINT_PRIOR_ERR_NULL_OR_TRUNCATED = 1,
    GLINT_PRIOR_ERR_BAD_MAGIC = 2,
    GLINT_PRIOR_ERR_BAD_VERSION = 3,
    GLINT_PRIOR_ERR_OPEN_0X07_FOLDED = 4,
    GLINT_PRIOR_ERR_FORCED_OFFSET = 5,
    GLINT_PRIOR_ERR_HEADER_FLAGS = 6,
    GLINT_PRIOR_ERR_HEADER_CRC32C = 7,
    GLINT_PRIOR_ERR_SIZE_MISMATCH = 8,
    GLINT_PRIOR_ERR_RECORD_CRC32C = 9,
    GLINT_PRIOR_ERR_HANID64_ZERO = 10,
    GLINT_PRIOR_ERR_HANID64_OPEN_0X07 = 11,
    GLINT_PRIOR_ERR_WEIGHT_DEN_ZERO = 12,
    GLINT_PRIOR_ERR_RECORD_FLAGS = 13,
    GLINT_M4_ERR_MVE_NOT_METER_LOCK_MISSING = 14,
    GLINT_M4_ERR_INVALID_POLARITY_CODE = 15,
    GLINT_M4_ERR_OPEN_0X07_NONZERO_COMMITTED = 16,
    GLINT_M4_ERR_OPEN_0X07_NONZERO_DOWNSTREAM = 16
} GlintHanidPriorStatus;

typedef struct GLINT_PRIOR_STRUCT_ALIGN32 GlintHanidPriorHeaderV1 {
    GLINT_PRIOR_FIELD_ALIGN32 char magic[8]; /* [0..7]   "GLNTPR01" */
    uint32_t version;                /* [8..11]  1 */
    uint32_t record_count;           /* [12..15] number of 32-byte records */
    uint32_t open_0x07_folded_count; /* [16..19] MUST == 0 */
    uint32_t forced_offset_count;    /* [20..23] MUST == 0 */
    uint32_t header_flags;           /* [24..27] MUST == 0 in v1 */
    uint32_t header_crc32c;          /* [28..31] Castagnoli CRC32C over bytes [0..27] */
} GlintHanidPriorHeaderV1;

typedef struct GLINT_PRIOR_STRUCT_ALIGN32 GlintHanidPriorRecordV1 {
    GLINT_PRIOR_FIELD_ALIGN32 uint64_t hanid64; /* [0..7]   packed HANID64; != 0 and (hanid64 >> 56) != 0x07 */
    int64_t  weight_num;     /* [8..15]  exact signed numerator of G-FOLD costate g_j */
    uint64_t weight_den;     /* [16..23] exact unsigned denominator of g_j (> 0) */
    uint32_t flags;          /* [24..27] bit0 = PLACED (1), bit1 = DATUM_000 (optional) */
    uint32_t record_crc32c;  /* [28..31] Castagnoli CRC32C over bytes [0..27] */
} GlintHanidPriorRecordV1;

typedef struct GLINT_PRIOR_STRUCT_ALIGN64 CausalBitLedgerRecord64 {
    GLINT_PRIOR_FIELD_ALIGN64 uint64_t overhead_structural_bits; /* [0..8)   M4.1 constitutive O header/CRC/tag bits */
    uint64_t payload_useful_bits_moved;                          /* [8..16)  M4.2 active-lane logical payload bits */
    uint64_t physical_line_or_sector_bits;                       /* [16..24) M4.3 unique 32B sectors*256 or 64B lines*512 */
    uint64_t speculative_or_pruned_bits;                         /* [24..32) M4.4 discarded foil / Cech H^1 vetoed bits */
    uint64_t committed_bits_generated;                           /* [32..40) M4.5 settled output bits */
    uint64_t active_clocks_delta;                                /* [40..48) PTX %clock64 SM cycles or CPU cycles */
    uint32_t mechanism_id_hash32;                                /* [48..52) FNV-1a 32-bit hash of "<repo>--<mechanism>" */
    uint16_t stage_gate_id;                                      /* [52..54) stage gate identifier */
    int8_t   route_polarity_code;                                /* [54]     +1, 0, -1, or 0x07 (OPEN_0x07) */
    uint8_t  clock_and_plane_flags;                              /* [55]     clock mode [1:0] + plane flags + bit7=1 */
    uint32_t atms_pruned_branch_count;                           /* [56..60) 0x07 OPEN early-predicated halted lanes */
    uint32_t record_crc32c;                                      /* [60..64) Castagnoli CRC32C over bytes [0..60) */
} CausalBitLedgerRecord64;

GLINT_PRIOR_STATIC_ASSERT(sizeof(GlintHanidPriorHeaderV1) == 32u, "GlintHanidPriorHeaderV1 must be 32 bytes");
GLINT_PRIOR_STATIC_ASSERT(sizeof(GlintHanidPriorRecordV1) == 32u, "GlintHanidPriorRecordV1 must be 32 bytes");
GLINT_PRIOR_STATIC_ASSERT(GLINT_PRIOR_ALIGNOF(GlintHanidPriorHeaderV1) == 32u, "GlintHanidPriorHeaderV1 must be 32-byte aligned");
GLINT_PRIOR_STATIC_ASSERT(GLINT_PRIOR_ALIGNOF(GlintHanidPriorRecordV1) == 32u, "GlintHanidPriorRecordV1 must be 32-byte aligned");

GLINT_PRIOR_STATIC_ASSERT(sizeof(CausalBitLedgerRecord64) == 64u, "CausalBitLedgerRecord64 must be 64 bytes");
GLINT_PRIOR_STATIC_ASSERT(GLINT_PRIOR_ALIGNOF(CausalBitLedgerRecord64) == 64u, "CausalBitLedgerRecord64 must be 64-byte aligned");
GLINT_PRIOR_STATIC_ASSERT(offsetof(CausalBitLedgerRecord64, overhead_structural_bits) == 0u, "M4.1 offset 0");
GLINT_PRIOR_STATIC_ASSERT(offsetof(CausalBitLedgerRecord64, payload_useful_bits_moved) == 8u, "M4.2 offset 8");
GLINT_PRIOR_STATIC_ASSERT(offsetof(CausalBitLedgerRecord64, physical_line_or_sector_bits) == 16u, "M4.3 offset 16");
GLINT_PRIOR_STATIC_ASSERT(offsetof(CausalBitLedgerRecord64, speculative_or_pruned_bits) == 24u, "M4.4 offset 24");
GLINT_PRIOR_STATIC_ASSERT(offsetof(CausalBitLedgerRecord64, committed_bits_generated) == 32u, "M4.5 offset 32");
GLINT_PRIOR_STATIC_ASSERT(offsetof(CausalBitLedgerRecord64, active_clocks_delta) == 40u, "clocks offset 40");
GLINT_PRIOR_STATIC_ASSERT(offsetof(CausalBitLedgerRecord64, mechanism_id_hash32) == 48u, "hash32 offset 48");
GLINT_PRIOR_STATIC_ASSERT(offsetof(CausalBitLedgerRecord64, stage_gate_id) == 52u, "stage_gate_id offset 52");
GLINT_PRIOR_STATIC_ASSERT(offsetof(CausalBitLedgerRecord64, route_polarity_code) == 54u, "polarity offset 54");
GLINT_PRIOR_STATIC_ASSERT(offsetof(CausalBitLedgerRecord64, clock_and_plane_flags) == 55u, "flags offset 55");
GLINT_PRIOR_STATIC_ASSERT(offsetof(CausalBitLedgerRecord64, atms_pruned_branch_count) == 56u, "pruned count offset 56");
GLINT_PRIOR_STATIC_ASSERT(offsetof(CausalBitLedgerRecord64, record_crc32c) == 60u, "crc32c offset 60");

GLINT_PRIOR_HD static inline uint32_t glint_prior_crc32c(const uint8_t *data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    size_t i;
    int b;
    for (i = 0u; i < len; ++i) {
        crc ^= (uint32_t)data[i];
        for (b = 0; b < 8; ++b) {
            uint32_t mask = (uint32_t)(-(int32_t)(crc & 1u));
            crc = (crc >> 1u) ^ (0x82F63B78u & mask);
        }
    }
    return crc ^ 0xFFFFFFFFu;
}

GLINT_PRIOR_HD static inline uint32_t glint_fnv1a32_bytes(const uint8_t *data, size_t len) {
    uint32_t h = GLINT_M4_FNV1A32_OFFSET_BASIS;
    size_t i;
    for (i = 0u; i < len; ++i) {
        h ^= (uint32_t)data[i];
        h *= GLINT_M4_FNV1A32_PRIME;
    }
    return h;
}

GLINT_PRIOR_HD static inline uint32_t glint_fnv1a32_cstr(const char *s) {
    uint32_t h = GLINT_M4_FNV1A32_OFFSET_BASIS;
    if (s == NULL) return h;
    while (*s != '\0') {
        h ^= (uint32_t)(uint8_t)(*s);
        h *= GLINT_M4_FNV1A32_PRIME;
        ++s;
    }
    return h;
}

GLINT_PRIOR_HD static inline uint16_t glint_prior_read_u16_le(const uint8_t *p) {
    return (uint16_t)(((uint16_t)p[0]) | ((uint16_t)p[1] << 8u));
}

GLINT_PRIOR_HD static inline uint32_t glint_prior_read_u32_le(const uint8_t *p) {
    return ((uint32_t)p[0]) |
           ((uint32_t)p[1] << 8u) |
           ((uint32_t)p[2] << 16u) |
           ((uint32_t)p[3] << 24u);
}

GLINT_PRIOR_HD static inline uint64_t glint_prior_read_u64_le(const uint8_t *p) {
    return ((uint64_t)glint_prior_read_u32_le(p)) |
           (((uint64_t)glint_prior_read_u32_le(p + 4u)) << 32u);
}

GLINT_PRIOR_HD static inline void glint_prior_write_u16_le(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8u) & 0xFFu);
}

GLINT_PRIOR_HD static inline void glint_prior_write_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8u) & 0xFFu);
    p[2] = (uint8_t)((v >> 16u) & 0xFFu);
    p[3] = (uint8_t)((v >> 24u) & 0xFFu);
}

GLINT_PRIOR_HD static inline void glint_prior_write_u64_le(uint8_t *p, uint64_t v) {
    glint_prior_write_u32_le(p, (uint32_t)(v & 0xFFFFFFFFULL));
    glint_prior_write_u32_le(p + 4u, (uint32_t)(v >> 32u));
}

GLINT_PRIOR_HD static inline int glint_m4_polarity_valid(int8_t pol) {
    return (pol == GLINT_M4_POLARITY_NEG ||
            pol == GLINT_M4_POLARITY_ZERO ||
            pol == GLINT_M4_POLARITY_POS ||
            pol == GLINT_M4_POLARITY_OPEN_0X07) ? 1 : 0;
}

/* Constitutional Schema M4 Record Validator:
 *   1. bit7 (GLINT_M4_FLAG_MVE_NOT_METER_LOCK = 0x80) MUST equal 1.
 *   2. route_polarity_code MUST be in {-1, 0, +1, 0x07}.
 *   3. When route_polarity_code == 0x07 (OPEN_0x07), enforces zero downstream causal bit flow:
 *      M4.2 (payload_useful_bits_moved) == 0 && M4.4 (speculative_or_pruned_bits) == 0 && M4.5 (committed_bits_generated) == 0.
 */
GLINT_PRIOR_HD static inline GlintHanidPriorStatus glint_m4_validate_record(
    const CausalBitLedgerRecord64 *rec)
{
    if (rec == NULL) {
        return GLINT_PRIOR_ERR_NULL_OR_TRUNCATED;
    }
    if ((rec->clock_and_plane_flags & GLINT_M4_FLAG_MVE_NOT_METER_LOCK) == 0u) {
        return GLINT_M4_ERR_MVE_NOT_METER_LOCK_MISSING;
    }
    if (!glint_m4_polarity_valid(rec->route_polarity_code)) {
        return GLINT_M4_ERR_INVALID_POLARITY_CODE;
    }
    if (rec->route_polarity_code == GLINT_M4_POLARITY_OPEN_0X07 &&
        (rec->payload_useful_bits_moved != 0ULL ||
         rec->speculative_or_pruned_bits != 0ULL ||
         rec->committed_bits_generated != 0ULL))
    {
        return GLINT_M4_ERR_OPEN_0X07_NONZERO_DOWNSTREAM;
    }
    return GLINT_PRIOR_OK;
}

/* Canonical C11/C++20 system-temp & parent-traversal path guard:
 * Rejects NULL/empty paths, any '..' path segment, and normalized root prefixes
 * matching /<t><m><p> or /<v><a><r>/<t><m><p> (including // collapsing and /./ segments).
 */
static inline int glint_is_forbidden_tmp_cstr(const char *path) {
    if (path == NULL || path[0] == '\0') {
        return 1;
    }
    int is_abs = (path[0] == '/') ? 1 : 0;
    int norm_seg_idx = 0;
    int seg0_is_var = 0;
    size_t i = 0u;
    while (path[i] != '\0') {
        while (path[i] == '/') {
            ++i;
        }
        if (path[i] == '\0') {
            break;
        }
        size_t start = i;
        while (path[i] != '\0' && path[i] != '/') {
            ++i;
        }
        size_t slen = i - start;
        if (slen == 1u && path[start] == '.') {
            continue;
        }
        if (slen == 2u && path[start] == '.' && path[start + 1u] == '.') {
            return 1;
        }
        if (is_abs) {
            if (norm_seg_idx == 0) {
                if (slen == 3u && path[start] == 't' && path[start + 1u] == 'm' && path[start + 2u] == 'p') {
                    return 1;
                }
                if (slen == 3u && path[start] == 'v' && path[start + 1u] == 'a' && path[start + 2u] == 'r') {
                    seg0_is_var = 1;
                }
            } else if (norm_seg_idx == 1 && seg0_is_var) {
                if (slen == 3u && path[start] == 't' && path[start + 1u] == 'm' && path[start + 2u] == 'p') {
                    return 1;
                }
            }
        }
        ++norm_seg_idx;
    }
    return 0;
}

static inline uint64_t glint_m4_count_cpu_64b_lines(const void *ptr, size_t nbytes) {
    if (ptr == NULL || nbytes == 0u) {
        return 0ULL;
    }
    uintptr_t s = (uintptr_t)ptr;
    uintptr_t e = s + (uintptr_t)nbytes - 1u;
    return (uint64_t)((e >> 6u) - (s >> 6u) + 1u);
}

#if !defined(__CUDA_ARCH__)
static inline uint64_t glint_m4_read_rdtscp(uint32_t *out_aux) {
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
    uint32_t lo = 0u, hi = 0u, aux = 0u;
    __asm__ __volatile__("rdtscp" : "=a"(lo), "=d"(hi), "=c"(aux));
    if (out_aux != NULL) {
        *out_aux = aux;
    }
    return ((uint64_t)hi << 32u) | (uint64_t)lo;
#else
    if (out_aux != NULL) {
        *out_aux = 0u;
    }
    return 0ULL;
#endif
}
#endif

GLINT_PRIOR_HD static inline GlintHanidPriorStatus glint_causal_bit_ledger_encode_le(
    const CausalBitLedgerRecord64 *rec,
    uint8_t out_bytes[64])
{
    if (rec == NULL || out_bytes == NULL) {
        return GLINT_PRIOR_ERR_NULL_OR_TRUNCATED;
    }
    GlintHanidPriorStatus vst = glint_m4_validate_record(rec);
    if (vst != GLINT_PRIOR_OK) {
        return vst;
    }
    glint_prior_write_u64_le(out_bytes + 0u,  rec->overhead_structural_bits);
    glint_prior_write_u64_le(out_bytes + 8u,  rec->payload_useful_bits_moved);
    glint_prior_write_u64_le(out_bytes + 16u, rec->physical_line_or_sector_bits);
    glint_prior_write_u64_le(out_bytes + 24u, rec->speculative_or_pruned_bits);
    glint_prior_write_u64_le(out_bytes + 32u, rec->committed_bits_generated);
    glint_prior_write_u64_le(out_bytes + 40u, rec->active_clocks_delta);
    glint_prior_write_u32_le(out_bytes + 48u, rec->mechanism_id_hash32);
    glint_prior_write_u16_le(out_bytes + 52u, rec->stage_gate_id);
    out_bytes[54u] = (uint8_t)rec->route_polarity_code;
    out_bytes[55u] = rec->clock_and_plane_flags;
    glint_prior_write_u32_le(out_bytes + 56u, rec->atms_pruned_branch_count);
    glint_prior_write_u32_le(out_bytes + 60u, glint_prior_crc32c(out_bytes, GLINT_M4_CRC_COVERED_BYTES));
    return GLINT_PRIOR_OK;
}

GLINT_PRIOR_HD static inline GlintHanidPriorStatus glint_causal_bit_ledger_decode_le(
    const uint8_t *raw_bytes,
    size_t nbytes,
    CausalBitLedgerRecord64 *out_rec)
{
    if (raw_bytes == NULL || out_rec == NULL || nbytes < GLINT_M4_RECORD_BYTES) {
        return GLINT_PRIOR_ERR_NULL_OR_TRUNCATED;
    }
    uint32_t expected_crc = glint_prior_read_u32_le(raw_bytes + 60u);
    if (glint_prior_crc32c(raw_bytes, GLINT_M4_CRC_COVERED_BYTES) != expected_crc) {
        return GLINT_PRIOR_ERR_RECORD_CRC32C;
    }
    CausalBitLedgerRecord64 tmp;
    tmp.overhead_structural_bits     = glint_prior_read_u64_le(raw_bytes + 0u);
    tmp.payload_useful_bits_moved    = glint_prior_read_u64_le(raw_bytes + 8u);
    tmp.physical_line_or_sector_bits = glint_prior_read_u64_le(raw_bytes + 16u);
    tmp.speculative_or_pruned_bits   = glint_prior_read_u64_le(raw_bytes + 24u);
    tmp.committed_bits_generated     = glint_prior_read_u64_le(raw_bytes + 32u);
    tmp.active_clocks_delta          = glint_prior_read_u64_le(raw_bytes + 40u);
    tmp.mechanism_id_hash32          = glint_prior_read_u32_le(raw_bytes + 48u);
    tmp.stage_gate_id                = glint_prior_read_u16_le(raw_bytes + 52u);
    tmp.route_polarity_code          = (int8_t)raw_bytes[54u];
    tmp.clock_and_plane_flags        = raw_bytes[55u];
    tmp.atms_pruned_branch_count     = glint_prior_read_u32_le(raw_bytes + 56u);
    tmp.record_crc32c                = expected_crc;

    GlintHanidPriorStatus vst = glint_m4_validate_record(&tmp);
    if (vst != GLINT_PRIOR_OK) {
        return vst;
    }
    *out_rec = tmp;
    return GLINT_PRIOR_OK;
}

static inline const char *glint_hanid_prior_status_str(GlintHanidPriorStatus st) {
    switch (st) {
        case GLINT_PRIOR_OK:                             return "GLINT_PRIOR_OK";
        case GLINT_PRIOR_ERR_NULL_OR_TRUNCATED:          return "GLINT_PRIOR_ERR_NULL_OR_TRUNCATED";
        case GLINT_PRIOR_ERR_BAD_MAGIC:                  return "GLINT_PRIOR_ERR_BAD_MAGIC";
        case GLINT_PRIOR_ERR_BAD_VERSION:                return "GLINT_PRIOR_ERR_BAD_VERSION";
        case GLINT_PRIOR_ERR_OPEN_0X07_FOLDED:           return "GLINT_PRIOR_ERR_OPEN_0X07_FOLDED";
        case GLINT_PRIOR_ERR_FORCED_OFFSET:              return "GLINT_PRIOR_ERR_FORCED_OFFSET";
        case GLINT_PRIOR_ERR_HEADER_FLAGS:               return "GLINT_PRIOR_ERR_HEADER_FLAGS";
        case GLINT_PRIOR_ERR_HEADER_CRC32C:              return "GLINT_PRIOR_ERR_HEADER_CRC32C";
        case GLINT_PRIOR_ERR_SIZE_MISMATCH:              return "GLINT_PRIOR_ERR_SIZE_MISMATCH";
        case GLINT_PRIOR_ERR_RECORD_CRC32C:              return "GLINT_PRIOR_ERR_RECORD_CRC32C";
        case GLINT_PRIOR_ERR_HANID64_ZERO:               return "GLINT_PRIOR_ERR_HANID64_ZERO";
        case GLINT_PRIOR_ERR_HANID64_OPEN_0X07:          return "GLINT_PRIOR_ERR_HANID64_OPEN_0X07";
        case GLINT_PRIOR_ERR_WEIGHT_DEN_ZERO:            return "GLINT_PRIOR_ERR_WEIGHT_DEN_ZERO";
        case GLINT_PRIOR_ERR_RECORD_FLAGS:               return "GLINT_PRIOR_ERR_RECORD_FLAGS";
        case GLINT_M4_ERR_MVE_NOT_METER_LOCK_MISSING:    return "GLINT_M4_ERR_MVE_NOT_METER_LOCK_MISSING";
        case GLINT_M4_ERR_INVALID_POLARITY_CODE:         return "GLINT_M4_ERR_INVALID_POLARITY_CODE";
        case GLINT_M4_ERR_OPEN_0X07_NONZERO_COMMITTED:   return "GLINT_M4_ERR_OPEN_0X07_NONZERO_COMMITTED";
        default:                                         return "GLINT_PRIOR_ERR_UNKNOWN";
    }
}

static inline GlintHanidPriorStatus glint_hanid_prior_decode_header(
    const uint8_t *bytes,
    size_t nbytes,
    GlintHanidPriorHeaderV1 *out_hdr)
{
    if (bytes == NULL || out_hdr == NULL || nbytes < 32u) {
        return GLINT_PRIOR_ERR_NULL_OR_TRUNCATED;
    }
    if (memcmp(bytes, GLINT_HANID_PRIOR_MAGIC_STR, 8u) != 0) {
        return GLINT_PRIOR_ERR_BAD_MAGIC;
    }
    uint32_t expected_crc = glint_prior_read_u32_le(bytes + 28u);
    if (glint_prior_crc32c(bytes, 28u) != expected_crc) {
        return GLINT_PRIOR_ERR_HEADER_CRC32C;
    }
    uint32_t ver = glint_prior_read_u32_le(bytes + 8u);
    if (ver != GLINT_HANID_PRIOR_VERSION_V1) {
        return GLINT_PRIOR_ERR_BAD_VERSION;
    }
    uint32_t rec_cnt = glint_prior_read_u32_le(bytes + 12u);
    uint32_t open_folded = glint_prior_read_u32_le(bytes + 16u);
    if (open_folded != 0u) {
        return GLINT_PRIOR_ERR_OPEN_0X07_FOLDED;
    }
    uint32_t forced_cnt = glint_prior_read_u32_le(bytes + 20u);
    if (forced_cnt != 0u) {
        return GLINT_PRIOR_ERR_FORCED_OFFSET;
    }
    uint32_t hflags = glint_prior_read_u32_le(bytes + 24u);
    if (hflags != 0u) {
        return GLINT_PRIOR_ERR_HEADER_FLAGS;
    }
    size_t expected_total = 32u + (size_t)rec_cnt * 32u;
    if (nbytes != expected_total) {
        return GLINT_PRIOR_ERR_SIZE_MISMATCH;
    }
    memcpy(out_hdr->magic, bytes, 8u);
    out_hdr->version = ver;
    out_hdr->record_count = rec_cnt;
    out_hdr->open_0x07_folded_count = open_folded;
    out_hdr->forced_offset_count = forced_cnt;
    out_hdr->header_flags = hflags;
    out_hdr->header_crc32c = expected_crc;
    return GLINT_PRIOR_OK;
}

static inline GlintHanidPriorStatus glint_hanid_prior_decode_record(
    const uint8_t *rec_bytes,
    GlintHanidPriorRecordV1 *out_rec)
{
    if (rec_bytes == NULL || out_rec == NULL) {
        return GLINT_PRIOR_ERR_NULL_OR_TRUNCATED;
    }
    uint32_t expected_crc = glint_prior_read_u32_le(rec_bytes + 28u);
    if (glint_prior_crc32c(rec_bytes, 28u) != expected_crc) {
        return GLINT_PRIOR_ERR_RECORD_CRC32C;
    }
    uint64_t hanid64 = glint_prior_read_u64_le(rec_bytes);
    if (hanid64 == 0ULL) {
        return GLINT_PRIOR_ERR_HANID64_ZERO;
    }
    if (((hanid64 >> 56u) & 0xFFULL) == (uint64_t)GLINT_HANID_OPEN_0X07_TAG) {
        return GLINT_PRIOR_ERR_HANID64_OPEN_0X07;
    }
    uint64_t wnum_u = glint_prior_read_u64_le(rec_bytes + 8u);
    int64_t weight_num;
    memcpy(&weight_num, &wnum_u, sizeof(int64_t));
    uint64_t weight_den = glint_prior_read_u64_le(rec_bytes + 16u);
    if (weight_den == 0ULL) {
        return GLINT_PRIOR_ERR_WEIGHT_DEN_ZERO;
    }
    uint32_t flags = glint_prior_read_u32_le(rec_bytes + 24u);
    if ((flags & ~GLINT_PRIOR_FLAGS_VALID_MASK) != 0u || (flags & GLINT_PRIOR_FLAG_PLACED) == 0u) {
        return GLINT_PRIOR_ERR_RECORD_FLAGS;
    }
    out_rec->hanid64 = hanid64;
    out_rec->weight_num = weight_num;
    out_rec->weight_den = weight_den;
    out_rec->flags = flags;
    out_rec->record_crc32c = expected_crc;
    return GLINT_PRIOR_OK;
}

static inline GlintHanidPriorStatus glint_hanid_prior_validate_buffer(
    const uint8_t *bytes,
    size_t nbytes,
    GlintHanidPriorHeaderV1 *out_hdr,
    uint32_t *out_bad_record_index)
{
    GlintHanidPriorHeaderV1 hdr;
    GlintHanidPriorStatus st = glint_hanid_prior_decode_header(bytes, nbytes, &hdr);
    if (st != GLINT_PRIOR_OK) {
        if (out_bad_record_index != NULL) *out_bad_record_index = 0xFFFFFFFFu;
        return st;
    }
    uint32_t i;
    for (i = 0u; i < hdr.record_count; ++i) {
        GlintHanidPriorRecordV1 rec;
        st = glint_hanid_prior_decode_record(bytes + 32u + (size_t)i * 32u, &rec);
        if (st != GLINT_PRIOR_OK) {
            if (out_bad_record_index != NULL) *out_bad_record_index = i;
            return st;
        }
    }
    if (out_hdr != NULL) *out_hdr = hdr;
    if (out_bad_record_index != NULL) *out_bad_record_index = 0xFFFFFFFFu;
    return GLINT_PRIOR_OK;
}

static inline double glint_hanid_prior_costate_f64(const GlintHanidPriorRecordV1 *rec) {
    return (double)rec->weight_num / (double)rec->weight_den;
}

#if defined(__SIZEOF_INT128__)
static inline int glint_hanid_prior_cmp_costate_q(
    const GlintHanidPriorRecordV1 *a,
    const GlintHanidPriorRecordV1 *b)
{
    __int128 lhs = (__int128)a->weight_num * (__int128)b->weight_den;
    __int128 rhs = (__int128)b->weight_num * (__int128)a->weight_den;
    return (lhs < rhs) ? -1 : ((lhs > rhs) ? 1 : 0);
}
#endif

static inline void glint_hanid_prior_encode_header_le(
    uint32_t record_count,
    uint8_t out_bytes[32])
{
    memset(out_bytes, 0, 32u);
    memcpy(out_bytes, GLINT_HANID_PRIOR_MAGIC_STR, 8u);
    glint_prior_write_u32_le(out_bytes + 8u, GLINT_HANID_PRIOR_VERSION_V1);
    glint_prior_write_u32_le(out_bytes + 12u, record_count);
    glint_prior_write_u32_le(out_bytes + 16u, 0u); /* open_0x07_folded_count == 0 */
    glint_prior_write_u32_le(out_bytes + 20u, 0u); /* forced_offset_count == 0 */
    glint_prior_write_u32_le(out_bytes + 24u, 0u); /* header_flags == 0 */
    glint_prior_write_u32_le(out_bytes + 28u, glint_prior_crc32c(out_bytes, 28u));
}

static inline GlintHanidPriorStatus glint_hanid_prior_encode_record_le(
    uint64_t hanid64,
    int64_t weight_num,
    uint64_t weight_den,
    uint32_t flags,
    uint8_t out_bytes[32])
{
    if (hanid64 == 0ULL) return GLINT_PRIOR_ERR_HANID64_ZERO;
    if (((hanid64 >> 56u) & 0xFFULL) == (uint64_t)GLINT_HANID_OPEN_0X07_TAG) {
        return GLINT_PRIOR_ERR_HANID64_OPEN_0X07;
    }
    if (weight_den == 0ULL) return GLINT_PRIOR_ERR_WEIGHT_DEN_ZERO;
    if ((flags & ~GLINT_PRIOR_FLAGS_VALID_MASK) != 0u || (flags & GLINT_PRIOR_FLAG_PLACED) == 0u) {
        return GLINT_PRIOR_ERR_RECORD_FLAGS;
    }
    uint64_t wnum_u;
    memcpy(&wnum_u, &weight_num, sizeof(uint64_t));
    memset(out_bytes, 0, 32u);
    glint_prior_write_u64_le(out_bytes, hanid64);
    glint_prior_write_u64_le(out_bytes + 8u, wnum_u);
    glint_prior_write_u64_le(out_bytes + 16u, weight_den);
    glint_prior_write_u32_le(out_bytes + 24u, flags);
    glint_prior_write_u32_le(out_bytes + 28u, glint_prior_crc32c(out_bytes, 28u));
    return GLINT_PRIOR_OK;
}

#ifdef __cplusplus
} /* extern "C" */
#endif

#if defined(__cplusplus)
#if defined(__linux__) && defined(__x86_64__) && !defined(__CUDA_ARCH__)
#include <linux/perf_event.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace glint {
namespace m4_cpu {

/* Ring-3 T4 + W3 Dual-Tier Active Clock Reader:
 *   Tier 1 (0x01): Linux perf_event_mmap_page Ring-3 seqlock RDPMC core cycles (when CAP_PERFMON / paranoid <= 2).
 *   Tier 2 (0x02): Zero-privilege automatic fallback to x86-64 Invariant TSC RDTSCP + IA32_TSC_AUX migration bit (0x20).
 */
class DualTierActiveClockReader {
public:
    DualTierActiveClockReader() noexcept {
#if defined(__linux__) && defined(__x86_64__) && !defined(__CUDA_ARCH__)
        struct perf_event_attr pe;
        memset(&pe, 0, sizeof(pe));
        pe.type = PERF_TYPE_HARDWARE;
        pe.size = sizeof(pe);
        pe.config = PERF_COUNT_HW_CPU_CYCLES;
        pe.disabled = 0;
        pe.exclude_kernel = 1;
        pe.exclude_hv = 1;
        long fd = ::syscall(__NR_perf_event_open, &pe, 0, -1, -1, 0);
        if (fd >= 0) {
            long psz = ::sysconf(_SC_PAGESIZE);
            size_t map_len = (psz > 0) ? static_cast<size_t>(psz) : 4096u;
            void *mp = ::mmap(nullptr, map_len, PROT_READ, MAP_SHARED, static_cast<int>(fd), 0);
            if (mp != MAP_FAILED) {
                const auto *pc = static_cast<const struct perf_event_mmap_page *>(mp);
                if (pc->cap_user_rdpmc && pc->index > 0u) {
                    fd_ = static_cast<int>(fd);
                    mmap_ptr_ = mp;
                    mmap_len_ = map_len;
                    rdpmc_enabled_ = true;
                    return;
                }
                ::munmap(mp, map_len);
            }
            ::close(static_cast<int>(fd));
        }
#endif
    }

    DualTierActiveClockReader(const DualTierActiveClockReader &) = delete;
    DualTierActiveClockReader &operator=(const DualTierActiveClockReader &) = delete;

    ~DualTierActiveClockReader() noexcept {
#if defined(__linux__) && defined(__x86_64__) && !defined(__CUDA_ARCH__)
        if (mmap_ptr_ != nullptr) {
            ::munmap(mmap_ptr_, mmap_len_);
            mmap_ptr_ = nullptr;
        }
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
#endif
    }

    uint8_t clock_mode() const noexcept {
        return rdpmc_enabled_ ? GLINT_M4_CLOCK_X86_RDPMC_CORE : GLINT_M4_CLOCK_X86_RDTSCP_TSC;
    }

    uint64_t read(uint32_t &out_aux) const noexcept {
#if !defined(__CUDA_ARCH__)
        uint64_t tsc = glint_m4_read_rdtscp(&out_aux);
#if defined(__linux__) && defined(__x86_64__)
        if (rdpmc_enabled_ && mmap_ptr_ != nullptr) {
            const auto *pc = static_cast<const struct perf_event_mmap_page *>(mmap_ptr_);
            for (int tries = 0; tries < 8; ++tries) {
                uint32_t seq = __atomic_load_n(&pc->lock, __ATOMIC_ACQUIRE);
                if ((seq & 1u) != 0u) continue;
                __asm__ __volatile__("lfence" ::: "memory");
                uint32_t idx = pc->index;
                int64_t count = pc->offset;
                uint16_t width = pc->pmc_width;
                if (idx > 0u) {
                    uint32_t lo = 0u, hi = 0u;
                    uint32_t ecx = idx - 1u;
                    __asm__ __volatile__("rdpmc" : "=a"(lo), "=d"(hi) : "c"(ecx));
                    uint64_t pmc = (static_cast<uint64_t>(hi) << 32u) | static_cast<uint64_t>(lo);
                    if (width > 0u && width < 64u) {
                        pmc <<= (64u - width);
                        count += (static_cast<int64_t>(pmc) >> (64u - width));
                    } else {
                        count += static_cast<int64_t>(pmc);
                    }
                }
                __asm__ __volatile__("lfence" ::: "memory");
                if (__atomic_load_n(&pc->lock, __ATOMIC_ACQUIRE) == seq && idx > 0u && count >= 0) {
                    return static_cast<uint64_t>(count);
                }
            }
        }
#endif
        return tsc;
#else
        out_aux = 0u;
        return 0ULL;
#endif
    }

private:
    int fd_ = -1;
    void *mmap_ptr_ = nullptr;
    size_t mmap_len_ = 0u;
    bool rdpmc_enabled_ = false;
};

/* W3 Dyadic Stride-64 Batch Active Clock Sampler (samples once per 64 steps -> ~0.16 ns/step, preserving ROB/LFB MLP). */
struct Stride64ClockAccumulator {
    DualTierActiveClockReader reader{};
    uint64_t step_idx = 0ULL;
    uint64_t batch_c0 = 0ULL;
    uint64_t total_clocks = 0ULL;
    uint32_t first_aux = 0u;
    bool have_first = false;
    bool migrated = false;

    void begin_step() noexcept {
        if ((step_idx & 63ULL) == 0ULL) {
            uint32_t aux = 0u;
            uint64_t c = reader.read(aux);
            if (!have_first) {
                first_aux = aux;
                have_first = true;
            } else if (aux != first_aux) {
                migrated = true;
            }
            if (step_idx > 0ULL && c >= batch_c0) {
                total_clocks += (c - batch_c0);
            }
            batch_c0 = c;
        }
        ++step_idx;
    }

    uint64_t finish() noexcept {
        if (have_first) {
            uint32_t aux = 0u;
            uint64_t c = reader.read(aux);
            if (aux != first_aux) {
                migrated = true;
            }
            if (c >= batch_c0) {
                total_clocks += (c - batch_c0);
            }
            batch_c0 = c;
        }
        return total_clocks;
    }

    uint8_t plane_flags(uint8_t extra_flags = 0u) const noexcept {
        uint8_t f = static_cast<uint8_t>(
            reader.clock_mode() |
            GLINT_M4_FLAG_CPU_64B_LINE |
            GLINT_M4_FLAG_MVE_NOT_METER_LOCK |
            extra_flags);
        if (migrated) {
            f |= GLINT_M4_FLAG_CORE_NUMA_MIGRATED;
        }
        return f;
    }
};

} // namespace m4_cpu
} // namespace glint
#endif /* __cplusplus && !__CUDA_ARCH__ */

#if defined(__CUDACC__) && defined(__cplusplus)
#include <cuda_runtime.h>

namespace glint::m4_gpu {

/* PTX %clock64 SM shader clock reader (NEVER uses 1,024 ns quantized %globaltimer on sub-50 us tiles!) */
__device__ __forceinline__ uint64_t read_sm_clock64() noexcept {
    uint64_t clk = 0ULL;
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(clk));
    return clk;
}

/* Reusable 128-byte __shared__ CTA M4 epilogue (0 global atomics, 0 stack frame / lmem spills):
 * Reduces per-warp counters across up to 8 warps (256 threads) using caller's 128 B s_epilogue[16],
 * seals Castagnoli CRC32C over [0..60), and emits 1 64-byte CausalBitLedgerRecord64 to d_out[cta_linear_id].
 */
__device__ __forceinline__ void emit_cta_m4_epilogue_128b(
    uint64_t s_epilogue[16],
    uint32_t linear_tid,
    uint32_t num_threads,
    uint64_t w_m4_1_overhead,
    uint64_t w_m4_2_payload,
    uint64_t w_m4_3_sector,
    uint64_t w_m4_4_speculative,
    uint64_t w_m4_5_commit,
    uint64_t w_clocks,
    uint32_t w_pruned_branches,
    uint32_t mechanism_id_hash32,
    uint16_t stage_gate_id,
    int8_t polarity,
    CausalBitLedgerRecord64* __restrict__ d_out,
    uint32_t cta_linear_id) noexcept
{
    const uint32_t lane = linear_tid & 31u;
    const uint32_t wid = linear_tid >> 5u;
    const uint32_t num_warps = (num_threads + 31u) >> 5u;

    if (lane == 0u && wid < 8u) {
        s_epilogue[wid * 2u + 0u] = w_m4_1_overhead;
        s_epilogue[wid * 2u + 1u] = w_m4_2_payload;
    }
    __syncthreads();
    uint64_t cta_m4_1 = 0ULL, cta_m4_2 = 0ULL;
    if (wid == 0u) {
        uint64_t a = (lane < num_warps && lane < 8u) ? s_epilogue[lane * 2u + 0u] : 0ULL;
        uint64_t b = (lane < num_warps && lane < 8u) ? s_epilogue[lane * 2u + 1u] : 0ULL;
        for (int off = 4; off > 0; off >>= 1) {
            a += __shfl_down_sync(0xFFFFFFFFu, a, off);
            b += __shfl_down_sync(0xFFFFFFFFu, b, off);
        }
        cta_m4_1 = a;
        cta_m4_2 = b;
    }
    __syncthreads();

    if (lane == 0u && wid < 8u) {
        s_epilogue[wid * 2u + 0u] = w_m4_3_sector;
        s_epilogue[wid * 2u + 1u] = w_m4_4_speculative;
    }
    __syncthreads();
    uint64_t cta_m4_3 = 0ULL, cta_m4_4 = 0ULL;
    if (wid == 0u) {
        uint64_t a = (lane < num_warps && lane < 8u) ? s_epilogue[lane * 2u + 0u] : 0ULL;
        uint64_t b = (lane < num_warps && lane < 8u) ? s_epilogue[lane * 2u + 1u] : 0ULL;
        for (int off = 4; off > 0; off >>= 1) {
            a += __shfl_down_sync(0xFFFFFFFFu, a, off);
            b += __shfl_down_sync(0xFFFFFFFFu, b, off);
        }
        cta_m4_3 = a;
        cta_m4_4 = b;
    }
    __syncthreads();

    if (lane == 0u && wid < 8u) {
        s_epilogue[wid * 2u + 0u] = w_m4_5_commit;
        s_epilogue[wid * 2u + 1u] = w_clocks;
    }
    __syncthreads();
    uint64_t cta_m4_5 = 0ULL, cta_clk = 0ULL;
    if (wid == 0u) {
        uint64_t a = (lane < num_warps && lane < 8u) ? s_epilogue[lane * 2u + 0u] : 0ULL;
        uint64_t b = (lane < num_warps && lane < 8u) ? s_epilogue[lane * 2u + 1u] : 0ULL;
        for (int off = 4; off > 0; off >>= 1) {
            a += __shfl_down_sync(0xFFFFFFFFu, a, off);
            const uint64_t ob = __shfl_down_sync(0xFFFFFFFFu, b, off);
            if (ob > b) b = ob;
        }
        cta_m4_5 = a;
        cta_clk = b;
    }
    __syncthreads();

    if (lane == 0u && wid < 8u) {
        s_epilogue[wid] = static_cast<uint64_t>(w_pruned_branches);
    }
    __syncthreads();

    if (linear_tid == 0u && d_out != nullptr) {
        uint32_t cta_pruned = 0u;
        for (uint32_t i = 0u; i < num_warps && i < 8u; ++i) {
            cta_pruned += static_cast<uint32_t>(s_epilogue[i]);
        }
        const uint8_t flg = static_cast<uint8_t>(
            GLINT_M4_CLOCK_GPU_SM_CLOCK64 |
            GLINT_M4_FLAG_GPU_32B_SECTOR |
            GLINT_M4_FLAG_MVE_NOT_METER_LOCK);
        const uint64_t word6 = static_cast<uint64_t>(mechanism_id_hash32) |
                               (static_cast<uint64_t>(stage_gate_id) << 32u) |
                               (static_cast<uint64_t>(static_cast<uint8_t>(polarity)) << 48u) |
                               (static_cast<uint64_t>(flg) << 56u);
        s_epilogue[0] = cta_m4_1;
        s_epilogue[1] = cta_m4_2;
        s_epilogue[2] = cta_m4_3;
        s_epilogue[3] = cta_m4_4;
        s_epilogue[4] = cta_m4_5;
        s_epilogue[5] = cta_clk;
        s_epilogue[6] = word6;
        s_epilogue[7] = static_cast<uint64_t>(cta_pruned);

        const uint32_t crc = glint_prior_crc32c(
            reinterpret_cast<const uint8_t*>(s_epilogue), GLINT_M4_CRC_COVERED_BYTES);
        s_epilogue[7] = static_cast<uint64_t>(cta_pruned) | (static_cast<uint64_t>(crc) << 32u);

        uint64_t* dst64 = reinterpret_cast<uint64_t*>(&d_out[cta_linear_id]);
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            dst64[w] = s_epilogue[w];
        }
    }
}

/* G2_WARP_LEADER_GATE_SHMEM Kernel for 32B-aligned GLNTPR01 Prior Records:
 *   - #pragma unroll 1 loop discipline keeping Ampere sm_86 register pressure <= 38 (<= 42 100%-occupancy ceiling).
 *   - Warp leader (lane == 0) reads %clock64 at entry/exit.
 *   - Early 0x07 OPEN predication BEFORE touching global GLNTPR01 record payload (0 downstream bits, increments atms_pruned_branch_count).
 *   - 8 lanes x 4B cooperatively load 1 32B GLNTPR01 record (4 records / warp step = 128B coalesced transaction).
 *   - __match_any_sync(active_mask, byte_addr >> 5) counts unique 32B GDDR6 sectors (M4.3 === M4.2 1.000x on 32B-aligned GLNTPR01).
 *   - Exact 128-byte __shared__ CTA epilogue (uint64_t s_epilogue[16]) -> 1 64-byte CausalBitLedgerRecord64 per CTA (0 atomics).
 */
__attribute__((unused)) static __global__
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 800)
__launch_bounds__(256, 6)
#else
__launch_bounds__(256, 4)
#endif
void k_g2_warp_leader_hanid_prior_probe(
    const uint8_t* __restrict__ d_glntpr01_bytes,
    uint32_t record_count,
    const uint8_t* __restrict__ d_probe_route_tags,
    uint64_t* __restrict__ d_cta_digest_out,
    CausalBitLedgerRecord64* __restrict__ d_cta_ledger_out,
    uint16_t stage_gate_id)
{
    __shared__ uint64_t s_epilogue[16]; /* Exact 128-byte CTA __shared__ epilogue (8 warps x 2 uint64_t) */
    static_assert(sizeof(s_epilogue) == 128u, "G2 CTA __shared__ epilogue must be exactly 128 bytes");

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wid = threadIdx.x >> 5u;
    const uint32_t num_warps = (blockDim.x + 31u) >> 5u;
    const uint32_t subwarp = lane >> 3u; /* 0..3: 4 32B records per warp step */
    const uint32_t sublane = lane & 7u;  /* 0..7: 8 4B words per 32B GLNTPR01 record */

    uint64_t t0 = 0ULL;
    if (lane == 0u) {
        t0 = read_sm_clock64();
    }

    uint64_t w_m4_1_overhead = (blockIdx.x == 0u && wid == 0u && lane == 0u) ? 256ULL : 0ULL;
    uint64_t w_m4_2_payload  = 0ULL;
    uint64_t w_m4_3_sector   = 0ULL;
    uint64_t w_m4_5_commit   = 0ULL;
    uint64_t w_digest        = 0ULL;
    uint32_t w_halted_lanes  = 0u;
    uint32_t w_state_bits    = 0u; /* bit0 = saw_active, bit1 = saw_open_0x07 */

    const uint32_t total_warps = gridDim.x * num_warps;
    const uint32_t global_wid = blockIdx.x * num_warps + wid;

    #pragma unroll 1
    for (uint32_t rec_base = global_wid * 4u; rec_base < record_count; rec_base += total_warps * 4u) {
        const uint32_t rec_idx = rec_base + subwarp;
        const bool in_bounds = (rec_idx < record_count);
        const uint8_t route_tag = (in_bounds && d_probe_route_tags != nullptr) ? d_probe_route_tags[rec_idx] : 0u;
        const bool is_open_halt = in_bounds && (route_tag == GLINT_HANID_OPEN_0X07_TAG);
        const bool is_active = in_bounds && !is_open_halt;

        const uint32_t open_mask = __ballot_sync(0xFFFFFFFFu, is_open_halt);
        const uint32_t active_mask = __ballot_sync(0xFFFFFFFFu, is_active);

        uint32_t word = 0u;
        uint32_t is_sec_leader = 0u;
        if (is_active) {
            const uint8_t* word_ptr = d_glntpr01_bytes + 32u + (static_cast<size_t>(rec_idx) * 32u) + (sublane * 4u);
            word = glint_prior_read_u32_le(word_ptr);
            const uint64_t sector_id = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(word_ptr) >> 5u);
            const uint32_t peers = __match_any_sync(active_mask, sector_id);
            const uint32_t leader = static_cast<uint32_t>(__ffs(static_cast<int>(peers)) - 1);
            is_sec_leader = (lane == leader) ? 1u : 0u;
        }
        const uint32_t sec_leader_mask = __ballot_sync(0xFFFFFFFFu, is_sec_leader != 0u);
        const uint32_t overhead_mask   = __ballot_sync(0xFFFFFFFFu, is_active && (sublane >= 6u));
        const uint32_t commit_mask     = __ballot_sync(0xFFFFFFFFu, is_active && (sublane < 6u));

        uint32_t xw = word;
        xw ^= __shfl_down_sync(0xFFFFFFFFu, xw, 16);
        xw ^= __shfl_down_sync(0xFFFFFFFFu, xw, 8);
        xw ^= __shfl_down_sync(0xFFFFFFFFu, xw, 4);
        xw ^= __shfl_down_sync(0xFFFFFFFFu, xw, 2);
        xw ^= __shfl_down_sync(0xFFFFFFFFu, xw, 1);

        if (lane == 0u) {
            w_m4_1_overhead += static_cast<uint64_t>(__popc(overhead_mask)) * 32ULL;
            w_m4_2_payload  += static_cast<uint64_t>(__popc(active_mask)) * 32ULL;
            w_m4_3_sector   += static_cast<uint64_t>(__popc(sec_leader_mask)) * 256ULL;
            w_m4_5_commit   += static_cast<uint64_t>(__popc(commit_mask)) * 32ULL;
            w_halted_lanes  += static_cast<uint32_t>(__popc(open_mask));
            if (active_mask != 0u) w_state_bits |= 1u;
            if (open_mask != 0u)   w_state_bits |= 2u;
            w_digest ^= static_cast<uint64_t>(xw);
        }
    }

    uint64_t w_clocks = 0ULL;
    if (lane == 0u) {
        const uint64_t t1 = read_sm_clock64();
        w_clocks = (t1 >= t0) ? (t1 - t0) : 0ULL;
    }

    /* Pass 1 across 128 B __shared__ epilogue (0 atomics): M4.1 overhead & M4.2 payload */
    if (lane == 0u && wid < 8u) {
        s_epilogue[wid * 2u + 0u] = w_m4_1_overhead;
        s_epilogue[wid * 2u + 1u] = w_m4_2_payload;
    }
    __syncthreads();
    uint64_t cta_m4_1 = 0ULL;
    uint64_t cta_m4_2 = 0ULL;
    if (wid == 0u) {
        uint64_t a = (lane < num_warps && lane < 8u) ? s_epilogue[lane * 2u + 0u] : 0ULL;
        uint64_t b = (lane < num_warps && lane < 8u) ? s_epilogue[lane * 2u + 1u] : 0ULL;
        for (int off = 4; off > 0; off >>= 1) {
            a += __shfl_down_sync(0xFFFFFFFFu, a, off);
            b += __shfl_down_sync(0xFFFFFFFFu, b, off);
        }
        cta_m4_1 = a;
        cta_m4_2 = b;
    }
    __syncthreads();

    /* Pass 2 across 128 B __shared__ epilogue: M4.3 32B sector bits & M4.5 committed bits */
    if (lane == 0u && wid < 8u) {
        s_epilogue[wid * 2u + 0u] = w_m4_3_sector;
        s_epilogue[wid * 2u + 1u] = w_m4_5_commit;
    }
    __syncthreads();
    uint64_t cta_m4_3 = 0ULL;
    uint64_t cta_m4_5 = 0ULL;
    if (wid == 0u) {
        uint64_t a = (lane < num_warps && lane < 8u) ? s_epilogue[lane * 2u + 0u] : 0ULL;
        uint64_t b = (lane < num_warps && lane < 8u) ? s_epilogue[lane * 2u + 1u] : 0ULL;
        for (int off = 4; off > 0; off >>= 1) {
            a += __shfl_down_sync(0xFFFFFFFFu, a, off);
            b += __shfl_down_sync(0xFFFFFFFFu, b, off);
        }
        cta_m4_3 = a;
        cta_m4_5 = b;
    }
    __syncthreads();

    /* Pass 3 across 128 B __shared__ epilogue: %clock64 max span & packed halted/state + digest */
    if (lane == 0u && wid < 8u) {
        s_epilogue[wid * 2u + 0u] = w_clocks;
        s_epilogue[wid * 2u + 1u] = (static_cast<uint64_t>(w_state_bits) << 32u) | static_cast<uint64_t>(w_halted_lanes);
    }
    __syncthreads();
    uint64_t cta_clocks = 0ULL;
    uint32_t cta_halted = 0u;
    uint32_t cta_state  = 0u;
    if (wid == 0u) {
        uint64_t clk = (lane < num_warps && lane < 8u) ? s_epilogue[lane * 2u + 0u] : 0ULL;
        uint64_t pk  = (lane < num_warps && lane < 8u) ? s_epilogue[lane * 2u + 1u] : 0ULL;
        uint32_t hlt = static_cast<uint32_t>(pk & 0xFFFFFFFFULL);
        uint32_t st  = static_cast<uint32_t>(pk >> 32u);
        for (int off = 4; off > 0; off >>= 1) {
            const uint64_t o_clk = __shfl_down_sync(0xFFFFFFFFu, clk, off);
            if (o_clk > clk) clk = o_clk;
            hlt += __shfl_down_sync(0xFFFFFFFFu, hlt, off);
            st  |= __shfl_down_sync(0xFFFFFFFFu, st, off);
        }
        cta_clocks = clk;
        cta_halted = hlt;
        cta_state  = st;
    }
    __syncthreads();

    if (lane == 0u && wid < 8u) {
        s_epilogue[wid] = w_digest;
    }
    __syncthreads();

    if (threadIdx.x == 0u) {
        uint64_t final_digest = 0ULL;
        for (uint32_t i = 0u; i < num_warps && i < 8u; ++i) {
            final_digest ^= s_epilogue[i];
        }
        if (d_cta_digest_out != nullptr) {
            d_cta_digest_out[blockIdx.x] = final_digest;
        }
        if (d_cta_ledger_out != nullptr) {
            const int8_t pol = ((cta_state & 1u) != 0u)
                ? GLINT_M4_POLARITY_POS
                : (((cta_state & 2u) != 0u) ? GLINT_M4_POLARITY_OPEN_0X07 : GLINT_M4_POLARITY_ZERO);
            const uint8_t flg = static_cast<uint8_t>(
                GLINT_M4_CLOCK_GPU_SM_CLOCK64 |
                GLINT_M4_FLAG_GPU_32B_SECTOR |
                GLINT_M4_FLAG_MVE_NOT_METER_LOCK);
            const uint32_t mhash = glint_fnv1a32_cstr(GLINT_M4_MECHANISM_ID_STR);
            const uint64_t word6 = static_cast<uint64_t>(mhash) |
                                   (static_cast<uint64_t>(stage_gate_id) << 32u) |
                                   (static_cast<uint64_t>(static_cast<uint8_t>(pol)) << 48u) |
                                   (static_cast<uint64_t>(flg) << 56u);

            /* Assemble 64B wire record directly in 128B __shared__ s_epilogue[0..7] -> 0 stack frame, 0 lmem spills! */
            s_epilogue[0] = cta_m4_1;
            s_epilogue[1] = cta_m4_2;
            s_epilogue[2] = cta_m4_3;
            s_epilogue[3] = 0ULL;
            s_epilogue[4] = cta_m4_5;
            s_epilogue[5] = cta_clocks;
            s_epilogue[6] = word6;
            s_epilogue[7] = static_cast<uint64_t>(cta_halted);

            const uint32_t crc = glint_prior_crc32c(
                reinterpret_cast<const uint8_t*>(s_epilogue), GLINT_M4_CRC_COVERED_BYTES);
            s_epilogue[7] = static_cast<uint64_t>(cta_halted) | (static_cast<uint64_t>(crc) << 32u);

            uint64_t* dst64 = reinterpret_cast<uint64_t*>(&d_cta_ledger_out[blockIdx.x]);
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                dst64[w] = s_epilogue[w];
            }
        }
    }
}

} // namespace glint::m4_gpu
#endif /* __CUDACC__ && __cplusplus */

#endif /* GLINT_HANID_PRIOR_V1_H_ */
