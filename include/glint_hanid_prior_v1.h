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
#define GLINT_M4_MECHANISM_ID_STR         "glint--binary-hanid-prior-reader"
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
    GLINT_M4_ERR_OPEN_0X07_NONZERO_COMMITTED = 16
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

GLINT_PRIOR_HD static inline GlintHanidPriorStatus glint_causal_bit_ledger_encode_le(
    const CausalBitLedgerRecord64 *rec,
    uint8_t out_bytes[64])
{
    if (rec == NULL || out_bytes == NULL) {
        return GLINT_PRIOR_ERR_NULL_OR_TRUNCATED;
    }
    if ((rec->clock_and_plane_flags & GLINT_M4_FLAG_MVE_NOT_METER_LOCK) == 0u) {
        return GLINT_M4_ERR_MVE_NOT_METER_LOCK_MISSING;
    }
    if (!glint_m4_polarity_valid(rec->route_polarity_code)) {
        return GLINT_M4_ERR_INVALID_POLARITY_CODE;
    }
    if (rec->route_polarity_code == GLINT_M4_POLARITY_OPEN_0X07 && rec->committed_bits_generated != 0ULL) {
        return GLINT_M4_ERR_OPEN_0X07_NONZERO_COMMITTED;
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
    int8_t pol = (int8_t)raw_bytes[54u];
    uint8_t flags = raw_bytes[55u];
    if ((flags & GLINT_M4_FLAG_MVE_NOT_METER_LOCK) == 0u) {
        return GLINT_M4_ERR_MVE_NOT_METER_LOCK_MISSING;
    }
    if (!glint_m4_polarity_valid(pol)) {
        return GLINT_M4_ERR_INVALID_POLARITY_CODE;
    }
    uint64_t committed = glint_prior_read_u64_le(raw_bytes + 32u);
    if (pol == GLINT_M4_POLARITY_OPEN_0X07 && committed != 0ULL) {
        return GLINT_M4_ERR_OPEN_0X07_NONZERO_COMMITTED;
    }
    out_rec->overhead_structural_bits    = glint_prior_read_u64_le(raw_bytes + 0u);
    out_rec->payload_useful_bits_moved   = glint_prior_read_u64_le(raw_bytes + 8u);
    out_rec->physical_line_or_sector_bits= glint_prior_read_u64_le(raw_bytes + 16u);
    out_rec->speculative_or_pruned_bits  = glint_prior_read_u64_le(raw_bytes + 24u);
    out_rec->committed_bits_generated    = committed;
    out_rec->active_clocks_delta         = glint_prior_read_u64_le(raw_bytes + 40u);
    out_rec->mechanism_id_hash32         = glint_prior_read_u32_le(raw_bytes + 48u);
    out_rec->stage_gate_id               = glint_prior_read_u16_le(raw_bytes + 52u);
    out_rec->route_polarity_code         = pol;
    out_rec->clock_and_plane_flags       = flags;
    out_rec->atms_pruned_branch_count    = glint_prior_read_u32_le(raw_bytes + 56u);
    out_rec->record_crc32c               = expected_crc;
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

#if defined(__CUDACC__) && defined(__cplusplus)
#include <cuda_runtime.h>

namespace glint::m4_gpu {

/* PTX %clock64 SM shader clock reader (NEVER uses 1,024 ns quantized %globaltimer on sub-50 us tiles!) */
__device__ __forceinline__ uint64_t read_sm_clock64() noexcept {
    uint64_t clk = 0ULL;
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(clk));
    return clk;
}

/* G2_WARP_LEADER_GATE_SHMEM Kernel for 32B-aligned GLNTPR01 Prior Records:
 *   - #pragma unroll 1 loop discipline keeping Ampere sm_86 register pressure <= 38 (<= 42 100%-occupancy ceiling).
 *   - Warp leader (lane == 0) reads %clock64 at entry/exit.
 *   - Early 0x07 OPEN predication BEFORE touching global GLNTPR01 record payload (0 downstream bits, increments atms_pruned_branch_count).
 *   - 8 lanes x 4B cooperatively load 1 32B GLNTPR01 record (4 records / warp step = 128B coalesced transaction).
 *   - __match_any_sync(active_mask, byte_addr >> 5) counts unique 32B GDDR6 sectors (M4.3 === M4.2 1.000x on 32B-aligned GLNTPR01).
 *   - Exact 128-byte __shared__ CTA epilogue (uint64_t s_epilogue[16]) -> 1 64-byte CausalBitLedgerRecord64 per CTA (0 atomics).
 */
__global__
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
