/* GLNTPR01 32-Byte Aligned Native Binary HANID Relational Prior Sidecar ABI (WC-6).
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
 */
#ifndef GLINT_HANID_PRIOR_V1_H_
#define GLINT_HANID_PRIOR_V1_H_

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
#define GLINT_PRIOR_STRUCT_ALIGN32 alignas(32)
#define GLINT_PRIOR_FIELD_ALIGN32
#define GLINT_PRIOR_ALIGNOF(T) alignof(T)
#define GLINT_PRIOR_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
extern "C" {
#else
#define GLINT_PRIOR_STRUCT_ALIGN32
#define GLINT_PRIOR_FIELD_ALIGN32 _Alignas(32)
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
    GLINT_PRIOR_ERR_RECORD_FLAGS = 13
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

GLINT_PRIOR_STATIC_ASSERT(sizeof(GlintHanidPriorHeaderV1) == 32u, "GlintHanidPriorHeaderV1 must be 32 bytes");
GLINT_PRIOR_STATIC_ASSERT(sizeof(GlintHanidPriorRecordV1) == 32u, "GlintHanidPriorRecordV1 must be 32 bytes");
GLINT_PRIOR_STATIC_ASSERT(GLINT_PRIOR_ALIGNOF(GlintHanidPriorHeaderV1) == 32u, "GlintHanidPriorHeaderV1 must be 32-byte aligned");
GLINT_PRIOR_STATIC_ASSERT(GLINT_PRIOR_ALIGNOF(GlintHanidPriorRecordV1) == 32u, "GlintHanidPriorRecordV1 must be 32-byte aligned");

static inline uint32_t glint_prior_crc32c(const uint8_t *data, size_t len) {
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

static inline uint32_t glint_prior_read_u32_le(const uint8_t *p) {
    return ((uint32_t)p[0]) |
           ((uint32_t)p[1] << 8u) |
           ((uint32_t)p[2] << 16u) |
           ((uint32_t)p[3] << 24u);
}

static inline uint64_t glint_prior_read_u64_le(const uint8_t *p) {
    return ((uint64_t)glint_prior_read_u32_le(p)) |
           (((uint64_t)glint_prior_read_u32_le(p + 4u)) << 32u);
}

static inline void glint_prior_write_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8u) & 0xFFu);
    p[2] = (uint8_t)((v >> 16u) & 0xFFu);
    p[3] = (uint8_t)((v >> 24u) & 0xFFu);
}

static inline void glint_prior_write_u64_le(uint8_t *p, uint64_t v) {
    glint_prior_write_u32_le(p, (uint32_t)(v & 0xFFFFFFFFULL));
    glint_prior_write_u32_le(p + 4u, (uint32_t)(v >> 32u));
}

static inline const char *glint_hanid_prior_status_str(GlintHanidPriorStatus st) {
    switch (st) {
        case GLINT_PRIOR_OK:                    return "GLINT_PRIOR_OK";
        case GLINT_PRIOR_ERR_NULL_OR_TRUNCATED: return "GLINT_PRIOR_ERR_NULL_OR_TRUNCATED";
        case GLINT_PRIOR_ERR_BAD_MAGIC:         return "GLINT_PRIOR_ERR_BAD_MAGIC";
        case GLINT_PRIOR_ERR_BAD_VERSION:       return "GLINT_PRIOR_ERR_BAD_VERSION";
        case GLINT_PRIOR_ERR_OPEN_0X07_FOLDED:  return "GLINT_PRIOR_ERR_OPEN_0X07_FOLDED";
        case GLINT_PRIOR_ERR_FORCED_OFFSET:     return "GLINT_PRIOR_ERR_FORCED_OFFSET";
        case GLINT_PRIOR_ERR_HEADER_FLAGS:      return "GLINT_PRIOR_ERR_HEADER_FLAGS";
        case GLINT_PRIOR_ERR_HEADER_CRC32C:     return "GLINT_PRIOR_ERR_HEADER_CRC32C";
        case GLINT_PRIOR_ERR_SIZE_MISMATCH:     return "GLINT_PRIOR_ERR_SIZE_MISMATCH";
        case GLINT_PRIOR_ERR_RECORD_CRC32C:     return "GLINT_PRIOR_ERR_RECORD_CRC32C";
        case GLINT_PRIOR_ERR_HANID64_ZERO:      return "GLINT_PRIOR_ERR_HANID64_ZERO";
        case GLINT_PRIOR_ERR_HANID64_OPEN_0X07: return "GLINT_PRIOR_ERR_HANID64_OPEN_0X07";
        case GLINT_PRIOR_ERR_WEIGHT_DEN_ZERO:   return "GLINT_PRIOR_ERR_WEIGHT_DEN_ZERO";
        case GLINT_PRIOR_ERR_RECORD_FLAGS:      return "GLINT_PRIOR_ERR_RECORD_FLAGS";
        default:                                return "GLINT_PRIOR_ERR_UNKNOWN";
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

#endif /* GLINT_HANID_PRIOR_V1_H_ */
