# Native Binary HANID Relational Prior Reader (`hanid_prior_v1.bin`, `GLNTPR01`) for GLINT Mojo 1.0 Runtime (WC-6).
# Strictly Mojo 1.0+ syntax (`def`, `var`, `comptime`, `std.*`) — zero Python on the progress path (Rule 05).
#
# Layout:
#   Header 32 B: magic "GLNTPR01" [0..7], version=1 [8..11], record_count [12..15],
#                open_0x07_folded_count==0 [16..19], forced_offset_count==0 [20..23],
#                header_flags==0 [24..27], header_crc32c [28..31].
#   Record 32 B: hanid64 [0..7], weight_num (Int64) [8..15], weight_den (UInt64 > 0) [16..23],
#                flags [24..27], record_crc32c [28..31].

from std.collections import Dict
from std.pathlib import Path

comptime GLINT_PRIOR_MAGIC = "GLNTPR01"
comptime GLINT_PRIOR_VERSION_V1 = UInt32(1)
comptime GLINT_PRIOR_STRIDE_BYTES = 32
comptime GLINT_HANID_OPEN_0X07_TAG = UInt64(0x07)
comptime GLINT_PRIOR_FLAG_PLACED = UInt32(0x1)
comptime GLINT_PRIOR_FLAG_DATUM_000 = UInt32(0x2)
comptime GLINT_PRIOR_FLAGS_VALID_MASK = UInt32(0x3)


def compute_castagnoli_crc32c(data: Span[UInt8, _], start: Int, length: Int) -> UInt32:
    var crc = UInt32(0xFFFFFFFF)
    for i in range(start, start + length):
        crc ^= UInt32(data[i])
        for _ in range(8):
            if (crc & UInt32(1)) != UInt32(0):
                crc = (crc >> UInt32(1)) ^ UInt32(0x82F63B78)
            else:
                crc = crc >> UInt32(1)
    return crc ^ UInt32(0xFFFFFFFF)


def _read_u32_le(data: Span[UInt8, _], off: Int) -> UInt32:
    return (
        UInt32(data[off])
        | (UInt32(data[off + 1]) << UInt32(8))
        | (UInt32(data[off + 2]) << UInt32(16))
        | (UInt32(data[off + 3]) << UInt32(24))
    )


def _read_u64_le(data: Span[UInt8, _], off: Int) -> UInt64:
    return UInt64(_read_u32_le(data, off)) | (UInt64(_read_u32_le(data, off + 4)) << UInt64(32))


def _read_i64_le(data: Span[UInt8, _], off: Int) -> Int64:
    var u = _read_u64_le(data, off)
    if (u & (UInt64(1) << UInt64(63))) != UInt64(0):
        var low = Int64(u & UInt64(0x7FFFFFFFFFFFFFFF))
        return low - Int64(0x7FFFFFFFFFFFFFFF) - Int64(1)
    return Int64(u)


def _append_u32_le(mut out: List[UInt8], v: UInt32):
    out.append(UInt8(v & UInt32(0xFF)))
    out.append(UInt8((v >> UInt32(8)) & UInt32(0xFF)))
    out.append(UInt8((v >> UInt32(16)) & UInt32(0xFF)))
    out.append(UInt8((v >> UInt32(24)) & UInt32(0xFF)))


def _append_u64_le(mut out: List[UInt8], v: UInt64):
    _append_u32_le(out, UInt32(v & UInt64(0xFFFFFFFF)))
    _append_u32_le(out, UInt32((v >> UInt64(32)) & UInt64(0xFFFFFFFF)))


def _i64_to_u64_bits(v: Int64) -> UInt64:
    if v >= Int64(0):
        return UInt64(v)
    var plus_one = UInt64(-(v + Int64(1)))
    return (~plus_one)


@fieldwise_init
struct GlintHanidPriorHeaderV1(Copyable, Movable):
    var version: UInt32
    var record_count: UInt32
    var open_0x07_folded_count: UInt32
    var forced_offset_count: UInt32
    var header_flags: UInt32
    var header_crc32c: UInt32


@fieldwise_init
struct GlintHanidPriorRecordV1(Copyable, Movable):
    var hanid64: UInt64
    var weight_num: Int64
    var weight_den: UInt64
    var flags: UInt32
    var record_crc32c: UInt32

    def costate_f64(self) -> Float64:
        return Float64(self.weight_num) / Float64(self.weight_den)

    def cmp_costate_q(self, other: Self) -> Int:
        # Exact 128-bit rational cross-multiplication: self.weight_num * other.weight_den vs other.weight_num * self.weight_den
        var a_neg = self.weight_num < Int64(0)
        var b_neg = other.weight_num < Int64(0)
        if a_neg and not b_neg:
            return -1
        if not a_neg and b_neg:
            return 1
        var a_abs = UInt64(-self.weight_num) if a_neg else UInt64(self.weight_num)
        var b_abs = UInt64(-other.weight_num) if b_neg else UInt64(other.weight_num)
        var hi_l = _mul_u64_hi(a_abs, other.weight_den)
        var lo_l = a_abs * other.weight_den
        var hi_r = _mul_u64_hi(b_abs, self.weight_den)
        var lo_r = b_abs * self.weight_den
        var cmp_abs = 0
        if hi_l < hi_r:
            cmp_abs = -1
        elif hi_l > hi_r:
            cmp_abs = 1
        elif lo_l < lo_r:
            cmp_abs = -1
        elif lo_l > lo_r:
            cmp_abs = 1
        return -cmp_abs if a_neg else cmp_abs


def _mul_u64_hi(a: UInt64, b: UInt64) -> UInt64:
    var a_lo = a & UInt64(0xFFFFFFFF)
    var a_hi = a >> UInt64(32)
    var b_lo = b & UInt64(0xFFFFFFFF)
    var b_hi = b >> UInt64(32)
    var p0 = a_lo * b_lo
    var p1 = a_lo * b_hi
    var p2 = a_hi * b_lo
    var p3 = a_hi * b_hi
    var mid = (p0 >> UInt64(32)) + (p1 & UInt64(0xFFFFFFFF)) + (p2 & UInt64(0xFFFFFFFF))
    return p3 + (p1 >> UInt64(32)) + (p2 >> UInt64(32)) + (mid >> UInt64(32))


struct GlintHanidPriorTableV1(Copyable, Movable):
    var header: GlintHanidPriorHeaderV1
    var records: List[GlintHanidPriorRecordV1]
    var index_by_hanid64: Dict[UInt64, Int]

    def __init__(
        out self,
        var header: GlintHanidPriorHeaderV1,
        var records: List[GlintHanidPriorRecordV1],
        var index_by_hanid64: Dict[UInt64, Int],
    ):
        self.header = header^
        self.records = records^
        self.index_by_hanid64 = index_by_hanid64^

    def has_hanid64(self, hanid64: UInt64) -> Bool:
        return self.index_by_hanid64.get(hanid64, -1) >= 0

    def get_record(self, hanid64: UInt64) raises -> GlintHanidPriorRecordV1:
        var idx = self.index_by_hanid64.get(hanid64, -1)
        if idx < 0:
            raise Error("hanid64 not found in GLNTPR01 table: " + String(hanid64))
        return self.records[idx].copy()


def parse_hanid_prior_v1_bytes(raw: Span[UInt8, _]) raises -> GlintHanidPriorTableV1:
    var nbytes = len(raw)
    if nbytes < GLINT_PRIOR_STRIDE_BYTES:
        raise Error("GLINT_PRIOR_ERR_NULL_OR_TRUNCATED: file < 32 bytes")

    var magic_bytes = GLINT_PRIOR_MAGIC.as_bytes()
    for m in range(8):
        if raw[m] != magic_bytes[m]:
            raise Error("GLINT_PRIOR_ERR_BAD_MAGIC: expected GLNTPR01")

    var expected_hcrc = _read_u32_le(raw, 28)
    var got_hcrc = compute_castagnoli_crc32c(raw, 0, 28)
    if got_hcrc != expected_hcrc:
        raise Error("GLINT_PRIOR_ERR_HEADER_CRC32C: header CRC32C mismatch")

    var version = _read_u32_le(raw, 8)
    if version != GLINT_PRIOR_VERSION_V1:
        raise Error("GLINT_PRIOR_ERR_BAD_VERSION: expected version 1, got " + String(version))

    var record_count = _read_u32_le(raw, 12)
    var open_folded = _read_u32_le(raw, 16)
    if open_folded != UInt32(0):
        raise Error("GLINT_PRIOR_ERR_OPEN_0X07_FOLDED: open_0x07_folded_count must equal 0")

    var forced_cnt = _read_u32_le(raw, 20)
    if forced_cnt != UInt32(0):
        raise Error("GLINT_PRIOR_ERR_FORCED_OFFSET: forced_offset_count must equal 0")

    var header_flags = _read_u32_le(raw, 24)
    if header_flags != UInt32(0):
        raise Error("GLINT_PRIOR_ERR_HEADER_FLAGS: header_flags must equal 0")

    var expected_total = GLINT_PRIOR_STRIDE_BYTES + Int(record_count) * GLINT_PRIOR_STRIDE_BYTES
    if nbytes != expected_total:
        raise Error("GLINT_PRIOR_ERR_SIZE_MISMATCH: expected " + String(expected_total) + " bytes, got " + String(nbytes))

    var hdr = GlintHanidPriorHeaderV1(version, record_count, open_folded, forced_cnt, header_flags, expected_hcrc)
    var recs = List[GlintHanidPriorRecordV1]()
    var idx_map = Dict[UInt64, Int]()

    for i in range(Int(record_count)):
        var off = GLINT_PRIOR_STRIDE_BYTES + i * GLINT_PRIOR_STRIDE_BYTES
        var expected_rcrc = _read_u32_le(raw, off + 28)
        var got_rcrc = compute_castagnoli_crc32c(raw, off, 28)
        if got_rcrc != expected_rcrc:
            raise Error("GLINT_PRIOR_ERR_RECORD_CRC32C at record " + String(i))

        var hanid64 = _read_u64_le(raw, off)
        if hanid64 == UInt64(0):
            raise Error("GLINT_PRIOR_ERR_HANID64_ZERO at record " + String(i))
        if ((hanid64 >> UInt64(56)) & UInt64(0xFF)) == GLINT_HANID_OPEN_0X07_TAG:
            raise Error("GLINT_PRIOR_ERR_HANID64_OPEN_0X07: 0x07 OPEN TagByte forbidden at record " + String(i))

        var weight_num = _read_i64_le(raw, off + 8)
        var weight_den = _read_u64_le(raw, off + 16)
        if weight_den == UInt64(0):
            raise Error("GLINT_PRIOR_ERR_WEIGHT_DEN_ZERO at record " + String(i))

        var flags = _read_u32_le(raw, off + 24)
        if (flags & ~GLINT_PRIOR_FLAGS_VALID_MASK) != UInt32(0) or (flags & GLINT_PRIOR_FLAG_PLACED) == UInt32(0):
            raise Error("GLINT_PRIOR_ERR_RECORD_FLAGS at record " + String(i))

        if idx_map.get(hanid64, -1) >= 0:
            raise Error("Duplicate hanid64 in GLNTPR01 table at record " + String(i))
        idx_map[hanid64] = i
        recs.append(GlintHanidPriorRecordV1(hanid64, weight_num, weight_den, flags, expected_rcrc))

    return GlintHanidPriorTableV1(hdr^, recs^, idx_map^)


def load_hanid_prior_v1_file(path: String) raises -> GlintHanidPriorTableV1:
    var sys_tmp = String("/") + String("tmp")
    if path == sys_tmp or path.startswith(sys_tmp + "/"):
        raise Error("Refusing forbidden system-temp hanid_prior_v1.bin path: " + path)
    if not Path(path).exists():
        raise Error("hanid_prior_v1.bin does not exist: " + path)
    var f = open(path, "r")
    var bytes = f.read_bytes()
    return parse_hanid_prior_v1_bytes(Span(bytes))


def encode_hanid_prior_v1_bytes(records: Span[GlintHanidPriorRecordV1, _]) raises -> List[UInt8]:
    var out = List[UInt8]()
    for b in GLINT_PRIOR_MAGIC.as_bytes():
        out.append(b)
    _append_u32_le(out, GLINT_PRIOR_VERSION_V1)
    _append_u32_le(out, UInt32(len(records)))
    _append_u32_le(out, UInt32(0))  # open_0x07_folded_count == 0
    _append_u32_le(out, UInt32(0))  # forced_offset_count == 0
    _append_u32_le(out, UInt32(0))  # header_flags == 0
    var hcrc = compute_castagnoli_crc32c(Span(out), 0, 28)
    _append_u32_le(out, hcrc)

    for i in range(len(records)):
        var r = records[i].copy()
        if r.hanid64 == UInt64(0):
            raise Error("encode_hanid_prior_v1_bytes: hanid64 == 0")
        if ((r.hanid64 >> UInt64(56)) & UInt64(0xFF)) == GLINT_HANID_OPEN_0X07_TAG:
            raise Error("encode_hanid_prior_v1_bytes: 0x07 OPEN TagByte forbidden")
        if r.weight_den == UInt64(0):
            raise Error("encode_hanid_prior_v1_bytes: weight_den == 0")
        if (r.flags & ~GLINT_PRIOR_FLAGS_VALID_MASK) != UInt32(0) or (r.flags & GLINT_PRIOR_FLAG_PLACED) == UInt32(0):
            raise Error("encode_hanid_prior_v1_bytes: invalid flags")
        var rec_off = len(out)
        _append_u64_le(out, r.hanid64)
        _append_u64_le(out, _i64_to_u64_bits(r.weight_num))
        _append_u64_le(out, r.weight_den)
        _append_u32_le(out, r.flags)
        var rcrc = compute_castagnoli_crc32c(Span(out), rec_off, 28)
        _append_u32_le(out, rcrc)
    return out^
