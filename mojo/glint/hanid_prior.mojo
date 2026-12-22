# Native Binary HANID Relational Prior Reader (`hanid_prior_v1.bin`, `GLNTPR01`)
# + Schema M4 64-Byte `CausalBitLedgerRecord64` for GLINT Mojo 1.0 Runtime (WC-6 + M4).
# Strictly Mojo 1.0+ syntax (`def`, `var`, `comptime`, `std.*`) — zero Python on the progress path (Rule 05).
#
# Layouts:
#   Header 32 B: magic "GLNTPR01" [0..7], version=1 [8..11], record_count [12..15],
#                open_0x07_folded_count==0 [16..19], forced_offset_count==0 [20..23],
#                header_flags==0 [24..27], header_crc32c [28..31].
#   Record 32 B: hanid64 [0..7], weight_num (Int64) [8..15], weight_den (UInt64 > 0) [16..23],
#                flags [24..27], record_crc32c [28..31].
#   CausalBitLedgerRecord64 (64 B little-endian POD / SIMD[DType.uint8, 64]):
#                [0..8) overhead_structural_bits, [8..16) payload_useful_bits_moved,
#                [16..24) physical_line_or_sector_bits, [24..32) speculative_or_pruned_bits,
#                [32..40) committed_bits_generated, [40..48) active_clocks_delta,
#                [48..52) mechanism_id_hash32, [52..54) stage_gate_id,
#                [54] route_polarity_code, [55] clock_and_plane_flags,
#                [56..60) atms_pruned_branch_count, [60..64) record_crc32c.

from std.collections import Dict
from std.pathlib import Path

comptime GLINT_PRIOR_MAGIC = "GLNTPR01"
comptime GLINT_PRIOR_VERSION_V1 = UInt32(1)
comptime GLINT_PRIOR_STRIDE_BYTES = 32
comptime GLINT_HANID_OPEN_0X07_TAG = UInt64(0x07)
comptime GLINT_PRIOR_FLAG_PLACED = UInt32(0x1)
comptime GLINT_PRIOR_FLAG_DATUM_000 = UInt32(0x2)
comptime GLINT_PRIOR_FLAGS_VALID_MASK = UInt32(0x3)

# Schema M4 64-Byte CausalBitLedgerRecord64 Constants
comptime GLINT_M4_RECORD_BYTES = 64
comptime GLINT_M4_CRC_COVERED_BYTES = 60
comptime GLINT_M4_SCHEMA_STR = "schema-m4-causal-bit-ledger-64b/1"
comptime GLINT_M4_MECHANISM_ID_STR = "glint--binary-hanid-prior-reader"
comptime GLINT_M4_MECH_FOLD_ENCODE_STR = "glint--fold-encode-cells"
comptime GLINT_M4_MECH_HTILE_UNFOLD_STR = "glint--htile-unfold-mma"
comptime GLINT_M4_MECH_COND_PLUG_STR = "glint--conditional-plug-refinement"
comptime GLINT_M4_MECH_RING2_DMA_STR = "glint--ring2-plug-dma-streamer"
comptime GLINT_M4_MECH_BF16_TEACHER_STR = "glint--bf16-teacher-costate"

comptime GLINT_M4_HASH_PRIOR_READER = UInt32(0x9914a002)
comptime GLINT_M4_HASH_FOLD_ENCODE = UInt32(0xf9381a03)
comptime GLINT_M4_HASH_HTILE_UNFOLD = UInt32(0x1f1e34ea)
comptime GLINT_M4_HASH_COND_PLUG = UInt32(0xd6a7e010)
comptime GLINT_M4_HASH_RING2_DMA = UInt32(0x98135907)
comptime GLINT_M4_HASH_BF16_TEACHER = UInt32(0x2ae66833)

comptime GLINT_M4_FNV1A32_OFFSET_BASIS = UInt32(0x811C9DC5)
comptime GLINT_M4_FNV1A32_PRIME = UInt32(0x01000193)

comptime GLINT_M4_CLOCK_ALGEBRAIC_STEP = UInt8(0x00)
comptime GLINT_M4_CLOCK_X86_RDPMC_CORE = UInt8(0x01)
comptime GLINT_M4_CLOCK_X86_RDTSCP_TSC = UInt8(0x02)
comptime GLINT_M4_CLOCK_GPU_SM_CLOCK64 = UInt8(0x03)

comptime GLINT_M4_FLAG_CPU_64B_LINE = UInt8(0x04)
comptime GLINT_M4_FLAG_GPU_32B_SECTOR = UInt8(0x08)
comptime GLINT_M4_FLAG_COW_ZERO_BASE_COPY = UInt8(0x10)
comptime GLINT_M4_FLAG_CORE_NUMA_MIGRATED = UInt8(0x20)
comptime GLINT_M4_FLAG_SINGLE_LFENCE = UInt8(0x40)
comptime GLINT_M4_FLAG_MVE_NOT_METER_LOCK = UInt8(0x80)

comptime GLINT_M4_POLARITY_NEG = Int8(-1)
comptime GLINT_M4_POLARITY_ZERO = Int8(0)
comptime GLINT_M4_POLARITY_POS = Int8(1)
comptime GLINT_M4_POLARITY_OPEN_0X07 = Int8(0x07)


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


def fnv1a32_mechanism_id(name: String) -> UInt32:
    var h = GLINT_M4_FNV1A32_OFFSET_BASIS
    for b in name.as_bytes():
        h = (h ^ UInt32(b)) * GLINT_M4_FNV1A32_PRIME
    return h


def _read_u16_le(data: Span[UInt8, _], off: Int) -> UInt16:
    return UInt16(data[off]) | (UInt16(data[off + 1]) << UInt16(8))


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


def _read_i8(b: UInt8) -> Int8:
    if b >= UInt8(128):
        return Int8(Int(b) - 256)
    return Int8(Int(b))


def _i8_to_u8(v: Int8) -> UInt8:
    var iv = Int(v)
    if iv < 0:
        return UInt8(iv + 256)
    return UInt8(iv)


def _append_u16_le(mut out: List[UInt8], v: UInt16):
    out.append(UInt8(v & UInt16(0xFF)))
    out.append(UInt8((v >> UInt16(8)) & UInt16(0xFF)))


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


def _is_valid_m4_polarity(pol: Int8) -> Bool:
    return (
        pol == GLINT_M4_POLARITY_NEG
        or pol == GLINT_M4_POLARITY_ZERO
        or pol == GLINT_M4_POLARITY_POS
        or pol == GLINT_M4_POLARITY_OPEN_0X07
    )


def format_hex_u32(v: UInt32) -> String:
    var hex_digits = "0123456789abcdef".as_bytes()
    var out = String("0x")
    for shift_idx in range(8):
        var sh = UInt32((7 - shift_idx) * 4)
        var nib = Int((v >> sh) & UInt32(0xF))
        out += String(unsafe_from_utf8=hex_digits[nib : nib + 1])
    return out^


def is_forbidden_glint_path(path: String) -> Bool:
    var bs = path.as_bytes()
    var n = len(bs)
    if n == 0:
        return True
    var is_abs = bs[0] == UInt8(47)  # '/'
    var norm_seg_idx = 0
    var seg0_is_var = False
    var i = 0
    while i < n:
        while i < n and bs[i] == UInt8(47):
            i += 1
        if i >= n:
            break
        var start = i
        while i < n and bs[i] != UInt8(47):
            i += 1
        var slen = i - start
        if slen == 1 and bs[start] == UInt8(46):  # '.'
            continue
        if slen == 2 and bs[start] == UInt8(46) and bs[start + 1] == UInt8(46):  # '..'
            return True
        if is_abs:
            if norm_seg_idx == 0:
                if slen == 3 and bs[start] == UInt8(116) and bs[start + 1] == UInt8(109) and bs[start + 2] == UInt8(112):
                    return True
                if slen == 3 and bs[start] == UInt8(118) and bs[start + 1] == UInt8(97) and bs[start + 2] == UInt8(114):
                    seg0_is_var = True
            elif norm_seg_idx == 1 and seg0_is_var:
                if slen == 3 and bs[start] == UInt8(116) and bs[start + 1] == UInt8(109) and bs[start + 2] == UInt8(112):
                    return True
        norm_seg_idx += 1
    return False


def validate_glint_io_path(path: String, label: String = "path") raises:
    if is_forbidden_glint_path(path):
        raise Error("Refusing forbidden system-temp or parent-traversal " + label + ": " + path)


def validate_m4_record(rec: CausalBitLedgerRecord64) raises:
    if not rec.mve_not_meter_locked():
        raise Error("GLINT_M4_ERR_MVE_NOT_METER_LOCK_MISSING: bit7 MVE_NOT_METER_LOCK must equal 1")
    if not _is_valid_m4_polarity(rec.route_polarity_code):
        raise Error("GLINT_M4_ERR_INVALID_POLARITY_CODE: invalid route_polarity_code")
    if rec.route_polarity_code == GLINT_M4_POLARITY_OPEN_0X07 and (
        rec.payload_useful_bits_moved != UInt64(0)
        or rec.speculative_or_pruned_bits != UInt64(0)
        or rec.committed_bits_generated != UInt64(0)
    ):
        raise Error(
            "GLINT_M4_ERR_OPEN_0X07_NONZERO_COMMITTED: 0x07 OPEN requires M4.2 == 0, M4.4 == 0, and M4.5 == 0"
        )


@fieldwise_init
struct CausalBitLedgerRecord64(Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable):
    var overhead_structural_bits: UInt64
    var payload_useful_bits_moved: UInt64
    var physical_line_or_sector_bits: UInt64
    var speculative_or_pruned_bits: UInt64
    var committed_bits_generated: UInt64
    var active_clocks_delta: UInt64
    var mechanism_id_hash32: UInt32
    var stage_gate_id: UInt16
    var route_polarity_code: Int8
    var clock_and_plane_flags: UInt8
    var atms_pruned_branch_count: UInt32
    var record_crc32c: UInt32

    def is_coalesced_1x(self) -> Bool:
        return self.physical_line_or_sector_bits == self.payload_useful_bits_moved

    def clock_mode(self) -> UInt8:
        return self.clock_and_plane_flags & UInt8(0x03)

    def mve_not_meter_locked(self) -> Bool:
        return (self.clock_and_plane_flags & GLINT_M4_FLAG_MVE_NOT_METER_LOCK) != UInt8(0)

    def to_bytes(self) raises -> List[UInt8]:
        validate_m4_record(self)

        var out = List[UInt8](capacity=64)
        _append_u64_le(out, self.overhead_structural_bits)
        _append_u64_le(out, self.payload_useful_bits_moved)
        _append_u64_le(out, self.physical_line_or_sector_bits)
        _append_u64_le(out, self.speculative_or_pruned_bits)
        _append_u64_le(out, self.committed_bits_generated)
        _append_u64_le(out, self.active_clocks_delta)
        _append_u32_le(out, self.mechanism_id_hash32)
        _append_u16_le(out, self.stage_gate_id)
        out.append(_i8_to_u8(self.route_polarity_code))
        out.append(self.clock_and_plane_flags)
        _append_u32_le(out, self.atms_pruned_branch_count)
        var crc = compute_castagnoli_crc32c(Span(out), 0, GLINT_M4_CRC_COVERED_BYTES)
        _append_u32_le(out, crc)
        return out^

    def to_simd64(self) raises -> SIMD[DType.uint8, 64]:
        var raw = self.to_bytes()
        var vec = SIMD[DType.uint8, 64](0)
        for i in range(64):
            vec[i] = raw[i]
        return vec


def parse_causal_bit_ledger_record64(raw: Span[UInt8, _], offset: Int = 0) raises -> CausalBitLedgerRecord64:
    if len(raw) - offset < GLINT_M4_RECORD_BYTES:
        raise Error("GLINT_PRIOR_ERR_NULL_OR_TRUNCATED: CausalBitLedgerRecord64 requires 64 bytes")
    var expected_crc = _read_u32_le(raw, offset + 60)
    var got_crc = compute_castagnoli_crc32c(raw, offset, GLINT_M4_CRC_COVERED_BYTES)
    if got_crc != expected_crc:
        raise Error("GLINT_PRIOR_ERR_RECORD_CRC32C: CausalBitLedgerRecord64 CRC32C mismatch")

    var pol = _read_i8(raw[offset + 54])
    var flags = raw[offset + 55]
    var rec = CausalBitLedgerRecord64(
        _read_u64_le(raw, offset + 0),
        _read_u64_le(raw, offset + 8),
        _read_u64_le(raw, offset + 16),
        _read_u64_le(raw, offset + 24),
        _read_u64_le(raw, offset + 32),
        _read_u64_le(raw, offset + 40),
        _read_u32_le(raw, offset + 48),
        _read_u16_le(raw, offset + 52),
        pol,
        flags,
        _read_u32_le(raw, offset + 56),
        expected_crc,
    )
    validate_m4_record(rec)
    return rec


def parse_causal_bit_ledger_simd64(vec: SIMD[DType.uint8, 64]) raises -> CausalBitLedgerRecord64:
    var buf = List[UInt8](capacity=64)
    for i in range(64):
        buf.append(vec[i])
    return parse_causal_bit_ledger_record64(Span(buf), 0)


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

    def build_cpu_causal_bit_ledger(self, stage_gate_id: UInt16 = UInt16(1)) raises -> CausalBitLedgerRecord64:
        var rec_cnt = UInt64(self.header.record_count)
        var total_bytes = UInt64(32) + rec_cnt * UInt64(32)
        var lines64 = (total_bytes + UInt64(63)) / UInt64(64)
        var pol = GLINT_M4_POLARITY_POS if rec_cnt > UInt64(0) else GLINT_M4_POLARITY_ZERO
        var raw_rec = CausalBitLedgerRecord64(
            UInt64(256) + rec_cnt * UInt64(64),
            rec_cnt * UInt64(256),
            lines64 * UInt64(512),
            UInt64(0),
            rec_cnt * UInt64(192),
            rec_cnt,
            fnv1a32_mechanism_id(GLINT_M4_MECHANISM_ID_STR),
            stage_gate_id,
            pol,
            GLINT_M4_CLOCK_ALGEBRAIC_STEP | GLINT_M4_FLAG_CPU_64B_LINE | GLINT_M4_FLAG_MVE_NOT_METER_LOCK,
            UInt32(0),
            UInt32(0),
        )
        var wire = raw_rec.to_bytes()
        return parse_causal_bit_ledger_record64(Span(wire), 0)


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
    validate_glint_io_path(path, "hanid_prior_v1.bin path")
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
