# Mojo 1.0 Verification Suite for Native Binary HANID Prior Reader (`hanid_prior_v1.bin`, `GLNTPR01`, WC-6).
# Run via:
#   mojo run -I mojo mojo/test_hanid_prior.mojo [--verify-cpp-sample <path/to/cpp_sample.bin>]

from std.sys import argv
from std.testing import TestSuite, assert_equal, assert_raises, assert_true

from glint.hanid_prior import (
    GLINT_PRIOR_FLAG_DATUM_000,
    GLINT_PRIOR_FLAG_PLACED,
    GLINT_PRIOR_STRIDE_BYTES,
    GLINT_PRIOR_VERSION_V1,
    GlintHanidPriorRecordV1,
    compute_castagnoli_crc32c,
    encode_hanid_prior_v1_bytes,
    load_hanid_prior_v1_file,
    parse_hanid_prior_v1_bytes,
)


def _write_u32_le_at(mut buf: List[UInt8], off: Int, v: UInt32):
    buf[off] = UInt8(v & UInt32(0xFF))
    buf[off + 1] = UInt8((v >> UInt32(8)) & UInt32(0xFF))
    buf[off + 2] = UInt8((v >> UInt32(16)) & UInt32(0xFF))
    buf[off + 3] = UInt8((v >> UInt32(24)) & UInt32(0xFF))


def _write_u64_le_at(mut buf: List[UInt8], off: Int, v: UInt64):
    _write_u32_le_at(buf, off, UInt32(v & UInt64(0xFFFFFFFF)))
    _write_u32_le_at(buf, off + 4, UInt32((v >> UInt64(32)) & UInt64(0xFFFFFFFF)))


def _sample_records() -> List[GlintHanidPriorRecordV1]:
    var rarc_origin_64 = (UInt64(0x01) << UInt64(56)) | (UInt64(0x01) << UInt64(54)) | (UInt64(1) << UInt64(48)) | UInt64(0)
    var phys_node_64 = (UInt64(0x25) << UInt64(56)) | (UInt64(0x02) << UInt64(54)) | (UInt64(1) << UInt64(48)) | UInt64(42)
    var mve_pl_64 = (UInt64(0x10) << UInt64(56)) | (UInt64(0x03) << UInt64(54)) | (UInt64(1) << UInt64(48)) | UInt64(6)

    var recs = List[GlintHanidPriorRecordV1]()
    recs.append(
        GlintHanidPriorRecordV1(
            rarc_origin_64,
            Int64(4),
            UInt64(1),
            GLINT_PRIOR_FLAG_PLACED | GLINT_PRIOR_FLAG_DATUM_000,
            UInt32(0),
        )
    )
    recs.append(
        GlintHanidPriorRecordV1(
            phys_node_64,
            Int64(7),
            UInt64(3),
            GLINT_PRIOR_FLAG_PLACED,
            UInt32(0),
        )
    )
    recs.append(
        GlintHanidPriorRecordV1(
            mve_pl_64,
            Int64(9),
            UInt64(4),
            GLINT_PRIOR_FLAG_PLACED,
            UInt32(0),
        )
    )
    return recs^


def test_roundtrip_encode_and_parse() raises:
    var recs = _sample_records()
    var encoded = encode_hanid_prior_v1_bytes(Span(recs))
    assert_equal(len(encoded), GLINT_PRIOR_STRIDE_BYTES * 4)

    var tbl = parse_hanid_prior_v1_bytes(Span(encoded))
    assert_equal(tbl.header.version, GLINT_PRIOR_VERSION_V1)
    assert_equal(tbl.header.record_count, UInt32(3))
    assert_equal(tbl.header.open_0x07_folded_count, UInt32(0))
    assert_equal(tbl.header.forced_offset_count, UInt32(0))
    assert_equal(tbl.header.header_flags, UInt32(0))

    assert_true(tbl.has_hanid64(recs[0].hanid64))
    assert_true(tbl.has_hanid64(recs[1].hanid64))
    assert_true(tbl.has_hanid64(recs[2].hanid64))
    assert_true(not tbl.has_hanid64(UInt64(0x0747000000000009)))

    var r0 = tbl.get_record(recs[0].hanid64)
    assert_equal(r0.weight_num, Int64(4))
    assert_equal(r0.weight_den, UInt64(1))
    assert_equal(r0.flags, GLINT_PRIOR_FLAG_PLACED | GLINT_PRIOR_FLAG_DATUM_000)


def test_exact_rational_128bit_costate_ordering() raises:
    var recs = _sample_records()
    # 4/1 > 7/3 > 9/4
    assert_equal(recs[0].cmp_costate_q(recs[1]), 1)
    assert_equal(recs[1].cmp_costate_q(recs[2]), 1)
    assert_equal(recs[2].cmp_costate_q(recs[0]), -1)

    # Exact unreduced equivalence: 14/6 == 7/3
    var equiv = GlintHanidPriorRecordV1(UInt64(0x2500000000000099), Int64(14), UInt64(6), GLINT_PRIOR_FLAG_PLACED, UInt32(0))
    assert_equal(recs[1].cmp_costate_q(equiv), 0)

    # 128-bit precision beyond Float64 mantissa (53 bits) and beyond 64-bit product overflow:
    var big_base = Int64(1) << Int64(61)
    var big_u = UInt64(1) << UInt64(61)
    var r_a = GlintHanidPriorRecordV1(UInt64(0x1000000000000001), big_base, big_u + UInt64(1), GLINT_PRIOR_FLAG_PLACED, UInt32(0))
    var r_b = GlintHanidPriorRecordV1(UInt64(0x1000000000000002), big_base + Int64(1), big_u + UInt64(2), GLINT_PRIOR_FLAG_PLACED, UInt32(0))
    assert_equal(r_a.cmp_costate_q(r_b), -1)
    assert_equal(r_b.cmp_costate_q(r_a), 1)

    # Negative signed numerators: -5/2 < -7/3 < 9/4
    var neg_a = GlintHanidPriorRecordV1(UInt64(0x1000000000000003), Int64(-5), UInt64(2), GLINT_PRIOR_FLAG_PLACED, UInt32(0))
    var neg_b = GlintHanidPriorRecordV1(UInt64(0x1000000000000004), Int64(-7), UInt64(3), GLINT_PRIOR_FLAG_PLACED, UInt32(0))
    assert_equal(neg_a.cmp_costate_q(neg_b), -1)
    assert_equal(neg_b.cmp_costate_q(neg_a), 1)
    assert_equal(neg_b.cmp_costate_q(recs[2]), -1)


def test_fail_closed_invariants() raises:
    var recs = _sample_records()
    var valid = encode_hanid_prior_v1_bytes(Span(recs))

    # 1. Bad magic
    var bad_magic = valid.copy()
    bad_magic[0] = UInt8(88)
    with assert_raises(contains="GLINT_PRIOR_ERR_BAD_MAGIC"):
        _ = parse_hanid_prior_v1_bytes(Span(bad_magic))

    # 2. Header CRC32C tamper
    var bad_hcrc = valid.copy()
    bad_hcrc[12] = bad_hcrc[12] ^ UInt8(1)
    with assert_raises(contains="GLINT_PRIOR_ERR_HEADER_CRC32C"):
        _ = parse_hanid_prior_v1_bytes(Span(bad_hcrc))

    # 3. open_0x07_folded_count != 0 fails closed even with recomputed header CRC32C
    var bad_open_cnt = valid.copy()
    _write_u32_le_at(bad_open_cnt, 16, UInt32(1))
    var hcrc_open = compute_castagnoli_crc32c(Span(bad_open_cnt), 0, 28)
    _write_u32_le_at(bad_open_cnt, 28, hcrc_open)
    with assert_raises(contains="GLINT_PRIOR_ERR_OPEN_0X07_FOLDED"):
        _ = parse_hanid_prior_v1_bytes(Span(bad_open_cnt))

    # 4. forced_offset_count != 0 fails closed even with recomputed header CRC32C
    var bad_forced = valid.copy()
    _write_u32_le_at(bad_forced, 20, UInt32(1))
    var hcrc_forced = compute_castagnoli_crc32c(Span(bad_forced), 0, 28)
    _write_u32_le_at(bad_forced, 28, hcrc_forced)
    with assert_raises(contains="GLINT_PRIOR_ERR_FORCED_OFFSET"):
        _ = parse_hanid_prior_v1_bytes(Span(bad_forced))

    # 5. Record with (hanid64 >> 56) == 0x07 fails closed even with recomputed record CRC32C
    var bad_rec_open = valid.copy()
    _write_u64_le_at(bad_rec_open, 32, (UInt64(0x07) << UInt64(56)) | UInt64(9))
    var rcrc_open = compute_castagnoli_crc32c(Span(bad_rec_open), 32, 28)
    _write_u32_le_at(bad_rec_open, 32 + 28, rcrc_open)
    with assert_raises(contains="GLINT_PRIOR_ERR_HANID64_OPEN_0X07"):
        _ = parse_hanid_prior_v1_bytes(Span(bad_rec_open))

    # 6. Record with hanid64 == 0 fails closed
    var bad_rec_zero = valid.copy()
    _write_u64_le_at(bad_rec_zero, 32, UInt64(0))
    var rcrc_zero = compute_castagnoli_crc32c(Span(bad_rec_zero), 32, 28)
    _write_u32_le_at(bad_rec_zero, 32 + 28, rcrc_zero)
    with assert_raises(contains="GLINT_PRIOR_ERR_HANID64_ZERO"):
        _ = parse_hanid_prior_v1_bytes(Span(bad_rec_zero))

    # 7. Record with weight_den == 0 fails closed
    var bad_den_zero = valid.copy()
    _write_u64_le_at(bad_den_zero, 32 + 16, UInt64(0))
    var rcrc_den = compute_castagnoli_crc32c(Span(bad_den_zero), 32, 28)
    _write_u32_le_at(bad_den_zero, 32 + 28, rcrc_den)
    with assert_raises(contains="GLINT_PRIOR_ERR_WEIGHT_DEN_ZERO"):
        _ = parse_hanid_prior_v1_bytes(Span(bad_den_zero))

    # 8. Forbidden system-temp path fails closed
    var forbidden_tmp = String("/") + String("tmp/hanid_prior_v1.bin")
    with assert_raises(contains="Refusing forbidden system-temp"):
        _ = load_hanid_prior_v1_file(forbidden_tmp)


def verify_cpp_sample_file(path: String) raises:
    var tbl = load_hanid_prior_v1_file(path)
    assert_equal(tbl.header.version, GLINT_PRIOR_VERSION_V1)
    assert_equal(tbl.header.record_count, UInt32(3))
    assert_equal(tbl.header.open_0x07_folded_count, UInt32(0))
    assert_equal(tbl.header.forced_offset_count, UInt32(0))

    var expected_recs = _sample_records()
    var mojo_bytes = encode_hanid_prior_v1_bytes(Span(expected_recs))
    var cpp_bytes = open(path, "r").read_bytes()
    assert_equal(len(cpp_bytes), len(mojo_bytes))
    for i in range(len(mojo_bytes)):
        assert_equal(cpp_bytes[i], mojo_bytes[i])
    print('{"ok":true,"cross_language_cpp_mojo_wire_parity":true,"bytes":' + String(len(cpp_bytes)) + "}")


def main() raises:
    var args = argv()
    if len(args) >= 3 and String(args[1]) == "--verify-cpp-sample":
        verify_cpp_sample_file(String(args[2]))
        return
    TestSuite.discover_tests[__functions_in_module()]().run()
