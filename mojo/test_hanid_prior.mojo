# Mojo 1.0 Verification Suite for Native Binary HANID Prior Reader (`hanid_prior_v1.bin`, `GLNTPR01`, WC-6)
# & Schema M4 64-Byte `CausalBitLedgerRecord64`.
# Run via:
#   mojo run -I mojo mojo/test_hanid_prior.mojo [--verify-cpp-sample <sample.bin>] [--verify-cpp-ledger <ledger64.bin>]

from std.sys import argv
from std.testing import TestSuite, assert_equal, assert_raises, assert_true

from glint.hanid_prior import (
    CausalBitLedgerRecord64,
    GLINT_M4_CLOCK_GPU_SM_CLOCK64,
    GLINT_M4_FLAG_GPU_32B_SECTOR,
    GLINT_M4_FLAG_MVE_NOT_METER_LOCK,
    GLINT_M4_MECHANISM_ID_STR,
    GLINT_M4_POLARITY_OPEN_0X07,
    GLINT_M4_POLARITY_POS,
    GLINT_M4_RECORD_BYTES,
    GLINT_PRIOR_FLAG_DATUM_000,
    GLINT_PRIOR_FLAG_PLACED,
    GLINT_PRIOR_STRIDE_BYTES,
    GLINT_PRIOR_VERSION_V1,
    GlintHanidPriorRecordV1,
    compute_castagnoli_crc32c,
    encode_hanid_prior_v1_bytes,
    fnv1a32_mechanism_id,
    load_hanid_prior_v1_file,
    parse_causal_bit_ledger_record64,
    parse_causal_bit_ledger_simd64,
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

    var cpu_led = tbl.build_cpu_causal_bit_ledger(UInt16(6))
    assert_true(cpu_led.mve_not_meter_locked())
    assert_equal(cpu_led.payload_useful_bits_moved, UInt64(3 * 256))
    assert_equal(cpu_led.committed_bits_generated, UInt64(3 * 192))


def test_causal_bit_ledger_record64_simd_and_fail_closed() raises:
    var rec = CausalBitLedgerRecord64(
        UInt64(256 + 52 * 64),
        UInt64(52 * 256),
        UInt64(52 * 256),
        UInt64(0),
        UInt64(52 * 192),
        UInt64(418),
        fnv1a32_mechanism_id(GLINT_M4_MECHANISM_ID_STR),
        UInt16(6),
        GLINT_M4_POLARITY_POS,
        GLINT_M4_CLOCK_GPU_SM_CLOCK64 | GLINT_M4_FLAG_GPU_32B_SECTOR | GLINT_M4_FLAG_MVE_NOT_METER_LOCK,
        UInt32(96),
        UInt32(0),
    )
    var wire = rec.to_bytes()
    assert_equal(len(wire), GLINT_M4_RECORD_BYTES)

    var simd_wire = rec.to_simd64()
    var parsed = parse_causal_bit_ledger_simd64(simd_wire)
    assert_true(parsed.is_coalesced_1x())
    assert_equal(parsed.clock_mode(), GLINT_M4_CLOCK_GPU_SM_CLOCK64)
    assert_true(parsed.mve_not_meter_locked())
    assert_equal(parsed.atms_pruned_branch_count, UInt32(96))
    assert_equal(parsed.mechanism_id_hash32, fnv1a32_mechanism_id("glint--binary-hanid-prior-reader"))

    # 1. CRC32C tamper fails closed
    var tampered = wire.copy()
    tampered[40] = tampered[40] ^ UInt8(0x01)
    with assert_raises(contains="GLINT_PRIOR_ERR_RECORD_CRC32C"):
        _ = parse_causal_bit_ledger_record64(Span(tampered), 0)

    # 2. Missing MVE_NOT_METER_LOCK bit 7 fails closed
    var unlocked = rec
    unlocked.clock_and_plane_flags = GLINT_M4_CLOCK_GPU_SM_CLOCK64 | GLINT_M4_FLAG_GPU_32B_SECTOR
    with assert_raises(contains="GLINT_M4_ERR_MVE_NOT_METER_LOCK_MISSING"):
        _ = unlocked.to_bytes()

    # 3. 0x07 OPEN with non-zero committed bits (M4.5 > 0) fails closed
    var open_bad = rec
    open_bad.route_polarity_code = GLINT_M4_POLARITY_OPEN_0X07
    open_bad.payload_useful_bits_moved = UInt64(0)
    open_bad.speculative_or_pruned_bits = UInt64(0)
    open_bad.committed_bits_generated = UInt64(192)
    with assert_raises(contains="GLINT_M4_ERR_OPEN_0X07_NONZERO_COMMITTED"):
        _ = open_bad.to_bytes()

    # 4. 0x07 OPEN with non-zero payload bits (M4.2 > 0, M4.4 == 0, M4.5 == 0) fails closed on encode and decode
    var open_m42 = rec
    open_m42.route_polarity_code = GLINT_M4_POLARITY_OPEN_0X07
    open_m42.payload_useful_bits_moved = UInt64(256)
    open_m42.speculative_or_pruned_bits = UInt64(0)
    open_m42.committed_bits_generated = UInt64(0)
    with assert_raises(contains="GLINT_M4_ERR_OPEN_0X07_NONZERO_COMMITTED"):
        _ = open_m42.to_bytes()

    var forged_m42 = wire.copy()
    _write_u64_le_at(forged_m42, 8, UInt64(256))
    _write_u64_le_at(forged_m42, 24, UInt64(0))
    _write_u64_le_at(forged_m42, 32, UInt64(0))
    forged_m42[54] = UInt8(0x07)
    var crc_m42 = compute_castagnoli_crc32c(Span(forged_m42), 0, 60)
    _write_u32_le_at(forged_m42, 60, crc_m42)
    with assert_raises(contains="GLINT_M4_ERR_OPEN_0X07_NONZERO_COMMITTED"):
        _ = parse_causal_bit_ledger_record64(Span(forged_m42), 0)

    # 5. 0x07 OPEN with non-zero speculative bits (M4.2 == 0, M4.4 > 0, M4.5 == 0) fails closed on encode and decode
    var open_m44 = rec
    open_m44.route_polarity_code = GLINT_M4_POLARITY_OPEN_0X07
    open_m44.payload_useful_bits_moved = UInt64(0)
    open_m44.speculative_or_pruned_bits = UInt64(128)
    open_m44.committed_bits_generated = UInt64(0)
    with assert_raises(contains="GLINT_M4_ERR_OPEN_0X07_NONZERO_COMMITTED"):
        _ = open_m44.to_bytes()

    var forged_m44 = wire.copy()
    _write_u64_le_at(forged_m44, 8, UInt64(0))
    _write_u64_le_at(forged_m44, 24, UInt64(128))
    _write_u64_le_at(forged_m44, 32, UInt64(0))
    forged_m44[54] = UInt8(0x07)
    var crc_m44 = compute_castagnoli_crc32c(Span(forged_m44), 0, 60)
    _write_u32_le_at(forged_m44, 60, crc_m44)
    with assert_raises(contains="GLINT_M4_ERR_OPEN_0X07_NONZERO_COMMITTED"):
        _ = parse_causal_bit_ledger_record64(Span(forged_m44), 0)

    # 6. Valid 0x07 OPEN (M4.2 == 0 && M4.4 == 0 && M4.5 == 0) succeeds
    var open_ok = rec
    open_ok.route_polarity_code = GLINT_M4_POLARITY_OPEN_0X07
    open_ok.payload_useful_bits_moved = UInt64(0)
    open_ok.physical_line_or_sector_bits = UInt64(0)
    open_ok.speculative_or_pruned_bits = UInt64(0)
    open_ok.committed_bits_generated = UInt64(0)
    var open_wire = open_ok.to_bytes()
    var open_parsed = parse_causal_bit_ledger_record64(Span(open_wire), 0)
    assert_equal(open_parsed.route_polarity_code, GLINT_M4_POLARITY_OPEN_0X07)
    assert_equal(open_parsed.payload_useful_bits_moved, UInt64(0))
    assert_equal(open_parsed.speculative_or_pruned_bits, UInt64(0))
    assert_equal(open_parsed.committed_bits_generated, UInt64(0))

    # 7. Canonical FNV-1a 32-bit mechanism_id_hash32 table parity
    assert_equal(fnv1a32_mechanism_id("glint--binary-hanid-prior-reader"), UInt32(0x9914a002))
    assert_equal(fnv1a32_mechanism_id("glint--fold-encode-cells"), UInt32(0xf9381a03))
    assert_equal(fnv1a32_mechanism_id("glint--htile-unfold-mma"), UInt32(0x1f1e34ea))
    assert_equal(fnv1a32_mechanism_id("glint--conditional-plug-refinement"), UInt32(0xd6a7e010))
    assert_equal(fnv1a32_mechanism_id("glint--ring2-plug-dma-streamer"), UInt32(0x98135907))
    assert_equal(fnv1a32_mechanism_id("glint--bf16-teacher-costate"), UInt32(0x2ae66833))


def test_exact_rational_128bit_costate_ordering() raises:
    var recs = _sample_records()
    # 4/1 > 7/3 > 9/4
    assert_equal(recs[0].cmp_costate_q(recs[1]), 1)
    assert_equal(recs[1].cmp_costate_q(recs[2]), 1)
    assert_equal(recs[2].cmp_costate_q(recs[0]), -1)

    var equiv = GlintHanidPriorRecordV1(UInt64(0x2500000000000099), Int64(14), UInt64(6), GLINT_PRIOR_FLAG_PLACED, UInt32(0))
    assert_equal(recs[1].cmp_costate_q(equiv), 0)

    var big_base = Int64(1) << Int64(61)
    var big_u = UInt64(1) << UInt64(61)
    var r_a = GlintHanidPriorRecordV1(UInt64(0x1000000000000001), big_base, big_u + UInt64(1), GLINT_PRIOR_FLAG_PLACED, UInt32(0))
    var r_b = GlintHanidPriorRecordV1(UInt64(0x1000000000000002), big_base + Int64(1), big_u + UInt64(2), GLINT_PRIOR_FLAG_PLACED, UInt32(0))
    assert_equal(r_a.cmp_costate_q(r_b), -1)
    assert_equal(r_b.cmp_costate_q(r_a), 1)

    var neg_a = GlintHanidPriorRecordV1(UInt64(0x1000000000000003), Int64(-5), UInt64(2), GLINT_PRIOR_FLAG_PLACED, UInt32(0))
    var neg_b = GlintHanidPriorRecordV1(UInt64(0x1000000000000004), Int64(-7), UInt64(3), GLINT_PRIOR_FLAG_PLACED, UInt32(0))
    assert_equal(neg_a.cmp_costate_q(neg_b), -1)
    assert_equal(neg_b.cmp_costate_q(neg_a), 1)
    assert_equal(neg_b.cmp_costate_q(recs[2]), -1)


def test_fail_closed_invariants() raises:
    var recs = _sample_records()
    var valid = encode_hanid_prior_v1_bytes(Span(recs))

    var bad_magic = valid.copy()
    bad_magic[0] = UInt8(88)
    with assert_raises(contains="GLINT_PRIOR_ERR_BAD_MAGIC"):
        _ = parse_hanid_prior_v1_bytes(Span(bad_magic))

    var bad_hcrc = valid.copy()
    bad_hcrc[12] = bad_hcrc[12] ^ UInt8(1)
    with assert_raises(contains="GLINT_PRIOR_ERR_HEADER_CRC32C"):
        _ = parse_hanid_prior_v1_bytes(Span(bad_hcrc))

    var bad_open_cnt = valid.copy()
    _write_u32_le_at(bad_open_cnt, 16, UInt32(1))
    var hcrc_open = compute_castagnoli_crc32c(Span(bad_open_cnt), 0, 28)
    _write_u32_le_at(bad_open_cnt, 28, hcrc_open)
    with assert_raises(contains="GLINT_PRIOR_ERR_OPEN_0X07_FOLDED"):
        _ = parse_hanid_prior_v1_bytes(Span(bad_open_cnt))

    var bad_forced = valid.copy()
    _write_u32_le_at(bad_forced, 20, UInt32(1))
    var hcrc_forced = compute_castagnoli_crc32c(Span(bad_forced), 0, 28)
    _write_u32_le_at(bad_forced, 28, hcrc_forced)
    with assert_raises(contains="GLINT_PRIOR_ERR_FORCED_OFFSET"):
        _ = parse_hanid_prior_v1_bytes(Span(bad_forced))

    var bad_rec_open = valid.copy()
    _write_u64_le_at(bad_rec_open, 32, (UInt64(0x07) << UInt64(56)) | UInt64(9))
    var rcrc_open = compute_castagnoli_crc32c(Span(bad_rec_open), 32, 28)
    _write_u32_le_at(bad_rec_open, 32 + 28, rcrc_open)
    with assert_raises(contains="GLINT_PRIOR_ERR_HANID64_OPEN_0X07"):
        _ = parse_hanid_prior_v1_bytes(Span(bad_rec_open))

    var bad_rec_zero = valid.copy()
    _write_u64_le_at(bad_rec_zero, 32, UInt64(0))
    var rcrc_zero = compute_castagnoli_crc32c(Span(bad_rec_zero), 32, 28)
    _write_u32_le_at(bad_rec_zero, 32 + 28, rcrc_zero)
    with assert_raises(contains="GLINT_PRIOR_ERR_HANID64_ZERO"):
        _ = parse_hanid_prior_v1_bytes(Span(bad_rec_zero))

    var bad_den_zero = valid.copy()
    _write_u64_le_at(bad_den_zero, 32 + 16, UInt64(0))
    var rcrc_den = compute_castagnoli_crc32c(Span(bad_den_zero), 32, 28)
    _write_u32_le_at(bad_den_zero, 32 + 28, rcrc_den)
    with assert_raises(contains="GLINT_PRIOR_ERR_WEIGHT_DEN_ZERO"):
        _ = parse_hanid_prior_v1_bytes(Span(bad_den_zero))

    var forbidden_tmp = String("/") + String("tmp/hanid_prior_v1.bin")
    with assert_raises(contains="Refusing forbidden"):
        _ = load_hanid_prior_v1_file(forbidden_tmp)

    var forbidden_var_tmp = String("/") + String("var/") + String("tmp/x")
    with assert_raises(contains="Refusing forbidden"):
        _ = load_hanid_prior_v1_file(forbidden_var_tmp)

    var forbidden_dbl_tmp = String("//") + String("tmp/x")
    with assert_raises(contains="Refusing forbidden"):
        _ = load_hanid_prior_v1_file(forbidden_dbl_tmp)

    var forbidden_trav = String("safe/../x")
    with assert_raises(contains="Refusing forbidden"):
        _ = load_hanid_prior_v1_file(forbidden_trav)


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


def verify_cpp_ledger_file(path: String) raises:
    var raw = open(path, "r").read_bytes()
    assert_equal(len(raw), GLINT_M4_RECORD_BYTES)
    var led = parse_causal_bit_ledger_record64(Span(raw), 0)
    assert_true(led.mve_not_meter_locked())
    assert_equal(led.mechanism_id_hash32, fnv1a32_mechanism_id(GLINT_M4_MECHANISM_ID_STR))
    assert_true(led.is_coalesced_1x())
    assert_true(led.active_clocks_delta > UInt64(0))
    var reencoded = led.to_bytes()
    assert_equal(len(reencoded), 64)
    for i in range(64):
        assert_equal(raw[i], reencoded[i])
    print(
        '{"ok":true,"cross_language_cuda_mojo_m4_ledger_parity":true,"clocks":'
        + String(led.active_clocks_delta)
        + ',"m4_2":'
        + String(led.payload_useful_bits_moved)
        + ',"m4_3":'
        + String(led.physical_line_or_sector_bits)
        + ',"halted_open_lanes":'
        + String(led.atms_pruned_branch_count)
        + "}"
    )


def main() raises:
    var args = argv()
    if len(args) >= 3 and String(args[1]) == "--verify-cpp-sample":
        verify_cpp_sample_file(String(args[2]))
        return
    if len(args) >= 3 and String(args[1]) == "--verify-cpp-ledger":
        verify_cpp_ledger_file(String(args[2]))
        return
    TestSuite.discover_tests[__functions_in_module()]().run()
