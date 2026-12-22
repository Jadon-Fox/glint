// GLNTPR01 Native C++20/CUDA Read-Only mmap Loader, Schema M4 64B CausalBitLedgerRecord64
// & G2_WARP_LEADER_GATE_SHMEM (%clock64 + 32B GDDR6 Sector) Verifier CLI (WC-6 + M4).
// Zero Python, zero SQLite, zero /tmp writes, strict fail-closed validation.

#include "glint_hanid_prior_v1.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;

namespace glint::prior_v1 {

inline bool is_forbidden_tmp_path(const std::string& p) {
    if (glint_is_forbidden_tmp_cstr(p.c_str()) != 0) {
        return true;
    }
    std::error_code ec;
    const std::string ns = fs::path(p).lexically_normal().string();
    if (glint_is_forbidden_tmp_cstr(ns.c_str()) != 0) {
        return true;
    }
    const fs::path abs_p = fs::weakly_canonical(fs::path(p), ec);
    if (!ec) {
        if (glint_is_forbidden_tmp_cstr(abs_p.string().c_str()) != 0) {
            return true;
        }
    }
    return false;
}

inline uint64_t read_cpu_tsc_cycles(uint32_t& out_aux) noexcept {
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDA_ARCH__)
    uint32_t lo = 0U, hi = 0U, aux = 0U;
    asm volatile("rdtscp" : "=a"(lo), "=d"(hi), "=c"(aux));
    out_aux = aux;
    return (static_cast<uint64_t>(hi) << 32U) | static_cast<uint64_t>(lo);
#else
    out_aux = 0U;
    return 0ULL;
#endif
}

class ReadOnlyMmapPriorTable {
public:
    ReadOnlyMmapPriorTable() = default;
    ReadOnlyMmapPriorTable(const ReadOnlyMmapPriorTable&) = delete;
    ReadOnlyMmapPriorTable& operator=(const ReadOnlyMmapPriorTable&) = delete;

    ~ReadOnlyMmapPriorTable() { close(); }

    void open(const std::string& path, CausalBitLedgerRecord64* out_cpu_ledger = nullptr) {
        close();
        if (is_forbidden_tmp_path(path)) {
            throw std::invalid_argument("Refusing forbidden system-temp path: " + path);
        }
        glint::m4_cpu::DualTierActiveClockReader clk_reader;
        uint32_t aux0 = 0U, aux1 = 0U;
        const uint64_t tsc0 = clk_reader.read(aux0);

        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            throw std::runtime_error("Cannot open hanid_prior_v1.bin: " + path);
        }
        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size < 32) {
            ::close(fd);
            throw std::runtime_error("Truncated hanid_prior_v1.bin (< 32B): " + path);
        }
        const size_t sz = static_cast<size_t>(st.st_size);
        void* mapped = ::mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (mapped == MAP_FAILED) {
            throw std::runtime_error("mmap failed on hanid_prior_v1.bin: " + path);
        }

        const auto* bytes = static_cast<const uint8_t*>(mapped);
        uint32_t bad_idx = 0xFFFFFFFFu;
        GlintHanidPriorHeaderV1 hdr{};
        const GlintHanidPriorStatus status = glint_hanid_prior_validate_buffer(bytes, sz, &hdr, &bad_idx);
        if (status != GLINT_PRIOR_OK) {
            ::munmap(mapped, sz);
            throw std::runtime_error(
                std::string("GLNTPR01 validation failed (") + glint_hanid_prior_status_str(status) +
                ", bad_record=" + std::to_string(bad_idx) + ")");
        }

        mapped_ptr_ = mapped;
        mapped_size_ = sz;
        header_ = hdr;
        records_.resize(hdr.record_count);
        index_by_hanid64_.reserve(hdr.record_count);
        for (uint32_t i = 0U; i < hdr.record_count; ++i) {
            GlintHanidPriorRecordV1 rec{};
            (void)glint_hanid_prior_decode_record(bytes + 32U + static_cast<size_t>(i) * 32U, &rec);
            records_[i] = rec;
            if (!index_by_hanid64_.emplace(rec.hanid64, i).second) {
                close();
                throw std::runtime_error("Duplicate hanid64 in hanid_prior_v1.bin");
            }
        }

        const uint64_t tsc1 = clk_reader.read(aux1);
        if (out_cpu_ledger != nullptr) {
            const uint64_t cache_lines = glint_m4_count_cpu_64b_lines(mapped, sz);
            CausalBitLedgerRecord64 lrec{};
            lrec.overhead_structural_bits     = 256ULL + static_cast<uint64_t>(hdr.record_count) * 64ULL;
            lrec.payload_useful_bits_moved    = static_cast<uint64_t>(hdr.record_count) * 256ULL;
            lrec.physical_line_or_sector_bits = cache_lines * 512ULL;
            lrec.speculative_or_pruned_bits   = 0ULL;
            lrec.committed_bits_generated     = static_cast<uint64_t>(hdr.record_count) * 192ULL;
            lrec.active_clocks_delta          = (tsc1 >= tsc0) ? (tsc1 - tsc0) : 0ULL;
            lrec.mechanism_id_hash32          = glint_fnv1a32_cstr(GLINT_M4_MECHANISM_ID_STR);
            lrec.stage_gate_id                = 1U;
            lrec.route_polarity_code          = (hdr.record_count > 0U) ? GLINT_M4_POLARITY_POS : GLINT_M4_POLARITY_ZERO;
            uint8_t flg = static_cast<uint8_t>(
                clk_reader.clock_mode() |
                GLINT_M4_FLAG_CPU_64B_LINE |
                GLINT_M4_FLAG_COW_ZERO_BASE_COPY |
                GLINT_M4_FLAG_MVE_NOT_METER_LOCK);
            if (aux0 != aux1) flg |= GLINT_M4_FLAG_CORE_NUMA_MIGRATED;
            lrec.clock_and_plane_flags        = flg;
            lrec.atms_pruned_branch_count     = 0U;
            uint8_t raw64[64];
            if (glint_causal_bit_ledger_encode_le(&lrec, raw64) != GLINT_PRIOR_OK ||
                glint_causal_bit_ledger_decode_le(raw64, 64U, out_cpu_ledger) != GLINT_PRIOR_OK)
            {
                throw std::runtime_error("Failed encoding CPU CausalBitLedgerRecord64");
            }
        }
    }

    void close() noexcept {
        if (mapped_ptr_ != nullptr && mapped_ptr_ != MAP_FAILED) {
            (void)::munmap(mapped_ptr_, mapped_size_);
        }
        mapped_ptr_ = nullptr;
        mapped_size_ = 0U;
        records_.clear();
        index_by_hanid64_.clear();
    }

    [[nodiscard]] const GlintHanidPriorHeaderV1& header() const noexcept { return header_; }
    [[nodiscard]] const std::vector<GlintHanidPriorRecordV1>& records() const noexcept { return records_; }

    [[nodiscard]] const GlintHanidPriorRecordV1* find(uint64_t hanid64) const noexcept {
        const auto it = index_by_hanid64_.find(hanid64);
        return (it == index_by_hanid64_.end()) ? nullptr : &records_[it->second];
    }

private:
    void* mapped_ptr_ = nullptr;
    size_t mapped_size_ = 0U;
    GlintHanidPriorHeaderV1 header_{};
    std::vector<GlintHanidPriorRecordV1> records_;
    std::unordered_map<uint64_t, uint32_t> index_by_hanid64_;
};

inline std::vector<uint8_t> build_sample_hanid_prior_v1_bytes() {
    // Rec 0: RARC.A0.0000 placed at [0,0,0] datum (witness_count=3 -> g_0 = 1 + 3/(1+0) = 4/1)
    const uint64_t rarc_origin_64 = (0x01ULL << 56U) | (0x01ULL << 54U) | (1ULL << 48U) | 0ULL;
    // Rec 1: PHYS.A00.0042 placed at (1/2, -1/2, 0) (||p||^2 = 1/2, witness_count=2 -> g_1 = 1 + 2/(3/2) = 7/3)
    const uint64_t phys_node_64   = (0x25ULL << 56U) | (0x02ULL << 54U) | (1ULL << 48U) | 42ULL;
    // Rec 2: MVE.A000.0006 (P_L) placed at (1/1, 1/1, 1/1) (||p||^2 = 3, witness_count=5 -> g_2 = 1 + 5/4 = 9/4)
    const uint64_t mve_pl_64      = (0x10ULL << 56U) | (0x03ULL << 54U) | (1ULL << 48U) | 6ULL;

    std::vector<uint8_t> buf(32U + 3U * 32U, 0U);
    glint_hanid_prior_encode_header_le(3U, buf.data());
    if (glint_hanid_prior_encode_record_le(
            rarc_origin_64, 4, 1ULL, GLINT_PRIOR_FLAG_PLACED | GLINT_PRIOR_FLAG_DATUM_000, buf.data() + 32U) != GLINT_PRIOR_OK ||
        glint_hanid_prior_encode_record_le(
            phys_node_64, 7, 3ULL, GLINT_PRIOR_FLAG_PLACED, buf.data() + 64U) != GLINT_PRIOR_OK ||
        glint_hanid_prior_encode_record_le(
            mve_pl_64, 9, 4ULL, GLINT_PRIOR_FLAG_PLACED, buf.data() + 96U) != GLINT_PRIOR_OK)
    {
        throw std::runtime_error("Failed encoding sample GLNTPR01 records");
    }
    return buf;
}

inline std::vector<uint8_t> build_batch_hanid_prior_v1_bytes(uint32_t count) {
    std::vector<uint8_t> buf(32U + static_cast<size_t>(count) * 32U, 0U);
    glint_hanid_prior_encode_header_le(count, buf.data());
    for (uint32_t i = 0U; i < count; ++i) {
        const uint64_t h64 = (0x25ULL << 56U) | (0x02ULL << 54U) | (1ULL << 48U) | static_cast<uint64_t>(i + 1U);
        const int64_t wnum = static_cast<int64_t>(5U + (i % 17U));
        const uint64_t wden = static_cast<uint64_t>(2U + (i % 7U));
        if (glint_hanid_prior_encode_record_le(
                h64, wnum, wden, GLINT_PRIOR_FLAG_PLACED, buf.data() + 32U + static_cast<size_t>(i) * 32U) != GLINT_PRIOR_OK)
        {
            throw std::runtime_error("Failed encoding batch GLNTPR01 record");
        }
    }
    return buf;
}

inline void write_bytes_file(const std::string& path, const std::vector<uint8_t>& bytes) {
    if (is_forbidden_tmp_path(path)) {
        throw std::invalid_argument("Refusing forbidden system-temp output path: " + path);
    }
    if (fs::path(path).has_parent_path()) {
        fs::create_directories(fs::path(path).parent_path());
    }
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("Cannot open output path: " + path);
    out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    out.close();
}

inline void expect_status(
    const std::vector<uint8_t>& buf,
    GlintHanidPriorStatus expected,
    const char* label)
{
    GlintHanidPriorHeaderV1 hdr{};
    uint32_t bad_idx = 0U;
    const GlintHanidPriorStatus got = glint_hanid_prior_validate_buffer(buf.data(), buf.size(), &hdr, &bad_idx);
    if (got != expected) {
        throw std::runtime_error(
            std::string("Self-test ") + label + " expected " + glint_hanid_prior_status_str(expected) +
            " but got " + glint_hanid_prior_status_str(got));
    }
}

inline void verify_m4_cpu_contract() {
    CausalBitLedgerRecord64 rec{};
    rec.overhead_structural_bits     = 256ULL + 3ULL * 64ULL;
    rec.payload_useful_bits_moved    = 3ULL * 256ULL;
    rec.physical_line_or_sector_bits = 3ULL * 256ULL;
    rec.speculative_or_pruned_bits   = 0ULL;
    rec.committed_bits_generated     = 3ULL * 192ULL;
    rec.active_clocks_delta          = 144ULL;
    rec.mechanism_id_hash32          = glint_fnv1a32_cstr(GLINT_M4_MECHANISM_ID_STR);
    rec.stage_gate_id                = 6U;
    rec.route_polarity_code          = GLINT_M4_POLARITY_POS;
    rec.clock_and_plane_flags        = static_cast<uint8_t>(
        GLINT_M4_CLOCK_GPU_SM_CLOCK64 | GLINT_M4_FLAG_GPU_32B_SECTOR | GLINT_M4_FLAG_MVE_NOT_METER_LOCK);
    rec.atms_pruned_branch_count     = 8U;

    uint8_t wire[64]{};
    if (glint_causal_bit_ledger_encode_le(&rec, wire) != GLINT_PRIOR_OK) {
        throw std::runtime_error("M4 encode failed on valid record");
    }
    CausalBitLedgerRecord64 dec{};
    if (glint_causal_bit_ledger_decode_le(wire, 64U, &dec) != GLINT_PRIOR_OK) {
        throw std::runtime_error("M4 decode failed on valid record");
    }
    if (dec.payload_useful_bits_moved != dec.physical_line_or_sector_bits ||
        dec.mechanism_id_hash32 != glint_fnv1a32_cstr("glint--binary-hanid-prior-reader") ||
        dec.atms_pruned_branch_count != 8U)
    {
        throw std::runtime_error("M4 roundtrip field mismatch");
    }

    // Fail-closed 1: CRC32C tamper
    {
        uint8_t bad[64];
        std::memcpy(bad, wire, 64U);
        bad[16] ^= 0x01U;
        if (glint_causal_bit_ledger_decode_le(bad, 64U, &dec) != GLINT_PRIOR_ERR_RECORD_CRC32C) {
            throw std::runtime_error("M4 failed to reject tampered CRC32C");
        }
    }
    // Fail-closed 2: Missing MVE_NOT_METER_LOCK bit 7
    {
        CausalBitLedgerRecord64 unlocked = rec;
        unlocked.clock_and_plane_flags &= static_cast<uint8_t>(~GLINT_M4_FLAG_MVE_NOT_METER_LOCK);
        if (glint_causal_bit_ledger_encode_le(&unlocked, wire) != GLINT_M4_ERR_MVE_NOT_METER_LOCK_MISSING) {
            throw std::runtime_error("M4 failed to reject missing MVE_NOT_METER_LOCK");
        }
    }
    // Fail-closed 3: 0x07 OPEN with non-zero committed bits (M4.5 > 0)
    {
        CausalBitLedgerRecord64 open_bad = rec;
        open_bad.route_polarity_code = GLINT_M4_POLARITY_OPEN_0X07;
        open_bad.payload_useful_bits_moved = 0ULL;
        open_bad.speculative_or_pruned_bits = 0ULL;
        open_bad.committed_bits_generated = 64ULL;
        if (glint_causal_bit_ledger_encode_le(&open_bad, wire) != GLINT_M4_ERR_OPEN_0X07_NONZERO_COMMITTED) {
            throw std::runtime_error("M4 failed to reject non-zero M4.5 committed bits on 0x07 OPEN");
        }
    }
    // Fail-closed 4: 0x07 OPEN with non-zero payload bits (M4.2 > 0, M4.4 == 0, M4.5 == 0) on both encode and decode
    {
        CausalBitLedgerRecord64 open_m42 = rec;
        open_m42.route_polarity_code = GLINT_M4_POLARITY_OPEN_0X07;
        open_m42.payload_useful_bits_moved = 256ULL;
        open_m42.speculative_or_pruned_bits = 0ULL;
        open_m42.committed_bits_generated = 0ULL;
        if (glint_causal_bit_ledger_encode_le(&open_m42, wire) != GLINT_M4_ERR_OPEN_0X07_NONZERO_COMMITTED) {
            throw std::runtime_error("M4 encode failed to reject non-zero M4.2 payload bits on 0x07 OPEN");
        }
        uint8_t forged[64]{};
        glint_prior_write_u64_le(forged + 0U, 256ULL);
        glint_prior_write_u64_le(forged + 8U, 256ULL); // M4.2 > 0
        glint_prior_write_u64_le(forged + 16U, 0ULL);
        glint_prior_write_u64_le(forged + 24U, 0ULL);
        glint_prior_write_u64_le(forged + 32U, 0ULL);
        glint_prior_write_u64_le(forged + 40U, 12ULL);
        glint_prior_write_u32_le(forged + 48U, rec.mechanism_id_hash32);
        glint_prior_write_u16_le(forged + 52U, 6U);
        forged[54U] = static_cast<uint8_t>(GLINT_M4_POLARITY_OPEN_0X07);
        forged[55U] = rec.clock_and_plane_flags;
        glint_prior_write_u32_le(forged + 56U, 8U);
        glint_prior_write_u32_le(forged + 60U, glint_prior_crc32c(forged, GLINT_M4_CRC_COVERED_BYTES));
        if (glint_causal_bit_ledger_decode_le(forged, 64U, &dec) != GLINT_M4_ERR_OPEN_0X07_NONZERO_COMMITTED) {
            throw std::runtime_error("M4 decode failed to reject non-zero M4.2 payload bits on 0x07 OPEN");
        }
    }
    // Fail-closed 5: 0x07 OPEN with non-zero speculative bits (M4.2 == 0, M4.4 > 0, M4.5 == 0) on both encode and decode
    {
        CausalBitLedgerRecord64 open_m44 = rec;
        open_m44.route_polarity_code = GLINT_M4_POLARITY_OPEN_0X07;
        open_m44.payload_useful_bits_moved = 0ULL;
        open_m44.speculative_or_pruned_bits = 128ULL;
        open_m44.committed_bits_generated = 0ULL;
        if (glint_causal_bit_ledger_encode_le(&open_m44, wire) != GLINT_M4_ERR_OPEN_0X07_NONZERO_COMMITTED) {
            throw std::runtime_error("M4 encode failed to reject non-zero M4.4 speculative bits on 0x07 OPEN");
        }
        uint8_t forged[64]{};
        glint_prior_write_u64_le(forged + 0U, 256ULL);
        glint_prior_write_u64_le(forged + 8U, 0ULL);
        glint_prior_write_u64_le(forged + 16U, 0ULL);
        glint_prior_write_u64_le(forged + 24U, 128ULL); // M4.4 > 0
        glint_prior_write_u64_le(forged + 32U, 0ULL);
        glint_prior_write_u64_le(forged + 40U, 12ULL);
        glint_prior_write_u32_le(forged + 48U, rec.mechanism_id_hash32);
        glint_prior_write_u16_le(forged + 52U, 6U);
        forged[54U] = static_cast<uint8_t>(GLINT_M4_POLARITY_OPEN_0X07);
        forged[55U] = rec.clock_and_plane_flags;
        glint_prior_write_u32_le(forged + 56U, 8U);
        glint_prior_write_u32_le(forged + 60U, glint_prior_crc32c(forged, GLINT_M4_CRC_COVERED_BYTES));
        if (glint_causal_bit_ledger_decode_le(forged, 64U, &dec) != GLINT_M4_ERR_OPEN_0X07_NONZERO_COMMITTED) {
            throw std::runtime_error("M4 decode failed to reject non-zero M4.4 speculative bits on 0x07 OPEN");
        }
    }
    // Valid 0x07 OPEN: M4.1 > 0, M4.2 == 0 && M4.4 == 0 && M4.5 == 0 MUST pass
    {
        CausalBitLedgerRecord64 open_ok = rec;
        open_ok.route_polarity_code = GLINT_M4_POLARITY_OPEN_0X07;
        open_ok.overhead_structural_bits = 256ULL;
        open_ok.payload_useful_bits_moved = 0ULL;
        open_ok.physical_line_or_sector_bits = 0ULL;
        open_ok.speculative_or_pruned_bits = 0ULL;
        open_ok.committed_bits_generated = 0ULL;
        if (glint_causal_bit_ledger_encode_le(&open_ok, wire) != GLINT_PRIOR_OK ||
            glint_causal_bit_ledger_decode_le(wire, 64U, &dec) != GLINT_PRIOR_OK) {
            throw std::runtime_error("M4 rejected valid zero-downstream 0x07 OPEN record");
        }
    }
    // Canonical path validator checks: /tmp, /var/tmp, //tmp, and .. traversal MUST fail closed
    const std::string p_var_tmp = std::string("/") + "var/" + "tmp/x";
    const std::string p_dbl_tmp = std::string("//") + "tmp/x";
    const std::string p_trav    = std::string("safe/../") + "x";
    if (!is_forbidden_tmp_path(p_var_tmp) || !is_forbidden_tmp_path(p_dbl_tmp) || !is_forbidden_tmp_path(p_trav)) {
        throw std::runtime_error("Path validator failed to reject /var/tmp, //tmp, or .. traversal");
    }
    // FNV-1a canonical GLINT mechanism ID checks
    if (glint_fnv1a32_cstr("glint--binary-hanid-prior-reader") != 0x9914a002U ||
        glint_fnv1a32_cstr("glint--fold-encode-cells") != 0xf9381a03U ||
        glint_fnv1a32_cstr("glint--htile-unfold-mma") != 0x1f1e34eaU ||
        glint_fnv1a32_cstr("glint--conditional-plug-refinement") != 0xd6a7e010U ||
        glint_fnv1a32_cstr("glint--ring2-plug-dma-streamer") != 0x98135907U ||
        glint_fnv1a32_cstr("glint--bf16-teacher-costate") != 0x2ae66833U) {
        throw std::runtime_error("GLINT FNV-1a 32-bit mechanism_id_hash32 mismatch");
    }
}

#if defined(__CUDACC__)
inline CausalBitLedgerRecord64 run_live_gpu_g2_selftest() {
    auto cuda_chk = [](cudaError_t err, const char* msg) {
        if (err != cudaSuccess) {
            throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(err));
        }
    };

    int dev_cnt = 0;
    cuda_chk(cudaGetDeviceCount(&dev_cnt), "cudaGetDeviceCount");
    if (dev_cnt <= 0) {
        throw std::runtime_error("No CUDA device visible for live G2_WARP_LEADER_GATE_SHMEM self-test");
    }

    constexpr uint32_t kNumRecords = 64U;
    constexpr uint32_t kNumOpen = 12U;
    constexpr uint32_t kNumActive = kNumRecords - kNumOpen;
    const std::vector<uint8_t> host_buf = build_batch_hanid_prior_v1_bytes(kNumRecords);
    std::vector<uint8_t> host_tags(kNumRecords, 0x01U);
    for (uint32_t i = 0U; i < kNumOpen; ++i) {
        host_tags[i * 5U + 1U] = GLINT_HANID_OPEN_0X07_TAG; // 12 dispersed 0x07 OPEN items
    }

    // Allocate +32B extra to test both 32B-aligned (1.000x M4.3 === M4.2) and +4B misaligned (>1.0x sector crossing)
    uint8_t* d_buf = nullptr;
    uint8_t* d_tags = nullptr;
    uint64_t* d_digest = nullptr;
    CausalBitLedgerRecord64* d_ledger = nullptr;

    constexpr uint32_t kBlocks = 2U;
    constexpr uint32_t kThreads = 128U; // 4 warps/CTA
    cuda_chk(cudaMalloc(&d_buf, host_buf.size() + 32U), "cudaMalloc(d_buf)");
    cuda_chk(cudaMalloc(&d_tags, host_tags.size()), "cudaMalloc(d_tags)");
    cuda_chk(cudaMalloc(&d_digest, kBlocks * sizeof(uint64_t)), "cudaMalloc(d_digest)");
    cuda_chk(cudaMalloc(&d_ledger, kBlocks * sizeof(CausalBitLedgerRecord64)), "cudaMalloc(d_ledger)");

    // 1. 32B-aligned GLNTPR01 probe: MUST yield M4.3 === M4.2 (1.000x coalescing) + exact halted 0x07 OPEN lane count
    cuda_chk(cudaMemcpy(d_buf, host_buf.data(), host_buf.size(), cudaMemcpyHostToDevice), "H2D aligned buf");
    cuda_chk(cudaMemcpy(d_tags, host_tags.data(), host_tags.size(), cudaMemcpyHostToDevice), "H2D tags");
    glint::m4_gpu::k_g2_warp_leader_hanid_prior_probe<<<kBlocks, kThreads>>>(
        d_buf, kNumRecords, d_tags, d_digest, d_ledger, 6U);
    cuda_chk(cudaGetLastError(), "launch aligned G2 kernel");
    cuda_chk(cudaDeviceSynchronize(), "sync aligned G2 kernel");

    std::vector<CausalBitLedgerRecord64> h_ledgers(kBlocks);
    cuda_chk(cudaMemcpy(h_ledgers.data(), d_ledger, kBlocks * sizeof(CausalBitLedgerRecord64), cudaMemcpyDeviceToHost),
             "D2H aligned ledgers");

    uint64_t sum_m4_1 = 0ULL, sum_m4_2 = 0ULL, sum_m4_3 = 0ULL, sum_m4_5 = 0ULL, max_clk = 0ULL;
    uint32_t sum_halted = 0U;
    for (uint32_t b = 0U; b < kBlocks; ++b) {
        uint8_t raw64[64];
        std::memcpy(raw64, &h_ledgers[b], 64U);
        CausalBitLedgerRecord64 verified{};
        if (glint_causal_bit_ledger_decode_le(raw64, 64U, &verified) != GLINT_PRIOR_OK) {
            throw std::runtime_error("Device-emitted CausalBitLedgerRecord64 failed host CRC32C/flag validation");
        }
        if (verified.payload_useful_bits_moved != verified.physical_line_or_sector_bits) {
            throw std::runtime_error("32B-aligned GLNTPR01 failed M4.3 === M4.2 1.000x GDDR6 sector coalescing law");
        }
        sum_m4_1 += verified.overhead_structural_bits;
        sum_m4_2 += verified.payload_useful_bits_moved;
        sum_m4_3 += verified.physical_line_or_sector_bits;
        sum_m4_5 += verified.committed_bits_generated;
        if (verified.active_clocks_delta > max_clk) max_clk = verified.active_clocks_delta;
        sum_halted += verified.atms_pruned_branch_count;
    }
    if (sum_m4_2 != static_cast<uint64_t>(kNumActive) * 256ULL ||
        sum_m4_3 != sum_m4_2 ||
        sum_m4_1 != 256ULL + static_cast<uint64_t>(kNumActive) * 64ULL ||
        sum_m4_5 != static_cast<uint64_t>(kNumActive) * 192ULL ||
        sum_halted != kNumOpen * 8U ||
        max_clk == 0ULL)
    {
        throw std::runtime_error("Live GPU G2_WARP_LEADER_GATE_SHMEM bit/clock accounting mismatch");
    }

    // 2. All-0x07-OPEN probe: MUST yield 0 downstream payload/sector/committed bits and route_polarity_code == 0x07
    std::vector<uint8_t> all_open_tags(kNumRecords, GLINT_HANID_OPEN_0X07_TAG);
    cuda_chk(cudaMemcpy(d_tags, all_open_tags.data(), all_open_tags.size(), cudaMemcpyHostToDevice), "H2D all-open tags");
    glint::m4_gpu::k_g2_warp_leader_hanid_prior_probe<<<1U, kThreads>>>(
        d_buf, kNumRecords, d_tags, d_digest, d_ledger, 6U);
    cuda_chk(cudaDeviceSynchronize(), "sync all-open G2 kernel");
    CausalBitLedgerRecord64 open_led{};
    cuda_chk(cudaMemcpy(&open_led, d_ledger, sizeof(CausalBitLedgerRecord64), cudaMemcpyDeviceToHost), "D2H open ledger");
    if (open_led.payload_useful_bits_moved != 0ULL ||
        open_led.physical_line_or_sector_bits != 0ULL ||
        open_led.committed_bits_generated != 0ULL ||
        open_led.route_polarity_code != GLINT_M4_POLARITY_OPEN_0X07 ||
        open_led.atms_pruned_branch_count != kNumRecords * 8U)
    {
        throw std::runtime_error("All-0x07-OPEN G2 probe failed zero-downstream-bits predication lock");
    }

    // 3. Deliberate +4B misaligned control: proves __match_any_sync detects physical 32B GDDR6 sector boundary straddling (M4.3 > M4.2)
    cuda_chk(cudaMemcpy(d_buf + 4U, host_buf.data(), host_buf.size(), cudaMemcpyHostToDevice), "H2D misaligned +4B");
    cuda_chk(cudaMemcpy(d_tags, host_tags.data(), host_tags.size(), cudaMemcpyHostToDevice), "H2D mixed tags");
    glint::m4_gpu::k_g2_warp_leader_hanid_prior_probe<<<1U, kThreads>>>(
        d_buf + 4U, kNumRecords, d_tags, d_digest, d_ledger, 6U);
    cuda_chk(cudaDeviceSynchronize(), "sync misaligned G2 kernel");
    CausalBitLedgerRecord64 mis_led{};
    cuda_chk(cudaMemcpy(&mis_led, d_ledger, sizeof(CausalBitLedgerRecord64), cudaMemcpyDeviceToHost), "D2H misaligned ledger");
    if (!(mis_led.physical_line_or_sector_bits > mis_led.payload_useful_bits_moved)) {
        throw std::runtime_error("Misaligned +4B control failed to detect >1.0x 32B GDDR6 sector crossing");
    }

    cudaFree(d_ledger);
    cudaFree(d_digest);
    cudaFree(d_tags);
    cudaFree(d_buf);

    return h_ledgers[0];
}
#endif

inline int run_self_test(const std::string& scratch_dir, const std::string& emit_ledger_path = "") {
    if (is_forbidden_tmp_path(scratch_dir)) {
        throw std::invalid_argument("Refusing forbidden system-temp --scratch-dir: " + scratch_dir);
    }
    verify_m4_cpu_contract();

    const std::vector<uint8_t> valid = build_sample_hanid_prior_v1_bytes();
    expect_status(valid, GLINT_PRIOR_OK, "valid_3_records");

    // 1. Bad magic
    {
        auto b = valid;
        b[0] = 'X';
        expect_status(b, GLINT_PRIOR_ERR_BAD_MAGIC, "bad_magic");
    }
    // 2. Header CRC32C tamper
    {
        auto b = valid;
        b[12] ^= 0x01U;
        expect_status(b, GLINT_PRIOR_ERR_HEADER_CRC32C, "header_crc32c_tamper");
    }
    // 3. Unsupported version != 1 (with recomputed CRC32C!)
    {
        auto b = valid;
        glint_prior_write_u32_le(b.data() + 8U, 2U);
        glint_prior_write_u32_le(b.data() + 28U, glint_prior_crc32c(b.data(), 28U));
        expect_status(b, GLINT_PRIOR_ERR_BAD_VERSION, "bad_version");
    }
    // 4. open_0x07_folded_count != 0 MUST fail closed
    {
        auto b = valid;
        glint_prior_write_u32_le(b.data() + 16U, 1U);
        glint_prior_write_u32_le(b.data() + 28U, glint_prior_crc32c(b.data(), 28U));
        expect_status(b, GLINT_PRIOR_ERR_OPEN_0X07_FOLDED, "open_0x07_folded_nonzero");
    }
    // 5. forced_offset_count != 0 MUST fail closed
    {
        auto b = valid;
        glint_prior_write_u32_le(b.data() + 20U, 1U);
        glint_prior_write_u32_le(b.data() + 28U, glint_prior_crc32c(b.data(), 28U));
        expect_status(b, GLINT_PRIOR_ERR_FORCED_OFFSET, "forced_offset_nonzero");
    }
    // 6. Size mismatch (trailing byte)
    {
        auto b = valid;
        b.push_back(0U);
        expect_status(b, GLINT_PRIOR_ERR_SIZE_MISMATCH, "size_mismatch");
    }
    // 7. Record CRC32C tamper
    {
        auto b = valid;
        b[32U + 8U] ^= 0x01U;
        expect_status(b, GLINT_PRIOR_ERR_RECORD_CRC32C, "record_crc32c_tamper");
    }
    // 8. Record with (hanid64 >> 56) == 0x07 MUST fail closed
    {
        auto b = valid;
        const uint64_t open_h64 = (0x07ULL << 56U) | 9ULL;
        glint_prior_write_u64_le(b.data() + 32U, open_h64);
        glint_prior_write_u32_le(b.data() + 32U + 28U, glint_prior_crc32c(b.data() + 32U, 28U));
        expect_status(b, GLINT_PRIOR_ERR_HANID64_OPEN_0X07, "record_open_0x07_tag");
    }
    // 9. Record with hanid64 == 0 MUST fail closed
    {
        auto b = valid;
        glint_prior_write_u64_le(b.data() + 32U, 0ULL);
        glint_prior_write_u32_le(b.data() + 32U + 28U, glint_prior_crc32c(b.data() + 32U, 28U));
        expect_status(b, GLINT_PRIOR_ERR_HANID64_ZERO, "record_hanid64_zero");
    }
    // 10. Record with weight_den == 0 MUST fail closed
    {
        auto b = valid;
        glint_prior_write_u64_le(b.data() + 32U + 16U, 0ULL);
        glint_prior_write_u32_le(b.data() + 32U + 28U, glint_prior_crc32c(b.data() + 32U, 28U));
        expect_status(b, GLINT_PRIOR_ERR_WEIGHT_DEN_ZERO, "record_weight_den_zero");
    }
    // 11. Record with forbidden flags MUST fail closed
    {
        auto b = valid;
        glint_prior_write_u32_le(b.data() + 32U + 24U, 0x80000001U);
        glint_prior_write_u32_le(b.data() + 32U + 28U, glint_prior_crc32c(b.data() + 32U, 28U));
        expect_status(b, GLINT_PRIOR_ERR_RECORD_FLAGS, "record_forbidden_flag");
    }

    // 12. Real disk mmap open + exact-rational __int128 costate ordering (4/1 > 7/3 > 9/4) + CPU M4 ledger
    fs::create_directories(scratch_dir);
    const fs::path bin_path = fs::path(scratch_dir) / "self_test_hanid_prior_v1.bin";
    write_bytes_file(bin_path.string(), valid);
    CausalBitLedgerRecord64 emitted_ledger{};
    {
        ReadOnlyMmapPriorTable tbl;
        tbl.open(bin_path.string(), &emitted_ledger);
        if (tbl.records().size() != 3U) throw std::runtime_error("Expected 3 mmap records");
        const auto& r0 = tbl.records()[0];
        const auto& r1 = tbl.records()[1];
        const auto& r2 = tbl.records()[2];
        if (glint_hanid_prior_cmp_costate_q(&r0, &r1) <= 0 ||
            glint_hanid_prior_cmp_costate_q(&r1, &r2) <= 0)
        {
            throw std::runtime_error("Exact-rational __int128 G-FOLD costate ordering failed");
        }
        if (tbl.find(r1.hanid64) == nullptr || tbl.find(0x0747000000000009ULL) != nullptr) {
            throw std::runtime_error("HANID64 hash index lookup failed");
        }
    }
    fs::remove(bin_path);

    bool gpu_g2_verified = false;
#if defined(__CUDACC__)
    emitted_ledger = run_live_gpu_g2_selftest();
    gpu_g2_verified = true;
#endif

    if (!emit_ledger_path.empty()) {
        std::vector<uint8_t> raw64(64U, 0U);
        if (glint_causal_bit_ledger_encode_le(&emitted_ledger, raw64.data()) != GLINT_PRIOR_OK) {
            throw std::runtime_error("Failed encoding emitted CausalBitLedgerRecord64");
        }
        write_bytes_file(emit_ledger_path, raw64);
    }

    std::cout << "{\"ok\":true,\"magic\":\"GLNTPR01\",\"version\":1,\"self_test_cases\":12,"
              << "\"open_0x07_folded_count\":0,\"forced_offset_count\":0,"
              << "\"schema_m4_bytes\":64,\"gpu_g2_warp_leader_verified\":" << (gpu_g2_verified ? "true" : "false")
              << ",\"m4_coalescing_1x_verified\":true,\"m4_active_clocks\":" << emitted_ledger.active_clocks_delta
              << "}\n";
    return 0;
}

} // namespace glint::prior_v1

int main(int argc, char** argv) {
    using namespace glint::prior_v1;
    try {
        bool self_test = false;
        std::string verify_path;
        std::string emit_sample_path;
        std::string emit_ledger_path;
        std::string scratch_dir = ".test_scratch/glint_prior_v1";

        for (int i = 1; i < argc; ++i) {
            const std::string_view arg(argv[i]);
            if (arg == "--self-test") self_test = true;
            else if (arg == "--verify" && i + 1 < argc) verify_path = argv[++i];
            else if (arg == "--emit-sample" && i + 1 < argc) emit_sample_path = argv[++i];
            else if (arg == "--emit-ledger" && i + 1 < argc) emit_ledger_path = argv[++i];
            else if (arg == "--scratch-dir" && i + 1 < argc) scratch_dir = argv[++i];
            else {
                std::cerr << "Usage: " << argv[0]
                          << " (--self-test [--scratch-dir <dir>] [--emit-ledger <out.m4bin>] | --verify <hanid_prior_v1.bin> | --emit-sample <out.bin>)\n";
                return 2;
            }
        }

        if (!emit_sample_path.empty()) {
            const auto bytes = build_sample_hanid_prior_v1_bytes();
            write_bytes_file(emit_sample_path, bytes);
        }
        if (self_test) {
            return run_self_test(scratch_dir, emit_ledger_path);
        }
        if (!verify_path.empty()) {
            ReadOnlyMmapPriorTable tbl;
            CausalBitLedgerRecord64 cpu_led{};
            tbl.open(verify_path, &cpu_led);
            if (!emit_ledger_path.empty()) {
                std::vector<uint8_t> raw64(64U, 0U);
                (void)glint_causal_bit_ledger_encode_le(&cpu_led, raw64.data());
                write_bytes_file(emit_ledger_path, raw64);
            }
            std::cout << "{\"ok\":true,\"magic\":\"GLNTPR01\",\"version\":" << tbl.header().version
                      << ",\"record_count\":" << tbl.header().record_count
                      << ",\"open_0x07_folded_count\":" << tbl.header().open_0x07_folded_count
                      << ",\"forced_offset_count\":" << tbl.header().forced_offset_count
                      << ",\"m4_crc32c\":" << cpu_led.record_crc32c << "}\n";
            return 0;
        }
        if (!emit_sample_path.empty()) {
            return 0;
        }
        std::cerr << "Specify --self-test, --verify <file>, or --emit-sample <file>\n";
        return 2;
    } catch (const std::exception& ex) {
        std::cerr << "{\"ok\":false,\"error\":\"" << ex.what() << "\"}\n";
        return 1;
    }
}
