// GLNTPR01 Native C++20 Read-Only mmap Loader, Verifier & Self-Test CLI (WC-6).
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
    if (p.empty()) return true;
    const std::string sys_tmp = std::string("/") + "tmp";
    const std::string sys_tmp_slash = sys_tmp + "/";
    std::error_code ec;
    const std::string ns = fs::path(p).lexically_normal().string();
    if (ns == sys_tmp || ns.rfind(sys_tmp_slash, 0U) == 0U) return true;
    const fs::path abs_p = fs::weakly_canonical(fs::path(p), ec);
    if (!ec) {
        const std::string as = abs_p.string();
        if (as == sys_tmp || as.rfind(sys_tmp_slash, 0U) == 0U) return true;
    }
    return false;
}

class ReadOnlyMmapPriorTable {
public:
    ReadOnlyMmapPriorTable() = default;
    ReadOnlyMmapPriorTable(const ReadOnlyMmapPriorTable&) = delete;
    ReadOnlyMmapPriorTable& operator=(const ReadOnlyMmapPriorTable&) = delete;

    ~ReadOnlyMmapPriorTable() { close(); }

    void open(const std::string& path) {
        close();
        if (is_forbidden_tmp_path(path)) {
            throw std::invalid_argument("Refusing forbidden system-temp path: " + path);
        }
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

inline void write_bytes_file(const std::string& path, const std::vector<uint8_t>& bytes) {
    if (is_forbidden_tmp_path(path)) {
        throw std::invalid_argument("Refusing forbidden system-temp output path: " + path);
    }
    fs::create_directories(fs::path(path).parent_path());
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

inline int run_self_test(const std::string& scratch_dir) {
    if (is_forbidden_tmp_path(scratch_dir)) {
        throw std::invalid_argument("Refusing forbidden system-temp --scratch-dir: " + scratch_dir);
    }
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

    // 12. Real disk mmap open + exact-rational __int128 costate ordering (4/1 > 7/3 > 9/4)
    fs::create_directories(scratch_dir);
    const fs::path bin_path = fs::path(scratch_dir) / "self_test_hanid_prior_v1.bin";
    write_bytes_file(bin_path.string(), valid);
    {
        ReadOnlyMmapPriorTable tbl;
        tbl.open(bin_path.string());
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
    std::cout << "{\"ok\":true,\"magic\":\"GLNTPR01\",\"version\":1,\"self_test_cases\":12,"
              << "\"open_0x07_folded_count\":0,\"forced_offset_count\":0}\n";
    return 0;
}

} // namespace glint::prior_v1

int main(int argc, char** argv) {
    using namespace glint::prior_v1;
    try {
        bool self_test = false;
        std::string verify_path;
        std::string emit_sample_path;
        std::string scratch_dir = ".test_scratch/glint_prior_v1";

        for (int i = 1; i < argc; ++i) {
            const std::string_view arg(argv[i]);
            if (arg == "--self-test") self_test = true;
            else if (arg == "--verify" && i + 1 < argc) verify_path = argv[++i];
            else if (arg == "--emit-sample" && i + 1 < argc) emit_sample_path = argv[++i];
            else if (arg == "--scratch-dir" && i + 1 < argc) scratch_dir = argv[++i];
            else {
                std::cerr << "Usage: " << argv[0]
                          << " (--self-test [--scratch-dir <dir>] | --verify <hanid_prior_v1.bin> | --emit-sample <out.bin>)\n";
                return 2;
            }
        }

        if (!emit_sample_path.empty()) {
            const auto bytes = build_sample_hanid_prior_v1_bytes();
            write_bytes_file(emit_sample_path, bytes);
        }
        if (self_test) {
            return run_self_test(scratch_dir);
        }
        if (!verify_path.empty()) {
            ReadOnlyMmapPriorTable tbl;
            tbl.open(verify_path);
            std::cout << "{\"ok\":true,\"magic\":\"GLNTPR01\",\"version\":" << tbl.header().version
                      << ",\"record_count\":" << tbl.header().record_count
                      << ",\"open_0x07_folded_count\":" << tbl.header().open_0x07_folded_count
                      << ",\"forced_offset_count\":" << tbl.header().forced_offset_count << "}\n";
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
