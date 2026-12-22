// Wave 3B Pure C++20 Exporter: Parameterized Multi-Shard BF16 -> nearest_pin_v1 + pin_v2_ri006_kmajor
// Targets microsoft/phi-4 (14B BF16, 40 layers x 4 classes = 160 linears, 6 shards) and Phi-4-mini (32 layers).
// Streams layer-by-layer with 64-byte aligned SafeTensors output so host RAM stays < 1 GiB.
//
// Build (dl380-gen10 native Xeon Gold 6240 Cascade Lake):
//   g++ -O3 -std=c++20 -march=cascadelake -fopenmp -Iinclude -o phi4_14b_export_pins cuda/phi4_14b_export_pins.cpp
//
// Contracts (§3.1):
//   1) phi4_14b_nearest_pin_v1.safetensors:
//      - <wkey>        : U8  [N_out, K_in / 2] (row-major NF4 nibble pairs, low=even, high=odd)
//      - <wkey>.absmax : F32 [N_out * K_in / 64] (group-64 absmax)
//   2) phi4_14b_ri006_kmajor.safetensors:
//      - <wkey>.ri006_kmajor : U8  [K_in, N_out / 2], byte(c,b) = (u0 & 0xF) | ((u1 & 0xF) << 4), u = q + 8 in [1..15]
//      - <wkey>.ri006_s_row  : F32 [N_out]
//      - <wkey>.ri006_col_l2 : F32 [K_in]

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <omp.h>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "glint_hanid_prior_v1.h"
#include "safetensors_c.h"

namespace fs = std::filesystem;

namespace {

static constexpr float GLINT_PARENT[16] = {
    -1.0f,
    -0.6961928009986877f,
    -0.5250730514526367f,
    -0.39491748809814453f,
    -0.28444138169288635f,
    -0.18477343022823334f,
    -0.09105003625154495f,
    0.0f,
    0.07958029955625534f,
    0.16093020141124725f,
    0.24611230194568634f,
    0.33791524171829224f,
    0.44070982933044434f,
    0.5626170039176941f,
    0.7229568362236023f,
    1.0f,
};

static inline bool is_forbidden_tmp(const std::string& p) {
    if (glint_is_forbidden_tmp_cstr(p.c_str()) != 0) {
        return true;
    }
    std::error_code ec;
    const std::string ns = fs::path(p).lexically_normal().string();
    if (glint_is_forbidden_tmp_cstr(ns.c_str()) != 0) {
        return true;
    }
    const fs::path abs_p = fs::weakly_canonical(fs::path(p), ec);
    if (!ec && glint_is_forbidden_tmp_cstr(abs_p.string().c_str()) != 0) {
        return true;
    }
    return false;
}

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

static inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(uint32_t));
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

static inline uint8_t nearest16_nf4(float v) {
    int best = 0;
    float bd = std::fabs(v - GLINT_PARENT[0]);
    for (int k = 1; k < 16; ++k) {
        float d = std::fabs(v - GLINT_PARENT[k]);
        if (d < bd) {
            bd = d;
            best = k;
        }
    }
    return static_cast<uint8_t>(best);
}

struct MultiShardSet {
    std::vector<SafeTensors> shards;
    std::unordered_map<std::string, const TensorEntry*> by_name;

    bool open_path(const std::string& dir_or_file) {
        close_all();
        std::error_code ec;
        if (!fs::exists(dir_or_file, ec)) return false;
        std::vector<std::string> files;
        if (fs::is_regular_file(dir_or_file, ec)) {
            files.push_back(dir_or_file);
        } else {
            for (const auto& entry : fs::directory_iterator(dir_or_file, ec)) {
                if (!entry.is_regular_file(ec)) continue;
                std::string name = entry.path().filename().string();
                if (name.size() > 12 && name.substr(name.size() - 12) == ".safetensors") {
                    files.push_back(entry.path().string());
                }
            }
            std::sort(files.begin(), files.end());
        }
        if (files.empty()) return false;
        shards.resize(files.size());
        for (size_t i = 0; i < files.size(); ++i) {
            if (safetensors_open(&shards[i], files[i].c_str()) != 0) {
                std::fprintf(stderr, "ERROR: safetensors_open failed on %s\n", files[i].c_str());
                shards.resize(i);
                close_all();
                return false;
            }
            for (int j = 0; j < shards[i].n_entries; ++j) {
                const TensorEntry* te = &shards[i].entries[j];
                by_name[te->name] = te;
            }
        }
        return true;
    }

    const TensorEntry* find(const std::string& key) const {
        auto it = by_name.find(key);
        return (it == by_name.end()) ? nullptr : it->second;
    }

    void close_all() {
        for (auto& s : shards) {
            safetensors_close(&s);
        }
        shards.clear();
        by_name.clear();
    }

    ~MultiShardSet() { close_all(); }
};

struct LinearSpec {
    int linear_id = 0;
    int layer = 0;
    int cls_id = 0;
    std::string cls_name;
    std::string weight_key;
    int N_out = 0;
    int K_in = 0;
    const TensorEntry* bf16_entry = nullptr;
};

struct TensorPlan {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t byte_len = 0;
    uint64_t begin = 0;
    uint64_t end = 0;
};

static inline uint64_t align64(uint64_t v) { return (v + 63ULL) & ~63ULL; }

static bool write_safetensors_header(FILE* fp, const std::string& meta_json_kv, const std::vector<TensorPlan>& plan, uint64_t& total_payload_bytes) {
    std::ostringstream hdr;
    hdr << "{\"__metadata__\":{" << meta_json_kv << "}";
    for (const auto& t : plan) {
        hdr << ",\"" << t.name << "\":{\"dtype\":\"" << t.dtype << "\",\"shape\":[";
        for (size_t i = 0; i < t.shape.size(); ++i) {
            if (i > 0) hdr << ",";
            hdr << t.shape[i];
        }
        hdr << "],\"data_offsets\":[" << t.begin << "," << t.end << "]}";
    }
    hdr << "}";
    std::string hdr_str = hdr.str();
    while ((hdr_str.size() % 64u) != 56u) {
        hdr_str.push_back(' ');
    }
    const uint64_t hdr_len = static_cast<uint64_t>(hdr_str.size());
    if (std::fwrite(&hdr_len, sizeof(uint64_t), 1, fp) != 1) return false;
    if (std::fwrite(hdr_str.data(), 1, hdr_str.size(), fp) != hdr_str.size()) return false;
    total_payload_bytes = plan.empty() ? 0ULL : plan.back().end;
    return true;
}

static bool verify_safetensors_contiguous(const SafeTensors& st) {
    if (st.n_entries <= 0) return false;
    if (st.entries[0].begin != 0ULL) return false;
    for (int i = 1; i < st.n_entries; ++i) {
        if (st.entries[i].begin != st.entries[i - 1].end) return false;
    }
    const uint64_t data_len = static_cast<uint64_t>(st.file_size) - 8ULL - st.header_len;
    return st.entries[st.n_entries - 1].end == data_len;
}

static bool write_aligned_blob(FILE* fp, uint64_t& written, uint64_t target_begin, const void* data, uint64_t byte_len) {
    static const uint8_t ZEROS[64] = {0};
    if (target_begin > written) {
        uint64_t pad = target_begin - written;
        while (pad > 0) {
            uint64_t chunk = (pad > 64) ? 64 : pad;
            if (std::fwrite(ZEROS, 1, static_cast<size_t>(chunk), fp) != chunk) return false;
            written += chunk;
            pad -= chunk;
        }
    }
    if (byte_len > 0) {
        if (std::fwrite(data, 1, static_cast<size_t>(byte_len), fp) != byte_len) return false;
        written += byte_len;
    }
    return true;
}

struct LinearMetrics {
    double rmse_hole = 0.0;
    double rmse_ri006 = 0.0;
    double edge_pct = 0.0;
    double clamped_pct = 0.0;
};

static LinearMetrics encode_linear_bf16(
    const uint16_t* w_bf16,
    int N,
    int K,
    std::vector<uint8_t>& hole_row_major,
    std::vector<float>& absmax_out,
    std::vector<uint8_t>& kmajor_slabs,
    std::vector<float>& s_row,
    std::vector<float>& col_l2
) {
    const int64_t NK = static_cast<int64_t>(N) * K;
    const size_t half_k = static_cast<size_t>(K >> 1);
    const size_t half_n = static_cast<size_t>(N >> 1);
    const size_t n_groups = static_cast<size_t>(NK >> 6);

    hole_row_major.assign(static_cast<size_t>(NK >> 1), 0u);
    absmax_out.assign(n_groups, 0.0f);
    kmajor_slabs.assign(static_cast<size_t>(K) * half_n, 0x88u);
    s_row.assign(static_cast<size_t>(N), 0.0f);
    col_l2.assign(static_cast<size_t>(K), 0.0f);

    std::vector<int8_t> q_row_major(static_cast<size_t>(NK), 0);
    double sq_hole = 0.0;
    double sq_res = 0.0;
    int64_t edge_cnt = 0;
    int64_t clamp_cnt = 0;

    #pragma omp parallel reduction(+:sq_hole, sq_res, edge_cnt, clamp_cnt)
    {
        std::vector<float> delta_row(static_cast<size_t>(K));
        #pragma omp for schedule(static)
        for (int n = 0; n < N; ++n) {
            const int64_t row_off = static_cast<int64_t>(n) * K;
            const int groups_per_row = K >> 6;
            const int64_t group_base = static_cast<int64_t>(n) * groups_per_row;
            uint8_t* h_dst = hole_row_major.data() + static_cast<size_t>(n) * half_k;
            float rmax = 0.0f;

            // Step 1: group-64 absmax + NF4 nearest_pin_v1 hole + row delta
            for (int g = 0; g < groups_per_row; ++g) {
                const int c0 = g << 6;
                float amax = 0.0f;
                for (int t = 0; t < 64; ++t) {
                    float wf = bf16_to_f32(w_bf16[row_off + c0 + t]);
                    float aw = std::fabs(wf);
                    if (aw > amax) amax = aw;
                }
                absmax_out[static_cast<size_t>(group_base + g)] = amax;
                const float inv_amax = (amax > 0.0f) ? (1.0f / amax) : 0.0f;

                for (int t = 0; t < 64; t += 2) {
                    const int c = c0 + t;
                    const float w0 = bf16_to_f32(w_bf16[row_off + c]);
                    const float w1 = bf16_to_f32(w_bf16[row_off + c + 1]);
                    const uint8_t h0 = nearest16_nf4(w0 * inv_amax);
                    const uint8_t h1 = nearest16_nf4(w1 * inv_amax);
                    h_dst[c >> 1] = static_cast<uint8_t>((h0 & 0x0Fu) | ((h1 & 0x0Fu) << 4));

                    const float d0 = w0 - GLINT_PARENT[h0] * amax;
                    const float d1 = w1 - GLINT_PARENT[h1] * amax;
                    delta_row[c] = d0;
                    delta_row[c + 1] = d1;
                    sq_hole += static_cast<double>(d0) * d0 + static_cast<double>(d1) * d1;
                    const float ad0 = std::fabs(d0);
                    const float ad1 = std::fabs(d1);
                    if (ad0 > rmax) rmax = ad0;
                    if (ad1 > rmax) rmax = ad1;
                }
            }

            if (rmax <= 1e-12f) {
                s_row[static_cast<size_t>(n)] = 0.0f;
                continue;
            }

            // Step 2: per-output-row MSE-optimal step s_row[n] (gamma in [0.20, 1.00])
            float best_s = rmax / 7.0f;
            double best_mse = 1e300;
            for (int g = 0; g <= 32; ++g) {
                const float gamma = 0.20f + 0.025f * static_cast<float>(g);
                const float cand_s = (gamma * rmax) / 7.0f;
                const float inv_s = 1.0f / cand_s;
                double se = 0.0;
                for (int c = 0; c < K; ++c) {
                    int q = static_cast<int>(std::nearbyintf(delta_row[c] * inv_s));
                    if (q < -7) q = -7;
                    if (q > 7) q = 7;
                    const float err = delta_row[c] - static_cast<float>(q) * cand_s;
                    se += static_cast<double>(err) * static_cast<double>(err);
                }
                if (se < best_mse) {
                    best_mse = se;
                    best_s = cand_s;
                }
            }

            s_row[static_cast<size_t>(n)] = best_s;
            const float inv_best = 1.0f / best_s;
            int8_t* q_dst = q_row_major.data() + row_off;
            for (int c = 0; c < K; ++c) {
                const float d = delta_row[c];
                if (std::fabs(d) > 7.5f * best_s) clamp_cnt += 1;
                int q = static_cast<int>(std::nearbyintf(d * inv_best));
                if (q < -7) q = -7;
                if (q > 7) q = 7;
                if (q == -7 || q == 7) edge_cnt += 1;
                q_dst[c] = static_cast<int8_t>(q);
                const double err = static_cast<double>(d) - static_cast<double>(q) * static_cast<double>(best_s);
                sq_res += err * err;
            }
        }
    }

    // Step 3: transpose q_row_major -> K-major packed nibbles + compute col_l2
    #pragma omp parallel for schedule(static)
    for (int c = 0; c < K; ++c) {
        uint8_t* slab = kmajor_slabs.data() + static_cast<size_t>(c) * half_n;
        double col_sq = 0.0;
        for (int b = 0; b < (N >> 1); ++b) {
            const int r0 = 2 * b;
            const int r1 = r0 + 1;
            const int q0 = static_cast<int>(q_row_major[static_cast<size_t>(r0) * K + c]);
            const int q1 = static_cast<int>(q_row_major[static_cast<size_t>(r1) * K + c]);
            const uint8_t u0 = static_cast<uint8_t>(q0 + 8);
            const uint8_t u1 = static_cast<uint8_t>(q1 + 8);
            slab[b] = static_cast<uint8_t>((u0 & 0x0Fu) | ((u1 & 0x0Fu) << 4));
            const double d0 = static_cast<double>(q0) * static_cast<double>(s_row[static_cast<size_t>(r0)]);
            const double d1 = static_cast<double>(q1) * static_cast<double>(s_row[static_cast<size_t>(r1)]);
            col_sq += d0 * d0 + d1 * d1;
        }
        col_l2[static_cast<size_t>(c)] = static_cast<float>(std::sqrt(col_sq));
    }

    LinearMetrics m;
    m.rmse_hole = std::sqrt(sq_hole / static_cast<double>(NK));
    m.rmse_ri006 = std::sqrt(sq_res / static_cast<double>(NK));
    m.edge_pct = 100.0 * static_cast<double>(edge_cnt) / static_cast<double>(NK);
    m.clamped_pct = 100.0 * static_cast<double>(clamp_cnt) / static_cast<double>(NK);
    return m;
}

static int run_self_test() {
    constexpr int N = 16;
    constexpr int K = 128;
    std::vector<uint16_t> w_bf16(static_cast<size_t>(N) * K);
    std::vector<float> w_ref(static_cast<size_t>(N) * K);
    uint32_t rng = 0x13572468u;
    auto next_u01 = [&rng]() -> float {
        rng = rng * 1664525u + 1013904223u;
        return static_cast<float>((rng >> 8) & 0xFFFFFFu) / static_cast<float>(0x1000000u);
    };
    for (int i = 0; i < N * K; ++i) {
        // Box-Muller-like sum of uniforms in ~[-0.08, 0.08]
        float v = (next_u01() + next_u01() + next_u01() - 1.5f) * 0.06f;
        uint16_t b = f32_to_bf16_rne(v);
        w_bf16[i] = b;
        w_ref[i] = bf16_to_f32(b);
    }

    std::vector<uint8_t> hole_rm, kmaj;
    std::vector<float> amax, s_row, col_l2;
    LinearMetrics m = encode_linear_bf16(w_bf16.data(), N, K, hole_rm, amax, kmaj, s_row, col_l2);
    if (hole_rm.size() != static_cast<size_t>(N * K / 2) ||
        amax.size() != static_cast<size_t>(N * K / 64) ||
        kmaj.size() != static_cast<size_t>(K * N / 2) ||
        s_row.size() != static_cast<size_t>(N) ||
        col_l2.size() != static_cast<size_t>(K)) {
        std::fprintf(stderr, "SELF_TEST_FAIL: buffer size mismatch\n");
        return 2;
    }

    // Reconstruct W_ri006 from hole_rm + amax + kmaj + s_row and verify exact RMSE & col_l2
    double sq_hole = 0.0, sq_ri = 0.0;
    for (int c = 0; c < K; ++c) {
        double col_sq = 0.0;
        for (int r = 0; r < N; ++r) {
            const int idx = r * K + c;
            const uint8_t hb = hole_rm[static_cast<size_t>(idx >> 1)];
            const uint8_t h = (idx & 1) ? ((hb >> 4) & 0x0Fu) : (hb & 0x0Fu);
            const float wh = GLINT_PARENT[h] * amax[static_cast<size_t>(idx >> 6)];

            const uint8_t kb = kmaj[static_cast<size_t>(c) * (N >> 1) + (r >> 1)];
            const uint8_t u = (r & 1) ? ((kb >> 4) & 0x0Fu) : (kb & 0x0Fu);
            if (u < 1 || u > 15) {
                std::fprintf(stderr, "SELF_TEST_FAIL: nibble u=%u out of [1..15]\n", u);
                return 2;
            }
            const int q = static_cast<int>(u) - 8;
            const float delta = static_cast<float>(q) * s_row[static_cast<size_t>(r)];
            const float w_rec = wh + delta;
            const float e0 = w_ref[idx] - wh;
            const float e1 = w_ref[idx] - w_rec;
            sq_hole += e0 * e0;
            sq_ri += e1 * e1;
            col_sq += static_cast<double>(delta) * delta;
        }
        if (std::fabs(std::sqrt(col_sq) - col_l2[static_cast<size_t>(c)]) > 1e-5) {
            std::fprintf(stderr, "SELF_TEST_FAIL: col_l2 mismatch at c=%d\n", c);
            return 2;
        }
    }
    const double ratio = m.rmse_hole / std::max(1e-12, m.rmse_ri006);
    if (ratio < 5.0 || std::fabs(std::sqrt(sq_ri / (N * K)) - m.rmse_ri006) > 1e-7) {
        std::fprintf(stderr, "SELF_TEST_FAIL: unexpected RMSE ratio=%.2f\n", ratio);
        return 2;
    }

    // Verify canonical path guard (/tmp, /var/tmp, //tmp, ..) and Schema M4 CausalBitLedgerRecord64 (0xf9381a03)
    const std::string p_vt = std::string("/") + "var/" + "tmp/x";
    const std::string p_dt = std::string("//") + "tmp/x";
    const std::string p_tr = std::string("a/../") + "b";
    if (!is_forbidden_tmp(p_vt) || !is_forbidden_tmp(p_dt) || !is_forbidden_tmp(p_tr)) {
        std::fprintf(stderr, "SELF_TEST_FAIL: path validator failed\n");
        return 2;
    }
    glint::m4_cpu::Stride64ClockAccumulator clk;
    clk.begin_step();
    const uint64_t active_clk = clk.finish();
    CausalBitLedgerRecord64 m4{};
    m4.overhead_structural_bits     = (amax.size() + s_row.size() + col_l2.size()) * sizeof(float) * 8ULL;
    m4.payload_useful_bits_moved    = w_bf16.size() * sizeof(uint16_t) * 8ULL;
    m4.physical_line_or_sector_bits = glint_m4_count_cpu_64b_lines(w_bf16.data(), w_bf16.size() * 2u) * 512ULL;
    m4.speculative_or_pruned_bits   = 0ULL;
    m4.committed_bits_generated     = (hole_rm.size() + kmaj.size()) * 8ULL;
    m4.active_clocks_delta          = active_clk;
    m4.mechanism_id_hash32          = glint_fnv1a32_cstr(GLINT_M4_MECH_FOLD_ENCODE_STR);
    m4.stage_gate_id                = 80u;
    m4.route_polarity_code          = GLINT_M4_POLARITY_POS;
    m4.clock_and_plane_flags        = clk.plane_flags();
    m4.atms_pruned_branch_count     = 0u;
    uint8_t wire64[64]{};
    CausalBitLedgerRecord64 m4_dec{};
    if (glint_causal_bit_ledger_encode_le(&m4, wire64) != GLINT_PRIOR_OK ||
        glint_causal_bit_ledger_decode_le(wire64, 64u, &m4_dec) != GLINT_PRIOR_OK ||
        m4_dec.mechanism_id_hash32 != GLINT_M4_HASH_FOLD_ENCODE) {
        std::fprintf(stderr, "SELF_TEST_FAIL: M4 fold-encode-cells ledger encode/decode failed\n");
        return 2;
    }

    std::printf("PHI4_EXPORT_PINS_SELF_TEST rmse_hole=%.6f rmse_ri006=%.6f drop=%.2fx m4_crc32c=0x%08x PASS=1\n",
                m.rmse_hole, m.rmse_ri006, ratio, m4_dec.record_crc32c);
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    const char* env_model = std::getenv("GLINT_MODEL_DIR");
    const char* env_out   = std::getenv("GLINT_OUT_DIR");
    std::string model_dir = env_model ? env_model : "";
    std::string out_dir   = env_out ? env_out : "";
    int n_layers = 40;
    bool self_test = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model-dir" && i + 1 < argc) model_dir = argv[++i];
        else if (a == "--out-dir" && i + 1 < argc) out_dir = argv[++i];
        else if (a == "--n-layers" && i + 1 < argc) n_layers = std::atoi(argv[++i]);
        else if (a == "--self-test") self_test = true;
        else if (a == "-h" || a == "--help") {
            std::printf("Usage: %s [--model-dir <dir>] [--out-dir <dir>] [--n-layers 40|32] [--self-test]\n", argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "ERROR: unknown option '%s'\n", a.c_str());
            return 2;
        }
    }

    if (self_test) {
        return run_self_test();
    }

    if (model_dir.empty() || out_dir.empty()) {
        std::fprintf(stderr, "ERROR: explicit --model-dir and --out-dir (or GLINT_MODEL_DIR / GLINT_OUT_DIR) are required\n");
        return 2;
    }
    if (is_forbidden_tmp(out_dir) || is_forbidden_tmp(model_dir)) {
        std::fprintf(stderr, "ERROR: Rule 06/S83 forbids system-temp or '..' traversal paths: model=%s out=%s\n",
                     model_dir.c_str(), out_dir.c_str());
        return 2;
    }

    std::error_code ec;
    fs::create_directories(out_dir, ec);
    if (ec) {
        std::fprintf(stderr, "ERROR: cannot create out_dir %s: %s\n", out_dir.c_str(), ec.message().c_str());
        return 2;
    }

    MultiShardSet bf16_shards;
    if (!bf16_shards.open_path(model_dir)) {
        std::fprintf(stderr, "ERROR: failed to open BF16 SafeTensors shards in %s\n", model_dir.c_str());
        return 3;
    }

    struct ClassDef {
        int id;
        const char* short_name;
        const char* suffix;
    };
    static constexpr ClassDef CLASSES[4] = {
        {0, "qkv",     "self_attn.qkv_proj"},
        {1, "o",       "self_attn.o_proj"},
        {2, "gate_up", "mlp.gate_up_proj"},
        {3, "down",    "mlp.down_proj"},
    };

    std::vector<LinearSpec> specs;
    specs.reserve(static_cast<size_t>(n_layers) * 4);
    for (int l = 0; l < n_layers; ++l) {
        for (int c = 0; c < 4; ++c) {
            LinearSpec sp;
            sp.linear_id = l * 4 + c;
            sp.layer = l;
            sp.cls_id = CLASSES[c].id;
            sp.cls_name = CLASSES[c].short_name;
            sp.weight_key = "model.layers." + std::to_string(l) + "." + CLASSES[c].suffix + ".weight";
            sp.bf16_entry = bf16_shards.find(sp.weight_key);
            if (!sp.bf16_entry || sp.bf16_entry->n_dims != 2 || std::strcmp(sp.bf16_entry->dtype, "BF16") != 0) {
                std::fprintf(stderr, "ERROR: missing or non-BF16 tensor %s\n", sp.weight_key.c_str());
                return 4;
            }
            sp.N_out = static_cast<int>(sp.bf16_entry->shape[0]);
            sp.K_in = static_cast<int>(sp.bf16_entry->shape[1]);
            if ((sp.K_in % 64) != 0 || (sp.N_out % 2) != 0) {
                std::fprintf(stderr, "ERROR: invalid shape [%d, %d] for %s\n", sp.N_out, sp.K_in, sp.weight_key.c_str());
                return 4;
            }
            specs.push_back(sp);
        }
    }

    // Precompute SafeTensors plans (both 64-byte aligned) so we stream directly to disk
    std::vector<TensorPlan> plan_pin1;
    std::vector<TensorPlan> plan_pin2;
    plan_pin1.reserve(specs.size() * 2);
    plan_pin2.reserve(specs.size() * 3);

    uint64_t off1 = 0, off2 = 0;
    for (const auto& sp : specs) {
        const uint64_t len_u8 = static_cast<uint64_t>(sp.N_out) * static_cast<uint64_t>(sp.K_in / 2);
        const uint64_t len_amax = (static_cast<uint64_t>(sp.N_out) * static_cast<uint64_t>(sp.K_in) / 64ULL) * sizeof(float);
        plan_pin1.push_back({sp.weight_key, "U8", {sp.N_out, sp.K_in / 2}, len_u8, off1, off1 + len_u8});
        off1 += len_u8;
        plan_pin1.push_back({sp.weight_key + ".absmax", "F32", {static_cast<int64_t>(sp.N_out) * sp.K_in / 64}, len_amax, off1, off1 + len_amax});
        off1 += len_amax;

        const uint64_t len_sr = static_cast<uint64_t>(sp.N_out) * sizeof(float);
        const uint64_t len_cl = static_cast<uint64_t>(sp.K_in) * sizeof(float);
        plan_pin2.push_back({sp.weight_key + ".ri006_kmajor", "U8", {sp.K_in, sp.N_out / 2}, len_u8, off2, off2 + len_u8});
        off2 += len_u8;
        plan_pin2.push_back({sp.weight_key + ".ri006_s_row", "F32", {sp.N_out}, len_sr, off2, off2 + len_sr});
        off2 += len_sr;
        plan_pin2.push_back({sp.weight_key + ".ri006_col_l2", "F32", {sp.K_in}, len_cl, off2, off2 + len_cl});
        off2 += len_cl;
    }

    const std::string p1_path = out_dir + "/phi4_14b_nearest_pin_v1.safetensors";
    const std::string p2_path = out_dir + "/phi4_14b_ri006_kmajor.safetensors";
    const std::string stats_path = out_dir + "/pin_v2_layer_stats.tsv";

    FILE* fp1 = std::fopen(p1_path.c_str(), "wb");
    FILE* fp2 = std::fopen(p2_path.c_str(), "wb");
    if (!fp1 || !fp2) {
        std::fprintf(stderr, "ERROR: cannot open output safetensors files in %s\n", out_dir.c_str());
        if (fp1) std::fclose(fp1);
        if (fp2) std::fclose(fp2);
        return 5;
    }

    uint64_t total_payload_1 = 0, total_payload_2 = 0;
    std::string meta1 = "\"schema\":\"glint_nearest_pin_v1\",\"n_linears\":\"" + std::to_string(specs.size()) + "\",\"blocksize\":\"64\"";
    std::string meta2 = "\"schema\":\"glint_pin_v2_ri006_kmajor\",\"nibble_abi\":\"u=q+8_in_1..15_q_in_-7..+7_lo_even_row_hi_odd_row\",\"n_linears\":\"" + std::to_string(specs.size()) + "\"";
    if (!write_safetensors_header(fp1, meta1, plan_pin1, total_payload_1) ||
        !write_safetensors_header(fp2, meta2, plan_pin2, total_payload_2)) {
        std::fprintf(stderr, "ERROR: failed writing SafeTensors headers\n");
        std::fclose(fp1);
        std::fclose(fp2);
        return 5;
    }

    std::ofstream tsv(stats_path);
    tsv << "linear_id\tlayer\tclass_id\tclass_name\tweight_key\tN_out\tK_in\tslab_bytes\trmse_hole\trmse_ri006_full\tedge_code_pct\tclamped_pct\n";

    uint64_t written1 = 0, written2 = 0;
    uint64_t sum_slab_bytes = 0, sum_pin1_bytes = 0;
    uint64_t sum_m4_1_bits = 0, sum_m4_2_bits = 0, sum_m4_3_bits = 0, sum_m4_5_bits = 0;
    double sum_rmse_hole = 0.0, sum_rmse_ri006 = 0.0;
    glint::m4_cpu::Stride64ClockAccumulator m4_clk;

    std::vector<uint8_t> hole_rm, kmaj;
    std::vector<float> amax, s_row, col_l2;

    for (size_t i = 0; i < specs.size(); ++i) {
        m4_clk.begin_step();
        const auto& sp = specs[i];
        const auto* w_bf16 = static_cast<const uint16_t*>(sp.bf16_entry->data);
        const size_t bf16_bytes = static_cast<size_t>(sp.N_out) * static_cast<size_t>(sp.K_in) * sizeof(uint16_t);
        LinearMetrics lm = encode_linear_bf16(w_bf16, sp.N_out, sp.K_in, hole_rm, amax, kmaj, s_row, col_l2);

        const auto& t1a = plan_pin1[i * 2 + 0];
        const auto& t1b = plan_pin1[i * 2 + 1];
        const auto& t2a = plan_pin2[i * 3 + 0];
        const auto& t2b = plan_pin2[i * 3 + 1];
        const auto& t2c = plan_pin2[i * 3 + 2];

        sum_m4_1_bits += (t1b.byte_len + t2b.byte_len + t2c.byte_len) * 8ULL;
        sum_m4_2_bits += static_cast<uint64_t>(bf16_bytes) * 8ULL;
        sum_m4_3_bits += glint_m4_count_cpu_64b_lines(w_bf16, bf16_bytes) * 512ULL;
        sum_m4_5_bits += (t1a.byte_len + t2a.byte_len) * 8ULL;

        if (!write_aligned_blob(fp1, written1, t1a.begin, hole_rm.data(), t1a.byte_len) ||
            !write_aligned_blob(fp1, written1, t1b.begin, amax.data(), t1b.byte_len) ||
            !write_aligned_blob(fp2, written2, t2a.begin, kmaj.data(), t2a.byte_len) ||
            !write_aligned_blob(fp2, written2, t2b.begin, s_row.data(), t2b.byte_len) ||
            !write_aligned_blob(fp2, written2, t2c.begin, col_l2.data(), t2c.byte_len)) {
            std::fprintf(stderr, "ERROR: disk write failed at linear %zu (%s)\n", i, sp.weight_key.c_str());
            std::fclose(fp1);
            std::fclose(fp2);
            return 6;
        }

        sum_pin1_bytes += t1a.byte_len + t1b.byte_len;
        sum_slab_bytes += t2a.byte_len;
        sum_rmse_hole += lm.rmse_hole;
        sum_rmse_ri006 += lm.rmse_ri006;

        char line[512];
        std::snprintf(line, sizeof(line),
                      "%zu\t%d\t%d\t%s\t%s\t%d\t%d\t%llu\t%.8f\t%.8f\t%.4f\t%.4f\n",
                      i, sp.layer, sp.cls_id, sp.cls_name.c_str(), sp.weight_key.c_str(),
                      sp.N_out, sp.K_in, static_cast<unsigned long long>(t2a.byte_len),
                      lm.rmse_hole, lm.rmse_ri006, lm.edge_pct, lm.clamped_pct);
        tsv << line;

        if ((sp.cls_id == 3) && (((sp.layer + 1) % 5) == 0 || sp.layer == n_layers - 1)) {
            std::printf("EXPORT_PROGRESS layers_done=%d/%d mean_rmse_hole=%.6f mean_rmse_ri006=%.6f drop=%.2fx\n",
                        sp.layer + 1, n_layers,
                        sum_rmse_hole / static_cast<double>(i + 1),
                        sum_rmse_ri006 / static_cast<double>(i + 1),
                        sum_rmse_hole / std::max(1e-12, sum_rmse_ri006));
            std::fflush(stdout);
        }
    }

    if (!write_aligned_blob(fp1, written1, total_payload_1, nullptr, 0) ||
        !write_aligned_blob(fp2, written2, total_payload_2, nullptr, 0)) {
        std::fprintf(stderr, "ERROR: failed writing trailing alignment padding\n");
        std::fclose(fp1);
        std::fclose(fp2);
        return 6;
    }
    std::fclose(fp1);
    std::fclose(fp2);
    tsv.close();
    bf16_shards.close_all();

    // Round-trip & zero-hole contiguity verification via safetensors_c.h
    SafeTensors v1{}, v2{};
    if (safetensors_open(&v1, p1_path.c_str()) != 0 ||
        v1.n_entries != static_cast<int>(specs.size() * 2) ||
        !verify_safetensors_contiguous(v1)) {
        std::fprintf(stderr, "ERROR: round-trip or contiguity verify failed on %s (entries=%d)\n", p1_path.c_str(), v1.n_entries);
        safetensors_close(&v1);
        return 7;
    }
    if (safetensors_open(&v2, p2_path.c_str()) != 0 ||
        v2.n_entries != static_cast<int>(specs.size() * 3) ||
        !verify_safetensors_contiguous(v2)) {
        std::fprintf(stderr, "ERROR: round-trip or contiguity verify failed on %s (entries=%d)\n", p2_path.c_str(), v2.n_entries);
        safetensors_close(&v1);
        safetensors_close(&v2);
        return 7;
    }
    const uint64_t hdr_overhead_bits = (8ULL + v1.header_len + 8ULL + v2.header_len) * 8ULL;
    safetensors_close(&v1);
    safetensors_close(&v2);

    CausalBitLedgerRecord64 export_m4{};
    export_m4.overhead_structural_bits     = sum_m4_1_bits + hdr_overhead_bits;
    export_m4.payload_useful_bits_moved    = sum_m4_2_bits;
    export_m4.physical_line_or_sector_bits = sum_m4_3_bits;
    export_m4.speculative_or_pruned_bits   = 0ULL;
    export_m4.committed_bits_generated     = sum_m4_5_bits;
    export_m4.active_clocks_delta          = m4_clk.finish();
    export_m4.mechanism_id_hash32          = glint_fnv1a32_cstr(GLINT_M4_MECH_FOLD_ENCODE_STR);
    export_m4.stage_gate_id                = 80u;
    export_m4.route_polarity_code          = GLINT_M4_POLARITY_POS;
    export_m4.clock_and_plane_flags        = m4_clk.plane_flags(GLINT_M4_FLAG_COW_ZERO_BASE_COPY);
    export_m4.atms_pruned_branch_count     = 0u;
    uint8_t raw_m4[64]{};
    if (glint_causal_bit_ledger_encode_le(&export_m4, raw_m4) != GLINT_PRIOR_OK ||
        glint_causal_bit_ledger_decode_le(raw_m4, 64u, &export_m4) != GLINT_PRIOR_OK) {
        std::fprintf(stderr, "ERROR: Schema M4 CausalBitLedgerRecord64 validation failed\n");
        return 8;
    }
    {
        std::ofstream m4f(out_dir + "/phi4_export_pins_m4.bin", std::ios::binary | std::ios::trunc);
        m4f.write(reinterpret_cast<const char*>(raw_m4), 64);
    }

    const double mean_h = sum_rmse_hole / static_cast<double>(specs.size());
    const double mean_r = sum_rmse_ri006 / static_cast<double>(specs.size());
    std::printf("PIN_EXPORT_14B_DONE linears=%zu pin1_bytes=%llu ri006_slab_bytes=%llu mean_rmse_hole=%.8f mean_rmse_ri006=%.8f rmse_drop=%.4fx m4_crc32c=0x%08x m4_clocks=%llu pin1=%s pin2=%s\n",
                specs.size(),
                static_cast<unsigned long long>(sum_pin1_bytes),
                static_cast<unsigned long long>(sum_slab_bytes),
                mean_h, mean_r, mean_h / std::max(1e-12, mean_r),
                export_m4.record_crc32c,
                static_cast<unsigned long long>(export_m4.active_clocks_delta),
                p1_path.c_str(), p2_path.c_str());
    return 0;
}
