/* glint_plug_streamer.cu — Generalized 2-slot VRAM ring plug streamer for GLINT.
 * Event-only synchronization overlapping PCIe plug streaming with compute.
 * Zero %globaltimer hotpath overhead (all events created with cudaEventDisableTiming)
 * + Schema M4 64-byte CausalBitLedgerRecord64 emission (glint--ring2-plug-dma-streamer = 0x98135907).
 */
#include "glint_plug_streamer.h"
#include <new>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct GlintPlugStreamer {
    int n_layers;
    uint64_t layer_bytes[64];
    uint64_t max_bytes;
    uint8_t *pinned[64];
    uint8_t *slot[2];
    cudaStream_t copy_stream;
    cudaStream_t compute_stream;
    cudaEvent_t h2d_e[64];
    cudaEvent_t slot_free[2];
    int acquired_through;
    int released_through;
    GlintStreamerStats stats;

    /* Schema M4 Causal Bit & Ring-3 T4+W3 Active Clock Accounting */
    glint::m4_cpu::DualTierActiveClockReader clk_reader;
    uint32_t first_aux;
    int have_first_aux;
    int core_or_numa_migrated;
    uint64_t active_clocks_acc;
    uint64_t m4_1_overhead_bits;
    uint64_t prefetched_bytes_inflight;
    uint64_t released_bytes_committed;
    uint64_t physical_sector_bits_acc;
    uint64_t aborted_or_refused_bits;
};

static inline void streamer_charge_clocks(GlintPlugStreamer *s, uint64_t c0, uint32_t aux0) {
    uint32_t aux1 = 0u;
    const uint64_t c1 = s->clk_reader.read(aux1);
    if (!s->have_first_aux) {
        s->first_aux = aux0;
        s->have_first_aux = 1;
    }
    if (aux0 != s->first_aux || aux1 != s->first_aux) {
        s->core_or_numa_migrated = 1;
    }
    if (c1 >= c0) {
        s->active_clocks_acc += (c1 - c0);
    }
}

static inline uint64_t streamer_sector_bits_32b(const void *ptr, uint64_t nbytes) {
    if (nbytes == 0ULL) return 0ULL;
    const uintptr_t s_addr = (uintptr_t)ptr;
    const uintptr_t e_addr = s_addr + (uintptr_t)nbytes - 1u;
    const uint64_t unique_sectors = (uint64_t)((e_addr >> 5u) - (s_addr >> 5u) + 1u);
    return unique_sectors * 256ULL;
}

extern "C" int glint_plug_streamer_create(
    GlintPlugStreamer **out, int n_layers, const uint64_t *layer_bytes,
    cudaStream_t copy_stream, cudaStream_t compute_stream)
{
    if (!out || n_layers <= 0 || n_layers > 64 || !layer_bytes)
        return -1;

    void *raw = calloc(1, sizeof(GlintPlugStreamer));
    if (!raw)
        return -2;
    GlintPlugStreamer *s = new (raw) GlintPlugStreamer();

    s->n_layers = n_layers;
    s->copy_stream = copy_stream;
    s->compute_stream = compute_stream;

    uint64_t max_b = 0;
    for (int l = 0; l < n_layers; ++l) {
        s->layer_bytes[l] = layer_bytes[l];
        if (layer_bytes[l] > max_b)
            max_b = layer_bytes[l];
    }
    s->max_bytes = max_b;

    /* Allocate 2 device slots in VRAM and disable-timing sync events */
    for (int b = 0; b < 2; ++b) {
        if (cudaMalloc((void **)&s->slot[b], max_b) != cudaSuccess ||
            cudaEventCreateWithFlags(&s->slot_free[b], cudaEventDisableTiming) != cudaSuccess) {
            glint_plug_streamer_destroy(s);
            return -3;
        }
    }

    /* Allocate pinned host memory for all layers and create disable-timing H2D completion events (0 %globaltimer!) */
    for (int l = 0; l < n_layers; ++l) {
        if (cudaHostAlloc((void **)&s->pinned[l], s->layer_bytes[l], cudaHostAllocDefault) != cudaSuccess) {
            glint_plug_streamer_destroy(s);
            return -4;
        }
        if (cudaEventCreateWithFlags(&s->h2d_e[l], cudaEventDisableTiming) != cudaSuccess) {
            glint_plug_streamer_destroy(s);
            return -5;
        }
    }

    s->acquired_through = n_layers - 1;
    s->released_through = n_layers - 1;
    s->stats.n_layers = n_layers;
    *out = s;
    return 0;
}

extern "C" void glint_plug_streamer_destroy(GlintPlugStreamer *s) {
    if (!s)
        return;
    for (int b = 0; b < 2; ++b) {
        if (s->slot[b])
            cudaFree(s->slot[b]);
        if (s->slot_free[b])
            cudaEventDestroy(s->slot_free[b]);
    }
    for (int l = 0; l < s->n_layers; ++l) {
        if (s->pinned[l])
            cudaFreeHost(s->pinned[l]);
        if (s->h2d_e[l])
            cudaEventDestroy(s->h2d_e[l]);
    }
    s->~GlintPlugStreamer();
    free(s);
}

extern "C" int glint_plug_streamer_set_host_data(
    GlintPlugStreamer *s, int layer, const void *host_src, uint64_t bytes)
{
    if (!s || layer < 0 || layer >= s->n_layers || !host_src)
        return -1;
    if (bytes != s->layer_bytes[layer])
        return -2;
    uint32_t aux0 = 0u;
    const uint64_t c0 = s->clk_reader.read(aux0);
    memcpy(s->pinned[layer], host_src, (size_t)bytes);
    s->m4_1_overhead_bits += 64ULL; /* Constitutive staging descriptor overhead (S27 O) */
    streamer_charge_clocks(s, c0, aux0);
    return 0;
}

extern "C" int glint_plug_streamer_start(GlintPlugStreamer *s) {
    if (!s || s->n_layers <= 0)
        return -1;

    uint32_t aux0 = 0u;
    const uint64_t c0 = s->clk_reader.read(aux0);

    if (s->released_through != s->n_layers - 1) {
        /* Unreleased inflight prefetch from an incomplete pass is recorded as speculative/aborted M4.4 bits */
        s->aborted_or_refused_bits += s->prefetched_bytes_inflight * 8ULL;
        s->prefetched_bytes_inflight = 0ULL;
        s->m4_1_overhead_bits += 64ULL;
        streamer_charge_clocks(s, c0, aux0);
        return -6;
    }
    if (cudaStreamWaitEvent(s->copy_stream, s->slot_free[0], 0) != cudaSuccess)
        return -5;

    /* Prefetch layer 0 into slot 0 (0 %globaltimer timing events!) */
    if (cudaMemcpyAsync(s->slot[0], s->pinned[0], (size_t)s->layer_bytes[0],
                        cudaMemcpyHostToDevice, s->copy_stream) != cudaSuccess)
        return -3;
    if (cudaEventRecord(s->h2d_e[0], s->copy_stream) != cudaSuccess)
        return -4;

    s->acquired_through = -1;
    s->released_through = -1;
    s->stats.total_h2d_bytes += s->layer_bytes[0];
    s->prefetched_bytes_inflight += s->layer_bytes[0];
    s->physical_sector_bits_acc += streamer_sector_bits_32b(s->slot[0], s->layer_bytes[0]);
    s->m4_1_overhead_bits += 128ULL; /* slot_free wait + h2d_e disable-timing barrier descriptor (S27 O) */
    streamer_charge_clocks(s, c0, aux0);
    return 0;
}

extern "C" int glint_plug_streamer_acquire(
    GlintPlugStreamer *s, int layer, const uint8_t **out_dev_plug)
{
    if (!s || layer < 0 || layer >= s->n_layers || !out_dev_plug)
        return -1;

    uint32_t aux0 = 0u;
    const uint64_t c0 = s->clk_reader.read(aux0);

    if (s->released_through != layer - 1) {
        s->m4_1_overhead_bits += 64ULL;
        streamer_charge_clocks(s, c0, aux0);
        return -10;
    }
    int cur_slot = layer & 1;

    /* Issue async copy for layer + 1 on copy_stream */
    if (layer + 1 < s->n_layers) {
        int next_layer = layer + 1;
        int next_slot = next_layer & 1;

        if (cudaStreamWaitEvent(s->copy_stream, s->slot_free[next_slot], 0) != cudaSuccess)
            return -2;

        if (cudaMemcpyAsync(s->slot[next_slot], s->pinned[next_layer],
                            (size_t)s->layer_bytes[next_layer],
                            cudaMemcpyHostToDevice, s->copy_stream) != cudaSuccess)
            return -4;
        if (cudaEventRecord(s->h2d_e[next_layer], s->copy_stream) != cudaSuccess)
            return -5;

        s->stats.total_h2d_bytes += s->layer_bytes[next_layer];
        s->prefetched_bytes_inflight += s->layer_bytes[next_layer];
        s->physical_sector_bits_acc += streamer_sector_bits_32b(s->slot[next_slot], s->layer_bytes[next_layer]);
        s->m4_1_overhead_bits += 128ULL;
    }

    /* On compute_stream: wait for disable-timing H2D completion event of layer */
    if (cudaStreamWaitEvent(s->compute_stream, s->h2d_e[layer], 0) != cudaSuccess)
        return -7;

    s->m4_1_overhead_bits += 64ULL;
    s->acquired_through = layer;
    *out_dev_plug = s->slot[cur_slot];
    streamer_charge_clocks(s, c0, aux0);
    return 0;
}

extern "C" int glint_plug_streamer_release(GlintPlugStreamer *s, int layer) {
    if (!s || layer < 0 || layer >= s->n_layers)
        return -1;
    uint32_t aux0 = 0u;
    const uint64_t c0 = s->clk_reader.read(aux0);
    if (layer != s->released_through + 1 || layer != s->acquired_through) {
        s->m4_1_overhead_bits += 64ULL;
        streamer_charge_clocks(s, c0, aux0);
        return -11;
    }
    if (cudaEventRecord(s->slot_free[layer & 1], s->compute_stream) != cudaSuccess)
        return -2;
    s->released_through = layer;
    const uint64_t lb = s->layer_bytes[layer];
    if (s->prefetched_bytes_inflight >= lb) {
        s->prefetched_bytes_inflight -= lb;
    } else {
        s->prefetched_bytes_inflight = 0ULL;
    }
    s->released_bytes_committed += lb;
    s->m4_1_overhead_bits += 64ULL;
    streamer_charge_clocks(s, c0, aux0);
    return 0;
}

extern "C" int glint_plug_streamer_get_stats(GlintPlugStreamer *s, GlintStreamerStats *stats) {
    if (!s || !stats)
        return -1;
    cudaStreamSynchronize(s->copy_stream);
    cudaStreamSynchronize(s->compute_stream);
    s->stats.total_stall_ms = 0.0;
    memset(s->stats.per_layer_stall_ms, 0, sizeof(s->stats.per_layer_stall_ms));
    *stats = s->stats;
    return 0;
}

extern "C" int glint_plug_streamer_get_m4_ledger(GlintPlugStreamer *s, CausalBitLedgerRecord64 *out_ledger) {
    if (!s || !out_ledger)
        return -1;
    cudaStreamSynchronize(s->copy_stream);
    cudaStreamSynchronize(s->compute_stream);

    CausalBitLedgerRecord64 rec;
    memset(&rec, 0, sizeof(rec));
    rec.overhead_structural_bits     = s->m4_1_overhead_bits;
    rec.payload_useful_bits_moved    = s->released_bytes_committed * 8ULL;
    rec.physical_line_or_sector_bits = s->physical_sector_bits_acc;
    rec.speculative_or_pruned_bits   = s->aborted_or_refused_bits + (s->prefetched_bytes_inflight * 8ULL);
    rec.committed_bits_generated     = s->released_bytes_committed * 8ULL;
    rec.active_clocks_delta          = s->active_clocks_acc;
    rec.mechanism_id_hash32          = glint_fnv1a32_cstr(GLINT_M4_MECH_RING2_DMA_STR);
    rec.stage_gate_id                = 50u;
    rec.route_polarity_code          = (rec.committed_bits_generated > 0ULL)
        ? GLINT_M4_POLARITY_POS
        : GLINT_M4_POLARITY_ZERO;
    uint8_t flags = static_cast<uint8_t>(
        s->clk_reader.clock_mode() |
        GLINT_M4_FLAG_CPU_64B_LINE |
        GLINT_M4_FLAG_GPU_32B_SECTOR |
        GLINT_M4_FLAG_MVE_NOT_METER_LOCK);
    if (s->core_or_numa_migrated) {
        flags |= GLINT_M4_FLAG_CORE_NUMA_MIGRATED;
    }
    rec.clock_and_plane_flags        = flags;
    rec.atms_pruned_branch_count     = 0u;

    uint8_t wire[64];
    if (glint_causal_bit_ledger_encode_le(&rec, wire) != GLINT_PRIOR_OK ||
        glint_causal_bit_ledger_decode_le(wire, 64u, out_ledger) != GLINT_PRIOR_OK)
    {
        return -2;
    }
    return 0;
}

extern "C" void glint_plug_streamer_reset_stats(GlintPlugStreamer *s) {
    if (!s)
        return;
    cudaStreamSynchronize(s->copy_stream);
    cudaStreamSynchronize(s->compute_stream);
    s->stats.total_h2d_bytes = 0;
    s->stats.total_stall_ms = 0.0;
    memset(s->stats.per_layer_stall_ms, 0, sizeof(s->stats.per_layer_stall_ms));
    s->have_first_aux = 0;
    s->core_or_numa_migrated = 0;
    s->active_clocks_acc = 0ULL;
    s->m4_1_overhead_bits = 0ULL;
    s->prefetched_bytes_inflight = 0ULL;
    s->released_bytes_committed = 0ULL;
    s->physical_sector_bits_acc = 0ULL;
    s->aborted_or_refused_bits = 0ULL;
}
