# Project 6 / 7 GLINT Wave 2 Canonical Selective-Interior Draft-Verify Runtime (Regimes 1 & 2)
# Reconciles CHARGE-GLINT-P6-MASSIVE-SPLIT-DECOMPRESS-2026-12-12 + CHARGE-GLINT-P6-FP-001 in Mojo 1.0 (0 Python hotpath):
#   1. Parameterized ModelConfig + SplitConfig (Phi-4-mini 3.8B & microsoft/phi-4 14B, multi-shard SafeTensors, tied/untied lm_head).
#   2. Regime 1 (Resident-Fold + Host-RAM Plug Split) & Regime 2 (Double-Buffered Rolling Host-RAM Fold Ring + Chunked lm_head
#      over _fold_dma_stream + host-gathered embeddings, enforcing strict attributable_vram_mib <= vram_cap_mib, exit 5 on exceed).
#   3. Batched Pre-Verify Copy-Engine DMA + Slot Patching (miss_list D2H -> slab pack -> enqueue_copy -> scatter_dma_slab_to_arena ->
#      resolve_patched_slots_kernel) before apply_corr_hybrid_m, keeping apply_corr_kse strictly for pin_conflicts / bypass_cache /
#      negative-control gates (0.0-ULP CACHE_BIT_EXACT).
#   4. Graceful RLIMIT_MEMLOCK handling (auto-fallback to bounded <= 160 MiB pinned staging + regular host memory when needed).
#   5. First-class Unfold, Regime-2 H2D, Copy-Engine Plug DMA, Pin-Conflict & KV-Velocity JSONL Telemetry + Behavioral Self-Tests.

from std.math import ceildiv, exp, log, sqrt, rsqrt, cos, sin, pow, abs
from std.sys import argv, exit, inlined_assembly
from std.os import getenv
from std.pathlib import Path
from std.time import perf_counter_ns
from std.memory import stack_allocation, bitcast
from std.atomic import Atomic, Ordering, fence
from max.gpu import global_idx, thread_idx, block_idx
from max.gpu.primitives import warp
from max.gpu.sync import barrier
from max.gpu.memory import AddressSpace
from max.gpu.host import DeviceContext, DeviceBuffer, HostBuffer, DeviceStream, DeviceEvent
from p7_forward import bf16r
from p7_glint_gemv_km import glint_gemv_km_u, gemv_km_combine, GTB
from p7_select_device import transpose_scales, KS
from glint.config import (
    WAYS, EMPTY_CTRL_WORD, DMA_SLAB_BYTES, DMA_MAX_DESCS, V_CHUNK_DEFAULT, STAGED_COPY_CHUNK_BYTES,
    ModelConfig, SplitConfig, ArenaGeom, LayerPackLayout, ShardSet,
    compute_attributable_vram_bytes, parse_uint, parse_ints, parse_f64_simple, parse_rlimit_memlock_kib,
)
from glint.hanid_prior import (
    CausalBitLedgerRecord64,
    GLINT_M4_CLOCK_GPU_SM_CLOCK64,
    GLINT_M4_FLAG_CPU_64B_LINE,
    GLINT_M4_FLAG_GPU_32B_SECTOR,
    GLINT_M4_FLAG_MVE_NOT_METER_LOCK,
    GLINT_M4_HASH_COND_PLUG,
    GLINT_M4_HASH_RING2_DMA,
    GLINT_M4_POLARITY_OPEN_0X07,
    GLINT_M4_POLARITY_POS,
    GLINT_M4_POLARITY_ZERO,
    GLINT_M4_SCHEMA_STR,
    format_hex_u32,
    parse_causal_bit_ledger_simd64,
    validate_glint_io_path,
)

comptime NCH = 8
comptime MAX_K = 20
comptime BCOL = 2
comptime KSL_MAX = 512
comptime SB = 1024
comptime REF_CTX_MIN = 96

@always_inline
def read_sm_clock64() -> UInt64:
    return inlined_assembly[
        "mov.u64 $0, %clock64;",
        UInt64,
        constraints="=l",
        has_side_effect=True,
    ]()

# GPU-side Castagnoli CRC32C (0x82F63B78) + 128 B __shared__ CTA M4 CausalBitLedgerRecord64 sealer (0 atomics).
def seal_m4_ledger_gpu_kernel[
    oo: MutOrigin
](
    out_wire64: MutPointer[UInt8, oo],
    m4_1: UInt64,
    m4_2: UInt64,
    m4_3: UInt64,
    m4_4: UInt64,
    m4_5: UInt64,
    active_clocks: UInt64,
    mech_hash32: UInt32,
    stage_gate_id: UInt16,
    polarity_u8: UInt8,
    flags_u8: UInt8,
    pruned_branches: UInt32,
):
    var tid = Int(thread_idx.x)
    var s_epilogue = stack_allocation[16, UInt64, address_space=AddressSpace.SHARED]()
    if tid == 0:
        var clk0 = read_sm_clock64()
        var word6 = (
            UInt64(mech_hash32)
            | (UInt64(stage_gate_id) << UInt64(32))
            | (UInt64(polarity_u8) << UInt64(48))
            | (UInt64(flags_u8) << UInt64(56))
        )
        s_epilogue[unsafe_offset=0] = m4_1
        s_epilogue[unsafe_offset=1] = m4_2
        s_epilogue[unsafe_offset=2] = m4_3
        s_epilogue[unsafe_offset=3] = m4_4
        s_epilogue[unsafe_offset=4] = m4_5
        var clk1 = read_sm_clock64()
        var seal_clk = (clk1 - clk0) if clk1 >= clk0 else UInt64(0)
        s_epilogue[unsafe_offset=5] = active_clocks if active_clocks > UInt64(0) else seal_clk
        s_epilogue[unsafe_offset=6] = word6
        s_epilogue[unsafe_offset=7] = UInt64(pruned_branches)
        var s_bytes = s_epilogue.unsafe_bitcast[UInt8]()
        var crc = UInt32(0xFFFF_FFFF)
        for i in range(60):
            crc ^= UInt32(s_bytes[unsafe_offset=i])
            for _ in range(8):
                if (crc & UInt32(1)) != UInt32(0):
                    crc = (crc >> UInt32(1)) ^ UInt32(0x82F6_3B78)
                else:
                    crc = crc >> UInt32(1)
        crc ^= UInt32(0xFFFF_FFFF)
        s_epilogue[unsafe_offset=7] = UInt64(pruned_branches) | (UInt64(crc) << UInt64(32))
    barrier()
    if tid < 8:
        var dst64 = out_wire64.unsafe_bitcast[UInt64]()
        dst64[unsafe_offset=tid] = s_epilogue[unsafe_offset=tid]

@always_inline
def hash_set_idx(ch: Int, n_sets: Int) -> Int:
    return Int((UInt32(ch) * UInt32(2654435761)) % UInt32(n_sets))

def transpose_plug[
    io: ImmOrigin, oo: MutOrigin
](src: ImmPointer[UInt8, io], dst: MutPointer[UInt8, oo], n: Int32, kdim: Int32):
    var g = global_idx.x
    var half = Int(n) // 2
    if g >= Int(kdim) * half:
        return
    var c = g // half
    var b = g - c * half
    var r0 = 2 * b
    var j0 = r0 * Int(kdim) + c
    var j1 = (r0 + 1) * Int(kdim) + c
    var n0 = (src[unsafe_offset=j0 >> 1] >> UInt8(4 * (j0 & 1))) & UInt8(15)
    var n1 = (src[unsafe_offset=j1 >> 1] >> UInt8(4 * (j1 & 1))) & UInt8(15)
    dst[unsafe_offset=g] = n0 | (n1 << UInt8(4))

def init_u64_buf[o: MutOrigin](buf: MutPointer[UInt64, o], val: UInt64, n: Int32):
    var i = global_idx.x
    if i < Int(n):
        buf[unsafe_offset=i] = val

def init_i32_buf[o: MutOrigin](buf: MutPointer[Int32, o], val: Int32, n: Int32):
    var i = global_idx.x
    if i < Int(n):
        buf[unsafe_offset=i] = val

def embed_gather_m[
    eo: ImmOrigin, to: ImmOrigin, xo: MutOrigin
](emb: ImmPointer[BFloat16, eo], tok: ImmPointer[Int32, to], x: MutPointer[Float32, xo], h_dim: Int32, m: Int32):
    var i = global_idx.x
    var hh = Int(h_dim)
    if i >= Int(m) * hh:
        return
    var col = i // hh
    var d = i % hh
    x[unsafe_offset=i] = emb[unsafe_offset=Int(tok[unsafe_offset=col]) * hh + d].cast[DType.float32]()

def bf16_to_f32_m[
    eo: ImmOrigin, xo: MutOrigin
](src: ImmPointer[BFloat16, eo], x: MutPointer[Float32, xo], n_elems: Int32):
    var i = global_idx.x
    if i < Int(n_elems):
        x[unsafe_offset=i] = src[unsafe_offset=i].cast[DType.float32]()

def rms_norm_block_m[
    xo: ImmOrigin, wo: ImmOrigin, oo: MutOrigin
](x: ImmPointer[Float32, xo], w: ImmPointer[BFloat16, wo], dst: MutPointer[BFloat16, oo], h_dim: Int32, eps: Float32):
    var col = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var hh = Int(h_dim)
    var base = col * hh
    var red = stack_allocation[256, Float32, address_space=AddressSpace.SHARED]()
    var ss = Float32(0)
    for i in range(tid, hh, 256):
        var v = x[unsafe_offset=base + i]
        ss += v * v
    red[unsafe_offset=tid] = ss
    barrier()
    comptime for step in range(8):
        comptime off = 128 >> step
        if tid < off:
            red[unsafe_offset=tid] = red[unsafe_offset=tid] + red[unsafe_offset=tid + off]
        barrier()
    var rs = rsqrt(red[unsafe_offset=0] / Float32(hh) + eps)
    for i in range(tid, hh, 256):
        var n = bf16r(x[unsafe_offset=base + i] * rs)
        dst[unsafe_offset=base + i] = (n * w[unsafe_offset=i].cast[DType.float32]()).cast[DType.bfloat16]()

def rope_m[
    io: ImmOrigin, co: ImmOrigin, so: ImmOrigin, oo: MutOrigin
](
    qkv: ImmPointer[Float32, io],
    cst: ImmPointer[Float32, co],
    snt: ImmPointer[Float32, so],
    dst: MutPointer[Float32, oo],
    qkv_dim: Int32, nq: Int32, nkv: Int32, hd: Int32, rot_dim: Int32,
    q_base: Int32, m: Int32,
):
    var idx = global_idx.x
    var qd = Int(qkv_dim)
    if idx >= Int(m) * qd:
        return
    var hdd = Int(hd)
    var rd = Int(rot_dim)
    var nq_i = Int(nq)
    var nkv_i = Int(nkv)
    var d = idx % hdd
    var head = (idx // hdd) % (nq_i + 2 * nkv_i)
    var col = idx // qd
    var base = col * qd + head * hdd
    if head >= nq_i + nkv_i or d >= rd:
        dst[unsafe_offset=idx] = bf16r(qkv[unsafe_offset=idx])
        return
    var half_r = rd // 2
    var i = d % half_r
    var q = Int(q_base) + col
    var cs = cst[unsafe_offset=q * half_r + i]
    var sn = snt[unsafe_offset=q * half_r + i]
    if d < half_r:
        var x0 = bf16r(qkv[unsafe_offset=base + d])
        var x1 = bf16r(qkv[unsafe_offset=base + d + half_r])
        dst[unsafe_offset=idx] = bf16r(bf16r(x0 * cs) - bf16r(x1 * sn))
    else:
        var x0 = bf16r(qkv[unsafe_offset=base + d - half_r])
        var x1 = bf16r(qkv[unsafe_offset=base + d])
        dst[unsafe_offset=idx] = bf16r(bf16r(x1 * cs) + bf16r(x0 * sn))

def kv_write_m[
    ro: ImmOrigin, ko: MutOrigin, vo: MutOrigin
](
    rotated: ImmPointer[Float32, ro],
    cache_k: MutPointer[Float32, ko],
    cache_v: MutPointer[Float32, vo],
    qkv_dim: Int32, nq: Int32, nkv: Int32, hd: Int32,
    q_base: Int32, m: Int32,
):
    var idx = global_idx.x
    var stride = Int(nkv) * Int(hd)
    if idx >= Int(m) * stride:
        return
    var col = idx // stride
    var i = idx - col * stride
    var dst = (Int(q_base) + col) * stride + i
    var src = col * Int(qkv_dim)
    var q_off = Int(nq) * Int(hd)
    cache_k[unsafe_offset=dst] = rotated[unsafe_offset=src + q_off + i]
    cache_v[unsafe_offset=dst] = rotated[unsafe_offset=src + q_off + stride + i]

def attention_split_partial_m[
    ro: ImmOrigin, ko: ImmOrigin, vo: ImmOrigin, mo: MutOrigin, do: MutOrigin, ao: MutOrigin
](
    rotated: ImmPointer[Float32, ro],
    cache_k: ImmPointer[Float32, ko],
    cache_v: ImmPointer[Float32, vo],
    pm: MutPointer[Float32, mo],
    pd: MutPointer[Float32, do],
    pacc: MutPointer[Float32, ao],
    qkv_dim: Int32, nq: Int32, nkv: Int32, hd: Int32, gqa_group: Int32,
    q_base: Int32,
):
    var c = Int(block_idx.x)
    var hq = Int(block_idx.y)
    var col = Int(block_idx.z)
    var tid = Int(thread_idx.x)
    var lane = tid & 31
    var w = tid >> 5
    var hkv = hq // Int(gqa_group)
    var nq_i = Int(nq)
    var nkv_i = Int(nkv)
    var hdd = Int(hd)
    var npos = Int(q_base) + col + 1
    var ch = (npos + NCH - 1) // NCH
    var lo = c * ch
    var hi = lo + ch
    if hi > npos:
        hi = npos
    var isc = Float32(1) / sqrt(Float32(hdd))
    var rbase = col * Int(qkv_dim) + hq * hdd + lane * 4
    var q0 = rotated[unsafe_offset=rbase] * isc
    var q1 = rotated[unsafe_offset=rbase + 1] * isc
    var q2 = rotated[unsafe_offset=rbase + 2] * isc
    var q3 = rotated[unsafe_offset=rbase + 3] * isc
    var m_val = Float32(-1e30)
    var dsum = Float32(0)
    var a0 = Float32(0)
    var a1 = Float32(0)
    var a2 = Float32(0)
    var a3 = Float32(0)
    for tk in range(lo + w, hi, 4):
        var base = (tk * nkv_i + hkv) * hdd + lane * 4
        var part = q0 * cache_k[unsafe_offset=base] + q1 * cache_k[unsafe_offset=base + 1] + q2 * cache_k[unsafe_offset=base + 2] + q3 * cache_k[unsafe_offset=base + 3]
        var score = warp.sum(part)
        var mn = score if score > m_val else m_val
        var alpha = exp(m_val - mn)
        var beta = exp(score - mn)
        dsum = dsum * alpha + beta
        m_val = mn
        var bw = bf16r(beta)
        a0 = a0 * alpha + bw * cache_v[unsafe_offset=base]
        a1 = a1 * alpha + bw * cache_v[unsafe_offset=base + 1]
        a2 = a2 * alpha + bw * cache_v[unsafe_offset=base + 2]
        a3 = a3 * alpha + bw * cache_v[unsafe_offset=base + 3]
    var sm = stack_allocation[4, Float32, address_space=AddressSpace.SHARED]()
    var sd = stack_allocation[4, Float32, address_space=AddressSpace.SHARED]()
    var sa = stack_allocation[512, Float32, address_space=AddressSpace.SHARED]()
    if lane == 0:
        sm[unsafe_offset=w] = m_val
        sd[unsafe_offset=w] = dsum
    sa[unsafe_offset=w * hdd + lane * 4] = a0
    sa[unsafe_offset=w * hdd + lane * 4 + 1] = a1
    sa[unsafe_offset=w * hdd + lane * 4 + 2] = a2
    sa[unsafe_offset=w * hdd + lane * 4 + 3] = a3
    barrier()
    var mm = sm[unsafe_offset=0]
    for j in range(1, 4):
        var v = sm[unsafe_offset=j]
        if v > mm:
            mm = v
    var dd = Float32(0)
    var aa = Float32(0)
    for j in range(4):
        var f = exp(sm[unsafe_offset=j] - mm)
        dd += sd[unsafe_offset=j] * f
        aa += sa[unsafe_offset=j * hdd + tid] * f
    var slot = (col * nq_i + hq) * NCH + c
    pacc[unsafe_offset=slot * hdd + tid] = aa
    if tid == 0:
        pm[unsafe_offset=slot] = mm
        pd[unsafe_offset=slot] = dd

def attention_split_combine_m[
    mo: ImmOrigin, do: ImmOrigin, ao: ImmOrigin, so: MutOrigin, bo: MutOrigin
](
    pm: ImmPointer[Float32, mo],
    pd: ImmPointer[Float32, do],
    pacc: ImmPointer[Float32, ao],
    dst: MutPointer[Float32, so],
    out_bf16: MutPointer[BFloat16, bo],
    nq: Int32, hd: Int32,
):
    var hq = Int(block_idx.x)
    var col = Int(block_idx.y)
    var d = Int(thread_idx.x)
    var nq_i = Int(nq)
    var hdd = Int(hd)
    var sbase = (col * nq_i + hq) * NCH
    var mm = pm[unsafe_offset=sbase]
    for j in range(1, NCH):
        var v = pm[unsafe_offset=sbase + j]
        if v > mm:
            mm = v
    var dd = Float32(0)
    var aa = Float32(0)
    for j in range(NCH):
        var f = exp(pm[unsafe_offset=sbase + j] - mm)
        dd += pd[unsafe_offset=sbase + j] * f
        aa += pacc[unsafe_offset=(sbase + j) * hdd + d] * f
    var o = aa / dd if dd > Float32(0) else Float32(0)
    var obase = (col * nq_i + hq) * hdd + d
    dst[unsafe_offset=obase] = o
    out_bf16[unsafe_offset=obase] = o.cast[DType.bfloat16]()

def residual_add_m[
    ro: ImmOrigin, xo: MutOrigin
](res: ImmPointer[Float32, ro], x: MutPointer[Float32, xo], h_dim: Int32, m: Int32):
    var i = global_idx.x
    if i >= Int(m) * Int(h_dim):
        return
    x[unsafe_offset=i] = bf16r(x[unsafe_offset=i] + bf16r(res[unsafe_offset=i]))

def swiglu_m[
    go: ImmOrigin, fo: MutOrigin, bo: MutOrigin
](gu: ImmPointer[Float32, go], dst: MutPointer[Float32, fo], dstb: MutPointer[BFloat16, bo], inter_dim: Int32, m: Int32):
    var idx = global_idx.x
    var ii = Int(inter_dim)
    if idx >= Int(m) * ii:
        return
    var col = idx // ii
    var i = idx - col * ii
    var g = bf16r(gu[unsafe_offset=col * 2 * ii + i])
    var u = bf16r(gu[unsafe_offset=col * 2 * ii + ii + i])
    var silu = bf16r(g / (Float32(1) + exp(-g)))
    var val = bf16r(silu * u)
    dst[unsafe_offset=idx] = val
    dstb[unsafe_offset=idx] = val.cast[DType.bfloat16]()

def glint_gemv_km_m[
    ho: ImmOrigin, so: ImmOrigin, to: ImmOrigin, xo: ImmOrigin, po: MutOrigin, co: MutOrigin
](
    hole_k: ImmPointer[UInt32, ho],
    scales_k: ImmPointer[Float32, so],
    parent16: ImmPointer[Float32, to],
    x: ImmPointer[BFloat16, xo],
    part: MutPointer[Float32, po],
    gemv_clocks_out: MutPointer[UInt64, co],
    n: Int32, kdim: Int32, ksg: Int32, m: Int32, lin_id: Int32,
):
    var tid = Int(thread_idx.x)
    var lane = tid & 31
    var track_clk = (Int(block_idx.x) == 0 and Int(block_idx.y) == 0 and tid == 0)
    var clk0 = UInt64(0)
    if track_clk:
        clk0 = read_sm_clock64()
    var nn = Int(n)
    var kk = Int(kdim)
    var nw = nn // 8
    var w = Int(block_idx.x) * GTB + tid
    var kslice = kk // Int(ksg)
    var s = Int(block_idx.y)
    var c0 = s * kslice
    var col0 = Int(block_idx.z) * BCOL
    var mm = Int(m)
    var tabr = stack_allocation[512, Float32, address_space=AddressSpace.SHARED]()
    var xs = stack_allocation[BCOL * KSL_MAX, Float32, address_space=AddressSpace.SHARED]()
    for i in range(tid, 512, GTB):
        tabr[unsafe_offset=i] = parent16[unsafe_offset=i // 32]
    comptime for col in range(BCOL):
        var gcol = col0 + col
        if gcol < mm:
            for i in range(tid, kslice, GTB):
                xs[unsafe_offset=col * KSL_MAX + i] = x[unsafe_offset=gcol * kk + c0 + i].cast[DType.float32]()
        else:
            for i in range(tid, kslice, GTB):
                xs[unsafe_offset=col * KSL_MAX + i] = Float32(0)
    barrier()
    if w < nw:
        var acc = SIMD[DType.float32, BCOL * 8](0)
        for cb in range(c0 // 64, (c0 + kslice) // 64):
            var sb = cb * nn + 8 * w
            var sc = SIMD[DType.float32, 8](0)
            comptime for j in range(8):
                sc[j] = scales_k[unsafe_offset=sb + j]
            for cc in range(64):
                var c = cb * 64 + cc
                var word = hole_k[unsafe_offset=c * nw + w]
                var xoff = c - c0
                var xv = SIMD[DType.float32, BCOL](0)
                comptime for col in range(BCOL):
                    xv[col] = xs[unsafe_offset=col * KSL_MAX + xoff]
                comptime for j in range(8):
                    var ws = tabr[unsafe_offset=Int((word >> UInt32(4 * j)) & UInt32(15)) * 32 + lane] * sc[j]
                    comptime for col in range(BCOL):
                        acc[col * 8 + j] += ws * xv[col]
        var stride_col = Int(ksg) * nn
        comptime for col in range(BCOL):
            var gcol = col0 + col
            if gcol < mm:
                var ob = gcol * stride_col + s * nn + 8 * w
                comptime for j in range(8):
                    part[unsafe_offset=ob + j] = acc[col * 8 + j]
    if track_clk and col0 < MAX_K:
        var clk1 = read_sm_clock64()
        gemv_clocks_out[unsafe_offset=Int(lin_id) * MAX_K + col0] = (clk1 - clk0) if clk1 >= clk0 else UInt64(0)

def gemv_km_combine_m[
    po: ImmOrigin, yo: MutOrigin
](part: ImmPointer[Float32, po], y: MutPointer[Float32, yo], n: Int32, ksg: Int32):
    var r = Int(global_idx.x)
    var nn = Int(n)
    if r >= nn:
        return
    var col = Int(block_idx.y)
    var base = col * Int(ksg) * nn
    var acc = part[unsafe_offset=base + r]
    for s in range(1, Int(ksg)):
        acc = acc + part[unsafe_offset=base + s * nn + r]
    y[unsafe_offset=col * nn + r] = acc

# Multi-chunk Draft-0 non-resident miss recorder (covers up to 24 * 1024 = 24,576 channels, including 14B down_proj 17,920).
def record_draft0_misses_kernel[
    xo: ImmOrigin, lo: ImmOrigin, co: ImmOrigin, mo: MutOrigin, no: MutOrigin
](
    x: ImmPointer[BFloat16, xo],
    col_l2: ImmPointer[Float32, lo],
    slot_ctrl: ImmPointer[UInt64, co],
    d0_miss_out: MutPointer[Int32, mo],
    d0_miss_cnt: MutPointer[Int32, no],
    kdim: Int32, nsel: Int32, ctrl_base: Int32, n_sets: Int32, lin_id: Int32, d0_cap: Int32,
):
    var tid = Int(thread_idx.x)
    var lane = tid & 31
    var wid = tid >> 5
    var kk = Int(kdim)
    var per = (kk + SB - 1) // SB
    var lo_i = tid * per
    var hi_i = lo_i + per
    if hi_i > kk:
        hi_i = kk

    var k0 = SIMD[DType.int32, 8](-1)
    var k1 = SIMD[DType.int32, 8](-1)
    var k2 = SIMD[DType.int32, 8](-1)
    comptime for j in range(8):
        var ch0 = lo_i + j
        if ch0 < hi_i:
            var sc0 = abs(x[unsafe_offset=ch0].cast[DType.float32]()) * col_l2[unsafe_offset=ch0]
            k0[j] = Int32(Int(bitcast[DType.uint32, 1](sc0) & UInt32(0x7FFF_FFFF)) >> 1)
    if per > 8:
        comptime for j in range(8):
            var ch1 = lo_i + 8 + j
            if ch1 < hi_i:
                var sc1 = abs(x[unsafe_offset=ch1].cast[DType.float32]()) * col_l2[unsafe_offset=ch1]
                k1[j] = Int32(Int(bitcast[DType.uint32, 1](sc1) & UInt32(0x7FFF_FFFF)) >> 1)
    if per > 16:
        comptime for j in range(8):
            var ch2 = lo_i + 16 + j
            if ch2 < hi_i:
                var sc2 = abs(x[unsafe_offset=ch2].cast[DType.float32]()) * col_l2[unsafe_offset=ch2]
                k2[j] = Int32(Int(bitcast[DType.uint32, 1](sc2) & UInt32(0x7FFF_FFFF)) >> 1)

    var red = stack_allocation[64, Int32, address_space=AddressSpace.SHARED]()
    var thr = 0
    for bi in range(30):
        var cand = Int32(thr | (1 << (29 - bi)))
        var cnt = Int32(0)
        comptime for j in range(8):
            if k0[j] >= cand:
                cnt += 1
        if per > 8:
            comptime for j in range(8):
                if k1[j] >= cand:
                    cnt += 1
        if per > 16:
            comptime for j in range(8):
                if k2[j] >= cand:
                    cnt += 1
        cnt = warp.sum(cnt)
        var buf = (bi & 1) * 32
        if lane == 0:
            red[unsafe_offset=buf + wid] = cnt
        barrier()
        var tot = Int32(0)
        comptime for w in range(32):
            tot += red[unsafe_offset=buf + w]
        if Int(tot) >= Int(nsel):
            thr = Int(cand)

    var sh_cnt = stack_allocation[1, Int32, address_space=AddressSpace.SHARED]()
    if tid == 0:
        sh_cnt[unsafe_offset=0] = 0
    barrier()
    var ns = Int(n_sets)
    var cb = Int(ctrl_base)
    var cap = Int(d0_cap)
    var out_base = Int(lin_id) * cap
    for off_c in range(per):
        var ch = lo_i + off_c
        if ch < hi_i:
            var kv = k0[off_c] if off_c < 8 else (k1[off_c - 8] if off_c < 16 else k2[off_c - 16])
            if Int(kv) >= thr:
                var sidx = hash_set_idx(ch, ns)
                var hit = False
                for w in range(WAYS):
                    var word = slot_ctrl[unsafe_offset=cb + sidx * WAYS + w]
                    if ((word >> 30) & UInt64(3)) == UInt64(0) and Int(word & UInt64(0xFFFF)) == ch:
                        hit = True
                        break
                if not hit:
                    var pos = Int(Atomic[Int32, scope="block"].fetch_add(sh_cnt, Int32(1)))
                    if pos < cap:
                        d0_miss_out[unsafe_offset=out_base + pos] = Int32(ch)
    barrier()
    if tid == 0:
        var fn_c = Int(sh_cnt[unsafe_offset=0])
        if fn_c > cap:
            fn_c = cap
        d0_miss_cnt[unsafe_offset=Int(lin_id)] = Int32(fn_c)

# Scatter 0-SM Copy-Engine DMA prestaged rows from dma_stage_dev into parameterized CacheArena HBM slots.
# desc[4*d + {0,1,2,3}] = (lin_id, ch, slab_byte_offset, row_bytes). Launch: grid_dim=n_descs, block_dim=128.
def scatter_dma_slab_to_arena_kernel[
    do: ImmOrigin, so: ImmOrigin, co: MutOrigin, b0: MutOrigin, b1: MutOrigin, b2: MutOrigin, po: MutOrigin
](
    descs: ImmPointer[Int32, do],
    slab_u32: ImmPointer[UInt32, so],
    slot_ctrl: MutPointer[UInt64, co],
    small_u32: MutPointer[UInt32, b0],
    med_u32: MutPointer[UInt32, b1],
    large_u32: MutPointer[UInt32, b2],
    pin_conflicts: MutPointer[Int32, po],
    sets_small_med: Int32,
    sets_large: Int32,
    completed_seq: UInt32,
    prestage_seq: UInt32,
):
    var d_idx = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var lin_id = Int(descs[unsafe_offset=d_idx * 4])
    var ch = Int(descs[unsafe_offset=d_idx * 4 + 1])
    var slab_word_off = Int(descs[unsafe_offset=d_idx * 4 + 2]) >> 2
    var row_words = Int(descs[unsafe_offset=d_idx * 4 + 3]) >> 2
    var lr = lin_id >> 2
    var cls = lin_id & 3
    var s_sm = Int(sets_small_med)
    var s_lg = Int(sets_large)
    var slots_sm = s_sm * WAYS
    var slots_lg = s_lg * WAYS
    var slots_per_layer = slots_sm * 3 + slots_lg
    var ns = s_lg if cls == 2 else s_sm
    var cb_off = 0
    var bbase = lr * slots_sm
    if cls == 1:
        cb_off = slots_sm
        bbase = (lr * 2) * slots_sm
    elif cls == 2:
        cb_off = 2 * slots_sm
        bbase = lr * slots_lg
    elif cls == 3:
        cb_off = 2 * slots_sm + slots_lg
        bbase = (lr * 2 + 1) * slots_sm
    var cb = lr * slots_per_layer + cb_off
    var sidx = hash_set_idx(ch, ns)
    var sh_slot = stack_allocation[1, Int32, address_space=AddressSpace.SHARED]()

    if tid == 0:
        var claimed = -1
        for _ in range(WAYS * 2):
            var already = -1
            var victim = -1
            var victim_word = UInt64(0)
            var best_f = 999
            var best_s = UInt32(0xFFFF_FFFF)
            for w in range(WAYS):
                var word = Atomic[UInt64, scope="device"].load[ordering=Ordering.ACQUIRE](
                    slot_ctrl.unsafe_offset(cb + sidx * WAYS + w)
                )
                var st_bits = Int((word >> 30) & UInt64(3))
                var w_ch = Int(word & UInt64(0xFFFF))
                var w_f = Int((word >> 16) & UInt64(15))
                var w_seq = UInt32((word >> 32) & UInt64(0x0FFF_FFFF))
                if (st_bits == 0 or st_bits == 1) and w_ch == ch:
                    already = w
                    victim_word = word
                    break
                if st_bits == 3:
                    victim = w
                    victim_word = word
                    best_f = -1
                    break
                elif st_bits == 0 and w_seq <= completed_seq and best_f >= 0:
                    if w_f < best_f or (w_f == best_f and w_seq < best_s):
                        best_f = w_f
                        best_s = w_seq
                        victim = w
                        victim_word = word
            if already >= 0:
                if ((victim_word >> 30) & UInt64(3)) == UInt64(0):
                    var nf = Int((victim_word >> 16) & UInt64(15))
                    if nf < 15:
                        nf += 1
                    var old_sq = UInt32((victim_word >> 32) & UInt64(0x0FFF_FFFF))
                    var use_sq = prestage_seq if prestage_seq > old_sq else old_sq
                    var nw = (UInt64(use_sq) << 32) | (UInt64(nf) << 16) | UInt64(ch)
                    _ = Atomic[UInt64, scope="device"].compare_exchange[
                        failure_ordering=Ordering.RELAXED,
                        success_ordering=Ordering.RELEASE,
                    ](slot_ctrl.unsafe_offset(cb + sidx * WAYS + already), victim_word, nw)
                break
            if victim < 0:
                _ = Atomic[Int32, scope="device"].fetch_add(pin_conflicts, Int32(1))
                break
            var fill_w = (UInt64(prestage_seq) << 32) | (UInt64(1) << 30) | UInt64(ch)
            if Atomic[UInt64, scope="device"].compare_exchange[
                failure_ordering=Ordering.RELAXED,
                success_ordering=Ordering.ACQUIRE_RELEASE,
            ](slot_ctrl.unsafe_offset(cb + sidx * WAYS + victim), victim_word, fill_w):
                claimed = victim
                if best_f >= 0:
                    for w in range(WAYS):
                        if w != victim:
                            var c_ptr = slot_ctrl.unsafe_offset(cb + sidx * WAYS + w)
                            var sw = Atomic[UInt64, scope="device"].load[ordering=Ordering.RELAXED](c_ptr)
                            var sst = Int((sw >> 30) & UInt64(3))
                            var sseq = UInt32((sw >> 32) & UInt64(0x0FFF_FFFF))
                            var sf = Int((sw >> 16) & UInt64(15))
                            if sst == 0 and sseq <= completed_seq and sf > 0:
                                var aged = (sw & ~UInt64(0xF << 16)) | (UInt64(sf - 1) << 16)
                                _ = Atomic[UInt64, scope="device"].compare_exchange[
                                    failure_ordering=Ordering.RELAXED,
                                    success_ordering=Ordering.RELAXED,
                                ](c_ptr, sw, aged)
                break
        sh_slot[unsafe_offset=0] = Int32(claimed)
    barrier()

    var vic = Int(sh_slot[unsafe_offset=0])
    if vic >= 0:
        var dst_slot = bbase + sidx * WAYS + vic
        var dst_off = dst_slot * row_words
        if cls == 0:
            for w4 in range(tid, row_words // 4, 128):
                var v = slab_u32.unsafe_offset(slab_word_off + 4 * w4).unsafe_load[width=4, alignment=16]()
                med_u32.unsafe_offset(dst_off + 4 * w4).unsafe_store[alignment=16](v)
        elif cls == 2:
            for w4 in range(tid, row_words // 4, 128):
                var v = slab_u32.unsafe_offset(slab_word_off + 4 * w4).unsafe_load[width=4, alignment=16]()
                large_u32.unsafe_offset(dst_off + 4 * w4).unsafe_store[alignment=16](v)
        else:
            for w4 in range(tid, row_words // 4, 128):
                var v = slab_u32.unsafe_offset(slab_word_off + 4 * w4).unsafe_load[width=4, alignment=16]()
                small_u32.unsafe_offset(dst_off + 4 * w4).unsafe_store[alignment=16](v)
        barrier()
        if tid == 0:
            fence[ordering=Ordering.RELEASE, scope="device"]()
            var ready_w = (UInt64(prestage_seq) << 32) | (UInt64(1) << 16) | UInt64(ch)
            Atomic[UInt64, scope="device"].store[ordering=Ordering.RELEASE](
                slot_ctrl.unsafe_offset(cb + sidx * WAYS + vic), ready_w
            )

# Exact Costate-Weighted Interior Selector + W=8 Recency Bitset + Wait-Free 64-Bit CAS Pin + Compact Miss List Output.
# Multi-chunk ceildiv(kk, SB) loop supports up to 24 * 1024 = 24,576 input channels in ascending order.
# Launch: grid_dim=m, block_dim=SB (1024).
# G2_WARP_LEADER_GATE_SHMEM: lane == 0 reads %clock64, reduces per-CTA counters across 128 B __shared__ epilogue
# with ZERO device global atomics into exclusive slot cta_sel_stats[(lin_id * MAX_K + col) * 8 + 0..7]:
#   [0] = per_col_requested_bytes
#   [1] = per_col_hbm_hit_bytes (pre-DMA hits)
#   [2] = cycle_union_bytes
#   [3] = pre_cycle_resident_union_bytes
#   [4] = post_prestage_resident_union_bytes
#   [5] = verify_miss_union_bytes
#   [6] = active_sm_clock64_delta
#   [7] = atms_pruned_branches (kk - nsel unselected channels skipped before payload fetch)
def select_resolve_and_pin_m[
    xo: ImmOrigin, lo: ImmOrigin, no: ImmOrigin, wo: ImmOrigin, bo: ImmOrigin,
    co: MutOrigin, cho: MutOrigin, slo: MutOrigin, cno: MutOrigin, ufo: MutOrigin,
    sto: MutOrigin, mlo: MutOrigin, mco: MutOrigin,
](
    x: ImmPointer[BFloat16, xo],
    col_l2: ImmPointer[Float32, lo],
    nsel_cols: ImmPointer[Int32, no],
    w8_pref_cols: ImmPointer[Int32, wo],
    w8_bitset: ImmPointer[UInt64, bo],
    slot_ctrl: MutPointer[UInt64, co],
    sel_ch: MutPointer[Int32, cho],
    sel_slot: MutPointer[Int32, slo],
    sel_cnt: MutPointer[Int32, cno],
    union_flags: MutPointer[Int32, ufo],
    cta_sel_stats: MutPointer[Int64, sto],
    miss_list: MutPointer[Int32, mlo],
    miss_cnt: MutPointer[Int32, mco],
    kdim: Int32, max_k_in: Int32, row_bytes: Int32, lin_id: Int32,
    n_sets: Int32, ctrl_base: Int32, bucket_slot_base: Int32,
    lin_woff: Int32, bitset_words_per_plane: Int32,
    cycle_start_seq: UInt32, active_seq: UInt32,
    union_stamp_base: Int32, bypass_cache: Int32,
):
    var col = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var lane = tid & 31
    var wid = tid >> 5
    var clk0 = UInt64(0)
    if lane == 0:
        clk0 = read_sm_clock64()
    var kk = Int(kdim)
    var mk = Int(max_k_in)
    var nsel = Int(nsel_cols[unsafe_offset=col])
    var use_w8 = Int(w8_pref_cols[unsafe_offset=col]) != 0
    var lw_off = Int(lin_woff)
    var bwp = Int(bitset_words_per_plane)

    var per = (kk + SB - 1) // SB
    var lo_i = tid * per
    var hi_i = lo_i + per
    if hi_i > kk:
        hi_i = kk

    var k0 = SIMD[DType.int32, 8](-1)
    var k1 = SIMD[DType.int32, 8](-1)
    var k2 = SIMD[DType.int32, 8](-1)
    comptime for j in range(8):
        var ch = lo_i + j
        if ch < hi_i:
            var sc = abs(x[unsafe_offset=col * kk + ch].cast[DType.float32]()) * col_l2[unsafe_offset=ch]
            var fb = Int(bitcast[DType.uint32, 1](sc) & UInt32(0x7FFF_FFFF)) >> 1
            if use_w8:
                var w_off = lw_off + (ch >> 6)
                var mask = UInt64(1) << UInt64(ch & 63)
                var hot = UInt64(0)
                comptime for p in range(8):
                    hot |= w8_bitset[unsafe_offset=p * bwp + w_off] & mask
                if hot != UInt64(0):
                    fb |= (1 << 30)
            k0[j] = Int32(fb)
    if per > 8:
        comptime for j in range(8):
            var ch = lo_i + 8 + j
            if ch < hi_i:
                var sc = abs(x[unsafe_offset=col * kk + ch].cast[DType.float32]()) * col_l2[unsafe_offset=ch]
                var fb = Int(bitcast[DType.uint32, 1](sc) & UInt32(0x7FFF_FFFF)) >> 1
                if use_w8:
                    var w_off = lw_off + (ch >> 6)
                    var mask = UInt64(1) << UInt64(ch & 63)
                    var hot = UInt64(0)
                    comptime for p in range(8):
                        hot |= w8_bitset[unsafe_offset=p * bwp + w_off] & mask
                    if hot != UInt64(0):
                        fb |= (1 << 30)
                k1[j] = Int32(fb)
    if per > 16:
        comptime for j in range(8):
            var ch = lo_i + 16 + j
            if ch < hi_i:
                var sc = abs(x[unsafe_offset=col * kk + ch].cast[DType.float32]()) * col_l2[unsafe_offset=ch]
                var fb = Int(bitcast[DType.uint32, 1](sc) & UInt32(0x7FFF_FFFF)) >> 1
                if use_w8:
                    var w_off = lw_off + (ch >> 6)
                    var mask = UInt64(1) << UInt64(ch & 63)
                    var hot = UInt64(0)
                    comptime for p in range(8):
                        hot |= w8_bitset[unsafe_offset=p * bwp + w_off] & mask
                    if hot != UInt64(0):
                        fb |= (1 << 30)
                k2[j] = Int32(fb)

    var red = stack_allocation[64, Int32, address_space=AddressSpace.SHARED]()
    var thr = 0
    for bi in range(31):
        var cand = Int32(thr | (1 << (30 - bi)))
        var cnt = Int32(0)
        comptime for j in range(8):
            if k0[j] >= cand:
                cnt += 1
        if per > 8:
            comptime for j in range(8):
                if k1[j] >= cand:
                    cnt += 1
        if per > 16:
            comptime for j in range(8):
                if k2[j] >= cand:
                    cnt += 1
        cnt = warp.sum(cnt)
        var buf = (bi & 1) * 32
        if lane == 0:
            red[unsafe_offset=buf + wid] = cnt
        barrier()
        var tot = Int32(0)
        comptime for w in range(32):
            tot += red[unsafe_offset=buf + w]
        if Int(tot) >= nsel:
            thr = Int(cand)

    var above_m = 0
    var eq_m = 0
    comptime for j in range(8):
        if Int(k0[j]) > thr:
            above_m += 1
        elif Int(k0[j]) == thr:
            eq_m += 1
    if per > 8:
        comptime for j in range(8):
            if Int(k1[j]) > thr:
                above_m += 1
            elif Int(k1[j]) == thr:
                eq_m += 1
    if per > 16:
        comptime for j in range(8):
            if Int(k2[j]) > thr:
                above_m += 1
            elif Int(k2[j]) == thr:
                eq_m += 1

    var p_ab = stack_allocation[SB, Int32, address_space=AddressSpace.SHARED]()
    var p_eq = stack_allocation[SB, Int32, address_space=AddressSpace.SHARED]()
    p_ab[unsafe_offset=tid] = Int32(above_m)
    p_eq[unsafe_offset=tid] = Int32(eq_m)
    barrier()
    comptime for step in range(10):
        comptime off = 1 << step
        var va = Int32(0)
        var ve = Int32(0)
        if tid >= off:
            va = p_ab[unsafe_offset=tid - off]
            ve = p_eq[unsafe_offset=tid - off]
        barrier()
        p_ab[unsafe_offset=tid] = p_ab[unsafe_offset=tid] + va
        p_eq[unsafe_offset=tid] = p_eq[unsafe_offset=tid] + ve
        barrier()

    var tot_above = Int(p_ab[unsafe_offset=SB - 1])
    var tie_quota = nsel - tot_above
    if tie_quota < 0:
        tie_quota = 0
    var eq_before = Int(p_eq[unsafe_offset=tid]) - eq_m

    var eq_take = 0
    if eq_before < tie_quota:
        var rem_q = tie_quota - eq_before
        eq_take = eq_m if eq_m < rem_q else rem_q
    var my_keep = above_m + eq_take
    barrier()
    p_ab[unsafe_offset=tid] = Int32(my_keep)
    barrier()
    comptime for step in range(10):
        comptime off = 1 << step
        var vk = Int32(0)
        if tid >= off:
            vk = p_ab[unsafe_offset=tid - off]
        barrier()
        p_ab[unsafe_offset=tid] = p_ab[unsafe_offset=tid] + vk
        barrier()

    var out_pos = Int(p_ab[unsafe_offset=tid]) - my_keep
    var eq_used = 0
    var col_base = col * mk
    for off_c in range(per):
        var ch = lo_i + off_c
        if ch < hi_i:
            var kv = k0[off_c] if off_c < 8 else (k1[off_c - 8] if off_c < 16 else k2[off_c - 16])
            var take = False
            if Int(kv) > thr:
                take = True
            elif Int(kv) == thr and eq_used < eq_take:
                take = True
                eq_used += 1
            if take:
                sel_ch[unsafe_offset=col_base + out_pos] = Int32(ch)
                out_pos += 1
    if tid == SB - 1:
        sel_cnt[unsafe_offset=col] = Int32(nsel)
    barrier()

    var ns = Int(n_sets)
    var cb = Int(ctrl_base)
    var bbase = Int(bucket_slot_base)
    var rb64 = Int64(row_bytes)
    var u_base = Int(lin_id) * mk
    var stamp_hit = Int(union_stamp_base) + 1
    var stamp_miss = Int(union_stamp_base) + 2

    var local_req_b = Int64(0)
    var local_col_hit_b = Int64(0)
    var local_union_b = Int64(0)
    var local_pre_res_b = Int64(0)
    var local_post_res_b = Int64(0)
    var local_miss_union_b = Int64(0)

    for idx_i in range(tid, nsel, SB):
        var ch = Int(sel_ch[unsafe_offset=col_base + idx_i])
        local_req_b += rb64

        var sidx = hash_set_idx(ch, ns)
        var resolved = -1
        var was_ready = False
        var was_pre_cycle = False

        for w in range(WAYS):
            var c_ptr = slot_ctrl.unsafe_offset(cb + sidx * WAYS + w)
            var word = Atomic[UInt64, scope="device"].load[ordering=Ordering.ACQUIRE](c_ptr)
            if ((word >> 30) & UInt64(3)) == UInt64(0) and Int(word & UInt64(0xFFFF)) == ch:
                was_ready = True
                var old_seq = UInt32((word >> 32) & UInt64(0x0FFF_FFFF))
                if old_seq < cycle_start_seq:
                    was_pre_cycle = True
                if Int(bypass_cache) == 0:
                    var nf = Int((word >> 16) & UInt64(15))
                    if nf < 15:
                        nf += 1
                    var desired = (UInt64(active_seq) << 32) | (UInt64(nf) << 16) | UInt64(ch)
                    var ok = Atomic[UInt64, scope="device"].compare_exchange[
                        failure_ordering=Ordering.ACQUIRE,
                        success_ordering=Ordering.ACQUIRE_RELEASE,
                    ](c_ptr, word, desired)
                    if ok:
                        resolved = bbase + sidx * WAYS + w
                    else:
                        var word2 = Atomic[UInt64, scope="device"].load[ordering=Ordering.ACQUIRE](c_ptr)
                        if ((word2 >> 30) & UInt64(3)) == UInt64(0) and Int(word2 & UInt64(0xFFFF)) == ch:
                            var seq2 = UInt32((word2 >> 32) & UInt64(0x0FFF_FFFF))
                            if seq2 >= active_seq:
                                resolved = bbase + sidx * WAYS + w
                break

        sel_slot[unsafe_offset=col_base + idx_i] = Int32(resolved)
        if resolved >= 0:
            local_col_hit_b += rb64

        var uf_ptr = union_flags.unsafe_offset(u_base + ch)
        var my_stamp = Int32(stamp_hit if was_ready else stamp_miss)
        var old_uf = Atomic[Int32, scope="device"].load[ordering=Ordering.RELAXED](uf_ptr)
        if Int(old_uf) < Int(union_stamp_base) + 1:
            if Atomic[Int32, scope="device"].compare_exchange[
                failure_ordering=Ordering.RELAXED,
                success_ordering=Ordering.RELAXED,
            ](uf_ptr, old_uf, my_stamp):
                local_union_b += rb64
                if was_pre_cycle:
                    local_pre_res_b += rb64
                if was_ready:
                    local_post_res_b += rb64
                else:
                    local_miss_union_b += rb64
                    if Int(bypass_cache) == 0:
                        var mpos = Int(Atomic[Int32, scope="device"].fetch_add(miss_cnt, Int32(1)))
                        miss_list[unsafe_offset=mpos * 2] = lin_id
                        miss_list[unsafe_offset=mpos * 2 + 1] = Int32(ch)

    # Exact 128 B __shared__ CTA epilogue across 32 warps (0 block atomics, 0 global atomics!)
    var w_req = warp.sum(local_req_b)
    var w_hit = warp.sum(local_col_hit_b)
    var w_uni = warp.sum(local_union_b)
    var w_pre = warp.sum(local_pre_res_b)
    var w_pst = warp.sum(local_post_res_b)
    var w_mis = warp.sum(local_miss_union_b)
    var w_clk = UInt64(0)
    if lane == 0:
        var clk1 = read_sm_clock64()
        w_clk = (clk1 - clk0) if clk1 >= clk0 else UInt64(0)

    var s_epilogue = stack_allocation[16, UInt64, address_space=AddressSpace.SHARED]()
    var cta_out_base = (Int(lin_id) * MAX_K + col) * 8

    # Pass 1: w_req & w_hit across warps 0..15 then 16..31
    if lane == 0 and wid < 16:
        s_epilogue[unsafe_offset=wid] = UInt64(w_req)
    barrier()
    var h0_req = s_epilogue[unsafe_offset=lane] if (wid == 0 and lane < 16) else UInt64(0)
    barrier()
    if lane == 0 and wid >= 16:
        s_epilogue[unsafe_offset=wid - 16] = UInt64(w_req)
    barrier()
    var tot_req = warp.sum(h0_req + (s_epilogue[unsafe_offset=lane] if (wid == 0 and lane < 16) else UInt64(0)))
    barrier()

    if lane == 0 and wid < 16:
        s_epilogue[unsafe_offset=wid] = UInt64(w_hit)
    barrier()
    var h0_hit = s_epilogue[unsafe_offset=lane] if (wid == 0 and lane < 16) else UInt64(0)
    barrier()
    if lane == 0 and wid >= 16:
        s_epilogue[unsafe_offset=wid - 16] = UInt64(w_hit)
    barrier()
    var tot_hit = warp.sum(h0_hit + (s_epilogue[unsafe_offset=lane] if (wid == 0 and lane < 16) else UInt64(0)))
    barrier()

    # Pass 2: w_uni & w_pre
    if lane == 0 and wid < 16:
        s_epilogue[unsafe_offset=wid] = UInt64(w_uni)
    barrier()
    var h0_uni = s_epilogue[unsafe_offset=lane] if (wid == 0 and lane < 16) else UInt64(0)
    barrier()
    if lane == 0 and wid >= 16:
        s_epilogue[unsafe_offset=wid - 16] = UInt64(w_uni)
    barrier()
    var tot_uni = warp.sum(h0_uni + (s_epilogue[unsafe_offset=lane] if (wid == 0 and lane < 16) else UInt64(0)))
    barrier()

    if lane == 0 and wid < 16:
        s_epilogue[unsafe_offset=wid] = UInt64(w_pre)
    barrier()
    var h0_pre = s_epilogue[unsafe_offset=lane] if (wid == 0 and lane < 16) else UInt64(0)
    barrier()
    if lane == 0 and wid >= 16:
        s_epilogue[unsafe_offset=wid - 16] = UInt64(w_pre)
    barrier()
    var tot_pre = warp.sum(h0_pre + (s_epilogue[unsafe_offset=lane] if (wid == 0 and lane < 16) else UInt64(0)))
    barrier()

    # Pass 3: w_pst, w_mis & max(w_clk)
    if lane == 0 and wid < 16:
        s_epilogue[unsafe_offset=wid] = UInt64(w_pst)
    barrier()
    var h0_pst = s_epilogue[unsafe_offset=lane] if (wid == 0 and lane < 16) else UInt64(0)
    barrier()
    if lane == 0 and wid >= 16:
        s_epilogue[unsafe_offset=wid - 16] = UInt64(w_pst)
    barrier()
    var tot_pst = warp.sum(h0_pst + (s_epilogue[unsafe_offset=lane] if (wid == 0 and lane < 16) else UInt64(0)))
    barrier()

    if lane == 0 and wid < 16:
        s_epilogue[unsafe_offset=wid] = UInt64(w_mis)
    barrier()
    var h0_mis = s_epilogue[unsafe_offset=lane] if (wid == 0 and lane < 16) else UInt64(0)
    barrier()
    if lane == 0 and wid >= 16:
        s_epilogue[unsafe_offset=wid - 16] = UInt64(w_mis)
    barrier()
    var tot_mis = warp.sum(h0_mis + (s_epilogue[unsafe_offset=lane] if (wid == 0 and lane < 16) else UInt64(0)))
    barrier()

    if lane == 0 and wid < 16:
        s_epilogue[unsafe_offset=wid] = w_clk
    barrier()
    var c_half0 = s_epilogue[unsafe_offset=lane] if (wid == 0 and lane < 16) else UInt64(0)
    barrier()
    if lane == 0 and wid >= 16:
        s_epilogue[unsafe_offset=wid - 16] = w_clk
    barrier()
    var c_half1 = s_epilogue[unsafe_offset=lane] if (wid == 0 and lane < 16) else UInt64(0)
    var c_max = c_half0 if c_half0 >= c_half1 else c_half1
    if wid == 0:
        for i_c in range(1, 16):
            var oc = warp.shuffle_down(c_max, UInt32(i_c))
            if oc > c_max:
                c_max = oc
    if tid == 0:
        var pruned = kk - nsel if kk > nsel else 0
        cta_sel_stats[unsafe_offset=cta_out_base + 0] = Int64(tot_req)
        cta_sel_stats[unsafe_offset=cta_out_base + 1] = Int64(tot_hit)
        cta_sel_stats[unsafe_offset=cta_out_base + 2] = Int64(tot_uni)
        cta_sel_stats[unsafe_offset=cta_out_base + 3] = Int64(tot_pre)
        cta_sel_stats[unsafe_offset=cta_out_base + 4] = Int64(tot_pst)
        cta_sel_stats[unsafe_offset=cta_out_base + 5] = Int64(tot_mis)
        cta_sel_stats[unsafe_offset=cta_out_base + 6] = Int64(c_max)
        cta_sel_stats[unsafe_offset=cta_out_base + 7] = Int64(pruned)

# Patch sel_slot from -1 to >= 0 after batched Copy-Engine DMA + scatter_dma_slab_to_arena_kernel.
# Any channel still missing (only active pin_conflicts) remains -1 for 32B/warp apply_corr_hybrid_m fallback
# and is written non-atomically via 128 B __shared__ epilogue to cta_patch_stats[(lin_id * MAX_K + col) * 4 + {0,1,2}].
# Launch: grid_dim=m, block_dim=256.
def resolve_patched_slots_kernel[
    cho: ImmOrigin, cno: ImmOrigin, co: MutOrigin, slo: MutOrigin, ufo: MutOrigin, sto: MutOrigin
](
    sel_ch: ImmPointer[Int32, cho],
    sel_cnt: ImmPointer[Int32, cno],
    slot_ctrl: MutPointer[UInt64, co],
    sel_slot: MutPointer[Int32, slo],
    union_flags: MutPointer[Int32, ufo],
    cta_patch_stats: MutPointer[Int64, sto],
    max_k_in: Int32, row_bytes: Int32, lin_id: Int32,
    n_sets: Int32, ctrl_base: Int32, bucket_slot_base: Int32,
    active_seq: UInt32, union_stamp_base: Int32,
):
    var col = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var lane = tid & 31
    var wid = tid >> 5
    var clk0 = UInt64(0)
    if lane == 0:
        clk0 = read_sm_clock64()
    var mk = Int(max_k_in)
    var nsel = Int(sel_cnt[unsafe_offset=col])
    var col_base = col * mk
    var ns = Int(n_sets)
    var cb = Int(ctrl_base)
    var bbase = Int(bucket_slot_base)
    var u_base = Int(lin_id) * mk
    var rb64 = Int64(row_bytes)
    var stamp_miss = Int32(Int(union_stamp_base) + 2)
    var stamp_kse = Int32(Int(union_stamp_base) + 3)

    var patched_col_b = Int64(0)
    var kse_union_b = Int64(0)

    for idx_i in range(tid, nsel, 256):
        if Int(sel_slot[unsafe_offset=col_base + idx_i]) < 0:
            var ch = Int(sel_ch[unsafe_offset=col_base + idx_i])
            var sidx = hash_set_idx(ch, ns)
            var resolved = -1
            for w in range(WAYS):
                var c_ptr = slot_ctrl.unsafe_offset(cb + sidx * WAYS + w)
                var word = Atomic[UInt64, scope="device"].load[ordering=Ordering.ACQUIRE](c_ptr)
                if ((word >> 30) & UInt64(3)) == UInt64(0) and Int(word & UInt64(0xFFFF)) == ch:
                    var w_seq = UInt32((word >> 32) & UInt64(0x0FFF_FFFF))
                    if w_seq >= active_seq:
                        resolved = bbase + sidx * WAYS + w
                    else:
                        var nf = Int((word >> 16) & UInt64(15))
                        var desired = (UInt64(active_seq) << 32) | (UInt64(nf) << 16) | UInt64(ch)
                        if Atomic[UInt64, scope="device"].compare_exchange[
                            failure_ordering=Ordering.ACQUIRE,
                            success_ordering=Ordering.ACQUIRE_RELEASE,
                        ](c_ptr, word, desired):
                            resolved = bbase + sidx * WAYS + w
                        else:
                            var word2 = Atomic[UInt64, scope="device"].load[ordering=Ordering.ACQUIRE](c_ptr)
                            if ((word2 >> 30) & UInt64(3)) == UInt64(0) and Int(word2 & UInt64(0xFFFF)) == ch:
                                if UInt32((word2 >> 32) & UInt64(0x0FFF_FFFF)) >= active_seq:
                                    resolved = bbase + sidx * WAYS + w
                    break
            if resolved >= 0:
                sel_slot[unsafe_offset=col_base + idx_i] = Int32(resolved)
                patched_col_b += rb64
            else:
                var uf_ptr = union_flags.unsafe_offset(u_base + ch)
                var exp_miss = stamp_miss
                if Atomic[Int32, scope="device"].compare_exchange[
                    failure_ordering=Ordering.RELAXED,
                    success_ordering=Ordering.RELAXED,
                ](uf_ptr, exp_miss, stamp_kse):
                    kse_union_b += rb64

    var w_pat = warp.sum(patched_col_b)
    var w_kse = warp.sum(kse_union_b)
    var w_clk = UInt64(0)
    if lane == 0:
        var clk1 = read_sm_clock64()
        w_clk = (clk1 - clk0) if clk1 >= clk0 else UInt64(0)
    var s_epilogue = stack_allocation[16, UInt64, address_space=AddressSpace.SHARED]()
    if lane == 0 and wid < 8:
        s_epilogue[unsafe_offset=wid * 2 + 0] = UInt64(w_pat)
        s_epilogue[unsafe_offset=wid * 2 + 1] = UInt64(w_kse)
    barrier()
    var tot_pat = UInt64(0)
    var tot_kse = UInt64(0)
    if wid == 0:
        var a = s_epilogue[unsafe_offset=lane * 2 + 0] if lane < 8 else UInt64(0)
        var b = s_epilogue[unsafe_offset=lane * 2 + 1] if lane < 8 else UInt64(0)
        tot_pat = warp.sum(a)
        tot_kse = warp.sum(b)
    barrier()
    if lane == 0 and wid < 8:
        s_epilogue[unsafe_offset=wid] = w_clk
    barrier()
    var max_clk = UInt64(0)
    if wid == 0:
        var c = s_epilogue[unsafe_offset=lane] if lane < 8 else UInt64(0)
        for off in range(1, 8):
            var oc = warp.shuffle_down(c, UInt32(off))
            if oc > c:
                c = oc
        max_clk = c
    if tid == 0:
        var pbase = (Int(lin_id) * MAX_K + col) * 4
        cta_patch_stats[unsafe_offset=pbase + 0] = Int64(tot_pat)
        cta_patch_stats[unsafe_offset=pbase + 1] = Int64(tot_kse)
        cta_patch_stats[unsafe_offset=pbase + 2] = Int64(max_clk)

# Deterministic Post-Selection W=8 Ring-Buffer Plane Update. Launch: grid_dim=min(m, 8), block_dim=256.
def update_w8_bitset_m[
    cho: ImmOrigin, cno: ImmOrigin, bo: MutOrigin
](
    sel_ch: ImmPointer[Int32, cho],
    sel_cnt: ImmPointer[Int32, cno],
    w8_bitset: MutPointer[UInt64, bo],
    kdim: Int32, max_k_in: Int32, lin_woff: Int32, bitset_words_per_plane: Int32,
    cur_plane_idx: Int32, col_offset: Int32,
):
    var col = Int(col_offset) + Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var nwords = Int(kdim) >> 6
    var plane_base = ((Int(cur_plane_idx) + col) & 7) * Int(bitset_words_per_plane) + Int(lin_woff)
    for w_i in range(tid, nwords, 256):
        w8_bitset[unsafe_offset=plane_base + w_i] = UInt64(0)
    barrier()
    var nsel = Int(sel_cnt[unsafe_offset=col])
    var col_base = col * Int(max_k_in)
    for idx_i in range(tid, nsel, 256):
        var ch = Int(sel_ch[unsafe_offset=col_base + idx_i])
        var bw_ptr = w8_bitset.unsafe_offset(plane_base + (ch >> 6))
        var bmask = UInt64(1) << UInt64(ch & 63)
        for _ in range(128):
            var cur_bw = Atomic[UInt64, scope="device"].load[ordering=Ordering.RELAXED](bw_ptr)
            if (cur_bw & bmask) != UInt64(0):
                break
            if Atomic[UInt64, scope="device"].compare_exchange[
                failure_ordering=Ordering.RELAXED,
                success_ordering=Ordering.RELAXED,
            ](bw_ptr, cur_bw, cur_bw | bmask):
                break

# Wait-free Hybrid Consumer Kernel (CACHE_BIT_EXACT 0.0-ULP invariant) widened to 32 B/warp (1.000x 32 B GDDR6 sector coalescing):
# Each thread processes 1 packed byte = 2 consecutive output rows (r0, r1), so each 32-lane warp reads 32 contiguous bytes
# (1 full 32 B GDDR6 sector instead of 16 B/warp). Launch: grid_dim=(ceildiv(n, 256), KS, m), block_dim=128.
def apply_corr_hybrid_m[
    sro: ImmOrigin, xo: ImmOrigin, cho: ImmOrigin, slo: ImmOrigin, cno: ImmOrigin,
    bo: ImmOrigin, ho: ImmOrigin, po: MutOrigin, co: MutOrigin
](
    s_row: ImmPointer[Float32, sro],
    x: ImmPointer[BFloat16, xo],
    sel_ch: ImmPointer[Int32, cho],
    sel_slot: ImmPointer[Int32, slo],
    sel_cnt: ImmPointer[Int32, cno],
    bucket_u8: ImmPointer[UInt8, bo],
    plug_host: ImmPointer[UInt8, ho],
    part: MutPointer[Float32, po],
    cta_patch_stats: MutPointer[Int64, co],
    n: Int32, kdim: Int32, max_k_in: Int32, lin_id: Int32,
):
    var tid = Int(thread_idx.x)
    var g_byte = Int(block_idx.x) * 128 + tid
    var r0 = g_byte * 2
    var r1 = r0 + 1
    var s = Int(block_idx.y)
    var col = Int(block_idx.z)
    var track_clk = (Int(block_idx.x) == 0 and s == 0 and tid == 0)
    var clk0 = UInt64(0)
    if track_clk:
        clk0 = read_sm_clock64()
    var nn = Int(n)
    var kk = Int(kdim)
    var half = nn // 2
    var cn = Int(sel_cnt[unsafe_offset=col])
    var chunk = (cn + KS - 1) // KS
    var lo = s * chunk
    var hi = lo + chunk
    if hi > cn:
        hi = cn
    var sr0 = s_row[unsafe_offset=r0] if g_byte < half else Float32(0)
    var sr1 = s_row[unsafe_offset=r1] if g_byte < half else Float32(0)
    var acc0 = Float32(0)
    var acc1 = Float32(0)
    var col_sel_base = col * Int(max_k_in)
    var x_base = col * kk

    for i in range(lo, hi):
        var c = Int(sel_ch[unsafe_offset=col_sel_base + i])
        var slot = Int(sel_slot[unsafe_offset=col_sel_base + i])
        var xv = x[unsafe_offset=x_base + c].cast[DType.float32]()
        if slot >= 0:
            if g_byte < half:
                var pb = bucket_u8[unsafe_offset=slot * half + g_byte]
                var u0 = Int(pb & UInt8(15))
                var u1 = Int((pb >> UInt8(4)) & UInt8(15))
                acc0 += (Float32(u0 - 8) * sr0) * xv
                acc1 += (Float32(u1 - 8) * sr1) * xv
        elif slot <= -2:
            var st_slot = -slot - 2
            if g_byte < half:
                var pb = plug_host[unsafe_offset=st_slot * half + g_byte]
                var u0 = Int(pb & UInt8(15))
                var u1 = Int((pb >> UInt8(4)) & UInt8(15))
                acc0 += (Float32(u0 - 8) * sr0) * xv
                acc1 += (Float32(u1 - 8) * sr1) * xv
        else:
            if g_byte < half:
                var pb = plug_host[unsafe_offset=c * half + g_byte]
                var u0 = Int(pb & UInt8(15))
                var u1 = Int((pb >> UInt8(4)) & UInt8(15))
                acc0 += (Float32(u0 - 8) * sr0) * xv
                acc1 += (Float32(u1 - 8) * sr1) * xv

    if g_byte < half:
        var pbase = (col * KS + s) * nn
        part[unsafe_offset=pbase + r0] = acc0
        part[unsafe_offset=pbase + r1] = acc1
    if track_clk:
        var clk1 = read_sm_clock64()
        cta_patch_stats[unsafe_offset=(Int(lin_id) * MAX_K + col) * 4 + 3] = Int64((clk1 - clk0) if clk1 >= clk0 else UInt64(0))

def combine_corr_m[
    po: ImmOrigin, yo: MutOrigin
](part: ImmPointer[Float32, po], y: MutPointer[Float32, yo], n: Int32):
    var r = Int(global_idx.x)
    var nn = Int(n)
    if r >= nn:
        return
    var col = Int(block_idx.y)
    var base = col * KS * nn
    var acc = part[unsafe_offset=base + r]
    for s in range(1, KS):
        acc = acc + part[unsafe_offset=base + s * nn + r]
    var yidx = col * nn + r
    y[unsafe_offset=yidx] = y[unsafe_offset=yidx] + acc

# Multi-layer KV carried-error reduction vs full-residual RI-006 reference KV across n_layers x (K, V) at step s.
# Launch: grid_dim=gen_steps, block_dim=256.
def kv_velocity_reduce_kernel[
    ak: ImmOrigin, av: ImmOrigin, rk: ImmOrigin, rv: ImmOrigin, oo: MutOrigin
](
    arm_k: ImmPointer[Float32, ak],
    arm_v: ImmPointer[Float32, av],
    ref_k: ImmPointer[Float32, rk],
    ref_v: ImmPointer[Float32, rv],
    rel_err_out: MutPointer[Float32, oo],
    nkv: Int32, hd: Int32, ctx_len: Int32, n_layers: Int32, ref_ctx_len: Int32, q_start: Int32,
):
    var s = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var q = Int(q_start) + s
    var stride_pos = Int(nkv) * Int(hd)
    var stride_l_arm = Int(ctx_len) * stride_pos
    var stride_l_ref = Int(ref_ctx_len) * stride_pos
    var diff_sq = Float64(0)
    var ref_sq = Float64(0)
    var total_elems = Int(n_layers) * stride_pos
    for idx in range(tid, total_elems, 256):
        var lr = idx // stride_pos
        var rem = idx - lr * stride_pos
        var a_off = lr * stride_l_arm + q * stride_pos + rem
        var r_off = lr * stride_l_ref + q * stride_pos + rem
        var dk = Float64(arm_k[unsafe_offset=a_off] - ref_k[unsafe_offset=r_off])
        var dv = Float64(arm_v[unsafe_offset=a_off] - ref_v[unsafe_offset=r_off])
        var rk_v = Float64(ref_k[unsafe_offset=r_off])
        var rv_v = Float64(ref_v[unsafe_offset=r_off])
        diff_sq += dk * dk + dv * dv
        ref_sq += rk_v * rk_v + rv_v * rv_v
    var sh_d = stack_allocation[256, Float64, address_space=AddressSpace.SHARED]()
    var sh_r = stack_allocation[256, Float64, address_space=AddressSpace.SHARED]()
    sh_d[unsafe_offset=tid] = diff_sq
    sh_r[unsafe_offset=tid] = ref_sq
    barrier()
    comptime for step in range(8):
        comptime off = 128 >> step
        if tid < off:
            sh_d[unsafe_offset=tid] = sh_d[unsafe_offset=tid] + sh_d[unsafe_offset=tid + off]
            sh_r[unsafe_offset=tid] = sh_r[unsafe_offset=tid] + sh_r[unsafe_offset=tid + off]
        barrier()
    if tid == 0:
        var denom = sh_r[unsafe_offset=0] if sh_r[unsafe_offset=0] > 1e-12 else 1e-12
        rel_err_out[unsafe_offset=s] = Float32(sqrt(sh_d[unsafe_offset=0] / denom))

# Chunked vocab logits projection: reads emb[v_local * h_dim + k] and writes logits[gcol * v_total + v_offset + v_local].
def logits_warp_m[
    xo: ImmOrigin, eo: ImmOrigin, lo: MutOrigin
](
    hidden: ImmPointer[BFloat16, xo],
    emb: ImmPointer[BFloat16, eo],
    logits: MutPointer[Float32, lo],
    h_dim: Int32, v_total: Int32, v_offset: Int32, v_chunk_len: Int32, m: Int32,
):
    var tid = Int(thread_idx.x)
    var lane = tid & 31
    var wid = tid >> 5
    var v_local = Int(block_idx.x) * 4 + wid
    var col0 = Int(block_idx.y) * BCOL
    var mm = Int(m)
    var hh = Int(h_dim)
    var vv_tot = Int(v_total)
    var v_off = Int(v_offset)
    var v_clen = Int(v_chunk_len)
    var red = stack_allocation[BCOL * 128, Float32, address_space=AddressSpace.SHARED]()
    var acc = SIMD[DType.float32, BCOL](0)
    if v_local < v_clen:
        var ebase = v_local * hh
        for k in range(lane, hh, 32):
            var ev = emb[unsafe_offset=ebase + k].cast[DType.float32]()
            comptime for col in range(BCOL):
                var gcol = col0 + col
                if gcol < mm:
                    acc[col] += hidden[unsafe_offset=gcol * hh + k].cast[DType.float32]() * ev
    comptime for col in range(BCOL):
        red[unsafe_offset=col * 128 + tid] = acc[col]
    barrier()
    if lane == 0 and v_local < v_clen:
        comptime for col in range(BCOL):
            var gcol = col0 + col
            if gcol < mm:
                var s = Float32(0)
                var rbase = col * 128 + wid * 32
                for j in range(32):
                    s += red[unsafe_offset=rbase + j]
                logits[unsafe_offset=gcol * vv_tot + v_off + v_local] = s

def ce_argmax_block_m[
    lo: ImmOrigin, to: ImmOrigin, so: MutOrigin, io: MutOrigin
](
    lg: ImmPointer[Float32, lo],
    tgt: ImmPointer[Int32, to],
    loss: MutPointer[Float32, so],
    top1: MutPointer[Int32, io],
    v_total: Int32,
):
    var col = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var vv = Int(v_total)
    var lbase = col * vv
    var rmx = stack_allocation[256, Float32, address_space=AddressSpace.SHARED]()
    var rmi = stack_allocation[256, Int32, address_space=AddressSpace.SHARED]()
    var mx = Float32(-1e30)
    var mi = Int32(vv)
    for v in range(tid, vv, 256):
        var x = bf16r(lg[unsafe_offset=lbase + v])
        if x > mx or (x == mx and Int32(v) < mi):
            mx = x
            mi = Int32(v)
    rmx[unsafe_offset=tid] = mx
    rmi[unsafe_offset=tid] = mi
    barrier()
    comptime for step in range(8):
        comptime off = 128 >> step
        if tid < off:
            var bx = rmx[unsafe_offset=tid + off]
            var bi = rmi[unsafe_offset=tid + off]
            var ax = rmx[unsafe_offset=tid]
            var ai = rmi[unsafe_offset=tid]
            if bx > ax or (bx == ax and bi < ai):
                rmx[unsafe_offset=tid] = bx
                rmi[unsafe_offset=tid] = bi
        barrier()
    var gmx = rmx[unsafe_offset=0]
    var gmi = rmi[unsafe_offset=0]
    var ps = Float32(0)
    for v in range(tid, vv, 256):
        ps += exp(bf16r(lg[unsafe_offset=lbase + v]) - gmx)
    barrier()
    rmx[unsafe_offset=tid] = ps
    barrier()
    comptime for step in range(8):
        comptime off = 128 >> step
        if tid < off:
            rmx[unsafe_offset=tid] = rmx[unsafe_offset=tid] + rmx[unsafe_offset=tid + off]
        barrier()
    if tid == 0:
        var t = Int(tgt[unsafe_offset=col])
        loss[unsafe_offset=col] = log(rmx[unsafe_offset=0]) + gmx - bf16r(lg[unsafe_offset=lbase + t])
        top1[unsafe_offset=col] = gmi

def margin_block_m[
    lo: ImmOrigin, io: ImmOrigin, mo: MutOrigin
](lg: ImmPointer[Float32, lo], top1: ImmPointer[Int32, io], gap: MutPointer[Float32, mo], v_total: Int32):
    var col = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var vv = Int(v_total)
    var lbase = col * vv
    var rmx = stack_allocation[256, Float32, address_space=AddressSpace.SHARED]()
    var t = Int(top1[unsafe_offset=col])
    var mx = Float32(-1e30)
    for v in range(tid, vv, 256):
        if v != t:
            var x = bf16r(lg[unsafe_offset=lbase + v])
            if x > mx:
                mx = x
    rmx[unsafe_offset=tid] = mx
    barrier()
    comptime for step in range(8):
        comptime off = 128 >> step
        if tid < off:
            var bx = rmx[unsafe_offset=tid + off]
            if bx > rmx[unsafe_offset=tid]:
                rmx[unsafe_offset=tid] = bx
        barrier()
    if tid == 0:
        gap[unsafe_offset=col] = bf16r(lg[unsafe_offset=lbase + t]) - rmx[unsafe_offset=0]

def draft_argmax_margin[
    lo: ImmOrigin, to: MutOrigin, ho: MutOrigin
](lg: ImmPointer[Float32, lo], next_tok: MutPointer[Int32, to], host_out: MutPointer[Int32, ho], next_idx: Int32, v_total: Int32):
    var tid = Int(thread_idx.x)
    var vv = Int(v_total)
    var rmx = stack_allocation[256, Float32, address_space=AddressSpace.SHARED]()
    var rmi = stack_allocation[256, Int32, address_space=AddressSpace.SHARED]()
    var mx = Float32(-1e30)
    var mi = Int32(vv)
    for v in range(tid, vv, 256):
        var x = bf16r(lg[unsafe_offset=v])
        if x > mx or (x == mx and Int32(v) < mi):
            mx = x
            mi = Int32(v)
    rmx[unsafe_offset=tid] = mx
    rmi[unsafe_offset=tid] = mi
    barrier()
    comptime for step in range(8):
        comptime off = 128 >> step
        if tid < off:
            var bx = rmx[unsafe_offset=tid + off]
            var bi = rmi[unsafe_offset=tid + off]
            var ax = rmx[unsafe_offset=tid]
            var ai = rmi[unsafe_offset=tid]
            if bx > ax or (bx == ax and bi < ai):
                rmx[unsafe_offset=tid] = bx
                rmi[unsafe_offset=tid] = bi
        barrier()
    var gmx = rmx[unsafe_offset=0]
    var gmi = rmi[unsafe_offset=0]
    var mx2 = Float32(-1e30)
    for v in range(tid, vv, 256):
        if Int32(v) != gmi:
            var x2 = bf16r(lg[unsafe_offset=v])
            if x2 > mx2:
                mx2 = x2
    barrier()
    rmx[unsafe_offset=tid] = mx2
    barrier()
    comptime for step in range(8):
        comptime off = 128 >> step
        if tid < off:
            var bx2 = rmx[unsafe_offset=tid + off]
            if bx2 > rmx[unsafe_offset=tid]:
                rmx[unsafe_offset=tid] = bx2
        barrier()
    if tid == 0:
        var gap = gmx - rmx[unsafe_offset=0]
        next_tok[unsafe_offset=Int(next_idx)] = gmi
        host_out[unsafe_offset=0] = gmi
        host_out[unsafe_offset=1] = Int32(Int(Float64(gap) * 100.0))

def check_interior_share(sf: Float64, sr: Float64, sc: Float64, kk: Int, k_ref_tsv: Int, lin_id: Int) raises -> Tuple[Int, Int]:
    if sf <= 0.0 or sc >= 1.0 or sf > sr + 1e-9 or sr > sc + 1e-9:
        raise Error("BANG_BANG_REJECTION: interior share violation at linear " + String(lin_id))
    var kf = Int(sf * Float64(kk) + 0.999999)
    var kc = Int(sc * Float64(kk))
    if kf < 1 or kc >= kk or k_ref_tsv < kf or k_ref_tsv > kc:
        raise Error("BANG_BANG_REJECTION: channel count hits 0% or 100% boundary at linear " + String(lin_id))
    return (kf, kc)

def validate_and_load_flight_calibration(
    tsv_path: String,
    cfg: ModelConfig,
    mut s_floor_out: List[Float64],
    mut s_ref_out: List[Float64],
    mut s_cap_out: List[Float64],
    mut k_floor_out: List[Int],
    mut k_ref_out: List[Int],
    mut k_cap_out: List[Int],
) raises:
    var raw = open(tsv_path, "r").read()
    var lines = raw.split("\n")
    var count = 0
    for li in range(1, len(lines)):
        var ln = String(lines[li])
        if ln.byte_length() < 5:
            continue
        var cols = ln.split("\t")
        if len(cols) < 12:
            raise Error("FlightCalibration TSV malformed line " + String(li))
        var lin_id = parse_uint(String(cols[0]), "linear_id")
        if lin_id != count:
            raise Error("FlightCalibration linear_id out of sequence")
        var sf = parse_f64_simple(String(cols[8]))
        var sr = parse_f64_simple(String(cols[9]))
        var sc = parse_f64_simple(String(cols[10]))
        var k_ref_tsv = parse_uint(String(cols[11]), "k_cols_ref")
        var kk = cfg.kin[lin_id & 3]
        var k_bounds = check_interior_share(sf, sr, sc, kk, k_ref_tsv, lin_id)
        s_floor_out.append(sf)
        s_ref_out.append(sr)
        s_cap_out.append(sc)
        k_floor_out.append(k_bounds[0])
        k_ref_out.append(k_ref_tsv)
        k_cap_out.append(k_bounds[1])
        count += 1
    var expected = cfg.n_layers * 4
    if count != expected:
        raise Error("FlightCalibration must contain " + String(expected) + " linears, got " + String(count))

# Flexible Host Backing Store: uses pinned HostBuffer when permitted, gracefully falls back to List[UInt8]
# paired with bounded <= 160 MiB pinned staging slabs when RLIMIT_MEMLOCK restricts pinning.
struct HostBlob(Movable):
    var nbytes: Int
    var is_pinned: Bool
    var hb: HostBuffer[DType.uint8]
    var raw: List[UInt8]

    def __init__(out self, ctx: DeviceContext, nbytes: Int, prefer_pinned: Bool, force_pinned: Bool) raises:
        self.nbytes = nbytes
        self.raw = List[UInt8]()
        if prefer_pinned:
            try:
                self.hb = ctx.enqueue_create_host_buffer[DType.uint8](nbytes)
                self.is_pinned = True
                return
            except e:
                if force_pinned:
                    raise e^
        self.hb = ctx.enqueue_create_host_buffer[DType.uint8](1)
        self.is_pinned = False
        self.raw.resize(nbytes, 0)

    def mut_ptr(mut self) -> MutPointer[UInt8, MutUntrackedOrigin]:
        if self.is_pinned:
            return self.hb.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        return self.raw.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()

    def imm_ptr(self) -> ImmPointer[UInt8, ImmUntrackedOrigin]:
        if self.is_pinned:
            return self.hb.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin]()
        return self.raw.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin]()

def copy_u64_aligned[
    do: MutOrigin, so: ImmOrigin
](
    dst: MutPointer[UInt8, do],
    src: ImmPointer[UInt8, so],
    nbytes: Int,
):
    var w8 = nbytes >> 3
    var dp = dst.unsafe_bitcast[UInt64]()
    var sp = src.unsafe_bitcast[UInt64]()
    for i in range(w8):
        dp[unsafe_offset=i] = sp[unsafe_offset=i]
    for b in range(w8 * 8, nbytes):
        dst[unsafe_offset=b] = src[unsafe_offset=b]

def dma_h2d_blob(
    dma_ctx: DeviceContext,
    dst_dev: DeviceBuffer[DType.uint8],
    src_blob: HostBlob,
    src_off: Int,
    nbytes: Int,
    stage_hb: HostBuffer[DType.uint8],
    stage_cap: Int,
) raises:
    if src_blob.is_pinned:
        if src_off == 0 and nbytes == len(dst_dev) and nbytes == src_blob.nbytes:
            dma_ctx.enqueue_copy(dst_buf=dst_dev, src_buf=src_blob.hb)
        else:
            var sv = src_blob.hb.create_sub_buffer[DType.uint8](src_off, nbytes)
            var dv = dst_dev.create_sub_buffer[DType.uint8](0, nbytes)
            dma_ctx.enqueue_copy(dst_buf=dv, src_buf=sv)
        return
    var pos = 0
    while pos < nbytes:
        var take = stage_cap if (pos + stage_cap <= nbytes) else (nbytes - pos)
        copy_u64_aligned(
            stage_hb.unsafe_ptr(),
            src_blob.raw.unsafe_ptr().unsafe_offset(src_off + pos),
            take,
        )
        var sv = stage_hb.create_sub_buffer[DType.uint8](0, take)
        var dv = dst_dev.create_sub_buffer[DType.uint8](pos, take)
        dma_ctx.enqueue_copy(dst_buf=dv, src_buf=sv)
        dma_ctx.synchronize()
        pos += take

struct RingLayerSlot(Copyable, Movable):
    var hk32: List[DeviceBuffer[DType.uint32]]
    var sk_v: List[DeviceBuffer[DType.float32]]
    var srow_v: List[DeviceBuffer[DType.float32]]
    var coll2_v: List[DeviceBuffer[DType.float32]]
    var in_norm: DeviceBuffer[DType.bfloat16]
    var post_norm: DeviceBuffer[DType.bfloat16]

    def __init__(
        out self,
        ctx: DeviceContext,
        base_dev: DeviceBuffer[DType.uint8],
        cfg: ModelConfig,
        layout: LayerPackLayout,
    ):
        self.hk32 = List[DeviceBuffer[DType.uint32]]()
        self.sk_v = List[DeviceBuffer[DType.float32]]()
        self.srow_v = List[DeviceBuffer[DType.float32]]()
        self.coll2_v = List[DeviceBuffer[DType.float32]]()
        var p = base_dev.unsafe_ptr()
        for c in range(4):
            var nb = cfg.nout[c] * cfg.kin[c] // 2
            self.hk32.append(DeviceBuffer[DType.uint32](ctx, p.unsafe_offset(layout.off_hole[c]).unsafe_bitcast[UInt32](), nb // 4, owning=False))
            self.sk_v.append(DeviceBuffer[DType.float32](ctx, p.unsafe_offset(layout.off_scales[c]).unsafe_bitcast[Float32](), cfg.nout[c] * cfg.kin[c] // 64, owning=False))
            self.srow_v.append(DeviceBuffer[DType.float32](ctx, p.unsafe_offset(layout.off_srow[c]).unsafe_bitcast[Float32](), cfg.nout[c], owning=False))
            self.coll2_v.append(DeviceBuffer[DType.float32](ctx, p.unsafe_offset(layout.off_coll2[c]).unsafe_bitcast[Float32](), cfg.kin[c], owning=False))
        self.in_norm = DeviceBuffer[DType.bfloat16](ctx, p.unsafe_offset(layout.off_in_norm).unsafe_bitcast[BFloat16](), cfg.h_dim, owning=False)
        self.post_norm = DeviceBuffer[DType.bfloat16](ctx, p.unsafe_offset(layout.off_post_norm).unsafe_bitcast[BFloat16](), cfg.h_dim, owning=False)

def main() raises:
    var args = argv()
    var inject_bang_bang = False
    var inject_stale_cache = False
    var run_self_test = False

    var pin_dir = String("")
    var model_dir = String("")
    var art_dir = String("")
    var pos_non_flag = List[String]()

    var regime = parse_uint(getenv("GLINT_REGIME", "1"), "GLINT_REGIME")
    var vram_cap_str = getenv("GLINT_VRAM_CAP_MIB", "")
    var fold_slots_str = getenv("GLINT_FOLD_RING_SLOTS", "")
    var pool_mib_str = getenv("GLINT_POOL_MIB", "")
    var cal_path = getenv("GLINT_FLIGHT_TSV", "/home/workspace/reports/glint_research_intake_20261211/wave1_costates/flight_calibration_128.tsv")
    var pin_v2_path = getenv("GLINT_PIN_V2", "/home/workspace/lakes/p7_glint/pin_v2_ri006_kmajor/pin_v2_ri006_kmajor.safetensors")
    var eval_tokens_path = getenv("GLINT_EVAL_TOKENS", "")
    var arch_req = getenv("GLINT_ARCH", "auto")
    var policy = getenv("GLINT_POLICY", "s78")
    var frcp = getenv("GLINT_FORCE_FILE", "")
    var jsonl_path = getenv("GLINT_TELEMETRY_JSONL", "")
    var memlock_req = getenv("GLINT_MEMLOCK_MODE", "auto")
    var ctx_len = parse_uint(getenv("GLINT_CTX_LEN", "2048"), "GLINT_CTX_LEN")
    var v_chunk_cfg = parse_uint(getenv("GLINT_V_CHUNK", String(V_CHUNK_DEFAULT)), "GLINT_V_CHUNK")
    var n_prompts = parse_uint(getenv("GLINT_N_PROMPTS", "12"), "GLINT_N_PROMPTS")
    var gen_steps = parse_uint(getenv("GLINT_GEN_STEPS", "32"), "GLINT_GEN_STEPS")
    var draft_k_cli = -1
    var prefill_k_cli = -1
    var steps_override = -1
    var tok_stride_override = -1

    var ai = 1
    while ai < len(args):
        var a = String(args[ai])
        if a == "--self-test":
            run_self_test = True
        elif a == "--inject-bang-bang":
            inject_bang_bang = True
        elif a == "--inject-stale-cache":
            inject_stale_cache = True
        elif a == "--regime" and ai + 1 < len(args):
            ai += 1
            regime = parse_uint(String(args[ai]), "--regime")
        elif a == "--vram-cap-mib" and ai + 1 < len(args):
            ai += 1
            vram_cap_str = String(args[ai])
        elif a == "--fold-ring-slots" and ai + 1 < len(args):
            ai += 1
            fold_slots_str = String(args[ai])
        elif a == "--pool-mib" and ai + 1 < len(args):
            ai += 1
            pool_mib_str = String(args[ai])
        elif a == "--calib-tsv" and ai + 1 < len(args):
            ai += 1
            cal_path = String(args[ai])
        elif a == "--pin-v2" and ai + 1 < len(args):
            ai += 1
            pin_v2_path = String(args[ai])
        elif a == "--pin-dir" and ai + 1 < len(args):
            ai += 1
            pin_dir = String(args[ai])
        elif a == "--model-dir" and ai + 1 < len(args):
            ai += 1
            model_dir = String(args[ai])
        elif a == "--art-dir" and ai + 1 < len(args):
            ai += 1
            art_dir = String(args[ai])
        elif a == "--eval-tokens" and ai + 1 < len(args):
            ai += 1
            eval_tokens_path = String(args[ai])
        elif a == "--arch" and ai + 1 < len(args):
            ai += 1
            arch_req = String(args[ai])
        elif a == "--policy" and ai + 1 < len(args):
            ai += 1
            policy = String(args[ai])
        elif a == "--force-file" and ai + 1 < len(args):
            ai += 1
            frcp = String(args[ai])
        elif a == "--jsonl" and ai + 1 < len(args):
            ai += 1
            jsonl_path = String(args[ai])
        elif a == "--memlock-mode" and ai + 1 < len(args):
            ai += 1
            memlock_req = String(args[ai])
        elif a == "--ctx" and ai + 1 < len(args):
            ai += 1
            ctx_len = parse_uint(String(args[ai]), "--ctx")
        elif a == "--v-chunk" and ai + 1 < len(args):
            ai += 1
            v_chunk_cfg = parse_uint(String(args[ai]), "--v-chunk")
        elif a == "--n-prompts" and ai + 1 < len(args):
            ai += 1
            n_prompts = parse_uint(String(args[ai]), "--n-prompts")
        elif a == "--gen-steps" and ai + 1 < len(args):
            ai += 1
            gen_steps = parse_uint(String(args[ai]), "--gen-steps")
        elif a == "--draft-k" and ai + 1 < len(args):
            ai += 1
            draft_k_cli = parse_uint(String(args[ai]), "--draft-k")
        elif a == "--prefill-k" and ai + 1 < len(args):
            ai += 1
            prefill_k_cli = parse_uint(String(args[ai]), "--prefill-k")
        elif a == "--steps" and ai + 1 < len(args):
            ai += 1
            steps_override = parse_uint(String(args[ai]), "--steps")
        elif a == "--tok-stride" and ai + 1 < len(args):
            ai += 1
            tok_stride_override = parse_uint(String(args[ai]), "--tok-stride")
        elif a.startswith("--"):
            raise Error("Unknown CLI flag: " + a)
        else:
            pos_non_flag.append(a)
        ai += 1

    if pin_dir == "" and len(pos_non_flag) > 0:
        pin_dir = pos_non_flag[0]
    if model_dir == "" and len(pos_non_flag) > 1:
        model_dir = pos_non_flag[1]
    if art_dir == "" and len(pos_non_flag) > 2:
        art_dir = pos_non_flag[2]

    if regime != 1 and regime != 2:
        raise Error("regime must be 1 or 2")
    if policy != "s78" and policy != "static":
        raise Error("GLINT_POLICY / --policy must be 's78' or 'static'")

    if pin_dir != "":
        validate_glint_io_path(pin_dir, "--pin-dir")
    if model_dir != "":
        validate_glint_io_path(model_dir, "--model-dir")
    if art_dir != "":
        validate_glint_io_path(art_dir, "--art-dir")
    validate_glint_io_path(cal_path, "--calib-tsv")
    validate_glint_io_path(pin_v2_path, "--pin-v2")
    if eval_tokens_path != "":
        validate_glint_io_path(eval_tokens_path, "--eval-tokens")
    if frcp != "":
        validate_glint_io_path(frcp, "--force-file")
    if jsonl_path != "":
        validate_glint_io_path(jsonl_path, "--jsonl")

    var draft_k = draft_k_cli if draft_k_cli >= 0 else parse_uint(getenv("GLINT_DRAFT_K", "16"), "GLINT_DRAFT_K")
    var stop_m100 = parse_uint(getenv("GLINT_STOP_M100", "50"), "GLINT_STOP_M100")
    var s78_m100 = parse_uint(getenv("GLINT_S78_M100", "150"), "GLINT_S78_M100")
    var prefill_k = prefill_k_cli if prefill_k_cli >= 0 else parse_uint(getenv("GLINT_PREFILL_K", "8"), "GLINT_PREFILL_K")
    var roll_off = parse_uint(getenv("GLINT_ROLL_OFFSET", "0"), "GLINT_ROLL_OFFSET")
    var bypass_env = 1 if getenv("GLINT_BYPASS_CACHE", "0") == "1" else 0
    var idle_vram_mib = parse_uint(getenv("GLINT_IDLE_VRAM_MIB", "0"), "GLINT_IDLE_VRAM_MIB")
    var peak_vram_env = parse_uint(getenv("GLINT_PEAK_VRAM_MIB", "0"), "GLINT_PEAK_VRAM_MIB")

    if gen_steps < 1:
        raise Error("GLINT_GEN_STEPS / --gen-steps must be >= 1, got " + String(gen_steps))
    if n_prompts < 1:
        raise Error("GLINT_N_PROMPTS / --n-prompts must be >= 1, got " + String(n_prompts))
    if prefill_k < 1 or prefill_k > MAX_K:
        raise Error("GLINT-I5 fail-closed: prefill_k (" + String(prefill_k) + ") must satisfy 1 <= prefill_k <= MAX_K (" + String(MAX_K) + ")")
    if draft_k < 1 or draft_k + 1 > MAX_K:
        raise Error("GLINT-I5 fail-closed: draft_k + 1 (" + String(draft_k + 1) + ") must satisfy 2 <= draft_k + 1 <= MAX_K (" + String(MAX_K) + ")")

    if inject_bang_bang:
        print("TESTING BANG_BANG_REJECTION negative control on check_interior_share...")
        var caught_0 = False
        var caught_1 = False
        try:
            _ = check_interior_share(0.0, 0.5, 0.75, 3072, 1536, 0)
        except e0:
            if "BANG_BANG_REJECTION" in String(e0):
                caught_0 = True
        try:
            _ = check_interior_share(0.08, 0.5, 1.0, 3072, 1536, 0)
        except e1:
            if "BANG_BANG_REJECTION" in String(e1):
                caught_1 = True
        if caught_0 and caught_1:
            print("BANG_BANG_REJECTION_TRIGGERED: 0.0 and 1.0 shares both rejected by production check_interior_share")
            exit(3)
        raise Error("inject_bang_bang failed to reject 0.0 or 1.0 share")

    if pin_dir == "" or model_dir == "":
        raise Error("Usage: p7_glint_draft_verify --pin-dir PIN_DIR --model-dir MODEL_DIR [--art-dir ART_DIR] [flags]")

    var cfg = ModelConfig.from_model_dir(model_dir, arch_req)
    var pool_mib = parse_f64_simple(pool_mib_str) if pool_mib_str != "" else (Float64(1024.0) if cfg.h_dim >= 5120 else Float64(564.0))
    var fold_ring_slots = parse_uint(fold_slots_str, "fold_ring_slots") if fold_slots_str != "" else (cfg.n_layers if regime == 1 else 2)
    if regime == 2 and (fold_ring_slots < 2 or fold_ring_slots >= cfg.n_layers):
        if fold_ring_slots < 2:
            raise Error("Regime 2 requires --fold-ring-slots >= 2")
    var vram_cap_mib = parse_f64_simple(vram_cap_str) if vram_cap_str != "" else (
        Float64(7680.0) if cfg.h_dim >= 5120 else (Float64(2048.0) if regime == 2 else Float64(4608.0))
    )
    var split = SplitConfig(regime, vram_cap_mib, fold_ring_slots, pool_mib, ctx_len, v_chunk_cfg, memlock_req)

    var s_floor_l = List[Float64]()
    var s_ref_l = List[Float64]()
    var s_cap_l = List[Float64]()
    var k_floor_l = List[Int]()
    var k_ref_l = List[Int]()
    var k_cap_l = List[Int]()
    validate_and_load_flight_calibration(cal_path, cfg, s_floor_l, s_ref_l, s_cap_l, k_floor_l, k_ref_l, k_cap_l)

    var max_prompt_plus_gen = 64 + gen_steps
    if split.ctx_len < max_prompt_plus_gen:
        raise Error("GLINT-I5 fail-closed: ctx_len (" + String(split.ctx_len) + ") < required prompt+gen (" + String(max_prompt_plus_gen) + ")")
    var ref_ctx_len = max_prompt_plus_gen if max_prompt_plus_gen > REF_CTX_MIN else REF_CTX_MIN
    if ref_ctx_len > split.ctx_len:
        raise Error("GLINT-I5 fail-closed: ref_ctx_len (" + String(ref_ctx_len) + ") > ctx_len (" + String(split.ctx_len) + ")")

    var arena = ArenaGeom(cfg, split.pool_mib)
    var layout = LayerPackLayout(cfg)
    var attrib_total_b = compute_attributable_vram_bytes(cfg, split, arena, layout, MAX_K, KS, ref_ctx_len)
    var attrib_vram_mib = Float64(attrib_total_b) / (1024.0 * 1024.0)
    if arena.pool_total_mib > split.vram_cap_mib or attrib_vram_mib > split.vram_cap_mib:
        print(
            "VRAM_CAP_EXCEEDED: regime", split.regime,
            "pool_mib", arena.pool_total_mib,
            "attributable_vram_mib", attrib_vram_mib,
            "> vram_cap_mib", split.vram_cap_mib,
        )
        exit(5)

    var roll = (len(pos_non_flag) > 6 and "roll" in pos_non_flag[6]) or (steps_override > 0) or (not (run_self_test or inject_stale_cache))
    var steps = n_prompts * (63 + gen_steps)
    if steps_override > 0:
        steps = steps_override
    elif len(pos_non_flag) > 3:
        steps = parse_uint(pos_non_flag[3], "steps")
        if roll and steps < n_prompts * (63 + gen_steps):
            steps = n_prompts * (63 + gen_steps)

    var frc = List[Int]()
    if frcp != "":
        frc = parse_ints(open(frcp, "r").read())
        if len(frc) != n_prompts * gen_steps:
            raise Error("GLINT_FORCE_FILE must hold n_prompts*gen_steps integers, got " + String(len(frc)))

    if eval_tokens_path == "":
        if art_dir != "":
            eval_tokens_path = art_dir + "/eval_tokens_2048.txt"
        else:
            raise Error("Provide --eval-tokens or --art-dir")
    var toks_i = parse_ints(open(eval_tokens_path, "r").read())
    var min_req_toks = n_prompts * (64 + gen_steps)
    if len(toks_i) < min_req_toks:
        raise Error("eval_tokens too short: got " + String(len(toks_i)) + ", need >= " + String(min_req_toks))
    var toks = List[Int32]()
    for t in toks_i:
        if t < 0 or t >= cfg.vocab_size:
            raise Error("Token ID out of vocab range [0, " + String(cfg.vocab_size) + "): " + String(t))
        toks.append(Int32(t))
    var tok_stride = tok_stride_override if tok_stride_override > 0 else (128 if len(toks) >= 2048 else (64 + gen_steps))
    if (n_prompts - 1) * tok_stride + roll_off + 63 + gen_steps >= len(toks):
        if tok_stride == 128 and len(toks) >= n_prompts * (64 + gen_steps):
            tok_stride = 64 + gen_steps

    var rlim_info = parse_rlimit_memlock_kib()
    var rlimit_kib = rlim_info[0]
    var rlimit_unlim = rlim_info[1]
    var prefer_pinned = (split.memlock_mode_req != "staged")
    var force_pinned = (split.memlock_mode_req == "pinned")

    var ctx = DeviceContext()
    var fold_dma_ctx = ctx.select_stream(1) if ctx.num_streams() > 1 else ctx
    var ks = ctx.create_stream()
    var ev_dma_done = ctx.create_event()
    var ev_fold_ready = List[DeviceEvent]()
    var ev_fold_consumed = List[DeviceEvent]()
    for _ in range(split.fold_ring_slots):
        ev_fold_ready.append(ctx.create_event())
        ev_fold_consumed.append(ctx.create_event())
    var ev_lm_ready = List[DeviceEvent]()
    var ev_lm_consumed = List[DeviceEvent]()
    for _ in range(2):
        ev_lm_ready.append(ctx.create_event())
        ev_lm_consumed.append(ctx.create_event())

    var pin_shards = ShardSet(pin_dir)
    var mod_shards = ShardSet(model_dir)
    var v2_shards = ShardSet(pin_v2_path)
    var names: List[String] = ["self_attn.qkv_proj", "self_attn.o_proj", "mlp.gate_up_proj", "mlp.down_proj"]

    var load_t0 = perf_counter_ns()
    var k_tr = ctx.compile_function[transpose_plug[ImmUntrackedOrigin, MutUntrackedOrigin]]()
    var k_trs = ctx.compile_function[transpose_scales[ImmUntrackedOrigin, MutUntrackedOrigin]]()

    # Bounded pinned staging buffers (used when memlock_mode falls back to staged)
    var fold_stage_hb = ctx.enqueue_create_host_buffer[DType.uint8](STAGED_COPY_CHUNK_BYTES if split.regime == 2 else 1)
    var lm_stage_hb = ctx.enqueue_create_host_buffer[DType.uint8](STAGED_COPY_CHUNK_BYTES if split.regime == 2 else 1)

    # Embeddings & lm_head
    var emb_bytes = cfg.vocab_size * cfg.h_dim * 2
    var emb_res_dev = ctx.enqueue_create_buffer[DType.uint8](emb_bytes if split.regime == 1 else 16)
    var lm_res_dev = ctx.enqueue_create_buffer[DType.uint8](emb_bytes if (split.regime == 1 and not cfg.tied_emb) else 16)
    var emb_host_blob = HostBlob(ctx, emb_bytes if split.regime == 2 else 16, prefer_pinned, force_pinned)
    var lm_host_blob = HostBlob(ctx, emb_bytes if (split.regime == 2 and not cfg.tied_emb) else 16, prefer_pinned and emb_host_blob.is_pinned, force_pinned)

    if split.regime == 1:
        var emb_tmp = HostBlob(ctx, emb_bytes, True, False)
        mod_shards.read_tensor_into_ptr("model.embed_tokens.weight", emb_bytes, "BF16", emb_tmp.mut_ptr())
        dma_h2d_blob(ctx, emb_res_dev, emb_tmp, 0, emb_bytes, fold_stage_hb, STAGED_COPY_CHUNK_BYTES)
        ctx.synchronize()
        if not cfg.tied_emb:
            mod_shards.read_tensor_into_ptr("lm_head.weight", emb_bytes, "BF16", emb_tmp.mut_ptr())
            dma_h2d_blob(ctx, lm_res_dev, emb_tmp, 0, emb_bytes, fold_stage_hb, STAGED_COPY_CHUNK_BYTES)
            ctx.synchronize()
    else:
        mod_shards.read_tensor_into_ptr("model.embed_tokens.weight", emb_bytes, "BF16", emb_host_blob.mut_ptr())
        if not cfg.tied_emb:
            mod_shards.read_tensor_into_ptr("lm_head.weight", emb_bytes, "BF16", lm_host_blob.mut_ptr())

    var fnorm_u8 = ctx.enqueue_create_buffer[DType.uint8](cfg.h_dim * 2)
    var fnorm_tmp = ctx.enqueue_create_host_buffer[DType.uint8](cfg.h_dim * 2)
    mod_shards.read_tensor_into_ptr("model.norm.weight", cfg.h_dim * 2, "BF16", fnorm_tmp.unsafe_ptr())
    ctx.enqueue_copy(dst_buf=fnorm_u8, src_buf=fnorm_tmp)
    ctx.synchronize()

    # Load layers:
    # - plugk_host[i_lin] always stays in host RAM (for Copy-Engine DMA + KSE fallback)
    # - In Regime 1: fold hole_k, scales_k, s_row, col_l2, norms live resident in VRAM
    # - In Regime 2: each layer is packed into contiguous layer_pack_host[lr] (hole_k + scales_k + s_row + col_l2 + norms)
    var plugk_host = List[HostBlob]()
    var all_plugs_pinned = prefer_pinned

    var res_hk_u8 = List[DeviceBuffer[DType.uint8]]()
    var res_sk_f = List[DeviceBuffer[DType.float32]]()
    var res_srow_u8 = List[DeviceBuffer[DType.uint8]]()
    var res_coll2_u8 = List[DeviceBuffer[DType.uint8]]()
    var res_in_norm = List[DeviceBuffer[DType.uint8]]()
    var res_post_norm = List[DeviceBuffer[DType.uint8]]()

    var layer_pack_host = List[HostBlob]()
    var all_fold_pinned = prefer_pinned

    # Temporary load scratch for K-major transpose (freed when loop finishes)
    var max_w_bytes = cfg.max_n_out * cfg.h_dim // 2
    if cfg.inter_dim * cfg.h_dim // 2 > max_w_bytes:
        max_w_bytes = cfg.inter_dim * cfg.h_dim // 2
    var max_s_elems = (cfg.max_n_out * cfg.h_dim) // 64
    if (cfg.inter_dim * cfg.h_dim) // 64 > max_s_elems:
        max_s_elems = (cfg.inter_dim * cfg.h_dim) // 64
    var tr_src_h = ctx.enqueue_create_host_buffer[DType.uint8](max_w_bytes)
    var tr_src_d = ctx.enqueue_create_buffer[DType.uint8](max_w_bytes)
    var tr_dst_d = ctx.enqueue_create_buffer[DType.uint8](max_w_bytes)
    var tr_dst_h = ctx.enqueue_create_host_buffer[DType.uint8](max_w_bytes if split.regime == 2 else 16)
    var tr_s_src_h = ctx.enqueue_create_host_buffer[DType.uint8](max_s_elems * 4)
    var tr_s_src_d = ctx.enqueue_create_buffer[DType.uint8](max_s_elems * 4)
    var tr_s_dst_d = ctx.enqueue_create_buffer[DType.float32](max_s_elems)
    var tr_s_dst_h = ctx.enqueue_create_host_buffer[DType.uint8]((max_s_elems * 4) if split.regime == 2 else 16)

    for l in range(cfg.n_layers):
        var in_nm = "model.layers." + String(l) + ".input_layernorm.weight"
        var post_nm = "model.layers." + String(l) + ".post_attention_layernorm.weight"
        if split.regime == 1:
            var in_b = ctx.enqueue_create_buffer[DType.uint8](cfg.h_dim * 2)
            var post_b = ctx.enqueue_create_buffer[DType.uint8](cfg.h_dim * 2)
            mod_shards.read_tensor_into_ptr(in_nm, cfg.h_dim * 2, "BF16", tr_src_h.unsafe_ptr())
            ctx.enqueue_copy(dst_buf=in_b.create_sub_buffer[DType.uint8](0, cfg.h_dim * 2), src_buf=tr_src_h.create_sub_buffer[DType.uint8](0, cfg.h_dim * 2))
            ctx.synchronize()
            mod_shards.read_tensor_into_ptr(post_nm, cfg.h_dim * 2, "BF16", tr_src_h.unsafe_ptr())
            ctx.enqueue_copy(dst_buf=post_b.create_sub_buffer[DType.uint8](0, cfg.h_dim * 2), src_buf=tr_src_h.create_sub_buffer[DType.uint8](0, cfg.h_dim * 2))
            ctx.synchronize()
            res_in_norm.append(in_b^)
            res_post_norm.append(post_b^)
        else:
            var lblob = HostBlob(ctx, layout.total_bytes, prefer_pinned and all_fold_pinned, force_pinned)
            if not lblob.is_pinned:
                all_fold_pinned = False
            mod_shards.read_tensor_into_ptr(in_nm, cfg.h_dim * 2, "BF16", lblob.mut_ptr().unsafe_offset(layout.off_in_norm))
            mod_shards.read_tensor_into_ptr(post_nm, cfg.h_dim * 2, "BF16", lblob.mut_ptr().unsafe_offset(layout.off_post_norm))
            layer_pack_host.append(lblob^)

        for j in range(4):
            var nm = "model.layers." + String(l) + "." + names[j] + ".weight"
            var nbytes = cfg.nout[j] * cfg.kin[j] // 2
            var s_elems = cfg.nout[j] * cfg.kin[j] // 64
            var s_bytes = s_elems * 4

            pin_shards.read_tensor_into_ptr(nm, nbytes, "U8", tr_src_h.unsafe_ptr())
            pin_shards.read_tensor_into_ptr(nm + ".absmax", s_bytes, "F32", tr_s_src_h.unsafe_ptr())
            ctx.enqueue_copy(dst_buf=tr_src_d.create_sub_buffer[DType.uint8](0, nbytes), src_buf=tr_src_h.create_sub_buffer[DType.uint8](0, nbytes))
            ctx.enqueue_copy(dst_buf=tr_s_src_d.create_sub_buffer[DType.uint8](0, s_bytes), src_buf=tr_s_src_h.create_sub_buffer[DType.uint8](0, s_bytes))
            ctx.synchronize()

            var rm_sv = DeviceBuffer[DType.float32](ctx, tr_s_src_d.unsafe_ptr().unsafe_bitcast[Float32](), s_elems, owning=False)
            ctx.enqueue_function(k_tr, tr_src_d, tr_dst_d, Int32(cfg.nout[j]), Int32(cfg.kin[j]), grid_dim=ceildiv(cfg.kin[j] * (cfg.nout[j] // 2), 256), block_dim=256)
            ctx.enqueue_function(k_trs, rm_sv, tr_s_dst_d, Int32(cfg.nout[j]), Int32(cfg.kin[j]), grid_dim=ceildiv(s_elems, 256), block_dim=256)

            if split.regime == 1:
                var hb0 = ctx.enqueue_create_buffer[DType.uint8](nbytes)
                var sb0 = ctx.enqueue_create_buffer[DType.float32](s_elems)
                ctx.enqueue_copy(dst_buf=hb0, src_buf=tr_dst_d.create_sub_buffer[DType.uint8](0, nbytes))
                ctx.enqueue_copy(dst_buf=sb0, src_buf=tr_s_dst_d.create_sub_buffer[DType.float32](0, s_elems))
                var sr_d = ctx.enqueue_create_buffer[DType.uint8](cfg.nout[j] * 4)
                var cl_d = ctx.enqueue_create_buffer[DType.uint8](cfg.kin[j] * 4)
                v2_shards.read_tensor_into_ptr(nm + ".ri006_s_row", cfg.nout[j] * 4, "F32", tr_src_h.unsafe_ptr())
                ctx.enqueue_copy(dst_buf=sr_d, src_buf=tr_src_h.create_sub_buffer[DType.uint8](0, cfg.nout[j] * 4))
                v2_shards.read_tensor_into_ptr(nm + ".ri006_col_l2", cfg.kin[j] * 4, "F32", tr_s_src_h.unsafe_ptr())
                ctx.enqueue_copy(dst_buf=cl_d, src_buf=tr_s_src_h.create_sub_buffer[DType.uint8](0, cfg.kin[j] * 4))
                ctx.synchronize()
                res_hk_u8.append(hb0^)
                res_sk_f.append(sb0^)
                res_srow_u8.append(sr_d^)
                res_coll2_u8.append(cl_d^)
            else:
                ctx.enqueue_copy(dst_buf=tr_dst_h.create_sub_buffer[DType.uint8](0, nbytes), src_buf=tr_dst_d.create_sub_buffer[DType.uint8](0, nbytes))
                var tr_s_dst_u8 = DeviceBuffer[DType.uint8](ctx, tr_s_dst_d.unsafe_ptr().unsafe_bitcast[UInt8](), s_bytes, owning=False)
                ctx.enqueue_copy(dst_buf=tr_s_dst_h.create_sub_buffer[DType.uint8](0, s_bytes), src_buf=tr_s_dst_u8)
                ctx.synchronize()
                copy_u64_aligned(layer_pack_host[l].mut_ptr().unsafe_offset(layout.off_hole[j]), tr_dst_h.unsafe_ptr(), nbytes)
                copy_u64_aligned(layer_pack_host[l].mut_ptr().unsafe_offset(layout.off_scales[j]), tr_s_dst_h.unsafe_ptr(), s_bytes)
                v2_shards.read_tensor_into_ptr(nm + ".ri006_s_row", cfg.nout[j] * 4, "F32", layer_pack_host[l].mut_ptr().unsafe_offset(layout.off_srow[j]))
                v2_shards.read_tensor_into_ptr(nm + ".ri006_col_l2", cfg.kin[j] * 4, "F32", layer_pack_host[l].mut_ptr().unsafe_offset(layout.off_coll2[j]))

            var pblob = HostBlob(ctx, nbytes, prefer_pinned and all_plugs_pinned, force_pinned)
            if not pblob.is_pinned:
                all_plugs_pinned = False
            v2_shards.read_tensor_into_ptr(nm + ".ri006_kmajor", nbytes, "U8", pblob.mut_ptr())
            plugk_host.append(pblob^)

    # Release transient load scratch before runtime allocations
    _ = tr_src_h.unsafe_ptr()
    _ = tr_src_d.unsafe_ptr()
    _ = tr_dst_d.unsafe_ptr()
    _ = tr_dst_h.unsafe_ptr()
    _ = tr_s_src_h.unsafe_ptr()
    _ = tr_s_src_d.unsafe_ptr()
    _ = tr_s_dst_d.unsafe_ptr()
    _ = tr_s_dst_h.unsafe_ptr()

    var memlock_mode = String("cuda_hostbuffer_pinned")
    if not all_plugs_pinned or (split.regime == 2 and (not all_fold_pinned or not emb_host_blob.is_pinned or (not cfg.tied_emb and not lm_host_blob.is_pinned))):
        memlock_mode = "bounded_pinned_staging_160MiB"

    print(
        "GLINT Wave-2 loaded arch", cfg.arch_name,
        "regime", split.regime,
        "in", Float64(perf_counter_ns() - load_t0) / 1e9, "s | pool_MiB", arena.pool_total_mib,
        "| attrib_MiB", attrib_vram_mib, "| vram_cap_MiB", split.vram_cap_mib,
        "| rlimit_memlock_KiB", ("unlimited" if rlimit_unlim else String(rlimit_kib)),
        "| memlock_mode", memlock_mode,
    )

    # Views for Regime 1 resident weights vs Regime 2 ring buffers
    var emb_res = DeviceBuffer[DType.bfloat16](ctx, emb_res_dev.unsafe_ptr().unsafe_bitcast[BFloat16](), cfg.vocab_size * cfg.h_dim if split.regime == 1 else 1, owning=False)
    var lm_res = DeviceBuffer[DType.bfloat16](
        ctx,
        (emb_res_dev.unsafe_ptr() if cfg.tied_emb else lm_res_dev.unsafe_ptr()).unsafe_bitcast[BFloat16](),
        cfg.vocab_size * cfg.h_dim if split.regime == 1 else 1,
        owning=False,
    )
    var fnorm = DeviceBuffer[DType.bfloat16](ctx, fnorm_u8.unsafe_ptr().unsafe_bitcast[BFloat16](), cfg.h_dim, owning=False)

    var res_innorm_v = List[DeviceBuffer[DType.bfloat16]]()
    var res_postnorm_v = List[DeviceBuffer[DType.bfloat16]]()
    var res_hk32 = List[DeviceBuffer[DType.uint32]]()
    var res_sk_v = List[DeviceBuffer[DType.float32]]()
    var res_srow_v = List[DeviceBuffer[DType.float32]]()
    var res_coll2_v = List[DeviceBuffer[DType.float32]]()
    if split.regime == 1:
        for l in range(cfg.n_layers):
            res_innorm_v.append(DeviceBuffer[DType.bfloat16](ctx, res_in_norm[l].unsafe_ptr().unsafe_bitcast[BFloat16](), cfg.h_dim, owning=False))
            res_postnorm_v.append(DeviceBuffer[DType.bfloat16](ctx, res_post_norm[l].unsafe_ptr().unsafe_bitcast[BFloat16](), cfg.h_dim, owning=False))
            for j in range(4):
                var i = l * 4 + j
                var nb = cfg.nout[j] * cfg.kin[j] // 2
                res_hk32.append(DeviceBuffer[DType.uint32](ctx, res_hk_u8[i].unsafe_ptr().unsafe_bitcast[UInt32](), nb // 4, owning=False))
                res_sk_v.append(DeviceBuffer[DType.float32](ctx, res_sk_f[i].unsafe_ptr(), cfg.nout[j] * cfg.kin[j] // 64, owning=False))
                res_srow_v.append(DeviceBuffer[DType.float32](ctx, res_srow_u8[i].unsafe_ptr().unsafe_bitcast[Float32](), cfg.nout[j], owning=False))
                res_coll2_v.append(DeviceBuffer[DType.float32](ctx, res_coll2_u8[i].unsafe_ptr().unsafe_bitcast[Float32](), cfg.kin[j], owning=False))

    var fold_ring_dev = List[DeviceBuffer[DType.uint8]]()
    var fold_ring_views = List[RingLayerSlot]()
    var v_chunk_cap = split.v_chunk if split.v_chunk < cfg.vocab_size else cfg.vocab_size
    var lm_chunk_dev = List[DeviceBuffer[DType.uint8]]()
    var lm_chunk_bf16 = List[DeviceBuffer[DType.bfloat16]]()
    if split.regime == 2:
        for _ in range(split.fold_ring_slots):
            var rb = ctx.enqueue_create_buffer[DType.uint8](layout.total_bytes)
            fold_ring_views.append(RingLayerSlot(ctx, rb, cfg, layout))
            fold_ring_dev.append(rb^)
        for _ in range(2):
            var lb = ctx.enqueue_create_buffer[DType.uint8](v_chunk_cap * cfg.h_dim * 2)
            lm_chunk_bf16.append(DeviceBuffer[DType.bfloat16](ctx, lb.unsafe_ptr().unsafe_bitcast[BFloat16](), v_chunk_cap * cfg.h_dim, owning=False))
            lm_chunk_dev.append(lb^)

    var x_emb_host = ctx.enqueue_create_host_buffer[DType.bfloat16](MAX_K * cfg.h_dim)
    var x_emb_dev = ctx.enqueue_create_buffer[DType.bfloat16](MAX_K * cfg.h_dim)

    var dma_stage_host = ctx.enqueue_create_host_buffer[DType.uint8](DMA_SLAB_BYTES)
    var dma_stage_dev = ctx.enqueue_create_buffer[DType.uint8](DMA_SLAB_BYTES)
    var max_plug_bytes = 0
    for j in range(4):
        var nb_j = cfg.nout[j] * cfg.kin[j] // 2
        if nb_j > max_plug_bytes:
            max_plug_bytes = nb_j
    var kse_stage_bytes = max_plug_bytes if not all_plugs_pinned else 16
    var kse_stage_hb = ctx.enqueue_create_host_buffer[DType.uint8](kse_stage_bytes)
    var kse_stage_dev = ctx.enqueue_create_buffer[DType.uint8](kse_stage_bytes)
    var plug_host_u8_v = List[DeviceBuffer[DType.uint8]]()
    for i in range(cfg.n_layers * 4):
        var jj = i & 3
        var nb = cfg.nout[jj] * cfg.kin[jj] // 2
        if plugk_host[i].is_pinned:
            plug_host_u8_v.append(DeviceBuffer[DType.uint8](ctx, plugk_host[i].mut_ptr(), nb, owning=False))
        else:
            plug_host_u8_v.append(DeviceBuffer[DType.uint8](ctx, kse_stage_dev.unsafe_ptr(), kse_stage_bytes, owning=False))

    # Build parent16 & t0b
    var parent_h = ctx.enqueue_create_host_buffer[DType.float32](16)
    parent_h[0] = Float32(-1.0)
    parent_h[1] = Float32(-0.6961928009986877)
    parent_h[2] = Float32(-0.5250730514526367)
    parent_h[3] = Float32(-0.39491748809814453)
    parent_h[4] = Float32(-0.28444138169288635)
    parent_h[5] = Float32(-0.18477343022823334)
    parent_h[6] = Float32(-0.09105003625154495)
    parent_h[7] = Float32(0.0)
    parent_h[8] = Float32(0.07958029955625534)
    parent_h[9] = Float32(0.16093020141124725)
    parent_h[10] = Float32(0.24611230194568634)
    parent_h[11] = Float32(0.33791524171829224)
    parent_h[12] = Float32(0.44070982933044434)
    parent_h[13] = Float32(0.5626170039176941)
    parent_h[14] = Float32(0.7229568362236023)
    parent_h[15] = Float32(1.0)
    var parent_b = ctx.enqueue_create_buffer[DType.float32](16)
    ctx.enqueue_copy(dst_buf=parent_b, src_buf=parent_h)
    var t0_h = ctx.enqueue_create_host_buffer[DType.float32](256)
    for i in range(256):
        t0_h[i] = parent_h[i // 16]
    var t0b = ctx.enqueue_create_buffer[DType.float32](256)
    ctx.enqueue_copy(dst_buf=t0b, src_buf=t0_h)

    var half_rot = cfg.rot_dim // 2
    var cth = ctx.enqueue_create_host_buffer[DType.float32](split.ctx_len * half_rot)
    var sth = ctx.enqueue_create_host_buffer[DType.float32](split.ctx_len * half_rot)
    for pos in range(split.ctx_len):
        for i in range(half_rot):
            var inv64 = Float64(1) / pow(cfg.rope_theta, (Float64(2) * Float64(i)) / Float64(cfg.rot_dim))
            var a64 = Float64(pos) * inv64
            cth[pos * half_rot + i] = bf16r(Float32(cos(a64)) * cfg.rope_scale)
            sth[pos * half_rot + i] = bf16r(Float32(sin(a64)) * cfg.rope_scale)
    var ct = ctx.enqueue_create_buffer[DType.float32](split.ctx_len * half_rot)
    var st = ctx.enqueue_create_buffer[DType.float32](split.ctx_len * half_rot)
    ctx.enqueue_copy(dst_buf=ct, src_buf=cth)
    ctx.enqueue_copy(dst_buf=st, src_buf=sth)

    # Parameterized 3-Bucket 8-Way Set-Associative CacheArena + PackedSlotCtrl + W=8 Bitset + Copy-Engine DMA Slab
    var arena_small_u8 = ctx.enqueue_create_buffer[DType.uint8](arena.small_total_bytes)
    var arena_med_u8 = ctx.enqueue_create_buffer[DType.uint8](arena.med_total_bytes)
    var arena_large_u8 = ctx.enqueue_create_buffer[DType.uint8](arena.large_total_bytes)
    var arena_small_u32 = DeviceBuffer[DType.uint32](ctx, arena_small_u8.unsafe_ptr().unsafe_bitcast[UInt32](), arena.small_total_bytes // 4, owning=False)
    var arena_med_u32 = DeviceBuffer[DType.uint32](ctx, arena_med_u8.unsafe_ptr().unsafe_bitcast[UInt32](), arena.med_total_bytes // 4, owning=False)
    var arena_large_u32 = DeviceBuffer[DType.uint32](ctx, arena_large_u8.unsafe_ptr().unsafe_bitcast[UInt32](), arena.large_total_bytes // 4, owning=False)
    var bucket_u8_by_cls: List[DeviceBuffer[DType.uint8]] = [
        DeviceBuffer[DType.uint8](ctx, arena_med_u8.unsafe_ptr(), arena.med_total_bytes, owning=False),
        DeviceBuffer[DType.uint8](ctx, arena_small_u8.unsafe_ptr(), arena.small_total_bytes, owning=False),
        DeviceBuffer[DType.uint8](ctx, arena_large_u8.unsafe_ptr(), arena.large_total_bytes, owning=False),
        DeviceBuffer[DType.uint8](ctx, arena_small_u8.unsafe_ptr(), arena.small_total_bytes, owning=False),
    ]

    var slot_ctrl_dev = ctx.enqueue_create_buffer[DType.uint64](arena.total_arena_slots)
    var w8_bitset_dev = ctx.enqueue_create_buffer[DType.uint64](arena.bitset_total_words)
    var dma_stage_u32 = DeviceBuffer[DType.uint32](ctx, dma_stage_dev.unsafe_ptr().unsafe_bitcast[UInt32](), DMA_SLAB_BYTES // 4, owning=False)
    var dma_desc_host = ctx.enqueue_create_host_buffer[DType.int32](DMA_MAX_DESCS * 4)
    var dma_desc_dev = ctx.enqueue_create_buffer[DType.int32](DMA_MAX_DESCS * 4)

    var d0_cap = 512
    var d0_miss_host = ctx.enqueue_create_host_buffer[DType.int32](cfg.n_layers * 4 * d0_cap)
    var d0_cnt_host = ctx.enqueue_create_host_buffer[DType.int32](cfg.n_layers * 4)
    var d0_miss_dev = DeviceBuffer[DType.int32](ctx, d0_miss_host.unsafe_ptr(), cfg.n_layers * 4 * d0_cap, owning=False)
    var d0_cnt_dev = DeviceBuffer[DType.int32](ctx, d0_cnt_host.unsafe_ptr(), cfg.n_layers * 4, owning=False)

    var miss_list_host = ctx.enqueue_create_host_buffer[DType.int32](2 * cfg.max_k_in)
    var miss_list_dev = ctx.enqueue_create_buffer[DType.int32](2 * cfg.max_k_in)
    var miss_cnt_host = ctx.enqueue_create_host_buffer[DType.int32](4)
    var miss_cnt_dev = ctx.enqueue_create_buffer[DType.int32](4)
    var sel_ch_host = ctx.enqueue_create_host_buffer[DType.int32](MAX_K * cfg.max_k_in)
    var sel_slot_host = ctx.enqueue_create_host_buffer[DType.int32](MAX_K * cfg.max_k_in)
    var sel_cnt_host = ctx.enqueue_create_host_buffer[DType.int32](MAX_K)

    var sel_ch_dev = ctx.enqueue_create_buffer[DType.int32](MAX_K * cfg.max_k_in)
    var sel_slot_dev = ctx.enqueue_create_buffer[DType.int32](MAX_K * cfg.max_k_in)
    var sel_cnt_dev = ctx.enqueue_create_buffer[DType.int32](MAX_K)
    var union_flags_dev = ctx.enqueue_create_buffer[DType.int32](cfg.n_layers * 4 * cfg.max_k_in)
    var n_lins_total = cfg.n_layers * 4
    var pin_conflicts_host = ctx.enqueue_create_host_buffer[DType.int32](4)
    var pin_conflicts_dev = DeviceBuffer[DType.int32](ctx, pin_conflicts_host.unsafe_ptr(), 4, owning=False)
    var cta_sel_stats_len = n_lins_total * MAX_K * 8
    var cta_patch_stats_len = n_lins_total * MAX_K * 4
    var gemv_clocks_len = n_lins_total * MAX_K
    var cta_sel_stats_host = ctx.enqueue_create_host_buffer[DType.int64](cta_sel_stats_len)
    var cta_sel_stats_dev = DeviceBuffer[DType.int64](ctx, cta_sel_stats_host.unsafe_ptr(), cta_sel_stats_len, owning=False)
    var cta_sel_stats_u64_dev = DeviceBuffer[DType.uint64](ctx, cta_sel_stats_host.unsafe_ptr().unsafe_bitcast[UInt64](), cta_sel_stats_len, owning=False)
    var cta_patch_stats_host = ctx.enqueue_create_host_buffer[DType.int64](cta_patch_stats_len)
    var cta_patch_stats_dev = DeviceBuffer[DType.int64](ctx, cta_patch_stats_host.unsafe_ptr(), cta_patch_stats_len, owning=False)
    var cta_patch_stats_u64_dev = DeviceBuffer[DType.uint64](ctx, cta_patch_stats_host.unsafe_ptr().unsafe_bitcast[UInt64](), cta_patch_stats_len, owning=False)
    var gemv_clocks_host = ctx.enqueue_create_host_buffer[DType.uint64](gemv_clocks_len)
    var gemv_clocks_dev = DeviceBuffer[DType.uint64](ctx, gemv_clocks_host.unsafe_ptr(), gemv_clocks_len, owning=False)
    var m4_wire_host = ctx.enqueue_create_host_buffer[DType.uint64](8)
    var m4_wire_dev = DeviceBuffer[DType.uint8](ctx, m4_wire_host.unsafe_ptr().unsafe_bitcast[UInt8](), 64, owning=False)

    var nsel_cols_host = ctx.enqueue_create_host_buffer[DType.int32](cfg.n_layers * 4 * MAX_K)
    var w8pref_cols_host = ctx.enqueue_create_host_buffer[DType.int32](MAX_K)
    var nsel_cols_dev = DeviceBuffer[DType.int32](ctx, nsel_cols_host.unsafe_ptr(), cfg.n_layers * 4 * MAX_K, owning=False)
    var w8pref_cols_dev = DeviceBuffer[DType.int32](ctx, w8pref_cols_host.unsafe_ptr(), MAX_K, owning=False)

    var tok_host = ctx.enqueue_create_host_buffer[DType.int32](MAX_K)
    var tgt_host = ctx.enqueue_create_host_buffer[DType.int32](MAX_K)
    var v_loss_host = ctx.enqueue_create_host_buffer[DType.float32](MAX_K)
    var v_top1_host = ctx.enqueue_create_host_buffer[DType.int32](MAX_K)
    var v_mrg_host = ctx.enqueue_create_host_buffer[DType.float32](MAX_K)
    var draft_out_host = ctx.enqueue_create_host_buffer[DType.int32](4)

    var tok_dev = DeviceBuffer[DType.int32](ctx, tok_host.unsafe_ptr(), MAX_K, owning=False)
    var tgt_dev = DeviceBuffer[DType.int32](ctx, tgt_host.unsafe_ptr(), MAX_K, owning=False)
    var v_loss_dev = DeviceBuffer[DType.float32](ctx, v_loss_host.unsafe_ptr(), MAX_K, owning=False)
    var v_top1_dev = DeviceBuffer[DType.int32](ctx, v_top1_host.unsafe_ptr(), MAX_K, owning=False)
    var v_mrg_dev = DeviceBuffer[DType.float32](ctx, v_mrg_host.unsafe_ptr(), MAX_K, owning=False)
    var draft_out_dev = DeviceBuffer[DType.int32](ctx, draft_out_host.unsafe_ptr(), 4, owning=False)

    var x = ctx.enqueue_create_buffer[DType.float32](MAX_K * cfg.h_dim)
    var hbf = ctx.enqueue_create_buffer[DType.bfloat16](MAX_K * cfg.h_dim)
    var qkv = ctx.enqueue_create_buffer[DType.float32](MAX_K * cfg.qkv_dim)
    var rp = ctx.enqueue_create_buffer[DType.float32](MAX_K * cfg.qkv_dim)
    var attn = ctx.enqueue_create_buffer[DType.float32](MAX_K * cfg.h_dim)
    var attnb = ctx.enqueue_create_buffer[DType.bfloat16](MAX_K * cfg.h_dim)
    var att_pm = ctx.enqueue_create_buffer[DType.float32](MAX_K * cfg.nq * NCH)
    var att_pd = ctx.enqueue_create_buffer[DType.float32](MAX_K * cfg.nq * NCH)
    var att_pa = ctx.enqueue_create_buffer[DType.float32](MAX_K * cfg.nq * NCH * cfg.hd)
    var proj = ctx.enqueue_create_buffer[DType.float32](MAX_K * cfg.h_dim)
    var gu = ctx.enqueue_create_buffer[DType.float32](MAX_K * 2 * cfg.inter_dim)
    var act = ctx.enqueue_create_buffer[DType.float32](MAX_K * cfg.inter_dim)
    var actb = ctx.enqueue_create_buffer[DType.bfloat16](MAX_K * cfg.inter_dim)
    var down = ctx.enqueue_create_buffer[DType.float32](MAX_K * cfg.h_dim)
    var lg = ctx.enqueue_create_buffer[DType.float32](MAX_K * cfg.vocab_size)
    var part_g = ctx.enqueue_create_buffer[DType.float32](MAX_K * cfg.max_part_g_per_col)
    var part_buf = ctx.enqueue_create_buffer[DType.float32](MAX_K * KS * cfg.max_n_out)

    # Float32 KV cache
    var kv_stride_l = split.ctx_len * cfg.nkv * cfg.hd
    var kvk = ctx.enqueue_create_buffer[DType.float32](cfg.n_layers * kv_stride_l)
    var kvv = ctx.enqueue_create_buffer[DType.float32](cfg.n_layers * kv_stride_l)
    var kv_k = List[DeviceBuffer[DType.float32]]()
    var kv_v = List[DeviceBuffer[DType.float32]]()
    for l in range(cfg.n_layers):
        kv_k.append(DeviceBuffer[DType.float32](ctx, kvk.unsafe_ptr().unsafe_offset(l * kv_stride_l), kv_stride_l, owning=False))
        kv_v.append(DeviceBuffer[DType.float32](ctx, kvv.unsafe_ptr().unsafe_offset(l * kv_stride_l), kv_stride_l, owning=False))

    var ref_stride_l = ref_ctx_len * cfg.nkv * cfg.hd
    var ref_kvk = ctx.enqueue_create_buffer[DType.float32](cfg.n_layers * ref_stride_l)
    var ref_kvv = ctx.enqueue_create_buffer[DType.float32](cfg.n_layers * ref_stride_l)
    var ref_kv_k = List[DeviceBuffer[DType.float32]]()
    var ref_kv_v = List[DeviceBuffer[DType.float32]]()
    for l in range(cfg.n_layers):
        ref_kv_k.append(DeviceBuffer[DType.float32](ctx, ref_kvk.unsafe_ptr().unsafe_offset(l * ref_stride_l), ref_stride_l, owning=False))
        ref_kv_v.append(DeviceBuffer[DType.float32](ctx, ref_kvv.unsafe_ptr().unsafe_offset(l * ref_stride_l), ref_stride_l, owning=False))
    var kv_rel_err_host = ctx.enqueue_create_host_buffer[DType.float32](gen_steps)
    var kv_rel_err_dev = DeviceBuffer[DType.float32](ctx, kv_rel_err_host.unsafe_ptr(), gen_steps, owning=False)

    var xin_c: List[DeviceBuffer[DType.bfloat16]] = [
        DeviceBuffer[DType.bfloat16](ctx, hbf.unsafe_ptr(), MAX_K * cfg.h_dim, owning=False),
        DeviceBuffer[DType.bfloat16](ctx, attnb.unsafe_ptr(), MAX_K * cfg.h_dim, owning=False),
        DeviceBuffer[DType.bfloat16](ctx, hbf.unsafe_ptr(), MAX_K * cfg.h_dim, owning=False),
        DeviceBuffer[DType.bfloat16](ctx, actb.unsafe_ptr(), MAX_K * cfg.inter_dim, owning=False),
    ]
    var yout_c: List[DeviceBuffer[DType.float32]] = [
        DeviceBuffer[DType.float32](ctx, qkv.unsafe_ptr(), MAX_K * cfg.qkv_dim, owning=False),
        DeviceBuffer[DType.float32](ctx, proj.unsafe_ptr(), MAX_K * cfg.h_dim, owning=False),
        DeviceBuffer[DType.float32](ctx, gu.unsafe_ptr(), MAX_K * 2 * cfg.inter_dim, owning=False),
        DeviceBuffer[DType.float32](ctx, down.unsafe_ptr(), MAX_K * cfg.h_dim, owning=False),
    ]

    var k_init_u64 = ctx.compile_function[init_u64_buf[MutUntrackedOrigin]]()
    var k_init_i32 = ctx.compile_function[init_i32_buf[MutUntrackedOrigin]]()
    var k_embed_m = ctx.compile_function[embed_gather_m[ImmUntrackedOrigin, ImmUntrackedOrigin, MutUntrackedOrigin]]()
    var k_bf16_f32 = ctx.compile_function[bf16_to_f32_m[ImmUntrackedOrigin, MutUntrackedOrigin]]()
    var k_norm_m = ctx.compile_function[rms_norm_block_m[ImmUntrackedOrigin, ImmUntrackedOrigin, MutUntrackedOrigin]]()
    var k_rope_m = ctx.compile_function[rope_m[ImmUntrackedOrigin, ImmUntrackedOrigin, ImmUntrackedOrigin, MutUntrackedOrigin]]()
    var k_kv_m = ctx.compile_function[kv_write_m[ImmUntrackedOrigin, MutUntrackedOrigin, MutUntrackedOrigin]]()
    var k_attp_m = ctx.compile_function[attention_split_partial_m[ImmUntrackedOrigin, ImmUntrackedOrigin, ImmUntrackedOrigin, MutUntrackedOrigin, MutUntrackedOrigin, MutUntrackedOrigin]]()
    var k_attc_m = ctx.compile_function[attention_split_combine_m[ImmUntrackedOrigin, ImmUntrackedOrigin, ImmUntrackedOrigin, MutUntrackedOrigin, MutUntrackedOrigin]]()
    var k_res_m = ctx.compile_function[residual_add_m[ImmUntrackedOrigin, MutUntrackedOrigin]]()
    var k_swi_m = ctx.compile_function[swiglu_m[ImmUntrackedOrigin, MutUntrackedOrigin, MutUntrackedOrigin]]()
    var k_gkm_m = ctx.compile_function[glint_gemv_km_m[ImmUntrackedOrigin, ImmUntrackedOrigin, ImmUntrackedOrigin, ImmUntrackedOrigin, MutUntrackedOrigin, MutUntrackedOrigin]]()
    var k_gkc_m = ctx.compile_function[gemv_km_combine_m[ImmUntrackedOrigin, MutUntrackedOrigin]]()
    var k_gkmu4 = ctx.compile_function[glint_gemv_km_u[4, ImmUntrackedOrigin, ImmUntrackedOrigin, ImmUntrackedOrigin, ImmUntrackedOrigin, MutUntrackedOrigin]]()
    var k_gkc1 = ctx.compile_function[gemv_km_combine[ImmUntrackedOrigin, MutUntrackedOrigin]]()
    var k_draft_end = ctx.compile_function[draft_argmax_margin[ImmUntrackedOrigin, MutUntrackedOrigin, MutUntrackedOrigin]]()
    var k_d0_miss = ctx.compile_function[record_draft0_misses_kernel[ImmUntrackedOrigin, ImmUntrackedOrigin, ImmUntrackedOrigin, MutUntrackedOrigin, MutUntrackedOrigin]]()
    var k_scatter_dma = ctx.compile_function[scatter_dma_slab_to_arena_kernel[ImmUntrackedOrigin, ImmUntrackedOrigin, MutUntrackedOrigin, MutUntrackedOrigin, MutUntrackedOrigin, MutUntrackedOrigin, MutUntrackedOrigin]]()
    var k_sel_pin = ctx.compile_function[select_resolve_and_pin_m[ImmUntrackedOrigin, ImmUntrackedOrigin, ImmUntrackedOrigin, ImmUntrackedOrigin, ImmUntrackedOrigin, MutUntrackedOrigin, MutUntrackedOrigin, MutUntrackedOrigin, MutUntrackedOrigin, MutUntrackedOrigin, MutUntrackedOrigin, MutUntrackedOrigin, MutUntrackedOrigin]]()
    var k_patch_slots = ctx.compile_function[resolve_patched_slots_kernel[ImmUntrackedOrigin, ImmUntrackedOrigin, MutUntrackedOrigin, MutUntrackedOrigin, MutUntrackedOrigin, MutUntrackedOrigin]]()
    var k_upd_w8 = ctx.compile_function[update_w8_bitset_m[ImmUntrackedOrigin, ImmUntrackedOrigin, MutUntrackedOrigin]]()
    var k_corr_hyb = ctx.compile_function[apply_corr_hybrid_m[ImmUntrackedOrigin, ImmUntrackedOrigin, ImmUntrackedOrigin, ImmUntrackedOrigin, ImmUntrackedOrigin, ImmUntrackedOrigin, ImmUntrackedOrigin, MutUntrackedOrigin, MutUntrackedOrigin]]()
    var k_comb_m = ctx.compile_function[combine_corr_m[ImmUntrackedOrigin, MutUntrackedOrigin]]()
    var k_kv_vel = ctx.compile_function[kv_velocity_reduce_kernel[ImmUntrackedOrigin, ImmUntrackedOrigin, ImmUntrackedOrigin, ImmUntrackedOrigin, MutUntrackedOrigin]]()
    var k_lg_m = ctx.compile_function[logits_warp_m[ImmUntrackedOrigin, ImmUntrackedOrigin, MutUntrackedOrigin]]()
    var k_ce_m = ctx.compile_function[ce_argmax_block_m[ImmUntrackedOrigin, ImmUntrackedOrigin, MutUntrackedOrigin, MutUntrackedOrigin]]()
    var k_mrg_m = ctx.compile_function[margin_block_m[ImmUntrackedOrigin, ImmUntrackedOrigin, MutUntrackedOrigin]]()
    var k_seal_m4 = ctx.compile_function[seal_m4_ledger_gpu_kernel[MutUntrackedOrigin]]()

    # Helper: reset CacheArena, bitset, union_flags
    def reset_arena() raises {
        imm ctx, imm k_init_u64, imm k_init_i32, imm slot_ctrl_dev, imm w8_bitset_dev,
        imm union_flags_dev, imm arena, imm cfg, imm pin_conflicts_host,
    }:
        ctx.enqueue_function(k_init_u64, slot_ctrl_dev, EMPTY_CTRL_WORD, Int32(arena.total_arena_slots), grid_dim=ceildiv(arena.total_arena_slots, 256), block_dim=256)
        ctx.enqueue_function(k_init_u64, w8_bitset_dev, UInt64(0), Int32(arena.bitset_total_words), grid_dim=ceildiv(arena.bitset_total_words, 256), block_dim=256)
        ctx.enqueue_function(k_init_i32, union_flags_dev, Int32(0), Int32(cfg.n_layers * 4 * cfg.max_k_in), grid_dim=ceildiv(cfg.n_layers * 4 * cfg.max_k_in, 256), block_dim=256)
        pin_conflicts_host[0] = 0
        ctx.synchronize()

    reset_arena()

    # Helper: enqueue Regime 2 fold slice prefetch onto fold_dma_ctx
    var fold_slot_used = List[Bool]()
    for _ in range(split.fold_ring_slots):
        fold_slot_used.append(False)
    var lm_buf_used = List[Bool]()
    for _ in range(2):
        lm_buf_used.append(False)

    def prefetch_fold_layer(lr_idx: Int, mut fold_h2d_acc: Int64) raises {
        imm split, mut fold_slot_used, imm fold_dma_ctx, imm ev_fold_consumed,
        imm fold_ring_dev, imm layer_pack_host, imm layout, imm fold_stage_hb, imm ev_fold_ready,
    }:
        var r_slots = split.fold_ring_slots
        var slot = lr_idx % r_slots
        if fold_slot_used[slot]:
            fold_dma_ctx.stream().enqueue_wait_for(ev_fold_consumed[slot])
        dma_h2d_blob(
            fold_dma_ctx,
            fold_ring_dev[slot],
            layer_pack_host[lr_idx],
            0,
            layout.total_bytes,
            fold_stage_hb,
            STAGED_COPY_CHUNK_BYTES,
        )
        fold_dma_ctx.stream().record_event(ev_fold_ready[slot])
        fold_slot_used[slot] = True
        fold_h2d_acc += Int64(layout.total_bytes)

    # Helper: host-gather embed_tokens in Regime 2 or device-gather in Regime 1
    def run_embed(m_cols: Int, tok_offset_in_host: Int) raises {
        imm split, imm ctx, imm ks, imm k_embed_m, imm k_bf16_f32, imm emb_res,
        imm tok_dev, imm tok_host, imm x, imm cfg, imm x_emb_host, imm x_emb_dev,
        imm emb_host_blob, imm ev_dma_done,
    }:
        if split.regime == 1:
            var tok_slice = DeviceBuffer[DType.int32](ctx, tok_dev.unsafe_ptr().unsafe_offset(tok_offset_in_host), m_cols, owning=False)
            ks.enqueue_function(k_embed_m, emb_res, tok_slice, x, Int32(cfg.h_dim), Int32(m_cols), grid_dim=ceildiv(m_cols * cfg.h_dim, 256), block_dim=256)
        else:
            var row_bytes_e = cfg.h_dim * 2
            var x_emb_u8_ptr = x_emb_host.unsafe_ptr().unsafe_bitcast[UInt8]()
            var emb_src_ptr = emb_host_blob.imm_ptr()
            for col in range(m_cols):
                var t_id = Int(tok_host[tok_offset_in_host + col])
                copy_u64_aligned(
                    x_emb_u8_ptr.unsafe_offset(col * row_bytes_e),
                    emb_src_ptr.unsafe_offset(t_id * row_bytes_e),
                    row_bytes_e,
                )
            var x_emb_sub_h = x_emb_host.create_sub_buffer[DType.bfloat16](0, m_cols * cfg.h_dim)
            var x_emb_sub_d = x_emb_dev.create_sub_buffer[DType.bfloat16](0, m_cols * cfg.h_dim)
            ks.synchronize()
            ctx.enqueue_copy(dst_buf=x_emb_sub_d, src_buf=x_emb_sub_h)
            ctx.stream().record_event(ev_dma_done)
            ks.enqueue_wait_for(ev_dma_done)
            ks.enqueue_function(k_bf16_f32, x_emb_dev, x, Int32(m_cols * cfg.h_dim), grid_dim=ceildiv(m_cols * cfg.h_dim, 256), block_dim=256)

    # Helper: compute logits (chunked double-buffered in Regime 2, resident in Regime 1)
    def run_logits(m_cols: Int, mut fold_h2d_acc: Int64) raises {
        imm split, imm cfg, imm v_chunk_cap, imm ctx, imm ks, imm k_lg_m, imm lm_res,
        imm hbf, imm lg, mut lm_buf_used, imm fold_dma_ctx, imm ev_lm_consumed,
        imm ev_lm_ready, imm lm_chunk_dev, imm lm_chunk_bf16, imm emb_host_blob,
        imm lm_host_blob, imm lm_stage_hb,
    }:
        var ntiles = ceildiv(m_cols, BCOL)
        if split.regime == 1:
            var v_off = 0
            while v_off < cfg.vocab_size:
                var v_len = v_chunk_cap if (v_off + v_chunk_cap <= cfg.vocab_size) else (cfg.vocab_size - v_off)
                var lm_view = DeviceBuffer[DType.bfloat16](ctx, lm_res.unsafe_ptr().unsafe_offset(v_off * cfg.h_dim), v_len * cfg.h_dim, owning=False)
                ks.enqueue_function(
                    k_lg_m, hbf, lm_view, lg,
                    Int32(cfg.h_dim), Int32(cfg.vocab_size), Int32(v_off), Int32(v_len), Int32(m_cols),
                    grid_dim=(ceildiv(v_len, 4), ntiles), block_dim=128,
                )
                v_off += v_len
        else:
            var n_vc = ceildiv(cfg.vocab_size, v_chunk_cap)
            def queue_vc(vc_idx: Int, mut fh_acc: Int64) raises {
                imm v_chunk_cap, imm cfg, mut lm_buf_used, imm fold_dma_ctx, imm ev_lm_consumed,
                imm ev_lm_ready, imm lm_chunk_dev, imm emb_host_blob,
                imm lm_host_blob, imm lm_stage_hb,
            }:
                var buf = vc_idx & 1
                var v_off = vc_idx * v_chunk_cap
                var v_len = v_chunk_cap if (v_off + v_chunk_cap <= cfg.vocab_size) else (cfg.vocab_size - v_off)
                var nbytes_c = v_len * cfg.h_dim * 2
                if lm_buf_used[buf]:
                    fold_dma_ctx.stream().enqueue_wait_for(ev_lm_consumed[buf])
                if cfg.tied_emb:
                    dma_h2d_blob(fold_dma_ctx, lm_chunk_dev[buf], emb_host_blob, v_off * cfg.h_dim * 2, nbytes_c, lm_stage_hb, STAGED_COPY_CHUNK_BYTES)
                else:
                    dma_h2d_blob(fold_dma_ctx, lm_chunk_dev[buf], lm_host_blob, v_off * cfg.h_dim * 2, nbytes_c, lm_stage_hb, STAGED_COPY_CHUNK_BYTES)
                fold_dma_ctx.stream().record_event(ev_lm_ready[buf])
                lm_buf_used[buf] = True
                fh_acc += Int64(nbytes_c)

            var pre_vc = 2 if n_vc >= 2 else n_vc
            for vc in range(pre_vc):
                queue_vc(vc, fold_h2d_acc)
            for vc in range(n_vc):
                var buf = vc & 1
                var v_off = vc * v_chunk_cap
                var v_len = v_chunk_cap if (v_off + v_chunk_cap <= cfg.vocab_size) else (cfg.vocab_size - v_off)
                ks.enqueue_wait_for(ev_lm_ready[buf])
                ks.enqueue_function(
                    k_lg_m, hbf, lm_chunk_bf16[buf], lg,
                    Int32(cfg.h_dim), Int32(cfg.vocab_size), Int32(v_off), Int32(v_len), Int32(m_cols),
                    grid_dim=(ceildiv(v_len, 4), ntiles), block_dim=128,
                )
                ks.record_event(ev_lm_consumed[buf])
                if vc + 2 < n_vc:
                    queue_vc(vc + 2, fold_h2d_acc)

    # Helper: batched pre-verify Copy-Engine DMA + slot patching for missing cycle-union channels of linear i_lin
    # Zero wall-clock perf_counter_ns() calls inside hot layer loop (GLINT-I1 / S97-S99); tracks exact DMA descriptors & 64B host cache lines.
    def batch_dma_and_patch(
        i_lin: Int, m_cols: Int, cyc_seq_base: UInt32, a_seq: UInt32, u_stamp: Int32,
        mut dma_bytes_acc: Int64, mut dma_descs_acc: Int, mut dma_lines64_acc: Int64,
    ) raises {
        imm cfg, imm arena, imm ctx, imm ks, imm miss_cnt_host, imm miss_cnt_dev,
        imm miss_list_host, imm miss_list_dev, imm plugk_host, imm dma_stage_host,
        imm dma_stage_dev, imm dma_stage_u32, imm dma_desc_host, imm dma_desc_dev,
        imm ev_dma_done, imm k_scatter_dma, imm slot_ctrl_dev, imm arena_small_u32,
        imm arena_med_u32, imm arena_large_u32, imm pin_conflicts_dev, imm k_patch_slots,
        imm sel_ch_dev, imm sel_cnt_dev, imm sel_slot_dev, imm union_flags_dev, imm cta_patch_stats_dev,
    }:
        var cls = i_lin & 3
        var rb = cfg.row_b[cls]
        var lines_per_row = Int64(ceildiv(rb, 64))
        var ns = arena.sets_large if cls == 2 else arena.sets_small_med
        var cb = arena.ctrl_base(i_lin)
        var bbase = arena.bucket_slot_base(i_lin)

        ks.synchronize()
        var mc_sub_h = miss_cnt_host.create_sub_buffer[DType.int32](0, 1)
        var mc_sub_d = miss_cnt_dev.create_sub_buffer[DType.int32](0, 1)
        ctx.enqueue_copy(dst_buf=mc_sub_h, src_buf=mc_sub_d)
        ctx.synchronize()
        var nm = Int(miss_cnt_host[0])
        if nm <= 0:
            return

        if nm > cfg.max_k_in:
            nm = cfg.max_k_in
        var ml_sub_h = miss_list_host.create_sub_buffer[DType.int32](0, nm * 2)
        var ml_sub_d = miss_list_dev.create_sub_buffer[DType.int32](0, nm * 2)
        ctx.enqueue_copy(dst_buf=ml_sub_h, src_buf=ml_sub_d)
        ctx.synchronize()

        var src_plug_ptr = plugk_host[i_lin].imm_ptr()
        var idx_m = 0
        while idx_m < nm:
            var slab_used = 0
            var desc_cnt = 0
            while idx_m < nm and slab_used + rb <= DMA_SLAB_BYTES and desc_cnt < DMA_MAX_DESCS:
                var ch_m = Int(miss_list_host[idx_m * 2 + 1])
                copy_u64_aligned(
                    dma_stage_host.unsafe_ptr().unsafe_offset(slab_used),
                    src_plug_ptr.unsafe_offset(ch_m * rb),
                    rb,
                )
                dma_desc_host[desc_cnt * 4 + 0] = Int32(i_lin)
                dma_desc_host[desc_cnt * 4 + 1] = Int32(ch_m)
                dma_desc_host[desc_cnt * 4 + 2] = Int32(slab_used)
                dma_desc_host[desc_cnt * 4 + 3] = Int32(rb)
                slab_used += rb
                desc_cnt += 1
                idx_m += 1
            if desc_cnt > 0:
                var sv = dma_stage_host.create_sub_buffer[DType.uint8](0, slab_used)
                var dv = dma_stage_dev.create_sub_buffer[DType.uint8](0, slab_used)
                var dsv = dma_desc_host.create_sub_buffer[DType.int32](0, desc_cnt * 4)
                var ddv = dma_desc_dev.create_sub_buffer[DType.int32](0, desc_cnt * 4)
                ctx.enqueue_copy(dst_buf=dv, src_buf=sv)
                ctx.enqueue_copy(dst_buf=ddv, src_buf=dsv)
                ctx.stream().record_event(ev_dma_done)
                ks.enqueue_wait_for(ev_dma_done)
                ks.enqueue_function(
                    k_scatter_dma, dma_desc_dev, dma_stage_u32, slot_ctrl_dev,
                    arena_small_u32, arena_med_u32, arena_large_u32, pin_conflicts_dev,
                    Int32(arena.sets_small_med), Int32(arena.sets_large),
                    cyc_seq_base - UInt32(1), a_seq,
                    grid_dim=desc_cnt, block_dim=128,
                )
                ks.synchronize()
                dma_bytes_acc += Int64(slab_used)
                dma_descs_acc += desc_cnt
                dma_lines64_acc += Int64(desc_cnt) * lines_per_row

        ks.enqueue_function(
            k_patch_slots, sel_ch_dev, sel_cnt_dev, slot_ctrl_dev, sel_slot_dev,
            union_flags_dev, cta_patch_stats_dev,
            Int32(cfg.max_k_in), Int32(rb), Int32(i_lin),
            Int32(ns), Int32(cb), Int32(bbase),
            a_seq, u_stamp,
            grid_dim=m_cols, block_dim=256,
        )

    # Helper: run one full forward pass of all n_layers (draft/prefill/verify/refkv)
    def run_all_layers(
        m_cols: Int,
        q_base: Int,
        is_draft: Bool,
        is_d0: Bool,
        record_kv: Bool,
        use_ref_kv: Bool,
        use_plug: Bool,
        bypass_cache: Int,
        cyc_seq_base: UInt32,
        u_stamp: Int32,
        mut fold_h2d_acc: Int64,
        mut plug_dma_acc: Int64,
        mut plug_dma_descs_acc: Int,
        mut plug_dma_lines64_acc: Int64,
    ) raises {
        imm split, imm cfg, imm arena, imm ctx, imm ks, imm ev_fold_ready, imm ev_fold_consumed,
        imm res_innorm_v, imm res_postnorm_v, imm fold_ring_views, imm ref_kv_k, imm ref_kv_v,
        imm kv_k, imm kv_v, imm res_hk32, imm res_sk_v, imm res_srow_v, imm res_coll2_v,
        imm k_norm_m, imm x, imm hbf, imm k_rope_m, imm qkv, imm ct, imm st, imm rp,
        imm k_kv_m, imm k_attp_m, imm att_pm, imm att_pd, imm att_pa, imm k_attc_m, imm attn, imm attnb,
        imm k_res_m, imm proj, imm k_swi_m, imm gu, imm act, imm actb, imm down,
        imm policy, imm k_floor_l, imm k_ref_l, imm k_d0_miss, imm xin_c, imm slot_ctrl_dev,
        imm d0_miss_dev, imm d0_cnt_dev, imm d0_cap, imm k_gkmu4, imm t0b, imm part_g, imm k_gkc1,
        imm yout_c, imm k_gkm_m, imm parent_b, imm k_gkc_m, imm nsel_cols_host,
        imm k_init_u64, imm k_init_i32, imm miss_cnt_dev, imm k_sel_pin, imm w8pref_cols_dev, imm w8_bitset_dev,
        imm sel_ch_dev, imm sel_slot_dev, imm sel_cnt_dev, imm union_flags_dev,
        imm cta_sel_stats_dev, imm cta_sel_stats_u64_dev, imm cta_sel_stats_len,
        imm cta_patch_stats_dev, imm cta_patch_stats_u64_dev, imm cta_patch_stats_len,
        imm gemv_clocks_dev, imm gemv_clocks_len,
        imm miss_list_dev, imm k_upd_w8, imm plugk_host, imm sel_cnt_host, imm sel_ch_host,
        imm sel_slot_host, imm kse_stage_hb, imm kse_stage_dev, imm kse_stage_bytes, imm k_corr_hyb,
        imm bucket_u8_by_cls, imm plug_host_u8_v, imm part_buf, imm k_comb_m,
        mut prefetch_fold_layer, imm batch_dma_and_patch,
    }:
        if not is_draft:
            ks.enqueue_function(k_init_u64, cta_sel_stats_u64_dev, UInt64(0), Int32(cta_sel_stats_len), grid_dim=ceildiv(cta_sel_stats_len, 256), block_dim=256)
            ks.enqueue_function(k_init_u64, cta_patch_stats_u64_dev, UInt64(0), Int32(cta_patch_stats_len), grid_dim=ceildiv(cta_patch_stats_len, 256), block_dim=256)
            ks.enqueue_function(k_init_u64, gemv_clocks_dev, UInt64(0), Int32(gemv_clocks_len), grid_dim=ceildiv(gemv_clocks_len, 256), block_dim=256)
        var ntiles = ceildiv(m_cols, BCOL)
        if split.regime == 2:
            var pre_r = split.fold_ring_slots if split.fold_ring_slots < cfg.n_layers else cfg.n_layers
            for r_i in range(pre_r):
                prefetch_fold_layer(r_i, fold_h2d_acc)

        for lr in range(cfg.n_layers):
            var slot = lr % split.fold_ring_slots
            if split.regime == 2:
                ks.enqueue_wait_for(ev_fold_ready[slot])

            var lr_innorm = res_innorm_v[lr] if split.regime == 1 else fold_ring_views[slot].in_norm
            var lr_postnorm = res_postnorm_v[lr] if split.regime == 1 else fold_ring_views[slot].post_norm
            var kv_k_lr = ref_kv_k[lr] if use_ref_kv else kv_k[lr]
            var kv_v_lr = ref_kv_v[lr] if use_ref_kv else kv_v[lr]

            for c in range(4):
                var i_lin = lr * 4 + c
                var n = cfg.nout[c]
                var kd = cfg.kin[c]
                var ksg = cfg.splits_c[c]
                var hk_v = res_hk32[i_lin] if split.regime == 1 else fold_ring_views[slot].hk32[c]
                var sk_bv = res_sk_v[i_lin] if split.regime == 1 else fold_ring_views[slot].sk_v[c]
                var sr_bv = res_srow_v[i_lin] if split.regime == 1 else fold_ring_views[slot].srow_v[c]
                var cl_bv = res_coll2_v[i_lin] if split.regime == 1 else fold_ring_views[slot].coll2_v[c]

                if c == 0:
                    ks.enqueue_function(k_norm_m, x, lr_innorm, hbf, Int32(cfg.h_dim), cfg.eps, grid_dim=m_cols, block_dim=256)
                elif c == 1:
                    ks.enqueue_function(
                        k_rope_m, qkv, ct, st, rp,
                        Int32(cfg.qkv_dim), Int32(cfg.nq), Int32(cfg.nkv), Int32(cfg.hd), Int32(cfg.rot_dim),
                        Int32(q_base), Int32(m_cols),
                        grid_dim=ceildiv(m_cols * cfg.qkv_dim, 256), block_dim=256,
                    )
                    if record_kv:
                        ks.enqueue_function(
                            k_kv_m, rp, kv_k_lr, kv_v_lr,
                            Int32(cfg.qkv_dim), Int32(cfg.nq), Int32(cfg.nkv), Int32(cfg.hd),
                            Int32(q_base), Int32(m_cols),
                            grid_dim=ceildiv(m_cols * cfg.nkv * cfg.hd, 256), block_dim=256,
                        )
                    ks.enqueue_function(
                        k_attp_m, rp, kv_k_lr, kv_v_lr, att_pm, att_pd, att_pa,
                        Int32(cfg.qkv_dim), Int32(cfg.nq), Int32(cfg.nkv), Int32(cfg.hd), Int32(cfg.gqa_group),
                        Int32(q_base),
                        grid_dim=(NCH, cfg.nq, m_cols), block_dim=128,
                    )
                    ks.enqueue_function(
                        k_attc_m, att_pm, att_pd, att_pa, attn, attnb,
                        Int32(cfg.nq), Int32(cfg.hd),
                        grid_dim=(cfg.nq, m_cols), block_dim=128,
                    )
                elif c == 2:
                    ks.enqueue_function(k_res_m, proj, x, Int32(cfg.h_dim), Int32(m_cols), grid_dim=ceildiv(m_cols * cfg.h_dim, 256), block_dim=256)
                    ks.enqueue_function(k_norm_m, x, lr_postnorm, hbf, Int32(cfg.h_dim), cfg.eps, grid_dim=m_cols, block_dim=256)
                else:
                    ks.enqueue_function(k_swi_m, gu, act, actb, Int32(cfg.inter_dim), Int32(m_cols), grid_dim=ceildiv(m_cols * cfg.inter_dim, 256), block_dim=256)

                if is_draft:
                    if is_d0 and bypass_cache == 0:
                        var ns_d = arena.sets_large if c == 2 else arena.sets_small_med
                        var d0_target = k_floor_l[i_lin] if policy == "s78" else k_ref_l[i_lin]
                        ks.enqueue_function(
                            k_d0_miss, xin_c[c], cl_bv, slot_ctrl_dev,
                            d0_miss_dev, d0_cnt_dev,
                            Int32(kd), Int32(d0_target), Int32(arena.ctrl_base(i_lin)),
                            Int32(ns_d), Int32(i_lin), Int32(d0_cap),
                            grid_dim=1, block_dim=SB,
                        )
                    ks.enqueue_function(k_gkmu4, hk_v, sk_bv, t0b, xin_c[c], part_g, Int32(n), Int32(kd), Int32(ksg), grid_dim=(ceildiv(n // 8, GTB), ksg), block_dim=GTB)
                    ks.enqueue_function(k_gkc1, part_g, yout_c[c], Int32(n), Int32(ksg), grid_dim=ceildiv(n, 128), block_dim=128)
                else:
                    ks.enqueue_function(k_gkm_m, hk_v, sk_bv, parent_b, xin_c[c], part_g, gemv_clocks_dev, Int32(n), Int32(kd), Int32(ksg), Int32(m_cols), Int32(i_lin), grid_dim=(ceildiv(n // 8, GTB), ksg, ntiles), block_dim=GTB)
                    ks.enqueue_function(k_gkc_m, part_g, yout_c[c], Int32(n), Int32(ksg), grid_dim=(ceildiv(n, 128), m_cols), block_dim=128)

                if use_plug:
                    var nsel_v = DeviceBuffer[DType.int32](ctx, nsel_cols_host.unsafe_ptr().unsafe_offset(i_lin * MAX_K), MAX_K, owning=False)
                    var a_seq = cyc_seq_base + UInt32(i_lin * 2 + 1)
                    var ns = arena.sets_large if c == 2 else arena.sets_small_med
                    var cb = arena.ctrl_base(i_lin)
                    var bbase = arena.bucket_slot_base(i_lin)
                    var lwoff = arena.bitset_word_off(i_lin)
                    if bypass_cache == 0:
                        ks.enqueue_function(k_init_i32, miss_cnt_dev, Int32(0), Int32(1), grid_dim=1, block_dim=1)
                    ks.enqueue_function(
                        k_sel_pin, xin_c[c], cl_bv, nsel_v, w8pref_cols_dev,
                        w8_bitset_dev, slot_ctrl_dev, sel_ch_dev, sel_slot_dev, sel_cnt_dev,
                        union_flags_dev, cta_sel_stats_dev, miss_list_dev, miss_cnt_dev,
                        Int32(kd), Int32(cfg.max_k_in), Int32(cfg.row_b[c]), Int32(i_lin),
                        Int32(ns), Int32(cb), Int32(bbase),
                        Int32(lwoff), Int32(arena.bitset_words_per_plane),
                        cyc_seq_base, a_seq, u_stamp, Int32(bypass_cache),
                        grid_dim=m_cols, block_dim=SB,
                    )
                    if not use_ref_kv:
                        var w8_m = m_cols if m_cols <= 8 else 8
                        var w8_off = (m_cols - 8) if m_cols > 8 else 0
                        ks.enqueue_function(
                            k_upd_w8, sel_ch_dev, sel_cnt_dev, w8_bitset_dev,
                            Int32(kd), Int32(cfg.max_k_in), Int32(lwoff), Int32(arena.bitset_words_per_plane),
                            Int32(q_base), Int32(w8_off),
                            grid_dim=w8_m, block_dim=256,
                        )
                    if bypass_cache == 0:
                        batch_dma_and_patch(i_lin, m_cols, cyc_seq_base, a_seq, u_stamp, plug_dma_acc, plug_dma_descs_acc, plug_dma_lines64_acc)

                    if not plugk_host[i_lin].is_pinned:
                        # Staged fallback for any remaining slot == -1 (e.g. bypass_cache=1 or pin_conflicts) when plugk_host is non-pinned
                        ks.synchronize()
                        var rb_s = cfg.row_b[c]
                        var sc_sub_h = sel_cnt_host.create_sub_buffer[DType.int32](0, m_cols)
                        var sc_sub_d = sel_cnt_dev.create_sub_buffer[DType.int32](0, m_cols)
                        var sch_sub_h = sel_ch_host.create_sub_buffer[DType.int32](0, m_cols * cfg.max_k_in)
                        var sch_sub_d = sel_ch_dev.create_sub_buffer[DType.int32](0, m_cols * cfg.max_k_in)
                        var ssl_sub_h = sel_slot_host.create_sub_buffer[DType.int32](0, m_cols * cfg.max_k_in)
                        var ssl_sub_d = sel_slot_dev.create_sub_buffer[DType.int32](0, m_cols * cfg.max_k_in)
                        ctx.enqueue_copy(dst_buf=sc_sub_h, src_buf=sc_sub_d)
                        ctx.enqueue_copy(dst_buf=sch_sub_h, src_buf=sch_sub_d)
                        ctx.enqueue_copy(dst_buf=ssl_sub_h, src_buf=ssl_sub_d)
                        ctx.synchronize()
                        var st_idx = 0
                        var src_p_st = plugk_host[i_lin].imm_ptr()
                        var seen_ch_st = List[Int]()
                        seen_ch_st.resize(kd, -1)
                        for col_s in range(m_cols):
                            var cnt_s = Int(sel_cnt_host[col_s])
                            var cb_s = col_s * cfg.max_k_in
                            for ii in range(cnt_s):
                                if Int(sel_slot_host[cb_s + ii]) == -1:
                                    var ch_s = Int(sel_ch_host[cb_s + ii])
                                    var assigned = seen_ch_st[ch_s]
                                    if assigned < 0:
                                        if (st_idx + 1) * rb_s > kse_stage_bytes:
                                            raise Error("kse_stage_dev overflow in staged bypass mode")
                                        copy_u64_aligned(
                                            kse_stage_hb.unsafe_ptr().unsafe_offset(st_idx * rb_s),
                                            src_p_st.unsafe_offset(ch_s * rb_s),
                                            rb_s,
                                        )
                                        assigned = st_idx
                                        seen_ch_st[ch_s] = assigned
                                        st_idx += 1
                                    sel_slot_host[cb_s + ii] = Int32(-2 - assigned)
                        if st_idx > 0:
                            var kh_v = kse_stage_hb.create_sub_buffer[DType.uint8](0, st_idx * rb_s)
                            var kd_v = kse_stage_dev.create_sub_buffer[DType.uint8](0, st_idx * rb_s)
                            ctx.enqueue_copy(dst_buf=kd_v, src_buf=kh_v)
                            ctx.enqueue_copy(dst_buf=ssl_sub_d, src_buf=ssl_sub_h)
                            ctx.synchronize()

                    ks.enqueue_function(
                        k_corr_hyb, sr_bv, xin_c[c], sel_ch_dev, sel_slot_dev, sel_cnt_dev,
                        bucket_u8_by_cls[c], plug_host_u8_v[i_lin], part_buf, cta_patch_stats_dev,
                        Int32(n), Int32(kd), Int32(cfg.max_k_in), Int32(i_lin),
                        grid_dim=(ceildiv(n, 256), KS, m_cols), block_dim=128,
                    )
                    ks.enqueue_function(k_comb_m, part_buf, yout_c[c], Int32(n), grid_dim=(ceildiv(n, 128), m_cols), block_dim=128)
            ks.enqueue_function(k_res_m, down, x, Int32(cfg.h_dim), Int32(m_cols), grid_dim=ceildiv(m_cols * cfg.h_dim, 256), block_dim=256)

            if split.regime == 2:
                ks.record_event(ev_fold_consumed[slot])
                var next_lr = lr + split.fold_ring_slots
                if next_lr < cfg.n_layers:
                    prefetch_fold_layer(next_lr, fold_h2d_acc)

    # Helper: GPU-seal 64-byte CausalBitLedgerRecord64 via 128B __shared__ epilogue + Castagnoli CRC32C & verify SIMD64 wire parse
    def seal_and_parse_m4(
        m4_1: UInt64,
        m4_2: UInt64,
        m4_3: UInt64,
        m4_4: UInt64,
        m4_5: UInt64,
        active_clocks: UInt64,
        mech_hash32: UInt32,
        stage_gate_id: UInt16,
        polarity_i8: Int8,
        flags_u8: UInt8,
        pruned_branches: UInt32,
        mut out_rec: CausalBitLedgerRecord64,
    ) raises {
        imm ks, imm k_seal_m4, imm m4_wire_dev, imm m4_wire_host,
    }:
        var pol_u8 = UInt8(Int(polarity_i8) + 256) if Int(polarity_i8) < 0 else UInt8(Int(polarity_i8))
        ks.enqueue_function(
            k_seal_m4, m4_wire_dev,
            m4_1, m4_2, m4_3, m4_4, m4_5, active_clocks,
            mech_hash32, stage_gate_id, pol_u8, flags_u8, pruned_branches,
            grid_dim=1, block_dim=32,
        )
        ks.synchronize()
        var wire_u8 = m4_wire_host.unsafe_ptr().unsafe_bitcast[UInt8]()
        var vec64 = wire_u8.unsafe_load[width=64, alignment=8]()
        out_rec = parse_causal_bit_ledger_simd64(vec64)

    # Helper: aggregate non-atomic per-CTA telemetry & seal Conditional-Plug (0xd6a7e010) + Ring2-DMA-Streamer (0x98135907) M4 records
    def aggregate_and_seal_cycle_m4(
        m_cols: Int,
        committed_cols: Int,
        m_draft_steps: Int,
        bypass_mode: Int,
        fold_h2d_b: Int64,
        plug_dma_b: Int64,
        dma_descs_total: Int,
        dma_lines64_total: Int64,
        stage_gate: UInt16,
        mut out_req_b: Int64,
        mut out_col_hit_b: Int64,
        mut out_union_b: Int64,
        mut out_pre_res_b: Int64,
        mut out_post_res_b: Int64,
        mut out_kse_miss_b: Int64,
        mut out_pruned_u64: UInt64,
        mut out_dma_rec: CausalBitLedgerRecord64,
        mut out_cond_rec: CausalBitLedgerRecord64,
    ) raises {
        imm cfg, imm cta_sel_stats_host, imm cta_patch_stats_host, imm gemv_clocks_host,
        imm w8pref_cols_host, imm seal_and_parse_m4,
    }:
        var req_b_sum = Int64(0)
        var pre_hit_b_sum = Int64(0)
        var pat_hit_b_sum = Int64(0)
        var uni_b_sum = Int64(0)
        var pre_b_sum = Int64(0)
        var pst_b_sum = Int64(0)
        var mis_b_sum = Int64(0)
        var kse_b_sum = Int64(0)
        var m4_1 = UInt64(0)
        var m4_2 = UInt64(0)
        var m4_3 = UInt64(0)
        var m4_4 = UInt64(0)
        var active_clocks = UInt64(0)
        var pruned_total = UInt64(0)

        var ntiles_all = ceildiv(m_cols, BCOL)
        var ntiles_acc = ceildiv(committed_cols, BCOL)
        var ntiles_rej = ntiles_all - ntiles_acc
        var acc_drafts = (committed_cols - 1) if (m_draft_steps > 0 and committed_cols > 0) else 0
        if acc_drafts > m_draft_steps:
            acc_drafts = m_draft_steps
        var rej_drafts = m_draft_steps - acc_drafts
        var w8_m_upd = m_cols if m_cols <= 8 else 8

        for i_lin in range(cfg.n_layers * 4):
            var c = i_lin & 3
            var n = cfg.nout[c]
            var kd = cfg.kin[c]
            var rb = cfg.row_b[c]
            var fold_bytes_lin = Int64(n * kd // 2)
            var fold_sectors_lin = Int64(ceildiv(Int(fold_bytes_lin), 32))
            var scales_bits_lin = UInt64((n * kd // 64) * 32)
            var srow_coll2_bits_lin = UInt64((n + kd) * 32)
            var w8_words_lin = UInt64(ceildiv(kd, 64))

            m4_1 += UInt64(ntiles_all + m_draft_steps) * scales_bits_lin
            m4_1 += srow_coll2_bits_lin
            if m_draft_steps > 0 and bypass_mode == 0:
                m4_1 += UInt64(kd * 32)
            m4_1 += UInt64(w8_m_upd) * w8_words_lin * UInt64(64)

            m4_2 += UInt64(ntiles_acc + acc_drafts) * UInt64(fold_bytes_lin) * UInt64(8)
            m4_4 += UInt64(ntiles_rej + rej_drafts) * UInt64(fold_bytes_lin) * UInt64(8)
            m4_3 += UInt64(ntiles_all + m_draft_steps) * UInt64(fold_sectors_lin) * UInt64(256)

            for t_i in range(ntiles_all):
                var col0_t = t_i * BCOL
                if col0_t < MAX_K:
                    active_clocks += gemv_clocks_host[i_lin * MAX_K + col0_t]

            var sectors_per_plug_row = Int64(ceildiv(rb, 32))
            for col in range(m_cols):
                var sbase = (i_lin * MAX_K + col) * 8
                var pbase = (i_lin * MAX_K + col) * 4
                var req_b = cta_sel_stats_host[sbase + 0]
                var pre_hit_b = cta_sel_stats_host[sbase + 1]
                var uni_b = cta_sel_stats_host[sbase + 2]
                var pre_b = cta_sel_stats_host[sbase + 3]
                var pst_b = cta_sel_stats_host[sbase + 4]
                var mis_b = cta_sel_stats_host[sbase + 5]
                var sel_clk_i = cta_sel_stats_host[sbase + 6]
                var pruned_i = cta_sel_stats_host[sbase + 7]

                var pat_hit_b = cta_patch_stats_host[pbase + 0]
                var kse_b = cta_patch_stats_host[pbase + 1]
                var pat_clk_i = cta_patch_stats_host[pbase + 2]
                var cor_clk_i = cta_patch_stats_host[pbase + 3]

                req_b_sum += req_b
                pre_hit_b_sum += pre_hit_b
                pat_hit_b_sum += pat_hit_b
                uni_b_sum += uni_b
                pre_b_sum += pre_b
                pst_b_sum += pst_b
                mis_b_sum += mis_b
                kse_b_sum += kse_b

                var nsel_est = (req_b // Int64(rb)) if rb > 0 else Int64(0)
                if Int(w8pref_cols_host[col]) != 0:
                    m4_1 += w8_words_lin * UInt64(8 * 64)
                m4_1 += UInt64(nsel_est) * UInt64(WAYS * 64)
                m4_3 += UInt64(nsel_est * sectors_per_plug_row) * UInt64(256)

                if col < committed_cols:
                    if bypass_mode == 0 and kse_b > 0:
                        var useful_b = (req_b - kse_b) if req_b >= kse_b else Int64(0)
                        m4_2 += UInt64(useful_b) * UInt64(8)
                        m4_4 += UInt64(kse_b) * UInt64(8)
                    else:
                        m4_2 += UInt64(req_b) * UInt64(8)
                else:
                    m4_4 += UInt64(req_b) * UInt64(8)

                if sel_clk_i > 0:
                    active_clocks += UInt64(sel_clk_i)
                if pat_clk_i > 0:
                    active_clocks += UInt64(pat_clk_i)
                if cor_clk_i > 0:
                    active_clocks += UInt64(cor_clk_i)
                if pruned_i > 0:
                    pruned_total += UInt64(pruned_i)

        m4_1 += UInt64(dma_descs_total) * UInt64(128)
        m4_3 += UInt64(ceildiv(Int(fold_h2d_b + plug_dma_b), 32)) * UInt64(256)

        var bits_per_committed_tok = UInt64(cfg.n_layers * 2 * cfg.nkv * cfg.hd * 32 + cfg.h_dim * 16 + 32)
        var m4_5 = UInt64(committed_cols) * bits_per_committed_tok
        var pol_cond = GLINT_M4_POLARITY_POS if m4_5 > UInt64(0) else GLINT_M4_POLARITY_ZERO
        var flags_cond = GLINT_M4_FLAG_MVE_NOT_METER_LOCK | GLINT_M4_FLAG_GPU_32B_SECTOR | GLINT_M4_CLOCK_GPU_SM_CLOCK64
        var pruned_u32 = UInt32(0xFFFF_FFFF) if pruned_total > UInt64(0xFFFF_FFFF) else UInt32(pruned_total)

        out_req_b = req_b_sum
        out_col_hit_b = pre_hit_b_sum
        _ = pat_hit_b_sum
        out_union_b = uni_b_sum
        out_pre_res_b = pre_b_sum
        out_post_res_b = pst_b_sum
        out_kse_miss_b = mis_b_sum if bypass_mode == 1 else kse_b_sum
        out_pruned_u64 = pruned_total

        var dma_m4_1 = UInt64(dma_descs_total) * UInt64(128 + WAYS * 64)
        var dma_m4_2 = UInt64(fold_h2d_b + plug_dma_b) * UInt64(8)
        var dma_m4_3 = (UInt64(dma_lines64_total) + UInt64(ceildiv(Int(fold_h2d_b), 64))) * UInt64(512)
        if dma_m4_3 < dma_m4_2:
            dma_m4_3 = UInt64(ceildiv(Int(fold_h2d_b + plug_dma_b), 64)) * UInt64(512)
        var dma_m4_4 = UInt64(kse_b_sum if bypass_mode == 0 else Int64(0)) * UInt64(8)
        var dma_m4_5 = dma_m4_2
        var dma_pol = GLINT_M4_POLARITY_POS if dma_m4_5 > UInt64(0) else GLINT_M4_POLARITY_ZERO
        var dma_flags = (
            GLINT_M4_FLAG_MVE_NOT_METER_LOCK
            | GLINT_M4_FLAG_CPU_64B_LINE
            | GLINT_M4_FLAG_GPU_32B_SECTOR
            | GLINT_M4_CLOCK_GPU_SM_CLOCK64
        )
        seal_and_parse_m4(
            dma_m4_1, dma_m4_2, dma_m4_3, dma_m4_4, dma_m4_5,
            active_clocks, GLINT_M4_HASH_RING2_DMA, stage_gate, dma_pol, dma_flags, UInt32(0), out_dma_rec,
        )

        seal_and_parse_m4(
            m4_1, m4_2, m4_3, m4_4, m4_5,
            active_clocks, GLINT_M4_HASH_COND_PLUG, stage_gate, pol_cond, flags_cond, pruned_u32, out_cond_rec,
        )

    # =========================================================================
    # SELF-TEST SUITE: BANG_BANG_REJECTION + EVICTION_NEGATIVE_CONTROL + CACHE_BIT_EXACT
    # =========================================================================
    var exit_code_at_end = 0
    if run_self_test or inject_stale_cache:
        print("=== Running Wave-2 GPU Self-Test Suite (EVICTION_NEGATIVE_CONTROL + CACHE_BIT_EXACT + Batched DMA) ===")
        var caught_zero = False
        var caught_one = False
        try:
            _ = check_interior_share(0.0, 0.5, 0.75, cfg.h_dim, cfg.h_dim // 2, 0)
        except e0:
            if "BANG_BANG_REJECTION" in String(e0):
                caught_zero = True
        try:
            _ = check_interior_share(0.08, 0.5, 1.0, cfg.h_dim, cfg.h_dim // 2, 0)
        except e1:
            if "BANG_BANG_REJECTION" in String(e1):
                caught_one = True
        if not (caught_zero and caught_one):
            raise Error("BANG_BANG_REJECTION self-check failed")
        print("[1/4] BANG_BANG_REJECTION PASS: interior shares verified, 0.0/1.0 rejected")

        # 2. EVICTION_NEGATIVE_CONTROL
        var coll9 = List[Int]()
        for ch_cand in range(cfg.h_dim):
            if hash_set_idx(ch_cand, arena.sets_small_med) == 0:
                coll9.append(ch_cand)
                if len(coll9) == 9:
                    break
        if len(coll9) < 9:
            raise Error("expected >= 9 channels colliding on set 0")

        var rb0 = cfg.med_row_bytes
        for w in range(9):
            var ch = coll9[w]
            copy_u64_aligned(
                dma_stage_host.unsafe_ptr().unsafe_offset(w * rb0),
                plugk_host[0].imm_ptr().unsafe_offset(ch * rb0),
                rb0,
            )
            dma_desc_host[w * 4 + 0] = 0
            dma_desc_host[w * 4 + 1] = Int32(ch)
            dma_desc_host[w * 4 + 2] = Int32(w * rb0)
            dma_desc_host[w * 4 + 3] = Int32(rb0)
        ctx.enqueue_copy(dst_buf=dma_stage_dev, src_buf=dma_stage_host)
        ctx.enqueue_copy(dst_buf=dma_desc_dev, src_buf=dma_desc_host)
        ctx.synchronize()

        pin_conflicts_host[0] = 0
        for w_ins in range(8):
            var desc_w_view = DeviceBuffer[DType.int32](ctx, dma_desc_dev.unsafe_ptr().unsafe_offset(w_ins * 4), 4, owning=False)
            ctx.enqueue_function(
                k_scatter_dma, desc_w_view, dma_stage_u32, slot_ctrl_dev,
                arena_small_u32, arena_med_u32, arena_large_u32, pin_conflicts_dev,
                Int32(arena.sets_small_med), Int32(arena.sets_large),
                UInt32(49), UInt32(50), grid_dim=1, block_dim=128,
            )
        ctx.synchronize()
        var desc9_view = DeviceBuffer[DType.int32](ctx, dma_desc_dev.unsafe_ptr().unsafe_offset(8 * 4), 4, owning=False)
        ctx.enqueue_function(
            k_scatter_dma, desc9_view, dma_stage_u32, slot_ctrl_dev,
            arena_small_u32, arena_med_u32, arena_large_u32, pin_conflicts_dev,
            Int32(arena.sets_small_med), Int32(arena.sets_large),
            UInt32(49), UInt32(50), grid_dim=1, block_dim=128,
        )
        ctx.synchronize()
        if Int(pin_conflicts_host[0]) != 1:
            raise Error("EVICTION_NEGATIVE_CONTROL failed: expected pin_conflict == 1, got " + String(pin_conflicts_host[0]))

        var xin0_1 = DeviceBuffer[DType.bfloat16](ctx, hbf.unsafe_ptr(), cfg.h_dim, owning=False)
        var sel_ch_1 = DeviceBuffer[DType.int32](ctx, sel_ch_dev.unsafe_ptr(), cfg.max_k_in, owning=False)
        var sel_slot_1 = DeviceBuffer[DType.int32](ctx, sel_slot_dev.unsafe_ptr(), cfg.max_k_in, owning=False)
        var sel_cnt_1 = DeviceBuffer[DType.int32](ctx, sel_cnt_dev.unsafe_ptr(), 1, owning=False)
        var yout0_1 = DeviceBuffer[DType.float32](ctx, qkv.unsafe_ptr(), cfg.qkv_dim, owning=False)
        var x_test_h = ctx.enqueue_create_host_buffer[DType.bfloat16](cfg.h_dim)
        for j_x in range(cfg.h_dim):
            x_test_h[j_x] = Float32(0.01 * Float64((j_x % 37) - 18)).cast[DType.bfloat16]()
        ctx.enqueue_copy(dst_buf=xin0_1, src_buf=x_test_h)
        var sch_h = ctx.enqueue_create_host_buffer[DType.int32](cfg.max_k_in)
        var ssl_hit_h = ctx.enqueue_create_host_buffer[DType.int32](cfg.max_k_in)
        var ssl_kse_h = ctx.enqueue_create_host_buffer[DType.int32](cfg.max_k_in)
        var scnt_h = ctx.enqueue_create_host_buffer[DType.int32](1)
        scnt_h[0] = 9
        var kse_neg_base = -1 if plugk_host[0].is_pinned else -2
        for w in range(9):
            sch_h[w] = Int32(coll9[w])
            var kse_slot_w = Int32(-1) if plugk_host[0].is_pinned else Int32(kse_neg_base - w)
            ssl_hit_h[w] = Int32(w) if w < 8 else kse_slot_w
            ssl_kse_h[w] = kse_slot_w
        if not plugk_host[0].is_pinned:
            var kh9 = kse_stage_hb.create_sub_buffer[DType.uint8](0, 9 * rb0)
            var kd9 = kse_stage_dev.create_sub_buffer[DType.uint8](0, 9 * rb0)
            for w in range(9):
                copy_u64_aligned(
                    kse_stage_hb.unsafe_ptr().unsafe_offset(w * rb0),
                    plugk_host[0].imm_ptr().unsafe_offset(coll9[w] * rb0),
                    rb0,
                )
            ctx.enqueue_copy(dst_buf=kd9, src_buf=kh9)
            ctx.synchronize()
        if inject_stale_cache:
            var bad_h = ctx.enqueue_create_host_buffer[DType.uint8](16)
            for bi2 in range(16):
                bad_h[bi2] = UInt8(255)
            var arena_med_16 = DeviceBuffer[DType.uint8](ctx, arena_med_u8.unsafe_ptr(), 16, owning=False)
            ctx.enqueue_copy(dst_buf=arena_med_16, src_buf=bad_h)
            ctx.synchronize()
            _ = bad_h.unsafe_ptr()

        var y_hyb_h = ctx.enqueue_create_host_buffer[DType.float32](cfg.qkv_dim)
        var y_kse_h = ctx.enqueue_create_host_buffer[DType.float32](cfg.qkv_dim)
        var zero_y_h = ctx.enqueue_create_host_buffer[DType.float32](cfg.qkv_dim)
        for r_i in range(cfg.qkv_dim):
            zero_y_h[r_i] = Float32(0.0)

        ctx.enqueue_copy(dst_buf=sel_ch_1, src_buf=sch_h)
        ctx.enqueue_copy(dst_buf=sel_cnt_1, src_buf=scnt_h)

        var srow0_d: DeviceBuffer[DType.float32]
        if split.regime == 1:
            srow0_d = res_srow_v[0]
        else:
            var dummy_fh = Int64(0)
            prefetch_fold_layer(0, dummy_fh)
            fold_dma_ctx.synchronize()
            srow0_d = fold_ring_views[0].srow_v[0]

        ctx.enqueue_copy(dst_buf=sel_slot_1, src_buf=ssl_hit_h)
        ctx.enqueue_copy(dst_buf=yout0_1, src_buf=zero_y_h)
        ctx.enqueue_function(k_corr_hyb, srow0_d, xin0_1, sel_ch_1, sel_slot_1, sel_cnt_1, bucket_u8_by_cls[0], plug_host_u8_v[0], part_buf, cta_patch_stats_dev, Int32(cfg.qkv_dim), Int32(cfg.h_dim), Int32(cfg.max_k_in), Int32(0), grid_dim=(ceildiv(cfg.qkv_dim, 256), KS, 1), block_dim=128)
        ctx.enqueue_function(k_comb_m, part_buf, yout0_1, Int32(cfg.qkv_dim), grid_dim=(ceildiv(cfg.qkv_dim, 128), 1), block_dim=128)
        ctx.enqueue_copy(dst_buf=y_hyb_h, src_buf=yout0_1)
        ctx.synchronize()

        ctx.enqueue_copy(dst_buf=sel_slot_1, src_buf=ssl_kse_h)
        ctx.enqueue_copy(dst_buf=yout0_1, src_buf=zero_y_h)
        ctx.enqueue_function(k_corr_hyb, srow0_d, xin0_1, sel_ch_1, sel_slot_1, sel_cnt_1, bucket_u8_by_cls[0], plug_host_u8_v[0], part_buf, cta_patch_stats_dev, Int32(cfg.qkv_dim), Int32(cfg.h_dim), Int32(cfg.max_k_in), Int32(0), grid_dim=(ceildiv(cfg.qkv_dim, 256), KS, 1), block_dim=128)
        ctx.enqueue_function(k_comb_m, part_buf, yout0_1, Int32(cfg.qkv_dim), grid_dim=(ceildiv(cfg.qkv_dim, 128), 1), block_dim=128)
        ctx.enqueue_copy(dst_buf=y_kse_h, src_buf=yout0_1)
        ctx.synchronize()
        _ = x_test_h.unsafe_ptr()
        _ = sch_h.unsafe_ptr()
        _ = ssl_hit_h.unsafe_ptr()
        _ = ssl_kse_h.unsafe_ptr()
        _ = scnt_h.unsafe_ptr()
        _ = zero_y_h.unsafe_ptr()

        var ulp_diffs_9 = 0
        for r_i in range(cfg.qkv_dim):
            if bitcast[DType.uint32, 1](y_hyb_h[r_i]) != bitcast[DType.uint32, 1](y_kse_h[r_i]):
                ulp_diffs_9 += 1
        if inject_stale_cache:
            if ulp_diffs_9 > 0:
                print("STALE_CACHE_MUTATION_CAUGHT: ulp_diffs =", ulp_diffs_9)
                exit_code_at_end = 4
            else:
                raise Error("inject_stale_cache failed to trigger mismatch")
        else:
            if ulp_diffs_9 != 0:
                raise Error("EVICTION_NEGATIVE_CONTROL 9th-way KSE fallback ULP mismatch: " + String(ulp_diffs_9))

            ctx.enqueue_function(
                k_scatter_dma, desc9_view, dma_stage_u32, slot_ctrl_dev,
                arena_small_u32, arena_med_u32, arena_large_u32, pin_conflicts_dev,
                Int32(arena.sets_small_med), Int32(arena.sets_large),
                UInt32(50), UInt32(51), grid_dim=1, block_dim=128,
            )
            ctx.synchronize()
            print("[2/4] EVICTION_NEGATIVE_CONTROL PASS: active-pin protected (conflict=1, 0 overflow), 9th-way KSE fallback 0-ULP exact (32B/warp)")

            # 3. Full Multi-Cycle CACHE_BIT_EXACT Gate (2 cycles x 4 tokens = 8 positions: Batched DMA Pool+Patch vs Bypass KSE)
            var loss_prod = List[UInt32]()
            var top1_prod = List[Int]()
            var loss_bypass = List[UInt32]()
            var top1_bypass = List[Int]()
            var st_dma_b = Int64(0)
            var st_fold_b = Int64(0)
            var st_dma_descs = 0
            var st_dma_lines64 = Int64(0)
            var st_m4_cond = CausalBitLedgerRecord64(0, 0, 0, 0, 0, 0, GLINT_M4_HASH_COND_PLUG, 0, GLINT_M4_POLARITY_ZERO, GLINT_M4_FLAG_MVE_NOT_METER_LOCK, 0, 0)
            var st_m4_dma = CausalBitLedgerRecord64(0, 0, 0, 0, 0, 0, GLINT_M4_HASH_RING2_DMA, 0, GLINT_M4_POLARITY_ZERO, GLINT_M4_FLAG_MVE_NOT_METER_LOCK, 0, 0)
            var st_pruned_u64 = UInt64(0)

            for mode_pass in range(2):
                var bp_flag = mode_pass
                reset_arena()
                for cyc_t in range(2):
                    var q_b = cyc_t * 4
                    var m_t = 4
                    for col in range(m_t):
                        tok_host[col] = toks[q_b + col]
                        tgt_host[col] = toks[q_b + col + 1]
                        w8pref_cols_host[col] = Int32(1 if (cyc_t == 1 and col < 2) else 0)
                    for i_lin in range(cfg.n_layers * 4):
                        for col in range(m_t):
                            nsel_cols_host[i_lin * MAX_K + col] = Int32(k_floor_l[i_lin] if (cyc_t == 1 and col < 2) else k_ref_l[i_lin])

                    var cyc_dma_b_one = Int64(0)
                    var cyc_fold_b_one = Int64(0)
                    var cyc_descs_one = 0
                    var cyc_lines64_one = Int64(0)
                    var cyc_seq_base = UInt32((cyc_t + 1) * 512)
                    var u_stamp = Int32((cyc_t + 1) * 10)
                    run_embed(m_t, 0)
                    run_all_layers(
                        m_t, q_b, False, False, True, False, True, bp_flag, cyc_seq_base, u_stamp,
                        cyc_fold_b_one, cyc_dma_b_one, cyc_descs_one, cyc_lines64_one,
                    )
                    var st_fnorm = fnorm
                    ks.enqueue_function(k_norm_m, x, st_fnorm, hbf, Int32(cfg.h_dim), cfg.eps, grid_dim=m_t, block_dim=256)
                    run_logits(m_t, cyc_fold_b_one)
                    ks.enqueue_function(k_ce_m, lg, tgt_dev, v_loss_dev, v_top1_dev, Int32(cfg.vocab_size), grid_dim=m_t, block_dim=256)
                    ks.synchronize()
                    ctx.synchronize()

                    if mode_pass == 0:
                        st_dma_b += cyc_dma_b_one
                        st_fold_b += cyc_fold_b_one
                        st_dma_descs += cyc_descs_one
                        st_dma_lines64 += cyc_lines64_one
                        var sr_req = Int64(0)
                        var sr_hit = Int64(0)
                        var sr_uni = Int64(0)
                        var sr_pre = Int64(0)
                        var sr_pst = Int64(0)
                        var sr_kse = Int64(0)
                        aggregate_and_seal_cycle_m4(
                            m_t, m_t - 1, 0, bp_flag,
                            cyc_fold_b_one, cyc_dma_b_one, cyc_descs_one, cyc_lines64_one,
                            UInt16(cyc_t + 1),
                            sr_req, sr_hit, sr_uni, sr_pre, sr_pst, sr_kse, st_pruned_u64, st_m4_dma, st_m4_cond,
                        )
                        if Int(pin_conflicts_host[0]) == 0 and sr_kse > 0:
                            raise Error("Unexpected KSE fallback bytes with 0 pin_conflicts!")

                    for col in range(m_t):
                        var lb = bitcast[DType.uint32, 1](v_loss_host[col])
                        if mode_pass == 0:
                            loss_prod.append(lb)
                            top1_prod.append(Int(v_top1_host[col]))
                        else:
                            loss_bypass.append(lb)
                            top1_bypass.append(Int(v_top1_host[col]))

            if st_dma_b <= 0:
                raise Error("Batched Copy-Engine DMA transferred 0 bytes during CACHE_BIT_EXACT self-test!")
            for p_i in range(8):
                if loss_prod[p_i] != loss_bypass[p_i] or top1_prod[p_i] != top1_bypass[p_i]:
                    raise Error("CACHE_BIT_EXACT failed at pos " + String(p_i))
            print("[3/4] CACHE_BIT_EXACT PASS: 8/8 positions (BCOL=2 GEMV + 32B/warp Hybrid + Copy-Engine DMA", st_dma_b, "B vs Bypass KSE) 0.0-ULP identical!")

            # 4. Schema M4 64-Byte CausalBitLedgerRecord64 CRC32C & 0x07 Fail-Closed GPU Wire Lock
            if not st_m4_cond.mve_not_meter_locked() or not st_m4_dma.mve_not_meter_locked():
                raise Error("Schema M4 self-test failed: MVE_NOT_METER_LOCK bit missing")
            if (
                st_m4_cond.overhead_structural_bits == UInt64(0)
                or st_m4_cond.payload_useful_bits_moved == UInt64(0)
                or st_m4_cond.physical_line_or_sector_bits < st_m4_cond.payload_useful_bits_moved
                or st_m4_cond.speculative_or_pruned_bits == UInt64(0)
                or st_m4_cond.committed_bits_generated == UInt64(0)
                or st_m4_cond.active_clocks_delta == UInt64(0)
                or st_m4_cond.atms_pruned_branch_count == UInt32(0)
            ):
                raise Error("Schema M4 self-test failed: unexpected zero or non-monotonic M4 counter")

            var flags_open = GLINT_M4_FLAG_MVE_NOT_METER_LOCK | GLINT_M4_FLAG_GPU_32B_SECTOR | GLINT_M4_CLOCK_GPU_SM_CLOCK64
            var valid_open = CausalBitLedgerRecord64(0, 0, 0, 0, 0, 0, GLINT_M4_HASH_COND_PLUG, 0, GLINT_M4_POLARITY_ZERO, GLINT_M4_FLAG_MVE_NOT_METER_LOCK, 0, 0)
            seal_and_parse_m4(
                UInt64(512), UInt64(0), UInt64(0), UInt64(0), UInt64(0),
                UInt64(64), GLINT_M4_HASH_COND_PLUG, UInt16(99), GLINT_M4_POLARITY_OPEN_0X07, flags_open, UInt32(16), valid_open,
            )
            if valid_open.route_polarity_code != GLINT_M4_POLARITY_OPEN_0X07:
                raise Error("Valid 0x07 OPEN GPU M4 record failed round-trip")

            var caught_open_m42 = False
            var caught_open_m44 = False
            var caught_open_m45 = False
            var bad_open = valid_open
            try:
                seal_and_parse_m4(
                    UInt64(512), UInt64(256), UInt64(256), UInt64(0), UInt64(0),
                    UInt64(64), GLINT_M4_HASH_COND_PLUG, UInt16(99), GLINT_M4_POLARITY_OPEN_0X07, flags_open, UInt32(0), bad_open,
                )
            except e_m42:
                if "GLINT_M4_ERR_OPEN_0X07_NONZERO_COMMITTED" in String(e_m42):
                    caught_open_m42 = True
            try:
                seal_and_parse_m4(
                    UInt64(512), UInt64(0), UInt64(256), UInt64(256), UInt64(0),
                    UInt64(64), GLINT_M4_HASH_COND_PLUG, UInt16(99), GLINT_M4_POLARITY_OPEN_0X07, flags_open, UInt32(0), bad_open,
                )
            except e_m44:
                if "GLINT_M4_ERR_OPEN_0X07_NONZERO_COMMITTED" in String(e_m44):
                    caught_open_m44 = True
            try:
                seal_and_parse_m4(
                    UInt64(512), UInt64(0), UInt64(0), UInt64(0), UInt64(128),
                    UInt64(64), GLINT_M4_HASH_COND_PLUG, UInt16(99), GLINT_M4_POLARITY_OPEN_0X07, flags_open, UInt32(0), bad_open,
                )
            except e_m45:
                if "GLINT_M4_ERR_OPEN_0X07_NONZERO_COMMITTED" in String(e_m45):
                    caught_open_m45 = True
            if not (caught_open_m42 and caught_open_m44 and caught_open_m45):
                raise Error("Schema M4 0x07 OPEN fail-closed lock failed to reject non-zero M4.2/M4.4/M4.5!")

            print(
                "[4/4] SCHEMA_M4_LEDGER_AND_0X07_LOCK PASS:",
                "m4_schema", GLINT_M4_SCHEMA_STR,
                "m4_crc32c_hex", format_hex_u32(st_m4_cond.record_crc32c),
                "m4_dma_crc32c_hex", format_hex_u32(st_m4_dma.record_crc32c),
                "m4_1_overhead_bits", st_m4_cond.overhead_structural_bits,
                "m4_2_payload_bits", st_m4_cond.payload_useful_bits_moved,
                "m4_3_sector_bits", st_m4_cond.physical_line_or_sector_bits,
                "m4_4_speculative_bits", st_m4_cond.speculative_or_pruned_bits,
                "m4_5_committed_bits", st_m4_cond.committed_bits_generated,
                "m4_active_clocks_delta", st_m4_cond.active_clocks_delta,
                "m4_atms_pruned_branches", st_pruned_u64,
            )
            print("WAVE2_SELFTEST_ALL_GREEN")

    # =========================================================================
    # PRODUCTION WAVE-2 SELECTIVE INTERIOR DRAFT-VERIFY ROLLOUT + TELEMETRY
    # =========================================================================
    if not (run_self_test or inject_stale_cache):
        print(
            "MOJO_GLINT_WAVE2_CONFIG arch", cfg.arch_name,
            "regime", split.regime, "fold_ring_slots", split.fold_ring_slots,
            "vram_cap_mib", split.vram_cap_mib, "policy", policy,
            "draft_k", draft_k, "stop_m100", stop_m100, "s78_m100", s78_m100,
            "prefill_k", prefill_k, "roll_offset", roll_off,
            "forced", len(frc) > 0, "bypass_cache", bypass_env,
            "pool_MiB", arena.pool_total_mib, "attrib_MiB", attrib_vram_mib,
            "memlock_mode", memlock_mode,
        )
        print("MOJO_GLINT_SELECT_DECODE_BEGIN", steps)

        var total_gen = n_prompts * gen_steps
        var total_pos = n_prompts * (63 + gen_steps)
        var gen = List[Int]()
        for _ in range(total_gen):
            gen.append(0)
        var margs = List[Float64]()
        var all_loss = List[Float64]()
        var all_top1 = List[Int]()
        for _ in range(total_pos):
            margs.append(0.0)
            all_loss.append(0.0)
            all_top1.append(0)

        var draft_proposed = List[Int]()
        var draft_m100_l = List[Int]()
        for _ in range(MAX_K):
            draft_proposed.append(0)
            draft_m100_l.append(0)

        var jsonl_lines = String("")
        var global_cyc_id = 1
        var prefill_ns = 0
        var decode_ns = 0
        var total_drafts = 0
        var total_accepted_drafts = 0
        var total_verify_cycles = 0
        var total_early_stops = 0

        var sum_req_bytes = Int64(0)
        var sum_col_hit_bytes = Int64(0)
        var sum_union_bytes = Int64(0)
        var sum_pre_res_bytes = Int64(0)
        var sum_post_res_bytes = Int64(0)
        var sum_plug_dma_bytes = Int64(0)
        var sum_plug_kse_miss_bytes = Int64(0)
        var sum_fold_h2d_bytes = Int64(0)
        var sum_fresh_h2d_bytes = Int64(0)
        var sum_m4_1_overhead_bits = UInt64(0)
        var sum_m4_2_payload_bits = UInt64(0)
        var sum_m4_3_sector_bits = UInt64(0)
        var sum_m4_4_speculative_bits = UInt64(0)
        var sum_m4_5_committed_bits = UInt64(0)
        var sum_m4_active_clocks = UInt64(0)
        var sum_m4_pruned_branches = UInt64(0)
        var max_kv_rel_err_all = Float64(0.0)
        var max_kv_vel_err_all = Float64(0.0)
        var sum_kv_vel_err_all = Float64(0.0)

        var peak_vram_mib = Float64(peak_vram_env) if peak_vram_env > 0 else (Float64(idle_vram_mib) + attrib_vram_mib)
        var prompt_span = 63 + gen_steps

        for pi in range(n_prompts):
            reset_arena()

            # 1. Prompt Prefill (q = 0..62) — outer Telos boundary timer ONLY (S97-S99)
            var tp0 = perf_counter_ns()
            var q_pre = 0
            while q_pre < 63:
                var mp = prefill_k if q_pre + prefill_k <= 63 else (63 - q_pre)
                for col in range(mp):
                    var qq = q_pre + col
                    tok_host[col] = toks[pi * tok_stride + roll_off + qq]
                    tgt_host[col] = toks[pi * tok_stride + roll_off + qq + 1]
                    w8pref_cols_host[col] = 0
                for i_lin in range(cfg.n_layers * 4):
                    for col in range(mp):
                        nsel_cols_host[i_lin * MAX_K + col] = Int32(k_ref_l[i_lin])

                var cyc_seq_p = UInt32(global_cyc_id * 512)
                var u_stamp_p = Int32(global_cyc_id * 8)
                global_cyc_id += 1

                var pre_fold_b = Int64(0)
                var pre_dma_b = Int64(0)
                var pre_dma_descs = 0
                var pre_dma_lines64 = Int64(0)
                run_embed(mp, 0)
                run_all_layers(mp, q_pre, False, False, True, False, True, bypass_env, cyc_seq_p, u_stamp_p, pre_fold_b, pre_dma_b, pre_dma_descs, pre_dma_lines64)
                ks.enqueue_function(k_norm_m, x, fnorm, hbf, Int32(cfg.h_dim), cfg.eps, grid_dim=mp, block_dim=256)
                run_logits(mp, pre_fold_b)
                ks.enqueue_function(k_ce_m, lg, tgt_dev, v_loss_dev, v_top1_dev, Int32(cfg.vocab_size), grid_dim=mp, block_dim=256)
                ks.synchronize()
                for col in range(mp):
                    var pos = pi * prompt_span + q_pre + col
                    all_loss[pos] = Float64(v_loss_host[col])
                    all_top1[pos] = Int(v_top1_host[col])
                q_pre += mp
            prefill_ns += Int(perf_counter_ns() - tp0)

            # 2. Selective-Interior Draft-Verify Decode (q = 63 .. 63 + gen_steps - 1) — outer Telos boundary timer ONLY
            var td0 = perf_counter_ns()
            var q_cur = 63
            var cur_tok = toks[pi * tok_stride + roll_off + 63]
            while q_cur < prompt_span:
                var rem = prompt_span - q_cur
                var max_drafts = draft_k if draft_k < (rem - 1) else (rem - 1)
                tok_host[0] = cur_tok
                var cyc_seq_base = UInt32(global_cyc_id * 512)
                var prestage_seq = cyc_seq_base
                var u_stamp = Int32(global_cyc_id * 8)
                global_cyc_id += 1

                var m_draft = 0
                var d0_prestage_b = Int64(0)
                var d0_desc_cnt = 0
                var d0_lines64 = Int64(0)
                var d0_dma_queued = False
                var cyc_fold_h2d_b = Int64(0)
                var cyc_plug_dma_b = Int64(0)
                var cyc_plug_dma_descs = 0
                var cyc_plug_dma_lines64 = Int64(0)

                for d in range(max_drafts):
                    var q_pos = q_cur + d
                    var dummy_pb = Int64(0)
                    var dummy_pdescs = 0
                    var dummy_plines = Int64(0)
                    run_embed(1, d)
                    run_all_layers(1, q_pos, True, (d == 0), True, False, False, bypass_env, cyc_seq_base, u_stamp, cyc_fold_h2d_b, dummy_pb, dummy_pdescs, dummy_plines)
                    ks.enqueue_function(k_norm_m, x, fnorm, hbf, Int32(cfg.h_dim), cfg.eps, grid_dim=1, block_dim=256)
                    run_logits(1, cyc_fold_h2d_b)
                    ks.enqueue_function(k_draft_end, lg, tok_dev, draft_out_dev, Int32(d + 1), Int32(cfg.vocab_size), grid_dim=1, block_dim=256)

                    if d == 1 and bypass_env == 0 and not d0_dma_queued:
                        var slab_used = 0
                        for i_lin in range(cfg.n_layers * 4):
                            var nm_i = Int(d0_cnt_host[i_lin])
                            var rb_i = cfg.row_b[i_lin & 3]
                            var lines_i = Int64(ceildiv(rb_i, 64))
                            var src_p = plugk_host[i_lin].imm_ptr()
                            for m_i in range(nm_i):
                                if slab_used + rb_i > DMA_SLAB_BYTES or d0_desc_cnt >= DMA_MAX_DESCS:
                                    break
                                var ch_m = Int(d0_miss_host[i_lin * d0_cap + m_i])
                                copy_u64_aligned(
                                    dma_stage_host.unsafe_ptr().unsafe_offset(slab_used),
                                    src_p.unsafe_offset(ch_m * rb_i),
                                    rb_i,
                                )
                                dma_desc_host[d0_desc_cnt * 4 + 0] = Int32(i_lin)
                                dma_desc_host[d0_desc_cnt * 4 + 1] = Int32(ch_m)
                                dma_desc_host[d0_desc_cnt * 4 + 2] = Int32(slab_used)
                                dma_desc_host[d0_desc_cnt * 4 + 3] = Int32(rb_i)
                                slab_used += rb_i
                                d0_desc_cnt += 1
                                d0_lines64 += lines_i
                        if d0_desc_cnt > 0:
                            var src_view = dma_stage_host.create_sub_buffer[DType.uint8](0, slab_used)
                            var dst_view = dma_stage_dev.create_sub_buffer[DType.uint8](0, slab_used)
                            var d_src_v = dma_desc_host.create_sub_buffer[DType.int32](0, d0_desc_cnt * 4)
                            var d_dst_v = dma_desc_dev.create_sub_buffer[DType.int32](0, d0_desc_cnt * 4)
                            ctx.enqueue_copy(dst_buf=dst_view, src_buf=src_view)
                            ctx.enqueue_copy(dst_buf=d_dst_v, src_buf=d_src_v)
                            ctx.stream().record_event(ev_dma_done)
                            d0_prestage_b = Int64(slab_used)
                            d0_dma_queued = True

                    ks.synchronize()
                    var d_tok = Int(draft_out_host[0])
                    var d_m100 = Int(draft_out_host[1])
                    draft_proposed[d] = d_tok
                    draft_m100_l[d] = d_m100
                    m_draft += 1
                    total_drafts += 1
                    if stop_m100 > 0 and d_m100 < stop_m100:
                        if d + 1 < max_drafts:
                            total_early_stops += 1
                        break

                var m_verify = m_draft + 1
                for col in range(m_verify):
                    var next_step_idx = (q_cur + col) - 63
                    if next_step_idx < gen_steps and (pi * tok_stride + roll_off + q_cur + col + 1) < len(toks):
                        tgt_host[col] = toks[pi * tok_stride + roll_off + q_cur + col + 1]
                    else:
                        tgt_host[col] = tok_host[col]
                    var is_conf = (policy == "s78") and (col < m_draft) and (draft_m100_l[col] >= s78_m100)
                    w8pref_cols_host[col] = Int32(1 if is_conf else 0)
                    for i_lin in range(cfg.n_layers * 4):
                        nsel_cols_host[i_lin * MAX_K + col] = Int32(k_floor_l[i_lin] if is_conf else k_ref_l[i_lin])

                var conflicts_before = Int(pin_conflicts_host[0])

                if d0_dma_queued:
                    ks.enqueue_wait_for(ev_dma_done)
                    ks.enqueue_function(
                        k_scatter_dma, dma_desc_dev, dma_stage_u32, slot_ctrl_dev,
                        arena_small_u32, arena_med_u32, arena_large_u32, pin_conflicts_dev,
                        Int32(arena.sets_small_med), Int32(arena.sets_large),
                        cyc_seq_base - UInt32(1), prestage_seq,
                        grid_dim=d0_desc_cnt, block_dim=128,
                    )
                    cyc_plug_dma_b += d0_prestage_b
                    cyc_plug_dma_descs += d0_desc_cnt
                    cyc_plug_dma_lines64 += d0_lines64

                run_embed(m_verify, 0)
                run_all_layers(
                    m_verify, q_cur, False, False, True, False, True, bypass_env, cyc_seq_base, u_stamp,
                    cyc_fold_h2d_b, cyc_plug_dma_b, cyc_plug_dma_descs, cyc_plug_dma_lines64,
                )
                ks.enqueue_function(k_norm_m, x, fnorm, hbf, Int32(cfg.h_dim), cfg.eps, grid_dim=m_verify, block_dim=256)
                run_logits(m_verify, cyc_fold_h2d_b)
                ks.enqueue_function(k_ce_m, lg, tgt_dev, v_loss_dev, v_top1_dev, Int32(cfg.vocab_size), grid_dim=m_verify, block_dim=256)
                ks.enqueue_function(k_mrg_m, lg, v_top1_dev, v_mrg_dev, Int32(cfg.vocab_size), grid_dim=m_verify, block_dim=256)
                ks.synchronize()
                ctx.synchronize()
                total_verify_cycles += 1
                var cyc_conflicts = Int(pin_conflicts_host[0]) - conflicts_before

                # Prefix commit + verifier KV-overwrite acceptance
                var committed_this_cyc = 0
                var all_acc = True
                for d in range(m_draft):
                    var v_d = Int(v_top1_host[d])
                    var pos_d = pi * prompt_span + q_cur + d
                    var step_s = (q_cur + d) - 63
                    gen[pi * gen_steps + step_s] = v_d
                    margs[pos_d] = Float64(v_mrg_host[d])
                    all_loss[pos_d] = Float64(v_loss_host[d])
                    all_top1[pos_d] = v_d
                    committed_this_cyc += 1
                    if len(frc) > 0:
                        if draft_proposed[d] == Int(frc[pi * gen_steps + step_s]):
                            total_accepted_drafts += 1
                        else:
                            cur_tok = Int32(frc[pi * gen_steps + step_s])
                            q_cur = q_cur + d + 1
                            all_acc = False
                            break
                    else:
                        if draft_proposed[d] == v_d:
                            total_accepted_drafts += 1
                        else:
                            cur_tok = Int32(v_d)
                            q_cur = q_cur + d + 1
                            all_acc = False
                            break
                if all_acc:
                    var v_bonus = Int(v_top1_host[m_draft])
                    var pos_b = pi * prompt_span + q_cur + m_draft
                    var step_b = (q_cur + m_draft) - 63
                    gen[pi * gen_steps + step_b] = v_bonus
                    margs[pos_b] = Float64(v_mrg_host[m_draft])
                    all_loss[pos_b] = Float64(v_loss_host[m_draft])
                    all_top1[pos_b] = v_bonus
                    committed_this_cyc += 1
                    if len(frc) > 0 and step_b < gen_steps - 1:
                        cur_tok = Int32(frc[pi * gen_steps + step_b])
                    else:
                        cur_tok = Int32(v_bonus)
                    q_cur = q_cur + m_draft + 1

                # Genuine 64B Schema M4 CausalBitLedgerRecord64 GPU-sealed telemetry (zero wall-clock / synthetic BW proxies)
                var c_req = Int64(0)
                var c_col_hit = Int64(0)
                var c_union = Int64(0)
                var c_pre_res = Int64(0)
                var c_post_res = Int64(0)
                var c_kse_miss = Int64(0)
                var cyc_pruned_u64 = UInt64(0)
                var cyc_m4_dma = CausalBitLedgerRecord64(
                    0, 0, 0, 0, 0, 0, GLINT_M4_HASH_RING2_DMA, 0, GLINT_M4_POLARITY_ZERO, GLINT_M4_FLAG_MVE_NOT_METER_LOCK, 0, 0
                )
                var cyc_m4_cond = CausalBitLedgerRecord64(
                    0, 0, 0, 0, 0, 0, GLINT_M4_HASH_COND_PLUG, 0, GLINT_M4_POLARITY_ZERO, GLINT_M4_FLAG_MVE_NOT_METER_LOCK, 0, 0
                )
                var cyc_gate_u16 = UInt16(total_verify_cycles & 0xFFFF)
                aggregate_and_seal_cycle_m4(
                    m_verify, committed_this_cyc, m_draft, bypass_env,
                    cyc_fold_h2d_b, cyc_plug_dma_b, cyc_plug_dma_descs, cyc_plug_dma_lines64,
                    cyc_gate_u16,
                    c_req, c_col_hit, c_union, c_pre_res, c_post_res, c_kse_miss, cyc_pruned_u64, cyc_m4_dma, cyc_m4_cond,
                )
                var c_fresh_h2d = cyc_fold_h2d_b + cyc_plug_dma_b + c_kse_miss

                sum_req_bytes += c_req
                sum_col_hit_bytes += c_col_hit
                sum_union_bytes += c_union
                sum_pre_res_bytes += c_pre_res
                sum_post_res_bytes += c_post_res
                sum_plug_dma_bytes += cyc_plug_dma_b
                sum_plug_kse_miss_bytes += c_kse_miss
                sum_fold_h2d_bytes += cyc_fold_h2d_b
                sum_fresh_h2d_bytes += c_fresh_h2d
                sum_m4_1_overhead_bits += cyc_m4_cond.overhead_structural_bits
                sum_m4_2_payload_bits += cyc_m4_cond.payload_useful_bits_moved
                sum_m4_3_sector_bits += cyc_m4_cond.physical_line_or_sector_bits
                sum_m4_4_speculative_bits += cyc_m4_cond.speculative_or_pruned_bits
                sum_m4_5_committed_bits += cyc_m4_cond.committed_bits_generated
                sum_m4_active_clocks += cyc_m4_cond.active_clocks_delta
                sum_m4_pruned_branches += cyc_pruned_u64

                var inter_hit = Float64(c_pre_res) / Float64(c_union) if c_union > 0 else 0.0
                var per_col_hit = Float64(c_col_hit) / Float64(c_req) if c_req > 0 else 0.0

                if jsonl_path != "":
                    jsonl_lines += (
                        String("{\"record_type\":\"cycle\",\"prompt\":") + String(pi)
                        + String(",\"cycle\":") + String(total_verify_cycles)
                        + String(",\"policy\":\"") + policy + String("\"")
                        + String(",\"regime\":") + String(split.regime)
                        + String(",\"m_verify\":") + String(m_verify)
                        + String(",\"committed_tokens\":") + String(committed_this_cyc)
                        + String(",\"bytes_stored_in\":") + String(c_req)
                        + String(",\"cycle_union_bytes_in\":") + String(c_union)
                        + String(",\"compute_repr_out\":\"fp32_on_fly_q4sym_x_srow_8x\"")
                        + String(",\"compute_repr_fp32_bytes_out\":") + String(c_req * 8)
                        + String(",\"pool_hit_rate\":") + String(inter_hit)
                        + String(",\"inter_cycle_slot_hit_rate\":") + String(inter_hit)
                        + String(",\"per_col_slot_hit_rate\":") + String(per_col_hit)
                        + String(",\"fold_h2d_bytes_per_cycle\":") + String(cyc_fold_h2d_b)
                        + String(",\"plug_dma_bytes_per_cycle\":") + String(cyc_plug_dma_b)
                        + String(",\"plug_kse_miss_bytes_per_cycle\":") + String(c_kse_miss)
                        + String(",\"pin_conflicts\":") + String(cyc_conflicts)
                        + String(",\"fresh_h2d_bytes_per_cycle\":") + String(c_fresh_h2d)
                        + String(",\"m4_schema\":\"") + GLINT_M4_SCHEMA_STR + String("\"")
                        + String(",\"m4_crc32c_hex\":\"") + format_hex_u32(cyc_m4_cond.record_crc32c) + String("\"")
                        + String(",\"m4_1_overhead_bits\":") + String(cyc_m4_cond.overhead_structural_bits)
                        + String(",\"m4_2_payload_bits\":") + String(cyc_m4_cond.payload_useful_bits_moved)
                        + String(",\"m4_3_sector_bits\":") + String(cyc_m4_cond.physical_line_or_sector_bits)
                        + String(",\"m4_4_speculative_bits\":") + String(cyc_m4_cond.speculative_or_pruned_bits)
                        + String(",\"m4_5_committed_bits\":") + String(cyc_m4_cond.committed_bits_generated)
                        + String(",\"m4_active_clocks_delta\":") + String(cyc_m4_cond.active_clocks_delta)
                        + String(",\"m4_atms_pruned_branches\":") + String(cyc_pruned_u64)
                        + String(",\"m4_dma_crc32c_hex\":\"") + format_hex_u32(cyc_m4_dma.record_crc32c) + String("\"")
                        + String(",\"m4_dma_1_overhead_bits\":") + String(cyc_m4_dma.overhead_structural_bits)
                        + String(",\"m4_dma_2_payload_bits\":") + String(cyc_m4_dma.payload_useful_bits_moved)
                        + String(",\"m4_dma_3_line_bits\":") + String(cyc_m4_dma.physical_line_or_sector_bits)
                        + String("}\n")
                    )

            decode_ns += Int(perf_counter_ns() - td0)

            # 3. Post-Timer Exact Multi-Layer KV Carried-Error & Velocity vs Full 100% RI-006 Reference
            var q_r = 0
            while q_r < prompt_span:
                var mr = 8 if q_r + 8 <= prompt_span else (prompt_span - q_r)
                for col in range(mr):
                    var qq = q_r + col
                    if qq < 64:
                        tok_host[col] = toks[pi * tok_stride + roll_off + qq]
                    else:
                        tok_host[col] = Int32(frc[pi * gen_steps + qq - 64]) if len(frc) > 0 else Int32(gen[pi * gen_steps + qq - 64])
                for i_lin in range(cfg.n_layers * 4):
                    var full_k = cfg.kin[i_lin & 3]
                    for col in range(mr):
                        nsel_cols_host[i_lin * MAX_K + col] = Int32(full_k)
                for col in range(mr):
                    w8pref_cols_host[col] = 0

                var ref_fb = Int64(0)
                var ref_db = Int64(0)
                var ref_ddescs = 0
                var ref_dlines = Int64(0)
                run_embed(mr, 0)
                run_all_layers(mr, q_r, False, False, True, True, True, 1, UInt32(0), Int32(-100), ref_fb, ref_db, ref_ddescs, ref_dlines)
                ks.synchronize()
                q_r += mr

            ks.enqueue_function(
                k_kv_vel, kvk, kvv, ref_kvk, ref_kvv, kv_rel_err_dev,
                Int32(cfg.nkv), Int32(cfg.hd), Int32(split.ctx_len), Int32(cfg.n_layers), Int32(ref_ctx_len), Int32(63),
                grid_dim=gen_steps, block_dim=256,
            )
            ks.synchronize()

            var prev_err = Float64(0.0)
            var prompt_max_err = Float64(0.0)
            var prompt_max_vel = Float64(0.0)
            for s_i in range(gen_steps):
                var e_cur = Float64(kv_rel_err_host[s_i])
                var vel = abs(e_cur - prev_err)
                prev_err = e_cur
                sum_kv_vel_err_all += vel
                if e_cur > prompt_max_err:
                    prompt_max_err = e_cur
                if vel > prompt_max_vel:
                    prompt_max_vel = vel
                if e_cur > max_kv_rel_err_all:
                    max_kv_rel_err_all = e_cur
                if vel > max_kv_vel_err_all:
                    max_kv_vel_err_all = vel

            if jsonl_path != "":
                jsonl_lines += (
                    String("{\"record_type\":\"prompt_kv\",\"prompt\":") + String(pi)
                    + String(",\"kv_rel_err_step0\":") + String(Float64(kv_rel_err_host[0]))
                    + String(",\"kv_rel_err_step31\":") + String(Float64(kv_rel_err_host[gen_steps - 1]))
                    + String(",\"kv_rel_err_max\":") + String(prompt_max_err)
                    + String(",\"kv_velocity_err_max\":") + String(prompt_max_vel)
                    + String("}\n")
                )
            print("wave2 prompt", pi + 1, "/", n_prompts, "done | cycles", total_verify_cycles, "| kv_rel_err_max", prompt_max_err, "| kv_vel_max", prompt_max_vel)

        for pi in range(n_prompts):
            var ml = String("MOJO_MARGIN prompt ") + String(pi) + String(" m100")
            for si in range(gen_steps):
                ml += String(" ") + String(Int(margs[pi * prompt_span + 63 + si] * 100.0))
            print(ml)
        for pi in range(n_prompts):
            var line = String("MOJO_ROLL prompt ") + String(pi) + String(" tokens")
            for si in range(gen_steps):
                line += String(" ") + String(gen[pi * gen_steps + si])
            print(line)

        var gen_toks = Float64(total_gen)
        var dec_s = Float64(decode_ns) / 1e9
        var pre_s = Float64(prefill_ns) / 1e9
        var tok_per_s = gen_toks / dec_s
        var ms_per_tok = dec_s * 1000.0 / gen_toks
        var tau = gen_toks / Float64(total_verify_cycles)
        var dpt = Float64(total_drafts) / gen_toks
        var alpha_emp = Float64(total_accepted_drafts) / Float64(total_drafts) if total_drafts > 0 else 0.0
        var inter_hit_all = Float64(sum_pre_res_bytes) / Float64(sum_union_bytes) if sum_union_bytes > 0 else 0.0
        var per_col_hit_all = Float64(sum_col_hit_bytes) / Float64(sum_req_bytes) if sum_req_bytes > 0 else 0.0
        var fold_h2d_per_cyc = Float64(sum_fold_h2d_bytes) / Float64(total_verify_cycles)
        var plug_dma_per_cyc = Float64(sum_plug_dma_bytes) / Float64(total_verify_cycles)
        var plug_kse_per_cyc = Float64(sum_plug_kse_miss_bytes) / Float64(total_verify_cycles)
        var fresh_h2d_per_cyc = Float64(sum_fresh_h2d_bytes) / Float64(total_verify_cycles)
        var mean_kv_vel = sum_kv_vel_err_all / gen_toks
        var pin_conflicts_total = Int(pin_conflicts_host[0])
        var summary_pruned_u32 = UInt32(0xFFFF_FFFF) if sum_m4_pruned_branches > UInt64(0xFFFF_FFFF) else UInt32(sum_m4_pruned_branches)
        var summary_pol = GLINT_M4_POLARITY_POS if sum_m4_5_committed_bits > UInt64(0) else GLINT_M4_POLARITY_ZERO
        var summary_flags = GLINT_M4_FLAG_MVE_NOT_METER_LOCK | GLINT_M4_FLAG_GPU_32B_SECTOR | GLINT_M4_CLOCK_GPU_SM_CLOCK64
        var summary_m4 = CausalBitLedgerRecord64(
            0, 0, 0, 0, 0, 0, GLINT_M4_HASH_COND_PLUG, 0, GLINT_M4_POLARITY_ZERO, GLINT_M4_FLAG_MVE_NOT_METER_LOCK, 0, 0
        )
        seal_and_parse_m4(
            sum_m4_1_overhead_bits,
            sum_m4_2_payload_bits,
            sum_m4_3_sector_bits,
            sum_m4_4_speculative_bits,
            sum_m4_5_committed_bits,
            sum_m4_active_clocks,
            GLINT_M4_HASH_COND_PLUG,
            UInt16(total_verify_cycles & 0xFFFF),
            summary_pol,
            summary_flags,
            summary_pruned_u32,
            summary_m4,
        )

        print(
            "MOJO_WAVE2_SUMMARY policy", policy,
            "regime", split.regime,
            "vram_cap_mib", split.vram_cap_mib,
            "fold_ring_slots", split.fold_ring_slots,
            "decode_ms_per_tok", ms_per_tok,
            "tok_per_s", tok_per_s,
            "tau", tau,
            "drafts_per_tok", dpt,
            "alpha", alpha_emp,
            "verify_cycles", total_verify_cycles,
            "early_stops", total_early_stops,
            "inter_cycle_slot_hit_rate", inter_hit_all,
            "per_col_slot_hit_rate", per_col_hit_all,
            "fold_h2d_MB_per_cycle", fold_h2d_per_cyc / 1e6,
            "plug_dma_MB_per_cycle", plug_dma_per_cyc / 1e6,
            "plug_kse_miss_MB_per_cycle", plug_kse_per_cyc / 1e6,
            "pin_conflicts", pin_conflicts_total,
            "fresh_h2d_MB_per_cycle", fresh_h2d_per_cyc / 1e6,
            "fresh_h2d_MB_per_tok", Float64(sum_fresh_h2d_bytes) / 1e6 / gen_toks,
            "m4_schema", GLINT_M4_SCHEMA_STR,
            "m4_crc32c_hex", format_hex_u32(summary_m4.record_crc32c),
            "m4_1_overhead_bits", sum_m4_1_overhead_bits,
            "m4_2_payload_bits", sum_m4_2_payload_bits,
            "m4_3_sector_bits", sum_m4_3_sector_bits,
            "m4_4_speculative_bits", sum_m4_4_speculative_bits,
            "m4_5_committed_bits", sum_m4_5_committed_bits,
            "m4_active_clocks_delta", sum_m4_active_clocks,
            "m4_atms_pruned_branches", sum_m4_pruned_branches,
            "kv_rel_err_max", max_kv_rel_err_all,
            "kv_velocity_err_mean", mean_kv_vel,
            "kv_velocity_err_max", max_kv_vel_err_all,
            "pool_MiB", arena.pool_total_mib,
            "attributable_vram_MiB", attrib_vram_mib,
            "peak_vram_MiB", peak_vram_mib,
            "prefill_s", pre_s,
            "memlock_mode", memlock_mode,
        )

        if jsonl_path != "":
            jsonl_lines += (
                String("{\"record_type\":\"run_summary\",\"policy\":\"") + policy + String("\"")
                + String(",\"arch\":\"") + cfg.arch_name + String("\"")
                + String(",\"regime\":") + String(split.regime)
                + String(",\"vram_cap_mib\":") + String(split.vram_cap_mib)
                + String(",\"fold_ring_slots\":") + String(split.fold_ring_slots)
                + String(",\"memlock_mode\":\"") + memlock_mode + String("\"")
                + String(",\"roll_offset\":") + String(roll_off)
                + String(",\"forced\":") + ("true" if len(frc) > 0 else "false")
                + String(",\"bytes_stored_in\":") + String(sum_req_bytes)
                + String(",\"compute_repr_out\":\"fp32_on_fly_q4sym_x_srow_8x\"")
                + String(",\"compute_repr_fp32_bytes_out\":") + String(sum_req_bytes * 8)
                + String(",\"pool_hit_rate\":") + String(inter_hit_all)
                + String(",\"inter_cycle_slot_hit_rate\":") + String(inter_hit_all)
                + String(",\"per_col_slot_hit_rate\":") + String(per_col_hit_all)
                + String(",\"fold_h2d_bytes_per_cycle\":") + String(Int64(fold_h2d_per_cyc))
                + String(",\"plug_dma_bytes_per_cycle\":") + String(Int64(plug_dma_per_cyc))
                + String(",\"plug_kse_miss_bytes_per_cycle\":") + String(Int64(plug_kse_per_cyc))
                + String(",\"pin_conflicts_total\":") + String(pin_conflicts_total)
                + String(",\"fresh_h2d_bytes_per_cycle\":") + String(Int64(fresh_h2d_per_cyc))
                + String(",\"m4_schema\":\"") + GLINT_M4_SCHEMA_STR + String("\"")
                + String(",\"m4_crc32c_hex\":\"") + format_hex_u32(summary_m4.record_crc32c) + String("\"")
                + String(",\"m4_1_overhead_bits\":") + String(sum_m4_1_overhead_bits)
                + String(",\"m4_2_payload_bits\":") + String(sum_m4_2_payload_bits)
                + String(",\"m4_3_sector_bits\":") + String(sum_m4_3_sector_bits)
                + String(",\"m4_4_speculative_bits\":") + String(sum_m4_4_speculative_bits)
                + String(",\"m4_5_committed_bits\":") + String(sum_m4_5_committed_bits)
                + String(",\"m4_active_clocks_delta\":") + String(sum_m4_active_clocks)
                + String(",\"m4_atms_pruned_branches\":") + String(sum_m4_pruned_branches)
                + String(",\"kv_velocity_err\":") + String(max_kv_vel_err_all)
                + String(",\"kv_velocity_err_mean\":") + String(mean_kv_vel)
                + String(",\"kv_rel_err_max\":") + String(max_kv_rel_err_all)
                + String(",\"pool_vram_mib\":") + String(arena.pool_total_mib)
                + String(",\"peak_vram_mib\":") + String(peak_vram_mib)
                + String(",\"attributable_vram_mib\":") + String(attrib_vram_mib)
                + String(",\"decode_ms_per_tok\":") + String(ms_per_tok)
                + String(",\"tok_per_s\":") + String(tok_per_s)
                + String(",\"tau\":") + String(tau)
                + String(",\"drafts_per_tok\":") + String(dpt)
                + String(",\"alpha\":") + String(alpha_emp)
                + String("}\n")
            )
            var jf = open(jsonl_path, "w")
            jf.write(jsonl_lines)

        print("MOJO_GLINT_SELECT_DECODE_DONE")

    _ = len(res_in_norm) + len(res_post_norm) + len(res_hk_u8) + len(res_sk_f) + len(res_srow_u8) + len(res_coll2_u8)
    _ = len(plugk_host) + len(layer_pack_host) + len(fold_ring_dev) + len(lm_chunk_dev)
    _ = emb_res_dev.unsafe_ptr()
    _ = lm_res_dev.unsafe_ptr()
    _ = fnorm_u8.unsafe_ptr()
    _ = emb_host_blob.nbytes + lm_host_blob.nbytes
    _ = fold_stage_hb.unsafe_ptr()
    _ = lm_stage_hb.unsafe_ptr()
    _ = kse_stage_hb.unsafe_ptr()
    _ = kse_stage_dev.unsafe_ptr()
    _ = sel_ch_host.unsafe_ptr()
    _ = sel_slot_host.unsafe_ptr()
    _ = sel_cnt_host.unsafe_ptr()
    _ = x_emb_host.unsafe_ptr()
    _ = x_emb_dev.unsafe_ptr()
    _ = arena_small_u8.unsafe_ptr()
    _ = arena_med_u8.unsafe_ptr()
    _ = arena_large_u8.unsafe_ptr()
    _ = slot_ctrl_dev.unsafe_ptr()
    _ = w8_bitset_dev.unsafe_ptr()
    _ = dma_stage_host.unsafe_ptr()
    _ = dma_stage_dev.unsafe_ptr()
    _ = dma_desc_host.unsafe_ptr()
    _ = dma_desc_dev.unsafe_ptr()
    _ = d0_miss_host.unsafe_ptr()
    _ = d0_cnt_host.unsafe_ptr()
    _ = miss_list_host.unsafe_ptr()
    _ = miss_list_dev.unsafe_ptr()
    _ = miss_cnt_host.unsafe_ptr()
    _ = miss_cnt_dev.unsafe_ptr()
    _ = sel_ch_dev.unsafe_ptr()
    _ = sel_slot_dev.unsafe_ptr()
    _ = sel_cnt_dev.unsafe_ptr()
    _ = union_flags_dev.unsafe_ptr()
    _ = pin_conflicts_host.unsafe_ptr()
    _ = cta_sel_stats_host.unsafe_ptr()
    _ = cta_patch_stats_host.unsafe_ptr()
    _ = gemv_clocks_host.unsafe_ptr()
    _ = m4_wire_host.unsafe_ptr()
    _ = nsel_cols_host.unsafe_ptr()
    _ = w8pref_cols_host.unsafe_ptr()
    _ = tok_host.unsafe_ptr()
    _ = tgt_host.unsafe_ptr()
    _ = v_loss_host.unsafe_ptr()
    _ = v_top1_host.unsafe_ptr()
    _ = v_mrg_host.unsafe_ptr()
    _ = draft_out_host.unsafe_ptr()
    _ = kvk.unsafe_ptr()
    _ = kvv.unsafe_ptr()
    _ = ref_kvk.unsafe_ptr()
    _ = ref_kvv.unsafe_ptr()
    _ = kv_rel_err_host.unsafe_ptr()
    _ = parent_b.unsafe_ptr()
    _ = t0b.unsafe_ptr()
    _ = ct.unsafe_ptr()
    _ = st.unsafe_ptr()
    _ = nsel_cols_dev.unsafe_ptr()
    _ = x.unsafe_ptr()
    _ = hbf.unsafe_ptr()
    _ = qkv.unsafe_ptr()
    _ = rp.unsafe_ptr()
    _ = attn.unsafe_ptr()
    _ = attnb.unsafe_ptr()
    _ = att_pm.unsafe_ptr()
    _ = att_pd.unsafe_ptr()
    _ = att_pa.unsafe_ptr()
    _ = proj.unsafe_ptr()
    _ = gu.unsafe_ptr()
    _ = act.unsafe_ptr()
    _ = actb.unsafe_ptr()
    _ = down.unsafe_ptr()
    _ = lg.unsafe_ptr()
    _ = part_g.unsafe_ptr()
    _ = part_buf.unsafe_ptr()
    ks.synchronize()
    fold_dma_ctx.synchronize()
    ctx.synchronize()
    if exit_code_at_end != 0:
        exit(exit_code_at_end)
