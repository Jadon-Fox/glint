# Project 7 GLINT Draft-Verify decoder (Base 1 Arena spine: RI-004 + RI-001 + QSpec KV-overwrite + RI-002 + RI-003 ring).
# Derived from p7_glint_lean.mojo with strict per-column reduction-tree invariance (0.0 ULP drift vs sequential k=1 full-plug):
#   1. T2 (RI-004 Column-Invariant Multi-Position Verify): verifies m in 1..MAX_K consecutive positions in one pass, sharing
#      unfolded layer plug weights (streamed once per linear via zero-SM hardware DMA into a bounded VRAM ring) and resident
#      fold/embedding weights across up to BCOL=8 columns per tile while preserving the exact k=1 per-column GEMV (ksg=24/32)
#      and plug-correction (KS=8) summation order.
#   2. T3a + T3a-kv + T3b (RI-001 Self-Speculative Prefix Commit + Verifier KV-Overwrite + RI-002 Fold-Margin Draft-Stop):
#      resident 4-bit fold drafts up to GLINT_DRAFT_K tokens (stopping early when fold margin x100 < GLINT_STOP_M100), then
#      runs the (m_draft + 1)-column full-plug verify pass, overwrites canonical KV rows with the verifier's own K/V projections
#      before causal attention, and commits the greedy accepted prefix + bonus/correction token.
#
# Build (inside 40-Runtime-Deps):
#   mojo build -I mojo -o /home/workspace/reports/glint_research_intake_20261211/mojo_verify/p7_glint_draft_verify mojo/p7_glint_draft_verify.mojo
# Usage (CLI-compatible with p7_glint_lean):
#   GLINT_EPHEMERAL=2 ./p7_glint_draft_verify PIN MODEL_DIR ARTIFACTS_DIR STEPS 100 0 MODE 0 0 0
# Key env controls:
#   GLINT_VERIFY_K=1|4|8         Multi-position verify width when GLINT_DRAFT_K=0 (T2 teacher-forced / k=1 sequential ref).
#   GLINT_DRAFT_K=0|4|8|16       Max fold draft tokens per cycle (0 = verify-only mode; >0 = free-running Draft-Verify).
#   GLINT_STOP_M100=0|25|50|75   Fold logit margin x100 early draft-stop threshold (0 = fixed-k drafting).
#   GLINT_PREFILL_K=8            Multi-position full-plug batch width for known prompt prefill tokens (q = 0..62).
#   GLINT_RING_LAYERS=2..32      Bounded VRAM ring capacity in layers (default 10 = 503.3 MB <= 512 MB; 2 = 100.7 MB).
#   GLINT_PRESTAGE_LAYERS=0..32  Layers asynchronously DMA-prestaged into the ring during T_draft (default 0; <= RING_LAYERS).
#   GLINT_ROLL_OFFSET=0|32|64    Prompt set offset (0 = Set A, 32 = Set C, 64 = Set B).
#   GLINT_FORCE_FILE=path        Optional 12*32 forced-token file for teacher-forced T2 / forced teacher landing evaluation.
#   GLINT_MARGIN=1               Emit MOJO_MARGIN prompt lines (automatically enabled when GLINT_DRAFT_K > 0 or verify mode).

from std.math import ceildiv, exp, log, sqrt, rsqrt, cos, sin, pow
from std.sys import argv
from std.os import getenv
from std.time import perf_counter_ns
from std.gpu import global_idx, thread_idx, block_idx
from std.gpu.primitives import warp
from std.memory import stack_allocation
from max.gpu.sync import barrier
from max.gpu.memory import AddressSpace
from max.gpu.host import DeviceContext, DeviceBuffer
from p7_safetensors import parse_header, STEntry
from p7_forward import bf16r, read_range
from p7_glint_gemv_km import glint_gemv_km_u, gemv_km_combine, GTB
from p7_select_device import transpose_scales, KS

comptime CTX = 2048
comptime NT = CTX - 1
comptime H = 3072
comptime INTER = 8192
comptime NQ = 24
comptime NKV = 8
comptime HD = 128
comptime ROT = 96
comptime QKV = 5120
comptime V = 200064
comptime LAYERS = 32
comptime NCH = 8
comptime EPS = Float32(1e-5)
comptime SCALE = Float32(1.1902380714238083)

comptime MAX_K = 20
comptime BCOL = 8
comptime KSL_MAX = 256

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

def make_tables[
    co: ImmOrigin, po: ImmOrigin, to: MutOrigin, dq: MutOrigin
](cells: ImmPointer[Float32, co], parent: ImmPointer[Float32, po], t0: MutPointer[Float32, to], dlt: MutPointer[Float32, dq]):
    var i = global_idx.x
    if i >= 256:
        return
    var h = i // 16
    t0[unsafe_offset=i] = parent[unsafe_offset=h]
    dlt[unsafe_offset=i] = cells[unsafe_offset=i] - parent[unsafe_offset=h]

# Multi-column embed gather: tok[0..m-1] -> x[0..m*H-1]. Launch: grid_dim=ceildiv(m * H, 256), block_dim=256.
def embed_gather_m[
    eo: ImmOrigin, to: ImmOrigin, xo: MutOrigin
](emb: ImmPointer[BFloat16, eo], tok: ImmPointer[Int32, to], x: MutPointer[Float32, xo], m: Int32):
    var i = global_idx.x
    if i >= Int(m) * H:
        return
    var col = i // H
    var d = i % H
    x[unsafe_offset=i] = emb[unsafe_offset=Int(tok[unsafe_offset=col]) * H + d].cast[DType.float32]()

# Multi-column RMSNorm with exact 256-thread tree per column. Launch: grid_dim=m, block_dim=256.
def rms_norm_block_m[
    xo: ImmOrigin, wo: ImmOrigin, oo: MutOrigin
](x: ImmPointer[Float32, xo], w: ImmPointer[BFloat16, wo], dst: MutPointer[BFloat16, oo]):
    var col = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var base = col * H
    var red = stack_allocation[256, Float32, address_space=AddressSpace.SHARED]()
    var ss = Float32(0)
    for i in range(tid, H, 256):
        var v = x[unsafe_offset=base + i]
        ss += v * v
    red[unsafe_offset=tid] = ss
    barrier()
    comptime for step in range(8):
        comptime off = 128 >> step
        if tid < off:
            red[unsafe_offset=tid] = red[unsafe_offset=tid] + red[unsafe_offset=tid + off]
        barrier()
    var rs = rsqrt(red[unsafe_offset=0] / Float32(H) + EPS)
    for i in range(tid, H, 256):
        var n = bf16r(x[unsafe_offset=base + i] * rs)
        dst[unsafe_offset=base + i] = (n * w[unsafe_offset=i].cast[DType.float32]()).cast[DType.bfloat16]()

# Multi-column RoPE for consecutive positions q_base + col (col in 0..m-1). Launch: grid_dim=ceildiv(m * QKV, 256), block_dim=256.
def rope_m[
    io: ImmOrigin, co: ImmOrigin, so: ImmOrigin, oo: MutOrigin
](qkv: ImmPointer[Float32, io], cst: ImmPointer[Float32, co], snt: ImmPointer[Float32, so], dst: MutPointer[Float32, oo], q_base: Int32, m: Int32):
    var idx = global_idx.x
    if idx >= Int(m) * QKV:
        return
    var d = idx % HD
    var head = (idx // HD) % (NQ + 2 * NKV)
    var col = idx // QKV
    var base = col * QKV + head * HD
    if head >= NQ + NKV or d >= ROT:
        dst[unsafe_offset=idx] = bf16r(qkv[unsafe_offset=idx])
        return
    var i = d % (ROT // 2)
    var q = Int(q_base) + col
    var cs = cst[unsafe_offset=q * (ROT // 2) + i]
    var sn = snt[unsafe_offset=q * (ROT // 2) + i]
    if d < ROT // 2:
        var x0 = bf16r(qkv[unsafe_offset=base + d])
        var x1 = bf16r(qkv[unsafe_offset=base + d + ROT // 2])
        dst[unsafe_offset=idx] = bf16r(bf16r(x0 * cs) - bf16r(x1 * sn))
    else:
        var x0 = bf16r(qkv[unsafe_offset=base + d - ROT // 2])
        var x1 = bf16r(qkv[unsafe_offset=base + d])
        dst[unsafe_offset=idx] = bf16r(bf16r(x1 * cs) + bf16r(x0 * sn))

# Multi-column KV-cache write/overwrite at positions q_base + col (col in 0..m-1).
# Launch: grid_dim=ceildiv(m * NKV * HD, 256), block_dim=256.
def kv_write_m[
    ro: ImmOrigin, ko: MutOrigin, vo: MutOrigin
](rotated: ImmPointer[Float32, ro], cache_k: MutPointer[Float32, ko], cache_v: MutPointer[Float32, vo], q_base: Int32, m: Int32):
    var idx = global_idx.x
    var stride = NKV * HD
    if idx >= Int(m) * stride:
        return
    var col = idx // stride
    var i = idx - col * stride
    var dst = (Int(q_base) + col) * stride + i
    var src = col * QKV
    cache_k[unsafe_offset=dst] = rotated[unsafe_offset=src + NQ * HD + i]
    cache_v[unsafe_offset=dst] = rotated[unsafe_offset=src + (NQ + NKV) * HD + i]

# Multi-column causal split attention: column col attends over 0 .. (q_base + col) with exact NCH=8, 4-warp tree.
# Launch A: grid_dim=(NCH, NQ, m), block_dim=128.
def attention_split_partial_m[
    ro: ImmOrigin, ko: ImmOrigin, vo: ImmOrigin, mo: MutOrigin, do: MutOrigin, ao: MutOrigin
](
    rotated: ImmPointer[Float32, ro],
    cache_k: ImmPointer[Float32, ko],
    cache_v: ImmPointer[Float32, vo],
    pm: MutPointer[Float32, mo],
    pd: MutPointer[Float32, do],
    pacc: MutPointer[Float32, ao],
    q_base: Int32,
):
    var c = Int(block_idx.x)
    var hq = Int(block_idx.y)
    var col = Int(block_idx.z)
    var tid = Int(thread_idx.x)
    var lane = tid & 31
    var w = tid >> 5
    var hkv = hq // 3
    var npos = Int(q_base) + col + 1
    var ch = (npos + NCH - 1) // NCH
    var lo = c * ch
    var hi = lo + ch
    if hi > npos:
        hi = npos
    var isc = Float32(1) / sqrt(Float32(HD))
    var rbase = col * QKV + hq * HD + lane * 4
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
        var base = (tk * NKV + hkv) * HD + lane * 4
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
    sa[unsafe_offset=w * HD + lane * 4] = a0
    sa[unsafe_offset=w * HD + lane * 4 + 1] = a1
    sa[unsafe_offset=w * HD + lane * 4 + 2] = a2
    sa[unsafe_offset=w * HD + lane * 4 + 3] = a3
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
        aa += sa[unsafe_offset=j * HD + tid] * f
    var slot = (col * NQ + hq) * NCH + c
    pacc[unsafe_offset=slot * HD + tid] = aa
    if tid == 0:
        pm[unsafe_offset=slot] = mm
        pd[unsafe_offset=slot] = dd

# Launch B: grid_dim=(NQ, m), block_dim=128.
def attention_split_combine_m[
    mo: ImmOrigin, do: ImmOrigin, ao: ImmOrigin, so: MutOrigin, bo: MutOrigin
](
    pm: ImmPointer[Float32, mo],
    pd: ImmPointer[Float32, do],
    pacc: ImmPointer[Float32, ao],
    dst: MutPointer[Float32, so],
    out_bf16: MutPointer[BFloat16, bo],
):
    var hq = Int(block_idx.x)
    var col = Int(block_idx.y)
    var d = Int(thread_idx.x)
    var sbase = (col * NQ + hq) * NCH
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
        aa += pacc[unsafe_offset=(sbase + j) * HD + d] * f
    var o = aa / dd if dd > Float32(0) else Float32(0)
    var obase = (col * NQ + hq) * HD + d
    dst[unsafe_offset=obase] = o
    out_bf16[unsafe_offset=obase] = o.cast[DType.bfloat16]()

def residual_add_m[
    ro: ImmOrigin, xo: MutOrigin
](res: ImmPointer[Float32, ro], x: MutPointer[Float32, xo], m: Int32):
    var i = global_idx.x
    if i >= Int(m) * H:
        return
    x[unsafe_offset=i] = bf16r(x[unsafe_offset=i] + bf16r(res[unsafe_offset=i]))

def swiglu_m[
    go: ImmOrigin, fo: MutOrigin, bo: MutOrigin
](gu: ImmPointer[Float32, go], dst: MutPointer[Float32, fo], dstb: MutPointer[BFloat16, bo], m: Int32):
    var idx = global_idx.x
    if idx >= Int(m) * INTER:
        return
    var col = idx // INTER
    var i = idx - col * INTER
    var g = bf16r(gu[unsafe_offset=col * 2 * INTER + i])
    var u = bf16r(gu[unsafe_offset=col * 2 * INTER + INTER + i])
    var silu = bf16r(g / (Float32(1) + exp(-g)))
    var val = bf16r(silu * u)
    dst[unsafe_offset=idx] = val
    dstb[unsafe_offset=idx] = val.cast[DType.bfloat16]()

# Column-invariant multi-position K-major fold GEMV (RI-004):
# Reads hole_k and scales_k ONCE per tile of up to BCOL=8 columns; each column executes the exact per-slice sequential
# accumulation of glint_gemv_km. Launch: grid_dim=(ceildiv(n // 8, GTB), ksg, ceildiv(m, BCOL)), block_dim=GTB (64).
def glint_gemv_km_m[
    ho: ImmOrigin, so: ImmOrigin, to: ImmOrigin, xo: ImmOrigin, po: MutOrigin
](
    hole_k: ImmPointer[UInt32, ho],
    scales_k: ImmPointer[Float32, so],
    cells: ImmPointer[Float32, to],
    x: ImmPointer[BFloat16, xo],
    part: MutPointer[Float32, po],
    n: Int32, kdim: Int32, ksg: Int32, m: Int32,
):
    var tid = Int(thread_idx.x)
    var lane = tid & 31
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
        tabr[unsafe_offset=i] = cells[unsafe_offset=(i // 32) * 16]
    comptime for col in range(BCOL):
        var gcol = col0 + col
        if gcol < mm:
            for i in range(tid, kslice, GTB):
                xs[unsafe_offset=col * KSL_MAX + i] = x[unsafe_offset=gcol * kk + c0 + i].cast[DType.float32]()
        else:
            for i in range(tid, kslice, GTB):
                xs[unsafe_offset=col * KSL_MAX + i] = Float32(0)
    barrier()
    if w >= nw:
        return
    var acc = SIMD[DType.float32, 64](0)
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

# Per-column slice combine in exact ascending slice order s = 0..ksg-1. Launch: grid_dim=(ceildiv(n, 128), m), block_dim=128.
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

# Column-invariant multi-position 100%-plug correction (RI-004):
# At 100% plug, select_topk selects all channels 0..kdim-1 in ascending order and splits into KS=8 chunks of chunk = kdim // 8
# (384 for H=3072, 1024 for INTER=8192). Each thread owns R=4 output rows across up to BCOL=8 columns, reading hole_k, stage
# (plug), and scales_k ONCE per tile while executing the exact per-column KS=8 chunk accumulation of apply_corr_ksc.
# Launch: grid_dim=(n // (4 * 128), KS, ceildiv(m, BCOL)), block_dim=128.
def apply_corr_full_m[
    ho: ImmOrigin, so: ImmOrigin, dt: ImmOrigin, xo: ImmOrigin, go: ImmOrigin, po: MutOrigin
](
    hole_k: ImmPointer[UInt8, ho],
    scales_k: ImmPointer[Float32, so],
    delta: ImmPointer[Float32, dt],
    x: ImmPointer[BFloat16, xo],
    stage: ImmPointer[UInt8, go],
    part: MutPointer[Float32, po],
    n: Int32, kdim: Int32, m: Int32,
):
    var tbl = stack_allocation[256, Float32, address_space=AddressSpace.SHARED]()
    var xs_sh = stack_allocation[BCOL * 1024, Float32, address_space=AddressSpace.SHARED]()
    var tid = Int(thread_idx.x)
    for j in range(tid, 256, 128):
        tbl[unsafe_offset=j] = delta[unsafe_offset=j]
    var nn = Int(n)
    var kk = Int(kdim)
    var mm = Int(m)
    var s = Int(block_idx.y)
    var col0 = Int(block_idx.z) * BCOL
    var chunk = (kk + KS - 1) // KS
    var lo = s * chunk
    var hi = lo + chunk
    if hi > kk:
        hi = kk
    var clen = hi - lo
    comptime for col in range(BCOL):
        var gcol = col0 + col
        if gcol < mm:
            for i in range(tid, clen, 128):
                xs_sh[unsafe_offset=col * 1024 + i] = x[unsafe_offset=gcol * kk + lo + i].cast[DType.float32]()
        else:
            for i in range(tid, clen, 128):
                xs_sh[unsafe_offset=col * 1024 + i] = Float32(0)
    barrier()
    var r0 = Int(global_idx.x) * 4
    if r0 >= nn:
        return
    var half = nn // 2
    var acc = SIMD[DType.float32, 32](0)
    for c in range(lo, hi):
        var xoff = c - lo
        var xv = SIMD[DType.float32, BCOL](0)
        comptime for col in range(BCOL):
            xv[col] = xs_sh[unsafe_offset=col * 1024 + xoff]
        var hb = hole_k.unsafe_offset(c * half + (r0 >> 1)).unsafe_load[width=2, alignment=2]()
        var pb = stage.unsafe_offset(c * half + (r0 >> 1)).unsafe_load[width=2, alignment=2]()
        var sc = scales_k.unsafe_offset((c >> 6) * nn + r0).unsafe_load[width=4, alignment=16]()
        comptime for k in range(4):
            var h = Int((hb[k >> 1] >> UInt8(4 * (k & 1))) & UInt8(15))
            var p = Int((pb[k >> 1] >> UInt8(4 * (k & 1))) & UInt8(15))
            var ws = tbl[unsafe_offset=h * 16 + p] * sc[k]
            comptime for col in range(BCOL):
                acc[col * 4 + k] += ws * xv[col]
    var stride_col = KS * nn
    comptime for col in range(BCOL):
        var gcol = col0 + col
        if gcol < mm:
            var dst = gcol * stride_col + s * nn + r0
            part.unsafe_offset(dst).unsafe_store[alignment=16](acc.slice[4, offset = col * 4]())

# Per-column KS=8 combine in exact ascending s = 0..7 order + add into y. Launch: grid_dim=(ceildiv(n, 128), m), block_dim=128.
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

# Multi-column tied-embedding logits (reads 1.23 GB embedding ONCE per tile of up to BCOL=8 columns; exact 32-lane warp sum).
# Launch: grid_dim=(ceildiv(V, 4), ceildiv(m, BCOL)), block_dim=128.
def logits_warp_m[
    xo: ImmOrigin, eo: ImmOrigin, lo: MutOrigin
](hidden: ImmPointer[BFloat16, xo], emb: ImmPointer[BFloat16, eo], logits: MutPointer[Float32, lo], m: Int32):
    var tid = Int(thread_idx.x)
    var lane = tid & 31
    var wid = tid >> 5
    var v = Int(block_idx.x) * 4 + wid
    var col0 = Int(block_idx.y) * BCOL
    var mm = Int(m)
    var red = stack_allocation[BCOL * 128, Float32, address_space=AddressSpace.SHARED]()
    var acc = SIMD[DType.float32, BCOL](0)
    if v < V:
        var ebase = v * H
        for k in range(lane, H, 32):
            var ev = emb[unsafe_offset=ebase + k].cast[DType.float32]()
            comptime for col in range(BCOL):
                var gcol = col0 + col
                if gcol < mm:
                    acc[col] += hidden[unsafe_offset=gcol * H + k].cast[DType.float32]() * ev
    comptime for col in range(BCOL):
        red[unsafe_offset=col * 128 + tid] = acc[col]
    barrier()
    if lane == 0 and v < V:
        comptime for col in range(BCOL):
            var gcol = col0 + col
            if gcol < mm:
                var s = Float32(0)
                var rbase = col * 128 + wid * 32
                for j in range(32):
                    s += red[unsafe_offset=rbase + j]
                logits[unsafe_offset=gcol * V + v] = s

# Multi-column cross-entropy + argmax (exact 256-thread tree, lowest index wins ties). Launch: grid_dim=m, block_dim=256.
def ce_argmax_block_m[
    lo: ImmOrigin, to: ImmOrigin, so: MutOrigin, io: MutOrigin
](lg: ImmPointer[Float32, lo], tgt: ImmPointer[Int32, to], loss: MutPointer[Float32, so], top1: MutPointer[Int32, io]):
    var col = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var lbase = col * V
    var rmx = stack_allocation[256, Float32, address_space=AddressSpace.SHARED]()
    var rmi = stack_allocation[256, Int32, address_space=AddressSpace.SHARED]()
    var mx = Float32(-1e30)
    var mi = Int32(V)
    for v in range(tid, V, 256):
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
    for v in range(tid, V, 256):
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

# Multi-column top1 - top2 bf16 logit margin. Launch: grid_dim=m, block_dim=256.
def margin_block_m[
    lo: ImmOrigin, io: ImmOrigin, mo: MutOrigin
](lg: ImmPointer[Float32, lo], top1: ImmPointer[Int32, io], gap: MutPointer[Float32, mo]):
    var col = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var lbase = col * V
    var rmx = stack_allocation[256, Float32, address_space=AddressSpace.SHARED]()
    var t = Int(top1[unsafe_offset=col])
    var mx = Float32(-1e30)
    for v in range(tid, V, 256):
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

# Fast 1-column draft argmax + optional margin writing directly to next tok slot and mapped host buffer (zero ctx.stream touch).
# Launch: grid_dim=1, block_dim=256.
def draft_argmax_margin[
    lo: ImmOrigin, to: MutOrigin, ho: MutOrigin
](lg: ImmPointer[Float32, lo], next_tok: MutPointer[Int32, to], host_out: MutPointer[Int32, ho], next_idx: Int32, need_margin: Int32):
    var tid = Int(thread_idx.x)
    var rmx = stack_allocation[256, Float32, address_space=AddressSpace.SHARED]()
    var rmi = stack_allocation[256, Int32, address_space=AddressSpace.SHARED]()
    var mx = Float32(-1e30)
    var mi = Int32(V)
    for v in range(tid, V, 256):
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
    var m100 = Int32(1000000)
    if Int(need_margin) != 0:
        var mx2 = Float32(-1e30)
        for v in range(tid, V, 256):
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
            m100 = Int32(Int(Float64(gap) * 100.0))
    if tid == 0:
        next_tok[unsafe_offset=Int(next_idx)] = gmi
        host_out[unsafe_offset=0] = gmi
        host_out[unsafe_offset=1] = m100

def parse_uint(s: String, what: String) raises -> Int:
    var v = 0
    for b in s.as_bytes():
        if b < 48 or b > 57:
            raise Error(what + " must be a decimal integer")
        v = v * 10 + Int(b) - 48
    return v

def parse_ints(text: String) -> List[Int]:
    var vals = List[Int]()
    var cur = 0
    var have = False
    for b in text.as_bytes():
        if b >= 48 and b <= 57:
            cur = cur * 10 + Int(b) - 48
            have = True
        elif have:
            vals.append(cur)
            cur = 0
            have = False
    if have:
        vals.append(cur)
    return vals^

def sort_f64(mut arr: List[Float64]):
    var n = len(arr)
    for i in range(1, n):
        var key = arr[i]
        var j = i - 1
        while j >= 0 and arr[j] > key:
            arr[j + 1] = arr[j]
            j -= 1
        arr[j + 1] = key

def main() raises:
    var args = argv()
    if len(args) < 4:
        raise Error("Usage: p7_glint_draft_verify PIN MODEL_DIR ARTIFACTS_DIR [steps] [percent=100] 0 [mode] 0 0 0")
    if getenv("GLINT_EPHEMERAL", "2") != "2":
        raise Error("p7_glint_draft_verify requires GLINT_EPHEMERAL=2")
    var pin_dir = String(args[1])
    var pin_path = pin_dir + "/model-00001-of-00002.safetensors"
    var pin_path2 = pin_dir + "/model-00002-of-00002.safetensors"
    var model_dir = String(args[2])
    var art_dir = String(args[3])
    var steps = 1
    if len(args) > 4:
        steps = parse_uint(String(args[4]), "steps")
    if steps < 1 or steps > NT:
        raise Error("steps outside 1..2047")
    var pct = 100
    if len(args) > 5:
        pct = parse_uint(String(args[5]), "percent")
    if pct != 100:
        raise Error("p7_glint_draft_verify implements the 100%-plug verifier spine; pass percent=100")
    var roll = len(args) > 7 and "roll" in String(args[7])
    if roll:
        steps = 12 * 95

    var verify_k = parse_uint(getenv("GLINT_VERIFY_K", "1"), "GLINT_VERIFY_K")
    var draft_k = parse_uint(getenv("GLINT_DRAFT_K", "0"), "GLINT_DRAFT_K")
    var stop_m100 = parse_uint(getenv("GLINT_STOP_M100", "0"), "GLINT_STOP_M100")
    var prefill_k = parse_uint(getenv("GLINT_PREFILL_K", "8"), "GLINT_PREFILL_K")
    var ring_layers = parse_uint(getenv("GLINT_RING_LAYERS", "10"), "GLINT_RING_LAYERS")
    var prestage_layers = parse_uint(getenv("GLINT_PRESTAGE_LAYERS", "0"), "GLINT_PRESTAGE_LAYERS")
    var roll_off = parse_uint(getenv("GLINT_ROLL_OFFSET", "0"), "GLINT_ROLL_OFFSET")
    var mrg_on = getenv("GLINT_MARGIN", "1") == "1" or draft_k > 0

    if verify_k < 1 or verify_k >= MAX_K:
        raise Error("GLINT_VERIFY_K outside 1..19")
    if draft_k >= MAX_K:
        raise Error("GLINT_DRAFT_K + 1 must be <= MAX_K (20)")
    if prefill_k < 1 or prefill_k >= MAX_K:
        raise Error("GLINT_PREFILL_K outside 1..19")
    if ring_layers < 2 or ring_layers > LAYERS:
        raise Error("GLINT_RING_LAYERS must be 2..32")
    if prestage_layers > ring_layers:
        raise Error("GLINT_PRESTAGE_LAYERS cannot exceed GLINT_RING_LAYERS")

    var frc = List[Int]()
    var frcp = getenv("GLINT_FORCE_FILE", "")
    if frcp != "":
        frc = parse_ints(open(frcp, "r").read())
        if len(frc) != 12 * 32:
            raise Error("GLINT_FORCE_FILE must hold 12*32 integers")
    if draft_k == 0 and verify_k > 1 and roll and len(frc) == 0:
        raise Error("GLINT_VERIFY_K > 1 without GLINT_DRAFT_K requires GLINT_FORCE_FILE in rollout mode")

    var ctx = DeviceContext()
    var toks_i = parse_ints(open(art_dir + "/eval_tokens_2048.txt", "r").read())
    if len(toks_i) != CTX:
        raise Error("expected 2048 pinned eval tokens")
    var toks = List[Int32]()
    for t in toks_i:
        toks.append(Int32(t))
    var ob = open(art_dir + "/oracle_top1_2048.bin", "r").read_bytes()
    if len(ob) != NT * 4:
        raise Error("oracle_top1_2048.bin length mismatch")

    def read_header(path: String) raises -> Tuple[List[STEntry], Int]:
        var f = open(path, "r")
        var h8 = f.read_bytes(8)
        var hl = 0
        for k in range(8):
            hl |= Int(h8[k]) << (8 * k)
        var hb = f.read_bytes(hl)
        return (parse_header(Span(hb)), 8 + hl)

    var pin_h = read_header(pin_path)
    var pin_h2 = read_header(pin_path2)
    var s1_path = model_dir + "/model-00001-of-00002.safetensors"
    var s2_path = model_dir + "/model-00002-of-00002.safetensors"
    var s1_h = read_header(s1_path)
    var s2_h = read_header(s2_path)

    def find_entry(hd: Tuple[List[STEntry], Int], name: String) -> Int:
        for i in range(len(hd[0])):
            if hd[0][i].name == name:
                return i
        return -1

    def load_u8(ctx: DeviceContext, path: String, hd: Tuple[List[STEntry], Int], name: String) raises -> type_of(ctx.enqueue_create_buffer[DType.uint8](1)):
        var ix = find_entry(hd, name)
        if ix < 0:
            raise Error("missing tensor " + name + " in " + path)
        var e = hd[0][ix].copy()
        var n = e.end - e.begin
        var bytes = read_range(path, hd[1] + e.begin, n)
        var host = ctx.enqueue_create_host_buffer[DType.uint8](n)
        for i in range(n):
            host[i] = bytes[i]
        var dev = ctx.enqueue_create_buffer[DType.uint8](n)
        ctx.enqueue_copy(dst_buf=dev, src_buf=host)
        ctx.synchronize()
        return dev^

    def bf16_from(ctx: DeviceContext, name: String, h1: Tuple[List[STEntry], Int], h2: Tuple[List[STEntry], Int], p1: String, p2: String) raises -> type_of(ctx.enqueue_create_buffer[DType.uint8](1)):
        if find_entry(h1, name) >= 0:
            return load_u8(ctx, p1, h1, name)
        return load_u8(ctx, p2, h2, name)

    def load_glint(
        ctx: DeviceContext, name: String, expected: Int, dtype: String,
        h1: Tuple[List[STEntry], Int], h2: Tuple[List[STEntry], Int],
        p1: String, p2: String
    ) raises -> type_of(ctx.enqueue_create_buffer[DType.uint8](1)):
        if find_entry(h1, name) >= 0:
            var e = h1[0][find_entry(h1, name)].copy()
            if e.dtype != dtype or e.end - e.begin != expected:
                raise Error("invalid GLINT tensor format " + name)
            return load_u8(ctx, p1, h1, name)
        if find_entry(h2, name) >= 0:
            var e = h2[0][find_entry(h2, name)].copy()
            if e.dtype != dtype or e.end - e.begin != expected:
                raise Error("invalid GLINT tensor format " + name)
            return load_u8(ctx, p2, h2, name)
        raise Error("missing GLINT tensor " + name)

    def load_glint_host(
        ctx: DeviceContext, name: String, expected: Int, dtype: String,
        h1: Tuple[List[STEntry], Int], h2: Tuple[List[STEntry], Int],
        p1: String, p2: String
    ) raises -> type_of(ctx.enqueue_create_host_buffer[DType.uint8](1)):
        var ix1 = find_entry(h1, name)
        var ix2 = find_entry(h2, name)
        var ent: STEntry
        var path: String
        var offset: Int
        if ix1 >= 0:
            ent = h1[0][ix1].copy()
            path = p1
            offset = h1[1]
        elif ix2 >= 0:
            ent = h2[0][ix2].copy()
            path = p2
            offset = h2[1]
        else:
            raise Error("missing host plug " + name)
        if ent.dtype != dtype or ent.end - ent.begin != expected:
            raise Error("invalid host plug layout " + name)
        var data = read_range(path, offset + ent.begin, expected)
        var buf = ctx.enqueue_create_host_buffer[DType.uint8](expected)
        for i in range(expected):
            buf[i] = data[i]
        return buf^

    var load_t0 = perf_counter_ns()
    var k_tr = ctx.compile_function[transpose_plug[ImmUntrackedOrigin, MutUntrackedOrigin]]()
    var k_trs = ctx.compile_function[transpose_scales[ImmUntrackedOrigin, MutUntrackedOrigin]]()
    var hk_u8 = List[type_of(ctx.enqueue_create_buffer[DType.uint8](1))]()
    var sk_f = List[type_of(ctx.enqueue_create_buffer[DType.float32](1))]()
    var emb_u8 = bf16_from(ctx, "model.embed_tokens.weight", s1_h, s2_h, s1_path, s2_path)
    var fnorm_u8 = bf16_from(ctx, "model.norm.weight", s1_h, s2_h, s1_path, s2_path)
    var in_norm = List[type_of(ctx.enqueue_create_buffer[DType.uint8](1))]()
    var post_norm = List[type_of(ctx.enqueue_create_buffer[DType.uint8](1))]()
    var plugk_host = List[type_of(ctx.enqueue_create_host_buffer[DType.uint8](1))]()
    var names: List[String] = ["self_attn.qkv_proj", "self_attn.o_proj", "mlp.gate_up_proj", "mlp.down_proj"]
    var kin: List[Int] = [H, H, H, INTER]
    var nout: List[Int] = [QKV, H, 2 * INTER, H]
    var splits_c: List[Int] = [24, 24, 24, 32]

    for l in range(LAYERS):
        in_norm.append(bf16_from(ctx, "model.layers." + String(l) + ".input_layernorm.weight", s1_h, s2_h, s1_path, s2_path))
        post_norm.append(bf16_from(ctx, "model.layers." + String(l) + ".post_attention_layernorm.weight", s1_h, s2_h, s1_path, s2_path))
        for j in range(4):
            var nm = "model.layers." + String(l) + "." + names[j] + ".weight"
            var nbytes = nout[j] * kin[j] // 2
            var rm_h = load_glint(ctx, nm, nbytes, "U8", pin_h, pin_h2, pin_path, pin_path2)
            var rm_s = load_glint(ctx, nm + ".absmax", nout[j] * kin[j] // 64 * 4, "F32", pin_h, pin_h2, pin_path, pin_path2)
            var rm_sv = DeviceBuffer[DType.float32](ctx, rm_s.unsafe_ptr().unsafe_bitcast[Float32](), nout[j] * kin[j] // 64, owning=False)
            var hb0 = ctx.enqueue_create_buffer[DType.uint8](nbytes)
            var sb0 = ctx.enqueue_create_buffer[DType.float32](nout[j] * kin[j] // 64)
            ctx.enqueue_function(k_tr, rm_h, hb0, Int32(nout[j]), Int32(kin[j]), grid_dim=ceildiv(kin[j] * (nout[j] // 2), 256), block_dim=256)
            ctx.enqueue_function(k_trs, rm_sv, sb0, Int32(nout[j]), Int32(kin[j]), grid_dim=ceildiv(nout[j] * (kin[j] // 64), 256), block_dim=256)
            ctx.synchronize()
            _ = rm_s.unsafe_ptr()
            _ = rm_h.unsafe_ptr()
            hk_u8.append(hb0^)
            sk_f.append(sb0^)
            var rowmaj = load_glint_host(ctx, nm + ".glint_plug", nbytes, "U8", pin_h, pin_h2, pin_path, pin_path2)
            var src_dev = ctx.enqueue_create_buffer[DType.uint8](nbytes)
            var dst_dev = ctx.enqueue_create_buffer[DType.uint8](nbytes)
            ctx.enqueue_copy(dst_buf=src_dev, src_buf=rowmaj)
            ctx.enqueue_function(k_tr, src_dev, dst_dev, Int32(nout[j]), Int32(kin[j]), grid_dim=ceildiv(kin[j] * (nout[j] // 2), 256), block_dim=256)
            var pk = ctx.enqueue_create_host_buffer[DType.uint8](nbytes)
            ctx.enqueue_copy(dst_buf=pk, src_buf=dst_dev)
            ctx.synchronize()
            _ = src_dev.unsafe_ptr()
            _ = dst_dev.unsafe_ptr()
            plugk_host.append(pk^)

    var table_ent = pin_h[0][find_entry(pin_h, "_glint_cells")].copy()
    if table_ent.dtype != "F32" or len(table_ent.shape) != 2 or table_ent.shape[0] != 16 or table_ent.shape[1] != 16:
        raise Error("invalid pin _glint_cells shape")
    var table_u8 = load_glint(ctx, "_glint_cells", 1024, "F32", pin_h, pin_h2, pin_path, pin_path2)
    print("GLINT weights loaded in", Float64(perf_counter_ns() - load_t0) / 1e9, "s")

    var emb = DeviceBuffer[DType.bfloat16](ctx, emb_u8.unsafe_ptr().unsafe_bitcast[BFloat16](), V * H, owning=False)
    var fnorm = DeviceBuffer[DType.bfloat16](ctx, fnorm_u8.unsafe_ptr().unsafe_bitcast[BFloat16](), H, owning=False)
    var table = DeviceBuffer[DType.float32](ctx, table_u8.unsafe_ptr().unsafe_bitcast[Float32](), 256, owning=False)
    var innorm_v = List[DeviceBuffer[DType.bfloat16]]()
    var postnorm_v = List[DeviceBuffer[DType.bfloat16]]()
    for l in range(LAYERS):
        innorm_v.append(DeviceBuffer[DType.bfloat16](ctx, in_norm[l].unsafe_ptr().unsafe_bitcast[BFloat16](), H, owning=False))
        postnorm_v.append(DeviceBuffer[DType.bfloat16](ctx, post_norm[l].unsafe_ptr().unsafe_bitcast[BFloat16](), H, owning=False))

    var k_mk = ctx.compile_function[make_tables[ImmUntrackedOrigin, ImmUntrackedOrigin, MutUntrackedOrigin, MutUntrackedOrigin]]()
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
    var t0b = ctx.enqueue_create_buffer[DType.float32](256)
    var dltb = ctx.enqueue_create_buffer[DType.float32](256)
    ctx.enqueue_function(k_mk, table, parent_b, t0b, dltb, grid_dim=1, block_dim=256)

    var cth = ctx.enqueue_create_host_buffer[DType.float32](CTX * (ROT // 2))
    var sth = ctx.enqueue_create_host_buffer[DType.float32](CTX * (ROT // 2))
    for pos in range(CTX):
        for i in range(ROT // 2):
            var inv64 = Float64(1) / pow(Float64(10000.0), (Float64(2) * Float64(i)) / Float64(ROT))
            var a64 = Float64(pos) * inv64
            cth[pos * (ROT // 2) + i] = bf16r(Float32(cos(a64)) * SCALE)
            sth[pos * (ROT // 2) + i] = bf16r(Float32(sin(a64)) * SCALE)
    var ct = ctx.enqueue_create_buffer[DType.float32](CTX * (ROT // 2))
    var st = ctx.enqueue_create_buffer[DType.float32](CTX * (ROT // 2))
    ctx.enqueue_copy(dst_buf=ct, src_buf=cth)
    ctx.enqueue_copy(dst_buf=st, src_buf=sth)

    var hk_v = List[DeviceBuffer[DType.uint8]]()
    var sk_v = List[DeviceBuffer[DType.float32]]()
    var hk32 = List[DeviceBuffer[DType.uint32]]()
    var cycle_plug_bytes = 0
    for i in range(LAYERS * 4):
        var jj = i % 4
        var nb = nout[jj] * kin[jj] // 2
        cycle_plug_bytes += nb
        hk_v.append(DeviceBuffer[DType.uint8](ctx, hk_u8[i].unsafe_ptr(), nb, owning=False))
        sk_v.append(DeviceBuffer[DType.float32](ctx, sk_f[i].unsafe_ptr(), nout[jj] * kin[jj] // 64, owning=False))
        hk32.append(DeviceBuffer[DType.uint32](ctx, hk_u8[i].unsafe_ptr().unsafe_bitcast[UInt32](), nout[jj] * kin[jj] // 8, owning=False))

    # Bounded moving VRAM ring of RING_LAYERS layers (ring_n = RING_LAYERS * 4 linear slots).
    var ring_n = ring_layers * 4
    var ring_stg = List[type_of(ctx.enqueue_create_buffer[DType.uint8](1))]()
    var ring_bytes = 0
    for r_idx in range(ring_n):
        var c = r_idx % 4
        var nb = kin[c] * nout[c] // 2
        ring_bytes += nb
        ring_stg.append(ctx.enqueue_create_buffer[DType.uint8](nb))

    # Multi-column activation & workspace buffers (up to MAX_K columns).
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

    var x = ctx.enqueue_create_buffer[DType.float32](MAX_K * H)
    var hbf = ctx.enqueue_create_buffer[DType.bfloat16](MAX_K * H)
    var qkv = ctx.enqueue_create_buffer[DType.float32](MAX_K * QKV)
    var rp = ctx.enqueue_create_buffer[DType.float32](MAX_K * QKV)
    var attn = ctx.enqueue_create_buffer[DType.float32](MAX_K * H)
    var attnb = ctx.enqueue_create_buffer[DType.bfloat16](MAX_K * H)
    var att_pm = ctx.enqueue_create_buffer[DType.float32](MAX_K * NQ * NCH)
    var att_pd = ctx.enqueue_create_buffer[DType.float32](MAX_K * NQ * NCH)
    var att_pa = ctx.enqueue_create_buffer[DType.float32](MAX_K * NQ * NCH * HD)
    var proj = ctx.enqueue_create_buffer[DType.float32](MAX_K * H)
    var gu = ctx.enqueue_create_buffer[DType.float32](MAX_K * 2 * INTER)
    var act = ctx.enqueue_create_buffer[DType.float32](MAX_K * INTER)
    var actb = ctx.enqueue_create_buffer[DType.bfloat16](MAX_K * INTER)
    var down = ctx.enqueue_create_buffer[DType.float32](MAX_K * H)
    var lg = ctx.enqueue_create_buffer[DType.float32](MAX_K * V)
    var part_g = ctx.enqueue_create_buffer[DType.float32](MAX_K * 32 * 16384)
    var part_buf = ctx.enqueue_create_buffer[DType.float32](MAX_K * KS * 16384)

    var cache_len = LAYERS * CTX * NKV * HD
    var kvk = ctx.enqueue_create_buffer[DType.float32](cache_len)
    var kvv = ctx.enqueue_create_buffer[DType.float32](cache_len)
    var kv_k = List[DeviceBuffer[DType.float32]]()
    var kv_v = List[DeviceBuffer[DType.float32]]()
    for l in range(LAYERS):
        kv_k.append(DeviceBuffer[DType.float32](ctx, kvk.unsafe_ptr().unsafe_offset(l * CTX * NKV * HD), CTX * NKV * HD, owning=False))
        kv_v.append(DeviceBuffer[DType.float32](ctx, kvv.unsafe_ptr().unsafe_offset(l * CTX * NKV * HD), CTX * NKV * HD, owning=False))

    var xin_c: List[DeviceBuffer[DType.bfloat16]] = [
        DeviceBuffer[DType.bfloat16](ctx, hbf.unsafe_ptr(), MAX_K * H, owning=False),
        DeviceBuffer[DType.bfloat16](ctx, attnb.unsafe_ptr(), MAX_K * H, owning=False),
        DeviceBuffer[DType.bfloat16](ctx, hbf.unsafe_ptr(), MAX_K * H, owning=False),
        DeviceBuffer[DType.bfloat16](ctx, actb.unsafe_ptr(), MAX_K * INTER, owning=False),
    ]
    var yout_c: List[DeviceBuffer[DType.float32]] = [
        DeviceBuffer[DType.float32](ctx, qkv.unsafe_ptr(), MAX_K * QKV, owning=False),
        DeviceBuffer[DType.float32](ctx, proj.unsafe_ptr(), MAX_K * H, owning=False),
        DeviceBuffer[DType.float32](ctx, gu.unsafe_ptr(), MAX_K * 2 * INTER, owning=False),
        DeviceBuffer[DType.float32](ctx, down.unsafe_ptr(), MAX_K * H, owning=False),
    ]
    ctx.synchronize()

    var k_embed_m = ctx.compile_function[embed_gather_m[ImmUntrackedOrigin, ImmUntrackedOrigin, MutUntrackedOrigin]]()
    var k_norm_m = ctx.compile_function[rms_norm_block_m[ImmUntrackedOrigin, ImmUntrackedOrigin, MutUntrackedOrigin]]()
    var k_rope_m = ctx.compile_function[rope_m[ImmUntrackedOrigin, ImmUntrackedOrigin, ImmUntrackedOrigin, MutUntrackedOrigin]]()
    var k_kv_m = ctx.compile_function[kv_write_m[ImmUntrackedOrigin, MutUntrackedOrigin, MutUntrackedOrigin]]()
    var k_attp_m = ctx.compile_function[attention_split_partial_m[ImmUntrackedOrigin, ImmUntrackedOrigin, ImmUntrackedOrigin, MutUntrackedOrigin, MutUntrackedOrigin, MutUntrackedOrigin]]()
    var k_attc_m = ctx.compile_function[attention_split_combine_m[ImmUntrackedOrigin, ImmUntrackedOrigin, ImmUntrackedOrigin, MutUntrackedOrigin, MutUntrackedOrigin]]()
    var k_res_m = ctx.compile_function[residual_add_m[ImmUntrackedOrigin, MutUntrackedOrigin]]()
    var k_swi_m = ctx.compile_function[swiglu_m[ImmUntrackedOrigin, MutUntrackedOrigin, MutUntrackedOrigin]]()
    var k_gkm_m = ctx.compile_function[glint_gemv_km_m[ImmUntrackedOrigin, ImmUntrackedOrigin, ImmUntrackedOrigin, ImmUntrackedOrigin, MutUntrackedOrigin]]()
    var k_gkc_m = ctx.compile_function[gemv_km_combine_m[ImmUntrackedOrigin, MutUntrackedOrigin]]()
    var k_corr_m = ctx.compile_function[apply_corr_full_m[ImmUntrackedOrigin, ImmUntrackedOrigin, ImmUntrackedOrigin, ImmUntrackedOrigin, ImmUntrackedOrigin, MutUntrackedOrigin]]()
    var k_comb_m = ctx.compile_function[combine_corr_m[ImmUntrackedOrigin, MutUntrackedOrigin]]()
    var k_lg_m = ctx.compile_function[logits_warp_m[ImmUntrackedOrigin, ImmUntrackedOrigin, MutUntrackedOrigin]]()
    var k_ce_m = ctx.compile_function[ce_argmax_block_m[ImmUntrackedOrigin, ImmUntrackedOrigin, MutUntrackedOrigin, MutUntrackedOrigin]]()
    var k_mrg_m = ctx.compile_function[margin_block_m[ImmUntrackedOrigin, ImmUntrackedOrigin, MutUntrackedOrigin]]()

    # Lean 1-column fold GEMV for 224 GB/s single-token drafting.
    var k_gkmu4 = ctx.compile_function[glint_gemv_km_u[4, ImmUntrackedOrigin, ImmUntrackedOrigin, ImmUntrackedOrigin, ImmUntrackedOrigin, MutUntrackedOrigin]]()
    var k_gkc1 = ctx.compile_function[gemv_km_combine[ImmUntrackedOrigin, MutUntrackedOrigin]]()
    var k_draft_end = ctx.compile_function[draft_argmax_margin[ImmUntrackedOrigin, MutUntrackedOrigin, MutUntrackedOrigin]]()

    var ks = ctx.create_stream()
    var ev_dma = List[type_of(ctx.create_event())]()
    var ev_comp = List[type_of(ctx.create_event())]()
    for _ in range(LAYERS * 4):
        ev_dma.append(ctx.create_event())
        ev_comp.append(ctx.create_event())

    print(
        "MOJO_GLINT_DV_CONFIG roll", roll,
        "verify_k", verify_k,
        "draft_k", draft_k,
        "stop_m100", stop_m100,
        "prefill_k", prefill_k,
        "ring_layers", ring_layers,
        "ring_MB", Float64(ring_bytes) / 1e6,
        "prestage_layers", prestage_layers,
        "roll_offset", roll_off,
        "forced", len(frc) > 0,
    )
    print("MOJO_GLINT_SELECT_DECODE_BEGIN", steps)

    var gen = List[Int]()
    for _ in range(12 * 32):
        gen.append(0)
    var margs = List[Float64]()
    for _ in range(steps):
        margs.append(0.0)
    var all_loss = List[Float64]()
    var all_top1 = List[Int]()
    for _ in range(steps):
        all_loss.append(0.0)
        all_top1.append(0)

    var full_verify_ms = List[Float64]()
    var all_verify_ms = List[Float64]()
    var total_verify_ns = 0
    var total_draft_ns = 0
    var prefill_ns = 0
    var decode_ns = 0
    var total_drafts = 0
    var total_accepted_drafts = 0
    var total_verify_cycles = 0
    var total_early_stops = 0
    var total_h2d_decode_bytes = 0

    var t_wall0 = perf_counter_ns()

    if draft_k == 0:
        # T2 / Sequential k=1 Verify Mode
        var n_outer = 12 if roll else 1
        for pi in range(n_outer):
            var lim = 95 if roll else steps
            var q = 0
            while q < lim:
                var m = verify_k if q + verify_k <= lim else (lim - q)
                if roll and verify_k == 1 and len(frc) == 0:
                    m = 1
                for col in range(m):
                    var qq = q + col
                    var pos = (pi * 95 + qq) if roll else qq
                    if roll:
                        if qq < 64:
                            tok_host[col] = toks[pi * 128 + roll_off + qq]
                        else:
                            tok_host[col] = Int32(frc[pi * 32 + qq - 64]) if len(frc) > 0 else Int32(gen[pi * 32 + qq - 64])
                    else:
                        tok_host[col] = toks[pos]
                    tgt_host[col] = toks[pos + 1]

                var tv0 = perf_counter_ns()
                var init_lim = ring_n if ring_n < (LAYERS * 4) else (LAYERS * 4)
                for j in range(init_lim):
                    ctx.enqueue_copy(dst_buf=ring_stg[j % ring_n], src_buf=plugk_host[j])
                    ctx.stream().record_event(ev_dma[j])
                var ntiles = ceildiv(m, BCOL)
                ks.enqueue_function(k_embed_m, emb, tok_dev, x, Int32(m), grid_dim=ceildiv(m * H, 256), block_dim=256)
                for lr in range(LAYERS):
                    for c in range(4):
                        var i = lr * 4 + c
                        var n = nout[c]
                        var kd = kin[c]
                        if c == 0:
                            ks.enqueue_function(k_norm_m, x, innorm_v[lr], hbf, grid_dim=m, block_dim=256)
                        elif c == 1:
                            ks.enqueue_function(k_rope_m, qkv, ct, st, rp, Int32(q), Int32(m), grid_dim=ceildiv(m * QKV, 256), block_dim=256)
                            ks.enqueue_function(k_kv_m, rp, kv_k[lr], kv_v[lr], Int32(q), Int32(m), grid_dim=ceildiv(m * NKV * HD, 256), block_dim=256)
                            ks.enqueue_function(k_attp_m, rp, kv_k[lr], kv_v[lr], att_pm, att_pd, att_pa, Int32(q), grid_dim=(NCH, NQ, m), block_dim=128)
                            ks.enqueue_function(k_attc_m, att_pm, att_pd, att_pa, attn, attnb, grid_dim=(NQ, m), block_dim=128)
                        elif c == 2:
                            ks.enqueue_function(k_res_m, proj, x, Int32(m), grid_dim=ceildiv(m * H, 256), block_dim=256)
                            ks.enqueue_function(k_norm_m, x, postnorm_v[lr], hbf, grid_dim=m, block_dim=256)
                        else:
                            ks.enqueue_function(k_swi_m, gu, act, actb, Int32(m), grid_dim=ceildiv(m * INTER, 256), block_dim=256)
                        ks.enqueue_function(k_gkm_m, hk32[i], sk_v[i], t0b, xin_c[c], part_g, Int32(n), Int32(kd), Int32(splits_c[c]), Int32(m), grid_dim=(ceildiv(n // 8, GTB), splits_c[c], ntiles), block_dim=GTB)
                        ks.enqueue_function(k_gkc_m, part_g, yout_c[c], Int32(n), Int32(splits_c[c]), grid_dim=(ceildiv(n, 128), m), block_dim=128)
                        ks.enqueue_wait_for(ev_dma[i])
                        ks.enqueue_function(k_corr_m, hk_v[i], sk_v[i], dltb, xin_c[c], ring_stg[i % ring_n], part_buf, Int32(n), Int32(kd), Int32(m), grid_dim=(n // 512, KS, ntiles), block_dim=128)
                        ks.enqueue_function(k_comb_m, part_buf, yout_c[c], Int32(n), grid_dim=(ceildiv(n, 128), m), block_dim=128)
                        ks.record_event(ev_comp[i])
                        var nxt = i + ring_n
                        if nxt < LAYERS * 4:
                            ctx.stream().enqueue_wait_for(ev_comp[i])
                            ctx.enqueue_copy(dst_buf=ring_stg[nxt % ring_n], src_buf=plugk_host[nxt])
                            ctx.stream().record_event(ev_dma[nxt])
                    ks.enqueue_function(k_res_m, down, x, Int32(m), grid_dim=ceildiv(m * H, 256), block_dim=256)
                ks.enqueue_function(k_norm_m, x, fnorm, hbf, grid_dim=m, block_dim=256)
                ks.enqueue_function(k_lg_m, hbf, emb, lg, Int32(m), grid_dim=(ceildiv(V, 4), ntiles), block_dim=128)
                ks.enqueue_function(k_ce_m, lg, tgt_dev, v_loss_dev, v_top1_dev, grid_dim=m, block_dim=256)
                if mrg_on:
                    ks.enqueue_function(k_mrg_m, lg, v_top1_dev, v_mrg_dev, grid_dim=m, block_dim=256)
                ks.synchronize()
                ctx.synchronize()
                var vns = Int(perf_counter_ns() - tv0)

                total_verify_ns += vns
                all_verify_ms.append(Float64(vns) / 1e6)
                if m == verify_k:
                    full_verify_ms.append(Float64(vns) / 1e6)
                for col in range(m):
                    var qq = q + col
                    var pos = (pi * 95 + qq) if roll else qq
                    all_loss[pos] = Float64(v_loss_host[col])
                    all_top1[pos] = Int(v_top1_host[col])
                    if mrg_on:
                        margs[pos] = Float64(v_mrg_host[col])
                    if roll and qq >= 63:
                        gen[pi * 32 + qq - 63] = Int(v_top1_host[col])
                q += m
            if roll:
                print("verify prompt", pi + 1, "/ 12 done")
        decode_ns = Int(perf_counter_ns() - t_wall0)
    else:
        # T3a + T3a-kv + T3b: Self-Speculative Fold-Draft + Multi-Position Full-Plug Verify + Verifier KV-Overwrite
        if not roll:
            raise Error("GLINT_DRAFT_K > 0 requires rollout mode (roll)")
        var draft_proposed = List[Int]()
        for _ in range(MAX_K):
            draft_proposed.append(0)
        for pi in range(12):
            # 1. Prompt prefill q = 0..62 (63 known prompt tokens) via prefill_k-column full-plug verify batches.
            var tp0 = perf_counter_ns()
            var q_pre = 0
            while q_pre < 63:
                var mp = prefill_k if q_pre + prefill_k <= 63 else (63 - q_pre)
                for col in range(mp):
                    var qq = q_pre + col
                    var pos = pi * 95 + qq
                    tok_host[col] = toks[pi * 128 + roll_off + qq]
                    tgt_host[col] = toks[pos + 1]
                var init_lim_p = ring_n if ring_n < (LAYERS * 4) else (LAYERS * 4)
                for j in range(init_lim_p):
                    ctx.enqueue_copy(dst_buf=ring_stg[j % ring_n], src_buf=plugk_host[j])
                    ctx.stream().record_event(ev_dma[j])
                var ntiles_p = ceildiv(mp, BCOL)
                ks.enqueue_function(k_embed_m, emb, tok_dev, x, Int32(mp), grid_dim=ceildiv(mp * H, 256), block_dim=256)
                for lr in range(LAYERS):
                    for c in range(4):
                        var i = lr * 4 + c
                        var n = nout[c]
                        var kd = kin[c]
                        if c == 0:
                            ks.enqueue_function(k_norm_m, x, innorm_v[lr], hbf, grid_dim=mp, block_dim=256)
                        elif c == 1:
                            ks.enqueue_function(k_rope_m, qkv, ct, st, rp, Int32(q_pre), Int32(mp), grid_dim=ceildiv(mp * QKV, 256), block_dim=256)
                            ks.enqueue_function(k_kv_m, rp, kv_k[lr], kv_v[lr], Int32(q_pre), Int32(mp), grid_dim=ceildiv(mp * NKV * HD, 256), block_dim=256)
                            ks.enqueue_function(k_attp_m, rp, kv_k[lr], kv_v[lr], att_pm, att_pd, att_pa, Int32(q_pre), grid_dim=(NCH, NQ, mp), block_dim=128)
                            ks.enqueue_function(k_attc_m, att_pm, att_pd, att_pa, attn, attnb, grid_dim=(NQ, mp), block_dim=128)
                        elif c == 2:
                            ks.enqueue_function(k_res_m, proj, x, Int32(mp), grid_dim=ceildiv(mp * H, 256), block_dim=256)
                            ks.enqueue_function(k_norm_m, x, postnorm_v[lr], hbf, grid_dim=mp, block_dim=256)
                        else:
                            ks.enqueue_function(k_swi_m, gu, act, actb, Int32(mp), grid_dim=ceildiv(mp * INTER, 256), block_dim=256)
                        ks.enqueue_function(k_gkm_m, hk32[i], sk_v[i], t0b, xin_c[c], part_g, Int32(n), Int32(kd), Int32(splits_c[c]), Int32(mp), grid_dim=(ceildiv(n // 8, GTB), splits_c[c], ntiles_p), block_dim=GTB)
                        ks.enqueue_function(k_gkc_m, part_g, yout_c[c], Int32(n), Int32(splits_c[c]), grid_dim=(ceildiv(n, 128), mp), block_dim=128)
                        ks.enqueue_wait_for(ev_dma[i])
                        ks.enqueue_function(k_corr_m, hk_v[i], sk_v[i], dltb, xin_c[c], ring_stg[i % ring_n], part_buf, Int32(n), Int32(kd), Int32(mp), grid_dim=(n // 512, KS, ntiles_p), block_dim=128)
                        ks.enqueue_function(k_comb_m, part_buf, yout_c[c], Int32(n), grid_dim=(ceildiv(n, 128), mp), block_dim=128)
                        ks.record_event(ev_comp[i])
                        var nxt = i + ring_n
                        if nxt < LAYERS * 4:
                            ctx.stream().enqueue_wait_for(ev_comp[i])
                            ctx.enqueue_copy(dst_buf=ring_stg[nxt % ring_n], src_buf=plugk_host[nxt])
                            ctx.stream().record_event(ev_dma[nxt])
                    ks.enqueue_function(k_res_m, down, x, Int32(mp), grid_dim=ceildiv(mp * H, 256), block_dim=256)
                ks.enqueue_function(k_norm_m, x, fnorm, hbf, grid_dim=mp, block_dim=256)
                ks.enqueue_function(k_lg_m, hbf, emb, lg, Int32(mp), grid_dim=(ceildiv(V, 4), ntiles_p), block_dim=128)
                ks.enqueue_function(k_ce_m, lg, tgt_dev, v_loss_dev, v_top1_dev, grid_dim=mp, block_dim=256)
                ks.synchronize()
                ctx.synchronize()
                for col in range(mp):
                    var pos = pi * 95 + q_pre + col
                    all_loss[pos] = Float64(v_loss_host[col])
                    all_top1[pos] = Int(v_top1_host[col])
                q_pre += mp
            prefill_ns += Int(perf_counter_ns() - tp0)

            # 2. Free-running Draft-Verify decode q = 63..94 (32 generated tokens per prompt = 384 generated tokens total).
            var td0 = perf_counter_ns()
            var q_cur = 63
            var cur_tok = toks[pi * 128 + roll_off + 63]
            while q_cur <= 94:
                var rem = 95 - q_cur
                var max_drafts = draft_k if draft_k < (rem - 1) else (rem - 1)
                tok_host[0] = cur_tok
                var pre_n = prestage_layers * 4 if (prestage_layers > 0 and max_drafts > 0) else 0
                if pre_n > 0:
                    for j in range(pre_n):
                        ctx.enqueue_copy(dst_buf=ring_stg[j % ring_n], src_buf=plugk_host[j])
                        ctx.stream().record_event(ev_dma[j])

                var m_draft = 0
                var t_dr0 = perf_counter_ns()
                for d in range(max_drafts):
                    var q_pos = q_cur + d
                    var tok_slice = DeviceBuffer[DType.int32](ctx, tok_host.unsafe_ptr().unsafe_offset(d), 1, owning=False)
                    ks.enqueue_function(k_embed_m, emb, tok_slice, x, Int32(1), grid_dim=ceildiv(H, 256), block_dim=256)
                    for lr in range(LAYERS):
                        for c in range(4):
                            var i = lr * 4 + c
                            var n = nout[c]
                            var kd = kin[c]
                            if c == 0:
                                ks.enqueue_function(k_norm_m, x, innorm_v[lr], hbf, grid_dim=1, block_dim=256)
                            elif c == 1:
                                ks.enqueue_function(k_rope_m, qkv, ct, st, rp, Int32(q_pos), Int32(1), grid_dim=ceildiv(QKV, 256), block_dim=256)
                                ks.enqueue_function(k_kv_m, rp, kv_k[lr], kv_v[lr], Int32(q_pos), Int32(1), grid_dim=ceildiv(NKV * HD, 256), block_dim=256)
                                ks.enqueue_function(k_attp_m, rp, kv_k[lr], kv_v[lr], att_pm, att_pd, att_pa, Int32(q_pos), grid_dim=(NCH, NQ, 1), block_dim=128)
                                ks.enqueue_function(k_attc_m, att_pm, att_pd, att_pa, attn, attnb, grid_dim=(NQ, 1), block_dim=128)
                            elif c == 2:
                                ks.enqueue_function(k_res_m, proj, x, Int32(1), grid_dim=ceildiv(H, 256), block_dim=256)
                                ks.enqueue_function(k_norm_m, x, postnorm_v[lr], hbf, grid_dim=1, block_dim=256)
                            else:
                                ks.enqueue_function(k_swi_m, gu, act, actb, Int32(1), grid_dim=ceildiv(INTER, 256), block_dim=256)
                            ks.enqueue_function(k_gkmu4, hk32[i], sk_v[i], t0b, xin_c[c], part_g, Int32(n), Int32(kd), Int32(splits_c[c]), grid_dim=(ceildiv(n // 8, GTB), splits_c[c]), block_dim=GTB)
                            ks.enqueue_function(k_gkc1, part_g, yout_c[c], Int32(n), Int32(splits_c[c]), grid_dim=ceildiv(n, 128), block_dim=128)
                        ks.enqueue_function(k_res_m, down, x, Int32(1), grid_dim=ceildiv(H, 256), block_dim=256)
                    ks.enqueue_function(k_norm_m, x, fnorm, hbf, grid_dim=1, block_dim=256)
                    ks.enqueue_function(k_lg_m, hbf, emb, lg, Int32(1), grid_dim=(ceildiv(V, 4), 1), block_dim=128)
                    ks.enqueue_function(k_draft_end, lg, tok_dev, draft_out_dev, Int32(d + 1), Int32(1 if stop_m100 > 0 else 0), grid_dim=1, block_dim=256)
                    ks.synchronize()

                    var d_tok = Int(draft_out_host[0])
                    var d_m100 = Int(draft_out_host[1])
                    draft_proposed[d] = d_tok
                    m_draft += 1
                    total_drafts += 1
                    if stop_m100 > 0 and d_m100 < stop_m100:
                        if d + 1 < max_drafts:
                            total_early_stops += 1
                        break
                total_draft_ns += Int(perf_counter_ns() - t_dr0)

                var m_verify = m_draft + 1
                for col in range(m_verify):
                    tgt_host[col] = toks[pi * 95 + q_cur + col + 1]

                var tv0 = perf_counter_ns()
                var init_lim_v = ring_n if ring_n < (LAYERS * 4) else (LAYERS * 4)
                for j in range(pre_n, init_lim_v):
                    ctx.enqueue_copy(dst_buf=ring_stg[j % ring_n], src_buf=plugk_host[j])
                    ctx.stream().record_event(ev_dma[j])
                var ntiles_v = ceildiv(m_verify, BCOL)
                ks.enqueue_function(k_embed_m, emb, tok_dev, x, Int32(m_verify), grid_dim=ceildiv(m_verify * H, 256), block_dim=256)
                for lr in range(LAYERS):
                    for c in range(4):
                        var i = lr * 4 + c
                        var n = nout[c]
                        var kd = kin[c]
                        if c == 0:
                            ks.enqueue_function(k_norm_m, x, innorm_v[lr], hbf, grid_dim=m_verify, block_dim=256)
                        elif c == 1:
                            ks.enqueue_function(k_rope_m, qkv, ct, st, rp, Int32(q_cur), Int32(m_verify), grid_dim=ceildiv(m_verify * QKV, 256), block_dim=256)
                            ks.enqueue_function(k_kv_m, rp, kv_k[lr], kv_v[lr], Int32(q_cur), Int32(m_verify), grid_dim=ceildiv(m_verify * NKV * HD, 256), block_dim=256)
                            ks.enqueue_function(k_attp_m, rp, kv_k[lr], kv_v[lr], att_pm, att_pd, att_pa, Int32(q_cur), grid_dim=(NCH, NQ, m_verify), block_dim=128)
                            ks.enqueue_function(k_attc_m, att_pm, att_pd, att_pa, attn, attnb, grid_dim=(NQ, m_verify), block_dim=128)
                        elif c == 2:
                            ks.enqueue_function(k_res_m, proj, x, Int32(m_verify), grid_dim=ceildiv(m_verify * H, 256), block_dim=256)
                            ks.enqueue_function(k_norm_m, x, postnorm_v[lr], hbf, grid_dim=m_verify, block_dim=256)
                        else:
                            ks.enqueue_function(k_swi_m, gu, act, actb, Int32(m_verify), grid_dim=ceildiv(m_verify * INTER, 256), block_dim=256)
                        ks.enqueue_function(k_gkm_m, hk32[i], sk_v[i], t0b, xin_c[c], part_g, Int32(n), Int32(kd), Int32(splits_c[c]), Int32(m_verify), grid_dim=(ceildiv(n // 8, GTB), splits_c[c], ntiles_v), block_dim=GTB)
                        ks.enqueue_function(k_gkc_m, part_g, yout_c[c], Int32(n), Int32(splits_c[c]), grid_dim=(ceildiv(n, 128), m_verify), block_dim=128)
                        ks.enqueue_wait_for(ev_dma[i])
                        ks.enqueue_function(k_corr_m, hk_v[i], sk_v[i], dltb, xin_c[c], ring_stg[i % ring_n], part_buf, Int32(n), Int32(kd), Int32(m_verify), grid_dim=(n // 512, KS, ntiles_v), block_dim=128)
                        ks.enqueue_function(k_comb_m, part_buf, yout_c[c], Int32(n), grid_dim=(ceildiv(n, 128), m_verify), block_dim=128)
                        ks.record_event(ev_comp[i])
                        var nxt = i + ring_n
                        if nxt < LAYERS * 4:
                            ctx.stream().enqueue_wait_for(ev_comp[i])
                            ctx.enqueue_copy(dst_buf=ring_stg[nxt % ring_n], src_buf=plugk_host[nxt])
                            ctx.stream().record_event(ev_dma[nxt])
                    ks.enqueue_function(k_res_m, down, x, Int32(m_verify), grid_dim=ceildiv(m_verify * H, 256), block_dim=256)
                ks.enqueue_function(k_norm_m, x, fnorm, hbf, grid_dim=m_verify, block_dim=256)
                ks.enqueue_function(k_lg_m, hbf, emb, lg, Int32(m_verify), grid_dim=(ceildiv(V, 4), ntiles_v), block_dim=128)
                ks.enqueue_function(k_ce_m, lg, tgt_dev, v_loss_dev, v_top1_dev, grid_dim=m_verify, block_dim=256)
                if mrg_on:
                    ks.enqueue_function(k_mrg_m, lg, v_top1_dev, v_mrg_dev, grid_dim=m_verify, block_dim=256)
                ks.synchronize()
                ctx.synchronize()
                var vns = Int(perf_counter_ns() - tv0)

                total_verify_ns += vns
                all_verify_ms.append(Float64(vns) / 1e6)
                total_verify_cycles += 1
                total_h2d_decode_bytes += cycle_plug_bytes

                var all_acc = True
                for d in range(m_draft):
                    var v_d = Int(v_top1_host[d])
                    var pos_d = pi * 95 + q_cur + d
                    var step_s = (q_cur + d) - 63
                    gen[pi * 32 + step_s] = v_d
                    margs[pos_d] = Float64(v_mrg_host[d])
                    all_loss[pos_d] = Float64(v_loss_host[d])
                    all_top1[pos_d] = v_d
                    if len(frc) > 0:
                        if draft_proposed[d] == Int(frc[pi * 32 + step_s]):
                            total_accepted_drafts += 1
                        else:
                            cur_tok = Int32(frc[pi * 32 + step_s])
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
                    var pos_b = pi * 95 + q_cur + m_draft
                    var step_b = (q_cur + m_draft) - 63
                    gen[pi * 32 + step_b] = v_bonus
                    margs[pos_b] = Float64(v_mrg_host[m_draft])
                    all_loss[pos_b] = Float64(v_loss_host[m_draft])
                    all_top1[pos_b] = v_bonus
                    if len(frc) > 0 and step_b < 31:
                        cur_tok = Int32(frc[pi * 32 + step_b])
                    else:
                        cur_tok = Int32(v_bonus)
                    q_cur = q_cur + m_draft + 1

            decode_ns += Int(perf_counter_ns() - td0)
            print("draft-verify prompt", pi + 1, "/ 12 done | cycles", total_verify_cycles, "drafts", total_drafts)

    var wall_s = Float64(perf_counter_ns() - t_wall0) / 1e9
    var total_ce = Float64(0)
    var matches = 0
    for pos in range(steps):
        total_ce += all_loss[pos]
        var o = Int(ob[4 * pos]) | (Int(ob[4 * pos + 1]) << 8) | (Int(ob[4 * pos + 2]) << 16) | (Int(ob[4 * pos + 3]) << 24)
        if all_top1[pos] == o:
            matches += 1
        if not roll:
            print("MOJO_GLINT_SELECT_POSITION", pos, all_top1[pos], all_loss[pos])

    if mrg_on and roll:
        for pi in range(12):
            var ml = String("MOJO_MARGIN prompt ") + String(pi) + String(" m100")
            for si in range(32):
                ml += String(" ") + String(Int(margs[pi * 95 + 63 + si] * 100.0))
            print(ml)
    if roll:
        for pi in range(12):
            var line = String("MOJO_ROLL prompt ") + String(pi) + String(" tokens")
            for si in range(32):
                line += String(" ") + String(gen[pi * 32 + si])
            print(line)

    if len(full_verify_ms) > 0:
        sort_f64(full_verify_ms)
        var nfv = len(full_verify_ms)
        var sfv = Float64(0)
        for v in full_verify_ms:
            sfv += v
        print(
            "MOJO_VERIFY_TIMING k", verify_k,
            "full_passes", nfv,
            "mean_ms", sfv / Float64(nfv),
            "p50_ms", full_verify_ms[nfv // 2],
            "min_ms", full_verify_ms[0],
            "max_ms", full_verify_ms[nfv - 1],
        )

    if draft_k > 0:
        var gen_toks = Float64(12 * 32)
        var dec_s = Float64(decode_ns) / 1e9
        var pre_s = Float64(prefill_ns) / 1e9
        var tau = gen_toks / Float64(total_verify_cycles)
        var dpt = Float64(total_drafts) / gen_toks
        var alpha_emp = Float64(total_accepted_drafts) / Float64(total_drafts) if total_drafts > 0 else 0.0
        var v_mean_ms = (Float64(total_verify_ns) / 1e6) / Float64(total_verify_cycles)
        var d_mean_ms = (Float64(total_draft_ns) / 1e6) / Float64(total_drafts) if total_drafts > 0 else 0.0
        print(
            "MOJO_DRAFT_VERIFY_STATS generated_tokens", 384,
            "decode_s", dec_s,
            "decode_ms_per_tok", dec_s * 1000.0 / gen_toks,
            "decode_tok_per_s", gen_toks / dec_s,
            "verify_cycles", total_verify_cycles,
            "tau", tau,
            "total_drafts", total_drafts,
            "accepted_drafts", total_accepted_drafts,
            "alpha", alpha_emp,
            "drafts_per_tok", dpt,
            "early_stops", total_early_stops,
            "verify_mean_ms", v_mean_ms,
            "draft_mean_ms", d_mean_ms,
            "h2d_MB_per_committed_tok", (Float64(total_h2d_decode_bytes) / 1e6) / gen_toks,
            "prefill_s", pre_s,
            "wall_total_s", wall_s,
        )

    print("MOJO_GLINT_SELECT_DECODE steps", steps, "duration_s", wall_s, "ms_per_token", wall_s * 1000.0 / Float64(steps), "tokens_per_s", Float64(steps) / wall_s)
    print("MOJO_GLINT_SELECT_DECODE ppl", exp(total_ce / Float64(steps)), "oracle_top1", matches, "/", steps)
    print("MOJO_GLINT_SELECT_DECODE_DONE")

    _ = emb_u8.unsafe_ptr()
    _ = fnorm_u8.unsafe_ptr()
    _ = table_u8.unsafe_ptr()
    _ = kvk.unsafe_ptr()
    _ = kvv.unsafe_ptr()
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
    _ = tok_host.unsafe_ptr()
    _ = tgt_host.unsafe_ptr()
    _ = v_loss_host.unsafe_ptr()
    _ = v_top1_host.unsafe_ptr()
    _ = v_mrg_host.unsafe_ptr()
    _ = draft_out_host.unsafe_ptr()
    _ = len(in_norm) + len(post_norm) + len(plugk_host) + len(hk_u8) + len(sk_f) + len(hk32) + len(ring_stg)
