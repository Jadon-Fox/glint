# Parameterized ModelConfig, SplitConfig, ArenaGeom, LayerPackLayout, ShardSet, and CLI helpers
# for GLINT Wave 2/3 Mojo 1.0 Runtime (Phi-4-mini 3.8B & microsoft/phi-4 14B, Regimes 1 & 2).

from std.math import ceildiv, log, sqrt
from std.collections import Dict
from std.pathlib import Path
from p7_safetensors import parse_header, STEntry, skip_ws, parse_string, skip_value

comptime WAYS = 8
comptime EMPTY_CTRL_WORD = UInt64(0xC000_FFFF)
comptime DMA_SLAB_BYTES = 16 * 1024 * 1024
comptime DMA_MAX_DESCS = 16384
comptime V_CHUNK_DEFAULT = 16384
comptime STAGED_COPY_CHUNK_BYTES = 64 * 1024 * 1024

def parse_uint(s: String, what: String) raises -> Int:
    if s.byte_length() == 0:
        raise Error(what + " must be a decimal integer")
    var v = 0
    for b in s.as_bytes():
        if b < 48 or b > 57:
            raise Error(what + " must be a decimal integer, got: " + s)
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

def parse_f64_simple(s: String) raises -> Float64:
    var bs = s.as_bytes()
    var n = len(bs)
    var idx = 0
    while idx < n and (bs[idx] == 32 or bs[idx] == 9 or bs[idx] == 13 or bs[idx] == 10):
        idx += 1
    var sign = Float64(1.0)
    if idx < n and bs[idx] == 45:
        sign = Float64(-1.0)
        idx += 1
    elif idx < n and bs[idx] == 43:
        idx += 1
    var val = Float64(0.0)
    var digits = 0
    while idx < n and bs[idx] >= 48 and bs[idx] <= 57:
        val = val * 10.0 + Float64(Int(bs[idx]) - 48)
        idx += 1
        digits += 1
    if idx < n and bs[idx] == 46:
        idx += 1
        var place = Float64(0.1)
        while idx < n and bs[idx] >= 48 and bs[idx] <= 57:
            val += Float64(Int(bs[idx]) - 48) * place
            place *= 0.1
            idx += 1
            digits += 1
    if digits == 0:
        raise Error("invalid float: " + s)
    if idx < n and (bs[idx] == 101 or bs[idx] == 69):
        idx += 1
        var esign = 1
        if idx < n and bs[idx] == 45:
            esign = -1
            idx += 1
        elif idx < n and bs[idx] == 43:
            idx += 1
        var exp_v = 0
        while idx < n and bs[idx] >= 48 and bs[idx] <= 57:
            exp_v = exp_v * 10 + (Int(bs[idx]) - 48)
            idx += 1
        var p10 = Float64(1.0)
        for _ in range(exp_v):
            if esign >= 0:
                p10 *= 10.0
            else:
                p10 *= 0.1
        val = val * p10
    return sign * val

def align_up(x: Int, a: Int) -> Int:
    return ((x + a - 1) // a) * a

def pick_ksg(kdim: Int) -> Int:
    # Select splits_c ksg so K % (64 * ksg) == 0 and kslice = K // ksg <= 512.
    var blocks = kdim // 64
    var best = blocks
    for ksg in range(16, blocks + 1):
        if blocks % ksg == 0 and (kdim // ksg) <= 512:
            best = ksg
            if ksg >= 20:
                return best
    return best

struct ModelConfig(Copyable, Movable):
    var arch_name: String
    var h_dim: Int
    var inter_dim: Int
    var nq: Int
    var nkv: Int
    var hd: Int
    var rot_dim: Int
    var qkv_dim: Int
    var vocab_size: Int
    var n_layers: Int
    var tied_emb: Bool
    var eps: Float32
    var rope_theta: Float64
    var rope_scale: Float32
    var gqa_group: Int
    var max_k_in: Int
    var max_n_out: Int
    var small_row_bytes: Int
    var med_row_bytes: Int
    var large_row_bytes: Int
    var kin: List[Int]
    var nout: List[Int]
    var row_b: List[Int]
    var splits_c: List[Int]
    var max_part_g_per_col: Int

    def __init__(
        out self,
        arch_name: String,
        h_dim: Int,
        inter_dim: Int,
        nq: Int,
        nkv: Int,
        hd: Int,
        rot_dim: Int,
        vocab_size: Int,
        n_layers: Int,
        tied_emb: Bool,
        eps: Float32,
        rope_theta: Float64,
        rope_scale: Float32,
    ):
        self.arch_name = arch_name
        self.h_dim = h_dim
        self.inter_dim = inter_dim
        self.nq = nq
        self.nkv = nkv
        self.hd = hd
        self.rot_dim = rot_dim
        self.qkv_dim = (nq + 2 * nkv) * hd
        self.vocab_size = vocab_size
        self.n_layers = n_layers
        self.tied_emb = tied_emb
        self.eps = eps
        self.rope_theta = rope_theta
        self.rope_scale = rope_scale
        self.gqa_group = nq // nkv
        self.max_k_in = h_dim if h_dim >= inter_dim else inter_dim
        var n_gu = 2 * inter_dim
        self.max_n_out = self.qkv_dim if self.qkv_dim >= n_gu else n_gu
        self.small_row_bytes = h_dim // 2
        self.med_row_bytes = self.qkv_dim // 2
        self.large_row_bytes = inter_dim
        self.kin = [h_dim, h_dim, h_dim, inter_dim]
        self.nout = [self.qkv_dim, h_dim, n_gu, h_dim]
        self.row_b = [self.med_row_bytes, self.small_row_bytes, self.large_row_bytes, self.small_row_bytes]
        var ks_h = pick_ksg(h_dim)
        var ks_i = pick_ksg(inter_dim)
        if h_dim == 3072 and inter_dim == 8192:
            ks_h = 24
            ks_i = 32
        elif h_dim == 5120 and inter_dim == 17920:
            ks_h = 20
            ks_i = 40
        self.splits_c = [ks_h, ks_h, ks_h, ks_i]
        var mp = 0
        for c in range(4):
            var p = self.splits_c[c] * self.nout[c]
            if p > mp:
                mp = p
        self.max_part_g_per_col = mp

    @staticmethod
    def phi4_mini() -> ModelConfig:
        return ModelConfig(
            "phi4_mini", 3072, 8192, 24, 8, 128, 96, 200064, 32, True,
            Float32(1e-5), 10000.0, Float32(1.1902380714238083),
        )

    @staticmethod
    def phi4_14b() -> ModelConfig:
        return ModelConfig(
            "phi4_14b", 5120, 17920, 40, 10, 128, 128, 100352, 40, False,
            Float32(1e-5), 250000.0, Float32(1.0),
        )

    @staticmethod
    def from_model_dir(model_dir: String, arch_override: String) raises -> ModelConfig:
        if arch_override == "phi4_mini":
            return ModelConfig.phi4_mini()
        if arch_override == "phi4_14b":
            return ModelConfig.phi4_14b()
        if arch_override != "auto":
            raise Error("Unsupported --arch: " + arch_override)
        var cfg_path = model_dir + "/config.json"
        if not Path(cfg_path).exists():
            return ModelConfig.phi4_mini()
        var txt = open(cfg_path, "r").read()
        var h = _json_int(txt, "hidden_size", 3072)
        var inter = _json_int(txt, "intermediate_size", 8192)
        var nq = _json_int(txt, "num_attention_heads", 24)
        var nkv = _json_int(txt, "num_key_value_heads", 8)
        var layers = _json_int(txt, "num_hidden_layers", 32)
        var vocab = _json_int(txt, "vocab_size", 200064)
        var tied = _json_bool(txt, "tie_word_embeddings", True)
        var theta = _json_float(txt, "rope_theta", 10000.0)
        var eps_f = Float32(_json_float(txt, "rms_norm_eps", 1e-5))
        var prf = _json_float(txt, "partial_rotary_factor", 1.0)
        var hd = h // nq
        var rot = Int(Float64(hd) * prf + 0.5)
        var scale = Float32(1.0)
        if "longrope" in txt:
            var max_pos = _json_float(txt, "max_position_embeddings", 131072.0)
            var orig_pos = _json_float(txt, "original_max_position_embeddings", 4096.0)
            if orig_pos > 1.0 and max_pos > orig_pos:
                scale = Float32(sqrt(1.0 + log(max_pos / orig_pos) / log(orig_pos)))
        var name = String("phi4_14b") if (h == 5120 and layers == 40) else (String("phi4_mini") if (h == 3072 and layers == 32) else String("phi3_custom"))
        return ModelConfig(name, h, inter, nq, nkv, hd, rot, vocab, layers, tied, eps_f, theta, scale)

def _find_json_key_val_start(txt: String, key: String) -> Int:
    var pat = String("\"") + key + String("\"")
    var bs = txt.as_bytes()
    var pb = pat.as_bytes()
    var n = len(bs)
    var pn = len(pb)
    var i = 0
    while i + pn < n:
        var ok = True
        for j in range(pn):
            if bs[i + j] != pb[j]:
                ok = False
                break
        if ok:
            var k = i + pn
            while k < n and (bs[k] == 32 or bs[k] == 9 or bs[k] == 10 or bs[k] == 13):
                k += 1
            if k < n and bs[k] == 58:
                k += 1
                while k < n and (bs[k] == 32 or bs[k] == 9 or bs[k] == 10 or bs[k] == 13):
                    k += 1
                return k
        i += 1
    return -1

def _json_int(txt: String, key: String, default_v: Int) -> Int:
    var pos = _find_json_key_val_start(txt, key)
    if pos < 0:
        return default_v
    var bs = txt.as_bytes()
    var v = 0
    var have = False
    while pos < len(bs) and bs[pos] >= 48 and bs[pos] <= 57:
        v = v * 10 + Int(bs[pos]) - 48
        pos += 1
        have = True
    return v if have else default_v

def _json_bool(txt: String, key: String, default_v: Bool) -> Bool:
    var pos = _find_json_key_val_start(txt, key)
    if pos < 0:
        return default_v
    var bs = txt.as_bytes()
    if pos + 4 <= len(bs) and bs[pos] == 116 and bs[pos + 1] == 114 and bs[pos + 2] == 117 and bs[pos + 3] == 101:
        return True
    if pos + 5 <= len(bs) and bs[pos] == 102 and bs[pos + 1] == 97 and bs[pos + 2] == 108 and bs[pos + 3] == 115 and bs[pos + 4] == 101:
        return False
    return default_v

def _json_float(txt: String, key: String, default_v: Float64) raises -> Float64:
    var pos = _find_json_key_val_start(txt, key)
    if pos < 0:
        return default_v
    var bs = txt.as_bytes()
    var end = pos
    while end < len(bs):
        var c = bs[end]
        if (c >= 48 and c <= 57) or c == 45 or c == 43 or c == 46 or c == 101 or c == 69:
            end += 1
        else:
            break
    if end == pos:
        return default_v
    return parse_f64_simple(String(unsafe_from_utf8=txt.as_bytes()[pos:end]))

struct ArenaGeom(Copyable, Movable):
    var n_layers: Int
    var h_dim: Int
    var sets_small_med: Int
    var sets_large: Int
    var slots_small_med: Int
    var slots_large: Int
    var slots_per_layer: Int
    var total_arena_slots: Int
    var small_row_bytes: Int
    var med_row_bytes: Int
    var large_row_bytes: Int
    var small_total_bytes: Int
    var med_total_bytes: Int
    var large_total_bytes: Int
    var bitset_words_per_layer: Int
    var bitset_words_per_plane: Int
    var bitset_total_words: Int
    var dma_slab_bytes: Int
    var dma_max_descs: Int
    var pool_data_bytes: Int
    var pool_total_bytes: Int
    var pool_total_mib: Float64

    def __init__(out self, cfg: ModelConfig, pool_mib: Float64) raises:
        self.n_layers = cfg.n_layers
        self.h_dim = cfg.h_dim
        self.small_row_bytes = cfg.small_row_bytes
        self.med_row_bytes = cfg.med_row_bytes
        self.large_row_bytes = cfg.large_row_bytes
        self.bitset_words_per_layer = ceildiv(3 * cfg.h_dim + cfg.inter_dim, 64)
        self.bitset_words_per_plane = cfg.n_layers * self.bitset_words_per_layer
        self.bitset_total_words = 8 * self.bitset_words_per_plane
        self.dma_slab_bytes = DMA_SLAB_BYTES
        self.dma_max_descs = DMA_MAX_DESCS

        var fixed_overhead = self.dma_slab_bytes + self.dma_max_descs * 16 + self.bitset_total_words * 8
        var budget_bytes = Int(pool_mib * 1024.0 * 1024.0)
        if budget_bytes <= fixed_overhead + cfg.n_layers * WAYS * (2 * self.small_row_bytes + self.med_row_bytes + self.large_row_bytes + 32):
            raise Error("pool_mib too small for CacheArena overhead: " + String(pool_mib))
        var avail = Float64(budget_bytes - fixed_overhead)
        var ratio_lg = 152.0 / 175.0
        var per_set_cost = Float64(cfg.n_layers * WAYS) * (
            Float64(2 * self.small_row_bytes + self.med_row_bytes + 24)
            + Float64(self.large_row_bytes + 8) * ratio_lg
        )
        var s_sm = Int(avail / per_set_cost)
        var s_lg = Int(Float64(s_sm) * ratio_lg)
        if s_sm < 1 or s_lg < 1:
            raise Error("CacheArena sets collapsed under pool_mib=" + String(pool_mib))
        # Ensure total <= budget_bytes
        while True:
            var sm_slots = s_sm * WAYS
            var lg_slots = s_lg * WAYS
            var data_b = cfg.n_layers * (2 * sm_slots * self.small_row_bytes + sm_slots * self.med_row_bytes + lg_slots * self.large_row_bytes)
            var ctrl_b = cfg.n_layers * (3 * sm_slots + lg_slots) * 8
            if data_b + ctrl_b + fixed_overhead <= budget_bytes:
                break
            if s_lg > 1 and (s_lg * 175 > s_sm * 152):
                s_lg -= 1
            else:
                s_sm -= 1
                s_lg = Int(Float64(s_sm) * ratio_lg)
                if s_sm < 1 or s_lg < 1:
                    raise Error("CacheArena cannot fit within pool_mib=" + String(pool_mib))

        self.sets_small_med = s_sm
        self.sets_large = s_lg
        self.slots_small_med = s_sm * WAYS
        self.slots_large = s_lg * WAYS
        self.slots_per_layer = self.slots_small_med * 3 + self.slots_large
        self.total_arena_slots = cfg.n_layers * self.slots_per_layer
        self.small_total_bytes = 2 * cfg.n_layers * self.slots_small_med * self.small_row_bytes
        self.med_total_bytes = cfg.n_layers * self.slots_small_med * self.med_row_bytes
        self.large_total_bytes = cfg.n_layers * self.slots_large * self.large_row_bytes
        self.pool_data_bytes = self.small_total_bytes + self.med_total_bytes + self.large_total_bytes
        self.pool_total_bytes = self.pool_data_bytes + self.total_arena_slots * 8 + fixed_overhead
        self.pool_total_mib = Float64(self.pool_total_bytes) / (1024.0 * 1024.0)

    def ctrl_base(self, lin_id: Int) -> Int:
        var lr = lin_id >> 2
        var c = lin_id & 3
        var off = 0
        if c == 1:
            off = self.slots_small_med
        elif c == 2:
            off = 2 * self.slots_small_med
        elif c == 3:
            off = 2 * self.slots_small_med + self.slots_large
        return lr * self.slots_per_layer + off

    def bucket_slot_base(self, lin_id: Int) -> Int:
        var lr = lin_id >> 2
        var c = lin_id & 3
        if c == 0 or c == 2:
            return lr * (self.slots_small_med if c == 0 else self.slots_large)
        elif c == 1:
            return (lr * 2) * self.slots_small_med
        else:
            return (lr * 2 + 1) * self.slots_small_med

    def bitset_word_off(self, lin_id: Int) -> Int:
        var lr = lin_id >> 2
        var c = lin_id & 3
        var h_words = self.h_dim // 64
        return lr * self.bitset_words_per_layer + c * h_words

struct LayerPackLayout(Copyable, Movable):
    var off_hole: List[Int]
    var off_scales: List[Int]
    var off_srow: List[Int]
    var off_coll2: List[Int]
    var off_in_norm: Int
    var off_post_norm: Int
    var total_bytes: Int

    def __init__(out self, cfg: ModelConfig):
        self.off_hole = List[Int]()
        self.off_scales = List[Int]()
        self.off_srow = List[Int]()
        self.off_coll2 = List[Int]()
        var cur = 0
        for c in range(4):
            cur = align_up(cur, 64)
            self.off_hole.append(cur)
            cur += cfg.nout[c] * cfg.kin[c] // 2
            cur = align_up(cur, 64)
            self.off_scales.append(cur)
            cur += (cfg.nout[c] * cfg.kin[c] // 64) * 4
            cur = align_up(cur, 64)
            self.off_srow.append(cur)
            cur += cfg.nout[c] * 4
            cur = align_up(cur, 64)
            self.off_coll2.append(cur)
            cur += cfg.kin[c] * 4
        cur = align_up(cur, 64)
        self.off_in_norm = cur
        cur += cfg.h_dim * 2
        cur = align_up(cur, 64)
        self.off_post_norm = cur
        cur += cfg.h_dim * 2
        self.total_bytes = align_up(cur, 64)

struct SplitConfig(Copyable, Movable):
    var regime: Int
    var vram_cap_mib: Float64
    var fold_ring_slots: Int
    var pool_mib: Float64
    var ctx_len: Int
    var v_chunk: Int
    var memlock_mode_req: String

    def __init__(
        out self,
        regime: Int,
        vram_cap_mib: Float64,
        fold_ring_slots: Int,
        pool_mib: Float64,
        ctx_len: Int,
        v_chunk: Int,
        memlock_mode_req: String,
    ):
        self.regime = regime
        self.vram_cap_mib = vram_cap_mib
        self.fold_ring_slots = fold_ring_slots
        self.pool_mib = pool_mib
        self.ctx_len = ctx_len
        self.v_chunk = v_chunk
        self.memlock_mode_req = memlock_mode_req

def compute_attributable_vram_bytes(
    cfg: ModelConfig,
    split: SplitConfig,
    arena: ArenaGeom,
    layout: LayerPackLayout,
    max_k: Int,
    ks_corr: Int,
    ref_ctx_len: Int,
) -> Int:
    # Weights / ring buffers
    var weights_b = 0
    if split.regime == 1:
        weights_b += cfg.vocab_size * cfg.h_dim * 2
        if not cfg.tied_emb:
            weights_b += cfg.vocab_size * cfg.h_dim * 2
        weights_b += cfg.n_layers * layout.total_bytes
        weights_b += cfg.h_dim * 2  # fnorm
    else:
        weights_b += split.fold_ring_slots * layout.total_bytes
        var v_c = split.v_chunk if split.v_chunk < cfg.vocab_size else cfg.vocab_size
        weights_b += 2 * v_c * cfg.h_dim * 2  # double-buffered lm_head tiles
        weights_b += max_k * cfg.h_dim * 2      # x_emb_dev host-gathered input tokens
        weights_b += cfg.h_dim * 2              # fnorm

    # KV caches (Float32)
    var kv_b = 2 * cfg.n_layers * split.ctx_len * cfg.nkv * cfg.hd * 4
    var ref_kv_b = 2 * cfg.n_layers * ref_ctx_len * cfg.nkv * cfg.hd * 4

    # Activations + GEMV/Corr partials + selector scratch + logits
    var act_b = (
        max_k * cfg.h_dim * 4 * 4                  # x, attn, proj, down
        + max_k * cfg.h_dim * 2 * 2                # hbf, attnb
        + max_k * cfg.qkv_dim * 4 * 2              # qkv, rp
        + max_k * cfg.nq * 8 * 4 * 2               # att_pm, att_pd
        + max_k * cfg.nq * 8 * cfg.hd * 4          # att_pa
        + max_k * 2 * cfg.inter_dim * 4            # gu
        + max_k * cfg.inter_dim * (4 + 2)          # act, actb
        + max_k * cfg.vocab_size * 4               # lg
        + max_k * cfg.max_part_g_per_col * 4       # part_g
        + max_k * ks_corr * cfg.max_n_out * 4      # part_buf
        + max_k * cfg.max_k_in * 4 * 2             # sel_ch_dev, sel_slot_dev
        + cfg.n_layers * 4 * cfg.max_k_in * 4      # union_flags_dev
        + 2 * cfg.max_k_in * 4                     # miss_list_dev
        + split.ctx_len * (cfg.rot_dim // 2) * 4 * 2  # ct, st
    )
    return weights_b + kv_b + ref_kv_b + act_b + arena.pool_total_bytes

struct ShardHeader(Copyable, Movable):
    var path: String
    var data_offset: Int
    var entries: List[STEntry]
    var index_by_name: Dict[String, Int]

    def __init__(out self, path: String) raises:
        self.path = path
        var f = open(path, "r")
        var h8 = f.read_bytes(8)
        if len(h8) < 8:
            raise Error("truncated safetensors header: " + path)
        var hl = 0
        for k in range(8):
            hl |= Int(h8[k]) << (8 * k)
        var hb = f.read_bytes(hl)
        self.data_offset = 8 + hl
        self.entries = parse_header(Span(hb))
        self.index_by_name = Dict[String, Int]()
        for i in range(len(self.entries)):
            self.index_by_name[self.entries[i].name] = i

def _parse_weight_map(index_txt: String) raises -> Dict[String, String]:
    var out = Dict[String, String]()
    var b = index_txt.as_bytes()
    var pos = _find_json_key_val_start(index_txt, "weight_map")
    if pos < 0:
        raise Error("model.safetensors.index.json missing weight_map")
    var i = pos
    skip_ws(b, i)
    if b[i] != 123:
        raise Error("weight_map expected '{'")
    i += 1
    while True:
        skip_ws(b, i)
        if b[i] == 125:
            break
        var k = parse_string(b, i)
        skip_ws(b, i)
        i += 1  # ':'
        var v = parse_string(b, i)
        out[k] = v
        skip_ws(b, i)
        if b[i] == 44:
            i += 1
    return out^

struct ShardSet(Copyable, Movable):
    var shards: List[ShardHeader]
    var shard_for_tensor: Dict[String, Int]

    def __init__(out self, path_or_dir: String) raises:
        self.shards = List[ShardHeader]()
        self.shard_for_tensor = Dict[String, Int]()
        var p = Path(path_or_dir)
        if not p.exists():
            raise Error("SafeTensors path does not exist: " + path_or_dir)
        if p.is_file():
            self.shards.append(ShardHeader(path_or_dir))
            for i in range(len(self.shards[0].entries)):
                self.shard_for_tensor[self.shards[0].entries[i].name] = 0
            return

        var index_path = path_or_dir + "/model.safetensors.index.json"
        if Path(index_path).exists():
            var wmap = _parse_weight_map(open(index_path, "r").read())
            var file_to_idx = Dict[String, Int]()
            for item in wmap.items():
                var fname = item.value
                var s_idx = file_to_idx.get(fname, -1)
                if s_idx < 0:
                    s_idx = len(self.shards)
                    self.shards.append(ShardHeader(path_or_dir + "/" + fname))
                    file_to_idx[fname] = s_idx
                self.shard_for_tensor[item.key] = s_idx
            return

        var single_path = path_or_dir + "/model.safetensors"
        if Path(single_path).exists():
            self.shards.append(ShardHeader(single_path))
            for i in range(len(self.shards[0].entries)):
                self.shard_for_tensor[self.shards[0].entries[i].name] = 0
            return

        # Probe model-00001-of-NNNNN.safetensors for N in 1..64
        var found_n = 0
        for total_n in range(1, 65):
            var cand = path_or_dir + "/model-00001-of-" + _pad5(total_n) + ".safetensors"
            if Path(cand).exists():
                found_n = total_n
                break
        if found_n == 0:
            raise Error("No safetensors index or shard files found in " + path_or_dir)
        for si in range(1, found_n + 1):
            var sp = path_or_dir + "/model-" + _pad5(si) + "-of-" + _pad5(found_n) + ".safetensors"
            var s_idx = len(self.shards)
            self.shards.append(ShardHeader(sp))
            for i in range(len(self.shards[s_idx].entries)):
                self.shard_for_tensor[self.shards[s_idx].entries[i].name] = s_idx

    def has_tensor(self, name: String) -> Bool:
        return self.shard_for_tensor.get(name, -1) >= 0

    def read_tensor_bytes(self, name: String, expected_bytes: Int, expected_dtype: String) raises -> List[UInt8]:
        var s_idx = self.shard_for_tensor.get(name, -1)
        if s_idx < 0:
            raise Error("Missing tensor in ShardSet: " + name)
        var e_idx = self.shards[s_idx].index_by_name.get(name, -1)
        if e_idx < 0:
            raise Error("Tensor index mismatch for: " + name)
        var ent = self.shards[s_idx].entries[e_idx].copy()
        var nbytes = ent.end - ent.begin
        if expected_dtype != "" and ent.dtype != expected_dtype:
            raise Error("Tensor dtype mismatch for " + name + ": expected " + expected_dtype + ", got " + ent.dtype)
        if expected_bytes > 0 and nbytes != expected_bytes:
            raise Error("Tensor byte size mismatch for " + name + ": expected " + String(expected_bytes) + ", got " + String(nbytes))
        var f = open(self.shards[s_idx].path, "r")
        _ = f.seek(self.shards[s_idx].data_offset + ent.begin)
        return f.read_bytes(nbytes)

    def read_tensor_into_ptr[
        o: MutOrigin
    ](self, name: String, expected_bytes: Int, expected_dtype: String, dst: MutPointer[UInt8, o]) raises:
        var s_idx = self.shard_for_tensor.get(name, -1)
        if s_idx < 0:
            raise Error("Missing tensor in ShardSet: " + name)
        var e_idx = self.shards[s_idx].index_by_name.get(name, -1)
        if e_idx < 0:
            raise Error("Tensor index mismatch for: " + name)
        var ent = self.shards[s_idx].entries[e_idx].copy()
        var total = ent.end - ent.begin
        if expected_dtype != "" and ent.dtype != expected_dtype:
            raise Error("Tensor dtype mismatch for " + name + ": expected " + expected_dtype + ", got " + ent.dtype)
        if expected_bytes > 0 and total != expected_bytes:
            raise Error("Tensor byte size mismatch for " + name + ": expected " + String(expected_bytes) + ", got " + String(total))
        var f = open(self.shards[s_idx].path, "r")
        _ = f.seek(self.shards[s_idx].data_offset + ent.begin)
        var chunk_sz = 16 * 1024 * 1024
        var off = 0
        while off < total:
            var take = chunk_sz if (off + chunk_sz <= total) else (total - off)
            var chunk = f.read_bytes(take)
            if len(chunk) != take:
                raise Error("Short read on tensor " + name)
            for i in range(take):
                dst[unsafe_offset=off + i] = chunk[i]
            off += take

    def read_tensor_slice_into[
        o: MutOrigin
    ](
        self,
        name: String,
        byte_offset: Int,
        nbytes: Int,
        expected_dtype: String,
        dst: MutPointer[UInt8, o],
    ) raises:
        var s_idx = self.shard_for_tensor.get(name, -1)
        if s_idx < 0:
            raise Error("Missing tensor in ShardSet: " + name)
        var e_idx = self.shards[s_idx].index_by_name.get(name, -1)
        if e_idx < 0:
            raise Error("Tensor index mismatch for: " + name)
        var ent = self.shards[s_idx].entries[e_idx].copy()
        if expected_dtype != "" and ent.dtype != expected_dtype:
            raise Error("Tensor dtype mismatch for " + name + ": expected " + expected_dtype + ", got " + ent.dtype)
        var total = ent.end - ent.begin
        if byte_offset + nbytes > total:
            raise Error("Slice out of bounds for " + name)
        var f = open(self.shards[s_idx].path, "r")
        _ = f.seek(self.shards[s_idx].data_offset + ent.begin + byte_offset)
        var chunk = f.read_bytes(nbytes)
        for i in range(nbytes):
            dst[unsafe_offset=i] = chunk[i]

def _pad5(n: Int) -> String:
    var s = String(n)
    while s.byte_length() < 5:
        s = String("0") + s
    return s^

def parse_rlimit_memlock_kib() -> Tuple[Int, Bool]:
    try:
        var txt = open("/proc/self/limits", "r").read()
        var lines = txt.split("\n")
        for ln_s in lines:
            var ln = String(ln_s)
            if "Max locked memory" in ln:
                if "unlimited" in ln:
                    return (0, True)
                var ints = parse_ints(ln)
                if len(ints) >= 1:
                    return (ints[0] // 1024, False)
    except:
        pass
    return (8192, False)
