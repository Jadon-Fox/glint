# GLINT (Project 6)
**Project Board:** [`users/Jadon-Fox/projects/6`](https://github.com/users/Jadon-Fox/projects/6) *(Note: legacy `p7_*` filenames/symbols in this repo are historical mislabels; GLINT is **Project 6**, distinct from MMLRPV Project 5 / former Board 7).*  
**Concept SSOT (operator 2026-09-24 / 2026-11-14):** [`CONCEPT_CANONICAL_2026-09-24.md`](CONCEPT_CANONICAL_2026-09-24.md) — **system RAM weight residency + MLIR prefetch + an asynchronous thought pattern for the LLM** so execution runs at **GPU speed** without speed reduction bounded by **PCIe lanes** (`fold/compress → unfold → conditional relational refinement`). Card: `/home/workspace/lookup/cards/glint-concept.md`.

**Current repository tip (implemented, narrower):**
**Gaussian Location INside Tile.**
A 4-bit **plug** names which child lives inside a 16-cell Gaussian **parent tile**. Reconstruction is a lookup, then H-TILE GEMM. Not NF8. Not uniform INT8. Not the `nf4-to-int8` program.

Keep **designed / implemented / demonstrated** separate (`lookup/cards/canonicality-precedence.md`). Do not treat this README as proof of the full conceptual architecture or of latency-neutral unfolding.
```
Ŵ = GLINT_CELLS[hole][plug] × absmax
```
Hole = parent cell (VRAM, same pack as H-TILE qpack). 
Plug = location inside that cell (4 bits). Drop it in → the weight is recognized.
```bash
# on the 3060 (nvcc, sm_86 default)
bash scripts/build_glint_cuda.sh
python3 glint_pin.py --src /path/to/bf16 --out ./glint-pin # GPU encode
python3 glint_pin.py --src tiny --out ./t --allow-cpu # host encode (numpy f32 if present)
python3 glint_verify.py --pin ./glint-pin --src /path/to/bf16 --parity --cuda --quiet --out VERIFY.json
python3 glint_unpin.py --pin ./glint-pin --out ./glint-bf16 # unfold to dense BF16
python3 glint_offset.py
python3 -m pytest -q # GPU test runs only where the .so loads and a device answers

# H-TILE device kernel (object compile + sm_86 register audit; see HTILE_SMEM.md)
mkdir -p ./build && nvcc -O3 -std=c++17 -arch=sm_86 -Xptxas -v -Iinclude -c cuda/glint_htile.cu -o ./build/glint_htile.o
```
**Sharded models:** `--src` takes a file, a dir with `model.safetensors`, or a dir with `model.safetensors.index.json`. Sharded in → same shard names out + a GLINT index; `_glint_cells` rides in the first shard. `config.json` and tokenizer files are copied so the pin stays a model dir.

**Host encode = CUDA bytes.** `glint_np.py` does the kernel's f32 math in the kernel's order (f32 absmax, f32 divide, first-minimum nearest, lo-then-hi nibbles), so a host pin is byte-identical to a `libglint_encode.so` pin. `--force-python` keeps the old pure-Python f64 path. Neither replaces the CUDA product encode.

**Gates (`glint_verify.py`, exit 1 on fail):** layout always (hole/plug = ⌈n/2⌉ B, absmax = ⌈n/bs⌉ f32, zero pad nibble, `_glint_cells` = codec). `--src`: per-module RMSE. `--parity`: host re-encode vs pin bytes (the host-vs-CUDA plug byte gate). `--cuda`: GPU expand vs host expand, max_abs < 1e-5. `scripts/glint_auto.sh` runs it with `VERIFY=layout` (default), `parity`, or `off`.

**Files are spec safetensors:** contiguous data, no inter-tensor or tail padding, so the official `safetensors` reader opens pins and unpinned dirs.
Encode is **CUDA**: raw BF16 bytes go to the GPU; no Python float walk. That was the hour-long path. `libglint_encode.so` required unless `--allow-cpu`.

**H-TILE:** K-contiguous packed loads and shared-memory staging are documented in [`HTILE_SMEM.md`](HTILE_SMEM.md). Device code keeps `GLINT_CELLS` in a `__constant__` table (`cuda/glint_htile.cu`); without that host→symbol copy, `nvcc` device compilation fails on a bare header reference.

**Pitfalls (2026-10-20 fix #4/#6):** Do not add empty-string keys to `pin.json` or offset maps (`''` entries broke `glint_offset.py` and `scripts/glint_auto.sh` asserts). Truncated `=false.` comment debris in headers was cleaned up; if a local branch still has it, sync tip before debugging encode/htile.

INT8 pin stays in [nf4-to-int8](https://github.com/Jadon-Fox/nf4-to-int8) (`--to int8`). Both from BF16; different 256.
Sim is **done** (offset board). Product is CUDA encode + CUDA expand. GPU evidence workflow: [`GROK_BUILD_GPU_TEST.md`](GROK_BUILD_GPU_TEST.md). Orch wire-up: [`GROK_BUILD_ORCH_GLINT_PROMPT.md`](GROK_BUILD_ORCH_GLINT_PROMPT.md).

## Native Binary HANID Prior Reader (`GLNTPR01`) & Schema M4 `CausalBitLedgerRecord64`

`@glint/binary-hanid-prior-reader` (`mechanisms/binary-hanid-prior-reader/`, `include/glint_hanid_prior_v1.h`, `mojo/glint/hanid_prior.mojo`, `tools/glint_hanid_prior_verify.cpp`) provides the zero-Python 32-byte-aligned native `GLNTPR01` relational prior reader (`hanid_prior_v1.bin`, retiring `hanid_relational_prior_loader.py` under Rule 05) and the 64-byte `Schema M4` `CausalBitLedgerRecord64` wire contract (`"schema-m4-causal-bit-ledger-64b/1"`):

- **64-Byte Wire Layout (`alignas(64)` / Mojo `SIMD[DType.uint8, 64]`):**
  - `M4.1` `[0..8)` `overhead_structural_bits`: constitutive operational overhead $O$ above the fraction line (`S27`).
  - `M4.2` `[8..16)` `payload_useful_bits_moved`: active logical payload bits consumed.
  - `M4.3` `[16..24)` `physical_line_or_sector_bits`: unique `32 B` GDDR6 sectors (`* 256`) or `64 B` CPU cache lines (`* 512`).
  - `M4.4` `[24..32)` `speculative_or_pruned_bits`: drafted-then-rejected speculative or conflict-spilled bits.
  - `M4.5` `[32..40)` `committed_bits_generated`: settled causal state bits committed.
  - `[40..48)` `active_clocks_delta`: GPU PTX `%clock64` SM shader cycles (`G2_WARP_LEADER_GATE_SHMEM`, `<= 38` `sm_86` regs, `128 B` `__shared__` epilogue, `0` global atomics, zero `%globaltimer` hotpath probes) or CPU Ring-3 `T4+W3` `RDPMC`/`RDTSCP` active clocks (`S97–S99`).
  - `[48..52)` `mechanism_id_hash32` (32-bit FNV-1a: `0x9914a002` `glint--binary-hanid-prior-reader`, `0xf9381a03` `glint--fold-encode-cells`, `0x1f1e34ea` `glint--htile-unfold-mma`, `0xd6a7e010` `glint--conditional-plug-refinement`, `0x98135907` `glint--ring2-plug-dma-streamer`, `0x2ae66833` `glint--bf16-teacher-costate`), `[52..54)` `stage_gate_id`, `[54]` `route_polarity_code` (`{-1, 0, +1, 0x07}`, enforcing `M4.2 == 0 && M4.4 == 0 && M4.5 == 0` on `0x07 OPEN`), `[55]` `clock_and_plane_flags` (`bit 7 = 0x80 = FLAG_MVE_NOT_METER_LOCK === 1`), `[56..60)` `atms_pruned_branch_count`, and `[60..64)` Castagnoli `CRC32C` (`0x82F63B78`) over `[0..60)`.

## Mode 3 fold — Mojo streamed decode and plug selection (Project 6)

Historical path name `p7_*` / `docs/p7_mode3_fold/`; jurisdiction is **Project 6**, not MMLRPV Project 5.

| Doc | Covers |
|-----|--------|
| [`docs/p7_mode3_fold/MOJO_GLINT_DECODE_2026-11-09.md`](docs/p7_mode3_fold/MOJO_GLINT_DECODE_2026-11-09.md) | Resident vs streamed decode, activation-driven selection arms, Amendment 3 free-running tracking, entry scripts `scripts/p7_mojo_glint_decode.sh` and `scripts/p7_mojo_select_retest.sh` |
| [`docs/p7_mode3_fold/GFOLD_SELECTION_2026-11-15.md`](docs/p7_mode3_fold/GFOLD_SELECTION_2026-11-15.md) | G-fold price rule, two-tier presets (e.g. 12/28), landing headroom vs tracking bars, Nov 2026 measured nulls (no config tracks all prompt sets at preset bytes) |
| [`docs/p7_mode3_fold/GATE_RULES.md`](docs/p7_mode3_fold/GATE_RULES.md) | Preregistered gates and claim class |
| [`docs/p7_mode3_fold/PIN_CODEBOOK_AUTHORITY_2026-11-09.md`](docs/p7_mode3_fold/PIN_CODEBOOK_AUTHORITY_2026-11-09.md) | Embedded `_glint_cells` vs header audit |

**Constraints (read before claiming M6):** teacher-forced PPL/top-1 in `MOJO_GLINT_DECODE` is not free-running tracking; `GFOLD_SELECTION` records that the proposed two-tier preset passes landing headroom but **fails** Amendment 3 agreement on sets A/B/C, and that tracking is **not** monotone in plug bytes. Lake paths cited in those docs are host evidence, not CI.
