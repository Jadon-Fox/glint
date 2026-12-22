# `@glint/binary-hanid-prior-reader` (`WC-6` — `GLNTPR01` `hanid_prior_v1.bin`)

Native 32-byte-aligned little-endian binary HANID relational prior sidecar reader for GLINT (Project 6), retiring `hanid_relational_prior_loader.py` from the runtime progress path (Rule 05: Zero Python Hotpath, Zero SQLite).

## Binary Wire Layout (`32 B` Header + `N × 32 B` `alignas(32)` Records)

- **Header (`32 B`):**
  - `[0..7]` `magic`: `"GLNTPR01"`
  - `[8..11]` `version`: `uint32_t == 1`
  - `[12..15]` `record_count`: `uint32_t`
  - `[16..19]` `open_0x07_folded_count`: `uint32_t` (**MUST `== 0`** or fail closed)
  - `[20..23]` `forced_offset_count`: `uint32_t` (**MUST `== 0`** or fail closed)
  - `[24..27]` `header_flags`: `uint32_t == 0`
  - `[28..31]` `header_crc32c`: Castagnoli CRC32C over bytes `[0..27]`
- **Record (`32 B`, `alignas(32)`):**
  - `[0..7]` `hanid64`: `uint64_t` (`!= 0` and `(hanid64 >> 56) != 0x07`)
  - `[8..15]` `weight_num`: `int64_t` (signed numerator of exact-rational G-FOLD costate sensitivity $g_j$)
  - `[16..23]` `weight_den`: `uint64_t` (`> 0`, denominator of $g_j = \text{weight\_num} / \text{weight\_den}$)
  - `[24..27]` `flags`: `uint32_t` (`0x1 = PLACED`, `0x2 = DATUM_000`)
  - `[28..31]` `record_crc32c`: Castagnoli CRC32C over bytes `[0..27]`

## Components

- `include/glint_hanid_prior_v1.h`: C11 / C++20 / CUDA header-only ABI, CRC32C validator, encoder, `__int128` exact-rational comparator, `Schema M4` `64-byte` `CausalBitLedgerRecord64` (enforcing `0x07 OPEN` zero-downstream lock `M4.2 == 0 && M4.4 == 0 && M4.5 == 0` and `bit 7 = 0x80 = FLAG_MVE_NOT_METER_LOCK`), canonical system-temp & `..` traversal path guard, CPU Ring-3 `T4+W3` `DualTierActiveClockReader`, and GPU `G2_WARP_LEADER_GATE_SHMEM` (`%clock64` + `__match_any_sync` `32B` GDDR6 sector `1.000x` coalescing + `128 B` `__shared__` epilogue, `<= 38` `sm_86` regs, `0` spills, `0` atomics).
- `tools/glint_hanid_prior_verify.cpp`: C++20/CUDA read-only `mmap` table loader, CLI verifier (`--verify`), sample emitter (`--emit-sample`), `64 B` ledger emitter (`--emit-ledger`), and fail-closed `--self-test`.
- `mojo/glint/hanid_prior.mojo`: Mojo 1.0 (`def`/`var`/`comptime`) `GlintHanidPriorTableV1` & `CausalBitLedgerRecord64` (`SIMD[DType.uint8, 64]`), parser, encoder, file loader, and 128-bit exact-rational costate comparator.
- `mojo/test_hanid_prior.mojo`: Mojo 1.0 `TestSuite` unit + cross-language C++20/CUDA `GLNTPR01` & `CausalBitLedgerRecord64` wire-parity verifier.
