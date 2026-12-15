"""Strictly read-only CoordinateCodec / ExternalTopologyRecord snapshot prior loader for GLINT
(Project 6 — closing FP1_CONSTRUCT3_RELATIONAL_WEB_SEVERED_WARNING under 2026-12-11 Ruling #1).

Reads an immutable, SHA-256-verified JSONL snapshot of exported 3D/4D/5D topology sidecars
without importing or mutating research-ledger, mam-database, or diagnostic-memory-database.

Invariants enforced fail-closed:
  1. Snapshot file SHA-256 fixity (when expected_sha256 is supplied).
  2. Zero forced offsets (`forcedOffsetApplied is False`, no `q16`/`q_eighth`/`q30`/`q12`,
     no `+Z` uplift, Vogel spiral, suffix heuristic, radial clamp, or collision jitter codecs).
  3. `[0, 0, 0]` (`000` 3D datum) is valid when `status == 'PLACED'`.
  4. `OPEN_0x07` (`0x07` TagByte / `OPEN.*`) nodes carry zero force and are strictly excluded
     from folded G-fold prior weights (`open_0x07_nodes_folded == 0`).
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re
from typing import Any, Mapping

FORBIDDEN_FIXED_POINT_KEYS = frozenset(
    {"q16", "q_eighth", "quantized_q_eighth", "q30", "q12", "vogel_spiral", "plus_z_uplift", "collision_jitter"}
)
FORBIDDEN_CODEC_RE = re.compile(
    r"(?:plus[_-]?z[_-]?uplift|\+z|vogel[_-]?spiral|suffix[_-]?heuristic|radial[_-]?clamp|collision[_-]?jitter|q_eighth|q16|q30|q12)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class LoadedRelationalPriorNode:
    canonical_key: str
    hanid64_int: int
    map_version: str
    codec_id: str
    position_3axis_q: tuple[Fraction, Fraction, Fraction]
    witness_count: int
    prior_weight_q: Fraction


@dataclass(frozen=True)
class RelationalPriorSnapshot:
    snapshot_sha256: str
    total_rows_scanned: int
    placed_nodes: tuple[LoadedRelationalPriorNode, ...]
    excluded_open_0x07_keys: tuple[str, ...]
    open_0x07_nodes_folded: int
    read_only_verified: bool


def _parse_hanid64(val: Any) -> int:
    if isinstance(val, int) and not isinstance(val, bool):
        if val < 0:
            raise ValueError(f"hanid64 must be non-negative: {val}")
        return val
    if isinstance(val, str):
        s = val.strip()
        if s.startswith("bigint:"):
            s = s[len("bigint:") :]
        parsed = int(s, 16) if s.lower().startswith("0x") else int(s, 10)
        if parsed < 0:
            raise ValueError(f"hanid64 must be non-negative: {val}")
        return parsed
    raise ValueError(f"Unsupported hanid64 encoding: {val!r}")


def _is_open_0x07_hanid64(hanid64_int: int) -> bool:
    return ((hanid64_int >> 56) & 0xFF) == 0x07


def _scan_no_forced_offsets(obj: Any, path_label: str = "record") -> None:
    if isinstance(obj, Mapping):
        if "forcedOffsetApplied" in obj and obj["forcedOffsetApplied"] is not False:
            raise ValueError(f"NO_FORCED_OFFSETS_VIOLATION: {path_label}.forcedOffsetApplied must be False")
        if "forced_offset_applied" in obj and obj["forced_offset_applied"] not in (False, 0):
            raise ValueError(f"NO_FORCED_OFFSETS_VIOLATION: {path_label}.forced_offset_applied must be False")
        for k, v in obj.items():
            kl = str(k).lower()
            if kl in FORBIDDEN_FIXED_POINT_KEYS or FORBIDDEN_CODEC_RE.search(kl):
                raise ValueError(f"NO_FORCED_OFFSETS_VIOLATION: forbidden fixed-point/offset key '{path_label}.{k}'")
            if kl in ("codecid", "codec_id", "offsetcodec", "offsetmethod") and isinstance(v, str):
                if FORBIDDEN_CODEC_RE.search(v):
                    raise ValueError(f"NO_FORCED_OFFSETS_VIOLATION: forbidden codecId '{v}' at {path_label}.{k}")
            _scan_no_forced_offsets(v, f"{path_label}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _scan_no_forced_offsets(item, f"{path_label}[{idx}]")


def _parse_three_axis_q(vec: Any) -> tuple[Fraction, Fraction, Fraction]:
    if isinstance(vec, Mapping):
        for axis in ("x", "y", "z"):
            if axis not in vec:
                raise ValueError(f"Missing 3-axis component '{axis}' in {vec!r}")
        return (Fraction(str(vec["x"])), Fraction(str(vec["y"])), Fraction(str(vec["z"])))
    if isinstance(vec, list) and len(vec) == 3:
        return (Fraction(str(vec[0])), Fraction(str(vec[1])), Fraction(str(vec[2])))
    raise ValueError(f"Expected 3-axis coordinate mapping {{x, y, z}} or 3-element list, got {vec!r}")


def load_hanid_relational_priors_jsonl(
    snapshot_path: str | Path,
    *,
    expected_sha256: str | None = None,
) -> RelationalPriorSnapshot:
    """Load an immutable CoordinateCodec / ExternalTopologyRecord JSONL snapshot strictly read-only."""
    path = Path(snapshot_path)
    raw_bytes = path.read_bytes()
    actual_sha = sha256(raw_bytes).hexdigest()
    if expected_sha256 is not None and actual_sha != expected_sha256.strip().lower():
        raise ValueError(f"Snapshot SHA-256 mismatch: expected {expected_sha256}, got {actual_sha}")

    placed: list[LoadedRelationalPriorNode] = []
    excluded_open: list[str] = []
    total_rows = 0

    for line_no, raw_line in enumerate(raw_bytes.decode("utf-8").splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        total_rows += 1
        row = json.loads(stripped)
        if not isinstance(row, Mapping):
            raise ValueError(f"Line {line_no}: expected JSON object")

        _scan_no_forced_offsets(row, f"line[{line_no}]")

        topo = row.get("topologyRecord") if isinstance(row.get("topologyRecord"), Mapping) else row
        m2 = row.get("manifold2") if isinstance(row.get("manifold2"), Mapping) else row

        canonical_key = str(row.get("canonicalKey") or row.get("hanid") or f"row_{line_no}").strip()
        if canonical_key == "0000":
            raise ValueError(f"Line {line_no}: 0000 gauge datum is forbidden as a prior node endpoint")

        status = str(row.get("status") or topo.get("placementState") or m2.get("status") or "").strip()
        hanid64_raw = topo.get("hanid64", m2.get("hanid64", row.get("hanid64")))
        hanid64_int = _parse_hanid64(hanid64_raw) if hanid64_raw is not None else 0

        is_open = (
            status in ("OPEN_0x07", "UNPLACED")
            or canonical_key.startswith("OPEN.")
            or (hanid64_raw is not None and _is_open_0x07_hanid64(hanid64_int))
        )
        if is_open:
            pos_candidate = m2.get("position3Axis", row.get("position3Axis", row.get("rational_position")))
            if pos_candidate is not None and pos_candidate != "OPEN_missing":
                raise ValueError(f"Line {line_no}: OPEN_0x07 node '{canonical_key}' must not carry fabricated coordinates")
            excluded_open.append(canonical_key)
            continue

        if status != "PLACED":
            raise ValueError(f"Line {line_no}: unexpected placement status '{status}' on '{canonical_key}'")
        if hanid64_raw is None or hanid64_int == 0:
            raise ValueError(f"Line {line_no}: PLACED node '{canonical_key}' requires non-zero hanid64")

        map_version = str(m2.get("mapVersion") or topo.get("manifold2CodecMapVer") or row.get("mapVersion") or "").strip()
        codec_id = str(m2.get("codecId") or row.get("codecId") or "exact-rat128-3axis/1").strip()
        if not map_version or not codec_id:
            raise ValueError(f"Line {line_no}: PLACED node '{canonical_key}' requires mapVersion and codecId")
        if FORBIDDEN_CODEC_RE.search(codec_id):
            raise ValueError(f"NO_FORCED_OFFSETS_VIOLATION: forbidden codecId '{codec_id}'")

        pos_raw = m2.get("position3Axis", row.get("position3Axis", row.get("rational_position")))
        pos_q = _parse_three_axis_q(pos_raw)

        witness_count = int(topo.get("mPriorWitnessCount", row.get("m_prior_witness_count", 1)))
        if witness_count < 0:
            raise ValueError(f"Line {line_no}: mPriorWitnessCount must be >= 0")

        # Exact rational prior weight g_j = 1 + witness_count / (1 + ||p||_2^2) — [0,0,0] valid!
        norm2_q = pos_q[0] * pos_q[0] + pos_q[1] * pos_q[1] + pos_q[2] * pos_q[2]
        prior_weight_q = Fraction(1, 1) + Fraction(witness_count, 1) / (Fraction(1, 1) + norm2_q)

        placed.append(
            LoadedRelationalPriorNode(
                canonical_key=canonical_key,
                hanid64_int=hanid64_int,
                map_version=map_version,
                codec_id=codec_id,
                position_3axis_q=pos_q,
                witness_count=witness_count,
                prior_weight_q=prior_weight_q,
            )
        )

    # Confirm source snapshot bytes were untouched during read-only loading
    if sha256(path.read_bytes()).hexdigest() != actual_sha:
        raise RuntimeError("Read-only snapshot fixity violated during load")

    return RelationalPriorSnapshot(
        snapshot_sha256=actual_sha,
        total_rows_scanned=total_rows,
        placed_nodes=tuple(placed),
        excluded_open_0x07_keys=tuple(excluded_open),
        open_0x07_nodes_folded=0,
        read_only_verified=True,
    )
