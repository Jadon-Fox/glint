from __future__ import annotations

from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import unittest

from hanid_relational_prior_loader import load_hanid_relational_priors_jsonl

SCRATCH_DIR = Path(__file__).resolve().parent / ".test_scratch"


class TestHanidRelationalPriorLoader(unittest.TestCase):
    def setUp(self) -> None:
        SCRATCH_DIR.mkdir(parents=True, exist_ok=True)

    def _write_jsonl(self, name: str, rows: list[dict]) -> tuple[Path, str]:
        p = SCRATCH_DIR / name
        payload = ("\n".join(json.dumps(r, sort_keys=True) for r in rows) + "\n").encode("utf-8")
        p.write_bytes(payload)
        return p, sha256(payload).hexdigest()

    def test_placed_origin_000_valid_and_open_0x07_excluded_with_zero_fold(self) -> None:
        # 0x01 << 56 (RARC) vs 0x07 << 56 (OPEN)
        rarc_origin_64 = hex((0x01 << 56) | (0b01 << 54) | (1 << 48) | 0)
        phys_node_64 = hex((0x25 << 56) | (0b10 << 54) | (1 << 48) | 42)
        open_node_64 = hex((0x07 << 56) | (0b01 << 54) | (7 << 48) | 9)

        path, digest = self._write_jsonl(
            "valid_snapshot.jsonl",
            [
                {
                    "canonicalKey": "RARC.A0.0000",
                    "status": "PLACED",
                    "forcedOffsetApplied": False,
                    "manifold2": {
                        "hanid64": rarc_origin_64,
                        "mapVersion": "2026-12-15.v2",
                        "codecId": "exact-rat128-3axis/1",
                        "status": "PLACED",
                        "position3Axis": {"x": "0/1", "y": "0/1", "z": "0/1"},
                        "forcedOffsetApplied": False,
                    },
                    "topologyRecord": {
                        "hanid64": rarc_origin_64,
                        "mPriorWitnessCount": 3,
                        "placementState": "PLACED",
                        "forcedOffsetApplied": False,
                    },
                },
                {
                    "canonicalKey": "PHYS.A00.0042",
                    "status": "PLACED",
                    "forcedOffsetApplied": False,
                    "manifold2": {
                        "hanid64": phys_node_64,
                        "mapVersion": "2026-12-15.v2",
                        "codecId": "exact-rat128-3axis/1",
                        "status": "PLACED",
                        "position3Axis": {"x": "1/2", "y": "-1/2", "z": "0/1"},
                        "forcedOffsetApplied": False,
                    },
                    "topologyRecord": {
                        "hanid64": phys_node_64,
                        "mPriorWitnessCount": 2,
                        "placementState": "PLACED",
                        "forcedOffsetApplied": False,
                    },
                },
                {
                    "canonicalKey": "OPEN.E0.0009",
                    "status": "OPEN_0x07",
                    "forcedOffsetApplied": False,
                    "manifold2": {
                        "hanid64": open_node_64,
                        "mapVersion": "2026-12-15.v2",
                        "codecId": "open-0x07-unplaced/1",
                        "status": "OPEN_0x07",
                        "position3Axis": None,
                        "forcedOffsetApplied": False,
                    },
                },
            ],
        )
        try:
            snap = load_hanid_relational_priors_jsonl(path, expected_sha256=digest)
            self.assertTrue(snap.read_only_verified)
            self.assertEqual(snap.total_rows_scanned, 3)
            self.assertEqual(snap.open_0x07_nodes_folded, 0)
            self.assertEqual(snap.excluded_open_0x07_keys, ("OPEN.E0.0009",))
            self.assertEqual(len(snap.placed_nodes), 2)
            self.assertEqual(snap.placed_nodes[0].position_3axis_q, (Fraction(0), Fraction(0), Fraction(0)))
            self.assertEqual(snap.placed_nodes[0].prior_weight_q, Fraction(4, 1))
        finally:
            path.unlink(missing_ok=True)

    def test_rejects_forced_offsets_banned_fixed_point_keys_fabricated_open_coords_and_sha_mismatch(self) -> None:
        h64 = hex((0x01 << 56) | (0b01 << 54) | (1 << 48) | 5)
        open64 = hex((0x07 << 56) | (0b01 << 54) | (7 << 48) | 5)

        for idx, bad_row in enumerate(
            [
                {
                    "canonicalKey": "RARC.A0.0005",
                    "status": "PLACED",
                    "forcedOffsetApplied": True,
                    "hanid64": h64,
                    "mapVersion": "v2",
                    "codecId": "exact-rat128-3axis/1",
                    "position3Axis": {"x": "0", "y": "0", "z": "0"},
                },
                {
                    "canonicalKey": "RARC.A0.0005",
                    "status": "PLACED",
                    "forcedOffsetApplied": False,
                    "hanid64": h64,
                    "mapVersion": "v2",
                    "codecId": "vogel_spiral_v1",
                    "position3Axis": {"x": "0", "y": "0", "z": "0"},
                },
                {
                    "canonicalKey": "RARC.A0.0005",
                    "status": "PLACED",
                    "forcedOffsetApplied": False,
                    "hanid64": h64,
                    "mapVersion": "v2",
                    "codecId": "exact-rat128-3axis/1",
                    "q16": [1, 2, 3],
                    "position3Axis": {"x": "0", "y": "0", "z": "0"},
                },
                {
                    "canonicalKey": "OPEN.E0.0005",
                    "status": "OPEN_0x07",
                    "forcedOffsetApplied": False,
                    "hanid64": open64,
                    "position3Axis": {"x": "0", "y": "0", "z": "0"},
                },
            ]
        ):
            p, digest = self._write_jsonl(f"bad_{idx}.jsonl", [bad_row])
            try:
                with self.assertRaises(ValueError):
                    load_hanid_relational_priors_jsonl(p, expected_sha256=digest)
            finally:
                p.unlink(missing_ok=True)

        p_ok, _ = self._write_jsonl(
            "sha_mismatch.jsonl",
            [
                {
                    "canonicalKey": "RARC.A0.0005",
                    "status": "PLACED",
                    "forcedOffsetApplied": False,
                    "hanid64": h64,
                    "mapVersion": "v2",
                    "codecId": "exact-rat128-3axis/1",
                    "position3Axis": {"x": "0", "y": "0", "z": "0"},
                }
            ],
        )
        try:
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                load_hanid_relational_priors_jsonl(p_ok, expected_sha256="0" * 64)
        finally:
            p_ok.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
