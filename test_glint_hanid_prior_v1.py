"""Smoke & ABI Verification Gate for Native Binary HANID Prior Reader (`GLNTPR01` `hanid_prior_v1.bin`, WC-6).

Verifies:
  1. Python `hanid_relational_prior_loader.py` is retired from the runtime progress path (Rule 05).
  2. `include/glint_hanid_prior_v1.h` compiles cleanly under strict C11 (`-std=c11 -Wall -Wextra -Werror`).
  3. `tools/glint_hanid_prior_verify.cpp` compiles cleanly under strict C++20 (`-std=c++20 -O2 -Wall -Wextra -Werror`)
     and passes all 12 fail-closed self-test invariants (`open_0x07_folded_count == 0`, `forced_offset_count == 0`,
     `(hanid64 >> 56) != 0x07`, `hanid64 != 0`, `weight_den > 0`, Castagnoli CRC32C, exact-rational `__int128` ordering).
  4. `scripts/check-project-isolation.mjs` passes with zero upward DB / horizontal sibling imports.
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import unittest

REPO_ROOT = Path(__file__).resolve().parent
SCRATCH_ROOT = REPO_ROOT / ".test_scratch"


class TestGlintHanidPriorV1Native(unittest.TestCase):
    def tearDown(self) -> None:
        if SCRATCH_ROOT.exists():
            shutil.rmtree(SCRATCH_ROOT, ignore_errors=True)

    def test_python_prior_loader_retired_and_c11_cpp20_glntpr01_verified(self) -> None:
        self.assertFalse(
            (REPO_ROOT / "hanid_relational_prior_loader.py").exists(),
            "hanid_relational_prior_loader.py must be retired from the GLINT runtime progress path",
        )
        header_path = REPO_ROOT / "include" / "glint_hanid_prior_v1.h"
        cpp_tool_path = REPO_ROOT / "tools" / "glint_hanid_prior_verify.cpp"
        mojo_mod_path = REPO_ROOT / "mojo" / "glint" / "hanid_prior.mojo"
        mech_json_path = REPO_ROOT / "mechanisms" / "binary-hanid-prior-reader" / "mechanism.json"

        for req in (header_path, cpp_tool_path, mojo_mod_path, mech_json_path):
            self.assertTrue(req.is_file(), f"Missing required WC-6 artifact: {req}")

        # 1. Strict C11 header check
        gcc_bin = shutil.which("gcc")
        if gcc_bin is not None:
            subprocess.run(
                [
                    gcc_bin,
                    "-std=c11",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    f"-I{REPO_ROOT / 'include'}",
                    "-fsyntax-only",
                    "-x",
                    "c",
                    str(header_path),
                ],
                check=True,
                cwd=str(REPO_ROOT),
            )

        # 2. Strict C++20 verifier compile + 12-case fail-closed self-test + sample emit/verify
        gxx_bin = shutil.which("g++")
        self.assertIsNotNone(gxx_bin, "g++ is required to verify C++20 GLNTPR01 reader")
        work_dir = SCRATCH_ROOT / "hanid_prior_v1"
        work_dir.mkdir(parents=True, exist_ok=True)
        exe_path = work_dir / "glint_hanid_prior_verify"
        sample_bin = work_dir / "sample_hanid_prior_v1.bin"

        subprocess.run(
            [
                str(gxx_bin),
                "-std=c++20",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{REPO_ROOT / 'include'}",
                str(cpp_tool_path),
                "-o",
                str(exe_path),
            ],
            check=True,
            cwd=str(REPO_ROOT),
        )

        self_out = subprocess.check_output(
            [str(exe_path), "--self-test", "--scratch-dir", str(work_dir / "self")],
            cwd=str(REPO_ROOT),
            text=True,
        )
        self_payload = json.loads(self_out.strip())
        self.assertTrue(self_payload["ok"])
        self.assertEqual(self_payload["magic"], "GLNTPR01")
        self.assertEqual(self_payload["self_test_cases"], 12)
        self.assertEqual(self_payload["open_0x07_folded_count"], 0)
        self.assertEqual(self_payload["forced_offset_count"], 0)

        subprocess.run(
            [str(exe_path), "--emit-sample", str(sample_bin)],
            check=True,
            cwd=str(REPO_ROOT),
        )
        self.assertEqual(sample_bin.stat().st_size, 32 + 3 * 32)
        self.assertEqual(sample_bin.read_bytes()[:8], b"GLNTPR01")

        verify_out = subprocess.check_output(
            [str(exe_path), "--verify", str(sample_bin)],
            cwd=str(REPO_ROOT),
            text=True,
        )
        verify_payload = json.loads(verify_out.strip())
        self.assertTrue(verify_payload["ok"])
        self.assertEqual(verify_payload["record_count"], 3)

        # Clean .test_scratch before running project isolation check
        shutil.rmtree(SCRATCH_ROOT, ignore_errors=True)

        node_bin = shutil.which("node")
        if node_bin is not None:
            iso_out = subprocess.check_output(
                [node_bin, str(REPO_ROOT / "scripts" / "check-project-isolation.mjs"), "--inside-pytest"],
                cwd=str(REPO_ROOT),
                text=True,
            )
            iso_payload = json.loads(iso_out.strip())
            self.assertTrue(iso_payload["ok"])
            self.assertTrue(iso_payload["nativeBinaryPriorReaderVerified"])
            self.assertTrue(iso_payload["pythonPriorLoaderRetired"])


if __name__ == "__main__":
    unittest.main()
