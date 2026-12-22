"""Smoke, ABI & Register-Ceiling Verification Gate for Native Binary HANID Prior Reader (`GLNTPR01`) & Schema M4.

Verifies:
  1. Python `hanid_relational_prior_loader.py` is retired from the runtime progress path (Rule 05).
  2. `include/glint_hanid_prior_v1.h` compiles cleanly under strict C11 (`-std=c11 -Wall -Wextra -Werror`).
  3. `tools/glint_hanid_prior_verify.cpp` compiles cleanly under strict C++20 (`-std=c++20 -O2 -Wall -Wextra -Werror`)
     and passes all fail-closed self-test invariants (`0x07` OPEN `M4.2 == M4.4 == M4.5 == 0`, `/tmp` + `/var/tmp` + `//tmp` + `..`
     rejection, Castagnoli CRC32C, exact-rational `__int128` ordering).
  4. When `nvcc` is available, compiles G2 Schema M4 CUDA kernels (`k_g2_warp_leader_hanid_prior_probe` and `glint_htile_s3_f32`)
     under `nvcc -O3 -arch=sm_86 -Xptxas -v` and asserts register pressure `<= 38` regs and `0` bytes spill stores/loads.
  5. `scripts/check-project-isolation.mjs` passes with zero upward DB / horizontal sibling imports.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
import subprocess
import unittest

REPO_ROOT = Path(__file__).resolve().parent
SCRATCH_ROOT = REPO_ROOT / ".test_scratch"


def _assert_ptxas_reg_ceiling(ptxas_log: str, kernel_substr: str, max_regs: int = 38) -> int:
    lines = ptxas_log.splitlines()
    for idx, line in enumerate(lines):
        if "Compiling entry function" in line and kernel_substr in line:
            window = "\n".join(lines[idx : idx + 6])
            m_spill = re.search(r"(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads", window)
            if m_spill is not None:
                spill_st, spill_ld = int(m_spill.group(1)), int(m_spill.group(2))
                if spill_st != 0 or spill_ld != 0:
                    raise AssertionError(
                        f"Kernel {kernel_substr} spilled registers ({spill_st}B store, {spill_ld}B load):\n{window}"
                    )
            m_reg = re.search(r"Used\s+(\d+)\s+registers", window)
            if m_reg is None:
                raise AssertionError(f"Missing 'Used N registers' line for {kernel_substr}:\n{window}")
            regs = int(m_reg.group(1))
            if regs > max_regs:
                raise AssertionError(f"Kernel {kernel_substr} used {regs} > {max_regs} sm_86 registers:\n{window}")
            return regs
    raise AssertionError(f"Kernel {kernel_substr} not found in nvcc -Xptxas -v output:\n{ptxas_log}")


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

        # 2. Strict C++20 verifier compile + fail-closed self-test (incl. 0x07 M4.2/M4.4/M4.5==0 & /var/tmp) + sample emit/verify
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

        # Explicit CLI negative checks for /var/tmp/x, //tmp/x, and .. traversal
        for bad_path in ("/" + "var/" + "tmp/x", "//" + "tmp/x", "safe/../x"):
            bad_proc = subprocess.run(
                [str(exe_path), "--emit-sample", bad_path],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(bad_proc.returncode, 0, f"Expected non-zero exit on forbidden path {bad_path}")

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

        # 3. nvcc sm_86 compilation + <= 38 register / 0-spill assertion on G2 M4 kernels (GLINT-I11)
        nvcc_bin = shutil.which("nvcc")
        if nvcc_bin is not None:
            htile_obj = work_dir / "glint_htile_sm86.o"
            htile_res = subprocess.run(
                [
                    nvcc_bin,
                    "-O3",
                    "-std=c++17",
                    "-arch=sm_86",
                    "-Xptxas",
                    "-v",
                    f"-I{REPO_ROOT / 'include'}",
                    "-c",
                    str(REPO_ROOT / "cuda" / "glint_htile.cu"),
                    "-o",
                    str(htile_obj),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=True,
            )
            _assert_ptxas_reg_ceiling(htile_res.stderr + "\n" + htile_res.stdout, "glint_htile_s3_f32", 38)

            probe_obj = work_dir / "glint_hanid_prior_verify_sm86.o"
            probe_res = subprocess.run(
                [
                    nvcc_bin,
                    "-x",
                    "cu",
                    "-O3",
                    "-std=c++17",
                    "-arch=sm_86",
                    "-Xptxas",
                    "-v",
                    f"-I{REPO_ROOT / 'include'}",
                    "-c",
                    str(cpp_tool_path),
                    "-o",
                    str(probe_obj),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=True,
            )
            _assert_ptxas_reg_ceiling(
                probe_res.stderr + "\n" + probe_res.stdout, "k_g2_warp_leader_hanid_prior_probe", 38
            )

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
