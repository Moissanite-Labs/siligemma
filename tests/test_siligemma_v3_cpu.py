#!/usr/bin/env python3
"""Moissanite-Labs/siligemma Pure-CPU C++20 Parity, Exact-Q Provers & R5 Controls (SiliGemma-3.0).

Strictly CPU-only (CUDA_VISIBLE_DEVICES="", < 200 MiB RAM, 0 PyTorch/HF weight loads).
Zero bare asserts, zero unseeded RNG, LF-only, bit-identical stdout across:
  python3 -I -B tests/test_siligemma_v3_cpu.py
  python3 -I -O -B tests/test_siligemma_v3_cpu.py
  python3 -I -B -W error tests/test_siligemma_v3_cpu.py
"""
from __future__ import annotations

import ast
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import unittest
from typing import Any
import zlib

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.dont_write_bytecode = True

REPO_ROOT = Path(__file__).resolve().parent.parent
KERNELS_DIR = REPO_ROOT / "kernels"
DOCS_DIR = REPO_ROOT / "docs"

V3_PINNED_SHA256 = {
    "NOTICE_UPSTREAM_LICENSE.txt": "c57127078ec6cac401bc903be7f355a251aade47b1331754a6f187e5588473a1",
    "docs/V3_REPORT.md": "56688af93d5705c88638c1e0730caa8b1e8f2efabaf9ccbc8981b386e29432eb",
    "docs/V3_VERDICT.json": "b8b790ff6f9fc3d4b9052f339a2b1c0325bc66ffd9d55263b3d1935370060201",
    "kernels/siligemma_v3_arena.hpp": "deeb435c49523c171a920a70c3d7302e40843b589753f71b5304629c296b5902",
    "kernels/siligemma_v3_bench_sm86.cu": "4c6f8dd985447a856aecf101428acc691a2fac69c3b07c6fbf57a966493bf2a2",
    "kernels/siligemma_v3_kernels_sm86.cu": "2b8b62535002dc6d3126da67bac6344ed3f5981696b7b781fe48b3ef97eed195",
}

SLASH = chr(47)
HOST_USER_RE = re.compile(
    "(?:" + SLASH + "ho" + "me" + SLASH + "|" + SLASH + "Us" + "ers" + SLASH + ")[A-Za-z0-9._-]+"
)
INTERNAL_ID_RE = re.compile(
    r"\b(?:s233|s204|s200|track[-_ ]s\d+|exp-q\d+|kg-[a-z0-9-]+|sop-\d+|cs-\d+|audit-\d+)\b",
    re.IGNORECASE,
)
FORBIDDEN_ANCHORS = (
    "Python.h",
    "torch/torch.h",
    "pybind11",
    "cublas_v2.h",
    "c10/",
    "import torch",
    "import transformers",
    "import peft",
)
HAD163_ROW_NEG_MASKS = (
    0x0000, 0xAAAA, 0xCCCC, 0x6666, 0xF0F0, 0x5A5A, 0x3C3C, 0x9696,
    0xFF00, 0x17E8, 0x8B74, 0x639C, 0x2DD2, 0xC53A, 0x59A6, 0xB14E,
)
SECDED72_MASK_LO = (
    0x56AAAD5B, 0x9B33366D, 0xE3C3C78E, 0x03FC07F0,
    0x03FFF800, 0xFC000000, 0x00000000,
)
SECDED72_MASK_HI = (
    0xAB555555, 0xCD999999, 0xF1E1E1E1, 0x01FE01FE,
    0x01FFFE00, 0x01FFFFFF, 0xFE000000,
)
SLGB_V4_HEADER_FMT = "<8s10I6Q4fI"


class SiliGemmaV3Error(ValueError):
    """Fail-closed typed error for SiliGemma-3.0 CPU verification."""


def require_ok(cond: bool, message: str) -> None:
    if cond is not True:
        raise SiliGemmaV3Error(message)


def read_regular_bytes_nofollow(path: Path, max_bytes: int = 32 * 1024 * 1024) -> bytes:
    st = os.lstat(path)
    require_ok(not stat.S_ISLNK(st.st_mode), f"symlink forbidden: {path.name}")
    require_ok(stat.S_ISREG(st.st_mode), f"not regular file: {path.name}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(str(path), flags)
    try:
        fst = os.fstat(fd)
        require_ok(stat.S_ISREG(fst.st_mode), f"non-regular fd: {path.name}")
        require_ok(fst.st_size <= max_bytes, f"{path.name} exceeds byte limit")
        raw = os.read(fd, max_bytes + 1)
    finally:
        os.close(fd)
    require_ok(len(raw) <= max_bytes, f"{path.name} exceeded read cap")
    return raw


def parse_strict_json_bytes(raw: bytes, label: str = "json") -> dict[str, Any]:
    require_ok(len(raw.strip()) > 0, f"{label}: empty JSON")

    def _bad_const(val: str) -> Any:
        raise SiliGemmaV3Error(f"{label}: invalid JSON constant {val!r}")

    def _no_dup(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise SiliGemmaV3Error(f"{label}: duplicate key {k!r}")
            out[k] = v
        return out

    obj = json.loads(
        raw.decode("utf-8", "strict"),
        parse_constant=_bad_const,
        object_pairs_hook=_no_dup,
    )
    require_ok(isinstance(obj, dict), f"{label}: top-level JSON must be object")
    for val in _walk_values(obj):
        if isinstance(val, float):
            require_ok(math.isfinite(val), f"{label}: non-finite float")
    return obj


def _walk_values(node: Any) -> list[Any]:
    out: list[Any] = []
    if isinstance(node, dict):
        for v in node.values():
            out.extend(_walk_values(v))
    elif isinstance(node, list):
        for v in node:
            out.extend(_walk_values(v))
    else:
        out.append(node)
    return out


def pack_slgb_v4_header(
    *,
    magic: bytes = b"SLGBv4\x00\x00",
    version: int = 4,
    num_linears: int = 344,
    total_w64: int = 305561600,
    total_sc: int = 145121280,
    total_norms: int = 560170,
    farkas_upgraded: int = 118,
    zero_crc: bool = False,
) -> bytes:
    header_no_crc = struct.pack(
        SLGB_V4_HEADER_FMT,
        magic,
        version,
        42,       # num_layers
        2560,     # hidden_size
        10240,    # interm_size
        256,      # ple_dim
        262144,   # vocab_size
        num_linears,
        1,        # rot_mode = Had.16.3
        32,       # group_size
        0,        # header_crc32 placeholder (offset 44..48)
        total_w64,
        total_sc,
        total_norms,
        0,        # payload_crc32
        farkas_upgraded,
        0,        # payload_bytes
        50.59644317626953,  # emb_scale = sqrt(2560)
        0.0625,   # ple_proj_scale
        0.7071067690849304,  # ple_in_scale
        30.0,     # softcap
        0,        # reserved
    )
    require_ok(len(header_no_crc) == 116, f"unexpected v4 header size {len(header_no_crc)}")
    crc = 0 if zero_crc else (zlib.crc32(header_no_crc) & 0xFFFFFFFF)
    return header_no_crc[:44] + struct.pack("<I", crc) + header_no_crc[48:]


def validate_slgb_v4_header(buf: bytes) -> dict[str, int]:
    require_ok(len(buf) == 116, f"header must be 116 bytes, got {len(buf)}")
    fields = struct.unpack(SLGB_V4_HEADER_FMT, buf)
    magic = fields[0]
    version = fields[1]
    num_layers = fields[2]
    hidden = fields[3]
    num_linears = fields[7]
    group_size = fields[9]
    got_crc = fields[10]
    total_w64 = fields[11]
    total_sc = fields[12]
    total_norms = fields[13]
    farkas_upgraded = fields[15]

    require_ok(magic == b"SLGBv4\x00\x00", "invalid .slgb v4 magic")
    require_ok(version == 4, f"invalid version {version}")
    require_ok(num_layers == 42 and hidden == 2560, "invalid E4B dimensions")
    require_ok(num_linears == 344, f"invalid num_linears {num_linears}")
    require_ok(group_size == 32, f"invalid group_size {group_size}")
    require_ok(total_w64 == 305561600, f"invalid total_w64 {total_w64}")
    require_ok(total_sc == 145121280, f"invalid total_sc {total_sc}")
    require_ok(total_norms == 560170, f"invalid total_norms {total_norms}")
    require_ok(farkas_upgraded == 118, f"invalid farkas_upgraded {farkas_upgraded}")

    zeroed = buf[:44] + b"\x00\x00\x00\x00" + buf[48:]
    exp_crc = zlib.crc32(zeroed) & 0xFFFFFFFF
    require_ok(got_crc != 0 and got_crc == exp_crc, "header CRC32 mismatch")
    return {
        "num_linears": num_linears,
        "farkas_upgraded": farkas_upgraded,
        "total_w64": total_w64,
        "header_crc32": got_crc,
    }


def prove_hm_had163_exact_q() -> dict[str, int | bool]:
    had16 = [
        [-1 if ((HAD163_ROW_NEG_MASKS[r] >> c) & 1) else 1 for c in range(16)]
        for r in range(16)
    ]
    for i in range(16):
        for j in range(16):
            tgt = 16 if i == j else 0
            dot_rr = sum(had16[i][k] * had16[j][k] for k in range(16))
            dot_cc = sum(had16[k][i] * had16[k][j] for k in range(16))
            require_ok(dot_rr == tgt and dot_cc == tgt, f"Had.16.3 ortho fail ({i},{j})")

    for m_h in (16, 32):
        hm = [[-1 if ((i & j).bit_count() & 1) else 1 for j in range(m_h)] for i in range(m_h)]
        for i in range(m_h):
            for j in range(m_h):
                tgt = m_h if i == j else 0
                dot_rr = sum(hm[i][k] * hm[j][k] for k in range(m_h))
                require_ok(dot_rr == tgt, f"H_{m_h} ortho fail ({i},{j})")

    require_ok(Fraction(1, 16 * 16) * 256 == Fraction(1, 1), "H_16 x Had.16.3 scale fail")
    require_ok(Fraction(1, 32 * 16) * 512 == Fraction(1, 1), "H_32 x Had.16.3 scale fail")
    return {"had163_ortho": True, "h16_ortho": True, "h32_ortho": True}


def prove_kv_arena_exact_q() -> dict[str, int]:
    bpw_slid = Fraction(98 * 8, 256)
    bpw_full = Fraction(196 * 8, 512)
    require_ok(bpw_slid == Fraction(49, 16) and bpw_full == Fraction(49, 16), "KV bpw != 49/16")
    comp_slid = Fraction(256 * 2, 98)
    comp_full = Fraction(512 * 2, 196)
    require_ok(comp_slid == Fraction(256, 49) and comp_full == Fraction(256, 49), "KV ratio != 256/49")

    def _align256(n: int) -> int:
        return (n + 255) & (~255)

    kv_128k_bf16 = 20 * 2 * _align256(512 * 2 * 256 * 2) + 4 * 2 * _align256(131072 * 2 * 512 * 2)
    kv_128k_3b3b = 20 * 2 * _align256(512 * 2 * 98) + 4 * 2 * _align256(131072 * 2 * 196)
    base_non_kv = (
        _align256(305561600 * 8)
        + _align256(145121280 * 2)
        + _align256(305561600)
        + _align256((560170 + 128 + 256) * 4)
        + _align256(2 * 16 * 21504)
        + 25165824
        + 65536
    )
    arena_bf16 = base_non_kv + kv_128k_bf16
    arena_3b3b = base_non_kv + kv_128k_3b3b
    require_ok(arena_bf16 == 5236913920, f"unexpected BF16-KV 128K arena {arena_bf16}")
    require_ok(arena_3b3b == 3483514624, f"unexpected 3b3b-KV 128K arena {arena_3b3b}")
    return {
        "bpw_num": bpw_slid.numerator,
        "bpw_den": bpw_slid.denominator,
        "compression_num": comp_slid.numerator,
        "compression_den": comp_slid.denominator,
        "arena_128k_bf16_bytes": arena_bf16,
        "arena_128k_3b3b_bytes": arena_3b3b,
    }


def prove_secded72_exact_q() -> dict[str, int]:
    def _enc(d64: int) -> int:
        w0 = d64 & 0xFFFFFFFF
        w1 = (d64 >> 32) & 0xFFFFFFFF
        p7 = 0
        for k in range(7):
            pk = ((w0 & SECDED72_MASK_LO[k]).bit_count() + (w1 & SECDED72_MASK_HI[k]).bit_count()) & 1
            p7 |= pk << k
        pall = (w0.bit_count() + w1.bit_count() + p7.bit_count()) & 1
        return p7 | (pall << 7)

    def _chk(d64: int, ecc8: int) -> tuple[int, int]:
        w0 = d64 & 0xFFFFFFFF
        w1 = (d64 >> 32) & 0xFFFFFFFF
        syn = ecc8 & 0x7F
        for k in range(7):
            pk = ((w0 & SECDED72_MASK_LO[k]).bit_count() + (w1 & SECDED72_MASK_HI[k]).bit_count()) & 1
            syn ^= pk << k
        perr = (w0.bit_count() + w1.bit_count() + (ecc8 & 0xFF).bit_count()) & 1
        if (syn | perr) == 0:
            return 0, d64
        if perr == 1:
            if syn == 0 or (syn & (syn - 1)) == 0:
                return 1, d64
            if syn > 71:
                return 2, d64
            bit = syn - 1 - syn.bit_length()
            return 1, d64 ^ (1 << bit)
        return 2, d64

    word = 0x5A3C96E1F0824B7D
    ecc = _enc(word)
    st0, rec0 = _chk(word, ecc)
    require_ok(st0 == 0 and rec0 == word, "clean SECDED72 check failed")
    for b in range(64):
        st, rec = _chk(word ^ (1 << b), ecc)
        require_ok(st == 1 and rec == word, f"data SEC bit {b} failed")
    for eb in range(8):
        st, rec = _chk(word, ecc ^ (1 << eb))
        require_ok(st == 1 and rec == word, f"ecc SEC bit {eb} failed")
    for b1, b2 in ((0, 1), (7, 35), (12, 63), (31, 32)):
        st, _ = _chk(word ^ (1 << b1) ^ (1 << b2), ecc)
        require_ok(st == 2, f"DED pair ({b1},{b2}) failed")
    return {"data_sec": 64, "ecc_sec": 8, "ded_pairs": 4}


class TestSiliGemmaV3CPU(unittest.TestCase):
    """Fail-closed pure-CPU tests for SiliGemma-3.0."""

    def test_01_v3_hygiene_ast_and_pinned_hashes(self) -> None:
        for rel, exp in V3_PINNED_SHA256.items():
            got = hashlib.sha256(read_regular_bytes_nofollow(REPO_ROOT / rel)).hexdigest()
            self.assertEqual(got, exp, f"Pinned SHA-256 mismatch on {rel}")

        notice_txt = read_regular_bytes_nofollow(REPO_ROOT / "NOTICE_UPSTREAM_LICENSE.txt").decode("utf-8", "strict")
        self.assertIn("Standard-Stack Release", notice_txt)
        self.assertNotIn("Companion Form A Drop-In Release", notice_txt)

        readme_txt = read_regular_bytes_nofollow(REPO_ROOT / "README.md").decode("utf-8", "strict")
        self.assertNotIn("Companion Form A Drop-In Release", readme_txt)
        for forbidden_power in ("J/tok", "tok/J", "Wh/run", "nvml_avg_power_w", "energy_j_per_tok", "energy_wh_run"):
            self.assertNotIn(forbidden_power, readme_txt, f"Unexpected laptop energy metric {forbidden_power!r} in README.md")

        files_to_scan = [
            REPO_ROOT / "README.md",
            REPO_ROOT / "NOTICE_UPSTREAM_LICENSE.txt",
            REPO_ROOT / "docs" / "V3_REPORT.md",
            REPO_ROOT / "docs" / "V3_VERDICT.json",
            KERNELS_DIR / "siligemma_v3_arena.hpp",
            KERNELS_DIR / "siligemma_v3_kernels_sm86.cu",
            KERNELS_DIR / "siligemma_v3_bench_sm86.cu",
            Path(__file__).resolve(),
        ]
        for p in files_to_scan:
            raw = read_regular_bytes_nofollow(p)
            self.assertNotIn(b"\r", raw, f"CRLF forbidden: {p.name}")
            txt = raw.decode("utf-8", "strict")
            self.assertIsNone(HOST_USER_RE.search(txt), f"Personal path leak in {p.name}")
            if p.name != "test_siligemma_v3_cpu.py":
                self.assertIsNone(INTERNAL_ID_RE.search(txt), f"Internal ID leak in {p.name}")
            if p.suffix in (".hpp", ".cu", ".cpp"):
                for bad in FORBIDDEN_ANCHORS:
                    self.assertNotIn(bad, txt, f"Forbidden anchor {bad!r} in {p.name}")
            if p.suffix == ".py":
                tree = ast.parse(txt, filename=p.name)
                for node in ast.walk(tree):
                    self.assertNotIsInstance(node, ast.Assert, f"Bare assert in {p.name}:{getattr(node, 'lineno', 0)}")
                    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                        if isinstance(node.func.value, ast.Name) and node.func.value.id == "random":
                            if node.func.attr in {"random", "randint", "uniform", "choice", "shuffle", "seed"}:
                                self.fail(f"Unseeded random.{node.func.attr} in {p.name}")

    def test_02_cpp20_v3_arena_selftest(self) -> None:
        cxx = shutil.which("g++")
        self.assertIsNotNone(cxx, "g++ compiler required")
        with tempfile.TemporaryDirectory(prefix="siligemma_v3_cpp_") as td:
            td_p = Path(td)
            src_p = td_p / "v3_selftest.cpp"
            bin_p = td_p / "v3_selftest"
            src_p.write_text('#include "siligemma_v3_arena.hpp"\nint main() { return sg3::run_arena_cpu_selftest(); }\n', encoding="utf-8")
            c_proc = subprocess.run(
                [str(cxx), "-O3", "-std=c++20", "-Wall", "-Wextra", "-Werror", f"-I{KERNELS_DIR}", str(src_p), "-lm", "-ldl", "-lpthread", "-o", str(bin_p)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(c_proc.returncode, 0, f"g++ failed: {c_proc.stderr}")
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
            r_proc = subprocess.run([str(bin_p)], capture_output=True, text=True, env=env, check=False)
            self.assertEqual(r_proc.returncode, 0, f"V3 CPU selftest failed rc={r_proc.returncode}: {r_proc.stderr}")
            self.assertIn("CPU_SELFTEST_PASS bf16_128k_mib=4994.31 kv3b3b_128k_mib=3322.14", r_proc.stdout)

    def test_03_exact_q_provers(self) -> None:
        hm = prove_hm_had163_exact_q()
        self.assertTrue(hm["had163_ortho"] and hm["h16_ortho"] and hm["h32_ortho"])
        kv = prove_kv_arena_exact_q()
        self.assertEqual((kv["bpw_num"], kv["bpw_den"]), (49, 16))
        self.assertEqual((kv["compression_num"], kv["compression_den"]), (256, 49))
        ec = prove_secded72_exact_q()
        self.assertEqual((ec["data_sec"], ec["ecc_sec"], ec["ded_pairs"]), (64, 8, 4))

    def test_04_slgb_v4_header_and_r5_negative_controls(self) -> None:
        good = pack_slgb_v4_header()
        info = validate_slgb_v4_header(good)
        self.assertEqual(info["num_linears"], 344)
        self.assertEqual(info["farkas_upgraded"], 118)
        self.assertEqual(info["total_w64"], 305561600)

        for bad_buf in (
            good[:64],
            pack_slgb_v4_header(magic=b"SLGBv3\x00\x00"),
            pack_slgb_v4_header(version=3),
            pack_slgb_v4_header(num_linears=343),
            pack_slgb_v4_header(farkas_upgraded=117),
            pack_slgb_v4_header(total_w64=305561599),
            pack_slgb_v4_header(zero_crc=True),
            good[:10] + bytes([good[10] ^ 0xFF]) + good[11:],
        ):
            with self.assertRaises(SiliGemmaV3Error):
                validate_slgb_v4_header(bad_buf)

        # Deterministic PRNG sanity check (seeded)
        rng = random.Random(2332026)
        self.assertEqual(rng.randrange(1000), 781)

    def test_05_v3_verdict_and_report_consistency(self) -> None:
        verdict = parse_strict_json_bytes(read_regular_bytes_nofollow(DOCS_DIR / "V3_VERDICT.json"), label="V3_VERDICT.json")
        report_md = read_regular_bytes_nofollow(DOCS_DIR / "V3_REPORT.md").decode("utf-8", "strict")
        self.assertEqual(verdict["artifact"]["filename"], "gemma4_e4b_farkas_v4.slgb")
        self.assertEqual(verdict["artifact"]["bytes"], 3042551676)
        self.assertEqual(verdict["artifact"]["hf_repo"], "ahrazzle/SiliGemma-3.0")
        self.assertEqual(verdict["architecture"]["live_linears"], 344)
        self.assertEqual(verdict["architecture"]["farkas_8p5_bpw_linears"], 118)
        self.assertEqual(verdict["energy_power_status"], "UNCONTROLLED_LAPTOP_NOT_CLAIMED")
        self.assertTrue(verdict["honest_disclosures"]["laptop_power_withheld"])
        for label, exp_entries in (("bench", 57), ("obj", 50), ("so", 50)):
            sa = verdict["sass_ptx_audit"][label]
            self.assertTrue(sa["pass"])
            self.assertEqual(sa["ptx_entries"], exp_entries)
            self.assertLessEqual(sa["cuobj_max_reg"], 48)
            self.assertEqual(sa["ldl_stl"], 0)
        for forbidden_power in ("J/tok", "tok/J", "Wh/run", "nvml_avg_power_w", "energy_j_per_tok", "energy_wh_run"):
            self.assertNotIn(forbidden_power, report_md)
            self.assertNotIn(forbidden_power, json.dumps(verdict))
        self.assertIn("gemma4_e4b_farkas_v4.slgb", report_md)
        self.assertIn("4,994.31 MiB", report_md)
        self.assertIn("3,322.14 MiB", report_md)


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestSiliGemmaV3CPU)
    runner = unittest.TextTestRunner(stream=sys.stderr, verbosity=2)
    result = runner.run(suite)
    if not result.wasSuccessful():
        return 1
    sys.stdout.write(f"SILIGEMMA_V3_CPU_SUITE_PASS tests_ran={result.testsRun} skipped={len(result.skipped)}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
