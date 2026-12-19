#!/usr/bin/env python3
"""Hermetic self-check test for the 07.3 arena round-trip hook.

Compiles a tiny synthetic harness against the pure core header
(engine/include/strata/core/arena_self_check.hpp) and proves:
  - an intact arena copy passes (exit 0);
  - a corrupted arena copy aborts (stderr + exit != 0).
No GPU or model download required.
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
HEADER = REPO / "engine" / "include" / "strata" / "core" / "arena_self_check.hpp"

HARNESS = r"""
#include "strata/core/arena_self_check.hpp"
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

static std::vector<uint8_t> fill(std::size_t n, uint8_t v) { return std::vector<uint8_t>(n, v); }

int main(int argc, char** argv) {
    const char* mode = argc > 1 ? argv[1] : "ok";
    auto arena = fill(256, 0xAB);
    auto re_read = fill(256, 0xAB);
    if (std::string(mode) == "corrupt") re_read[42] = 0x00;
    if (std::string(mode) == "short") re_read.resize(128);
    strata::core::arena_self_check(7, arena.data(), arena.size(), re_read.data(), re_read.size());
    std::cout << "self-check OK\n";
    return 0;
}
"""


def _compile(tmp):
    src = tmp / "harness.cpp"
    binp = tmp / "harness"
    src.write_text(HARNESS)
    inc = REPO / "engine" / "include"
    subprocess.check_call(["g++", "-std=c++17", "-O0", "-I", str(inc), str(src), "-o", str(binp)])
    return binp


def _run(binp, mode):
    return subprocess.run([str(binp), mode], capture_output=True, text=True)


def test_intact_passes():
    with tempfile.TemporaryDirectory() as td:
        binp = _compile(Path(td))
        r = _run(binp, "ok")
        assert r.returncode == 0, f"intact arena should pass: rc={r.returncode}\n{r.stderr}"
        assert "self-check OK" in r.stdout


def test_corrupt_aborts():
    with tempfile.TemporaryDirectory() as td:
        binp = _compile(Path(td))
        r = _run(binp, "corrupt")
        assert r.returncode != 0, "corrupt arena must abort (exit != 0)"
        assert "self-check FAILED" in r.stderr, r.stderr


def test_short_aborts():
    with tempfile.TemporaryDirectory() as td:
        binp = _compile(Path(td))
        r = _run(binp, "short")
        assert r.returncode != 0, "short re-read must abort (exit != 0)"
        assert "self-check FAILED" in r.stderr, r.stderr


if __name__ == "__main__":
    test_intact_passes()
    test_corrupt_aborts()
    test_short_aborts()
    print("test_maxwell_self_check: PASS (3/3)")
