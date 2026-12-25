#!/usr/bin/env python3
"""Fail-closed fatbin / PTX / SASS audit for the opt-in Maxwell/Pascal (sm_52 + sm_61) Inkling binary.

Standard library only.  This tool never builds anything: it shells to the
existing ``cuobjdump`` and rejects anything that is not a real-only sm_52
(and optionally sm_61) SASS image built from the guarded f32 old path.

Usage:
  check_maxwell_binary.py --binary /work/builds/.../strata-inkling
                          [--cuobjdump cuobjdump] [--json-out audit.json]
  check_maxwell_binary.py --self-test

Fail-closed rules (a missing binary or cuobjdump is never a pass):
  * ``cuobjdump -lelf``: at least the required ``sm_52`` cubin; every arch
    token in ``sm_52`` / ``sm_61``; reject any other ``sm_<other>`` and any
    ``compute_*`` token.
  * ``cuobjdump -lptx``: reject any ``PTX file`` line.
  * ``cuobjdump -sass``: reject the scalar-half/half2 arithmetic family
    (HFMA/HMUL/HADD/HSET by prefix), the tensor-core MMA family
    (HMMA/IMMA/BMMA/QMMA/OMMA), the cp.async/LDGSTS family, and the ldmatrix
    family (LDSM).  The DP4A family (IDP) is allowed only in sm_61 SASS, where
    native ``__dp4a`` is selected.  ``F2F`` storage conversions are ignored.
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys

MAXWELL_ARCHS = ("sm_52", "sm_61")
REQUIRED_ARCH = "sm_52"
DP4A_ARCH = "sm_61"

# Instruction mnemonic prefixes that must never appear in the shipped SASS.
# Matching is by prefix so scalar (e.g. HADD) and packed (e.g. HADD2) forms and
# qualifier tails (e.g. HMMA.16816.F32) are both rejected.
FORBIDDEN_PREFIXES = (
    "HFMA", "HMUL", "HADD", "HSET",          # scalar half and half2 arithmetic
    "HMMA", "IMMA", "BMMA", "QMMA", "OMMA",  # tensor-core MMA family
    "LDGSTS",                                 # cp.async
    "LDSM",                                   # ldmatrix
)
DP4A_PREFIXES = ("IDP",)                      # native DP4A, allowed only on sm_61
ALL_CHECKED_PREFIXES = FORBIDDEN_PREFIXES + DP4A_PREFIXES

_TOKEN_RE = re.compile(r"\b[A-Z][A-Z0-9_.]*\b")
# Arch tokens: sm_XX or compute_XX, as they appear in a cuobjdump listing name.
_ARCH_RE = re.compile(r"\b(sm_\d+|compute_\d+)\b")
_CODE_FOR_RE = re.compile(r"\bcode\s+for\s+(sm_\d+)\b")
_PTX_FILE_RE = re.compile(r"\bPTX\s+file\b", re.IGNORECASE)
_CUBIN_RE = re.compile(r"\.cubin\b")


class AuditError(Exception):
    """A fail-closed audit error that should exit non-zero without a traceback."""


# ---------------------------------------------------------------------------
# Pure parsers (no subprocess, no GPU) so the self-test can exercise them.
# ---------------------------------------------------------------------------

def elf_errors(listing):
    """Validate a cuobjdump -lelf listing; return a list of failure strings."""
    errors = []
    cubins = len(_CUBIN_RE.findall(listing)) + len(
        [ln for ln in listing.splitlines() if "ELF file" in ln and not _CUBIN_RE.search(ln)]
    )
    if cubins < 1:
        errors.append("cuobjdump -lelf: no cubin listed")
    arches = _ARCH_RE.findall(listing)
    sm_arches = sorted({tok for tok in arches if tok.startswith("sm_")})
    compute_arches = sorted({tok for tok in arches if tok.startswith("compute_")})
    for tok in compute_arches:
        errors.append("cuobjdump -lelf: forbidden PTX target token %r" % tok)
    for tok in sm_arches:
        if tok not in MAXWELL_ARCHS:
            errors.append("cuobjdump -lelf: non-Maxwell cubin arch %r" % tok)
    if REQUIRED_ARCH not in sm_arches:
        errors.append("cuobjdump -lelf: no %s cubin found" % REQUIRED_ARCH)
    return errors


def ptx_errors(listing):
    """Reject any PTX file line in a cuobjdump -lptx listing."""
    errors = []
    for line in listing.splitlines():
        if _PTX_FILE_RE.search(line):
            errors.append("cuobjdump -lptx: %s" % line.strip())
    return errors


def sass_hits(listing):
    """Return [(token, line)] for every forbidden SASS mnemonic occurrence.

    Follows ``code for sm_XX`` section headers; IDP is allowed only on sm_61.
    """
    hits = []
    arch = REQUIRED_ARCH
    for line in listing.splitlines():
        m = _CODE_FOR_RE.search(line)
        if m:
            arch = m.group(1)
        prefixes = FORBIDDEN_PREFIXES if arch == DP4A_ARCH else ALL_CHECKED_PREFIXES
        for token in _TOKEN_RE.findall(line):
            for prefix in prefixes:
                if token.startswith(prefix):
                    hits.append((token, line.strip()))
                    break
    return hits


def sass_errors(listing):
    """Validate a cuobjdump -sass listing; return a list of failure strings."""
    return ["cuobjdump -sass: forbidden instruction %r in %r" % (token, line)
            for token, line in sass_hits(listing)]


# ---------------------------------------------------------------------------
# Binary audit.
# ---------------------------------------------------------------------------

def _run_cuobjdump(cuobjdump, flag, binary, timeout=300):
    argv = [cuobjdump, flag, binary]
    try:
        result = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    except FileNotFoundError:
        raise AuditError("cuobjdump not found: %s" % cuobjdump)
    except OSError as exc:
        raise AuditError("could not run cuobjdump: %s" % exc)
    except subprocess.TimeoutExpired:
        raise AuditError("cuobjdump %s timed out after %ss" % (flag, timeout))
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip().splitlines()
        tail = detail[-1] if detail else "exit %d" % result.returncode
        raise AuditError("cuobjdump %s failed on %s: %s" % (flag, binary, tail))
    return result.stdout


def audit_binary(binary, cuobjdump="cuobjdump", timeout=300):
    """Audit one linked binary; raise AuditError on any fail-closed violation."""
    if not binary:
        raise AuditError("--binary is required")
    if not os.path.isfile(binary):
        raise AuditError("binary not found: %s" % binary)

    elf = _run_cuobjdump(cuobjdump, "-lelf", binary, timeout=timeout)
    ptx = _run_cuobjdump(cuobjdump, "-lptx", binary, timeout=timeout)
    sass = _run_cuobjdump(cuobjdump, "-sass", binary, timeout=timeout)

    errors = elf_errors(elf) + ptx_errors(ptx) + sass_errors(sass)

    try:
        with open(binary, "rb") as stream:
            sha256 = hashlib.sha256(stream.read()).hexdigest()
    except OSError as exc:
        raise AuditError("could not hash binary: %s" % exc)

    arches = sorted({tok for tok in _ARCH_RE.findall(elf)})
    counts = {prefix: 0 for prefix in ALL_CHECKED_PREFIXES}
    for token, _line in sass_hits(sass):
        for prefix in ALL_CHECKED_PREFIXES:
            if token.startswith(prefix):
                counts[prefix] += 1
                break

    return {
        "binary": os.path.abspath(binary),
        "sha256": sha256,
        "cubins": len(_CUBIN_RE.findall(elf)),
        "arches": arches,
        "ptx_file_lines": len(ptx_errors(ptx)),
        "sass_lines": len([ln for ln in sass.splitlines() if ln.strip()]),
        "forbidden_counts": counts,
        "forbidden_total": sum(counts.values()),
        "errors": errors,
        "result": "failed" if errors else "passed",
    }


# ---------------------------------------------------------------------------
# Hermetic self-test (pure parsers only; no CUDA, GPU, or cuobjdump).
# ---------------------------------------------------------------------------

def _selftest():
    failures = []

    def expect(condition, message):
        if not condition:
            failures.append(message)

    def clean(elf, ptx, sass, label):
        errs = elf_errors(elf) + ptx_errors(ptx) + sass_errors(sass)
        expect(errs == [], "clean %s case rejected: %s" % (label, errs))

    def rejected(errs, label):
        expect(errs != [], "forbidden %s case not rejected" % label)

    clean_elf = "ELF file    1: strata-inkling.sm_52.cubin\n"
    dual_elf = ("ELF file    1: strata-inkling.1.sm_52.cubin\n"
                "ELF file    2: strata-inkling.2.sm_61.cubin\n")
    clean_sass = (
        "/* 0000 */ F2F.F16.F32 R1, R2 ;\n"
        "/* 0010 */ FFMA R4, R5, R6, R7 ;\n"
        "/* 0020 */ IMAD R8, R9, R10, R11 ;\n"
    )
    clean(clean_elf, "", clean_sass, "sm_52/empty-PTX/clean-SASS")
    clean(dual_elf, "", clean_sass + "\tcode for sm_61\n/* 0000 */ IDP.4A.S8.S8 R4, R5, R6, R7 ;\n",
          "sm_52+sm_61/empty-PTX/IDP-on-sm_61")

    # ELF arch rejections.
    rejected(elf_errors("ELF file    1: strata-inkling.sm_75.cubin\n"), "sm_75")
    rejected(elf_errors("ELF file    1: strata-inkling.sm_61.cubin\n"), "sm_61-only")
    rejected(elf_errors("ELF file    1: strata-inkling.sm_52.cubin\n"
                        "ELF file    2: strata-inkling.sm_75.cubin\n"), "sm_52+sm_75")
    rejected(elf_errors("ELF file    1: strata-inkling.compute_52.cubin\n"), "compute_52")
    rejected(elf_errors("ELF file    1: strata-inkling.sm_52.cubin\n"
                        "PTX file    1: strata-inkling.compute_52.ptx\n"), "compute token")
    rejected(elf_errors(""), "empty -lelf")

    # PTX rejection (a non-empty listing without 'PTX file' must pass).
    rejected(ptx_errors("PTX file    1: strata-inkling.compute_52.ptx\n"), "PTX file line")
    expect(ptx_errors("some other harmless text\n") == [],
           "non-PTX text rejected")

    # Forbidden SASS families (including scalar half without a '2' suffix).
    representative = {
        "HFMA": "/* 0000 */ HFMA2.MMA R4, R5, R6, R7 ;",
        "HMUL": "/* 0000 */ HMUL2 R4, R5, R6 ;",
        "HADD": "/* 0000 */ HADD R4, R5, R6 ;",
        "HSET": "/* 0000 */ HSETP2.GEU.AND P0, PT, R4, R5, PT ;",
        "HMMA": "/* 0000 */ HMMA.16816.F32 R4, R5, R6, R7 ;",
        "IMMA": "/* 0000 */ IMMA.16816.S8 R4, R5, R6, R7 ;",
        "BMMA": "/* 0000 */ BMMA.16816.F32 R4, R5, R6, R7 ;",
        "QMMA": "/* 0000 */ QMMA.16816.F32 R4, R5, R6, R7 ;",
        "OMMA": "/* 0000 */ OMMA.16816.F32 R4, R5, R6, R7 ;",
        "LDGSTS": "/* 0000 */ LDGSTS.E.BYPASS.128 R4, [R5] ;",
        "LDSM": "/* 0000 */ LDSM.16.M88.4 R4, [R5] ;",
        "IDP": "/* 0000 */ IDP.4A.S8.S8 R4, R5, R6, R7 ;",
    }
    for prefix, line in representative.items():
        rejected(sass_errors(line), prefix)
    rejected(sass_errors("\tcode for sm_52\n" + representative["IDP"]), "IDP on sm_52")
    expect(sass_errors("\tcode for sm_61\n" + representative["IDP"]) == [],
           "IDP on sm_61 rejected")

    # F2F conversions are legitimate storage conversions and must pass.
    expect(sass_errors("/* 0000 */ F2F.F32.F16 R1, R2 ;\n"
                       "/* 0010 */ F2F.F16.F32 R3, R4 ;\n") == [],
           "F2F conversion rejected")

    if failures:
        for failure in failures:
            print("FAIL %s" % failure, file=sys.stderr)
        return 1
    print("check ok: self-test")
    return 0


# ---------------------------------------------------------------------------
# CLI.
# ---------------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(description="Fail-closed Maxwell/Pascal (sm_52 + sm_61) binary ISA audit.")
    parser.add_argument("--binary")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--cuobjdump", default="cuobjdump")
    parser.add_argument("--json-out")
    args = parser.parse_args(argv)

    if args.self_test:
        return _selftest()
    if not args.binary:
        parser.error("--binary PATH or --self-test is required")

    try:
        document = audit_binary(args.binary, cuobjdump=args.cuobjdump)
    except AuditError as exc:
        print("FAIL %s" % exc, file=sys.stderr)
        return 1

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as stream:
            json.dump(document, stream, indent=2, sort_keys=True)
            stream.write("\n")

    if document["errors"]:
        for error in document["errors"]:
            print("FAIL %s" % error, file=sys.stderr)
        return 1
    print("check ok: binary %s (%s)" % (document["binary"], document["sha256"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
