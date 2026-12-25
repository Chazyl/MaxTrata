#!/usr/bin/env python3
"""Fail-closed build-graph checks for the opt-in Maxwell/Pascal (sm_52 + sm_61) Inkling build.

Standard library only.  Every check runs inside the Z440 container through
tools/z440_evidence.py remote-exec; this file never touches a local build.

Usage:
  check_maxwell_build_graph.py --mode maxwell   --source-dir ... --build-dir ...
  check_maxwell_build_graph.py --mode upstream  --source-dir ... --build-dir ...
                               [--baseline-build-dir ...]
  check_maxwell_build_graph.py --mode maxwell   ... --preprocess
  check_maxwell_build_graph.py --probe-header ink_runner.cuh --mode maxwell ...
  check_maxwell_build_graph.py --self-test

Maxwell mode proves the configured graph is restricted to real-only sm_52 and
optionally sm_61: cache values are 52-real or 52-real;61-real, the SM120/EP/
vision targets are absent, and every Inkling CUDA compile command carries
-DSTRATA_INK_MAXWELL=1 with real-only sm_52/sm_61 code including sm_52.
Upstream mode proves the fork's default (OFF) build matches a pristine base.
"""
import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile

SM120_SOURCE = "ink_moe_fp4_sm120.cu"
FORBIDDEN_TARGETS = (
    "strata_inkling_cuda_sm120",
    "strata_inkling_ep_cuda",
    "strata-inkling-vit-check",
)
REQUIRED_TARGET = "strata-inkling"

# Headers that must never be reachable from the Maxwell translation units.
# The Maxwell/Pascal path enables the in-pack DSpark drafter (ink_dspark.cuh and
# its kernel/DFlash2 helpers), so those are allowed; the SM120/5090/vision
# paths stay excluded.
FORBIDDEN_HEADERS = (
    "ink_attn_tc.cuh",
    "ink_rtx5060ti_opt.cuh",
    "ink_5060ti_fp8.cuh",
    "ink_rtx5090_kernels.cuh",
    "ink_rtx5090_fp8.cuh",
    "ink_rtx5090_bspec_kernels.cuh",
    "ink_rtx5090_bspec.cuh",
    "ink_pdl_kernels.cuh",
    "ink_5090_draft_policy.cuh",
    "ink_vision_cuda.cuh",
)
# Files whose contents may not name a --forbid-symbols token.
SYMBOL_FILES = ("ink_runner.cuh", "ink_moe_cuda.cuh", "ink_cuda_backend.cu", "ink_spec.cuh")
# Headers whose Maxwell-preprocessed body may not name a reduced-precision or
# tensor-op cuBLAS token.  The tokens stay legal in ink_cuda.cuh's upstream
# #else arm; attribution is what --require-f32-cublas checks.
F32_CUBLAS_FILES = ("ink_runner.cuh", "ink_moe_cuda.cuh", "ink_hybrid.cuh")
FORBIDDEN_CUBLAS_TOKENS = (
    "CUBLAS_COMPUTE_32I",
    "CUBLAS_COMPUTE_32F_FAST_TF32",
    "CUBLAS_GEMM_DEFAULT_TENSOR_OP",
)
# Host-only / declaration-only headers never trigger the symbol scan.
EXCLUDED_SYMBOL_FILES = ("ink_sm120_cfg.cuh", "ink_moe_fp4_sm120.cuh")

GENCODE_FLAGS = ("-gencode", "--generate-code")
ARCH_FLAGS = ("-arch", "--gpu-architecture")
ACCEPTED_GENCODES = ("arch=compute_52,code=sm_52", "arch=compute_61,code=sm_61")
REQUIRED_GENCODE = "arch=compute_52,code=sm_52"
ACCEPTED_ARCHS = ("sm_52", "sm_61")
ACCEPTED_CACHE_ARCHS = ("52-real", "52-real;61-real")

MARKER_RE = re.compile(r'^\s*#\s*(?:line\s+)?(\d+)\s+"([^"]*)"')


class CheckError(Exception):
    """A check could not run; the caller fails closed."""


# ---------------------------------------------------------------------------
# CMakeCache.txt
# ---------------------------------------------------------------------------

def parse_cache(path):
    if not os.path.isfile(path):
        raise CheckError("CMakeCache.txt is missing: %s" % path)
    cache = {}
    with open(path, "r", encoding="utf-8", errors="replace") as stream:
        for line in stream:
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("//"):
                continue
            match = re.match(r"^([A-Za-z0-9_]+):([A-Za-z0-9_]+)=(.*)$", line)
            if match:
                cache[match.group(1)] = (match.group(2), match.group(3))
    return cache


def _fmt_cache(entry):
    if entry is None:
        return "missing"
    return "%s=%s" % (entry[0], entry[1])


def check_cache_maxwell(cache):
    errors = []
    for key, value in (
        ("STRATA_INK_MAXWELL", ("BOOL", "ON")),
        ("STRATA_ENABLE_CUDA", ("BOOL", "ON")),
    ):
        actual = cache.get(key)
        if actual != value:
            errors.append("FAIL CMakeCache.txt: %s:%s=%s required, got %s"
                          % (key, value[0], value[1], _fmt_cache(actual)))
    arch = None
    for key in ("CMAKE_CUDA_ARCHITECTURES", "STRATA_INK_CUDA_ARCHS"):
        actual = cache.get(key)
        if actual is None or actual[0] != "STRING" or actual[1] not in ACCEPTED_CACHE_ARCHS:
            errors.append("FAIL CMakeCache.txt: %s must be one of %s, got %s"
                          % (key, ", ".join(ACCEPTED_CACHE_ARCHS), _fmt_cache(actual)))
        elif arch is None:
            arch = actual[1]
        elif actual[1] != arch:
            errors.append("FAIL CMakeCache.txt: CUDA arch controls disagree: %s" % _fmt_cache(actual))
    return errors


def check_cache_upstream(cache):
    actual = cache.get("STRATA_INK_MAXWELL")
    if actual != ("BOOL", "OFF"):
        return ["FAIL CMakeCache.txt: STRATA_INK_MAXWELL:BOOL=OFF required, got %s" % _fmt_cache(actual)]
    return []


def check_upstream_commands(entries):
    """A default configure without -DSTRATA_INK_MAXWELL must define it nowhere."""
    errors = []
    for entry in entries:
        argv = entry_argv(entry)
        if any(token == "-DSTRATA_INK_MAXWELL" or token.startswith("-DSTRATA_INK_MAXWELL=")
               for token in argv):
            errors.append("FAIL default build compile command defines STRATA_INK_MAXWELL: %s"
                          % entry_file(entry))
    return errors


# ---------------------------------------------------------------------------
# Ninja target graph
# ---------------------------------------------------------------------------

def run_ninja_targets(build_dir):
    try:
        result = subprocess.run(
            ["ninja", "-C", build_dir, "-t", "targets", "all"],
            capture_output=True, text=True, errors="replace", timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise CheckError("could not run ninja -t targets all in %s: %s" % (build_dir, exc)) from exc
    if result.returncode != 0:
        raise CheckError("ninja -t targets all failed in %s (exit %d): %s"
                         % (build_dir, result.returncode, result.stdout.strip()[-800:]))
    return result.stdout


def target_names(text):
    names = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        names.append(line.split(": ", 1)[0].strip())
    return names


def check_targets_text(text):
    errors = []
    names = target_names(text)
    for bad in FORBIDDEN_TARGETS:
        if any(name == bad for name in names) or re.search(_plain_pattern(bad), text):
            errors.append("FAIL forbidden target present: %s" % bad)
    if SM120_SOURCE in text:
        errors.append("FAIL forbidden build edge present: %s" % SM120_SOURCE)
    if REQUIRED_TARGET not in names:
        errors.append("FAIL required target missing: %s" % REQUIRED_TARGET)
    return errors


# ---------------------------------------------------------------------------
# compile_commands.json
# ---------------------------------------------------------------------------

def load_compile_commands(build_dir):
    path = os.path.join(build_dir, "compile_commands.json")
    if not os.path.isfile(path):
        raise CheckError("compile_commands.json is missing: %s" % path)
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as stream:
            document = json.load(stream)
    except (OSError, ValueError) as exc:
        raise CheckError("could not parse %s: %s" % (path, exc)) from exc
    if not isinstance(document, list):
        raise CheckError("%s is not a JSON array" % path)
    return document


def entry_argv(entry):
    if isinstance(entry.get("arguments"), list):
        return [str(a) for a in entry["arguments"]]
    command = entry.get("command")
    if command:
        return shlex.split(command)
    raise CheckError("compile_commands entry has neither arguments nor command")


def entry_file(entry):
    value = entry.get("file")
    if not value:
        raise CheckError("compile_commands entry has no file")
    return str(value)


def is_cuda_entry(entry, argv):
    return entry_file(entry).endswith(".cu") or os.path.basename(argv[0]).startswith("nvcc")


def inkling_cuda_entries(entries):
    chosen = []
    for entry in entries:
        argv = entry_argv(entry)
        path = entry_file(entry).replace("\\", "/")
        if "engine/src/inkling2/" in path and is_cuda_entry(entry, argv):
            chosen.append((entry, argv, path))
    return chosen


def _flag_values(argv, flags):
    values = []
    index = 0
    while index < len(argv):
        token = argv[index]
        for flag in flags:
            if token == flag:
                if index + 1 < len(argv):
                    values.append(argv[index + 1])
                index += 1
                break
            if token.startswith(flag + "="):
                values.append(token[len(flag) + 1:])
                break
        index += 1
    return values


def normalize_gencode(value):
    value = value.strip().strip('"').strip("'")
    value = value.replace("[", "").replace("]", "")
    return re.sub(r"\s+", "", value)


def normalize_arch(value):
    return value.strip().strip('"').strip("'")


def check_commands(entries):
    errors = []
    chosen = inkling_cuda_entries(entries)
    if not chosen:
        errors.append("FAIL no Inkling CUDA compile command found under engine/src/inkling2/")
        return errors
    for entry, argv, path in chosen:
        label = os.path.relpath(path, os.path.dirname(path))
        if os.path.basename(path) == SM120_SOURCE:
            errors.append("FAIL %s: SM120 source must not be compiled" % path)
        if not any(token == "-DSTRATA_INK_MAXWELL=1" for token in argv):
            errors.append("FAIL %s: compile command is missing -DSTRATA_INK_MAXWELL=1" % path)
        gencodes = _flag_values(argv, GENCODE_FLAGS)
        if not gencodes:
            errors.append("FAIL %s: no --generate-code value" % path)
        normalized = {normalize_gencode(value) for value in gencodes}
        if normalized - set(ACCEPTED_GENCODES):
            errors.append("FAIL %s: non-Maxwell --generate-code value(s): %s"
                          % (path, ", ".join(sorted(normalized - set(ACCEPTED_GENCODES)))))
        if REQUIRED_GENCODE not in normalized:
            errors.append("FAIL %s: missing required sm_52 --generate-code value" % path)
        for value in gencodes:
            code = normalize_gencode(value).split("code=", 1)[-1]
            if "compute_52" in code or "compute_61" in code:
                errors.append("FAIL %s: virtual PTX code requested: %s" % (path, value))
        for value in _flag_values(argv, ARCH_FLAGS):
            if normalize_arch(value) not in ACCEPTED_ARCHS:
                errors.append("FAIL %s: non-Maxwell -arch value: %s" % (path, value))
    return errors


# ---------------------------------------------------------------------------
# Upstream / baseline comparison
# ---------------------------------------------------------------------------

def _replace_roots(text, roots):
    for root, placeholder in sorted(roots, key=lambda item: -len(item[0])):
        if root:
            text = text.replace(root, placeholder)
    return text


def _flag_stream(argv, source_file):
    """Drop the compiler, the source file and output/dependency paths; keep semantic flags."""
    out = []
    index = 1
    absolute = os.path.normpath(source_file)
    base = os.path.basename(source_file)
    while index < len(argv):
        token = argv[index]
        if token in ("-o", "-MT", "-MF", "-MQ"):
            index += 2
            continue
        if token.startswith("-o") and len(token) > 2 and not token.startswith("-o:"):
            index += 1
            continue
        if token in ("-c", "-MD", "-MMD"):
            index += 1
            continue
        if os.path.normpath(token) == absolute or os.path.basename(token) == base:
            index += 1
            continue
        out.append(token)
        index += 1
    return out


def normalized_commands(entries, roots):
    result = {}
    for entry, argv, path in inkling_cuda_entries(entries):
        flags = tuple(sorted(_replace_roots(token, roots) for token in _flag_stream(argv, path)))
        result.setdefault(os.path.basename(path), []).append(flags)
    for key in result:
        result[key].sort()
    return result


def _is_configure_input(name):
    # ninja lists CMake source files as phony reconfigure edges, not build targets;
    # the fork necessarily adds engine/cmake/strata_maxwell.cmake so they cannot match.
    base = os.path.basename(name.replace("\\", "/"))
    return base == "CMakeLists.txt" or base.endswith(".cmake")


def normalized_targets(text, roots):
    names = [_replace_roots(name, roots) for name in target_names(text)]
    return sorted(name for name in names if not _is_configure_input(name))


def compare_upstream(fork_cache, base_cache, fork_targets, base_targets,
                     fork_entries, base_entries, fork_source_dir, fork_build_dir,
                     base_build_dir):
    errors = []
    for key in ("CMAKE_CUDA_ARCHITECTURES", "STRATA_INK_CUDA_ARCHS"):
        if fork_cache.get(key) != base_cache.get(key):
            errors.append("FAIL upstream %s differs: fork %s, base %s"
                          % (key, _fmt_cache(fork_cache.get(key)), _fmt_cache(base_cache.get(key))))
    fork_roots = [(fork_source_dir, "<SRC>"), (os.path.dirname(fork_source_dir), "<REPO>"),
                  (fork_build_dir, "<BUILD>")]
    base_roots = [(base_source_root(base_entries), "<SRC>"), (base_build_dir, "<BUILD>")]
    fork_targets_norm = normalized_targets(fork_targets, fork_roots)
    base_targets_norm = normalized_targets(base_targets, base_roots)
    if fork_targets_norm != base_targets_norm:
        only_fork = sorted(set(fork_targets_norm) - set(base_targets_norm))[:5]
        only_base = sorted(set(base_targets_norm) - set(fork_targets_norm))[:5]
        errors.append("FAIL upstream target graph differs (fork-only: %s; base-only: %s)"
                      % (only_fork, only_base))
    fork_commands = normalized_commands(fork_entries, fork_roots)
    base_commands = normalized_commands(base_entries, base_roots)
    if fork_commands != base_commands:
        keys = sorted(set(fork_commands) | set(base_commands))
        differing = [key for key in keys if fork_commands.get(key) != base_commands.get(key)]
        errors.append("FAIL upstream Inkling CUDA flags differ for: %s" % ", ".join(differing[:5]))
    return errors


def base_source_root(entries):
    for entry, _argv, path in inkling_cuda_entries(entries):
        marker = "/engine/src/inkling2/"
        if marker in path:
            return path[:path.index(marker)] + "/engine"
        marker = "engine/src/inkling2/"
        if marker in path:
            return path[:path.index(marker)] + "engine"
    return ""


# ---------------------------------------------------------------------------
# Preprocessed-source scan
# ---------------------------------------------------------------------------

def _plain_pattern(token):
    return r"(?<![A-Za-z0-9_])" + re.escape(token) + r"(?![A-Za-z0-9_])"


def _symbol_pattern(token):
    # A trailing "::" marks a namespace prefix: match its uses, not only a bare namespace.
    if token.endswith("::"):
        return r"(?<![A-Za-z0-9_])" + re.escape(token)
    # A trailing "*" is a prefix wildcard (e.g. sm120::moe_*): match the prefix with no trailing boundary.
    if token.endswith("*"):
        return r"(?<![A-Za-z0-9_])" + re.escape(token[:-1])
    return r"(?<![A-Za-z0-9_])" + re.escape(token) + r"(?![A-Za-z0-9_])"


def _strip_line(line, in_block):
    """Remove comments and string/char literals so markers in text are not tokens."""
    out = []
    index = 0
    length = len(line)
    while index < length:
        char = line[index]
        if in_block:
            if char == "*" and index + 1 < length and line[index + 1] == "/":
                in_block = False
                index += 2
            else:
                index += 1
            continue
        if char == "/" and index + 1 < length and line[index + 1] == "*":
            in_block = True
            index += 2
            continue
        if char == "/" and index + 1 < length and line[index + 1] == "/":
            break
        if char in ('"', "'"):
            quote = char
            index += 1
            while index < length:
                if line[index] == "\\":
                    index += 2
                    continue
                if line[index] == quote:
                    index += 1
                    break
                index += 1
            out.append(quote + quote)
            continue
        out.append(char)
        index += 1
    return "".join(out), in_block


def _marker_has_header(path):
    parts = [part for part in path.replace("\\", "/").split("/") if part]
    return [header for header in FORBIDDEN_HEADERS if header in parts]


def scan_preprocessed(text, forbid_symbols=()):
    errors = []
    current = ""
    in_block = False
    reported_headers = set()
    for raw in text.splitlines():
        marker = MARKER_RE.match(raw)
        if marker:
            current = marker.group(2)
            for header in _marker_has_header(current):
                if header not in reported_headers:
                    reported_headers.add(header)
                    errors.append("FAIL forbidden header %s appears in preprocessor marker %s"
                                  % (header, current))
            continue
        cleaned, in_block = _strip_line(raw, in_block)
        base = os.path.basename(current.replace("\\", "/"))
        if base in EXCLUDED_SYMBOL_FILES or base not in SYMBOL_FILES:
            continue
        for symbol in forbid_symbols:
            if symbol and re.search(_symbol_pattern(symbol), cleaned):
                errors.append("FAIL forbidden symbol %r reached %s: %s"
                              % (symbol, base, raw.strip()[:160]))
    return errors


def scan_preprocessed_f32_cublas(text):
    """Fail if a reduced-precision or tensor-op cuBLAS token reaches the
    Maxwell-preprocessed body of a routed header.  Only ink_cuda.cuh may name
    those tokens (in its upstream #else arm), so a hit in a routed header means
    a reachable call site still asks for INT8, TF32 or tensor-op GEMM."""
    errors = []
    current = ""
    in_block = False
    for raw in text.splitlines():
        marker = MARKER_RE.match(raw)
        if marker:
            current = marker.group(2)
            continue
        cleaned, in_block = _strip_line(raw, in_block)
        base = os.path.basename(current.replace("\\", "/"))
        if base not in F32_CUBLAS_FILES:
            continue
        for token in FORBIDDEN_CUBLAS_TOKENS:
            if re.search(_plain_pattern(token), cleaned):
                errors.append("FAIL reduced-precision cuBLAS token %s reached %s: %s"
                              % (token, base, raw.strip()[:160]))
    return errors


def _strip_text(text):
    """Strip comments and literals from every line, preserving order (no markers needed)."""
    out = []
    in_block = False
    for raw in text.splitlines():
        cleaned, in_block = _strip_line(raw, in_block)
        out.append(cleaned)
    return "\n".join(out)


def check_policy_order(text):
    """The Maxwell startup policy call must run before cached configuration and model allocation."""
    errors = []
    cleaned = _strip_text(text)
    call = cleaned.find("ink_cuda_maxwell_startup_policy(")
    if call < 0:
        return ["FAIL policy-order: ink_cuda_maxwell_startup_policy(gpu_id_) call not found"]
    first_sm120 = cleaned.find("plan_in.sm120")
    if first_sm120 < 0 or call > first_sm120:
        errors.append("FAIL policy-order: the policy call must appear before the first plan_in.sm120")
    first_load = cleaned.find("model_.load_from_model_file")
    if first_load < 0 or call > first_load:
        errors.append("FAIL policy-order: the policy call must appear before model_.load_from_model_file")
    env_reject = cleaned.find("ink_maxwell_env_from_process")
    if env_reject < 0 or (first_load >= 0 and env_reject > first_load):
        errors.append("FAIL policy-order: the environment rejection helper must appear before model_.load_from_model_file")
    report = cleaned.find("sm120::available()")
    if report < 0 or (first_load >= 0 and report > first_load):
        errors.append("FAIL policy-order: the policy report (sm120::available()) must appear before model_.load_from_model_file")
    return errors


# ---------------------------------------------------------------------------
# nvcc preprocessing (runs only inside the container)
# ---------------------------------------------------------------------------

def _preprocess_argv(argv, source_file, replacement_file=None):
    result = [argv[0]]
    index = 1
    absolute = os.path.normpath(source_file)
    base = os.path.basename(source_file)
    replaced = False
    while index < len(argv):
        token = argv[index]
        if token in ("-o", "-MT", "-MF", "-MQ"):
            index += 2
            continue
        if token.startswith("-o") and len(token) > 2 and not token.startswith("-o:"):
            index += 1
            continue
        if token in ("-c", "-MD", "-MMD"):
            index += 1
            continue
        if os.path.normpath(token) == absolute or os.path.basename(token) == base:
            result.append(replacement_file or token)
            replaced = True
            index += 1
            continue
        result.append(token)
        index += 1
    if replacement_file and not replaced:
        result.append(replacement_file)
    result.append("-E")
    return result


def run_nvcc(argv, cwd, timeout=180):
    try:
        result = subprocess.run(argv, cwd=cwd, capture_output=True, text=True,
                                errors="replace", timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise CheckError("could not run nvcc -E in %s: %s" % (cwd, exc)) from exc
    if result.returncode != 0:
        raise CheckError("nvcc -E failed (exit %d)\ncommand: %s\noutput: %s"
                         % (result.returncode, " ".join(argv), result.stdout.strip()[-2000:]))
    return result.stdout


def backend_entry(entries):
    for entry, argv, path in inkling_cuda_entries(entries):
        if os.path.basename(path) == "ink_cuda_backend.cu":
            return entry, argv, path
    raise CheckError("no ink_cuda_backend.cu entry in compile_commands.json")


def preprocess_backend(build_dir, entries):
    """Run nvcc -E on ink_cuda_backend.cu and return the preprocessed text."""
    entry, argv, path = backend_entry(entries)
    cwd = entry.get("directory") or build_dir
    return run_nvcc(_preprocess_argv(argv, path), cwd)


def run_preprocess(build_dir, entries, forbid_symbols, require_f32_cublas=False, policy_order=False):
    output = preprocess_backend(build_dir, entries)
    errors = scan_preprocessed(output, forbid_symbols)
    if require_f32_cublas:
        errors.extend(scan_preprocessed_f32_cublas(output))
    if policy_order:
        errors.extend(check_policy_order(output))
    return errors


def run_probe(build_dir, entries, header, forbid_symbols):
    _entry, argv, path = backend_entry(entries)
    cwd = _entry.get("directory") or build_dir
    with tempfile.TemporaryDirectory(prefix="maxwell-probe-") as workdir:
        probe = os.path.join(workdir, "probe.cu")
        with open(probe, "w", encoding="utf-8") as stream:
            stream.write('#include "%s"\n' % header)
        command = _preprocess_argv(argv, path, replacement_file=probe)
        output = run_nvcc(command, cwd)
    return scan_preprocessed(output, forbid_symbols)


# ---------------------------------------------------------------------------
# Mode drivers
# ---------------------------------------------------------------------------

def evaluate_maxwell(source_dir, build_dir, forbid_symbols=(), preprocess=False,
                     probe_header=None, targets_text=None, require_f32_cublas=False,
                     policy_order=False):
    errors = []
    cache = parse_cache(os.path.join(build_dir, "CMakeCache.txt"))
    errors.extend(check_cache_maxwell(cache))
    text = targets_text if targets_text is not None else run_ninja_targets(build_dir)
    errors.extend(check_targets_text(text))
    entries = load_compile_commands(build_dir)
    errors.extend(check_commands(entries))
    if preprocess:
        errors.extend(run_preprocess(build_dir, entries, forbid_symbols, require_f32_cublas, policy_order))
    if probe_header:
        errors.extend(run_probe(build_dir, entries, probe_header, forbid_symbols))
    return errors


def evaluate_upstream(source_dir, build_dir, baseline_build_dir=None):
    errors = []
    cache = parse_cache(os.path.join(build_dir, "CMakeCache.txt"))
    errors.extend(check_cache_upstream(cache))
    fork_targets = run_ninja_targets(build_dir)
    fork_entries = load_compile_commands(build_dir)
    errors.extend(check_upstream_commands(fork_entries))
    if baseline_build_dir:
        base_cache = parse_cache(os.path.join(baseline_build_dir, "CMakeCache.txt"))
        base_targets = run_ninja_targets(baseline_build_dir)
        base_entries = load_compile_commands(baseline_build_dir)
        errors.extend(compare_upstream(cache, base_cache, fork_targets, base_targets,
                                       fork_entries, base_entries, source_dir, build_dir,
                                       baseline_build_dir))
    return errors


def _selftest():
    """Assert the parsers accept the Maxwell graph and reject each seeded violation."""
    failures = []

    def expect(condition, label):
        if not condition:
            failures.append("FAIL self-test: " + label)

    def has_error(errors, needle):
        return any(needle in error for error in errors)

    good_cache = {
        "STRATA_INK_MAXWELL": ("BOOL", "ON"),
        "CMAKE_CUDA_ARCHITECTURES": ("STRING", "52-real;61-real"),
        "STRATA_INK_CUDA_ARCHS": ("STRING", "52-real;61-real"),
        "STRATA_ENABLE_CUDA": ("BOOL", "ON"),
    }
    expect(check_cache_maxwell(good_cache) == [], "valid dual-arch Maxwell cache rejected")
    single_cache = dict(good_cache, CMAKE_CUDA_ARCHITECTURES=("STRING", "52-real"),
                        STRATA_INK_CUDA_ARCHS=("STRING", "52-real"))
    expect(check_cache_maxwell(single_cache) == [], "valid sm_52-only Maxwell cache rejected")
    bad_cache = dict(good_cache)
    bad_cache["CMAKE_CUDA_ARCHITECTURES"] = ("STRING", "52")
    expect(has_error(check_cache_maxwell(bad_cache), "CMAKE_CUDA_ARCHITECTURES"), "52 cache not rejected")
    bad_cache = dict(good_cache)
    bad_cache["STRATA_INK_CUDA_ARCHS"] = ("STRING", "52-real")
    expect(has_error(check_cache_maxwell(bad_cache), "disagree"), "arch disagreement not rejected")

    good_targets = "strata-inkling: phony\nlibstrata_inkling_cuda.a: phony\n"
    expect(check_targets_text(good_targets) == [], "valid target graph rejected")
    expect(has_error(check_targets_text("strata_inkling_cuda_sm120: phony\nstrata-inkling: phony\n"),
                     "strata_inkling_cuda_sm120"), "SM120 target not rejected")
    expect(has_error(check_targets_text("strata_inkling_ep_cuda: phony\nstrata-inkling: phony\n"),
                     "strata_inkling_ep_cuda"), "EP target not rejected")
    expect(has_error(check_targets_text("strata-inkling-vit-check: phony\nstrata-inkling: phony\n"),
                     "strata-inkling-vit-check"), "vision target not rejected")
    expect(has_error(check_targets_text("libstrata_inkling_cuda.a: phony\n"),
                     "required target missing"), "missing strata-inkling not rejected")

    def command(source, gencode="--generate-code=arch=compute_52,code=[sm_52] --generate-code=arch=compute_61,code=[sm_61]",
                define=True, arch=None):
        args = ["/usr/local/cuda-12.8/bin/nvcc", "-std=c++20"]
        if define:
            args.append("-DSTRATA_INK_MAXWELL=1")
        if gencode:
            args.extend(gencode.split() if isinstance(gencode, str) else gencode)
        if arch:
            args.append(arch)
        args += ["-c", source, "-o", "/tmp/obj.o"]
        return {"directory": "/tmp/build", "file": source, "arguments": args}

    backend = "/work/strata/engine/src/inkling2/cuda/ink_cuda_backend.cu"
    expect(check_commands([command(backend)]) == [], "valid dual-arch Maxwell command rejected")
    expect(check_commands([command(backend, gencode="--generate-code=arch=compute_52,code=[sm_52]")]) == [],
           "valid sm_52-only Maxwell command rejected")
    expect(has_error(check_commands([command(backend, define=False)]), "missing -DSTRATA_INK_MAXWELL=1"),
           "missing define not rejected")
    expect(check_commands([command(backend, gencode="-gencode=arch=compute_52,code=sm_52")]) == [],
           "unbracketed gencode rejected")
    expect(has_error(check_commands([command(backend, gencode="-gencode=arch=compute_52,code=[compute_52]")]),
                     "virtual PTX"), "virtual PTX not rejected")
    expect(has_error(check_commands([command(backend, gencode="-gencode=arch=compute_61,code=[compute_61] "
                                               "--generate-code=arch=compute_52,code=[sm_52]")]),
                     "virtual PTX"), "sm_61 virtual PTX not rejected")
    expect(has_error(check_commands([command(backend, gencode="-gencode=arch=compute_61,code=[sm_61]")]),
                     "missing required sm_52"), "sm_61-only command not rejected")
    expect(has_error(check_commands([command(backend, gencode="-gencode=arch=compute_75,code=[sm_75]")]),
                     "non-Maxwell"), "sm_75 gencode not rejected")
    expect(has_error(check_commands([command(backend, arch="-arch=compute_52")]),
                     "non-Maxwell -arch"), "compute_52 -arch not rejected")
    expect(check_commands([command(backend, arch="-arch=sm_52")]) == [], "sm_52 -arch rejected")
    expect(check_commands([command(backend, arch="-arch=sm_61")]) == [], "sm_61 -arch rejected")
    conflict = command(backend)
    conflict["arguments"].append("-gencode=arch=compute_75,code=[sm_75]")
    expect(has_error(check_commands([conflict]), "non-Maxwell --generate-code"),
           "conflicting gencode not rejected")
    sm120 = command("/work/strata/engine/src/inkling2/cuda/ink_moe_fp4_sm120.cu")
    expect(has_error(check_commands([sm120]), "SM120 source"), "SM120 source not rejected")

    # preprocessor: marker attribution and literal stripping
    text = ('# 1 "/work/strata/engine/src/inkling2/cuda/ink_attn_tc.cuh"\n'
            'int x;\n')
    expect(has_error(scan_preprocessed(text), "forbidden header"), "forbidden header not rejected")
    text = '# 1 "/work/strata/engine/src/inkling2/cuda/ink_dspark.cuh"\nint dspark_ok;\n'
    expect(scan_preprocessed(text) == [], "Maxwell DSpark header rejected")
    text = '# 1 "/work/strata/engine/src/inkling2/cuda/ink_runner.cuh"\nconst char* s = "rtx5090::x";\n'
    expect(scan_preprocessed(text, ["rtx5090::"]) == [], "string literal false positive")
    text = '# 1 "/work/strata/engine/src/inkling2/cuda/ink_runner.cuh"\nrtx5090::Rtx5090Fp8Engine e;\n'
    expect(has_error(scan_preprocessed(text, ["rtx5090::"]), "forbidden symbol"),
           "namespace prefix not rejected")
    text = '# 1 "/work/strata/engine/src/inkling2/cuda/ink_sm120_cfg.cuh"\nsm120::available();\n'
    expect(scan_preprocessed(text, ["sm120::available()"]) == [], "excluded header scanned")

    # --require-f32-cublas: token attribution and plain-f32 acceptance
    text = ('# 1 "/work/strata/engine/src/inkling2/cuda/ink_runner.cuh"\n'
            'cublasGemmEx(..., CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT);\n')
    expect(has_error(scan_preprocessed_f32_cublas(text), "CUBLAS_COMPUTE_32I"),
           "reduced-precision cuBLAS token not rejected")
    text = ('# 1 "/work/strata/engine/src/inkling2/cuda/ink_cuda.cuh"\n'
            '#define X CUBLAS_GEMM_DEFAULT_TENSOR_OP\n')
    expect(scan_preprocessed_f32_cublas(text) == [], "unlisted header cuBLAS token rejected")
    text = ('# 1 "/work/strata/engine/src/inkling2/cuda/ink_runner.cuh"\n'
            'cublasGemmEx(..., CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);\n')
    expect(scan_preprocessed_f32_cublas(text) == [], "plain f32 cuBLAS token rejected")

    # upstream comparison
    off_cache = {"STRATA_INK_MAXWELL": ("BOOL", "OFF")}
    expect(check_cache_upstream(off_cache) == [], "OFF cache rejected")
    expect(has_error(check_cache_upstream(good_cache), "OFF required"), "ON upstream cache not rejected")
    argv = command(backend)["arguments"]
    entries = [{"directory": "/tmp/fork", "file": backend, "arguments": argv}]
    base_backend = "/tmp/base/src/engine/src/inkling2/cuda/ink_cuda_backend.cu"
    base_entries = [{"directory": "/tmp/base", "file": base_backend,
                     "arguments": [token.replace("/tmp/build", "/tmp/base") for token in argv]}]
    targets = "strata-inkling: phony\n"
    expect(compare_upstream(off_cache, {}, targets, targets, entries, base_entries,
                            "/work/strata/engine", "/tmp/fork", "/tmp/base") == [],
           "matching upstream graph rejected")
    expect(check_upstream_commands([command(backend, define=False)]) == [],
           "OFF compile command define rejected")
    expect(has_error(check_upstream_commands([command(backend, define=True)]),
                     "defines STRATA_INK_MAXWELL"), "ON compile command define not rejected")
    configure_edges = "a/CMakeLists.txt: phony\na/tool.cmake: phony\nstrata-inkling: phony\n"
    expect(normalized_targets(configure_edges, []) == ["strata-inkling"],
           "configure inputs not filtered from target comparison")

    # --policy-order: the policy call runs before cached config and model allocation; report present
    policy_ok = (
        'static bool ink_cuda_maxwell_startup_policy(const BackendOpts& opts, std::string& err) {\n'
        '  auto env = strata::core::ink_maxwell_env_from_process();\n'
        '  int tc = (int)strata::ink::sm120::available();\n'
        '  return true;\n'
        '}\n'
        'bool init() {\n'
        '  if (!ink_cuda_maxwell_startup_policy(opts, err)) return false;\n'
        '  plan_in.sm120 = &strata::ink::sm120_cfg(gpu_id_);\n'
        '  model_.load_from_model_file();\n'
        '}\n'
    )
    expect(check_policy_order(policy_ok) == [], "correct policy order rejected")
    policy_rev = (
        'bool init() {\n'
        '  model_.load_from_model_file();\n'
        '  plan_in.sm120 = &x;\n'
        '  if (!ink_cuda_maxwell_startup_policy(opts, err)) return false;\n'
        '}\n'
        'auto env = strata::core::ink_maxwell_env_from_process();\n'
        'int tc = (int)strata::ink::sm120::available();\n'
    )
    expect(has_error(check_policy_order(policy_rev), "policy-order"), "reversed policy order not rejected")
    policy_missing = 'bool init() { plan_in.sm120 = &x; model_.load_from_model_file(); }\n'
    expect(has_error(check_policy_order(policy_missing), "not found"), "missing policy call not rejected")

    # wildcard prefix: sm120::moe_* matches moe_* uses but not an unrelated sm120:: symbol
    expect(re.search(_symbol_pattern("sm120::moe_*"), "sm120::moe_gu_tc(x);") is not None,
           "wildcard prefix did not match")
    expect(re.search(_symbol_pattern("sm120::moe_*"), "sm120::available()") is None,
           "wildcard prefix matched an unrelated symbol")
    expect(re.search(_symbol_pattern("rtx5090::"), "rtx5090::Rtx5090Fp8Engine e;") is not None,
           "namespace prefix stopped matching")

    if failures:
        for failure in failures:
            print(failure, file=sys.stderr)
        return 1
    print("check ok: self-test")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="Fail-closed Maxwell build-graph checks.")
    parser.add_argument("--mode", choices=("maxwell", "upstream"))
    parser.add_argument("--source-dir")
    parser.add_argument("--build-dir")
    parser.add_argument("--baseline-build-dir")
    parser.add_argument("--preprocess", action="store_true")
    parser.add_argument("--require-f32-cublas", action="store_true")
    parser.add_argument("--policy-order", action="store_true")
    parser.add_argument("--probe-header")
    parser.add_argument("--forbid-symbols", default="")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)

    if args.self_test:
        return _selftest()
    if not args.mode or not args.source_dir or not args.build_dir:
        parser.error("--mode, --source-dir and --build-dir are required")
    forbid_symbols = [item.strip() for item in args.forbid_symbols.split(",") if item.strip()]

    try:
        if args.mode == "maxwell":
            errors = evaluate_maxwell(args.source_dir, args.build_dir, forbid_symbols,
                                      preprocess=args.preprocess,
                                      probe_header=args.probe_header,
                                      require_f32_cublas=args.require_f32_cublas,
                                      policy_order=args.policy_order)
        else:
            errors = evaluate_upstream(args.source_dir, args.build_dir, args.baseline_build_dir)
    except CheckError as exc:
        print("FAIL %s" % exc, file=sys.stderr)
        return 1
    if errors:
        for error in errors:
            print(error, file=sys.stderr)
        return 1
    print("check ok: %s" % args.mode)
    return 0


if __name__ == "__main__":
    sys.exit(main())
