"""The cross-slot prefix pool: an Inkling CUDA engine gets `--prefix-cache-mib auto` (or the run config's number).

    python -m pytest serve/test_inkling_prefix_cache_args.py
"""
from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve import inkling_kind  # noqa: E402
from strata_control import inkling_family  # noqa: E402


class PrefixCacheArgs(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def exe(self, with_flag: bool) -> str:
        p = self.tmp / ("strata-inkling-flag" if with_flag else "strata-inkling")
        p.write_bytes(b"\x7fELF ... --slot-cache-mib ... " + (b"--prefix-cache-mib " if with_flag else b"") + b"... end")
        return str(p)

    def call(self, args, cfg, with_flag=True):
        return inkling_kind.prefix_cache_args(args, cfg, self.exe(with_flag), announce=False)

    def test_auto_is_the_default(self):
        self.assertEqual(inkling_family.PREFIX_CACHE_DEFAULT, "auto")
        self.assertEqual(self.call(["--native", "m"], {}), ["--native", "m", "--prefix-cache-mib", "auto"])
        self.assertEqual(self.call(["--native", "m"], {"backend": "cuda"}), ["--native", "m", "--prefix-cache-mib", "auto"])

    def test_the_run_configs_number_is_used(self):
        self.assertEqual(self.call(["--native", "m"], {"prefix_cache_mib": 512}), ["--native", "m", "--prefix-cache-mib", "512"])

    def test_zero_and_bad_values_turn_it_off(self):
        for value in (0, -1, True, "8", 0.0):
            self.assertEqual(self.call(["--native", "m"], {"prefix_cache_mib": value}), ["--native", "m"], value)

    def test_only_the_cuda_engine_gets_it(self):
        for backend in ("hip", "sycl", "metal", "cpu"):
            self.assertEqual(self.call(["--native", "m"], {"backend": backend}), ["--native", "m"], backend)

    def test_an_engine_without_the_option_is_left_alone(self):
        self.assertEqual(self.call(["--native", "m"], {}, with_flag=False), ["--native", "m"])

    def test_the_persons_own_option_wins(self):
        args = ["--native", "m", "--prefix-cache-mib", "64"]
        self.assertEqual(self.call(list(args), {}), args)


if __name__ == "__main__":
    unittest.main()
