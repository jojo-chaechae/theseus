"""Shader store tests, with a stand-in compiler and no console."""

import os
import pathlib
import tempfile
import unittest
from unittest.mock import Mock

from ps4_shaders import compile_store, fetch_misses, send_binaries

# Copies the input to the output, and fails for the fragment stage.
FAKE = """#!/bin/sh
while [ $# -gt 0 ]; do
  case $1 in -s) stage=$2; shift;; -f) in=$2; shift;; -o) out=$2; shift;; esac; shift
done
[ "$stage" = fragment ] && { echo "Shader compilation failed: x" >&2; exit 1; }
cp "$in" "$out"
"""


class StoreTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = pathlib.Path(self.tmp.name)
        self.psbc = self.dir / "psbc"
        self.psbc.write_text(FAKE)
        self.psbc.chmod(0o755)
        self.store = self.dir / "store"
        (self.store / "spv").mkdir(parents=True)

    def tearDown(self):
        self.tmp.cleanup()

    def test_compiles_each_mode_once_and_reports_failures(self):
        (self.store / "spv" / "00ab.vertex.spv").write_bytes(b"v")
        (self.store / "spv" / "00cd.fragment.spv").write_bytes(b"f")
        failed = compile_store(self.store, self.psbc)
        self.assertEqual(len(failed), 2)
        for mode in ("base", "neo"):
            self.assertEqual((self.store / mode / "00ab.vertex.sb").read_bytes(), b"v")
            self.assertFalse((self.store / mode / "00cd.fragment.sb").exists())
        (self.store / "base" / "00ab.vertex.sb").write_bytes(b"kept")
        compile_store(self.store, self.psbc)
        self.assertEqual((self.store / "base" / "00ab.vertex.sb").read_bytes(), b"kept")

    def test_a_new_compiler_compiles_again(self):
        (self.store / "spv" / "00ab.vertex.spv").write_bytes(b"v")
        compile_store(self.store, self.psbc)
        (self.store / "base" / "00ab.vertex.sb").write_bytes(b"old")
        self.psbc.write_text(FAKE + "\n")
        compile_store(self.store, self.psbc)
        self.assertEqual((self.store / "base" / "00ab.vertex.sb").read_bytes(), b"v")

    def test_without_a_compiler_nothing_is_compiled(self):
        (self.store / "spv" / "00ab.vertex.spv").write_bytes(b"v")
        os.environ.pop("THESEUS_PSBC", None)
        import ps4_shaders

        ps4_shaders.ROOT = self.dir  # no local.toml
        self.assertEqual(compile_store(self.store), [])
        self.assertFalse((self.store / "base").exists())

    def test_fetch_moves_misses_and_send_skips_present(self):
        ps4, ftp = Mock(), Mock()
        ps4.ftp.side_effect = lambda op: op(ftp)
        ftp.nlst.return_value = ["00ab.vertex.spv"]
        ftp.retrbinary.side_effect = lambda cmd, write: write(b"spirv")
        self.assertEqual(fetch_misses(ps4, "t", self.store), ["00ab.vertex.spv"])
        self.assertEqual((self.store / "spv" / "00ab.vertex.spv").read_bytes(), b"spirv")
        ftp.delete.assert_called_once_with("00ab.vertex.spv")
        for mode in ("base", "neo"):
            (self.store / mode).mkdir()
            (self.store / mode / "00ab.vertex.sb").write_bytes(b"x")
        ftp.reset_mock()
        ftp.nlst.side_effect = [["00ab.vertex.sb"], []]
        send_binaries(ps4, "t", self.store)
        self.assertEqual([c.args[0] for c in ftp.storbinary.call_args_list], ["STOR 00ab.vertex.sb"])


if __name__ == "__main__":
    unittest.main()
