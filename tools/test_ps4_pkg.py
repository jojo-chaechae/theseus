"""PS4 package runner tests, with a mocked console and no game data."""

import contextlib
import importlib.util
import io
import pathlib
import sys
import tempfile
import unittest
from unittest.mock import Mock, call, patch

TOOLS = pathlib.Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("ps4_pkg", TOOLS / "ps4-pkg.py")
ps4_pkg = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ps4_pkg)

TID = "TITLE0000"
CONTENT_ID = b"UP0000-TITLE0000_00-LABEL"


def make_package(path):
    head = bytearray(0x64)
    head[:4] = b"\x7fCNT"
    head[0x40:0x64] = CONTENT_ID.ljust(0x24, b"0")
    path.write_bytes(head)


class MainTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = pathlib.Path(self.tmp.name)
        self.pkg = self.dir / "example.pkg"
        make_package(self.pkg)
        self.elf = self.dir / "ctl.elf"
        self.ps4 = Mock()
        self.ps4.work_dir = "/data"

    @contextlib.contextmanager
    def run_main(self, *args, install_effect=None):
        mocks = {name: Mock() for name in (
            "send_binaries", "prepare_shots", "prepare_perf", "prepare_input",
            "upload_data", "upload", "ctl", "fetch_shots", "fetch_roots",
        )}
        mocks["install"] = Mock(side_effect=install_effect)
        mocks["fetch_misses"] = Mock(return_value=False)
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch.object(sys, "argv", ["ps4-pkg.py", str(self.pkg), *args]))
            stack.enter_context(patch.object(ps4_pkg, "config", return_value={"installer_port": 12800}))
            stack.enter_context(patch.object(ps4_pkg, "Ps4", return_value=self.ps4))
            stack.enter_context(patch.object(ps4_pkg, "ctl_payload", return_value=self.elf))
            stack.enter_context(patch.object(ps4_pkg, "compile_store", return_value=[]))
            stack.enter_context(patch.object(ps4_pkg, "output", return_value=0))
            for name, mock in mocks.items():
                stack.enter_context(patch.object(ps4_pkg, name, mock))
            yield mocks

    def test_default_still_uninstalls_before_installing(self):
        with self.run_main() as m:
            with self.assertRaises(SystemExit) as e:
                ps4_pkg.main()
        self.assertEqual(e.exception.code, 0)
        m["upload"].assert_called_once_with(self.ps4, self.pkg)
        m["install"].assert_called_once_with(self.ps4, 12800, "/data/example.pkg")
        self.assertEqual(m["ctl"].call_args_list, [
            call(self.ps4, self.elf, "kill", f"uninstall {TID}"),
            call(self.ps4, self.elf, f"uri psgm:play?id={TID}"),
        ])

    def test_first_install_skips_uninstall_and_launches(self):
        with self.run_main("--first-install") as m:
            with self.assertRaises(SystemExit) as e:
                ps4_pkg.main()
        self.assertEqual(e.exception.code, 0)
        m["upload_data"].assert_called_once()
        m["upload"].assert_called_once_with(self.ps4, self.pkg)
        m["install"].assert_called_once_with(self.ps4, 12800, "/data/example.pkg")
        m["ctl"].assert_called_once_with(self.ps4, self.elf, f"uri psgm:play?id={TID}")

    def test_no_kill_uninstalls_then_installs_and_launches(self):
        with self.run_main("--no-kill") as m:
            with self.assertRaises(SystemExit) as e:
                ps4_pkg.main()
        self.assertEqual(e.exception.code, 0)
        self.assertEqual(m["ctl"].call_args_list, [
            call(self.ps4, self.elf, f"uninstall {TID}"),
            call(self.ps4, self.elf, f"uri psgm:play?id={TID}"),
        ])
        self.assertEqual(m["install"].call_count, 1)

    def test_no_kill_no_install_sends_only_uri_launch(self):
        with self.run_main("--no-install", "--no-kill") as m:
            with self.assertRaises(SystemExit) as e:
                ps4_pkg.main()
        self.assertEqual(e.exception.code, 0)
        m["ctl"].assert_called_once_with(self.ps4, self.elf, f"uri psgm:play?id={TID}")
        m["install"].assert_not_called()

    def test_no_kill_install_failure_does_not_launch(self):
        with self.run_main("--no-kill", install_effect=SystemExit("install failed")) as m:
            with self.assertRaises(SystemExit):
                ps4_pkg.main()
        m["ctl"].assert_called_once_with(self.ps4, self.elf, f"uninstall {TID}")
        m["install"].assert_called_once()

    def test_failed_first_install_sends_no_kill(self):
        with self.run_main("--first-install", install_effect=SystemExit("install failed")) as m:
            with self.assertRaises(SystemExit):
                ps4_pkg.main()
        m["install"].assert_called_once()
        m["ctl"].assert_not_called()

    def test_first_install_conflicts_with_no_install(self):
        stderr = io.StringIO()
        with self.run_main("--first-install", "--no-install") as m, contextlib.redirect_stderr(stderr):
            with self.assertRaises(SystemExit) as e:
                ps4_pkg.main()
        self.assertEqual(e.exception.code, 2)
        self.assertIn("--first-install cannot be combined with --no-install", stderr.getvalue())
        m["install"].assert_not_called()
        m["ctl"].assert_not_called()


if __name__ == "__main__":
    unittest.main()
