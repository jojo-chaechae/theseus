"""PS4 runner tests, with no console or game data."""

import ftplib
import pathlib
import tempfile
import unittest
from unittest.mock import Mock, call

from ps4_data import upload_data


class UploadTest(unittest.TestCase):
    def test_upload_only_missing_or_resized_runtime_files(self):
        ps4, ftp = Mock(), Mock()
        ps4.ftp.side_effect = lambda op: op(ftp)
        ftp.cwd.side_effect = [None, None, ftplib.error_perm("550 missing"), None]
        ftp.size.side_effect = [1, 2, ftplib.error_perm("550 missing")]
        with tempfile.TemporaryDirectory() as work:
            for name in ("fonts.bin", "romfs.bin", "sysdata-1.bin", "guest.elf", "save.bin"):
                (pathlib.Path(work) / name).write_bytes(b"x")
            upload_data(ps4, pathlib.Path(work), "example.v1")
        self.assertEqual(ftp.cwd.call_args_list, [call("data"), call("theseus"), call("example.v1"), call("example.v1")])
        ftp.mkd.assert_called_once_with("example.v1")
        self.assertEqual([c.args[0] for c in ftp.storbinary.call_args_list], ["STOR romfs.bin", "STOR sysdata-1.bin"])

    def test_a_retry_resumes_what_this_call_sent(self):
        ftp, attempts = Mock(), []
        ftp.size.side_effect = [None, 3]

        def store(cmd, fh, blocksize, callback, rest):
            attempts.append((rest, fh.read()))
            if len(attempts) == 1:
                callback(b"abc")
                raise OSError("dropped")

        ftp.storbinary.side_effect = store
        ps4 = Mock()

        def run(op):
            try:
                return op(ftp)
            except OSError:
                return op(ftp)

        ps4.ftp.side_effect = run
        with tempfile.TemporaryDirectory() as work:
            (pathlib.Path(work) / "romfs.bin").write_bytes(b"abcdef")
            upload_data(ps4, pathlib.Path(work), "t")
        self.assertEqual(attempts, [(None, b"abcdef"), (3, b"def")])

    def test_standalone_package_needs_no_data_connection(self):
        ps4 = Mock()
        with tempfile.TemporaryDirectory() as work:
            upload_data(ps4, pathlib.Path(work), "example")
        ps4.ftp.assert_not_called()


if __name__ == "__main__":
    unittest.main()
