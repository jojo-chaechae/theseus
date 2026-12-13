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

    def test_standalone_package_needs_no_data_connection(self):
        ps4 = Mock()
        with tempfile.TemporaryDirectory() as work:
            upload_data(ps4, pathlib.Path(work), "example")
        ps4.ftp.assert_not_called()


if __name__ == "__main__":
    unittest.main()
