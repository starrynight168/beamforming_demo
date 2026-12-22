if __package__ in (None, ""):
    import sys as _project_sys
    from pathlib import Path as _project_Path

    _project_root = next(
        parent
        for parent in _project_Path(__file__).resolve().parents
        if (parent / "README.md").is_file()
    )
    _project_sys.path.insert(0, str(_project_root))

import hashlib
import tempfile
import unittest
from pathlib import Path

from shared_core.io_utils import sha256_file


class HashingTests(unittest.TestCase):
    def test_file_hash_streams_by_positive_integer_chunks(self):
        content = b"abcde"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.bin"
            path.write_bytes(content)
            self.assertEqual(
                sha256_file(path, chunk_size=2), hashlib.sha256(content).hexdigest()
            )
            for chunk_size in (0, -1, True, 1.5):
                with self.subTest(chunk_size=chunk_size), self.assertRaisesRegex(
                    ValueError, "positive integer"
                ):
                    sha256_file(path, chunk_size=chunk_size)


if __name__ == "__main__":
    unittest.main()
