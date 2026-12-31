import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

with patch("logging.basicConfig"):
    import bricklayers


def open_cp1251(path, mode, **kwargs):
    # Simulate the Windows default encoding in the bug report.
    kwargs.setdefault("encoding", "cp1251")
    return open(path, mode, **kwargs)


class ProcessGcodeTest(unittest.TestCase):
    def test_preserves_slicer_comments_across_encodings(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "part.gcode"
            for encoding in ("utf-8", "cp1251"):
                with self.subTest(encoding=encoding):
                    comment = "; Изделие".encode(encoding)
                    path.write_bytes(comment + b"\nG1 Z0.2\n;TYPE:Perimeter\nG1 X1 Y2 E1\n")

                    with patch.object(bricklayers, "open", open_cp1251, create=True):
                        bricklayers.process_gcode(path, 0.2, 1)

                    lines = path.read_bytes().splitlines()
                    self.assertEqual(lines[0], comment)
                    self.assertIn(b"G1 Z0.300 ; Shifted Z for block #1", lines)
