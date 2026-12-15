import shutil
import subprocess
import unittest
from pathlib import Path
from unittest.mock import patch

from src.ocr_backend import read_image


SAMPLE = (Path(__file__).resolve().parents[1] / "samples/demo_notice.png").read_bytes()


class CloudOCRTests(unittest.TestCase):
    @patch("src.ocr_backend.subprocess.run")
    def test_sample_via_stdin(self, run):
        run.return_value.stdout = "가상 외래 안내문\n".encode()
        self.assertEqual(read_image(SAMPLE, cloud=True), "가상 외래 안내문")
        self.assertIn("kor+eng", run.call_args.args[0])
        self.assertTrue(run.call_args.kwargs["input"].startswith(b"\x89PNG"))

    @patch("src.ocr_backend.subprocess.run")
    def test_empty_timeout_and_unavailable(self, run):
        run.return_value.stdout = b" "
        with self.assertRaisesRegex(ValueError, "글자를 찾지"):
            read_image(SAMPLE, cloud=True)
        for error in (FileNotFoundError(), subprocess.TimeoutExpired("tesseract", 45)):
            run.side_effect = error
            with self.assertRaises(ValueError):
                read_image(SAMPLE, cloud=True)

    @unittest.skipUnless(shutil.which("tesseract"), "Requires Tesseract with Korean data")
    def test_real_korean_document(self):
        text = read_image(SAMPLE, cloud=True)
        self.assertIn("2주후외래방문", "".join(text.split()))
