import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("rayport_bench", ROOT / "analysis" / "bench.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


class BenchmarkSafetyTests(unittest.TestCase):
    @patch.object(bench.subprocess, "run")
    def test_gpu_health_accepts_fractional_temperature(self, run):
        run.return_value = SimpleNamespace(stdout="52.69, P0, 1410, 1785\n")
        self.assertEqual(bench.gpu_health(), {
            "temp_c": 52.69, "pstate": "P0", "clock": 1410, "clock_max": 1785,
        })

    @patch.object(bench.subprocess, "run")
    def test_gpu_health_does_not_invent_readings(self, run):
        run.return_value = SimpleNamespace(stdout="not available\n")
        self.assertEqual(bench.gpu_health(), {})

    def test_image_comparison_detects_a_one_level_difference(self):
        with tempfile.TemporaryDirectory() as directory:
            a, b = Path(directory) / "a.ppm", Path(directory) / "b.ppm"
            header = b"P6\n2 1\n255\n"
            a.write_bytes(header + bytes([0, 1, 2, 3, 4, 5]))
            b.write_bytes(header + bytes([0, 1, 2, 3, 4, 6]))
            psnr, max_diff = bench.psnr(str(a), str(b))
            self.assertEqual(max_diff, 1)
            self.assertGreater(psnr, 50)


if __name__ == "__main__":
    unittest.main()
