"""Integration check for the independently implemented OpenACC host renderer."""
import json
import os
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXT = '.exe' if os.name == 'nt' else ''
CPU = ROOT / 'build' / ('raycast_cpu' + EXT)
OPENACC = ROOT / 'build' / ('raycast_openacc' + EXT)


@unittest.skipUnless(CPU.exists() and OPENACC.exists(), 'build CPU and OpenACC first')
class OpenACCIntegrationTest(unittest.TestCase):
    def test_sparse_volume_matches_reference_with_odd_image_dimensions(self):
        env = os.environ.copy()
        env['ACC_DEVICE_TYPE'] = 'host'
        runtime = os.environ.get('RAYPORT_OPENACC_RUNTIME_DIR', r'C:\msys64\ucrt64\bin')
        if os.name == 'nt':
            if not Path(runtime).is_dir():
                self.skipTest('set RAYPORT_OPENACC_RUNTIME_DIR to the GCC runtime directory')
            env['PATH'] = runtime + os.pathsep + env.get('PATH', '')
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            directory = Path(directory)
            n = 24
            voxels = bytearray(n ** 3)
            for z in range(8, 13):
                for y in range(9, 14):
                    for x in range(10, 15):
                        voxels[(z * n + y) * n + x] = 200
            volume = directory / 'sparse.vol'
            volume.write_bytes(b'RAYPVOL1' + struct.pack('<i', n) + voxels)
            results = {}
            for executable, backend, mode in [(CPU, 'cpu', 'dense'),
                                               (OPENACC, 'openacc', 'dense'),
                                               (OPENACC, 'openacc', 'brick')]:
                image = directory / (backend + '_' + mode + '.ppm')
                cmd = [str(executable), '--volume', str(volume), '--out', str(image),
                       '--width', '17', '--height', '13', '--samples', '64',
                       '--ess', mode, '--brick-dilate', '1', '--warmup', '0', '--reps', '1']
                proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=30)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                record = json.loads(next(line for line in proc.stdout.splitlines() if line.startswith('{')))
                results[(backend, mode)] = (image.read_bytes(), record)
            cpu_image, cpu = results[('cpu', 'dense')]
            acc_image, acc = results[('openacc', 'dense')]
            brick_image, brick = results[('openacc', 'brick')]
            self.assertEqual(acc['device_kind'], 'host')
            self.assertEqual(acc_image, cpu_image)
            self.assertEqual(brick_image, acc_image)
            self.assertEqual(acc['lookups'], cpu['lookups'])
            self.assertLess(brick['lookups'], acc['lookups'])


if __name__ == '__main__':
    unittest.main()
