"""Exercise row partitioning when some MPI ranks receive no rows."""
import importlib.util
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CPU = ROOT / 'build' / ('raycast_cpu.exe' if os.name == 'nt' else 'raycast_cpu')
MPIEXEC = shutil.which('mpiexec')


@unittest.skipUnless(CPU.exists() and MPIEXEC and importlib.util.find_spec('mpi4py'),
                     'build CPU and install mpi4py and an MPI runtime first')
class MPIPartitionTest(unittest.TestCase):
    def test_more_ranks_than_rows_matches_scalar_image(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            directory = Path(tmp)
            n = 24
            voxels = bytearray(n ** 3)
            for z in range(8, 16):
                for y in range(8, 16):
                    for x in range(8, 16):
                        voxels[(z * n + y) * n + x] = 200
            volume = directory / 'volume.vol'
            volume.write_bytes(b'RAYPVOL1' + struct.pack('<i', n) + voxels)
            cpu_image, mpi_image = directory / 'cpu.ppm', directory / 'mpi.ppm'
            common = ['--volume', str(volume), '--width', '11', '--height', '3',
                      '--samples', '64', '--warmup', '0', '--reps', '1']
            commands = [[str(CPU), *common, '--out', str(cpu_image)],
                        [MPIEXEC, '-n', '4', sys.executable, str(ROOT / 'kernels/mpi/volume_mpi.py'),
                         *common, '--out', str(mpi_image)]]
            for cmd in commands:
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
                self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(cpu_image.read_bytes(), mpi_image.read_bytes())


if __name__ == '__main__':
    unittest.main()
