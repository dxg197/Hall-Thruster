import json
from pathlib import Path
import unittest
import numpy as np
from hallcyl.device import DeviceConfig, run_device
from hallcyl.mesh import CylindricalMesh

ROOT = Path(__file__).resolve().parents[1]


class SnapshotTests(unittest.TestCase):
    def test_snapshots_close_ion_continuity_per_cell(self):
        base = json.loads((ROOT/'configs_device/boundary_current_v7.json').read_text())
        cfg = DeviceConfig(**{**base, 'steps': 4, 'snapshot_every': 1}); cfg.validate()
        s = run_device(cfg)['snapshots']
        mesh = CylindricalMesh(cfg.nr, cfg.ntheta, cfg.nz, cfg.r_inner_m, cfg.r_outer_m, cfg.length_m)
        N = s['n_ion_m3']*mesh.volumes_m3
        self.assertEqual(len(N), 5)
        for t in range(1, 5):
            fr, ft, fz = s['ion_face_r_atoms'][t], s['ion_face_theta_atoms'][t], s['ion_face_z_atoms'][t]
            div = (fr[1:]-fr[:-1])+(ft-np.roll(ft, 1, axis=1))+(fz[:, :, 1:]-fz[:, :, :-1])
            np.testing.assert_allclose(N[t-1]-div+s['ionized_atoms_cells'][t], N[t], rtol=0, atol=1e-12*N[t].max())

    def test_snapshots_off_by_default(self):
        base = json.loads((ROOT/'configs_device/boundary_current_v7.json').read_text())
        cfg = DeviceConfig(**{**base, 'steps': 1}); cfg.validate()
        self.assertIsNone(run_device(cfg)['snapshots'])


if __name__ == '__main__':
    unittest.main()
