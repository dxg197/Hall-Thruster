import json
from pathlib import Path
import unittest
import numpy as np
from hallcyl.device import DeviceConfig, DeviceMagnetics, run_device
from hallcyl.material_magnetics import magnetic_face_positions

ROOT = Path(__file__).resolve().parents[1]


def config(**extra):
    base = json.loads((ROOT/'configs_device/boundary_current_v7.json').read_text())
    base.update(extra)
    cfg = DeviceConfig(**base); cfg.validate()
    return cfg


class ThetaSymmetricFieldTests(unittest.TestCase):
    def test_circulant_response_matches_direct_quadrature(self):
        graph = DeviceMagnetics(config()).current_graph
        self.assertIsNotNone(graph._orbits)
        branch = np.random.default_rng(3).standard_normal(len(graph.paths))
        mesh = DeviceMagnetics(config()).mesh
        for name, target in {'cells': mesh.centers_rtheta_z, **magnetic_face_positions(mesh)}.items():
            normal = None if name == 'cells' else {'r': 0, 'theta': 1, 'z': 2}[name]
            fast = graph._evaluate(branch, target, normal_component=normal, cache_response=True)
            slow = graph._evaluate(branch, target, normal_component=normal, cache_response=False)
            np.testing.assert_allclose(fast, slow, rtol=0, atol=1e-12*np.max(np.abs(slow)))

    def test_coupled_run_unchanged_to_roundoff(self):
        fast = run_device(config(steps=4))
        slow = run_device(config(steps=4, magnetic_theta_symmetric_response=False))
        for key in ('anode_current_A', 'electron_temperature_max_eV', 'magnetic_B_rms_T', 'thrust_step_N'):
            np.testing.assert_allclose(fast['history'][key], slow['history'][key], rtol=1e-9, atol=1e-15)
        np.testing.assert_allclose(fast['magnetic_rtheta_z_T'], slow['magnetic_rtheta_z_T'], rtol=0,
                                   atol=1e-10*np.max(np.abs(slow['magnetic_rtheta_z_T'])))


if __name__ == '__main__':
    unittest.main()
