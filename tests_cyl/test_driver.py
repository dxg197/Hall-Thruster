import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from hallcyl import CylPICConfig, run_pic, write_results
from hallcyl.simulation import initial_particles, imposed_magnetic_field
from hallcyl.coupling import deposit_charge
from hallcyl.constants import QE


class CylindricalDriverTests(unittest.TestCase):
    def test_uniform_density_requires_radius_dependent_weight(self):
        cfg = CylPICConfig(nr=4, ntheta=12, nz=6, theta_displacement_rad=0,
                           axial_displacement_fraction=0, steps=1, particle_shape='cic')
        pos, vel, weights = initial_particles(cfg)
        rho = deposit_charge(cfg.mesh, pos, -QE*weights)
        np.testing.assert_allclose(rho, -QE*cfg.number_density_m3, rtol=3e-14)
        self.assertGreater(np.ptp(weights), 0)
        self.assertAlmostEqual(np.sum(weights)/(cfg.number_density_m3*cfg.mesh.volume_m3), 1, places=14)

    def test_native_3d_self_consistent_loop_and_saved_units(self):
        cfg = CylPICConfig(nr=4, ntheta=12, nz=6, steps=64, output_every=1)
        result = run_pic(cfg)
        self.assertEqual(result.positions_rtheta_z.shape, (288, 3))
        self.assertFalse(result.metadata['axisymmetric'])
        self.assertFalse(result.metadata['hall_thruster_discharge'])
        self.assertLess(result.metadata['max_charge_deposition_relative_error'], 1e-13)
        self.assertLess(result.metadata['max_relative_gauss_residual'], 1e-10)
        self.assertLess(result.metadata['max_abs_relative_energy_change'], 0.005)
        self.assertGreater(np.ptp(result.history['rho_mode_mk_C_m3']), 0)
        for axis in ['r', 'theta', 'z']:
            self.assertGreater(np.max(result.history[f'electric_{axis}_rms_V_m']), 0)
        with tempfile.TemporaryDirectory() as temp:
            folder = write_results(result, temp)
            meta = json.loads((folder/'metadata.json').read_text())
            self.assertEqual(meta['position_components_units'], ['r_m','theta_rad','z_m'])
            self.assertFalse(meta['v_theta_is_angular_velocity'])
            with np.load(folder/'result.npz') as data:
                np.testing.assert_allclose(data['positions_rtheta_z'], result.positions_rtheta_z)

    def test_magnetic_reference_has_cylindrical_divergence_free_radial_map(self):
        cfg = CylPICConfig(magnetic_model='radial_inverse_r', magnetic_reference_T=1e-6)
        pos = np.array([[.041,0,0],[.045,1,0],[.049,2,0]])
        b = imposed_magnetic_field(cfg, pos)
        np.testing.assert_allclose(pos[:,0]*b[:,0], .045e-6, rtol=1e-15)
        np.testing.assert_array_equal(b[:,1:], 0)

    def test_invalid_axis_mode_and_resolution_are_rejected(self):
        for cfg in [CylPICConfig(r_inner_m=0), CylPICConfig(ntheta=4,azimuthal_mode=2),
                    CylPICConfig(dt_omega_pe=1), CylPICConfig(magnetic_model='uniform_axial',magnetic_reference_T=1),
                    CylPICConfig(magnetic_model='constant_radial'),
                    CylPICConfig(positive_background='automatic')]:
            with self.assertRaises(ValueError):
                cfg.validate()


if __name__ == '__main__':
    unittest.main()
