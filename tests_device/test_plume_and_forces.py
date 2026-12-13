import json
from pathlib import Path
import unittest
import numpy as np
from hallcyl.plume import plume_diagnostics, cartesian_velocity
from hallcyl.particles import XENON_MASS_KG
from hallcyl.constants import QE
from hallcyl.device import DeviceConfig, run_device

ROOT = Path(__file__).resolve().parents[1]


class PlumeTests(unittest.TestCase):
    def test_conical_beam_angles_current_and_efficiency(self):
        rng = np.random.default_rng(1); n = 4000; half = np.radians(20.)
        theta = rng.uniform(0, 2*np.pi, n); polar = rng.uniform(0, half, n); azimuth = rng.uniform(0, 2*np.pi, n)
        speed = 17000.
        cart = speed*np.stack([np.sin(polar)*np.cos(azimuth), np.sin(polar)*np.sin(azimuth), np.cos(polar)], -1)
        c, s = np.cos(theta), np.sin(theta)       # Cartesian -> native at each particle's angle
        native = np.stack([cart[:, 0]*c+cart[:, 1]*s, -cart[:, 0]*s+cart[:, 1]*c, cart[:, 2]], -1)
        np.testing.assert_allclose(cartesian_velocity(theta, native), cart, atol=1e-9)
        pos = np.stack([np.full(n, .04), theta, np.full(n, .03)], -1)
        w = np.full(n, 1e9); dt = 1e-6
        d = plume_diagnostics(w, pos, native, dt, anode_mass_flow_kg_s=2*XENON_MASS_KG*w.sum()/dt, exit_potential_V=0.)
        self.assertAlmostEqual(d['beam_current_A'], QE*w.sum()/dt, places=12)
        self.assertAlmostEqual(d['mass_utilization'], .5, places=12)
        self.assertAlmostEqual(d['divergence_half_angle_95_deg'], 19., delta=.5)   # uniform polar: 95% of 20 deg
        self.assertAlmostEqual(d['divergence_efficiency'], np.mean(np.cos(polar))**2, places=12)
        self.assertAlmostEqual(d['mean_ion_energy_eV'], .5*XENON_MASS_KG*speed**2/QE, places=6)
        self.assertAlmostEqual(d['axial_momentum_flux_if_exit_potential_fully_converted_N'], d['ion_axial_momentum_flux_N'], places=15)

    def test_empty_window(self):
        d = plume_diagnostics(np.zeros(0), np.zeros((0, 3)), np.zeros((0, 3)), 1e-9)
        self.assertEqual(d['exhausted_ion_macroparticles'], 0)


class ForceBalanceTests(unittest.TestCase):
    def test_reaction_forces_reproduce_momentum_thrust(self):
        cfg = DeviceConfig(**json.loads((ROOT/'configs_device/boundary_current_v7.json').read_text())); cfg.validate()
        md = run_device(cfg)['metadata']; t = md['thrust']; f = t['force_balance']
        self.assertGreater(t['second_half_mean_thrust_N'], 0)
        # Independent routes: gas momentum balance vs reactions on the magnetic circuit, anode and walls.
        self.assertLess(abs(t['second_half_mean_thrust_N']-f['device_force_from_reactions_N']), .02*t['second_half_mean_thrust_N'])
        self.assertLess(abs(f['heavy_ledger_residual_N']), .01*abs(f['heavy_momentum_thrust_N']))
        self.assertLess(abs(f['electron_momentum_balance_residual_z_N']), .02*abs(f['force_JexB_z_N']))
        self.assertIn('beam_current_A', md['plume'])


if __name__ == '__main__':
    unittest.main()
