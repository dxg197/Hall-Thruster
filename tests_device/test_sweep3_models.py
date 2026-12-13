"""Modelling fixes from the third review round (2026-12-13): field basis, CEX partners, affordable ionization."""
import unittest

import numpy as np

from hallcyl.constants import QE
from hallcyl.mesh import CylindricalMesh
from hallcyl.xenon import (IONIZATION_ENERGY_EV, XENON_MASS_KG, XenonParticles, XenonRates, charge_exchange,
                           gather_cell_vector, ionize, push_open)


class FieldBasis(unittest.TestCase):
    def test_axisymmetric_radial_field_is_gathered_exactly_and_conserves_angular_momentum(self):
        mesh = CylindricalMesh(3, 8, 8, .03, .05, .03); rng = np.random.default_rng(1); n = 4000
        E = np.zeros(mesh.shape+(3,)); E[..., 0] = 1e4; B = np.zeros_like(E)
        pos = np.c_[np.full(n, .04), rng.uniform(0, 2*np.pi, n), np.full(n, .015)]
        np.testing.assert_array_equal(gather_cell_vector(mesh, E, pos), np.broadcast_to([1e4, 0., 0.], (n, 3)))
        old = gather_cell_vector(mesh, E, pos, basis='cartesian_v7')
        self.assertGreater(np.abs(old[:, 1]).max(), .3e4)            # v0.7: up to sin(pi/8) of E_r sideways
        p = XenonParticles(pos, np.zeros((n, 3)), np.ones(n), np.ones(n, int))
        for _ in range(10):
            p, _, _ = push_open(p, mesh, E, B, 1e-9)
        self.assertEqual(float(np.abs(p.position_rtheta_z[:, 0]*p.velocity_rtheta_z_m_s[:, 1]).max()), 0.)

    def test_deposit_is_adjoint_to_gather(self):
        mesh = CylindricalMesh(3, 8, 4, .03, .05, .03); rng = np.random.default_rng(2); n = 500
        pos = np.c_[rng.uniform(.03, .05, n), rng.uniform(0, 2*np.pi, n), rng.uniform(0, .03, n)]
        p = XenonParticles(pos, rng.normal(0, 1e3, (n, 3)), rng.uniform(1e8, 1e9, n), np.ones(n, int))
        E = rng.normal(0, 1e3, mesh.shape+(3,))
        for basis in ('cylindrical', 'cartesian_v7'):
            J = p.moments(mesh, basis)['ion_current_A_m2']
            particle = float(np.sum(QE*p.weights_atoms*np.sum(p.velocity_rtheta_z_m_s*gather_cell_vector(mesh, E, pos, basis), 1)))
            self.assertAlmostEqual(float(np.sum(J*E*mesh.volumes_m3[..., None]))/particle, 1., places=12)


class ChargeExchangePartners(unittest.TestCase):
    def test_heavy_neutral_remainders_stay_available(self):
        # 512 ions, 8 neutrals each 64x heavier: reserving whole neutrals gave 16% of the analytic exchange.
        mesh = CylindricalMesh(2, 3, 3, .03, .05, .03); cell = mesh.centers_rtheta_z[0, 0, 0]
        ni, nn = 512, 8; w = 1e8; pos = np.tile(cell, (ni+nn, 1))
        vel = np.zeros((ni+nn, 3)); vel[:ni, 2] = 2e4
        weights = np.r_[np.full(ni, w), np.full(nn, 64*w)]; charge = np.r_[np.ones(ni, int), np.zeros(nn, int)]
        p = XenonParticles(pos, vel, weights, charge)
        from hallcyl.xenon import charge_exchange_cross_section
        sigma, _ = charge_exchange_cross_section(2e4, outside='endpoint')
        dt = .05/(nn*64*w/mesh.volumes_m3.ravel()[0]*float(sigma)*2e4)   # optical depth 0.05
        rng = np.random.default_rng(5); totals = []
        for _ in range(60):
            out, info = charge_exchange(p, mesh, dt, rng)
            totals.append(info['exchanged_atoms']); self.assertEqual(info['atom_residual'], 0.)
        expected = ni*w*(1-np.exp(-.05)); se = np.std(totals)/np.sqrt(len(totals))
        self.assertLess(abs(np.mean(totals)-expected), 4*se+.01*expected)


class AffordableIonization(unittest.TestCase):
    def test_low_density_cell_still_ionizes_at_the_expected_rate(self):
        # Budget 0.44 of one event: v8 rejected every event; capped events keep E[ionized] = W*P.
        mesh = CylindricalMesh(2, 3, 3, .03, .05, .03); cell = mesh.centers_rtheta_z[0, 0, 0]
        n = 64; W = 2e9; p = XenonParticles(np.tile(cell, (n, 1)), np.zeros((n, 3)), np.full(n, W), np.zeros(n, int))
        ne = np.full(mesh.shape, 1e15); te = np.full(mesh.shape, 8.)
        budget = np.full(mesh.shape, .44*W*QE*IONIZATION_ENERGY_EV); rng = np.random.default_rng(7)
        dt = 2e-3/(1e15*XenonRates().rate('ionization', te)[0, 0, 0])      # P = 2e-3: ~145 expected events
        prob = -np.expm1(-1e15*XenonRates().rate('ionization', te)[0, 0, 0]*dt)
        total = 0.
        for _ in range(500):
            out, ledger = ionize(p, mesh, ne, te, dt, rng, budget)
            total += ledger['ionized_atoms']; self.assertEqual(ledger['atom_residual'], 0.)
        expected = 500*n*W*prob
        self.assertGreater(ledger['budget_capped_neutrals'], 0)
        self.assertLess(abs(total/expected-1), .25)            # ~3 sigma at 145 events


if __name__ == '__main__':
    unittest.main()
