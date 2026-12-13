import unittest
import numpy as np

from hallcyl.constants import QE
from hallcyl.mesh import CylindricalMesh
from hallcyl.particles import XENON_MASS_KG
from hallcyl.xenon import (XenonParticles, XenonRates, IONIZATION_ENERGY_EV,
    push_open, ionize, exchange_pair, charge_exchange, charge_exchange_cross_section,
    elastic_scatter_pair, cell_indices)


class AlwaysPropose:
    def random(self,n=None):return 0. if n is None else np.zeros(n)
    def permutation(self,x):return np.asarray(x)
    def choice(self,x,p=None):return np.asarray(x)[0]


class XenonTests(unittest.TestCase):
    def setUp(self):
        self.mesh=CylindricalMesh(3,8,4,.02,.08,.06)
        self.zero=np.zeros(self.mesh.shape+(3,))

    def particle(self,pos,vel,charge=1,weight=10.):
        return XenonParticles(np.array(pos,ndmin=2),np.array(vel,ndmin=2),np.atleast_1d(weight),np.atleast_1d(charge))

    def test_weighted_moments_and_empty(self):
        p=self.particle([.04,.3,.025],[20.,30.,400.],weight=2e9)
        m=p.moments(self.mesh)
        self.assertAlmostEqual(np.sum(m['n_ion_m3']*self.mesh.volumes_m3)/2e9,1.)
        self.assertEqual(np.sum(m['n_neutral_m3']),0.)
        self.assertAlmostEqual(np.sum(m['kinetic_energy_J_cells'])/p.kinetic_energy_J,1.)
        empty=XenonParticles.empty();self.assertEqual(empty.atoms,0.)
        out,ev,s=push_open(empty,self.mesh,self.zero,self.zero,1e-8)
        self.assertEqual(len(out),0);self.assertEqual(len(ev),0)
        self.assertEqual(s['max_continuity_residual_C'],0.)

    def test_axial_acceleration_matches_constant_field(self):
        p=self.particle([.04,.3,.025],[0.,0.,400.],weight=2e9)
        E=self.zero.copy();E[...,2]=3000.;dt=1e-8
        out,ev,s=push_open(p,self.mesh,E,self.zero,dt)
        a=QE*3000/XENON_MASS_KG
        self.assertAlmostEqual(out.position_rtheta_z[0,2],.025+400*dt+.5*a*dt*dt,places=15)
        self.assertAlmostEqual(out.velocity_rtheta_z_m_s[0,2],400+a*dt,places=10)
        self.assertEqual(len(ev),0)
        self.assertLess(abs(s['kinetic_balance_residual_J']),1e-25)

    def test_force_is_integrated_only_until_exhaust_hit(self):
        p=self.particle([.04,.3,.0599],[0.,0.,0.],weight=2e9)
        E=self.zero.copy();E[...,2]=3e6;dt=1e-8
        out,ev,s=push_open(p,self.mesh,E,self.zero,dt)
        a=QE*3e6/XENON_MASS_KG
        self.assertEqual(len(out),0);self.assertEqual(ev.boundary_code[0],3)
        self.assertAlmostEqual(ev.time_s[0]/np.sqrt(2*.0001/a),1.,places=11)
        self.assertAlmostEqual(ev.kinetic_energy_J[0]/(2e9*QE*3e6*.0001),1.,places=10)
        self.assertLess(s['max_continuity_residual_C'],1e-24)
        self.assertAlmostEqual(np.sum(s['charge_transfer_z_C'][:,:,-1])/(2e9*QE),1.)

    def test_all_four_open_boundaries_and_no_wrapping(self):
        positions=[[.02001,.3,.02],[.07999,.3,.02],[.04,.3,.00001],[.04,.3,.05999]]
        velocity=[[-1000,0,0],[1000,0,0],[0,0,-1000],[0,0,1000]]
        p=XenonParticles(positions,velocity,np.full(4,10.),np.ones(4))
        out,ev,s=push_open(p,self.mesh,self.zero,self.zero,1e-7)
        self.assertEqual(len(out),0)
        np.testing.assert_array_equal(ev.boundary_code,[0,1,2,3])
        np.testing.assert_allclose(ev.incidence_cosine,1.)
        self.assertLess(s['max_continuity_residual_C'],1e-30)

    def test_exact_surface_start_is_absorbed_only_when_leaving(self):
        positions=[[.02,.3,.02],[.08,.3,.02],[.04,.3,0.],[.04,.3,.06],
                   [.02,.3,.03],[.04,.3,0.]]
        velocity=[[-1000,0,0],[1000,0,0],[0,0,-1000],[0,0,1000],
                  [1000,0,0],[0,0,1000]]
        p=XenonParticles(positions,velocity,np.full(6,10.),np.ones(6))
        out,ev,s=push_open(p,self.mesh,self.zero,self.zero,1e-7)
        self.assertEqual(len(out),2)
        np.testing.assert_array_equal(ev.boundary_code,[0,1,2,3])
        np.testing.assert_array_equal(ev.time_s,0.)
        self.assertGreater(out.position_rtheta_z[0,0],.02)
        self.assertGreater(out.position_rtheta_z[1,2],0.)
        self.assertLess(s['max_continuity_residual_C'],1e-30)

    def test_native_circumference_crossing_preserves_current_and_energy(self):
        p=self.particle([.05,2*np.pi-.001,.03],[0,1000,0],weight=1e9)
        out,ev,s=push_open(p,self.mesh,self.zero,self.zero,1e-7)
        self.assertLess(out.position_rtheta_z[0,1],.1)
        self.assertGreater(np.sum(s['charge_transfer_theta_C'][:,-1,:]),0)
        self.assertLess(s['max_continuity_residual_C'],1e-24)
        self.assertAlmostEqual(out.kinetic_energy_J/p.kinetic_energy_J,1.,places=14)
        self.assertAlmostEqual(out.position_rtheta_z[0,0]*out.velocity_rtheta_z_m_s[0,1],.05*1000,places=11)

    def test_random_trajectories_local_charge_continuity(self):
        rng=np.random.default_rng(41);n=500
        pos=np.column_stack((rng.uniform(.02,.08,n),rng.uniform(0,2*np.pi,n),rng.uniform(0,.06,n)))
        vel=rng.normal(0,3000,(n,3));w=rng.uniform(1e8,1e9,n)
        p=XenonParticles(pos,vel,w,rng.integers(0,2,n))
        out,ev,s=push_open(p,self.mesh,self.zero,self.zero,5e-7,max_cell_crossing=1.)
        self.assertLess(s['max_continuity_residual_C'],2e-24)
        self.assertLess(abs(s['particle_number_residual'])/p.atoms,2e-15)
        self.assertLess(abs(s['kinetic_balance_residual_J'])/p.kinetic_energy_J,2e-15)

    def test_timestep_transit_guard(self):
        p=self.particle([.04,.3,.02],[0.,0.,1e6])
        with self.assertRaisesRegex(ValueError,'transit'):
            push_open(p,self.mesh,self.zero,self.zero,1e-6)

    def test_rates_use_mean_energy_and_fail_extrapolation(self):
        r=XenonRates()
        self.assertAlmostEqual(r.rate('ionization',10.09/1.5)/1.8e-14,1.)
        self.assertAlmostEqual(r.rate('elastic',10/1.5)/5.751634667357914e-13,1.)
        self.assertEqual(r.rate('ionization',0.),0.)
        self.assertEqual(r.rate('excitation',0.),0.)
        with self.assertRaisesRegex(ValueError,'extrapolation'):
            r.evaluate(101.)
        self.assertEqual(r.metadata['source_commit'],'417dba4b3b033c8386cd190d8760b203dfaa8a49')

    def test_ionization_affordable_energy_and_charge(self):
        p=XenonParticles([[.04,.3,.025],[.04,.3,.025]],[[10,20,30],[30,40,50]],[1e9,1e9],[0,0])
        ne=np.full(self.mesh.shape,1e18);te=np.full(self.mesh.shape,20.)
        energy=np.zeros(self.mesh.shape);ind=cell_indices(self.mesh,p.position_rtheta_z)[0]
        energy.ravel()[ind]=1.1e9*QE*IONIZATION_ENERGY_EV
        out,ledger=ionize(p,self.mesh,ne,te,1e-7,AlwaysPropose(),energy)
        self.assertEqual(ledger['accepted_macro_events'],1)
        self.assertEqual(ledger['energy_rejected_macro_events'],1)
        self.assertEqual(ledger['ionized_atoms'],1e9)
        self.assertLess(abs(ledger['net_created_charge_C']),1e-24)
        self.assertEqual(out.kinetic_energy_J,p.kinetic_energy_J)
        self.assertAlmostEqual(np.sum(ledger['electron_energy_loss_J_cells'])/(out.ionization_energy_J-p.ionization_energy_J),1.)

    def test_zero_density_has_no_ionization(self):
        p=self.particle([.04,.3,.025],[10.,20.,30.],charge=0)
        out,ledger=ionize(p,self.mesh,np.zeros(self.mesh.shape),np.full(self.mesh.shape,20.),1e-7,
                          np.random.default_rng(0),np.ones(self.mesh.shape))
        self.assertEqual(ledger['ionized_atoms'],0.)
        self.assertEqual(out.charge_C,0.)

    def test_partial_weight_ionization_conserves_atoms_momentum_and_energy(self):
        p=self.particle([.04,.3,.025],[100.,20.,400.],charge=0,weight=2e9)
        ne=np.full(self.mesh.shape,1e17);te=np.full(self.mesh.shape,20.)
        out,ledger=ionize(p,self.mesh,ne,te,1e-7,AlwaysPropose(),np.ones(self.mesh.shape),
                          target_ion_weight_atoms=2e8)
        self.assertEqual(len(out),2)
        self.assertEqual(ledger['accepted_macro_events'],1)
        self.assertEqual(ledger['partial_weight_macro_events'],1)
        self.assertEqual(ledger['ionized_atoms'],2e8)
        self.assertEqual(out.weights_atoms[0],1.8e9)
        self.assertEqual(out.weights_atoms[1],2e8)
        self.assertEqual(ledger['atom_residual'],0.)
        self.assertAlmostEqual(out.kinetic_energy_J/p.kinetic_energy_J,1.,places=14)
        np.testing.assert_allclose(out.momentum_reference_basis_kg_m_s,p.momentum_reference_basis_kg_m_s,rtol=2e-15)
        np.testing.assert_array_equal(out.position_rtheta_z,np.repeat(p.position_rtheta_z,2,axis=0))
        self.assertAlmostEqual(ledger['max_event_probability']/ledger['max_physical_probability'],10.)
        self.assertAlmostEqual(np.sum(ledger['electron_energy_loss_J_cells'])/out.ionization_energy_J,1.)
        self.assertLess(abs(ledger['net_created_charge_C']),1e-25)

    def test_partial_weight_ionization_cell_targets_and_full_weight_limit(self):
        p=XenonParticles([[.04,.3,.005],[.04,.3,.055]],[[0,0,300.],[0,0,300.]],[2e9,2e9],[0,0])
        ne=np.full(self.mesh.shape,1e17);te=np.full(self.mesh.shape,20.)
        target=np.full(self.mesh.shape,3e9)
        cells=cell_indices(self.mesh,p.position_rtheta_z)
        target.ravel()[cells[0]]=3e8
        out,ledger=ionize(p,self.mesh,ne,te,1e-7,AlwaysPropose(),np.ones(self.mesh.shape),
                          target_ion_weight_atoms=target)
        self.assertEqual(ledger['target_ion_weight_policy'],'cell_target')
        self.assertEqual(ledger['partial_weight_macro_events'],1)
        self.assertEqual(ledger['accepted_macro_events'],2)
        self.assertEqual(ledger['ionized_atoms'],2.3e9)
        self.assertEqual(len(out),3)
        self.assertEqual(out.atoms,p.atoms)
        np.testing.assert_allclose(out.moments(self.mesh)['ion_atoms_cells'].ravel()[cells],[3e8,2e9])

    def test_partial_weight_ionization_expected_physical_count(self):
        # Many independent original neutral representatives. The selected rate
        # and dt give a physical 1% probability, hence a scaled 10% event chance.
        n=5000;w_neutral=100.;w_event=10.;physical_probability=.01
        p=XenonParticles(np.tile([.04,.3,.025],(n,1)),np.tile([0,0,300.],(n,1)),
                         np.full(n,w_neutral),np.zeros(n))
        rates=XenonRates();ne=np.full(self.mesh.shape,1e17);te=np.full(self.mesh.shape,20.)
        dt=-np.log1p(-physical_probability)/(1e17*rates.rate('ionization',20.))
        out,ledger=ionize(p,self.mesh,ne,te,dt,np.random.default_rng(3201),
                          np.ones(self.mesh.shape),rates=rates,target_ion_weight_atoms=w_event)
        expected=n*w_neutral*physical_probability
        event_probability=physical_probability*w_neutral/w_event
        deviation=np.sqrt(n*w_event**2*event_probability*(1-event_probability))
        self.assertLess(abs(ledger['ionized_atoms']-expected),5*deviation)
        self.assertGreater(ledger['accepted_macro_events'],0)
        np.testing.assert_array_equal(out.weights_atoms[out.charge_state==1],w_event)
        self.assertEqual(out.atoms,p.atoms)
        self.assertEqual(ledger['energy_rejected_macro_events'],0)

    def test_partial_weight_ionization_caps_unaffordable_events_and_rejects_large_probability(self):
        # An event costing more than the cell budget is shrunk to the budget (v8 rejected it outright).
        p=self.particle([.04,.3,.025],[100.,20.,400.],charge=0,weight=2e9)
        ne=np.full(self.mesh.shape,1e17);te=np.full(self.mesh.shape,20.)
        target=2e8;budget=np.zeros(self.mesh.shape)
        budget.ravel()[cell_indices(self.mesh,p.position_rtheta_z)[0]]=.9*target*QE*IONIZATION_ENERGY_EV
        dt=-np.log1p(-.001)/(1e17*XenonRates().rate('ionization',20.))
        out,ledger=ionize(p,self.mesh,ne,te,dt,AlwaysPropose(),budget,target_ion_weight_atoms=target)
        self.assertEqual(ledger['energy_rejected_macro_events'],0);self.assertEqual(ledger['budget_capped_neutrals'],1)
        self.assertEqual(len(out),2);self.assertAlmostEqual(ledger['ionized_atoms']/(.9*target),1.,places=12)
        self.assertEqual(out.atoms,p.atoms)
        self.assertLessEqual(float(ledger['electron_energy_loss_J_cells'].sum()),float(budget.sum()))
        out,ledger=ionize(p,self.mesh,ne,te,dt,AlwaysPropose(),np.zeros(self.mesh.shape),target_ion_weight_atoms=target)
        self.assertEqual(ledger['ionized_atoms'],0.)                 # no energy: nothing ionizes
        dt=-np.log1p(-.01)/(1e17*XenonRates().rate('ionization',20.))
        with self.assertRaisesRegex(ValueError,'scaled for target'):
            ionize(p,self.mesh,ne,te,dt,AlwaysPropose(),np.ones(self.mesh.shape),
                   target_ion_weight_atoms=target,max_probability=.05)

    def test_charge_exchange_unequal_weights_conserves_every_heavy_budget(self):
        p=XenonParticles([[.04,.30,.025],[.04,.31,.025]],[[10.,30.,2e4],[200.,-50.,300.]],[1e9,3e9],[1,0])
        out,number=exchange_pair(p,0,1)
        self.assertEqual(number,1e9);self.assertEqual(len(out),3)
        self.assertEqual(out.atoms,p.atoms);self.assertEqual(out.charge_C,p.charge_C)
        self.assertAlmostEqual(out.kinetic_energy_J/p.kinetic_energy_J,1.)
        np.testing.assert_allclose(out.momentum_reference_basis_kg_m_s,p.momentum_reference_basis_kg_m_s,rtol=3e-15,atol=1e-30)
        self.assertEqual(out.ionization_energy_J,p.ionization_energy_J)

    def test_charge_exchange_cross_section_units_range_and_zero_speed(self):
        speed=np.sqrt(2*100*QE/XENON_MASS_KG)
        sigma,out=charge_exchange_cross_section(speed)
        self.assertAlmostEqual(float(sigma)/6.01e-19,1.)
        self.assertFalse(out)
        self.assertEqual(float(charge_exchange_cross_section(0.)[0]),0.)
        with self.assertRaisesRegex(ValueError,'LAB energy'):
            charge_exchange_cross_section(100.)
        _,outside=charge_exchange_cross_section(100.,outside='endpoint');self.assertTrue(outside)

    def test_charge_exchange_wrapper_and_probability_guard(self):
        p=XenonParticles([[.04,.30,.025],[.04,.31,.025]],
                        [[0.,0.,12000.],[0.,0.,300.]],[1e9,3e9],[1,0])
        out,ledger=charge_exchange(p,self.mesh,1e-7,AlwaysPropose(),outside='error')
        self.assertEqual(ledger['macro_events'],1)
        self.assertEqual(ledger['exchanged_atoms'],1e9)
        self.assertEqual(ledger['range_extension_queries'],0)
        self.assertEqual(ledger['atom_residual'],0.)
        self.assertEqual(ledger['charge_residual_C'],0.)
        self.assertAlmostEqual(out.kinetic_energy_J/p.kinetic_energy_J,1.)
        with self.assertRaisesRegex(ValueError,'probability'):
            charge_exchange(p,self.mesh,10.,AlwaysPropose(),outside='error')

    def test_elastic_scattering_preserves_native_physical_momentum(self):
        p=XenonParticles([[.04,.3,.025],[.04,.31,.025]],[[10.,30.,2e4],[200.,-50.,300.]],[1e9,1e9],[1,0])
        out=elastic_scatter_pair(p,0,1,[1.,0.,0.])
        self.assertAlmostEqual(out.kinetic_energy_J/p.kinetic_energy_J,1.,places=14)
        np.testing.assert_allclose(out.momentum_reference_basis_kg_m_s,p.momentum_reference_basis_kg_m_s,rtol=3e-14,atol=1e-30)


if __name__=='__main__':unittest.main()
