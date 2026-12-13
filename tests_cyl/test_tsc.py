"""Independent identities and smoothness checks for native quadratic shapes."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from hallcyl.constants import QE
from hallcyl.mesh import CylindricalMesh
from hallcyl.fields import CylindricalPoisson
from hallcyl.coupling import deposit_charge, gather_scalar, gather_potential_gradient
from hallcyl.simulation import CylPICConfig, initial_particles, load_config


class NativeQuadraticShapeTests(unittest.TestCase):
    def setUp(self):
        self.mesh=CylindricalMesh(7,10,6,.02,.04,.03)
        self.rng=np.random.default_rng(6301)

    def positions(self, count):
        m=self.mesh
        return np.column_stack((self.rng.uniform(m.r_inner_m,m.r_outer_m,count),
                                self.rng.uniform(-2*np.pi,4*np.pi,count),
                                self.rng.uniform(-m.length_m,2*m.length_m,count)))

    def test_tsc_charge_partition_wrap_and_boundary_aggregation(self):
        m=self.mesh;p=self.positions(500)
        p[:2]=[[m.r_inner_m,0,0],[m.r_outer_m,2*np.pi,m.length_m]]
        q=-self.rng.uniform(.5,2,len(p))*1e-13
        rho=deposit_charge(m,p,q,particle_shape='tsc')
        self.assertAlmostEqual(m.integrate(rho)/q.sum(),1.,places=14)
        shifted=p+np.array([0.,6*np.pi,-4*m.length_m])
        np.testing.assert_allclose(deposit_charge(m,shifted,q,particle_shape='tsc'),rho,
                                   atol=5e-14*np.max(np.abs(rho)))
        boundary=deposit_charge(m,p[:2],[1.,2.],particle_shape='tsc')*m.volumes_m3
        self.assertAlmostEqual(boundary[0].sum(),1.,places=14)
        self.assertAlmostEqual(boundary[-1].sum(),2.,places=14)
        np.testing.assert_array_equal(boundary[1:-1],0.)
        np.testing.assert_allclose(gather_scalar(m,np.ones(m.shape),p,particle_shape='tsc'),1.,atol=1e-15)

    def test_tsc_volume_weighted_adjoint_with_unequal_particle_weights(self):
        m=self.mesh;p=self.positions(500)
        q=self.rng.normal(size=len(p))*1e-13;phi=self.rng.normal(size=m.shape)
        grid=m.integrate(deposit_charge(m,p,q,particle_shape='tsc')*phi)
        particle=np.dot(q,gather_scalar(m,phi,p,particle_shape='tsc'))
        self.assertAlmostEqual(grid/particle,1.,places=13)

    def test_tsc_gradient_continuous_at_centers_support_knots_and_periodic_seams(self):
        m=self.mesh;phi=self.rng.normal(size=m.shape)
        center=m.centers.reshape(-1,3)
        branch=center+np.array([.5*m.dr_m,.5*m.dtheta_rad,.5*m.dz_m])
        branch=branch[branch[:,0]<m.r_outer_m-.1*m.dr_m]
        points=np.concatenate((center,branch),axis=0)
        baseline=gather_potential_gradient(m,phi,points,particle_shape='tsc')
        scale=max(np.max(np.abs(baseline)),1.)
        for axis,spacing in enumerate((m.dr_m,m.dtheta_rad,m.dz_m)):
            delta=np.zeros_like(points);delta[:,axis]=1e-8*spacing
            plus=gather_potential_gradient(m,phi,points+delta,particle_shape='tsc')
            minus=gather_potential_gradient(m,phi,points-delta,particle_shape='tsc')
            self.assertLess(np.max(np.abs(plus-minus))/scale,2e-7)
        boundary=np.array([[m.r_inner_m,.4,.01],[m.r_outer_m,.4,.01]])
        gradient=gather_potential_gradient(m,phi,boundary,particle_shape='tsc')
        np.testing.assert_allclose(gradient[:,0],0.,atol=3e-12)

    def test_tsc_force_matches_total_field_energy_virtual_work_near_walls_and_knots(self):
        m=self.mesh;p=self.positions(120)
        p[:12]=m.centers.reshape(-1,3)[::30][:12]
        p[12:16,0]=m.r_inner_m+.05*m.dr_m
        p[16:20,0]=m.r_outer_m-.05*m.dr_m
        q=-self.rng.uniform(.5,2,len(p))*1e-13
        solver=CylindricalPoisson(m);background=-q.sum()/m.volume_m3
        def solve(position):
            return solver.solve(deposit_charge(m,position,q,particle_shape='tsc')+background)
        solution=solve(p)
        grad=gather_potential_gradient(m,solution.potential_V,p,particle_shape='tsc')
        h=1e-5*min(m.dr_m,m.r_inner_m*m.dtheta_rad,m.dz_m)
        for axis in range(3):
            direction=np.sign(grad[:,axis]);delta=np.zeros_like(p)
            delta[:,axis]=h*direction
            if axis==1:delta[:,axis]/=p[:,0]
            measured=(solve(p+delta).field_energy_J-solve(p-delta).field_energy_J)/(2*h)
            expected=np.sum(q*grad[:,axis]*direction)
            np.testing.assert_allclose(measured,expected,rtol=2e-7)

    def test_tsc_keeps_exact_inventory_and_declares_changed_boundary_load(self):
        cfg=CylPICConfig(nr=7,ntheta=10,nz=6,theta_displacement_rad=0.,
                         axial_displacement_fraction=0.,particle_shape='tsc')
        p,_,w=initial_particles(cfg);m=cfg.mesh
        np.testing.assert_array_equal(w,cfg.number_density_m3*m.volumes_m3.ravel())
        rho=deposit_charge(m,p,-QE*w,particle_shape='tsc')
        self.assertAlmostEqual(m.integrate(rho)/(-QE*cfg.number_density_m3*m.volume_m3),1.,places=14)
        target=-QE*cfg.number_density_m3
        np.testing.assert_allclose(rho[1:-1],target,rtol=3e-14)
        self.assertGreater(np.max(np.abs(rho[[0,-1]]-target)),1e-5*abs(target))

    def test_unknown_shape_rejected_and_historical_json_keeps_cic(self):
        m=self.mesh;p=self.positions(3)
        for operation in (
            lambda:deposit_charge(m,p,-1e-13,particle_shape='unknown'),
            lambda:gather_scalar(m,np.ones(m.shape),p,particle_shape='unknown'),
            lambda:gather_potential_gradient(m,np.ones(m.shape),p,particle_shape='unknown'),
            lambda:CylPICConfig(particle_shape='unknown').validate(),
        ):
            with self.assertRaisesRegex(ValueError,'particle_shape'):
                operation()
        config=CylPICConfig().to_dict();config.pop('particle_shape')
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'legacy.json';path.write_text(json.dumps(config))
            self.assertEqual(load_config(path).particle_shape,'cic')


if __name__=='__main__':unittest.main()
