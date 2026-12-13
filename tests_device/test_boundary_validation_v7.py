"""Validate the independent continuum labels used by the v7 boundary study."""
import unittest

import numpy as np

from hallcyl.constants import ME, QE
from hallcyl.mesh import CylindricalMesh
from hallcyl.open_transport import OpenCylindricalFaces
from scripts.study_boundaries_v7 import (METHODS, continuum_conductivity,
    integrated_reference_currents, manufactured_cases, job_matrix)


class BoundaryReferenceTests(unittest.TestCase):
    def setUp(self):
        self.mesh = CylindricalMesh(3,8,8,.03,.05,.03)

    def test_independent_momentum_reference_has_correct_ohmic_and_hall_limit(self):
        n=np.array(1e17);nu=np.array(1e8)
        sigma0=float(n*QE**2/(ME*nu))
        sigma=continuum_conductivity(n,nu,np.zeros(3))
        np.testing.assert_allclose(sigma,sigma0*np.eye(3),rtol=1e-14)
        radial=continuum_conductivity(n,nu,np.array([.01,0.,0.]))
        beta=QE*.01/(ME*float(nu))
        self.assertAlmostEqual(radial[0,0]/sigma0,1.)
        self.assertAlmostEqual(radial[2,2]/sigma0,1/(1+beta**2))
        self.assertLess(radial[1,2],0.)
        force=np.array([20.,-30.,100.])
        self.assertGreater(float(force@radial@force),0.)
        self.assertLess(abs(float(force@(radial-radial.T)@force)),1e-9)

    def test_analytic_potential_gradient_matches_centered_difference(self):
        xyz=np.array([[.035,.4,.008],[.043,1.3,.021],[.047,4.8,.026]])
        for case in manufactured_cases().values():
            _,gradient=case.phi_and_gradient(xyz,self.mesh)
            numerical=[]
            for axis,h in enumerate((1e-7,1e-5,1e-7)):
                plus=xyz.copy();minus=xyz.copy()
                plus[:,axis]+=h;minus[:,axis]-=h
                p=case.phi_and_gradient(plus,self.mesh)[0]
                m=case.phi_and_gradient(minus,self.mesh)[0]
                derivative=(p-m)/(2*h)
                if axis==1:derivative/=xyz[:,0]
                numerical.append(derivative)
            np.testing.assert_allclose(np.stack(numerical,axis=1),gradient,rtol=3e-7,atol=2e-6,err_msg=case.name)

    def test_variable_pressure_is_T_grad_log_n_plus_grad_T(self):
        case=manufactured_cases()['tilted_variable_pressure']
        xyz=np.array([[.035,.4,.008],[.043,1.3,.021],[.047,4.8,.026]])
        n,T,_,_,pressure=case.state(xyz,self.mesh)
        numerical=[]
        for axis,h in enumerate((1e-7,1e-5,1e-7)):
            plus=xyz.copy();minus=xyz.copy()
            plus[:,axis]+=h;minus[:,axis]-=h
            np_,Tp,*_=case.state(plus,self.mesh)
            nm,Tm,*_=case.state(minus,self.mesh)
            derivative=T*(np.log(np_)-np.log(nm))/(2*h)+(Tp-Tm)/(2*h)
            if axis==1:derivative/=xyz[:,0]
            numerical.append(derivative)
        np.testing.assert_allclose(np.stack(numerical,axis=1),pressure,rtol=3e-7,atol=2e-6)
        walls=xyz.copy();walls[:,2]=0.
        self.assertLess(np.max(np.abs(case.state(walls,self.mesh)[4][:,2])),1e-12)
        walls[:,2]=self.mesh.length_m
        self.assertLess(np.max(np.abs(case.state(walls,self.mesh)[4][:,2])),1e-10)

    def test_integrated_source_has_known_nonzero_through_current_and_no_charge_source(self):
        f=OpenCylindricalFaces(self.mesh)
        for name in ('tilted_beta50','tilted_variable_pressure'):
            case=manufactured_cases()[name]
            currents=integrated_reference_currents(case,self.mesh,f)
            np.testing.assert_allclose(currents[0]+currents[1],currents[2],rtol=1e-12,atol=2e-14)
            self.assertLess(np.max(np.abs(f.incidence@currents[2])),1e-15)
            expected=case.through_current_density_A_m2*np.pi*(self.mesh.r_outer_m**2-self.mesh.r_inner_m**2)
            self.assertAlmostEqual(float(currents[2,f.anode].sum()),expected,places=12)
            refined=integrated_reference_currents(case,self.mesh,f,quadrature_order=8)
            relative=np.linalg.norm(currents-refined)/np.linalg.norm(refined)
            self.assertLess(relative,2e-6)

    def test_insulating_reference_has_nonzero_radial_field_and_zero_wall_electron_current(self):
        case=manufactured_cases()['tilted_insulating_wall']
        xyz=np.array([[.03,.4,.008],[.05,1.3,.021],[.03,4.8,.026]])
        gradient=case.phi_and_gradient(xyz,self.mesh)[1]
        electron=case.currents(xyz,self.mesh)[1]
        self.assertGreater(np.max(np.abs(gradient[:,0])),100.)
        self.assertLess(np.max(np.abs(electron[:,0])),2e-11)

    def test_standard_device_matrix_contains_independent_radial_axial_and_theta_changes(self):
        jobs=list(job_matrix('device','standard'))
        # 4 isotropic + 3 directional grids for each method (v8 adds compatible_corner).
        self.assertEqual(len(jobs),7*len(METHODS))
        for method in METHODS:
            shapes={tuple(x['mesh']) for x in jobs if x['method']==method}
            self.assertTrue({(6,16,16),(6,16,32),(12,16,16),(12,16,32),(12,32,32)}<=shapes)


if __name__=='__main__':
    unittest.main()
