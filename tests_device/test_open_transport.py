import unittest
import numpy as np
from hallcyl.mesh import CylindricalMesh
from hallcyl.constants import QE,ME
from hallcyl.open_transport import (HybridElectronCurrent, electron_conductivity,
    advance_electron_energy)


class ElectronTransportTests(unittest.TestCase):
    def test_uniform_ohmic_channel_exact_current_and_work(self):
        m=CylindricalMesh(3,8,6,.03,.05,.03)
        solver=HybridElectronCurrent(m)
        n=np.full(m.shape,1e17);T=np.full(m.shape,5.);nu=np.full(m.shape,1e8)
        B=np.zeros(m.shape+(3,));ji=B.copy()
        result=solver.solve(n,T,nu,B,ji,30.)
        expected=30*(1-m.centers[...,2]/m.length_m)
        np.testing.assert_allclose(result.potential_V,expected,atol=2e-12)
        sigma=1e17*QE**2/(ME*1e8)
        I=sigma*30/m.length_m*np.pi*(m.r_outer_m**2-m.r_inner_m**2)
        self.assertAlmostEqual(result.anode_current_A/I,1.,places=12)
        self.assertAlmostEqual(result.cathode_current_A/I,1.,places=12)
        self.assertLess(result.relative_current_residual,2e-12)
        self.assertLess(abs(result.metadata['terminal_minus_face_work_W'])/(30*I),2e-12)

    def test_hall_tensor_sign_and_no_skew_work(self):
        n=np.array([1e17]);nu=np.array([1e8]);B=np.array([[.01,0,0.]])
        sigma=electron_conductivity(n,nu,B)[0]
        E=np.array([0.,0.,1000.]);j=sigma@E
        self.assertLess(j[1],0)
        skew=.5*(sigma-sigma.T)
        self.assertAlmostEqual(float(E@skew@E),0.,places=12)
        self.assertTrue(np.all(np.linalg.eigvalsh(.5*(sigma+sigma.T))>0))

    def test_face_field_reversal_does_not_average_parallel_leakage(self):
        m=CylindricalMesh(3,8,6,.03,.05,.03);s=HybridElectronCurrent(m);f=s.faces
        n=np.full(m.shape,1e17);T=np.full(m.shape,5.);nu=np.full(m.shape,1e8)
        B=np.zeros(m.shape+(3,));B[...,0]=.01
        B[:,:,:3,2]=.003;B[:,:,3:,2]=-.003
        cur=s.solve(n,T,nu,B,np.zeros_like(B),30.)
        normal=f.positions_rtheta_z[:,2]
        center=(f.axis==2)&np.isclose(normal,m.length_m/2)
        expected=electron_conductivity(np.array([1e17]),np.array([1e8]),np.array([[.01,0.,0.]]))[0,2,2]
        np.testing.assert_allclose(cur.face_conductivity_S_m[center,2,2],expected,rtol=1e-14)

    def test_theta_varying_manufactured_refines(self):
        errors=[]
        for level in (1,2,4):
            m=CylindricalMesh(3*level,8*level,6*level,.03,.05,.03)
            s=HybridElectronCurrent(m);f=s.faces
            n=np.full(m.shape,1e17);T=np.full(m.shape,5.);nu=np.full(m.shape,1e8)
            sigma=1e17*QE**2/(ME*1e8)
            r,th,z=f.positions_rtheta_z.T
            a=np.pi*(r-m.r_inner_m)/(m.r_outer_m-m.r_inner_m)
            b=np.pi*z/m.length_m
            grad=np.stack([-2*np.pi/(m.r_outer_m-m.r_inner_m)*np.sin(a)*np.cos(2*th)*np.sin(b),
                           -4/r*np.cos(a)*np.sin(2*th)*np.sin(b),
                           -30/m.length_m+2*np.pi/m.length_m*np.cos(a)*np.cos(2*th)*np.cos(b)],axis=1)
            flux=sigma*grad[np.arange(f.nfaces),f.axis]*f.area
            result=s.solve(n,T,nu,np.zeros(m.shape+(3,)),np.zeros(m.shape+(3,)),30.,ion_face_current_A=f.split(flux))
            r,th,z=np.moveaxis(m.centers,-1,0)
            exact=30*(1-z/m.length_m)+2*np.cos(np.pi*(r-m.r_inner_m)/(m.r_outer_m-m.r_inner_m))*np.cos(2*th)*np.sin(np.pi*z/m.length_m)
            errors.append(m.volume_weighted_l2(result.potential_V-exact))
        self.assertGreater(errors[0]/errors[1],3.2)
        self.assertGreater(errors[1]/errors[2],3.2)

    def test_energy_transport_conservative_positive_and_open(self):
        m=CylindricalMesh(3,8,6,.03,.05,.03);s=HybridElectronCurrent(m)
        n=np.full(m.shape,1e17);T=np.full(m.shape,5.);nu=np.full(m.shape,1e8)
        cur=s.solve(n,T,nu,np.zeros(m.shape+(3,)),np.zeros(m.shape+(3,)),1.)
        U=1.5*QE*n*T*m.volumes_m3
        out=advance_electron_energy(s.faces,U,n,T,cur,1e-9,boundary_temperature_eV=2.)
        self.assertGreater(np.min(out.temperature_eV),0)
        scale=max(float(U.sum()),abs(out.source_energy_J))
        self.assertLess(abs(out.residual_J)/scale,3e-12)
        self.assertNotEqual(out.boundary_energy_J['cathode'],0)

    def test_imposed_induction_has_explicit_work_source(self):
        m=CylindricalMesh(3,8,6,.03,.05,.03);s=HybridElectronCurrent(m)
        n=np.full(m.shape,1e17);T=np.full(m.shape,5.);nu=np.full(m.shape,1e8)
        induction=np.zeros(m.shape+(3,));induction[...,2]=1000.
        cur=s.solve(n,T,nu,np.zeros_like(induction),np.zeros_like(induction),0.,
                    imposed_inductive_E_V_m=induction)
        expected=1e17*QE**2/(ME*1e8)*1000**2*m.volume_m3
        self.assertAlmostEqual(float(cur.cell_electron_power_W.sum())/expected,1.,places=12)
        self.assertAlmostEqual(cur.metadata['imposed_induction_work_W']/expected,1.,places=12)
        self.assertLess(abs(cur.metadata['terminal_plus_induction_minus_face_work_W'])/expected,1e-12)


if __name__=='__main__':unittest.main()
