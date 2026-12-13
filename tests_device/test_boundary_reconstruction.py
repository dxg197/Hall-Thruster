"""Boundary-specific physics tests, separate from the saved legacy parity gate."""
import unittest
import numpy as np

from hallcyl.constants import QE, ME
from hallcyl.mesh import CylindricalMesh
from hallcyl.open_transport import HybridElectronCurrent


def momentum_conductivity(density, frequency, magnetic):
    """Independent 3x3 electron momentum equation, no production tensor helper."""
    x,y,z=magnetic
    cross=np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])
    return np.linalg.inv(ME*frequency/(QE**2*density)*np.eye(3)-cross/(QE*density))


class BoundaryReconstructionTests(unittest.TestCase):
    def setUp(self):
        self.mesh=CylindricalMesh(4,12,8,.03,.05,.03)
        self.solver=HybridElectronCurrent(self.mesh,reconstruction='boundary_constrained')
        self.n=np.full(self.mesh.shape,1e17)
        self.T=np.full(self.mesh.shape,5.)
        self.nu=1e8
        self.B=np.broadcast_to([.01,0.,.003],self.mesh.shape+(3,)).copy()

    def test_quadratic_terminal_derivative_and_tilted_tensor(self):
        """Known quadratic phi and independently balanced ion source are exact."""
        m=self.mesh;s=self.solver;f=s.faces
        sigma=momentum_conductivity(1e17,self.nu,[.01,0.,.003])
        z=f.positions_rtheta_z[:,2]
        grad=np.zeros((f.nfaces,3))
        grad[:,2]=-30/m.length_m+2e4*(z-.5*m.length_m)
        ji=(grad@sigma.T)[np.arange(f.nfaces),f.axis]*f.area
        ji[f.axis==2]+=1000*f.area[f.axis==2]
        current=s.solve(self.n,self.T,self.nu,self.B,np.zeros_like(self.B),30.,
                        ion_face_current_A=f.split(ji))
        z=m.centers[...,2]
        exact=30*(1-z/m.length_m)+1e4*z*(z-m.length_m)
        np.testing.assert_allclose(current.potential_V,exact,rtol=0,atol=3e-10)
        expected=1000*np.pi*(m.r_outer_m**2-m.r_inner_m**2)
        self.assertAlmostEqual(current.anode_current_A,expected,places=10)
        self.assertLess(current.relative_current_residual,1e-10)
        self.assertLess(current.metadata['max_radial_constitutive_current_defect_A'],1e-11)
        self.assertLess(abs(current.metadata['terminal_plus_radial_plus_induction_minus_face_work_W']),1e-8)

    def test_nonzero_pressure_gradient_boltzmann_equilibrium(self):
        """An axial pressure gradient balances E even at the terminal faces."""
        m=self.mesh;z=m.centers[...,2]
        exact=6*(1-z/m.length_m)+1000*z*(z-m.length_m)
        density=1e17*np.exp(exact/5.)
        ji=np.zeros_like(self.B);ji[...,2]=1000.
        current=self.solver.solve(density,self.T,self.nu,self.B,ji,6.)
        np.testing.assert_allclose(current.potential_V,exact,rtol=0,atol=2e-10)
        self.assertLess(float(np.max(np.abs(current.electron_current_rtheta_z_A_m2))),1e-7)
        expected=1000*np.pi*(m.r_outer_m**2-m.r_inner_m**2)
        self.assertAlmostEqual(current.anode_current_A,expected,places=10)

    def test_full_wall_constraint_radial_port_work_and_gauge_shift(self):
        m=self.mesh;s=self.solver;f=s.faces;r,theta,z=np.moveaxis(m.centers,-1,0)
        density=1e17*np.exp(8*(r-.04)+2*z+.03*np.cos(theta))
        temperature=5+20*(r-.04)+5*z
        ji=np.zeros_like(self.B);ji[...,0]=.2;ji[...,2]=10.
        induction=np.zeros_like(self.B);induction[...,0]=3.;induction[...,2]=2.
        radial=np.zeros(f.nfaces)
        radial[f.radial_boundary&(f.left<0)]=.002
        radial[f.radial_boundary&(f.right<0)]=.001
        options=dict(radial_total_current_A=f.split(radial),imposed_inductive_E_V_m=induction)
        system=s.assemble(density,temperature,self.nu,self.B,ji,20.,3.,**options)
        current=s.solve_assembled(system)
        gradient=system.face_potential_gradient(current.potential_V)
        coeff=system.face_conductivity_S_m[np.arange(f.nfaces),f.axis]
        physical=f.area*np.einsum('ij,ij->i',coeff,
            -gradient+system.pressure_force_V_m+system.inductive_face_V_m)+system.ion_face_current_A
        np.testing.assert_allclose(physical[f.radial_boundary],radial[f.radial_boundary],rtol=0,atol=1e-11)
        self.assertGreater(float(np.max(np.abs(gradient[f.radial_boundary,0]))),1.)
        self.assertGreater(float(np.max(np.abs(system.pressure_force_V_m[f.radial_boundary]))),1.)
        self.assertGreater(float(np.max(np.abs(system.ion_face_current_A[f.radial_boundary]))),1e-7)
        self.assertFalse(current.metadata['radial_potential_work_omitted'])
        self.assertGreater(abs(current.metadata['radial_port_electrical_power_W']),1e-3)
        self.assertLess(abs(current.metadata['terminal_plus_radial_plus_induction_minus_face_work_W']),2e-8)
        shifted=s.solve(density,temperature,self.nu,self.B,ji,57.,40.,**options)
        np.testing.assert_allclose(shifted.potential_V,current.potential_V+37.,rtol=0,atol=2e-9)
        np.testing.assert_allclose(f.flatten(shifted.total_face_current_A),
            f.flatten(current.total_face_current_A),rtol=0,atol=2e-10)
        np.testing.assert_allclose(shifted.electric_rtheta_z_V_m,
            current.electric_rtheta_z_V_m,rtol=0,atol=2e-7)
        self.assertAlmostEqual(shifted.metadata['face_electrical_work_W'],
            current.metadata['face_electrical_work_W'],places=7)

    def test_minimum_radial_mesh_and_explicit_legacy_selection(self):
        m=CylindricalMesh(2,5,3,.03,.05,.03)
        n=np.full(m.shape,1e17);T=np.full(m.shape,5.);zero=np.zeros(m.shape+(3,))
        upgraded=HybridElectronCurrent(m,reconstruction='boundary_constrained')
        current=upgraded.solve(n,T,1e8,zero,zero,10.)
        np.testing.assert_allclose(current.potential_V,10*(1-m.centers[...,2]/m.length_m),atol=2e-11)
        default=HybridElectronCurrent(m).solve(n,T,1e8,zero,zero,10.)
        explicit=HybridElectronCurrent(m,reconstruction='legacy').solve(n,T,1e8,zero,zero,10.)
        np.testing.assert_array_equal(default.potential_V,explicit.potential_V)
        self.assertEqual(default.metadata['reconstruction'],'legacy')
        with self.assertRaises(ValueError):HybridElectronCurrent(m,reconstruction='unknown')
        legacy_system=HybridElectronCurrent(m).assemble(n,T,1e8,zero,zero,10.)
        with self.assertRaises(ValueError):upgraded.solve_assembled(legacy_system)

    def test_face_temperature_fallback_is_counted_without_changing_state(self):
        m=self.mesh;T=np.full(m.shape,5.);T[:,:,0]=1.;saved=T.copy()
        system=self.solver.assemble(self.n,T,self.nu,self.B,np.zeros_like(self.B),10.)
        count=system.reconstruction_diagnostics['temperature_boundary_extrapolation_fallback_faces']
        self.assertEqual(count,m.nr*m.ntheta)
        np.testing.assert_array_equal(T,saved)
        np.testing.assert_array_equal(system.temperature_eV,saved)


if __name__=='__main__':unittest.main()
