import unittest
from dataclasses import replace
import numpy as np
from hallcyl.mesh import CylindricalMesh
from hallcyl.open_transport import HybridElectronCurrent
from hallcyl.cnn_features import (FEATURE_NAMES,FEATURE_UNITS,FEATURE_SCALES,
    feature_contract,operator_contract,build_cnn_features,axial_linear_potential,
    physical_state_summary,make_training_domain,validate_cnn_context)


class FeatureTests(unittest.TestCase):
    def setUp(self):
        self.mesh=CylindricalMesh(3,8,6,.03,.05,.03)
        self.solver=HybridElectronCurrent(self.mesh)
        r,t,z=np.moveaxis(self.mesh.centers,-1,0)
        self.n=1e17*(1+.15*np.cos(t)*np.sin(np.pi*z/.03))
        self.T=6*(1+.1*np.sin(t)*np.sin(np.pi*z/.03))
        self.nu=np.full(self.mesh.shape,6e7)
        self.B=np.zeros(self.mesh.shape+(3,));self.B[...,0]=.008*.04/r;self.B[...,2]=.001
        self.J=np.zeros_like(self.B);self.J[...,2]=10.
        self.system=self.solver.assemble(self.n,self.T,self.nu,self.B,self.J,80.)

    def test_named_fixed_physical_scales_and_true_residual(self):
        b=axial_linear_potential(self.system);x=build_cnn_features(self.system,b)
        self.assertEqual(x.shape,self.mesh.shape+(len(FEATURE_NAMES),))
        self.assertEqual(x.dtype,np.float32);self.assertTrue(np.isfinite(x).all())
        np.testing.assert_allclose(x[...,0],self.n/1e17,rtol=1e-7)
        expected=((self.system.rhs-self.system.matrix@b.ravel())/self.system.matrix.diagonal()).reshape(self.mesh.shape)/100
        np.testing.assert_allclose(x[...,10],expected,rtol=1e-6,atol=1e-7)
        self.assertEqual(len(FEATURE_UNITS),len(FEATURE_SCALES))

    def test_full_state_rotation_moves_features_across_angular_seam(self):
        b=axial_linear_potential(self.system)
        shift=3
        rolled=self.solver.assemble(np.roll(self.n,shift,1),np.roll(self.T,shift,1),self.nu,
            np.roll(self.B,shift,1),np.roll(self.J,shift,1),80.)
        expected=np.roll(build_cnn_features(self.system,b),shift,1)
        actual=build_cnn_features(rolled,np.roll(b,shift,1))
        np.testing.assert_allclose(actual,expected,rtol=2e-6,atol=2e-6)

    def test_gauge_shift_changes_neither_physical_feature_nor_correction(self):
        b=axial_linear_potential(self.system)
        shifted=self.solver.assemble(self.n,self.T,self.nu,self.B,self.J,130.,50.)
        np.testing.assert_allclose(build_cnn_features(shifted,b+50),
                                   build_cnn_features(self.system,b),rtol=2e-6,atol=2e-6)

    def test_geometry_and_bad_values_reject(self):
        b=axial_linear_potential(self.system)
        wrong=feature_contract(replace(self.mesh,nz=7))
        with self.assertRaises(ValueError):build_cnn_features(self.system,b,expected_contract=wrong)
        b[0,0,0]=np.nan
        with self.assertRaises(ValueError):build_cnn_features(self.system,b)

    def test_training_domain_rejects_extrapolation_and_induction(self):
        domain=make_training_domain([self.system]);spec=feature_contract(self.mesh)
        self.assertTrue(validate_cnn_context(self.system,feature_spec=spec,domain=domain)['accepted'])
        other=self.solver.assemble(self.n*10,self.T,self.nu,self.B,self.J,80.)
        self.assertFalse(validate_cnn_context(other,feature_spec=spec,domain=domain)['accepted'])
        other=self.solver.assemble(self.n,self.T,self.nu,self.B,self.J,80.,
            imposed_inductive_E_V_m=np.ones_like(self.B))
        self.assertFalse(validate_cnn_context(other,feature_spec=spec,domain=domain)['accepted'])

    def test_invalid_domain_and_exact_operator_contract(self):
        check=validate_cnn_context(self.system,feature_spec=feature_contract(self.mesh),domain={})
        self.assertFalse(check['accepted'])
        self.assertFalse(check['accuracy_guaranteed'])
        c=operator_contract()
        self.assertEqual(set(c['source_sha256']),{'open_transport.py','mesh.py','constants.py','cnn_features.py'})
        self.assertTrue(all(len(s)==64 for s in c['source_sha256'].values()))


if __name__=='__main__':unittest.main()
