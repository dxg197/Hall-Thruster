import tempfile
from pathlib import Path
import unittest
import numpy as np

from hallcyl.ml_assist import (RidgeSurrogate,OutOfDistributionError,
                              correct_linear_system,project_conservative_current)
from hallcyl.mesh import CylindricalMesh
from hallcyl.fields import CylindricalPoisson
from hallcyl.constants import EPS0
from hallcyl.open_transport import OpenCylindricalFaces


class MLAssistanceTests(unittest.TestCase):
    def test_standardized_quadratic_fit_calibration_and_roundtrip(self):
        x=np.array([[a,b] for a in np.linspace(1000,2000,5) for b in np.linspace(1e8,3e8,5)])
        u=(x[:,0]-1500)/500;v=(x[:,1]-2e8)/1e8
        y=np.column_stack((1+2*u-v*v,u*v))
        train=np.array([i for i in range(25) if i%6!=2]);cal=np.array([i for i in range(25) if i%6==2])
        model=RidgeSurrogate(ridge=1e-10).fit(x[train],y[train],calibration_X=x[cal],calibration_Y=y[cal],
                    training_groups=train.tolist(),calibration_groups=cal.tolist(),data_provenance='analytic unit-test fixture')
        result=model.predict(x[cal],reject_ood=False)
        np.testing.assert_allclose(result['mean'],y[cal],atol=2e-10)
        self.assertFalse(result['uncertainty_is_guaranteed'])
        self.assertTrue(model.metadata['group_split_checked'])
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'model.json';model.save(path);loaded=RidgeSurrogate.load(path)
            np.testing.assert_array_equal(loaded.predict(x[cal],reject_ood=False)['mean'],result['mean'])

    def test_ood_and_overlapping_operating_points_are_rejected(self):
        x=np.arange(10.)[:,None];y=x*x
        model=RidgeSurrogate().fit(x,y)
        with self.assertRaises(OutOfDistributionError):model.predict([[20.]])
        with self.assertRaisesRegex(ValueError,'overlap'):
            model.fit(x,y,calibration_X=x[:2],calibration_Y=y[:2],
                      training_groups=list(range(10)),calibration_groups=[0,10])

    def test_model_guess_is_corrected_to_actual_poisson_rhs(self):
        m=CylindricalMesh(3,8,4,.03,.05,.03);solver=CylindricalPoisson(m)
        rho=np.random.default_rng(4).normal(size=m.shape)*1e-8
        reference=solver.solve(rho);rhs=(rho*m.volumes_m3/EPS0).ravel()
        guess=reference.potential_V.ravel()+np.linspace(-1.,1.,len(rhs))
        answer,diagnostic=correct_linear_system(solver.matrix,rhs,guess,
                     solve=solver._factorized_solve,physics_acceptance=lambda x:np.all(np.isfinite(x)))
        np.testing.assert_allclose(answer,reference.potential_V.ravel(),rtol=3e-12,atol=3e-15)
        self.assertLess(diagnostic['relative_residual_l2'],1e-11)
        self.assertTrue(diagnostic['physics_acceptance_checked'])

    def test_nonfinite_guess_falls_back_and_failed_physics_is_never_accepted(self):
        A=np.array([[2.,-1.],[-1.,2.]]);rhs=np.array([1.,2.])
        out,d=correct_linear_system(A,rhs,[np.nan,0.])
        np.testing.assert_allclose(A@out,rhs);self.assertTrue(d['full_solve_fallback'])
        with self.assertRaisesRegex(RuntimeError,'acceptance gate'):
            correct_linear_system(A,rhs,[0.,0.],physics_acceptance=lambda x:False)

    def test_current_projection_restores_local_continuity_and_exact_boundaries(self):
        m=CylindricalMesh(3,8,4,.03,.05,.03);f=OpenCylindricalFaces(m)
        trusted=np.zeros(f.nfaces);trusted[f.axis==2]=f.area[f.axis==2]*100.
        rng=np.random.default_rng(31);prediction=trusted+rng.normal(0,.01,f.nfaces)
        result=project_conservative_current(f,prediction,trusted)
        current=f.flatten(result.face_current_A)
        np.testing.assert_array_equal(current[~f.interior],trusted[~f.interior])
        self.assertTrue(result.boundary_preserved_exactly)
        self.assertLess(np.max(np.abs(f.incidence@current)),1e-12)
        self.assertFalse(result.metadata['constitutive_law_verified'])
        self.assertGreater(result.pre_projection_max_residual_A,1e-3)

    def test_projection_rejects_incompatible_boundary_source_and_excess_correction(self):
        m=CylindricalMesh(3,8,4,.03,.05,.03);f=OpenCylindricalFaces(m)
        wrong=np.zeros(f.nfaces);wrong[np.flatnonzero(f.anode)[0]]=1.
        with self.assertRaisesRegex(ValueError,'incompatible'):
            project_conservative_current(f,np.zeros(f.nfaces),wrong)
        with self.assertRaisesRegex(ValueError,'trust limit'):
            project_conservative_current(f,np.random.default_rng(0).normal(size=f.nfaces),
                                         np.zeros(f.nfaces),maximum_relative_correction=1e-5)

    def test_nonfinite_tolerance_or_nonboolean_gate_cannot_bypass_physics(self):
        with self.assertRaisesRegex(ValueError,'tolerance'):
            correct_linear_system(np.eye(2),np.ones(2),[999.,999.],relative_tolerance=np.nan)
        with self.assertRaisesRegex(ValueError,'boolean'):
            correct_linear_system(np.eye(2),np.ones(2),physics_acceptance=lambda x:np.nan)
        m=CylindricalMesh(3,8,4,.03,.05,.03);f=OpenCylindricalFaces(m)
        with self.assertRaisesRegex(ValueError,'tolerance'):
            project_conservative_current(f,np.ones(f.nfaces),np.zeros(f.nfaces),relative_tolerance=np.nan)


if __name__=='__main__':unittest.main()
