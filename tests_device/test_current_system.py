"""Public Hall operator, physical recovery, and checked iterative fallback."""
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np

from hallcyl.constants import QE
from hallcyl.mesh import CylindricalMesh
from hallcyl.open_transport import HybridElectronCurrent, ElectronCurrentSystem


class AssembledCurrentTests(unittest.TestCase):
    def setUp(self):
        self.mesh=CylindricalMesh(3,8,6,.03,.05,.03)
        self.solver=HybridElectronCurrent(self.mesh)
        r,t,z=np.moveaxis(self.mesh.centers,-1,0)
        self.n=1e17*(1+.18*np.cos(t)*np.sin(np.pi*z/self.mesh.length_m))
        self.T=6+.5*np.sin(t)*np.sin(np.pi*z/self.mesh.length_m)
        self.nu=np.full(self.mesh.shape,1e8)
        self.B=np.zeros(self.mesh.shape+(3,))
        self.B[...,0]=.01*.04/r;self.B[...,2]=.0015
        self.Ji=np.zeros_like(self.B);self.Ji[...,2]=.016
        self.system=self.solver.assemble(self.n,self.T,self.nu,self.B,self.Ji,60.)

    def test_direct_matches_saved_v5_field_and_face_currents_to_roundoff(self):
        path=Path(__file__).resolve().parents[1]/'sample_results/v5_numerics/initial_current_spatial/plasma_3x8x8.npz'
        with np.load(path) as saved:
            # The archived v0.5 field used the v0.7 rigid theta rotation, kept as an explicit option.
            m=CylindricalMesh(3,8,8,.03,.05,.03);solver=HybridElectronCurrent(m,theta_basis='rotated_v7')
            ji=np.zeros(m.shape+(3,));ji[...,2]=QE*saved['ni_m3']*1000.
            system=solver.assemble(saved['ni_m3'],saved['Te_eV'],saved['nu_s_1'],
                saved['magnetic_rtheta_z_T'],ji,100.)
            result=solver.solve_assembled(system)
            # The saved arrays were produced on Linux x86-64. SuperLU/BLAS
            # summation order differs across platforms (Apple M1 differs by
            # ~8e-14 relative), so bitwise equality is not a portable gate.
            # 1e-12 relative still detects any operator or assembly change.
            np.testing.assert_allclose(result.potential_V,saved['potential_V'],rtol=1e-12,atol=1e-12)
            scale=float(np.max(np.abs(saved['face_current_A'])))
            np.testing.assert_allclose(solver.faces.flatten(result.total_face_current_A),saved['face_current_A'],
                                       rtol=0,atol=1e-12*scale)
            self.assertLess(result.relative_current_residual,1e-10)

    def test_snapshots_do_not_follow_mutated_caller_inputs(self):
        self.assertIsInstance(self.system,ElectronCurrentSystem)
        reference=self.solver.solve_assembled(self.system)
        self.n[:]=2e17;self.T[:]=2.;self.nu[:]=9e8;self.B[:]=0.;self.Ji[:]=0.
        recovered=self.solver.solve_assembled(self.system)
        np.testing.assert_array_equal(reference.potential_V,recovered.potential_V)
        self.assertFalse(np.shares_memory(self.system.ne_m3,self.n))
        self.assertFalse(np.shares_memory(self.system.B_T,self.B))

    def test_actual_hall_matrix_gmres_matches_direct_with_all_preconditioners(self):
        self.assertGreater(np.linalg.norm((self.system.matrix-self.system.matrix.T).data),.01)
        direct=self.solver.solve_assembled(self.system)
        for preconditioner in ('none','jacobi','ilu'):
            with self.subTest(preconditioner=preconditioner):
                result=self.solver.solve_assembled(self.system,np.zeros(self.mesh.shape),
                    linear_solver='gmres',preconditioner=preconditioner,rtol=1e-12,
                    fallback_direct=False)
                d=result.metadata['linear_solver']
                self.assertFalse(d['fallback_used'])
                self.assertEqual(d['accepted_solver'],'gmres')
                self.assertGreater(d['iterations'],0)
                self.assertGreaterEqual(d['matvec_count'],d['iterations'])
                self.assertLessEqual(d['true_relative_residual_l2'],1e-12)
                np.testing.assert_allclose(result.potential_V,direct.potential_V,rtol=1e-8,atol=2e-9)
                self.assertLess(result.relative_current_residual,1e-8)
                self.assertLess(abs(result.metadata['terminal_minus_face_work_W'])/abs(result.terminal_power_W),1e-8)
                f=self.solver.faces
                np.testing.assert_array_equal(f.flatten(result.total_face_current_A)[f.radial_boundary],0.)

    def test_raw_prediction_is_diagnostic_and_recovery_rejects_it(self):
        phi=np.zeros(self.mesh.shape)
        raw=self.system.face_currents_from_potential(phi)
        self.assertEqual(raw.shape,(self.solver.faces.nfaces,))
        self.assertFalse(self.solver.assess_candidate(self.system,phi)['accepted'])
        with self.assertRaisesRegex(RuntimeError,'acceptance'):
            self.solver.recover_result(self.system,phi)

    def test_current_gate_remains_when_linear_tolerance_is_loose(self):
        direct=self.solver.solve_assembled(self.system)
        r,t,z=np.moveaxis(self.mesh.centers,-1,0)
        candidate=direct.potential_V+.001*np.cos(2*t)*np.sin(np.pi*z/self.mesh.length_m)
        check=self.solver.assess_candidate(self.system,candidate,rtol=.1)
        self.assertLess(check['true_relative_residual_l2'],.1)
        self.assertGreater(check['relative_current_residual'],1e-8)
        self.assertFalse(check['accepted'])

    def test_nan_and_wrong_shape_guesses_trigger_direct_fallback(self):
        expected=self.solver.solve_assembled(self.system)
        for guess in (np.full(self.mesh.shape,np.nan),np.zeros(4)):
            with self.subTest(shape=guess.shape):
                result=self.solver.solve_assembled(self.system,guess,linear_solver='gmres')
                d=result.metadata['linear_solver']
                self.assertTrue(d['fallback_used'])
                self.assertFalse(d['initial_guess_valid'])
                self.assertIn('Invalid initial potential',d['fallback_reason'])
                np.testing.assert_array_equal(result.potential_V,expected.potential_V)
        with self.assertRaises(ValueError):
            self.solver.solve_assembled(self.system,np.full(self.mesh.shape,np.nan),
                linear_solver='gmres',fallback_direct=False)

    def test_false_solver_success_is_detected_and_corrected(self):
        with patch('hallcyl.open_transport.gmres',return_value=(np.zeros(self.solver.faces.ncells),0)):
            result=self.solver.solve_assembled(self.system,linear_solver='gmres')
            self.assertTrue(result.metadata['linear_solver']['fallback_used'])
            self.assertEqual(result.metadata['linear_solver']['accepted_solver'],'direct')
            with self.assertRaises(RuntimeError):
                self.solver.solve_assembled(self.system,linear_solver='gmres',fallback_direct=False)

    def test_iteration_and_preconditioner_exceptions_are_recorded_fallbacks(self):
        for name in ('gmres','spilu'):
            with self.subTest(component=name), patch('hallcyl.open_transport.'+name,side_effect=RuntimeError('deliberate component failure')):
                result=self.solver.solve_assembled(self.system,linear_solver='gmres',preconditioner='ilu')
                d=result.metadata['linear_solver']
                self.assertTrue(d['fallback_used'])
                self.assertIn('deliberate component failure',d['fallback_reason'])
                self.assertTrue(d['accepted'])
                self.assertGreaterEqual(d['elapsed_seconds'],d['fallback_seconds'])

    def test_direct_failure_cannot_be_converted_to_accepted_ml_result(self):
        with patch('hallcyl.open_transport.gmres',return_value=(np.zeros(self.solver.faces.ncells),1)), \
             patch('hallcyl.open_transport.spsolve',return_value=np.full(self.solver.faces.ncells,np.nan)):
            with self.assertRaises(ValueError):
                self.solver.solve_assembled(self.system,linear_solver='gmres')

    def test_imposed_induction_and_open_terminal_work_survive_recovery(self):
        induction=np.zeros_like(self.B);induction[...,2]=350.
        system=self.solver.assemble(self.n,self.T,self.nu,self.B,self.Ji,60.,
            imposed_inductive_E_V_m=induction)
        result=self.solver.solve_assembled(system,linear_solver='gmres',preconditioner='ilu',rtol=1e-12)
        self.assertTrue(result.metadata['inductive_field_prescribed'])
        self.assertNotEqual(result.metadata['imposed_induction_work_W'],0.)
        scale=abs(result.terminal_power_W)+abs(result.metadata['imposed_induction_work_W'])
        self.assertLess(abs(result.metadata['terminal_plus_induction_minus_face_work_W'])/scale,1e-8)

    def test_invalid_physical_inputs_and_solver_controls_raise(self):
        with self.assertRaises(ValueError):
            self.solver.assemble(self.n,self.T,self.nu,self.B,self.Ji,np.nan)
        for options in ({'rtol':0.},{'atol':-1.},{'linear_solver':'cg'},
                        {'preconditioner':'unknown'},{'maxiter':True}):
            with self.subTest(options=options),self.assertRaises(ValueError):
                self.solver.solve_assembled(self.system,**options)


if __name__=='__main__':unittest.main()
