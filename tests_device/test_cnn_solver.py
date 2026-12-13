"""Checked deployment on the real Hall operator, independent of JAX availability."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import json
import tempfile
import unittest
import numpy as np

from hallcyl.mesh import CylindricalMesh
from hallcyl.open_transport import HybridElectronCurrent
from hallcyl.cnn_features import feature_contract,make_training_domain,axial_linear_potential
from hallcyl.cnn_solver import CurrentSolveController,CurrentSolveOptions


class CurrentControllerTests(unittest.TestCase):
    def setUp(self):
        self.mesh=CylindricalMesh(2,8,5,.03,.05,.03)
        self.solver=HybridElectronCurrent(self.mesh)
        r,t,z=np.moveaxis(self.mesh.centers,-1,0)
        n=1e17*(1+.12*np.cos(t)*np.sin(np.pi*z/self.mesh.length_m))
        T=6+.3*np.sin(2*t);nu=np.full(self.mesh.shape,1e8)
        B=np.zeros(self.mesh.shape+(3,));B[...,0]=.01*.04/r;B[...,2]=.001
        Ji=np.zeros_like(B);Ji[...,2]=.02
        self.system=self.solver.assemble(n,T,nu,B,Ji,70.)
        self.reference=self.solver.solve_assembled(self.system)

    def model(self,predict):
        # A controlled test double, not trained scientific evidence.
        return SimpleNamespace(geometry_contract=feature_contract(self.mesh),
            metadata={'training_domain':make_training_domain([self.system])},predict=predict)

    def controller(self,model=None,**kw):
        return CurrentSolveController(self.solver,CurrentSolveOptions(mode='cnn',
            preconditioner='ilu',rtol=1e-12,**kw),model=model)

    def assert_physical(self,result):
        self.assertLess(result.relative_current_residual,1e-8)
        np.testing.assert_allclose(result.potential_V,self.reference.potential_V,rtol=1e-8,atol=1e-8)
        self.assertLess(abs(result.terminal_power_W-self.reference.terminal_power_W),1e-6)

    def test_useful_proposal_is_corrected_and_cached_only_after_physical_acceptance(self):
        delta=.8*(self.reference.potential_V-axial_linear_potential(self.system))
        seen=[]
        def predict(x,**context):
            seen.append(context)
            return delta[None]
        controller=self.controller(self.model(predict))
        result=controller.solve(self.system)
        self.assert_physical(result)
        row=controller.records[0]
        self.assertTrue(row['cnn_proposal_used'])
        self.assertAlmostEqual(row['cnn_to_baseline_residual_ratio'],.2,places=9)
        self.assertGreater(row['linear_solver']['iterations'],0)
        self.assertIn('feature_names',seen[0]);self.assertIn('feature_units',seen[0])
        repeated=controller.solve(self.system)
        self.assert_physical(repeated)
        self.assertEqual(controller.records[1]['cnn_status'],'ordinary_guess_already_converged')
        self.assertEqual(controller.records[1]['baseline_kind'],'previous_accepted_closure')
        self.assertEqual(len(seen),1)
        self.assertEqual(controller.summary()['cnn_proposals_selected'],1)

    def test_bad_raw_residual_rejects_proposal_without_relaxing_physics(self):
        model=self.model(lambda x,**kw:np.full((1,)+self.mesh.shape,1e4))
        controller=self.controller(model)
        self.assert_physical(controller.solve(self.system))
        row=controller.records[0]
        self.assertFalse(row['cnn_proposal_used'])
        self.assertEqual(row['cnn_status'],'proposal_residual_not_better')
        self.assertEqual(row['selected_initial_residual_l2_A'],row['baseline_residual_l2_A'])

    def test_domain_rejection_never_calls_network(self):
        model=self.model(lambda *a,**kw:self.fail('Out-of-domain model must not be evaluated'))
        key='discharge_voltage_V'
        model.metadata['training_domain']['limits'][key]['upper']=10.
        controller=self.controller(model)
        self.assert_physical(controller.solve(self.system))
        self.assertEqual(controller.records[0]['cnn_status'],'outside_training_domain')

    def test_model_missing_nonfinite_and_inference_failure_fall_back_visibly(self):
        def raises(*a,**kw):raise RuntimeError('deliberate inference failure')
        models=[None,self.model(lambda *a,**kw:np.full((1,)+self.mesh.shape,np.nan)),self.model(raises)]
        for model in models:
            with self.subTest(model_is_missing=model is None):
                controller=self.controller(model,model_directory='/no/such/cnn/model')
                self.assert_physical(controller.solve(self.system))
                self.assertFalse(controller.records[0]['cnn_proposal_used'])
                self.assertTrue(controller.records[0]['cnn_rejection_reason'])

    def test_overflowing_finite_proposal_is_rejected_with_json_safe_diagnostics(self):
        model=self.model(lambda *a,**kw:np.full((1,)+self.mesh.shape,1e308))
        controller=self.controller(model)
        self.assert_physical(controller.solve(self.system))
        self.assertFalse(controller.records[0]['cnn_proposal_used'])
        self.assertIsNone(controller.records[0]['cnn_residual_l2_A'])
        json.dumps(controller.records,allow_nan=False)

    def test_physical_failure_is_not_swallowed_or_cached_as_a_neural_solution(self):
        controller=self.controller(self.model(lambda *a,**kw:np.zeros((1,)+self.mesh.shape)))
        with patch.object(self.solver,'solve_assembled',side_effect=RuntimeError('physical failure')):
            with self.assertRaisesRegex(RuntimeError,'physical failure'):controller.solve(self.system)
        self.assertEqual(controller.records,[])
        self.assertIsNone(controller.previous_potential_V)

    def test_invalid_modes_or_relaxed_proposal_gate_are_rejected(self):
        for options in ({'mode':'unsafe'},{'maximum_proposal_residual_ratio':1.01},
                        {'rtol':0.},{'maxiter':True},{'initial_guess':'learned_only'}):
            with self.subTest(options=options),self.assertRaises(ValueError):
                CurrentSolveOptions(**options).validate()


class DeviceControllerTests(unittest.TestCase):
    def test_short_coupled_run_matches_direct_and_records_missing_model_fallback(self):
        from dataclasses import replace
        from hallcyl.device import DeviceConfig,run_device,write_device_results
        cfg=DeviceConfig(nr=2,ntheta=4,nz=4,steps=2,dt_s=1e-9,
            coil_geometry='mean_path',coil_axial_position_m=.012,
            neutral_particles_per_cell=16,ion_particles_per_cell=16,
            magnetic_refresh_every=2,
            thermal_update_every=2,cex_every=2)
        reference=run_device(cfg)
        assisted=run_device(replace(cfg,electron_solver='cnn',electron_preconditioner='ilu',
            cnn_model_directory='/no/such/cnn/model'))
        np.testing.assert_allclose(assisted['potential_V'],reference['potential_V'],rtol=1e-7,atol=1e-7)
        np.testing.assert_allclose(assisted['electron_temperature_eV'],reference['electron_temperature_eV'],rtol=1e-7,atol=1e-7)
        summary=assisted['metadata']['current_solver']
        self.assertEqual(summary['cnn_proposals_selected'],0)
        self.assertGreater(summary['statuses'].get('model_unavailable',0),0)
        self.assertLess(assisted['metadata']['maxima']['electron_current_relative'],1e-8)
        self.assertLess(abs(assisted['metadata']['supply_partition_work_defect_J']),1e-12)
        with tempfile.TemporaryDirectory() as output:
            write_device_results(assisted,output)
            trace=json.loads((Path(output)/'current_solver_trace.json').read_text())
            self.assertEqual(len(trace),summary['closure_calls'])
            self.assertTrue(all(r['linear_solver']['accepted'] for r in trace))


if __name__=='__main__':unittest.main()
