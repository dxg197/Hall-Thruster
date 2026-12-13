"""Device configuration, terminal energy accounting, and obsolete CNN binding."""
from dataclasses import asdict
from pathlib import Path
import json
import tempfile
import unittest

import numpy as np

from hallcyl.device import DeviceConfig,load_device_config,run_device,write_device_results
from hallcyl.mesh import CylindricalMesh
from hallcyl.open_transport import HybridElectronCurrent
from hallcyl.cnn import CylindricalResidualCNN
from hallcyl.cnn_features import operator_contract
from hallcyl.cnn_solver import CurrentSolveController,CurrentSolveOptions


class BoundaryDeviceTests(unittest.TestCase):
    def test_configuration_roundtrip_and_invalid_boundary_combinations(self):
        cfg=DeviceConfig(electron_current_reconstruction='boundary_constrained',
            electron_anode_conduction='zero_flux',electron_cathode_inflow_temperature_eV=3.)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'config.json'
            path.write_text(json.dumps(asdict(cfg)))
            loaded=load_device_config(path)
        self.assertEqual(loaded.electron_current_reconstruction,'boundary_constrained')
        self.assertEqual(loaded.electron_energy_boundaries.anode.conduction,'zero_flux')
        self.assertEqual(loaded.electron_energy_boundaries.cathode.fixed_temperature_eV,3.)
        with self.assertRaises(ValueError):
            DeviceConfig(electron_current_reconstruction='smooth_errors').validate()
        with self.assertRaises(ValueError):
            DeviceConfig(electron_anode_conduction='zero_flux',
                electron_anode_conduction_temperature_eV=2.).validate()
        with self.assertRaises(ValueError):
            DeviceConfig(electron_cathode_inflow_temperature_eV=np.nan).validate()

    def test_coupled_mixed_thermal_policy_reaches_saved_energy_ledger(self):
        cfg=DeviceConfig(nr=2,ntheta=4,nz=4,steps=2,dt_s=1e-9,
            coil_geometry='mean_path',coil_axial_position_m=.012,
            neutral_particles_per_cell=16,ion_particles_per_cell=16,
            magnetic_refresh_every=2,thermal_update_every=2,cex_every=2,
            electron_current_reconstruction='boundary_constrained',
            electron_anode_conduction='zero_flux',electron_cathode_inflow_temperature_eV=3.)
        result=run_device(cfg)
        md=result['metadata'];totals=md['totals']
        self.assertEqual(md['final_current_diagnostics']['reconstruction'],'boundary_constrained')
        self.assertEqual(totals['electron_anode_conductive_outward_J'],0.)
        self.assertGreater(totals['electron_anode_advective_outgoing_J'],0.)
        self.assertGreater(totals['electron_cathode_advective_incoming_J'],0.)
        for terminal in ('anode','cathode'):
            prefix=f'electron_{terminal}_'
            self.assertAlmostEqual(totals[prefix+'energy_out_J'],
                totals[prefix+'advective_outward_J']+totals[prefix+'conductive_outward_J'],delta=1e-18)
        scale=max(md['initial_electron_energy_J'],abs(totals['terminal_work_J']))
        self.assertLess(abs(md['plasma_material_residual_minus_ion_work_defect_J'])/scale,1e-10)
        with tempfile.TemporaryDirectory() as directory:
            write_device_results(result,directory)
            saved=json.loads((Path(directory)/'metadata.json').read_text())
        self.assertEqual(saved['boundaries']['electron_axial_energy']['cathode']['inflow_temperature_eV'],3.)
        self.assertFalse(saved['predictive_validation'])

    def test_reconstruction_is_part_of_model_identity(self):
        self.assertNotEqual(operator_contract('legacy'),operator_contract('boundary_constrained'))

    def test_packaged_v6_cnn_rejected_and_physical_solver_still_accepts(self):
        root=Path(__file__).resolve().parents[1]
        model=root/'sample_results'/'v6_cnn'/'model'
        self.assertTrue((model/'model.json').is_file())
        for scheme in ('legacy','boundary_constrained'):
            with self.subTest(scheme=scheme):
                with self.assertRaisesRegex(ValueError,'operator contract'):
                    CylindricalResidualCNN.load(model,expected_operator_contract=operator_contract(scheme))
        mesh=CylindricalMesh(4,12,8,.03,.05,.03)
        solver=HybridElectronCurrent(mesh,reconstruction='boundary_constrained')
        r,theta,z=np.moveaxis(mesh.centers,-1,0)
        n=1e17*(1+.1*np.cos(theta)*np.sin(np.pi*z/mesh.length_m))
        B=np.zeros(mesh.shape+(3,));B[...,0]=.01*.04/r;B[...,2]=.003
        system=solver.assemble(n,np.full(mesh.shape,8.),np.full(mesh.shape,1e8),B,np.zeros_like(B),30.)
        controller=CurrentSolveController(solver,CurrentSolveOptions(mode='cnn',
            preconditioner='ilu',model_directory=str(model)))
        result=controller.solve(system)
        row=controller.records[0]
        self.assertEqual(row['cnn_status'],'model_unavailable')
        self.assertIn('operator contract',row['cnn_rejection_reason'])
        self.assertFalse(row['cnn_attempted'])
        self.assertFalse(row['cnn_proposal_used'])
        self.assertLess(result.relative_current_residual,1e-8)


if __name__=='__main__':unittest.main()
