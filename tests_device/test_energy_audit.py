"""Combined balance exercised with real open particle, fluid and wall operators."""
import unittest
import numpy as np
from hallcyl.constants import QE
from hallcyl.mesh import CylindricalMesh
from hallcyl.xenon import XenonParticles,push_open
from hallcyl.open_transport import HybridElectronCurrent,advance_electron_energy
from hallcyl.surfaces import SurfaceModel,SurfaceState,Smith2015HBNYield
from hallcyl.boundary_energy import floating_wall_coefficients
from hallcyl.energy_audit import (STORED,OUTWARD,INWARD,DIAGNOSTIC,
    audit_device_energy_history,device_energy_terms)


def one_step_balance():
    """All four open boundaries lose ions and neutrals; particles use lagged E."""
    m=CylindricalMesh(2,4,3,.03,.05,.03);dt=1e-8
    base_positions=m.centers.reshape(-1,3).copy()
    baseline=XenonParticles(base_positions,np.zeros_like(base_positions),
        (1e16*m.volumes_m3).ravel(),np.ones(len(base_positions),int))
    positions=[];velocities=[];weights=[];charges=[]
    for code,(r,z,vr,vz) in enumerate(((.030001,.015,-1000.,0.),(.049999,.015,1000.,0.),
                                      (.04,.000001,0.,-1000.),(.04,.029999,0.,1000.))):
        for charge in (0,1):
            positions.append((r,(code+.2+.1*charge)*m.dtheta_rad,z))
            velocities.append((vr,0.,vz));weights.append(1e7 if charge else 2e7);charges.append(charge)
    incident=XenonParticles(positions,velocities,weights,charges)
    initial=XenonParticles.concatenate(baseline,incident)
    initial_n=initial.moments(m)['n_ion_m3'];Te=np.full(m.shape,8.)
    U0=1.5*QE*initial_n*Te*m.volumes_m3
    remaining,events,push=push_open(initial,m,np.zeros(m.shape+(3,)),np.zeros(m.shape+(3,)),dt)
    moment=remaining.moments(m);n=moment['n_ion_m3'];solver=HybridElectronCurrent(m);f=solver.faces
    ion_face={key:push[f'charge_transfer_{key}_C']/dt for key in ('r','theta','z')}
    cur=solver.solve(n,Te,np.full(m.shape,1e7),np.zeros(m.shape+(3,)),moment['ion_current_A_m2'],1.,
        ion_face_current_A=ion_face)
    coefficient=f.split(np.zeros(f.nfaces));constant=f.split(np.zeros(f.nfaces));closures=[];surfaces=[]
    for wall,(kind,radius,index) in enumerate((('inner',.03,0),('outer',.05,-1))):
        surface=SurfaceModel(radius,.03,m.ntheta,m.nz,kind,2100,12.41*1.66053906660e-27,.003,
            binding_energy_eV=4.5,sputtered_energy_eV=3.,sputter_yield=Smith2015HBNYield())
        ii=-ion_face['r'][index] if wall==0 else ion_face['r'][index]
        closure=floating_wall_coefficients(ii,n[index],Te[index],surface.area_m2,
            secondary_yield=.3,secondary_temperature_eV=2.)
        coefficient['r'][index]=closure.coefficient_W_eV;constant['r'][index]=closure.constant_W
        closures.append(closure);surfaces.append(surface)
    energy=advance_electron_energy(f,U0,n,Te,cur,dt,boundary_temperature_eV=8.,
        radial_energy_coefficient_W_eV=coefficient,radial_energy_constant_W=constant)
    wall_heat=erosion=surface_residual=exchange_residual=neutral_wall_heat=0.
    for wall,index in enumerate((0,-1)):
        selected=events.boundary_code==wall;ions=selected&(events.charge_state==1)
        p=events.position_rtheta_z[ions];count=events.weights_atoms[ions]
        it=(p[:,1]/m.dtheta_rad).astype(int)%m.ntheta;iz=(p[:,2]/m.dz_m).astype(int)
        exchange=closures[wall].evaluate(energy.temperature_eV[index],dt)
        internal=np.zeros((m.ntheta,m.nz));np.add.at(internal,(it,iz),events.ionization_energy_J[ions])
        surface=surfaces[wall].apply_impacts(SurfaceState.zeros(m.ntheta,m.nz),it,iz,count,
            events.kinetic_energy_J[ions]/(QE*count),np.arccos(events.incidence_cosine[ions]),
            unresolved_sheath_work_J=exchange.ion_sheath_work_J,
            electron_heat_in_J=exchange.incident_electron_material_energy_J+internal,
            emitted_electron_energy_J=exchange.emitted_electron_energy_J)
        neutral_heat=float(events.kinetic_energy_J[selected&(events.charge_state==0)].sum())
        wall_heat+=float(surface.deposited_heat_J.sum())+neutral_heat;neutral_wall_heat+=neutral_heat
        erosion+=float((surface.surface_binding_energy_J+surface.sputtered_kinetic_energy_J).sum())
        surface_residual+=surface.energy_residual_J;exchange_residual+=exchange.exchange_residual_J
    names=STORED+OUTWARD+INWARD+DIAGNOSTIC+('electron_energy_residual_J','surface_energy_residual_J','wall_exchange_residual_J')
    h={name:np.zeros(2) for name in names}
    h['electron_energy_J'][:]=U0.sum(),energy.energy_J_cells.sum()
    h['heavy_kinetic_energy_J'][:]=initial.kinetic_energy_J,remaining.kinetic_energy_J
    h['ionization_stored_energy_J'][:]=initial.ionization_energy_J,remaining.ionization_energy_J
    for prefix,code in (('anode',2),('exhaust',3)):
        take=events.boundary_code==code
        name='anode_heavy_kinetic_J' if code==2 else 'exhaust_kinetic_J'
        h[name][1]=events.kinetic_energy_J[take].sum()
        h[f'{prefix}_ionization_J'][1]=events.ionization_energy_J[take].sum()
    for key in ('anode','cathode','radial'):h[f'electron_{key}_energy_out_J'][1]=energy.boundary_energy_J[key]
    for name,value in {'wall_heat_J':wall_heat,'wall_erosion_energy_J':erosion,
        'terminal_work_J':cur.terminal_power_W*dt,'particle_field_work_J':push['field_work_J'],
        'ion_face_work_J':cur.cell_ion_face_power_W.sum()*dt,'electron_electric_work_J':energy.source_energy_J,
        'electron_energy_residual_J':energy.residual_J,'surface_energy_residual_J':surface_residual,
        'wall_exchange_residual_J':exchange_residual}.items():h[name][1]=value
    return h,events,initial,remaining,neutral_wall_heat


class CombinedEnergyAuditTests(unittest.TestCase):
    def test_combined_identity_with_all_open_boundaries_and_see(self):
        h,events,initial,remaining,neutral_heat=one_step_balance();audit=audit_device_energy_history(h)
        self.assertEqual(len(events.boundary_code),8)
        self.assertAlmostEqual(initial.atoms-remaining.atoms,events.weights_atoms.sum(),delta=1e-3)
        self.assertAlmostEqual(events.weights_atoms[events.charge_state==0].sum(),8e7,delta=0.)
        self.assertGreater(neutral_heat,0.)
        self.assertGreater(h['wall_erosion_energy_J'][-1],0.)
        self.assertGreater(h['anode_ionization_J'][-1],0.)
        self.assertGreater(h['exhaust_ionization_J'][-1],0.)
        self.assertNotEqual(audit['final']['particle_face_work_defect_J'],0.)
        self.assertLess(audit['max_relative_unexplained_balance_residual'],1e-12)
        self.assertLess(audit['max_abs']['electron_budget_residual_J'],1e-18)

    def test_missing_anode_internal_energy_is_detected(self):
        h,*_=one_step_balance();correct=device_energy_terms(h)['unexplained_balance_residual_J'][-1]
        omitted=float(h['anode_ionization_J'][-1]);h['anode_ionization_J'][:]=0.
        wrong=device_energy_terms(h)['unexplained_balance_residual_J'][-1]
        self.assertAlmostEqual(wrong-correct,-omitted,delta=1e-20)
        self.assertGreater(abs(wrong),1e-12)

    def test_absorbed_neutral_heat_cannot_be_dropped(self):
        h,_,_,_,neutral_heat=one_step_balance();correct=device_energy_terms(h)['unexplained_balance_residual_J'][-1]
        h['wall_heat_J'][1]-=neutral_heat
        wrong=device_energy_terms(h)['unexplained_balance_residual_J'][-1]
        self.assertAlmostEqual(wrong-correct,-neutral_heat,delta=1e-20)
        self.assertGreater(abs(wrong),1e-12)

    def test_unavailable_or_invalid_ledgers_are_not_silently_zeroed(self):
        h,*_=one_step_balance();del h['electron_cathode_energy_out_J']
        with self.assertRaisesRegex(ValueError,'Missing explicit'):
            audit_device_energy_history(h)
        h,*_=one_step_balance();h['wall_heat_J'][1]=np.nan
        with self.assertRaisesRegex(ValueError,'finite'):
            audit_device_energy_history(h)


if __name__=='__main__':unittest.main()
