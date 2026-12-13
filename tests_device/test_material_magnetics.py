"""Independent magnetic material/source/finite-volume checks; no device claim."""
import json
import tempfile
from pathlib import Path
import unittest
import numpy as np

from hallcyl.mesh import CylindricalMesh
from hallcyl.windings import fields_from_currents,CircularWinding, MU0
from hallcyl.material_magnetics import (SaturatingMaterial, TabulatedBHMaterial,
    NativeMagnetostaticSolver, FreeCurrentField, rectangular_winding_pack,
    core_region_mask, magnetic_face_positions, winding_source_fields, NativeCurrentPath)


class MagneticMaterialTests(unittest.TestCase):
    def test_saturation_differential_limit_temperature_and_energy(self):
        law=SaturatingMaterial(relative_permeability_initial=50)
        self.assertAlmostEqual(float(law.permeability_H_m(0,293.15))/MU0,50)
        h=1e7
        self.assertAlmostEqual(float(law.B_magnitude_T(h,293.15)-MU0*h),1.5,places=10)
        self.assertAlmostEqual(float(law.differential_permeability_H_m(h,293.15))/MU0,1)
        self.assertLess(law.B_magnitude_T(1000,500),law.B_magnitude_T(1000,293.15))
        h=5000.;dh=.01
        derivative=(law.energy_density_J_m3(h+dh,300)-law.energy_density_J_m3(h-dh,300))/(2*dh)
        self.assertAlmostEqual(float(derivative/(h*law.differential_permeability_H_m(h,300))),1,places=7)
        self.assertEqual(float(law.energy_density_J_m3(0,300)),0)
        self.assertAlmostEqual(float(law.energy_density_J_m3(1e-7,293.15)/(.5*MU0*50*1e-14)),1,places=12)
        with self.assertRaises(ValueError):law.B_magnitude_T(10,1000)

    def test_tabulated_curve_integral_units_provenance_and_range(self):
        law=TabulatedBHMaterial([0,100,1000],[[0,.1,.5],[0,.05,.3]],[300,500],source='synthetic test data')
        self.assertAlmostEqual(float(law.B_magnitude_T(100,400)),.075)
        self.assertAlmostEqual(float(law.energy_density_J_m3(100,400)),3.75)
        self.assertAlmostEqual(float(law.B_magnitude_T(2000,400)),.4+MU0*1000)
        with self.assertRaises(ValueError):law.B_magnitude_T(10,299)
        with self.assertRaises(ValueError):
            TabulatedBHMaterial([0,100,90],[0,.1,.2],[300],source='invalid')
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'material.json'
            data={'units':{'H':'A/m','B':'T','temperature':'K'},'H_A_m':[0,100,1000],
                  'B_T':[[0,.1,.5]],'temperatures_K':[300],'source':'synthetic fixture','calibrated':False}
            path.write_text(json.dumps(data))
            loaded=TabulatedBHMaterial.from_json(path)
            self.assertFalse(loaded.calibrated)
            with self.assertRaisesRegex(ValueError,'calibrated'):
                TabulatedBHMaterial.from_json(path,require_calibrated=True)

    def test_finite_winding_pack_positions_current_and_axis_field(self):
        pack=rectangular_winding_pack(.06,.068,.02,.028,2,2,.0002)
        self.assertEqual(len(pack),4)
        self.assertEqual(len(set((c.radius_m,c.axial_position_m) for c in pack)),4)
        point=np.array([0.,0.,.0])
        actual=sum(c.field_per_amp(point)[0][2] for c in pack)
        expected=sum(MU0*c.radius_m**2/(2*(c.radius_m**2+c.axial_position_m**2)**1.5) for c in pack)
        self.assertAlmostEqual(actual/expected,1,places=12)
        with self.assertRaisesRegex(ValueError,'overlap'):
            rectangular_winding_pack(.06,.061,.02,.021,2,2,.0004)

    def test_uniform_vacuum_field_and_zero_field(self):
        mesh=CylindricalMesh(3,10,5,.02,.08,.06)
        solve=NativeMagnetostaticSolver(mesh)
        b=np.zeros(mesh.shape+(3,)); b[...,2]=.015
        result=solve.solve(b)
        np.testing.assert_allclose(result.magnetic_rtheta_z_T,b,rtol=2e-15,atol=1e-18)
        self.assertEqual(result.metadata['max_divergence_T_m'],0)
        self.assertAlmostEqual(result.energy_J,.5*.015**2/MU0*mesh.volume_m3,places=12)
        zero=solve.solve(b*0,SaturatingMaterial(),np.ones(mesh.shape,dtype=bool))
        self.assertEqual(zero.energy_J,0)

    def test_nonaxisymmetric_uniform_vector_with_integrated_source_faces(self):
        mesh=CylindricalMesh(4,12,5,.02,.08,.06)
        theta=mesh.centers_rtheta_z[...,1]
        b0=.01
        source=np.stack([b0*np.cos(theta),-b0*np.sin(theta),np.zeros(mesh.shape)],axis=-1)
        pos=magnetic_face_positions(mesh)
        faces={'r':b0*np.cos(pos['r'][...,1])*np.sinc(mesh.dtheta_rad/(2*np.pi)),
               'theta':-b0*np.sin(pos['theta'][...,1]),'z':np.zeros(pos['z'].shape[:-1])}
        result=NativeMagnetostaticSolver(mesh).solve(source,source_face_B_T=faces)
        np.testing.assert_allclose(result.magnetic_rtheta_z_T,source,atol=5e-17)
        self.assertLess(result.metadata['relative_flux_divergence'],2e-14)
        self.assertGreater(np.std(result.magnetic_rtheta_z_T[...,0],axis=1).max(),0)

    def test_local_core_nonlinearity_and_temperature_are_spatial(self):
        mesh=CylindricalMesh(4,12,8,.02,.08,.06)
        solver=NativeMagnetostaticSolver(mesh)
        np.testing.assert_array_equal(core_region_mask(mesh,(.035,.06),(.02,.04)),
                                      core_region_mask(mesh,(.035,.06),(.02,.04),(0,2*np.pi)))
        mask=core_region_mask(mesh,(.035,.06),(.02,.04),(.2,4.5))
        b=np.zeros(mesh.shape+(3,));b[...,2]=.2
        law=SaturatingMaterial(relative_permeability_initial=100)
        cold=solver.solve(b,law,mask,293.15)
        warm=solver.solve(b,law,mask,500)
        doubled=solver.solve(2*b,law,mask,293.15)
        for result in [cold,warm,doubled]:
            self.assertLess(result.metadata['relative_flux_divergence'],1e-9)
            self.assertGreater(result.energy_J,0)
        self.assertGreater(np.max(np.abs(cold.magnetic_rtheta_z_T[...,0])),0)
        self.assertGreater(np.std(cold.magnetic_rtheta_z_T[...,2],axis=1).max(),0)
        self.assertGreater(np.linalg.norm(cold.magnetic_rtheta_z_T-warm.magnetic_rtheta_z_T),0)
        self.assertGreater(np.linalg.norm(doubled.magnetic_rtheta_z_T-2*cold.magnetic_rtheta_z_T),1e-5)
        with self.assertRaisesRegex(ValueError,'calibrated'):
            solver.solve(b,law,mask,require_calibrated_material=True)
        with self.assertRaises(RuntimeError):
            solver.solve(b,law,mask,max_iterations=1)

    def test_normal_B_continuity_through_radial_material_interfaces(self):
        # A long coaxial radial-flux problem has an independent series-reluctance
        # solution. Inspect central z to suppress the finite end corrections.
        mesh=CylindricalMesh(16,6,25,.01,.09,.5)
        radial=mesh.centers_rtheta_z[...,0]
        source=np.zeros(mesh.shape+(3,));source[...,0]=MU0*100/radial
        faces=magnetic_face_positions(mesh)
        normals={'r':MU0*100/faces['r'][...,0],
                 'theta':np.zeros(faces['theta'].shape[:-1]),'z':np.zeros(faces['z'].shape[:-1])}
        mask=(radial>=.04)&(radial<=.06)
        law=TabulatedBHMaterial([0,1e8],[[0,50*MU0*1e8]],[300],source='linear analytic test fixture')
        denominator=np.log(.04/.01)+np.log(.09/.06)+np.log(.06/.04)/50
        coefficient=MU0*100*np.log(.09/.01)/denominator
        rr=mesh.r_centers_m
        resistance=(np.log(np.minimum(rr,.04)/.01)
                    +np.log(np.maximum(np.minimum(rr,.06),.04)/.04)/50
                    +np.log(np.maximum(rr,.06)/.06))
        boundary_value=(100*np.log(rr/.01)-coefficient/MU0*resistance)[:,None]
        result=NativeMagnetostaticSolver(mesh).solve(source,law,mask,300,source_face_B_T=normals,
                boundary_correction_A={'z_start':boundary_value,'z_end':boundary_value})
        expected=MU0*100*np.log(.09/.01)/denominator/radial
        selection=mask&(np.abs(mesh.centers_rtheta_z[...,2]-.25)<.01)
        relative=np.max(np.abs(result.magnetic_rtheta_z_T[...,0][selection]/expected[selection]-1))
        self.assertLess(relative,.02)
        self.assertLess(result.metadata['relative_material_permeability_residual'],1e-12)

    def test_empty_core_loop_face_fluxes_and_vacuum_solve(self):
        # The vacuum solve returns cellavg(faces)+source-cellavg(faces) = source for ANY solenoidal
        # face field, so it cannot test the faces; check them against independent dense averages.
        coil=CircularWinding(.095,.03,100,wire_radius_m=.0003)
        mesh=CylindricalMesh(3,8,6,.02,.08,.06)
        source=winding_source_fields(mesh,[coil],[1.2])
        result=NativeMagnetostaticSolver(mesh).solve(source.magnetic_rtheta_z_T,source_face_B_T=source.face_normal_B_T)
        self.assertLess(result.metadata['relative_flux_divergence'],2e-13)
        np.testing.assert_allclose(result.magnetic_rtheta_z_T,source.magnetic_rtheta_z_T,rtol=0,atol=1e-14*np.abs(source.magnetic_rtheta_z_T).max())
        n=200;s=(np.arange(n)+.5)/n
        z=mesh.z_edges_m[:-1,None]+mesh.dz_m*s                       # r faces: mean of B_r over z
        P=np.stack(np.broadcast_arrays(mesh.r_edges_m[:,None,None],0.,z[None]),-1).reshape(-1,3)
        Br=fields_from_currents([coil],[1.2],P)[0][:,0].reshape(mesh.nr+1,mesh.nz,n).mean(-1)
        faces=source.face_normal_B_T
        self.assertLess(np.abs(faces["r"][:,0,:]-Br).max()/np.abs(Br).max(),1e-5)
        r=mesh.r_edges_m[:-1,None]+mesh.dr_m*s                       # z faces: r-weighted mean of B_z
        P=np.stack(np.broadcast_arrays(r[:,:,None],0.,mesh.z_edges_m[None,None,:]),-1).reshape(-1,3)
        Bz=fields_from_currents([coil],[1.2],P)[0][:,2].reshape(mesh.nr,n,mesh.nz+1)
        average=(Bz*r[:,:,None]).sum(1)/r.sum(1)[:,None]
        self.assertLess(np.abs(faces["z"][:,0,:]-average).max()/np.abs(average).max(),1e-5)
        for key in ('r','z'):                                        # sign, area and orientation errors fail here
            self.assertGreater(np.abs(faces[key]).max(),1e-6)
        self.assertLess(np.abs(faces['theta']).max(),1e-12*np.abs(faces['z']).max())

    def test_native_volume_current_axis_field_polarity_and_source_closure(self):
        mesh=CylindricalMesh(2,48,3,.045,.055,.03)
        j=np.zeros(mesh.shape+(3,));j[0,:,1,1]=2e5
        field=FreeCurrentField(mesh,softening_fraction=.25)
        position=np.array([0.,0.,-.02])
        result=field.field(j,position)
        r=mesh.r_centers_m[0];z=position[2]-mesh.z_centers_m[1]
        current=2e5*mesh.dr_m*mesh.dz_m
        a=field.radius_m.reshape(mesh.shape)[0,0,1]
        expected=MU0*current*r*r/(2*(r*r+z*z+a*a)**1.5)
        self.assertAlmostEqual(float(result.magnetic_rtheta_z_T[2]/expected),1,places=12)
        np.testing.assert_allclose(field.field(-2*j,position).magnetic_rtheta_z_T,-2*result.magnetic_rtheta_z_T,atol=1e-19)
        self.assertEqual(result.metadata['source_current_closure_relative'],0)
        self.assertFalse(result.metadata['external_current_return_path_included'])

    def test_regularized_current_B_is_native_curl_of_A(self):
        mesh=CylindricalMesh(2,18,3,.045,.055,.03)
        j=np.zeros(mesh.shape+(3,))
        theta=mesh.centers_rtheta_z[...,1]
        j[...,0]=1e4*np.sin(theta);j[...,1]=2e4*(1+.2*np.cos(theta));j[...,2]=5e3*np.sin(2*theta)
        solver=FreeCurrentField(mesh)
        p=np.array([.025,.7,-.015]);dr=dz=1e-6;dt=1e-5
        def a(point):return solver.field(j,point).vector_potential_rtheta_z_T_m
        arplus=a(p+[dr,0,0]);arminus=a(p-[dr,0,0])
        atplus=a(p+[0,dt,0]);atminus=a(p-[0,dt,0])
        azplus=a(p+[0,0,dz]);azminus=a(p-[0,0,dz])
        curl=np.array([(atplus[2]-atminus[2])/(2*dt*p[0])-(azplus[1]-azminus[1])/(2*dz),
                       (azplus[0]-azminus[0])/(2*dz)-(arplus[2]-arminus[2])/(2*dr),
                       ((p[0]+dr)*arplus[1]-(p[0]-dr)*arminus[1])/(2*dr*p[0])-(atplus[0]-atminus[0])/(2*dt*p[0])])
        expected=solver.field(j,p).magnetic_rtheta_z_T
        np.testing.assert_allclose(curl,expected,rtol=3e-8,atol=1e-12)

    def test_explicit_closed_path_axis_field_and_open_lead_flag(self):
        path=NativeCurrentPath([[.05,0,0],[.05,2*np.pi,0]],.0002)
        point=np.array([0.,.5,.03])
        b,a=path.field_per_amp(point,subdivisions_per_segment=64)
        expected=MU0*.05**2/(2*(.05**2+.03**2+.0002**2)**1.5)
        self.assertTrue(path.closed)
        self.assertAlmostEqual(b[2]/expected,1,places=12)
        lead=NativeCurrentPath([[.08,0,-.02],[.08,0,.08]],.0002)
        self.assertFalse(lead.closed)
        self.assertGreater(np.linalg.norm(lead.field_per_amp([.04,.5,.03])[0]),0)


if __name__=='__main__':
    unittest.main()
