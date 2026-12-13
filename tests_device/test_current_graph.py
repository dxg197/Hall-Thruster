import unittest
import numpy as np

from hallcyl.mesh import CylindricalMesh
from hallcyl.open_transport import OpenCylindricalFaces
from hallcyl.current_graph import ConservativeCurrentGraph,illustrative_conservative_currents
from hallcyl.windings import MU0,CircularWinding,fields_from_currents
from hallcyl.material_magnetics import winding_source_fields,magnetic_face_positions,stokes_source_faces


class CurrentGraphTests(unittest.TestCase):
    def setUp(self):
        self.mesh=CylindricalMesh(2,4,3,.02,.05,.03)
        self.faces=OpenCylindricalFaces(self.mesh)
        self.graph=ConservativeCurrentGraph(self.faces,z_offset_m=.02,return_radius_m=.08,
                  regularization_radius_m=.002,quadrature_max_step_m=.006)
        self.currents=illustrative_conservative_currents(self.faces)

    def test_exact_current_topology_and_external_return(self):
        metadata=self.graph.validate_currents(self.currents)
        self.assertLess(metadata['source_current_closure_relative'],1e-14)
        self.assertLess(metadata['graph_node_current_closure_relative'],1e-14)
        self.assertAlmostEqual(metadata['external_return_current_A'],5.,places=14)
        self.assertTrue(metadata['external_current_return_path_included'])
        self.assertFalse(metadata['current_projection_applied'])
        self.assertTrue(np.any(self.currents['r']!=0))
        self.assertGreater(np.ptp(self.currents['theta']),0)
        # Interior angular seam connects to the same physical right-hand node
        # using an unwrapped increasing angle, never a spurious -2pi segment.
        for face,path in zip(self.graph.face_indices,self.graph.paths[:-1]):
            if self.faces.axis[face]==1:
                delta=np.diff(path.vertices[:,1])
                self.assertTrue(np.all(delta>0))
                self.assertAlmostEqual(float(delta.sum()),self.mesh.dtheta_rad,places=14)

    def test_nonconservative_and_unrouted_currents_are_rejected(self):
        bad={k:v.copy() for k,v in self.currents.items()}
        bad['z'][0,0,1]+=.01
        with self.assertRaisesRegex(ValueError,'conservative'):
            self.graph.field(bad)
        bad={k:v.copy() for k,v in self.currents.items()}
        bad['r'][0,0,0]=1e-20
        with self.assertRaisesRegex(ValueError,'wall return routing'):
            self.graph.field(bad)

    def test_cached_response_matches_direct_quadrature_and_scales(self):
        targets=np.array([[.04,.3,.034],[.062,2.2,.056],[.01,5.1,.0]])
        direct=self.graph.field(self.currents,targets)
        cached=self.graph.field(self.currents,targets,cache_response=True)
        np.testing.assert_allclose(cached.magnetic_rtheta_z_T,direct.magnetic_rtheta_z_T,rtol=2e-13,atol=1e-18)
        np.testing.assert_allclose(cached.vector_potential_rtheta_z_T_m,direct.vector_potential_rtheta_z_T_m,rtol=2e-13,atol=1e-19)
        doubled=self.graph.field({k:2*v for k,v in self.currents.items()},targets,cache_response=True)
        np.testing.assert_allclose(doubled.magnetic_rtheta_z_T,2*cached.magnetic_rtheta_z_T,rtol=1e-14)
        self.assertGreater(cached.metadata['response_cache_bytes'],0)

    def test_full_ring_has_analytic_regularized_axis_field(self):
        current={k:np.zeros(v) for k,v in self.faces.shapes.items()}
        current['theta'][0,:,1]=2.3
        r=self.mesh.r_centers_m[0];z=self.mesh.z_centers_m[1]+.02
        field=self.graph.field(current,np.array([[0.,.4,z]])).magnetic_rtheta_z_T[0]
        expected=MU0*2.3*r*r/(2*(r*r+self.graph.regularization_radius_m**2)**1.5)
        np.testing.assert_allclose(field,[0.,0.,expected],rtol=2e-14,atol=1e-18)

    def test_normal_face_api_and_zero_current(self):
        target=CylindricalMesh(2,3,3,.01,.08,.07)
        cells,normal=self.graph.field_with_faces(self.currents,target)
        self.assertEqual(cells.magnetic_rtheta_z_T.shape,target.shape+(3,))
        # Cached face values equal an uncached Stokes evaluation of A on the edges.
        direct=stokes_source_faces(target,lambda p,axis:
            self.graph.field(self.currents,p).vector_potential_rtheta_z_T_m[...,axis])
        for key in direct:
            np.testing.assert_allclose(normal[key],direct[key],rtol=3e-13,atol=1e-18)
        zero=self.graph.field({k:np.zeros_like(v) for k,v in self.currents.items()})
        np.testing.assert_array_equal(zero.magnetic_rtheta_z_T,0.)

    def test_coaxial_query_deduplication_preserves_source(self):
        coil=CircularWinding(.09,.015,15,wire_radius_m=.0004)
        source=winding_source_fields(self.mesh,[coil],[2.])
        direct,_=fields_from_currents([coil],[2.],self.mesh.centers)
        np.testing.assert_allclose(source.magnetic_rtheta_z_T,direct,rtol=0,atol=0)
        direct=stokes_source_faces(self.mesh,lambda p,axis:
            fields_from_currents([coil],[2.],p.reshape(-1,3))[1][:,axis].reshape(p.shape[:-1]))
        for key in direct:
            np.testing.assert_allclose(source.face_normal_B_T[key],direct[key],rtol=0,atol=0)


if __name__=='__main__':
    unittest.main()
