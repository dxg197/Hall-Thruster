"""Meaningful numerical/model-contract checks for the optional CNN."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

from hallcyl.cnn import CNNConfig, CylindricalResidualCNN, cylindrical_convolution

JAX_AVAILABLE = importlib.util.find_spec('jax') is not None


def model(width=4, blocks=1):
    return CylindricalResidualCNN(
        CNNConfig(width=width,blocks=blocks,seed=19),
        feature_names=['density_feature','field_feature'],
        feature_units=['dimensionless','dimensionless'],
        geometry_contract={'mesh_shape':[2,8,3],'coordinate_system':'r,theta,z'},
        operator_contract={'identity':'analytic-convolution-test-v1'})


class CNNContractTests(unittest.TestCase):
    def test_invalid_architecture_and_schema_rejected_without_jax(self):
        for config in [CNNConfig(width=0),CNNConfig(blocks=True),CNNConfig(residual_scale=np.nan)]:
            with self.assertRaises(ValueError):config.validate()
        with self.assertRaisesRegex(ValueError,'unique'):
            CylindricalResidualCNN(feature_names=['x','x'],feature_units=['m','m'])
        with self.assertRaisesRegex(ValueError,'unit'):
            CylindricalResidualCNN(feature_names=['x'],feature_units=[''])

    def test_contract_and_input_guards_are_explicit(self):
        m=model().initialize((2,8,3))
        with self.assertRaisesRegex(ValueError,'feature schema mismatch'):
            m.validate_context(feature_names=list(reversed(m.feature_names)))
        with self.assertRaisesRegex(ValueError,'units mismatch'):
            m.validate_context(feature_units=['m','m'])
        with self.assertRaisesRegex(ValueError,'geometry contract mismatch'):
            m.validate_context(geometry_contract={'mesh_shape':[4,8,3]})
        with self.assertRaisesRegex(ValueError,'operator contract mismatch'):
            m.validate_context(operator_contract={'identity':'another-operator'})
        with self.assertRaisesRegex(ValueError,'spatial shape mismatch'):
            m.predict(np.zeros((1,3,8,3,2)))
        with self.assertRaisesRegex(ValueError,'finite'):
            m.predict(np.full((1,2,8,3,2),np.nan))

    def test_safe_serialization_detects_hash_and_parameter_corruption(self):
        m=model().initialize((2,8,3))
        with tempfile.TemporaryDirectory() as directory:
            m.save(directory,metadata={'provenance':'analytic test only'})
            path=Path(directory)
            with self.assertRaisesRegex(ValueError,'operator contract mismatch'):
                CylindricalResidualCNN.load(path,expected_operator_contract={'identity':'wrong'})
            weights=path/'weights.npz';payload=bytearray(weights.read_bytes());payload[-8]^=1
            weights.write_bytes(payload)
            with self.assertRaisesRegex(ValueError,'hash mismatch'):CylindricalResidualCNN.load(path)
            m.save(directory)
            with np.load(weights,allow_pickle=False) as archive:
                arrays={n:archive[n].copy() for n in archive.files}
            arrays['head_bias']=np.array([np.nan],dtype=np.float32)
            np.savez_compressed(weights,**arrays)
            desc=json.loads((path/'model.json').read_text())
            desc['weights_sha256']=hashlib.sha256(weights.read_bytes()).hexdigest()
            (path/'model.json').write_text(json.dumps(desc))
            with self.assertRaisesRegex(ValueError,'values'):CylindricalResidualCNN.load(path)


@unittest.skipUnless(JAX_AVAILABLE,'Optional JAX backend is not installed')
class CNNNumericalTests(unittest.TestCase):
    def test_theta_wraps_but_radial_and_axial_latent_edges_do_not(self):
        import jax.numpy as jnp
        # A theta impulse at the last angular cell contributes to the first.
        a=np.zeros((1,2,8,3,1),dtype=np.float32);a[0,0,-1,0,0]=1.
        theta=np.asarray(cylindrical_convolution(jnp.asarray(a),jnp.ones((1,3,1,1,1),dtype=jnp.float32)))
        self.assertEqual(float(theta[0,0,0,0,0]),1.)
        # Radial last-to-first and axial last-to-first must never wrap.
        b=np.zeros((1,3,8,4,1),dtype=np.float32);b[0,-1,0,-1,0]=1.
        radial=np.asarray(cylindrical_convolution(jnp.asarray(b),jnp.ones((3,1,1,1,1),dtype=jnp.float32)))
        axial=np.asarray(cylindrical_convolution(jnp.asarray(b),jnp.ones((1,1,3,1,1),dtype=jnp.float32)))
        self.assertEqual(float(radial[0,0,0,-1,0]),0.)
        self.assertEqual(float(axial[0,-1,0,0,0]),0.)

    def test_zero_head_is_identity_proposal_and_gradients_are_finite(self):
        import jax
        import jax.numpy as jnp
        from hallcyl.cnn import _forward
        m=model().initialize((2,8,3))
        x=np.random.default_rng(4).normal(size=(2,2,8,3,2)).astype(np.float32)
        correction=m.predict(x)
        np.testing.assert_array_equal(correction,np.zeros(x.shape[:-1],dtype=np.float32))
        gradient=jax.grad(lambda p:jnp.mean((_forward(p,jnp.asarray(x),m.config)-1.)**2))(m.params)
        self.assertTrue(all(np.all(np.isfinite(g)) for g in jax.tree_util.tree_leaves(gradient)))
        self.assertGreater(float(np.linalg.norm(np.asarray(gradient['head_bias']))),0)

    def test_native_angular_shift_equivariance_and_model_roundtrip(self):
        m=model().initialize((2,8,3))
        m.params['head_kernel'][:]=np.linspace(-.4,.7,m.config.width,dtype=np.float32).reshape(1,1,1,m.config.width,1)
        x=np.random.default_rng(14).normal(size=(2,2,8,3,2)).astype(np.float32)
        y=m.predict(x)
        shifted=m.predict(np.roll(x,3,axis=2))
        np.testing.assert_allclose(shifted,np.roll(y,3,axis=2),rtol=2e-6,atol=2e-6)
        with tempfile.TemporaryDirectory() as directory:
            m.save(directory)
            reloaded=CylindricalResidualCNN.load(directory,
                expected_feature_names=m.feature_names,expected_feature_units=m.feature_units,
                expected_geometry_contract=m.geometry_contract,expected_operator_contract=m.operator_contract)
            np.testing.assert_array_equal(reloaded.predict(x),y)
            self.assertEqual(reloaded.parameter_count,m.parameter_count)

    def test_actual_training_improves_unseen_manufactured_task_without_val_scaling(self):
        rng=np.random.default_rng(41)
        x=rng.normal(size=(12,2,8,3,2)).astype(np.float32)
        y=(.6*x[...,0]-.3*np.roll(x[...,1],1,axis=2)+.1*x[...,1]).astype(np.float32)
        volumes=np.ones((2,8,3));volumes[1]*=1.5
        m=model(width=6,blocks=1).initialize((2,8,3))
        initial_kernel=m.params['block_000_theta_z_kernel'].copy()
        report=m.fit(x[:8],y[:8],x[8:10],y[8:10],volumes,
            epochs=100,batch_size=4,learning_rate=.005,seed=5,patience=30,
            target_scale=2.,training_groups=list(range(8)),validation_groups=[8,9])
        w=volumes/volumes.sum()
        expected_mean=np.sum(x[:8].astype(float)*w[None,...,None],axis=(0,1,2,3))/8
        np.testing.assert_allclose(m.input_mean,expected_mean,rtol=1e-6,atol=1e-7)
        predicted=m.predict(x[10:])
        error=np.mean(np.sum((predicted-y[10:])**2*w[None,...],axis=(1,2,3)))
        zero=np.mean(np.sum(y[10:]**2*w[None,...],axis=(1,2,3)))
        self.assertLess(error,.55*zero)
        self.assertTrue(report['group_split_checked'])
        self.assertFalse(report['test_data_used'])
        self.assertGreater(report['best_epoch'],0)
        self.assertLess(report['best_validation_loss_normalized'],report['initial_validation_loss_normalized'])
        self.assertGreater(float(np.linalg.norm(m.params['block_000_theta_z_kernel']-initial_kernel)),1e-5)

    def test_group_leakage_is_rejected_before_training(self):
        m=model()
        x=np.zeros((2,2,8,3,2),dtype=np.float32);y=np.zeros(x.shape[:-1],dtype=np.float32)
        with self.assertRaisesRegex(ValueError,'overlap'):
            m.fit(x,y,x,y,np.ones((2,8,3)),epochs=1,training_groups=[0,1],validation_groups=[1,2])


if __name__=='__main__':unittest.main()
