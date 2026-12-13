"""Optional JAX residual CNN on native (r, theta, z) arrays.

The CNN proposes a scalar correction. It is not a physical field solver and
does not certify continuity, energy, spatial convergence, or a training domain.
Only theta is padded periodically. Zero latent padding in r and z is a neural
network convention, not a substitute for wall/electrode boundary conditions.
The calling feature/physics layer must provide and enforce those conditions.

JAX is loaded lazily, so importing this module does not add a mandatory runtime
dependency. All model arrays use float32 even if another JAX backend enables
float64 globally. The accepted physical solver remains independent of this
precision. No Flax, Optax, pickle, or remote model dependency is required.
"""
from dataclasses import asdict, dataclass
from pathlib import Path
import hashlib
import json
import time
import numpy as np


MODEL_FORMAT = 'hallcyl.cylindrical_residual_cnn'
MODEL_FORMAT_VERSION = 1


def _load_jax():
    try:
        import jax
        import jax.numpy as jnp
    except ImportError as exc:
        raise ImportError('Optional CNN backend requires JAX; install the project [jax] extra.') from exc
    return jax, jnp


def _plain(value):
    """JSON-safe metadata; reject nonfinite values rather than serializing NaN."""
    def convert(x):
        if isinstance(x, np.ndarray): return x.tolist()
        if isinstance(x, np.generic): return x.item()
        raise TypeError(f'Metadata value {type(x).__name__} is not JSON serializable')
    return json.loads(json.dumps(value, default=convert, allow_nan=False))


def _same(a, b):
    return json.dumps(_plain(a), sort_keys=True, separators=(',', ':')) == json.dumps(_plain(b), sort_keys=True, separators=(',', ':'))


def _positive_integer(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f'{name} must be a positive integer')
    return int(value)


@dataclass(frozen=True)
class CNNConfig:
    width: int = 16
    blocks: int = 4
    seed: int = 197
    residual_scale: float = 0.25

    def validate(self):
        _positive_integer(self.width, 'width')
        _positive_integer(self.blocks, 'blocks')
        if isinstance(self.seed, (bool, np.bool_)) or not isinstance(self.seed, (int, np.integer)) or not 0 <= self.seed < 2**32:
            raise ValueError('seed must be an integer in [0, 2**32)')
        if not np.isfinite(self.residual_scale) or not 0 < self.residual_scale <= 1:
            raise ValueError('residual_scale must be finite in (0,1]')
        return self


def cylindrical_convolution(inputs, kernel, bias=None):
    """Differentiable 3D correlation with periodic theta and zero latent r/z.

    Arrays are NDHWC with D=r, H=theta and W=z. Kernel spatial sizes must be
    positive and odd. Geometry-aware features do not make this operation a
    metric-correct derivative or a physical vector average.
    """
    jax, jnp = _load_jax()
    if inputs.ndim != 5 or kernel.ndim != 5:
        raise ValueError('Convolution arrays must have five dimensions')
    kr, kt, kz = kernel.shape[:3]
    if any(k < 1 or k % 2 != 1 for k in (kr, kt, kz)):
        raise ValueError('Convolution kernel spatial dimensions must be positive and odd')
    if inputs.shape[-1] != kernel.shape[-2]:
        raise ValueError('Convolution channel count mismatch')
    pr, pt, pz = kr//2, kt//2, kz//2
    x = inputs
    if pt:
        # take(..., mode='wrap') also handles a kernel wider than theta.
        indices = jnp.arange(-pt, x.shape[2]+pt)
        x = jnp.take(x, indices, axis=2, mode='wrap')
    if pr or pz:
        x = jnp.pad(x, ((0,0), (pr,pr), (0,0), (pz,pz), (0,0)))
    result = jax.lax.conv_general_dilated(
        x, kernel, window_strides=(1,1,1), padding='VALID',
        dimension_numbers=('NDHWC','DHWIO','NDHWC'))
    if bias is not None: result = result + bias
    return result


def _parameter_shapes(config, channels):
    w = config.width
    shapes = {'stem_kernel': (1,1,1,channels,w), 'stem_bias': (w,),
              'head_kernel': (1,1,1,w,1), 'head_bias': (1,)}
    for i in range(config.blocks):
        shapes[f'block_{i:03d}_theta_z_kernel'] = (1,3,3,w,w)
        shapes[f'block_{i:03d}_theta_z_bias'] = (w,)
        shapes[f'block_{i:03d}_radial_kernel'] = (3,1,1,w,w)
        shapes[f'block_{i:03d}_radial_bias'] = (w,)
    return shapes


def _forward(params, normalized_features, config):
    jax, jnp = _load_jax()
    h = cylindrical_convolution(normalized_features, params['stem_kernel'], params['stem_bias'])
    scale = jnp.asarray(config.residual_scale, dtype=jnp.float32)
    for i in range(config.blocks):
        prefix = f'block_{i:03d}_'
        residual = cylindrical_convolution(jax.nn.silu(h), params[prefix+'theta_z_kernel'], params[prefix+'theta_z_bias'])
        residual = cylindrical_convolution(jax.nn.silu(residual), params[prefix+'radial_kernel'], params[prefix+'radial_bias'])
        h = h + scale*residual
    return cylindrical_convolution(jax.nn.silu(h), params['head_kernel'], params['head_bias'])[...,0]


class CylindricalResidualCNN:
    """Auditable scalar residual model with train-only channel normalization.

    ``fit`` and ``predict`` use arrays [batch,nr,ntheta,nz,features]. Targets and
    predictions are [batch,nr,ntheta,nz] in the caller's target units. For a
    voltage-correction model, use targets in volts and target_scale=100.

    Supplied inference/load contracts must exactly match the saved contracts.
    Bare positional arrays cannot reveal their physical units or column order;
    deployment must pass the feature and geometry/operator context explicitly.
    The surrounding application is responsible for its operating-domain gate.
    """
    def __init__(self, config=None, *, feature_names=None, feature_units=None,
                 geometry_contract=None, operator_contract=None, metadata=None):
        self.config = (CNNConfig() if config is None else config).validate()
        self.feature_names = None if feature_names is None else list(feature_names)
        self.feature_units = None if feature_units is None else list(feature_units)
        if self.feature_names is not None:
            self._validate_schema(self.feature_names, self.feature_units)
        elif self.feature_units is not None:
            raise ValueError('feature_units require feature_names')
        self.geometry_contract = _plain({} if geometry_contract is None else geometry_contract)
        self.operator_contract = _plain({} if operator_contract is None else operator_contract)
        if not isinstance(self.geometry_contract, dict) or not isinstance(self.operator_contract, dict):
            raise ValueError('Geometry and operator contracts must be dictionaries')
        self.metadata = _plain({} if metadata is None else metadata)
        if not isinstance(self.metadata, dict): raise ValueError('metadata must be a dictionary')
        self.spatial_shape = None
        self.params = None
        self.input_mean = None
        self.input_scale = None
        self.target_scale = 1.0
        self.training_report = None
        self._compiled_predict = None

    @staticmethod
    def _validate_schema(names, units):
        if not names or any(not isinstance(n,str) or not n for n in names) or len(set(names)) != len(names):
            raise ValueError('Feature names must be unique nonempty strings')
        if units is None or len(units) != len(names) or any(not isinstance(u,str) or not u for u in units):
            raise ValueError('Every feature must have a declared nonempty unit string')

    @property
    def parameter_count(self):
        if self.feature_names is None: return 0
        return int(sum(np.prod(s) for s in _parameter_shapes(self.config,len(self.feature_names)).values()))

    def validate_context(self, *, feature_names=None, feature_units=None,
                         geometry_contract=None, operator_contract=None):
        checks = [('feature schema', self.feature_names, feature_names),
                  ('feature units', self.feature_units, feature_units),
                  ('geometry contract', self.geometry_contract, geometry_contract),
                  ('operator contract', self.operator_contract, operator_contract)]
        for label, saved, supplied in checks:
            if supplied is not None and not _same(saved, supplied):
                raise ValueError(f'CNN {label} mismatch')
        return True

    def initialize(self, spatial_shape):
        if self.feature_names is None:
            raise ValueError('Declare feature names and units before initialization')
        shape = tuple(_positive_integer(n, 'spatial size') for n in spatial_shape)
        if len(shape) != 3: raise ValueError('Spatial shape must be (nr,ntheta,nz)')
        for key in ('mesh_shape', 'shape'):
            if key in self.geometry_contract and tuple(self.geometry_contract[key]) != shape:
                raise ValueError('CNN geometry contract shape mismatch')
        self.spatial_shape = shape
        rng = np.random.default_rng(self.config.seed)
        params = {}
        for name, pshape in _parameter_shapes(self.config,len(self.feature_names)).items():
            if name.endswith('_bias') or name == 'head_kernel':
                params[name] = np.zeros(pshape, dtype=np.float32)
            else:
                fanin = int(np.prod(pshape[:-1]))
                params[name] = (rng.standard_normal(pshape)*np.sqrt(2/fanin)).astype(np.float32)
        self.params = params
        self.input_mean = np.zeros(len(self.feature_names),dtype=np.float32)
        self.input_scale = np.ones(len(self.feature_names),dtype=np.float32)
        self.target_scale = 1.0
        self._compiled_predict = None
        return self

    def _checked_features(self, features):
        x = np.asarray(features)
        if x.ndim != 5 or x.shape[0] < 1 or any(s < 1 for s in x.shape[1:]):
            raise ValueError('CNN features require nonempty [batch,r,theta,z,channels] shape')
        if self.feature_names is not None and x.shape[-1] != len(self.feature_names):
            raise ValueError('CNN feature schema channel count mismatch')
        if self.spatial_shape is not None and tuple(x.shape[1:4]) != self.spatial_shape:
            raise ValueError('CNN spatial shape mismatch; mesh transfer requires separate validation')
        if not np.issubdtype(x.dtype, np.number) or np.issubdtype(x.dtype,np.complexfloating) or not np.all(np.isfinite(x)):
            raise ValueError('CNN features must be finite real numbers')
        x32 = x.astype(np.float32)
        if not np.all(np.isfinite(x32)): raise ValueError('CNN features overflow float32')
        return x32

    def _validate_state(self):
        if self.params is None or self.spatial_shape is None:
            raise ValueError('CNN must be initialized or fitted before inference')
        expected = _parameter_shapes(self.config,len(self.feature_names))
        if set(self.params) != set(expected): raise ValueError('CNN parameter names mismatch')
        for name, shape in expected.items():
            a = np.asarray(self.params[name])
            if a.shape != shape or a.dtype != np.dtype('float32') or not np.all(np.isfinite(a)):
                raise ValueError(f'Invalid CNN parameter shape/dtype/values: {name}')
        for label, a in [('input_mean',self.input_mean),('input_scale',self.input_scale)]:
            a = np.asarray(a)
            if a.shape != (len(self.feature_names),) or a.dtype != np.dtype('float32') or not np.all(np.isfinite(a)):
                raise ValueError(f'Invalid CNN {label}')
        if np.any(self.input_scale <= 0) or not np.isfinite(self.target_scale) or self.target_scale <= 0:
            raise ValueError('CNN normalization scales must be finite and positive')

    def predict(self, features, *, feature_names=None, feature_units=None,
                geometry_contract=None, operator_contract=None):
        self.validate_context(feature_names=feature_names, feature_units=feature_units,
                              geometry_contract=geometry_contract, operator_contract=operator_contract)
        self._validate_state()
        x = self._checked_features(features)
        normalized = (x-self.input_mean)/self.input_scale
        if not np.all(np.isfinite(normalized)): raise ValueError('CNN normalization produced nonfinite features')
        jax, jnp = _load_jax()
        if self._compiled_predict is None:
            self._compiled_predict = jax.jit(lambda p,a: _forward(p,a,self.config))
        result = self._compiled_predict(self.params,jnp.asarray(normalized,dtype=jnp.float32))
        result.block_until_ready()
        result = np.asarray(result,dtype=np.float32)*np.float32(self.target_scale)
        if not np.all(np.isfinite(result)): raise RuntimeError('CNN produced nonfinite correction')
        return result

    def fit(self, train_X, train_y, validation_X, validation_y, cell_volumes, *,
            epochs=200, batch_size=8, learning_rate=1e-3, seed=197, patience=40,
            normalize_features=True, target_scale=1.0, training_groups=None,
            validation_groups=None, gradient_clip_norm=5.0, progress=None, log_every=10):
        """Fit actual convolution weights with JAX autodiff and Adam.

        Validation selects the best epoch; no final-test data are accepted by
        this API. Group labels, when supplied, must be disjoint. The model does
        not infer that neighboring samples constitute independent experiments.
        Training-only volume-weighted channel statistics are stored unchanged
        for all later validation and inference. Targets retain their declared
        physical units through target_scale.
        """
        started = time.perf_counter()
        epochs = _positive_integer(epochs,'epochs'); batch_size = _positive_integer(batch_size,'batch_size')
        patience = _positive_integer(patience,'patience'); log_every = _positive_integer(log_every,'log_every')
        for value, name in [(learning_rate,'learning_rate'),(target_scale,'target_scale'),(gradient_clip_norm,'gradient_clip_norm')]:
            if not np.isfinite(value) or value <= 0: raise ValueError(f'{name} must be finite and positive')
        if not isinstance(normalize_features,(bool,np.bool_)): raise ValueError('normalize_features must be boolean')
        if progress is not None and not callable(progress): raise ValueError('progress must be callable')
        raw_train = np.asarray(train_X)
        if self.feature_names is None:
            if raw_train.ndim != 5: raise ValueError('Expected five-dimensional training features')
            self.feature_names = [f'feature_{i}' for i in range(raw_train.shape[-1])]
            self.feature_units = ['declared_dimensionless']*len(self.feature_names)
        self._validate_schema(self.feature_names,self.feature_units)
        self.initialize(raw_train.shape[1:4])
        tx = self._checked_features(train_X); vx = self._checked_features(validation_X)
        ty = np.asarray(train_y,dtype=np.float32); vy = np.asarray(validation_y,dtype=np.float32)
        if ty.shape != tx.shape[:-1] or vy.shape != vx.shape[:-1] or not np.all(np.isfinite(ty)) or not np.all(np.isfinite(vy)):
            raise ValueError('Targets must be finite and match each feature batch spatial shape')
        volume = np.asarray(cell_volumes,dtype=np.float64)
        if volume.shape != self.spatial_shape or not np.all(np.isfinite(volume)) or np.any(volume<=0):
            raise ValueError('Cell volumes must be finite, positive, and match the spatial mesh')
        volume = volume/float(np.sum(volume))
        groups_checked = False
        if (training_groups is None) != (validation_groups is None):
            raise ValueError('Provide both training and validation group labels')
        train_group_count = val_group_count = None
        if training_groups is not None:
            if len(training_groups)!=len(tx) or len(validation_groups)!=len(vx):
                raise ValueError('Group labels must have one entry per sample')
            tg={json.dumps(_plain(g),sort_keys=True) for g in training_groups}
            vg={json.dumps(_plain(g),sort_keys=True) for g in validation_groups}
            if tg & vg: raise ValueError('Training and validation groups overlap')
            groups_checked=True; train_group_count=len(tg); val_group_count=len(vg)
        if normalize_features:
            weights = volume[None,...,None]
            mean = np.sum(tx.astype(np.float64)*weights,axis=(0,1,2,3))/len(tx)
            variance = np.sum((tx.astype(np.float64)-mean)**2*weights,axis=(0,1,2,3))/len(tx)
            scale = np.sqrt(np.maximum(variance,0))
            # Exactly/near-constant channels remain centered without amplifying
            # roundoff. This threshold is declared, independent of validation.
            scale = np.where(scale<1e-6,1.,scale)
            self.input_mean=mean.astype(np.float32); self.input_scale=scale.astype(np.float32)
        self.target_scale=float(target_scale)
        tx=((tx-self.input_mean)/self.input_scale).astype(np.float32)
        vx=((vx-self.input_mean)/self.input_scale).astype(np.float32)
        ty=ty/np.float32(target_scale); vy=vy/np.float32(target_scale)
        if not all(np.all(np.isfinite(a)) for a in (tx,vx,ty,vy)):
            raise ValueError('Training normalization produced nonfinite arrays')
        normalization_seconds=time.perf_counter()-started
        jax,jnp=_load_jax()
        params=jax.tree_util.tree_map(lambda a:jnp.asarray(a,dtype=jnp.float32),self.params)
        first_moment=jax.tree_util.tree_map(jnp.zeros_like,params)
        second_moment=jax.tree_util.tree_map(jnp.zeros_like,params)
        weights_jax=jnp.asarray(volume,dtype=jnp.float32)
        config=self.config

        def loss_fn(p,x,y,mask):
            error=_forward(p,x,config)-y
            per_sample=jnp.sum(error*error*weights_jax[None,...],axis=(1,2,3))
            return jnp.sum(per_sample*mask)/jnp.maximum(jnp.sum(mask),jnp.asarray(1.,jnp.float32))

        @jax.jit
        def update(p,m,v,x,y,mask,step):
            value,grads=jax.value_and_grad(loss_fn)(p,x,y,mask)
            norm=jnp.sqrt(sum(jnp.sum(g*g) for g in jax.tree_util.tree_leaves(grads)))
            multiplier=jnp.minimum(jnp.asarray(1.,jnp.float32),jnp.asarray(gradient_clip_norm,jnp.float32)/jnp.maximum(norm,jnp.asarray(1e-30,jnp.float32)))
            grads=jax.tree_util.tree_map(lambda g:g*multiplier,grads)
            b1=jnp.asarray(.9,jnp.float32); b2=jnp.asarray(.999,jnp.float32)
            m=jax.tree_util.tree_map(lambda old,g:b1*old+(1-b1)*g,m,grads)
            v=jax.tree_util.tree_map(lambda old,g:b2*old+(1-b2)*g*g,v,grads)
            lr=jnp.asarray(learning_rate,jnp.float32)
            p=jax.tree_util.tree_map(lambda a,mm,vv:a-lr*(mm/(1-b1**step))/(jnp.sqrt(vv/(1-b2**step))+jnp.asarray(1e-8,jnp.float32)),p,m,v)
            return p,m,v,value,norm

        evaluate=jax.jit(loss_fn)
        txj=jnp.asarray(tx,dtype=jnp.float32); tyj=jnp.asarray(ty,dtype=jnp.float32)
        vxj=jnp.asarray(vx,dtype=jnp.float32); vyj=jnp.asarray(vy,dtype=jnp.float32)
        train_mask=jnp.ones((len(tx),),dtype=jnp.float32); val_mask=jnp.ones((len(vx),),dtype=jnp.float32)
        evaluation_start=time.perf_counter()
        initial_train=float(evaluate(params,txj,tyj,train_mask))
        initial_val=float(evaluate(params,vxj,vyj,val_mask))
        initial_evaluation_seconds=time.perf_counter()-evaluation_start
        best_loss=initial_val;best_epoch=0
        best_params=jax.tree_util.tree_map(lambda a:np.asarray(a).copy(),params)
        history=[{'epoch':0,'training_loss_normalized':initial_train,
                  'validation_loss_normalized':initial_val,'elapsed_seconds':time.perf_counter()-started}]
        if progress is not None:progress({**history[-1],'best_epoch':best_epoch})
        rng=np.random.default_rng(seed);step=0;first_update_seconds=None;max_gradient=0.
        for epoch in range(1,epochs+1):
            permutation=rng.permutation(len(tx))
            for start in range(0,len(tx),batch_size):
                selected=permutation[start:start+batch_size]
                valid_count=len(selected)
                mask=np.zeros(batch_size,dtype=np.float32);mask[:valid_count]=1.
                if valid_count<batch_size:
                    selected=np.r_[selected,np.resize(permutation,batch_size-valid_count)]
                t0=time.perf_counter();step+=1
                params,first_moment,second_moment,batch_loss,gradient_norm=update(
                    params,first_moment,second_moment,txj[selected],tyj[selected],
                    jnp.asarray(mask),jnp.asarray(step,dtype=jnp.int32))
                batch_loss.block_until_ready()
                if first_update_seconds is None:first_update_seconds=time.perf_counter()-t0
                batch_value=float(batch_loss);gradient_value=float(gradient_norm)
                if not np.isfinite(batch_value) or not np.isfinite(gradient_value):
                    raise RuntimeError('CNN training produced a nonfinite loss/gradient')
                max_gradient=max(max_gradient,gradient_value)
            train_loss=float(evaluate(params,txj,tyj,train_mask))
            val_loss=float(evaluate(params,vxj,vyj,val_mask))
            if not np.isfinite(train_loss) or not np.isfinite(val_loss):
                raise RuntimeError('CNN training produced a nonfinite evaluation')
            if val_loss<best_loss:
                best_loss=val_loss;best_epoch=epoch
                best_params=jax.tree_util.tree_map(lambda a:np.asarray(a).copy(),params)
            row={'epoch':epoch,'training_loss_normalized':train_loss,
                 'validation_loss_normalized':val_loss,'elapsed_seconds':time.perf_counter()-started}
            history.append(row)
            stopping=epoch-best_epoch>=patience
            if progress is not None and (epoch%log_every==0 or stopping or epoch==epochs):
                progress({**row,'best_epoch':best_epoch})
            if stopping:break
        self.params=best_params;self._compiled_predict=None
        self._validate_state()
        restored_train=float(evaluate(self.params,txj,tyj,train_mask))
        restored_val=float(evaluate(self.params,vxj,vyj,val_mask))
        report={
            'architecture':'factorized full-3D cylindrical residual CNN; angular circular padding only',
            'config':asdict(self.config),'parameter_count':self.parameter_count,
            'spatial_shape':list(self.spatial_shape),'feature_names':self.feature_names,
            'feature_units':self.feature_units,'dtype':'float32','target_scale':self.target_scale,
            'training_samples':len(tx),'validation_samples':len(vx),
            'group_split_checked':groups_checked,'training_group_count':train_group_count,
            'validation_group_count':val_group_count,'normalization':'training-only volume-weighted channel mean/std' if normalize_features else 'caller-declared fixed feature scaling; no learned normalization',
            'normalization_min_std':1e-6,'loss':'sample-average cylindrical-volume-weighted mean squared error divided by target_scale squared',
            'initial_training_loss_normalized':initial_train,'initial_validation_loss_normalized':initial_val,
            'best_epoch':best_epoch,'epochs_completed':history[-1]['epoch'],'optimizer_updates':step,
            'restored_training_loss_normalized':restored_train,'restored_validation_loss_normalized':restored_val,
            'best_validation_loss_normalized':best_loss,'early_stopped':history[-1]['epoch']<epochs,
            'training_seed':int(seed),'initialization_seed':int(self.config.seed),
            'batch_size':batch_size,'learning_rate':float(learning_rate),'patience':patience,
            'gradient_clip_norm':float(gradient_clip_norm),'maximum_unclipped_gradient_norm':max_gradient,
            'optimizer':'Adam beta1=0.9 beta2=0.999 epsilon=1e-8; global gradient-norm clipping',
            'timing_seconds':{'total_fit':time.perf_counter()-started,
                'normalization_and_validation':normalization_seconds,
                'initial_evaluation_compilation_and_execution':initial_evaluation_seconds,
                'first_update_compilation_and_execution':first_update_seconds},
            'environment':{'jax_version':jax.__version__,'jax_backend':jax.default_backend(),
                'devices':[str(d) for d in jax.devices()]},
            'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'history':history,'test_data_used':False,
            'scope':'Learned correction proposal only. Accuracy and speed require an independent physical-solver benchmark.'}
        self.training_report=_plain(report)
        return self.training_report

    def save(self, directory, *, metadata=None):
        """Save all inference parameters and normalization without pickle."""
        self._validate_state()
        if metadata is not None:
            addition=_plain(metadata)
            if not isinstance(addition,dict):raise ValueError('metadata must be a dictionary')
            self.metadata.update(addition)
        out=Path(directory);out.mkdir(parents=True,exist_ok=True)
        weights=out/'weights.npz'
        arrays={name:np.asarray(value,dtype=np.float32) for name,value in self.params.items()}
        arrays['input_mean']=self.input_mean;arrays['input_scale']=self.input_scale
        np.savez_compressed(weights,**arrays)
        description={
            'format':MODEL_FORMAT,'format_version':MODEL_FORMAT_VERSION,
            'config':asdict(self.config),'feature_names':self.feature_names,'feature_units':self.feature_units,
            'spatial_shape':list(self.spatial_shape),'geometry_contract':self.geometry_contract,
            'operator_contract':self.operator_contract,'target_scale':self.target_scale,
            'parameter_count':self.parameter_count,'dtype':'float32',
            'array_shapes':{k:list(v.shape) for k,v in arrays.items()},
            'weights_file':'weights.npz','weights_sha256':hashlib.sha256(weights.read_bytes()).hexdigest(),
            'metadata':self.metadata,'training_report':self.training_report,
            'padding':{'theta':'periodic','r':'zero latent padding','z':'zero latent padding'},
            'physical_constraints_enforced_by_cnn':False,
            'inference_domain_gate':'application responsibility; supplied contracts are checked, not an uncertainty certificate'}
        (out/'model.json').write_text(json.dumps(_plain(description),indent=2,allow_nan=False)+'\n')
        return out

    @classmethod
    def load(cls, directory, *, expected_feature_names=None, expected_feature_units=None,
             expected_geometry_contract=None, expected_operator_contract=None):
        out=Path(directory)
        try: description=json.loads((out/'model.json').read_text())
        except (OSError,json.JSONDecodeError) as exc: raise ValueError('Cannot read CNN model metadata') from exc
        if not isinstance(description,dict) or description.get('format')!=MODEL_FORMAT or description.get('format_version')!=MODEL_FORMAT_VERSION:
            raise ValueError('Unsupported CNN model format/version')
        if description.get('weights_file')!='weights.npz' or description.get('dtype')!='float32':
            raise ValueError('Invalid CNN weights filename/dtype')
        try:
            config=CNNConfig(**description['config']).validate()
            model=cls(config,feature_names=description['feature_names'],feature_units=description['feature_units'],
                      geometry_contract=description['geometry_contract'],operator_contract=description['operator_contract'],
                      metadata=description['metadata'])
            model.initialize(description['spatial_shape'])
        except (KeyError,TypeError,ValueError) as exc: raise ValueError('Invalid CNN architecture/schema/geometry metadata') from exc
        model.validate_context(feature_names=expected_feature_names,feature_units=expected_feature_units,
                               geometry_contract=expected_geometry_contract,operator_contract=expected_operator_contract)
        weights=out/'weights.npz'
        if not weights.is_file() or hashlib.sha256(weights.read_bytes()).hexdigest()!=description.get('weights_sha256'):
            raise ValueError('CNN weights hash mismatch')
        expected=_parameter_shapes(config,len(model.feature_names))
        expected['input_mean']=expected['input_scale']=(len(model.feature_names),)
        if description.get('array_shapes')!={k:list(v) for k,v in expected.items()}:
            raise ValueError('CNN declared parameter shapes mismatch')
        try:
            with np.load(weights,allow_pickle=False) as archive:
                if set(archive.files)!=set(expected):raise ValueError('CNN parameter names mismatch')
                arrays={k:np.asarray(archive[k]).copy() for k in archive.files}
        except (OSError,TypeError) as exc:raise ValueError('Cannot read safe CNN parameter arrays') from exc
        for name,shape in expected.items():
            a=arrays[name]
            if a.shape!=shape or a.dtype!=np.dtype('float32') or not np.all(np.isfinite(a)):
                raise ValueError(f'Invalid CNN parameter shape/dtype/values: {name}')
        model.input_mean=arrays.pop('input_mean');model.input_scale=arrays.pop('input_scale')
        model.params=arrays
        try:model.target_scale=float(description['target_scale'])
        except (KeyError,TypeError,ValueError) as exc:raise ValueError('Invalid CNN target scale') from exc
        if description.get('parameter_count')!=model.parameter_count:raise ValueError('CNN parameter count mismatch')
        model.training_report=_plain(description.get('training_report'))
        model._compiled_predict=None;model._validate_state()
        return model
