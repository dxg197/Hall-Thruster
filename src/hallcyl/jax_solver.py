"""Optional JAX matrix-free cylindrical Poisson solver.

JAX is imported only when constructing this backend. The native finite-volume
integrated SPD operator is the same physical discretization as fields.py;
there is no Cartesian conversion, sparse-matrix assembly, or SciPy solve here.
The pure potential callable can be transformed with JAX. The checked wrapper
copies the result to NumPy to verify its true residual independently.

CG documentation: https://docs.jax.dev/en/latest/_autosummary/jax.scipy.sparse.linalg.cg.html
CG's info is currently None; convergence is never inferred from that value.
Only the electrostatic potential solve is JAX-based, not the full PIC loop.
"""
from dataclasses import dataclass
from typing import Callable
import numpy as np
from .mesh import CylindricalMesh
from .constants import EPS0


def _load_jax():
    try:
        import jax
        import jax.numpy as jnp
        from jax.scipy.sparse.linalg import cg
    except ImportError as exc:
        raise ImportError("Optional JAX backend is unavailable; install the project's [jax] extra.") from exc
    return jax, jnp, cg


@dataclass(frozen=True)
class JaxPotentialOperators:
    solve_potential: Callable
    apply_operator: Callable
    rhs_from_rho: Callable
    jacobi_diagonal: object
    dtype: str
    rtol: float
    maxiter: int


def make_jax_potential_solver(mesh: CylindricalMesh, inner_potential_V=0.0,
                              outer_potential_V=0.0, *, dtype="float64",
                              rtol=None, maxiter=2000):
    """Construct pure, JIT-compiled potential/operator callables.

    Requesting float64 explicitly enables JAX's global x64 setting. Requesting
    float32 never disables an existing x64 setting; every array in this solver
    still explicitly uses float32. CPU float64 is the accuracy reference.
    Float32 is available for backend experiments, including potential Metal
    work, but selecting it does not establish Metal support or validation.

    solve_potential(rho) returns a JAX array and performs no Python-side
    validation. Use JaxCylindricalPoisson.solve for checked application calls.
    JAX CG differentiates implicitly; derivative accuracy requires convergence
    of both its forward and adjoint solves. This does not make PIC walls or
    particle histories differentiable.
    """
    dtype = np.dtype(dtype)
    if dtype not in [np.dtype("float32"), np.dtype("float64")]:
        raise ValueError("dtype must explicitly be float32 or float64")
    if not np.isfinite(inner_potential_V) or not np.isfinite(outer_potential_V):
        raise ValueError("Radial conductor potentials must be finite")
    if rtol is None:
        rtol = 1e-10 if dtype == np.dtype("float64") else 1e-5
    if not np.isfinite(rtol) or not 0 < rtol < 1:
        raise ValueError("rtol must be finite and lie in (0,1)")
    if isinstance(maxiter, bool) or not isinstance(maxiter, (int, np.integer)) or maxiter < 1:
        raise ValueError("maxiter must be a positive integer")
    jax, jnp, cg = _load_jax()
    if dtype == np.dtype("float64"):
        jax.config.update("jax_enable_x64", True)
    scalar_type = jnp.float64 if dtype == np.dtype("float64") else jnp.float32
    gr = jnp.asarray(mesh.radial_conductances_m[:, None, None], dtype=scalar_type)
    gt = jnp.asarray(mesh.theta_conductances_m[:, None, None], dtype=scalar_type)
    gz = jnp.asarray(mesh.axial_conductances_m[:, None, None], dtype=scalar_type)
    volumes = jnp.asarray(mesh.volumes_m3, dtype=scalar_type)
    diagonal = gr[:-1]+gr[1:]+2*gt+2*gz
    boundary_np = np.zeros(mesh.shape)
    boundary_np[0] = mesh.radial_conductances_m[0]*inner_potential_V
    boundary_np[-1] = mesh.radial_conductances_m[-1]*outer_potential_V
    boundary = jnp.asarray(boundary_np, dtype=scalar_type)
    epsilon = jnp.asarray(EPS0, dtype=scalar_type)

    def apply_operator(potential):
        # Integrated operator A, not V^-1 A: Euclidean symmetry is required
        # by conjugate gradients. Homogeneous wall values belong to A; the
        # prescribed nonzero potentials appear only in the RHS.
        radial_jump = jnp.concatenate([potential[:1], potential[1:]-potential[:-1],
                                       -potential[-1:]], axis=0)
        radial = gr[:-1]*radial_jump[:-1]-gr[1:]*radial_jump[1:]
        theta = gt*(2*potential-jnp.roll(potential, 1, axis=1)-jnp.roll(potential, -1, axis=1))
        axial = gz*(2*potential-jnp.roll(potential, 1, axis=2)-jnp.roll(potential, -1, axis=2))
        return radial+theta+axial

    def rhs_from_rho(rho):
        return jnp.asarray(rho, dtype=scalar_type)*volumes/epsilon+boundary

    def solve_potential(rho):
        rhs = rhs_from_rho(rho)
        potential, _info = cg(apply_operator, rhs, tol=float(rtol), atol=0.0,
                              maxiter=int(maxiter), M=lambda vector: vector/diagonal)
        return potential

    return JaxPotentialOperators(jax.jit(solve_potential), jax.jit(apply_operator),
                                 jax.jit(rhs_from_rho), diagonal, dtype.name,
                                 float(rtol), int(maxiter))


def _numpy_operator(mesh, potential):
    """Independent host evaluation for residual checking in double precision."""
    gr = mesh.radial_conductances_m[:, None, None]
    gt = mesh.theta_conductances_m[:, None, None]
    gz = mesh.axial_conductances_m[:, None, None]
    jumps = np.concatenate([potential[:1], np.diff(potential, axis=0), -potential[-1:]], axis=0)
    return (gr[:-1]*jumps[:-1]-gr[1:]*jumps[1:]
            + gt*(2*potential-np.roll(potential, 1, axis=1)-np.roll(potential, -1, axis=1))
            + gz*(2*potential-np.roll(potential, 1, axis=2)-np.roll(potential, -1, axis=2)))


@dataclass
class JaxPoissonResult:
    potential_V: np.ndarray
    relative_residual: float
    accepted_relative_residual: float
    absolute_gauss_residual_C_m3: float
    relative_gauss_residual: float
    net_charge_C: float
    boundary_flux_C: float
    boundary_flux_minus_charge_C: float
    converged: bool
    metadata: dict


class JaxCylindricalPoisson:
    """Checked potential-only backend; no full-PIC device integration implied."""
    def __init__(self, mesh: CylindricalMesh, inner_potential_V=0.0,
                 outer_potential_V=0.0, *, dtype="float64", rtol=None, maxiter=2000):
        self.mesh = mesh
        self.inner_potential_V = float(inner_potential_V)
        self.outer_potential_V = float(outer_potential_V)
        self.operators = make_jax_potential_solver(mesh, inner_potential_V, outer_potential_V,
                                                  dtype=dtype, rtol=rtol, maxiter=maxiter)
        self.solve_potential_jax = self.operators.solve_potential
        self.apply_operator_jax = self.operators.apply_operator
        self.boundary_source_Vm = np.zeros(mesh.shape)
        self.boundary_source_Vm[0] = mesh.radial_conductances_m[0]*inner_potential_V
        self.boundary_source_Vm[-1] = mesh.radial_conductances_m[-1]*outer_potential_V

    def solve(self, charge_density_C_m3, *, raise_on_nonconvergence=True):
        rho = np.asarray(charge_density_C_m3, dtype=float)
        if rho.shape != self.mesh.shape or not np.all(np.isfinite(rho)):
            raise ValueError(f"Charge density must be finite with shape {self.mesh.shape}")
        potential_device = self.solve_potential_jax(rho)
        potential_device.block_until_ready()
        potential = np.asarray(potential_device).astype(float)
        rhs = rho*self.mesh.volumes_m3/EPS0+self.boundary_source_Vm
        applied = _numpy_operator(self.mesh, potential)
        residual = applied-rhs
        rhs_norm = float(np.linalg.norm(rhs))
        residual_norm = float(np.linalg.norm(residual))
        eps = np.finfo(self.operators.dtype).eps
        # Explicit roundoff allowance is reported, not hidden in CG info.
        allowed = self.operators.rtol*rhs_norm+32*eps*(float(np.linalg.norm(applied))+rhs_norm)
        converged = bool(np.all(np.isfinite(potential)) and residual_norm <= allowed)
        relative = residual_norm/rhs_norm if rhs_norm > 0 else (0.0 if residual_norm == 0 else float("inf"))
        relative_allowed = allowed/rhs_norm if rhs_norm > 0 else 0.0
        if not converged and raise_on_nonconvergence:
            raise RuntimeError(f"JAX CG failed independently checked residual: {relative:.6g} > {relative_allowed:.6g}; increase maxiter or improve conditioning")
        gauss = EPS0*residual/self.mesh.volumes_m3
        effective_density = EPS0*rhs/self.mesh.volumes_m3
        normalizer = max(self.mesh.volume_weighted_l2(rho), self.mesh.volume_weighted_l2(effective_density))
        gauss_relative = self.mesh.volume_weighted_l2(gauss)/normalizer if normalizer > 0 else 0.0
        inner_flux = -self.mesh.radial_conductances_m[0]*(potential[0]-self.inner_potential_V)
        outer_flux = -self.mesh.radial_conductances_m[-1]*(self.outer_potential_V-potential[-1])
        boundary_charge = EPS0*float(np.sum(outer_flux-inner_flux))
        net_charge = self.mesh.integrate(rho)
        jax, _jnp, _cg = _load_jax()
        metadata = {"backend": jax.default_backend(), "jax_version": jax.__version__,
                    "dtype": self.operators.dtype, "device_array_dtype": str(potential_device.dtype),
                    "rtol": self.operators.rtol,
                    "maxiter": self.operators.maxiter, "jax_x64_enabled": bool(jax.config.x64_enabled),
                    "operator": "native cylindrical integrated SPD finite volume; matrix-free",
                    "preconditioner": "inverse Jacobi diagonal", "cg_info_used": False,
                    "residual_check": "independent NumPy float64 operator; CG rtol plus reported 32-epsilon roundoff allowance",
                    "scope": "potential solve only; no claim of full PIC GPU execution or differentiable particle/wall dynamics"}
        return JaxPoissonResult(potential, float(relative), float(relative_allowed),
                                float(np.max(np.abs(gauss))), float(gauss_relative),
                                net_charge, boundary_charge, boundary_charge-net_charge,
                                converged, metadata)
