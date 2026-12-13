"""Conservative cell-centered CIC/TSC in native cylindrical coordinates.

The radial shape clamps at the first/last cell centers. Theta and z wrap
periodically. Physical charge is divided by exact cylindrical cell volumes;
the matching gather is the volume-weighted adjoint of deposition. Quadratic
TSC provides a C1 potential interpolant: its exact derivative is continuous
across interpolation knots. Radial out-of-grid shape weights and derivatives
are aggregated onto the nearest boundary cell; no physical charge is lost.
"""
from itertools import product
import numpy as np
from .mesh import CylindricalMesh


def _corners(mesh: CylindricalMesh, positions_rtheta_z):
    positions = np.asarray(positions_rtheta_z, dtype=float)
    if positions.ndim != 2 or positions.shape[1] != 3 or not np.all(np.isfinite(positions)):
        raise ValueError("positions_rtheta_z must be a finite (N,3) array")
    if np.any(positions[:, 0] < mesh.r_inner_m) or np.any(positions[:, 0] > mesh.r_outer_m):
        raise ValueError("Radial particle positions must lie within the annulus")
    coordinates = np.empty_like(positions)
    coordinates[:, 0] = np.clip((positions[:, 0] - mesh.r_inner_m) / mesh.dr_m - 0.5, 0, mesh.nr - 1)
    coordinates[:, 1] = (positions[:, 1] % (2 * np.pi)) / mesh.dtheta_rad - 0.5
    coordinates[:, 2] = (positions[:, 2] % mesh.length_m) / mesh.dz_m - 0.5
    base = np.floor(coordinates).astype(np.int64)
    fraction = coordinates - base
    for bits in range(8):
        offset = np.array([(bits >> axis) & 1 for axis in range(3)])
        index = base + offset
        index[:, 0] = np.minimum(index[:, 0], mesh.nr - 1)
        index[:, 1] %= mesh.ntheta
        index[:, 2] %= mesh.nz
        flat = (index[:, 0] * mesh.ntheta + index[:, 1]) * mesh.nz + index[:, 2]
        weight = np.prod(np.where(offset, fraction, 1 - fraction), axis=1)
        yield flat, weight


def _tsc_corners(mesh: CylindricalMesh, positions_rtheta_z, *, derivatives=False):
    """27 quadratic B-spline entries, with optional physical shape gradients.

    Clamping indices aggregates both weights and their derivatives onto the
    nearest radial cell. The derivative is that of the actual scalar shape,
    including the native 1/r metric for the angular component.
    """
    positions = np.asarray(positions_rtheta_z, dtype=float)
    if positions.ndim != 2 or positions.shape[1] != 3 or not np.all(np.isfinite(positions)):
        raise ValueError("positions_rtheta_z must be a finite (N,3) array")
    if np.any(positions[:, 0] < mesh.r_inner_m) or np.any(positions[:, 0] > mesh.r_outer_m):
        raise ValueError("Radial particle positions must lie within the annulus")
    coordinates = np.column_stack([
        (positions[:, 0]-mesh.r_inner_m)/mesh.dr_m-.5,
        np.mod(positions[:, 1], 2*np.pi)/mesh.dtheta_rad-.5,
        np.mod(positions[:, 2], mesh.length_m)/mesh.dz_m-.5])
    center = np.floor(coordinates+.5).astype(np.int64)
    delta = coordinates-center
    weights = np.stack((.5*(.5-delta)**2, .75-delta**2, .5*(.5+delta)**2), axis=2)
    if derivatives:
        slopes = np.stack((delta-.5, -2*delta, delta+.5), axis=2)
    for a,b,c in product(range(3), repeat=3):
        index = center+np.array([a-1,b-1,c-1])
        index[:, 0] = np.clip(index[:, 0], 0, mesh.nr-1)
        index[:, 1] %= mesh.ntheta
        index[:, 2] %= mesh.nz
        flat = (index[:, 0]*mesh.ntheta+index[:, 1])*mesh.nz+index[:, 2]
        wr,wt,wz = weights[:, 0,a],weights[:, 1,b],weights[:, 2,c]
        weight = wr*wt*wz
        if derivatives:
            gradient = np.column_stack((slopes[:,0,a]*wt*wz/mesh.dr_m,
                wr*slopes[:,1,b]*wz/(mesh.dtheta_rad*positions[:,0]),
                wr*wt*slopes[:,2,c]/mesh.dz_m))
            yield flat,weight,gradient
        else:
            yield flat,weight


def _shape_corners(mesh, positions_rtheta_z, particle_shape):
    if particle_shape == 'cic':
        return _corners(mesh, positions_rtheta_z)
    if particle_shape == 'tsc':
        return _tsc_corners(mesh, positions_rtheta_z)
    raise ValueError("particle_shape must be 'cic' or 'tsc'")


def deposit_charge(mesh: CylindricalMesh, positions_rtheta_z, particle_charge_C, *, particle_shape='cic'):
    """Deposit scalar or per-particle physical charge into density [C/m^3]."""
    positions = np.asarray(positions_rtheta_z, dtype=float)
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError("positions_rtheta_z must have shape (N,3)")
    charges = np.broadcast_to(np.asarray(particle_charge_C, dtype=float), (len(positions),))
    if not np.all(np.isfinite(charges)):
        raise ValueError("Particle charge must be finite")
    count = int(np.prod(mesh.shape))
    deposited = np.zeros(count)
    for index, weights in _shape_corners(mesh, positions, particle_shape):
        deposited += np.bincount(index, weights=charges * weights, minlength=count)
    return deposited.reshape(mesh.shape) / mesh.volumes_m3


def gather_scalar(mesh: CylindricalMesh, cell_values, positions_rtheta_z, *, particle_shape='cic'):
    """Gather cell scalars with the same cylindrical shape weights as deposit."""
    values = np.asarray(cell_values, dtype=float)
    if values.shape != mesh.shape or not np.all(np.isfinite(values)):
        raise ValueError(f"cell_values must be finite with shape {mesh.shape}")
    result = np.zeros(len(positions_rtheta_z))
    flat = values.ravel()
    for index, weights in _shape_corners(mesh, positions_rtheta_z, particle_shape):
        result += weights * flat[index]
    return result


def gather_vector(mesh: CylindricalMesh, cell_vectors_rtheta_z, positions_rtheta_z, *, particle_shape='cic'):
    """Gather physical local-basis components (E_r,E_theta,E_z), not E_theta*r."""
    vectors = np.asarray(cell_vectors_rtheta_z, dtype=float)
    if vectors.shape != mesh.shape + (3,) or not np.all(np.isfinite(vectors)):
        raise ValueError(f"cell_vectors_rtheta_z must be finite with shape {mesh.shape + (3,)}")
    result = np.zeros((len(positions_rtheta_z), 3))
    flat = vectors.reshape(-1, 3)
    for index, weights in _shape_corners(mesh, positions_rtheta_z, particle_shape):
        result += weights[:, None] * flat[index]
    return result


def gather_potential_gradient(mesh: CylindricalMesh, potential_V, positions_rtheta_z, *, particle_shape='cic'):
    """Physical gradient of the exact selected scalar-potential interpolant.

    Components are (dphi/dr, (1/r_particle)*dphi/dtheta, dphi/dz).
    This is the work-conjugate force coupling for deposited particle charge
    and the symmetric Poisson operator. For grounded walls it differentiates
    the discrete field energy; nonzero prescribed wall potentials also require
    electrode work in the energy balance. It is not shape interpolation of the
    centered diagnostic mesh field. CIC derivatives are piecewise constant
    in their own coordinate; at a knot the two one-sided derivatives are
    averaged (including the zero derivative on the clamped wall side).

    The clamped radial shape is constant from each wall to its nearest cell
    center, so its radial derivative is zero within those half-cell layers.
    This is a reference interpolation boundary treatment, not a sheath model.
    TSC instead has a C1 potential and continuous physical gradient; clamped
    radial index aggregation is differentiated exactly, including its support.
    """
    values = np.asarray(potential_V, dtype=float)
    if values.shape != mesh.shape or not np.all(np.isfinite(values)):
        raise ValueError(f"potential_V must be finite with shape {mesh.shape}")
    if particle_shape == 'tsc':
        positions = np.asarray(positions_rtheta_z, dtype=float)
        gradient = np.zeros((len(positions), 3))
        flat_values = values.ravel()
        for index, _, shape_gradient in _tsc_corners(mesh, positions, derivatives=True):
            gradient += flat_values[index, None]*shape_gradient
        return gradient
    if particle_shape != 'cic':
        raise ValueError("particle_shape must be 'cic' or 'tsc'")
    positions = np.asarray(positions_rtheta_z, dtype=float)
    if positions.ndim != 2 or positions.shape[1] != 3 or not np.all(np.isfinite(positions)):
        raise ValueError("positions_rtheta_z must be a finite (N,3) array")
    if np.any(positions[:, 0] < mesh.r_inner_m) or np.any(positions[:, 0] > mesh.r_outer_m):
        raise ValueError("Radial particle positions must lie within the annulus")
    raw_radial = (positions[:, 0] - mesh.r_inner_m) / mesh.dr_m - 0.5
    coordinates = np.column_stack([
        np.clip(raw_radial, 0, mesh.nr - 1),
        (positions[:, 1] % (2*np.pi)) / mesh.dtheta_rad - 0.5,
        (positions[:, 2] % mesh.length_m) / mesh.dz_m - 0.5])
    base = np.floor(coordinates).astype(np.int64)
    fraction = coordinates - base
    flat_values = values.ravel()

    def sample_indices(index):
        radial = np.clip(index[:, 0], 0, mesh.nr-1)
        theta = index[:, 1] % mesh.ntheta
        axial = index[:, 2] % mesh.nz
        return flat_values[(radial*mesh.ntheta+theta)*mesh.nz+axial]

    gradient = np.zeros((len(positions), 3))
    for axis in range(3):
        nearest = np.rint(coordinates[:, axis]).astype(np.int64)
        tolerance = 32*np.finfo(float).eps*np.maximum(1, np.abs(coordinates[:, axis]))
        knot = np.abs(coordinates[:, axis]-nearest) <= tolerance
        anchor = np.where(knot, nearest, base[:, axis])
        other_axes = [d for d in range(3) if d != axis]
        for bits in range(4):
            lower = base.copy()
            lower[:, axis] = anchor
            weight = np.ones(len(positions))
            for bit, other in enumerate(other_axes):
                high = (bits >> bit) & 1
                lower[:, other] += high
                weight *= fraction[:, other] if high else 1-fraction[:, other]
            upper = lower.copy(); upper[:, axis] += 1
            previous = lower.copy(); previous[:, axis] -= 1
            forward = sample_indices(upper)-sample_indices(lower)
            backward = sample_indices(lower)-sample_indices(previous)
            gradient[:, axis] += weight*np.where(knot, 0.5*(forward+backward), forward)
    gradient[:, 0] /= mesh.dr_m
    radial_tolerance = 32*np.finfo(float).eps*max(1, mesh.nr)
    outside_centers = (raw_radial < -radial_tolerance) | (raw_radial > mesh.nr-1+radial_tolerance)
    gradient[outside_centers, 0] = 0
    gradient[:, 1] /= mesh.dtheta_rad*positions[:, 0]
    gradient[:, 2] /= mesh.dz_m
    return gradient


def gather_electric_from_potential(mesh: CylindricalMesh, potential_V, positions_rtheta_z, *, particle_shape='cic'):
    """Work-conjugate particle field: negative gradient of the selected shape."""
    return -gather_potential_gradient(mesh, potential_V, positions_rtheta_z, particle_shape=particle_shape)
