"""Native cylindrical finite-volume Poisson solve with radial conductors.

The integrated stiffness matrix is symmetric positive definite. It contains
the exact cylindrical cell volumes and integrated theta metric. Radial faces
use area/distance conductances, including half-cell distances to Dirichlet
walls. Theta and z are periodic. A reusable sparse factorization solves the
physical Poisson equation without neutrality requirements or zero-mode removal.
"""
from dataclasses import dataclass
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import factorized
from .mesh import CylindricalMesh

EPS0 = 8.8541878188e-12


@dataclass
class FieldSolution:
    potential_V: np.ndarray
    electric_rtheta_z_V_m: np.ndarray
    electric_r_faces_V_m: np.ndarray
    electric_theta_faces_V_m: np.ndarray
    electric_z_faces_V_m: np.ndarray
    electric_flux_r_Vm: np.ndarray
    electric_flux_theta_Vm: np.ndarray
    electric_flux_z_Vm: np.ndarray
    field_energy_J: float
    relative_gauss_residual: float
    absolute_gauss_residual_C_m3: float
    rms_gauss_residual_C_m3: float
    gauss_normalization_C_m3: float
    net_charge_C: float
    boundary_flux_C: float
    inner_boundary_flux_C: float
    outer_boundary_flux_C: float
    boundary_flux_minus_charge_C: float


class CylindricalPoisson:
    def __init__(self, mesh: CylindricalMesh, inner_potential_V=0.0, outer_potential_V=0.0):
        if not np.isfinite(inner_potential_V) or not np.isfinite(outer_potential_V):
            raise ValueError("Radial conducting-wall potentials must be finite")
        self.mesh = mesh
        self.inner_potential_V = float(inner_potential_V)
        self.outer_potential_V = float(outer_potential_V)
        indices = np.arange(np.prod(mesh.shape)).reshape(mesh.shape)
        rows, columns, entries = [], [], []

        def edges(left, right, conductance):
            left, right = np.asarray(left).ravel(), np.asarray(right).ravel()
            g = np.broadcast_to(conductance, np.asarray(conductance).shape[:-2] + (mesh.ntheta, mesh.nz)).ravel()
            if len(g) != len(left):
                raise ValueError("Internal conductance shape mismatch")
            rows.extend([left, right, left, right])
            columns.extend([left, right, right, left])
            entries.extend([g, g, -g, -g])

        edges(indices[:-1], indices[1:], mesh.radial_conductances_m[1:-1, None, None])
        edges(indices, np.roll(indices, -1, axis=1), mesh.theta_conductances_m[:, None, None])
        edges(indices, np.roll(indices, -1, axis=2), mesh.axial_conductances_m[:, None, None])
        boundary_source = np.zeros(mesh.shape)
        for row, g, value in [(indices[0], mesh.radial_conductances_m[0], self.inner_potential_V),
                              (indices[-1], mesh.radial_conductances_m[-1], self.outer_potential_V)]:
            flat = row.ravel()
            rows.append(flat); columns.append(flat); entries.append(np.full(len(flat), g))
            boundary_source.ravel()[flat] += g * value
        count = int(np.prod(mesh.shape))
        self.matrix = sparse.coo_matrix((np.concatenate(entries), (np.concatenate(rows), np.concatenate(columns))),
                                        shape=(count, count)).tocsc()
        self.matrix.sum_duplicates()
        self.boundary_source_Vm = boundary_source
        self._factorized_solve = factorized(self.matrix)

    def solve(self, charge_density_C_m3):
        """Solve -epsilon_0*Laplacian(phi)=rho on the cylindrical mesh.

        The relative Gauss residual is a volume-weighted RMS residual divided
        by the larger RMS of rho and the effective RHS including fixed-wall
        sources. This remains meaningful for the charge-free coaxial-capacitor
        problem. Absolute residuals are always reported in C/m^3.
        """
        mesh = self.mesh
        rho = np.asarray(charge_density_C_m3, dtype=float)
        if rho.shape != mesh.shape or not np.all(np.isfinite(rho)):
            raise ValueError(f"Charge density must be finite with shape {mesh.shape}")
        rhs = rho * mesh.volumes_m3 / EPS0 + self.boundary_source_Vm
        phi = self._factorized_solve(rhs.ravel()).reshape(mesh.shape)

        # Jumps are oriented in increasing r, theta, z. All flux arrays below
        # are integrated E dot positive-face-normal dA, with units volt*meter.
        radial_jumps = np.empty((mesh.nr + 1, mesh.ntheta, mesh.nz))
        radial_jumps[0] = phi[0] - self.inner_potential_V
        radial_jumps[1:-1] = phi[1:] - phi[:-1]
        radial_jumps[-1] = self.outer_potential_V - phi[-1]
        radial_distances = np.full(mesh.nr + 1, mesh.dr_m)
        radial_distances[[0, -1]] *= 0.5
        er = -radial_jumps / radial_distances[:, None, None]
        flux_r = -mesh.radial_conductances_m[:, None, None] * radial_jumps

        theta_jumps = np.roll(phi, -1, axis=1) - phi
        etheta = -theta_jumps / (mesh.r_centers_m[:, None, None] * mesh.dtheta_rad)
        flux_theta = -mesh.theta_conductances_m[:, None, None] * theta_jumps
        axial_jumps = np.roll(phi, -1, axis=2) - phi
        ez = -axial_jumps / mesh.dz_m
        flux_z = -mesh.axial_conductances_m[:, None, None] * axial_jumps
        electric = np.stack([0.5 * (er[:-1] + er[1:]),
                             0.5 * (etheta + np.roll(etheta, 1, axis=1)),
                             0.5 * (ez + np.roll(ez, 1, axis=2))], axis=-1)

        integrated_divergence = (flux_r[1:] - flux_r[:-1]
                                 + flux_theta - np.roll(flux_theta, 1, axis=1)
                                 + flux_z - np.roll(flux_z, 1, axis=2))
        gauss_residual = EPS0 * integrated_divergence / mesh.volumes_m3 - rho
        rms_error = mesh.volume_weighted_l2(gauss_residual)
        effective_rhs_density = EPS0 * rhs / mesh.volumes_m3
        normalization = max(mesh.volume_weighted_l2(rho), mesh.volume_weighted_l2(effective_rhs_density))
        relative = rms_error / normalization if normalization > 0 else 0.0

        # Each unique interior/periodic edge appears once. Each conducting
        # boundary contributes its own half-cell edge, including nonzero wall
        # potentials. This is positive and agrees with the assembled operator.
        field_energy = 0.5 * EPS0 * (np.sum(mesh.radial_conductances_m[:, None, None] * radial_jumps**2)
                                    + np.sum(mesh.theta_conductances_m[:, None, None] * theta_jumps**2)
                                    + np.sum(mesh.axial_conductances_m[:, None, None] * axial_jumps**2))
        inner_flux = -EPS0 * float(np.sum(flux_r[0]))
        outer_flux = EPS0 * float(np.sum(flux_r[-1]))
        net_charge = mesh.integrate(rho)
        boundary_flux = inner_flux + outer_flux
        return FieldSolution(potential_V=phi, electric_rtheta_z_V_m=electric,
                             electric_r_faces_V_m=er, electric_theta_faces_V_m=etheta,
                             electric_z_faces_V_m=ez, electric_flux_r_Vm=flux_r,
                             electric_flux_theta_Vm=flux_theta, electric_flux_z_Vm=flux_z,
                             field_energy_J=float(field_energy), relative_gauss_residual=float(relative),
                             absolute_gauss_residual_C_m3=float(np.max(np.abs(gauss_residual))),
                             rms_gauss_residual_C_m3=rms_error, gauss_normalization_C_m3=normalization,
                             net_charge_C=net_charge, boundary_flux_C=boundary_flux,
                             inner_boundary_flux_C=inner_flux, outer_boundary_flux_C=outer_flux,
                             boundary_flux_minus_charge_C=boundary_flux-net_charge)
