"""Native full-annulus r, theta, z finite-volume mesh in SI units.

Theta covers exactly 2*pi. This class supplies physical cylindrical metrics;
the field and particle operators select periodic or open axial boundaries.
No Cartesian grid is used.
"""
from dataclasses import dataclass
from functools import cached_property
import numpy as np


@dataclass(frozen=True)
class CylindricalMesh:
    nr: int
    ntheta: int
    nz: int
    r_inner_m: float
    r_outer_m: float
    length_m: float

    def __post_init__(self):
        for name, minimum in [("nr", 2), ("ntheta", 3), ("nz", 3)]:
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        dimensions = [self.r_inner_m, self.r_outer_m, self.length_m]
        if not np.all(np.isfinite(dimensions)) or not 0 < self.r_inner_m < self.r_outer_m or self.length_m <= 0:
            raise ValueError("Require finite 0 < r_inner_m < r_outer_m and length_m > 0")

    @property
    def shape(self):
        return (self.nr, self.ntheta, self.nz)

    @property
    def dr_m(self):
        return (self.r_outer_m - self.r_inner_m) / self.nr

    @property
    def dtheta_rad(self):
        return 2 * np.pi / self.ntheta

    @property
    def dz_m(self):
        return self.length_m / self.nz

    @cached_property
    def r_edges_m(self):
        return np.linspace(self.r_inner_m, self.r_outer_m, self.nr + 1)

    @cached_property
    def theta_edges_rad(self):
        return np.linspace(0, 2 * np.pi, self.ntheta + 1)

    @cached_property
    def z_edges_m(self):
        return np.linspace(0, self.length_m, self.nz + 1)

    @cached_property
    def r_centers_m(self):
        return 0.5 * (self.r_edges_m[:-1] + self.r_edges_m[1:])

    @cached_property
    def theta_centers_rad(self):
        return 0.5 * (self.theta_edges_rad[:-1] + self.theta_edges_rad[1:])

    @cached_property
    def z_centers_m(self):
        return 0.5 * (self.z_edges_m[:-1] + self.z_edges_m[1:])

    @cached_property
    def centers_rtheta_z(self):
        return np.stack(np.meshgrid(self.r_centers_m, self.theta_centers_rad,
                                    self.z_centers_m, indexing="ij"), axis=-1)

    @property
    def centers(self):
        """Cell centers with final components (r [m], theta [rad], z [m])."""
        return self.centers_rtheta_z

    @cached_property
    def volumes_m3(self):
        radial = 0.5 * (self.r_edges_m[1:]**2 - self.r_edges_m[:-1]**2)
        return np.broadcast_to((radial * self.dtheta_rad * self.dz_m)[:, None, None], self.shape).copy()

    @property
    def volume_m3(self):
        return float(np.pi * (self.r_outer_m**2 - self.r_inner_m**2) * self.length_m)

    @cached_property
    def radial_face_areas_m2(self):
        """Area of a radial face for one theta-z cell; shape (nr+1,)."""
        return self.r_edges_m * self.dtheta_rad * self.dz_m

    @property
    def theta_face_area_m2(self):
        return self.dr_m * self.dz_m

    @cached_property
    def axial_face_areas_m2(self):
        """Axial face areas for one theta cell; shape (nr,)."""
        return 0.5 * (self.r_edges_m[1:]**2 - self.r_edges_m[:-1]**2) * self.dtheta_rad

    @cached_property
    def radial_conductances_m(self):
        """Face area / potential-node separation, with half cells at walls."""
        distances = np.full(self.nr + 1, self.dr_m)
        distances[[0, -1]] *= 0.5
        return self.radial_face_areas_m2 / distances

    @cached_property
    def theta_conductances_m(self):
        """Integrated 1/r metric across each radial cell, divided by dtheta."""
        return self.dz_m * np.log(self.r_edges_m[1:] / self.r_edges_m[:-1]) / self.dtheta_rad

    @cached_property
    def axial_conductances_m(self):
        return self.axial_face_areas_m2 / self.dz_m

    def integrate(self, values):
        values = np.asarray(values)
        if values.shape != self.shape:
            raise ValueError(f"Scalar cell values must have shape {self.shape}")
        return float(np.sum(values * self.volumes_m3))

    def volume_weighted_l2(self, values):
        """RMS over physical volume; accepts scalar or 3-component cell data."""
        values = np.asarray(values)
        if values.shape == self.shape + (3,):
            squared = np.sum(np.abs(values)**2, axis=-1)
        elif values.shape == self.shape:
            squared = np.abs(values)**2
        else:
            raise ValueError("Values must have scalar or 3-component cell shape")
        return float(np.sqrt(np.sum(squared * self.volumes_m3) / self.volume_m3))
