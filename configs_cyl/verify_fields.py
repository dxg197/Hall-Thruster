"""Reproduce analytic cylindrical field-convergence studies.

Run after installing the project, or prefix with PYTHONPATH=src. This script
uses the public cylindrical mesh and Poisson APIs and does not import tests.
It verifies field geometry and numerical convergence, not a Hall discharge.
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import platform

import numpy as np
import scipy
from hallcyl.mesh import CylindricalMesh
from hallcyl.fields import CylindricalPoisson, EPS0


def diagnostics(mesh, solution, potential_exact, electric_exact):
    return {
        "mesh": asdict(mesh),
        "cell_count": int(np.prod(mesh.shape)),
        "relative_potential_l2_error": mesh.volume_weighted_l2(solution.potential_V-potential_exact) /
                                       mesh.volume_weighted_l2(potential_exact),
        "relative_electric_l2_error": mesh.volume_weighted_l2(solution.electric_rtheta_z_V_m-electric_exact) /
                                      mesh.volume_weighted_l2(electric_exact),
        "relative_gauss_residual": solution.relative_gauss_residual,
        "absolute_gauss_residual_C_m3": solution.absolute_gauss_residual_C_m3,
        "field_energy_J": solution.field_energy_J,
        "net_charge_C": solution.net_charge_C,
        "boundary_flux_C": solution.boundary_flux_C,
        "boundary_flux_minus_charge_C": solution.boundary_flux_minus_charge_C,
    }


def coaxial_study():
    rows = []
    inner_V, outer_V = 100.0, -25.0
    for nr in [8, 16, 32]:
        mesh = CylindricalMesh(nr, 8, 4, 0.02, 0.04, 0.03)
        solution = CylindricalPoisson(mesh, inner_V, outer_V).solve(np.zeros(mesh.shape))
        radial = mesh.centers[..., 0]
        log_ratio = np.log(mesh.r_outer_m/mesh.r_inner_m)
        potential_exact = inner_V + (outer_V-inner_V)*np.log(radial/mesh.r_inner_m)/log_ratio
        electric_exact = np.zeros(mesh.shape+(3,))
        electric_exact[..., 0] = -(outer_V-inner_V)/(radial*log_ratio)
        energy_exact = np.pi*EPS0*mesh.length_m*(outer_V-inner_V)**2/log_ratio
        row = diagnostics(mesh, solution, potential_exact, electric_exact)
        row["inner_potential_V"], row["outer_potential_V"] = inner_V, outer_V
        row["analytic_field_energy_J"] = float(energy_exact)
        row["relative_field_energy_error"] = abs(solution.field_energy_J/energy_exact-1)
        rows.append(row)
    return {
        "charge_density_C_m3": 0.0,
        "analytic_potential": "V_inner + (V_outer-V_inner)*ln(r/r_inner)/ln(r_outer/r_inner)",
        "analytic_electric_r": "-(V_outer-V_inner)/(r*ln(r_outer/r_inner))",
        "analytic_electric_theta_and_z": 0.0,
        "analytic_field_energy": "pi*epsilon_0*length_m*(V_outer-V_inner)^2/ln(r_outer/r_inner)",
        "rows": rows,
    }


def manufactured_study():
    rows = []
    amplitude_V, azimuthal_mode, axial_mode = 10.0, 1, 1
    for n in [4, 8, 12]:
        mesh = CylindricalMesh(n, 2*n, n, 0.02, 0.04, 0.03)
        radial, theta, axial = np.moveaxis(mesh.centers, -1, 0)
        width = mesh.r_outer_m-mesh.r_inner_m
        k = 2*np.pi*axial_mode/mesh.length_m
        radial_shape = amplitude_V*(radial-mesh.r_inner_m)*(mesh.r_outer_m-radial)/width**2
        radial_derivative = amplitude_V*(mesh.r_inner_m+mesh.r_outer_m-2*radial)/width**2
        radial_second = -2*amplitude_V/width**2
        potential_exact = radial_shape*np.cos(azimuthal_mode*theta)*np.cos(k*axial)
        # This continuous analytic source is independent of the matrix used
        # by the solver. Source values are sampled at physical cell centers.
        laplacian = (radial_second + radial_derivative/radial
                     - azimuthal_mode**2*radial_shape/radial**2
                     - k**2*radial_shape)*np.cos(azimuthal_mode*theta)*np.cos(k*axial)
        rho = -EPS0*laplacian
        solution = CylindricalPoisson(mesh).solve(rho)
        electric_exact = np.stack([
            -radial_derivative*np.cos(azimuthal_mode*theta)*np.cos(k*axial),
            azimuthal_mode*radial_shape/radial*np.sin(azimuthal_mode*theta)*np.cos(k*axial),
            k*radial_shape*np.cos(azimuthal_mode*theta)*np.sin(k*axial)], axis=-1)
        rows.append(diagnostics(mesh, solution, potential_exact, electric_exact))
    return {
        "amplitude_parameter_V": amplitude_V,
        "azimuthal_mode": azimuthal_mode,
        "axial_mode": axial_mode,
        "inner_potential_V": 0.0,
        "outer_potential_V": 0.0,
        "analytic_potential": "f(r)*cos(m*theta)*cos(k*z), f(r)=A*(r-r_inner)*(r_outer-r)/(r_outer-r_inner)^2",
        "axial_wavenumber": "k=2*pi*axial_mode/length_m",
        "analytic_charge_density": "-epsilon_0*(f''+f'/r-m^2*f/r^2-k^2*f)*cos(m*theta)*cos(k*z)",
        "analytic_electric_components": ["-f'*cos(m*theta)*cos(k*z)",
                                         "m*f/r*sin(m*theta)*cos(k*z)",
                                         "k*f*cos(m*theta)*sin(k*z)"],
        "source_evaluation": "Continuous analytic source sampled at cell centers; no discrete operator used to generate RHS.",
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="sample_results/cylindrical_field_convergence.json")
    args = parser.parse_args()
    report = {
        "coordinate_system": "native cylindrical r, theta, z",
        "boundaries": {"radial": "Dirichlet conducting cylinders", "theta": "periodic full 2*pi", "z": "periodic"},
        "epsilon_0_F_m": EPS0,
        "error_norm": "sqrt(sum(cell_volume*abs(numerical-exact)^2)/sum(cell_volume*abs(exact)^2)); vector errors sum all physical components.",
        "gauss_residual_definition": "epsilon_0 times integrated outward electric flux divided by exact cell volume, minus physical rho; relative norm includes prescribed Dirichlet RHS sources.",
        "coaxial_capacitor": coaxial_study(),
        "three_dimensional_manufactured": manufactured_study(),
        "verification_scope": "Field equation, cylindrical metrics, physical electric components, boundary flux and field energy; not a Hall-thruster performance validation.",
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
    }
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps({"output": str(destination),
                      "coaxial_potential_errors": [row["relative_potential_l2_error"] for row in report["coaxial_capacitor"]["rows"]],
                      "manufactured_potential_errors": [row["relative_potential_l2_error"] for row in report["three_dimensional_manufactured"]["rows"]]}, indent=2))


if __name__ == "__main__":
    main()
