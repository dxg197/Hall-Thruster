"""Compare optional JAX matrix-free and SciPy direct native cylindrical solves.

Runs float64 and float32 on the installed default JAX device. This script
records that device and does not claim Apple Metal or GPU execution when it
actually runs on a CPU. First-call and repeat times include residual checks.
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import platform
import time
import numpy as np
import scipy
from hallcyl.mesh import CylindricalMesh
from hallcyl.fields import CylindricalPoisson, EPS0
from hallcyl.jax_solver import JaxCylindricalPoisson


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="sample_results/jax_poisson_comparison.json")
    args = parser.parse_args()
    mesh = CylindricalMesh(8, 32, 12, 0.04, 0.05, 0.03)
    r, theta, z = np.moveaxis(mesh.centers, -1, 0)
    width = mesh.r_outer_m-mesh.r_inner_m
    f = 10*(r-mesh.r_inner_m)*(mesh.r_outer_m-r)/width**2
    fp = 10*(mesh.r_inner_m+mesh.r_outer_m-2*r)/width**2
    fpp = -20/width**2
    m, k = 2, 2*np.pi/mesh.length_m
    mode = np.cos(m*theta)*np.cos(k*z)
    exact = f*(0.25+mode)
    rho = -EPS0*((fpp+fp/r)*(0.25+mode)-(m**2/r**2+k**2)*f*mode)
    reference_solver = CylindricalPoisson(mesh)
    reference = reference_solver.solve(rho)
    results = []
    for dtype in ["float64", "float32"]:
        solver = JaxCylindricalPoisson(mesh, dtype=dtype)
        started = time.perf_counter()
        result = solver.solve(rho)
        first_seconds = time.perf_counter()-started
        started = time.perf_counter()
        repeat = solver.solve(rho)
        repeat_seconds = time.perf_counter()-started
        etheta = -(np.roll(result.potential_V, -1, axis=1)-np.roll(result.potential_V, 1, axis=1))/(2*mesh.r_centers_m[:, None, None]*mesh.dtheta_rad)
        results.append({
            **result.metadata,
            "relative_potential_error_vs_scipy": mesh.volume_weighted_l2(result.potential_V-reference.potential_V)/mesh.volume_weighted_l2(reference.potential_V),
            "relative_potential_error_vs_continuous_exact": mesh.volume_weighted_l2(result.potential_V-exact)/mesh.volume_weighted_l2(exact),
            "relative_residual": result.relative_residual,
            "accepted_relative_residual": result.accepted_relative_residual,
            "relative_gauss_residual": result.relative_gauss_residual,
            "absolute_gauss_residual_C_m3": result.absolute_gauss_residual_C_m3,
            "net_charge_C": result.net_charge_C,
            "boundary_flux_minus_charge_C": result.boundary_flux_minus_charge_C,
            "azimuthal_electric_rms_V_m": mesh.volume_weighted_l2(etheta),
            "converged": result.converged,
            "first_call_seconds_including_compile_and_check": first_seconds,
            "repeat_call_seconds_including_check": repeat_seconds,
            "repeat_relative_potential_difference": mesh.volume_weighted_l2(repeat.potential_V-result.potential_V)/mesh.volume_weighted_l2(result.potential_V),
        })
    import jax
    import jaxlib
    report = {
        "mesh": asdict(mesh), "cell_count": int(np.prod(mesh.shape)),
        "geometry": "native full-3D cylindrical r-theta-z",
        "boundaries": {"radial": "grounded conducting cylinders", "theta": "full2pi periodic", "z": "periodic"},
        "analytic_potential": "f(r)*(0.25+cos(2*theta)*cos(2*pi*z/L)), f(r)=10*(r-ri)*(ro-r)/(ro-ri)^2",
        "source": "rho=-epsilon_0*continuous cylindrical Laplacian(phi_exact), evaluated independently at cell centers",
        "scipy_reference": {
            "relative_potential_error_vs_continuous_exact": mesh.volume_weighted_l2(reference.potential_V-exact)/mesh.volume_weighted_l2(exact),
            "relative_gauss_residual": reference.relative_gauss_residual,
            "azimuthal_electric_rms_V_m": mesh.volume_weighted_l2(reference.electric_rtheta_z_V_m[..., 1]),
        },
        "results": results,
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "numpy": np.__version__, "scipy": scipy.__version__, "jax": jax.__version__,
                        "jaxlib": jaxlib.__version__, "devices": [str(device) for device in jax.devices()]},
        "scope": "Matrix-free electrostatic potential backend comparison only; no whole-PIC GPU, Apple Metal, or wall-differentiability claim.",
        "timing_note": "Small verification case; timing is recorded for reproducibility, not a GPU/M1 performance benchmark.",
    }
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps({"output": str(destination), "devices": report["environment"]["devices"],
                      "results": [{key: row[key] for key in ["dtype", "relative_potential_error_vs_scipy", "relative_residual", "azimuthal_electric_rms_V_m", "converged"]} for row in results]}, indent=2))


if __name__ == "__main__":
    main()
