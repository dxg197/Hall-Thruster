"""Compare cylindrical PIC energy error at fixed physical end time."""
from pathlib import Path
import argparse
import json
from dataclasses import replace
from hallcyl import load_config, run_pic


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs_cyl/cylindrical_3d.json')
    parser.add_argument('--output', default='sample_results/cylindrical_timestep_convergence.json')
    args = parser.parse_args()
    base = load_config(args.config)
    end_time_omega = base.steps*base.dt_omega_pe
    rows = []
    for dt_omega in [0.08, 0.04, 0.02]:
        cfg = replace(base, dt_omega_pe=dt_omega, steps=round(end_time_omega/dt_omega), output_every=1)
        result = run_pic(cfg)
        rows.append({'dt_omega_pe': dt_omega, 'steps': cfg.steps,
                     'end_time_omega_pe': cfg.steps*dt_omega,
                     'max_abs_relative_energy_change': result.metadata['max_abs_relative_energy_change'],
                     'max_charge_deposition_relative_error': result.metadata['max_charge_deposition_relative_error'],
                     'max_relative_gauss_residual': result.metadata['max_relative_gauss_residual'],
                     'final_charge_mode_C_m3': float(result.history['rho_mode_mk_C_m3'][-1]),
                     'wall_clock_seconds': result.metadata['wall_clock_seconds']})
    report = {'purpose': 'Fixed-end-time timestep sensitivity of native cylindrical PIC; numerical reference only.',
              'base_config': base.to_dict(), 'sampling': 'Every integration step',
              'environment': result.metadata['environment'], 'rows': rows}
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(rows, indent=2))


if __name__ == '__main__':
    main()
