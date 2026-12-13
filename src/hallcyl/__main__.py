import argparse
from pathlib import Path
import json
from .simulation import CylPICConfig, load_config, run_pic, write_results


def main():
    parser = argparse.ArgumentParser(description='Native r-theta-z particle, electromagnetic and power verification framework')
    sub = parser.add_subparsers(dest='command', required=True)
    run = sub.add_parser('run')
    run.add_argument('--config')
    run.add_argument('--output', required=True)
    electromagnetic = sub.add_parser('em-run', help='Coupled full-Maxwell particles and current-driven winding reference')
    electromagnetic.add_argument('--config')
    electromagnetic.add_argument('--output', required=True)
    power = sub.add_parser('power-run', help='Current-driven free-space winding and supply/thermal reference')
    power.add_argument('--config')
    power.add_argument('--output', required=True)
    device = sub.add_parser('device-run', help='Open 3D xenon hybrid development model with material, thermal and hardware feedback')
    device.add_argument('--config')
    device.add_argument('--output', required=True)
    device.add_argument('--progress', action='store_true')
    device.add_argument('--current-solver', choices=('direct','gmres','cnn'),
                        help='Optional electron-current solver override; default remains direct')
    device.add_argument('--current-preconditioner', choices=('none','jacobi','ilu','ilu_reuse'),
        help='ilu_reuse keeps the ILU factor across closure calls (explicitly recorded, refreshed on failure/age/iteration growth)')
    device.add_argument('--current-reconstruction', choices=('legacy','boundary_constrained','compatible_corner'),
                        help='Constitutive current gradient treatment; see docs/COMPATIBLE_CURRENT_V8.md')
    device.add_argument('--cnn-model', help='Directory containing model.json and weights.npz')
    gui = sub.add_parser('gui', help='Local web GUI: current lab, device runs and convergence studies')
    gui.add_argument('--port', type=int, default=8770)
    gui.add_argument('--open', action='store_true')
    components = sub.add_parser('components-run', help='Separate spatial heat, supply, feed, sheath and wear verification examples')
    components.add_argument('--output', required=True)
    components.add_argument('--plots', action='store_true')
    args = parser.parse_args()
    if args.command == 'gui' and not 1 <= args.port <= 65535:
        parser.error('--port must be between 1 and 65535')
    if getattr(args, 'config', None) and not Path(args.config).is_file():
        parser.error(f'--config file not found: {args.config}')
    if args.command == 'gui':
        from .gui.server import serve
        serve(args.port, args.open)
        return
    if args.command == 'device-run':
        from .device import DeviceConfig, load_device_config, run_device, write_device_results
        from dataclasses import replace
        overrides={}
        if args.current_solver:overrides['electron_solver']=args.current_solver
        if args.current_preconditioner:overrides['electron_preconditioner']=args.current_preconditioner
        if args.current_reconstruction:overrides['electron_current_reconstruction']=args.current_reconstruction
        if args.cnn_model:overrides['cnn_model_directory']=args.cnn_model
        if args.current_solver and args.current_solver!='cnn':overrides.setdefault('cnn_model_directory',None)
        solver = args.current_solver
        if solver is None:
            try:solver = json.loads(Path(args.config).read_text()).get('electron_solver', 'direct') if args.config else 'direct'
            except (ValueError, AttributeError):solver = 'direct'   # reported by the loader below
        if args.current_preconditioner and solver == 'direct':
            parser.error('--current-preconditioner applies only with --current-solver gmres or cnn')
        if args.cnn_model and solver != 'cnn':
            parser.error('--cnn-model applies only with --current-solver cnn')
        try:
            # Overrides are applied before the single validation, so a valid final configuration is accepted.
            cfg = load_device_config(args.config, overrides) if args.config else DeviceConfig(**overrides).validate()
        except (ValueError, TypeError) as error:
            parser.error(str(error))

        callback = (lambda row: print(json.dumps(row), flush=True)) if args.progress else None
        result = run_device(cfg, progress=callback)
        output = write_device_results(result, args.output)
        keys = ['coordinate_system', 'axisymmetric', 'hybrid_quasineutral_electron_fluid',
                'relative_atom_balance_residual', 'ion_particle_face_work_defect_J',
                'supply_partition_work_defect_J', 'predictive_validation', 'current_solver', 'wall_clock_seconds']
        print(json.dumps({'output': str(output), **{key: result['metadata'][key] for key in keys}}, indent=2))
        return
    if args.command == 'components-run':
        from .hardware import run_component_demo, plot_component_demo
        metadata = run_component_demo(args.output)
        if args.plots:
            plot_component_demo(args.output)
        print(json.dumps({'output': args.output, 'metadata': metadata}, indent=2))
        return
    if args.command == 'em-run':
        from .em_simulation import CylEMConfig, load_em_config, run_em_reference, write_em_results
        cfg = load_em_config(args.config) if args.config else CylEMConfig().validate()
        result = run_em_reference(cfg)
        output = write_em_results(result, args.output)
        keys = ['coordinate_system', 'particle_count', 'plasma_magnetic_feedback',
                'max_abs_relative_global_energy_residual', 'max_relative_gauss_residual', 'wall_clock_seconds']
        print(json.dumps({'output': str(output), **{key: result.metadata[key] for key in keys}}, indent=2))
        return
    if args.command == 'power-run':
        from .power_demo import run_power_demo
        metadata = run_power_demo(config_path=args.config, output=args.output)
        print(json.dumps({'output': args.output, 'metadata': metadata}, indent=2))
        return
    cfg = load_config(args.config) if args.config else CylPICConfig().validate()
    result = run_pic(cfg)
    output = write_results(result, args.output)
    keys = ['coordinate_system', 'particle_count', 'max_abs_relative_energy_change',
            'max_charge_deposition_relative_error', 'max_relative_gauss_residual', 'wall_clock_seconds']
    print(json.dumps({'output': str(output), **{key: result.metadata[key] for key in keys}}, indent=2))


if __name__ == '__main__':
    main()
