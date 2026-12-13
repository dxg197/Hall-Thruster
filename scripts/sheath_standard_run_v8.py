"""Standard 16-step boundary_current_v7 run in both wall-sheath modes."""
import json
import hallcyl.device as D
raw=json.load(open('configs_device/boundary_current_v7.json'))
for mode in ('time_averaged','per_step'):
    r=D.run_device(D.DeviceConfig(**{**raw,'wall_sheath_current':mode}));md=r['metadata'];t=md['thrust'];fb=t['force_balance']
    print(mode,'steps',raw.get('steps'),'thrust_mN %.4f'%(1e3*t['second_half_mean_thrust_N']),'Isp %.1f'%t['specific_impulse_s'],
      'reactions_mN %.4f'%(1e3*fb['device_force_from_reactions_N']),'heavy_ledger_N %.3g'%fb['heavy_ledger_residual_N'],
      'P_W %.1f'%t['mean_terminal_power_W'],'wall_heat_J %.4g'%md['totals']['wall_heat_J'],'Te_max %.3f'%md['maxima']['max_temperature_eV'],
      'log',md['maxima']['wall_sheath_log_ratio_min'],md['maxima']['wall_sheath_log_ratio_max'],flush=True)
