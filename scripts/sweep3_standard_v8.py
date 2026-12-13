"""Third sweep: standard 16-step boundary_current_v7 run with the new defaults and with each change reverted."""
import json
from multiprocessing import Pool
from hallcyl.device import DeviceConfig, run_device
BASE = json.load(open('configs_device/boundary_current_v7.json'))
CASES = [('defaults (cylindrical basis, bohm sheath)', {}), ('particle_field_basis=cartesian_v7', {'particle_field_basis': 'cartesian_v7'}),
         ("wall_sheath_current='time_averaged'", {'wall_sheath_current': 'time_averaged'})]
def one(case):
    label, over = case
    md = run_device(DeviceConfig(**{**BASE, **over}).validate())['metadata']; t = md['thrust']; fb = t['force_balance']; mx = md['maxima']
    return ('%-45s thrust_mN %.4f reactions_mN %.4f heavy_ledger_N %.3g P_W %.1f wall_heat_J %.4g dV/Te %s-%s cex_neutral_limited %d'
            % (label, 1e3*t['second_half_mean_thrust_N'], 1e3*fb['device_force_from_reactions_N'], fb['heavy_ledger_residual_N'],
               t['mean_terminal_power_W'], md['totals']['wall_heat_J'], mx['wall_sheath_log_ratio_min'], mx['wall_sheath_log_ratio_max'],
               mx['cex_neutral_limited_events']))
if __name__ == '__main__':
    with Pool(3) as p:
        for line in p.imap(one, CASES): print(line, flush=True)
