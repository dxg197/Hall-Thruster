"""Third sweep, wall sheath: same 16-step standard run (cheap magnetic fixture); only the sheath mode / tau changes.
Before pooling (fable3_b r11): ln-ratio 5.56 (tau 1e-6) to 6.85 (tau 1e-8), erosion energy x3 between them."""
import sys,io,contextlib
from multiprocessing import Pool
from dataclasses import replace
from hallcyl.device import DeviceConfig,load_device_config,run_device
BASE=load_device_config(sys.argv[1]) if len(sys.argv)>1 else DeviceConfig().validate()
FAST=dict(plasma_self_magnetic_field=False,coil_geometry='mean_path',steps=16)
def one(mode):
    over=dict(FAST,wall_sheath_current=mode[0]);over.update(mode[1])
    with contextlib.redirect_stdout(io.StringIO()):
        r=run_device(replace(BASE,**over).validate())
    md=r['metadata'];mx=md['maxima'];t=md['totals'];imp=r['impacts']
    lo,hi=mx['wall_sheath_log_ratio_min'],mx['wall_sheath_log_ratio_max']
    return (f'{mode[0]:>13} {mode[1]!s:>40}: ln-ratio [{lo},{hi}] hits={len(imp)} hits/tau_min={mx.get("wall_sheath_hits_per_tau_min")} '
            f'resolved={mx.get("wall_sheath_average_resolved")} e-radial-out={t["electron_radial_energy_out_J"]:.4e} J '
            f'wall_heat={t["wall_heat_J"]:.4e} J erosion_energy={t["wall_erosion_energy_J"]:.4e} J thrust={md["thrust"].get("thrust_mean_N")}')
if __name__=='__main__':
    modes=[('time_averaged',{'wall_sheath_averaging_time_s':1e-6}),('time_averaged',{'wall_sheath_averaging_time_s':1e-7}),
           ('time_averaged',{'wall_sheath_averaging_time_s':1e-8}),('bohm',{}),('per_step',{})]
    with Pool(5) as p:
        for line in p.imap(one,modes):print(line,flush=True)
