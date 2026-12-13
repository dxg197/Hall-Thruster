"""dt-refinement check of the floating-wall sheath modes (usage: python scripts/sheath_dt_refinement_v8.py time_averaged|per_step)."""
import json,sys,time
import hallcyl.device as D
mode=sys.argv[1]
def run(**kw):
    raw=json.load(open('configs_device/boundary_current_v7.json'));raw.update(kw)
    cfg=D.DeviceConfig(**raw);cfg.validate();return cfg,D.run_device(cfg)
for dt,steps in ((1e-9,16),(5e-10,32),(2.5e-10,64),(1.25e-10,128)):
    t0=time.time()
    try:
        cfg,r=run(dt_s=dt,steps=steps,magnetic_refresh_every=10**6,thermal_update_every=steps,wall_sheath_current=mode)
        md=r['metadata'];T=md['totals'];mx=md['maxima']
        print(mode,'dt',dt,'OK impacts',len(r['impacts']),'wall_heat_J %.4e'%T['wall_heat_J'],'e_radial_out_J %.4e'%T['electron_radial_energy_out_J'],
              'logratio [%s, %.3f]'%(mx['wall_sheath_log_ratio_min'],mx['wall_sheath_log_ratio_max']),'kmax %.3g'%mx['wall_sheath_flux_factor_max'],
              'Te_max %.3f'%mx['max_temperature_eV'],'thrust_mN %.4f'%(1e3*md['thrust']['second_half_mean_thrust_N']),
              'wall_exch_resid',T['wall_exchange_residual_J'],'surf_resid',T['surface_energy_residual_J'],'%.0fs'%(time.time()-t0),flush=True)
    except Exception as e:
        print(mode,'dt',dt,'FAILED:',type(e).__name__,e,flush=True)
