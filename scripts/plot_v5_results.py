"""Plot recorded results only; never synthesize physical validation curves."""
from pathlib import Path
import csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def device_plot(folder):
    folder=Path(folder);md=json.loads((folder/'metadata.json').read_text());c=md['config']
    with (folder/'history.csv').open() as f:
        reader=csv.DictReader(f);rows=list(reader)
        h={k:np.array([float(row[k]) for row in rows]) for k in reader.fieldnames}
    with np.load(folder/'result.npz') as a:
        p=a['potential_V'];T=a['electron_temperature_eV'];ni=a['ion_density_m3'];B=a['magnetic_rtheta_z_T']
    r=np.linspace(c['r_inner_m'],c['r_outer_m'],c['nr']+1)*1000
    z=np.linspace(0,c['length_m'],c['nz']+1)*1000
    theta=np.linspace(0,360,c['ntheta']+1);mid=c['nr']//2
    fig,axes=plt.subplots(3,2,figsize=(12,11),layout='constrained')
    fig.suptitle('Native cylindrical xenon development run\nFull circumference; illustrative inputs; 0.4 microsecond startup',fontsize=16)
    def panel(ax,x,y,v,title,label,cmap='viridis'):
        art=ax.pcolormesh(x,y,v,shading='flat',cmap=cmap)
        fig.colorbar(art,ax=ax,label=label);ax.set_title(title)
    panel(axes[0,0],z,r,p.mean(axis=1),'Potential, angular mean','V','plasma')
    axes[0,0].set(xlabel='Axial z (mm)',ylabel='Radius r (mm)')
    panel(axes[0,1],z,r,np.linalg.norm(B,axis=-1).mean(axis=1)*1e3,'Magnetic field from currents and core','mT')
    zz,rr=np.meshgrid(.5*(z[:-1]+z[1:]),.5*(r[:-1]+r[1:]))
    bm=B.mean(axis=1);scale=np.maximum(np.sqrt(bm[...,0]**2+bm[...,2]**2),1e-30)
    axes[0,1].quiver(zz,rr,bm[...,2]/scale,bm[...,0]/scale,color='white',alpha=.7)
    axes[0,1].set(xlabel='Axial z (mm)',ylabel='Radius r (mm)')
    panel(axes[1,0],z,theta,T[mid],'Electron temperature at middle radius','eV','magma')
    panel(axes[1,1],z,theta,ni[mid]/1e17,'Ion density at middle radius',r'$10^{17}\ \mathrm{m^{-3}}$')
    for ax in axes[1]:ax.set(xlabel='Axial z (mm)',ylabel='Angle θ (degrees)')
    t=h['time_s']*1e9;ax=axes[2,0]
    ax.plot(t,h['anode_current_A'],label='Discharge current',color='#235789')
    ax.set(xlabel='Time (ns)',ylabel='Current (A)',title='Coupled discharge terminal')
    ax2=ax.twinx();ax2.plot(t,(h['discharge_voltage_V']-h['discharge_voltage_V'][0])*1000,color='#b24c00',label='Voltage change')
    ax2.set_ylabel('Voltage change from initial (mV)',color='#b24c00');ax.grid(alpha=.25)
    lines=ax.get_lines()+ax2.get_lines();ax.legend(lines,[x.get_label() for x in lines],loc='upper center',bbox_to_anchor=(.5,-.20),ncol=2)
    ax=axes[2,1]
    for key,label in [('electron_energy_J','Electron thermal'),('heavy_kinetic_energy_J','Heavy-particle kinetic'),('ionization_stored_energy_J','Ionization internal')]:
        ax.plot(t,h[key]*1e6,label=label)
    ax.set(xlabel='Time (ns)',ylabel='Stored energy (μJ)',title='Explicit plasma energy states');ax.legend();ax.grid(alpha=.25)
    for ax in axes.flat:ax.tick_params(labelsize=10)
    fig.savefig(folder/'device_overview.png',dpi=160);fig.savefig(folder/'device_overview.pdf');plt.close(fig)
    return folder/'device_overview.png'


def ml_plot(root):
    folder=Path(root)/'sample_results/v5_ml';d=json.loads((folder/'study_report.json').read_text())
    rows=d['test_results'];x=np.arange(len(rows))
    fig,ax=plt.subplots(figsize=(8.2,5.1),layout='constrained')
    for key,label in [('potential_relative_l2_error','Potential prediction'),('raw_current_relative_l2_error','Raw current prediction'),('projected_current_relative_l2_error','Current after conservation projection')]:
        ax.plot(x,[row[key]*100 for row in rows],marker='o',label=label)
    ax.set_yscale('log');ax.set(xlabel='Untouched test operating point',ylabel='Relative field error (%)',
        title='Optional ML prototype: errors remain visible\nProjection uses reference boundary currents; no autonomous prediction claim')
    ax.grid(alpha=.3);ax.legend(loc='upper center',bbox_to_anchor=(.5,-.17),ncol=1)
    fig.savefig(folder/'ml_holdout_errors.png',dpi=170);plt.close(fig)


if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]
    device_plot(root/'sample_results/device_v5')
    ml_plot(root)
