"""Plot native r-theta-z PIC diagnostics; no Cartesian field mesh is used."""
from pathlib import Path
import argparse
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from hallcyl import CylPICConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('result_directory')
    args = parser.parse_args()
    root = Path(args.result_directory)
    meta = json.loads((root/'metadata.json').read_text())
    cfg = CylPICConfig(**meta['config']).validate()
    mesh = cfg.mesh
    history = np.genfromtxt(root/'history.csv', delimiter=',', names=True)
    with np.load(root/'result.npz') as data:
        potential = data['potential_V'].copy()
    fig, axes = plt.subplots(2,2,figsize=(11.2,7.8),constrained_layout=True)
    scale = max(float(np.max(abs(potential))), 1e-30)
    im = axes[0,0].pcolormesh(mesh.theta_edges_rad,mesh.r_edges_m*1e3,potential[:,:,cfg.nz//2],
                             cmap='RdBu_r',vmin=-scale,vmax=scale,shading='flat')
    axes[0,0].set(xlabel='Azimuth θ (rad)',ylabel='Radius r (mm)',title='Potential: radial–azimuthal slice')
    fig.colorbar(im,ax=axes[0,0],label='Potential (V)')
    im = axes[0,1].pcolormesh(mesh.theta_edges_rad,mesh.z_edges_m*1e3,potential[cfg.nr//2,:,:].T,
                             cmap='RdBu_r',vmin=-scale,vmax=scale,shading='flat')
    axes[0,1].set(xlabel='Azimuth θ (rad)',ylabel='Axial position z (mm)',title='Potential: azimuthal–axial slice')
    fig.colorbar(im,ax=axes[0,1],label='Potential (V)')
    for ax in axes[0]:
        ax.set_xticks([0,np.pi/2,np.pi,3*np.pi/2,2*np.pi],['0','π/2','π','3π/2','2π'])
    t=history['time_omega_pe']
    axes[1,0].plot(t,history['rho_mode_mk_C_m3']*1e9,color='#1d5978',lw=1.6)
    axes[1,0].set(xlabel='Time × electron plasma frequency',ylabel='Charge-mode amplitude (nC/m³)',
                  title=f'Coupled angular/axial mode: m={cfg.azimuthal_mode}, k={cfg.axial_mode}')
    axes[1,1].plot(t,history['relative_energy_change']*100,color='#ac4724',lw=1.5)
    axes[1,1].axhline(0,color='0.5',lw=.7)
    axes[1,1].set(xlabel='Time × electron plasma frequency',ylabel='Total-energy change (%)',
                  title='Finite-step energy error is monitored')
    for ax in axes[1]:
        ax.grid(alpha=.25)
        ax.spines[['top','right']].set_visible(False)
    fig.suptitle(f'Native cylindrical 3D PIC — {cfg.nr} × {cfg.ntheta} × {cfg.nz} cells in (r, θ, z)\nGrounded reflecting radial walls; periodic θ and z; numerical reference, not a Hall discharge',fontsize=12)
    output=root/'cylindrical_diagnostics.png'
    fig.savefig(output,dpi=180)
    plt.close(fig)
    print(output)


if __name__ == '__main__':
    main()
