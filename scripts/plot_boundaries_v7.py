"""Static scientific figure for the independently measured v7 boundary study."""
from pathlib import Path
import argparse
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter


def make_figure(directory):
    directory=Path(directory)
    device=json.loads((directory/'device_report.json').read_text())
    manufactured=json.loads((directory/'manufactured_report.json').read_text())
    consistency=json.loads((directory/'constitutive_consistency.json').read_text())
    colors={'legacy':'#3b5876','boundary_constrained':'#bd5437'}
    labels={'legacy':'Legacy','boundary_constrained':'Boundary constrained'}
    levels={(3,8,8),(6,16,16),(9,24,24),(12,32,32)}
    fig,axes=plt.subplots(3,2,figsize=(13,12),constrained_layout=True)
    def series(report,case,method):
        return sorted((r for r in report['records'] if r.get('status','accepted')=='accepted'
                       and r['case']==case and r['method']==method and tuple(r['mesh']) in levels),key=lambda r:r['mesh'][0])
    for method in colors:
        rows=series(device,'frozen_device',method)
        axes[0,0].plot([r['mesh'][0] for r in rows],[r['anode_current_A'] for r in rows],'-o',color=colors[method],label=labels[method])
        for ax,case in ((axes[0,1],'tilted'),(axes[1,0],'tilted_beta50'),(axes[1,1],'tilted_variable_pressure')):
            rows=series(manufactured,case,method)
            ax.loglog([r['mesh'][0] for r in rows],[r['potential_error_rms_V'] for r in rows],'-o',color=colors[method],label=labels[method])
            ax.set_ylabel('Volume RMS potential error (V)')
        rows=series(manufactured,'tilted_insulating_wall',method)
        axes[2,0].loglog([r['mesh'][0] for r in rows],[100*r['terminal_current_error_relative'] for r in rows],'-o',color=colors[method],label=labels[method])
        rows=series(consistency,'tilted_beta50',method)
        axes[2,1].loglog([r['mesh'][0] for r in rows],[r['active_gradient_error_rms_V_m'] for r in rows],'-o',color=colors[method],label=labels[method])
    titles=('Frozen device state: terminal current','Continuum PDE: tilted field, beta = 18.4',
            'Continuum PDE: tilted field, beta = 50','Continuum PDE: varying density and temperature',
            'Insulating-wall reference: terminal current error','Analytic phi inserted: gradient consistency')
    for ax,title in zip(axes.flat,titles):
        ax.set_title(title,fontsize=12,pad=12)
        ax.set_xlabel('Radial cells (theta and z refined proportionally)')
        ax.set_xticks([3,6,9,12],labels=['3','6','9','12'])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.grid(True,alpha=.25,which='both')
        ax.spines[['top','right']].set_visible(False)
    axes[0,0].set_ylabel('Anode current (A)')
    axes[2,0].set_ylabel('Absolute relative current error (%)')
    axes[2,1].set_ylabel('Active-face gradient RMS error (V/m)')
    axes[0,0].legend(frameon=False)
    axes[0,0].text(.97,.95,'Finest pair: 10.35% legacy; 8.32% new\nDevice current remains unresolved',
                   transform=axes[0,0].transAxes,ha='right',va='top',fontsize=10,
                   bbox={'facecolor':'white','edgecolor':'none','alpha':.9})
    fig.suptitle('v7 boundary-current verification\nIdentical physical inputs and solver tolerances; no particles or learned model',fontsize=16)
    fig.savefig(directory/'boundary_verification_v7.png',dpi=180)
    fig.savefig(directory/'boundary_verification_v7.pdf')
    plt.close(fig)
    return directory/'boundary_verification_v7.png'


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',default='sample_results/v7_boundaries/standard')
    print(make_figure(parser.parse_args().directory))
