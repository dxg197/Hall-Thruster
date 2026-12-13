"""Plot the recorded initial-current spatial study without rerunning solvers."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'sample_results/v5_numerics/initial_current_spatial'
base=json.loads((OUT/'report.json').read_text())['records']
diag=json.loads((OUT/'diagnostic_report.json').read_text())['records']
plt.rcParams.update({'font.size':10.5,'axes.titlesize':11,'legend.fontsize':9.5})
fig,axes=plt.subplots(3,1,figsize=(6.5,7.25),layout='constrained')
axes[0].plot([r['mesh'][0] for r in base],[r['anode_current_A'] for r in base],
             'o-',color='#19628a',lw=2)
for index,row in enumerate(base):
    axes[0].annotate('×'.join(map(str,row['mesh'])),
                     (row['mesh'][0],row['anode_current_A']),
                     xytext=({0:(6,-15),3:(-22,15),4:(-52,7)}.get(index,(5,7))),
                     textcoords='offset points',fontsize=9.5)
axes[0].set(xlabel='Radial cells (all directions refined)',ylabel='Anode current [A]',
            title='Spatial sensitivity remains large',ylim=(0,13))
for nr,color in [(6,'#19628a'),(12,'#ca7428')]:
    rows=[r for r in diag if r['mesh'][0]==nr]
    axes[1].plot([r['mesh'][2] for r in rows],[r['anode_current_A'] for r in rows],
                 'o-',color=color,label=f'{nr} radial, 16 angular cells',lw=2)
axes[1].plot(32,base[-1]['anode_current_A'],'x',ms=10,color='#333333',
             label='12 radial, 32 angular cells')
axes[1].set(xlabel='Axial cells',ylabel='Anode current [A]',
            title='Radial and axial resolution dominate',xticks=[16,32],ylim=(1.6,3.15))
axes[1].legend(fontsize=9,loc='upper right')
for shape,color in [((3,8,8),'#777777'),((6,16,16),'#19628a'),((12,32,32),'#ca7428')]:
    data=np.load(OUT/('plasma_'+'x'.join(map(str,shape))+'.npz'))
    mask=data['anode_mask']
    r=data['face_positions_rtheta_z'][mask,0].reshape(shape[0],shape[1]).mean(axis=1)
    j=(data['face_current_A'][mask]/data['face_area_m2'][mask]).reshape(shape[0],shape[1]).mean(axis=1)
    axes[2].plot(1e3*r,1e-3*j,'o-',color=color,label='×'.join(map(str,shape)),lw=1.8)
axes[2].axhline(0,color='#999999',lw=.7)
axes[2].set(xlabel='Radius [mm]',ylabel='Mean current density\n[kA/m²]',
            title='Concentrated terminal current')
axes[2].legend(fontsize=9)
for ax in axes:
    ax.grid(alpha=.2)
fig.suptitle('Prescribed state: 100 V, 8 eV\nOne cached coil/core magnetic field',fontsize=12)
fig.savefig(OUT/'initial_current_spatial.png',dpi=180)
fig.savefig(OUT/'initial_current_spatial.pdf')
