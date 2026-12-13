"""Figure and summary table for the v8 compatible-current evidence.

    PYTHONPATH=src python scripts/plot_compatible_v8.py --study results/v8_study
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

COLORS = {'legacy': '#7a7a7a', 'boundary_constrained': '#c0662b', 'compatible_corner': '#1f6fb2'}
ISO = ((3, 8, 8), (6, 16, 16), (9, 24, 24), (12, 32, 32))


def records(path):
    report = json.loads(path.read_text())
    return [r for r in report['records'] if r.get('status') == 'accepted']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--study', type=Path, default=Path('results/v8_study'))
    args = parser.parse_args()
    std = args.study / 'standard'
    man = records(std / 'manufactured_report.json')
    dev = records(std / 'device_report.json')
    sens = json.loads((args.study / 'compatible_sensitivity' / 'compatible_v8_report.json').read_text())
    fig, ax = plt.subplots(2, 3, figsize=(15, 8.5))
    # (a) frozen device current
    for method, color in COLORS.items():
        rows = sorted([r for r in dev if r['method'] == method and tuple(r['mesh']) in ISO], key=lambda r: r['mesh'][0])
        ax[0, 0].plot([r['mesh'][0] for r in rows], [r['anode_current_A'] for r in rows], 'o-', color=color, label=method)
        ax[0, 1].plot([r['mesh'][0] for r in rows], [100 * r['cell_minus_paired_electron_work_relative'] for r in rows],
                      'o-', color=color, label=method)
    ax[0, 0].set(title='Frozen device state: anode current vs grid', xlabel='nr (nθ=nz=8nr/3)', ylabel='current (A)')
    ax[0, 1].set(title='Cell constitutive − paired face electron work', xlabel='nr', ylabel='% of paired work')
    ax[0, 1].axhline(0, color='k', lw=.6)
    # (b) manufactured potential and current errors at the finest grid
    cases = ['unmagnetized', 'radial', 'tilted', 'tilted_beta50', 'tilted_variable_pressure', 'tilted_insulating_wall']
    width = .27
    for k, (method, color) in enumerate(COLORS.items()):
        phi = []; cur = []
        for case in cases:
            row = next((r for r in man if r['case'] == case and r['method'] == method and r['mesh'] == [12, 32, 32]), None)
            phi.append(row['potential_error_rms_V'] if row else float('nan'))
            cur.append(100 * row['electron_flux_error_relative'] if row else float('nan'))
        x = [i + (k - 1) * width for i in range(len(cases))]
        ax[0, 2].bar(x, phi, width, color=color, label=method)
        ax[1, 0].bar(x, cur, width, color=color, label=method)
    for a, title, unit in ((ax[0, 2], 'Manufactured potential RMS error (12×32×32)', 'V'),
                           (ax[1, 0], 'Manufactured electron-current error (12×32×32)', '%')):
        a.set_xticks(range(len(cases)), [c.replace('tilted_', 't_') for c in cases], rotation=25, fontsize=8)
        a.set(title=title, ylabel=unit, yscale='log')
    # (c) insulating-wall terminal current error vs grid
    for method, color in COLORS.items():
        rows = sorted([r for r in man if r['case'] == 'tilted_insulating_wall' and r['method'] == method],
                      key=lambda r: r['mesh'][0])
        ax[1, 1].plot([r['mesh'][0] for r in rows], [100 * r['terminal_current_error_relative'] for r in rows],
                      'o-', color=color, label=method)
    ax[1, 1].set(title='Insulating-wall case: terminal-current error', xlabel='nr', ylabel='%', yscale='log')
    # (d) sensitivity of the compatible scheme
    labels = {}
    for row in sens['sensitivity']:
        key = json.dumps(row['options'], sort_keys=True)
        labels.setdefault(key, []).append(row)
    for key, rows in labels.items():
        rows.sort(key=lambda r: r['grid'][0])
        ax[1, 2].plot([r['grid'][0] for r in rows], [r['anode_current_A'] for r in rows], 'o-', label=key)
    ax[1, 2].set(title='compatible_corner: sensitivity to numerical options', xlabel='nr', ylabel='current (A)')
    for a in ax.ravel():
        a.grid(alpha=.3)
        a.legend(fontsize=7)
    fig.tight_layout()
    out = args.study / 'compatible_v8_evidence.png'
    fig.savefig(out, dpi=140)
    # Markdown summary table for the docs
    lines = ['| Grid | ' + ' | '.join(COLORS) + ' |', '|---|' + '---:|' * len(COLORS)]
    for shape in ISO + ((6, 16, 32), (12, 16, 16), (12, 16, 32)):
        cells = []
        for method in COLORS:
            row = next((r for r in dev if r['method'] == method and tuple(r['mesh']) == shape), None)
            cells.append(f"{row['anode_current_A']:.4f} A / {100 * row['cell_minus_paired_electron_work_relative']:+.2f}%" if row else '–')
        lines.append(f"| {'×'.join(map(str, shape))} | " + ' | '.join(cells) + ' |')
    (args.study / 'device_summary_table.md').write_text('\n'.join(lines) + '\n')
    print(out)


if __name__ == '__main__':
    main()
