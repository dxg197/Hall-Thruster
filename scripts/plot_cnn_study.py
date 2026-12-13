"""Render the frozen CNN study without fitting or evaluating another model."""
from pathlib import Path
import argparse
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


METHODS = ['zero', 'axial_linear', 'previous_or_axial',
           'extrapolated_or_previous', 'cnn_unconditional', 'cnn_gated', 'direct']
LABELS = ['Zero', 'Axial linear', 'Previous / axial', 'Extrapolated / previous',
          'CNN proposal', 'CNN gated', 'Direct']
BLUE, ORANGE, GRAY = '#235d83', '#d06432', '#71818f'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', default='sample_results/v6_cnn')
    args = parser.parse_args()
    root = Path(args.input)
    plots = root / 'plots'
    plots.mkdir(exist_ok=True)
    training = json.loads((root / 'training_report.json').read_text())
    study = json.loads((root / 'study_report.json').read_text())
    rows = study['records']
    ntest = len(rows)
    mesh_label = ' × '.join(str(study['mesh'][axis]) for axis in ('nr', 'ntheta', 'nz'))
    plt.rcParams.update({'font.size': 10, 'axes.titlesize': 13,
                         'axes.labelsize': 11, 'axes.spines.top': False,
                         'axes.spines.right': False, 'savefig.facecolor': 'white',
                         'figure.facecolor': 'white', 'svg.fonttype': 'none'})

    def finish(fig, stem, pdf):
        fig.savefig(plots / (stem + '.png'), dpi=190)
        fig.savefig(plots / (stem + '.svg'))
        pdf.savefig(fig)
        plt.close(fig)

    with PdfPages(plots / 'cnn_study_figures.pdf') as pdf:
        history = training['history']
        fig, ax = plt.subplots(figsize=(10.6, 6.2))
        ax.plot([h['epoch'] for h in history], [h['training_loss_normalized'] for h in history],
                color=BLUE, lw=2.2, label=f"Training: {training['training_samples']} states / {training['training_group_count']} groups")
        ax.plot([h['epoch'] for h in history], [h['validation_loss_normalized'] for h in history],
                color=ORANGE, lw=2.2, label=f"Validation: {training['validation_samples']} states / {training['validation_group_count']} groups")
        best = training['best_epoch']
        ax.axvline(best, ls='--', lw=1.2, color=GRAY)
        ax.scatter([best], [training['best_validation_loss_normalized']],
                   marker='o', s=65, color=ORANGE, zorder=5)
        ax.annotate(f'Checkpoint restored at epoch {best}',
                    (best, training['best_validation_loss_normalized']),
                    xytext=(best + 4, .00070), arrowprops={'arrowstyle': '-', 'color': GRAY})
        ax.set(yscale='log', xlabel='Epoch', ylabel='Volume-weighted MSE / (100 V)²',
               title='Training improves the fitted loss; validation selects the checkpoint')
        ax.grid(axis='y', alpha=.18)
        ax.legend(frameon=False, loc='upper right')
        fig.text(.08, .035, f"One training run; {training['epochs_completed']} epochs completed. The held-out test set was not used for model selection.\n"
                 f'Actual Hall-current references on a {mesh_label} cylindrical mesh; prescribed states, not a plasma time rollout.',
                 fontsize=9, color='#43515c')
        fig.subplots_adjust(left=.10, right=.97, bottom=.17, top=.90)
        finish(fig, 'learning_curve', pdf)

        fig, axes = plt.subplots(1, 2, figsize=(12.2, 6.7))
        subsets = [('All test states', rows),
                   ('Domain eligible', [r for r in rows if r['domain_accepted']]),
                   ('Domain rejected', [r for r in rows if not r['domain_accepted']])]
        subsets = [(f"{label}\n{len(part)} states / {len({r['group_id'] for r in part})} groups", part)
                   for label, part in subsets]
        keys = [('potential_relative_volume_l2', 'Potential relative error (%)'),
                ('current_relative_l2', 'Face-current relative error (%)')]
        for ax, (key, ylabel) in zip(axes, keys):
            for j, (_, subset) in enumerate(subsets):
                if not subset:
                    continue
                for family, offset, color in [('baseline_raw', -.18, BLUE), ('CNN_raw', .18, ORANGE)]:
                    values = np.asarray([r[family][key] for r in subset]) * 100
                    xpos = j + offset
                    box = ax.boxplot([values], positions=[xpos], widths=.27,
                                     showfliers=False, patch_artist=True,
                                     medianprops={'color': '#18252f', 'linewidth': 1.6})
                    for patch in box['boxes']:
                        patch.set(facecolor=color, alpha=.25, edgecolor=color)
                    jitter = .055 * np.sin(np.arange(len(values)) * 2.39996)
                    ax.scatter(xpos + jitter, values, color=color, s=14, alpha=.70, linewidths=0)
            ax.set_xticks(range(3), [label for label, _ in subsets])
            ax.set(yscale='log', ylabel=ylabel)
            ax.grid(axis='y', alpha=.18)
        axes[0].plot([], [], color=BLUE, lw=3, label='Previous / axial baseline')
        axes[0].plot([], [], color=ORANGE, lw=3, label='Uncorrected CNN proposal')
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, frameon=False, loc='upper center',
                   bbox_to_anchor=(.5, .92), ncol=2)
        fig.suptitle('Raw predictions versus the previous-state baseline', y=.96, fontsize=14)
        fig.text(.07, .035, f'All {ntest} held-out states remain visible, including rejected proposals; points are correlated within each sequence group.\n'
                 'The in-domain box is a range check, not an accuracy certificate. All raw proposals are diagnostic and unaccepted.\n'
                 'Potential uses cylindrical-volume-weighted L2; current uses the L2 norm of integrated face currents. Logarithmic axes.',
                 fontsize=9, color='#43515c')
        fig.subplots_adjust(left=.08, right=.98, bottom=.24, top=.83, wspace=.24)
        finish(fig, 'raw_error_distributions', pdf)

        fig, axes = plt.subplots(1, 2, figsize=(12.2, 6.8))
        for ax, key, ylabel, tol in [
            (axes[0], 'true_relative_residual_l2', 'True relative matrix residual', study['benchmark_settings']['rtol']),
            (axes[1], 'relative_current_residual', 'Relative local current residual', 1e-8)]:
            for j, method in enumerate(METHODS):
                values = np.asarray([r['measurements'][method][0][key] for r in rows])
                color = ORANGE if method.startswith('cnn_') else BLUE
                ax.scatter(j + .09*np.sin(np.arange(len(values))*2.39996), values,
                           s=15, alpha=.6, color=color, linewidths=0)
                ax.plot([j-.23, j+.23], [np.median(values)]*2, color='#18252f', lw=1.7)
            ax.axhline(tol, ls='--', color='#b33838', lw=1.2,
                       label=f'Acceptance threshold {tol:.0e}')
            ax.set_xticks(range(len(LABELS)), LABELS, rotation=35, ha='right')
            ax.set(yscale='log', ylabel=ylabel)
            ax.grid(axis='y', alpha=.18)
            ax.legend(frameon=True, facecolor='white', framealpha=1, edgecolor='none', loc='upper right', fontsize=9)
        fallback_count = sum(a['fallback_solves_all_repeats'] for a in study['solver_aggregates'].values())
        fig.suptitle('Residuals after physical correction', y=.96, fontsize=14)
        fig.text(.07, .035, f'{ntest} held-out cases per strategy; first timing repeat shown. Horizontal bars mark the median.\n'
                 f'Every CNN proposal is followed by the actual float64 Hall-current solve. Direct fallbacks over all repeats: {fallback_count}.\n'
                 f"The matrix threshold also includes absolute tolerance {study['benchmark_settings']['atol']:.0e} A. These are solver checks, not spatial-convergence evidence.",
                 fontsize=9, color='#43515c')
        fig.subplots_adjust(left=.08, right=.98, bottom=.30, top=.87, wspace=.25)
        finish(fig, 'corrected_residuals', pdf)

        fig, axes = plt.subplots(1, 2, figsize=(12.2, 6.6))
        totals = study['solver_aggregates']
        colors = [ORANGE if m.startswith('cnn_') else BLUE for m in METHODS]
        values = [totals[m]['total_iterations_one_median_repeat'] for m in METHODS]
        axes[0].barh(LABELS, values, color=colors, height=.62)
        for i, value in enumerate(values):
            axes[0].text(value + 5, i, str(value), va='center', fontsize=10)
        axes[0].set(xlabel=f'Total inner GMRES iterations across {ntest} states', xlim=(0, max(max(values), 1)*1.2))
        times = [1000*totals[m]['sum_per_case_median_with_assembly_seconds'] for m in METHODS]
        axes[1].barh(LABELS, times, color=colors, height=.62)
        for i, value in enumerate(times):
            axes[1].text(value + 4, i, f'{value:.1f}', va='center', fontsize=10)
        axes[1].set(xlabel='Total of per-case median wall times (ms)\nIncludes assembly and CNN overhead',
                    xlim=(0, max(times)*1.2))
        for ax in axes:
            ax.invert_yaxis()
            ax.grid(axis='x', alpha=.18)
        fig.suptitle('Full current-solve cost on the recorded benchmark', y=.96, fontsize=14)
        fig.text(.07, .035, f"Identical actual matrix, {study['benchmark_settings']['preconditioner'].upper()} preconditioner and physical thresholds; {study['benchmark_settings']['repeats']} randomized strategy-order timing repeats.\n"
                 'Timings include assembly, guess preparation, feature building/inference/gates, preconditioner setup, solve and recovery.\n'
                 f"Cold inference compilation ({study['cold_single_state_inference_compile_and_execution_seconds']:.2f} s) is separate. Gated CNN used {study['gated_CNN_used_test_cases']}/{ntest} proposals. No whole-device speedup claim.",
                 fontsize=9, color='#43515c')
        fig.subplots_adjust(left=.19, right=.97, bottom=.24, top=.87, wspace=.65)
        finish(fig, 'solver_iterations_and_timing', pdf)
    print(plots)


if __name__ == '__main__':
    main()
