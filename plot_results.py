"""Create publication figures from the JSON report and coefficient-search CSV."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def make_figures(output):
    output = Path(output)
    figures = output / 'figures'
    figures.mkdir(exist_ok=True)
    report = json.loads((output / 'results.json').read_text())
    search = pd.read_csv(output / 'coefficient_search.csv')
    plt.rcParams.update({'pdf.use14corefonts': True, 'font.family': 'sans-serif',
                         'font.sans-serif': ['Helvetica', 'DejaVu Sans'],
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.labelcolor': '#334155', 'text.color': '#172f39'})
    palette = ['#738594', '#157a6e']
    fig, ax = plt.subplots(figsize=(7, 4))
    keys = ['distance_only', 'standard_effort']
    for i, key in enumerate(keys):
        m = report['models'][key]
        v = m['mae_hours']
        ax.bar(i, v, color=palette[i], width=.54)
        ax.text(i, v+.045, f'{v:.3f} h', ha='center', weight='bold')
    ax.set_xticks([0, 1], ['Distance only', 'Standard km-effort'])
    ax.set_ylim(0, 2.1)
    ax.set_ylabel('Mean absolute error (hours)')
    ax.set_title('Analysis 1 | Prediction error on unseen race groups', loc='left', weight='bold', fontsize=13)
    ax.grid(axis='y', alpha=.2); ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(figures / '01_model_comparison.pdf', bbox_inches='tight')
    fig.savefig(figures / '01_model_comparison.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(search.c_metres_per_km, search.cv_mae_hours, color=palette[1], linewidth=2)
    best = report['selected_c_m_per_km']
    ax.axvline(best, color=palette[0], linestyle='--')
    ax.scatter([best], [report['cv_mae_best_hours']], color=palette[1], zorder=3)
    ax.annotate(f'Minimum: {best:g} m/km\n{report["cv_mae_best_hours"]:.3f} h', (best, report['cv_mae_best_hours']), xytext=(best+38, report['cv_mae_best_hours']+.12), arrowprops={'arrowstyle':'-', 'color':palette[0]})
    ax.set(xlabel='Elevation coefficient c (m of climb per extra km)', ylabel='Cross-validation MAE (hours)')
    ax.set_title('Analysis 2 | Calibrating the elevation coefficient', loc='left', weight='bold', fontsize=13)
    ax.grid(alpha=.2); fig.tight_layout()
    fig.savefig(figures / '02_coefficient_calibration.pdf', bbox_inches='tight')
    fig.savefig(figures / '02_coefficient_calibration.png', dpi=150, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    import sys
    make_figures(sys.argv[1] if len(sys.argv)>1 else 'results')
