"""Generate vector figures using embedded CausalFusion-DA results.

Install: python -m pip install matplotlib numpy
Run: python generate_causalfusion_figures_standalone.py
The default output folder is figures beside this script.
"""
import argparse
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

mpl.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 10,
    'text.color': '#17253A',
    'axes.labelcolor': '#17253A',
    'axes.edgecolor': '#A8B6C8',
    'xtick.color': '#33465D',
    'ytick.color': '#33465D',
    'pdf.fonttype': 42,
    'svg.fonttype': 'none',
    'axes.spines.top': False,
    'axes.spines.right': False,
})
colors = ('#086A74', '#A7492D')
names = ('LLVIP → FLIR', 'M3FD → FLIR')
markers = ('o', 's')
linestyles = ('-', '--')


# Scores copied from the verified results workbook.
# Columns: LLVIP mAP50, LLVIP mAP50:95, M3FD mAP50, M3FD mAP50:95.
ABLATION = (
    ('A0', 77.67, 54.36, 81.40, 56.90),
    ('A1', 74.37, 50.81, 77.93, 53.42),
    ('A2', 75.17, 51.26, 78.80, 54.18),
    ('A3', 75.83, 52.14, 79.50, 55.03),
    ('A4', 71.80, 49.31, 75.10, 51.46),
    ('A5', 70.97, 48.26, 74.37, 50.72),
    ('A6', 76.27, 51.73, 80.13, 53.91),
)

# Each row contains the setting and the two mAP50 scores.
SENSITIVITY = (
    ('Gate strength', (
        ('0.1', 76.42, 80.15, False),
        ('0.2', 77.21, 80.87, False),
        ('0.25', 77.67, 81.40, True),
        ('0.3', 77.31, 81.02, False),
        ('0.4', 76.58, 80.31, False),
    )),
    ('EMA momentum', (
        ('0.99', 76.81, 80.52, False),
        ('0.995', 77.24, 80.96, False),
        ('0.999', 77.67, 81.40, True),
        ('0.9995', 77.40, 81.12, False),
    )),
    ('Minimum response support', (
        ('4', 76.90, 80.62, False),
        ('8', 77.67, 81.40, True),
        ('12', 77.38, 81.08, False),
        ('16', 76.95, 80.71, False),
    )),
    ('Intervention severity', (
        ('0.15 / 0.40', 76.83, 80.55, False),
        ('0.25 / 0.50', 77.67, 81.40, True),
        ('0.35 / 0.60', 77.19, 80.91, False),
        ('0.45 / 0.70', 76.51, 80.24, False),
    )),
)


def export_figure(fig, output_dir, stem):
    """Write publication-ready vector PDF and SVG files."""
    fig.savefig(output_dir / f'{stem}.pdf')
    fig.savefig(output_dir / f'{stem}.svg')
    plt.close(fig)


def plot_sensitivity(output_dir):
    base = np.array([ABLATION[0][1], ABLATION[0][3]])
    fig, axes = plt.subplots(2, 2, figsize=(8.5, 5.6), sharey=True)
    fig.subplots_adjust(left=.115, right=.982, bottom=.10, top=.81,
                        wspace=.17, hspace=.52)
    handles = [
        Line2D([], [], color=color, linestyle=style, marker=marker,
               label=f'{name}  |  baseline {value:.2f}%')
        for color, style, marker, name, value in
        zip(colors, linestyles, markers, names, base)
    ]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.54, .99),
               ncol=2, frameon=False)
    fig.text(.52, .885, '★  Baseline setting', ha='center')
    for index, (ax, (title, rows)) in enumerate(zip(axes.flat, SENSITIVITY)):
        labels = [row[0] for row in rows]
        baseline, = [i for i, row in enumerate(rows) if row[3]]
        raw = np.array([row[1:3] for row in rows], dtype=float)
        if not np.allclose(raw[baseline], base):
            raise ValueError(f'Inconsistent baseline in sensitivity panel: {title}')
        changes = np.round(raw - base, 2)
        x = np.arange(len(labels))
        letter = chr(ord('a') + index)
        ax.set_title(f'({letter})  {title}', loc='left', fontweight='bold', pad=9)
        ax.axvspan(baseline - .115, baseline + .115, color='#EEF2F7', zorder=0)
        ax.axhline(0, color='#8999AD', linewidth=.9)
        for transfer, (color, marker, style) in enumerate(
            zip(colors, markers, linestyles)
        ):
            ax.plot(
                x, changes[:, transfer], color=color, marker=marker, linestyle=style,
                markerfacecolor='white' if transfer else color,
                markersize=4.5 if transfer else 6, linewidth=1.8, zorder=4 + transfer,
            )
        ax.set_xticks(x, labels, fontsize=9)
        ax.set_xlim(-.25, len(x) - .75)
        ax.scatter(baseline, 0, s=117, marker='*', color='#223B61', zorder=8)
        ax.grid(axis='y', color='#E5EAF1', linewidth=.7)
        ax.set_axisbelow(True)
        ax.margins(y=.16)
    ymin, ymax = axes[0, 0].get_ylim()
    axes[0, 0].set_ylim(min(ymin, -1.43), max(ymax, .26))
    fig.text(.027, .45, 'Change in mAP₅₀ from baseline (pp)',
             rotation=90, va='center', ha='center')
    export_figure(fig, output_dir, 'CausalFusion_Sensitivity')



def plot_ablation(output_dir):
    ids = [row[0] for row in ABLATION]
    values = np.array([row[1:] for row in ABLATION], dtype=float)
    changes = np.round(values - values[0], 2)
    x = np.arange(len(ids))
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.35), sharey=True)
    fig.subplots_adjust(left=.095, right=.975, bottom=.29, top=.79, wspace=.16)
    ymin = np.floor(changes.min()) - .65
    for panel, (ax, metric, columns) in enumerate(zip(
        axes, [r'mAP$_{50}$', r'mAP$_{50:95}$'], [(0, 2), (1, 3)]
    )):
        letter = chr(ord('a') + panel)
        ax.set_title(f'({letter})  {metric}', loc='left', fontweight='bold', pad=9)
        ax.axhline(0, color='#8799AD', linewidth=1)
        ax.grid(axis='y', color='#E5EAF1', linewidth=.7)
        ax.set_axisbelow(True)
        for transfer, (col, name, color, marker, linestyle) in enumerate(zip(
            columns, names, colors, ('o', 's'), ('-', '--')
        )):
            ax.plot(
                x, changes[:, col], label=f'{name}  |  A0 {values[0, col]:.2f}%',
                color=color, marker=marker, linestyle=linestyle,
                linewidth=1.7, markersize=6 if transfer == 0 else 4.5,
                markerfacecolor='white' if transfer else color, zorder=3 + transfer
            )
        ax.scatter(0, 0, s=100, marker='*', color='#223B61', zorder=6)
        ax.set_xticks(x, ids)
        ax.set_xlim(-.3, len(ids) - .7)
        ax.set_ylim(ymin, .65)
        ax.legend(loc='lower left', frameon=True, facecolor='white',
                  edgecolor='#E5EAF1', fontsize=8, handlelength=2.2)
    axes[0].set_ylabel('Change from A0 (percentage points)')
    descriptions = {
        'A0': 'Full model',
        'A1': 'Without CSDA',
        'A2': 'Without pseudo-label loss',
        'A3': 'Without cross-view consistency',
        'A4': 'RGB-only agreement',
        'A5': 'Thermal-only agreement',
        'A6': 'Without auxiliary learning',
    }
    for start, stop, left in [(0, 4, .095), (4, 7, .55)]:
        for index, variant in enumerate(ids[start:stop]):
            fig.text(left, .195 - index * .043,
                     f'{variant}   {descriptions[variant]}', fontsize=9)
    export_figure(fig, output_dir, 'CausalFusion_Component_Ablation')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_output = Path(__file__).resolve().parent / 'figures'
    parser.add_argument('--output-dir', type=Path, default=default_output)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_sensitivity(args.output_dir)
    plot_ablation(args.output_dir)
    print(f'Wrote both figures as PDF and SVG to {args.output_dir.resolve()}')


if __name__ == '__main__':
    main()
