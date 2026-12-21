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