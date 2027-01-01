from pathlib import Path
import argparse,csv,json,math
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import FormatStrFormatter
from matplotlib.lines import Line2D

METRICS = [('F','F_feature'),('S','S_score'),('C','C_class'),('N','N_neighborhood')]
DENOISE = [0.50,0.65,0.75]
COLORS = ['#187A78','#3C64A2','#B45E24']
MARKERS = ['o','s','D']
FIELDS = ['metric','denoise','n_sources','baseline_mean','optimized_mean','paired_mean_difference','ci95_low','ci95_high']

def source_rows(path):
    summary = json.loads(path.read_text(encoding='utf-8-sig'))
    assert summary['valid_scored_rows'] == 720 and summary['unique_sources_scored'] == 120
    by = {(r['prompt_type'],r['denoise']):r for r in summary['source_clustered_by_condition']}
    contrasts = {r['denoise']:r for r in summary['paired_prompt_contrasts']}
    out = []
    for metric, field in METRICS:
        for d in DENOISE:
            r = contrasts[d]
            n = r['n_paired_sources']
            delta = r[field+'_optimized_minus_baseline_mean']
            a,b = r[field+'_paired_source_bootstrap_95_ci']
            baseline,optimized = [by[(name,d)][field+'_mean'] for name in ['baseline','optimized']]
            assert n==120 and a < delta < b and math.isclose(delta,optimized-baseline,abs_tol=1e-12)
            out.append(dict(zip(FIELDS,[metric,d,n,baseline,optimized,delta,a,b])))
    return out

def plot(rows, out):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'pdf.fonttype': 42, 'axes.unicode_minus': False})
    fig, axes = plt.subplots(1, 2, figsize=(9.15, 4.14), sharex=True)
    fig.subplots_adjust(left=.10, right=.98, bottom=.24, top=.75, wspace=.18)
    colors = ['#7696AF', '#BF958B', '#92AB97']
    panels = [('(a) Ranking and summary scores', ['F', 'S']),
              ('(b) Diagnostic components', ['C', 'N'])]
    lookup = {(row['metric'], row['denoise']): row for row in rows}
    for ax, (title, metrics) in zip(axes, panels):
        ax.set_title(title, loc='left', fontweight='bold')
        ax.set(xlim=(-.006, .110), ylim=(1.54, -.28), yticks=[0.12, 1.00],
               yticklabels=metrics, xticks=[0, .025, .05, .075, .10])
        ax.xaxis.set_major_formatter(FormatStrFormatter('%.3f'))
        ax.tick_params(axis='y', length=0, pad=4)
        ax.axvline(0, color='#4B5054', ls='--', lw=.8)
        ax.axhline(.56, color='#E5E9EA', lw=.8)
        ax.grid(axis='x', color='#E5E9EA')
        for label in ax.get_yticklabels():
            label.set(fontstyle='italic', fontweight='bold')
        for metric, center in zip(metrics, [.12, 1.00]):
            for d, color, marker, offset in zip(DENOISE, colors, MARKERS, [-.22, 0, .22]):
                row = lookup[metric, d]
                point = row['paired_mean_difference']
                ax.errorbar(point, center + offset,
                            xerr=[[point - row['ci95_low']], [row['ci95_high'] - point]],
                            fmt=marker, color=color, capsize=3.0, markersize=6)
    handles = [Line2D([], [], ls='none', marker=m, color=c, label=f'{d:.2f}')
               for d, c, m in zip(DENOISE, colors, MARKERS)]
    fig.legend(handles=handles, title='Denoising strength', loc='upper center',
               ncols=3, frameon=False)
    fig.supxlabel('Mean score difference (optimized − baseline)', y=.11)
    fig.text(.02, .035, 'Figure 23a–b. Paired regional score differences on separately collected photographs.',
             fontweight='bold')
    for suffix in ['.png', '.pdf']:
        fig.savefig(out.with_suffix(suffix), dpi=400)
    plt.close(fig)


def main():
    ap=argparse.ArgumentParser(description='Render the regional contrasts (Figure 23a–b) from the independent evaluation summary or the shipped figure data.')
    ap.add_argument('input',type=Path)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.input.suffix.lower()=='.json':
        rows=source_rows(args.input)
        with args.out.with_suffix('.csv').open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=FIELDS); w.writeheader(); w.writerows(rows)
    else:
        with args.input.open(encoding='utf-8-sig') as f:
            rows=[{k:(v if k=='metric' else float(v)) for k,v in r.items()} for r in csv.DictReader(f)]
    plot(rows,args.out)

if __name__=='__main__': main()

